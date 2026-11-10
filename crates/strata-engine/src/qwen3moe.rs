//! The `qwen3moe` model (spec S17b): plain grouped-query attention with per-head RMS QK-norm and NEOX RoPE, then a
//! softmax-routed MoE feed-forward with no shared expert and no output gate.
//!
//! Reference: llama.cpp `src/models/qwen3moe.cpp` and `build_moe_ffn` (MIT, see `THIRD_PARTY_NOTICES.md`); the graph is
//! re-derived from the spec, not copied. The layer loop, the forward passes and the probes are [`crate::moe_lm`]; the
//! query/key norm-then-rotate step is [`crate::blocks::norm_rope_heads`], the MoE arithmetic [`crate::moe`], and the state
//! and checkpoint types [`crate::model`]. `forward` runs one token; `forward_batch` runs a chunk and is bit-identical to
//! running its tokens one by one (S17b-R005).

use strata_gguf::{GgufSet, Value};

use crate::model::{ModelError, SeqState, f32_tensor, key_f, key_u, matrix};
use crate::moe::RoutedMoe;
use crate::moe_lm::{
    Dims, HasDims, LayerDims, MoeModel, Style, check_experts_and_rope, check_gqa, check_nonzero,
    load_layer, load_routed, read_head_dim, tied_output,
};

use crate::rope::read_rope_scaling;

pub use crate::moe_lm::LayerProbe;

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "qwen3moe";

/// The arithmetic of this family in the shared body: QK-norm then NEOX rope on every layer, router weights renormalised,
/// no shared expert.
const STYLE: Style = Style {
    neox: true,
    norm_topk: true,
    shared_expert: false,
};

/// Hyperparameters of a `qwen3moe` model (spec S17b, hparams table). The rotated width is always the head width: the
/// reference asserts `n_rot == head_dim` (S17b-R001).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3MoeHparams {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads.
    pub n_head_kv: usize,
    /// Head dimension (keys, values, and the rotated part).
    pub head_dim: usize,
    /// Experts per layer.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Expert FFN width.
    pub n_ff_exp: usize,
    /// RoPE base.
    pub rope_base: f32,
    /// RMS epsilon.
    pub eps: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

impl Qwen3MoeHparams {
    /// Rejects values that would divide by zero, index out of range, or describe a graph the reference does not run
    /// (S17b-R001).
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        check_nonzero(&[
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.head_count_kv", self.n_head_kv),
            ("attention.key_length", self.head_dim),
            ("expert_count", self.n_expert),
            ("expert_used_count", self.n_expert_used),
            ("expert_feed_forward_length", self.n_ff_exp),
            ("vocabulary size", self.n_vocab),
        ])?;
        check_gqa(self.n_head, self.n_head_kv)?;
        check_experts_and_rope(
            self.n_expert,
            self.n_expert_used,
            self.head_dim,
            self.eps,
            self.rope_base,
        )
    }
}

/// An optional unsigned key: `None` when absent, an error when present with the wrong type.
pub(crate) fn opt_u(set: &GgufSet, k: &str) -> Result<Option<usize>, ModelError> {
    match set.get(k) {
        None => Ok(None),
        Some(_) => Ok(Some(
            set.get_u64(k)
                .ok_or_else(|| ModelError::Key(k.to_owned()))? as usize,
        )),
    }
}

/// Rejects the GGUF features this engine does not run (S17b-R003) and returns nothing when they are absent.
pub(crate) fn reject_unsupported_keys(
    set: &GgufSet,
    p: &dyn Fn(&str) -> String,
) -> Result<(), ModelError> {
    if let Some(v) = set.get(&p("expert_feed_forward_length"))
        && matches!(v, Value::Array(_))
    {
        return Err(ModelError::Unsupported(format!(
            "{} is per-layer (an array); only one expert width is implemented",
            p("expert_feed_forward_length")
        )));
    }
    Ok(())
}

/// Tensors that exist in other `qwen3moe`-named files but change the arithmetic this engine does not implement
/// (S17b-R003). Their presence is an error, not an ignored extra.
fn reject_unsupported_tensors(set: &GgufSet, n_layer: usize) -> Result<(), ModelError> {
    for il in 0..n_layer {
        for s in [
            "attn_qkv.weight",
            "attn_q.bias",
            "attn_k.bias",
            "attn_v.bias",
            "attn_output.bias",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_inp_shexp.weight",
        ] {
            let name = format!("blk.{il}.{s}");
            if set.tensor_info(&name).is_some() {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name}: fused QKV, attention biases and a shared expert are not implemented for qwen3moe"
                )));
            }
        }
    }
    Ok(())
}

impl HasDims for Qwen3MoeHparams {
    fn dims(&self) -> Dims {
        Dims {
            n_layer: self.n_layer,
            n_embd: self.n_embd,
            n_head: self.n_head,
            n_head_kv: self.n_head_kv,
            head_dim: self.head_dim,
            n_expert_used: self.n_expert_used,
            n_vocab: self.n_vocab,
            eps: self.eps,
        }
    }
}

/// A loaded `qwen3moe` model borrowing the GGUF mapping: the shared [`MoeModel`] at qwen3moe's hyperparameters and routed MoE
/// (QK-norm, no shared expert).
pub type Qwen3Moe<'a> = MoeModel<'a, Qwen3MoeHparams, RoutedMoe<'a>>;

impl<'a> Qwen3Moe<'a> {
    /// Binds the model's hyperparameters and tensors from `set` (S17b-R001, R002, R003).
    ///
    /// # Errors
    /// Wrong architecture, missing keys or tensors (named), shape mismatches (named), unsupported features, and
    /// hyperparameters that cannot describe a runnable model.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if arch != ARCH {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let p = |s: &str| format!("{ARCH}.{s}");
        reject_unsupported_keys(set, &p)?;
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        // the fork's defaults: n_embd / n_head for the head widths, n_head for the kv heads
        let head_dim = read_head_dim(set, &p, "qwen3moe", n_embd, n_head)?;
        let n_expert_used = key_u(set, &p("expert_used_count"))?;
        let n_ff_exp = match opt_u(set, &p("expert_feed_forward_length"))? {
            Some(n) => n,
            // the fork's fallback when the expert width is not given
            None => key_u(set, &p("feed_forward_length"))?
                .checked_div(n_expert_used)
                .unwrap_or(0),
        };
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let hp = Qwen3MoeHparams {
            n_layer: key_u(set, &p("block_count"))?,
            n_embd,
            n_head,
            n_head_kv: opt_u(set, &p("attention.head_count_kv"))?.unwrap_or(n_head),
            head_dim,
            n_expert: key_u(set, &p("expert_count"))?,
            n_expert_used,
            n_ff_exp,
            rope_base: if set.get(&p("rope.freq_base")).is_some() {
                key_f(set, &p("rope.freq_base"))?
            } else {
                10_000.0
            },
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate()?;
        reject_unsupported_tensors(set, hp.n_layer)?;
        let rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;

        let (e, ne, nff) = (hp.n_embd, hp.n_expert, hp.n_ff_exp);
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        // tied embeddings (the fork's TENSOR_DUPLICATED) when the file has no output.weight
        let output = tied_output(set, tok_embd, e, hp.n_vocab)?;
        let dims = LayerDims {
            e,
            hd: hp.head_dim,
            nh: hp.n_head,
            nkv: hp.n_head_kv,
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(load_layer(set, il, dims, false, true, |t| {
                load_routed(set, t, e, nff, ne)
            })?);
        }
        let output_norm = f32_tensor(set, "output_norm.weight", e)?;
        Ok(Self::new(
            hp,
            STYLE,
            tok_embd,
            output_norm,
            output,
            layers,
            rope_scaling,
        ))
    }

    /// Diagnostic (S19-R079 bisect, `doc(hidden)`, not a path): layer `il` at `pos` on `hidden`, with the cache of `st`
    /// (as [`Self::forward_layers`] does for that layer; it writes the layer's cache at `pos`), and its router decision.
    /// The router logits and probabilities are the engine's own (`ffn_moe_logits`, `ffn_moe_probs`).
    ///
    /// # Errors
    /// [`ModelError`] when a value is not finite.
    #[doc(hidden)]
    pub fn layer_probe(
        &self,
        st: &mut SeqState,
        hidden: &[f32],
        il: usize,
        pos: u32,
    ) -> Result<LayerProbe, ModelError> {
        self.layer_probe_unchecked(st, hidden, il, pos)
    }
}
