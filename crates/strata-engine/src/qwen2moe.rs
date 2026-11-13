//! The `qwen2moe` model (spec S17c): plain grouped-query attention with optional QKV biases and NEOX RoPE (no QK-norm), then
//! a softmax-routed MoE feed-forward whose selected weights are not renormalised, plus a shared expert with a sigmoid gate.
//!
//! Reference: llama.cpp `src/models/qwen2moe.cpp` and `build_moe_ffn` with `norm_w = false` (MIT, see
//! `THIRD_PARTY_NOTICES.md`); the graph is re-derived from the spec, not copied. The layer loop, the forward passes and the
//! probes are [`crate::moe_lm`] (which also holds the bias add); the feature checks are [`crate::qwen3moe`]'s, the state
//! types [`crate::model`]'s, and the MoE arithmetic [`crate::moe`] (routed experts plus shared expert). `forward` runs one
//! token; `forward_batch` runs a chunk and is bit-identical to running its tokens one by one (S17c-R005).

use strata_gguf::GgufSet;

use crate::model::{
    ModelError, SeqState, Tracer, check_layer_count, dim_mul, f32_tensor, key_f, key_u, matrix,
};
use crate::moe::MoeWeights;
use crate::moe_lm::{
    Dims, HasDims, LayerDims, LayerProbe, MoeModel, Style, check_experts_and_rope, check_gqa,
    check_nonzero, load_layer, load_routed, read_head_dim,
};

use crate::qwen3moe::{opt_u, reject_unsupported_keys};
use crate::rope::read_rope_scaling;

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "qwen2moe";

/// The arithmetic of this family in the shared body: NEOX rope, no QK-norm, router weights not renormalised (llama.cpp
/// `build_moe_ffn` with `norm_w = false`), and a shared expert with a sigmoid gate.
const STYLE: Style = Style {
    neox: true,
    norm_topk: false,
    shared_expert: true,
};

/// Hyperparameters of a `qwen2moe` model (spec S17c, hparams table). The query and output projections are square
/// (`n_head * head_dim == n_embd`), and the rotated width is the head width.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2MoeHparams {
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
    /// Routed expert FFN width.
    pub n_ff_exp: usize,
    /// Shared expert FFN width.
    pub n_ff_shexp: usize,
    /// RoPE base.
    pub rope_base: f32,
    /// RMS epsilon.
    pub eps: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

impl Qwen2MoeHparams {
    /// Rejects values that would divide by zero, index out of range, or describe a graph the reference does not run
    /// (S17c-R001).
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        check_layer_count(self.n_layer)?;
        check_nonzero(&[
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.head_count_kv", self.n_head_kv),
            ("attention.key_length", self.head_dim),
            ("expert_count", self.n_expert),
            ("expert_used_count", self.n_expert_used),
            ("expert_feed_forward_length", self.n_ff_exp),
            ("expert_shared_feed_forward_length", self.n_ff_shexp),
            ("vocabulary size", self.n_vocab),
        ])?;
        check_gqa(self.n_head, self.n_head_kv)?;
        let q_width = dim_mul(
            "attention.head_count * attention.key_length",
            self.n_head,
            self.head_dim,
        )?;
        if q_width != self.n_embd {
            return Err(ModelError::Hparam(
                "attention.head_count * attention.key_length must equal embedding_length (the query and output \
                 projections are square in the reference)"
                    .to_owned(),
            ));
        }
        check_experts_and_rope(
            self.n_expert,
            self.n_expert_used,
            self.head_dim,
            self.eps,
            self.rope_base,
        )
    }
}

/// Tensors that exist in other files of this family or in other architectures, and change the arithmetic this engine does
/// not implement (S17c-R003). Their presence is an error, not an ignored extra.
fn reject_unsupported_tensors(set: &GgufSet, n_layer: usize) -> Result<(), ModelError> {
    for il in 0..n_layer {
        for s in [
            "attn_qkv.weight",
            "attn_output.bias",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
        ] {
            let name = format!("blk.{il}.{s}");
            if set.tensor_info(&name).is_some() {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name}: fused QKV, an output bias and QK-norm are not part of qwen2moe in this engine"
                )));
            }
        }
    }
    Ok(())
}

impl HasDims for Qwen2MoeHparams {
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

/// A loaded `qwen2moe` model borrowing the GGUF mapping: the shared [`MoeModel`] at qwen2moe's hyperparameters and MoE block
/// (a routed MoE with a sigmoid-gated shared expert).
pub type Qwen2Moe<'a> = MoeModel<'a, Qwen2MoeHparams, MoeWeights<'a>>;

impl<'a> Qwen2Moe<'a> {
    /// Binds the model's hyperparameters and tensors from `set` (S17c-R001, R002, R003).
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
        let head_dim = read_head_dim(set, &p, "qwen2moe", n_embd, n_head)?;
        let n_expert_used = key_u(set, &p("expert_used_count"))?;
        // the fork's fallbacks: routed width n_ff / n_expert_used, shared width n_ff (feed_forward_length)
        let n_ff_exp = match opt_u(set, &p("expert_feed_forward_length"))? {
            Some(n) => n,
            None => key_u(set, &p("feed_forward_length"))?
                .checked_div(n_expert_used)
                .unwrap_or(0),
        };
        let n_ff_shexp = match opt_u(set, &p("expert_shared_feed_forward_length"))? {
            Some(n) => n,
            None => key_u(set, &p("feed_forward_length"))?,
        };
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let hp = Qwen2MoeHparams {
            n_layer: key_u(set, &p("block_count"))?,
            n_embd,
            n_head,
            n_head_kv: opt_u(set, &p("attention.head_count_kv"))?.unwrap_or(n_head),
            head_dim,
            n_expert: key_u(set, &p("expert_count"))?,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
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

        let (e, ne, nff, nsh) = (hp.n_embd, hp.n_expert, hp.n_ff_exp, hp.n_ff_shexp);
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        // required: the reference has no tied-embedding fallback for this architecture (S17c, U8)
        let output = matrix(set, "output.weight", e, hp.n_vocab)?;
        let dims = LayerDims {
            e,
            hd: hp.head_dim,
            nh: hp.n_head,
            nkv: hp.n_head_kv,
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(load_layer(set, il, dims, true, false, |t| {
                let r = load_routed(set, t, e, nff, ne)?;
                Ok(MoeWeights {
                    router: r.router,
                    gate: r.gate,
                    up: r.up,
                    down: r.down,
                    sh_gate: matrix(set, &t("ffn_gate_shexp.weight"), e, nsh)?,
                    sh_up: matrix(set, &t("ffn_up_shexp.weight"), e, nsh)?,
                    sh_down: matrix(set, &t("ffn_down_shexp.weight"), nsh, e)?,
                    sh_gate_inp: f32_tensor(set, &t("ffn_gate_inp_shexp.weight"), e)?,
                })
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

    /// One layer on the caller's own input, in the shape the device tests compare against (S19-R083 (a), the role
    /// [`crate::qwen3moe::Qwen3Moe::layer_probe`] plays for that architecture): the attention output, the FFN input, the
    /// router's logits, probabilities, expert ids and weights, and the layer output. The CPU cache of `il` is filled from
    /// the same input, so a device layer fed its own output can be compared stage by stage.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    ///
    /// # Panics
    /// If `il` is outside `0..n_layer` or `hidden` is not `n_embd` long.
    pub fn layer_probe(
        &self,
        st: &mut SeqState,
        hidden: &[f32],
        il: usize,
        pos: u32,
    ) -> Result<LayerProbe, ModelError> {
        assert_eq!(hidden.len(), self.hp.n_embd, "hidden width");
        self.layer_probe_unchecked(st, hidden, il, pos)
    }

    /// [`Self::forward`] with the intermediate activations passed to `tr`, named as llama.cpp names its graph nodes
    /// (`attn_norm-N`, `Qcur-N` and `Kcur-N` after RoPE, `Vcur-N`, `kqv_out-N`, `ffn_inp-N`, `ffn_norm-N`,
    /// `ffn_moe_logits-N`, `ffn_moe_probs-N`, `ffn_moe_weights-N`, `ffn_moe_out-N` (routed sum), `ffn_shexp_gate_inp-N`
    /// (the shared gate's logit `z`), `ffn_shexp_gate-N` (the shared gate, `silu(z)/z` with the `z = 0` limit 0.5),
    /// `ffn_shexp-N`, `ffn_out-N`, `l_out-N`, `result_norm`, `result_output`). Tracing does not change the output
    /// (S17c-U12 diagnostics).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_traced(
        &self,
        st: &mut SeqState,
        token: u32,
        tr: &mut dyn Tracer,
    ) -> Result<Vec<f32>, ModelError> {
        self.forward_traced_with(st, token, tr, &mut |_, _, _| {})
    }
}
