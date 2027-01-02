//! The `llama` family with experts, i.e. Mixtral (spec S17d): plain grouped-query attention with optional QKV biases and
//! NORM RoPE (adjacent pairs, no QK-norm), then a softmax-routed MoE feed-forward whose selected weights are renormalised
//! to sum to one. No shared expert.
//!
//! Reference: llama.cpp `src/models/llama.cpp` (`llama_model_llama`, the MoE branch with `build_moe_ffn(norm_w = true)`),
//! `llama-model.cpp` (`llama_model_rope_type`: `LLM_ARCH_LLAMA` is `LLAMA_ROPE_TYPE_NORM`) and `llama-graph.cpp`
//! (`build_moe_ffn`), MIT, see `THIRD_PARTY_NOTICES.md`. The graph is re-derived from the spec, not copied. The layer loop,
//! the forward passes and the probes are [`crate::moe_lm`]; the feature checks are [`crate::qwen3moe`]'s, the state and
//! checkpoint types [`crate::model`]'s. `forward` runs one token; `forward_batch` runs a chunk and is bit-identical to
//! running its tokens one by one (S17d-R005).

use strata_gguf::{GgmlType, GgufSet, Value};

use crate::keys::Keys;
use crate::model::{ModelError, NoTrace, SeqState, check_layer_count, dim_mul, f32_tensor, matrix};
use crate::model_support::{check_head_kv, reject_zero};
use crate::moe::{ExpertSet, RoutedMoe};
use crate::moe_lm::{
    Dims, HasDims, LayerDims, LayerProbe, MoeModel, Style, check_experts_and_rope, dims_fn,
    load_layer, load_routed, read_head_dim, tied_output,
};

/// The `general.architecture` string this module loads (the dense family shares it; see [`crate::arch`]).
pub const ARCH: &str = "llama";

/// The arithmetic of this family in the shared body: NORM rope, no QK-norm, renormalised top-k, no shared expert.
/// `llama` always renormalises (llama.cpp calls `build_moe_ffn` with `norm_w = true`, and `expert_weights_norm` is never
/// read by the loader; S17d-U2).
const STYLE: Style = Style {
    neox: false,
    norm_topk: true,
    shared_expert: false,
};

/// Hyperparameters of a Mixtral model (spec S17d, hparams table).
#[derive(Debug, Clone, PartialEq)]
pub struct MixtralHparams {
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
    /// Expert FFN width (the reference reads `feed_forward_length` for it, S17d-R001).
    pub n_ff: usize,
    /// RoPE base.
    pub rope_base: f32,
    /// RMS epsilon.
    pub eps: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

impl MixtralHparams {
    /// The hyperparameters a file's metadata declares, validated.
    pub(crate) fn read(k: &Keys) -> Result<Self, ModelError> {
        if k.u_or("expert_count", 0)? == 0 {
            return Err(ModelError::Unsupported(DENSE.to_owned()));
        }
        k.refuse_arrays(&["expert_feed_forward_length"])?;
        reject_unsupported_mixtral_keys(k)?;
        let n_embd = k.u("embedding_length")?;
        let n_head = k.u("attention.head_count")?;
        // the reference's defaults: n_embd / n_head for the head widths, n_head for the kv heads
        let head_dim = read_head_dim(k, "mixtral", n_embd, n_head)?;
        let hp = Self {
            n_layer: k.u("block_count")?,
            n_embd,
            n_head,
            n_head_kv: k.u_or("attention.head_count_kv", n_head)?,
            head_dim,
            n_expert: k.u("expert_count")?,
            n_expert_used: k.u("expert_used_count")?,
            // the reference reads the expert width from feed_forward_length (its expert_feed_forward_length is not read
            // for llama; S17d-U4)
            n_ff: k.u("feed_forward_length")?,
            rope_base: k.f_or("rope.freq_base", 10_000.0)?,
            eps: k.f("attention.layer_norm_rms_epsilon")?,
            n_vocab: k.vocab()?,
        };
        hp.validate()?;
        Ok(hp)
    }

    /// Rejects values that would divide by zero, index out of range, or describe a graph the reference does not run
    /// (S17d-R001). Unlike `qwen2moe`, the query and output projections need not be square: the reference allocates
    /// them as `n_head * head_dim` wide.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        check_layer_count(self.n_layer)?;
        reject_zero(&[
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.head_count_kv", self.n_head_kv),
            ("attention.key_length", self.head_dim),
            ("expert_count", self.n_expert),
            ("expert_used_count", self.n_expert_used),
            ("feed_forward_length", self.n_ff),
            ("vocabulary size", self.n_vocab),
        ])?;
        check_head_kv(self.n_head, self.n_head_kv)?;
        // the query and output projections are `n_head * head_dim` wide (moe_lm::Layer::bind)
        dim_mul(
            "attention.head_count * attention.key_length",
            self.n_head,
            self.head_dim,
        )?;
        check_experts_and_rope(
            self.n_expert,
            self.n_expert_used,
            self.head_dim,
            self.eps,
            self.rope_base,
        )
    }
}

/// The per-expert name of expert `ex` of the stack `blk.N.ffn_X_exps.weight` (the old llama.cpp Mixtral layout,
/// S17d-R013): `blk.N.ffn_X.E.weight`. `None` for a name that is not such a stack.
#[must_use]
pub fn per_expert_name(stacked: &str, ex: usize) -> Option<String> {
    let stem = stacked.strip_suffix("_exps.weight")?;
    Some(format!("{stem}.{ex}.weight"))
}

/// Whether `name` holds routed-expert weights in either layout: an `_exps` tensor, or one expert's
/// `ffn_{gate,up,down}.E.{weight,bias,scale}` (S17d-R018). The memory budgets count these apart from the fixed weights.
#[must_use]
pub fn is_routed_expert_tensor(name: &str) -> bool {
    if name.contains("_exps.") {
        return true;
    }
    let mut parts = name.rsplit('.').skip(1);
    let (Some(ex), Some(stem)) = (parts.next(), parts.next()) else {
        return false;
    };
    matches!(stem, "ffn_gate" | "ffn_up" | "ffn_down")
        && !ex.is_empty()
        && ex.bytes().all(|b| b.is_ascii_digit())
}

/// The routed half of a Mixtral layer in either file layout (S17d-R013): the stacks `ffn_{gate,up,down}_exps.weight` (the
/// default, [`load_routed`]), or one tensor per expert `ffn_{gate,up,down}.E.weight`, each kept as its own slice of the file.
/// The per-expert layout is read when `ffn_gate.0.weight` is present; a file with both layouts is refused.
fn load_routed_mixtral<'a>(
    set: &'a GgufSet,
    t: &dyn Fn(&str) -> String,
    e: usize,
    nff: usize,
    ne: usize,
) -> Result<RoutedMoe<'a>, ModelError> {
    let has = |name: &str| set.tensor_info(&t(name)).is_some();
    let per_expert = ["ffn_gate", "ffn_up", "ffn_down"]
        .iter()
        .any(|s| has(&format!("{s}.0.weight")));
    if !per_expert {
        return load_routed(set, t, e, nff, ne);
    }
    if let Some(stack) = ["ffn_gate", "ffn_up", "ffn_down"]
        .iter()
        .map(|s| format!("{s}_exps.weight"))
        .find(|n| has(n))
    {
        return Err(ModelError::Unsupported(format!(
            "{} has both the stacked experts and one tensor per expert",
            t(&stack)
        )));
    }
    // one set of expert matrices `{stem}.{ex}.weight`, each `rows x cols`; all the same type
    let parts = |stem: &str, rows: usize, cols: usize| -> Result<ExpertSet<'a>, ModelError> {
        let mut ty: Option<GgmlType> = None;
        let mut blocks = Vec::with_capacity(ne);
        for ex in 0..ne {
            let name = per_expert_name(&t(&format!("{stem}_exps.weight")), ex)
                .ok_or_else(|| ModelError::Hparam(format!("{stem}: no experts")))?;
            let v = set.view(&name, &[cols, rows], strata_gguf::Dims::Padded)?;
            if *ty.get_or_insert(v.ty) != v.ty {
                return Err(ModelError::Unsupported(format!(
                    "{stem}: the experts have different types"
                )));
            }
            blocks.push(v.data);
        }
        let ty = ty.ok_or_else(|| ModelError::Hparam(format!("{stem}: no experts")))?;
        Ok(ExpertSet::per_expert(blocks, ty, rows, cols)?)
    };
    Ok(RoutedMoe {
        router: matrix(set, &t("ffn_gate_inp.weight"), e, ne)?,
        gate: parts("ffn_gate", nff, e)?,
        up: parts("ffn_up", nff, e)?,
        down: parts("ffn_down", e, nff)?,
    })
}

/// The message for a `llama` file without experts (S17d-R001).
const DENSE: &str = "dense llama not supported yet: this file has no llama.expert_count > 0, so it is a dense llama, \
     which this engine does not run (only the mixture-of-experts llama, Mixtral, is implemented)";

/// Refuses the GGUF keys whose values the reference never reads, when they declare something other than what the graph
/// does (S17d-R003). The reference ignores them and runs the default; this engine refuses a file that sets them, so
/// it is never run as a different model than its author wrote.
fn reject_unsupported_mixtral_keys(k: &Keys) -> Result<(), ModelError> {
    if k.f_or("expert_weights_scale", 0.0)? != 0.0 {
        let scale = k.name("expert_weights_scale");
        return Err(ModelError::Unsupported(format!(
            "{scale} is set: the router scale is not implemented (the reference never reads it; S17d-U3)"
        )));
    }
    if matches!(k.get("expert_weights_norm"), Some(Value::Bool(false))) {
        let norm = k.name("expert_weights_norm");
        return Err(ModelError::Unsupported(format!(
            "{norm} = false: unnormalised routing is not the llama graph (the reference always renormalises; S17d-U2)"
        )));
    }
    if k.u_or("expert_gating_func", 1)? != 1 {
        let gating = k.name("expert_gating_func");
        return Err(ModelError::Unsupported(format!(
            "{gating} is not softmax (1): only the softmax gate is implemented (S17d-U3)"
        )));
    }
    Ok(())
}

/// Tensors that the reference loads and applies, or that change the arithmetic this engine does not implement (S17d-R003).
/// Their presence is an error, not an ignored extra.
fn reject_unsupported_tensors(k: &Keys, n_layer: usize) -> Result<(), ModelError> {
    k.refuse_tensors(
        n_layer,
        &[
            "attn_qkv.weight",
            "attn_output.bias",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "rope_freqs.weight",
            "rope_factors_long.weight",
            "rope_factors_short.weight",
            "ffn_gate_up_exps.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_inp_shexp.weight",
            // per-tensor and per-expert scales: the reference multiplies by them in the graph
            "attn_q.scale",
            "attn_k.scale",
            "attn_v.scale",
            "attn_output.scale",
            "ffn_gate_exps.scale",
            "ffn_up_exps.scale",
            "ffn_down_exps.scale",
            "ffn_gate_inp.bias",
        ],
        "fused QKV, output bias, QK-norm, RoPE factors, shared expert, scales and router bias \
                     are not part of the mixtral graph in this engine",
    )
}

/// The routing probe of [`Mixtral::forward_traced`]: called with `(layer, selected experts, their weights)`.
pub type RouteProbe<'a> = dyn FnMut(usize, &[usize], &[f32]) + 'a;

impl HasDims for MixtralHparams {
    dims_fn!();
}

/// A loaded Mixtral model borrowing the GGUF mapping: the shared [`MoeModel`] at Mixtral's hyperparameters and routed MoE.
pub type Mixtral<'a> = MoeModel<'a, MixtralHparams, RoutedMoe<'a>>;

impl<'a> Mixtral<'a> {
    /// Binds the model's hyperparameters and tensors from `set` (S17d-R001, R002, R003).
    ///
    /// # Errors
    /// Wrong architecture or a dense llama (named), missing keys or tensors (named), shape mismatches (named),
    /// unsupported features, and hyperparameters that cannot describe a runnable model.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        let k = Keys::of(set, &[ARCH])?;
        let hp = MixtralHparams::read(&k)?;
        reject_unsupported_tensors(&k, hp.n_layer)?;
        let rope_scaling = k.rope_scaling(hp.rope_base)?;

        let (e, ne, nff) = (hp.n_embd, hp.n_expert, hp.n_ff);
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        // untied when the file has output.weight; otherwise the reference's TENSOR_DUPLICATED fallback (the input table)
        let output = tied_output(set, tok_embd, e, hp.n_vocab)?;
        let dims = LayerDims {
            e,
            hd: hp.head_dim,
            nh: hp.n_head,
            nkv: hp.n_head_kv,
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(load_layer(set, il, dims, true, false, |t| {
                load_routed_mixtral(set, t, e, nff, ne)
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

    /// [`Self::forward`] with a probe: `on_route(layer, experts, weights)` is called once per layer with the selected
    /// experts (descending probability) and their normalised weights, exactly as the expert sum uses them (S17d-U6
    /// diagnostics; the output is the same whatever the probe does).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_traced(
        &self,
        st: &mut SeqState,
        token: u32,
        on_route: &mut RouteProbe<'_>,
    ) -> Result<Vec<f32>, ModelError> {
        self.forward_traced_with(st, token, &mut NoTrace, on_route)
    }

    /// One layer on the caller's own input, in the shape the device tests compare against (S19-R083 (a), the role
    /// [`crate::qwen3moe::Qwen3Moe::layer_probe`] plays for that architecture): the attention output, the FFN input, the
    /// router's logits, probabilities, expert ids and weights, and the layer output.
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
}
