//! The shared body of the three attention-only MoE models: `mixtral` (`llama` with experts), `qwen2moe` and `qwen3moe`.
//!
//! [`MoeModel`] is the one struct the three models are built on: its hyperparameters `hp` (each model's own struct), its
//! weights and its per-layer plan. `mixtral::Mixtral`, `qwen2moe::Qwen2Moe` and `qwen3moe::Qwen3Moe` are type aliases of it
//! at their own hyperparameters and MoE block. The methods every model shares are defined once here; `load`, the traced
//! forward pass and the layer probe are the models' own, and call the shared bodies under `pub(crate)` names.
//!
//! The arithmetic and its order are those of the three models' former separate copies, so the logits are bit-identical.
//! What differs between them is given by [`Style`], by the [`MoeBlock`] of each layer and by [`HasDims`].
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use std::ops::Range;

use crate::attention::{AttnShape, KvCache, KvFormat};
use crate::blocks::{
    AttnDims, AttnLayer, UngatedQk, attn_batch_layers, attn_token_layers, attn_ungated_token,
};
use crate::layer_plan::{Ffn as PlanFfn, LayerKind, LayerPlan, Mixer, Residual};
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, NoTrace, SeqState, Tracer, ensure_finite, experts, f32_tensor, matrix,
};
use crate::model_support::set_rope_scaling_fn;
use crate::moe::{
    DenseFfn, MoeTrace, MoeWeights, RoutedMoe, moe_forward_batch_probed_with,
    moe_forward_batch_routed_probed_with, moe_forward_routed_with, moe_forward_with,
};
use crate::ops::{dot, rms_norm_weighted};
use crate::qwen3moe::opt_u;
use crate::rope::RopeScaling;
use strata_gguf::GgufSet;

/// The values of one layer from a model's `layer_probe` (diagnostic).
#[derive(Clone, Debug, Default)]
pub struct LayerProbe {
    /// The attention output plus the layer input (the FFN residual) `[n_embd]`.
    pub mixed: Vec<f32>,
    /// The FFN input after RMS norm `[n_embd]`.
    pub h2: Vec<f32>,
    /// Router logits `[n_expert]`.
    pub router_logits: Vec<f32>,
    /// Router probabilities `[n_expert]` (after the softmax).
    pub probs: Vec<f32>,
    /// The selected experts, in selection order.
    pub ids: Vec<usize>,
    /// The selected weights (normalised, as the engine does).
    pub weights: Vec<f32>,
    /// The layer output `[n_embd]`.
    pub out: Vec<f32>,
    /// The attention output before the output projection `[n_head * head_dim]`.
    pub att: Vec<f32>,
}

/// The route probe of the shared body: called with `(layer, selected experts, their weights)` after each layer's expert sum.
pub type RouteFn<'a> = dyn FnMut(usize, &[usize], &[f32]) + 'a;

/// What differs between the three models in the shared body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Style {
    /// NEOX rope (`qwen2moe`, `qwen3moe`); NORM rope otherwise (`mixtral`). Layers with a QK-norm always use NEOX.
    pub neox: bool,
    /// The selected router weights are divided by their sum (`mixtral`, `qwen3moe`; not `qwen2moe`).
    pub norm_topk: bool,
    /// The layers carry a shared expert with a sigmoid gate (`qwen2moe` only).
    pub shared_expert: bool,
}

/// The sizes the shared body reads from a model's hyperparameters.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert_used: usize,
    pub n_vocab: usize,
    pub eps: f32,
}

impl Dims {
    fn attn(self) -> AttnDims {
        AttnDims {
            n_embd: self.n_embd,
            n_head: self.n_head,
            n_head_kv: self.n_head_kv,
            head_dim: self.head_dim,
            eps: self.eps,
        }
    }
}

/// A model's hyperparameters as the shared body reads them. Read on every call, so a changed `hp` is seen.
pub trait HasDims {
    /// The sizes the shared body reads.
    fn dims(&self) -> Dims;
}

/// Generates `HasDims::dims` for a hyperparameter struct whose fields are named like [`Dims`]'s: the body `mixtral`,
/// `qwen2moe` and `qwen3moe` had three times.
macro_rules! dims_fn {
    () => {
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
    };
}

pub(crate) use dims_fn;

/// The MoE block of one layer: the routed experts, with or without a shared expert. The three models implement it for
/// their own weight type ([`RoutedMoe`] for `mixtral` and `qwen3moe`, [`MoeWeights`] for `qwen2moe`).
pub trait MoeBlock {
    /// The routed half (router and experts), as the device paths and the diagnostics read it; `None` for a dense FFN.
    fn routed_part(&self) -> Option<RoutedMoe<'_>>;
    /// One token: writes the FFN output to `out` and returns the selected experts and their weights.
    fn token(
        &self,
        x: &[f32],
        n_used: usize,
        norm: bool,
        out: &mut [f32],
        tr: MoeTrace,
    ) -> (Vec<usize>, Vec<f32>);
    /// `t` tokens (`xs` and `out` are `t * n_embd`), each bit-identical to [`MoeBlock::token`] on its own.
    fn batch(
        &self,
        xs: &[f32],
        t: usize,
        n_used: usize,
        norm: bool,
        out: &mut [f32],
        on_pass: &mut dyn FnMut(usize, usize),
    );
    /// The shared expert's scalar gate vector, when the block has one (traced by `qwen2moe` only).
    fn shared_gate_input(&self) -> Option<&[f32]> {
        None
    }
    /// The block is a dense SwiGLU, not routed experts.
    fn is_dense(&self) -> bool {
        false
    }
}

impl MoeBlock for RoutedMoe<'_> {
    fn routed_part(&self) -> Option<RoutedMoe<'_>> {
        Some(*self)
    }

    fn token(
        &self,
        x: &[f32],
        n_used: usize,
        norm: bool,
        out: &mut [f32],
        tr: MoeTrace,
    ) -> (Vec<usize>, Vec<f32>) {
        moe_forward_routed_with(self, x, n_used, norm, out, tr)
    }

    fn batch(
        &self,
        xs: &[f32],
        t: usize,
        n_used: usize,
        norm: bool,
        out: &mut [f32],
        on_pass: &mut dyn FnMut(usize, usize),
    ) {
        moe_forward_batch_routed_probed_with(self, xs, t, n_used, norm, out, on_pass);
    }
}

impl MoeBlock for MoeWeights<'_> {
    fn routed_part(&self) -> Option<RoutedMoe<'_>> {
        Some(self.routed())
    }

    fn token(
        &self,
        x: &[f32],
        n_used: usize,
        norm: bool,
        out: &mut [f32],
        tr: MoeTrace,
    ) -> (Vec<usize>, Vec<f32>) {
        moe_forward_with(self, x, n_used, norm, out, tr)
    }

    fn batch(
        &self,
        xs: &[f32],
        t: usize,
        n_used: usize,
        norm: bool,
        out: &mut [f32],
        on_pass: &mut dyn FnMut(usize, usize),
    ) {
        moe_forward_batch_probed_with(self, xs, t, n_used, norm, out, on_pass);
    }

    fn shared_gate_input(&self) -> Option<&[f32]> {
        Some(&self.sh_gate_inp)
    }
}

/// One layer's weights of the shared body.
pub struct Layer<'a, F> {
    /// `attn_norm.weight`.
    pub attn_norm: Vec<f32>,
    /// The query, key, value and output projections.
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub v: Matrix<'a>,
    pub o: Matrix<'a>,
    /// Optional projection biases (each present or absent on its own, as in llama.cpp `build_qkv`).
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    /// Per-head RMS norm weights of the query and the key, when the layer has them (`qwen3moe`).
    pub qk_norm: Option<(Vec<f32>, Vec<f32>)>,
    /// `ffn_norm.weight`.
    pub ffn_norm: Vec<f32>,
    /// The layer's MoE block.
    pub moe: F,
}

/// A loaded attention-only MoE model: its hyperparameters `hp`, its weights and its per-layer plan. The three models are
/// aliases of this type at their own `H` and `F` (see the module docs).
pub struct MoeModel<'a, H, F> {
    /// Hyperparameters.
    pub hp: H,
    style: Style,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a, F>>,
    /// The per-layer plan (S17-R002), built once at load from `layers`; nothing changes the layer kinds after load.
    plan: LayerPlan,
    /// The rope scaling the file carries (spec S20); flags/config replace it before any token runs.
    rope_scaling: RopeScaling,
}

fn build_plan<F: MoeBlock>(style: Style, layers: &[Layer<'_, F>]) -> LayerPlan {
    LayerPlan {
        layers: layers
            .iter()
            .map(|l| LayerKind {
                mixer: Mixer::Attention {
                    gated: false,
                    qk_norm: l.qk_norm.is_some(),
                    bias: l.bq.is_some() || l.bk.is_some() || l.bv.is_some(),
                    sparse: false,
                },
                residual: Residual::Plain,
                ffn: PlanFfn {
                    shared_expert: style.shared_expert && !l.moe.is_dense(),
                    shared_gate: style.shared_expert && !l.moe.is_dense(),
                    dense: l.moe.is_dense(),
                },
                ple: false,
            })
            .collect(),
    }
}

/// Adds a bias vector to every `b.len()`-long row of `x` (the query, key or value projection of one token or of a chunk).
pub(crate) fn add_bias(x: &mut [f32], b: &Option<Vec<f32>>) {
    if let Some(b) = b {
        for row in x.chunks_mut(b.len()) {
            for (v, &bv) in row.iter_mut().zip(b) {
                *v += bv;
            }
        }
    }
}

/// Calls `tr` with the routed-MoE trace points of one layer, named as llama.cpp names its graph nodes. Does nothing when
/// the tracer is off.
fn trace_moe(tr: &mut dyn Tracer, il: usize, name: &str, d: &[f32]) {
    if !tr.enabled() {
        return;
    }
    match name {
        "ffn_moe_logits" | "ffn_moe_probs" => tr.trace(&format!("{name}-{il}"), d),
        "ffn_moe_weights_norm" => tr.trace(&format!("ffn_moe_weights-{il}"), d),
        "ffn_moe_routed" => tr.trace(&format!("ffn_moe_out-{il}"), d),
        "shared_expert_gate_sigmoid" => tr.trace(&format!("ffn_shexp_gate-{il}"), d),
        "ffn_shexp" => tr.trace(&format!("ffn_shexp-{il}"), d),
        // per-expert gate, up, swiglu and down outputs: not compared with llama.cpp
        _ => {}
    }
}

/// The first zero-valued size of a model's `validate` (the first check of each model, S17b/c/d-R001).
pub(crate) fn check_nonzero(fields: &[(&str, usize)]) -> Result<(), ModelError> {
    if let Some((name, _)) = fields.iter().find(|(_, v)| *v == 0) {
        return Err(ModelError::Hparam(format!("{name} is zero")));
    }
    Ok(())
}

/// The grouped-query check of a model's `validate`.
pub(crate) fn check_gqa(n_head: usize, n_head_kv: usize) -> Result<(), ModelError> {
    if !n_head.is_multiple_of(n_head_kv) {
        return Err(ModelError::Hparam(
            "attention.head_count is not a multiple of head_count_kv".to_owned(),
        ));
    }
    Ok(())
}

/// The expert-count, rotated-width, epsilon and rope-base checks of a model's `validate`.
pub(crate) fn check_experts_and_rope(
    n_expert: usize,
    n_expert_used: usize,
    head_dim: usize,
    eps: f32,
    rope_base: f32,
) -> Result<(), ModelError> {
    if n_expert_used > n_expert {
        return Err(ModelError::Hparam(
            "expert_used_count exceeds expert_count".to_owned(),
        ));
    }
    if !head_dim.is_multiple_of(2) {
        return Err(ModelError::Hparam(
            "attention.key_length (the rotated width) must be even".to_owned(),
        ));
    }
    if !(eps.is_finite() && eps > 0.0 && rope_base.is_finite() && rope_base > 0.0) {
        return Err(ModelError::Hparam(
            "rms epsilon and rope base must be positive and finite".to_owned(),
        ));
    }
    Ok(())
}

/// The head width of a model from its keys (the reference's defaults: `n_embd / n_head`), with the checks that the value
/// width equals it and the rotated width is the head width. `label` names the model in the messages.
pub(crate) fn read_head_dim(
    set: &GgufSet,
    p: &dyn Fn(&str) -> String,
    label: &str,
    n_embd: usize,
    n_head: usize,
) -> Result<usize, ModelError> {
    let default_head = n_embd.checked_div(n_head).unwrap_or(0);
    let head_dim = opt_u(set, &p("attention.key_length"))?.unwrap_or(default_head);
    let value_len = opt_u(set, &p("attention.value_length"))?.unwrap_or(default_head);
    if value_len != head_dim {
        return Err(ModelError::Hparam(format!(
            "attention.value_length ({value_len}) must equal attention.key_length ({head_dim}) for {label}"
        )));
    }
    let n_rot = opt_u(set, &p("rope.dimension_count"))?.unwrap_or(head_dim);
    if n_rot != head_dim {
        return Err(ModelError::Hparam(format!(
            "rope.dimension_count ({n_rot}) must equal attention.key_length ({head_dim}) for {label}"
        )));
    }
    Ok(head_dim)
}

/// The sizes of one layer's attention projections.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LayerDims {
    /// Model width.
    pub e: usize,
    /// Head width.
    pub hd: usize,
    /// Query heads.
    pub nh: usize,
    /// Key/value heads.
    pub nkv: usize,
}

/// Loads one layer. The tensors are read in the order attn_norm, q, k, v, o, the biases (`biases`), the QK-norm weights
/// (`qk_norm`), ffn_norm, then the MoE block as `moe` reads it (`t` names the layer's tensors).
pub(crate) fn load_layer<'a, F>(
    set: &'a GgufSet,
    il: usize,
    d: LayerDims,
    biases: bool,
    qk_norm: bool,
    moe: impl FnOnce(&dyn Fn(&str) -> String) -> Result<F, ModelError>,
) -> Result<Layer<'a, F>, ModelError> {
    let t = |s: &str| format!("blk.{il}.{s}");
    let (e, hd, nh, nkv) = (d.e, d.hd, d.nh, d.nkv);
    let bias = |name: &str, len: usize| -> Result<Option<Vec<f32>>, ModelError> {
        if set.tensor_info(name).is_some() {
            f32_tensor(set, name, len).map(Some)
        } else {
            Ok(None)
        }
    };
    let attn_norm = f32_tensor(set, &t("attn_norm.weight"), e)?;
    let q = matrix(set, &t("attn_q.weight"), e, nh * hd)?;
    let k = matrix(set, &t("attn_k.weight"), e, nkv * hd)?;
    let v = matrix(set, &t("attn_v.weight"), e, nkv * hd)?;
    let o = matrix(set, &t("attn_output.weight"), nh * hd, e)?;
    let (bq, bk, bv) = if biases {
        (
            bias(&t("attn_q.bias"), nh * hd)?,
            bias(&t("attn_k.bias"), nkv * hd)?,
            bias(&t("attn_v.bias"), nkv * hd)?,
        )
    } else {
        (None, None, None)
    };
    let qk_norm = if qk_norm {
        Some((
            f32_tensor(set, &t("attn_q_norm.weight"), hd)?,
            f32_tensor(set, &t("attn_k_norm.weight"), hd)?,
        ))
    } else {
        None
    };
    let ffn_norm = f32_tensor(set, &t("ffn_norm.weight"), e)?;
    let moe = moe(&t)?;
    Ok(Layer {
        attn_norm,
        q,
        k,
        v,
        o,
        bq,
        bk,
        bv,
        qk_norm,
        ffn_norm,
        moe,
    })
}

/// The routed half of an MoE layer as the file names it (router, then the three expert stacks).
pub(crate) fn load_routed<'a>(
    set: &'a GgufSet,
    t: &dyn Fn(&str) -> String,
    e: usize,
    nff: usize,
    ne: usize,
) -> Result<RoutedMoe<'a>, ModelError> {
    Ok(RoutedMoe {
        router: matrix(set, &t("ffn_gate_inp.weight"), e, ne)?,
        gate: experts(set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
        up: experts(set, &t("ffn_up_exps.weight"), e, nff, ne)?,
        down: experts(set, &t("ffn_down_exps.weight"), nff, e, ne)?,
    })
}

/// A dense SwiGLU of a layer: `ffn_{gate,up,down}{suffix}.weight`, `nff` wide.
pub(crate) fn load_dense<'a>(
    set: &'a GgufSet,
    t: &dyn Fn(&str) -> String,
    suffix: &str,
    e: usize,
    nff: usize,
) -> Result<DenseFfn<'a>, ModelError> {
    let name = |s: &str| t(&format!("ffn_{s}{suffix}.weight"));
    Ok(DenseFfn {
        gate: matrix(set, &name("gate"), e, nff)?,
        up: matrix(set, &name("up"), e, nff)?,
        down: matrix(set, &name("down"), nff, e)?,
    })
}

/// The output matrix when the file has `output.weight`, else the input table (the reference's tied-embedding fallback).
pub(crate) fn tied_output<'a>(
    set: &'a GgufSet,
    tok_embd: Matrix<'a>,
    e: usize,
    n_vocab: usize,
) -> Result<Matrix<'a>, ModelError> {
    if set.tensor_info("output.weight").is_some() {
        matrix(set, "output.weight", e, n_vocab)
    } else {
        Ok(tok_embd)
    }
}

impl<'a, H, F: MoeBlock> MoeModel<'a, H, F> {
    /// Assembles the model from its hyperparameters and loaded tensors, and builds its plan.
    #[allow(clippy::too_many_arguments)] // the model's fields: hyperparameters, style, three tensors, layers, rope
    pub(crate) fn new(
        hp: H,
        style: Style,
        tok_embd: Matrix<'a>,
        output_norm: Vec<f32>,
        output: Matrix<'a>,
        layers: Vec<Layer<'a, F>>,
        rope_scaling: RopeScaling,
    ) -> Self {
        let plan = build_plan(style, &layers);
        Self {
            hp,
            style,
            tok_embd,
            output_norm,
            output,
            layers,
            plan,
            rope_scaling,
        }
    }
}

impl<'a, H: HasDims, F: MoeBlock> MoeModel<'a, H, F> {
    /// The rope scaling the file carries (spec S20), before any flag/config override.
    #[must_use]
    pub fn rope_scaling(&self) -> RopeScaling {
        self.rope_scaling
    }

    set_rope_scaling_fn! {
    /// Replaces the file's rope scaling with the configuration resolved from the flags and the config file
    /// (spec S20). Must be called before any token is run: the KV cache stores keys after rotation.
    }

    /// The per-layer structure as data (S17-R002, pass 6; see [`crate::layer_plan`]): ungated attention with QK-norm where
    /// the model has it, the QKV biases where the file has them, plain residuals, and a routed MoE (with a sigmoid-gated
    /// shared expert for `qwen2moe` only).
    #[must_use]
    pub fn layer_plan(&self) -> LayerPlan {
        self.plan.clone()
    }

    /// A fresh sequence state (every layer a KV cache) with the given storage format.
    #[must_use]
    pub fn new_state_with(&self, kv: KvFormat) -> SeqState {
        SeqState {
            pos: 0,
            layers: (0..self.hp.dims().n_layer)
                .map(|_| LayerState::Attn(KvCache::new(kv)))
                .collect(),
        }
    }

    /// A fresh sequence state with full-precision KV.
    #[must_use]
    pub fn new_state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }

    /// The embedding row of `token`, the first step of [`Self::forward`] (S19-R061).
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed).
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        let d = self.hp.dims();
        if token as usize >= d.n_vocab {
            return Err(ModelError::BadToken(token));
        }
        let mut x = vec![0f32; d.n_embd];
        self.tok_embd.row_into(token as usize, &mut x);
        Ok(x)
    }

    /// Runs the layers in `layers` (half-open) on the residual `hidden` of the token at position `pos`, appending that
    /// token's key and value to the KV caches of those layers only (S19-R061). Does not advance `st.pos`: the caller
    /// advances it once per token. With `0..n_layer` this is the layer loop of [`Self::forward`].
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    ///
    /// # Panics
    /// If `layers` is not inside `0..n_layer`, or `hidden` is not `n_embd` long.
    pub fn forward_layers(
        &self,
        st: &mut SeqState,
        hidden: Vec<f32>,
        layers: Range<usize>,
        pos: u32,
    ) -> Result<Vec<f32>, ModelError> {
        self.run_layers(st, hidden, layers, pos, &mut NoTrace, &mut |_, _, _| {})
    }

    /// The output norm and the output matrix on the residual `hidden` after the last layer: the logits (S19-R061).
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    pub fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        self.head_traced(hidden, &mut NoTrace)
    }

    /// Runs one token through the model and returns the logits (S17b, S17c, S17d: the one-token path). This is
    /// [`Self::embed`], then [`Self::forward_layers`] over all layers, then [`Self::head`].
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed); [`ModelError::NonFinite`] (the state must then be discarded or
    /// restored from a checkpoint).
    pub fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
        self.forward_traced_with(st, token, &mut NoTrace, &mut |_, _, _| {})
    }

    /// Layer `il`'s routed experts as the CPU's own [`crate::moe::RoutedMoe`] (ADR 0018 slice 4: the host completes the
    /// experts a partially resident device layer does not hold).
    #[must_use]
    pub fn routed_moe(&self, il: usize) -> Option<RoutedMoe<'_>> {
        self.layers.get(il).and_then(|l| l.moe.routed_part())
    }

    /// Runs `tokens` as one chunk and returns the logits after the last one (S17b-R005, S17c-R005, S17d-R005:
    /// bit-identical to feeding the tokens one by one with [`Self::forward`]).
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed); [`ModelError::NonFinite`] as
    /// [`Self::forward`].
    pub fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.run_batch(st, tokens, false)
    }

    /// As [`Self::forward_batch`], returning the logits after every token, row after row (`tokens.len() * n_vocab`).
    ///
    /// # Errors
    /// As [`Self::forward_batch`].
    pub fn forward_batch_all(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.run_batch(st, tokens, true)
    }

    /// Layer `il`'s weights as [`attn_token_layers`] reads them.
    fn attn_layer(&self, il: usize) -> AttnLayer<'_> {
        let l = &self.layers[il];
        AttnLayer {
            attn_norm: &l.attn_norm,
            q: &l.q,
            k: &l.k,
            v: &l.v,
            o: &l.o,
            bq: l.bq.as_deref(),
            bk: l.bk.as_deref(),
            bv: l.bv.as_deref(),
            ffn_norm: &l.ffn_norm,
        }
    }

    /// Rotates (or QK-norms and rotates) one token's raw projections `(q, k, v)` with the layer's rope style, appends its
    /// key and value to `cache`, and writes the attention output (`n_head * head_dim`) to `att`. The rotated query and key
    /// are traced (`Qcur-N`, `Kcur-N`) when `tr` is on.
    #[allow(clippy::too_many_arguments)] // the arm: dims, layer, cache, position, the three projections, output, tracer
    fn attend_token(
        &self,
        d: Dims,
        il: usize,
        layer: &Layer<'a, F>,
        cache: &mut KvCache,
        pos: u32,
        (qraw, kraw, vraw): (&[f32], &[f32], &[f32]),
        att: &mut [f32],
        tr: &mut dyn Tracer,
    ) {
        let qk = match &layer.qk_norm {
            Some((q_norm, k_norm)) => UngatedQk::NormNeox {
                q_norm,
                k_norm,
                eps: d.eps,
            },
            None if self.style.neox => UngatedQk::Neox,
            None => UngatedQk::Norm,
        };
        attn_ungated_token(
            &AttnShape {
                n_head: d.n_head,
                n_kv_head: d.n_head_kv,
                head_dim: d.head_dim,
            },
            cache,
            qk,
            &self.rope_scaling,
            pos,
            (qraw, kraw, vraw),
            |q, k| {
                if tr.enabled() {
                    tr.trace(&format!("Qcur-{il}"), q);
                    tr.trace(&format!("Kcur-{il}"), k);
                }
            },
            att,
        );
    }

    /// The layer loop of the one-token path: [`attn_token_layers`] over `layers` with the trace points of the models,
    /// calling `on_route(layer, experts, weights)` after each layer's expert sum, before that sum is checked for finite
    /// values. Does not advance `st.pos`.
    #[allow(clippy::too_many_arguments)] // the loop: state, input, range, position, tracer, route probe
    fn run_layers(
        &self,
        st: &mut SeqState,
        hidden: Vec<f32>,
        layers: Range<usize>,
        pos: u32,
        tr: &mut dyn Tracer,
        on_route: &mut RouteFn<'_>,
    ) -> Result<Vec<f32>, ModelError> {
        let d = self.hp.dims();
        let norm = self.style.norm_topk;
        attn_token_layers(
            &self.plan,
            d.attn(),
            |il| self.attn_layer(il),
            &mut st.layers,
            hidden,
            layers,
            pos,
            |il, cache, pos, qkv, att, tr| {
                self.attend_token(d, il, &self.layers[il], cache, pos, qkv, att, tr);
            },
            |il, cur, ffn, tr| {
                let layer = &self.layers[il];
                if tr.enabled()
                    && let Some(gate_inp) = layer.moe.shared_gate_input()
                {
                    tr.trace(&format!("ffn_shexp_gate_inp-{il}"), &[dot(gate_inp, cur)]);
                }
                let (sel, weights) =
                    layer
                        .moe
                        .token(cur, d.n_expert_used, norm, ffn, &mut |name, data| {
                            trace_moe(tr, il, name, data)
                        });
                on_route(il, &sel, &weights);
            },
            tr,
        )
    }

    /// The output norm and the output matrix, with the `result_norm` and `result_output` trace points.
    fn head_traced(&self, hidden: &[f32], tr: &mut dyn Tracer) -> Result<Vec<f32>, ModelError> {
        let d = self.hp.dims();
        let mut cur = vec![0f32; d.n_embd];
        rms_norm_weighted(hidden, &self.output_norm, d.eps, &mut cur);
        tr.trace("result_norm", &cur);
        let mut logits = vec![0f32; d.n_vocab];
        self.output.matvec(&cur, &mut logits);
        tr.trace("result_output", &logits);
        ensure_finite(&logits, d.n_layer, "logits")?;
        Ok(logits)
    }

    /// One token through the whole model with the given tracer and route probe: the shared body of the models'
    /// `forward_traced`. Does not change the output whatever the probes do.
    pub(crate) fn forward_traced_with(
        &self,
        st: &mut SeqState,
        token: u32,
        tr: &mut dyn Tracer,
        on_route: &mut RouteFn<'_>,
    ) -> Result<Vec<f32>, ModelError> {
        let x = self.embed(token)?;
        let pos = st.pos;
        let n_layer = self.hp.dims().n_layer;
        let x = self.run_layers(st, x, 0..n_layer, pos, tr, on_route)?;
        let logits = self.head_traced(&x, tr)?;
        st.pos += 1;
        Ok(logits)
    }

    /// The shared body of the models' `layer_probe` (the callers check the hidden width): the attention output, the FFN
    /// input, the router's logits, probabilities, expert ids and weights, and the layer output. The layer's cache is filled
    /// at `pos`.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    pub(crate) fn layer_probe_unchecked(
        &self,
        st: &mut SeqState,
        hidden: &[f32],
        il: usize,
        pos: u32,
    ) -> Result<LayerProbe, ModelError> {
        let d = self.hp.dims();
        let (e, hd, nh, nkv) = (d.n_embd, d.head_dim, d.n_head, d.n_head_kv);
        let layer = &self.layers[il];
        let mut cur = vec![0f32; e];
        rms_norm_weighted(hidden, &layer.attn_norm, d.eps, &mut cur);
        let (mut qraw, mut kraw, mut vraw) = (
            vec![0f32; nh * hd],
            vec![0f32; nkv * hd],
            vec![0f32; nkv * hd],
        );
        layer.q.matvec(&cur, &mut qraw);
        add_bias(&mut qraw, &layer.bq);
        layer.k.matvec(&cur, &mut kraw);
        add_bias(&mut kraw, &layer.bk);
        layer.v.matvec(&cur, &mut vraw);
        add_bias(&mut vraw, &layer.bv);
        let mut att = vec![0f32; nh * hd];
        let LayerState::Attn(cache) = &mut st.layers[il] else {
            unreachable!("attention-only states hold only attention caches")
        };
        self.attend_token(
            d,
            il,
            layer,
            cache,
            pos,
            (&qraw, &kraw, &vraw),
            &mut att,
            &mut NoTrace,
        );
        let mut mixed = vec![0f32; e];
        layer.o.matvec(&att, &mut mixed);
        for (m, &r) in mixed.iter_mut().zip(hidden) {
            *m += r;
        }
        let mut h2 = vec![0f32; e];
        rms_norm_weighted(&mixed, &layer.ffn_norm, d.eps, &mut h2);
        let mut ffn = vec![0f32; e];
        let (mut logits, mut probs) = (Vec::new(), Vec::new());
        let (ids, weights) = layer.moe.token(
            &h2,
            d.n_expert_used,
            self.style.norm_topk,
            &mut ffn,
            &mut |name, data| match name {
                "ffn_moe_logits" => logits = data.to_vec(),
                "ffn_moe_probs" => probs = data.to_vec(),
                _ => {}
            },
        );
        let out: Vec<f32> = ffn.iter().zip(&mixed).map(|(f, r)| f + r).collect();
        ensure_finite(&out, il, "layer probe output")?;
        Ok(LayerProbe {
            mixed,
            h2,
            router_logits: logits,
            probs,
            ids,
            weights,
            out,
            att,
        })
    }

    /// The chunked forward pass behind [`Self::forward_batch`] and [`Self::forward_batch_all`].
    fn run_batch(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let d = self.hp.dims();
        if tokens.is_empty() {
            return Err(ModelError::EmptyBatch);
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= d.n_vocab) {
            return Err(ModelError::BadToken(bad));
        }
        let (t, e) = (tokens.len(), d.n_embd);
        let base = st.pos;
        let t0 = std::time::Instant::now();
        let mut x = vec![0f32; t * e];
        for (xi, &tok) in x.chunks_mut(e).zip(tokens) {
            self.tok_embd.row_into(tok as usize, xi);
        }
        let t1 = std::time::Instant::now();
        let norm = self.style.norm_topk;
        let x = attn_batch_layers(
            &self.plan,
            d.attn(),
            |il| self.attn_layer(il),
            &mut st.layers,
            x,
            t,
            base,
            |il, cache, pos, qkv, att| {
                self.attend_token(d, il, &self.layers[il], cache, pos, qkv, att, &mut NoTrace);
            },
            |il, cur, t, ffn| {
                self.layers[il]
                    .moe
                    .batch(cur, t, d.n_expert_used, norm, ffn, &mut |_, _| {});
            },
        )?;
        let t2 = std::time::Instant::now();
        let first = if all_rows { 0 } else { t - 1 };
        let rows = t - first;
        let mut normed = vec![0f32; rows * e];
        for (n, xi) in normed.chunks_mut(e).zip(x[first * e..].chunks(e)) {
            rms_norm_weighted(xi, &self.output_norm, d.eps, n);
        }
        let mut logits = vec![0f32; rows * d.n_vocab];
        if rows == 1 {
            self.output.matvec(&normed, &mut logits);
        } else {
            self.output.matmul(&normed, rows, &mut logits);
        }
        crate::phases::record(crate::phases::CpuPhase::Embed, (t1 - t0).as_secs_f64());
        crate::phases::record(crate::phases::CpuPhase::Layers, (t2 - t1).as_secs_f64());
        crate::phases::record(crate::phases::CpuPhase::Head, t2.elapsed().as_secs_f64());
        ensure_finite(&logits, d.n_layer, "logits")?;
        st.pos += t as u32;
        Ok(logits)
    }
}
