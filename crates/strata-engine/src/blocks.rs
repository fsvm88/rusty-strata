//! Pieces of the per-token arithmetic that `qwen35moe` ([`crate::model`]) and `qwen4exp` ([`crate::model4`]) compute the
//! same way (spec S17-R002). Each function is the arithmetic that sits between two trace points or two projections, so
//! the models keep their own projections, their tracer calls and their residual handling, and only the shared
//! arithmetic lives here. The operation order is unchanged from the original inline code: results are bit-identical.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use std::ops::Range;

use crate::attention::{AttnShape, KvCache, attend, attend_ungated};
use crate::deltanet::{conv_step, delta_step};
use crate::layer_plan::{LayerPlan, Mixer, Residual};
use crate::linear::Matrix;
use crate::model::{LayerState, ModelError, Tracer, ensure_finite};
use crate::ops::{rms_norm_weighted, sigmoid, silu, softplus};
use crate::rope::{
    RopeScaling, Sections, rope_text_interleaved_scaling, rope_text_scaling, rope_text_with_scaling,
};

/// The activation that gates the gated delta net output per value channel. This is the one difference between the
/// two delta nets: `qwen35moe` uses SiLU, `qwen4exp` a sigmoid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutGate {
    /// `x / (1 + e^-x)`.
    Silu,
    /// `1 / (1 + e^-x)`.
    Sigmoid,
}

impl OutGate {
    fn apply(self, x: f32) -> f32 {
        match self {
            Self::Silu => silu(x),
            Self::Sigmoid => sigmoid(x),
        }
    }
}

/// RMS-normalise each `head_dim` slice of `x` with `gain`, then rotate the whole vector with RoPE at `pos` under
/// `scaling`. This is the query/key pattern of attention (see [`QkNormRope`]) and of the QSA indexer
/// ([`crate::qsa`]), which run the same two steps in the same order. `sections` is the imrope extra-track rule of
/// [`crate::rope::rope_text_with_scaling`] (`None` rotates every pair at the text position). Returns `x.len()`
/// values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_rope_heads(
    x: &[f32],
    gain: &[f32],
    eps: f32,
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    scaling: &RopeScaling,
    sections: Option<&Sections>,
) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (src, dst) in x.chunks_exact(head_dim).zip(out.chunks_exact_mut(head_dim)) {
        rms_norm_weighted(src, gain, eps, dst);
    }
    rope_text_with_scaling(&mut out, head_dim, n_rot, pos, scaling, sections);
    out
}

/// Query/key normalisation and rotation of one attention layer (the gated GQA attention of S04-R020, with IMRoPE for
/// text positions). `q_norm` and `k_norm` are the per-head RMS gains.
pub(crate) struct QkNormRope<'a> {
    /// Head dimension.
    pub(crate) head_dim: usize,
    /// Query heads.
    pub(crate) n_head: usize,
    /// Key/value heads.
    pub(crate) n_kv_head: usize,
    /// Query RMS gain `[head_dim]`.
    pub(crate) q_norm: &'a [f32],
    /// Key RMS gain `[head_dim]`.
    pub(crate) k_norm: &'a [f32],
    /// RMS epsilon.
    pub(crate) eps: f32,
    /// Rotated dimensions per head.
    pub(crate) n_rot: usize,
    /// The rope scaling resolved for the run (spec S20; `none` is the trained rotation).
    pub(crate) rope_scaling: RopeScaling,
}

impl QkNormRope<'_> {
    /// Query half, for one token: `qfull` is the query projection, `n_head` heads of `2 * head_dim` values each (the
    /// query, then the output gate). Returns `(q, gate)`: the normalised and rotated query (`n_head * head_dim`) and
    /// the raw gate (`n_head * head_dim`). `sections`: the model's imrope sections (`None` for none).
    pub(crate) fn query_with(
        &self,
        qfull: &[f32],
        pos: u32,
        sections: Option<&Sections>,
    ) -> (Vec<f32>, Vec<f32>) {
        let hd = self.head_dim;
        let (mut qraw, mut gate) = (vec![0f32; hd * self.n_head], vec![0f32; hd * self.n_head]);
        for h in 0..self.n_head {
            let src = &qfull[h * 2 * hd..(h + 1) * 2 * hd];
            qraw[h * hd..(h + 1) * hd].copy_from_slice(&src[..hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
        }
        let q = norm_rope_heads(
            &qraw,
            self.q_norm,
            self.eps,
            hd,
            self.n_rot,
            pos,
            &self.rope_scaling,
            sections,
        );
        (q, gate)
    }

    /// Key half, for one token: `kraw` is the key projection, `n_kv_head * head_dim` values (extra input is ignored).
    /// Returns the normalised and rotated key (`n_kv_head * head_dim`). `sections` as in [`Self::query_with`].
    pub(crate) fn key_with(&self, kraw: &[f32], pos: u32, sections: Option<&Sections>) -> Vec<f32> {
        let n = self.head_dim * self.n_kv_head;
        norm_rope_heads(
            &kraw[..n],
            self.k_norm,
            self.eps,
            self.head_dim,
            self.n_rot,
            pos,
            &self.rope_scaling,
            sections,
        )
    }

    /// Both halves for one token: `qfull` as in [`Self::query_with`], `kraw` as in [`Self::key_with`]. Returns
    /// `(q, gate, k)`. Position `pos` sets the rotation angles.
    pub(crate) fn apply_with(
        &self,
        qfull: &[f32],
        kraw: &[f32],
        pos: u32,
        sections: Option<&Sections>,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (q, gate) = self.query_with(qfull, pos, sections);
        (q, gate, self.key_with(kraw, pos, sections))
    }

    /// [`Self::apply_with`] without imrope sections (the all-tracks-equal rotation).
    #[cfg(test)]
    pub(crate) fn apply(
        &self,
        qfull: &[f32],
        kraw: &[f32],
        pos: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        self.apply_with(qfull, kraw, pos, None)
    }
}

/// The two per-value-head gates of one gated delta net token: `beta = sigmoid(beta_raw)` and the log decay
/// `g = softplus(alpha_raw + dt_bias) * a`. All four slices have one entry per value head. Returns `(beta, g)`.
pub(crate) fn delta_gates(
    beta_raw: &[f32],
    alpha_raw: &[f32],
    dt_bias: &[f32],
    a: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    debug_assert!(alpha_raw.len() == beta_raw.len() && dt_bias.len() == a.len());
    let beta: Vec<f32> = beta_raw.iter().map(|&b| sigmoid(b)).collect();
    let g: Vec<f32> = alpha_raw
        .iter()
        .zip(dt_bias)
        .zip(a)
        .map(|((&al, &dt), &aa)| softplus(al + dt) * aa)
        .collect();
    (beta, g)
}

/// Output of the gated delta net for one token: the RMS norm of each value head (`o` is `n_v_heads * head_dim`, `norm`
/// is `head_dim`), then multiplied channel by channel by `act(z)`. Writes `out` (`n_v_heads * head_dim`).
pub(crate) fn gated_head_norm(
    o: &[f32],
    z: &[f32],
    norm: &[f32],
    eps: f32,
    head_dim: usize,
    act: OutGate,
    out: &mut [f32],
) {
    for (oh, nh) in o.chunks_exact(head_dim).zip(out.chunks_exact_mut(head_dim)) {
        rms_norm_weighted(oh, norm, eps, nh);
    }
    for (n, &zv) in out.iter_mut().zip(z) {
        *n *= act.apply(zv);
    }
}

/// The stages of the per-token delta-net arm that a model may trace, with the names `qwen35moe` has always traced them
/// under (the layer suffix is the caller's). The last four are trace-only values: `qwen35moe` traces them, `qwen4exp`
/// does not, so its callback ignores them (S17-R002).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinearStage {
    /// The mixed query/key/value projection.
    QkvMixed,
    /// The output gate projection.
    Z,
    /// The raw alpha projection.
    Alpha,
    /// The sigmoid of beta.
    BetaSigmoid,
    /// Trace only: `softplus(alpha + dt_bias)` (the stage `delta_gates` folds into the gate).
    AlphaSoftplus,
    /// The decay gate `g`.
    Gate,
    /// The convolution output after SiLU.
    ConvOutput,
    /// Trace only: the query after its L2 norm, before the delta rule.
    QPredelta,
    /// Trace only: the key after its L2 norm, before the delta rule.
    KPredelta,
    /// Trace only: the value slice of the convolution output.
    VPredelta,
    /// The gated per-head norm output.
    FinalOutput,
    /// The output projection (the arm's result).
    LinearOut,
}

impl LinearStage {
    /// The tensor name this stage is traced under, before the layer suffix.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::QkvMixed => "linear_attn_qkv_mixed",
            Self::Z => "z",
            Self::Alpha => "alpha",
            Self::BetaSigmoid => "beta_sigmoid",
            Self::AlphaSoftplus => "a_softplus",
            Self::Gate => "gate",
            Self::ConvOutput => "conv_output_silu",
            Self::QPredelta => "q_conv_predelta",
            Self::KPredelta => "k_conv_predelta",
            Self::VPredelta => "v_conv_predelta",
            Self::FinalOutput => "final_output",
            Self::LinearOut => "linear_attn_out",
        }
    }
}

/// The per-token gated delta-net arm of one token (S17-R002): the four projections, the gates, the convolution, the
/// delta rule and the gated per-head norm, then the output projection into `out` (`n_embd` values). `trace` receives
/// every stage in the order `qwen35moe` has always traced them; the trace-only stages are computed here, as they were
/// there, and do not feed the arithmetic.
#[allow(clippy::too_many_arguments)] // the arm: shape, state, weights, input, eps, gate, trace, output
pub(crate) fn linear_token(
    sh: &crate::deltanet::LinearShape,
    ls: &mut crate::deltanet::LinearState,
    w: &LinearWeights<'_>,
    x: &[f32],
    eps: f32,
    act: OutGate,
    trace: &mut dyn FnMut(LinearStage, &[f32]),
    out: &mut [f32],
) {
    let mut qkv_v = vec![0f32; sh.conv_dim()];
    let mut z = vec![0f32; sh.value_dim()];
    let mut beta_v = vec![0f32; sh.n_v_heads];
    let mut alpha_v = vec![0f32; sh.n_v_heads];
    w.qkv.matvec(x, &mut qkv_v);
    w.gate.matvec(x, &mut z);
    w.beta.matvec(x, &mut beta_v);
    w.alpha.matvec(x, &mut alpha_v);
    trace(LinearStage::QkvMixed, &qkv_v);
    trace(LinearStage::Z, &z);
    trace(LinearStage::Alpha, &alpha_v);
    let (bv, g) = delta_gates(&beta_v, &alpha_v, w.dt_bias, w.a);
    trace(LinearStage::BetaSigmoid, &bv);
    let sp: Vec<f32> = (0..sh.n_v_heads)
        .map(|h| softplus(alpha_v[h] + w.dt_bias[h]))
        .collect();
    trace(LinearStage::AlphaSoftplus, &sp);
    trace(LinearStage::Gate, &g);
    let mut conv_out = vec![0f32; sh.conv_dim()];
    conv_step(sh, ls, &qkv_v, w.conv_w, &mut conv_out);
    trace(LinearStage::ConvOutput, &conv_out);
    {
        let kd = sh.key_dim();
        let mut qn = conv_out[..kd].to_vec();
        let mut kn = conv_out[kd..2 * kd].to_vec();
        for h in 0..sh.n_k_heads {
            crate::ops::l2_norm(&mut qn[h * sh.head_dim..(h + 1) * sh.head_dim], eps);
            crate::ops::l2_norm(&mut kn[h * sh.head_dim..(h + 1) * sh.head_dim], eps);
        }
        trace(LinearStage::QPredelta, &qn);
        trace(LinearStage::KPredelta, &kn);
        trace(LinearStage::VPredelta, &conv_out[2 * kd..]);
    }
    let mut o = vec![0f32; sh.value_dim()];
    delta_step(sh, ls, &conv_out, &g, &bv, eps, &mut o);
    let mut normed = vec![0f32; sh.value_dim()];
    gated_head_norm(&o, &z, w.norm, eps, sh.head_dim, act, &mut normed);
    trace(LinearStage::FinalOutput, &normed);
    w.out.matvec(&normed, out);
    trace(LinearStage::LinearOut, out);
}

/// The projections and the norm gains of one gated-attention layer (S17-R002): the query projection yields
/// `n_head` heads of `2 * head_dim` values (the query, then the output gate).
pub(crate) struct AttnWeights<'a> {
    /// `attn_q.weight`.
    pub(crate) q: &'a Matrix<'a>,
    /// `attn_k.weight`.
    pub(crate) k: &'a Matrix<'a>,
    /// `attn_v.weight`.
    pub(crate) v: &'a Matrix<'a>,
    /// `attn_q_norm.weight`.
    pub(crate) q_norm: &'a [f32],
    /// `attn_k_norm.weight`.
    pub(crate) k_norm: &'a [f32],
}

/// The gated-attention arm of one token (S17-R002), up to the attention kernel: the three projections, the query/key
/// norm and RoPE ([`QkNormRope`]), and [`attend`]. `att` receives `n_head * head_dim` values; the caller applies the
/// output projection, so it can trace between the two stages as it does today.
///
/// `select` restricts the keys to the cells the QSA indexer chose (S04-R060); `None` attends every cell. The caller
/// computes it first: [`QkNormRope::apply_with`] does not touch the cache, and the indexer and the key/value stores are
/// independent, so the order is free.
#[allow(clippy::too_many_arguments)] // the arm: weights, shape, cache, rope, input, position, selection, output
pub(crate) fn attn_token(
    w: &AttnWeights<'_>,
    shape: &AttnShape,
    cache: &mut KvCache,
    eps: f32,
    n_rot: usize,
    rope_scaling: RopeScaling,
    x: &[f32],
    pos: u32,
    sections: Option<&Sections>,
    select: Option<&[usize]>,
    att: &mut [f32],
) {
    let (hd, nh, nkv) = (shape.head_dim, shape.n_head, shape.n_kv_head);
    let mut qfull = vec![0f32; 2 * hd * nh];
    w.q.matvec(x, &mut qfull);
    let (mut kraw, mut vv) = (vec![0f32; hd * nkv], vec![0f32; hd * nkv]);
    w.k.matvec(x, &mut kraw);
    w.v.matvec(x, &mut vv);
    let qk = QkNormRope {
        head_dim: hd,
        n_head: nh,
        n_kv_head: nkv,
        q_norm: w.q_norm,
        k_norm: w.k_norm,
        eps,
        n_rot,
        rope_scaling,
    };
    let (qv, gate, kv) = qk.apply_with(&qfull, &kraw, pos, sections);
    attend(shape, cache, &qv, &gate, &kv, &vv, select, att);
}

/// The query/key prep of an ungated attention layer (S17-R002): the rotation pairing, and for `qwen3moe` the per-head
/// RMS norm that runs before it. `qwen2moe` and `mixtral` have no query/key norm.
#[derive(Clone, Copy, Debug)]
pub(crate) enum UngatedQk<'a> {
    /// RoPE only, NEOX pairs (`qwen2moe`, llama.cpp `LLM_ARCH_QWEN2MOE`).
    Neox,
    /// RoPE only, NORM pairs (`mixtral`, llama.cpp `LLAMA_ROPE_TYPE_NORM`).
    Norm,
    /// Per-head RMS norm, then NEOX pairs (`qwen3moe`, llama.cpp `LLM_ARCH_QWEN3MOE`).
    NormNeox {
        /// `attn_q_norm.weight`.
        q_norm: &'a [f32],
        /// `attn_k_norm.weight`.
        k_norm: &'a [f32],
        /// The RMS epsilon.
        eps: f32,
    },
}

/// The ungated-attention arm of one token (S17-R002; `qwen3moe`, `qwen2moe`, `mixtral`): normalises and rotates the
/// raw query and key projections under `qk` at the text position (every pair, no extra track), passes them to `trace`
/// (the models that trace their query and key pass a closure; the others pass a no-op), appends the key and value to
/// `cache`, and writes `n_head * head_dim` values to `att` through [`attend_ungated`]. The projections stay with the
/// caller, as in [`attn_token`]; the output projection follows.
#[allow(clippy::too_many_arguments)] // the arm: shape, cache, prep, rope, position, the three projections, trace, output
pub(crate) fn attn_ungated_token(
    shape: &AttnShape,
    cache: &mut KvCache,
    qk: UngatedQk<'_>,
    rope: &RopeScaling,
    pos: u32,
    (qraw, kraw, vraw): (&[f32], &[f32], &[f32]),
    trace: impl FnOnce(&[f32], &[f32]),
    att: &mut [f32],
) {
    let hd = shape.head_dim;
    let (q, k) = match qk {
        UngatedQk::Neox => {
            let (mut q, mut k) = (qraw.to_vec(), kraw.to_vec());
            rope_text_scaling(&mut q, hd, hd, pos, rope);
            rope_text_scaling(&mut k, hd, hd, pos, rope);
            (q, k)
        }
        UngatedQk::Norm => {
            let (mut q, mut k) = (qraw.to_vec(), kraw.to_vec());
            rope_text_interleaved_scaling(&mut q, hd, hd, pos, rope);
            rope_text_interleaved_scaling(&mut k, hd, hd, pos, rope);
            (q, k)
        }
        UngatedQk::NormNeox {
            q_norm,
            k_norm,
            eps,
        } => (
            norm_rope_heads(qraw, q_norm, eps, hd, hd, pos, rope, None),
            norm_rope_heads(kraw, k_norm, eps, hd, hd, pos, rope, None),
        ),
    };
    trace(&q, &k);
    attend_ungated(shape, cache, &q, &k, vraw, None, att);
}

/// The sizes the attention-only token loop reads from a model's hyperparameters (S17-R002, pass 6).
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttnDims {
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads.
    pub n_head_kv: usize,
    /// Width of one head.
    pub head_dim: usize,
    /// The RMS epsilon.
    pub eps: f32,
}

/// One attention-only layer's weights as [`attn_token_layers`] reads them. `bq`/`bk`/`bv` are added to the projections
/// when present (`qwen2moe` and `mixtral` may carry them; `qwen3moe` never does).
pub(crate) struct AttnLayer<'a> {
    /// `attn_norm.weight`.
    pub attn_norm: &'a [f32],
    /// The query, key, value and output projections.
    pub q: &'a Matrix<'a>,
    /// See `q`.
    pub k: &'a Matrix<'a>,
    /// See `q`.
    pub v: &'a Matrix<'a>,
    /// See `q`.
    pub o: &'a Matrix<'a>,
    /// Query projection bias, if the file has one.
    pub bq: Option<&'a [f32]>,
    /// Key projection bias, if the file has one.
    pub bk: Option<&'a [f32]>,
    /// Value projection bias, if the file has one.
    pub bv: Option<&'a [f32]>,
    /// `ffn_norm.weight`.
    pub ffn_norm: &'a [f32],
}

/// The per-token loop of the attention-only models (`qwen3moe`, `qwen2moe`, `mixtral`), driven by their
/// [`LayerPlan`](crate::layer_plan::LayerPlan) (S17-R002, pass 6): for each layer of `layers` the plan's kinds are
/// checked (softmax attention, plain residuals, no PLE, no QSA), then the norm, the three projections with their biases,
/// `attend` (the model's rope style and output), the output projection and the attention residual, then the norm and
/// `ffn` (the model's MoE call, writing the FFN output), and the FFN residual. The arithmetic and its order are those
/// of the three models' former inline loops; the models differ only in the closures.
///
/// `attend` gets the layer index, its KV cache, the token position, `(q, k, v)` raw projections (biases added) and the
/// attention output to fill. `ffn` gets the layer index, the normalised FFN input and the output to fill.
///
/// # Errors
/// [`ModelError::NonFinite`] from the attention output or the FFN output (the state must then be discarded).
///
/// # Panics
/// If `layers` is not inside `0..plan.layers.len()`, `hidden` is not `n_embd` long, a planned layer is not one of the
/// kinds above, or a state is not an attention cache.
#[allow(clippy::too_many_arguments)] // the loop: plan, dims, weights, states, input, range, position, two closures
pub(crate) fn attn_token_layers<'a>(
    plan: &LayerPlan,
    dims: AttnDims,
    layer: impl Fn(usize) -> AttnLayer<'a>,
    states: &mut [LayerState],
    hidden: Vec<f32>,
    layers: Range<usize>,
    pos: u32,
    mut attend: impl FnMut(
        usize,
        &mut KvCache,
        u32,
        (&[f32], &[f32], &[f32]),
        &mut [f32],
        &mut dyn Tracer,
    ),
    mut ffn: impl FnMut(usize, &[f32], &mut [f32], &mut dyn Tracer),
    tr: &mut dyn Tracer,
) -> Result<Vec<f32>, ModelError> {
    assert!(
        layers.start <= layers.end && layers.end <= plan.layers.len(),
        "layer range {layers:?} outside 0..{}",
        plan.layers.len()
    );
    assert_eq!(hidden.len(), dims.n_embd, "hidden width");
    let (e, hd, nh, nkv) = (dims.n_embd, dims.head_dim, dims.n_head, dims.n_head_kv);
    let mut x = hidden;
    let (mut cur, mut mixed, mut moe_out) = (vec![0f32; e], vec![0f32; e], vec![0f32; e]);
    for il in layers {
        let kind = plan.layers[il];
        assert!(
            matches!(
                kind.mixer,
                Mixer::Attention {
                    gated: false,
                    sparse: false,
                    ..
                }
            ) && kind.residual == Residual::Plain
                && !kind.ple,
            "layer {il}: the attention-only loop runs ungated, dense attention with plain residuals"
        );
        let l = layer(il);
        rms_norm_weighted(&x, l.attn_norm, dims.eps, &mut cur);
        if tr.enabled() {
            tr.trace(&format!("attn_norm-{il}"), &cur);
        }
        let (mut qraw, mut kraw, mut vraw) = (
            vec![0f32; nh * hd],
            vec![0f32; nkv * hd],
            vec![0f32; nkv * hd],
        );
        // the three projections read the same activation: one parallel region, not three
        Matrix::matvec_group(
            &mut [(l.q, &mut qraw), (l.k, &mut kraw), (l.v, &mut vraw)],
            &cur,
        );
        add_bias_slice(&mut qraw, l.bq);
        add_bias_slice(&mut kraw, l.bk);
        add_bias_slice(&mut vraw, l.bv);
        if tr.enabled() {
            tr.trace(&format!("Vcur-{il}"), &vraw);
        }
        let mut att = vec![0f32; nh * hd];
        let LayerState::Attn(cache) = &mut states[il] else {
            unreachable!("attention-only states hold only attention caches")
        };
        attend(il, cache, pos, (&qraw, &kraw, &vraw), &mut att, tr);
        if tr.enabled() {
            tr.trace(&format!("kqv_out-{il}"), &att);
        }
        l.o.matvec(&att, &mut mixed);
        for (m, &r) in mixed.iter_mut().zip(&x) {
            *m += r;
        }
        ensure_finite(&mixed, il, "attention output")?;
        if tr.enabled() {
            tr.trace(&format!("ffn_inp-{il}"), &mixed);
        }
        rms_norm_weighted(&mixed, l.ffn_norm, dims.eps, &mut cur);
        if tr.enabled() {
            tr.trace(&format!("ffn_norm-{il}"), &cur);
        }
        ffn(il, &cur, &mut moe_out, tr);
        ensure_finite(&moe_out, il, "expert output")?;
        if tr.enabled() {
            tr.trace(&format!("ffn_out-{il}"), &moe_out);
        }
        for ((xo, &f), &r) in x.iter_mut().zip(&moe_out).zip(&mixed) {
            *xo = f + r;
        }
        if tr.enabled() {
            tr.trace(&format!("l_out-{il}"), &x);
        }
    }
    Ok(x)
}

/// The chunked layer loop of the attention-only models (S17-R002, pass 6): [`attn_token_layers`] for `t` rows at once.
/// The projections and the output projection run once for the chunk (`matmul`), attention runs row by row in order (each
/// row sees the cells appended before it; `attend` gets the row's position), the norms run per row, and `ffn` gets the
/// whole normalised chunk (`t` rows) and writes the chunk's FFN output. `x` holds the `t` input rows and is returned
/// with the layer outputs. Every layer of the plan runs. The operation order is that of the three models' former
/// inline chunk loops.
///
/// # Errors
/// [`ModelError::NonFinite`] from the attention output or the FFN output (the state must then be discarded).
///
/// # Panics
/// If `x` is not `t * n_embd` long, a planned layer is not one of the kinds [`attn_token_layers`] runs, or a state is
/// not an attention cache.
#[allow(clippy::too_many_arguments)] // the loop: plan, dims, weights, states, chunk, rows, base position, two closures
pub(crate) fn attn_batch_layers<'a>(
    plan: &LayerPlan,
    dims: AttnDims,
    layer: impl Fn(usize) -> AttnLayer<'a>,
    states: &mut [LayerState],
    mut x: Vec<f32>,
    t: usize,
    base: u32,
    mut attend: impl FnMut(usize, &mut KvCache, u32, (&[f32], &[f32], &[f32]), &mut [f32]),
    mut ffn: impl FnMut(usize, &[f32], usize, &mut [f32]),
) -> Result<Vec<f32>, ModelError> {
    let (e, hd, nh, nkv) = (dims.n_embd, dims.head_dim, dims.n_head, dims.n_head_kv);
    assert_eq!(x.len(), t * e, "chunk width");
    let (mut cur, mut mixed) = (vec![0f32; t * e], vec![0f32; t * e]);
    for (il, &kind) in plan.layers.iter().enumerate() {
        assert!(
            matches!(
                kind.mixer,
                Mixer::Attention {
                    gated: false,
                    sparse: false,
                    ..
                }
            ) && kind.residual == Residual::Plain
                && !kind.ple,
            "layer {il}: the attention-only loop runs ungated, dense attention with plain residuals"
        );
        let l = layer(il);
        for (c, xi) in cur.chunks_mut(e).zip(x.chunks(e)) {
            rms_norm_weighted(xi, l.attn_norm, dims.eps, c);
        }
        let (mut qraw, mut kraw, mut vraw) = (
            vec![0f32; t * nh * hd],
            vec![0f32; t * nkv * hd],
            vec![0f32; t * nkv * hd],
        );
        l.q.matmul(&cur, t, &mut qraw);
        add_bias_slice(&mut qraw, l.bq);
        l.k.matmul(&cur, t, &mut kraw);
        add_bias_slice(&mut kraw, l.bk);
        l.v.matmul(&cur, t, &mut vraw);
        add_bias_slice(&mut vraw, l.bv);
        let mut att = vec![0f32; t * nh * hd];
        let LayerState::Attn(cache) = &mut states[il] else {
            unreachable!("attention-only states hold only attention caches")
        };
        // attention is sequential: each token sees the cells appended before it
        for ti in 0..t {
            attend(
                il,
                cache,
                base + ti as u32,
                (
                    &qraw[ti * nh * hd..(ti + 1) * nh * hd],
                    &kraw[ti * nkv * hd..(ti + 1) * nkv * hd],
                    &vraw[ti * nkv * hd..(ti + 1) * nkv * hd],
                ),
                &mut att[ti * nh * hd..(ti + 1) * nh * hd],
            );
        }
        l.o.matmul(&att, t, &mut mixed);
        for (m, &r) in mixed.iter_mut().zip(&x) {
            *m += r;
        }
        ensure_finite(&mixed, il, "attention output")?;
        for (c, mi) in cur.chunks_mut(e).zip(mixed.chunks(e)) {
            rms_norm_weighted(mi, l.ffn_norm, dims.eps, c);
        }
        let mut moe_out = vec![0f32; t * e];
        ffn(il, &cur, t, &mut moe_out);
        ensure_finite(&moe_out, il, "expert output")?;
        for ((xo, &f), &r) in x.iter_mut().zip(&moe_out).zip(&mixed) {
            *xo = f + r;
        }
    }
    Ok(x)
}

/// The per-token loop of a plain-residual model (`qwen35moe`), driven by its [`LayerPlan`] (S17-R002, pass 8): for each
/// layer of `layers` the plan's kinds are checked (a SiLU-gated delta net or gated dense attention with QK-norm, plain
/// residuals, no PLE), then the input norm, `mixer` (the model's delta-net or attention arm; it writes the mixer output
/// and traces its own stages), the residual add, the post-mixer norm, `ffn` (the model's routed MoE with its shared
/// expert; it writes the FFN output and traces its own stages), and the FFN residual. `x` holds the layer input on entry
/// and the layer output on return.
///
/// `norms(il)` returns the input norm and the post-mixer norm of layer `il`. The driver traces `attn_norm`,
/// `attn_residual`, `attn_post_norm`, `ffn_out` and `l_out` (each with the layer suffix), each guarded by
/// [`Tracer::enabled`]. The attention output is checked after its trace point, the expert output after `ffn_out`, as the
/// model's former inline loop did.
///
/// # Errors
/// [`ModelError::NonFinite`] from the attention output or the expert output (the state must then be discarded).
///
/// # Panics
/// If `layers` is not inside `0..plan.layers.len()`, or a planned layer is not one of the kinds above. The mixer closure
/// checks that its state is the kind its layer's weights need.
#[allow(clippy::too_many_arguments)] // the loop: plan, eps, norms, states, input, range, two closures, tracer
pub(crate) fn plain_token_layers<'a>(
    plan: &LayerPlan,
    eps: f32,
    norms: impl Fn(usize) -> (&'a [f32], &'a [f32]),
    states: &mut [LayerState],
    x: &mut [f32],
    layers: Range<usize>,
    mut mixer: impl FnMut(usize, &mut LayerState, &[f32], &mut [f32], &mut dyn Tracer),
    mut ffn: impl FnMut(usize, &[f32], &mut [f32], &mut dyn Tracer),
    tr: &mut dyn Tracer,
) -> Result<(), ModelError> {
    assert!(
        layers.start <= layers.end && layers.end <= plan.layers.len(),
        "layer range {layers:?} outside 0..{}",
        plan.layers.len()
    );
    let e = x.len();
    let mut cur = vec![0f32; e];
    for il in layers {
        let kind = plan.layers[il];
        assert!(
            matches!(
                kind.mixer,
                Mixer::Linear { silu_out: true }
                    | Mixer::Attention {
                        gated: true,
                        qk_norm: true,
                        bias: false,
                        sparse: false,
                    }
            ) && kind.residual == Residual::Plain
                && !kind.ple,
            "layer {il}: the plain-residual loop runs a SiLU-gated delta net or gated dense attention with plain residuals"
        );
        let (attn_norm, post_norm) = norms(il);
        rms_norm_weighted(x, attn_norm, eps, &mut cur);
        if tr.enabled() {
            tr.trace(&format!("attn_norm-{il}"), &cur);
        }
        let mut mixed = vec![0f32; e];
        mixer(il, &mut states[il], &cur, &mut mixed, tr);
        for (m, &r) in mixed.iter_mut().zip(x.iter()) {
            *m += r;
        }
        if tr.enabled() {
            tr.trace(&format!("attn_residual-{il}"), &mixed);
        }
        ensure_finite(&mixed, il, "attention output")?;
        rms_norm_weighted(&mixed, post_norm, eps, &mut cur);
        if tr.enabled() {
            tr.trace(&format!("attn_post_norm-{il}"), &cur);
        }
        let mut moe_out = vec![0f32; e];
        ffn(il, &cur, &mut moe_out, tr);
        if tr.enabled() {
            tr.trace(&format!("ffn_out-{il}"), &moe_out);
        }
        ensure_finite(&moe_out, il, "expert output")?;
        for ((xo, &f), &r) in x.iter_mut().zip(&moe_out).zip(&mixed) {
            *xo = f + r;
        }
        if tr.enabled() {
            tr.trace(&format!("l_out-{il}"), x);
        }
    }
    Ok(())
}

/// The chunked loop of a plain-residual model (`qwen35moe`), driven by its [`LayerPlan`] (S17-R002, pass 8): the per-token
/// loop of [`plain_token_layers`] for `t` rows at once. `x` holds the `t` input rows (`e` values each) on entry and the
/// layer outputs on return. `mixer` gets the normalised chunk and fills the mixer output for the chunk (the model's
/// projections and attention, which runs row by row inside the model). `ffn` gets the normalised chunk and fills the
/// chunk's FFN output. Every layer of the plan runs. The operation order is that of the model's former inline chunk loop.
///
/// # Errors
/// [`ModelError::NonFinite`] from the attention output or the expert output (the state must then be discarded).
///
/// # Panics
/// If `x` is not `t * e` long, or a planned layer is not one of the kinds [`plain_token_layers`] runs.
#[allow(clippy::too_many_arguments)] // the loop: plan, eps, norms, states, chunk, width, rows, two closures
pub(crate) fn plain_batch_layers<'a>(
    plan: &LayerPlan,
    eps: f32,
    norms: impl Fn(usize) -> (&'a [f32], &'a [f32]),
    states: &mut [LayerState],
    x: &mut [f32],
    e: usize,
    t: usize,
    mut mixer: impl FnMut(usize, &mut LayerState, &[f32], usize, &mut [f32]),
    mut ffn: impl FnMut(usize, &[f32], usize, &mut [f32]),
) -> Result<(), ModelError> {
    assert_eq!(x.len(), t * e, "chunk width");
    let (mut cur, mut mixed) = (vec![0f32; t * e], vec![0f32; t * e]);
    for (il, &kind) in plan.layers.iter().enumerate() {
        assert!(
            matches!(
                kind.mixer,
                Mixer::Linear { silu_out: true }
                    | Mixer::Attention {
                        gated: true,
                        qk_norm: true,
                        bias: false,
                        sparse: false,
                    }
            ) && kind.residual == Residual::Plain
                && !kind.ple,
            "layer {il}: the plain-residual loop runs a SiLU-gated delta net or gated dense attention with plain residuals"
        );
        let (attn_norm, post_norm) = norms(il);
        for (c, xi) in cur.chunks_mut(e).zip(x.chunks(e)) {
            rms_norm_weighted(xi, attn_norm, eps, c);
        }
        mixer(il, &mut states[il], &cur, t, &mut mixed);
        for (m, &r) in mixed.iter_mut().zip(x.iter()) {
            *m += r;
        }
        ensure_finite(&mixed, il, "attention output")?;
        for (c, mi) in cur.chunks_mut(e).zip(mixed.chunks(e)) {
            rms_norm_weighted(mi, post_norm, eps, c);
        }
        let mut moe_out = vec![0f32; t * e];
        ffn(il, &cur, t, &mut moe_out);
        ensure_finite(&moe_out, il, "expert output")?;
        for ((xo, &f), &r) in x.iter_mut().zip(&moe_out).zip(&mixed) {
            *xo = f + r;
        }
    }
    Ok(())
}

/// The hyper-connection stream operations of a model (`qwen4exp`), as the hyper-connection drivers call them (S17-R002,
/// pass 8): `mix` reads a layer's attention (`ffn = false`) or FFN (`ffn = true`) site from the streams and returns the
/// mixed input and the per-stream inject weights; `combine` writes a block's output back into the streams.
pub(crate) trait HyperStreams {
    /// The mixed `e`-value input and the `h` inject weights of layer `il`'s attention or FFN site, read from `res`.
    fn mix(&self, il: usize, ffn: bool, res: &[f32]) -> (Vec<f32>, Vec<f32>);
    /// Adds `block_out` to every stream of `res`, weighted by `inject`.
    fn combine(&self, res: &mut [f32], block_out: &[f32], inject: &[f32]);
}

/// The per-token loop of a hyper-connection model (`qwen4exp`), driven by its [`LayerPlan`] (S17-R002, pass 8): for each
/// layer of `layers` the plan's kinds are checked (a sigmoid-gated delta net or gated dense attention with QK-norm, hyper-
/// connection residuals), then the per-layer embedding `ple` if the plan has one there, the attention-site read, `mixer`
/// (the model's delta-net or attention arm; it writes the mixer output and traces its own stages), the check on the mixer
/// output, the attention-site write, the FFN-site read, `ffn` (the model's routed MoE; it writes the FFN output), the check
/// on the expert output, the `ffn_out` trace, and the FFN-site write. `res` holds the `h` streams (`e` values each) on entry
/// and the layer output on return.
///
/// The driver traces `ffn_out` and `l_last` (each with the layer suffix), guarded by [`Tracer::enabled`]. `ple` gets the
/// layer index, the streams and the tracer; the model decides which layers it applies it to (the first layer's is applied
/// by the embedding, not by this loop).
///
/// # Errors
/// [`ModelError::NonFinite`] from the mixer output or the expert output (the state must then be discarded).
///
/// # Panics
/// If `layers` is not inside `0..plan.layers.len()`, `res` is not a whole number of `e`-wide streams, or a planned layer is
/// not one of the kinds above.
#[allow(clippy::too_many_arguments)] // the loop: plan, streams, width, PLE hook, states, streams, range, two closures, tracer
pub(crate) fn hyper_token_layers<H: HyperStreams>(
    plan: &LayerPlan,
    hc: &H,
    e: usize,
    mut ple: impl FnMut(usize, &mut [f32], &mut dyn Tracer),
    states: &mut [LayerState],
    res: &mut [f32],
    layers: Range<usize>,
    mut mixer: impl FnMut(usize, &mut LayerState, &[f32], &mut [f32], &mut dyn Tracer),
    mut ffn: impl FnMut(usize, &[f32], &mut [f32]),
    tr: &mut dyn Tracer,
) -> Result<(), ModelError> {
    assert!(
        layers.start <= layers.end && layers.end <= plan.layers.len(),
        "layer range {layers:?} outside 0..{}",
        plan.layers.len()
    );
    assert!(e > 0 && res.len().is_multiple_of(e), "stream width");
    for il in layers {
        let kind = plan.layers[il];
        assert!(
            matches!(
                kind.mixer,
                Mixer::Linear { silu_out: false }
                    | Mixer::Attention {
                        gated: true,
                        qk_norm: true,
                        bias: false,
                        ..
                    }
            ) && kind.residual == Residual::HyperConnection,
            "layer {il}: the hyper-connection loop runs a sigmoid-gated delta net or gated attention with hyper-connection residuals"
        );
        if kind.ple {
            ple(il, res, tr);
        }
        let (cur, inject) = hc.mix(il, false, res);
        let mut mixed = vec![0f32; e];
        mixer(il, &mut states[il], &cur, &mut mixed, tr);
        ensure_finite(&mixed, il, "mixer output")?;
        hc.combine(res, &mixed, &inject);
        let (cur, inject) = hc.mix(il, true, res);
        let mut moe_out = vec![0f32; e];
        ffn(il, &cur, &mut moe_out);
        ensure_finite(&moe_out, il, "expert output")?;
        if tr.enabled() {
            tr.trace(&format!("ffn_out-{il}"), &moe_out);
        }
        hc.combine(res, &moe_out, &inject);
        if tr.enabled() {
            tr.trace(&format!("l_last-{il}"), res);
        }
    }
    Ok(())
}

/// The chunked loop of a hyper-connection model (`qwen4exp`): [`hyper_token_layers`] for `t` token streams at once. `res`
/// holds the `t` stream sets (`h * e` values each) on entry and the layer outputs on return. `ple` gets the layer index and
/// the whole chunk's streams and applies the layer's per-layer embedding to each row (the model keeps the embeddings'
/// per-row history). `mixer` gets the normalised chunk and fills the mixer output for the chunk; `ffn` likewise for the
/// FFN output. The per-row stream reads and writes and the chunk's operations are those of the model's former inline loop.
///
/// # Errors
/// [`ModelError::NonFinite`] from the mixer output or the expert output (the state must then be discarded).
///
/// # Panics
/// If `res` is not `t` stream sets of `h * e` values, or a planned layer is not one of the kinds [`hyper_token_layers`] runs.
#[allow(clippy::too_many_arguments)] // the loop: plan, streams, widths, PLE hook, states, chunk, two closures
pub(crate) fn hyper_batch_layers<H: HyperStreams>(
    plan: &LayerPlan,
    hc: &H,
    e: usize,
    t: usize,
    mut ple: impl FnMut(usize, &mut [f32]),
    states: &mut [LayerState],
    res: &mut [f32],
    mut mixer: impl FnMut(usize, &mut LayerState, &[f32], usize, &mut [f32]),
    mut ffn: impl FnMut(usize, &[f32], usize, &mut [f32]),
) -> Result<(), ModelError> {
    assert!(t > 0 && res.len().is_multiple_of(t), "chunk streams");
    let dh = res.len() / t;
    assert!(e > 0 && dh.is_multiple_of(e), "stream width");
    for (il, &kind) in plan.layers.iter().enumerate() {
        assert!(
            matches!(
                kind.mixer,
                Mixer::Linear { silu_out: false }
                    | Mixer::Attention {
                        gated: true,
                        qk_norm: true,
                        bias: false,
                        ..
                    }
            ) && kind.residual == Residual::HyperConnection,
            "layer {il}: the hyper-connection loop runs a sigmoid-gated delta net or gated attention with hyper-connection residuals"
        );
        if kind.ple {
            ple(il, res);
        }
        let mut cur = vec![0f32; t * e];
        let mut inject = vec![vec![]; t];
        for ti in 0..t {
            let (c, inj) = hc.mix(il, false, &res[ti * dh..(ti + 1) * dh]);
            cur[ti * e..(ti + 1) * e].copy_from_slice(&c);
            inject[ti] = inj;
        }
        let mut mixed = vec![0f32; t * e];
        mixer(il, &mut states[il], &cur, t, &mut mixed);
        ensure_finite(&mixed, il, "mixer output")?;
        for ti in 0..t {
            hc.combine(
                &mut res[ti * dh..(ti + 1) * dh],
                &mixed[ti * e..(ti + 1) * e],
                &inject[ti],
            );
        }
        let mut cur = vec![0f32; t * e];
        for ti in 0..t {
            let (c, inj) = hc.mix(il, true, &res[ti * dh..(ti + 1) * dh]);
            cur[ti * e..(ti + 1) * e].copy_from_slice(&c);
            inject[ti] = inj;
        }
        let mut moe_out = vec![0f32; t * e];
        ffn(il, &cur, t, &mut moe_out);
        ensure_finite(&moe_out, il, "expert output")?;
        for ti in 0..t {
            hc.combine(
                &mut res[ti * dh..(ti + 1) * dh],
                &moe_out[ti * e..(ti + 1) * e],
                &inject[ti],
            );
        }
    }
    Ok(())
}

/// Adds `b` to every `b.len()`-long row of `x` when there is a bias. The same loop as `qwen2moe::add_bias`, on a slice.
fn add_bias_slice(x: &mut [f32], b: Option<&[f32]>) {
    if let Some(b) = b {
        for row in x.chunks_mut(b.len()) {
            for (v, &bv) in row.iter_mut().zip(b) {
                *v += bv;
            }
        }
    }
}

/// [`attn_token`] for a chunk of `t` rows of `x`: the projections run once for the whole chunk (each weight row is
/// dequantised once), the rest stays per row in row order. `select` is called once per row before its attention, with
/// the row's input and position, and may append to the cache's indexer store; returning `None` attends every cell.
#[allow(clippy::too_many_arguments)] // the arm: weights, shape, cache, rope, input, rows, selection hook, output
pub(crate) fn attn_batch<F>(
    w: &AttnWeights<'_>,
    shape: &AttnShape,
    cache: &mut KvCache,
    eps: f32,
    n_rot: usize,
    rope_scaling: RopeScaling,
    x: &[f32],
    t: usize,
    start_pos: u32,
    sections: Option<&Sections>,
    mut select: F,
    att: &mut [f32],
) where
    F: FnMut(&mut KvCache, &[f32], u32) -> Option<Vec<usize>>,
{
    let (hd, nh, nkv) = (shape.head_dim, shape.n_head, shape.n_kv_head);
    assert!(t > 0 && x.len().is_multiple_of(t), "chunk width");
    let (mut qfull, mut kraw, mut vraw) = (
        vec![0f32; t * 2 * hd * nh],
        vec![0f32; t * hd * nkv],
        vec![0f32; t * hd * nkv],
    );
    w.q.matmul(x, t, &mut qfull);
    w.k.matmul(x, t, &mut kraw);
    w.v.matmul(x, t, &mut vraw);
    let qk = QkNormRope {
        head_dim: hd,
        n_head: nh,
        n_kv_head: nkv,
        q_norm: w.q_norm,
        k_norm: w.k_norm,
        eps,
        n_rot,
        rope_scaling,
    };
    let e = x.len() / t;
    for ti in 0..t {
        let pos = start_pos + ti as u32;
        let (qv, gate, kv) = qk.apply_with(
            &qfull[ti * 2 * hd * nh..(ti + 1) * 2 * hd * nh],
            &kraw[ti * hd * nkv..(ti + 1) * hd * nkv],
            pos,
            sections,
        );
        let sel = select(cache, &x[ti * e..(ti + 1) * e], pos);
        attend(
            shape,
            cache,
            &qv,
            &gate,
            &kv,
            &vraw[ti * hd * nkv..(ti + 1) * hd * nkv],
            sel.as_deref(),
            &mut att[ti * hd * nh..(ti + 1) * hd * nh],
        );
    }
}

/// The projections and the norm gain of one gated delta net (S17-R002).
pub(crate) struct LinearWeights<'a> {
    /// `linear_attn_qkv.weight`-style projection to the convolution input.
    pub(crate) qkv: &'a Matrix<'a>,
    /// The gate projection `z`.
    pub(crate) gate: &'a Matrix<'a>,
    /// The short convolution kernel, `conv_kernel * head_dim` values.
    pub(crate) conv_w: &'a [f32],
    /// `dt_bias`, one entry per value head.
    pub(crate) dt_bias: &'a [f32],
    /// `a`, one entry per value head.
    pub(crate) a: &'a [f32],
    /// The `beta` projection.
    pub(crate) beta: &'a Matrix<'a>,
    /// The `alpha` projection.
    pub(crate) alpha: &'a Matrix<'a>,
    /// The per-value-head RMS gain.
    pub(crate) norm: &'a [f32],
    /// The output projection.
    pub(crate) out: &'a Matrix<'a>,
}

/// The gated delta net arm for a chunk of `t` rows of `x` (S17-R002): the four projections run once for the whole chunk,
/// the convolution, the delta rule and the gated head norm stay per row in row order, and the output projection runs
/// once for the chunk. `act` is the one difference between the two delta nets: `qwen35moe` uses SiLU, `qwen4exp` a
/// sigmoid. Neither model traces inside this arm; the per-token arms keep their own trace stages, which differ.
#[allow(clippy::too_many_arguments)] // the arm: shape, state, weights, input, rows, epsilon, activation, output
pub(crate) fn linear_batch(
    sh: &crate::deltanet::LinearShape,
    ls: &mut crate::deltanet::LinearState,
    w: &LinearWeights<'_>,
    x: &[f32],
    t: usize,
    eps: f32,
    act: OutGate,
    out: &mut [f32],
) {
    let (cd, vd, nv, hd) = (sh.conv_dim(), sh.value_dim(), sh.n_v_heads, sh.head_dim);
    let (mut qkv_v, mut z) = (vec![0f32; t * cd], vec![0f32; t * vd]);
    let (mut beta_v, mut alpha_v) = (vec![0f32; t * nv], vec![0f32; t * nv]);
    w.qkv.matmul(x, t, &mut qkv_v);
    w.gate.matmul(x, t, &mut z);
    w.beta.matmul(x, t, &mut beta_v);
    w.alpha.matmul(x, t, &mut alpha_v);
    let mut normed = vec![0f32; t * vd];
    for ti in 0..t {
        let (bv, g) = delta_gates(
            &beta_v[ti * nv..(ti + 1) * nv],
            &alpha_v[ti * nv..(ti + 1) * nv],
            w.dt_bias,
            w.a,
        );
        let mut conv_out = vec![0f32; cd];
        conv_step(
            sh,
            ls,
            &qkv_v[ti * cd..(ti + 1) * cd],
            w.conv_w,
            &mut conv_out,
        );
        let mut o = vec![0f32; vd];
        delta_step(sh, ls, &conv_out, &g, &bv, eps, &mut o);
        gated_head_norm(
            &o,
            &z[ti * vd..(ti + 1) * vd],
            w.norm,
            eps,
            hd,
            act,
            &mut normed[ti * vd..(ti + 1) * vd],
        );
    }
    w.out.matmul(&normed, t, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in [-1, 1) (SplitMix64), so the tests need no extra dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    /// `|got - want| <= tol * (1 + |want|)` element by element.
    fn assert_close(got: &[f32], want: &[f64], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let err = (f64::from(g) - w).abs();
            assert!(
                err <= tol * (1.0 + w.abs()),
                "{what}[{i}]: got {g}, want {w}, error {err}"
            );
        }
    }

    /// Closed-form RMS norm with gain, in f64: `x / sqrt(mean(x^2) + eps) * w`.
    fn ref_rms_weighted(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let s = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(v, g)| v * s * g).collect()
    }

    /// Closed-form NEOX-style rotation of the first `n_rot` values of each head: pair `i` rotates by
    /// `pos * base^(-2i/n_rot)`, with the angle computed directly rather than by repeated multiplication.
    fn ref_rope_heads(x: &mut [f64], head_dim: usize, n_rot: usize, pos: u32, base: f64) {
        let half = n_rot / 2;
        for head in x.chunks_exact_mut(head_dim) {
            for i in 0..half {
                let theta = f64::from(pos) * base.powf(-2.0 * i as f64 / n_rot as f64);
                let (c, s) = (theta.cos(), theta.sin());
                let (x0, x1) = (head[i], head[i + half]);
                head[i] = x0 * c - x1 * s;
                head[i + half] = x0 * s + x1 * c;
            }
        }
    }

    fn to_f64(v: &[f32]) -> Vec<f64> {
        v.iter().map(|&x| f64::from(x)).collect()
    }

    // covers S17-R002
    #[test]
    fn qk_norm_rope_matches_closed_form_reference() {
        let mut r = Rng(7);
        // (head_dim, n_rot, heads, kv heads): includes a partial rotation (n_rot < head_dim) and a full one
        for &(hd, n_rot, nh, nkv) in &[(16, 8, 4, 2), (8, 8, 2, 1), (16, 16, 2, 2)] {
            let eps = 1e-6f32;
            let base = 10_000f32;
            let q_norm = r.vec(hd, 1.0);
            let k_norm = r.vec(hd, 1.0);
            let qk = QkNormRope {
                head_dim: hd,
                n_head: nh,
                n_kv_head: nkv,
                q_norm: &q_norm,
                k_norm: &k_norm,
                eps,
                n_rot,
                rope_scaling: RopeScaling::unscaled(base),
            };
            for pos in [0u32, 1, 7, 30] {
                let qfull = r.vec(2 * hd * nh, 2.0);
                let kraw = r.vec(hd * nkv, 2.0);
                let (q, gate, k) = qk.apply(&qfull, &kraw, pos);

                let mut want_q = Vec::new();
                let mut want_gate = Vec::new();
                for h in 0..nh {
                    let src = &qfull[h * 2 * hd..(h + 1) * 2 * hd];
                    want_q.extend(ref_rms_weighted(
                        &to_f64(&src[..hd]),
                        &to_f64(&q_norm),
                        f64::from(eps),
                    ));
                    want_gate.extend_from_slice(&src[hd..]);
                }
                ref_rope_heads(&mut want_q, hd, n_rot, pos, f64::from(base));
                let mut want_k = Vec::new();
                for h in 0..nkv {
                    want_k.extend(ref_rms_weighted(
                        &to_f64(&kraw[h * hd..(h + 1) * hd]),
                        &to_f64(&k_norm),
                        f64::from(eps),
                    ));
                }
                ref_rope_heads(&mut want_k, hd, n_rot, pos, f64::from(base));

                let tag = format!("hd={hd} n_rot={n_rot} pos={pos}");
                assert_close(&q, &want_q, 1e-4, &format!("q ({tag})"));
                assert_close(&k, &want_k, 1e-4, &format!("k ({tag})"));
                // the gate is a copy, not arithmetic: it must match bit for bit
                assert_eq!(gate, want_gate, "gate ({tag})");
            }
        }
    }

    // covers S17-R002
    #[test]
    fn delta_gates_matches_closed_form_reference() {
        let mut r = Rng(11);
        let n = 6;
        for _ in 0..8 {
            let beta_raw = r.vec(n, 4.0);
            // alpha + dt reaches above 20, where softplus is the identity
            let alpha_raw = r.vec(n, 30.0);
            let dt_bias = r.vec(n, 2.0);
            let a = r.vec(n, 1.0);
            let (beta, g) = delta_gates(&beta_raw, &alpha_raw, &dt_bias, &a);
            let want_beta: Vec<f64> = beta_raw
                .iter()
                .map(|&b| 1.0 / (1.0 + (-f64::from(b)).exp()))
                .collect();
            let want_g: Vec<f64> = (0..n)
                .map(|h| {
                    let x = f64::from(alpha_raw[h]) + f64::from(dt_bias[h]);
                    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                    sp * f64::from(a[h])
                })
                .collect();
            assert_close(&beta, &want_beta, 1e-5, "beta");
            assert_close(&g, &want_g, 1e-5, "g");
        }
    }

    // covers S17-R002
    #[test]
    fn gated_head_norm_matches_closed_form_reference() {
        let mut r = Rng(23);
        let (nv, hd) = (3, 8);
        let eps = 1e-6f32;
        let norm = r.vec(hd, 1.0);
        for act in [OutGate::Silu, OutGate::Sigmoid] {
            let o = r.vec(nv * hd, 3.0);
            let z = r.vec(nv * hd, 3.0);
            let mut out = vec![0f32; nv * hd];
            gated_head_norm(&o, &z, &norm, eps, hd, act, &mut out);

            let mut want = Vec::new();
            for h in 0..nv {
                want.extend(ref_rms_weighted(
                    &to_f64(&o[h * hd..(h + 1) * hd]),
                    &to_f64(&norm),
                    f64::from(eps),
                ));
            }
            for (w, &zv) in want.iter_mut().zip(&z) {
                let zf = f64::from(zv);
                *w *= match act {
                    OutGate::Silu => zf / (1.0 + (-zf).exp()),
                    OutGate::Sigmoid => 1.0 / (1.0 + (-zf).exp()),
                };
            }
            assert_close(&out, &want, 1e-5, &format!("{act:?}"));
        }
    }
}
