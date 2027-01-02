//! `qwen35moe` on the native Vulkan layer (queue item 3, V1-V3a): a whole model on one shared device: each layer is RMS
//! norm + gated delta-net (SiLU out-gate) or gated full attention (Q/K norm, IMRoPE, output gate), residual, post-norm,
//! then a routed MoE FFN with a sigmoid-gated shared expert or the dense SwiGLU FFN; the engine adds CPU embedding-row
//! lookup, output norm and head. `prefill` runs chunks of up to 64 tokens. Matrices are F32/F16/BF16 (dequantised, with activation rounding) or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/
//! IQ4_NL with the existing quantised activation + exact/k-quant matvec kernels.

use std::cell::RefCell;
use std::marker::PhantomData;

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::deltanet::LinearState;
use strata_engine::model::{LayerState, Qwen35Moe, SeqState};
use strata_engine::rope::{RopeScalingType, Sections, pair_on_extra_track, theta_scale};
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

use crate::plan::{KqKernel, kquant_grid};
use crate::pooled::{ExpertW, Experts, LayerExperts, Routed};
use crate::seq::{submit_with, upload_prepared, validate_tokens};
use crate::topk::TopOut;
use crate::weights::{Q35Role, WKind, kquant_tables_words, q35_prep_rows};
use crate::{Bind, Buffer, HostBuffer, Pipeline, Recorder, VkError, Vulkan, rust_shader, shader};

/// Maximum tokens in one batched prefill chunk.
const CHUNK35: usize = 64;
/// Rows allocated in chunk scratch: the cooperative GEMM tiles store 128 rows even for a partial chunk.
pub(crate) const PAD_ROWS: usize = 128;

pub(crate) fn err(s: impl Into<String>) -> VkError {
    VkError::new(s.into())
}

pub(crate) fn pc(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(crate) fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(crate) fn bytes_f32(v: &[u8]) -> Vec<f32> {
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

pub(crate) fn rope_pairs(
    n_rot: usize,
    pos: u32,
    freq_base: f32,
    sections: Option<&Sections>,
) -> Vec<f32> {
    let theta_scale = theta_scale(freq_base, n_rot);
    let mut theta = pos as f32;
    let mut out = Vec::with_capacity(n_rot);
    for pair in 0..n_rot / 2 {
        if sections.is_some_and(|s| pair_on_extra_track(pair, s)) {
            out.extend([1.0, 0.0]);
        } else {
            out.extend([theta.cos(), theta.sin()]);
        }
        theta *= theta_scale;
    }
    out
}

pub(crate) struct Mat {
    pub(crate) buf: Buffer,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) kind: WKind,
    pub(crate) round: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActFmt {
    Q8_0,
    Q8K,
}

/// The bytes of `t` rows `x` (`[t][e]`) and of the RoPE table of positions `pos..pos + t`, checked against `x`'s length.
/// The table is shared by every attention layer: `n_rot`, the base and the sections are per
/// model, so one table serves all of them.
pub(crate) fn hidden_row_bytes(
    model: &Qwen35Moe<'_>,
    x: &[f32],
    t: usize,
    pos: usize,
) -> Result<(Vec<u8>, Vec<u8>), VkError> {
    let hp = &model.hp;
    if x.len() != t * hp.n_embd {
        return Err(err(format!(
            "input has {} values, expected {}",
            x.len(),
            t * hp.n_embd
        )));
    }
    let sections = model.rope_sections();
    let mut rope = Vec::with_capacity(t * hp.n_rot);
    for i in 0..t {
        rope.extend_from_slice(&rope_pairs(
            hp.n_rot,
            (pos + i) as u32,
            hp.rope_base,
            sections.as_ref(),
        ));
    }
    Ok((f32s(x), f32s(&rope)))
}

/// [`hidden_row_bytes`] uploaded now, in its own submission, into `hidden` and `table`. Only the layer-by-layer test
/// oracles upload this way; the model's paths record the copy in their first submission instead.
#[cfg(test)]
pub(crate) fn upload_hidden_rows(
    vk: &Vulkan,
    model: &Qwen35Moe<'_>,
    hidden: &Buffer,
    table: &Buffer,
    x: &[f32],
    t: usize,
    pos: usize,
) -> Result<(), VkError> {
    let (x_bytes, rope_bytes) = hidden_row_bytes(model, x, t, pos)?;
    vk.upload_many_separate(&[
        (hidden, 0, x_bytes.as_slice()),
        (table, 0, rope_bytes.as_slice()),
    ])
}

fn act_fmt(kind: WKind) -> Option<ActFmt> {
    match kind {
        WKind::Q8_0 => Some(ActFmt::Q8_0),
        WKind::Quant(4) => Some(ActFmt::Q8_0),
        WKind::Quant(_) => Some(ActFmt::Q8K),
        WKind::F32 => None,
    }
}

pub(crate) struct Pipes {
    pub(crate) rmsnorm: Pipeline,
    pub(crate) mv32: Pipeline,
    pub(crate) round_act: Pipeline,
    pub(crate) add: Pipeline,
    pub(crate) bias: Pipeline,
    pub(crate) bias_at: Pipeline,
    pub(crate) delta_gates: Option<Pipeline>,
    pub(crate) delta_conv: Option<Pipeline>,
    pub(crate) gdn_gate: Option<Pipeline>,
    pub(crate) attn_split: Option<Pipeline>,
    pub(crate) rope: Option<Pipeline>,
    pub(crate) rope_norm: Option<Pipeline>,
    pub(crate) copy_rows: Option<Pipeline>,
    pub(crate) attention: Option<Pipeline>,
    pub(crate) gptoss_attention: Option<Pipeline>,
    /// For a head width above 256 (`gemma4`).
    pub(crate) gptoss_attention_wide: Option<Pipeline>,
    pub(crate) gptoss_attention_fast: Option<Pipeline>,
    pub(crate) gptoss_attention_split: Option<Pipeline>,
    pub(crate) sigmoid_gate: Option<Pipeline>,
    pub(crate) silu_mul: Pipeline,
    pub(crate) swiglu_oai: Option<Pipeline>,
    pub(crate) gelu_mul: Option<Pipeline>,
    pub(crate) scale: Option<Pipeline>,
    pub(crate) route: Option<Pipeline>,
    pub(crate) route_t: Option<Pipeline>,
    pub(crate) moe_combine: Option<Pipeline>,
    pub(crate) moe_combine_t: Option<Pipeline>,
    pub(crate) rows: Option<Pipeline>,
    pub(crate) mxfp4_chunk: Option<Pipeline>,
    pub(crate) mxfp4_ids: Option<Pipeline>,
    pub(crate) mxfp4_rows_ids: Option<Pipeline>,
    pub(crate) moe_group: Option<Pipeline>,
    pub(crate) mxfp4_grouped_rows: Option<Pipeline>,
    pub(crate) expert_bias_ids: Option<Pipeline>,
    pub(crate) mamba2_conv: Option<Pipeline>,
    pub(crate) mamba2_scan: Option<Pipeline>,
    pub(crate) group_rms_norm: Option<Pipeline>,
    pub(crate) relu_sq: Option<Pipeline>,
    pub(crate) route_sigmoid: Option<Pipeline>,
    pub(crate) lfm2_conv: Option<Pipeline>,
    pub(crate) route_lfm2: Option<Pipeline>,
    pub(crate) lfm2_conv_t: Option<Pipeline>,
    pub(crate) route_lfm2_t: Option<Pipeline>,
    pub(crate) mamba2_conv_t: Option<Pipeline>,
    pub(crate) mamba2_scan_t: Option<Pipeline>,
    pub(crate) group_rms_norm_t: Option<Pipeline>,
    pub(crate) route_sigmoid_t: Option<Pipeline>,
    pub(crate) q8_ids: Option<Pipeline>,
    pub(crate) q8_ids_rows: Option<Pipeline>,
    pub(crate) kquant_ids: Option<Pipeline>,
    pub(crate) kquant_ids_rows: Option<Pipeline>,
    pub(crate) route_ds2: Option<Pipeline>,
    pub(crate) quant_q8_0: Pipeline,
    pub(crate) quant_q8_k: Pipeline,
    pub(crate) quant_f16: Pipeline,
    pub(crate) matvec_q8_0: Pipeline,
    pub(crate) matvec_q8_0_coalesced: Pipeline,
    pub(crate) kquant: Pipeline,
    pub(crate) kquant_tiled: Pipeline,
    pub(crate) gemm_q8_0_coop: Pipeline,
    pub(crate) gemm_f32_coop: Pipeline,
    /// Use the cooperative-matrix prompt GEMMs on production-width models.
    pub(crate) coop: bool,
    pub(crate) kvt: Buffer,
}

impl Pipes {
    pub(crate) fn load(
        vk: &Vulkan,
        delta: bool,
        attn: bool,
        moe: bool,
        n_embd: usize,
    ) -> Result<Self, VkError> {
        let kvt_words = kquant_tables_words();
        let kvt = vk.buffer((4 * kvt_words.len()) as u64)?;
        vk.upload(
            &kvt,
            &kvt_words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        Ok(Self {
            rmsnorm: mk(vk, "rmsnorm", 3, 12, None)?,
            mv32: mk(vk, "matvec_f32_t", 3, 12, None)?,
            round_act: mk_rust(vk, "round_act::round_act", 2, 16, None)?,
            add: mk(vk, "add", 3, 4, None)?,
            bias: mk_rust(vk, "bias::add_bias_rows", 2, 8, None)?,
            bias_at: mk_rust(vk, "bias::add_bias_rows_at", 2, 16, None)?,
            delta_gates: opt(vk, delta, "delta_gates", 5, 8, None)?,
            delta_conv: opt(vk, delta, "delta_conv", 5, 16, None)?,
            gdn_gate: opt(vk, delta, "gdn_gate", 8, 20, None)?,
            attn_split: opt(vk, attn, "attn_split", 3, 12, None)?,
            rope: opt(vk, attn, "rope_neox", 3, 24, None)?,
            rope_norm: opt_rust(vk, attn, "rope::rope_norm", 3, 24, None)?,
            copy_rows: opt(vk, attn, "copy_rows", 2, 12, None)?,
            attention: opt(vk, attn, "attention_prompt", 4, 24, None)?,
            gptoss_attention: opt_rust(vk, attn, "gptoss::attention_sink_window", 5, 28, None)?,
            gptoss_attention_wide: opt_rust(
                vk,
                attn,
                "gptoss::attention_sink_window_wide",
                5,
                28,
                None,
            )?,
            gptoss_attention_fast: opt_rust(
                vk,
                attn,
                "gptoss::attention_sink_window_fast",
                5,
                28,
                Some(32),
            )?,
            gptoss_attention_split: opt_rust(
                vk,
                attn,
                "gptoss::attention_sink_window_split",
                5,
                28,
                Some(32),
            )?,
            sigmoid_gate: opt(vk, attn, "sigmoid_gate", 2, 4, None)?,
            silu_mul: mk(vk, "silu_mul", 3, 4, None)?,
            swiglu_oai: opt_rust(vk, moe, "gptoss::swiglu_oai", 3, 16, None)?,
            gelu_mul: opt_rust(vk, attn, "gemma4::gelu_mul", 3, 4, None)?,
            scale: opt_rust(vk, attn, "gemma4::scale", 1, 8, None)?,
            route: opt(vk, moe, "route_fast", 4, 16, Some(32))?,
            route_t: opt_rust(vk, moe, "route::route_t", 4, 16, None)?,
            moe_combine: opt_rust(vk, moe, "moe::moe_combine", 6, 16, None)?,
            moe_combine_t: opt_rust(vk, moe, "moe::moe_combine_t", 6, 32, None)?,
            rows: opt_rust(vk, moe, "rows::gather_scatter", 3, 16, None)?,
            mxfp4_chunk: opt(vk, moe, "expert_mxfp4_chunk", 5, 16, None)?,
            mxfp4_ids: opt(vk, moe, "expert_mxfp4_ids", 5, 20, None)?,
            mxfp4_rows_ids: opt(vk, moe, "expert_mxfp4_rows_ids", 6, 20, None)?,
            moe_group: opt(vk, moe, "moe_group", 5, 16, None)?,
            mxfp4_grouped_rows: opt(vk, moe, "expert_mxfp4_grouped_rows", 7, 20, None)?,
            expert_bias_ids: opt_rust(vk, moe, "gptoss::expert_bias_ids", 3, 16, None)?,
            mamba2_conv: opt_rust(vk, attn, "nemotron::mamba2_conv", 5, 12, None)?,
            mamba2_scan: opt_rust(vk, attn, "nemotron::mamba2_scan", 7, 20, None)?,
            group_rms_norm: opt_rust(vk, attn, "nemotron::group_rms_norm", 3, 12, None)?,
            relu_sq: opt_rust(vk, attn, "nemotron::relu_sq", 1, 4, None)?,
            route_sigmoid: opt_rust(vk, moe, "nemotron::route_sigmoid", 5, 16, None)?,
            lfm2_conv: opt_rust(vk, attn, "lfm2::lfm2_conv", 4, 8, None)?,
            route_lfm2: opt_rust(vk, moe, "lfm2::route_lfm2", 5, 20, None)?,
            lfm2_conv_t: opt_rust(vk, attn, "lfm2::lfm2_conv_t", 4, 12, None)?,
            route_lfm2_t: opt_rust(vk, moe, "lfm2::route_lfm2_t", 5, 20, None)?,
            mamba2_conv_t: opt_rust(vk, attn, "nemotron::mamba2_conv_t", 5, 20, None)?,
            mamba2_scan_t: opt_rust(vk, attn, "nemotron::mamba2_scan_t", 7, 28, None)?,
            group_rms_norm_t: opt_rust(vk, attn, "nemotron::group_rms_norm_t", 3, 16, None)?,
            route_sigmoid_t: opt_rust(vk, moe, "nemotron::route_sigmoid_t", 5, 16, None)?,
            q8_ids: opt(
                vk,
                moe && vk.buffer_device_address(),
                "matvec_q8_0_ids",
                5,
                16,
                None,
            )?,
            q8_ids_rows: opt(
                vk,
                moe && vk.buffer_device_address(),
                "matvec_q8_0_rows_ids",
                5,
                20,
                None,
            )?,
            kquant_ids: opt(
                vk,
                moe && vk.buffer_device_address(),
                "kquant_matvec_ids",
                6,
                16,
                None,
            )?,
            kquant_ids_rows: opt(
                vk,
                moe && vk.buffer_device_address(),
                "kquant_matvec_rows_ids",
                6,
                20,
                None,
            )?,
            route_ds2: opt_rust(vk, moe, "route::route_ds2", 6, 32, None)?,
            quant_q8_0: mk_rust(vk, "q8k::quant_q8_0", 3, 16, None)?,
            quant_q8_k: mk_rust(vk, "q8k::quant_q8_k", 3, 16, None)?,
            quant_f16: mk(vk, "quant_f16", 3, 16, None)?,
            matvec_q8_0: mk(vk, "matvec_q8_0_exact", 4, 8, None)?,
            matvec_q8_0_coalesced: mk(vk, "matvec_q8_0_coalesced", 4, 8, None)?,
            kquant: mk(vk, "kquant_matvec_t", 5, 16, None)?,
            kquant_tiled: mk(vk, "kquant_matvec_tiled", 5, 16, None)?,
            gemm_q8_0_coop: mk(vk, "gemm_q8_0_coop", 3, 12, Some(32))?,
            gemm_f32_coop: mk(vk, "gemm_f32_coop", 3, 12, Some(32))?,
            coop: n_embd >= 1024,
            kvt,
        })
    }
}

/// A borrowed shared device + pipeline set for layer/head calls.
#[derive(Clone, Copy)]
pub(crate) struct Dev<'a> {
    pub(crate) vk: &'a Vulkan,
    pub(crate) pipes: &'a Pipes,
}

/// A kernel [`Pipes`] loads only for some engines; `what` names it in the error.
pub(crate) fn need<'a>(pipe: &'a Option<Pipeline>, what: &str) -> Result<&'a Pipeline, VkError> {
    pipe.as_ref()
        .ok_or_else(|| err(format!("{what} pipeline missing")))
}

/// Per-token activation scratch sized for the widest matrix input of the caller.
pub(crate) struct ActScratch {
    pub(crate) rounded: Buffer,
    pub(crate) q: Buffer,
    pub(crate) d: Buffer,
    /// f16 activation copy for the Q8_0 cooperative prompt GEMM, padded to [`PAD_ROWS`] rows.
    pub(crate) f16: Buffer,
}

impl ActScratch {
    pub(crate) fn new(vk: &Vulkan, max_cols: usize, rows: usize) -> Result<Self, VkError> {
        let values = rows * max_cols;
        Ok(Self {
            rounded: vk.buffer((4 * values) as u64)?,
            q: vk.buffer((4 * values) as u64)?,
            d: vk.buffer((4 * rows * max_cols.div_ceil(32).max(1)) as u64)?,
            f16: vk.buffer((2 * rows * max_cols) as u64)?,
        })
    }
}

/// Row-batched scratch for one `CHUNK35`-token prefill chunk of a layer.
struct ChunkScratch {
    norm: Buffer,
    mixed: Buffer,
    residual: Buffer,
    norm2: Buffer,
    qkv: Buffer,
    z: Buffer,
    alpha: Buffer,
    beta: Buffer,
    conv_out: Buffer,
    gb: Buffer,
    o_d: Buffer,
    normed_d: Buffer,
    qfull: Buffer,
    qraw: Buffer,
    gate: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qn: Buffer,
    kn: Buffer,
    qrot: Buffer,
    att: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    ffn_out: Buffer,
    router_logits: Buffer,
    route_probs: Buffer,
    route_ids: Buffer,
    wts: Buffer,
    sh_out: Buffer,
    sg: Buffer,
    down_all: Buffer,
    zero: Buffer,
    expert_x: Buffer,
    expert_out: Buffer,
    /// The row indices of each expert batch, written by the host (never read back): a mapped device buffer. Behind a
    /// `RefCell` so the layers can be borrowed shared while the host writes them.
    expert_idx: RefCell<HostBuffer>,
    /// The route ids of the chunk, copied here by the prefix; the host reads them after that submission.
    route_host: HostBuffer,
}

impl ChunkScratch {
    #[allow(
        clippy::too_many_arguments,
        reason = "the layer's weight dimensions all size one chunk scratch"
    )]
    fn new(
        vk: &Vulkan,
        e: usize,
        conv_dim: usize,
        value_dim: usize,
        nv: usize,
        qdim: usize,
        kvdim: usize,
        max_ff: usize,
        ne: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        let t = CHUNK35.max(PAD_ROWS);
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
        Ok(Self {
            norm: b(t * e)?,
            mixed: b(t * e)?,
            residual: b(t * e)?,
            norm2: b(t * e)?,
            qkv: b(t * conv_dim)?,
            z: b(t * value_dim)?,
            alpha: b(t * nv)?,
            beta: b(t * nv)?,
            conv_out: b(t * conv_dim)?,
            gb: b(t * 2 * nv)?,
            o_d: b(t * value_dim)?,
            normed_d: b(t * value_dim)?,
            qfull: b(t * 2 * qdim)?,
            qraw: b(t * qdim)?,
            gate: b(t * qdim)?,
            kraw: b(t * kvdim)?,
            vraw: b(t * kvdim)?,
            qn: b(t * qdim)?,
            kn: b(t * kvdim)?,
            qrot: b(t * qdim)?,
            att: b(t * qdim)?,
            g: b(t * max_ff)?,
            u: b(t * max_ff)?,
            act: b(t * max_ff)?,
            ffn_out: b(t * e)?,
            router_logits: b(t * ne)?,
            route_probs: b(t * ne)?,
            route_ids: b(t * k)?,
            wts: b(t * k)?,
            sh_out: b(t * e)?,
            sg: b(t)?,
            down_all: b(t * k * e)?,
            zero: zero(vk, 4 * e as u64)?,
            expert_x: b(t * e)?,
            expert_out: b(t * e)?,
            // sized at least 4 bytes: a dense model has no experts used, and a zero-byte buffer is refused
            expert_idx: RefCell::new(vk.device_buffer_mapped((8 * t * k).max(4) as u64)?),
            route_host: vk.host_readback_mapped((4 * t * k).max(4) as u64)?,
        })
    }
}

struct DenseW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

const EXPERT_TENSORS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"];

/// The pool of a `qwen35moe` file's routed experts.
fn moe_experts(
    set: &GgufSet,
    hp: &strata_engine::model::Hparams,
    budget: u64,
) -> Result<Experts, VkError> {
    let (e, ff) = (hp.n_embd, hp.n_ff_exp);
    let tensors = (0..hp.n_layer)
        .map(|il| LayerExperts::gate_up_down(il, e, ff))
        .collect();
    Experts::new(
        set,
        |set, t, expert| {
            q35_prep_rows(
                set,
                &t.name,
                t.cols,
                t.rows,
                t.base_row,
                Some(expert),
                Q35Role::Matrix,
            )
        },
        hp.n_expert,
        tensors,
        budget,
    )
}

struct MoeW {
    router: Mat,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    sh_gate_inp: Mat,
    /// Routed expert width.
    ff: usize,
}

/// The scratch of one routed slot on the decode path: every routed expert has its own, so that their dispatches overlap.
struct Lane {
    g: Buffer,
    u: Buffer,
    act: Buffer,
    scratch: ActScratch,
}

struct MoeScratch {
    /// One per routed slot.
    lanes: Vec<Lane>,
    logits: Buffer,
    probs: Buffer,
    ids: Buffer,
    wts: Buffer,
    sh_out: Buffer,
    sg: Buffer,
    down_all: Buffer,
    zero: Buffer,
    /// The route ids of the token, copied here by the prefix; the host reads them after that submission.
    route_host: HostBuffer,
}

#[allow(clippy::large_enum_variant)]
enum Ffn {
    Dense(DenseW),
    Moe(MoeW, MoeScratch),
}

struct DeltaW {
    qkv: Mat,
    gate: Mat,
    alpha: Mat,
    beta: Mat,
    out: Mat,
    conv_w: Buffer,
    dt_bias: Buffer,
    a_gain: Buffer,
    norm: Buffer,
}

struct DeltaScratch {
    qkv: Buffer,
    z: Buffer,
    alpha: Buffer,
    beta: Buffer,
    conv_out: Buffer,
    gb: Buffer,
    o: Buffer,
    normed: Buffer,
    hist: Buffer,
    state: Buffer,
    snap: Buffer,
}

struct AttnW {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
}

struct AttnScratch {
    qfull: Buffer,
    qraw: Buffer,
    gate: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qn: Buffer,
    kn: Buffer,
    qrot: Buffer,
    att: Buffer,
    kc: Buffer,
    vc: Buffer,
}

#[allow(clippy::large_enum_variant)]
enum Mixer {
    Delta(DeltaW, DeltaScratch),
    Attn(AttnW, AttnScratch),
}

/// One `qwen35moe` layer on the device: norm + mixer + residual + post-norm + MoE/dense FFN.
pub(crate) struct Qwen35Layer<'a> {
    attn_norm: Buffer,
    post_norm: Buffer,
    mixer: Mixer,
    ffn: Ffn,
    cur: Buffer,
    mixed: Buffer,
    residual: Buffer,
    cur2: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    ffn_out: Buffer,
    scratch: ActScratch,
    chunk: ChunkScratch,
    e: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_ff: usize,
    sh_ff: usize,
    eps: f32,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_rot: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    conv_kernel: usize,
    conv_dim: usize,
    max_ctx: usize,
    pos: usize,
    _set: PhantomData<&'a GgufSet>,
}

pub(crate) fn mk(
    vk: &Vulkan,
    name: &str,
    nb: u32,
    push: u32,
    sg: Option<u32>,
) -> Result<Pipeline, VkError> {
    let spv = shader(name).ok_or_else(|| {
        err(format!(
            "shader {name}: glslc was not available at build time"
        ))
    })?;
    let mut p = vk.pipeline(spv, nb, push, sg)?;
    p.set_label(name);
    Ok(p)
}

fn mk_rust(
    vk: &Vulkan,
    key: &str,
    nb: u32,
    push: u32,
    sg: Option<u32>,
) -> Result<Pipeline, VkError> {
    let spv = rust_shader(key).ok_or_else(|| err(format!("rust shader {key} was not built")))?;
    let mut p = vk.pipeline_named(key, spv, nb, push, sg)?;
    p.set_label(key);
    Ok(p)
}

fn opt(
    vk: &Vulkan,
    need: bool,
    name: &str,
    nb: u32,
    push: u32,
    sg: Option<u32>,
) -> Result<Option<Pipeline>, VkError> {
    if need {
        Ok(Some(mk(vk, name, nb, push, sg)?))
    } else {
        Ok(None)
    }
}

fn opt_rust(
    vk: &Vulkan,
    need: bool,
    key: &str,
    nb: u32,
    push: u32,
    sg: Option<u32>,
) -> Result<Option<Pipeline>, VkError> {
    if need {
        Ok(Some(mk_rust(vk, key, nb, push, sg)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn upload_f32(vk: &Vulkan, v: &[f32]) -> Result<Buffer, VkError> {
    let b = vk.weight_buffer((4 * v.len()).max(4) as u64)?;
    vk.upload(&b, &f32s(v))?;
    Ok(b)
}

pub(crate) fn zero(vk: &Vulkan, bytes: u64) -> Result<Buffer, VkError> {
    let b = vk.buffer(bytes.max(4))?;
    vk.fill_zero(&b)?;
    Ok(b)
}

pub(crate) fn vec_f32(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    len: usize,
) -> Result<Buffer, VkError> {
    let v = set
        .values(name, len)
        .map_err(|e| err(format!("{name}: {e}")))?;
    upload_f32(vk, &v)
}

fn load_mat_ex(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    expert: Option<(usize, usize)>,
    role: Q35Role,
) -> Result<Mat, VkError> {
    let p = q35_prep_rows(set, name, cols, rows, 0, expert, role)?;
    let mat = upload_prepared(vk, name, cols, rows, p)?;
    if expert.is_none() {
        crate::seq::release_uploaded(set, name);
    }
    Ok(mat)
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    role: Q35Role,
) -> Result<Mat, VkError> {
    load_mat_ex(vk, set, name, cols, rows, None, role)
}

pub(crate) fn d(
    vk: &Vulkan,
    rec: &mut Recorder,
    pipe: &Pipeline,
    binds: &[Bind<'_>],
    push: &[u8],
    grid: [u32; 3],
) -> Result<(), VkError> {
    vk.dispatch(rec, pipe, binds, push, grid)?;
    vk.barrier(rec);
    Ok(())
}

pub(crate) fn silu_mul_flat(
    dev: &Dev,
    rec: &mut Recorder,
    g: &Buffer,
    u: &Buffer,
    act: &Buffer,
    n: usize,
) -> Result<(), VkError> {
    d(
        dev.vk,
        rec,
        &dev.pipes.silu_mul,
        &[Bind::all(g), Bind::all(u), Bind::all(act)],
        &pc(&[n as u32]),
        [(n as u32).div_ceil(64).max(1), 1, 1],
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "device, recorder, pipeline, source, gain, destination, width, rows and eps"
)]
pub(crate) fn rmsnorm(
    vk: &Vulkan,
    rec: &mut Recorder,
    pipe: &Pipeline,
    x: &Buffer,
    g: &Buffer,
    y: &Buffer,
    n: usize,
    rows: usize,
    eps: f32,
) -> Result<(), VkError> {
    d(
        vk,
        rec,
        pipe,
        &[Bind::all(x), Bind::all(g), Bind::all(y)],
        &pc(&[n as u32, rows as u32, eps.to_bits()]),
        [rows as u32, 1, 1],
    )
}

fn quantize_act_rows(
    dev: &Dev,
    scratch: &ActScratch,
    rec: &mut Recorder,
    x: Bind<'_>,
    cols: usize,
    rows: usize,
    fmt: ActFmt,
) -> Result<(), VkError> {
    quantize_act_dispatch(dev, scratch, rec, x, cols, rows, fmt)?;
    dev.vk.barrier(rec);
    Ok(())
}

/// [`quantize_act_rows`] without the barrier after it.
fn quantize_act_dispatch(
    dev: &Dev,
    scratch: &ActScratch,
    rec: &mut Recorder,
    x: Bind<'_>,
    cols: usize,
    rows: usize,
    fmt: ActFmt,
) -> Result<(), VkError> {
    let nb = match fmt {
        ActFmt::Q8_0 => cols / 32,
        ActFmt::Q8K => cols / 256,
    };
    let nblocks = (rows * nb).max(1) as u32;
    let pipe = match fmt {
        ActFmt::Q8_0 => &dev.pipes.quant_q8_0,
        ActFmt::Q8K => &dev.pipes.quant_q8_k,
    };
    dev.vk.dispatch(
        rec,
        pipe,
        &[x, Bind::all(&scratch.q), Bind::all(&scratch.d)],
        &pc(&[nblocks, 0, 0, 0]),
        [nblocks, 1, 1],
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "device, scratch, recorder, matrix, input/output ranges and row count are all in scope"
)]
pub(crate) fn matvec_rows(
    dev: &Dev,
    scratch: &ActScratch,
    rec: &mut Recorder,
    m: &Mat,
    x: Bind<'_>,
    y: Bind<'_>,
    rows: usize,
) -> Result<(), VkError> {
    let vk = dev.vk;
    let pipes = dev.pipes;
    let t = rows as u32;
    match m.kind {
        WKind::F32 => {
            let input = if let Some(mode) = m.round {
                let n = rows * m.cols;
                d(
                    vk,
                    rec,
                    &pipes.round_act,
                    &[x, Bind::all(&scratch.rounded)],
                    &pc(&[n as u32, mode, 0, 0]),
                    [(n as u32).div_ceil(64).max(1), 1, 1],
                )?;
                Bind::all(&scratch.rounded)
            } else {
                x
            };
            if pipes.coop
                && rows >= 32
                && m.rows.is_multiple_of(64)
                && m.cols.is_multiple_of(64)
                && m.cols >= 512
            {
                return d(
                    vk,
                    rec,
                    &pipes.gemm_f32_coop,
                    &[Bind::all(&m.buf), input, y],
                    &pc(&[t, m.rows as u32, m.cols as u32]),
                    [
                        (m.rows as u32).div_ceil(64).max(1),
                        t.div_ceil(PAD_ROWS as u32).max(1),
                        1,
                    ],
                );
            }
            d(
                vk,
                rec,
                &pipes.mv32,
                &[Bind::all(&m.buf), input, y],
                &pc(&[m.rows as u32, m.cols as u32, t]),
                [m.rows as u32, t, 1],
            )
        }
        WKind::Q8_0 => {
            let nb = m.cols / 32;
            quantize_act_rows(dev, scratch, rec, x, m.cols, rows, ActFmt::Q8_0)?;
            if pipes.coop
                && rows >= 32
                && m.rows.is_multiple_of(64)
                && m.cols.is_multiple_of(64)
                && m.cols >= 256
            {
                let nblocks = rows * nb;
                d(
                    vk,
                    rec,
                    &pipes.quant_f16,
                    &[
                        Bind::all(&scratch.q),
                        Bind::all(&scratch.d),
                        Bind::all(&scratch.f16),
                    ],
                    &pc(&[nblocks as u32, 0, 0, 0]),
                    [(nblocks as u32).div_ceil(8).max(1), 1, 1],
                )?;
                return d(
                    vk,
                    rec,
                    &pipes.gemm_q8_0_coop,
                    &[Bind::all(&m.buf), Bind::all(&scratch.f16), y],
                    &pc(&[t, m.rows as u32, m.cols as u32]),
                    [
                        (m.rows as u32).div_ceil(64).max(1),
                        t.div_ceil(PAD_ROWS as u32).max(1),
                        1,
                    ],
                );
            }
            if m.rows > 512 {
                d(
                    vk,
                    rec,
                    &pipes.matvec_q8_0_coalesced,
                    &[
                        Bind::all(&m.buf),
                        Bind::all(&scratch.q),
                        Bind::all(&scratch.d),
                        y,
                    ],
                    &pc(&[m.rows as u32, nb as u32]),
                    [(m.rows as u32).div_ceil(8).max(1), t, 1],
                )
            } else {
                d(
                    vk,
                    rec,
                    &pipes.matvec_q8_0,
                    &[
                        Bind::all(&m.buf),
                        Bind::all(&scratch.q),
                        Bind::all(&scratch.d),
                        y,
                    ],
                    &pc(&[m.rows as u32, nb as u32]),
                    [(m.rows as u32).div_ceil(64).max(1), t, 1],
                )
            }
        }
        WKind::Quant(kind) => {
            let fmt =
                act_fmt(m.kind).ok_or_else(|| err("quantised matrix has no activation format"))?;
            quantize_act_rows(dev, scratch, rec, x, m.cols, rows, fmt)?;
            dispatch_kquant(dev, scratch, rec, m, kind, y, rows)?;
            vk.barrier(rec);
            Ok(())
        }
    }
}

/// The product of a k-quant matrix and the `rows` rows in `scratch.q`/`scratch.d`, without the barrier after it. Several
/// rows go to the tiled kernel, which reads the weights once for a tile of them ([`kquant_grid`]); the bits are the same.
fn dispatch_kquant(
    dev: &Dev,
    scratch: &ActScratch,
    rec: &mut Recorder,
    m: &Mat,
    kind: u32,
    y: Bind<'_>,
    rows: usize,
) -> Result<(), VkError> {
    let (kernel, grid) = kquant_grid(m.rows, rows);
    let pipe = match kernel {
        KqKernel::PerRow => &dev.pipes.kquant,
        KqKernel::Tiled => &dev.pipes.kquant_tiled,
    };
    dev.vk.dispatch(
        rec,
        pipe,
        &[
            Bind::all(&m.buf),
            Bind::all(&scratch.q),
            Bind::all(&scratch.d),
            y,
            Bind::all(&dev.pipes.kvt),
        ],
        &pc(&[m.rows as u32, m.cols as u32, kind, rows as u32]),
        grid,
    )
}

/// One-row products that have nothing in common but the recording: each has its own scratch, input and output. When all
/// are k-quants the activation quantisations overlap and then the products; otherwise they run one at a time. The same
/// bits either way.
pub(crate) fn matvec_joined(
    dev: &Dev,
    rec: &mut Recorder,
    items: &[(&ActScratch, &Mat, &Buffer, Bind<'_>)],
) -> Result<(), VkError> {
    if !items
        .iter()
        .all(|(_, m, _, _)| matches!(m.kind, WKind::Quant(_)))
    {
        for &(scratch, m, x, y) in items {
            matvec_rows(dev, scratch, rec, m, Bind::all(x), y, 1)?;
        }
        return Ok(());
    }
    for &(scratch, m, x, _) in items {
        let fmt = act_fmt(m.kind).ok_or_else(|| err("a matrix changed its kind"))?;
        quantize_act_dispatch(dev, scratch, rec, Bind::all(x), m.cols, 1, fmt)?;
    }
    dev.vk.barrier(rec);
    for &(scratch, m, _, y) in items {
        let WKind::Quant(kind) = m.kind else {
            return Err(err("a matrix changed its kind"));
        };
        dev.vk.dispatch(
            rec,
            &dev.pipes.kquant,
            &[
                Bind::all(&m.buf),
                Bind::all(&scratch.q),
                Bind::all(&scratch.d),
                y,
                Bind::all(&dev.pipes.kvt),
            ],
            &pc(&[m.rows as u32, m.cols as u32, kind, 1]),
            [(m.rows as u32).div_ceil(8).max(1), 1, 1],
        )?;
    }
    dev.vk.barrier(rec);
    Ok(())
}

/// [`matvec_rows`] of several matrices over one input. When they are all k-quants that read the same activation format,
/// `x` is quantised once and the products overlap (they write separate outputs and only read the scratch); otherwise
/// they run one at a time. The same bits either way.
pub(crate) fn matvec_rows_shared(
    dev: &Dev,
    scratch: &ActScratch,
    rec: &mut Recorder,
    ms: &[(&Mat, &Buffer)],
    x: &Buffer,
    rows: usize,
) -> Result<(), VkError> {
    let shared = ms.first().and_then(|(first, _)| {
        let fmt = act_fmt(first.kind)?;
        ms.iter()
            .all(|(m, _)| {
                matches!(m.kind, WKind::Quant(_))
                    && act_fmt(m.kind) == Some(fmt)
                    && m.cols == first.cols
            })
            .then_some((fmt, first.cols))
    });
    let Some((fmt, cols)) = shared else {
        for (m, y) in ms {
            matvec_rows(dev, scratch, rec, m, Bind::all(x), Bind::all(y), rows)?;
        }
        return Ok(());
    };
    quantize_act_rows(dev, scratch, rec, Bind::all(x), cols, rows, fmt)?;
    for (m, y) in ms {
        let WKind::Quant(kind) = m.kind else {
            return Err(err("a matrix changed its kind"));
        };
        dispatch_kquant(dev, scratch, rec, m, kind, Bind::all(y), rows)?;
    }
    dev.vk.barrier(rec);
    Ok(())
}

/// The quantised activation format a matrix's matvec consumes (`0` = Q8_0, `1` = Q8K), or `None` for F32 matrices.
pub(crate) fn act_fmt_code(m: &Mat) -> Option<u8> {
    act_fmt(m.kind).map(|f| match f {
        ActFmt::Q8_0 => 0,
        ActFmt::Q8K => 1,
    })
}

/// Quantises `x` into `scratch.q`/`scratch.d` for matrices of activation format `fmt` (see [`act_fmt_code`]).
pub(crate) fn quantize_act_for(
    dev: &Dev,
    scratch: &ActScratch,
    rec: &mut Recorder,
    x: Bind<'_>,
    cols: usize,
    rows: usize,
    fmt: u8,
) -> Result<(), VkError> {
    let f = if fmt == 0 { ActFmt::Q8_0 } else { ActFmt::Q8K };
    quantize_act_rows(dev, scratch, rec, x, cols, rows, f)
}

/// [`quantize_act_for`] without the barrier after it.
pub(crate) fn quantize_act_unsynced_for(
    dev: &Dev,
    scratch: &ActScratch,
    rec: &mut Recorder,
    x: Bind<'_>,
    cols: usize,
    rows: usize,
    fmt: u8,
) -> Result<(), VkError> {
    let f = if fmt == 0 { ActFmt::Q8_0 } else { ActFmt::Q8K };
    quantize_act_dispatch(dev, scratch, rec, x, cols, rows, f)
}

/// Single-token matvec for a quantised matrix whose input is already in `scratch.q`/`scratch.d` (one row).
pub(crate) fn matvec_rows_prepared(
    dev: &Dev,
    scratch: &ActScratch,
    rec: &mut Recorder,
    m: &Mat,
    y: Bind<'_>,
) -> Result<(), VkError> {
    let vk = dev.vk;
    let pipes = dev.pipes;
    match m.kind {
        WKind::Q8_0 => {
            let nb = m.cols / 32;
            if m.rows > 512 {
                d(
                    vk,
                    rec,
                    &pipes.matvec_q8_0_coalesced,
                    &[
                        Bind::all(&m.buf),
                        Bind::all(&scratch.q),
                        Bind::all(&scratch.d),
                        y,
                    ],
                    &pc(&[m.rows as u32, nb as u32]),
                    [(m.rows as u32).div_ceil(8).max(1), 1, 1],
                )
            } else {
                d(
                    vk,
                    rec,
                    &pipes.matvec_q8_0,
                    &[
                        Bind::all(&m.buf),
                        Bind::all(&scratch.q),
                        Bind::all(&scratch.d),
                        y,
                    ],
                    &pc(&[m.rows as u32, nb as u32]),
                    [(m.rows as u32).div_ceil(64).max(1), 1, 1],
                )
            }
        }
        WKind::Quant(kind) => d(
            vk,
            rec,
            &pipes.kquant,
            &[
                Bind::all(&m.buf),
                Bind::all(&scratch.q),
                Bind::all(&scratch.d),
                y,
                Bind::all(&pipes.kvt),
            ],
            &pc(&[m.rows as u32, m.cols as u32, kind, 1]),
            [(m.rows as u32).div_ceil(8).max(1), 1, 1],
        ),
        WKind::F32 => Err(err("F32 matrix has no pre-quantised activation")),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "device, activation scratch, recorder, matrix, input and output are all in scope"
)]
fn matvec(
    dev: &Dev,
    scratch: &ActScratch,
    rec: &mut Recorder,
    m: &Mat,
    x: &Buffer,
    y: &Buffer,
) -> Result<(), VkError> {
    matvec_rows(dev, scratch, rec, m, Bind::all(x), Bind::all(y), 1)
}

impl<'a> Qwen35Layer<'a> {
    /// Loads layer `il` of the file's `qwen35moe` weights into the shared device/pipelines.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported model/layer/type, a missing shader, or an allocation failure.
    pub(crate) fn load(
        vk: &Vulkan,
        set: &'a GgufSet,
        il: usize,
        max_ctx: usize,
    ) -> Result<Self, VkError> {
        let model = Qwen35Moe::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if il >= hp.n_layer {
            return Err(err(format!(
                "layer {il} outside the model's {} layers",
                hp.n_layer
            )));
        }
        if max_ctx == 0 {
            return Err(err("context must be at least one cell"));
        }
        let e = hp.n_embd;
        let t = |s: &str| format!("blk.{il}.{s}");
        let attn = model.is_attention_layer(il);
        let dense = hp.n_expert == 0;
        if !attn && hp.linear.head_dim != 128 {
            return Err(err(format!(
                "the V1 gated delta-net kernel needs ssm.state_size 128, got {}",
                hp.linear.head_dim
            )));
        }
        let max_ff = if dense {
            hp.n_ff
        } else {
            hp.n_ff_exp.max(hp.n_ff_shexp)
        };
        let attn_norm = vec_f32(vk, set, &t("attn_norm.weight"), e)?;
        let post_norm = vec_f32(vk, set, &t("post_attention_norm.weight"), e)?;
        let (n_head, n_head_kv, head_dim, n_rot) = (hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot);
        let mut n_k_heads = 0;
        let mut n_v_heads = 0;
        let mut conv_kernel = 0;
        let mut conv_dim = 0;
        let max_cols;
        let mixer = if attn {
            let qdim = n_head * head_dim;
            let kvdim = n_head_kv * head_dim;
            max_cols = e.max(qdim).max(max_ff);
            let q = load_mat(vk, set, &t("attn_q.weight"), e, 2 * qdim, Q35Role::Matrix)?;
            let k = load_mat(vk, set, &t("attn_k.weight"), e, kvdim, Q35Role::Matrix)?;
            let v = load_mat(vk, set, &t("attn_v.weight"), e, kvdim, Q35Role::Matrix)?;
            let o = load_mat(vk, set, &t("attn_output.weight"), qdim, e, Q35Role::Matrix)?;
            let q_norm = vec_f32(vk, set, &t("attn_q_norm.weight"), head_dim)?;
            let k_norm = vec_f32(vk, set, &t("attn_k_norm.weight"), head_dim)?;
            let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n as u64) };
            Mixer::Attn(
                AttnW {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                },
                AttnScratch {
                    qfull: b(2 * qdim)?,
                    qraw: b(qdim)?,
                    gate: b(qdim)?,
                    kraw: b(kvdim)?,
                    vraw: b(kvdim)?,
                    qn: b(qdim)?,
                    kn: b(kvdim)?,
                    qrot: b(qdim)?,
                    att: b(qdim)?,
                    kc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
                    vc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
                },
            )
        } else {
            let linear = &hp.linear;
            let (cd, vd, nv) = (linear.conv_dim(), linear.value_dim(), linear.n_v_heads);
            max_cols = e.max(vd).max(max_ff);
            n_k_heads = linear.n_k_heads;
            n_v_heads = nv;
            conv_kernel = linear.conv_kernel;
            conv_dim = cd;
            let qkv = load_mat(vk, set, &t("attn_qkv.weight"), e, cd, Q35Role::Matrix)?;
            let gate = load_mat(vk, set, &t("attn_gate.weight"), e, vd, Q35Role::Matrix)?;
            let alpha = load_mat(vk, set, &t("ssm_alpha.weight"), e, nv, Q35Role::Half)?;
            let beta = load_mat(vk, set, &t("ssm_beta.weight"), e, nv, Q35Role::Half)?;
            let out = load_mat(vk, set, &t("ssm_out.weight"), vd, e, Q35Role::Matrix)?;
            let conv_w = vec_f32(vk, set, &t("ssm_conv1d.weight"), linear.conv_kernel * cd)?;
            let dt_bias = vec_f32(vk, set, &t("ssm_dt.bias"), nv)?;
            let a_gain = vec_f32(vk, set, &t("ssm_a"), nv)?;
            let norm = vec_f32(vk, set, &t("ssm_norm.weight"), linear.head_dim)?;
            let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n as u64) };
            Mixer::Delta(
                DeltaW {
                    qkv,
                    gate,
                    alpha,
                    beta,
                    out,
                    conv_w,
                    dt_bias,
                    a_gain,
                    norm,
                },
                DeltaScratch {
                    qkv: b(cd)?,
                    z: b(vd)?,
                    alpha: b(nv)?,
                    beta: b(nv)?,
                    conv_out: b(cd)?,
                    gb: b(2 * nv)?,
                    o: b(vd)?,
                    normed: b(vd)?,
                    hist: zero(vk, 4 * linear.window_len() as u64)?,
                    state: zero(vk, 4 * linear.state_len() as u64)?,
                    snap: zero(vk, 4)?,
                },
            )
        };
        let (n_expert, n_expert_used, n_ff) = (hp.n_expert, hp.n_expert_used, hp.n_ff);
        let sh_ff = if dense { hp.n_ff } else { hp.n_ff_shexp };
        let ffn = if dense {
            Ffn::Dense(DenseW {
                gate: load_mat(vk, set, &t("ffn_gate.weight"), e, hp.n_ff, Q35Role::Matrix)?,
                up: load_mat(vk, set, &t("ffn_up.weight"), e, hp.n_ff, Q35Role::Matrix)?,
                down: load_mat(vk, set, &t("ffn_down.weight"), hp.n_ff, e, Q35Role::Matrix)?,
            })
        } else {
            let ne = hp.n_expert;
            let ff = hp.n_ff_exp;
            let sh = hp.n_ff_shexp;
            let router = load_mat(vk, set, &t("ffn_gate_inp.weight"), e, ne, Q35Role::Router)?;
            let sh_gate = load_mat(vk, set, &t("ffn_gate_shexp.weight"), e, sh, Q35Role::Matrix)?;
            let sh_up = load_mat(vk, set, &t("ffn_up_shexp.weight"), e, sh, Q35Role::Matrix)?;
            let sh_down = load_mat(vk, set, &t("ffn_down_shexp.weight"), sh, e, Q35Role::Matrix)?;
            let sh_gate_inp = Mat {
                buf: vec_f32(vk, set, &t("ffn_gate_inp_shexp.weight"), e)?,
                rows: 1,
                cols: e,
                kind: WKind::F32,
                round: None,
            };
            // the engine's pool holds the experts; their type is checked with the layer's other weights
            for name in EXPERT_TENSORS {
                let name = t(&format!("{name}.weight"));
                let info = set
                    .tensor_info(&name)
                    .ok_or_else(|| err(format!("missing tensor {name}")))?;
                if !Q35Role::Matrix.allowed(info.ty) {
                    return Err(err(format!(
                        "{name}: {:?} is not supported as a {} weight for qwen35moe on Vulkan",
                        info.ty,
                        Q35Role::Matrix.name()
                    )));
                }
            }
            let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
            let k = hp.n_expert_used;
            Ffn::Moe(
                MoeW {
                    router,
                    sh_gate,
                    sh_up,
                    sh_down,
                    sh_gate_inp,
                    ff,
                },
                MoeScratch {
                    lanes: (0..k)
                        .map(|_| {
                            Ok(Lane {
                                g: b(ff)?,
                                u: b(ff)?,
                                act: b(ff)?,
                                scratch: ActScratch::new(vk, ff, 1)?,
                            })
                        })
                        .collect::<Result<_, VkError>>()?,
                    logits: b(ne)?,
                    probs: b(ne)?,
                    ids: b(k)?,
                    wts: b(k)?,
                    sh_out: b(e)?,
                    sg: b(1)?,
                    down_all: b(k * e)?,
                    zero: zero(vk, 4 * e as u64)?,
                    route_host: vk.host_readback_mapped((4 * k).max(4) as u64)?,
                },
            )
        };
        let b = |n: usize| -> Result<Buffer, VkError> {
            let x = vk.buffer(4 * n as u64)?;
            vk.fill_zero(&x)?;
            Ok(x)
        };
        let scratch = ActScratch::new(vk, max_cols, PAD_ROWS)?;
        let (cd, vd, nv) = (
            hp.linear.conv_dim(),
            hp.linear.value_dim(),
            hp.linear.n_v_heads,
        );
        let (qdim, kvdim) = (n_head * head_dim, n_head_kv * head_dim);
        let chunk = ChunkScratch::new(
            vk,
            e,
            cd,
            vd,
            nv,
            qdim,
            kvdim,
            max_ff,
            n_expert,
            n_expert_used,
        )?;
        Ok(Self {
            cur: b(e)?,
            mixed: b(e)?,
            residual: b(e)?,
            cur2: b(e)?,
            g: b(max_ff)?,
            u: b(max_ff)?,
            act: b(max_ff)?,
            ffn_out: b(e)?,
            scratch,
            chunk,
            attn_norm,
            post_norm,
            mixer,
            ffn,
            e,
            n_expert,
            n_expert_used,
            n_ff,
            sh_ff,
            eps: hp.eps,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            n_k_heads,
            n_v_heads,
            conv_kernel,
            conv_dim,
            max_ctx,
            pos: 0,
            _set: PhantomData,
        })
    }

    #[cfg(test)]
    pub(crate) fn positions(&self) -> usize {
        self.pos
    }

    /// Starts a new sequence: clears the delta-net conv/recurrent state or the KV cache and the position.
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub(crate) fn reset(&mut self, dev: &Dev) -> Result<(), VkError> {
        match &self.mixer {
            Mixer::Delta(_, s) => {
                dev.vk.fill_zero(&s.hist)?;
                dev.vk.fill_zero(&s.state)?;
            }
            Mixer::Attn(_, s) => {
                dev.vk.fill_zero(&s.kc)?;
                dev.vk.fill_zero(&s.vc)?;
            }
        }
        self.pos = 0;
        Ok(())
    }

    /// Records `rmsnorm(hidden, attn_norm) -> mixer -> hidden + mixed` into `self.residual`; `hidden` is read only, and
    /// `table` is the RoPE table of the row's position (attention layers).
    fn record_mixer(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        let e = self.e;
        let eps = self.eps;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            hidden,
            &self.attn_norm,
            &self.cur,
            e,
            1,
            eps,
        )?;
        match &self.mixer {
            Mixer::Delta(w, s) => {
                let (nv, nk, ck, cd) = (
                    self.n_v_heads,
                    self.n_k_heads,
                    self.conv_kernel,
                    self.conv_dim,
                );
                matvec(dev, &self.scratch, rec, &w.qkv, &self.cur, &s.qkv)?;
                matvec(dev, &self.scratch, rec, &w.gate, &self.cur, &s.z)?;
                matvec(dev, &self.scratch, rec, &w.alpha, &self.cur, &s.alpha)?;
                matvec(dev, &self.scratch, rec, &w.beta, &self.cur, &s.beta)?;
                let gates = need(&dev.pipes.delta_gates, "delta_gates")?;
                d(
                    dev.vk,
                    rec,
                    gates,
                    &[
                        Bind::all(&s.beta),
                        Bind::all(&s.alpha),
                        Bind::all(&w.dt_bias),
                        Bind::all(&w.a_gain),
                        Bind::all(&s.gb),
                    ],
                    &pc(&[nv as u32, 1]),
                    [(nv as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let conv = need(&dev.pipes.delta_conv, "delta_conv")?;
                d(
                    dev.vk,
                    rec,
                    conv,
                    &[
                        Bind::all(&s.hist),
                        Bind::all(&s.qkv),
                        Bind::all(&w.conv_w),
                        Bind::all(&s.conv_out),
                        Bind::all(&s.snap),
                    ],
                    &pc(&[cd as u32, ck as u32, 1, 0]),
                    [(cd as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let gdn = need(&dev.pipes.gdn_gate, "gdn_gate")?;
                d(
                    dev.vk,
                    rec,
                    gdn,
                    &[
                        Bind::all(&s.state),
                        Bind::all(&s.conv_out),
                        Bind::all(&s.gb),
                        Bind::all(&s.o),
                        Bind::all(&s.snap),
                        Bind::all(&s.z),
                        Bind::all(&w.norm),
                        Bind::all(&s.normed),
                    ],
                    &pc(&[nk as u32, nv as u32, 1, eps.to_bits(), 0]),
                    [nv as u32, 1, 1],
                )?;
                matvec(dev, &self.scratch, rec, &w.out, &s.normed, &self.mixed)?;
            }
            Mixer::Attn(w, s) => {
                let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
                let (qdim, kvdim) = (nh * hd, nkv * hd);
                matvec_rows_shared(
                    dev,
                    &self.scratch,
                    rec,
                    &[(&w.q, &s.qfull), (&w.k, &s.kraw), (&w.v, &s.vraw)],
                    &self.cur,
                    1,
                )?;
                let split = need(&dev.pipes.attn_split, "attn_split")?;
                d(
                    dev.vk,
                    rec,
                    split,
                    &[Bind::all(&s.qfull), Bind::all(&s.qraw), Bind::all(&s.gate)],
                    &pc(&[nh as u32, hd as u32, 1]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &s.qraw,
                    &w.q_norm,
                    &s.qn,
                    hd,
                    nh,
                    eps,
                )?;
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &s.kraw,
                    &w.k_norm,
                    &s.kn,
                    hd,
                    nkv,
                    eps,
                )?;
                let rope = need(&dev.pipes.rope, "rope_neox")?;
                d(
                    dev.vk,
                    rec,
                    rope,
                    &[Bind::all(&s.qn), Bind::all(table), Bind::all(&s.qrot)],
                    &pc(&[nh as u32, hd as u32, self.n_rot as u32, qdim as u32, 0, 1]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                d(
                    dev.vk,
                    rec,
                    rope,
                    &[Bind::all(&s.kn), Bind::all(table), Bind::all(&s.kc)],
                    &pc(&[
                        nkv as u32,
                        hd as u32,
                        self.n_rot as u32,
                        kvdim as u32,
                        self.pos as u32,
                        1,
                    ]),
                    [(kvdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let copy = need(&dev.pipes.copy_rows, "copy_rows")?;
                d(
                    dev.vk,
                    rec,
                    copy,
                    &[Bind::all(&s.vraw), Bind::all(&s.vc)],
                    &pc(&[kvdim as u32, kvdim as u32, self.pos as u32]),
                    [(kvdim as u32).div_ceil(256).max(1), 1, 1],
                )?;
                let attn = need(&dev.pipes.attention, "attention_prompt")?;
                let scale = 1.0f32 / (hd as f32).sqrt();
                d(
                    dev.vk,
                    rec,
                    attn,
                    &[
                        Bind::all(&s.qrot),
                        Bind::all(&s.kc),
                        Bind::all(&s.vc),
                        Bind::all(&s.att),
                    ],
                    &pc(&[
                        nh as u32,
                        nkv as u32,
                        hd as u32,
                        self.pos as u32,
                        scale.to_bits(),
                        1,
                    ]),
                    [nh as u32, 1, 1],
                )?;
                let gate = need(&dev.pipes.sigmoid_gate, "sigmoid_gate")?;
                d(
                    dev.vk,
                    rec,
                    gate,
                    &[Bind::all(&s.att), Bind::all(&s.gate)],
                    &pc(&[qdim as u32]),
                    [(qdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                matvec(dev, &self.scratch, rec, &w.o, &s.att, &self.mixed)?;
            }
        }
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[
                Bind::all(hidden),
                Bind::all(&self.mixed),
                Bind::all(&self.residual),
            ],
            &pc(&[e as u32]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn record_post_norm(&self, dev: &Dev, rec: &mut Recorder) -> Result<(), VkError> {
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &self.residual,
            &self.post_norm,
            &self.cur2,
            self.e,
            1,
            self.eps,
        )
    }

    fn silu_mul(&self, dev: &Dev, rec: &mut Recorder, n: usize) -> Result<(), VkError> {
        silu_mul_flat(dev, rec, &self.g, &self.u, &self.act, n)
    }

    /// The dense SwiGLU FFN of one row; its output (residual + FFN) is written to `hidden`.
    fn record_dense_ffn(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        w: &DenseW,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        matvec_rows_shared(
            dev,
            &self.scratch,
            rec,
            &[(&w.gate, &self.g), (&w.up, &self.u)],
            &self.cur2,
            1,
        )?;
        self.silu_mul(dev, rec, self.n_ff)?;
        matvec(dev, &self.scratch, rec, &w.down, &self.act, &self.ffn_out)?;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[
                Bind::all(&self.residual),
                Bind::all(&self.ffn_out),
                Bind::all(hidden),
            ],
            &pc(&[self.e as u32]),
            [(self.e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    /// One dense layer of a single token over `hidden`: the mixer, the post-norm, then the dense FFN. Records no host
    /// step and leaves `pos` to the caller, which advances it once the whole submission has finished.
    fn record_dense_token(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        let Ffn::Dense(w) = &self.ffn else {
            return Err(err("a routed layer has no dense token path"));
        };
        self.record_mixer(dev, rec, hidden, table)?;
        self.record_post_norm(dev, rec)?;
        self.record_dense_ffn(dev, rec, w, hidden)
    }

    /// The chunk form of [`Self::record_dense_token`] over `t` rows (the prefill kernels).
    fn record_dense_chunk(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        let Ffn::Dense(w) = &self.ffn else {
            return Err(err("a routed layer has no dense chunk path"));
        };
        self.record_mixer_chunk(dev, rec, t, hidden, table)?;
        self.record_post_norm_chunk(dev, rec, t)?;
        self.record_dense_ffn_chunk(dev, rec, w, t, hidden)
    }

    fn record_moe_router(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &MoeW,
        s: &MoeScratch,
    ) -> Result<(), VkError> {
        matvec(dev, &self.scratch, rec, &m.router, &self.cur2, &s.logits)?;
        let route = need(&dev.pipes.route, "route_fast")?;
        d(
            dev.vk,
            rec,
            route,
            &[
                Bind::all(&s.logits),
                Bind::all(&s.probs),
                Bind::all(&s.ids),
                Bind::all(&s.wts),
            ],
            &pc(&[self.n_expert as u32, self.n_expert_used as u32, 1, 0]),
            [1, 1, 1],
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, weights, scratch and the batch are all in scope"
    )]
    fn record_moe_experts(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &MoeW,
        s: &MoeScratch,
        ids: &[usize],
        held: &[(usize, &ExpertW)],
        (first, last): (bool, bool),
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let e = self.e;
        let sh = self.sh_ff;
        let ff = m.ff;
        if first {
            // shared expert: gate/up -> SwiGLU -> down; its scalar gate rides in `s.sg`.
            matvec_rows_shared(
                dev,
                &self.scratch,
                rec,
                &[(&m.sh_gate, &self.g), (&m.sh_up, &self.u)],
                &self.cur2,
                1,
            )?;
            self.silu_mul(dev, rec, sh)?;
            matvec(dev, &self.scratch, rec, &m.sh_down, &self.act, &s.sh_out)?;
            matvec(dev, &self.scratch, rec, &m.sh_gate_inp, &self.cur2, &s.sg)?;
        }
        let mut routed = Vec::with_capacity(held.len());
        for &(id, ex) in held {
            let slot = ids
                .iter()
                .position(|&i| i == id)
                .ok_or_else(|| err(format!("expert {id} was not routed to")))?;
            let lane = s
                .lanes
                .get(slot)
                .ok_or_else(|| err("more routed experts than slots"))?;
            routed.push((slot, ex, lane));
        }
        // gate and up of every expert read one input, quantised once
        let gate_up: Vec<(&Mat, &Buffer)> = routed
            .iter()
            .flat_map(|&(_, ex, lane)| [(&ex.mats[0], &lane.g), (&ex.mats[1], &lane.u)])
            .collect();
        matvec_rows_shared(dev, &self.scratch, rec, &gate_up, &self.cur2, 1)?;
        for &(_, _, lane) in &routed {
            dev.vk.dispatch(
                rec,
                &dev.pipes.silu_mul,
                &[Bind::all(&lane.g), Bind::all(&lane.u), Bind::all(&lane.act)],
                &pc(&[ff as u32]),
                [(ff as u32).div_ceil(64).max(1), 1, 1],
            )?;
        }
        dev.vk.barrier(rec);
        // down of each, straight into its slot of the combine's input
        let slot_bytes = (e * 4) as u64;
        let downs: Vec<(&ActScratch, &Mat, &Buffer, Bind<'_>)> = routed
            .iter()
            .map(|&(slot, ex, lane)| {
                let out = Bind::range(&s.down_all, slot as u64 * slot_bytes, slot_bytes);
                (&lane.scratch, &ex.mats[2], &lane.act, out)
            })
            .collect();
        matvec_joined(dev, rec, &downs)?;
        if !last {
            return Ok(());
        }
        let combine = need(&dev.pipes.moe_combine, "moe_combine")?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&s.zero),
                Bind::all(&s.down_all),
                Bind::all(&s.wts),
                Bind::all(&s.sh_out),
                Bind::all(&s.sg),
                Bind::all(&self.ffn_out),
            ],
            &pc(&[e as u32, ids.len() as u32, 1, 0]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )?;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[
                Bind::all(&self.residual),
                Bind::all(&self.ffn_out),
                Bind::all(hidden),
            ],
            &pc(&[e as u32]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    /// The mixer of `t` rows of `hidden` (read only), residual into `cs.residual`; `table` is the RoPE table of the rows.
    fn record_mixer_chunk(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        let cs = &self.chunk;
        let e = self.e;
        let eps = self.eps;
        let tu = t as u32;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            hidden,
            &self.attn_norm,
            &cs.norm,
            e,
            t,
            eps,
        )?;
        match &self.mixer {
            Mixer::Delta(w, s) => {
                let (nv, nk, ck, cd) = (
                    self.n_v_heads,
                    self.n_k_heads,
                    self.conv_kernel,
                    self.conv_dim,
                );
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &w.qkv,
                    Bind::all(&cs.norm),
                    Bind::all(&cs.qkv),
                    t,
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &w.gate,
                    Bind::all(&cs.norm),
                    Bind::all(&cs.z),
                    t,
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &w.alpha,
                    Bind::all(&cs.norm),
                    Bind::all(&cs.alpha),
                    t,
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &w.beta,
                    Bind::all(&cs.norm),
                    Bind::all(&cs.beta),
                    t,
                )?;
                let gates = need(&dev.pipes.delta_gates, "delta_gates")?;
                d(
                    dev.vk,
                    rec,
                    gates,
                    &[
                        Bind::all(&cs.beta),
                        Bind::all(&cs.alpha),
                        Bind::all(&w.dt_bias),
                        Bind::all(&w.a_gain),
                        Bind::all(&cs.gb),
                    ],
                    &pc(&[nv as u32, tu]),
                    [(nv * t).div_ceil(64).max(1) as u32, 1, 1],
                )?;
                let conv = need(&dev.pipes.delta_conv, "delta_conv")?;
                d(
                    dev.vk,
                    rec,
                    conv,
                    &[
                        Bind::all(&s.hist),
                        Bind::all(&cs.qkv),
                        Bind::all(&w.conv_w),
                        Bind::all(&cs.conv_out),
                        Bind::all(&s.snap),
                    ],
                    &pc(&[cd as u32, ck as u32, tu, 0]),
                    [(cd as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let gdn = need(&dev.pipes.gdn_gate, "gdn_gate")?;
                d(
                    dev.vk,
                    rec,
                    gdn,
                    &[
                        Bind::all(&s.state),
                        Bind::all(&cs.conv_out),
                        Bind::all(&cs.gb),
                        Bind::all(&cs.o_d),
                        Bind::all(&s.snap),
                        Bind::all(&cs.z),
                        Bind::all(&w.norm),
                        Bind::all(&cs.normed_d),
                    ],
                    &pc(&[nk as u32, nv as u32, tu, eps.to_bits(), 0]),
                    [nv as u32, 1, 1],
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &w.out,
                    Bind::all(&cs.normed_d),
                    Bind::all(&cs.mixed),
                    t,
                )?;
            }
            Mixer::Attn(w, s) => {
                let (nh, nkv, hd) = (self.n_head, self.n_head_kv, self.head_dim);
                let (qdim, kvdim) = (nh * hd, nkv * hd);
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &w.q,
                    Bind::all(&cs.norm),
                    Bind::all(&cs.qfull),
                    t,
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &w.k,
                    Bind::all(&cs.norm),
                    Bind::all(&cs.kraw),
                    t,
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &w.v,
                    Bind::all(&cs.norm),
                    Bind::all(&cs.vraw),
                    t,
                )?;
                let split = need(&dev.pipes.attn_split, "attn_split")?;
                d(
                    dev.vk,
                    rec,
                    split,
                    &[
                        Bind::all(&cs.qfull),
                        Bind::all(&cs.qraw),
                        Bind::all(&cs.gate),
                    ],
                    &pc(&[nh as u32, hd as u32, tu]),
                    [(t * qdim).div_ceil(64).max(1) as u32, 1, 1],
                )?;
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &cs.qraw,
                    &w.q_norm,
                    &cs.qn,
                    hd,
                    t * nh,
                    eps,
                )?;
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &cs.kraw,
                    &w.k_norm,
                    &cs.kn,
                    hd,
                    t * nkv,
                    eps,
                )?;
                let (kc, vc, cs_table) = (&s.kc, &s.vc, table);
                let rope = need(&dev.pipes.rope, "rope_neox")?;
                d(
                    dev.vk,
                    rec,
                    rope,
                    &[Bind::all(&cs.qn), Bind::all(cs_table), Bind::all(&cs.qrot)],
                    &pc(&[nh as u32, hd as u32, self.n_rot as u32, qdim as u32, 0, tu]),
                    [(t * qdim).div_ceil(64).max(1) as u32, 1, 1],
                )?;
                d(
                    dev.vk,
                    rec,
                    rope,
                    &[Bind::all(&cs.kn), Bind::all(cs_table), Bind::all(kc)],
                    &pc(&[
                        nkv as u32,
                        hd as u32,
                        self.n_rot as u32,
                        kvdim as u32,
                        self.pos as u32,
                        tu,
                    ]),
                    [(t * kvdim).div_ceil(64).max(1) as u32, 1, 1],
                )?;
                let copy = need(&dev.pipes.copy_rows, "copy_rows")?;
                d(
                    dev.vk,
                    rec,
                    copy,
                    &[Bind::all(&cs.vraw), Bind::all(vc)],
                    &pc(&[(t * kvdim) as u32, kvdim as u32, self.pos as u32]),
                    [((t * kvdim) as u32).div_ceil(256).max(1), 1, 1],
                )?;
                let attn = need(&dev.pipes.attention, "attention_prompt")?;
                let scale = 1.0f32 / (hd as f32).sqrt();
                d(
                    dev.vk,
                    rec,
                    attn,
                    &[
                        Bind::all(&cs.qrot),
                        Bind::all(kc),
                        Bind::all(vc),
                        Bind::all(&cs.att),
                    ],
                    &pc(&[
                        nh as u32,
                        nkv as u32,
                        hd as u32,
                        self.pos as u32,
                        scale.to_bits(),
                        tu,
                    ]),
                    [nh as u32, tu, 1],
                )?;
                let gate = need(&dev.pipes.sigmoid_gate, "sigmoid_gate")?;
                let n = t * qdim;
                d(
                    dev.vk,
                    rec,
                    gate,
                    &[Bind::all(&cs.att), Bind::all(&cs.gate)],
                    &pc(&[n as u32]),
                    [(n as u32).div_ceil(64).max(1), 1, 1],
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &w.o,
                    Bind::all(&cs.att),
                    Bind::all(&cs.mixed),
                    t,
                )?;
            }
        }
        let n = t * e;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[
                Bind::all(hidden),
                Bind::all(&cs.mixed),
                Bind::all(&cs.residual),
            ],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn record_post_norm_chunk(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
    ) -> Result<(), VkError> {
        let cs = &self.chunk;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &cs.residual,
            &self.post_norm,
            &cs.norm2,
            self.e,
            t,
            self.eps,
        )
    }

    fn record_dense_ffn_chunk(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        w: &DenseW,
        t: usize,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let cs = &self.chunk;
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &w.gate,
            Bind::all(&cs.norm2),
            Bind::all(&cs.g),
            t,
        )?;
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &w.up,
            Bind::all(&cs.norm2),
            Bind::all(&cs.u),
            t,
        )?;
        silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, t * self.n_ff)?;
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &w.down,
            Bind::all(&cs.act),
            Bind::all(&cs.ffn_out),
            t,
        )?;
        let n = t * self.e;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[
                Bind::all(&cs.residual),
                Bind::all(&cs.ffn_out),
                Bind::all(hidden),
            ],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn record_moe_prep_chunk(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &MoeW,
        t: usize,
    ) -> Result<(), VkError> {
        let cs = &self.chunk;
        let tu = t as u32;
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &m.router,
            Bind::all(&cs.norm2),
            Bind::all(&cs.router_logits),
            t,
        )?;
        let route = need(&dev.pipes.route_t, "route_t")?;
        d(
            dev.vk,
            rec,
            route,
            &[
                Bind::all(&cs.router_logits),
                Bind::all(&cs.route_probs),
                Bind::all(&cs.route_ids),
                Bind::all(&cs.wts),
            ],
            &pc(&[self.n_expert as u32, self.n_expert_used as u32, 1, tu]),
            [tu, 1, 1],
        )?;
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &m.sh_gate,
            Bind::all(&cs.norm2),
            Bind::all(&cs.g),
            t,
        )?;
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &m.sh_up,
            Bind::all(&cs.norm2),
            Bind::all(&cs.u),
            t,
        )?;
        silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, t * self.sh_ff)?;
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &m.sh_down,
            Bind::all(&cs.act),
            Bind::all(&cs.sh_out),
            t,
        )?;
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &m.sh_gate_inp,
            Bind::all(&cs.norm2),
            Bind::all(&cs.sg),
            t,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, weights, scratch and the batch are all in scope"
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, weights, routes, batch, row count, last flag and the hidden buffer are all in scope"
    )]
    fn record_moe_routed_chunk(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &MoeW,
        routed: &Routed,
        held: &[(usize, &ExpertW)],
        t: usize,
        last: bool,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let cs = &self.chunk;
        let e = self.e;
        let k = self.n_expert_used;
        let ff = m.ff;
        let total_uses = routed.uses();
        let idx = cs.expert_idx.borrow();
        let rows_pipe = need(&dev.pipes.rows, "rows gather_scatter")?;
        for &(id, ex) in held {
            let (cursor, n_rows) = routed.span(id);
            let n_vals = n_rows * e;
            d(
                dev.vk,
                rec,
                rows_pipe,
                &[
                    Bind::all(&cs.norm2),
                    Bind::range(idx.buffer(), (cursor * 4) as u64, (n_rows * 4) as u64),
                    Bind::all(&cs.expert_x),
                ],
                &pc(&[e as u32, n_rows as u32, 0, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
            matvec_rows(
                dev,
                &self.scratch,
                rec,
                &ex.mats[0],
                Bind::all(&cs.expert_x),
                Bind::all(&cs.g),
                n_rows,
            )?;
            matvec_rows(
                dev,
                &self.scratch,
                rec,
                &ex.mats[1],
                Bind::all(&cs.expert_x),
                Bind::all(&cs.u),
                n_rows,
            )?;
            silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, n_rows * ff)?;
            matvec_rows(
                dev,
                &self.scratch,
                rec,
                &ex.mats[2],
                Bind::all(&cs.act),
                Bind::all(&cs.expert_out),
                n_rows,
            )?;
            d(
                dev.vk,
                rec,
                rows_pipe,
                &[
                    Bind::all(&cs.expert_out),
                    Bind::range(
                        idx.buffer(),
                        ((total_uses + cursor) * 4) as u64,
                        (n_rows * 4) as u64,
                    ),
                    Bind::all(&cs.down_all),
                ],
                &pc(&[e as u32, n_rows as u32, 1, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
        }
        if !last {
            return Ok(());
        }
        let combine = need(&dev.pipes.moe_combine_t, "moe_combine_t")?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&cs.zero),
                Bind::all(&cs.down_all),
                Bind::all(&cs.wts),
                Bind::all(&cs.sh_out),
                Bind::all(&cs.sg),
                Bind::all(&cs.ffn_out),
            ],
            &pc(&[e as u32, k as u32, 1, 0, t as u32, 0, 0, 0]),
            [(e as u32).div_ceil(64).max(1), t as u32, 1],
        )?;
        let n = t * e;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[
                Bind::all(&cs.residual),
                Bind::all(&cs.ffn_out),
                Bind::all(hidden),
            ],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn moe_parts(&self) -> Result<(&MoeW, &MoeScratch), VkError> {
        match &self.ffn {
            Ffn::Moe(m, s) => Ok((m, s)),
            Ffn::Dense(_) => Err(err("a dense layer has no routed path")),
        }
    }

    /// The prefix of a routed layer over `t` rows (ADR 0064, step A): the mixer, post-norm, router and shared expert,
    /// then the route ids copied to the host-read buffer. `batched` selects the chunk kernels (prefill); otherwise the
    /// single-token kernels (decode). Nothing is submitted here; the caller ends and submits the recording.
    fn record_routed_prefix(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        batched: bool,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        let (m, s) = self.moe_parts()?;
        if self.pos + t > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {}",
                self.pos, t, self.max_ctx
            )));
        }
        if batched {
            self.record_mixer_chunk(dev, rec, t, hidden, table)?;
            self.record_post_norm_chunk(dev, rec, t)?;
            self.record_moe_prep_chunk(dev, rec, m, t)?;
            let bytes = (4 * t * self.n_expert_used) as u64;
            dev.vk.copy_range(
                rec,
                Bind::range(&self.chunk.route_ids, 0, bytes),
                Bind::range(self.chunk.route_host.buffer(), 0, bytes),
                bytes,
            );
        } else {
            self.record_mixer(dev, rec, hidden, table)?;
            self.record_post_norm(dev, rec)?;
            self.record_moe_router(dev, rec, m, s)?;
            let bytes = (4 * self.n_expert_used) as u64;
            dev.vk.copy_range(
                rec,
                Bind::range(&s.ids, 0, bytes),
                Bind::range(s.route_host.buffer(), 0, bytes),
                bytes,
            );
        }
        dev.vk.barrier(rec);
        Ok(())
    }

    /// The route ids of the last prefix, one row per token (one row for decode), from the host-read buffer: valid once
    /// that submission has finished.
    fn read_routes(&self, batched: bool, t: usize) -> Result<Vec<Vec<usize>>, VkError> {
        let k = self.n_expert_used;
        let (_, s) = self.moe_parts()?;
        let raw = if batched {
            self.chunk.route_host.read(0, 4 * t * k)?
        } else {
            s.route_host.read(0, 4 * k)?
        };
        let vals: Vec<usize> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c) as usize)
            .collect();
        let rows: Vec<Vec<usize>> = vals.chunks(k).map(<[usize]>::to_vec).collect();
        if rows.iter().any(|row| row.len() != k) {
            return Err(err("route returned a short row"));
        }
        Ok(rows)
    }

    /// One batched prefill chunk of `t` rows through this layer on its own (the test oracle of the layer): the rows are
    /// `hidden` and `table` holds their RoPE table, both already on the device; the output replaces
    /// `hidden` in place. Runs through [`run_routed_layers`] with no next layer or head, so it waits once per batch.
    ///
    /// # Errors
    /// [`VkError`] for an empty/oversized chunk, a context overflow, a bad route, or a device failure.
    #[cfg(test)]
    pub(crate) fn forward_chunk(
        &mut self,
        dev: &Dev,
        hidden: &Buffer,
        table: &Buffer,
        t: usize,
        experts: Option<(&Experts, &GgufSet, usize)>,
    ) -> Result<(), VkError> {
        if t == 0 || t > CHUNK35 {
            return Err(err(format!("a chunk holds 1..={CHUNK35} tokens, not {t}")));
        }
        if self.pos + t > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {}",
                self.pos, t, self.max_ctx
            )));
        }
        match &self.ffn {
            Ffn::Dense(_) => {
                let mut rec = dev.vk.record()?;
                let res = self
                    .record_dense_chunk(dev, &mut rec, t, hidden, table)
                    .and_then(|()| dev.vk.finish(&rec))
                    .and_then(|()| dev.vk.submit(&rec));
                dev.vk.free_recorder(rec);
                res?;
            }
            Ffn::Moe(..) => {
                let (experts, set, il) =
                    experts.ok_or_else(|| err("routed qwen35 layer has no experts"))?;
                run_routed_layers(
                    dev,
                    std::slice::from_ref(&*self),
                    il,
                    experts,
                    set,
                    hidden,
                    table,
                    t,
                    true,
                    None,
                    &[],
                )?;
            }
        }
        self.pos += t;
        Ok(())
    }

    /// One token's mixer part: `rmsnorm(x, attn_norm) -> mixer -> x + mixed` (the CPU `attn_residual-{il}` trace).
    ///
    /// # Errors
    /// [`VkError`] for a wrong input length, a full context, or a device failure.
    #[cfg(test)]
    pub(crate) fn forward_mixer(
        &mut self,
        dev: &Dev,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<Vec<f32>, VkError> {
        if self.pos >= self.max_ctx {
            return Err(err(format!("context {} exceeded", self.max_ctx)));
        }
        let mut rec = dev.vk.record()?;
        let res = self.record_mixer(dev, &mut rec, hidden, table);
        let done = res
            .and_then(|()| dev.vk.finish(&rec))
            .and_then(|()| dev.vk.submit(&rec));
        dev.vk.free_recorder(rec);
        done?;
        let raw = dev.vk.download(&self.residual, 4 * self.e as u64)?;
        let out: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        self.pos += 1;
        Ok(out)
    }

    /// One token through the full layer (mixer + MoE or dense FFN), returning the CPU `l_out-{il}` value. The test
    /// oracle of the layer: the model runs its routed layers through [`Qwen35Vk::run_routed`].
    ///
    /// # Errors
    /// [`VkError`] for a wrong input length, a full context, a bad route, or a device failure.
    #[cfg(test)]
    pub(crate) fn forward(
        &mut self,
        dev: &Dev,
        hidden: &Buffer,
        table: &Buffer,
        experts: Option<(&Experts, &GgufSet, usize)>,
    ) -> Result<(), VkError> {
        if self.pos >= self.max_ctx {
            return Err(err(format!("context {} exceeded", self.max_ctx)));
        }
        match &self.ffn {
            Ffn::Dense(_) => {
                let mut rec = dev.vk.record()?;
                let res = self
                    .record_dense_token(dev, &mut rec, hidden, table)
                    .and_then(|()| dev.vk.finish(&rec))
                    .and_then(|()| dev.vk.submit(&rec));
                dev.vk.free_recorder(rec);
                res?;
            }
            Ffn::Moe(..) => {
                let (experts, set, il) =
                    experts.ok_or_else(|| err("routed qwen35 layer has no experts"))?;
                run_routed_layers(
                    dev,
                    std::slice::from_ref(&*self),
                    il,
                    experts,
                    set,
                    hidden,
                    table,
                    1,
                    false,
                    None,
                    &[],
                )?;
            }
        }
        self.pos += 1;
        Ok(())
    }
}

/// What the last submission of a routed run records after the last layer (the head), as a closure over the device.
type RecordTail<'a> = dyn Fn(&Dev, &mut Recorder) -> Result<(), VkError> + 'a;

/// Runs the routed layers `layers` over the `t` rows of `hidden` (ADR 0064, step A), the first being pool layer `il0`,
/// with one host wait per layer. The prefix of the first layer is submitted; then each layer's expert batches run on
/// the route ids that its prefix copied to the host. The last batch of a layer is recorded with the prefix of the next
/// layer, and the last layer's with `tail` (the head). Earlier batches are submitted on their own before the pool loads
/// the next one. `batched` selects the chunk kernels. Positions are not touched: the caller advances them once this
/// returns, so the recorders of a layer still see the position the rows were run at.
#[allow(
    clippy::too_many_arguments,
    reason = "the device, the layers, the pool, the rows and the tail are all in scope"
)]
fn run_routed_layers(
    dev: &Dev,
    layers: &[Qwen35Layer<'_>],
    il0: usize,
    experts: &Experts,
    set: &GgufSet,
    hidden: &Buffer,
    table: &Buffer,
    t: usize,
    batched: bool,
    tail: Option<&RecordTail<'_>>,
    upload: &[(&Buffer, u64, &[u8])],
) -> Result<(), VkError> {
    let Some(head_layer) = layers.first() else {
        return Err(err("the model has no layers"));
    };
    let k = head_layer.n_expert_used;
    if k == 0 {
        return Err(err("a routed layer needs at least one expert used"));
    }
    let n_expert = experts.pool().n_expert();
    submit_with(dev.vk, |rec| {
        dev.vk.record_upload(rec, upload)?;
        head_layer.record_routed_prefix(dev, rec, batched, t, hidden, table)
    })?;
    for (i, layer) in layers.iter().enumerate() {
        let rows = layer.read_routes(batched, t)?;
        let routed = Routed::new(&rows, k, n_expert)?;
        if batched {
            layer
                .chunk
                .expert_idx
                .borrow_mut()
                .write(0, &routed.index_bytes(k))?;
        }
        let ids = rows
            .first()
            .ok_or_else(|| err("the prefix returned no route row"))?;
        let (m, s) = layer.moe_parts()?;
        let next = layers.get(i + 1);
        let mut first_batch = true;
        let mut chained = false;
        experts.run_batches(dev.vk, set, il0 + i, &routed, |held, last| {
            chained |= last;
            submit_with(dev.vk, |rec| {
                if batched {
                    layer.record_moe_routed_chunk(dev, rec, m, &routed, held, t, last, hidden)?;
                } else {
                    layer.record_moe_experts(
                        dev,
                        rec,
                        m,
                        s,
                        ids,
                        held,
                        (first_batch, last),
                        hidden,
                    )?;
                    first_batch = false;
                }
                if !last {
                    Ok(())
                } else if let Some(next) = next {
                    next.record_routed_prefix(dev, rec, batched, t, hidden, table)
                } else if let Some(tail) = tail {
                    tail(dev, rec)
                } else {
                    Ok(())
                }
            })
        })?;
        if !chained {
            return Err(err("no expert batch ran for a layer"));
        }
    }
    Ok(())
}

/// A whole `qwen35moe` (or dense `qwen35`) model on one native Vulkan device (queue item 3, V3a).
///
/// Matrices are F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL; the router is F32, `ssm_alpha`/`ssm_beta` are
/// 16-bit, and the routed experts sit in a resizable pool (ADR 0063). The token embedding is
/// dequantised a row at a time on the host as in `Qwen4Vk`. The engine lets the buffers/pipelines drop before the device (declared last).
pub struct Qwen35Vk<'a> {
    model: Qwen35Moe<'a>,
    id: String,
    layers: Vec<Qwen35Layer<'a>>,
    /// `None` for dense `qwen35`.
    experts: Option<Experts>,
    set: &'a GgufSet,
    pipes: Pipes,
    output_norm: Buffer,
    output: Mat,
    head_x: Buffer,
    head_normed: Buffer,
    head_scratch: ActScratch,
    pub(crate) logits: Buffer,
    /// `logits` as the host reads them, copied by the head's own recording.
    logits_host: HostBuffer,
    pub(crate) top: TopOut,
    /// The hidden rows of the step or chunk in flight: uploaded once per call, updated in place by every layer and read
    /// by the head.
    hidden: Buffer,
    /// The RoPE table of those rows (`n_rot` values per row), the same for every layer.
    rope: Buffer,
    max_ctx: usize,
    pos: usize,
    /// Declared last: every buffer and pipeline above frees itself on drop and needs the device alive.
    pub(crate) vk: Vulkan,
}

impl<'a> Qwen35Vk<'a> {
    /// Loads the file's model for at most `max_ctx` tokens on the Vulkan device.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported model, kind, router size, shader or device allocation.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        Self::open_pooled(set, max_ctx, u64::MAX)
    }

    /// As [`Self::open`], with at most `expert_budget` bytes of routed experts on the device (ADR 0063): the experts
    /// that fit are loaded now, the others when a token is routed to them.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_pooled(
        set: &'a GgufSet,
        max_ctx: usize,
        expert_budget: u64,
    ) -> Result<Self, VkError> {
        if max_ctx == 0 {
            return Err(err("context must be at least one cell"));
        }
        let model = Qwen35Moe::load(set).map_err(|e| err(format!("model: {e}")))?;
        if model.rope_scaling().kind != RopeScalingType::None {
            return Err(err(
                "rope scaling is not implemented for qwen35/qwen35moe on Vulkan",
            ));
        }
        let hp = model.hp.clone();
        if hp.n_expert > 0 && (hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8) {
            return Err(err(format!(
                "the route_fast kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        let vk = Vulkan::new()?;
        let need_delta = (0..hp.n_layer).any(|il| !model.is_attention_layer(il));
        let need_attn = (0..hp.n_layer).any(|il| model.is_attention_layer(il));
        let moe = hp.n_expert != 0;
        let e = hp.n_embd;
        let pipes = Pipes::load(&vk, need_delta, need_attn, moe, e)?;
        let output_norm = vec_f32(&vk, set, "output_norm.weight", e)?;
        let output = load_mat(&vk, set, "output.weight", e, hp.n_vocab, Q35Role::Matrix)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(Qwen35Layer::load(&vk, set, il, max_ctx)?);
        }
        let head_x = zero(&vk, 4 * e as u64)?;
        let head_normed = zero(&vk, 4 * e as u64)?;
        let head_scratch = ActScratch::new(&vk, e, 1)?;
        let logits = zero(&vk, 4 * hp.n_vocab as u64)?;
        let logits_host = vk.host_readback_mapped(4 * hp.n_vocab as u64)?;
        let top = TopOut::new(&vk, hp.n_vocab)?;
        let rows = CHUNK35.max(PAD_ROWS);
        let hidden = vk.buffer(4 * (rows * e) as u64)?;
        let rope = vk.buffer(4 * (rows * hp.n_rot).max(1) as u64)?;
        // the experts last: what they may take is what the rest has left
        let experts = if hp.n_expert > 0 {
            let experts = moe_experts(set, &hp, expert_budget)?;
            experts.fill_all(&vk, set)?;
            Some(experts)
        } else {
            None
        };
        let id = set.model_id().to_string();
        Ok(Self {
            model,
            id,
            layers,
            experts,
            set,
            pipes,
            output_norm,
            output,
            head_x,
            head_normed,
            head_scratch,
            logits,
            logits_host,
            top,
            hidden,
            rope,
            max_ctx,
            pos: 0,
            vk,
        })
    }

    /// Tokens already run in the current sequence.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.pos
    }

    #[cfg(test)]
    fn set_coop(&mut self, on: bool) {
        self.pipes.coop = on;
    }

    /// The model fingerprint stored in slot files.
    #[must_use]
    pub fn model_id(&self) -> String {
        self.id.clone()
    }

    /// Vocabulary rows of the model head.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.model.hp.n_vocab
    }

    /// Number of trunk layers.
    #[must_use]
    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// What [`crate::ExpertTier`] works on.
    pub(crate) fn pooled_parts(&self) -> Option<(&Vulkan, &GgufSet, &Experts)> {
        self.experts.as_ref().map(|x| (&self.vk, self.set, x))
    }

    /// Routed experts per layer (0 for the dense sibling).
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Tokens one batched prefill piece takes.
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        CHUNK35
    }

    /// KV bytes the sequence holds at its current position (f32 attention cells).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let hp = &self.model.hp;
        let cells = self.pos * hp.n_head_kv * hp.head_dim;
        self.layers
            .iter()
            .filter(|l| matches!(&l.mixer, Mixer::Attn(..)))
            .map(|_| 2 * cells * 4)
            .sum()
    }

    /// Bytes of the delta-net windows and states.
    #[must_use]
    pub fn recurrent_bytes(&self) -> usize {
        let hp = &self.model.hp;
        let layers = self
            .layers
            .iter()
            .filter(|l| matches!(&l.mixer, Mixer::Delta(..)))
            .count();
        layers * (hp.linear.window_len() + hp.linear.state_len()) * 4
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let hp = &self.model.hp;
        let pos = self.pos;
        let cells = pos * hp.n_head_kv * hp.head_dim;
        let mut n = 1024 + pos * 4;
        for l in &self.layers {
            match l.mixer {
                Mixer::Delta(..) => {
                    n += 4 * (hp.linear.window_len() + hp.linear.state_len());
                }
                Mixer::Attn(..) => {
                    n += 8 * cells;
                }
            }
        }
        n
    }

    /// The sequence as the CPU engine's state: conv histories and recurrent states of the delta layers and the first
    /// `pos` cells of every f32 attention KV cache.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let cells = self.pos * width;
        let win = hp.linear.window_len();
        let state_len = hp.linear.state_len();
        let mut parts: Vec<(&Buffer, u64)> = Vec::new();
        for layer in &self.layers {
            match &layer.mixer {
                Mixer::Delta(_, s) => {
                    parts.push((&s.hist, (4 * win) as u64));
                    parts.push((&s.state, (4 * state_len) as u64));
                }
                Mixer::Attn(_, s) => {
                    if cells > 0 {
                        parts.push((&s.kc, (4 * cells) as u64));
                        parts.push((&s.vc, (4 * cells) as u64));
                    }
                }
            }
        }
        let mut got = self.vk.download_many(&parts)?.into_iter();
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match &layer.mixer {
                Mixer::Delta(..) => {
                    let conv = bytes_f32(&got.next().unwrap_or_default());
                    let s = bytes_f32(&got.next().unwrap_or_default());
                    layers.push(LayerState::Linear(LinearState { conv, s }));
                }
                Mixer::Attn(..) => {
                    let (k, v) = if cells > 0 {
                        (
                            bytes_f32(&got.next().unwrap_or_default()),
                            bytes_f32(&got.next().unwrap_or_default()),
                        )
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    layers.push(LayerState::Attn(KvCache {
                        format: KvFormat::F32,
                        k: KvStore::F32(k),
                        v: KvStore::F32(v),
                        index: Default::default(),
                    }));
                }
            }
        }
        Ok(SeqState {
            pos: self.pos as u32,
            layers,
        })
    }

    /// Replaces the sequence with `st`: uploads delta conv/recurrent states and the first `pos` f32 KV cells and sets
    /// the position. A CPU slot in another KV format is decoded to f32 here.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model (layer kinds or sizes, a position past the cache) or an
    /// upload failure.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let pos = st.pos as usize;
        if pos > self.max_ctx {
            return Err(err(format!(
                "the state holds {pos} positions, the cache {}",
                self.max_ctx
            )));
        }
        if st.layers.len() != self.layers.len() {
            return Err(err(format!(
                "the state has {} layers, the model {}",
                st.layers.len(),
                self.layers.len()
            )));
        }
        for (il, (layer, ls)) in self.layers.iter().zip(&st.layers).enumerate() {
            match (&layer.mixer, ls) {
                (Mixer::Delta(..), LayerState::Linear(s)) => {
                    if s.conv.len() != hp.linear.window_len() || s.s.len() != hp.linear.state_len()
                    {
                        return Err(err(format!(
                            "the state of delta layer {il} has the wrong size"
                        )));
                    }
                }
                (Mixer::Attn(..), LayerState::Attn(c)) => {
                    if c.index.dim != 0 || !c.index.raw.is_empty() || !c.index.pooled.is_empty() {
                        return Err(err(format!(
                            "attention layer {il} carries indexer keys this model has no use for"
                        )));
                    }
                    let n = pos * width;
                    if c.k.as_f32().len() != n || c.v.as_f32().len() != n {
                        return Err(err(format!(
                            "the KV of attention layer {il} does not hold {pos} cells of {width}"
                        )));
                    }
                }
                _ => {
                    return Err(err(format!("layer {il} has the wrong kind for this model")));
                }
            }
        }
        let vk = &self.vk;
        for (il, (layer, ls)) in self.layers.iter_mut().zip(&st.layers).enumerate() {
            match (&mut layer.mixer, ls) {
                (Mixer::Delta(_, s), LayerState::Linear(lin)) => {
                    vk.upload(&s.hist, &f32s(&lin.conv))?;
                    vk.upload(&s.state, &f32s(&lin.s))?;
                }
                (Mixer::Attn(_, s), LayerState::Attn(c)) => {
                    if pos == 0 {
                        vk.fill_zero(&s.kc)?;
                        vk.fill_zero(&s.vc)?;
                    } else {
                        let k = c.k.as_f32();
                        let v = c.v.as_f32();
                        vk.upload(&s.kc, &f32s(&k))?;
                        vk.upload(&s.vc, &f32s(&v))?;
                    }
                }
                _ => {
                    return Err(err(format!("layer {il} has the wrong kind for this model")));
                }
            }
            layer.pos = pos;
        }
        self.pos = pos;
        Ok(())
    }

    /// The session as a `qwen35moe` slot file (the CPU engine's own kind, so any engine restores it).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_qwen35(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit
    /// the model's layer kinds and shapes.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_qwen35(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }

    /// Starts a new sequence: clears every layer's recurrent/KV state and the position.
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub fn reset(&mut self) -> Result<(), VkError> {
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        for layer in &mut self.layers {
            layer.reset(&dev)?;
        }
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        validate_tokens(tokens, self.model.hp.n_vocab, self.pos, self.max_ctx)
    }

    /// Checks `t` rows of embeddings `x` against the position and returns their bytes and RoPE table
    /// (see [`hidden_row_bytes`]). Nothing is uploaded: the runners record the copy in their first submission.
    fn row_bytes(&self, x: &[f32], t: usize) -> Result<(Vec<u8>, Vec<u8>), VkError> {
        if t == 0 || t > CHUNK35 {
            return Err(err(format!("a chunk holds 1..={CHUNK35} tokens, not {t}")));
        }
        if self.pos + t > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {}",
                self.pos, t, self.max_ctx
            )));
        }
        hidden_row_bytes(&self.model, x, t, self.pos)
    }

    /// [`Self::row_bytes`] uploaded now, in its own submission (see [`upload_hidden_rows`]). Only the test oracles use
    /// it: they run each layer on its own submission and need the rows already on the device.
    #[cfg(test)]
    fn upload_rows(&self, x: &[f32], t: usize) -> Result<(), VkError> {
        let (x_bytes, rope_bytes) = self.row_bytes(x, t)?;
        self.vk.upload_many_separate(&[
            (&self.hidden, 0, x_bytes.as_slice()),
            (&self.rope, 0, rope_bytes.as_slice()),
        ])
    }

    /// Embeds `token`, uploads it, and runs every layer on it one submission at a time; the output stays in `hidden`.
    /// The layer-by-layer oracle of the dense path, used by `step_layerwise` in the dense bit-equality test. The
    /// model's own routed path is [`Self::run_routed`].
    #[cfg(test)]
    fn run_layers(&mut self, token: u32) -> Result<(), VkError> {
        let x = self
            .model
            .embed(token, None)
            .map_err(|e| err(format!("embed: {e}")))?;
        self.upload_rows(&x, 1)?;
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        for (il, layer) in self.layers.iter_mut().enumerate() {
            layer.forward(
                &dev,
                &self.hidden,
                &self.rope,
                self.experts.as_ref().map(|e| (e, self.set, il)),
            )?;
        }
        self.pos += 1;
        Ok(())
    }

    /// Records the head over the row at byte `offset` of `hidden`. The row is copied to `head_x` on the device first, so
    /// the hidden state takes no host round trip.
    fn record_head(&self, dev: &Dev, rec: &mut Recorder, offset: u64) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let bytes = 4 * hp.n_embd as u64;
        dev.vk.copy_range(
            rec,
            Bind::range(&self.hidden, offset, bytes),
            Bind::all(&self.head_x),
            bytes,
        );
        dev.vk.barrier(rec);
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &self.head_x,
            &self.output_norm,
            &self.head_normed,
            hp.n_embd,
            1,
            hp.eps,
        )?;
        matvec(
            dev,
            &self.head_scratch,
            rec,
            &self.output,
            &self.head_normed,
            &self.logits,
        )?;
        self.top
            .record(dev.vk, rec, &self.logits, &self.logits_host)
    }

    /// The logits the head last wrote to `logits`.
    fn read_logits(&self) -> Result<Vec<f32>, VkError> {
        if self.top.wants() {
            return Ok(Vec::new());
        }
        let raw = self.logits_host.read(0, 4 * self.model.hp.n_vocab)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// The logits of the row at byte `offset` of `hidden`, in their own submission. Used only by the layer-by-layer
    /// oracle of the dense path (`step_layerwise`, `prefill_layerwise`); the routed path records the head with the
    /// last layer instead.
    #[cfg(test)]
    fn head(&self, dev: &Dev, offset: u64) -> Result<Vec<f32>, VkError> {
        let mut rec = dev.vk.record()?;
        let res = self
            .record_head(dev, &mut rec, offset)
            .and_then(|()| dev.vk.finish(&rec))
            .and_then(|()| dev.vk.submit(&rec));
        dev.vk.free_recorder(rec);
        res?;
        self.read_logits()
    }

    /// Records every layer of a dense model over the `t` rows on the device, then the head over the
    /// row at byte `head_at`, if any. `batched` selects the chunk kernels (prefill); otherwise the single-token kernels.
    fn record_dense(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        batched: bool,
        head_at: Option<u64>,
    ) -> Result<(), VkError> {
        for layer in &self.layers {
            if batched {
                layer.record_dense_chunk(dev, rec, t, &self.hidden, &self.rope)?;
            } else {
                layer.record_dense_token(dev, rec, &self.hidden, &self.rope)?;
            }
        }
        match head_at {
            Some(offset) => self.record_head(dev, rec, offset),
            None => Ok(()),
        }
    }

    /// Runs a dense model's layers (and the head, if `head_at` is given) over the `t` rows whose bytes `rows` came from
    /// [`Self::row_bytes`], in ONE submission that first copies them in. Nothing is read back or written on the host
    /// between layers. Every layer's `pos` is the same here and is only advanced after the submission has finished, so
    /// a failed submission leaves the sequence where it was.
    fn run_dense(
        &mut self,
        t: usize,
        batched: bool,
        head_at: Option<u64>,
        rows: &(Vec<u8>, Vec<u8>),
    ) -> Result<(), VkError> {
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let upload = [
            (&self.hidden, 0u64, rows.0.as_slice()),
            (&self.rope, 0u64, rows.1.as_slice()),
        ];
        let mut rec = self.vk.record()?;
        let res = self
            .vk
            .record_upload(&mut rec, &upload)
            .and_then(|()| self.record_dense(&dev, &mut rec, t, batched, head_at))
            .and_then(|()| self.vk.finish(&rec))
            .and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        res?;
        for layer in &mut self.layers {
            layer.pos += t;
        }
        self.pos += t;
        Ok(())
    }

    /// Runs every layer of a routed model over the `t` rows whose bytes `rows` came from [`Self::row_bytes`], one host
    /// wait per layer (ADR 0064, step A; see [`run_routed_layers`]), the copy of `rows` going in the first submission.
    /// `batched` selects the chunk kernels (prefill), otherwise the single-token kernels (decode). `head` is the byte
    /// offset of the row the head reads: its logits are returned, and the head rides the last layer's last submission.
    /// Positions advance once every submission has finished.
    fn run_routed(
        &mut self,
        t: usize,
        batched: bool,
        head: Option<u64>,
        rows: &(Vec<u8>, Vec<u8>),
    ) -> Result<Option<Vec<f32>>, VkError> {
        let experts = self
            .experts
            .as_ref()
            .ok_or_else(|| err("the model has no routed experts"))?;
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let upload = [
            (&self.hidden, 0u64, rows.0.as_slice()),
            (&self.rope, 0u64, rows.1.as_slice()),
        ];
        let tail = |dev: &Dev, rec: &mut Recorder| match head {
            Some(offset) => self.record_head(dev, rec, offset),
            None => Ok(()),
        };
        let tail: &RecordTail<'_> = &tail;
        run_routed_layers(
            &dev,
            &self.layers,
            0,
            experts,
            self.set,
            &self.hidden,
            &self.rope,
            t,
            batched,
            Some(tail),
            &upload,
        )?;
        for layer in &mut self.layers {
            layer.pos += t;
        }
        self.pos += t;
        match head {
            Some(_) => self.read_logits().map(Some),
            None => Ok(None),
        }
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    ///
    /// # Errors
    /// [`VkError`] for an out-of-vocabulary token, a full context, or a device failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        let x = self
            .model
            .embed(token, None)
            .map_err(|e| err(format!("embed: {e}")))?;
        let rows = self.row_bytes(&x, 1)?;
        if self.experts.is_none() {
            self.run_dense(1, false, Some(0), &rows)?;
            return self.read_logits();
        }
        self.run_routed(1, false, Some(0), &rows)?
            .ok_or_else(|| err("the head did not run"))
    }

    /// Feeds a prompt chunk and returns the logits after its last token.
    ///
    /// V3b splits the input into up to [`CHUNK35`] token chunks and runs each layer's batched T-row path. A chunk's rows
    /// stay on the device from the embedding to the head (the route ids are read back for the MoE layers). On error the
    /// state is unspecified.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let e = self.model.hp.n_embd;
        let dense = self.experts.is_none();
        let mut logits = None;
        let mut parts = tokens.chunks(CHUNK35).peekable();
        while let Some(part) = parts.next() {
            let t = part.len();
            let mut x = Vec::with_capacity(t * e);
            for &token in part {
                let row = self
                    .model
                    .embed(token, None)
                    .map_err(|e| err(format!("embed: {e}")))?;
                x.extend_from_slice(&row);
            }
            let rows = self.row_bytes(&x, t)?;
            // the last row of the last chunk is the one the head reads; it rides that chunk's submission
            let head_at = parts.peek().is_none().then(|| (4 * (t - 1) * e) as u64);
            if dense {
                self.run_dense(t, true, head_at, &rows)?;
            } else {
                logits = self.run_routed(t, true, head_at, &rows)?;
            }
        }
        if dense {
            return self.read_logits();
        }
        logits.ok_or_else(|| err("no tokens to run"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_engine::model::Tracer;
    use strata_testkit::device::qwen4::Kinds4;
    use strata_testkit::device::qwen35::{Cfg35, set_of};
    use strata_testkit::moe_trio::argmax;
    use strata_testkit::parity::worst_per_value as worst;

    fn config(attn_sections: bool) -> Cfg35 {
        let f32_kinds = Kinds4 {
            mix: strata_gguf::GgmlType::F32,
            exp_gu: strata_gguf::GgmlType::F32,
            exp_down: strata_gguf::GgmlType::F32,
            sh_gu: strata_gguf::GgmlType::F32,
            sh_down: strata_gguf::GgmlType::F32,
        };
        let mut c = Cfg35::base(0x51a7_0035, f32_kinds, strata_gguf::GgmlType::Bf16);
        c.state = 128;
        c.groups = 2;
        c.nv = 2;
        if attn_sections {
            c.sections = Some([8, 4, 4, 0]);
        }
        c
    }

    fn cpu_trace(model: &Qwen35Moe<'_>, il: usize, tokens: &[u32], prefix: &str) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        let key = format!("{prefix}-{il}");
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let mut x = model.embed(tok, None).unwrap();
            let mut got = None;
            {
                let mut tr = |name: &str, data: &[f32]| {
                    if name == key {
                        got = Some(data.to_vec());
                    }
                };
                model
                    .forward_layers(
                        &mut st,
                        &mut x,
                        il..il + 1,
                        Some(&mut tr as &mut dyn Tracer),
                    )
                    .unwrap();
            }
            out.push(got.unwrap_or_else(|| panic!("the CPU trace has {key}")));
            model.advance(&mut st);
        }
        out
    }

    /// One token's device rows at `pos` for the layer checks: the hidden row and its RoPE table.
    fn token_rows(vk: &Vulkan, model: &Qwen35Moe<'_>, x: &[f32], pos: usize) -> (Buffer, Buffer) {
        let hidden = vk.buffer(4 * model.hp.n_embd as u64).unwrap();
        let table = vk.buffer(4 * model.hp.n_rot as u64).unwrap();
        upload_hidden_rows(vk, model, &hidden, &table, x, 1, pos).unwrap();
        (hidden, table)
    }

    fn read_row(vk: &Vulkan, hidden: &Buffer, e: usize) -> Vec<f32> {
        bytes_f32(&vk.download(hidden, 4 * e as u64).unwrap())
    }

    fn check_layer(cfg: &Cfg35, il: usize) -> f64 {
        let set = set_of(cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let tokens = [7u32, 19, 3];
        let want = cpu_trace(&model, il, &tokens, "attn_residual");
        let inputs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| model.embed(t, None).unwrap())
            .collect();
        let vk = Vulkan::new().unwrap();
        let attn = model.is_attention_layer(il);
        let pipes = Pipes::load(&vk, !attn, attn, model.hp.n_expert != 0, model.hp.n_embd).unwrap();
        let dev = Dev {
            vk: &vk,
            pipes: &pipes,
        };
        let mut layer = Qwen35Layer::load(&vk, &set, il, 16).unwrap();
        assert_eq!(layer.positions(), 0);
        let mut worst_rel = 0f64;
        for (i, (x, w)) in inputs.iter().zip(&want).enumerate() {
            let (hidden, table) = token_rows(&vk, &model, x, i);
            let got = layer.forward_mixer(&dev, &hidden, &table).unwrap();
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(layer.positions(), tokens.len());
        // resetting forgets the state: the first token again has the first token's result.
        layer.reset(&dev).unwrap();
        let (hidden, table) = token_rows(&vk, &model, &inputs[0], 0);
        let again = layer.forward_mixer(&dev, &hidden, &table).unwrap();
        assert!(worst(&again, &want[0]) <= worst_rel + 1e-7);
        worst_rel
    }

    fn experts<'a>(
        set: &'a GgufSet,
        pool: &'a Option<Experts>,
        il: usize,
    ) -> Option<(&'a Experts, &'a GgufSet, usize)> {
        pool.as_ref().map(|p| (p, set, il))
    }

    fn check_layer_full(cfg: &Cfg35, il: usize) -> f64 {
        let set = set_of(cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let tokens = [7u32, 19, 3];
        let want = cpu_trace(&model, il, &tokens, "l_out");
        let inputs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| model.embed(t, None).unwrap())
            .collect();
        let vk = Vulkan::new().unwrap();
        let attn = model.is_attention_layer(il);
        let pipes = Pipes::load(&vk, !attn, attn, model.hp.n_expert != 0, model.hp.n_embd).unwrap();
        let dev = Dev {
            vk: &vk,
            pipes: &pipes,
        };
        let experts_pool = (model.hp.n_expert > 0).then(|| {
            let pool = moe_experts(&set, &model.hp, u64::MAX).unwrap();
            pool.fill_all(&vk, &set).unwrap();
            pool
        });
        let mut layer = Qwen35Layer::load(&vk, &set, il, 16).unwrap();
        let mut worst_rel = 0f64;
        for (i, (x, w)) in inputs.iter().zip(&want).enumerate() {
            let (hidden, table) = token_rows(&vk, &model, x, i);
            layer
                .forward(&dev, &hidden, &table, experts(&set, &experts_pool, il))
                .unwrap();
            let got = read_row(&vk, &hidden, model.hp.n_embd);
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(layer.positions(), tokens.len());
        layer.reset(&dev).unwrap();
        let (hidden, table) = token_rows(&vk, &model, &inputs[0], 0);
        layer
            .forward(&dev, &hidden, &table, experts(&set, &experts_pool, il))
            .unwrap();
        let again = read_row(&vk, &hidden, model.hp.n_embd);
        assert!(worst(&again, &want[0]) <= worst_rel + 1e-7);
        worst_rel
    }

    // covers S19-R098, S19-R092
    #[test]
    fn synthetic_qwen35_moe_layer_matches_cpu() {
        for il in [0usize, 1] {
            let cfg = config(il == 1);
            let worst = check_layer_full(&cfg, il);
            eprintln!("qwen35 moe layer {il} worst rel {worst:e}");
            assert!(
                worst < 2e-4,
                "MoE layer {il} worst relative error {worst:e}"
            );
        }
    }

    #[test]
    fn synthetic_qwen35_dense_ffn_matches_cpu() {
        let mut cfg = config(false);
        cfg.dense = true;
        let worst = check_layer_full(&cfg, 0);
        eprintln!("qwen35 dense layer worst rel {worst:e}");
        assert!(worst < 2e-4, "dense FFN worst relative error {worst:e}");
    }

    #[test]
    fn qwen35_mixer_refuses_an_unsupported_projection() {
        let mut cfg = config(false);
        cfg.kinds.mix = strata_gguf::GgmlType::Iq2S;
        let set = set_of(&cfg);
        let vk = Vulkan::new().unwrap();
        let err = Qwen35Layer::load(&vk, &set, 0, 16)
            .err()
            .expect("IQ2_S projection refused")
            .to_string();
        assert!(
            err.contains("blk.0.attn_qkv.weight") && err.contains("Iq2S"),
            "{err}"
        );
    }

    #[test]
    fn qwen35_layer_refuses_a_bad_router_or_unsupported_expert_kind() {
        let mut cfg = config(false);
        cfg.router = strata_gguf::GgmlType::F16;
        let set = set_of(&cfg);
        let vk = Vulkan::new().unwrap();
        let err = Qwen35Layer::load(&vk, &set, 0, 16)
            .err()
            .expect("F16 router refused")
            .to_string();
        assert!(
            err.contains("blk.0.ffn_gate_inp.weight")
                && err.contains("F32 router")
                && err.contains("F16"),
            "{err}"
        );
        let mut cfg = config(false);
        cfg.kinds.exp_gu = strata_gguf::GgmlType::Iq2S;
        let set = set_of(&cfg);
        let err = Qwen35Layer::load(&vk, &set, 0, 16)
            .err()
            .expect("IQ2_S expert refused")
            .to_string();
        assert!(
            err.contains("blk.0.ffn_gate_exps.weight") && err.contains("Iq2S"),
            "{err}"
        );
    }

    // covers S19-R098, S19-R090
    #[test]
    fn synthetic_qwen35_delta_mixer_matches_cpu() {
        let cfg = config(false);
        let worst = check_layer(&cfg, 0);
        eprintln!("qwen35 delta mixer worst rel {worst:e}");
        assert!(worst < 2e-4, "delta mixer worst relative error {worst:e}");
    }

    // covers S19-R098, S19-R091
    #[test]
    fn synthetic_qwen35_attention_mixer_matches_cpu() {
        let cfg = config(true);
        let worst = check_layer(&cfg, 1);
        eprintln!("qwen35 attention mixer worst rel {worst:e}");
        assert!(
            worst < 2e-4,
            "attention mixer worst relative error {worst:e}"
        );
    }

    fn cpu_logits(model: &Qwen35Moe<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t, None).unwrap())
            .collect()
    }

    fn check_whole_model(cfg: &Cfg35, tolerance: f64) -> f64 {
        let set = set_of(cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = Qwen35Vk::open(&set, 16).unwrap();
        let mut worst_rel = 0f64;
        for (&token, w) in tokens.iter().zip(&want) {
            let got = dev.step(token).unwrap();
            assert_eq!(got.len(), w.len());
            assert_eq!(argmax(&got), argmax(w), "greedy token after {token}");
            let err = worst(&got, w);
            worst_rel = worst_rel.max(err);
        }
        assert_eq!(dev.positions(), tokens.len());
        // resetting forgets the sequence: token 7 again has the fresh-sequence logits.
        dev.reset().unwrap();
        assert_eq!(dev.positions(), 0);
        let again = dev.step(tokens[0]).unwrap();
        assert!(worst(&again, &want[0]) <= worst_rel + 1e-7);
        assert!(
            worst_rel < tolerance,
            "whole model worst relative error {worst_rel:e}"
        );
        worst_rel
    }

    #[test]
    fn synthetic_qwen35_whole_model_f32_decode_matches_cpu() {
        let cfg = config(false);
        let worst = check_whole_model(&cfg, 2e-4);
        eprintln!("qwen35 whole model F32 worst rel {worst:e}");
    }

    #[test]
    fn synthetic_qwen35_whole_model_dense_f32_decode_matches_cpu() {
        let mut cfg = config(false);
        cfg.dense = true;
        let worst = check_whole_model(&cfg, 2e-4);
        eprintln!("qwen35 whole model dense F32 worst rel {worst:e}");
    }

    // One quantise for a shared input, sibling products overlapping: the same bits as one matvec at a time.
    // covers S19-R194, S19-R107
    #[test]
    fn matrices_sharing_an_input_give_the_same_bits_as_one_at_a_time() {
        let mut cfg = config(false);
        cfg.kinds = Kinds4::b();
        let set = set_of(&cfg);
        let (vk, e) = (Vulkan::new().unwrap(), cfg.e);
        let pipes = Pipes::load(&vk, false, true, false, e).unwrap();
        let dev = Dev {
            vk: &vk,
            pipes: &pipes,
        };
        let mats: Vec<Mat> = [("attn_q", cfg.nh), ("attn_k", cfg.nkv), ("attn_v", cfg.nkv)]
            .iter()
            .map(|(n, heads)| {
                let name = format!("blk.1.{n}.weight");
                load_mat(&vk, &set, &name, e, heads * cfg.hd, Q35Role::Matrix).unwrap()
            })
            .collect();
        assert!(act_fmt_code(&mats[0]).is_some(), "the fixture is quantised");
        let scratch = ActScratch::new(&vk, e, PAD_ROWS).unwrap();
        // 4 rows and more take the tiled kernel (S19-R194)
        for rows in [1usize, 3, 4, 9, 17, 64] {
            let x: Vec<f32> = (0..rows * e)
                .map(|i| (i % 37) as f32 / 37.0 - 0.5)
                .collect();
            let input = vk.buffer(4 * x.len() as u64).unwrap();
            vk.upload(&input, &f32s(&x)).unwrap();
            let run = |shared: bool| -> Vec<Vec<u8>> {
                let out: Vec<Buffer> = mats
                    .iter()
                    .map(|m| vk.buffer(4 * (rows * m.rows) as u64).unwrap())
                    .collect();
                let mut rec = vk.record().unwrap();
                if shared {
                    let ms: Vec<(&Mat, &Buffer)> = mats.iter().zip(&out).collect();
                    matvec_rows_shared(&dev, &scratch, &mut rec, &ms, &input, rows).unwrap();
                } else {
                    for (m, y) in mats.iter().zip(&out) {
                        let (x, y) = (Bind::all(&input), Bind::all(y));
                        matvec_rows(&dev, &scratch, &mut rec, m, x, y, rows).unwrap();
                    }
                }
                vk.finish(&rec).unwrap();
                vk.submit(&rec).unwrap();
                vk.free_recorder(rec);
                out.iter()
                    .map(|b| vk.download(b, b.size()).unwrap())
                    .collect()
            };
            let together = run(false);
            assert_eq!(run(true), together, "{rows} rows");
            // every row of a chunk against the one-token kernel on that row alone
            for (t, row) in x.chunks(e).enumerate() {
                let one = vk.buffer(4 * e as u64).unwrap();
                vk.upload(&one, &f32s(row)).unwrap();
                for (m, chunk) in mats.iter().zip(&together) {
                    let y = vk.buffer(4 * m.rows as u64).unwrap();
                    let mut rec = vk.record().unwrap();
                    let (x, out) = (Bind::all(&one), Bind::all(&y));
                    matvec_rows(&dev, &scratch, &mut rec, m, x, out, 1).unwrap();
                    vk.finish(&rec).unwrap();
                    vk.submit(&rec).unwrap();
                    vk.free_recorder(rec);
                    let got = vk.download(&y, 4 * m.rows as u64).unwrap();
                    let at = t * got.len();
                    assert_eq!(got, chunk[at..at + got.len()], "{rows} rows, row {t}");
                }
            }
        }
    }

    #[test]
    fn synthetic_qwen35_whole_model_quantised_decode_matches_cpu() {
        let mut cfg = config(false);
        cfg.kinds = Kinds4 {
            mix: strata_gguf::GgmlType::Q6K,
            exp_gu: strata_gguf::GgmlType::Iq4Xs,
            exp_down: strata_gguf::GgmlType::Q4K,
            sh_gu: strata_gguf::GgmlType::Q5K,
            sh_down: strata_gguf::GgmlType::Iq4Nl,
        };
        cfg.output = strata_gguf::GgmlType::Q8_0;
        let worst = check_whole_model(&cfg, 5e-3);
        eprintln!("qwen35 whole model quantised worst rel {worst:e}");
    }

    #[test]
    fn synthetic_qwen35_whole_model_iq2xxs_iq3xxs_matches_cpu() {
        let mut cfg = config(false);
        cfg.kinds = Kinds4 {
            mix: strata_gguf::GgmlType::Q6K,
            exp_gu: strata_gguf::GgmlType::Iq2Xxs,
            exp_down: strata_gguf::GgmlType::Iq3Xxs,
            sh_gu: strata_gguf::GgmlType::Iq2Xxs,
            sh_down: strata_gguf::GgmlType::Iq3Xxs,
        };
        let worst = check_whole_model(&cfg, 5e-3);
        eprintln!("qwen35 whole model IQ2_XXS/IQ3_XXS worst rel {worst:e}");
    }

    #[test]
    fn synthetic_qwen35_prefill_continues_and_matches_cpu_batch() {
        let mut cfg = config(true);
        cfg.kinds = Kinds4 {
            mix: strata_gguf::GgmlType::Q8_0,
            exp_gu: strata_gguf::GgmlType::Q5K,
            exp_down: strata_gguf::GgmlType::Q6K,
            sh_gu: strata_gguf::GgmlType::Iq4Xs,
            sh_down: strata_gguf::GgmlType::Iq4Nl,
        };
        let set = set_of(&cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want_prefill = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42, None).unwrap();
        let mut dev = Qwen35Vk::open(&set, 16).unwrap();
        let got_prefill = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got_prefill), argmax(&want_prefill));
        let prefill_err = worst(&got_prefill, &want_prefill);
        assert!(prefill_err < 5e-3, "prefill error {prefill_err:e}");
        assert_eq!(dev.positions(), tokens.len());
        let got_next = dev.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        let next_err = worst(&got_next, &want_next);
        assert!(next_err < 5e-3, "step after prefill error {next_err:e}");
        eprintln!("qwen35 prefill worst rel {prefill_err:e}, continuation {next_err:e}");
    }

    #[test]
    fn synthetic_qwen35_dense_prefill_matches_cpu() {
        let mut cfg = config(false);
        cfg.dense = true;
        let set = set_of(&cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = Qwen35Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "dense prefill error {err:e}");
        assert_eq!(dev.positions(), tokens.len());
        eprintln!("qwen35 dense prefill worst rel {err:e}");
    }

    #[test]
    fn synthetic_qwen35_chunked_prefill_spans_multiple_chunks() {
        let mut cfg = config(true);
        cfg.kinds = Kinds4 {
            mix: strata_gguf::GgmlType::Q8_0,
            exp_gu: strata_gguf::GgmlType::Q5K,
            exp_down: strata_gguf::GgmlType::Q6K,
            sh_gu: strata_gguf::GgmlType::Iq4Xs,
            sh_down: strata_gguf::GgmlType::Iq4Nl,
        };
        let set = set_of(&cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let tokens: Vec<u32> = (0..CHUNK35 + 2)
            .map(|i| ((i * 7 + 3) % cfg.vocab) as u32)
            .collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 5, None).unwrap();
        let mut dev = Qwen35Vk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        let prefill_err = worst(&got, &want);
        assert_eq!(dev.positions(), tokens.len());
        let got_next = dev.step(5).unwrap();
        let next_err = worst(&got_next, &want_next);
        let mut seq_dev = Qwen35Vk::open(&set, 128).unwrap();
        let mut seq_last = Vec::new();
        for &tok in &tokens {
            seq_last = seq_dev.step(tok).unwrap();
        }
        let seq_next = seq_dev.step(5).unwrap();
        let prefill_vs_seq = worst(&got, &seq_last);
        let chunk_vs_seq = worst(&got_next, &seq_next);
        eprintln!(
            "qwen35 multi-chunk prefill worst rel {prefill_err:e}, continuation {next_err:e}, chunk-vs-seq prefill {prefill_vs_seq:e}, next {chunk_vs_seq:e}"
        );
        assert_eq!(argmax(&got), argmax(&want));
        assert!(
            prefill_err < 5e-3,
            "multi-chunk prefill error {prefill_err:e}"
        );
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert!(
            prefill_vs_seq < 5e-6 && chunk_vs_seq < 5e-6,
            "chunked path differs from sequential device path: {prefill_vs_seq:e} / {chunk_vs_seq:e}"
        );
        // Over 66 quantised tokens the route/softmax rounding drift against the CPU logits grows a little even
        // though every greedy token still agrees; the chunk path is bit-equal to the device's own token path.
        assert!(next_err < 5e-2, "step after multi-chunk error {next_err:e}");
    }

    /// The pre-batching dense token: every layer on its own submission, then the head. The oracle of the batched path.
    fn step_layerwise(dev: &mut Qwen35Vk<'_>, token: u32) -> Vec<f32> {
        dev.validate_tokens(&[token]).unwrap();
        dev.run_layers(token).unwrap();
        let d = Dev {
            vk: &dev.vk,
            pipes: &dev.pipes,
        };
        dev.head(&d, 0).unwrap()
    }

    /// The pre-batching dense prefill: per chunk, every layer's chunk path on its own submission, then the head.
    fn prefill_layerwise(dev: &mut Qwen35Vk<'_>, tokens: &[u32]) -> Vec<f32> {
        dev.validate_tokens(tokens).unwrap();
        let e = dev.model.hp.n_embd;
        let mut last_t = 0;
        for part in tokens.chunks(CHUNK35) {
            let t = part.len();
            let mut x = Vec::with_capacity(t * e);
            for &token in part {
                x.extend_from_slice(&dev.model.embed(token, None).unwrap());
            }
            dev.upload_rows(&x, t).unwrap();
            {
                let d = Dev {
                    vk: &dev.vk,
                    pipes: &dev.pipes,
                };
                for (il, layer) in dev.layers.iter_mut().enumerate() {
                    layer
                        .forward_chunk(
                            &d,
                            &dev.hidden,
                            &dev.rope,
                            t,
                            dev.experts.as_ref().map(|x| (x, dev.set, il)),
                        )
                        .unwrap();
                }
            }
            dev.pos += t;
            last_t = t;
        }
        let d = Dev {
            vk: &dev.vk,
            pipes: &dev.pipes,
        };
        dev.head(&d, (4 * (last_t - 1) * e) as u64).unwrap()
    }

    fn dense_cfg() -> Cfg35 {
        let mut cfg = config(false);
        cfg.dense = true;
        cfg
    }

    #[test]
    fn synthetic_qwen35_dense_batched_path_is_bit_equal_to_layerwise() {
        let cfg = dense_cfg();
        let set = set_of(&cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let n = model.hp.n_layer;
        assert!(
            (0..n).any(|il| model.is_attention_layer(il))
                && (0..n).any(|il| !model.is_attention_layer(il)),
            "the check needs both mixer kinds"
        );
        let tokens: Vec<u32> = (0..CHUNK35 + 2)
            .map(|i| ((i * 7 + 3) % cfg.vocab) as u32)
            .collect();
        let mut fast = Qwen35Vk::open(&set, 128).unwrap();
        let mut slow = Qwen35Vk::open(&set, 128).unwrap();
        assert_eq!(
            fast.prefill(&tokens).unwrap(),
            prefill_layerwise(&mut slow, &tokens),
            "dense prefill over two chunks"
        );
        assert_eq!(fast.positions(), tokens.len());
        for (i, token) in [5u32, 11, 2, 40, 9].into_iter().enumerate() {
            let want = step_layerwise(&mut slow, token);
            assert_eq!(fast.step(token).unwrap(), want, "dense decode step {i}");
        }
        assert_eq!(fast.positions(), tokens.len() + 5);
        assert_eq!(slow.positions(), fast.positions());
    }

    #[test]
    fn synthetic_qwen35_dense_step_has_one_forward_wait() {
        let set = set_of(&dense_cfg());
        let mut dev = Qwen35Vk::open(&set, 16).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        dev.step(7).unwrap();
        let before = strata_testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = strata_testkit::faults::waits() - before;
        // the one forward submission, which also copies the rows in; the logits are read without a wait
        assert_eq!(
            waits,
            1,
            "a dense step waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    #[test]
    fn synthetic_qwen35_moe_step_has_one_wait_per_layer() {
        let set = set_of(&config(true));
        let mut dev = Qwen35Vk::open(&set, 16).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        dev.step(7).unwrap();
        let before = strata_testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = strata_testkit::faults::waits() - before;
        // the first submission (the rows copied in, then the prefix of layer 0), one submission per layer (the last of
        // each also carries the next prefix, or the head for the last layer); the logits are read without a wait
        assert_eq!(
            waits,
            dev.n_layer() + 1,
            "a routed step waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    #[test]
    fn synthetic_qwen35_moe_prefill_chunk_has_one_wait_per_layer() {
        let set = set_of(&config(true));
        let mut dev = Qwen35Vk::open(&set, 16).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        let before = strata_testkit::faults::waits();
        dev.prefill(&[7, 19, 3]).unwrap();
        let waits = strata_testkit::faults::waits() - before;
        // the first submission (the rows copied in, then the prefix of layer 0), then one per layer
        assert_eq!(
            waits,
            dev.n_layer() + 1,
            "a routed prefill chunk waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    #[test]
    fn synthetic_qwen35_dense_prefill_waits_once_per_chunk() {
        let set = set_of(&dense_cfg());
        let mut dev = Qwen35Vk::open(&set, 128).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        let tokens: Vec<u32> = (0..CHUNK35 + 2).map(|i| (i % 31) as u32).collect();
        let before = strata_testkit::faults::waits();
        dev.prefill(&tokens).unwrap();
        let waits = strata_testkit::faults::waits() - before;
        // per chunk: the one forward submission, which copies the chunk's rows in; the logits are read without a wait
        assert_eq!(
            waits,
            2,
            "a dense prefill of two chunks waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    #[test]
    fn synthetic_qwen35_dense_failed_submission_keeps_the_position() {
        let set = set_of(&dense_cfg());
        let mut clean = Qwen35Vk::open(&set, 16).unwrap();
        clean.step(7).unwrap();
        let want = clean.step(19).unwrap();
        let mut dev = Qwen35Vk::open(&set, 16).unwrap();
        dev.step(7).unwrap();
        let guard = strata_testkit::faults::lock();
        // a dense step records one submission, the forward that also copies the rows in; it is the one that fails
        strata_testkit::faults::arm(strata_testkit::faults::Fault::Record, 0, 1);
        let failed = dev.step(19);
        let fired = strata_testkit::faults::disarm();
        drop(guard);
        assert!(
            failed.is_err(),
            "the injected recording failure must surface"
        );
        assert_eq!(fired, 1);
        assert_eq!(dev.positions(), 1, "a failed step must not advance");
        let got = dev.step(19).unwrap();
        assert_eq!(dev.positions(), 2);
        assert_eq!(got, want, "a retry must match a clean engine bit for bit");
    }

    // covers S19-R104
    #[test]
    fn synthetic_qwen35_slot_round_trip_and_cross_engine() {
        let mut cfg = config(true);
        cfg.kinds = Kinds4 {
            mix: strata_gguf::GgmlType::Q8_0,
            exp_gu: strata_gguf::GgmlType::Q5K,
            exp_down: strata_gguf::GgmlType::Q6K,
            sh_gu: strata_gguf::GgmlType::Iq4Xs,
            sh_down: strata_gguf::GgmlType::Iq4Nl,
        };
        let set = set_of(&cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut a = Qwen35Vk::open(&set, 16).unwrap();
        let logits = a.prefill(&tokens).unwrap();
        let bytes = a.slot_bytes(&tokens, &logits).unwrap();
        let want_next = a.step(42).unwrap();
        // The saved session binds to the CPU model and carries its first `pos` KV cells and recurrent state.
        let decoded = Slot::decode(&bytes, &id).unwrap();
        assert_eq!(decoded.ids, tokens);
        assert_eq!(decoded.logits, logits);
        let mut cpu_st = Slot::decode(&bytes, &id)
            .unwrap()
            .into_qwen35(&model)
            .unwrap();
        assert_eq!(cpu_st.pos, tokens.len() as u32);
        let width = model.hp.n_head_kv * model.hp.head_dim;
        for (il, layer) in cpu_st.layers.iter().enumerate() {
            if model.is_attention_layer(il) {
                let LayerState::Attn(c) = layer else {
                    panic!("layer {il} is attention")
                };
                assert_eq!(c.k.as_f32().len(), tokens.len() * width);
                assert_eq!(c.v.as_f32().len(), tokens.len() * width);
            } else {
                let LayerState::Linear(s) = layer else {
                    panic!("layer {il} is linear")
                };
                assert_eq!(s.conv.len(), model.hp.linear.window_len());
                assert_eq!(s.s.len(), model.hp.linear.state_len());
            }
        }
        let cpu_next = model.forward(&mut cpu_st, 42, None).unwrap();
        assert_eq!(argmax(&want_next), argmax(&cpu_next));
        let cross = worst(&want_next, &cpu_next);
        assert!(cross < 5e-3, "device state vs CPU next token {cross:e}");
        // A fresh device restores the slot and continues bit-identically, resaving the same bytes.
        let mut b = Qwen35Vk::open(&set, 16).unwrap();
        let (ids, loaded) = b.load_slot(&bytes).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, logits);
        assert_eq!(b.positions(), tokens.len());
        assert_eq!(b.slot_bytes(&tokens, &logits).unwrap(), bytes);
        assert_eq!(b.state().unwrap().pos, tokens.len() as u32);
        let got_next = b.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        let restored = worst(&got_next, &want_next);
        assert!(
            restored < 1e-5,
            "restored slot next token error {restored:e}"
        );
        // A CPU slot installs on the device and continues from the same state.
        let mut fresh = model.new_state();
        let mut want_prefill = Vec::new();
        for &tok in &tokens {
            want_prefill = model.forward(&mut fresh, tok, None).unwrap();
        }
        let cpu_bytes = Slot::encode_qwen35(&id, &tokens, &fresh, &want_prefill);
        let cpu_next = model.forward(&mut fresh, 42, None).unwrap();
        let mut c = Qwen35Vk::open(&set, 16).unwrap();
        let (ids, loaded) = c.load_slot(&cpu_bytes).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, want_prefill);
        let got = c.step(42).unwrap();
        assert_eq!(argmax(&got), argmax(&cpu_next));
        let from_cpu = worst(&got, &cpu_next);
        assert!(
            from_cpu < 5e-3,
            "CPU slot on device next token {from_cpu:e}"
        );
        // A damaged file and a state past the cache are refused.
        let mut bad = bytes.clone();
        bad[20] ^= 0x55;
        let e = b.load_slot(&bad).unwrap_err().to_string();
        assert!(e.contains("damaged"), "{e}");
        let mut too_long = c.state().unwrap();
        too_long.pos = 99;
        let e = c.install_state(&too_long).unwrap_err().to_string();
        assert!(e.contains("positions"), "{e}");
        eprintln!(
            "qwen35 slot round-trip: restored {restored:e}, device-vs-CPU {cross:e}, CPU-slot {from_cpu:e}"
        );
    }

    #[test]
    fn synthetic_qwen35_cooperative_q8_matvec_matches_exact() {
        let mut cfg = config(true);
        cfg.e = 1024;
        cfg.kinds = Kinds4 {
            mix: strata_gguf::GgmlType::Q8_0,
            exp_gu: strata_gguf::GgmlType::Q8_0,
            exp_down: strata_gguf::GgmlType::Q8_0,
            sh_gu: strata_gguf::GgmlType::Q8_0,
            sh_down: strata_gguf::GgmlType::Q8_0,
        };
        let set = set_of(&cfg);
        let e = cfg.e;
        let model = Qwen35Moe::load(&set).unwrap();
        let rows = model.hp.linear.conv_dim();
        let vk = Vulkan::new().unwrap();
        let mat = load_mat(&vk, &set, "blk.0.attn_qkv.weight", e, rows, Q35Role::Matrix).unwrap();
        let t = 32usize;
        let xv: Vec<f32> = (0..t * e).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let x = upload_f32(&vk, &xv).unwrap();
        let y_exact = zero(&vk, (4 * PAD_ROWS * rows) as u64).unwrap();
        let y_coop = zero(&vk, (4 * PAD_ROWS * rows) as u64).unwrap();
        let scratch = ActScratch::new(&vk, e.max(rows), PAD_ROWS).unwrap();
        let mut pipes = Pipes::load(&vk, true, true, true, e).unwrap();
        let run = |pipes: &Pipes, y: &Buffer| -> Vec<f32> {
            let dev = Dev { vk: &vk, pipes };
            let mut rec = vk.record().unwrap();
            matvec_rows(
                &dev,
                &scratch,
                &mut rec,
                &mat,
                Bind::all(&x),
                Bind::all(y),
                t,
            )
            .unwrap();
            vk.finish(&rec).unwrap();
            vk.submit(&rec).unwrap();
            vk.free_recorder(rec);
            bytes_f32(&vk.download(y, (4 * t * rows) as u64).unwrap())
        };
        pipes.coop = false;
        let exact = run(&pipes, &y_exact);
        pipes.coop = true;
        let coop = run(&pipes, &y_coop);
        let err = worst(&coop, &exact);
        eprintln!("qwen35 cooperative q8 matvec worst rel {err:e}");
        assert!(err < 1e-2, "cooperative q8 matvec error {err:e}");
    }

    #[test]
    fn synthetic_qwen35_wide_cooperative_prefill_matches_cpu() {
        let mut cfg = config(true);
        cfg.e = 1024;
        cfg.interval = 1;
        cfg.dense = true;
        cfg.kinds = Kinds4 {
            mix: strata_gguf::GgmlType::F32,
            exp_gu: strata_gguf::GgmlType::F32,
            exp_down: strata_gguf::GgmlType::F32,
            sh_gu: strata_gguf::GgmlType::F32,
            sh_down: strata_gguf::GgmlType::F32,
        };
        let set = set_of(&cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        let tokens: Vec<u32> = (0..32).map(|i| ((i * 5 + 1) % cfg.vocab) as u32).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = Qwen35Vk::open(&set, 64).unwrap();
        assert_eq!(dev.chunk_rows(), CHUNK35);
        let got = dev.prefill(&tokens).unwrap();
        let mut exact = Qwen35Vk::open(&set, 64).unwrap();
        exact.set_coop(false);
        let want_exact = exact.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        assert_eq!(argmax(&want_exact), argmax(&want));
        let err = worst(&got, &want);
        let coop_vs_exact = worst(&got, &want_exact);
        eprintln!(
            "qwen35 wide cooperative prefill: vs CPU {err:e}, cooperative vs exact {coop_vs_exact:e}"
        );
        assert!(
            coop_vs_exact < 2e-2,
            "cooperative prefill vs exact path {coop_vs_exact:e}"
        );
    }

    #[test]
    fn synthetic_qwen35_nextn_block_is_ignored_until_a_draft_head_is_built() {
        let mut cfg = config(false);
        cfg.nextn = true;
        let set = set_of(&cfg);
        let model = Qwen35Moe::load(&set).unwrap();
        assert_eq!(model.hp.n_layer, 4);
        let want = cpu_logits(&model, &[7, 19, 3]);
        let mut dev = Qwen35Vk::open(&set, 16).unwrap();
        assert_eq!(dev.n_layer(), 4);
        let got = dev.prefill(&[7, 19, 3]).unwrap();
        assert_eq!(argmax(&got), argmax(&want[2]));
        let err = worst(&got, &want[2]);
        assert!(err < 2e-4, "nextn trunk prefill error {err:e}");
    }
}
