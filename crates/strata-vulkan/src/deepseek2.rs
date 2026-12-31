//! `deepseek2` / `deepseek32` on the native Vulkan layer (queue items 10 and 11): the matrix projections (including
//! the V3.2 lightning indexer's), `wo` and the dense/shared/routed FFN run on the device over the shared `Pipes`; the
//! stateful MLA attention core, the indexer normalisation/rotation/top-k selection and the router stay on the host and
//! are the CPU engine's own `Deepseek2::attend_projected` / `Deepseek2::route_logits`, so the latent cache, NORM RoPE
//! with YaRN scaling, absorbed per-head products, indexer selection, grouped/bias/normalised routing and weight scale
//! are bit-exact by construction (the exact-mode split of the HIP reference). One token at a time in `prefill` for
//! now; slots use the CPU `Slot::encode_deepseek2` kind.

use rayon::prelude::*;
use strata_engine::attention::KvStore;
use strata_engine::deepseek2::{AttnProjections, Deepseek2, Deepseek2Hparams, Gating};
use strata_engine::model::{LayerState, SeqState};
use strata_engine::moe::ExpertSet;
use strata_engine::ops::{dot, rms_norm_weighted, softmax};
use strata_engine::rope::{RopeScaling, rope_pair_cos_sin, rope_text_interleaved_scaling};
use strata_engine::slotfile::Slot;
use strata_gguf::{Dims, GgmlType, GgufSet};

use crate::pooled::{Experts, LayerExperts, Routed, prepare_checked};
use crate::qwen35::{
    ActScratch, Dev, Mat, Pipes, act_fmt_code, bytes_f32, d, err, f32s, matvec_rows,
    matvec_rows_prepared, pc, quantize_act_for, rmsnorm, silu_mul_flat, vec_f32, zero,
};
use crate::seq::{MatShape, WeightRule, load_checked, validate_tokens};
use crate::weights::WKind;
use crate::{Bind, Buffer, HostBuffer, Pipeline, Recorder, VkError, Vulkan, rust_shader};

/// Prompt chunk rows of the batched prefill path (below 32 so the shared matvec kernels stay on their exact single-row
/// arithmetic instead of the cooperative prompt GEMMs).
const CHUNK: usize = 128;

#[derive(Clone, Copy)]
enum DsRole {
    Matrix,
}

impl DsRole {
    fn allowed(self, ty: GgmlType) -> bool {
        let Self::Matrix = self;
        matches!(
            ty,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::Bf16
                | GgmlType::Q8_0
                | GgmlType::Q5_0
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Iq4Xs
                | GgmlType::Iq4Nl
        )
    }
}

fn load_mat_ex(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    expert: Option<(usize, usize)>,
) -> Result<Mat, VkError> {
    let shape = MatShape {
        cols,
        rows,
        base_row: 0,
        expert,
    };
    let rule = WeightRule {
        arch: "deepseek2",
        role: "matrix",
        allowed: &|ty| DsRole::Matrix.allowed(ty),
    };
    load_checked(vk, set, name, shape, &rule)
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<Mat, VkError> {
    load_mat_ex(vk, set, name, cols, rows, None)
}

#[allow(clippy::large_enum_variant)]
enum QueryW {
    Plain(Mat),
    Lora { a: Mat, norm: Buffer, b: Mat },
}

struct DenseW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

#[allow(clippy::large_enum_variant)]
enum FfnW {
    Dense(DenseW),
    Moe { router: Mat, shared: DenseW },
}

struct DIndexerW {
    q_b: Mat,
    k: Mat,
    proj: Mat,
}

struct DsLayer {
    attn_norm: Buffer,
    query: QueryW,
    wkv_a: Mat,
    wo: Mat,
    indexer: Option<DIndexerW>,
    ffn_norm: Buffer,
    ffn: FfnW,
    /// Selection bias of the router (zero when the model has none), read by the device routing kernel.
    select_bias: Buffer,
    /// True when the MoE layer's experts can run through the device-id indexed kernels.
    device_routing: bool,
}

/// Per-(layer, expert) matrix device addresses (`uvec2` x 3 per expert), for the device-id indexed expert kernels.
struct ExpertIds {
    table: Buffer,
}

struct Work {
    x: Buffer,
    next: Buffer,
    norm: Buffer,
    a: Buffer,
    an: Buffer,
    q: Buffer,
    kv: Buffer,
    att: Buffer,
    mixed: Buffer,
    residual: Buffer,
    norm2: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    ffn: Buffer,
    sh: Buffer,
    down_all: Buffer,
    wts: Buffer,
    route_ids: Buffer,
    route_probs: Buffer,
    route_scores: Buffer,
    zero: Buffer,
    router_logits: Buffer,
    iq: Buffer,
    ik_raw: Buffer,
    iw: Buffer,
}

impl Work {
    #[allow(
        clippy::too_many_arguments,
        reason = "the work buffers are sized from the model's dimensions in one place"
    )]
    fn new(
        vk: &Vulkan,
        e: usize,
        q_lora: usize,
        qdim: usize,
        kvdim: usize,
        attdim: usize,
        max_ff: usize,
        ne: usize,
        k: usize,
        iq: usize,
        ik: usize,
        iw: usize,
    ) -> Result<Self, VkError> {
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
        Ok(Self {
            x: b(e)?,
            next: b(e)?,
            norm: b(e)?,
            a: b(q_lora.max(e))?,
            an: b(q_lora.max(1))?,
            q: b(qdim)?,
            kv: b(kvdim)?,
            att: b(attdim)?,
            mixed: b(e)?,
            residual: b(e)?,
            norm2: b(e)?,
            g: b(max_ff)?,
            u: b(max_ff)?,
            act: b(max_ff)?,
            ffn: b(e)?,
            sh: b(e)?,
            down_all: b(k.max(1) * e)?,
            wts: b(k.max(1))?,
            route_ids: b(k.max(1))?,
            route_probs: b(ne.max(1))?,
            route_scores: b(ne.max(1))?,
            zero: zero(vk, 4 * e as u64)?,
            router_logits: b(ne.max(1))?,
            iq: b(iq)?,
            ik_raw: b(ik)?,
            iw: b(iw)?,
        })
    }
}

/// Host-mapped buffers for the fused decode path: the token embedding, the host-computed attention output and routing
/// weights written by the CPU, and one readback buffer for the projections, router logits and final logits.
struct HostIo {
    x: HostBuffer,
    att: HostBuffer,
    wts: HostBuffer,
    rd: HostBuffer,
    q_off: usize,
    kv_off: usize,
    iq_off: usize,
    ik_off: usize,
    iw_off: usize,
    router_off: usize,
    log_off: usize,
}

impl HostIo {
    #[allow(
        clippy::too_many_arguments,
        reason = "the readback regions are laid out from the model's dimensions in one place"
    )]
    fn new(
        vk: &Vulkan,
        e: usize,
        qdim: usize,
        kvdim: usize,
        iq: usize,
        ik: usize,
        iw: usize,
        ne: usize,
        k: usize,
        attdim: usize,
        vocab: usize,
        chunk: usize,
    ) -> Result<Self, VkError> {
        let mut off = 0usize;
        let mut take = |n: usize| -> usize {
            let at = off;
            off += (n.max(1) * 4).next_multiple_of(16);
            at
        };
        let q_off = take(qdim * chunk);
        let kv_off = take(kvdim * chunk);
        let iq_off = take(iq * chunk);
        let ik_off = take(ik * chunk);
        let iw_off = take(iw * chunk);
        let router_off = take(ne * chunk);
        let log_off = take(vocab);
        Ok(Self {
            x: vk.host_buffer_mapped((4 * e * chunk) as u64)?,
            att: vk.host_buffer_mapped((4 * attdim * chunk) as u64)?,
            wts: vk.host_buffer_mapped(4 * k as u64)?,
            rd: vk.host_readback_mapped(off as u64)?,
            q_off,
            kv_off,
            iq_off,
            ik_off,
            iw_off,
            router_off,
            log_off,
        })
    }
}

/// The per-head absorbed attention matrices held on the host for the CPU-exact MLA core.
enum HostKeyB<'a> {
    Split(ExpertSet<'a>),
    Legacy(Vec<f32>),
}

impl HostKeyB<'_> {
    fn apply(&self, h: usize, nope: usize, kl: usize, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Split(set) => set.get(h).matvec_seq(x, out),
            Self::Legacy(w) => {
                let base = h * kl * nope;
                for (o, out_o) in out.iter_mut().enumerate().take(kl) {
                    let row = &w[base + o * nope..base + (o + 1) * nope];
                    *out_o = dot(row, &x[..nope]);
                }
            }
        }
    }
}

/// Attention weights of one layer for the host MLA core (`None` when the CPU engine runs the indexer path).
struct HostAttnW<'a> {
    kv_a_norm: Vec<f32>,
    wk_b: HostKeyB<'a>,
    wv_b: ExpertSet<'a>,
}

/// Reusable buffers of the host MLA core, sized once and resized as the context grows.
#[derive(Default)]
struct AttnScratch {
    qa: Vec<f32>,
    vt: Vec<f32>,
    vt_chunk: Vec<f32>,
    scores: Vec<f32>,
    lat: Vec<f32>,
}

fn load_host_attn<'a>(
    set: &'a GgufSet,
    il: usize,
    hp: &Deepseek2Hparams,
) -> Result<Option<HostAttnW<'a>>, VkError> {
    if hp.indexer.is_some() {
        return Ok(None);
    }
    let t = |s: &str| format!("blk.{il}.{s}");
    let kv_a_norm = set
        .values(&t("attn_kv_a_norm.weight"), hp.kv_lora)
        .map_err(|e| err(format!("blk.{il}.attn_kv_a_norm.weight: {e}")))?;
    let legacy = set.tensor_info("blk.0.attn_kv_b.weight").is_some()
        && set.tensor_info("blk.0.attn_k_b.weight").is_none();
    if legacy {
        let per = hp.nope + hp.v_dim;
        let view = set
            .view(
                &t("attn_kv_b.weight"),
                &[hp.kv_lora, hp.n_head * per],
                Dims::Exact,
            )
            .map_err(|e| err(format!("blk.{il}.attn_kv_b.weight: {e}")))?;
        let all = ExpertSet::new(view.data, view.ty, per, hp.kv_lora, hp.n_head)
            .map_err(|e| err(format!("blk.{il}.attn_kv_b.weight: {e}")))?;
        // Transposed per head: `[head][kv_lora][nope]` rows so the absorbed query is a row dot per output value.
        let mut w = vec![0f32; hp.n_head * hp.nope * hp.kv_lora];
        let mut tmp = vec![0f32; hp.kv_lora];
        for h in 0..hp.n_head {
            let m = all.rows_view(0, hp.nope).get(h);
            for c in 0..hp.nope {
                m.row_into(c, &mut tmp);
                for (o, &v) in tmp.iter().enumerate() {
                    w[(h * hp.kv_lora + o) * hp.nope + c] = v;
                }
            }
        }
        let wv_b = all.rows_view(hp.nope, hp.v_dim);
        Ok(Some(HostAttnW {
            kv_a_norm,
            wk_b: HostKeyB::Legacy(w),
            wv_b,
        }))
    } else {
        let kview = set
            .view(
                &t("attn_k_b.weight"),
                &[hp.nope, hp.kv_lora, hp.n_head],
                Dims::Padded,
            )
            .map_err(|e| err(format!("blk.{il}.attn_k_b.weight: {e}")))?;
        let wk_b = HostKeyB::Split(
            ExpertSet::new(kview.data, kview.ty, hp.kv_lora, hp.nope, hp.n_head)
                .map_err(|e| err(format!("blk.{il}.attn_k_b.weight: {e}")))?,
        );
        let vview = set
            .view(
                &t("attn_v_b.weight"),
                &[hp.kv_lora, hp.v_dim, hp.n_head],
                Dims::Padded,
            )
            .map_err(|e| err(format!("blk.{il}.attn_v_b.weight: {e}")))?;
        let wv_b = ExpertSet::new(vview.data, vview.ty, hp.v_dim, hp.kv_lora, hp.n_head)
            .map_err(|e| err(format!("blk.{il}.attn_v_b.weight: {e}")))?;
        Ok(Some(HostAttnW {
            kv_a_norm,
            wk_b,
            wv_b,
        }))
    }
}

/// Per-head f32 device attention weights of one layer (absorbed key and value matrices and the latent RMS gain).
struct MlaDevW {
    kv_a_norm: Buffer,
    /// `[head][kl][nope]` f32.
    wk_b: Buffer,
    /// `[head][vd][kl]` f32.
    wv_b: Buffer,
}

struct MlaPipes {
    cache_rows: Pipeline,
    prepare_q: Pipeline,
    absorb: Pipeline,
    expand: Pipeline,
    score: Pipeline,
    softmax: Pipeline,
    value: Pipeline,
    value_merge: Pipeline,
}

/// Device MLA attention state for non-indexer models: per-layer weights and f32 latent caches plus the chunk scratch
/// shared by all layers.
struct DeviceMla {
    pipes: MlaPipes,
    weights: Vec<MlaDevW>,
    caches: Vec<Buffer>,
    qn: Buffer,
    qpe: Buffer,
    qa: Buffer,
    lat: Buffer,
    lat_part: Buffer,
    scores: Buffer,
    rope_dev: Buffer,
    rope_host: HostBuffer,
    /// Mapped readback receiving each layer's newly written latent cache row after a device decode step.
    row_host: HostBuffer,
    max_ctx: usize,
    nh: usize,
    nope: usize,
    rp: usize,
    kd: usize,
    kl: usize,
    vd: usize,
    w: usize,
}

fn mla_pipe(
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

/// Device buffers of the batched prefill chunks (up to `CHUNK` token rows).
struct ChunkWork {
    x: Buffer,
    next: Buffer,
    norm: Buffer,
    a: Buffer,
    an: Buffer,
    q: Buffer,
    kv: Buffer,
    att: Buffer,
    mixed: Buffer,
    residual: Buffer,
    norm2: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    ffn: Buffer,
    sh: Buffer,
    down_all: Buffer,
    router_logits: Buffer,
    route_probs: Buffer,
    route_scores: Buffer,
    route_ids: Buffer,
    route_wts: Buffer,
}

impl ChunkWork {
    #[allow(
        clippy::too_many_arguments,
        reason = "the chunk buffers are sized from the model's dimensions in one place"
    )]
    fn new(
        vk: &Vulkan,
        e: usize,
        q_lora: usize,
        qdim: usize,
        kvdim: usize,
        attdim: usize,
        max_ff: usize,
        ff_exp: usize,
        ne: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
        let rows = |n: usize| n.max(1) * CHUNK;
        let wide = (CHUNK * max_ff).max(k * ff_exp);
        Ok(Self {
            x: b(rows(e))?,
            next: b(rows(e))?,
            norm: b(rows(e))?,
            a: b(rows(q_lora.max(e)))?,
            an: b(rows(q_lora.max(1)))?,
            q: b(rows(qdim))?,
            kv: b(rows(kvdim))?,
            att: b(rows(attdim))?,
            mixed: b(rows(e))?,
            residual: b(rows(e))?,
            norm2: b(rows(e))?,
            g: b(wide)?,
            u: b(wide)?,
            act: b(wide)?,
            ffn: b(rows(e))?,
            sh: b(rows(e))?,
            down_all: b(rows(k * e))?,
            router_logits: b(rows(ne))?,
            route_probs: b(rows(ne))?,
            route_scores: b(rows(ne))?,
            route_ids: b(rows(k))?,
            route_wts: b(rows(k))?,
        })
    }
}

/// A `deepseek2` model on one native Vulkan device (queue item 10; exact host attention/routing split).
pub struct Deepseek2Vk<'a> {
    model: Deepseek2<'a>,
    state: SeqState,
    id: String,
    layers: Vec<DsLayer>,
    /// Host attention weights for models without the lightning indexer (the CPU-exact local MLA core).
    host_attn: Option<Vec<HostAttnW<'a>>>,
    attn_scratch: AttnScratch,
    attn_scale: f32,
    rope_scaling: RopeScaling,
    pipes: Pipes,
    work: Work,
    scratch: ActScratch,
    /// Second activation scratch for the MoE down projections, so the normed input's quantised copy stays reusable
    /// for every expert's gate/up matvec across the layer.
    scratch2: ActScratch,
    expert_ids: Option<ExpertIds>,
    /// The pool generation `expert_ids` was filled from.
    table_generation: Option<u64>,
    /// `None` when every layer is dense.
    experts: Option<Experts>,
    set: &'a GgufSet,
    chunk_prefill: bool,
    chunk_work: Option<ChunkWork>,
    device_mla: Option<DeviceMla>,
    /// Number of latent cache cells currently valid in the device caches (aligned with `state` after a sync/upload).
    dev_cache_pos: usize,
    output_norm: Buffer,
    output: Mat,
    host_io: HostIo,
    head_in: Buffer,
    head_normed: Buffer,
    head_scratch: ActScratch,
    logits: Buffer,
    max_ctx: usize,
    pos: usize,
    /// Declared last: buffers and pipelines above free themselves on drop and need the device alive.
    vk: Vulkan,
}

/// The CPU-exact MLA attention core for models without the lightning indexer, with the dequantised key read
/// borrowed when the cache is f32 and the per-head scratch buffers reused across layers and tokens.
#[allow(
    clippy::too_many_arguments,
    reason = "the state, weights, scratch, hparams and projections of one attention call are all in scope"
)]
fn attend_local(
    state: &mut SeqState,
    lw: &HostAttnW<'_>,
    attn_scratch: &mut AttnScratch,
    hp: &Deepseek2Hparams,
    scale: f32,
    rope_scaling: &RopeScaling,
    il: usize,
    pos: u32,
    mut q: Vec<f32>,
    mut kv: Vec<f32>,
) -> Result<Vec<f32>, VkError> {
    let (nh, nope, rp, kl, vd) = (hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
    let kd = nope + rp;
    let w = kl + rp;
    let LayerState::Attn(cache) = &mut state.layers[il] else {
        return Err(err("deepseek2 layer state is not an attention cache"));
    };
    let (c_raw, k_pe) = kv.split_at_mut(kl);
    rope_text_interleaved_scaling(k_pe, rp, rp, pos, rope_scaling);
    let mut c = vec![0f32; kl];
    rms_norm_weighted(c_raw, &lw.kv_a_norm, hp.eps, &mut c);
    let qa_len = nh * w;
    attn_scratch.qa.resize(qa_len, 0.0);
    for h in 0..nh {
        let qh = &mut q[h * kd..(h + 1) * kd];
        rope_text_interleaved_scaling(&mut qh[nope..], rp, rp, pos, rope_scaling);
        let out = &mut attn_scratch.qa[h * w..(h + 1) * w];
        lw.wk_b.apply(h, nope, kl, &qh[..nope], &mut out[..kl]);
        out[kl..].copy_from_slice(&qh[nope..]);
    }
    let mut krow = c;
    krow.extend_from_slice(k_pe);
    cache.k.push(&krow, w);
    let n = cache.k.len() / w;
    let kbuf_cow = cache.k.as_f32();
    let kbuf: &[f32] = kbuf_cow.as_ref();
    let need = kl.saturating_mul(n);
    attn_scratch.vt.resize(need, 0.0);
    // Tile the latent transpose so each key-row segment is read contiguously and each transposed row is written in
    // a contiguous position block; the previous p-outer loop wrote one cache line per element.
    const PT: usize = 8;
    const DT: usize = 64;
    if n > 0 {
        let vt = &mut attn_scratch.vt[..need];
        let mut db = 0usize;
        while db < kl {
            let de = (db + DT).min(kl);
            let mut pb = 0usize;
            while pb < n {
                let pe = (pb + PT).min(n);
                let mut d = db;
                while d < de {
                    let out = &mut vt[d * n + pb..d * n + pe];
                    for (pi, p) in (pb..pe).enumerate() {
                        out[pi] = kbuf[p * w + d];
                    }
                    d += 1;
                }
                pb += PT;
            }
            db += DT;
        }
    }
    attn_scratch.scores.resize(nh * n, 0.0);
    attn_scratch.lat.resize(nh * kl, 0.0);
    let AttnScratch {
        qa,
        vt,
        scores,
        lat,
        ..
    } = attn_scratch;
    let qa = &qa[..qa_len];
    let vt = &vt[..need];
    let scores_all = &mut scores[..nh * n];
    let lat_all = &mut lat[..nh * kl];
    let mut att = vec![0f32; nh * vd];
    att.par_chunks_mut(vd)
        .zip(scores_all.par_chunks_mut(n))
        .zip(lat_all.par_chunks_mut(kl))
        .enumerate()
        .for_each(|(h, ((out, head_scores), head_lat))| {
            let qh = &qa[h * w..(h + 1) * w];
            for (p, sc) in head_scores.iter_mut().enumerate() {
                *sc = dot(qh, &kbuf[p * w..p * w + w]) * scale;
            }
            softmax(head_scores);
            for (d, l) in head_lat.iter_mut().enumerate() {
                *l = dot(&vt[d * n..(d + 1) * n], head_scores);
            }
            lw.wv_b.get(h).matvec_seq(head_lat, out);
        });
    Ok(att)
}

/// The CPU-exact MLA attention core for a chunk of `t` tokens of one layer with a transposed latent cache built once
/// for the chunk: existing cache rows are transposed once, each new token appends its latent row into the fixed-stride
/// transposed buffer, and every token runs the same per-head score/softmax/latent/value arithmetic as
/// [`attend_local`] (bit-identical).
#[allow(
    clippy::too_many_arguments,
    reason = "the state, weights, scratch, hparams and chunk projections of one attention call are all in scope"
)]
fn attend_chunk_local(
    state: &mut SeqState,
    lw: &HostAttnW<'_>,
    attn_scratch: &mut AttnScratch,
    hp: &Deepseek2Hparams,
    scale: f32,
    rope_scaling: &RopeScaling,
    il: usize,
    base_pos: u32,
    qs: &mut [Vec<f32>],
    kvs: &mut [Vec<f32>],
) -> Result<Vec<f32>, VkError> {
    let t = qs.len();
    let (nh, nope, rp, kl, vd) = (hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
    let kd = nope + rp;
    let w = kl + rp;
    let LayerState::Attn(cache) = &mut state.layers[il] else {
        return Err(err("deepseek2 layer state is not an attention cache"));
    };
    let pos0 = cache.k.len() / w;
    let n_cap = pos0 + t;
    let need = kl.saturating_mul(n_cap);
    attn_scratch.vt_chunk.resize(need, 0.0);
    // Transpose the existing cache rows once for the whole chunk.
    if pos0 > 0 {
        let kbuf_cow = cache.k.as_f32();
        let kbuf: &[f32] = &kbuf_cow.as_ref()[..pos0 * w];
        let vt = &mut attn_scratch.vt_chunk[..need];
        const PT: usize = 8;
        const DT: usize = 64;
        let mut db = 0usize;
        while db < kl {
            let de = (db + DT).min(kl);
            let mut pb = 0usize;
            while pb < pos0 {
                let pe = (pb + PT).min(pos0);
                let mut d = db;
                while d < de {
                    let out = &mut vt[d * n_cap + pb..d * n_cap + pe];
                    for (pi, p) in (pb..pe).enumerate() {
                        out[pi] = kbuf[p * w + d];
                    }
                    d += 1;
                }
                pb += PT;
            }
            db += DT;
        }
    }
    let AttnScratch {
        qa,
        vt_chunk,
        scores,
        lat,
        ..
    } = attn_scratch;
    let vt_chunk = &mut vt_chunk[..need];
    let mut att_all = Vec::with_capacity(t * nh * vd);
    for i in 0..t {
        let pos = base_pos + i as u32;
        let kv = &mut kvs[i];
        let (c_raw, k_pe) = kv.split_at_mut(kl);
        rope_text_interleaved_scaling(k_pe, rp, rp, pos, rope_scaling);
        let mut c = vec![0f32; kl];
        rms_norm_weighted(c_raw, &lw.kv_a_norm, hp.eps, &mut c);
        let mut krow = c;
        krow.extend_from_slice(k_pe);
        cache.k.push(&krow, w);
        for (d, &v) in krow.iter().enumerate().take(kl) {
            vt_chunk[d * n_cap + pos0 + i] = v;
        }
        let q = &mut qs[i];
        let qa_len = nh * w;
        qa.resize(qa_len, 0.0);
        for h in 0..nh {
            let qh = &mut q[h * kd..(h + 1) * kd];
            rope_text_interleaved_scaling(&mut qh[nope..], rp, rp, pos, rope_scaling);
            let out = &mut qa[h * w..(h + 1) * w];
            lw.wk_b.apply(h, nope, kl, &qh[..nope], &mut out[..kl]);
            out[kl..].copy_from_slice(&qh[nope..]);
        }
        let n = pos0 + i + 1;
        let kbuf_cow = cache.k.as_f32();
        let kbuf: &[f32] = &kbuf_cow.as_ref()[..n * w];
        scores.resize(nh * n, 0.0);
        lat.resize(nh * kl, 0.0);
        let qa = &qa[..qa_len];
        let scores_all = &mut scores[..nh * n];
        let lat_all = &mut lat[..nh * kl];
        let mut att = vec![0f32; nh * vd];
        att.par_chunks_mut(vd)
            .zip(scores_all.par_chunks_mut(n))
            .zip(lat_all.par_chunks_mut(kl))
            .enumerate()
            .for_each(|(h, ((out, head_scores), head_lat))| {
                let qh = &qa[h * w..(h + 1) * w];
                for (p, sc) in head_scores.iter_mut().enumerate() {
                    *sc = dot(qh, &kbuf[p * w..p * w + w]) * scale;
                }
                softmax(head_scores);
                for (d, l) in head_lat.iter_mut().enumerate() {
                    let at = d * n_cap;
                    *l = dot(&vt_chunk[at..at + n], head_scores);
                }
                lw.wv_b.get(h).matvec_seq(head_lat, out);
            });
        att_all.extend_from_slice(&att);
    }
    Ok(att_all)
}

impl<'a> Deepseek2Vk<'a> {
    /// Loads a `deepseek2` or `deepseek32` file for at most `max_ctx` tokens.
    ///
    /// # Errors
    /// [`VkError`] for a `deepseek32` file without a low-rank query, an unsupported weight kind, or device allocation.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        Self::open_pooled(set, max_ctx, u64::MAX)
    }

    /// As [`Self::open`], with at most `expert_budget` bytes of routed experts on the device (ADR 0063): the experts
    /// that fit are loaded now, the others when a token is routed to them. The paths that route in the shader need
    /// every expert, so a smaller pool runs the host-routed path.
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
        let model = Deepseek2::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if hp.indexer.is_some() && hp.q_lora == 0 {
            return Err(err(
                "deepseek32's lightning indexer needs the low-rank query projection",
            ));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let kd = hp.nope + hp.rope;
        let qdim = hp.n_head * kd;
        let kvdim = hp.kv_lora + hp.rope;
        let attdim = hp.n_head * hp.v_dim;
        let (ix_qdim, ix_dim, ix_heads) = hp.indexer.map_or((0, 0, 0), |ix| {
            (ix.n_head * ix.head_dim, ix.head_dim, ix.n_head)
        });
        let (ff, ne, k) = if hp.n_dense_lead >= hp.n_layer {
            (hp.n_ff, 1usize, 1usize)
        } else {
            let shared = hp.n_ff_exp * hp.n_expert_shared;
            (
                hp.n_ff
                    .max(hp.n_ff_exp)
                    .max(shared)
                    .max(hp.n_expert_used.saturating_mul(hp.n_ff_exp)),
                hp.n_expert,
                hp.n_expert_used,
            )
        };
        let pipes = Pipes::load(&vk, false, false, true, e)?;
        let max_cols = e
            .max(qdim)
            .max(kvdim)
            .max(ff)
            .max(attdim)
            .max(ix_qdim)
            .max(ix_dim);
        let scratch = ActScratch::new(&vk, max_cols, CHUNK)?;
        let scratch2 = ActScratch::new(&vk, max_cols, 1)?;
        let work = Work::new(
            &vk, e, hp.q_lora, qdim, kvdim, attdim, ff, ne, k, ix_qdim, ix_dim, ix_heads,
        )?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = vec_f32(&vk, set, &t("attn_norm.weight"), e)?;
            let query = if hp.q_lora > 0 {
                QueryW::Lora {
                    a: load_mat(&vk, set, &t("attn_q_a.weight"), e, hp.q_lora)?,
                    norm: vec_f32(&vk, set, &t("attn_q_a_norm.weight"), hp.q_lora)?,
                    b: load_mat(&vk, set, &t("attn_q_b.weight"), hp.q_lora, qdim)?,
                }
            } else {
                QueryW::Plain(load_mat(&vk, set, &t("attn_q.weight"), e, qdim)?)
            };
            let wkv_a = load_mat(&vk, set, &t("attn_kv_a_mqa.weight"), e, kvdim)?;
            let wo = load_mat(&vk, set, &t("attn_output.weight"), attdim, e)?;
            let indexer = hp.indexer.map(|ix| -> Result<DIndexerW, VkError> {
                Ok(DIndexerW {
                    q_b: load_mat(
                        &vk,
                        set,
                        &t("indexer.attn_q_b.weight"),
                        hp.q_lora,
                        ix.n_head * ix.head_dim,
                    )?,
                    k: load_mat(&vk, set, &t("indexer.attn_k.weight"), e, ix.head_dim)?,
                    proj: load_mat(&vk, set, &t("indexer.proj.weight"), e, ix.n_head)?,
                })
            });
            let indexer = match indexer {
                Some(Ok(ix)) => Some(ix),
                Some(Err(e)) => return Err(e),
                None => None,
            };
            let ffn_norm = vec_f32(&vk, set, &t("ffn_norm.weight"), e)?;
            let ffn = if il < hp.n_dense_lead {
                FfnW::Dense(DenseW {
                    gate: load_mat(&vk, set, &t("ffn_gate.weight"), e, hp.n_ff)?,
                    up: load_mat(&vk, set, &t("ffn_up.weight"), e, hp.n_ff)?,
                    down: load_mat(&vk, set, &t("ffn_down.weight"), hp.n_ff, e)?,
                })
            } else {
                let nff = hp.n_ff_exp;
                let shared_w = nff * hp.n_expert_shared;
                let router = load_mat(&vk, set, &t("ffn_gate_inp.weight"), e, hp.n_expert)?;
                let shared = DenseW {
                    gate: load_mat(&vk, set, &t("ffn_gate_shexp.weight"), e, shared_w)?,
                    up: load_mat(&vk, set, &t("ffn_up_shexp.weight"), e, shared_w)?,
                    down: load_mat(&vk, set, &t("ffn_down_shexp.weight"), shared_w, e)?,
                };
                FfnW::Moe { router, shared }
            };
            // whether the shader can pick this layer's experts: from their types, the pool holds them later
            let device_routing = match &ffn {
                FfnW::Dense(_) => false,
                FfnW::Moe { .. } => {
                    let kinds_ok = ["gate", "up", "down"].iter().all(|n| {
                        set.tensor_info(&t(&format!("ffn_{n}_exps.weight")))
                            .is_some_and(|info| {
                                matches!(
                                    info.ty,
                                    GgmlType::Q8_0
                                        | GgmlType::Q5_0
                                        | GgmlType::Q4K
                                        | GgmlType::Q5K
                                        | GgmlType::Q6K
                                        | GgmlType::Iq4Xs
                                        | GgmlType::Iq4Nl
                                )
                            })
                    });
                    vk.buffer_device_address()
                        && pipes.route_ds2.is_some()
                        && pipes.q8_ids.is_some()
                        && pipes.kquant_ids.is_some()
                        && hp.n_expert > 0
                        && hp.n_expert <= 512
                        && hp.n_expert_groups <= 64
                        && hp.n_expert_used <= 16
                        && hp.n_group_used <= 16
                        && kinds_ok
                }
            };
            let select_bias = if matches!(ffn, FfnW::Moe { .. }) {
                let bias = model
                    .select_bias(il)
                    .map_or_else(|| vec![0f32; hp.n_expert], <[f32]>::to_vec);
                let buf = vk.buffer((4 * hp.n_expert.max(1)) as u64)?;
                vk.upload(&buf, &f32s(&bias))?;
                buf
            } else {
                zero(&vk, 4)?
            };
            layers.push(DsLayer {
                attn_norm,
                query,
                wkv_a,
                wo,
                indexer,
                ffn_norm,
                ffn,
                select_bias,
                device_routing,
            });
        }
        // the address table has a row per layer and expert; it is filled when every expert is resident
        let expert_ids = if layers.iter().any(|l| l.device_routing) {
            Some(ExpertIds {
                table: vk.buffer((layers.len() * hp.n_expert * 3 * 8) as u64)?,
            })
        } else {
            None
        };
        let output_norm = vec_f32(&vk, set, "output_norm.weight", e)?;
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab)?;
        let host_io = HostIo::new(
            &vk,
            e,
            qdim,
            kvdim,
            ix_qdim,
            ix_dim,
            ix_heads,
            ne.max(1),
            k,
            attdim,
            hp.n_vocab,
            CHUNK,
        )?;
        let head_in = zero(&vk, 4 * e as u64)?;
        let head_normed = zero(&vk, 4 * e as u64)?;
        let head_scratch = ActScratch::new(&vk, e, 1)?;
        let logits = zero(&vk, 4 * hp.n_vocab as u64)?;
        let id = set.model_id().to_string();
        let attn_scale = model.attn_scale();
        let rope_scaling = model.rope_scaling();
        let host_attn = if hp.indexer.is_none() {
            let mut v = Vec::with_capacity(hp.n_layer);
            for il in 0..hp.n_layer {
                let w = load_host_attn(set, il, &hp)?
                    .ok_or_else(|| err(format!("layer {il} has no host attention weights")))?;
                v.push(w);
            }
            Some(v)
        } else {
            None
        };
        let chunk_prefill = hp.indexer.is_none()
            && !layers.is_empty()
            && layers
                .iter()
                .all(|l| matches!(l.ffn, FfnW::Dense(_)) || l.device_routing);
        let chunk_work = if chunk_prefill {
            Some(ChunkWork::new(
                &vk,
                e,
                hp.q_lora,
                qdim,
                kvdim,
                attdim,
                ff,
                hp.n_ff_exp,
                ne,
                k,
            )?)
        } else {
            None
        };
        let device_mla = if chunk_prefill
            && hp.indexer.is_none()
            && hp.n_head > 0
            && hp.nope > 0
            && hp.nope <= 128
            && hp.kv_lora > 0
            && hp.kv_lora <= 512
            && hp.rope > 0
            && hp.rope <= 64
            && hp.rope.is_multiple_of(2)
            && hp.kv_lora + hp.rope <= 576
            && hp.v_dim > 0
        {
            let w = hp.kv_lora + hp.rope;
            let cache_elems = max_ctx.saturating_mul(w).saturating_mul(hp.n_layer);
            let weight_elems = hp
                .n_head
                .saturating_mul(hp.kv_lora)
                .saturating_mul(hp.nope)
                .saturating_add(
                    hp.n_head
                        .saturating_mul(hp.v_dim)
                        .saturating_mul(hp.kv_lora),
                )
                .saturating_mul(hp.n_layer);
            let scratch_elems = CHUNK.saturating_mul(hp.n_head).saturating_mul(
                hp.kv_lora
                    .saturating_mul(2)
                    .saturating_add(hp.nope)
                    .saturating_add(hp.rope)
                    .saturating_add(max_ctx),
            );
            let total_bytes = cache_elems
                .saturating_add(weight_elems)
                .saturating_add(scratch_elems)
                .saturating_mul(4);
            if total_bytes <= (1usize << 30) {
                let pipes = MlaPipes {
                    cache_rows: mla_pipe(&vk, "ds2::cache_rows", 4, 24, None)?,
                    prepare_q: mla_pipe(&vk, "ds2::prepare_q", 4, 16, None)?,
                    absorb: mla_pipe(&vk, "ds2::absorb", 3, 16, Some(32))?,
                    expand: mla_pipe(&vk, "ds2::expand", 3, 16, Some(32))?,
                    score: mla_pipe(&vk, "ds2::attention_score", 4, 36, Some(32))?,
                    softmax: mla_pipe(&vk, "ds2::attention_softmax", 1, 12, Some(32))?,
                    value: mla_pipe(&vk, "ds2::attention_value", 4, 24, None)?,
                    value_merge: mla_pipe(&vk, "ds2::attention_value_merge", 2, 8, None)?,
                };
                let lw_all = host_attn
                    .as_ref()
                    .ok_or_else(|| err("host attention weights missing for device MLA"))?;
                let mut weights = Vec::with_capacity(hp.n_layer);
                for lw in lw_all {
                    let norm = vk.buffer((4 * hp.kv_lora) as u64)?;
                    vk.upload(&norm, &f32s(&lw.kv_a_norm))?;
                    let mut wk_vals = Vec::with_capacity(hp.n_head * hp.kv_lora * hp.nope);
                    let mut tmpn = vec![0f32; hp.nope];
                    for h in 0..hp.n_head {
                        match &lw.wk_b {
                            HostKeyB::Split(set) => {
                                let m = set.get(h);
                                for o in 0..hp.kv_lora {
                                    m.row_into(o, &mut tmpn);
                                    wk_vals.extend_from_slice(&tmpn);
                                }
                            }
                            HostKeyB::Legacy(v) => {
                                let at = h * hp.kv_lora * hp.nope;
                                wk_vals.extend_from_slice(&v[at..at + hp.kv_lora * hp.nope]);
                            }
                        }
                    }
                    let wk_b = vk.buffer((4 * wk_vals.len()) as u64)?;
                    vk.upload(&wk_b, &f32s(&wk_vals))?;
                    let mut wv_vals = Vec::with_capacity(hp.n_head * hp.v_dim * hp.kv_lora);
                    let mut tmpk = vec![0f32; hp.kv_lora];
                    for h in 0..hp.n_head {
                        let m = lw.wv_b.get(h);
                        for o in 0..hp.v_dim {
                            m.row_into(o, &mut tmpk);
                            wv_vals.extend_from_slice(&tmpk);
                        }
                    }
                    let wv_b = vk.buffer((4 * wv_vals.len()) as u64)?;
                    vk.upload(&wv_b, &f32s(&wv_vals))?;
                    weights.push(MlaDevW {
                        kv_a_norm: norm,
                        wk_b,
                        wv_b,
                    });
                }
                let mut caches = Vec::with_capacity(hp.n_layer);
                for _ in 0..hp.n_layer {
                    caches.push(vk.buffer((4 * max_ctx * w) as u64)?);
                }
                let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer((4 * n.max(1)) as u64) };
                let pairs = CHUNK * hp.n_head;
                Some(DeviceMla {
                    pipes,
                    weights,
                    caches,
                    qn: b(pairs * hp.nope)?,
                    qpe: b(pairs * hp.rope)?,
                    qa: b(pairs * hp.kv_lora)?,
                    lat: b(pairs * hp.kv_lora)?,
                    lat_part: b(32 * hp.n_head * hp.kv_lora)?,
                    scores: b(pairs * max_ctx)?,
                    rope_dev: b(CHUNK * hp.rope)?,
                    rope_host: vk.host_buffer_mapped((4 * CHUNK * hp.rope) as u64)?,
                    row_host: vk.host_readback_mapped((4 * hp.n_layer * w) as u64)?,
                    max_ctx,
                    nh: hp.n_head,
                    nope: hp.nope,
                    rp: hp.rope,
                    kd: hp.nope + hp.rope,
                    kl: hp.kv_lora,
                    vd: hp.v_dim,
                    w,
                })
            } else {
                None
            }
        } else {
            None
        };
        // the experts last: what they may take is what the rest has left
        let experts = if hp.n_expert > 0 {
            let (e, ff) = (hp.n_embd, hp.n_ff_exp);
            let tensors = (0..hp.n_layer)
                .map(|il| {
                    if il < hp.n_dense_lead {
                        LayerExperts(Vec::new())
                    } else {
                        LayerExperts::gate_up_down(il, e, ff)
                    }
                })
                .collect();
            let experts = Experts::new(
                set,
                |set, t, expert| {
                    prepare_checked(set, t, expert, "deepseek2", |ty| DsRole::Matrix.allowed(ty))
                },
                hp.n_expert,
                tensors,
                expert_budget,
            )?;
            experts.fill_all(&vk, set)?;
            Some(experts)
        } else {
            None
        };
        let state = model.new_state();
        Ok(Self {
            experts,
            set,
            table_generation: None,
            model,
            state,
            id,
            layers,
            host_attn,
            attn_scratch: AttnScratch::default(),
            attn_scale,
            rope_scaling,
            pipes,
            work,
            scratch,
            scratch2,
            expert_ids,
            chunk_prefill,
            chunk_work,
            device_mla,
            dev_cache_pos: 0,
            output_norm,
            output,
            host_io,
            head_in,
            head_normed,
            head_scratch,
            logits,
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

    /// Number of transformer layers.
    #[must_use]
    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// Routed experts per layer (`0` when every layer is dense).
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Tokens one batched prefill piece takes.
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        if self.chunk_prefill { CHUNK } else { 1 }
    }

    /// KV bytes the sequence holds at its current position (f32 host latent rows, including any indexer key).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let width = self.model.cache_row_width();
        self.pos * width * 4 * self.layers.len()
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let width = self.model.cache_row_width();
        1024 + self.pos * 4 + 8 * self.pos * width * self.layers.len()
    }

    /// What [`crate::ExpertTier`] works on.
    pub(crate) fn pooled_parts(&self) -> Option<(&Vulkan, &GgufSet, &Experts)> {
        self.experts.as_ref().map(|x| (&self.vk, self.set, x))
    }

    /// Whether the shader-routed paths may run: every expert is resident. Refills the address table when the pool has
    /// changed, since an address of a dropped expert points at freed memory.
    fn shader_routing_ready(&mut self) -> Result<bool, VkError> {
        let (Some(experts), Some(ids)) = (&self.experts, &self.expert_ids) else {
            // a dense model has nothing to route
            return Ok(self.experts.is_none());
        };
        let pool = experts.pool();
        if !pool.is_full() {
            return Ok(false);
        }
        if self.table_generation != Some(pool.generation()) {
            let ne = pool.n_expert();
            let mut table = Vec::with_capacity(self.layers.len() * ne * 3 * 8);
            for il in 0..self.layers.len() {
                for id in 0..ne {
                    match pool.get(il, id) {
                        Some(w) => {
                            for m in &w.mats {
                                let addr = m.buf.device_address();
                                if addr == 0 {
                                    return Ok(false);
                                }
                                table.extend_from_slice(&addr.to_le_bytes());
                            }
                        }
                        None => table.resize(table.len() + 3 * 8, 0),
                    }
                }
            }
            self.vk.upload(&ids.table, &table)?;
            self.table_generation = Some(pool.generation());
        }
        Ok(true)
    }

    /// Starts a new sequence.
    ///
    /// # Errors
    /// [`VkError`] when the device is unavailable.
    pub fn reset(&mut self) -> Result<(), VkError> {
        self.state = self.model.new_state();
        self.dev_cache_pos = 0;
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        validate_tokens(tokens, self.model.hp.n_vocab, self.pos, self.max_ctx)
    }

    fn mv(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &Mat,
        x: &Buffer,
        y: Bind<'_>,
    ) -> Result<(), VkError> {
        matvec_rows(dev, &self.scratch, rec, m, Bind::all(x), y, 1)
    }

    /// A single-row matvec that reuses the quantised activation in `scratch` (or `scratch2`) while the input buffer and
    /// format stay the same as the previous call recorded in `qfmt`; F32 matrices bypass the cache.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, matrix, input, output, format cache and scratch slot are all in scope"
    )]
    fn mv_pre(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &Mat,
        x: &Buffer,
        y: Bind<'_>,
        qfmt: &mut Option<u8>,
        second: bool,
    ) -> Result<(), VkError> {
        let scratch = if second {
            &self.scratch2
        } else {
            &self.scratch
        };
        if let Some(f) = act_fmt_code(m) {
            if *qfmt != Some(f) {
                quantize_act_for(dev, scratch, rec, Bind::all(x), m.cols, 1, f)?;
                *qfmt = Some(f);
            }
            matvec_rows_prepared(dev, scratch, rec, m, y)
        } else {
            matvec_rows(dev, scratch, rec, m, Bind::all(x), y, 1)
        }
    }

    fn add(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        a: &Buffer,
        b: &Buffer,
        out: &Buffer,
    ) -> Result<(), VkError> {
        self.add_n(dev, rec, self.model.hp.n_embd, a, b, out)
    }

    fn add_n(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        n: usize,
        a: &Buffer,
        b: &Buffer,
        out: &Buffer,
    ) -> Result<(), VkError> {
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[Bind::all(a), Bind::all(b), Bind::all(out)],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn submit(&self, rec: &mut Recorder) -> Result<(), VkError> {
        self.vk.finish(rec).and_then(|()| self.vk.submit(rec))
    }

    fn read_rd(&self, off: usize, n: usize) -> Result<Vec<f32>, VkError> {
        let raw = self.host_io.rd.read(off, 4 * n)?;
        Ok(bytes_f32(&raw))
    }

    /// Records the norm, query (low-rank or plain), indexer and latent projections of layer `il` from `x_in`.
    fn record_projections(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        x_in: &Buffer,
        readback: bool,
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let e = hp.n_embd;
        let layer = &self.layers[il];
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            x_in,
            &layer.attn_norm,
            &self.work.norm,
            e,
            1,
            hp.eps,
        )?;
        // The norm-fed projections share one quantised copy of `norm`; the low-rank query's normed intermediate uses
        // its own cache once the norm consumers are done.
        let mut qn = None;
        match &layer.query {
            QueryW::Plain(wq) => self.mv_pre(
                dev,
                rec,
                wq,
                &self.work.norm,
                Bind::all(&self.work.q),
                &mut qn,
                false,
            )?,
            QueryW::Lora { a, .. } => self.mv_pre(
                dev,
                rec,
                a,
                &self.work.norm,
                Bind::all(&self.work.a),
                &mut qn,
                false,
            )?,
        }
        if let Some(ixl) = &layer.indexer {
            self.mv_pre(
                dev,
                rec,
                &ixl.k,
                &self.work.norm,
                Bind::all(&self.work.ik_raw),
                &mut qn,
                false,
            )?;
            self.mv_pre(
                dev,
                rec,
                &ixl.proj,
                &self.work.norm,
                Bind::all(&self.work.iw),
                &mut qn,
                false,
            )?;
        }
        self.mv_pre(
            dev,
            rec,
            &layer.wkv_a,
            &self.work.norm,
            Bind::all(&self.work.kv),
            &mut qn,
            false,
        )?;
        if let QueryW::Lora { norm, b, .. } = &layer.query {
            rmsnorm(
                dev.vk,
                rec,
                &dev.pipes.rmsnorm,
                &self.work.a,
                norm,
                &self.work.an,
                hp.q_lora,
                1,
                hp.eps,
            )?;
            let mut qa = None;
            self.mv_pre(
                dev,
                rec,
                b,
                &self.work.an,
                Bind::all(&self.work.q),
                &mut qa,
                false,
            )?;
            if let Some(ixl) = &layer.indexer {
                self.mv_pre(
                    dev,
                    rec,
                    &ixl.q_b,
                    &self.work.an,
                    Bind::all(&self.work.iq),
                    &mut qa,
                    false,
                )?;
            }
        }
        if readback {
            self.record_proj_readback(dev, rec, il);
        }
        Ok(())
    }

    /// Copies layer `il`'s projections into the mapped readback buffer at the end of the command buffer.
    fn record_proj_readback(&self, dev: &Dev, rec: &mut Recorder, il: usize) {
        let hp = &self.model.hp;
        let qdim = hp.n_head * (hp.nope + hp.rope);
        let kvdim = hp.kv_lora + hp.rope;
        let io = &self.host_io;
        let rd = io.rd.buffer();
        dev.vk.barrier(rec);
        let n = (4 * qdim) as u64;
        dev.vk.copy_range(
            rec,
            Bind::all(&self.work.q),
            Bind::range(rd, io.q_off as u64, n),
            n,
        );
        let n = (4 * kvdim) as u64;
        dev.vk.copy_range(
            rec,
            Bind::all(&self.work.kv),
            Bind::range(rd, io.kv_off as u64, n),
            n,
        );
        if let (Some(ixh), Some(_)) = (hp.indexer, &self.layers[il].indexer) {
            let n = (4 * ixh.n_head * ixh.head_dim) as u64;
            dev.vk.copy_range(
                rec,
                Bind::all(&self.work.iq),
                Bind::range(rd, io.iq_off as u64, n),
                n,
            );
            let n = (4 * ixh.head_dim) as u64;
            dev.vk.copy_range(
                rec,
                Bind::all(&self.work.ik_raw),
                Bind::range(rd, io.ik_off as u64, n),
                n,
            );
            let n = (4 * ixh.n_head) as u64;
            dev.vk.copy_range(
                rec,
                Bind::all(&self.work.iw),
                Bind::range(rd, io.iw_off as u64, n),
                n,
            );
        }
    }

    /// Records the output norm and vocab head on `x_in`, copying the logits into the mapped readback buffer.
    fn record_head(&self, dev: &Dev, rec: &mut Recorder, x_in: &Buffer) -> Result<(), VkError> {
        let hp = &self.model.hp;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            x_in,
            &self.output_norm,
            &self.head_normed,
            hp.n_embd,
            1,
            hp.eps,
        )?;
        matvec_rows(
            dev,
            &self.head_scratch,
            rec,
            &self.output,
            Bind::all(&self.head_normed),
            Bind::all(&self.logits),
            1,
        )?;
        let n = (4 * hp.n_vocab) as u64;
        dev.vk.barrier(rec);
        dev.vk.copy_range(
            rec,
            Bind::all(&self.logits),
            Bind::range(self.host_io.rd.buffer(), self.host_io.log_off as u64, n),
            n,
        );
        Ok(())
    }

    /// Dispatches one device-id indexed expert matrix for all selected slots; the selected expert ids and its address
    /// come from device buffers. The activation is quantised on demand and reused while its format matches.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, matrix, base index, activation, ids, address table and output are all in scope"
    )]
    fn expert_ids_mv(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        mat: &Mat,
        base_index: usize,
        per_slot: bool,
        x: Bind<'_>,
        cols: usize,
        rows: usize,
        ids: Bind<'_>,
        table: &Buffer,
        y: Bind<'_>,
        qfmt: &mut Option<u8>,
    ) -> Result<(), VkError> {
        let f = act_fmt_code(mat)
            .ok_or_else(|| err("device-id expert matrix has no quantised activation"))?;
        if *qfmt != Some(f) {
            quantize_act_for(dev, &self.scratch, rec, x, cols, rows, f)?;
            *qfmt = Some(f);
        }
        let k = self.model.hp.n_expert_used as u32;
        let grid = [(mat.rows as u32).div_ceil(8).max(1), k, 1];
        match mat.kind {
            WKind::Q8_0 => {
                let pipe = dev
                    .pipes
                    .q8_ids
                    .as_ref()
                    .ok_or_else(|| err("matvec_q8_0_ids pipeline missing"))?;
                d(
                    dev.vk,
                    rec,
                    pipe,
                    &[
                        ids,
                        Bind::all(table),
                        Bind::all(&self.scratch.q),
                        Bind::all(&self.scratch.d),
                        y,
                    ],
                    &pc(&[
                        mat.rows as u32,
                        (mat.cols / 32) as u32,
                        base_index as u32,
                        u32::from(per_slot),
                    ]),
                    grid,
                )
            }
            WKind::Quant(kind) => {
                let pipe = dev
                    .pipes
                    .kquant_ids
                    .as_ref()
                    .ok_or_else(|| err("kquant_matvec_ids pipeline missing"))?;
                let kind = kind | if per_slot { 0x100 } else { 0 };
                d(
                    dev.vk,
                    rec,
                    pipe,
                    &[
                        ids,
                        Bind::all(table),
                        Bind::all(&self.scratch.q),
                        Bind::all(&self.scratch.d),
                        y,
                        Bind::all(&dev.pipes.kvt),
                    ],
                    &pc(&[mat.rows as u32, mat.cols as u32, kind, base_index as u32]),
                    grid,
                )
            }
            WKind::F32 => Err(err("F32 expert matrix has no device-id kernel")),
        }
    }

    /// Dispatches one row-batched device-id indexed expert matrix for a prompt chunk: `y[g * rows + r]` for
    /// `g = token * k + slot`, reading the expert id from `ids[g]` and the activation blocks of token `g / k`
    /// (`per_slot = 0`) or row g (`per_slot = 1`).
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, matrix, base index, activation, ids, address table and output are all in scope"
    )]
    fn expert_ids_rows_mv(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        mat: &Mat,
        base_index: usize,
        per_slot: bool,
        x: &Buffer,
        cols: usize,
        rows: usize,
        ids: &Buffer,
        table: &Buffer,
        y: Bind<'_>,
        t: usize,
        k: usize,
        qfmt: &mut Option<u8>,
    ) -> Result<(), VkError> {
        let f = act_fmt_code(mat)
            .ok_or_else(|| err("device-id expert matrix has no quantised activation"))?;
        if *qfmt != Some(f) {
            quantize_act_for(dev, &self.scratch, rec, Bind::all(x), cols, rows, f)?;
            *qfmt = Some(f);
        }
        let gy = (t * k) as u32;
        let grid = [gy, (mat.rows as u32).div_ceil(8).max(1), 1];
        match mat.kind {
            WKind::Q8_0 => {
                let pipe = dev
                    .pipes
                    .q8_ids_rows
                    .as_ref()
                    .ok_or_else(|| err("matvec_q8_0_rows_ids pipeline missing"))?;
                d(
                    dev.vk,
                    rec,
                    pipe,
                    &[
                        Bind::all(ids),
                        Bind::all(table),
                        Bind::all(&self.scratch.q),
                        Bind::all(&self.scratch.d),
                        y,
                    ],
                    &pc(&[
                        mat.rows as u32,
                        (mat.cols / 32) as u32,
                        base_index as u32,
                        u32::from(per_slot),
                        k as u32,
                    ]),
                    grid,
                )
            }
            WKind::Quant(kind) => {
                let pipe = dev
                    .pipes
                    .kquant_ids_rows
                    .as_ref()
                    .ok_or_else(|| err("kquant_matvec_rows_ids pipeline missing"))?;
                let kind = kind | if per_slot { 0x100 } else { 0 };
                d(
                    dev.vk,
                    rec,
                    pipe,
                    &[
                        Bind::all(ids),
                        Bind::all(table),
                        Bind::all(&self.scratch.q),
                        Bind::all(&self.scratch.d),
                        y,
                        Bind::all(&dev.pipes.kvt),
                    ],
                    &pc(&[
                        mat.rows as u32,
                        mat.cols as u32,
                        kind,
                        base_index as u32,
                        k as u32,
                    ]),
                    grid,
                )
            }
            WKind::F32 => Err(err("F32 expert matrix has no device-id kernel")),
        }
    }

    /// Records the device-routed MoE layer: route kernel, all selected experts in three indexed matvecs, shared expert,
    /// combine and residual (plus the next layer's projections or the head).
    fn record_moe_device(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        x_out: &Buffer,
        want_logits: bool,
        readback: bool,
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let e = hp.n_embd;
        let k = hp.n_expert_used;
        let ff = hp.n_ff_exp;
        let layer = &self.layers[il];
        let FfnW::Moe { shared, .. } = &layer.ffn else {
            return Err(err("device-routed FFN on a dense layer"));
        };
        let pool = self
            .experts
            .as_ref()
            .ok_or_else(|| err("MoE layer without experts"))?
            .pool();
        let first = pool
            .get(il, 0)
            .ok_or_else(|| err("shader routing needs every expert resident"))?;
        let eid = self
            .expert_ids
            .as_ref()
            .ok_or_else(|| err("device expert address table missing"))?;
        let route = dev
            .pipes
            .route_ds2
            .as_ref()
            .ok_or_else(|| err("route_ds2 pipeline missing"))?;
        let sigmoid = u32::from(matches!(hp.gating, Gating::Sigmoid));
        d(
            dev.vk,
            rec,
            route,
            &[
                Bind::all(&self.work.router_logits),
                Bind::all(&layer.select_bias),
                Bind::all(&self.work.route_probs),
                Bind::all(&self.work.route_scores),
                Bind::all(&self.work.route_ids),
                Bind::all(&self.work.wts),
            ],
            &pc(&[
                hp.n_expert as u32,
                k as u32,
                sigmoid,
                hp.n_expert_groups as u32,
                hp.n_group_used as u32,
                u32::from(hp.expert_weights_norm),
                hp.expert_weights_scale.to_bits(),
                0,
            ]),
            [1, 1, 1],
        )?;
        let base = il * hp.n_expert * 3;
        let mut qn = None;
        self.expert_ids_mv(
            dev,
            rec,
            &first.mats[0],
            base,
            false,
            Bind::all(&self.work.norm2),
            e,
            1,
            Bind::all(&self.work.route_ids),
            &eid.table,
            Bind::all(&self.work.g),
            &mut qn,
        )?;
        self.expert_ids_mv(
            dev,
            rec,
            &first.mats[1],
            base + 1,
            false,
            Bind::all(&self.work.norm2),
            e,
            1,
            Bind::all(&self.work.route_ids),
            &eid.table,
            Bind::all(&self.work.u),
            &mut qn,
        )?;
        silu_mul_flat(dev, rec, &self.work.g, &self.work.u, &self.work.act, k * ff)?;
        let mut qd = None;
        self.expert_ids_mv(
            dev,
            rec,
            &first.mats[2],
            base + 2,
            true,
            Bind::all(&self.work.act),
            ff,
            k,
            Bind::all(&self.work.route_ids),
            &eid.table,
            Bind::all(&self.work.down_all),
            &mut qd,
        )?;
        let shared_w = ff * hp.n_expert_shared;
        let mut qs = None;
        self.mv_pre(
            dev,
            rec,
            &shared.gate,
            &self.work.norm2,
            Bind::all(&self.work.g),
            &mut qs,
            false,
        )?;
        self.mv_pre(
            dev,
            rec,
            &shared.up,
            &self.work.norm2,
            Bind::all(&self.work.u),
            &mut qs,
            false,
        )?;
        silu_mul_flat(
            dev,
            rec,
            &self.work.g,
            &self.work.u,
            &self.work.act,
            shared_w,
        )?;
        let mut qa = None;
        self.mv_pre(
            dev,
            rec,
            &shared.down,
            &self.work.act,
            Bind::all(&self.work.sh),
            &mut qa,
            true,
        )?;
        let combine = dev
            .pipes
            .moe_combine_t
            .as_ref()
            .ok_or_else(|| err("moe_combine_t pipeline missing"))?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&self.work.zero),
                Bind::all(&self.work.down_all),
                Bind::all(&self.work.wts),
                Bind::all(&self.work.zero),
                Bind::all(&self.work.zero),
                Bind::all(&self.work.ffn),
            ],
            &pc(&[e as u32, k as u32, 0, 0, 1, 0, 0, 0]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )?;
        self.add(dev, rec, &self.work.ffn, &self.work.sh, &self.work.mixed)?;
        self.add(dev, rec, &self.work.residual, &self.work.mixed, x_out)?;
        self.record_tail(dev, rec, il, x_out, want_logits, readback)
    }

    /// Records the batched projections (query, latent key/value) of layer `il` for `t` token rows; copies them to the
    /// mapped readback region when `readback` is set.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, layer, input/rows/chunk buffers and readback flag are in scope"
    )]
    fn record_projections_batch(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        x_in: &Buffer,
        t: usize,
        cw: &ChunkWork,
        readback: bool,
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let e = hp.n_embd;
        let layer = &self.layers[il];
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            x_in,
            &layer.attn_norm,
            &cw.norm,
            e,
            t,
            hp.eps,
        )?;
        match &layer.query {
            QueryW::Plain(wq) => matvec_rows(
                dev,
                &self.scratch,
                rec,
                wq,
                Bind::all(&cw.norm),
                Bind::all(&cw.q),
                t,
            )?,
            QueryW::Lora { a, norm, b } => {
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    a,
                    Bind::all(&cw.norm),
                    Bind::all(&cw.a),
                    t,
                )?;
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &cw.a,
                    norm,
                    &cw.an,
                    hp.q_lora,
                    t,
                    hp.eps,
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    b,
                    Bind::all(&cw.an),
                    Bind::all(&cw.q),
                    t,
                )?;
            }
        }
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &layer.wkv_a,
            Bind::all(&cw.norm),
            Bind::all(&cw.kv),
            t,
        )?;
        if readback {
            let io = &self.host_io;
            let rd = io.rd.buffer();
            dev.vk.barrier(rec);
            let qdim = hp.n_head * (hp.nope + hp.rope);
            let n = (4 * qdim * t) as u64;
            dev.vk.copy_range(
                rec,
                Bind::all(&cw.q),
                Bind::range(rd, io.q_off as u64, n),
                n,
            );
            let kvdim = hp.kv_lora + hp.rope;
            let n = (4 * kvdim * t) as u64;
            dev.vk.copy_range(
                rec,
                Bind::all(&cw.kv),
                Bind::range(rd, io.kv_off as u64, n),
                n,
            );
        }
        Ok(())
    }

    /// Records the device MLA attention of one layer for a prompt chunk of `t` tokens at `pos0`: cache rows, query
    /// preparation, per-head absorption, score/softmax/latent-value attention and per-head value expansion into
    /// `cw.att` (`[t][n_head * v_dim]`).
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, layer, chunk size/position and chunk buffers are all in scope"
    )]
    fn record_mla_attention(
        &self,
        rec: &mut Recorder,
        il: usize,
        t: usize,
        pos0: usize,
        q_in: &Buffer,
        kv_in: &Buffer,
        att_out: &Buffer,
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let ml = self
            .device_mla
            .as_ref()
            .ok_or_else(|| err("device MLA state missing"))?;
        let wgt = &ml.weights[il];
        let cache = &ml.caches[il];
        let w = ml.w as u32;
        let pairs = (t * ml.nh) as u32;
        let eps = hp.eps.to_bits();
        d(
            &self.vk,
            rec,
            &ml.pipes.cache_rows,
            &[
                Bind::all(kv_in),
                Bind::all(&wgt.kv_a_norm),
                Bind::all(&ml.rope_dev),
                Bind::all(cache),
            ],
            &pc(&[
                ml.kl as u32,
                ml.rp as u32,
                (ml.kl + ml.rp) as u32,
                w,
                pos0 as u32,
                eps,
            ]),
            [t as u32, 1, 1],
        )?;
        d(
            &self.vk,
            rec,
            &ml.pipes.prepare_q,
            &[
                Bind::all(q_in),
                Bind::all(&ml.rope_dev),
                Bind::all(&ml.qn),
                Bind::all(&ml.qpe),
            ],
            &pc(&[ml.nh as u32, ml.nope as u32, ml.rp as u32, ml.kd as u32]),
            [pairs, 1, 1],
        )?;
        d(
            &self.vk,
            rec,
            &ml.pipes.absorb,
            &[Bind::all(&ml.qn), Bind::all(&wgt.wk_b), Bind::all(&ml.qa)],
            &pc(&[ml.nh as u32, ml.nope as u32, ml.kl as u32, t as u32]),
            [(ml.kl as u32).div_ceil(8).max(1), ml.nh as u32, 1],
        )?;
        let split_cells = if t == 1 {
            ((pos0 + 1).div_ceil(64)).clamp(1, 32) as u32
        } else {
            1
        };
        d(
            &self.vk,
            rec,
            &ml.pipes.score,
            &[
                Bind::all(&ml.qa),
                Bind::all(&ml.qpe),
                Bind::all(cache),
                Bind::all(&ml.scores),
            ],
            &pc(&[
                ml.nh as u32,
                ml.kl as u32,
                ml.rp as u32,
                w,
                t as u32,
                pos0 as u32,
                ml.max_ctx as u32,
                self.attn_scale.to_bits(),
                split_cells,
            ]),
            [pairs, split_cells, 1],
        )?;
        d(
            &self.vk,
            rec,
            &ml.pipes.softmax,
            &[Bind::all(&ml.scores)],
            &pc(&[ml.nh as u32, pos0 as u32, ml.max_ctx as u32]),
            [pairs, 1, 1],
        )?;
        let n_splits = if t == 1 {
            ((pos0 + 1).div_ceil(64)).clamp(1, 32) as u32
        } else {
            1
        };
        d(
            &self.vk,
            rec,
            &ml.pipes.value,
            &[
                Bind::all(&ml.scores),
                Bind::all(cache),
                Bind::all(&ml.lat),
                Bind::all(&ml.lat_part),
            ],
            &pc(&[
                ml.nh as u32,
                ml.kl as u32,
                w,
                pos0 as u32,
                ml.max_ctx as u32,
                n_splits,
            ]),
            [(ml.kl as u32).div_ceil(256).max(1), pairs, n_splits],
        )?;
        if n_splits > 1 {
            d(
                &self.vk,
                rec,
                &ml.pipes.value_merge,
                &[Bind::all(&ml.lat_part), Bind::all(&ml.lat)],
                &pc(&[ml.kl as u32, n_splits]),
                [(ml.kl as u32).div_ceil(256).max(1), pairs, 1],
            )?;
        }
        d(
            &self.vk,
            rec,
            &ml.pipes.expand,
            &[Bind::all(&ml.lat), Bind::all(&wgt.wv_b), Bind::all(att_out)],
            &pc(&[ml.nh as u32, ml.kl as u32, ml.vd as u32, t as u32]),
            [(ml.vd as u32).div_ceil(8).max(1), ml.nh as u32, 1],
        )
    }

    /// Records the next layer's batched projections (or the head on the last row) after a chunk tail.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, layer, residual buffer, chunk rows/scratch and logits flag are all in scope"
    )]
    fn record_tail_chunk(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        x_out: &Buffer,
        t: usize,
        cw: &ChunkWork,
        want_logits: bool,
        readback: bool,
    ) -> Result<(), VkError> {
        if il + 1 < self.layers.len() {
            dev.vk.barrier(rec);
            self.record_projections_batch(dev, rec, il + 1, x_out, t, cw, readback)?;
        } else if want_logits {
            let e = self.model.hp.n_embd;
            let off = ((t - 1) * e * 4) as u64;
            let n = (4 * e) as u64;
            dev.vk.barrier(rec);
            dev.vk
                .copy_range(rec, Bind::range(x_out, off, n), Bind::all(&self.head_in), n);
            dev.vk.barrier(rec);
            self.record_head(dev, rec, &self.head_in)?;
        }
        Ok(())
    }

    /// Records the post-attention half of one chunk layer: `wo`, residual/norm, dense or routed/shared FFN, residual,
    /// then the next layer's batched projections (or the head/logits copy when `want_logits`). `readback` controls
    /// whether the next layer's projections are also copied to the host readback buffer (host-attention fallback).
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, layer, input/output scratch, chunk buffers, logits and readback flags are in scope"
    )]
    fn record_ffn_chunk(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        x_in: &Buffer,
        x_out: &Buffer,
        t: usize,
        cw: &ChunkWork,
        want_logits: bool,
        readback: bool,
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let e = hp.n_embd;
        let layer = &self.layers[il];
        matvec_rows(
            dev,
            &self.scratch,
            rec,
            &layer.wo,
            Bind::all(&cw.att),
            Bind::all(&cw.mixed),
            t,
        )?;
        self.add_n(dev, rec, e * t, x_in, &cw.mixed, &cw.residual)?;
        rmsnorm(
            &self.vk,
            rec,
            &dev.pipes.rmsnorm,
            &cw.residual,
            &layer.ffn_norm,
            &cw.norm2,
            e,
            t,
            hp.eps,
        )?;
        match &layer.ffn {
            FfnW::Dense(dw) => {
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &dw.gate,
                    Bind::all(&cw.norm2),
                    Bind::all(&cw.g),
                    t,
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &dw.up,
                    Bind::all(&cw.norm2),
                    Bind::all(&cw.u),
                    t,
                )?;
                silu_mul_flat(dev, rec, &cw.g, &cw.u, &cw.act, t * hp.n_ff)?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &dw.down,
                    Bind::all(&cw.act),
                    Bind::all(&cw.ffn),
                    t,
                )?;
                self.add_n(dev, rec, e * t, &cw.residual, &cw.ffn, x_out)?;
                self.record_tail_chunk(dev, rec, il, x_out, t, cw, want_logits, readback)?;
            }
            FfnW::Moe { router, shared } => {
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    router,
                    Bind::all(&cw.norm2),
                    Bind::all(&cw.router_logits),
                    t,
                )?;
                let route = dev
                    .pipes
                    .route_ds2
                    .as_ref()
                    .ok_or_else(|| err("route_ds2 pipeline missing"))?;
                let sigmoid = u32::from(matches!(hp.gating, Gating::Sigmoid));
                d(
                    &self.vk,
                    rec,
                    route,
                    &[
                        Bind::all(&cw.router_logits),
                        Bind::all(&layer.select_bias),
                        Bind::all(&cw.route_probs),
                        Bind::all(&cw.route_scores),
                        Bind::all(&cw.route_ids),
                        Bind::all(&cw.route_wts),
                    ],
                    &pc(&[
                        hp.n_expert as u32,
                        hp.n_expert_used as u32,
                        sigmoid,
                        hp.n_expert_groups as u32,
                        hp.n_group_used as u32,
                        u32::from(hp.expert_weights_norm),
                        hp.expert_weights_scale.to_bits(),
                        0,
                    ]),
                    [t as u32, 1, 1],
                )?;
                let k = hp.n_expert_used;
                let ff = hp.n_ff_exp;
                let shared_w = ff * hp.n_expert_shared;
                let pool = self
                    .experts
                    .as_ref()
                    .ok_or_else(|| err("MoE layer without experts"))?
                    .pool();
                let first = pool
                    .get(il, 0)
                    .ok_or_else(|| err("shader routing needs every expert resident"))?;
                let eid = self
                    .expert_ids
                    .as_ref()
                    .ok_or_else(|| err("device expert address table missing"))?;
                let base = il * hp.n_expert * 3;
                let mut qn = None;
                self.expert_ids_rows_mv(
                    dev,
                    rec,
                    &first.mats[0],
                    base,
                    false,
                    &cw.norm2,
                    e,
                    t,
                    &cw.route_ids,
                    &eid.table,
                    Bind::all(&cw.g),
                    t,
                    k,
                    &mut qn,
                )?;
                self.expert_ids_rows_mv(
                    dev,
                    rec,
                    &first.mats[1],
                    base + 1,
                    false,
                    &cw.norm2,
                    e,
                    t,
                    &cw.route_ids,
                    &eid.table,
                    Bind::all(&cw.u),
                    t,
                    k,
                    &mut qn,
                )?;
                silu_mul_flat(dev, rec, &cw.g, &cw.u, &cw.act, t * k * ff)?;
                let mut qd = None;
                self.expert_ids_rows_mv(
                    dev,
                    rec,
                    &first.mats[2],
                    base + 2,
                    true,
                    &cw.act,
                    ff,
                    t * k,
                    &cw.route_ids,
                    &eid.table,
                    Bind::all(&cw.down_all),
                    t,
                    k,
                    &mut qd,
                )?;
                let combine = dev
                    .pipes
                    .moe_combine_t
                    .as_ref()
                    .ok_or_else(|| err("moe_combine_t pipeline missing"))?;
                d(
                    &self.vk,
                    rec,
                    combine,
                    &[
                        Bind::all(&self.work.zero),
                        Bind::all(&cw.down_all),
                        Bind::all(&cw.route_wts),
                        Bind::all(&self.work.zero),
                        Bind::all(&self.work.zero),
                        Bind::all(&cw.ffn),
                    ],
                    &pc(&[e as u32, k as u32, 0, 0, t as u32, 0, 0, 0]),
                    [(e as u32).div_ceil(64).max(1), t as u32, 1],
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &shared.gate,
                    Bind::all(&cw.norm2),
                    Bind::all(&cw.g),
                    t,
                )?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &shared.up,
                    Bind::all(&cw.norm2),
                    Bind::all(&cw.u),
                    t,
                )?;
                silu_mul_flat(dev, rec, &cw.g, &cw.u, &cw.act, t * shared_w)?;
                matvec_rows(
                    dev,
                    &self.scratch,
                    rec,
                    &shared.down,
                    Bind::all(&cw.act),
                    Bind::all(&cw.sh),
                    t,
                )?;
                self.add_n(dev, rec, e * t, &cw.ffn, &cw.sh, &cw.mixed)?;
                self.add_n(dev, rec, e * t, &cw.residual, &cw.mixed, x_out)?;
                self.record_tail_chunk(dev, rec, il, x_out, t, cw, want_logits, readback)?;
            }
        }
        Ok(())
    }

    /// Runs a prompt chunk of at most [`CHUNK`] tokens. The device-MLA path records the whole chunk (all layers plus the
    /// final logits copy) in one command buffer and keeps query/latent facts on the device; the host-attention fallback
    /// reads the projections back after the initial submission, runs the exact CPU core per layer, and records each
    /// layer's FFN/next projections in its own submission.
    fn prefill_chunk(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<f32>, VkError> {
        let hp = self.model.hp.clone();
        let e = hp.n_embd;
        let t = tokens.len();
        let pos = self.pos;
        let mut emb = Vec::with_capacity(t * e);
        for &token in tokens {
            let row = self
                .model
                .embed(token)
                .map_err(|es| err(format!("embed: {es}")))?;
            emb.extend_from_slice(&row);
        }
        self.host_io.x.write(0, &f32s(&emb))?;
        let cw = self
            .chunk_work
            .as_ref()
            .ok_or_else(|| err("chunk buffers missing"))?;
        let qdim = hp.n_head * (hp.nope + hp.rope);
        let kvdim = hp.kv_lora + hp.rope;
        let attdim = hp.n_head * hp.v_dim;
        let use_dev = self.device_mla.is_some();
        if use_dev {
            let mut table = Vec::with_capacity(t * hp.rope / 2 * 2);
            for i in 0..t {
                for (c, s) in rope_pair_cos_sin(hp.rope, (pos + i) as u32, &self.rope_scaling, None)
                {
                    table.extend_from_slice(&[c, s]);
                }
            }
            let ml = self
                .device_mla
                .as_mut()
                .ok_or_else(|| err("device MLA state missing"))?;
            ml.rope_host.write(0, &f32s(&table))?;
        }
        if use_dev {
            // Single command buffer for the whole chunk: copy input/rope table, layer 0 projections, then per layer
            // device MLA attention + FFN + next layer's projections (head/logits copy on the last layer).
            let mut rec = self.vk.record()?;
            let res = (|| -> Result<(), VkError> {
                let dev = Dev {
                    vk: &self.vk,
                    pipes: &self.pipes,
                };
                self.vk.barrier(&mut rec);
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(self.host_io.x.buffer()),
                    Bind::all(&cw.x),
                    (4 * e * t) as u64,
                );
                let ml = self
                    .device_mla
                    .as_ref()
                    .ok_or_else(|| err("device MLA state missing"))?;
                self.vk.barrier(&mut rec);
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(ml.rope_host.buffer()),
                    Bind::all(&ml.rope_dev),
                    (4 * t * hp.rope) as u64,
                );
                self.vk.barrier(&mut rec);
                self.record_projections_batch(&dev, &mut rec, 0, &cw.x, t, cw, false)?;
                let mut use_x = true;
                for il in 0..self.layers.len() {
                    let x_in: &Buffer = if use_x { &cw.x } else { &cw.next };
                    let x_out: &Buffer = if use_x { &cw.next } else { &cw.x };
                    self.record_mla_attention(&mut rec, il, t, pos, &cw.q, &cw.kv, &cw.att)?;
                    self.record_ffn_chunk(
                        &dev,
                        &mut rec,
                        il,
                        x_in,
                        x_out,
                        t,
                        cw,
                        want_logits,
                        false,
                    )?;
                    use_x = !use_x;
                }
                Ok(())
            })();
            let sub = res.and_then(|()| self.submit(&mut rec));
            self.submit_failed(rec, sub)?;
        } else {
            // Initial submission: embedding copy and layer 0's batched projections.
            let mut rec = self.vk.record()?;
            let res = (|| -> Result<(), VkError> {
                let dev = Dev {
                    vk: &self.vk,
                    pipes: &self.pipes,
                };
                self.vk.barrier(&mut rec);
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(self.host_io.x.buffer()),
                    Bind::all(&cw.x),
                    (4 * e * t) as u64,
                );
                self.vk.barrier(&mut rec);
                self.record_projections_batch(&dev, &mut rec, 0, &cw.x, t, cw, true)?;
                Ok(())
            })();
            let sub = res.and_then(|()| self.submit(&mut rec));
            self.submit_failed(rec, sub)?;
            let mut use_x = true;
            for il in 0..self.layers.len() {
                let x_in: &Buffer = if use_x { &cw.x } else { &cw.next };
                let x_out: &Buffer = if use_x { &cw.next } else { &cw.x };
                let weights = self
                    .host_attn
                    .as_ref()
                    .ok_or_else(|| err("host attention weights missing"))?;
                let mut qs = Vec::with_capacity(t);
                let mut kvs = Vec::with_capacity(t);
                for i in 0..t {
                    let qraw = self
                        .host_io
                        .rd
                        .read(self.host_io.q_off + i * qdim * 4, qdim * 4)?;
                    let kvraw = self
                        .host_io
                        .rd
                        .read(self.host_io.kv_off + i * kvdim * 4, kvdim * 4)?;
                    qs.push(bytes_f32(&qraw));
                    kvs.push(bytes_f32(&kvraw));
                }
                let att_all = attend_chunk_local(
                    &mut self.state,
                    &weights[il],
                    &mut self.attn_scratch,
                    &hp,
                    self.attn_scale,
                    &self.rope_scaling,
                    il,
                    pos as u32,
                    &mut qs,
                    &mut kvs,
                )?;
                self.host_io.att.write(0, &f32s(&att_all))?;
                let mut rec = self.vk.record()?;
                let res = (|| -> Result<(), VkError> {
                    let dev = Dev {
                        vk: &self.vk,
                        pipes: &self.pipes,
                    };
                    self.vk.barrier(&mut rec);
                    self.vk.copy_range(
                        &mut rec,
                        Bind::all(self.host_io.att.buffer()),
                        Bind::all(&cw.att),
                        (4 * attdim * t) as u64,
                    );
                    self.vk.barrier(&mut rec);
                    self.record_ffn_chunk(
                        &dev,
                        &mut rec,
                        il,
                        x_in,
                        x_out,
                        t,
                        cw,
                        want_logits,
                        true,
                    )?;
                    Ok(())
                })();
                let sub = res.and_then(|()| self.submit(&mut rec));
                self.submit_failed(rec, sub)?;
                use_x = !use_x;
            }
        }
        self.pos += t;
        if use_dev {
            self.dev_cache_pos = self.pos;
        } else {
            self.state.pos = self.pos as u32;
        }
        if want_logits {
            self.read_rd(self.host_io.log_off, hp.n_vocab)
        } else {
            Ok(Vec::new())
        }
    }

    /// Records, at the end of the current command buffer, the next layer's projections (or the head after the last
    /// layer) on the freshly produced residual `x_out`.
    fn record_tail(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        x_out: &Buffer,
        want_logits: bool,
        readback: bool,
    ) -> Result<(), VkError> {
        if il + 1 < self.layers.len() {
            dev.vk.barrier(rec);
            self.record_projections(dev, rec, il + 1, x_out, readback)?;
        } else if want_logits {
            dev.vk.barrier(rec);
            self.record_head(dev, rec, x_out)?;
        }
        Ok(())
    }

    fn submit_failed(&self, rec: Recorder, res: Result<(), VkError>) -> Result<(), VkError> {
        self.vk.free_recorder(rec);
        res
    }

    /// Ensures the device latent caches hold the host state's first `pos` rows before a device prefill (uploads when a
    /// host-loss step or a restored state left them behind).
    fn ensure_device_cache(&mut self) -> Result<(), VkError> {
        if self.device_mla.is_none() || self.dev_cache_pos == self.pos {
            return Ok(());
        }
        let pos = self.pos;
        let w = self
            .device_mla
            .as_ref()
            .ok_or_else(|| err("device MLA state missing"))?
            .w;
        for il in 0..self.layers.len() {
            let LayerState::Attn(cache) = self
                .state
                .layers
                .get(il)
                .ok_or_else(|| err("host state layer missing"))?
            else {
                return Err(err("host state layer is not an attention cache"));
            };
            let kbuf = cache.k.as_f32();
            if kbuf.len() < pos * w {
                return Err(err(format!(
                    "host latent cache has {} values, need {} for position {pos}",
                    kbuf.len(),
                    pos * w
                )));
            }
            let bytes = f32s(&kbuf[..pos * w]);
            let cache_buf = &self
                .device_mla
                .as_ref()
                .ok_or_else(|| err("device MLA state missing"))?
                .caches[il];
            self.vk.upload(cache_buf, &bytes)?;
        }
        self.dev_cache_pos = pos;
        Ok(())
    }

    /// Copies the device latent caches' `pos` written rows back into the host `SeqState` after a device prefill.
    fn sync_host_from_device(&mut self) -> Result<(), VkError> {
        let Some(ml) = self.device_mla.as_ref() else {
            return Ok(());
        };
        if self.dev_cache_pos != self.pos {
            return Err(err(
                "device latent cache and position disagree after prefill",
            ));
        }
        let pos = self.pos;
        let bytes = (4 * pos * ml.w) as u64;
        let parts: Vec<(&Buffer, u64)> = ml.caches.iter().map(|b| (b, bytes)).collect();
        let all = self.vk.download_many(&parts)?;
        self.state = self.model.new_state();
        for (il, raw) in all.into_iter().enumerate() {
            let LayerState::Attn(cache) = &mut self.state.layers[il] else {
                return Err(err("host state layer is not an attention cache"));
            };
            cache.k = KvStore::F32(bytes_f32(&raw));
        }
        self.state.pos = pos as u32;
        self.dev_cache_pos = pos;
        Ok(())
    }

    /// Fast device decode for non-indexer models with device routing/dense layers: the whole token (every layer's
    /// projections, device MLA attention, FFN/experts and the head) is recorded in one command buffer; the new latent
    /// cache row of each layer is copied device-to-host in that same command buffer so the host `SeqState` stays
    /// current for slots and `state()`, with no per-layer host round trips.
    fn step_fast_mla(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        let hp = self.model.hp.clone();
        let e = hp.n_embd;
        let pos = self.pos;
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        self.host_io.x.write(0, &f32s(&x))?;
        self.ensure_device_cache()?;
        let table: Vec<f32> = rope_pair_cos_sin(hp.rope, pos as u32, &self.rope_scaling, None)
            .iter()
            .flat_map(|&(c, s)| [c, s])
            .collect();
        {
            let ml = self
                .device_mla
                .as_mut()
                .ok_or_else(|| err("device MLA state missing"))?;
            ml.rope_host.write(0, &f32s(&table))?;
        }
        let n_layer = self.layers.len();
        let w = self
            .device_mla
            .as_ref()
            .ok_or_else(|| err("device MLA state missing"))?
            .w;
        let mut rec = self.vk.record()?;
        let res = (|| -> Result<(), VkError> {
            let dev = Dev {
                vk: &self.vk,
                pipes: &self.pipes,
            };
            self.vk.barrier(&mut rec);
            self.vk.copy_range(
                &mut rec,
                Bind::all(self.host_io.x.buffer()),
                Bind::all(&self.work.x),
                (4 * e) as u64,
            );
            let ml = self
                .device_mla
                .as_ref()
                .ok_or_else(|| err("device MLA state missing"))?;
            self.vk.barrier(&mut rec);
            self.vk.copy_range(
                &mut rec,
                Bind::all(ml.rope_host.buffer()),
                Bind::all(&ml.rope_dev),
                (4 * hp.rope) as u64,
            );
            self.vk.barrier(&mut rec);
            self.record_projections(&dev, &mut rec, 0, &self.work.x, false)?;
            let mut use_x = true;
            for il in 0..n_layer {
                let x_in: &Buffer = if use_x { &self.work.x } else { &self.work.next };
                let x_out: &Buffer = if use_x { &self.work.next } else { &self.work.x };
                self.record_mla_attention(
                    &mut rec,
                    il,
                    1,
                    pos,
                    &self.work.q,
                    &self.work.kv,
                    &self.work.att,
                )?;
                {
                    let ml = self
                        .device_mla
                        .as_ref()
                        .ok_or_else(|| err("device MLA state missing"))?;
                    let n = (4 * w) as u64;
                    self.vk.barrier(&mut rec);
                    self.vk.copy_range(
                        &mut rec,
                        Bind::range(&ml.caches[il], (4 * pos * w) as u64, n),
                        Bind::range(ml.row_host.buffer(), (4 * il * w) as u64, n),
                        n,
                    );
                }
                let layer = &self.layers[il];
                self.mv(
                    &dev,
                    &mut rec,
                    &layer.wo,
                    &self.work.att,
                    Bind::all(&self.work.mixed),
                )?;
                self.add(&dev, &mut rec, x_in, &self.work.mixed, &self.work.residual)?;
                rmsnorm(
                    &self.vk,
                    &mut rec,
                    &dev.pipes.rmsnorm,
                    &self.work.residual,
                    &layer.ffn_norm,
                    &self.work.norm2,
                    e,
                    1,
                    hp.eps,
                )?;
                match &layer.ffn {
                    FfnW::Dense(dw) => {
                        let mut qn = None;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &dw.gate,
                            &self.work.norm2,
                            Bind::all(&self.work.g),
                            &mut qn,
                            false,
                        )?;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &dw.up,
                            &self.work.norm2,
                            Bind::all(&self.work.u),
                            &mut qn,
                            false,
                        )?;
                        silu_mul_flat(
                            &dev,
                            &mut rec,
                            &self.work.g,
                            &self.work.u,
                            &self.work.act,
                            hp.n_ff,
                        )?;
                        let mut qa = None;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &dw.down,
                            &self.work.act,
                            Bind::all(&self.work.ffn),
                            &mut qa,
                            true,
                        )?;
                        self.add(&dev, &mut rec, &self.work.residual, &self.work.ffn, x_out)?;
                        self.record_tail(&dev, &mut rec, il, x_out, true, false)?;
                    }
                    FfnW::Moe { router, .. } => {
                        let mut qn = None;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            router,
                            &self.work.norm2,
                            Bind::all(&self.work.router_logits),
                            &mut qn,
                            false,
                        )?;
                        self.record_moe_device(&dev, &mut rec, il, x_out, true, false)?;
                    }
                }
                use_x = !use_x;
            }
            Ok(())
        })();
        let sub = res.and_then(|()| self.submit(&mut rec));
        self.submit_failed(rec, sub)?;
        let raw = {
            let ml = self
                .device_mla
                .as_ref()
                .ok_or_else(|| err("device MLA state missing"))?;
            ml.row_host.read(0, n_layer * w * 4)?
        };
        for il in 0..n_layer {
            let vals = bytes_f32(&raw[il * w * 4..(il + 1) * w * 4]);
            let LayerState::Attn(cache) = &mut self.state.layers[il] else {
                return Err(err("host state layer is not an attention cache"));
            };
            if cache.k.len() != pos * w {
                return Err(err("host state and device cache disagree before step sync"));
            }
            cache.k.push(&vals, w);
        }
        self.state.pos = (pos + 1) as u32;
        self.pos = pos + 1;
        self.dev_cache_pos = self.pos;
        self.read_rd(self.host_io.log_off, hp.n_vocab)
    }

    /// One decode token in as few submissions as the host MLA core and router allow: one for the layer's projections,
    /// one for `wo`/norm/router (plus the next layer's projections or the head), and one for the routed experts (plus the
    /// next layer's projections or the head). The host-side buffers are persistent mapped buffers, so no per-readback
    /// staging buffer or extra copy submission is created.
    fn run_token(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, VkError> {
        let on_device = self.shader_routing_ready()?;
        let hp = self.model.hp.clone();
        let e = hp.n_embd;
        let kd = hp.nope + hp.rope;
        let qdim = hp.n_head * kd;
        let kvdim = hp.kv_lora + hp.rope;
        let attdim = hp.n_head * hp.v_dim;
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        self.host_io.x.write(0, &f32s(&x))?;
        let pos = self.pos;

        if self.layers.is_empty() {
            let mut rec = self.vk.record()?;
            let res = (|| -> Result<(), VkError> {
                let dev = Dev {
                    vk: &self.vk,
                    pipes: &self.pipes,
                };
                self.vk.barrier(&mut rec);
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(self.host_io.x.buffer()),
                    Bind::all(&self.work.x),
                    (4 * e) as u64,
                );
                if want_logits {
                    self.vk.barrier(&mut rec);
                    self.record_head(&dev, &mut rec, &self.work.x)?;
                }
                Ok(())
            })();
            let sub = res.and_then(|()| self.submit(&mut rec));
            self.vk.free_recorder(rec);
            sub?;
            self.pos += 1;
            self.state.pos = self.pos as u32;
            if self.device_mla.is_some() {
                self.dev_cache_pos = self.dev_cache_pos.min(self.pos.saturating_sub(1));
            }
            return if want_logits {
                self.read_rd(self.host_io.log_off, hp.n_vocab)
            } else {
                Ok(Vec::new())
            };
        }

        // Submission 0: copy the embedding into the device residual and run layer 0's projections.
        let mut rec = self.vk.record()?;
        let res = (|| -> Result<(), VkError> {
            let dev = Dev {
                vk: &self.vk,
                pipes: &self.pipes,
            };
            self.vk.barrier(&mut rec);
            self.vk.copy_range(
                &mut rec,
                Bind::all(self.host_io.x.buffer()),
                Bind::all(&self.work.x),
                (4 * e) as u64,
            );
            self.vk.barrier(&mut rec);
            self.record_projections(&dev, &mut rec, 0, &self.work.x, true)?;
            Ok(())
        })();
        let sub = res.and_then(|()| self.submit(&mut rec));
        self.submit_failed(rec, sub)?;

        let mut use_x = true;
        for il in 0..self.layers.len() {
            let x_in: &Buffer = if use_x { &self.work.x } else { &self.work.next };
            let x_out: &Buffer = if use_x { &self.work.next } else { &self.work.x };
            let is_moe = matches!(self.layers[il].ffn, FfnW::Moe { .. });

            // Host MLA attention and indexer selection from the projections copied at the end of the last submission.
            let q = self.read_rd(self.host_io.q_off, qdim)?;
            let kv = self.read_rd(self.host_io.kv_off, kvdim)?;
            let att = if let Some(weights) = self
                .host_attn
                .as_ref()
                .filter(|_| self.layers[il].indexer.is_none())
            {
                attend_local(
                    &mut self.state,
                    &weights[il],
                    &mut self.attn_scratch,
                    &hp,
                    self.attn_scale,
                    &self.rope_scaling,
                    il,
                    pos as u32,
                    q,
                    kv,
                )?
            } else {
                let (idx_q, idx_k_raw, idx_wts) = match hp.indexer {
                    Some(ixh) if self.layers[il].indexer.is_some() => (
                        self.read_rd(self.host_io.iq_off, ixh.n_head * ixh.head_dim)?,
                        self.read_rd(self.host_io.ik_off, ixh.head_dim)?,
                        self.read_rd(self.host_io.iw_off, ixh.n_head)?,
                    ),
                    _ => (Vec::new(), Vec::new(), Vec::new()),
                };
                self.model.attend_projected(
                    il,
                    &mut self.state,
                    pos as u32,
                    AttnProjections {
                        q,
                        kv,
                        idx_q,
                        idx_k_raw,
                        idx_wts,
                    },
                )
            };
            self.host_io.att.write(0, &f32s(&att))?;

            // Submission B: wo, residual, post-attention norm, then either the dense FFN or the router.
            let mut rec = self.vk.record()?;
            let res = (|| -> Result<(), VkError> {
                let dev = Dev {
                    vk: &self.vk,
                    pipes: &self.pipes,
                };
                self.vk.barrier(&mut rec);
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(self.host_io.att.buffer()),
                    Bind::all(&self.work.att),
                    (4 * attdim) as u64,
                );
                self.vk.barrier(&mut rec);
                let layer = &self.layers[il];
                self.mv(
                    &dev,
                    &mut rec,
                    &layer.wo,
                    &self.work.att,
                    Bind::all(&self.work.mixed),
                )?;
                self.add(&dev, &mut rec, x_in, &self.work.mixed, &self.work.residual)?;
                rmsnorm(
                    &self.vk,
                    &mut rec,
                    &dev.pipes.rmsnorm,
                    &self.work.residual,
                    &layer.ffn_norm,
                    &self.work.norm2,
                    e,
                    1,
                    hp.eps,
                )?;
                match &layer.ffn {
                    FfnW::Dense(dw) => {
                        let mut qn = None;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &dw.gate,
                            &self.work.norm2,
                            Bind::all(&self.work.g),
                            &mut qn,
                            false,
                        )?;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &dw.up,
                            &self.work.norm2,
                            Bind::all(&self.work.u),
                            &mut qn,
                            false,
                        )?;
                        silu_mul_flat(
                            &dev,
                            &mut rec,
                            &self.work.g,
                            &self.work.u,
                            &self.work.act,
                            hp.n_ff,
                        )?;
                        let mut qa = None;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &dw.down,
                            &self.work.act,
                            Bind::all(&self.work.ffn),
                            &mut qa,
                            true,
                        )?;
                        self.add(&dev, &mut rec, &self.work.residual, &self.work.ffn, x_out)?;
                        self.record_tail(&dev, &mut rec, il, x_out, want_logits, true)?;
                    }
                    FfnW::Moe { router, .. } => {
                        let mut qn = None;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            router,
                            &self.work.norm2,
                            Bind::all(&self.work.router_logits),
                            &mut qn,
                            false,
                        )?;
                        if layer.device_routing && on_device {
                            self.record_moe_device(&dev, &mut rec, il, x_out, want_logits, true)?;
                        } else {
                            let n = (4 * hp.n_expert.max(1)) as u64;
                            self.vk.barrier(&mut rec);
                            self.vk.copy_range(
                                &mut rec,
                                Bind::all(&self.work.router_logits),
                                Bind::range(
                                    self.host_io.rd.buffer(),
                                    self.host_io.router_off as u64,
                                    n,
                                ),
                                n,
                            );
                        }
                    }
                }
                Ok(())
            })();
            let sub = res.and_then(|()| self.submit(&mut rec));
            self.submit_failed(rec, sub)?;

            if is_moe && !(self.layers[il].device_routing && on_device) {
                let lg = self.read_rd(self.host_io.router_off, hp.n_expert)?;
                let (ids, weights) = self
                    .model
                    .route_logits(il, &lg)
                    .ok_or_else(|| err("MoE layer has no router decision"))?;
                let k = ids.len();
                let ne = hp.n_expert;
                self.host_io.wts.write(0, &f32s(&weights))?;

                // Submission C: the routed experts, the shared expert, combine and residual (plus the next layer's
                // projections or the head).
                let experts = self
                    .experts
                    .as_ref()
                    .ok_or_else(|| err("MoE layer without experts"))?;
                // checks the ids, and counts the route
                let routed = Routed::new(std::slice::from_ref(&ids), k, ne)?;
                let mut first = true;
                experts.run_batches(&self.vk, self.set, il, &routed, |held, last| {
                    let mut rec = self.vk.record()?;
                    let res = (|| -> Result<(), VkError> {
                        let dev = Dev {
                            vk: &self.vk,
                            pipes: &self.pipes,
                        };
                        if first {
                            self.vk.barrier(&mut rec);
                            self.vk.copy_range(
                                &mut rec,
                                Bind::all(self.host_io.wts.buffer()),
                                Bind::all(&self.work.wts),
                                (4 * k.max(1)) as u64,
                            );
                            self.vk.barrier(&mut rec);
                        }
                        let layer = &self.layers[il];
                        let FfnW::Moe { router: _, shared } = &layer.ffn else {
                            return Ok(());
                        };
                        let nff = hp.n_ff_exp;
                        // The normed input's quantised copy stays in the first scratch across every expert; down
                        // projections use the second scratch for their per-slot activation.
                        let mut qn = None;
                        for &(id, ex) in held {
                            let slot = ids
                                .iter()
                                .position(|&i| i == id)
                                .ok_or_else(|| err(format!("expert {id} was not routed to")))?;
                            self.mv_pre(
                                &dev,
                                &mut rec,
                                &ex.mats[0],
                                &self.work.norm2,
                                Bind::all(&self.work.g),
                                &mut qn,
                                false,
                            )?;
                            self.mv_pre(
                                &dev,
                                &mut rec,
                                &ex.mats[1],
                                &self.work.norm2,
                                Bind::all(&self.work.u),
                                &mut qn,
                                false,
                            )?;
                            silu_mul_flat(
                                &dev,
                                &mut rec,
                                &self.work.g,
                                &self.work.u,
                                &self.work.act,
                                nff,
                            )?;
                            let mut qa = None;
                            self.mv_pre(
                                &dev,
                                &mut rec,
                                &ex.mats[2],
                                &self.work.act,
                                Bind::range(
                                    &self.work.down_all,
                                    (slot * e * 4) as u64,
                                    (e * 4) as u64,
                                ),
                                &mut qa,
                                true,
                            )?;
                        }
                        if !last {
                            return Ok(());
                        }
                        let shared_w = nff * hp.n_expert_shared;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &shared.gate,
                            &self.work.norm2,
                            Bind::all(&self.work.g),
                            &mut qn,
                            false,
                        )?;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &shared.up,
                            &self.work.norm2,
                            Bind::all(&self.work.u),
                            &mut qn,
                            false,
                        )?;
                        silu_mul_flat(
                            &dev,
                            &mut rec,
                            &self.work.g,
                            &self.work.u,
                            &self.work.act,
                            shared_w,
                        )?;
                        let mut qa = None;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &shared.down,
                            &self.work.act,
                            Bind::all(&self.work.sh),
                            &mut qa,
                            true,
                        )?;
                        let combine = dev
                            .pipes
                            .moe_combine_t
                            .as_ref()
                            .ok_or_else(|| err("moe_combine_t pipeline missing"))?;
                        d(
                            &self.vk,
                            &mut rec,
                            combine,
                            &[
                                Bind::all(&self.work.zero),
                                Bind::all(&self.work.down_all),
                                Bind::all(&self.work.wts),
                                Bind::all(&self.work.zero),
                                Bind::all(&self.work.zero),
                                Bind::all(&self.work.ffn),
                            ],
                            &pc(&[e as u32, k as u32, 0, 0, 1, 0, 0, 0]),
                            [(e as u32).div_ceil(64).max(1), 1, 1],
                        )?;
                        self.add(
                            &dev,
                            &mut rec,
                            &self.work.ffn,
                            &self.work.sh,
                            &self.work.mixed,
                        )?;
                        self.add(&dev, &mut rec, &self.work.residual, &self.work.mixed, x_out)?;
                        self.record_tail(&dev, &mut rec, il, x_out, want_logits, true)?;
                        Ok(())
                    })();
                    let sub = res.and_then(|()| self.submit(&mut rec));
                    first = false;
                    self.submit_failed(rec, sub)
                })?;
            }
            use_x = !use_x;
        }

        self.pos += 1;
        self.state.pos = self.pos as u32;
        if self.device_mla.is_some() {
            self.dev_cache_pos = self.dev_cache_pos.min(self.pos.saturating_sub(1));
        }
        if want_logits {
            self.read_rd(self.host_io.log_off, hp.n_vocab)
        } else {
            Ok(Vec::new())
        }
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    ///
    /// # Errors
    /// [`VkError`] for an out-of-vocabulary token, a full context, or a device failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        if self.chunk_prefill && self.device_mla.is_some() && self.shader_routing_ready()? {
            return self.step_fast_mla(token);
        }
        self.run_token(token, true)
    }

    /// Feeds a prompt sequentially and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let chunked = self.chunk_prefill && self.shader_routing_ready()?;
        if chunked && self.device_mla.is_some() && tokens.len() == 1 {
            return self.step_fast_mla(tokens[0]);
        }
        if chunked && tokens.len() > 1 {
            let use_dev = self.device_mla.is_some();
            if use_dev {
                self.ensure_device_cache()?;
            }
            let mut last: Vec<f32> = Vec::new();
            let total = tokens.len();
            let mut start = 0usize;
            while start < total {
                let end = (start + CHUNK).min(total);
                last = self.prefill_chunk(&tokens[start..end], end == total)?;
                start = end;
            }
            if use_dev {
                self.sync_host_from_device()?;
            }
            return Ok(last);
        }
        let mut last: Vec<f32> = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
            last = self.run_token(token, i + 1 == tokens.len())?;
        }
        Ok(last)
    }

    /// The sequence as the CPU engine's state (host latent KV cache).
    ///
    /// # Errors
    /// None today; retained for the shared engine interface.
    pub fn state(&self) -> Result<SeqState, VkError> {
        Ok(self.state.clone())
    }

    /// Replaces the sequence state (host latent KV cache).
    ///
    /// # Errors
    /// [`VkError`] when the state is longer than the engine's context.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        if st.pos as usize > self.max_ctx {
            return Err(err(format!(
                "the state holds {} positions, the cache {}",
                st.pos, self.max_ctx
            )));
        }
        self.state = st.clone();
        self.pos = st.pos as usize;
        self.dev_cache_pos = 0;
        Ok(())
    }

    /// The session as a CPU `deepseek2` slot file.
    ///
    /// # Errors
    /// [`VkError`] when the state cannot encode.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        Ok(Slot::encode_deepseek2(&self.id, ids, &self.state, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than the context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_deepseek2(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_testkit as testkit;
    use strata_testkit::moe_trio::argmax;

    fn set_of(bytes: &[u8]) -> GgufSet {
        GgufSet::from_bytes(bytes.to_vec()).unwrap()
    }

    fn model_bytes(opts: &testkit::Deepseek2Opts) -> Vec<u8> {
        testkit::tiny_deepseek2_opts(11, opts)
    }

    fn cpu_logits(model: &Deepseek2<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(scale))
        })
    }

    // covers S24-R022
    #[test]
    fn synthetic_deepseek2_decodes_match_cpu_v2_v3_lite() {
        for (name, opts) in [
            ("v2", testkit::Deepseek2Opts::default()),
            (
                "v3",
                testkit::Deepseek2Opts {
                    v3: true,
                    ..testkit::Deepseek2Opts::default()
                },
            ),
            (
                "lite",
                testkit::Deepseek2Opts {
                    lite: true,
                    ..testkit::Deepseek2Opts::default()
                },
            ),
            (
                "legacy",
                testkit::Deepseek2Opts {
                    legacy_kv_b: true,
                    ..testkit::Deepseek2Opts::default()
                },
            ),
            (
                "dsa",
                testkit::Deepseek2Opts {
                    dsa: true,
                    ..testkit::Deepseek2Opts::default()
                },
            ),
        ] {
            let bytes = model_bytes(&opts);
            let set = set_of(&bytes);
            let model = Deepseek2::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = Deepseek2Vk::open(&set, 64).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(argmax(&got), argmax(w), "{name} greedy after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert_eq!(dev.positions(), tokens.len());
            assert!(worst_rel < 2e-4, "{name} decode worst {worst_rel:e}");
            dev.reset().unwrap();
            let again = dev.step(tokens[0]).unwrap();
            assert_eq!(argmax(&again), argmax(&want[0]));
            eprintln!("deepseek2 {name} decode worst rel {worst_rel:e}");
        }
    }

    #[test]
    fn synthetic_deepseek2_prefill_and_slots_match_cpu() {
        let bytes = model_bytes(&testkit::Deepseek2Opts {
            v3: true,
            ..testkit::Deepseek2Opts::default()
        });
        let set = set_of(&bytes);
        let model = Deepseek2::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = Deepseek2Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        assert!(
            worst(&got, &want) < 2e-4,
            "prefill error {}",
            worst(&got, &want)
        );
        let slot = dev.slot_bytes(&tokens, &got).unwrap();
        let decoded = Slot::decode(&slot, &id)
            .unwrap()
            .into_deepseek2(&model)
            .unwrap();
        assert_eq!(decoded.pos, tokens.len() as u32);
        let mut b = Deepseek2Vk::open(&set, 16).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        assert_eq!(b.slot_bytes(&tokens, &got).unwrap(), slot);
        let next = b.step(42).unwrap();
        assert_eq!(argmax(&next), argmax(&want_next));
        assert!(worst(&next, &want_next) < 2e-4);
    }

    // covers S24-R014
    #[test]
    fn synthetic_deepseek2_device_routed_experts_match_cpu() {
        for (name, opts) in [
            (
                "v2-wide",
                testkit::Deepseek2Opts {
                    wide_mla: true,
                    mla_f32: true,
                    ..testkit::Deepseek2Opts::default()
                },
            ),
            (
                "v3-wide",
                testkit::Deepseek2Opts {
                    wide_mla: true,
                    mla_f32: true,
                    v3: true,
                    ..testkit::Deepseek2Opts::default()
                },
            ),
        ] {
            let bytes = model_bytes(&opts);
            let set = set_of(&bytes);
            let model = Deepseek2::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = Deepseek2Vk::open(&set, 64).unwrap();
            assert!(
                dev.layers.iter().any(|l| l.device_routing),
                "{name}: device routing not enabled"
            );
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(argmax(&got), argmax(w), "{name} greedy after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert!(worst_rel < 2e-4, "{name} device routed worst {worst_rel:e}");
            eprintln!("deepseek2 {name} device-routed decode worst rel {worst_rel:e}");
            dev.reset().unwrap();
            assert_eq!(dev.chunk_rows(), CHUNK);
            let long: Vec<u32> = [7u32, 19, 3, 42, 11, 5].repeat(4);
            let mut st = model.new_state();
            let want_long = model.forward_batch(&mut st, &long).unwrap();
            let got_long = dev.prefill(&long).unwrap();
            assert_eq!(
                argmax(&got_long),
                argmax(&want_long),
                "{name} chunk prefill"
            );
            assert!(
                worst(&got_long, &want_long) < 2e-4,
                "{name} chunk prefill error {}",
                worst(&got_long, &want_long)
            );
            eprintln!(
                "deepseek2 {name} chunked prefill (24 tokens) worst rel {:.3e}",
                worst(&got_long, &want_long)
            );
        }
    }

    #[test]
    fn synthetic_deepseek2_device_mla_f32_matches_cpu() {
        let bytes = model_bytes(&testkit::Deepseek2Opts {
            wide_mla: true,
            mla_f32: true,
            ..testkit::Deepseek2Opts::default()
        });
        let set = set_of(&bytes);
        let model = Deepseek2::load(&set).unwrap();
        // 144 tokens crosses a full device chunk, so multi-chunk cache positions and host sync are covered.
        let long: Vec<u32> = [7u32, 19, 3, 42, 11, 5].repeat(24);
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &long).unwrap();
        let mut dev = Deepseek2Vk::open(&set, 256).unwrap();
        assert!(dev.device_mla.is_some(), "device MLA not enabled");
        let got = dev.prefill(&long).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "device MLA f32 prefill error {err:e}");
        eprintln!("deepseek2 device MLA f32 prefill worst rel {err:e}");
        let slot = dev.slot_bytes(&long, &got).unwrap();
        let mut b = Deepseek2Vk::open(&set, 256).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, long);
        assert_eq!(logits, got);
        let want_next = model.forward(&mut st, 13).unwrap();
        let got_next = dev.step(13).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert!(worst(&got_next, &want_next) < 2e-4);
        let next = b.step(13).unwrap();
        assert_eq!(argmax(&next), argmax(&want_next));
        assert!(worst(&next, &want_next) < 2e-4);
    }

    #[test]
    fn synthetic_deepseek2_device_mla_q8_weights_top1_matches_cpu() {
        let bytes = model_bytes(&testkit::Deepseek2Opts {
            wide_mla: true,
            ..testkit::Deepseek2Opts::default()
        });
        let set = set_of(&bytes);
        let model = Deepseek2::load(&set).unwrap();
        let long: Vec<u32> = [7u32, 19, 3, 42, 11, 5].repeat(4);
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &long).unwrap();
        let mut dev = Deepseek2Vk::open(&set, 64).unwrap();
        assert!(dev.device_mla.is_some());
        let got = dev.prefill(&long).unwrap();
        let err = worst(&got, &want);
        assert_eq!(argmax(&got), argmax(&want));
        // The CPU one-row Q8_0 matvec quantises its activation while the device MLA kernels multiply dequantised f32
        // weights by f32 activations (documented tolerance difference on random Q8_0 k_b/v_b fixtures).
        assert!(err < 1.5e-1, "device MLA Q8_0 prefill error {err:e}");
        eprintln!("deepseek2 device MLA Q8_0 prefill worst rel {err:e}");
    }

    #[test]
    fn synthetic_deepseek2_long_prompt_matches_cpu() {
        let bytes = model_bytes(&testkit::Deepseek2Opts {
            v3: true,
            ..testkit::Deepseek2Opts::default()
        });
        let set = set_of(&bytes);
        let model = Deepseek2::load(&set).unwrap();
        let tokens: Vec<u32> = [7u32, 19, 3, 42, 11, 5].repeat(4);
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = Deepseek2Vk::open(&set, 64).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        assert!(
            worst(&got, &want) < 2e-4,
            "long prefill error {}",
            worst(&got, &want)
        );
    }

    // covers S24-R026
    #[test]
    fn synthetic_deepseek32_sparse_selection_and_slots_match_cpu() {
        let bytes = model_bytes(&testkit::Deepseek2Opts {
            dsa: true,
            ..testkit::Deepseek2Opts::default()
        });
        let set = set_of(&bytes);
        let model = Deepseek2::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3, 42, 11, 5];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 18).unwrap();
        let mut dev = Deepseek2Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        assert!(
            worst(&got, &want) < 2e-4,
            "deepseek32 prefill {}",
            worst(&got, &want)
        );
        let slot = dev.slot_bytes(&tokens, &got).unwrap();
        let decoded = Slot::decode(&slot, &id)
            .unwrap()
            .into_deepseek2(&model)
            .unwrap();
        assert_eq!(decoded.pos, tokens.len() as u32);
        let mut b = Deepseek2Vk::open(&set, 16).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        assert_eq!(b.slot_bytes(&tokens, &got).unwrap(), slot);
        let next = b.step(18).unwrap();
        assert_eq!(argmax(&next), argmax(&want_next));
        assert!(worst(&next, &want_next) < 2e-4);
    }
}
