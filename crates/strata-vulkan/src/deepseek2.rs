//! `deepseek2` / `deepseek32` on the native Vulkan layer (queue items 10 and 11): the matrix projections (including
//! the V3.2 lightning indexer's), `wo` and the dense/shared/routed FFN run on the device over the shared `Pipes`; the
//! stateful MLA attention core, the indexer normalisation/rotation/top-k selection and the router stay on the host and
//! are the CPU engine's own `Deepseek2::attend_projected` / `Deepseek2::route_logits`, so the latent cache, NORM RoPE
//! with YaRN scaling, absorbed per-head products, indexer selection, grouped/bias/normalised routing and weight scale
//! are bit-exact by construction (the exact-mode split of the HIP reference). One token at a time in `prefill` for
//! now; slots use the CPU `Slot::encode_deepseek2` kind.

use rayon::prelude::*;
use strata_engine::deepseek2::{AttnProjections, Deepseek2, Deepseek2Hparams, Gating};
use strata_engine::model::{LayerState, SeqState};
use strata_engine::moe::ExpertSet;
use strata_engine::ops::{dot, rms_norm_weighted, softmax};
use strata_engine::rope::{RopeScaling, rope_text_interleaved_scaling};
use strata_engine::slotfile::Slot;
use strata_gguf::{Dims, GgmlType, GgufSet};

use crate::qwen35::{
    ActScratch, Dev, Mat, Pipes, act_fmt_code, bytes_f32, d, err, f32s, matvec_rows,
    matvec_rows_prepared, pc, quantize_act_for, rmsnorm, silu_mul_flat, vec_f32, zero,
};
use crate::weights::{PreparedKind, WKind, prep_rows};
use crate::{Bind, Buffer, HostBuffer, Recorder, VkError, Vulkan};

/// Prompt chunk rows of the batched prefill path (below 32 so the shared matvec kernels stay on their exact single-row
/// arithmetic instead of the cooperative prompt GEMMs).
const CHUNK: usize = 16;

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
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("missing tensor {name}")))?;
    if !DsRole::Matrix.allowed(info.ty) {
        return Err(err(format!(
            "{name}: {:?} is not supported as a matrix weight for deepseek2 on Vulkan",
            info.ty
        )));
    }
    let p = prep_rows(set, name, cols, rows, 0, expert)?;
    let kind = match p.kind {
        PreparedKind::F32 => {
            if p.bytes.len() != rows * cols * 4 {
                return Err(err(format!(
                    "{name}: prepared {} bytes, expected {}",
                    p.bytes.len(),
                    rows * cols * 4
                )));
            }
            WKind::F32
        }
        PreparedKind::Q8_0 => WKind::Q8_0,
        PreparedKind::Quant(k) => WKind::Quant(k),
    };
    if p.bytes.is_empty() {
        return Err(err(format!("{name}: prepared no bytes")));
    }
    let buf = vk.buffer(p.bytes.len() as u64)?;
    vk.upload(&buf, &p.bytes)?;
    Ok(Mat {
        buf,
        rows,
        cols,
        kind,
        round: p.round,
    })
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

struct ExpertW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

#[allow(clippy::large_enum_variant)]
enum FfnW {
    Dense(DenseW),
    Moe {
        router: Mat,
        experts: Vec<ExpertW>,
        shared: DenseW,
    },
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
    chunk_prefill: bool,
    chunk_work: Option<ChunkWork>,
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
                let mut experts = Vec::with_capacity(hp.n_expert);
                for ex in 0..hp.n_expert {
                    experts.push(ExpertW {
                        gate: load_mat_ex(
                            &vk,
                            set,
                            &t("ffn_gate_exps.weight"),
                            e,
                            nff,
                            Some((ex, hp.n_expert)),
                        )?,
                        up: load_mat_ex(
                            &vk,
                            set,
                            &t("ffn_up_exps.weight"),
                            e,
                            nff,
                            Some((ex, hp.n_expert)),
                        )?,
                        down: load_mat_ex(
                            &vk,
                            set,
                            &t("ffn_down_exps.weight"),
                            nff,
                            e,
                            Some((ex, hp.n_expert)),
                        )?,
                    });
                }
                let shared = DenseW {
                    gate: load_mat(&vk, set, &t("ffn_gate_shexp.weight"), e, shared_w)?,
                    up: load_mat(&vk, set, &t("ffn_up_shexp.weight"), e, shared_w)?,
                    down: load_mat(&vk, set, &t("ffn_down_shexp.weight"), shared_w, e)?,
                };
                FfnW::Moe {
                    router,
                    experts,
                    shared,
                }
            };
            let device_routing = match &ffn {
                FfnW::Dense(_) => false,
                FfnW::Moe { experts, .. } => {
                    let kinds_ok = |k: WKind| matches!(k, WKind::Q8_0 | WKind::Quant(0..=3));
                    let Some(first) = experts.first() else {
                        return Err(err("MoE layer without experts"));
                    };
                    let (gk, uk, dk) = (first.gate.kind, first.up.kind, first.down.kind);
                    vk.buffer_device_address()
                        && pipes.route_ds2.is_some()
                        && pipes.q8_ids.is_some()
                        && pipes.kquant_ids.is_some()
                        && hp.n_expert > 0
                        && hp.n_expert <= 512
                        && hp.n_expert_groups <= 64
                        && hp.n_expert_used <= 16
                        && hp.n_group_used <= 16
                        && kinds_ok(gk)
                        && kinds_ok(uk)
                        && kinds_ok(dk)
                        && experts.iter().all(|ex| {
                            ex.gate.kind == gk
                                && ex.up.kind == uk
                                && ex.down.kind == dk
                                && ex.gate.buf.device_address() != 0
                                && ex.up.buf.device_address() != 0
                                && ex.down.buf.device_address() != 0
                        })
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
        let mut table = Vec::new();
        let mut ids_ok = vk.buffer_device_address()
            && hp.n_expert > 0
            && hp.n_expert <= 512
            && hp.n_expert_groups <= 64
            && hp.n_expert_used <= 16
            && hp.n_group_used <= 16;
        for layer in &layers {
            match &layer.ffn {
                FfnW::Dense(_) => table.resize(table.len() + hp.n_expert * 3 * 8, 0),
                FfnW::Moe { experts, .. } => {
                    if experts.is_empty() {
                        ids_ok = false;
                        continue;
                    }
                    let (gk, uk, dk) = (
                        experts[0].gate.kind,
                        experts[0].up.kind,
                        experts[0].down.kind,
                    );
                    for m in [gk, uk, dk] {
                        if !matches!(m, WKind::Q8_0 | WKind::Quant(0..=3)) {
                            ids_ok = false;
                        }
                    }
                    for ex in experts {
                        if ex.gate.kind != gk || ex.up.kind != uk || ex.down.kind != dk {
                            ids_ok = false;
                        }
                        for m in [&ex.gate, &ex.up, &ex.down] {
                            let addr = m.buf.device_address();
                            if addr == 0 {
                                ids_ok = false;
                            }
                            table.extend_from_slice(&addr.to_le_bytes());
                        }
                    }
                }
            }
        }
        let expert_ids = if ids_ok && !table.is_empty() {
            let table_buf = vk.buffer(table.len() as u64)?;
            vk.upload(&table_buf, &table)?;
            Some(ExpertIds { table: table_buf })
        } else {
            None
        };
        if expert_ids.is_none() {
            for layer in &mut layers {
                layer.device_routing = false;
            }
        }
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
        let state = model.new_state();
        Ok(Self {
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

    /// Starts a new sequence.
    ///
    /// # Errors
    /// [`VkError`] when the device is unavailable.
    pub fn reset(&mut self) -> Result<(), VkError> {
        self.state = self.model.new_state();
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        if tokens.is_empty() {
            return Err(err("no tokens"));
        }
        let n_vocab = self.model.hp.n_vocab;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
            return Err(err(format!(
                "token {t} outside the vocabulary of {n_vocab}"
            )));
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {} cells",
                self.pos,
                tokens.len(),
                self.max_ctx
            )));
        }
        Ok(())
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
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let e = hp.n_embd;
        let k = hp.n_expert_used;
        let ff = hp.n_ff_exp;
        let layer = &self.layers[il];
        let FfnW::Moe {
            experts, shared, ..
        } = &layer.ffn
        else {
            return Err(err("device-routed FFN on a dense layer"));
        };
        let first = experts
            .first()
            .ok_or_else(|| err("MoE layer without experts"))?;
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
            &first.gate,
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
            &first.up,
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
            &first.down,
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
        self.record_tail(dev, rec, il, x_out, want_logits)
    }

    /// Records the batched projections (query, latent key/value) of layer `il` for `t` token rows and copies them to the
    /// mapped readback region.
    fn record_projections_batch(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        x_in: &Buffer,
        t: usize,
        cw: &ChunkWork,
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
        Ok(())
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
    ) -> Result<(), VkError> {
        if il + 1 < self.layers.len() {
            dev.vk.barrier(rec);
            self.record_projections_batch(dev, rec, il + 1, x_out, t, cw)?;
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

    /// Runs a prompt chunk of at most [`CHUNK`] tokens: batched device projections, the sequential CPU-exact attention
    /// core over the host readback, then one submission per layer with batched `wo`/dense/shared FFN and the
    /// device-routed experts per token (or the head on the last row when `want_logits`).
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
            self.record_projections_batch(&dev, &mut rec, 0, &cw.x, t, cw)?;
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
                let layer = &self.layers[il];
                matvec_rows(
                    &dev,
                    &self.scratch,
                    &mut rec,
                    &layer.wo,
                    Bind::all(&cw.att),
                    Bind::all(&cw.mixed),
                    t,
                )?;
                self.add_n(&dev, &mut rec, e * t, x_in, &cw.mixed, &cw.residual)?;
                rmsnorm(
                    &self.vk,
                    &mut rec,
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
                            &dev,
                            &self.scratch,
                            &mut rec,
                            &dw.gate,
                            Bind::all(&cw.norm2),
                            Bind::all(&cw.g),
                            t,
                        )?;
                        matvec_rows(
                            &dev,
                            &self.scratch,
                            &mut rec,
                            &dw.up,
                            Bind::all(&cw.norm2),
                            Bind::all(&cw.u),
                            t,
                        )?;
                        silu_mul_flat(&dev, &mut rec, &cw.g, &cw.u, &cw.act, t * hp.n_ff)?;
                        matvec_rows(
                            &dev,
                            &self.scratch,
                            &mut rec,
                            &dw.down,
                            Bind::all(&cw.act),
                            Bind::all(&cw.ffn),
                            t,
                        )?;
                        self.add_n(&dev, &mut rec, e * t, &cw.residual, &cw.ffn, x_out)?;
                        self.record_tail_chunk(&dev, &mut rec, il, x_out, t, cw, want_logits)?;
                    }
                    FfnW::Moe {
                        router,
                        experts,
                        shared,
                    } => {
                        matvec_rows(
                            &dev,
                            &self.scratch,
                            &mut rec,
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
                            &mut rec,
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
                        let first = experts
                            .first()
                            .ok_or_else(|| err("MoE layer without experts"))?;
                        let eid = self
                            .expert_ids
                            .as_ref()
                            .ok_or_else(|| err("device expert address table missing"))?;
                        let base = il * hp.n_expert * 3;
                        let mut qn = None;
                        self.expert_ids_rows_mv(
                            &dev,
                            &mut rec,
                            &first.gate,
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
                            &dev,
                            &mut rec,
                            &first.up,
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
                        silu_mul_flat(&dev, &mut rec, &cw.g, &cw.u, &cw.act, t * k * ff)?;
                        let mut qd = None;
                        self.expert_ids_rows_mv(
                            &dev,
                            &mut rec,
                            &first.down,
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
                            &mut rec,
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
                            &dev,
                            &self.scratch,
                            &mut rec,
                            &shared.gate,
                            Bind::all(&cw.norm2),
                            Bind::all(&cw.g),
                            t,
                        )?;
                        matvec_rows(
                            &dev,
                            &self.scratch,
                            &mut rec,
                            &shared.up,
                            Bind::all(&cw.norm2),
                            Bind::all(&cw.u),
                            t,
                        )?;
                        silu_mul_flat(&dev, &mut rec, &cw.g, &cw.u, &cw.act, t * shared_w)?;
                        matvec_rows(
                            &dev,
                            &self.scratch,
                            &mut rec,
                            &shared.down,
                            Bind::all(&cw.act),
                            Bind::all(&cw.sh),
                            t,
                        )?;
                        self.add_n(&dev, &mut rec, e * t, &cw.ffn, &cw.sh, &cw.mixed)?;
                        self.add_n(&dev, &mut rec, e * t, &cw.residual, &cw.mixed, x_out)?;
                        self.record_tail_chunk(&dev, &mut rec, il, x_out, t, cw, want_logits)?;
                    }
                }
                Ok(())
            })();
            let sub = res.and_then(|()| self.submit(&mut rec));
            self.submit_failed(rec, sub)?;
            use_x = !use_x;
        }
        self.pos += t;
        self.state.pos = self.pos as u32;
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
    ) -> Result<(), VkError> {
        if il + 1 < self.layers.len() {
            dev.vk.barrier(rec);
            self.record_projections(dev, rec, il + 1, x_out)?;
            self.record_proj_readback(dev, rec, il + 1);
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

    /// One decode token in as few submissions as the host MLA core and router allow: one for the layer's projections,
    /// one for `wo`/norm/router (plus the next layer's projections or the head), and one for the routed experts (plus the
    /// next layer's projections or the head). The host-side buffers are persistent mapped buffers, so no per-readback
    /// staging buffer or extra copy submission is created.
    fn run_token(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, VkError> {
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
            self.record_projections(&dev, &mut rec, 0, &self.work.x)?;
            self.record_proj_readback(&dev, &mut rec, 0);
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
                        self.record_tail(&dev, &mut rec, il, x_out, want_logits)?;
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
                        if layer.device_routing {
                            self.record_moe_device(&dev, &mut rec, il, x_out, want_logits)?;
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

            if is_moe && !self.layers[il].device_routing {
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
                let mut rec = self.vk.record()?;
                let res = (|| -> Result<(), VkError> {
                    let dev = Dev {
                        vk: &self.vk,
                        pipes: &self.pipes,
                    };
                    self.vk.barrier(&mut rec);
                    self.vk.copy_range(
                        &mut rec,
                        Bind::all(self.host_io.wts.buffer()),
                        Bind::all(&self.work.wts),
                        (4 * k.max(1)) as u64,
                    );
                    self.vk.barrier(&mut rec);
                    let layer = &self.layers[il];
                    let FfnW::Moe {
                        router: _,
                        experts,
                        shared,
                    } = &layer.ffn
                    else {
                        return Ok(());
                    };
                    let nff = hp.n_ff_exp;
                    // The normed input's quantised copy stays in the first scratch across every expert; down
                    // projections use the second scratch for their per-slot activation.
                    let mut qn = None;
                    for (slot, &id) in ids.iter().enumerate() {
                        let ex = experts
                            .get(id)
                            .ok_or_else(|| err(format!("expert {id} outside {ne}")))?;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &ex.gate,
                            &self.work.norm2,
                            Bind::all(&self.work.g),
                            &mut qn,
                            false,
                        )?;
                        self.mv_pre(
                            &dev,
                            &mut rec,
                            &ex.up,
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
                            &ex.down,
                            &self.work.act,
                            Bind::range(&self.work.down_all, (slot * e * 4) as u64, (e * 4) as u64),
                            &mut qa,
                            true,
                        )?;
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
                    self.record_tail(&dev, &mut rec, il, x_out, want_logits)?;
                    Ok(())
                })();
                let sub = res.and_then(|()| self.submit(&mut rec));
                self.submit_failed(rec, sub)?;
            }
            use_x = !use_x;
        }

        self.pos += 1;
        self.state.pos = self.pos as u32;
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
        self.run_token(token, true)
    }

    /// Feeds a prompt sequentially and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        if self.chunk_prefill && tokens.len() > 1 {
            let mut last: Vec<f32> = Vec::new();
            let total = tokens.len();
            let mut start = 0usize;
            while start < total {
                let end = (start + CHUNK).min(total);
                last = self.prefill_chunk(&tokens[start..end], end == total)?;
                start = end;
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

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(scale))
        })
    }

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

    #[test]
    fn synthetic_deepseek2_device_routed_experts_match_cpu() {
        for (name, opts) in [
            (
                "v2-wide",
                testkit::Deepseek2Opts {
                    wide_mla: true,
                    ..testkit::Deepseek2Opts::default()
                },
            ),
            (
                "v3-wide",
                testkit::Deepseek2Opts {
                    wide_mla: true,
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

    #[test]
    fn deepseek2_engine_refuses_bad_tokens_and_context() {
        let bytes = model_bytes(&testkit::Deepseek2Opts::default());
        let set = set_of(&bytes);
        let mut dev = Deepseek2Vk::open(&set, 2).unwrap();
        assert!(
            dev.prefill(&[])
                .unwrap_err()
                .to_string()
                .contains("no tokens")
        );
        assert!(
            dev.step(9999)
                .unwrap_err()
                .to_string()
                .contains("vocabulary")
        );
        dev.step(7).unwrap();
        dev.step(19).unwrap();
        assert!(dev.step(3).unwrap_err().to_string().contains("context"));
    }
}
