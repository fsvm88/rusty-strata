//! The dense Ternary Bonsai (`qwen35`, Hadamard-folded) sequence engine on the native Vulkan layer (ADR 0047 stage 3): every matrix of the
//! 2-bit layers runs on the matrix cores (`gemm_pq2x_f16`), the mixers and norms on the kernels of `shaders/`, with the embedding rows and
//! the sampler on the host. A token or a chunk of up to [`CHUNK`] tokens is one recorded command buffer; a single token goes through the
//! same path with the GEMM tile padded to 64 rows (it reads each weight once, so it is bandwidth-bound like a matvec).
//!
//! The op order is the wgpu engine's (`layer35.rs`, `delta.rs`, `gattn.rs`); the activations entering a GEMM are rounded to f16.

use rayon::prelude::*;
use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::deltanet::LinearState;
use strata_engine::hadamard::Hadamard;
use strata_engine::model::{LayerState, Qwen35Moe, SeqState};
use strata_engine::rope::{Sections, pair_on_extra_track};
use strata_engine::slotfile::Slot;
use strata_gguf::pq2x::{PQ2X_BYTES, pack_block};
use strata_gguf::{GgmlType, GgufSet};

mod mtp;

use crate::{Bind, Buffer, HostBuffer, Pipeline, Recorder, VkError, Vulkan, shader};

/// The most tokens one recorded chunk carries (the scratch is sized for it).
pub const CHUNK: usize = 256;

/// The most rows [`VkBonsai::window`] returns logits for (the logits scratch holds this many vocabularies).
pub const WINDOW_MAX: usize = 8;

/// Rewind points kept per delta layer: a verify window of up to `SNAP_ROWS + 1` rows saves the recurrent state and conv history after each
/// of its first rows, so a partly accepted window returns to a row without running the kept rows again (longer windows replay).
pub const SNAP_ROWS: usize = 4;

/// Chunks of up to this many rows take the multi-row matvec instead of the matrix-core GEMM (whose 64-row tile would be mostly padding).
const SMALL_ROWS: usize = 8;

/// Cells per split of the few-row attention (`attention_split.comp`, `attention_merge.comp`).
const ATTN_SPLIT: usize = 512;

/// The most cell ranges a cooperative-matrix prompt attention is split into on a deep cache.
const COOP_SPLITS_MAX: usize = 8;

/// Rows the int8 activation scratch holds: the small-row matvec's 8 and the draft head's block (64; a 16-row scratch under a 64-row head block overflowed).
const QUANT_ROWS: usize = 64;

/// `x` as little-endian f32 bytes: in parallel above a few MB (a restored session's KV is gigabytes at depth; an element-wise
/// `flat_map().collect()` ran at about 1 GB/s).
fn f32_le_bytes(x: &[f32]) -> Vec<u8> {
    const CHUNK: usize = 1 << 18;
    let mut out = vec![0u8; 4 * x.len()];
    let fill = |d: &mut [u8], s: &[f32]| {
        for (b, v) in d.as_chunks_mut::<4>().0.iter_mut().zip(s) {
            *b = v.to_le_bytes();
        }
    };
    if x.len() < 2 * CHUNK {
        fill(&mut out, x);
    } else {
        out.par_chunks_mut(4 * CHUNK)
            .zip(x.par_chunks(CHUNK))
            .for_each(|(d, s)| fill(d, s));
    }
    out
}

/// `x` as little-endian f16 bytes (round to nearest even, as the CPU engine's f16 cache), parallel like [`f32_le_bytes`].
fn f16_le_bytes(x: &[f32]) -> Vec<u8> {
    const CHUNK: usize = 1 << 18;
    let mut out = vec![0u8; 2 * x.len()];
    let fill = |d: &mut [u8], s: &[f32]| {
        for (b, v) in d.as_chunks_mut::<2>().0.iter_mut().zip(s) {
            *b = strata_gguf::f32_to_f16(*v).to_le_bytes();
        }
    };
    if x.len() < 2 * CHUNK {
        fill(&mut out, x);
    } else {
        out.par_chunks_mut(2 * CHUNK)
            .zip(x.par_chunks(CHUNK))
            .for_each(|(d, s)| fill(d, s));
    }
    out
}

/// Little-endian f16 bit patterns from bytes (parallel above a few MB).
fn f16_bits(b: &[u8]) -> Vec<u16> {
    b.par_chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

/// f32 rows to 4-bit cells and per-row scales: the reference engine's `KvStore::Q4` rule (scale = max|x| / 7, q + 8 stored two to a byte, element
/// 2j in the low nibble; a non-finite row gets a NaN scale).
fn quant_q4(x: &[f32], row: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q = Vec::with_capacity(x.len() / 2);
    let mut scales = Vec::with_capacity(x.len() / row.max(1));
    for r in x.chunks(row) {
        let finite = r.iter().all(|f| f.is_finite());
        let max = r.iter().fold(0f32, |m, &f| m.max(f.abs()));
        let scale = if finite { max / 7.0 } else { f32::NAN };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales.push(scale);
        let nib = |f: f32| ((f * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8;
        for pair in r.chunks(2) {
            let lo = nib(pair[0]);
            let hi = pair.get(1).map_or(8, |&f| nib(f));
            q.push(lo | (hi << 4));
        }
    }
    (q, scales)
}

/// f32 rows to int8 cells and per-row scales: the reference engine's `KvStore::Int8` rule (scale = max|x| / 127, a non-finite row gets a
/// NaN scale).
fn quant_i8(x: &[f32], row: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q = Vec::with_capacity(x.len());
    let mut scales = Vec::with_capacity(x.len() / row.max(1));
    for r in x.chunks(row) {
        let finite = r.iter().all(|f| f.is_finite());
        let max = r.iter().fold(0f32, |m, &f| m.max(f.abs()));
        let scale = if finite { max / 127.0 } else { f32::NAN };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales.push(scale);
        q.extend(
            r.iter()
                .map(|&f| (f * inv).round().clamp(-127.0, 127.0) as i8 as u8),
        );
    }
    (q, scales)
}

fn err(s: impl Into<String>) -> VkError {
    VkError(s.into())
}

fn pc(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// One 2-bit (or native ternary) matrix in the device layout: `n` rows of `k` weights.
struct Mat {
    buf: Buffer,
    n: usize,
    k: usize,
    /// The file's own `PTQ1_0` blocks (28 bytes per 128 weights) instead of the 36-byte `Pq2x` form: other kernels read it.
    ptq1: bool,
}

/// One Hadamard transform site.
struct Site {
    signs: Buffer,
    width: usize,
    block: usize,
    perm: Option<(usize, usize, usize)>,
}

// one per layer, built once: the size difference between the two mixers is a few hundred bytes
#[allow(clippy::large_enum_variant)]
enum Mixer {
    Delta {
        qkv: Mat,
        z: Mat,
        out: Mat,
        alpha: Buffer,
        beta: Buffer,
        conv_w: Buffer,
        dt_bias: Buffer,
        a_gain: Buffer,
        norm: Buffer,
        hist: Buffer,
        state: Buffer,
        /// The rollback point of `hist` and `state` ([`VkBonsai::mark`]).
        hist_mark: Buffer,
        state_mark: Buffer,
        /// The rewind points of the last verify window ([`SNAP_ROWS`] rows of `hist` and `state`).
        hist_snap: Buffer,
        state_snap: Buffer,
    },
    Attn {
        q: Mat,
        k: Mat,
        v: Mat,
        o: Mat,
        q_norm: Buffer,
        k_norm: Buffer,
        kc: Buffer,
        vc: Buffer,
        /// The per-row scales of an int8 cache (a stub otherwise).
        ks: Buffer,
        vs: Buffer,
    },
}

struct Layer {
    attn_norm: Buffer,
    post_norm: Buffer,
    gate: Mat,
    up: Mat,
    down: Mat,
    mixer: Mixer,
}

struct Pipes {
    gemm: Pipeline,
    /// The same two kernels for a matrix kept in the file's `PTQ1_0` form (`matvec_ptq1_q8_r<N>`, `gemm_ptq1_f16`).
    gemm_ptq1: Pipeline,
    /// `gemm` with a 128-token tile (chunks of more than 64 rows).
    gemm128: Pipeline,
    gemm_ptq1_128: Pipeline,
    matvec_ptq1: Vec<Pipeline>,
    /// The int8-activation matvec for 1..=8 rows, indexed by `rows - 1`.
    matvec_q8: Vec<Pipeline>,
    /// f32 activation rows to int8 per 32-value unit.
    quant: Pipeline,
    rmsnorm: Pipeline,
    hadamard: Pipeline,
    /// `hadamard` and `quant` in one dispatch (decode and short windows).
    hadamard_q8: Pipeline,
    /// `rmsnorm`, `hadamard` and `quant` in one dispatch (decode and short windows).
    rmsnorm_hadamard_q8: Pipeline,
    add_rmsnorm_hadamard_q8: Pipeline,
    to_f16: Pipeline,
    add: Pipeline,
    silu_mul: Pipeline,
    rope: Pipeline,
    split: Pipeline,
    sgate: Pipeline,
    conv: Pipeline,
    gates: Pipeline,
    /// The q/k normalisation of a prompt chunk and the recurrence that reads it (`gdn` for windows and decode).
    gdn_norm: Pipeline,
    gdn_pre: Pipeline,
    head_gate: Pipeline,
    gdn_gate: Pipeline,
    silu_hadamard_q8: Pipeline,
    /// The merge of the split few-row attention's partials.
    attn_merge: Pipeline,
    q_pack: Pipeline,
    attn_coop_merge: Pipeline,
    attn_unpack: Pipeline,
    mv32: Pipeline,
    /// `mv32` with four weight rows per workgroup (prompt chunks).
    mv32_r4: Pipeline,
    /// The quantising store of the values side (the keys' is `kv_store`; they differ for `K8V4`).
    kv_store_v: Pipeline,
    /// The token-parallel conv of a prompt chunk and the history update that follows it.
    conv_par: Pipeline,
    conv_hist: Pipeline,
    /// Quantises a chunk's K or V rows into an int8 cache.
    kv_store: Pipeline,
    /// The kernels that write and read the main model's KV cache, and the MTP head's (which is f16 when the main cache is int8).
    kv: AttnPipes,
    head: AttnPipes,
}

/// One side of a cache as device bytes and, for a quantised format, its row scales ([`VkBonsai::native_cells`]).
type NativeCells<'s> = (std::borrow::Cow<'s, [u8]>, Option<&'s [f32]>);

/// How the KV cells are stored on the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvKind {
    /// f32 cells.
    #[default]
    F32,
    /// f16 cells (half the memory; rounded as they are written).
    F16,
    /// int8 cells with one f32 scale per (cell, KV head) row (about a quarter of the memory; the reference engine's `Int8` format).
    Int8,
    /// 4-bit cells (offset binary, two per byte) with one f32 scale per (cell, KV head) row (about 1/8 of the memory; the reference engine's
    /// `Q4` format).
    Q4,
    /// int8 keys and 4-bit values, each with one f32 scale per row (keys steer which cells matter, so they keep more bits; the reference
    /// engine's `K8V4`).
    K8V4,
}

impl KvKind {
    /// Bytes the cells of `values` cache values of the keys (`v` false) or the values side take (the scales are separate).
    fn bytes(self, values: u64, v: bool) -> u64 {
        match self {
            Self::F32 => 4 * values,
            Self::F16 => 2 * values,
            Self::Int8 => values,
            Self::Q4 => values / 2,
            Self::K8V4 if v => values / 2,
            Self::K8V4 => values,
        }
    }

    /// The reference engine's name for the same cache layout.
    fn format(self) -> KvFormat {
        match self {
            Self::F32 => KvFormat::F32,
            Self::F16 => KvFormat::F16,
            Self::Int8 => KvFormat::Int8,
            Self::Q4 => KvFormat::Q4,
            Self::K8V4 => KvFormat::K8V4,
        }
    }

    /// A quantised format: cells plus a scale per row, written by the `kv_store_*` kernels.
    fn scaled(self) -> bool {
        matches!(self, Self::Int8 | Self::Q4 | Self::K8V4)
    }

    /// Whether the keys (`v` false) or the values side is stored 4-bit.
    fn nibbles(self, v: bool) -> bool {
        self == Self::Q4 || (v && self == Self::K8V4)
    }
}

/// The cache an attention call reads: the cells, the row scales of an int8 cache, and whether it is the MTP head's (its own kernel set).
#[derive(Clone, Copy)]
struct KvView<'a> {
    kc: &'a Buffer,
    vc: &'a Buffer,
    scales: Option<(&'a Buffer, &'a Buffer)>,
    head: bool,
}

impl<'a> KvView<'a> {
    fn plain(kc: &'a Buffer, vc: &'a Buffer, head: bool) -> Self {
        Self {
            kc,
            vc,
            scales: None,
            head,
        }
    }

    /// The bindings after the cells: the K and V scales for an int8 cache.
    fn extra(&self) -> Vec<Bind<'a>> {
        self.scales
            .map(|(k, v)| vec![Bind::all(k), Bind::all(v)])
            .unwrap_or_default()
    }
}

/// The kernels for one KV cache layout.
struct AttnPipes {
    /// The rope that writes the K cells (f32 or f16); for int8 it writes f32 rows that [`Pipes::kv_store`] then quantises.
    rope_k: Pipeline,
    /// V rows into f32 or f16 cells (unused for int8).
    copy_rows: Pipeline,
    /// The scalar attention for shapes the split kernels do not take (not built for int8).
    attn: Pipeline,
    /// Split-KV attention for the few-row chunks (a decode token or a window).
    split: Pipeline,
    /// The cooperative-matrix prompt attention, whole or over a range of cells per workgroup (deep caches).
    coop: Pipeline,
    coop_part: Pipeline,
}

/// Scratch buffers, sized for [`CHUNK`] tokens.
struct Scratch {
    res: Buffer,
    cur: Buffer,
    xh: Buffer,
    xq: Buffer,
    /// The int8 activations of up to [`SMALL_ROWS`] rows and their per-unit scale and sum ([`VkBonsai::quant`]).
    xq8: Buffer,
    xmeta: Buffer,
    qkv_rows: Buffer,
    z_rows: Buffer,
    alpha: Buffer,
    beta: Buffer,
    conv_out: Buffer,
    gb: Buffer,
    /// The normalised q and k rows of a prompt chunk (`gdn_norm`), `[T][n_k][2][128]`.
    gdn_nrm: Buffer,
    o: Buffer,
    normed: Buffer,
    mixed: Buffer,
    h: Buffer,
    cur2: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    ffn: Buffer,
    qfull: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qraw: Buffer,
    gate: Buffer,
    qn: Buffer,
    kn: Buffer,
    qrot: Buffer,
    att: Buffer,
    qg: Buffer,
    og: Buffer,
    /// The roped K rows of a chunk before they are quantised into an int8 cache.
    krot: Buffer,
    /// The split-KV attention's partial results ([`ATTN_SPLIT`] cells per split, up to [`SMALL_ROWS`] rows).
    apart: Buffer,
    /// The cooperative attention's partial accumulators and per-row (max, sum) over up to [`COOP_SPLITS_MAX`] cell ranges.
    cpart: Buffer,
    cml: Buffer,
    cs: HostBuffer,
    hin: HostBuffer,
    logits: Buffer,
    hout: HostBuffer,
}

/// The engine: the device, the model's weights and state on it, the CPU model for the embedding rows.
pub struct VkBonsai<'a> {
    model: Qwen35Moe<'a>,
    pipes: Pipes,
    layers: Vec<Layer>,
    sites: [Site; 4],
    head_site: Site,
    out_norm: Buffer,
    head: Mat,
    sc: Scratch,
    rope_sections: Option<Sections>,
    max_ctx: usize,
    pos: usize,
    /// The position of the last [`VkBonsai::mark`], if one was taken.
    mark_pos: std::cell::Cell<Option<usize>>,
    /// The position the last chunk started at and how many rewind points it saved (0 = none: not a window).
    snap_at: std::cell::Cell<(usize, usize)>,
    /// Per-dispatch timing of the next chunk ([`VkBonsai::profile_chunk`]).
    profiling: std::cell::Cell<bool>,
    prof_out: std::cell::RefCell<Vec<(String, f64)>>,
    /// How the KV cells are stored.
    kv: KvKind,
    /// The MTP draft head, when armed ([`VkBonsai::arm_mtp`]).
    mtp: Option<Box<mtp::Mtp>>,
    /// Where in the head's pending hidden rows the chunk being recorded goes.
    rec_at: std::cell::Cell<usize>,
    /// While set, [`Self::d`] records no barrier: the dispatches of one [`Self::joined`] group are independent.
    defer_barrier: std::cell::Cell<bool>,
    /// `STRATA_VK_JOIN != "0"`: group independent dispatches under one barrier.
    join: bool,
    model_id: String,
    /// Device bytes of the weights, of the scratch buffers and of the KV cache (driver sizes; [`VkBonsai::memory`]).
    mem: (u64, u64, u64),
    /// Declared last: the buffers and pipelines above free themselves on drop and need the device alive.
    vk: Vulkan,
}

fn rope_pairs(n_rot: usize, pos: u32, freq_base: f32, sections: Option<&Sections>) -> Vec<f32> {
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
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

/// A `PTQ1_0` tensor as the file stores it (28-byte blocks of 128 trits per row, which the native ternary kernels read): checked, not converted.
fn ptq1_bytes(set: &GgufSet, name: &str, n: usize, k: usize) -> Result<Vec<u8>, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("{name}: missing")))?;
    if info.dims != [k as u64, n as u64] {
        return Err(err(format!(
            "{name}: dims {:?}, want [{k}, {n}]",
            info.dims
        )));
    }
    if !k.is_multiple_of(128) {
        return Err(err(format!("{name}: {k} columns is not a multiple of 128")));
    }
    let bytes = set
        .tensor_data(name)
        .map_err(|e| err(format!("{name}: {e}")))?;
    if bytes.len() != n * k / 128 * 28 {
        return Err(err(format!(
            "{name}: {} bytes, want {}",
            bytes.len(),
            n * k / 128 * 28
        )));
    }
    let out = bytes.to_vec();
    release_mapped(set, name);
    Ok(out)
}

/// Drops the mapped pages of a tensor whose bytes were just copied into a device form, so a loaded engine does not keep
/// the whole file resident (advisory: a non-mapped set or a refusing OS is not an error; a later read re-faults).
fn release_mapped(set: &GgufSet, name: &str) {
    let _ = set.advise_tensor(name, strata_gguf::TensorAdvice::DontNeed);
}

/// The device form of a 2-bit tensor: 36-byte blocks of 128 values.
fn pq2x_bytes(set: &GgufSet, name: &str, n: usize, k: usize) -> Result<Vec<u8>, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("{name}: missing")))?;
    if info.dims != [k as u64, n as u64] {
        return Err(err(format!(
            "{name}: dims {:?}, want [{k}, {n}]",
            info.dims
        )));
    }
    if !k.is_multiple_of(128) {
        return Err(err(format!("{name}: {k} columns is not a multiple of 128")));
    }
    let bytes = set
        .tensor_data(name)
        .map_err(|e| err(format!("{name}: {e}")))?;
    let mut out = vec![0u8; n * k / 128 * PQ2X_BYTES];
    match info.ty {
        GgmlType::Q2_0 => out
            .par_chunks_mut(PQ2X_BYTES)
            .zip(bytes.par_chunks(36))
            .for_each(|(o, pair)| pack_block(o, &[(&pair[..18], 0), (&pair[18..], 64)])),
        GgmlType::Pq2_0 => out
            .par_chunks_mut(PQ2X_BYTES)
            .zip(bytes.par_chunks(34))
            .for_each(|(o, b)| pack_block(o, &[(b, 0)])),
        GgmlType::Ptq1_0 => out
            .par_chunks_mut(PQ2X_BYTES)
            .zip(bytes.par_chunks(28))
            .for_each(|(o, b)| {
                let mut pq = [0u8; 34];
                strata_gguf::ptq1_0_block_as_pq2_0(b, &mut pq);
                pack_block(o, &[(&pq, 0)]);
            }),
        other => {
            return Err(err(format!(
                "{name}: {other:?} is not a 2-bit Bonsai packing"
            )));
        }
    }
    release_mapped(set, name);
    Ok(out)
}

fn f32_tensor(set: &GgufSet, name: &str, len: usize) -> Result<Vec<f32>, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("{name}: missing")))?;
    if info.ty != GgmlType::F32 || info.dims.iter().product::<u64>() != len as u64 {
        return Err(err(format!(
            "{name}: want {len} f32 values, have {:?} {:?}",
            info.ty, info.dims
        )));
    }
    let b = set
        .tensor_data(name)
        .map_err(|e| err(format!("{name}: {e}")))?;
    Ok(b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

impl<'a> VkBonsai<'a> {
    /// Loads a Hadamard-folded dense `qwen35` file onto the device with a KV cache of `max_ctx` cells.
    ///
    /// # Errors
    /// [`VkError`] for a file this engine does not run (unfolded, MoE, a tensor type other than the 2-bit packings), a missing device or
    /// `glslc` at build time, or an allocation failure.
    pub fn load(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        Self::load_kv(set, max_ctx, KvKind::F32)
    }

    /// As [`VkBonsai::load`], with the KV cache in f16 when `kv_f16` (half the memory; the cells are rounded to f16 as they are written, the
    /// attention reads them back to f32).
    ///
    /// # Errors
    /// As [`VkBonsai::load`].
    pub fn load_with(set: &'a GgufSet, max_ctx: usize, kv_f16: bool) -> Result<Self, VkError> {
        Self::load_kv(set, max_ctx, if kv_f16 { KvKind::F16 } else { KvKind::F32 })
    }

    /// As [`VkBonsai::load`], with the KV cache stored as `kv` (see [`KvKind`]; int8 needs head size 256 with 6 query heads per KV head).
    ///
    /// # Errors
    /// As [`VkBonsai::load`]; also for an int8 cache on another attention shape.
    pub fn load_kv(set: &'a GgufSet, max_ctx: usize, kv: KvKind) -> Result<Self, VkError> {
        let b0 = crate::device_bytes().0;
        let model = Qwen35Moe::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if hp.n_expert != 0 {
            return Err(err("the Vulkan engine runs dense qwen35 only"));
        }
        if kv.scaled() && (hp.head_dim != 256 || hp.n_head != 6 * hp.n_head_kv) {
            return Err(err(
                "an int8 or 4-bit KV cache needs head size 256 with 6 query heads per KV head",
            ));
        }
        let hd = Hadamard::from_gguf(set)
            .map_err(|e| err(e.to_string()))?
            .ok_or_else(|| err("the Vulkan engine runs Hadamard-folded files only"))?;
        let vk = Vulkan::new()?;
        let sh = |name: &str| {
            shader(name).ok_or_else(|| {
                err(format!(
                    "shader {name}: glslc was not available at build time"
                ))
            })
        };
        let mk = |name: &str, nb: u32, push: u32, sg: Option<u32>| -> Result<Pipeline, VkError> {
            let mut p = vk.pipeline(sh(name)?, nb, push, sg)?;
            p.set_label(name);
            Ok(p)
        };
        // the kernels of one cache layout: f32 and f16 cells share the plain rope and copy, int8 quantises after an f32 rope
        let mk_attn = |kind: KvKind| -> Result<AttnPipes, VkError> {
            let sfx = match kind {
                KvKind::F32 => "",
                KvKind::F16 => "_f16",
                KvKind::Int8 => "_i8",
                KvKind::Q4 => "_q4",
                KvKind::K8V4 => "_k8v4",
            };
            // the quantised layouts have two more bindings (the scales)
            let extra = u32::from(kind.scaled()) * 2;
            Ok(AttnPipes {
                rope_k: mk(
                    if kind == KvKind::F16 {
                        "rope_neox_f16"
                    } else {
                        "rope_neox"
                    },
                    3,
                    24,
                    None,
                )?,
                copy_rows: mk(
                    if kind == KvKind::F16 {
                        "copy_rows_f16"
                    } else {
                        "copy_rows"
                    },
                    2,
                    12,
                    None,
                )?,
                attn: mk(
                    if kind == KvKind::F32 {
                        "attention_prompt"
                    } else {
                        "attention_prompt_f16"
                    },
                    4,
                    24,
                    None,
                )?,
                split: mk(&format!("attention_split{sfx}"), 4 + extra, 28, Some(32))?,
                coop: mk(&format!("attention_coop{sfx}"), 4 + extra, 32, Some(32))?,
                coop_part: mk(
                    &format!("attention_coop_part{sfx}"),
                    5 + extra,
                    32,
                    Some(32),
                )?,
            })
        };
        let pipes = Pipes {
            gemm: mk("gemm_pq2x_f16", 3, 12, Some(32))?,
            gemm_ptq1: mk("gemm_ptq1_f16", 3, 12, Some(32))?,
            gemm128: mk("gemm_pq2x_f16_m128", 3, 12, Some(32))?,
            gemm_ptq1_128: mk("gemm_ptq1_f16_m128", 3, 12, Some(32))?,
            matvec_ptq1: (1..=SMALL_ROWS)
                .map(|r| mk(&format!("matvec_ptq1_q8_r{r}"), 4, 8, Some(32)))
                .collect::<Result<Vec<_>, _>>()?,
            matvec_q8: (1..=SMALL_ROWS)
                .map(|r| mk(&format!("matvec_pq2x_q8_r{r}"), 4, 8, Some(32)))
                .collect::<Result<Vec<_>, _>>()?,
            quant: mk("quant_q8", 3, 4, None)?,
            rmsnorm: mk("rmsnorm", 3, 12, None)?,
            hadamard: mk("hadamard", 3, 32, None)?,
            hadamard_q8: mk("hadamard_q8", 5, 32, None)?,
            rmsnorm_hadamard_q8: mk("rmsnorm_hadamard_q8", 7, 36, None)?,
            add_rmsnorm_hadamard_q8: mk("add_rmsnorm_hadamard_q8", 9, 36, None)?,
            to_f16: mk("to_f16", 2, 4, None)?,
            add: mk("add", 3, 4, None)?,
            silu_mul: mk("silu_mul", 3, 4, None)?,
            rope: mk("rope_neox", 3, 24, None)?,
            split: mk("attn_split", 3, 12, None)?,
            sgate: mk("sigmoid_gate", 2, 4, None)?,
            conv: mk("delta_conv", 5, 16, None)?,
            gates: mk("delta_gates", 5, 8, None)?,
            gdn_norm: mk("gdn_norm", 2, 20, None)?,
            gdn_pre: mk("gdn_pre", 5, 20, None)?,
            head_gate: mk("delta_head_gate", 4, 8, None)?,
            gdn_gate: mk("gdn_gate", 8, 20, None)?,
            silu_hadamard_q8: mk("silu_hadamard_q8", 6, 32, None)?,
            attn_merge: mk("attention_merge", 2, 16, None)?,
            q_pack: mk("q_pack", 2, 20, None)?,
            attn_coop_merge: mk("attention_coop_merge", 3, 12, None)?,
            attn_unpack: mk("attn_unpack", 3, 20, None)?,
            mv32: mk("matvec_f32_t", 3, 12, None)?,
            mv32_r4: mk("matvec_f32_t_r4", 3, 12, None)?,
            conv_par: mk("delta_conv_par", 4, 12, None)?,
            conv_hist: mk("delta_conv_hist", 2, 12, None)?,
            kv_store: mk(
                if kv.nibbles(false) {
                    "kv_store_q4"
                } else {
                    "kv_store_i8"
                },
                3,
                8,
                None,
            )?,
            kv_store_v: mk(
                if kv.nibbles(true) {
                    "kv_store_q4"
                } else {
                    "kv_store_i8"
                },
                3,
                8,
                None,
            )?,
            kv: mk_attn(kv)?,
            head: mk_attn(if kv.scaled() { KvKind::F16 } else { kv })?,
        };
        let e = hp.n_embd;
        let (att_w, ssm_w, ffn_w) = (hp.head_dim * hp.n_head, hp.linear.value_dim(), hp.n_ff);
        let gdn_shape = Some((hp.linear.n_v_heads, hp.linear.n_k_heads));
        let site = |name: &str, width: usize| -> Result<Site, VkError> {
            let t = hd
                .input_for(name, width, gdn_shape)
                .map_err(|e| err(e.to_string()))?
                .ok_or_else(|| err(format!("{name}: not folded")))?;
            let signs = vec![1.0f32; t.width()];
            let signs: Vec<f32> = t.signs().map_or(signs, <[f32]>::to_vec);
            let b = vk.buffer(4 * signs.len() as u64)?;
            vk.upload(
                &b,
                &signs
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            Ok(Site {
                signs: b,
                width: t.width(),
                block: t.block(),
                perm: t.perm(),
            })
        };
        let kv_scale_bytes: u64 = if kv.scaled() {
            4 * (max_ctx * hp.n_head_kv) as u64
        } else {
            4
        };
        let attn_layer = hp.full_attention_interval.saturating_sub(1);
        let sites = [
            site("blk.0.ffn_gate.weight", e)?,
            site(&format!("blk.{attn_layer}.attn_output.weight"), att_w)?,
            site("blk.0.ssm_out.weight", ssm_w)?,
            site("blk.0.ffn_down.weight", ffn_w)?,
        ];
        let head_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let head_site = site(head_name, e)?;
        // a PTQ1_0 matrix keeps the file's 28-byte blocks (a fifth fewer bytes per decoded token than the 36-byte form);
        // STRATA_VK_PTQ1=repack runs it through the 2-bit kernels as before
        let native_ptq1 = std::env::var("STRATA_VK_PTQ1").map_or(true, |v| v != "repack");
        let up = |name: &str, n: usize, k: usize| -> Result<Mat, VkError> {
            let ptq1 = native_ptq1
                && set
                    .tensor_info(name)
                    .is_some_and(|i| i.ty == GgmlType::Ptq1_0);
            let bytes = if ptq1 {
                ptq1_bytes(set, name, n, k)?
            } else {
                pq2x_bytes(set, name, n, k)?
            };
            let buf = vk.buffer(bytes.len() as u64)?;
            vk.upload(&buf, &bytes)?;
            Ok(Mat { buf, n, k, ptq1 })
        };
        let f32b = |name: &str, len: usize| -> Result<Buffer, VkError> {
            let v = f32_tensor(set, name, len)?;
            let b = vk.buffer(4 * len as u64)?;
            vk.upload(
                &b,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
            )?;
            Ok(b)
        };
        let zero = |bytes: u64| -> Result<Buffer, VkError> {
            let b = vk.buffer(bytes)?;
            vk.fill_zero(&b)?;
            Ok(b)
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mixer = if model.is_attention_layer(il) {
                let (qdim, kvdim) = (hp.n_head * hp.head_dim, hp.n_head_kv * hp.head_dim);
                Mixer::Attn {
                    q: up(&t("attn_q.weight"), 2 * qdim, e)?,
                    k: up(&t("attn_k.weight"), kvdim, e)?,
                    v: up(&t("attn_v.weight"), kvdim, e)?,
                    o: up(&t("attn_output.weight"), e, qdim)?,
                    q_norm: f32b(&t("attn_q_norm.weight"), hp.head_dim)?,
                    k_norm: f32b(&t("attn_k_norm.weight"), hp.head_dim)?,
                    kc: zero(kv.bytes((max_ctx * kvdim) as u64, false))?,
                    vc: zero(kv.bytes((max_ctx * kvdim) as u64, true))?,
                    ks: zero(kv_scale_bytes)?,
                    vs: zero(kv_scale_bytes)?,
                }
            } else {
                let (cd, vd, nv) = (
                    hp.linear.conv_dim(),
                    hp.linear.value_dim(),
                    hp.linear.n_v_heads,
                );
                Mixer::Delta {
                    qkv: up(&t("attn_qkv.weight"), cd, e)?,
                    z: up(&t("attn_gate.weight"), vd, e)?,
                    out: up(&t("ssm_out.weight"), e, vd)?,
                    alpha: f32b(&t("ssm_alpha.weight"), nv * e)?,
                    beta: f32b(&t("ssm_beta.weight"), nv * e)?,
                    conv_w: f32b(&t("ssm_conv1d.weight"), hp.linear.conv_kernel * cd)?,
                    dt_bias: f32b(&t("ssm_dt.bias"), nv)?,
                    a_gain: f32b(&t("ssm_a"), nv)?,
                    norm: f32b(&t("ssm_norm.weight"), hp.linear.head_dim)?,
                    hist: zero(4 * ((hp.linear.conv_kernel - 1) * cd) as u64)?,
                    state: zero(4 * (nv * hp.linear.head_dim * hp.linear.head_dim) as u64)?,
                    hist_mark: zero(4 * ((hp.linear.conv_kernel - 1) * cd) as u64)?,
                    state_mark: zero(4 * (nv * hp.linear.head_dim * hp.linear.head_dim) as u64)?,
                    hist_snap: zero(4 * (SNAP_ROWS * (hp.linear.conv_kernel - 1) * cd) as u64)?,
                    state_snap: zero(
                        4 * (SNAP_ROWS * nv * hp.linear.head_dim * hp.linear.head_dim) as u64,
                    )?,
                }
            };
            layers.push(Layer {
                attn_norm: f32b(&t("attn_norm.weight"), e)?,
                post_norm: f32b(&t("post_attention_norm.weight"), e)?,
                gate: up(&t("ffn_gate.weight"), ffn_w, e)?,
                up: up(&t("ffn_up.weight"), ffn_w, e)?,
                down: up(&t("ffn_down.weight"), e, ffn_w)?,
                mixer,
            });
        }
        let out_norm = f32b("output_norm.weight", e)?;
        let head = up(head_name, hp.n_vocab, e)?;
        let t = CHUNK as u64;
        let f = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * t * n as u64) };
        let (cd, vd, nv) = (
            hp.linear.conv_dim(),
            hp.linear.value_dim(),
            hp.linear.n_v_heads,
        );
        let (qdim, kvdim) = (hp.n_head * hp.head_dim, hp.n_head_kv * hp.head_dim);
        let rpad = (CHUNK * (hp.n_head / hp.n_head_kv.max(1))).div_ceil(128) * 128;
        let wide = e.max(ffn_w).max(cd).max(qdim * 2);
        let b_scratch = crate::device_bytes().0;
        let sc = Scratch {
            res: f(e)?,
            cur: f(e)?,
            xh: f(wide)?,
            xq: vk.buffer(2 * t * wide as u64)?,
            xq8: vk.buffer((QUANT_ROWS * wide) as u64)?,
            xmeta: vk.buffer((QUANT_ROWS * wide / 32 * 8) as u64)?,
            qkv_rows: f(cd)?,
            z_rows: f(vd)?,
            alpha: f(nv)?,
            beta: f(nv)?,
            conv_out: f(cd)?,
            gb: f(2 * nv)?,
            gdn_nrm: f(hp.linear.n_k_heads * 2 * 128)?,
            o: f(vd)?,
            normed: f(vd)?,
            mixed: f(e)?,
            h: f(e)?,
            cur2: f(e)?,
            g: f(ffn_w)?,
            u: f(ffn_w)?,
            act: f(ffn_w)?,
            ffn: f(e)?,
            qfull: f(2 * qdim)?,
            kraw: f(kvdim)?,
            vraw: f(kvdim)?,
            qraw: f(qdim)?,
            gate: f(qdim)?,
            qn: f(qdim)?,
            kn: f(kvdim)?,
            qrot: f(qdim)?,
            att: f(qdim)?,
            qg: vk.buffer(2 * (hp.n_head_kv * rpad * hp.head_dim) as u64)?,
            og: vk.buffer(4 * (hp.n_head_kv * rpad * hp.head_dim) as u64)?,
            krot: vk.buffer(4 * (CHUNK * kvdim) as u64)?,
            cpart: vk.buffer((4 * COOP_SPLITS_MAX * hp.n_head_kv * rpad * hp.head_dim) as u64)?,
            cml: vk.buffer((8 * COOP_SPLITS_MAX * hp.n_head_kv * rpad) as u64)?,
            apart: vk.buffer(
                4 * (SMALL_ROWS * hp.n_head * max_ctx.div_ceil(ATTN_SPLIT) * (hp.head_dim + 2))
                    as u64,
            )?,
            cs: vk.host_buffer_mapped(4 * t * hp.n_rot as u64)?,
            hin: vk.host_buffer_mapped(4 * t * e as u64)?,
            logits: vk.buffer(4 * (WINDOW_MAX * hp.n_vocab) as u64)?,
            hout: vk.host_readback_mapped(4 * (WINDOW_MAX * hp.n_vocab) as u64)?,
        };
        let rope_sections = model.rope_sections();
        let b_end = crate::device_bytes().0;
        let kv_dev: u64 = layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Attn { kc, vc, ks, vs, .. } => kc.size() + vc.size() + ks.size() + vs.size(),
                _ => 0,
            })
            .sum();
        let mem = (
            (b_scratch - b0).saturating_sub(kv_dev),
            b_end - b_scratch,
            kv_dev,
        );
        Ok(Self {
            vk,
            model,
            pipes,
            layers,
            sites,
            head_site,
            out_norm,
            head,
            sc,
            rope_sections,
            max_ctx,
            pos: 0,
            mark_pos: std::cell::Cell::new(None),
            snap_at: std::cell::Cell::new((0, 0)),
            profiling: std::cell::Cell::new(false),
            prof_out: std::cell::RefCell::new(Vec::new()),
            kv,
            mtp: None,
            rec_at: std::cell::Cell::new(0),
            defer_barrier: std::cell::Cell::new(false),
            join: std::env::var("STRATA_VK_JOIN").map_or(true, |v| v != "0"),
            model_id: set.model_id().to_string(),
            mem,
        })
    }

    /// Device bytes `(weights, scratch, KV cache)` this engine allocated at load (driver sizes, alignment included; the MTP head, armed
    /// later, is separate).
    #[must_use]
    pub fn memory(&self) -> (u64, u64, u64) {
        self.mem
    }

    /// The vocabulary size.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.model.hp.n_vocab
    }

    /// Whether the KV cells are f16.
    #[must_use]
    pub fn kv_f16(&self) -> bool {
        self.kv == KvKind::F16
    }

    /// How the KV cells are stored.
    #[must_use]
    pub fn kv_kind(&self) -> KvKind {
        self.kv
    }

    /// Positions held.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.pos
    }

    /// Starts a new sequence: the conv history, recurrent state and position are cleared (the KV cells are overwritten as they are used).
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub fn reset(&mut self) -> Result<(), VkError> {
        for l in &self.layers {
            if let Mixer::Delta { hist, state, .. } = &l.mixer {
                self.vk.fill_zero(hist)?;
                self.vk.fill_zero(state)?;
            }
        }
        self.pos = 0;
        if let Some(m) = self.mtp.as_mut() {
            m.reset();
        }
        Ok(())
    }

    /// The sequence as the CPU engine's state (every layer is on the device): the conv history and recurrent state of the delta layers
    /// and the first `positions()` KV cells of the attention layers, all f32, so [`strata_engine::slotfile::Slot::encode_qwen35`] writes a
    /// slot any engine can restore.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let cells = self.pos * width;
        let i8kv = self.kv.scaled();
        let rows = self.pos * hp.n_head_kv;
        let (k_bytes, v_bytes) = (
            self.kv.bytes(cells as u64, false),
            self.kv.bytes(cells as u64, true),
        );
        // every buffer of the session in one submission, in layer order
        let mut parts: Vec<(&Buffer, u64)> = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                Mixer::Delta { hist, state, .. } => {
                    parts.push((
                        hist,
                        4 * ((hp.linear.conv_kernel - 1) * hp.linear.conv_dim()) as u64,
                    ));
                    parts.push((
                        state,
                        4 * (hp.linear.n_v_heads * hp.linear.head_dim * hp.linear.head_dim) as u64,
                    ));
                }
                Mixer::Attn { kc, vc, ks, vs, .. } => {
                    parts.push((kc, k_bytes));
                    if i8kv {
                        parts.push((ks, 4 * rows as u64));
                    }
                    parts.push((vc, v_bytes));
                    if i8kv {
                        parts.push((vs, 4 * rows as u64));
                    }
                }
            }
        }
        let mut raw = self.vk.download_many(&parts)?.into_iter();
        let f32s = |b: Vec<u8>| -> Vec<f32> {
            use rayon::prelude::*;
            b.par_chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            layers.push(match &l.mixer {
                Mixer::Delta { .. } => {
                    let (conv, s) = (
                        raw.next().unwrap_or_default(),
                        raw.next().unwrap_or_default(),
                    );
                    LayerState::Linear(LinearState {
                        conv: f32s(conv),
                        s: f32s(s),
                    })
                }
                Mixer::Attn { .. } => {
                    // the cells in their own format (f16 bits, int8 or 4-bit cells with their row scales): the device layouts are the
                    // reference engine's `KvStore` layouts, so nothing is converted and the session is a fraction of its f32 size
                    let mut side = |nibbles: bool| -> KvStore {
                        let cells = raw.next().unwrap_or_default();
                        if i8kv {
                            let scales = f32s(raw.next().unwrap_or_default());
                            if nibbles {
                                KvStore::Q4 {
                                    q: cells,
                                    scales,
                                    row_len: hp.head_dim,
                                }
                            } else {
                                KvStore::Int8 {
                                    q: cells.into_iter().map(|b| b as i8).collect(),
                                    scales,
                                }
                            }
                        } else {
                            KvStore::F16(f16_bits(&cells))
                        }
                    };
                    let (k, v) = if self.kv == KvKind::F32 {
                        (
                            KvStore::F32(f32s(raw.next().unwrap_or_default())),
                            KvStore::F32(f32s(raw.next().unwrap_or_default())),
                        )
                    } else {
                        (side(self.kv.nibbles(false)), side(self.kv.nibbles(true)))
                    };
                    LayerState::Attn(KvCache {
                        format: self.kv.format(),
                        k,
                        v,
                        index: Default::default(),
                    })
                }
            });
        }
        Ok(SeqState {
            pos: self.pos as u32,
            layers,
        })
    }

    /// The session as a `qwen35` slot file (the CPU engine's own kind, so any engine restores it): the token ids, the `logits` after
    /// the last one and the state at the current position.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_qwen35(&self.model_id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than the cache, or an upload failure.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.model_id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_qwen35(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }

    /// Layers of the model (all on the device).
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// The cache length in cells.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.max_ctx
    }

    /// Bytes of KV cache written so far (f32 keys and values of every attention layer).
    #[must_use]
    pub fn kv_bytes(&self) -> u64 {
        let hp = &self.model.hp;
        let attn = self
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Attn { .. }))
            .count() as u64;
        let cells = (self.pos * hp.n_head_kv * hp.head_dim) as u64;
        let rows = (self.pos * hp.n_head_kv) as u64;
        attn * (self.kv.bytes(cells, false)
            + self.kv.bytes(cells, true)
            + if self.kv.scaled() { 8 * rows } else { 0 })
    }

    /// One side of a cache as device bytes (and row scales) when the store is already in this engine's format, `None` otherwise (the
    /// caller converts through f32).
    fn native_cells<'s>(
        &self,
        s: &'s KvStore,
        v_side: bool,
        row: usize,
    ) -> Option<NativeCells<'s>> {
        use std::borrow::Cow;
        match (self.kv, s) {
            (KvKind::F32, KvStore::F32(v)) => Some((Cow::Owned(f32_le_bytes(v)), None)),
            (KvKind::F16, KvStore::F16(v)) => {
                let mut out = vec![0u8; 2 * v.len()];
                out.par_chunks_mut(2 << 18)
                    .zip(v.par_chunks(1 << 18))
                    .for_each(|(d, s)| {
                        for (b, x) in d.as_chunks_mut::<2>().0.iter_mut().zip(s) {
                            *b = x.to_le_bytes();
                        }
                    });
                Some((Cow::Owned(out), None))
            }
            (k, KvStore::Int8 { q, scales }) if k.scaled() && !k.nibbles(v_side) => {
                Some((q.iter().map(|&b| b as u8).collect(), Some(scales)))
            }
            (k, KvStore::Q4 { q, scales, row_len })
                if k.scaled() && k.nibbles(v_side) && *row_len == row =>
            {
                Some((Cow::Borrowed(q), Some(scales)))
            }
            _ => None,
        }
    }

    /// Replaces the sequence with `st` (from [`VkBonsai::state`] or a slot of any engine): uploads the delta layers' state and the KV
    /// cells, and sets the position. Cells past the position stay dead.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model (layer kinds or sizes, a position past the cache) or an upload failure.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
        if st.layers.len() != self.layers.len() {
            return Err(err(format!(
                "the state has {} layers, the model {}",
                st.layers.len(),
                self.layers.len()
            )));
        }
        if st.pos as usize > self.max_ctx {
            return Err(err(format!(
                "the state holds {} positions, the cache {}",
                st.pos, self.max_ctx
            )));
        }
        let up = |b: &Buffer, x: &[f32]| -> Result<(), VkError> {
            if x.is_empty() {
                return Ok(());
            }
            self.vk.upload(b, &f32_le_bytes(x))
        };
        let upkv = |b: &Buffer, x: &[f32]| -> Result<(), VkError> {
            if self.kv == KvKind::F32 {
                return up(b, x);
            }
            if x.is_empty() {
                return Ok(());
            }
            self.vk.upload(b, &f16_le_bytes(x))
        };
        for (l, ls) in self.layers.iter().zip(&st.layers) {
            match (&l.mixer, ls) {
                (Mixer::Delta { hist, state, .. }, LayerState::Linear(s)) => {
                    if 4 * s.conv.len() as u64 != hist.size()
                        || 4 * s.s.len() as u64 != state.size()
                    {
                        return Err(err("a delta layer's state has the wrong size"));
                    }
                    up(hist, &s.conv)?;
                    up(state, &s.s)?;
                }
                (Mixer::Attn { kc, vc, ks, vs, .. }, LayerState::Attn(c)) => {
                    if c.k.len() != st.pos as usize * width || c.v.len() != c.k.len() {
                        return Err(err("an attention layer's KV is not the state's position"));
                    }
                    // stores already in this device's own format (a session this engine saved): upload the bytes as they are
                    if let (Some((kb, ksc)), Some((vb, vsc))) = (
                        self.native_cells(&c.k, false, hp.head_dim),
                        self.native_cells(&c.v, true, hp.head_dim),
                    ) {
                        for (cells, scales, bytes, sc) in [(kc, ks, kb, ksc), (vc, vs, vb, vsc)] {
                            if !bytes.is_empty() {
                                self.vk.upload(cells, &bytes)?;
                            }
                            if let Some(sc) = sc.filter(|x| !x.is_empty()) {
                                self.vk.upload(scales, &f32_le_bytes(sc))?;
                            }
                        }
                        continue;
                    }
                    let (k, v) = (c.k.as_f32(), c.v.as_f32());
                    if self.kv.scaled() {
                        for (cells, scales, x, v_side) in [(kc, ks, &k, false), (vc, vs, &v, true)]
                        {
                            if x.is_empty() {
                                continue;
                            }
                            let (q, sc) = if self.kv.nibbles(v_side) {
                                quant_q4(x, hp.head_dim)
                            } else {
                                quant_i8(x, hp.head_dim)
                            };
                            self.vk.upload(cells, &q)?;
                            let raw: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
                            self.vk.upload(scales, &raw)?;
                        }
                    } else {
                        upkv(kc, &k)?;
                        upkv(vc, &v)?;
                    }
                }
                _ => return Err(err("the state's layer kinds are not this model's")),
            }
        }
        self.pos = st.pos as usize;
        if let Some(m) = self.mtp.as_mut() {
            // the draft head has not seen these positions
            m.reset();
        }
        Ok(())
    }

    /// Feeds `tokens` (up to the cache) and returns the logits after the last one.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, a context overflow, a bad token, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        if tokens.is_empty() {
            return Err(err("no tokens"));
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the cache of {} cells",
                self.pos,
                tokens.len(),
                self.max_ctx
            )));
        }
        let mut last = Vec::new();
        let n_chunks = tokens.len().div_ceil(CHUNK);
        for (ci, chunk) in tokens.chunks(CHUNK).enumerate() {
            last = self.run_chunk(chunk, usize::from(ci + 1 == n_chunks))?;
        }
        Ok(last)
    }

    /// A verify window: feeds `tokens` (at most [`WINDOW_MAX`]) as one chunk and returns the logits after every token, row after row. The
    /// weights are read once for the whole window, so it costs little more than one decode step.
    ///
    /// # Errors
    /// As [`VkBonsai::prefill`]; also for an empty or longer window.
    pub fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        if tokens.is_empty() || tokens.len() > WINDOW_MAX {
            return Err(err(format!(
                "a window holds 1..={WINDOW_MAX} tokens, not {}",
                tokens.len()
            )));
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(err("the window leaves the cache"));
        }
        self.run_chunk(tokens, tokens.len())
    }

    /// Runs `tokens` as one chunk (like [`VkBonsai::window`] but any length up to the context) with a timestamp around every dispatch and
    /// returns `(pipeline, dispatches, total ns)` per pipeline, the largest total first. The chunk is a real one: it advances the
    /// sequence (take a [`VkBonsai::mark`] first to undo it).
    ///
    /// # Errors
    /// As [`VkBonsai::prefill`].
    pub fn profile_chunk(&mut self, tokens: &[u32]) -> Result<Vec<(String, u32, f64)>, VkError> {
        self.profiling.set(true);
        let r = self.prefill(tokens);
        self.profiling.set(false);
        r?;
        let mut agg: Vec<(String, u32, f64)> = Vec::new();
        for (l, ns) in self.prof_out.borrow().iter() {
            if let Some(a) = agg.iter_mut().find(|a| &a.0 == l) {
                a.1 += 1;
                a.2 += ns;
            } else {
                agg.push((l.clone(), 1, *ns));
            }
        }
        agg.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok(agg)
    }

    /// Takes a device-side rollback point: the delta layers' conv history and recurrent state are copied device to device (no host
    /// transfer) and the position is remembered; the KV cells need nothing, since [`VkBonsai::rollback`] only moves the position back
    /// and the cells past it are dead.
    ///
    /// # Errors
    /// [`VkError`] when the copy fails.
    pub fn mark(&self) -> Result<(), VkError> {
        self.copy_delta(true)?;
        self.mark_pos.set(Some(self.pos));
        Ok(())
    }

    /// Returns to the last [`VkBonsai::mark`]; returns the position it restored.
    ///
    /// # Errors
    /// [`VkError`] when no point was taken or the copy fails.
    pub fn rollback(&mut self) -> Result<usize, VkError> {
        let Some(p) = self.mark_pos.get() else {
            return Err(err("no rollback point was taken"));
        };
        self.copy_delta(false)?;
        self.pos = p;
        Ok(p)
    }

    /// Returns to the state after the first `rows` rows of the last verify window, without running them again: the delta layers' conv
    /// history and recurrent state come from the rewind points the window saved, the position moves back (the KV cells past it are
    /// dead). Returns `false` (nothing changed) when the last chunk was not a window of at most [`SNAP_ROWS`] + 1 rows that started at
    /// the rollback point, or `rows` is not inside it; the caller then rolls back to the mark and feeds the kept rows again.
    ///
    /// # Errors
    /// [`VkError`] when the copy fails.
    pub fn rewind_rows(&mut self, rows: usize) -> Result<bool, VkError> {
        let (base, saved) = self.snap_at.get();
        if rows == 0 || rows > saved || self.mark_pos.get() != Some(base) || self.pos <= base + rows
        {
            return Ok(false);
        }
        let hp = &self.model.hp;
        let (cd, nv) = (hp.linear.conv_dim(), hp.linear.n_v_heads);
        let hbytes = 4 * ((hp.linear.conv_kernel - 1) * cd) as u64;
        let sbytes = 4 * (nv * hp.linear.head_dim * hp.linear.head_dim) as u64;
        let mut rec = self.vk.record()?;
        for l in &self.layers {
            if let Mixer::Delta {
                hist,
                state,
                hist_snap,
                state_snap,
                ..
            } = &l.mixer
            {
                let r = (rows - 1) as u64;
                self.vk.copy_range(
                    &mut rec,
                    Bind::range(hist_snap, r * hbytes, hbytes),
                    Bind::all(hist),
                    hbytes,
                );
                self.vk.copy_range(
                    &mut rec,
                    Bind::range(state_snap, r * sbytes, sbytes),
                    Bind::all(state),
                    sbytes,
                );
            }
        }
        self.vk.barrier(&mut rec);
        let done = self.vk.finish(&rec).and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done?;
        self.pos = base + rows;
        self.snap_at.set((base, 0));
        Ok(true)
    }

    fn copy_delta(&self, to_mark: bool) -> Result<(), VkError> {
        let mut rec = self.vk.record()?;
        for l in &self.layers {
            if let Mixer::Delta {
                hist,
                state,
                hist_mark,
                state_mark,
                ..
            } = &l.mixer
            {
                for (live, mark) in [(hist, hist_mark), (state, state_mark)] {
                    let (src, dst) = if to_mark { (live, mark) } else { (mark, live) };
                    self.vk
                        .copy_range(&mut rec, Bind::all(src), Bind::all(dst), live.size());
                }
            }
        }
        self.vk.barrier(&mut rec);
        let done = self.vk.finish(&rec).and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done
    }

    /// One token (the same path with a chunk of one).
    ///
    /// # Errors
    /// As [`VkBonsai::prefill`].
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.prefill(&[token])
    }

    fn run_chunk(&mut self, tokens: &[u32], head_rows: usize) -> Result<Vec<f32>, VkError> {
        let hp = self.model.hp.clone();
        let (e, t, pos0) = (hp.n_embd, tokens.len(), self.pos);
        let mut hin = Vec::with_capacity(t * e * 4);
        for &tok in tokens {
            let row = self
                .model
                .embed(tok, None)
                .map_err(|e| err(e.to_string()))?;
            hin.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        }
        self.sc.hin.write(0, &hin)?;
        let mut cs = Vec::with_capacity(t * hp.n_rot * 4);
        for i in 0..t {
            for v in rope_pairs(
                hp.n_rot,
                (pos0 + i) as u32,
                hp.rope_base,
                self.rope_sections.as_ref(),
            ) {
                cs.extend(v.to_le_bytes());
            }
        }
        self.sc.cs.write(0, &cs)?;
        self.mtp_prepare(t, pos0)?;
        let mut rec = if self.profiling.get() {
            self.vk.record_profiled(16384)?
        } else {
            self.vk.record()?
        };
        let r = self.record(&mut rec, t, pos0, head_rows);
        let done = r
            .and_then(|()| self.vk.finish(&rec))
            .and_then(|()| self.vk.submit(&rec));
        if self.profiling.get() && done.is_ok() {
            *self.prof_out.borrow_mut() = self.vk.profile(&rec)?;
        }
        self.vk.free_recorder(rec);
        done?;
        self.mtp_after(tokens);
        self.snap_at
            .set((pos0, if t <= SNAP_ROWS + 1 { t - 1 } else { 0 }));
        self.pos += t;
        if head_rows > 0 {
            let b = self.sc.hout.read(0, 4 * head_rows * hp.n_vocab)?;
            return Ok(b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect());
        }
        Ok(Vec::new())
    }

    fn d(
        &self,
        rec: &mut Recorder,
        p: &Pipeline,
        binds: &[Bind<'_>],
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<(), VkError> {
        self.vk.dispatch(rec, p, binds, push, groups)?;
        if !self.defer_barrier.get() {
            self.vk.barrier(rec);
        }
        Ok(())
    }

    /// Records the independent dispatches of `f` (they read what the previous barrier published and write buffers no other
    /// member reads) with one barrier after the last, so the card overlaps the ramp-down of one with the ramp-up of the next
    /// instead of draining between them. `STRATA_VK_JOIN=0` puts the barriers back.
    fn joined(
        &self,
        rec: &mut Recorder,
        f: impl FnOnce(&mut Recorder) -> Result<(), VkError>,
    ) -> Result<(), VkError> {
        let on = self.join;
        self.defer_barrier.set(on);
        let r = f(rec);
        self.defer_barrier.set(false);
        r?;
        if on {
            self.vk.barrier(rec);
        }
        Ok(())
    }

    /// The cooperative-matrix prompt attention of `t` rows (`r` = rows x group, padded to `rpad`) over the cache at `pos0`. A deep cache
    /// is split over up to [`COOP_SPLITS_MAX`] cell ranges (one workgroup per range, so the card stays busy) and the partials merged;
    /// a shallow one runs as a single pass.
    fn attn_coop_rows(
        &self,
        rec: &mut Recorder,
        (qg, kv, og): (&Buffer, KvView<'_>, &Buffer),
        (nh, nkv): (usize, usize),
        (pos0, t, r, rpad): (usize, usize, usize, usize),
        scale: f32,
    ) -> Result<(), VkError> {
        let total = pos0 + t;
        let base = nkv * (rpad / 128);
        // about 384 workgroups, each range at least 512 cells
        let ns = 384usize
            .div_ceil(base)
            .min(total / 512)
            .clamp(1, COOP_SPLITS_MAX);
        let split = total.div_ceil(ns).next_multiple_of(32);
        let words = |split: usize| {
            pc(&[
                nh as u32,
                nkv as u32,
                pos0 as u32,
                t as u32,
                r as u32,
                rpad as u32,
                scale.to_bits(),
                split as u32,
            ])
        };
        let pipes = if kv.head {
            &self.pipes.head
        } else {
            &self.pipes.kv
        };
        if total < 2048 || ns == 1 {
            let mut binds = vec![
                Bind::all(qg),
                Bind::all(kv.kc),
                Bind::all(kv.vc),
                Bind::all(og),
            ];
            binds.extend(kv.extra());
            return self.d(
                rec,
                &pipes.coop,
                &binds,
                &words(0),
                [nkv as u32, (rpad / 128) as u32, 1],
            );
        }
        let mut binds = vec![
            Bind::all(qg),
            Bind::all(kv.kc),
            Bind::all(kv.vc),
            Bind::all(&self.sc.cpart),
            Bind::all(&self.sc.cml),
        ];
        binds.extend(kv.extra());
        self.d(
            rec,
            &pipes.coop_part,
            &binds,
            &words(split),
            [nkv as u32, (rpad / 128) as u32, ns as u32],
        )?;
        self.d(
            rec,
            &self.pipes.attn_coop_merge,
            &[
                Bind::all(&self.sc.cpart),
                Bind::all(&self.sc.cml),
                Bind::all(og),
            ],
            &pc(&[nkv as u32, rpad as u32, ns as u32]),
            [nkv as u32, rpad as u32, 1],
        )
    }

    /// Attention of `t` query rows (rows past `SMALL_ROWS` use the scalar chunk kernel) over the cache at `pos0`: up to [`SMALL_ROWS`] rows
    /// run split over the cells and merged, so a deep cache keeps the GPU busy and a window row equals the single step.
    #[allow(clippy::too_many_arguments)] // the attention's shape and its four buffers
    fn attn_rows(
        &self,
        rec: &mut Recorder,
        (q, kv, out): (&Buffer, KvView<'_>, &Buffer),
        (nh, nkv, hd): (usize, usize, usize),
        pos0: usize,
        scale: f32,
        t: usize,
    ) -> Result<(), VkError> {
        let pipes = if kv.head {
            &self.pipes.head
        } else {
            &self.pipes.kv
        };
        // the split kernel is written for the Bonsai shape: head size 256, six query heads per KV head
        if t > SMALL_ROWS || hd != 256 || nh != 6 * nkv {
            return self.d(
                rec,
                &pipes.attn,
                &[
                    Bind::all(q),
                    Bind::all(kv.kc),
                    Bind::all(kv.vc),
                    Bind::all(out),
                ],
                &pc(&[
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    pos0 as u32,
                    scale.to_bits(),
                    t as u32,
                ]),
                [nh as u32, t as u32, 1],
            );
        }
        let ns_max = self.max_ctx.div_ceil(ATTN_SPLIT);
        let ns = (pos0 + t).div_ceil(ATTN_SPLIT);
        let mut binds = vec![
            Bind::all(q),
            Bind::all(kv.kc),
            Bind::all(kv.vc),
            Bind::all(&self.sc.apart),
        ];
        binds.extend(kv.extra());
        self.d(
            rec,
            &pipes.split,
            &binds,
            &pc(&[
                nh as u32,
                nkv as u32,
                hd as u32,
                pos0 as u32,
                scale.to_bits(),
                t as u32,
                ns_max as u32,
            ]),
            [nkv as u32, t as u32, ns as u32],
        )?;
        self.d(
            rec,
            &self.pipes.attn_merge,
            &[Bind::all(&self.sc.apart), Bind::all(out)],
            &pc(&[nh as u32, hd as u32, pos0 as u32, ns_max as u32]),
            [nh as u32, t as u32, 1],
        )
    }

    fn rmsnorm(
        &self,
        rec: &mut Recorder,
        x: Bind<'_>,
        g: &Buffer,
        y: &Buffer,
        n: usize,
        rows: usize,
    ) -> Result<(), VkError> {
        let eps = self.model.hp.eps;
        self.d(
            rec,
            &self.pipes.rmsnorm,
            &[x, Bind::all(g), Bind::all(y)],
            &pc(&[n as u32, rows as u32, eps.to_bits()]),
            [rows as u32, 1, 1],
        )
    }

    fn hadamard(
        &self,
        rec: &mut Recorder,
        s: &Site,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
    ) -> Result<(), VkError> {
        let push = Self::hadamard_push(s, rows);
        self.d(
            rec,
            &self.pipes.hadamard,
            &[Bind::all(x), Bind::all(&s.signs), Bind::all(y)],
            &push,
            [(s.width / s.block) as u32, rows as u32, 1],
        )
    }

    /// `hadamard` then `quant` for `rows <= SMALL_ROWS` in one dispatch: `y` gets the f32 transform (the f32 matvecs read it), the int8
    /// activations land where `quant` puts them (`sc.xq8`, `sc.xmeta`). Bit-identical to the two dispatches (`tests/kernels.rs`).
    fn hadamard_quant(
        &self,
        rec: &mut Recorder,
        s: &Site,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
    ) -> Result<(), VkError> {
        let push = Self::hadamard_push(s, rows);
        self.d(
            rec,
            &self.pipes.hadamard_q8,
            &[
                Bind::all(x),
                Bind::all(&s.signs),
                Bind::all(&self.sc.xq8),
                Bind::all(&self.sc.xmeta),
                Bind::all(y),
            ],
            &push,
            [(s.width / s.block) as u32, rows as u32, 1],
        )
    }

    /// `rmsnorm` (`x` -> `xn`, weights `g`), then the Hadamard site and the int8 quantisation, in one dispatch for `rows <= SMALL_ROWS`
    /// (the norm's width is the site's). Bit-identical to the three dispatches (`tests/kernels.rs`).
    #[allow(
        clippy::too_many_arguments,
        reason = "the buffers of one fused dispatch"
    )]
    fn rmsnorm_hadamard_quant(
        &self,
        rec: &mut Recorder,
        s: &Site,
        (x, g, xn): (Bind<'_>, &Buffer, &Buffer),
        y: &Buffer,
        rows: usize,
    ) -> Result<(), VkError> {
        let mut push = Self::hadamard_push(s, rows);
        push.extend(self.model.hp.eps.to_bits().to_le_bytes());
        self.d(
            rec,
            &self.pipes.rmsnorm_hadamard_q8,
            &[
                x,
                Bind::all(&s.signs),
                Bind::all(&self.sc.xq8),
                Bind::all(&self.sc.xmeta),
                Bind::all(y),
                Bind::all(g),
                Bind::all(xn),
            ],
            &push,
            [(s.width / s.block) as u32, rows as u32, 1],
        )
    }

    /// [`Self::norm_prep`] of the residual sum `a + b`, which also lands in `sum` (the next residual add reads it): one dispatch
    /// for short rows (the norm kernel forms the sum itself, bit for bit what `add` writes), `add` then the norm otherwise.
    #[allow(
        clippy::too_many_arguments,
        reason = "the buffers of one add + norm + projection prelude"
    )]
    fn add_norm_prep(
        &self,
        rec: &mut Recorder,
        s: &Site,
        (a, b, sum): (&Buffer, &Buffer, &Buffer),
        (g, xn): (&Buffer, &Buffer),
        t: usize,
    ) -> Result<(), VkError> {
        if t > SMALL_ROWS || !self.join {
            self.add(rec, a, b, sum, t * s.width)?;
            return self.norm_prep(rec, s, (Bind::all(sum), g, xn), t);
        }
        let mut push = Self::hadamard_push(s, t);
        push.extend(self.model.hp.eps.to_bits().to_le_bytes());
        self.d(
            rec,
            &self.pipes.add_rmsnorm_hadamard_q8,
            &[
                Bind::all(a),
                Bind::all(&s.signs),
                Bind::all(&self.sc.xq8),
                Bind::all(&self.sc.xmeta),
                Bind::all(&self.sc.xh),
                Bind::all(g),
                Bind::all(xn),
                Bind::all(b),
                Bind::all(sum),
            ],
            &push,
            [(s.width / s.block) as u32, t as u32, 1],
        )
    }

    /// The norm in front of a folded projection, up to the quantised activations (`sc.xq8`/`xmeta` for short rows, `sc.xq` for a
    /// prompt chunk): `x` -> `xn`, then the Hadamard site. Short row counts fuse the norm into the site.
    #[allow(
        clippy::too_many_arguments,
        reason = "the buffers of one norm + projection"
    )]
    fn norm_prep(
        &self,
        rec: &mut Recorder,
        s: &Site,
        (x, g, xn): (Bind<'_>, &Buffer, &Buffer),
        t: usize,
    ) -> Result<(), VkError> {
        if t > SMALL_ROWS {
            self.rmsnorm(rec, x, g, xn, s.width, t)?;
            self.hadamard(rec, s, xn, &self.sc.xh, t)?;
            return self.to_f16(rec, Bind::all(&self.sc.xh), &self.sc.xq, t * s.width);
        }
        self.rmsnorm_hadamard_quant(rec, s, (x, g, xn), &self.sc.xh, t)
    }

    fn hadamard_push(s: &Site, rows: usize) -> Vec<u8> {
        let (hd, nk, rep) = s.perm.unwrap_or((0, 0, 0));
        let scale = 1.0 / (s.block as f32).sqrt();
        pc(&[
            s.width as u32,
            s.block as u32,
            rows as u32,
            1,
            hd as u32,
            nk as u32,
            rep as u32,
            scale.to_bits(),
        ])
    }

    /// Quantises `t` rows of `width` values of `x` to the int8 activations the small-row matvec reads.
    fn quant(&self, rec: &mut Recorder, x: &Buffer, t: usize, width: usize) -> Result<(), VkError> {
        let units = t * width / 32;
        self.d(
            rec,
            &self.pipes.quant,
            &[
                Bind::all(x),
                Bind::all(&self.sc.xq8),
                Bind::all(&self.sc.xmeta),
            ],
            &pc(&[units as u32]),
            [units.div_ceil(64) as u32, 1, 1],
        )
    }

    fn to_f16(&self, rec: &mut Recorder, x: Bind<'_>, y: &Buffer, n: usize) -> Result<(), VkError> {
        self.d(
            rec,
            &self.pipes.to_f16,
            &[x, Bind::all(y)],
            &pc(&[n as u32]),
            [n.div_ceil(256) as u32, 1, 1],
        )
    }

    /// `y[t][r] = sum_k x[t][k] * w[r][k]` for the first `t` rows. One token runs the matvec on the f32 activation `x32`; a chunk runs the
    /// matrix-core GEMM on the f16 activation `x16` (its tile padded to 64 rows).
    fn gemm(
        &self,
        rec: &mut Recorder,
        w: &Mat,
        x16: Bind<'_>,
        _x32: Bind<'_>,
        y: Bind<'_>,
        t: usize,
    ) -> Result<(), VkError> {
        if t <= SMALL_ROWS {
            // one token or a window: the weights are read once for all the rows; the activations were quantised by `quant`
            // (the native ternary kernel takes 32 rows per workgroup, four per subgroup)
            let (pipe, groups) = if w.ptq1 {
                (&self.pipes.matvec_ptq1[t - 1], w.n.div_ceil(32))
            } else {
                (&self.pipes.matvec_q8[t - 1], w.n / 8)
            };
            return self.d(
                rec,
                pipe,
                &[
                    Bind::all(&w.buf),
                    Bind::all(&self.sc.xq8),
                    Bind::all(&self.sc.xmeta),
                    y,
                ],
                &pc(&[w.n as u32, w.k as u32]),
                [groups as u32, 1, 1],
            );
        }
        // 65 rows or more: the 128-token tile (a dequantised weight tile serves twice the tokens)
        let wide = t > 64;
        let bm = if wide { 128 } else { 64 };
        let mpad = t.div_ceil(bm) * bm;
        self.d(
            rec,
            match (w.ptq1, wide) {
                (true, true) => &self.pipes.gemm_ptq1_128,
                (true, false) => &self.pipes.gemm_ptq1,
                (false, true) => &self.pipes.gemm128,
                (false, false) => &self.pipes.gemm,
            },
            &[Bind::all(&w.buf), x16, y],
            &pc(&[mpad as u32, w.n as u32, w.k as u32]),
            [(w.n / 64) as u32, (mpad / bm) as u32, 1],
        )
    }

    fn add(
        &self,
        rec: &mut Recorder,
        a: &Buffer,
        b: &Buffer,
        o: &Buffer,
        n: usize,
    ) -> Result<(), VkError> {
        self.d(
            rec,
            &self.pipes.add,
            &[Bind::all(a), Bind::all(b), Bind::all(o)],
            &pc(&[n as u32]),
            [n.div_ceil(64) as u32, 1, 1],
        )
    }

    /// Hadamard site, f16 conversion and GEMM: the shape every folded projection takes.
    fn project(
        &self,
        rec: &mut Recorder,
        s: &Site,
        x: &Buffer,
        w: &Mat,
        y: &Buffer,
        t: usize,
    ) -> Result<(), VkError> {
        if t > SMALL_ROWS {
            self.hadamard(rec, s, x, &self.sc.xh, t)?;
            self.to_f16(rec, Bind::all(&self.sc.xh), &self.sc.xq, t * s.width)?;
        } else {
            self.hadamard_quant(rec, s, x, &self.sc.xh, t)?;
        }
        self.gemm(
            rec,
            w,
            Bind::all(&self.sc.xq),
            Bind::all(&self.sc.xh),
            Bind::all(y),
            t,
        )
    }

    fn record(
        &self,
        rec: &mut Recorder,
        t: usize,
        pos0: usize,
        head_rows: usize,
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let (e, sc) = (hp.n_embd, &self.sc);
        self.vk.copy_range(
            rec,
            Bind::all(sc.hin.buffer()),
            Bind::all(&sc.res),
            4 * (t * e) as u64,
        );
        self.vk.barrier(rec);
        let [s_norm, s_att, s_ssm, s_ffn] = &self.sites;
        // the previous layer's closing residual add, folded into this layer's first norm (short rows only)
        let mut pending = false;
        let n_layers = self.layers.len();
        for (li, l) in self.layers.iter().enumerate() {
            let attn_in = (Bind::all(&sc.res), &l.attn_norm, &sc.cur);
            let first_norm = |rec: &mut Recorder| {
                if pending {
                    self.add_norm_prep(
                        rec,
                        s_norm,
                        (&sc.ffn, &sc.h, &sc.res),
                        (&l.attn_norm, &sc.cur),
                        t,
                    )
                } else {
                    self.norm_prep(rec, s_norm, attn_in.clone(), t)
                }
            };
            match &l.mixer {
                Mixer::Delta {
                    qkv,
                    z,
                    out,
                    alpha,
                    beta,
                    conv_w,
                    dt_bias,
                    a_gain,
                    norm,
                    hist,
                    state,
                    hist_snap,
                    state_snap,
                    ..
                } => {
                    let (cd, nv) = (hp.linear.conv_dim(), hp.linear.n_v_heads);
                    // a window (a few rows) saves a rewind point after each of its rows but the last
                    let snap = if t <= SNAP_ROWS + 1 { t - 1 } else { 0 } as u32;
                    first_norm(rec)?;
                    // the qkv and z projections read the same transformed activation (xh/xq) and the two gate matrices the normed one
                    // (cur); the four write distinct buffers, so one barrier serves them all
                    self.joined(rec, |rec| {
                        for (w, y) in [(qkv, &sc.qkv_rows), (z, &sc.z_rows)] {
                            self.gemm(
                                rec,
                                w,
                                Bind::all(&sc.xq),
                                Bind::all(&sc.xh),
                                Bind::all(y),
                                t,
                            )?;
                        }
                        for (w, y) in [(alpha, &sc.alpha), (beta, &sc.beta)] {
                            // a prompt chunk reads each activation row once for four weight rows
                            let four = t > SMALL_ROWS && nv % 4 == 0;
                            self.d(
                                rec,
                                if four {
                                    &self.pipes.mv32_r4
                                } else {
                                    &self.pipes.mv32
                                },
                                &[Bind::all(w), Bind::all(&sc.cur), Bind::all(y)],
                                &pc(&[nv as u32, e as u32, t as u32]),
                                [(if four { nv / 4 } else { nv }) as u32, t as u32, 1],
                            )?;
                        }
                        Ok(())
                    })?;
                    let ck = hp.linear.conv_kernel;
                    // the decay and beta of every value head (reads only the alpha/beta projections: independent of the conv)
                    let gates = |rec: &mut Recorder| {
                        self.d(
                            rec,
                            &self.pipes.gates,
                            &[
                                Bind::all(&sc.beta),
                                Bind::all(&sc.alpha),
                                Bind::all(dt_bias),
                                Bind::all(a_gain),
                                Bind::all(&sc.gb),
                            ],
                            &pc(&[nv as u32, t as u32]),
                            [(nv * t).div_ceil(64) as u32, 1, 1],
                        )
                    };
                    if snap == 0 && t + 1 >= ck && ck >= 2 {
                        // a prompt chunk: tokens are independent given the history, then the history moves to the chunk's last rows
                        let pcv = pc(&[cd as u32, ck as u32, t as u32]);
                        self.d(
                            rec,
                            &self.pipes.conv_par,
                            &[
                                Bind::all(hist),
                                Bind::all(&sc.qkv_rows),
                                Bind::all(conv_w),
                                Bind::all(&sc.conv_out),
                            ],
                            &pcv,
                            [cd.div_ceil(64) as u32, t as u32, 1],
                        )?;
                        self.d(
                            rec,
                            &self.pipes.conv_hist,
                            &[Bind::all(hist), Bind::all(&sc.qkv_rows)],
                            &pcv,
                            [cd.div_ceil(64) as u32, 1, 1],
                        )?;
                        gates(rec)?;
                    } else {
                        self.joined(rec, |rec| {
                            self.d(
                                rec,
                                &self.pipes.conv,
                                &[
                                    Bind::all(hist),
                                    Bind::all(&sc.qkv_rows),
                                    Bind::all(conv_w),
                                    Bind::all(&sc.conv_out),
                                    Bind::all(hist_snap),
                                ],
                                &pc(&[cd as u32, ck as u32, t as u32, snap]),
                                [cd.div_ceil(64) as u32, 1, 1],
                            )?;
                            gates(rec)
                        })?;
                    }
                    let gp = pc(&[
                        hp.linear.n_k_heads as u32,
                        nv as u32,
                        t as u32,
                        hp.eps.to_bits(),
                        snap,
                    ]);
                    let mut gated = false;
                    if snap == 0 && t > SMALL_ROWS && hp.linear.head_dim == 128 {
                        // a prompt chunk: normalise q and k of every token in parallel, then the recurrence with one barrier per token
                        self.d(
                            rec,
                            &self.pipes.gdn_norm,
                            &[Bind::all(&sc.conv_out), Bind::all(&sc.gdn_nrm)],
                            &gp,
                            [hp.linear.n_k_heads as u32, t as u32, 1],
                        )?;
                        self.d(
                            rec,
                            &self.pipes.gdn_pre,
                            &[
                                Bind::all(state),
                                Bind::all(&sc.gdn_nrm),
                                Bind::all(&sc.conv_out),
                                Bind::all(&sc.gb),
                                Bind::all(&sc.o),
                            ],
                            &gp,
                            [nv as u32, 1, 1],
                        )?;
                    } else {
                        // the recurrence and the gated head norm of its output rows in one dispatch
                        self.d(
                            rec,
                            &self.pipes.gdn_gate,
                            &[
                                Bind::all(state),
                                Bind::all(&sc.conv_out),
                                Bind::all(&sc.gb),
                                Bind::all(&sc.o),
                                Bind::all(state_snap),
                                Bind::all(&sc.z_rows),
                                Bind::all(norm),
                                Bind::all(&sc.normed),
                            ],
                            &gp,
                            [nv as u32, 1, 1],
                        )?;
                        gated = true;
                    }
                    if !gated {
                        self.d(
                            rec,
                            &self.pipes.head_gate,
                            &[
                                Bind::all(&sc.o),
                                Bind::all(&sc.z_rows),
                                Bind::all(norm),
                                Bind::all(&sc.normed),
                            ],
                            &pc(&[1, hp.eps.to_bits()]),
                            [(t * nv) as u32, 1, 1],
                        )?;
                    }
                    self.project(rec, s_ssm, &sc.normed, out, &sc.mixed, t)?;
                }
                Mixer::Attn {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    kc,
                    vc,
                    ks,
                    vs,
                } => {
                    let (nh, nkv, hdim) = (hp.n_head, hp.n_head_kv, hp.head_dim);
                    let (qdim, kvdim) = (nh * hdim, nkv * hdim);
                    first_norm(rec)?;
                    self.joined(rec, |rec| {
                        for (w, y) in [(q, &sc.qfull), (k, &sc.kraw), (v, &sc.vraw)] {
                            self.gemm(
                                rec,
                                w,
                                Bind::all(&sc.xq),
                                Bind::all(&sc.xh),
                                Bind::all(y),
                                t,
                            )?;
                        }
                        Ok(())
                    })?;
                    self.d(
                        rec,
                        &self.pipes.split,
                        &[
                            Bind::all(&sc.qfull),
                            Bind::all(&sc.qraw),
                            Bind::all(&sc.gate),
                        ],
                        &pc(&[nh as u32, hdim as u32, t as u32]),
                        [(t * qdim).div_ceil(64) as u32, 1, 1],
                    )?;
                    self.rmsnorm(rec, Bind::all(&sc.qraw), q_norm, &sc.qn, hdim, t * nh)?;
                    self.rmsnorm(rec, Bind::all(&sc.kraw), k_norm, &sc.kn, hdim, t * nkv)?;
                    let rp = |rows: usize, stride: usize, pos: usize| {
                        pc(&[
                            rows as u32,
                            hdim as u32,
                            hp.n_rot as u32,
                            stride as u32,
                            pos as u32,
                            t as u32,
                        ])
                    };
                    self.d(
                        rec,
                        &self.pipes.rope,
                        &[
                            Bind::all(&sc.qn),
                            Bind::all(sc.cs.buffer()),
                            Bind::all(&sc.qrot),
                        ],
                        &rp(nh, qdim, 0),
                        [(t * qdim).div_ceil(64) as u32, 1, 1],
                    )?;
                    if self.kv.scaled() {
                        // rope into f32 rows, then quantise K and V rows into the int8 cache with their scales
                        self.d(
                            rec,
                            &self.pipes.kv.rope_k,
                            &[
                                Bind::all(&sc.kn),
                                Bind::all(sc.cs.buffer()),
                                Bind::all(&sc.krot),
                            ],
                            // the scratch is indexed from 0 (the rope's last argument is the output cell offset, as for Q)
                            &rp(nkv, kvdim, 0),
                            [(t * kvdim).div_ceil(64) as u32, 1, 1],
                        )?;
                        for (src, cells, scales, store) in [
                            (&sc.krot, kc, ks, &self.pipes.kv_store),
                            (&sc.vraw, vc, vs, &self.pipes.kv_store_v),
                        ] {
                            self.d(
                                rec,
                                store,
                                &[Bind::all(src), Bind::all(cells), Bind::all(scales)],
                                &pc(&[nkv as u32, pos0 as u32]),
                                [(t * nkv) as u32, 1, 1],
                            )?;
                        }
                    } else {
                        self.d(
                            rec,
                            &self.pipes.kv.rope_k,
                            &[Bind::all(&sc.kn), Bind::all(sc.cs.buffer()), Bind::all(kc)],
                            &rp(nkv, kvdim, pos0),
                            [(t * kvdim).div_ceil(64) as u32, 1, 1],
                        )?;
                        self.d(
                            rec,
                            &self.pipes.kv.copy_rows,
                            &[Bind::all(&sc.vraw), Bind::all(vc)],
                            &pc(&[(t * kvdim) as u32, kvdim as u32, pos0 as u32]),
                            [(t * kvdim).div_ceil(256) as u32, 1, 1],
                        )?;
                    }
                    let kvv = KvView {
                        kc,
                        vc,
                        scales: self.kv.scaled().then_some((ks, vs)),
                        head: false,
                    };
                    let scale = 1.0 / (hdim as f32).sqrt();
                    // up to SMALL_ROWS rows (a verify window) run the same scalar kernel as one token, so a window row is bit-identical to the
                    // single step the text would otherwise have taken (drafts must never change the output)
                    if t > SMALL_ROWS && hdim == 256 && nh % nkv == 0 {
                        let g = nh / nkv;
                        let (r, rpad) = (t * g, (t * g).div_ceil(128) * 128);
                        let pk = pc(&[nh as u32, nkv as u32, hdim as u32, t as u32, rpad as u32]);
                        self.d(
                            rec,
                            &self.pipes.q_pack,
                            &[Bind::all(&sc.qrot), Bind::all(&sc.qg)],
                            &pk,
                            [(nkv * rpad * hdim).div_ceil(256) as u32, 1, 1],
                        )?;
                        self.attn_coop_rows(
                            rec,
                            (&sc.qg, kvv, &sc.og),
                            (nh, nkv),
                            (pos0, t, r, rpad),
                            scale,
                        )?;
                        self.d(
                            rec,
                            &self.pipes.attn_unpack,
                            &[Bind::all(&sc.og), Bind::all(&sc.gate), Bind::all(&sc.att)],
                            &pk,
                            [(t * qdim).div_ceil(256) as u32, 1, 1],
                        )?;
                    } else {
                        self.attn_rows(
                            rec,
                            (&sc.qrot, kvv, &sc.att),
                            (nh, nkv, hdim),
                            pos0,
                            scale,
                            t,
                        )?;
                        self.d(
                            rec,
                            &self.pipes.sgate,
                            &[Bind::all(&sc.att), Bind::all(&sc.gate)],
                            &pc(&[(t * qdim) as u32]),
                            [(t * qdim).div_ceil(64) as u32, 1, 1],
                        )?;
                    }
                    self.project(rec, s_att, &sc.att, o, &sc.mixed, t)?;
                }
            }
            self.add_norm_prep(
                rec,
                s_norm,
                (&sc.mixed, &sc.res, &sc.h),
                (&l.post_norm, &sc.cur2),
                t,
            )?;
            self.joined(rec, |rec| {
                for (w, y) in [(&l.gate, &sc.g), (&l.up, &sc.u)] {
                    self.gemm(
                        rec,
                        w,
                        Bind::all(&sc.xq),
                        Bind::all(&sc.xh),
                        Bind::all(y),
                        t,
                    )?;
                }
                Ok(())
            })?;
            let nff = hp.n_ff;
            if t > SMALL_ROWS {
                self.d(
                    rec,
                    &self.pipes.silu_mul,
                    &[Bind::all(&sc.g), Bind::all(&sc.u), Bind::all(&sc.act)],
                    &pc(&[(t * nff) as u32]),
                    [(t * nff).div_ceil(64) as u32, 1, 1],
                )?;
                self.project(rec, s_ffn, &sc.act, &l.down, &sc.ffn, t)?;
            } else {
                // short rows: the activation is formed inside the Hadamard site, bit for bit what `silu_mul` writes
                self.d(
                    rec,
                    &self.pipes.silu_hadamard_q8,
                    &[
                        Bind::all(&sc.g),
                        Bind::all(&s_ffn.signs),
                        Bind::all(&sc.xq8),
                        Bind::all(&sc.xmeta),
                        Bind::all(&sc.xh),
                        Bind::all(&sc.u),
                    ],
                    &Self::hadamard_push(s_ffn, t),
                    [(s_ffn.width / s_ffn.block) as u32, t as u32, 1],
                )?;
                self.gemm(
                    rec,
                    &l.down,
                    Bind::all(&sc.xq),
                    Bind::all(&sc.xh),
                    Bind::all(&sc.ffn),
                    t,
                )?;
            }
            if li + 1 < n_layers && t <= SMALL_ROWS && self.join {
                pending = true;
            } else {
                pending = false;
                self.add(rec, &sc.ffn, &sc.h, &sc.res, t * e)?;
            }
        }
        if let Some(m) = &self.mtp {
            // the draft head's pending rows: the final normed hidden state of every position of the chunk
            let at = self.rec_at.get();
            self.rmsnorm(rec, Bind::all(&sc.res), &self.out_norm, &sc.cur, e, t)?;
            let rb = 4 * e as u64;
            self.vk.copy_range(
                rec,
                Bind::range(&sc.cur, 0, t as u64 * rb),
                Bind::range(&m.pend_h, at as u64 * rb, t as u64 * rb),
                t as u64 * rb,
            );
            self.vk.barrier(rec);
        }
        if head_rows > 0 {
            let n = head_rows;
            let tail = Bind::range(&sc.res, 4 * ((t - n) * e) as u64, 4 * (n * e) as u64);
            let hs = &self.head_site;
            if n > SMALL_ROWS {
                self.rmsnorm(rec, tail, &self.out_norm, &sc.cur, e, n)?;
                self.hadamard(rec, hs, &sc.cur, &sc.xh, n)?;
                self.to_f16(rec, Bind::all(&sc.xh), &sc.xq, n * hs.width)?;
            } else {
                let head_in = (tail, &self.out_norm, &sc.cur);
                self.rmsnorm_hadamard_quant(rec, hs, head_in, &sc.xh, n)?;
            }
            self.gemm(
                rec,
                &self.head,
                Bind::all(&sc.xq),
                Bind::all(&sc.xh),
                Bind::all(&sc.logits),
                n,
            )?;
            self.vk.copy_range(
                rec,
                Bind::all(&sc.logits),
                Bind::all(sc.hout.buffer()),
                4 * (n * self.model.hp.n_vocab) as u64,
            );
            self.vk.barrier(rec);
        }
        Ok(())
    }
}
