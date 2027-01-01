//! `qwen4exp` on the native Vulkan layer (port of `strata-gpu`'s Qwen4 modules, spec S19-R093; ADR 0061 item 1).
//!
//! Decode (`step`) and token-batched prefill (`prefill`, up to [`CHUNK`] rows) run the whole model on the device:
//! F32/BF16/F16 weights dequantised to f32 (with input rounding through `round_act`), exact Q8_0 and GLSL int-dot
//! k-quant/IQ matvecs (`quant_q8_0`/`quant_q8_k` activation quantisation on the device), the rust-gpu HC/PLE/delta/
//! attention/router/MoE kernels, QSA indexer with radix cell selection and cell-list attention, a fixed-slot expert
//! pool in segment buffers (`device.expert_segment_mib` sized) with an LRU, an optional decode-only CPU expert pool,
//! a host-memory expert LRU behind it, and optional profile preload. State round
//! trips through the CPU `qwen4` slot kind; mark/rollback and per-token residual streams serve verify windows and the
//! MTP draft head. Evidence and limits: `ai-docs/research/vulkan-engines.md`.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use strata_engine::metrics::CpuPoolCounts;

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::deltanet::LinearState;
use strata_engine::linear::Matrix;
use strata_engine::model::LayerState;
use strata_engine::model4::{Hp4, Qwen4Exp, SeqState4};
use strata_engine::moe::ExpertSet;
use strata_engine::ops::silu_mul;
use strata_engine::qsa::IndexCache;
use strata_engine::rope::{Sections, pair_on_extra_track};
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::qwen4_host_cache::{HostCache, HostExpert};

use crate::weights::{
    MatGeom, PreparedKind, PreparedMat, WKind, f32s, kquant_tables_words, mat_geom, prep_rows,
    row_bytes,
};
use crate::{
    Bind, Buffer, HostBuffer, KvKind, Pending, Pipeline, Recorder, Signal, VkError, Vulkan,
    rust_shader, shader,
};

/// The persistent spinning pool for the CPU-miss expert work: `STRATA_Q4_SPIN_THREADS` helpers, else one fewer than the
/// configured worker count capped at seven (the caller works too, so the default is eight threads: the 8-16 thread
/// plateau of the row kernels minus rayon's per-region wake cost). Created on the first CPU miss.
fn cpu_miss_pool() -> &'static strata_engine::spin_pool::SpinPool {
    static POOL: std::sync::OnceLock<strata_engine::spin_pool::SpinPool> =
        std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = strata_gguf::switch::number::<usize>("STRATA_Q4_SPIN_THREADS")
            .unwrap_or_else(|| strata_engine::threads::workers().saturating_sub(1).min(7));
        strata_engine::spin_pool::SpinPool::new(n)
    })
}

/// The persistent coordinator thread that runs one decode layer's CPU-miss expert job while the main thread records
/// and submits the layer's GPU chain.
fn cpu_job_coordinator() -> &'static strata_engine::spin_pool::Coordinator {
    static COORD: std::sync::OnceLock<strata_engine::spin_pool::Coordinator> =
        std::sync::OnceLock::new();
    COORD.get_or_init(strata_engine::spin_pool::Coordinator::new)
}

/// The most prompt rows one prefill chunk carries; scratch is sized for it.
pub const CHUNK: usize = 4096;

/// The chunk size used when the longer 2,048-row chunk would not fit the long-context VRAM cap.
const LONG_CHUNK: usize = 512;

/// The longest context that prefills layer-major (the largest one measured on the real file). The server keeps free
/// card memory for that path up to the same context.
pub const LAYER_MAJOR_MAX_CTX: usize = 131_072;

/// The layer-major macro chunks, tallest first: `(residual cap in bytes, most rows)`. A taller one stages each expert
/// once for more tokens (2.9x against 512-row chunks at 128k on the real file, against 1.5x for the smaller one).
const MACRO_CHUNKS: [(usize, usize); 2] = [(768 << 20, 24_576), (384 << 20, 12_288)];

/// The layer-major macro-chunk height on a card with `free` bytes (unknown: the smallest), for a residual of
/// `row_bytes` a row, expert staging that still has to grow by `stage_growth` bytes and the engine's `chunk` rows. The
/// tallest of [`MACRO_CHUNKS`] whose scratch is free; `None` when none is.
fn macro_rows_for(
    free: Option<u64>,
    stage_growth: u64,
    row_bytes: usize,
    chunk: usize,
) -> Option<usize> {
    let rows = |&(cap, most): &(usize, usize)| (cap / row_bytes.max(1)).clamp(chunk, most);
    match free {
        None => MACRO_CHUNKS.last().map(rows),
        Some(free) => MACRO_CHUNKS
            .iter()
            .find(|&&(cap, _)| free >= (cap as u64).saturating_add(stage_growth))
            .map(rows),
    }
}

/// The prompt chunk height for a model, context, expert-cache budget and the card's free device memory before the
/// cache is allocated: production-width models take 2,048 rows while the context is up to 16k and either the cache
/// fits a ~7-8 GiB budget or the free memory leaves room for the cache plus the 2,048-row scratch (the governed
/// budget on a 16 GiB card can cross 8 GiB as desktop memory changes, and the cliff to 512 rows would slow prefill
/// by a third); 1,024 rows up to 32k/8 GiB, and 512 rows at longer contexts or when neither fits. The synthetic
/// narrow fixtures keep 512 rows.
fn chunk_rows_for(
    hp: &Hp4,
    max_ctx: usize,
    expert_cache_bytes: u64,
    free_bytes: Option<u64>,
) -> usize {
    if hp.n_embd < 1024 {
        return LONG_CHUNK;
    }
    let room_2048 =
        free_bytes.is_some_and(|free| free >= expert_cache_bytes.saturating_add(3u64 << 30));
    if max_ctx <= 8192 && expert_cache_bytes <= (7u64 << 30) {
        CHUNK.min(max_ctx.max(LONG_CHUNK))
    } else if max_ctx <= 16384 && (expert_cache_bytes <= (8u64 << 30) || room_2048) {
        2048.min(max_ctx.max(LONG_CHUNK))
    } else if max_ctx <= 32768 && expert_cache_bytes <= (8u64 << 30) {
        1024.min(max_ctx.max(LONG_CHUNK))
    } else {
        LONG_CHUNK
    }
}

/// The cooperative-matrix prompt attention's most cell splits (same cap as the Bonsai engine).
const COOP_SPLITS_MAX: usize = 8;

/// Logits and/or residual stream of a step or chunk (`None` for the part not asked for).
type LogitsAndResidual = (Option<Vec<f32>>, Option<Vec<f32>>);

/// How a matrix's weights are held on the device.
enum MatData {
    /// Exact f32 values, row-major.
    F32(Buffer),
    /// Q8_0 weights repacked to the 9-word device layout (f32 scale bits + 32 int8 bytes per block).
    Q8_0(Buffer),
    /// Raw GGUF blocks of a k-quant/IQ kind (`0` Q4_K, `1` Q5_K, `2` Q6_K, `3` IQ4_XS, `4` IQ4_NL), padded a word
    /// past the end for unaligned block reads.
    Quant(Buffer, u32),
}

/// A weight matrix held in one device form, `rows x cols`, plus the input-rounding mode of its source type (`0` F16,
/// `1` BF16, `None` no rounding) for the f32 form.
struct Mat {
    rows: usize,
    cols: usize,
    round: Option<u32>,
    data: MatData,
}

impl Mat {
    fn as_ref(&self) -> MatRef<'_> {
        let (buffer, kind) = match &self.data {
            MatData::F32(b) => (b, WKind::F32),
            MatData::Q8_0(b) => (b, WKind::Q8_0),
            MatData::Quant(b, k) => (b, WKind::Quant(*k)),
        };
        MatRef {
            rows: self.rows,
            cols: self.cols,
            round: self.round,
            offset: 0,
            len: buffer.size(),
            buffer,
            kind,
        }
    }
}

/// A hyper-connection block's weights.
struct HcW {
    norm: Buffer,
    down: Mat,
    up: Mat,
    inject: Option<Mat>,
}

/// The per-layer-embedding block's weights and persistent convolution history.
struct PleW {
    key: Mat,
    value: Mat,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv_w: Buffer,
    hist: Buffer,
    hist_mark: Buffer,
    kern: usize,
    dil: usize,
}

/// One layer's weights.
struct LayerW {
    hc_attn: HcW,
    hc_ffn: HcW,
    mixer: MixerW,
    moe: MoeW,
    ple: Option<PleW>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "a layer holds one mixer; boxing adds an allocation with no measurable size need yet"
)]
enum MixerW {
    Delta {
        qkv: Mat,
        gate: Mat,
        beta: Mat,
        alpha: Mat,
        conv_w: Buffer,
        dt_bias: Buffer,
        a_gain: Buffer,
        norm: Buffer,
        out: Mat,
        /// Conv history `[kernel-1][conv_dim]`, persistent on the device.
        hist: Buffer,
        /// Recurrent state `[n_v][head_dim][head_dim]`, persistent on the device.
        state: Buffer,
        /// Device-side rollback shadows of `hist` and `state`.
        hist_mark: Buffer,
        state_mark: Buffer,
    },
    Attn {
        q: Mat,
        k: Mat,
        v: Mat,
        o: Mat,
        q_norm: Buffer,
        k_norm: Buffer,
        /// KV caches `[max_ctx][n_kv][head_dim]` (f32, f16, int8 or 4-bit), persistent on the device.
        kc: Buffer,
        vc: Buffer,
        /// Per-(cell, KV head) scales of the quantised formats (int8/q4/k8v4), one buffer per side.
        ks: Option<Buffer>,
        vs: Option<Buffer>,
        qsa: Option<QsaW>,
    },
}

/// One attention layer's QSA indexer weights and persistent caches.
struct QsaW {
    q_proj: Mat,
    k_proj: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    raw: Buffer,
    pooled: Buffer,
    scores: Buffer,
    cells: Buffer,
    n_head: usize,
    dim: usize,
    top_k: usize,
    ratio: usize,
    max_blocks: usize,
}

/// Where one layer's routed expert matrices live in the GGUF (loaded on demand into the expert cache).
struct ExpertSpec {
    gate: String,
    up: String,
    down: String,
    e: usize,
    ff: usize,
    nexp: usize,
}

/// The activation quantisation format a weight kind's matvec reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ActFmt {
    Q8_0,
    Q8K,
}

fn act_fmt(kind: WKind) -> Option<ActFmt> {
    match kind {
        WKind::Q8_0 => Some(ActFmt::Q8_0),
        WKind::Quant(4) => Some(ActFmt::Q8_0),
        WKind::Quant(_) => Some(ActFmt::Q8K),
        WKind::F32 => None,
    }
}

/// The geometry of one layer's three routed-expert matrices.
#[derive(Clone, Copy)]
struct ExpertGeom {
    mats: [MatGeom; 3],
    /// Stored GGUF bytes of the three matrices of one expert (the read counter's unit, as the HIP account).
    stored_total: u64,
}

/// A borrowed view of one weight matrix: a whole buffer or one slot of the expert store.
#[derive(Clone, Copy)]
struct MatRef<'a> {
    rows: usize,
    cols: usize,
    round: Option<u32>,
    offset: u64,
    len: u64,
    buffer: &'a Buffer,
    kind: WKind,
}

/// One device segment of the expert slot pool: `slots` consecutive slots starting at linear slot `base`.
struct Segment {
    buf: Buffer,
    base: usize,
    slots: usize,
    /// Byte layout of one expert slot in this segment.
    layout: SlotLayout,
    /// Index into `ExpertCache::classes`.
    class: usize,
}

/// Byte layout of one expert's three matrices in a slot: each matrix starts at a storage-binding-aligned offset.
#[derive(Clone, Copy, PartialEq, Eq)]
struct SlotLayout {
    offsets: [u64; 3],
    bytes: u64,
}

/// The routed experts on the device: a pool of slots in segment buffers (one size class per distinct per-layer matrix
/// layout, three matrices per slot), with an LRU eviction and a host read on a miss. A miss uploads all selected
/// experts of a layer in one submission.
struct ExpertCache {
    /// `(layer * n_expert + expert) -> slot`, or `None` when the expert is not resident.
    slot_of: Vec<Option<usize>>,
    /// Which expert occupies each slot.
    slot_contents: Vec<Option<(u16, u16)>>,
    /// Slot index -> size class, for matching layers to compatible slots.
    slot_class: Vec<usize>,
    /// Last use tick of each slot.
    used: Vec<u64>,
    /// Device segments, whose bases are consecutive linear slot indices.
    segments: Vec<Segment>,
    per_segment: usize,
    capacity: usize,
    /// Slots of each size class (sum of its segments).
    class_slots: Vec<usize>,
    total_experts: usize,
    n_expert: usize,
    min_slots: usize,
    /// Largest slot size (reporting and error messages); `classes` holds each layout.
    slot_bytes: u64,
    classes: Vec<SlotLayout>,
    layer_class: Vec<usize>,
    layer_layouts: Vec<SlotLayout>,
    segment_bytes: Option<u64>,
    budget: u64,
    resident: usize,
    bytes: u64,
    tick: u64,
    hits: u64,
    misses: u64,
    read_bytes: u64,
}

/// Plans the per-class slot counts under `budget`: every class first gets `min_slots` (as far as the budget allows),
/// then the remaining budget is shared in proportion to the layers' demand (`count * slot bytes`) so every layer class
/// keeps the same share of its experts resident, with any capped class's surplus going to the others and leftover
/// bytes filling a smaller-slot class for maximum capacity.
fn plan_class_slots(
    budget: u64,
    n_expert: usize,
    min_slots: usize,
    classes: &[SlotLayout],
    layer_class: &[usize],
) -> Vec<usize> {
    let n_class = classes.len();
    let mut caps = vec![0usize; n_class];
    if n_class == 0 || budget == 0 {
        return caps;
    }
    let counts: Vec<usize> = (0..n_class)
        .map(|c| layer_class.iter().filter(|&&lc| lc == c).count().max(1))
        .collect();
    let totals: Vec<usize> = counts
        .iter()
        .map(|&count| count.saturating_mul(n_expert))
        .collect();
    let mut spent = 0u128;
    let budget = u128::from(budget);
    let floor_bytes: u128 = (0..n_class)
        .map(|c| u128::from(min_slots.min(totals[c]) as u64) * u128::from(classes[c].bytes))
        .sum();
    if floor_bytes <= budget {
        for c in 0..n_class {
            caps[c] = min_slots.min(totals[c]);
            spent += caps[c] as u128 * u128::from(classes[c].bytes);
        }
    }
    let mut open: Vec<usize> = (0..n_class)
        .filter(|&c| caps[c] < totals[c] && classes[c].bytes > 0)
        .collect();
    let mut rem = budget.saturating_sub(spent);
    loop {
        if rem == 0 || open.is_empty() {
            break;
        }
        let open_demand: u128 = open
            .iter()
            .map(|&c| counts[c] as u128 * u128::from(classes[c].bytes))
            .sum();
        if open_demand == 0 {
            break;
        }
        let mut spent_here = 0u128;
        let mut still_open = Vec::new();
        for &c in &open {
            let share_slots = rem * counts[c] as u128 / open_demand;
            let room = totals[c].saturating_sub(caps[c]);
            let give = (share_slots as usize).min(room);
            if give > 0 {
                let cost = give as u128 * u128::from(classes[c].bytes);
                if cost <= rem {
                    caps[c] += give;
                    spent_here += cost;
                }
            }
            if caps[c] < totals[c] {
                still_open.push(c);
            }
        }
        if spent_here == 0 {
            break;
        }
        rem -= spent_here;
        open = still_open;
    }
    // Integer shares leave less than one slot per class behind: fill the cheapest slot classes first.
    loop {
        let mut best: Option<(usize, u64)> = None;
        for c in 0..n_class {
            let bytes = classes[c].bytes;
            if caps[c] < totals[c]
                && bytes > 0
                && u128::from(bytes) <= rem
                && best.is_none_or(|(_, b)| bytes < b)
            {
                best = Some((c, bytes));
            }
        }
        let Some((c, bytes)) = best else {
            break;
        };
        caps[c] += 1;
        rem -= u128::from(bytes);
    }
    caps
}

fn build_expert_segments(
    vk: &Vulkan,
    budget: u64,
    n_expert: usize,
    min_slots: usize,
    classes: &[SlotLayout],
    layer_class: &[usize],
    segment_bytes: Option<u64>,
) -> Result<(Vec<Segment>, usize, usize, Vec<usize>), VkError> {
    let caps = plan_class_slots(budget, n_expert, min_slots, classes, layer_class);
    let mut segments = Vec::new();
    let mut base = 0usize;
    let mut per_segment = 1usize;
    for (class, layout) in classes.iter().enumerate() {
        let count = layer_class.iter().filter(|&&c| c == class).count().max(1);
        let total_c = count.saturating_mul(n_expert);
        let capacity_c = caps[class];
        let seg_c = if let Some(bytes) = segment_bytes {
            (bytes / layout.bytes.max(1))
                .max(1)
                .min(total_c.max(1) as u64) as usize
        } else {
            let seg_budget = (512u64 << 20) / layout.bytes.max(1);
            let seg_cap = 64u64.min((total_c / 4).max(1) as u64).max(1);
            seg_budget.clamp(1, seg_cap) as usize
        };
        if class == 0 {
            per_segment = seg_c;
        }
        let mut made = 0usize;
        while made < capacity_c {
            let n = (capacity_c - made).min(seg_c);
            let size = (n as u64)
                .checked_mul(layout.bytes)
                .ok_or_else(|| VkError::new("expert segment size overflows".into()))?;
            segments.push(Segment {
                buf: vk.buffer(size)?,
                base,
                slots: n,
                layout: *layout,
                class,
            });
            base += n;
            made += n;
        }
    }
    Ok((segments, base, per_segment, caps))
}

impl ExpertCache {
    #[allow(
        clippy::too_many_arguments,
        reason = "the cache geometry is validated by the caller once (per-layer layouts and segment bytes)"
    )]
    fn new(
        vk: &Vulkan,
        budget: u64,
        total_experts: usize,
        n_expert: usize,
        min_slots: usize,
        layer_layouts: &[SlotLayout],
        segment_bytes: Option<u64>,
    ) -> Result<Self, VkError> {
        let mut classes: Vec<SlotLayout> = Vec::new();
        let mut layer_class = Vec::with_capacity(layer_layouts.len());
        for layout in layer_layouts {
            let class = classes.iter().position(|c| c == layout).unwrap_or_else(|| {
                classes.push(*layout);
                classes.len() - 1
            });
            layer_class.push(class);
        }
        let (segments, capacity, per_segment, class_slots) = build_expert_segments(
            vk,
            budget,
            n_expert,
            min_slots,
            &classes,
            &layer_class,
            segment_bytes,
        )?;
        let mut slot_class = Vec::with_capacity(capacity);
        for seg in &segments {
            slot_class.extend(std::iter::repeat_n(seg.class, seg.slots));
        }
        let slot_bytes = classes.iter().map(|c| c.bytes).max().unwrap_or(0);
        Ok(Self {
            slot_of: vec![None; total_experts],
            slot_contents: vec![None; total_experts],
            slot_class,
            used: vec![0; total_experts],
            segments,
            per_segment,
            capacity,
            class_slots,
            total_experts,
            n_expert,
            min_slots: min_slots.max(1),
            slot_bytes,
            classes,
            layer_class,
            layer_layouts: layer_layouts.to_vec(),
            segment_bytes,
            budget,
            resident: 0,
            bytes: 0,
            tick: 0,
            hits: 0,
            misses: 0,
            read_bytes: 0,
        })
    }

    fn segment_of(&self, slot: usize) -> Option<&Segment> {
        self.segments
            .iter()
            .find(|s| slot >= s.base && slot < s.base + s.slots)
    }

    /// Whether `slot` belongs to the size class of layer `il`.
    fn slot_fits(&self, il: usize, slot: usize) -> bool {
        self.layer_class.get(il).copied() == self.slot_class.get(slot).copied()
    }

    /// The slot byte size of layer `il`'s size class.
    fn layer_slot_bytes(&self, il: usize) -> u64 {
        self.layer_class
            .get(il)
            .and_then(|&c| self.classes.get(c))
            .map_or(self.slot_bytes, |l| l.bytes)
    }

    fn slot_size(&self, slot: usize) -> u64 {
        self.segment_of(slot).map_or(0, |s| s.layout.bytes)
    }

    fn resident_bytes(&self) -> u64 {
        (0..self.capacity)
            .filter(|&s| self.slot_contents[s].is_some())
            .map(|s| self.slot_size(s))
            .sum()
    }

    fn total_bytes(&self) -> u64 {
        self.layer_layouts
            .iter()
            .map(|l| l.bytes.saturating_mul(self.n_expert as u64))
            .sum()
    }

    /// The device buffer and byte offset of matrix `mat` of linear `slot`.
    fn dest(&self, slot: usize, mat: usize) -> Option<(&Buffer, u64)> {
        let seg = self.segment_of(slot)?;
        let off = (slot - seg.base) as u64 * seg.layout.bytes + seg.layout.offsets[mat];
        Some((&seg.buf, off))
    }

    fn slot_ref<'a>(&'a self, geom: &MatGeom, mat: usize, slot: usize) -> Option<MatRef<'a>> {
        let (buffer, offset) = self.dest(slot, mat)?;
        Some(MatRef {
            rows: geom.rows,
            cols: geom.cols,
            round: geom.round,
            offset,
            len: geom.per_expert,
            buffer,
            kind: geom.kind,
        })
    }

    /// The device byte address of matrix `mat` of linear `slot`, for the slot-indexed kernels (`bufferDeviceAddress`).
    fn slot_address(&self, slot: usize, mat: usize) -> Option<u64> {
        let seg = self.segment_of(slot)?;
        let addr = seg.buf.device_address();
        if addr == 0 {
            return None;
        }
        let off = (slot - seg.base) as u64 * seg.layout.bytes + seg.layout.offsets[mat];
        Some(addr + off)
    }

    /// A slot's 3 matrix addresses, if the slot exists and the device has buffer device addresses.
    fn slot_addresses(&self, slot: usize) -> Option<[u64; 3]> {
        Some([
            self.slot_address(slot, 0)?,
            self.slot_address(slot, 1)?,
            self.slot_address(slot, 2)?,
        ])
    }

    /// Resizes the slot pool to `budget` bytes by adding or dropping whole segments; resident experts in dropped
    /// segments lose their slots (a multi-class pool is rebuilt and starts empty). Returns `(bytes freed, bytes added)`.
    fn resize(&mut self, vk: &Vulkan, budget: u64) -> Result<(u64, u64), VkError> {
        if self.classes.len() > 1 {
            let old_alloc = self.allocated_bytes();
            // A multi-class rebuild starts empty whatever happens, so release the old segments before allocating
            // the new ones: holding both would transiently need twice the cache and push the card into memory
            // pressure (RADV then migrates buffers to system memory, which slows every later dispatch). The card's
            // freed VRAM comes back asynchronously (~0.2 s on RADV), so wait for the driver's free figure to recover
            // before asking for the new segments; otherwise the new ones are themselves placed in system memory.
            let old_budget = self.budget;
            let free_before = vk.free_bytes_now();
            drop(std::mem::take(&mut self.segments));
            if let Some(before) = free_before {
                let want = before.saturating_add(old_alloc);
                let started = std::time::Instant::now();
                while started.elapsed() < std::time::Duration::from_secs(2)
                    && vk.free_bytes_now().is_some_and(|free| free < want)
                {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            let planned = build_expert_segments(
                vk,
                budget,
                self.n_expert,
                self.min_slots,
                &self.classes,
                &self.layer_class,
                self.segment_bytes,
            );
            let (segments, capacity, per_segment, class_slots) = match planned {
                Ok(v) => v,
                Err(err) => {
                    // Best effort: rebuild the old-sized pool so the engine keeps a usable (empty) cache.
                    if let Ok((segments, capacity, per_segment, class_slots)) =
                        build_expert_segments(
                            vk,
                            old_budget,
                            self.n_expert,
                            self.min_slots,
                            &self.classes,
                            &self.layer_class,
                            self.segment_bytes,
                        )
                    {
                        self.slot_class.clear();
                        for seg in &segments {
                            self.slot_class
                                .extend(std::iter::repeat_n(seg.class, seg.slots));
                        }
                        self.segments = segments;
                        self.capacity = capacity;
                        self.per_segment = per_segment;
                        self.class_slots = class_slots;
                        self.budget = old_budget;
                    } else {
                        self.segments.clear();
                        self.slot_class.clear();
                        self.class_slots.clear();
                        self.capacity = 0;
                    }
                    self.clear_mappings();
                    return Err(err);
                }
            };
            let new_alloc: u64 = segments
                .iter()
                .map(|s| s.slots as u64 * s.layout.bytes)
                .sum();
            let mut slot_class = Vec::with_capacity(capacity);
            for seg in &segments {
                slot_class.extend(std::iter::repeat_n(seg.class, seg.slots));
            }
            self.segments = segments;
            self.capacity = capacity;
            self.per_segment = per_segment;
            self.class_slots = class_slots;
            self.slot_class = slot_class;
            self.slot_of.fill(None);
            self.slot_contents.fill(None);
            self.used.fill(0);
            self.resident = 0;
            self.bytes = 0;
            self.budget = budget;
            return Ok((
                old_alloc.saturating_sub(new_alloc),
                new_alloc.saturating_sub(old_alloc),
            ));
        }
        let target = ((budget / self.slot_bytes.max(1)) as usize)
            .clamp(self.min_slots.min(self.total_experts), self.total_experts);
        let mut freed = 0u64;
        let mut added = 0u64;
        while self.capacity > target && !self.segments.is_empty() {
            let Some(last) = self.segments.last() else {
                break;
            };
            // Keep at least the slots a single layer's routed selection needs: whole trailing segments go.
            if self.capacity - last.slots < target {
                break;
            }
            let Some(seg) = self.segments.pop() else {
                break;
            };
            for slot in seg.base..seg.base + seg.slots {
                if let Some((l, e)) = self.slot_contents[slot].take() {
                    let flat = l as usize * self.n_expert + e as usize;
                    if self.slot_of[flat] == Some(slot) {
                        self.slot_of[flat] = None;
                    }
                    self.resident = self.resident.saturating_sub(1);
                }
                self.used[slot] = 0;
                if slot < self.slot_class.len() {
                    self.slot_class.pop();
                }
            }
            freed += seg.slots as u64 * seg.layout.bytes;
            self.capacity = seg.base;
        }
        while self.capacity < target {
            let n = (target - self.capacity).min(self.per_segment);
            let size = (n as u64)
                .checked_mul(self.slot_bytes)
                .ok_or_else(|| VkError::new("expert segment size overflows".into()))?;
            let base = self.capacity;
            self.segments.push(Segment {
                buf: vk.buffer(size)?,
                base,
                slots: n,
                layout: self.classes[0],
                class: 0,
            });
            self.slot_class.extend(std::iter::repeat_n(0, n));
            self.capacity += n;
            added += size;
        }
        self.budget = budget;
        self.bytes = self.resident_bytes();
        Ok((freed, added))
    }

    fn allocated_bytes(&self) -> u64 {
        self.segments
            .iter()
            .map(|s| s.slots as u64 * s.layout.bytes)
            .sum()
    }

    fn clear_mappings(&mut self) {
        self.slot_of.fill(None);
        self.slot_contents.fill(None);
        self.used.fill(0);
        self.resident = 0;
        self.bytes = 0;
    }

    fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.read_bytes = 0;
    }
}

/// One selected (token, slot) expert pair of a prompt chunk, grouped by its cache slot for the slot-indexed kernels.
#[derive(Clone, Copy)]
struct ChunkPair {
    gslot: usize,
    p: u32,
    t: u32,
    addrs: [u64; 3],
}

struct MoeW {
    router: Mat,
    expert: ExpertSpec,
    geom: ExpertGeom,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    sh_gate_inp: Mat,
    wts: HostBuffer,
}

struct Weights {
    output: Mat,
    head: HcW,
    layers: Vec<LayerW>,
}

/// Per-chunk scratch for the token-batched prefill path, sized for [`CHUNK`] rows.
struct ChunkScratch {
    res: Buffer,
    xn: Buffer,
    rounded: Buffer,
    lo: Buffer,
    hcgate: Buffer,
    cur: Buffer,
    inject_a: Buffer,
    inject_f: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    qfull: Buffer,
    qraw: Buffer,
    gate_attn: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qn: Buffer,
    kn: Buffer,
    qrot: Buffer,
    attn: Buffer,
    /// Normalised q/k rows for the chunk delta-net recurrence ([T][2][n_k * 128]).
    gdn_qk: Buffer,
    /// Cooperative-matrix attention: packed f16 queries, f32 output and split accumulators/row statistics.
    qg: Buffer,
    og: Buffer,
    cpart: Buffer,
    cml: Buffer,
    cs: Buffer,
    qsa_key_cs: Buffer,
    qsa_q_cs: Buffer,
    qsa_kraw: Buffer,
    qsa_qraw: Buffer,
    qsa_qn0: Buffer,
    qsa_qn: Buffer,
    qsa_scores: Buffer,
    qsa_cells: Buffer,
    /// f16 unnormalised probabilities and inverse row sums of the sparse cooperative attention batches.
    cells_probs: Buffer,
    qsa_sums: Buffer,
    dense_scores: Buffer,
    cells_scores: Buffer,
    qsa_score_stride: usize,
    qsa_cells_stride: usize,
    qkv: Buffer,
    z: Buffer,
    beta: Buffer,
    alpha: Buffer,
    gb: Buffer,
    conv_out: Buffer,
    delta_out: Buffer,
    normed: Buffer,
    router_logits: Buffer,
    route_ids: HostBuffer,
    route_probs: Buffer,
    down_out: Buffer,
    shared_out: Buffer,
    shared_z: Buffer,
    wts: HostBuffer,
    expert_x: Buffer,
    expert_idx: HostBuffer,
    expert_gate: Buffer,
    expert_up: Buffer,
    expert_act: Buffer,
    expert_out: Buffer,
    ple_emb: Buffer,
    ple_key: Buffer,
    ple_value: Buffer,
    ple_key_n: Buffer,
    ple_query_n: Buffer,
    ple_gated: Buffer,
    ple_gates: Buffer,
    ple_conv_out: Buffer,
    act_q: Buffer,
    act_d: Buffer,
    act_f16: Buffer,
}

impl ChunkScratch {
    fn new(
        vk: &Vulkan,
        hp: &Hp4,
        max_ctx: usize,
        chunk_rows: usize,
        max_dense_rows: usize,
    ) -> Result<Self, VkError> {
        let t = chunk_rows.next_multiple_of(128);
        let e = hp.n_embd;
        let he = e * hp.hc;
        let rank = hp.hc_rank;
        let lin = &hp.linear;
        let conv_dim = lin.conv_dim();
        let value_dim = lin.value_dim();
        let nv = lin.n_v_heads;
        let hd = hp.head_dim;
        let nh = hp.n_head;
        let nkv = hp.n_head_kv;
        let qhd = nh * hd;
        let kvdim = nkv * hd;
        let max_ff = hp.n_ff_exp.max(hp.n_ff_shexp);
        let idx_h = hp.index.map_or(1, |(h, _, _)| h);
        let idx_dim = hp.index.map_or(1, |(_, d, _)| d);
        let idx_qdim = idx_h * idx_dim;
        let max_ratio = hp
            .ratios
            .iter()
            .copied()
            .filter(|&r| r > 0)
            .max()
            .unwrap_or(1);
        let qsa_score_stride = hp
            .ratios
            .iter()
            .copied()
            .filter(|&r| r > 0)
            .map(|r| (max_ctx / r).max(1))
            .max()
            .unwrap_or(1);
        let qsa_cells_stride = hp
            .index
            .map_or(1, |(_, _, k)| k + max_ratio.saturating_sub(1))
            .max(1);
        let dense_score_floats = (4usize << 20).max(hp.n_head.saturating_mul(max_ctx));
        let cell_score_floats = (4usize << 20).max(hp.n_head.saturating_mul(qsa_cells_stride));
        let coop_score_stride = qsa_cells_stride.next_multiple_of(16);
        let coop_batch_rows =
            (cell_score_floats / (nh.saturating_mul(coop_score_stride)).max(1)).max(1);
        let max_cols = [
            e,
            he,
            rank,
            conv_dim,
            value_dim,
            qhd,
            kvdim,
            hp.n_ff_exp,
            hp.n_ff_shexp,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let gdn_kd = hp.linear.n_k_heads * hp.linear.head_dim;
        let coop_g = (nh / nkv.max(1)).max(1);
        let (_, coop_rpad) = crate::plan::coop_rows(max_dense_rows.clamp(1, t), coop_g);
        let f = |n: usize| -> Result<Buffer, VkError> { vk.buffer((n.max(1) * 4) as u64) };
        Ok(Self {
            res: f(t * he)?,
            xn: f(t * he)?,
            rounded: f(t * max_cols)?,
            lo: f(t * rank)?,
            hcgate: f(t * he)?,
            cur: f(t * e)?,
            inject_a: f(t * hp.hc)?,
            inject_f: f(t * hp.hc)?,
            mixed: f(t * e)?,
            ffn: f(t * e)?,
            qfull: f(t * 2 * qhd)?,
            qraw: f(t * qhd)?,
            gate_attn: f(t * qhd)?,
            kraw: f(t * kvdim)?,
            vraw: f(t * kvdim)?,
            qn: f(t * qhd)?,
            kn: f(t * kvdim)?,
            qrot: f(t * qhd)?,
            attn: f(t * qhd)?,
            gdn_qk: vk.buffer((t * 2 * gdn_kd * 4) as u64)?,
            qg: vk.buffer((2 * nkv * (coop_rpad + 16) * hd) as u64)?,
            og: vk.buffer((4 * nkv * coop_rpad * hd) as u64)?,
            cpart: vk.buffer((4 * COOP_SPLITS_MAX * nkv * coop_rpad * hd) as u64)?,
            cml: vk.buffer((8 * COOP_SPLITS_MAX * nkv * coop_rpad) as u64)?,
            cs: f(t * hp.n_rot)?,
            qsa_key_cs: f(hp.n_layer * t * hp.n_rot.max(1))?,
            qsa_q_cs: f(t * hp.n_rot.max(1))?,
            qsa_kraw: f(t * idx_dim)?,
            qsa_qraw: f((t + 128) * idx_qdim)?,
            qsa_qn0: f((t + 128) * idx_qdim)?,
            qsa_qn: f((t + 128) * idx_qdim)?,
            qsa_scores: f(t * qsa_score_stride)?,
            qsa_cells: f(t * qsa_cells_stride)?,
            cells_probs: vk.buffer(((cell_score_floats + 16 * coop_score_stride) * 2) as u64)?,
            qsa_sums: f(coop_batch_rows * nh + 16)?,
            dense_scores: f(dense_score_floats)?,
            cells_scores: f(cell_score_floats)?,
            qsa_score_stride,
            qsa_cells_stride,
            qkv: f(t * conv_dim)?,
            z: f(t * value_dim)?,
            beta: f(t * nv)?,
            alpha: f(t * nv)?,
            gb: f(t * 2 * nv)?,
            conv_out: f(t * conv_dim)?,
            delta_out: f(t * value_dim)?,
            normed: f(t * value_dim)?,
            router_logits: f(t * hp.n_expert)?,
            route_ids: vk.host_readback_mapped((t * hp.n_expert_used * 4).max(4) as u64)?,
            route_probs: f(t * hp.n_expert)?,
            down_out: f(t * hp.n_expert_used * e)?,
            shared_out: f(t * e)?,
            shared_z: f(t)?,
            wts: vk.device_buffer_mapped((t * hp.n_expert_used * 4).max(4) as u64)?,
            expert_x: f(t * e)?,
            expert_idx: vk.host_buffer_mapped((2 * t * hp.n_expert_used * 4).max(4) as u64)?,
            expert_gate: f(t * hp.n_expert_used * max_ff)?,
            expert_up: f(t * hp.n_expert_used * max_ff)?,
            expert_act: f(t * hp.n_expert_used * max_ff)?,
            expert_out: f(t * e)?,
            ple_emb: f(t * e)?,
            ple_key: f(t * he)?,
            ple_value: f(t * e)?,
            ple_key_n: f(t * he)?,
            ple_query_n: f(t * he)?,
            ple_gated: f(t * he)?,
            ple_gates: f(t * hp.hc)?,
            ple_conv_out: f(t * he)?,
            act_q: vk.buffer((t * max_cols).max(4) as u64)?,
            act_d: f(t * (max_cols / 32).max(1))?,
            act_f16: vk.buffer((t * max_cols * 2).max(4) as u64)?,
        })
    }
}

/// The pipelines the first cut uses.
struct Pipes {
    matvec: Pipeline,
    router_sh: Pipeline,
    matvec_q8_0: Pipeline,
    matvec_q8_0_split: Pipeline,
    matvec_q8_0_coalesced: Pipeline,
    matvec_q8_0_split2: Pipeline,
    matvec_q8_0_pair: Pipeline,
    matvec_q8_0_up_gate: Pipeline,
    kquant: Pipeline,
    kquant_t: Pipeline,
    kquant_slots: Option<Pipeline>,
    kquant_slots4: Option<Pipeline>,
    kquant_coop: Pipeline,
    kquant_ids: Option<Pipeline>,
    kquant_ids_fast: Option<Pipeline>,
    gemm_q8_0: Pipeline,
    gemm_q8_0_coop: Pipeline,
    gemm_f32: Pipeline,
    gemm_f32_coop: Pipeline,
    route: Pipeline,
    route_fast: Pipeline,
    route_quant: Pipeline,
    route_flag: Pipeline,
    route_t: Pipeline,
    rmsnorm: Pipeline,
    round_act: Pipeline,
    hc_norm: Pipeline,
    hc_norm_fast: Pipeline,
    hc_norm_q8: Pipeline,
    hc_norm_rows: Pipeline,
    hc_silu: Pipeline,
    hc_silu_q8: Pipeline,
    hc_gate: Pipeline,
    hc_gate_q8: Pipeline,
    hc_combine_norm_q8: Pipeline,
    hc_combine_moe_norm_q8: Pipeline,
    hc_gate_rows: Pipeline,
    hc_combine: Pipeline,
    hc_combine_rows: Pipeline,
    ple_gate: Pipeline,
    ple_gate_rows: Pipeline,
    ple_conv: Pipeline,
    ple_conv_rows: Pipeline,
    delta_conv: Pipeline,
    delta_conv_par: Pipeline,
    delta_conv_hist: Pipeline,
    delta_gates: Pipeline,
    gdn: Pipeline,
    gdn_decode_fast: Pipeline,
    gdn_norm_rows: Pipeline,
    gdn_chunk: Pipeline,
    delta_head_gate: Pipeline,
    delta_head_gate_q8: Pipeline,
    attn_split: Pipeline,
    rope: Pipeline,
    copy_rows: Pipeline,
    rope_f16: Pipeline,
    copy_rows_f16: Pipeline,
    kv_store_i8: Pipeline,
    kv_store_q4: Pipeline,
    attention: Pipeline,
    attention_decode_fast: Pipeline,
    attention_rows: Pipeline,
    attention_part: Pipeline,
    attention_merge: Pipeline,
    attention_coop: Pipeline,
    attention_coop_part: Pipeline,
    attention_coop_merge: Pipeline,
    q_pack: Pipeline,
    attn_unpack: Pipeline,
    attention_f16: Pipeline,
    attention_quant: Pipeline,
    qsa_key: Pipeline,
    qsa_key_rows: Pipeline,
    qsa_score: Pipeline,
    qsa_score_fast: Pipeline,
    qsa_score_rows: Pipeline,
    qsa_score_rows_fast: Pipeline,
    qsa_select: Pipeline,
    qsa_select_rows: Pipeline,
    attention_cells: Pipeline,
    attention_cells_rows: Pipeline,
    attention_cells_fast: Pipeline,
    attention_cells_gqa: Pipeline,
    attention_cells_part: Pipeline,
    attention_cells_gqa_part: Pipeline,
    attention_cells_f16: Pipeline,
    attention_quant_cells: Pipeline,
    attention_quant_cells_gqa_rows: Pipeline,
    qsa_attn_cells_coop_qk: Pipeline,
    qsa_attn_softmax_f16: Pipeline,
    qsa_attn_cells_coop_pv: Pipeline,
    attention_quant_cells_gqa_part: Pipeline,
    quant_q8_0: Pipeline,
    quant_q8_0_fast: Pipeline,
    quant_q8_k: Pipeline,
    quant_q8_k_fast: Pipeline,
    quant_f16: Pipeline,
    sgate: Pipeline,
    sgate_q8: Pipeline,
    silu_mul: Pipeline,
    silu_mul_q8: Pipeline,
    swiglu_quant_k: Pipeline,
    swiglu_quant_k_fast: Pipeline,
    rows: Pipeline,
    moe_combine: Pipeline,
    moe_combine_t: Pipeline,
}

/// Reusable scratch buffers (sized at load for the model's largest shapes).
struct Scratch {
    res: Buffer,
    xn: Buffer,
    rounded: Buffer,
    lo: Buffer,
    hcgate: Buffer,
    cur: Buffer,
    inject_a: Buffer,
    inject_f: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    qfull: Buffer,
    qraw: Buffer,
    gate_attn: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qn: Buffer,
    kn: Buffer,
    qrot: Buffer,
    attn: Buffer,
    cs: Buffer,
    scores: Buffer,
    attn_part: Buffer,
    rank_dummy: Buffer,
    qkv: Buffer,
    z: Buffer,
    beta: Buffer,
    alpha: Buffer,
    gb: Buffer,
    conv_out: Buffer,
    delta_out: Buffer,
    normed: Buffer,
    router_logits: Buffer,
    route_ids: HostBuffer,
    /// Host-visible flag the pipelined decode layer writes after its router and host copies finish (polled by the host).
    route_flag: HostBuffer,
    cur_host: HostBuffer,
    route_probs: Buffer,
    logits: Buffer,
    ff_gate: Buffer,
    ff_up: Buffer,
    ff_act: Buffer,
    sh_ff_gate: Buffer,
    sh_ff_up: Buffer,
    sh_ff_act: Buffer,
    sh_act_q: Buffer,
    sh_act_d: Buffer,
    down_out: Buffer,
    shared_out: Buffer,
    shared_z: Buffer,
    zero: Buffer,
    ple_emb: Buffer,
    ple_key: Buffer,
    ple_value: Buffer,
    ple_key_n: Buffer,
    ple_query_n: Buffer,
    ple_gated: Buffer,
    ple_gates: Buffer,
    ple_gated_n: Buffer,
    ple_conv_out: Buffer,
    qsa_qraw: Buffer,
    qsa_qn0: Buffer,
    qsa_qn: Buffer,
    qsa_cs_key: Buffer,
    qsa_cs_query: Buffer,
    act_q: Buffer,
    act_d: Buffer,
    act_q2: Buffer,
    act_d2: Buffer,
    cur_sh_q: Buffer,
    cur_sh_d: Buffer,
    kvt: Buffer,
}

/// The GGUF shape of one routed matrix of a layer, for loading host-cache entries and building CPU `Matrix` views.
#[derive(Clone)]
struct HostMatSpec {
    name: String,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    stored_rows: usize,
    row_bytes: usize,
}

/// Copyable shape metadata of one routed matrix for a CPU-miss job (no owned names, so building a job does not
/// allocate).
#[derive(Clone, Copy)]
struct HostMatView {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl HostLayerSpec {
    fn view(&self) -> [HostMatView; 3] {
        let v = |m: &HostMatSpec| HostMatView {
            ty: m.ty,
            rows: m.rows,
            cols: m.cols,
            row_bytes: m.row_bytes,
        };
        [v(&self.mats[0]), v(&self.mats[1]), v(&self.mats[2])]
    }
}

/// A layer's three routed matrices (gate, up, down).
#[derive(Clone)]
struct HostLayerSpec {
    mats: [HostMatSpec; 3],
}

/// What one host-cache preload staged (`preload_host_experts`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HostPreloadReport {
    /// Experts copied into the host cache.
    pub experts: usize,
    /// Bytes of their matrices held in host memory.
    pub bytes: u64,
}

/// One decode layer's CPU-miss expert job over host-cached raw weights (passed as the scoped job's borrowed argument
/// so the spin-pool coordinator only needs shared references).
struct HostCpuJob {
    mats: [HostMatView; 3],
    hosts: Vec<(usize, Arc<HostExpert>)>,
    x: Vec<f32>,
    e: usize,
    ff: usize,
}

impl HostCpuJob {
    /// The missing experts' unweighted down outputs, concatenated in slot order (each `e` values).
    fn run(&self) -> Result<Vec<f32>, String> {
        let n = self.hosts.len();
        let mut gates = Vec::with_capacity(n);
        let mut ups = Vec::with_capacity(n);
        let mut downs = Vec::with_capacity(n);
        for (id, host) in &self.hosts {
            for (j, m) in self.mats.iter().enumerate() {
                let want = m.rows * m.row_bytes;
                if host.mats[j].len() != want {
                    return Err(format!(
                        "host-cached expert {id} matrix {j} holds {} bytes, want {want}",
                        host.mats[j].len()
                    ));
                }
            }
            let gate = Matrix::new(
                &host.mats[0],
                self.mats[0].ty,
                self.mats[0].rows,
                self.mats[0].cols,
            )
            .map_err(|e| format!("host-cached expert {id} gate: {e}"))?;
            let up = Matrix::new(
                &host.mats[1],
                self.mats[1].ty,
                self.mats[1].rows,
                self.mats[1].cols,
            )
            .map_err(|e| format!("host-cached expert {id} up: {e}"))?;
            let down = Matrix::new(
                &host.mats[2],
                self.mats[2].ty,
                self.mats[2].rows,
                self.mats[2].cols,
            )
            .map_err(|e| format!("host-cached expert {id} down: {e}"))?;
            gates.push(gate);
            ups.push(up);
            downs.push(down);
        }
        Ok(run_many_outputs(
            &gates, &ups, &downs, &self.x, self.e, self.ff,
        ))
    }
}

/// One layer's routed-expert matrices as GGUF views for the CPU expert pool.
#[derive(Clone, Copy)]
struct CpuLayer<'a> {
    gate: ExpertSet<'a>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
}

/// Atomic counters behind [`CpuPoolCounts`]. Same field names/order as HIP's fancier pool so the numbers line up.
struct CpuPoolStats {
    layers: AtomicU64,
    routed: AtomicU64,
    taken: AtomicU64,
    job_ns: AtomicU64,
}

impl CpuPoolStats {
    fn new() -> Self {
        Self {
            layers: AtomicU64::new(0),
            routed: AtomicU64::new(0),
            taken: AtomicU64::new(0),
            job_ns: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> CpuPoolCounts {
        CpuPoolCounts {
            layers: self.layers.load(Ordering::Relaxed),
            routed: self.routed.load(Ordering::Relaxed),
            taken: self.taken.load(Ordering::Relaxed),
            job_ns: self.job_ns.load(Ordering::Relaxed),
        }
    }
}

/// Unweighted SwiGLU FFN outputs of several experts from pre-built matrices: one activation quantisation for all
/// gate/up matrices of the set, one spinning-pool region for every 64-row chunk across them, then the same for all
/// down matrices; falls back to per-expert `matvec_group`/`matvec` for shapes/types without an integer kernel. Returns
/// the `n * e` down outputs in order (expert-major, unweighted), bit-identical to running each expert alone.
fn run_many_outputs(
    gates: &[Matrix<'_>],
    ups: &[Matrix<'_>],
    downs: &[Matrix<'_>],
    x: &[f32],
    e: usize,
    ff: usize,
) -> Vec<f32> {
    let n = gates.len();
    if n == 0 {
        return Vec::new();
    }
    let fallback = || {
        let mut outs = vec![0f32; n * e];
        for i in 0..n {
            let mut g = vec![0f32; ff];
            let mut u = vec![0f32; ff];
            Matrix::matvec_group(&mut [(&gates[i], &mut g), (&ups[i], &mut u)], x);
            silu_mul(&mut g, &u);
            let out = &mut outs[i * e..(i + 1) * e];
            downs[i].matvec(&g, out);
        }
        outs
    };
    if !ff.is_multiple_of(64) || !e.is_multiple_of(64) {
        return fallback();
    }
    use strata_engine::linear::QAct;
    if gates.iter().chain(ups).chain(downs).any(Matrix::is_folded) {
        return fallback();
    }
    let gu_ty = gates[0].ty();
    if !ups.iter().all(|m| m.ty() == gu_ty) {
        return fallback();
    }
    let Some(act) = QAct::for_type(gu_ty, x) else {
        return fallback();
    };
    let mut mats = Vec::with_capacity(2 * n);
    for i in 0..n {
        mats.push(gates[i]);
        mats.push(ups[i]);
    }
    let mut gu = vec![0f32; n * 2 * ff];
    let chunks = ff / 64;
    cpu_miss_pool().par_for_chunks_mut(&mut gu, 64, &|ci, chunk| {
        let m = ci / chunks;
        let row0 = (ci % chunks) * 64;
        let ok = mats[m].rows_with(&act, row0, chunk);
        debug_assert!(ok, "rows_with rejected a checked expert matrix chunk");
    });
    for i in 0..n {
        let gate_at = 2 * i * ff;
        let (before, after) = gu.split_at_mut((2 * i + 1) * ff);
        silu_mul(&mut before[gate_at..gate_at + ff], &after[..ff]);
    }
    let down_ty = downs[0].ty();
    if !downs.iter().all(|m| m.ty() == down_ty) {
        return fallback();
    }
    let acts: Option<Vec<QAct>> = (0..n)
        .map(|i| {
            let gate_at = 2 * i * ff;
            QAct::for_type(down_ty, &gu[gate_at..gate_at + ff])
        })
        .collect();
    let Some(acts) = acts else {
        return fallback();
    };
    let mut outs = vec![0f32; n * e];
    let chunks = e / 64;
    cpu_miss_pool().par_for_chunks_mut(&mut outs, 64, &|ci, chunk| {
        let m = ci / chunks;
        let row0 = (ci % chunks) * 64;
        let ok = downs[m].rows_with(&acts[m], row0, chunk);
        debug_assert!(ok, "rows_with rejected a checked expert down chunk");
    });
    outs
}

impl<'a> CpuLayer<'a> {
    fn load(set: &'a GgufSet, spec: &ExpertSpec) -> Result<Self, VkError> {
        let make = |name: &str, rows: usize, cols: usize| -> Result<ExpertSet<'a>, VkError> {
            let info = set
                .tensor_info(name)
                .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
            let data = set
                .tensor_data(name)
                .map_err(|e| VkError::new(format!("{name}: {e}")))?;
            ExpertSet::new(data, info.ty, rows, cols, spec.nexp)
                .map_err(|e| VkError::new(format!("{name}: {e}")))
        };
        Ok(Self {
            gate: make(&spec.gate, spec.ff, spec.e)?,
            up: make(&spec.up, spec.ff, spec.e)?,
            down: make(&spec.down, spec.e, spec.ff)?,
        })
    }

    /// One expert's SwiGLU FFN on the host, with the CPU engine's matrix kernels: gate and up share one rayon group,
    /// then `silu(gate) * up`, then down. The values are the CPU engine's (`Matrix::matvec` is bit-identical to
    /// `matvec_seq`).
    fn run(&self, id: usize, x: &[f32], e: usize, ff: usize) -> Vec<f32> {
        let (gate, up, down) = (self.gate.get(id), self.up.get(id), self.down.get(id));
        let mut g = vec![0f32; ff];
        let mut u = vec![0f32; ff];
        strata_engine::linear::Matrix::matvec_group(&mut [(&gate, &mut g), (&up, &mut u)], x);
        silu_mul(&mut g, &u);
        let mut out = vec![0f32; e];
        down.matvec(&g, &mut out);
        out
    }

    /// Unweighted down outputs of the experts `ids` (in order, `ids.len() * e` values), bit-identical to running each
    /// expert alone.
    fn run_many_unweighted(&self, ids: &[usize], x: &[f32], e: usize, ff: usize) -> Vec<f32> {
        let gates: Vec<Matrix<'_>> = ids.iter().map(|&id| self.gate.get(id)).collect();
        let ups: Vec<Matrix<'_>> = ids.iter().map(|&id| self.up.get(id)).collect();
        let downs: Vec<Matrix<'_>> = ids.iter().map(|&id| self.down.get(id)).collect();
        run_many_outputs(&gates, &ups, &downs, x, e, ff)
    }
}

/// A `qwen4exp` model on the Vulkan device (first cut: synthetic decode, no PLE/QSA/expert offload).
pub struct Qwen4Vk<'a> {
    cpu: Qwen4Exp<'a>,
    set: &'a GgufSet,
    max_ctx: usize,
    /// Prompt chunk height chosen at open (up to [`CHUNK`]).
    chunk: usize,
    pipes: Box<Pipes>,
    w: Box<Weights>,
    sc: Box<Scratch>,
    csc: Box<ChunkScratch>,
    kv: KvKind,
    pos: u32,
    prev: Vec<i64>,
    mark_pos: Cell<Option<u32>>,
    mark_prev: RefCell<Vec<i64>>,
    cache: RefCell<ExpertCache>,
    /// The layered host-cache policy and entries (raw expert bytes for k-quant layers, prepared bytes otherwise).
    host_cache: RefCell<HostCache>,
    /// GGUF shapes of every layer's routed matrices, for host-cache loads and CPU `Matrix` views.
    host_specs: Vec<HostLayerSpec>,
    /// Preload order of `(layer * n_expert + expert)` keys (profile rank first, then the rest).
    host_rank: Vec<u32>,
    /// Small slot-info tables for the slot-indexed expert kernels (two decode phases or up to four chunk batches).
    slot_tabs: RefCell<Vec<HostBuffer>>,
    /// Per-(layer,expert) matrix device addresses (`uvec2` x 3 per expert), for the device-id indexed decode path.
    expert_addrs: RefCell<HostBuffer>,
    /// Routed-expert use counters `(layer * n_expert + expert)`, reset by [`Self::take_route_counts`].
    route_counts: RefCell<Vec<u64>>,
    /// Per-class profile rank of each `(layer, expert)` (`u32::MAX` when unranked or without a profile).
    pin_rank: Vec<u32>,
    /// How many of the top ranks of each size class stay protected from eviction in the current call (see
    /// [`Self::set_pin_high`]).
    pin_limit: RefCell<Vec<usize>>,
    /// Routed experts per token run on the host (the CPU expert pool; 0 disables it).
    cpu_experts: usize,
    cpu_layers: Vec<Option<CpuLayer<'a>>>,
    cpu_stats: CpuPoolStats,
    /// QSA cell selections dispatched so far (decode and chunk rows past the indexer's dense width).
    qsa_selections: AtomicU64,
    /// Mapped readback targets for the output logits and the last residual stream (copied inside the step's own
    /// submission, so the host reads them without a second submission).
    logits_host: HostBuffer,
    /// The device top-K kernel and its mapped readback (S05-R014).
    topk: crate::topk::TopK,
    topk_host: HostBuffer,
    /// Candidates wanted instead of the row by the token being run; 0 = the row.
    want_top: usize,
    residual_host: HostBuffer,
    /// Host-visible staging of the decode CPU-miss per-slot down outputs, read by the copy commands after the host gate.
    miss_stage: RefCell<HostBuffer>,
    /// Host-signaled event the decode join recorder waits on after the resident experts.
    join_event: Signal,
    /// Host-visible source for the QSA key rope table copied into `sc.qsa_cs_key` inside the layer recorder.
    qsa_key_host: RefCell<HostBuffer>,
    /// Reusable recorded command buffers for the no-miss indexed decode expert path, one per layer: the dispatches
    /// and their push constants are fixed once the layer's expert kinds are known; only the host-written slot tables
    /// change between uses.
    expert_templates: Vec<Option<Recorder>>,
    /// One matrix of zero bytes every non-resident expert address in `expert_addrs` points to (so a speculative
    /// device-id routed launch on a missed expert reads zeros instead of an invalid address).
    dummy_expert: Buffer,
    /// Per-layer host-signaled events for the pipelined decode path's CPU-miss joins (one per layer, reset per token).
    layer_events: Vec<Signal>,
    /// Sequence number for the last flag written to `sc.route_flag` (each pipelined layer writes a fresh one).
    flag_seq: Cell<u32>,
    /// Declared last: every buffer and pipeline above frees itself on drop and needs the device alive.
    vk: Vulkan,
}

impl Drop for Qwen4Vk<'_> {
    fn drop(&mut self) {
        for rec in &mut self.expert_templates {
            if let Some(r) = rec.take() {
                self.vk.free_recorder(r);
            }
        }
    }
}

/// A pre-recorded command buffer that frees itself on drop unless taken, so an error path cannot leak it.
/// Inputs of the previous layer's MoE output for the fused combine + HC norm + Q8_0 shader
/// (`hc_combine_moe_norm_q8`).
struct MoeCombine<'a> {
    down: &'a Buffer,
    wts: &'a Buffer,
    shared_out: &'a Buffer,
    shared_z: &'a Buffer,
    k: u32,
    has_sh: bool,
}

struct HeldRecorder<'a> {
    vk: &'a Vulkan,
    rec: Option<Recorder>,
}

impl<'a> HeldRecorder<'a> {
    fn new(vk: &'a Vulkan, rec: Recorder) -> Self {
        Self { vk, rec: Some(rec) }
    }

    fn take(&mut self) -> Option<Recorder> {
        self.rec.take()
    }
}

impl Drop for HeldRecorder<'_> {
    fn drop(&mut self) {
        if let Some(rec) = self.rec.take() {
            self.vk.free_recorder(rec);
        }
    }
}

/// KV splits of a long f32 decode attention: 0 keeps the single-workgroup kernel (short context).
fn attn_splits(n: u32) -> u32 {
    if n < 1024 { 0 } else { (n / 512).clamp(2, 32) }
}

/// Device bytes of one side's `cells` KV values (`[cell][n_kv][hd]`): the key and value sides of `K8V4` differ.
fn kv_side_bytes(kv: KvKind, cells: usize) -> (usize, usize) {
    match kv {
        KvKind::F32 => (cells * 4, cells * 4),
        KvKind::F16 => (cells * 2, cells * 2),
        KvKind::Int8 => (cells, cells),
        KvKind::Q4 => (cells.div_ceil(2), cells.div_ceil(2)),
        KvKind::K8V4 => (cells, cells.div_ceil(2)),
    }
}

fn kv_scaled(kv: KvKind) -> bool {
    matches!(kv, KvKind::Int8 | KvKind::Q4 | KvKind::K8V4)
}

fn nbytes(n: usize) -> u64 {
    (n.max(1) * 4) as u64
}

fn alloc_zero(vk: &Vulkan, n: usize) -> Result<Buffer, VkError> {
    let b = vk.buffer(nbytes(n))?;
    vk.fill_zero(&b)?;
    Ok(b)
}

fn glsl(vk: &Vulkan, name: &str, nb: u32, push: u32, sg: Option<u32>) -> Result<Pipeline, VkError> {
    let spv = shader(name)
        .ok_or_else(|| VkError::new(format!("shader {name} was not built (no glslc)")))?;
    let mut p = vk.pipeline(spv, nb, push, sg)?;
    p.set_label(name);
    Ok(p)
}

fn rust(vk: &Vulkan, key: &str, nb: u32, push: u32, sg: Option<u32>) -> Result<Pipeline, VkError> {
    let spv =
        rust_shader(key).ok_or_else(|| VkError::new(format!("rust shader {key} was not built")))?;
    let mut p = vk.pipeline_named(key, spv, nb, push, sg)?;
    p.set_label(key);
    Ok(p)
}

fn run(
    vk: &Vulkan,
    rec: &mut Recorder,
    pipe: &Pipeline,
    binds: &[Bind<'_>],
    push: &[u8],
    groups: [u32; 3],
) -> Result<(), VkError> {
    vk.dispatch(rec, pipe, binds, push, groups)?;
    vk.barrier(rec);
    Ok(())
}

/// Records a dispatch without the trailing memory barrier, for independent work recorded back to back; the caller
/// must emit a barrier before any later dispatch reads its output.
fn run_nb(
    vk: &Vulkan,
    rec: &mut Recorder,
    pipe: &Pipeline,
    binds: &[Bind<'_>],
    push: &[u8],
    groups: [u32; 3],
) -> Result<(), VkError> {
    vk.dispatch(rec, pipe, binds, push, groups)
}

fn run_b(
    vk: &Vulkan,
    rec: &mut Recorder,
    pipe: &Pipeline,
    binds: &[Bind<'_>],
    push: &[u8],
    groups: [u32; 3],
    bar: bool,
) -> Result<(), VkError> {
    vk.dispatch(rec, pipe, binds, push, groups)?;
    if bar {
        vk.barrier(rec);
    }
    Ok(())
}

fn expert_geom(set: &GgufSet, spec: &ExpertSpec) -> Result<ExpertGeom, VkError> {
    let mats = [
        mat_geom(set, &spec.gate, spec.e, spec.ff)?,
        mat_geom(set, &spec.up, spec.e, spec.ff)?,
        mat_geom(set, &spec.down, spec.ff, spec.e)?,
    ];
    let stored_total = [&spec.gate, &spec.up, &spec.down]
        .into_iter()
        .map(|name| -> Result<u64, VkError> {
            let info = set
                .tensor_info(name)
                .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
            let cols = if name == &spec.down { spec.ff } else { spec.e };
            let rows = if name == &spec.down { spec.e } else { spec.ff };
            Ok((rows * row_bytes(info.ty, cols)?) as u64)
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .sum();
    Ok(ExpertGeom { mats, stored_total })
}

impl PreparedMat {
    fn into_mat(self, buf: Buffer) -> Mat {
        let data = match self.kind {
            PreparedKind::F32 => MatData::F32(buf),
            PreparedKind::Q8_0 => MatData::Q8_0(buf),
            PreparedKind::Quant(k) => MatData::Quant(buf, k),
        };
        Mat {
            rows: self.rows,
            cols: self.cols,
            round: self.round,
            data,
        }
    }

    fn upload(self, vk: &Vulkan) -> Result<Mat, VkError> {
        let len = self.bytes.len().max(4) as u64;
        let buf = vk.buffer(len)?;
        vk.upload(&buf, &self.bytes)?;
        Ok(self.into_mat(buf))
    }
}

/// The raw GGUF bytes of one expert's matrix (used when the type is already the device layout: quant kinds). Returns
/// the slice and its stored byte count; the slot's padded length is checked by the caller.
fn raw_expert_slice<'a>(
    set: &'a GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    expert: usize,
    nexp: usize,
) -> Result<&'a [u8], VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    if info.dims.first().copied() != Some(cols as u64) {
        return Err(VkError::new(format!(
            "{name}: dims {:?}, want first dim {cols}",
            info.dims
        )));
    }
    let rb = row_bytes(info.ty, cols)?;
    let stride_rows = info.dims.get(1).copied().unwrap_or(0) as usize;
    if info.dims.len() < 3 || info.dims[2] as usize != nexp || rows > stride_rows {
        return Err(VkError::new(format!(
            "{name}: dims {:?}, want an expert count {nexp}",
            info.dims
        )));
    }
    let start = expert * stride_rows * rb;
    let byte_len = rows * rb;
    let data = set
        .tensor_data(name)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    let end = start + byte_len;
    if end > data.len() {
        return Err(VkError::new(format!(
            "{name}: data ends before expert {expert}"
        )));
    }
    Ok(&data[start..end])
}

fn load_rows(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    base_row: usize,
    expert: Option<(usize, usize)>,
) -> Result<Mat, VkError> {
    prep_rows(set, name, cols, rows, base_row, expert)?.upload(vk)
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Mat, VkError> {
    load_rows(vk, set, name, cols, rows, 0, None)
}

/// Two weight matrices that may be stored separately or fused into one tensor (the first `rows_a` rows are `a`, the
/// next `rows_b` are `b`).
#[allow(clippy::too_many_arguments)]
fn load_pair(
    vk: &Vulkan,
    set: &GgufSet,
    merged: &str,
    a: &str,
    b: &str,
    cols: usize,
    rows_a: usize,
    rows_b: usize,
) -> Result<(Mat, Mat), VkError> {
    if set.tensor_info(merged).is_some() {
        let ma = load_rows(vk, set, merged, cols, rows_a, 0, None)?;
        let mb = load_rows(vk, set, merged, cols, rows_b, rows_a, None)?;
        Ok((ma, mb))
    } else {
        Ok((
            load_mat(vk, set, a, rows_a, cols)?,
            load_mat(vk, set, b, rows_b, cols)?,
        ))
    }
}

fn load_vec(vk: &Vulkan, set: &GgufSet, name: &str) -> Result<Buffer, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    let len = info.dims.iter().product::<u64>() as usize;
    let ty = info.ty;
    let data = set
        .tensor_data(name)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    let rb = row_bytes(ty, len)?;
    if data.len() < rb {
        return Err(VkError::new(format!(
            "{name}: data is shorter than {len} values"
        )));
    }
    let mut out = vec![0f32; len];
    dequantize_row(ty, &data[..rb], &mut out).map_err(|e| VkError::new(format!("{name}: {e}")))?;
    let b = vk.buffer(nbytes(len))?;
    vk.upload(&b, &f32s(&out))?;
    Ok(b)
}

fn load_hc(
    vk: &Vulkan,
    set: &GgufSet,
    prefix: &str,
    dh: usize,
    rank: usize,
    hc: usize,
    with_inject: bool,
) -> Result<HcW, VkError> {
    let norm = load_vec(vk, set, &format!("{prefix}_norm.weight"))?;
    let (down, inject) = if with_inject {
        let (down, inj) = load_pair(
            vk,
            set,
            &format!("{prefix}_down_inject.weight"),
            &format!("{prefix}_down.weight"),
            &format!("{prefix}_inject.weight"),
            dh,
            rank,
            hc,
        )?;
        (down, Some(inj))
    } else {
        (
            load_mat(vk, set, &format!("{prefix}_down.weight"), rank, dh)?,
            None,
        )
    };
    let up = load_mat(vk, set, &format!("{prefix}_up.weight"), dh, rank)?;
    Ok(HcW {
        norm,
        down,
        up,
        inject,
    })
}

fn embedding_row(set: &GgufSet, name: &str, row: usize, cols: usize) -> Result<Vec<f32>, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    if info.dims.first().copied() != Some(cols as u64)
        || info.dims.get(1).copied().unwrap_or(0) as usize <= row
    {
        return Err(VkError::new(format!(
            "{name}: row {row} outside {:?}",
            info.dims
        )));
    }
    let ty = info.ty;
    let rb = row_bytes(ty, cols)?;
    let data = set
        .tensor_data(name)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    let from = row * rb;
    if from + rb > data.len() {
        return Err(VkError::new(format!("{name}: row {row} past the data")));
    }
    let mut out = vec![0f32; cols];
    dequantize_row(ty, &data[from..from + rb], &mut out)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    Ok(out)
}

/// The rope `(cos, sin)` table of one position, `n_rot` values (pairs interleaved; imrope extra-track pairs get
/// `(1, 0)`).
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

impl<'a> Qwen4Vk<'a> {
    /// Opens a `qwen4exp` GGUF set on the Vulkan device with the default 4 GiB expert cache and no profile preload.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        Self::open_with_kv(set, max_ctx, 4096 << 20, None, KvKind::F32)
    }

    /// Opens a `qwen4exp` GGUF set with an expert-cache budget, an optional learned expert profile (hottest first,
    /// preloaded until the budget is full) and the f32 KV cache.
    pub fn open_with(
        set: &'a GgufSet,
        max_ctx: usize,
        expert_cache_bytes: u64,
        profile: Option<&strata_engine::expert_plan::Profile>,
    ) -> Result<Self, VkError> {
        Self::open_with_kv(set, max_ctx, expert_cache_bytes, profile, KvKind::F32)
    }

    /// Opens a `qwen4exp` GGUF set with an explicit KV cache format (f32, f16, int8, q4 or k8v4).
    pub fn open_with_kv(
        set: &'a GgufSet,
        max_ctx: usize,
        expert_cache_bytes: u64,
        profile: Option<&strata_engine::expert_plan::Profile>,
        kv: KvKind,
    ) -> Result<Self, VkError> {
        Self::open_full(set, max_ctx, expert_cache_bytes, profile, kv, None)
    }

    /// As [`Self::open_with_kv`], with an explicit per-expert device segment size in bytes (`device.expert_segment_mib`,
    /// S08-R016): each segment buffer holds `floor(segment_bytes / slot_bytes)` whole experts (at least one), and the
    /// cache's LRU eviction works across segments. `None` keeps the default segment sizing.
    pub fn open_with_kv_segment(
        set: &'a GgufSet,
        max_ctx: usize,
        expert_cache_bytes: u64,
        profile: Option<&strata_engine::expert_plan::Profile>,
        kv: KvKind,
        segment_bytes: Option<u64>,
    ) -> Result<Self, VkError> {
        Self::open_full(set, max_ctx, expert_cache_bytes, profile, kv, segment_bytes)
    }

    fn open_full(
        set: &'a GgufSet,
        max_ctx: usize,
        expert_cache_bytes: u64,
        profile: Option<&strata_engine::expert_plan::Profile>,
        kv: KvKind,
        segment_bytes: Option<u64>,
    ) -> Result<Self, VkError> {
        let cpu = Qwen4Exp::load(set).map_err(|e| VkError::new(format!("qwen4exp load: {e}")))?;
        if cpu.rope_scaling().kind != strata_engine::rope::RopeScalingType::None {
            return Err(VkError::new(
                "rope scaling is not implemented for qwen4exp on Vulkan".to_owned(),
            ));
        }
        let hp_chk = &cpu.hp;
        if matches!(kv, KvKind::Int8 | KvKind::Q4 | KvKind::K8V4)
            && (hp_chk.head_dim > 256 || !hp_chk.head_dim.is_multiple_of(8))
        {
            return Err(VkError::new(format!(
                "the quantised KV cache needs a head dimension up to 256 and a multiple of 8 (got {})",
                hp_chk.head_dim
            )));
        }
        if max_ctx > cpu.hp.dense_limit {
            return Err(VkError::new(format!(
                "context {max_ctx} exceeds the dense limit {} of this file's sparse layers",
                cpu.hp.dense_limit
            )));
        }
        let vk = Vulkan::new()?;
        let pipes = Box::new(Pipes {
            matvec: glsl(&vk, "matvec_f32_t", 3, 12, None)?,
            router_sh: glsl(&vk, "matvec_f32_router", 5, 16, None)?,
            matvec_q8_0: glsl(&vk, "matvec_q8_0_exact", 4, 8, None)?,
            matvec_q8_0_split: glsl(&vk, "matvec_q8_0_splitk", 4, 8, Some(32))?,
            matvec_q8_0_coalesced: glsl(&vk, "matvec_q8_0_coalesced", 4, 8, None)?,
            matvec_q8_0_split2: glsl(&vk, "matvec_q8_0_splitk2", 6, 16, Some(32))?,
            matvec_q8_0_pair: glsl(&vk, "matvec_q8_0_pair", 6, 16, None)?,
            matvec_q8_0_up_gate: glsl(&vk, "matvec_q8_0_up_gate", 7, 16, Some(32))?,
            kquant: glsl(&vk, "kquant_matvec", 5, 16, None)?,
            kquant_t: glsl(&vk, "kquant_matvec_t", 5, 16, None)?,
            kquant_slots: if vk.buffer_device_address() {
                Some(glsl(&vk, "kquant_matvec_slots", 5, 16, None)?)
            } else {
                None
            },
            kquant_slots4: if vk.buffer_device_address() {
                Some(glsl(&vk, "kquant_matvec_slots4", 5, 16, None)?)
            } else {
                None
            },
            kquant_coop: glsl(&vk, "kquant_matvec_coop", 5, 16, Some(32))?,
            kquant_ids: if vk.buffer_device_address() {
                Some(glsl(&vk, "kquant_matvec_ids_cpu", 6, 16, None)?)
            } else {
                None
            },
            kquant_ids_fast: if vk.buffer_device_address() {
                Some(glsl(&vk, "kquant_matvec_ids_fast", 6, 16, None)?)
            } else {
                None
            },
            gemm_q8_0: glsl(&vk, "gemm_q8_0_f32", 3, 12, None)?,
            gemm_q8_0_coop: glsl(&vk, "gemm_q8_0_coop", 3, 12, Some(32))?,
            gemm_f32: glsl(&vk, "gemm_f32_tile", 3, 12, None)?,
            gemm_f32_coop: glsl(&vk, "gemm_f32_coop", 3, 12, Some(32))?,
            route: rust(&vk, "route::route", 4, 16, None)?,
            route_fast: glsl(&vk, "route_fast", 4, 16, Some(32))?,
            route_quant: glsl(&vk, "route_quant", 7, 16, Some(32))?,
            route_flag: glsl(&vk, "route_flag", 1, 4, None)?,
            route_t: rust(&vk, "route::route_t", 4, 16, None)?,
            rmsnorm: glsl(&vk, "rmsnorm", 3, 12, None)?,
            round_act: rust(&vk, "round_act::round_act", 2, 16, None)?,
            hc_norm: rust(&vk, "hc::hc_norm", 3, 16, None)?,
            hc_norm_fast: glsl(&vk, "hc_norm_fast", 3, 16, Some(32))?,
            hc_norm_q8: glsl(&vk, "hc_norm_q8", 5, 16, Some(32))?,
            hc_norm_rows: rust(&vk, "hc::hc_norm_rows", 3, 20, None)?,
            hc_silu: rust(&vk, "hc::hc_silu", 1, 16, None)?,
            hc_silu_q8: glsl(&vk, "hc_silu_q8", 3, 16, Some(32))?,
            hc_gate: rust(&vk, "hc::hc_gate", 3, 16, None)?,
            hc_gate_q8: rust(&vk, "hc::hc_gate_q8", 6, 16, Some(32))?,
            hc_combine_norm_q8: glsl(&vk, "hc_combine_norm_q8", 7, 16, Some(32))?,
            hc_combine_moe_norm_q8: glsl(&vk, "hc_combine_moe_norm_q8", 10, 32, Some(32))?,
            hc_gate_rows: rust(&vk, "hc::hc_gate_rows", 3, 20, None)?,
            hc_combine: rust(&vk, "hc::hc_combine", 3, 16, None)?,
            hc_combine_rows: rust(&vk, "hc::hc_combine_rows", 3, 20, None)?,
            ple_gate: rust(&vk, "ple::ple_gate", 5, 16, None)?,
            ple_gate_rows: rust(&vk, "ple::ple_gate_rows", 5, 16, None)?,
            ple_conv: rust(&vk, "ple::ple_conv", 6, 16, None)?,
            ple_conv_rows: rust(&vk, "ple::ple_conv_rows", 6, 16, None)?,
            delta_conv: glsl(&vk, "delta_conv", 5, 16, None)?,
            delta_conv_par: glsl(&vk, "delta_conv_par", 4, 16, None)?,
            delta_conv_hist: glsl(&vk, "delta_conv_hist", 2, 16, None)?,
            delta_gates: glsl(&vk, "delta_gates", 5, 8, None)?,
            gdn: glsl(&vk, "gdn", 5, 20, None)?,
            gdn_decode_fast: glsl(&vk, "gdn_decode_fast", 8, 20, Some(32))?,
            gdn_norm_rows: glsl(&vk, "gdn_norm_rows", 2, 16, None)?,
            gdn_chunk: glsl(&vk, "gdn_chunk", 5, 20, None)?,
            delta_head_gate: glsl(&vk, "delta_head_gate", 4, 8, None)?,
            delta_head_gate_q8: glsl(&vk, "delta_head_gate_q8", 6, 8, Some(32))?,
            attn_split: glsl(&vk, "attn_split", 3, 12, None)?,
            rope: glsl(&vk, "rope_neox", 3, 24, None)?,
            copy_rows: glsl(&vk, "copy_rows", 2, 12, None)?,
            rope_f16: glsl(&vk, "rope_neox_f16", 3, 24, None)?,
            copy_rows_f16: glsl(&vk, "copy_rows_f16", 2, 12, None)?,
            kv_store_i8: glsl(&vk, "qwen4_kv_store_i8", 3, 16, None)?,
            kv_store_q4: glsl(&vk, "qwen4_kv_store_q4", 3, 16, None)?,
            attention: rust(&vk, "attention::attention_decode", 6, 48, None)?,
            attention_decode_fast: glsl(&vk, "attention_decode_fast", 6, 48, Some(32))?,
            attention_rows: rust(&vk, "attention::attention_rows", 6, 48, None)?,
            attention_coop: glsl(&vk, "attention_coop", 4, 32, Some(32))?,
            attention_coop_part: glsl(&vk, "attention_coop_part", 5, 32, Some(32))?,
            attention_coop_merge: glsl(&vk, "attention_coop_merge", 3, 12, None)?,
            q_pack: glsl(&vk, "q_pack", 2, 20, None)?,
            attn_unpack: glsl(&vk, "attn_unpack", 3, 20, None)?,
            attention_part: rust(&vk, "attention::attention_decode_part", 6, 56, None)?,
            attention_merge: glsl(&vk, "attention_merge_part", 2, 16, Some(32))?,
            attention_f16: rust(&vk, "attention_f16::attention_decode_f16", 6, 48, None)?,
            attention_quant: rust(&vk, "attention_quant::attention_quant_decode", 8, 64, None)?,
            qsa_key: rust(&vk, "qsa::qsa_key", 4, 32, None)?,
            qsa_key_rows: rust(&vk, "qsa::qsa_key_rows", 4, 32, None)?,
            qsa_score: rust(&vk, "qsa::qsa_score", 3, 16, None)?,
            qsa_score_fast: glsl(&vk, "qsa_score_fast", 3, 16, Some(32))?,
            qsa_score_rows: rust(&vk, "qsa::qsa_score_rows", 3, 32, None)?,
            qsa_score_rows_fast: glsl(&vk, "qsa_score_rows_fast", 3, 32, None)?,
            qsa_select: rust(&vk, "qsa_select::qsa_select", 2, 24, Some(32))?,
            qsa_select_rows: rust(&vk, "qsa_select::qsa_select_rows", 2, 32, Some(32))?,
            attention_cells: rust(&vk, "attention_cells::attention_cells", 6, 24, None)?,
            attention_cells_rows: rust(&vk, "attention_cells::attention_cells_rows", 6, 32, None)?,
            attention_cells_fast: glsl(&vk, "attention_cells_fast", 6, 32, Some(32))?,
            attention_cells_gqa: glsl(&vk, "attention_cells_gqa", 6, 32, Some(32))?,
            attention_cells_part: rust(&vk, "attention_cells::attention_cells_part", 6, 32, None)?,
            attention_cells_gqa_part: glsl(&vk, "attention_cells_gqa_part", 6, 32, Some(32))?,
            attention_cells_f16: rust(&vk, "attention_f16::attention_cells_f16", 6, 24, None)?,
            attention_quant_cells: rust(
                &vk,
                "attention_quant::attention_quant_cells",
                8,
                32,
                None,
            )?,
            attention_quant_cells_gqa_rows: glsl(
                &vk,
                "attention_quant_cells_gqa_rows",
                8,
                40,
                Some(32),
            )?,
            attention_quant_cells_gqa_part: glsl(
                &vk,
                "attention_quant_cells_gqa_part",
                8,
                40,
                Some(32),
            )?,
            qsa_attn_cells_coop_qk: glsl(&vk, "qsa_attn_cells_coop_qk", 5, 40, Some(32))?,
            qsa_attn_softmax_f16: glsl(&vk, "qsa_attn_softmax_f16", 3, 16, None)?,
            qsa_attn_cells_coop_pv: glsl(&vk, "qsa_attn_cells_coop_pv", 6, 32, Some(32))?,
            quant_q8_0: rust(&vk, "q8k::quant_q8_0", 3, 16, None)?,
            quant_q8_0_fast: glsl(&vk, "quant_q8_0_fast", 3, 16, Some(32))?,
            quant_q8_k: rust(&vk, "q8k::quant_q8_k", 3, 16, None)?,
            quant_q8_k_fast: glsl(&vk, "quant_q8_k_fast", 3, 16, Some(32))?,
            quant_f16: glsl(&vk, "quant_f16", 3, 16, None)?,
            sgate: glsl(&vk, "sigmoid_gate", 2, 4, None)?,
            sgate_q8: glsl(&vk, "sigmoid_gate_q8", 4, 4, Some(32))?,
            silu_mul: rust(&vk, "silu_mul", 3, 4, None)?,
            silu_mul_q8: glsl(&vk, "silu_mul_q8", 5, 4, Some(32))?,
            swiglu_quant_k: rust(&vk, "q8k::swiglu_quant_k_cpu", 5, 16, None)?,
            swiglu_quant_k_fast: rust(&vk, "q8k::swiglu_quant_k_exp", 5, 16, None)?,
            rows: rust(&vk, "rows::gather_scatter", 3, 16, None)?,
            moe_combine: rust(&vk, "moe::moe_combine", 6, 16, None)?,
            moe_combine_t: rust(&vk, "moe::moe_combine_t", 6, 32, None)?,
        });
        let hp = &cpu.hp;
        if kv == KvKind::F16 && !(hp.n_head_kv * hp.head_dim).is_multiple_of(2) {
            return Err(VkError::new(
                "the f16 KV cache needs an even key/value row width".into(),
            ));
        }
        let (e, hc, he, rank) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank);
        let (nh, nkv, hd, n_rot) = (hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot);
        let lin = &hp.linear;
        let (conv_dim, value_dim, nv) = (lin.conv_dim(), lin.value_dim(), lin.n_v_heads);
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let hc_attn = load_hc(&vk, set, &t("hc_attn"), he, rank, hc, true)?;
            let hc_ffn = load_hc(&vk, set, &t("hc_ffn"), he, rank, hc, true)?;
            let mixer = if hp.recurrent[il] {
                let (qkv, gate) = load_pair(
                    &vk,
                    set,
                    &t("attn_qkv_gate.weight"),
                    &t("attn_qkv.weight"),
                    &t("attn_gate.weight"),
                    e,
                    conv_dim,
                    value_dim,
                )?;
                let (beta, alpha) = load_pair(
                    &vk,
                    set,
                    &t("ssm_beta_alpha.weight"),
                    &t("ssm_beta.weight"),
                    &t("ssm_alpha.weight"),
                    e,
                    nv,
                    nv,
                )?;
                let conv_w = load_vec(&vk, set, &t("ssm_conv1d.weight"))?;
                let dt_bias = load_vec(&vk, set, &t("ssm_dt.bias"))?;
                let a_gain = load_vec(&vk, set, &t("ssm_a"))?;
                let norm = load_vec(&vk, set, &t("ssm_norm.weight"))?;
                let out = load_mat(&vk, set, &t("ssm_out.weight"), e, value_dim)?;
                let hist = alloc_zero(&vk, lin.window_len())?;
                let state = alloc_zero(&vk, lin.state_len())?;
                let hist_mark = alloc_zero(&vk, lin.window_len())?;
                let state_mark = alloc_zero(&vk, lin.state_len())?;
                MixerW::Delta {
                    qkv,
                    gate,
                    beta,
                    alpha,
                    conv_w,
                    dt_bias,
                    a_gain,
                    norm,
                    out,
                    hist,
                    state,
                    hist_mark,
                    state_mark,
                }
            } else {
                let q = load_mat(&vk, set, &t("attn_q.weight"), 2 * hd * nh, e)?;
                let k = load_mat(&vk, set, &t("attn_k.weight"), hd * nkv, e)?;
                let v = load_mat(&vk, set, &t("attn_v.weight"), hd * nkv, e)?;
                let o = load_mat(&vk, set, &t("attn_output.weight"), e, hd * nh)?;
                let q_norm = load_vec(&vk, set, &t("attn_q_norm.weight"))?;
                let k_norm = load_vec(&vk, set, &t("attn_k_norm.weight"))?;
                let kvcells = max_ctx * nkv * hd;
                let (k_bytes, v_bytes, scaled) = match kv {
                    KvKind::F32 => (kvcells * 4, kvcells * 4, false),
                    KvKind::F16 => (kvcells * 2, kvcells * 2, false),
                    KvKind::Int8 => (kvcells, kvcells, true),
                    KvKind::Q4 => (kvcells.div_ceil(2), kvcells.div_ceil(2), true),
                    KvKind::K8V4 => (kvcells, kvcells.div_ceil(2), true),
                };
                let alloc_kv = |n: usize| -> Result<Buffer, VkError> {
                    let b = vk.buffer(n.next_multiple_of(4).max(4) as u64)?;
                    vk.fill_zero(&b)?;
                    Ok(b)
                };
                let kc = alloc_kv(k_bytes)?;
                let vc = alloc_kv(v_bytes)?;
                let (ks, vs) = if scaled {
                    let sn = max_ctx * nkv;
                    (Some(alloc_zero(&vk, sn)?), Some(alloc_zero(&vk, sn)?))
                } else {
                    (None, None)
                };
                let ratio = hp.ratios.get(il).copied().unwrap_or(0);
                let qsa = match (
                    hp.index,
                    ratio,
                    set.tensor_info(&t("indexer.q_proj.weight")),
                ) {
                    (Some((ih, idim, top_k)), r, Some(_)) if r > 0 => {
                        let q_proj = load_mat(&vk, set, &t("indexer.q_proj.weight"), ih * idim, e)?;
                        let k_proj = load_mat(&vk, set, &t("indexer.k_proj.weight"), idim, e)?;
                        let q_norm = load_vec(&vk, set, &t("indexer.q_norm.weight"))?;
                        let k_norm = load_vec(&vk, set, &t("indexer.k_norm.weight"))?;
                        let max_blocks = (max_ctx / r).max(1);
                        let raw = alloc_zero(&vk, max_ctx * idim)?;
                        let pooled = alloc_zero(&vk, max_blocks * idim)?;
                        let scores = alloc_zero(&vk, max_blocks)?;
                        let cells = alloc_zero(&vk, top_k + r - 1)?;
                        Some(QsaW {
                            q_proj,
                            k_proj,
                            q_norm,
                            k_norm,
                            raw,
                            pooled,
                            scores,
                            cells,
                            n_head: ih,
                            dim: idim,
                            top_k,
                            ratio: r,
                            max_blocks,
                        })
                    }
                    _ => None,
                };
                MixerW::Attn {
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
                    qsa,
                }
            };
            let router = load_mat(&vk, set, &t("ffn_gate_inp.weight"), hp.n_expert, e)?;
            let expert = ExpertSpec {
                gate: t("ffn_gate_exps.weight"),
                up: t("ffn_up_exps.weight"),
                down: t("ffn_down_exps.weight"),
                e,
                ff: hp.n_ff_exp,
                nexp: hp.n_expert,
            };
            let geom = expert_geom(set, &expert)?;
            let sh_gate = load_mat(&vk, set, &t("ffn_gate_shexp.weight"), hp.n_ff_shexp, e)?;
            let sh_up = load_mat(&vk, set, &t("ffn_up_shexp.weight"), hp.n_ff_shexp, e)?;
            let sh_down = load_mat(&vk, set, &t("ffn_down_shexp.weight"), e, hp.n_ff_shexp)?;
            let sh_gate_inp = load_mat(&vk, set, &t("ffn_gate_inp_shexp.weight"), 1, e)?;
            let wts = vk.host_buffer_mapped(nbytes(hp.n_expert_used))?;
            let ple = match &hp.ple {
                Some(ph) if ph.layer == il => {
                    let key = load_mat(&vk, set, &t("ple_key.weight"), he, e)?;
                    let value = load_mat(&vk, set, &t("ple_value.weight"), e, e)?;
                    let norm_key = load_vec(&vk, set, &t("ple_norm_key.weight"))?;
                    let norm_query = load_vec(&vk, set, &t("ple_norm_query.weight"))?;
                    let norm_conv = load_vec(&vk, set, &t("ple_norm_conv.weight"))?;
                    let conv_w = load_vec(&vk, set, &t("ple_conv1d.weight"))?;
                    let hist_len = ph.history_len(hc, e);
                    let hist = alloc_zero(&vk, hist_len)?;
                    let hist_mark = alloc_zero(&vk, hist_len)?;
                    Some(PleW {
                        key,
                        value,
                        norm_key,
                        norm_query,
                        norm_conv,
                        conv_w,
                        hist,
                        hist_mark,
                        kern: ph.conv_kernel,
                        dil: ph.ngram,
                    })
                }
                _ => None,
            };
            layers.push(LayerW {
                hc_attn,
                hc_ffn,
                mixer,
                moe: MoeW {
                    router,
                    expert,
                    geom,
                    sh_gate,
                    sh_up,
                    sh_down,
                    sh_gate_inp,
                    wts,
                },
                ple,
            });
        }
        let dummy_len = layers
            .iter()
            .flat_map(|l| l.moe.geom.mats.iter().map(|m| m.per_expert))
            .max()
            .unwrap_or(4)
            .max(4);
        let dummy_expert = vk.buffer(dummy_len)?;
        vk.fill_zero(&dummy_expert)?;
        let head = load_hc(&vk, set, "output_hc", he, rank, hc, false)?;
        let output = load_mat(&vk, set, "output.weight", hp.n_vocab, e)?;
        let ffmax = hp.n_ff_exp.max(hp.n_ff_shexp);
        let max_cols = [
            e,
            he,
            rank,
            hd * nh,
            hd * nkv,
            value_dim,
            conv_dim,
            hp.n_ff_exp,
            hp.n_ff_shexp,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let act_q = vk.buffer(max_cols as u64)?;
        vk.fill_zero(&act_q)?;
        let act_d = alloc_zero(&vk, (max_cols / 32).max(1))?;
        let kvt_words = kquant_tables_words();
        let kvt = vk.buffer((4 * kvt_words.len()) as u64)?;
        vk.upload(
            &kvt,
            &kvt_words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let sc = Box::new(Scratch {
            res: alloc_zero(&vk, he)?,
            xn: alloc_zero(&vk, he)?,
            rounded: alloc_zero(&vk, he.max(rank).max(e))?,
            lo: alloc_zero(&vk, rank)?,
            hcgate: alloc_zero(&vk, he)?,
            cur: alloc_zero(&vk, e)?,
            inject_a: alloc_zero(&vk, hc)?,
            inject_f: alloc_zero(&vk, hc)?,
            mixed: alloc_zero(&vk, e)?,
            ffn: alloc_zero(&vk, e)?,
            qfull: alloc_zero(&vk, 2 * hd * nh)?,
            qraw: alloc_zero(&vk, hd * nh)?,
            gate_attn: alloc_zero(&vk, hd * nh)?,
            kraw: alloc_zero(&vk, hd * nkv)?,
            vraw: alloc_zero(&vk, hd * nkv)?,
            qn: alloc_zero(&vk, hd * nh)?,
            kn: alloc_zero(&vk, hd * nkv)?,
            qrot: alloc_zero(&vk, hd * nh)?,
            attn: alloc_zero(&vk, hd * nh)?,
            cs: alloc_zero(&vk, n_rot.max(1))?,
            scores: alloc_zero(&vk, nh * max_ctx)?,
            attn_part: alloc_zero(&vk, nh * 64 * (hd + 2))?,
            rank_dummy: alloc_zero(&vk, 1)?,
            qkv: alloc_zero(&vk, conv_dim)?,
            z: alloc_zero(&vk, value_dim)?,
            beta: alloc_zero(&vk, nv)?,
            alpha: alloc_zero(&vk, nv)?,
            gb: alloc_zero(&vk, 2 * nv)?,
            conv_out: alloc_zero(&vk, conv_dim)?,
            delta_out: alloc_zero(&vk, value_dim)?,
            normed: alloc_zero(&vk, value_dim)?,
            router_logits: alloc_zero(&vk, hp.n_expert)?,
            route_ids: vk.device_buffer_mapped((hp.n_expert_used.max(1) * 4) as u64)?,
            route_flag: vk.host_buffer_mapped(4)?,
            cur_host: vk.host_readback_mapped((e * 4) as u64)?,
            route_probs: alloc_zero(&vk, hp.n_expert)?,
            logits: alloc_zero(&vk, hp.n_vocab)?,
            ff_gate: alloc_zero(&vk, ffmax * hp.n_expert_used)?,
            ff_up: alloc_zero(&vk, ffmax * hp.n_expert_used)?,
            ff_act: alloc_zero(&vk, ffmax * hp.n_expert_used)?,
            sh_ff_gate: alloc_zero(&vk, ffmax)?,
            sh_ff_up: alloc_zero(&vk, ffmax)?,
            sh_ff_act: alloc_zero(&vk, ffmax)?,
            sh_act_q: vk.buffer(max_cols as u64)?,
            sh_act_d: alloc_zero(&vk, (max_cols / 32).max(1))?,
            down_out: alloc_zero(&vk, hp.n_expert_used * e)?,
            shared_out: alloc_zero(&vk, e)?,
            shared_z: alloc_zero(&vk, 1)?,
            zero: alloc_zero(&vk, 1)?,
            ple_emb: alloc_zero(&vk, e)?,
            ple_key: alloc_zero(&vk, he)?,
            ple_value: alloc_zero(&vk, e)?,
            ple_key_n: alloc_zero(&vk, he)?,
            ple_query_n: alloc_zero(&vk, he)?,
            ple_gated: alloc_zero(&vk, he)?,
            ple_gates: alloc_zero(&vk, hc)?,
            ple_gated_n: alloc_zero(&vk, he)?,
            ple_conv_out: alloc_zero(&vk, he)?,
            qsa_qraw: alloc_zero(&vk, hp.index.map_or(1, |(h, d, _)| h * d))?,
            qsa_qn0: alloc_zero(&vk, hp.index.map_or(1, |(h, d, _)| h * d))?,
            qsa_qn: alloc_zero(&vk, hp.index.map_or(1, |(h, d, _)| h * d))?,
            qsa_cs_key: alloc_zero(&vk, n_rot.max(1))?,
            qsa_cs_query: alloc_zero(&vk, n_rot.max(1))?,
            act_q,
            act_d,
            act_q2: vk.buffer(max_cols as u64)?,
            act_d2: alloc_zero(&vk, (max_cols / 32).max(1))?,
            cur_sh_q: vk.buffer(max_cols as u64)?,
            cur_sh_d: alloc_zero(&vk, (max_cols / 32).max(1))?,
            kvt,
        });
        let chunk = chunk_rows_for(hp, max_ctx, expert_cache_bytes, vk.free_bytes_now());
        let max_dense_rows = layers
            .iter()
            .map(|l| match &l.mixer {
                MixerW::Attn { qsa: Some(q), .. } => (q.top_k + q.ratio - 1).min(chunk),
                MixerW::Attn { qsa: None, .. } => chunk,
                MixerW::Delta { .. } => 1,
            })
            .max()
            .unwrap_or(chunk);
        let csc = Box::new(ChunkScratch::new(&vk, hp, max_ctx, chunk, max_dense_rows)?);
        let mut host_specs = Vec::with_capacity(layers.len());
        for l in &layers {
            let spec = &l.moe.expert;
            let make = |name: &str, cols: usize, rows: usize| -> Result<HostMatSpec, VkError> {
                let info = set
                    .tensor_info(name)
                    .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
                let ty = info.ty;
                let rb = row_bytes(ty, cols)?;
                let stored_rows = info.dims.get(1).copied().unwrap_or(0) as usize;
                if info.dims.first().copied() != Some(cols as u64)
                    || info.dims.len() < 3
                    || info.dims[2] as usize != spec.nexp
                    || rows > stored_rows
                {
                    return Err(VkError::new(format!(
                        "{name}: dims {:?}, want [{cols}, >= {rows}, {}]",
                        info.dims, spec.nexp
                    )));
                }
                Ok(HostMatSpec {
                    name: name.to_owned(),
                    ty,
                    rows,
                    cols,
                    stored_rows,
                    row_bytes: rb,
                })
            };
            host_specs.push(HostLayerSpec {
                mats: [
                    make(&spec.gate, spec.e, spec.ff)?,
                    make(&spec.up, spec.e, spec.ff)?,
                    make(&spec.down, spec.ff, spec.e)?,
                ],
            });
        }
        let route_len = hp.n_layer.saturating_mul(hp.n_expert);
        let align = vk.storage_offset_alignment().max(256);
        let mut layer_layouts = Vec::with_capacity(layers.len());
        for l in &layers {
            let mut offsets = [0u64; 3];
            let mut at = 0u64;
            for (j, m) in l.moe.geom.mats.iter().enumerate() {
                offsets[j] = at;
                let len = m.per_expert.max(4).next_multiple_of(align);
                at = at
                    .checked_add(len)
                    .ok_or_else(|| VkError::new("expert slot size overflows".into()))?;
            }
            layer_layouts.push(SlotLayout { offsets, bytes: at });
        }
        let cache = ExpertCache::new(
            &vk,
            expert_cache_bytes,
            hp.n_layer.saturating_mul(hp.n_expert),
            hp.n_expert,
            hp.n_expert_used,
            &layer_layouts,
            segment_bytes,
        )?;
        let mut pin_rank = vec![u32::MAX; route_len];
        let mut host_rank = Vec::with_capacity(route_len);
        let mut ranked_seen = vec![false; route_len];
        let n_class = cache.class_slots.len();
        if let Some(prof) = profile {
            let mut next_rank = vec![0u32; n_class];
            for &(l, e) in &prof.ranked {
                let li = l as usize;
                let ei = e as usize;
                let Some(&class) = cache.layer_class.get(li) else {
                    continue;
                };
                if ei >= hp.n_expert {
                    continue;
                }
                let flat = li * hp.n_expert + ei;
                let rank = &mut next_rank[class];
                pin_rank[flat] = *rank;
                *rank = rank.saturating_add(1);
                if !ranked_seen[flat] {
                    ranked_seen[flat] = true;
                    host_rank.push(flat as u32);
                }
            }
        }
        for (flat, seen) in ranked_seen.iter().enumerate() {
            if !*seen {
                host_rank.push(flat as u32);
            }
        }
        let n_layer = hp.n_layer;
        let expert_templates = (0..n_layer).map(|_| None).collect();
        let pin_limit_init: Vec<usize> = cache
            .class_slots
            .iter()
            .map(|&slots| slots * 19 / 20)
            .collect();
        let tab_entries = (chunk * hp.n_expert_used + 127 * hp.n_expert).max(64);
        let mut slot_tabs = Vec::with_capacity(12);
        for _ in 0..12 {
            slot_tabs.push(vk.device_buffer_mapped((tab_entries * 16) as u64)?);
        }
        let mut expert_addrs = vk.device_buffer_mapped((route_len * 24).max(24) as u64)?;
        let dummy_addr = dummy_expert.device_address();
        let mut addr_init = vec![0u8; (route_len * 24).max(24)];
        for i in 0..route_len * 3 {
            addr_init[i * 8..i * 8 + 8].copy_from_slice(&dummy_addr.to_le_bytes());
        }
        expert_addrs.write(0, &addr_init)?;
        let mut layer_events = Vec::with_capacity(n_layer);
        for _ in 0..n_layer {
            layer_events.push(vk.new_signal()?);
        }
        let n_vocab_out = hp.n_vocab;
        let he_out = hp.n_embd * hp.hc;
        let logits_host = vk.host_readback_mapped((n_vocab_out * 4).max(4) as u64)?;
        let topk = crate::topk::TopK::new(&vk, n_vocab_out.max(1))?;
        let topk_host = vk.host_readback_mapped(crate::topk::TopK::out_bytes(
            n_vocab_out.max(1),
            crate::topk::TopK::MAX_K,
        ))?;
        let residual_host = vk.host_readback_mapped((he_out * 4).max(4) as u64)?;
        let miss_stage = vk.host_buffer_mapped((hp.n_expert_used * e * 4).max(4) as u64)?;
        let join_event = vk.new_signal()?;
        let qsa_key_host = RefCell::new(vk.host_buffer_mapped((hp.n_rot.max(1) * 4) as u64)?);
        let engine = Self {
            cpu,
            set,
            max_ctx,
            chunk,
            pipes,
            w: Box::new(Weights {
                output,
                head,
                layers,
            }),
            sc,
            csc,
            kv,
            pos: 0,
            prev: Vec::new(),
            mark_pos: Cell::new(None),
            mark_prev: RefCell::new(Vec::new()),
            cache: RefCell::new(cache),
            host_cache: RefCell::new(HostCache::new()),
            host_specs,
            host_rank,
            slot_tabs: RefCell::new(slot_tabs),
            expert_addrs: RefCell::new(expert_addrs),
            route_counts: RefCell::new(vec![0; route_len]),
            pin_rank,
            pin_limit: RefCell::new(pin_limit_init),
            cpu_experts: 0,
            cpu_layers: (0..n_layer).map(|_| None).collect::<Vec<_>>(),
            cpu_stats: CpuPoolStats::new(),
            qsa_selections: AtomicU64::new(0),
            logits_host,
            topk,
            topk_host,
            want_top: 0,
            residual_host,
            miss_stage: RefCell::new(miss_stage),
            join_event,
            qsa_key_host,
            expert_templates,
            dummy_expert,
            layer_events,
            flag_seq: Cell::new(0),
            vk,
        };
        if let Some(prof) = profile {
            let hp = &engine.cpu.hp;
            if prof.n_layers as usize != hp.n_layer || prof.n_expert as usize != hp.n_expert {
                return Err(VkError::new(format!(
                    "expert profile is for {} layers x {} experts, the model has {} x {}",
                    prof.n_layers, prof.n_expert, hp.n_layer, hp.n_expert
                )));
            }
            let (class_slots, layer_class) = {
                let c = engine.cache.borrow();
                (c.class_slots.clone(), c.layer_class.clone())
            };
            let mut used = vec![0usize; class_slots.len()];
            let mut per_layer: Vec<Vec<usize>> = vec![Vec::new(); hp.n_layer];
            for &(l, e) in &prof.ranked {
                if class_slots.iter().zip(&used).all(|(cap, &n)| n >= *cap) {
                    break;
                }
                let (li, ei) = (l as usize, e as usize);
                if li >= hp.n_layer || ei >= hp.n_expert {
                    return Err(VkError::new(format!(
                        "expert profile ranks expert {e} of layer {l}, outside {} x {}",
                        hp.n_layer, hp.n_expert
                    )));
                }
                let class = layer_class[li];
                if used[class] >= class_slots[class] {
                    continue;
                }
                if per_layer[li].contains(&ei) {
                    continue;
                }
                per_layer[li].push(ei);
                used[class] += 1;
            }
            for (li, ids) in per_layer.into_iter().enumerate() {
                if !ids.is_empty() {
                    engine.ensure_experts(li, &ids, false)?;
                }
            }
        }
        if engine.cache.borrow().capacity >= engine.cache.borrow().total_experts {
            let hp = &engine.cpu.hp;
            for li in 0..hp.n_layer {
                let ids: Vec<usize> = (0..hp.n_expert).collect();
                engine.ensure_experts(li, &ids, false)?;
            }
        }
        engine.cache.borrow_mut().reset_stats();
        let mut engine = engine;
        let cpu = strata_gguf::switch::number::<usize>("STRATA_CPU_EXPERTS")
            .unwrap_or(0)
            .min(64);
        if cpu > 0 {
            engine.enable_cpu_experts(cpu)?;
        }
        Ok(engine)
    }

    /// Enables the CPU expert pool for this engine: up to `experts` routed experts per decode token (the highest
    /// selected slots, a fixed rule on the ids) are computed on the host from the GGUF views, while the device
    /// computes the rest and the shared expert. Prompt chunks stay on the device. 0 disables it; `STRATA_CPU_EXPERTS`
    /// sets it at open (see also [`Self::set_cpu_experts_auto`]).
    ///
    /// # Errors
    /// [`VkError`] when a routed tensor cannot be viewed by the CPU matrix kernels.
    pub fn enable_cpu_experts(&mut self, experts: usize) -> Result<(), VkError> {
        self.set_cpu_experts(experts)
    }

    /// Loads the host GGUF views of every layer's routed expert matrices if they are not loaded (cheap views; used by
    /// the CPU expert pool and the production-width decode miss path).
    fn load_cpu_layers(&mut self) -> Result<(), VkError> {
        if self.cpu_layers.iter().all(Option::is_some) {
            return Ok(());
        }
        let mut layers = Vec::with_capacity(self.w.layers.len());
        for l in &self.w.layers {
            layers.push(Some(CpuLayer::load(self.set, &l.moe.expert)?));
        }
        self.cpu_layers = layers;
        Ok(())
    }

    /// Sets the CPU expert pool count (`k` experts per decode token, clamped to 64; 0 is off). Loads the host views on
    /// first use; turning the pool off drops them.
    ///
    /// # Errors
    /// [`VkError`] when a routed tensor cannot be viewed by the CPU matrix kernels.
    pub fn set_cpu_experts(&mut self, k: usize) -> Result<(), VkError> {
        let k = k.min(64);
        if k == 0 {
            self.cpu_experts = 0;
            self.cpu_layers.fill(None);
            return Ok(());
        }
        if self.cpu_layers.iter().all(Option::is_none) {
            let mut layers = Vec::with_capacity(self.w.layers.len());
            for l in &self.w.layers {
                layers.push(Some(CpuLayer::load(self.set, &l.moe.expert)?));
            }
            self.cpu_layers = layers;
        }
        self.cpu_experts = k;
        Ok(())
    }

    /// The server's default for the CPU expert pool: off unless `STRATA_CPU_EXPERTS` is set. The synchronous host
    /// matvecs are slower than the device engine at its current decode speed (a real-prompt 8k decode measured
    /// 24 -> 36 tok/s with three host experts against the device-only path), so the automatic choice is 0; an explicit
    /// value (including 0) still wins.
    ///
    /// # Errors
    /// As [`Self::set_cpu_experts`].
    pub fn set_cpu_experts_auto(&mut self, _drafting: bool) -> Result<(), VkError> {
        if strata_gguf::switch::number::<usize>("STRATA_CPU_EXPERTS").is_none() {
            self.set_cpu_experts(0)?;
        }
        Ok(())
    }

    /// The CPU expert pool's counters.
    #[must_use]
    pub fn cpu_pool_counts(&self) -> CpuPoolCounts {
        self.cpu_stats.snapshot()
    }

    /// QSA cell selections dispatched so far (per token per sparse attention layer past the dense width).
    #[must_use]
    pub fn qsa_selections(&self) -> u64 {
        self.qsa_selections.load(Ordering::Relaxed)
    }

    /// Current position in the sequence.
    #[must_use]
    pub fn position(&self) -> u32 {
        self.pos
    }

    /// Number of main layers (the MTP block is skipped, ADR 0049).
    #[must_use]
    pub fn n_layer(&self) -> usize {
        self.cpu.hp.n_layer
    }

    /// Vocabulary size.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.cpu.hp.n_vocab
    }

    /// Experts per layer.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.cpu.hp.n_expert
    }

    /// Slots of the device expert cache.
    #[must_use]
    pub fn expert_slots(&self) -> usize {
        self.cache.borrow().capacity
    }

    /// Segment buffers of the device expert cache (`ceil` to the configured/segment default slot count).
    #[must_use]
    pub fn expert_segments(&self) -> usize {
        self.cache.borrow().segments.len()
    }

    /// Slots per segment buffer of the device expert cache.
    #[must_use]
    pub fn expert_segment_slots(&self) -> usize {
        self.cache.borrow().per_segment
    }

    /// Routed-expert uses since the last call (layer-major `n_layer * n_expert`), zeroed for the next interval.
    pub fn take_route_counts(&self) -> Vec<u64> {
        let mut rc = self.route_counts.borrow_mut();
        let out = rc.clone();
        rc.fill(0);
        out
    }

    /// The routed-expert use counters `(layer * n_expert + expert)` without resetting them.
    pub fn route_counts_snapshot(&self) -> Vec<u64> {
        self.route_counts.borrow().clone()
    }

    /// Re-places the device slot pool from `counts` (layer-major `n_layer * n_expert`): up to `max_swaps` experts per
    /// layer replace colder resident experts (strictly hotter counts; ties stay), as in the HIP engine's swap pass.
    /// Empty slots are filled first (up to `max_swaps` in all). The profile pin rank is refreshed so the resident hot
    /// experts survive the next layer-major prefill's expert scan. Returns the number of experts loaded.
    ///
    /// # Errors
    /// [`VkError`] on a device/upload failure or a `counts` length mismatch.
    pub fn adapt_from_counts(
        &mut self,
        counts: &[u64],
        max_swaps: usize,
    ) -> Result<usize, VkError> {
        let hp = self.cpu.hp.clone();
        let nexp = hp.n_expert;
        let total = hp.n_layer * nexp;
        if counts.len() != total {
            return Err(VkError::new(format!(
                "route counts hold {} cells, the model {total}",
                counts.len()
            )));
        }
        if max_swaps == 0 {
            return Ok(0);
        }
        let mut swaps = 0usize;
        // Empty slots: fill the hottest non-resident experts, respecting each size class's free slots (old free-slot
        // behaviour, capped by max_swaps).
        {
            let (mut free_by_class, layer_class) = {
                let c = self.cache.borrow();
                let mut free = vec![0usize; c.class_slots.len()];
                for slot in 0..c.capacity {
                    if c.slot_contents[slot].is_none() {
                        free[c.slot_class[slot]] += 1;
                    }
                }
                (free, c.layer_class.clone())
            };
            let free: usize = free_by_class.iter().sum();
            if free > 0 {
                let mut candidates: Vec<(u64, usize, usize, usize)> = Vec::new();
                {
                    let c = self.cache.borrow();
                    for (flat, &count) in counts.iter().enumerate() {
                        if count > 0 && c.slot_of[flat].is_none() {
                            let il = flat / nexp;
                            let class = layer_class[il];
                            if free_by_class[class] > 0 {
                                candidates.push((count, class, il, flat % nexp));
                            }
                        }
                    }
                }
                candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
                let limit = max_swaps.min(free);
                let mut picked = 0usize;
                let mut per_layer: Vec<Vec<usize>> = vec![Vec::new(); hp.n_layer];
                for (_, class, il, id) in candidates {
                    if picked >= limit {
                        break;
                    }
                    if free_by_class[class] == 0 {
                        continue;
                    }
                    free_by_class[class] -= 1;
                    per_layer[il].push(id);
                    picked += 1;
                }
                for (il, ids) in per_layer.into_iter().enumerate() {
                    if !ids.is_empty() {
                        self.ensure_experts(il, &ids, false)?;
                        swaps += ids.len();
                    }
                }
            }
        }
        let resident: Vec<bool> = {
            let c = self.cache.borrow();
            (0..total).map(|flat| c.slot_of[flat].is_some()).collect()
        };
        let planned = strata_engine::expert_plan::plan_swaps(counts, &resident, nexp, max_swaps);
        if !planned.is_empty() {
            let mut per_layer: Vec<Vec<(usize, usize)>> = vec![Vec::new(); hp.n_layer];
            for (il, hot, cold) in planned {
                per_layer[il].push((hot, cold));
            }
            for (il, list) in per_layer.into_iter().enumerate() {
                if list.is_empty() {
                    continue;
                }
                let base = il * nexp;
                let mut hots = Vec::with_capacity(list.len());
                let mut colds: Vec<usize> = Vec::with_capacity(list.len());
                {
                    let mut c = self.cache.borrow_mut();
                    for (hot, cold) in list {
                        let cold_flat = base + cold;
                        let hot_flat = base + hot;
                        if c.slot_of[hot_flat].is_some() {
                            continue;
                        }
                        let Some(slot) = c.slot_of[cold_flat] else {
                            continue;
                        };
                        c.slot_of[cold_flat] = None;
                        c.slot_contents[slot] = None;
                        c.resident = c.resident.saturating_sub(1);
                        hots.push(hot);
                        colds.push(cold_flat);
                    }
                    c.bytes = c.resident_bytes();
                }
                if !colds.is_empty() {
                    let dummy = self.dummy_addr_bytes();
                    let mut addrs = self.expert_addrs.borrow_mut();
                    for flat in colds {
                        addrs.write(flat * 24, &dummy)?;
                    }
                }
                if !hots.is_empty() {
                    self.ensure_experts(il, &hots, false)?;
                    swaps += hots.len();
                }
            }
        }
        // Rank the resident experts first (by counts, then old profile rank) within each size class so a layer scan
        // evicts the coldest of its own class.
        let (resident, layer_class) = {
            let c = self.cache.borrow();
            (
                (0..total)
                    .map(|flat| c.slot_of[flat].is_some())
                    .collect::<Vec<bool>>(),
                c.layer_class.clone(),
            )
        };
        let old_rank = self.pin_rank.clone();
        let mut order: Vec<usize> = (0..total).collect();
        order.sort_by(|&a, &b| {
            let ca = layer_class[a / nexp];
            let cb = layer_class[b / nexp];
            ca.cmp(&cb)
                .then_with(|| resident[b].cmp(&resident[a]))
                .then_with(|| counts[b].cmp(&counts[a]))
                .then_with(|| old_rank[a].cmp(&old_rank[b]))
                .then(a.cmp(&b))
        });
        let mut next = vec![0u32; layer_class.iter().copied().max().map_or(0, |m| m + 1)];
        for flat in order {
            let class = layer_class[flat / nexp];
            self.pin_rank[flat] = next[class];
            next[class] = next[class].saturating_add(1);
        }
        Ok(swaps)
    }

    /// Restores the hottest ranked experts of every size class into the device pool (the reverse of the layer-major
    /// prefill scan, which leaves a whole layer's experts in the unpinned slots). Uses `pin_rank` (profile or adapted
    /// counts); a pool with no ranked experts is left unchanged. Returns the number of experts loaded.
    ///
    /// # Errors
    /// [`VkError`] on a device/upload failure.
    pub fn restore_profile_placement(&mut self) -> Result<usize, VkError> {
        let hp = self.cpu.hp.clone();
        let nexp = hp.n_expert;
        let (class_slots, layer_class) = {
            let c = self.cache.borrow();
            (c.class_slots.clone(), c.layer_class.clone())
        };
        let mut missing: Vec<Vec<usize>> = vec![Vec::new(); hp.n_layer];
        {
            let c = self.cache.borrow();
            for il in 0..hp.n_layer {
                let cap = class_slots.get(layer_class[il]).copied().unwrap_or(0);
                if cap == 0 {
                    continue;
                }
                for id in 0..nexp {
                    let flat = il * nexp + id;
                    if (self.pin_rank[flat] as usize) < cap && c.slot_of[flat].is_none() {
                        missing[il].push(id);
                    }
                }
            }
        }
        let total: usize = missing.iter().map(Vec::len).sum();
        if total == 0 {
            return Ok(0);
        }
        // Protect every top-ranked expert of each class while the missing ones load, so the pass only evicts non-ranked
        // slots (the prefill scan's leftover layer).
        *self.pin_limit.borrow_mut() = class_slots;
        let mut loaded = 0usize;
        for (il, ids) in missing.into_iter().enumerate() {
            if !ids.is_empty() {
                self.ensure_experts(il, &ids, false)?;
                loaded += ids.len();
            }
        }
        Ok(loaded)
    }

    /// Loads the hottest non-resident experts (by `scores`, layer-major `n_layer * n_expert`) into the pool's empty
    /// slots, at most `max_experts`, batched per layer, without evicting a resident expert. Empty slots appear when the
    /// governor grows the cache between requests; a profile or the learned route counts rank them. Returns the number
    /// loaded.
    ///
    /// # Errors
    /// [`VkError`] on a device/upload failure or a `scores` length mismatch.
    pub fn preload_hottest(&self, scores: &[u64], max_experts: usize) -> Result<usize, VkError> {
        let hp = &self.cpu.hp;
        let nexp = hp.n_expert;
        let nlayer = hp.n_layer;
        let total = nlayer * nexp;
        if scores.len() != total {
            return Err(VkError::new(format!(
                "expert scores hold {} cells, the model {total}",
                scores.len()
            )));
        }
        let (free_by_class, layer_class) = {
            let c = self.cache.borrow();
            let mut free = vec![0usize; c.class_slots.len()];
            for slot in 0..c.capacity {
                if c.slot_contents[slot].is_none() {
                    free[c.slot_class[slot]] += 1;
                }
            }
            (free, c.layer_class.clone())
        };
        let free_slots: usize = free_by_class.iter().sum();
        let want = max_experts.min(free_slots);
        if want == 0 {
            return Ok(0);
        }
        let mut candidates: Vec<(u64, usize, usize, usize)> = Vec::new();
        {
            let c = self.cache.borrow();
            for (flat, &score) in scores.iter().enumerate() {
                if score > 0 && c.slot_of[flat].is_none() {
                    let il = flat / nexp;
                    let class = layer_class[il];
                    if free_by_class[class] > 0 {
                        candidates.push((score, class, il, flat % nexp));
                    }
                }
            }
        }
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3)));
        let mut free_left = free_by_class;
        let mut per_layer: Vec<Vec<usize>> = vec![Vec::new(); nlayer];
        let mut chosen = 0usize;
        for (_, class, il, id) in candidates {
            if chosen >= want {
                break;
            }
            if free_left[class] == 0 {
                continue;
            }
            free_left[class] -= 1;
            per_layer[il].push(id);
            chosen += 1;
        }
        let mut loaded = 0usize;
        for (il, ids) in per_layer.into_iter().enumerate() {
            if !ids.is_empty() {
                self.ensure_experts(il, &ids, false)?;
                loaded += ids.len();
            }
        }
        Ok(loaded)
    }

    /// Bytes of the delta-net windows and states and of the PLE history (not their rollback copies).
    #[must_use]
    pub fn recurrent_bytes(&self) -> usize {
        let hp = &self.cpu.hp;
        let delta = self
            .w
            .layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerW::Delta { .. }))
            .count()
            * (hp.linear.window_len() + hp.linear.state_len())
            * 4;
        let ple = hp
            .ple
            .as_ref()
            .map_or(0, |p| 4 * p.history_len(hp.hc, hp.n_embd));
        delta + ple
    }

    /// KV bytes the sequence holds at its current position: attention KV cells and the QSA indexer keys, f32.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let hp = &self.cpu.hp;
        let pos = self.pos as usize;
        let width = hp.n_head_kv * hp.head_dim;
        let cells = pos * width;
        let (kb, vb) = kv_side_bytes(self.kv, cells);
        let mut bytes = 0usize;
        for l in &self.w.layers {
            if let MixerW::Attn { qsa, .. } = &l.mixer {
                bytes += kb + vb;
                if kv_scaled(self.kv) {
                    bytes += 8 * pos * hp.n_head_kv;
                }
                if let Some(q) = qsa {
                    bytes += 4 * (pos * q.dim + (pos / q.ratio) * q.dim);
                }
            }
        }
        bytes
    }

    /// The model fingerprint stored in slot files.
    #[must_use]
    pub fn model_id(&self) -> String {
        self.set.model_id().to_string()
    }

    /// A lower bound of the slot-file size at the current position (the f32 state, without the token ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let hp = &self.cpu.hp;
        let pos = self.pos as usize;
        let width = hp.n_head_kv * hp.head_dim;
        let mut n = 1024 + pos * 4;
        let cells = pos * width;
        let (kb, vb) = kv_side_bytes(self.kv, cells);
        for l in &self.w.layers {
            match &l.mixer {
                MixerW::Delta { .. } => {
                    n += 4 * (hp.linear.window_len() + hp.linear.state_len());
                }
                MixerW::Attn { qsa, .. } => {
                    n += kb + vb;
                    if kv_scaled(self.kv) {
                        n += 8 * pos * hp.n_head_kv;
                    }
                    if let Some(q) = qsa {
                        n += 4 * (pos * q.dim + (pos / q.ratio) * q.dim);
                    }
                }
            }
        }
        if let Some(ph) = &hp.ple {
            n += 4 * ph.history_len(hp.hc, hp.n_embd);
        }
        n
    }

    /// Device bytes currently held by the expert cache.
    #[must_use]
    pub fn expert_cache_bytes(&self) -> u64 {
        self.cache.borrow().bytes
    }

    /// Host bytes currently held by the expert host cache.
    #[must_use]
    pub fn host_cache_bytes(&self) -> u64 {
        self.host_cache.borrow().bytes()
    }

    /// Whether the host RAM expert cache policy is enabled for this engine (`STRATA_HOST_EXPERT_CACHE`, default on).
    #[must_use]
    pub fn host_expert_cache_enabled(&self) -> bool {
        self.host_cache.borrow().enabled()
    }

    /// `(hits, misses, resident bytes, soft ceiling bytes)` of the host cache.
    #[must_use]
    pub fn host_expert_cache_stats(&self) -> (u64, u64, u64, u64) {
        self.host_cache.borrow().stats()
    }

    /// `(copy nanoseconds, copied bytes, chunk-allocation nanoseconds)` spent staging host-cache misses from the GGUF
    /// since the last call, then reset.
    #[must_use]
    pub fn take_host_copy(&self) -> (u64, u64, u64) {
        self.host_cache.borrow_mut().take_copy()
    }

    /// Loads one expert's three matrices from the GGUF into a host-cache entry: raw stored bytes for k-quant layers
    /// (consumed directly by the CPU `Matrix` kernels and padded to the device slot at staging), prepared device
    /// bytes for the other kinds. Counts the copy time and bytes for [`Self::take_host_copy`].
    fn load_host_expert(&self, il: usize, id: usize) -> Result<Arc<HostExpert>, VkError> {
        let hp = &self.cpu.hp;
        if id >= hp.n_expert {
            return Err(VkError::new(format!(
                "expert {id} outside layer {il}'s {} experts",
                hp.n_expert
            )));
        }
        let spec = &self.host_specs[il];
        let geom = &self.w.layers[il].moe.geom;
        let all_quant = geom.mats.iter().all(|m| matches!(m.kind, WKind::Quant(_)));
        let started = std::time::Instant::now();
        if all_quant {
            let mut mats: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut total = 0u64;
            for (j, m) in spec.mats.iter().enumerate() {
                let offset = id
                    .checked_mul(m.stored_rows)
                    .and_then(|r| r.checked_mul(m.row_bytes))
                    .ok_or_else(|| {
                        VkError::new(format!("{}: expert {id} offset overflows", m.name))
                    })?;
                let len = m.rows.saturating_mul(m.row_bytes);
                let mut bytes = vec![0u8; len];
                if self
                    .set
                    .read_tensor_range(&m.name, offset as u64, &mut bytes)
                    .is_err()
                {
                    let data = self
                        .set
                        .tensor_data(&m.name)
                        .map_err(|e| VkError::new(format!("{}: {e}", m.name)))?;
                    let end = offset.saturating_add(len);
                    if end > data.len() {
                        return Err(VkError::new(format!(
                            "{}: data ends before expert {id}",
                            m.name
                        )));
                    }
                    bytes.copy_from_slice(&data[offset..end]);
                }
                total = total.saturating_add(bytes.len() as u64);
                mats[j] = bytes;
            }
            let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.host_cache.borrow_mut().note_copy(ns, total);
            return Ok(Arc::new(HostExpert {
                mats,
                bytes: total,
                raw: true,
            }));
        }
        let mut mats: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut total = 0u64;
        for (j, m) in spec.mats.iter().enumerate() {
            let pm = prep_rows(
                self.set,
                &m.name,
                m.cols,
                m.rows,
                0,
                Some((id, hp.n_expert)),
            )?;
            if pm.bytes.len() as u64 != geom.mats[j].per_expert {
                return Err(VkError::new(format!(
                    "{}: expert {id} prepared {} bytes, slot wants {}",
                    m.name,
                    pm.bytes.len(),
                    geom.mats[j].per_expert
                )));
            }
            total = total.saturating_add(pm.bytes.len() as u64);
            mats[j] = pm.bytes;
        }
        let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.host_cache.borrow_mut().note_copy(ns, total);
        Ok(Arc::new(HostExpert {
            mats,
            bytes: total,
            raw: false,
        }))
    }

    /// Stages the hottest non-resident experts from the profile/preload order into the host cache at load, up to
    /// `budget` bytes (the HIP `DEFAULT_HOST_EXPERT_PRELOAD_MIB` analogue) and the policy's ceilings/`MemAvailable`
    /// reserve. Device-resident and already cached experts are skipped.
    ///
    /// # Errors
    /// [`VkError`] when reading an expert from the GGUF fails.
    pub fn preload_host_experts(&self, budget: u64) -> Result<HostPreloadReport, VkError> {
        let mut report = HostPreloadReport::default();
        if budget == 0 || !self.host_cache.borrow().enabled() {
            return Ok(report);
        }
        let ceiling = self.host_cache.borrow().capacity();
        let budget = budget.min(ceiling);
        let hp = &self.cpu.hp;
        let nexp = hp.n_expert.max(1);
        for &flat in &self.host_rank {
            if report.bytes >= budget {
                break;
            }
            let flat = flat as usize;
            let il = flat / nexp;
            let id = flat % nexp;
            if self.cache.borrow().slot_of[flat].is_some() {
                continue;
            }
            if self.host_cache.borrow().contains(flat as u32) {
                continue;
            }
            let estimate = self.w.layers[il].moe.geom.stored_total;
            if report.bytes.saturating_add(estimate) > budget {
                break;
            }
            let host = self.load_host_expert(il, id)?;
            let actual = host.bytes;
            if report.bytes.saturating_add(actual) > budget {
                break;
            }
            if !self.host_cache.borrow_mut().admit(flat as u32, host, &[]) {
                break;
            }
            report.experts += 1;
            report.bytes = report.bytes.saturating_add(actual);
        }
        Ok(report)
    }

    /// The device bytes the expert slot pool currently allocates.
    #[must_use]
    pub fn expert_cache_capacity_bytes(&self) -> u64 {
        self.cache.borrow().allocated_bytes()
    }

    /// The device bytes the slot pool would hold if every expert were resident (the ceiling for growth).
    #[must_use]
    pub fn expert_total_bytes(&self) -> u64 {
        self.cache.borrow().total_bytes()
    }

    /// The slot bytes a pool needs to hold one layer's selected experts in every layer class (S19-R053).
    #[must_use]
    pub fn expert_floor_bytes(&self) -> u64 {
        let c = self.cache.borrow();
        let want = c.min_slots.min(c.n_expert) as u64;
        c.classes.iter().map(|l| l.bytes * want).sum()
    }

    /// Re-sizes the expert slot pool to `budget` bytes between requests (whole segments are added or dropped), returning
    /// `(bytes freed, bytes added)`.
    ///
    /// # Errors
    /// [`VkError`] when a new segment cannot be allocated.
    pub fn resize_expert_cache_bytes(&mut self, budget: u64) -> Result<(u64, u64), VkError> {
        let r = self.cache.borrow_mut().resize(&self.vk, budget);
        self.rebuild_expert_addrs()?;
        r
    }

    /// The card's `(free, budget)` device memory now, when the driver reports a budget.
    #[must_use]
    pub fn device_memory_bytes(&self) -> Option<(u64, u64)> {
        self.vk.memory_budget_now()
    }

    /// The card's free device memory now, when the driver reports a budget.
    #[must_use]
    pub fn device_free_bytes(&self) -> Option<u64> {
        self.vk.free_bytes_now()
    }

    /// The number of routed experts currently resident in the device slot pool.
    #[must_use]
    pub fn expert_resident_slots(&self) -> usize {
        self.cache.borrow().resident
    }

    /// Device and host residency of every routed expert, layer-major (`il * n_expert + id`): whether the device slot pool
    /// holds it, and whether the host expert cache does. A test and diagnostic accessor.
    #[must_use]
    pub fn expert_residency(&self) -> (Vec<bool>, Vec<bool>) {
        let c = self.cache.borrow();
        let h = self.host_cache.borrow();
        let device = c.slot_of.iter().map(Option::is_some).collect();
        let host = (0..c.slot_of.len()).map(|f| h.contains(f as u32)).collect();
        (device, host)
    }

    /// The raw stored bytes of expert `id` of layer `il` in the host cache, one `Vec` per matrix (gate, up, down), or
    /// `None` when it is not cached or the cache holds prepared device bytes. A test accessor.
    #[must_use]
    pub fn host_expert_raw(&self, il: usize, id: usize) -> Option<Vec<Vec<u8>>> {
        let flat = u32::try_from(il * self.cpu.hp.n_expert + id).ok()?;
        let host = self.host_cache.borrow().peek(flat)?;
        host.raw.then(|| host.mats.to_vec())
    }

    /// Routed-expert cache counters since the last call (hits, misses, missed bytes read from host memory).
    pub fn take_expert_stats(&self) -> strata_engine::expert_plan::ExpertStats {
        let mut c = self.cache.borrow_mut();
        let s = strata_engine::expert_plan::ExpertStats {
            hits: c.hits,
            misses: c.misses,
            read_bytes: c.read_bytes,
        };
        c.hits = 0;
        c.misses = 0;
        c.read_bytes = 0;
        s
    }

    /// The prompt chunk height this engine uses (up to [`CHUNK`] rows).
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        self.chunk
    }

    /// Resets the sequence state: position, conv histories, recurrent states and the PLE history. Attention KV and
    /// indexer cells are addressed only up to the new position, so their old contents stay dead and are not zeroed.
    pub fn reset(&mut self) -> Result<(), VkError> {
        self.pos = 0;
        self.prev.clear();
        self.mark_pos.set(None);
        self.mark_prev.borrow_mut().clear();
        for l in &self.w.layers {
            if let MixerW::Delta { hist, state, .. } = &l.mixer {
                self.vk.fill_zero(hist)?;
                self.vk.fill_zero(state)?;
            }
            if let Some(p) = &l.ple {
                self.vk.fill_zero(&p.hist)?;
            }
        }
        Ok(())
    }

    /// The sequence as the CPU engine's state: conv histories and recurrent states of the delta layers, the first
    /// `pos` KV cells and QSA indexer caches of the attention layers, the PLE history and the n-gram ring.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure or a model whose PLE block is not loaded on a layer.
    pub fn state(&self) -> Result<SeqState4, VkError> {
        let hp = &self.cpu.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let pos = self.pos as usize;
        let cells = pos * width;
        let (kb, vb) = kv_side_bytes(self.kv, cells);
        let mut parts: Vec<(&Buffer, u64)> = Vec::new();
        for l in &self.w.layers {
            match &l.mixer {
                MixerW::Delta { hist, state, .. } => {
                    parts.push((hist, 4 * hp.linear.window_len() as u64));
                    parts.push((state, 4 * hp.linear.state_len() as u64));
                }
                MixerW::Attn {
                    kc,
                    vc,
                    ks,
                    vs,
                    qsa,
                    ..
                } => {
                    parts.push((kc, kb as u64));
                    parts.push((vc, vb as u64));
                    if let (Some(ks), Some(vs)) = (ks, vs) {
                        let sn = 4 * (pos * hp.n_head_kv) as u64;
                        parts.push((ks, sn));
                        parts.push((vs, sn));
                    }
                    if let Some(q) = qsa {
                        let blocks = pos / q.ratio;
                        parts.push((&q.raw, 4 * (pos * q.dim) as u64));
                        parts.push((&q.pooled, 4 * (blocks * q.dim) as u64));
                    }
                }
            }
        }
        let ple = self.w.layers.iter().find_map(|l| l.ple.as_ref()).map(|p| {
            (
                &p.hist,
                4 * hp
                    .ple
                    .as_ref()
                    .map_or(0, |ph| ph.history_len(hp.hc, hp.n_embd)) as u64,
            )
        });
        if hp.ple.is_some() && ple.is_none() {
            return Err(VkError::new(
                "the PLE block is configured but not loaded on any layer".into(),
            ));
        }
        if let Some((b, n)) = &ple {
            parts.push((b, *n));
        }
        let mut parts_out = self.vk.download_many(&parts)?.into_iter();
        let f32s = |b: Vec<u8>| -> Vec<f32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        let u16s = |b: Vec<u8>| -> Vec<u16> {
            b.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect()
        };
        let mut layers = Vec::with_capacity(self.w.layers.len());
        for l in &self.w.layers {
            layers.push(match &l.mixer {
                MixerW::Delta { .. } => {
                    let conv = f32s(parts_out.next().unwrap_or_default());
                    let s = f32s(parts_out.next().unwrap_or_default());
                    LayerState::Linear(LinearState { conv, s })
                }
                MixerW::Attn { qsa, .. } => {
                    let k_raw = parts_out.next().unwrap_or_default();
                    let v_raw = parts_out.next().unwrap_or_default();
                    let hd = hp.head_dim;
                    let (format, k_store, v_store) = match self.kv {
                        KvKind::F16 => (
                            KvFormat::F16,
                            KvStore::F16(u16s(k_raw)),
                            KvStore::F16(u16s(v_raw)),
                        ),
                        KvKind::Int8 => {
                            let ks_v = f32s(parts_out.next().unwrap_or_default());
                            let vs_v = f32s(parts_out.next().unwrap_or_default());
                            (
                                KvFormat::Int8,
                                KvStore::Int8 {
                                    q: k_raw.iter().map(|&b| b as i8).collect(),
                                    scales: ks_v,
                                },
                                KvStore::Int8 {
                                    q: v_raw.iter().map(|&b| b as i8).collect(),
                                    scales: vs_v,
                                },
                            )
                        }
                        KvKind::Q4 => {
                            let ks_v = f32s(parts_out.next().unwrap_or_default());
                            let vs_v = f32s(parts_out.next().unwrap_or_default());
                            (
                                KvFormat::Q4,
                                KvStore::Q4 {
                                    q: k_raw,
                                    scales: ks_v,
                                    row_len: hd,
                                },
                                KvStore::Q4 {
                                    q: v_raw,
                                    scales: vs_v,
                                    row_len: hd,
                                },
                            )
                        }
                        KvKind::K8V4 => {
                            let ks_v = f32s(parts_out.next().unwrap_or_default());
                            let vs_v = f32s(parts_out.next().unwrap_or_default());
                            (
                                KvFormat::K8V4,
                                KvStore::Int8 {
                                    q: k_raw.iter().map(|&b| b as i8).collect(),
                                    scales: ks_v,
                                },
                                KvStore::Q4 {
                                    q: v_raw,
                                    scales: vs_v,
                                    row_len: hd,
                                },
                            )
                        }
                        _ => {
                            let k = f32s(k_raw);
                            let v = f32s(v_raw);
                            (
                                KvFormat::F32,
                                KvStore::from_f32(KvFormat::F32, &k, width),
                                KvStore::values_from_f32(KvFormat::F32, &v, width),
                            )
                        }
                    };
                    let index = if let Some(q) = qsa {
                        let raw_k = f32s(parts_out.next().unwrap_or_default());
                        let pooled = f32s(parts_out.next().unwrap_or_default());
                        if pos == 0 {
                            IndexCache::default()
                        } else {
                            IndexCache {
                                dim: q.dim,
                                ratio: q.ratio,
                                raw: raw_k,
                                pooled,
                            }
                        }
                    } else {
                        IndexCache::default()
                    };
                    LayerState::Attn(KvCache {
                        format,
                        k: k_store,
                        v: v_store,
                        index,
                    })
                }
            });
        }
        let ple_hist = ple
            .map(|_| f32s(parts_out.next().unwrap_or_default()))
            .unwrap_or_default();
        Ok(SeqState4 {
            pos: self.pos,
            layers,
            ple_hist,
            prev: self.prev.clone(),
        })
    }

    /// The session as a `qwen4exp` slot file (the CPU engine's own kind, so any engine restores it): the token ids,
    /// the logits after the last one and the state at the current position.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        let id = self.set.model_id().to_string();
        Ok(Slot::encode_qwen4(&id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit
    /// the model's layer kinds and shapes.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let id = self.set.model_id().to_string();
        let slot = Slot::decode(bytes, &id).map_err(|e| VkError::new(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_qwen4(&self.cpu)
            .map_err(|e| VkError::new(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }

    /// Replaces the sequence with `st` (from [`Self::state`] or a slot of any engine): uploads the delta layers'
    /// histories and recurrent states, the first KV cells and indexer caches, the PLE history and sets the position
    /// and n-gram ring. Cells past the position stay dead.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model (layer kinds or sizes, a position past the cache) or an
    /// upload failure.
    pub fn install_state(&mut self, st: &SeqState4) -> Result<(), VkError> {
        let hp = &self.cpu.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let pos = st.pos as usize;
        if pos > self.max_ctx {
            return Err(VkError::new(format!(
                "the state holds {pos} positions, the cache {}",
                self.max_ctx
            )));
        }
        if st.layers.len() != self.w.layers.len() {
            return Err(VkError::new(format!(
                "the state has {} layers, the model {}",
                st.layers.len(),
                self.w.layers.len()
            )));
        }
        let expected_ple = hp
            .ple
            .as_ref()
            .map_or(0, |ph| ph.history_len(hp.hc, hp.n_embd));
        if st.ple_hist.len() != expected_ple {
            return Err(VkError::new(format!(
                "the PLE history holds {}, the model {expected_ple}",
                st.ple_hist.len()
            )));
        }
        let want_prev = hp.ple.as_ref().map_or(0, |ph| pos.min(ph.ngram - 1));
        if st.prev.len() != want_prev {
            return Err(VkError::new(format!(
                "expected {want_prev} n-gram history tokens, found {}",
                st.prev.len()
            )));
        }
        if hp.ple.is_some()
            && let Some(&t) = st.prev.iter().find(|&&t| t < 0 || t as usize >= hp.n_vocab)
        {
            return Err(VkError::new(format!(
                "n-gram history token {t} is outside the vocabulary"
            )));
        }
        // Validate every layer and collect its device bytes before writing anything, so a bad state leaves the
        // sequence as it was.
        let mut pending: Vec<(&Buffer, Vec<u8>)> = Vec::new();
        for (il, (l, ls)) in self.w.layers.iter().zip(&st.layers).enumerate() {
            match (&l.mixer, ls) {
                (MixerW::Delta { hist, state, .. }, LayerState::Linear(s)) => {
                    if s.conv.len() != hp.linear.window_len() || s.s.len() != hp.linear.state_len()
                    {
                        return Err(VkError::new(format!(
                            "the state of delta layer {il} has the wrong size"
                        )));
                    }
                    if !s.conv.is_empty() {
                        pending.push((hist, f32s(&s.conv)));
                    }
                    if !s.s.is_empty() {
                        pending.push((state, f32s(&s.s)));
                    }
                }
                (
                    MixerW::Attn {
                        kc,
                        vc,
                        ks,
                        vs,
                        qsa,
                        ..
                    },
                    LayerState::Attn(c),
                ) => {
                    if c.k.len() != c.v.len() || !c.k.len().is_multiple_of(width) {
                        return Err(VkError::new(format!(
                            "the KV of attention layer {il} is not whole cells of {width}"
                        )));
                    }
                    let cells = c.k.len() / width;
                    if cells != pos {
                        return Err(VkError::new(format!(
                            "the KV of attention layer {il} has {cells} cells, the state {pos}"
                        )));
                    }
                    if c.k.len() != cells * width || c.v.len() != cells * width {
                        return Err(VkError::new(format!(
                            "the KV of attention layer {il} does not decode to {cells} cells"
                        )));
                    }
                    if cells > 0 {
                        let pad4 = |mut b: Vec<u8>| -> Vec<u8> {
                            while !b.len().is_multiple_of(4) {
                                b.push(0);
                            }
                            b
                        };
                        match self.kv {
                            KvKind::F16 => {
                                let f16_bits = |x: &KvStore| -> Vec<u8> {
                                    match x {
                                        KvStore::F16(bits) => pad4(
                                            bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
                                        ),
                                        _ => {
                                            let f = x.as_f32();
                                            pad4(
                                                f.iter()
                                                    .flat_map(|&v| {
                                                        strata_gguf::f32_to_f16(v).to_le_bytes()
                                                    })
                                                    .collect(),
                                            )
                                        }
                                    }
                                };
                                pending.push((kc, f16_bits(&c.k)));
                                pending.push((vc, f16_bits(&c.v)));
                            }
                            KvKind::Int8 | KvKind::Q4 | KvKind::K8V4 => {
                                let hd = hp.head_dim;
                                let to_i8 = |x: &KvStore| -> Result<(Vec<u8>, Vec<f32>), VkError> {
                                    let owned;
                                    let store = match x {
                                        KvStore::Int8 { .. } => x,
                                        _ => {
                                            owned =
                                                KvStore::from_f32(KvFormat::Int8, &x.as_f32(), hd);
                                            &owned
                                        }
                                    };
                                    match store {
                                        KvStore::Int8 { q, scales } => Ok((
                                            pad4(q.iter().map(|&v| v as u8).collect()),
                                            scales.clone(),
                                        )),
                                        _ => Err(VkError::new(
                                            "KV store did not convert to int8".into(),
                                        )),
                                    }
                                };
                                let to_q4 = |x: &KvStore| -> Result<(Vec<u8>, Vec<f32>), VkError> {
                                    let owned;
                                    let store = match x {
                                        KvStore::Q4 { .. } => x,
                                        _ => {
                                            owned =
                                                KvStore::from_f32(KvFormat::Q4, &x.as_f32(), hd);
                                            &owned
                                        }
                                    };
                                    match store {
                                        KvStore::Q4 { q, scales, .. } => {
                                            Ok((pad4(q.clone()), scales.clone()))
                                        }
                                        _ => Err(VkError::new(
                                            "KV store did not convert to q4".into(),
                                        )),
                                    }
                                };
                                let (k_bytes, k_scales) = if self.kv == KvKind::Q4 {
                                    to_q4(&c.k)?
                                } else {
                                    to_i8(&c.k)?
                                };
                                let (v_bytes, v_scales) = if self.kv == KvKind::Int8 {
                                    to_i8(&c.v)?
                                } else {
                                    to_q4(&c.v)?
                                };
                                pending.push((kc, k_bytes));
                                pending.push((vc, v_bytes));
                                let ksb = ks
                                    .as_ref()
                                    .ok_or_else(|| VkError::new("missing KV key scales".into()))?;
                                let vsb = vs.as_ref().ok_or_else(|| {
                                    VkError::new("missing KV value scales".into())
                                })?;
                                pending.push((ksb, f32s(&k_scales)));
                                pending.push((vsb, f32s(&v_scales)));
                            }
                            _ => {
                                let k = c.k.as_f32();
                                let v = c.v.as_f32();
                                pending.push((kc, f32s(&k)));
                                pending.push((vc, f32s(&v)));
                            }
                        }
                    }
                    match qsa {
                        Some(q) => {
                            let ix = &c.index;
                            if ix.dim == 0 && ix.raw.is_empty() && ix.pooled.is_empty() {
                                if cells > 0 {
                                    return Err(VkError::new(format!(
                                        "attention layer {il} has no saved indexer keys for {cells} cells"
                                    )));
                                }
                            } else {
                                if ix.dim != q.dim || ix.ratio != q.ratio {
                                    return Err(VkError::new(format!(
                                        "the indexer of attention layer {il} has shape {}x{}, the layer {}x{}",
                                        ix.dim, ix.ratio, q.dim, q.ratio
                                    )));
                                }
                                if ix.cells() != cells || ix.pooled.len() != cells / q.ratio * q.dim
                                {
                                    return Err(VkError::new(format!(
                                        "the indexer of attention layer {il} does not hold {cells} cells"
                                    )));
                                }
                                if !ix.raw.is_empty() {
                                    pending.push((&q.raw, f32s(&ix.raw)));
                                }
                                if !ix.pooled.is_empty() {
                                    pending.push((&q.pooled, f32s(&ix.pooled)));
                                }
                            }
                        }
                        None => {
                            let ix = &c.index;
                            if ix.dim != 0 || !ix.raw.is_empty() || !ix.pooled.is_empty() {
                                return Err(VkError::new(format!(
                                    "attention layer {il} carries indexer keys but has no indexer"
                                )));
                            }
                        }
                    }
                }
                (_, _) => {
                    return Err(VkError::new(format!(
                        "layer {il} of the state is of another kind"
                    )));
                }
            }
        }
        if let Some(ph) = &hp.ple {
            let l = self
                .w
                .layers
                .get(ph.layer)
                .and_then(|l| l.ple.as_ref())
                .ok_or_else(|| VkError::new("the PLE layer is not loaded".into()))?;
            if !st.ple_hist.is_empty() {
                pending.push((&l.hist, f32s(&st.ple_hist)));
            }
        }
        let parts: Vec<(&Buffer, u64, &[u8])> = pending
            .iter()
            .map(|(b, d)| (*b, 0u64, d.as_slice()))
            .collect();
        if !parts.is_empty() {
            self.vk.upload_many(&parts)?;
        }
        self.pos = st.pos;
        self.prev.clone_from(&st.prev);
        self.mark_pos.set(None);
        self.mark_prev.borrow_mut().clear();
        Ok(())
    }

    /// Takes a device-side rollback point: the delta layers' conv histories and recurrent states and the PLE
    /// history are copied device to device, and the position and n-gram ring are remembered. Attention KV and QSA
    /// cells need nothing: after a rollback they are addressed only up to the restored position and overwritten there.
    ///
    /// # Errors
    /// [`VkError`] when the copy fails.
    pub fn mark(&self) -> Result<(), VkError> {
        let mut rec = self.vk.record()?;
        for l in &self.w.layers {
            if let MixerW::Delta {
                hist,
                state,
                hist_mark,
                state_mark,
                ..
            } = &l.mixer
            {
                self.vk
                    .copy_range(&mut rec, Bind::all(hist), Bind::all(hist_mark), hist.size());
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(state),
                    Bind::all(state_mark),
                    state.size(),
                );
            }
            if let Some(p) = &l.ple {
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(&p.hist),
                    Bind::all(&p.hist_mark),
                    p.hist.size(),
                );
            }
        }
        self.vk.barrier(&mut rec);
        let done = self.vk.finish(&rec).and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done?;
        self.mark_pos.set(Some(self.pos));
        *self.mark_prev.borrow_mut() = self.prev.clone();
        Ok(())
    }

    /// Returns to the last [`Self::mark`]; returns the position it restored.
    ///
    /// # Errors
    /// [`VkError`] when no point was taken or the copy fails.
    pub fn rollback(&mut self) -> Result<u32, VkError> {
        let Some(p) = self.mark_pos.get() else {
            return Err(VkError::new("no rollback point was taken".into()));
        };
        let mut rec = self.vk.record()?;
        for l in &self.w.layers {
            if let MixerW::Delta {
                hist,
                state,
                hist_mark,
                state_mark,
                ..
            } = &l.mixer
            {
                self.vk
                    .copy_range(&mut rec, Bind::all(hist_mark), Bind::all(hist), hist.size());
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(state_mark),
                    Bind::all(state),
                    state.size(),
                );
            }
            if let Some(p) = &l.ple {
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(&p.hist_mark),
                    Bind::all(&p.hist),
                    p.hist.size(),
                );
            }
        }
        self.vk.barrier(&mut rec);
        let done = self.vk.finish(&rec).and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done?;
        self.pos = p;
        self.prev.clone_from(&self.mark_prev.borrow());
        Ok(p)
    }

    /// Records where the head's row goes: to the host, or through the top-K kernel when [`Self::step_top`] runs.
    fn record_row_out(&self, rec: &mut Recorder, n_vocab: usize) -> Result<(), VkError> {
        let (src, dst, bytes) = if self.want_top == 0 {
            (
                &self.sc.logits,
                self.logits_host.buffer(),
                (n_vocab * 4) as u64,
            )
        } else {
            self.vk.barrier(rec);
            self.topk
                .record(&self.vk, rec, &self.sc.logits, n_vocab, self.want_top)?;
            self.vk.barrier(rec);
            (
                self.topk.output(),
                self.topk_host.buffer(),
                crate::topk::TopK::out_bytes(n_vocab, self.want_top),
            )
        };
        self.vk
            .copy_range(rec, Bind::all(src), Bind::all(dst), bytes);
        self.vk.barrier(rec);
        Ok(())
    }

    /// The row the last submission copied out, or `None` when it took the candidates instead.
    fn read_row(&self, n_vocab: usize) -> Result<Option<Vec<f32>>, VkError> {
        if self.want_top == 0 {
            Ok(Some(self.logits_host.read_f32(n_vocab)?))
        } else {
            Ok(None)
        }
    }

    /// Feeds one token and returns the first `k` candidates of its logits (S05-R014); the row stays on the device until
    /// [`Self::last_row`] reads it, and the next token overwrites it.
    ///
    /// # Errors
    /// As [`Self::step`], or `k` above [`crate::topk::TopK::MAX_K`].
    pub fn step_top(&mut self, token: u32, k: usize) -> Result<crate::topk::Top, VkError> {
        if k == 0 || k > crate::topk::TopK::MAX_K {
            return Err(VkError::new(format!("top-{k} is out of range")));
        }
        self.want_top = k;
        let done = self.run_token(token, true, false);
        self.want_top = 0;
        done?;
        let n = self.cpu.hp.n_vocab;
        let words = (crate::topk::TopK::out_bytes(n, k) / 4) as usize;
        let words: Vec<u32> = self
            .topk_host
            .read_f32(words)?
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let mut top = crate::topk::TopK::merge(&words, k);
        if let Some((i, v)) = &mut top.first_bad {
            *v = self.last_row()?[*i];
        }
        Ok(top)
    }

    /// The logits row of the last token, read from the device.
    ///
    /// # Errors
    /// The readback failed.
    pub fn last_row(&self) -> Result<Vec<f32>, VkError> {
        let n = self.cpu.hp.n_vocab;
        Ok(self
            .vk
            .download(&self.sc.logits, (n * 4) as u64)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.run_token(token, true, false)?
            .0
            .ok_or_else(|| VkError::new("a logits step produced no logits".into()))
    }

    /// Feeds one token and returns its logits and the main residual stream (`HC * E` values after the last layer,
    /// before the output head), for the MTP draft head.
    ///
    /// # Errors
    /// As [`Self::step`].
    pub fn step_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), VkError> {
        let (logits, residual) = self.run_token(token, true, true)?;
        Ok((
            logits.ok_or_else(|| VkError::new("a residual step produced no logits".into()))?,
            residual.ok_or_else(|| VkError::new("a residual step produced no residual".into()))?,
        ))
    }

    /// Feeds a prompt chunk without logits and returns the residual stream of every token, row after row.
    ///
    /// # Errors
    /// As [`Self::prefill`].
    pub fn prefill_residual(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        if tokens.is_empty() {
            return Err(VkError::new("no tokens".into()));
        }
        let hp = &self.cpu.hp;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
            return Err(VkError::new(format!("token {t} out of vocabulary")));
        }
        if self.pos as usize + tokens.len() > self.max_ctx {
            return Err(VkError::new(format!(
                "{} + {} tokens leave the cache of {} cells",
                self.pos,
                tokens.len(),
                self.max_ctx
            )));
        }
        let he = hp.n_embd * hp.hc;
        let mut out = Vec::with_capacity(tokens.len() * he);
        for part in tokens.chunks(self.chunk) {
            let (_, residual) = self.run_chunk(part, false, true)?;
            if let Some(r) = residual {
                out.extend_from_slice(&r);
            }
        }
        Ok(out)
    }

    /// The largest layer-major macro-chunk the current shape and memory budget allow ([`MACRO_CHUNKS`]; the
    /// temporary residual cap), or `None` when layer-major prefill is off (non-production width, longer contexts or too
    /// little free device memory for the prompt's temporary residual and expert staging buffers).
    fn layer_major_rows(&self) -> Option<usize> {
        let hp = &self.cpu.hp;
        if hp.n_embd < 1024 || self.chunk > 2048 || self.max_ctx > LAYER_MAJOR_MAX_CTX {
            return None;
        }
        let stage = (0..hp.n_layer)
            .map(|il| {
                self.expert_stage_layout(il)
                    .0
                    .saturating_mul(self.w.layers[il].moe.expert.nexp as u64)
            })
            .max()
            .unwrap_or(0);
        let stage_growth = stage.saturating_sub(self.vk.upload_staging_bytes());
        macro_rows_for(
            self.vk.free_bytes_now(),
            stage_growth,
            hp.n_embd * hp.hc * 4,
            self.chunk,
        )
    }

    /// The largest prompt piece one [`Self::prefill`] call should take so layer-major prefill and its next-layer
    /// expert prefetch stay active: the macro-chunk height when layer-major is on, else [`Self::chunk_rows`]. The
    /// server's chunked prefill uses this as its piece size (a cancellation is seen between pieces).
    #[must_use]
    pub fn prefill_piece(&self) -> usize {
        self.layer_major_rows().unwrap_or(self.chunk)
    }

    /// Feeds a prompt chunk and returns the logits after its last token. The output head runs only for that token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, a token outside the vocabulary, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        if tokens.is_empty() {
            return Err(VkError::new("no tokens".into()));
        }
        let hp = &self.cpu.hp;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
            return Err(VkError::new(format!("token {t} out of vocabulary")));
        }
        if self.pos as usize + tokens.len() > self.max_ctx {
            return Err(VkError::new(format!(
                "{} + {} tokens leave the cache of {} cells",
                self.pos,
                tokens.len(),
                self.max_ctx
            )));
        }
        if let Some(max_rows) = self.layer_major_rows()
            && tokens.len() > self.chunk
        {
            let mut last = Vec::new();
            let mut at = 0usize;
            while at < tokens.len() {
                let take = (tokens.len() - at).min(max_rows);
                let part = &tokens[at..at + take];
                let is_last = at + take == tokens.len();
                let l = if part.len() > self.chunk {
                    self.prefill_layer_major(part, is_last)?.0
                } else {
                    self.run_chunk(part, is_last, false)?.0
                };
                if let Some(x) = l {
                    last = x;
                }
                at += take;
            }
            return Ok(last);
        }
        let n_chunks = tokens.len().div_ceil(self.chunk);
        let mut last = Vec::new();
        for (ci, chunk) in tokens.chunks(self.chunk).enumerate() {
            if let Some(l) = self.run_chunk(chunk, ci + 1 == n_chunks, false)?.0 {
                last = l;
            }
        }
        Ok(last)
    }

    /// Whether the pipelined decode path can run this token: production shapes with device-id k-quant experts, a
    /// full (static) expert pool, fused HC reads and the fused route+Q8_K quantisation.
    fn can_pipeline_token(&self, hp: &Hp4) -> bool {
        if !self.vk.buffer_device_address()
            || self.pipes.kquant_ids.is_none()
            || self.cpu_experts != 0
            || hp.n_embd < 1024
            || hp.n_expert > 256
            || hp.n_expert_used > 8
            || !hp.n_embd.is_multiple_of(256)
            || hp.n_layer == 0
            || self.layer_events.len() != hp.n_layer
            || self.w.layers.len() != hp.n_layer
        {
            return false;
        }
        {
            let c = self.cache.borrow();
            if c.capacity == 0 || c.resident < c.capacity {
                return false;
            }
        }
        for l in &self.w.layers {
            if !self.hc_fused_ok(l, hp) {
                return false;
            }
            let Some((gk, _)) = self.indexed_expert_kinds(&l.moe, hp) else {
                return false;
            };
            if act_fmt(WKind::Quant(gk)) != Some(ActFmt::Q8K) {
                return false;
            }
            for m in [&l.moe.sh_gate, &l.moe.sh_up, &l.moe.sh_down] {
                if m.as_ref().kind != WKind::Q8_0 {
                    return false;
                }
            }
        }
        true
    }

    /// Records one layer of the pipelined decode path: optional event wait and CPU-miss copy into the previous
    /// layer's combine input, the barrier, the earlier layer's standalone combine when it is not fused, the layer
    /// prefix, a host-visible route flag, and the layer's experts (device-id routed + shared).
    #[allow(clippy::too_many_arguments)]
    fn record_pipeline_layer(
        &self,
        il: usize,
        hp: &Hp4,
        pos: u32,
        ple_emb: Option<&[f32]>,
        kinds: (u32, u32),
        seq: u32,
        join: Option<(&Signal, &[usize])>,
    ) -> Result<Recorder, VkError> {
        let (e, hc, he, eps) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.eps);
        let mut rec = self.vk.record()?;
        let built = (|| -> Result<(), VkError> {
            if let Some((ev, slots)) = join {
                self.vk.wait_host_event(&mut rec, ev);
                let len = (e * 4) as u64;
                let miss = self.miss_stage.borrow();
                for &slot in slots {
                    let off = (slot * e * 4) as u64;
                    self.vk.copy_range(
                        &mut rec,
                        Bind::range(miss.buffer(), off, len),
                        Bind::range(&self.sc.down_out, off, len),
                        len,
                    );
                }
            }
            self.vk.barrier(&mut rec);
            if il > 0 && !self.fuses_moe_combine(il - 1, hp) {
                self.moe_combine(&mut rec, il - 1, hp)?;
            }
            if il == 0
                && let (Some(ph), Some(l), Some(emb)) = (&hp.ple, self.w.layers.first(), ple_emb)
                && ph.layer == 0
                && let Some(p) = &l.ple
            {
                self.ple_apply(&mut rec, p, emb, e, hc, he, eps)?;
            }
            self.layer_prefix(&mut rec, il, hp, pos, ple_emb)?;
            self.vk.barrier(&mut rec);
            run_nb(
                &self.vk,
                &mut rec,
                &self.pipes.route_flag,
                &[Bind::all(self.sc.route_flag.buffer())],
                &seq.to_le_bytes(),
                [1, 1, 1],
            )?;
            self.record_pipeline_experts(&mut rec, il, hp, kinds)?;
            self.vk.finish(&rec)
        })();
        match built {
            Ok(()) => Ok(rec),
            Err(err) => {
                self.vk.free_recorder(rec);
                Err(err)
            }
        }
    }

    /// The layer's experts on the device-id path with the shared expert's independent work interleaved: routed gate/up
    /// and the shared gate/up pair, then the routed SwiGLU+Q8_K and shared silu+Q8_0, then the routed down (per-slot
    /// activations) and shared down. Same arithmetic as [`Self::moe_routed_indexed_device`] + [`Self::moe_shared`].
    fn record_pipeline_experts(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        (gk, dk): (u32, u32),
    ) -> Result<(), VkError> {
        let (e, ff, used) = (hp.n_embd, hp.n_ff_exp, hp.n_expert_used);
        let base = il * hp.n_expert;
        let pipe = self
            .pipes
            .kquant_ids
            .as_ref()
            .ok_or_else(|| VkError::new("device-id k-quant pipeline is not built".into()))?;
        let sm = &self.w.layers[il].moe;
        let push_mat = |rows: usize, cols: usize, kind: u32, extra: u32| -> Vec<u8> {
            let mut p = Vec::new();
            for v in [rows as u32, cols as u32, kind, extra] {
                p.extend_from_slice(&v.to_le_bytes());
            }
            p
        };
        let addrs = self.expert_addrs.borrow();
        let ids = self.sc.route_ids.buffer();
        run_nb(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(ids),
                Bind::all(addrs.buffer()),
                Bind::all(&self.sc.act_q2),
                Bind::all(&self.sc.act_d2),
                Bind::all(&self.sc.ff_gate),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(ff, e, gk, (base * 3) as u32),
            [(ff as u32).div_ceil(32).max(1), used as u32, 1],
        )?;
        run_nb(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(ids),
                Bind::all(addrs.buffer()),
                Bind::all(&self.sc.act_q2),
                Bind::all(&self.sc.act_d2),
                Bind::all(&self.sc.ff_up),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(ff, e, gk, (base * 3 + 1) as u32),
            [(ff as u32).div_ceil(32).max(1), used as u32, 1],
        )?;
        let sh_gate_r = sm.sh_gate.as_ref();
        let sh_up_r = sm.sh_up.as_ref();
        let sh_down_r = sm.sh_down.as_ref();
        self.mv_ref_preq_pair(
            rec,
            &sh_gate_r,
            Bind::all(&self.sc.sh_ff_gate),
            &sh_up_r,
            Bind::all(&self.sc.sh_ff_up),
            &self.sc.cur_sh_q,
            &self.sc.cur_sh_d,
            ActFmt::Q8_0,
            false,
        )?;
        self.vk.barrier(rec);
        let nblocks = (used * (ff / 256)) as u32;
        let push = nblocks.to_le_bytes().to_vec();
        run_nb(
            &self.vk,
            rec,
            &self.pipes.swiglu_quant_k,
            &[
                Bind::all(&self.sc.ff_gate),
                Bind::all(&self.sc.ff_up),
                Bind::all(&self.sc.ff_act),
                Bind::all(&self.sc.act_q),
                Bind::all(&self.sc.act_d),
            ],
            &push,
            [nblocks.max(1), 1, 1],
        )?;
        let snblocks = (hp.n_ff_shexp / 32) as u32;
        let spush = (hp.n_ff_shexp as u32).to_le_bytes().to_vec();
        run(
            &self.vk,
            rec,
            &self.pipes.silu_mul_q8,
            &[
                Bind::all(&self.sc.sh_ff_gate),
                Bind::all(&self.sc.sh_ff_up),
                Bind::all(&self.sc.sh_ff_act),
                Bind::all(&self.sc.sh_act_q),
                Bind::all(&self.sc.sh_act_d),
            ],
            &spush,
            [snblocks.div_ceil(8), 1, 1],
        )?;
        run_nb(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(ids),
                Bind::all(addrs.buffer()),
                Bind::all(&self.sc.act_q),
                Bind::all(&self.sc.act_d),
                Bind::all(&self.sc.down_out),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(e, ff, dk | 0x100, (base * 3 + 2) as u32),
            [(e as u32).div_ceil(32).max(1), used as u32, 1],
        )?;
        self.mv_ref_preq(
            rec,
            &sh_down_r,
            Bind::all(&self.sc.shared_out),
            &self.sc.sh_act_q,
            &self.sc.sh_act_d,
            ActFmt::Q8_0,
            false,
        )
    }

    /// Records the output head of the pipelined decode path, with the same optional event wait / CPU-miss copy and
    /// standalone combine of the last layer as [`Self::record_pipeline_layer`].
    fn record_pipeline_head(
        &self,
        hp: &Hp4,
        want_residual: bool,
        join: Option<(&Signal, &[usize])>,
    ) -> Result<Recorder, VkError> {
        let (e, hc, he, rank, eps) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank, hp.eps);
        let mut rec = self.vk.record()?;
        let built = (|| -> Result<(), VkError> {
            if let Some((ev, slots)) = join {
                self.vk.wait_host_event(&mut rec, ev);
                let len = (e * 4) as u64;
                let miss = self.miss_stage.borrow();
                for &slot in slots {
                    let off = (slot * e * 4) as u64;
                    self.vk.copy_range(
                        &mut rec,
                        Bind::range(miss.buffer(), off, len),
                        Bind::range(&self.sc.down_out, off, len),
                        len,
                    );
                }
            }
            self.vk.barrier(&mut rec);
            let last = hp.n_layer - 1;
            if !self.fuses_moe_combine(last, hp) {
                self.moe_combine(&mut rec, last, hp)?;
            }
            let inv = 1.0f32 / hc as f32;
            let out_ref = self.w.output.as_ref();
            let head_q8 = self.cpu.hp.n_embd >= 1024
                && e.is_multiple_of(64)
                && out_ref.kind == WKind::Q8_0
                && out_ref.cols == e;
            let head_fused = self
                .w
                .layers
                .last()
                .is_some_and(|l| self.hc_fused_ok(l, hp));
            self.hc_norm_read(
                &mut rec,
                &self.w.head.norm,
                &self.w.head.down,
                &self.w.head.up,
                None,
                e,
                hc,
                he,
                rank,
                eps,
                inv,
                if head_q8 {
                    Some((&self.sc.act_q2, &self.sc.act_d2))
                } else {
                    None
                },
                false,
                Some((&self.sc.ffn, &self.sc.inject_f, head_fused)),
                if head_fused && self.fuses_moe_combine(last, hp) {
                    Some(self.moe_combine_view(last, hp))
                } else {
                    None
                },
            )?;
            if head_q8 {
                self.mv_ref_preq(
                    &mut rec,
                    &out_ref,
                    Bind::all(&self.sc.logits),
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                    ActFmt::Q8_0,
                    true,
                )?;
            } else {
                self.mv(
                    &mut rec,
                    &self.w.output,
                    &self.sc.cur,
                    Bind::all(&self.sc.logits),
                )?;
            }
            self.record_row_out(&mut rec, hp.n_vocab)?;
            if want_residual {
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(&self.sc.res),
                    Bind::all(self.residual_host.buffer()),
                    (he * 4) as u64,
                );
                self.vk.barrier(&mut rec);
            }
            self.vk.finish(&rec)
        })();
        match built {
            Ok(()) => Ok(rec),
            Err(err) => {
                self.vk.free_recorder(rec);
                Err(err)
            }
        }
    }

    /// Pipelined decode token: each layer's prefix, host-visible route flag and experts are one submission; the host
    /// polls the flag while the GPU continues with the layer's experts, records and submits the next layer before the
    /// GPU drains (so submissions queue back to back and avoid the per-submission wake-up), and handles a CPU miss
    /// through the layer's event (the next layer waits on it before combining).
    fn run_token_pipelined(
        &mut self,
        token: u32,
        want_residual: bool,
        hp: &Hp4,
        pos: u32,
    ) -> Result<LogitsAndResidual, VkError> {
        let (e, hc, he) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc);
        let row = embedding_row(self.set, "token_embd.weight", token as usize, e)?;
        let mut res = Vec::with_capacity(he);
        for _ in 0..hc {
            res.extend_from_slice(&row);
        }
        let ple_emb = if hp.ple.is_some() {
            let dummy = SeqState4 {
                pos,
                layers: Vec::new(),
                ple_hist: Vec::new(),
                prev: self.prev.clone(),
            };
            self.cpu.ple_embedding_for(&dummy, token)
        } else {
            None
        };
        let res_bytes = f32s(&res);
        let secs = self.cpu.rope_sections();
        let cs_len = hp.n_rot.max(1);
        let cs = rope_pairs(hp.n_rot, pos, hp.rope_base, secs.as_ref());
        let mut cs_data = vec![0f32; cs_len];
        let n = cs.len().min(cs_len);
        cs_data[..n].copy_from_slice(&cs[..n]);
        let cs_bytes = f32s(&cs_data);
        let ple_bytes = ple_emb.as_ref().map(|emb| f32s(emb));
        let sparse_any = self.w.layers.iter().any(|l| match &l.mixer {
            MixerW::Attn { qsa: Some(q), .. } => (pos as usize + 1) > q.top_k + q.ratio - 1,
            _ => false,
        });
        let qsa_query_bytes = if sparse_any && hp.index.is_some() {
            let mut data = vec![0f32; cs_len];
            data[..n].copy_from_slice(&cs[..n]);
            Some(f32s(&data))
        } else {
            None
        };
        let mut ups: Vec<(&Buffer, u64, &[u8])> = vec![
            (&self.sc.res, 0, res_bytes.as_slice()),
            (&self.sc.cs, 0, cs_bytes.as_slice()),
        ];
        if let Some(b) = &ple_bytes {
            ups.push((&self.sc.ple_emb, 0, b.as_slice()));
        }
        if let Some(b) = &qsa_query_bytes {
            ups.push((&self.sc.qsa_cs_query, 0, b.as_slice()));
        }
        self.vk.upload_many(&ups)?;
        let kinds: Vec<(u32, u32)> = self
            .w
            .layers
            .iter()
            .map(|l| {
                self.indexed_expert_kinds(&l.moe, hp).ok_or_else(|| {
                    VkError::new("pipelined decode layer has no indexed local expert kinds".into())
                })
            })
            .collect::<Result<_, _>>()?;
        let base_seq = self.flag_seq.get();
        self.flag_seq
            .set(base_seq.wrapping_add(hp.n_layer as u32 + 1));
        let mut recorders: Vec<Recorder> = Vec::with_capacity(hp.n_layer + 1);
        let mut pendings: Vec<Pending> = Vec::with_capacity(hp.n_layer + 1);
        let mut used_events: Vec<usize> = Vec::new();
        let result = (|| -> Result<LogitsAndResidual, VkError> {
            let rec = self.record_pipeline_layer(
                0,
                hp,
                pos,
                ple_emb.as_deref(),
                kinds[0],
                base_seq.wrapping_add(1),
                None,
            )?;
            let p = match self.vk.start(&rec) {
                Ok(p) => p,
                Err(err) => {
                    self.vk.free_recorder(rec);
                    return Err(err);
                }
            };
            recorders.push(rec);
            pendings.push(p);
            for il in 0..hp.n_layer {
                let seq = base_seq.wrapping_add(il as u32 + 1);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                loop {
                    if self.sc.route_flag.read_u32(0)? == seq {
                        break;
                    }
                    if std::time::Instant::now() > deadline {
                        return Err(VkError::new(format!(
                            "decode route flag timeout at layer {il}"
                        )));
                    }
                    std::hint::spin_loop();
                }
                let route_raw = self.sc.route_ids.read(0, hp.n_expert_used * 4)?;
                let ids: Vec<usize> = route_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c) as usize)
                    .collect();
                self.count_routes(il, &ids);
                let base = il * hp.n_expert;
                let mut miss_mask = vec![false; hp.n_expert_used];
                let first_miss = {
                    let mut c = self.cache.borrow_mut();
                    let mut tick = c.tick;
                    let mut first = None;
                    for (slot, &id) in ids.iter().enumerate() {
                        if id >= hp.n_expert {
                            return Err(VkError::new(format!(
                                "router selected expert {id} outside layer {il}'s {}",
                                hp.n_expert
                            )));
                        }
                        if let Some(gslot) = c.slot_of[base + id] {
                            c.hits += 1;
                            tick += 1;
                            c.used[gslot] = tick;
                        } else {
                            c.misses += 1;
                            c.read_bytes += self.w.layers[il].moe.geom.stored_total;
                            miss_mask[slot] = true;
                            if first.is_none() {
                                first = Some(slot);
                            }
                        }
                    }
                    c.tick = tick;
                    first
                };
                let next_join = if first_miss.is_some() {
                    let x = self.sc.cur_host.read_f32(e)?;
                    let ff = hp.n_ff_exp;
                    let mut miss_ids = Vec::with_capacity(hp.n_expert_used);
                    let mut miss_slots = Vec::with_capacity(hp.n_expert_used);
                    for (slot, &id) in ids.iter().enumerate() {
                        if miss_mask[slot] {
                            miss_ids.push(id);
                            miss_slots.push(slot);
                        }
                    }
                    let mut host_hosts: Vec<(usize, Arc<HostExpert>)> = Vec::new();
                    if self.host_cache.borrow().enabled() {
                        let keep_flats: Vec<u32> =
                            ids.iter().map(|&id| (base + id) as u32).collect();
                        self.host_cache.borrow_mut().relieve(&keep_flats);
                        let mut hosts = Vec::with_capacity(miss_ids.len());
                        let mut usable = true;
                        for &id in &miss_ids {
                            let flat = (base + id) as u32;
                            let Some(host) = self.host_cache.borrow_mut().lookup(flat) else {
                                usable = false;
                                break;
                            };
                            if !host.raw {
                                usable = false;
                                break;
                            }
                            hosts.push((id, host));
                        }
                        if usable {
                            host_hosts = hosts;
                        }
                    }
                    let host_job = if host_hosts.len() == miss_ids.len() {
                        Some(HostCpuJob {
                            mats: self.host_specs[il].view(),
                            hosts: host_hosts,
                            x: x.clone(),
                            e,
                            ff,
                        })
                    } else {
                        None
                    };
                    let host_handle = host_job.as_ref().map(|job| {
                        strata_engine::spin_pool::spawn_scoped(cpu_job_coordinator(), job, |job| {
                            job.run()
                        })
                    });
                    let gguf_layer = if host_handle.is_some() {
                        None
                    } else {
                        Some(
                            self.cpu_layers[il]
                                .ok_or_else(|| VkError::new("CPU expert layer missing".into()))?,
                        )
                    };
                    let gguf_handle = gguf_layer.as_ref().map(|cpu_layer| {
                        strata_engine::spin_pool::spawn_scoped(
                            cpu_job_coordinator(),
                            cpu_layer,
                            move |layer| layer.run_many_unweighted(&miss_ids, &x, e, ff),
                        )
                    });
                    let join = Some((&self.layer_events[il], miss_slots.as_slice()));
                    let rec = if il + 1 < hp.n_layer {
                        self.record_pipeline_layer(
                            il + 1,
                            hp,
                            pos,
                            ple_emb.as_deref(),
                            kinds[il + 1],
                            base_seq.wrapping_add(il as u32 + 2),
                            join,
                        )?
                    } else {
                        self.record_pipeline_head(hp, want_residual, join)?
                    };
                    let p = match self.vk.start(&rec) {
                        Ok(p) => p,
                        Err(err) => {
                            self.vk.free_recorder(rec);
                            return Err(err);
                        }
                    };
                    recorders.push(rec);
                    pendings.push(p);
                    let y = if let Some(job) = host_handle {
                        match job.wait() {
                            Some(Ok(y)) => y,
                            Some(Err(e)) => return Err(VkError::new(e)),
                            None => return Err(VkError::new("CPU expert job panicked".into())),
                        }
                    } else {
                        let Some(job) = gguf_handle else {
                            return Err(VkError::new("CPU expert job missing".into()));
                        };
                        job.wait()
                            .ok_or_else(|| VkError::new("CPU expert job panicked".into()))?
                    };
                    if y.len() != miss_slots.len() * e {
                        return Err(VkError::new(format!(
                            "CPU expert job returned {} values for {} missing slots of {e}",
                            y.len(),
                            miss_slots.len()
                        )));
                    }
                    let y_bytes = f32s(&y);
                    {
                        let mut stage = self.miss_stage.borrow_mut();
                        for (k, &slot) in miss_slots.iter().enumerate() {
                            let src = &y_bytes[k * e * 4..(k + 1) * e * 4];
                            stage.write(slot * e * 4, src)?;
                        }
                    }
                    std::sync::atomic::fence(Ordering::Release);
                    self.vk.set_event(&self.layer_events[il])?;
                    used_events.push(il);
                    Some(())
                } else {
                    let rec = if il + 1 < hp.n_layer {
                        self.record_pipeline_layer(
                            il + 1,
                            hp,
                            pos,
                            ple_emb.as_deref(),
                            kinds[il + 1],
                            base_seq.wrapping_add(il as u32 + 2),
                            None,
                        )?
                    } else {
                        self.record_pipeline_head(hp, want_residual, None)?
                    };
                    let p = match self.vk.start(&rec) {
                        Ok(p) => p,
                        Err(err) => {
                            self.vk.free_recorder(rec);
                            return Err(err);
                        }
                    };
                    recorders.push(rec);
                    pendings.push(p);
                    None
                };
                let _ = next_join;
            }
            self.vk.wait_ordered(std::mem::take(&mut pendings))?;
            let logits = self.read_row(hp.n_vocab)?;
            let residual = if want_residual {
                Some(self.residual_host.read_f32(he)?)
            } else {
                None
            };
            Ok((logits, residual))
        })();
        match result {
            Ok(v) => {
                for r in recorders {
                    self.vk.free_recorder(r);
                }
                for il in used_events {
                    self.vk.reset_event(&self.layer_events[il])?;
                }
                self.pos += 1;
                if let Some(ph) = &hp.ple {
                    self.prev.push(i64::from(token));
                    let keep = ph.ngram.saturating_sub(1);
                    if self.prev.len() > keep {
                        let drop = self.prev.len() - keep;
                        self.prev.drain(..drop);
                    }
                }
                Ok(v)
            }
            Err(err) => {
                let _ = self.vk.settle();
                for p in pendings.drain(..) {
                    let _ = self.vk.wait(p);
                }
                for r in recorders {
                    self.vk.free_recorder(r);
                }
                for il in used_events {
                    let _ = self.vk.reset_event(&self.layer_events[il]);
                }
                Err(err)
            }
        }
    }

    fn run_token(
        &mut self,
        token: u32,
        want_logits: bool,
        want_residual: bool,
    ) -> Result<LogitsAndResidual, VkError> {
        let hp = self.cpu.hp.clone();
        let (e, hc, he, rank, eps) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank, hp.eps);
        if token as usize >= hp.n_vocab {
            return Err(VkError::new(format!("token {token} out of vocabulary")));
        }
        if self.pos as usize >= self.max_ctx {
            return Err(VkError::new(format!("context {} exceeded", self.max_ctx)));
        }
        let pos = self.pos;
        // Decode pinning: no static profile slots stay protected, so the LRU serves the sequence's actual hot experts
        // (measured 44.9 -> 35.0 misses/token on the real 8k prompt at 6 GiB and 11.4 -> 10.4 on the synthetic run).
        self.set_pin_high(false, true);
        if self.cpu_experts == 0
            && self.cpu.hp.n_embd >= 1024
            && self.cpu_layers.iter().any(Option::is_none)
        {
            self.load_cpu_layers()?;
        }
        if want_logits && self.can_pipeline_token(&hp) {
            return self.run_token_pipelined(token, want_residual, &hp, pos);
        }
        let row = embedding_row(self.set, "token_embd.weight", token as usize, e)?;
        let mut res = Vec::with_capacity(he);
        for _ in 0..hc {
            res.extend_from_slice(&row);
        }
        let ple_emb = if hp.ple.is_some() {
            let dummy = SeqState4 {
                pos,
                layers: Vec::new(),
                ple_hist: Vec::new(),
                prev: self.prev.clone(),
            };
            self.cpu.ple_embedding_for(&dummy, token)
        } else {
            None
        };
        // One upload for the token's inputs: residual streams, rope table, PLE embedding, QSA query rope table.
        let res_bytes = f32s(&res);
        let secs = self.cpu.rope_sections();
        let cs_len = hp.n_rot.max(1);
        let cs = rope_pairs(hp.n_rot, pos, hp.rope_base, secs.as_ref());
        let mut cs_data = vec![0f32; cs_len];
        let n = cs.len().min(cs_len);
        cs_data[..n].copy_from_slice(&cs[..n]);
        let cs_bytes = f32s(&cs_data);
        let ple_bytes = ple_emb.as_ref().map(|emb| f32s(emb));
        let sparse_any = self.w.layers.iter().any(|l| match &l.mixer {
            MixerW::Attn { qsa: Some(q), .. } => (pos as usize + 1) > q.top_k + q.ratio - 1,
            _ => false,
        });
        let qsa_query_bytes = if sparse_any && hp.index.is_some() {
            let mut data = vec![0f32; cs_len];
            data[..n].copy_from_slice(&cs[..n]);
            Some(f32s(&data))
        } else {
            None
        };
        let mut ups: Vec<(&Buffer, u64, &[u8])> = vec![
            (&self.sc.res, 0, res_bytes.as_slice()),
            (&self.sc.cs, 0, cs_bytes.as_slice()),
        ];
        if let Some(b) = &ple_bytes {
            ups.push((&self.sc.ple_emb, 0, b.as_slice()));
        }
        if let Some(b) = &qsa_query_bytes {
            ups.push((&self.sc.qsa_cs_query, 0, b.as_slice()));
        }
        self.vk.upload_many(&ups)?;
        let mut rec = self.vk.record()?;
        if let (Some(ph), Some(l), Some(emb)) = (&hp.ple, self.w.layers.first(), &ple_emb)
            && ph.layer == 0
            && let Some(p) = &l.ple
        {
            self.ple_apply(&mut rec, p, emb, e, hc, he, eps)?;
        }
        let full_kinds: Vec<(u32, u32)> =
            if self.vk.buffer_device_address() && self.cpu_experts == 0 && {
                let c = self.cache.borrow();
                c.capacity >= c.total_experts && c.resident >= c.total_experts
            } {
                (0..hp.n_layer)
                    .map(|il| self.indexed_expert_kinds(&self.w.layers[il].moe, &hp))
                    .collect::<Option<Vec<_>>>()
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
        if !full_kinds.is_empty() {
            for (il, &kinds) in full_kinds.iter().enumerate() {
                self.layer_prefix(&mut rec, il, &hp, pos, ple_emb.as_deref())?;
                self.moe_routed_indexed_device(&mut rec, il, &hp, kinds)?;
                self.moe_shared(&mut rec, il, &hp)?;
                if self.fuses_moe_combine(il, &hp) {
                    self.vk.barrier(&mut rec);
                } else {
                    self.moe_combine(&mut rec, il, &hp)?;
                }
            }
        } else {
            self.layer_prefix(&mut rec, 0, &hp, pos, ple_emb.as_deref())?;
            self.vk.finish(&rec)?;
            let pending0 = match self.vk.start(&rec) {
                Ok(p) => p,
                Err(e) => {
                    self.vk.free_recorder(rec);
                    return Err(e);
                }
            };
            // Record layer 1's prefix while layer 0's prefix runs; each later prefix is recorded while the previous
            // layer's prefix runs, hiding the ~32 us per layer of host recording in the GPU wait.
            let mut pre_prefix: Option<HeldRecorder<'_>> = None;
            if hp.n_layer > 1 && self.prefix_recording_can_overlap(0, 1) {
                match self.record_prefix(1, &hp, pos, ple_emb.as_deref()) {
                    Ok(r) => pre_prefix = Some(HeldRecorder::new(&self.vk, r)),
                    Err(e) => {
                        let _ = self.vk.wait(pending0);
                        self.vk.free_recorder(rec);
                        return Err(e);
                    }
                }
            }
            let w0 = self.vk.wait(pending0);
            self.vk.free_recorder(rec);
            w0?;
            let mut route_raw = self.sc.route_ids.read(0, hp.n_expert_used * 4)?;
            let mut last: Option<Recorder> = None;
            for il in 0..hp.n_layer {
                // The router decision ran on the device (`route`) in the layer prefix; read the selected expert ids
                // instead of the logit row.
                let cpu_k = self.cpu_experts.min(hp.n_expert_used);
                let pool_here = cpu_k > 0 && self.cpu_layers[il].is_some();
                let route_ids_raw = std::mem::take(&mut route_raw);
                let ids: Vec<usize> = route_ids_raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c) as usize)
                    .collect();
                let mut cur_raw = Vec::new();
                if pool_here {
                    let parts = [(&self.sc.cur, (e * 4) as u64)];
                    cur_raw = self
                        .vk
                        .download_many(&parts)?
                        .into_iter()
                        .next()
                        .unwrap_or_default();
                }
                self.count_routes(il, &ids);
                let mut cpu_slots: Vec<usize> = Vec::new();
                if pool_here {
                    let x: Vec<f32> = cur_raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();
                    if x.len() != e {
                        return Err(VkError::new(format!(
                            "router readback gave {} activations, expected {e}",
                            x.len()
                        )));
                    }
                    let slot0 = hp.n_expert_used - cpu_k;
                    let layer = self.cpu_layers[il]
                        .ok_or_else(|| VkError::new("CPU expert layer missing".into()))?;
                    let t0 = std::time::Instant::now();
                    let mut outs: Vec<(u64, Vec<u8>)> = Vec::with_capacity(cpu_k);
                    for (slot, &id) in ids.iter().enumerate().take(hp.n_expert_used).skip(slot0) {
                        let out = layer.run(id, &x, e, hp.n_ff_exp);
                        outs.push(((slot * e * 4) as u64, f32s(&out)));
                    }
                    let elapsed = u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
                    self.cpu_stats.layers.fetch_add(1, Ordering::Relaxed);
                    self.cpu_stats
                        .routed
                        .fetch_add(hp.n_expert_used as u64, Ordering::Relaxed);
                    self.cpu_stats
                        .taken
                        .fetch_add(cpu_k as u64, Ordering::Relaxed);
                    self.cpu_stats.job_ns.fetch_add(elapsed, Ordering::Relaxed);
                    // Each CPU slot gets its own unweighted down output; the device combine applies the router weights.
                    // (The same rule holds for the cache-miss paths below.)
                    let parts: Vec<(&Buffer, u64, &[u8])> = outs
                        .iter()
                        .map(|(off, b)| (&self.sc.down_out, *off, b.as_slice()))
                        .collect();
                    self.vk.upload_many(&parts)?;
                    cpu_slots = (slot0..hp.n_expert_used).collect();
                }
                let indexed_kinds = if pool_here {
                    None
                } else {
                    self.indexed_expert_kinds(&self.w.layers[il].moe, &hp)
                };
                let device_ids: Vec<usize> = ids
                    .iter()
                    .enumerate()
                    .filter(|(slot, _)| !cpu_slots.contains(slot))
                    .map(|(_, &id)| id)
                    .collect();
                let mut resident_count = 0usize;
                let mut miss_count = 0usize;
                {
                    let c = self.cache.borrow();
                    let base = il * hp.n_expert;
                    for (slot, &id) in ids.iter().enumerate() {
                        if !cpu_slots.is_empty() && cpu_slots.contains(&slot) {
                            continue;
                        }
                        if c.slot_of[base + id].is_some() {
                            resident_count += 1;
                        } else {
                            miss_count += 1;
                        }
                    }
                }
                let mut resident_mask = Vec::new();
                let mut miss_mask = Vec::new();
                if miss_count > 0 {
                    resident_mask.resize(hp.n_expert_used, false);
                    miss_mask.resize(hp.n_expert_used, false);
                    let c = self.cache.borrow();
                    let base = il * hp.n_expert;
                    for (slot, &id) in ids.iter().enumerate() {
                        if !cpu_slots.is_empty() && cpu_slots.contains(&slot) {
                            continue;
                        }
                        if c.slot_of[base + id].is_some() {
                            resident_mask[slot] = true;
                        } else {
                            miss_mask[slot] = true;
                        }
                    }
                }
                let mut rec_e: Option<Recorder> = None;
                let mut cached_rec_e = false;
                let cache_full = {
                    let c = self.cache.borrow();
                    c.resident >= c.capacity
                };
                let cpu_miss = self.cpu_experts == 0
                    && self.cpu.hp.n_embd >= 1024
                    && indexed_kinds.is_some()
                    && miss_count > 0
                    && cache_full;
                if cpu_miss && il + 1 < hp.n_layer {
                    let Some(kinds) = indexed_kinds else {
                        return Err(VkError::new(
                            "CPU miss path without indexed expert kinds".into(),
                        ));
                    };
                    let base = il * hp.n_expert;
                    let resident_ids: Vec<usize> = ids
                        .iter()
                        .enumerate()
                        .filter(|&(slot, _)| resident_mask[slot])
                        .map(|(_, &id)| id)
                        .collect();
                    let mut miss_ids = Vec::with_capacity(miss_count);
                    let mut miss_slots = Vec::with_capacity(miss_count);
                    for (slot, &id) in ids.iter().enumerate() {
                        if miss_mask[slot] {
                            miss_ids.push(id);
                            miss_slots.push(slot);
                        }
                    }
                    if miss_ids.is_empty() {
                        return Err(VkError::new("CPU miss path without missing experts".into()));
                    }
                    // Start the missing experts on the coordinator thread before recording/starting the GPU chain,
                    // so the recording time hides under the CPU work.
                    let Some(cpu_layer) = self.cpu_layers[il] else {
                        return Err(VkError::new("CPU expert layer missing".into()));
                    };
                    let x = self.sc.cur_host.read_f32(e)?;
                    let ff = hp.n_ff_exp;
                    let job = strata_engine::spin_pool::spawn_scoped(
                        cpu_job_coordinator(),
                        &cpu_layer,
                        move |layer| layer.run_many_unweighted(&miss_ids, &x, e, ff),
                    );
                    let rec_p = match pre_prefix.take().and_then(|mut h| h.take()) {
                        Some(r) => r,
                        None => self.record_prefix(il + 1, &hp, pos, ple_emb.as_deref())?,
                    };
                    let mut re = match self.vk.record() {
                        Ok(r) => r,
                        Err(e) => {
                            self.vk.free_recorder(rec_p);
                            return Err(e);
                        }
                    };
                    let built = if resident_count > 0 {
                        self.moe_routed_indexed(
                            &mut re,
                            il,
                            &hp,
                            &ids,
                            &cpu_slots,
                            Some(&resident_mask),
                            0,
                            kinds,
                            true,
                        )
                    } else {
                        self.moe_shared(&mut re, il, &hp)
                    };
                    let copier = (|| -> Result<(), VkError> {
                        built?;
                        self.vk.barrier(&mut re);
                        self.vk.wait_host_event(&mut re, &self.join_event);
                        let len = (e * 4) as u64;
                        let stage = self.miss_stage.borrow();
                        for &slot in &miss_slots {
                            let off = (slot * e * 4) as u64;
                            self.vk.copy_range(
                                &mut re,
                                Bind::range(stage.buffer(), off, len),
                                Bind::range(&self.sc.down_out, off, len),
                                len,
                            );
                        }
                        drop(stage);
                        self.vk.barrier(&mut re);
                        if !self.fuses_moe_combine(il, &hp) {
                            self.moe_combine(&mut re, il, &hp)?;
                        }
                        self.vk.finish(&re)
                    })();
                    if let Err(e) = copier.map(|()| {
                        self.touch_resident(il, &resident_ids, false);
                    }) {
                        self.vk.free_recorder(re);
                        self.vk.free_recorder(rec_p);
                        return Err(e);
                    }
                    let pending = match self.vk.start_pair(&re, &rec_p) {
                        Ok(p) => p,
                        Err(e) => {
                            self.vk.free_recorder(re);
                            self.vk.free_recorder(rec_p);
                            return Err(e);
                        }
                    };
                    // Record the next layer's prefix while the CPU job and the GPU chain run.
                    let next_pre = if il + 2 < hp.n_layer
                        && self.prefix_recording_can_overlap(il + 1, il + 2)
                    {
                        match self.record_prefix(il + 2, &hp, pos, ple_emb.as_deref()) {
                            Ok(r) => Some(HeldRecorder::new(&self.vk, r)),
                            Err(e) => {
                                let _ = self.vk.set_event(&self.join_event);
                                let _ = self.vk.wait(pending);
                                self.vk.free_recorder(re);
                                self.vk.free_recorder(rec_p);
                                let _ = self.vk.reset_event(&self.join_event);
                                return Err(e);
                            }
                        }
                    } else {
                        None
                    };
                    let y = match job.wait() {
                        Some(y) => y,
                        None => {
                            let _ = self.vk.set_event(&self.join_event);
                            let _ = self.vk.wait(pending);
                            self.vk.free_recorder(re);
                            self.vk.free_recorder(rec_p);
                            let _ = self.vk.reset_event(&self.join_event);
                            return Err(VkError::new("CPU expert job panicked".into()));
                        }
                    };
                    if y.len() != miss_slots.len() * e {
                        return Err(VkError::new(format!(
                            "CPU expert job returned {} values for {} missing slots of {e}",
                            y.len(),
                            miss_slots.len()
                        )));
                    }
                    let y_bytes = f32s(&y);
                    let published = (|| -> Result<(), VkError> {
                        // The mapped host buffer is HOST_COHERENT (no flush needed); the event wait carries the
                        // HOST_WRITE -> SHADER_READ/TRANSFER_READ dependency.
                        let mut stage = self.miss_stage.borrow_mut();
                        for (k, &slot) in miss_slots.iter().enumerate() {
                            let src = &y_bytes[k * e * 4..(k + 1) * e * 4];
                            stage.write(slot * e * 4, src)?;
                        }
                        drop(stage);
                        std::sync::atomic::fence(Ordering::Release);
                        self.vk.set_event(&self.join_event)
                    })();
                    if let Err(e) = published {
                        let _ = self.vk.set_event(&self.join_event);
                        let _ = self.vk.wait(pending);
                        self.vk.free_recorder(re);
                        self.vk.free_recorder(rec_p);
                        let _ = self.vk.reset_event(&self.join_event);
                        return Err(e);
                    }
                    let waited = self.vk.wait(pending);
                    self.vk.free_recorder(re);
                    self.vk.free_recorder(rec_p);
                    let reset = self.vk.reset_event(&self.join_event);
                    waited?;
                    reset?;
                    route_raw = self.sc.route_ids.read(0, hp.n_expert_used * 4)?;
                    {
                        let mut c = self.cache.borrow_mut();
                        for &id in &ids {
                            if c.slot_of[base + id].is_some() {
                                c.hits += 1;
                            } else {
                                c.misses += 1;
                                c.read_bytes += self.w.layers[il].moe.geom.stored_total;
                            }
                        }
                    }
                    pre_prefix = next_pre;
                    continue;
                }
                if cpu_miss {
                    let Some(kinds) = indexed_kinds else {
                        return Err(VkError::new(
                            "CPU miss path without indexed expert kinds".into(),
                        ));
                    };
                    let base = il * hp.n_expert;
                    let resident_ids: Vec<usize> = ids
                        .iter()
                        .enumerate()
                        .filter(|&(slot, _)| resident_mask[slot])
                        .map(|(_, &id)| id)
                        .collect();
                    let mut rec1 = self.vk.record()?;
                    let built = if resident_count > 0 {
                        self.moe_routed_indexed(
                            &mut rec1,
                            il,
                            &hp,
                            &ids,
                            &cpu_slots,
                            Some(&resident_mask),
                            0,
                            kinds,
                            true,
                        )
                    } else {
                        self.moe_shared(&mut rec1, il, &hp)
                    };
                    if let Err(e) = built.and_then(|()| self.vk.finish(&rec1)) {
                        self.vk.free_recorder(rec1);
                        return Err(e);
                    }
                    let pending1 = match self.vk.start(&rec1) {
                        Ok(p) => p,
                        Err(e) => {
                            self.vk.free_recorder(rec1);
                            return Err(e);
                        }
                    };
                    // Compute this layer's missing experts on the host while the GPU evaluates the resident ones.
                    let cpu_res: Result<(Vec<f32>, Vec<usize>), VkError> = (|| {
                        let x = self.sc.cur_host.read_f32(e)?;
                        let layer = self.cpu_layers[il]
                            .ok_or_else(|| VkError::new("CPU expert layer missing".into()))?;
                        let mut miss_ids = Vec::with_capacity(miss_count);
                        let mut miss_slots = Vec::with_capacity(miss_count);
                        for (slot, &id) in ids.iter().enumerate() {
                            if miss_mask[slot] {
                                miss_ids.push(id);
                                miss_slots.push(slot);
                            }
                        }
                        if miss_ids.is_empty() {
                            return Err(VkError::new(
                                "CPU miss path without missing experts".into(),
                            ));
                        }
                        let y = layer.run_many_unweighted(&miss_ids, &x, e, hp.n_ff_exp);
                        Ok((y, miss_slots))
                    })();
                    let wait1 = self.vk.wait(pending1);
                    self.vk.free_recorder(rec1);
                    let (y, miss_slots) = match (cpu_res, wait1) {
                        (Ok(v), Ok(())) => v,
                        (Err(e), _) => return Err(e),
                        (_, Err(e)) => return Err(e),
                    };
                    if y.len() != miss_slots.len() * e {
                        return Err(VkError::new(format!(
                            "CPU expert job returned {} values for {} missing slots of {e}",
                            y.len(),
                            miss_slots.len()
                        )));
                    }
                    let y_bytes = f32s(&y);
                    self.vk.reserve_upload_staging(y_bytes.len() as u64)?;
                    self.vk
                        .stage_upload_parts(0, &[(&y_bytes, y_bytes.len() as u64)])?;
                    let mut re = self.vk.record()?;
                    let copy_parts: Vec<(&Buffer, u64, u64, u64)> = miss_slots
                        .iter()
                        .enumerate()
                        .map(|(k, &slot)| {
                            (
                                &self.sc.down_out,
                                (slot * e * 4) as u64,
                                (k * e * 4) as u64,
                                (e * 4) as u64,
                            )
                        })
                        .collect();
                    let copied = self.vk.record_staged_copies(&mut re, &copy_parts);
                    if let Err(e) = copied.and_then(|()| {
                        if self.fuses_moe_combine(il, &hp) {
                            self.vk.barrier(&mut re);
                            Ok(())
                        } else {
                            self.moe_combine(&mut re, il, &hp)
                        }
                    }) {
                        self.vk.free_recorder(re);
                        return Err(e);
                    }
                    if let Err(e) = self.ensure_experts_inner(
                        il,
                        &resident_ids,
                        &resident_ids,
                        false,
                        None,
                        0,
                        None,
                    ) {
                        self.vk.free_recorder(re);
                        return Err(e);
                    }
                    {
                        let mut c = self.cache.borrow_mut();
                        for &id in &ids {
                            if c.slot_of[base + id].is_some() {
                                c.hits += 1;
                            } else {
                                c.misses += 1;
                                c.read_bytes += self.w.layers[il].moe.geom.stored_total;
                            }
                        }
                    }
                    rec_e = Some(re);
                } else if miss_count > 0 && resident_count > 0 {
                    // Overlap the host staging of this layer's missing experts with the device computing the shared expert
                    // and the already-resident routed experts: the staging and its copy run while that submission executes.
                    let mut rec1 = self.vk.record()?;
                    if let Some(kinds) = indexed_kinds {
                        self.moe_routed_indexed(
                            &mut rec1,
                            il,
                            &hp,
                            &ids,
                            &cpu_slots,
                            Some(&resident_mask),
                            0,
                            kinds,
                            true,
                        )?;
                    } else {
                        self.moe_shared(&mut rec1, il, &hp)?;
                        self.moe_routed(
                            &mut rec1,
                            il,
                            &hp,
                            &ids,
                            &cpu_slots,
                            Some(&resident_mask),
                        )?;
                    }
                    self.vk.finish(&rec1)?;
                    let pending1 = self.vk.start(&rec1)?;
                    let mut re = self.vk.record()?;
                    if let Err(e) = self.ensure_experts_into(&mut re, il, &device_ids, true) {
                        let _ = self.vk.wait(pending1);
                        self.vk.free_recorder(rec1);
                        self.vk.free_recorder(re);
                        return Err(e);
                    }
                    self.vk.wait(pending1)?;
                    self.vk.free_recorder(rec1);
                    if let Some(kinds) = indexed_kinds {
                        self.moe_routed_indexed(
                            &mut re,
                            il,
                            &hp,
                            &ids,
                            &cpu_slots,
                            Some(&miss_mask),
                            1,
                            kinds,
                            false,
                        )?;
                    } else {
                        self.moe_routed(&mut re, il, &hp, &ids, &cpu_slots, Some(&miss_mask))?;
                    }
                    if self.fuses_moe_combine(il, &hp) {
                        self.vk.barrier(&mut re);
                    } else {
                        self.moe_combine(&mut re, il, &hp)?;
                    }
                    rec_e = Some(re);
                } else if il + 1 < hp.n_layer
                    && !pool_here
                    && cpu_slots.is_empty()
                    && miss_count == 0
                    && resident_count == hp.n_expert_used
                    && self.cpu.hp.n_embd >= 1024
                    && let Some(kinds) = indexed_kinds
                {
                    self.touch_resident(il, &ids, true);
                    self.write_indexed_slot_tables(il, &hp, &ids, &cpu_slots, None, 0)?;
                    if self.expert_templates[il].is_none() {
                        let mut t = self.vk.record()?;
                        let built = self
                            .record_routed_indexed(
                                &mut t,
                                il,
                                &hp,
                                hp.n_expert_used as u32,
                                kinds,
                                0,
                                true,
                            )
                            .and_then(|()| {
                                if self.fuses_moe_combine(il, &hp) {
                                    Ok(())
                                } else {
                                    self.moe_combine(&mut t, il, &hp)
                                }
                            })
                            .and_then(|()| self.vk.finish(&t));
                        if let Err(e) = built {
                            self.vk.free_recorder(t);
                            return Err(e);
                        }
                        self.expert_templates[il] = Some(t);
                    }
                    cached_rec_e = true;
                } else {
                    let mut re = self.vk.record()?;
                    if let Err(e) = self.ensure_experts_into(&mut re, il, &device_ids, true) {
                        self.vk.free_recorder(re);
                        return Err(e);
                    }
                    let res = if let Some(kinds) = indexed_kinds {
                        self.moe_routed_indexed(
                            &mut re, il, &hp, &ids, &cpu_slots, None, 0, kinds, true,
                        )
                        .and_then(|()| {
                            if self.fuses_moe_combine(il, &hp) {
                                Ok(())
                            } else {
                                self.moe_combine(&mut re, il, &hp)
                            }
                        })
                    } else {
                        self.moe_experts(&mut re, il, &hp, &ids, &cpu_slots)
                    };
                    if let Err(e) = res {
                        self.vk.free_recorder(re);
                        return Err(e);
                    }
                    rec_e = Some(re);
                }
                if il + 1 < hp.n_layer {
                    if !cached_rec_e {
                        let r = rec_e
                            .as_ref()
                            .ok_or_else(|| VkError::new("expert recorder missing".into()))?;
                        if let Err(err) = self.vk.finish(r) {
                            let _ = self.vk.settle();
                            if let Some(r) = rec_e.take() {
                                self.vk.free_recorder(r);
                            }
                            return Err(err);
                        }
                    }
                    let rec_p = match pre_prefix.take().and_then(|mut h| h.take()) {
                        Some(r) => r,
                        None => match self.record_prefix(il + 1, &hp, pos, ple_emb.as_deref()) {
                            Ok(r) => r,
                            Err(err) => {
                                let _ = self.vk.settle();
                                if let Some(r) = rec_e.take() {
                                    self.vk.free_recorder(r);
                                }
                                return Err(err);
                            }
                        },
                    };
                    let rec_e_ref = if cached_rec_e {
                        self.expert_templates[il]
                            .as_ref()
                            .ok_or_else(|| VkError::new("cached expert recorder missing".into()))?
                    } else {
                        rec_e
                            .as_ref()
                            .ok_or_else(|| VkError::new("expert recorder missing".into()))?
                    };
                    let pending_p = match self.vk.start_pair(rec_e_ref, &rec_p) {
                        Ok(p) => p,
                        Err(err) => {
                            let _ = self.vk.settle();
                            if let Some(r) = rec_e.take() {
                                self.vk.free_recorder(r);
                            }
                            self.vk.free_recorder(rec_p);
                            return Err(err);
                        }
                    };
                    // Record the following layer's prefix while the pair's GPU work runs.
                    let next_pre = if il + 2 < hp.n_layer
                        && self.prefix_recording_can_overlap(il + 1, il + 2)
                    {
                        match self.record_prefix(il + 2, &hp, pos, ple_emb.as_deref()) {
                            Ok(r) => Some(HeldRecorder::new(&self.vk, r)),
                            Err(err) => {
                                let _ = self.vk.wait(pending_p);
                                if let Some(r) = rec_e.take() {
                                    self.vk.free_recorder(r);
                                }
                                self.vk.free_recorder(rec_p);
                                return Err(err);
                            }
                        }
                    } else {
                        None
                    };
                    let waited_p = self.vk.wait(pending_p);
                    if let Some(r) = rec_e.take() {
                        self.vk.free_recorder(r);
                    }
                    self.vk.free_recorder(rec_p);
                    waited_p?;
                    route_raw = self.sc.route_ids.read(0, hp.n_expert_used * 4)?;
                    pre_prefix = next_pre;
                } else {
                    drop(pre_prefix.take());
                    last = rec_e;
                }
            }
            rec = last.ok_or_else(|| VkError::new("no layers to run".into()))?;
        }
        if want_logits {
            let inv = 1.0f32 / hc as f32;
            let out_ref = self.w.output.as_ref();
            let head_q8 = self.cpu.hp.n_embd >= 1024
                && e.is_multiple_of(64)
                && out_ref.kind == WKind::Q8_0
                && out_ref.cols == e;
            let head_fused = self
                .w
                .layers
                .last()
                .is_some_and(|l| self.hc_fused_ok(l, &hp));
            self.hc_norm_read(
                &mut rec,
                &self.w.head.norm,
                &self.w.head.down,
                &self.w.head.up,
                None,
                e,
                hc,
                he,
                rank,
                eps,
                inv,
                if head_q8 {
                    Some((&self.sc.act_q2, &self.sc.act_d2))
                } else {
                    None
                },
                false,
                Some((&self.sc.ffn, &self.sc.inject_f, head_fused)),
                if head_fused && self.fuses_moe_combine(hp.n_layer - 1, &hp) {
                    Some(self.moe_combine_view(hp.n_layer - 1, &hp))
                } else {
                    None
                },
            )?;
            if head_q8 {
                self.mv_ref_preq(
                    &mut rec,
                    &out_ref,
                    Bind::all(&self.sc.logits),
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                    ActFmt::Q8_0,
                    true,
                )?;
            } else {
                self.mv(
                    &mut rec,
                    &self.w.output,
                    &self.sc.cur,
                    Bind::all(&self.sc.logits),
                )?;
            }
        }
        if want_logits {
            self.record_row_out(&mut rec, hp.n_vocab)?;
        }
        if want_residual {
            self.vk.copy_range(
                &mut rec,
                Bind::all(&self.sc.res),
                Bind::all(self.residual_host.buffer()),
                (he * 4) as u64,
            );
            self.vk.barrier(&mut rec);
        }
        self.vk.finish(&rec)?;
        self.vk.submit(&rec)?;
        self.vk.free_recorder(rec);
        let logits = if want_logits {
            self.read_row(hp.n_vocab)?
        } else {
            None
        };
        let residual = if want_residual {
            Some(self.residual_host.read_f32(he)?)
        } else {
            None
        };
        self.pos += 1;
        if let Some(ph) = &hp.ple {
            self.prev.push(i64::from(token));
            let keep = ph.ngram.saturating_sub(1);
            if self.prev.len() > keep {
                let drop = self.prev.len() - keep;
                self.prev.drain(..drop);
            }
        }
        Ok((logits, residual))
    }

    fn layer_chunk_prefix(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        base_pos: u32,
        rows: u32,
    ) -> Result<(), VkError> {
        let (e, hc, he, rank, eps) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank, hp.eps);
        let (nh, nkv, hd, n_rot) = (hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot);
        let inv = 1.0f32 / hc as f32;
        let l = &self.w.layers[il];
        let cs = &self.csc;
        if il > 0
            && let Some(p) = &l.ple
        {
            self.ple_apply_rows(rec, p, e, hc, he, eps, rows)?;
        }
        self.hc_norm_read_rows(
            rec,
            &l.hc_attn.norm,
            &l.hc_attn.down,
            &l.hc_attn.up,
            l.hc_attn.inject.as_ref().map(|m| (m, &cs.inject_a)),
            e,
            hc,
            he,
            rank,
            eps,
            inv,
            rows,
        )?;
        match &l.mixer {
            MixerW::Delta {
                qkv,
                gate,
                beta,
                alpha,
                conv_w,
                dt_bias,
                a_gain,
                norm,
                out,
                hist,
                state,
                ..
            } => {
                let qkv_r = qkv.as_ref();
                let pre = self.quantize_chunk_act(rec, &cs.cur, qkv_r.cols, qkv_r.kind, rows)?;
                for (m, out) in [
                    (qkv_r, &cs.qkv),
                    (gate.as_ref(), &cs.z),
                    (beta.as_ref(), &cs.beta),
                    (alpha.as_ref(), &cs.alpha),
                ] {
                    if let Some(fmt) = pre
                        && m.cols == qkv_r.cols
                        && act_fmt(m.kind) == Some(fmt)
                    {
                        self.mv_chunk_preq(rec, &m, out, rows, fmt)?;
                    } else {
                        self.mv_chunk(rec, &m, &cs.cur, out, rows)?;
                    }
                }
                let nv = hp.linear.n_v_heads;
                let conv_dim = hp.linear.conv_dim();
                let kernel = hp.linear.conv_kernel;
                let mut push = Vec::new();
                for w in [nv as u32, rows] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run_nb(
                    &self.vk,
                    rec,
                    &self.pipes.delta_gates,
                    &[
                        Bind::all(&cs.beta),
                        Bind::all(&cs.alpha),
                        Bind::all(dt_bias),
                        Bind::all(a_gain),
                        Bind::all(&cs.gb),
                    ],
                    &push,
                    [((nv as u32) * rows).div_ceil(64).max(1), 1, 1],
                )?;
                let km1 = kernel.saturating_sub(1);
                let mut push = Vec::new();
                for w in [conv_dim as u32, kernel as u32, rows, 0u32] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                if rows as usize >= km1 && kernel > 0 {
                    // Token-parallel causal depthwise conv (the same per-output arithmetic) and a separate history
                    // update; the sequential kernel is kept for chunks shorter than the window.
                    let mut pp = Vec::new();
                    for w in [conv_dim as u32, kernel as u32, rows] {
                        pp.extend_from_slice(&w.to_le_bytes());
                    }
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.delta_conv_par,
                        &[
                            Bind::all(hist),
                            Bind::all(&cs.qkv),
                            Bind::all(conv_w),
                            Bind::all(&cs.conv_out),
                        ],
                        &pp,
                        [(conv_dim as u32).div_ceil(64), rows, 1],
                    )?;
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.delta_conv_hist,
                        &[Bind::all(hist), Bind::all(&cs.qkv)],
                        &pp,
                        [(conv_dim as u32).div_ceil(64), 1, 1],
                    )?;
                } else {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.delta_conv,
                        &[
                            Bind::all(hist),
                            Bind::all(&cs.qkv),
                            Bind::all(conv_w),
                            Bind::all(&cs.conv_out),
                            Bind::all(&self.sc.zero),
                        ],
                        &push,
                        [(conv_dim as u32).div_ceil(64), 1, 1],
                    )?;
                }
                let mut push = Vec::new();
                for w in [
                    hp.linear.n_k_heads as u32,
                    nv as u32,
                    rows,
                    eps.to_bits(),
                    0u32,
                ] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                if self.cpu.hp.n_embd >= 1024 {
                    let mut npush = Vec::new();
                    for w in [hp.linear.n_k_heads as u32, nv as u32, rows, eps.to_bits()] {
                        npush.extend_from_slice(&w.to_le_bytes());
                    }
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.gdn_norm_rows,
                        &[Bind::all(&cs.conv_out), Bind::all(&cs.gdn_qk)],
                        &npush,
                        [hp.linear.n_k_heads as u32, rows, 1],
                    )?;
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.gdn_chunk,
                        &[
                            Bind::all(state),
                            Bind::all(&cs.conv_out),
                            Bind::all(&cs.gb),
                            Bind::all(&cs.delta_out),
                            Bind::all(&cs.gdn_qk),
                        ],
                        &push,
                        [nv as u32 * 16, 1, 1],
                    )?;
                } else {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.gdn,
                        &[
                            Bind::all(state),
                            Bind::all(&cs.conv_out),
                            Bind::all(&cs.gb),
                            Bind::all(&cs.delta_out),
                            Bind::all(&self.sc.zero),
                        ],
                        &push,
                        [nv as u32, 1, 1],
                    )?;
                }
                let mut push = Vec::new();
                for w in [0u32, eps.to_bits()] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    rec,
                    &self.pipes.delta_head_gate,
                    &[
                        Bind::all(&cs.delta_out),
                        Bind::all(&cs.z),
                        Bind::all(norm),
                        Bind::all(&cs.normed),
                    ],
                    &push,
                    [nv as u32 * rows, 1, 1],
                )?;
                self.mv_chunk(rec, &out.as_ref(), &cs.normed, &cs.mixed, rows)?;
            }
            MixerW::Attn {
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
                qsa,
            } => {
                let qhd = nh * hd;
                let kvdim = nkv * hd;
                let q_r = q.as_ref();
                let pre = self.quantize_chunk_act(rec, &cs.cur, q_r.cols, q_r.kind, rows)?;
                for (m, out) in [
                    (q_r, &cs.qfull),
                    (k.as_ref(), &cs.kraw),
                    (v.as_ref(), &cs.vraw),
                ] {
                    if let Some(fmt) = pre
                        && m.cols == q_r.cols
                        && act_fmt(m.kind) == Some(fmt)
                    {
                        self.mv_chunk_preq(rec, &m, out, rows, fmt)?;
                    } else {
                        self.mv_chunk(rec, &m, &cs.cur, out, rows)?;
                    }
                }
                let mut push = Vec::new();
                for w in [nh as u32, hd as u32, rows] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    rec,
                    &self.pipes.attn_split,
                    &[
                        Bind::all(&cs.qfull),
                        Bind::all(&cs.qraw),
                        Bind::all(&cs.gate_attn),
                    ],
                    &push,
                    [((rows as usize * qhd) as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [hd as u32, rows * nh as u32, eps.to_bits()] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    rec,
                    &self.pipes.rmsnorm,
                    &[Bind::all(&cs.qraw), Bind::all(q_norm), Bind::all(&cs.qn)],
                    &push,
                    [rows * nh as u32, 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [hd as u32, rows * nkv as u32, eps.to_bits()] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    rec,
                    &self.pipes.rmsnorm,
                    &[Bind::all(&cs.kraw), Bind::all(k_norm), Bind::all(&cs.kn)],
                    &push,
                    [rows * nkv as u32, 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [nh as u32, hd as u32, n_rot as u32, qhd as u32, 0u32, rows] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    rec,
                    &self.pipes.rope,
                    &[Bind::all(&cs.qn), Bind::all(&cs.cs), Bind::all(&cs.qrot)],
                    &push,
                    [((rows as usize * qhd) as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let quant = matches!(self.kv, KvKind::Int8 | KvKind::Q4 | KvKind::K8V4);
                if quant {
                    let mut push = Vec::new();
                    for w in [
                        nkv as u32,
                        hd as u32,
                        n_rot as u32,
                        kvdim as u32,
                        0u32,
                        rows,
                    ] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.rope,
                        &[Bind::all(&cs.kn), Bind::all(&cs.cs), Bind::all(&cs.kraw)],
                        &push,
                        [((rows as usize * kvdim) as u32).div_ceil(64).max(1), 1, 1],
                    )?;
                    let k_store = if self.kv == KvKind::Q4 {
                        &self.pipes.kv_store_q4
                    } else {
                        &self.pipes.kv_store_i8
                    };
                    let v_store = if self.kv == KvKind::Int8 {
                        &self.pipes.kv_store_i8
                    } else {
                        &self.pipes.kv_store_q4
                    };
                    let mut push = Vec::new();
                    for w in [nkv as u32, hd as u32, base_pos, 0u32] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    let ksb = ks
                        .as_ref()
                        .ok_or_else(|| VkError::new("missing KV key scales".into()))?;
                    let vsb = vs
                        .as_ref()
                        .ok_or_else(|| VkError::new("missing KV value scales".into()))?;
                    run(
                        &self.vk,
                        rec,
                        k_store,
                        &[Bind::all(&cs.kraw), Bind::all(kc), Bind::all(ksb)],
                        &push,
                        [rows * nkv as u32, 1, 1],
                    )?;
                    run(
                        &self.vk,
                        rec,
                        v_store,
                        &[Bind::all(&cs.vraw), Bind::all(vc), Bind::all(vsb)],
                        &push,
                        [rows * nkv as u32, 1, 1],
                    )?;
                } else {
                    let mut push = Vec::new();
                    for w in [
                        nkv as u32,
                        hd as u32,
                        n_rot as u32,
                        kvdim as u32,
                        base_pos,
                        rows,
                    ] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    let rope_k = if self.kv == KvKind::F16 {
                        &self.pipes.rope_f16
                    } else {
                        &self.pipes.rope
                    };
                    run(
                        &self.vk,
                        rec,
                        rope_k,
                        &[Bind::all(&cs.kn), Bind::all(&cs.cs), Bind::all(kc)],
                        &push,
                        [((rows as usize * kvdim) as u32).div_ceil(64).max(1), 1, 1],
                    )?;
                    let mut push = Vec::new();
                    for w in [rows * kvdim as u32, kvdim as u32, base_pos] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    let copy_v = if self.kv == KvKind::F16 {
                        &self.pipes.copy_rows_f16
                    } else {
                        &self.pipes.copy_rows
                    };
                    run(
                        &self.vk,
                        rec,
                        copy_v,
                        &[Bind::all(&cs.vraw), Bind::all(vc)],
                        &push,
                        [(rows * kvdim as u32).div_ceil(256).max(1), 1, 1],
                    )?;
                }
                let scale = 1.0f32 / (hd as f32).sqrt();
                // QSA key side for the whole chunk: one batched k_proj/copy and one qsa_key_rows dispatch for the
                // blocks completed in it, instead of a key projection and copy per token.
                if let Some(qw) = qsa {
                    self.qsa_batch_keys(rec, il, qw, hp, base_pos, rows)?;
                }
                let width = qsa.as_ref().map(|q| q.top_k + q.ratio - 1);
                let dense_rows = match width {
                    Some(w) => {
                        if base_pos as usize >= w {
                            0usize
                        } else {
                            (w - base_pos as usize).min(rows as usize)
                        }
                    }
                    None => rows as usize,
                };
                // Dense prompt attention (f32 KV): one row-batched dispatch per tile of rows; the score scratch holds
                // `batch` rows at the layer's dense width (the query window for a QSA layer, the context otherwise).
                let mut coop_dense = false;
                if dense_rows > 0 && self.kv == KvKind::F32 {
                    if hd == 256 && nh % nkv == 0 && dense_rows >= 32 {
                        coop_dense = true;
                        let g = nh / nkv;
                        let (r, rpad) = crate::plan::coop_rows(dense_rows, g);
                        let q_bytes = (dense_rows * qhd * 4) as u64;
                        let mut pk = Vec::new();
                        for w in [
                            nh as u32,
                            nkv as u32,
                            hd as u32,
                            dense_rows as u32,
                            rpad as u32,
                        ] {
                            pk.extend_from_slice(&w.to_le_bytes());
                        }
                        run(
                            &self.vk,
                            rec,
                            &self.pipes.q_pack,
                            &[Bind::range(&cs.qrot, 0, q_bytes), Bind::all(&cs.qg)],
                            &pk,
                            [(nkv * rpad * hd).div_ceil(256) as u32, 1, 1],
                        )?;
                        let base = nkv * (rpad / 128);
                        let total = base_pos as usize + dense_rows;
                        let (ns, split) = crate::plan::coop_splits(base, total, COOP_SPLITS_MAX);
                        let words = |split: usize| -> Vec<u8> {
                            let mut push = Vec::new();
                            for w in [
                                nh as u32,
                                nkv as u32,
                                base_pos,
                                dense_rows as u32,
                                r as u32,
                                rpad as u32,
                            ] {
                                push.extend_from_slice(&w.to_le_bytes());
                            }
                            push.extend_from_slice(&scale.to_le_bytes());
                            push.extend_from_slice(&(split as u32).to_le_bytes());
                            push
                        };
                        if total < 2048 || ns == 1 {
                            run(
                                &self.vk,
                                rec,
                                &self.pipes.attention_coop,
                                &[
                                    Bind::all(&cs.qg),
                                    Bind::all(kc),
                                    Bind::all(vc),
                                    Bind::all(&cs.og),
                                ],
                                &words(0),
                                [nkv as u32, (rpad / 128) as u32, 1],
                            )?;
                        } else {
                            run(
                                &self.vk,
                                rec,
                                &self.pipes.attention_coop_part,
                                &[
                                    Bind::all(&cs.qg),
                                    Bind::all(kc),
                                    Bind::all(vc),
                                    Bind::all(&cs.cpart),
                                    Bind::all(&cs.cml),
                                ],
                                &words(split),
                                [nkv as u32, (rpad / 128) as u32, ns as u32],
                            )?;
                            let mut mp = Vec::new();
                            for w in [nkv as u32, rpad as u32, ns as u32] {
                                mp.extend_from_slice(&w.to_le_bytes());
                            }
                            run(
                                &self.vk,
                                rec,
                                &self.pipes.attention_coop_merge,
                                &[Bind::all(&cs.cpart), Bind::all(&cs.cml), Bind::all(&cs.og)],
                                &mp,
                                [nkv as u32, rpad as u32, 1],
                            )?;
                        }
                        let out_off = 0u64;
                        let out_len = (dense_rows * qhd * 4) as u64;
                        run(
                            &self.vk,
                            rec,
                            &self.pipes.attn_unpack,
                            &[
                                Bind::all(&cs.og),
                                Bind::range(&cs.gate_attn, out_off, out_len),
                                Bind::range(&cs.attn, out_off, out_len),
                            ],
                            &pk,
                            [(dense_rows * qhd).div_ceil(256) as u32, 1, 1],
                        )?;
                    } else {
                        let dense_stride = match qsa {
                            Some(q) => (q.top_k + q.ratio - 1).max(1) as u32,
                            None => self.max_ctx as u32,
                        };
                        let per_row = (nh * dense_stride as usize).max(1);
                        let cap = self.csc.dense_scores.size() as usize / 4;
                        let batch = (cap / per_row).clamp(1, dense_rows);
                        let mut t0 = 0usize;
                        while t0 < dense_rows {
                            let tl = (dense_rows - t0).min(batch);
                            let q_bind =
                                Bind::range(&cs.qrot, (t0 * qhd * 4) as u64, (tl * qhd * 4) as u64);
                            let o_bind =
                                Bind::range(&cs.attn, (t0 * qhd * 4) as u64, (tl * qhd * 4) as u64);
                            let mut push = Vec::new();
                            for w in [nh as u32, nkv as u32, hd as u32, dense_stride] {
                                push.extend_from_slice(&w.to_le_bytes());
                            }
                            push.extend_from_slice(&scale.to_le_bytes());
                            for w in [0u32, 0u32, 0u32, 0u32, base_pos + t0 as u32, 0u32, 0u32] {
                                push.extend_from_slice(&w.to_le_bytes());
                            }
                            run(
                                &self.vk,
                                rec,
                                &self.pipes.attention_rows,
                                &[
                                    q_bind,
                                    Bind::all(kc),
                                    Bind::all(vc),
                                    Bind::all(&cs.dense_scores),
                                    o_bind,
                                    Bind::all(&self.sc.rank_dummy),
                                ],
                                &push,
                                [nh as u32, tl as u32, 1],
                            )?;
                            t0 += tl;
                        }
                    }
                }
                let prod_gqa =
                    hd == 256 && nh == nkv * 8 && self.cpu.hp.n_embd >= 1024 && qsa.is_some();
                let mut chunk_attn_done = false;
                if let Some(qw) = qsa {
                    if self.kv == KvKind::F32 && dense_rows < rows as usize {
                        self.qsa_sparse_batch(rec, qw, hp, base_pos, rows, dense_rows, kc, vc)?;
                    } else if self.kv != KvKind::F32 && prod_gqa {
                        let width = (qw.top_k + qw.ratio - 1) as u32;
                        if dense_rows > 0 {
                            self.attention_quant_rows_batch(
                                rec,
                                hp,
                                kc,
                                vc,
                                ks.as_ref(),
                                vs.as_ref(),
                                0,
                                0,
                                dense_rows as u32,
                                true,
                                base_pos,
                                width,
                                0,
                            )?;
                        }
                        if dense_rows < rows as usize {
                            self.qsa_sparse_coop_batch(
                                rec,
                                qw,
                                hp,
                                base_pos,
                                rows,
                                dense_rows,
                                kc,
                                vc,
                                ks.as_ref(),
                                vs.as_ref(),
                            )?;
                        }
                        chunk_attn_done = true;
                    }
                }
                if self.kv != KvKind::F32 && !chunk_attn_done {
                    for t in 0..rows as usize {
                        let pos_t = base_pos + t as u32;
                        let sparse = if let Some(qw) = qsa {
                            if t < dense_rows {
                                false
                            } else {
                                let ebytes = (e * 4) as u64;
                                self.vk.copy_range(
                                    rec,
                                    Bind::range(&cs.cur, (t * e * 4) as u64, ebytes),
                                    Bind::all(&self.sc.cur),
                                    ebytes,
                                );
                                self.vk.barrier(rec);
                                let cs_len = hp.n_rot.max(1);
                                let q_off = ((t * cs_len) * 4) as u64;
                                let q_cs = Bind::range(&cs.qsa_q_cs, q_off, (cs_len * 4) as u64);
                                self.qsa_query_step_with(rec, qw, &self.sc.cur, pos_t, hp, q_cs)?
                            }
                        } else {
                            false
                        };
                        let q_bind = Bind::range(&cs.qrot, (t * qhd * 4) as u64, (qhd * 4) as u64);
                        let o_bind = Bind::range(&cs.attn, (t * qhd * 4) as u64, (qhd * 4) as u64);
                        let k_kind = u32::from(self.kv == KvKind::Q4);
                        let v_kind = u32::from(self.kv != KvKind::Int8);
                        if sparse && let Some(qw) = qsa {
                            let n_sel = (qw.top_k + qw.ratio - 1) as u32;
                            if quant {
                                let mut push = Vec::new();
                                for w in
                                    [nh as u32, nkv as u32, hd as u32, self.max_ctx as u32, n_sel]
                                {
                                    push.extend_from_slice(&w.to_le_bytes());
                                }
                                push.extend_from_slice(&scale.to_le_bytes());
                                for w in [k_kind, v_kind] {
                                    push.extend_from_slice(&w.to_le_bytes());
                                }
                                let ksb = ks
                                    .as_ref()
                                    .ok_or_else(|| VkError::new("missing KV key scales".into()))?;
                                let vsb = vs.as_ref().ok_or_else(|| {
                                    VkError::new("missing KV value scales".into())
                                })?;
                                run(
                                    &self.vk,
                                    rec,
                                    &self.pipes.attention_quant_cells,
                                    &[
                                        q_bind,
                                        Bind::all(kc),
                                        Bind::all(vc),
                                        Bind::all(&self.sc.scores),
                                        o_bind,
                                        Bind::all(&qw.cells),
                                        Bind::all(ksb),
                                        Bind::all(vsb),
                                    ],
                                    &push,
                                    [nh as u32, 1, 1],
                                )?;
                            } else {
                                let mut push = Vec::new();
                                for w in
                                    [nh as u32, nkv as u32, hd as u32, self.max_ctx as u32, n_sel]
                                {
                                    push.extend_from_slice(&w.to_le_bytes());
                                }
                                push.extend_from_slice(&scale.to_le_bytes());
                                let cells_pipe = if self.kv == KvKind::F16 {
                                    &self.pipes.attention_cells_f16
                                } else {
                                    &self.pipes.attention_cells
                                };
                                run(
                                    &self.vk,
                                    rec,
                                    cells_pipe,
                                    &[
                                        q_bind,
                                        Bind::all(kc),
                                        Bind::all(vc),
                                        Bind::all(&self.sc.scores),
                                        o_bind,
                                        Bind::all(&qw.cells),
                                    ],
                                    &push,
                                    [nh as u32, 1, 1],
                                )?;
                            }
                        } else if quant {
                            let mut push = Vec::new();
                            for w in [nh as u32, nkv as u32, hd as u32, self.max_ctx as u32] {
                                push.extend_from_slice(&w.to_le_bytes());
                            }
                            push.extend_from_slice(&scale.to_le_bytes());
                            for w in [0u32, 0, 0, 0, pos_t, pos_t + 1, 0, k_kind, v_kind, 0, 0] {
                                push.extend_from_slice(&w.to_le_bytes());
                            }
                            let ksb = ks
                                .as_ref()
                                .ok_or_else(|| VkError::new("missing KV key scales".into()))?;
                            let vsb = vs
                                .as_ref()
                                .ok_or_else(|| VkError::new("missing KV value scales".into()))?;
                            run(
                                &self.vk,
                                rec,
                                &self.pipes.attention_quant,
                                &[
                                    q_bind,
                                    Bind::all(kc),
                                    Bind::all(vc),
                                    Bind::all(&self.sc.scores),
                                    o_bind,
                                    Bind::all(&self.sc.rank_dummy),
                                    Bind::all(ksb),
                                    Bind::all(vsb),
                                ],
                                &push,
                                [nh as u32, 1, 1],
                            )?;
                        } else {
                            let mut push = Vec::new();
                            for w in [nh as u32, nkv as u32, hd as u32, self.max_ctx as u32] {
                                push.extend_from_slice(&w.to_le_bytes());
                            }
                            push.extend_from_slice(&scale.to_le_bytes());
                            for w in [0u32, 0, 0, 0, pos_t, pos_t + 1, 0] {
                                push.extend_from_slice(&w.to_le_bytes());
                            }
                            let decode_pipe = if self.kv == KvKind::F16 {
                                &self.pipes.attention_f16
                            } else {
                                &self.pipes.attention
                            };
                            run(
                                &self.vk,
                                rec,
                                decode_pipe,
                                &[
                                    q_bind,
                                    Bind::all(kc),
                                    Bind::all(vc),
                                    Bind::all(&self.sc.scores),
                                    o_bind,
                                    Bind::all(&self.sc.rank_dummy),
                                ],
                                &push,
                                [nh as u32, 1, 1],
                            )?;
                        }
                    }
                }
                if coop_dense && dense_rows == rows as usize {
                    // attn_unpack already applied the sigmoid output gate to every dense row.
                } else {
                    let s0 = if coop_dense { dense_rows } else { 0 };
                    let n = (rows as usize - s0) * qhd;
                    let off = (s0 * qhd * 4) as u64;
                    let len = (n * 4) as u64;
                    let push = (n as u32).to_le_bytes().to_vec();
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.sgate,
                        &[
                            Bind::range(&cs.attn, off, len),
                            Bind::range(&cs.gate_attn, off, len),
                        ],
                        &push,
                        [(n as u32).div_ceil(64).max(1), 1, 1],
                    )?;
                }
                self.mv_chunk(rec, &o.as_ref(), &cs.attn, &cs.mixed, rows)?;
            }
        }
        self.hc_combine_rows(rec, &cs.mixed, &cs.inject_a, e, hc, he, inv, rows)?;
        self.hc_norm_read_rows(
            rec,
            &l.hc_ffn.norm,
            &l.hc_ffn.down,
            &l.hc_ffn.up,
            l.hc_ffn.inject.as_ref().map(|m| (m, &cs.inject_f)),
            e,
            hc,
            he,
            rank,
            eps,
            inv,
            rows,
        )?;
        self.mv_chunk(
            rec,
            &l.moe.router.as_ref(),
            &cs.cur,
            &cs.router_logits,
            rows,
        )?;
        let mut rpush = Vec::new();
        for w in [hp.n_expert as u32, hp.n_expert_used as u32, 1u32, rows] {
            rpush.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.route_t,
            &[
                Bind::all(&cs.router_logits),
                Bind::all(&cs.route_probs),
                Bind::all(cs.route_ids.buffer()),
                Bind::all(cs.wts.buffer()),
            ],
            &rpush,
            [rows, 1, 1],
        )?;
        Ok(())
    }

    /// Runs the routed experts in `pairs` (sorted here by cache slot) through the slot-indexed launches. Gate/up
    /// outputs and the SwiGLU activation are packed from row 0 in pair order, while the down projection writes each
    /// pair's original row `p` in `down_out` (`moe_combine_t`'s layout); the tables of one phase live in `table_base`
    /// .. `table_base + 2` so the two decode/chunk overlap phases do not touch each other's tables.
    #[allow(
        clippy::too_many_arguments,
        reason = "layer, selected pairs, row count, kinds and table base are all in scope"
    )]
    fn moe_chunk_routed_subset(
        &self,
        rec: &mut Recorder,
        hp: &Hp4,
        pairs: &mut [ChunkPair],
        rows: u32,
        (gk, dk): (u32, u32),
        table_base: usize,
    ) -> Result<(), VkError> {
        if pairs.is_empty() {
            return Ok(());
        }
        pairs.sort_unstable_by_key(|x| (x.gslot, x.p));
        let (e, ff) = (hp.n_embd, hp.n_ff_exp);
        let cs = &self.csc;
        let np = pairs.len();
        let e_blocks = (e / 256) as u32;
        let ff_blocks = (ff / 256) as u32;
        let mut groups4 = 0usize;
        let mut groups128 = 0usize;
        {
            let mut at = 0usize;
            while at < np {
                let gslot = pairs[at].gslot;
                let mut end = at;
                while end < np && pairs[end].gslot == gslot {
                    end += 1;
                }
                groups4 += (end - at).div_ceil(4);
                groups128 += (end - at).div_ceil(128);
                at = end;
            }
        }
        // Same-expert pairs share one weight read in the multi-pair kernels. Production-width chunks use the
        // cooperative-matrix kernel (up to 128 pairs = eight 16-pair groups sharing one weight tile) when the padded
        // group count stays under 150% of the pairs; smaller or synthetic shapes use the exact four-pair or one-pair
        // kernel.
        let kquant_ok = gk <= 2 && dk <= 2;
        let use_coop = kquant_ok
            && self.cpu.hp.n_embd >= 1024
            && rows >= 32
            && np >= 512
            && groups128 * 128 <= self.chunk * hp.n_expert_used + 127 * hp.n_expert;
        let use4 = !use_coop
            && kquant_ok
            && np >= 4
            && groups4 * 4 <= np * 3 / 2
            && self.pipes.kquant_slots4.is_some();
        let tile = if use_coop {
            128
        } else if use4 {
            4
        } else {
            1
        };
        let groups = if use_coop {
            groups128
        } else if use4 {
            groups4
        } else {
            np
        };
        let mut gate_tab = Vec::new();
        let mut up_tab = Vec::new();
        let mut down_tab = Vec::new();
        if tile > 1 {
            gate_tab.reserve(groups * tile);
            up_tab.reserve(groups * tile);
            down_tab.reserve(groups * tile);
            let mut at = 0usize;
            while at < np {
                let gslot = pairs[at].gslot;
                let mut end = at;
                while end < np && pairs[end].gslot == gslot {
                    end += 1;
                }
                let mut j = at;
                while j < end {
                    let cnt = (end - j).min(tile);
                    let first = pairs[j];
                    for k in 0..tile {
                        if k < cnt {
                            let e = pairs[j + k];
                            let jj = (j + k) as u32;
                            gate_tab.push((e.addrs[0], jj, e.t * e_blocks));
                            up_tab.push((e.addrs[1], jj, e.t * e_blocks));
                            down_tab.push((e.addrs[2], e.p, jj * ff_blocks));
                        } else {
                            gate_tab.push((first.addrs[0], 0x8000_0000, 0));
                            up_tab.push((first.addrs[1], 0x8000_0000, 0));
                            down_tab.push((first.addrs[2], 0x8000_0000, 0));
                        }
                    }
                    j += cnt;
                }
                at = end;
            }
        } else {
            gate_tab.reserve(np);
            up_tab.reserve(np);
            down_tab.reserve(np);
            for (j, e) in pairs.iter().enumerate() {
                let jj = j as u32;
                gate_tab.push((e.addrs[0], jj, e.t * e_blocks));
                up_tab.push((e.addrs[1], jj, e.t * e_blocks));
                down_tab.push((e.addrs[2], e.p, jj * ff_blocks));
            }
        }
        self.write_slot_table(table_base, &gate_tab)?;
        self.write_slot_table(table_base + 1, &up_tab)?;
        self.write_slot_table(table_base + 2, &down_tab)?;
        let (pipe, grid_y, row_div) = if use_coop {
            (&self.pipes.kquant_coop, groups as u32, 64u32)
        } else if use4 {
            (
                self.pipes.kquant_slots4.as_ref().ok_or_else(|| {
                    VkError::new("slot-indexed 4-pair pipeline is not built".into())
                })?,
                groups as u32,
                8u32,
            )
        } else {
            (
                self.pipes.kquant_slots.as_ref().ok_or_else(|| {
                    VkError::new("slot-indexed k-quant pipeline is not built".into())
                })?,
                np as u32,
                8u32,
            )
        };
        self.quantize_chunk_act(rec, &cs.cur, e, WKind::Quant(gk), rows)?;
        let push_mat = |mrows: usize, mcols: usize, kind: u32| -> Vec<u8> {
            let mut p = Vec::new();
            for v in [mrows as u32, mcols as u32, kind, 0u32] {
                p.extend_from_slice(&v.to_le_bytes());
            }
            p
        };
        let tabs = self.slot_tabs.borrow();
        run(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(tabs[table_base].buffer()),
                Bind::all(&cs.act_q),
                Bind::all(&cs.act_d),
                Bind::all(&cs.expert_gate),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(ff, e, gk),
            [(ff as u32).div_ceil(row_div).max(1), grid_y, 1],
        )?;
        run(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(tabs[table_base + 1].buffer()),
                Bind::all(&cs.act_q),
                Bind::all(&cs.act_d),
                Bind::all(&cs.expert_up),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(ff, e, gk),
            [(ff as u32).div_ceil(row_div).max(1), grid_y, 1],
        )?;
        let nblocks = (np * ff / 256) as u32;
        let push = nblocks.to_le_bytes().to_vec();
        run(
            &self.vk,
            rec,
            &self.pipes.swiglu_quant_k_fast,
            &[
                Bind::all(&cs.expert_gate),
                Bind::all(&cs.expert_up),
                Bind::all(&cs.expert_act),
                Bind::all(&cs.act_q),
                Bind::all(&cs.act_d),
            ],
            &push,
            [nblocks.max(1), 1, 1],
        )?;
        run(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(tabs[table_base + 2].buffer()),
                Bind::all(&cs.act_q),
                Bind::all(&cs.act_d),
                Bind::all(&cs.down_out),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(e, ff, dk),
            [(e as u32).div_ceil(row_div).max(1), grid_y, 1],
        )
    }

    /// The routed experts of a prompt chunk through slot-indexed launches: all token-slot pairs in one pass, with
    /// gate/up outputs packed in pair order and `down_out` in `moe_combine_t`'s pair-major layout.
    fn moe_chunk_routed_indexed(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        ids_rows: &[Vec<usize>],
        rows: u32,
        kinds: (u32, u32),
    ) -> Result<(), VkError> {
        let used = hp.n_expert_used;
        let base = il * hp.n_expert;
        let expert_info: Vec<Option<(usize, [u64; 3])>> = {
            let c = self.cache.borrow();
            (0..hp.n_expert)
                .map(|id| {
                    let gslot = c.slot_of[base + id]?;
                    Some((gslot, c.slot_addresses(gslot)?))
                })
                .collect()
        };
        let mut pairs = Vec::with_capacity(rows as usize * used);
        for (t, ids) in ids_rows.iter().enumerate() {
            for (s, &id) in ids.iter().enumerate() {
                let p = (t * used + s) as u32;
                let Some((gslot, addrs)) = expert_info.get(id).copied().flatten() else {
                    return Err(VkError::new(format!(
                        "expert {id} of layer {il} missing from cache"
                    )));
                };
                pairs.push(ChunkPair {
                    gslot,
                    p,
                    t: t as u32,
                    addrs,
                });
            }
        }
        pairs.sort_unstable_by_key(|x| x.gslot);
        self.moe_chunk_routed_subset(rec, hp, &mut pairs, rows, kinds, 0)
    }

    /// The shared expert of layer `il` for a prompt chunk into `shared_out`/`shared_z`.
    fn moe_chunk_shared(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        rows: u32,
    ) -> Result<(), VkError> {
        let cs = &self.csc;
        let l = &self.w.layers[il];
        let sh_gate = l.moe.sh_gate.as_ref();
        let pre = self.quantize_chunk_act(rec, &cs.cur, sh_gate.cols, sh_gate.kind, rows)?;
        for (m, out) in [
            (sh_gate, &cs.expert_gate),
            (l.moe.sh_up.as_ref(), &cs.expert_up),
        ] {
            if let Some(fmt) = pre
                && m.cols == sh_gate.cols
                && act_fmt(m.kind) == Some(fmt)
            {
                self.mv_chunk_preq(rec, &m, out, rows, fmt)?;
            } else {
                self.mv_chunk(rec, &m, &cs.cur, out, rows)?;
            }
        }
        let n = (rows as usize * hp.n_ff_shexp) as u32;
        let push = n.to_le_bytes().to_vec();
        run(
            &self.vk,
            rec,
            &self.pipes.silu_mul,
            &[
                Bind::all(&cs.expert_gate),
                Bind::all(&cs.expert_up),
                Bind::all(&cs.expert_act),
            ],
            &push,
            [n.div_ceil(64).max(1), 1, 1],
        )?;
        self.mv_chunk(
            rec,
            &l.moe.sh_down.as_ref(),
            &cs.expert_act,
            &cs.shared_out,
            rows,
        )?;
        self.mv_chunk(
            rec,
            &l.moe.sh_gate_inp.as_ref(),
            &cs.cur,
            &cs.shared_z,
            rows,
        )
    }

    /// Combines the routed output rows and shared expert and folds the FFN into the residual streams of a chunk.
    fn moe_chunk_finish(&self, rec: &mut Recorder, hp: &Hp4, rows: u32) -> Result<(), VkError> {
        let (e, used, hc, he) = (hp.n_embd, hp.n_expert_used, hp.hc, hp.n_embd * hp.hc);
        let inv = 1.0f32 / hc as f32;
        let cs = &self.csc;
        let mut push = Vec::new();
        for w in [e as u32, used as u32, 1u32, 0u32, rows, 0u32, 0u32, 0u32] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.moe_combine_t,
            &[
                Bind::all(&self.sc.zero),
                Bind::all(&cs.down_out),
                Bind::all(cs.wts.buffer()),
                Bind::all(&cs.shared_out),
                Bind::all(&cs.shared_z),
                Bind::all(&cs.ffn),
            ],
            &push,
            [(e as u32).div_ceil(64).max(1), rows, 1],
        )?;
        self.hc_combine_rows(rec, &cs.ffn, &cs.inject_f, e, hc, he, inv, rows)
    }

    fn moe_chunk(
        &mut self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        ids_rows: &[Vec<usize>],
        rows: u32,
    ) -> Result<(), VkError> {
        let e = hp.n_embd;
        let used = hp.n_expert_used;
        let ff = hp.n_ff_exp;
        let l = &self.w.layers[il];
        let indexed_kinds = self.indexed_expert_kinds(&l.moe, hp);
        self.moe_chunk_shared(rec, il, hp, rows)?;
        if let Some(kinds) = indexed_kinds {
            self.moe_chunk_routed_indexed(rec, il, hp, ids_rows, rows, kinds)?;
            self.moe_chunk_finish(rec, hp, rows)?;
            return Ok(());
        }
        let mut groups: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (t, ids) in ids_rows.iter().enumerate() {
            for (slot, &id) in ids.iter().enumerate() {
                if let Some(g) = groups.iter_mut().find(|(gid, _)| *gid == id) {
                    g.1.push((t, slot));
                } else {
                    groups.push((id, vec![(t, slot)]));
                }
            }
        }
        groups.sort_by_key(|(id, _)| *id);
        // Gather/scatter row indices for all expert groups of this layer chunk in one host-visible buffer (written
        // before the command buffer is submitted; one gather and one scatter dispatch per group replace one copy per
        // token use).
        let total_uses: usize = groups.iter().map(|(_, uses)| uses.len()).sum();
        let mut idx = Vec::with_capacity(2 * total_uses * 4);
        for (_, uses) in &groups {
            for &(t, _) in uses {
                idx.extend_from_slice(&(t as u32).to_le_bytes());
            }
        }
        for (_, uses) in &groups {
            for &(t, slot) in uses {
                idx.extend_from_slice(&((t * used + slot) as u32).to_le_bytes());
            }
        }
        self.csc.expert_idx.write(0, &idx)?;
        let cs = &self.csc;
        let base = il * hp.n_expert;
        let mut cursor = 0usize;
        {
            let c = self.cache.borrow();
            for (id, uses) in &groups {
                let slot_idx = c.slot_of[base + *id].ok_or_else(|| {
                    VkError::new(format!("expert {id} of layer {il} missing from cache"))
                })?;
                let n_rows = uses.len() as u32;
                let n_vals = n_rows * e as u32;
                let mut push = Vec::new();
                for w in [e as u32, n_rows, 0u32, 0u32] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    rec,
                    &self.pipes.rows,
                    &[
                        Bind::all(&cs.cur),
                        Bind::range(
                            cs.expert_idx.buffer(),
                            (cursor * 4) as u64,
                            (n_rows as u64) * 4,
                        ),
                        Bind::all(&cs.expert_x),
                    ],
                    &push,
                    [n_vals.div_ceil(256).max(1), 1, 1],
                )?;
                let missing = || {
                    VkError::new(format!(
                        "expert {id} of layer {il}: slot {slot_idx} is outside the expert segments"
                    ))
                };
                let gate = c
                    .slot_ref(&l.moe.geom.mats[0], 0, slot_idx)
                    .ok_or_else(missing)?;
                let up = c
                    .slot_ref(&l.moe.geom.mats[1], 1, slot_idx)
                    .ok_or_else(missing)?;
                let down = c
                    .slot_ref(&l.moe.geom.mats[2], 2, slot_idx)
                    .ok_or_else(missing)?;
                let pre =
                    self.quantize_chunk_act(rec, &cs.expert_x, gate.cols, gate.kind, n_rows)?;
                for (m, out) in [(gate, &cs.expert_gate), (up, &cs.expert_up)] {
                    if let Some(fmt) = pre
                        && m.cols == gate.cols
                        && act_fmt(m.kind) == Some(fmt)
                    {
                        self.mv_chunk_preq(rec, &m, out, n_rows, fmt)?;
                    } else {
                        self.mv_chunk(rec, &m, &cs.expert_x, out, n_rows)?;
                    }
                }
                let n = (n_rows as usize * ff) as u32;
                if matches!(down.kind, WKind::Quant(k) if k != 4)
                    && ff.is_multiple_of(256)
                    && (n as usize).is_multiple_of(256)
                {
                    // real packs store the routed down projection as Q6_K: fuse SwiGLU with the Q8_K quantisation
                    // the k-quant matvec reads (the same bytes as silu_mul followed by quant_q8_k).
                    let push = (n / 256).to_le_bytes().to_vec();
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.swiglu_quant_k_fast,
                        &[
                            Bind::all(&cs.expert_gate),
                            Bind::all(&cs.expert_up),
                            Bind::all(&cs.expert_act),
                            Bind::all(&cs.act_q),
                            Bind::all(&cs.act_d),
                        ],
                        &push,
                        [(n / 256).max(1), 1, 1],
                    )?;
                    self.mv_chunk_preq(rec, &down, &cs.expert_out, n_rows, ActFmt::Q8K)?;
                } else {
                    let push = n.to_le_bytes().to_vec();
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.silu_mul,
                        &[
                            Bind::all(&cs.expert_gate),
                            Bind::all(&cs.expert_up),
                            Bind::all(&cs.expert_act),
                        ],
                        &push,
                        [n.div_ceil(64).max(1), 1, 1],
                    )?;
                    self.mv_chunk(rec, &down, &cs.expert_act, &cs.expert_out, n_rows)?;
                }
                let mut push = Vec::new();
                for w in [e as u32, n_rows, 1u32, 0u32] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                let sidx = (total_uses + cursor) * 4;
                run(
                    &self.vk,
                    rec,
                    &self.pipes.rows,
                    &[
                        Bind::all(&cs.expert_out),
                        Bind::range(cs.expert_idx.buffer(), sidx as u64, (n_rows as u64) * 4),
                        Bind::all(&cs.down_out),
                    ],
                    &push,
                    [n_vals.div_ceil(256).max(1), 1, 1],
                )?;
                cursor += uses.len();
            }
        }
        self.moe_chunk_finish(rec, hp, rows)
    }

    /// Computes the chunk MoE of layer `il` for the given routed ids, staging missing experts (overlapped with the
    /// resident/shared phase when the layer has both), and returns a fresh recorder holding the pending MoE commands
    /// (or an empty one after a staged submission was already waited for). Shared by `run_chunk` and
    /// `prefill_layer_major`.
    fn chunk_moe_layer(
        &mut self,
        il: usize,
        hp: &Hp4,
        rows: u32,
        ids_rows: &[Vec<usize>],
    ) -> Result<Recorder, VkError> {
        let used = hp.n_expert_used;
        let mut unique: Vec<usize> = Vec::new();
        let mut seen = vec![false; hp.n_expert];
        for row in ids_rows {
            for &id in row {
                if !seen[id] {
                    seen[id] = true;
                    unique.push(id);
                }
            }
        }
        let base = il * hp.n_expert;
        let mut hit_pairs = Vec::new();
        let mut miss_meta: Vec<(u32, u32, usize)> = Vec::new();
        let mut miss_ids: Vec<usize> = Vec::new();
        let mut split = None;
        if let Some(kinds) = self.indexed_expert_kinds(&self.w.layers[il].moe, hp) {
            let c = self.cache.borrow();
            for (t_row, ids) in ids_rows.iter().enumerate() {
                for (s, &id) in ids.iter().enumerate() {
                    let p = (t_row * used + s) as u32;
                    match c.slot_of[base + id] {
                        Some(gslot) => {
                            let addrs = c.slot_addresses(gslot).ok_or_else(|| {
                                VkError::new(format!(
                                    "slot {gslot} of layer {il} is outside the expert segments"
                                ))
                            })?;
                            hit_pairs.push(ChunkPair {
                                gslot,
                                p,
                                t: t_row as u32,
                                addrs,
                            });
                        }
                        None => miss_meta.push((t_row as u32, p, id)),
                    }
                }
            }
            for &id in &unique {
                if c.slot_of[base + id].is_none() {
                    miss_ids.push(id);
                }
            }
            if !hit_pairs.is_empty() && !miss_meta.is_empty() {
                split = Some(kinds);
            }
        }
        if let Some(kinds) = split {
            let use_batches = !self.host_cache.borrow().enabled() && miss_ids.len() >= 8;
            if use_batches {
                // Several staging batches: phase 0 runs while the host stages the first batch; each batch's
                // copies + compute are submitted on the same queue while the host stages the next batch into a
                // disjoint region of the staging buffer, so most of the missing-expert compute hides under the
                // host staging.
                {
                    let mut c = self.cache.borrow_mut();
                    let hit_unique = unique.len() - miss_ids.len();
                    c.hits += hit_unique as u64;
                    c.misses += miss_ids.len() as u64;
                    c.read_bytes += miss_ids.len() as u64 * self.w.layers[il].moe.geom.stored_total;
                }
                let per_expert: u64 = self.w.layers[il]
                    .moe
                    .geom
                    .mats
                    .iter()
                    .map(|m| m.per_expert)
                    .sum();
                self.vk
                    .reserve_upload_staging(miss_ids.len() as u64 * per_expert)?;
                let n_batches = if miss_ids.len() >= 24 { 3 } else { 2 };
                let per = miss_ids.len().div_ceil(n_batches);
                let batches: Vec<Vec<usize>> = miss_ids.chunks(per).map(|c| c.to_vec()).collect();
                let mut batch_of = vec![u8::MAX; hp.n_expert];
                for (bi, batch) in batches.iter().enumerate() {
                    for &id in batch {
                        batch_of[id] = bi as u8;
                    }
                }
                let mut meta_by_batch: Vec<Vec<(u32, u32, usize)>> =
                    vec![Vec::new(); batches.len()];
                for &(t_row, p, id) in &miss_meta {
                    meta_by_batch[batch_of[id] as usize].push((t_row, p, id));
                }
                let mut rec0 = self.vk.record()?;
                self.moe_chunk_shared(&mut rec0, il, hp, rows)?;
                self.moe_chunk_routed_subset(&mut rec0, hp, &mut hit_pairs, rows, kinds, 0)?;
                self.vk.finish(&rec0)?;
                let pending0 = match self.vk.start(&rec0) {
                    Ok(p) => p,
                    Err(e) => {
                        self.vk.free_recorder(rec0);
                        return Err(e);
                    }
                };
                let mut pending: Vec<(crate::Pending, Recorder)> = vec![(pending0, rec0)];
                let mut stage_off = 0u64;
                let outcome: Result<(), VkError> = (|| {
                    for (bi, batch) in batches.iter().enumerate() {
                        let mut rec_b = self.vk.record()?;
                        let next_off = match self.ensure_experts_into_at(
                            &mut rec_b, il, batch, &unique, false, stage_off,
                        ) {
                            Ok(v) => v,
                            Err(e) => {
                                self.vk.free_recorder(rec_b);
                                return Err(e);
                            }
                        };
                        stage_off = next_off;
                        let built: Result<Vec<ChunkPair>, VkError> = (|| {
                            let mut pairs = Vec::with_capacity(meta_by_batch[bi].len());
                            let c = self.cache.borrow();
                            for &(t_row, p, id) in &meta_by_batch[bi] {
                                let gslot = c.slot_of[base + id].ok_or_else(|| {
                                    VkError::new(format!(
                                        "expert {id} of layer {il} missing after staging"
                                    ))
                                })?;
                                let addrs = c.slot_addresses(gslot).ok_or_else(|| {
                                    VkError::new(format!(
                                        "slot {gslot} of layer {il} is outside the expert segments"
                                    ))
                                })?;
                                pairs.push(ChunkPair {
                                    gslot,
                                    p,
                                    t: t_row,
                                    addrs,
                                });
                            }
                            Ok(pairs)
                        })();
                        let mut pairs = match built {
                            Ok(v) => v,
                            Err(e) => {
                                self.vk.free_recorder(rec_b);
                                return Err(e);
                            }
                        };
                        if let Err(e) = self.moe_chunk_routed_subset(
                            &mut rec_b,
                            hp,
                            &mut pairs,
                            rows,
                            kinds,
                            3 + 3 * bi,
                        ) {
                            self.vk.free_recorder(rec_b);
                            return Err(e);
                        }
                        if bi + 1 == batches.len()
                            && let Err(e) = self.moe_chunk_finish(&mut rec_b, hp, rows)
                        {
                            self.vk.free_recorder(rec_b);
                            return Err(e);
                        }
                        if let Err(e) = self.vk.finish(&rec_b) {
                            self.vk.free_recorder(rec_b);
                            return Err(e);
                        }
                        match self.vk.start(&rec_b) {
                            Ok(p) => pending.push((p, rec_b)),
                            Err(e) => {
                                self.vk.free_recorder(rec_b);
                                return Err(e);
                            }
                        }
                    }
                    Ok(())
                })();
                let mut wait_err = None;
                for (p, r) in pending {
                    match self.vk.wait(p) {
                        Ok(()) => self.vk.free_recorder(r),
                        Err(e) => {
                            wait_err = Some(e);
                            break;
                        }
                    }
                }
                outcome?;
                if let Some(e) = wait_err {
                    return Err(e);
                }
                self.vk.record()
            } else {
                // Phase 0: shared expert and the already-resident routed pairs run while the host stages this
                // layer's missing experts (and records their copy commands) into the next recorder.
                let mut rec0 = self.vk.record()?;
                self.moe_chunk_shared(&mut rec0, il, hp, rows)?;
                self.moe_chunk_routed_subset(&mut rec0, hp, &mut hit_pairs, rows, kinds, 0)?;
                self.vk.finish(&rec0)?;
                let pending0 = match self.vk.start(&rec0) {
                    Ok(p) => p,
                    Err(e) => {
                        self.vk.free_recorder(rec0);
                        return Err(e);
                    }
                };
                let mut rec1 = match self.vk.record() {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = self.vk.wait(pending0);
                        self.vk.free_recorder(rec0);
                        return Err(e);
                    }
                };
                if let Err(e) = self.ensure_experts_into(&mut rec1, il, &unique, true) {
                    let _ = self.vk.wait(pending0);
                    self.vk.free_recorder(rec0);
                    self.vk.free_recorder(rec1);
                    return Err(e);
                }
                if let Err(e) = self.vk.wait(pending0) {
                    self.vk.free_recorder(rec0);
                    self.vk.free_recorder(rec1);
                    return Err(e);
                }
                self.vk.free_recorder(rec0);
                let built: Result<Vec<ChunkPair>, VkError> = (|| {
                    let mut miss_pairs = Vec::with_capacity(miss_meta.len());
                    let c = self.cache.borrow();
                    for (t_row, p, id) in miss_meta {
                        let gslot = c.slot_of[base + id].ok_or_else(|| {
                            VkError::new(format!("expert {id} of layer {il} missing after staging"))
                        })?;
                        let addrs = c.slot_addresses(gslot).ok_or_else(|| {
                            VkError::new(format!(
                                "slot {gslot} of layer {il} is outside the expert segments"
                            ))
                        })?;
                        miss_pairs.push(ChunkPair {
                            gslot,
                            p,
                            t: t_row,
                            addrs,
                        });
                    }
                    Ok(miss_pairs)
                })();
                let mut miss_pairs = match built {
                    Ok(v) => v,
                    Err(e) => {
                        self.vk.free_recorder(rec1);
                        return Err(e);
                    }
                };
                if let Err(e) = self
                    .moe_chunk_routed_subset(&mut rec1, hp, &mut miss_pairs, rows, kinds, 3)
                    .and_then(|()| self.moe_chunk_finish(&mut rec1, hp, rows))
                {
                    self.vk.free_recorder(rec1);
                    return Err(e);
                }
                if let Err(e) = self.vk.finish(&rec1).and_then(|()| self.vk.submit(&rec1)) {
                    self.vk.free_recorder(rec1);
                    return Err(e);
                }
                self.vk.free_recorder(rec1);
                self.vk.record()
            }
        } else {
            let mut rec = self.vk.record()?;
            self.ensure_experts_into(&mut rec, il, &unique, true)?;
            self.moe_chunk(&mut rec, il, hp, ids_rows, rows)?;
            Ok(rec)
        }
    }

    /// Reads the routed expert ids of one chunk or layer-major subchunk from the mapped route readback buffer.
    fn read_chunk_routes(&self, t: usize, hp: &Hp4) -> Result<Vec<Vec<usize>>, VkError> {
        let bytes = t * hp.n_expert_used * 4;
        let raw = self.csc.route_ids.read(0, bytes)?;
        let vals = raw.as_chunks::<4>().0;
        let mut ids_rows = Vec::with_capacity(t);
        for r in 0..t {
            let row: Vec<usize> = vals[r * hp.n_expert_used..(r + 1) * hp.n_expert_used]
                .iter()
                .map(|c| u32::from_le_bytes(*c) as usize)
                .collect();
            ids_rows.push(row);
        }
        Ok(ids_rows)
    }

    /// Layer-major prefill of up to a macro-chunk of tokens (larger than [`Self::chunk`]): for each layer all token
    /// subchunks run before the next layer, so an expert selected anywhere in the macro-chunk is staged once (the LRU
    /// keeps the current layer's experts across its subchunks) instead of once per chunk. The residual stream for all
    /// tokens lives in a temporary global buffer (up to 384 MiB), copied into and out of `csc.res` per subchunk.
    fn prefill_layer_major(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<LogitsAndResidual, VkError> {
        let hp = self.cpu.hp.clone();
        let t = tokens.len();
        if t == 0 || t > self.max_ctx || self.pos as usize + t > self.max_ctx {
            return Err(VkError::new(format!(
                "a layer-major macro-chunk holds 1..={} tokens fitting the context, not {t}",
                self.max_ctx
            )));
        }
        if let Some(&tok) = tokens.iter().find(|&&x| x as usize >= hp.n_vocab) {
            return Err(VkError::new(format!("token {tok} out of vocabulary")));
        }
        let base_pos = self.pos;
        let (e, hc, he, rank, eps) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank, hp.eps);
        let rows_total = t as u32;
        self.set_pin_high(false, true);
        use rayon::prelude::*;
        let rows_emb: Vec<Result<Vec<f32>, VkError>> = tokens
            .par_iter()
            .map(|&tok| embedding_row(self.set, "token_embd.weight", tok as usize, e))
            .collect();
        let mut res = Vec::with_capacity(t * he);
        for row in rows_emb {
            let row = row?;
            for _ in 0..hc {
                res.extend_from_slice(&row);
            }
        }
        let res_all = self.vk.buffer((t * he * 4) as u64)?;
        self.vk.upload(&res_all, &f32s(&res))?;
        let mut prev_local = self.prev.clone();
        let ple_all = if let Some(ph) = &hp.ple {
            let mut windows = Vec::with_capacity(t);
            for &tok in tokens {
                windows.push((tok, prev_local.clone()));
                prev_local.push(i64::from(tok));
                let keep = ph.ngram.saturating_sub(1);
                if prev_local.len() > keep {
                    let drop = prev_local.len() - keep;
                    prev_local.drain(..drop);
                }
            }
            let embs: Vec<Result<Vec<f32>, VkError>> = windows
                .par_iter()
                .map(|&(tok, ref prev)| {
                    let dummy = SeqState4 {
                        pos: 0,
                        layers: Vec::new(),
                        ple_hist: Vec::new(),
                        prev: prev.clone(),
                    };
                    self.cpu
                        .ple_embedding_for(&dummy, tok)
                        .ok_or_else(|| VkError::new("the PLE embedding is missing".into()))
                })
                .collect();
            let mut ple_flat = Vec::with_capacity(t * e);
            for emb in embs {
                ple_flat.extend_from_slice(&emb?);
            }
            Some(ple_flat)
        } else {
            prev_local.clear();
            None
        };
        let secs = self.cpu.rope_sections();
        let cs_len = hp.n_rot.max(1);
        let mut cs_all = vec![0f32; t * cs_len];
        for i in 0..t {
            let cs = rope_pairs(hp.n_rot, base_pos + i as u32, hp.rope_base, secs.as_ref());
            let n = cs.len().min(cs_len);
            cs_all[i * cs_len..i * cs_len + n].copy_from_slice(&cs[..n]);
        }
        let sub_cap = self.chunk.max(1);
        {
            // Prefetching loads a whole layer's experts into slots; keep that many slots unpinned in each size class so
            // the hottest profile/adapted experts survive the layer scan and are still resident when decode starts.
            let limits: Vec<usize> = {
                let c = self.cache.borrow();
                c.class_slots
                    .iter()
                    .map(|&slots| slots.saturating_sub(hp.n_expert))
                    .collect()
            };
            *self.pin_limit.borrow_mut() = limits;
        }
        let use_prefetch = self.can_prefetch_experts(&hp);
        if use_prefetch {
            let max_stage = (0..hp.n_layer)
                .map(|il| {
                    let (total, _) = self.expert_stage_layout(il);
                    total.saturating_mul(self.w.layers[il].moe.expert.nexp as u64)
                })
                .max()
                .unwrap_or(0);
            self.vk.reserve_upload_staging(max_stage)?;
        }
        let n_sub = t.div_ceil(sub_cap);
        let mut prefetch_windows: Vec<(usize, bool)> = Vec::new();
        for si in 1..n_sub {
            let rows_here = t.saturating_sub(si * sub_cap).min(sub_cap);
            if rows_here * 2 >= sub_cap {
                prefetch_windows.push((si, false));
                prefetch_windows.push((si, true));
            }
        }
        if prefetch_windows.is_empty() && n_sub > 1 {
            prefetch_windows.push((1, false));
            prefetch_windows.push((1, true));
        }
        let n_prefetch_pieces = prefetch_windows.len().max(1);
        for il in 0..hp.n_layer {
            let qsa_ratio = match &self.w.layers[il].mixer {
                MixerW::Attn { qsa: Some(q), .. } => Some(q.ratio),
                _ => None,
            };
            let has_ple = self.w.layers[il].ple.is_some();
            let mut off = 0usize;
            let mut sub_idx = 0usize;
            let mut prefetch_win = 0usize;
            let has_next_layer = use_prefetch && il + 1 < hp.n_layer;
            let nexp_next = if has_next_layer {
                self.w.layers[il + 1].moe.expert.nexp
            } else {
                0
            };
            while off < t {
                let rows = (t - off).min(sub_cap);
                let rows_u = rows as u32;
                let sub_pos = base_pos + off as u32;
                let row_floats = rows * he;
                let row_bytes = (row_floats * 4) as u64;
                let res_off = (off * he * 4) as u64;
                let cs_bytes = f32s(&cs_all[off * cs_len..(off + rows) * cs_len]);
                let ple_bytes = ple_all
                    .as_ref()
                    .filter(|_| has_ple)
                    .map(|p| f32s(&p[off * e..(off + rows) * e]));
                let key_bytes = qsa_ratio.map(|ratio| {
                    let mut layer_cs = vec![0f32; rows * cs_len];
                    for i in 0..rows {
                        let pos_t = sub_pos + i as u32;
                        let cells = pos_t + 1;
                        if cells.is_multiple_of(ratio as u32) {
                            let first = cells - ratio as u32;
                            let cs = rope_pairs(hp.n_rot, first, hp.rope_base, None);
                            let at = i * cs_len;
                            let n = cs.len().min(cs_len);
                            layer_cs[at..at + n].copy_from_slice(&cs[..n]);
                        }
                    }
                    f32s(&layer_cs)
                });
                let mut parts: Vec<(&Buffer, u64, &[u8])> =
                    vec![(&self.csc.cs, 0u64, cs_bytes.as_slice())];
                if let Some(b) = &ple_bytes {
                    parts.push((&self.csc.ple_emb, 0, b.as_slice()));
                }
                let layer_off = (il * rows * cs_len * 4) as u64;
                if let Some(b) = &key_bytes {
                    parts.push((&self.csc.qsa_q_cs, 0, cs_bytes.as_slice()));
                    parts.push((&self.csc.qsa_key_cs, layer_off, b.as_slice()));
                }
                if use_prefetch {
                    self.vk.upload_many_separate(&parts)?;
                } else {
                    self.vk.upload_many(&parts)?;
                }
                let mut rec = self.vk.record()?;
                self.vk.copy_range(
                    &mut rec,
                    Bind::range(&res_all, res_off, row_bytes),
                    Bind::range(&self.csc.res, 0, row_bytes),
                    row_bytes,
                );
                self.vk.barrier(&mut rec);
                if il == 0
                    && let (Some(ph), Some(l)) = (&hp.ple, self.w.layers.first())
                    && ph.layer == 0
                    && let Some(p) = &l.ple
                {
                    self.ple_apply_rows(&mut rec, p, e, hc, he, eps, rows_u)?;
                }
                self.layer_chunk_prefix(&mut rec, il, &hp, sub_pos, rows_u)?;
                self.vk.finish(&rec)?;
                let stage_layer0 = use_prefetch && il == 0 && sub_idx == 0;
                let prefetch_prefix_piece = has_next_layer
                    && prefetch_win < prefetch_windows.len()
                    && prefetch_windows[prefetch_win] == (sub_idx, false);
                if stage_layer0 || prefetch_prefix_piece {
                    let piece = if prefetch_prefix_piece {
                        let p = prefetch_win;
                        prefetch_win += 1;
                        Some(p)
                    } else {
                        None
                    };
                    let pending = match self.vk.start(&rec) {
                        Ok(p) => p,
                        Err(e) => {
                            self.vk.free_recorder(rec);
                            return Err(e);
                        }
                    };
                    let stage_res = if let Some(piece) = piece {
                        let start = nexp_next * piece / n_prefetch_pieces;
                        let end = nexp_next * (piece + 1) / n_prefetch_pieces;
                        self.stage_layer_experts_range(il + 1, start, end)
                    } else {
                        let nexp0 = self.w.layers[0].moe.expert.nexp;
                        self.stage_layer_experts_range(0, 0, nexp0)
                    };
                    let wait_res = self.vk.wait(pending);
                    self.vk.free_recorder(rec);
                    stage_res?;
                    wait_res?;
                } else {
                    self.vk.submit(&rec)?;
                    self.vk.free_recorder(rec);
                }
                let ids_rows = self.read_chunk_routes(rows, &hp)?;
                let mut rec = if use_prefetch {
                    // Subchunk 0 loads the whole layer (the prefetched staging is visible from every prefetch
                    // window); later subchunks reuse the resident experts directly, skipping chunk_moe_layer's
                    // pair scan and per-pair address lookups.
                    let mut r = self.vk.record()?;
                    if sub_idx == 0 {
                        let nexp_il = self.w.layers[il].moe.expert.nexp;
                        let all_ids: Vec<usize> = (0..nexp_il).collect();
                        if let Err(e) =
                            self.ensure_experts_prestaged_into(&mut r, il, &all_ids, true)
                        {
                            self.vk.free_recorder(r);
                            return Err(e);
                        }
                    }
                    if let Err(e) = self.moe_chunk(&mut r, il, &hp, &ids_rows, rows_u) {
                        self.vk.free_recorder(r);
                        return Err(e);
                    }
                    r
                } else {
                    self.chunk_moe_layer(il, &hp, rows_u, &ids_rows)?
                };
                self.vk.barrier(&mut rec);
                self.vk.copy_range(
                    &mut rec,
                    Bind::range(&self.csc.res, 0, row_bytes),
                    Bind::range(&res_all, res_off, row_bytes),
                    row_bytes,
                );
                self.vk.barrier(&mut rec);
                self.vk.finish(&rec)?;
                let prefetch_moe_piece = has_next_layer
                    && prefetch_win < prefetch_windows.len()
                    && prefetch_windows[prefetch_win] == (sub_idx, true);
                if prefetch_moe_piece {
                    let piece = prefetch_win;
                    prefetch_win += 1;
                    let start = nexp_next * piece / n_prefetch_pieces;
                    let end = nexp_next * (piece + 1) / n_prefetch_pieces;
                    let pending = match self.vk.start(&rec) {
                        Ok(p) => p,
                        Err(e) => {
                            self.vk.free_recorder(rec);
                            return Err(e);
                        }
                    };
                    let stage_res = self.stage_layer_experts_range(il + 1, start, end);
                    let wait_res = self.vk.wait(pending);
                    self.vk.free_recorder(rec);
                    stage_res?;
                    wait_res?;
                } else {
                    self.vk.submit(&rec)?;
                    self.vk.free_recorder(rec);
                }
                sub_idx += 1;
                off += rows;
            }
            if has_next_layer && prefetch_win != prefetch_windows.len() {
                return Err(VkError::new(
                    "expert prefetch windows were not all consumed".into(),
                ));
            }
        }
        self.pos += rows_total;
        if hp.ple.is_some() {
            self.prev = prev_local;
        } else {
            self.prev.clear();
        }
        let logits = if want_logits {
            let mut rec = self.vk.record()?;
            let off = ((t - 1) * he * 4) as u64;
            let bytes = (he * 4) as u64;
            self.vk.copy_range(
                &mut rec,
                Bind::range(&res_all, off, bytes),
                Bind::all(&self.sc.res),
                bytes,
            );
            self.vk.barrier(&mut rec);
            let inv = 1.0f32 / hc as f32;
            self.hc_norm_read(
                &mut rec,
                &self.w.head.norm,
                &self.w.head.down,
                &self.w.head.up,
                None,
                e,
                hc,
                he,
                rank,
                eps,
                inv,
                None,
                false,
                None,
                None,
            )?;
            self.mv(
                &mut rec,
                &self.w.output,
                &self.sc.cur,
                Bind::all(&self.sc.logits),
            )?;
            self.vk.finish(&rec)?;
            self.vk.submit(&rec)?;
            self.vk.free_recorder(rec);
            let raw = self
                .vk
                .download_many(&[(&self.sc.logits, (hp.n_vocab * 4) as u64)])?
                .into_iter()
                .next()
                .unwrap_or_default();
            Some(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
            )
        } else {
            None
        };
        Ok((logits, None))
    }

    fn run_chunk(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        want_residual: bool,
    ) -> Result<LogitsAndResidual, VkError> {
        let hp = self.cpu.hp.clone();
        let t = tokens.len();
        if t == 0 || t > self.chunk {
            return Err(VkError::new(format!(
                "a chunk holds 1..={} tokens, not {t}",
                self.chunk
            )));
        }
        if let Some(&tok) = tokens.iter().find(|&&x| x as usize >= hp.n_vocab) {
            return Err(VkError::new(format!("token {tok} out of vocabulary")));
        }
        if self.pos as usize + t > self.max_ctx {
            return Err(VkError::new(format!(
                "{} + {} tokens leave the cache of {} cells",
                self.pos, t, self.max_ctx
            )));
        }
        let base_pos = self.pos;
        let (e, hc, he, rank, eps) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank, hp.eps);
        let rows = t as u32;
        self.set_pin_high(rows >= 64, false);
        use rayon::prelude::*;
        let rows_emb: Vec<Result<Vec<f32>, VkError>> = tokens
            .par_iter()
            .map(|&tok| embedding_row(self.set, "token_embd.weight", tok as usize, e))
            .collect();
        let mut res = Vec::with_capacity(t * he);
        for row in rows_emb {
            let row = row?;
            for _ in 0..hc {
                res.extend_from_slice(&row);
            }
        }
        self.vk.upload(&self.csc.res, &f32s(&res))?;
        let mut prev_local = self.prev.clone();
        if let Some(ph) = &hp.ple {
            let mut windows = Vec::with_capacity(t);
            for &tok in tokens {
                windows.push((tok, prev_local.clone()));
                prev_local.push(i64::from(tok));
                let keep = ph.ngram.saturating_sub(1);
                if prev_local.len() > keep {
                    let drop = prev_local.len() - keep;
                    prev_local.drain(..drop);
                }
            }
            let embs: Vec<Result<Vec<f32>, VkError>> = windows
                .par_iter()
                .map(|&(tok, ref prev)| {
                    let dummy = SeqState4 {
                        pos: 0,
                        layers: Vec::new(),
                        ple_hist: Vec::new(),
                        prev: prev.clone(),
                    };
                    self.cpu
                        .ple_embedding_for(&dummy, tok)
                        .ok_or_else(|| VkError::new("the PLE embedding is missing".into()))
                })
                .collect();
            let mut ple_flat = Vec::with_capacity(t * e);
            for emb in embs {
                ple_flat.extend_from_slice(&emb?);
            }
            self.vk.upload(&self.csc.ple_emb, &f32s(&ple_flat))?;
        } else {
            prev_local.clear();
        }
        let secs = self.cpu.rope_sections();
        let mut cs_all = Vec::with_capacity(t * hp.n_rot);
        for i in 0..t {
            cs_all.extend_from_slice(&rope_pairs(
                hp.n_rot,
                base_pos + i as u32,
                hp.rope_base,
                secs.as_ref(),
            ));
        }
        self.vk.upload(&self.csc.cs, &f32s(&cs_all))?;
        if hp.index.is_some() {
            let cs_len = hp.n_rot.max(1);
            let mut key_cs = vec![0f32; hp.n_layer * t * cs_len];
            let mut q_cs = vec![0f32; t * cs_len];
            q_cs.par_chunks_mut(cs_len)
                .enumerate()
                .for_each(|(i, out)| {
                    let cs = rope_pairs(hp.n_rot, base_pos + i as u32, hp.rope_base, secs.as_ref());
                    let n = cs.len().min(cs_len);
                    out[..n].copy_from_slice(&cs[..n]);
                });
            let ratios: Vec<usize> = self
                .w
                .layers
                .iter()
                .map(|l| match &l.mixer {
                    MixerW::Attn { qsa: Some(q), .. } => q.ratio,
                    _ => 0,
                })
                .collect();
            key_cs
                .par_chunks_mut(t * cs_len)
                .zip(ratios.par_iter())
                .for_each(|(layer_cs, &ratio)| {
                    if ratio == 0 {
                        return;
                    }
                    for i in 0..t {
                        let pos_t = base_pos + i as u32;
                        let cells = pos_t + 1;
                        if cells.is_multiple_of(ratio as u32) {
                            let first = cells - ratio as u32;
                            let cs = rope_pairs(hp.n_rot, first, hp.rope_base, None);
                            let at = i * cs_len;
                            let n = cs.len().min(cs_len);
                            layer_cs[at..at + n].copy_from_slice(&cs[..n]);
                        }
                    }
                });
            self.vk.upload(&self.csc.qsa_key_cs, &f32s(&key_cs))?;
            self.vk.upload(&self.csc.qsa_q_cs, &f32s(&q_cs))?;
        }
        let mut rec = self.vk.record()?;
        if let (Some(ph), Some(l)) = (&hp.ple, self.w.layers.first())
            && ph.layer == 0
            && let Some(p) = &l.ple
        {
            self.ple_apply_rows(&mut rec, p, e, hc, he, eps, rows)?;
        }
        for il in 0..hp.n_layer {
            self.layer_chunk_prefix(&mut rec, il, &hp, base_pos, rows)?;
            self.vk.finish(&rec)?;
            self.vk.submit(&rec)?;
            self.vk.free_recorder(rec);
            let ids_rows = self.read_chunk_routes(t, &hp)?;
            rec = self.chunk_moe_layer(il, &hp, rows, &ids_rows)?;
        }
        if want_logits {
            let off = ((t - 1) * he * 4) as u64;
            let bytes = (he * 4) as u64;
            self.vk.copy_range(
                &mut rec,
                Bind::range(&self.csc.res, off, bytes),
                Bind::all(&self.sc.res),
                bytes,
            );
            self.vk.barrier(&mut rec);
            let inv = 1.0f32 / hc as f32;
            self.hc_norm_read(
                &mut rec,
                &self.w.head.norm,
                &self.w.head.down,
                &self.w.head.up,
                None,
                e,
                hc,
                he,
                rank,
                eps,
                inv,
                None,
                false,
                None,
                None,
            )?;
            self.mv(
                &mut rec,
                &self.w.output,
                &self.sc.cur,
                Bind::all(&self.sc.logits),
            )?;
        }
        self.vk.finish(&rec)?;
        self.vk.submit(&rec)?;
        self.vk.free_recorder(rec);
        let (logits, residual) = if want_logits || want_residual {
            let mut parts: Vec<(&Buffer, u64)> = Vec::new();
            if want_logits {
                parts.push((&self.sc.logits, (hp.n_vocab * 4) as u64));
            }
            if want_residual {
                parts.push((&self.csc.res, (t * he * 4) as u64));
            }
            let mut raw = self.vk.download_many(&parts)?.into_iter();
            let parse = |b: Vec<u8>| -> Vec<f32> {
                b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            };
            let logits = if want_logits {
                Some(parse(raw.next().unwrap_or_default()))
            } else {
                None
            };
            let residual = if want_residual {
                Some(parse(raw.next().unwrap_or_default()))
            } else {
                None
            };
            (logits, residual)
        } else {
            (None, None)
        };
        self.pos += rows;
        if hp.ple.is_some() {
            self.prev = prev_local;
        } else {
            self.prev.clear();
        }
        Ok((logits, residual))
    }

    /// Records layer `il`'s decode prefix into a fresh finished command buffer (starting with the barrier that
    /// publishes the previous expert submission). Used to record the next layer's prefix while the current one runs.
    fn record_prefix(
        &self,
        il: usize,
        hp: &Hp4,
        pos: u32,
        ple_emb: Option<&[f32]>,
    ) -> Result<Recorder, VkError> {
        let mut rec = self.vk.record()?;
        self.vk.barrier(&mut rec);
        if let Err(e) = self.layer_prefix(&mut rec, il, hp, pos, ple_emb) {
            self.vk.free_recorder(rec);
            return Err(e);
        }
        if let Err(e) = self.vk.finish(&rec) {
            self.vk.free_recorder(rec);
            return Err(e);
        }
        Ok(rec)
    }

    /// Whether the prefix of layer `next` can be recorded while the prefix of `in_flight` still executes: both may
    /// write the shared QSA key RoPE host buffer when recording, which a running prefix reads only if it has QSA.
    fn prefix_recording_can_overlap(&self, in_flight: usize, next: usize) -> bool {
        let uses_qsa =
            |li: usize| matches!(&self.w.layers[li].mixer, MixerW::Attn { qsa: Some(_), .. });
        !(uses_qsa(in_flight) && uses_qsa(next))
    }

    fn layer_prefix(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        pos: u32,
        ple_emb: Option<&[f32]>,
    ) -> Result<(), VkError> {
        let (e, hc, he, rank, eps) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank, hp.eps);
        let (nh, nkv, hd, n_rot) = (hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot);
        let inv = 1.0f32 / hc as f32;
        let l = &self.w.layers[il];
        let fused_hc = self.hc_fused_ok(l, hp);
        let ple_runs = il > 0 && l.ple.is_some() && ple_emb.is_some();
        if ple_runs {
            // PLE adds to the combined residual before the attention HC norm, so a PLE layer applies the previous
            // FFN combine standalone (with the raw inject projection) before PLE runs.
            self.hc_combine(rec, &self.sc.ffn, &self.sc.inject_f, e, hc, he, inv)?;
            if let (Some(p), Some(emb)) = (&l.ple, ple_emb) {
                self.ple_apply(rec, p, emb, e, hc, he, eps)?;
            }
        }
        let cur_q8 = fused_hc
            && e.is_multiple_of(64)
            && match &l.mixer {
                MixerW::Delta { qkv, .. } => {
                    let r = qkv.as_ref();
                    r.cols == e && r.kind == WKind::Q8_0
                }
                MixerW::Attn { q, .. } => {
                    let r = q.as_ref();
                    r.cols == e && r.kind == WKind::Q8_0
                }
            };
        self.hc_norm_read(
            rec,
            &l.hc_attn.norm,
            &l.hc_attn.down,
            &l.hc_attn.up,
            l.hc_attn.inject.as_ref().map(|m| (m, &self.sc.inject_a)),
            e,
            hc,
            he,
            rank,
            eps,
            inv,
            if fused_hc {
                Some((&self.sc.act_q2, &self.sc.act_d2))
            } else {
                None
            },
            fused_hc,
            if il > 0 && !ple_runs {
                Some((&self.sc.ffn, &self.sc.inject_f, fused_hc))
            } else {
                None
            },
            if il > 0 && !ple_runs && self.fuses_moe_combine(il - 1, hp) {
                Some(self.moe_combine_view(il - 1, hp))
            } else {
                None
            },
        )?;
        match &l.mixer {
            MixerW::Delta {
                qkv,
                gate,
                beta,
                alpha,
                conv_w,
                dt_bias,
                a_gain,
                norm,
                out,
                hist,
                state,
                ..
            } => {
                let qkv_r = qkv.as_ref();
                let pre = if cur_q8 {
                    Some(ActFmt::Q8_0)
                } else {
                    self.quantize_act(
                        rec,
                        &self.sc.cur,
                        qkv_r.cols,
                        qkv_r.kind,
                        &self.sc.act_q2,
                        &self.sc.act_d2,
                    )?
                };
                let gate_r = gate.as_ref();
                let beta_r = beta.as_ref();
                let alpha_r = alpha.as_ref();
                if pre == Some(ActFmt::Q8_0)
                    && [qkv_r, gate_r, beta_r, alpha_r]
                        .iter()
                        .all(|m| m.kind == WKind::Q8_0 && m.cols == qkv_r.cols)
                {
                    self.mv_ref_preq_pair(
                        rec,
                        &qkv_r,
                        Bind::all(&self.sc.qkv),
                        &gate_r,
                        Bind::all(&self.sc.z),
                        &self.sc.act_q2,
                        &self.sc.act_d2,
                        ActFmt::Q8_0,
                        false,
                    )?;
                    self.mv_ref_preq_pair(
                        rec,
                        &beta_r,
                        Bind::all(&self.sc.beta),
                        &alpha_r,
                        Bind::all(&self.sc.alpha),
                        &self.sc.act_q2,
                        &self.sc.act_d2,
                        ActFmt::Q8_0,
                        false,
                    )?;
                } else {
                    for (m, out) in [
                        (qkv_r, &self.sc.qkv),
                        (gate_r, &self.sc.z),
                        (beta_r, &self.sc.beta),
                        (alpha_r, &self.sc.alpha),
                    ] {
                        if let Some(fmt) = pre
                            && m.cols == qkv_r.cols
                            && act_fmt(m.kind) == Some(fmt)
                        {
                            self.mv_ref_preq(
                                rec,
                                &m,
                                Bind::all(out),
                                &self.sc.act_q2,
                                &self.sc.act_d2,
                                fmt,
                                false,
                            )?;
                        } else {
                            self.mv_ref(rec, &m, &self.sc.cur, Bind::all(out))?;
                        }
                    }
                }
                self.vk.barrier(rec);
                let nv = hp.linear.n_v_heads;
                let conv_dim = hp.linear.conv_dim();
                let value_dim = hp.linear.value_dim();
                let kernel = hp.linear.conv_kernel;
                let fast_gdn = self.cpu.hp.n_embd >= 1024 && nv > 0;
                if fast_gdn {
                    let mut push = Vec::new();
                    for w in [conv_dim as u32, kernel as u32, 1u32, 0u32] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.delta_conv,
                        &[
                            Bind::all(hist),
                            Bind::all(&self.sc.qkv),
                            Bind::all(conv_w),
                            Bind::all(&self.sc.conv_out),
                            Bind::all(&self.sc.zero),
                        ],
                        &push,
                        [(conv_dim as u32).div_ceil(64), 1, 1],
                    )?;
                    let mut push = Vec::new();
                    push.extend_from_slice(&(hp.linear.n_k_heads as u32).to_le_bytes());
                    push.extend_from_slice(&(nv as u32).to_le_bytes());
                    push.extend_from_slice(&1u32.to_le_bytes());
                    push.extend_from_slice(&eps.to_bits().to_le_bytes());
                    push.extend_from_slice(&0u32.to_le_bytes());
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.gdn_decode_fast,
                        &[
                            Bind::all(state),
                            Bind::all(&self.sc.conv_out),
                            Bind::all(&self.sc.beta),
                            Bind::all(&self.sc.alpha),
                            Bind::all(dt_bias),
                            Bind::all(a_gain),
                            Bind::all(&self.sc.delta_out),
                            Bind::all(&self.sc.zero),
                        ],
                        &push,
                        [nv as u32 * 2, 1, 1],
                    )?;
                } else {
                    let mut push = Vec::new();
                    push.extend_from_slice(&(nv as u32).to_le_bytes());
                    push.extend_from_slice(&1u32.to_le_bytes());
                    run_nb(
                        &self.vk,
                        rec,
                        &self.pipes.delta_gates,
                        &[
                            Bind::all(&self.sc.beta),
                            Bind::all(&self.sc.alpha),
                            Bind::all(dt_bias),
                            Bind::all(a_gain),
                            Bind::all(&self.sc.gb),
                        ],
                        &push,
                        [(nv as u32).div_ceil(64), 1, 1],
                    )?;
                    let mut push = Vec::new();
                    for w in [conv_dim as u32, kernel as u32, 1u32, 0u32] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.delta_conv,
                        &[
                            Bind::all(hist),
                            Bind::all(&self.sc.qkv),
                            Bind::all(conv_w),
                            Bind::all(&self.sc.conv_out),
                            Bind::all(&self.sc.zero),
                        ],
                        &push,
                        [(conv_dim as u32).div_ceil(64), 1, 1],
                    )?;
                    let mut push = Vec::new();
                    push.extend_from_slice(&(hp.linear.n_k_heads as u32).to_le_bytes());
                    push.extend_from_slice(&(nv as u32).to_le_bytes());
                    push.extend_from_slice(&1u32.to_le_bytes());
                    push.extend_from_slice(&eps.to_bits().to_le_bytes());
                    push.extend_from_slice(&0u32.to_le_bytes());
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.gdn,
                        &[
                            Bind::all(state),
                            Bind::all(&self.sc.conv_out),
                            Bind::all(&self.sc.gb),
                            Bind::all(&self.sc.delta_out),
                            Bind::all(&self.sc.zero),
                        ],
                        &push,
                        [nv as u32, 1, 1],
                    )?;
                }
                let mut push = Vec::new();
                push.extend_from_slice(&0u32.to_le_bytes());
                push.extend_from_slice(&eps.to_bits().to_le_bytes());
                let out_ref = out.as_ref();
                if self.cpu.hp.n_embd >= 1024
                    && out_ref.kind == WKind::Q8_0
                    && out_ref.cols == value_dim
                    && value_dim.is_multiple_of(32)
                    && nv * hp.linear.head_dim == value_dim
                {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.delta_head_gate_q8,
                        &[
                            Bind::all(&self.sc.delta_out),
                            Bind::all(&self.sc.z),
                            Bind::all(norm),
                            Bind::all(&self.sc.normed),
                            Bind::all(&self.sc.act_q2),
                            Bind::all(&self.sc.act_d2),
                        ],
                        &push,
                        [nv as u32, 1, 1],
                    )?;
                    self.mv_ref_preq(
                        rec,
                        &out_ref,
                        Bind::all(&self.sc.mixed),
                        &self.sc.act_q2,
                        &self.sc.act_d2,
                        ActFmt::Q8_0,
                        true,
                    )?;
                } else {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.delta_head_gate,
                        &[
                            Bind::all(&self.sc.delta_out),
                            Bind::all(&self.sc.z),
                            Bind::all(norm),
                            Bind::all(&self.sc.normed),
                        ],
                        &push,
                        [nv as u32, 1, 1],
                    )?;
                    self.mv(rec, out, &self.sc.normed, Bind::all(&self.sc.mixed))?;
                }
            }
            MixerW::Attn {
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
                qsa,
            } => {
                let sparse = match qsa {
                    Some(qw) => self.qsa_step(rec, qw, &self.sc.cur, pos, hp)?,
                    None => false,
                };
                let q_r = q.as_ref();
                let pre = if cur_q8 {
                    Some(ActFmt::Q8_0)
                } else {
                    self.quantize_act(
                        rec,
                        &self.sc.cur,
                        q_r.cols,
                        q_r.kind,
                        &self.sc.act_q2,
                        &self.sc.act_d2,
                    )?
                };
                let k_r = k.as_ref();
                let v_r = v.as_ref();
                if pre == Some(ActFmt::Q8_0)
                    && q_r.kind == WKind::Q8_0
                    && k_r.kind == WKind::Q8_0
                    && v_r.kind == WKind::Q8_0
                    && k_r.cols == q_r.cols
                    && v_r.cols == q_r.cols
                {
                    self.mv_ref_preq(
                        rec,
                        &q_r,
                        Bind::all(&self.sc.qfull),
                        &self.sc.act_q2,
                        &self.sc.act_d2,
                        ActFmt::Q8_0,
                        false,
                    )?;
                    self.mv_ref_preq_pair(
                        rec,
                        &k_r,
                        Bind::all(&self.sc.kraw),
                        &v_r,
                        Bind::all(&self.sc.vraw),
                        &self.sc.act_q2,
                        &self.sc.act_d2,
                        ActFmt::Q8_0,
                        false,
                    )?;
                } else {
                    for (m, out) in [
                        (q_r, &self.sc.qfull),
                        (k_r, &self.sc.kraw),
                        (v_r, &self.sc.vraw),
                    ] {
                        if let Some(fmt) = pre
                            && m.cols == q_r.cols
                            && act_fmt(m.kind) == Some(fmt)
                        {
                            self.mv_ref_preq(
                                rec,
                                &m,
                                Bind::all(out),
                                &self.sc.act_q2,
                                &self.sc.act_d2,
                                fmt,
                                false,
                            )?;
                        } else {
                            self.mv_ref(rec, &m, &self.sc.cur, Bind::all(out))?;
                        }
                    }
                }
                self.vk.barrier(rec);
                let mut push = Vec::new();
                for w in [nh as u32, hd as u32, 1u32] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                let qhd = (nh * hd) as u32;
                run(
                    &self.vk,
                    rec,
                    &self.pipes.attn_split,
                    &[
                        Bind::all(&self.sc.qfull),
                        Bind::all(&self.sc.qraw),
                        Bind::all(&self.sc.gate_attn),
                    ],
                    &push,
                    [qhd.div_ceil(64).max(1), 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [hd as u32, nh as u32, eps.to_bits()] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run_nb(
                    &self.vk,
                    rec,
                    &self.pipes.rmsnorm,
                    &[
                        Bind::all(&self.sc.qraw),
                        Bind::all(q_norm),
                        Bind::all(&self.sc.qn),
                    ],
                    &push,
                    [nh as u32, 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [hd as u32, nkv as u32, eps.to_bits()] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    rec,
                    &self.pipes.rmsnorm,
                    &[
                        Bind::all(&self.sc.kraw),
                        Bind::all(k_norm),
                        Bind::all(&self.sc.kn),
                    ],
                    &push,
                    [nkv as u32, 1, 1],
                )?;
                let kvdim = nkv * hd;
                let mut push = Vec::new();
                for w in [nh as u32, hd as u32, n_rot as u32, 0u32, 0u32, 1u32] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                let quant = matches!(self.kv, KvKind::Int8 | KvKind::Q4 | KvKind::K8V4);
                run_nb(
                    &self.vk,
                    rec,
                    &self.pipes.rope,
                    &[
                        Bind::all(&self.sc.qn),
                        Bind::all(&self.sc.cs),
                        Bind::all(&self.sc.qrot),
                    ],
                    &push,
                    [qhd.div_ceil(64).max(1), 1, 1],
                )?;
                if quant {
                    let mut push = Vec::new();
                    for w in [
                        nkv as u32,
                        hd as u32,
                        n_rot as u32,
                        kvdim as u32,
                        0u32,
                        1u32,
                    ] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.rope,
                        &[
                            Bind::all(&self.sc.kn),
                            Bind::all(&self.sc.cs),
                            Bind::all(&self.sc.kraw),
                        ],
                        &push,
                        [(kvdim as u32).div_ceil(64).max(1), 1, 1],
                    )?;
                    let k_store = if self.kv == KvKind::Q4 {
                        &self.pipes.kv_store_q4
                    } else {
                        &self.pipes.kv_store_i8
                    };
                    let v_store = if self.kv == KvKind::Int8 {
                        &self.pipes.kv_store_i8
                    } else {
                        &self.pipes.kv_store_q4
                    };
                    let mut push = Vec::new();
                    for w in [nkv as u32, hd as u32, pos, 0u32] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    let ksb = ks
                        .as_ref()
                        .ok_or_else(|| VkError::new("missing KV key scales".into()))?;
                    let vsb = vs
                        .as_ref()
                        .ok_or_else(|| VkError::new("missing KV value scales".into()))?;
                    run_nb(
                        &self.vk,
                        rec,
                        k_store,
                        &[Bind::all(&self.sc.kraw), Bind::all(kc), Bind::all(ksb)],
                        &push,
                        [nkv as u32, 1, 1],
                    )?;
                    run(
                        &self.vk,
                        rec,
                        v_store,
                        &[Bind::all(&self.sc.vraw), Bind::all(vc), Bind::all(vsb)],
                        &push,
                        [nkv as u32, 1, 1],
                    )?;
                } else {
                    let mut push = Vec::new();
                    for w in [nkv as u32, hd as u32, n_rot as u32, kvdim as u32, pos, 1u32] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    let rope_k = if self.kv == KvKind::F16 {
                        &self.pipes.rope_f16
                    } else {
                        &self.pipes.rope
                    };
                    run_nb(
                        &self.vk,
                        rec,
                        rope_k,
                        &[
                            Bind::all(&self.sc.kn),
                            Bind::all(&self.sc.cs),
                            Bind::all(kc),
                        ],
                        &push,
                        [(kvdim as u32).div_ceil(64).max(1), 1, 1],
                    )?;
                    let mut push = Vec::new();
                    for w in [kvdim as u32, kvdim as u32, pos] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    let copy_v = if self.kv == KvKind::F16 {
                        &self.pipes.copy_rows_f16
                    } else {
                        &self.pipes.copy_rows
                    };
                    run(
                        &self.vk,
                        rec,
                        copy_v,
                        &[Bind::all(&self.sc.vraw), Bind::all(vc)],
                        &push,
                        [(kvdim as u32).div_ceil(256).max(1), 1, 1],
                    )?;
                }
                let scale = 1.0f32 / (hd as f32).sqrt();
                let k_kind = u32::from(self.kv == KvKind::Q4);
                let v_kind = u32::from(self.kv != KvKind::Int8);
                if sparse && let Some(qw) = qsa {
                    let n_sel = (qw.top_k + qw.ratio - 1) as u32;
                    let gqa_quant = self.kv != KvKind::F32
                        && hd == 256
                        && nh == nkv * 8
                        && self.cpu.hp.n_embd >= 1024
                        && n_sel >= 1024;
                    if gqa_quant {
                        let splits = n_sel.div_ceil(32).clamp(2, 64);
                        let (qk, qv) = if quant {
                            (k_kind, v_kind)
                        } else {
                            (2u32, 2u32)
                        };
                        let mut p = Vec::new();
                        for w in [nh as u32, nkv as u32, hd as u32, self.max_ctx as u32, n_sel] {
                            p.extend_from_slice(&w.to_le_bytes());
                        }
                        p.extend_from_slice(&scale.to_le_bytes());
                        p.extend_from_slice(&splits.to_le_bytes());
                        p.extend_from_slice(&0u32.to_le_bytes());
                        p.extend_from_slice(&qk.to_le_bytes());
                        p.extend_from_slice(&qv.to_le_bytes());
                        let zero = &self.sc.zero;
                        let ksb = if quant {
                            ks.as_ref()
                                .ok_or_else(|| VkError::new("missing KV key scales".into()))?
                        } else {
                            zero
                        };
                        let vsb = if quant {
                            vs.as_ref()
                                .ok_or_else(|| VkError::new("missing KV value scales".into()))?
                        } else {
                            zero
                        };
                        run(
                            &self.vk,
                            rec,
                            &self.pipes.attention_quant_cells_gqa_part,
                            &[
                                Bind::all(&self.sc.qrot),
                                Bind::all(kc),
                                Bind::all(vc),
                                Bind::all(&self.sc.scores),
                                Bind::all(&self.sc.attn_part),
                                Bind::all(&qw.cells),
                                Bind::all(ksb),
                                Bind::all(vsb),
                            ],
                            &p,
                            [nkv as u32, splits, 1],
                        )?;
                        let mut mp = Vec::new();
                        for w in [nh as u32, hd as u32, splits, 0u32] {
                            mp.extend_from_slice(&w.to_le_bytes());
                        }
                        run(
                            &self.vk,
                            rec,
                            &self.pipes.attention_merge,
                            &[Bind::all(&self.sc.attn_part), Bind::all(&self.sc.attn)],
                            &mp,
                            [nh as u32, 1, 1],
                        )?;
                    } else if quant {
                        let mut push = Vec::new();
                        for w in [nh as u32, nkv as u32, hd as u32, self.max_ctx as u32, n_sel] {
                            push.extend_from_slice(&w.to_le_bytes());
                        }
                        push.extend_from_slice(&scale.to_le_bytes());
                        for w in [k_kind, v_kind] {
                            push.extend_from_slice(&w.to_le_bytes());
                        }
                        let ksb = ks
                            .as_ref()
                            .ok_or_else(|| VkError::new("missing KV key scales".into()))?;
                        let vsb = vs
                            .as_ref()
                            .ok_or_else(|| VkError::new("missing KV value scales".into()))?;
                        run(
                            &self.vk,
                            rec,
                            &self.pipes.attention_quant_cells,
                            &[
                                Bind::all(&self.sc.qrot),
                                Bind::all(kc),
                                Bind::all(vc),
                                Bind::all(&self.sc.scores),
                                Bind::all(&self.sc.attn),
                                Bind::all(&qw.cells),
                                Bind::all(ksb),
                                Bind::all(vsb),
                            ],
                            &push,
                            [nh as u32, 1, 1],
                        )?;
                    } else {
                        let mut push = Vec::new();
                        for w in [nh as u32, nkv as u32, hd as u32, self.max_ctx as u32, n_sel] {
                            push.extend_from_slice(&w.to_le_bytes());
                        }
                        push.extend_from_slice(&scale.to_le_bytes());
                        let gqa_ok = self.kv == KvKind::F32
                            && hd == 256
                            && nh == nkv * 8
                            && self.cpu.hp.n_embd >= 1024;
                        let splits = if self.kv == KvKind::F32 {
                            if gqa_ok && n_sel >= 1024 {
                                n_sel.div_ceil(64).clamp(2, 32)
                            } else {
                                attn_splits(n_sel)
                            }
                        } else {
                            0
                        };
                        if splits > 0 {
                            let mut cp = Vec::new();
                            for w in [nh as u32, nkv as u32, hd as u32, self.max_ctx as u32] {
                                cp.extend_from_slice(&w.to_le_bytes());
                            }
                            for w in [n_sel, scale.to_bits(), splits, 0u32] {
                                cp.extend_from_slice(&w.to_le_bytes());
                            }
                            let (part_pipe, part_grid) = if gqa_ok && n_sel >= 1024 {
                                (
                                    &self.pipes.attention_cells_gqa_part,
                                    [nkv as u32, splits, 1],
                                )
                            } else {
                                (&self.pipes.attention_cells_part, [nh as u32, splits, 1])
                            };
                            run(
                                &self.vk,
                                rec,
                                part_pipe,
                                &[
                                    Bind::all(&self.sc.qrot),
                                    Bind::all(kc),
                                    Bind::all(vc),
                                    Bind::all(&self.sc.scores),
                                    Bind::all(&self.sc.attn_part),
                                    Bind::all(&qw.cells),
                                ],
                                &cp,
                                part_grid,
                            )?;
                            let mut mp = Vec::new();
                            for w in [nh as u32, hd as u32, splits, 0u32] {
                                mp.extend_from_slice(&w.to_le_bytes());
                            }
                            run(
                                &self.vk,
                                rec,
                                &self.pipes.attention_merge,
                                &[Bind::all(&self.sc.attn_part), Bind::all(&self.sc.attn)],
                                &mp,
                                [nh as u32, 1, 1],
                            )?;
                        } else {
                            let cells_pipe = if self.kv == KvKind::F16 {
                                &self.pipes.attention_cells_f16
                            } else {
                                &self.pipes.attention_cells
                            };
                            run(
                                &self.vk,
                                rec,
                                cells_pipe,
                                &[
                                    Bind::all(&self.sc.qrot),
                                    Bind::all(kc),
                                    Bind::all(vc),
                                    Bind::all(&self.sc.scores),
                                    Bind::all(&self.sc.attn),
                                    Bind::all(&qw.cells),
                                ],
                                &push,
                                [nh as u32, 1, 1],
                            )?;
                        }
                    }
                } else if quant {
                    let mut push = Vec::new();
                    push.extend_from_slice(&(nh as u32).to_le_bytes());
                    push.extend_from_slice(&(nkv as u32).to_le_bytes());
                    push.extend_from_slice(&(hd as u32).to_le_bytes());
                    push.extend_from_slice(&(self.max_ctx as u32).to_le_bytes());
                    push.extend_from_slice(&scale.to_le_bytes());
                    for w in [0u32, 0, 0, 0, pos, pos + 1, 0, k_kind, v_kind, 0, 0] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    let ksb = ks
                        .as_ref()
                        .ok_or_else(|| VkError::new("missing KV key scales".into()))?;
                    let vsb = vs
                        .as_ref()
                        .ok_or_else(|| VkError::new("missing KV value scales".into()))?;
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.attention_quant,
                        &[
                            Bind::all(&self.sc.qrot),
                            Bind::all(kc),
                            Bind::all(vc),
                            Bind::all(&self.sc.scores),
                            Bind::all(&self.sc.attn),
                            Bind::all(&self.sc.rank_dummy),
                            Bind::all(ksb),
                            Bind::all(vsb),
                        ],
                        &push,
                        [nh as u32, 1, 1],
                    )?;
                } else {
                    let mut push = Vec::new();
                    push.extend_from_slice(&(nh as u32).to_le_bytes());
                    push.extend_from_slice(&(nkv as u32).to_le_bytes());
                    push.extend_from_slice(&(hd as u32).to_le_bytes());
                    push.extend_from_slice(&(self.max_ctx as u32).to_le_bytes());
                    push.extend_from_slice(&scale.to_le_bytes());
                    for w in [0u32, 0, 0, 0, pos, pos + 1, 0] {
                        push.extend_from_slice(&w.to_le_bytes());
                    }
                    let splits = if self.kv == KvKind::F32 {
                        attn_splits(pos + 1)
                    } else {
                        0
                    };
                    if splits > 0 {
                        push.extend_from_slice(&splits.to_le_bytes());
                        push.extend_from_slice(&0u32.to_le_bytes());
                        run(
                            &self.vk,
                            rec,
                            &self.pipes.attention_part,
                            &[
                                Bind::all(&self.sc.qrot),
                                Bind::all(kc),
                                Bind::all(vc),
                                Bind::all(&self.sc.scores),
                                Bind::all(&self.sc.attn_part),
                                Bind::all(&self.sc.rank_dummy),
                            ],
                            &push,
                            [nh as u32, splits, 1],
                        )?;
                        let mut mp = Vec::new();
                        for w in [nh as u32, hd as u32, splits, 0u32] {
                            mp.extend_from_slice(&w.to_le_bytes());
                        }
                        run(
                            &self.vk,
                            rec,
                            &self.pipes.attention_merge,
                            &[Bind::all(&self.sc.attn_part), Bind::all(&self.sc.attn)],
                            &mp,
                            [nh as u32, 1, 1],
                        )?;
                    } else {
                        let decode_pipe = if self.kv == KvKind::F16 {
                            &self.pipes.attention_f16
                        } else if self.kv == KvKind::F32
                            && self.cpu.hp.n_embd >= 1024
                            && hd == 256
                            && nh == nkv * 8
                        {
                            &self.pipes.attention_decode_fast
                        } else {
                            &self.pipes.attention
                        };
                        run(
                            &self.vk,
                            rec,
                            decode_pipe,
                            &[
                                Bind::all(&self.sc.qrot),
                                Bind::all(kc),
                                Bind::all(vc),
                                Bind::all(&self.sc.scores),
                                Bind::all(&self.sc.attn),
                                Bind::all(&self.sc.rank_dummy),
                            ],
                            &push,
                            [nh as u32, 1, 1],
                        )?;
                    }
                }
                let push = qhd.to_le_bytes().to_vec();
                let o_ref = o.as_ref();
                if self.cpu.hp.n_embd >= 1024
                    && o_ref.kind == WKind::Q8_0
                    && o_ref.cols == qhd as usize
                    && qhd.is_multiple_of(32)
                {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.sgate_q8,
                        &[
                            Bind::all(&self.sc.attn),
                            Bind::all(&self.sc.gate_attn),
                            Bind::all(&self.sc.act_q2),
                            Bind::all(&self.sc.act_d2),
                        ],
                        &push,
                        [qhd.div_ceil(64).max(1), 1, 1],
                    )?;
                    self.mv_ref_preq(
                        rec,
                        &o_ref,
                        Bind::all(&self.sc.mixed),
                        &self.sc.act_q2,
                        &self.sc.act_d2,
                        ActFmt::Q8_0,
                        true,
                    )?;
                } else {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.sgate,
                        &[Bind::all(&self.sc.attn), Bind::all(&self.sc.gate_attn)],
                        &push,
                        [qhd.div_ceil(64).max(1), 1, 1],
                    )?;
                    self.mv(rec, o, &self.sc.attn, Bind::all(&self.sc.mixed))?;
                }
            }
        }
        let next_ple_runs =
            il + 1 < hp.n_layer && self.w.layers[il + 1].ple.is_some() && ple_emb.is_some();
        self.hc_norm_read(
            rec,
            &l.hc_ffn.norm,
            &l.hc_ffn.down,
            &l.hc_ffn.up,
            l.hc_ffn.inject.as_ref().map(|m| (m, &self.sc.inject_f)),
            e,
            hc,
            he,
            rank,
            eps,
            inv,
            if fused_hc {
                Some((&self.sc.cur_sh_q, &self.sc.cur_sh_d))
            } else {
                None
            },
            fused_hc && !next_ple_runs,
            Some((&self.sc.mixed, &self.sc.inject_a, fused_hc)),
            None,
        )?;
        // The router projection and the shared-expert gate scalar both read `cur`; issue them together so the
        // single-workgroup scalar rides with the router matvec instead of sitting in the expert stage.
        let router_r = l.moe.router.as_ref();
        let sh_gate_r = l.moe.sh_gate_inp.as_ref();
        if router_r.kind == WKind::F32
            && router_r.round.is_none()
            && sh_gate_r.kind == WKind::F32
            && sh_gate_r.round.is_none()
            && sh_gate_r.rows == 1
            && router_r.cols == sh_gate_r.cols
        {
            let mut push = Vec::new();
            for w in [router_r.rows as u32, router_r.cols as u32, 0u32, 0u32] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            let w = Bind::range(router_r.buffer, router_r.offset, router_r.len);
            let w2 = Bind::range(sh_gate_r.buffer, sh_gate_r.offset, sh_gate_r.len);
            run_nb(
                &self.vk,
                rec,
                &self.pipes.router_sh,
                &[
                    w,
                    w2,
                    Bind::all(&self.sc.cur),
                    Bind::all(&self.sc.router_logits),
                    Bind::all(&self.sc.shared_z),
                ],
                &push,
                [router_r.rows as u32, 1, 1],
            )?;
        } else {
            self.mv_f32_nb(
                rec,
                &l.moe.router,
                &self.sc.cur,
                Bind::all(&self.sc.router_logits),
            )?;
            self.mv_f32_nb(
                rec,
                &l.moe.sh_gate_inp,
                &self.sc.cur,
                Bind::all(&self.sc.shared_z),
            )?;
        }
        self.vk.barrier(rec);
        let mut rpush = Vec::new();
        for w in [hp.n_expert as u32, hp.n_expert_used as u32, 1u32, 0u32] {
            rpush.extend_from_slice(&w.to_le_bytes());
        }
        let kinds = self.indexed_expert_kinds(&l.moe, hp);
        let fast_route = self.cpu.hp.n_embd >= 1024 && hp.n_expert <= 256 && hp.n_expert_used <= 8;
        let fused_quant = fast_route
            && e.is_multiple_of(256)
            && matches!(kinds, Some((gk, _)) if act_fmt(WKind::Quant(gk)) == Some(ActFmt::Q8K));
        if fused_quant {
            // One dispatch does the router softmax/top-k and the Q8_K quantisation of the routed experts' input.
            let mut qpush = rpush.clone();
            let nblocks = (e / 256) as u32;
            qpush[12..16].copy_from_slice(&nblocks.to_le_bytes());
            run(
                &self.vk,
                rec,
                &self.pipes.route_quant,
                &[
                    Bind::all(&self.sc.router_logits),
                    Bind::all(&self.sc.route_probs),
                    Bind::all(self.sc.route_ids.buffer()),
                    Bind::all(l.moe.wts.buffer()),
                    Bind::all(&self.sc.cur),
                    Bind::all(&self.sc.act_q2),
                    Bind::all(&self.sc.act_d2),
                ],
                &qpush,
                [1, 1, 1],
            )?;
        } else {
            if self.cpu.hp.n_embd >= 1024
                && let Some((gk, _)) = kinds
            {
                self.quantize_act_b(
                    rec,
                    &self.sc.cur,
                    e,
                    WKind::Quant(gk),
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                    false,
                )?;
            }
            let route_pipe = if fast_route {
                &self.pipes.route_fast
            } else {
                &self.pipes.route
            };
            run(
                &self.vk,
                rec,
                route_pipe,
                &[
                    Bind::all(&self.sc.router_logits),
                    Bind::all(&self.sc.route_probs),
                    Bind::all(self.sc.route_ids.buffer()),
                    Bind::all(l.moe.wts.buffer()),
                ],
                &rpush,
                [1, 1, 1],
            )?;
        }
        if self.cpu.hp.n_embd >= 1024 && self.cpu_experts == 0 {
            // The decode CPU-miss path reads the expert input and weights on the host after this prefix's fence; the
            // coherent mapped destination needs no trailing device barrier (the route_quant barrier precedes the copy).
            self.vk.copy_range(
                rec,
                Bind::all(&self.sc.cur),
                Bind::all(self.sc.cur_host.buffer()),
                (e * 4) as u64,
            );
        }
        let _ = inv;
        Ok(())
    }

    fn mv(&self, rec: &mut Recorder, m: &Mat, x: &Buffer, y: Bind<'_>) -> Result<(), VkError> {
        let m = m.as_ref();
        self.mv_ref(rec, &m, x, y)
    }

    /// An f32 matvec recorded without a trailing barrier (no rounding); falls back to the barriered path otherwise.
    fn mv_f32_nb(
        &self,
        rec: &mut Recorder,
        m: &Mat,
        x: &Buffer,
        y: Bind<'_>,
    ) -> Result<(), VkError> {
        let mr = m.as_ref();
        if mr.kind != WKind::F32 || mr.round.is_some() {
            return self.mv_ref(rec, &mr, x, y);
        }
        let mut push = Vec::new();
        push.extend_from_slice(&(mr.rows as u32).to_le_bytes());
        push.extend_from_slice(&(mr.cols as u32).to_le_bytes());
        push.extend_from_slice(&1u32.to_le_bytes());
        let w = Bind::range(mr.buffer, mr.offset, mr.len);
        run_nb(
            &self.vk,
            rec,
            &self.pipes.matvec,
            &[w, Bind::all(x), y],
            &push,
            [mr.rows as u32, 1, 1],
        )
    }

    /// Quantises `x` for matvecs of `kind`/`cols` into `q`/`d`, returning the format (`None` for an f32 weight).
    fn quantize_act(
        &self,
        rec: &mut Recorder,
        x: &Buffer,
        cols: usize,
        kind: WKind,
        q: &Buffer,
        d: &Buffer,
    ) -> Result<Option<ActFmt>, VkError> {
        self.quantize_act_b(rec, x, cols, kind, q, d, true)
    }

    /// [`Self::quantize_act`] with optional trailing barrier (for use beside other independent work).
    #[allow(
        clippy::too_many_arguments,
        reason = "recorder, input, shape, scratch buffers and the barrier flag are all in scope"
    )]
    fn quantize_act_b(
        &self,
        rec: &mut Recorder,
        x: &Buffer,
        cols: usize,
        kind: WKind,
        q: &Buffer,
        d: &Buffer,
        bar: bool,
    ) -> Result<Option<ActFmt>, VkError> {
        let Some(fmt) = act_fmt(kind) else {
            return Ok(None);
        };
        let nb = match fmt {
            ActFmt::Q8_0 => cols / 32,
            ActFmt::Q8K => cols / 256,
        };
        let (pipe, per_wg) = match fmt {
            ActFmt::Q8_0 if self.cpu.hp.n_embd >= 1024 => (&self.pipes.quant_q8_0_fast, 8usize),
            ActFmt::Q8_0 => (&self.pipes.quant_q8_0, 1),
            ActFmt::Q8K if self.cpu.hp.n_embd >= 1024 => (&self.pipes.quant_q8_k_fast, 1),
            ActFmt::Q8K => (&self.pipes.quant_q8_k, 1),
        };
        let mut push = Vec::new();
        for w in [nb as u32, 0, 0, 0] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run_b(
            &self.vk,
            rec,
            pipe,
            &[Bind::all(x), Bind::all(q), Bind::all(d)],
            &push,
            [(nb as u32).div_ceil(per_wg as u32), 1, 1],
            bar,
        )?;
        Ok(Some(fmt))
    }

    /// A Q8_0 or k-quant matvec with its activation already quantised in `q`/`d` by [`Self::quantize_act`].
    #[allow(
        clippy::too_many_arguments,
        reason = "recorder, matrix, output, quantised activation, format and barrier flag are all in scope"
    )]
    fn mv_ref_preq(
        &self,
        rec: &mut Recorder,
        m: &MatRef<'_>,
        y: Bind<'_>,
        q: &Buffer,
        d: &Buffer,
        fmt: ActFmt,
        bar: bool,
    ) -> Result<(), VkError> {
        if act_fmt(m.kind) != Some(fmt) {
            return Err(VkError::new(
                "prequantised activation format does not match the matrix".into(),
            ));
        }
        match m.kind {
            WKind::Q8_0 => {
                let nb = m.cols / 32;
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(nb as u32).to_le_bytes());
                let w = Bind::range(m.buffer, m.offset, m.len);
                if m.rows <= 512 && nb >= 64 {
                    run_b(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0_split,
                        &[w, Bind::all(q), Bind::all(d), y],
                        &push,
                        [m.rows as u32, 1, 1],
                        bar,
                    )
                } else if m.rows > 512 {
                    run_b(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0_coalesced,
                        &[w, Bind::all(q), Bind::all(d), y],
                        &push,
                        [(m.rows as u32).div_ceil(8).max(1), 1, 1],
                        bar,
                    )
                } else {
                    run_b(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0,
                        &[w, Bind::all(q), Bind::all(d), y],
                        &push,
                        [(m.rows as u32).div_ceil(64).max(1), 1, 1],
                        bar,
                    )
                }
            }
            WKind::Quant(kind) => {
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                push.extend_from_slice(&kind.to_le_bytes());
                push.extend_from_slice(&0u32.to_le_bytes());
                let w = Bind::range(m.buffer, m.offset, m.len);
                run_b(
                    &self.vk,
                    rec,
                    &self.pipes.kquant,
                    &[w, Bind::all(q), Bind::all(d), y, Bind::all(&self.sc.kvt)],
                    &push,
                    [(m.rows as u32).div_ceil(8).max(1), 1, 1],
                    bar,
                )
            }
            WKind::F32 => Err(VkError::new(
                "f32 weights take no quantised activation".into(),
            )),
        }
    }

    /// Two decode Q8_0 matvecs of the same column count sharing one already-quantised Q8_0 activation: in one paired
    /// dispatch when both matrices take the same kernel variant (`matvec_q8_0_splitk2` for the small-row split-K path,
    /// `matvec_q8_0_pair` for the coalesced path), each output bit-identical to a single [`Self::mv_ref_preq`] call;
    /// otherwise the two calls are emitted as before.
    #[allow(
        clippy::too_many_arguments,
        reason = "recorder, both matrices and outputs, quantised activation, format and barrier flag are in scope"
    )]
    fn mv_ref_preq_pair(
        &self,
        rec: &mut Recorder,
        m0: &MatRef<'_>,
        y0: Bind<'_>,
        m1: &MatRef<'_>,
        y1: Bind<'_>,
        q: &Buffer,
        d: &Buffer,
        fmt: ActFmt,
        bar: bool,
    ) -> Result<(), VkError> {
        if fmt == ActFmt::Q8_0
            && m0.kind == WKind::Q8_0
            && m1.kind == WKind::Q8_0
            && m0.cols == m1.cols
        {
            let nb = m0.cols / 32;
            let both_split = m0.rows <= 512 && m1.rows <= 512 && nb >= 64;
            let both_coal = m0.rows > 512 && m1.rows > 512;
            if both_split || both_coal {
                let rows0 = m0.rows as u32;
                let rows1 = m1.rows as u32;
                let mut push = Vec::with_capacity(16);
                for v in [rows0, rows1, nb as u32, 0] {
                    push.extend_from_slice(&v.to_le_bytes());
                }
                let w0 = Bind::range(m0.buffer, m0.offset, m0.len);
                let w1 = Bind::range(m1.buffer, m1.offset, m1.len);
                let (pipe, grid) = if both_split {
                    (&self.pipes.matvec_q8_0_split2, [rows0 + rows1, 1, 1])
                } else {
                    (
                        &self.pipes.matvec_q8_0_pair,
                        [(rows0 + rows1).div_ceil(8).max(1), 1, 1],
                    )
                };
                return run_b(
                    &self.vk,
                    rec,
                    pipe,
                    &[w0, w1, Bind::all(q), Bind::all(d), y0, y1],
                    &push,
                    grid,
                    bar,
                );
            }
        }
        self.mv_ref_preq(rec, m0, y0, q, d, fmt, false)?;
        self.mv_ref_preq(rec, m1, y1, q, d, fmt, bar)
    }

    fn mv_ref(
        &self,
        rec: &mut Recorder,
        m: &MatRef<'_>,
        x: &Buffer,
        y: Bind<'_>,
    ) -> Result<(), VkError> {
        match m.kind {
            WKind::F32 => {
                let input = if let Some(mode) = m.round {
                    let mut push = Vec::new();
                    push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                    push.extend_from_slice(&mode.to_le_bytes());
                    push.extend_from_slice(&0u32.to_le_bytes());
                    push.extend_from_slice(&0u32.to_le_bytes());
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.round_act,
                        &[Bind::all(x), Bind::all(&self.sc.rounded)],
                        &push,
                        [(m.cols as u32).div_ceil(64).max(1), 1, 1],
                    )?;
                    &self.sc.rounded
                } else {
                    x
                };
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                push.extend_from_slice(&1u32.to_le_bytes());
                let w = Bind::range(m.buffer, m.offset, m.len);
                run(
                    &self.vk,
                    rec,
                    &self.pipes.matvec,
                    &[w, Bind::all(input), y],
                    &push,
                    [m.rows as u32, 1, 1],
                )
            }
            WKind::Q8_0 => {
                let nb = m.cols / 32;
                let (quant_pipe, per_wg) = if self.cpu.hp.n_embd >= 1024 {
                    (&self.pipes.quant_q8_0_fast, 8usize)
                } else {
                    (&self.pipes.quant_q8_0, 1)
                };
                let mut push = Vec::new();
                for w in [nb as u32, 0, 0, 0] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    rec,
                    quant_pipe,
                    &[
                        Bind::all(x),
                        Bind::all(&self.sc.act_q),
                        Bind::all(&self.sc.act_d),
                    ],
                    &push,
                    [(nb as u32).div_ceil(per_wg as u32), 1, 1],
                )?;
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(nb as u32).to_le_bytes());
                let w = Bind::range(m.buffer, m.offset, m.len);
                if m.rows <= 512 && nb >= 64 {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0_split,
                        &[w, Bind::all(&self.sc.act_q), Bind::all(&self.sc.act_d), y],
                        &push,
                        [m.rows as u32, 1, 1],
                    )
                } else if m.rows > 512 {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0_coalesced,
                        &[w, Bind::all(&self.sc.act_q), Bind::all(&self.sc.act_d), y],
                        &push,
                        [(m.rows as u32).div_ceil(8).max(1), 1, 1],
                    )
                } else {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0,
                        &[w, Bind::all(&self.sc.act_q), Bind::all(&self.sc.act_d), y],
                        &push,
                        [(m.rows as u32).div_ceil(64).max(1), 1, 1],
                    )
                }
            }
            WKind::Quant(kind) => {
                let nb = if kind == 4 { m.cols / 32 } else { m.cols / 256 };
                let mut push = Vec::new();
                for w in [nb as u32, 0, 0, 0] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                let (quant_pipe, per_wg) = if kind == 4 && self.cpu.hp.n_embd >= 1024 {
                    (&self.pipes.quant_q8_0_fast, 8usize)
                } else if kind == 4 {
                    (&self.pipes.quant_q8_0, 1)
                } else if self.cpu.hp.n_embd >= 1024 {
                    (&self.pipes.quant_q8_k_fast, 1)
                } else {
                    (&self.pipes.quant_q8_k, 1)
                };
                run(
                    &self.vk,
                    rec,
                    quant_pipe,
                    &[
                        Bind::all(x),
                        Bind::all(&self.sc.act_q),
                        Bind::all(&self.sc.act_d),
                    ],
                    &push,
                    [(nb as u32).div_ceil(per_wg as u32), 1, 1],
                )?;
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                push.extend_from_slice(&kind.to_le_bytes());
                push.extend_from_slice(&0u32.to_le_bytes());
                let w = Bind::range(m.buffer, m.offset, m.len);
                run(
                    &self.vk,
                    rec,
                    &self.pipes.kquant,
                    &[
                        w,
                        Bind::all(&self.sc.act_q),
                        Bind::all(&self.sc.act_d),
                        y,
                        Bind::all(&self.sc.kvt),
                    ],
                    &push,
                    [(m.rows as u32).div_ceil(8).max(1), 1, 1],
                )
            }
        }
    }

    /// Quantises `x` (`[rows][cols]`) for chunk matvecs of `kind` into the chunk activation scratch, returning the
    /// format (`None` for an f32 weight). One call serves every projection that reads the same input.
    fn quantize_chunk_act(
        &self,
        rec: &mut Recorder,
        x: &Buffer,
        cols: usize,
        kind: WKind,
        rows: u32,
    ) -> Result<Option<ActFmt>, VkError> {
        let Some(fmt) = act_fmt(kind) else {
            return Ok(None);
        };
        let nb = match fmt {
            ActFmt::Q8_0 => cols / 32,
            ActFmt::Q8K => cols / 256,
        };
        let nblocks = rows as usize * nb;
        let (pipe, per_wg) = match fmt {
            ActFmt::Q8_0 if self.cpu.hp.n_embd >= 1024 => (&self.pipes.quant_q8_0_fast, 8usize),
            ActFmt::Q8_0 => (&self.pipes.quant_q8_0, 1),
            ActFmt::Q8K if self.cpu.hp.n_embd >= 1024 => (&self.pipes.quant_q8_k_fast, 1),
            ActFmt::Q8K => (&self.pipes.quant_q8_k, 1),
        };
        let mut push = Vec::new();
        for w in [nblocks as u32, 0, 0, 0] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(x),
                Bind::all(&self.csc.act_q),
                Bind::all(&self.csc.act_d),
            ],
            &push,
            [(nblocks as u32).div_ceil(per_wg as u32), 1, 1],
        )?;
        if self.cpu.hp.n_embd >= 1024 {
            self.dequant_chunk_act_f16(rec, fmt, nblocks)?;
        }
        Ok(Some(fmt))
    }

    /// Dequantises the chunk's quantised activations (in the chunk scratch `act_q`/`act_d`) to f16 in `act_f16`:
    /// `nblocks` blocks of `fmt`, one pass per quantisation so the cooperative GEMMs do not repeat the conversion in
    /// every weight-row tile.
    fn dequant_chunk_act_f16(
        &self,
        rec: &mut Recorder,
        fmt: ActFmt,
        nblocks: usize,
    ) -> Result<(), VkError> {
        let (kind, per_wg) = match fmt {
            ActFmt::Q8_0 => (0u32, 8usize),
            ActFmt::Q8K => (1u32, 1usize),
        };
        let mut push = Vec::new();
        for w in [nblocks as u32, kind, 0, 0] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.quant_f16,
            &[
                Bind::all(&self.csc.act_q),
                Bind::all(&self.csc.act_d),
                Bind::all(&self.csc.act_f16),
            ],
            &push,
            [(nblocks as u32).div_ceil(per_wg as u32), 1, 1],
        )
    }

    /// Whether a Q8_0 projection can use the f16 cooperative-matrix prompt GEMM: production model width (synthetic
    /// fixtures keep the exact token-matvec path), enough rows, and dimensions matching the 64x64x64 tile. Partial token
    /// rows are zero-padded in shared memory and the store rows stay inside the chunk scratch (CHUNK rows).
    fn q8_coop_ok(&self, m: &MatRef<'_>, rows: u32) -> bool {
        rows >= 32
            && self.cpu.hp.n_embd >= 1024
            && m.rows.is_multiple_of(64)
            && m.cols.is_multiple_of(64)
            && m.cols >= 256
    }

    /// A multi-row Q8_0 or k-quant projection with the activation already quantised in the chunk scratch by
    /// [`Self::quantize_chunk_act`].
    fn mv_chunk_preq(
        &self,
        rec: &mut Recorder,
        m: &MatRef<'_>,
        y: &Buffer,
        rows: u32,
        fmt: ActFmt,
    ) -> Result<(), VkError> {
        if act_fmt(m.kind) != Some(fmt) {
            return Err(VkError::new(
                "prequantised chunk activation format does not match the matrix".into(),
            ));
        }
        let cs = &self.csc;
        let w = Bind::range(m.buffer, m.offset, m.len);
        match m.kind {
            WKind::Q8_0 => {
                if self.q8_coop_ok(m, rows) {
                    let w = Bind::range(m.buffer, m.offset, m.len);
                    let mut push = Vec::new();
                    for v in [rows, m.rows as u32, m.cols as u32] {
                        push.extend_from_slice(&v.to_le_bytes());
                    }
                    return run(
                        &self.vk,
                        rec,
                        &self.pipes.gemm_q8_0_coop,
                        &[w, Bind::all(&cs.act_f16), Bind::all(y)],
                        &push,
                        [
                            (m.rows as u32).div_ceil(64).max(1),
                            rows.div_ceil(128).max(1),
                            1,
                        ],
                    );
                }
                let nb = m.cols / 32;
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(nb as u32).to_le_bytes());
                if m.rows <= 512 && nb >= 64 {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0_split,
                        &[w, Bind::all(&cs.act_q), Bind::all(&cs.act_d), Bind::all(y)],
                        &push,
                        [m.rows as u32, rows, 1],
                    )
                } else {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0,
                        &[w, Bind::all(&cs.act_q), Bind::all(&cs.act_d), Bind::all(y)],
                        &push,
                        [(m.rows as u32).div_ceil(64).max(1), rows, 1],
                    )
                }
            }
            WKind::Quant(kind) => {
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                push.extend_from_slice(&kind.to_le_bytes());
                push.extend_from_slice(&rows.to_le_bytes());
                run(
                    &self.vk,
                    rec,
                    &self.pipes.kquant_t,
                    &[
                        w,
                        Bind::all(&cs.act_q),
                        Bind::all(&cs.act_d),
                        Bind::all(y),
                        Bind::all(&self.sc.kvt),
                    ],
                    &push,
                    [(m.rows as u32).div_ceil(8).max(1), rows, 1],
                )
            }
            WKind::F32 => Err(VkError::new(
                "f32 weights take no quantised chunk activation".into(),
            )),
        }
    }

    /// Multi-row projection: `x` is `[rows][m.cols]` and `y` becomes `[rows][m.rows]`, using the chunk scratch.
    fn mv_chunk(
        &self,
        rec: &mut Recorder,
        m: &MatRef<'_>,
        x: &Buffer,
        y: &Buffer,
        rows: u32,
    ) -> Result<(), VkError> {
        let cs = &self.csc;
        match m.kind {
            WKind::F32 => {
                let input: Bind<'_> = if let Some(mode) = m.round {
                    let n = rows * m.cols as u32;
                    let mut push = Vec::new();
                    push.extend_from_slice(&n.to_le_bytes());
                    push.extend_from_slice(&mode.to_le_bytes());
                    push.extend_from_slice(&0u32.to_le_bytes());
                    push.extend_from_slice(&0u32.to_le_bytes());
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.round_act,
                        &[Bind::all(x), Bind::all(&cs.rounded)],
                        &push,
                        [n.div_ceil(64).max(1), 1, 1],
                    )?;
                    Bind::all(&cs.rounded)
                } else {
                    Bind::all(x)
                };
                if self.cpu.hp.n_embd >= 1024
                    && m.rows >= 64
                    && m.cols >= 512
                    && m.cols.is_multiple_of(32)
                    && rows >= 32
                {
                    let mut push = Vec::new();
                    for v in [rows, m.rows as u32, m.cols as u32] {
                        push.extend_from_slice(&v.to_le_bytes());
                    }
                    let w = Bind::range(m.buffer, m.offset, m.len);
                    if m.rows.is_multiple_of(64) && m.cols.is_multiple_of(64) && rows >= 128 {
                        return run(
                            &self.vk,
                            rec,
                            &self.pipes.gemm_f32_coop,
                            &[w, input, Bind::all(y)],
                            &push,
                            [
                                (m.rows as u32).div_ceil(64).max(1),
                                rows.div_ceil(128).max(1),
                                1,
                            ],
                        );
                    }
                    return run(
                        &self.vk,
                        rec,
                        &self.pipes.gemm_f32,
                        &[w, input, Bind::all(y)],
                        &push,
                        [
                            (m.rows as u32).div_ceil(64).max(1),
                            rows.div_ceil(64).max(1),
                            1,
                        ],
                    );
                }
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                push.extend_from_slice(&rows.to_le_bytes());
                let w = Bind::range(m.buffer, m.offset, m.len);
                run(
                    &self.vk,
                    rec,
                    &self.pipes.matvec,
                    &[w, input, Bind::all(y)],
                    &push,
                    [m.rows as u32, rows, 1],
                )
            }
            WKind::Q8_0 => {
                if self.q8_coop_ok(m, rows) {
                    let fmt = self
                        .quantize_chunk_act(rec, x, m.cols, m.kind, rows)?
                        .ok_or_else(|| {
                            VkError::new("quantised weight without an activation format".into())
                        })?;
                    return self.mv_chunk_preq(rec, m, y, rows, fmt);
                }
                if rows >= 32 && m.cols >= 2048 {
                    // A prompt chunk on a production-width matrix: the tiled f32 GEMM reads each weight block once
                    // for 64 tokens. Its f32 reassociation is not bit-identical to the token matvec, so narrower
                    // shapes (and the synthetic fixtures) keep the exact path.
                    let w = Bind::range(m.buffer, m.offset, m.len);
                    let mut push = Vec::new();
                    for v in [rows, m.rows as u32, m.cols as u32] {
                        push.extend_from_slice(&v.to_le_bytes());
                    }
                    return run(
                        &self.vk,
                        rec,
                        &self.pipes.gemm_q8_0,
                        &[w, Bind::all(x), Bind::all(y)],
                        &push,
                        [
                            (m.rows as u32).div_ceil(64).max(1),
                            rows.div_ceil(64).max(1),
                            1,
                        ],
                    );
                }
                let fmt = self
                    .quantize_chunk_act(rec, x, m.cols, m.kind, rows)?
                    .ok_or_else(|| {
                        VkError::new("quantised weight without an activation format".into())
                    })?;
                self.mv_chunk_preq(rec, m, y, rows, fmt)
            }
            WKind::Quant(_) => {
                let fmt = self
                    .quantize_chunk_act(rec, x, m.cols, m.kind, rows)?
                    .ok_or_else(|| {
                        VkError::new("quantised weight without an activation format".into())
                    })?;
                self.mv_chunk_preq(rec, m, y, rows, fmt)
            }
        }
    }

    /// Row-batched PLE block: `res [rows][HC*E]`, embeddings in `csc.ple_emb`, history in `p.hist`.
    #[allow(
        clippy::too_many_arguments,
        reason = "shape, stream counts, row count and the recorder are all in scope"
    )]
    fn ple_apply_rows(
        &self,
        rec: &mut Recorder,
        p: &PleW,
        e: usize,
        hc: usize,
        he: usize,
        eps: f32,
        rows: u32,
    ) -> Result<(), VkError> {
        let cs = &self.csc;
        let mut push = Vec::new();
        for w in [he as u32, e as u32, eps.to_bits(), 0u32, rows] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        self.mv_chunk(rec, &p.key.as_ref(), &cs.ple_emb, &cs.ple_key, rows)?;
        self.mv_chunk(rec, &p.value.as_ref(), &cs.ple_emb, &cs.ple_value, rows)?;
        run(
            &self.vk,
            rec,
            &self.pipes.hc_norm_rows,
            &[
                Bind::all(&cs.ple_key),
                Bind::all(&p.norm_key),
                Bind::all(&cs.ple_key_n),
            ],
            &push,
            [hc as u32, rows, 1],
        )?;
        run(
            &self.vk,
            rec,
            &self.pipes.hc_norm_rows,
            &[
                Bind::all(&cs.res),
                Bind::all(&p.norm_query),
                Bind::all(&cs.ple_query_n),
            ],
            &push,
            [hc as u32, rows, 1],
        )?;
        let mut push = Vec::new();
        for w in [
            hc as u32,
            e as u32,
            (1.0f32 / (e as f32).sqrt()).to_bits(),
            rows,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.ple_gate_rows,
            &[
                Bind::all(&cs.ple_key_n),
                Bind::all(&cs.ple_query_n),
                Bind::all(&cs.ple_value),
                Bind::all(&cs.ple_gated),
                Bind::all(&cs.ple_gates),
            ],
            &push,
            [hc as u32, rows, 1],
        )?;
        let mut push = Vec::new();
        for w in [he as u32, e as u32, eps.to_bits(), 0u32, rows] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.hc_norm_rows,
            &[
                Bind::all(&cs.ple_gated),
                Bind::all(&p.norm_conv),
                Bind::all(&cs.ple_key_n),
            ],
            &push,
            [hc as u32, rows, 1],
        )?;
        let mut push = Vec::new();
        for w in [he as u32, p.kern as u32, p.dil as u32, rows] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.ple_conv_rows,
            &[
                Bind::all(&p.hist),
                Bind::all(&cs.ple_key_n),
                Bind::all(&p.conv_w),
                Bind::all(&cs.ple_gated),
                Bind::all(&cs.res),
                Bind::all(&cs.ple_conv_out),
            ],
            &push,
            [(he as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shape, stream counts, row count and the recorder are all in scope"
    )]
    fn hc_norm_read_rows(
        &self,
        rec: &mut Recorder,
        norm: &Buffer,
        down: &Mat,
        up: &Mat,
        inject: Option<(&Mat, &Buffer)>,
        e: usize,
        hc: usize,
        he: usize,
        rank: usize,
        eps: f32,
        inv: f32,
        rows: u32,
    ) -> Result<(), VkError> {
        let cs = &self.csc;
        let mut push = Vec::new();
        for w in [he as u32, e as u32, eps.to_bits(), 0u32, rows] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.hc_norm_rows,
            &[Bind::all(&cs.res), Bind::all(norm), Bind::all(&cs.xn)],
            &push,
            [hc as u32, rows, 1],
        )?;
        let down_r = down.as_ref();
        let inj_pair = inject.map(|(m, dst)| (m.as_ref(), dst));
        let pre = if inj_pair.is_some() {
            self.quantize_chunk_act(rec, &cs.xn, down_r.cols, down_r.kind, rows)?
        } else {
            None
        };
        if let Some(fmt) = pre.filter(|fmt| act_fmt(down_r.kind) == Some(*fmt)) {
            self.mv_chunk_preq(rec, &down_r, &cs.lo, rows, fmt)?;
        } else {
            self.mv_chunk(rec, &down_r, &cs.xn, &cs.lo, rows)?;
        }
        if let Some((inj_r, dst)) = inj_pair {
            if let Some(fmt) = pre
                && inj_r.cols == down_r.cols
                && act_fmt(inj_r.kind) == Some(fmt)
            {
                self.mv_chunk_preq(rec, &inj_r, dst, rows, fmt)?;
            } else {
                self.mv_chunk(rec, &inj_r, &cs.xn, dst, rows)?;
            }
        }
        let n = rows as usize * rank;
        let mut push = Vec::new();
        for w in [n as u32, 0u32, 0f32.to_bits(), inv.to_bits()] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.hc_silu,
            &[Bind::all(&cs.lo)],
            &push,
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )?;
        self.mv_chunk(rec, &up.as_ref(), &cs.lo, &cs.hcgate, rows)?;
        let mut push = Vec::new();
        for w in [he as u32, e as u32, 0f32.to_bits(), inv.to_bits(), rows] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.hc_gate_rows,
            &[Bind::all(&cs.xn), Bind::all(&cs.hcgate), Bind::all(&cs.cur)],
            &push,
            [((rows as usize * e) as u32).div_ceil(64).max(1), 1, 1],
        )?;
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shape, stream counts, row count and the recorder are all in scope"
    )]
    fn hc_combine_rows(
        &self,
        rec: &mut Recorder,
        block: &Buffer,
        inject: &Buffer,
        e: usize,
        _hc: usize,
        he: usize,
        inv: f32,
        rows: u32,
    ) -> Result<(), VkError> {
        let cs = &self.csc;
        let mut push = Vec::new();
        for w in [he as u32, e as u32, inv.to_bits(), 1u32, rows] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        let n = (rows as usize * he) as u32;
        run(
            &self.vk,
            rec,
            &self.pipes.hc_combine_rows,
            &[Bind::all(&cs.res), Bind::all(block), Bind::all(inject)],
            &push,
            [n.div_ceil(64).max(1), 1, 1],
        )
    }

    fn qsa_step(
        &self,
        rec: &mut Recorder,
        q: &QsaW,
        cur: &Buffer,
        pos: u32,
        hp: &Hp4,
    ) -> Result<bool, VkError> {
        let cells = pos + 1;
        let len = hp.n_rot.max(1);
        if cells.is_multiple_of(q.ratio as u32) {
            let block = (cells / q.ratio as u32) - 1;
            let first = block * q.ratio as u32;
            let cs = rope_pairs(hp.n_rot, first, hp.rope_base, None);
            let mut data = vec![0f32; len];
            let n = cs.len().min(len);
            data[..n].copy_from_slice(&cs[..n]);
            let bytes = f32s(&data);
            let mut host = self.qsa_key_host.borrow_mut();
            host.write(0, &bytes)?;
            self.vk.copy_range(
                rec,
                Bind::all(host.buffer()),
                Bind::all(&self.sc.qsa_cs_key),
                bytes.len() as u64,
            );
            drop(host);
            self.vk.barrier(rec);
        }
        self.qsa_step_with(
            rec,
            q,
            cur,
            pos,
            hp,
            Bind::all(&self.sc.qsa_cs_key),
            Bind::all(&self.sc.qsa_cs_query),
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shape, stream counts, the recorder and the two rope tables are in scope"
    )]
    fn qsa_step_with(
        &self,
        rec: &mut Recorder,
        q: &QsaW,
        cur: &Buffer,
        pos: u32,
        hp: &Hp4,
        key_cs: Bind<'_>,
        query_cs: Bind<'_>,
    ) -> Result<bool, VkError> {
        let cells = pos + 1;
        // Write the new raw key directly into row `pos` of the QSA key cache instead of a scratch row and a copy.
        let key_row = (pos as usize * q.dim * 4) as u64;
        self.mv(
            rec,
            &q.k_proj,
            cur,
            Bind::range(&q.raw, key_row, (q.dim * 4) as u64),
        )?;
        if cells.is_multiple_of(q.ratio as u32) {
            let block = (cells / q.ratio as u32) - 1;
            let mut push = Vec::new();
            for w in [
                q.dim as u32,
                q.ratio as u32,
                block,
                hp.n_rot as u32,
                hp.eps.to_bits(),
                0,
                0,
                0,
            ] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            run(
                &self.vk,
                rec,
                &self.pipes.qsa_key,
                &[
                    Bind::all(&q.raw),
                    Bind::all(&q.k_norm),
                    key_cs,
                    Bind::all(&q.pooled),
                ],
                &push,
                [1, 1, 1],
            )?;
        }
        self.qsa_query_step_with(rec, q, cur, pos, hp, query_cs)
    }

    /// The QSA query side of one token: query projection, per-head RMS norm, rope, block scores and radix cell
    /// selection. Returns `false` while the token is still in the dense window (`cells <= width`); its key side is
    /// either done by [`Self::qsa_step_with`] (decode) or batched by [`Self::qsa_batch_keys`] (chunks).
    #[allow(
        clippy::too_many_arguments,
        reason = "shape, stream counts, the recorder and the query rope table are in scope"
    )]
    fn qsa_query_step_with(
        &self,
        rec: &mut Recorder,
        q: &QsaW,
        cur: &Buffer,
        pos: u32,
        hp: &Hp4,
        query_cs: Bind<'_>,
    ) -> Result<bool, VkError> {
        let cells = pos + 1;
        let width = q.top_k + q.ratio - 1;
        if (cells as usize) <= width {
            return Ok(false);
        }
        let tail_start = cells / q.ratio as u32 * q.ratio as u32;
        let n_blocks = tail_start / q.ratio as u32;
        if n_blocks == 0 || n_blocks as usize > q.max_blocks {
            return Err(VkError::new(format!(
                "QSA indexer has {n_blocks} blocks, its cache holds {}",
                q.max_blocks
            )));
        }
        let rem = cells - tail_start;
        let budget = width
            .checked_sub(rem as usize)
            .ok_or_else(|| VkError::new("QSA cell budget underflows".into()))?;
        let whole = (budget / q.ratio) as u32;
        let rest = (budget % q.ratio) as u32;
        self.mv(rec, &q.q_proj, cur, Bind::all(&self.sc.qsa_qraw))?;
        let mut push = Vec::new();
        for w in [q.dim as u32, q.n_head as u32, hp.eps.to_bits()] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        let qhd = (q.n_head * q.dim) as u32;
        run(
            &self.vk,
            rec,
            &self.pipes.rmsnorm,
            &[
                Bind::all(&self.sc.qsa_qraw),
                Bind::all(&q.q_norm),
                Bind::all(&self.sc.qsa_qn0),
            ],
            &push,
            [q.n_head as u32, 1, 1],
        )?;
        let mut push = Vec::new();
        for w in [
            q.n_head as u32,
            q.dim as u32,
            hp.n_rot as u32,
            0u32,
            0u32,
            1u32,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.rope,
            &[
                Bind::all(&self.sc.qsa_qn0),
                query_cs,
                Bind::all(&self.sc.qsa_qn),
            ],
            &push,
            [qhd.div_ceil(64).max(1), 1, 1],
        )?;
        let score_fast = q.n_head == 4 && q.dim == 128;
        let groups = if score_fast {
            [n_blocks.div_ceil(32).max(1), 1, 1]
        } else {
            [n_blocks.div_ceil(64).max(1), 1, 1]
        };
        let mut push = Vec::new();
        for w in [n_blocks, q.n_head as u32, q.dim as u32, 0u32] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        let score_pipe = if score_fast {
            &self.pipes.qsa_score_fast
        } else {
            &self.pipes.qsa_score
        };
        run(
            &self.vk,
            rec,
            score_pipe,
            &[
                Bind::all(&self.sc.qsa_qn),
                Bind::all(&q.pooled),
                Bind::all(&q.scores),
            ],
            &push,
            groups,
        )?;
        let mut push = Vec::new();
        for w in [n_blocks, q.ratio as u32, whole, rest, rem, budget as u32] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.qsa_select,
            &[Bind::all(&q.scores), Bind::all(&q.cells)],
            &push,
            [1, 1, 1],
        )?;
        self.qsa_selections.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }

    /// Batched QSA key side for a prompt chunk of `rows` tokens at `base_pos`: one `k_proj` matvec for all rows, one
    /// copy of the raw keys into the cache, and one `qsa_key_rows` launch for every indexer block completed in the
    /// chunk. Dense rows thus no longer pay a key projection, copy and barrier each.
    #[allow(
        clippy::too_many_arguments,
        reason = "layer, indexer weights, shape and position are all in scope"
    )]
    fn qsa_batch_keys(
        &self,
        rec: &mut Recorder,
        il: usize,
        q: &QsaW,
        hp: &Hp4,
        base_pos: u32,
        rows: u32,
    ) -> Result<(), VkError> {
        let cs = &self.csc;
        self.mv_chunk(rec, &q.k_proj.as_ref(), &cs.cur, &cs.qsa_kraw, rows)?;
        let bytes = (rows as usize * q.dim * 4) as u64;
        self.vk.copy_range(
            rec,
            Bind::range(&cs.qsa_kraw, 0, bytes),
            Bind::range(&q.raw, (base_pos as usize * q.dim * 4) as u64, bytes),
            bytes,
        );
        self.vk.barrier(rec);
        let r = q.ratio as u32;
        let i0 = (r - 1 - (base_pos % r)) % r;
        if i0 >= rows {
            return Ok(());
        }
        let nblocks = 1 + (rows - 1 - i0) / r;
        let block0 = (base_pos + i0 + 1) / r - 1;
        let cs_len = hp.n_rot.max(1) as u32;
        let layer_off = il as u64 * rows as u64 * cs_len as u64 * 4;
        let layer_len = rows as u64 * cs_len as u64 * 4;
        let mut push = Vec::new();
        for w in [
            q.dim as u32,
            r,
            hp.n_rot as u32,
            hp.eps.to_bits(),
            block0,
            nblocks,
            i0,
            cs_len,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.qsa_key_rows,
            &[
                Bind::all(&q.raw),
                Bind::all(&q.k_norm),
                Bind::range(&cs.qsa_key_cs, layer_off, layer_len),
                Bind::all(&q.pooled),
            ],
            &push,
            [nblocks, 1, 1],
        )
    }

    /// A f32-weight projection on `rows` rows starting at row `x_row0` of `x`, writing rows starting at `y_row0`
    /// of `y` (the QSA sparse-suffix `q_proj`, which reads the chunk's `cur` rows after the dense prefix).
    #[allow(
        clippy::too_many_arguments,
        reason = "shape, source/destination row offsets and the recorder are all in scope"
    )]
    fn mv_chunk_f32_at(
        &self,
        rec: &mut Recorder,
        m: &MatRef<'_>,
        x: &Buffer,
        x_row0: usize,
        y: &Buffer,
        y_row0: usize,
        rows: u32,
    ) -> Result<(), VkError> {
        let cs = &self.csc;
        let cols = m.cols;
        let x_bytes = (rows as usize * cols * 4) as u64;
        let input: Bind<'_> = if let Some(mode) = m.round {
            let n = rows * cols as u32;
            let mut push = Vec::new();
            push.extend_from_slice(&n.to_le_bytes());
            push.extend_from_slice(&mode.to_le_bytes());
            push.extend_from_slice(&0u32.to_le_bytes());
            push.extend_from_slice(&0u32.to_le_bytes());
            run(
                &self.vk,
                rec,
                &self.pipes.round_act,
                &[
                    Bind::range(x, (x_row0 * cols * 4) as u64, x_bytes),
                    Bind::all(&cs.rounded),
                ],
                &push,
                [n.div_ceil(64).max(1), 1, 1],
            )?;
            Bind::all(&cs.rounded)
        } else {
            Bind::range(x, (x_row0 * cols * 4) as u64, x_bytes)
        };
        let w = Bind::range(m.buffer, m.offset, m.len);
        let y_bytes = (rows as usize * m.rows * 4) as u64;
        if self.cpu.hp.n_embd >= 1024
            && m.rows >= 64
            && cols >= 512
            && cols.is_multiple_of(32)
            && rows >= 32
        {
            let mut push = Vec::new();
            for v in [rows, m.rows as u32, cols as u32] {
                push.extend_from_slice(&v.to_le_bytes());
            }
            if m.rows.is_multiple_of(64) && cols.is_multiple_of(64) && rows >= 128 {
                let y_off = (y_row0 * m.rows * 4) as u64;
                return run(
                    &self.vk,
                    rec,
                    &self.pipes.gemm_f32_coop,
                    &[w, input, Bind::range(y, y_off, y.size() - y_off)],
                    &push,
                    [
                        (m.rows as u32).div_ceil(64).max(1),
                        rows.div_ceil(128).max(1),
                        1,
                    ],
                );
            }
            return run(
                &self.vk,
                rec,
                &self.pipes.gemm_f32,
                &[
                    w,
                    input,
                    Bind::range(y, (y_row0 * m.rows * 4) as u64, y_bytes),
                ],
                &push,
                [
                    (m.rows as u32).div_ceil(64).max(1),
                    rows.div_ceil(64).max(1),
                    1,
                ],
            );
        }
        let mut push = Vec::new();
        push.extend_from_slice(&(m.rows as u32).to_le_bytes());
        push.extend_from_slice(&(cols as u32).to_le_bytes());
        push.extend_from_slice(&rows.to_le_bytes());
        run(
            &self.vk,
            rec,
            &self.pipes.matvec,
            &[
                w,
                input,
                Bind::range(y, (y_row0 * m.rows * 4) as u64, y_bytes),
            ],
            &push,
            [m.rows as u32, rows, 1],
        )
    }

    /// Quantises `rows` rows of `x` starting at row `x_row0` for a chunk matvec of `kind`, into the chunk activation
    /// scratch (compact, row 0 first).
    fn quantize_chunk_range(
        &self,
        rec: &mut Recorder,
        x: &Buffer,
        x_row0: usize,
        rows: u32,
        cols: usize,
        kind: WKind,
    ) -> Result<Option<ActFmt>, VkError> {
        let Some(fmt) = act_fmt(kind) else {
            return Ok(None);
        };
        let cs = &self.csc;
        let nb = match fmt {
            ActFmt::Q8_0 => cols / 32,
            ActFmt::Q8K => cols / 256,
        };
        let nblocks = rows as usize * nb;
        let (pipe, per_wg) = match fmt {
            ActFmt::Q8_0 if self.cpu.hp.n_embd >= 1024 => (&self.pipes.quant_q8_0_fast, 8usize),
            ActFmt::Q8_0 => (&self.pipes.quant_q8_0, 1),
            ActFmt::Q8K => (&self.pipes.quant_q8_k, 1),
        };
        let x_bytes = (rows as usize * cols * 4) as u64;
        let mut push = Vec::new();
        for w in [nblocks as u32, 0, 0, 0] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::range(x, (x_row0 * cols * 4) as u64, x_bytes),
                Bind::all(&cs.act_q),
                Bind::all(&cs.act_d),
            ],
            &push,
            [(nblocks as u32).div_ceil(per_wg as u32), 1, 1],
        )?;
        Ok(Some(fmt))
    }

    /// A f32 or quantised projection on `rows` rows starting at row `x_row0` of `x`, writing rows starting at
    /// `y_row0` of `y`.
    #[allow(
        clippy::too_many_arguments,
        reason = "weight, input/output row offsets, row count and recorder are all in scope"
    )]
    fn mv_chunk_any_at(
        &self,
        rec: &mut Recorder,
        m: &MatRef<'_>,
        x: &Buffer,
        x_row0: usize,
        y: &Buffer,
        y_row0: usize,
        rows: u32,
    ) -> Result<(), VkError> {
        if m.kind == WKind::F32 {
            return self.mv_chunk_f32_at(rec, m, x, x_row0, y, y_row0, rows);
        }
        let cs = &self.csc;
        self.quantize_chunk_range(rec, x, x_row0, rows, m.cols, m.kind)?;
        let w = Bind::range(m.buffer, m.offset, m.len);
        let y_bind = Bind::range(
            y,
            (y_row0 * m.rows * 4) as u64,
            (rows as usize * m.rows * 4) as u64,
        );
        match m.kind {
            WKind::Q8_0 => {
                let nb = m.cols / 32;
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(nb as u32).to_le_bytes());
                if m.rows <= 512 && nb >= 64 {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0_split,
                        &[w, Bind::all(&cs.act_q), Bind::all(&cs.act_d), y_bind],
                        &push,
                        [m.rows as u32, rows, 1],
                    )
                } else {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.matvec_q8_0,
                        &[w, Bind::all(&cs.act_q), Bind::all(&cs.act_d), y_bind],
                        &push,
                        [(m.rows as u32).div_ceil(64).max(1), rows, 1],
                    )
                }
            }
            WKind::Quant(kind) => {
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                push.extend_from_slice(&kind.to_le_bytes());
                push.extend_from_slice(&rows.to_le_bytes());
                run(
                    &self.vk,
                    rec,
                    &self.pipes.kquant_t,
                    &[
                        w,
                        Bind::all(&cs.act_q),
                        Bind::all(&cs.act_d),
                        y_bind,
                        Bind::all(&self.sc.kvt),
                    ],
                    &push,
                    [(m.rows as u32).div_ceil(8).max(1), rows, 1],
                )
            }
            WKind::F32 => self.mv_chunk_f32_at(rec, m, x, x_row0, y, y_row0, rows),
        }
    }

    /// Batched QSA query side for the sparse suffix (`s0..rows`) of a prompt chunk: one `q_proj` matvec, one batched
    /// per-head RMS norm + rope, one `qsa_score_rows` launch and one `qsa_select_rows` launch (one workgroup per
    /// sparse token), writing `cs.qsa_cells`. Returns the number of sparse rows.
    #[allow(
        clippy::too_many_arguments,
        reason = "indexer weights, shape, row range and the recorder are all in scope"
    )]
    fn qsa_sparse_cells_batch(
        &self,
        rec: &mut Recorder,
        q: &QsaW,
        hp: &Hp4,
        base_pos: u32,
        rows: u32,
        s0: usize,
    ) -> Result<usize, VkError> {
        let n_sp = rows as usize - s0;
        if n_sp == 0 {
            return Ok(0);
        }
        let cs = &self.csc;
        let n_sp_u = n_sp as u32;
        let qdim = q.n_head * q.dim;
        let cs_len = hp.n_rot.max(1);
        self.mv_chunk_any_at(
            rec,
            &q.q_proj.as_ref(),
            &cs.cur,
            s0,
            &cs.qsa_qraw,
            s0,
            n_sp_u,
        )?;
        let off = (s0 * qdim * 4) as u64;
        let len = (n_sp * qdim * 4) as u64;
        let heads_rows = (n_sp * q.n_head) as u32;
        let mut push = Vec::new();
        for w in [q.dim as u32, heads_rows, hp.eps.to_bits()] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.rmsnorm,
            &[
                Bind::range(&cs.qsa_qraw, off, len),
                Bind::all(&q.q_norm),
                Bind::range(&cs.qsa_qn0, off, len),
            ],
            &push,
            [heads_rows, 1, 1],
        )?;
        let qcs_off = (s0 * cs_len * 4) as u64;
        let qcs_len = (n_sp * cs_len * 4) as u64;
        let mut push = Vec::new();
        for w in [
            q.n_head as u32,
            q.dim as u32,
            hp.n_rot as u32,
            qdim as u32,
            0u32,
            n_sp_u,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.rope,
            &[
                Bind::range(&cs.qsa_qn0, off, len),
                Bind::range(&cs.qsa_q_cs, qcs_off, qcs_len),
                Bind::range(&cs.qsa_qn, off, len),
            ],
            &push,
            [((n_sp * qdim) as u32).div_ceil(64).max(1), 1, 1],
        )?;
        let cells0 = base_pos + s0 as u32 + 1;
        let ratio = q.ratio as u32;
        let max_nb = (cells0 + n_sp_u - 1) / ratio;
        let score_stride = cs.qsa_score_stride as u32;
        let cells_stride = cs.qsa_cells_stride as u32;
        let mut push = Vec::new();
        for w in [
            q.n_head as u32,
            q.dim as u32,
            ratio,
            cells0,
            score_stride,
            0u32,
            0u32,
            0u32,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        let score_pipe = if self.cpu.hp.n_embd >= 1024 && q.dim == 128 {
            &self.pipes.qsa_score_rows_fast
        } else {
            &self.pipes.qsa_score_rows
        };
        run(
            &self.vk,
            rec,
            score_pipe,
            &[
                Bind::range(&cs.qsa_qn, off, len),
                Bind::all(&q.pooled),
                Bind::all(&cs.qsa_scores),
            ],
            &push,
            [max_nb.div_ceil(64).max(1), n_sp_u, 1],
        )?;
        let width = (q.top_k + q.ratio - 1) as u32;
        let mut push = Vec::new();
        for w in [
            cells0,
            ratio,
            width,
            score_stride,
            cells_stride,
            0u32,
            0u32,
            0u32,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.qsa_select_rows,
            &[Bind::all(&cs.qsa_scores), Bind::all(&cs.qsa_cells)],
            &push,
            [n_sp_u, 1, 1],
        )?;
        self.qsa_selections
            .fetch_add(n_sp as u64, Ordering::Relaxed);
        Ok(n_sp)
    }

    /// Batched row attention over a non-f32 KV cache (int8/q4/k8v4/f16) for the production GQA shape (hd 256, 8
    /// query heads per KV head): `attention_quant_cells_gqa_rows` in batches up to the score scratch capacity. In
    /// dense mode rows `q_row0..q_row0+rows` are sequence positions `base_pos + row`; in sparse mode their selected
    /// cell lists start at `cells_row0` with `cells_stride` words per row.
    #[allow(
        clippy::too_many_arguments,
        reason = "shape, row range, dense/sparse mode and KV buffers are all in scope"
    )]
    fn attention_quant_rows_batch(
        &self,
        rec: &mut Recorder,
        hp: &Hp4,
        kc: &Buffer,
        vc: &Buffer,
        ks: Option<&Buffer>,
        vs: Option<&Buffer>,
        q_row0: usize,
        cells_row0: usize,
        rows: u32,
        dense: bool,
        base_pos: u32,
        stride: u32,
        cells_stride: usize,
    ) -> Result<(), VkError> {
        if rows == 0 {
            return Ok(());
        }
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let qhd = nh * hd;
        let per_row = (nh * stride as usize).max(1);
        let cap = self.csc.cells_scores.size() as usize / 4;
        let batch = (cap / per_row).clamp(1, rows as usize);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let k_kind = match self.kv {
            KvKind::F16 => 2u32,
            KvKind::Q4 => 1u32,
            _ => 0u32,
        };
        let v_kind = match self.kv {
            KvKind::F16 => 2u32,
            KvKind::Int8 => 0u32,
            _ => 1u32,
        };
        let zero = &self.sc.zero;
        let ks_b = ks.unwrap_or(zero);
        let vs_b = vs.unwrap_or(zero);
        let mut r0 = 0usize;
        while r0 < rows as usize {
            let tl = (rows as usize - r0).min(batch) as u32;
            let qr = q_row0 + r0;
            let q_bind = Bind::range(
                &self.csc.qrot,
                (qr * qhd * 4) as u64,
                (tl as usize * qhd * 4) as u64,
            );
            let o_bind = Bind::range(
                &self.csc.attn,
                (qr * qhd * 4) as u64,
                (tl as usize * qhd * 4) as u64,
            );
            let cells_bind = if dense {
                Bind::all(zero)
            } else {
                Bind::range(
                    &self.csc.qsa_cells,
                    ((cells_row0 + r0) * cells_stride * 4) as u64,
                    (tl as usize * cells_stride * 4) as u64,
                )
            };
            let pos0 = if dense {
                base_pos + (q_row0 + r0) as u32
            } else {
                0
            };
            let mut push = Vec::new();
            for w in [nh as u32, nkv as u32, hd as u32, stride] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            push.extend_from_slice(&pos0.to_le_bytes());
            push.extend_from_slice(&stride.to_le_bytes());
            push.extend_from_slice(&scale.to_le_bytes());
            for w in [k_kind, v_kind, u32::from(dense)] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            run(
                &self.vk,
                rec,
                &self.pipes.attention_quant_cells_gqa_rows,
                &[
                    q_bind,
                    Bind::all(kc),
                    Bind::all(vc),
                    Bind::all(&self.csc.cells_scores),
                    o_bind,
                    cells_bind,
                    Bind::all(ks_b),
                    Bind::all(vs_b),
                ],
                &push,
                [nkv as u32, tl, 1],
            )?;
            r0 += tl as usize;
        }
        Ok(())
    }

    /// Sparse QSA attention for a production-width non-f32 KV chunk through the cooperative-matrix kernels: `q_pack`
    /// of the chunk's rotated queries, then per batch of rows `qsa_attn_cells_coop_qk`, `qsa_attn_softmax_f16` and
    /// `qsa_attn_cells_coop_pv`. Returns the number of sparse rows.
    #[allow(
        clippy::too_many_arguments,
        reason = "shape, row range, KV cache and scales are all in scope"
    )]
    fn qsa_sparse_coop_batch(
        &self,
        rec: &mut Recorder,
        q: &QsaW,
        hp: &Hp4,
        base_pos: u32,
        rows: u32,
        s0: usize,
        kc: &Buffer,
        vc: &Buffer,
        ks: Option<&Buffer>,
        vs: Option<&Buffer>,
    ) -> Result<usize, VkError> {
        let n_sp = self.qsa_sparse_cells_batch(rec, q, hp, base_pos, rows, s0)?;
        if n_sp == 0 {
            return Ok(0);
        }
        let cs = &self.csc;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let qhd = nh * hd;
        let g = nh / nkv;
        let rpad = (rows as usize * g).next_multiple_of(128) + 16;
        let mut push = Vec::new();
        for w in [nh as u32, nkv as u32, hd as u32, rows, rpad as u32] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            rec,
            &self.pipes.q_pack,
            &[Bind::all(&cs.qrot), Bind::all(&cs.qg)],
            &push,
            [((nkv * rpad * hd) as u32).div_ceil(256), 1, 1],
        )?;
        let width = q.top_k + q.ratio - 1;
        let n_sel = width as u32;
        let cells_stride = cs.qsa_cells_stride as u32;
        let score_stride = width.next_multiple_of(16);
        let tiles = width.div_ceil(16) as u32;
        let per_row = nh * score_stride;
        let cap = cs.cells_scores.size() as usize / 4;
        let batch = (cap / per_row).clamp(1, n_sp);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let k_kind = match self.kv {
            KvKind::F16 => 2u32,
            KvKind::Q4 => 1u32,
            _ => 0u32,
        };
        let v_kind = match self.kv {
            KvKind::F16 => 2u32,
            KvKind::Int8 => 0u32,
            _ => 1u32,
        };
        let zero = &self.sc.zero;
        let ks_b = ks.unwrap_or(zero);
        let vs_b = vs.unwrap_or(zero);
        let mut r0 = 0usize;
        while r0 < n_sp {
            let tl = (n_sp - r0).min(batch) as u32;
            let qr = s0 + r0;
            let cells_off = (r0 * cells_stride as usize * 4) as u64;
            let cells_len = (tl as usize * cells_stride as usize * 4) as u64;
            let mut push = Vec::new();
            for w in [
                nh as u32,
                nkv as u32,
                hd as u32,
                qr as u32,
                cells_stride,
                n_sel,
                score_stride as u32,
                rpad as u32,
                k_kind,
            ] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            push.extend_from_slice(&scale.to_bits().to_le_bytes());
            run(
                &self.vk,
                rec,
                &self.pipes.qsa_attn_cells_coop_qk,
                &[
                    Bind::all(&cs.qg),
                    Bind::all(kc),
                    Bind::range(&cs.qsa_cells, cells_off, cells_len),
                    Bind::all(&cs.cells_scores),
                    Bind::all(ks_b),
                ],
                &push,
                [tiles.div_ceil(4), nkv as u32, tl],
            )?;
            let mut push = Vec::new();
            for w in [nh as u32, n_sel, score_stride as u32, 0u32] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            run(
                &self.vk,
                rec,
                &self.pipes.qsa_attn_softmax_f16,
                &[
                    Bind::all(&cs.cells_scores),
                    Bind::all(&cs.cells_probs),
                    Bind::all(&cs.qsa_sums),
                ],
                &push,
                [tl, nh as u32, 1],
            )?;
            let mut push = Vec::new();
            for w in [
                nh as u32,
                nkv as u32,
                hd as u32,
                n_sel,
                cells_stride,
                score_stride as u32,
                v_kind,
                0u32,
            ] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            run(
                &self.vk,
                rec,
                &self.pipes.qsa_attn_cells_coop_pv,
                &[
                    Bind::all(&cs.cells_probs),
                    Bind::all(vc),
                    Bind::range(&cs.qsa_cells, cells_off, cells_len),
                    Bind::all(vs_b),
                    Bind::all(&cs.qsa_sums),
                    Bind::range(
                        &cs.attn,
                        (qr * qhd * 4) as u64,
                        (tl as usize * qhd * 4) as u64,
                    ),
                ],
                &push,
                [nkv as u32, tl, 1],
            )?;
            r0 += tl as usize;
        }
        Ok(n_sp)
    }

    /// Batched QSA rows for the sparse suffix (`s0..rows`) of an f32-KV prompt chunk: the cell selection plus tiled
    /// `attention_cells_rows` launches over the selected cell lists.
    #[allow(
        clippy::too_many_arguments,
        reason = "shape, row range and KV cache are all in scope"
    )]
    fn qsa_sparse_batch(
        &self,
        rec: &mut Recorder,
        q: &QsaW,
        hp: &Hp4,
        base_pos: u32,
        rows: u32,
        s0: usize,
        kc: &Buffer,
        vc: &Buffer,
    ) -> Result<(), VkError> {
        let n_sp = self.qsa_sparse_cells_batch(rec, q, hp, base_pos, rows, s0)?;
        if n_sp == 0 {
            return Ok(());
        }
        let cs = &self.csc;
        let width = (q.top_k + q.ratio - 1) as u32;
        let cells_stride = cs.qsa_cells_stride as u32;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let qhd = nh * hd;
        let width_us = width as usize;
        let per_row = (nh * width_us).max(1);
        let cap = cs.cells_scores.size() as usize / 4;
        let batch = (cap / per_row).clamp(1, n_sp);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut r0 = 0usize;
        while r0 < n_sp {
            let tl = (n_sp - r0).min(batch);
            let qrow = s0 + r0;
            let q_bind = Bind::range(&cs.qrot, (qrow * qhd * 4) as u64, (tl * qhd * 4) as u64);
            let o_bind = Bind::range(&cs.attn, (qrow * qhd * 4) as u64, (tl * qhd * 4) as u64);
            let cells_bind = Bind::range(
                &cs.qsa_cells,
                (r0 * cells_stride as usize * 4) as u64,
                (tl * cells_stride as usize * 4) as u64,
            );
            let mut push = Vec::new();
            for w in [nh as u32, nkv as u32, hd as u32, width, cells_stride] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            push.extend_from_slice(&scale.to_le_bytes());
            for w in [0u32, 0u32] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            let production = hd == 256 && self.cpu.hp.n_embd >= 1024;
            let (cells_pipe, grid_x) = if production && nh == nkv * 8 {
                (&self.pipes.attention_cells_gqa, nkv as u32)
            } else if production {
                (&self.pipes.attention_cells_fast, nh as u32)
            } else {
                (&self.pipes.attention_cells_rows, nh as u32)
            };
            run(
                &self.vk,
                rec,
                cells_pipe,
                &[
                    q_bind,
                    Bind::all(kc),
                    Bind::all(vc),
                    Bind::all(&cs.cells_scores),
                    o_bind,
                    cells_bind,
                ],
                &push,
                [grid_x, tl as u32, 1],
            )?;
            r0 += tl;
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shape, stream counts and the recorder are all in scope"
    )]
    fn ple_apply(
        &self,
        rec: &mut Recorder,
        p: &PleW,
        _emb: &[f32],
        e: usize,
        hc: usize,
        he: usize,
        eps: f32,
    ) -> Result<(), VkError> {
        self.mv(rec, &p.key, &self.sc.ple_emb, Bind::all(&self.sc.ple_key))?;
        self.mv(
            rec,
            &p.value,
            &self.sc.ple_emb,
            Bind::all(&self.sc.ple_value),
        )?;
        // per-stream norms of the key and of the stream (query)
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&eps.to_le_bytes());
        push.extend_from_slice(&0f32.to_bits().to_le_bytes());
        run(
            &self.vk,
            rec,
            &self.pipes.hc_norm,
            &[
                Bind::all(&self.sc.ple_key),
                Bind::all(&p.norm_key),
                Bind::all(&self.sc.ple_key_n),
            ],
            &push,
            [hc as u32, 1, 1],
        )?;
        run(
            &self.vk,
            rec,
            &self.pipes.hc_norm,
            &[
                Bind::all(&self.sc.res),
                Bind::all(&p.norm_query),
                Bind::all(&self.sc.ple_query_n),
            ],
            &push,
            [hc as u32, 1, 1],
        )?;
        let mut push = Vec::new();
        push.extend_from_slice(&(hc as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&(1.0f32 / (e as f32).sqrt()).to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        run(
            &self.vk,
            rec,
            &self.pipes.ple_gate,
            &[
                Bind::all(&self.sc.ple_key_n),
                Bind::all(&self.sc.ple_query_n),
                Bind::all(&self.sc.ple_value),
                Bind::all(&self.sc.ple_gated),
                Bind::all(&self.sc.ple_gates),
            ],
            &push,
            [hc as u32, 1, 1],
        )?;
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&eps.to_le_bytes());
        push.extend_from_slice(&0f32.to_bits().to_le_bytes());
        run(
            &self.vk,
            rec,
            &self.pipes.hc_norm,
            &[
                Bind::all(&self.sc.ple_gated),
                Bind::all(&p.norm_conv),
                Bind::all(&self.sc.ple_gated_n),
            ],
            &push,
            [hc as u32, 1, 1],
        )?;
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(p.kern as u32).to_le_bytes());
        push.extend_from_slice(&(p.dil as u32).to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        run(
            &self.vk,
            rec,
            &self.pipes.ple_conv,
            &[
                Bind::all(&p.hist),
                Bind::all(&self.sc.ple_gated_n),
                Bind::all(&p.conv_w),
                Bind::all(&self.sc.ple_gated),
                Bind::all(&self.sc.res),
                Bind::all(&self.sc.ple_conv_out),
            ],
            &push,
            [(he as u32).div_ceil(64), 1, 1],
        )?;
        Ok(())
    }

    /// Whether the production fused HC combine + norm + Q8_0 path can run for this layer's two HC blocks.
    fn hc_fused_ok(&self, l: &LayerW, hp: &Hp4) -> bool {
        let (e, hc, he) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc);
        let down_ok = |m: &Mat| {
            let r = m.as_ref();
            r.kind == WKind::Q8_0 && r.cols == he
        };
        let inject_ok = |m: &Option<Mat>| {
            m.as_ref().is_some_and(|m| {
                let r = m.as_ref();
                r.kind == WKind::Q8_0 && r.cols == he
            })
        };
        self.cpu.hp.n_embd >= 1024
            && e <= 2048
            && e.is_multiple_of(32)
            && he == hc * e
            && down_ok(&l.hc_attn.down)
            && down_ok(&l.hc_ffn.down)
            && inject_ok(&l.hc_attn.inject)
            && inject_ok(&l.hc_ffn.inject)
    }

    /// Whether layer `il`'s MoE output is fused into the next layer's HC attention combine (or the output head's
    /// combine for the last layer) instead of materialising `ffn`: the consumer runs `hc_combine_norm_q8` with the
    /// production shapes and the source layer's routed experts go through the indexed slot kernels.
    fn fuses_moe_combine(&self, il: usize, hp: &Hp4) -> bool {
        if self.cpu_experts != 0
            || hp.n_embd < 1024
            || self
                .indexed_expert_kinds(&self.w.layers[il].moe, hp)
                .is_none()
        {
            return false;
        }
        let he = hp.n_embd * hp.hc;
        if il + 1 < hp.n_layer {
            let next = &self.w.layers[il + 1];
            // The PLE layer applies the previous combine standalone (with the raw inject projection) before PLE runs.
            next.ple.is_none() && self.hc_fused_ok(next, hp)
        } else {
            let head = self.w.head.down.as_ref();
            self.w
                .layers
                .last()
                .is_some_and(|l| self.hc_fused_ok(l, hp))
                && head.kind == WKind::Q8_0
                && head.cols == he
        }
    }

    fn moe_combine_view(&self, il: usize, hp: &Hp4) -> MoeCombine<'_> {
        MoeCombine {
            down: &self.sc.down_out,
            wts: self.w.layers[il].moe.wts.buffer(),
            shared_out: &self.sc.shared_out,
            shared_z: &self.sc.shared_z,
            k: hp.n_expert_used as u32,
            has_sh: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_norm_read(
        &self,
        rec: &mut Recorder,
        norm: &Buffer,
        down: &Mat,
        up: &Mat,
        inject: Option<(&Mat, &Buffer)>,
        e: usize,
        hc: usize,
        he: usize,
        rank: usize,
        eps: f32,
        inv: f32,
        q8_target: Option<(&Buffer, &Buffer)>,
        transform_inject: bool,
        combine: Option<(&Buffer, &Buffer, bool)>,
        moe_combine: Option<MoeCombine<'_>>,
    ) -> Result<(), VkError> {
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&eps.to_le_bytes());
        push.extend_from_slice(&inv.to_le_bytes());
        let down_ref = down.as_ref();
        let inj_ref = inject.map(|(m, _)| m.as_ref());
        let fused_q8 = self.cpu.hp.n_embd >= 1024
            && down_ref.kind == WKind::Q8_0
            && down_ref.cols == he
            && he == hc * e
            && e <= 2048
            && e.is_multiple_of(32)
            && inj_ref.is_none_or(|ir| ir.kind == WKind::Q8_0 && ir.cols == down_ref.cols);
        let mut cached = None;
        let mut early_inject = false;
        let norm_q8_binds = [
            Bind::all(&self.sc.res),
            Bind::all(norm),
            Bind::all(&self.sc.xn),
            Bind::all(&self.sc.act_q2),
            Bind::all(&self.sc.act_d2),
        ];
        if fused_q8 {
            if let Some((block_out, inject_vals, w_ready)) = combine {
                if let Some(m) = moe_combine.filter(|_| w_ready) {
                    let mut mp = Vec::with_capacity(32);
                    for w in [
                        he as u32,
                        e as u32,
                        eps.to_bits(),
                        inv.to_bits(),
                        m.k,
                        u32::from(m.has_sh),
                        0u32,
                        0u32,
                    ] {
                        mp.extend_from_slice(&w.to_le_bytes());
                    }
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.hc_combine_moe_norm_q8,
                        &[
                            Bind::all(&self.sc.res),
                            Bind::all(norm),
                            Bind::all(&self.sc.xn),
                            Bind::all(&self.sc.act_q2),
                            Bind::all(&self.sc.act_d2),
                            Bind::all(m.down),
                            Bind::all(m.wts),
                            Bind::all(m.shared_out),
                            Bind::all(m.shared_z),
                            Bind::all(inject_vals),
                        ],
                        &mp,
                        [hc as u32, 1, 1],
                    )?;
                } else if w_ready {
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.hc_combine_norm_q8,
                        &[
                            Bind::all(&self.sc.res),
                            Bind::all(norm),
                            Bind::all(&self.sc.xn),
                            Bind::all(&self.sc.act_q2),
                            Bind::all(&self.sc.act_d2),
                            Bind::all(block_out),
                            Bind::all(inject_vals),
                        ],
                        &push,
                        [hc as u32, 1, 1],
                    )?;
                } else {
                    self.hc_combine(rec, block_out, inject_vals, e, hc, he, inv)?;
                    run(
                        &self.vk,
                        rec,
                        &self.pipes.hc_norm_q8,
                        &norm_q8_binds,
                        &push,
                        [hc as u32, 1, 1],
                    )?;
                }
            } else {
                run(
                    &self.vk,
                    rec,
                    &self.pipes.hc_norm_q8,
                    &norm_q8_binds,
                    &push,
                    [hc as u32, 1, 1],
                )?;
            }
            if let Some((inj, dst)) = inject {
                // The inject projection shares the quantised activation with the down projection; the paired kernel
                // reads the activation words once for both matrices and one barrier publishes both outputs.
                let inj_ref = inj.as_ref();
                self.mv_ref_preq_pair(
                    rec,
                    &down_ref,
                    Bind::all(&self.sc.lo),
                    &inj_ref,
                    Bind::all(dst),
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                    ActFmt::Q8_0,
                    true,
                )?;
                early_inject = true;
            } else {
                self.mv_ref_preq(
                    rec,
                    &down_ref,
                    Bind::all(&self.sc.lo),
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                    ActFmt::Q8_0,
                    true,
                )?;
            }
            cached = Some(ActFmt::Q8_0);
        } else {
            if let Some((block_out, inject_vals, _)) = combine {
                self.hc_combine(rec, block_out, inject_vals, e, hc, he, inv)?;
            }
            let norm_pipe = if self.cpu.hp.n_embd >= 1024 {
                &self.pipes.hc_norm_fast
            } else {
                &self.pipes.hc_norm
            };
            run(
                &self.vk,
                rec,
                norm_pipe,
                &[
                    Bind::all(&self.sc.res),
                    Bind::all(norm),
                    Bind::all(&self.sc.xn),
                ],
                &push,
                [hc as u32, 1, 1],
            )?;
            let share_xn = inj_ref.is_some_and(|ir| {
                ir.cols == down_ref.cols
                    && act_fmt(ir.kind).is_some()
                    && act_fmt(ir.kind) == act_fmt(down_ref.kind)
            });
            if share_xn
                && let Some(fmt) = self.quantize_act(
                    rec,
                    &self.sc.xn,
                    down_ref.cols,
                    down_ref.kind,
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                )?
            {
                self.mv_ref_preq(
                    rec,
                    &down_ref,
                    Bind::all(&self.sc.lo),
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                    fmt,
                    true,
                )?;
                cached = Some(fmt);
            }
            if cached.is_none() {
                self.mv_ref(rec, &down_ref, &self.sc.xn, Bind::all(&self.sc.lo))?;
            }
        }
        let mut push = Vec::new();
        push.extend_from_slice(&(rank as u32).to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        push.extend_from_slice(&0f32.to_bits().to_le_bytes());
        push.extend_from_slice(&inv.to_le_bytes());
        let up_ref = up.as_ref();
        let flag = if transform_inject {
            1.0f32.to_bits()
        } else {
            0u32
        };
        let fuse_up_gate = self.cpu.hp.n_embd >= 1024
            && rank == 256
            && hc == 4
            && e.is_multiple_of(32)
            && up_ref.kind == WKind::Q8_0
            && up_ref.cols == rank
            && up_ref.rows == hc * e
            && up_ref.rows > 512
            && q8_target.is_some();
        if self.cpu.hp.n_embd >= 1024 && rank == 256 && up_ref.kind == WKind::Q8_0 {
            if fuse_up_gate && let Some((q_buf, d_buf)) = q8_target {
                let inj_buf = inject.map(|(_, dst)| dst).unwrap_or(&self.sc.zero);
                let mut up_push = Vec::with_capacity(16);
                for w in [e as u32, inv.to_bits(), flag, 0u32] {
                    up_push.extend_from_slice(&w.to_le_bytes());
                }
                let w = Bind::range(up_ref.buffer, up_ref.offset, up_ref.len);
                run(
                    &self.vk,
                    rec,
                    &self.pipes.matvec_q8_0_up_gate,
                    &[
                        w,
                        Bind::all(&self.sc.lo),
                        Bind::all(&self.sc.xn),
                        Bind::all(&self.sc.cur),
                        Bind::all(q_buf),
                        Bind::all(d_buf),
                        Bind::all(inj_buf),
                    ],
                    &up_push,
                    [(e as u32 / 32).max(1), 1, 1],
                )?;
            } else {
                run(
                    &self.vk,
                    rec,
                    &self.pipes.hc_silu_q8,
                    &[
                        Bind::all(&self.sc.lo),
                        Bind::all(&self.sc.act_q),
                        Bind::all(&self.sc.act_d),
                    ],
                    &push,
                    [1, 1, 1],
                )?;
                self.mv_ref_preq(
                    rec,
                    &up_ref,
                    Bind::all(&self.sc.hcgate),
                    &self.sc.act_q,
                    &self.sc.act_d,
                    ActFmt::Q8_0,
                    true,
                )?;
            }
        } else {
            run(
                &self.vk,
                rec,
                &self.pipes.hc_silu,
                &[Bind::all(&self.sc.lo)],
                &push,
                [(rank as u32).div_ceil(64).max(1), 1, 1],
            )?;
            self.mv(rec, up, &self.sc.lo, Bind::all(&self.sc.hcgate))?;
        }
        if !fuse_up_gate {
            let mut push = Vec::new();
            push.extend_from_slice(&(he as u32).to_le_bytes());
            push.extend_from_slice(&(e as u32).to_le_bytes());
            push.extend_from_slice(&flag.to_le_bytes());
            push.extend_from_slice(&inv.to_le_bytes());
            if let Some((q_buf, d_buf)) = q8_target
                && self.cpu.hp.n_embd >= 1024
            {
                let inj_buf = inject.map(|(_, dst)| dst).unwrap_or(&self.sc.zero);
                run(
                    &self.vk,
                    rec,
                    &self.pipes.hc_gate_q8,
                    &[
                        Bind::all(&self.sc.xn),
                        Bind::all(&self.sc.hcgate),
                        Bind::all(&self.sc.cur),
                        Bind::all(q_buf),
                        Bind::all(d_buf),
                        Bind::all(inj_buf),
                    ],
                    &push,
                    [(e as u32).div_ceil(64).max(1), 1, 1],
                )?;
            } else {
                run(
                    &self.vk,
                    rec,
                    &self.pipes.hc_gate,
                    &[
                        Bind::all(&self.sc.xn),
                        Bind::all(&self.sc.hcgate),
                        Bind::all(&self.sc.cur),
                    ],
                    &push,
                    [(e as u32).div_ceil(64).max(1), 1, 1],
                )?;
            }
        }
        if !early_inject && let Some((inj, dst)) = inject {
            let ir = inj.as_ref();
            if let Some(fmt) = cached
                && ir.cols == down_ref.cols
            {
                self.mv_ref_preq(
                    rec,
                    &ir,
                    Bind::all(dst),
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                    fmt,
                    true,
                )?;
            } else {
                self.mv_ref(rec, &ir, &self.sc.xn, Bind::all(dst))?;
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "shape, stream counts and the recorder are all in scope"
    )]
    fn hc_combine(
        &self,
        rec: &mut Recorder,
        block: &Buffer,
        inject: &Buffer,
        e: usize,
        hc: usize,
        he: usize,
        inv: f32,
    ) -> Result<(), VkError> {
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&inv.to_le_bytes());
        push.extend_from_slice(&1u32.to_le_bytes());
        run(
            &self.vk,
            rec,
            &self.pipes.hc_combine,
            &[Bind::all(&self.sc.res), Bind::all(block), Bind::all(inject)],
            &push,
            [(he as u32).div_ceil(64), 1, 1],
        )?;
        let _ = hc;
        Ok(())
    }

    /// Counts one routed use per selected expert of layer `il` (all selected experts, including any the CPU pool
    /// ran).
    fn count_routes(&self, il: usize, ids: &[usize]) {
        let nexp = self.w.layers[il].moe.expert.nexp;
        let mut rc = self.route_counts.borrow_mut();
        let base = il * nexp;
        for &id in ids {
            if id < nexp && base + id < rc.len() {
                rc[base + id] += 1;
            }
        }
    }

    /// Updates the LRU ticks (and optionally the hit/miss counters) of an already-resident selection without the
    /// slot-search machinery of [`Self::ensure_experts_inner`], which the decode fast paths call for every layer.
    fn touch_resident(&self, il: usize, ids: &[usize], count_hits: bool) {
        let nexp = self.w.layers[il].moe.expert.nexp;
        let base = il * nexp;
        let mut c = self.cache.borrow_mut();
        let mut tick = c.tick;
        for &id in ids {
            if id >= nexp {
                continue;
            }
            if let Some(slot) = c.slot_of[base + id] {
                tick += 1;
                c.used[slot] = tick;
                if count_hits {
                    c.hits += 1;
                }
            } else if count_hits {
                c.misses += 1;
            }
        }
        c.tick = tick;
    }

    /// Makes every selected expert of layer `il` resident in the slot store (a miss evicts the least recently used
    /// slot not selected now; all misses of the layer are uploaded in one submission) and updates the LRU ticks and
    /// request counters.
    fn ensure_experts(&self, il: usize, ids: &[usize], count_stats: bool) -> Result<(), VkError> {
        self.ensure_experts_inner(il, ids, ids, count_stats, None, 0, None)
            .map(|_| ())
    }

    fn dummy_addr_bytes(&self) -> [u8; 24] {
        let d = self.dummy_expert.device_address().to_le_bytes();
        let mut b = [0u8; 24];
        for k in 0..3 {
            b[k * 8..k * 8 + 8].copy_from_slice(&d);
        }
        b
    }

    /// Rewrites `expert_addrs` from the slot pool: the resident experts' three matrix addresses, every other
    /// (layer, expert) pointing at the zero dummy matrix. Used after a resize or an error that dropped the mappings.
    fn rebuild_expert_addrs(&self) -> Result<(), VkError> {
        let dummy = self.dummy_addr_bytes();
        let total = {
            let c = self.cache.borrow();
            c.total_experts
        };
        let mut data = vec![0u8; (total * 24).max(24)];
        for i in 0..total {
            data[i * 24..i * 24 + 24].copy_from_slice(&dummy);
        }
        {
            let c = self.cache.borrow();
            for slot in 0..c.capacity {
                let Some((l, e)) = c.slot_contents[slot] else {
                    continue;
                };
                let Some(a) = c.slot_addresses(slot) else {
                    continue;
                };
                let flat = l as usize * c.n_expert + e as usize;
                if flat * 24 + 24 <= data.len() {
                    for (j, addr) in a.iter().enumerate() {
                        data[flat * 24 + j * 8..flat * 24 + j * 8 + 8]
                            .copy_from_slice(&addr.to_le_bytes());
                    }
                }
            }
        }
        self.expert_addrs.borrow_mut().write(0, &data)
    }

    /// Selects how much of the profile ranking stays pinned for the current call. Chunk prefill of 64+ rows pins
    /// 95% so the hottest experts survive the sequential layer scan (2,060-token prefill and the 64k run are
    /// dominated by those cross-chunk hits); short prefill chunks (below 64 rows) pin 50%, keeping half the pool for
    /// their own cold experts so a repeated prompt stays resident (at 95% the repeated 8-token prefill re-missed its
    /// cold experts and took 125 ms instead of 38 ms). Decode pins nothing: pure LRU beat the static half pin on both
    /// workloads (real 8k prompt at 6 GiB: 44.9 -> 35.0 misses/token and 53.3 -> 57.4 tok/s; the 300-token synthetic
    /// workload at 9 GiB: 11.4 -> 10.4 misses/token and ~76.9 -> ~77.9 tok/s).
    fn set_pin_high(&self, high: bool, decode: bool) {
        let limits: Vec<usize> = {
            let c = self.cache.borrow();
            c.class_slots
                .iter()
                .map(|&cap| {
                    if decode {
                        0
                    } else if high {
                        cap * 95 / 100
                    } else {
                        cap / 2
                    }
                })
                .collect()
        };
        *self.pin_limit.borrow_mut() = limits;
    }

    /// As [`Self::ensure_experts`], but records the expert uploads into `rec` instead of submitting them on their own.
    /// The caller must have waited for earlier GPU work before calling (the slots it writes must not be in use) and must
    /// submit and wait for `rec` before another upload writes into the shared staging buffer.
    fn ensure_experts_into(
        &self,
        rec: &mut Recorder,
        il: usize,
        ids: &[usize],
        count_stats: bool,
    ) -> Result<(), VkError> {
        self.ensure_experts_inner(il, ids, ids, count_stats, Some(rec), 0, None)
            .map(|_| ())
    }

    /// As [`Self::ensure_experts_into`], but the experts' padded matrix bytes are already staged sequentially in the
    /// shared upload staging buffer by [`Self::stage_layer_experts_range`]; only the device copies into the slots are
    /// recorded. Requires the quant-only prefetch path (`all_quant` weights, host expert cache off).
    fn ensure_experts_prestaged_into(
        &self,
        rec: &mut Recorder,
        il: usize,
        ids: &[usize],
        count_stats: bool,
    ) -> Result<(), VkError> {
        let (total, prefixes) = self.expert_stage_layout(il);
        self.ensure_experts_inner(
            il,
            ids,
            ids,
            count_stats,
            Some(rec),
            0,
            Some((total, prefixes)),
        )
        .map(|_| ())
    }

    /// The padded per-expert byte layout of layer `il` in the expert staging buffer: `(total, [prefix; 3])`, where
    /// expert `id`'s matrix `j` starts at `id * total + prefix[j]` and holds `moe.geom.mats[j].per_expert` bytes.
    fn expert_stage_layout(&self, il: usize) -> (u64, [u64; 3]) {
        let moe = &self.w.layers[il].moe;
        let mut prefixes = [0u64; 3];
        let mut total = 0u64;
        for (j, m) in moe.geom.mats.iter().enumerate() {
            prefixes[j] = total;
            total = total.saturating_add(m.per_expert);
        }
        (total, prefixes)
    }

    /// Whether the layer-major prefill can prefetch whole layers of experts into the staging buffer: every layer's
    /// routed experts are k-quants (raw slices, no host preparation) and the slot store holds a whole layer.
    fn can_prefetch_experts(&self, hp: &Hp4) -> bool {
        let cache_fits_layers = {
            let c = self.cache.borrow();
            c.class_slots.iter().all(|&slots| slots >= hp.n_expert)
        };
        if !cache_fits_layers {
            return false;
        }
        self.w.layers.iter().all(|l| {
            l.moe
                .geom
                .mats
                .iter()
                .all(|m| matches!(m.kind, WKind::Quant(_)))
        })
    }

    /// Copies experts `start..end` of layer `il` from the GGUF pack into the shared upload staging buffer at the fixed
    /// layout of [`Self::expert_stage_layout`] (raw slices for the quant-only path, padded to each matrix's slot
    /// size). Host-side only; the caller records the device copies later with [`Self::ensure_experts_prestaged_into`].
    fn stage_layer_experts_range(
        &self,
        il: usize,
        start: usize,
        end: usize,
    ) -> Result<(), VkError> {
        let moe = &self.w.layers[il].moe;
        let nexp = moe.expert.nexp;
        if start > end || end > nexp {
            return Err(VkError::new(format!(
                "expert prefetch range {start}..{end} outside layer {il}'s {nexp} experts"
            )));
        }
        let (total, prefixes) = self.expert_stage_layout(il);
        let base = il * nexp;
        let resident: Vec<bool> = {
            let c = self.cache.borrow();
            (start..end)
                .map(|id| c.slot_of[base + id].is_some())
                .collect()
        };
        // Parts carry their absolute staging offsets: experts already resident in the slot pool keep their bytes (the
        // prestaged load skips them) and are not copied through the staging buffer.
        let mut parts: Vec<(u64, &[u8], u64)> = Vec::with_capacity((end - start) * 3);
        for id in start..end {
            if resident[id - start] {
                continue;
            }
            let mats = [
                raw_expert_slice(
                    self.set,
                    &moe.expert.gate,
                    moe.expert.e,
                    moe.expert.ff,
                    id,
                    nexp,
                )?,
                raw_expert_slice(
                    self.set,
                    &moe.expert.up,
                    moe.expert.e,
                    moe.expert.ff,
                    id,
                    nexp,
                )?,
                raw_expert_slice(
                    self.set,
                    &moe.expert.down,
                    moe.expert.ff,
                    moe.expert.e,
                    id,
                    nexp,
                )?,
            ];
            for (j, bytes) in mats.iter().enumerate() {
                let dst_len = moe.geom.mats[j].per_expert;
                if bytes.len() as u64 > dst_len {
                    return Err(VkError::new(format!(
                        "expert {id} matrix {j} has {} stored bytes, the slot holds {dst_len}",
                        bytes.len()
                    )));
                }
                let off = (id as u64)
                    .checked_mul(total)
                    .and_then(|v| v.checked_add(prefixes[j]))
                    .ok_or_else(|| VkError::new("expert staging offset overflows".into()))?;
                parts.push((off, bytes, dst_len));
            }
        }
        self.vk.stage_upload_parts_at(&parts)?;
        Ok(())
    }

    /// As [`Self::ensure_experts_into`], but loads only `ids` into the staging region starting at `stage_offset` while
    /// protecting the resident slots of every id in `protect_ids` (the layer's whole selection), and returns the end
    /// offset of the staging region it wrote. Callers staging several batches reserve the full layer total first.
    fn ensure_experts_into_at(
        &self,
        rec: &mut Recorder,
        il: usize,
        ids: &[usize],
        protect_ids: &[usize],
        count_stats: bool,
        stage_offset: u64,
    ) -> Result<u64, VkError> {
        self.ensure_experts_inner(
            il,
            ids,
            protect_ids,
            count_stats,
            Some(rec),
            stage_offset,
            None,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "layer, ids, protection set, stats, recorder, staging offset and prestaged layout are all in scope"
    )]
    fn ensure_experts_inner(
        &self,
        il: usize,
        ids: &[usize],
        protect_ids: &[usize],
        count_stats: bool,
        rec: Option<&mut Recorder>,
        stage_offset: u64,
        prestaged: Option<(u64, [u64; 3])>,
    ) -> Result<u64, VkError> {
        let moe = &self.w.layers[il].moe;
        let nexp = moe.expert.nexp;
        let mut uniq = Vec::with_capacity(ids.len());
        for &id in ids {
            if id >= nexp {
                return Err(VkError::new(format!(
                    "expert {id} outside layer {il}'s {nexp} experts"
                )));
            }
            if !uniq.contains(&id) {
                uniq.push(id);
            }
        }
        let base = il * nexp;
        let mut c = self.cache.borrow_mut();
        let mut protected = vec![false; c.capacity];
        let mut protected_slots: Vec<usize> = Vec::new();
        for &id in protect_ids {
            if id < nexp
                && let Some(slot) = c.slot_of[base + id]
                && !protected[slot]
            {
                protected[slot] = true;
                protected_slots.push(slot);
            }
        }
        let mut missing = Vec::new();
        for &id in &uniq {
            match c.slot_of[base + id] {
                Some(_) => {
                    if count_stats {
                        c.hits += 1;
                    }
                }
                None => {
                    if count_stats {
                        c.misses += 1;
                        c.read_bytes += moe.geom.stored_total;
                    }
                    missing.push(id);
                }
            }
        }
        enum Source<'a> {
            Owned { host: Arc<HostExpert> },
            Borrowed([&'a [u8]; 3]),
            Prestaged,
        }
        let mut pending: Vec<(usize, usize, Source<'_>)> = Vec::with_capacity(missing.len());
        let host_enabled = self.host_cache.borrow().enabled();
        let all_quant = moe
            .geom
            .mats
            .iter()
            .all(|m| matches!(m.kind, WKind::Quant(_)));
        let keep_flats: Vec<u32> = uniq
            .iter()
            .chain(protect_ids)
            .filter(|&&id| id < nexp)
            .map(|&id| (base + id) as u32)
            .collect();
        if host_enabled {
            self.host_cache.borrow_mut().relieve(&keep_flats);
        }
        let pin_limits = self.pin_limit.borrow();
        for &id in &missing {
            let slot = (0..c.capacity)
                .find(|&s| c.slot_contents[s].is_none() && !protected[s] && c.slot_fits(il, s))
                .or_else(|| {
                    let mut best: Option<(usize, u64)> = None;
                    let mut best_pinned: Option<(usize, u64)> = None;
                    for (s, &is_protected) in protected.iter().enumerate() {
                        if !is_protected
                            && c.slot_fits(il, s)
                            && let Some((ol, oe)) = c.slot_contents[s]
                        {
                            let used = c.used[s];
                            let old_class = c.layer_class.get(ol as usize).copied().unwrap_or(0);
                            let limit = pin_limits.get(old_class).copied().unwrap_or(0);
                            let is_pinned = self
                                .pin_rank
                                .get(ol as usize * nexp + oe as usize)
                                .is_some_and(|&rank| (rank as usize) < limit);
                            if is_pinned {
                                if best_pinned.is_none_or(|(_, best_used)| used < best_used) {
                                    best_pinned = Some((s, used));
                                }
                            } else if best.is_none_or(|(_, best_used)| used < best_used) {
                                best = Some((s, used));
                            }
                        }
                    }
                    best.or(best_pinned).map(|(s, _)| s)
                })
                .ok_or_else(|| {
                    VkError::new(format!(
                        "expert cache budget {} ({} slots, {} bytes per layer slot) cannot hold layer {il}'s selected experts",
                        c.budget,
                        c.capacity,
                        c.layer_slot_bytes(il)
                    ))
                })?;
            protected[slot] = true;
            protected_slots.push(slot);
            if prestaged.is_some() {
                pending.push((slot, id, Source::Prestaged));
                continue;
            }
            if host_enabled {
                let flat = (base + id) as u32;
                if let Some(host) = self.host_cache.borrow_mut().lookup(flat) {
                    for (j, m) in moe.geom.mats.iter().enumerate() {
                        if host.mats[j].len() as u64 > m.per_expert {
                            return Err(VkError::new(format!(
                                "expert {id} matrix {j} has {} host bytes, the slot holds {}",
                                host.mats[j].len(),
                                m.per_expert
                            )));
                        }
                    }
                    pending.push((slot, id, Source::Owned { host }));
                    continue;
                }
            }
            if all_quant {
                let mats = [
                    raw_expert_slice(
                        self.set,
                        &moe.expert.gate,
                        moe.expert.e,
                        moe.expert.ff,
                        id,
                        nexp,
                    )?,
                    raw_expert_slice(
                        self.set,
                        &moe.expert.up,
                        moe.expert.e,
                        moe.expert.ff,
                        id,
                        nexp,
                    )?,
                    raw_expert_slice(
                        self.set,
                        &moe.expert.down,
                        moe.expert.ff,
                        moe.expert.e,
                        id,
                        nexp,
                    )?,
                ];
                for (j, bytes) in mats.iter().enumerate() {
                    if bytes.len() as u64 > moe.geom.mats[j].per_expert {
                        return Err(VkError::new(format!(
                            "expert {id} matrix {j} has {} stored bytes, the slot holds {}",
                            bytes.len(),
                            moe.geom.mats[j].per_expert
                        )));
                    }
                }
                pending.push((slot, id, Source::Borrowed(mats)));
                continue;
            }
            let prep = [
                prep_rows(
                    self.set,
                    &moe.expert.gate,
                    moe.expert.e,
                    moe.expert.ff,
                    0,
                    Some((id, nexp)),
                )?,
                prep_rows(
                    self.set,
                    &moe.expert.up,
                    moe.expert.e,
                    moe.expert.ff,
                    0,
                    Some((id, nexp)),
                )?,
                prep_rows(
                    self.set,
                    &moe.expert.down,
                    moe.expert.ff,
                    moe.expert.e,
                    0,
                    Some((id, nexp)),
                )?,
            ];
            for (j, pm) in prep.iter().enumerate() {
                if pm.bytes.len() as u64 != moe.geom.mats[j].per_expert {
                    return Err(VkError::new(format!(
                        "expert {id} matrix {j} prepared {} bytes, the slot geometry expects {}",
                        pm.bytes.len(),
                        moe.geom.mats[j].per_expert
                    )));
                }
            }
            let mut it = prep.into_iter();
            let a = it
                .next()
                .ok_or_else(|| VkError::new("gate prep missing".into()))?;
            let b = it
                .next()
                .ok_or_else(|| VkError::new("up prep missing".into()))?;
            let d = it
                .next()
                .ok_or_else(|| VkError::new("down prep missing".into()))?;
            let host = Arc::new(HostExpert {
                bytes: (a.bytes.len() + b.bytes.len() + d.bytes.len()) as u64,
                mats: [a.bytes, b.bytes, d.bytes],
                raw: false,
            });
            pending.push((slot, id, Source::Owned { host }));
        }
        let mut end_offset = stage_offset;
        if !pending.is_empty() {
            if let Some((per_expert, prefixes)) = prestaged {
                let mut parts: Vec<(&Buffer, u64, u64, u64)> =
                    Vec::with_capacity(pending.len() * 3);
                for (slot, id, _) in &pending {
                    for (j, (len, &prefix)) in moe
                        .geom
                        .mats
                        .iter()
                        .map(|m| m.per_expert)
                        .zip(prefixes.iter())
                        .enumerate()
                    {
                        let Some((buf, off)) = c.dest(*slot, j) else {
                            return Err(VkError::new(format!(
                                "slot {slot} is outside the expert segments"
                            )));
                        };
                        let stage_off = (*id as u64)
                            .checked_mul(per_expert)
                            .and_then(|v| v.checked_add(prefix))
                            .ok_or_else(|| {
                                VkError::new("expert staging offset overflows".into())
                            })?;
                        parts.push((buf, off, stage_off, len));
                    }
                }
                let Some(rec) = rec else {
                    return Err(VkError::new(
                        "prestaged expert load needs a recorder".into(),
                    ));
                };
                if let Err(e) = self.vk.record_staged_copies(rec, &parts) {
                    c.clear_mappings();
                    drop(c);
                    let _ = self.rebuild_expert_addrs();
                    return Err(e);
                }
            } else {
                {
                    let mut parts: Vec<(&Buffer, u64, &[u8], u64)> =
                        Vec::with_capacity(pending.len() * 3);
                    let mut total = 0u64;
                    for (slot, _, source) in &pending {
                        for j in 0..3 {
                            let Some((buf, off)) = c.dest(*slot, j) else {
                                return Err(VkError::new(format!(
                                    "slot {slot} is outside the expert segments"
                                )));
                            };
                            let dst_len = moe.geom.mats[j].per_expert;
                            let data = match source {
                                Source::Owned { host, .. } => host.mats[j].as_slice(),
                                Source::Borrowed(mats) => mats[j],
                                Source::Prestaged => {
                                    return Err(VkError::new(
                                        "prestaged expert source without a staging layout".into(),
                                    ));
                                }
                            };
                            total = total.checked_add(dst_len).ok_or_else(|| {
                                VkError::new("expert staging size overflows".into())
                            })?;
                            parts.push((buf, off, data, dst_len));
                        }
                    }
                    let uploaded = match rec {
                        Some(rec) => {
                            if let Err(e) = self.vk.reserve_upload_staging(stage_offset + total) {
                                c.clear_mappings();
                                drop(c);
                                let _ = self.rebuild_expert_addrs();
                                return Err(e);
                            }
                            self.vk
                                .record_upload_many_padded_at(rec, stage_offset, &parts)
                        }
                        None => self
                            .vk
                            .upload_many_padded(&parts)
                            .map(|()| stage_offset + total),
                    };
                    match uploaded {
                        Ok(end) => end_offset = end,
                        Err(e) => {
                            // A partially written victim slot can no longer be trusted: drop all mappings so the next
                            // request reloads what it uses.
                            c.clear_mappings();
                            drop(c);
                            let _ = self.rebuild_expert_addrs();
                            return Err(e);
                        }
                    }
                }
            }
            let mut changed: Vec<(usize, [u64; 3])> = Vec::with_capacity(pending.len());
            let mut cleared: Vec<usize> = Vec::new();
            for (slot, id, _source) in pending {
                if let Some((ol, oe)) = c.slot_contents[slot] {
                    let old = ol as usize * nexp + oe as usize;
                    if c.slot_of[old] == Some(slot) {
                        c.slot_of[old] = None;
                    }
                    cleared.push(old);
                } else {
                    c.resident += 1;
                }
                c.slot_contents[slot] = Some((il as u16, id as u16));
                c.slot_of[base + id] = Some(slot);
                if let Some(addrs) = c.slot_addresses(slot) {
                    changed.push((base + id, addrs));
                }
            }
            c.bytes = c.resident_bytes();
            for &slot in &protected_slots {
                c.tick += 1;
                c.used[slot] = c.tick;
            }
            drop(c);
            let mut addrs = self.expert_addrs.borrow_mut();
            let dummy = self.dummy_addr_bytes();
            for flat in cleared {
                addrs.write(flat * 24, &dummy)?;
            }
            let mut bytes = [0u8; 24];
            for (flat, a) in changed {
                bytes[0..4].copy_from_slice(&(a[0] as u32).to_le_bytes());
                bytes[4..8].copy_from_slice(&((a[0] >> 32) as u32).to_le_bytes());
                bytes[8..12].copy_from_slice(&(a[1] as u32).to_le_bytes());
                bytes[12..16].copy_from_slice(&((a[1] >> 32) as u32).to_le_bytes());
                bytes[16..20].copy_from_slice(&(a[2] as u32).to_le_bytes());
                bytes[20..24].copy_from_slice(&((a[2] >> 32) as u32).to_le_bytes());
                addrs.write(flat * 24, &bytes)?;
            }
            return Ok(end_offset);
        }
        for &slot in &protected_slots {
            c.tick += 1;
            c.used[slot] = c.tick;
        }
        Ok(end_offset)
    }

    fn moe_experts(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        ids: &[usize],
        cpu_slots: &[usize],
    ) -> Result<(), VkError> {
        self.moe_routed(rec, il, hp, ids, cpu_slots, None)?;
        self.moe_shared(rec, il, hp)?;
        self.moe_combine(rec, il, hp)
    }

    /// The selected routed experts' FFN of layer `il` into their `down_out` slots; the slots in `cpu_slots` and those
    /// masked out of `mask` are skipped.
    fn moe_routed(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        ids: &[usize],
        cpu_slots: &[usize],
        mask: Option<&[bool]>,
    ) -> Result<(), VkError> {
        let e = hp.n_embd;
        let m = &self.w.layers[il].moe;
        let gate_geom = &m.geom.mats[0];
        let up_geom = &m.geom.mats[1];
        let pre_gu = match (act_fmt(gate_geom.kind), act_fmt(up_geom.kind)) {
            (Some(a), Some(b)) if a == b && gate_geom.cols == up_geom.cols => {
                Some((a, gate_geom.cols))
            }
            _ => None,
        };
        if let Some((_, cols)) = pre_gu {
            self.quantize_act(
                rec,
                &self.sc.cur,
                cols,
                gate_geom.kind,
                &self.sc.act_q2,
                &self.sc.act_d2,
            )?;
        }
        let c = self.cache.borrow();
        let base = il * hp.n_expert;
        for (slot, &id) in ids.iter().enumerate() {
            if cpu_slots.contains(&slot) || mask.is_some_and(|m| m.get(slot) == Some(&false)) {
                continue;
            }
            let slot_idx = c.slot_of[base + id].ok_or_else(|| {
                VkError::new(format!("expert {id} of layer {il} missing from cache"))
            })?;
            let missing = || {
                VkError::new(format!(
                    "expert {id} of layer {il}: slot {slot_idx} is outside the expert segments"
                ))
            };
            let gate = c
                .slot_ref(&m.geom.mats[0], 0, slot_idx)
                .ok_or_else(missing)?;
            let up = c
                .slot_ref(&m.geom.mats[1], 1, slot_idx)
                .ok_or_else(missing)?;
            let down = c
                .slot_ref(&m.geom.mats[2], 2, slot_idx)
                .ok_or_else(missing)?;
            let gate_pre = pre_gu
                .is_some_and(|(fmt, cols)| gate.cols == cols && act_fmt(gate.kind) == Some(fmt));
            let up_pre =
                pre_gu.is_some_and(|(fmt, cols)| up.cols == cols && act_fmt(up.kind) == Some(fmt));
            if let (true, true, Some((fmt, _))) = (gate_pre, up_pre, pre_gu) {
                self.mv_ref_preq(
                    rec,
                    &gate,
                    Bind::all(&self.sc.ff_gate),
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                    fmt,
                    true,
                )?;
                self.mv_ref_preq(
                    rec,
                    &up,
                    Bind::all(&self.sc.ff_up),
                    &self.sc.act_q2,
                    &self.sc.act_d2,
                    fmt,
                    true,
                )?;
            } else {
                self.mv_ref(rec, &gate, &self.sc.cur, Bind::all(&self.sc.ff_gate))?;
                self.mv_ref(rec, &up, &self.sc.cur, Bind::all(&self.sc.ff_up))?;
            }
            let off = (slot * e * 4) as u64;
            let down_pre =
                matches!(down.kind, WKind::Quant(k) if k != 4) && down.cols.is_multiple_of(256);
            if down_pre {
                let nblocks = (down.cols / 256) as u32;
                let mut push = Vec::new();
                for w in [nblocks, 0, 0, 0] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    rec,
                    &self.pipes.swiglu_quant_k_fast,
                    &[
                        Bind::all(&self.sc.ff_gate),
                        Bind::all(&self.sc.ff_up),
                        Bind::all(&self.sc.ff_act),
                        Bind::all(&self.sc.act_q),
                        Bind::all(&self.sc.act_d),
                    ],
                    &push,
                    [nblocks, 1, 1],
                )?;
                self.mv_ref_preq(
                    rec,
                    &down,
                    Bind::range(&self.sc.down_out, off, (e * 4) as u64),
                    &self.sc.act_q,
                    &self.sc.act_d,
                    ActFmt::Q8K,
                    true,
                )?;
            } else {
                let push = (hp.n_ff_exp as u32).to_le_bytes().to_vec();
                run(
                    &self.vk,
                    rec,
                    &self.pipes.silu_mul,
                    &[
                        Bind::all(&self.sc.ff_gate),
                        Bind::all(&self.sc.ff_up),
                        Bind::all(&self.sc.ff_act),
                    ],
                    &push,
                    [(hp.n_ff_exp as u32).div_ceil(64).max(1), 1, 1],
                )?;
                self.mv_ref(
                    rec,
                    &down,
                    &self.sc.ff_act,
                    Bind::range(&self.sc.down_out, off, (e * 4) as u64),
                )?;
            }
        }
        Ok(())
    }

    /// The kinds `(gate_kind, down_kind)` when layer `il` can run its routed experts through the slot-indexed
    /// k-quant kernels (Q8_K activations, Q8_K-compatible down, whole 256 blocks, and a device with
    /// `bufferDeviceAddress`). `None` keeps the per-slot exact path.
    fn indexed_expert_kinds(&self, moe: &MoeW, hp: &Hp4) -> Option<(u32, u32)> {
        if !self.vk.buffer_device_address()
            || self.pipes.kquant_slots.is_none()
            || !strata_gguf::switch::default_on("STRATA_VK_SLOTS")
        {
            return None;
        }
        if !hp.n_ff_exp.is_multiple_of(256) || !hp.n_embd.is_multiple_of(256) {
            return None;
        }
        let mats = &moe.geom.mats;
        let (WKind::Quant(gk), WKind::Quant(uk), WKind::Quant(dk)) =
            (mats[0].kind, mats[1].kind, mats[2].kind)
        else {
            return None;
        };
        if gk > 2 || uk != gk || dk > 2 {
            return None;
        }
        if mats[0].cols != hp.n_embd
            || mats[1].cols != hp.n_embd
            || mats[2].cols != hp.n_ff_exp
            || mats[0].rows != hp.n_ff_exp
            || mats[1].rows != hp.n_ff_exp
            || mats[2].rows != hp.n_embd
        {
            return None;
        }
        Some((gk, dk))
    }

    /// Writes a slot-info table for the indexed kernels: per entry `xy` = weight matrix device address, `z` = output
    /// row base, `w` = activation block base.
    fn write_slot_table(&self, tab: usize, entries: &[(u64, u32, u32)]) -> Result<(), VkError> {
        let len = entries.len() * 16;
        if len == 0 {
            return Ok(());
        }
        let mut tabs = self.slot_tabs.borrow_mut();
        let data = tabs[tab].part_mut(0, len)?;
        for (i, &(addr, out, abase)) in entries.iter().enumerate() {
            let p = i * 16;
            data[p..p + 4].copy_from_slice(&(addr as u32).to_le_bytes());
            data[p + 4..p + 8].copy_from_slice(&((addr >> 32) as u32).to_le_bytes());
            data[p + 8..p + 12].copy_from_slice(&out.to_le_bytes());
            data[p + 12..p + 16].copy_from_slice(&abase.to_le_bytes());
        }
        Ok(())
    }

    /// The selected routed experts' FFN of layer `il` through slot-indexed launches: gate and up over the selected
    /// slots (one launch each, input quantised once), fused SwiGLU + Q8_K activation, then down (one launch). The
    /// slots in `cpu_slots` and masked out of `mask` are skipped; each phase uses its own three slot tables
    /// ([`Self::write_slot_table`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "layer, shape, ids, masks, phase and kinds are all in scope"
    )]
    /// Writes the gate/up/down slot tables for the active routed experts of layer `il` into `slot_tabs` phase
    /// `phase`, returning the active slot count.
    fn write_indexed_slot_tables(
        &self,
        il: usize,
        hp: &Hp4,
        ids: &[usize],
        cpu_slots: &[usize],
        mask: Option<&[bool]>,
        phase: usize,
    ) -> Result<u32, VkError> {
        let ff = hp.n_ff_exp;
        let base = il * hp.n_expert;
        let mut active: Vec<(usize, usize)> = Vec::new();
        {
            let c = self.cache.borrow();
            for (slot, &id) in ids.iter().enumerate() {
                if cpu_slots.contains(&slot) || mask.is_some_and(|m| m.get(slot) == Some(&false)) {
                    continue;
                }
                let gslot = c.slot_of[base + id].ok_or_else(|| {
                    VkError::new(format!("expert {id} of layer {il} missing from cache"))
                })?;
                active.push((slot, gslot));
            }
        }
        if active.is_empty() {
            return Ok(0);
        }
        let (mut gate_tab, mut up_tab, mut down_tab) = (
            Vec::with_capacity(active.len()),
            Vec::with_capacity(active.len()),
            Vec::with_capacity(active.len()),
        );
        {
            let c = self.cache.borrow();
            let down_blocks = (ff / 256) as u32;
            for (g, &(slot, gslot)) in active.iter().enumerate() {
                let addrs = c.slot_addresses(gslot).ok_or_else(|| {
                    VkError::new(format!(
                        "slot {gslot} of layer {il} is outside the expert segments"
                    ))
                })?;
                gate_tab.push((addrs[0], g as u32, 0u32));
                up_tab.push((addrs[1], g as u32, 0u32));
                down_tab.push((addrs[2], slot as u32, g as u32 * down_blocks));
            }
        }
        self.write_slot_table(phase * 3, &gate_tab)?;
        self.write_slot_table(phase * 3 + 1, &up_tab)?;
        self.write_slot_table(phase * 3 + 2, &down_tab)?;
        Ok(active.len() as u32)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "recorder, layer shape, ids, masks, slot phase, expert kinds and shared flag are in scope"
    )]
    fn moe_routed_indexed(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        ids: &[usize],
        cpu_slots: &[usize],
        mask: Option<&[bool]>,
        phase: usize,
        kinds: (u32, u32),
        with_shared: bool,
    ) -> Result<(), VkError> {
        let n_active = self.write_indexed_slot_tables(il, hp, ids, cpu_slots, mask, phase)?;
        if n_active == 0 {
            if with_shared {
                self.moe_shared(rec, il, hp)?;
            }
            return Ok(());
        }
        self.record_routed_indexed(rec, il, hp, n_active, kinds, phase, with_shared)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "recorder, layer shape, active slot count, slot phase, expert kinds and shared flag are in scope"
    )]
    fn record_routed_indexed(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        n_active: u32,
        (gk, dk): (u32, u32),
        phase: usize,
        with_shared: bool,
    ) -> Result<(), VkError> {
        let (e, ff) = (hp.n_embd, hp.n_ff_exp);
        let pipe = self
            .pipes
            .kquant_slots
            .as_ref()
            .ok_or_else(|| VkError::new("slot-indexed k-quant pipeline is not built".into()))?;
        if self.cpu.hp.n_embd < 1024 {
            self.quantize_act(
                rec,
                &self.sc.cur,
                e,
                WKind::Quant(gk),
                &self.sc.act_q2,
                &self.sc.act_d2,
            )?;
        }
        let push_mat = |rows: usize, cols: usize, kind: u32| -> Vec<u8> {
            let mut p = Vec::new();
            for v in [rows as u32, cols as u32, kind, 0u32] {
                p.extend_from_slice(&v.to_le_bytes());
            }
            p
        };
        let tabs = self.slot_tabs.borrow();
        let nblocks = (n_active as usize * (ff / 256)) as u32;
        let push = nblocks.to_le_bytes().to_vec();
        let sm = &self.w.layers[il].moe;
        let sh_gate_r = sm.sh_gate.as_ref();
        let sh_up_r = sm.sh_up.as_ref();
        let sh_down_r = sm.sh_down.as_ref();
        let interleave = with_shared
            && self.cpu.hp.n_embd >= 1024
            && sh_gate_r.cols == e
            && sh_up_r.cols == e
            && act_fmt(sh_gate_r.kind).is_some()
            && act_fmt(sh_gate_r.kind) == act_fmt(sh_up_r.kind)
            && sh_down_r.kind == WKind::Q8_0
            && hp.n_ff_shexp.is_multiple_of(32);
        let gate_run = |rec: &mut Recorder, bar: bool| -> Result<(), VkError> {
            run_b(
                &self.vk,
                rec,
                pipe,
                &[
                    Bind::all(tabs[phase * 3].buffer()),
                    Bind::all(&self.sc.act_q2),
                    Bind::all(&self.sc.act_d2),
                    Bind::all(&self.sc.ff_gate),
                    Bind::all(&self.sc.kvt),
                ],
                &push_mat(ff, e, gk),
                [(ff as u32).div_ceil(8).max(1), n_active, 1],
                bar,
            )
        };
        let up_run = |rec: &mut Recorder, bar: bool| -> Result<(), VkError> {
            run_b(
                &self.vk,
                rec,
                pipe,
                &[
                    Bind::all(tabs[phase * 3 + 1].buffer()),
                    Bind::all(&self.sc.act_q2),
                    Bind::all(&self.sc.act_d2),
                    Bind::all(&self.sc.ff_up),
                    Bind::all(&self.sc.kvt),
                ],
                &push_mat(ff, e, gk),
                [(ff as u32).div_ceil(8).max(1), n_active, 1],
                bar,
            )
        };
        if interleave {
            // Routed and shared expert paths use disjoint scratch buffers: run each stage's independent work together
            // and synchronise once per stage.
            let sfmt = act_fmt(sh_gate_r.kind).unwrap_or(ActFmt::Q8_0);
            gate_run(rec, false)?;
            up_run(rec, false)?;
            self.mv_ref_preq_pair(
                rec,
                &sh_gate_r,
                Bind::all(&self.sc.sh_ff_gate),
                &sh_up_r,
                Bind::all(&self.sc.sh_ff_up),
                &self.sc.cur_sh_q,
                &self.sc.cur_sh_d,
                sfmt,
                false,
            )?;
            self.vk.barrier(rec);
            run_nb(
                &self.vk,
                rec,
                &self.pipes.swiglu_quant_k_fast,
                &[
                    Bind::all(&self.sc.ff_gate),
                    Bind::all(&self.sc.ff_up),
                    Bind::all(&self.sc.ff_act),
                    Bind::all(&self.sc.act_q),
                    Bind::all(&self.sc.act_d),
                ],
                &push,
                [nblocks.max(1), 1, 1],
            )?;
            let snblocks = (hp.n_ff_shexp / 32) as u32;
            let spush = (hp.n_ff_shexp as u32).to_le_bytes().to_vec();
            run(
                &self.vk,
                rec,
                &self.pipes.silu_mul_q8,
                &[
                    Bind::all(&self.sc.sh_ff_gate),
                    Bind::all(&self.sc.sh_ff_up),
                    Bind::all(&self.sc.sh_ff_act),
                    Bind::all(&self.sc.sh_act_q),
                    Bind::all(&self.sc.sh_act_d),
                ],
                &spush,
                [snblocks.div_ceil(8), 1, 1],
            )?;
            run_nb(
                &self.vk,
                rec,
                pipe,
                &[
                    Bind::all(tabs[phase * 3 + 2].buffer()),
                    Bind::all(&self.sc.act_q),
                    Bind::all(&self.sc.act_d),
                    Bind::all(&self.sc.down_out),
                    Bind::all(&self.sc.kvt),
                ],
                &push_mat(e, ff, dk),
                [(e as u32).div_ceil(8).max(1), n_active, 1],
            )?;
            self.mv_ref_preq(
                rec,
                &sh_down_r,
                Bind::all(&self.sc.shared_out),
                &self.sc.sh_act_q,
                &self.sc.sh_act_d,
                ActFmt::Q8_0,
                false,
            )?;
            self.vk.barrier(rec);
            return Ok(());
        }
        gate_run(rec, false)?;
        up_run(rec, true)?;
        run(
            &self.vk,
            rec,
            &self.pipes.swiglu_quant_k_fast,
            &[
                Bind::all(&self.sc.ff_gate),
                Bind::all(&self.sc.ff_up),
                Bind::all(&self.sc.ff_act),
                Bind::all(&self.sc.act_q),
                Bind::all(&self.sc.act_d),
            ],
            &push,
            [nblocks.max(1), 1, 1],
        )?;
        run(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(tabs[phase * 3 + 2].buffer()),
                Bind::all(&self.sc.act_q),
                Bind::all(&self.sc.act_d),
                Bind::all(&self.sc.down_out),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(e, ff, dk),
            [(e as u32).div_ceil(8).max(1), n_active, 1],
        )?;
        if with_shared {
            self.moe_shared(rec, il, hp)?;
        }
        Ok(())
    }

    /// The routed experts of a fully-resident decode layer on the device alone: the `route` kernel's ids feed the
    /// device-id indexed k-quant kernels and the per-(layer,expert) address table, so the host does not read the router
    /// back between layers. One gate, one up, one fused SwiGLU+Q8_K and one down launch for all selected slots.
    fn moe_routed_indexed_device(
        &self,
        rec: &mut Recorder,
        il: usize,
        hp: &Hp4,
        (gk, dk): (u32, u32),
    ) -> Result<(), VkError> {
        let (e, ff, used) = (hp.n_embd, hp.n_ff_exp, hp.n_expert_used);
        let base = il * hp.n_expert;
        let production = hp.n_embd >= 1024
            && hp.n_embd.is_multiple_of(256)
            && hp.n_expert <= 256
            && hp.n_expert_used <= 8;
        // Production shapes use the CPU-order exact pipeline (placement invariance with CPU misses); narrow synthetic
        // shapes keep the older fast device-id kernel and SwiGLU bits they share with the chunk path.
        let pipe = if production {
            self.pipes.kquant_ids.as_ref()
        } else {
            self.pipes.kquant_ids_fast.as_ref()
        }
        .ok_or_else(|| VkError::new("device-id k-quant pipeline is not built".into()))?;
        let (row_div, swiglu) = if production {
            (32u32, &self.pipes.swiglu_quant_k)
        } else {
            (8u32, &self.pipes.swiglu_quant_k_fast)
        };
        if self.cpu.hp.n_embd < 1024 {
            self.quantize_act(
                rec,
                &self.sc.cur,
                e,
                WKind::Quant(gk),
                &self.sc.act_q2,
                &self.sc.act_d2,
            )?;
        }
        let push_mat = |rows: usize, cols: usize, kind: u32, extra: u32| -> Vec<u8> {
            let mut p = Vec::new();
            for v in [rows as u32, cols as u32, kind, extra] {
                p.extend_from_slice(&v.to_le_bytes());
            }
            p
        };
        let addrs = self.expert_addrs.borrow();
        let ids = self.sc.route_ids.buffer();
        run_nb(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(ids),
                Bind::all(addrs.buffer()),
                Bind::all(&self.sc.act_q2),
                Bind::all(&self.sc.act_d2),
                Bind::all(&self.sc.ff_gate),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(ff, e, gk, (base * 3) as u32),
            [(ff as u32).div_ceil(row_div).max(1), used as u32, 1],
        )?;
        run_nb(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(ids),
                Bind::all(addrs.buffer()),
                Bind::all(&self.sc.act_q2),
                Bind::all(&self.sc.act_d2),
                Bind::all(&self.sc.ff_up),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(ff, e, gk, (base * 3 + 1) as u32),
            [(ff as u32).div_ceil(row_div).max(1), used as u32, 1],
        )?;
        self.vk.barrier(rec);
        let nblocks = (used * (ff / 256)) as u32;
        let push = nblocks.to_le_bytes().to_vec();
        run(
            &self.vk,
            rec,
            swiglu,
            &[
                Bind::all(&self.sc.ff_gate),
                Bind::all(&self.sc.ff_up),
                Bind::all(&self.sc.ff_act),
                Bind::all(&self.sc.act_q),
                Bind::all(&self.sc.act_d),
            ],
            &push,
            [nblocks.max(1), 1, 1],
        )?;
        run(
            &self.vk,
            rec,
            pipe,
            &[
                Bind::all(ids),
                Bind::all(addrs.buffer()),
                Bind::all(&self.sc.act_q),
                Bind::all(&self.sc.act_d),
                Bind::all(&self.sc.down_out),
                Bind::all(&self.sc.kvt),
            ],
            &push_mat(e, ff, dk | 0x100, (base * 3 + 2) as u32),
            [(e as u32).div_ceil(row_div).max(1), used as u32, 1],
        )
    }

    /// The shared expert of layer `il` into `shared_out`/`shared_z`.
    fn moe_shared(&self, rec: &mut Recorder, il: usize, hp: &Hp4) -> Result<(), VkError> {
        let m = &self.w.layers[il].moe;
        let gate_r = m.sh_gate.as_ref();
        let up_r = m.sh_up.as_ref();
        let can_share = up_r.cols == gate_r.cols
            && act_fmt(gate_r.kind).is_some()
            && act_fmt(gate_r.kind) == act_fmt(up_r.kind);
        let mut done = false;
        let pre_sh = self.cpu.hp.n_embd >= 1024
            && gate_r.cols == self.cpu.hp.n_embd
            && act_fmt(gate_r.kind).is_some();
        let pre_fmt = if pre_sh {
            act_fmt(gate_r.kind)
        } else if can_share {
            self.quantize_act(
                rec,
                &self.sc.cur,
                gate_r.cols,
                gate_r.kind,
                &self.sc.act_q2,
                &self.sc.act_d2,
            )?
        } else {
            None
        };
        if can_share && let Some(fmt) = pre_fmt {
            let (sq, sd) = if pre_sh {
                (&self.sc.cur_sh_q, &self.sc.cur_sh_d)
            } else {
                (&self.sc.act_q2, &self.sc.act_d2)
            };
            self.mv_ref_preq_pair(
                rec,
                &gate_r,
                Bind::all(&self.sc.ff_gate),
                &up_r,
                Bind::all(&self.sc.ff_up),
                sq,
                sd,
                fmt,
                false,
            )?;
            done = true;
        }
        if !done {
            self.mv_ref(rec, &gate_r, &self.sc.cur, Bind::all(&self.sc.ff_gate))?;
            self.mv_ref(rec, &up_r, &self.sc.cur, Bind::all(&self.sc.ff_up))?;
        }
        self.vk.barrier(rec);
        let push = (hp.n_ff_shexp as u32).to_le_bytes().to_vec();
        let sh_down_r = m.sh_down.as_ref();
        if self.cpu.hp.n_embd >= 1024
            && sh_down_r.kind == WKind::Q8_0
            && hp.n_ff_shexp.is_multiple_of(32)
        {
            let nblocks = (hp.n_ff_shexp / 32) as u32;
            run(
                &self.vk,
                rec,
                &self.pipes.silu_mul_q8,
                &[
                    Bind::all(&self.sc.ff_gate),
                    Bind::all(&self.sc.ff_up),
                    Bind::all(&self.sc.ff_act),
                    Bind::all(&self.sc.act_q),
                    Bind::all(&self.sc.act_d),
                ],
                &push,
                [nblocks.div_ceil(8), 1, 1],
            )?;
            self.mv_ref_preq(
                rec,
                &sh_down_r,
                Bind::all(&self.sc.shared_out),
                &self.sc.act_q,
                &self.sc.act_d,
                ActFmt::Q8_0,
                true,
            )?;
        } else {
            run(
                &self.vk,
                rec,
                &self.pipes.silu_mul,
                &[
                    Bind::all(&self.sc.ff_gate),
                    Bind::all(&self.sc.ff_up),
                    Bind::all(&self.sc.ff_act),
                ],
                &push,
                [(hp.n_ff_shexp as u32).div_ceil(64).max(1), 1, 1],
            )?;
            self.mv(
                rec,
                &m.sh_down,
                &self.sc.ff_act,
                Bind::all(&self.sc.shared_out),
            )?;
        }
        Ok(())
    }

    /// Combines the routed `down_out` slots and the shared expert into `ffn` (`moe_combine`).
    fn moe_combine(&self, rec: &mut Recorder, il: usize, hp: &Hp4) -> Result<(), VkError> {
        let e = hp.n_embd;
        let m = &self.w.layers[il].moe;
        let mut push = Vec::new();
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&(hp.n_expert_used as u32).to_le_bytes());
        push.extend_from_slice(&1u32.to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        run(
            &self.vk,
            rec,
            &self.pipes.moe_combine,
            &[
                Bind::all(&self.sc.zero),
                Bind::all(&self.sc.down_out),
                Bind::all(m.wts.buffer()),
                Bind::all(&self.sc.shared_out),
                Bind::all(&self.sc.shared_z),
                Bind::all(&self.sc.ffn),
            ],
            &push,
            [(e as u32).div_ceil(64), 1, 1],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_gguf::GgmlType;
    use strata_testkit::device::qwen4::{Cfg4, Kinds4, set_of};

    #[test]
    fn the_macro_chunk_is_the_tallest_whose_scratch_is_free() {
        const MIB: u64 = 1 << 20;
        // 2 hyper-connection streams of 4,096 values: 32 KiB a row, as on the real file
        let row = 2 * 4096 * 4;
        let rows = |free| macro_rows_for(Some(free * MIB), 100 * MIB, row, 512);
        assert_eq!(rows(2048), Some(24_576));
        assert_eq!(rows(868), Some(24_576));
        assert_eq!(rows(867), Some(12_288));
        assert_eq!(rows(484), Some(12_288));
        assert_eq!(rows(483), None);
        assert_eq!(macro_rows_for(None, 0, row, 512), Some(12_288));
    }

    #[test]
    fn cpu_layer_run_many_matches_run_bit_for_bit() {
        let cfg = Cfg4 {
            state: 128,
            ..Cfg4::base(
                101,
                Kinds4 {
                    mix: GgmlType::Q8_0,
                    exp_gu: GgmlType::Q5K,
                    exp_down: GgmlType::Q6K,
                    sh_gu: GgmlType::Q8_0,
                    sh_down: GgmlType::Q4K,
                },
                GgmlType::Bf16,
            )
        };
        let set = set_of(&cfg);
        let cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
        let hp = &cpu.hp;
        let spec = ExpertSpec {
            gate: "blk.0.ffn_gate_exps.weight".into(),
            up: "blk.0.ffn_up_exps.weight".into(),
            down: "blk.0.ffn_down_exps.weight".into(),
            e: hp.n_embd,
            ff: hp.n_ff_exp,
            nexp: hp.n_expert,
        };
        let layer = CpuLayer::load(&set, &spec).unwrap();
        let x: Vec<f32> = (0..hp.n_embd)
            .map(|i| ((i as f32) * 0.017).sin() * 0.7)
            .collect();
        let items = [(0usize, 0.25f32), (3, -0.5), (5, 1.25)];
        let ids: Vec<usize> = items.iter().map(|&(id, _)| id).collect();
        let got = layer.run_many_unweighted(&ids, &x, hp.n_embd, hp.n_ff_exp);
        assert_eq!(got.len(), ids.len() * hp.n_embd);
        for (k, &id) in ids.iter().enumerate() {
            let want = layer.run(id, &x, hp.n_embd, hp.n_ff_exp);
            let got_k = &got[k * hp.n_embd..(k + 1) * hp.n_embd];
            for (i, (a, b)) in got_k.iter().zip(&want).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "run_many_unweighted expert {id} differs at index {i}"
                );
            }
        }
    }

    #[test]
    fn chunk_rows_keep_2048_above_8gib_when_free_memory_leaves_room() {
        let cfg = Cfg4 {
            e: 1024,
            ..Cfg4::base(
                103,
                Kinds4 {
                    mix: GgmlType::Q8_0,
                    exp_gu: GgmlType::Q5K,
                    exp_down: GgmlType::Q6K,
                    sh_gu: GgmlType::Q8_0,
                    sh_down: GgmlType::Q4K,
                },
                GgmlType::Bf16,
            )
        };
        let set = set_of(&cfg);
        let cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
        let hp = &cpu.hp;
        const GIB: u64 = 1 << 30;
        let nine = 9 * GIB;
        assert_eq!(chunk_rows_for(hp, 16_384, 7 * GIB, None), 2048);
        assert_eq!(chunk_rows_for(hp, 16_384, nine, Some(nine + 4 * GIB)), 2048);
        assert_eq!(chunk_rows_for(hp, 16_384, nine, Some(nine + GIB)), 512);
        assert_eq!(chunk_rows_for(hp, 32_768, nine, Some(30 * GIB)), 512);
        assert_eq!(chunk_rows_for(hp, 32_768, 7 * GIB, None), 1024);
    }
}
