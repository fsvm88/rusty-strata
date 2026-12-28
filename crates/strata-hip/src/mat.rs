//! The device matrix ([`Mat`]) and the token-batched work buffers ([`ChunkWork`]) every HIP model type shares.
//!
//! `Mat` is one weight tensor on the device (or, under the expert offload and the per-expert placement, partly in pinned
//! host memory) with its exact matvec kernels: F32/F16/BF16/Q8_0 are bit-identical to the CPU engine, the other
//! quantised kinds use the vendored `native_mmvq` kernels (Q8_1 activations) and are tolerance-bounded. The `qwen3moe`
//! model that used to live here is [`crate::moe::HipMoe`] with [`crate::moe::MoeFamily::Qwen3`].
#![allow(
    clippy::expect_used,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

use strata_engine::model::ModelError;
use strata_gguf::{GgmlType, GgufSet, TensorView, dequantize_row};

use crate::batch::ExpertTiles;
use crate::expert_place;
use crate::host_cache::{HostExpertCache, poisoned_error};
use crate::weights::weights;
use crate::{Buffer, ExpertTableLayout, Hip, HipError, RowSel, RowsAct, f32_buffer};

/// The error bridge from the CPU engine's loader.
pub(crate) fn model_error(e: ModelError) -> HipError {
    HipError::Invalid(e.to_string())
}

/// Whether `PTQ1_0` matrices are repacked to the `PQ2_0` layout at load (default yes; `STRATA_PTQ1_REPACK=0` keeps them).
pub(crate) fn ptq1_repack_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| strata_gguf::switch::default_on("STRATA_PTQ1_REPACK"))
}

/// `PTQ1_0` blocks (28 bytes) as `PQ2_0` blocks (34 bytes), the same 128 weights per block
/// ([`strata_gguf::ptq1_0_block_as_pq2_0`]).
fn repack_ptq1_0_as_pq2_0(data: &[u8]) -> Vec<u8> {
    use rayon::prelude::*;
    let mut out = vec![0u8; data.len() / 28 * 34];
    out.par_chunks_mut(34)
        .zip(data.par_chunks(28))
        .for_each(|(o, b)| strata_gguf::ptq1_0_block_as_pq2_0(b, o));
    out
}

/// Whether a matrix of `kind` can be loaded to the device: an exact kind, or a Ternary Bonsai type (native kernels only;
/// without the fast matvec it fails at the first launch with a named error).
pub(crate) fn loadable_kind(kind: GgmlType) -> bool {
    exact_kind(kind) || matches!(kind, GgmlType::Pq2_0 | GgmlType::Ptq1_0)
}

/// Whether `kind` is one of the exact matvec kinds.
pub(crate) fn exact_kind(kind: GgmlType) -> bool {
    matches!(
        kind,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q8_0
            | GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq3S
            | GgmlType::Iq1M
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
            | GgmlType::Q2_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q4_1
            | GgmlType::Q5_1
            | GgmlType::Mxfp4
    )
}

/// The fast-mode state of one matrix (ADR 0029).
pub(crate) struct FastMat {
    /// The Q8_1 activation scratch of the plain native launch (up to 8 rows); set for a device matrix of a kind the native
    /// kernels run.
    plain: Option<Buffer>,
    /// The Q8_1 scratch of the expert-indexed launch for up to [`CHUNK_ROWS`] rows; set for a routed device matrix of a
    /// kind with an expert-indexed native kernel.
    ids: Option<Buffer>,
    /// A device matrix of a 16-bit or 32-bit float kind that takes the one-block-per-row float kernel
    /// (F32 float4, BF16/F16 coalesced 16-bit loads).
    float_fast: Option<GgmlType>,
    /// A routed matrix placed per expert (a pointer table) that takes the table-aware grouped expert launch.
    table_grouped: bool,
}

/// A weight matrix on the device: `rows` outputs of `cols` inputs, optionally `experts` fused copies.
pub(crate) struct Mat {
    pub(crate) kind: GgmlType,
    pub(crate) buf: Buffer,
    pub(crate) cols: usize,
    pub(crate) rows: usize,
    /// Bytes of one copy (one expert, or the whole matrix when `experts == 1`).
    per_expert: usize,
    /// The Q8_K activation scratch for a Q2_K matrix (`None` for the other kinds).
    q8k: Option<(Buffer, Buffer)>,
    /// The fast-mode state (ADR 0029); `None` unless the fast mode was on at load and the matrix qualifies. Boxed so a
    /// `Mat` stays small.
    fast: Option<Box<FastMat>>,
    /// The expert pointer table of a routed matrix (ADR 0021 stage 1). Only the test switch builds one; `None` in
    /// production, where the kernels compute `base + eid * per_expert`. Boxed: a table is absent in every production
    /// matrix, and inline it would grow every `Mat` (and the `Mixer35` variants, which clippy then flags).
    table: Option<Box<ExpertTable>>,
    /// The host LRU expert cache (Q5); `None` on the pinned-home path.
    host_cache: Option<Box<std::sync::Mutex<HostExpertCache>>>,
}

/// The bytes of a device expert table: `n` 8-byte addresses, then (ADR 0053 step 1b) one byte per expert, nonzero when the
/// expert lives in host memory. The kernels read only the addresses (they index by expert id); `expert_split` reads the
/// trailing bytes through [`Mat::split_table`]. Every publish of the table goes through this one function so the two
/// halves cannot drift.
pub(crate) fn table_bytes(entries: &[(usize, bool)]) -> Vec<u8> {
    let mut bytes: Vec<u8> = entries
        .iter()
        .flat_map(|&(addr, _)| (addr as u64).to_le_bytes())
        .collect();
    bytes.extend(entries.iter().map(|&(_, on_host)| u8::from(on_host)));
    bytes
}

/// The device pointer table of one routed matrix (ADR 0021 D1): entry `e` is the address of expert `e`'s bytes, 8 bytes
/// per expert. The kernels read it in place of the stride arithmetic, and the host path reads the same addresses.
pub(crate) struct ExpertTable {
    /// `n_expert` device addresses (`const uint8_t*`), indexed by expert id.
    dev: Buffer,
    /// The same addresses on the host, and whether each is pinned host memory (the host path's map).
    host: std::sync::Mutex<Vec<(usize, bool)>>,
    /// Device copies the table points into (the mixed layout), kept alive with the table.
    _copies: Vec<Buffer>,
    /// The device segments of a per-expert placement (ADR 0021 D5), in slot order; empty for the other layouts. A resize
    /// (stage 5, D10) removes or appends whole segments.
    segs: Vec<Segment>,
    /// The padded bytes of one slot of this matrix (0 for the other layouts).
    stride: usize,
}

/// One device segment of a placed matrix: one allocation holding `slots` expert slots of the matrix's stride.
pub(crate) struct Segment {
    pub(crate) buf: Buffer,
    pub(crate) slots: usize,
}

impl ExpertTable {
    /// The bytes of expert `e` as a non-owning view, for the host path (`Mat::matvec`).
    fn view(
        &self,
        e: usize,
        per_expert: usize,
    ) -> Result<std::mem::ManuallyDrop<Buffer>, HipError> {
        let entries = self
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let &(addr, host) = entries
            .get(e)
            .ok_or_else(|| HipError::Invalid(format!("expert {e} outside its table")))?;
        Ok(Buffer::borrowed(
            addr as *mut std::ffi::c_void,
            per_expert,
            host,
        ))
    }
}

/// The Q8_K activation scratch of a K-quant or IQ matrix of `cols` inputs (`None` for the other kinds).
fn q8k_scratch(
    hip: &Hip,
    kind: GgmlType,
    cols: usize,
) -> Result<Option<(Buffer, Buffer)>, HipError> {
    if matches!(
        kind,
        GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq3S
            | GgmlType::Iq1M
            | GgmlType::Iq4Xs
    ) {
        let need = crate::shapes::q8_k_scratch(cols).rows(CHUNK_ROWS);
        Ok(Some((hip.alloc(need.scales)?, hip.alloc(need.data)?)))
    } else {
        Ok(None)
    }
}

/// The slot of each expert under a test layout: expert `e`'s bytes are stored at `perm[e]`. `Permuted` is one cycle
/// through a seeded order, so every expert moves (no fixed point, which would let a kernel that ignores the table pass).
fn slot_order(layout: ExpertTableLayout, name: &str, experts: usize) -> Vec<usize> {
    match layout {
        ExpertTableLayout::Identity | ExpertTableLayout::Mixed(_) => (0..experts).collect(),
        ExpertTableLayout::Permuted(seed) => {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for b in name.bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
            let mut state = seed ^ h;
            let mut next = move || {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            let mut order: Vec<usize> = (0..experts).collect();
            for i in (1..experts).rev() {
                let j = (next() % (i as u64 + 1)) as usize;
                order.swap(i, j);
            }
            let mut perm = vec![0; experts];
            for i in 0..experts {
                perm[order[i]] = order[(i + 1) % experts];
            }
            perm
        }
    }
}

impl Mat {
    pub(crate) fn row_bytes(kind: GgmlType, cols: usize) -> usize {
        (cols / kind.block_elems()) * kind.block_bytes()
    }

    /// [`Self::row_bytes`] with the checks a tensor from a file needs: `cols` must be a whole number of `kind`'s
    /// blocks (a truncated row would silently drop the remainder and misread every later row) and the byte count must
    /// not overflow. Every load path uses this; the unchecked form is for callers that already passed a checked shape.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a partial block or an overflow, naming the tensor's width and kind.
    pub(crate) fn row_bytes_checked(kind: GgmlType, cols: usize) -> Result<usize, HipError> {
        let block = kind.block_elems();
        if block == 0 || !cols.is_multiple_of(block) {
            return Err(HipError::Invalid(format!(
                "{cols} inputs is not a whole number of {block}-value blocks of {}",
                kind.name()
            )));
        }
        (cols / block)
            .checked_mul(kind.block_bytes())
            .ok_or_else(|| {
                HipError::Invalid(format!(
                    "{cols} inputs of {} overflow their row bytes",
                    kind.name()
                ))
            })
    }

    /// A loaded matrix's byte count: `rows * row_bytes_checked(kind, cols) * experts`, checked.
    fn tensor_bytes(
        kind: GgmlType,
        cols: usize,
        rows: usize,
        experts: usize,
    ) -> Result<usize, HipError> {
        let row = Self::row_bytes_checked(kind, cols)?;
        row.checked_mul(rows)
            .and_then(|n| n.checked_mul(experts))
            .ok_or_else(|| {
                HipError::Invalid(format!(
                    "{rows} rows of {cols} {} values x {experts} overflow",
                    kind.name()
                ))
            })
    }

    pub(crate) fn load(
        hip: &Hip,
        set: &GgufSet,
        name: &str,
        cols: usize,
        rows: usize,
        experts: usize,
    ) -> Result<Self, HipError> {
        Self::load_in(hip, set, name, cols, rows, experts, false, None)
    }

    /// Two weights that read the same input, stored either as the tensors `a` and `b` or as one `merged` tensor whose output
    /// rows are `a`'s then `b`'s (S04-R072/R073: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`). The merged form is
    /// split by rows into two device matrices of the file's own blocks; the `STRATA_HC_Q8_0` requantisation does not apply to it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_pair(
        hip: &Hip,
        set: &GgufSet,
        merged: &str,
        a: &str,
        b: &str,
        cols: usize,
        rows_a: usize,
        rows_b: usize,
    ) -> Result<(Self, Self), HipError> {
        if set.tensor_info(merged).is_none() {
            return Ok((
                Self::load(hip, set, a, cols, rows_a, 1)?,
                Self::load(hip, set, b, cols, rows_b, 1)?,
            ));
        }
        let rows = rows_a
            .checked_add(rows_b)
            .ok_or_else(|| HipError::Invalid(format!("{merged}: row count overflows")))?;
        let both = weights(set, merged, (cols, rows, 1), loadable_kind)?;
        let (a, b) = both
            .split_rows(rows_a)
            .ok_or_else(|| HipError::Invalid(format!("{merged}: fewer than {rows_a} rows")))?;
        Ok((
            Self::assemble(
                hip,
                both.ty,
                (cols, rows_a, 1),
                (hip.buffer(a.data)?, None),
                a.data.len(),
                false,
            )?,
            Self::assemble(
                hip,
                both.ty,
                (cols, rows_b, 1),
                (hip.buffer(b.data)?, None),
                b.data.len(),
                false,
            )?,
        ))
    }

    /// An all-zero F32 matrix that no file holds: the router of a dense model run as a one-expert layer (every logit is
    /// zero, the softmax of a single logit is one, so the one expert always runs with weight one).
    pub(crate) fn zeros_f32(hip: &Hip, cols: usize, rows: usize) -> Result<Self, HipError> {
        let per_expert = Self::tensor_bytes(GgmlType::F32, cols, rows, 1)?;
        Ok(Self {
            kind: GgmlType::F32,
            buf: hip.buffer(&vec![0u8; per_expert])?,
            cols,
            rows,
            per_expert,
            q8k: None,
            fast: None,
            table: None,
            host_cache: None,
        })
    }

    /// A 2-D matrix of a 16-bit float kind (BF16/F16) requantised to Q8_0 at load: 8.5 bits per weight instead of 16
    /// (opt-in VRAM saving, `STRATA_HC_Q8_0`). The result is **not** bit-identical to the file's weights. Any other kind,
    /// or a width that is not a whole number of 32-blocks, loads as the file stores it ([`Self::load`]).
    pub(crate) fn load_as_q8_0(
        hip: &Hip,
        set: &GgufSet,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<Self, HipError> {
        let float16 = |kind| matches!(kind, GgmlType::Bf16 | GgmlType::F16);
        if !cols.is_multiple_of(32) || !set.tensor_info(name).is_some_and(|i| float16(i.ty)) {
            return Self::load(hip, set, name, cols, rows, 1);
        }
        let t = weights(set, name, (cols, rows, 1), float16)?;
        let bytes = requantize_rows_q8_0(t.ty, t.data, cols, rows)
            .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
        let per_expert = bytes.len();
        Self::assemble(
            hip,
            GgmlType::Q8_0,
            (cols, rows, 1),
            (hip.buffer(&bytes)?, None),
            per_expert,
            false,
        )
    }

    /// A routed-expert tensor: in video memory while the expert budget lasts (see [`Hip::set_expert_vram_budget`]), else
    /// in pinned host memory.
    pub(crate) fn load_expert(
        hip: &Hip,
        set: &GgufSet,
        name: &str,
        cols: usize,
        rows: usize,
        experts: usize,
    ) -> Result<Self, HipError> {
        let bytes = set.tensor_data(name).map_or(0, |d| d.len() as u64);
        let host = !hip.claim_expert_bytes(bytes);
        // only a routed tensor (more than one expert) can carry a table; the shared expert is always `load`ed
        let layout = if experts > 1 {
            hip.expert_table_layout()
        } else {
            None
        };
        Self::load_in(hip, set, name, cols, rows, experts, host, layout)
    }

    /// A routed-expert tensor of `layer` (`matrix` 0 gate, 1 up, 2 down): placed one expert at a time when the model was
    /// planned per expert (ADR 0021 stage 2), else as [`Self::load_expert`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_routed(
        hip: &Hip,
        set: &GgufSet,
        planned: Option<&expert_place::Plan>,
        name: &str,
        cols: usize,
        rows: usize,
        experts: usize,
        layer: usize,
        matrix: usize,
    ) -> Result<Self, HipError> {
        match planned {
            Some(plan) => {
                Self::load_planned(hip, set, name, cols, rows, experts, plan, layer, matrix)
            }
            None => Self::load_expert(hip, set, name, cols, rows, experts),
        }
    }

    /// A routed-expert tensor placed one expert at a time (ADR 0021 stage 2, D1/D4/D5). The pinned home holds the whole
    /// tensor (read-only from here on, so every expert has a home row). The experts the plan keeps resident are copied,
    /// in rank order, into the layer's device segments, one allocation per segment. The table publishes each expert's
    /// address: its slot, or its home row.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_planned(
        hip: &Hip,
        set: &GgufSet,
        name: &str,
        cols: usize,
        rows: usize,
        experts: usize,
        plan: &expert_place::Plan,
        layer: usize,
        matrix: usize,
    ) -> Result<Self, HipError> {
        // checked before a placed tensor is published or a segment is allocated
        let TensorView {
            ty: kind,
            data,
            row_bytes,
        } = weights(set, name, (cols, rows, experts), loadable_kind)?;
        let per_expert = row_bytes * rows;
        if plan.n_expert != experts {
            return Err(HipError::Invalid(format!(
                "{name}: {experts} experts, the placement has {} per layer",
                plan.n_expert
            )));
        }
        let lp = plan
            .layers
            .get(layer)
            .and_then(Option::as_ref)
            .ok_or_else(|| HipError::Invalid(format!("layer {layer} has no expert placement")))?;
        let geom = lp.geom[matrix];
        if geom.per_expert != per_expert {
            return Err(HipError::Invalid(format!(
                "{name}: {per_expert} bytes per expert, the placement planned {}",
                geom.per_expert
            )));
        }
        // the home: the whole tensor in pinned host memory, read over the bus by any expert the table points at it;
        // with the host LRU cache only a one-expert dummy lives here and cold experts are staged on demand.
        let host_cache = hip.host_expert_cache_enabled();
        let homes = if host_cache {
            hip.buffer_host(&vec![0u8; per_expert])?
        } else {
            hip.buffer_host(data)?
        };
        let k = lp.per_segment.max(1);
        let mut segs: Vec<Buffer> = Vec::new();
        let mut seg_slots = Vec::new();
        let mut first = 0usize;
        for n in expert_place::segment_slots(lp.resident.len(), k) {
            let seg = hip.alloc_segment(n * geom.stride)?;
            for j in 0..n {
                let e = lp.resident[first + j];
                hip.upload_at(
                    &seg,
                    j * geom.stride,
                    &data[e * per_expert..(e + 1) * per_expert],
                )?;
            }
            seg_slots.push(n);
            first += n;
            segs.push(seg);
        }
        let mut addrs = Vec::with_capacity(experts);
        let mut on_host = Vec::with_capacity(experts);
        for e in 0..experts {
            match lp.slot_of[e] {
                Some(i) => {
                    let addr = segs[i / k].address() + (i % k) * geom.stride;
                    if !addr.is_multiple_of(expert_place::SLOT_ALIGN) {
                        return Err(HipError::Invalid(format!(
                            "{name}: expert {e} is at {addr:#x}, not {}-byte aligned",
                            expert_place::SLOT_ALIGN
                        )));
                    }
                    addrs.push(addr);
                    on_host.push(false);
                }
                None => {
                    let (addr, host) = home_entry(homes.address(), e, per_expert, host_cache);
                    addrs.push(addr);
                    on_host.push(host);
                }
            }
        }
        let entries: Vec<(usize, bool)> =
            addrs.iter().copied().zip(on_host.iter().copied()).collect();
        let dev = hip.buffer(&table_bytes(&entries))?;
        hip.note_expert_table();
        hip.note_mat_placement(expert_place::MatPlacement {
            layer,
            matrix,
            per_expert,
            stride: geom.stride,
            home: homes.address(),
            table: addrs.clone(),
            table_on_host: on_host.clone(),
            table_dev: dev.address(),
            segments: seg_slots.clone(),
            segment_bytes: segs.iter().map(Buffer::bytes).collect(),
        });
        let home_addr = homes.address();
        let q8k = q8k_scratch(hip, kind, cols)?;
        Ok(Self {
            kind,
            buf: homes,
            cols,
            rows,
            per_expert,
            q8k,
            fast: hip.fast_matvec().then(|| {
                Box::new(FastMat {
                    plain: None,
                    ids: None,
                    float_fast: None,
                    table_grouped: true,
                })
            }),
            table: Some(Box::new(ExpertTable {
                dev,
                host: std::sync::Mutex::new(addrs.into_iter().zip(on_host).collect()),
                _copies: Vec::new(),
                segs: segs
                    .into_iter()
                    .zip(seg_slots)
                    .map(|(buf, slots)| Segment { buf, slots })
                    .collect(),
                stride: geom.stride,
            })),
            host_cache: host_cache.then(|| {
                Box::new(std::sync::Mutex::new(HostExpertCache::new(
                    set, name, per_expert, home_addr, experts,
                )))
            }),
        })
    }

    /// As [`Self::load`]; with `host` the weights stay in pinned host memory that the kernels read over the bus (expert
    /// offload). With a `layout` (the test switch) the routed experts are published with a pointer table.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_in(
        hip: &Hip,
        set: &GgufSet,
        name: &str,
        cols: usize,
        rows: usize,
        experts: usize,
        host: bool,
        layout: Option<ExpertTableLayout>,
    ) -> Result<Self, HipError> {
        let TensorView {
            ty: kind,
            data,
            row_bytes,
        } = weights(set, name, (cols, rows, experts), loadable_kind)?;
        let per_expert = row_bytes * rows;
        // Ternary Bonsai `PTQ1_0` (1.75 bits) matrices run through the 2-bit `PQ2_0` layout on the device: the same trits and
        // scales (repacked at load, about 21% more video memory for the matrix), decoded by the faster kernel. The token
        // embedding stays as stored (the host gathers its rows from the file's bytes). `STRATA_PTQ1_REPACK=0` keeps the 1.75-bit
        // layout.
        if kind == GgmlType::Ptq1_0
            && experts == 1
            && layout.is_none()
            && !host
            && name != "token_embd.weight"
            && cols.is_multiple_of(128)
            && ptq1_repack_enabled()
        {
            let packed = repack_ptq1_0_as_pq2_0(data);
            let per = Self::tensor_bytes(GgmlType::Pq2_0, cols, rows, 1)
                .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
            if packed.len() != per {
                return Err(HipError::Invalid(format!(
                    "{name}: repacked {} bytes, expected {per}",
                    packed.len()
                )));
            }
            return Self::assemble(
                hip,
                GgmlType::Pq2_0,
                (cols, rows, 1),
                (hip.buffer(&packed)?, None),
                per,
                false,
            );
        }
        let (buf, table) = match layout {
            None => {
                let buf = if host {
                    hip.buffer_host(data)?
                } else {
                    hip.buffer(data)?
                };
                (buf, None)
            }
            Some(layout) => {
                let (buf, table) =
                    Self::publish_table(hip, name, data, host, experts, per_expert, layout)?;
                (buf, Some(table))
            }
        };
        Self::assemble(
            hip,
            kind,
            (cols, rows, experts),
            (buf, table),
            per_expert,
            host,
        )
    }

    /// The per-head value and key expansions of a legacy unsplit `attn_kv_b.weight` (`[kv_lora -> n_head * (nope + v_dim)]`, per head `nope`
    /// key rows then `v_dim` value rows), as the split `attn_v_b` / `attn_k_b` matrices (`wk_b`, `wv_b`) the device MLA attention takes.
    ///
    /// The value rows are the file's own blocks (byte-copied per head). The key half is stored transposed in the legacy layout, so it is
    /// dequantised, transposed and **requantised to Q8_0** (`nope` must be a multiple of 32): the key expansion is not bit-identical to the
    /// CPU engine's f32 one.
    pub(crate) fn legacy_kv_b(
        hip: &Hip,
        set: &GgufSet,
        name: &str,
        (nope, vd, kl, nh): (usize, usize, usize, usize),
    ) -> Result<(Self, Self), HipError> {
        let rows = crate::product(&[nh, nope.saturating_add(vd)]);
        if !nope.is_multiple_of(32) {
            return Err(HipError::Unsupported(format!(
                "{name}: {nope} key rows have no device split (a multiple of 32 does)"
            )));
        }
        let TensorView {
            ty: kind,
            data,
            row_bytes: rb,
        } = weights(set, name, (kl, rows, 1), exact_kind)?;
        let (kbytes, vbytes) = split_kv_b(kind, data, (nope, vd, kl), rb)
            .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
        let wk_b = Self::assemble(
            hip,
            GgmlType::Q8_0,
            (nope, kl, nh),
            (hip.buffer(&kbytes)?, None),
            kl * Self::row_bytes(GgmlType::Q8_0, nope),
            false,
        )?;
        let wv_b = Self::assemble(
            hip,
            kind,
            (kl, vd, nh),
            (hip.buffer(&vbytes)?, None),
            vd * rb,
            false,
        )?;
        Ok((wk_b, wv_b))
    }

    /// The matrix around an uploaded buffer: the scratch of the kinds' fast paths.
    fn assemble(
        hip: &Hip,
        kind: GgmlType,
        (cols, rows, experts): (usize, usize, usize),
        (buf, table): (Buffer, Option<Box<ExpertTable>>),
        per_expert: usize,
        host: bool,
    ) -> Result<Self, HipError> {
        // the bytes per copy must be exactly one copy of the shape: a caller that computed them another way would
        // otherwise publish a stride that makes every later expert read start inside the previous one
        let expect = Self::tensor_bytes(kind, cols, rows, 1)?;
        if per_expert != expect {
            return Err(HipError::Invalid(format!(
                "{per_expert} bytes per copy, but {rows} rows of {cols} {} values take {expect}",
                kind.name()
            )));
        }
        let q8k = q8k_scratch(hip, kind, cols)?;
        // the fast matvec (ADR 0029): a device matrix (plain, or the experts of a routed tensor without a pointer table)
        // of a kind the native kernels run, with whole blocks per row. The expert-indexed launch also takes a table-less
        // tensor whose experts sit in pinned host memory: it reads them at a fixed stride with the coalesced per-row
        // kernel, which is the point of the offload path (the exact kernel's one-row-per-thread reads are scattered).
        let block_ok = cols.is_multiple_of(kind.block_elems().max(32));
        let plain_ok = hip.fast_matvec() && !host && table.is_none() && block_ok;
        let plain = if plain_ok && Hip::mmvq_supported(kind) {
            Some(hip.alloc(crate::shapes::q8_1_scratch(cols, 8))?)
        } else {
            None
        };
        let float_fast = (plain_ok
            && experts == 1
            && cols.is_multiple_of(4)
            && matches!(kind, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16))
        .then_some(kind);
        let ids = if hip.fast_matvec()
            && table.is_none()
            && block_ok
            && experts > 1
            && Hip::mmvq_ids_supported(kind)
        {
            Some(hip.alloc(2 * crate::shapes::q8_1_scratch(cols, 8))?)
        } else {
            None
        };
        let fast = (plain.is_some() || ids.is_some() || float_fast.is_some()).then(|| {
            Box::new(FastMat {
                plain,
                ids,
                float_fast,
                table_grouped: false,
            })
        });
        Ok(Self {
            kind,
            buf,
            cols,
            rows,
            per_expert,
            q8k,
            fast,
            table,
            host_cache: None,
        })
    }

    /// Stores the experts in the layout's slots and publishes the pointer table (ADR 0021 stage 1, test only). The
    /// tensor's own buffer holds expert `e` at `perm[e]`; the table entry of `e` is its bytes' address, which for
    /// `Mixed` may be a device copy instead. Returns the tensor's buffer and the table.
    #[allow(clippy::too_many_arguments)]
    fn publish_table(
        hip: &Hip,
        name: &str,
        data: &[u8],
        host: bool,
        experts: usize,
        per_expert: usize,
        layout: ExpertTableLayout,
    ) -> Result<(Buffer, Box<ExpertTable>), HipError> {
        let perm = slot_order(layout, name, experts);
        let mut stored = vec![0u8; data.len()];
        for (e, &slot) in perm.iter().enumerate() {
            stored[slot * per_expert..(slot + 1) * per_expert]
                .copy_from_slice(&data[e * per_expert..(e + 1) * per_expert]);
        }
        let buf = if host {
            hip.buffer_host(&stored)?
        } else {
            hip.buffer(&stored)?
        };
        // Mixed: the even (or, by seed, odd) experts also get a device copy, packed in expert order
        let copied = |e: usize| matches!(layout, ExpertTableLayout::Mixed(seed) if (e as u64 ^ seed) & 1 == 0);
        let n_copy = (0..experts).filter(|&e| copied(e)).count();
        let vram = if n_copy > 0 {
            Some(hip.alloc(n_copy * per_expert)?)
        } else {
            None
        };
        let mut host_map = Vec::with_capacity(experts);
        let mut next = 0usize;
        for e in 0..experts {
            match (copied(e), &vram) {
                (true, Some(v)) => {
                    hip.upload_at(
                        v,
                        next * per_expert,
                        &data[e * per_expert..(e + 1) * per_expert],
                    )?;
                    host_map.push((v.ptr as usize + next * per_expert, false));
                    next += 1;
                }
                _ => host_map.push((buf.ptr as usize + perm[e] * per_expert, buf.host)),
            }
        }
        let dev = hip.buffer(&table_bytes(&host_map))?;
        hip.note_expert_table();
        let copies = vram.into_iter().collect();
        Ok((
            buf,
            Box::new(ExpertTable {
                dev,
                host: std::sync::Mutex::new(host_map),
                _copies: copies,
                segs: Vec::new(),
                stride: 0,
            }),
        ))
    }

    /// Whether this matrix has an exact (CPU-order) kernel, which the token-batched launches need.
    pub(crate) fn exact(&self) -> bool {
        // the Ternary Bonsai types have no CPU-order kernel: they take the token-batched launches only through the native
        // (Q8_1) kernels, whose multi-column form serves every chunk size
        exact_kind(self.kind)
            || (matches!(self.kind, GgmlType::Pq2_0 | GgmlType::Ptq1_0)
                && self.fast.as_ref().is_some_and(|f| f.plain.is_some()))
    }

    /// Whether the matrix sits in pinned host memory (expert offload), and the bytes of one expert's copy (S23-R018).
    pub(crate) fn placement(&self) -> (bool, u64) {
        (self.buf.is_host(), self.per_expert as u64)
    }

    /// The table's host map (ADR 0021 stage 3): each expert's address, and whether it is its pinned home. `None` for a
    /// matrix without a table.
    pub(crate) fn table_entries(&self) -> Option<(Vec<usize>, Vec<bool>)> {
        let t = self.table.as_ref()?;
        let entries = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(entries.iter().copied().unzip())
    }

    /// Copies the home bytes of expert `hot` (outside, read from the pinned home) into the slot of expert `cold` (inside),
    /// host-to-device on the stream, and updates the host map: `hot` now points at the slot, `cold` at its home (ADR 0021
    /// stage 3, D6). The device table is not touched here: [`Self::upload_table`] publishes it.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `hot` is resident, `cold` is not, an index is out of range, the matrix has no table,
    /// or its home is not pinned host memory; [`HipError::Hip`] when the copy fails.
    pub(crate) fn swap_into_slot(
        &self,
        hip: &Hip,
        hot: usize,
        cold: usize,
    ) -> Result<(), HipError> {
        self.check_host_cache_usable()?;
        if !self.buf.is_host() {
            return Err(HipError::Invalid(
                "a placed matrix's home is not pinned host memory".into(),
            ));
        }
        let per = self.per_expert;
        let t = self
            .table
            .as_ref()
            .ok_or_else(|| HipError::Invalid("a placed matrix has no expert table".into()))?;
        let mut entries = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (slot, cold_home) = match entries.get(cold) {
            Some(&(slot, on_host)) => (slot, on_host),
            None => {
                return Err(HipError::Invalid(format!(
                    "expert {cold} outside its table"
                )));
            }
        };
        if cold_home {
            return Err(HipError::Invalid(format!("expert {cold} is not resident")));
        }
        match entries.get(hot) {
            Some(&(_, true)) => {}
            Some(_) => return Err(HipError::Invalid(format!("expert {hot} is resident"))),
            None => {
                return Err(HipError::Invalid(format!("expert {hot} outside its table")));
            }
        }
        // `home` is the pinned allocation of the whole tensor, `hot < n_expert` (the table lookup above) and each expert
        // is `per` bytes, so the range is inside it; homes are never written after load.
        let dst = Buffer::borrowed(slot as *mut std::os::raw::c_void, per, false);
        hip.swap_copy_check()?;
        // S19-R162: with the host cache the demoted expert's bytes are copied out of its device slot first, before the hot
        // upload below overwrites it (one stream orders them), so the pass needs no file read for it afterwards
        let staged_cold = match &self.host_cache {
            Some(cache) => {
                let mut c = cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let avoid = c.slot_index_of(hot);
                c.stage_from_device(hip, &mut entries, cold, slot, avoid)?
            }
            None => false,
        };
        self.upload_expert(hip, &dst, hot)?;
        entries[hot] = (slot, false);
        if !staged_cold {
            entries[cold] = self.demoted_entry(cold);
        }
        self.release_staged(hot)?;
        Ok(())
    }

    /// The table entry of an expert that is not on the device: its pinned home row, or with the host LRU cache the shared
    /// dummy (the next `ensure_host` that needs it stages it).
    fn demoted_entry(&self, e: usize) -> (usize, bool) {
        let cached = self.host_cache.is_some();
        home_entry(self.buf.address(), e, self.per_expert, cached)
    }

    /// Copies expert `e`'s bytes into the device buffer `dst`: from its pinned home row, from its staged host slot, or with
    /// the host cache from the GGUF mapping when it is not staged.
    fn upload_expert(&self, hip: &Hip, dst: &Buffer, e: usize) -> Result<(), HipError> {
        let per = self.per_expert;
        let Some(cache) = &self.host_cache else {
            // SAFETY: without the host cache this matrix's `buf` is the pinned allocation of the whole tensor
            // (`experts * per_expert` bytes, read-only after load), and the only callers (`swap_into_slot` and
            // `prepare_segment`) proved `e` lies in the matrix's `experts`-entry table.
            return unsafe { hip.upload_from_pinned(dst, self.buf.address() + e * per, per) };
        };
        let cache = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match cache.slot_addr_of(e) {
            // SAFETY: `slot_addr_of(e)` returns a live pinned slot belonging to this cache whose slot stride is at
            // least `per_expert` bytes; `e` was validated against the matrix table by the callers as above. The slot
            // may be released before the pass's `hip.sync()` (swap_into_slot/prepare_segment/publish_segment), but
            // any reuse before the sync is only another device copy on this same stream, stream-ordered after this
            // upload; no host CPU write, chunk drop/free or host staging touches the slot until the caller syncs.
            Some(addr) => unsafe { hip.upload_from_pinned(dst, addr, per) },
            None => {
                hip.upload(dst, cache.file_bytes(e)?)?;
                // the device holds the expert now: its file pages need not stay mapped (S19-R172)
                cache.release_file_bytes(e);
                Ok(())
            }
        }
    }

    /// With the host cache: expert `e` just moved to the device, so its staged slot (if any) is free again. The
    /// caller's pass must not run host CPU writes, chunk drops or host staging before its sync; pre-sync reuse is only
    /// another same-stream device copy ordered after any copy that reads the slot.
    fn release_staged(&self, e: usize) -> Result<(), HipError> {
        if let Some(cache) = &self.host_cache {
            cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .release_expert(e)?;
        }
        Ok(())
    }

    /// The device segments of a placed matrix (ADR 0021 stage 5): for each, its allocated bytes and the experts whose
    /// table entry points into it. `None` for a matrix that was not placed per expert.
    pub(crate) fn segment_residents(&self) -> Option<Vec<(usize, Vec<usize>)>> {
        let t = self.table.as_ref()?;
        if t.stride == 0 {
            return None;
        }
        let entries = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(
            t.segs
                .iter()
                .map(|seg| {
                    let (lo, hi) = (seg.buf.address(), seg.buf.address() + seg.buf.bytes());
                    let experts = entries
                        .iter()
                        .enumerate()
                        .filter(|&(_, &(addr, on_host))| !on_host && addr >= lo && addr < hi)
                        .map(|(e, _)| e)
                        .collect();
                    (seg.buf.bytes(), experts)
                })
                .collect(),
        )
    }

    /// The slots of each device segment of a placed matrix, in order (empty for any other).
    pub(crate) fn segment_slots(&self) -> Vec<usize> {
        self.table
            .as_ref()
            .map_or_else(Vec::new, |t| t.segs.iter().map(|s| s.slots).collect())
    }

    /// The padded bytes of one slot of a placed matrix (0 for any other).
    pub(crate) fn slot_stride(&self) -> usize {
        self.table.as_ref().map_or(0, |t| t.stride)
    }

    /// Takes device segment `index` out of a placed matrix (ADR 0021 stage 5, D10 shrink): every expert that lives in it
    /// points at its pinned home in the host map from now on. Returns the segment's buffer, still allocated, and the
    /// demoted experts. The caller uploads the table and synchronises the stream before dropping the buffer, so no kernel
    /// can read a freed slot. No allocation happens here, so a shrink never needs more video memory than it had.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a matrix that was not placed per expert, a home that is not pinned host memory, or a
    /// segment index out of range; nothing is changed then.
    pub(crate) fn detach_segment(
        &mut self,
        index: usize,
    ) -> Result<(Buffer, Vec<usize>), HipError> {
        self.check_host_cache_usable()?;
        if !self.buf.is_host() {
            return Err(HipError::Invalid(
                "a placed matrix's home is not pinned host memory".into(),
            ));
        }
        let cached = self.host_cache.is_some();
        let (per, home) = (self.per_expert, self.buf.address());
        let t = self
            .table
            .as_mut()
            .filter(|t| t.stride != 0)
            .ok_or_else(|| HipError::Invalid("a matrix without a per-expert placement".into()))?;
        if index >= t.segs.len() {
            return Err(HipError::Invalid(format!(
                "segment {index} of {} does not exist",
                t.segs.len()
            )));
        }
        let (lo, hi) = {
            let b = &t.segs[index].buf;
            (b.address(), b.address() + b.bytes())
        };
        let mut demoted = Vec::new();
        let mut entries = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (e, entry) in entries.iter_mut().enumerate() {
            if !entry.1 && entry.0 >= lo && entry.0 < hi {
                *entry = home_entry(home, e, per, cached);
                demoted.push(e);
            }
        }
        Ok((t.segs.remove(index).buf, demoted))
    }

    /// Allocates a device segment for `experts` of a placed matrix and fills it from the pinned homes (ADR 0021 stage 5,
    /// D10 grow). Nothing is published: the table and the segment list are untouched until [`Self::publish_segment`], so a
    /// failed allocation or copy leaves the matrix exactly as it was (the buffer is freed as it drops).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a matrix that was not placed per expert, an expert that is resident or out of range, or an
    /// empty list; [`HipError::Hip`] when the allocation or a copy fails.
    pub(crate) fn prepare_segment(&self, hip: &Hip, experts: &[usize]) -> Result<Buffer, HipError> {
        self.check_host_cache_usable()?;
        let t = self
            .table
            .as_ref()
            .filter(|t| t.stride != 0)
            .ok_or_else(|| HipError::Invalid("a matrix without a per-expert placement".into()))?;
        if experts.is_empty() {
            return Err(HipError::Invalid("a segment of no experts".into()));
        }
        {
            let entries = t
                .host
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for &e in experts {
                match entries.get(e) {
                    Some(&(_, true)) => {}
                    Some(_) => return Err(HipError::Invalid(format!("expert {e} is resident"))),
                    None => return Err(HipError::Invalid(format!("expert {e} outside its table"))),
                }
            }
        }
        let (per, stride) = (self.per_expert, t.stride);
        let seg = hip.alloc_segment(experts.len() * stride)?;
        for (j, &e) in experts.iter().enumerate() {
            hip.swap_copy_check()?;
            // `home` is the pinned allocation of the whole tensor and `e < n_expert` (checked above)
            let dst = Buffer::borrowed(
                (seg.address() + j * stride) as *mut std::os::raw::c_void,
                per,
                false,
            );
            self.upload_expert(hip, &dst, e)?;
        }
        Ok(seg)
    }

    /// Publishes a segment made by [`Self::prepare_segment`]: `experts[j]` now points at slot `j` of it, and the segment
    /// joins the list. The device table is uploaded by [`Self::upload_table`], on the stream after the copies.
    ///
    /// Releases the experts' staged host slots before the caller's sync. That is safe while the copies queued by
    /// `prepare_segment` are on the same stream: pre-sync reuse of a slot is only another device copy on that stream
    /// (including `take_slot` picking a released or evicted slot as victim), stream-ordered after their reads. On
    /// success the caller (`grow_pass`) uploads the table and calls `hip.sync()` before any host CPU write, chunk
    /// drop or host staging for the next iteration/request. If a caller takes an error path before sync, it must treat
    /// the placement/model as poisoned and not use the released host slots from the host side.
    pub(crate) fn publish_segment(&mut self, seg: Buffer, experts: &[usize]) {
        for &e in experts {
            if let Err(err) = self.release_staged(e) {
                tracing::error!(
                    target: "strata::device",
                    error = %err,
                    "cannot release a poisoned host-cache slot when publishing a device segment"
                );
            }
        }
        let t = self.table.as_mut().expect("prepared on a placed matrix");
        let mut entries = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (j, &e) in experts.iter().enumerate() {
            entries[e] = (seg.address() + j * t.stride, false);
        }
        t.segs.push(Segment {
            buf: seg,
            slots: experts.len(),
        });
    }

    /// Uploads the host map to the device table the kernels read (ADR 0021 stage 3), on the stream after the copies.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the matrix has no table; [`HipError::Hip`] when the upload fails.
    pub(crate) fn upload_table(&self, hip: &Hip) -> Result<(), HipError> {
        self.check_host_cache_usable()?;
        let t = self
            .table
            .as_ref()
            .ok_or_else(|| HipError::Invalid("a placed matrix has no expert table".into()))?;
        let entries = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let bytes = table_bytes(&entries);
        drop(entries);
        hip.upload(&t.dev, &bytes)
    }

    /// Makes every selected host expert resident in the LRU cache and publishes the table (Q5). A matrix on the
    /// pinned-home path, or one with no table, is a no-op.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for an expert id outside the table; [`HipError::Hip`] on a copy or upload failure.
    pub(crate) fn ensure_host(
        &self,
        hip: &Hip,
        ids: &[usize],
        keep: &[usize],
    ) -> Result<(), HipError> {
        let Some(cache) = &self.host_cache else {
            return Ok(());
        };
        let t = self
            .table
            .as_ref()
            .ok_or_else(|| HipError::Invalid("a host-cached matrix has no expert table".into()))?;
        let mut host = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ensure(hip, &mut host, &t.dev, ids, keep)
    }

    /// The staged host experts whose pinned bytes differ from the GGUF's (0 without a host cache). The caller syncs the
    /// stream first, so no copy into a slot is in flight.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when an expert's range is outside its tensor.
    pub(crate) fn host_staged_mismatches(&self) -> Result<usize, HipError> {
        let Some(cache) = &self.host_cache else {
            return Ok(0);
        };
        let cache = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut bad = 0;
        for id in 0..cache.experts() {
            if let Some(staged) = cache.staged_bytes(id)
                && staged != cache.file_bytes(id)?
            {
                bad += 1;
            }
        }
        Ok(bad)
    }

    /// The weight type.
    pub(crate) fn kind(&self) -> GgmlType {
        self.kind
    }

    /// Whether expert `id` of this tabled matrix lives in host memory (not in a device slot). `false` for a matrix
    /// without a table or an id outside it.
    pub(crate) fn expert_on_host(&self, id: usize) -> bool {
        self.table.as_ref().is_some_and(|t| {
            t.host
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(id)
                .is_some_and(|&(_, on_host)| on_host)
        })
    }

    /// Compares the device copy of the expert table (addresses and host-resident bytes) with the host map; the number of
    /// differing bytes (0 for a matrix without a table). A diagnostic for the ADR 0053 tests.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the download fails.
    pub(crate) fn table_mismatches(&self, hip: &Hip) -> Result<usize, HipError> {
        let Some(t) = &self.table else {
            return Ok(0);
        };
        let want = table_bytes(
            &t.host
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        hip.sync()?;
        let got = hip.download(&t.dev, want.len())?;
        Ok(want.iter().zip(&got).filter(|(a, b)| a != b).count())
    }

    /// The device table buffer and the byte offset of its per-expert host-resident bytes (`n_expert * 8`), for
    /// `Hip::expert_split`; `None` without a table.
    #[allow(dead_code)] // consumed by the ADR 0053 step 1c wiring
    pub(crate) fn split_table(&self) -> Option<(&Buffer, usize)> {
        let t = self.table.as_ref()?;
        let n = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        Some((&t.dev, n * 8))
    }

    /// The host LRU cache of this matrix, locked: the CPU expert pool reads staged experts through it
    /// (`HostExpertCache::staged_bytes`), and holding the guard keeps them in place. `None` without a host cache.
    pub(crate) fn host_cache(&self) -> Option<std::sync::MutexGuard<'_, HostExpertCache>> {
        self.host_cache
            .as_ref()
            .map(|c| c.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
    }

    /// The stable address of this matrix's host-cache mutex, for the staging owner to preserve and poison source
    /// chunks after a failed copy wait (ADR 0060 D6). Valid while this matrix (and its model) lives; `HipQwen4`
    /// declares its stager before its layers, so every stager call and drop happens while these caches are alive.
    pub(crate) fn host_cache_addr(&self) -> Option<usize> {
        self.host_cache
            .as_ref()
            .map(|c| std::ptr::from_ref(&**c) as usize)
    }

    /// Whether a failed staging wait poisoned this matrix's host cache (ADR 0060 D6).
    fn host_cache_poisoned(&self) -> bool {
        self.host_cache.as_ref().is_some_and(|c| {
            c.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_poisoned()
        })
    }

    /// Refuses mutating matrix operations after a failed staging wait poisoned the host cache (ADR 0060 D6).
    fn check_host_cache_usable(&self) -> Result<(), HipError> {
        if self.host_cache_poisoned() {
            return Err(poisoned_error());
        }
        Ok(())
    }

    /// The pinned bytes one expert takes in the host cache; `None` for a matrix without one.
    pub(crate) fn host_slot_bytes(&self) -> Option<usize> {
        self.host_cache.as_ref().map(|c| {
            c.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .slot_bytes()
        })
    }

    /// Stages `ids` (hottest first) into the host cache at load (see `HostExpertCache::preload`); 0 for a matrix
    /// without a host cache.
    ///
    /// # Errors
    /// [`HipError::Hip`] on an allocation, copy or upload failure.
    pub(crate) fn preload_host(&self, hip: &Hip, ids: &[usize]) -> Result<usize, HipError> {
        let (Some(cache), Some(t)) = (&self.host_cache, &self.table) else {
            return Ok(0);
        };
        let mut host = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .preload(hip, &mut host, &t.dev, ids)
    }

    /// Grows this matrix's host cache until `slots` live slots are free, as far as the policy grants (S19-R142); returns
    /// the slots added, 0 for a matrix without a host cache or without a host-resident expert (a swap pass moves experts
    /// within a layer, so such a matrix never misses).
    pub(crate) fn reserve_host_free(&self, hip: &Hip, slots: usize) -> Result<usize, HipError> {
        let (Some(cache), Some(t)) = (&self.host_cache, &self.table) else {
            return Ok(0);
        };
        // the lock order of `ensure_host`: the table map, then the cache
        let host = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !host.iter().any(|&(_, on_host)| on_host) {
            return Ok(0);
        }
        cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .reserve_free(hip, slots)
    }

    /// The host-cached experts of this matrix as (expert, pinned address, pinned chunk), in address order, and the slot
    /// stride (S19-R121); empty for a matrix without a host cache.
    pub(crate) fn host_resident(&self) -> (Vec<(usize, usize, usize)>, usize) {
        let (Some(cache), Some(t)) = (&self.host_cache, &self.table) else {
            return (Vec::new(), 0);
        };
        // the lock order of `ensure_host`: the table map, then the cache
        let host = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let c = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (c.resident(&host), c.slot_bytes())
    }

    /// The bytes one expert of this matrix takes (its slot holds this many, then padding).
    pub(crate) fn expert_bytes(&self) -> usize {
        self.per_expert
    }

    /// The bytes of a pointer table with the current map, except that each expert in `staged` (expert, device address)
    /// that the map still has in host memory points at its staged copy instead (S19-R121; device-resident experts keep
    /// their slot). `None` for a matrix without a table.
    pub(crate) fn staged_table_bytes(&self, staged: &[(usize, usize)]) -> Option<Vec<u8>> {
        let t = self.table.as_ref()?;
        let mut entries = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        for &(e, addr) in staged {
            if let Some(x) = entries.get_mut(e)
                && x.1
            {
                *x = (addr, false);
            }
        }
        Some(table_bytes(&entries))
    }

    /// [`Self::matvec_grouped`] with another pointer table (`table`, from [`Self::staged_table_bytes`]; device or pinned host
    /// memory).
    ///
    /// Trusted-producer helper: the only caller (`model4`) passes the pinned table `ExpertStager::tables` built from
    /// `staged_table_bytes` for the current staged slot (every entry is a live expert address: a device segment, the
    /// staged slot scratch held by the stager until `release`, or a matrix home) and `tiles` built by `group_build` on
    /// this stream for the same ids.
    ///
    /// # Errors
    /// As [`Self::matvec_grouped`]; [`HipError::Invalid`] when the matrix has no table or `table` is shorter than its own.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_grouped_with(
        &self,
        hip: &Hip,
        x_q81: &Buffer,
        x_div: usize,
        y: &Buffer,
        tiles: (&Buffer, &Buffer, &Buffer),
        max_tiles: usize,
        table: &Buffer,
    ) -> Result<(), HipError> {
        let own = self
            .table
            .as_ref()
            .ok_or_else(|| HipError::Invalid("a staged table for a matrix without one".into()))?;
        if table.bytes < own.dev.bytes {
            return Err(HipError::Invalid(format!(
                "staged table of {} bytes for a {}-byte table",
                table.bytes, own.dev.bytes
            )));
        }
        // SAFETY: the sole caller (`model4.rs`) passes `table` from `ExpertStager::tables`, built by
        // `Mat::staged_table_bytes` with the same `n_expert` entries as this matrix's own table (every entry points at
        // a live expert copy: resident segment, staged host slot or slot scratch held by the stager until release),
        // and `tiles` from `group_build` on this stream for the same ids; the staged matrix's own entries came from
        // its load/placement table. `table.bytes >= own.dev.bytes` was checked above.
        unsafe {
            hip.mmvq_grouped(
                self.kind,
                &self.buf,
                self.per_expert,
                x_q81,
                x_div,
                y,
                (self.cols, self.rows),
                tiles,
                max_tiles,
                Some(table),
            )
        }
    }

    /// The bytes of this matrix's device pointer table (0 without one).
    pub(crate) fn table_len(&self) -> usize {
        self.table.as_ref().map_or(0, |t| t.dev.bytes)
    }

    /// Queues the file reads of the experts in `ids` that [`Self::ensure_host`] would stage (see `HostExpertCache::hint`).
    pub(crate) fn hint_host(&self, ids: &[usize]) {
        let (Some(cache), Some(t)) = (&self.host_cache, &self.table) else {
            return;
        };
        let host = t
            .host
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .hint(&host, ids);
    }

    /// Whether this expert matrix has an expert-bucketed kernel (Q4_K, Q5_K, Q6_K).
    pub(crate) fn bucketable(&self) -> bool {
        self.per_expert > 0 && matches!(self.kind, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
    }

    /// The expert-bucketed matvec over the chunk's tile table: `y[p] = W(expert of p) * x[p / pair_div]` for the `np`
    /// pairs, the activation rows Q8_K (`xd`, `xq`) quantised by the caller.
    ///
    /// Trusted-producer helper: the only caller (`moe.rs`'s `qwen3moe` bucketed chunk path) calls `bucket_build` on
    /// `c.ids` (written by `router_rows` over `s.experts`) and these matrices (loaded for the same `s.experts`) on this
    /// stream immediately before; a table, when present, holds valid expert addresses for those experts.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_bucketed(
        &self,
        hip: &Hip,
        tiles: &ExpertTiles,
        xd: &Buffer,
        xq: &Buffer,
        pair_div: usize,
        y: &Buffer,
        np: usize,
    ) -> Result<(), HipError> {
        // SAFETY: the sole caller (`moe.rs`, `qwen3moe` bucketed chunk path) fills `tiles` with `bucket_build(&c.ids,
        // np, s.experts, &c.tiles)` immediately before these launches on this stream; `c.ids` came from `router_rows`
        // over `s.experts`, the matrix has the same `s.experts` routing, and its table (when present) holds valid
        // expert addresses for those experts. The tile contents and table entries are therefore in range.
        unsafe {
            hip.bucket_matvec(
                self.kind,
                &self.buf,
                self.per_expert,
                xd,
                xq,
                y,
                self.cols,
                self.rows,
                pair_div,
                np,
                tiles,
                self.table.as_ref().map(|t| &t.dev),
            )
        }
    }

    /// The fast native matvec on `ncols` activation rows already quantised to Q8_1 in `xq` (one quantisation serves every matrix
    /// that reads the same activation). Only for a matrix with a native kernel ([`Self::has_plain`]).
    pub(crate) fn matvec_pre(
        &self,
        hip: &Hip,
        xq: &Buffer,
        y: &Buffer,
        ncols: usize,
        q128: bool,
    ) -> Result<(), HipError> {
        if q128 {
            // a prompt chunk quantised with one scale per 128 values
            return hip.mmq128_pre(self.kind, &self.buf, xq, y, (self.cols, self.rows), ncols);
        }
        // a window of several rows on the ternary types reads the weights once on the int8 matrix cores (the dp4a columns apply
        // every column's arithmetic to the same weights: three columns cost half as much again as one)
        if ncols >= 2
            && crate::gemm::mmq_takes(self.kind, (self.cols, self.rows))
            && Hip::mmq_enabled()
        {
            return hip.mmq_rows(self.kind, &self.buf, xq, y, (self.cols, self.rows), ncols);
        }
        hip.mmvq_pre_cols(self.kind, &self.buf, xq, y, self.cols, self.rows, ncols)
    }

    /// [`Self::matvec_pre`] of `self` into `y` and of `other` into `y_other`, both on the same quantised input. One decode row
    /// of two Ternary Bonsai matrices (Q2_0 or PQ2_0) of one kind and input width (their rows may differ) runs as one launch (the PAIR mode of the one-column kernel:
    /// each output is its own single launch's, bit for bit); anything else is two [`Self::matvec_pre`] calls.
    ///
    /// # Errors
    /// As [`Self::matvec_pre`].
    pub(crate) fn matvec_pre_pair(
        &self,
        other: &Mat,
        hip: &Hip,
        xq: &Buffer,
        (y, y_other): (&Buffer, &Buffer),
        ncols: usize,
        q128: bool,
    ) -> Result<(), HipError> {
        let pairable = ncols == 1
            && !q128
            && matches!(self.kind, GgmlType::Pq2_0 | GgmlType::Q2_0)
            && self.kind == other.kind
            && self.cols == other.cols
            && self.has_plain()
            && other.has_plain()
            && Hip::pair_launch_enabled();
        if pairable {
            return hip.mmvq_pair_pre(
                self.kind,
                (&self.buf, &other.buf),
                xq,
                (y, y_other),
                self.cols,
                (self.rows, other.rows),
            );
        }
        self.matvec_pre(hip, xq, y, ncols, q128)?;
        other.matvec_pre(hip, xq, y_other, ncols, q128)
    }

    /// [`Self::matvec_pre`] of `self`, `b` and `c` into `y`, `yb` and `yc`, all on the same quantised input. One decode row of three Ternary
    /// Bonsai matrices (Q2_0 or PQ2_0) of one kind and input width runs as one launch (each output is its single launch's, bit for bit);
    /// anything else is the pair launch of `b` and `c` after `self`, or single calls. Used for q, k and v.
    ///
    /// # Errors
    /// As [`Self::matvec_pre`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_pre_triple(
        &self,
        (b, c): (&Mat, &Mat),
        hip: &Hip,
        xq: &Buffer,
        (y, yb, yc): (&Buffer, &Buffer, &Buffer),
        ncols: usize,
        q128: bool,
    ) -> Result<(), HipError> {
        let tripleable = ncols == 1
            && !q128
            && matches!(self.kind, GgmlType::Pq2_0 | GgmlType::Q2_0)
            && self.kind == b.kind
            && self.kind == c.kind
            && self.cols == b.cols
            && self.cols == c.cols
            && self.has_plain()
            && b.has_plain()
            && c.has_plain()
            && Hip::pair_launch_enabled()
            && Hip::triple_launch_enabled();
        if tripleable {
            return hip.mmvq_triple_pre(
                self.kind,
                [&self.buf, &b.buf, &c.buf],
                xq,
                [y, yb, yc],
                self.cols,
                [self.rows, b.rows, c.rows],
            );
        }
        self.matvec_pre(hip, xq, y, ncols, q128)?;
        b.matvec_pre_pair(c, hip, xq, (yb, yc), ncols, q128)
    }

    /// Whether the matrix is a plain device matrix the native Q8_1 kernels run ([`Self::matvec_pre`] takes it).
    pub(crate) fn has_plain(&self) -> bool {
        self.table.is_none()
            && self.buf.bytes / self.per_expert.max(1) == 1
            && self.fast.as_ref().is_some_and(|f| f.plain.is_some())
    }

    /// Whether the matrix reads the Q8_0 quantisation of its input (Q8_0, IQ4_NL and Q2_0 weights).
    pub(crate) fn wants_q8_0(&self) -> bool {
        matches!(
            self.kind,
            GgmlType::Q8_0
                | GgmlType::Iq4Nl
                | GgmlType::Q2_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q4_1
                | GgmlType::Q5_1
                | GgmlType::Mxfp4
        )
    }

    /// Whether a token-batched call on this matrix reads the Q8_0 quantisation of its input: a Q8_0-family kind that the native
    /// fast matvec does not take (that one, and the float kinds, read the f32 activation). Conservative: `true` whenever the
    /// quantised copy might be read.
    pub(crate) fn needs_q8_0_input(&self) -> bool {
        self.wants_q8_0() && !self.fast.as_ref().is_some_and(|f| f.plain.is_some())
    }

    /// Whether the grouped expert launch ([`Self::matvec_grouped`]) can run this routed matrix: resident without a pointer table, in fast
    /// mode, of a kind with a grouped kernel and whole 32-blocks per row.
    pub(crate) fn grouped_ok(&self) -> bool {
        let supported = Hip::grouped_supported(self.kind) && self.cols.is_multiple_of(32);
        match &self.table {
            Some(_) => supported && self.fast.as_ref().is_some_and(|f| f.table_grouped),
            None => supported && self.fast.as_ref().is_some_and(|f| f.ids.is_some()),
        }
    }

    /// Whether the expert-indexed native launch ([`Self::matvec_slots`], [`Self::matvec_rows`] with ids) takes this routed matrix.
    pub(crate) fn fast_ids_ok(&self) -> bool {
        self.fast.as_ref().is_some_and(|f| f.ids.is_some())
    }

    /// Whether a token-batched call of up to the chunk rows runs without an exact scratch of 16 rows: a native plain matrix, the fast F32
    /// matvec, or a float kind's row kernel (which reads the f32 activation directly).
    pub(crate) fn fast_rows_ok(&self) -> bool {
        matches!(self.kind, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16)
            || self
                .fast
                .as_ref()
                .is_some_and(|f| f.plain.is_some() || f.float_fast.is_some())
    }

    /// The grouped expert matvec of a prompt chunk: each tile of the pair table multiplies its expert by the Q8_1 rows of its pairs
    /// (pair `p` reads row `p / x_div` of `x_q81`), `y[p * rows + r]`.
    ///
    /// Trusted-producer helper: `tiles` is the tile table just built by `group_build` on this stream from ids written
    /// by the layer's router over this matrix's expert count (the grouped-prefill and MLA per-head callers in `moe`,
    /// `model35`, `model4`, `gptoss`, `deepseek2`, `mla` and `chunk` all do `group_build` immediately before); a table,
    /// when present, holds valid expert addresses for those experts.
    pub(crate) fn matvec_grouped(
        &self,
        hip: &Hip,
        x_q81: &Buffer,
        x_div: usize,
        y: &Buffer,
        tiles: (&Buffer, &Buffer, &Buffer),
        max_tiles: usize,
    ) -> Result<(), HipError> {
        // SAFETY: every caller `group_build`s `tiles` on this stream for ids routed over the layer's expert count,
        // matching this matrix's experts; its table entries point at live expert bytes of this matrix (load, placement,
        // swap and host-cache code update both together). The activation/output buffers were sized by the caller.
        unsafe {
            hip.mmvq_grouped(
                self.kind,
                &self.buf,
                self.per_expert,
                x_q81,
                x_div,
                y,
                (self.cols, self.rows),
                tiles,
                max_tiles,
                self.table.as_ref().map(|t| &t.dev),
            )
        }
    }

    /// [`Self::wants_q8_0`] for a call of [`Self::matvec`] on one token: false when the fast native kernel (its own Q8_1
    /// activation) takes the call.
    pub(crate) fn wants_q8_0_matvec(&self) -> bool {
        self.wants_q8_0() && !self.fast.as_ref().is_some_and(|f| f.plain.is_some())
    }

    /// [`Self::wants_q8_0`] for the expert-indexed launches ([`Self::matvec_slots`], [`Self::matvec_rows`] with expert ids): false
    /// when the fast expert-indexed native kernel takes them.
    pub(crate) fn wants_q8_0_ids(&self) -> bool {
        self.wants_q8_0() && !self.fast.as_ref().is_some_and(|f| f.ids.is_some())
    }

    /// Whether [`Self::matvec_rows_silu_scale`] takes this matrix: a plain BF16 matrix with rows of more than 1024 inputs.
    pub(crate) fn silu_epilogue_ok(&self) -> bool {
        self.table.is_none()
            && self.kind == GgmlType::Bf16
            && self.cols > 1024
            && self.cols.is_multiple_of(8)
            && self
                .fast
                .as_ref()
                .is_some_and(|f| f.float_fast == Some(GgmlType::Bf16))
    }

    /// `y = silu(W * x * ...)`: [`Self::matvec_rows`] followed by `silu(y * scale)` in the matvec's own write.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when [`Self::silu_epilogue_ok`] does not hold; [`HipError::Hip`] on a launch failure.
    pub(crate) fn matvec_rows_silu_scale(
        &self,
        hip: &Hip,
        x: &Buffer,
        y: &Buffer,
        ntok: usize,
        scale: f32,
    ) -> Result<(), HipError> {
        if !self.silu_epilogue_ok() {
            return Err(HipError::Invalid(
                "the silu epilogue needs a plain BF16 matrix of more than 1024 inputs".into(),
            ));
        }
        hip.matvec_bf16_silu_fast_rows(&self.buf, x, y, self.cols, self.rows, ntok, scale)
    }

    /// The weights, when [`Self::matvec_rows`] of one row runs `k_matvec_f32_fast` on them: a plain one-expert F32 matrix on
    /// the fast float path with a width divisible by 4. For launches that fuse that matvec (S19-R137).
    pub(crate) fn f32_fast_weights(&self) -> Option<&Buffer> {
        (self.table.is_none()
            && self.buf.bytes / self.per_expert.max(1) == 1
            && self
                .fast
                .as_ref()
                .is_some_and(|f| f.plain.is_none() && f.float_fast == Some(GgmlType::F32))
            && self.cols.is_multiple_of(4))
        .then_some(&self.buf)
    }

    /// [`Self::matvec_rows`] of `self` and `other` on the same rows `x`, with one launch where both are plain F32 matrices of one
    /// shape on the fast float path (each output equals its own launch's, bit for bit), else two launches.
    ///
    /// # Errors
    /// As [`Self::matvec_rows`].
    pub(crate) fn matvec_rows_pair_f32(
        &self,
        other: &Mat,
        hip: &Hip,
        x: &Buffer,
        q8: Option<(&Buffer, &Buffer)>,
        (y, y_other): (&Buffer, &Buffer),
        ntok: usize,
    ) -> Result<(), HipError> {
        if ntok > 0
            && self.f32_fast_weights().is_some()
            && other.f32_fast_weights().is_some()
            && self.cols == other.cols
            && self.rows == other.rows
            && Hip::pair_launch_enabled()
        {
            return hip.matvec_f32_fast_pair_rows(
                (&self.buf, &other.buf),
                x,
                (y, y_other),
                self.cols,
                self.rows,
                ntok,
            );
        }
        self.matvec_rows(hip, None, x, q8, y, ntok)?;
        other.matvec_rows(hip, None, x, q8, y_other, ntok)
    }

    /// Whether [`Self::matvec_rows_pair_bf16`] takes `self` and `other`: plain BF16 matrices of one shape on the float fast path.
    pub(crate) fn pair_bf16_ok(&self, other: &Mat) -> bool {
        self.silu_epilogue_ok()
            && other.silu_epilogue_ok()
            && self.cols == other.cols
            && self.rows == other.rows
    }

    /// `self` and `other` on the same activation rows in one launch (equal to two [`Self::matvec_rows`] calls).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the pair does not qualify; [`HipError::Hip`] on a launch failure.
    pub(crate) fn matvec_rows_pair_bf16(
        &self,
        other: &Mat,
        hip: &Hip,
        x: &Buffer,
        (y, y_other): (&Buffer, &Buffer),
        ntok: usize,
    ) -> Result<(), HipError> {
        if !self.pair_bf16_ok(other) {
            return Err(HipError::Invalid(
                "the matrices do not form a plain BF16 pair of one shape".into(),
            ));
        }
        hip.matvec_bf16_pair_rows(
            (&self.buf, &other.buf),
            x,
            (y, y_other),
            self.cols,
            self.rows,
            ntok,
        )
    }

    /// Whether a one-token call can run on a Q8_1 row quantised once for several matrices: a plain device matrix on the
    /// native matvec (see [`Self::matvec_pre_q81`]).
    pub(crate) fn fast_q81_ok(&self) -> bool {
        self.table.is_none()
            && self.fast.as_ref().is_some_and(|f| f.plain.is_some())
            && self.buf.bytes / self.per_expert.max(1) == 1
    }

    /// The input width of the matrix.
    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    /// The output rows of the matrix.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// The weight buffer of a plain (untabled, single-copy) matrix.
    pub(crate) fn weights(&self) -> &Buffer {
        &self.buf
    }

    /// One token: `y = W * x` on `xq`, the Q8_1 row [`Hip::quantize_q8_1_native`] made of `x`. Equal to
    /// [`Self::matvec_rows`] with one row on a matrix where [`Self::fast_q81_ok`] holds.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a matrix that is not [`Self::fast_q81_ok`]; [`HipError::Hip`] on a launch failure.
    pub(crate) fn matvec_pre_q81(
        &self,
        hip: &Hip,
        xq: &Buffer,
        y: &Buffer,
    ) -> Result<(), HipError> {
        if !self.fast_q81_ok() {
            return Err(HipError::Invalid(
                "a shared Q8_1 row needs a plain native matrix".into(),
            ));
        }
        hip.mmvq_pre(self.kind, &self.buf, 0, xq, y, self.cols, self.rows)
    }

    /// Whether [`Self::matvec_pre_q81_pair`] takes `self` and `other`: two plain Q8_0 native matrices of one shape with at
    /// least 1024 inputs (the multi-column exact layout, where one column equals the single-column kernel).
    pub(crate) fn pairs_pre_q81(&self, other: &Mat) -> bool {
        self.kind == GgmlType::Q8_0
            && other.kind == GgmlType::Q8_0
            && self.cols >= 1024
            && self.cols == other.cols
            && self.rows == other.rows
            && self.fast_q81_ok()
            && other.fast_q81_ok()
    }

    /// One token on a shared Q8_1 row through two matrices in one launch; each output equals [`Self::matvec_pre_q81`].
    ///
    /// # Errors
    /// [`HipError::Invalid`] when [`Self::pairs_pre_q81`] does not hold; [`HipError::Hip`] on a launch failure.
    pub(crate) fn matvec_pre_q81_pair(
        &self,
        other: &Mat,
        hip: &Hip,
        xq: &Buffer,
        y: &Buffer,
        y_other: &Buffer,
    ) -> Result<(), HipError> {
        if !self.pairs_pre_q81(other) {
            return Err(HipError::Invalid(
                "the matrices do not form a Q8_0 pair on a shared Q8_1 row".into(),
            ));
        }
        hip.mmvq_pair_pre(
            GgmlType::Q8_0,
            (&self.buf, &other.buf),
            xq,
            (y, y_other),
            self.cols,
            (self.rows, self.rows),
        )
    }

    /// The Q8_K scratch a fused producer can quantise into for `rows` rows of this matrix's inputs, when the batched matvec
    /// would quantise to Q8_K itself ([`Self::wants_q8_k`]) and the scratch holds that many rows.
    pub(crate) fn q8k_scratch_for(&self, rows: usize) -> Option<(&Buffer, &Buffer)> {
        if !self.wants_q8_k() || rows == 0 || rows > CHUNK_ROWS || !self.cols.is_multiple_of(256) {
            return None;
        }
        self.q8k.as_ref().map(|(d, qs)| (d, qs))
    }

    /// Whether the batched matvec quantises its input to Q8_K (the K-quant and IQ kinds with scratch).
    pub(crate) fn wants_q8_k(&self) -> bool {
        !matches!(
            self.kind,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::Bf16
                | GgmlType::Q8_0
                | GgmlType::Iq4Nl
                | GgmlType::Q2_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q4_1
                | GgmlType::Q5_1
                | GgmlType::Mxfp4
        ) && self.q8k.is_some()
    }

    /// `ntok` token rows at once: `y[t] = W(expert of row t) * x[t]`, the expert of row `t` read on the device from
    /// `experts = (ids, slot, id_stride)` (expert `ids[t * id_stride + slot]`), or the one matrix when `None`. `q8` is the
    /// Q8_0 quantisation of the `ntok` rows (Q8_0 weights only); the K-quants quantise the rows themselves.
    ///
    /// Trusted-producer helper: an `experts` id buffer must hold `ntok * id_stride` entries (its `slot` included) and
    /// every selected id must be below this matrix's expert count (`experts` was loaded with that count), so any table
    /// entry it addresses is a live expert; the audited production callers are the model layers, which pass ids written
    /// by their router over the same expert count, the dense model's constant zero id, or (model4's host split) a
    /// host-written subset of those routed ids. The unsafe launches and `RowSel` construction live below.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a kind without an exact kernel; [`HipError::Invalid`] for too many rows.
    pub(crate) fn matvec_rows(
        &self,
        hip: &Hip,
        experts: Option<(&Buffer, usize, usize)>,
        x: &Buffer,
        q8: Option<(&Buffer, &Buffer)>,
        y: &Buffer,
        ntok: usize,
    ) -> Result<(), HipError> {
        self.matvec_rows_pre(hip, experts, x, q8, None, y, ntok)
    }

    /// [`Self::matvec_rows`] with the Q8_K quantisation of the `ntok` rows of `x` already made by the caller (`q8k`, the
    /// same bytes the matrix would make itself), which the K-quant kinds read instead of quantising `x` again.
    ///
    /// # Errors
    /// As [`Self::matvec_rows`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_rows_pre(
        &self,
        hip: &Hip,
        experts: Option<(&Buffer, usize, usize)>,
        x: &Buffer,
        q8: Option<(&Buffer, &Buffer)>,
        q8k: Option<(&Buffer, &Buffer)>,
        y: &Buffer,
        ntok: usize,
    ) -> Result<(), HipError> {
        self.matvec_rows_impl(hip, experts, x, q8, q8k, y, ntok, false)
    }

    /// The routed experts of one token at once: row `r` of `y` is `W(expert ids[r]) * x`, for `ntok` slots that all read
    /// the single activation row `x` (its quantisation `q8` / `q8k` is the one row too). One launch for what
    /// [`Self::matvec_rows`] does per slot with `experts = (ids, slot, used)` at one token; the arithmetic per row is the same.
    ///
    /// Trusted-producer helper: `ids` must hold `ntok` entries from the layer's router over this matrix's expert count
    /// (or the dense model's constant zero ids for its one expert); see [`Self::matvec_rows`].
    ///
    /// # Errors
    /// As [`Self::matvec_rows`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_slots(
        &self,
        hip: &Hip,
        ids: &Buffer,
        x: &Buffer,
        q8: Option<(&Buffer, &Buffer)>,
        q8k: Option<(&Buffer, &Buffer)>,
        y: &Buffer,
        ntok: usize,
    ) -> Result<(), HipError> {
        self.matvec_rows_impl(hip, Some((ids, 0, 1)), x, q8, q8k, y, ntok, true)
    }

    /// The routed matrices `self` and `other` (the gate and up of a layer) on one broadcast Q8_K row and one set of expert ids,
    /// in a single launch: `ntok` slots, `y` and `y_other` the outputs. Equal to two [`Self::matvec_slots`] calls with the
    /// same `q8k`.
    ///
    /// Trusted-producer helper: both matrices must share the layer's expert count and `ids` must hold `ntok` entries from
    /// that layer's router over it (the callers are the one-token and verify-window MoE paths of `model4`, gate/up of one
    /// layer); see [`Self::matvec_rows`].
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the pair does not qualify (see [`Self::pairs_with`]); [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matvec_slots_pair(
        &self,
        other: &Mat,
        hip: &Hip,
        ids: &Buffer,
        q8k: (&Buffer, &Buffer),
        y: &Buffer,
        y_other: &Buffer,
        ntok: usize,
    ) -> Result<(), HipError> {
        if !self.pairs_in_one_launch(other) || ntok == 0 || ntok > CHUNK_ROWS {
            return Err(HipError::Invalid(
                "the matrices do not form a routed pair of one shape".into(),
            ));
        }
        // SAFETY: `ids` comes from the layer's router over the same expert count as both matrices (they are the gate
        // and up of one MoE layer, and `pairs_in_one_launch` proves matching geometry and table presence); each id is
        // below that expert count, the ids buffer holds `ntok` i32 entries, and each table's entries were published
        // by the matrix's load/placement/swap code and point at live expert bytes.
        let sel = |m: &Mat| unsafe {
            let s = RowSel::rows(ntok, 0, 0, m.rows).with_experts(ids, 0, 1, m.per_expert);
            match &m.table {
                Some(t) => s.with_table(&t.dev),
                None => s,
            }
        };
        // SAFETY: as the selection proof above; the wrapper checks all buffer ranges and the broadcast form.
        unsafe {
            hip.matvec_q8k_pair_rows(
                self.kind,
                (&self.buf, &other.buf),
                q8k,
                (y, y_other),
                self.cols,
                self.rows,
                (&sel(self), &sel(other)),
            )
        }
    }

    /// Whether [`Self::matvec_slots_pair`] takes `self` and `other`: [`Self::pairs_with`], or the same shape in Q6_K
    /// (S19-R144: the wave kernel's rows for both matrices in one launch). Only the one-token routed pair uses the Q6_K form;
    /// the window paths keep [`Self::pairs_with`].
    pub(crate) fn pairs_in_one_launch(&self, other: &Mat) -> bool {
        self.pairs_with(other)
            || (self.kind == GgmlType::Q6K
                && other.kind == GgmlType::Q6K
                && self.cols == other.cols
                && self.rows == other.rows
                && self.per_expert == other.per_expert
                && self.cols.is_multiple_of(256)
                && self.table.is_some() == other.table.is_some()
                && self.fast.as_ref().is_none_or(|f| f.ids.is_none())
                && other.fast.as_ref().is_none_or(|f| f.ids.is_none()))
    }

    /// Whether `self` and `other` are routed matrices of the same Q8_K kind (not Q6_K) and shape, both with their own tables
    /// or both without: the pair the window paths and [`Self::matvec_slots_pair`] take.
    pub(crate) fn pairs_with(&self, other: &Mat) -> bool {
        self.wants_q8_k()
            && self.kind == other.kind
            && self.kind != GgmlType::Q6K
            && self.cols == other.cols
            && self.rows == other.rows
            && self.per_expert == other.per_expert
            && self.cols.is_multiple_of(256)
            && self.table.is_some() == other.table.is_some()
            && self.fast.as_ref().is_none_or(|f| f.ids.is_none())
            && other.fast.as_ref().is_none_or(|f| f.ids.is_none())
    }

    #[allow(clippy::too_many_arguments)]
    fn matvec_rows_impl(
        &self,
        hip: &Hip,
        experts: Option<(&Buffer, usize, usize)>,
        x: &Buffer,
        q8: Option<(&Buffer, &Buffer)>,
        q8k: Option<(&Buffer, &Buffer)>,
        y: &Buffer,
        ntok: usize,
        broadcast: bool,
    ) -> Result<(), HipError> {
        // at least `qwen4exp`'s default chunk; `STRATA_HIP_CHUNK_ROWS` may ask for up to 8192
        let limit = CHUNK_ROWS
            .max(hip.chunk_rows())
            .max(crate::QWEN4_CHUNK_ROWS);
        if ntok == 0 || ntok > limit {
            return Err(HipError::Invalid(format!(
                "{ntok} token rows outside 1..={limit}"
            )));
        }
        if experts.is_none() && self.table.is_some() {
            // a tabled matrix is routed: without the ids the rows would read the tensor's slots, not the experts
            return Err(HipError::Invalid(
                "a routed matrix with an expert table needs its expert ids".into(),
            ));
        }
        // SAFETY: every caller of `matvec_rows_impl` passes `experts` only with ids written by the layer's router over
        // this matrix's expert count (or the dense model's constant id 0 for its one-expert matrix), with a buffer of
        // `ntok * stride` entries; a matrix with a table requires `experts` (checked above) and its table entries were
        // published by the matrix's load/placement/swap code and point at live expert bytes. `ntok > 0` was checked.
        let sel = |xd_stride: usize| unsafe {
            // a broadcast activation is one row every output row reads (strides 0)
            let (x_stride, xd_stride) = if broadcast {
                (0, 0)
            } else {
                (self.cols, xd_stride)
            };
            let s = RowSel::rows(ntok, x_stride, xd_stride, self.rows);
            match (experts, &self.table) {
                (Some((ids, slot, stride)), table) => {
                    let s = s.with_experts(ids, slot, stride, self.per_expert);
                    match table {
                        Some(t) => s.with_table(&t.dev),
                        None => s,
                    }
                }
                (None, _) => s,
            }
        };
        if let (Some(scratch), Some((ids, slot, stride))) =
            (self.fast.as_ref().and_then(|f| f.ids.as_ref()), experts)
        {
            // the ids scratch holds 16 Q8_1 rows (`2 * q8_1_bytes(cols, 8)`): a top-k above that used to write past it
            if ntok > 16 {
                return Err(HipError::Invalid(format!(
                    "the expert-indexed fast matvec holds 16 rows, not {ntok}"
                )));
            }
            // fast mode, routed: one native launch over all the rows, the experts read on the device (ADR 0029)
            // SAFETY: the routed ids are valid for this matrix's expert count (the caller invariant above), this fast
            // form exists only when the matrix has no table (`assemble`), and `self.buf` holds those experts of
            // `per_expert` bytes; `mmvq_ids` checks the id buffer length, geometry and `per_expert`.
            return unsafe {
                hip.mmvq_ids(
                    self.kind,
                    &self.buf,
                    self.per_expert,
                    x,
                    broadcast,
                    scratch,
                    ids,
                    stride,
                    slot,
                    y,
                    self.cols,
                    self.rows,
                    ntok,
                )
            };
        }
        if let (Some(scratch), true, 1) = (
            self.fast.as_ref().and_then(|f| f.plain.as_ref()),
            !broadcast || ntok == 1,
            self.buf.bytes / self.per_expert.max(1),
        ) {
            // fast mode: up to eight rows per native launch (ADR 0029), or for a big batch the fp16 GEMM (ADR 0030). A fast
            // matrix is a plain one-expert tensor, so any expert ids a dense layer passes are all 0 and the rows read the
            // same weights
            // the ternary types multiply the quantised weights directly on the int8 matrix cores; the rest dequantise to fp16
            if ntok >= crate::gemm::MIN_ROWS
                && crate::gemm::mmq_takes(self.kind, (self.cols, self.rows))
                && hip
                    .mmq_f32(self.kind, &self.buf, x, y, self.cols, self.rows, ntok)
                    .is_ok()
            {
                return Ok(());
            }
            if ntok >= crate::gemm::MIN_ROWS
                && hip
                    .gemm_f16(self.kind, &self.buf, 0, x, y, self.cols, self.rows, ntok)
                    .is_ok()
            {
                return Ok(());
            }
            let mut done = 0;
            while done < ntok {
                let n = (ntok - done).min(8);
                hip.mmvq_at(
                    self.kind,
                    &self.buf,
                    0,
                    x,
                    done * self.cols * 4,
                    scratch,
                    y,
                    done * self.rows,
                    self.cols,
                    self.rows,
                    n,
                )?;
                done += n;
            }
            return Ok(());
        }
        if let Some(kind) = self.fast.as_ref().and_then(|f| f.float_fast)
            && (!broadcast || ntok == 1)
        {
            return match kind {
                GgmlType::F32 => {
                    hip.matvec_f32_fast_rows(&self.buf, x, y, self.cols, self.rows, ntok)
                }
                _ => hip.matvec_half_fast_rows(kind, &self.buf, x, y, self.cols, self.rows, ntok),
            };
        }
        match self.kind {
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => {
                // SAFETY: the selection invariants hold as documented at `sel`; the wrapper checks buffer ranges.
                unsafe {
                    hip.matvec_rows(
                        self.kind,
                        &self.buf,
                        0,
                        RowsAct::F32(x),
                        y,
                        self.cols,
                        self.rows,
                        &sel(0),
                    )
                }
            }
            GgmlType::Q8_0
            | GgmlType::Iq4Nl
            | GgmlType::Q2_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q4_1
            | GgmlType::Q5_1
            | GgmlType::Mxfp4 => {
                let (d, qs) = q8.ok_or_else(|| {
                    HipError::Invalid("a Q8_0 matvec needs the quantised activation".into())
                })?;
                // SAFETY: as above: the selection's ids/table and the checked activation form.
                unsafe {
                    hip.matvec_rows(
                        self.kind,
                        &self.buf,
                        0,
                        RowsAct::Q8_0(d, qs),
                        y,
                        self.cols,
                        self.rows,
                        &sel(self.cols / 32),
                    )
                }
            }
            kind if self.q8k.is_some() => {
                let (d, qs) = match q8k {
                    Some(pre) => pre,
                    None => {
                        let (d, qs) = self.q8k.as_ref().expect("checked");
                        let rows = if broadcast { 1 } else { ntok };
                        if rows > CHUNK_ROWS {
                            // the scratch buffers hold CHUNK_ROWS rows; quantising past them would write into the
                            // next allocation (a caller that wants more rows must pass a `q8k` of that size)
                            return Err(HipError::Invalid(format!(
                                "{} matvec of {rows} rows needs a larger q8_k scratch ({CHUNK_ROWS} rows)",
                                self.kind.name()
                            )));
                        }
                        hip.quantize_q8_k(x, d, qs, rows * self.cols)?;
                        (d, qs)
                    }
                };
                // SAFETY: as above: the selection's ids/table and the checked Q8_K activation scratch.
                unsafe {
                    hip.matvec_rows(
                        kind,
                        &self.buf,
                        0,
                        RowsAct::Q8K(d, qs),
                        y,
                        self.cols,
                        self.rows,
                        &sel(self.cols / 256),
                    )
                }
            }
            kind => Err(HipError::Unsupported(format!(
                "{} has no token-batched kernel",
                kind.name()
            ))),
        }
    }

    /// `y = row-block(expert) * x`; `q8` is the quantised activation (Q8_0 weights only).
    pub(crate) fn matvec(
        &self,
        hip: &Hip,
        expert: Option<usize>,
        x: &Buffer,
        q8: Option<(&Buffer, &Buffer)>,
        y: &Buffer,
    ) -> Result<(), HipError> {
        let e = expert.unwrap_or(0);
        // the bytes of expert `e`: the stride into the tensor's buffer, or the table's entry (ADR 0021 stage 1)
        let view;
        let (w, offset): (&Buffer, usize) = match &self.table {
            None => {
                let offset = e
                    .checked_mul(self.per_expert)
                    .ok_or_else(|| HipError::Invalid("expert offset overflow".into()))?;
                (&self.buf, offset)
            }
            Some(t) => {
                view = t.view(e, self.per_expert)?;
                if self.host_cache.is_some() && view.address() == self.buf.address() {
                    // the zeros that stand in for an expert the cache has not staged
                    return Err(HipError::Invalid(format!(
                        "expert {e} is not staged from the host cache"
                    )));
                }
                (&*view, 0)
            }
        };
        if let Some(scratch) = self.fast.as_ref().and_then(|f| f.plain.as_ref()) {
            return hip.mmvq_at(
                self.kind, w, offset, x, 0, scratch, y, 0, self.cols, self.rows, 1,
            );
        }
        if let Some(kind) = self.fast.as_ref().and_then(|f| f.float_fast)
            && offset == 0
        {
            return match kind {
                GgmlType::F32 => hip.matvec_f32_fast_rows(w, x, y, self.cols, self.rows, 1),
                _ => hip.matvec_half_fast_rows(kind, w, x, y, self.cols, self.rows, 1),
            };
        }
        match self.kind {
            GgmlType::F32 => hip.matvec_f32_at(w, offset, x, y, self.cols, self.rows),
            GgmlType::F16 => hip.matvec_f16_at(w, offset, x, y, self.cols, self.rows),
            GgmlType::Bf16 => hip.matvec_bf16_at(w, offset, x, y, self.cols, self.rows),
            GgmlType::Q8_0 => {
                let (d, qs) = q8.ok_or_else(|| {
                    HipError::Invalid("a Q8_0 matvec needs the quantised activation".into())
                })?;
                hip.matvec_q8_0_at(w, offset, d, qs, y, self.cols, self.rows)
            }
            GgmlType::I32 => Err(HipError::Invalid(
                "an integer index table is not a weight matrix".into(),
            )),
            GgmlType::Iq1S | GgmlType::Pq2_0 | GgmlType::Ptq1_0 => {
                Err(HipError::Invalid(
                    "IQ1_S and the Bonsai PQ2_0/PTQ1_0 blocks have no HIP kernel (S01-R031/R033, CPU engine only)".into(),
                ))
            }
            GgmlType::Iq4Nl
            | GgmlType::Q2_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q4_1
            | GgmlType::Q5_1
            | GgmlType::Mxfp4 => {
                let (d, qs) = q8.ok_or_else(|| {
                    HipError::Invalid(
                        "a Q8_0-activation matvec needs the quantised activation".into(),
                    )
                })?;
                let sel = RowSel::rows(1, self.cols, self.cols / 32, self.rows);
                // SAFETY: this selection carries no expert ids or table, so `matvec_rows` reads only `w` at `offset`
                // (proved inside the buffer above) with the checked activation/output ranges.
                unsafe {
                    hip.matvec_rows(
                        self.kind,
                        w,
                        offset,
                        RowsAct::Q8_0(d, qs),
                        y,
                        self.cols,
                        self.rows,
                        &sel,
                    )
                }
            }
            GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq3S
            | GgmlType::Iq1M
            | GgmlType::Iq4Xs => {
                let (d, qs) = self.q8k.as_ref().ok_or_else(|| {
                    HipError::Invalid("K-quant matvec without Q8_K scratch".into())
                })?;
                hip.quantize_q8_k(x, d, qs, self.cols)?;
                hip.matvec_q8k_at(self.kind, w, offset, d, qs, y, self.cols, self.rows)
            }
        }
    }
}

/// The most tokens one chunk launch carries (the Q8 activation scratch of a matrix holds this many rows).
pub(crate) const CHUNK_ROWS: usize = 16;

/// The largest tensor whose values are scanned at load. Norms, biases, routers, sinks and the like are far below this;
/// a multi-gigabyte weight matrix is not scanned (the runtime `DeviceNonFinite` gate catches a poisoned value there).
const FINITE_SCAN_MAX: usize = 64 << 20;

/// `rows` rows of `cols` values of a 16-bit float `kind` (BF16 or F16) as Q8_0 blocks (`d` as f16, then 32 `i8`):
/// 34 bytes per 32 values. `cols` must be a multiple of 32.
fn requantize_rows_q8_0(
    kind: GgmlType,
    data: &[u8],
    cols: usize,
    rows: usize,
) -> Result<Vec<u8>, String> {
    let rb = crate::product(&[cols, 2]);
    if !cols.is_multiple_of(32) || data.len() != crate::product(&[rows, rb]) {
        return Err(format!(
            "{} bytes is not {rows} rows of {cols} 16-bit values in whole 32-blocks",
            data.len()
        ));
    }
    let mut bytes = Vec::with_capacity(rows * (cols / 32) * 34);
    let mut w = vec![0f32; cols];
    for r in 0..rows {
        dequantize_row(kind, &data[r * rb..][..rb], &mut w).map_err(|e| e.to_string())?;
        push_q8_0(&mut bytes, &w);
    }
    Ok(bytes)
}

/// Appends `row` as Q8_0 blocks: `d` as f16, then 32 `i8`.
fn push_q8_0(bytes: &mut Vec<u8>, row: &[f32]) {
    for b in strata_engine::quant::quantize_q8_0(row) {
        bytes.extend_from_slice(&b.d.to_le_bytes());
        bytes.extend(b.qs.iter().map(|&q| q as u8));
    }
}

/// The two halves of a legacy `attn_kv_b` of whole heads, `nope` key rows and then `vd` value rows of `kl` values each (`rb` bytes a row):
/// per head the key half transposed as Q8_0 (`nope` a multiple of 32), and the value rows as they are.
fn split_kv_b(
    kind: GgmlType,
    data: &[u8],
    (nope, vd, kl): (usize, usize, usize),
    rb: usize,
) -> Result<(Vec<u8>, Vec<u8>), strata_gguf::GgufError> {
    let (mut keys, mut values) = (Vec::new(), Vec::new());
    let mut w = vec![0f32; nope * kl];
    let mut col = vec![0f32; nope];
    for head in data.chunks_exact((nope + vd) * rb) {
        let (k, v) = head.split_at(nope * rb);
        values.extend_from_slice(v);
        for (src, row) in k.chunks_exact(rb).zip(w.chunks_exact_mut(kl)) {
            dequantize_row(kind, src, row)?;
        }
        for j in 0..kl {
            for (row, v) in w.chunks_exact(kl).zip(&mut col) {
                *v = row[j];
            }
            push_q8_0(&mut keys, &col);
        }
    }
    Ok((keys, values))
}

/// Refuses a small tensor whose values are not finite (ADR 0041/0042): a NaN or infinite norm, bias, router, sink or
/// dense weight is a corrupt file, and catching it at load names the tensor instead of poisoning a layer later. F32,
/// F16 and BF16 are scanned from their raw bits; MXFP4's E8M0 scale byte 0xFF is NaN by definition (the dot maps it to
/// zero, this reports it). Quantised kinds are not dequantised here.
///
/// # Errors
/// [`HipError::Invalid`] naming the tensor, the index and the value.
pub(crate) fn check_finite_values(name: &str, kind: GgmlType, data: &[u8]) -> Result<(), HipError> {
    if data.len() > FINITE_SCAN_MAX {
        return Ok(());
    }
    let bad = |i: usize, what: &str| {
        Err(HipError::Invalid(format!(
            "{name}: {what} at value {i} of {} (a corrupt weight file)",
            data.len()
        )))
    };
    match kind {
        GgmlType::F32 => {
            for (i, c) in data.as_chunks::<4>().0.iter().enumerate() {
                let v = f32::from_le_bytes(*c);
                if !v.is_finite() {
                    return bad(i, &format!("non-finite value {v}"));
                }
            }
        }
        GgmlType::F16 => {
            for (i, c) in data.as_chunks::<2>().0.iter().enumerate() {
                let b = u16::from_le_bytes(*c);
                if (b & 0x7C00) == 0x7C00 {
                    return bad(i, "an infinite or NaN f16 whose exponent is all ones");
                }
            }
        }
        GgmlType::Bf16 => {
            for (i, c) in data.as_chunks::<2>().0.iter().enumerate() {
                let b = u16::from_le_bytes(*c);
                if (b & 0x7F80) == 0x7F80 {
                    return bad(i, "an infinite or NaN bf16 whose exponent is all ones");
                }
            }
        }
        GgmlType::Mxfp4 => {
            // a block is one E8M0 scale byte and 16 bytes of nibbles
            for (i, c) in data.as_chunks::<17>().0.iter().enumerate() {
                if c[0] == 0xFF {
                    return bad(i, "an E8M0 scale of 0xFF, which is NaN");
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Converts a one-dimensional f32/F16/BF16 tensor to host f32 (the CPU engine's `f32_tensor`).
pub(crate) fn f32_vec(set: &GgufSet, name: &str, n: usize) -> Result<Vec<f32>, HipError> {
    let out = set.values(name, n)?;
    if let Some(i) = out.iter().position(|v| !v.is_finite()) {
        return Err(HipError::Invalid(format!(
            "{name}: non-finite value {} at {i} of {n} (a corrupt weight file)",
            out[i]
        )));
    }
    Ok(out)
}

/// Buffers of the token-batched path: `cap` token rows of every activation.
pub(crate) struct ChunkWork {
    /// Token rows one launch carries (at most [`CHUNK_ROWS`], fewer when the attention scores would be large).
    pub(crate) cap: usize,
    pub(crate) tokens: Buffer,
    pub(crate) x: Buffer,
    pub(crate) cur: Buffer,
    pub(crate) qraw: Buffer,
    pub(crate) kraw: Buffer,
    pub(crate) vraw: Buffer,
    pub(crate) q: Buffer,
    pub(crate) k: Buffer,
    pub(crate) att: Buffer,
    pub(crate) mixed: Buffer,
    pub(crate) ffn: Buffer,
    pub(crate) tmp: Buffer,
    pub(crate) gate: Buffer,
    pub(crate) up: Buffer,
    pub(crate) logits: Buffer,
    pub(crate) probs: Buffer,
    pub(crate) ids: Buffer,
    pub(crate) wts: Buffer,
    pub(crate) scores: Buffer,
    /// Q8_0 activations of the `e`-wide rows (the normed input of the router and the experts) and of the other widths
    /// (attention output, expert activation).
    pub(crate) q8a_d: Buffer,
    pub(crate) q8a_s: Buffer,
    pub(crate) q8b_d: Buffer,
    pub(crate) q8b_s: Buffer,
    /// One scalar per row (the shared expert's gate projection).
    pub(crate) scalar: Buffer,
    /// The expert-bucketed path (`step_rows`): the tile table of the chunk's pairs (token x slot, pair-major rows).
    pub(crate) tiles: ExpertTiles,
    /// Q8_K rows of the token activations (`e` wide) and of the expert activations (`ff` wide, one row per pair).
    pub(crate) tq_d: Buffer,
    pub(crate) tq_qs: Buffer,
    pub(crate) pq_d: Buffer,
    pub(crate) pq_qs: Buffer,
    /// Gate, up and down rows of each pair (`ff`, `ff` and `e` values per pair).
    pub(crate) pgate: Buffer,
    pub(crate) pup: Buffer,
    pub(crate) pout: Buffer,
    /// The grouped expert launch (ADR 0034): the pairs sorted by expert, the tile table and its count, and the Q8_1 rows of the token
    /// activations (`e` wide, `cap` rows) and of the pair activations (`ff` wide, one row per pair).
    pub(crate) perm: Buffer,
    pub(crate) gtiles: Buffer,
    pub(crate) n_gtiles: Buffer,
    pub(crate) q81x: Buffer,
    pub(crate) q81a: Buffer,
}

/// The widths a [`ChunkWork`] is sized for.
pub(crate) struct ChunkDims {
    pub(crate) e: usize,
    pub(crate) qdim: usize,
    pub(crate) kvdim: usize,
    /// The widest expert activation (routed or shared).
    pub(crate) ff: usize,
    pub(crate) experts: usize,
    pub(crate) used: usize,
    pub(crate) n_head: usize,
    pub(crate) context: usize,
    pub(crate) q8_n: usize,
    /// Token rows a launch may carry at most ([`CHUNK_ROWS`], or `Hip::chunk_rows` for a dense model on the GEMM path).
    pub(crate) rows: usize,
}

impl ChunkWork {
    pub(crate) fn new(hip: &Hip, w: &ChunkDims) -> Result<Self, HipError> {
        // the attention scores of a chunk: rows x heads x (context + rows) values; under 128 MiB (`STRATA_HIP_SCORES_MIB` is read by
        // `model35` and `model4` only)
        let per_row = (w.context + w.rows) * w.n_head * 4;
        let cap = crate::shapes::rows_in(128, per_row, w.rows);
        let f = |n: usize| f32_buffer(hip, n * cap);
        let pairs = w.used * cap;
        let q8a = crate::shapes::q8_0_scratch(w.e).rows(cap);
        let q8b = crate::shapes::q8_0_scratch(w.q8_n).rows(cap.max(w.used));
        let tq = crate::shapes::q8_k_scratch(w.e).rows(cap);
        let pq = crate::shapes::q8_k_scratch(w.ff).rows(pairs);
        Ok(Self {
            cap,
            tokens: hip.alloc(4 * cap)?,
            x: f(w.e)?,
            cur: f(w.e)?,
            qraw: f(w.qdim)?,
            kraw: f(w.kvdim)?,
            vraw: f(w.kvdim)?,
            q: f(w.qdim)?,
            k: f(w.kvdim)?,
            att: f(w.qdim)?,
            mixed: f(w.e)?,
            ffn: f(w.e)?,
            tmp: f(w.e)?,
            gate: f(w.ff)?,
            up: f(w.ff)?,
            logits: f(w.experts)?,
            probs: f(w.experts)?,
            ids: hip.alloc(w.used * 4 * cap)?,
            wts: hip.alloc(w.used * 4 * cap)?,
            scores: f32_buffer(hip, cap * w.n_head * (w.context + cap))?,
            q8a_d: hip.alloc(q8a.scales)?,
            q8a_s: hip.alloc(q8a.data)?,
            // the single-token path quantises `used` rows, the chunk path `cap`: size for the larger
            q8b_d: hip.alloc(q8b.scales)?,
            q8b_s: hip.alloc(q8b.data)?,
            scalar: f32_buffer(hip, cap)?,
            tiles: hip.expert_tiles()?,
            tq_d: hip.alloc(tq.scales)?,
            tq_qs: hip.alloc(tq.data)?,
            pq_d: hip.alloc(pq.scales)?,
            pq_qs: hip.alloc(pq.data)?,
            pgate: f32_buffer(hip, w.ff * pairs)?,
            pup: f32_buffer(hip, w.ff * pairs)?,
            pout: f32_buffer(hip, w.e * pairs)?,
            perm: hip.alloc(pairs.max(1) * 4)?,
            gtiles: hip.alloc(Hip::group_tile_bytes(Hip::group_max_tiles(
                pairs.max(1),
                w.experts.max(1),
            )))?,
            n_gtiles: hip.alloc(4)?,
            q81x: hip.alloc(crate::shapes::q8_1_scratch(w.e, cap))?,
            q81a: hip.alloc(crate::shapes::q8_1_scratch(w.ff, pairs.max(1)))?,
        })
    }
}

/// `silu(gate) * up` over `n` token rows of width `ff`. The vector `expf` covers full groups of eight within a row, so
/// the rows go through one flat launch when the width is a multiple of eight and one launch per row otherwise.
pub(crate) fn silu_mul_rows(
    hip: &Hip,
    gate: &Buffer,
    up: &Buffer,
    ff: usize,
    n: usize,
) -> Result<(), HipError> {
    if ff.is_multiple_of(8) {
        return hip.silu_mul(gate, up, ff * n);
    }
    for r in 0..n {
        hip.silu_mul_at(gate, up, r * ff, ff)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hip() -> Option<Hip> {
        if !Hip::is_available() {
            eprintln!("SKIP: no HIP device");
            return None;
        }
        Hip::open().ok()
    }

    #[test]
    fn a_partial_block_row_is_refused_with_the_width_in_the_message() {
        // 33 inputs of Q8_0 is one 32-value block plus one value the row-byte arithmetic would silently drop
        let e = Mat::row_bytes_checked(GgmlType::Q8_0, 33).expect_err("33 is not a whole block");
        let text = e.to_string();
        assert!(text.contains("33") && text.contains("32"), "{text}");
        assert_eq!(Mat::row_bytes_checked(GgmlType::Q8_0, 64).unwrap(), 68);
    }

    #[test]
    fn a_legacy_key_value_matrix_splits_per_head() {
        // two heads of 32 key rows and 2 value rows, 3 values each; a value says its head, row and column
        let (nope, vd, kl) = (32, 2, 3);
        let at = |h: usize, r: usize, j: usize| (100 * h + r) as f32 + 0.25 * j as f32;
        let cells = (0..2 * (nope + vd) * kl).map(|i| {
            let (row, j) = (i / kl, i % kl);
            at(row / (nope + vd), row % (nope + vd), j)
        });
        let data: Vec<u8> = cells.flat_map(f32::to_le_bytes).collect();
        let (keys, values) = split_kv_b(GgmlType::F32, &data, (nope, vd, kl), 4 * kl).unwrap();
        // the value rows of head 0, then of head 1
        let want = [0, 1].map(|h| [32, 33].map(|r| [0, 1, 2].map(|j| at(h, r, j))));
        let values = strata_engine::le_bytes::read(&values, f32::from_le_bytes);
        assert_eq!(values, want.as_flattened().as_flattened());
        // per head and column, the 32 key rows as one block
        assert_eq!(keys.len(), 2 * kl * 34);
        for (i, block) in keys.as_chunks::<34>().0.iter().enumerate() {
            let mut got = [0f32; 32];
            dequantize_row(GgmlType::Q8_0, block, &mut got).unwrap();
            for (r, got) in got.into_iter().enumerate() {
                let want = at(i / kl, r, i % kl);
                assert!((got - want).abs() <= 0.6, "{i} {r}: {got} for {want}");
            }
        }
    }

    #[test]
    fn an_overflowing_tensor_size_is_refused() {
        // F32 rows of usize::MAX / 2 don't fit any size_t
        let e = Mat::tensor_bytes(GgmlType::F32, 4, usize::MAX / 2, 1)
            .expect_err("the byte count overflows");
        assert!(e.to_string().contains("overflow"), "{e}");
    }

    #[test]
    fn a_non_finite_weight_value_is_refused_at_load() {
        let nan = f32::NAN.to_le_bytes();
        let e = check_finite_values("blk.0.attn_norm.weight", GgmlType::F32, &nan)
            .expect_err("a NaN norm is a corrupt file");
        let text = e.to_string();
        assert!(
            text.contains("blk.0.attn_norm.weight") && text.contains("non-finite"),
            "{text}"
        );
        assert!(check_finite_values("x", GgmlType::F32, &1.0f32.to_le_bytes()).is_ok());

        // f16: inf (0x7C00) and NaN (0x7E00) share the all-ones exponent
        assert!(check_finite_values("x", GgmlType::F16, &0x7C00u16.to_le_bytes()).is_err());
        assert!(check_finite_values("x", GgmlType::F16, &0x7E00u16.to_le_bytes()).is_err());
        assert!(check_finite_values("x", GgmlType::F16, &0x3C00u16.to_le_bytes()).is_ok());
        // bf16
        assert!(check_finite_values("x", GgmlType::Bf16, &0x7F80u16.to_le_bytes()).is_err());
        assert!(check_finite_values("x", GgmlType::Bf16, &0x3F80u16.to_le_bytes()).is_ok());

        // MXFP4: the E8M0 scale byte 0xFF is NaN by definition
        let mut block = vec![0u8; 17];
        block[0] = 0xFF;
        assert!(check_finite_values("x", GgmlType::Mxfp4, &block).is_err());
        block[0] = 127;
        assert!(check_finite_values("x", GgmlType::Mxfp4, &block).is_ok());
    }

    #[test]
    fn a_large_tensor_is_not_scanned_at_load() {
        // the documented limit: a multi-GB matrix is left to the runtime device gate
        let big = vec![0xFFu8; FINITE_SCAN_MAX + 4];
        assert!(check_finite_values("big", GgmlType::F32, &big).is_ok());
    }

    #[test]
    fn a_copy_size_that_does_not_match_the_shape_is_refused() {
        let Some(hip) = hip() else {
            return;
        };
        let buf = hip.alloc(64).unwrap();
        // 30 bytes is not 2 rows of 8 F32 values (64 bytes)
        let Err(e) = Mat::assemble(&hip, GgmlType::F32, (8, 2, 1), (buf, None), 30, false) else {
            panic!("a short copy must be refused");
        };
        assert!(e.to_string().contains("30"), "{e}");
    }

    // the opt-in hc requantisation (`STRATA_HC_Q8_0`): the size is exactly 34 bytes per 32 values and every value
    // comes back within half a quantisation step of its block, plus the f16 rounding of the block scale (up to ~6% of a step)
    #[test]
    fn requantising_16_bit_rows_to_q8_0_is_within_half_a_step() {
        for kind in [GgmlType::Bf16, GgmlType::F16] {
            let (rows, cols) = (5usize, 96usize);
            let values: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 37) % 211) as f32 - 105.0) * 0.0173)
                .collect();
            let data: Vec<u8> = values
                .iter()
                .flat_map(|v| match kind {
                    GgmlType::Bf16 => strata_gguf::f32_to_bf16(*v).to_le_bytes(),
                    _ => strata_gguf::f32_to_f16(*v).to_le_bytes(),
                })
                .collect();
            let q = requantize_rows_q8_0(kind, &data, cols, rows).unwrap();
            assert_eq!(
                q.len(),
                rows * cols / 32 * 34,
                "{kind:?}: 34 bytes per block"
            );
            let rb = Mat::row_bytes(GgmlType::Q8_0, cols);
            let mut back = vec![0f32; cols];
            let mut src = vec![0f32; cols];
            for r in 0..rows {
                dequantize_row(GgmlType::Q8_0, &q[r * rb..][..rb], &mut back).unwrap();
                dequantize_row(kind, &data[r * cols * 2..][..cols * 2], &mut src).unwrap();
                for (b, (x, y)) in src.chunks(32).zip(back.chunks(32)).enumerate() {
                    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let step = amax / 127.0;
                    for (a, c) in x.iter().zip(y) {
                        assert!(
                            (a - c).abs() <= step * 0.56 + 1e-6,
                            "{kind:?} row {r} block {b}: {a} became {c} (step {step})"
                        );
                    }
                }
            }
            // a width that is not a whole number of blocks, and a short buffer, are refused
            assert!(requantize_rows_q8_0(kind, &data, 100, rows).is_err());
            assert!(requantize_rows_q8_0(kind, &data[..10], cols, rows).is_err());
        }
    }

    #[test]
    fn the_fast_16_bit_matvec_matches_the_exact_kernel() {
        let Some(hip) = hip() else {
            return;
        };
        // 512 exercises the 128-bit-load kernel; 500 is not a multiple of 8 and takes the scalar one.
        for kind in [GgmlType::Bf16, GgmlType::F16] {
            for cols in [512usize, 500] {
                let (rows, ntok) = (96usize, 6usize);
                let values: Vec<f32> = (0..rows * cols)
                    .map(|i| ((i % 97) as f32 - 48.0) * 0.03125)
                    .collect();
                let bytes: Vec<u8> = values
                    .iter()
                    .flat_map(|v| match kind {
                        GgmlType::Bf16 => strata_gguf::f32_to_bf16(*v).to_le_bytes(),
                        _ => strata_gguf::f32_to_f16(*v).to_le_bytes(),
                    })
                    .collect();
                let w = hip.buffer(&bytes).unwrap();
                let xdata: Vec<f32> = (0..ntok * cols)
                    .map(|i| ((i % 53) as f32 - 26.0) * 0.0625)
                    .collect();
                let x = crate::f32_buffer_of(&hip, &xdata).unwrap();
                let y_exact = crate::f32_buffer(&hip, ntok * rows).unwrap();
                let sel = RowSel::rows(ntok, cols, cols, rows);
                // SAFETY: this test builds a plain selection (no expert ids or pointer table), and sizes `w`, `x` and
                // `y_exact` for the checked shape.
                unsafe {
                    hip.matvec_rows(kind, &w, 0, RowsAct::F32(&x), &y_exact, cols, rows, &sel)
                        .unwrap();
                }
                let y_fast = crate::f32_buffer(&hip, ntok * rows).unwrap();
                hip.matvec_half_fast_rows(kind, &w, &x, &y_fast, cols, rows, ntok)
                    .unwrap();
                let exact = hip.download_f32(&y_exact, ntok * rows).unwrap();
                let fast = hip.download_f32(&y_fast, ntok * rows).unwrap();
                let scale = exact.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                let worst = exact
                    .iter()
                    .zip(&fast)
                    .map(|(a, b)| (a - b).abs() / scale)
                    .fold(0f32, f32::max);
                assert!(
                    worst < 5e-3,
                    "{kind:?} cols {cols}: worst relative {worst:e}"
                );
            }
        }
    }
}

#[cfg(test)]
mod table_bytes_tests {
    use super::table_bytes;

    #[test]
    fn the_table_is_the_addresses_then_one_host_byte_per_expert() {
        let b = table_bytes(&[(0x10, false), (0x2000, true), (0x30, true)]);
        assert_eq!(b.len(), 3 * 8 + 3);
        assert_eq!(u64::from_le_bytes(b[0..8].try_into().unwrap()), 0x10);
        assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), 0x2000);
        assert_eq!(u64::from_le_bytes(b[16..24].try_into().unwrap()), 0x30);
        assert_eq!(&b[24..], &[0, 1, 1]);
    }
}

/// The table entry (address, on the host) of expert `e` while it is not on the device: its row of the pinned homes, or with a host
/// cache the start of the shared buffer, which stands in until the cache stages the expert.
fn home_entry(home: usize, e: usize, per_expert: usize, cached: bool) -> (usize, bool) {
    let at = if cached { 0 } else { e * per_expert };
    (home + at, true)
}

#[cfg(test)]
mod home_tests {
    use super::home_entry;

    #[test]
    fn an_expert_off_the_card_is_at_its_home_or_at_the_stand_in() {
        assert_eq!(home_entry(4096, 0, 64, false), (4096, true));
        assert_eq!(home_entry(4096, 3, 64, false), (4288, true));
        assert_eq!(home_entry(4096, 3, 64, true), (4096, true));
    }
}
