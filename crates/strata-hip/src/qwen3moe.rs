//! A whole `qwen3moe` forward on the HIP device (spec S11-R013, ADR 0009).
//!
//! The tensors are uploaded once; a token's graph is the CPU engine's (`strata_engine::qwen3moe`) with the same
//! arithmetic orders: exact F32/F16/BF16/Q8_0 matvecs, the CPU's RMS norm and RoPE, decode attention, router softmax
//! and top-k, and SiLU. Quantised kinds other than Q8_0 use the vendored `native_mmvq` kernels (Q8_1 activations), so
//! they are tolerance-bounded rather than bit-identical; Q8_0 and the f32 kinds are the exact path.
//!
//! The first milestone runs one sequence per model (one KV cache per layer, `context` cells) on device 0. Layer-split
//! residency, batching, slot files and the server wiring are later slices.

use strata_engine::model::{ModelError, SeqState};
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::batch::ExpertTiles;
use crate::dense_seq::Kv;
use crate::expert_place;
use crate::{
    Buffer, ExpertCount, ExpertStats, ExpertTableLayout, Hip, HipError, RouteCounts, RowSel,
    RowsAct, f32_buffer, f32_buffer_of,
};

/// The error bridge from the CPU engine's loader.
pub(crate) fn model_error(e: ModelError) -> HipError {
    HipError::Invalid(e.to_string())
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
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq3S
            | GgmlType::Iq1M
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
            | GgmlType::Q2_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Mxfp4
    )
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
    /// The expert pointer table of a routed matrix (ADR 0021 stage 1). Only the test switch builds one; `None` in
    /// production, where the kernels compute `base + eid * per_expert`. Boxed: a table is absent in every production
    /// matrix, and inline it would grow every `Mat` (and the `Mixer35` variants, which clippy then flags).
    table: Option<Box<ExpertTable>>,
}

/// The device pointer table of one routed matrix (ADR 0021 D1): entry `e` is the address of expert `e`'s bytes, 8 bytes
/// per expert. The kernels read it in place of the stride arithmetic, and the host path reads the same addresses.
pub(crate) struct ExpertTable {
    /// `n_expert` device addresses (`const uint8_t*`), indexed by expert id.
    dev: Buffer,
    /// The same addresses on the host, and whether each is pinned host memory (the host path's map).
    host: Vec<(usize, bool)>,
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
        let &(addr, host) = self
            .host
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
            | GgmlType::Iq3Xxs
            | GgmlType::Iq2S
            | GgmlType::Iq3S
            | GgmlType::Iq1M
            | GgmlType::Iq4Xs
    ) {
        Ok(Some((
            hip.alloc(cols.div_ceil(256) * 4 * CHUNK_ROWS)?,
            hip.alloc(cols.div_ceil(256) * 256 * CHUNK_ROWS)?,
        )))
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
        let info = set
            .tensor_info(name)
            .ok_or_else(|| HipError::Invalid(format!("missing tensor {name}")))?;
        let kind = info.ty;
        let per_expert = rows * Self::row_bytes(kind, cols);
        let data = set
            .tensor_data(name)
            .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
        if data.len() != per_expert * experts || plan.n_expert != experts {
            return Err(HipError::Invalid(format!(
                "{name}: {} bytes for {experts} experts, the placement has {} per layer",
                data.len(),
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
        // the home: the whole tensor in pinned host memory, read over the bus by any expert the table points at it
        let homes = hip.buffer_host(data)?;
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
                    addrs.push(homes.address() + e * per_expert);
                    on_host.push(true);
                }
            }
        }
        let bytes: Vec<u8> = addrs
            .iter()
            .flat_map(|&a| (a as u64).to_le_bytes())
            .collect();
        let dev = hip.buffer(&bytes)?;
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
        let q8k = q8k_scratch(hip, kind, cols)?;
        Ok(Self {
            kind,
            buf: homes,
            cols,
            rows,
            per_expert,
            q8k,
            table: Some(Box::new(ExpertTable {
                dev,
                host: addrs.into_iter().zip(on_host).collect(),
                _copies: Vec::new(),
                segs: segs
                    .into_iter()
                    .zip(seg_slots)
                    .map(|(buf, slots)| Segment { buf, slots })
                    .collect(),
                stride: geom.stride,
            })),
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
        let info = set
            .tensor_info(name)
            .ok_or_else(|| HipError::Invalid(format!("missing tensor {name}")))?;
        let want = if experts > 1 {
            vec![cols as u64, rows as u64, experts as u64]
        } else {
            vec![cols as u64, rows as u64]
        };
        // one-row tensors are stored as a plain vector in the GGUF (for example the shared-expert gate)
        let vector_ok = experts == 1 && rows == 1 && info.dims == [cols as u64];
        // a grouped tensor may be stored flat, `[cols, rows * groups]` (DeepSeek V4's `wo_a`): the same bytes
        let flat_ok = experts > 1 && info.dims == [cols as u64, (rows * experts) as u64];
        if info.dims != want && !vector_ok && !flat_ok {
            return Err(HipError::Invalid(format!(
                "{name}: dims {:?}, expected {want:?}",
                info.dims
            )));
        }
        let kind = info.ty;
        if !exact_kind(kind) {
            return Err(HipError::Unsupported(format!(
                "{name}: weight kind {} has no HIP kernel",
                kind.name()
            )));
        }
        if !cols.is_multiple_of(kind.block_elems()) {
            return Err(HipError::Invalid(format!(
                "{name}: {cols} inputs is not a whole number of {}-value blocks",
                kind.block_elems()
            )));
        }
        let data = set
            .tensor_data(name)
            .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
        let per_expert = rows * Self::row_bytes(kind, cols);
        if data.len() != per_expert * experts {
            return Err(HipError::Invalid(format!(
                "{name}: {} bytes, expected {per_expert} x {experts}",
                data.len()
            )));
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
        let q8k = q8k_scratch(hip, kind, cols)?;
        Ok(Self {
            kind,
            buf,
            cols,
            rows,
            per_expert,
            q8k,
            table,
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
        let dev_bytes: Vec<u8> = host_map
            .iter()
            .flat_map(|&(addr, _)| (addr as u64).to_le_bytes())
            .collect();
        let dev = hip.buffer(&dev_bytes)?;
        hip.note_expert_table();
        let copies = vram.into_iter().collect();
        Ok((
            buf,
            Box::new(ExpertTable {
                dev,
                host: host_map,
                _copies: copies,
                segs: Vec::new(),
                stride: 0,
            }),
        ))
    }

    /// Whether this matrix has an exact (CPU-order) kernel, which the token-batched launches need.
    pub(crate) fn exact(&self) -> bool {
        exact_kind(self.kind)
    }

    /// Whether the matrix sits in pinned host memory (expert offload), and the bytes of one expert's copy (S23-R018).
    pub(crate) fn placement(&self) -> (bool, u64) {
        (self.buf.is_host(), self.per_expert as u64)
    }

    /// The table's host map (ADR 0021 stage 3): each expert's address, and whether it is its pinned home. `None` for a
    /// matrix without a table.
    pub(crate) fn table_entries(&self) -> Option<(Vec<usize>, Vec<bool>)> {
        let t = self.table.as_ref()?;
        Some(t.host.iter().copied().unzip())
    }

    /// Copies the home bytes of expert `hot` (outside, read from the pinned home) into the slot of expert `cold` (inside),
    /// host-to-device on the stream, and updates the host map: `hot` now points at the slot, `cold` at its home (ADR 0021
    /// stage 3, D6). The device table is not touched here: [`Self::upload_table`] publishes it.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `hot` is resident, `cold` is not, an index is out of range, the matrix has no table,
    /// or its home is not pinned host memory; [`HipError::Hip`] when the copy fails.
    pub(crate) fn swap_into_slot(
        &mut self,
        hip: &Hip,
        hot: usize,
        cold: usize,
    ) -> Result<(), HipError> {
        if !self.buf.is_host() {
            return Err(HipError::Invalid(
                "a placed matrix's home is not pinned host memory".into(),
            ));
        }
        let per = self.per_expert;
        let home = self.buf.address();
        let t = self
            .table
            .as_mut()
            .ok_or_else(|| HipError::Invalid("a placed matrix has no expert table".into()))?;
        let (slot, cold_home) = match t.host.get(cold) {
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
        match t.host.get(hot) {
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
        hip.upload_from_pinned(&dst, home + hot * per, per)?;
        t.host[hot] = (slot, false);
        t.host[cold] = (home + cold * per, true);
        Ok(())
    }

    /// The device segments of a placed matrix (ADR 0021 stage 5): for each, its allocated bytes and the experts whose
    /// table entry points into it. `None` for a matrix that was not placed per expert.
    pub(crate) fn segment_residents(&self) -> Option<Vec<(usize, Vec<usize>)>> {
        let t = self.table.as_ref()?;
        if t.stride == 0 {
            return None;
        }
        Some(
            t.segs
                .iter()
                .map(|seg| {
                    let (lo, hi) = (seg.buf.address(), seg.buf.address() + seg.buf.bytes());
                    let experts = t
                        .host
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
        if !self.buf.is_host() {
            return Err(HipError::Invalid(
                "a placed matrix's home is not pinned host memory".into(),
            ));
        }
        let home = self.buf.address();
        let per = self.per_expert;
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
        for (e, entry) in t.host.iter_mut().enumerate() {
            if !entry.1 && entry.0 >= lo && entry.0 < hi {
                *entry = (home + e * per, true);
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
        let t = self
            .table
            .as_ref()
            .filter(|t| t.stride != 0)
            .ok_or_else(|| HipError::Invalid("a matrix without a per-expert placement".into()))?;
        if experts.is_empty() {
            return Err(HipError::Invalid("a segment of no experts".into()));
        }
        for &e in experts {
            match t.host.get(e) {
                Some(&(_, true)) => {}
                Some(_) => return Err(HipError::Invalid(format!("expert {e} is resident"))),
                None => return Err(HipError::Invalid(format!("expert {e} outside its table"))),
            }
        }
        let (per, stride, home) = (self.per_expert, t.stride, self.buf.address());
        let seg = hip.alloc_segment(experts.len() * stride)?;
        for (j, &e) in experts.iter().enumerate() {
            hip.swap_copy_check()?;
            // `home` is the pinned allocation of the whole tensor and `e < n_expert` (checked above)
            let dst = Buffer::borrowed(
                (seg.address() + j * stride) as *mut std::os::raw::c_void,
                per,
                false,
            );
            hip.upload_from_pinned(&dst, home + e * per, per)?;
        }
        Ok(seg)
    }

    /// Publishes a segment made by [`Self::prepare_segment`]: `experts[j]` now points at slot `j` of it, and the segment
    /// joins the list. The device table is uploaded by [`Self::upload_table`], on the stream after the copies.
    pub(crate) fn publish_segment(&mut self, seg: Buffer, experts: &[usize]) {
        let t = self.table.as_mut().expect("prepared on a placed matrix");
        for (j, &e) in experts.iter().enumerate() {
            t.host[e] = (seg.address() + j * t.stride, false);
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
        let t = self
            .table
            .as_ref()
            .ok_or_else(|| HipError::Invalid("a placed matrix has no expert table".into()))?;
        let bytes: Vec<u8> = t
            .host
            .iter()
            .flat_map(|&(addr, _)| (addr as u64).to_le_bytes())
            .collect();
        hip.upload(&t.dev, &bytes)
    }

    /// Whether this expert matrix has an expert-bucketed kernel (Q4_K, Q5_K, Q6_K).
    pub(crate) fn bucketable(&self) -> bool {
        self.per_expert > 0 && matches!(self.kind, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K)
    }

    /// The expert-bucketed matvec over the chunk's tile table: `y[p] = W(expert of p) * x[p / pair_div]` for the `np`
    /// pairs, the activation rows Q8_K (`xd`, `xq`) quantised by the caller.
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

    /// Whether the matrix reads the Q8_0 quantisation of its input (Q8_0, IQ4_NL and Q2_0 weights).
    pub(crate) fn wants_q8_0(&self) -> bool {
        matches!(
            self.kind,
            GgmlType::Q8_0
                | GgmlType::Iq4Nl
                | GgmlType::Q2_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Mxfp4
        )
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
                | GgmlType::Mxfp4
        ) && self.q8k.is_some()
    }

    /// `ntok` token rows at once: `y[t] = W(expert of row t) * x[t]`, the expert of row `t` read on the device from
    /// `experts = (ids, slot, id_stride)` (expert `ids[t * id_stride + slot]`), or the one matrix when `None`. `q8` is the
    /// Q8_0 quantisation of the `ntok` rows (Q8_0 weights only); the K-quants quantise the rows themselves.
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
        if ntok == 0 || ntok > CHUNK_ROWS {
            return Err(HipError::Invalid(format!(
                "{ntok} token rows outside 1..={CHUNK_ROWS}"
            )));
        }
        if experts.is_none() && self.table.is_some() {
            // a tabled matrix is routed: without the ids the rows would read the tensor's slots, not the experts
            return Err(HipError::Invalid(
                "a routed matrix with an expert table needs its expert ids".into(),
            ));
        }
        let sel = |xd_stride: usize| {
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
        match self.kind {
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => hip.matvec_rows(
                self.kind,
                &self.buf,
                0,
                RowsAct::F32(x),
                y,
                self.cols,
                self.rows,
                &sel(0),
            ),
            GgmlType::Q8_0
            | GgmlType::Iq4Nl
            | GgmlType::Q2_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Mxfp4 => {
                let (d, qs) = q8.ok_or_else(|| {
                    HipError::Invalid("a Q8_0 matvec needs the quantised activation".into())
                })?;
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
            kind if self.q8k.is_some() => {
                let (d, qs) = match q8k {
                    Some(pre) => pre,
                    None => {
                        let (d, qs) = self.q8k.as_ref().expect("checked");
                        let rows = if broadcast { 1 } else { ntok };
                        hip.quantize_q8_k(x, d, qs, rows * self.cols)?;
                        (d, qs)
                    }
                };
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
                (&*view, 0)
            }
        };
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
            GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Iq1S => {
                Err(HipError::Invalid(
                    "the legacy Q4_1/Q5_1 blocks and IQ1_S have no HIP kernel (S01-R030/R031, CPU engine only)".into(),
                ))
            }
            GgmlType::Iq4Nl
            | GgmlType::Q2_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Mxfp4 => {
                let (d, qs) = q8.ok_or_else(|| {
                    HipError::Invalid(
                        "a Q8_0-activation matvec needs the quantised activation".into(),
                    )
                })?;
                let sel = RowSel::rows(1, self.cols, self.cols / 32, self.rows);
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
            GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq2Xxs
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

/// One layer's device tensors.
struct Layer {
    attn_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    ffn_norm: Buffer,
    router: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// The most tokens one chunk launch carries (the Q8 activation scratch of a matrix holds this many rows).
pub(crate) const CHUNK_ROWS: usize = 16;

/// Reusable activation buffers.
struct Work {
    token: Buffer,
    x: Buffer,
    cur: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    q: Buffer,
    k: Buffer,
    att: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    gate: Buffer,
    up: Buffer,
    logits: Buffer,
    probs: Buffer,
    ids: Buffer,
    wts: Buffer,
    scores: Buffer,
    q8d: Buffer,
    q8s: Buffer,
}

impl Work {
    fn new(hip: &Hip, w: &Shape) -> Result<Self, HipError> {
        let f = |n: usize| f32_buffer(hip, n);
        Ok(Self {
            token: hip.alloc(4)?,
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
            logits: f(w.vocab)?,
            probs: f(w.experts)?,
            ids: hip.alloc(w.used * 4)?,
            wts: hip.alloc(w.used * 4)?,
            scores: f(w.context * w.n_head)?,
            q8d: hip.alloc(w.q8_n.div_ceil(32) * 2)?,
            q8s: hip.alloc(w.q8_n.div_ceil(32) * 32)?,
        })
    }
}

/// The shapes the buffers are sized for.
struct Shape {
    e: usize,
    hd: usize,
    n_head: usize,
    nkv: usize,
    qdim: usize,
    kvdim: usize,
    ff: usize,
    experts: usize,
    used: usize,
    vocab: usize,
    context: usize,
    /// The widest input any matvec quantises (the activation scratch size).
    q8_n: usize,
}

/// A `qwen3moe` model bound to the HIP device: the first `split` layers on the device, the rest and the head on the
/// CPU when `split < n_layer`, with one sequence state. `split == n_layer` is the whole model on the device.
pub struct HipQwen3Moe<'a> {
    cpu: Qwen3Moe<'a>,
    cpu_state: SeqState,
    /// Nanoseconds the per-token step spent in `[embed, device, CPU layers, head]` since the last
    /// [`take_phase_secs`](Self::take_phase_secs) (S23-R010); read-only profiling, no numeric effect.
    phase_ns: [u64; 4],
    hip: Hip,
    context: usize,
    split: usize,
    theta_scale: f32,
    tok_embd: Mat,
    /// The host row bytes when the embedding kind has no device gather (dequantised per token, one row).
    embed_host: Option<&'a [u8]>,
    output_norm: Option<Buffer>,
    output: Option<Mat>,
    layers: Vec<Layer>,
    kv: Vec<Kv>,
    work: Work,
    /// Buffers of the token-batched path; `None` when some matrix has no exact kernel (the one-token path runs).
    chunk: Option<ChunkWork>,
    /// Routed-expert bytes in pinned host memory (expert offload), 0 when every expert is resident.
    offloaded: u64,
    /// The routed-expert counts of the expert offload (S23-R018); counts nothing without an expert budget.
    experts: ExpertCount,
    /// The device routed-expert counters (S08-R013); `None` unless counting is on.
    routes: Option<RouteCounts>,
    /// The per-expert placement's accounting (ADR 0021 D9); `None` for the per-tensor placement.
    placed: Option<expert_place::Account>,
    shape: Shape,
    pos: usize,
}

/// The number of leading layers whose weights fit `budget` bytes (the device embedding table, the per-layer KV and a
/// 64 MiB scratch allowance included). Returns `n_layer` when the whole model fits; at least one layer, or an error when
/// even one does not.
///
/// # Errors
/// [`HipError::Unsupported`] when the first layer alone is over the budget.
pub fn plan_split(set: &GgufSet, context: usize, budget: u64) -> Result<usize, HipError> {
    let cpu = Qwen3Moe::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    if context == 0 {
        return Err(HipError::Invalid("a zero context".into()));
    }
    let bytes = |name: &str| -> u64 {
        set.tensor_info(name).map_or(0, |i| {
            (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
        })
    };
    let kv = (context * hp.n_head_kv * hp.head_dim * 4 * 2) as u64;
    let base = bytes("token_embd.weight")
        + bytes("output_norm.weight")
        + bytes("output.weight")
        + 64 * 1024 * 1024;
    let mut used = base;
    for il in 0..hp.n_layer {
        let mut layer = kv;
        for s in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            layer += bytes(&format!("blk.{il}.{s}"));
        }
        if used + layer > budget {
            if il == 0 {
                return Err(HipError::Unsupported(format!(
                    "one qwen3moe layer needs {layer} bytes and the HIP budget is {budget}"
                )));
            }
            return Ok(il);
        }
        used += layer;
    }
    Ok(hp.n_layer)
}

/// Converts a one-dimensional f32/F16/BF16 tensor to host f32 (the CPU engine's `f32_tensor`).
pub(crate) fn f32_vec(set: &GgufSet, name: &str, n: usize) -> Result<Vec<f32>, HipError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| HipError::Invalid(format!("missing tensor {name}")))?;
    let total: usize = info.dims.iter().map(|&d| d as usize).product();
    if total != n {
        return Err(HipError::Invalid(format!(
            "{name}: {total} values, expected {n}"
        )));
    }
    let data = set
        .tensor_data(name)
        .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
    let mut out = vec![0f32; n];
    dequantize_row(info.ty, data, &mut out)
        .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
    Ok(out)
}

impl<'a> HipQwen3Moe<'a> {
    /// Loads every layer onto `hip` (the whole-model slice).
    ///
    /// # Errors
    /// As [`Self::load_split`].
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize) -> Result<Self, HipError> {
        let n = Qwen3Moe::load(set).map_err(model_error)?.hp.n_layer;
        Self::load_split(hip, set, context, n)
    }

    /// Loads the first `split` layers onto `hip`; when `split < n_layer` the rest and the head run on the CPU. The
    /// device still holds the embedding table (a tied head's matvec and, where supported, the gather).
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a weight kind without a kernel or a split outside `1..=n_layer`; [`HipError::Invalid`]
    /// for a shape mismatch.
    pub fn load_split(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        split: usize,
    ) -> Result<Self, HipError> {
        Self::load_impl(hip, set, context, split)
    }

    /// Loads every layer onto the device with at most `expert_vram_bytes` of routed-expert weights in video memory: the
    /// experts of the first layers stay resident, the rest sit in pinned host memory and are read over the bus by the
    /// same kernels (expert offload; the attention, router and head weights are always resident). The token-batched
    /// path runs the whole model, so there is no CPU tail.
    ///
    /// # Errors
    /// As [`Self::load_split`]; [`HipError::Unsupported`] when a matrix has no exact kernel (the offload needs the
    /// device-side routing).
    pub fn load_offload(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        expert_vram_bytes: u64,
    ) -> Result<Self, HipError> {
        let n = Qwen3Moe::load(set).map_err(model_error)?.hp.n_layer;
        hip.set_expert_vram_budget(expert_vram_bytes);
        Self::load_impl(hip, set, context, n)
    }

    fn load_impl(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        split: usize,
    ) -> Result<Self, HipError> {
        let mut cpu = Qwen3Moe::load(set).map_err(model_error)?;
        let scaling = hip.resolve_rope(&cpu.rope_scaling())?;
        cpu.set_rope_scaling(scaling).map_err(model_error)?;
        let hp = &cpu.hp;
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        if split == 0 || split > hp.n_layer {
            return Err(HipError::Invalid(format!(
                "split {split} outside 1..={}",
                hp.n_layer
            )));
        }
        let theta_scale = (scaling.freq_base as f32).powf(-2.0 / hp.head_dim as f32);
        let (e, hd, nh, nkv, ne, nff, nv) = (
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
            hp.n_expert,
            hp.n_ff_exp,
            hp.n_vocab,
        );
        let shape = Shape {
            e,
            hd,
            n_head: nh,
            nkv,
            qdim: nh * hd,
            kvdim: nkv * hd,
            ff: nff,
            experts: ne,
            used: hp.n_expert_used,
            vocab: nv,
            context,
            q8_n: e.max(nff).max(nh * hd).max(nkv * hd),
        };
        let tok_embd = Mat::load(&hip, set, "token_embd.weight", e, nv, 1)?;
        let embed_host = if matches!(
            tok_embd.kind,
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0
        ) {
            None
        } else {
            Some(
                set.tensor_data("token_embd.weight")
                    .map_err(|e| HipError::Invalid(format!("token_embd.weight: {e}")))?,
            )
        };
        // the head and the final norm live on the device only when every layer does
        let (output_norm, output) = if split == hp.n_layer {
            let norm = f32_buffer_of(&hip, &f32_vec(set, "output_norm.weight", e)?)?;
            let output = if set.tensor_info("output.weight").is_some() {
                Some(Mat::load(&hip, set, "output.weight", e, nv, 1)?)
            } else {
                None
            };
            (Some(norm), output)
        } else {
            (None, None)
        };
        // ADR 0021 stage 2: with a profile, the device layers' experts are placed one by one (None: as before)
        let device: Vec<bool> = (0..hp.n_layer).map(|il| il < split).collect();
        let (layers, planned) = expert_place::load_placed(&hip, set, &device, ne, |planned| {
            let mut layers = Vec::with_capacity(split);
            for il in 0..split {
                let t = |s: &str| format!("blk.{il}.{s}");
                layers.push(Layer {
                    attn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_norm.weight"), e)?)?,
                    q: Mat::load(&hip, set, &t("attn_q.weight"), e, nh * hd, 1)?,
                    k: Mat::load(&hip, set, &t("attn_k.weight"), e, nkv * hd, 1)?,
                    v: Mat::load(&hip, set, &t("attn_v.weight"), e, nkv * hd, 1)?,
                    o: Mat::load(&hip, set, &t("attn_output.weight"), nh * hd, e, 1)?,
                    q_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_q_norm.weight"), hd)?)?,
                    k_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_k_norm.weight"), hd)?)?,
                    ffn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("ffn_norm.weight"), e)?)?,
                    router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                    gate: Mat::load_routed(
                        &hip,
                        set,
                        planned,
                        &t("ffn_gate_exps.weight"),
                        e,
                        nff,
                        ne,
                        il,
                        0,
                    )?,
                    up: Mat::load_routed(
                        &hip,
                        set,
                        planned,
                        &t("ffn_up_exps.weight"),
                        e,
                        nff,
                        ne,
                        il,
                        1,
                    )?,
                    down: Mat::load_routed(
                        &hip,
                        set,
                        planned,
                        &t("ffn_down_exps.weight"),
                        nff,
                        e,
                        ne,
                        il,
                        2,
                    )?,
                });
            }
            Ok(layers)
        })?;
        let mut kv = Vec::with_capacity(split);
        for _ in 0..split {
            kv.push(Kv::new(&hip, context, shape.nkv, shape.hd)?);
        }
        let work = Work::new(&hip, &shape)?;
        // the token-batched path needs an exact kernel for every matrix it touches
        let exact = tok_embd.exact()
            && output.as_ref().is_none_or(Mat::exact)
            && layers.iter().all(|l| {
                [&l.q, &l.k, &l.v, &l.o, &l.router, &l.gate, &l.up, &l.down]
                    .iter()
                    .all(|m| m.exact())
            });
        let offloaded = hip.offloaded_expert_bytes();
        // the placement of every device layer's routed experts (S23-R018): fixed at load. A per-expert placement counts
        // its uses on the device instead (ADR 0021 D9), so the per-tensor count stays off for it.
        let mut experts = ExpertCount::new(hip.expert_offload_set() && planned.is_none());
        for l in &layers {
            experts.add_layer(
                shape.used as u64,
                [l.gate.placement(), l.up.placement(), l.down.placement()],
            );
        }
        let placed = planned.as_ref().map(expert_place::Account::new);
        let routes = RouteCounts::new(&hip, hp.n_layer, ne)?;
        let chunk = if exact {
            Some(ChunkWork::new(
                &hip,
                &ChunkDims {
                    e: shape.e,
                    qdim: shape.qdim,
                    kvdim: shape.kvdim,
                    ff: shape.ff,
                    experts: shape.experts,
                    used: shape.used,
                    n_head: shape.n_head,
                    context: shape.context,
                    q8_n: shape.q8_n,
                },
            )?)
        } else {
            None
        };
        if hip.kv_window().is_some() && chunk.is_none() {
            return Err(HipError::Unsupported(
                "a KV window needs an exact kernel for every matrix (the token-batched path)"
                    .into(),
            ));
        }
        let cpu_state = cpu.new_state_with(hip.kv_format());
        Ok(Self {
            cpu,
            cpu_state,
            hip,
            context,
            phase_ns: [0; 4],
            split,
            theta_scale,
            tok_embd,
            embed_host,
            output_norm,
            output,
            layers,
            kv,
            work,
            chunk,
            offloaded,
            experts,
            routes,
            placed,
            shape,
            pos: 0,
        })
    }

    /// Routed-expert bytes held in pinned host memory (expert offload).
    #[must_use]
    pub fn offloaded_bytes(&self) -> u64 {
        self.offloaded
    }

    /// Whether prompts and tokens take the token-batched device path (every matrix has an exact kernel, and for
    /// `qwen4exp` the whole model is on the device).
    #[must_use]
    pub fn token_batched(&self) -> bool {
        self.chunk.is_some()
    }

    /// The seconds the per-token step spent in `[embed, layers_device, layers_cpu, head]` since the last call, then zero
    /// (S23-R010). `layers_device` covers the host embedding (when the table is read on the host), the device layers
    /// and, at `K = N`, the device head, each up to a readback; the prompt prefill is not reported by the server's timer.
    pub fn take_phase_secs(&mut self) -> [f64; 4] {
        std::mem::take(&mut self.phase_ns).map(|ns| ns as f64 / 1e9)
    }

    /// The routed-expert counts since the last call, then zero (S23-R018). `None` when the model was loaded without an
    /// expert budget. Counts every token row the device layers route, prompt rows included; no device readback.
    pub fn take_expert_stats(&mut self) -> Option<ExpertStats> {
        match &self.placed {
            // a failed counter readback reports nothing for the request (ADR 0021 D9)
            Some(a) => a.take_stats(&self.hip, self.routes.as_ref()).ok().flatten(),
            None => self.experts.take(),
        }
    }

    /// The routed-expert counts of every layer, layer-major, since the last call (S08-R013); `None` unless counting is on
    /// (`HipEngine` enables it with the tier). Reads and zeroes the device counters (one download).
    pub fn take_route_counts(&self) -> Result<Option<Vec<u64>>, HipError> {
        match &self.placed {
            Some(a) => a.take_counts(&self.hip, self.routes.as_ref()),
            None => self.routes.as_ref().map(|r| r.take(&self.hip)).transpose(),
        }
    }

    /// The expert slots of the profile: device layers whose experts are all in video memory, times the experts per
    /// layer. Zero unless counting is on. Under a per-expert placement, the experts placed in video memory.
    #[must_use]
    pub fn expert_slots(&self) -> u64 {
        match &self.placed {
            Some(a) => self.routes.as_ref().map_or(0, |_| a.slots()),
            None => self
                .routes
                .as_ref()
                .map_or(0, |r| self.experts.resident_layers() * r.n_expert() as u64),
        }
    }

    /// Whether the routed experts of every device layer are eligible for the expert-bucketed path (Q4_K, Q5_K or Q6_K
    /// expert matrices and widths that are multiples of 256; see `bucket_ok`). The path itself runs in chunks of two or
    /// more rows and only when the experts are offloaded (`offloaded_bytes() > 0`): the measured gain is there, and on
    /// VRAM-resident experts it was not (ADR 0019 addendum).
    #[must_use]
    pub fn expert_bucketed(&self) -> bool {
        let s = &self.shape;
        self.layers
            .iter()
            .all(|l| [&l.gate, &l.up, &l.down].iter().all(|m| m.bucketable()))
            && s.e.is_multiple_of(256)
            && s.ff.is_multiple_of(256)
            && s.experts <= 256
    }

    /// One expert swap pass, run between requests (ADR 0021 stage 3, D6, D7): plans the swaps for `counts` (the route
    /// counts, layer-major, as [`Self::take_route_counts`] returns them) with at most `max_swaps` per layer, and applies
    /// them to the device placement. The output does not change (D8); the sequence state is untouched.
    ///
    /// # Errors
    /// [`HipError::RequestOpen`] while a request is open on the handle ([`Hip::begin_request`]); [`HipError::Invalid`]
    /// when the model was not placed per expert or the counts do not fit; see `expert_place::swap_pass` for the rest.
    pub fn expert_swap_pass(
        &mut self,
        counts: &[u64],
        max_swaps: usize,
    ) -> Result<expert_place::SwapReport, HipError> {
        let mats = self
            .layers
            .iter_mut()
            .enumerate()
            .map(|(l, layer)| (l, [&mut layer.gate, &mut layer.up, &mut layer.down]))
            .collect();
        let report = expert_place::swap_pass(
            &self.hip,
            self.placed.as_mut(),
            self.routes.as_ref(),
            mats,
            counts,
            max_swaps,
        )?;
        self.offloaded = report.offloaded;
        Ok(report)
    }

    /// Frees the coldest device segments, at least `need` bytes (ADR 0021 stage 5, D10 shrink); see
    /// `expert_place::shrink_pass`. Between requests; the output does not change.
    ///
    /// # Errors
    /// As `expert_place::shrink_pass`.
    pub fn expert_shrink_pass(
        &mut self,
        counts: &[u64],
        need: u64,
    ) -> Result<expert_place::ResizeReport, HipError> {
        let mats = self
            .layers
            .iter_mut()
            .enumerate()
            .map(|(l, layer)| (l, [&mut layer.gate, &mut layer.up, &mut layer.down]))
            .collect();
        let report = expert_place::shrink_pass(
            &self.hip,
            self.placed.as_mut(),
            self.routes.as_ref(),
            mats,
            counts,
            need,
        )?;
        self.offloaded = report.offloaded;
        Ok(report)
    }

    /// Adds segments of the hottest non-resident experts within `max_bytes` of video memory (ADR 0021 stage 5, D10
    /// grow); see `expert_place::grow_pass`. Between requests; the output does not change.
    ///
    /// # Errors
    /// As `expert_place::grow_pass`.
    pub fn expert_grow_pass(
        &mut self,
        counts: &[u64],
        max_bytes: u64,
    ) -> Result<expert_place::ResizeReport, HipError> {
        let mats = self
            .layers
            .iter_mut()
            .enumerate()
            .map(|(l, layer)| (l, [&mut layer.gate, &mut layer.up, &mut layer.down]))
            .collect();
        let report = expert_place::grow_pass(
            &self.hip,
            self.placed.as_mut(),
            self.routes.as_ref(),
            mats,
            counts,
            max_bytes,
        )?;
        self.offloaded = report.offloaded;
        Ok(report)
    }

    /// The number of layers on the device.
    #[must_use]
    pub fn device_layers(&self) -> usize {
        self.split
    }

    /// The number of layers in the model.
    #[must_use]
    pub fn total_layers(&self) -> usize {
        self.cpu.hp.n_layer
    }

    /// The underlying CPU model (hyperparameters, tokenizer-era metadata and the parity reference).
    #[must_use]
    pub fn cpu(&self) -> &Qwen3Moe<'a> {
        &self.cpu
    }

    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        &self.hip
    }

    /// The next position this sequence will write.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Drops the sequence state (the next token starts at position 0; the KV cells are overwritten).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.cpu_state = self.cpu.new_state_with(self.hip.kv_format());
    }

    /// Runs one token at the current position and returns its logits.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; [`HipError::Hip`] on a device fault.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        if self.chunk.is_some() {
            return self.step_rows(&[token], true);
        }
        self.step(token, true)
    }

    /// Reads `tokens` into the sequence without computing logits (prompt prefill: the head, and on a split model the
    /// CPU tail's head matvec, are skipped; the state ends exactly as after [`Self::forward`] on each token).
    ///
    /// The chunk is checked before anything is written.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a chunk that does not fit the context; a device fault.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        if self.pos + tokens.len() > self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.shape_vocab()) {
            return Err(HipError::Invalid(format!(
                "token {t} outside the vocabulary {}",
                self.shape_vocab()
            )));
        }
        if self.chunk.is_some() {
            for piece in tokens.chunks(self.chunk.as_ref().map_or(1, |c| c.cap)) {
                self.step_rows(piece, false)?;
            }
            return Ok(());
        }
        for &t in tokens {
            self.step(t, false)?;
        }
        Ok(())
    }

    fn shape_vocab(&self) -> usize {
        self.shape.vocab
    }

    fn step(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, HipError> {
        let t0 = std::time::Instant::now();
        let s = &self.shape;
        if token as usize >= s.vocab {
            return Err(HipError::Invalid(format!(
                "token {token} outside the vocabulary {}",
                s.vocab
            )));
        }
        if self.pos >= self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        self.experts.note_rows(1);
        let pos = self.pos;
        let hip = &self.hip;
        let w = &mut self.work;
        let q8 = Some((&w.q8d, &w.q8s));
        // the embedding row: a device gather for the supported kinds, else one host dequantised row
        if let Some(data) = self.embed_host {
            let rb = Mat::row_bytes(self.tok_embd.kind, s.e);
            let at = token as usize * rb;
            let mut row = vec![0f32; s.e];
            dequantize_row(
                self.tok_embd.kind,
                data.get(at..at + rb).ok_or_else(|| {
                    HipError::Invalid(format!("embedding row {token} outside the table"))
                })?,
                &mut row,
            )
            .map_err(|e| HipError::Invalid(format!("embedding row {token}: {e}")))?;
            hip.upload_f32(&w.x, &row)?;
        } else {
            let tok = i32::try_from(token).map_err(|_| HipError::Invalid("token".into()))?;
            hip.upload(&w.token, &tok.to_le_bytes())?;
            hip.embed(
                self.tok_embd.kind,
                &self.tok_embd.buf,
                &w.token,
                1,
                &w.x,
                s.e,
            )?;
        }
        let layers = &self.layers;
        let kv = &mut self.kv;
        for (il, layer) in layers.iter().enumerate() {
            hip.rms_norm(&w.x, &layer.attn_norm, s.e, self.cpu.hp.eps, &w.cur)?;
            hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
            layer.q.matvec(hip, None, &w.cur, q8, &w.qraw)?;
            layer.k.matvec(hip, None, &w.cur, q8, &w.kraw)?;
            layer.v.matvec(hip, None, &w.cur, q8, &w.vraw)?;
            hip.qk_norm_rope(
                &w.qraw,
                &layer.q_norm,
                s.n_head,
                s.hd,
                s.hd,
                self.cpu.hp.eps,
                pos as u32,
                self.theta_scale,
                None,
                &w.q,
            )?;
            hip.qk_norm_rope(
                &w.kraw,
                &layer.k_norm,
                s.nkv,
                s.hd,
                s.hd,
                self.cpu.hp.eps,
                pos as u32,
                self.theta_scale,
                None,
                &w.k,
            )?;
            hip.kv_append(&w.k, &w.vraw, &kv[il].k, &kv[il].v, s.nkv, s.hd, pos)?;
            hip.attention(
                &w.q,
                &kv[il].k,
                &kv[il].v,
                None,
                None,
                pos + 1,
                s.n_head,
                s.nkv,
                s.hd,
                &w.scores,
                &w.att,
            )?;
            hip.quantize_q8_0(&w.att, &w.q8d, &w.q8s, s.qdim)?;
            layer.o.matvec(hip, None, &w.att, q8, &w.mixed)?;
            hip.add_inplace(&w.mixed, &w.x, s.e)?;
            hip.rms_norm(&w.mixed, &layer.ffn_norm, s.e, self.cpu.hp.eps, &w.cur)?;
            hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
            layer.router.matvec(hip, None, &w.cur, q8, &w.logits)?;
            hip.router(&w.logits, s.experts, s.used, true, &w.probs, &w.ids, &w.wts)?;
            if let Some(r) = &self.routes {
                r.note(hip, il, &w.ids, 1, s.used)?;
            }
            let ids = hip.download_i32(&w.ids, s.used)?;
            let wts = hip.download_f32(&w.wts, s.used)?;
            hip.fill_zero(&w.ffn, s.e)?;
            for (&expert, &weight) in ids.iter().zip(&wts) {
                let expert = usize::try_from(expert)
                    .map_err(|_| HipError::Invalid(format!("negative expert {expert}")))?;
                if expert >= s.experts {
                    return Err(HipError::Invalid(format!(
                        "expert {expert} outside {}",
                        s.experts
                    )));
                }
                // the gate's quantised copy below is the *down* matvec's activation: re-quantise the expert input
                hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
                layer.gate.matvec(hip, Some(expert), &w.cur, q8, &w.gate)?;
                layer.up.matvec(hip, Some(expert), &w.cur, q8, &w.up)?;
                hip.silu_mul(&w.gate, &w.up, s.ff)?;
                hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, s.ff)?;
                layer.down.matvec(hip, Some(expert), &w.gate, q8, &w.tmp)?;
                hip.axpy_weight(&w.ffn, &w.tmp, weight, s.e)?;
            }
            hip.add_inplace(&w.mixed, &w.ffn, s.e)?;
            std::mem::swap(&mut w.x, &mut w.mixed);
        }
        if self.split < self.cpu.hp.n_layer {
            // the CPU tail: the remaining layers and the head read the device's residual stream
            let hidden = hip.download_f32(&w.x, s.e)?;
            let t_dev = std::time::Instant::now();
            let hidden = self
                .cpu
                .forward_layers(
                    &mut self.cpu_state,
                    hidden,
                    self.split..self.cpu.hp.n_layer,
                    pos as u32,
                )
                .map_err(model_error)?;
            let t_cpu = std::time::Instant::now();
            let logits = if want_logits {
                self.cpu.head(&hidden).map_err(model_error)?
            } else {
                Vec::new()
            };
            let t_end = std::time::Instant::now();
            self.phase_ns[1] += (t_dev - t0).as_nanos() as u64;
            self.phase_ns[2] += (t_cpu - t_dev).as_nanos() as u64;
            self.phase_ns[3] += (t_end - t_cpu).as_nanos() as u64;
            self.pos += 1;
            return Ok(logits);
        }
        if !want_logits {
            self.pos += 1;
            return Ok(Vec::new());
        }
        let norm = self
            .output_norm
            .as_ref()
            .ok_or_else(|| HipError::Invalid("the whole-model head has no output norm".into()))?;
        hip.rms_norm(&w.x, norm, s.e, self.cpu.hp.eps, &w.cur)?;
        hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        let head = self.output.as_ref().unwrap_or(&self.tok_embd);
        head.matvec(hip, None, &w.cur, q8, &w.logits)?;
        let logits = hip.download_f32(&w.logits, s.vocab)?;
        self.phase_ns[1] += t0.elapsed().as_nanos() as u64;
        self.pos += 1;
        Ok(logits)
    }
}

impl HipQwen3Moe<'_> {
    fn kv_refs(&self) -> Vec<crate::dense_seq::KvRef<'_>> {
        self.kv
            .iter()
            .map(|c| crate::dense_seq::KvRef {
                k: &c.k,
                v: &c.v,
                host: c.host.as_ref().map(|(a, b)| (a, b)),
                ring: c.ring,
            })
            .collect()
    }

    /// Rolls the sequence back to its first `n` positions (rejected drafts, prefix reuse; S19-R101 on HIP). The device
    /// cells past `n` stay dead (attention reads `pos + 1` cells) and the CPU tail's caches are truncated.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n` is past the current position.
    pub fn truncate_to(&mut self, n: usize) -> Result<(), HipError> {
        if n > self.pos {
            return Err(HipError::Invalid(format!(
                "cannot roll back to {n}: the position is {}",
                self.pos
            )));
        }
        crate::dense_seq::truncate_cpu(&mut self.cpu_state, n, self.shape.kvdim);
        crate::dense_seq::refill_rings(
            &self.hip,
            &self.kv_refs(),
            self.split,
            self.shape.kvdim,
            n,
        )?;
        self.pos = n;
        Ok(())
    }

    /// The sequence as one host state over all layers (device KV read back, the tail taken as it is), for a slot file
    /// or a saved session (S19-R103 on HIP).
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        crate::dense_seq::read_state(
            &self.hip,
            &self.kv_refs(),
            self.split,
            self.shape.kvdim,
            self.shape.hd,
            self.pos,
            &self.cpu_state,
        )
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot: uploads the device layers and replaces the tail's.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(&mut self, state: SeqState) -> Result<(), HipError> {
        let pos = state.pos as usize;
        let mut tail = self.cpu.new_state_with(self.hip.kv_format());
        crate::dense_seq::install_state(
            &self.hip,
            &self.kv_refs(),
            self.split,
            self.shape.kvdim,
            self.shape.hd,
            self.context,
            state,
            &mut tail,
        )?;
        self.cpu_state = tail;
        self.pos = pos;
        Ok(())
    }

    /// The KV heads and head dimension, for binding a decoded slot to this model.
    #[must_use]
    pub fn kv_shape(&self) -> (usize, usize) {
        (self.shape.kvdim / self.shape.hd, self.shape.hd)
    }

    /// The KV bytes the sequence holds now, by place (S23-R018 `kv_bytes`); see [`crate::dense_seq::kv_usage`].
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        crate::dense_seq::kv_usage(
            &self.kv_refs(),
            self.split,
            self.pos,
            self.kv_shape(),
            self.hip.kv_format_codes(),
            &self.cpu_state,
            self.split < self.layers.len(),
        )
    }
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
}

impl ChunkWork {
    pub(crate) fn new(hip: &Hip, w: &ChunkDims) -> Result<Self, HipError> {
        // the attention scores of a chunk: rows x heads x (context + rows) values; keep them under 128 MiB
        let per_row = (w.context + CHUNK_ROWS) * w.n_head * 4;
        let cap = ((128usize << 20) / per_row.max(1)).clamp(1, CHUNK_ROWS);
        let f = |n: usize| f32_buffer(hip, n * cap);
        let pairs = w.used * cap;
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
            q8a_d: hip.alloc(w.e.div_ceil(32) * 2 * cap)?,
            q8a_s: hip.alloc(w.e.div_ceil(32) * 32 * cap)?,
            q8b_d: hip.alloc(w.q8_n.div_ceil(32) * 2 * cap)?,
            q8b_s: hip.alloc(w.q8_n.div_ceil(32) * 32 * cap)?,
            scalar: f32_buffer(hip, cap)?,
            tiles: hip.expert_tiles()?,
            tq_d: hip.alloc(w.e.div_ceil(256) * 4 * cap)?,
            tq_qs: hip.alloc(w.e.div_ceil(256) * 256 * cap)?,
            pq_d: hip.alloc(w.ff.div_ceil(256) * 4 * pairs)?,
            pq_qs: hip.alloc(w.ff.div_ceil(256) * 256 * pairs)?,
            pgate: f32_buffer(hip, w.ff * pairs)?,
            pup: f32_buffer(hip, w.ff * pairs)?,
            pout: f32_buffer(hip, w.e * pairs)?,
        })
    }
}

/// Whether a token-batched chunk of `n` rows takes the expert-bucketed path: at least two rows (one row has no other pair
/// to share an expert block with), every routed matrix a K-quant the tiled kernels cover, and the widths and counts they
/// support (`bucket_build`'s 256 pairs and experts).
fn bucket_ok(n: usize, s: &Shape, layer: &Layer) -> bool {
    n >= 2
        && s.e.is_multiple_of(256)
        && s.ff.is_multiple_of(256)
        && s.experts <= 256
        && n * s.used <= 256
        && [&layer.gate, &layer.up, &layer.down]
            .iter()
            .all(|m| m.bucketable())
}

impl HipQwen3Moe<'_> {
    /// The token-batched step: `tokens.len()` consecutive tokens (at most the chunk capacity) through the device layers
    /// in one launch per kernel, the routed experts chosen on the device. Every output element is computed by the
    /// single-token kernel's arithmetic, so the result equals `tokens.len()` calls of [`Self::forward`]. With
    /// `want_logits` the logits of the **last** token are returned (empty otherwise); on a split model the CPU tail
    /// then runs layer by layer for each token of the chunk, from the residual the device layers produced.
    fn step_rows(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<f32>, HipError> {
        let s = &self.shape;
        let t0 = std::time::Instant::now();
        let c = self
            .chunk
            .as_ref()
            .ok_or_else(|| HipError::Unsupported("no token-batched path for this model".into()))?;
        let n = tokens.len();
        if n == 0 || n > c.cap {
            return Err(HipError::Invalid(format!(
                "{n} tokens outside the chunk capacity 1..={}",
                c.cap
            )));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= s.vocab) {
            return Err(HipError::Invalid(format!(
                "token {t} outside the vocabulary {}",
                s.vocab
            )));
        }
        if self.pos + n > self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        self.experts.note_rows(n as u64);
        let pos0 = self.pos;
        let hip = &self.hip;
        let hp = &self.cpu.hp;
        // embeddings: a device gather for the supported kinds, else one host-dequantised row per token
        if let Some(data) = self.embed_host {
            let rb = Mat::row_bytes(self.tok_embd.kind, s.e);
            let mut rows = vec![0f32; n * s.e];
            for (i, &token) in tokens.iter().enumerate() {
                let at = token as usize * rb;
                dequantize_row(
                    self.tok_embd.kind,
                    data.get(at..at + rb).ok_or_else(|| {
                        HipError::Invalid(format!("embedding row {token} outside the table"))
                    })?,
                    &mut rows[i * s.e..(i + 1) * s.e],
                )
                .map_err(|e| HipError::Invalid(format!("embedding row {token}: {e}")))?;
            }
            hip.upload_f32(&c.x, &rows)?;
        } else {
            let ids: Vec<u8> = tokens
                .iter()
                .flat_map(|&t| (t as i32).to_le_bytes())
                .collect();
            hip.upload(&c.tokens, &ids)?;
            hip.embed(
                self.tok_embd.kind,
                &self.tok_embd.buf,
                &c.tokens,
                n,
                &c.x,
                s.e,
            )?;
        }
        let (x, mixed) = (&c.x, &c.mixed);
        // `x` and `mixed` swap roles every layer; keep them as locals
        let (mut x, mut mixed) = (x, mixed);
        let stride = pos0 + n;
        for (il, layer) in self.layers.iter().enumerate() {
            hip.rms_norm_rows(x, &layer.attn_norm, s.e, hp.eps, &c.cur, n)?;
            // each quantisation of the layer input is made once, and only when a matrix reads it
            let qkv = [&layer.q, &layer.k, &layer.v];
            if qkv.iter().any(|m| m.wants_q8_0()) {
                hip.quantize_q8_0(&c.cur, &c.q8a_d, &c.q8a_s, n * s.e)?;
            }
            let pre = if qkv.iter().any(|m| m.wants_q8_k()) {
                hip.quantize_q8_k(&c.cur, &c.tq_d, &c.tq_qs, n * s.e)?;
                Some((&c.tq_d, &c.tq_qs))
            } else {
                None
            };
            let q8a = Some((&c.q8a_d, &c.q8a_s));
            layer
                .q
                .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.qraw, n)?;
            layer
                .k
                .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.kraw, n)?;
            layer
                .v
                .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.vraw, n)?;
            hip.qk_norm_rope_rows(
                &c.qraw,
                &layer.q_norm,
                s.n_head,
                s.hd,
                s.hd,
                hp.eps,
                pos0,
                self.theta_scale,
                None,
                &c.q,
                n,
            )?;
            hip.qk_norm_rope_rows(
                &c.kraw,
                &layer.k_norm,
                s.nkv,
                s.hd,
                s.hd,
                hp.eps,
                pos0,
                self.theta_scale,
                None,
                &c.k,
                n,
            )?;
            let kv = &self.kv[il];
            if let Some((hk, hv)) = &kv.host {
                // a windowed cache: the ring takes the newest cells, the mirror all of them
                hip.kv_append_rows_win(
                    &c.k,
                    &c.vraw,
                    (&kv.k, &kv.v),
                    (hk, hv),
                    s.nkv,
                    s.hd,
                    pos0,
                    n,
                    kv.ring,
                )?;
                hip.attention_rows_win(
                    &c.q,
                    &kv.k,
                    &kv.v,
                    (hk, hv),
                    kv.ring,
                    (pos0 + n).saturating_sub(kv.ring),
                    pos0 + 1,
                    s.n_head,
                    s.nkv,
                    s.hd,
                    &c.scores,
                    stride,
                    &c.att,
                    n,
                )?;
            } else {
                hip.kv_append_rows(&c.k, &c.vraw, &kv.k, &kv.v, s.nkv, s.hd, pos0, n)?;
                hip.attention_rows(
                    &c.q,
                    &kv.k,
                    &kv.v,
                    pos0 + 1,
                    s.n_head,
                    s.nkv,
                    s.hd,
                    &c.scores,
                    stride,
                    &c.att,
                    n,
                )?;
            }
            if layer.o.wants_q8_0() {
                hip.quantize_q8_0(&c.att, &c.q8b_d, &c.q8b_s, n * s.qdim)?;
            }
            layer
                .o
                .matvec_rows(hip, None, &c.att, Some((&c.q8b_d, &c.q8b_s)), mixed, n)?;
            hip.add_inplace(mixed, x, n * s.e)?;
            hip.rms_norm_rows(mixed, &layer.ffn_norm, s.e, hp.eps, &c.cur, n)?;
            let np = n * s.used;
            let bucketed = self.offloaded > 0 && bucket_ok(n, s, layer);
            // the router and (unless bucketed) every slot's gate and up read the same input
            let ffn_in = [&layer.router, &layer.gate, &layer.up];
            if ffn_in.iter().any(|m| m.wants_q8_0()) {
                hip.quantize_q8_0(&c.cur, &c.q8a_d, &c.q8a_s, n * s.e)?;
            }
            let pre = if bucketed || ffn_in.iter().any(|m| m.wants_q8_k()) {
                hip.quantize_q8_k(&c.cur, &c.tq_d, &c.tq_qs, n * s.e)?;
                Some((&c.tq_d, &c.tq_qs))
            } else {
                None
            };
            let q8a = Some((&c.q8a_d, &c.q8a_s));
            layer
                .router
                .matvec_rows_pre(hip, None, &c.cur, q8a, pre, &c.logits, n)?;
            hip.router_rows(
                &c.logits, s.experts, s.used, true, &c.probs, &c.ids, &c.wts, n,
            )?;
            if let Some(r) = &self.routes {
                r.note(hip, il, &c.ids, n, s.used)?;
            }
            if bucketed {
                // the expert-bucketed path: each expert's block is read once per tile of up to four pairs; `tq` holds the
                // Q8_K rows of `cur` made above
                hip.bucket_build(&c.ids, np, s.experts, &c.tiles)?;
                layer
                    .gate
                    .matvec_bucketed(hip, &c.tiles, &c.tq_d, &c.tq_qs, s.used, &c.pgate, np)?;
                layer
                    .up
                    .matvec_bucketed(hip, &c.tiles, &c.tq_d, &c.tq_qs, s.used, &c.pup, np)?;
                silu_mul_rows(hip, &c.pgate, &c.pup, s.ff, np)?;
                hip.quantize_q8_k(&c.pgate, &c.pq_d, &c.pq_qs, np * s.ff)?;
                layer
                    .down
                    .matvec_bucketed(hip, &c.tiles, &c.pq_d, &c.pq_qs, 1, &c.pout, np)?;
                hip.combine_pairs(&c.ffn, &c.pout, &c.wts, s.used, s.e, n)?;
            } else if n == 1 && s.used <= CHUNK_ROWS {
                // one token: the routed experts as `used` rows of one launch per matrix, instead of one launch per slot
                // and matrix; `combine_pairs` adds the slots in order, as the per-slot axpy does
                layer
                    .gate
                    .matvec_slots(hip, &c.ids, &c.cur, q8a, pre, &c.pgate, s.used)?;
                layer
                    .up
                    .matvec_slots(hip, &c.ids, &c.cur, q8a, pre, &c.pup, s.used)?;
                silu_mul_rows(hip, &c.pgate, &c.pup, s.ff, s.used)?;
                if layer.down.wants_q8_0() {
                    hip.quantize_q8_0(&c.pgate, &c.q8b_d, &c.q8b_s, s.used * s.ff)?;
                }
                let down_pre = if layer.down.wants_q8_k() {
                    hip.quantize_q8_k(&c.pgate, &c.pq_d, &c.pq_qs, s.used * s.ff)?;
                    Some((&c.pq_d, &c.pq_qs))
                } else {
                    None
                };
                // row r of `pgate` is slot r's activation: not a broadcast, the expert of row r is `ids[r]`
                layer.down.matvec_rows_pre(
                    hip,
                    Some((&c.ids, 0, 1)),
                    &c.pgate,
                    Some((&c.q8b_d, &c.q8b_s)),
                    down_pre,
                    &c.pout,
                    s.used,
                )?;
                hip.combine_pairs(&c.ffn, &c.pout, &c.wts, s.used, s.e, n)?;
            } else {
                hip.fill_zero(&c.ffn, n * s.e)?;
                for slot in 0..s.used {
                    let route = Some((&c.ids, slot, s.used));
                    layer
                        .gate
                        .matvec_rows_pre(hip, route, &c.cur, q8a, pre, &c.gate, n)?;
                    layer
                        .up
                        .matvec_rows_pre(hip, route, &c.cur, q8a, pre, &c.up, n)?;
                    silu_mul_rows(hip, &c.gate, &c.up, s.ff, n)?;
                    if layer.down.wants_q8_0() {
                        hip.quantize_q8_0(&c.gate, &c.q8b_d, &c.q8b_s, n * s.ff)?;
                    }
                    layer.down.matvec_rows(
                        hip,
                        route,
                        &c.gate,
                        Some((&c.q8b_d, &c.q8b_s)),
                        &c.tmp,
                        n,
                    )?;
                    hip.axpy_weight_dev(&c.ffn, &c.tmp, &c.wts, slot, s.used, s.e, n)?;
                }
            }
            hip.add_inplace(mixed, &c.ffn, n * s.e)?;
            std::mem::swap(&mut x, &mut mixed);
        }
        if self.split < hp.n_layer {
            // the CPU tail: each token's residual from the device layers, in order, through layers split..n and the head
            let hidden_all = hip.download_f32(x, n * s.e)?;
            let t_dev = std::time::Instant::now();
            let mut head_ns: u128 = 0;
            let mut logits = Vec::new();
            for t in 0..n {
                let hidden = hidden_all[t * s.e..(t + 1) * s.e].to_vec();
                let hidden = self
                    .cpu
                    .forward_layers(
                        &mut self.cpu_state,
                        hidden,
                        self.split..hp.n_layer,
                        (pos0 + t) as u32,
                    )
                    .map_err(model_error)?;
                if want_logits && t + 1 == n {
                    let th = std::time::Instant::now();
                    logits = self.cpu.head(&hidden).map_err(model_error)?;
                    head_ns = th.elapsed().as_nanos();
                }
            }
            let t_end = std::time::Instant::now();
            let cpu_ns = (t_end - t_dev).as_nanos().saturating_sub(head_ns);
            self.phase_ns[1] += (t_dev - t0).as_nanos() as u64;
            self.phase_ns[2] += cpu_ns as u64;
            self.phase_ns[3] += head_ns as u64;
            self.pos += n;
            return Ok(logits);
        }
        if !want_logits {
            self.pos += n;
            return Ok(Vec::new());
        }
        // whole model on the device: the head of the last row
        let norm = self
            .output_norm
            .as_ref()
            .ok_or_else(|| HipError::Invalid("the whole-model head has no output norm".into()))?;
        let w = &self.work;
        // the last row of `x` into the single-token work buffers
        hip.copy_range(x, (n - 1) * s.e, &w.x, s.e)?;
        hip.rms_norm(&w.x, norm, s.e, hp.eps, &w.cur)?;
        hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        let head = self.output.as_ref().unwrap_or(&self.tok_embd);
        head.matvec(hip, None, &w.cur, q8, &w.logits)?;
        let logits = hip.download_f32(&w.logits, s.vocab)?;
        self.phase_ns[1] += t0.elapsed().as_nanos() as u64;
        self.pos += n;
        Ok(logits)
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
