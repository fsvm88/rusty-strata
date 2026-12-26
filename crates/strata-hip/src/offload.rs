//! A device holding weight matrices of a CPU engine (spec S24, ADR 0025): [`strata_engine::offload::MatvecOffload`] over [`Mat`]'s exact
//! kernels. `deepseek4` and `deepseek41` use it: their CPU engines run unchanged and every product of a registered matrix runs on the
//! device, with the CPU's bits (the kernels are the ones the other HIP engines use, tested against the CPU engine kind by kind).
//!
//! A matrix is recognised by the address of its weight bytes inside the mapped file: a tensor of `copies` equal matrices (a fused expert
//! stack, the grouped `wo_a`) is registered once and a product on copy `c` finds it by its offset. A view that does not cover exactly one
//! copy (a row subset) is not held and the CPU computes it. Tensors of a type with no exact kernel (IQ1_S) are not
//! registered, so those matrices stay on the CPU.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};

#[cfg(test)]
use strata_testkit::faults::Fault;

use strata_engine::arch::Arch;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek41::Deepseek41;
use strata_engine::model::{ModelError, SeqState};
use strata_engine::offload::{
    BATCH_MAX, Counters, ExpertRuns, Experts, Job, MatvecOffload, NoStore, NoStoreCause,
    OffloadStats, Registration, Stack, StoreMemory, StoreState, Stored, register,
};
use strata_engine::residency::{
    Admitted, ExpertStore, ProfileUpload, StoreSize, validate_profile_uploads,
};
use strata_gguf::{GgmlType, GgufSet};

use crate::batch::{GROUP_ACTS, GROUP_BYTES, RowSel, RowsAct};
use crate::mat::{Mat, exact_kind, model_error};
use crate::shared_impl::{install_slot_state_fn, kv_usage_fn};
use crate::{Buffer, Hip, HipError, f32_buffer};

/// The kinds of expert stacks the store of [`HipOffload::with_expert_store`] takes: those with a row-batched kernel form here.
pub const EXPERT_KINDS: [GgmlType; 4] = [
    GgmlType::F32,
    GgmlType::Q8_0,
    GgmlType::Q4_0,
    GgmlType::Mxfp4,
];

/// A tensor that may be registered: its name, columns, rows per copy, copies, kind and bytes.
type Candidate = (String, usize, usize, usize, GgmlType, u64);

/// One registered tensor: where its bytes are mapped and the device matrix holding them.
struct Held {
    start: usize,
    len: usize,
    /// Bytes of one copy.
    per_copy: usize,
    rows: usize,
    cols: usize,
    ty: GgmlType,
    mat: Mat,
}

struct Scratch {
    /// The activations on the device, for matrices that read them as floats, and in pinned host memory, where the device
    /// quantises them from.
    x: Buffer,
    x_host: Buffer,
    q8d: Buffer,
    q8s: Buffer,
    /// An FFN's hidden values.
    hidden: Buffer,
    /// The outputs in pinned host memory, written by the last kernels themselves, one matrix after the other.
    out: Buffer,
}

/// Jobs a grouped product takes at most.
const GROUP_MAX: usize = 8;

/// The most items (expert and token) the store runs together: a full prompt chunk at 16 experts a token.
const EXPERTS_MAX: usize = BATCH_MAX * 16;

/// The card's memory an allocation of `bytes` takes: above 1 MiB whole steps of 2 MiB, and smaller ones share a step (measured,
/// `tests/vram_accounting_hip.rs`).
fn allocated(bytes: u64) -> u64 {
    if bytes > 1 << 20 {
        bytes.next_multiple_of(2 << 20)
    } else {
        bytes
    }
}

/// A matrix to load: its tensor, rows, columns, kind and bytes.
type Found<'a> = (&'a str, usize, usize, GgmlType, &'a [u8]);

/// The matrices `(tensor, rows, cols)` in the file and the card's memory they take with the scratch buffers; an error when that
/// is more than `budget`.
fn find<'a>(
    set: &'a GgufSet,
    tensors: &'a [(String, usize, usize)],
    budget: u64,
) -> Result<(u64, Vec<Found<'a>>), HipError> {
    if tensors.is_empty() {
        return Err(HipError::Invalid("no matrices to offload".into()));
    }
    // the scratch buffers, on top of the matrices
    let mut need = 64u64 << 20;
    let mut found = Vec::with_capacity(tensors.len());
    for (name, rows, cols) in tensors {
        let info = set
            .tensor_info(name)
            .filter(|i| exact_kind(i.ty))
            .ok_or_else(|| HipError::Invalid(format!("{name}: no tensor with an exact kernel")))?;
        let data = set
            .tensor_data(name)
            .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
        need = need.saturating_add(allocated(data.len() as u64));
        found.push((name.as_str(), *rows, *cols, info.ty, data));
    }
    if need > budget {
        return Err(HipError::Unsupported(format!(
            "the dense matrices need {} MiB of device memory and {} MiB are available",
            need.div_ceil(1 << 20),
            budget >> 20
        )));
    }
    Ok((need, found))
}

/// An error where a unit test asked for one.
#[cfg(test)]
fn fault(kind: Fault) -> Result<(), HipError> {
    if strata_testkit::faults::hit(kind) {
        if kind == Fault::ExpertNoMemory {
            return Err(HipError::Hip {
                op: "injected",
                code: 2,
                message: "out of memory".into(),
            });
        }
        return Err(HipError::Invalid(format!("injected: {kind:?}")));
    }
    Ok(())
}

/// The most slots a store has.
const SLOTS_MAX: u64 = 1 << 20;

impl From<HipError> for NoStore {
    fn from(e: HipError) -> Self {
        Self {
            cause: if e.out_of_memory() {
                NoStoreCause::NoMemory
            } else {
                NoStoreCause::Device
            },
            why: e.to_string(),
        }
    }
}

struct Store {
    budget: u64,
    reserve: u64,
    /// The most experts it takes.
    most: u64,
    slots: Option<Slots>,
    /// A profile is a one-time warm start; a guard rebuild starts empty, as S27-R025 specifies.
    profile_done: bool,
}

/// The slot store, sized for the first stack shape seen (every layer of the model has the same one).
struct Slots {
    shape: (GgmlType, GgmlType, usize, usize),
    store: ExpertStore,
    size: StoreSize,
    per_up: usize,
    per_down: usize,
    up: Buffer,
    down: Buffer,
    ids: Buffer,
    x: Buffer,
    q8d: Buffer,
    q8s: Buffer,
    h: Buffer,
    y: Buffer,
    pinned: Buffer,
    /// Marks the end of one token's experts in the shared stream.
    done: crate::HipEvent,
}

impl Slots {
    /// At most `budget` bytes and `most` experts, leaving `reserve` of what is free now.
    fn new(
        hip: &Hip,
        up: Stack<'_>,
        down: Stack<'_>,
        budget: u64,
        reserve: u64,
        most: u64,
    ) -> Result<Self, NoStore> {
        let per_up = up.data.len() / up.n.max(1);
        let per_down = down.data.len() / down.n.max(1);
        let blocks = (up.cols.max(up.rows) * EXPERTS_MAX).div_ceil(32);
        // a group for every item at worst; an id alone takes less
        let (ids, q8d, q8s) = (EXPERTS_MAX * GROUP_BYTES, blocks * 2, blocks * 32);
        let [x, h, y] = [up.cols, up.rows, down.rows].map(|n| n * EXPERTS_MAX * 4);
        let size = StoreSize::fit(
            budget,
            Some(hip.free_bytes_now()? as u64),
            reserve,
            (ids + x + q8d + q8s + h + y) as u64,
            (per_up + per_down) as u64,
            most,
        )?;
        let n = size.slots as usize;
        let up_slots = hip.alloc(n * per_up)?;
        #[cfg(test)]
        fault(Fault::ExpertAlloc)?;
        #[cfg(test)]
        fault(Fault::ExpertNoMemory)?;
        Ok(Self {
            shape: (up.ty, down.ty, up.rows, up.cols),
            store: ExpertStore::new(n),
            size,
            per_up,
            per_down,
            up: up_slots,
            down: hip.alloc(n * per_down)?,
            ids: hip.alloc(ids)?,
            x: hip.alloc(x)?,
            q8d: hip.alloc(q8d)?,
            q8s: hip.alloc(q8s)?,
            h: hip.alloc(h)?,
            y: hip.alloc(y)?,
            pinned: hip.buffer_host_uninit(y)?,
            done: hip.event()?,
        })
    }

    /// Queues the upload of the newcomers `(slot, expert)` into their slots.
    fn copy_newcomers(
        &self,
        hip: &Hip,
        up_stack: Stack<'_>,
        down_stack: Stack<'_>,
        fresh: &[(usize, usize)],
    ) -> Result<(), HipError> {
        let (per_up, per_down) = (self.per_up, self.per_down);
        for &(slot, e) in fresh {
            let up = &up_stack.data[e * per_up..(e + 1) * per_up];
            hip.upload_at(&self.up, slot * per_up, up)?;
            #[cfg(test)]
            fault(Fault::ExpertUpload)?;
            let down = &down_stack.data[e * per_down..(e + 1) * per_down];
            hip.upload_at(&self.down, slot * per_down, down)?;
        }
        Ok(())
    }

    /// Launches `up`, the activation and `down` for `rows`, each the slot of an expert and the item of `job` it is for. With
    /// `mxfp4`, both stacks being of that kind, neighbours in one slot read the expert once.
    fn launch(
        &self,
        hip: &Hip,
        job: &Experts<'_>,
        rows: &[(usize, usize)],
        mxfp4: bool,
    ) -> Result<(), HipError> {
        let k = rows.len();
        let (up, down) = (job.up, job.down);
        // one token: every row reads the same input (strides 0); several: each row its own token's
        let shared = job.x.len() == up.cols;
        let groups = if mxfp4 {
            let slots: Vec<usize> = rows.iter().map(|&(slot, _)| slot).collect();
            let acts = if shared { 1 } else { GROUP_ACTS };
            Some(hip.expert_groups(&slots, acts, &self.ids)?)
        } else {
            let bytes: Vec<u8> = rows
                .iter()
                .flat_map(|&(slot, _)| (slot as i32).to_le_bytes())
                .collect();
            hip.upload(&self.ids, &bytes)?;
            None
        };
        let (x_stride, xd_stride) = if shared {
            (0, 0)
        } else {
            (up.cols, up.cols / 32)
        };
        let values = if shared { up.cols } else { k * up.cols };
        if shared {
            hip.upload_f32(&self.x, job.x)?;
        } else {
            let inputs: Vec<f32> = rows
                .iter()
                .map(|&(_, item)| job.token[item])
                .flat_map(|t| job.x[t * up.cols..(t + 1) * up.cols].iter().copied())
                .collect();
            hip.upload_f32(&self.x, &inputs)?;
        }
        if up.ty == GgmlType::F32 {
            let sel =
                RowSel::rows(k, x_stride, 0, up.rows).with_experts(&self.ids, 0, 1, self.per_up);
            let act = RowsAct::F32(&self.x);
            hip.matvec_rows(up.ty, &self.up, 0, act, &self.h, up.cols, up.rows, &sel)?;
        } else if let Some(groups) = &groups {
            hip.quantize_q8_0(&self.x, &self.q8d, &self.q8s, values)?;
            let (w, act) = ((&self.up, self.per_up), (&self.q8d, &self.q8s));
            hip.matvec_mxfp4_groups(w, act, &self.h, (up.cols, up.rows), groups, x_stride)?;
        } else {
            hip.quantize_q8_0(&self.x, &self.q8d, &self.q8s, values)?;
            let sel = RowSel::rows(k, x_stride, xd_stride, up.rows).with_experts(
                &self.ids,
                0,
                1,
                self.per_up,
            );
            let act = RowsAct::Q8_0(&self.q8d, &self.q8s);
            hip.matvec_rows(up.ty, &self.up, 0, act, &self.h, up.cols, up.rows, &sel)?;
        }
        #[cfg(test)]
        fault(Fault::ExpertLaunch)?;
        hip.relu_sq_clamped(&self.h, k * up.rows, job.inv, job.clamp)?;
        if down.ty == GgmlType::F32 {
            let sel = RowSel::rows(k, down.cols, 0, down.rows).with_experts(
                &self.ids,
                0,
                1,
                self.per_down,
            );
            let act = RowsAct::F32(&self.h);
            hip.matvec_rows(
                down.ty, &self.down, 0, act, &self.y, down.cols, down.rows, &sel,
            )
        } else if let Some(groups) = &groups {
            hip.quantize_q8_0(&self.h, &self.q8d, &self.q8s, k * up.rows)?;
            let (w, act) = ((&self.down, self.per_down), (&self.q8d, &self.q8s));
            // a row's hidden values are its own, for one token too
            hip.matvec_mxfp4_groups(w, act, &self.y, (down.cols, down.rows), groups, down.cols)
        } else {
            hip.quantize_q8_0(&self.h, &self.q8d, &self.q8s, k * up.rows)?;
            let sel = RowSel::rows(k, down.cols, down.cols / 32, down.rows).with_experts(
                &self.ids,
                0,
                1,
                self.per_down,
            );
            let act = RowsAct::Q8_0(&self.q8d, &self.q8s);
            hip.matvec_rows(
                down.ty, &self.down, 0, act, &self.y, down.cols, down.rows, &sel,
            )
        }
    }
}

/// The weight matrices of the first layers of a CPU engine, on the device.
pub struct HipOffload {
    hip: Hip,
    held: Vec<Held>,
    scratch: Mutex<Scratch>,
    bytes: u64,
    layers: usize,
    counters: Counters,
    groups_run: AtomicU64,
    batches_run: AtomicU64,
    ffns_run: AtomicU64,
    experts: Option<Mutex<Store>>,
    /// A dense call has failed since the store last looked: they share the stream, so the error may be that of an expert's
    /// queued upload.
    dense_failed: AtomicBool,
}

impl HipOffload {
    /// Loads onto the device the exact-kernel matrices of the leading layers of `set` that fit `budget` bytes. `layer_of` maps a tensor
    /// name to its layer (`None` for tensors outside the layers, which stay on the CPU). `shape_of` overrides a tensor's
    /// `(rows, copies)` when its stored dimensions do not say (`deepseek4`'s `wo_a`: `[group dim, o_lora * o_groups]`).
    ///
    /// # Errors
    /// A device allocation or upload error.
    pub fn load(
        hip: Hip,
        set: &GgufSet,
        budget: u64,
        n_layer: usize,
        shape_of: &dyn Fn(&str) -> Option<(usize, usize)>,
    ) -> Result<Self, HipError> {
        let layer_of = |name: &str| -> Option<usize> {
            name.strip_prefix("blk.")?
                .split('.')
                .next()?
                .parse::<usize>()
                .ok()
                .filter(|&l| l < n_layer)
        };
        // the candidates: matrices of a layer with an exact kernel and a block-aligned row
        let mut per_layer: Vec<Vec<Candidate>> = vec![Vec::new(); n_layer];
        for name in set.tensor_names() {
            let Some(il) = layer_of(name) else { continue };
            let Some(info) = set.tensor_info(name) else {
                continue;
            };
            if !exact_kind(info.ty) || info.dims.len() < 2 || info.dims.len() > 3 {
                continue;
            }
            let cols = info.dims[0] as usize;
            if !cols.is_multiple_of(info.ty.block_elems()) {
                continue;
            }
            let (rows, copies) = shape_of(name).unwrap_or(if info.dims.len() == 2 {
                (info.dims[1] as usize, 1)
            } else {
                (info.dims[1] as usize, info.dims[2] as usize)
            });
            let block = info.ty.block_elems();
            let Some(row_bytes) = (info.dims[0] as usize)
                .checked_div(block)
                .and_then(|n| n.checked_mul(info.ty.block_bytes()))
            else {
                return Err(HipError::Invalid(format!(
                    "{name}: {} inputs of {} overflow their row bytes",
                    info.dims[0],
                    info.ty.name()
                )));
            };
            let Some(bytes) = info
                .n_elements()
                .checked_div(block as u64)
                .and_then(|n| n.checked_mul(info.ty.block_bytes() as u64))
            else {
                return Err(HipError::Invalid(format!(
                    "{name}: {} elements of {} overflow their byte count",
                    info.n_elements(),
                    info.ty.name()
                )));
            };
            let Some(shape_bytes) = rows
                .checked_mul(copies)
                .and_then(|n| n.checked_mul(row_bytes))
            else {
                return Err(HipError::Invalid(format!(
                    "{name}: {rows} rows x {copies} copies of {} overflow their byte count",
                    info.ty.name()
                )));
            };
            if shape_bytes != bytes as usize {
                continue;
            }
            per_layer[il].push((name.to_owned(), cols, rows, copies, info.ty, bytes));
        }
        let mut used = 64u64 << 20;
        let mut layers = 0;
        let mut held = Vec::new();
        let (mut max_cols, mut max_rows) = (1usize, 1usize);
        for tensors in &per_layer {
            let need: u64 = tensors
                .iter()
                .fold(0, |n, t| n.saturating_add(allocated(t.5)));
            if need == 0 {
                // a layer with nothing to offload ends the device prefix; counting it would over-report the layers
                break;
            }
            if used.saturating_add(need) > budget {
                break;
            }
            for (name, cols, rows, copies, ty, bytes) in tensors {
                if *copies == 0 {
                    return Err(HipError::Invalid(format!(
                        "{name}: a tensor with no copies cannot be offloaded"
                    )));
                }
                let data = set
                    .tensor_data(name)
                    .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
                let mat = Mat::load(&hip, set, name, *cols, *rows, *copies)?;
                held.push(Held {
                    start: data.as_ptr() as usize,
                    len: data.len(),
                    per_copy: data.len() / copies,
                    rows: *rows,
                    cols: *cols,
                    ty: *ty,
                    mat,
                });
                max_cols = max_cols.max(*cols);
                max_rows = max_rows.max(*rows);
                used = used.saturating_add(allocated(*bytes));
            }
            layers += 1;
        }
        if layers == 0 {
            return Err(HipError::Unsupported(format!(
                "not even the first layer's matrices fit the HIP budget of {budget} bytes"
            )));
        }
        Self::finish(hip, held, used, layers, max_cols, max_rows)
    }

    /// Whether [`Self::load_tensors`] would take these matrices with `budget` bytes, without a device.
    ///
    /// # Errors
    /// As [`Self::load_tensors`], device errors aside.
    pub fn check_fit(
        set: &GgufSet,
        tensors: &[(String, usize, usize)],
        budget: u64,
    ) -> Result<(), HipError> {
        find(set, tensors, budget).map(|_| ())
    }

    /// Loads exactly the named single-copy matrices `(tensor, rows, cols)`, all of them or none (S27-R007: `nemochonk`'s dense set).
    ///
    /// # Errors
    /// [`HipError::Unsupported`] when they do not fit `budget` bytes (the message carries both figures); [`HipError::Invalid`] for an
    /// empty set or a tensor whose kind has no exact kernel; any device error.
    pub fn load_tensors(
        hip: Hip,
        set: &GgufSet,
        tensors: &[(String, usize, usize)],
        budget: u64,
    ) -> Result<Self, HipError> {
        let (need, found) = find(set, tensors, budget)?;
        let mut held = Vec::with_capacity(found.len());
        let (mut max_cols, mut max_rows) = (1usize, 1usize);
        for (name, rows, cols, ty, data) in found {
            #[cfg(test)]
            fault(Fault::LoadAlloc)?;
            let mat = Mat::load(&hip, set, name, cols, rows, 1)?;
            held.push(Held {
                start: data.as_ptr() as usize,
                len: data.len(),
                per_copy: data.len(),
                rows,
                cols,
                ty,
                mat,
            });
            max_cols = max_cols.max(cols);
            max_rows = max_rows.max(rows);
        }
        #[cfg(test)]
        fault(Fault::LoadAlloc)?;
        Self::finish(hip, held, need, 0, max_cols, max_rows)
    }

    /// The scratch buffers and the address order a loaded set needs.
    fn finish(
        hip: Hip,
        mut held: Vec<Held>,
        bytes: u64,
        layers: usize,
        max_cols: usize,
        max_rows: usize,
    ) -> Result<Self, HipError> {
        let scratch = Scratch {
            x: f32_buffer(&hip, max_cols * BATCH_MAX)?,
            x_host: hip.buffer_host_uninit(max_cols * BATCH_MAX * 4)?,
            q8d: hip.alloc(max_cols.div_ceil(32) * 2 * BATCH_MAX)?,
            q8s: hip.alloc(max_cols.div_ceil(32) * 32 * BATCH_MAX)?,
            hidden: f32_buffer(&hip, max_rows)?,
            out: hip.buffer_host_uninit(max_rows * 4)?,
        };
        held.sort_by_key(|h| h.start);
        Ok(Self {
            hip,
            held,
            scratch: Mutex::new(scratch),
            bytes,
            layers,
            counters: Counters::default(),
            groups_run: AtomicU64::new(0),
            batches_run: AtomicU64::new(0),
            ffns_run: AtomicU64::new(0),
            experts: None,
            dense_failed: AtomicBool::new(false),
        })
    }

    /// The leading layers whose matrices are on the device.
    #[must_use]
    pub fn layers(&self) -> usize {
        self.layers
    }

    /// Matrices held (tensors, counting a fused stack once).
    #[must_use]
    pub fn matrices(&self) -> usize {
        self.held.len()
    }

    /// Device bytes the load counts: every weight tensor as the driver allocates it, and a fixed allowance for the scratch buffers.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Products the device has computed.
    #[must_use]
    pub fn calls(&self) -> u64 {
        self.counters.stats().products
    }

    /// Submissions that carried a group of products.
    #[must_use]
    pub fn groups_run(&self) -> u64 {
        self.groups_run.load(Ordering::Relaxed)
    }

    /// FFNs done in one submission.
    #[must_use]
    pub fn ffns_run(&self) -> u64 {
        self.ffns_run.load(Ordering::Relaxed)
    }

    /// Submissions that carried several activations.
    #[must_use]
    pub fn batches_run(&self) -> u64 {
        self.batches_run.load(Ordering::Relaxed)
    }

    /// Keeps up to `budget` bytes of routed experts on the device (S27-R018), scratch included, and `reserve` bytes of the
    /// device memory free. The slots are allocated at the first token.
    ///
    /// # Errors
    /// A device allocation error.
    pub fn with_expert_store(mut self, budget: u64, reserve: u64) -> Result<Self, HipError> {
        if budget > 0 {
            self.experts = Some(Mutex::new(Store {
                budget,
                reserve,
                most: SLOTS_MAX,
                slots: None,
                profile_done: false,
            }));
            self.counters.set_store(StoreState::On);
        }
        Ok(self)
    }

    /// The store holds `experts` at most, all that the file has. `auto`: its size was not asked for, so an allocation that finds
    /// no memory is one to try again ([`StoreState::Dropped`]).
    #[must_use]
    pub fn with_expert_limit(mut self, experts: u64, auto: bool) -> Self {
        if let Some(store) = self.experts.as_mut() {
            store.get_mut().unwrap_or_else(PoisonError::into_inner).most = experts.min(SLOTS_MAX);
        }
        if auto {
            self.counters.set_store_auto();
        }
        self
    }

    /// Allocates the store now and warms it from `uploads`, once, in ranking order until the store is full.
    /// A later guard rebuild starts empty, as S27-R025 specifies; no GGUF references are retained by the store.
    ///
    /// # Errors
    /// No configured store, a second profile load, an allocation/upload failure, or mismatched stack geometry.
    pub fn with_expert_profile(mut self, uploads: &[ProfileUpload<'_>]) -> Result<Self, HipError> {
        self.load_expert_profile(uploads)?;
        Ok(self)
    }

    /// [`Self::with_expert_profile`] for a caller that goes on after an error: the store is then as before the call, and
    /// starts cold.
    ///
    /// # Errors
    /// As [`Self::with_expert_profile`].
    pub fn load_expert_profile(&mut self, uploads: &[ProfileUpload<'_>]) -> Result<(), HipError> {
        validate_profile_uploads(uploads).map_err(HipError::Invalid)?;
        if uploads.iter().any(|upload| {
            !EXPERT_KINDS.contains(&upload.up.ty) || !EXPERT_KINDS.contains(&upload.down.ty)
        }) {
            return Err(HipError::Unsupported(
                "the expert profile has a stack kind this HIP store cannot execute".into(),
            ));
        }
        let hip = &self.hip;
        let counters = &self.counters;
        let Some(store) = self.experts.as_mut() else {
            return Err(HipError::Unsupported(
                "an expert profile needs device.expert_cache_mib".into(),
            ));
        };
        let store = store.get_mut().unwrap_or_else(PoisonError::into_inner);
        if store.profile_done || store.slots.is_some() {
            return Err(HipError::Invalid(
                "an expert profile is already loaded".into(),
            ));
        }
        let Some(first) = uploads.first() else {
            store.profile_done = true;
            return Ok(());
        };
        let (budget, reserve, most) = (store.budget, store.reserve, store.most);
        let slots = Slots::new(hip, first.up, first.down, budget, reserve, most)
            .map_err(|e| HipError::Unsupported(e.why))?;
        counters.allocated("HIP", &slots.size);
        store.slots = Some(slots);
        let result = (|| {
            let Some(s) = store.slots.as_mut() else {
                return Err(HipError::Invalid(
                    "the expert store lost its allocation".into(),
                ));
            };
            for upload in uploads {
                let Some((slot, fresh)) = s.store.preload(upload.key, upload.count) else {
                    break;
                };
                if fresh {
                    s.copy_newcomers(hip, upload.up, upload.down, &[(slot, upload.key.1)])?;
                    counters.admitted(1, s.size.per_expert);
                }
            }
            counters.resident(s.store.len());
            Ok(())
        })();
        if let Err(e) = result {
            let _ = hip.sync();
            store.slots = None;
            counters.freed();
            counters.failed("a launch of routed experts", &e);
            return Err(e);
        }
        store.profile_done = true;
        Ok(())
    }

    /// What the expert store took of the device; `None` while it holds no memory.
    #[must_use]
    pub fn expert_store_size(&self) -> Option<StoreSize> {
        let store = self
            .experts
            .as_ref()?
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        store.slots.as_ref().map(|s| s.size)
    }

    /// Routed experts resident on the device.
    #[must_use]
    pub fn experts_held_count(&self) -> usize {
        self.counters.stats().experts_resident as usize
    }

    /// Routed experts the device has computed.
    #[must_use]
    pub fn expert_products(&self) -> u64 {
        self.counters.stats().expert_hits
    }

    /// Device calls that failed (what they were for ran on the CPU instead).
    #[must_use]
    pub fn failed_calls(&self) -> u64 {
        self.counters.stats().failed_calls
    }

    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        &self.hip
    }
}

impl HipOffload {
    /// The held matrix (and copy) stored at `data`, if this is one.
    fn find(&self, data: &[u8], ty: GgmlType, rows: usize, cols: usize) -> Option<(&Held, usize)> {
        let addr = data.as_ptr() as usize;
        let i = self.held.partition_point(|h| h.start <= addr);
        let h = &self.held[i.checked_sub(1)?];
        let off = addr - h.start;
        (off < h.len
            && off.is_multiple_of(h.per_copy)
            && data.len() == h.per_copy
            && (h.ty, h.rows, h.cols) == (ty, rows, cols))
            .then(|| (h, off / h.per_copy))
    }

    /// Puts the activations in `x` where the products of `mats` read them. Nothing of an earlier call is still queued: every
    /// call ends by waiting for the stream.
    fn set_input(&self, s: &Scratch, mats: &[(&Held, usize)], x: &[f32]) -> Result<(), HipError> {
        let q8 = |(h, _): &(&Held, usize)| h.mat.wants_q8_0();
        if !mats.iter().all(q8) {
            self.hip.upload_f32(&s.x, x)?;
        }
        if mats.iter().any(q8) {
            let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            s.x_host.write_host(&bytes)?;
            self.hip.quantize_q8_0(&s.x_host, &s.q8d, &s.q8s, x.len())?;
        }
        Ok(())
    }

    /// The result `r` of a dense call, after waiting for what a failed one left queued: the next call writes the same buffers.
    fn settled<T>(&self, r: Result<T, HipError>) -> Result<T, HipError> {
        if r.is_err() {
            // first, so that an expert call running beside this one sees it as early as it can
            self.dense_failed.store(true, Ordering::Release);
            let _ = self.hip.sync();
        }
        r
    }

    /// Queues the product of `m` with the `n` activations in place (`x` as floats, or the quantised ones), into `y`.
    fn product(
        &self,
        s: &Scratch,
        m: &(&Held, usize),
        x: &Buffer,
        y: &Buffer,
        n: usize,
    ) -> Result<(), HipError> {
        let q8 = Some((&s.q8d, &s.q8s));
        if n == 1 {
            m.0.mat.matvec(&self.hip, Some(m.1), x, q8, y)?;
        } else {
            m.0.mat.matvec_rows(&self.hip, None, x, q8, y, n)?;
        }
        #[cfg(test)]
        fault(Fault::Launch)?;
        Ok(())
    }

    /// The first `n` output values, after waiting for the stream.
    fn read(&self, s: &Scratch, n: usize) -> Result<Vec<f32>, HipError> {
        #[cfg(test)]
        fault(Fault::Readback)?;
        self.hip.read_pinned(&s.out, n)
    }

    /// The `n` activations in `x` through every matrix, straight into host memory: the result is each matrix's `n` rows, one
    /// matrix after the other.
    fn run_group(
        &self,
        s: &mut Scratch,
        found: &[(&Held, usize)],
        x: &[f32],
        n: usize,
    ) -> Result<Vec<f32>, HipError> {
        let total = found.iter().map(|(h, _)| h.rows).sum::<usize>() * n;
        // grown at first need: a batch is up to `BATCH_MAX` times a single product's output
        if total * 4 > s.out.bytes() {
            s.out = self.hip.buffer_host_uninit(total * 4)?;
        }
        self.set_input(s, found, x)?;
        let mut at = 0;
        for m in found {
            let y = s.out.host_part(at, m.0.rows * n)?;
            self.product(s, m, &s.x, &y, n)?;
            at += m.0.rows * n;
        }
        self.read(s, at)
    }

    /// The `up` product of the `n` activations in `x`, the activation on the device, and the `down` product into host memory.
    #[allow(clippy::too_many_arguments)]
    fn run_ffn(
        &self,
        s: &mut Scratch,
        up: (&Held, usize),
        down: (&Held, usize),
        x: &[f32],
        n: usize,
        inv: f32,
        clamp: f32,
    ) -> Result<Vec<f32>, HipError> {
        let (hidden, total) = (up.0.rows * n, down.0.rows * n);
        if hidden * 4 > s.hidden.bytes() {
            s.hidden = f32_buffer(&self.hip, hidden)?;
        }
        if total * 4 > s.out.bytes() {
            s.out = self.hip.buffer_host_uninit(total * 4)?;
        }
        self.set_input(s, &[up], x)?;
        self.product(s, &up, &s.x, &s.hidden, n)?;
        self.hip.relu_sq_clamped(&s.hidden, hidden, inv, clamp)?;
        if down.0.mat.wants_q8_0() {
            self.hip.quantize_q8_0(&s.hidden, &s.q8d, &s.q8s, hidden)?;
        }
        let y = s.out.host_part(0, total)?;
        self.product(s, &down, &s.hidden, &y, n)?;
        self.read(s, total)
    }
}

impl HipOffload {
    /// Leaves the store fit for the next call after an error on the stream: nothing queued is still running, and nothing is
    /// resident, because the uploads are only queued and one that failed may show at any later step.
    fn empty_store(&self, store: &mut ExpertStore) {
        store.clear();
        match self.idle() {
            Ok(()) => self.counters.resident(0),
            Err(e) => self.counters.unsettled(&e),
        }
    }

    /// Waits for everything queued.
    fn idle(&self) -> Result<(), HipError> {
        #[cfg(test)]
        fault(Fault::Settle)?;
        self.hip.sync()
    }

    /// Gives the slots back to the card. The uploads are only queued: nothing may still write to the slots when they are freed.
    fn release(&self, store: &mut Store) {
        if let Err(e) = self.idle() {
            self.counters.unsettled(&e);
            return;
        }
        store.slots = None;
        self.counters.freed();
    }

    /// The store, when no call is running. One whose last call panicked is emptied first: what that call left is not known.
    fn idle_store(&self) -> Option<MutexGuard<'_, Store>> {
        let lock = self.experts.as_ref()?;
        match lock.try_lock() {
            Ok(store) => Some(store),
            Err(TryLockError::WouldBlock) => None,
            Err(TryLockError::Poisoned(e)) => {
                let mut store = e.into_inner();
                self.release(&mut store);
                lock.clear_poison();
                Some(store)
            }
        }
    }

    /// [`Self::empty_store`] for a failed call of the store itself, which is counted.
    fn expert_failure(&self, store: &mut ExpertStore, e: &HipError) {
        self.empty_store(store);
        self.counters.failed("a launch of routed experts", e);
    }

    fn run_experts(
        &self,
        store: &mut Store,
        job: &Experts<'_>,
        rest: &mut dyn FnMut(&[bool]),
    ) -> Option<ExpertRuns> {
        let Store {
            budget,
            reserve,
            most,
            slots,
            ..
        } = store;
        // a quantised product reads its activation in blocks of 32 values
        let fits = |s: &Stack<'_>| {
            s.n > 0
                && s.data.len().is_multiple_of(s.n)
                && (s.ty == GgmlType::F32 || s.cols.is_multiple_of(32))
        };
        let kind = |t: GgmlType| EXPERT_KINDS.contains(&t);
        let (up, down) = (&job.up, &job.down);
        if self.counters.store() != StoreState::On
            || !(fits(up) && fits(down) && kind(up.ty) && kind(down.ty))
            || up.rows != down.cols
            || job.ids.len() > EXPERTS_MAX
            || job.ids.iter().any(|&e| e >= up.n.min(down.n))
            || job.token.len() != job.ids.len()
            || !job.x.len().is_multiple_of(up.cols)
            || job.token.iter().any(|&t| t >= job.x.len() / up.cols)
        {
            return None;
        }
        if slots.is_none() {
            match Slots::new(&self.hip, job.up, job.down, *budget, *reserve, *most) {
                Ok(s) => {
                    self.counters.allocated("HIP", &s.size);
                    *slots = Some(s);
                }
                Err(e) => {
                    self.counters.no_store(&e);
                    return None;
                }
            }
        }
        let s = slots.as_mut()?;
        if s.shape != (up.ty, down.ty, up.rows, up.cols) {
            return None;
        }
        if self.dense_failed.swap(false, Ordering::Acquire) {
            self.empty_store(&mut s.store);
        }
        let Admitted {
            slots: ids,
            held,
            fresh,
        } = s.store.admit(job);
        if let Err(e) = s.copy_newcomers(&self.hip, job.up, job.down, &fresh) {
            self.expert_failure(&mut s.store, &e);
            return None;
        }
        self.counters.admitted(fresh.len(), s.size.per_expert);
        self.counters.resident(s.store.len());
        let items = (0..held.len()).filter(|&i| held[i]);
        let mut rows: Vec<(usize, usize)> = ids.into_iter().zip(items).collect();
        let mxfp4 = (up.ty, down.ty) == (GgmlType::Mxfp4, GgmlType::Mxfp4);
        // the tokens of a chunk share experts: neighbours in one slot are read together
        if mxfp4 && job.x.len() > up.cols {
            rows.sort_unstable();
        }
        let n = rows.len() * down.rows;
        let launched = if rows.is_empty() {
            Ok(())
        } else {
            // the read-back is queued now: what the other threads queue on the stream meanwhile is not waited for
            s.launch(&self.hip, job, &rows, mxfp4)
                .and_then(|()| self.hip.queue_download_pinned(&s.y, n, &s.pinned, &s.done))
        };
        rest(&held);
        let out = launched.and_then(|()| {
            let mut out = vec![0f32; job.ids.len() * down.rows];
            if n > 0 {
                #[cfg(test)]
                fault(Fault::ExpertReadback)?;
                let results = self.hip.wait_download(&s.pinned, n, &s.done)?;
                for (&(_, item), r) in rows.iter().zip(results.chunks(down.rows)) {
                    out[item * down.rows..][..down.rows].copy_from_slice(r);
                }
            }
            Ok(out)
        });
        let dense_failed = self.dense_failed.swap(false, Ordering::Acquire);
        let out = match out {
            Ok(_) if dense_failed => {
                // counted as the dense call it was
                self.empty_store(&mut s.store);
                None
            }
            Ok(out) => Some(out),
            Err(e) => {
                self.expert_failure(&mut s.store, &e);
                None
            }
        };
        Some((held, out))
    }
}

impl MatvecOffload for HipOffload {
    fn stats(&self) -> OffloadStats {
        self.counters.stats()
    }

    fn store_state(&self) -> StoreState {
        self.counters.store()
    }

    fn card_free(&self) -> Option<u64> {
        self.hip.free_bytes_now().ok().map(|free| free as u64)
    }

    fn store_memory(&self) -> Option<StoreMemory> {
        self.counters.store_memory()
    }

    fn store_failures(&self) -> u32 {
        self.counters.store_failures()
    }

    fn drop_store(&self) -> bool {
        let Some(mut store) = self.idle_store() else {
            return false;
        };
        let dropped = self
            .counters
            .turn_store(StoreState::On, StoreState::Dropped);
        if dropped {
            self.release(&mut store);
        }
        // not when the device could not be waited for: the memory is still taken then
        dropped && self.counters.store() == StoreState::Dropped
    }

    fn rebuild_store(&self) -> bool {
        // the lock keeps the state still
        let Some(_store) = self.idle_store() else {
            return false;
        };
        self.counters
            .turn_store(StoreState::Dropped, StoreState::On)
    }

    fn experts(&self, job: &Experts<'_>, rest: &mut dyn FnMut(&[bool])) -> Option<ExpertRuns> {
        // never wait: the caller holds this across CPU work that shares the rayon pool with other requests
        let store = self.experts.as_ref()?.try_lock();
        let runs = store
            .ok()
            .and_then(|mut store| self.run_experts(&mut store, job, rest));
        self.counters.experts(job.ids.len(), runs.as_ref());
        runs
    }

    fn ffn(
        &self,
        up: Stored<'_>,
        down: Stored<'_>,
        x: &[f32],
        inv: f32,
        clamp: f32,
        out: &mut [f32],
    ) -> bool {
        let n = x.len() / up.cols.max(1);
        if n == 0
            || n > BATCH_MAX
            || n * up.cols != x.len()
            || up.rows != down.cols
            || out.len() != n * down.rows
        {
            return false;
        }
        let held = |m: Stored<'_>| {
            self.find(m.data, m.ty, m.rows, m.cols)
                .filter(|(h, copy)| *copy == 0 && h.len == h.per_copy)
        };
        let (Some(u), Some(d)) = (held(up), held(down)) else {
            return false;
        };
        let mut s = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        // the quantisation buffers hold `BATCH_MAX` of the widest input; a wider hidden layer runs in two submissions
        if down.cols.div_ceil(32) * 32 * n > s.q8s.bytes() {
            return false;
        }
        let span = strata_engine::prof::span(strata_engine::prof::Phase::Device);
        let done = self.settled(self.run_ffn(&mut s, u, d, x, n, inv, clamp));
        drop(span);
        match done {
            Ok(y) => {
                out.copy_from_slice(&y);
                self.counters.products(2);
                self.ffns_run.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(e) => {
                self.counters.failed("an FFN", &e);
                false
            }
        }
    }

    fn matvec_group(&self, jobs: &mut [Job<'_>], x: &[f32]) -> bool {
        let Some(cols) = jobs.first().map(|j| j.cols) else {
            return false;
        };
        let n = x.len() / cols.max(1);
        if jobs.len() > GROUP_MAX || n == 0 || n > BATCH_MAX || n * cols != x.len() {
            return false;
        }
        let Some(found) = jobs
            .iter()
            .map(|j| {
                (j.cols == cols && j.out.len() == n * j.rows)
                    .then(|| self.find(j.data, j.ty, j.rows, j.cols))
                    .flatten()
                    // a batch reads one stored matrix, not a copy of a fused stack
                    .filter(|(_, copy)| n == 1 || *copy == 0)
                    .filter(|(h, _)| n == 1 || h.len == h.per_copy)
            })
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let mut s = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let span = strata_engine::prof::span(strata_engine::prof::Phase::Device);
        let done = self.settled(self.run_group(&mut s, &found, x, n));
        drop(span);
        let count = jobs.len() as u64;
        match done {
            Ok(y) => {
                let mut at = 0;
                for j in jobs {
                    let len = j.out.len();
                    j.out.copy_from_slice(&y[at..at + len]);
                    at += len;
                }
                self.counters.products(count);
                self.groups_run.fetch_add(1, Ordering::Relaxed);
                if n > 1 {
                    self.batches_run.fetch_add(1, Ordering::Relaxed);
                }
                true
            }
            Err(e) => {
                self.counters.failed("a group of products", &e);
                false
            }
        }
    }

    fn matvec(
        &self,
        data: &[u8],
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        let Some((h, copy)) = self.find(data, ty, rows, cols) else {
            return false;
        };
        let mut s = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        let span = strata_engine::prof::span(strata_engine::prof::Phase::Device);
        let done = self.settled(self.run_group(&mut s, &[(h, copy)], x, 1));
        drop(span);
        match done {
            Ok(y) => {
                out.copy_from_slice(&y);
                self.counters.products(1);
                true
            }
            // a device failure leaves the CPU to compute the product (same bits), but the caller must be able to see
            // that the device path stopped: a silent fallback turns a device run into a slow CPU run
            Err(e) => {
                self.counters.failed("a product", &e);
                false
            }
        }
    }
}

/// The CPU engine a [`HipDeepseek4x`] runs.
enum Cpu<'a> {
    V4(Box<Deepseek4<'a>>),
    V41(Box<Deepseek41<'a>>),
}

/// `deepseek4` or `deepseek41` with the matrices of its leading layers on the device (spec S24, ADR 0025): the CPU engine runs
/// unchanged, and every product of a registered matrix is computed by the device through [`HipOffload`]. The files are far larger than
/// video memory, so the device holds only the first layers; the rest, the stateful core and the batched prefill stay on the CPU.
pub struct HipDeepseek4x<'a> {
    cpu: Cpu<'a>,
    state: SeqState,
    // field order: unregister before the offload (and the mapping the caller owns) can go away
    _registration: Registration,
    offload: Arc<HipOffload>,
    pos: usize,
    context: usize,
}

impl<'a> HipDeepseek4x<'a> {
    /// Loads the CPU engine and the leading layers' matrices that fit `budget` bytes onto the device.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a file the CPU engine refuses, an architecture that is not `deepseek4` or `deepseek41`, or a zero
    /// context; [`HipError::Unsupported`] when not even the first layer fits `budget`; any device error.
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize, budget: u64) -> Result<Self, HipError> {
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        let arch = Arch::from_gguf(set).map_err(|e| HipError::Invalid(e.to_string()))?;
        let (cpu, n_layer, o_lora, o_groups) = match arch {
            Arch::Deepseek4 => {
                let mut m = Deepseek4::load(set).map_err(model_error)?;
                let scaling = hip.resolve_rope(&m.rope_scaling())?;
                m.set_rope_scaling(scaling).map_err(model_error)?;
                let hp = m.hp.clone();
                (Cpu::V4(Box::new(m)), hp.n_layer, hp.o_lora, hp.o_groups)
            }
            Arch::Deepseek41 => {
                let mut m = Deepseek41::load(set).map_err(model_error)?;
                let scaling = hip.resolve_rope(&m.rope_scaling())?;
                m.set_rope_scaling(scaling).map_err(model_error)?;
                let hp = m.hp.clone();
                (Cpu::V41(Box::new(m)), hp.n_layer, hp.o_lora, hp.o_groups)
            }
            other => {
                return Err(HipError::Invalid(format!(
                    "{} is not a deepseek4 or deepseek41 model",
                    other.name()
                )));
            }
        };
        let kv = hip.kv_format();
        let offload = Arc::new(HipOffload::load(hip, set, budget, n_layer, &|name| {
            name.ends_with(".attn_output_a.weight")
                .then_some((o_lora, o_groups))
        })?);
        let state = match &cpu {
            Cpu::V4(m) => m.new_state_with(kv),
            Cpu::V41(m) => m.new_state_with(kv),
        };
        let registration = register(offload.clone());
        Ok(Self {
            cpu,
            state,
            _registration: registration,
            offload,
            pos: 0,
            context,
        })
    }

    /// The offload (matrices, bytes, products computed).
    #[must_use]
    pub fn offload(&self) -> &HipOffload {
        &self.offload
    }

    /// The layers whose matrices are on the device.
    #[must_use]
    pub fn device_layers(&self) -> usize {
        self.offload.layers()
    }

    /// The layers of the model.
    #[must_use]
    pub fn total_layers(&self) -> usize {
        match &self.cpu {
            Cpu::V4(m) => m.hp.n_layer,
            Cpu::V41(m) => m.hp.n_layer,
        }
    }

    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        self.offload.hip()
    }

    /// Tokens consumed so far.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        let kv = self.offload.hip().kv_format();
        self.state = match &self.cpu {
            Cpu::V4(m) => m.new_state_with(kv),
            Cpu::V41(m) => m.new_state_with(kv),
        };
        self.pos = 0;
    }

    fn check(&self, n: usize) -> Result<(), HipError> {
        if self.pos + n > self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        Ok(())
    }

    /// One token: the logits for the next.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary, a non-finite value or a full context.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        self.check(1)?;
        let r: Result<Vec<f32>, ModelError> = match &self.cpu {
            Cpu::V4(m) => m.forward(&mut self.state, token),
            Cpu::V41(m) => m.forward(&mut self.state, token),
        };
        let logits = r.map_err(model_error)?;
        self.pos += 1;
        Ok(logits)
    }

    /// Consumes `tokens` (the CPU engine's batched prefill: the matrices it reads are the CPU's, not the device's).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.check(tokens.len())?;
        let r: Result<Vec<f32>, ModelError> = match &self.cpu {
            Cpu::V4(m) => m.forward_batch(&mut self.state, tokens),
            Cpu::V41(m) => m.forward_batch(&mut self.state, tokens),
        };
        r.map_err(model_error)?;
        self.pos += tokens.len();
        Ok(())
    }

    /// The whole sequence as one host state, for a slot file or a saved session.
    ///
    /// # Errors
    /// Never.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        Ok(self.state.clone())
    }

    /// The architecture's slot bytes of `st`.
    #[must_use]
    pub fn encode_slot(&self, id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
        match &self.cpu {
            Cpu::V4(_) => strata_engine::slotfile::Slot::encode_deepseek4(id, ids, st, logits),
            Cpu::V41(_) => strata_engine::slotfile::Slot::encode_deepseek41(id, ids, st, logits),
        }
    }

    /// Binds decoded slot bytes to this model's state.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a slot of another shape.
    pub fn decode_slot(&self, slot: strata_engine::slotfile::Slot) -> Result<SeqState, HipError> {
        match &self.cpu {
            Cpu::V4(m) => slot.into_deepseek4(m),
            Cpu::V41(m) => slot.into_deepseek41(m),
        }
        .map_err(|e| HipError::Invalid(e.to_string()))
    }

    install_slot_state_fn!();

    kv_usage_fn! {
    /// The KV bytes held now: all on the host.
    #[must_use]
    }

    /// The rope scaling and hyperparameters are the CPU engine's; true when this is `deepseek41`.
    #[must_use]
    pub fn is_v41(&self) -> bool {
        matches!(self.cpu, Cpu::V41(_))
    }
}
