//! A device holding `Q8_0` matrices of a CPU engine on Vulkan (spec S27-R008): [`strata_engine::offload::MatvecOffload`] with the
//! CPU's bits. The activation is quantised by the CPU's own code; the device does the integer products and the float sums in the
//! CPU's order. All of the set is loaded or none of it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, TryLockError};

use strata_engine::offload::{
    BATCH_MAX, Counters, ExpertRuns, Experts, Job, MatvecOffload, OffloadStats, StoreMemory,
    StoreState, Stored,
};
use strata_engine::prof::{self, Phase};
use strata_engine::residency::{ProfileUpload, StoreSize};
use strata_gguf::vecdot::quantize_q8_0;
use strata_gguf::{GgmlType, GgufSet, f16_to_f32};

use crate::experts::Store;
#[cfg(test)]
use crate::fault;
#[cfg(test)]
use strata_testkit::faults::Fault;

use crate::{
    Bind, Buffer, HostBuffer, Pending, Pipeline, Recorder, Signal, VkError, Vulkan, shader,
};

/// Bytes of a stored `Q8_0` block: an f16 scale and 32 int8 values.
const BLOCK: usize = 34;
/// Words of a repacked block: the scale as f32 bits and the 32 int8 values.
const PACKED_WORDS: usize = 9;
/// Rows per workgroup of `matvec_q8_0_exact` and `matvec_q8_0_exact4`.
const LOCAL: usize = 64;
/// Activations one invocation of `matvec_q8_0_exact4` takes.
const TOGETHER: usize = 4;
/// Matrices one grouped submission takes.
const GROUP_MAX: usize = 8;
/// The card's memory one command buffer takes, about (measured on RADV).
pub(crate) const RECORDER: u64 = 96 << 10;

struct Held {
    start: usize,
    len: usize,
    rows: usize,
    cols: usize,
    weights: Buffer,
    /// The product's whole command buffer (input copies, dispatch, read-back), recorded at the load and submitted per call;
    /// `None` once a group or an FFN has taken its place.
    rec: Option<Recorder>,
}

/// The per-product buffers. Field order: every buffer goes before the device.
struct Device {
    pipeline: Pipeline,
    /// The product of [`TOGETHER`] activations from one read of the weights.
    together: Pipeline,
    /// The activation and quantisation between the two matrices of an FFN; `None` without double precision in shaders.
    act: Option<Pipeline>,
    /// Command buffers of the FFNs seen with one activation, by their matrices' indices and the activation's two constants.
    ///
    /// A command buffer holds some of the card's memory (about 96 KiB on RADV), so the ones for several activations are not kept
    /// (one for every prompt length came to hundreds of MiB), and one kept here takes the place of its matrices' own.
    ffns: HashMap<(usize, usize, u32, u32), Recorder>,
    held: Vec<Held>,
    /// The quantised activations and their block scales, written by the CPU into the card's memory (host memory without
    /// resizable BAR); an FFN's activation writes its hidden ones here too.
    x_dev: HostBuffer,
    d_dev: HostBuffer,
    /// An FFN's hidden values.
    y_dev: Buffer,
    y_host: HostBuffer,
    /// Command buffers of the groups seen with one activation, by their matrices' indices.
    groups: HashMap<Vec<usize>, Recorder>,
    /// The last command buffer that is not kept; freed once the next one has been submitted.
    once: Option<Recorder>,
    /// Bytes of the output buffer.
    y_bytes: u64,
    /// Set at the end of every command buffer here; the submission that set it last.
    done: Signal,
    last: Option<Pending>,
    vk: Vulkan,
}

impl Drop for Device {
    fn drop(&mut self) {
        // the buffers go right after this: nothing may still use them
        if let Some(p) = self.last.take() {
            let _ = self.vk.wait(p);
        }
    }
}

// SAFETY: the Vulkan handles are only reached through the `Mutex` around this struct, so one thread at a time uses the device,
// queue and command pool (the external synchronisation Vulkan asks for), and nothing hands a handle out.
#[allow(unsafe_code)]
unsafe impl Send for Device {}

/// The dense `Q8_0` matrices of a CPU engine, on the device.
pub struct VkOffload {
    device: Mutex<Device>,
    name: String,
    matrices: usize,
    bytes: u64,
    counters: Counters,
    groups_run: AtomicU64,
    batches_run: AtomicU64,
    experts: Option<Mutex<Store>>,
    ffns_run: AtomicU64,
}

/// The stored blocks of a matrix as the shader reads them.
fn repack(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / BLOCK * PACKED_WORDS * 4);
    for block in data.as_chunks::<BLOCK>().0 {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        out.extend_from_slice(&d.to_le_bytes());
        out.extend_from_slice(&block[2..]);
    }
    out
}

impl VkOffload {
    /// Loads the named matrices `(tensor, rows, cols)` onto the device.
    ///
    /// # Errors
    /// [`VkError`] for an empty set, a tensor that is not a whole `Q8_0` matrix of that shape, a set over `budget` bytes, or any
    /// device failure (also a build without `glslc`, which has no shaders).
    pub fn load(
        set: &GgufSet,
        tensors: &[(String, usize, usize)],
        budget: u64,
    ) -> Result<Self, VkError> {
        Self::load_on(Vulkan::new()?, set, tensors, budget)
    }

    /// [`Self::load`] on the device `vk`.
    ///
    /// # Errors
    /// As [`Self::load`].
    pub fn load_on(
        vk: Vulkan,
        set: &GgufSet,
        tensors: &[(String, usize, usize)],
        budget: u64,
    ) -> Result<Self, VkError> {
        if tensors.is_empty() {
            return Err(VkError::new("no matrices to offload".into()));
        }
        let mut found = Vec::with_capacity(tensors.len());
        // the input buffers, the pipelines and the device itself, on top of what is counted below
        let mut need = 64u64 << 20;
        for (name, rows, cols) in tensors {
            let data = set
                .tensor_data(name)
                .map_err(|e| VkError::new(format!("{name}: {e}")))?;
            let q8 = set
                .tensor_info(name)
                .is_some_and(|i| i.ty == GgmlType::Q8_0);
            let blocks = rows.checked_mul(cols / 32);
            if !q8
                || *rows == 0
                || *cols == 0
                || cols % 32 != 0
                || blocks.and_then(|b| b.checked_mul(BLOCK)) != Some(data.len())
            {
                return Err(VkError::new(format!(
                    "{name}: not a {rows} x {cols} Q8_0 matrix"
                )));
            }
            need += (data.len() / BLOCK * PACKED_WORDS * 4) as u64 + RECORDER;
            found.push((name, *rows, *cols, data));
        }
        // the largest group's outputs for a whole batch, each matrix at its aligned offset
        let mut widest: Vec<u64> = found.iter().map(|f| f.1 as u64 * 4).collect();
        widest.sort_unstable_by(|a, b| b.cmp(a));
        let y_bytes: u64 = widest
            .iter()
            .take(GROUP_MAX)
            .map(|&b| (b * BATCH_MAX as u64).next_multiple_of(256))
            .sum();
        // an FFN's hidden values are the input of its second matrix
        let max_cols = found.iter().map(|f| f.2).max().unwrap_or(32);
        let hidden_bytes = (max_cols * 4 * BATCH_MAX) as u64;
        need += hidden_bytes;
        if vk.host_buffers_on_card().1 {
            need += y_bytes;
        }
        if need > budget {
            return Err(VkError::new(format!(
                "the dense matrices need {} MiB of device memory and {} MiB are available",
                need.div_ceil(1 << 20),
                budget >> 20
            )));
        }
        let code = shader("matvec_q8_0_exact")
            .ok_or_else(|| VkError::new("built without shaders (no glslc)".into()))?;
        let name = vk.name();
        let pipeline = vk.pipeline(code, 4, 8, None)?;
        let code = shader("matvec_q8_0_exact4")
            .ok_or_else(|| VkError::new("built without shaders (no glslc)".into()))?;
        let together = vk.pipeline(code, 4, 12, None)?;
        let act = if vk.float64() {
            let code = shader("expert_act_q8")
                .ok_or_else(|| VkError::new("built without shaders (no glslc)".into()))?;
            Some(vk.pipeline(code, 3, 12, None)?)
        } else {
            None
        };
        let mut held = Vec::with_capacity(found.len());
        for (tensor, rows, cols, data) in found {
            #[cfg(test)]
            fault(Fault::LoadAlloc)?;
            let packed = repack(data);
            let weights = vk.buffer(packed.len() as u64)?;
            vk.upload(&weights, &packed)
                .map_err(|e| VkError::new(format!("{tensor}: {e}")))?;
            held.push(Held {
                start: data.as_ptr() as usize,
                len: data.len(),
                rows,
                cols,
                weights,
                rec: None,
            });
        }
        #[cfg(test)]
        fault(Fault::LoadAlloc)?;
        held.sort_by_key(|h| h.start);
        let matrices = held.len();
        let x_bytes = (max_cols * BATCH_MAX) as u64;
        let d_bytes = (max_cols / 32 * 4 * BATCH_MAX) as u64;
        let mut device = Device {
            x_dev: vk.device_buffer_mapped(x_bytes)?,
            d_dev: vk.device_buffer_mapped(d_bytes)?,
            y_dev: vk.buffer(hidden_bytes)?,
            y_host: vk.host_readback_mapped(y_bytes)?,
            pipeline,
            together,
            act,
            ffns: HashMap::new(),
            held,
            groups: HashMap::new(),
            once: None,
            y_bytes,
            done: vk.new_signal()?,
            last: None,
            vk,
        };
        for i in 0..device.held.len() {
            let rec = device.record(&[i], 1)?;
            device.held[i].rec = Some(rec);
        }
        Ok(Self {
            device: Mutex::new(device),
            name,
            matrices,
            bytes: need,
            counters: Counters::default(),
            groups_run: AtomicU64::new(0),
            batches_run: AtomicU64::new(0),
            experts: None,
            ffns_run: AtomicU64::new(0),
        })
    }

    /// Keeps up to `budget` bytes of routed experts on the device (S27-R019), scratch included, and `reserve` bytes of the
    /// device memory free; a `budget` of zero keeps none. After an error the matrices are still held and there is no store.
    ///
    /// # Errors
    /// [`VkError`] when the device cannot run the store (no double precision) or the second device cannot be opened.
    pub fn add_expert_store(&mut self, budget: u64, reserve: u64) -> Result<(), VkError> {
        if budget == 0 {
            return Ok(());
        }
        // the store opens a second device on the same card
        let device = self
            .device
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        if !device.vk.float64() {
            return Err(VkError::new(
                "the expert store needs double precision in shaders".into(),
            ));
        }
        self.experts = Some(Mutex::new(Store::new(budget, reserve)?));
        self.counters.set_store(StoreState::On);
        Ok(())
    }

    /// The store holds `experts` at most, all that the file has. `auto`: its size was not asked for, so an allocation that finds
    /// no memory is one to try again ([`StoreState::Dropped`]).
    pub fn limit_expert_store(&mut self, experts: u64, auto: bool) {
        if let Some(store) = self.experts.as_mut() {
            store.get_mut().unwrap_or_else(PoisonError::into_inner).most = experts;
        }
        if auto {
            self.counters.set_store_auto();
        }
    }

    /// Allocates the store now and warms it from `uploads`, once, in ranking order until the store is full.
    /// A later guard rebuild starts empty, as S27-R025 specifies; no GGUF references are retained by the store.
    ///
    /// # Errors
    /// No configured store, a second profile load, an allocation/upload failure, or mismatched stack geometry.
    pub fn with_expert_profile(&mut self, uploads: &[ProfileUpload<'_>]) -> Result<(), VkError> {
        let counters = &self.counters;
        let Some(store) = self.experts.as_mut() else {
            return Err(VkError::new(
                "an expert profile needs device.expert_cache_mib".into(),
            ));
        };
        store
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .preload(uploads, counters)
    }

    /// What the expert store took of the device; `None` while it holds no memory.
    #[must_use]
    pub fn expert_store_size(&self) -> Option<StoreSize> {
        self.experts
            .as_ref()?
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .size()
    }

    /// Routed experts resident on the device.
    #[must_use]
    pub fn experts_held_count(&self) -> usize {
        usize::try_from(self.counters.stats().experts_resident).unwrap_or(usize::MAX)
    }

    /// Routed experts the device has computed.
    #[must_use]
    pub fn expert_products(&self) -> u64 {
        self.counters.stats().expert_hits
    }

    /// The device's name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// Matrices held.
    #[must_use]
    pub fn matrices(&self) -> usize {
        self.matrices
    }

    /// Device bytes the load counts: the weights, an FFN's hidden values (and the outputs, where host buffers are
    /// the card's memory), a command buffer a matrix and a fixed allowance for the rest.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Products the device has computed.
    #[must_use]
    pub fn calls(&self) -> u64 {
        self.counters.stats().products
    }

    /// FFNs that ran as one submission.
    #[must_use]
    pub fn ffns_run(&self) -> u64 {
        self.ffns_run.load(Ordering::Relaxed)
    }

    /// Submissions that carried a group of products.
    #[must_use]
    pub fn groups_run(&self) -> u64 {
        self.groups_run.load(Ordering::Relaxed)
    }

    /// Submissions that carried several activations.
    #[must_use]
    pub fn batches_run(&self) -> u64 {
        self.batches_run.load(Ordering::Relaxed)
    }

    /// Device calls that failed (the CPU ran what they were for).
    #[must_use]
    pub fn failed_calls(&self) -> u64 {
        self.counters.stats().failed_calls
    }
}

/// `v` as a shader's constant or a dispatch's size.
fn count(v: usize) -> Result<u32, VkError> {
    u32::try_from(v).map_err(|e| VkError::new(e.to_string()))
}

impl Device {
    /// Records the product of matrix `h` with the `n` activations in the input buffers, into `y` from byte `at` on.
    ///
    /// The first `n % TOGETHER` activations, and so a token alone, go through the pipeline for one: it starts at the first.
    /// The two dispatches write different outputs and need no barrier between them.
    fn product(
        &self,
        rec: &mut Recorder,
        h: &Held,
        n: usize,
        y: &Buffer,
        at: u64,
    ) -> Result<(), VkError> {
        let binds = [
            Bind::all(&h.weights),
            Bind::all(self.x_dev.buffer()),
            Bind::all(self.d_dev.buffer()),
            Bind::range(y, at, (n * h.rows * 4) as u64),
        ];
        let first = count(n % TOGETHER)?;
        let mut push = [0u8; 12];
        push[..4].copy_from_slice(&count(h.rows)?.to_le_bytes());
        push[4..8].copy_from_slice(&count(h.cols / 32)?.to_le_bytes());
        push[8..].copy_from_slice(&first.to_le_bytes());
        let groups = count(h.rows.div_ceil(LOCAL))?;
        if first > 0 {
            let grid = [groups, first, 1];
            self.vk
                .dispatch(rec, &self.pipeline, &binds, &push[..8], grid)?;
        }
        if n >= TOGETHER {
            let grid = [count(n / TOGETHER)?, groups, 1];
            self.vk.dispatch(rec, &self.together, &binds, &push, grid)?;
        }
        Ok(())
    }

    /// The command buffer computing the matrices `group`, which share one input length, one after the other in the output
    /// buffer (each at [`Self::offsets`]): every shape and binding is fixed, only the host buffer's bytes change per call.
    fn record(&self, group: &[usize], n: usize) -> Result<Recorder, VkError> {
        let vk = &self.vk;
        let (offsets, _) = self.offsets(group, n);
        vk.recorded(|rec| {
            for (&i, &at) in group.iter().zip(&offsets) {
                self.product(rec, &self.held[i], n, self.y_host.buffer(), at)?;
            }
            vk.signal(rec, &self.done);
            Ok(())
        })
    }

    /// The command buffer of `down * f(up * x)` over `n` activations: `up` into the output buffer, the activation and
    /// quantisation back into the input buffers, `down` into the output buffer again.
    fn record_ffn(
        &self,
        act: &Pipeline,
        (up, down, n): (usize, usize, usize),
        (inv, clamp): (f32, f32),
    ) -> Result<Recorder, VkError> {
        let vk = &self.vk;
        let (u, d) = (&self.held[up], &self.held[down]);
        let h_bytes = (n * u.rows * 4) as u64;
        let blocks = n * u.rows / 32;
        let mut push = [0u8; 12];
        push[..4].copy_from_slice(&count(blocks)?.to_le_bytes());
        push[4..8].copy_from_slice(&inv.to_le_bytes());
        push[8..].copy_from_slice(&clamp.to_le_bytes());
        vk.recorded(|rec| {
            self.product(rec, u, n, &self.y_dev, 0)?;
            vk.barrier(rec);
            vk.dispatch(
                rec,
                act,
                &[
                    Bind::range(&self.y_dev, 0, h_bytes),
                    Bind::all(self.x_dev.buffer()),
                    Bind::all(self.d_dev.buffer()),
                ],
                &push,
                [count(blocks.div_ceil(LOCAL))?, 1, 1],
            )?;
            vk.barrier(rec);
            self.product(rec, d, n, self.y_host.buffer(), 0)?;
            vk.signal(rec, &self.done);
            Ok(())
        })
    }

    /// Submits a command buffer that is not kept.
    fn submit_once(&mut self, rec: Recorder) -> Result<(), VkError> {
        let r = self.vk.submit_signalled(&rec, &self.done, &mut self.last);
        // `submit_signalled` has waited for the submission before this one, so the previous `once` is done with
        if let Some(old) = self.once.replace(rec) {
            self.vk.free_recorder(old);
        }
        r
    }

    /// Frees the matrices' own command buffers: the one about to be kept for all of them reuses that memory.
    fn release(&mut self, matrices: &[usize]) -> Result<(), VkError> {
        if let Some(p) = self.last.take() {
            self.vk.wait(p)?;
        }
        for &i in matrices {
            if let Some(rec) = self.held[i].rec.take() {
                self.vk.free_recorder(rec);
            }
        }
        Ok(())
    }

    /// As [`Self::run`] for an FFN over `n` activations.
    fn run_ffn(
        &mut self,
        key: (usize, usize, u32, u32),
        n: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), VkError> {
        let (up, down, inv, clamp) = key;
        let record = |device: &Self| {
            let Some(act) = device.act.as_ref() else {
                return Err(VkError::new("no double precision in shaders".into()));
            };
            let constants = (f32::from_bits(inv), f32::from_bits(clamp));
            device.record_ffn(act, (up, down, n), constants)
        };
        self.set_input(x)?;
        if n > 1 {
            let rec = record(self)?;
            self.submit_once(rec)?;
        } else {
            if !self.ffns.contains_key(&key) {
                self.release(&[up, down])?;
                let rec = record(self)?;
                self.ffns.insert(key, rec);
            }
            self.vk
                .submit_signalled(&self.ffns[&key], &self.done, &mut self.last)?;
        }
        #[cfg(test)]
        fault(Fault::Readback)?;
        self.read_output(0, out)
    }

    /// Where each matrix of a group writes, and the bytes they span (offsets are multiples of 256, which every device accepts).
    fn offsets(&self, group: &[usize], n: usize) -> (Vec<u64>, u64) {
        let mut at = 0u64;
        let offsets = group
            .iter()
            .map(|&i| {
                let start = at;
                at += ((n * self.held[i].rows * 4) as u64).next_multiple_of(256);
                start
            })
            .collect();
        (offsets, at)
    }

    /// The held matrix stored at `data`, if this is one.
    fn find(&self, data: &[u8], rows: usize, cols: usize) -> Option<usize> {
        let addr = data.as_ptr() as usize;
        let at = self.held.partition_point(|h| h.start < addr);
        self.held
            .get(at)
            .is_some_and(|h| {
                h.start == addr && h.len == data.len() && (h.rows, h.cols) == (rows, cols)
            })
            .then_some(at)
    }

    /// Quantises `x` as the CPU does and puts it where the command buffers read it.
    fn set_input(&mut self, x: &[f32]) -> Result<(), VkError> {
        let mut scales = vec![0f32; x.len() / 32];
        quantize_q8_0(x, &mut scales, self.x_dev.part_mut(0, x.len())?);
        let scales: Vec<u8> = scales.iter().flat_map(|d| d.to_le_bytes()).collect();
        self.d_dev.write(0, &scales)
    }

    /// The output of matrix `i` of the last submission, written at byte `at`.
    fn read_output(&self, at: u64, out: &mut [f32]) -> Result<(), VkError> {
        let at = usize::try_from(at).map_err(|e| VkError::new(e.to_string()))?;
        let raw = self.y_host.read(at, out.len() * 4)?;
        for (o, b) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
            *o = f32::from_le_bytes(*b);
        }
        Ok(())
    }

    fn run(&mut self, i: usize, x: &[f32], out: &mut [f32]) -> Result<(), VkError> {
        self.set_input(x)?;
        if let Some(rec) = &self.held[i].rec {
            self.vk.submit_signalled(rec, &self.done, &mut self.last)?;
        } else {
            // a group or an FFN took this one's place and has failed; its command buffer stays the one that is kept
            let rec = self.record(&[i], 1)?;
            self.submit_once(rec)?;
        }
        #[cfg(test)]
        fault(Fault::Readback)?;
        self.read_output(0, out)
    }

    /// As [`Self::run`] for several matrices in one submission.
    fn run_group(
        &mut self,
        group: Vec<usize>,
        x: &[f32],
        n: usize,
        jobs: &mut [Job<'_>],
    ) -> Result<(), VkError> {
        self.set_input(x)?;
        let (offsets, _) = self.offsets(&group, n);
        if n > 1 {
            let rec = self.record(&group, n)?;
            self.submit_once(rec)?;
        } else {
            if !self.groups.contains_key(&group) {
                self.release(&group)?;
                let rec = self.record(&group, n)?;
                self.groups.insert(group.clone(), rec);
            }
            self.vk
                .submit_signalled(&self.groups[&group], &self.done, &mut self.last)?;
        }
        #[cfg(test)]
        fault(Fault::Readback)?;
        for (&at, job) in offsets.iter().zip(jobs) {
            self.read_output(at, job.out)?;
        }
        Ok(())
    }
}

impl VkOffload {
    /// The store, when no call is running. One whose last call panicked is emptied first: what that call left is not known.
    fn idle_store(&self) -> Option<MutexGuard<'_, Store>> {
        let lock = self.experts.as_ref()?;
        match lock.try_lock() {
            Ok(store) => Some(store),
            Err(TryLockError::WouldBlock) => None,
            Err(TryLockError::Poisoned(e)) => {
                let mut store = e.into_inner();
                store.release(&self.counters);
                lock.clear_poison();
                Some(store)
            }
        }
    }
}

impl MatvecOffload for VkOffload {
    fn stats(&self) -> OffloadStats {
        self.counters.stats()
    }

    fn store_state(&self) -> StoreState {
        self.counters.store()
    }

    fn card_free(&self) -> Option<u64> {
        let device = self.device.lock().unwrap_or_else(PoisonError::into_inner);
        device.vk.free_bytes_now()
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
            store.release(&self.counters);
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
            .and_then(|mut store| store.run(job, rest, &self.counters));
        self.counters.experts(job.ids.len(), runs.as_ref());
        runs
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
        if ty != GgmlType::Q8_0 || x.len() != cols || out.len() != rows {
            return false;
        }
        let mut device = self.device.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(at) = device.find(data, rows, cols) else {
            return false;
        };
        let span = prof::span(Phase::Device);
        let r = device.run(at, x, out);
        drop(span);
        match r {
            Ok(()) => {
                self.counters.products(1);
                true
            }
            Err(e) => {
                self.counters.failed("a product", &e);
                false
            }
        }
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
            || !up.rows.is_multiple_of(32)
            || out.len() != n * down.rows
            || up.ty != GgmlType::Q8_0
            || down.ty != GgmlType::Q8_0
        {
            return false;
        }
        let mut device = self.device.lock().unwrap_or_else(PoisonError::into_inner);
        let (Some(u), Some(d)) = (
            device.find(up.data, up.rows, up.cols),
            device.find(down.data, down.rows, down.cols),
        ) else {
            return false;
        };
        // the hidden values and their quants have room for a batch of the widest input
        let widest = device.held.iter().map(|h| h.cols).max().unwrap_or(0);
        if device.act.is_none() || down.cols > widest {
            return false;
        }
        let span = prof::span(Phase::Device);
        let r = device.run_ffn((u, d, inv.to_bits(), clamp.to_bits()), n, x, out);
        drop(span);
        match r {
            Ok(()) => {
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
        let mut device = self.device.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(group) = jobs
            .iter()
            .map(|j| {
                (j.ty == GgmlType::Q8_0 && j.cols == cols && j.out.len() == n * j.rows)
                    .then(|| device.find(j.data, j.rows, j.cols))
                    .flatten()
            })
            .collect::<Option<Vec<usize>>>()
        else {
            return false;
        };
        if device.offsets(&group, n).1 > device.y_bytes {
            return false;
        }
        let count = group.len() as u64;
        let span = prof::span(Phase::Device);
        let r = device.run_group(group, x, n, jobs);
        drop(span);
        match r {
            Ok(()) => {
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
}

#[cfg(test)]
mod tests {
    use strata_testkit::moe_engine::with_bytes;
    use strata_testkit::require;
    use strata_testkit::vram::{MIB, q8_matrices};

    use super::*;
    use crate::shader;

    // covers S27-R019: an FFN's hidden values are no wider than the widest input, so wide outputs take no room for them
    #[test]
    fn wide_outputs_are_not_counted_as_hidden_values() {
        let Some(vk) = Vulkan::new()
            .ok()
            .filter(|_| shader("matvec_q8_0_exact").is_some())
        else {
            require::missing("vulkan", "no Vulkan device or no shaders");
            return;
        };
        let (n, rows, cols) = (8, 131_072, 32);
        let outputs = (n * rows * 4 * BATCH_MAX) as u64;
        let on_card = if vk.host_buffers_on_card().1 {
            outputs
        } else {
            0
        };
        let weights = (n * rows * cols / 32 * PACKED_WORDS * 4) as u64;
        let (bytes, list) = q8_matrices(n, rows, cols);
        with_bytes(&bytes, |set| {
            let off = VkOffload::load_on(vk, set, &list, u64::MAX).unwrap();
            let rest = off.bytes() - weights - on_card;
            assert!(rest < 72 * MIB, "{} MiB beside the weights", rest / MIB);
        });
    }
}
