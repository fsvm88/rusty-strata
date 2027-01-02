//! The routed experts `nemochonk` keeps on the card (S27-R019): MXFP4 weights in slots, chosen by
//! [`strata_engine::residency`], computed by `expert_mxfp4` → `expert_act_q8` → `expert_mxfp4` with the CPU engine's bits.
//! The store has its own Vulkan device, so a submission of it is queued while the CPU computes the other experts and does not
//! wait for the lock of the mixer's products (whether the card runs the two side by side is not known, S27-R019).

use std::collections::HashMap;
use std::sync::Arc;

use rayon::prelude::*;
use strata_engine::offload::{
    BATCH_MAX, Counters, ExpertRuns, Experts, NoStore, NoStoreCause, Stack, StoreState,
};
use strata_engine::quant::quantize_q8_0;
use strata_engine::residency::{ExpertStore, ProfileUpload, StoreSize, validate_profile_uploads};
use strata_gguf::{GgmlType, f16_to_f32};
#[cfg(test)]
use strata_testkit::faults::Fault;

#[cfg(test)]
use crate::fault;
use crate::offload::RECORDER;
use crate::{Bind, Buffer, HostBuffer, Pending, Pipeline, Recorder, VkError, Vulkan, shader};

/// The kinds of expert stacks the store takes.
pub const EXPERT_KINDS: [GgmlType; 1] = [GgmlType::Mxfp4];
/// The most items (expert and token) of one launch.
const ITEMS_MAX: usize = BATCH_MAX * 16;
/// Invocations per workgroup of the three shaders.
const LOCAL: usize = 64;
/// Bytes of a stored MXFP4 block and of the form the shader reads.
const BLOCK: usize = 17;
const PACKED: usize = 20;
/// The largest storage buffer every supported device binds.
const BUFFER_MAX: u64 = (4 << 30) - 256;
/// Newcomers one copy submission carries at most (a decode token brings about six over all layers, a cold prompt chunk many).
const STAGED: usize = 4;
/// Blocks one task repacks: a newcomer's matrix is several tasks, because most launches that have one have only one.
const TASK_BLOCKS: usize = 8192;
/// The largest launch whose command buffer is kept: a decode token's experts.
const KEPT: usize = ITEMS_MAX / BATCH_MAX;
/// The card's memory the command buffers take after the slots are sized: the kept ones, one larger launch and two copies.
const RECORDERS: u64 = (KEPT as u64 + 3) * RECORDER;

impl From<VkError> for NoStore {
    fn from(e: VkError) -> Self {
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

/// The store: its device and, from the first token on, its slots. Field order: buffers go before the device.
pub(crate) struct Store {
    slots: Option<Slots>,
    mxfp4: Pipeline,
    act: Pipeline,
    budget: u64,
    reserve: u64,
    /// The most experts it takes.
    pub(crate) most: u64,
    /// Its own device, or the one of the graph that holds it (S27-R036).
    vk: Arc<Vulkan>,
    /// A profile is a one-time warm start; a guard rebuild starts empty, as S27-R025 specifies.
    profile_done: bool,
}

// SAFETY: as for the offload's device: the handles of a store from `new` are only reached through the `Mutex` around this
// struct. A store from `on` shares its holder's device and may only move together with its holder: `BlockGraph` is not `Send`,
// because of its `Arc<Vulkan>`, and `NemoVk`, which is, owns every clone of it (`nemochonk/seq.rs`).
#[allow(unsafe_code)]
unsafe impl Send for Store {}

/// The shape every layer's stacks share.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    lat: usize,
    ffe: usize,
    inv: u32,
    clamp: u32,
}

struct Slots {
    shape: Shape,
    store: ExpertStore,
    size: StoreSize,
    /// The command buffers of launches of up to [`KEPT`] items, by their number of items.
    recorded: HashMap<usize, Recorder>,
    /// The command buffer of the last larger launch, recorded for that launch only.
    once: Option<Recorder>,
    /// Newcomers on their way to the card: two halves of [`STAGED`] places of one expert's `up` then `down`.
    stage: HostBuffer,
    /// The copy submitted from each half of the stage and not waited for yet; none is left between calls.
    copies: [Option<(Pending, Recorder)>; 2],
    host_in: HostBuffer,
    y_host: HostBuffer,
    up: Buffer,
    down: Buffer,
    xq: Buffer,
    xd: Buffer,
    items: Buffer,
    h: Buffer,
    hq: Buffer,
    hd: Buffer,
    y: Buffer,
}

/// Writes the blocks of `data` as the shader reads them: the E8M0 scale as the float the CPU multiplies by, then the nibbles.
fn repack(data: &[u8], out: &mut [u8]) {
    let blocks = data.as_chunks::<BLOCK>().0;
    for (block, to) in blocks.iter().zip(out.as_chunks_mut::<PACKED>().0) {
        let scale = strata_gguf::vecdot::e8m0_to_f32_half(block[0]).to_bits();
        // built first, then stored whole: `to` is usually write-combined memory
        let mut packed = [0; PACKED];
        packed[..4].copy_from_slice(&scale.to_le_bytes());
        packed[4..].copy_from_slice(&block[1..]);
        *to = packed;
    }
}

/// Bytes of the parts of the host input buffer: the quantised inputs, their scales, the items.
fn input_bytes(lat: usize) -> (u64, u64, u64) {
    (
        (BATCH_MAX * lat) as u64,
        (BATCH_MAX * lat / 32 * 4) as u64,
        (ITEMS_MAX * 8) as u64,
    )
}

/// The bytes of one of an expert's two matrices of `lat` by `ffe` values: as the file stores them, and packed for the shaders.
fn expert_bytes(lat: usize, ffe: usize) -> (usize, usize) {
    let blocks = lat / 32 * ffe;
    (blocks * BLOCK, blocks * PACKED)
}

/// Whether the shaders can run `job`: two whole stacks of the same experts in whole blocks, and items that name an expert and a token that
/// are there.
fn takes(job: &Experts<'_>) -> bool {
    let (up, down) = (&job.up, &job.down);
    let (lat, ffe) = (up.cols, up.rows);
    let whole = |s: &Stack<'_>| {
        let blocks = s.rows.saturating_mul(s.cols) / 32;
        EXPERT_KINDS.contains(&s.ty)
            && s.n > 0
            && blocks.saturating_mul(BLOCK).checked_mul(s.n) == Some(s.data.len())
    };
    if lat == 0
        || ffe == 0
        || !lat.is_multiple_of(32)
        || !ffe.is_multiple_of(32)
        || (down.cols, down.rows) != (ffe, lat)
        || !(whole(up) && whole(down))
        || !job.x.len().is_multiple_of(lat)
    {
        return false;
    }
    let tokens = job.x.len() / lat;
    tokens <= BATCH_MAX
        && job.ids.len() <= ITEMS_MAX
        && job.token.len() == job.ids.len()
        && job.ids.iter().all(|&e| e < up.n.min(down.n))
        && job.token.iter().all(|&t| t < tokens)
}

fn words<const N: usize>(v: [u32; N]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn count(n: usize) -> Result<u32, VkError> {
    u32::try_from(n).map_err(|e| VkError::new(e.to_string()))
}

impl Store {
    pub(crate) fn new(budget: u64, reserve: u64) -> Result<Self, VkError> {
        #[allow(
            clippy::arc_with_non_send_sync,
            reason = "only this store holds it; `Send` for the store is argued above"
        )]
        let vk = Arc::new(Vulkan::new()?);
        Self::on(vk, budget, reserve)
    }

    /// A store on `vk`, which its holder may use between the store's calls.
    pub(crate) fn on(vk: Arc<Vulkan>, budget: u64, reserve: u64) -> Result<Self, VkError> {
        let code = |name: &str| {
            shader(name).ok_or_else(|| VkError::new("built without shaders (no glslc)".into()))
        };
        let mxfp4 = vk.pipeline(code("expert_mxfp4")?, 5, 16, None)?;
        let act = vk.pipeline(code("expert_act_q8")?, 3, 12, None)?;
        Ok(Self {
            slots: None,
            mxfp4,
            act,
            budget,
            reserve,
            most: u64::MAX,
            vk,
            profile_done: false,
        })
    }

    /// The most bytes a store allocated from now on takes.
    pub(crate) fn set_budget(&mut self, budget: u64) {
        self.budget = budget;
    }

    pub(crate) fn size(&self) -> Option<StoreSize> {
        self.slots.as_ref().map(|s| s.size)
    }

    /// Allocates the slots now and warms them from `uploads`, once, in ranking order until full.
    /// The copies are waited for before success: unlike a launch, there is no later queue user that could report a failed copy.
    pub(crate) fn preload(
        &mut self,
        uploads: &[ProfileUpload<'_>],
        counters: &Counters,
    ) -> Result<(), VkError> {
        validate_profile_uploads(uploads).map_err(VkError::new)?;
        if self.profile_done || self.slots.is_some() {
            return Err(VkError::new("an expert profile is already loaded".into()));
        }
        if uploads.is_empty() {
            self.profile_done = true;
            return Ok(());
        }
        if uploads.iter().any(|u| {
            !EXPERT_KINDS.contains(&u.up.ty)
                || !EXPERT_KINDS.contains(&u.down.ty)
                || u.up.data.len() != u.down.data.len()
        }) {
            return Err(VkError::new(
                "the Vulkan expert profile needs equal MXFP4 up/down stacks".into(),
            ));
        }
        let first = &uploads[0];
        let shape = Shape {
            lat: first.up.cols,
            ffe: first.up.rows,
            inv: (1.0 / strata_engine::nemochonk::RELU_CLAMP).to_bits(),
            clamp: strata_engine::nemochonk::RELU_CLAMP.to_bits(),
        };
        if shape.lat == 0
            || shape.ffe == 0
            || !shape.lat.is_multiple_of(32)
            || !shape.ffe.is_multiple_of(32)
        {
            return Err(VkError::new(
                "the expert profile has an unsupported shape".into(),
            ));
        }
        let slots = self.allocate(shape).map_err(|e| VkError::new(e.why))?;
        counters.allocated("Vulkan", &slots.size);
        self.slots = Some(slots);
        let result = (|| {
            let slots = self
                .slots
                .as_mut()
                .ok_or_else(|| VkError::new("the expert store lost its allocation".into()))?;
            let mut admitted = 0;
            for upload in uploads {
                let Some((slot, fresh)) = slots.store.preload(upload.key, upload.count) else {
                    break;
                };
                if fresh {
                    let (per, packed) = expert_bytes(upload.up.cols, upload.up.rows);
                    copy_newcomers(
                        &self.vk,
                        slots,
                        upload.up,
                        upload.down,
                        &[(slot, upload.key.1)],
                        (per, packed),
                    )?;
                    admitted += 1;
                }
            }
            for copy in &mut slots.copies {
                retire(&self.vk, copy)?;
            }
            counters.admitted(admitted, slots.size.per_expert);
            counters.resident(slots.store.len());
            Ok(())
        })();
        if let Err(e) = result {
            self.failure(&e, counters);
            self.release(counters);
            return Err(e);
        }
        self.profile_done = true;
        Ok(())
    }

    /// Gives the slots back to the card, residents and all, once nothing submitted uses them (S27-R025).
    pub(crate) fn release(&mut self, counters: &Counters) {
        if let Err(e) = self.vk.settle() {
            counters.unsettled(&e);
            return;
        }
        counters.freed();
        let Some(mut s) = self.slots.take() else {
            return;
        };
        for copy in &mut s.copies {
            let _ = retire(&self.vk, copy);
        }
        for rec in s.recorded.drain().map(|(_, rec)| rec).chain(s.once.take()) {
            self.vk.free_recorder(rec);
        }
    }

    /// Counts a failed call and leaves the store fit for the next one: nothing it submitted is still running, and nothing is
    /// resident, because a slot may hold half an expert, or none of it.
    fn failure(&mut self, e: &VkError, counters: &Counters) {
        counters.failed("a launch of routed experts", e);
        if let Err(e) = self.vk.settle() {
            counters.unsettled(&e);
            return;
        }
        if let Some(s) = &mut self.slots {
            for copy in &mut s.copies {
                let _ = retire(&self.vk, copy);
            }
            s.store.clear();
        }
        counters.resident(0);
    }

    /// See [`strata_engine::offload::MatvecOffload::experts`]; the caller counts the items.
    pub(crate) fn run(
        &mut self,
        job: &Experts<'_>,
        rest: &mut dyn FnMut(&[bool]),
        counters: &Counters,
    ) -> Option<ExpertRuns> {
        let (lat, ffe) = (job.up.cols, job.up.rows);
        if counters.store() != StoreState::On || !takes(job) {
            return None;
        }
        let shape = Shape {
            lat,
            ffe,
            inv: job.inv.to_bits(),
            clamp: job.clamp.to_bits(),
        };
        if self.slots.is_none() {
            match self.allocate(shape) {
                Ok(s) => {
                    counters.allocated("Vulkan", &s.size);
                    self.slots = Some(s);
                }
                Err(e) => {
                    counters.no_store(&e);
                    return None;
                }
            }
        }
        let slots = self.slots.as_mut()?;
        if slots.shape != shape {
            return None;
        }
        let (per, packed) = expert_bytes(lat, ffe);
        let admitted = slots.store.admit(job);
        if let Err(e) = copy_newcomers(
            &self.vk,
            slots,
            job.up,
            job.down,
            &admitted.fresh,
            (per, packed),
        ) {
            self.failure(&e, counters);
            return None;
        }
        counters.admitted(admitted.fresh.len(), slots.size.per_expert);
        counters.resident(slots.store.len());
        let k = admitted.slots.len();
        let pending = if k == 0 {
            Ok(None)
        } else {
            self.launch(job, &admitted.slots, &admitted.held).map(Some)
        };
        rest(&admitted.held);
        let out = pending.and_then(|p| {
            let mut out = vec![0f32; job.ids.len() * lat];
            if let Some(p) = p {
                #[cfg(test)]
                fault(Fault::ExpertReadback)?;
                self.vk.wait(p)?;
                let slots = self
                    .slots
                    .as_mut()
                    .ok_or_else(|| VkError::new("no slots".into()))?;
                // over already: the launch came after them on the queue
                for copy in &mut slots.copies {
                    retire(&self.vk, copy)?;
                }
                let raw = slots.y_host.read(0, k * lat * 4)?;
                let into = out.chunks_mut(lat).zip(&admitted.held).filter(|(_, h)| **h);
                for ((o, _), r) in into.zip(raw.chunks(lat * 4)) {
                    for (v, b) in o.iter_mut().zip(r.as_chunks::<4>().0) {
                        *v = f32::from_le_bytes(*b);
                    }
                }
            }
            Ok(out)
        });
        if let Err(e) = &out {
            self.failure(e, counters);
        }
        Some((admitted.held, out.ok()))
    }

    fn allocate(&self, shape: Shape) -> Result<Slots, NoStore> {
        let Shape { lat, ffe, .. } = shape;
        // `up` and `down` have the same number of blocks
        let per = expert_bytes(lat, ffe).1 as u64;
        let vk = &self.vk;
        let (x, d, items) = input_bytes(lat);
        let out = (ITEMS_MAX * lat * 4) as u64;
        let h_values = (ITEMS_MAX * ffe) as u64;
        let (stage, host_in) = (2 * STAGED as u64 * 2 * per, x + d + items);
        let mut scratch = x + d + items + h_values * 5 + h_values / 32 * 4 + out;
        let (written, read) = vk.host_buffers_on_card();
        if written {
            scratch += stage + host_in;
        }
        if read {
            scratch += out;
        }
        let size = StoreSize::fit(
            self.budget,
            vk.free_bytes_now().map(|f| f.saturating_sub(RECORDERS)),
            self.reserve,
            scratch,
            2 * per,
            BUFFER_MAX.checked_div(per).unwrap_or(0).min(self.most),
        )?;
        let n = size.slots;
        let up = vk.buffer(n * per)?;
        #[cfg(test)]
        fault(Fault::ExpertAlloc)?;
        #[cfg(test)]
        fault(Fault::ExpertNoMemory)?;
        Ok(Slots {
            shape,
            store: ExpertStore::new(usize::try_from(n).map_err(|e| VkError::new(e.to_string()))?),
            size,
            recorded: HashMap::new(),
            once: None,
            copies: [None, None],
            stage: vk.host_buffer_mapped(stage)?,
            host_in: vk.host_buffer_mapped(host_in)?,
            y_host: vk.host_readback_mapped(out)?,
            up,
            down: vk.buffer(n * per)?,
            xq: vk.buffer(x)?,
            xd: vk.buffer(d)?,
            items: vk.buffer(items)?,
            h: vk.buffer(h_values * 4)?,
            hq: vk.buffer(h_values)?,
            hd: vk.buffer(h_values / 32 * 4)?,
            y: vk.buffer(out)?,
        })
    }

    /// Writes the inputs and starts the launch for the held items; `slot_of` holds their slots in item order.
    fn launch(
        &mut self,
        job: &Experts<'_>,
        slot_of: &[usize],
        held: &[bool],
    ) -> Result<crate::Pending, VkError> {
        let k = slot_of.len();
        let Some(slots) = self.slots.as_mut() else {
            return Err(VkError::new("no slots".into()));
        };
        let Shape { lat, .. } = slots.shape;
        let (x_bytes, d_bytes, _) = input_bytes(lat);
        let blocks = quantize_q8_0(job.x);
        let qs: Vec<u8> = blocks
            .iter()
            .flat_map(|b| b.qs.iter().map(|&q| q.to_le_bytes()[0]))
            .collect();
        let ds: Vec<u8> = blocks
            .iter()
            .flat_map(|b| f16_to_f32(b.d).to_le_bytes())
            .collect();
        let tokens = job
            .token
            .iter()
            .zip(held)
            .filter_map(|(&t, &h)| h.then_some(t));
        let mut items = Vec::with_capacity(k * 8);
        for (&slot, token) in slot_of.iter().zip(tokens) {
            items.extend(words([count(slot)?, count(token)?]));
        }
        let at = |v: u64| usize::try_from(v).map_err(|e| VkError::new(e.to_string()));
        slots.host_in.write(0, &qs)?;
        slots.host_in.write(at(x_bytes)?, &ds)?;
        slots.host_in.write(at(x_bytes + d_bytes)?, &items)?;
        let rec = if k > KEPT {
            // the launch that used it has been waited for
            if let Some(old) = slots.once.take() {
                self.vk.free_recorder(old);
            }
            let rec = record(&self.vk, &self.mxfp4, &self.act, slots, k)?;
            &*slots.once.insert(rec)
        } else {
            if !slots.recorded.contains_key(&k) {
                let rec = record(&self.vk, &self.mxfp4, &self.act, slots, k)?;
                slots.recorded.insert(k, rec);
            }
            &slots.recorded[&k]
        };
        #[cfg(test)]
        fault(Fault::ExpertLaunch)?;
        self.vk.start(rec)
    }
}

/// Submits the copies of the newcomers `(slot, expert)` into their slots, waiting only for a half of the stage that is needed
/// again. A launch submitted next reads them in place: the queue is the same and each copy ends with a barrier. After an
/// error, and once that launch has been waited for, what is left in `copies` must be retired. `per` and `packed` are the bytes
/// of one matrix in the file and on the card.
fn copy_newcomers(
    vk: &Vulkan,
    slots: &mut Slots,
    up_stack: Stack<'_>,
    down_stack: Stack<'_>,
    fresh: &[(usize, usize)],
    (per, packed): (usize, usize),
) -> Result<(), VkError> {
    let len = packed as u64;
    for (i, batch) in fresh.chunks(STAGED).enumerate() {
        let half = i % 2;
        retire(vk, &mut slots.copies[half])?;
        let base = half * STAGED * 2 * packed;
        let from: Vec<&[u8]> = batch
            .iter()
            .flat_map(|&(_, e)| {
                [up_stack.data, down_stack.data].map(|d| &d[e * per..(e + 1) * per])
            })
            .collect();
        let stage = slots.stage.part_mut(base, from.len() * packed)?;
        stage
            .par_chunks_mut(packed)
            .zip(from)
            .for_each(|(to, from)| {
                to.par_chunks_mut(TASK_BLOCKS * PACKED)
                    .zip(from.par_chunks(TASK_BLOCKS * BLOCK))
                    .for_each(|(to, from)| repack(from, to));
            });
        let rec = vk.recorded(|rec| {
            for (i, &(slot, _)) in batch.iter().enumerate() {
                let from = (base + i * 2 * packed) as u64;
                let to = slot as u64 * len;
                for (dst, from) in [(&slots.up, from), (&slots.down, from + len)] {
                    let src = Bind::range(slots.stage.buffer(), from, len);
                    vk.copy_range(rec, src, Bind::range(dst, to, len), len);
                }
            }
            vk.barrier(rec);
            Ok(())
        })?;
        #[cfg(test)]
        if let Err(e) = fault(Fault::ExpertUpload) {
            vk.free_recorder(rec);
            return Err(e);
        }
        match vk.start(&rec) {
            Ok(pending) => slots.copies[half] = Some((pending, rec)),
            Err(e) => {
                vk.free_recorder(rec);
                return Err(e);
            }
        }
    }
    Ok(())
}

/// Waits for a submitted copy, if there is one, and frees its command buffer.
fn retire(vk: &Vulkan, copy: &mut Option<(Pending, Recorder)>) -> Result<(), VkError> {
    let Some((pending, rec)) = copy.take() else {
        return Ok(());
    };
    let r = vk.wait(pending);
    // after a failed wait only a device known to be idle is done with the command buffer
    if r.is_ok() || vk.settle().is_ok() {
        vk.free_recorder(rec);
    }
    #[cfg(test)]
    fault(Fault::ExpertCopy)?;
    r
}

/// The command buffer of a launch of `k` items.
fn record(
    vk: &Vulkan,
    mxfp4: &Pipeline,
    act: &Pipeline,
    s: &Slots,
    k: usize,
) -> Result<Recorder, VkError> {
    let Shape {
        lat,
        ffe,
        inv,
        clamp,
    } = s.shape;
    let (x_bytes, d_bytes, i_bytes) = input_bytes(lat);
    let groups = |n: usize| count(n.div_ceil(LOCAL));
    let slot_words = |rows: usize, cols: usize| count(rows * cols / 32 * PACKED / 4);
    vk.recorded(|rec| {
        let host = s.host_in.buffer();
        vk.copy_range(
            rec,
            Bind::range(host, 0, x_bytes),
            Bind::all(&s.xq),
            x_bytes,
        );
        vk.copy_range(
            rec,
            Bind::range(host, x_bytes, d_bytes),
            Bind::all(&s.xd),
            d_bytes,
        );
        vk.copy_range(
            rec,
            Bind::range(host, x_bytes + d_bytes, i_bytes),
            Bind::all(&s.items),
            i_bytes,
        );
        vk.barrier(rec);
        let push = words([count(ffe)?, count(lat / 32)?, slot_words(ffe, lat)?, 1]);
        vk.dispatch(
            rec,
            mxfp4,
            &[
                Bind::all(&s.up),
                Bind::all(&s.xq),
                Bind::all(&s.xd),
                Bind::all(&s.h),
                Bind::all(&s.items),
            ],
            &push,
            [groups(ffe)?, count(k)?, 1],
        )?;
        vk.barrier(rec);
        let n_blocks = k * ffe / 32;
        vk.dispatch(
            rec,
            act,
            &[Bind::all(&s.h), Bind::all(&s.hq), Bind::all(&s.hd)],
            &words([count(n_blocks)?, inv, clamp]),
            [groups(n_blocks)?, 1, 1],
        )?;
        vk.barrier(rec);
        let push = words([count(lat)?, count(ffe / 32)?, slot_words(lat, ffe)?, 0]);
        vk.dispatch(
            rec,
            mxfp4,
            &[
                Bind::all(&s.down),
                Bind::all(&s.hq),
                Bind::all(&s.hd),
                Bind::all(&s.y),
                Bind::all(&s.items),
            ],
            &push,
            [groups(lat)?, count(k)?, 1],
        )?;
        vk.barrier(rec);
        let bytes = (k * lat * 4) as u64;
        vk.copy_range(
            rec,
            Bind::range(&s.y, 0, bytes),
            Bind::range(s.y_host.buffer(), 0, bytes),
            bytes,
        );
        vk.barrier(rec);
        Ok(())
    })
}

/// The store's activation on its own, over the bit patterns in `values`, so that a test can compare it with the CPU's.
///
/// # Errors
/// [`VkError`] without a device that has double precision, or when an API call fails.
pub fn relu_sq_on_device(values: &[u32], inv: f32, clamp: f32) -> Result<Vec<u32>, VkError> {
    let vk = Vulkan::new()?;
    if !vk.float64() {
        return Err(VkError::new("no double precision in shaders".into()));
    }
    let code = shader("relu_sq_exact")
        .ok_or_else(|| VkError::new("built without shaders (no glslc)".into()))?;
    let pipeline = vk.pipeline(code, 1, 12, None)?;
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = vk.buffer(bytes.len() as u64)?;
    vk.upload(&buf, &bytes)?;
    let mut rec = vk.record()?;
    vk.dispatch(
        &mut rec,
        &pipeline,
        &[Bind::all(&buf)],
        &words([count(values.len())?, inv.to_bits(), clamp.to_bits()]),
        [count(values.len().div_ceil(LOCAL))?, 1, 1],
    )?;
    vk.barrier(&mut rec);
    vk.finish(&rec)?;
    vk.submit(&rec)?;
    vk.free_recorder(rec);
    let out = vk.download(&buf, bytes.len() as u64)?;
    Ok(out
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect())
}

/// The store's activation and `Q8_0` quantisation over `values` (whole 32-blocks): the four-to-a-word quants and each block's
/// scale as bits, so that a test can compare them with the CPU's.
///
/// # Errors
/// As [`relu_sq_on_device`].
pub fn act_q8_on_device(
    values: &[f32],
    inv: f32,
    clamp: f32,
) -> Result<(Vec<u32>, Vec<u32>), VkError> {
    let vk = Vulkan::new()?;
    if !vk.float64() {
        return Err(VkError::new("no double precision in shaders".into()));
    }
    let code = shader("expert_act_q8")
        .ok_or_else(|| VkError::new("built without shaders (no glslc)".into()))?;
    let pipeline = vk.pipeline(code, 3, 12, None)?;
    let blocks = values.len() / 32;
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let h = vk.buffer(bytes.len() as u64)?;
    vk.upload(&h, &bytes)?;
    let (q, d) = (
        vk.buffer((blocks * 32) as u64)?,
        vk.buffer((blocks * 4) as u64)?,
    );
    let mut rec = vk.record()?;
    vk.dispatch(
        &mut rec,
        &pipeline,
        &[Bind::all(&h), Bind::all(&q), Bind::all(&d)],
        &words([count(blocks)?, inv.to_bits(), clamp.to_bits()]),
        [count(blocks.div_ceil(LOCAL))?, 1, 1],
    )?;
    vk.barrier(&mut rec);
    vk.finish(&rec)?;
    vk.submit(&rec)?;
    vk.free_recorder(rec);
    let words_of = |b: Vec<u8>| -> Vec<u32> {
        b.as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect()
    };
    Ok((
        words_of(vk.download(&q, (blocks * 32) as u64)?),
        words_of(vk.download(&d, (blocks * 4) as u64)?),
    ))
}

#[cfg(test)]
mod repack_tests {
    use super::{BLOCK, PACKED, repack};

    #[test]
    fn every_scale_uses_the_shared_conversion_and_keeps_the_nibbles() {
        for e in 0..=u8::MAX {
            let mut block = [0u8; BLOCK];
            block[0] = e;
            for (i, b) in block[1..].iter_mut().enumerate() {
                *b = i as u8;
            }
            let mut packed = [0u8; PACKED];
            repack(&block, &mut packed);
            assert_eq!(
                &packed[..4],
                &strata_gguf::vecdot::e8m0_to_f32_half(e)
                    .to_bits()
                    .to_le_bytes(),
                "scale byte {e}"
            );
            assert_eq!(&packed[4..], &block[1..], "scale byte {e}");
        }
    }
}

#[cfg(test)]
mod job_tests {
    use super::{BATCH_MAX, EXPERT_KINDS, Experts, ITEMS_MAX, Stack, expert_bytes, takes};

    #[test]
    fn a_job_names_experts_and_tokens_that_are_there() {
        let (lat, ffe, n) = (32, 64, 3);
        assert_eq!(expert_bytes(lat, ffe), (64 * 17, 64 * 20));
        let data = vec![0u8; n * expert_bytes(lat, ffe).0];
        let stack = |rows, cols, n, len: usize| Stack {
            data: &data[..len],
            ty: EXPERT_KINDS[0],
            rows,
            cols,
            n,
        };
        let (up, down) = (
            stack(ffe, lat, n, data.len()),
            stack(lat, ffe, n, data.len()),
        );
        let x = vec![0f32; (BATCH_MAX + 1) * lat];
        let job = |ids, token, x| Experts {
            up,
            down,
            ids,
            token,
            x,
            inv: 1.0,
            clamp: 1.0,
        };
        let two = &x[..2 * lat];
        assert!(takes(&job(&[0, 2], &[0, 1], two)));
        assert!(takes(&job(&[], &[], &[])));
        assert!(
            !takes(&job(&[0, 3], &[0, 1], two)),
            "an expert past the stack"
        );
        assert!(
            !takes(&job(&[0, 2], &[0, 2], two)),
            "a token past the inputs"
        );
        assert!(!takes(&job(&[0, 2], &[0], two)), "an item without a token");
        assert!(
            !takes(&job(&[0], &[0], &x[..lat + 1])),
            "a part of an input"
        );
        assert!(!takes(&job(&[0], &[0], &x)), "too many tokens");
        let many = vec![0; ITEMS_MAX + 1];
        assert!(!takes(&job(&many, &many, two)), "too many items");

        // stacks without a width used to divide by zero
        let none = stack(0, 0, n, 0);
        for (up, down) in [
            (none, none),
            (stack(ffe, 0, n, 0), stack(0, ffe, n, 0)),
            (up, up),
            (up, stack(lat, ffe, 0, 0)),
            (stack(ffe, lat, n, data.len() - 17), down),
            (stack(ffe, lat, usize::MAX, data.len()), down),
        ] {
            let job = Experts {
                up,
                down,
                ..job(&[], &[], &[])
            };
            assert!(!takes(&job));
        }
    }
}
