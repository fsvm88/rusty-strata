//! A native Vulkan compute runtime for the Ternary Bonsai path (ADR 0047): the instance and device (compute queue, the features the
//! cooperative-matrix and integer-dot kernels need), device-local buffers, compute pipelines made from the SPIR-V that `build.rs` compiles
//! from `shaders/*.comp`, push descriptors, and timestamps. No wgpu: this is the layer the matrix-core kernels of the prompt GEMM run on.
//! Every `unsafe` block carries a `SAFETY:` comment (the file is on `ai-docs/unsafe-allowlist.txt`).
#![allow(unsafe_code)] // the safe layer wraps the Vulkan API (ash) directly; every block carries a SAFETY comment

use std::ffi::CStr;

use ash::{khr, vk};

pub mod engine;
pub use engine::{CHUNK, KvKind, SNAP_ROWS, VkBonsai, WINDOW_MAX};
mod expert_pool;
mod experts;
mod make_room;
pub mod slab_plan;
pub mod vram_gate;
pub use experts::{EXPERT_KINDS, act_q8_on_device, relu_sq_on_device};
#[cfg(test)]
mod kv_window_tests;
#[doc(hidden)]
pub mod nemochonk;
pub mod offload;
#[cfg(test)]
mod offload_fault_tests;
pub use offload::VkOffload;
mod bailing;
mod cpu_miss;
mod deepseek2;
pub mod deepseek4_offload;
mod gemma4;
mod gptoss;
mod granite;
mod hybrid;
mod lfm2;
mod mamba_row;
mod mixtral;
mod mla;
mod mx_pool;
mod nemotron;
mod plan;
mod pooled;
mod qwen2;
mod qwen3;
mod qwen35;
pub mod qwen4;
mod qwen4_host_cache;
mod routed_gqa;
mod row_state;
mod seq;
pub mod topk;
mod vk_engine;
mod weights;
pub use bailing::BailingVk;
pub use deepseek2::Deepseek2Vk;
pub use deepseek4_offload::{Deepseek4Vk, Deepseek41Vk};
pub use gemma4::Gemma4Vk;
pub use gptoss::GptOssVk;
pub use granite::GraniteVk;
pub use lfm2::Lfm2Vk;
pub use mixtral::MixtralVk;
pub use nemotron::NemotronVk;
pub use qwen2::Qwen2Vk;
pub use qwen3::Qwen3Vk;
pub use qwen4::{LAYER_MAJOR_MAX_CTX, Qwen4Vk};
pub use qwen35::Qwen35Vk;
pub use strata_engine::metrics::CpuPoolCounts;
pub use vk_engine::{
    DeviceTopK, DraftHead, ExpertTier, HostTier, ResidualStream, Rollback, VkEngine,
};

include!(concat!(env!("OUT_DIR"), "/shaders.rs"));
include!(concat!(env!("OUT_DIR"), "/shaders_rust.rs"));

/// The SPIR-V of the GLSL shader `name` (a file of `shaders/`, without `.comp`), or `None` when `glslc` was not available at build time.
#[must_use]
pub fn shader(name: &str) -> Option<&'static [u8]> {
    SHADERS.iter().find(|(n, _)| *n == name).map(|(_, b)| *b)
}

/// The SPIR-V of the rust-gpu kernel `name` (its qualified Rust function path, e.g. `hc::hc_norm`), built from
/// `shaders/rust`.
#[must_use]
pub fn rust_shader(name: &str) -> Option<&'static [u8]> {
    RUST_SHADERS
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(_, _, b)| *b)
}

/// The entry-point name and SPIR-V of the rust-gpu kernel `name`: rust-gpu's multi-module entry point is the
/// qualified Rust function path itself (e.g. `hc::hc_norm`), used with [`Vulkan::pipeline_named`].
#[must_use]
pub fn rust_shader_entry(name: &str) -> Option<(&'static str, &'static [u8])> {
    RUST_SHADERS
        .iter()
        .find(|(n, _, _)| *n == name)
        .map(|(_, e, b)| (*e, *b))
}

/// An error of the Vulkan layer, with what was being done.
#[derive(Debug)]
pub struct VkError {
    /// What was being done, and what went wrong.
    pub what: String,
    /// For a lack of video memory: the bytes that would have had to be free beyond what was (0: not known).
    short: Option<u64>,
}

impl VkError {
    /// An error that is not a lack of memory.
    #[must_use]
    pub fn new(what: String) -> Self {
        Self { what, short: None }
    }

    /// Whether the driver found no device memory for an allocation.
    #[must_use]
    pub fn out_of_memory(&self) -> bool {
        self.short.is_some()
    }

    /// For a lack of memory, the missing bytes (S19-R180); 0 when the driver refused and did not say.
    #[must_use]
    pub fn short_bytes(&self) -> Option<u64> {
        self.short
    }
}

impl From<strata_gguf::GgufError> for VkError {
    fn from(e: strata_gguf::GgufError) -> Self {
        Self::new(e.to_string())
    }
}

impl std::fmt::Display for VkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "vulkan: {}", self.what)
    }
}

impl std::error::Error for VkError {}

/// Buffers created and not yet bound: destroyed if the slot they were meant for is not had.
struct Unbound<'a> {
    dev: &'a ash::Device,
    raw: Vec<vk::Buffer>,
}

impl Drop for Unbound<'_> {
    fn drop(&mut self) {
        for &raw in &self.raw {
            // SAFETY: never bound and never used.
            unsafe { self.dev.destroy_buffer(raw, None) };
        }
    }
}

/// The lock on the card's memory figure while one allocation is decided and made.
struct Turn<'a>(&'a std::fs::File);

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

/// How long a wait for a submission may take before the card is taken for hung (S19-R038).
const WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// The devices on which a wait gave up. Their command buffers, buffers and the rest may still be in use by the card, so
/// none of it is freed, recycled or destroyed again; it is leaked with the device, whose handle therefore stays taken.
static HUNG: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
static ANY_HUNG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a wait gave up on `dev`.
fn hung(dev: &ash::Device) -> bool {
    use ash::vk::Handle;
    ANY_HUNG.load(std::sync::atomic::Ordering::Acquire)
        && HUNG
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains(&dev.handle().as_raw())
}

fn poison(dev: &ash::Device) {
    use ash::vk::Handle;
    HUNG.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(dev.handle().as_raw());
    ANY_HUNG.store(true, std::sync::atomic::Ordering::Release);
}

/// The error of a call on a hung device: a lost one, which the server answers by unloading the engine.
fn refuse_if_hung(dev: &ash::Device) -> Result<(), VkError> {
    if hung(dev) {
        return Err(vk_err(
            "a submission on this device did not finish in time",
            vk::Result::ERROR_DEVICE_LOST,
        ));
    }
    Ok(())
}

/// Waits for `fence` up to [`WAIT_LIMIT`]; one that gives up poisons the device and reports it lost.
///
// SAFETY: the caller passes a live fence of `dev`.
unsafe fn wait_fence(dev: &ash::Device, fence: vk::Fence) -> Result<(), vk::Result> {
    if hung(dev) {
        return Err(vk::Result::ERROR_DEVICE_LOST);
    }
    let limit = u64::try_from(WAIT_LIMIT.as_nanos()).unwrap_or(u64::MAX);
    // SAFETY: as the caller promises.
    let r = unsafe { dev.wait_for_fences(&[fence], true, limit) };
    #[cfg(test)]
    let r = if strata_testkit::faults::hit(strata_testkit::faults::Fault::Hang) {
        Err(vk::Result::TIMEOUT)
    } else {
        r
    };
    r.map_err(|e| {
        if e == vk::Result::TIMEOUT {
            poison(dev);
            vk::Result::ERROR_DEVICE_LOST
        } else {
            e
        }
    })
}

/// An error where a unit test asked for one.
#[cfg(test)]
pub(crate) fn fault(kind: strata_testkit::faults::Fault) -> Result<(), VkError> {
    if strata_testkit::faults::hit(kind) {
        if kind == strata_testkit::faults::Fault::ExpertNoMemory {
            return Err(vk_err("injected", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
        }
        return Err(VkError::new(format!("injected: {kind:?}")));
    }
    Ok(())
}

fn vk_err(what: &str, e: vk::Result) -> VkError {
    VkError {
        what: format!("{what}: {e:?}"),
        short: (e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY).then_some(0),
    }
}

/// One cooperative-matrix configuration the device supports (`VkCooperativeMatrixPropertiesKHR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopShape {
    /// Rows of A and the result.
    pub m: u32,
    /// Columns of B and the result.
    pub n: u32,
    /// Columns of A, rows of B.
    pub k: u32,
    /// Component types of A, B, the accumulator and the result.
    pub types: [vk::ComponentTypeKHR; 4],
    /// Whether the accumulation saturates.
    pub saturating: bool,
}

/// The device: a compute queue, its command pool, and the entry points the kernels need.
pub struct Vulkan {
    _entry: ash::Entry,
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    push_desc: khr::push_descriptor::Device,
    coop: khr::cooperative_matrix::Instance,
    mem: vk::PhysicalDeviceMemoryProperties,
    props: vk::PhysicalDeviceProperties,
    /// The subgroup sizes the compute stage can be required to use (`min`, `max`).
    subgroup_range: (u32, u32),
    /// The staging buffer of [`Vulkan::download_many`], kept between calls (a fresh allocation page-faults on first touch: 1.5 GB/s).
    readback: std::cell::RefCell<Option<HostBuffer>>,
    /// The staging buffer of [`Vulkan::upload_many`], kept and grown between calls.
    upload_stage: std::cell::RefCell<Option<HostBuffer>>,
    /// The staging buffer of [`Vulkan::upload_many_separate`], kept apart from the expert staging buffer.
    upload_many_stage: std::cell::RefCell<Option<HostBuffer>>,
    /// The staging buffer of [`Vulkan::record_upload`]: written when the copy is recorded, read when that recording
    /// runs, so it has its own cell that no submitting upload touches.
    record_upload_stage: std::cell::RefCell<Option<HostBuffer>>,
    /// Command buffers of freed recorders, reused by [`Vulkan::record`].
    rec_pool: std::cell::RefCell<Vec<vk::CommandBuffer>>,
    /// Submission fences of waited submissions, reused by [`Vulkan::start`].
    fence_pool: std::cell::RefCell<Vec<vk::Fence>>,
    float64: bool,
    /// The driver has `VK_EXT_memory_budget`.
    memory_budget: bool,
    /// The card's `sysfs` directory, when the driver names its PCI address: the kernel's memory figures, and the file
    /// whose lock orders allocations across processes (ADR 0066).
    card: Option<(std::path::PathBuf, std::fs::File)>,
    /// What every device-local allocation leaves free (S19-R178).
    floor: std::cell::Cell<u64>,
    /// The slab dense weights are being bound into: its memory and the bytes used (S19-R190).
    weights: std::cell::RefCell<Option<(std::sync::Arc<SlabMemory>, u64)>>,
    /// The device enables Vulkan 1.2 `bufferDeviceAddress` (needed by the slot-indexed expert kernels).
    bda: bool,
    /// `maxMemoryAllocationSize`: the largest buffer [`Vulkan::allocate`] asks the driver for.
    max_allocation: u64,
}

/// The most host-visible memory [`Vulkan::download_many`] keeps as its staging buffer.
pub const READBACK_STAGE: u64 = 128 << 20;

/// The largest copy [`Vulkan::upload`] and [`Vulkan::download`] route through the kept staging buffers (1 MiB) instead of
/// allocating a staging buffer per call.
const KEPT_COPY_MAX: u64 = 1 << 20;

/// A device-local buffer.
///
/// It frees itself when dropped, so it must be dropped before the [`Vulkan`] it came from (declare the device first in a struct or scope).
pub struct Buffer {
    raw: vk::Buffer,
    mem: vk::DeviceMemory,
    size: u64,
    /// The driver's allocation size (what [`device_bytes`] counts).
    alloc: u64,
    /// The device address when `bufferDeviceAddress` is enabled, else 0.
    addr: u64,
    dev: ash::Device,
    /// Set for a buffer bound inside a slab: `mem` is the slab's and is not this buffer's to free. Last field, so the
    /// slot is given back after the buffer is destroyed.
    lease: Option<std::sync::Arc<Lease>>,
    /// Set for a dense weight bound inside a shared slab: `mem` is the slab's (S19-R190).
    shared: Option<std::sync::Arc<SlabMemory>>,
}

/// The memory of one slab (ADR 0066).
struct SlabMemory {
    mem: vk::DeviceMemory,
    size: u64,
    dev: ash::Device,
}

impl Drop for SlabMemory {
    fn drop(&mut self) {
        if hung(&self.dev) {
            return;
        }
        LIVE_BYTES.fetch_sub(self.size, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: a slab goes only when every buffer bound in it is destroyed, and those waited for their work.
        unsafe { self.dev.free_memory(self.mem, None) };
    }
}

#[derive(Default)]
struct HeapState {
    plan: slab_plan::SlabPlan,
    memory: std::collections::BTreeMap<u64, SlabMemory>,
    /// The bytes the owner means to hold; a new slab is no larger than what is left of it.
    budget: u64,
}

/// The slabs of one owner's experts.
#[derive(Clone, Default)]
pub(crate) struct SlabHeap(std::sync::Arc<std::sync::Mutex<HeapState>>);

impl SlabHeap {
    fn state(&self) -> std::sync::MutexGuard<'_, HeapState> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn set_budget(&self, budget: u64) {
        self.state().budget = budget;
    }
}

/// One slot in use; the buffers of an expert share it.
struct Lease {
    heap: SlabHeap,
    slab: u64,
    slot: usize,
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = self.heap.state();
        if state.plan.give(self.slab, self.slot) {
            state.memory.remove(&self.slab);
        }
    }
}

/// Device-local bytes held by live [`Buffer`]s (the driver's allocation sizes) and the most there has been at once; see [`device_bytes`].
static LIVE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PEAK_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The free device memory now (when the driver reports a memory budget), on a short-lived Vulkan instance.
#[must_use]
pub fn device_free_bytes() -> Option<u64> {
    Vulkan::new().ok()?.free_bytes_now()
}

/// `(live, peak)` device-local bytes allocated through [`Vulkan::buffer`] in this process (driver allocation sizes, so alignment padding
/// is included; host-visible staging buffers are not counted).
#[must_use]
pub fn device_bytes() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (LIVE_BYTES.load(Relaxed), PEAK_BYTES.load(Relaxed))
}

impl Buffer {
    /// The slab the buffer is bound in (0 for one with memory of its own).
    #[must_use]
    pub(crate) fn slab(&self) -> u64 {
        self.lease.as_ref().map_or(0, |l| l.slab)
    }

    /// The device address of the buffer (`0` without `bufferDeviceAddress`), for `buffer_reference` shaders.
    #[must_use]
    pub fn device_address(&self) -> u64 {
        self.addr
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if hung(&self.dev) {
            return;
        }
        LIVE_BYTES.fetch_sub(self.alloc, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: every submission is waited for, so no GPU work uses the buffer; the device outlives it (see the type's documentation).
        unsafe {
            self.dev.destroy_buffer(self.raw, None);
            if self.lease.is_none() && self.shared.is_none() {
                self.dev.free_memory(self.mem, None);
            }
        }
    }
}

impl Buffer {
    /// The size in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }
}

/// A compute pipeline over `n_buffers` storage buffers (set 0, bindings `0..n`) and a push-constant block.
///
/// It frees itself when dropped, so it must be dropped before the [`Vulkan`] it came from.
pub struct Pipeline {
    raw: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    module: vk::ShaderModule,
    n_buffers: u32,
    dev: ash::Device,
    /// A name for the profile ([`Vulkan::record_profiled`]).
    label: String,
}

impl Pipeline {
    /// Names the pipeline for [`Vulkan::profile`].
    pub fn set_label(&mut self, label: &str) {
        self.label = label.to_owned();
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        if hung(&self.dev) {
            return;
        }
        // SAFETY: the pipeline's work has completed (every submission is waited for); the device outlives it.
        unsafe {
            self.dev.destroy_pipeline(self.raw, None);
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.dev.destroy_shader_module(self.module, None);
        }
    }
}

fn cstr_eq(a: &[std::ffi::c_char], b: &CStr) -> bool {
    // SAFETY: the driver's extension and device names are NUL-terminated within their fixed arrays.
    let s = unsafe { CStr::from_ptr(a.as_ptr()) };
    s == b
}

/// A buffer range bound to a pipeline binding: the buffer, a byte offset and a byte size (`None`: to the end).
#[derive(Clone, Copy)]
pub struct Bind<'a> {
    /// The buffer.
    pub buffer: &'a Buffer,
    /// Byte offset of the range.
    pub offset: u64,
    /// Byte size of the range (`None`: to the end of the buffer).
    pub size: Option<u64>,
}

impl<'a> Bind<'a> {
    /// The whole buffer.
    #[must_use]
    pub fn all(buffer: &'a Buffer) -> Self {
        Self {
            buffer,
            offset: 0,
            size: None,
        }
    }

    /// `size` bytes of the buffer from `offset`.
    #[must_use]
    pub fn range(buffer: &'a Buffer, offset: u64, size: u64) -> Self {
        Self {
            buffer,
            offset,
            size: Some(size),
        }
    }
}

impl<'a> From<&'a Buffer> for Bind<'a> {
    fn from(buffer: &'a Buffer) -> Self {
        Self::all(buffer)
    }
}

/// A persistent host-visible, host-coherent buffer, mapped for its whole life: the per-token input the host writes and the output it reads.
pub struct HostBuffer {
    buf: Buffer,
    ptr: *mut u8,
}

// SAFETY: the mapping is only touched through `&self`/`&mut self` methods that bound-check; the raw pointer is a plain address of
// host-coherent memory that Vulkan keeps mapped until `free_host_buffer`.
unsafe impl Send for HostBuffer {}

impl Drop for HostBuffer {
    fn drop(&mut self) {
        if hung(&self.buf.dev) {
            return;
        }
        // SAFETY: the memory is mapped (since creation) and no GPU work uses it; `buf` frees it right after.
        unsafe { self.buf.dev.unmap_memory(self.buf.mem) };
    }
}

impl HostBuffer {
    /// The buffer, for binding it to a pipeline.
    #[must_use]
    pub fn buffer(&self) -> &Buffer {
        &self.buf
    }

    /// Writes `data` at `offset`.
    ///
    /// # Errors
    /// [`VkError`] when the write would leave the buffer.
    pub fn write(&mut self, offset: usize, data: &[u8]) -> Result<(), VkError> {
        if offset
            .checked_add(data.len())
            .is_none_or(|end| end > self.buf.size as usize)
        {
            return Err(VkError::new(format!(
                "{} bytes at {offset} into a host buffer of {}",
                data.len(),
                self.buf.size
            )));
        }
        // SAFETY: the mapping covers `size` bytes and the range was checked; the memory is coherent, so no flush is needed.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.ptr.add(offset), data.len()) };
        Ok(())
    }

    /// The `len` mapped bytes from `offset`, to be written in place (reading them can be very slow). The caller has waited for
    /// the GPU work that uses this range.
    ///
    /// # Errors
    /// [`VkError`] when the range would leave the buffer.
    pub(crate) fn part_mut(&mut self, offset: usize, len: usize) -> Result<&mut [u8], VkError> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.buf.size as usize)
        {
            return Err(VkError::new(format!(
                "{len} bytes at {offset} of a host buffer of {}",
                self.buf.size
            )));
        }
        // SAFETY: the mapping covers `size` bytes, the range was checked and `&mut self` makes this the only host reference;
        // GPU work that reads other ranges meanwhile does not touch this one.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.add(offset), len) })
    }

    /// Reads one little-endian `u32` at `offset` without allocating, for host polling of GPU-written flags.
    ///
    /// # Errors
    /// [`VkError`] when the read would leave the buffer.
    pub fn read_u32(&self, offset: usize) -> Result<u32, VkError> {
        if offset
            .checked_add(4)
            .is_none_or(|end| end > self.buf.size as usize)
        {
            return Err(VkError::new(format!(
                "4 bytes at {offset} outside a host buffer of {}",
                self.buf.size
            )));
        }
        let mut b = [0u8; 4];
        // SAFETY: the range was checked and the mapped memory is coherent.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(offset), b.as_mut_ptr(), 4) };
        Ok(u32::from_le_bytes(b))
    }

    /// Reads `len` bytes from `offset` (after the GPU work that wrote them has completed).
    ///
    /// # Errors
    /// [`VkError] when the read would leave the buffer.
    pub fn read(&self, offset: usize, len: usize) -> Result<Vec<u8>, VkError> {
        if offset
            .checked_add(len)
            .is_none_or(|end| end > self.buf.size as usize)
        {
            return Err(VkError::new(format!(
                "{len} bytes at {offset} from a host buffer of {}",
                self.buf.size
            )));
        }
        let mut v = vec![0u8; len];
        // SAFETY: the mapping covers `size` bytes and the range was checked.
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(offset).cast_const(), v.as_mut_ptr(), len)
        };
        Ok(v)
    }

    /// Reads `count` little-endian f32 values from offset 0 (after the GPU work that wrote them has completed) into a
    /// fresh vector with one copy.
    ///
    /// # Errors
    /// [`VkError`] when the read would leave the buffer.
    pub fn read_f32(&self, count: usize) -> Result<Vec<f32>, VkError> {
        let len = count.saturating_mul(4);
        if len > self.buf.size as usize {
            return Err(VkError::new(format!(
                "{len} bytes from a host buffer of {}",
                self.buf.size
            )));
        }
        if cfg!(target_endian = "little") {
            let mut v: Vec<f32> = Vec::with_capacity(count);
            // SAFETY: the range was checked, the mapped memory is 4-byte aligned and the host is little-endian.
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr.cast::<f32>(), v.as_mut_ptr(), count);
                v.set_len(count);
            }
            Ok(v)
        } else {
            let mut v = Vec::with_capacity(count);
            for c in self.read(0, len)?.as_chunks::<4>().0 {
                v.push(f32::from_le_bytes(*c));
            }
            Ok(v)
        }
    }
}

/// A binary semaphore for ordering two queue submissions; dropped with its device.
pub struct Semaphore {
    raw: vk::Semaphore,
    dev: ash::Device,
}

impl Drop for Semaphore {
    fn drop(&mut self) {
        if hung(&self.dev) {
            return;
        }
        // SAFETY: the queue operations that use the semaphore have completed, and the device is alive.
        unsafe { self.dev.destroy_semaphore(self.raw, None) };
    }
}

/// A submission not waited for yet ([`Vulkan::start`]).
#[must_use = "a submission must be waited for before its buffers are used again"]
pub struct Pending(vk::Fence);

/// What a command buffer sets when its results are in place ([`Vulkan::signal`]) and the host polls: it arrives some 20 us before
/// the submission's fence.
pub struct Signal {
    event: vk::Event,
    dev: ash::Device,
}

impl Drop for Signal {
    fn drop(&mut self) {
        if hung(&self.dev) {
            return;
        }
        // SAFETY: the owner waits for every submission that sets the event before dropping it ([`Vulkan::submit_signalled`]).
        unsafe { self.dev.destroy_event(self.event, None) };
    }
}

/// A command buffer being recorded: dispatches with barriers between them, copies, and timestamps. Submit it with [`Vulkan::submit`]
/// (it can be submitted again and again: it is recorded without `ONE_TIME_SUBMIT`).
pub struct Recorder {
    cb: vk::CommandBuffer,
    dispatches: u32,
    /// The first invalid copy, kept until `finish`/`start` so a caller cannot submit a partial recording.
    error: Option<String>,
    /// Per-dispatch timestamps ([`Vulkan::record_profiled`]): the query pool and each dispatch's label.
    prof: Option<(vk::QueryPool, Vec<String>)>,
}

impl Recorder {
    /// Dispatches recorded so far.
    #[must_use]
    pub fn dispatches(&self) -> u32 {
        self.dispatches
    }
}

/// Where a buffer's memory comes from: device-local (counted by [`device_bytes`]), or uncounted host-visible coherent, preferring `prefer`.
#[derive(Clone, Copy)]
enum MemoryPolicy {
    DeviceLocal,
    HostVisible {
        prefer: vk::MemoryPropertyFlags,
    },
    /// Host-visible coherent memory that is not on the card: where [`MemoryPolicy::HostVisible`] goes when the card has
    /// no room (S19-R182).
    HostOnly,
}

/// The first allowed memory type that fits `policy`; host memories fall back from `prefer` to plain host-visible coherent.
fn select_memory_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    policy: MemoryPolicy,
) -> Option<u32> {
    let first = |want: vk::MemoryPropertyFlags| {
        (0..mem.memory_type_count).find(|&i| {
            bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(want)
        })
    };
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    match policy {
        MemoryPolicy::DeviceLocal => first(vk::MemoryPropertyFlags::DEVICE_LOCAL),
        MemoryPolicy::HostVisible { prefer } => first(host | prefer).or_else(|| first(host)),
        MemoryPolicy::HostOnly => (0..mem.memory_type_count).find(|&i| {
            let flags = mem.memory_types[i as usize].property_flags;
            bits & (1 << i) != 0
                && flags.contains(host)
                && !flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        }),
    }
}

impl make_room::Card for Vulkan {
    fn free(&self) -> Option<u64> {
        self.free_bytes_now()
    }

    fn sleep(&self, d: std::time::Duration) {
        std::thread::sleep(d);
    }
}

impl Vulkan {
    /// Opens the first physical device that has a compute queue and `VK_KHR_cooperative_matrix` (a discrete GPU first), creating the
    /// device with the features of the kernels: 16-bit and 8-bit storage, 16-bit float and 8-bit integer arithmetic, the Vulkan memory model
    /// (cooperative matrices need it), subgroup size control, integer dot products, push descriptors.
    ///
    /// # Errors
    /// [`VkError`] when no Vulkan loader or no suitable device is present, or an API call fails.
    pub fn new() -> Result<Self, VkError> {
        Self::open(true)
    }

    /// [`Self::new`]; the device has double precision in shaders where the card has it and `want_float64` asks for it.
    fn open(want_float64: bool) -> Result<Self, VkError> {
        // SAFETY: loading the system Vulkan loader; the entry outlives everything created from it (it is stored in the struct).
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| VkError::new(format!("no Vulkan loader: {e}")))?;
        let app = vk::ApplicationInfo::default()
            .application_name(c"strata")
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let ici = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: `ici` and `app` outlive the call; no layers or extensions are requested.
        let instance = unsafe { entry.create_instance(&ici, None) }
            .map_err(|e| vk_err("create_instance", e))?;
        // SAFETY: a live instance.
        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| vk_err("enumerate_physical_devices", e))?;
        let mut pick: Option<(vk::PhysicalDevice, u32, bool, bool, bool)> = None;
        for pd in pdevs {
            // SAFETY: `pd` came from this instance.
            let exts =
                unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
            let has = |n: &CStr| exts.iter().any(|e| cstr_eq(&e.extension_name, n));
            if !has(khr::cooperative_matrix::NAME) || !has(khr::push_descriptor::NAME) {
                continue;
            }
            // SAFETY: as above.
            let qf = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            // the dedicated compute family (the hardware's async compute queues; monitors list it under the compute command processor) when
            // the device has one, so the desktop compositor on the graphics queue is not queued behind our dispatches; STRATA_VK_QUEUE=graphics
            // takes the first family with compute instead (on AMD the graphics ring)
            let dedicated = (!strata_gguf::switch::equals("STRATA_VK_QUEUE", "graphics"))
                .then(|| {
                    qf.iter().position(|q| {
                        q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    })
                })
                .flatten();
            let Some(fam) = dedicated.or_else(|| {
                qf.iter()
                    .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            }) else {
                continue;
            };
            // SAFETY: as above.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            if pick.as_ref().is_none_or(|(_, _, d, _, _)| !*d && discrete) {
                let budget = has(ash::ext::memory_budget::NAME);
                let pci = has(ash::ext::pci_bus_info::NAME);
                pick = Some((pd, fam as u32, discrete, budget, pci));
            }
        }
        let Some((pdev, fam, _, memory_budget, pci_info)) = pick else {
            // SAFETY: nothing was created from the instance.
            unsafe { instance.destroy_instance(None) };
            return Err(VkError::new(
                "no device with a compute queue and VK_KHR_cooperative_matrix".into(),
            ));
        };
        // Vulkan 1.2 bufferDeviceAddress for the slot-indexed expert kernels (`GL_EXT_buffer_reference` shaders).
        let mut probe12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut probe2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut probe12);
        // SAFETY: `pdev` belongs to the instance and the chained struct is only borrowed by the call.
        unsafe { instance.get_physical_device_features2(pdev, &mut probe2) };
        let bda = probe12.buffer_device_address == vk::TRUE;
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(fam)
            .queue_priorities(&prio)];
        let mut f11 =
            vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(true)
            .shader_int8(true)
            .storage_buffer8_bit_access(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true)
            .buffer_device_address(bda);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true)
            .compute_full_subgroups(true)
            .synchronization2(true);
        let mut fcm =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut fdp = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        // double precision where the device has it: the expert store's exact activation needs it (S27-R019)
        // SAFETY: a physical device of this instance.
        let features = unsafe { instance.get_physical_device_features(pdev) };
        let float64 = want_float64 && features.shader_float64 == vk::TRUE;
        let base = vk::PhysicalDeviceFeatures::default()
            .shader_int16(true)
            .shader_float64(float64);
        let exts = [
            khr::cooperative_matrix::NAME.as_ptr(),
            khr::push_descriptor::NAME.as_ptr(),
        ];
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&exts)
            .enabled_features(&base)
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13)
            .push_next(&mut fcm)
            .push_next(&mut fdp);
        // SAFETY: the create info and everything it points to live until the call returns; `pdev` belongs to this instance.
        let device = unsafe { instance.create_device(pdev, &dci, None) }
            .map_err(|e| vk_err("create_device", e))?;
        // SAFETY: the queue family and index were requested above.
        let queue = unsafe { device.get_device_queue(fam, 0) };
        let pci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(fam)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: a live device.
        let pool = unsafe { device.create_command_pool(&pci, None) }
            .map_err(|e| vk_err("create_command_pool", e))?;
        // SAFETY: as above.
        let mem = unsafe { instance.get_physical_device_memory_properties(pdev) };
        // SAFETY: as above.
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut m3 = vk::PhysicalDeviceMaintenance3Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut sg)
            .push_next(&mut m3);
        // SAFETY: as above.
        unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
        let subgroup_range = (sg.min_subgroup_size, sg.max_subgroup_size);
        let max_allocation = m3.max_memory_allocation_size;
        let card = pci_info
            .then(|| {
                let mut at = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut at);
                // SAFETY: `pdev` has the extension whose structure is chained; both live through the call.
                unsafe { instance.get_physical_device_properties2(pdev, &mut p2) };
                std::path::PathBuf::from(format!(
                    "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.{:x}",
                    at.pci_domain, at.pci_bus, at.pci_device, at.pci_function
                ))
            })
            .and_then(|dir| {
                let lock = std::fs::File::open(dir.join("mem_info_vram_used")).ok()?;
                Some((dir, lock))
            });
        let floor = std::cell::Cell::new(vram_gate::floor_of(strata_gguf::switch::number(
            "STRATA_VRAM_FLOOR_MIB",
        )));
        Ok(Self {
            push_desc: khr::push_descriptor::Device::new(&instance, &device),
            coop: khr::cooperative_matrix::Instance::new(&entry, &instance),
            _entry: entry,
            instance,
            pdev,
            device,
            queue,
            pool,
            mem,
            props,
            subgroup_range,
            readback: std::cell::RefCell::new(None),
            upload_stage: std::cell::RefCell::new(None),
            upload_many_stage: std::cell::RefCell::new(None),
            record_upload_stage: std::cell::RefCell::new(None),
            rec_pool: std::cell::RefCell::new(Vec::new()),
            weights: std::cell::RefCell::new(None),
            fence_pool: std::cell::RefCell::new(Vec::new()),
            float64,
            memory_budget,
            card,
            floor,
            bda,
            max_allocation,
        })
    }

    /// [`Self::new`] on a device made without `shaderFloat64`, as a driver without it would give, for the tests of that path.
    ///
    /// # Errors
    /// As [`Self::new`].
    #[doc(hidden)]
    pub fn new_without_float64() -> Result<Self, VkError> {
        Self::open(false)
    }

    /// The device's name.
    #[must_use]
    pub fn name(&self) -> String {
        // SAFETY: `device_name` is a NUL-terminated array filled by the driver.
        unsafe { CStr::from_ptr(self.props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    /// Whether shaders may use double precision.
    #[must_use]
    pub fn float64(&self) -> bool {
        self.float64
    }

    /// The free memory every allocation has to leave (ADR 0066).
    pub(crate) fn floor_bytes(&self) -> u64 {
        self.floor.get()
    }

    /// Whether the device enables `bufferDeviceAddress` (`GL_EXT_buffer_reference` slot-indexed kernels).
    #[must_use]
    pub fn buffer_device_address(&self) -> bool {
        self.bda
    }

    /// What this process can still allocate on the card by the driver's estimate, in bytes (`VK_EXT_memory_budget`: the heap's
    /// budget less this process's usage); `None` when the driver does not have the extension. Vulkan promises no more than
    /// that; on RADV it is the card's free memory, also when another process takes some (`tests/vram_accounting.rs`).
    #[must_use]
    pub fn free_bytes_now(&self) -> Option<u64> {
        self.memory_budget_now()
            .map(|(free, _)| free)
            .or_else(|| self.kernel_free())
    }

    /// What can still be allocated: the free memory above the floor. What sizes a buffer to the card uses this.
    #[must_use]
    pub fn room_bytes_now(&self) -> Option<u64> {
        self.free_bytes_now()
            .map(|free| free.saturating_sub(self.floor.get()))
    }

    /// The kernel's figure for the card's free memory.
    fn kernel_free(&self) -> Option<u64> {
        let (dir, _) = self.card.as_ref()?;
        let number = |name: &str| -> Option<u64> {
            std::fs::read_to_string(dir.join(name))
                .ok()?
                .trim()
                .parse()
                .ok()
        };
        Some(number("mem_info_vram_total")?.saturating_sub(number("mem_info_vram_used")?))
    }

    /// `(free, total)` bytes of the heap this process allocates from: free from `VK_EXT_memory_budget`, no larger than
    /// the kernel's figure, and the heap's size. `None` without the extension. So `total - free - our_live_bytes` is what
    /// other programs hold (the governor's `held_by_others`). The driver's own `budget` is not the total: RADV already
    /// takes the other programs off it.
    #[must_use]
    pub fn memory_budget_now(&self) -> Option<(u64, u64)> {
        if !self.memory_budget {
            return None;
        }
        // the heap [`Self::buffer`] allocates from
        let ty = select_memory_type(&self.mem, u32::MAX, MemoryPolicy::DeviceLocal)?;
        let heap = self.mem.memory_types[ty as usize].heap_index as usize;
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        // SAFETY: `pdev` belongs to this instance and has the extension whose structure is chained; both live through the call.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.pdev, &mut p2);
        }
        let driver = b.heap_budget[heap].saturating_sub(b.heap_usage[heap]);
        let free = vram_gate::free_of(Some(driver), self.kernel_free()).unwrap_or(driver);
        Some((free, self.mem.memory_heaps[heap].size))
    }

    /// The alignment a storage-buffer binding offset must have (`min_storage_buffer_offset_alignment`).
    #[must_use]
    pub fn storage_offset_alignment(&self) -> u64 {
        self.props.limits.min_storage_buffer_offset_alignment.max(1)
    }

    /// The (min, max) subgroup sizes a compute pipeline can require.
    #[must_use]
    pub fn subgroup_range(&self) -> (u32, u32) {
        self.subgroup_range
    }

    /// The cooperative-matrix configurations of the device.
    ///
    /// # Errors
    /// [`VkError`] when the query fails.
    pub fn coop_shapes(&self) -> Result<Vec<CoopShape>, VkError> {
        // SAFETY: `pdev` belongs to the instance `coop` was made from.
        let v = unsafe {
            self.coop
                .get_physical_device_cooperative_matrix_properties(self.pdev)
        }
        .map_err(|e| vk_err("cooperative matrix properties", e))?;
        Ok(v.iter()
            .filter(|p| p.scope == vk::ScopeKHR::SUBGROUP)
            .map(|p| CoopShape {
                m: p.m_size,
                n: p.n_size,
                k: p.k_size,
                types: [p.a_type, p.b_type, p.c_type, p.result_type],
                saturating: p.saturating_accumulation != 0,
            })
            .collect())
    }

    /// Whether [`Self::host_buffer_mapped`] and [`Self::host_readback_mapped`] take the card's own memory on this driver.
    pub(crate) fn host_buffers_on_card(&self) -> (bool, bool) {
        let on_card = |prefer| {
            select_memory_type(&self.mem, u32::MAX, MemoryPolicy::HostVisible { prefer })
                .is_some_and(|i| {
                    self.mem.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
        };
        (
            on_card(vk::MemoryPropertyFlags::empty()),
            on_card(vk::MemoryPropertyFlags::HOST_CACHED),
        )
    }

    /// The buffers of one expert (`sizes`, one per matrix) bound side by side in a slot of `heap`'s slabs (ADR 0066,
    /// S19-R179): one allocation serves many experts, so the driver tracks far fewer and freed room is reused whole. A
    /// new slab is admitted like any allocation (S19-R178).
    pub(crate) fn slot_buffers(
        &self,
        heap: &SlabHeap,
        sizes: &[u64],
    ) -> Result<Vec<Buffer>, VkError> {
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if self.bda {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        // until bound they own nothing but the handle, and a failure destroys them through this guard
        let mut made = Unbound {
            dev: &self.device,
            raw: Vec::with_capacity(sizes.len()),
        };
        let mut needed = Vec::with_capacity(sizes.len());
        let (mut align, mut types) = (256u64, u32::MAX);
        for &size in sizes {
            let bci = vk::BufferCreateInfo::default()
                .size(size.max(4))
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            // SAFETY: a live device and a valid create info.
            let raw = unsafe { self.device.create_buffer(&bci, None) }
                .map_err(|e| vk_err("create_buffer", e))?;
            made.raw.push(raw);
            // SAFETY: `raw` was just created on this device.
            let req = unsafe { self.device.get_buffer_memory_requirements(raw) };
            needed.push(req.size);
            align = align.max(req.alignment);
            types &= req.memory_type_bits;
        }
        let (starts, slot_bytes) = slab_plan::offsets(&needed, align);
        let mut state = heap.state();
        let (slab, slot) = match state.plan.take(&needed) {
            Some(at) => at,
            None => {
                let held: u64 = state.memory.values().map(|m| m.size).sum();
                let wanted = state
                    .budget
                    .saturating_sub(held)
                    .div_ceil(slot_bytes.max(1));
                let slots =
                    slab_plan::slots_of(slot_bytes, usize::try_from(wanted).unwrap_or(usize::MAX));
                // a full slab the card has no room for is asked for again as one slot (S19-R185)
                let (slots, memory) =
                    match self.slab_memory(types, slot_bytes.saturating_mul(slots as u64).max(4)) {
                        Ok(memory) => (slots, memory),
                        Err(e) if e.out_of_memory() && slots > 1 => {
                            (1, self.slab_memory(types, slot_bytes.max(4))?)
                        }
                        Err(e) => return Err(e),
                    };
                let at = state.plan.add(&needed, slots);
                state.memory.insert(at.0, memory);
                at
            }
        };
        let base = slot_bytes.saturating_mul(slot as u64);
        let Some(mem) = state.memory.get(&slab).map(|m| m.mem) else {
            return Err(VkError::new("a slab without memory".into()));
        };
        drop(state);
        let lease = std::sync::Arc::new(Lease {
            heap: heap.clone(),
            slab,
            slot,
        });
        let mut out = Vec::with_capacity(sizes.len());
        for (&size, start) in sizes.iter().zip(starts) {
            let Some(&raw) = made.raw.first() else {
                return Err(VkError::new("a slot buffer is missing".into()));
            };
            // SAFETY: the buffer is unbound, its range lies inside the slab and its offset meets its alignment.
            unsafe { self.device.bind_buffer_memory(raw, mem, base + start) }
                .map_err(|e| vk_err("bind_buffer_memory", e))?;
            made.raw.remove(0);
            let mut b = Buffer {
                raw,
                mem,
                size: size.max(4),
                alloc: 0,
                addr: 0,
                dev: self.device.clone(),
                lease: Some(std::sync::Arc::clone(&lease)),
                shared: None,
            };
            if self.bda {
                let info = vk::BufferDeviceAddressInfo::default().buffer(b.raw);
                // SAFETY: created with the address usage on a device with the feature, and bound.
                b.addr = unsafe { self.device.get_buffer_device_address(&info) };
            }
            out.push(b);
        }
        Ok(out)
    }

    /// Device-local memory for a slab.
    fn slab_memory(&self, types: u32, size: u64) -> Result<SlabMemory, VkError> {
        let Some(ty) = select_memory_type(&self.mem, types, MemoryPolicy::DeviceLocal) else {
            return Err(VkError::new("no device-local memory type".into()));
        };
        #[cfg(test)]
        fault(strata_testkit::faults::Fault::ExpertNoMemory)?;
        let mem = self.take_memory(ty, size)?;
        use std::sync::atomic::Ordering::Relaxed;
        let live = LIVE_BYTES.fetch_add(size, Relaxed) + size;
        PEAK_BYTES.fetch_max(live, Relaxed);
        Ok(SlabMemory {
            mem,
            size,
            dev: self.device.clone(),
        })
    }

    /// `size` bytes of memory type `ty`, asked for and taken under one lock, so that two processes do not take the same
    /// room (S19-R178), and given back if the card then has less than the floor (S19-R188).
    fn take_memory(&self, ty: u32, size: u64) -> Result<vk::DeviceMemory, VkError> {
        let _turn = self.admit(ty, size)?;
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut ai = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(ty);
        if self.bda {
            ai = ai.push_next(&mut flags);
        }
        // SAFETY: a live device and a valid allocate info.
        let mem = unsafe { self.device.allocate_memory(&ai, None) }
            .map_err(|e| vk_err("allocate_memory", e))?;
        if self.on_card(ty)
            && let Err(e) = self.still_has_the_floor(size)
        {
            // SAFETY: nothing is bound to it.
            unsafe { self.device.free_memory(mem, None) };
            return Err(e);
        }
        Ok(mem)
    }

    /// Whether memory type `ty` is in one of the card's heaps.
    fn on_card(&self, ty: u32) -> bool {
        let heap = self.mem.memory_types[ty as usize].heap_index as usize;
        self.mem.memory_heaps[heap]
            .flags
            .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    }

    /// Asks whether `size` bytes of memory type `ty` may be taken (ADR 0066). A type outside the card's heaps is not
    /// video memory and is always admitted. The returned turn holds the lock that the allocation has to happen under.
    fn admit(&self, ty: u32, size: u64) -> Result<Option<Turn<'_>>, VkError> {
        if !self.on_card(ty) {
            return Ok(None);
        }
        // a lock that cannot be taken leaves only the processes unordered; the check itself still runs
        let turn = self
            .card
            .as_ref()
            .and_then(|(_, f)| f.lock().ok().map(|()| Turn(f)));
        vram_gate::admit(size, self.free_bytes_now(), self.floor.get()).map_err(|r| VkError {
            what: r.what,
            short: Some(r.short),
        })?;
        Ok(turn)
    }

    /// Reads the card again after an allocation of `size` bytes (S19-R188).
    fn still_has_the_floor(&self, size: u64) -> Result<(), VkError> {
        let floor = self.floor.get();
        let free = self.free_bytes_now();
        if !vram_gate::overdrawn(free, floor) {
            return Ok(());
        }
        let free = free.unwrap_or(0);
        Err(VkError {
            what: format!(
                "giving back {} MiB of video memory: {} MiB are left free and {} MiB have to stay free",
                size.div_ceil(1 << 20),
                free >> 20,
                floor >> 20
            ),
            short: Some(floor.saturating_sub(free)),
        })
    }

    /// What every device-local allocation leaves free (S19-R178).
    #[must_use]
    pub fn vram_floor(&self) -> u64 {
        self.floor.get()
    }

    /// A buffer of `size` bytes with memory chosen by `policy`. A failure frees whatever the call created before returning.
    fn allocate(&self, size: u64, policy: MemoryPolicy) -> Result<Buffer, VkError> {
        if size > self.max_allocation {
            return Err(VkError::new(format!(
                "a buffer of {size} bytes is over the device's largest allocation of {}",
                self.max_allocation
            )));
        }
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if self.bda {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let bci = vk::BufferCreateInfo::default()
            .size(size.max(4))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: a live device and a valid create info.
        let raw = unsafe { self.device.create_buffer(&bci, None) }
            .map_err(|e| vk_err("create_buffer", e))?;
        // SAFETY: `raw` was just created on this device.
        let req = unsafe { self.device.get_buffer_memory_requirements(raw) };
        let Some(ty) = select_memory_type(&self.mem, req.memory_type_bits, policy) else {
            // SAFETY: the buffer is unused.
            unsafe { self.device.destroy_buffer(raw, None) };
            let kind = match policy {
                MemoryPolicy::DeviceLocal => "device-local",
                MemoryPolicy::HostVisible { .. } | MemoryPolicy::HostOnly => "host-visible",
            };
            return Err(VkError::new(format!("no {kind} memory type")));
        };
        let mem = match self.take_memory(ty, req.size) {
            Ok(m) => m,
            // memory the host can see does not have to be the card's (S19-R182)
            Err(e) => match matches!(policy, MemoryPolicy::HostVisible { .. })
                .then(|| {
                    select_memory_type(&self.mem, req.memory_type_bits, MemoryPolicy::HostOnly)
                })
                .flatten()
                .filter(|_| e.out_of_memory())
            {
                Some(host) => self.take_memory(host, req.size).inspect_err(|_| {
                    // SAFETY: the buffer is unused.
                    unsafe { self.device.destroy_buffer(raw, None) };
                })?,
                None => {
                    // SAFETY: the buffer is unused.
                    unsafe { self.device.destroy_buffer(raw, None) };
                    return Err(e);
                }
            },
        };
        let alloc = if matches!(policy, MemoryPolicy::DeviceLocal) {
            use std::sync::atomic::Ordering::Relaxed;
            let live = LIVE_BYTES.fetch_add(req.size, Relaxed) + req.size;
            PEAK_BYTES.fetch_max(live, Relaxed);
            req.size
        } else {
            0
        };
        let mut b = self.bound(Buffer {
            raw,
            mem,
            size: size.max(4),
            alloc,
            addr: 0,
            dev: self.device.clone(),
            lease: None,
            shared: None,
        })?;
        if self.bda {
            let info = vk::BufferDeviceAddressInfo::default().buffer(b.raw);
            // SAFETY: `b` was created with the address usage on a device with the feature enabled.
            b.addr = unsafe { self.device.get_buffer_device_address(&info) };
        }
        Ok(b)
    }

    /// A device-local storage buffer of `size` bytes (also a transfer source and destination).
    ///
    /// # Errors
    /// [`VkError`] when the buffer or its memory cannot be created.
    pub fn buffer(&self, size: u64) -> Result<Buffer, VkError> {
        self.allocate(size, MemoryPolicy::DeviceLocal)
    }

    /// A storage buffer of `size` bytes in host memory, never in a device-local type: what is put off the card on
    /// purpose (the host copy of a windowed KV cache, ADR 0068) must not end up in video memory.
    pub(crate) fn host_only_buffer(&self, size: u64) -> Result<Buffer, VkError> {
        self.allocate(size, MemoryPolicy::HostOnly)
    }

    /// A device-local buffer for a dense weight: bound beside others in a shared slab, so the driver tracks a few
    /// allocations instead of one a tensor (S19-R190). A large weight, or one whose slab the card has no room for, is
    /// an allocation of its own. A slab goes when the last buffer in it does.
    pub(crate) fn weight_buffer(&self, size: u64) -> Result<Buffer, VkError> {
        let size = size.max(4);
        if size >= slab_plan::WEIGHT_OWN {
            return self.buffer(size);
        }
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if self.bda {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let bci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let mut made = Unbound {
            dev: &self.device,
            raw: Vec::with_capacity(1),
        };
        // SAFETY: a live device and a valid create info.
        let raw = unsafe { self.device.create_buffer(&bci, None) }
            .map_err(|e| vk_err("create_buffer", e))?;
        made.raw.push(raw);
        // SAFETY: `raw` was just created on this device.
        let req = unsafe { self.device.get_buffer_memory_requirements(raw) };
        let align = req.alignment.max(256);
        let mut current = self.weights.borrow_mut();
        let fits = current
            .as_ref()
            .filter(|(m, used)| used.next_multiple_of(align) + req.size <= m.size);
        if fits.is_none() {
            let previous = current.as_ref().map_or(0, |(m, _)| m.size);
            let memory = match self.slab_memory(
                req.memory_type_bits,
                slab_plan::weight_slab(previous, req.size),
            ) {
                Ok(memory) => memory,
                Err(e) if e.out_of_memory() => {
                    drop(current);
                    return self.buffer(size);
                }
                Err(e) => return Err(e),
            };
            *current = Some((std::sync::Arc::new(memory), 0));
        }
        let Some((memory, used)) = current.as_mut() else {
            return Err(VkError::new("no weight slab".into()));
        };
        let at = used.next_multiple_of(align);
        // SAFETY: the buffer is unbound, its range lies inside the slab and its offset meets its alignment.
        unsafe { self.device.bind_buffer_memory(raw, memory.mem, at) }
            .map_err(|e| vk_err("bind_buffer_memory", e))?;
        *used = at + req.size;
        made.raw.clear();
        let mut b = Buffer {
            raw,
            mem: memory.mem,
            size,
            alloc: 0,
            addr: 0,
            dev: self.device.clone(),
            lease: None,
            shared: Some(std::sync::Arc::clone(memory)),
        };
        if self.bda {
            let info = vk::BufferDeviceAddressInfo::default().buffer(b.raw);
            // SAFETY: created with the address usage on a device with the feature, and bound.
            b.addr = unsafe { self.device.get_buffer_device_address(&info) };
        }
        Ok(b)
    }

    /// `b` with its memory bound; a failure frees both.
    fn bound(&self, b: Buffer) -> Result<Buffer, VkError> {
        // SAFETY: the memory was sized and typed from the buffer's requirements, and neither has been bound yet.
        unsafe { self.device.bind_buffer_memory(b.raw, b.mem, 0) }
            .map_err(|e| vk_err("bind_buffer_memory", e))?;
        Ok(b)
    }

    /// Copies `data` into the device-local buffer `dst` (at offset 0) through a host-visible staging buffer; waits for the copy.
    /// Word-multiple copies up to `KEPT_COPY_MAX` (1 MiB) reuse a kept staging buffer.
    ///
    /// # Errors
    /// [`VkError`] when `data` is larger than the buffer or an API call fails.
    pub fn upload(&self, dst: &Buffer, data: &[u8]) -> Result<(), VkError> {
        if data.len() as u64 > dst.size {
            return Err(VkError::new(format!(
                "{} bytes into a buffer of {}",
                data.len(),
                dst.size
            )));
        }
        let len = data.len() as u64;
        if len > 0 && len <= KEPT_COPY_MAX && len.is_multiple_of(4) {
            // The separate stage, not the shared upload stage: that one may hold staged data that pending GPU work reads.
            return self.upload_many_separate(&[(dst, 0, data)]);
        }
        let stage = self.host_buffer(data.len() as u64, vk::MemoryPropertyFlags::empty())?;
        // SAFETY: the staging memory is host-visible and coherent, mapped for its whole size, and `data` fits it.
        unsafe {
            let ptr = self
                .device
                .map_memory(stage.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .map_err(|e| vk_err("map_memory", e))?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            self.device.unmap_memory(stage.mem);
        }
        let r = self.copy(&stage, dst, data.len() as u64);
        self.free_buffer(stage);
        r
    }

    /// Copies several byte slices into device-local buffers in one staging write and one submission. Every destination
    /// offset and length must be a multiple of 4, and `data.len()` must fit the destination buffer from `offset`.
    ///
    /// # Errors
    /// [`VkError`] when a range is out of bounds or misaligned, or an API call fails.
    pub fn upload_many(&self, parts: &[(&Buffer, u64, &[u8])]) -> Result<(), VkError> {
        self.upload_many_using(&self.upload_stage, parts)
    }

    /// As [`Vulkan::upload_many`] but through its own staging buffer, so it does not overwrite a prefetched layer's
    /// expert data in the expert staging buffer. For the layer-major prefill's per-chunk uploads.
    pub(crate) fn upload_many_separate(
        &self,
        parts: &[(&Buffer, u64, &[u8])],
    ) -> Result<(), VkError> {
        self.upload_many_using(&self.upload_many_stage, parts)
    }

    fn upload_many_using(
        &self,
        cell: &std::cell::RefCell<Option<HostBuffer>>,
        parts: &[(&Buffer, u64, &[u8])],
    ) -> Result<(), VkError> {
        if parts.is_empty() {
            return Ok(());
        }
        let mut rec = self.record()?;
        let res = self
            .record_upload_using(cell, &mut rec, parts)
            .and_then(|()| self.finish(&rec))
            .and_then(|()| self.submit(&rec));
        self.free_recorder(rec);
        res
    }

    /// Records, without submitting, the upload of `parts` into `rec`: the parts are checked and written into the staging
    /// buffer in `cell` (grown as needed), then copied into their destinations, then a barrier. The staged bytes are read
    /// when `rec` runs, so `cell` must not be written again until then. Empty `parts` record nothing.
    ///
    /// # Errors
    /// [`VkError`] when a range is out of bounds or misaligned, or the staging buffer cannot be allocated.
    fn record_upload_using(
        &self,
        cell: &std::cell::RefCell<Option<HostBuffer>>,
        rec: &mut Recorder,
        parts: &[(&Buffer, u64, &[u8])],
    ) -> Result<(), VkError> {
        if parts.is_empty() {
            return Ok(());
        }
        let mut layout = Vec::with_capacity(parts.len());
        let mut total = 0u64;
        for &(dst, dst_off, data) in parts {
            let len = data.len() as u64;
            if !dst_off.is_multiple_of(4) || !len.is_multiple_of(4) {
                return Err(VkError::new(
                    "upload_many offsets and lengths must be multiples of 4".into(),
                ));
            }
            if dst_off + len > dst.size {
                return Err(VkError::new(format!(
                    "upload_many {len} bytes at {dst_off} into a buffer of {}",
                    dst.size
                )));
            }
            layout.push((total, len));
            total += len;
        }
        {
            let mut st = cell.borrow_mut();
            let need = total.max(1 << 20);
            if st.as_ref().is_some_and(|b| b.buffer().size < need) {
                *st = None;
            }
            if st.is_none() {
                let size = if need > (16 << 20) {
                    need.next_multiple_of(16 << 20)
                } else {
                    need.next_power_of_two()
                };
                *st = Some(self.device_buffer_mapped(size)?);
            }
        }
        let mut st = cell.borrow_mut();
        let stage = st
            .as_mut()
            .ok_or_else(|| VkError::new("upload staging buffer missing".into()))?;
        for ((off, _), &(_, _, data)) in layout.iter().zip(parts) {
            stage.write(*off as usize, data)?;
        }
        drop(st);
        let st = cell.borrow();
        let stage = st
            .as_ref()
            .ok_or_else(|| VkError::new("upload staging buffer missing".into()))?;
        for ((off, len), &(dst, dst_off, _)) in layout.iter().zip(parts) {
            self.copy_range(
                rec,
                Bind::range(stage.buffer(), *off, *len),
                Bind::range(dst, dst_off, *len),
                *len,
            );
        }
        self.barrier(rec);
        Ok(())
    }

    /// Records, into `rec` and without submitting, the upload of `parts` through the staging buffer of
    /// [`Vulkan::record_upload`]'s own cell, then a barrier. The copies run when the caller submits `rec`, so the
    /// caller's first recording of a chunk can carry its own input rows. Same checks as [`Vulkan::upload_many`]. Call
    /// it at most once per recording, and never again before that recording has been submitted and waited for.
    ///
    /// # Errors
    /// [`VkError`] when a range is out of bounds or misaligned, or the staging buffer cannot be allocated.
    pub(crate) fn record_upload(
        &self,
        rec: &mut Recorder,
        parts: &[(&Buffer, u64, &[u8])],
    ) -> Result<(), VkError> {
        self.record_upload_using(&self.record_upload_stage, rec, parts)
    }

    /// The current capacity of the shared upload staging buffer (0 when none was reserved yet).
    pub(crate) fn upload_staging_bytes(&self) -> u64 {
        self.upload_stage
            .borrow()
            .as_ref()
            .map_or(0, |b| b.buffer().size)
    }

    /// Ensures the shared upload staging buffer holds at least `bytes` bytes. Must be called while no recorded
    /// upload using the staging buffer is pending (it may reallocate it).
    ///
    /// # Errors
    /// [`VkError`] when the mapped staging buffer cannot be allocated.
    pub(crate) fn reserve_upload_staging(&self, bytes: u64) -> Result<(), VkError> {
        let mut st = self.upload_stage.borrow_mut();
        if st.as_ref().is_none_or(|b| b.buffer().size < bytes) {
            let size = if bytes > (16 << 20) {
                bytes.next_multiple_of(16 << 20)
            } else {
                bytes.max(1 << 20).next_power_of_two()
            };
            *st = None;
            *st = Some(self.device_buffer_mapped(size)?);
        }
        Ok(())
    }

    /// Writes `(data, padded_len)` parts sequentially into the shared staging buffer starting at `offset` (zero-filling
    /// each part's padding) without recording any GPU copy, for a later [`Vulkan::record_staged_copies`]. Returns the
    /// end offset.
    ///
    /// # Errors
    /// [`VkError`] when a range leaves the staging buffer, is misaligned, or the staging buffer is missing.
    pub(crate) fn stage_upload_parts(
        &self,
        offset: u64,
        parts: &[(&[u8], u64)],
    ) -> Result<u64, VkError> {
        if parts.is_empty() {
            return Ok(offset);
        }
        if !offset.is_multiple_of(4) {
            return Err(VkError::new(
                "staged upload offsets must be multiples of 4".into(),
            ));
        }
        let mut layout = Vec::with_capacity(parts.len());
        let mut at = offset;
        for &(data, dst_len) in parts {
            if !dst_len.is_multiple_of(4) || data.len() as u64 > dst_len {
                return Err(VkError::new(
                    "staged upload parts must be word aligned and hold the data".into(),
                ));
            }
            layout.push((at, dst_len));
            at = at
                .checked_add(dst_len)
                .ok_or_else(|| VkError::new("upload staging layout overflows".into()))?;
        }
        let mut st = self.upload_stage.borrow_mut();
        let stage = st
            .as_mut()
            .ok_or_else(|| VkError::new("upload staging buffer missing".into()))?;
        if at > stage.buf.size {
            return Err(VkError::new(
                "upload staging buffer is smaller than the requested offset".into(),
            ));
        }
        let base = stage.ptr as usize;
        let stage_size = stage.buf.size as usize;
        use rayon::prelude::*;
        layout.par_iter().zip(parts.par_iter()).try_for_each(
            |((off, dst_len), &(data, _))| -> Result<(), VkError> {
                let start = *off as usize;
                let end = start
                    .checked_add(*dst_len as usize)
                    .filter(|&e| e <= stage_size)
                    .ok_or_else(|| VkError::new("upload part leaves the staging buffer".into()))?;
                let n = data.len();
                // SAFETY: the layout ranges are disjoint and within the mapped staging buffer; only this job writes
                // `dst`, and the jobs finish before the function returns.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((base + start) as *mut u8, end - start)
                };
                dst[..n].copy_from_slice(data);
                dst[n..].fill(0);
                Ok(())
            },
        )?;
        Ok(at)
    }

    /// As [`Vulkan::stage_upload_parts`], but each part carries its absolute offset in the staging buffer, so parts
    /// can leave gaps (the gaps are not written).
    ///
    /// # Errors
    /// [`VkError`] when a range leaves the staging buffer, is misaligned, or the staging buffer is missing.
    pub(crate) fn stage_upload_parts_at(&self, parts: &[(u64, &[u8], u64)]) -> Result<(), VkError> {
        if parts.is_empty() {
            return Ok(());
        }
        let mut layout = Vec::with_capacity(parts.len());
        for &(offset, data, dst_len) in parts {
            if !offset.is_multiple_of(4)
                || !dst_len.is_multiple_of(4)
                || data.len() as u64 > dst_len
            {
                return Err(VkError::new(
                    "staged upload parts must be word aligned and hold the data".into(),
                ));
            }
            let end = offset
                .checked_add(dst_len)
                .ok_or_else(|| VkError::new("upload staging layout overflows".into()))?;
            layout.push((offset, dst_len, end));
        }
        let mut st = self.upload_stage.borrow_mut();
        let stage = st
            .as_mut()
            .ok_or_else(|| VkError::new("upload staging buffer missing".into()))?;
        let stage_size = stage.buf.size;
        for &(offset, _, end) in &layout {
            if offset >= stage_size || end > stage_size {
                return Err(VkError::new(
                    "upload staging buffer is smaller than the requested offset".into(),
                ));
            }
        }
        let base = stage.ptr as usize;
        use rayon::prelude::*;
        layout.par_iter().zip(parts.par_iter()).try_for_each(
            |(&(offset, dst_len, end), &(_, data, _))| -> Result<(), VkError> {
                let start = offset as usize;
                let end = end as usize;
                // SAFETY: the caller's parts are disjoint and within the mapped staging buffer (the dictionary checks
                // this; disjointness is the caller's contract), only this job writes the range, and all jobs finish
                // before returning.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((base + start) as *mut u8, end - start)
                };
                let n = data.len();
                dst[..n].copy_from_slice(data);
                dst[n..dst_len as usize].fill(0);
                Ok(())
            },
        )
    }

    /// Records copies from the already staged regions (`dst`, `dst_off`, `stage_off`, `len`) into `rec` and adds a
    /// barrier, without writing host data (the data was placed by [`Vulkan::stage_upload_parts`]). The staging buffer
    /// must hold the ranges.
    ///
    /// # Errors
    /// [`VkError`] when a range is out of bounds or misaligned, or the staging buffer is missing.
    pub(crate) fn record_staged_copies(
        &self,
        rec: &mut Recorder,
        parts: &[(&Buffer, u64, u64, u64)],
    ) -> Result<(), VkError> {
        if parts.is_empty() {
            return Ok(());
        }
        let st = self.upload_stage.borrow();
        let stage = st
            .as_ref()
            .ok_or_else(|| VkError::new("upload staging buffer missing".into()))?;
        for &(dst, dst_off, stage_off, len) in parts {
            if !dst_off.is_multiple_of(4) || !stage_off.is_multiple_of(4) || !len.is_multiple_of(4)
            {
                return Err(VkError::new("staged copies must be word aligned".into()));
            }
            if dst_off + len > dst.size || stage_off + len > stage.buf.size {
                return Err(VkError::new(
                    "staged copy leaves its source or destination buffer".into(),
                ));
            }
            self.copy_range(
                rec,
                Bind::range(&stage.buf, stage_off, len),
                Bind::range(dst, dst_off, len),
                len,
            );
        }
        self.barrier(rec);
        Ok(())
    }

    /// As [`Vulkan::record_upload_many_padded`], but writes at a caller-chosen `offset` in the shared staging buffer
    /// (after [`Vulkan::reserve_upload_staging`]) and returns the end offset. Batches at disjoint offsets can be
    /// written by the host and submitted one after another without waiting for the earlier copies.
    ///
    /// # Errors
    /// [`VkError`] when a range is out of bounds or misaligned, the staging buffer is too small, or an API call fails.
    pub(crate) fn record_upload_many_padded_at(
        &self,
        rec: &mut Recorder,
        offset: u64,
        parts: &[(&Buffer, u64, &[u8], u64)],
    ) -> Result<u64, VkError> {
        if parts.is_empty() {
            return Ok(offset);
        }
        let mut layout = Vec::with_capacity(parts.len());
        let mut at = offset;
        for &(dst, dst_off, data, dst_len) in parts {
            if !dst_off.is_multiple_of(4)
                || !dst_len.is_multiple_of(4)
                || !offset.is_multiple_of(4)
                || data.len() as u64 > dst_len
            {
                return Err(VkError::new(
                    "upload_many_padded ranges must be word aligned and hold the data".into(),
                ));
            }
            if dst_off + dst_len > dst.size {
                return Err(VkError::new(format!(
                    "upload_many_padded {dst_len} bytes at {dst_off} into a buffer of {}",
                    dst.size
                )));
            }
            layout.push((at, dst_len));
            at = at
                .checked_add(dst_len)
                .ok_or_else(|| VkError::new("upload staging layout overflows".into()))?;
        }
        let mut st = self.upload_stage.borrow_mut();
        let stage = st
            .as_mut()
            .ok_or_else(|| VkError::new("upload staging buffer missing".into()))?;
        if at > stage.buf.size {
            return Err(VkError::new(
                "upload staging buffer is smaller than the requested offset".into(),
            ));
        }
        let base = stage.ptr as usize;
        let stage_size = stage.buf.size as usize;
        use rayon::prelude::*;
        layout.par_iter().zip(parts.par_iter()).try_for_each(
            |((off, dst_len), &(_, _, data, _))| -> Result<(), VkError> {
                let start = *off as usize;
                let end = start
                    .checked_add(*dst_len as usize)
                    .filter(|&e| e <= stage_size)
                    .ok_or_else(|| VkError::new("upload part leaves the staging buffer".into()))?;
                let n = data.len();
                if n as u64 > *dst_len {
                    return Err(VkError::new("upload data larger than its part".into()));
                }
                // SAFETY: the layout ranges are disjoint (each starts at the sum of the previous lengths) and within the
                // mapped staging buffer (`end <= stage_size`); only this job writes `dst`, and the jobs finish before the
                // function returns.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((base + start) as *mut u8, end - start)
                };
                dst[..n].copy_from_slice(data);
                dst[n..].fill(0);
                Ok(())
            },
        )?;
        for ((off, dst_len), &(dst, dst_off, _, _)) in layout.iter().zip(parts) {
            self.copy_range(
                rec,
                Bind::range(stage.buffer(), *off, *dst_len),
                Bind::range(dst, dst_off, *dst_len),
                *dst_len,
            );
        }
        self.barrier(rec);
        Ok(at)
    }

    /// As [`Vulkan::upload_many_padded`], but writes the staging data and records only the copies and the barrier into
    /// `rec`; the caller submits and waits for it before using the destination buffers. The shared upload staging must
    /// not be written by another upload until `rec` has been submitted and waited for.
    ///
    /// # Errors
    /// [`VkError`] when a range is out of bounds or misaligned, or an API call fails.
    pub(crate) fn record_upload_many_padded(
        &self,
        rec: &mut Recorder,
        parts: &[(&Buffer, u64, &[u8], u64)],
    ) -> Result<(), VkError> {
        if parts.is_empty() {
            return Ok(());
        }
        let mut layout = Vec::with_capacity(parts.len());
        let mut total = 0u64;
        for &(dst, dst_off, data, dst_len) in parts {
            if !dst_off.is_multiple_of(4)
                || !dst_len.is_multiple_of(4)
                || data.len() as u64 > dst_len
            {
                return Err(VkError::new(
                    "upload_many_padded ranges must be word aligned and hold the data".into(),
                ));
            }
            if dst_off + dst_len > dst.size {
                return Err(VkError::new(format!(
                    "upload_many_padded {dst_len} bytes at {dst_off} into a buffer of {}",
                    dst.size
                )));
            }
            layout.push((total, dst_len));
            total += dst_len;
        }
        {
            let mut st = self.upload_stage.borrow_mut();
            let need = total.max(1 << 20);
            if st.as_ref().is_some_and(|b| b.buffer().size < need) {
                *st = None;
            }
            if st.is_none() {
                let size = if need > (16 << 20) {
                    need.next_multiple_of(16 << 20)
                } else {
                    need.next_power_of_two()
                };
                *st = Some(self.device_buffer_mapped(size)?);
            }
        }
        let mut st = self.upload_stage.borrow_mut();
        let stage = st
            .as_mut()
            .ok_or_else(|| VkError::new("upload staging buffer missing".into()))?;
        // The parts are disjoint ranges of the staging mapping: write them in parallel (the expert uploads are
        // hundreds of MiB per token, and a single-threaded copy is a measured decode bottleneck).
        let base = stage.ptr as usize;
        let stage_size = stage.buf.size as usize;
        use rayon::prelude::*;
        layout.par_iter().zip(parts.par_iter()).try_for_each(
            |((off, dst_len), &(_, _, data, _))| -> Result<(), VkError> {
                let start = *off as usize;
                let end = start
                    .checked_add(*dst_len as usize)
                    .filter(|&e| e <= stage_size)
                    .ok_or_else(|| VkError::new("upload part leaves the staging buffer".into()))?;
                let n = data.len();
                if n as u64 > *dst_len {
                    return Err(VkError::new("upload data larger than its part".into()));
                }
                // SAFETY: the layout ranges are disjoint (each starts at the sum of the previous lengths) and within the
                // mapped staging buffer (`end <= stage_size`); only this job writes `dst`, and the jobs finish before the
                // function returns.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((base + start) as *mut u8, end - start)
                };
                dst[..n].copy_from_slice(data);
                dst[n..].fill(0);
                Ok(())
            },
        )?;
        for ((off, dst_len), &(dst, dst_off, _, _)) in layout.iter().zip(parts) {
            self.copy_range(
                rec,
                Bind::range(stage.buffer(), *off, *dst_len),
                Bind::range(dst, dst_off, *dst_len),
                *dst_len,
            );
        }
        self.barrier(rec);
        Ok(())
    }

    /// Copies several byte slices into device-local buffers like [`Vulkan::upload_many`], but each part writes its
    /// source bytes and zero-fills the rest of `dst_len` in the staging buffer (for padded quant blocks). Destination
    /// offsets and lengths must be multiples of 4; a slice may be shorter than `dst_len`.
    ///
    /// # Errors
    /// [`VkError`] when a range is out of bounds or misaligned, or an API call fails.
    pub fn upload_many_padded(&self, parts: &[(&Buffer, u64, &[u8], u64)]) -> Result<(), VkError> {
        let mut rec = self.record()?;
        if let Err(e) = self.record_upload_many_padded(&mut rec, parts) {
            self.free_recorder(rec);
            return Err(e);
        }
        let done = self.finish(&rec).and_then(|()| self.submit(&rec));
        self.free_recorder(rec);
        done
    }

    /// Reads `size` bytes from the start of the device-local buffer `src` through a host-visible staging buffer.
    /// Word-multiple reads up to `KEPT_COPY_MAX` (1 MiB) reuse the kept readback buffer.
    ///
    /// # Errors
    /// [`VkError`] when `size` is larger than the buffer or an API call fails.
    pub fn download(&self, src: &Buffer, size: u64) -> Result<Vec<u8>, VkError> {
        if size > src.size {
            return Err(VkError::new(format!(
                "{size} bytes from a buffer of {}",
                src.size
            )));
        }
        if size > 0 && size <= KEPT_COPY_MAX && size.is_multiple_of(4) {
            return self
                .download_many(&[(src, size)])?
                .pop()
                .ok_or_else(|| VkError::new("download_many returned no buffer".into()));
        }
        let stage = self.host_buffer(size, vk::MemoryPropertyFlags::HOST_CACHED)?;
        let r = self.copy(src, &stage, size);
        let out = r.and_then(|()| {
            // SAFETY: the copy finished (waited for); the staging memory is host-visible and coherent and holds `size` bytes.
            unsafe {
                let ptr = self
                    .device
                    .map_memory(stage.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                    .map_err(|e| vk_err("map_memory", e))?;
                let mut v = vec![0u8; size as usize];
                std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), v.as_mut_ptr(), size as usize);
                self.device.unmap_memory(stage.mem);
                Ok(v)
            }
        });
        self.free_buffer(stage);
        out
    }

    /// Reads the first `size` bytes of each `(buffer, size)` through one kept staging buffer of at most [`READBACK_STAGE`] bytes: a
    /// submission per staging-full of data (small buffers share one), so the host-visible memory held stays bounded however large the
    /// session is. A zero size gives an empty vector.
    ///
    /// # Errors
    /// [`VkError`] when a size is larger than its buffer or an API call fails.
    pub fn download_many(&self, parts: &[(&Buffer, u64)]) -> Result<Vec<Vec<u8>>, VkError> {
        for (b, n) in parts {
            if *n > b.size {
                return Err(VkError::new(format!(
                    "{n} bytes from a buffer of {}",
                    b.size
                )));
            }
        }
        let sizes: Vec<u64> = parts.iter().map(|(_, n)| *n).collect();
        let mut out: Vec<Vec<u8>> = parts
            .iter()
            .map(|(_, n)| Vec::with_capacity(*n as usize))
            .collect();
        for pieces in plan::readbacks(&sizes, READBACK_STAGE) {
            let total: u64 = pieces.iter().map(|p| p.2.next_multiple_of(16)).sum();
            let mut cache = self.readback.borrow_mut();
            if cache.as_ref().is_none_or(|h| h.buf.size < total) {
                *cache = None;
                // grow in steps of 16 MiB up to the cap
                let size = total.next_multiple_of(16 << 20).min(READBACK_STAGE);
                *cache = Some(self.host_readback_mapped(size)?);
            }
            let Some(stage) = cache.as_ref() else {
                return Err(VkError::new("no staging buffer".into()));
            };
            let mut rec = self.record()?;
            let mut off = 0u64;
            for &(i, src, len) in &pieces {
                self.copy_range(
                    &mut rec,
                    Bind::range(parts[i].0, src, len),
                    Bind::range(&stage.buf, off, len),
                    len,
                );
                off += len.next_multiple_of(16);
            }
            self.barrier(&mut rec);
            let done = self.finish(&rec).and_then(|()| self.submit(&rec));
            self.free_recorder(rec);
            done?;
            let mut off = 0u64;
            for &(i, _, len) in &pieces {
                out[i].extend_from_slice(&stage.read(off as usize, len as usize)?);
                off += len.next_multiple_of(16);
            }
        }
        Ok(out)
    }

    /// A host-visible, host-coherent buffer for staging transfers (preferring `prefer` when available); not counted by [`device_bytes`].
    fn host_buffer(&self, size: u64, prefer: vk::MemoryPropertyFlags) -> Result<Buffer, VkError> {
        self.allocate(size, MemoryPolicy::HostVisible { prefer })
    }

    /// Copies `size` bytes between two buffers and waits.
    fn copy(&self, src: &Buffer, dst: &Buffer, size: u64) -> Result<(), VkError> {
        refuse_if_hung(&self.device)?;
        let cbai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: a live device and pool.
        let cb = unsafe { self.device.allocate_command_buffers(&cbai) }
            .map_err(|e| vk_err("allocate_command_buffers", e))?[0];
        let region = [vk::BufferCopy::default().size(size)];
        let bi = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let cbs = [cb];
        let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
        // SAFETY: the command buffer is recorded once with live buffers that outlive its execution, which is waited for before returning.
        let r = unsafe {
            self.device
                .begin_command_buffer(cb, &bi)
                .and_then(|()| {
                    self.device.cmd_copy_buffer(cb, src.raw, dst.raw, &region);
                    self.device.end_command_buffer(cb)
                })
                .and_then(|()| {
                    let fence = self
                        .device
                        .create_fence(&vk::FenceCreateInfo::default(), None)?;
                    let r = self
                        .device
                        .queue_submit(self.queue, &submit, fence)
                        .and_then(|()| wait_fence(&self.device, fence));
                    if !hung(&self.device) {
                        self.device.destroy_fence(fence, None);
                    }
                    r
                })
        };
        if !hung(&self.device) {
            // SAFETY: the submission finished or never started (a hung device is skipped: it may still be running).
            unsafe { self.device.free_command_buffers(self.pool, &cbs) };
        }
        r.map_err(|e| vk_err("copy", e))
    }

    /// A compute pipeline from `spirv` (entry `main`) with `n_buffers` storage buffers at set 0 and `push_bytes` bytes of push constants,
    /// requiring a full subgroup of `subgroup` lanes when given.
    ///
    /// # Errors
    /// [`VkError`] for invalid SPIR-V or a failing API call.
    pub fn pipeline(
        &self,
        spirv: &[u8],
        n_buffers: u32,
        push_bytes: u32,
        subgroup: Option<u32>,
    ) -> Result<Pipeline, VkError> {
        self.pipeline_named("main", spirv, n_buffers, push_bytes, subgroup)
    }

    /// [`Self::pipeline`] with an explicit SPIR-V entry-point name (`main` for every GLSL shader; the Rust function
    /// name for a rust-gpu kernel, which is its multi-module entry point).
    ///
    /// # Errors
    /// [`VkError`] for an invalid entry name or SPIR-V, or a failing API call.
    pub fn pipeline_named(
        &self,
        entry: &str,
        spirv: &[u8],
        n_buffers: u32,
        push_bytes: u32,
        subgroup: Option<u32>,
    ) -> Result<Pipeline, VkError> {
        let entry = std::ffi::CString::new(entry)
            .map_err(|_| VkError::new("entry point name contains NUL".into()))?;
        if !spirv.len().is_multiple_of(4) {
            return Err(VkError::new("SPIR-V is not a whole number of words".into()));
        }
        let words: Vec<u32> = spirv
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let smci = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: a live device and valid SPIR-V words that live through the call.
        let module = unsafe { self.device.create_shader_module(&smci, None) }
            .map_err(|e| vk_err("create_shader_module", e))?;
        let binds: Vec<_> = (0..n_buffers)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dslci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&binds);
        // SAFETY: a live device and a valid create info.
        let set_layout = unsafe { self.device.create_descriptor_set_layout(&dslci, None) }
            .map_err(|e| vk_err("create_descriptor_set_layout", e))?;
        let layouts = [set_layout];
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_bytes)];
        let mut plci = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);
        if push_bytes > 0 {
            plci = plci.push_constant_ranges(&ranges);
        }
        // SAFETY: as above.
        let layout = unsafe { self.device.create_pipeline_layout(&plci, None) }
            .map_err(|e| vk_err("create_pipeline_layout", e))?;
        let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(subgroup.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(entry.as_c_str());
        if subgroup.is_some() {
            stage = stage
                .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                .push_next(&mut req);
        }
        let cpci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        // SAFETY: everything the create info points to lives until the call returns.
        let raw = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &cpci, None)
        }
        .map_err(|(_, e)| vk_err("create_compute_pipelines", e))?[0];
        Ok(Pipeline {
            raw,
            layout,
            set_layout,
            module,
            n_buffers,
            dev: self.device.clone(),
            label: String::new(),
        })
    }

    /// Runs `iters` dispatches of `pipeline` over `buffers` with push constants `push` and the grid `groups`, returning the GPU time of
    /// the whole run in nanoseconds (timestamp queries around it). With `fill`, the buffers are filled with that 32-bit pattern first (a
    /// throughput probe with no real data); `None` leaves their contents.
    ///
    /// # Errors
    /// [`VkError`] when recording, submitting or the wait fails.
    pub fn time_dispatches(
        &self,
        pipeline: &Pipeline,
        buffers: &[&Buffer],
        push: &[u8],
        groups: [u32; 3],
        iters: u32,
        fill: Option<u32>,
    ) -> Result<f64, VkError> {
        refuse_if_hung(&self.device)?;
        if buffers.len() as u32 != pipeline.n_buffers {
            return Err(VkError::new(format!(
                "{} buffers for a pipeline of {}",
                buffers.len(),
                pipeline.n_buffers
            )));
        }
        let cbai = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: a live device and pool.
        let cb = unsafe { self.device.allocate_command_buffers(&cbai) }
            .map_err(|e| vk_err("allocate_command_buffers", e))?[0];
        let qpci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        // SAFETY: as above.
        let qp = unsafe { self.device.create_query_pool(&qpci, None) }
            .map_err(|e| vk_err("create_query_pool", e))?;
        let infos: Vec<_> = buffers
            .iter()
            .map(|b| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b.raw)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        let bi = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
        // SAFETY: the command buffer is recorded once, outside any render pass, with live handles that outlive its execution (the wait below).
        unsafe {
            self.device
                .begin_command_buffer(cb, &bi)
                .map_err(|e| vk_err("begin_command_buffer", e))?;
            if let Some(fill) = fill {
                for b in buffers {
                    self.device
                        .cmd_fill_buffer(cb, b.raw, 0, vk::WHOLE_SIZE, fill);
                }
            }
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
            self.device.cmd_reset_query_pool(cb, qp, 0, 2);
            self.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline.raw);
            self.push_desc.cmd_push_descriptor_set(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &writes,
            );
            if !push.is_empty() {
                self.device.cmd_push_constants(
                    cb,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            self.device
                .cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 0);
            for _ in 0..iters {
                self.device
                    .cmd_dispatch(cb, groups[0], groups[1], groups[2]);
            }
            self.device
                .cmd_write_timestamp(cb, vk::PipelineStageFlags::COMPUTE_SHADER, qp, 1);
            self.device
                .end_command_buffer(cb)
                .map_err(|e| vk_err("end_command_buffer", e))?;
        }
        let cbs = [cb];
        let submit = [vk::SubmitInfo::default().command_buffers(&cbs)];
        // SAFETY: the queue belongs to this device; the submission is waited for before anything is destroyed.
        let result = unsafe {
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| vk_err("create_fence", e))?;
            let r = self
                .device
                .queue_submit(self.queue, &submit, fence)
                .and_then(|()| wait_fence(&self.device, fence));
            if !hung(&self.device) {
                self.device.destroy_fence(fence, None);
            }
            r
        };
        result.map_err(|e| vk_err("submit", e))?;
        let mut ts = [0u64; 2];
        // SAFETY: the query pool holds the two timestamps written by the finished submission.
        let got = unsafe {
            self.device.get_query_pool_results(
                qp,
                0,
                &mut ts,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        // SAFETY: the submission finished (the fence wait above).
        unsafe {
            self.device.destroy_query_pool(qp, None);
            self.device.free_command_buffers(self.pool, &cbs);
        }
        got.map_err(|e| vk_err("query results", e))?;
        Ok(ts[1].wrapping_sub(ts[0]) as f64 * f64::from(self.props.limits.timestamp_period))
    }

    /// A persistent host-visible buffer of `size` bytes, mapped for good.
    ///
    /// # Errors
    /// [`VkError`] when the buffer, its memory or the mapping fails.
    pub fn host_buffer_mapped(&self, size: u64) -> Result<HostBuffer, VkError> {
        self.host_buffer_mapped_with(size, vk::MemoryPropertyFlags::empty())
    }

    /// As [`Vulkan::host_buffer_mapped`] for data the CPU reads back (logits): host-cached memory when the device has it.
    ///
    /// # Errors
    /// As [`Vulkan::host_buffer_mapped`].
    pub fn host_readback_mapped(&self, size: u64) -> Result<HostBuffer, VkError> {
        self.host_buffer_mapped_with(size, vk::MemoryPropertyFlags::HOST_CACHED)
    }

    /// As [`Vulkan::host_buffer_mapped`] for data the shaders read many times: the card's own memory when the CPU can reach it
    /// (resizable BAR), so it needs no copy; host memory otherwise. Write it only: reading it back is very slow.
    ///
    /// # Errors
    /// As [`Vulkan::host_buffer_mapped`].
    pub fn device_buffer_mapped(&self, size: u64) -> Result<HostBuffer, VkError> {
        self.host_buffer_mapped_with(size, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    fn host_buffer_mapped_with(
        &self,
        size: u64,
        prefer: vk::MemoryPropertyFlags,
    ) -> Result<HostBuffer, VkError> {
        let buf = self.host_buffer(size, prefer)?;
        // SAFETY: the memory is host-visible and was just allocated; it stays mapped until `free_host_buffer`.
        let ptr = unsafe {
            self.device
                .map_memory(buf.mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(|e| vk_err("map_memory", e))?;
        Ok(HostBuffer {
            buf,
            ptr: ptr.cast::<u8>(),
        })
    }

    /// Frees a persistent host buffer.
    pub fn free_host_buffer(&self, b: HostBuffer) {
        drop(b);
    }

    /// Starts recording a command buffer.
    ///
    /// # Errors
    /// [`VkError`] when the command buffer cannot be allocated or begun.
    pub fn record(&self) -> Result<Recorder, VkError> {
        let cb = if let Some(cb) = self.rec_pool.borrow_mut().pop() {
            cb
        } else {
            let cbai = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: a live device and pool.
            unsafe { self.device.allocate_command_buffers(&cbai) }
                .map_err(|e| vk_err("allocate_command_buffers", e))?[0]
        };
        #[cfg(test)]
        strata_testkit::faults::recorder(1);
        let rec = Recorder {
            cb,
            dispatches: 0,
            error: None,
            prof: None,
        };
        let bi = vk::CommandBufferBeginInfo::default();
        // SAFETY: a fresh command buffer in the initial state.
        if let Err(e) = unsafe { self.device.begin_command_buffer(cb, &bi) } {
            self.free_recorder(rec);
            return Err(vk_err("begin_command_buffer", e));
        }
        Ok(rec)
    }

    /// A finished command buffer of what `fill` records; a failure frees it.
    pub(crate) fn recorded(
        &self,
        fill: impl FnOnce(&mut Recorder) -> Result<(), VkError>,
    ) -> Result<Recorder, VkError> {
        let mut rec = self.record()?;
        match fill(&mut rec).and_then(|()| self.finish(&rec)) {
            Ok(()) => Ok(rec),
            Err(e) => {
                self.free_recorder(rec);
                Err(e)
            }
        }
    }

    /// As [`Vulkan::record`], with a timestamp before and after each of up to `max_dispatches` dispatches; read them with
    /// [`Vulkan::profile`] after the submission.
    ///
    /// # Errors
    /// [`VkError`] when the command buffer or the query pool cannot be created.
    pub fn record_profiled(&self, max_dispatches: u32) -> Result<Recorder, VkError> {
        let mut rec = self.record()?;
        let qpci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2 * max_dispatches);
        // SAFETY: a live device; the pool is reset before its first use inside the recording command buffer.
        let qp = unsafe {
            let qp = self
                .device
                .create_query_pool(&qpci, None)
                .map_err(|e| vk_err("create_query_pool", e))?;
            self.device
                .cmd_reset_query_pool(rec.cb, qp, 0, 2 * max_dispatches);
            qp
        };
        rec.prof = Some((qp, Vec::new()));
        Ok(rec)
    }

    /// The labelled durations in nanoseconds of every dispatch of a submitted profiled recorder, in order.
    ///
    /// # Errors
    /// [`VkError`] when the recorder is not a profiled one or the results cannot be read.
    pub fn profile(&self, rec: &Recorder) -> Result<Vec<(String, f64)>, VkError> {
        let Some((qp, labels)) = &rec.prof else {
            return Err(VkError::new("not a profiled recorder".into()));
        };
        let mut ts = vec![0u64; 2 * labels.len()];
        // SAFETY: the pool holds the timestamps written by the finished submission.
        unsafe {
            self.device.get_query_pool_results(
                *qp,
                0,
                &mut ts,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(|e| vk_err("query results", e))?;
        let period = f64::from(self.props.limits.timestamp_period);
        Ok(labels
            .iter()
            .enumerate()
            .map(|(i, l)| {
                (
                    l.clone(),
                    ts[2 * i + 1].wrapping_sub(ts[2 * i]) as f64 * period,
                )
            })
            .collect())
    }

    /// The end of a binding's range, after checking it against its buffer and, for a storage binding, the offset alignment.
    fn checked_bind(&self, b: Bind<'_>, storage: bool) -> Result<u64, VkError> {
        let invalid = || {
            VkError::new(format!(
                "binding at {} with size {:?} outside a {}-byte buffer",
                b.offset, b.size, b.buffer.size
            ))
        };
        if b.offset >= b.buffer.size {
            return Err(invalid());
        }
        if storage {
            let alignment = self.props.limits.min_storage_buffer_offset_alignment;
            if alignment != 0 && !b.offset.is_multiple_of(alignment) {
                return Err(VkError::new(format!(
                    "storage binding offset {} is not a multiple of {alignment}",
                    b.offset
                )));
            }
        }
        let available = b.buffer.size - b.offset;
        let size = b.size.unwrap_or(available);
        if size == 0 {
            return Err(VkError::new(format!(
                "zero-length range at {} in a {}-byte buffer",
                b.offset, b.buffer.size
            )));
        }
        if size > available {
            return Err(invalid());
        }
        let max_range = u64::from(self.props.limits.max_storage_buffer_range);
        if storage && size > max_range {
            return Err(VkError::new(format!(
                "a binding of {size} bytes is over the device's largest storage range of {max_range}"
            )));
        }
        Ok(b.offset + size)
    }

    /// Records one dispatch of `pipeline` over the bound ranges with push constants `push`.
    ///
    /// # Errors
    /// [`VkError`] for a wrong number of buffers or a binding outside its buffer or offset alignment.
    pub fn dispatch(
        &self,
        rec: &mut Recorder,
        pipeline: &Pipeline,
        binds: &[Bind<'_>],
        push: &[u8],
        groups: [u32; 3],
    ) -> Result<(), VkError> {
        if binds.len() as u32 != pipeline.n_buffers {
            return Err(VkError::new(format!(
                "{} buffers for a pipeline of {}",
                binds.len(),
                pipeline.n_buffers
            )));
        }
        const MAX_BINDINGS: usize = 16;
        if binds.len() > MAX_BINDINGS {
            return Err(VkError::new(format!(
                "{} buffers exceed the {MAX_BINDINGS}-binding stack limit",
                binds.len()
            )));
        }
        let mut infos = [vk::DescriptorBufferInfo::default(); MAX_BINDINGS];
        for (i, b) in binds.iter().enumerate() {
            self.checked_bind(*b, true)?;
            infos[i] = vk::DescriptorBufferInfo::default()
                .buffer(b.buffer.raw)
                .offset(b.offset)
                .range(b.size.unwrap_or(vk::WHOLE_SIZE));
        }
        let mut writes = [vk::WriteDescriptorSet::default(); MAX_BINDINGS];
        for (i, info) in infos.iter().enumerate().take(binds.len()) {
            writes[i] = vk::WriteDescriptorSet::default()
                .dst_binding(i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(info));
        }
        let n = binds.len();
        // SAFETY: the command buffer is in the recording state; the handles live as long as the command buffer is used (the caller keeps the
        // buffers and pipelines until it frees the recorder).
        unsafe {
            if let Some((qp, labels)) = rec.prof.as_mut() {
                self.device.cmd_write_timestamp(
                    rec.cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    *qp,
                    2 * labels.len() as u32,
                );
                labels.push(pipeline.label.clone());
            }
            self.device
                .cmd_bind_pipeline(rec.cb, vk::PipelineBindPoint::COMPUTE, pipeline.raw);
            self.push_desc.cmd_push_descriptor_set(
                rec.cb,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &writes[..n],
            );
            if !push.is_empty() {
                self.device.cmd_push_constants(
                    rec.cb,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            self.device
                .cmd_dispatch(rec.cb, groups[0], groups[1], groups[2]);
            if let Some((qp, labels)) = rec.prof.as_ref() {
                self.device.cmd_write_timestamp(
                    rec.cb,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    *qp,
                    2 * labels.len() as u32 - 1,
                );
            }
        }
        rec.dispatches += 1;
        Ok(())
    }

    /// Records a barrier: everything written so far by earlier dispatches, copies and fills is visible to the later ones.
    pub fn barrier(&self, rec: &mut Recorder) {
        let b = [vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::HOST_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::HOST_READ,
            )];
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER
            | vk::PipelineStageFlags::TRANSFER
            | vk::PipelineStageFlags::HOST;
        // SAFETY: the command buffer is in the recording state.
        unsafe {
            self.device.cmd_pipeline_barrier(
                rec.cb,
                stages,
                stages,
                vk::DependencyFlags::empty(),
                &b,
                &[],
                &[],
            )
        };
    }

    /// Records a copy of `bytes` bytes between two buffers. An invalid range is kept in the recorder and returned by
    /// [`Vulkan::finish`], since this recording API cannot return an error itself.
    pub fn copy_range(&self, rec: &mut Recorder, src: Bind<'_>, dst: Bind<'_>, bytes: u64) {
        let checked = (|| {
            if bytes == 0 {
                return Err(VkError::new("zero-byte buffer copy".into()));
            }
            if !src.offset.is_multiple_of(4)
                || !dst.offset.is_multiple_of(4)
                || !bytes.is_multiple_of(4)
            {
                return Err(VkError::new(format!(
                    "copy source offset {}, destination offset {} and size {bytes} must be multiples of 4",
                    src.offset, dst.offset
                )));
            }
            let src_end = self.checked_bind(src, false)?;
            let dst_end = self.checked_bind(dst, false)?;
            if bytes > src_end - src.offset || bytes > dst_end - dst.offset {
                return Err(VkError::new(format!(
                    "copy of {bytes} bytes from {} with size {:?} to {} with size {:?}",
                    src.offset, src.size, dst.offset, dst.size
                )));
            }
            Ok(())
        })();
        if let Err(e) = checked {
            if rec.error.is_none() {
                rec.error = Some(e.what);
            }
            return;
        }
        let region = [vk::BufferCopy::default()
            .src_offset(src.offset)
            .dst_offset(dst.offset)
            .size(bytes)];
        // SAFETY: the command buffer is in the recording state and both ranges were checked above.
        unsafe {
            self.device
                .cmd_copy_buffer(rec.cb, src.buffer.raw, dst.buffer.raw, &region)
        };
    }

    /// Ends the recording and submits the command buffer, waiting for it to finish. The recorder stays valid for another [`Vulkan::submit`].
    ///
    /// # Errors
    /// [`VkError`] when ending, submitting or waiting fails.
    pub fn submit(&self, rec: &Recorder) -> Result<(), VkError> {
        let pending = self.start(rec)?;
        self.wait(pending)
    }

    /// A binary semaphore for [`Vulkan::start_sem`] chaining.
    ///
    /// # Errors
    /// [`VkError`] when the semaphore cannot be created.
    pub fn new_semaphore(&self) -> Result<Semaphore, VkError> {
        // SAFETY: a live device and a default create info.
        let raw = unsafe {
            self.device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .map_err(|e| vk_err("create_semaphore", e))?;
        Ok(Semaphore {
            raw,
            dev: self.device.clone(),
        })
    }

    /// Submits a finished command buffer without waiting. The caller must [`Vulkan::wait`] for it before touching what it
    /// uses, submitting it again or dropping anything it reads or writes.
    ///
    /// # Errors
    /// [`VkError`] when the submission fails.
    pub fn start(&self, rec: &Recorder) -> Result<Pending, VkError> {
        self.start_sem(rec, None, None)
    }

    /// Submits a finished command buffer without a fence, signalling `signal` when it completes. Used to chain into a
    /// later submission whose fence then also proves this one finished.
    ///
    /// # Errors
    /// [`VkError`] when the submission fails.
    pub fn submit_signal(&self, rec: &Recorder, signal: &Semaphore) -> Result<(), VkError> {
        if let Some(e) = &rec.error {
            return Err(VkError::new(e.clone()));
        }
        refuse_if_hung(&self.device)?;
        let cbs = [rec.cb];
        let signal_sem = [signal.raw];
        let submit = [vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .signal_semaphores(&signal_sem)];
        // SAFETY: the command buffer is complete, the semaphore is live, and the queue belongs to this device.
        unsafe {
            self.device
                .queue_submit(self.queue, &submit, vk::Fence::null())
        }
        .map_err(|e| vk_err("queue_submit", e))
    }

    /// Submits two finished command buffers as one queue submission in order, without waiting, with a fence the
    /// caller waits for through [`Vulkan::wait`]. The first buffer's writes are made visible to the second by the
    /// latter's barrier; an error in either recorder is returned before anything is submitted.
    ///
    /// # Errors
    /// [`VkError`] when either recorder holds an error, a fence cannot be created, or the submission fails.
    pub fn start_pair(&self, first: &Recorder, second: &Recorder) -> Result<Pending, VkError> {
        if let Some(e) = &first.error {
            return Err(VkError::new(e.clone()));
        }
        if let Some(e) = &second.error {
            return Err(VkError::new(e.clone()));
        }
        self.submit_buffers(&[first.cb, second.cb], None, None)
    }

    /// [`Vulkan::start`] with an optional semaphore wait before and signal after the submission: the queue orders the
    /// waited submission before this one and makes its writes visible.
    ///
    /// # Errors
    /// [`VkError`] when the submission fails.
    pub fn start_sem(
        &self,
        rec: &Recorder,
        wait: Option<&Semaphore>,
        signal: Option<&Semaphore>,
    ) -> Result<Pending, VkError> {
        if let Some(e) = &rec.error {
            return Err(VkError::new(e.clone()));
        }
        self.submit_buffers(&[rec.cb], wait, signal)
    }

    /// Submits complete command buffers in order with an optional semaphore wait and signal, returning a fence-backed
    /// [`Pending`] the caller must wait for.
    fn submit_buffers(
        &self,
        cbs: &[vk::CommandBuffer],
        wait: Option<&Semaphore>,
        signal: Option<&Semaphore>,
    ) -> Result<Pending, VkError> {
        refuse_if_hung(&self.device)?;
        let wait_sem = wait.map(|w| [w.raw]);
        let wait_stage = wait.map(|_| [vk::PipelineStageFlags::COMPUTE_SHADER]);
        let signal_sem = signal.map(|s| [s.raw]);
        let mut submit = vk::SubmitInfo::default().command_buffers(cbs);
        if let (Some(sem), Some(stages)) = (&wait_sem, &wait_stage) {
            submit = submit.wait_semaphores(sem).wait_dst_stage_mask(stages);
        }
        if let Some(sem) = &signal_sem {
            submit = submit.signal_semaphores(sem);
        }
        let submit = [submit];
        // SAFETY: every command buffer is complete, live for the submission and waited for before being freed; the
        // queue belongs to this device and `wait` ends the fence's use.
        unsafe {
            let fence = match self.fence_pool.borrow_mut().pop() {
                Some(f) => {
                    if let Err(e) = self.device.reset_fences(&[f]) {
                        self.device.destroy_fence(f, None);
                        return Err(vk_err("reset_fences", e));
                    }
                    f
                }
                None => self
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| vk_err("create_fence", e))?,
            };
            if let Err(e) = self.device.queue_submit(self.queue, &submit, fence) {
                self.device.destroy_fence(fence, None);
                return Err(vk_err("queue_submit", e));
            }
            Ok(Pending(fence))
        }
    }

    /// Waits for a submission of [`Vulkan::start`], spinning briefly on the fence status so short GPU waits (the
    /// per-layer decode submissions) return without the blocking-wait wake-up latency, then sleeping on the fence.
    ///
    /// # Errors
    /// [`VkError`] when the device reports a failure.
    pub fn wait(&self, pending: Pending) -> Result<(), VkError> {
        /// Longer than a decode layer submission; a slower submission (prompt prefill) sleeps on the fence.
        const SPIN: std::time::Duration = std::time::Duration::from_millis(2);
        #[cfg(test)]
        strata_testkit::faults::waited();
        refuse_if_hung(&self.device)?;
        // SAFETY: the fence was created by `start` on this device and is waited for exactly once (`Pending` is consumed).
        unsafe {
            let from = std::time::Instant::now();
            let r = loop {
                match self.device.get_fence_status(pending.0) {
                    // under test every wait goes through `wait_fence`, where the injected hang is
                    Ok(true) if cfg!(not(test)) => break Ok(()),
                    Ok(false) if from.elapsed() < SPIN => std::hint::spin_loop(),
                    _ => break wait_fence(&self.device, pending.0),
                }
            };
            if r.is_ok() {
                self.fence_pool.borrow_mut().push(pending.0);
            } else if self.settle().is_ok() {
                self.device.destroy_fence(pending.0, None);
            }
            r.map_err(|e| vk_err("wait_for_fences", e))
        }
    }

    /// Waits for a chain of submissions on one queue in submission order: waits for the last fence (the queue
    /// completes submissions in order, so every earlier one has completed when it signals) and returns the earlier
    /// fences to the pool without polling each.
    ///
    /// # Errors
    /// [`VkError`] when the last fence reports a device failure (the earlier fences are destroyed after a settle).
    pub fn wait_ordered(&self, mut pendings: Vec<Pending>) -> Result<(), VkError> {
        let Some(last) = pendings.pop() else {
            return Ok(());
        };
        match self.wait(last) {
            Ok(()) => {
                for p in pendings {
                    self.fence_pool.borrow_mut().push(p.0);
                }
                Ok(())
            }
            Err(e) => {
                if self.settle().is_ok() {
                    for p in pendings {
                        // SAFETY: the device is idle (or lost) and the fence is no longer used.
                        unsafe { self.device.destroy_fence(p.0, None) };
                    }
                }
                Err(e)
            }
        }
    }

    /// Waits until nothing submitted is running, after a wait that failed: the caller goes on to use, or to free, what the
    /// submission used. A lost device runs nothing more, so its error is not one here; after any other it is not known what
    /// still runs, and nothing the submission used may be written or freed.
    pub(crate) fn settle(&self) -> Result<(), VkError> {
        #[cfg(test)]
        if strata_testkit::faults::hit(strata_testkit::faults::Fault::Settle) {
            return Err(VkError::new("injected failure".into()));
        }
        // on a hung device it is not known what still runs, and waiting for idle would not return
        refuse_if_hung(&self.device)?;
        // SAFETY: a live device whose one queue is used by the calling thread only (as for `submit`).
        match unsafe { self.device.device_wait_idle() } {
            Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => Ok(()),
            Err(e) => Err(vk_err("device_wait_idle", e)),
        }
    }

    /// A new, unset signal.
    ///
    /// # Errors
    /// [`VkError`] when the event cannot be created.
    pub fn new_signal(&self) -> Result<Signal, VkError> {
        // SAFETY: a live device and a valid create info.
        let event = unsafe {
            self.device
                .create_event(&vk::EventCreateInfo::default(), None)
        }
        .map_err(|e| vk_err("create_event", e))?;
        Ok(Signal {
            event,
            dev: self.device.clone(),
        })
    }

    /// Signals `signal` from the host (it can wake a `vkCmdWaitEvents` recorded by [`Self::wait_host_event`]).
    ///
    /// # Errors
    /// [`VkError`] when the driver rejects the signal.
    pub fn set_event(&self, signal: &Signal) -> Result<(), VkError> {
        // SAFETY: a live device and event.
        unsafe { self.device.set_event(signal.event) }.map_err(|e| vk_err("set_event", e))
    }

    /// Resets a host-signaled event after the submission waiting on it has completed.
    ///
    /// # Errors
    /// [`VkError`] when the driver rejects the reset.
    pub fn reset_event(&self, signal: &Signal) -> Result<(), VkError> {
        // SAFETY: a live device and event, and no pending submission uses it (caller waited).
        unsafe { self.device.reset_event(signal.event) }.map_err(|e| vk_err("reset_event", e))
    }

    /// Records a wait on a host-signaled event: later commands in `rec` wait for the host to call [`Self::set_event`]
    /// (host writes to the mapped memory become visible to the shader and transfer reads through the barrier).
    pub fn wait_host_event(&self, rec: &mut Recorder, signal: &Signal) {
        let events = [signal.event];
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            )];
        // SAFETY: the command buffer is recording, the event is live, and the barrier arrays outlive the call.
        unsafe {
            self.device.cmd_wait_events(
                rec.cb,
                &events,
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                &barrier,
                &[],
                &[],
            );
        }
    }

    /// Records the end of a command buffer for [`Vulkan::submit_signalled`]: everything before it is finished and visible to
    /// the host, then `signal` is set.
    pub fn signal(&self, rec: &mut Recorder, signal: &Signal) {
        self.barrier(rec);
        // SAFETY: the command buffer is in the recording state and the event belongs to this device.
        unsafe {
            self.device.cmd_set_event(
                rec.cb,
                signal.event,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
            )
        };
    }

    /// Submits a command buffer that ends with [`Vulkan::signal`] and returns when its results can be read. `last` holds the
    /// previous such submission: its fence is taken care of here, before anything it used is submitted again. The caller waits
    /// for `last` ([`Vulkan::wait`]) before dropping a buffer, recorder or signal it uses.
    ///
    /// # Errors
    /// [`VkError`] when a submission fails.
    pub fn submit_signalled(
        &self,
        rec: &Recorder,
        signal: &Signal,
        last: &mut Option<Pending>,
    ) -> Result<(), VkError> {
        /// Longer than any product here takes; a thread that waits longer sleeps on the fence instead.
        const POLL: std::time::Duration = std::time::Duration::from_millis(2);
        if let Some(p) = last.take() {
            self.wait(p)?;
        }
        // SAFETY: no submission that sets the event is pending (waited for above).
        unsafe { self.device.reset_event(signal.event) }.map_err(|e| vk_err("reset_event", e))?;
        #[cfg(test)]
        fault(strata_testkit::faults::Fault::Launch)?;
        let pending = self.start(rec)?;
        let from = std::time::Instant::now();
        let is_set = || {
            // SAFETY: a live event of this device.
            let status = unsafe { self.device.get_event_status(signal.event) };
            matches!(status, Ok(true))
        };
        while !is_set() {
            if from.elapsed() > POLL {
                return self.wait(pending);
            }
            std::hint::spin_loop();
        }
        *last = Some(pending);
        Ok(())
    }

    /// Ends the recording (call once, before the first [`Vulkan::submit`]).
    ///
    /// # Errors
    /// [`VkError`] when ending fails.
    pub fn finish(&self, rec: &Recorder) -> Result<(), VkError> {
        if let Some(e) = &rec.error {
            return Err(VkError::new(e.clone()));
        }
        #[cfg(test)]
        fault(strata_testkit::faults::Fault::Record)?;
        // SAFETY: the command buffer is in the recording state.
        unsafe { self.device.end_command_buffer(rec.cb) }
            .map_err(|e| vk_err("end_command_buffer", e))
    }

    /// Frees a recorder's command buffer.
    pub fn free_recorder(&self, rec: Recorder) {
        #[cfg(test)]
        strata_testkit::faults::recorder(-1);
        if hung(&self.device) {
            return;
        }
        if let Some((qp, _)) = rec.prof {
            // SAFETY: no submission is pending (every submit waits); the pool's results were read or are unwanted.
            unsafe { self.device.destroy_query_pool(qp, None) };
        }
        // SAFETY: no submission of it is pending (every submit waits); the next begin resets it.
        self.rec_pool.borrow_mut().push(rec.cb);
    }

    /// Fills a device-local buffer with zeros and waits.
    ///
    /// # Errors
    /// [`VkError`] when the fill fails.
    pub fn fill_zero(&self, b: &Buffer) -> Result<(), VkError> {
        let rec = self.record()?;
        // SAFETY: the command buffer is in the recording state; the buffer is live and its size is a whole number of words for the fill.
        unsafe {
            self.device
                .cmd_fill_buffer(rec.cb, b.raw, 0, vk::WHOLE_SIZE, 0)
        };
        let r = self.finish(&rec).and_then(|()| self.submit(&rec));
        self.free_recorder(rec);
        r
    }

    /// Frees a buffer.
    pub fn free_buffer(&self, b: Buffer) {
        drop(b);
    }

    /// Frees a pipeline (dropping it does the same).
    pub fn free_pipeline(&self, p: Pipeline) {
        drop(p);
    }
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        if hung(&self.device) {
            // the device and instance are leaked, so the loader has to stay too
            std::mem::forget(self._entry.clone());
            return;
        }
        // SAFETY: every submission was waited for; the handles are destroyed in reverse creation order.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.readback.borrow_mut().take();
            self.upload_stage.borrow_mut().take();
            self.upload_many_stage.borrow_mut().take();
            self.record_upload_stage.borrow_mut().take();
            self.rec_pool.borrow_mut().clear();
            self.weights.borrow_mut().take();
            for f in self.fence_pool.borrow_mut().drain(..) {
                self.device.destroy_fence(f, None);
            }
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Bind, MemoryPolicy, SlabHeap, Vulkan, select_memory_type, vram_gate};
    use ash::vk::{MemoryPropertyFlags as F, PhysicalDeviceMemoryProperties as Props};

    // covers S19-R190
    #[test]
    fn small_weights_share_a_slab_and_keep_their_own_bytes() {
        let Ok(vk) = Vulkan::new() else { return };
        let before = super::device_bytes().0;
        let weights: Vec<_> = (0..100u8)
            .map(|i| {
                let b = vk.weight_buffer(1024).unwrap();
                vk.upload(&b, &[i; 1024]).unwrap();
                b
            })
            .collect();
        // one first slab; another test's buffers may come and go beside it
        assert!(super::device_bytes().0 <= before + (1 << 20) + (64 << 20));
        for (i, b) in (0..100u8).zip(&weights) {
            assert_eq!(vk.download(b, 1024).unwrap(), [i; 1024], "weight {i}");
        }
        assert!(weights.windows(2).all(|w| w[0].mem == w[1].mem), "one slab");
        // a weight larger than the slab's rest opens the next one, twice as large or as large as it needs
        let big = vk.weight_buffer(3 << 20).unwrap();
        assert!(big.mem != weights[0].mem);
        vk.upload(&big, &vec![7; 3 << 20]).unwrap();
        assert_eq!(vk.download(&weights[0], 1024).unwrap(), [0; 1024]);
    }

    #[test]
    fn staged_parts_copy_with_padding_and_keep_the_separate_upload_stage_apart() {
        let Ok(vk) = Vulkan::new() else { return };
        vk.reserve_upload_staging(64).unwrap();
        let end = vk
            .stage_upload_parts(8, &[(&[1u8, 2, 3], 8), (&[4u8, 5, 6, 7, 8], 8)])
            .unwrap();
        assert_eq!(end, 24);
        // A separate small upload must not overwrite the staged expert bytes.
        let c = vk.buffer(32).unwrap();
        vk.upload_many_separate(&[(&c, 0, &[7u8; 16])]).unwrap();
        let a = vk.buffer(32).unwrap();
        vk.fill_zero(&a).unwrap();
        let b = vk.buffer(32).unwrap();
        let mut rec = vk.record().unwrap();
        vk.record_staged_copies(&mut rec, &[(&a, 4, 8, 8), (&b, 0, 16, 8)])
            .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        assert_eq!(
            vk.download(&a, 12).unwrap(),
            [0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 0]
        );
        assert_eq!(vk.download(&b, 8).unwrap(), [4, 5, 6, 7, 8, 0, 0, 0]);
        assert_eq!(vk.download(&c, 16).unwrap(), [7u8; 16]);
    }

    // covers S19-R038
    #[test]
    fn a_wait_that_gives_up_reports_a_lost_device_and_nothing_of_it_is_reused() {
        let Ok(vk) = Vulkan::new() else { return };
        let b = vk.buffer(16).unwrap();
        let guard = strata_testkit::faults::lock();
        strata_testkit::faults::arm(strata_testkit::faults::Fault::Hang, 0, 1);
        let first = vk.fill_zero(&b);
        let fired = strata_testkit::faults::disarm();
        drop(guard);
        assert_eq!(fired, 1);
        let e = first.unwrap_err().to_string();
        assert!(e.contains("ERROR_DEVICE_LOST"), "{e}");
        // the device is poisoned: later work fails at once, and dropping its objects destroys nothing
        let e = vk.fill_zero(&b).unwrap_err().to_string();
        assert!(e.contains("ERROR_DEVICE_LOST"), "{e}");
        assert!(vk.download(&b, 16).is_err());
        assert!(vk.settle().is_err());
        drop(b);
        drop(vk);
        // another device of this process is not affected
        let vk = Vulkan::new().unwrap();
        let b = vk.buffer(16).unwrap();
        vk.fill_zero(&b).unwrap();
    }

    // covers S19-R178
    #[test]
    fn an_allocation_that_would_cross_the_floor_is_refused_before_it_is_made() {
        let Ok(vk) = Vulkan::new() else { return };
        vk.floor.set(u64::MAX);
        let e = vk.buffer(16).err().expect("refused");
        assert!(e.out_of_memory(), "{e}");
        vk.floor.set(vram_gate::MIN_FLOOR);
        assert!(vk.buffer(16).is_ok());
    }

    // covers S19-R179
    #[test]
    fn experts_of_one_shape_share_a_slab_and_the_last_one_out_frees_it() {
        let Ok(vk) = Vulkan::new() else { return };
        let heap = SlabHeap::default();
        heap.set_budget(3 * 1024);
        let slots: Vec<_> = (0..3u8)
            .map(|n| {
                let b = vk.slot_buffers(&heap, &[512, 512]).unwrap();
                vk.upload(&b[1], &[n; 512]).unwrap();
                b
            })
            .collect();
        assert_eq!(heap.state().plan.slabs(), 1);
        for (n, b) in slots.iter().enumerate() {
            assert_eq!(vk.download(&b[1], 512).unwrap(), [n as u8; 512]);
        }
        drop(slots);
        assert_eq!(heap.state().plan.slabs(), 0);
        assert!(heap.state().memory.is_empty());
    }

    #[test]
    fn record_upload_runs_in_the_recording_it_joins() {
        let Ok(vk) = Vulkan::new() else { return };
        let dst = vk.buffer(16).unwrap();
        let copy = vk.buffer(16).unwrap();
        vk.fill_zero(&dst).unwrap();
        let mut rec = vk.record().unwrap();
        // Bad parts are refused while recording, before anything is submitted.
        assert!(
            vk.record_upload(&mut rec, &[(&dst, 2, &[1u8, 2, 3, 4])])
                .is_err()
        );
        assert!(
            vk.record_upload(&mut rec, &[(&dst, 12, &[1u8; 8])])
                .is_err()
        );
        vk.free_recorder(rec);
        let mut rec = vk.record().unwrap();
        vk.record_upload(&mut rec, &[(&dst, 4, &[1u8, 2, 3, 4, 5, 6, 7, 8])])
            .unwrap();
        vk.copy_range(&mut rec, Bind::all(&dst), Bind::all(&copy), 16);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        assert_eq!(
            vk.download(&copy, 16).unwrap(),
            [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0]
        );
    }

    #[test]
    fn staged_parts_at_keep_the_gaps_untouched() {
        let Ok(vk) = Vulkan::new() else { return };
        vk.reserve_upload_staging(64).unwrap();
        vk.stage_upload_parts(0, &[(&[9u8; 64], 64)]).unwrap();
        vk.stage_upload_parts_at(&[(16, &[1u8, 2, 3], 8), (40, &[4u8, 5, 6, 7, 8], 8)])
            .unwrap();
        let out = vk.buffer(64).unwrap();
        let mut rec = vk.record().unwrap();
        vk.record_staged_copies(&mut rec, &[(&out, 0, 0, 64)])
            .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let got = vk.download(&out, 64).unwrap();
        let mut want = [9u8; 64];
        want[16..24].copy_from_slice(&[1, 2, 3, 0, 0, 0, 0, 0]);
        want[40..48].copy_from_slice(&[4, 5, 6, 7, 8, 0, 0, 0]);
        assert_eq!(got, want);
    }

    #[test]
    fn upload_and_download_round_trip_across_the_kept_size_limit_beside_staged_data() {
        let Ok(vk) = Vulkan::new() else { return };
        // Sizes on both sides of the kept-buffer path (word multiples, a non-word size, and one just over 1 MiB).
        for size in [4usize, 6, 4096, 1 << 20, (1 << 20) + 4] {
            let data: Vec<u8> = (0..size)
                .map(|i| ((i % 251) as u8).wrapping_add(size as u8))
                .collect();
            let dst = vk.buffer(size as u64).unwrap();
            vk.upload(&dst, &data).unwrap();
            assert_eq!(vk.download(&dst, size as u64).unwrap(), data, "size {size}");
        }
        // Staged data in the shared upload stage must survive a small upload() made while it is pending.
        vk.reserve_upload_staging(64).unwrap();
        let staged: Vec<u8> = (0..64).map(|i| 0x80 + i as u8).collect();
        vk.stage_upload_parts(0, &[(&staged, 64)]).unwrap();
        let other = vk.buffer(64).unwrap();
        vk.upload(&other, &[0x3Cu8; 64]).unwrap();
        let out = vk.buffer(64).unwrap();
        let mut rec = vk.record().unwrap();
        vk.record_staged_copies(&mut rec, &[(&out, 0, 0, 64)])
            .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        assert_eq!(vk.download(&out, 64).unwrap(), staged);
        assert_eq!(vk.download(&other, 64).unwrap(), [0x3Cu8; 64]);
    }

    // covers S19-R182
    #[test]
    fn memory_types_follow_the_policy_without_a_card() {
        let host = F::HOST_VISIBLE | F::HOST_COHERENT;
        let dev_host = F::DEVICE_LOCAL | host | F::HOST_CACHED;
        let types = [F::HOST_VISIBLE, host, F::DEVICE_LOCAL, dev_host];
        let mut m = Props {
            memory_type_count: 4,
            ..Default::default()
        };
        for (t, f) in m.memory_types.iter_mut().zip(types) {
            t.property_flags = f;
        }
        let h = |bits, prefer| select_memory_type(&m, bits, MemoryPolicy::HostVisible { prefer });
        let d = |bits| select_memory_type(&m, bits, MemoryPolicy::DeviceLocal);
        let all = u32::MAX;
        assert_eq!((d(all), d(8), d(3), d(1)), (Some(2), Some(3), None, None));
        assert_eq!(h(all, F::empty()), Some(1));
        assert_eq!(h(all, F::HOST_CACHED), Some(3));
        assert_eq!(h(all, F::DEVICE_LOCAL), Some(3));
        assert_eq!(h(!8, F::DEVICE_LOCAL), Some(1));
        assert_eq!(h(2, F::HOST_CACHED), Some(1));
        assert_eq!(h(1, F::HOST_CACHED), None);
        // S19-R182: the fallback never takes the card's memory
        let host_only = |bits| select_memory_type(&m, bits, MemoryPolicy::HostOnly);
        assert_eq!(
            (host_only(all), host_only(8), host_only(8 | 2)),
            (Some(1), None, Some(1))
        );
    }
}
