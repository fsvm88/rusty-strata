//! Device setup, error capture and buffer helpers (spec S19-R035..R040). Vulkan only (RADV on testbox). `force_fallback`
//! in [`Gpu::new`] asks wgpu for its software adapter instead (lavapipe, if installed), for correctness runs only.
//!
//! Error handling: constructors run inside [`Gpu::scoped`], which captures wgpu's out-of-memory and validation errors
//! with error scopes. Errors that happen outside a scope go to the uncaptured-error handler installed by [`Gpu::new`],
//! which stores the first one; [`Gpu::check`] (called by every per-token entry point) returns it. Host-side size checks
//! record a typed error in a pending slot that the enclosing scope returns. A device-lost callback records the reason,
//! and [`Gpu::check`] returns it as [`GpuError::DeviceLost`] before any wgpu call.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// Free device memory of the card with PCI bus id `bus_id` (as wgpu's `AdapterInfo::device_pci_bus_id` reports it),
/// read from the sysfs tree under `root` (S19-R063, D11): `mem_info_vram_total` minus `mem_info_vram_used`, card-wide,
/// so other clients of the card count as used. `None` for an empty or path-like id, or when a figure is missing or not
/// a number. Used with `root = "/"`. A mirror of `strata-server/src/hardware.rs`, which reads the telemetry of every
/// card (this crate does not depend on the server).
#[must_use]
pub fn free_vram_from(root: &std::path::Path, bus_id: &str) -> Option<u64> {
    if bus_id.is_empty() || bus_id.contains('/') {
        return None;
    }
    let dev = root.join("sys/bus/pci/devices").join(bus_id);
    let read = |name: &str| -> Option<u64> {
        std::fs::read_to_string(dev.join(name))
            .ok()?
            .trim()
            .parse()
            .ok()
    };
    let total = read("mem_info_vram_total")?;
    let used = read("mem_info_vram_used")?;
    Some(total.saturating_sub(used))
}

/// How long a readback waits for its mapping after the device has been polled. A healthy device maps in microseconds;
/// the deadline turns a lost or wedged device into [`GpuError::Map`] instead of a hang (S19-R038).
const MAP_DEADLINE: Duration = Duration::from_secs(10);

/// Refuses a logits row with a NaN or infinite value. The CPU engine's `ensure_finite` does the same; WGSL leaves NaN
/// comparisons unspecified (its argmax returns token 0), so a poisoned device model must be a typed error, not text.
pub(crate) fn finite_logits(logits: &[f32]) -> Result<(), GpuError> {
    match logits.iter().position(|v| !v.is_finite()) {
        Some(i) => Err(GpuError::NonFinite(format!(
            "logit {i} of {} is {}",
            logits.len(),
            logits[i]
        ))),
        None => Ok(()),
    }
}

/// Errors of the GPU host side (spec S19-R035). Every variant carries the context of the call that failed.
#[derive(Debug)]
pub enum GpuError {
    /// The weight shape or data does not fit the weight type, or a size or index rule of the graph is broken (checked
    /// on the host before any upload or dispatch).
    Shape(String),
    /// A feature the adapter or device does not have (for example timestamp queries).
    Unsupported(String),
    /// Adapter or device request failed, or a poll failed while the device was live.
    Device(String),
    /// A readback could not be mapped, or did not map before its deadline.
    Map(String),
    /// A buffer is larger than the device allows (`max_buffer_size` or the storage binding limit), found on the host
    /// before any allocation (S19-R037).
    BufferTooBig {
        /// What the buffer is.
        what: String,
        /// Requested size in bytes.
        bytes: u64,
        /// The device limit in bytes.
        limit: u64,
    },
    /// A wgpu validation error, with the call that raised it (S19-R035, S19-R036).
    Validation {
        /// The call during which the error was captured.
        context: String,
        /// wgpu's description.
        message: String,
    },
    /// A wgpu out-of-memory error during the call named by `context` (S19-R035). Not produced by tests: it is typed by
    /// construction, and no test exhausts VRAM (the 1.5 GiB budget).
    OutOfMemory {
        /// The call during which the error was captured.
        context: String,
    },
    /// A logit (or a residual) is not finite: a poisoned weight or an overflow. The CPU engine refuses these and the
    /// device path must too, instead of letting WGSL's unspecified NaN comparisons pick a token (S19-R035).
    NonFinite(String),
    /// The KV cache is full: the token would be at position `pos` and the cache holds `max` cells. Nothing is written
    /// (S19-R055).
    ContextFull {
        /// The position the token would take.
        pos: usize,
        /// The cache capacity in cells.
        max: usize,
    },
    /// The device was lost (a driver fault, or [`Gpu::destroy`] in tests). Every later call on this [`Gpu`] returns
    /// this error; a new [`Gpu::new`] creates a fresh device (S19-R038).
    DeviceLost {
        /// The reason wgpu reported (or `Destroyed` for [`Gpu::destroy`]).
        reason: String,
    },
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape(m) => write!(f, "shape: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported: {m}"),
            Self::Device(m) => write!(f, "device: {m}"),
            Self::Map(m) => write!(f, "map: {m}"),
            Self::BufferTooBig { what, bytes, limit } => {
                write!(
                    f,
                    "buffer too big: {what} needs {bytes} bytes, the device limit is {limit}"
                )
            }
            Self::Validation { context, message } => {
                write!(f, "validation in {context}: {message}")
            }
            Self::OutOfMemory { context } => write!(f, "out of memory in {context}"),
            Self::NonFinite(m) => write!(f, "non-finite: {m}"),
            Self::ContextFull { pos, max } => {
                write!(f, "context full: position {pos} of {max} cells")
            }
            Self::DeviceLost { reason } => write!(f, "device lost: {reason}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Bytes per `write_buffer` in [`Gpu::upload`] (a multiple of 4): bounds the staging that wgpu holds until a flush.
const UPLOAD_CHUNK: usize = 16 << 20;

/// State shared with the wgpu callbacks (uncaptured errors, device loss).
#[derive(Default)]
struct Shared {
    /// The device-lost reason, once wgpu has reported a loss (or [`Gpu::destroy`] ran).
    lost: Mutex<Option<String>>,
    /// The first uncaptured validation or out-of-memory error, until a check takes it.
    uncaptured: Mutex<Option<GpuError>>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// An open device and queue.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    timestamps: bool,
    shared: Arc<Shared>,
    /// The first host-side error recorded by an infallible helper, returned by the enclosing [`Gpu::scoped`].
    pending: Mutex<Option<GpuError>>,
    /// Bytes of every device buffer this handle has created (exact; freed buffers are not subtracted).
    created: AtomicU64,
    /// Graph submissions so far (S19-R001): how many times a recorded command buffer was handed to the queue. Upload
    /// flushes and readback copies are not counted, so this is the number of *graph* executions, not of queue calls.
    graph_submissions: AtomicU64,
}

impl Gpu {
    /// Opens the high-performance Vulkan adapter (`force_fallback`: wgpu's software adapter instead). `Ok(None)` when no
    /// adapter is available.
    ///
    /// # Errors
    /// [`GpuError::Device`] when an adapter exists but the device request fails.
    pub fn new(force_fallback: bool) -> Result<Option<Self>, GpuError> {
        pollster::block_on(async {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = wgpu::Backends::VULKAN;
            let instance = wgpu::Instance::new(desc);
            let adapter = match instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: force_fallback,
                    compatible_surface: None,
                    ..Default::default()
                })
                .await
            {
                Ok(a) => a,
                Err(_) => return Ok(None),
            };
            let info = adapter.get_info();
            let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
            let required_features = if timestamps {
                wgpu::Features::TIMESTAMP_QUERY
            } else {
                wgpu::Features::empty()
            };
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    required_features,
                    required_limits: adapter.limits(),
                    // Favour memory use: with the default (`Performance`) hint wgpu sub-allocates in power-of-two blocks,
                    // so a 142.6 MB buffer was charged 256 MiB; `MemoryUsage` charges it 136 MiB (S19-R020).
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                    ..Default::default()
                })
                .await
                .map_err(|e| GpuError::Device(e.to_string()))?;
            let shared = Arc::new(Shared::default());
            let st = Arc::clone(&shared);
            device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
                let err = wgpu_error(e, "uncaptured");
                let mut slot = lock(&st.uncaptured);
                if slot.is_none() {
                    *slot = Some(err);
                }
            }));
            let st = Arc::clone(&shared);
            device.set_device_lost_callback(move |reason, msg| {
                let text = format!("{reason:?}: {msg}");
                let mut slot = lock(&st.lost);
                if slot.is_none() {
                    *slot = Some(text);
                }
            });
            Ok(Some(Self {
                device,
                queue,
                info,
                timestamps,
                shared,
                pending: Mutex::new(None),
                created: AtomicU64::new(0),
                graph_submissions: AtomicU64::new(0),
            }))
        })
    }

    /// Adapter name, driver and backend as wgpu reports them.
    #[must_use]
    pub fn info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    /// Whether timestamp queries are available (used by the benchmarks for kernel-only time).
    #[must_use]
    pub fn timestamps(&self) -> bool {
        self.timestamps
    }

    /// Largest storage buffer binding this device allows, in bytes (the limit the adapter reports, requested as is).
    #[must_use]
    pub fn max_storage_binding(&self) -> u64 {
        self.device.limits().max_storage_buffer_binding_size
    }

    /// Largest buffer this device allows, in bytes.
    #[must_use]
    pub fn max_buffer(&self) -> u64 {
        self.device.limits().max_buffer_size
    }

    /// Nanoseconds per timestamp tick.
    #[must_use]
    pub fn timestamp_period_ns(&self) -> f32 {
        self.queue.get_timestamp_period()
    }

    /// Bytes of every device buffer this handle has created (exact, monotonic). Freed buffers are not subtracted: the
    /// number is the allocation volume of the handle, and the process VRAM count (`drm-memory-vram`) is the other view.
    #[must_use]
    pub fn created_bytes(&self) -> u64 {
        self.created.load(Ordering::Relaxed)
    }

    /// Takes a host-side size error recorded by [`Gpu::storage_zeroed`] since the last take. The qwen4exp/qwen35moe
    /// builders do not run inside a `scoped` block, so without this check an oversized KV/state buffer silently became a
    /// 4-byte stand-in and the error surfaced on an unrelated later call.
    pub(crate) fn take_pending_error(&self) -> Option<GpuError> {
        lock(&self.pending).take()
    }

    /// Diagnostic and test entry point (S19-R038): destroys the wgpu device and records the loss, so the next call on
    /// this handle returns [`GpuError::DeviceLost`]. Work already submitted is dropped by wgpu. A real driver fault
    /// reaches the same state through wgpu's device-lost callback; this method only makes the path reproducible.
    pub fn destroy(&self) {
        lock(&self.shared.lost).get_or_insert_with(|| "Destroyed: Gpu::destroy".to_owned());
        self.device.destroy();
    }

    /// Returns the device error that a call must report before it does any work: the device-lost state first, then
    /// the first uncaptured wgpu error. Drives the device's callbacks with a non-blocking poll (S19-R036, S19-R038).
    ///
    /// # Errors
    /// [`GpuError::DeviceLost`], or the stored uncaptured [`GpuError::Validation`] / [`GpuError::OutOfMemory`].
    pub fn check(&self) -> Result<(), GpuError> {
        // A failed poll on a lost device is expected; the loss is reported through the state below.
        let _ = self.device.poll(wgpu::PollType::Poll);
        if let Some(reason) = lock(&self.shared.lost).clone() {
            return Err(GpuError::DeviceLost { reason });
        }
        if let Some(e) = lock(&self.shared.uncaptured).take() {
            return Err(e);
        }
        // a host-side check recorded while a graph or a builder was assembled (S19-R037, and the dispatch-shape check of
        // `Step::new`): the next call that looks for a device error reports it
        if let Some(e) = lock(&self.pending).take() {
            return Err(e);
        }
        Ok(())
    }

    /// Records a host-side error for the next [`Gpu::check`] (the first one wins): used by the dispatch builders whose
    /// API cannot return a `Result`.
    pub(crate) fn reject(&self, e: GpuError) {
        self.record(e);
    }

    /// Runs `f` inside out-of-memory and validation error scopes (S19-R036), then returns its result, or the first
    /// captured error with `context`. A host-side error recorded by a helper inside `f` (S19-R037) is returned too.
    ///
    /// # Errors
    /// The error of `f`; else [`GpuError::DeviceLost`], a recorded size error, [`GpuError::OutOfMemory`] or
    /// [`GpuError::Validation`] raised during `f`.
    pub(crate) fn scoped<T>(
        &self,
        context: &str,
        f: impl FnOnce() -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        self.check()?;
        let oom = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let val = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let out = f();
        let v = pollster::block_on(val.pop());
        let o = pollster::block_on(oom.pop());
        let pending = lock(&self.pending).take();
        let out = out?;
        if let Some(e) = pending {
            return Err(e);
        }
        if o.is_some() {
            return Err(GpuError::OutOfMemory {
                context: context.to_owned(),
            });
        }
        if let Some(e) = v {
            return Err(wgpu_error(e, context));
        }
        self.check()?;
        Ok(out)
    }

    /// Records a host-side error for the enclosing [`Gpu::scoped`] (the first one wins).
    fn record(&self, e: GpuError) {
        let mut slot = lock(&self.pending);
        if slot.is_none() {
            *slot = Some(e);
        }
    }

    /// The size check of S19-R037 for a buffer of `bytes` bytes. Returns `Err` (recorded) when it is too large.
    fn size_ok(&self, what: &str, bytes: u64, storage: bool) -> bool {
        let limit = if storage {
            self.max_buffer().min(self.max_storage_binding())
        } else {
            self.max_buffer()
        };
        if bytes > limit {
            self.record(GpuError::BufferTooBig {
                what: what.to_owned(),
                bytes,
                limit,
            });
            return false;
        }
        true
    }

    fn make_buffer(&self, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.created.fetch_add(bytes, Ordering::Relaxed);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    }

    pub(crate) fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Uploads `bytes` into a new storage buffer, padded to a multiple of 4 and with 8 trailing zero bytes, so that
    /// unaligned word reads at the end of the data stay in bounds. The data goes in chunks of [`UPLOAD_CHUNK`] bytes,
    /// each followed by an empty submission: wgpu keeps a staging copy of every `write_buffer` allocated until the next
    /// real submission, so an unflushed upload of a large stack doubles the device memory peak (S19-R020).
    #[must_use]
    pub fn upload(&self, bytes: &[u8]) -> wgpu::Buffer {
        let mut data = bytes.to_vec();
        data.resize((bytes.len() + 8).div_ceil(4) * 4, 0);
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let size = data.len() as u64;
        let fits = self.size_ok("uploaded weights", size, true);
        let buf = self.make_buffer(if fits { size } else { 4 }, usage);
        if !fits {
            return buf;
        }
        for (i, chunk) in data.chunks(UPLOAD_CHUNK).enumerate() {
            self.queue
                .write_buffer(&buf, (i * UPLOAD_CHUNK) as u64, chunk);
            self.queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
        }
        buf
    }

    /// A buffer of `bytes` bytes (rounded up to a multiple of 4, zero-filled) with `usage`, created inside an error scope.
    /// The size is checked against the device limits before any wgpu call: `max_buffer_size`, and the storage binding
    /// limit too when `usage` includes `STORAGE` (S19-R037). An invalid usage combination is a wgpu validation error,
    /// returned as [`GpuError::Validation`] with context `buffer` (S19-R035, S19-R036).
    ///
    /// # Errors
    /// [`GpuError::BufferTooBig`] (nothing is allocated); [`GpuError::Validation`], [`GpuError::OutOfMemory`] or
    /// [`GpuError::DeviceLost`] from the creation.
    pub fn buffer(&self, bytes: u64, usage: wgpu::BufferUsages) -> Result<wgpu::Buffer, GpuError> {
        self.check()?;
        let bytes = bytes.max(4).next_multiple_of(4);
        let limit = if usage.contains(wgpu::BufferUsages::STORAGE) {
            self.max_buffer().min(self.max_storage_binding())
        } else {
            self.max_buffer()
        };
        if bytes > limit {
            return Err(GpuError::BufferTooBig {
                what: "buffer".to_owned(),
                bytes,
                limit,
            });
        }
        self.scoped("buffer", || Ok(self.make_buffer(bytes, usage)))
    }

    /// Copies `bytes` bytes from `src` at `offset` into a fresh mappable buffer, waits and returns them; and the f32
    /// form. `bytes` must be a multiple of 4. (A whole-buffer [`Gpu::download`] is the offset-0 case.)
    ///
    /// # Errors
    /// [`GpuError::Map`], [`GpuError::DeviceLost`], or a size error.
    pub fn download_at(
        &self,
        src: &wgpu::Buffer,
        offset: u64,
        bytes: u64,
    ) -> Result<Vec<u8>, GpuError> {
        self.check()?;
        if offset.checked_add(bytes).is_none_or(|end| end > src.size()) {
            // `copy_buffer_to_buffer` would be rejected by the device after submission, leaving the staging buffer
            // zeroed: the caller would get zeros with `Ok` and the error would surface in an unrelated later call
            return Err(GpuError::Shape(format!(
                "download_at: {bytes} bytes at {offset} exceed the {}-byte source",
                src.size()
            )));
        }
        let staging = self.staging(bytes);
        let mut enc = self.encoder();
        enc.copy_buffer_to_buffer(src, offset, &staging, 0, bytes);
        self.submit(enc);
        self.map_read(&staging, bytes)
    }

    /// [`Gpu::download_at`] as f32 values.
    ///
    /// # Errors
    /// As [`Gpu::download_at`].
    pub fn download_f32_at(
        &self,
        src: &wgpu::Buffer,
        offset: u64,
        bytes: u64,
    ) -> Result<Vec<f32>, GpuError> {
        Ok(self
            .download_at(src, offset, bytes)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// Copies `bytes` bytes of `src` into a fresh mappable buffer, waits for the copy and returns the data.
    /// `bytes` must be a multiple of 4.
    ///
    /// # Errors
    /// [`GpuError::Map`] when the buffer cannot be mapped; [`GpuError::DeviceLost`] on a lost device.
    pub fn download(&self, src: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>, GpuError> {
        self.check()?;
        let staging = self.staging(bytes);
        self.download_into(src, &staging, bytes)
    }

    /// A mappable staging buffer of `bytes` bytes, for [`Gpu::download_into`].
    #[must_use]
    pub fn staging(&self, bytes: u64) -> wgpu::Buffer {
        let bytes = bytes.max(4);
        if !self.size_ok("staging buffer", bytes, false) {
            return self.make_buffer(
                4,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            );
        }
        self.make_buffer(
            bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        )
    }

    /// Like [`Gpu::download`], through a staging buffer the caller keeps (no allocation per call).
    ///
    /// # Errors
    /// [`GpuError::Map`] when the buffer cannot be mapped; [`GpuError::DeviceLost`] on a lost device.
    pub fn download_into(
        &self,
        src: &wgpu::Buffer,
        rb: &wgpu::Buffer,
        bytes: u64,
    ) -> Result<Vec<u8>, GpuError> {
        self.check()?;
        if bytes > src.size() {
            return Err(GpuError::Shape(format!(
                "download_into: {bytes} bytes exceed the {}-byte source",
                src.size()
            )));
        }
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(src, 0, rb, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        self.map_read(rb, bytes)
    }

    /// Waits for all submitted work, then maps the first `bytes` of the mappable buffer `rb` and returns a copy.
    /// Work copied into `rb` by an earlier submission is what is read. The wait is bounded by [`MAP_DEADLINE`].
    ///
    /// # Errors
    /// [`GpuError::Map`] when the buffer cannot be mapped or the mapping misses its deadline; [`GpuError::Device`] when
    /// the wait fails on a live device; [`GpuError::DeviceLost`] when the device was lost.
    pub fn map_read(&self, rb: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>, GpuError> {
        self.check()?;
        if bytes > rb.size() {
            // `slice` would panic inside wgpu's bounds check; report it as a typed error instead
            return Err(GpuError::Shape(format!(
                "map_read: {bytes} bytes exceeds the {}-byte buffer",
                rb.size()
            )));
        }
        let slice = rb.slice(..bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        // bounded, unlike `wait()`: a wedged device must turn into `GpuError::Map`, not block the request thread forever
        if let Err(e) = self.wait_for(MAP_DEADLINE) {
            // the pending map may still complete later; leaving it mapped would poison every later readback
            rb.unmap();
            return Err(e);
        }
        let mapped = match rx.recv_timeout(MAP_DEADLINE) {
            Ok(r) => r,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                rb.unmap();
                self.check()?;
                return Err(GpuError::Map(format!(
                    "mapping did not complete within {} s",
                    MAP_DEADLINE.as_secs()
                )));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                rb.unmap();
                self.check()?;
                return Err(GpuError::Map("mapping callback dropped".into()));
            }
        };
        if let Err(e) = mapped {
            // A mapping that fails on a lost device is reported as the loss.
            rb.unmap();
            return Err(match self.check() {
                Err(lost @ GpuError::DeviceLost { .. }) => lost,
                _ => GpuError::Map(format!("{e:?}")),
            });
        }
        let out = match slice.get_mapped_range() {
            Ok(range) => range.to_vec(),
            Err(e) => {
                rb.unmap();
                return Err(GpuError::Map(format!("{e:?}")));
            }
        };
        rb.unmap();
        Ok(out)
    }

    /// As [`Gpu::map_read`], reading `n` f32 values.
    ///
    /// # Errors
    /// As [`Gpu::map_read`].
    pub fn map_read_f32(&self, rb: &wgpu::Buffer, n: usize) -> Result<Vec<f32>, GpuError> {
        let bytes = self.map_read(rb, (n * 4) as u64)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// A uniform buffer holding `words` (little-endian u32s), padded to 16 bytes, writable later with [`Gpu::write`].
    pub(crate) fn uniform(&self, words: &[u32]) -> wgpu::Buffer {
        let mut data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        data.resize(data.len().next_multiple_of(16).max(16), 0);
        let buf = self.make_buffer(
            data.len() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        self.queue.write_buffer(&buf, 0, &data);
        buf
    }

    /// Like [`Gpu::download`], reading `n` f32 values.
    ///
    /// # Errors
    /// As [`Gpu::download`].
    pub fn download_f32(&self, src: &wgpu::Buffer, n: usize) -> Result<Vec<f32>, GpuError> {
        let bytes = self.download(src, (n * 4) as u64)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// Blocks until all submitted work is done.
    ///
    /// # Errors
    /// [`GpuError::Device`] when polling fails on a live device; [`GpuError::DeviceLost`] when the device is lost.
    pub fn wait(&self) -> Result<(), GpuError> {
        let polled = self.device.poll(wgpu::PollType::wait_indefinitely());
        match polled {
            Ok(_) => self.check_lost(),
            Err(e) => match self.check_lost() {
                Err(lost) => Err(lost),
                Ok(()) => Err(GpuError::Device(e.to_string())),
            },
        }
    }

    /// Polls for at most `timeout`; a timeout is a typed [`GpuError::Map`] (the caller was waiting on a readback).
    fn wait_for(&self, timeout: Duration) -> Result<(), GpuError> {
        let polled = self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(timeout),
        });
        match polled {
            Ok(_) => self.check_lost(),
            Err(wgpu::PollError::Timeout) => match self.check_lost() {
                Err(lost) => Err(lost),
                Ok(()) => Err(GpuError::Map(format!(
                    "the device did not finish within {} s",
                    timeout.as_secs()
                ))),
            },
            Err(e) => match self.check_lost() {
                Err(lost) => Err(lost),
                Ok(()) => Err(GpuError::Device(e.to_string())),
            },
        }
    }

    fn check_lost(&self) -> Result<(), GpuError> {
        match lock(&self.shared.lost).clone() {
            Some(reason) => Err(GpuError::DeviceLost { reason }),
            None => Ok(()),
        }
    }

    /// A zero-filled storage buffer of `bytes` bytes (a multiple of 4) with the given extra usages.
    ///
    /// # Errors
    /// [`GpuError::BufferTooBig`] when the size exceeds the storage binding limit (nothing is allocated), or the
    /// creation error ([`GpuError::Validation`], [`GpuError::OutOfMemory`], [`GpuError::DeviceLost`]). Callers must
    /// propagate it: a silent 4-byte stand-in surfaced as an unrelated failure on a later call.
    pub(crate) fn storage_zeroed(
        &self,
        bytes: u64,
        extra: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer, GpuError> {
        self.buffer(bytes.max(4), wgpu::BufferUsages::STORAGE | extra)
    }

    /// Writes `data` (length a multiple of 4) at the start of `buf`.
    pub(crate) fn write(&self, buf: &wgpu::Buffer, data: &[u8]) {
        self.queue.write_buffer(buf, 0, data);
    }

    /// Writes `data` (length a multiple of 4) at `offset` bytes of `buf`.
    pub(crate) fn write_at(&self, buf: &wgpu::Buffer, offset: u64, data: &[u8]) {
        self.queue.write_buffer(buf, offset, data);
    }

    /// Finishes `enc` and submits it: one *graph* submission (S19-R001 counts these).
    pub(crate) fn submit(&self, enc: wgpu::CommandEncoder) {
        self.graph_submissions.fetch_add(1, Ordering::Relaxed);
        self.queue.submit(Some(enc.finish()));
    }

    /// Graph submissions so far (S19-R001): one per recorded graph handed to the queue. A token's readback and the
    /// upload flushes are not counted, so a token with no chunking adds exactly one.
    #[must_use]
    pub fn graph_submissions(&self) -> u64 {
        self.graph_submissions.load(Ordering::Relaxed)
    }

    pub(crate) fn encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
    }
}

/// Converts a wgpu error into a typed error with its call context (S19-R035).
#[must_use]
pub(crate) fn wgpu_error(e: wgpu::Error, context: &str) -> GpuError {
    match e {
        wgpu::Error::OutOfMemory { .. } => GpuError::OutOfMemory {
            context: context.to_owned(),
        },
        wgpu::Error::Validation { description, .. } => GpuError::Validation {
            context: context.to_owned(),
            message: description,
        },
        wgpu::Error::Internal { description, .. } => GpuError::Validation {
            context: context.to_owned(),
            message: format!("internal: {description}"),
        },
    }
}

/// f32 slice as little-endian bytes.
#[must_use]
pub fn f32_bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // covers S19-R036
    #[test]
    fn uncaptured_validation_is_returned_by_the_next_check() {
        // Unit test: it runs whenever an adapter exists. The `STRATA_TEST_GPU=0` switch is read by the integration tests
        // only (a unit test must not name a variable the product registry does not list).
        let gpu = match Gpu::new(false) {
            Ok(Some(gpu)) => gpu,
            Ok(None) => {
                eprintln!(
                    "SKIP uncaptured_validation_is_returned_by_the_next_check: no wgpu adapter"
                );
                return;
            }
            Err(e) => panic!("device request failed: {e}"),
        };
        // A usage the device rejects, created outside any error scope: wgpu reports it to the uncaptured handler.
        let _rejected = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        match gpu.check() {
            Err(GpuError::Validation { context, message }) => {
                assert_eq!(context, "uncaptured");
                assert!(message.contains("MAP_READ"), "message: {message}");
            }
            other => panic!("want the stored validation error, got {other:?}"),
        }
        assert!(gpu.check().is_ok(), "a stored error is taken once");
    }

    // covers S19-R003 (the dispatch shape gate every op shares)
    #[test]
    fn a_dispatch_with_a_zero_workgroup_count_is_a_typed_error() {
        let gpu = match Gpu::new(false) {
            Ok(Some(gpu)) => gpu,
            Ok(None) => {
                eprintln!(
                    "SKIP a_dispatch_with_a_zero_workgroup_count_is_a_typed_error: no adapter"
                );
                return;
            }
            Err(e) => panic!("device request failed: {e}"),
        };
        let ops = crate::ops::Ops::new(&gpu);
        let x = gpu.storage_zeroed(64, wgpu::BufferUsages::STORAGE).unwrap();
        let y = gpu.storage_zeroed(64, wgpu::BufferUsages::STORAGE).unwrap();
        // zero rows: the builder cannot return a Result, so it records the error and dispatches nothing
        let _step = ops.rmsnorm(&x, &x, &y, 8, 0, 1e-6);
        match gpu.check() {
            Err(GpuError::Shape(m)) => {
                assert!(m.contains("rmsnorm of 0 rows"), "{m}");
            }
            other => panic!("want a shape error, got {other:?}"),
        }
        // a valid shape records nothing
        let _step = ops.rmsnorm(&x, &x, &y, 8, 1, 1e-6);
        assert!(gpu.check().is_ok());
    }
}
