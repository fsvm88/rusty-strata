//! Device setup and buffer helpers. Vulkan only (RADV on testbox). `force_fallback` in [`Gpu::new`] asks wgpu for its
//! software adapter instead (lavapipe, if installed), for correctness runs only.

use std::sync::mpsc;

/// Errors of the GPU host side.
#[derive(Debug)]
pub enum GpuError {
    /// The weight shape or data does not fit the weight type (validated by the CPU reference).
    Shape(String),
    /// Device request failed after an adapter was found.
    Device(String),
    /// A buffer could not be mapped for reading.
    Map(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape(m) => write!(f, "shape: {m}"),
            Self::Device(m) => write!(f, "device: {m}"),
            Self::Map(m) => write!(f, "map: {m}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Bytes per `write_buffer` in [`Gpu::upload`] (a multiple of 4): bounds the staging that wgpu holds until a flush.
const UPLOAD_CHUNK: usize = 16 << 20;

/// An open device and queue.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    timestamps: bool,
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
            Ok(Some(Self {
                device,
                queue,
                info,
                timestamps,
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

    /// Nanoseconds per timestamp tick.
    #[must_use]
    pub fn timestamp_period_ns(&self) -> f32 {
        self.queue.get_timestamp_period()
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
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: data.len() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        for (i, chunk) in data.chunks(UPLOAD_CHUNK).enumerate() {
            self.queue
                .write_buffer(&buf, (i * UPLOAD_CHUNK) as u64, chunk);
            self.queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
        }
        buf
    }

    /// Copies `bytes` bytes of `src` into a fresh mappable buffer, waits for the copy and returns the data.
    /// `bytes` must be a multiple of 4.
    ///
    /// # Errors
    /// [`GpuError::Map`] when the buffer cannot be mapped.
    pub fn download(&self, src: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>, GpuError> {
        let staging = self.staging(bytes);
        self.download_into(src, &staging, bytes)
    }

    /// A mappable staging buffer of `bytes` bytes, for [`Gpu::download_into`].
    #[must_use]
    pub fn staging(&self, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Like [`Gpu::download`], through a staging buffer the caller keeps (no allocation per call).
    ///
    /// # Errors
    /// [`GpuError::Map`] when the buffer cannot be mapped.
    pub fn download_into(
        &self,
        src: &wgpu::Buffer,
        rb: &wgpu::Buffer,
        bytes: u64,
    ) -> Result<Vec<u8>, GpuError> {
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_buffer_to_buffer(src, 0, rb, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        self.map_read(rb, bytes)
    }

    /// Waits for all submitted work, then maps the first `bytes` of the mappable buffer `rb` and returns a copy.
    /// Work copied into `rb` by an earlier submission is what is read.
    ///
    /// # Errors
    /// [`GpuError::Map`] when the buffer cannot be mapped; [`GpuError::Device`] when waiting fails.
    pub fn map_read(&self, rb: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>, GpuError> {
        let slice = rb.slice(..bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv()
            .map_err(|e| GpuError::Map(e.to_string()))?
            .map_err(|e| GpuError::Map(format!("{e:?}")))?;
        let out = slice
            .get_mapped_range()
            .map_err(|e| GpuError::Map(format!("{e:?}")))?
            .to_vec();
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
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: data.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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
    /// [`GpuError::Device`] when polling fails.
    pub fn wait(&self) -> Result<(), GpuError> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|e| GpuError::Device(e.to_string()))
    }

    /// A zero-filled storage buffer of `bytes` bytes (a multiple of 4) with the given extra usages.
    pub(crate) fn storage_zeroed(&self, bytes: u64, extra: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | extra,
            mapped_at_creation: false,
        })
    }

    /// Writes `data` (length a multiple of 4) at the start of `buf`.
    pub(crate) fn write(&self, buf: &wgpu::Buffer, data: &[u8]) {
        self.queue.write_buffer(buf, 0, data);
    }

    /// Finishes `enc` and submits it.
    pub(crate) fn submit(&self, enc: wgpu::CommandEncoder) {
        self.queue.submit(Some(enc.finish()));
    }

    pub(crate) fn encoder(&self) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
    }
}

/// f32 slice as little-endian bytes.
#[must_use]
pub fn f32_bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}
