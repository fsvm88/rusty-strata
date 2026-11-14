//! Quantised matrix-vector product on the device (spec S11-R013). Weights are the raw GGUF row bytes, uploaded once.
//! The shaders read GGUF blocks directly; nothing is re-laid-out on the host.
#![allow(
    clippy::expect_used,
    reason = "pipelines, shapes and the staged/single split are fixed when the device stack is built, so these arms and lookups cannot fail afterwards; the device entry points return their errors from the build step (ADR 0040)"
)]

use strata_engine::linear::Matrix;
use strata_engine::quant::quantize_q8_k;
use strata_gguf::GgmlType;

use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::kquant::{KPipes, WeightKind, iq2s_grid_bytes};

/// Weight types with a device kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weights {
    /// Q8_0 (34-byte blocks of 32) times f32 activations.
    Q8_0,
    /// IQ2_S (82-byte blocks of 256) times Q8_K activations, integer sums exact in i32 (as `strata_gguf::vecdot`).
    Iq2S,
}

impl Weights {
    fn ggml(self) -> GgmlType {
        match self {
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Iq2S => GgmlType::Iq2S,
        }
    }
}

/// Compiled pipelines, shared by all matrices of a kind.
pub struct MatvecKernels {
    q8_0: wgpu::ComputePipeline,
    kp: KPipes,
}

impl MatvecKernels {
    /// Compiles both shaders.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        let make = |label: &str, src: &str| {
            let module = gpu
                .device()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(src.into()),
                });
            gpu.device()
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        Self {
            q8_0: make("matvec_q8_0", include_str!("shaders/matvec_q8_0.wgsl")),
            kp: KPipes::new(gpu),
        }
    }
}

/// A weight matrix resident on the device.
pub struct DeviceMatrix {
    ty: Weights,
    rows: usize,
    cols: usize,
    weights: wgpu::Buffer,
    weight_bytes: u64,
    grid: Option<wgpu::Buffer>,
    params: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
}

/// One matvec call with its activations and output buffers already bound.
pub struct Call {
    bind: wgpu::BindGroup,
    pipeline: wgpu::ComputePipeline,
    out: wgpu::Buffer,
    rows: usize,
    groups: (u32, u32),
}

/// Rows per workgroup-x before wrapping into y (the usual 65535 dispatch limit).
const WRAP: u32 = 65535;

impl DeviceMatrix {
    /// Uploads a `rows` x `cols` matrix of type `ty` from its GGUF bytes. The layout is validated by the CPU reference
    /// (`strata_engine::linear::Matrix::new`).
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the data does not fit the type's blocks.
    pub fn upload(
        gpu: &Gpu,
        kernels: &MatvecKernels,
        ty: Weights,
        data: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self, GpuError> {
        Matrix::new(data, ty.ggml(), rows, cols).map_err(|e| GpuError::Shape(e.to_string()))?;
        let (blocks, row_bytes) = match ty {
            Weights::Q8_0 => (cols / 32, cols / 32 * 34),
            Weights::Iq2S => (cols / 256, cols / 256 * 82),
        };
        // Q8_0: 4 words (rows, blocks, row_bytes, wrap). IQ2_S: the K kernel's 8-word layout (kquant.rs).
        let words: Vec<u32> = match ty {
            Weights::Q8_0 => vec![rows as u32, blocks as u32, row_bytes as u32, WRAP],
            Weights::Iq2S => vec![
                rows as u32,
                blocks as u32,
                row_bytes as u32,
                0,
                (rows * row_bytes) as u32,
                0,
                0,
                0,
            ],
        };
        let mut params = Vec::with_capacity(words.len() * 4);
        for v in words {
            params.extend_from_slice(&v.to_le_bytes());
        }
        let params_buf = gpu.storage_zeroed(
            params.len() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        )?;
        gpu.write(&params_buf, &params);
        let grid = match ty {
            Weights::Q8_0 => None,
            Weights::Iq2S => Some(gpu.upload(&iq2s_grid_bytes())),
        };
        Ok(Self {
            ty,
            rows,
            cols,
            weights: gpu.upload(data),
            weight_bytes: data.len() as u64,
            grid,
            params: params_buf,
            pipeline: match ty {
                Weights::Q8_0 => kernels.q8_0.clone(),
                Weights::Iq2S => kernels
                    .kp
                    .pipeline(WeightKind::Iq2S)
                    .expect("IQ2_S has a K-quant pipeline")
                    .clone(),
            },
        })
    }

    /// Bytes of weights on the device (the raw GGUF size, read once per call).
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Binds activation `x` (`cols` values): f32 for Q8_0, Q8_K blocks (quantised on the host with the CPU reference's
    /// `quantize_q8_k`) for IQ2_S.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `x.len() != cols`.
    pub fn call(&self, gpu: &Gpu, x: &[f32]) -> Result<Call, GpuError> {
        if x.len() != self.cols {
            return Err(GpuError::Shape(format!(
                "x has {} values, cols is {}",
                x.len(),
                self.cols
            )));
        }
        let out =
            gpu.storage_zeroed((self.rows.max(1) * 4) as u64, wgpu::BufferUsages::COPY_SRC)?;
        let mut entries: Vec<(u32, wgpu::Buffer)> = Vec::new();
        match self.ty {
            Weights::Q8_0 => {
                entries.push((1, gpu.upload(&f32_bytes(x))));
                entries.push((2, out.clone()));
                entries.push((3, self.params.clone()));
            }
            Weights::Iq2S => {
                let blocks = quantize_q8_k(x);
                let qs: Vec<u8> = blocks.iter().flat_map(|b| b.qs.map(|q| q as u8)).collect();
                let ds: Vec<u8> = blocks.iter().flat_map(|b| b.d.to_le_bytes()).collect();
                let ids = gpu.storage_zeroed(4, wgpu::BufferUsages::COPY_DST)?;
                entries.push((1, gpu.upload(&qs)));
                entries.push((2, gpu.upload(&ds)));
                entries.push((3, ids.clone()));
                entries.push((4, out.clone()));
                entries.push((5, self.params.clone()));
                entries.push((6, self.grid.clone().expect("IQ2_S has a grid")));
                // Binding 8 is the residency slot map declared by the shared K-kind matvec template (ADR 0018 slice 2);
                // this dense spike has no map (`use_map` is 0 in its params), so the zero ids buffer stands in.
                entries.push((8, ids));
            }
        }
        // binding 0 is the weights
        entries.insert(0, (0, self.weights.clone()));
        let bind = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries
                .iter()
                .map(|(b, buf)| wgpu::BindGroupEntry {
                    binding: *b,
                    resource: buf.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });
        let groups = match self.ty {
            Weights::Q8_0 if self.rows as u32 <= WRAP => (self.rows.max(1) as u32, 1),
            Weights::Q8_0 => (WRAP, (self.rows as u32).div_ceil(WRAP)),
            Weights::Iq2S => (self.rows.div_ceil(8).max(1) as u32, 1),
        };
        Ok(Call {
            bind,
            pipeline: self.pipeline.clone(),
            out,
            rows: self.rows,
            groups,
        })
    }

    /// `y = W x` on the device, including the upload of `x` and the download of `y`. Blocks until done.
    ///
    /// # Errors
    /// As [`DeviceMatrix::call`] and [`Gpu::download_f32`].
    pub fn matvec(&self, gpu: &Gpu, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        let call = self.call(gpu, x)?;
        let mut enc = gpu.encoder();
        call.encode(&mut enc, None);
        gpu.submit(enc);
        gpu.download_f32(&call.out, call.rows)
    }
}

impl Call {
    /// Records the dispatch. With `ts = Some((set, i))` the pass writes timestamps `i` (begin) and `i + 1` (end).
    pub fn encode(&self, enc: &mut wgpu::CommandEncoder, ts: Option<(&wgpu::QuerySet, u32)>) {
        let timestamp_writes = ts.map(|(set, i)| wgpu::ComputePassTimestampWrites {
            query_set: set,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.dispatch_workgroups(self.groups.0, self.groups.1, 1);
    }

    /// The output buffer (`rows` f32 values).
    #[must_use]
    pub fn out(&self) -> &wgpu::Buffer {
        &self.out
    }
}

/// GPU begin and end timestamps (ns, relative to the first begin) of `passes` back-to-back dispatches, pass `i` running
/// `calls[i % calls.len()]` in one submission. Rotating over more matrices than the caches hold measures memory traffic.
///
/// # Errors
/// [`GpuError::Shape`] when `calls` is empty (there is nothing to rotate over) or `passes` is too large for a query
/// set; [`GpuError::Unsupported`] when the adapter has no timestamp queries.
pub fn gpu_spans_ns(gpu: &Gpu, calls: &[&Call], passes: u32) -> Result<Vec<(f64, f64)>, GpuError> {
    if calls.is_empty() {
        return Err(GpuError::Shape(
            "gpu_spans_ns needs at least one call".into(),
        ));
    }
    if passes == 0 {
        return Ok(Vec::new());
    }
    let count = passes.checked_mul(2).ok_or_else(|| {
        GpuError::Shape(format!(
            "gpu_spans_ns pass count {passes} overflows u32 timestamps"
        ))
    })?;
    if !gpu.timestamps() {
        return Err(GpuError::Unsupported(
            "timestamp queries are not available".into(),
        ));
    }
    let set = gpu.device().create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count,
    });
    let buf = gpu.storage_zeroed(
        u64::from(count) * 8,
        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
    )?;
    let mut enc = gpu.encoder();
    for i in 0..passes {
        calls[i as usize % calls.len()].encode(&mut enc, Some((&set, 2 * i)));
    }
    enc.resolve_query_set(&set, 0..count, &buf, 0);
    gpu.submit(enc);
    let raw = gpu.download(&buf, u64::from(count) * 8)?;
    let period = f64::from(gpu.timestamp_period_ns());
    let ticks: Vec<(u64, u64)> = raw
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            (
                u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
                u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]),
            )
        })
        .collect();
    let t0 = ticks.first().map_or(0, |t| t.0);
    Ok(ticks
        .iter()
        .map(|&(b, e)| {
            (
                b.wrapping_sub(t0) as f64 * period,
                e.wrapping_sub(t0) as f64 * period,
            )
        })
        .collect())
}

/// Wall-clock nanoseconds to encode, submit and wait for `passes` dispatches with no timestamps (includes host encode
/// time; divide by `passes` for the per-dispatch cost of a batch).
///
/// # Errors
/// [`GpuError::Shape`] when `calls` is empty (there is nothing to rotate over); [`GpuError::Device`] when waiting
/// fails.
pub fn batch_wall_ns(gpu: &Gpu, calls: &[&Call], passes: u32) -> Result<f64, GpuError> {
    if calls.is_empty() {
        return Err(GpuError::Shape(
            "batch_wall_ns needs at least one call".into(),
        ));
    }
    if passes == 0 {
        return Ok(0.0);
    }
    let t = std::time::Instant::now();
    let mut enc = gpu.encoder();
    for i in 0..passes {
        calls[i as usize % calls.len()].encode(&mut enc, None);
    }
    gpu.submit(enc);
    gpu.wait()?;
    Ok(t.elapsed().as_secs_f64() * 1e9)
}
