//! Gated delta-net recurrence step on the device (spec S04-R030), the device twin of
//! `strata_engine::deltanet::delta_step`. The state stays on the device between steps.

use strata_engine::deltanet::{LinearShape, LinearState};

use crate::gpu::{Gpu, GpuError, f32_bytes};

/// One layer's recurrent state and step kernel.
pub struct GdnStep {
    shape: LinearShape,
    eps: f32,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    state: wgpu::Buffer,
    conv: wgpu::Buffer,
    gb: wgpu::Buffer,
    out: wgpu::Buffer,
}

impl GdnStep {
    /// Uploads the initial state `init` (from the CPU engine's `LinearState::s`; `conv` is not used by this kernel) and
    /// compiles the step for `shape.head_dim`.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `head_dim` is not a power of two in `1..=256` or the state length is wrong.
    pub fn new(
        gpu: &Gpu,
        shape: LinearShape,
        eps: f32,
        init: &LinearState,
    ) -> Result<Self, GpuError> {
        let dk = shape.head_dim;
        if !dk.is_power_of_two() || dk > 256 {
            return Err(GpuError::Shape(format!(
                "head_dim {dk} must be a power of two <= 256"
            )));
        }
        let n_s = shape.n_v_heads * dk * dk;
        if init.s.len() != n_s {
            return Err(GpuError::Shape(format!(
                "state has {} values, want {n_s}",
                init.s.len()
            )));
        }
        let src = include_str!("shaders/gdn_step.wgsl").replace("__DK__", &format!("{dk}u"));
        let module = gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gdn_step"),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
        let pipeline = gpu
            .device()
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gdn_step"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let conv_len = 2 * shape.key_dim() + shape.value_dim();
        let mut params = Vec::with_capacity(32);
        params.extend_from_slice(&(shape.n_k_heads as u32).to_le_bytes());
        params.extend_from_slice(&(shape.n_v_heads as u32).to_le_bytes());
        params.extend_from_slice(&[0u8; 8]);
        params.extend_from_slice(&eps.to_le_bytes());
        params.extend_from_slice(&[0u8; 12]);
        let params_buf = gpu.storage_zeroed(
            32,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        gpu.write(&params_buf, &params);

        let state = gpu.storage_zeroed(
            (n_s * 4) as u64,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        gpu.write(&state, &f32_bytes(&init.s));
        let conv = gpu.storage_zeroed((conv_len * 4) as u64, wgpu::BufferUsages::COPY_DST);
        let gb = gpu.storage_zeroed(
            (2 * shape.n_v_heads * 4) as u64,
            wgpu::BufferUsages::COPY_DST,
        );
        let out = gpu.storage_zeroed((shape.value_dim() * 4) as u64, wgpu::BufferUsages::COPY_SRC);
        let bind = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: state.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: conv.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gb.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });
        Ok(Self {
            shape,
            eps,
            pipeline,
            bind,
            state,
            conv,
            gb,
            out,
        })
    }

    /// The epsilon used for the L2 norms.
    #[must_use]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// One step: `conv_out` is the convolved `[q | k | v]` (as the CPU `delta_step` takes it), `g` the log decay and
    /// `beta` per value head. Returns the per-head outputs (`value_dim` values). The state is updated on the device.
    ///
    /// # Errors
    /// [`GpuError::Shape`] on wrong lengths; [`GpuError::Device`] or [`GpuError::Map`] on device failures.
    pub fn step(
        &self,
        gpu: &Gpu,
        conv_out: &[f32],
        g: &[f32],
        beta: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let conv_len = 2 * self.shape.key_dim() + self.shape.value_dim();
        if conv_out.len() != conv_len
            || g.len() != self.shape.n_v_heads
            || beta.len() != self.shape.n_v_heads
        {
            return Err(GpuError::Shape(
                "gdn step: input lengths do not match the shape".into(),
            ));
        }
        gpu.write(&self.conv, &f32_bytes(conv_out));
        let gb: Vec<f32> = g.iter().chain(beta).copied().collect();
        gpu.write(&self.gb, &f32_bytes(&gb));
        let mut enc = gpu.encoder();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(self.shape.n_v_heads as u32, 1, 1);
        }
        gpu.submit(enc);
        gpu.download_f32(&self.out, self.shape.value_dim())
    }

    /// The device state as the CPU layout `[n_v][dk][dk]`.
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn read_state(&self, gpu: &Gpu) -> Result<Vec<f32>, GpuError> {
        let n = self.shape.n_v_heads * self.shape.head_dim * self.shape.head_dim;
        gpu.download_f32(&self.state, n)
    }
}
