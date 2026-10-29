//! The device graph (spec S19-R001): one token's dispatches are recorded once, then executed in one compute pass of one
//! command encoder, and submitted once. Bind groups and pipelines are created at construction, so a token's only host
//! work is the writes of its input, rope table and token uniform, and one readback at the end.

use crate::gpu::{Gpu, GpuError};

/// One compute dispatch: its pipeline, its bind group (created once) and its workgroup counts.
pub struct Step {
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    groups: [u32; 3],
}

impl Step {
    /// A dispatch of `pipeline` (entry point with bind group 0) with `bindings` as (binding number, buffer) pairs.
    #[must_use]
    pub fn new(
        gpu: &Gpu,
        pipeline: &wgpu::ComputePipeline,
        bindings: &[(u32, &wgpu::Buffer)],
        groups: [u32; 3],
    ) -> Self {
        let entries: Vec<wgpu::BindGroupEntry> = bindings
            .iter()
            .map(|(b, buf)| wgpu::BindGroupEntry {
                binding: *b,
                resource: buf.as_entire_binding(),
            })
            .collect();
        let bind = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Self {
            pipeline: pipeline.clone(),
            bind,
            groups,
        }
    }
}

/// Two timestamp queries and their buffers, for the GPU time of a whole graph (spec S19-R001, benchmarks only).
pub struct Timer {
    set: wgpu::QuerySet,
    buf: wgpu::Buffer,
}

impl Timer {
    /// Timestamp queries for graphs on this device; `None` when the adapter has no timestamp queries.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Option<Self> {
        if !gpu.timestamps() {
            return None;
        }
        let set = gpu.device().create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let buf = gpu.storage_zeroed(
            16,
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        );
        Some(Self { set, buf })
    }
}

/// The dispatches of one token, in execution order.
#[derive(Default)]
pub struct Graph {
    steps: Vec<Step>,
}

impl Graph {
    /// An empty graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a dispatch. Dispatches run in the order they were pushed.
    pub fn push(&mut self, step: Step) {
        self.steps.push(step);
    }

    /// Number of dispatches.
    #[must_use]
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// No dispatches.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    fn record(&self, enc: &mut wgpu::CommandEncoder, ts: Option<&Timer>) {
        let timestamp_writes = ts.map(|t| wgpu::ComputePassTimestampWrites {
            query_set: &t.set,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes,
        });
        for s in &self.steps {
            pass.set_pipeline(&s.pipeline);
            pass.set_bind_group(0, &s.bind, &[]);
            pass.dispatch_workgroups(s.groups[0], s.groups[1], s.groups[2]);
        }
    }

    /// Runs every dispatch in one compute pass and one submission. With `copy_out = Some((src, dst, bytes))` the same
    /// submission also copies `bytes` of `src` into the mappable `dst`, which the caller reads with
    /// [`Gpu::map_read`] (that call waits for the submission). Returns without waiting.
    pub fn execute(&self, gpu: &Gpu, copy_out: Option<(&wgpu::Buffer, &wgpu::Buffer, u64)>) {
        let mut enc = gpu.encoder();
        self.record(&mut enc, None);
        if let Some((src, dst, bytes)) = copy_out {
            enc.copy_buffer_to_buffer(src, 0, dst, 0, bytes);
        }
        gpu.submit(enc);
    }

    /// Runs the graph as [`Graph::execute`] (no copy-out) and returns the GPU time of its pass in nanoseconds, from the
    /// timestamp queries. Waits for completion. Benchmarks only: the timestamp readback is an extra submission.
    ///
    /// # Errors
    /// [`GpuError::Map`] or [`GpuError::Device`] from the readback and the wait.
    pub fn execute_timed(&self, gpu: &Gpu, timer: &Timer) -> Result<f64, GpuError> {
        let mut enc = gpu.encoder();
        self.record(&mut enc, Some(timer));
        enc.resolve_query_set(&timer.set, 0..2, &timer.buf, 0);
        gpu.submit(enc);
        let raw = gpu.download(&timer.buf, 16)?;
        let t0 = u64::from_le_bytes(raw[0..8].try_into().expect("8 bytes"));
        let t1 = u64::from_le_bytes(raw[8..16].try_into().expect("8 bytes"));
        Ok(t1.wrapping_sub(t0) as f64 * f64::from(gpu.timestamp_period_ns()))
    }
}
