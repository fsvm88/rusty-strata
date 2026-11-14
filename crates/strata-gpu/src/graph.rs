//! The device graph (spec S19-R001): one token's dispatches are recorded once, then executed in one compute pass of one
//! command encoder, and submitted once. Bind groups and pipelines are created at construction, so a token's only host
//! work is the writes of its input, rope table and token uniform, and one readback at the end.

use crate::gpu::{Gpu, GpuError};

/// One compute dispatch: its pipeline, its bind group (created once) and its workgroup counts. Cloning shares the GPU
/// objects (no new buffers), so a rotation can repeat the same steps.
#[derive(Clone)]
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
        // A zero workgroup count dispatches nothing and leaves the output at whatever the buffer held: a silent wrong
        // result, not an error wgpu reports. The count is host data (a shape, a token count), so a bug or a corrupt file
        // must be a typed error: record it and make the step a no-op. The next `Gpu::check` (every graph execution and
        // every per-token entry point calls it) returns it.
        let limit = gpu.device().limits().max_compute_workgroups_per_dimension;
        let valid = groups.iter().all(|&g| g != 0 && g <= limit);
        if !valid {
            gpu.reject(GpuError::Shape(format!(
                "a dispatch has workgroup counts {groups:?}; each must be 1..={limit} (0 would compute nothing)"
            )));
        }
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
            groups: if valid { groups } else { [0, 0, 0] },
        }
    }
}

/// Two timestamp queries and their buffers, for the GPU time of a whole graph (spec S19-R001, benchmarks only).
pub struct Timer {
    set: wgpu::QuerySet,
    buf: wgpu::Buffer,
}

impl Timer {
    /// Timestamp queries for graphs on this device; `Ok(None)` when the adapter has no timestamp queries.
    ///
    /// # Errors
    /// [`GpuError::BufferTooBig`] or the buffer creation error from the query-resolve buffer.
    pub fn new(gpu: &Gpu) -> Result<Option<Self>, GpuError> {
        if !gpu.timestamps() {
            return Ok(None);
        }
        let set = gpu.device().create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let buf = gpu.storage_zeroed(
            16,
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        )?;
        Ok(Some(Self { set, buf }))
    }
}

/// A buffer-to-buffer copy recorded in a graph (a node between compute passes, or a tail copy after the last dispatch).
#[derive(Clone)]
pub struct Copy {
    src: wgpu::Buffer,
    src_off: u64,
    dst: wgpu::Buffer,
    dst_off: u64,
    bytes: u64,
}

impl Copy {
    /// `bytes` bytes of `src` at `src_off` into `dst` at `dst_off` (both offsets and the size multiples of 4).
    #[must_use]
    pub fn new(
        src: &wgpu::Buffer,
        src_off: u64,
        dst: &wgpu::Buffer,
        dst_off: u64,
        bytes: u64,
    ) -> Self {
        Self {
            src: src.clone(),
            src_off,
            dst: dst.clone(),
            dst_off,
            bytes,
        }
    }
}

/// One node of a graph: a dispatch, or a copy that ends the current compute pass.
#[derive(Clone)]
enum Node {
    Step(Step),
    Copy(Copy),
}

/// The dispatches of one token, in execution order, with the copies between them (S19-R043).
#[derive(Default)]
pub struct Graph {
    nodes: Vec<Node>,
    dispatches: usize,
}

impl Graph {
    /// An empty graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a dispatch. Dispatches run in the order they were pushed.
    pub fn push(&mut self, step: Step) {
        self.nodes.push(Node::Step(step));
        self.dispatches += 1;
    }

    /// Appends a copy. A copy in the middle ends the compute pass before it (a copy cannot be recorded inside a pass),
    /// so the dispatches after it start a new pass in the same encoder and submission. Used by the test traces of
    /// [`crate::Stack`]; the production readback copy is a tail copy (see [`Graph::execute_copies`]).
    pub fn push_copy(&mut self, copy: Copy) {
        self.nodes.push(Node::Copy(copy));
    }

    /// Number of dispatches.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dispatches
    }

    /// No dispatches.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dispatches == 0
    }

    /// Records the graph's dispatches (and mid-graph copies) into `enc`. One compute pass per run of steps between
    /// copies; callers that interleave their own copies (the chunked prefill, S19-R106) use this directly.
    pub(crate) fn record(&self, enc: &mut wgpu::CommandEncoder, ts: Option<&Timer>) {
        let mut i = 0;
        let mut first = true;
        while i < self.nodes.len() {
            let end = self.nodes[i..]
                .iter()
                .position(|n| matches!(n, Node::Copy(_)))
                .map_or(self.nodes.len(), |p| i + p);
            if end > i {
                let timestamp_writes = match (first, ts) {
                    (true, Some(t)) => Some(wgpu::ComputePassTimestampWrites {
                        query_set: &t.set,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }),
                    _ => None,
                };
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes,
                });
                for n in &self.nodes[i..end] {
                    if let Node::Step(s) = n {
                        pass.set_pipeline(&s.pipeline);
                        pass.set_bind_group(0, &s.bind, &[]);
                        pass.dispatch_workgroups(s.groups[0], s.groups[1], s.groups[2]);
                    }
                }
                first = false;
            }
            if let Some(Node::Copy(c)) = self.nodes.get(end) {
                enc.copy_buffer_to_buffer(&c.src, c.src_off, &c.dst, c.dst_off, c.bytes);
            }
            i = end + 1;
        }
    }

    /// Runs every dispatch in one submission (a compute pass, or more when the graph has mid-graph copies) and then the
    /// tail copies. Returns without waiting; the caller reads the destination with [`Gpu::map_read`], which waits.
    ///
    /// # Errors
    /// [`GpuError::DeviceLost`] when the device was lost before the submission.
    pub fn execute_copies(&self, gpu: &Gpu, tail: &[Copy]) -> Result<(), GpuError> {
        gpu.check()?;
        let mut enc = gpu.encoder();
        self.record(&mut enc, None);
        for c in tail {
            enc.copy_buffer_to_buffer(&c.src, c.src_off, &c.dst, c.dst_off, c.bytes);
        }
        gpu.submit(enc);
        Ok(())
    }

    /// Runs every dispatch in one compute pass and one submission. With `copy_out = Some((src, dst, bytes))` the same
    /// submission also copies `bytes` of `src` into the mappable `dst`, which the caller reads with
    /// [`Gpu::map_read`] (that call waits for the submission). Returns without waiting.
    ///
    /// # Errors
    /// [`GpuError::DeviceLost`] when the device was lost before the submission.
    pub fn execute(
        &self,
        gpu: &Gpu,
        copy_out: Option<(&wgpu::Buffer, &wgpu::Buffer, u64)>,
    ) -> Result<(), GpuError> {
        gpu.check()?;
        let mut enc = gpu.encoder();
        self.record(&mut enc, None);
        if let Some((src, dst, bytes)) = copy_out {
            enc.copy_buffer_to_buffer(src, 0, dst, 0, bytes);
        }
        gpu.submit(enc);
        Ok(())
    }

    /// Runs the graph as [`Graph::execute`] (no copy-out) and returns the GPU time of its pass in nanoseconds, from the
    /// timestamp queries. Waits for completion. Benchmarks only: the timestamp readback is an extra submission. The
    /// timestamps cover the first compute pass, so a timed graph has no mid-graph copies.
    ///
    /// # Errors
    /// [`GpuError::Map`] or [`GpuError::Device`] from the readback and the wait.
    pub fn execute_timed(&self, gpu: &Gpu, timer: &Timer) -> Result<f64, GpuError> {
        gpu.check()?;
        let mut enc = gpu.encoder();
        self.record(&mut enc, Some(timer));
        enc.resolve_query_set(&timer.set, 0..2, &timer.buf, 0);
        gpu.submit(enc);
        let raw = gpu.download(&timer.buf, 16)?;
        let word = |at: usize| -> Result<u64, GpuError> {
            raw.get(at..at + 8)
                .and_then(|b| <[u8; 8]>::try_from(b).ok())
                .map(u64::from_le_bytes)
                .ok_or_else(|| GpuError::Map("timestamp readback is too short".into()))
        };
        let (t0, t1) = (word(0)?, word(8)?);
        Ok(t1.wrapping_sub(t0) as f64 * f64::from(gpu.timestamp_period_ns()))
    }
}

/// GPU begin and end timestamps (ns, relative to the first begin) of each step, each in its own compute pass, all in one
/// submission: kernel time per dispatch with no host work between them (benchmarks only, spec S19-R032).
///
/// # Errors
/// [`GpuError::Shape`] when there are more steps than a query set can index; [`GpuError::Unsupported`] when the adapter
/// has no timestamp queries or the wait fails; [`GpuError::Map`] from the readback.
pub fn step_spans_ns(gpu: &Gpu, steps: &[Step]) -> Result<Vec<(f64, f64)>, GpuError> {
    if steps.is_empty() {
        return Ok(Vec::new());
    }
    let n = u32::try_from(steps.len())
        .map_err(|_| GpuError::Shape("step_spans_ns has too many steps".into()))?;
    let count = n.checked_mul(2).ok_or_else(|| {
        GpuError::Shape(format!(
            "step_spans_ns step count {n} overflows u32 timestamps"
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
    for (i, s) in steps.iter().enumerate() {
        let i = i as u32;
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                query_set: &set,
                beginning_of_pass_write_index: Some(2 * i),
                end_of_pass_write_index: Some(2 * i + 1),
            }),
        });
        pass.set_pipeline(&s.pipeline);
        pass.set_bind_group(0, &s.bind, &[]);
        pass.dispatch_workgroups(s.groups[0], s.groups[1], s.groups[2]);
    }
    enc.resolve_query_set(&set, 0..count, &buf, 0);
    gpu.submit(enc);
    let raw = gpu.download(&buf, u64::from(count) * 8)?;
    let period = f64::from(gpu.timestamp_period_ns());
    let ticks: Vec<u64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect();
    let t0 = ticks.first().copied().unwrap_or(0);
    Ok(ticks
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[b, e]| {
            (
                b.wrapping_sub(t0) as f64 * period,
                e.wrapping_sub(t0) as f64 * period,
            )
        })
        .collect())
}
