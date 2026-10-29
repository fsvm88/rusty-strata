//! Activation buffers per quantisation type (spec S19-R029): an input is quantised once for each activation type that
//! its consumers need, and each consumer reads the buffers of its own type.

use crate::gpu::Gpu;
use crate::graph::Step;
use crate::kquant::ActKind;
use crate::ops::Ops;

/// The quantised copies of one f32 input, one per activation type.
pub(crate) struct Acts {
    slots: Vec<(ActKind, wgpu::Buffer, wgpu::Buffer)>,
    n: usize,
}

impl Acts {
    /// Buffers for an input of `n` values, one quantisation for each distinct type in `types`.
    pub fn new(gpu: &Gpu, n: usize, types: &[ActKind]) -> Self {
        let mut slots: Vec<(ActKind, wgpu::Buffer, wgpu::Buffer)> = Vec::new();
        for &a in types {
            if slots.iter().any(|(k, _, _)| *k == a) {
                continue;
            }
            let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
            let qa = gpu.storage_zeroed(n as u64, usage);
            let da = gpu.storage_zeroed((n / a.block() * 4) as u64, usage);
            slots.push((a, qa, da));
        }
        Self { slots, n }
    }

    /// The quantise dispatches of every type, from `x` (`n` values).
    pub fn steps(&self, ops: &Ops, x: &wgpu::Buffer) -> Vec<Step> {
        self.slots
            .iter()
            .map(|(a, qa, da)| ops.quantize_act(*a, x, qa, da, self.n as u32))
            .collect()
    }

    /// The quants and scales of activation type `a`.
    ///
    /// # Panics
    /// When `a` was not among the types given to [`Acts::new`] (a construction error in the caller).
    pub fn get(&self, a: ActKind) -> (&wgpu::Buffer, &wgpu::Buffer) {
        let (_, qa, da) = self
            .slots
            .iter()
            .find(|(k, _, _)| *k == a)
            .expect("activation type was not allocated");
        (qa, da)
    }
}
