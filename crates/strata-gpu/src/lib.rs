//! Optional wgpu/WGSL compute spike (spec S11-R013, ADR 0009). **Not a backend**: no model code depends on this crate,
//! and nothing in it is wired into the engine.
//!
//! - [`DeviceMatrix`]: quantised matrix-vector product, Q8_0 weights with f32 activations, and IQ2_S weights with Q8_K
//!   activations (the integer scheme of `strata_gguf::vecdot`).
//! - [`GdnStep`]: the gated delta-net recurrence step (`strata_engine::deltanet::delta_step`), state kept on the device.
//!
//! Host code only; no `unsafe`. Creating a [`Gpu`] is the only thing that touches a GPU. [`Gpu::new`] returns
//! `Ok(None)` when no Vulkan adapter exists, so callers can skip.

mod gdn;
mod gpu;
mod matvec;

pub use gdn::GdnStep;
pub use gpu::{Gpu, GpuError, f32_bytes};
pub use matvec::{Call, DeviceMatrix, MatvecKernels, Weights, batch_wall_ns, gpu_spans_ns};
