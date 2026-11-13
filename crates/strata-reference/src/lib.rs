//! Pure, deterministic reference kernels (specs S04, S07, S11).
//!
//! This crate is the hardware-free half of the engine: the arithmetic the CPU path, the wgpu/WGSL host runners and
//! the HIP exact path are checked against. It has no device dependency, no rayon and no model loader, so its tests run
//! everywhere and can be reused by the optional backends and the fuzz targets.
//!
//! The modules are re-exported by `strata-engine` under their historical paths (`strata_engine::ops`, `::quant`,
//! `::sampler`, `::rope`, `::attention::{KvFormat, KvStore}`, `::moe::top_k`, `::qsa::selection`), so callers do not
//! change.

pub mod kv;
pub mod ops;
pub mod qsa;
pub mod quant;
pub mod rope;
pub mod routing;
pub mod sampler;
pub mod testgen;
