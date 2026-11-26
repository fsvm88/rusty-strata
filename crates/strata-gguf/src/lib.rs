//! GGUF v3 container reader and ggml dequantisers for the quantisation types used by the target packs.
//!
//! Spec: `ai-docs/specs/S01-gguf-and-quant-formats.md`. Lookup tables in [`tables`] are transcribed from ggml
//! (MIT licence, see `THIRD_PARTY_NOTICES.md`).

mod dequant;
mod error;
mod file;
mod set;
mod simd;
#[cfg(test)]
mod table_tests;
mod tables;
mod types;
pub mod pq2x;
pub mod vecdot;
pub mod writer;

pub use dequant::{dequantize_row, f16_to_f32, f32_to_bf16, f32_to_f16, ptq1_0_block_as_pq2_0};
pub use error::{GgufError, Result};
pub use file::{GgufFile, TensorAdvice, TensorInfo, Value};
pub use set::{GgufSet, ModelId};
pub use types::GgmlType;
