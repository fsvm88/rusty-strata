//! GGUF v3 container reader and ggml dequantisers for the quantisation types used by the target packs.
//!
//! Spec: `ai-docs/specs/S01-gguf-and-quant-formats.md`. Lookup tables in [`tables`] are transcribed from ggml
//! (MIT licence, see `THIRD_PARTY_NOTICES.md`).

mod dequant;
mod error;
mod file;
pub mod pq2x;
mod repack;
mod set;
mod simd;
pub mod switch;
#[cfg(test)]
mod table_tests;
mod tables;
mod types;
pub mod vecdot;
mod view;
pub mod writer;

pub use dequant::{dequantize_row, f16_to_f32, f32_to_bf16, f32_to_f16, ptq1_0_block_as_pq2_0};
pub use error::{GgufError, Result};
pub use file::{GgufFile, TensorAdvice, TensorInfo, Value};
pub use repack::q3_k_to_q6_k;
pub use set::{GgufSet, ModelId, shard_name};
pub use types::GgmlType;
pub use view::{Dims, TensorView, check_shape};
