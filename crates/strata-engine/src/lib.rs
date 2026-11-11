//! Model execution engine: sampling (S05), reference CPU model for `qwen35moe` (S04/S17); more architectures,
//! state management and backends follow (S07-S11).

pub mod arch;
pub mod attention;
pub mod bailingmoe3;
mod blocks;
pub mod coupled;
pub mod deepseek2;
pub mod deepseek4;
pub mod deepseek41;
pub mod deltanet;
pub mod expert_plan;
pub mod gptoss;
pub mod hadamard;
pub mod layer_plan;
pub mod linear;
pub mod mixtral;
pub mod model;
pub mod model4;
pub mod moe;
mod moe_lm;
pub mod mtp;
pub mod offload;
pub mod ops;
pub mod phases;
pub mod prefix_cache;
pub mod qsa;
pub mod quant;
pub mod qwen2moe;
pub mod qwen3moe;
pub mod rope;
pub mod sampler;
pub mod seq_lm;
pub mod slotfile;
pub mod spec_controller;
pub mod speculate;
pub mod threads;
