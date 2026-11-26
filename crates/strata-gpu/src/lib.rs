//! Optional wgpu/WGSL GPU crate (spec S11-R013, ADR 0009, device graph of spec S19). **Not a backend**: no model code
//! depends on this crate, and nothing in it is wired into the engine.
//!
//! - [`DeviceMatrix`]: quantised matrix-vector product, Q8_0 weights with f32 activations, and IQ2_S weights with Q8_K
//!   activations (the integer scheme of `strata_gguf::vecdot`). Spike kernels, one call per submission.
//! - [`WeightKind`] and [`Ops::matvec_kind`] (spec S19, G2b): the integer matvec kernels of all fourteen weight types
//!   with a CPU integer kernel (Q8_0, Q2_0, IQ4_NL with Q8_0 activations; IQ2_S, IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_M, IQ4_XS,
//!   Q2_K, Q3_K, Q4_K, Q5_K, Q6_K with Q8_K activations), quantised on the device (ADR 0011). The layers take a kind per
//!   matrix ([`LayerKinds`], [`MoeKinds`]).
//! - [`GdnStep`]: the gated delta-net recurrence step (`strata_engine::deltanet::delta_step`), state kept on the device.
//! - [`DeltaMixer`] (spec S19-R090, G6c): the whole gated delta-net mixer of a qwen4exp or qwen35moe linear layer, pushed
//!   into a [`Graph`] (conv with history, gates, recurrence, gated head norm, quantised projections), state on the device.
//! - [`Layer4`] and [`load_layer4`] (spec S19-R093, G6f-2): one full qwen4exp layer (hyper-connection read and write,
//!   the gated delta-net or gated attention mixer, the MoE block), built from a GGUF set and checked against the engine's
//!   `forward_layers`. Not wired into the engine's device path yet.
//! - [`MoeLayer`] (spec S19, G2): one MoE layer on the device (router, softmax and top-k, grouped expert matvecs with
//!   device-side expert ids, SwiGLU, weighted combine, optional shared expert), in the same single-submission graph.
//!   [`MoeLayer::new_with_residency`] uploads only a subset of the experts and reads slots through an
//!   [`ExpertResidency`] map instead (ADR 0018 slice 2).
//! - [`Ops`] and [`DenseLayer`] (spec S19, G1): a device graph of one token's work, one submission and one readback per
//!   token. Q8_0 weights, device-side Q8_0 activation quantisation (S11-R002 contract), RMS norm, NEOX rope, a
//!   device-resident f32 KV cache, single-token GQA attention, and one dense layer. Tested against the CPU engine's
//!   ops; not yet used by any model.
//!
//! Host code only; no `unsafe`. Creating a [`Gpu`] is the only thing that touches a GPU. [`Gpu::new`] returns
//! `Ok(None)` when no Vulkan adapter exists, so callers can skip.

mod attn;
mod delta;
mod engine;
mod engine35;
mod engine4;
mod expert_residency;
mod gattn;
mod gdn;
mod gpu;
mod graph;
mod hc;
mod hdplan;
mod head35;
mod kquant;
mod layer;
mod layer35;
mod layer4;
mod matvec;
mod model;
mod moe_block;
mod moe_layer;
mod ops;
mod ple;
mod qsa;
mod scratch;
mod stack;

pub use delta::{DeltaMixer, DeltaOps, MixerMatrix, MixerWeights, OutGate};
pub use engine::{
    DEFAULT_VRAM_RESERVE, DeviceLoss, DevicePlacement, EngineError, EngineOptions, ExpertStats,
    GpuEngine, HybridEngine, Loaded, Placement, Split, load_on, load_on_traced, load_prefix_traced,
};
pub use engine4::{Hybrid4Engine, Plan4};
pub use engine35::{Hybrid35Engine, Plan35};
pub use expert_residency::{ExpertResidency, NOT_RESIDENT};
pub use gattn::{GatedAttention, GattnShape, GattnWeights};
pub use gdn::GdnStep;
pub use gpu::{Gpu, GpuError, f32_bytes, free_vram_from};
pub use graph::{Copy, Graph, Step, Timer, step_spans_ns};
pub use hc::{HcRead, HcShape, HcWeights, HcWrite};
pub use hdplan::HdPlan;
pub use kquant::{
    ActKind, AttnKinds, KQ_MAX_T, LayerKinds, MoeKinds, WeightKind, device_layout, iq2s_grid_bytes,
};
pub use layer::{AttnArch, AttnBias, DenseLayer, LayerShape, LayerTrace, LayerWeights};
pub use layer4::{Layer4, Layer4Error, load_layer4};
pub use layer35::{Layer35, LayerChunk, load_layer35};
pub use matvec::{Call, DeviceMatrix, MatvecKernels, Weights, batch_wall_ns, gpu_spans_ns};
pub use model::{EmbedSpec, LayerSpec, LoadError, MemoryPlan, SharedSpec, Spec};
pub use moe_block::FfnChunkScratch;
pub use moe_block::{
    BlockShared, MoeBlock, MoeBlockKinds, MoeBlockScratch, MoeBlockShape, MoeBlockWeights,
};
pub use moe_layer::{
    MoeLayer, MoeLayerTrace, MoeLayerWeights, MoeShape, RouterType, SharedWeights,
};
pub use ops::{
    AttnBuffers, AttnDims, EmbedKind, ExpertDims, HadamardSite, Ops, RopeStyle, rope_table,
};
pub use ple::{PleBlock, PleForm, PleShape, PleStages, PleWeights};
pub use qsa::{QsaDev, QsaMatrix, QsaSelect, QsaShape, QsaWeights};
pub use stack::{
    ActQuantTrace, Embedding, ExpertUse, Head, MAX_VOCAB, PrefixOut, Stack, StackLayer,
    StackLayerTrace, StackMemory, StackTrace, TokenOut,
};
