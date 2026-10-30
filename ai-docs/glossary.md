# Glossary

- **Expert / MoE**: model layer made of many small FFNs; a router picks top-k per token (upstream: 10 of 24,576 total).
- **Expert cache**: hot experts resident in VRAM; the rest live in pinned RAM and are computed by the CPU.
- **MTP**: multi-token prediction layer built into the model, used as a draft for speculative decoding.
- **Prompt lookup**: drafting tokens by copying from earlier context (n-gram match).
- **DeltaNet**: linear-attention mixer used in some Qwen layers alongside full attention.
- **IQ2_XS / Q2_0 / IQ3_S ...**: GGUF quantisation formats (ggml "i-quants" need lookup-table dequant).
- **GGUF**: ggml model container format.
- **Oracle**: upstream Strata, used as the reference implementation for conformance tests.
- **Pack**: a downloadable set of GGUF files for one model/quant (e.g. ISTA-DASLab IQ2_XS).
- **Routing flip**: a device top-k selection that differs from the CPU engine's exact top-k (S19-R019). Allowed only when the two selected and unselected probabilities are within the tie margin.
- **Tie margin**: the absolute probability tolerance (1e-5 at layer level, 1e-3 when the FFN input was quantised differently) inside which a selection may differ from the CPU's (S19-R019, ADR 0010).
- **Arena (device)**: the per-token scratch buffers of a graph, shared by all its layers (S19-R039); per-layer state (KV, residual, expert ids) is kept apart.
- **Teacher forcing**: the comparison feeds the device's chosen token to both sides, so one disagreement does not change the inputs of later tokens (ADR 0012).
- **Device loss**: the GPU device is gone; every later call returns `GpuError::DeviceLost` (S19-R038). Forced in tests with `Gpu::destroy`.
