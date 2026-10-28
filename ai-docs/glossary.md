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
