# Third-party notices

- **ggml / llama.cpp** (MIT, Copyright (c) 2023-2026 The ggml authors): lookup tables in `crates/strata-gguf/src/tables.rs` are generated from `ggml-common.h`; quantisation formats and dequantisation algorithms are re-implemented from `ggml-quants.c`; test vectors in `testdata/quant` are outputs of ggml's reference functions. `testdata/oracle/qwen3moe_synth_f32.txt` is llama.cpp's logit output (CPU, F32 K/V) on a synthetic model (ADR 0005).
- **Strata** (MIT, Niko1221 and contributors): this project is a compatible reimplementation; behaviour specs in `ai-docs/` are derived from its source and documentation. No Strata source code is copied.
