# Third-party notices

- **ggml / llama.cpp** (MIT, Copyright (c) 2023-2026 The ggml authors): lookup tables in `crates/strata-gguf/src/tables.rs` are generated from `ggml-common.h`; quantisation formats and dequantisation algorithms are re-implemented from `ggml-quants.c`; test vectors in `testdata/quant` are outputs of ggml's reference functions. `testdata/oracle/qwen3moe_synth_f32.txt` is llama.cpp's logit output (CPU, F32 K/V) on a synthetic model (ADR 0005).
- **Strata HIP/CUDA kernels** (MIT, Niko1221 and contributors) and **ggml/llama.cpp** (MIT, Copyright (c) 2023-2026 The ggml authors): `crates/strata-hip/hip/native_mmvq.cu`, `iq_kernels.cu`, `s26_tsum.cuh`, `include/strata/kernels/*`, `include/strata/hip_compat/*` and `ggml/ggml-common.h` are vendored unchanged from the upstream Strata checkout, which derives the quantised matvec kernels from ggml/llama.cpp. They are built only by the optional `hip` feature; see ADR 0019 and `crates/strata-hip/hip/README.md`.
- **Strata** (MIT, Niko1221 and contributors): this project is a compatible reimplementation; behaviour specs in `ai-docs/` are derived from its source and documentation. Small reference kernels and arithmetic are ported with attribution in their source headers: `gumbel_exp` in `crates/strata-engine/src/sampler.rs` (from `src/kernels/sampler_parity.cpp`), the `spec_verify_row`/`spec_pick` decision and the `spec_verify_row` test vectors in `crates/strata-engine/src/speculate.rs` and `crates/strata-engine/tests/coupled_draft.rs` (from `include/strata/core/spec_prob.hpp`, `src/core/coupled_draft_test.cpp`), and the cell/counter/penalty-ring arithmetic in `crates/strata-engine/src/coupled.rs` (from `include/strata/core/coupled_draft.hpp`). No other Strata source code is copied.

## data/ (Strata, MIT)

`data/draft_vocab_en.bin`, `data/draft_vocab_fr.bin`, `data/draft_vocab_cyrillic.bin` and `data/expert-profile-coder.bin`
are copied unchanged from the upstream Strata checkout's `data/` directory, https://github.com/Niko1221/Strata, MIT License,
Copyright (c) 2026 Niko1221 and the Strata contributors. They are lists of integer ids (token ids and expert ranks), not
weights or text. The license text is in `crates/strata-server/web/NOTICE.md`.

## docs/monitoring/ (Strata, MIT)

`grafana-strata.json`, `prometheus.yml` and `servicemonitor.yaml` are copied unchanged from https://github.com/Niko1221/Strata (`docs/monitoring/`), MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors. The license text is in `crates/strata-server/web/NOTICE.md`.
- **PrismML llama.cpp fork** (`PrismML-Eng/llama.cpp`, MIT, Copyright (c) 2023-2026 The ggml authors, with PrismML's additions): the `PQ2_0` and `PTQ1_0` block formats and dequantisation (`crates/strata-gguf/src/dequant.rs`, `vecdot.rs`), the `prism.hadamard.*` fold semantics (`crates/strata-engine/src/hadamard.rs`) are re-implemented from its `ggml-quants.c`, `ggml-cpu/quants.c`, `llama-model.cpp` and `llama-graph.cpp`; `testdata/quant/pq2_0.bin` and `ptq1_0.bin` are outputs of its reference functions (S01-R033, S17-R009).
