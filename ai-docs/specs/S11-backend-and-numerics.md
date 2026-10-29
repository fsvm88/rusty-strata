# S11: Backend abstraction, numerics contract, kernel catalogue

Status: **drafted**. Answers S01-O1. Crate target: `strata-engine` (`Backend` trait) + `strata-backend-cpu` (reference) + `strata-backend-hip` (later).

## Purpose
Say exactly which operations a backend must provide, which results must be bit-exact, which are tolerance-bounded and against what, and how backends are tested against each other and the oracle. This is the contract that lets CPU, HIP and later backends coexist.

## Sources studied
Upstream kernel/parity test names (`src/kernels/*_parity.cpp`: ~60 files), `src/kernels/cpu/q8k_quant_parity.cpp` (header), `cpu/expert.cpp` (head), `include/strata/kernels/{gr,sampler,mrope}.hpp`, `third_party/llama.cpp/ggml/src/ggml.c` + `ggml-cpu/ggml-cpu.c` type traits (which activation type each weight type is multiplied with) + `ggml-quants.c` (`quantize_row_q8_K_ref`), oracle fixtures `src/kernels/ple_oracle_vectors.inc` (PLE hash cases) and `qsa_oracle_vectors.inc` (f32->f16 conversion table). Not read: any kernel body.

## Findings (answers S01-O1)
1. **Quantised matmuls use ggml's integer-dot scheme.** Activations are quantised on the fly (`vec_dot_type`): `Q8_K` (256-element blocks: `d:f32`, `qs:i8[256]`, `bsums:i16[16]`) for Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ1_M, IQ4_XS (and Q*_K); `Q8_0` (32-element blocks, `d:f16`) for Q8_0, IQ4_NL, and **Q2_0** (`ggml_vec_dot_q2_0_q8_0`). Upstream's AVX2/AVX-512 CPU kernels are tested "byte for byte" against ggml's quantiser (`q8k_quant_parity`) and to ~1e-6 relative against ggml's dot (`P0.T2 parity rel 1.461e-06`). Therefore **bitwise equal activation quantisation and exactly equal integer sums are achievable and required; the final float accumulation tolerance is ~1e-5 relative per output.**
2. `quantize_row_q8_K` (reference): per 256-block find `amax` and the signed `max` of the element with largest |x|; if `amax == 0` => `d=0, qs=0`; else `iscale = -127/max`; `qs[j] = min(127, nearest_int(iscale*x[j]))`; `bsums[j] = sum of 16 consecutive qs`; `d = 1/iscale`. (`nearest_int` = round-to-nearest-even via the magic-number trick; **bit-exactness depends on using the same rounding**.)
3. Hyper-connection weights are BF16 and upstream's *default* contract rounds the activations to BF16 before the two HC projections ("historical BF16-rounded reference"); an opt-in FP32 contract multiplies BF16 weights by FP32 activations (matching llama.cpp's CUDA MMVF). "Activation precision must be pinned with the oracle backend and batch geometry, not inferred from weights" (gr.hpp).
4. Upstream pins several reduction orders ("existing FP32 reduction trees remain unchanged"), uses `--use_fast_math` in CUDA (cos/sin off by 0.0014 rad at 32K vs precise libm; opt-in float64 rope table fixes it), and has CUDA-graph captured kernels whose results equal eager ones.

## Numerics classes
- **N0 bit-exact**: dequantisation (S01), Q8_K/Q8_0 activation quantisation, tokenizer, template, PLE hash, sampler given logits (S05), top-k selection given scores (ties rule), integer parts of dots, f16<->f32 conversions, IEEE ops sequences specified in-line.
- **N1 reproducible-order float**: every float reduction in the *reference CPU backend* has a fixed, documented order independent of thread count and SIMD width (deterministic partitioning); results are identical run-to-run and across thread counts.
- **N2 tolerance vs oracle**: whole-layer / whole-model results vs the oracle (llama.cpp-fork CPU build and upstream's service). Proposed metrics: (a) final-logit relative L2 error; (b) top-1 agreement over a corpus; (c) top-5 set overlap; thresholds set **after** measuring oracle self-variance (CPU vs GPU in upstream, thread count) — until then, targets: rel L2 <= 1e-3 vs llama.cpp CPU for the same quantised weights, top-1 agreement >= 99% on greedy continuations of 64 tokens.
- Any backend other than the reference CPU one is tested **against the CPU reference** with N2 tolerances plus op-level tolerances recorded per op.

## Backend trait (S11-R001..)
Design rule: the trait is the *op list* of S04-S09, coarse enough that a GPU backend can fuse, fine enough that the CPU backend is simple and testable op by op. Shapes as in S04.
| Op | Semantics | Class |
| --- | --- | --- |
| `embed_gather(table,type,ids)` | dequantise rows | N0 |
| `rms_norm_grouped(x, gamma, groups, eps)` | S04 hc_mix/ple norms; `l2n` variant (eps/n, /sqrt n) | N1 |
| `linear(W:{f32,bf16,f16,quant T}, x)` | quantised path = Q8 activation quant (N0) + integer dots (exact ints) + f32 scale accumulation (N1) | mixed |
| `hc_mix`, `hc_combine` | S04-R010/R011, BF16-round option flag | N1 |
| `rope_imrope(x, pos3, n_rot, base, sections)` | S04-R021 | N1 (angles via f64 table, then cast) |
| `attention_dense`, `attention_qsa(top_k)`, `qsa_topk(...)` | S04-R020/R060; KV formats from S07 | N1/N2 |
| `gdn_step`, `gdn_chunk`, `conv1d_causal(state)` | S04-R030 | N1 |
| `moe_route`, `moe_experts(grouped)`, `shared_expert` | S04-R040, S08 | N1 |
| `ple_gather`, `ple_block` | S04-R050 | N0 hash / N1 block |
| `sampler_pick` | S05 | N0 |
| `kv_append/commit/truncate`, `state_snapshot/restore` | S07 | — |
Backends declare capabilities (supported weight types, KV formats, fused ops); the engine falls back to composed ops when a fused op is missing. A `BackendError` enum (OOM, unsupported, device lost, numeric-guard tripped) is returned, never panics/aborts (Rust improvement over `GGML_ASSERT`).
- **S11-R001 Activation quantisers (N0):** `quantize_row_q8_K` and `quantize_row_q8_0` follow ggml's reference exactly (Q8_K: `iscale=-127/max(signed value of largest |x|)`, `qs=min(127, nearest_int(iscale*x))`, `d=1/iscale`, all-zero block => `d=0`; Q8_0: `d=amax/127`, `qs=roundf(x/d)`, scale stored as f16); `f32_to_f16` is round-to-nearest-even incl. subnormals and overflow to infinity. Verified bit-for-bit against ggml (80 cases, 4000 conversions).
- **S11-R002 Quantised matmul contract:** the activation row is quantised with the weight type's `vec_dot_type` (Q8_K for k-quants and i-quants except IQ4_NL; Q8_0 for Q8_0, IQ4_NL, Q2_0; F32 for F32 weights), then multiplied against the dequantised weights. Computing the dot as `sum(dequant_w[i] * (d_act * q_act[i]))` in f32 (fixed order) equals ggml's integer-dot result up to float rounding (~1e-6 relative), so no per-type dot kernels are needed in the reference backend.
- **S11-R010 Reference CPU backend** implements every op in portable Rust (scalar + `std::simd`/intrinsics behind feature detection with scalar fallback); SIMD paths must be bit-identical to the scalar path for N0 and N1 ops (property tests, random inputs, all supported ISAs: AVX2, AVX-512 optional, NEON later).
- **S11-R011 No `unsafe` outside a small audited set of modules** (**done:** workspace lint `unsafe_code = "deny"`; exceptions are `#[allow(unsafe_code)]` on single functions, files listed in `ai-docs/unsafe-allowlist.txt`, and `crates/strata-engine/tests/unsafe_policy.rs` fails when an `unsafe` lacks a `SAFETY:` comment or a file is missing from / stale in the list) (mmap, SIMD intrinsics, FFI to HIP); each `unsafe` block carries a safety comment; `forbid(unsafe_code)` elsewhere.
- **S11-R012 Numeric guards** (**done, always on:** `ModelError::NonFinite{layer, what}` after each layer's mixer and expert output and on the final logits, both models, single-token and batch paths; cost is one pass over a few thousand floats per layer; tested by planting a NaN in a weight; the request ends with an error, the sequence state of that request is discarded, the server keeps serving) (debug/test builds and optionally release): detect NaN/Inf in activations per layer and return a typed error naming layer/op (upstream aborts or emits garbage).
- **S11-R013 GPU kernel language** decision (ADR 0002 spike): candidates HIP C++ via FFI is *not* allowed by ADR 0002 purity unless the spike proves no Rust-only path (see ADR 0002's candidates). Spike deliverable: a Rust-authored kernel (e.g. rust-gpu/rust-cuda-style, or wgpu/WGSL compute) for `linear(Q8-activation × IQ2_S)` and `gdn_step` on gfx1201, measured vs an upstream HIP kernel.
- **S11-R014 Determinism of tests:** all randomised tests use a seeded PRNG recorded in the failure message.

## Findings from the first model-level parity work (qwen35moe, 5-token prompt)
- Reproducing ggml's activation quantisation (R001/R002) takes layer 0 from ~5e-2 (float activations) to ~5e-7 relative error versus llama.cpp: the integer-dot scheme is the dominant numerical effect, and the "quantise then dequantise the activation" shortcut reproduces it.
- Beyond layer 1 the error grows (1e-5 -> 1e-3 -> 1e-2) in discrete jumps: a ~1-ulp difference in an activation (e.g. SiLU via ggml's vectorised `expf` vs libm) flips one quantised integer, and the recurrent state/KV carry it forward. This is chaotic amplification, not a bug; matching it would require emulating ggml's SIMD `expf` and summation orders.
- Noise floor: llama.cpp compared with itself (flash-attention on vs off) differs by rel L2 3.5e-2 on the logits and KL 2.2e-3 with a changed top-5 tail; thread count changes nothing (bit-identical). Ours vs llama.cpp: KL 4.6e-3, identical top-5. f16 KV storage (llama.cpp's default) did not reduce the gap (KL 5.1e-3).
- **Therefore the model-level acceptance criterion (N2) is distributional:** same top-1, top-5 overlap >= 4, KL(oracle || ours) < 1e-2 on the next-token distribution, plus elementwise parity (<1e-5) only for layer 0 / single-op tests. Thresholds to be re-validated on a multi-prompt corpus.

- **qwen4exp (Swift IQ2_XS):** noise floor measured on the same prompt: llama.cpp flash-attention auto vs off gives KL 2.6e-2 / rel L2 9.8e-2 (higher than qwen35moe's 2.2e-3 / 3.5e-2: the hyper-connection residual streams and 2-bit experts amplify rounding flips); ours vs llama.cpp KL 1.6e-2, identical top-5. BF16 weights multiply BF16-rounded activations: not rounding makes layer 0 worse (8e-3 vs 5e-4) and KL 3.1e-2 vs 1.6e-2, confirming ggml's `vec_dot_type = BF16` behaviour.

## Test plan
Per-op parity tests exactly mirror upstream's `*_parity` list as inspiration (listed in the sources) but are our own: reference = Python/numpy f64 formulas from S04 + ggml C functions built in scratch for N0 items; GPU backend vs CPU backend at op and layer level; SIMD vs scalar equivalence; thread-count invariance; NaN-guard tests.

## Open questions
O1 exact `nearest_int` and AVX Q8_K quantiser differences (ggml AVX code vs `_ref`): bitwise equal? (upstream tests "byte for byte" against both — good sign). O2 whether to implement `vec_dot` with ggml's exact float accumulation order (to get N0 on the dot) vs allow N1 within 1e-5. Decide after measuring llama.cpp generic vs AVX2 differences (they already differ in last bits). O3 BF16 HC rounding default: choose the upstream default for oracle parity, expose an FP32 option. O4 fp16 conversion rounding mode for KV (`qsa_oracle_vectors.inc` has a 66-entry f32->f16 table of corner cases: reuse).
