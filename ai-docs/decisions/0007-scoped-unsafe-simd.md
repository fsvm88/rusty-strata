# 0007: AVX2 integer kernels behind one scoped `unsafe` module

Status: accepted; amended (every integer-kernel type, and the f32 dot).

**Decision.** `unsafe` is allowed in exactly one new module, `crates/strata-gguf/src/simd.rs` (`#![allow(unsafe_code)]` at the top of that file, listed in `ai-docs/unsafe-allowlist.txt`). The workspace lint `unsafe_code = "deny"` stays in force everywhere else. The module holds AVX2 versions (`std::arch::x86_64` intrinsics) of:

- the integer dot kernels with Q8_K activations: Q4_K, Q5_K, Q6_K, IQ4_XS, IQ2_XXS, IQ3_XXS, IQ2_S, IQ3_S, IQ1_M;
- the integer dot kernels with Q8_0 activations: Q8_0, IQ4_NL, Q2_0;
- the eight-lane f32 dot `vecdot::dot_f32`, which `strata_engine::ops::dot` calls.

Rules:

- The AVX2 path runs only when `is_x86_feature_detected!("avx2")` is true at run time, and `STRATA_NO_SIMD` (registered in `strata-config/src/env.rs`, S13-R007) is unset, empty or `0`. The variable is read once per process. `vecdot::vec_dot_scalar`, `vecdot::vec_dot_q8_0_scalar` and `vecdot::dot_f32_scalar` are always the scalar kernels.
- A scalar fallback exists for every kernel and is always compiled.
- Results are bit-identical to the scalar kernels. The integer kernels compute the same exact integer sums, and the float combination is one shared generic function per type in `vecdot.rs` (`*_dot_with`). The f32 dot does the same mul-then-add per lane in the same order, with no FMA.
- Every `unsafe` line has a `SAFETY:` comment above it. The unsafe pointer loads are preceded by a bounds check on the slice length, so a short input panics instead of reading out of bounds. `crates/strata-engine/tests/unsafe_policy.rs` enforces the comment and the allowlist entry.
- No AVX-512 and no NEON code yet.

**Why.** The integer kernels are the decode hot path for the quantised weights (S11-R010 perf notes). The instructions that make them fast, `maddubs`, `madd`, and the `pshufb` table lookup used for IQ4_NL and IQ4_XS, are not something portable Rust reliably compiles down to, and the scalar code was not going to get there by autovectorisation alone. Measured single-thread speedups, scalar vs AVX2, release build, this machine (AVX2+FMA, no AVX-512), three runs each: Q4_K 1.8-2.0x, Q5_K 4.1x, Q6_K 2.4x, IQ4_XS 4.7x, IQ2_XXS 3.4x, IQ3_XXS 3.1x, IQ2_S 5.1x, IQ3_S 4.7x, IQ1_M 3.1x, IQ4_NL 5.2x, Q2_0 3.1x, Q8_0 1.5x, f32 dot 1.65x (exact numbers and the whole-model runs are in the S11 status).

**Alternatives considered.**
- *Stay scalar and rely on autovectorisation.* Rejected on the instruction mapping, not on a measured gap: the bench's scalar column is already the compiler's output at the default x86-64 target (no `target-cpu=native`, which the S11 notes measured separately at +11%), and the scalar loops do not lower to `maddubs`/`pshufb`/sign-select sequences reliably. The one type where the scalar loop vectorises well is Q8_0 (1.5x), which is why it got the smallest gain. Not benchmarked against a hand-tuned autovectorised variant.
- *Nightly `std::simd`.* Rejected: it needs a nightly toolchain, and the workspace is pinned to stable (`rust-version = "1.98"`). `std::simd` is still unstable.
- *GPU only.* Rejected: the GPU kernel-language spike (S11-R013, ADR 0002) has not started, and the CPU reference engine must work on machines without a supported GPU and as the oracle for the GPU path.
- *Keep Q8_0 and IQ4_NL on dequantise-then-dot.* Considered when the integer kernels were added. Rejected because the integer form is ggml's `vec_dot_type` (S11-R002) and it is the only form that can be made bit-identical to a SIMD kernel. The cost is a numerics change, see Consequences.

**What would invalidate it.**
- A stable `std::simd` (or a stable autovectorisation that emits `maddubs`/`pshufb` for these loops) that matches these kernels within about 10%: then delete `simd.rs`, the allowlist entry and the `unsafe` lint exception.
- A soundness problem in the module that cannot be fixed inside it. Then the affected kernels stay scalar until fixed.
- AVX-512 or NEON kernels that need more `unsafe` than this one file. Then add them to the same file behind their own detection, not in new files, and record the change here.
- The allowlist growing beyond the files listed in `unsafe-allowlist.txt`. That is a new decision, not an extension of this one.
- A greedy-text difference on a real pack that contains Q8_0 or IQ4_NL tensors, traced to the integer path rather than to a bug elsewhere. Then those two types go back to dequantise-then-dot, and this ADR is amended.

**Effect on the workspace.** `unsafe` is also in `crates/strata-gguf/src/simd.rs`, next to the existing audited sites (mmap, the CLI's process and lock calls, `cpu.rs`). ADR 0002 (purity) is unaffected: the intrinsics are Rust, with no non-Rust code.

**Consequences amendment.**
- *Numerics.* Q8_0 and IQ4_NL weights now use integer kernels (exact i32 sums, then the float combination), where they used dequantise-then-dot before. Their matmul results change by float rounding only (agreement with the dequantised dot is tested to 2e-5 of the term magnitude for all twelve integer-kernel types). This is a change to the reference backend's output for any model with those tensors. It is not covered by a greedy-text comparison: the IQ2_M pack has no Q8_0 or IQ4_NL tensors, and the Swift pack that has them is too large to run here (below).
- *IQ2_S, IQ3_S, IQ1_M, Q2_0.* These already had scalar integer kernels. Their AVX2 versions are bit-identical to those, and the scalar float combination is unchanged.
- *The f32 dot.* `ops::dot` now dispatches to `vecdot::dot_f32`. Results are bit-identical to the old fixed-order code.
- *Whole model, IQ2_M* (Qwen3.6-35B-A3B UD-IQ2_M, 24 greedy tokens): 8.56-8.62 tok/s before this amendment (AVX2 for the six types), 8.76 tok/s now, 6.8 tok/s with `STRATA_NO_SIMD=1`. The text is identical in all nine runs. The gain is only the f32 dot, because this pack has none of the newly vectorised types.
- *Swift IQ2_XS pack, not measured.* It is the pack these kernels are for (IQ2_S 68 tensors, Q2_0 53, IQ4_NL 37, IQ3_S 44, Q8_0 7, IQ1_M 6, plus the Q4_K-family and IQ4_XS tensors). It is 63 GiB on disk, more than this machine's 62 GiB of RAM, so a decode would measure the disk rather than the kernels. Its speed claim rests on the kernel benches above.
