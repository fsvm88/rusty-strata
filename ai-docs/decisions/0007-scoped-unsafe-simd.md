# 0007: AVX2 integer kernels behind one scoped `unsafe` module

Status: accepted.

**Decision.** `unsafe` is allowed in exactly one new module, `crates/strata-gguf/src/simd.rs` (`#![allow(unsafe_code)]` at the top of that file, listed in `ai-docs/unsafe-allowlist.txt`). The workspace lint `unsafe_code = "deny"` stays in force everywhere else. The module holds AVX2 versions (`std::arch::x86_64` intrinsics) of the integer dot kernels for Q4_K, Q5_K, Q6_K, IQ4_XS, IQ2_XXS and IQ3_XXS. Rules:

- The AVX2 path runs only when `is_x86_feature_detected!("avx2")` is true at run time, and `STRATA_NO_SIMD` (registered in `strata-config/src/env.rs`, S13-R007) is unset, empty or `0`. The variable is read once per process. `vecdot::vec_dot_scalar` is always the scalar kernel.
- A scalar fallback exists for every type and is always compiled.
- Results are bit-identical to the scalar kernels: the SIMD code computes the same exact integer sums, and the float combination is one shared generic function in `vecdot.rs`.
- Every `unsafe` line has a `SAFETY:` comment above it. The unsafe pointer loads are preceded by a bounds check on the slice length, so a short input panics instead of reading out of bounds. `crates/strata-engine/tests/unsafe_policy.rs` enforces the comment and the allowlist entry.
- No AVX-512 and no NEON code yet. IQ2_S, IQ3_S, IQ1_M and Q2_0 stay scalar.

**Why.** The integer kernels are the decode hot path for the quantised weights (S11-R010 perf notes). The instructions that make them fast, `maddubs`, `madd`, and the `pshufb` table lookup used for IQ4_NL, are not something portable Rust reliably compiles down to, and the scalar code was not going to get there by autovectorisation alone. Measured single-thread speedups from this change, scalar vs AVX2, release build, this machine (AVX2+FMA, no AVX-512): Q4_K 1.8x, Q5_K 4.1x, Q6_K 2.4x, IQ4_XS 4.1-4.7x, IQ2_XXS 3.7-3.9x, IQ3_XXS 3.2x. Whole-model decode of Qwen3.6-35B-A3B IQ2_M (24 greedy tokens, warm cache): 6.7-6.8 tok/s scalar, 8.4-8.5 tok/s with AVX2, identical text (see the S11 status for the full numbers).

**Alternatives considered.**
- *Stay scalar and rely on autovectorisation.* Rejected on the instruction mapping, not on a measured gap: the bench's scalar column is already the compiler's output at the default x86-64 target (no `target-cpu=native`, which the S11 notes measured separately at +11%), and the scalar loops do not lower to `maddubs`/`pshufb`/sign-select sequences reliably. Not benchmarked against a hand-tuned autovectorised variant.
- *Nightly `std::simd`.* Rejected: it needs a nightly toolchain, and the workspace is pinned to stable (`rust-version = "1.98"`). `std::simd` is still unstable.
- *GPU only.* Rejected: the GPU kernel-language spike (S11-R013, ADR 0002) has not started, and the CPU reference engine must work on machines without a supported GPU and as the oracle for the GPU path.

**What would invalidate it.**
- A stable `std::simd` (or a stable autovectorisation that emits `maddubs`/`pshufb` for these loops) that matches these kernels within about 10%: then delete `simd.rs`, the allowlist entry and the `unsafe` lint exception.
- A soundness problem in the module that cannot be fixed inside it. Then the kernels stay scalar until fixed.
- AVX-512 or NEON kernels that need more `unsafe` than this one file. Then add them to the same file behind their own detection, not in new files, and record the change here.
- The allowlist growing beyond the files listed in `unsafe-allowlist.txt`. That is a new decision, not an extension of this one.

**Effect on the workspace.** `unsafe` is now also in `crates/strata-gguf/src/simd.rs`, next to the existing audited sites (mmap, the CLI's process and lock calls, `cpu.rs`). ADR 0002 (purity) is unaffected: the intrinsics are Rust, with no non-Rust code.
