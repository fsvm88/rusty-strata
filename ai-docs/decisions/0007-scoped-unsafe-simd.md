# 0007: AVX2 kernels behind one scoped `unsafe` module

Status: accepted.

**Context:** the quantised integer dot kernels are the CPU decode hot path, and the instructions that make them fast
(`maddubs`, `madd`, `pshufb` lookups) are not something portable Rust reliably compiles down to.

**Decision:** CPU SIMD lives in one module, `crates/strata-gguf/src/simd.rs` (`#![allow(unsafe_code)]`, listed in
[`unsafe-allowlist.txt`](../unsafe-allowlist.txt) with the other `unsafe` sites; the workspace denies `unsafe_code`
elsewhere). It holds AVX2 (with FMA and F16C where a kernel needs them) kernels for the integer dot types, the f32 dot
and related float kernels. Rules:
- runtime feature detection; `STRATA_NO_SIMD` (unset, empty or `0` leaves SIMD on) is read once per process;
- every kernel has a compiled scalar twin, and results are bit-identical to it (the integer sums are exact and the float
  combination is shared code in `vecdot.rs`; the f32 dot reproduces the scalar kernel's fma order);
- every `unsafe` line has a `SAFETY:` comment and slice bounds are checked before pointer loads
  (`strata-engine/tests/unsafe_policy.rs`);
- no AVX-512 or NEON code. If added, it goes in the same file behind its own detection.

Single-thread speedups over scalar, measured on earlier kernel versions (Ryzen, AVX2+FMA): 1.5x (Q8_0) to 5.2x (IQ4_NL), f32 dot 1.65x. On
Qwen3.6-35B IQ2_M, decode was 6.8 tok/s without SIMD and 8.6-8.8 with it, same text.

**Alternatives:** autovectorisation (does not lower to these sequences); nightly `std::simd` (the workspace is pinned to
stable); GPU only (the CPU engine is the reference and must run without a GPU); dequantise-then-dot for Q8_0 and IQ4_NL
(cannot be made bit-identical to a SIMD kernel, and `vec_dot_type` is the S11-R002 contract).

**Invalidated if** a stable Rust SIMD or autovectorisation matches these kernels within about 10% (delete the module);
a soundness problem cannot be fixed (those kernels stay scalar); or a real pack gives different greedy text traced to the
integer path.
