# CPU quantised dot kernels against ggml

Goal (user): make the CPU expert kernels fast enough that a CPU pool beside the GPU pays (upstream gets about
10% from one; `upstream-speed-gap.md`, "CPU expert pool"). Contract kept: every AVX2 kernel stays bit-identical to its
scalar twin (`crates/strata-gguf/tests/simd_parity.rs`, random and edge blocks including `-128` activations). For the
grid i-quants the per-block value is `d_w * d_a * bsum` with `bsum` an exact integer, so the integer part can be
computed any way that is exact; the cross-block float order stays the scalar one.

## Method

- Ours: `cargo run --release -p strata-engine --example vecdot_bench -- <pack.gguf>` (one thread, pinned with
  `taskset -c 2`): for each expert weight type in the file, the first `*_exps` tensor of that type, 256 KiB of rows
  repeated ("hot") and 64 MiB streamed; GB/s of weight bytes. `VECDOT_DUMP=<dir>` writes the hot rows,
  `VECDOT_ONLY=<type>` runs one type.
- ggml: the llama.cpp in upstream's checkout (`third_party/llama.cpp`, built out of tree with `-DGGML_NATIVE=ON`), its
  `vec_dot` called on the same dumped rows by a 30-line C harness (Q8_K/Q8_0 activation quantised by ggml's own
  `from_float` from the same input pattern). `test-quantize-perf` agrees for the types it covers.
- Machine: Ryzen 9 5950X (Zen 3, AVX2, no AVX-512). One run per number; differences under about 5% are noise.

## Results (GB/s of weight bytes, one thread, hot rows)

| Type (pack use) | Before | After step 1 | ggml |
|---|---|---|---|
| IQ2_S (gate/up, 54 layers) | 2.62 | 5.20 | 5.90 |
| IQ3_XXS (gate/up, 17) | 2.17 | 4.45 | 5.08 |
| IQ2_XXS (gate/up, 11) | 1.78 | 3.60 | 4.74 |
| IQ3_S (gate/up, 10) | 2.59 | 4.05 | 4.60 |
| IQ1_M (gate/up, 3) | 1.27 | | 4.08 |
| IQ4_NL (down, 39) | 7.15 | | 12.67 |
| IQ4_XS (1) | 7.10 | | 16.93 |
| Q2_0 (down, 57) | 2.80 | | 2.16 |

Step 1 (IQ2_S, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S; `strata-gguf/src/simd.rs`): after ggml's AVX2 kernels (MIT), one i32
accumulator pair per block fed by `madd` of the scaled pair sums and a single horizontal sum per block, instead of two
horizontal sums per 32-value group; precomputed sign-byte masks for the 7-bit `KSIGNS` indexes; the IQ3 grids built with
one `set_epi32`; words read with one 8-byte load. Exact signs: the sign goes onto the grid (at most 62, no wrap), `y`'s
own sign moves on with `sign_epi8`, and `maddubs` multiplies by `|y|` as u8, so `-128` is exact (ggml negates `y` in i8,
which wraps there). That exactness costs 4-8% against ggml's form (measured).

Tried and dropped: a branchless f16 conversion (slower: IQ4_XS 7.3 -> 4.1 GB/s through a codegen change in its float loop);
an F16C block driver (IQ2_S 5.25 -> 4.87); a closure per group inside the `target_feature` function (not inlined: IQ2_S
4.4 -> 1.9; written as `#[inline]` target-feature functions instead).

Not yet done: IQ4_NL, IQ4_XS, IQ1_M, Q2_0; the multithreaded expert matvec and the engine-level effect.
