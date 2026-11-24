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

| Type (pack use) | Before | Now | ggml |
|---|---|---|---|
| IQ2_S (gate/up, 54 layers) | 2.62 | 5.20 | 5.90 |
| IQ3_XXS (gate/up, 17) | 2.17 | 4.45 | 5.08 |
| IQ2_XXS (gate/up, 11) | 1.78 | 3.60 | 4.74 |
| IQ3_S (gate/up, 10) | 2.59 | 4.05 | 4.60 |
| IQ1_M (gate/up, 3) | 1.27 | | 4.08 |
| IQ4_NL (down, 39) | 7.15 | 11.2 | 12.67 |
| IQ4_XS (1) | 7.10 | 10.0-10.6 | 16.93 |
| Q2_0 (down, 57) | 2.80 | 3.99 | 2.16 |

Step 1 (IQ2_S, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S; `strata-gguf/src/simd.rs`): after ggml's AVX2 kernels (MIT), one i32
accumulator pair per block fed by `madd` of the scaled pair sums and a single horizontal sum per block, instead of two
horizontal sums per 32-value group; precomputed sign-byte masks for the 7-bit `KSIGNS` indexes; the IQ3 grids built with
one `set_epi32`; words read with one 8-byte load. Exact signs: the sign goes onto the grid (at most 62, no wrap), `y`'s
own sign moves on with `sign_epi8`, and `maddubs` multiplies by `|y|` as u8, so `-128` is exact (ggml negates `y` in i8,
which wraps there). That exactness costs 4-8% against ggml's form (measured).

Tried and dropped: a branchless f16 conversion (slower: IQ4_XS 7.3 -> 4.1 GB/s through a codegen change in its float loop);
an F16C block driver (IQ2_S 5.25 -> 4.87); a closure per group inside the `target_feature` function (not inlined: IQ2_S
4.4 -> 1.9; written as `#[inline]` target-feature functions instead).

Step 2 (IQ4_NL, IQ4_XS, Q2_0): the scalar float work per 32-value block was the cost, not the integer part (a
four-block IQ4_NL integer kernel alone was slower, 7.15 -> 6.52). Now four blocks (Q8_0 types) or one block's eight
sub-blocks (IQ4_XS) at a time: exact integer sums through one `hadd` tree (`hsum4`), the products `d_w * d_a * s` as
4- or 8-lane multiplies (IEEE multiplies and the i32 -> f32 conversion are lane-wise identical to the scalar ones, F16C
for the four block scales), and only the final `sumf +=` chain in scalar order (the `0.0 +` start of Q2_0's `sumi` kept,
so a `-0.0` product rounds as in the scalar loop). IQ4 values through `maddubs(|y|, sign(x, y))` (exact: `|x| <= 127`).
Q2_0's 2-bit fields are unpacked with one `srlv_epi32` per half and the activations transposed 4x4 inside each lane to
match. SIMD now needs F16C as well (every AVX2 CPU has it). IQ4_XS stays at 10-10.6 against ggml's 16.9: its eight
in-order adds per block are a floor of the bit-identity contract, and it is one layer of one pack.

Also tried: the four-block float driver for the grid i-quants (one `hadd` tree and lane-wise products per four
256-value blocks): a wash (IQ2_S 5.2 -> 5.0, IQ3_XXS 4.45 -> 4.56), reverted; their float part is one per 256 values.

Not yet done: IQ1_M (3 layers of one pack).

## Whole experts on 16 threads (the CPU-pool question)

`cargo run --release -p strata-engine --example expert_cpu_bench -- <pack.gguf> [layer]`: one token through `k` routed
experts of one layer (gate, up, SiLU * up, down), rayon tasks of 80 rows, pages warm, "cold" = distinct experts each
repetition (bytes from RAM). Each task re-quantises the activation, so this overstates the cost slightly.

| Layer 10 | 1 expert | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| IQ3_S pack (IQ2_S gate/up, Q2_0 down, 1.44 MiB) | 79 us (19 GB/s) | 139 us (22) | 216 us (28) | 373 us (32) | 680 us (36) |
| IQ2_XS pack (IQ2_XXS gate/up, Q2_0 down, 1.25 MiB) | 78 us (17) | 135 us (19) | 222 us (24) | 369 us (28) | 640 us (33) |

Before the kernel work the same expert took about 560 us on one thread and 16 experts 1,140 us
(`upstream-speed-gap.md`). The GPU reads a host expert over PCIe 4.0 at no more than about 26 GB/s in practice, so the
CPU is now in the same range: a pool that computes part of each layer's host-resident experts while the GPU reads the
rest could cut the host-expert time that dominates warm decode (about 356 host lookups, roughly 390 MB, per IQ2_XS
token). Both read the same DRAM (dual-channel DDR4, about 45-50 GB/s), so the combined rate is bounded by it; that is
an estimate until measured.
