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

## Pool go/no-go and the first pool

Measured before building (all on this machine):
- **CPU reads of pinned host memory:** `hipHostMalloc(Mapped)` (with or without `Coherent`) streams at the same rate as
  `malloc` memory, 43-49 GB/s on 1-15 threads, so the CPU can read the host cache's slots directly.
- **Share of the token:** `rocprofv3` of a warm IQ2_XS 8k decode: GPU kernel time about 28.9 ms per token (decode is GPU
  bound); the routed expert launches are 10.9 ms (37.6%: gate/up `k_matvec_q8k_exact_pair` 7.4 ms, down
  `k_matvec_q80act_exact` 3.5 ms), device- and host-resident experts mixed. The other large block is dense VRAM matvecs
  (`native_iq4_xs_mmvq` 6.7 ms, small Q8_0 mmvq 2.8 ms): a separate GPU-kernel topic.
- **DRAM contention:** warm decode with `expert_cpu_bench` looping on 14 threads: 40.1 / 40.4 tok/s against 40.1 / 41.1
  alone; the probe still got about 19.5 GB/s (4 experts in about 265 us against 222 us alone).

Built (opt-in, `STRATA_CPU_EXPERTS=k`, off by default; `strata-hip/src/cpu_pool.rs`): on a one-token step with the host
cache on, the routing weights and the expert input come back with the ids (same event path), the CPU takes the `k`
highest host-resident slots (a fixed rule, so runs are deterministic), the device runs only its own slots (compacted ids
and weights uploaded), and the CPU's weighted sum is uploaded and added after the device combine. The CPU reads the
staged experts from the pinned slots (`HostExpertCache::staged_bytes`, borrowed under the cache lock) through
`Matrix::rows_with` against one quantised activation per matrix type.

**First result: slower.** IQ2_XS 8k, one fresh server per arm: pool off 22.4 / 26.1 cold, 37.0 / 35.3 warm; `k = 2`
21.9 / 25.2 cold, 29.4 / 29.9 warm. Text differs from pool-off on one of two prompts (expected: other summation
order). Reading, not yet measured: the CPU call runs on the host thread after the layer's launches are queued, and the
next layer cannot be queued until it returns, so its time (two experts are about 135 us in the probe, plus the rayon
wake-up, allocations and the per-call quantisation) adds to the critical path whenever it exceeds the device's
remaining work for the layer (two host experts' PCIe reads are only about 50-60 us). Next steps if continued: time the
CPU call per layer; a persistent spinning pool instead of rayon's wake per layer; start the CPU work as soon as the ids
arrive (before staging the device's experts); `k = 1`; and only then a tolerance test on synthetic logits. No
synthetic test exists for the pool yet (only the `pick` rule unit test).


## The pool made asynchronous: now a small gain

The first pool's CPU call ran on the host thread and the next layer could not be queued until it returned, so the GPU
idled between layers (and idle gaps cost: `upstream-speed-gap.md`, last section). Now `cpu_pool::spawn` runs the job on
a rayon pool thread and returns at once; the host goes on queueing. A device kernel (`k_cpu_join`, `Hip::cpu_join`)
waits, bounded (about 7 s, then it sets an error word and adds nothing), for a flag word in coherent pinned host memory
that the worker stores with release order after writing the `e` result values into the same cell; it then adds them to
the layer's FFN sum. One job is in flight at a time (the next layer's routing depends on the join). The job handle is the
model's first field, so dropping the model waits for the worker; a failed or panicked job publishes zeros and error
word 2, and every step reads the error word after its logits (an error fails the request).

Measured (IQ2_XS 8k, 8 GiB cache, one fresh server per arm, three alternating pairs, decode tok/s from `request finished`):
pool off 34.9 35.0 35.0 36.4 35.0 36.5 (mean 35.5), `STRATA_CPU_EXPERTS=3` 35.7 37.8 36.2 38.3 36.3 37.8 (mean 37.0):
**+4.2%, every pair positive**. The first, synchronous pool was 29.4 against 37.0. Single runs of k = 1, 2, 4, 6 were
34-36, 34-36, 33.5, 32.6-34.3 (inside the noise of an off-run of 31-35), so 3 is the setting with a measured gain; the
CPU can only take host-resident experts (a layer has about 2-3 of them), which bounds the gain. Text differs from the
pool-off run on one of two prompts (the CPU kernels sum in another order); two pool runs are bit-identical (fixed rule).
Test: `tests/cpu_pool_hip.rs` (synthetic `qwen4exp`, a quarter of the experts on the device: logits within 2e-3 of scale of
the pool-off run, two pool runs bit-equal, the pool actually took experts). Still opt-in and off by default: it changes
the low bits of the output and uses the CPU threads.
