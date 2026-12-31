# CPU quantised dot kernels against ggml

The CPU kernels in `crates/strata-gguf/src/simd.rs` (after ggml's AVX2 kernels, MIT) are bit-identical to their scalar
twins (`tests/simd_parity.rs`): the integer part of a block is exact, and the cross-block float order stays the scalar one.
They need AVX2 and F16C; `STRATA_NO_SIMD=1` forces scalar.

## Throughput (GB/s of weight bytes, one thread, hot rows, Ryzen 9 5950X, one run each)

| Type | Before the rewrite | Now | ggml |
|---|---|---|---|
| IQ2_S | 2.62 | 5.20 | 5.90 |
| IQ3_XXS | 2.17 | 4.45 | 5.08 |
| IQ2_XXS | 1.78 | 3.60 | 4.74 |
| IQ3_S | 2.59 | 4.05 | 4.60 |
| IQ4_NL | 7.15 | 11.2 | 12.67 |
| IQ4_XS | 7.10 | 10.0-10.6 | 16.93 |
| Q2_0 | 2.80 | 3.99 | 2.16 |

Tools: `cargo run --release -p strata-engine --example vecdot_bench -- <pack.gguf>` (`VECDOT_DUMP`, `VECDOT_ONLY`) and
`--example expert_cpu_bench -- <pack.gguf> [layer]`. IQ1_M also has a SIMD kernel; it is not in the table (unmeasured).

Design points and negative results:

- One i32 accumulator pair and one horizontal sum per block; `maddubs` on `|y|` keeps `-128` activations exact (ggml wraps
  there), at a cost of 4-8%.
- IQ4_XS stays below ggml because its eight in-order adds per block are the floor of the bit-identity contract.
- Slower and dropped: branchless f16 conversion, an F16C block driver for IQ2_S, a closure inside a `target_feature`
  function (not inlined), a four-block float driver for the grid i-quants (a wash).

## Whole experts on 16 threads

One token through `k` routed experts of layer 10, IQ3_S pack (1.44 MiB an expert): 79 / 139 / 216 / 373 / 680 us for
k = 1 / 2 / 4 / 8 / 16 (19-36 GB/s); IQ2_XS similar. That is the range of the PCIe link (~26 GB/s), which made a CPU
expert pool beside the GPU worth testing.

## The CPU expert pool beside the GPU

On the retired HIP backend an asynchronous pool gave +4% on IQ2_XS (3 experts) and +5-10% on Qwen4 (`qwen4-35b-a3b.md`); a
synchronous first version was slower (29.4 against 37.0 tok/s) because the next layer waited. On Vulkan the pool exists
(`STRATA_CPU_EXPERTS`) but its synchronous path is slower, so the server default is 0. A separate Vulkan decode
path computes device-cache misses on a host spin pool while the device runs the rest (`STRATA_Q4_SPIN_THREADS`).
 Output differs from
pool-off runs (another summation order).
