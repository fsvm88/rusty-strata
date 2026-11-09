# 0022: CPU decode: fewer parallel regions, cheaper kernels, and the thread count

Status: built. Measured on one machine (Ryzen 9 5950X, 16 cores / 32 threads, dual-channel DDR4) with one model (Qwen3-30B-A3B Q4_K_M, 15 of 48 layers on the HIP device, the other 33 and the head on the CPU), 256-token context, 16 decoded tokens, a loaded workstation; a few percent of noise. All changes are bit-identical (below).

## Where the time went

The CPU tail was 84-88 of 105-109 ms/token (device 8.5, head 5.5). `perf` showed about a third of it in rayon (epoch pinning, work stealing, wake-up syscalls, the scheduler) on top of the K-quant kernels, because a one-token layer opened about 25 parallel regions (a matvec each: q, k, v, o, the router, and gate, up, down for each of 8 routed experts).

## What changed

| Step | CPU layers, ms/token (32 threads) | Total |
|---|---|---|
| start | 84-88 | 105-109 |
| routed experts one per rayon task, single-threaded matvecs inside (`moe.rs` `run_experts`, `Matrix::matvec_seq`) | 62 | 81 |
| q, k, v in one `rayon::scope` (`Matrix::matvec_group`) | 61.3 | 80 |
| Q4_K/Q5_K block sums accumulated in vector lanes, one horizontal sum per block (`simd.rs` `k_block`) | 55.4 | 74 |
| F32/BF16 rows dequantised in a tight loop (the F32 router matrix, 128 rows x 2048 on every layer, went through a `match` per element); `unpack_scales_mins` inlined | 45.3 | 60 |

About 44% off the token end to end at the default thread count. The expert path keeps the per-matrix parallelism when an expert's three matrices exceed 8 MiB (Mixtral): one thread per expert would be the bottleneck there. Trace callbacks are replayed after the experts finish, in the order the one-at-a-time loop made them.

**Tried and dropped:** capping each matvec region at 8 rayon jobs (worse: 64-69 ms against 61); precomputing the activation sums for the Q4_K/Q5_K mins (bit-identical, no measurable gain: 44.7 against 45.3 ms, so the kernel was bandwidth-bound there).

## The thread count (not changed)

`model.threads` defaults to one worker per logical CPU (S13-R010). On this machine that is not the fastest: CPU layers at the first step above, 32 / 24 / 16 / 12 / 10 / 8 / 7 / 6 / 4 threads gave 61 / 56 / 52 / 50 / 46 / 42 / 51 / 52 / 55 ms, and after all the changes 32 threads give 45 ms against 35 ms at 8. Decode streams about 1 GB of weights a token and a few cores saturate the memory bus; extra workers add wake-ups and share cores with SMT siblings. 8 is also the number of routed experts of this model (one per worker); 7 is much worse. **The default was left as the spec says; `--threads 8` or `model.threads = 8` is about 20% faster here.** `strata tune --threads ...` measures it, but its default sweep is 1, half and all of the logical CPUs and would not find 8.

## Evidence

- CPU fingerprints (`crates/strata-engine/tests/long_context_real.rs`, 300-token prompt plus 8 decode steps) are identical to the recorded hashes on Qwen1.5-MoE, Qwen3-30B and Mixtral after every step.
- HIP-vs-CPU real-file parity (`moe_real_hip.rs`, `qwen3moe_real_hip.rs`) still asserts logits equal to the CPU engine's bit for bit and passes.
- New tests: `strata-engine/tests/cpu_decode_paths.rs` (`matvec_seq` and `matvec_group` against `matvec` for every weight type; the routed experts equal on 1, 2, 4 and 8 workers, with the trace order), `strata-gguf/tests/float_rows.rs`. The Q4_K/Q5_K lane-accumulated kernel is covered by the existing `simd_parity.rs`.
- `scripts/ci.sh` exit 0.

## Not covered

One machine, one model, one context length. Qwen3.6 and `qwen4exp` CPU paths were not timed (no files here). The CPU head (5.5 ms, a 255 MB Q6_K matvec) is at the memory-bandwidth limit and was not changed. A remaining gap to the bandwidth floor (about 1 GB a token, roughly 20 ms at the head's 47 GB/s against 35-45 ms now) is not explained; the attention projections and the router still each open a region.

**Addendum: `strata tune` thread sweep on a real file.** Qwen3-30B-A3B Q4_K_M, CPU, Ryzen 9 5950X (16 cores, 32 threads, two 8-core complexes with their own L3), 64 prompt tokens, 32 generated, 2 reps, strata.service idle, one run (no repeat of the sweep, so differences of a few percent are noise): decode tok/s by threads: 4 -> 7.26, **8 -> 13.52**, 12 -> 12.56, 16 -> 12.13, 24 -> 11.23, 32 -> 10.29. Prefill tok/s: 5.5, 24.5, 26.2, 26.9, 26.5, 25.0. Decode peaks at 8 threads and is 31% above the default of 32; prefill is flat from 8 up. The physical-core count (16) is not the best, so SMT is not the whole story. A likely cause is one 8-core complex's L3 and memory-bound decode, but that is a hypothesis: no pinning or per-complex run was measured. Default left as S13-R010 says (user decision pending); `strata tune` now sweeps 1, a quarter and half of the logical CPUs, the physical cores and all CPUs (S14-R024), so it finds 8 here. Not tried: CPU affinity (pin to one complex), an experiment for later.

**Addendum (later): pinning to one cache domain, built and measured.** `--cpu-set ccd|ccd-smt` (config `model.cpu_set`, `strata tune` layouts; S14-R024, `crates/strata-cli/src/cpuset.rs`) pins the process to the first L3 domain before the worker pool exists. Same file and machine, 64 prompt tokens, 32 generated, 3 reps, one sweep: decode tok/s: ccd (8 threads, one per core) **14.99**, ccd-smt (16 threads) 12.48, unpinned 16 threads 12.10, unpinned 32 threads (the default) 10.10; prefill 25.4, 24.9, 26.8, 26.4. Pinning to one complex is 48% faster than the default on decode, with prefill about equal (the unpinned runs are 4% ahead on prefill). The unpinned 8-thread run of the earlier sweep gave 13.5, so the pin adds ~10% over merely using 8 threads (different sweeps, not a controlled pair). Not measured: other models, the other complex, and whether the pin helps `serve` under concurrent requests.
**Default changed (user decision): one cache domain, one thread per core.** With no `--cpu-set`/`model.cpu_set`, `serve`, `launch` and `bench` pin to `ccd` and use that many threads on every machine that reports its L3 domains (a one-domain machine gets all its cores, one thread each, pinned; amended at the user's request), and a machine that reports none gets one unpinned thread per physical core. `--cpu-set none` opts out; an explicit `--threads` above the domain's core count skips the default pin (an explicitly named set with too many threads is an error). Tune's unpinned candidates pass `--cpu-set none`, and `--write` records `none`. This amends S13-R010's "one per logical CPU" default. Second model, same machine (Qwen1.5-MoE Q2_K, 64/32 tokens, 3 reps): default (now pinned, 8 threads) 20.26 decode tok/s against 17.39 with `--cpu-set none`.

**Addendum (later still): the default pin on the device engines.** `strata bench --device ... --vram-budget-mib B`, 64 prompt / 32 generated tokens, 3 reps, default (pinned `ccd`, 8 threads) against `--cpu-set none` (32 threads), decode / prefill tok/s:

| engine, model, budget | pinned (default) | `--cpu-set none` |
|---|---|---|
| HIP, Qwen3-30B Q4_K_M, 12288 MiB | 28.93, 30.21 / 49.5, 49.8 | 26.29, 26.22 / 43.2, 43.2 |
| wgpu `--device auto`, Qwen3-30B Q4_K_M, 12288 MiB | 29.00, 29.40 / 42.2, 42.8 | 26.15, 25.54 / 37.9, 37.5 |
| HIP, Qwen3.6 IQ2_M, 6144 MiB (21 of 40 layers) | 19.58 / 30.8 | 15.85 / 23.1 |
| HIP, Qwen3.6 IQ2_M, 11000 MiB (39 of 40) | 28.82 / 124.2 | 29.00 / 116.6 |

The pin helps wherever the CPU still runs part of the model (+10-15% decode, +15-30% prefill on the splits) and is neutral when almost everything is on the device. It never lost. One to two runs per cell, no confidence interval.
