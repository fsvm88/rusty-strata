# 0022: CPU decode: parallel regions, kernels and thread placement

Status: accepted, built. Measured on one machine (Ryzen 9 5950X, two 8-core L3 domains, dual-channel DDR4); a few percent
of noise.

## Context

Profiling showed about a third of CPU decode in rayon overhead, because a one-token layer opened about 25 parallel
regions.

## Decision

All changes are bit-identical (`cpu_decode_paths.rs`, `float_rows.rs`, `long_context_real.rs`):
- routed experts run one per rayon task with single-threaded matvecs inside (above 8 MiB per expert, parallelism stays
  per matrix);
- q, k, v run in one group (`Matrix::matvec_group`);
- Q4_K/Q5_K block sums accumulate in vector lanes; F32/BF16 rows dequantise in a tight loop.

On Qwen3-30B Q4_K_M with 33 CPU layers this took a token's CPU layers from about 86 to 45 ms. Precomputing activation
sums and capping jobs per region gave no gain.

## Thread count and placement

Decode is memory-bound: on this machine 8 threads beat 32 (13.5 against 10.3 decode tok/s on the CPU engine), and prefill
is flat from 8 up.

## Addendum: cache-domain pinning (`--cpu-set`, `model.cpu_set`; S13-R010, S14-R024)

`ccd` is one thread per core of the first L3 domain, `ccd-smt` every logical CPU of it, `none` no pinning; the process is
pinned before the worker pool exists (`strata-cli/src/cpuset.rs`). With nothing set, a machine with **several** domains
defaults to `ccd`, unless `--threads` asks for more than the domain's cores; a machine with one domain, or none reported,
keeps rayon's default (one thread per logical CPU). **The code differs from the recorded decision:** the user asked
for a one-domain machine to be pinned too (all its cores, one thread each); `cpuset::apply` leaves it unpinned. An explicit count above an explicit set's size is an error. When a
device computes part of the model and nothing is set, the default is unpinned with three quarters of the physical cores
(`offload_defaults`, ADR 0058). `strata tune` sweeps both pinned and unpinned layouts.

Measured decode tok/s, 64 prompt and 32 generated tokens: `ccd` 15.0, unpinned 32 threads 10.1 (Qwen3-30B); 20.3 against
17.4 (Qwen1.5-MoE).

## Not covered

One machine; `qwen3.6` and `qwen4exp` CPU paths untimed; serving under concurrent requests unmeasured; a remaining gap to
the memory-bandwidth floor is unexplained.

**Invalidated if** a kernel or memory change makes decode compute-bound again.
