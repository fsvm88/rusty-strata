# 0029: Fast native matvec mode on the HIP engine

Status: accepted (user: "accelerate HIP to the max the hardware can take").

## Context
The HIP matrices used only the "exact" kernels, which reproduce the CPU engine's arithmetic bit for bit (one thread per row,
Q8_K/Q8_0 activations in the CPU's order). rocprof on Qwen3-4B Q4_K_M decode showed 83% of GPU time in `k_matvec_q8k_exact`
at about 92 us per call: 48 tok/s decode and 152 tok/s prefill, about 19% of the card's memory bandwidth. The vendored
llama.cpp-derived `native_mmvq` kernels (Q8_1 activations, whole warps per row) were present but only used by one test.

## Decision
- A **fast matvec mode** (`Hip::set_fast_matvec`): plain device matrices and the resident, table-less experts of routed tensors
  of a kind with a native kernel run the native kernels (plain: `strata_hip_mmvq_f32`, up to 8 rows per launch; routed: a new
  expert-indexed single-column launch `strata_hip_mmvq_ids_f32`, one launch over all rows with the expert ids read on the
  device, kinds Q2_0, Q3_K..Q6_K, Q4_0, Q5_0, Q8_0, IQ4_NL, IQ4_XS). The result is within tolerance of the CPU engine (about
  1e-3 relative on K-quants, more on Q6_K), **not bit for bit**.
- The server turns it on by default; `STRATA_HIP_EXACT=1` turns it off. The default of `Hip` itself, and so of the whole test
  suite, stays exact: the bit-for-bit evidence (S11, S17, S24) is unchanged.
- Not covered (stay exact): IQ2/IQ3/IQ1 and Q2_K experts, anything in pinned host memory (expert offload), per-expert
  placement tables, F32/F16/BF16 matrices, Q4_1/Q5_1/MXFP4.

## Consequences
Qwen3-4B decode 48 to 101 tok/s, prefill 152 to 478; Qwen3.5-9B decode 22 to 50, prefill 51 to 194 (one run each; greedy text unchanged on the one prompt checked). Details and limits: S11-R015.
The CPU-versus-HIP "identical text" claims in the docs hold for the exact mode; in fast mode text can differ after a near tie.

## Addendum: `qwen4exp`'s dense BF16 matrices and table-less host experts

The Swift IQ2_XS pack's dense matrices are BF16; `rocprofv3` on `qwen4exp` showed `k_matvec_bf16_exact` at 73.8% of device
kernel time (1,891 calls, 730 ms for 16 prompt + 2 generated tokens at 14 of 48 layers on the card). The one-thread-per-row
exact kernel reads 16-bit weights uncoalesced across threads. Two additions to the fast mode:

- **F16/BF16 plain device matrices** take `Hip::matvec_half_fast_rows`: one 128-thread block per output row, coalesced
  16-bit loads, the F32 fast kernel's wave reduction, and a 128-bit (`uint4`) load form when the row width is a multiple of
  8 (the scalar form otherwise). The activation is rounded to BF16/F16 as the exact kernel does; the reduction order
  differs, so this is fast-mode tolerance, not bit identity. `mat::tests::the_fast_16_bit_matvec_matches_the_exact_kernel`
  checks both kinds and both widths (worst relative < 5e-3 on exactly representable values).
- **Table-less routed tensors in pinned host memory** (the per-tensor expert offload) now take the existing expert-indexed
  native launch with the host buffer as the base pointer; the kernel's coalesced per-row layout is what makes the host
  read worthwhile. A new `q8c` scratch lets a hyper-connection mix keep `xn`'s Q8_0 quantisation for its inject after
  `hc_lo`'s, removing one quantisation per mix.

Measured on the Swift pack (48 of 48 layers, 8 GB expert cache, experts in pinned host memory, context 8192, f16 KV):
decode **7.9 -> 23.9 tok/s** on a 256-token request with a trained expert profile and the adaptive tier (20.4 without
adapt, 17.8 per-tensor), prefill 30.4 -> 45-49 tok/s (70.6 per-tensor). The Swift pack is a post-trained derivative, not
the official `Qwen/Qwen3.8-Flash-Next` checkpoint; it keeps all six hyper-connection matrices per layer in BF16, while
the official Unsloth IQ1_M GGUF stores the down/up ones as Q8_0, so the BF16 kernel's share of the official base's token
time will be much smaller and **23.9 tok/s is a Swift-pack number, not the official model's**. The official GGUF's
metadata and 1,224 tensor names/shapes were checked against this pack; the official weights were not run. The
per-expert pointer-table path (the profile placement) takes the table-aware grouped launch for prefill since Q3
(S11-R017 addendum: 76.6 tok/s at ~64 tokens and 137.9 at ~512); its single-token routed path still runs
the exact expert kernels, so a table-aware fast expert-indexed launch is the next candidate. `bench_host_expert_hip`
measures the fast expert launch at 23.6 GB/s from pinned host
memory versus 147.8 GB/s resident. Full table and commands: `ai-docs/research/qwen4exp-fast-hip.md`.

## What would invalidate this
A user needing CPU-identical device output (use `STRATA_HIP_EXACT=1`), or a native-kernel accuracy problem on a real model.
