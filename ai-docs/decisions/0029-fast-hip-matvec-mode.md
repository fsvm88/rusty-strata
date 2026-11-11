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

## What would invalidate this
A user needing CPU-identical device output (use `STRATA_HIP_EXACT=1`), or a native-kernel accuracy problem on a real model.
