# 0030: Prefill GEMM on the HIP engine (fp16 dequantise + hipBLASLt)

Status: accepted (continuation of ADR 0029, user: "Go ahead" on the prefill GEMM).

## Context
After the fast native matvec (ADR 0029), 80% of prefill GPU time on Qwen3-4B was `native_mmvq_multi_kernel`, which handles
at most 8 token columns per launch with dp4a: compute bound, 478 tok/s. A batched matrix-core GEMM was the next lever.

## Decision
- In fast mode, a dense model (`qwen3`, `qwen35`; one-expert layers) builds its token-batched path with chunks of up to 256
  rows (`Hip::chunk_rows`). For a batch of at least 32 rows a plain device matrix of kind Q8_0, Q4_K, Q5_K or Q6_K (at most
  64 Mi values) is dequantised to fp16 into a shared scratch (`k_dequant_f16`, ggml's formulas, rounded to binary16) and the
  fp16 activations multiplied by it with f32 accumulation and f32 output, through **hipBLASLt** (per-shape plan cache; its
  gfx1201 kernels reach about 38 TFLOPS on a 9728 x 2560 x 256 product against about 6 for rocBLAS, which is the fallback when
  hipBLASLt has no algorithm). Smaller batches and other kinds keep the native multi-column launches.
- The BLAS calls live in their own translation unit (`hip/blas.hip`) because the hipBLASLt headers conflict with the project's
  HIP compatibility shims. The crate now links `rocblas` and `hipblaslt` (part of the ROCm install the crate already needs).
- The server's `PREFILL_PIECE` rose from 64 to 256 tokens so the chunks reach the GEMM.
- Separately, the GDN delta-rule recurrence (`k_gdn_delta_rows`) has a register-resident version for 128-wide heads: each
  thread keeps its state row in registers across all rows of a chunk. Same arithmetic, bit-identical (all modes).

## Consequences
Prefill is no longer bit-exact vs the CPU engine in fast mode (fp16 operands, about 3e-4 of scale on the synthetic
check); `STRATA_HIP_EXACT=1` restores the exact path. The GEMM scratch costs up to 128 MiB of video memory on first use,
which the VRAM planner does not count (it is not in `plan_split`): not measured against a tight budget.

## What would invalidate this
Activations beyond fp16 range in some model (the matrix inputs are post-norm, so unlikely, but unchecked); a rocBLAS/hipBLASLt
ABI change; a measured quality loss from fp16 weights on a real benchmark.
