# 0028: Which missing device quantisation kernels to build (Q0d)

Status: accepted (user agreed after the census).

## Context
The Q0d census (196 popular-MoE GGUFs from unsloth and bartowski, tensor type ids only, script in scratch, not committed)
found every stored type already parsed. What is missing is device kernels, and a single tensor without a kernel keeps the
whole model off that device (`--device auto` falls back to the CPU engine).

## Decision
- **Build HIP Q5_1 and Q4_1** (ids 7 and 3). Q5_1 is in mainstream K-quant files, not only exotic ones: Gemma 4 26B
  (UD-Q4_K_M, UD-Q4_K_XL), Nemotron-3-Nano (Q4_K_M, Q5_K_M, UD-Q4_K_XL), gpt-oss Q5_K_M; 21 of 196 files. Q4_1 is in 11
  (mostly plain Q4_1 files). The HIP sources already carry `vec_dot_q4_1_q8_1` / `vec_dot_q5_1_q8_1`.
- **Do not build IQ1_S on HIP now** (5 files, all `UD-IQ1_S`; needs the grid tables in the kernel; the CPU engine runs it).
- **Do not build wgpu MXFP4 (or the wgpu legacy kinds) now.** MXFP4 is 19 files, 16 of them gpt-oss (native format), which
  runs on HIP and CPU; only the non-AMD wgpu fallback lacks it.

## Alternatives considered
IQ1_S first (largest models benefit most from a GPU, but fewest files and the most kernel work); wgpu MXFP4 (only matters
off AMD hardware); doing nothing (leaves common Q4_K_M files of Gemma 4 and Nemotron on the CPU).

## What would invalidate this
MXFP4 appearing in dense or non-AMD-targeted popular models; 1-bit models of a size the CPU cannot serve acceptably;
a census of other model families showing a different mix.

## Outcome
Q5_1 and Q4_1 built (S01-R034). Correction to the context: Gemma 4 and Nemotron-3-Nano carry Q5_1 in their Q4_K_M files but have no HIP engine, so the kernel alone does not put them on the GPU; it serves gpt-oss Q5_K_M and future device paths. A side effect: the CPU engine now uses the Q8_0-activation kernel for these types, which agrees better with llama.cpp on both real files.
