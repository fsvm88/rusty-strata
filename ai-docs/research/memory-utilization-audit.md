# Memory-utilisation audit of every path

Goal (user): for all paths, find what does not use the memory system fully and research what to do about
it. This is a **desk audit**: two Haiku read-through agents collected the figures below from the existing docs, and the
Vulkan rows come from ADR 0047. **Nothing here was re-measured, and the Haiku citations were not re-checked line by
line**; treat every row as "what the docs say" until a measurement pass confirms it. Items to measure are marked
*(unmeasured)*.

## Ceilings (as the docs state them; they disagree)

- RX 9070 XT VRAM: 640 GB/s spec (256 bit at 20 Gb/s); a cold Vulkan matvec reaches 628 (98%); HIP docs also use 591
  (device copy) and ~600.
- PCIe to the card: 28.7-28.8 GB/s measured pinned read (`qwen4exp-speed-pass-2.md:114`); other docs say 26 or 28.4;
  `qwen4exp-fast-hip.md:9` says PCIe 5.0, `upstream-speed-gap.md:219` reasons from 4.0 x16. Reconcile.
- Host DRAM: `dmidecode` shows 4 DIMMs DDR4 at 3600 MT/s (Ryzen 9 5950X, two CCDs); `ram-bandwidth.md:19` says
  "DDR5", which is wrong. Estimated 45-50 GB/s, pinned reads measured 43-49 (`cpu-kernels.md:74-81`); no STREAM-style
  ceiling was ever measured with the engine's own thread layout *(unmeasured)*.

Model files for Bonsai runs: `/data/rusty-strata-models/bonsai25/` (PQ2_0, Q2_0 and PTQ1_0, each `-mtp`); the Swift, Qwen3, Qwen3.5 and unsloth files are under `/var/lib/strata/Strata-data/models/` (not Bonsai).

## Gaps by path

### HIP, dense Bonsai (queued, see below)
- B1 Few-token int8 window kernel (MTP verify, 17408-row FFN): 67.7 us against 37 us ideal, ~55% of read bandwidth
  (345 GB/s of 591 in the isolated test). **Re-measured: not a memory problem.** Removing every global load
  leaves the time unchanged (87 -> 86 us); the kernel is instruction/latency-bound with a ~70 us floor, the same bytes
  stream in 45 us (`bonsai-2-5-hip.md`, last section). A cheaper 2-bit decode took 8% off the kernel (bit-exact).
- B2 Plain decode 500-560 GB/s (78-88%); the doc gives both figures for the same 13.3 ms/token and does not reconcile
  them (`:40`, `:80`). About 3.7 ms/token is dispatch gaps (~900 launches); Vulkan won +11% from barrier/fusion work.
- B3 Decode attention: "3x off the cache-read floor" (`:43`), "5-16x off the roofline" (older note, `:47`), "92% of
  the floor at 32k" (later note); the notes conflict. The K and V phases were never measured separately *(unmeasured)*;
  Vulkan's V phase went 250 -> 590 GB/s from wider loads.
- B4 Native PTQ1_0 decodes 48.4-48.9 against 55.9 repacked although it reads 7% fewer bytes (`:94`): the trit decoder's
  arithmetic and uneven split over four threads. The repack is the default, so this only matters if the native layout
  is wanted (the fork's 58.8 on this file is reached by neither). Upper bound of the byte saving here is 7%, not the
  22% Vulkan sees (that is against a 2-bit repack).
- B5 Prefill int8 kernel ~88 of ~390 TOPS, delta rule 70 ms, host time 65 ms of a prefill (compute side, not
  bandwidth).

### HIP, qwen4exp (Swift)
- Device-resident experts read at 148 GB/s of 640; the table-aware single-token expert path is missing and the doc
  calls it the largest remaining lever (`qwen4exp-fast-hip.md:41,97-102`). `k_matvec_bf16_exact` is 73.8% of device
  time from scattered 16-bit loads (`:23-26`).
- Host-resident experts sit at the PCIe ceiling (22.5-27.3 of 28.7 GB/s): only fewer bytes help
  (`ram-bandwidth.md`: expert skipping, activation sparsity; channel dropping 20% costs 0.018 KLD).
- About 2 ms of device idle between kernels (`upstream-speed-gap.md:541`).

### HIP, other MoE and new architectures
- qwen3moe, qwen2moe, mixtral, deepseek2, gpt-oss: **no GB/s measured anywhere**; qwen3moe expert matvecs are called
  launch-bound (8 us average, `0019:813`); real-model numbers for the 8-layer synthetic are open (`0021:278`).
  deepseek4/41 offload: ~114 host round trips per token, slower than the CPU (`S24:68`).
- Measure first: a per-kernel GB/s table like the Bonsai path has *(unmeasured)*.

### CPU engine
- Decode scales backwards with threads: Qwen3-30B Q4_K_M 13.5 tok/s on 8 threads, 10.3 on 32, 15.0 with CCD pinning
  (`decisions/0022:40-42`); hypothesis is a per-CCD limit, not measured against a ceiling.
- Per-thread kernels are compute-bound: IQ2_S 5.2, IQ3_XXS 4.45, IQ4_XS 10-10.6 GB/s (ggml 5.9 / 5.1 / 16.9); the
  IQ4_XS gap is a floor of the bit-identity contract (`cpu-kernels.md`).
- Whole experts on 16 threads reach 19-36 GB/s against an estimated 45-50.
- CPU MTP head: 7 GB/s on a 40 MB cell, "far from memory bound" (`upstream-speed-gap.md:659`) while `:669` calls a 250
  MB cell bandwidth-bound; the two byte counts conflict.
- Not analysed: CPU attention and KV traffic, prefill bandwidth, mmap page costs on the CPU fallback.

### wgpu (`strata-gpu`)
- IQ2_S matvec 12-28% of nominal (compute-bound), Q8_0 60%; never measured on a real model (`0009`, `0011`). Low
  priority: HIP and Vulkan supersede it.

### Vulkan (ADR 0047 queue, repeated here for completeness)
- Decode matvec at 98% of the pins; ~2.3 ms of a 16.4 ms token is barrier drain; q4 attention instruction-bound
  (220 vs 590 GB/s per phase); prefill GEMM ~80 of ~195 TFLOP/s; PTQ1_0 through the server and the HIP-style K phase
  not measured.

## Queue: Bonsai on HIP (started, in this order)

1. **B1 window kernel** (started): found to be instruction-bound, decode shuffle made cheaper (-8%, bit-exact);
   next is the per-step instruction count (scaling epilogue, activation staging), see `bonsai-2-5-hip.md`.
2. **B2 decode gaps and fusions** (started): rocprof shows 933 launches and 3.9 ms (19%) idle per token; the
   gate+up pair launch took +1.8%; next merges (qkv+z with different row counts, alpha/beta, quantise kernels), see
   `bonsai-2-5-hip.md` last section.
3. **B3 decode attention K/V phases** (started): measured 141-283 GB/s at 32k (q4_0 268 us per call); coalesced K phase helps f16 only (+4.7%, default for f16); the V phase with 8 dims per thread gave q4_0 +6%, q8_0 +9% (32k); the removal study puts K at 57 us and V at 76 us of 157 (q4_0, 16k). Open: register query, DPP reductions.
4. **B4 native PTQ1_0**: last; only a 7% byte saving at stake.

Results go to `bonsai-2-5-hip.md` and a new ADR update when a change is built.

### Status of the Bonsai queue (end of the first pass)
- **B1** window kernel: instruction/latency-bound, not memory-bound (all global loads removed: no change); cheaper decode -8% kernel (+3.0% pp512, +3.7% MTP bench). Epilogue, two-step staging: no gain (reverted). Floor of ~66 us unexplained.
- **B2** decode launches: gate+up, qkv+z, k+v pair launches, plain decode 55.3 -> 57.1 tok/s (+3.1%). Open: q with k+v (three-way), alpha/beta f32 matvecs, the 257 quantise launches per token.
- **B3** decode attention at 32k: f16 coalesced K phase (+4.7% f16), V phase 8 dims per thread (q4_0 +6%, q8_0 +9%); K and V still at 124-165 GB/s for q4_0. Open: register query, DPP reductions.
- **B4** native PTQ1_0: closed, not worth two new kernels (ceiling ~+4-5%).

## Queue: everything else (later)

qwen4exp table-aware single-token expert kernels; MoE per-kernel GB/s table on HIP; CPU ceiling + thread/CCD sweep
and CCD-pinned pools; Vulkan ADR 0047 queue; wgpu only if revisited; doc fixes for the inconsistencies named above.
