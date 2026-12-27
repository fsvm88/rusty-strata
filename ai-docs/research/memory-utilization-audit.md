# Memory-utilisation audit of every path (updated)

Goal (user): for all paths, find what does not use the memory system fully and research what to do about
it. It started as a **desk audit**: two Haiku read-through agents collected the figures from the existing
docs, the Vulkan rows come from ADR 0047, and the Haiku citations were not re-checked line by line; treat a row as "what the
docs say" unless it carries a **Measured** note, which marks what was then measured here (host DRAM and PCIe,
the Bonsai HIP kernels, the qwen3moe expert kernels) and corrected the desk figures. Items still to measure are marked
*(unmeasured)*. Status of the work: see "Status of the Bonsai queue" and "Queue: everything else" at the end; the README
"Current state" has the one-paragraph summary.

## Ceilings (as the docs state them; they disagree)

- RX 9070 XT VRAM: 640 GB/s spec (256 bit at 20 Gb/s); a cold Vulkan matvec reaches 628 (98%); HIP docs also use 591
  (device copy) and ~600.
- PCIe to the card: 28.7-28.8 GB/s measured pinned read (`qwen4exp-speed-pass-2.md:114`); other docs say 26 or 28.4;
  `qwen4exp-fast-hip.md:9` said PCIe 5.0 (the card's port reports 32 GT/s x16 in sysfs) while the root port is 4.0, which is
  what limits it; **fixed**, the effective figure is 4.0 x16 at 28.7 GB/s measured (the 26 and 28.4 figures
  are older or derived).
- Host DRAM: `dmidecode` shows 4 DIMMs DDR4 at 3600 MT/s (Ryzen 9 5950X, two CCDs; dual channel, 57.6 GB/s
  theoretical); `ram-bandwidth.md:19` said "DDR5" (fixed). **Measured** with `scripts/membw.c` (read-only
  AVX2 sum over 256 MiB per thread, pages written first, threads pinned; `gcc -O3 -mavx2 -pthread scripts/membw.c`, then
  `./a.out <cpu list>`): **one thread 42 GB/s, two threads 51 GB/s (one CCD) or 51 (one per CCD), the ceiling about 50
  GB/s (87% of theoretical)**; 4 to 32 threads stay at 39-47 GB/s (SMT siblings and the second CCD add nothing). So the
  pins are reached by two threads, and the CPU engine's thread-count curve (decode peaks at 8 threads and falls to 32,
  `decisions/0022`) is DRAM-bound behaviour, not a per-CCD limit.

Model files for Bonsai runs: `/var/lib/strata/Strata-data/models/bonsai25/` (PQ2_0, Q2_0 and PTQ1_0, each `-mtp`); the Swift, Qwen3, Qwen3.5 and unsloth files are under `/var/lib/strata/Strata-data/models/` (not Bonsai).

## Gaps by path

### HIP, dense Bonsai (worked, status at the end)
- B1 Few-token int8 window kernel (MTP verify, 17408-row FFN): 67.7 us against 37 us ideal, ~55% of read bandwidth
  (345 GB/s of 591 in the isolated test). **Re-measured: not a memory problem.** Removing every global load
  leaves the time unchanged (87 -> 86 us); the kernel is instruction/latency-bound with a ~70 us floor, the same bytes
  stream in 45 us (`bonsai-2-5-hip.md`, last section). A cheaper 2-bit decode took 8% off the kernel (bit-exact).
- B2 Plain decode 500-560 GB/s (78-88%); the doc gives both figures for the same 13.3 ms/token and does not reconcile
  them (`:40`, `:80`). About 3.7 ms/token is dispatch gaps (~900 launches); Vulkan won +11% from barrier/fusion work.
- B3 Decode attention: "3x off the cache-read floor" (`:43`), "5-16x off the roofline" (older note, `:47`), "92% of
  the floor at 32k" (later note); the notes conflict. Separated by a removal study after this audit was written (`bonsai-2-5-hip.md`, B3 sections; q4_0 at 16k depth only): K about 57 us, V about 76 us of 157 us, neither near the bandwidth limit; other formats and depths *(unmeasured)*;
  Vulkan's V phase went 250 -> 590 GB/s from wider loads.
- B4 Native PTQ1_0 decodes 48.4-48.9 against 55.9 repacked although it reads 7% fewer bytes (`:94`): the trit decoder's
  arithmetic and uneven split over four threads. The repack is the default, so this only matters if the native layout
  is wanted (the fork's 58.8 on this file is reached by neither). Upper bound of the byte saving here is 7%, not the
  22% Vulkan sees (that is against a 2-bit repack).
  Measured at depth and through the server (`bonsai-2-5-hip.md`, last section).
  Re-measured after the other changes (`bonsai-2-5-hip.md`, 'B1 follow-up 2 and B4'): repacked 57.0-57.2, native 47.9
  tok/s, pp512 1,358-1,382 against 716-719 (native has no int8 prompt path). Closed, not built: a native decode kernel as fast as the
  repack's would gain 4-5% of decode and needs a new prompt kernel too.
- B5 Prefill int8 kernel ~88 of ~390 TOPS, delta rule 70 ms, host time 65 ms of a prefill (compute side, not
  bandwidth).

### HIP, qwen4exp (Swift)
- Device-resident experts read at 148 GB/s of 640 (`qwen4exp-fast-hip.md:41`). The table-aware single-token expert path
  that doc calls the largest lever (`:97-102`) **was already built and reverted** in `qwen4exp-speed-pass-2.md` (item 4:
  no gain, 17.77 vs 17.78 tok/s, text changed): not a lever; corrected. `k_matvec_bf16_exact` is 73.8% of device
  time from scattered 16-bit loads (`:23-26`).
- Host-resident experts sit at the PCIe ceiling (22.5-27.3 of 28.7 GB/s): only fewer bytes help
  (`ram-bandwidth.md`: expert skipping, activation sparsity; channel dropping 20% costs 0.018 KLD).
- About 2 ms of device idle between kernels (`upstream-speed-gap.md:541`).

### HIP, other MoE and new architectures
- qwen2moe, mixtral, deepseek2, gpt-oss: **no GB/s measured anywhere** (files absent); qwen3moe is measured below (its
  expert matvecs had been called launch-bound, 8 us average, `0019:813`); the stage-1 table's cost on the real Qwen3-30B file was measured (-0.03% decode, inside the noise; ADR 0021, 'Real file').
  deepseek4/41 offload: ~114 host round trips per token, slower than the CPU (`S24:68`).
- **Measured for qwen3moe** (Qwen3-30B-A3B Q4_K_M re-downloaded to `/data/rusty-strata-models/qwen3moe-30b/`, moved to `/var/lib/strata/Strata-data/models/qwen3moe-30b/` the same night,
  `strata bench --device hip --vram-budget-mib 12000`: 32 of 48 layers on the card, decode 27-31 tok/s, the CPU's 16
  layers are the larger share of a token; `rocprofv3 --kernel-trace`, 32 decode tokens; GB/s from the tensor shapes: 8
  experts of 768 x 2048 Q4_K = 7.08 MB per gate/up/down call, Q6_K down 10.3 MB, so **derived, not measured bytes**).
  Before: expert gate/up Q4_K (K 2048) 26.0 us = 272 GB/s; **expert down Q4_K (K 768) 69.2 us = 102 GB/s**; expert down
  Q6_K 43.2 us = 239 GB/s; dense Q4_K attention matvecs 13.5-17 us for 0.6-4.7 MB (launch-bound, 40-280 GB/s). The down
  projection's rows are 3 blocks long, so the one-row-per-workgroup kernel left most of its 128 threads idle and paid a
  shared-memory exchange and two barriers per 430 bytes. Fix: `native_mmvq_ids_narrow_kernel` (one warp per row, four rows per
  workgroup, bit-identical arithmetic, K-quants Q4_K/Q6_K with rows of at most BPI blocks, `STRATA_IDS_NARROW=0` opts out):
  gate/up 19.9 us (356 GB/s), down Q4_K 26.2 us (270), down Q6_K 30.1 us (342); expert kernel time over the 32 tokens 112.5 ->
  69.3 ms (-38%); real-file logits still equal the CPU engine's (worst relative 0e0). End to end about +2% (30.1 -> 30.8
  tok/s, four alternating runs, inside the bench's noise, because a third of the layers run on the CPU). Other quant kinds
  and other expert widths are not measured (the narrow path is restricted to Q4_K/Q6_K); qwen2moe, mixtral, deepseek and
  gpt-oss files are still absent.

### CPU engine
- Decode scales backwards with threads: Qwen3-30B Q4_K_M 13.5 tok/s on 8 threads, 10.3 on 32, 15.0 with CCD pinning
  (`decisions/0022:40-42`). With the measured ceiling (50 GB/s reached by 2 threads) this is DRAM contention, not a CCD
  limit. By my rough arithmetic a token moves about 1.9 GB (3.3B active parameters at about 4.5 bits), so the ceiling is
  about 26 tok/s against the measured 13.5-15: roughly 55% of the pins, the rest being kernel compute (4-11 GB/s per
  thread) and the attention/KV work, not measured per part.
- **Measured, CPU-only Qwen3-30B-A3B Q4_K_M** (`strata bench --model ... --threads N`, prompt 16, 24-48 tokens, 2-3
  reps): decode 12.0 / 13.9 / 12.1 / 12.0 tok/s at 4 / 8 / 12 / 16 threads (about 71 ms a token at 8). A token reads about
  1.86 GB (attention 0.51, routed experts 1.09, output head 0.255; derived from the tensor shapes), so 71 ms is **about 26
  GB/s effective, half the 50 GB/s ceiling**, and 4 threads already reach about 23 GB/s. Per-thread kernel rates from
  `vecdot_bench` on this file: Q4_K 11.5-12 GB/s, Q6_K 8.5 GB/s, so 8 threads could stream the weights in about 21 ms.
  `/usr/bin/time` at 8 threads: 695% CPU, user 71.5 s, **sys 17.1 s**, 473k voluntary and 255k involuntary context
  switches over about 190 token-forwards (roughly 2,400 sleeps per token, about 300 per thread = 5-6 rayon regions per layer
  over 48 layers); user time per token works out to about 5 GB/s per thread, half the kernel's own rate. `perf record`:
  56% of samples in the K-quant dot kernels (`simd::x86::k_block`/`dispatch`), the rest in rayon steal/yield/futex paths and
  kernel scheduling. Reading: the dot kernels are not the limit; each fork-join region wakes sleeping rayon workers and the
  work per region (0.1-0.25 ms) is too short to hide it. **Proposal (not built, needs the user's sign-off as a new
  component under the global rules):** a small persistent worker pool for the decode path that spins briefly before
  sleeping (or a layer-level task graph with fewer regions per layer: the q/k/v group, o projection, router, experts and
  shared parts are separate regions today), keeping the per-element summation order so outputs stay bit-identical
  (S11-R010). Ceiling if the regions cost nothing: about 26 tok/s instead of 14 for the CPU-only decode, less in the
  layer-split device runs (their CPU share is a third of the layers). Not measured: the share of each region type.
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

## Queue: Bonsai on HIP (started, in this order; the statuses below are the results)

1. **B1 window kernel** (started): found to be instruction-bound, decode shuffle made cheaper (-8%, bit-exact);
   next is the per-step instruction count (scaling epilogue, activation staging), see `bonsai-2-5-hip.md`.
2. **B2 decode gaps and fusions** (done): rocprof showed 933 launches and 3.9 ms (19%) idle per token; the pair
   launches (gate+up, qkv+z, k+v, alpha+beta) took plain decode 55.1 -> 57.3 tok/s; open: the q+k+v three-way launch and
   the quantise launches, see `bonsai-2-5-hip.md`.
3. **B3 decode attention K/V phases** (started): measured 141-283 GB/s at 32k (q4_0 268 us per call); coalesced K phase helps f16 only (+4.7%, default for f16); the V phase with 8 dims per thread gave q4_0 +6%, q8_0 +9% (32k); the removal study puts K at 57 us and V at 76 us of 157 (q4_0, 16k). Query from global memory in the per-cell K phase: +0.7% q4_0, +1.2% q8_0 (LDS not the limiter). Open: DPP reductions, the K loads/dequant.
4. **B4 native PTQ1_0**: closed (only a 7% byte saving at stake; ceiling about +4-5%).

Results go to `bonsai-2-5-hip.md` and a new ADR update when a change is built.

### Status of the Bonsai queue (end of the first pass)
- **B1** window kernel: instruction/latency-bound, not memory-bound (all global loads removed: no change); cheaper decode -8% kernel (+3.0% pp512, +3.7% MTP bench). Epilogue, two-step staging: no gain (reverted). Floor of ~66 us unexplained.
- **B2** decode launches: gate+up, qkv+z, k+v and alpha+beta pair launches, plain decode 55.1 -> 57.3 tok/s (+4.0%). Open: q with k+v (three-way), the 257 quantise launches per token.
- **B3** decode attention at 32k: f16 coalesced K phase (+4.7% f16), V phase 8 dims per thread (q4_0 +6%, q8_0 +9%); K and V still at 124-165 GB/s for q4_0. Query from global memory in the per-cell K phase: +0.7% q4_0, +1.2% q8_0 (LDS not the limiter). Open: DPP reductions, the K loads/dequant.
- **B4** native PTQ1_0: closed, not worth two new kernels (ceiling ~+4-5%).

- **Vulkan q4/int8 V phase** (ADR 0047 update): 8 dims per thread, q4 +2.0% (21k) / +3.2% (60k), int8 +2.3%.

### Bonsai "fix everything" pass (started, user request; scope set before any code)
Scope: (0) re-verify correctness at HEAD (the 11-28 kernel changes were not re-run against the real file: `qwen35_real_hip`, `bonsai_window_parity_hip`, Vulkan hand suite, greedy-text parity of the pair launches on Q2_0/PQ2_0/PTQ1_0); (1) measure the unmeasured (MTP chat through the server on HIP and Vulkan, PTQ1_0 through the server and at depth, pair-launch speed on Q2_0/PTQ1_0); (2) real defects, test first: Vulkan native PTQ1_0 prefill -12% (128-row GEMM tile), HIP MTP draft cache lost on session restore, `madvise(DONTNEED)` after upload, `Slot::decode` body copy; (3) cheap perf on an existing pattern: q+k+v three-way launch, then the 257 quantise launches per token.
(Superseded by "Final status of the Bonsai pass" below; every item named here was then worked or closed with numbers.) Was: needs the user first (multi-day or speculative): flash-decoding at depth (128k decode 5-16x off roofline), q4 attention on matrix cores / lane-per-cell, chunked WY delta rule, DPP reductions. Needs a person at the screen: desktop lag on the Vulkan compute queue.
Closed, not reopened (see the doc): 16-row tile weight layout, split-K/pipelining of the window kernel, window epilogue and two-step staging, native PTQ1_0 on HIP, staging overlap in the coop attention.
Results are appended below as they land.

**Step 0, baseline at HEAD `fc296c81` (Q2_0 file unless stated, 12288 MiB cap, one GPU job at a time):**
- `qwen35_real_hip` (exact mode): 64 of 64 layers, worst relative **0e0**, top-1 mismatches 0. `bonsai_window_parity_hip`: worst 6.6e-3 over 21 histories (40..3001), 0 top-1 flips.
- Fast mode (new `STRATA_REAL_FAST=1` in `qwen35_real_hip`; PQ2_0/PTQ1_0 have no exact kernel and only run this way), 5 tokens, HIP against the CPU engine, with all four pair launches on: Q2_0 worst 7.7e-3, PQ2_0 9.1e-3, PTQ1_0 7.0e-3 of the largest logit, top-1 0 mismatches each. This is the first parity run of the pair launches on all three packings (before it the evidence was greedy text on three prompts, by hand). Five tokens only.
- Vulkan hand suite (`bonsai_real`, 27 tests): 26 passed, 1 failed for a test-input reason, not an engine one: `the_mtp_acceptance_on_real_text` cut 12 prompts from only 8 `ai-docs/*.md` files and `glossary.md` (2,586 chars) is shorter than its slice start (4,000), so the prompt was empty (`VkError("no tokens")`). The test now skips empty slices; MTP acceptance **552 of 900 (61.3%)** over the 10 prompts left, in line with the earlier 62%.

**Step 1, measurements through `strata serve` (f16 KV, greedy, 300 tokens, MTP on, warmed; one server at a time; client in the session scratchpad, `chat.py`):**

| engine / file | code answer | prose answer | TTFT (66-token prompt) |
|---|---|---|---|
| HIP Q2_0 | 71.0 tok/s | 64.2 | 0.19-0.24 s |
| HIP PTQ1_0 | 68.3-69.7 | 60.4-60.7 | 0.19-0.23 s |
| Vulkan Q2_0 | 84.3-85.7 | 72.1-73.9 | 0.18-0.23 s |
| Vulkan PTQ1_0 | 91.2-92.1 | 81.2-83.5 | 0.19-0.25 s |

At a 15.8k-token prompt (PTQ1_0, context 32768): HIP TTFT 14.3-15.0 s (about 1,100 tok/s), decode 66.2 code / 59.3 prose; Vulkan TTFT 14.1 s, decode 63.8-67.6 / 64.2. At 4.3k tokens: HIP 76-77 / 61.5, Vulkan 105 / 82, TTFT 4.3 and 3.9 s. The draft counters are non-zero on both engines (`draft_proposed=408 draft_accepted=163` on HIP, 426/156 on Vulkan), so the HIP `proposed 0 / lookup` fix holds. Vulkan is faster than HIP in an MTP chat at every depth up to 4k and level at 16k.

Pair launches, interleaved (`strata bench --device hip`, MTP off, 512 + 128 tokens, 2 pairs each): Q2_0 54.2 / 54.7 tok/s with them against 52.3 / 52.2 without (+4.6%), PTQ1_0 56.9 / 57.0 against 54.7 / 54.6 (+4.2%).

**Finding while measuring (not a measurement artefact): in a multi-turn chat the device engines reuse no prefix.** A 3-turn chat (4.3k-token first turn) logs `reused_tokens=0` on turns 2 and 3 on both engines, and TTFT stays 5.4-6.5 s: every turn re-reads the whole history. Cause: the device path saves a session only at the prompt end (which includes the generation prompt, so it is not a prefix of the next turn's prompt) and at the end of the reply (the template re-renders the reply, so it is not a prefix either); the CPU engine has the turn-marker schedule (S10-R008/R011) that the device path lacks. Separately, after any restore both device engines `reset()` the MTP head (`install_state`), so the head loses its cells for the restored positions. Both go on the defect list below.

Desktop lag with Vulkan on the compute queue: **closed as measured** (ADR 0047, the two corrections at its end). Queue latency is sub-millisecond; in the last eight repeated runs the compositor stayed at the monitor's full refresh (143-145 FPS on a 144 Hz panel) during a streamed answer on Vulkan and HIP alike, and earlier runs of the day showed drops (30-135 FPS) that were not explained; the graphics queue drops frames (20-124 FPS); prefill never matters; a low queue priority and decode pacing change nothing. No engine change follows.

**Scope corrections after reading ADR 0047:** two items of the defect list were already done and were stale in the journal: the Vulkan native PTQ1_0 prefill penalty (128-row GEMM tile: PTQ1_0 1,264 -> 1,478 tok/s, penalty against the repacked form about 5%, not 12%) and `madvise(DONTNEED)` of the mapped file after upload (idle RSS 5.69 GB -> 236 MB). Neither is reopened. "Draft cache lost on restore" is demoted: acceptance after a restore equals the cold run's at 4.3k tokens (S19-R118 status). Defect 1 of the pass is the device-chat prefix reuse (S19-R118/R119, built, CI exit 0 at 322 s).

**Closed in the Bonsai pass:**
- **HIP decode at a 32k context, newly measured** (`strata bench --device hip --context 33000 --prompt-tokens 32640 --gen 64`, PQ2_0, MTP off, one run each): f16 **42.3**, int8 **48.3**, q4_0 **50.4** tok/s against 54.7 at depth 0 (plain decode; the K phase and the q4/int8 caches were the unmeasured items). The f16 cache loses 23% at 32k and q4_0 8%, so the remaining depth cost is the attention's read of the cache (the open DPP/K-load work, not started).
- **q+k+v three-way launch: built after all** (same day, later; `bonsai-2-5-hip.md` "q, k and v as one launch"): the kernel body became a `__device__` function shared by the single, pair and triple kernels, so the hot kernel gained no parameters; PQ2_0 +1.0%, Q2_0 +0.6% plain decode, bit-identical, `STRATA_BONSAI_TRIPLE=0` opts out. The earlier "at most 0.4%" estimate was low.
- **The 257 quantise launches per token: nothing cheap left.** They are the fused norm/residual + Hadamard + Q8_1 kernels (`add_rmsnorm_hadamard_q8` 127, `silu_hadamard_q8` 64, `hadamard_q8` 64), each already one launch doing real work; removing the gap would mean fusing the transform into the matrix-vector kernel's prologue or epilogue (a cross-row Hadamard in a kernel that reads weights), a new kernel design, not a merge.
- **`Slot::decode` body copy: left.** A restore of a 443 MB Vulkan session takes 0.3 s (727 MB on HIP 0.55 s), measured in the S19-R118 status; the copy is not the bottleneck there.
- **Vulkan PTQ1_0 prefill -12%** and **`madvise` after upload**: already done (see the scope corrections above).

**Update (same day, later): the "needs the user" items were then worked.** HIP decode attention: the workgroup count (128 instead of 512) and DPP group reductions in the f16 coalesced K phase (+6% f16 at 32k, +1.5-2.6% from the workgroup count at 32k, +4-7% in an MTP chat at 16k; the packed-format variants measured negative, `bonsai-2-5-hip.md`). Vulkan decode attention: the split size is flat (256 / 512 / 1024 / 2048 cells at 21k: f16 52.5 / 52.1 / 52.6 / 48.7, q4 56.6 / 56.4 / 55.2 / 52.4 tok/s), so the q4 attention is not limited by the number of workgroups, as the ADR 0047 analysis (instruction-bound) said; a butterfly reduce-scatter of the six per-cell subgroup sums would take about 36 operations to about 32, and a lane-per-cell form moves the work to LDS reads, so neither was built. Draft acceptance after a restore, measured at 15.8k with 700-token answers: equal to the cold run (S19-R118 status).

**Ceilings of the open items (arithmetic from the measurements above, not new runs):** HIP f16 at 32k reads 2 GB of cache per token; at the 510 GB/s the decode attention already reaches that is 4 ms of the 5.3 ms the depth costs (23.6 ms per token against 18.3 at depth 0), so the remaining headroom there is about 1 ms, **at most +5%**. q4_0 at 32k costs 1.6 ms for 0.56 GB (ideal about 1 ms): **under +3%**. The WY delta rule can save at most the 18 of 245 ms per Vulkan prefill chunk (**<= 7%**, and only if the chunked form costs nothing). Flash-decoding matters from about 64k up (128k decode 5-16x off the roofline) and is a new kernel, multi-day. So none of them is a defect; each is an optimisation with a small bounded return, which is why they were not started under "fix everything".

**Final status of the Bonsai pass:**
- **Done, beyond the first list:** the q+k+v triple launch; HIP prefill +9.9% from bit-identical kernel changes (delta-rule LDS bank conflicts, DPP pair sums, wave-per-head gated norm) and a further +3.3% from four blocks per head (`STRATA_GDN_ROW_SPLIT`); HIP decode attention (128 workgroups, DPP in the f16 K phase); device-chat prefix reuse (S19-R118/R119); the Vulkan queue-latency probe. All numbers are in `bonsai-2-5-hip.md`, the S19 status block and ADR 0047.
- **Chunked (WY) delta rule: built, correct, measured 24% SLOWER, removed on 2026-12-27** (was `STRATA_GDN_CHUNK=1`; `bonsai-2-5-hip.md` "The chunked delta rule"): matches the sequential kernel to under 1e-5 over partial and whole chunks, but is LDS-bandwidth-bound (1,595 us a call at C = 16 against about 500 for the sequential kernel; pp2048 1,210 against 1,603 tok/s).
- **"Flash-decoding at depth": already what the kernel is.** `k_attn_dec_part` is a split-KV flash-decoding kernel with a merge; what is left at depth is bandwidth efficiency. Measured now, q4_0 decode at 8k / 16k / 32k / 64k / 128k reads 54.9 / 53.7 / 51.3 / 46.4 / 39.0 tok/s against 54.7 at depth 0, so the cache costs 3.2 ms a token at 64k and 7.3 ms at 128k against about 1.75 and 3.5 ms at 600 GB/s: at most +8% at 64k and +17% at 128k, from a kernel whose K and V phases were already analysed as instruction-bound for the packed formats (`bonsai-2-5-hip.md`, B3). No new kernel was started for that headroom.
- **Vulkan q4 K phase: built** (butterfly reduce-scatter of the six per-cell sums for the scaled caches; q4 +1.2%, int8 +0.4% at 21k, f16 unchanged; 27 of 27 real-file tests pass; ADR 0047, end). The removal study put the ceiling at +1.6%.
- **Vulkan q4 attention, the DPP/lane-per-cell ideas:** measured flat or negative (above, and the packed-format K-coop variants in `bonsai-2-5-hip.md`).
- **HIP decode attention at depth, last probes:** unrolling the packed K phase's per-cell load loop by 8 (loads batched) changed nothing (q4_0 50.2 against 50.4-51.3, int8 48.1 against 48.6: the compiler already overlaps them) and was reverted; the kernel runs 132 workgroups at 168 VGPRs, 90 us a call at 16k (7.7% of a token), so even reaching 500 GB/s would be about +4% at 16k.
- **Not measured:** long-context quality. (The desktop under load is now measured as frame rate, not only as queue latency; HIP prompt reading was measured at 512 / 2k / 8k / 32k tokens; the Vulkan prefill and depth figures were re-run.)

**Scope of "Bonsai" in this pass (stated explicitly):** the user's request was "Fix everything Bonsai first then", so the work on other architectures comes after it by their own ordering. Left for that later work, not Bonsai: the spinning worker pool for the CPU half of the Qwen3-30B-A3B token (a new subsystem; the project rule in `CLAUDE.md` and the proposal above require the user's sign-off before any code) and the MoE per-kernel GB/s tables for mixtral, deepseek, gpt-oss and qwen2moe (model files absent). Nothing in them touches a Bonsai file or code path.

**CPU pinning and thread sweep on CPU-only Qwen3-30B-A3B decode (`strata bench --device cpu`, Q4_K_M, 64-token prompt, 48 generated, two reps, warm page cache; Ryzen 9 5950X: two 8-core CCDs, 32 threads):** `ccd` (8 threads, one per core of one CCD, the default) **14.6 tok/s**; `ccd` at 6 / 4 / 2 threads 13.9 / 12.9 / 8.4; `ccd-smt` (16 threads) 12.7; `none` at 16 threads 12.0 and at 32 threads 10.2 (the first `ccd` run of a session reads about 10 while the page cache fills; the repeat is 14.6). So **the default is the best setting and no pinning mode is a free win**: more threads, SMT and a second CCD all make decode slower, and 4 threads already reach 89% of the 8-thread rate. That shape (flat past 4 threads, worse with more workers) is what a fork-join cost per region predicts (every extra worker is one more to wake, 5-6 regions a layer) and not what a bandwidth or placement limit predicts; at 14.6 tok/s the token reads about 27 GB/s effective, the 55% of the DRAM ceiling noted above. This closes the "CCD-pinned CPU thread pools" item and leaves the spinning-pool proposal as the only lever for the CPU half; it is not built and needs the user's sign-off.

**The spinning-pool proposal, tested before building (user approved building it; the measurements below changed the premise):** (1) rayon-core 1.13.0 patched in a scratch copy so the spin budget before a worker sleeps reads from an env var (32 rounds of `yield_now` by default; `[patch.crates-io]` through `--config`, repository untouched): CPU-only Qwen3-30B-A3B decode **14.6 tok/s at 32 rounds, 14.98-15.04 at 320, 15.06-15.13 at 3,200 and 32,000: +3%**, flat from 320 up, so the wake-ups cost about 3%. (2) A micro-benchmark of one rayon region over 192 chunks with no work, 8 threads: **11-12 us per region back to back** (fork-join latency), and with a 30 us serial gap before it 18.7 us at the default spin against 11.0 us with the long spin: the wake-up penalty is at most about 8 us a region. (3) A token has about 270 regions (5-6 per layer, 48 layers): rayon's whole region overhead is about 3 ms of fork-join plus at most 2 ms of wake-ups out of about 68 ms a token, so **even a perfect pool is worth about +7% (15.0 -> about 16), not the 26 tok/s ceiling in the proposal above**, which assumed the regions' cost was most of the missing time. (4) Two CCDs do not help: one thread per core on both CCDs (`taskset -c 0-15`) reads 12.0-13.0 tok/s against 14.6 on one CCD, also with the long spin (12.8-13.4 against 15.1-15.3), so the loss is not a per-CCD memory-link limit and not wake-up latency; cross-CCD sharing of each region's output vector is the likely cost, not isolated. (5) `perf` with the long spin: the K-quant dot kernels are about 53% of samples, the rest is rayon stealing, `sched_yield` and kernel scheduling (workers busy-waiting). **What is left is the kernels' own rate (about 3.7 GB/s a thread against 11.5 GB/s L2-resident in `vecdot_bench`) and the serial parts between regions, neither measured here.** Status: the pool is NOT built; the premise that justified it (a ceiling of 26 tok/s) does not hold, the +3% is available only through a vendored, patched rayon-core, and a custom pool is bounded at +7% for a new unsafe component and a migration of 12 files. **Decision (user): leave the pool out; neither the patched rayon-core nor a custom pool is built.**

## Queue: everything else (later)

- Done: the CPU DRAM ceiling and thread sweep (50 GB/s, two threads reach it); the doc fixes for the DDR5 / PCIe 5.0
  statements and the stale qwen4exp lever; the qwen3moe expert-kernel table and the narrow-row fix; the Vulkan packed V phase.
- Still open: MoE per-kernel GB/s tables for mixtral, deepseek, gpt-oss and qwen2moe (files absent; the user stopped a
  gpt-oss-20b download, so fetch only on request); (CCD-pinned CPU thread pools: swept, the default is best, see above); the Vulkan q4 K phase (instruction-bound,
  needs matrix cores or a lane-per-cell rewrite); wgpu only if revisited; the Bonsai ideas listed in the status above; the
  CPU half of the Qwen3-30B-A3B token (about 55% of the DRAM ceiling).
