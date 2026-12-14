# qwen4exp speed pass 2 (started, run)

Goal (user): make qwen4exp faster on this machine. One item at a time: implement, A/B benchmark against
the baseline, keep it only if it measurably helps, then record the decision (ADR or a section here) and commit.
Qwen3 (`qwen3moe`, Qwen3-4B) comes after this pass. Status: **done for now; five changes kept (ADR 0043), decode on the IQ3_S daily placement 17.5 -> 22.0 tok/s (+26%), text identical.** The sections below are in the order they were run; the item-1/item-4 notes and the "PCIe-bound" reading were superseded by the profile-guided work in "Kept changes".

## Baseline (measured, commit `b7961f5`)

Swift 1.5 GSQ-RCO IQ3_S (the daily-driver pack), `--device hip`, 48/48 layers, context 8192, 16 threads,
`--cpu-set none`, `device.vram_budget_mib=4096`, `device.expert_cache_mib=8192`, pack profile (`iq3s-profile.bin`),
`device.expert_adapt_every=128`, `STRATA_PLE_STREAM=1`, `STRATA_PLE_CACHE_MIB=1024`, host expert cache at its
defaults (65/85%). Harness: `scripts/qwen4-bench.sh` (one fresh server per KV format, two warmups 128/128 and 512/64,
then `strata bench --url` 128/128 x 6 reps and 512/64 x 3 reps). The 12 GB test cap applies (see the vram-cap note).

| KV | decode 128/128 | decode 512/64 | prefill 128/128 | prefill 512/64 |
| --- | ---: | ---: | ---: | ---: |
| Q8 (`int8`) | 16.5 (15.6-19.3) | 14.4 (10.0-16.1) | 48.2 | 63.6 |
| Q4 (`q4_0`) | 16.2 (12.7-20.5) | 12.5 (10.5-17.7) | 51.9 | 51.1 |

Median (min-max). One run each, one machine. These are **lower than the 20-21 tok/s warm numbers** in the Q4d/Q7
tables because every server start begins with a cold host expert cache and the bench's prompts are not cached after
rep 1; the spread (up to about +-25%) is larger than the few-percent gains some items below can offer. **Method rule
for this pass:** a candidate is compared to a saved baseline binary in interleaved runs on the same machine state, with
more reps and a warm pass, and a gain below the observed spread is "not shown", not "shown".

## Candidate items, in the agreed order

1. **Share the Q8_1 activation quantisation between gate and up** (`mmvq_ids`; the pair quantises the same activation
   twice). Docs estimate a few percent. Smallest change; do first.
2. **Domain-trained expert profile plus the adaptive pass** (hit rate 0.73 on the mixed profile). No code; needs real
   agent/coding traffic to train on.
3. **Re-measure MTP with the fast kernels** (0.23x plain on the exact path). Measurement only.
4. **Table-aware `mmvq_ids` for single-token decode** (`mat.rs` `matvec_rows_impl`: the fast ids scratch exists only for
   matrices with no pointer table, so decode on a per-expert placement runs the exact kernels; prefill already has the
   table-aware `strata_hip_mmvq_grouped`). Documented as the largest remaining lever. Needs a kernel change in
   `hip/native_mmvq.cu` / `iq_kernels.cu` and should be preceded by timing the expert launches to confirm the share.
5. **A smarter host-cache prefetch for IQ3_S** (the last-routing prediction measured as a wash; a layer-ahead or
   frequency-based set is untested; IQ3_S's 39.8 GiB cold set misses a lot, 118,227 misses in the Q7/Q8 sweep).

## Profiler status (updated): `rocprofv3` works again

The blocker below was cleared by the `rocprofiler-sdk` 10.1-2 -> 10.1-3 update (`rocprofv3 --kernel-trace --stats -- /bin/true` exits 0). Baseline kernel profile, `b7961f5`, IQ3_S, KV Q8, warmup + 3x 128/128 (all phases): `k_matvec_bf16_fast_u4` 19.4%, `k_matvec_q8k_exact` 18.0%, `k_matvec_q80act_exact` 11.1% (**the exact kernels are 29%: item 4 confirmed**), `native_q6_k_mmvq` 8.5%, `k_quantize_q8_0` 5.7%, `k_attention` 3.9%, `mmvq_grouped` (prefill) about 8%. `mmvq_ids` does not appear: decode never takes it on a per-expert placement.

## Item 1 result: not shown, reverted

As written (share the quantisation in `mmvq_ids`) it targets a path decode does not run. The real redundancy is in `moe4` (`model4.rs`): the expert input is re-quantised for every expert and the shared expert because the gate's inner activation reuses the one Q8_0 scratch. A second scratch removes 7 of about 18 quantise launches per layer; output text identical. A/B, interleaved, 2 rounds x 6 reps, 128/128 KV Q8: base 17.85 / 17.79, change 17.97 / 17.87 tok/s decode (+0.5%, far inside the +-10% spread). Not kept.

## Item 4 result: the exact kernels are not the limit, reverted

First correction: qwen4exp decode does **not** run `moe4` (`moe4` is the one-token path, used only past the indexer window; the item-1 edit touched it, which is why it changed nothing at short context). It runs the chunk path in `model4.rs` (~2470): `matvec_slots` for gate/up and `matvec_rows_pre` for down, one launch per matrix for all `used` experts, on tabled matrices, so the launches are `k_matvec_q8k_exact` (gate/up, 2 per layer-token, 96 us) and `k_matvec_q80act_exact` (down, 119 us).

Tried: a pointer-table argument for `native_mmvq_ids_kernel` and `iq_mmvq_ids`'s `mmvq_ids_kernel` (FFI, `Hip::mmvq_ids_table`, an `ids` scratch on tabled matrices), so tabled decode takes the coalesced native kernel. It ran and was visible in the profile (`mmvq_ids_kernel<18>` 93.6 us, `<22>` 73.3 us, native Q4_0-family `<20>` 152 us per call) but total kernel time stayed 26.2 s and decode was 17.77 vs 17.78 tok/s (base vs change, 2 interleaved rounds x 6 reps, KV Q8): no gain, and the text changed (Q8_1 activation instead of Q8_K/Q8_0). The grouped prompt kernel at n=1 was worse (14.8 tok/s). All reverted.

Reading (not measured directly): with the host expert cache on, most expert bytes are read from pinned host memory over PCIe (hit rate in the server log: about 80% host-cache hits, and the VRAM tier is 8 GiB of a 40 GiB set), so kernel efficiency is not what bounds decode; expert residency and PCIe bytes per token are. Per-kernel decode time is about 47 of 56 ms per token, so the GPU is busy, but busy waiting on remote reads.

## Item 3 result: MTP is still a loss, kept off

Same binary and settings as the baseline (IQ3_S, KV Q8, 8k), one server per mode, 1 warmup + 4 reps of 128/128 over HTTP: plain 17.40 tok/s (15.42-19.59); `--lookup-draft 3` 11.31 (10.59-15.02; the bench prompts do not repeat, so it never accepts and pays the verify window); `--mtp mtp-q2_0.gguf --lookup-draft 3` **5.26** (4.72-5.62), TTFT 12.4 s. So 0.30x plain with the fast kernels (was 0.23x on the exact path): still no speed path. No code change.

## Items 2 and 5, and what is left

Sensitivity of decode to the device expert tier (same binary, IQ3_S, KV Q8, 8k, one server each, 128/128): `device.expert_cache_mib=8192` (baseline) 17.7-17.8 tok/s; `4096` **15.5** (12.6-17.3). So about 0.6 tok/s per GiB of VRAM tier around this point (-13% for halving it). The decode kernels read expert bytes at about 45-57 GB/s (gate 4.2 MB in 73-94 us, down 7.4 MB in 152 us), i.e. PCIe-class: the host-resident experts are what bounds decode, not kernel efficiency.

- **Host cache off** (`STRATA_HOST_EXPERT_CACHE=0`, pinned path) on IQ3_S: not viable here. The load pinned the 39.8 GiB set, left 0 free / 12 GB available of 62 GB, and had not finished after more than 10 minutes; killed. (The 20-22 tok/s pinned path in the Q-tables is IQ2_XS.)
- **Item 2 (domain-trained profile)**: needs routing counts from the user's real agent/coding traffic; none is available to train on. Not done. The adaptive pass cannot substitute: it was disabled while the host cache was on when this was written; ADR 0043 item 7 later built it (guards removed), see "Not built" below, now superseded.
- **Item 5 (smarter prefetch)**: not attempted. The previous pass showed the last-routing prediction stages zero cold experts, and the server log of this pass shows about 82-90% host-cache hits after the first request (29.8k misses in request 1, then +2.0k and +0.8k), so the SSD tier is already warm in steady state and a prefetch has little left to remove. Not measured beyond that.
- **[Superseded: built as ADR 0043 item 7]** Was: enabling the adaptive VRAM tier under the host cache (the swap pass has no pinned home to copy from; it would need the host LRU slot as its source). On IQ2_XS before the host cache the adaptive pass raised the hit rate 0.73 -> 0.80 and decode 23.4 -> 26.1; applying the 0.6 tok/s per GiB slope above, a comparable gain here is roughly +3-5%. Needs an ADR-sized change in `expert_place` plus the host cache; not started.
- **Biggest lever, a user decision**: the 12 GB VRAM test cap. By the slope, each extra GiB of expert tier is about +0.6 tok/s (about +3.4%).

Net result of the pass so far: no engine change kept; every measured candidate was within +-0.5% of the baseline median or worse (items 1, 3, 4).

## Kept changes (ADR 0043)

After the advisor review of the first pass (the GPU was idle about 40% of the profiled window), two changes were kept; both are bit-identical (same greedy text) and the full A/B is in ADR 0043: the **shared expert now runs while the routed ids come back** (pinned read-back + event, host cache on, one token), and a **one-wave-per-row BF16 matvec for rows up to 1024 inputs** (`hc` up 47.3 -> 21.5 us in a microbenchmark). Interleaved A/B on IQ3_S KV Q8: base 16.91 / 17.63, overlap 18.31 / 18.01, overlap + BF16 18.56 / 18.39 tok/s. The earlier "PCIe-bound, nothing left" reading above was too strong: the kernels read at PCIe-like rates for host-resident experts, but a large part of the wall time was launch gaps and the per-layer sync.

**Final interleaved A/B (3 rounds x 6 reps, one server per run, IQ3_S, KV Q8, 8k, 128/128 over HTTP, base = `2e2dcd3`):** base 17.26 / 17.41 / 17.76 tok/s median, final 21.65 / 22.11 / 22.33; the 200-token greedy text is identical in all six runs. Steps, in order: shared-expert overlap with the id read-back (+5%), one-wave BF16 short rows (+2%), host `dt`/`ssm_a` (+9%), device gate scalars (+6.5%), batched WILLNEED for host-cache misses (+5.7%; measured as 21.0 -> 22.2). The profile after the last step: GPU busy 59% of a decode window under the tracer, the exact expert kernels (about 35% of kernel time, 45 GB/s per expert launch) and about 2,300 launches per token remain.

**Long context (added after review, same day):** every figure above is at about 300 tokens of context, i.e. the chunk path. Past the indexer window (2,051 cells on this pack) decode used the older one-token path (10.6 tok/s at 4096, no gain from the changes above); ADR 0043 item 6 moved single-token decode onto the chunk step with an on-device sparse selection: 4096-context decode 10.9-11.5 -> 14.8-15.3 tok/s (+34%). Correction to earlier notes: `moe4` *is* the qwen4exp one-token FFN (same file as `Linear4`/`Hc4`), so the item-1 "not shown" measurement was of a path the short-context benchmark never ran.

**Not done / open (ranked by expected value):** (1) expert residency: about 0.6 tok/s per GiB of device expert tier, so the 12 GB cap is the biggest lever (the adaptive tier under the host cache is built, ADR 0043 item 7); (2) launch count: about 740 quantise launches per token (`quantize_q8_0` 438, `native_quantize_q8_1` 301) could share quantisations between matrices that read one activation; (3) staging the misses on parallel threads; (4) the `hc` down BF16 rows (2 per layer, 330 GB/s) and the indexer projections.

## Launch-count fusions (user request): not shown, reverted

Profile of a GDN layer on the final binary: 58 launches, 686 us busy in a 899 us span (24% in launch gaps), 256 us of that busy time the three exact expert launches. Built five bit-identical fusions that remove 5-6 launches per layer: `silu_mul` + `quantize_q8_0` (shared and routed experts), `silu_scale` + `quantize_q8_0` (the `hc` up input), and the delta-net q/k L2 norms + q scale in one launch (q and k heads are contiguous). Same 200-token text. A/B, 3 rounds x 6 reps, IQ3_S KV Q8: adaptive build 22.21 / 22.77 / 22.77, with fusions 22.47 / 22.68 / 22.94 tok/s (+0.5%, inside the run-to-run noise). Reverted. Reading: at about 5 us per removed launch the expected gain was 2-3%, and none is visible, so the remaining time is the expert reads and the per-layer synchronisation, not launch overhead. Fusing more small kernels is unlikely to pay; sharing the `native_quantize_q8_1` work (301 launches per token) was not built: it would remove about 2 launches per layer, fewer than the 5-6 whose removal measured +0.5%, so its expected gain is below the noise floor.

## Attention score split and KV append (after the stop-hook review)

Two more hot spots from the profile were checked by building them. (1) `k_kv_append` (125-150 us per attention layer, one thread per KV head packing a 256-value int8/q4 row): a warp-per-row pack kept the bytes identical and gave +5.3% (kept, ADR 0043 item 10). (2) `k_attention` at long context: phase 1 (the per-cell scores) spread over `ceil(n_pos/256)` blocks per head (`k_attn_scores`, bit-identical) measured 13.2 / 12.5 vs 13.8 / 13.1 tok/s at a 4096 context (no gain, reverted). The 945 us per call in the long-context profile averaged prefill rows (dense attention over thousands of cells) with decode, so it overstated the decode cost; the sparse decode attention is not a bottleneck.

## Item 2, measured on a proxy for coding traffic

No real agent traffic exists to train on, so a coding-domain profile was trained from this repo's own source: 40 files of `strata-engine`, `strata-gguf` and `strata-config` (2-7k characters each, prompt "review this Rust file", 48 tokens generated), starting from `iq3s-profile.bin` with the adaptive pass on, saved with `device.expert_profile_save` (189,676 bytes, 15 min). Held-out test: 14 files of `strata-hip` and `strata-server`, fresh server per run, 2 rounds, same bench settings. Total wall time for the 14 prompts (672 generated tokens): original profile 366.9 / 382.8 s, coding profile 429.5 / 404.0 s, i.e. no gain and probably 5-10% slower. Both runs start with a cold host cache and are dominated by prefill of 2-3k-token prompts, so the profile (which only decides the 8 GiB device tier at load, and the adaptive pass then re-learns it) is a minor term. Conclusion: a domain profile from code prompts does not help over the pack profile; real traffic could differ, but there is no evidence for it. Not kept.

## Paired in-server method and what it found (user direction: investigate sub-noise gains)

Fresh-server A/B runs resolve about +-1%, so every +0.5% step looked like noise. A **paired in-server** measurement (one running server; a file-toggled switch flipped between 2-repetition benches; conditions rotated per cycle; 16-20 cycles; paired differences with standard errors of 0.3-0.8%) resolves 1% and judges stacks. Kept (ADR 0043 items 11-14): unused Q8_0 quantises skipped +7.5% +- 0.7%; fused silu+quantise, L2+scale, shared Q8_1 +1.0% +- 0.3-0.6%; hc_combine into hc_norm plus a shared Q8_K row +1.2% +- 0.3%; split-KV attention stride, wave `silu_mul_quant` and the silu epilogue on the hc down matvec +1.1% +- 0.3% (and +0.7% +- 0.7% for the stride). Measured and dropped: `combine_pairs` fused with the shared expert's gated add -0.02% +- 0.60%. Short-context decode in the warm paired runs went from about 28.8 to about 32.4 tok/s across these steps. After them a GDN layer is 40 launches with about 3.6 us of GPU idle between every dependent pair (142 us of a 707 us layer under the tracer); further gains need fewer launches (counting kernel into the router, shared-expert silu into the Q8_1 quantise, the exact expert gate/up as one launch) or a lower per-launch gap (HIP graphs).

## HIP graphs and the route-count fold, measured

- **HIP graphs**: a microbenchmark of 40 dependent tiny kernels (one decode layer's launch count, gfx1201): plain stream launches 117.9 us (2.95 us per kernel), the same kernels as one instantiated graph 102.9 us (2.57 us per kernel), and capture + instantiate + launch each time 369 us per segment. A graph would shave about 0.4 us per dependent kernel (roughly 2% of a layer at best), and the arguments change every token (position, cache cells), so a per-token capture costs far more than it saves. Not worth building; the per-launch GPU idle (about 2.6-3 us) is the dispatch latency itself.
- **Route counting inside the router kernel** (one launch less per layer when the adaptive tier counts): paired +0.02% +- 0.43%, ids and counts identical (same swap counts). Reverted.
- **Shared-expert silu into its Q8_1 quantise**: not built: that chain runs while the host waits for the routed ids (the overlap of ADR 0043 item 1), so removing launches from it does not shorten the layer.

- **Parallel host-cache miss staging** (open item 3; the gate/up/down `ensure_host` calls on three scoped threads, flag-gated, 14 paired cycles, after the reboot): -11.0% +- 6.0% against a null (second baseline) of +4.0% +- 7.7%. The run was disturbed (SE 6-8% instead of the usual 0.3-0.8%; the card showed 16.2 GB used, the desktop was sharing it), so the size is unreliable, but the sign is not in favour: the three copies read one mmap'd file and one memory bus, so threads add contention and spawn cost, not bandwidth. Not kept; reverted. A cleaner re-run would need the desktop idle.

## Expert kernels and the in-budget split, measured by arithmetic on the profile

- A layer's routed gate+up for 10 experts is 10 x 2 x (2560 x 640 weights, IQ2_S-class 2.56 bit) = about 10.5 MB; the decode profile's `k_matvec_q8k_exact_pair` averages 221 us per call: 47 GB/s, the PCIe-read rate (45-57 GB/s per launch, a blend with device-resident reads; the host path itself is capped at 28.8 GB/s, see the host-read ceiling note), not VRAM speed (which would be about 18 us). 8 GiB of a 49,988 MiB expert set is on the device (about 16%), so most expert bytes cross the bus. The earlier item-4 experiment (a coalesced native kernel: kernel total and decode unchanged) is the direct evidence that kernel efficiency is not the limit.
- Dense side: 3,531 MiB dense + 510 MiB output head = about 4,041 MiB against `vram_budget_mib=4096`, all 48 layers on the device; no slack to hand to the expert tier. The 27.8 GiB of PLE tensors are streamed. So the budget split is already tight; no rebalancing inside the 4096 + 8192 MiB is left.
- The knob pair is not the whole footprint: the card read 16.2 GB used during benches (desktop about 1.4 GB), i.e. about 14.8 GB for the server.

- **PLE row cache 0 vs 1024 MiB** (`STRATA_PLE_CACHE_MIB`, host RAM, not VRAM; the bench scripts set 1024, the measured default is 0), current binary, IQ3_S, KV Q8, 8k, 128/128 x6, 4 interleaved fresh-server rounds: decode 25.60 / 27.31 / 27.81 / 26.87 (mean 26.90) at 0 vs 25.66 / 25.65 / 26.97 / 27.65 (26.48) at 1024; prefill 88.7 vs 88.2. No difference beyond the round-to-round spread (about +-5%); 0 saves 1 GiB of host RAM. Not changed in the scripts; either value is fine.

- **Host-read ceiling, measured directly:** the GPU's own port reports 32 GT/s x16, but the upstream bridge under the CPU's root port (`0000:07:00.0`, a Ryzen 9 5950X, PCIe 4.0) runs at 16 GT/s x16, so the path to host memory is PCIe 4.0 x16 (about 90% of its ~31.5 GB/s raw); a read-only kernel over pinned host memory tops out at **28.8 GB/s** for 256 to 16,384 blocks, and a pinned `hipMemcpyAsync` host-to-device copy gives 28.7 GB/s. With about 84% of expert bytes read from host memory (8 GiB of 49,988 MiB on the device), the expert kernels' 45-57 GB/s per launch is the blend of device-resident reads and this host ceiling. So the expert kernels sit at the host-read ceiling; kernel changes cannot help, only fewer host bytes per token (more device residency, a better hit rate). Allocation flags (`hipHostMalloc` default / NonCoherent / Coherent / Portable|Mapped, `malloc` + `hipHostRegister`) and a concurrent kernel-read + copy-engine run all give 28.3-28.8 GB/s in total, so there is no software lever on the host-read rate; only a PCIe 5.0 platform would move it. The microbenchmarks were throw-away files in the session scratchpad (a pinned `hipMemcpyAsync` loop and a `uint4` read-sum kernel).

- **KV format at 8k, int8 vs f16** (current binary, IQ3_S, PLE cache 0, 128/128 x6, 3 interleaved fresh-server rounds): decode int8 29.01 / 28.75 / 29.77 (mean 29.17), f16 27.95 / 27.93 / 27.66 (27.85); int8 faster in every round (about +4.7%); prefill 101-112 vs 102-103. The config already runs int8; Q4 KV stays excluded by the quality rule. No change.

- **Dense/expert split at constant knob total, run (correcting the "no slack" arithmetic):** `vram_budget_mib` + `expert_cache_mib` = 12,288 MiB in every arm, 8k context, KV Q8, PLE cache 0, 2-3 interleaved fresh-server rounds. Decode: 4096+8192 29.29 / 29.28 (3 rounds earlier: mean 28.95); 3584+8704 29.86 / 29.93 (earlier 3 rounds mean 29.64, about +2%); 3072+9216 29.63 / 30.17; 2560+9728 failed (`HIP malloc failed (2): out of memory`). All of 4096/3584/3072 keep 48 of 48 layers on the device. But the real card footprint (`mem_info_vram_used` after a warm bench, desktop 0.2 GB at idle in that boot) is **14,455 / 14,986 / 15,480 MiB**: it grows one-for-one with the expert cache (+531, +1,025 MiB). The dense budget is not a reclaimable allocation, so the +2% is the same trade as raising the cap (about +2% per 0.5-1 GiB), not a free gain. Not adopted. The same table shows the knob pair under-counts the footprint by about 2.2 GiB (KV, scratch, staging).

- **Where the footprint goes (`rocprofv3 --memory-allocation-trace`, IQ3_S, 8k, KV Q8, 4096+8192 MiB knobs, loaded and warmed):** `mem_info_vram_used` 14,454 MiB (desktop idle 197 MiB) = engine device allocations **13,109 MiB** (2,663 allocations) + about 1.1 GiB below the engine (HIP runtime/driver: queues, page tables, scratch; the code objects are only about 6.7 MB). The engine's 13,109 MiB = dense weights about 4,041 MiB + the expert tier 8,192 MiB + about 0.9 GiB of KV, chunk scratch and staging. So the "2.2 GiB the knobs under-count" is 1.1 GiB of runtime plus about 0.9 GiB of engine buffers; shrinking the engine buffers by a third would free about 0.3 GiB for the expert tier (about +0.6% decode by the 2%-per-GiB slope) at a prefill and context cost, so it was not pursued.

- **Does the prefill path hold reclaimable VRAM? Measured:** `mem_info_vram_used` on one server, 4096+8192 knobs, 8k, KV Q8: idle desktop 197 MiB; after `/load` 14,280 MiB; after an 8-token request 14,446 (+166); after a 128-token prefill 14,453; after a 2,048-token prefill 14,467 (+21 more). So the rocBLAS handle and the GEMM scratch add no meaningful memory, and the engine's roughly 0.9 GiB of non-weight buffers is allocated at load (chunk scratch is already capped at 128 MiB per buffer by `Chunk4::new`), not on the prefill path. There is no prefill-only buffer to trade for experts; reclaiming 0.3 GiB would mean restructuring the scratch sizing for about +0.6% (below the paired-run noise of this session), so it is not worth the risk.

- **What relaxing bit-identical text could buy, bounded by measurement (not built):** the expert kernels (52% of GPU time) are capped by the 28.8 GB/s host link, so a different summation order cannot speed them up. The only kernel with headroom is the `hc` down (`k_matvec_bf16_fast_u4_silu`, 320 rows x 10240 BF16, 6.5 MB, 60,384 profiled calls at 17.2 us). A throw-away kernel read the same 6 MiB from device memory in **9.0 us** (695 GB/s, back-to-back launches). Best case about 8 us x 60,384 = 0.48 s of the 24.5-27.4 s profiled GPU busy time, i.e. at most about 2% of GPU time and about 1% realistic, and it needs a split-K / different reduction tree, which changes the logits and so the greedy text. Not built: it is a numerics change against the project's identical-text gate for at most about 1%. If the gate is ever relaxed, this is the one place it pays.

## Blocker found (historical, now cleared): `rocprofv3` was broken on this machine

`rocprofv3 --kernel-trace --stats -- /bin/true` exits with `absl::log_internal::SetTimeZone() has already been called`
(rocprofv3 1.4.1; `librocprofiler-sdk` loads the system `abseil-cpp 20260817.0-2` while carrying its own copy). It is
not our code, and the profiles that gave the 74% / 22% shares predate it. Options: downgrade or rebuild
`abseil-cpp`, find a rocprofiler build without the clash, or add our own per-launch timing (hip events around the
expert, dense and attention launches behind an env switch) before item 4. Not decided.

## Machine state left behind

`strata.service` (upstream Strata, IQ3_S loaded) was unloaded with `POST /unload` with the user's
agreement, to free the card (it held 16.4 of 17.1 GB). It was **not** reloaded: a request or
`curl -X POST -H 'Content-Type: application/json' -d '{}' localhost:8080/load` brings it back (20 s to 3 min).
It runs `lazy_load = true`, `idle_unload_s = 900`. No benchmark process of ours is left running.

## Related, same day: `lifecycle.lazy_load` on the device engines

HIP and wgpu now honour it (`b7961f5`, S13-R005, S19-R072): the engine starts unloaded and the first request loads it.
