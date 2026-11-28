# qwen4exp on the HIP card: the fast-mode pass

User: "Ok, lets make this stupid fast" (after Qwen3.8-Flash-Next was confirmed to run). One machine, one pack; every
number below is a single run unless it says otherwise. This note records what was measured, what changed, and what is
still on the table. It is not a claim that the engine matches the upstream C++ engine.

## Machine and pack

- AMD Ryzen 9 5950X, 62.7 GiB RAM, Radeon RX 9070 XT (17.1 GB VRAM; the card's own port reports PCIe 5.0 x16, but the 5950X's root port is 4.0 x16, so the host path runs at 4.0: about 28.7 GB/s measured, `qwen4exp-speed-pass-2.md`).
- `Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS` (63.47 GiB, two shards; a Swift 1.5 derivative of
  `Qwen/Qwen3.8-Flash-Next`). Routed experts 35.5 GB; the PLE table 28.8 GB (host lookup, one row per token).
- All runs use the whole model on the card (48 of 48 layers, experts in pinned host memory) under
  `device.vram_budget_mib=4096`, `device.expert_cache_mib=8192`, context 8192, `--kv f16`, 8 threads.

## Baseline (before this pass)

| Path | Decode | Note |
| --- | --- | --- |
| CPU reference, warm page cache | 4.17 tok/s | 64-token prompt, 8 threads; the pack exceeds RAM, cold runs are ~1.7-1.9 |
| HIP layer split, 15 of 48 layers under 12 GB | 4.82 | `strata bench --device hip`, prompt 16 |
| HIP 48/48, 8 GB expert cache, adaptive experts | 7.9 | `strata serve`, 128-token request; hit rate 0.43-0.62 |

`rocprofv3 --kernel-trace --stats` on the layer-split bench showed 73.8% of device kernel time in
`k_matvec_bf16_exact` (1,891 calls, 730 ms): the dense matrices of this pack are BF16, and the exact kernel keeps one
thread per output row, so its 16-bit loads are scattered across threads. The remaining time was the Q8_0 activation
quantiser (6.8%), the expert kernels (IQ2_S/IQ4_XS/Q2_0, ~20%) and the GDN/HC/SiLU kernels.

## Changes

1. **Fast BF16/F16 matvecs** (`strata-hip/hip/kernels.hip`, `strata-hip/src/lib.rs`, `mat.rs`): one 128-thread block
   per output row, coalesced 16-bit loads and the F32 kernel's wave reduction; a 128-bit-load (`uint4`) form when the
   row width is a multiple of 8 and a scalar form otherwise. The activation is rounded to BF16/F16 as the exact kernel
   does; the reduction order differs and the fast mode's tolerance covers it. `Mat`'s `FastMat` now holds a
   `float_fast: Option<GgmlType>` (F32/F16/BF16) instead of the F32-only flag. The unit test
   `mat::tests::the_fast_16_bit_matvec_matches_the_exact_kernel` compares both widths and both kinds against the exact
   kernel (worst relative < 5e-3; the F16/BF16 values are exact in their formats).
2. **The expert-indexed fast kernel on table-less host experts** (`mat.rs`): the native `mmvq_ids` launch accepts a
   pinned-host base pointer, so a routed tensor that sits wholly in pinned host memory (the per-tensor offload, no
   pointer table) now uses the coalesced one-launch path instead of the exact per-slot kernels. A
   `bench_host_expert_hip.rs` microbenchmark (ignored, hand-run) measures the same IQ2_S expert at 23.6 GB/s from
   pinned host memory versus 147.8 GB/s resident.
3. **One less Q8_0 quantisation per hyper-connection mix** (`model4.rs`): `hc_mix_rows` used to quantise `xn` into the
   shared `q8b` scratch, overwrite it with `hc_lo` for the up matvec, and quantise `xn` again for the inject. It now
   quantises `hc_lo` into a new small `q8c` scratch and keeps `xn` in `q8b` for the inject. 23.9 vs 22.4 tok/s on the
   same request (~7%).

## Measured (same request: 256 output tokens, temperature 0)

| Build / placement | Decode | Hit rate | 128-token request |
| --- | --- | --- | --- |
| Before (adaptive, exact BF16) | 7.9 | 0.43-0.62 | 16.7 s |
| Fast BF16/F16, profile + adaptive | 22.4 | 0.73 | 12.6 s |
| + `q8c` scratch reuse | **23.9** | 0.73 | 12.6 s |
| Fast BF16/F16, no profile (per-tensor, 8 GB) | 17.8 | not counted | prefill 70.6 tok/s |
| Fast BF16/F16, profile, no adaptive | 20.4 | 0.62 | — |

Prefill for a ~107-token server-counted prompt: 30.4 tok/s before, 45-49 with the profile/table placement, 70.6 with
the per-tensor (groupable) path. The per-tensor path groups 256-row chunks once the experts have no pointer table; the
profile path keeps the per-expert table and is limited to 16-row chunks.

The expert profile was trained by running eight diverse 256-token requests against a server with
`device.expert_adapt_every=128` and `device.expert_profile_save=/var/lib/strata/Strata-data/models/swift-IQ2_XS/expert-profile.bin`
(`device.expert_profile_save_every=0.01`), then reloading the 175,884-byte profile with the same 8 GB cache and
`device.expert_adapt_every=128`. On a new prompt the saved profile alone hit 0.693; the adaptive pass lifted it to
0.73. This is prompt-dependent: a second, different code prompt hit 0.68 at the same speed.

Working configuration:

```bash
strata serve --model /var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf \
  --device hip --context 8192 --kv f16 --threads 8 \
  --set device.vram_budget_mib=4096 --set device.expert_cache_mib=8192 \
  --set device.expert_profile=/var/lib/strata/Strata-data/models/swift-IQ2_XS/expert-profile.bin \
  --set device.expert_adapt_every=128
```

## What this is not

The Swift pack is **not** the official `Qwen/Qwen3.8-Flash-Next` checkpoint. It is `ukisai/Swift1.5-Qwen3.8-Flash-Next`, a
post-trained derivative of the base (its GGUF metadata names the base and the fine-tune dataset), quantized to GSQ-RCO
IQ2_XS. It was the only real `qwen4exp` file on the machine and the file the engine's conformance work used. The
official Qwen repository has no GGUF (BF16 safetensors only); `unsloth/Qwen3.8-Flash-Next-GGUF` is a GGUF conversion
of the base, and its metadata plus 1,224 tensor names/shapes match this pack (only the optional
`attention.recurrent_layers` array is absent, which the loader derives). The official weights have **not** been run
end-to-end here.

The quantization layouts differ in a way that matters for this pass. The Swift pack keeps all six hyper-connection
matrices per layer (`hc_{attn,ffn}_{down,up,inject}`) in BF16, so the exact BF16 matvecs dominated. The official
Unsloth IQ1_M pack stores `hc_*_down` and `hc_*_up` as **Q8_0** (already on the fast native plain path) and keeps only
the small `hc_*_inject`, the indexer projections, `ssm_alpha`/`ssm_beta`, and the PLE key/value in BF16. The BF16
kernel still applies to those tensors, but its share of the official base's token time will be much smaller. **The
7.9 -> 23.9 tok/s number is a Swift IQ2_XS number, not a measured or predicted number for the official model.** A run
on `unsloth/Qwen3.8-Flash-Next-GGUF` (smallest UD-IQ1_M, ~68 GB) is the next check.

## What is still on the table

- **The profile/table path's prefill groups; single-token decode is still exact.** Q3 built the table-aware grouped
  launch (`strata_hip_mmvq_grouped` reads `table[expert]`), so the high-hit-rate placement now gets 76.6 tok/s
  prefill at ~64 tokens and 137.9 at ~512. The per-tensor path's table-less fast ids path still cannot handle a
  pointer table, so the one-token `matvec_slots` path (and therefore decode) runs the exact expert kernels. A
  table-aware variant of `mmvq_ids` (or staging the selected experts into a contiguous buffer) would let the 73%
  hit rate and the coalesced host reads coexist in decode. This was called the largest remaining lever; **it was built and
  measured in `qwen4exp-speed-pass-2.md` (item 4, "Tried"): visible in the profile but no gain (17.77 vs 17.78 tok/s) and
  the text changed, so it was reverted. Not a lever.**
- **Q5 changes the memory/speed trade.** The host LRU cold-expert tier is now the default for `qwen4exp` per-expert
  placements: cold experts stay in the GGUF on SSD, a routed miss stages the expert into a pinned host slot, and the
  adaptive device tier is disabled. On the real Swift IQ2_XS at 64k Q8 it runs 11-14 tok/s cold / 17.4-19.6 warm at
  ~20-21 GB system RAM (26.2-27.7 GB process RSS) against 20-22 tok/s at ~39-40 GB used on the pinned path;
  `STRATA_HOST_EXPERT_CACHE=0` restores the pinned path. Not measured on IQ3_S (see the SSD queue, Q5).
- **The hit rate is 0.73, not the upstream service's 0.916** (observed in its log on an 8.8k-token request; not a
  controlled comparison). A profile trained on the actual workload (code/agent prompts, long contexts) should do
  better than the eight-prompt mixed profile. The adaptive pass decays 7/8 per pass, so a long request keeps
  converging; a domain profile plus adapt is the cheap next step.
- **Q8_0/Q8_1 quantisation is still per matrix.** The profiler's `k_quantize_q8_0` was 22% of device time before
  `q8c`; the gate/up expert pair still quantises the same activation twice in `mmvq_ids`. A pre-quantised launch
  (or a shared scratch) is a few percent.
- **MTP was not re-measured.** It was 0.23x plain on the exact path; the fast kernels may change that, but the
  drafter's verify window reads more experts and the MTP head runs on the CPU.
- **One machine, one pack, single runs.** The fast mode is not bit-exact to the CPU engine (ADR 0029); the real-pack
  logit parity claim remains the exact-mode one. The text was not compared to the exact server on this pack after
  the BF16 kernel change (the synthetic fast-mode tests and the 16-bit kernel unit test pass).
