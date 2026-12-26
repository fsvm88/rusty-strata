# Why our decode speed differs from upstream's

(Upstream here is its engine 0.1.40.2 of October. What newer versions publish for this card is in
[rx-9070-engine-comparison.md](rx-9070-engine-comparison.md).)

Question (user): upstream Strata claims 40-50 tok/s on IQ3_S and 52 on IQ2_XS for an RX 9070 XT class machine;
we measure about 30. All numbers below are one machine (RX 9070 XT 16 GB, Ryzen 9 5950X, AVX2 only, 62 GB RAM),
Swift 1.5 GSQ-RCO packs, 256-token greedy answers to two fixed prompts (Roman-Empire essay, Rust LRU cache) through the
OpenAI endpoint, desktop idle, `strata.service` unloaded. Method: one server per arm, one warm-up request, then two passes
of both prompts; "cold" is the first pass (expert cache still adapting), "warm" the second. One machine, few runs, no
confidence intervals: treat differences under about 10% as noise.

## What upstream actually claims, and whether it applies here

- Upstream's README/MODELS.md IQ3_S rows (53 / 46 tok/s) are an **RTX 5070 + Ryzen 5 7600 (AVX-512)** on the *original*
  model; the AMD table (RX 9070 XT, Ryzen 9 3900X, 47 GB) has no IQ3_S row, only Q2_0 60, IQ2_XS 52, Coder 44. Upstream says
  IQ3_S is not published for Swift. The closest IQ3_S report on our card is a community run (RX 9070 XT, Threadripper
  3960X, 128 GB DDR4 quad channel): 45.2 tok/s warm with MTP at 84.5% draft acceptance
  (`bench/results/-community-rx9070xt-windows/` in the upstream checkout).
- Their IQ2_XS 52 reproduces on our box (their engine on our pack): 63-77 tok/s with MTP, 40-54 with MTP mostly off
  (my config edit left a small draft path on, so "off" is approximate).

## Measured, same pack, same prompts

| Arm | Cold (tok/s) | Warm (tok/s) |
|---|---|---|
| upstream engine, IQ2_XS, MTP + CPU pool | 63-77 (first run 54) | |
| upstream, MTP "off", pool on | 45-51 | 53-54 |
| upstream, MTP on, `--pcie-frac 1.0` | 47-54 | 63-67 |
| upstream, MTP "off", `--pcie-frac 1.0` | 40-41 | 48-50 |
| ours, IQ2_XS, 8k, 8 GiB cache | 17.8-18.7 | 36.7-38.9 |
| ours, IQ2_XS, 8k, 11 GiB cache | 18.8-19.6 | 40.0-41.2 |
| ours, IQ3_S, 64k (service config) | 9.5-10.2 | 24.6-31.2 |
| ours, Swift IQ3_XXS, 64k | 9.4-11.6 | 27.9-32.8 |
| ours, IQ2_XS, MTP (before the fix below) | 3.1-4.2 | 4.0-5.0 |
| ours, IQ2_XS, MTP (after the fix below) | 6.2-6.7 | 8.5-9.3 |

Conclusions:

1. **Without MTP we are within about 1.2-1.3x of upstream** on IQ2_XS (warm 37-41 vs 48-54), not 2x. Cache size is a weak
   lever (8 to 11 GiB: +5%). IQ3_XXS is only about 5% faster than IQ3_S (smaller experts are not the limit).
2. **The CPU pool is worth little** here (`--pcie-frac 1.0` costs upstream about 10%).
3. **MTP is the missing 1.3-1.5x, and it is where we lose by 8-10x**: our MTP decode was 3-5 tok/s. Upstream gains
   1.3-1.5x from MTP at 60-76% acceptance. Our acceptance is 53% (142 of 264 on prose), lower than upstream's.

## Why our MTP loses (STRATA_SPEC_TIMING, `speculate.rs`)

Per-phase timers around the decode loop (env-gated, printed once per request). Warm numbers, IQ2_XS, window 4:

| Phase | Before fix | After fix 1 | Notes |
|---|---|---|---|
| draft head (`propose`) | 33-49 ms/round | 31-37 | head runs on the CPU engine (`MtpDrafter`); the subset head (`mtp.draft_vocab`) changed nothing (3.4/4.3 tok/s) |
| verify window | 275-343 ms (4 tokens, 68-93 ms/token) | 55-80 ms (18-26 ms/token) | was 4 separate one-token `step` calls |
| single-token feed | 70-94 ms | 27 ms | `forward_residual` used the old one-token path (10.6 tok/s class, ADR 0043 item 20) |
| `checkpoint()` per window | untimed | about 110 ms (inferred from the remainder) | full session snapshot, see below |
| `restore()` per rejected window | n/a | 116-169 ms | the same snapshot loaded back |
| replay after a reject | n/a | 26-31 ms/token | fine |

1. **Fix 1 (done, `crates/strata-hip/src/model4.rs`, `strata-server/src/{hip,device_seq}.rs`)**: `feed_traced` fed the verify
   window one token at a time through `forward_residual`, which called the unbatched one-token `step`, bypassing the chunk
   path the whole speed pass optimised. `window_residual` now runs the window as one `step_rows` chunk and downloads the
   `n * hc * e` residual rows from `c.res` (same buffer the one-token path read). MTP decode 4.4 -> 8.5 tok/s warm;
   still far below plain decode (38).
2. **Open, the largest remaining cost: rollback by full snapshot.** `qwen4exp` is hybrid (DeltaNet layers), so a rejected
   draft cannot be undone by truncating a KV cache. `device_seq.rs` `checkpoint()` calls `slot_bytes`, which runs
   `slot_state()`: it **downloads every layer's KV cells for all positions as f32 plus all recurrent state** and encodes
   it (the perf profile showed sha256 digest time too), before **every** window; `restore()` uploads it back. Per window
   that is about 110 ms plus about 140 ms per reject, and it grows with context. A device-side rollback needs only the
   recurrent conv/state buffers and `ple_hist` copied device-to-device into shadow buffers (KV is truncated by `pos`).
   Not built.
3. **Open: the draft head runs on the CPU** (31-37 ms per round; a device head would be a few ms).
4. **Open: a 4-token window costs 55-60 ms, about 2.2 plain tokens** (host-cache misses for the extra experts).
5. **Arithmetic**: a round now costs about 215 ms for about 2.0 committed tokens (about 9 tok/s). Removing the snapshot
   and the CPU head would bring a round to about 100 ms for 2.0 tokens (about 20 tok/s), still under plain decode (38). To beat
   plain we also need the window near one token's cost and acceptance at upstream's 60-85% (2.4-3.2 tokens per round).
   That is an estimate, not a measurement.

## Honesty notes

- Speculative output **differs from plain greedy** on this engine: three 200-token prompts, MTP vs plain differ at about
  char 400-480 (near-tie argmax) both before and after fix 1; the README's "output-identical" claim does not hold on
  the real HIP pack for MTP windows. Cause not investigated (the batched/window kernels sum in a different order than the
  single-token chunk path; upstream ships multi-token kernels meant to match).
- The upstream engine's "MTP off" arms still logged draft activity; "pool off" is `--pcie-frac 1.0`, not `--no-pool`
  (which crashed their server).
- No upstream IQ3_S run on our machine exists: they publish no Swift IQ3_S pack.
- Everything above is single-machine, a handful of runs.

## Upstream's live adaptive tier (`--adapt-every`), tried: slower here, not kept

Upstream swaps experts into the VRAM tier *during* a request: every 4 verify windows, the top 96 swaps by decayed-count
gain (decay 0.7; a candidate needs 2.0 uses and must beat its victim by 1.5), copied from its pinned RAM copy on a side
stream and applied a window later. Our analogue (`STRATA_ADAPT_LIVE=every,swaps`, a per-layer cap, a pass after a device
sync, copies on the single stream) is on branch `exp/live-adapt` (`8ffcce2`). Greedy text was identical to the arm
without it on all four requests, so the in-request pass is correct. Speed, IQ2_XS 8k, 8 GiB device tier, host cache
capped at 40/45%, one fresh server per arm, decode tok/s for pass 1 (cold) and pass 2 (warm), two prompts each:

| Arm | Cold | Warm |
|---|---|---|
| no live tier | 15.5 / 17.6 | 37.5 / 35.5 |
| `8,2` (<= 96 swaps per pass) | 10.3 / 12.3 | 17.9 / 17.1 |
| `32,1` (<= 48) | 18.3 / 17.3 | 33.8 / 31.4 |
| `8,2` + upstream's hysteresis | 16.5 / 18.1 | 21.1 / 19.8 |

Every pass hit or nearly hit its cap (8-token windows leave most resident experts at zero count, so even the
hysteresis is easily beaten). The pass itself takes about 9 ms of host time, but each swap copies the hot expert from the
pageable GGUF mapping on the engine's only stream (about 400 MB per 96-swap pass), which the next steps wait for. To
match upstream the copies would need a pinned source (the host LRU slot when present) and a side stream with deferred
table commits; even then the counts of one request are a noisy signal for an 8 GiB tier. One run per arm: the cold
column is inside the noise; the warm loss is not.

## Upstream's resident budget (`--resident-budget-gib`): built as the host-cache preload, kept

Upstream copies the hottest experts the GPU tier does not hold into RAM at start, ranked by the expert profile. Ours:
`STRATA_HOST_EXPERT_PRELOAD_MIB` (default 16384; 0 disables) walks `hip.expert_profile().ranked`, skips the experts the
per-expert placement put on the device, and stages the rest into the host LRU cache up to the budget: one pinned chunk per
matrix for all of them, the copies, one table upload per matrix, the coldest first so the hottest is the last the LRU
evicts (`expert_place::preload_host`, `HostExpertCache::preload`, `HipQwen4::preload_host_experts`, called by the server
after a `qwen4exp` load with the host cache on). The cache's ceilings and `MemAvailable` reserve bound every allocation,
as for any growth. Test: `crates/strata-hip/tests/host_preload_hip.rs` (synthetic `qwen4exp`: logits bit-equal with and
without the preload, exactly the profile's hottest cold experts that fit are staged, no miss once the whole cold set is
staged; the mutant that skips the table upload fails it).

This is not the pre-pin experiment (`qwen4exp-ssd-queue.md`, end), which pinned *empty* chunks in the
background and did not pay: the preload stages the experts, so the first requests take far fewer misses.

Measured, IQ2_XS 8k, 8 GiB device tier, host cache capped at 40/45% of RAM, one fresh server per arm, 256-token greedy
answers (decode tok/s; pass 1 cold, pass 2 warm):

| Arm | Page cache | Cold | Warm | Server ready | 5 requests done |
|---|---|---|---|---|---|
| no preload | full (38-43 GB of the file) | 15.5 / 17.6, 17.1 / 20.1 | 37.5 / 35.5, 36.3 / 34.8 | 4 s | 59-62 s |
| 16 GiB preload | full | 20.4 / 23.7, 21.1 / 25.2 | 33.1 / 34.4, 35.1 / 35.2 | 11-14 s | 57-63 s |
| no preload | dropped (cold SSD) | 15.0 / 18.5 | 37.5 / 35.9 | 20 s | 80.0 s |
| 16 GiB preload | dropped | 24.0 / 27.1 | 37.7 / 36.1 | 31 s | 72.9 s |

- First-pass misses fall from about 36k to 7k (11,948 experts, 16 GiB, staged in about 10 s: about 4.5 s of pinned
  allocation and 5 s of reading the file). The first answer comes 5 s later; the sequence is ahead from the second request.
- With the page cache full, the pinned allocation runs at about 0.5 s/GB (reclaim inside the bench's 38 GB cgroup) and the
  preload mostly moves the cost to load time; from an empty page cache (the case after an idle unload or a reboot) it is
  a clear gain. The standalone `hipHostMalloc` rate is 0.12 s/GB with free memory (re-measured today).
- Warm decode is unchanged: the warm requests staged the same 132/323 MiB in both arms.
- Greedy text identical to the arm without the preload (4 of 4 answers).
- IQ3_S, 64k, the service's profile (`iq3s-profile.bin`), host cache capped at 40/45% (not the service's 65%), empty
  page cache, a 2,644-token first request (128 tokens out) then the short pair twice, one run per arm:

  | Arm | Server ready | Long TTFT | Long done | All done | Short decode | Peak RSS / min `MemAvailable` |
  |---|---|---|---|---|---|---|
  | no preload | 21.1 s | 108.3 s | +140.5 s | +207.7 s | 12.9 / 19.1 / 16.3 / 22.8 | 40.4 / 27.2 GiB |
  | 16 GiB preload | 32.5 s | 83.4 s | +126.1 s | +192.0 s | 14.5 / 18.5 / 15.8 / 22.1 | 40.3 / 26.8 GiB |

  The preload (8,407 experts in 11.4 s) shortens the long prompt's TTFT by 25 s for 11 s of load: the first answer comes
  14 s sooner and the peak memory is unchanged. Not run at the service's 65% soft ceiling.
- A failed preload is logged and the model serves without it (a copy that fails mid-way still publishes the staged
  experts' table entries). The adaptive tier's synthesized cold-start ranking is not preloaded (it carries no heat).

## Upstream's learned profile across restarts (`--expert-profile-save`): built as a blended placement

Upstream keeps what the adaptive tier learned across restarts. Ours placed every load and reload by the pack profile
(ADR 0021: "a reload replans from the initial ranking"), and `device.expert_profile_save` wrote only ranks, never read
back. Offline replay of the service's router trace (ADR 0044; five loads, about 140k tokens of the
user's real traffic; device tier 4,200 experts, preload 8,400 more, IQ3_S sizes; static coverage of routed lookups):

| Held-out session (chronological: trained on the earlier ones) | Pack: device / +preload | Learned only | Learned + 0.5 x pack prior |
|---|---|---|---|
| 2 (2.6k tokens) | 0.238 / 0.571 | 0.583 / 0.903 | 0.536 / 0.874 |
| 3 (29k) | 0.300 / 0.710 | 0.227 / 0.628 | 0.257 / 0.676 |
| 4 (55k) | 0.295 / 0.690 | 0.394 / 0.794 | 0.395 / 0.779 |
| 5 (33k) | 0.321 / 0.709 | 0.453 / 0.830 | 0.445 / 0.826 |
| token-weighted | 0.302 / 0.698 | 0.374 / 0.766 | 0.378 / 0.769 |

The prior is the pack ranking given the learned data's own rank-frequency shape, so weight 1 trusts both equally;
weights 0, 0.25, 0.5, 1 and 4 gave token-weighted device coverage 0.374, 0.380, 0.378, 0.368, 0.333, and 0.5 keeps the
domain-shift case (session 3, trained on 22k tokens of a different task) closest to the pack. Over only the first 512 /
2,048 tokens after a load (before the adaptive pass can move much of the tier), the blend beats the pack on 3 of 4
sessions (device +0.07 to +0.31) and ties on the fourth. Static coverage is not the adaptive tier's hit rate and not
tok/s: the gain lands on the first requests after each (re)load, which the service's 15-minute idle unload makes common.

**Which counts matter.** The server's route totals decay by 7/8 at each adaptive pass (every 128 tokens in the service
config: a use's weight halves in about 640 tokens). Replayed with that decay, the learned ranking is mixed over the first
2,048 tokens of the next session (device 0.599 / 0.294 / 0.346 / 0.270 against the pack's 0.240 / 0.322 / 0.321 / 0.304),
while undecayed totals give 0.547 / 0.321 / 0.407 / 0.461. So the placement uses separate never-decayed totals
(`RouteTotals::lifetime`), and the adaptive pass keeps its decayed ones.

Built: `Profile::blend` (`strata-engine::expert_plan`), `counts_to_bytes`/`counts_from_bytes` (`STRC` v1), the server
keeps never-decayed lifetime totals beside the decayed ones, seeds them from `<expert_profile_save>.counts` at open and
places every load and reload by their blend once any exist (`placement_profile`); the preload follows the same ranking. Real-pack smoke run (IQ2_XS, two requests,
`/unload`, two requests): the reload preloaded a different set of 11,939 experts, the counts file was written, and all
four answers equal the baseline text. **Not measured: tok/s after a reload with vs without the blend** (bench prompts
would favour it unfairly; the evidence is the replay). The service needs `device.expert_profile_save` set to keep the
counts across restarts; in-process reloads use them without it.

Seeding from the router trace: `cargo run -p xtask -- trace-counts /var/lib/strata/traces <expert_profile_save>.counts`
sums every routed expert of the trace files into that counts file (checked: the service's six files give 6.74M layer rows,
48 x 512, and a lazily opened server logs `learned route counts loaded ... routed=67379040` without loading the model).

Preload cost depends on the page cache: about 10 s for 16 GiB from an empty cache, once 35 s when 36 GB of another
model's pages had to be reclaimed inside the bench's 38 GB cgroup.

## Upstream's CPU expert pool: not worth building with our CPU kernels (probe, superseded below)

Upstream keeps every expert in pinned RAM and has the CPU compute some of the experts the GPU does not hold while the GPU
works (`--pcie-frac`; worth about 10% on this machine, see the table above). Probe (a throwaway example, not kept): one
token through layer 10 of the Swift IQ3_S pack (IQ2_S gate/up 640x2560, Q2_0 down, 1.44 MiB per expert), pages warm,
our `Matrix::matvec_seq` (Q8_K activations):

| Experts at once (16 threads, one expert per thread) | Time | Expert bytes per second |
|---|---|---|
| 1 | 560-590 us | 2.6-2.7 GB/s |
| 4 | 796 us | 7.6 GB/s |
| 8 | 1,059 us | 11.4 GB/s |
| 16 | 1,140 us | 21.2 GB/s |

The GPU reads the same expert from pinned memory in about 30 us (45-57 GB/s per expert launch), and a whole layer takes
about 0.5 ms of a warm ~26 ms token. A CPU expert at about 560 us is slower than the layer itself, so a pool could take at
most about one expert per layer off the bus (about 30 us of PCIe each, about 1.4 ms per token, a few percent) and would
add a per-layer join. Upstream's gain comes with ggml's AVX2/AVX-512 i-quant kernels, which are several times faster per
thread. Conclusion: faster CPU i-quant dot kernels come first (S08-R014 is still "not implemented as a pool"); not built.

**Superseded the same night (`cpu-kernels.md`):** after the kernel work one cold expert takes 79 us on 16 threads (four
216 us, sixteen 680 us, 28-36 GB/s), so the CPU is now in the range of the GPU's PCIe reads. The "about 30 us over PCIe"
above is inconsistent with PCIe 4.0 x16 (about 26 GB/s in practice would be about 55 us for 1.44 MiB); the profile in
`cpu-kernels.md` ("Pool go/no-go") is the measured figure.


## Device-side MTP rollback and where the MTP round goes now

Built: `HipQwen4::mark`/`rollback` copy the recurrent buffers (`conv`, `s`, the PLE history) device-to-device into shadow
buffers and reset `pos`/`prev`; KV cells and the indexer's raw/pooled keys past `pos` are dead by position (raw keys are
written by position, a pooled block only when complete, a pure function of its raw keys). `DeviceSeq::device_mark` /
`device_rollback` feed `RunCheckpoint::Device`; the snapshot path stays for backends without a point. Test:
`crates/strata-hip/tests/mark_rollback_hip.rs` (bit-identical replay after a rejected window, two rollbacks to one point).
Restore per rejected window: 118 ms -> 0.00 s (`STRATA_SPEC_TIMING`).

Measured (IQ2_XS, 8k, 8 GiB cache, one server per arm, 2 passes x 2 prompts x 256 greedy tokens, pass 2 shown; the
bench.toml harness is the notes' one, drafts need `--mtp .../mtp-q2_0.gguf`; without it `--lookup-draft` is prompt lookup
only and the earlier "MTP" runs of this session were that, which is why they matched plain):

| Arm | tok/s | draft accepted |
|---|---|---|
| plain (`--lookup-draft 0`) | 33.5-35.0 | |
| MTP window 3, before (snapshot restore) | 8.5-9.3 | 41-52% of drafted |
| MTP window 3, device rollback | 10.4-12.4 | 41-52% |
| MTP `--spec-min-p 0.5` (upstream's setting) | 14.4-14.7 | 67% |
| MTP `--spec-min-p 0.8` | 15.9-17.2 | 94% |

Still 2x under plain. Why (profile with `rocprofv3`, plus per-phase timers):

1. **A verify window costs per token what plain decode costs.** n=4 window about 95-100 ms, n=3 90, n=2 77, n=1 37 (plain
   26.7). GPU time per token over the run: 63.8 s MTP vs 28.6 s plain; the extra is `mmvq_grouped_kernel` (about 22 s,
   470 us per call) which the batched window takes instead of the single-token `k_matvec_q8k_exact_pair` (150 us). A window
   touches about 2.9x the distinct experts, so it reads about 2.9x the bytes; the grouped kernel is about 1.5x worse than
   that ideal. Upstream's gain needs a window near the cost of one token; ours is not.
2. **Idle GPU gaps cost about 10 ms per step.** A single-token step takes 26.6 ms back to back and 37.2 ms when 15 ms of
   host sleep precedes it (`STRATA_DBG_SLEEP` experiment, plain decode, temporary code, reverted). The MTP loop's CPU draft
   head (14-42 ms per round) leaves the GPU idle every round, so even a one-token step runs 37.5 ms. Cause not isolated
   (GPU clock ramp or PCIe link power state; setting the DPM level needs root and was not touched). Any host-only phase
   between device steps pays it.
3. The CPU draft head is 14-21 ms per round at min_p 0.8 (42 ms at window 3 without min_p).

Arithmetic with a device head and a window at plain cost: round about 3 ms head + 3 x 28 ms window for about 3 tokens at
94% acceptance is parity, not a gain. MTP only wins when the window is cheaper than its tokens, so the lever is the
grouped expert kernel (and the experts' reuse inside a window), not the rollback. Not built: device head, a cheaper
grouped kernel. The default stays plain decode.


## Window experts token by token: no gain, reverted

Profile of a draft-length-1 run (`rocprofv3`, 2-token windows): the grouped expert kernels took 23.7 s (about 37 ms per
window) where two single-token expert passes cost about 22 ms, so the batched window looked like the loss. Built: a
window of up to `STRATA_WINDOW_SEQ` tokens ran its routed experts token by token through the one-token pair path (copy the
token's ids/weights/input into scratch, `matvec_slots_pair`, `combine_pairs`, copy the sum back). Result: GPU time of the
run 56.3 -> 47.5 s, but decode did not move (draft 3, min_p 0.5: 14.5/15.1 -> 14.0/15.2 tok/s; min_p 0.8: 17.2/17.1,
as before), window cost per token 25-27 ms against 27 plain. Reverted (unmeasurable gain, extra code).

What the profile says about amortisation: the batched dense kernels do not share a weight read across rows either
(`native_mmvq_multi_kernel<IQ4XS,2 rows>` 41 us per call against 24 us for one row, so 2 rows cost 1.7 single rows), and
every extra token reads its own experts over PCIe. A verify window therefore costs about its token count in plain steps,
and speculation cannot pay on this engine without (a) a dense multi-row kernel whose cost is nearly flat in the row count
(decode each weight block once, dot it against all rows, as ggml's mmq does) and (b) a window whose experts overlap. That is
a kernel project, not a policy knob. Upstream's measured MTP gain over its own plain decode is 1.3-1.5x, so even there
the window is far cheaper than its tokens.

Also tried the same night: the dense multi-column kernels in their "upstream layout" (`g_multi_exact = false`, a temporary
`STRATA_MULTI_UPSTREAM` switch, reverted): window decode 14.3/14.9 -> 14.1/14.9 tok/s, window cost 27 ms per token both ways.
The layout is not the limit either.

## What upstream's own log says about where its plain decode comes from

From `/var/lib/strata/strata/strata-swift-iq2_xs.log` (their engine on this card) and a per-layer kernel trace of
our warm decode (`rocprofv3`, IQ2_XS 8k, 8 GiB tier):

- **Same cache size and policy, so not the placement.** Their expert cache is 5,854 slots, 7.85 GiB, "PROFILE, ranked by
  routing frequency, no eviction", like our tier; they leave 2.8 GiB of VRAM free. Their decode hit rates are 71-84%
  (hits plus the 5.7-14% "read by the GPU over PCIe"), ours 61-68% (`/metrics` `hit_rate`) on different prompts. Their
  shipped `expert-profile.bin` is worse than ours on our prompts (tier hit rate 0.43-0.55 against 0.61-0.66, decode 22-32
  against 27-35 tok/s, same binary), so swapping profiles is not a lever.
- **Where our token goes.** A warm one-token step is about 23.7 ms wall, 18.6 ms GPU-busy: per layer about 490 us, of which
  the routed-expert kernels are about 290 us (`k_matvec_q8k_exact_pair` 201 us, `k_matvec_q80act_exact` 89 us, about 8.5 MB
  of expert bytes at roughly 40 GB/s, so mostly PCIe-bound misses), and the other 25 kernels about 160-200 us (a
  DeltaNet-layer sequence is gdn l2/delta/norm, three quantises, an IQ4_XS matvec at 22 us, two small Q8_0 matvecs, the
  `hc` kernels, the router, the f32 matvec at 17 us), with 2-5 us between them.
- **What upstream does that we do not** (their log): the whole decode token is a device-resident graph ("token graph hit
  path: 5854 resident experts, decided on the device": routing and the hit test run on the GPU, no per-layer host read-back);
  verify windows of 1-6 tokens are captured graphs ("strata verify: captured the 4-token window"); misses go to a CPU
  pool (15 workers) or over PCIe; the MTP head runs on the GPU. Our step reads the routing ids back every layer (the
  host stages host-cache misses and queues the launches), and every host gap costs about 10 ms of the next step (above).
- **Reading.** The remaining plain-decode gap (37 against 48-54) and the MTP gap are the same missing piece: a decode step
  with the routing decided on the device and no per-layer host synchronisation (a captured graph, or a persistent
  kernel), plus a GPU MTP head. That is a re-architecture of `step_rows_inner` (the host-cache miss path would have to move
  to the device, or misses be served only from device-resident and pinned-host memory by device-side pointer tables), not a
  kernel tweak. Not started.

**Correction, same night (measured):** the "no per-layer host synchronisation" reading above overstates it. The idle time in
a warm plain step (6.3 ms of 26.3 ms wall; 20.0 ms busy) is mostly a uniform 3.8 us gap between dependent kernels (about
1,300 launches per token, about 5 ms), not host waits: the host waits (copy after the f32 matvec, one id read-back stall per
layer that misses) are about 0.9 ms per step. A micro-benchmark of 1,300 dependent tiny kernels on this card (scratchpad
`gap.cpp`): stream launches 4.08 us each, a captured and replayed graph 3.47 us each. So graphs would save about 0.6 us per
kernel (about 0.8 ms per token, 3%), not the 5 ms; only fewer, fatter kernels (fusion: the 333 `quantize_q8_1` launches,
`hc_combine_norm`/`hc_sum_inject`/`silu_scale` neighbours, the copies) cut it, at about 3.8 us per launch removed. Fusing
about 400 launches is worth about 1.5 ms (+6%), each fusion bit-identical-checkable; the bigger fixed cost remains the
expert bytes over PCIe (about 60% of the step).

## Cross-layer expert prefetch: predicts well, bit-identical, expert kernels 35% faster, net about +1%; parked on `exp/prefetch`

Idea: the PCIe link is idle during a layer's dense half (about 200 us of 490 us) and saturated during its expert phase, so
run the next layer's router early and copy its predicted, non-resident experts into a small VRAM ring during the idle half.

- **Prediction (probe, real IQ2_XS pack, warm decode):** the next layer's router run on this layer's FFN input names
  67.5% of the next layer's experts, **65.2% of the actual misses** (3.65 misses per layer), at a cost of 1.94 predicted
  host experts per layer that are not used. The previous token's routing covers only 21% of misses (offline, the router
  traces).
- **Built** (branch `exp/prefetch`, `prefetch.rs`): next-layer router on `hc_cur`, its ids written by the router kernel
  straight into pinned host memory and read after the layer's own id fetch; a staging ring of 2 sets x N expert slots per
  matrix; a gather kernel on a second stream reads the predicted experts' pinned host-cache slots into the ring; a device
  kernel points the table entries of the predicted-and-used experts at their staged copies for that layer's launches, a
  second one points them back (no id remapping, so nothing indexed by expert id sees a new id). Synthetic fixture test:
  bit-identical logits, 18 expert reads from the ring. Real pack: **greedy text identical on both prompts**; with 4 slots
  2.07 staged experts are used per layer (57% of the misses).
- **Result: expert kernels 35% faster, the step not.** `k_matvec_q8k_exact_pair` 146 -> 99 us and `k_matvec_q80act_exact`
  69 -> 48 us per layer (about 3.7 ms per token), but decode is 35.7/34.7 tok/s against 35.4/34.4 off (4 slots; 8 slots
  35.1/34.0): the saving is eaten by the prefetch's own launches (the early router matvec and top-k, the patch, restore and
  start kernels, about 4 more launches per layer, about 50 us) and the remaining misses. Not worth its complexity.
- **How it got there (each step measured by switching parts off):**
  1. First version (stream events, `hip.upload` of the lists, host-side hit calculation and patch): 26 tok/s. The host work
     between the id read-back and the expert launches sits on the critical path, but moving the patch onto the device
     changed nothing.
  2. Bisecting `issue()` (prediction only 34.4 tok/s; with the issue 23.9; without the gather 25.7; events only 26.8;
     uploads only 34.0): **a cross-stream event record plus `hipStreamWaitEvent` costs about 200 us per layer on this
     stack.** Replacing the events by device flags (a start word the main stream writes, a done word the gather publishes
     in pinned host memory that the patch kernel and the host wait on, bounded spins) removed it (26 -> 35 tok/s).
  3. The small lists as H2D copies are blit kernels on the compute queue (about 14 us each): read in place from pinned
     host memory instead.
  4. A second stream running continuously costs only about 2.5 us per dependent launch on the main stream
     (micro-benchmark, scratchpad `conc.cpp`: 4.2 -> 6.3-6.9 us, DMA or kernel alike); the earlier "15-20 us" was the events.
- **Bugs found on the way (worth keeping in mind):** the host expert cache's real expert size (422,400 B for gate/up) is not
  `Mat.per_expert` (524,800, the padded device stride), and it varies per layer in this pack (mixed quantisation): a
  prefetch sized from layer 0 read past the last slot of a pinned chunk (a GPU page fault; `hipMemcpyAsync`
  "invalid argument"). A compute-stream wait is needed whenever a plan exists, even with no hit, or the next issue
  overwrites lists a running gather still reads.
- **Reading:** the headroom is real but small once the launches it adds are paid; the cheaper variants (reuse the layer's
  own router to also rank the next layer, fuse the early router into the previous layer's kernels, hide the start word in
  an existing kernel) would each save a launch or two, about 10-20 us per layer, of a possible 100 us. Not pursued.

## Where the plain-decode gap really was: the hit rate, and a bug in the adaptive pass

Measured on this card, same two bench prompts, IQ2_XS 8k, 8 GiB tier (5,949 resident experts of 24,576; upstream's cache is 5,854
slots, the same size):

- **Upstream's engine on our prompts (`up0.json`, no MTP, `--spec 2`):** 43-45 tok/s from the client (49-50 by its own log); with
  MTP 53-54. Its decode hit rate is 83-89% (`hits / routed`), against our 61-66%. Its default sends 45% of host-resident work to a CPU
  pool (`pcie_frac 0.55`; its PCIe probe finds 28.7 GB/s, the same as a kernel read of pinned memory here).
- **The link is not slack.** Microbenchmark (`bench_host_expert_hip.rs`, `exact_pair_kernel_host_and_device_bandwidth`, hand-run):
  our exact pair kernel reads pinned host memory at 25.1 GB/s of the link's 28.7 (87%), and device memory at only 156 GB/s. So
  decode time is the miss bytes over the link; the lever is the miss count.
- **Why upstream's hit rate is higher: its tier tracks the workload.** Routing trace of the bench prompts (`STRATA_ROUTE_TRACE`),
  coverage of decode routing by the top 5,949 experts of: our profile 63% (the metric said 0.61-0.66), upstream's shipped profile 49%
  (we measured 0.43-0.55 with it), **the trace's own top 5,949 82.7%** (upstream's 83%). A profile built from the trace's counts and
  loaded as `expert_profile` gives hit 0.84 and **42.5 tok/s against 35.4** with identical text: within about 5% of upstream's plain
  decode on this benchmark. The benchmark repeats two prompts, which flatters any adaptive tier; a varied workload would see less.
- **Our adaptive pass (`expert_adapt_every`) was working against itself.** A pass swaps the hot experts in from the pinned home, but
  the demoted experts landed in a cold host cache, so the next request read them from the GGUF inside its decode: 3 GB staged
  in-request after a large pass (host-cache misses 4.8k -> 17k) and decode 27-33 tok/s at a *higher* hit rate (0.75-0.80).
  Fix (`expert_place::swap_pass`): after the swaps, stage every demoted expert into the host cache (`ensure_host`), between
  requests. Pass cost 0.1 s for 384 swaps, 0.4 s for 1,536.
- **After the fix** (warm requests 4 and 5, decode tok/s; hit rate): no adaptation 34.4 / 36.2 (0.61-0.66); `expert_adapt_every = 128`
  with 8 swaps per layer 36.8 / 38.0 (0.75); 16: 37.1 / 40.2; 32: 37.5 / 39.2 (0.77-0.80); 64: 36.1 / 40.3. A request right after a
  large pass can dip (hit 0.44-0.6 on the request after the switch to the other prompt, since the prompts alternate); the steady
  warm requests gain 6-10%. The service config already sets `expert_adapt_every = 128`; `expert_adapt_max_swaps` (default 8) is
  the knob. One run per arm, text identical in all.
- **Reading.** Upstream's plain-decode advantage on this benchmark is mostly workload adaptation (and its CPU pool), not a faster
  step. The remaining distance to the workload oracle (0.80 against 0.84, and the dip after a switch) is how fast and how
  stably the tier follows the counts: decay, the swap cap, and a gain threshold are the dials.

**Combined (same session, warm requests 4/5, tok/s):** no adaptation 34.4 / 36.2; adaptive tier at the new default (16 swaps)
39.3 / 40.2 (+11%); adaptive tier plus `STRATA_CPU_EXPERTS=3` 36.6 / 33.7 and 36.7 / 34.6, i.e. **the CPU pool no longer helps once
the tier adapts** (fewer host-resident experts per layer, so the pool's join and launches cost more than they save). Use one or the
other; the adaptive tier is the larger and is already in the service config (`expert_adapt_every = 128`). Upstream's plain decode on
the same prompts is 43-45 tok/s from the client, so plain decode here is now about 10% under it on this benchmark.

**Convergence (11 requests, the two prompts alternating, `expert_adapt_every = 128`, 16 swaps):** hit rate and decode tok/s by request:
0.63 / 28.5, 0.60 / 28.1 (first visits), then 0.79 / 40.3, 0.76 / 39.2, 0.81 / 40.9, 0.80 / 40.4, 0.82 / 41.2, 0.81 / 41.0, 0.82 / 41.2,
0.82 / 41.3: the tier reaches the workload oracle's 0.84 / 42.5 within about 3 passes and plateaus at 0.82 / 41.3, which is 7-8%
under upstream's plain 44-45 on the same prompts. The CPU pool still hurts on top (k = 1: 38.7, k = 2: 38.5 against 41.3). Converged
kernel time per token (`rocprofv3`, profiler-inflated): routed-expert pair + down kernels 7.1 ms (was about 11), dense IQ4_XS matvecs
4.2 ms (180 launches, 23 us each, about 600 GB/s, so at memory bandwidth), small Q8_0 matvecs 2.8 ms (237 launches, 11.7 us each),
`hc` kernels about 2.3 ms. What is left against upstream is its CPU pool (+10% for it, done with multi-token AVX2 gate/up kernels
and a bandwidth-balanced split) and its fused step; ours has neither at that level.

**Fetch by polling (committed):** the per-layer routing read-back was a copy blit plus an event wait. It is now a one-block
kernel (`k_pub_words`) that writes the ids and then a generation word into pinned host memory, and the host polls the word. Identical
text, converged decode 41.3 -> 42.2 tok/s (+2%). The device still idles about 37 us per layer between the router and the expert
launch (was 41): the host work in between is about 1 us (`hint_host` 0.2 us, `ensure_host` 0.9 us, measured), so the rest is the
launch latency of the expert chain. Queuing the Q8_K quantisation before the wait changed nothing. Removing that latency needs the expert
kernels queued before the ids are known (a device-side gate that spins until the host has validated the table, with the table updates
applied by the gate kernel instead of stream-ordered uploads); not built, about 1 ms per token (+4%).

**Decode gate: built, no gain, parked on `exp/decode-gate`.** The one-token expert chain is queued behind a device-side
wait kernel (`k_wait_word`, spinning on a pinned word) before the host has read the routing; the host reads the ids by polling,
validates the host-cache table (its uploads, when a miss makes the table dirty, go out on a side stream that is waited for), then
opens the gate. Text identical on both prompts, synthetic tests pass, but converged decode is 40.6-41.6 tok/s against 42.1-42.2
with the gate off. So the ~37 us of device idle between the router and the expert kernels is not the launch latency of the
chain (it was queued in advance and nothing improved); what is left in that window is the publish kernel, the host's wake-up and
the dependency itself. The remaining distance to upstream's plain decode (42.2 against 44-45) is not in this part of the step.

**Checks that closed the kernel side.** (1) `exact_pair_kernel_host_and_device_bandwidth` (hand-run) with 1, 2, 4 and 10 routed
experts: pinned-host reads run at 22.5 / 24.1 / 26.3 / 27.3 GB/s (the link's 28.7), so the expert kernels are link-bound at every
count and a layer with only 1-2 host-resident experts is not memory-level-parallelism-starved; device reads reach 85-277 GB/s,
growing with size (launch-bound at one expert). The fast table-less `mmvq_ids` kernel reads device memory at 172 GB/s, no better.
(2) Prompt-lookup drafting (`--lookup-draft 2`/`4`) on the converged tier: 41.3 / 40.9 tok/s mean against 42.1, and it changes
one prompt's text (the speculative-window rounding, as before). (3) The CPU pool cannot win at this hit rate: one expert takes
about 79 us on 16 threads against about 46 us of link time for the same bytes. What remains against upstream's plain decode is its
CPU pool with faster kernels, its slightly higher hit rate (0.83-0.89 on its own prompts), and its fused step.

**`device.vram_budget_mib` does not bind on this pack.** Budgets of 4096, 3584, 3072, 2560, 2048, 1792 and 1536 MiB all load
"48 of 48 layers on the device", and the card shows 13,232 MiB used at 4096 and at 1536 alike: the dense budget moves nothing for
`qwen4exp`, so there is no dense slack to hand to the expert tier. The non-expert part of that 13.2 GB is about 5 GB (dense
weights, KV, chunk scratch, runtime), the same order as upstream's footprint (its cache 7.85 GiB, 2.8 GiB left free of 15.6).
More experts on the card therefore means a larger `expert_cache_mib`, which is the 12 GB-cap decision (about +3.4% per GiB).

**A correction to the comparison, and the first fusion that paid.** Upstream's own log gives its plain decode as 49-51 tok/s
(`256 generated in 5051 ms`, prompt phase excluded); the 43-45 I quoted is the client figure including its 0.65 s prompt phase,
while our decode-only figure is 42.2. Decode-step to decode-step the gap was therefore about 17%, not 6%, which makes the launch
count (about 1,400 per token against a fused step) and the CPU pool matter more than I had credited.
`Hip::quantize_triple` (`k_quant3`) makes the Q8_0, native Q8_1 and Q8_K rows of the decode FFN input in one launch instead of
three: each output is bit-identical to its own kernel (`tests/quantize_triple_hip.rs`: random rows, zero blocks, values beyond
the half range, Q8_K ties). **Correction:** the first version of the switch never engaged (its condition required a Q8_0 row that the decode FFN stage does not
make: only Q8_1 and Q8_K are quantised there), and the "+3%" I first recorded was the machine drifting from 42.2 to 43.4 tok/s between
runs. With the condition fixed (`STRATA_FUSE_QUANT=0` turns it off), three interleaved pairs give 43.70 / 43.75 / 43.85 with it against
43.38 / 43.48 / 43.48 without: **+0.7%**, text identical. Run-to-run drift of the same binary on this machine is about +-3% across
sessions, so only interleaved pairs mean anything here. Fusions of this size are worth one or two launches per layer each.

**Two more nulls, interleaved on the converged tier.** (1) Folding the Q8_0 quantisation of the hyper-connection norm
output into `k_hc_combine_norm` (bit-identical, tested; 96 launches less per token): 43.35 / 43.67 / 43.90 fused against 43.78 / 43.88 /
43.85 unfused, i.e. no gain (reverted). Removing a launch is worth about 6 us on paper and almost nothing measured here, so the
launch-count explanation for the decode-step gap to upstream is weak; the GPU is busy about 90% of the step (21.7 of 24 ms), so the
gap is in busy time, not in gaps. (2) The CPU pool restricted to layers with at least 3 or 4 host-resident experts (where the CPU's
79 us beats the link's 46 us per expert): 38.6 and 40.2 tok/s against 41.7 with the pool off; the pool path's per-layer overhead (extra
read-backs, no shared-expert overlap, the join) outweighs a saving that exists in only a quarter of the layers.
So the 17% decode-step gap is not launch gaps, not the kernels' bandwidth, not the tier size, and not the CPU pool as built here;
upstream's busy time per token is about 3 ms lower and I have not located where.

**Upstream's own kernel profile on the same prompts (`rocprofv3`, its engine with `--spec 2`, no MTP).** GPU time 20.9 ms
per token, and its wall time per token (49-51 tok/s, 20 ms) equals it: the GPU is never idle. Structure per layer: `fetch_blobs_kernel`
(2.6 ms/token: its misses are pulled into a device staging area by a kernel, not read in place), `native_gu_multi` + `gr_up_multi` +
`gr_down_staged` + `native_down_multi` (4.1 ms: expert compute from video memory), `wait_flag_ge_kernel` (1.8 ms: its device-side
synchronisation, no host round trip per layer), `native_iq4_xs_mmvq` (3.1 ms), `bf16_f32_mmvf` (1.75 ms, the hyper-connection matvecs).
The same dense IQ4_XS matrices cost the same per call in both engines (grid 81,920: 23.5 us against our 25.8; 49,152: 19.3 against
19.9; the 1,986,560-row output head 626 against 640 us), and the expert side is about 7.7 ms against our 7.1. So the kernels are at
parity; the difference is that our step has about 2-3 ms of idle between kernels (wall 23 ms against about 20 ms of busy) while
upstream's has none. In our trace that idle is the sum of the 3.8 us dependent-launch gaps across about 1,990 launches (the 37 us
"idle between the router and the expert launch" is the gaps of the eight shared-expert kernels in that window, which is why the
decode gate, which only moved the host's part, changed nothing). A launch removed is worth about 6 us if its replacement keeps the
parallelism: the FFN quantisation fusion (one wide kernel) gave +0.7%, the hyper-connection one (an 80-thread serial tail inside a
256-thread block) gave nothing. Closing the gap that way means removing several hundred launches; upstream does it with a
device-driven, graph-captured step. Not attempted in this session.

**Second fusion: the shared expert's gated add inside the routed combine.** `k_combine_pairs_gate` = `k_combine_pairs` then
`k_axpy_silu_gate`, element by element with the same operations (bit-identical, tested, including the zero-gate branch); 48 launches
less per token. With the FFN quantisation fusion, three interleaved pairs: 43.90 / 43.83 / 43.35 fused against 43.52 / 43.25 / 42.90
unfused, **+1.1%**, text identical. Both ride on `STRATA_FUSE_QUANT` (default on).

**Third fusion: the route counting inside the ids publish kernel.** `k_pub_words` now also increments the route counters
(`k_count_routes`'s exact semantics: one atomic add per routed slot) when it publishes the ids of a decode layer, so the separate
counting launch (48 per token, on whenever `expert_adapt_every` is set) is gone. Hit rates per request are identical with and without
(0.817 / 0.810 / 0.819 / 0.818), text identical. Three interleaved pairs with all three fusions on `STRATA_FUSE_QUANT`: 44.17 /
44.23 / 44.27 against 43.35 / (41.35, disturbed) / 43.30: **about +2.0%** together. Converged decode is now about 44.2 tok/s
against upstream's 49-51.

**Fourth fusion: the shared expert's gate and up as one Q8_0 pair launch.** The shared expert's gate/up matrices are Q8_0
(2560 -> 640); a one-column call of the multi-column exact kernel in its PAIR layout (`strata_hip_mmvq_pair_pre`) equals two single-column
launches bit for bit (unit test `a_q8_0_pair_on_one_row_equals_two_single_launches_bit_for_bit`, three shapes). With all four fusions
three interleaved pairs: 43.92 / 44.15 / 44.30 against 43.45 / 43.48 / 43.48, +1.5% (the earlier three-fusion pairs read +2.0% against a
baseline that drifted lower; the fourth adds at most a few tenths). Text and hit rates identical. All four ride on `STRATA_FUSE_QUANT`.

**Fifth fusion: the hyper-connection mix's scaled silu with the Q8_1 row its up matvec reads.** In `hc_mix_rows` (96 per token)
the rank vector went `silu_scale` -> (the up matvec quantising its input to Q8_1 itself) -> up matvec; `k_silu_scale_q81` does the silu
(in place, as before) and writes the Q8_1 row in one launch and the up matvec takes that row (`matvec_pre_q81`). Bit-identical
(`tests/quantize_triple_hip.rs`, four widths, zero/huge values). Three interleaved pairs with all five fusions: 44.73 / 44.55 / 44.95
against 43.38 / 43.55 / 43.55, **+2.9% in all**, text and hit rates identical; this one is worth about +1.4% of it. Converged decode
is now about 44.7 tok/s against upstream's 49-51.

**Sixth fusion: the hyper-connection mix's up matvec, stream sum and inject projection in one launch.** `k_hc_up_sum_inject`:
blocks run column `col` of the mix (the up matvec's four rows `c * e + col`, one per stream, with the small-K Q8_0 kernel's arithmetic
copied row for row, then `k_hc_sum`'s sum on the four results from registers, so the `hc_gate` buffer goes away) and the first
`inj_rows` blocks the inject rows (`k_hc_sum_inject`'s arithmetic). Bit-identical to up matvec + `hc_sum_inject`
(`the_hc_up_sum_inject_launch_equals_the_up_matvec_then_the_sum_inject_launch`, three shapes). Two things went wrong first and are worth
remembering: the inject blocks last in the grid serialised a tail behind 2,560 up blocks (fused 57 us against 19 us separate), and
one thread computing the four double-precision sigmoids in sequence was the rest of it; with the inject blocks first and one
sigmoid per lane the launch takes 20.5 us (the two it replaces take 19.0), so the gain is the launch. Interleaved with all six fusions on
`STRATA_FUSE_QUANT`: 45.23 / 45.45 / 45.48 against 43.48 / 43.55 / 42.65: **+5.0% in all**, text and hit rates identical.
Converged decode is about 45.4 tok/s against upstream's 49-51.

**Seventh candidate, no gain, reverted.** The native Q8_1 row of the normalised streams (97 launches per token) made inside
`k_hc_combine_norm` with a parallel wave tail (each of the 8 waves takes 32-value groups g, g + 8, ...; bit-identical to the separate
quantiser, tested) and read by the down matvec: interleaved 44.15 (one disturbed run) / 45.20 / 44.85 against 43.35 / 43.50 / 43.58,
no better than the six-fusion build (45.2-45.5). A quantiser tail inside a norm kernel costs about what the launch it saves does, even when
parallel; fusions pay when they merge two standalone kernels of similar width (quantise into the preceding elementwise kernel, a sum into
a matvec epilogue), not when they add a barrier and a second phase to a kernel that was already latency-bound.

**Seventh fusion kept: the DeltaNet l2 normalisation inside the conv+gates launch.** For one decode token (36 DeltaNet layers per
token) the blocks of `k_gdn_conv_gates` that cover whole pairs of 128-value q/k heads normalise them after their conv (the squared sums
in double, the tree of `k_gdn_l2_scale_rows` per 128 group, the q scale), so `k_gdn_l2_scale_rows` is gone from the step. Bit-identical to the
conv + gates + l2 launches (`the_conv_gates_l2_launch_equals_the_conv_gates_then_the_l2_scale_launch`, conv output, state, beta and g).
Interleaved with all seven fusions on `STRATA_FUSE_QUANT`: 45.48 / 45.67 / 46.00 against 43.58 / 43.60 / 43.80 (+4.7%); this one is
worth about +0.3%. (A Q8_1 tail inside the combine-norm kernel, tried between the sixth and this one, gave nothing and was reverted.)

**Eighth fusion kept: the gated head norm as the delta kernel's epilogue.** The 128-thread block of `k_gdn_delta_rows_regs` holds
one head's 128 outputs, one per thread, which is exactly what `k_gdn_norm_gate` reads; for one decode token the block now runs that norm
(the squared sum in double with the same tree, the RMS scale, the norm weight, then `sigmoid`/`silu` of `z`) on its own outputs and writes
the normalised, gated row, so the 36 per-token norm-gate launches and the `delta` buffer round trip are gone. Bit-identical to the two
launches, outputs and recurrent state (`the_delta_launch_with_the_norm_gate_epilogue_equals_the_two_launches`, both gate kinds, two head
counts). Interleaved with all eight fusions on: 44.98 (first value disturbed) / 45.77 / 45.75 against 43.27 / 43.02 / 43.30; text and hit
rates identical. Its own share over the seven-fusion build is a few tenths of a percent.

**Ninth candidate, no gain, reverted.** The native Q8_1 row of the delta/norm-gate output (the out projection's input) made
in the delta kernel's epilogue (each wave32 of the 128-thread head block is one Q8_1 group; bit-identical, tested): the fused arm stayed
at 45.77 / 45.80 / 45.65, as with eight fusions (45.75-45.77), against 42.92 / 42.80 / 43.10 unfused. Dropped: 36 launches fewer
per token measure as nothing once the step is down to about 1,300 launches; the remaining gap to upstream is not in launch count at this
granularity. Converged decode with the eight kept fusions: 45.7 tok/s.

**Where the remaining ~9% sits, and what the structural step would buy (analysis from the measurements above).** Wall per token is
about 21.9 ms at 45.7 tok/s; kernel time per token is about 19.5-21 ms (the profile inflates it), upstream's about 20.9 ms of GPU time with
wall equal to it. The gap is therefore roughly 2 ms of idle between our kernels against none in upstream's device-driven step, plus
the expert reads that both engines spend about 6-7 ms on (link-bound at this hit rate). Estimates for the ways to close the idle:
(a) per-segment HIP graphs (a DeltaNet layer's attention-side segment of about 20 kernels has fixed arguments except the publish
kernel's generation word, which needs `hipGraphExecKernelNodeSetParams`): the micro-benchmark gives 3.47 us per dependent kernel
in a graph against 4.08 us on a stream, so about 0.6 us x 1,300 launches, under 1 ms (about +3%), for a large amount of capture and
parameter-update plumbing; (b) a persistent per-layer kernel that runs the attention-side chain with device-side barriers (what
upstream's `wait_flag_ge_kernel` and fused `gr_*` kernels amount to): removes the gaps entirely, but it is a rewrite of the layer
kernels, not an increment; (c) a higher tier hit rate (0.82 against the workload ceiling 0.84, and upstream's 0.83) is worth about +1.5% per
point of misses removed, so about +3% at the ceiling. None of these is a small change, and none has been started.

**Tier knobs on the converged benchmark.** `expert_adapt_every` (tokens between passes) and `expert_adapt_max_swaps`, five-pass
runs, mean of the last four requests (decode tok/s, hit): 128/16 44.9 (0.816); 128/64 44.8 (0.816); 64/32 45.4 (0.817); 256/64 45.9 (0.825);
512/64 46.1 (0.820); 512/128 46.0 (0.820); 1024/128 45.8 (0.814); 256/32 46.2 (0.825). Interleaved, three pairs: 256/32 **46.05 / 46.27 /
46.42 (hit 0.825) against 128/16 46.00 / 45.62 / 45.85 (0.816): +0.9%**. Counts gathered over a longer interval make a steadier signal
(about one pass per 256-token request); the swap cap matters little between 32 and 64. The code default for the cap is now 32;
`expert_adapt_every` is the service's setting (`/etc/strata/strata.toml`, 128 today): **256 is the better value** and is the user's
file to change.

**MTP on the converged build, and what it would take to pay.** With the fused decode step and the adapted tier, `--mtp mtp-q2_0.gguf
--lookup-draft 3 --spec-min-p 0.8` decodes at **26.7 tok/s** (it was 14-17 before today), 92% of drafts accepted (102 of 111); `--lookup-draft 1`
23.9. `STRATA_SPEC_TIMING` for a 256-token request (9.2 s): the CPU draft head (`MtpDrafter`) 3.45 s (154 rounds x 22 ms, 37% of the time),
one-token feeds 2.2 s (95 x 23 ms: plain decode, 46 tok/s), verify windows 3.14 s (59 windows, 169 tokens, 53 ms each, 19 ms per token). The
numbers that matter: (1) a window token costs 19 ms against 23 ms for a plain one, so windows save only about 4 ms per token (0.7 s of
5.6 s); (2) the head costs more than everything the windows save. Even a free head would leave MTP at about 5.75 s against plain's 5.6 s.
To reach upstream's 1.2x from MTP (53 against 44 on these prompts) both must change: the window's per-extra-token cost from about 15 ms to
about 9 ms (dense kernels amortise already, IQ4_XS 31.4 us for one column and 33.2 for two, Q8_0 5.1 and 5.4: the cost is the unfused
n>1 path, whose expert launches are the ADR 0034 grouped kernels at 190-470 us a call), and the draft head from 22 ms to about 3 ms on the GPU.
The head (`mtp.rs`: embedding and hidden projections, three hyper-connection mixes, one attention layer with its own KV, a routed and
a shared expert, the draft-vocab head) is one attention layer of the main architecture plus the projections, so a device port can reuse the
HIP layer kernels; it is a new subsystem of about the size of the layer code and is not started. Order of work if it is: the n > 1
expert path first (a window then costs about 1.4 plain tokens for two), then the head.

**Cheaper windows, first step: the per-token expert path for verify windows (`STRATA_WINDOW_SEQ`, default 8).** For a window of 2 to 8
tokens each token's routed experts now run through plain decode's fused one-token path (pair launch, fused SwiGLU quantisation, down,
combine; ids, weights and input copied into one-row scratch) instead of the grouped tile kernels. Bit-identical to the token-by-token
logits (`a_window_through_the_per_token_expert_path_equals_the_token_by_token_logits`, with and without it). Three interleaved pairs, MTP
`--lookup-draft 3 --spec-min-p 0.8` on the converged tier: **27.18 / 27.23 / 27.75 tok/s against 26.68 / 26.70 / 21.50 (the last disturbed)**, window cost
per token 18 ms against 19 ms, text identical. A real but small gain: a window still costs about 47 ms for 2.6 tokens, so about 15 ms per extra
token remains outside the expert launches (the n > 1 attention, DeltaNet, hyper-connection and head paths are the unfused row kernels;
the rest of the step runs the fused one-token kernels), and the CPU draft head is still 22 ms a round. Next in that order: the
fused one-token kernels for the other n > 1 stages, then the head.

**Where a window's extra tokens go (measured).** In-process cost of `window_residual` by window size on the converged tier with the per-token expert path:
n=1 23.6 ms, n=2 39.8, n=3 50.6, n=4 63.0, so +16, +11, +12 ms per extra token. A kernel-level split of n=4-class windows
(50-59 ms wall) against n=1 steps (20-29 ms) puts the largest difference in one family of Q8_0 small-matvec launches (the
hyper-connection and shared-expert matrices on the multi-column kernel): about 450 launches per window against 141, 11.9 ms against 1.2
(10.7 ms more), then the expert kernels (+8.4 ms for three more tokens, link-bound at about 2.8 ms per token), the 456 `k_copy_at` copies of
the per-token expert path (1.3 ms), the BF16 hc matvec (+1.2 ms), the DeltaNet delta kernel for 4 rows (+1.0 ms), `k_hc_sum` /
`k_combine_pairs` / `k_quantize_q8_k` run as separate launches per token (+1.3 ms). Microbenchmarks of those matrices at 1 to 4 columns
(Q8_0 10240x320 6.9 to 8.7 us, 320x10240 11.8 to 20.2, 2560x640 5.2 to 5.9, 640x2560 6.0 to 8.1) do not explain 26 us per launch, so the
multi-column launches cost more in place (cold weights, other kernels' cache pressure) than hot in a loop; that is the next thing to measure
(`rocprofv3` counters on one window), and the n > 1 hyper-connection and shared-expert stages are where the fused one-token kernels do not
apply yet (they are written for one row).

**The window's dense cost, by launch (`rocprofv3`, n=3-4 windows against n=1 steps).** The extra time is the multi-column exact kernels
(`native_mmvq_multi_kernel`, two rows per block, grid y = the 4-warp block): Q8_0 (hyper-connection up/down and shared-expert matrices) 96 launches
per window at 27.1 us and 5,120-block ones at 14.2 us; IQ4_XS qkv-size matrices 34 launches at 63.7 us (the single-token kernel takes 25.8 us on
the same matrix, the hot-loop microbenchmark gives 40.9 us at four columns), 38 at 32.4 us, 21 at 39.4 us, 11 at 75.2 us, and the output head
1.43 ms against 0.64 ms for one row. Sum about 11 ms a window against about 4.4 ms for a one-token step: the dense work grows about 1.8x for
3-4 tokens instead of staying flat. In place the multi-column kernels run slower than in the hot loop (cold weights, 13.9 MB per large
matrix at about 600 GB/s is already 23 us), so a window's dense cost has a floor near one single-token step (about 4.4 ms) plus the
extra column arithmetic; the kernels sit at about 1.5x that floor. Tuning them (row-block shape, activation staging in LDS, the output head's
four-row case) is a vendored-kernel project with a ceiling of a few ms per window, about 10% of a window; with the CPU head's 22 ms a round it
does not change the verdict that MTP pays only with the GPU draft head.

**The CPU draft head, timed, and the draft vocabulary.** A temporary timer in `MtpDrafter::cell_body` (not kept) split an 11.7 ms draft step into
hyper-connection mix 0.4, attention 2.9 (total), routed+shared FFN 0.9, and the full-vocabulary head 7.2 ms (61%). The runs above had no draft
vocabulary. With upstream's `draft_vocab_en.bin` (`--mtp-draft-vocab`) the head drops to 1.3 ms, the step to 5.7 ms, propose to 10 ms a round (22 before),
and MTP runs **30.95 tok/s (full draft_vocab.bin) / 33.9 (en)** against 26.7 without. Window/min_p sweep with the en vocabulary (4 pairs-worth of last-4 means,
sequential not interleaved): draft 3 min_p 0.5 28.4, 3/0.65 32.1, **4/0.8 33.4** (75 of 89 accepted), 4/0.65 31.5, 6/0.65 30.5. Still below plain decode
(46.3 on this harness), so MTP is not yet a win on this prompt set; the head is now 10 ms a round against 23 ms for a plain step, which a GPU head
would cut to a few ms. Note the en vocabulary is a language-specific subset: drafts for other languages are rejected more often (draft-only, text unchanged).

**Overlapped draft rounds: MTP 33.4 -> 44.6 tok/s.** The draft head runs on the CPU and a round only needs the committed context and the residual rows
before the token just sampled, never that token's own feed. `decode` now (when the drafter says `can_overlap`, accept mode is not probabilistic and
`STRATA_SPEC_OVERLAP` is not 0) proposes on a second thread while the decoder feeds the sampled token, then verifies the drafts against that
feed's logits (row 0) and a window of the drafts alone (draft k against row k-1), the checkpoint taken after the feed. A round that drafts nothing
(129 of 181 in the en-vocabulary run) now costs the plain step alone instead of step plus 10 ms of head; a round that drafts pays one plain feed plus a
window one token shorter. Three interleaved pairs (en vocab, `--lookup-draft 4 --spec-min-p 0.8`): **44.2 / 44.6 / 44.9 against 33.2 / 33.5 / 33.6**,
generated text byte-identical in all six comparisons; `scripts/ci.sh` exit 0 (`Drafter` is now `Send`). Plain decode on the same harness reads
about 46, so MTP is now level with it instead of 28% under; the spent head time is hidden, the remaining loss is the acceptance rate (75 of 89 at
4/0.8) against windows that cost more than the tokens they save (+11-16 ms per extra token). Next: interleaved re-sweep of window and min_p now the
head is off the critical path (a longer head-heavy chain is cheaper than before), then the window kernels.

**Window/min_p re-sweep with the overlap on (two rounds, configurations interleaved, en vocabulary).** draft/min_p: 4/0.8 44.5, 44.7; 6/0.8 43.6, 43.6;
4/0.5 44.9, 44.7; 3/0.8 44.6, 45.5; 8/0.65 43.1, 43.7; 6/0.9 44.0, 44.1 tok/s. Flat within drift (about 1 tok/s): the setting no longer matters, and every
one is level with plain decode (about 46). With the head hidden, MTP can only win if a window token costs well under a plain step; today a window
token costs 18 ms against 23 (see the window sections above), so the acceptance-weighted gain is about zero. The lever is now the n > 1 dense and
grouped kernels, not the head.

**A like-for-like client comparison, and the MTP prompt phase.** The earlier "MTP level with plain" used the server's decode figure. On the bench client's figure (256
tokens, includes time to first token), run on the same prompts: **upstream with MTP (`up.json`, `--spec 4 --spec-min-p 0.5`) 52.5-56.0 tok/s; ours plain 43.4-43.9; ours MTP
34-35** (upstream plain is 43-45 on this figure, so plain decode is at parity on it). The MTP gap was largely the prompt phase: the server fed the MTP prompt one token at a
time with its residual (`step_residual`, about 21 ms a token, 1.7 s of time to first token for 66 tokens against 0.35 s plain). `prefill_residual` now takes the prompt but its last token in
chunks (`HipQwen4::prefill_residual`, one residual download per chunk, `Seq::prefill_residual`, default one token at a time for other backends): time to first token 1.7 -> 0.64 s,
client figure 34-35 -> **39.2-40.6**. The MTP text now equals plain decoding's for both prompts (before, prompt 0 differed from plain: the per-token prompt path and the
chunked prefill are not bit-identical in the KV they leave, and plain decode uses the chunked one). `scripts/ci.sh` exit 0. Remaining gap to upstream MTP (54): the 0.3 s of
time to first token still above plain (the last token and the first round), and a window token costing 18 ms against upstream's much cheaper one.

**CORRECTION: the "MTP 44.6 tok/s" of the overlap section was plain decoding.** The overlapped round passed an empty residual slice to the drafter when the first draft
was rejected (`kept == 0`), `observe_residuals` treats an empty slice as a protocol error and marks the drafter `broken` for the rest of the request, and a broken drafter proposes nothing.
The text stayed identical (drafts never change it), so the identity check could not see it; the spec timing did (9-11 windows in 236 rounds, 28 drafts proposed even at `min_p 0.01`).
Fixed (`kept > 0` guard). Real numbers, client figure (256 tokens, incl. time to first token), same prompts, en draft vocabulary: serial round 30.5 tok/s, **overlapped 36.4-37.1** at
`--lookup-draft 4 --spec-min-p 0.8` (47 windows, 78 drafted, 69 accepted); plain 43.8; upstream with MTP 52.5-56. Sweep with the overlap on: 4/0.5 31.4 (167 drafted, 112 accepted),
4/0.2 22.4, 4/0.01 21.2, 3/0.2 24.6, 4/0.2 without the vocabulary 14.4. Lower `min_p` drafts more and accepts a smaller share (33% at 0.01) and a longer chain's head (about 6 ms a cell) no longer
hides behind one feed (22 ms). So the earlier sweeps ("settings are flat", "level with plain") and the 26.7-33 serial figures before the fix of the empty-slice case are void for MTP;
the draft-vocabulary and prompt-prefill gains stand (they were measured with drafting alive in the serial path). What makes a drafting round pay: tokens per round x plain cost against
feed + window. Today a drafting round (feed 23 + window 33-37 ms for about 2.6 tokens) is break-even with plain decode at 22 ms a token, so MTP only wins with a higher acceptance or a window that costs
under about 1.3 plain steps for 3 tokens (ours 1.6). Plain decode on the client figure is at upstream's (43-45).

**What upstream's MTP round costs, and verify-window overlap.** Upstream's own log for the same prompts (`up.log`): 256 tokens in 3.9-4.3 s decode (60-65 tok/s), drafts accepted 125 of 181 (69%),
which is about 131 rounds of 1.95 tokens, every round drafting, a round about 30 ms against its 20 ms plain step (1.5x). Ours at `--lookup-draft 4 --spec-min-p 0.5` (en vocabulary): 78 windows
and 65 plain rounds, 112 of 167 accepted (67%, the same acceptance), window(2-3 tokens) 37 ms and a feed of 23 ms in front of it. The acceptance is not the gap; the window is: ours n=2 39.8 ms,
n=3 50.6, against upstream's about 30 for 2.4 tokens (about 1.3x a plain step, ours 1.7x), and the draft head costs us 6 ms a cell on the CPU where upstream's is a device layer.
Per drafting round the two structures tie (serial: head + window(k+1); overlapped: feed + window(k)), so the structure is not the lever; the window and the head are.
Verify windows on the per-token expert path now overlap their routed-id read-back with the shared expert (`STRATA_WINDOW_OVERLAP`, default on, bit-identical, same text in 6 of 6
comparisons): window 37 ms against 38-43, 17 against 18-20 ms a token, about 4%; client MTP 29 tok/s at 4/0.5 (above, with the broken round fixed, 4/0.8 gives 37). Open: the n > 1 dense
multi-column kernels (63 us against 33 us for the same matrix at one column in place), about 10 ms of idle inside a window step, and the head (a device port needs a go-ahead as a new
subsystem; cheaper first: the CPU cell is 5.7 ms for about 40 MB of weights, 7 GB/s, so its matvecs are far from memory bound and could be split across threads).

**Null: one `matmul` for the four per-stream `fc_hidden` matvecs of the draft head's `prepare`.** Bit-identical (the 17 `mtp_decode` tests pass) but the client figure at
4/0.8 stayed at 34.7-35.6 against 36.4-37.1 before (drift band, no gain; propose 4.50 s against 4.33 s over 186 rounds): the CPU cell is not bound by that weight read. Reverted. The head's time
sits in the cell's attention and routed-FFN matvecs and in contention with the engine's host threads; a device head is what removes it.

**Why MTP cannot beat plain without a device head (measured).** Client figure, en vocabulary, drafting alive: draft/min_p, serial -> overlapped: 2/0.5 22.4 -> 29.8-32.4; 2/0.8 24.6 (serial);
3/0.65 23.0 (serial); 1/0.5 24.4 (serial); 4/0.5 20 -> 29-30; 4/0.8 30.5 -> 36-37; plain 43.8. A verify window's busy time grows 20.0 -> 43.7 ms for about 2.8 extra rows: expert kernels 12.1 ms
(4.3 ms a row, the same kernels and launch times as the one-token step: this is upstream's cost too, its window of 2.4 rows is about 30 ms = 20 + 1.4 x 7), the dense multi-column kernels 2.8 + 2.1 ms,
DeltaNet 1.1, and idle 7.6 ms from 2,048 more launches (about 15 per extra row and layer, 3.8 us each). Window copies removed (rows reach the kernels in place, window 37 -> 36 ms). What it would take, from
these numbers: a round of 1.4 drafts costs about 37 ms for 1.97 tokens (18.8 ms a token against plain 22) only if the head is free; today the CPU cell is 6 ms (bandwidth-bound: about 250 MB of BF16 weights a cell
at 40-60 GB/s), so a 2-cell chain adds 12 ms serial or loses the overlap's one-feed split. Upstream's head is a device layer. A device head here = BF16 dense matvecs (kernels exist), the
`qwen4exp-mtp` attention layer over its own KV (attention kernels exist for the 12 main layers), the hyper-connection mixes (device kernels exist), a router, and a routed-expert path over **Q2_0**
(ggml id 42, a 2-bit 64-element block: no device kernel yet) for 10 of 512 experts, about 710 MB of expert bytes and 250 MB of BF16 weights: roughly 1 GB of VRAM that the 12 GB test cap does not leave
(the cap is the user's decision), or the experts staged from pinned host memory like the main model's cold tier. It is a new subsystem (kernels, a device cache, rollback of its KV), not started; it needs the user's
go-ahead and a VRAM budget. Cheaper stopgap not built: requantise the draft head's BF16 matrices to Q8_0 at load (half the bytes; draft-only), worth about 2-3 ms a cell.
