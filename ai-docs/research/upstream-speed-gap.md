# Why our decode speed differs from upstream's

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
