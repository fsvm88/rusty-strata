# Lessons

One line each: rules and negative results that still matter for the CPU and Vulkan engines. Lines marked *(HIP)* were
measured on the retired HIP backend; the rule carries over, the number does not.

## Measuring

- Alternate the arms of an A/B back to back; this desktop drifts 5-10% between runs, and another GPU user or a growing desktop VRAM use voids an arm.
- Probe expert kernels with cold weights: a probe that re-reads the same experts runs from the last-level cache and hides real load costs *(HIP)*.
- Sync-bracketed launch probes overpredict what fusion or command replay saves in a pipelined decode *(HIP: predicted +14%, measured +1.5% / -2%)*.
- Reply text depends on which experts the CPU pool and the device take (different summation order), so compare same-text pairs at one configuration.
- A text-identity check cannot see a drafter that stopped drafting; check drafted and accepted counts too.

## Expert placement and host cache

- Never evict an expert that the running layer reads (S19-R171: the device otherwise read zeros, wrong logits and no error).
- Grow the host cache in small chunks: a preload in one chunk per matrix could not be shed under memory pressure *(HIP)*.
- Experts demoted by a swap pass must be staged back into the host cache, or the next request reads them from disk inside its decode *(HIP)*.
- A saved rank-only profile from a short run underfills the device cache; lifetime route counts (`expert_profile_save`) place more of it *(HIP)*.
- Placement uses never-decayed totals blended with the pack profile as a prior (weight 0.5); in a replay of real traffic the blend covered 0.378 of device lookups against 0.302 for the pack profile alone and 0.374 for counts alone, with weights 0.25-1 alike. Adaptive passes use decayed counts.
- Adaptive passes inside a request raise the hit rate but lower decode *(HIP)*.
- Prefetching the next layer's experts from the previous token's routing stages nothing (they are already resident); a next-layer router predicted 65% of misses, yet net decode gained about 1% *(HIP)*.

## Quantised logit gaps

- Before chasing a device-against-CPU logit gap on a quantised file, run the CPU engine against itself with the input
  embeddings scaled by 1 +- 2e-7. Activation quantisation turns one rounding flip into the next layer's error, so the
  drift is large without any defect. Measured 2027-01-01 (real files; device gap against CPU self-drift):
  - `lfm2`, 5-token logits: 3.18e-1 against 2.9e-1 to 3.4e-1.
  - `qwen35moe` 35B, 5 tokens: 7.6e-2 against 7.3e-2 to 8.3e-2.
  - `qwen35` 9B, one 70-token prompt (not the one first reported, which is lost): `prefill` and 70 `step`s both
    3.16e-2 against 3.4e-2 to 4.1e-2, same top-1.
  - `granite`, 2-token logits: 5.8e-2 against 4.4e-2 to 8.9e-2; its top-1 flip (75 for 70, margin 1.6e-2) also
    happens on the CPU under perturbation.
  - `granite`, 5-token logits: 1.24e-1, **just above** the 40-sample CPU maximum of 1.13e-1 (inputs perturbed) and
    1.16e-1 (every layer's output perturbed). Per layer, the device's recurrent state stays within the CPU's envelope
    except for three layers of 35 by under 20%, with no layer where it breaks away.
- Top-1 can differ at a near tie: the 35B's greedy step 1 has tokens 11 and 13 within 8.9e-4 of the logit scale, against
  3.2e-2 of drift. `moe_real` asserts equality, so it can fail there with nothing wrong.

## CPU engine

- Qwen3-30B-A3B decode on the 5950X is best with 8 threads on one CCD (not the default: set `cpu_set = "ccd"`); more threads, SMT or the second CCD are slower, and DRAM tops out around 50 GB/s.
- A longer rayon spin before sleeping is worth only about 3% there.

## Code

- The KV quantisers of `strata-vulkan` and `strata-reference` and the scalar against SIMD kernels of `strata-gguf` are duplicated on purpose: the copy is the check.
- The two readings of `add_bos_token` differ on purpose (S02-R020).
