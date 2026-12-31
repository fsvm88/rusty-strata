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

## CPU engine

- Qwen3-30B-A3B decode on the 5950X is best with 8 threads on one CCD (not the default: set `cpu_set = "ccd"`); more threads, SMT or the second CCD are slower, and DRAM tops out around 50 GB/s.
- A longer rayon spin before sleeping is worth only about 3% there.

## Code

- The KV quantisers of `strata-vulkan` and `strata-reference` and the scalar against SIMD kernels of `strata-gguf` are duplicated on purpose: the copy is the check.
- The two readings of `add_bos_token` differ on purpose (S02-R020).
