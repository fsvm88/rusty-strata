# ADR 0042: non-finite values on the HIP path

Status: accepted (user request: "Idk where NaN come from in some models computations, but we need to understand why and fix it. Perhaps upstream strata already fixed this?"; follow-up to ADR 0041's open item "weight values are not checked at load").

## What was known before this pass
The benchmark sweep recorded one open defect: gpt-oss on HIP produced a non-finite attention output at (CPU tail) layer 21 about once per 70-90 MC requests, and the request then failed with `ModelError::NonFinite` (the device had already been made to fail cleanly by the pass-9 router guard and the pass-11 device-logit gate). The failing prompt was reproducible in that run (`/tmp/opencode/repro_gptoss.py`, seed 0, port 8202) but the root cause was not diagnosed.

## What was found
1. **A single non-finite router logit used to become NaN expert weights.** The exact `k_router` (used by gpt-oss, qwen and mixtral) and the DeepSeek `k_route_ds2` took `max` over raw logits and then divided by `sum`: one `+inf` logit made `max = inf`, every `expf(logit - inf)` NaN and the row's weights NaN, which poisoned the expert output and every later layer. Upstream's `native_router.cu` already hardened this (it replaces NaN probabilities with `-FLT_MAX`); we had ported it only into the fast router in pass 9, not the exact ones. Fixed: non-finite logits are excluded from the max, get probability 0, and the normalisation divides by the finite sum (an all-non-finite row gives the lowest indices with weight 0).
2. **An empty attention row produced 0 * inf.** `k_attention`/`k_attention_sink` took `1/sum` (or `1/(sum + exp(sink - max))`) without a zero check, and the split-attention kernels wrote `-INFINITY` as the "no cells" maximum. A row with no cells (or a merge over empty chunks without a sink) then computed `0 * inf` or `expf(-inf - (-inf))`, both NaN. Fixed with a finite sentinel (`-FLT_MAX/2`, as upstream's `native_flash_attn` uses) and `total > 0 ? 1/total : 0`.
3. **A corrupt MXFP4 scale byte (E8M0 = 255, NaN by definition) became inf/NaN in the weights.** `e8m0_bits` mapped 0xFF to `+inf` and the dequant path to 1.7e38, so one bad block overflowed its row's dot product. Fixed in `block_layout.h` (scale 0xFF = 0) and the MXFP4 dequant branch (0 for 0xFF); the block-layout host test pins it. Since 2026-12-24 the CPU engine does the same (S01-R028; it gave 1.7e38 until then). The scan of item 4 stays HIP only: a corrupt tensor small enough for it is refused there and runs with zeros on the CPU.
4. **Small tensors are now scanned at load.** Norms, biases, routers, sinks and every F32/F16/BF16 tensor up to 64 MiB are checked for non-finite values when the HIP loader reads them, as are the MXFP4 scale bytes of tensors within the same limit; the error names the tensor and the value. A multi-GB matrix is not scanned (the runtime gate and the E8M0 rule cover it), so a corrupt small tensor is refused before any upload.
5. **The split engine names the device layer that produced a bad residual.** Before the CPU tail runs, `HipGptOss` checks the downloaded residual and fails with "the residual from device layer N is not finite (...)", instead of letting the CPU tail blame its own first layer. The same check runs on every decode step.

## Diagnosis switches
- `STRATA_HIP_CHECK=1`: `Hip::debug_check` reads back each checked buffer of the gpt-oss prefill (attention norm/out, residual, router logits/probs/weights, expert act/out) and reports the first non-finite value with its index and the largest magnitude seen. It is a diagnostic, not a gate (it allocates and syncs).
- `STRATA_HIP_POISON=1`: every device allocation is filled with 0xFF (NaN) before use, so a kernel that reads memory nobody wrote fails visibly. A 24-request gpt-oss run under poison (plus `STRATA_HIP_CHECK`) found no uninitialized read once the diagnostic's own padding scan was fixed to the used range.

## What the reproduction runs showed
`repro_gptoss.py` (the 278-token MC sequence, seed 0) was replayed on the post-pass-11 binary four times: 2 x 120 requests with `STRATA_HIP_CHECK=1`, 24 requests under `STRATA_HIP_POISON=1` (stopped early) and 49 requests plain, 313 requests in all: no request failed and no debug check fired. The original run failed at request 71 of 120, so the failure rate on this workload is lower than the recorded 1/70-90 (or the recorded failure depended on the longer generation chains of that sweep). The hardening above removes the mechanisms by which a single non-finite value turned into NaN weights or NaN attention output, and the new load scan refuses a non-finite norm/bias/router/sink outright; the exact failing activation was not captured, and the ADR does not claim it was. One further hypothesis is a hardware contribution: the card has no ECC, the machine has a recorded GPU memory fault and MES timeouts, and a single flipped bit in a weight or KV value would present exactly as this defect (the hardening turns it into a defined selection or a typed request error instead of garbage).

## Gate
`scripts/ci.sh` exit 0 (257 s); the workspace runs 1,877 nextest tests (the device-feature pass 770), of which the HIP suite is 203.

## Alternatives considered
Dequantising and scanning every weight at load (a full pass over 100+ GB per load); clamping every kernel output to a finite range (hides the defect and changes the numerics); leaving the routers as they were and relying on the request-level gate (a single bad logit still poisoned the layer, so the gate only converted a wrong answer into a 503); rewriting the attention merge to match upstream's flash algorithm (a much larger change with its own numerics).

## What would invalidate it
A non-finite value produced by kernels whose inputs are all finite and in a path without a division by a sum or a scale byte (i.e. a genuine arithmetic overflow, which the debug switches would now name); a load that still reaches an upload with a non-finite small tensor; a poisoned allocation read that survives `STRATA_HIP_POISON`.

## Not done / not measured
- The exact failing activation sweep was not reproduced; the failure rate on the replay workload was 0/313 requests.
- The debug switches are diagnostic (they allocate, sync and slow the run) and stay undocumented in the user-facing CLI.
- Big quantised weight matrices are not value-checked at load; the runtime boundary gate and the `DeviceNonFinite` request error are the backstop.
- The router hardening changes the result of a poisoned row from NaN to a defined selection (lowest indices, zero weight); no test asserts the *probability* of the finite entries against a CPU reference for the poisoned case, only that the weights are finite and the non-finite entries get 0.
