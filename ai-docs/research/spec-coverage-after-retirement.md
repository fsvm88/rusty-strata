# Spec coverage after the HIP/wgpu retirement

2026-12-31. Replaces the first, unverified classification. Every requirement that lost its test was checked against the
Vulkan and CPU code, and then restated and tested, marked, or left uncovered. `cargo run -q -p xtask -- spec-coverage`
counts the requirements written in bold; the other marks are written un-bolded and are not counted:

- `(retired, ADR 0061)`: about the HIP or wgpu implementation only.
- `(superseded by ...)`: another requirement or decision replaces it.
- `(informative)`: a measurement, scope or approval note with nothing to test.

Result: 672 of 690 counted requirements have a test; 59 retired, 18 superseded and 23 informative entries are
not counted. A `covers` tag does not mean every clause is asserted: where a clause is known not to be, the requirement
says "Untested:".

## Gaps: live requirements the code does not meet

| Requirement | What is missing |
|---|---|
| S07-R005 | resident KV window (`--kv-resident`); only the HIP engine had it |
| S19-R013 | router sums in the CPU's order; Vulkan is about 2 ulp off, so a near-tie can select another expert |
| S19-R056, R059 | quantised parity on the family engines: Q4_K 2.2e-4 and Q8_0 1.3e-1 at one token of `qwen3moe` (cause of the second not confirmed) |
| S19-R076, R078 | tied Q2_K/Q3_K heads are refused; tied Q6_K with Q4_K projections is 3.2e-3 at one token |
| S19-R025, S24-R001 | no IQ2_S (nor IQ3_S, IQ1_M, Q2_0) matvec; no Q4_0 matrices |
| S19-R038 | no device-lost state check at entry points, no bounded waits |
| S19-R065 | no CPU replay after a lost device (the engine reloads instead) |
| S19-R053 | no whole-model memory plan refused before upload; a `vram_budget_mib` under the dense part loads and then fails every request |
| S19-R071, R094 | no layer split between device and CPU |
| S19-R114 | no window logits for the attention-only device engines |
| S19-R153, R155, R159 | VRAM governor: no warm-up before the settle, no late-allocation count, no in-request guard for `qwen4exp` |
| S19-R162 | a swap pass re-reads demoted experts from the file, not the device |

Capabilities already marked retired but equally absent on Vulkan: layer split (S19-R060..R066, S24-R027/R028), packed
KV for gpt-oss and MLA (S24-R024/R025).

## What the tests do not show

- Real-file runs after this work: Qwen4 parity (two tokens) and the device top-K A/B only. The other families' tags
  rest on synthetic files.
- S19-R037's binding-range check cannot be reached on the test card; S19-R158's 2 s thread and busy skip are untested.
