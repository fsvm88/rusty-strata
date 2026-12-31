# Spec coverage after the HIP/wgpu retirement

2026-12-31. Replaces the first, unverified classification. Every requirement that lost its test was checked against the
Vulkan and CPU code, and then restated and tested, marked, or left uncovered. `cargo run -q -p xtask -- spec-coverage`
counts the requirements written in bold; the other marks are written un-bolded and are not counted:

- `(retired, ADR 0061)`: about the HIP or wgpu implementation only.
- `(superseded by ...)`: another requirement or decision replaces it.
- `(informative)`: a measurement, scope or approval note with nothing to test.

Result: 673 of 690 counted requirements have a test; 64 retired, 13 superseded and 23 informative entries are
not counted. A `covers` tag does not mean every clause is asserted: where a clause is known not to be, the requirement
says "Untested:".

## Gaps: live requirements the code does not meet

| Requirement | What is missing |
|---|---|
| S07-R005 | resident KV window (`--kv-resident`); only the HIP engine had it |
| S19-R013 | router sums in the CPU's order; Vulkan is about 2 ulp off, so a near-tie could select another expert (route ids not compared) |
| S19-R056 | IQ2_S projections are not built; F16/BF16 routers are refused; F16/BF16 norms and embeddings not compared (the other forms pass at 24 tokens) |
| S19-R059 | `qwen3moe` Q8_0: 4 tokens of one prompt between 2e-2 and 2.6e-2 where 2 are allowed; cause not established (argmax and the 5e-2 cap hold) |
| S19-R076 | tied Q2_K/Q3_K heads are refused |
| S19-R025, S24-R001 | no IQ2_S (nor IQ3_S, IQ1_M, Q2_0) matvec; no Q4_0 matrices |
| S19-R038 | no device-lost state check at entry points, no bounded waits |
| S19-R065 | no CPU replay after a lost device (the engine reloads instead) |
| S19-R053 | no whole-model memory plan before upload; only a budget under one layer's experts is refused, at load |
| S19-R071, R094 | no layer split between device and CPU |
| S19-R114 | no window logits for the attention-only device engines |
| S19-R153, R155, R159 | VRAM governor: no warm-up before the settle, no late-allocation count, no in-request guard for `qwen4exp` |
| S19-R162 | a swap pass re-reads demoted experts from the file, not the device |

Capabilities already marked retired but equally absent on Vulkan: layer split (S19-R060..R066, S24-R027/R028), releasing the mapped file pages after a load (S19-R172), the layer-split engines and server wiring (S24-R002, R004, R005, R006, which the whole-model Vulkan engines replace), packed
KV for gpt-oss and MLA (S24-R024/R025).

## Queue of large gaps

Item 1 was queued by the user on 2026-12-31. Items 2 to 4 are candidates the user has not picked or ordered. None is
started.

1. **VRAM governor adjustment between tokens** (S19-R159, restated for Vulkan when designed). Today the Vulkan
   `qwen4exp` governor acts between requests only, so another program gets no VRAM back during a long reply. The
   governor has to act at decode steps (and prompt pieces): read free memory, rate-limited, and shrink the expert cache
   below the reserve. The HIP version waited for the device and freed the coldest resident experts, at most every
   250 ms; the replies must not change.
2. Layer split between device and CPU (S19-R071, R094).
3. Resident KV window (S07-R005).
4. Whole-model memory plan refused before any upload (S19-R053).

## What the tests do not show

- Real-file runs after this work: Qwen4 parity (two tokens) and the device top-K A/B only. The other families' tags
  rest on synthetic files.
- S19-R037's binding-range check cannot be reached on the test card; S19-R158's 2 s thread and busy skip are untested.
