# ADR 0058: `nemochonk` (Mistral 5 Nano) on the HIP engine: dense parts on the device, routed experts behind a governed cache

Status: **accepted; N0 done (routing is skewed, D2/D6 stay; see "N0 result"); interim stage I1 (matvec offload, HIP and Vulkan) built; Q4/S27-R027 warm profiles built opt-in and measured (see "Q4 warm profile and residency policy"); the expert store on by default since 2026-12-26 (see "On by default"); what is open is under "Open work"; N1-N7 not started** (user's decisions on the open questions, 2026-12-24: Q4 first and Q2 after; `strata.service` may be disabled

**Update 2026-12-31 (ADR 0061, queue item 19):** the HIP crate and wgpu backend are gone; the Vulkan offload and expert
store are the only device path. Historical update 2026-12-29 (queue item 2): `nemochonk` is Vulkan-only on the server path
(`--device vulkan` or `--device auto`, which tries Vulkan then the CPU engine). The HIP offload described below is retired;
the HIP crate and its historical measurements here remain for the record. The server refuses `--device hip` on a
`nemochonk` file.
while this work runs; **no fixed VRAM cap, the Qwen4 governor with a 768 MiB reserve**; N0 first; see "Decisions on the open questions"). Original request (user, 2026-12-24: "I don't think we can go further on CPU. Lay out an ADR, based on the learnings from Qwen4, with a VRAM
governor, hit-rate adjustment etc etc. All the bells and whistles of Qwen4 must be there."). Of N1-N7 nothing is built. The figures of the
design sections (D1-D11, "Expected result") are **estimates** derived from tensor sizes and earlier measurements; the sections from "N0 result" to
"Device state: ceiling" hold measurements of the interim stage on the real file, each with its conditions. The new-subsystem question (a device engine for a new arch) is the user's
call and was made in the quote above; the per-step go-aheads still follow the project rules (spec first, tests first, measured).

## Context

- The CPU engine runs the Q4_K_XL file at **6.6-7.0 tok/s** decode and 6.5-8.8 tok/s prefill (S26: `strata bench`, and the server log of the
  first freshbench problems). That is 70-75% of the DRAM ceiling: a token reads about 5.2 GiB (0.87 GiB of routed experts, about 4.3 GiB of
  everything else; sizes from the GGUF header, ADR 0057) and the measured host ceiling is about 50 GB/s (memory-utilisation audit), so about
  9-10 tok/s at best. More CPU work (batched prefill, thread tuning) can move prefill and squeeze decode, but cannot lift decode past that
  ceiling. The user's conclusion: the next step is the GPU.
- **The weight bytes are the opposite of Qwen4's.** From the Q4 header (blocks 3 and 7; the same on all 28 MoE blocks): an expert is only an
  `up` (768 -> 4096) and a `down` (4096 -> 768) matrix, both MXFP4, **no gate matrix**, so 3,342,336 bytes (3.19 MiB) per expert;
  512 experts x 28 MoE blocks = 14,336 experts = 47.9 GB (44.6 GiB, 90% of the file). Per token: 10 experts x 28 blocks = 280 expert reads
  = 936 MB. Everything else is Q8_0 (attention, GDP, dense and shared FFNs, `latent_{down,up}`, indexer, the head) or F32 (router `ffn_gate_inp`
  3072 x 512, the `hc_*` tensors, norms), about 4.3 GiB read per token, which **fits the 13.5 GB cap whole**.
- So the byte count per token is dominated by the *non-expert* weights (4.3 GiB against 0.87 GiB), the reverse of Qwen4-35B-A3B where the
  experts dominate and the expert cache is the whole game. Moving the non-expert part to the device takes a token from about 5.2 GiB of
  DRAM traffic to about 0.87 GiB, and the expert cache then only trims what is left.
- **Structure that Qwen4 did not have** (read from `nemochonk.rs::block_token`/`moe_token`, verified against the code, not assumed): the MoE
  block's *routed* chain (`router`, selection, `latent_down`, every routed expert, `ffn_routed_norm`, `latent_up`) depends only on the
  **shortcut read taken from the streams before the mixer updates them**. Only the shared expert reads the post-mixer activation. So the routed
  chain of block `L` does not depend on block `L`'s GDP/attention mixer: its expert ids are known as soon as block `L-1` has written the
  streams, and it can run beside the mixer instead of after it.
- Hardware and constraints: RX 9070 XT (gfx1201, 16 GB), 62 GiB host RAM (about 54 GiB available), one real-model GPU test at a time.
  **The 13.5 GB cap of the Qwen4 work does not apply to this engine** (user, 2026-12-24): the VRAM governor (D5) keeps 768 MiB free for
  everyone else and uses the rest. `strata.service` (Qwen4-35B-A3B) cannot stay hot next to a 45 GiB expert set; the user allows it to be
  disabled while this is developed (the standing rule against stopping or `pkill`ing it by name is lifted for that, and for that only; a
  PID-targeted kill of test servers stays the rule).
- **Float-order sensitivity is the new risk.** The real file moves its logits by up to 1.4 under a 1e-6 relative nudge of the embedding and
  flips top-1 at 2 of 62 positions (S26). A device path that is only "within tolerance" of the CPU engine would be indistinguishable from
  that noise, so *a bug could not be seen*. Qwen4's lesson (ADR 0043 "Exactness": a 0.68% libm difference in one gate changed the greedy
  text) applies with more force here.

## Decision

Build `HipNemochonk`, a HIP engine for the `nemochonk` arch in `strata-hip` (selected by `--device hip`; `auto` only once measured faster,
see D10), in the Qwen4 pattern: **every non-expert tensor on the device, the routed experts in a governed per-expert VRAM cache backed by
the pinned host LRU and the GGUF mapping, misses computed on the CPU pool beside the device, kernels bit-identical to the CPU engine.**
Each item below names the Qwen4 mechanism it reuses and what changes for this arch.

**D1. Topology: no layer split.** All 40 blocks' non-expert weights, the head, the KV and the GDP state live on the device
(ADR 0035's recurrent engines are the pattern; ADR 0019's layer split, where the CPU takes "the rest", is *not* used: there is no rest).
The embedding table (0.8 GiB, one row per token) stays on the host. Only the routed experts are placed per expert (D2). Sizing, an estimate
from the file: non-expert weights on the device about 4.3 GiB (head included, embedding excluded), KV 12 KiB/token at f16 (0.75 GiB at
64k; the table below, corrected 2026-12-24 from "about 10 KiB"), GDP state about 24 MiB, chunk buffers and indexer scratch unknown (Qwen4's were 1.67 GB). With
no cap, the governor sizes the cache to what the card has free after the 768 MiB reserve and the desktop's own use (Qwen4's measured desktop
use: mean 1.7 GB, p95 3.1 GB): on the 16 GB card that is roughly **7-9 GiB for the expert cache, about 2,300-2,900 of the 14,336 experts,
16-20% by count** (estimate; the governor sets the real number at load, D5, and it moves with the desktop). The earlier figure for a 13.5 GB
cap was 5-6 GiB, 11-13%.

The KV plan has a part that no KV format shrinks: the indexer's raw keys are always F32 (`IndexCache::raw`), attention layers x context x
`attention.indexer.key_length` x 4 bytes. In this file that is 8 x 128 x 4 = 4 KiB a token, 256 MiB at 65,536 tokens. (This model keeps
no pooled keys; Qwen4's cache has them on top.) Keys and values are 8 layers x 1 KV head x (256 + 256) values a token. Computed from the
metadata, not measured:

| KV format | keys and values, KiB/token | with the indexer | at 65,536 tokens |
|---|---|---|---|
| f32 | 16 | 20 | 1,280 MiB |
| f16 | 8 | 12 | 768 MiB |
| int8 | 4.5 | 8.5 | 544 MiB |
| k8v4 | 3.5 | 7.5 | 480 MiB |
| q4_0 | 2.5 | 6.5 | 416 MiB |

Checked in the code: the bytes a sequence reports (`SeqState::kv_bytes`, and `bytes` for the prompt cache's limit) include these keys in
every format. The server makes no estimate of the KV before a load for this model: `max_context` is the configured context. The governor's
estimate for the HIP engines (`kv_bytes_estimate`) has the indexer term, but it counts all 40 blocks as attention layers when a file has no
`attention.recurrent_layers`, as this one: N5 has to count the non-zero entries of `attention.head_count_kv` instead.

**D2. Per-expert placement and the pointer table (reuses ADR 0021 D1-D5, D7, D8 unchanged).** Each routed matrix (`up`, `down`; two, not three)
of a block gets a device pointer table `ptrs[512]`; a slot in a device segment or the expert's host home. Segments, the 256-byte slot stride,
the shrink-without-peak and grow-by-one-segment rules, the single stream as the synchronisation boundary, and the `S08-R015`/`R016` refusals
are inherited as they are. A MXFP4 expert is 3.19 MiB, so a 64 MiB segment holds 20 experts and the 512 MiB default holds 160, about a third
of a block's 512 experts. Segment size gets the same Q9-style measurement as before and is not fixed here.

**D3. Exact kernels first; placement must not change a bit (ADR 0021 D8, ADR 0043 "Exactness").** The device `MXFP4 x Q8` expert matvec, the
`Q8_0` matvec, the F32 router and the `hc_*` read/write/mix, the GDP conv + SiLU + L2 norms + three-step Householder delta rule, the
indexer (LayerNorm with bias, `relu(q.k) * w` scores, top-2048) and the sparse softmax attention are written to produce **the same bits as the
CPU engine's** (`strata-reference` is the oracle, as for the K-quants). Consequences: a miss run on the CPU pool and a hit run on the device
give the same result, so the reply does not depend on placement, the governor's resizes cannot change text, and A/B tests can compare text
exactly. This is stricter than Qwen4's "same-text pairs only" caveat and is what the float-order sensitivity above demands. Any fast mode
(ADR 0029's f16 matrices, split-KV attention) is **opt-in and off**: it may be enabled only after a measurement shows its flip rate on the
real file stays inside the model's own noise (the S26 method), and ADR 0043's split-KV stride result (other softmax order, changed text) is the
reason not to assume it.

**D4. Routed misses on the CPU pool, overlapped with the device mixer (reuses ADR 0043 item 1 and the "misses beside the device" decode).**
The router (`ffn_gate_inp`, F32) runs on the device from the shortcut read as soon as block `L-1` finishes; the ids are read back through a
pinned buffer with an event (ADR 0043's `PinnedFetch`); resident experts run on the device; **missing experts run on the CPU pool from the
host cache while the device runs block `L`'s mixer and the shared expert**, because neither depends on them; the routed output (a 768-wide
latent, 3 KiB) is uploaded and combined with the shared expert at `latent_up`. Qwen4 hid only the shared expert behind the id read-back; here
the whole mixer (GDP or attention, the larger share of non-expert compute) can hide the id read-back and the miss work, which is the main
reason the estimate in D11 is higher than a straight port would give. Whether the read-back stall (28 MoE blocks per token) and the CPU pool
actually hide behind the mixer is **unmeasured**; D11 step N4 measures it before anything is tuned. A miss is computed on the CPU, not read
over PCIe by the GPU: the activations are 768 floats while an expert is 3.19 MiB, and host DRAM (about 50 GB/s) beats PCIe zero-copy; a
zero-copy read is kept as a second path the planner may use when the CPU pool is the busier side, as in ADR 0021's stage 1.

**D5. The VRAM governor (reuses ADR 0056 G1-G4 as built; the one-line summary is theirs).** `device.vram_reserve_mib` (**768 MiB for this engine**, the user's choice; the code default stays 1,024 for the other engines) is
kept free for everyone else; the expert cache is sized at load to `free - reserve - (remaining load-time allocations)`, with
`expert_cache_mib` as an optional ceiling and `device.vram_governor = false` as the opt-out. Load counts the KV of its context and the chunk
buffers before the cache is filled (S19-R160); no device allocation happens after load without a declared size (the test that fails on an
undeclared one carries over); the between-requests sampler (EWMA of the other processes' usage, hysteresis 512 MiB, dwell 30 s, small steps)
and the in-request look-ahead guard with deferred, pass-boundary eviction are the same code paths. `POST /v1/vram` resizes in place (ADR 0021
D10, stage 5). The governor's evictions and growth go through the segment machinery of D2, so a resize costs what it cost on Qwen4 (ADR 0043:
40 ms to grow 637 MiB, 107 ms to shrink 3.7 GiB; re-measured here, not assumed). Because D3 makes placement bit-invisible, the governor's
"emergency eviction may change the reply's bits" caveat does not apply to this engine; the code logs and counts it all the same.

**D6. Hit-rate adjustment: the adaptive tier (reuses ADR 0021 stage 4 and its addenda).** Routing counts per `(block, expert)` come from the
device counters (enabled whenever adaptation or profile saving is on, ADR 0021 D6), decayed (the "count decay" addendum), and every
`device.expert_adapt_every` tokens (the daily Qwen4 setting is 32) the pure `plan_swaps` rule moves the hottest non-resident expert into the
coldest resident expert's slot when its count is strictly higher. A **learned profile** (`device.expert_profile`, saved by
`device.expert_profile_save` after a representative workload) seeds the first placement at load, as the Qwen4 daily driver does with
`q5xl-profile.bin`; the profile for this model is a new asset, produced by D11 step N1 and not shipped until measured on more than one
workload. Cross-block slot rebalancing (ADR 0021 addendum, "design only") stays unbuilt; the same ADR's later addendum measured its ceiling on the real Qwen4 pack, and it is revisited only if N0's curve and N6 say the per-block split is the loss.
Reporting: per-request hits, misses and the device hit rate in the existing expert metrics (ADR 0021 D9); the counters are exact per request.

**D7. The host tiers (reuses ADR 0021 stage 6, `STRATA_HOST_EXPERT_CACHE`).** Three tiers, as for Qwen4: device cache, then the pinned host
LRU, then the GGUF mapping (page cache, then SSD). The host LRU keeps its default limits: **soft 65% of `MemTotal`, hard 85% only below an
80% host hit rate, 2,048 MiB reserve** (the Qwen4 values, which were measured against an IQ3_S set that thrashed at 40%). The consequence for
this model is specific and unmeasured: 65% of 62 GiB is about 40 GiB against a 44.6 GiB expert set, so the Q4_K_XL set does **not** fit the
soft limit, and the page cache would carry the remainder (the CPU engine today holds the whole file in the page cache: 41.5 GB resident
after five minutes of the benchmark). D11 step N5 measures host hit rate and decode at 40 / 45 / 50 GiB host-cache sizes before the defaults
are accepted. The `Q2_K_XL` file (38.3 GB) fits entirely under the soft limit, so the LRU is trivially all-resident there; that is one of
the reasons Q2 stays on the table as the day-to-day file (ADR 0057). PLE streaming does not apply (no per-layer embeddings). The Q5b prefetch
stays off: it measured as a wash on Qwen4 and nothing here changes why.

**D8. Prefill on the device (reuses ADR 0030 GEMM, ADR 0034 grouped expert chunks, ADR 0043 items 6 and 9).** Prompt chunks run through a
batched path: Q8_0 GEMM for the dense parts, the GDP chunk recurrence (a per-head sequential scan; chunked WY is a different float order and
would break D3, so the first version is the exact per-token recurrence batched across heads), batched indexer + sparse attention on the chunk
step with on-device selection, and grouped expert chunks (every expert is read once per chunk, whatever the count of tokens that chose it).
A 256-token chunk touches most of a block's 512 experts, so a chunk streams most of the 44.6 GiB expert set through the host tier: prefill is
**host-tier-bound, not GPU-bound**, and the cache hit rate matters little for it. Estimates (unmeasured): the stream alone is about 1-2 s per
chunk at 25-50 GB/s, i.e. on the order of 100-250 tok/s against the CPU engine's 6.5-8.8. The chunk size is a tunable that N6 measures.
(Addition, 2026-12-26: since the stream costs the same whatever the length, the chunk is the first lever: at the measured 28.7 GB/s the bound is
153 tok/s for 256 tokens and 4,900 for 8,192. `research/rx-9070-engine-comparison.md`; "Open work" 14.)

**D9. Decode speed pass (reuses ADR 0043's list, in the order it paid off).** The method is the one the user set for Qwen4: sub-noise
changes judged as a stack with a single-server paired A/B (16-20 cycles, rotated order). Ported, each checked bit-identical: skipping Q8_0
quantisations nobody reads (worth +7.5% on Qwen4, the largest single item), the paired launches (up and down projection inputs that share an
activation; `beta`/`alpha`), the device GDP gate scalars `g = softplus(alpha x + dt) * a` with a device port of glibc `logf`/`expf` (the libm
difference above is the lesson; this arch has the same gate), host copies of constants (`ssm_a`, `dt_bias`) so the recurrent blocks do not read
them back every token, the warp-parallel packed KV append, the fused `hc` combine + norm, and the shared-expert overlap (extended by D4).
ADR 0052 (decode graph), 0054 (software PDL) and 0055 (K-quant repack) are **proposals that were never accepted or built**; they are not
prerequisites and nothing here assumes them. The MXFP4 expert layout is already close to a GPU-friendly 32-element block, so a repack is
not planned; it would be an ADR of its own if a profile asks for it.

**D10. Server integration and selection.** The engine uses the shared request path (`device_seq.rs`, `DeviceSeq` + `run_request`, ADR 0026)
and the existing config keys (`device.vram_budget_mib` for the dense part, `device.expert_cache_mib`, `device.vram_reserve_mib`,
`device.vram_governor`, `device.expert_adapt_every`, `device.expert_profile[_save]`); no new keys unless a step needs one and records it.
`--device hip` accepts `nemochonk` once N3 passes. **`--device auto` takes the HIP engine for this arch only if it measures at least 1.5x the
CPU engine's decode on the same file and box** (the rule that left `deepseek4` on the CPU because its HIP offload was slower, S24-R010);
until then `auto` keeps the CPU engine and logs why. (Since 2026-12-25 `auto` uses the offload of I1, which passes that rule at about three
times the CPU's decode without an expert store and four with 6,000 MiB of it, HIP before Vulkan (since 2026-12-26) and the CPU when neither loads:
S27-R011.) `wgpu` and `vulkan` keep refusing the arch by name (ADR 0047: Bonsai only). The CPU
engine stays as the fallback and as the oracle.

**D11. Plan (each step a small commit, spec first, tests first, measured; real-file runs one at a time, serial, under the 13.5 GB cap).**
- **N0 Spec and measurement harness.** Write `S27-nemochonk-hip.md` (numbered requirements for D1-D10 and the honesty list). Build the **routing
  trace** for this model on the CPU engine (the ADR 0044 router trace pattern) and run it over the freshbench/freshbench2 outputs and a few
  chat transcripts: the per-block routing histogram and the **hit-rate-versus-cache-size curve** (a pure computation over the trace for the
  count-LFU placement, with and without the adaptive swaps). **Gate:** if the curve at 2,300-2,900 resident experts is near the uniform
  baseline (a hit rate close to 16-20%), decode still gains from D1 (the dense bytes) but the ADR's expert-cache machinery (D2, D6, the learned
  profile) is expected to buy little, and its steps drop to "built only if the curve says so". If the curve is skewed (as Qwen4's was), they
  stay. This is the single cheapest experiment and it comes first because it decides how much of the Qwen4 machinery is worth porting.
- **N1 Exact device kernels, unit-tested against `strata-reference`:** `MXFP4` expert matvec (`up`, `down`, with the squared-ReLU clamp),
  Q8_0 matvec, F32 router, `hc` read/write/mix, GDP conv + gates + Householder step, indexer scores + top-k, sparse attention. Bit-identical
  to the CPU engine's scalar results over random inputs and the real file's tensors.
- **N2 Whole-model device forward, all experts on the CPU pool** (the D1 topology with an empty VRAM cache): synthetic oracle first (the S26
  6-block file, bit-identical to the CPU engine at every position), then the real file: **greedy text equal to the CPU engine over 64+ tokens
  and the S26 six- and 62-token logit checks bit-equal**. Measure decode: this isolates the gain from moving the 4.3 GiB of dense weights.
- **N3 Per-expert VRAM cache** (D2): pointer tables, segments, load-time placement from a profile, then the staged ADR 0021 tests (shrink/grow
  placement, no-peak, refusal on a failed segment allocation) on the MXFP4 shape. Text still equal to N2's at every cache size.
- **N4 Overlap** (D4): ids read-back through the pinned event, misses on the CPU pool beside the mixer; measure how much of the mixer hides.
- **N5 Host tiers and the governor** (D5, D7): host LRU sizing against 40/45/50 GiB; governor G1-G4 on this engine; `POST /v1/vram`; the
  pressure-tool run (a synthetic process growing its VRAM in steps) and the lowest free VRAM against the reserve, as ADR 0056 G5 did.
- **N6 Prefill** (D8) and the **adaptive tier** (D6) with the learned profile; then the **decode speed pass** (D9) by the paired method.
- **N7 Selection and docs:** the `auto` rule (D10), the `strata.service` config template and the swap procedure next to Qwen4, README,
  `architecture.md`, session state; the like-for-like numbers go in this ADR's status.

## N0 result (measured 2026-12-24): routing is skewed, the expert-cache machinery stays

CPU engine, real UD-Q4_K_XL file, `STRATA_ROUTE_TRACE`, 33 requests (11 freshbench coding problems, 11 tasks over this repo's docs and code,
11 general chat prompts, interleaved), temperature 0.7, 320 generated tokens each, context 8,192: 10,527 decode tokens, 2,947,560 expert
reads, 14,336 routed experts (28 blocks x 512). `xtask route-curve`, decode tokens only (`--prompt-lens`); "held out" ranks experts on the
first 16 requests and evaluates on the other 17.

| experts | GiB | uniform | static held out | adaptive (optimistic) | built policy | its uploads per token |
|---|---|---|---|---|---|---|
| 1,000 | 3.11 | 7.0% | 26.4% | 45.1% | 44.5% | 4.8 (15.3 MiB) |
| 1,880 | 5.85 | 13.1% | 39.3% | 59.3% | 58.0% | 6.6 (20.9 MiB) |
| 2,300 | 7.16 | 16.0% | 44.5% | 64.0% | 62.8% | 7.0 (22.3 MiB) |
| 2,900 | 9.03 | 20.2% | 51.2% | 69.9% | 68.4% | 7.3 (23.3 MiB) |
| 4,500 | 14.01 | 31.4% | 65.4% | 81.0% | 79.0% | 7.0 (22.3 MiB) |
| 6,000 | 18.68 | 41.9% | 75.5% | 87.5% | 85.7% | 5.8 (18.3 MiB) |

Recomputed 2026-12-24 from the same trace: `route-curve` had ranked experts of blocks that do not route (count 0) ahead of real unread ones.
One figure of the table moved: adaptive at 4,500, 80.9% -> 81.0%. The 1,880 row (the store at 6,000 MiB) and the last two columns are new:
the replacement of S27-R018 replayed on this trace, from an empty store and one token a call, not a device measurement.

- **Gate: passed.** At 2,300-2,900 resident experts the held-out static hit rate is 2.5-2.8x the uniform baseline, so D2, D6 and the learned
  profile stay in the plan.
- **Per block:** every block is skewed; the 82 most used of 512 experts (16%) take 36-59% of that block's reads (in sample: ranked and counted on the same reads), more in later blocks. An equal
  per-block quota loses almost nothing against a global ranking (44.4% vs 44.5% at 2,300; 50.8% vs 51.2% at 2,900), consistent with leaving
  cross-block slot rebalancing unbuilt.
- **Adaptive swaps** add up to about 20 points over static at these sizes, as an upper bound: the model allows unlimited swaps every 32 tokens. The gap is indicative only: adaptive is evaluated on all 33 requests from an empty cache, static held out on the last 17.
- **All tokens** (prompt included, 21,855) gives nearly the same curve (44.5% / 50.8% static held out; recomputed 2026-12-24, unchanged).
- **Limits:** one run, one seed; a small constructed corpus, not the user's traffic; every reply hit the 320-token cap, so decode is largely
  reasoning text; short sessions only. It says nothing about speed, the host tier or PCIe. Traces, requests and curves:
  `~/src/scratch-strata-oracle/nc-route/` (local, not in the repo; its `curve-*.txt` predate the recomputation above); `run1.counts` there is a route-counts file over prompt **and** decode tokens of this one small corpus; it is not the D6 profile, which needs more than one workload.

## Interim stage I1: matvec offload on HIP and Vulkan (decided 2026-12-24)

The user asked for working HIP and Vulkan paths first, speed later. I1 (spec S27-R006..R011) puts the dense `Q8_0` matrices (about
4.3 GiB read per token) on the device behind the existing `MatvecOffload` seam (ADR 0025) and leaves KV, GDP state, indexer, attention,
the `hc` mixes, the router and every expert on the CPU. It is not D1: each product is a host-device round trip, so it is expected to be
far below the paper figure for a whole-device forward (unmeasured when written). It is bit-identical to the CPU engine by the same test
rule as D3, and it keeps the CPU server path. The Vulkan half supersedes ADR 0047's "Bonsai only" scope for this arch, by the user's
request. N1-N7 are unchanged.

**Built (2026-12-24), measured on the real UD-Q4_K_XL file:**

- 393 dense matrices on the card: 4,265 MiB on HIP, 4,512 MiB on Vulkan (its 36-byte repacked blocks).
- Text identical to the CPU engine's on the probe prompts, both backends; the synthetic `Q8_0` model is bit-identical at every position.
- Decode, one prompt, 128 tokens (single runs, whole-request time): CPU 7.1 tok/s, HIP 11.0, Vulkan 14.7 (grouped; about 11.5 before).
- Parity beyond the probes: the ten benchmark problems finished on Vulkan have the same completion-token counts as an earlier CPU-engine run
  (157 to 1,208 tokens). `spiral_labels` stopped normally at 2,758 tokens on Vulkan.
- **What limits it:** about 100 us per device submission on this queue (measured; polling the fence and pre-recording command buffers did not
  change it). Grouping the products that share an activation halves the submissions; only Vulkan groups (HIP's `matvec_group` is the default,
  one launch at a time; since 2026-12-24 HIP groups them too, S27). Parallelising the shader across blocks was tried and was slower.
- Not covered at that date: prefill was token by token (chunks since 2026-12-24, S27-R016); the `output.weight` product is on the card, the embedding lookup is not.

**Benchmark snapshot (Vulkan, 2026-12-24, partial):** freshbench 7/7. freshbench2 reached 3 of 25 (all passed) before the 60-minute cap
stopped the run: the fourth problem (`odd_pal_parts`) was still generating after about 50 minutes, against 17-133 s for the ten before it.

**The stuck reply (replayed, greedy, capped at 5,000 tokens):** coherent reasoning, then from about token 4,800 the word `start?` repeated
until the cap. llama.cpp, given the same 148 prompt and 5,000 reply tokens, has the same top-1 next token at 98.0-99.8% of positions in
every 500-token band, the loop included, and no miss has a logit gap above 2: the loop is the model's greedy behaviour, not this engine's
or the device's. No sampling or repetition-penalty setting was tried against it. Decode slowed from 14.3 to about 10.5 tok/s over the reply,
so a 25,000-token cap is about 40 minutes for one looping problem. No full freshbench2 figure exists.

**Capped rerun of freshbench2 (same day, label `nemochonk-q4-vulkan-cap5000`; 5,000 tokens per reply instead of 25,000, so not
comparable with other snapshots):** coding 14/15, reasoning 5/6 of the 10 (two replies hit the cap: `odd_pal_parts`,
`late_runner_meetings`), 19/21 in all; the last four reasoning problems were not reached in the 53-minute limit. With freshbench's 6.4 min,
28 of the 32 problems take about an hour: **the two suites do not fit in 1 h on this path, even capped** (about 70 min estimated).

**The four unreached problems (label `nemochonk-q4-vulkan-cap5000-rest`, same cap):** 2/4 (`clock_sixty` and
`dice_total_twelve` hit the cap, 7.5 min each). **Complete at the 5,000 cap:** freshbench 7/7, freshbench2 21/25 (coding 14/15, reasoning
7/10). Measured problem time: 6.4 min (freshbench) + 49.0 + 17.6 min (freshbench2) = 73 min, loads excluded: **the two suites do not fit in
1 h**, and would take longer at the standard 25,000 cap.

**Speed pass (user goal 2026-12-24, "improve performance of HIP and Vulkan path").** Decode tok/s over 128 tokens at shallow depth, one
cached prompt, three runs per arm, real file; every kept change gives the same reply hash and passes the offload and llama.cpp tests.
Phase figures come from `STRATA_PHASE_PROFILE=1`. Start: Vulkan 14.7 (67.5 ms/token: experts 25.5, device 25.8), HIP 9.5 (105 ms: device
58.7).

| Change | Vulkan | HIP | Verdict |
|---|---|---|---|
| Routed experts run while the mixer runs | 14.7 -> 19.7 | 9.5 -> 14.1 | kept |
| HIP grouped submission (one upload and read-back per shared input; 385 -> 201 calls) | - | 14.1 -> 15.4 | kept |
| Fetch 8 `Q8_0` blocks per loop turn in the exact matvec (0.1 MB product 92 -> 60 us on Vulkan) | 19.7 -> 20.8 | 15.4 -> 16.5 | kept (4/16/24 tried: 4 and 16 near, none better) |
| AVX2 `axpy` in the delta rule | GDP 20.7 -> 20.0 ms | same | kept (no token-time change) |
| Offload default: unpinned, 3/4 of the cores (was 8 workers pinned to one CCD; S27-R015) | 20.8 -> 22.4 | 16.7 -> 20.6 | kept (10-14 threads within 1%; 8, 16, 24, 31, pinned layouts worse) |
| `ffn_latent_down` on the CPU | 22.4 -> 23.4 | 20.6 -> 22.5 | kept |
| `F32` matvec reads mapped rows in place | 23.4 -> 23.4 | 22.5 -> 22.6 | kept (`memcpy` ~11% -> <1% of samples) |
| Hyper-connection streams with `axpy` (streams 1.9 -> 0.7 ms) | 23.4 -> 23.4 | 22.6 -> 22.9 | kept |
| Delta-rule heads in parallel (grain 1 and 4 heads; before and after the thread change) | no gain or -3% | no gain | rejected (the pool is busy with the experts) |
| One Vulkan shader workgroup per row, parallel over blocks | 108 -> 159 us per product | - | rejected |
| Vulkan: shader reads and writes host memory directly (no copies) | no change | - | rejected |
| Vulkan: polled fence; pre-recorded command buffers | no change (polling), kept recording | - | polling rejected |
| A second process keeping the card awake | +1% | -17% | rejected (idle power-down is not the cost) |
| `latent_up`, `ffn_shexp` or `attn_gate` on the CPU | worse or no gain | - | rejected |

End of this table: **Vulkan 23.4, HIP 22.9 tok/s.** Register spills: none on this path (RADV shader stats for the exact matvec; HIP
`-Rpass-analysis=kernel-resource-usage`: the three spilling kernels in the library belong to other architectures and were recorded before,
`research/qwen4-profile.md`). Not yet measured: decode past 2,048 tokens, prefill.

**Second round: depth and prefill (2026-12-24).** A 2,624-token prompt, past the indexer's 2,048-cell `top_k`, then 96 tokens of
decode. Same reply hash in every row (`bdfbeb6fc90b`). Start of the round: Vulkan 15.5 tok/s decode, 18.6 prefill; attention 26.8 ms per
token.

| Change | Result | Verdict |
|---|---|---|
| Attention: `F32` cache read in place, heads on a second pool of 4 threads, selection instead of a full sort | decode 15.5 -> 19.4 (HIP 19.9); attention 26.8 -> 15.3 ms | kept |
| Attention heads on the global pool / serial | 17.5 / 17.4 (on the global pool the experts slow from 23 to 30 ms) | rejected |
| Side pool of 2, 6, 8 threads | 18.4, 18.7, 19.3 (4: 19.4) | 4 kept |
| Router and `latent_down` as one CPU group | decode 23.7 -> 21.2 | rejected |
| Delta rule row by row (decay, updates and read in one pass), serial or on the side pool | no gain | rejected |
| Chunked prompts, 32 tokens through each block (S27-R016) | prefill 21.9 -> 30.8 | kept |
| Experts, router, `latent_down` (and dense matrices without a device) by `matmul` | prefill 30.8 -> 35.5 (HIP 27.3 -> 28.4) | kept |
| HIP: one launch per matrix for a chunk's activations | prefill 28.4 -> 47.6 | kept |
| Vulkan: one dispatch per matrix for a chunk's activations | prefill 35.5 -> 48.5 | kept |
| Delta-rule heads on the side pool across a chunk | prefill 48.5 -> 49.5 | kept |
| Chunk of 16, 64, 128 instead of 32 | 48.4, 50.2, 46.3 (HIP 46.2, 47.3, 43.9) | 32 kept |
| `MXFP4` `matmul` decodes each weight block once for all activations (3.2 tokens per chosen expert in a chunk) | prefill 50.3 -> 56.5 | kept |
| Indexer scores on the side pool | attention unchanged (15.2 ms) | rejected |
| Attention: a task takes 4 heads and walks the cells once for them (1, 2, 8 tried) | attention 15.2 -> 12.7-14.3 ms, decode at depth 19.4 -> ~20 | 4 kept |
| Side pool of 8 with 2 heads per task | no gain over 4 and 4 | rejected |
| Prompts on a second pool of 16 threads | prefill 56.5 -> 51.6 (`--threads 16` for everything: 57-58, decode 2-4% down) | rejected |

**Expert cache ceiling (measured, not built).** With only 5 of the 10 chosen experts run (the output is then wrong; only the time counts),
shallow decode goes 23.5 -> 28.0 tok/s, with 1 of 10 to 32.4. This bounds what stage N3 (D2) could give on top of I1 at a ~50% hit rate:
at most +19%, less whatever the device spends on the other half. The delta-rule and device side then limit the token.

Two things to know when measuring this path. Merging the single-token and chunk forms of the routed experts into one function cost 1-2 ms of
expert time per token (more idle scheduling in the pool, same kernel time; cause not found), so they are separate. HIP decode runs at one of
two speeds, about 23 or 20 tok/s (device time 25 or 33 ms per token), for the same binary: the same build measured both on the same day.
The card was idle otherwise and its core clock averaged 1.5-1.6 GHz during the slow runs (memory clock at maximum; the fast state's clocks
were not sampled), so clock management under the `auto` power level is a guess, not established. Compare HIP runs in interleaved pairs.

| Later change | Result | Verdict |
|---|---|---|
| The delta-rule mixer's convolution and norms across a chunk's tokens on the side pool | mixer at prefill 8.6 -> 5.5 ms, prefill 56.5 -> 58.3 | kept |

| Chunk of 32, 64, 96 again with the new kernel, two runs each | 57.5, 58.9, 57.8 (64 doubles the device scratch) | 32 kept; one constant, `offload::BATCH_MAX` |
| Indexer scores on the side pool, measured at 7,024 tokens | decode 18.2 -> 19.6, prefill 50 -> 54 | kept past `top_k` cells |
| Prompt tokens read their own prefix of the attention cache in parallel | prefill 58 -> 62 (2,624), 54 -> 57 (7,024) | kept |
| FFN activation over a chunk on the side pool | 61.7 -> 60.7 | rejected |
| HIP: a dense or shared FFN as one submission with an exact device activation (S27-R017) | decode ~19.8 -> ~20.4 (four interleaved pairs, slow HIP state); 32 fewer submissions per token | kept |

The HIP figures of the first chunk sweep above (46.2, 47.3, 43.9 against 47.6) mix the two HIP speeds and do not compare. The rows for
chunks of 96 and 128 in both sweeps may have run as 64: the server hands the engine 64 prompt tokens at a time unless `--prefill` says
otherwise, and whether it was given was not written down. The sweep of 2026-12-25 below gave it.

**Where the round ended** (2,624-token prompt): prefill **about 61 tok/s on Vulkan and 55 on HIP** (from 18.6-21.9); decode at that depth
about 20 on Vulkan (from 15.5) and 16.5-20 on HIP; shallow decode 23.5 on Vulkan and on HIP about 20 in its slow state, 23 in the fast one
(cause unknown; start of the pass: 14.7 and 9.5). A sampled CPU profile of a prompt puts about 70% of the time in the expert kernels;
decode's experts read about 935 MB a token at about 43 GB/s, near this machine's DRAM ceiling.

**Expert cache on top of I1: built on HIP (S27-R018, 2026-12-24).** A first emulation ran the device's share before the CPU experts and
showed no gain; that was the emulation's fault. 28 MoE layers of 512 experts at 3.34 MB each are 44.6 GiB, so the card holds a
fraction: about 1,880 experts at 6,000 MiB. Routing is local enough for that: over a 7,119-token trace, plain LRU hits 65% at 1,800
slots but replaces 99 experts a token; the frequency-gated form hits 56% and replaces 5 (simulated), and the built store measured
63-88% on the real file. Real file, HIP (slow state), 6,000 MiB against off, same reply hashes:

| | off | 6,000 MiB |
|---|---|---|
| Shallow decode, 128 tokens | 20-23 tok/s | 29.5 |
| Prompt, 2,624 / 7,024 tokens | 57.8 / 54.3 | 80.3 / 75.6 |
| Decode after those prompts, 96 tokens | 18.1 / 15.5 | 23.7 / 22.3 |

Decode alone (store filled by decode only) gave +0.4-3 tok/s shallow and nothing at depth; most of the gain came with the prompt
chunks using the store, which also leaves it warm for the reply. A second HIP stream for the experts was tried and rejected (the
mixer's device time rose from 32 to 38 ms a token and prompts slowed). Delta-rule heads on the side pool added nothing on top.
The `off` figures are single runs or three-run arms of one sitting; this machine's HIP speed has two states.

**The same store on Vulkan (S27-R019), then batched admissions and the fused FFN (S27-R020).** Real file, 6,000 MiB against off,
same reply hashes on every build:

| Vulkan build | Shallow decode | Prompt, 2,624 / 7,024 | Decode after them |
|---|---|---|---|
| Store off | 23.6 | 61.6 / 57.7 | 20.9 / 19.5 |
| Store, one copy submission per half-expert | 28.5 | 71.3 / 68.9 | 20.5 / 19.9 |
| Store, a launch's newcomers in one submission | 29.6 | 77-78 / 72.4 | 21.1-22.2 / 20.5-20.9 |
| Store and fused FFN | 30.0 (24 with the store off) | 84-85 / 79-80 | 21.9-22.3 / 22.2 |

Two bit differences showed up only on the real file, both in the quantisation after the activation: the driver's division, then an
`fma` residual, each one ULP off.

**Parameters swept and left as they were** (real file, mostly one run per arm; differences of 1-2 tok/s are within the run-to-run
spread of this machine):

| Sweep | Result |
|---|---|
| Cache 2,000 / 4,000 / 6,000 / 8,000 MiB, prompt of 7,024 | HIP 66.9 / 73.0 / ~75 / 73.5 tok/s, Vulkan 65.2 / 71.7 / 72.4 / 71.3: flat from 4,000 up (HIP caps 8,000 at 6,071) |
| Threads 8 / 12 / 16 / 24, prompt of 7,024 | 12 best on both (HIP 69.4 / 74.7 / 72.1 / 70.0, Vulkan 66.6 / 72.9 / 68.1 / 67.8); the default matches it |
| Admission margin 0 / 2 / 6 (HIP, 4,000 MiB, one run) | no consistent difference; 2 kept |
| Chunk 32 against 64, two runs each backend | no difference; 32 kept |
| The Vulkan store on the device's second queue | no difference; not kept |

**Register spills and scratch.** None on this model's path: the 19 Vulkan pipelines of the offload and store tests report zero
(`RADV_DEBUG=shaderstats`), and of the 169 HIP kernels in `kernels.hip` the three that spill (`k_gdn_delta_chunk`,
`k_attn_wmma2_part`, `k_route_ds2`) belong to other paths (`ai-docs/research/qwen4-profile.md`).

**Third pass (2026-12-24, after a reboot into kernel 7.3.10; Vulkan, store 6,000 MiB, same reply hashes).** Per decoded token at 7,024
tokens, measured with temporary timers:

| Change | Step, ms per token | Whole model |
|---|---|---|
| GDP convolution lag by lag (vectorises), then channels on the side pool | 3.9 -> 2.4 | decode 20.7 -> 22.4-22.7 with the next row |
| Delta-rule heads of a single token on the side pool (an earlier measurement had found no gain) | 5.7 -> 1.9-2.9 | as above |
| Vector `expf` in the softmax, four values per pass (S27-R022) | attention read 10.1 -> 8.1 | prompt 86.5 -> 89.8, decode 22.5 -> 23.2 |
| Side pool of 4 / 6 / 8 threads | - | prompt 80 / 86.5 / 86, decode equal: 6 |
| Input written into VRAM, output into host memory, event instead of fence (S27-R021) | device 23 -> 21-23 | short context 30.0 -> 32.2, prompt 89.8 -> 92 |
| Attention heads per task 1 / 2 / 4 / 8 | - | prompt 68 / 82 / 88 / 87, decode 21.9 / 22.3 / 22.6 / 21.2: 4 kept |
| Main pool 10 or 8 threads beside 6 or 8 side threads | - | no gain; rejected |
| Polling the fence instead of sleeping on it (two pairs) | none | rejected: the fence itself arrives ~20 us after the data |
| Mixer on the main pool in the 12 blocks without experts (five pairs) | none | rejected: mean difference 0.3 tok/s, both signs |

**Admissions: where their time goes, and staging them on the pool (2026-12-24; store 6,000 MiB, same reply hashes).** Temporary timers,
two runs a backend. "Critical" is the part of an admission by which its block's expert chain ends after the mixer, in % of the model's
wall time: what admissions that cost nothing would save.

| Before the change | HIP | Vulkan |
|---|---|---|
| One admission | ~336 us: copy to the bounce buffer 144, waits 105, API calls 56 | ~675 us: repack and write to the stage 434, waits ~200 |
| Prompt of 2,624 tokens on an empty store: admissions a token, critical | 2.6, 5.8-6.1% | 2.3, 11.4-12.2% |
| A second, different prompt (3,002) | 4.3, 8.2-8.9% | 4.0, 16% |
| Prompt of 7,024 | 1.5, 2.0-2.1% | 1.5, 5.8% |
| Decode at short context, new text | 6.2, 5.6-5.9% | 5.6, 9.6-9.9% |
| Decode after 7,024 | 6.1, 3.5-3.7% | 5.5, 6.4% |

So the waits for the copies, the reason to look, were the smaller part. Tried on both: the pool fills a stage of two halves of four
experts, one newcomer shared out over several tasks, and the copies are queued without waiting. Alternated saved binaries after a
discarded run, tok/s, every run (before / after):

| | Vulkan | HIP |
|---|---|---|
| Prompt of 2,624 tokens, empty store | 95.2, 94.8, 95.0 / 104.6, 101.6, 102.2 | 84.9, 85.4, 85.6, 84.4 / 88.0, 87.0, 86.9, 84.2 |
| Second prompt (3,002) | 74.2, 76.7, 74.7 / 83.2, 81.6, 82.6 | 81.2, 79.4, 79.5, 79.6 / 81.9, 80.4, 80.0, 81.7 |
| Prompt of 7,024 | 92.4, 95.0, 93.0 / 98.7, 95.6, 96.0 | 88.8, 87.7, 88.1 / 87.2, 88.0, 88.1 |
| Decode at short context | 29.4, 28.2, 29.0 / 31.3, 30.2, 30.6 | 30.5, 30.6, 29.9 / 30.5, 30.4, 30.4 |
| Decode after 2,624 | 26.1, 25.7, 24.7 / 27.7, 26.1, 26.3 | 27.1, 27.8, 27.6, 27.3 / 26.9, 26.9, 27.2, 27.3 |
| Decode after 3,002 | 25.3, 25.8, 25.6 / 26.8, 25.4, 26.9 | 27.5, 26.7, 26.6, 26.6 / 27.1, 27.0, 27.1, 26.2 |
| Decode after 7,024 | 24.0, 25.0, 23.8 / 24.4, 24.9, 25.4 | 25.5, 25.8, 26.1 / 25.8, 26.1, 26.2 |
| Verdict | kept (S27-R019) | not kept: within the noise of 1-2 tok/s |

Why HIP gains so little was not measured. The store shares its stream with the mixer there, and the expert chain already waited for its
launch for 15-17% of the time of the first prompt (3% on Vulkan, which has a queue of its own): what the host saves may only lengthen
that wait. A stream of the store's own was not tried.

**The reserve while serving (S27-R025, 2026-12-25).** The store took its memory for as long as the model was loaded, so a game started
later found the card full. Now a guard drops the store between two requests while less than `device.vram_reserve_mib` is free, and lets
it come back after 30 s with room. The whole store goes, because it is one allocation; giving it back in parts was not tried (during a
reply: below). The `Governor` of ADR 0056 was tried as the policy and does not fit: its dwell also runs while there is too little room, so
a game that loads and frees by turns brought the store back on every swing (15 drops instead of 1 in the test).

Real file, store 6,000 MiB, reserve 2,048 MiB, one run a backend; the card's memory in use as the kernel counts it:

| | Vulkan | HIP |
|---|---|---|
| With the store, before / after another process took 2,913 / 1,877 MiB | 11,891 / 14,848 MiB | 12,927 / 14,804 MiB |
| After the drop (at the next 2 s tick) | 8,852 MiB | 8,809 MiB |
| From the drop to the state "on" (the 30 s began at the drop, with the other process still there) | 32 s | 32 s |
| After the next reply | 12,680 MiB, 1,596 experts | 12,930 MiB, 1,878 experts |

The reply was the same with the store, without it and with it again, and no device call failed. The guard costs nothing measurable:
saved binaries before / after, reserve 1,024 MiB, equal room for the store and equal reply hashes in every pair, tok/s, every run (CPU
96-98% idle and the desktop on the card at 14-20% before each arm):

| | HIP | Vulkan |
|---|---|---|
| Decode at short context, order before, after, after, before | 30.5, 24.4, 28.1, 30.7, 30.8, 31.2 / 30.0, 30.7, 30.9, 30.3, 30.2, 30.5 | 31.4, 31.5, 32.0, 32.1, 30.4, 30.8 / 31.0, 31.8, 31.9, 30.5, 31.1, 32.3 |
| Prompt of 2,624 tokens (HIP: a second pair in reversed order) | 76.5, 83.7 / 81.8, 82.7 | 94.2 / 98.8 |
| Decode after it | 21.5, 25.7 / 24.4, 25.1 | 23.6 / 24.8 |
| Prompt of 7,024 tokens, one run | 82.0 / 84.0 | 90.6 / 92.0 |
| Decode after it | 23.1 / 24.5 | 21.8 / 23.3 |

In the single long-prompt runs the new binary came second and was ahead every time; in the one pair run the other way round it was
not, so the lead is the order or noise. The other long-prompt pairs were not reversed. Not measured: a real game, the
speed while the store is dropped, and the guard over a long session.

**On by default, and given back inside a request too (S27-R018, S27-R025, 2026-12-26).** The user's decision: "When the setting is absent,
use the free card memory minus the existing reserve (1,024 MiB by default), and give memory back when other programs need it. An explicit
value is still the upper limit, and 0 turns it off." The choices that follow from it:

- *The guard's 512 MiB also stay free*, so 1,536 MiB by default and not 1,024: a store that fills the card up to the reserve is dropped
  by the first few MiB the desktop takes. The 512 are chosen, not measured. A 24-hour recording of the card's use was to test them; it
  was stopped after 64 minutes, during which our own device tests also ran; it cannot tell those from the desktop, so it answers nothing.
  What there is: in one of the eight runs with the automatic size below, something else took about 450 MiB for a moment (1,087 MiB free at the
  least), and the store stayed; the desktop held 2.2 GB just after a boot and 3.7 the night before.
- *Only with the guard and a free-memory figure that counts other programs.* Without either nothing would keep the store from taking what
  they need. A given size works as before.
- *A look before each pass, every 2 s at most*, instead of a thread: between two passes the request itself does not use the device, so
  the store can go without waiting for a call of its own. One query took 0.05 ms on HIP and 0.004 on Vulkan (medians of 60, 50 ms apart,
  one 0.6 on Vulkan; RX 9070 XT; three more series of 60 gave the same medians, one query of 1.1 on Vulkan), which every 2 s is under 0.01% of the time. The decode speed with and without it was not compared.
- *Prompt passes of 64 tokens at most* with the guard: a longer one could keep the memory for more than the 2 s. 128 was slower on both
  backends anyway, and 256 on Vulkan ("Chunk of 64, 128, 256" below).
- *Not a growing store*: a store that came back small stays so, as before.

Real file, 2026-12-26, no size set against 6,000 MiB, three alternated pairs per backend after one discarded run, reserve 1,024 MiB, about
14,000 MiB of the card free before each load, tok/s (HIP's state was not established):

| | HIP, unset (7,781-7,806 MiB, about 2,440 experts) | HIP, 6,000 (1,878) | Gain | Vulkan, unset (8,021-8,029 MiB, about 2,137) | Vulkan, 6,000 (1,596) | Gain |
|---|---|---|---|---|---|---|
| Prompt of 2,624 tokens | 134.3, 133.2, 136.5 | 127.4, 125.9, 129.3 | +5.6 ± 0.1% | 128.9, 129.9, 129.1 | 125.3, 127.4, 126.3 | +2.4 ± 0.3% |
| Short decode (mean of three replies) | 34.7, 35.4, 35.1 | 33.8, 34.5, 34.8 | +2.0 ± 0.6% | 36.4, 36.5, 36.8 | 36.0, 36.4, 36.7 | +0.6 ± 0.3% |
| Decode after the prompt | 27.6, 28.1, 28.2 | 27.1, 25.8, 27.2 | +4.7 ± 2.1% | 27.5, 26.2, 28.0 | 27.8, 27.7, 27.4 | -1.5 ± 2.2% |
| Decode of the first request | 31.9, 31.1, 31.8 | 29.1, 30.5, 30.1 | +5.7 ± 2.0% | 33.1, 32.1, 32.2 | 30.9, 31.5, 31.1 | +4.2 ± 1.6% |

All replies had the same hashes, 6,000 MiB or not, HIP or Vulkan. The larger store costs about 0.1 s at the first token of the first request
(1.26 against 1.14 s on HIP, 0.89 against 0.80 on Vulkan) and 0.5 s of Vulkan's load (2.7 against 2.2); the server's own memory is the same
(39,822 to 39,932 MiB resident). On a fuller card (12,629 MiB free) HIP took 6,416 MiB, too close to 6,000 to tell the two apart.

One drop and one return on the real file, one run per backend: another process takes 600 MiB at the 60th token of a 256-token reply.

| | HIP | Vulkan |
|---|---|---|
| Least free / free after the drop | 935 / 8,745 MiB | 841 / 8,886 MiB |
| Store gone after the other process began / after the counters showed less than the reserve | 0.32 / 0.20 s | 0.23 / 0.10 s |
| Decode before the drop, after it in the same reply, in the next reply | 33.6, 25.1, 25.2 tok/s | 33.8, 24.4, 25.1 |
| Longest pause between two tokens | 0.04 s | 0.12 s |
| Allowed again after the release (the guard's 30 s of room ran partly before it) | 21.3 s | 21.7 s |
| First and second reply after the return (undisturbed: 32.7 / 34.3) | 31.2, 34.7 tok/s | 32.8, 36.6 |

The replies kept their text. The 0.1 to 0.3 s are luck in part: a request looks every 2 s. A drop so costs a quarter of the decode speed until the
store is back, and a reply that began before it does not get it back. *A partial give-back* (not built) could save part of that quarter when
another program needs little. The tests with synthetic models cover the rest. Not measured: a real game, a long session, how often the
desktop alone causes a drop. Raw (local, not in the repository): `nc-dev/trio/p5-tester/runs-r2-*.txt`, `qtime.txt`.

**CPU misses: repeated quantisation and the nested region (2026-12-24, synthetic only).** Random `MXFP4` weights of the real expert
shape (768 -> 4,096 -> 768, a 128-expert stack read from DRAM), 12 workers, three runs, median µs, with a game on about four or five
cores and the GPU. For that reason there is no A/B on the real file, neither tok/s nor the phase profile; none of the variants is built.

| Variant | One token, 7 misses (base 619, 612, 611) | One token, 10 misses (base 827, 833, 841) | Verdict |
|---|---|---|---|
| Base again (the noise) | 620, 614, 614 | 827, 836, 841 | - |
| Latent quantised once per token (`rows_with`) | 631, 629, 629 | 864, 872, 871 | rejected |
| Serial products in each expert's task (`matvec_seq`) | 939, 938, 941 | 970, 975, 976 | rejected |
| Both | 935, 934, 937 | 967, 972, 974 | rejected |

Quantising a latent takes 2.0 µs and the experts' tasks do it side by side, so sharing it could save about that much per block; why it
came out slower was not looked into. For a prompt chunk (32 tokens, experts that only one token chose; the scratch program is not kept)
the base took 3,634, 3,599, 3,671 µs at 60 items and 8,002, 7,945, 8,112 at 160 (the base again: 3,636, 3,547, 3,656 and 8,025, 7,987,
8,129), sharing the latent 3,716, 3,667, 3,720 and 8,074, 8,038, 8,134, serial products 3,740, 3,696, 3,757 and 8,199, 8,050, 8,264:
rejected too. That form of sharing quantises all 32 latents on one thread before the tasks start, about 64 µs, which is about the whole
loss at 60 items: the figures speak against this form, not against every one. What any form could save is one 2 µs quantisation for
each of the 32-43 single-token experts, spread over 12 workers: less than 10 µs a chunk and block. Sharing it in the grouped `matmul` was not tried: one quantisation is 2 µs for each expert and token.
Output buffers are not reused: no profile was taken that shows allocation cost.

HIP gathers a chunk's inputs once per expert and token (`Slots::launch`) where Vulkan sends each token once. The gather of 320 rows, every
expert of a chunk held, takes 0.11-0.13 ms on the host: about 0.1 ms of a prompt token's ~11 ms over 28 blocks. Its larger upload
(0.94 MiB against 0.09) was not measured. Left as it is.

The side pool now follows the thread setting (S27-R024). The sweep of 8 / 12 / 16 / 24 threads above ran with four side
threads throughout (the limit was raised to six later the same day): 8 workers still get four, 12 and more now get six, and the sweep
was not repeated with them.

A submission costs about 10 us of quantising, 25 us in `vkQueueSubmit` and 95 us until its results are there, 72 us of them GPU
time (timestamps; about 11 ms of a token's 23 ms of device time).

**HIP kernel pass (S27-R023, 2026-12-24, commit `42e2b6f9`; store 6,000 MiB, same reply hashes).** After the reboot HIP was the slower
backend. The exact `Q8_0` kernel loaded and multiplied its bytes one at a time; it now reads words, uses the packed dot product and
converts block scales in hardware (every finite half-precision scale tested against the CPU).

| HIP, real file | Prompt of 2,624 / 7,024 | Decode after them | Short context | Device time per token |
|---|---|---|---|---|
| Before (one run each) | 64.3 / 64.9 | 20.5 / 20.4 | 25.8-27.1 | 33 ms |
| New kernel (two runs) | 86.1, 85.1 / not run | 27.2, 26.7 / not run | 30.7-31.4 | 21.5 ms |
| And no copy kernels: pinned input, output written in place (all later runs that day) | 83-106 / 87-103 | 24.6-29.1 / 25.6-27.6 | 30-37.6 | 16.5-19.2 ms |

The last row's spread is one binary at different times of the day: ~103-106 tok/s in the first runs, 83-88 from the afternoon on, with
no source change that explains it (this morning's binary and the current one gave the same in three alternated pairs). What removing the
copies is worth on its own was not measured in pairs. The memory clock was at its 1,258 MHz maximum in every sample on both backends
and the shader clock about 1,540 MHz on HIP and 1,480 on Vulkan, so clocks did not explain the slow HIP kernel; they were not sampled again
during the fast and slow runs of the last row. First runs after another program has displaced the page cache are far slower (65 / 15 tok/s once): discarded.

Tried in the same pass and not kept: on Vulkan, one shader lane per invocation as the HIP kernel does (prompt 94.8, 95.8 against 96.0,
short context 31.5-32.8 against 33.6-35.3); packed integer keys for the indexer's selection with the attention logits cell by cell (HIP, two
pairs at 7,024: decode 26.8, 26.0 against 26.6, 26.5).

**The external review of 2026-12-24, point by point.** A read-only assessment of `aee94da8` listed seven points; each was checked against
the code and closed by a tester, a developer and a reviewer.

| Point | Holds? | Outcome |
|---|---|---|
| 1. The VRAM reserve is not enforced at allocation | yes, both backends; "every resize" does not apply (the store never resizes) | S27-R018/R019, `8e29f0cb`. Also found: kept Vulkan command buffers grew 439 MiB into the reserve |
| 2. Expert admissions are serialised | partly: the waits are the smaller cost, copying and repacking on the host the larger | Vulkan built (`13eb156d`), HIP within noise and reverted |
| 3. Next ceiling: GDP and attention state on the CPU | at depth only, and only for both together: an estimated 18-21% of a token after 7,024 tokens; each alone, or at short context, around or below 15% | proposed to the user, not built; see "Device state: ceiling" for the assumptions that could turn it and the first experiment |
| 4. `route-curve` counts phantom experts | yes; not in sample (that column was right), only held out and adaptive | `02131c3b`; one published figure moved by 0.1 points |
| 5. The CPU miss path quantises repeatedly; the side pool ignores the thread setting | both true; the first costs nothing measurable | sharing rejected (synthetic), S27-R024 built (`e18e3319`) |
| 6. Health, metrics and failure behaviour | yes | S27-R009/R010, `c2099d30`. Also found: on HIP a failed upload could leave an expert with bad bytes resident |
| 7. Capability limits, tests without FP64, all-logits head | yes; the KV accounting already counted the indexer keys | `94e22ac3` |
| `--device auto`, Q2 | the results it asked to wait for now exist (freshbench2 23/25 on both backends, the same answers, 28-29 tok/s against ~7 on the CPU) | changed on 2026-12-25, with a fallback to the CPU engine (S27-R011). No Q2 file was run on the card; its limits are reported (point 7) |
| Parity on the real file around 2,048 and 7,024 tokens (its order of work, 1) | yes | **closed, by top-1.** After 2,624 and 7,024 tokens the CPU engine, HIP and Vulkan give the same 96-token greedy reply, but all three share the CPU's GDP, attention and indexer, so that does not test those. Against llama.cpp (teacher-forced, top-1) 5,148 tokens are covered, which passes 2,048, and after the 7,024-token prompt llama.cpp has our token as its top choice at 168 of the 169 reply positions (Vulkan reply; the miss has a logit gap of 0.009). No logit distances; one text each |
| Its note on the then uncommitted HIP edits | out of date | `42e2b6f9`: all-scales test, waits after errors |

**The second review and the write-out (2026-12-24), point by point.** Both were checked against the code; state of 2026-12-26.

| Point | Holds? | Outcome |
|---|---|---|
| `VK_EXT_memory_budget` used without enabling it ("high") | no: the query is physical-device-level, which the Vulkan specification allows without enabling the extension | nothing to fix; what the figure means is in S27-R019, tested with another process |
| The reserve is best effort: fixed allowance, no check after the load, nothing while serving | yes | the load counts what the card gives out and warns below the reserve (`41050107`); the guard drops the store between requests (`aa93ce0f`, S27-R025) and inside one (`215978cb`), and `/health` and `/metrics` have the store's state. A program that takes the whole reserve at once can still run out |
| `MXFP4` scale byte 255 differs between CPU and card | yes, corrupt files only | adds 0 everywhere (`a112cd8d`) |
| Vulkan `div_exact` near zero | yes, by reading | quotients under three steps from 0 give 0; both backends checked at the ends of `f32` (`a112cd8d`, S27-R019) |
| Unchecked buffer offsets | yes | `45fd0938`, `cb9628a2` (ADR 0041) |
| Queue parallelism is assumed; a transfer queue for admissions | the store on a second queue made no difference | a dedicated transfer queue was not tried and is not planned |
| Device tests that skip and pass; no real-file script; slots on the real file; llama.cpp at 7,024 tokens; stale headers | yes | S27-R026 (`nemochonk`'s device tests only), `scripts/real-files.sh nemochonk`, 168 of 169 top-1 (`0a354e17`, `b9236841`). Device tests of other models can still skip; a real device fault was never seen |
| Warm profiles, decay 64 against 128, policy by token time | worth measuring | built opt-in; 64 and margin 2 stay ("Q4 warm profile and residency policy") |
| `--device auto` | yes | S27-R011, HIP first since 2026-12-26 |
| Fewer round trips; staging depth, command buffers, head buffer, packed layouts, allocations of the CPU misses | not measured | nothing worth 3%; the head buffer was made smaller ("Round trips and the small Vulkan sweeps") |
| Longer contexts, up to 256K | up to 64k | usable: 19 tok/s after 65,024 tokens ("Long context") |
| MTP with two drafts | not measured | estimated: 15% only with every assumption at its good end ("MTP: an estimate") |
| Looping replies: sampling before anything else | yes | with the file's sampling values both problems were solved with each of three seeds ("Sampling and the two looping replies") |
| The device-state experiment before any port | agreed | done on HIP: a saving of 14-17% at 7,024 tokens ("Device state: the experiment") |

**The third review (2026-12-26), point by point.** A read-only review of the working tree at `a19c0f9d` (`astra6.3_report1.txt`, the user's, untracked),
each claim checked by reading the code. "Queued" names the item in the list below; the outcomes were filled in on the evening of the same day.

| Point | Holds? | Outcome |
|---|---|---|
| F1. A prompt snapshot is copied before the cache refuses it | yes, `cpu.rs` clones the state and `PrefixCache::store` then compares it with the budget; every architecture on the CPU path | **built** (`7ede182d`), with its second half, the cached logits copied on a partial hit (1 MiB here) |
| (found while checking F1) Past the budget nothing is kept | with `f32` KV a snapshot costs 20 KiB a token, so the default 1,024 MiB holds none beyond about 50,000 tokens | measured: a second turn at 65,000 tokens starts after 203 s, with a budget of 4,096 MiB after 3.4 s. The default is now 4,096 (the user's decision) |
| F2. A block without `ffn_norm` runs without its FFN; a draft-layer count of the whole model or more is ignored; draft blocks go to the card | yes, all three; llama.cpp decides by the metadata widths and refuses more than one draft layer. The file in use is not affected | **built** (`c2dd3e1d`); the expert scale and norm keys are now required, as in llama.cpp |
| F3. Expert geometry is not checked by the stores | mostly not: both backends compare kind, sizes, ids and batch on every call and leave a job that does not fit to the CPU, and the loader checks the stacks against the metadata. Missing is only a word at the load when blocks differ in shape | lowered from its P0 and not built: no file with blocks of different expert shapes is known |
| F4. A long run of digits costs quadratic time | yes, `match_tekken` counts the rest of the run for every three digits; request bodies go up to 16 MiB | **built** (`31d95ec4`); 21 kinds of long runs over all 12 pre-tokenizers show no other such case |
| F5. `[THINK]` in an answer opens reasoning again; slot files with a wrong indexer ratio or pooled keys are accepted | yes, both; the first breaks S27-R012 ("the tag anywhere else is plain text") | **built** (`c2dd3e1d`) |
| F6. The packed-key selection: say what a NaN does, test the edges, measure | yes | **built** (`b48a03d9`): a NaN loses to every number; `tests/nemochonk_best_cells.rs` |
| F7. Vulkan: hidden-values buffer; a third logical device while loading | the first is in the working tree; the second holds and costs only the load | the buffer is **built** (`6a7e9d1e`); the third device is left: it lives only for the load, and the test of a card that fills up during a load relies on it |
| F8. A compressed KV cache is converted whole for every token | yes: `as_f32` converts all rows in each of the 8 attention blocks although at most 2,048 are read, 1 GiB of output a token at 64k | **built**: `int8` decode at 32,574 tokens 3.5 -> 22.1 tok/s ("Attention on the CPU") |
| F9. Rewind a verify window instead of feeding it again | yes, the interface exists and this engine does not use it. "MTP: an estimate" already counts it (the kept states). It would also serve `--lookup-draft`, which exists today | **built**, see "Rewinding a rejected window" |
| Its remarks on the MTP runs: one rejection pattern in all rounds, fixed store | yes: the ± there is timing only | more patterns with 10 |
| F10. Several queries in one walk over the indexer keys | yes, prompts only | built, measured, taken out: no gain at 65,024 tokens |
| F11. Profile and counts saved apart; trace files of one second overwrite each other; the header may pass the cap; `/props` names fixed sampling values | yes, all small. Versioned generations are more than the profile needs: both files describe the same model and the counts only rank | **built** (`536ddf51`): the profile is not saved without its counts, traces never share a file, the cap counts the header, `/props` gives what a request gets |
| F12. Shared, segmented snapshots | would work; a new KV storage for every engine on the CPU path | queued at the user's word in a smaller form, 15 |
| F13. The file's sampling values as defaults, with a switch | the same open decision as item 1 | the user decided: defaults for every model, no switch; a temperature of 0 is greedy (S13-R009) |
| F14. A failed wait is taken for a finished one | yes: `sync` and `device_wait_idle` results are dropped before memory is freed. Never seen outside injected faults | **built** (`6a7e9d1e`) for the expert store on both backends, with injected failures; dense products only fall back to the CPU, as before |
| Benchmark habits: stop at the first failed step, assert equal text, freeze prompts, a run under the production policy | yes. The q5 prompt comes from a source file, which did not change during that series | done in the evening's series (they stop at a failed step or another text and refuse a port that is taken). The production policy (no store size, governor on), `a833ad0a`, 7,024 tokens, one run each: HIP 7,360 MiB of experts, prompt 116.5, decode 27.0 tok/s; Vulkan 7,620 MiB, 117.3 and 25.6; the known reply on both, at most 14,769 MiB of the card in use, the desktop's 2,729 included |

**Open work** (1-5 queued 2026-12-26 at the user's word, 6-13 the same day from the third review, 14 and 15 that evening by the user; 1-13 are worked off,
**14a is next**):

1. *Looping replies: measured, see "Sampling and the two looping replies".* The user's decision (2026-12-26): the file's `general.sampling.*` are the
   defaults (S13-R009), for every model.
2. *Long context: measured up to 65,024 tokens, see "Long context".* 128k and 256k are not run (about 35 and 90 minutes a prompt by
   extrapolation).
3. *The injected-work experiment on HIP: done, see "Device state: the experiment".* At 7,024 tokens the port sits on the 15% threshold.
   The recommendation was no port; **the user decided for it** (2026-12-26: 14-17% "is still huge. queue it"). Queued as 14, there behind the prompts since the same evening.
4. *MTP, an estimate: done, see "MTP: an estimate".* **Left for later at the user's word** (2026-12-26). Nothing is downloaded. When it comes up
   again: the rewind it needs is built (10), so what decides is the acceptance rate and the head's own time on the card.
5. *Round trips and the small Vulkan sweeps: done, see the section of that name.* The packed-key selection is built, with 9.
6. *Ask the prompt cache before copying* (F1): **built**; the second turn is timed, see "A second turn at 65,000 tokens". The default budget is 4,096 MiB, the user's decision (S10-R005).
7. *Digit runs in linear time* (F4): **built**.
8. *Loader, reasoning tag and slot file checks* (F2, F5): **built**.
9. *Read only the chosen rows of a compressed KV cache* (F8): **built**, see "Attention on the CPU".
10. *Rewind a verify window* (F9): **built**, see "Rewinding a rejected window".
11. *Several queries in one walk over the indexer keys* (F10): measured, no gain, not kept.
12. *Small ones*: F11 and F7's buffer **built**; F3's notice and F7's third device not, for the reasons in the table.
13. *Failed device waits* (F14): **built**.
14. *Prompts on the card first, then decode* (GDP state and attention on the card; queued by the user on 2026-12-26 for decode's 14-17%, put in
    this order at the user's word the same evening; not started). The reason is `research/rx-9070-engine-comparison.md`: decode is in the
    range of the other engines on this card, prompts are 30-50 times slower than the fastest published figure (112.7 tok/s at 7,024 tokens,
    13.7 minutes at 65,024). Both need the same blocks on the card. HIP first. This is D8 with longer passes; D8's 100-250 tok/s assumed 256
    tokens a pass. In this order, each a commit that can stay alone:
    a. Measure first, build nothing: the time to send all routed experts once (47.9 GB, at least 1.67 s at the 28.7 GB/s measured from pinned
       memory), from pinned memory and from the page cache; the card memory a pass of 1,024 to 8,192 tokens needs beside the dense matrices; the
       host memory left with 44.6 GiB pinned (stop below 8 GB available). Find why the launch behind the borrowed kernels waits for the stream; a
       port has to avoid it. This decides the length of a pass and whether the rest is worth it.
    b. The GDP blocks (32 of 40) for a pass: convolution, delta rule and state on the card, exact against the CPU's order.
    c. The attention blocks (8) for a pass: K, V and indexer keys on the card, then `LayerNorm`, scores and the selection of 2,048. The hard part.
    d. The routed experts of a pass on the card, each sent once a pass, with the store's room lent to the pass. The guard's limit of 64 tokens a
       pass (S27-R025, so that memory goes back within 2 s) has to be solved another way first.
    e. Decode on the same state: measure the 14-17% again before building it (the CPU's attention has become cheaper since, 21.8 -> 18.1 ms a
       token at 65,024).
    f. What the state on the card has to keep working, with b and c, not after them: checkpoints, rewind (S26-R010), prompt-cache snapshots, slot files,
       the CPU fallback after a device error, and its memory in the store's budget and the reserve.
    **Exactness is an open decision of the user.** The rule so far is the same reply, bit for bit, or the CPU keeps the step (D3), and b to d start
    with it. The published fast mode gives that up ("can alter token choices"). If the exact kernels turn out to be what limits a prompt, the choice
    between them and an opt-in fast mode goes to the user with both speeds measured.
15. *Prompt snapshots that share memory* (F12; the user: "Queue it if it makes sense"; not started, after 14, whose state on the card decides what a
    snapshot is). It does, in a smaller form than the review's segmented storage: the checkpoints of one chat are prefixes of its newest snapshot,
    and K, V and indexer keys only grow, so a checkpoint can hold lengths into that snapshot plus its own recurrent state, as
    `LayerCheckpoint` does for a rollback. No new KV storage. First measure what a turn at 64k copies and how much of the budget the
    checkpoints of one chat take. It matters beyond about 100,000 tokens, where 4,096 MiB hold two `f32` snapshots at most.

A speed change stays only if it gives 3% or more on one of these loads, beyond the noise of paired runs, with the same replies.

**Round trips and the small Vulkan sweeps (2026-12-26).** Nothing here reaches 3% of a token or a prompt. Vulkan, store 6,000 MiB:

| Question | How it was looked at | Result |
|---|---|---|
| Staging depth of the admissions: 2, 4 (today), 8 | three alternated rounds, replies equal; prompts of 2,624 and 3,080 tokens | prompts 116.5 ± 1.9, 118.1 ± 2.3, 119.7 ± 0.6 and 94.7 ± 1.7, 96.5 ± 3.1, 96.1 ± 0.7 tok/s; decode 26.7-26.9 and 25.3-25.8. 4 stays |
| `latent_up` at the end of the experts' submission instead of one of its own | arithmetic on the phase logs | at most 1.5-2.7% of a token; not built |
| The indexer's query with the attention projections | the same | about 0.4%; not built |
| Kept command buffers | counted | 393 of about 96 KiB: 37 MiB, room for about 11 experts; kept |
| `Q8_0` packed to 34 bytes a block (36 on the card) | arithmetic | 4.34 against 4.10 GiB of weights, at most about 1.1% of a token; not built |
| `MXFP4` packed as in the file, 17.6% more experts in the same room | the store sweep above is flat from 4,000 MiB up | not built |
| Buffer for the outputs of the eight widest matrices, held twice | counted | one of the two only ever held an FFN's hidden values: 41 -> 3 MiB (`6a7e9d1e`) |
| Allocations of the CPU's experts | `perf` over a decode | no allocator, page-fault or copy symbol in the list, which ends at 0.8% of the samples; `Q8_0` products 30%, `f32` products 21%; not built |

**Sampling and the two looping replies (2026-12-26).** `strata-p5b` (the code of `215978cb`), HIP, store 6,000 MiB, context 32,768, `f32` KV.
"The file's values" are temperature 1.0, `top_p` 1.0 and `min_p` 0.005; the file names no `top_k`, so the server's 20 applied. One run each:

| | Greedy | The file's values, seeds 1 / 2 / 3 (cap 10,000) |
|---|---|---|
| `clock_sixty` | capped at 25,000, no answer | right, right, right (8,466 / 3,626 / 4,729 tokens) |
| `odd_pal_parts` | capped at 25,000, no answer (benchmark runs) | 11 of 11 tests each (6,410 / 8,588 / 7,610 tokens) |

- The greedy `clock_sixty` was run again with its reasoning kept: from about token 3,100 on it writes `-?` until the cap. It is a loop.
- The benchmark's runs were greedy: a request without a seed is seeded from the clock, yet three separate runs have the same token count on all
  32 problems.
- The other way round, the 30 problems that greedy solves, seed 1, cap 25,000: **29 of 30.** `dice_total_twelve` ran into the cap (greedy:
  18,305 tokens). That reply does not loop: it has the right total and is still checking it when the budget ends. The other 29 are right.
  One seed a problem, so this shows that sampling does no broad harm here, not that the two settings score the same.
  Seeds 2 and 3 of it: capped again, and right after 15,755 tokens. So one of three within the cap, where greedy has it at 18,305.
- `clock_sixty` was not compared with llama.cpp. Raw (local, not committed): `~/src/scratch-strata-oracle/nc-dev/trio/q6/out/`.

**Long context (2026-12-26).** Code of `cf823167` plus three timers (scores, selection, heads), store 6,000 MiB, `f32` KV, context 66,560 (8,192 for
the first row), a fresh server and one run a row; the reply is the same on both backends at every length, and the 7,024-token control gives the
known hash with and without the timers at equal speed. The text is the repeated list of the earlier depth runs, which is kind to the store. The
desktop held 2.0-2.1 GB of the card, 3.3 and 4.0 GB in the two 64k rows.

| Prompt | Prompt tok/s, HIP / Vulkan | Decode tok/s | Hit rate, decode | Scores, ms (share of a token) | Selection |
|---|---|---|---|---|---|
| 7,024 | 112.7 / 114.4 | 26.1 / 27.0 | 60 / 56% | 1.6 / 1.7 (4-5%) | 0.8 / 0.7 (2%) |
| 16,184 | 104.0 / 106.1 | 24.9 / 25.4 | 59 / 55% | 3.1 / 3.5 (8-9%) | 1.3 / 1.2 (3%) |
| 32,574 | 94.6 / 91.1 | 22.5 / 21.6 | 59 / 55% | 5.6 / 6.1 (13%) | 2.5 / 2.5 (5-6%) |
| 65,024 | 79.3 / 79.3 | 19.2 / 19.3 | 57 / 53% | 9.6 / 10.2 (19-20%) | 4.7 / 4.6 (9%) |

- What grows is the CPU's scan of the indexer keys. GDP, the device calls, the head and the 2,048 chosen cells' attention stay as they are;
  the experts chain is 15-20 ms.
- At 64k a prompt takes 13.7 minutes. A prompt token costs 10.1 ms at a depth of 8k and 14.6 at 57k, of which attention is 3.0 and 7.4.
- Host memory: 3.8 GB of private memory at 64k, at least 48 GB stayed available.
- **The selection passes the 3% set beforehand, from 16k on.** The scores are the larger share and are bound by reading 512 bytes a cell and
  block; the keys are not to be quantised (that changes which cells are read). In a prompt chunk each token walks all keys on its own;
  one walk for several gave nothing (next section).
- This changes the picture for "Device state: ceiling": its 18-21% holds at 7,024 tokens only.
- Raw (local, not committed): `~/src/scratch-strata-oracle/nc-dev/trio/q10/out/`.

**Attention on the CPU: the rows that are read, packed selection (2026-12-26).** Two changes in `nemochonk.rs`, from "Long context" and the third
review (F8). The logits are those of the code before in 18 combinations of KV format, `top_k` and chunk (1,100 tokens, synthetic), and every pair
below has the same reply.

- *Packed selection:* the 2,048 best cells are selected on 64-bit integers (score, then cell) instead of by comparing cells through a look
  into the scores. One core: 364 -> 62 us at 32,574 cells, 631 -> 88 us at 65,000. A NaN score loses to every number; before, the order was not defined.
- *Chosen rows:* of a KV cache that is not `f32` only the rows some token of the run reads are converted; before, the whole cache, for every run
  and block.

HIP, store 6,000 MiB, a fresh server a row, before (`strata-p5b`, the code of `215978cb`) -> after, tok/s:

| Prompt, KV | Runs a side | Prompt | Decode | Attention, ms a decode token |
|---|---|---|---|---|
| 7,024, `int8` | 1 | 103.0 -> 108.5 | 12.3 -> **22.3** | 52.6 -> 17.3 |
| 7,024, `f16` | 1 | 104.5 -> 106.9 | 15.6 -> **24.8** | 36.3 -> 13.0 |
| 32,574, `int8` | 1 | 74.1 -> **92.3** | 3.5 -> **22.1** | 151.2 -> 12.6 |
| 7,024, `f32` | 1 | 115.6 -> 111.2 | 26.4 -> 26.5 | not compared |
| 32,574, `f32` | 2, order swapped | 94.9, 94.2 -> 96.5, 96.4 (+2%) | 22.6, 22.7 -> 23.6, 23.5 (+3.9%) | 16.2 -> 14.7 |
| 32,574, `f32`, Vulkan | 1 | 95.3 -> 97.9 | 22.1 -> 23.9 | not compared |
| 65,024, `f32`, the committed code | 1 | 84.0 -> 88.3 (**+5%**) | 19.6 -> 20.4 (**+5%**) | not compared |
| the same, with the shared walk | 1 | 83.9 -> 86.7 (+3%) | 19.9 -> 21.2 (+6%) | 21.8 -> 18.1 |
| the same, the walk's source set to one token a walk | 1 -> 2 | 84.8 -> 90.3, 90.1 (+6%) | 19.8 -> 21.2, 21.3 (+8%) | not compared |

So at 65,024 tokens prompts gain 3-6% and decode 5-8%, one run of the old code a series. The commit message of `b48a03d9` names the last row
only. All rows but the committed one were taken before the shared walk (below) was taken out: decode does not use it, the prompt columns did.

- A compressed cache no longer costs speed that matters: decode at 7,024 within 7% (`f16`) and 16% (`int8`) of `f32`, `int8` within 6% at 32,574.
- **Tried and not kept: one walk over the indexer keys for several tokens (F10).** In a prompt the tokens of a task scored 256 keys at a time
  together, so that the keys come from memory once a task. 65,024 tokens, order swapped, without / with: 90.3, 90.1 / 89.4, 89.8. Nothing.
- **Tried and not kept: the products of four queries with one key in one call** (bit-exact, 12-17% less time a product, bound by two loads
  a cycle). Prompts +1.8% at 32,574 (two pairs) and +2.4% at 65,024 (one), decode +1.3%: below 3%.
- **One decode row at 64k is good to about 10% only.** Two runs with the same store work to the last count (hits, misses, admissions)
  read 18.8 and 21.2; the experts on the CPU took 27.0 and 19.3 ms, attention 17.9 and 18.1. Cause not known. Within one series two runs of
  a build repeated within 1%.
- Raw (local, not committed): `~/src/scratch-strata-oracle/nc-dev/trio/r9/out/`.

**Rewinding a rejected window (2026-12-26, S26-R010).** `--lookup-draft` checks its drafts in one pass; when one was wrong, the state went back
to a copy and the kept tokens were fed again. Now the window keeps what the delta rule needs, and only that rule runs again. Same text in every
run. HIP, store 6,000 MiB, governor off, greedy, decode tok/s:

| Reply | Plain | 3 drafts, before -> after | 7 drafts, before -> after | Rejected windows |
|---|---|---|---|---|
| A code edit in full, 3,038 tokens | 28.9, 29.6 / 29.3, 29.2 | 30.6, 30.7 -> **34.3, 34.2** | 32.3 -> **35.8, 35.4** | 252 (218 with 7): 11.0 -> 0.6 s of about 99 |
| The same, its first 400 tokens | 29.6, 30.4 / 30.8, 30.7 | 28.8, 28.9 -> 31.5, 31.3 | - | 25: 1.1 -> 0.06 s |
| A code review, 400 tokens | 29.2, 29.7 / 29.2, 29.1 | 28.3, 28.9 -> 30.4, 31.1 | - | 30: 1.5 -> 0.07 s |
| JSON, 400 tokens | 29.6, 31.1 / 31.0, 31.1 | 29.4, 29.6 -> 30.5, 31.5 | - | 20: 0.8 -> 0.05 s |
| Prose, 400 tokens | 29.7, 31.2 / 31.1, 32.0 | 28.9, 28.9 -> 28.9, 30.2 | - | 18: 0.65 -> 0.04 s |

("Plain" is the older / the newer build.) So drafts save 15% (three) or 18% (seven) of the time on an edit, are about even on a review and JSON and still
cost a little on prose. The option stays off by default; one edit prompt is all that was measured. An MTP head would use the same path; its
estimate above counted a rewind already. Vulkan runs the same code and was not timed.

**A second turn at 65,000 tokens, by prompt-cache budget (2026-12-26).** HIP, `f32` KV, first turn 65,028 tokens (736 s), then a short
question. Same reply; one run each:

| `model.prompt_cache_mib` | Taken from the cache | First token after | Least memory available |
|---|---|---|---|
| 1,024 (the default then) | 49,152 tokens, an earlier checkpoint | **203 s** | 52.2 GB |
| 4,096 | 65,028 | **3.4 s** | 49.4 GB |

A snapshot takes 20 KiB a token with `f32` KV, so the default holds none beyond about 50,000 tokens and every turn of a longer chat computes the
rest again. **The default is 4,096 since the same day** (the user's decision; S10-R005 says why not 8,192); `f16` KV halves
a snapshot's K and V, not the indexer keys.

**Open costs at depth, second pass** (7,024 tokens, per token, not additive because they overlap): the GDP delta-rule blocks about 19-22 ms,
the CPU experts that miss the cache 17-21 ms, device round trips about 21-24 ms in 149 submissions, attention on the CPU about
13 ms. Moving attention and KV to the card, or the routed chain's remaining parts (ADR 0058 N1-N7), is not built.

**What is left of a token, and why it stays (2026-12-24).** Most rows have a measured ceiling, a paired run or a sweep, as named; what was
not measured, and the one cause not found, are said. The shares overlap and do not add up.

| Remaining cost | Evidence | Why it stays |
|---|---|---|
| CPU experts that miss the store (17-21 ms a token at 7,024) | store sizes 2,000-8,000 MiB: flat from 4,000 up; threads 8-24: 12 best; sharing the quantisation and serial products: slower (synthetic) | the experts are 44.6 GiB and the card holds about 6; what one task does is not what limits it. The adaptive policy itself was compared in simulation only |
| Admissions to the store | free admissions would save at most 3.5-3.7% (HIP) and 6.4% (Vulkan, before its change) of decode after 7,024 | Vulkan's change is built; HIP's gave nothing outside the noise |
| Device round trips (~150 submissions a token) | polling the fence, the second Vulkan queue, a second HIP stream: none, none, slower | fewer trips need the state on the card, the next row |
| GDP state and attention on the CPU | ceiling: 18-21% at depth if the experts chain does not get longer, about nothing if it does | proposed to the user, not built ("Device state: ceiling") |
| Products on the card | HIP: S27-R023; Vulkan: one lane per invocation, slower; no spills on this path | the memory clock was at its maximum. For one token no further variant is known that was not tried; a prompt's chunk read the weights once for every token, which was found and changed on 2026-12-25 (next section). The share of the card's bandwidth in use was not measured |
| Gathering a chunk's inputs (HIP) | 0.1 ms of a prompt token's ~11 | too small |
| CPU steps of attention | vector softmax built; heads per task and packed selection keys swept | what remains is the row above ("GDP state and attention") |
| HIP's speed varying between hours (prompt 83-106) | same binary in three alternated pairs: equal. The slow state also comes and goes on an idle card without a video player | cause not known. Most of it was waiting for the old `MXFP4` expert kernel, which prompts no longer use (2026-12-25, "The rest of a prompt token") |

**Prompts: one read of the weights for several activations (2026-12-25).** A chunk's dense products ran one activation at a time on the
card, each reading the whole matrix again: 3.24 GiB of weights a prompt token (the head, which only the last token needs, not counted).
Now Vulkan takes four activations an invocation (S27-R008) and HIP eight a thread (S27-R023), with accumulators of their own, so the
bits stay. Decode's own path is as before. Real file, store 6,000 MiB, context 8,192, card idle (0-1% busy before each run), one discarded
run before each prompt series, second pair in reversed order, base (`4037e4d8`) / new, tok/s; all replies have the known hashes:

| | Vulkan | HIP |
|---|---|---|
| Prompt of 2,624 tokens | 101.0, 102.1, 104.3 / 109.4, 110.3, 109.5 (+7%) | 101.9, 102.5, 103.9 / 109.2, 108.6, 110.7 (+7%) |
| Decode after it | 26.6, 26.8, 27.4 / 26.7, 26.3, 26.8 | 29.5, 28.2, 28.2 / 28.2, 27.9, 28.3 |
| Prompt of 7,024 tokens, two pairs | 95.3, 95.3 / 102.1, 103.9 (+8%) | 101.4, 101.5 / 108.0, 109.0 (+7%) |
| Decode after it | 25.5, 25.4 / 26.7, 25.5 | 28.2, 27.7 / 28.0, 26.7 |
| Short context, mean of three replies a server start (three pairs, no discarded start) | 32.9, 33.3, 33.9 / 34.2, 33.8, 32.7 | 37.2, 36.4, 37.0 / 37.6, 37.0, 36.8 |

Two earlier series are not counted. With a video player open (the card about 7% busy before each run), prompt of 2,624: Vulkan 103.1,
102.7, 102.6 / 108.4, 109.9, 107.8, HIP 84.2, 84.5, 84.1 / 89.3, 89.2, 90.1. The same HIP binary gave 84 beside the player and 102-104
after it was closed, Vulkan 101-104 both times; this was first read as the player's doing, but HIP was later seen in the same slow state,
and leaving it, without a player (section after this one). And the first series at 7,024 tokens, without a discarded
run, the player closing in the middle of the Vulkan half: Vulkan 91.8, 97.8 / 101.8, 102.0, HIP 90.1, 101.8 / 108.0, 108.7.

What was tried, 32 activations on cold weights, median microseconds a call (Vulkan: random weights, submission to fence; HIP: real
weights, the whole call), `gdp_in` / `gdp_o` / shared `up` / shared `down` / `latent_up`. These are the prototype's figures on the idle
card; none of the variants spills or uses scratch.

| Variant (activations at once, blocks fetched ahead) | Vulkan | HIP |
|---|---|---|
| 1, 8: before | 958 / 122 / 222 / 216 / 92 | 1,183 / 142 / 280 / 270 / 105 |
| 1, 8, the rows on the second axis of the dispatch | 640 / 115 / 210 / 198 / 87 | - |
| 1, 8, the new kernel's form | - | 1,282 / 153 / 324 / 285 / 110: rejected, so the rest runs in the old kernel |
| 2, 8 | 517 / 94 / 137 / 139 / 77 | 758 / 123 / 205 / 205 / 95 |
| 4, 8 | 324 / 90 / 129 / 134 / 75 | 600 / 116 / 178 / 178 / 92 |
| 4, 4 | 358 / 86 / 123 / 123 / 73 | 621 / 116 / 178 / 177 / 93 |
| 4, 4, the rows on the second axis | **260 / 82 / 117 / 117 / 70: built** (96 VGPRs) | - |
| 8, 8 | 265 / 94 / 135 / 147 / 77 | 767 / 127 / 209 / 212 / 97 |
| 8, 4 | 267 / 93 / 133 / 147 / 77 | **585 / 116 / 174 / 174 / 92: built** (87 VGPRs) |
| 16, 4 | 304 / 107 / 158 / 182 / 84 | - |

The two rows below were measured with the player open.

| Also tried in the prototype | Result | Verdict |
|---|---|---|
| CPU experts: a new `MXFP4` kernel for four and eight tokens at once | one expert from RAM 1.04x at 2 tokens, 1.19x at 3, 1.35x at 4, 1.33x at 8; prompt of 2,624 +0.7% on Vulkan, -0.3% on HIP | not built: under the 3% set beforehand. After the store took its share, 61-65% of the CPU experts' time is experts that one token chose, 4-5% those of four and more |
| Chunk of 64, 128, 256 with the new products (`--prefill` 128 and 256 for the last two) | Vulkan 106.5 and 104.9 (beside other load), 104.2 and 104.4, 83.0 and 85.0 against 109.0 and 110.3 at 32; HIP 84.2 and 84.3 (other load), 82.3 against 89.3, 256 not run | 32 kept: the experts get cheaper (3.7 -> 2.5 ms a token at 256), but the router, `latent_down`, the store and the read-back cost more |

The rest of a chunk that is not a multiple of four (Vulkan) or eight (HIP) goes through the kernel for one activation. The unit tests
cover it, for every number of activations from 1 to 32. So do the timed prompts and their known hashes: the server cuts a prompt at its last
turn, so 2,624 tokens arrive as 40 times 64, 51 and 13, and 7,024 as 109 times 64, 35 and 13, which leaves chunks of 19, 13 and 3. What
a rest costs on its own was not timed. Verify windows of prompt lookup are such small batches.

The same HIP launch serves every architecture that sends several rows through one `Q8_0` matrix: `qwen4exp` first, the other Qwen
families, `gpt-oss`, `deepseek2`, `gemma4` and the hybrids. It is tested for 1 to 19 rows, padded strides and one activation for all rows
(`rows_hip`), and the synthetic suites of these architectures pass. Which of them reach eight rows of a `Q8_0` matrix in practice was not
checked, and their speed was not measured with this kernel. Two real files gave the same greedy replies on HIP with both binaries
(Qwen4-35B-A3B UD-Q5_K_XL and Ternary Bonsai 27B, prompts of 36-1,129 tokens, 160 tokens each; whether they reach this launch with eight
rows was not looked at).

**The rest of a prompt token (2026-12-25).** After the change above, a prototype with timers gave where a prompt token's time goes, in ms a
token over full chunks of 32 (prompt of 2,624, one run each, HIP in its slow state; the experts chain and the mixer overlap):

| | Vulkan | HIP |
|---|---|---|
| All blocks | 8.51 | 10.45 |
| Experts chain | 6.51 | 8.51 |
| - router product / `latent_down` product (CPU) | 0.41 / 0.75 | 0.39 / 0.80 |
| - choice of the experts, on one thread | 0.68 | 0.71 |
| - CPU experts | 3.65 | 3.23 |
| - store: admissions / launch / wait for it | 0.44 / 0.12 / 0.36 | 0.65 / 0.37 / 2.17 |
| Mixer and shared FFN of the MoE blocks / mixer of the others / `latent_up` | 5.77 / 1.13 / 0.35 | 6.67 / 1.09 / 0.27 |
| Inputs of the dense device calls | 1.52 | 0.14 |

An expert the store holds is asked for by 4.8 (Vulkan) and 4.5 (HIP) tokens of a chunk, and both backends read it again for each.
Three changes passed the limit set beforehand (more than 3% of prompt speed, no decode loss above 1%), and are built. For k alone the
prototype showed -1.7% in decode, in HIP's fast state; it was accepted because a token alone keeps its launch and because the set as built
lost nothing in its own pairs, which HIP ran in the slow state (below):

- **q, Vulkan (S27-R021):** the inputs are quantised with AVX2 straight into the mapped buffer. One CPU thread did it before, through
  vectors, at 3.56 ns a value against 0.30.
- **r, both (S27-R016):** the choice of a chunk's experts is shared out over the CPU pool, one task a token. It is
  the CPU engine's code, so `--device cpu` takes its prompts that way too: 20.7, 20.7, 20.8 -> 21.0, 21.0, 21.0 tok/s on a prompt of about 620
  tokens (three pairs, 2026-12-25, later), decode unchanged.
- **k, HIP (S27-R018):** the `MXFP4` expert kernel for several tokens reads words instead of bytes, and an expert once for up to four tokens
  (151 VGPRs, no spills, no scratch).

Real file, store 6,000 MiB, context 8,192, no video player or game, a browser open; before each run the CPU was at least 91% idle and the
card at most 20% busy (samples of a second). Rounds of the first series 1, 2 (reversed), 3 after one discarded run; the others in pairs,
the second reversed, without a discarded run. tok/s; base is `83575ac2`; every reply has the known hash. **HIP's base was in its slow state
in every run here** (87-92; 102-110 when fast), so its gains are those of the slow state.

| | Base | q (Vulkan) | q, r | q, r, k: built |
|---|---|---|---|---|
| Vulkan, prompt of 2,624 | 106.8, 109.0, 108.1 | 111.5, 110.4, 114.7 (+4%) | 118.5, 120.0, 121.9 (**+11%**) | k is not on this path |
| Vulkan, decode after it | 27.1, 25.9, 25.8 | 26.5, 26.8, 28.7 | 26.9, 26.2, 26.8 | |
| HIP, prompt of 2,624 | 88.6, 86.7, 87.6 | - | 91.7, 91.6, 92.9 (+5%, from r) | 116.8, 115.3, 114.5 (**+32%**) |
| HIP, decode after it | 26.8, 26.8, 27.0 | - | 26.6, 26.6, 27.7 | 26.4, 26.9, 27.6 |
| Vulkan, prompt of 7,024 / decode after it | 95.5, 98.8 / 21.1, 24.4 | - | - | 115.5, 112.8 (+18%; +14% in the second pair) / 26.6, 26.0 |
| HIP, prompt of 7,024 / decode after it | 90.1, 89.8 / 26.0, 26.4 | - | - | 112.5, 110.2 (+24%) / 26.2, 25.6 |
| Vulkan, short context, mean of three replies a start | 32.6, 34.6, 32.8 | - | - | 33.8, 34.6, 34.7 |
| HIP, short context, two series of three pairs | 31.9, 32.1, 32.4; 31.4, 31.4, 31.7 | - | - | 32.5, 32.2, 32.2; 31.1, 31.5, 31.7 |

The first base run at 7,024 on Vulkan is slow in decode too (21.1), so the second pair is the better figure there. A second
set of pairs, by the tester of this change, again with HIP's base slow (mean and standard error of the pairs):

| The set as built against the base | Prompt | Decode |
|---|---|---|
| HIP, 2,624 tokens, four pairs | +33.7 ± 0.7% | +1.1 ± 1.3% |
| HIP, 7,024 tokens, three pairs | +24.5 ± 0.8% | +0.5 ± 1.0% |
| HIP, short context, five pairs | - | 0.0 ± 0.4% |
| Vulkan, 2,624 tokens, three pairs | +11.4 ± 0.4% | +5.4 ± 2.0% |
| Vulkan, 7,024 tokens, one pair | +13.6% | 23.9 / 25.3 tok/s |
| Vulkan, short context, three pairs | - | +4.1 ± 2.5% |

So no loss in decode was found; the -1.3% of the two HIP pairs at 7,024 tokens in the first table did not come back. In HIP's fast state
the built set was measured later the same day (as `aa5e415c`, which has the Q4 changes too; no profile set), three pairs: prompt of 2,624
tokens +15.0 ± 0.4% (114.5 -> 131.7 tok/s), decode after it +1.5 ± 0.8%, short decode -0.2 ± 0.6%. The prototype, before that, on the same
prompt: base 110.3, 110.7, 110.3, with r, k and one change that is not built (a, below) 126.9, 129.3, 128.0 (+16%), decode 28.5, 28.9,
28.4 / 28.8, 29.7, 28.5; k alone 108.1, 117.0, 118.8, decode 28.0, 27.9, 28.4.

**HIP's slow state** is not the video player's doing, or not only: on an idle card without one the base gave 87-90 tok/s, went to 110-115
between two server starts and was back at 90 later the same day. In the slow state the wait for the store is 2.07 ms a token against 0.56,
and most of the loss is there: the old expert kernel. With the new one the prototype loses about 5% in it instead of 18%. Decode still used
the old kernel then; it has a form of the new one since ("The expert kernel for a token alone" below). The cause is not known.

Not built, all measured in the prototype on the 2,624-token prompt:

| Variant | Result | Verdict |
|---|---|---|
| a: the CPU engine's own `Q8_0` activations by the same AVX2 quantiser | Vulkan +2.1%, HIP +2.0% | under 3%; it would also change the CPU path of every architecture |
| m: a `Q8_0` row against four activations on the CPU (`latent_down`) | HIP +2.0% (six pairs, -1.8 to +5.1), Vulkan +2.3% on top of q, r, a | under 3% |
| k on Vulkan | +2.0% on top of q, r, a (five pairs), +2.7% alone; the launch itself 6.3 -> 1.4 ms | under 3%: the experts chain rarely waits for the store there |
| s: the items only sorted by slot | a launch 6.3 -> 3.7 ms on Vulkan, no change on HIP | not measured end to end; k contains it |
| l: the store's inputs on Vulkan by AVX2 | -0.3% | nothing |
| e: HIP's dense read-back waited for by an event of its own | nothing on top of r, k, a | nothing |
| 2: a second HIP stream for the dense products | +0.2% on top of r, k, a | nothing |
| Router and `latent_down` on the card | **not measured** | with a and m, router, `latent_down` and choice together would still cost 0.88 ms a token, 9-10% of the block time, if the card did them for nothing; the `F32` router has no exact kernel on Vulkan |

The store's launch alone, for every form of the grouped kernel that was tried (84 experts, 408 pairs of expert and token, median ms of a
call, two series; tokens a read / blocks ahead):

| | Before | 1/4 | 2/4 | 4/2 | 4/4 | 4/8 | 8/4 | 8/8 | 16/4 |
|---|---|---|---|---|---|---|---|---|---|
| HIP | 5.4 | 2.7 | 2.3 | 2.7 | 2.2 | **2.0-2.1: built** | 2.2 | - | 2.0-2.1 |
| Vulkan (not built) | 6.2-6.4 | 3.0 | 2.1 | - | 1.6 | 1.6 | 1.4 | 1.4 | 1.4 |
| Vulkan, rows on the second axis (not built) | - | 3.0 | 2.1 | - | 1.6 | - | 1.5 | - | 1.5 |

What the grouped launch gives verify windows of prompt lookup was not timed.

## Device state: ceiling

**Decision (2026-12-24): propose the port to the user; nothing is built.** The threshold was set before measuring: propose only if the
estimated saving is above 15% of a decoded token at either depth. GDP state **and** attention on the card together save an estimated 18-21%
after a 7,024-token prompt. Either one alone stays below 15%, and both at short context are around or below it (12.7-15.4%). **The estimate
assumes that the experts chain does not get longer. In the worst case, where every chain waits for the whole mixer in front of it on the
card, the saving is gone or nearly so:** at depth -2.4 to -1.4% on HIP (slower than today) and 1.3 to 3.9% on Vulkan, before
any VRAM taken from the store. Which of the two is
closer to the truth is not measured; the experiment at the end of this section is meant to tell. This is a new subsystem, so it starts only
with the user's OK.

**How it was obtained.** The block times are measured: a scratch copy of `94e22ac3` with timers, real UD-Q4_K_XL file, store at 6,000 MiB,
`f32` KV, two runs per backend and depth, reply hashes as expected in every run. Short is 128 decoded tokens after a 23-token prompt, deep is
96 after 7,024. The saving is computed. A block with experts becomes `close + max(mixer on the card, experts chain)`, where `close` is one
round trip with `latent_up` and the streams' reads and writes (87 / 86 us on HIP, 61 / 68 on Vulkan). A block without experts becomes its
device time. That device time comes from a probe on an idle card: the model's own dense products on each backend, plus existing HIP
kernels of about the same shapes for the rest (on Vulkan too, where none were measured). The probe ran twice per backend, and every
estimate below is given over both probe runs.

Time per block, us, deep. The first three columns of a backend are measured, decode run 1 / run 2; the fourth is the estimate, probe run 1 /
run 2. In the two rows with experts the estimate is the mixer (with the shared FFN) only: it runs beside the experts chain, and `close`
comes after both.

| Block (count) | HIP: block | mixer | experts chain | on the card | Vulkan: block | mixer | experts chain | on the card |
|---|---|---|---|---|---|---|---|---|
| GDP with experts (20) | 1,090 / 954 | 699 / 689 | 970 / 830 | 262 / 255 | 971 / 1,014 | 728 / 820 | 880 / 914 | 224 / 229 |
| Attention with experts (8) | 1,675 / 1,488 | 1,499 / 1,413 | 1,064 / 897 | 398 / 395 | 1,599 / 1,658 | 1,532 / 1,591 | 955 / 941 | 329 / 334 |
| GDP with a dense FFN (4) | 630 / 631 | - | - | 380 / 362 | 631 / 629 | - | - | 333 / 338 |
| GDP alone (8) | 402 / 400 | - | - | 188 / 185 | 352 / 348 | - | - | 160 / 165 |

Where the time goes (HIP, deep, run 1):

- A GDP block without FFN: 254 us in its two device calls, 80 in the convolution and gates, 51 in the delta rule, 7 in the output gate.
- An attention block: 737 us in the heads (almost all in the key products and the value sums; the softmax is about 1% of the summed
  task time), 319 in the indexer (223 scoring, the rest selection), 82 for its queries, and 225 in the projections before and after.

Estimated saving, % of a decoded token, lowest to highest of the four combinations of two decode runs and two probe runs:

| On the card | HIP short | HIP deep | Vulkan short | Vulkan deep |
|---|---|---|---|---|
| (a) GDP state | 13.9 to 14.7 | 7.8 to 9.2 | 12.6 to 14.4 | 8.0 to 8.5 |
| (b) attention and KV | -0.1 to 0.0 | 9.8 to 10.5 | 0.1 to 1.0 | 11.7 to 12.9 |
| **(c) both** | 13.8 to 14.7 | **17.6 to 19.7** | 12.7 to 15.4 | **19.7 to 21.4** |
| (c) if the new kernels take twice as long | 11.9 to 13.0 | 16.1 to 18.2 | 11.1 to 13.8 | 18.4 to 20.2 |
| (c) worst case: every experts chain waits for the whole mixer | -7.6 to -6.0 | **-2.4 to -1.4** | -6.9 to -2.6 | **1.3 to 3.9** |
| (c) if the mixers and `close` cost nothing, the experts chain unchanged (not reachable) | 31.3 to 31.6 | 30.3 to 33.6 | 28.1 to 29.0 | 31.3 to 32.1 |

At depth (c) is 7.5-7.7 ms of 38.6-43.0 on HIP (23.3 -> 28.2-28.3 and 25.9 -> 32.2-32.3 tok/s) and 7.7-8.7 ms of 39.4-40.7 on Vulkan
(25.4 -> 31.6-31.9 and 24.6 -> 31.1-31.3). The attention blocks give 4.0-5.3 ms of it and the 12 GDP blocks without experts 2.6-2.8. The
20 GDP blocks with experts give only 0.5-0.8, because their experts chain is already the longer side.

**What could turn the decision** (none of it measured):

1. **The experts chain gets longer.** The model keeps it as measured, and after the port it sets the time of all 28 expert blocks. At depth
   (c) falls to 15% if each chain grows by 40-65 us on HIP or 65-93 us on Vulkan. The new kernels add 95-101 us of device time per expert
   block on average (HIP's times for both). If all of it lengthened the chain, (c) would be 11.0-12.8% on HIP and 12.9-14.5% on Vulkan,
   below the threshold in every combination. The worst case is the row in the table: the whole mixer, products included, in front of every
   chain, which leaves nothing. HIP is the more exposed, because its store shares the mixer's stream: today the store's launch can slip
   between the mixer's calls, while after the port a whole mixer (255-262 us, or 395-398 with attention) may sit in front of it. At depth the CPU misses seem to end most chains (waiting for the launch at the end was 1.8% of the wall time), but a block
   with few misses would feel it. On Vulkan the store has a logical device of its own but shares the card (S27-R019). The opposite is possible too: attention off
   the CPU frees cores and DRAM bandwidth for the misses. In one run per backend with the chain run alone it took 792-831 us at depth,
   against 830-1,064 beside the mixer, but the chain also moves by 140-170 us between two equal HIP runs.
2. **The kernel times are borrowed.** They come from HIP kernels written for other models, run alone on an idle card. Vulkan uses the HIP
   times. Three of the attention's steps do not have this engine's operation order (next paragraph), and the kernel used for the streams'
   write does less than this model's three-stream mix. Twice the time still passes, as the table shows; an exact value sum was not timed.
3. **VRAM comes out of the store.** At the measured 8,192-cell context, KV and indexer keys take 160 MiB and the GDP state about 30: about 60
   HIP experts of 1,878, if the card is full. At 65,536 cells it is about 1,310 MiB, 410 experts. Read off the N0 curve (built policy), that
   costs about 6 points of hit rate, 18 more CPU experts a token, about 49 us a chain at 43 GB/s: by itself more than the HIP margin of
   run 1 (40-44 us). A smaller KV format reduces this.
4. **Left out:** appending the KV rows; moving the streams between host and card where only (a) or (b) is there, so those two are a
   little high; device copies for the prompt cache, slot files and rewinds, which now read host memory. Prompt speed and other
   depths were not computed, so where between short context and 7,024 tokens the 15% is crossed is unknown.

The 12 GDP blocks without experts do not depend on point 1: they alone are 6.3-7.2% of a deep token and 8.2-9.4% of a short one.

**What exactness (D3) would need.** From reading the code; no kernel was compared with this engine:

| Step | CPU engine | On HIP today | On Vulkan today |
|---|---|---|---|
| `expf`, `logf` in SiLU, sigmoid, softplus and the decay | the host C library's | ported (`expf_libm`, `logf_libm`), checked against the host by sampling (`expf`: one of 60 million inputs differed) | none; the shaders use GLSL `exp` and `log` |
| `tanhf` in the FFN | the host C library's | exact (S27-R017) | exact (S27-R019) |
| Delta rule, key products | `dot_f32` order (32 accumulators), unfused `axpy` | the same dot and update order, but for one step and heads of 128 rows, with `1/sqrt(dk)` applied to the query before the read; needs three steps, 64 rows and the scale after the read | another order |
| Streams: read and three-stream mix | unfused `axpy`, stream after stream, from zero | none for the mix (`k_hc_combine` only adds the block's output) | not checked |
| Softmax | `ggml` `expf` in groups of eight, group sums added in `f64` in order, C library `expf` for the tail | the same order in `k_attention` | another order |
| Attention's value sum | cell after cell, unfused | **another order**: `k_attention` uses the fused 32-accumulator dot | another order |
| Indexer score | `dot_f32` order | **another order** (`k_idx_score` is a fast-mode kernel) | none |
| Top-k | ties to the lower cell, cells back in ascending order | the same rule (`k_topk_select`) | none |
| Indexer `LayerNorm` | two serial `f32` sums, 3,072 long for the query | **another order** (a tree) | none |
| RMS and L2 norms | squares added serially in `f64` | added in a tree in `f64`; can differ in a rare last bit | another order |

An indexer score that is off by one bit can change which cells are read, so the score, the `LayerNorm` before it and the tie rule have to be exact together.

**First and cheapest experiment, before any port** (run on 2026-12-26, result in the next section). It tests point 1 on HIP, the tighter backend, in a scratch copy: during a
real decode at depth, queue the borrowed kernels as extra work on the mixer's stream and throw their results away. They have to go in at the
start of the block, in one piece with the first projections, or the store's launch slips between them as it does today. The CPU still
computes every value, so the reply hash must not change. Do it on every other token, then in a second run on the other half, and compare
each token and block with itself: the reply is the same, and separate runs differ by more than the margin. Then repeat with the store
smaller by 190 and by 1,310 MiB for point 3. If the chain grows by less than 40-65 us, the next step is the exact attention kernels with
unit tests against the CPU engine (part of N1); if by more, HIP drops below the threshold and the port is not worth it there. Two limits: the
CPU mixer still runs beside the chain (too strict), and the products after the first ones are still queued apart (too lenient).

If the user declines, or the experiment fails, two things would reopen this: a shorter experts chain (a higher hit rate or faster misses),
which makes the mixer the longer side in the 20 GDP blocks too, or typical use at depths well past 7,024 tokens, where the CPU's scan of
the indexer keys keeps growing.

## Device state: the experiment (2026-12-26)

**Result: on HIP the port of GDP state and attention would save an estimated 14.2-16.8% of a decoded token at 7,024 tokens (17.6-19.1% with
the chains as they are today), and 14.0-14.9% at short context. That is on the 15% threshold, not above it. Recommendation: do not port now.**

Method as laid down above, in a scratch copy of `cf823167` with timers: during decode the borrowed kernels run as extra work on the offload's stream,
right behind the block's first projections and in one piece with them (a lock keeps the store's launch out), results thrown away. Every other
token carries it, a second run the other half, and each token and block is compared with itself. Store 6,000 MiB, guard off, 91 tokens at
depth and 123 short a pair; all 12 runs gave the known replies. The desktop held 3.8-3.9 GB of the card and used 12-18% of it. Change of the
experts chain, us a block, mean and standard error (drift between two runs cancels in the mean of the halves):

| Extra work, at 7,024 tokens | Attention blocks (8) | GDP blocks (20) | All 28 | Estimated saving (c) |
|---|---|---|---|---|
| New kernels only, pair 1 | +134 ± 4 | +11 ± 2 | +46 ± 2 | 14.2% |
| New kernels only, pair 2 | +147 ± 4 | +7 ± 2 | +47 ± 2 | 15.7% |
| The whole mixer in front, its later products too | +47 ± 6 | +8 ± 2 | +19 ± 2 | 16.8% |
| New kernels, store 190 MiB smaller | +138 ± 4 | +12 ± 2 | +48 ± 2 | 15.1% |
| New kernels, store 1,310 MiB smaller | +133 ± 5 | +4 ± 2 | +41 ± 2 | 15.1%, of a token that is itself 2 ms longer |

At short context no arm changes the mean of the 28 chains by more than 1.5 us.

- **The GDP blocks hardly notice the extra work; the attention blocks do, and mostly not because the card is busy.** With the new kernels the call that
  launches the store's experts blocks on the host until the stream has drained (+150 us, the whole growth). With still more work queued it does not
  block. Why the runtime waits in one case and not in the other was not found. A port would have to launch without that wait.
- The saving is the estimate (c) of the section above with each chain as measured with the extra work, not a measured speed. Mixer times and `close`
  are still the probe's. The two limits named there stay: the CPU mixer runs beside the chain, and the later products are queued apart (not in
  the third row).
- The store's size: 1,310 MiB less (`f32` KV and keys at 65,536 cells) made the token 40.5 ms against 38.4-39.0; single runs.
- **Deeper it looks different.** At 65,024 tokens attention is 21.7 ms of a 51.7 ms token ("Long context") against 10.4 of 38, almost all of the
  difference in the indexer's scan. How long that scan takes on the card at that depth is not measured, and exact score, `LayerNorm`
  and selection kernels are the hard part of a port (table above). Cheaper steps on the CPU come first: a faster selection, and in prompts one walk
  over the keys for several tokens.
- Vulkan was not tried. Raw (local, not committed): `~/src/scratch-strata-oracle/nc-dev/trio/q8/` (`out/`, `analyse.py`, `saving.py`).

## MTP: an estimate (2026-12-26)

**Result: verifying three tokens at once costs 1.84-1.91 plain tokens. With the head's own time and its room on the card counted, two drafts a
round come out between about -17% and +29%; 15% needs a high acceptance and a cheap head together. Recommendation: not now.** The head was
not run: it is a separate 3.5 GB file that is not on this machine.

*Measured.* Ordinary text (code, prose, a reasoning task, and a request behind 260 list items), 256 tokens each, greedy, 8,192 context, store
6,000 MiB, guard off, four alternated rounds a backend. In a scratch build the known reply is the draft, each of the two tokens right with a
given chance. The drafts cost nothing, and all 34 runs gave the same text. Mean of the rounds and their standard deviation (of timing only: the drafts fail
at the same places in every round). Figures are speed; 15% less time a token, the threshold used for the device state, is +17.6% here:

| Chance that a draft is right | HIP against plain (33.6 ms a token) | Vulkan against plain (32.8 ms) | Window, HIP / Vulkan | Tokens a round |
|---|---|---|---|---|
| 1.00 | +57.7 ± 1.1% | +58.8 ± 1.9% | 62.1 / 60.2 ms | 3.00 |
| 0.83 | +10.4 ± 2.9% | +10.7 ± 0.9% | 63.5 / 61.7 ms | 2.58 |
| 0.66 | -25.3 ± 1.9% | -24.5 ± 0.7% | 64.2 / 61.8 ms | 2.04 |

A rejection costs 41-43 ms on top: the GDP state cannot be cut back, so the engine restores it and feeds the accepted tokens again. As built,
no acceptance in upstream's range reaches 15%, even with free drafts.

*Estimated from there.* Keeping the state after each row of the window would replace the second feed (not built; 3 ms a round assumed, about what the
restore takes today). Assumed too: 3-10 ms a round for two passes of the head (an attention and experts block plus the output matrix each),
and 0-10% of speed for the 3.5 GB it takes from the store. For the last, the experiment above saw 2-5% at 7,024 tokens and about 1% at short
context for 1.3 GB less. Upstream gives 66-83% acceptance; whether that is the chance of each draft or the accepted share of all drafts
was not established, so both are shown (HIP; Vulkan is within 1-2 points):

| Head, loss from the smaller store | Chance of each draft: 0.66 / 0.75 / 0.83 | Accepted share: 0.66 / 0.75 / 0.83 |
|---|---|---|
| 3 ms, 0% | +1 / +11 / +21% | +11 / +20 / +28% |
| 6 ms, 4% | -7 / +2 / +11% | +3 / +11 / +18% |
| 10 ms, 10% | -17 / -8 / 0% | -8 / -1 / +6% |

- It would need the head's graph, its own indexer and K/V, the kept states and a drafter: a subsystem, for a middle case of about +2 to +11%.
- What would change this: a measured acceptance on this file near 0.83 a draft, or a head that runs from the host without slowing the CPU's experts.
- Raw (local, not committed): `~/src/scratch-strata-oracle/nc-dev/trio/q9/` (`run.py`, `estimate.py`, `out/`).

## Expected result (an estimate, to be replaced by measurement)

Bandwidth model, nothing measured on the device: per token about 4.3 GiB of dense weights read from VRAM (the card's bandwidth is an order of
magnitude above host DRAM; a conservative 400 GB/s effective gives about 12 ms) plus the miss work. At a 16-20% cache hit rate (the uniform
case, for an 8 GiB cache) a token has about 0.76 GB of expert bytes on the CPU pool, about 15 ms at 50 GB/s, and the two overlap only partly. Taking the sum
(no overlap) as the pessimistic end, about 27 ms or **37 tok/s**; with the D4 overlap and a skewed profile the same arithmetic gives 50 or
more; the ADR 0057 estimate was about 53 tok/s before cache hits. Against 7 tok/s on the CPU, that is a **factor of about 5 even at uniform
routing** because the dense part dominates, which is why N2 (no expert cache at all) is the first real-file measurement. These are paper
numbers: launch overheads (Qwen4's token was 2,500+ launches and 16% launch gaps at 56 ms), the 28-per-token read-back stalls, a new GDP
kernel's real speed and PCIe contention are all outside the model. Qwen4's own history is the caution: ADR 0043's twenty items took IQ3_S from about 17.3 to about 26 tok/s (+51%) on a path that already ran
on the device, so a first device version of this engine should be expected to land below the paper figure.

## Q4 warm profile and residency policy (measured 2026-12-25)

**Built, opt-in only.** S27-R027 is implemented on both matvec offloads (`25815b4d`, `a95b5e09`, `b0725553`, `4e043da9`): stable GGUF `(block, expert)` keys, STRP v1 ranking and STRC v1 counts, deterministic count/tie order, ranked preload up to the allocated store, named preflight errors before device allocation, and atomic profile/counts saves at request boundaries and on unload/drop. `device.expert_profile`, `device.expert_profile_save` and `device.expert_profile_save_every` are wired through explicit HIP/Vulkan and `auto`; a bad file is refused or skips each `auto` backend by name. Upload failure clears residency and frees the profile allocation. Guard rebuilds start empty rather than replaying the profile. Synthetic and real-device tests cover bit identity, full/empty stores, foreign dimensions and kinds, corrupt sidecars, lazy replacement of a profile file, and failure cleanup. No profile asset or default-on setting is shipped.

**Held-out method.** Main HEAD `1c93eead`, release binary SHA-256 `4f5b7841aded0b9f2107bf43144901f8aae695ca005a45245d4853c1cf22b0a2`, the real UD-Q4_K_XL file and a 6,000 MiB store. One HIP training run read two training-only prompts (short and approximately 624 tokens), 256 generated tokens each, and saved STRP SHA-256 `3796dd5f94a0a32d7a8bb487adee04c454ebb283ac3a5d21a67f8dd30837f8dd` (40 x 512, 10,400 ranked) and STRC SHA-256 `508fc41176d592faa5f93c794434102d4430ecb2343ebdeb47e666caea768a0e`. Evaluation used the disjoint short/long prompts, 256 tokens, no prompt checkpoints, and three rotated pairs on each backend and shape. The adaptive arm received the same two training requests through today's empty-start policy before its target; profile and empty targets were the first request after a fresh load. Every pair used the same binary and has load samples before, during and after it. Across the 72 evaluation arms, other CPU busy peaked at 1.16%, idle-sample GPU busy was 0-11%, Civ6 was absent, minimum MemAvailable was 54,996 MiB, no target reused a prompt, and no device call failed. `strata.service` remained unloaded. Full per-pair times, prefill/decode rates, hit/miss/admission counters, hashes and load samples are in the local evidence paths listed below.

Times below are seconds, with sample SD over three pairs. Saving is `(base - profile) / base`, so positive is faster. **Request-only saving clears the q4 threshold against a cold empty store in every case (every mean minus SD is above 3%), but load-inclusive saving does not (no mean minus SD above 3%).** Load is process start to readiness and is not included in the HTTP target time.

| Case | Empty total | Profile total | Request saving | TTFT empty -> profile | Load empty -> profile | Load + target empty -> profile (saving) |
|---|---:|---:|---:|---:|---:|---:|
| HIP short | 8.988 +/- 0.086 | 7.879 +/- 0.079 | **12.34 +/- 0.74%** | 1.240 -> 0.385 | 1.002 -> 2.003 | 9.990 -> 9.882 (1.08 +/- 0.71%) |
| HIP 624-token prompt | 14.326 +/- 0.085 | 12.827 +/- 0.176 | **10.45 +/- 1.66%** | 6.342 -> 4.881 | 1.002 -> 2.003 | 15.327 -> 14.830 (3.24 +/- 1.59%) |
| Vulkan short | 8.940 +/- 0.110 | 8.309 +/- 0.096 | **7.05 +/- 0.51%** | 0.787 -> 0.399 | 2.337 -> 2.921 | 11.277 -> 11.231 (0.35 +/- 2.31%) |
| Vulkan 624-token prompt | 14.195 +/- 0.175 | 13.318 +/- 0.041 | **6.17 +/- 1.15%** | 5.729 -> 4.993 | 2.003 -> 2.754 | 16.199 -> 16.072 (0.77 +/- 1.06%) |

The profile therefore helps a cold first request, but its ranked upload moves about 0.75-1.00 s into load; it is not an end-to-end default win. It helps only the first request after a load because the store persists thereafter. The win is **fewer uploads, not more hits**:

| Case | Profile vs adaptive target saving | Admissions / 256 tokens: empty / profile / adaptive | Hits / misses: empty -> profile |
|---|---:|---:|---:|
| HIP short | 0.69 +/- 1.42% | 3,744 / 228 / 1,407 | 57,296 / 20,544 -> 49,743 / 28,097 |
| HIP 624-token prompt | 2.16 +/- 0.73% | 5,512 / 1,950 / 3,152 | 182,016 / 64,104 -> 179,032 / 67,088 |
| Vulkan short | -0.77 +/- 2.13% | 3,446 / 221 / 1,348 | 54,815 / 23,025 -> 46,349 / 31,491 |
| Vulkan 624-token prompt | 2.68 +/- 0.68% | 5,033 / 1,797 / 2,942 | 172,499 / 73,621 -> 169,872 / 76,248 |

No profile-versus-adaptive case has mean minus SD above 3%. The adaptive target is already the third request and its two warm-ups are not hidden: load + warm-ups + target averaged 31.268 s (HIP short), 36.422 s (HIP long), 32.902 s (Vulkan short) and 38.662 s (Vulkan long). Those figures are reported to prevent a warm-baseline comparison from being read as a first-request comparison; they are not a claim that adaptive learning always costs that much on later requests. All arms produced the same reply hashes: `aff82d32f73c` (short) and `219e14068cb3` (long), with full SHA-256 values in the evidence.

**Policy replay.** A detached scratch worktree (`/tmp/rusty-strata-q4-policy`) added environment-only overrides; the main tree kept period 64 and margin 2. The instrumented `xtask` replayed the 33 real decode sequences in `~/src/scratch-strata-oracle/nc-route/run1` (10,527 tokens, 2,947,560 reads), at Vulkan's measured 1,596 slots and HIP's 1,878. Entries are built hit % at 1,596 / 1,878 and admissions per decode token at the same sizes.

| Period / margin | Built hits | Admissions / token |
|---|---:|---:|
| 64 / 0 | 57.5 / 61.4% | 10.2 / 11.1 |
| **64 / 2 (today)** | **54.4 / 58.0%** | **6.1 / 6.6** |
| 64 / 6 | 49.4 / 52.7% | 3.5 / 3.6 |
| 128 / 0 | 52.6 / 56.6% | 6.2 / 6.8 |
| 128 / 2 | 50.4 / 54.3% | 4.4 / 4.7 |
| 128 / 6 | 47.0 / 50.7% | 3.0 / 3.1 |
| 256 / 0 | 48.3 / 52.4% | 3.7 / 4.1 |
| 256 / 2 | 46.9 / 50.9% | 2.9 / 3.1 |
| 256 / 6 | 44.8 / 48.7% | 2.1 / 2.2 |

The two best alternatives by built hit rate were 64/0 and 128/0. They were compared with 64/2 in three rotated cold-first-request pairs per backend and shape, all on scratch binary SHA-256 `68b1c05409f03103ca813e4e33d565ad0c366cddef49974bf9dfe81ebcb86605` (cached environment lookups, so the base arm has the same instrumentation). Saving is again positive when the candidate is faster; prefill/decode are mean tok/s, and admissions are per 256 generated tokens.

| Case | Candidate | Total saving | Admissions: base -> candidate | Prefill / decode: base -> candidate |
|---|---|---:|---:|---:|
| HIP short | 64 / 0 | -2.46 +/- 0.60% | 3,744 -> 5,238 | 18.86 / 33.33 -> 17.47 / 32.81 |
| HIP short | 128 / 0 | -2.82 +/- 1.86% | 3,744 -> 4,622 | 18.86 / 33.33 -> 17.46 / 32.68 |
| HIP 624-token prompt | 64 / 0 | -7.21 +/- 1.13% | 5,512 -> 8,787 | 99.32 / 31.99 -> 88.55 / 30.97 |
| HIP 624-token prompt | 128 / 0 | -2.63 +/- 0.67% | 5,512 -> 6,469 | 99.32 / 31.99 -> 95.13 / 31.61 |
| Vulkan short | 64 / 0 | -1.71 +/- 1.41% | 3,446 -> 4,781 | 29.51 / 32.19 -> 27.62 / 31.81 |
| Vulkan short | 128 / 0 | -1.08 +/- 1.30% | 3,446 -> 4,238 | 29.51 / 32.19 -> 27.84 / 32.00 |
| Vulkan 624-token prompt | 64 / 0 | -3.32 +/- 0.78% | 5,033 -> 7,484 | 110.03 / 30.66 -> 102.75 / 30.44 |
| Vulkan 624-token prompt | 128 / 0 | -1.28 +/- 0.47% | 5,033 -> 5,738 | 110.03 / 30.66 -> 105.54 / 30.89 |

**Decision:** retain **period 64 and margin 2**. Neither alternative gained beyond noise on both backends; both were slower in every case. The warm profile remains an opt-in cold-start tool, not a default: it beats an empty first request, has no measured win over the adaptive warm baseline beyond noise, and does not clear the threshold after its load-time upload is included. Reply hashes were unchanged throughout.

**Final gates (code at `aa5e415c`, with only documentation changes after them):** `scripts/ci.sh` exit 0 in 395 s, 2,366 default and 920 device-feature tests passed, spec coverage 767/789 and S27 26/27. `scripts/unload.sh; scripts/real-files.sh nemochonk hip vulkan` also passed: short / 2,624 / 7,024-token replies were equal on CPU, HIP and Vulkan (`651008b22b23`, `bdfbeb6fc90b`, `e92f6bccf1aa`), and slot save, restore, saved-again and rewind state were identical on both devices. The first CI attempt stopped on the test-only `err_expect` lint; the result-handling-only fix is `aa5e415c`, and the complete gate was rerun afterwards.

**Later the same day the count of a preloaded expert was capped** ("What the profile's counts did" below). Every profile timing above is from before that.

Local raw evidence (not committed): `~/src/scratch-strata-oracle/nc-dev/profile-heldout-2434fdbe/training-result.json`, `eval-{hip,vulkan}-{short,long}-main/` (identity, pair and per-arm records), `policy-sweep/summary.json` and `policy-eval-{hip,vulkan}-{short,long}/`. The scratch source and binary are under `/tmp/`; no scratch override is in the main source.

## The expert kernel for a token alone, and the profile's counts (2026-12-25)

Real file, store 6,000 MiB, context 8,192, `--device hip` unless said, no game; base is the code of `aa5e415c`. Before each run the CPU was
at least 97.6% idle and the card at most 12% busy, or 16% with the video decoder. "Decoder" is a player decoding a 1080p60 video on the
card, without a window. HIP's state is told by a marker, the prompt speed of an older build: 106-115 tok/s without the decoder (fast),
87-88 with it (slow), but 81 at the end of the series of the first row below, in which the user also started a browser. The slow state
came without a decoder too (second row, and see "HIP's slow state" above), told there by the time of a launch: 263 us before and after
for 7 experts with the old kernel, against 143-147 when fast.

**Built: a form of `k_matvec_mxfp4_group` for a token alone (HIP, S27-R018).** Decode still read the experts byte by byte. One launch
(`up`, activation, `down` and read-back of the experts of one token, cold weights), fast state, median us, by threads a row / blocks ahead:

| | Before | 1/4 | `up` 8/1, `down` 1/4 | `up` 8/1, `down` 32/4 |
|---|---|---|---|---|
| 7 experts | 143 | **125: built** | 119 | 118 |
| 10 experts | 175 | **155: built** | 135 | 137 |

The shape that is best for a chunk, 1/8, is no faster than the old kernel here (149 against 145 for 7 experts; that series was noted, its
raw output not kept). The forms with several threads a row are faster still for the launch alone but need shared memory and a barrier, and
were not better end to end. As integrated, in the slow state, 7 / 10 / 16 experts took 263 -> 205, 323 -> 233 and 455 -> 302 us (median
of three runs), with the same bits.

| Decode, new against base | Short context | First reply after 2,624 tokens |
|---|---|---|
| Built shape, prototype, slow (decoder), four pairs | **+5.6 ± 0.7%** (31.0 -> 32.8 tok/s) | not measured |
| As integrated, slow (no decoder), two pairs | +5.2%, +5.6% (31.4, 31.7 -> 33.1, 33.5) | +3.8%, 0.0% (26.0, 26.6 -> 27.0, 26.6) |
| **As integrated, slow (decoder), three pairs** | **+6.0 ± 0.4%** (31.1 -> 33.0) | +1.0 ± 1.3% (26.3 -> 26.5); prompt +1.2 ± 1.4% |
| **As integrated, fast, three pairs** | +1.4 ± 1.4% (36.7 -> 37.2) | -0.3 ± 1.3% (28.35 -> 28.26); prompt -0.5 ± 0.6% |
| Another shape (8/1, 32/4), slow (decoder), four pairs | +4.2 ± 1.6% | -0.1 ± 0.9% |
| Another shape (8/1, 32/4), fast, four pairs | +0.3 ± 0.4% (37.1 -> 37.2) | +0.6 ± 1.1% |

So the gain is one of the slow state and of short context. In the fast state no loss was found, but three pairs do not exclude one of 1% at
depth. The wait for the store is 0.8% of a decode token at depth in the
fast state and 1.9-3.3% in the slow one; the gain can be larger because the dense products share the stream. Prompts keep eight blocks
ahead.

The kernel relies on two things that AMD's RDNA4 ISA document states: `V_DOT4_I32_IU8` takes each input as signed where its `NEG` bit is
set, and loads of any alignment work when `SH_MEM_CONFIG.alignment_mode` is unaligned (section 9.5). In the DWORD mode the two low address
bits are dropped, which would give wrong bits on the 17-byte blocks; the tests against the scalar kernel would show it.

**What the profile's counts did (S27-R027).** The Q4 measurements had more misses with a profile than with an empty store. Two causes were
suspected, and both were tested offline with a copy of `Residency` at 1,878 slots: each of the 33 conversations of `nc-route/run1` as
the first text after a load, against the Q4 profile, which was trained on two prompts of another kind. Hits in % / admissions a token:

| | Tokens 0-64 | 0-256 | 0-1,000 |
|---|---|---|---|
| Empty store | 55.0 / 35.6 | 60.3 / 13.8 | 62.5 / 8.5 |
| Profile, counts as in the file: before | 32.3 / 0.0 | 38.1 / 1.4 | 50.7 / 3.2 |
| The same, least popular uploaded first | 32.3 / 0.0 | 38.0 / 1.4 | 50.7 / 3.2 |
| Counts capped at 16 | 35.1 / 0.9 | 48.8 / 4.2 | 57.3 / 4.4 |
| At 4 | 43.6 / 5.7 | 56.3 / 6.4 | 60.7 / 5.3 |
| **At 1: built** | 50.2 / 12.5 | 59.3 / 8.0 | 62.1 / 6.0 |
| At 0 | 53.3 / 16.8 | 60.2 / 8.9 | 62.4 / 6.4 |

- *The counts: real.* The residents' median count was 88, and a newcomer needs the oldest resident's count and more than two, while counts
  halve only every 64 tokens. `Residency::preload` now takes a count as one choice at most, on both backends. One and zero are nearly
  the same here; one admits less.
- *The order of the uploads: refuted.* Uploading the most popular last changes nothing (0.1 at most), so it stays.

On the real file, first request after a load, HIP in its fast state, three rounds, each with every arm on a fresh server; the profile is
Q4's. First the old build against the new one, both with the profile (time to 256 tokens):

| Text | Old build | New build | Saved | Misses / admissions |
|---|---|---|---|---|
| Code | 9.73, 9.69, 9.64 s | 9.07, 8.85, 8.95 s | 6.8, 8.8, 7.2% | 53,036 / 696 -> 31,292 / 2,429 |
| Prose | 9.79, 9.44, 9.37 s | 8.75, 8.83, 8.85 s | 10.5, 6.5, 5.5% | 48,878 / 633 -> 27,796 / 2,220 |
| The training's kind | 7.92, 8.07, 8.01 s | 8.06, 8.09, 8.04 s | -1.8, -0.2, -0.4% | 28,097 / 228 -> 20,989 / 1,699 |

The new build has the kernel above as well, which measured +1.4 ± 1.4% of short decode in this state: the cap's own part may be that much
less in every row, on the training's kind too. The cap is kept: about 6% gained on other texts
against 1-2% that it may cost on the training's kind.

Then the profile against an empty store, both with the new build, saved in % (rounds 1, 2, 3):

| | First 256 tokens | With the load | 1,000 tokens | With the load |
|---|---|---|---|---|
| HIP, code | 17.3, 5.4, 6.9 | 7.8, -3.8, -2.3 | 9.4, -1.3, 4.5 | 6.4, -4.1, 1.7 |
| HIP, prose | 17.1, 0.0, 13.5 | 7.2, -9.2, 3.7 | 8.4, -2.2, 5.3 | 5.2, -5.2, 2.2 |
| HIP, the training's kind | 13.4, 10.2, 8.2 | 3.2, 0.0, -2.2 | not run | |
| Vulkan, code | 5.4, 2.5, 2.0 | -0.3, -5.6, -5.1 | 2.6, 0.1, -1.1 | 0.9, -2.4, -3.3 |

For code and prose the empty store ran first in rounds 1 and 3. The gain is smallest or near it in round 2, where the profile ran first, so
the first server of a pair may be the slower one and the means would flatter the profile. Its upload adds 0.9-1.0 s to a load of about
0.95 s on HIP and 0.5-0.9 s to 2.3-2.9 s on Vulkan. **So the profile shortens a first request, but with the load counted it gains about
nothing on HIP and loses on Vulkan: it stays opt-in.** Not measured: prose on Vulkan, the slow state, 1,000 tokens with the old build.

**Not built: skipping `tanh` for negative inputs in `relu_sq_clamped`.** `x > 0` as the test gives the same bits for all 2^32 inputs, but
the branch costs 5.5 ns a value against 4.4 with half of the inputs negative, and gains only from about 70% on (3.8; 1.4 at 90%). The share
of negative inputs on the real file was not measured. By arithmetic, if the activation were free: at most 1.9% of a decode token on the
devices, about 2% of a prompt token, 1.5% of a token with `--device cpu`. All are under the 3% set beforehand.

Local raw evidence (not committed): `~/src/scratch-strata-oracle/nc-dev/trio/p4-tester/` (`numbers.txt`, `prototype.diff`, `sim/`) and
`trio/p4-developer/`.

**HIP against Vulkan today** (HIP in its fast state, three pairs, tok/s): prompt of 2,624 tokens 128.7, 132.0, 127.6 / 129.9, 126.5, 127.7
(+1.1 ± 1.6% for HIP), short decode 36.5, 36.7, 36.0 / 35.1, 34.7, 35.0 (+4.2 ± 0.8%), decode after the prompt 28.8, 28.0, 28.6 / 27.0,
25.7, 27.2 (+6.9 ± 1.1%), load 0.9-1.0 / 2.3-2.9 s. In the slow state (video decoder, three pairs) HIP
against Vulkan: prompt -0.2 ± 0.8%, short decode -3.0 ± 0.4% (33.0 / 34.0), decode after the prompt +2.9 ± 0.9% (26.5 / 25.8).

Without a store (then the default, now `device.expert_cache_mib = 0`; the build of `0e056d7f`, 2026-12-25, three alternated pairs, no video, machine idle, tok/s, HIP / Vulkan):

| | HIP | Vulkan | HIP against Vulkan |
|---|---|---|---|
| Prompt of 2,624 tokens | 72.7, 73.6, 72.7 | 73.1, 73.1, 73.5 | -0.3 ± 0.5% |
| Short decode (mean of four replies) | 25.8, 25.6, 25.6 | 25.2, 25.5, 25.4 | +1.2 ± 0.5% |
| Decode after the prompt | 24.0, 23.9, 24.0 | 23.0, 23.1, 23.3 | +3.8 ± 0.4% |

HIP's state was not established in these runs. The marker, an older build's prompt speed on HIP, read 51.1 tok/s before them and 69.3
after, and it has no known value without a store. Loads took 0.58, 0.59, 0.59 s on HIP and 2.48, 2.13, 1.98 s on Vulkan. Raw (local, not
committed): `~/src/scratch-strata-oracle/nc-dev/director-nostore/` (`nostore.txt`, `log/`). `auto` tries HIP first (the user's decision,
S27-R011).

## Alternatives considered

- **More CPU work** (batched prefill, tuning): worth doing for prefill and cheap, but it cannot lift decode past the about 9-10 tok/s DRAM
  ceiling; the user ruled it out as the way forward.
- **Layer split (ADR 0019 style):** puts whole layers on the device and the rest on the CPU. The dense bytes fit the card entirely, so a layer
  split would leave device VRAM unused and push the CPU's share of the dense weights onto the slowest resource. Rejected.
- **Whole routed-expert tensors in VRAM or pinned (ADR 0019 per-tensor placement):** the experts are 44.6 GiB; nothing fits. Per-expert
  placement is the only mode that uses the card for the hot ones. Rejected.
- **GPU reads misses over PCIe only (no CPU-pool compute):** PCIe 4.0 x16 is expected to be about half the host DRAM bandwidth the CPU pool uses (both unmeasured on this box in this role), so a CPU
  miss should be cheaper per byte; kept as a secondary path (D4) because the CPU pool and the PCIe link can work at the same time.
- **Fast-mode kernels (f16 matrices, split-KV) by default:** faster per kernel, but placement then changes bits and, on a model this noise
  sensitive, hides defects. Off until measured (D3).
- **Port llama.cpp's HIP kernels:** it is the oracle and was read for the graph; no code is copied (the CPU engine was written from the graph,
  S26), and the MXFP4 and GDP kernels have to match *our* CPU engine's bits, which a port would not guarantee.
- **Run the Q2_K_XL file on the CPU only:** 38.3 GB moves less per token, so it would beat 7 tok/s, but not past about 12-13 tok/s by the same
  arithmetic, and its quality is lower (Unsloth's own KLD, ADR 0057). Q2 stays a later option on the device path, not a substitute for it.

## What would invalidate this decision

- N0's curve showing the routing near-uniform *and* N2's no-cache device decode not clearly above the CPU engine (the dense-bytes argument
  failing in practice, for example if the GDP or indexer kernels cannot be made fast and exact together). Then the HIP engine is not worth its
  cost on this arch and the CPU engine stays the answer.
- The routed-id read-back (28 per token) plus the CPU-pool misses not hiding behind the mixer, leaving a per-block stall larger than the
  bytes saved.
- Exactness (D3) proving unreachable for the GDP delta rule or the indexer's top-k tie order (ADR 0057 open question 4): the device would then
  differ from the CPU engine by float order, and on this model that cannot be told from noise without the S26 method on every change.
- The host tier not holding the working set on a 62 GiB box once the 45 GiB expert set and the OS compete (N5), or `strata.service` and this
  engine proving impossible to alternate without a reload cost the user won't accept.
- A HIP-visible driver or ROCm change on gfx1201 that moves the Qwen4 numbers this ADR leans on.

## Decisions on the open questions (user, 2026-12-24)

1. **Target file: Q4_K_XL first, Q2_K_XL after** on the finished engine.
2. **`strata.service` may be disabled while this work runs.** It is not stopped until a step needs its RAM or card; when it is, that is
   recorded in the session state, and it is brought back at the end.
3. **No VRAM cap; the Qwen4 governor, reserve 768 MiB.** Real-file runs are labelled with the reserve, not a cap; results are not
   comparable with the 12/13.5/14 GB-cap runs. The compositor-out-of-memory history (memory note, 2026-11-17 and 2026-11-29) is why the
   governor's in-request guard and the harness watchdog still apply to every real run.
4. **N0 first.**

The original questions, kept for the record:

1. **Target file for the device path:** Q4_K_XL only (the checked file), or Q2_K_XL in parallel (38 GB, fits the host soft limit, lower
   quality)? Recommendation: Q4 through N3, then Q2 on the finished engine, since the repo's docs list kernels for its IQ types (not verified against that file; ADR 0057 flags it).
2. **Cohabitation with `strata.service`:** this engine and Qwen4-35B-A3B cannot both hold their host expert caches in 62 GiB. Recommendation:
   keep one service and switch the model by config (the local-setup unit and ADR 0009 there), with the unload script between runs.
3. **VRAM cap and reserve:** keep the 13.5 GB cap and the 1,024 MiB default reserve (the governor adapts to the desktop), or give this model
   the opportunistic 16 GB of ADR 0043 item 8?
4. **Order of work:** N0 first (the routing curve decides how much of the Qwen4 cache machinery to port); or start at N1 and treat the cache
   as given. Recommendation: N0.

## Sources (all in this repo unless noted)

ADR 0019 (HIP backend), 0021 (per-expert placement, stages 1-6, addenda), 0026 (shared device request path), 0029/0030 (fast HIP matvec,
prefill GEMM), 0034 (grouped expert chunks), 0035 (HIP engines for recurrent architectures), 0037 (device indexer), 0043 (Qwen4 decode
speed pass and exactness), 0044 (router trace), 0049/0051 (Qwen4 loader and parity), 0052-0055 (proposals, not built), 0056 (VRAM
governor), 0057 and S26 (this arch, the CPU engine, the measurements above), `research/qwen4exp-ssd-queue.md` (host tiers),
`research/memory-utilization-audit.md` (DRAM ceiling), `crates/strata-engine/src/nemochonk.rs` (graph dependencies cited in Context).
