# Betelgeuse: what it adds on top of llama.cpp, Strata and others

Source: https://github.com/Betelgeuse-AI/Betelgeuse (MIT), studied at `14e996ab6` (v0.10.1). It is a llama.cpp
fork by one developer, tuned for a single reference box: RTX 3060 12 GB (SM86), i5-12400, 16 GB single-channel DDR4.

**How this was studied.** The repository was cloned (blobless) and read, never built or run. Four parallel read-throughs
covered expert paging, long-context KV, the Inkling engine, and speculative decoding plus server/UX; spot checks were done by
hand. **Every number below is the authors' own, on their hardware. None is reproduced here.** Where a claim exists only in
their docs, with no code or log behind it in the tree, it is marked *(doc claim)*.

## Lineage: what is not theirs

| Component | Origin | Betelgeuse's part |
|---|---|---|
| Base engine | llama.cpp, last synced at `a4e5552db` | 518 files, +146k lines on top. About 40% of that is benchmark data and prompts. |
| `qwen4exp` model, QSA lightning indexer kernels | upstream llama.cpp (Aug–Sep 2026) | The indirect (mapped) indexer mode and a threshold top-k with a verified fallback |
| GPU MoE expert cache over host experts (`llama-moe-cache.cpp`, class-LRU/CRF, `--moe-cache-mib`, `--moe-cache-cpu-share`, `moe-cache-tune.py`) | upstream llama.cpp (Oct 2026) | Permanent+dynamic banks, VMM addressing, governor, prefill phases, the oracle (below) |
| DFlash / DFlash2 / DSpark / MTP / ngram-mod drafters | upstream llama.cpp | Adaptive and batched verifiers, and the "Sagittarius-A" DFlash2 draft weights (training not documented) |
| Native Inkling-2-Mini CUDA engine (`tools/inkling2`) | Strata PR #6520 (Niko1221/Strata, `baptisterajaut:feat/inkling2`). The MIT notice is kept in `LICENSE.Strata`. | About +4.3k engine lines, plus the oracle, DSpark variants, MLA/CISA and residency work |
| NVFP4 KV byte format | vLLM's Qwen4 QSA KV writer (format re-implemented, not copied) | The host store itself |
| One gather kernel mapping in the KV host store | BasinKV/Zellige (`f5262a7d`, Apache-2.0, `LICENSE.BasinKV`) | The directory, leases, generations and writeback (stated as written fresh) |
| `moe_pager` / `moe_doorbell` / `moe_predictor` | The author's earlier "FluxAeros" project (48-layer, 512-expert IQ2_XS `qwen4exp`) | Ported in. **Not used** by the Qwen4-35B profile. |
| GSQ-RCO IQ3_XXS quant | ISTA-DASLab (third party) | A mixed-type segfault fix and an IQ3_S kernel guard |

## 1. Qwen4-35B-A3B expert residency (the 72 tok/s "ordinary" profile)

The headline is 71.97 tok/s weighted decode, with no speculation, on six real Pi coding-agent tasks; populated contexts
give 72.1 at 4K, 68.9 at 8K, 64.2 at 16K, 57.5 at 32K, then host-backed 38.9 at 64K and 31.3 at 128K (`RELEASE_NOTES-0.10.1.md`).
The quant is UD-IQ4_XS. The profile is enabled only by `scripts/qwen4/route-pipeline.sh ordinary`, which sets about 12 `BEL_*`
env vars. The `betelgeuse` CLI and launcher do not use it.

| Mechanism | What it does | Measured |
|---|---|---|
| **Permanent + dynamic bank** (`BEL_EXPERT_LAYOUT`) | An offline per-layer expert permutation, ranked by frequency from one decode-weighted (×8) routing trace (`place_experts.py`). The top 100/256 experts of each layer are pinned on the GPU at load. A class-LRU dynamic tail (~327 slots per ten-layer group) is filled from the rest. The 8640 MiB bank is four groups of 1000 permanent + 327 dynamic slots. The other 156 experts/layer are packed once into 10.1 GiB of pinned host memory, then `madvise(MADV_DONTNEED)` drops the mmap pages (~0.96 GiB PSS saved). | Whole-layer residency (15 layers) lost: 58.2 vs 62.6 fwd/s. Permanent 100/layer was the best control measured. The layout is static, with no online adaptation. |
| **Unified VMM addressing** | One CUDA virtual range per projection per group holds the permanent prefix plus releasable tail pages, so the graph sees one slot space while the tail can be resized in place. | It removes the 1.05 ms/step cost that separate banks would add (a second graph branch). CUDA-VMM-specific. |
| **Memory governor** (`BEL_MEM_GOVERNOR`) | Free VRAM must stay above a reserve. When KV needs to grow: (1) grow direct NVFP4 KV by VMM, (2) shrink the dynamic expert tail in 64-slot steps to a floor, (3) migrate KV history to the host store. The tail is restored before large prefill ubatches. | `tests/test-decode-bank-shrink.cpp` checks recovery only |
| **Phase-aware prefill** (`--prefill-min-tokens`, `--prefill-ubatch`) | Picks the largest ubatch that fits by probing free VRAM. Without the fixed layout it snapshots the cache, frees it for a big compute buffer plus 832 MiB of double-buffered expert staging, streams host experts per ubatch, and restores the cache (~110 ms). Expert bytes/token fall as 1/ubatch. | 2325 tok/s at 16K (legacy profile). At 64K, ub4096/8192 are +10.6/+13.5% over ub2048. |
| **Copy/compute overlap** | Cache-hit experts and the shared expert compute while misses are copied on a separate stream | Turning it off: 15.78 → 16.41 ms/step |
| **SM86 decode kernels** (all exact, env-gated) | Short-row expert MMVQ folds partials in registers before the XOR tree (0.65 ms); a Q6_K half-warp for single-block rows (0.82 ms); HC post fusion (0.14); paired NVFP4 unpack (0.19); compact slot IDs plus an empty-fill bypass | Matched replay 63.4 → 72.3 fwd/s, 193 identical full-logit hashes |
| **Cold-tier backing** (`BEL_EXPERT_BACKING=pin\|file\|tier1`) | Pinned host, pread from the GGUF, or a protected pinned subset plus pread | file 28.7 vs pinned 59.8 tok/s; tier1 ≈ 70% of pinned on Pi. pread ran at about 1.9 GB/s. |
| **Conditional-miss ranking** | Ranks experts for the protected host set by misses replayed through the real LRU at the real dynamic capacity, not by raw frequency | +6 percentage points of miss coverage at 4 GiB. Offline only, not wired in. |

**Where the time goes at 72 tok/s** (CUPTI): about 14.3 ms of GPU kernels per token. Dense projections take 6.4 ms, the
vocabulary 1.15, resident experts 2.4 and fills 0.58. Only about 0.9 ms of DMA is exposed. Their conclusion: further gains need
faster resident compute, not better paging.

**Negative results worth keeping** (they match or explain several of ours):
- **CPU expert compute.** It pays only at multiplicity 1 (52 vs ~77 µs per expert). Offloading staged layers to the CPU cost 1–3%, and `cpu-share` measured as noise.
- **Fewer graph splits alone.** The GPU-pull path cut splits from 142 to 2 and still lost (59.5 vs 62.6).
- **Routing oracle for Qwen4** (Q4O3, a per-layer INT8 linear head on a hidden state `lead_k` layers earlier, on the CPU with VNNI, prefetch only). A perfect predictor is bounded at about 6% of round time; the real one (67–77% precision) recovered 0.8–1.4 ms per round, and the A/B was −0.9% (prose) and −15.7% (code), with doubt over whether it was even loaded. Dropped.
- **Strata fused prefill kernels** matched or lost against ggml's MMQ-few on SM86. Raising the IQ3_S MMVQ batch threshold corrupted output.
- **Their own caveats:** the layout is calibrated on a Pi trace and scored on Pi tasks; many runs are n=1, with some swap and a 325–331 MiB minimum-free margin. The 72 figure is fragile.

## 2. Long-context KV: "BasinKV" host store (`tools/qsa-host`, 512K on 12 GB)

- **Why it works.** The QSA layers attend to a bounded set: top-k 2048 tokens (512 pools of 4) plus the incomplete tail. History can therefore live off the card, with only the selected rows gathered per query tile.
- **Tiers.**
  - A GPU hot cache of 16-row blocks (`--kv-hot-mib`, default 96).
  - Host-RAM history, pageable, reached by explicit DMA (pinned memory only for staging).
  - An optional NVMe overflow (O_DIRECT, sparse, unlinked file).
  - Indexer keys (Q4_0, 720 MiB at 512K) and the GDN state stay on the GPU. The indexer keys are the reason 1M context was dropped.
- **Gather.**
  - Per query tile: a sorted union of selected cells, capped at 131,328 cells in LONG mode.
  - Visibility is remapped onto the compact rows. NVFP4 rows are dequantized to F16, Q4_0 rows copied byte for byte, and the result goes to the existing flash attention.
  - The workspace is bounded: 18 MiB K/V plus a 1 MiB mask once past about 33K cells.
- **Correctness scheme.**
  - Per-block directory generations, bumped on `seq_rm`, `seq_cp` and writes. Leased hot slots with a single consumer stream and event.
  - Byte-exact dirty writeback. Clean evictions do no D2H copy (344k clean vs 10k dirty at 16K).
  - Context shift and state save/restore are rejected.
- **Elastic history.** Direct GPU NVFP4 history grows by VMM in 8192-cell steps and migrates to the host store past 32K cells. The migration parity test requires bit-identical logits.
  - That suite was not re-run after the final kernels.
  - Partially valid blocks are marked valid.
- **NVFP4 format.**
  - 256-wide head row: `[128 B E2M1 | 16 B E4M3 scales]`, one scale per 16 values, `clamp(amax/6, 2^-9, 448)`, no global scale, `0x7f` for NaN/Inf.
  - **Same 144 B as Q4_0**, so it saves no memory. The point is fidelity to the model's trained (QAT) KV format.
  - Not ggml's weight NVFP4.
- **Costs.**
  - Host-backed vs native GPU Q4_0 at equal expert cache, at 16K: 2–8% decode, ~15% prefill.
  - NVMe overflow decodes at 1.9–4.5 tok/s, vs 20–25 from RAM. Their verdict: a correctness backstop, not a tier.
  - Their biggest lever was **expert-cache size, not KV placement**: +15% ordinary decode and +32–46% batched going from 1024 to 2800 MiB.
- **Validation limits.**
  - 512K is an allocation capacity. Populated generation is validated to 64K, and the cited q3.24 note is missing from the tree *(doc claim)*.
  - The 262K/512K populated qualification has not been run.

## 3. Inkling-2-Mini native engine (on top of Strata PR #6520)

- **Base parity.** The base port matches Strata within about 1% on decode (both 13.6 tok/s at 262K).
- **`source-changes.patch` (placement and plumbing only, no arithmetic change):**
  - Experts stay file-backed through mmap, with the CPU reading only routed misses.
  - Route-ranked placement (looped layers 6–17 first).
  - A tunable MXFP8 pool fraction.
  - Pool refill after prefill, and a smaller staging buffer.
  - Short decode 25.9 → 32.2 → 38.6–40.1 tok/s *(doc claim, engine-timed)*.
- **CPU routing oracle (v0.8.0's feature).**
  - Two INT8 residual-MLP heads, 8.9 MiB, on AVX-VNNI, about 50 µs per token.
  - "Coda" predicts layers 18–23 from layer 5/17 states, about 7 ms ahead. "Pre" predicts the next token's layers 0–5.
  - Trained on 250k decode tokens of the model's own traces.
  - It **only prefetches and biases eviction; routing is untouched**, and the output is hash-identical (27/27).
  - Offline top-8 recall 64–72%, about 60% byte precision, 61.5% fewer demand bytes.
  - Release A/B: 48.4 vs 44.0 tok/s median (+10%).
  - This worked for Inkling, where layers loop and the lead time is long, and failed for Qwen4 (section 1).
  - A model larger than about 12 MiB spills out of L3 and halves PCIe throughput.
- **DSpark (model-shipped `mtp.safetensors` drafter).**
  - **Native:** a CUDA port with exact sequential verification.
  - **Low-bit:** W8A8/W4A8 weights plus INT8/INT4 draft KV, 704 → 171 MiB. The saving is spent on about 75 more expert slots.
  - **Exact batched verification:** verify rows sharing an expert are grouped into one tile with the decode GEMV's FMA order (0 bit differences over 3,027 full-vocab rows).
  - **Predictive conveyor:** the oracle run inside verification.
  - **Net:** still slower than ordinary oracle decode on most workloads (16K median 39.5 vs 44.9; short 41–47 vs 50). It wins only on high-acceptance source review (+6%). This is the same outcome in kind as our ADR 0027 (exact, but slower than plain decode), with a PCIe-bound cause instead of a disk-bound one.
- **MLA latent sidecar and CISA sparse attention.**
  - A training-free low-rank latent for the 8 global-attention visits, plus chunk-indexed sparse attention. Lossy and opt-in.
  - Most configurations fail retrieval at short context (0–3/5). One mixed-rank config scores 5/5 on short tests. The 262K "5/5 at 25.6 tok/s" is one historical run with no trace kept.
  - The docs disagree on whether it ships.
- **Other.** An embedded in-process engine thread; a Marlin W4A16/W8A16 bridge on the GGUF path (18–27 tok/s vs ~40 direct); phase-aware VMM handle sharing between prefill workspace, decode pools and KV (handoff 0.16–1.25 s, no decode gain, parity not established).

## 4. Speculation, server, UX and process

- **Sagittarius-A + DFlash2.**
  - The drafter is upstream llama.cpp. Betelgeuse adds:
    - batched (`--spec-verify batched`) and serial custom verifiers for Qwen4;
    - `--rs-seq` recurrent-state snapshots for rollback;
    - an **adaptive width** chooser: per-token selector confidence shrunk by a calibration table, against a tokens/ms cost model (EMA of draft and verify ms per width, a switch penalty, fallback to plain decode when its EWMA loses).
  - Headline: 195.3 tok/s peak coding, about 189 average, best-of-N on a 128-token code prompt with the GSQ quant. UD-IQ4_XS: 151.5 batched, 104.7 adaptive, 63.3 ordinary.
  - Everything is greedy. Batched is not distribution-equivalent and stays opt-in.
  - Serial verification over host KV costs about 260 ms per round. The draft costs about 480 MiB on a card where expert cache is the main lever.
  - There is **no speculative measurement on agentic workloads**, which is why the v0.10.1 headline is quoted without speculation.
- **Server.**
  - A versioned telemetry JSON at `/betelgeuse/telemetry` (`available: false` for unknowns), an embedded dashboard, `bel-monitor` TUI, per-request JSONL resource telemetry, and a persisted next-launch profile.
  - Grouped `--help` sections.
  - The launcher (`betelgeuse.py`) sizes the expert cache with hard-coded arithmetic: VRAM − per-file weight estimate − 1536 MiB, in 256 MiB steps, capped at 4096. It is NVIDIA-only.
- **Release process** (the part worth copying):
  - Draft-only releases, and a PASS/PARTIAL/UNTESTED qualification matrix with exact evidence.
  - Greedy token-ID or hash parity across modes (ordinary/serial/batched/adaptive) as the gate for any numerics change.
  - Matched-replay attribution of each optimisation in ms/step on identical inputs.
  - Swap-contaminated runs discarded, `prompt_n` verified, binary SHA-256s recorded.
  - Six real headless coding-agent tasks with project tests plus independent gold checks, reported as weighted, median and p10 32-token windows.
  - An open replay defect still shipped, but disclosed: suffix removal plus recurrent restore diverges (max logit difference 6.29, different top-1).

## What this means for rusty-strata

**We already have, or are ahead on:**
- Online expert re-placement (`expert_adapt_every`) with a persisted learned profile. Their layout is a static offline permutation.
- A VRAM-reserve governor that sizes the cache after the KV (ADR 0056).
- An SSD-backed host LRU cold tier (`qwen4exp-ssd-queue.md`); their file-backed numbers show the same shape as ours.
- PLE streaming.
- Exact, bit-identical kernel discipline (ADR 0051).
- Our ADR 0051 decode (~75.5 tok/s on the like-for-like harness, UD-Q5_K_XL, 16 GB card) is in the same range as their 72 (UD-IQ4_XS, 12 GB card, different harness). The two are not comparable.

**Candidates worth an experiment.** Ranked by expected value for our Qwen4 HIP path; none is measured here.
1. **Prefill, especially the first request.** Their 2033 (8K) and 2325 (16K, legacy profile) tok/s compare with our settled 1,743–1,776 and first request 1,231–1,274 at 8K (ADR 0051). The harnesses, quants and cards differ. Their levers: ubatch 2048–4096 chosen by probing free VRAM, expert staging double-buffered and overlapped with the grouped GEMMs, and the cache temporarily shrunk to fund the compute buffer. The 1/ubatch expert-byte argument says larger chunks help most on long prompts and on cold, first-request misses.
2. **Hit compute overlapped with miss copies in decode** (~0.6 ms/step for them). We should check whether our HIP decode serialises a layer's misses before its hits.
3. **Short-row kernel waste.** Their two biggest decode kernel wins were lanes idle on short rows: Q6_K single-block rows at half-warp, and register folds before the reduction on 512-wide down projections. The same audit on RDNA4 wave32 is cheap, and our R146 "small-K matvecs with every warp busy" was in this family.
4. **`madvise(MADV_DONTNEED)` on the mmap'd expert ranges** after they are copied to pinned or device memory (~1 GiB PSS for them). We use madvise in `strata-hip/src/host_cache.rs` and `strata-gguf`; whether we drop the pages of experts already resident is not checked.
5. **Conditional-miss ranking** for seeding the host LRU or the pinned set, by replaying a routing trace through the real cache policy at the real capacity. Their replay simulator approach (`replay-placement.cpp`) is the reusable part.
6. **Process.** A qualification matrix, multi-mode greedy hash parity as a gate, and median/p10 window reporting next to the weighted mean in `strata bench`.

**Outcomes.** The user skipped 5; the rest were tried on the real Qwen4-35B-A3B UD-Q5_K_XL pack (`cfg7`: expert cache 7,168 MiB, governor off, frozen profile, the parity harness's `realreq.py`; reply hashes `d1b8db37e454` / `94219ba94c87` / `69667ed50083` unchanged by every kept change).
1. **Prefill: measured, not built.** Most of it was explored (S19-R121..R127: the 4,096-row default; overlapped staging opt-in at about -4% TTFT with an unexplained decode drop; 8,192 rows a wash at equal VRAM). Re-measured on the current build, two interleaved arms each: 8,192 rows at cache 6,144 against 4,096 rows at cache 7,168 leaves 154 MiB *more* free, settled TTFT 3.88-4.06 against 4.12-4.17 s (-3..6%), decode 79.6-83.0 against 82.0-86.3 tok/s (-3..4%, the smaller cache). So taller chunks still pay in prefill and the cache still pays in decode. Their remaining lever, shrinking the cache only during a long prompt, would give about the 8,192-row TTFT with the 7,168 decode: an estimated ~4% TTFT at 8k, against a resize per long request that interacts with the VRAM governor. At ~14.8K tokens (`strata bench --url`, 3 reps, two interleaved runs per arm; 2 chunks against 4): first request 6.80 / 6.81 s against 7.73 / 7.32 s (-7..12%), settled 6.19-6.39 against 6.59-6.69 s (-4..7%): a little more than at 8k, not a different regime. Not built; open.
2. **Hit/miss overlap: already covered.** Our decode misses do not copy over PCIe: host-resident experts run on the CPU pool beside the device (ADR 0053), which is the overlap.
3. **Short-row lane waste: built, S19-R174.** The routed down projection (Q6_K, two blocks a row) read its row a byte at a time per lane and ran at ~350 GB/s. `k_matvec_q6k_row16` gives each block 16 lanes with 2/4-byte loads, bit-identical: 19.5 -> 15.9 us a launch in an 8k decode trace (779 -> 634 us a token, about 1%), decode means 83.4 -> 85.4 tok/s over two interleaved pairs (the arms overlap). The other short-row kernels were already audited (R146, R140s DPP, `k_hc_up_silu_q80` rows-per-wave).
4. **`MADV_DONTNEED` on copied pages: built, S19-R172 and S19-R173.** The release alone freed nothing: ROCm pins a pageable copy source of 128 KiB or more in place and repopulated the advised pages. With pinned bounce buffers for uploads: resident GGUF pages after load 10,034 -> 14 MiB, RSS 27.7 -> 17.4 GB, load 6.7-6.9 -> 5.9 s, decode unchanged.
6. **Process: window reporting built (S14-R027); the rest was already practice.** `strata bench` reports the median and p10 of 32-token decode windows (first real run: median 83.6, p10 70.0 tok/s against a request median of 87.4, which hides the slow first request). Greedy hash parity is already our gate for every numerics change (reply hashes on the harness, bit-for-bit kernel tests), and the per-architecture evidence list in `README.md` stands in for a qualification matrix; neither was rebuilt.

**Probably not for us:**
- **Host-backed KV** (BasinKV). It exists to fit 512K into 12 GB. On 16 GB we already reach 256K with int8 KV on the device (ADR 0056), and their own data says expert-cache size beats KV placement. Revisit only if long-context decode, not fit, becomes the goal. The bounded compact tile gather is the reusable piece if so.
- **NVFP4 KV.** Same size as Q4_0, with no FP4 matrix path on RDNA4. It would only buy fidelity to the model's QAT format.
- **NVMe KV.**
- **Learned routing oracles for Qwen4.** Their Qwen4 one failed (bounded at about 6%). It only paid on Inkling's looped layers.
- **DFlash2/DSpark speculation** for agentic serving. It is unmeasured on agentic work, costs VRAM the expert cache wants, and our ADR 0027 already found the same "exact but slower" result.
