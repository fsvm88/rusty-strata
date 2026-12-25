# ADR 0057: Mistral 5 Nano (`nemochonk`) as a CPU-first architecture, Q4 first, Nano only

Status: **accepted; steps 1-5 done (2026-12-24)**, the Q4 file runs on this machine: CPU engine, real-file check against llama.cpp
within the model's own float-order noise, 7.0 tok/s decode. Spec and evidence: [S26](../specs/S26-nemochonk.md). Since then prompts are
taken in chunks (20 tok/s on the CPU), the indexer's top-2048 selection agrees with llama.cpp on the real file by top-1, and HIP and
Vulkan take the matrices and part of the experts ([ADR 0058](0058-nemochonk-on-hip.md), ahead of step 6). No MTP and no Q2 run.
The feasibility numbers below were estimates when written; the measured ones are in S26. The sections that follow are the original
design text and keep their "proposed" wording where they describe what was then unbuilt.

## Context

"The latest Mistral" is **Mistral 5** (NemoChonk), released as two open-weight previews on 2026-12-17 (model cards:
`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `.../NemoChonk-Flash-422B-A24B-Preview`). Strata refuses dense `llama`-family files by
decision (ADR 0008); Mixtral is the only Mistral family it runs. Of the Mistral 3 generation (Dec 2025), Ministral and Devstral
Small are dense (out of scope) and Large 3 is a 675B MoE (not practical on this machine; not inspected). Mistral 5 Nano is the only
recent Mistral model that is both an MoE and small enough to hold here.

What the two checkpoints are (from each `params.json`; Nano's GGUF header agrees field for field):

| | Nano | Flash |
|---|---|---|
| total / active parameters | 95.2B / 6.7B | 422.1B / 24.1B |
| sublayers (GGUF blocks) | 72 (40) | 92 |
| `dim`, heads / KV heads, head dim | 3072, 16 / 1, 256 | 5632, 32 / 1, 256 |
| routed experts, top-k, shared | 512, 10, 1 | 512, 10, 1 |
| expert dim, latent dim | 4096, 768 | 7168, 1536 |
| GDP heads (qk 128, v 64) | 24 | 40 |
| indexer heads, top-k | 4, 2048 | 8, 2048 |
| router bias space | `score` | `logit` |
| weights on disk | 4 shards, about 62 GB (BF16 + MXFP4) | 13 shards, about 250 GB |

Both: 1M context, NoPE (no rotary), 3 wide-residual streams, MXFP4 routed experts, a depth-3 MTP head, a 262,144-token Tekken
vocabulary, a 30-layer vision tower, text+image in, text out. Licence: Mistral 5 Ecosystem Open-Weight License (modified MIT;
separate agreement for model-as-a-service and organisations above USD 1B revenue). A private research repo is outside both clauses,
but the licence text ships with the weights and is not reproduced here.

Layout (`hybrid_layer_pattern`, 72 sublayers, `M` GDP, `*` sparse attention, `E` latent MoE, `-` dense FFN) fuses in the GGUF into
**40 blocks**: each block is one mixer (GDP or sparse attention) followed by an optional FFN. Block census read from the Q4 header:
32 GDP blocks (0, 1, 2, 4, 5, 6, 8..11, 13..16, 18..21, 23..26, 28..31, 33..35 read from shard 1; 37, 38, 39 inferred from the
pattern and the metadata, shard 2 not read), 8 sparse-attention blocks (3, 7, 12, 17, 22, 27, 32, 36; from `head_count_kv`), 28 MoE
FFNs (the blocks where `expert_feed_forward_length` is 4096) and 4 dense FFNs (0, 1, 38, 39; from `feed_forward_length`).

### What exists upstream (surveyed, not ported)

- **llama.cpp** has an `nemochonk` architecture: `src/models/nemochonk.cpp` (428 lines, graph and tensor loading) and
  `conversion/nemochonk.py`, added by #35028 (2026-12-17), MTP by #35052, memory refactor #35070, mapped-file K/V of the sparse
  layers #34174 (master `cbe12fce`). It is the **oracle** for this work (graph read for this ADR).
- **Upstream Strata** (`Niko1221/Strata`, MIT) ships `strata-nemochonk` (CUDA with CPU fallback; HIP, Metal and SYCL builds;
  `docs/NEMOCHONK.md`, `docs/nemochonk/*`; the first engine commit is #10138). Their `docs/NEMOCHONK.md` reports KL 2.1e-8
  (Q4_K_M) and 4.3e-8 (BF16+MXFP4) against FP32, identical top-1, and 72.5 tok/s decode (96.4 with MTP d=2) on one RTX 3090 with
  `UD-Q4_K_XL`. All self-reported; we measured none of it. Our read-only checkout `/var/lib/strata/strata` is older (`e8ca9af`,
  2026-10-07) and has no NemoChonk, so any port reads the GitHub tree.
- **Mistral's vLLM fork** (`mistral/Mistral5-NemoChonk-Preview`) is a single snapshot commit (`16916ca8`, "NEMOCHONK!!"): a
  reference implementation, no incremental history. Mistral has no llama.cpp fork; the only forked llama.cpp is Unsloth's, for
  chat-template handling (their claim: 301/301 conversations match `mistral_common`, against 292/301 for upstream's template).

## Decision

1. **Add `nemochonk` as a new CPU-engine architecture, Nano only**, GGUF input only (`general.architecture = "nemochonk"`),
   multi-shard files via the existing `split.*` support in `strata-gguf`. New module in `strata-engine`, following the S17 pattern
   (CPU first, device backends refuse it by name until a later decision, ADR 0024).
2. **Q4 first.** The primary real file is Unsloth `UD-Q4_K_XL` (two shards, 53.38 GB): its experts are Mistral's original MXFP4
   bytes, losslessly, and everything else is `Q8_0` or `F32`. The Q4 header contains **only three tensor types, F32, Q8_0 and
   MXFP4**, all already read and dequantised by `strata-gguf` and used by the existing kernels (MXFP4 from `gpt-oss`). No new
   quantisation format is needed for the first pass. (Other quants were not inspected: Q2_K_XL / Q3_K_XL re-quantise the experts.)
3. **Out of scope for the first pass, each a later decision:** the MTP draft head (separate 3.5 GB GGUF, ties into S17-R006 and
   `mtp.rs`), vision (S18, ADR 0023), Flash (about 250 GB; no machine here holds it), any device path, 1M context.
4. **Clean-room status:** the graph is reproduced from llama.cpp's MIT source (read for this ADR) and the upstream Strata docs.
   No code is copied; each new kernel is written against our own spec and test, attribution kept for anything ported
   (llama.cpp is MIT; upstream Strata is MIT). The no-reopen rule in memory (`reference-engine-clean-room`) is about RustingStrata
   and Qwen4 and does not apply, but we keep the same discipline: spec first, own tests.
5. **Oracle:** llama.cpp at or after `80ca635e`, on a synthetic file built by our own generator (the `tools/oracle` pattern), plus
   the real Q4 file against llama.cpp on a handful of positions, then against upstream Strata's CPU path as a second opinion.
6. **Spec number:** the implementation spec will be `S26-nemochonk.md` (not written yet; this ADR fixes the decisions, not the
   requirement list).

## The graph, as read (the part the spec must pin down)

Per block, with `streams` = 3 residual streams of width 3072 (initialised by repeating the token embedding):

1. `read(w, norm)`: `RMSNorm(sum_s w[s] * streams[s]) * norm`; the three `hc_*_read` vectors have length 3.
2. Mixer on that input, then `write`: `streams = mix(3x3) @ streams + write_w (outer) update`.
3. If the block has an FFN: read again (`hc_ffn_read`, `ffn_norm`), run the FFN, `write` again. A MoE block additionally takes a
   **shortcut read** (`hc_moe_read`, `ffn_pre_exp_norm`) from the streams *before* the mixer update (`streams_pre`), and feeds it
   to the router and the latent projection; the FFN read (`streams_mid`) feeds the shared expert only.
4. Final `read(hc_head_read, output_norm)` then the Q8_0 head, logits kept F32.

- **GDP mixer** (32 blocks): `wq` 3072->3072 (24 heads x 128), `wk` 3072->9216 and `wv` 3072->4608 carry **3 Householder steps**
  per token (3 x 24 x 128, 3 x 24 x 64). One causal conv (kernel 4, width 16,896, F32 weights, SiLU) over the concatenated q|k|v;
  q and k L2-normalised (eps 1e-6); `beta = sigmoid(ssm_beta x)` per head per step; decay
  `g = softplus(ssm_alpha x + ssm_dt.bias) * ssm_a`, optionally clamped to `[decay_min, 0]` (Nano: not clamped; Flash: -20). The
  delta rule runs three sequential updates per token, decay applied on the first, the output read on the last; then
  `* silu(wg x)`, per-head RMSNorm (eps 1e-5) times `ssm_norm`, and `wo`. State per layer: 24 heads x 128 x 64 f32 (llama.cpp pads
  v to 128) plus the conv tail 3 x 16,896 f32.
- **Sparse attention** (8 blocks): MQA, 16 query heads, 1 KV head, d = 256, **no rope** and no scaling beyond `1/sqrt(256)`.
  A "lightning" indexer (4 heads x 128, `LayerNorm` with bias on the query input and on the key, a per-head weight vector, scores
  scaled by `1/sqrt(128*4)`) picks the top 2048 cached positions per token; when the cache holds 2048 or fewer positions
  attention is dense (llama.cpp returns no indices then). All 8 attention blocks carry indexer tensors in the GGUF.
  `deepseek32`'s indexer and `qsa.rs` are the nearest existing code; the activation and the tie order of the top-k must be
  checked against the oracle, not assumed.
- **Latent MoE** (28 blocks): router logits `ffn_gate_inp` (F32) on the shortcut read; **sigmoid** gating, weights normalised over
  the selected 10 and scaled by 3.16; the selection uses `probs + exp_probs_b` (Nano, `score` space) or `logits + exp_probs_b`
  (Flash, `logit` space); the bias does not enter the weights. Experts see a 768-wide latent (`ffn_latent_down`, shape
  3072->768), `up` 768->4096, **squared-ReLU with a `tanh` clamp** (`relu(16 * tanh(x/16))^2`, from llama.cpp's
  `build_relu_clamp`; the `params.json` field is `squared_relu_tanh_clamp_scale: 16.0`), `down` 4096->768, RMSNorm
  `ffn_routed_norm`, `ffn_latent_up` 768->3072; the shared expert is a plain squared-ReLU FFN 3072->4096->3072 on the FFN read.
  The four dense FFN blocks (0, 1, 38, 39) use width 12,288 with the same activation. llama.cpp applies the clamp in every
  squared-ReLU FFN (`build_ffn`'s `LLM_FFN_RELU_SQR` branch and the MoE one both call `build_relu_clamp`), so routed experts,
  the shared expert and the dense FFNs all clamp; the vLLM reference was not checked for this.
- **Tokenizer:** GPT-2 style BPE with 532,391 merges, 262,144 tokens, pre-tokenizer string `tekken-num3`, BOS 1, EOS 2, a
  Jinja chat template mirroring `mistral_common` v15 with a `reasoning_effort` variable (low / high / max; sampling advice:
  temperature 1.0, top_p 1.0, min_p 0.005). `tekken-num3` is not one of our pre-tokenizers; it is S02 work and has its own risk.

## Q4 feasibility on this machine

Machine at the time of writing: Ryzen 9 5950X (16 cores, **AVX2 only, no AVX-512**), 62 GiB RAM (`MemAvailable` about 54 GiB with
`strata.service` idle at 278 MB RSS), 127 GiB swap, RX 9070 XT with the 13.5 GB cap for model + KV, 1.3 TB free on `/var/lib/strata`,
measured host DRAM ceiling 50 GB/s (`ai-docs/research/memory-utilization-audit.md`).

Sizes, computed from the Q4 header (`UD-Q4_K_XL`, 49.72 GiB on disk; shard 1 holds blocks 0..35 plus the embedding and head, shard 2
the last blocks):

| Part | GiB | Share |
|---|---:|---:|
| Routed experts, 28 layers x 512 x (768x4096 up + 4096x768 down) MXFP4 | 44.6 | 90% |
| Q8_0 and F32 rest: mixers, shared experts, latent maps, dense FFNs, norms | 3.5 | 7% |
| `token_embd` + `output` Q8_0 (0.80 each) | 1.6 | 3% |

Bytes touched per decoded token: 10 of 512 experts per MoE layer = **0.87 GiB**, plus every non-expert tensor except the embedding
table (a one-row gather) = **4.29 GiB**; total **5.16 GiB (5.54 GB)**.

State that must live next to the weights, for context n: sparse-attention K/V 1 KiB per token per layer plus 512 B of indexer keys (kept
in F32 whatever the K/V format; corrected 2026-12-24 from 256 B), x 8 layers, **12 KiB per token at f16** (32k context 0.38 GiB; 256k
3 GiB; 1M 12 GiB; other formats in ADR 0058 D1); GDP state about 30 MiB for all 32
layers. Context is therefore cheap compared with the weights, and quantised K/V formats can come later.

Verdicts (host-memory rows are arithmetic; the speed rows are ceilings, not measurements):

| Question | Answer |
|---|---|
| Does the Q4 file fit in host RAM? | **Yes, with a thin margin.** 49.7 GiB mapped against 54 GiB available leaves 2 to 4 GiB for the process, KV and the desktop. Pages are file-backed and evictable, so the failure mode is re-reads from SSD, not an OOM. |
| Does it fit on the card? | No (53 GB against the 13.5 GB cap). The non-expert 5.1 GiB plus a 7 GiB class expert cache fits; the other 83% of experts stay on the host. |
| CPU-only decode | Bandwidth ceiling 50 GB/s / 5.54 GB = **about 9 tok/s**; expect well under that on AVX2. Usable for correctness work, not as the shipping path. |
| HIP split (non-experts and head on the card, experts through the host LRU) | Host traffic drops to at most 0.94 GB per token, ceiling **about 53 tok/s** before cache hits, minus the card's own work. The Qwen4 work reached 71 tok/s on a model with heavier active experts, so a double-digit result is plausible; **unmeasured**, and the HIP work is a later decision. |
| Prefill | Compute bound, not covered by the bandwidth numbers; AVX2 MXFP4 matmul speed is unknown. |
| Is Q4 the right first file? | Yes: it is the one that needs no new quant kernels, its experts are Mistral's own bytes (Unsloth: 98.28% mean top-1 against the lossless Q8 conversion, mean KLD 0.0016; their numbers), and it is the quality tier worth running. |

**Verdict: running Q4 is feasible on this machine**, as a CPU reference first (memory-tight, slow) and with a card-assisted path later
for speed. The one real risk is host memory: the `strata.service` Qwen4 model and Nano cannot both stay hot (about 25 GB and 50 GB
of page cache against 62 GiB), so a Nano run means the service is unloaded (`scripts/unload.sh`, per the project rules).

## Q2 as the day-to-day file (after the graph is proven on Q4)

Question from the user: would Q2 give half-decent results, given the model is large? Answer from the evidence we have, which is
Unsloth's own KLD table against their lossless `UD-Q8_K_XL` conversion (10 task sets; not our measurement, no task benchmark exists):

| File | GB | Mean top-1 | Mean KLD | Weakest sets |
|---|---:|---:|---:|---|
| `UD-IQ2_XXS` | 26.8 | 81.8% | 0.229 | multilingual 77.6% |
| `UD-Q2_K_XL` | 38.3 | 91.3% | 0.051 | multilingual 89.4%, long 32K 90.9% |
| `UD-IQ3_XXS` | 41.4 | 92.2% | 0.042 | |
| `UD-Q3_K_XL` | 49.9 | 96.3% | 0.008 | |
| `UD-Q4_K_XL` | 53.4 | 98.3% | 0.0016 | |

- Q2_K_XL picks a different top token from the reference about 1 time in 11. Probably fine for chat and short code (code 94.6%,
  math 96.5%); long agentic chains compound small errors and nothing has measured that here. `UD-IQ2_XXS` is not a candidate.
- "Bigger model, so quantisation hurts less" mostly does not carry over: the experts are natively MXFP4 (`experts_fake_quant:
  mxfp4`, trained at MXFP8), so Q4 is Mistral's own precision and Q2 goes below what the model was trained to tolerate; and only
  6.7B parameters are active per token, so the experts that run carry all the damage.
- Q3 is poor value: `UD-IQ3_XXS` adds 3 GB over Q2_K_XL for under 1 point; `UD-Q3_K_XL` saves only 3.5 GB against Q4.
- Header read (first 64 MiB, range request, nothing downloaded): `UD-Q2_K_XL` is one 38.33 GB file, 1,048 tensors, with experts in
  `IQ3_XXS` (up, 24 layers; `IQ3_S` in 4) and `IQ3_S`/`IQ2_S`/`IQ2_XS`/`IQ3_XXS`/`Q2_K` (down), the rest `Q6_K`, `Q5_K`, `Q8_0`, 36
  `BF16` and `F32`. The repo has kernels for these types per its docs (S01, ADR 0029); **not verified against this file**.
- Host memory: 35.7 GiB leaves about 18 GiB free of the 54 GiB available, which removes Q4's memory risk and lets the page cache
  keep a second model warm. The cost is mixed IQ/K-quant expert formats on top of a new architecture, which is why the first
  real target stays Q4.

**Decision:** Q4_K_XL is the oracle and correctness target (step 5). Once it passes, `UD-Q2_K_XL` becomes the day-to-day target
and gets its own real-file check against llama.cpp (the noise floor will be larger; judge it by KLD against our own Q4 run,
and by the user's own prompts on both files, not by the table above). Q3 and `IQ2_XXS` are not planned.

## Plan (each step a small commit, spec first, tests first)

0. **This ADR** and the `ai-docs/README.md` entry. No code. (Done.)
1. **Inspect and pin:** a tiny header-only inspector (tensor names, shapes, types, metadata) as an `xtask` or a gguf-crate test,
   keyed to the Q4 header read above. Write `S26-nemochonk.md` with numbered requirements and the numeric rules that matter
   (the tanh clamp, the router bias space, the three-step Householder order, the indexer, the top-k tie order).
2. **Oracle first:** a synthetic generator for a small `nemochonk` file (the dimensions scaled down but the structure intact:
   a few GDP blocks, at least one sparse block with `n_kv > top_k` to exercise the indexer, a MoE and a dense FFN), reference
   logits from llama.cpp at or after `80ca635e` through the `tools/oracle` harness. Failing test: the loader and forward do not
   exist yet.
3. **Loader and CPU forward** in the S17 style: the 3-stream residual, GDP (reusing `deltanet.rs` where the maths match, a new
   Householder variant where not), sparse attention with the indexer (reusing `qsa.rs` pieces), latent MoE with the sigmoid and
   score-space-bias router, MXFP4 experts. Bit-compare against the oracle at float tolerances, with mutants for each of the
   rules above (the S17g/h pattern).
4. (Tokenizer done: 461 cases equal to llama.cpp on the real vocabulary; the Jinja template renders and the model answers in chat.) **Tokenizer and template** (`tekken-num3`, Jinja v15 with `reasoning_effort`), checked against Unsloth's vocabulary dump and,
   once the real file exists, against llama.cpp token for token.
5. (Done: top-1 6/6 and 61/62, distance 1.3x the noise floor, decode 7.0 tok/s; not run against upstream Strata, and memory over a long chat unmeasured.) **Real file, with the user's go:** download `UD-Q4_K_XL` (53.38 GB, two shards; `mtp` and `mmproj` not needed), unload
   `strata.service`, run five positions against llama.cpp, then against upstream Strata's CPU path. Record top-1, worst-logit
   distance against the noise floor, resident memory and decode/prefill tok/s with the machine state.
6. **Q2 daily driver:** `UD-Q2_K_XL` (see its section); same checks as step 5, plus KLD against the Q4 run on shared prompts.
7. **Device paths** only after step 6: a HIP decision of its own (ADR), reusing the expert-placement and host-LRU machinery.

## Alternatives considered

- **Do nothing; run Mixtral only.** Rejected: Mixtral is two years old and the user asked for the latest.
- **Run upstream Strata's `strata-nemochonk`, or llama.cpp, instead.** Works today for the user's day-to-day running, and this ADR
  does not forbid it. But this repo is the pure-Rust engine; the point is the port, and both stay useful as the oracles.
- **Port upstream Strata's engine wholesale.** Rejected: it is CUDA/C++ with a custom `.strata` pack format, tier store and
  peer-GPU machinery that has nothing to do with this repo's structure; we need the graph and the numerics, which are small.
- **Start with a smaller quant (Q2_K_XL 38 GB) to fit RAM comfortably.** Rejected for the first pass: its experts are
  re-quantised (types not inspected), which adds format risk to a graph-correctness job, and Q4 fits.
- **Start with Flash.** Rejected: about 250 GB of weights.
- **Include vision and the MTP head in the first pass.** Rejected: each is its own subsystem with its own oracle; the text
  forward must be correct first.

## What would invalidate this decision

- The oracle disagrees with a reading in the "graph" section and the discrepancy is not a bug on our side (llama.cpp and the vLLM
  reference differ); then the spec changes first, and this ADR gets an addendum.
- llama.cpp's `nemochonk` graph is reworked upstream (the arch is five days old, and the PRs touching it are still landing);
  the oracle commit gets pinned in the spec, as ADR 0024 did for DeepSeek V4.1.
- Real-file memory use on this machine exceeds the arithmetic above (for example the page cache cannot hold the experts and the
  run thrashes); then the first real target becomes `UD-Q3_K_XL` or `UD-Q2_K_XL`, or the host LRU path (ADR 0021 stage 6) is
  brought forward.
- Mistral's final (non-preview) release changes tensor layout or the template; previews are explicitly not final, and external
  red-team results are promised for January.
- The user decides the model is not worth the engine time (expected cost: a new recurrent mixer variant, a new indexer
  variant, a new router, a new pre-tokenizer, all CPU-first, no new quant format).

## Open questions (must be answered in the spec, not guessed)

1. Whether the vLLM reference clamps the dense FFNs and the shared expert like llama.cpp does (llama.cpp: yes, everywhere).
2. `dsa.sharing` in `params.json` (`full` on a subset of blocks): the GGUF carries indexer tensors on all 8 attention blocks and
   llama.cpp uses them on all; what does `sharing` mean for the reference, and does it change numerics?
3. The Householder order and where decay and read sit (llama.cpp: decay on step 1, read on step 3); the vLLM reference should be
   checked against it, and upstream Strata's `GDP` doc says "exact FP32 WY chunked prefill", a different evaluation order whose
   float behaviour we would have to match to the same tolerance.
4. Top-k tie order of the indexer (libstdc++ order mattered for `deepseek32`).
5. Whether `exp_probs_b` ever enters the weights (llama.cpp: no).
6. `tekken-num3` pre-tokenizer regex (answered: llama.cpp's, implemented and checked, S26-R008).
7. The MTP head's graph (it is a separate attention + MoE block with its own indexer) for the later decision.

## Sources

- Model cards and `params.json`: `huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview`, `.../NemoChonk-Flash-422B-A24B-Preview`.
- Unsloth GGUF repo and guide: `huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`, `unsloth.ai/docs/models/mistral-5-nemochonk`
  (file sizes and KLD table are theirs; the tensor list above was read from the real Q4 shard-1 header, first 64 MiB, by range request).
- llama.cpp: `src/models/nemochonk.cpp`, `conversion/nemochonk.py`, `src/llama-graph.cpp` (`build_relu_clamp`, `build_moe_ffn`), PRs
  #35028, #35052, #35070, #34174.
- Upstream Strata: `docs/NEMOCHONK.md`, `docs/nemochonk/NEMOCHONK_ENGINE_ARCHITECTURE.md` (listed, not yet read in full).
- Mistral vLLM fork: `github.com/mistral/Mistral5-NemoChonk-Preview`, commit `16916ca8`.
- Third-party press coverage (MarkTechPost, 2026-12-18) for the release date and positioning only.
