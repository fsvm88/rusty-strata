# MoE expert pruning and weight pruning: literature and the UD-Q4_K_XL viability study

Date:. Request (user): "gather all research (also fresh) on both expert and weight pruning ... then investigate
UD-Q4_K_XL pruning if it's viable."

**Status: research and analysis only. Nothing here was built or run on the engine.** The literature below comes from web
search snippets and abstracts (the searches did not open the full papers); every number is the authors' own and none was
independently replicated or reproduced here. The file-size numbers in the second half were measured locally from GGUF
headers. This is speculative design material per the documentation convention, not current architecture.

## 1. Literature: expert-level pruning (whole experts removed)

| Work | Idea | Reported result (authors' own) |
| --- | --- | --- |
| [REAP](https://arxiv.org/abs/2510.13999) (Cerebras, ICLR 2026; [blog](https://www.cerebras.ai/blog/reap), [code](https://github.com/CerebrasResearch/reap)) | One-shot: score each expert by router gate value x activation norm over calibration data, drop the lowest per layer. Argues pruning beats merging because the router keeps independent control of surviving experts. | Coding: mean drop 2.8% at 25% and 8.0% at 50% compression; merging methods lose >20% at 50%. Near-lossless 50% on Qwen3-Coder-480B and Kimi-K2. Qwen3-30B-A3B at 25% (96 experts): 0.9562 vs 0.9672, 56.9 -> 43.4 GiB ([llm-compressor example](https://docs.vllm.ai/projects/llm-compressor/en/latest/examples/reap_expert_pruning/)). |
| [REAM](https://huggingface.co/papers/2604.04356.md) (2026) | Merge less-salient experts into protected salient centroids ("pseudo-pruning"). | Near-uncompressed generative performance at 25%. |
| [Prune, Don't Merge](https://arxiv.org/abs/2611.12240) (2026) | REAP vs REAM on multilingual production tasks. | REAP significantly better in 16 of 20 comparisons, REAM in 2. |
| [Half the Experts, All the Code](https://arxiv.org/html/2607.16721) (2026 preprint) | Coding-calibrated one-shot domain pruning. | 50% of experts removed with HumanEval+ statistically unchanged; MBPP+ varies by model family. Authors: results are family-specific until functionally validated. |
| [How to Score Experts](https://arxiv.org/pdf/2606.15716) (2026) | Unified formulation of expert-scoring criteria. | Snippet did not show results; not summarised. |
| [Router Sensitivity Under Lightweight Fine-Tuning](https://arxiv.org/pdf/2608.07890) (2026) | Router sensitivity identifies prunable experts. | Not summarised (title/snippet only). |
| [Pruning and Distilling MoE into Dense Models](https://arxiv.org/pdf/2605.28207) (2026) | Prune then distil an MoE down to a dense model. | Not summarised (title/snippet only). |
| [Retraining-free MoE compression survey](https://arxiv.org/pdf/2603.02217) (2026) | Survey. | Attributes much post-compression degradation to **router miscalibration**; excludes quantization from scope. |
| [MoE-Pruner](https://arxiv.org/pdf/2410.12013) | Router hints added to a Wanda/SparseGPT-style metric (weight level, see section 2). | Mixtral-8x7B 50%: perplexity 0.22-0.31 better than Wanda/SparseGPT. |
| [Less is MoE](https://arxiv.org/pdf/2606.05538) (2026) | Structured intermediate-dimension trimming for domain-specialist MoEs. | Cites reports that Wanda 2:4 on Mixtral 8x7B hurts general benchmarks and nearly collapses math. |
| AIMER (arXiv 2603.18492, seen only in a reference list) | Calibration-free, task-agnostic expert pruning. | Unverified. |

Community artifacts: [Cerebras Qwen3-Coder-REAP-25B-A3B](https://huggingface.co/cerebras/Qwen3-Coder-REAP-25B-A3B) (a 20%
prune of Qwen3-Coder-30B-A3B reported at HumanEval 94.5 vs 92.1 base, MBPP 87.3 vs 87.6), a 37%-pruned Qwen3-Coder-30B
([HumanEval 88.4 vs 92.1](https://huggingface-proxy-6ci.pages.dev/continuum-ai/qwen3-coder-30b-a3b-compacted-19b-256k), GGUF
Q4_K_M/Q5_K_M/Q8_0), [unsloth Qwen3-Coder-REAP-363B-A35B GGUF](https://huggingface.co/unsloth/Qwen3-Coder-REAP-363B-A35B-GGUF),
a Qwen3.5-28B REAP build reporting llama.cpp perplexity 6.83 -> 9.51 at 20%, and a 50% NVFP4 build with no quality numbers.
**No KLD numbers for pruned-then-GGUF-quantized MoEs were found**; community builds report task scores or perplexity. A
commenter reports earlier pruned Qwen3-30B builds held English but broke on Russian and looped (anecdote, one Reddit
comment).

Takeaways: (1) calibration data decides what survives (code-calibrated prunes keep code and lose the rest); (2) per-layer
uniform pruning (same number of experts per layer) is the norm; (3) all of this was done on 30B-480B models with 64-256
experts, **not** on a 512-expert top-10 model like `qwen4exp`.

## 2. Literature: weight-level pruning (single weights or fixed patterns)

| Work | Idea | Reported result |
| --- | --- | --- |
| [SparseGPT](https://arxiv.org/pdf/2301.00774v3.pdf) | Hessian-based one-shot, with weight updates to compensate; unstructured, 2:4, 4:8. Stated to be compatible with weight quantization. | Standard 50% baseline. |
| [Wanda](https://github.com/locuslab/wanda) | Score = `|W| x ||X||` per weight from calibration activations; no gradients, no Hessian. | Similar to SparseGPT on most benchmarks. |
| [ROSE](https://arxiv.org/html/2603.05878v1) (2026) | Reordered SparseGPT. | Beats SparseGPT on Llama-2/3 and Mistral-7B. |
| [SparseLLM](https://arxiv.org/pdf/2402.17946), [BESA](https://arxiv.org/pdf/2402.16880) | Global / blockwise sparsity allocation. | BESA joint with quantization beats Wanda applied after quantization. |
| [STUN](https://arxiv.org/pdf/2409.06211) (ACL 2025) | **Expert pruning first, then unstructured pruning**; argues expert removal does not raise kurtosis, so the model stays robust to the unstructured step. | Mixtral-8x7B-Instruct at 65% sparsity: GSM8K 25.09% vs 1.29% for unstructured only. Arctic 480B: near-zero loss at 40%. |
| [Optimal Brain Restoration](https://www.iclr.cc/virtual/2026/poster/10009140) (ICLR 2026) | Joint quantization + sparsification with error compensation. | +1.4 perplexity on Llama2-7B at W4A4KV4 + 50% sparsity (baseline SparseGPT+GPTQ). |
| [Prune-then-Quantize or Quantize-then-Prune?](https://arxiv.org/pdf/2603.18426) (2026) | Effect of the order of the two steps. | Not summarised. |
| [TOGA](https://arxiv.org/html/2606.07819v1) (2026) | Joint structural pruning + mixed precision. | 45% sparsity + W3A3 or 59% + W4A4 at one ratio. |
| [Hardware-Native Joint Sparse-Quantization for Trillion-Scale MoE](https://arxiv.org/pdf/2610.02241) (2026) | Joint sparse-quantized MoE with a grouped sparse GEMM kernel. | Abstract not retrieved; not summarised. |
| [Minitron](https://arxiv.org/html/2407.14679v1) / [in practice](https://arxiv.org/html/2408.11796v3) | Dense width/depth pruning plus distillation recovery. | Needs real training compute; width pruning beats depth in accuracy, depth is faster. |
| [Fewer Weights, More Problems](https://arxiv.org/abs/2510.07985) (ICLR 2026) | Security: a model can hide malicious behaviour that only appears **after** Magnitude/Wanda/SparseGPT pruning. | Up to 95.7% jailbreak, 98.7% refusal, 99.5% content injection after pruning. Relevant if we ever prune third-party weights. |

Storage formats for unstructured sparsity: [Endor](https://arxiv.org/abs/2406.11674) (bitmap of non-zeros),
[SpInfer](https://home.cse.ust.hk/~weiwa/papers/eurosys25-fall-spinfer.pdf) (tensor-core-aware bitmap),
[CS256](https://iclr.cc/virtual/2025/33502) (tiled hierarchical index), MACKO (4-bit deltas; claims 60% sparsity matches
8-bit quantization storage). A bitmap costs about 1 bit per element whatever the weight precision.

**Arithmetic for our formats** (derived here, not from a paper): break-even sparsity for a 1-bit-per-element mask is
`1/bpw`. At IQ2_S (2.56 bpw) a pruned weight set must be >39% sparse just to match the dense size; at 4.5 bpw (Q4_K) >22%;
at 30% sparsity on IQ2_S the cost is 0.7 x 2.56 + 1 = 2.79 bpw, larger than dense. 2:4 costs 0.5 bpw of metadata, so
4.5 bpw -> ~2.75 bpw (-39%) and 2.56 -> ~1.78 (-30%), but quality at 50% sparsity on top of 2-bit weights is unknown and
likely bad. No GGUF type stores sparse blocks and our HIP kernels have no sparse matvec; sparse GEMM is reported to give
little speed-up on MoEs. **Per-weight pruning only pays on the 4-6 bit packs and needs new formats and kernels; expert-level
pruning needs neither.**

## 3. What our packs are made of (measured from GGUF headers)

Tool: a throw-away header parser (not committed). Totals match on-disk sizes to 0.01 GB. Architecture `qwen4exp`: 48
layers, **512 experts, 10 used per token**, expert FFN width 640, embedding width 2560, one shared expert per layer.

| pack | file | PLE table (`per_layer_token_embd`, IQ4_NL, 160 x 320,001,536) | routed experts | attention/SSM/other |
| --- | ---: | ---: | ---: | ---: |
| Swift IQ2_XS | 68.15 GB | 28.80 | ~35.5 | ~3.8 |
| Swift IQ3_S | 83.74 GB | 28.80 | ~50.3 | ~4.6 |
| unsloth UD-IQ1_M | 68.01 GB | 28.80 | ~34.8 | ~4.4 |
| unsloth UD-Q4_K_XL | 111.33 GB | 28.80 | ~77.0 | ~5.5 |

The PLE table is already SSD-streamed (S11, `STRATA_PLE_STREAM`), so it costs disk only. The routed experts are the RAM
and VRAM cost. Expert quants are mixed per tensor: Q4_K_XL is Q4_K (44.35 GB), Q5_1 (27.05), Q8_0 (4.46) and Q5_K (1.15);
the Swift packs use IQ2_S, IQ2_XXS, IQ1_M, IQ3_XXS, IQ4_NL and an unnamed 2.25 bpw type (GGML type id 42).

## 4. UD-Q4_K_XL pruning: viability

Average routed expert in Q4_K_XL: 77.0 GB / (48 x 512) = ~3.1 MB. File size after pruning a fraction `p` of experts
uniformly per layer: `111.3 - 77.0 p`:

| p | experts kept per layer | file | routed experts |
| ---: | ---: | ---: | ---: |
| 0% | 512 | 111.3 GB | 77.0 |
| 25% | 384 | 92.1 GB | 57.8 |
| 30% | 358 | 88.2 GB | 53.9 |
| 35% | 333 | 84.4 GB | 50.1 |
| 37.5% | 320 | 82.4 GB | 48.1 |

- **The comparison that matters:** ~35% pruning puts Q4_K_XL at IQ3_S's size (experts 50.1 vs 50.3 GB). The pruned pack is
  only worth building if its KLD against the unpruned BF16 beats IQ3_S's **0.145** at that size, and passes the Q8 gate
  (IQ3_S 5/5). Q4_K_XL's own unpruned KLD is **not recorded in these docs** (unmeasured here); published Unsloth cards
  may carry it. The user's ceiling is KLD <= 0.2.
- **What it would and would not buy:** expert pruning does not change experts used per token (still 10), so decode compute
  is unchanged; the gain is a smaller cold set, which raises the host-cache hit rate and lets a pack fit (at 111 GB the
  Q4_K_XL stress test is not a supported configuration; its 77 GB of experts cannot stay in 62 GB RAM). Versus IQ3_S the
  pruned pack buys quality-per-byte, not speed.
- **Mechanics (to verify against the loader, not yet checked):** routed expert tensors are stacked 3D tensors with the
  expert index outermost, so keeping a subset is a contiguous byte slice per kept expert in each tensor, in whatever quant
  type that tensor already has (no re-quantization, the REAP-vs-merging storage argument). The router matrix and any
  router bias must drop the matching rows. `expert_count` is one global metadata value, so pruning must keep the **same
  count in every layer** unless the engine learns per-layer counts (it assumes a single `n_expert` in `expert_plan.rs`, the
  profile format `STRP`, the placement tables and the host LRU). Shared expert, attention, SSM and PLE are untouched.
- **Open risks:** (1) the usage skew of a 512-expert, top-10 model is **unmeasured**: the existing `expert-profile.bin`
  files hold only a ranked list of the hottest 4,191 (layer, expert) pairs with no counts, so they cannot tell whether the
  bottom 35% carries 1% or 10% of the gate mass; (2) fine-grained experts (640-wide, 512 per layer) may be less redundant
  than the 64-256 expert models in the papers; (3) calibration bias (code-heavy calibration breaks chat/multilingual);
  (4) router miscalibration after removal (the survey's main failure cause; a router-bias rescale or a tiny fine-tune may
  be needed); (5) KLD may look fine while long agentic traces drift, as the Q8 gate warns, so KLD alone is not enough.

**Verdict: plausible but unproven; worth a cheap measurement before any build.** The size arithmetic works (35% pruning of
Q4_K_XL reaches IQ3_S's footprint), and the literature supports 25% pruning at small accuracy cost on other MoEs, but
nothing in the literature or in our data covers this architecture, and IQ3_S is already a good point at that size.

### Proposed measurement plan (none of it run; each step gates the next)

1. **Instrument routing (small engine change, no new subsystem).** Log per-(layer, expert) token counts and gate-weighted
   activation norm over a mixed calibration set (code, chat, math, tool use, long context, multilingual) on the CPU engine
   or an existing device path. Report the cumulative gate-mass curve per layer. **Go/no-go:** if the bottom 35% of experts
   in a typical layer hold more than ~5% of the gate mass, stop.
2. **Mask-only KLD curve (no file rewrite).** Set the router logit of the lowest-scored experts to minus infinity at
   p = 10/20/30/35% and measure KLD against the unpruned model with the same harness used for the quant KLDs. Needs the
   unpruned reference at a quality the machine can run; Q4_K_XL itself runs from SSD (slow), so evaluate on a short fixed
   text set. Compare the curve to IQ3_S's 0.145.
3. **Held-out check.** Keep the Q8 gate tasks and freshbench out of the calibration set; run them on the masked model.
4. **Only then** write a pruned GGUF (slice experts, router rows, `expert_count`) and the per-layer-count question.
5. A new top-level tool (an `xtask` or CLI subcommand for pruning) needs the user's sign-off before it is added.

The benchmark machine is busy with the `-r3` freshbench sweep, so none of steps 1-3 can start before it finishes.

## Sources

Search-derived and unverified beyond the abstracts; see the inline links above. Local measurements: GGUF headers of
`/var/lib/strata/Strata-data/models/{swift-IQ2_XS,swift-iq3_s,unsloth-iq1_m,qwen38-flash-next-q4_k_xl}`; IQ3_S KLD 0.1447
and IQ2_XS 0.3413 from the Swift card, UD-IQ1_M 0.3147 from Unsloth's card (`qwen4exp-ssd-queue.md`, different
references, not a ranking).

## 5. Why the live expert-cache hit rate is ~46%, and what pruning half the experts would and would not buy

Trigger: two benchmark passes through the live `strata.service` (Swift IQ3_S, 8,192 MiB device tier, 4,191 of 24,576 experts = 17.1%)
gave a measured hit rate of **45% and 46.5%** (`strata_expert_cache_hits/misses_total`; per-expert placement, so counted on the
device, not derived), against the 62-68% in `qwen4exp-ssd-queue.md` (Q4, repeated prompts, "warmed"). Analysis only, from the saved
routing records (`route.bin`) dumps (`tools/analysis/route_hit_model.py`, `route_prune_transfer.py`); nothing was
built or run on the engine, and no quality (KLD) was measured.

**The 46% is what the routing skew allows, not a bug.** The usage CDF of the 33k-token training corpus: the top 10/17/20/34/50% of
experts take 35.5/48.6/53.3/70.8/84.6% of the selections. A tier holding the best 17.1% therefore tops out near 49% on that corpus and
45-51% on held-out documents; the measured 46.5% sits at that ceiling (the adaptive swaps are doing their job). The 62-68% was a
repeated-prompt, in-sample figure (ADR 0021 shows the same gap: 79% in-sample, 42.5% held out).

**Hit rate is a property of the traffic's domain.** Same 4,191-expert budget, hit rate by placement source and traffic:

| placement from | on training corpus | on held-out docs | on the agent-prompt dump (1,836 tokens, one session) |
| --- | ---: | ---: | ---: |
| the shipped `iq3s-profile.bin` (IQ2_XS-era) | 27.5% | 28.4% | 48.4% |
| top-4,191 of the training corpus | 48.7% | 51.1% | 22.6% |
| top-4,191 of the same traffic (in-sample) | 48.7% | 59.4% | 75.5% |
| agent prompt, first half -> second half | | | 64.7% |

So a coherent single-domain session (a coding agent) can reach ~65% held out, general chat ~45-50%, and a placement from the wrong
domain 20-23%. The shipped profile is poor on general text (27%) and is rescued by the online swaps.

**Pruning half the experts (keep the top 50% per layer by usage), what the routing records say** (mass lost = the share of
selections that land on a removed expert and would have to be re-routed; "tier hit" = 8 GiB tier hit rate among the kept
selections, ignoring where the lost ones would go):

| calibrate -> evaluate | mass lost at keep 80/65/50% | tier hit, no pruning -> keep 50% |
| --- | --- | --- |
| general docs, even -> odd | 4.1 / 10.2 / 19.3% | 45.0 -> 55.8% |
| general docs, first half -> second half (topic drift) | 6.0 / 14.7 / 26.5% | 34.8 -> 47.4% |
| agent prompt, first half -> second half | 2.8 / 5.7 / 10.5% | 64.7 -> 72.3% |
| general corpus -> agent prompt (wrong domain) | 16.3 / 30.4 / 44.3% | 22.6 -> 40.6% |
| agent prompt -> general corpus (wrong domain) | 13.4 / 25.7 / 41.1% | 20.7 -> 35.1% |

Reading:
- **Capacity: yes, that is the real gain.** Keeping 50% halves the pack: ~25 GB of experts instead of ~50 GB, ~20 GiB of host RAM
  freed (IQ3_S leaves 7.6-9.9 GB `MemAvailable` today), half the pin-and-stage cold start, no SSD miss path. Or the same bytes at a
  higher quant (the Q4_K_XL study above: 35% pruned reaches IQ3_S size).
- **Speed: about +5-6%, not 2x.** Pruning lifts the tier hit rate by only 7-11 points (the tier covers 34% of the kept experts
  instead of 17%, on a skewed distribution), so host-resident reads fall about 20% (55% -> 44% of activations), the same order as the
  channel-dropping estimate (`ram-bandwidth.md` section 7). Estimate, not measured.
- **Quality risk is domain-dependent and unmeasured.** 10% of selections re-routed in-domain is the optimistic case; calibrated
  on the wrong domain 41-44% are lost. Usage is only a proxy for saliency (REAP weights by activation norm), and the literature's
  50% results (section 1) are coding-calibrated one-shot prunes that the authors call family-specific. A pruned pack is a domain
  specialist, not a general model.
- Caveats: the agent-prompt dump is one 1,836-token session; the train/held-out split is by document; "tier hit among kept" ignores
  re-routing (a removed expert's token goes to the next-best expert, which changes both the loss and the hit rate).

**Decisive next experiment (cheap, not built):** mask the least-used X% of experts per layer in the router (`-inf` logits; same
shape as the `STRATA_EMU_UP_TAU` emulation) with masks calibrated on (a) the general corpus and (b) a coding-only corpus, and score
`strata kld` on held-out general and held-out coding text. That gives the quality cost of each prune level and the true re-routed hit
rate before any repacking tool exists.

## 6. Are the Swift pack and the official base in the same weight basis? (measured)

Question (user): the traces come from the Swift IQ3_S pack, a post-trained derivative with a GSQ-RCO quantisation; can the kept-expert list be applied to the official `UD-Q4_K_XL` (or to the original BF16) instead? Tool: `cargo run --release -p strata-gguf --example pack_compare -- A.gguf B.gguf LAYERS|exact` (reads a few experts per layer, dequantises both sides, prints `|a-b|^2/|a|^2`; `exact` compares raw bytes of every tensor stored with the same type in both packs). Nothing was run on the engine.

- **GSQ-RCO is not a different basis.** The Swift packs use ordinary GGUF types (IQ3_XXS/IQ2_S/IQ4_NL/Q2_0 for experts, Q4_K/IQ4_XS/Q6_K elsewhere) that dequantise with the stock kernels; the engine has no un-rotation step. Swift IQ3_S against Swift IQ2_XS (same weights, two quantisations): same-index experts differ by 0.12-0.21 (2-bit quantisation noise), the control (expert `e` against `e+1`) by 1.8-2.2, i.e. uncorrelated. Expert `i` is the same expert in every pack.
- **Swift IQ3_S against the official UD-Q4_K_XL:** 413 of the 414 tensors stored with the same type in both are **byte-identical**, including every `ffn_gate_inp` router matrix, `hc_*` matrix, norm, `ssm_*`, indexer projection and PLE tensor in all 48 layers. The one difference is `blk.47.ffn_down_shexp` (Q8_0 both, relative difference 7e-4). Dequantised expert matrices differ by 0.013-0.069 (IQ4_NL/IQ3_XXS/IQ2_S/IQ4_XS against Q5_1/Q4_K), which is what the coarser side's quantisation noise alone gives; the controls are 1.9-2.1. Attention and shared-expert matrices differ by 0.0004-0.014, again quantisation noise against Q8_0.
- **What this does and does not show.** The routers are bit-identical and the experts correlate with their own index at noise level, so a kept-expert list from Swift traces selects the same experts in the official base pack. A small post-training change inside the experts would hide under the 0.05-0.07 noise of the 2-bit side and is **not excluded**; the one differing Q8_0 tensor (7e-4) hints that something small may differ. Sampled experts only (three per layer, layers 0, 3, 23, 47 for the quantised-against-quantised figures; the byte comparison covers all layers). The GGUF metadata names `Qwen3.8 Flash Next` (Qwen) as the base model; the BF16 source was not compared.
- **Consequence for the plan.** Slicing `UD-Q4_K_XL` (experts Q4_K/Q5_1/Q8_0 mixed) with the Swift-derived mask is consistent with the data. A router-mask KLD run on the Q4 pack itself is still the real test, since the traces and the pruned model are different quantisations.
