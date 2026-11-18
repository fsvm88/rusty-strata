# VRAM reduction: compression and deduplication candidates

Request (user): "Can we look for strategies to reduce VRAM usage? I'm thinking compression/deduplication."

**Status: analysis plus two offline measurements on the real IQ3_S pack. Nothing was built or run on the engine.** The
literature comes from search snippets (not full papers; the authors' own numbers, unreplicated). The measurement scripts
were throw-away and are not committed; the method is described so it can be redone.

## 1. Where the VRAM goes (IQ3_S, 8k, KV Q8, 4096 + 8192 MiB knobs; from `research/qwen4exp-speed-pass-2.md`)

| part | MiB / GB | note |
| --- | ---: | --- |
| dense weights | ~4,041 MiB | attention/SSM, output head, hyper-connection (hc) matrices, router; `token_embd` is **not** on the device (read from the host) |
| expert tier (VRAM-resident experts) | 8,192 MiB | the cache knob; the cold set lives in host RAM / SSD |
| KV, chunk scratch, staging | ~0.9 GiB | KV grows with context: 15.07 -> 15.76 -> 16.68 GB peak at 8k/32k/64k (f16) |
| HIP runtime/driver below the engine | ~1.1 GiB | queues, page tables, scratch; not engine allocations |

Each extra GiB of expert cache buys about **+2% decode** (the speed-pass-2 slope), so VRAM savings convert to speed only
weakly. The larger payoffs are context length and fitting configurations at all (IQ3_S at 64k currently fails to start at
the 8192 MiB cache; `research/local-setup-benchmarks.md`, "Third run").

## 2. What the dense 4 GB is made of (measured from the IQ3_S GGUF headers; 4.64 GB total non-expert, non-PLE)

Q6_K 1.88 GB (output head 0.52, `attn_qkv` 0.47, `ssm_out` 0.37, attention/gate/output); **BF16 1.40 GB** (the four
hyper-connection matrix groups, `hc_{attn,ffn}_{down,up}`, 314.6 MB each); IQ4_XS 0.51 (mostly `token_embd`, host side);
Q5_K 0.35; **F32 0.26** (`ffn_gate_inp`, the routers); Q4_K 0.20.

## 3. Measurements (IQ3_S layers 0, 23 and 47, every non-PLE tensor of those layers plus the global tensors; 4.59 GB sampled)

Method: for each tensor, the Shannon entropy of the byte at each position inside its quantisation block (order-0 per
position, i.e. the best a static per-position Huffman/ANS coder could do), reported as a percentage of the raw size; and
the fraction of identical blocks (a 64-bit hash of every block) within the tensor and across the three layers.

| tensor group | order-0 coded size | exact duplicate blocks |
| --- | ---: | --- |
| quantised experts (IQ4_NL, IQ4_XS, IQ3_XXS, IQ2_S) | **94.8-96.6%** of raw | **none** (100% unique) |
| quantised dense (Q6_K, Q5_K, IQ4_XS) | 96.1-98.2% | none |
| **BF16 hc matrices** | **68.9%** of raw | not meaningful (2-byte blocks) |
| all sampled tensors | 95.1% | |

- **Lossless entropy coding of the quantised weights is worth 3.5-5%**, because the formats are already dense. On the
  8,192 MiB expert tier that is about 0.3-0.4 GiB, and it needs a decode inside the matvec. Caveat: this is a static
  per-byte-position model; nibble-level or context models could gain a few points more, but not tens of percent.
- **Exact deduplication finds nothing.** No two quantised blocks are identical, within a tensor or across layers.
- **BF16 is the exception:** a DFloat11-style exponent coder gets to about 69% of raw (the paper claims about 70%, which
  this matches), so the 1.4 GB of BF16 could shrink by about 0.43 GB losslessly (bit-identical, but with a new decode path).

## 4. Literature

- **Lossless weight coding on the GPU.** [DFloat11](https://arxiv.org/abs/2504.11651) (NeurIPS 2025): Huffman on the BF16
  exponent, ~70% size, bit-identical output, small LUTs in shared memory and block-level decompression; it targets BF16.
  A fixed-length, bitmap-coded format that decodes inside the GEMM loop is argued to matter more than maximal entropy
  efficiency ([ZipServ](https://www.emergentmind.com/topics/zipserv)). [Approaching Shannon Bound with Lossless LLM Weight
  Compression](https://arxiv.org/pdf/2606.15789) (2026) integrates entropy decoding into the GEMM and reports up to 1.6x
  throughput in SGLang; [EntroLLM](https://arxiv.org/html/2505.02380) applies Huffman to quantised edge models. A small
  unreviewed repo ([ecq](https://gh.r-mj.com/drxddy/ecq)) claims 1.1-1.5 bits of entropy for 4-bit weights and proposes rANS
  with a fused kernel; **our measurement of GGUF block formats (5%) does not support savings of that size** (those packed
  formats are not plain 4-bit integers). Almost all published work targets BF16/FP8, not k-quant or IQ blocks.
- **Expert deduplication that is lossy.** [D2-MoE](https://arxiv.org/abs/2502.17298) (ICML 2025): a Fisher-weighted merged
  base expert plus per-expert deltas compressed by SVD, plus structured pruning of the base; reports 40-60% compression
  with >13% better results than other compressors on Mixtral, Phi-3.5, DeepSeek and Qwen2 MoEs
  ([code](https://github.com/lliai/D2MoE)). [BitsMoE](https://www.alphaxiv.org/abs/2606.00079.md) combines a shared SVD
  basis with mixed-precision quantisation; [LightMoE](https://www.alphaxiv.org/abs/2603.12645) replaces redundant experts
  with small modules and a low-cost recovery. None of these was tested on a 512-expert top-10 model, none on top of an
  already 2-4 bit pack, and all change the weights (quality cost unmeasured here). MoBE and DeltaMoE returned no results.
- **Expert pruning** (`research/moe-pruning.md`) reduces the cold set but not the fixed VRAM tier.

## 5. Candidates, ranked by (VRAM saved, risk) for the IQ3_S pack

| # | candidate | saves | quality | cost | note |
| ---: | --- | ---: | --- | --- | --- |
| 1 | **Share one scratch arena** between decode `Work4` and prefill `Chunk4` (they never run together), and shrink or reuse staging buffers | ~0.3-0.5 GiB (the ~0.9 GiB of engine buffers) | bit-identical | allocation refactor in `model4.rs` (also the open fix for the IQ3_S 64k start, which fails in `Chunk4::new` after `load_placed`) | **do first**; the only candidate with no quality or speed cost |
| 2 | hc matrices BF16 -> Q8_0 | ~0.66 GB (8.5 vs 16 bits) | lossy, small, **KLD unmeasured**; the official UD pack already stores them as Q8_0 | the Q8_0 matvec path exists | needs a KLD check against the Swift BF16 reference |
| 2b | hc matrices: lossless exponent coding (DFloat11-style) | ~0.43 GB | bit-identical | new decode kernel for the hc matvecs | alternative to #2 if bit-identity matters |
| 3 | `attn`/`ssm`/`output` Q6_K -> Q5_K | ~0.30 GB (1.88 GB x 16%) | lossy, KLD unmeasured | re-quantisation tool | the head and gates are the sensitive ones |
| 4 | routers F32 -> F16/BF16 | ~0.13 GB | **routing flips possible**; the F32 routers back the exactness claims | low | not recommended |
| 5 | lossless entropy coding of the expert tier | ~0.3-0.4 GiB | bit-identical | decode inside every expert matvec on the hot path | not worth it: 4-5% of the tier for a kernel rewrite |
| 6 | low-rank/delta expert sharing (D2-MoE style) | potentially GBs | lossy, large, **unmeasured** on this architecture | research-sized (new format, new kernels, calibration) | a pruning-class project; see `research/moe-pruning.md` |
| 7 | KV: Q4 instead of f16 at long context | 128k fits only at Q4 | measured in Q4c (small) | exists today | already available as `--kv q4` |

Combined realistic, no-quality-risk saving (#1) is about 0.3-0.5 GiB, i.e. roughly +0.6-1% decode through the larger
cache; with #2 about 1 GiB. These are estimates from the table above, not measured on the engine.

## 6. Suggested next steps (each gates the next)

1. Fix the post-`load_placed` allocations (candidate 1): it removes a failure, and the arena is the experiment's first
   half. Measure the footprint before/after with the same `rocprofv3 --memory-allocation-trace` method.
2. KLD of the hc-Q8_0 variant against the Swift BF16 reference (candidate 2), using the existing KLD harness; adopt only
   if the added KLD is well inside the 0.2 budget with IQ3_S's 0.145 already spent.
3. Leave expert-tier compression and delta sharing for after the pruning measurements, since they interact (a pruned
   expert set changes what is worth compressing).

## 7. Step 1 measured: the scratch arena is not worth building

The plan was to share one scratch arena between decode (`Work4`) and prefill (`Chunk4`) and save ~0.3-0.5 GiB. The
allocation attribution (a temporary backtrace on every device allocation of 4 MiB or more, IQ3_S, 8k, KV Q8, 4096 +
8192 MiB knobs, loaded and warmed; the trace code was removed) shows that estimate was wrong:

| allocation (>= 4 MiB each) | MiB | note |
| --- | ---: | --- |
| expert tier (`Mat::load_routed`) | 8,191 | the cache knob |
| dense weights (`Mat::load_in`, three sites) | 3,868 | |
| `Chunk4::new` (prefill chunk scratch, 16 buffers) | 230 | sized by `cap` rows: `min(256, 128 MiB / ((context + 256) x heads x 4))` = 165 at 8k, 21 at 64k |
| `gemm::Inner::ensure` (f16 GEMM dequant buffers, lazy, high-water) | 110 | allocated at the first prefill, not at load |
| KV cache (24 buffers) | 96 | Q8 at 8k; grows with context |
| per-layer state (12 buffers) | 48 | |

`Work4` (decode scratch) is under 10 MiB in total, so aliasing it with `Chunk4` saves almost nothing: **the arena idea
is dead**. The only size knob is `Chunk4`'s row count. Measured with a temporary `STRATA_CHUNK_SCORES_MIB` override
(128 default; fresh server per setting, 3 reps, interleaved repeats; the knob was reverted):

| score budget | cap at 8k | card used after warm | prefill tok/s @512 / @2048 | decode |
| ---: | ---: | ---: | --- | --- |
| 128 MiB (default) | 165 | 14,345 / 14,336 MiB | 90.9 / 100.1 and 102.0 / 108.4 | 20.2-21.3 |
| 64 MiB | 82 | 14,194 / 14,188 MiB (-150) | 80.5 / 88.9 and 87.4 / 85.6 (-12 to -20%) | 19.5-21.0 |
| 32 MiB | 41 | 14,115 MiB (-230) | 70.2 / 76.1 (-25%) | 19.6 / 15.6 |

Halving the chunk saves about 150 MiB and costs 12-20% of prefill speed (each chunk re-dequantises the weights for the
GEMM, so rows per chunk matter), decode unchanged within the run-to-run noise. 150 MiB is worth about +0.3% decode
through the expert cache at the 2%-per-GiB slope, so this is a bad trade; the default stays at 128 MiB.

Consequence for the plan: the lossless saving left on the list is candidate 2b (about 0.43 GB). The lossy candidates
2 and 3 need a KLD measurement, and **the repo has no tool that computes KLD** (the KLD figures in these docs are the
vendors' own, `qwen4exp-ssd-queue.md`); the server has no logprobs.

## 8. The KLD tool, step 2 (hc to Q8_0) and the 2b / 3 re-estimates

### 8.1 `strata kld` (new developer command, commit `445387b`)

`strata kld --model GGUF [--vram-budget-mib N --expert-cache-mib N --expert-profile F --kv q8] --text F... --save REF`
writes the token ids and the full f32 logits of every position (HIP engine only, `Engine::teacher_logits`, windows of 8
tokens); `--reference REF` reruns the same tokens and prints mean/median/p90/p99/max KLD of the reference distribution
against this run, top-1 agreement and the largest absolute logit difference. The reference is about 1 MB per token
(4,374 tokens = 4.3 GB) and must not sit on a tmpfs (`/tmp` is one here): it lives in `~/src/kld-work/`
(five 1-5 KB documents: two Rust files, two Markdown, one shell script; not committed). **The reference is the
unmodified IQ3_S pack, not BF16** (no BF16 file is local), so every number is KLD *added* to IQ3_S; KLD does not add
across steps, and the vendor's 0.145 (vs BF16) cannot be summed with it, so the user's 0.2 budget cannot be checked
directly from these figures.

Validation, both required before trusting a number:

| run | mean KLD | p99 | top-1 | max abs logit diff |
| --- | ---: | ---: | ---: | ---: |
| noise floor: IQ3_S vs IQ3_S in a fresh load | **0.000000** | 0 | 100.00% | **0** (bit-identical) |
| positive control: IQ2_XS vs the IQ3_S reference | **0.2399** | 2.664 | 82.88% | 17.5 |

The floor is exactly zero, so any later difference is the change under test, and `--reference` doubles as a
bit-identity check. The control lands where the vendors' cards put the gap (IQ2_XS 0.341 and IQ3_S 0.145 vs BF16).

### 8.2 Step 2: hyper-connection down/up to Q8_0 (**on by default in fast mode**, `STRATA_HC_Q8_0=0` turns it off)

`Mat::load_as_q8_0` requantises the BF16 `hc_{attn,ffn}_{down,up}` and `output_hc_{down,up}` at load with the reference
Q8_0 quantiser (the `inject` matrices stay BF16, as in the official unsloth packs, which store exactly `down`/`up` as
Q8_0). Unit test: `requantising_16_bit_rows_to_q8_0_is_within_half_a_step`.

| arm (IQ3_S, 8k, KV Q8, fresh server, 3 interleaved rounds) | card used after warm | decode tok/s | prefill tok/s @512 |
| --- | ---: | ---: | ---: |
| base, 8192 MiB cache | 14,325 MiB | 27.69 (sd 0.56) | 101.2 (sd 2.0) |
| `STRATA_HC_Q8_0=1`, 8192 MiB cache | **13,557 MiB (-768)** | 27.79 (sd 0.15) | 106.1 (sd 4.2) |
| `STRATA_HC_Q8_0=1`, cache raised to 8750 MiB | 14,118 MiB (-207) | **28.37 (sd 0.30)** | 107.2 (sd 1.3) |

- **Footprint -768 MiB**, more than the 563 MiB of weight bytes (1.26 GB x 8.5/16); the difference is not explained
  (not chased). **Decode is flat** at the same knobs (no kernel penalty from the Q8_0 path). Spending the saving on the
  cache gives **+2.5%**, with n = 3 and sd 0.3-0.6, so it is at the edge of the noise.
- **Quality: added mean KLD 0.0245** (median 0.0035, p90 0.058, p99 0.237, max 5.04), **top-1 agreement 94.2%**, max logit
  difference 12.1, against the 0.2399 / 82.9% of dropping a whole quant tier. About a tenth of the IQ3_S->IQ2_XS gap,
  but 5.8% of positions flip their top choice. Part of it is the Q8_0 quantisation of the hc input activations that the
  Q8_0 path adds (not separated from the weight error).
- **Acceptance check passed:** IQ3_S at 64k f16 with the 8192 MiB cache now starts (it failed before) and decodes at
  22.2 tok/s, peak 15.86 GB (`-r3e`; the last good run peaked at 16.68 GB).
- Reading: 768 MiB buys +2.5% decode (if spent on the cache) or a 64k start for 0.0245 KLD.
- **Decision (user): adopt it as the default, keep the cache at 8192 MiB.** The user accepts the quality cost
  (about 0.145 -> 0.17 against BF16 if the two simply added, which is only an approximation: KLD does not add, and the
  0.0245 is against the IQ3_S pack, not BF16), prefers the freed 768 MiB as headroom to a +2.5% / 207 MiB trade, and
  27.79 tok/s is good enough. So the arm in use is the middle row of the table.
- **Where it applies:** only in the fast matvec mode (`Hip::hc_q8_0()` = fast and not `STRATA_HC_Q8_0=0`), the mode the
  server runs. The exact kernels (the default of `Hip::open`, "CPU bit for bit", ADR 0029) keep every weight as stored,
  which keeps the synthetic device-vs-CPU comparisons valid (flipping the default first broke three of them; fixed by
  this scoping, not by editing the tests). The official unsloth packs already store these matrices as Q8_0, so nothing
  changes for them. Verified on the real pack after the change: card used 13,567 MiB by default against 14,331 MiB with
  `STRATA_HC_Q8_0=0`, decode equal within noise (25.46 vs 25.64 in a post-build session, both slower than the earlier
  27.7 because they ran right after a build and a CI run).

### 8.3 Step 2b re-estimated (not built)

Offline measurement on all 98 BF16 hc down/up tensors of the IQ3_S pack: the biased exponent has **2.84 bits** of entropy
(41 distinct values, no zeros), 99.8% of 32-element blocks fit a 4-bit exponent delta (99.5% at 64, 99.1% at 128) and
61% fit 3 bits. A fixed-length layout (sign + 7 mantissa bits in a byte, a 4-bit delta, an 8-bit block base) is
**12.25 bits per weight, 76.6% of raw: about 0.29 GB saved on the 1.26 GB**, not the 0.43 GB of an ideal Huffman coder.
It is also invasive: 81 BF16 mentions in `kernels.hip` and every hc launch variant (single-row matvec, the row-batched
prefill kernels, the pair launch, the four-rows-per-wave `up` with the fused combine, the GEMM dequantiser for prefill)
would need a compressed-format twin. And it competes with step 2 on the same tensors (Q8_0 saves more, 0.59 GB of
weights). **Not built: about 0.3 GB for five kernel variants, below what any run here can resolve.**

### 8.4 Step 3 re-estimated (not built)

Q6_K -> Q5_K on the attention/SSM matrices saves 1.36 GB x (1 - 5.5/6.56) = **about 0.22 GB** (0.30 GB with the 0.52 GB
output head, the sensitive one). The repo has no Q5_K quantiser (only Q8_0 and Q8_K); a faithful k-quant scale/min
search is a real implementation, requantising from Q6_K without an importance matrix compounds error, and the gain is
about +0.4% decode. **Not built.**

### 8.5 What is left

Step 1 (scratch arena): measured, dead (section 7). Step 2: built and measured, opt-in. Steps 2b and 3: re-estimated at
0.29 GB and 0.22-0.30 GB for substantial work and (3) a lossy change, so they were stopped before the work and are
recorded here with the numbers that decide them. Cheaper levers than these remain: expert pruning (`moe-pruning.md`), and
the `Chunk4`/post-`load_placed` allocation order (`local-setup-benchmarks.md`, "IQ3_S at 64k").

