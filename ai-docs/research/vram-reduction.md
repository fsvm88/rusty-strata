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

