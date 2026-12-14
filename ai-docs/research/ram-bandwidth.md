# Reducing the host (RAM) bandwidth of decode: literature, measurements, plan

Request (user): "investigate how we can reduce RAM bandwidth requirements. Data dropping would be the obvious one, but
I'm wondering whether some form of smart compression is feasible. Things like: median value of weights is X, how many we
can drop in that neighborhood before performance really degrades."

**Status: literature (search snippets and abstracts, unverified, nothing replicated), one offline measurement on the real
IQ3_S and IQ2_XS packs (section 3), and a plan. No engine change was made for this study.**

## 1. Which bandwidth, and how much (derived, not measured today)

Decode on the IQ3_S pack reads 48 layers x 10 routed experts = **480 expert matrices-sets per token**, average
50.3 GB / 24,576 experts = **~2.05 MB per expert**, so ~0.98 GB of expert bytes per token. The 8,192 MiB device tier holds
17% of those bytes but, profile-driven, serves **62-68%** of the activations (the documented warmed hit rate,
`qwen4exp-ssd-queue.md`); the rest (32-38%, ~330-380 MB per token) are read by the GPU **from pinned host RAM over
PCIe 4.0 x16**, and ~7% of that (the host-LRU miss rate, documented 93% hit) comes off the SSD (~25 MB per token).
At 27.8 tok/s that is **~9-10 GB/s over PCIe** (of ~26 GB/s practical; speed pass 2 measured the host path as the CPU
root port, PCIe 4.0 x16, with no more to give from allocation flags or concurrent copies) and ~0.7 GB/s from the SSD.
Host DRAM itself is not the limit (this machine's 62 GB is dual-channel DDR4-3600: about 50 GB/s measured, `scripts/membw.c`, several times the 9-10 GB/s of expert bytes). So "RAM bandwidth" here means **bytes
per token that cross the PCIe link for host-resident experts**; a PCIe time of ~14 ms of a ~36 ms token suggests that cutting
those bytes by x% buys at most ~0.4 x% decode (an upper-bound estimate: the transfers partly overlap compute).

Not measured today: the per-token byte counters themselves (the hit-rate figures are the earlier documented ones).

## 2. Literature

| idea | what it removes | reported (authors' numbers, unverified) |
| --- | --- | --- |
| **TEAL** ([arXiv 2408.14690](https://arxiv.org/abs/2408.14690), ICLR 2025; [code](https://github.com/FasterDecoding/TEAL), [blog](https://together.ai/blog/teal-training-free-activation-sparsity-in-large-language-models)) | training-free magnitude thresholding of the **input activations** of every matrix, per token; a zero activation means its weight column is never loaded | 40-50% model-wide sparsity with minimal degradation on Llama-2/3 and Mistral (7B-70B); decode speed-ups up to 1.53x / 1.8x at 40% / 50%; compatible with weight quantisation; per-layer sparsity allocation by a greedy search; sparse *quantised* kernels listed as unsupported in the repo |
| **CATS** (cited by the TEAL blog) | the same idea on SwiGLU models, W_up and W_down only | up to 50% sparsity for Mistral and Llama-2-7B without fine-tuning |
| **FloE** ([arXiv 2505.05950](https://arxiv.org/pdf/2505.05950)) | **MoE experts on memory-constrained GPUs**: prune by the magnitude of the **up-projection output**, which removes the matching channels of the gate and down projections; the up projection is quantised harder (low sensitivity) | the closest match to this problem; the PCIe saving numbers were not verified here |
| **Intra-expert sparsity study** ([arXiv 2605.08575](https://arxiv.org/html/2605.08575v1)) | deactivates the lowest-scoring neurons inside the active experts of eight MoE models (1B-400B) | up to 90% sparsity within active experts while keeping 95% of accuracy; a modified vLLM fused-MoE kernel skips the up/down work (a compute result, not an offload one) |
| **HOBBIT** ([arXiv 2411.01433](https://arxiv.org/abs/2411.01433)) | loads a **low-precision copy** of a missed, less critical expert instead of the full one; layer-level prefetch and a precision-aware cache policy | up to 9.93x decode over earlier offloading systems on edge devices (Mixtral-8x7B, Phi-MoE) |
| **Expert skipping**: ACE ([arXiv 2609.05228](https://arxiv.org/pdf/2609.05228)), ASET (ACL Findings 2026), MoDES (CVPR 2026), Top-p routing | skip routed experts whose estimated contribution is small (gate score alone can mislead, ACE argues) | static skipping already gives substantial throughput; the best schedule varies by model and router; MoDES reports 88% expert skipping on Qwen3-VL-30B-A3B with a modest quality drop |
| lossless coding | entropy-code the weights | measured here earlier: 3.5-5% on GGUF blocks (`vram-reduction.md`) |

## 3. Measurement: dropping the smallest weights (the "median neighbourhood" idea), on the real packs

`cargo run --release -p strata-gguf --example weight_stats -- IQ3_S-shard LAYERS EXPERTS [other-pack-shard]` (committed
with this doc). 20 sampled routed expert matrices (layers 0, 12, 23, 36, 47; experts 0, 100, 250, 400) of the IQ3_S pack;
errors are relative energy `sum (w - w')^2 / sum w^2` of the *stored* weights.

| | gate | up | down |
| --- | ---: | ---: | ---: |
| median \|w\| / rms | **0.60** | 0.60 | **0.77** |
| error (% rms) dropping the smallest 10% / 30% / 50% (whole matrix) | 5.8 / 13.8 / 25.7 | 5.8 / 13.8 / 25.8 | 1.3 / 9.0 / 27.3 |
| same, inside 32-blocks | 7.2 / 16.3 / 28.1 | 7.2 / 16.3 / 28.2 | 2.4 / 13.1 / 31.8 |
| plain uniform per-32 quantiser, 4 / 3 / 2 bit | 9.7 / 25.0 / 64.2 | 9.6 / 24.9 / 64.1 | 9.9 / 23.9 / 69.7 |
| the **IQ2_XS pack** (IQ2_S / Q2_0) against the IQ3_S pack | **24.1** | 24.0 | 37.7 |

- **The weights are not concentrated near zero.** The median is 0.6-0.77 of the rms (already quantised values; a
  Gaussian's median |w| is 0.67 rms), so dropping "the neighbourhood of the median" removes a lot of energy: 30% of the
  weights cost an error between a 3-bit and a 4-bit quantiser.
- **There is no bytes win.** A mask costs about 1 bit per weight (a bitmap) or 0.5-0.65 (2:4-style); a weight set at 3.2 bits
  per weight with 30% dropped stores 0.7 x 3.2 + 1 = 3.2 bits, the same size, with 14-16% rms error added. The break-even
  sparsity is `1 / bpw` (31% here, 39% at IQ2_S).
- **It sits on the same rate-distortion curve as simply using a lower-bit codebook.** Dropping half of each 2:4-like
  group of the IQ3 weights (about 2.25 bits per weight with the mask) gives ~28% rms error; the IQ2_S pack at 2.56 bits
  differs from IQ3 by 24% rms (and Q2_0 at 2.25 bits by 37.7%). Near-equal points, so static dropping buys nothing a
  lower-bit pack does not, and needs a new sparse format, mask handling and kernels.
- Caveats: the yardstick compares weight error energy, not model quality (KLD); it is the stored IQ3 weights, not the BF16
  source; 20 samples.

**Verdict: static magnitude dropping is dead for this model.** The promising direction is the *input-dependent* one,
because a different set of channels is negligible for every token and no static format can exploit that.

## 4. Candidates for the PCIe bytes (host-resident experts), ranked

| | idea | bytes it can remove | quality mechanism | what it needs | evidence here |
| --- | --- | --- | --- | --- | --- |
| **B** | **expert skipping by gate weight** (drop experts of a token whose weight is below a threshold; with top-10 of 512 the tail weights are small) | a whole ~2 MB expert read per skipped expert, host-resident or not | the output loses that expert's term (optionally renormalised) | router kernels (`k_router`, `k_router_fast`): zero the weight, later skip the id in the expert launch | none yet; **cheapest to emulate** (zero `wts`, the output is exact) |
| **A** | **intra-expert activation sparsity** (FloE / TEAL): after the up projection, skip the gate rows and the down columns of channels with small \|up\| (or small \|silu(gate) x up\|) | up to 2/3 x s of an expert's bytes at sparsity s: the up matrix is read in full, gate rows and down columns of dropped channels are not | the dropped channels' terms vanish; the up matrix may be quantised harder (FloE) | rows of gate/up are contiguous (cheap to skip); **down columns are not** (blocks run along the input dimension, so a column group of 32 is a strided 18-byte piece in each of 2,560 rows): a byte saving needs a repacked down layout (input-block-major), a two-phase launch and a threshold per layer | none yet; emulate by zeroing `h_j` where \|up_j\| < tau in `silu_mul_quant` |
| **C** | **tiered precision** (HOBBIT): the host tier holds a lower-bit copy (IQ2/Q2) of the experts, the device tier the IQ3 copy | 30-45% of the host bytes, and ~12 GB of host RAM (IQ2 experts 35.5 GB against 50.3 GB) | 32-38% of activations read the lower-bit copy; the IQ3 -> IQ2_XS gap is 0.24 KLD for 100% of them | both copies on disk (they exist as two packs), an expert-granularity mapping, a precision-aware cache | an estimate only: roughly the miss share (about a third) of 0.24, before weighting by gate mass |
| D | static weight dropping | none (section 3) | | | measured: dead |
| E | lossless coding | <= 5% | none | a decoder in the matvec | measured earlier: not worth it |

## 5. Plan: measure the curves before building anything

Both A and B can be **emulated numerically in the existing kernels** (zeroing is exact), then scored with the validated
`strata kld` tool (noise floor 0, IQ2_XS control 0.24), so each gives a *KLD versus bytes-removed curve* before any layout
or launch change:

1. **B first.** An emulation switch in the two router kernels (`k_router`, `k_router_fast`) that zeroes the weight of a
   selected expert whose weight is below `tau` x the largest (optionally renormalising), plus a device counter of
   experts kept / skipped. Output: mean KLD, top-1 and the skipped fraction per `tau`.
2. **A second.** An emulation switch in `silu_mul_quant` (and its row/fused variants) that zeroes `h_j` when
   \|up_j\| < tau_layer, with a device count of zeroed channels and of fully zeroed 32-groups (the granularity at which a
   byte can actually be saved without a permutation). Output: KLD versus channel sparsity and versus group sparsity.
3. Decide from the curves: if a threshold removes >= 20-30% of expert reads at KLD well under the user's budget, build the
   real skipping launch (B) or the repacked layout and two-phase kernel (A); if not, the PCIe bytes stay as they are and
   C (tiered precision) is the remaining larger project.

Everything above would be a new opt-in analysis switch (environment variable, off by default), measured on `ref_iq3s_a.bin`
the same way as the hc change (`vram-reduction.md` 8.1).

## 6. Result: channel dropping by |up| scored with KLD

Built the plan's candidate A as an emulation (commit `d902e5c`): `STRATA_EMU_UP_TAU=FILE` (per-layer thresholds, `strata-up-tau v1`)
makes `k_up_mask` zero the gate of every routed expert channel whose `|up|` is under its layer threshold before the SiLU, so
the channel's term is exactly 0 (the shared expert is not masked; every unmasked one-token path refuses to run). The
thresholds come from `strata actstat DUMP --tau-out PREFIX --tau-sparsity ...` (a log-scale histogram per layer; thresholds are
bin edges), calibrated on the 33,331-token training dump, then scored with `strata kld` on the **20 held-out documents**
(11,879 positions, never in the calibration) against a reference of the unmodified IQ3_S saved with the same configuration
(`ref_heldout.bin`, daily config, Q8 KV; the plan above names the old pre-hc-Q8_0 reference, which is not the right one).

| zeroed channels (calibration value) | kept intermediate energy (train dump, mean over layers) | held-out mean KLD | median | p99 | top-1 agreement |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 99.7% | **0.0182** | 0.00027 | 0.27 | 96.2% |
| 30% | 99.0% | **0.0287** | 0.00049 | 0.40 | 95.1% |
| 40% | 97.6% | **0.0434** | 0.00078 | 0.67 | 94.6% |
| 50% | not printed | **0.0785** | 0.00135 | 1.28 | 92.5% |

- The cost sits in the tail: the median stays under 0.002 while the p99 grows from 0.27 to 1.28 and the worst position is 5-9
  at every level. For scale: the hc Q8_0 change the user accepted cost 0.0245, the IQ2_XS pack 0.24.
- **Measured against the calibration, not during scoring:** the zeroed fractions in the first column are the calibration values
  on the training dump. The device counter exists (`take_up_mask_counts`) and its log line is wired into `teacher_logits`, but
  `strata kld` did not print it (no subscriber output), so the fraction actually zeroed during the held-out runs is **not
  measured**. One run with the counter visible should confirm it before the curve is relied on.
- Single model, single corpus, mean KLD of one run each (no repeat); KLD does not add across steps.
- **Benefit is bandwidth only and small.** Nothing becomes free in VRAM. A byte saving needs a repacked `down` layout
  (input-block-major) and a two-phase launch, neither built; the ceiling is about 2/3 x s of an expert's bytes, i.e. up to ~20% at
  30%. PCIe was only ~40% of a token (section 1), so the decode gain is a few percent at best, which has to be set against the
  KLD of 0.0287. **Not built, not a recommendation to build.**

## 7. Gather-bandwidth microbenchmark: does a mask-driven fetch keep the PCIe rate?

Question (user): besides KLD, does the saving need a repack, and would a gathered read actually run at the link rate? Section 6
measured quality only; every expert byte was still read. This section measures the fetch side with a **synthetic** layout
(`tools/gather-bench/gather.hip`, `hipcc --offload-arch=gfx1201 -O3`, run with `strata.service` unloaded; nothing in the engine changed).

Why a repack is needed: the stock `down` blocks run along the input (channel) dimension, so one 32-channel group is a strided
18-byte piece in each of 2,560 rows, and a per-channel mask at s = 30% essentially never empties a whole group (0.3^32). The
bench's layout is the lossless one: the `down` scales (one fp16 per 32-channel group and row, ~11% of `down`) stay in a separate
block that is always read in full, and the 4-bit codes are stored channel-major (one 1,280 B column per channel, read only when the
channel is kept); the `gate` rows are already contiguous per channel (1,152 B rows here); `up` is always read in full because it
produces the mask.

Setup: 10 experts per layer x 48 layers (1.15 GB pinned via `hipHostMalloc`, so every token reads cold, uncached bytes), 640
channels, 2.396 MB per expert (a little above the real 2.05 MB average), Bernoulli(s) masks per channel, best of 5 runs of 4 tokens,
block count per expert swept (8..64). V0 is a plain contiguous read-sum; V1 one gathered launch (mask known); V2 two launches (up,
then masked gate + scales + codes), which is what the real data dependency needs.

| s | bytes read | V1 speedup | V2 speedup | ideal (bytes) |
| ---: | ---: | ---: | ---: | ---: |
| 0 (control) | 100.0% | 0.98x | 0.97x | 1.00x |
| 0.20 | 87.0% | 1.12x | 1.11x | 1.15x |
| 0.30 | 80.5% | 1.21x | 1.20x | 1.24x |
| 0.40 | 74.0% | 1.31x | 1.30x | 1.35x |
| 0.50 | 67.5% | 1.43x | 1.42x | 1.48x |

V0 is 40.5 ms per 48-layer token = 28.4 GB/s, the documented host-read ceiling. Result: **segments of 1.1-1.3 KB gathered by
mask run at the link rate; the saving is within 2-4% of the byte ideal, and splitting into two launches costs ~1%.** The
bandwidth question is answered favourably; the earlier worry (small scattered fetches losing the saving) does not materialise.

What this does not show (all unmeasured):
- **The compute side.** The bench only sums bytes. A channel-major `down` turns the matvec into a reduction over channels
  (atomics or per-row accumulators across waves) with a different kernel shape than today's row-per-wave `mmvq`; its speed, and
  the dequantisation from separated scales, are not measured. The same holds for the `up`-then-mask kernel before the gather.
- **Real masks and quant mixes.** Masks here are i.i.d.; the pack mixes IQ2_S/IQ3_S/IQ4_NL-class types per tensor with different
  block layouts, each needing its own repack.
- **End-to-end gain.** Only host-resident bytes (about a third of the activations) cross PCIe, and PCIe was ~40% of a token
  (section 1). At s = 30% the host bytes fall by 19.5%, so the decode gain is estimated at ~7-8% (14 ms x 0.195 = 2.7 ms of ~36 ms),
  against KLD 0.0287; at 20% about 4-5% for KLD 0.0182. Estimates, not measurements. The device tier and the SSD miss path (whole-expert reads) are unchanged.
- The repack itself (offline tool, a second pack file or in-load transform, host LRU granularity) is not designed.

Verdict (user and assistant agreed): **do not build.** Estimate on IQ3_S (22 tok/s, 45 ms per token, ~12-13 ms of it host PCIe
reads, a derived figure): 20% dropped about +4% (KLD 0.018), 30% about +5.5% (0.029), 50% about +9% (0.079, top-1 -7.5 points), all before
the extra up-then-mask launch, the unmeasured channel-major `down` kernel and compute/PCIe overlap, so realistically +3-5% at 30%. The
user's bar was 10% at acceptable quality; no accepted KLD level reaches it, and it would need a new kernel and a repacked pack format.
If PCIe were 60% of a token instead of ~28%, 30% dropped would still be only about +12%. Levers that move more: device tier size
(~3.4% per GiB), tiered precision (candidate C, unscored).
