# Reducing the expert bytes per token: activation statistics and measurements

Question: can the host (PCIe) bytes that decode reads for non-resident experts be cut by dropping data? Answer: not by
static dropping; input-dependent channel dropping would work but gains too little to build. Nothing here changes an
engine.

All measurements are on the Swift IQ3_S `qwen4exp` pack (48 layers x 512 experts, top-10) with the retired HIP
backend. That pack is no longer on this machine, so they cannot be reproduced here.

## Tools still in the tree

- `strata actstat DIR` analyses an activation dump (format in `crates/strata-engine/src/actdump.rs`). It reads the
  format of the retired HIP dump hook; no current engine writes it. Its `--tau-out` thresholds have no consumer either.
- `cargo run --release -p strata-gguf --example weight_stats` (weight-dropping error against lower-bit packs).
- `strata kld` (teacher-forced KL divergence, Vulkan).

## The budget

About 0.98 GB of expert bytes per token (480 experts of ~2.05 MB). With 8 GiB of experts on the card, about a third of
the activations were host-resident and crossed PCIe 4.0 x16 (~26 GB/s practical); host DRAM (~50 GB/s,
`scripts/membw.c`) was not the limit.

## Static dropping of small weights: dead

20 expert matrices sampled. The median |w| is 0.60-0.77 of the rms, so weights are not concentrated near zero. Dropping
the smallest 30% costs 9-14% rms error (between a 3-bit and a 4-bit quantiser), and a mask costs about 1 bit per weight,
so the break-even sparsity is `1 / bpw` (31% at 3.2 bits, 39% at IQ2_S). It lands on the same rate-distortion curve as a
lower-bit codebook (IQ2_XS differs from IQ3_S by 24% rms) and needs a new format and kernels. Lossless coding of the
quantised blocks saves 3.5-5% (`vram-reduction.md`).

## Activation statistics

33,331 tokens of code, technical prose and chat (50 documents), IQ3_S activations; energies, not KLD.

- **Gate weights are flat.** Ranks 7-10 hold 25.2% of the gate weight; only 1.5% of selected experts are below 10% of the
  token's top weight (11.3% below 20%, carrying 5.5% of the gate mass). Skipping experts by gate weight can remove about
  a tenth of the reads at most.
- **The intermediate vector `silu(gate) x up` is sparse by channel, not by group.** 95% of its energy is in 35.9% of the
  640 channels but in 88.3% of the 32-channel groups.
- Keeping the top 70 / 50 / 30% of channels keeps 99.7 / 98.1 / 92.0% of the energy by oracle, 98.8 / 94.0 / 81.5% chosen
  by |up| alone (the FloE predictor), 85.8 / 72.0 / 54.1% as whole groups of 32.
- The dense inputs (mixer, FFN, output projection) have no dead channels; static removal at 1% of importance is under
  0.5% of VRAM.

## Channel dropping scored by KLD

Gate channels zeroed where |up| is under a per-layer threshold calibrated on the 33k-token set, scored on 20 held-out
documents (11,879 positions) against unmodified IQ3_S:

| zeroed (calibration value) | mean KLD | p99 | top-1 agreement |
| ---: | ---: | ---: | ---: |
| 20% | 0.0182 | 0.27 | 96.2% |
| 30% | 0.0287 | 0.40 | 95.1% |
| 40% | 0.0434 | 0.67 | 94.6% |
| 50% | 0.0785 | 1.28 | 92.5% |

The zeroed fraction during scoring was not measured. For scale, IQ2_XS against IQ3_S is 0.24.

## Fetch cost of a masked layout

A real saving needs a repacked `down` matrix (its blocks run along the channel dimension, so a channel mask never
empties a block) and two launches (up, then masked gate and down). A synthetic HIP benchmark of channel-major columns
showed gathered 1.1-1.3 KB segments run at the link rate (within 2-4% of the byte ideal; two launches cost ~1%). The
compute side of such a kernel, real masks and the repack itself were not measured or designed.

**Verdict: not built.** The estimated decode gain at 30% dropping was +3-5%, against a user bar of 10% at acceptable
quality.

## Literature (abstracts and search snippets; authors' numbers, not reproduced)

- [TEAL](https://arxiv.org/abs/2408.14690) ([code](https://github.com/FasterDecoding/TEAL)): training-free thresholding of
  input activations; 40-50% sparsity with minimal degradation on Llama/Mistral.
- [FloE](https://arxiv.org/pdf/2505.05950): MoE experts on small GPUs, pruned by up-projection output magnitude.
- [Intra-expert sparsity](https://arxiv.org/html/2605.08575v1): up to 90% sparsity inside active experts at 95% accuracy
  (a compute result).
- [HOBBIT](https://arxiv.org/abs/2411.01433): load a low-precision copy of a missed, less critical expert. Unscored here.
- Expert skipping: [ACE](https://arxiv.org/pdf/2609.05228) argues gate score alone can mislead.
