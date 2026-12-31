# VRAM reduction: compression and deduplication

Question: can weights be compressed or deduplicated to free VRAM? Answer: little. Measured on the Swift IQ3_S pack
(retired HIP backend; the pack is no longer on this machine).

## Measured

- **Lossless entropy coding of quantised blocks saves 3.5-5%** (order-0 per byte position: experts 94.8-96.6% of raw,
  quantised dense 96.1-98.2%). Not worth a decoder inside every matvec.
- **Exact deduplication finds nothing:** no two quantised blocks are identical, within a tensor or across layers.
- **BF16 is the exception.** The hyper-connection (hc) matrices code to 68.9% of raw with an ideal per-byte coder. A
  fixed-length layout (sign and mantissa byte, 4-bit exponent delta, block base) gives 76.6%, about 0.29 GB of 1.26 GB,
  at the price of compressed twins of every hc kernel. Not built.
- **hc `down`/`up` requantised BF16 -> Q8_0** freed 768 MiB with flat decode, for a mean KLD of 0.0245 (top-1 94.2%)
  against the unmodified pack. It was adopted on HIP; the Vulkan engine does not requantise. The official unsloth packs
  already store these matrices as Q8_0.
- A shared decode/prefill scratch arena saves almost nothing (decode scratch is under 10 MiB). Halving the prefill chunk
  scratch saved ~150 MiB and cost 12-20% of prefill speed.
- Attention/SSM Q6_K -> Q5_K would save 0.22-0.30 GB at a quality cost; not built.
- **Output head:** `cargo run -p strata-cli --example vocab_mass` on saved logits (4,374 positions, held out): keeping
  token ids below 131,072 of 248,320 leaves 0.23% of positions with their argmax outside; the top 131k rows by mass leave
  0.15-0.25% of probability mass outside, and would free ~260 MiB of the 521 MiB head. A small sample; not built.
- Each extra GiB of expert cache bought about +2% decode, so freed VRAM converts to speed weakly.

## Static expert and channel pruning

- Static per-expert channel pruning does not work: held out, keeping 70 / 50 / 30% of an expert's channels keeps only
  81.3 / 65.9 / 47.7% of the energy. Which channels matter depends on the token.
- Static pruning of the dense inputs frees under 0.5% of VRAM (`ram-bandwidth.md`).
- Whole-expert pruning is covered in `moe-pruning.md`.

## Literature (snippets and abstracts; not reproduced)

[DFloat11](https://arxiv.org/abs/2504.11651) (lossless BF16 exponent coding, ~70% size),
[D2-MoE](https://arxiv.org/abs/2502.17298) (lossy merged base expert plus low-rank deltas, 40-60% compression; not tried
on a 512-expert or 2-4 bit model).
