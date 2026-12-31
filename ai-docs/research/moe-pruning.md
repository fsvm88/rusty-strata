# MoE expert pruning and weight pruning

Status: research and offline analysis only; no pruning is built. Literature comes from search snippets and abstracts,
unverified. The pack measurements used Swift and Unsloth Qwen3.8 packs that are no longer on this machine. The trace
step that came out of this study is ADR 0044 (`STRATA_ROUTE_TRACE`, `nemochonk` only today).

## Expert pruning (whole experts)

| Work | Idea | Reported result |
| --- | --- | --- |
| [REAP](https://arxiv.org/abs/2510.13999) ([code](https://github.com/CerebrasResearch/reap)) | one-shot: score by gate value x activation norm, drop the lowest per layer | coding: 2.8% mean drop at 25%, 8.0% at 50%; merging loses >20% at 50% |
| [REAM](https://huggingface.co/papers/2604.04356.md) | merge less salient experts into salient ones | near-uncompressed at 25% |
| [Prune, Don't Merge](https://arxiv.org/abs/2611.12240) | REAP against REAM, multilingual tasks | REAP better in 16 of 20 |
| [Half the Experts](https://arxiv.org/html/2607.16721) | coding-calibrated domain pruning | 50% removed, HumanEval+ unchanged; family-specific |
| [Compression survey](https://arxiv.org/pdf/2603.02217) | survey | much degradation is router miscalibration |

Takeaways: calibration data decides what survives (code-calibrated prunes lose the rest); layers are pruned uniformly;
nothing covers a 512-expert top-10 model such as `qwen4exp`. No KLD figures for pruned-then-GGUF-quantised MoEs were found.

## Weight pruning

[SparseGPT](https://arxiv.org/pdf/2301.00774v3.pdf), [Wanda](https://github.com/locuslab/wanda),
[STUN](https://arxiv.org/pdf/2409.06211) (expert pruning first, then unstructured) and joint sparse-quantised methods.
[Pruning can also reveal hidden backdoors](https://arxiv.org/abs/2510.07985), relevant for third-party weights.

A sparsity bitmap costs about 1 bit per element, so break-even sparsity is `1/bpw`: >39% at IQ2_S, >22% at Q4_K. No
GGUF type stores sparse blocks and there is no sparse matvec. Per-weight pruning needs new formats and kernels;
expert-level pruning needs neither.

## Viability on UD-Q4_K_XL

The pack was 111.3 GB (PLE table 28.8, routed experts ~77.0, rest ~5.5; 512 experts, 10 per token). Pruning a fraction
`p` of experts per layer gives `111.3 - 77.0 p` GB: 35% reaches the size of IQ3_S (experts 50.1 against 50.3 GB). It
would only pay if its KLD beat IQ3_S's 0.145 (vendor figure) and passed task tests. It does not change the experts used
per token, so decode compute is unchanged. Mechanics (not checked against the loader): routed tensors are stacked with
the expert outermost, so kept experts are contiguous byte slices with no requantisation; router rows drop with them;
`expert_count` is one value for all layers.

**Plausible but unproven.** The cheap test is masking the least-used experts in the router and scoring with `strata kld`
on held-out text, before any repacking tool. A new pruning tool needs the user's sign-off.

## Usage skew and what pruning would buy (measured from IQ3_S router records; `tools/analysis/route_hit_model.py`, `route_prune_transfer.py`)

- Usage is broad: the top 10 / 17 / 20 / 34 / 50% of experts take 35.5 / 48.6 / 53.3 / 70.8 / 84.6% of selections; the
  least-used 35% take 7.6% of selections and 6.3% of gate mass.
- The ~46% hit rate of a tier holding 17% of experts is what that skew allows, not a bug. Held out it is 45-51% on general
  text, ~65% within one coding session, 20-23% with a placement from the wrong domain. A repeated-prompt figure (62-68%)
  is in-sample and overstates it.
- Keeping the top 50% of experts per layer would re-route 10-26% of selections in-domain and 41-44% with wrong-domain
  calibration; the tier hit rate would rise 7-13 points, an estimated +5-6% decode. The gain is capacity, not speed, and
  a pruned pack is a domain specialist. Quality was not measured.

## Same weight basis across packs (measured; `strata-gguf` example `pack_compare`)

Swift IQ3_S and the official UD-Q4_K_XL have byte-identical tensors wherever both use the same type (413 of 414,
including every router), and experts differ only by quantisation noise (0.013-0.069 relative, against ~2 between
different experts). So an expert keep-list from one selects the same experts in the other. A small post-training change
inside the experts is not excluded.
