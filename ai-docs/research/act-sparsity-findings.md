# Activation statistics of the IQ3_S pack: what "smart sparsing" can and cannot give

Request (user): a tool to extract per-layer statistics, to see whether smart sparsing is possible, covering the dense layers
too ("VRAM is scarcer than host RAM or SSD") and looking at statistics first.

**Status: measured on one model (Swift IQ3_S, `qwen4exp`, 48 layers x 512 experts, top-10) and one calibration corpus.
Nothing here changes the engine's behaviour; the statistics are not yet scored with KLD (that is the next step).**

## 1. The tool (all in the repo)

- **Hook** (`STRATA_DUMP_ACT=DIR`, off by default; `crates/strata-engine/src/actdump.rs` for the format and the reader,
  hooks in `HipQwen4::step_rows`): per layer it writes every token's router record (ids and gate weights) and, for the
  sampled tokens (`STRATA_DUMP_STRIDE`, default 2), the mixer input, the mixer output-projection input, the FFN input and
  the gate/up outputs (before the SiLU) of each of the 10 selected experts, as f16. The one-token path and the per-slot
  expert loop refuse to run under the dump, so a token cannot be silently missing.
- **Driver:** `strata kld --dump-only --text-dir DIR --special` (a text directory, special tokens parsed, no logits kept).
- **Analyzer:** `strata actstat DUMP --gguf MODEL --expect-tokens N` (Rust, one streaming pass, 39 GB in about 8 minutes on
  one core). It refuses an incomplete dump, then prints a summary and per-layer tables. **Bandwidth findings** (per token:
  they save bytes that would be read and free no storage) are kept apart from **capacity findings** (static: they can free
  storage). The static expert-channel numbers are held out (ranking on the samples of one parity, scoring on the other). The
  dense-input numbers add a Wanda-style importance (input rms x weight-column norm) from the GGUF.
- **Validation:** with the hook on, `strata kld` against a reference of the same configuration still reads exactly 0 (max
  logit difference 0): the hook does not perturb the run. Completeness: route records = tokens x 48 layers in both dumps
  (4,374 and 33,331 tokens); no f16 overflow. The KLD reference had gone stale (it predates the hc-to-Q8_0 default), so a new
  one was saved (`ref_iq3s_default.bin`).
- **Corpus** (`~/src/kld-work/corpus`, not committed): 50 training documents, 33,331 tokens: Rust, HIP
  kernels, Python, shell, Markdown, JSON, multilingual man pages (it, de, es, fr) and 29 chat-templated exchanges whose
  assistant replies are the model's own (temperature 0, thinking off); a held-out set of 20 documents (10 chat) is kept for
  scoring thresholds later. The small 5-document dump agreed with the large one within a point on every summary number, so
  the statistics are stable.

The full 48-layer tables are in `actstat-report.md`; the summary follows.

## 2. Bandwidth findings (per token)

| | result (mean over layers; range) |
| --- | --- |
| **B1 gate weights are flat.** Ranks 7-10 hold 25.2% of the gate weight (18.6-26.8). Only **1.5%** of the selected experts are below 10% of the token's top weight and **11.3%** below 20%, carrying 5.5% of the gate mass (2.6-13.0) | skipping experts by gate weight can remove at most about a tenth of the expert reads, for about 5% of the gate mass: weak |
| **B2 the expert intermediate vector h = silu(gate) x up is channel-sparse but not group-sparse.** 95% of its energy sits in **35.9%** of the 640 channels (24.6-41.4) but in **88.3%** of the 32-channel groups | per-token sparsity exists at channel level only |
| keeping the top 70% / 50% / 30% of the channels keeps (oracle \|h\|) 99.7 / 98.1 / 92.0% of the energy; **chosen by \|up\| alone (the FloE predictor) 98.8 / 94.0 / 81.5%**; as whole 32-groups 85.8 / 72.0 / 54.1% | \|up\| is a good predictor at 30% sparsity and degrades past 50% |

Reading B2 as a rate-distortion trade: dropping 30% of the channels by \|up\| loses **1.2% of the intermediate energy** (about
11% rms) and, with the gate rows and down columns of the dropped channels not read, saves up to 2/3 x 30% = **20% of an
expert's bytes**; dropping 50% loses 6% (about 24% rms) for 33%. For comparison, the IQ3_S -> IQ2_S step saves about 30%
of the expert bytes at 24% rms (`ram-bandwidth.md` section 3). So **at about 30% sparsity input-dependent dropping is
roughly three times cheaper per saved byte than a lower-bit codebook, at 50% it is the same price**. These are
energies of the intermediate vector, not model quality; the output error also depends on the down-projection columns.

What a real byte saving needs (not built): the gate rows of dropped channels are contiguous in the GGUF (cheap to skip);
the **down columns are not** (blocks of 32 inputs run along each output row, a strided piece in every one of 2,560 rows),
so skipping them needs a repacked, input-major down layout and a two-phase launch (up first, then gate and down for the
selected channels). Without the repack only the gate third is saved (10% at s = 30%).

## 3. Capacity findings (static: what could free VRAM)

| | result |
| --- | --- |
| **C1 expert usage is broad.** With 33k tokens only 1 expert per layer is never selected; the top 10% / 20% of experts take 35.3% / 53.1% of the selections. **The least-used 35% of experts take 7.6% of the selections and 6.3% of the gate mass** (layers 2.7-10.4%; 15 of 48 below 5%; attention layers 5.6%, linear 6.5%); the least-used 50% take 16.0% / 13.9% | expert pruning is above the plan's "stop above ~5%" line on average: possible, but not free, and usage is only a proxy for saliency (REAP weights by activation norm) |
| **C2 static expert channels are not prunable.** Held out, keeping 70% / 50% / 30% of an expert's own channels keeps only **81.3 / 65.9 / 47.7%** of the energy (77.8-89.7% at 70%), as whole groups 73.4 / 54.2 / 34.1% (376 experts per layer had >= 100 samples) | which channels matter depends on the token: dead for 30% of them is not a stable property |
| **C3 dense inputs hold almost nothing.** No channel is dead (0.0%). Removable while losing 1% of the importance: mixer input 3.9% of channels (**1.2% as 32-groups**), FFN input 3.0% (**0.8%**), output-projection input 14.2% (**5.9% as groups, 4.3% as heads**, range 0-18.8%); at 5% of the importance 15% / 11% / 36% of the channels | the dense matrices are about 4 GB, so the removable groups are roughly 55 MB (under 0.5% of VRAM) |
| **Output head** (`vocab_mass` example on the saved logits, 4,374 positions, 5 documents) | keeping token ids below 131,072 of 248,320 leaves 0.23% of positions with their argmax outside; the top-N by mass (held out across halves) leaves **0.15-0.25% of the probability mass outside at N = 131,072 and 0.4-1.1% at 65,536** (in-sample it is 0.014% / 0.038%, so the held-out figure is the honest one). Keeping 131k rows would free about 260 MiB of the 521 MiB head |

So **static capacity savings in the dense matrices are negligible**, and the VRAM question is left with: the expert tier
(pruning, or lower bits), the output head (about 260 MiB for roughly 0.2% of the mass; per MiB about three times cheaper
than the hc change, estimated from the mass outside, not from KLD, on a 5-document sample), and the KV cache.

## 4. What it means and what to measure next

1. **The only promising direction found is dynamic channel dropping at 30-40% sparsity on the routed experts** (bandwidth,
   not capacity: it does nothing for the 8,192 MiB VRAM tier, it reduces the PCIe bytes of host-resident experts and the
   read time of the resident ones). Next: emulate it in `silu_mul_quant` (zero the channels with the smallest \|up\| at a
   per-layer threshold calibrated on the training set, or a fixed share per token) and score it with `strata kld` on the
   held-out corpus; the dump already gives the per-layer \|up\| quantiles. Decision rule: build the repacked layout and the
   two-phase launch only if KLD at s = 30% is clearly below the 0.0245 the hc change was accepted at.
2. **Expert pruning** can now be scored cheaply: mask the 35% least-used experts per layer in the router (`-inf` logits) and
   run `strata kld`; the usage tables here are the ranking.
3. **Output-head trimming** needs a held-out vocabulary list from a much larger corpus (the 5-document estimate is rough),
   engine support for a row subset with an id map, and a decision about never emitting the dropped tokens.
4. Not worth pursuing from these numbers: gate-weight expert skipping (B1), static channel pruning of experts (C2), static
   pruning of the dense inputs (C3).

Caveats: one model, one 33k-token corpus (mostly code and technical prose plus 29 chat exchanges); the statistics are on
activations of the quantised IQ3_S model, not of the BF16 source; the energy figures are not KLD; the held-out
split for C2 divides the same corpus by position parity (documents are shared across the halves), so it is a mild
held-out; the router is per-token top-10 with normalised weights.

## Follow-up: the emulated channel dropping, scored

The per-token channel-dropping candidate (the only bandwidth finding above) was emulated and scored with KLD on held-out text:
20/30/40/50% zeroed channels cost a mean KLD of 0.0182 / 0.0287 / 0.0434 / 0.0785 (top-1 96.2 / 95.1 / 94.6 / 92.5%). Table,
method, and the caveat that the zeroed fraction was taken from the calibration and not measured during scoring:
`ram-bandwidth.md` section 6. The 30% point is slightly above the 0.0245 the user accepted for the hc change, and the saving
is a few percent of decode at most, so the repacked-layout work is not started.

The live-dump experiment on the service (`STRATA_DUMP_ACT` in a systemd drop-in, stride 16, driving real opencode requests):
the dump works on the server paths (`run-<unix>` subdirectories now keep each load's dump), but a 13,405-token prompt
(opencode's system prompt and tools) ran over 13 minutes with one server thread at 99% CPU and the GPU idle, against +8% on a
2,459-token prompt. The cost is nonlinear in the prompt length and **was not profiled**; the drop-in was removed again
(`dump.conf.off`). `dump_live` holds 2.7 GB from the 523-token and 2.4k-token requests only.
