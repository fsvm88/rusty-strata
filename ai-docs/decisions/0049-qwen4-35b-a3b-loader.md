# ADR 0049: Qwen4-35B-A3B on the qwen4exp loader: accept fused tensors, drop the in-file MTP block from the main layers

Status: accepted and implemented (user goal: run Qwen4-35B-A3B at Q5 or better); CPU and HIP loaders done, results in `research/qwen4-35b-a3b.md`. The wgpu loader (`strata-gpu/src/layer4.rs`) was later built (real file inside the noise floor). `UD-Q6_K` also runs (35-40 tok/s, 12.4-12.85 GB peak, cache 7168 MiB; s12/s13) and `STRATA_CPU_EXPERTS=3` adds 5-10% (s10). Vulkan is not built, by decision.

## Context
The unsloth GGUFs of Qwen4-35B-A3B (UD-Q4_K_M ... Q8_0) have `general.architecture = qwen4exp` and the hyperparameter keys `model4.rs` reads, but
(1) three pairs of tensors are stored merged (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`), (2) `block_count` is 41 because the MTP
block (`nextn`) is the last layer of the main file, (3) the pre-tokenizer value is `qwen4`, (4) the n-gram table is a second split file with
128-wide rows. llama.cpp (#33626 and the earlier qwen4exp work) accepts both the merged and the separate forms.

## Decision
1. Accept both tensor forms in `Qwen4Exp::load`, splitting merged tensors by rows as zero-copy byte slices (S04-R072/R073).
2. `n_layer = block_count - nextn_predict_layers` (S04-R071); ignore the nextn block in the main model.
3. Register `qwen4` in `strata-tok` (done, S02-R053; 742 comparisons against llama.cpp) and verify the chat template against the Python reference
   (done, S03-R015; 51 cases).
4. CPU engine first; the HIP and wgpu loaders follow after a real-file differential check against llama.cpp.

## Alternatives considered
- Convert the file into the separate-tensor layout on load: copies 8,192+4,096 rows per layer; the byte-slice split costs nothing.
- Refuse the new files and require a Swift-style repack: no such repack of this model exists, and the fused names are what llama.cpp writes.

## What would invalidate it
A real-file difference between llama.cpp's row order and the one assumed here (checked only in llama.cpp's graph code so far); an MTP block that
the main forward needs (it does not in llama.cpp's main graph); a quant type with no CPU matvec for these shapes.
