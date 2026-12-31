# ADR 0049: Qwen4-35B-A3B on the `qwen4exp` loader

Status: accepted, built (CPU and Vulkan).

## Context
The unsloth GGUFs of Qwen4-35B-A3B say `qwen4exp` but store three tensor pairs merged (`attn_qkv_gate`, `ssm_beta_alpha`,
`hc_*_down_inject`), put the MTP (`nextn`) block last in `block_count`, use pre-tokenizer `qwen4` and split the n-gram
table into a second file.

## Decision
1. Accept merged and separate tensor forms; split merged tensors by rows as zero-copy slices (S04-R072/R073).
2. `n_layer = block_count - nextn_predict_layers` (S04-R071).
3. Register `qwen4` in `strata-tok` (S02-R053) and check the chat template against the Python reference (S03-R015).

## Alternatives
Convert at load (copies rows per layer); refuse the files and require a repack (none exists).

## Invalidation
A row order different from llama.cpp's, an MTP block the main forward needs, or a quant type without a kernel.
Measurements: `research/qwen4-35b-a3b.md`, `research/vulkan-engines.md`.
