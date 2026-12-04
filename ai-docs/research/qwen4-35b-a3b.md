# Qwen4-35B-A3B (released): what it needs from Strata

Status: **research, nothing implemented or run.** Everything below is metadata read, not behaviour. Items marked
`[UNVERIFIED]` have not been checked against a real file or against llama.cpp.

## Sources

- Official: `Qwen/Qwen4-35B-A3B` (safetensors bf16, 114 GB, Apache-2.0, `Qwen4MoeForConditionalGeneration`, `model_type qwen4_moe`).
  Config and model card read through the web (not through the `hf` CLI).
- Quantised: `unsloth/Qwen4-35B-A3B-GGUF` (created, 992 GB over every quant, `general.architecture = qwen4exp`).
  Also `bartowski`, `ggml-org`, `mradermacher` GGUF repos exist (names only; not inspected). `strata-engine/Qwen4-35B-A3B-Strata`
  also exists (tags `strata`, `mtp`); **not inspected and not known to be related to this repo, treat as untrusted.**
- Headers: the first 40 MB of `UD-Q4_K_M` shard 1, `UD-Q5_K_XL` shard 1 and shard 2, and `MTP/mtp-...-Q8_0.gguf`, read with
  `huggingface_hub.HfFileSystem` (range reads; `hf cp ... -` buffers the whole file, so it cannot do this). Parsed dumps are in the
  session scratchpad only, not committed.
- llama.cpp: PR ggml-org/llama.cpp#33626 "model: qwen4" (merged); `--ple` is PR #31185. Local checkouts with
  `qwen4exp.cpp`: `/data/scratch-strata-oracle/prism-new` (newer: fused tensors, in-file nextn) and `/data/scratch-strata-oracle/src` (older).

## It is the same architecture as `qwen4exp`

The Qwen3.8-Flash-Next family that Strata already runs (ADR 0016, `model4.rs`) is the 48-layer sibling; llama.cpp registers both under
`qwen4exp`, and #33626 only adds `case 40: type = 35B_A3B`, the `Qwen4Moe*` converter names, a `qwen4` pre-tokenizer value and the template.

| field | Qwen4-35B-A3B | Swift / Qwen3.8 pack (from `qwen4exp-findings.md`) |
|---|---|---|
| layers (`block_count`) | **41** = 40 + 1 in-file MTP layer | 48 |
| hidden | 2048 | 2560 |
| heads q / kv / head dim | 16 / 2 / 256 | 24 / 2 / 256 |
| experts used / total | 8 / 256 | 10 / 512 |
| expert / shared-expert FFN | 512 / 512 | 640 / 640 |
| linear attn (`ssm.*`) | conv 4, state 128, groups 16, dt rank 32, inner 4096 | conv 4, 128, 16, 48, 6144 |
| attention interval | 4 (30 linear, 10 sparse) | 4 (36 / 12) |
| hyper-connections | 4 streams, low rank 256 | 4, 320 |
| indexer | 4 heads, key 128, top-k 2048, ratio 4 | same |
| PLE | layer index 1 (HF `ple_layer_ids` is 1-based `[2]`, the converter subtracts 1), 3-gram, 8 heads/gram (16 heads), conv 4 | same layer, 16 heads |
| PLE row width (`embedding_length_per_layer_input`) | **128** | 160 |
| PLE table | `[128, 160,003,584]` = 20.5B values | `[160, 320,001,536]` |
| rope | theta 1e7, dim 64, sections 11,11,10,0 | same |
| context | 1,048,576 | 262,144 |
| vocab | 248,320, gpt2 BPE, 247,587 merges | same |

Keys present in the GGUF match what `model4.rs` reads: `ple.layers`, `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`,
`ple.eos_token_id`, `ple.image_token_id`, `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`,
`embedding_length_per_layer_input`, `hyper_connection.*`, `attention.indexer.*`, `attention.compress_ratios`,
`attention.recurrent_layers`, `full_attention_interval`.

## The PLE table lives in file 2

Every quant is two GGUF files; `*-00002-of-00002.gguf` holds only `per_layer_token_embd.weight` (`split.no 1`, `split.count 2`,
`split.tensors.count 912`, so the table counts as tensor 912). It comes in IQ4_NL (11.5 GB; every quant up to UD-Q4_K_XL), Q5_1
(15.4 GB; Q5_K_*), Q8_0 (21.8 GB; Q6_K and up) and BF16 (41 GB) in `engram/`. The table cannot be K-quantised (128-wide rows).
Relative RMSE against BF16: IQ4_NL 0.076, Q5_1 0.038, Q8_0 0.005. llama.cpp's `--ple <file>` swaps it. The engram files need
`engram/set_split.py` to restamp `split.no/count` before they can stand in for file 2.

## Gaps against the current loader (`strata-engine`, `strata-hip`, `strata-gpu`)

Layouts below are read from **upstream llama.cpp master** (`src/models/qwen4exp.cpp`, `src/llama-arch.cpp`, fetched with
`gh api`), not from `prism-new`: `/data/scratch-strata-oracle/prism-new` is PrismML's fork (HEAD `03ec600`, before #33626),
which happens to carry the same fused-tensor code. Both agree.

1. **Fused linear-layer tensors (settled).** `blk.N.attn_qkv_gate.weight [2048, 12288]` = rows `[qkv (8192) | z/gate (4096)]` (the loader's
   `attn_qkv` + `attn_gate`, `model4.rs:812-813`, `model.rs:686-687`). `blk.N.ssm_beta_alpha.weight [2048, 64]` is the plain concatenation
   `LLM_TENSOR_SSM_BETA_ALPHA_CAT`, rows `[beta (32) | alpha (32)]` (the loader's `ssm_beta` + `ssm_alpha`, `model4.rs:819-820`). It is *not*
   qwen3next's grouped `ssm_ba`, which has a different tensor name. llama.cpp accepts either the merged or the separate form
   (`create_merged`), so the loader should accept both.
2. **Fused hyper-connection tensors (new in this note).** `blk.N.hc_attn_down_inject` / `hc_ffn_down_inject` `[8192, 260]` = rows
   `[hc_down (256) | hc_inject (4)]`, replacing `hc_*_down` and `hc_*_inject`; llama.cpp scales both by `1/hc` before the split. The
   `hc_*_up` and `output_hc_*` tensors keep their names.
3. **MTP layer inside the main file (settled).** `block_count 41`; llama.cpp runs `n_layer = n_layer_all - nextn_predict_layers` and
   builds layer 40 (a full attention + MoE block plus `nextn.{eh_proj,enorm,hnorm,hc_head_*}`) only for the MTP graph. `model4.rs` takes
   `block_count` as the layer count (~lines 122, 659), so **after the fused names load, the current loop would run layer 40 as a 41st main
   layer and give wrong output without an error.** `recurrent_layers` and `compress_ratios` have 41 entries. The fixture must assert
   `n_layer = block_count - nextn_predict_layers`. `nemotron_h.rs:197` is the existing `nextn_predict_layers` precedent. The separate
   `MTP/mtp-...-Q8_0.gguf` (1.87 GiB, 32 tensors) is the same head for pre-split use.
4. **Three loaders, not one.** `strata-hip/src/model4.rs` and `strata-gpu/src/layer4.rs` also read the split names and size layers from
   `block_count`; all of items 1-3 apply to them. CPU first (plan below), devices after.
5. **Pre-tokenizer `qwen4` (settled).** = `qwen35` with `ignore_merges = true`, `clean_spaces = false` (llama.cpp `llama-vocab.cpp`;
   `strata-tok` has `ignore_merges` in `registry.rs:21`, so a registry entry plus a parity test). The converter picks `qwen4` when the
   HF `tokenizer.json` carries `ignore_merges`.
6. **Chat template.** `strata-template` already strips `{% generation %}`/`{% endgeneration %}` (`lib.rs:376-402`), so the tags the
   template uses are covered. Still `[UNVERIFIED]`: a render of the full 11,373-character template with a tool call and two turns; the
   variables it reads (`effort`/`reasoning_effort`, `enable_thinking`, `preserve_thinking`) and how the server passes them. The
   generation prompt ends with `<think>` (plus `</think>` when effort is `off`).
7. **PLE table: probably fine, verify with a real file.** Multi-shard loading already works (UD-IQ1_M ran from 3 shards). `model4.rs:772-798`
   takes `row_dim` from `embedding_length_per_layer_input` and loads the table through the generic `matrix()` path; nothing is hard-coded
   to 160 or IQ4_NL. Q5_1 has a CPU dequantiser (`strata-gguf/src/dequant.rs`), CPU reference dot support (`quant.rs:128`), and a HIP type
   entry (`batch.rs:264-276`). Still to check on the real file: that the streamer finds the table in shard 2, and the 128-wide row byte size.
8. **Tensor types.** Every type in the Q5_K_XL / Q4_K_M headers has a type entry (Q5_K, Q6_K, IQ4_XS, Q8_0, BF16, F16, Q5_1, IQ4_NL) and a
   HIP file mentions Q5_K; a matvec with the *shapes of this model* (e.g. `hc_*_down_inject` 8192x260, Q5_K rows must be a multiple of
   256: 8192 is, 2048 is, 512 is) on every device path remains `[UNVERIFIED]`. `ple_conv1d` is F16 here (`f32_tensor` conversion to check).
9. **Vision.** `mmproj-*.gguf` is out of scope (ADR 0023). Text only.

## Oracle

`/data/scratch-strata-oracle/prism-new/build/bin` has `llama-completion`, `llama-bench`, `llama-perplexity`, `llama-speculative-simple`, but
it is the November Prism fork: it predates the `qwen4` pre-tokenizer and the 40-layer type, so it will not load this file. **A rebuild of
upstream master (>= #33626) is needed for the tokenizer parity test and the differential check**; nothing here is verified until then.

## Fit on testbox (all `[UNMEASURED]`)

62 GB RAM (52 GB available at the time), 16 GiB card with the 12 GB test cap, 921 GB free under `/var/lib/strata`.

| quant | files | total GiB | table |
|---|---|---|---|
| UD-Q4_K_M / UD-Q4_K_XL | core ~22-23 + table | 32.8 / 33.8 | IQ4_NL |
| UD-Q5_K_XL | core ~25.9 + table | 40.2 | Q5_1 |
| UD-Q6_K | | 47.5 | Q8_0 |
| UD-Q8_K_XL | | 58.0 | Q8_0 |
| BF16 | | 105 | BF16 |

Experts are ~0.5 GB per layer at Q4/Q5; the core without the table should fit host RAM. With PLE streaming on (default) the table can
stay on SSD. 3B active parameters suggests faster decode than the 48-layer packs (~20 tok/s there), but that is an expectation.

## Plan (per the working rules: docs, tests, code, docs)

1. Download `UD-Q5_K_XL` to `/var/lib/strata/Strata-data/models/qwen4-35b-a3b/UD-Q5_K_XL/` (started; stalled at ~288 MB with no network traffic at the time of writing, restarted once).
2. Layouts are settled (see Gaps 1-3); build upstream llama.cpp master as the oracle.
3. Spec/ADR: loader changes 1-5 above.
4. Failing synthetic fixture at this geometry (fused qkv_gate, beta_alpha and hc down_inject tensors, in-file nextn layer with an `n_layer = block_count - nextn` assertion, 128-wide PLE, split table) in `strata-testkit`.
5. Loader changes, CPU first; then a real-file differential check against llama.cpp (oracle build exists under `/data/scratch-strata-oracle`).
6. Device paths (HIP) only after the CPU path matches.
