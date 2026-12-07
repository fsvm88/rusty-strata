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

## Results (unsloth UD-Q5_K_XL, 40.2 GiB: core 25.9 GiB + Q5_1 table 14.3 GiB)

Everything below ran on testbox (RX 9070 XT, 62 GB RAM). VRAM cap for model + KV: **13.5 GB** (user). One run per row unless stated.

- **Loader gaps 1-3, 5 closed** (S04-R071..R073, ADR 0049): fused `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`; the in-file MTP block is not a main layer
  (`n_layer = block_count - nextn_predict_layers`); `qwen4` pre-tokenizer (S02-R053, 742 comparisons match llama.cpp 8b8de44); the 51-case template corpus matches the
  Python reference (S03-R015). The Q5_1 table decodes as an independent Python decode. Row orders confirmed on the real file by the per-layer trace
  (`tools/oracle/oracle_trace_qwen4.c`): layer 0 `ffn_out` and `linear_attn_out` of layers 0-1 are bit-identical to llama.cpp.
- **CPU engine vs llama.cpp** (8 tokens, one thread, F32 KV): top-1 agrees at every position, KL 0.0011 .. 0.073; llama.cpp against itself (F16 KV + flash attention) gives
  0.0007 .. 0.111, so the engine sits inside the reference's noise floor (MoE routing flips from tiny numeric noise). CPU greedy "The capital of France is" -> " Paris.".
  CPU decode of the first 80 tokens: ~26 s wall including the 25 GiB load.
- **HIP, layer split** (`strata bench --device hip --kv int8`, 128 prompt / 32 gen): 12 of 40 layers under 8192 MiB: decode 11.7 tok/s; 19 of 40 under 12800 MiB: 12.3 tok/s
  (free VRAM never under 1.4 GiB). Bit-identical to the CPU engine on the 12 device layers (`tests/qwen4_real_hip.rs`, worst relative 0, top-1 agrees on 5/5).
- **HIP, per-expert placement + host LRU** (`strata serve`, `[device] vram_budget_mib = 3072`, `expert_cache_mib = 8192`, KV int8, context 8192, no profile): all 40
  layers on the device, 14,980 MiB of experts in pinned host memory; `strata bench --url` 512 prompt / 128 gen x3: **prefill 326 tok/s (206-327), decode 29.0 tok/s
  (28.5-29.6), ttft 1.4 s**; whole-card use 15.69 GB with 2.24 GB used before the process, so **the process uses 13.44 GB = the cap** (free VRAM min 1,234 MiB). Coherent chat
  answers (Rust Fibonacci). Greedy text agrees with the CPU engine for ~15 tokens, then diverges on a near-tie, as CPU vs llama.cpp does.
  A smaller dense budget with a larger expert cache (2048 + 9216) took free VRAM to 366 MiB (my watchdog stopped it): the two knobs are additive, so 3072 + 8192 is the largest
  safe split under this cap.
- **Long context**: a 4,552-token prompt (past the 2,051-cell indexer window) with a needle at section 1 answered correctly (`PINEAPPLE-4417`), 20.4 s end to end (~223 tok/s prefill
  on this prompt), same footprint.
- **Why decode is 29 tok/s (estimate, not profiled):** about two thirds of each token's routed experts (8 of 256 x 40 layers, ~2.3 MiB each at Q5_K/Q6_K) sit in host memory and are read
  over PCIe; that is ~0.5 GB per token, ~20 ms at ~25 GB/s of the 34 ms. More VRAM for experts is not available under the cap. Levers not tried: speculative decoding from the in-file MTP
  block (needs the `nextn` layout, whose `eh_proj` takes `concat(enorm(e), hnorm(h))`; the existing S06 head reads HF-named `mtp.*` tensors), a learned expert profile
  (`device.expert_profile_save` was set; the saved profile was not evaluated), Q4 quants (smaller experts, more of them on the device), the CPU expert pool.
- **Not done / not verified (as then; later work below):** perplexity; contexts beyond ~4.5k tokens at that time (64k later measured in the snapshots); the Q8_0 `MTP/` file; vision. wgpu was later built (commits `e1f1c95d`..`b47166cd`); Vulkan is deliberately not built (below); `UD-Q6_K` was later run (s12/s13).

## Freshbench snapshots (UD-Q5_K_XL; one run each; int8 KV; harness `local-setup/freshbench/rusty-strata-eval/run_qwen4.sh`, results in `results/snapshots/`)

Cap: 13.5 GB for model + KV, enforced by a free-VRAM watchdog (kill under 1,100 MiB free). Decode tok/s at 8k / 32k / 64k context (the harness's two stand-in prompts, thinking off, one warm pass), peak VRAM GB.

| snapshot | change | decode 8k / 32k / 64k | peak VRAM | note |
|---|---|---|---|---|
| s0 baseline | 3072 MiB dense + 8192 MiB expert cache, no adaptation | 25.2 / 25.1 / 24.9 | 13.05-13.48 | qc pass, HellaSwag 79.3, WinoGrande 79.3 (generative MC), freshbench coding 5/5, reasoning 1/2 (`tank_fill`), rws 85.4 |
| s1 | `expert_adapt_every=128`, cache 7936 | **36.0 / 36.0 / 36.6** | 13.03-13.45 | **+43%**. At cache 8192 the run tripped the watchdog twice (1,040 and 1,098 MiB free), so adaptation costs about 100 MiB more than the baseline: the cache was lowered 256 MiB |
| s2 | s1 + start from the saved profile (`expert_profile`) | 32.5 / 33.3 / 33.8 | 11.06-11.48 | worse than s1; this mode runs the host-LRU path (cold experts on SSD) and leaves ~2 GB of the cap unused |
| s3 | s2 with cache 9984 | 33.3 / 33.2 / 33.8 | 11.06-11.48 | the cache size did nothing in profile mode |
| s4 | s2 with dense budget 5120 | 33.0 / 32.0 / 32.6 | 11.48-11.57 | nothing: all 40 layers are already on the device |
| s5 | s1 + prompt-lookup drafting (3 tokens) | 33.4 / 32.9 / 33.1 | within cap | worse than s1: the stand-in prompts are not repetitive; not kept |
| s6 | s1, full sweep | 35.0 / 34.9 / 35.0 | within cap | qc pass, HellaSwag 79.75, WinoGrande 79.0, coding 5/5, reasoning 2/2, rws 88.9: same quality as s0 (placement does not change outputs; the `tank_fill` flip is sampling noise) |

**Best configuration so far (s1): `[device] vram_budget_mib = 3072`, `expert_cache_mib = 7936`, `expert_adapt_every = 128`, no profile, KV int8.** Adaptation, not a larger cache or a preloaded profile, is the lever.
Open (not built): the in-file MTP head as a draft source (measured slower on the same-shaped Swift pack: S06; not worth building speculatively), a Q4 quant (later fetched and measured: no speed gain), wgpu loader (later built), Vulkan (out of scope: Bonsai-only, decided not worth building), why profile mode leaves 2 GB unused.

**Later snapshots:** s7 = s1 + the in-file MTP head (`lookup_draft = 3`, S06-R030): **15.2 / 15.0 / 16.0 tok/s** (s1: 36.0 / 36.0 / 36.6); 57.6% of drafted tokens accepted on a code prompt. A loss: verification windows read extra cold experts and the draft cell runs on the CPU. s5 (before the head was bound) measured prompt-lookup drafting instead. The wgpu path now refuses the fused tensors by name (commit `ff403517`).

**Snapshots (speed pass 3).** A `rocprofv3` trace of s1 decode (about 19 s of kernel time, matching wall time per token): `k_matvec_q8k_exact_pair` (expert gate/up) 33%, `k_matvec_q6k_lanes` (Q6_K down) 18%, native dense matvecs about 28%. Pair-call durations run p10 104 us to p90 533 us, so about half the per-call time is host-read stalls on top of a ~110 GB/s resident floor; the host link is PCIe 4.0 x16. After adaptation about 21-26% of routed lookups are host-resident. s9 = s1 + a table-aware fast expert-indexed launch (the idea recorded and rejected in `qwen4exp-speed-pass-2.md` item 4; I rebuilt it before reading that note): 33.7 / 33.1 / 34.2, no change in the kernels called, **reverted, not a lever**. s10 = s1 + `STRATA_CPU_EXPERTS=3` (async CPU expert pool, `cpu-kernels.md`): **37.8 / 38.0 / 40.1 tok/s** (+5% to +10% over s1; 13.23-13.49 GB peak; qc pass). Single runs, one machine.

**Q6 (answer to "is Q6 achievable?": yes).** `UD-Q6_K` (47.5 GiB: core shard 27.18 GiB, 5% over the Q5_K_XL core, plus the 20.27 GiB Q8_0 PLE table, which streams from SSD) runs on the HIP engine under the 13.5 GB cap. s11 (cache 7936, `STRATA_CPU_EXPERTS=3`) was killed by the watchdog at 1022 MiB free; s12 = cache 7168, dense 3072, adapt 128, `STRATA_CPU_EXPERTS=3`: **35.3 / 39.2 / 40.5 tok/s** at 8k / 32k / 64k (s10 Q5_K_XL: 37.8 / 38.0 / 40.1), 12.35-12.75 GB peak, qc pass. So Q6 costs about nothing in decode on this machine (single runs; the 8k row is lower, the others equal or higher) and 0.5-1 GB more cache headroom. Quality at Q6 vs Q5 was **not** measured (only the single qc task); `UD-Q6_K_XL` (core 28.36 GiB) and Q8_0 were not tried. Model: `models/qwen4-35b-a3b/UD-Q6_K/`.

**Full freshbench on Q6 (s13):** `UD-Q6_K`, cache 7168, dense 3072, adapt 128, `STRATA_CPU_EXPERTS=3`, int8 KV. Speed **39.3 / 40.6 / 39.6 tok/s** at 8k / 32k / 64k, 12.4-12.85 GB peak. HellaSwag **80.5**, WinoGrande **80.33** (s6 Q5_K_XL: 79.75 / 79.0), coding 5/5, reasoning 1/2 (`tank_fill` failed; it flipped in the Q5 runs too, so sampling noise on 2 problems), qc pass, rws 85.8 (s6: 88.9). Differences from s6 are within the harness's noise on a single run; Q6 is not shown to be better or worse than Q5 here. Results: `local-setup/freshbench/rusty-strata-eval/results/qwen4-s13-q6k-full.json`.

**UD-Q4_K_M (34.9 GB over two shards, downloaded), s1 configuration, full sweep (snapshot `qwen4-q4km-s1-full`):** decode **36.4 / 36.4 / 38.4 tok/s** at 8k/32k/64k (Q5_K_XL s1: 36.0 / 36.0 / 36.6, s6: 35.0), peak VRAM 13.02-13.44 GB (same placement), qc pass, HellaSwag 83.0, WinoGrande 81.0 (generative MC, n=400/300: differences of a few points against Q5's 79.75/79.0 are inside the sampling noise of this harness), freshbench coding 5/5, reasoning 2/2, rws 90.7. So Q4 buys no speed at this placement (the cost is the cold-expert traffic, not the expert size), and Q5 stays the pick for quality.
**Still open:** why a preloaded profile leaves ~2 GB of the cap unused (s2-s4; the runs show the host-LRU path with the device cache sized from the profile, not from `expert_cache_mib`; not investigated in code), a llama.cpp oracle for the MTP draft logits, wgpu/Vulkan support for the packing.

**Why a preloaded profile left ~2 GB of the cap unused (s2-s4, s8; investigated):** the saved `q5xl-profile.bin` (header: 40 layers x 256 experts, 3,527 device slots when it was saved) ranks only **2,686 of the 10,240 experts**, the ones the short s1 run routed to. With `device.expert_profile=<file>` the loader places exactly the ranked experts (all 2,686 fit on the device: ~6 GB of the 7,936 MiB budget; the rest of the budget stays empty, hence 11.1-11.5 GB peak instead of 13.0-13.5), and `preload_host_experts` stages "the hottest non-resident ranked experts", of which there are none (log: `preloaded from the profile experts=0 mib=0`, 8 of 8 starts; not a start-up race: s8 repeated s2 after a 60 s pause: 30.7 / 31.1 / 31.6 tok/s, 11.1-11.5 GB). With `device.expert_profile_save` alone (s1) the new engine starts from the *lifetime route counts* beside the profile, which by then cover 6,712 experts: the preload staged 6,712 experts (15,088 MiB) into the host cache at load and decode was 36 tok/s. **So the profile that matters is a broad one: use `expert_profile_save` (the counts accumulate across runs) and not a profile file saved after a short run.** Not changed in code: filling a leftover device budget with unranked experts would be a placement-policy change (ADR 0021) with no measured benefit here, since adaptation already moves hot experts in.
Vulkan: **not built, by decision (user agreed it is not worth it).** ADR 0047's scope keeps `strata-vulkan` to the dense Ternary Bonsai 27B family; HIP is the daily path for `qwen4exp`, and wgpu covers the portable case.

**MTP head oracle:** the in-file head matches llama.cpp's own MTP context on the real file (first three pairs bit-identical, worst KL 0.0048 over seven pairs; S06-R030, `tools/oracle/oracle_mtp_qwen4.c`, `crates/strata-engine/tests/mtp_nextn_oracle.rs`). So the 15 tok/s of snapshot s7 is the cost of drafting here (extra cold-expert reads per verify window and a CPU draft cell), not a mis-bound head.

## What fits bigger than Q6 (estimate, not measured)

Sizes from the unsloth repo tree: `UD-Q6_K_XL` core 28.36 GiB (Q6_K 27.18), `Q8_0` core 35.61 GiB, each plus a 20.27 GiB Q8_0 PLE table that streams from SSD; BF16 is 105 GiB. Host RAM is 62 GB with the host-expert cache soft limit at 65% of `MemTotal` (about 40.7 GiB). Q6_K_XL should fit like Q6_K with a slightly smaller expert cache. Q8_0 should fit in host memory but puts about 30% more expert bytes per token over the PCIe 4.0 link, so decode would probably fall (a guess; not run, a 56 GiB download). BF16 cannot be held in RAM and would read cold experts from SSD every token. Q6_K scored the same as Q5_K_XL within noise (s13), so a larger quant is not expected to show on these benchmarks.

## Perplexity, Q5_K_XL vs Q6_K (narrow measurement)

CPU engine, teacher-forced, `crates/strata-engine/tests/qwen4_real_ppl.rs` (ignored developer test; `STRATA_QWEN4_MODEL`, `STRATA_QWEN4_VOCAB`, `STRATA_PPL_TEXT`, `STRATA_PPL_TOKENS`). Text: this repo's `ai-docs/vision.md`, `architecture.md`, `glossary.md` and `process.md` concatenated (22 KB of technical English), first 2,048 tokens, 2,047 scored positions, one run per file (300 s each).

| file | mean NLL | perplexity |
|---|---|---|
| UD-Q5_K_XL | 2.214437 | 9.1563 |
| UD-Q6_K | 2.222184 | 9.2275 |

Q6_K is 0.8% *higher*, i.e. no sign that it is better; with one short text this is inside noise either way. It agrees with s13 (Q6 same as Q5 on the benchmarks). **Not** a quality ranking: the text is domain-specific and small, the engine is the CPU one (so it checks the weights, not the HIP device path), and there is no llama.cpp number on the same tokens for an absolute check. `strata kld --perplexity` (same mean-NLL maths, unit-tested helper `nll`) exists too but the HIP engine refuses this model's plan on a teacher-forced chunk (`this chunk needs the one-token path`, `strata-hip/src/model4.rs` `chunk_ok`); not investigated.

## Remaining levers, decision record

The MTP head loses (s7, above) and the unused-budget question is explained (above). What is left: enabling `STRATA_CPU_EXPERTS=3` for this model (user's call; +5-10%, not bit-identical), installing a Qwen4 daily-driver config (candidate written as `local-setup/testbox/systemd/strata-qwen4.toml`, not installed; `/etc/strata/strata.toml` still serves Bonsai), Q6_K_XL/Q8_0 (estimate only).

## CPU expert pool on by default for a served `qwen4exp` model (user: "make it auto-detect")

`HipQwen4::set_cpu_experts_auto` (called by the server after a load, eager and lazy; `Loaded::apply_cpu_pool_default`) sets the pool to `cpu_pool::auto_experts` = **3** when `STRATA_CPU_EXPERTS` is unset, the host has **8 or more hardware threads** and **no draft source** is on (`spec_draft = 0`; verify windows run the overlapped window path, which the pool turns off, and drafting measured a loss here anyway). A set `STRATA_CPU_EXPERTS`, 0 included, wins. The pool acts only when the host expert cache is on and a routed expert is host-resident, so a model wholly on the device is unaffected. The library default (`HipQwen4::load`, tests) stays off, so the bit-identical parity tests are not changed. Unit test `the_auto_rule_is_three_unless_drafting_or_few_cores`; the synthetic `cpu_pool_hip` test still passes.

Measured through the server with the variable unset (snapshot s14, Q5_K_XL, cache 7936, adapt every 128, int8 KV, speed phase only, one run): **39.2 / 40.4 / 40.6 tok/s** at 8k / 32k / 64k, peak VRAM 13.54 / 13.09 / 13.48 GB (s6 without the pool: 35.0 / 34.9 / 35.0; s10 with the env var: 37.8 / 38.0 / 40.1). Text can differ from the pool-off path (CPU sums in another order); quality was not re-run for s14 (the s10 and s13 full runs used the pool). The 8k peak is 40 MB over the 13.5 GB cap, as s6's was (13.53).

## Parameters for running Qwen4 as a reasoning model (upstream model card, fetched via search, not verified against a second source)

Source: Qwen/Qwen4-35B-A3B card, "Thinking Control" and "Best Practices" (published); the unsloth GGUF README repeats it. Also checked against the file: `tokenizer.chat_template` and `general.sampling.*` in the GGUF.

- **Thinking mode (the default): `temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0, repetition_penalty 1.0`.** The GGUF carries `general.sampling.temp 1.0 / top_p 0.95 / top_k 20`, so a server with no `[sampling]` section already gets them.
- **Non-thinking: `0.7 / 0.80 / 20 / min_p 0 / presence_penalty 1.5`.** Presence penalty 0-2 can curb endless repetition at some risk of language mixing.
- **Effort: `reasoning_effort` = `xhigh` (complex tasks, quality first), `high` (default), `low` (fast, minimal thinking), `off`; `enable_thinking=false` equals `off`.** `preserve_thinking` defaults on (history keeps its reasoning). The template opens `<think>` itself in the generation prompt and writes `Reasoning effort is set to <effort>.` into the system message; `off` closes it at once. Mixing `enable_thinking=true` with `off` (or `false` with another effort) raises a template error. The card warns that in multi-turn agentic work a lower effort can cost more total time (more retries).
- **Output budget: 262,144 reasoning tokens + 131,072 answer tokens inside the 1M context.** The 64k daily context here caps that, so long `xhigh` runs can run out (not tested).
- **What this server does with them (read from `crates/strata-server/src/openai.rs:52-78`, not run against this template):** an OpenAI `reasoning_effort` of `none/off/minimal/disabled/false` becomes `enable_thinking=false`, `low` stays `low`, **`medium` is passed through as `medium`, and `high/xhigh/max/maximum` all become `xhigh`**. Qwen4's template accepts only `xhigh/high/low/off` and raises on anything else, so (a) a client sending `"medium"` should get a template error, and (b) a client sending `"high"` (the card's default) gets `xhigh`, i.e. more thinking than the default; an unset effort gives the template default `high`. The mapping looks tuned to another family's template (Bonsai/Qwen3.5). **Fixed (ADR 0050): the API now passes the value as given and the model's template resolves it** (Qwen4: `high` is `high`, `medium` is `high`, `off` is `off`, unknown words are the template's 400); the sentence above describes the behaviour before that change. Not run against the real Qwen4 server end to end. The reasoning block is returned as `reasoning_content`. Our freshbench runs used thinking **off**, so none of the quality numbers above are thinking-mode numbers; a thinking-mode run (default effort, `xhigh`) was **not** measured.

## Bonsai vs Qwen4 sweep, prefill-vs-context bug, seeded variance
Full tables: local-setup `freshbench/rusty-strata-eval/RESULTS.md` and `results/RWS.md`.
- **Prefill depended on the configured context (fixed, a88ea3b7).** `Chunk4::new` (`model4.rs`) hardcoded a 128 MiB scores scratch, so at `--context 65536` prompt chunks were ~31 rows instead of 256 and every expert was re-read ~8x as often (rocprofv3: `mmvq_grouped` calls 2,576 at ctx 16k vs 7,616 at 64k for the same 3,789-token prompt). 4k-token prefill: ctx 16k 176-223 tok/s, 32k 144, 64k 96 -> 186 after the fix (scratch 128-512 MiB, `STRATA_HIP_SCORES_MIB`; 1100 MiB trips the 13.5 GB cap). Server latency bench after the fix: cold 12k/32k/51k 84/230/436 s (was 140/326/596), still 5-8x slower than Bonsai (~1,000 tok/s); slope with depth not isolated. `scripts/ci.sh` not run for this change.
- **Seeded variance (fresh2, 25 problems):** Qwen4 T=1.0 23.3/25 (3 seeds), T=0.6 24.0 (2); Bonsai T=1.0 23.0 (3), T=0.6 24.0 (2), greedy 21. Quality is a tie within noise; Qwen4 uses ~2.2x less time and ~3.9x fewer tokens. The earlier "repeat" passes were replays (Bonsai greedy; no sampling defaults in its GGUF). Sampling defaults unchanged (cards' 1.0).
- **RWS:** Qwen4 Q5_K_XL 89.6, Bonsai Q2_0 88.9; Qwen3.8 rows are higher but use a non-comparable item pool.

## Head-to-head with RustingStrata 1.5.2 (night)
Third-party engine (RustingStudio/RustingStrata, custom license: run/benchmark/study allowed, copying code would pull our work under its license; no code was read or copied). Same 9070 XT and Q5_K_XL file: it decodes 66-75 tok/s and prefills 1,033-1,620 tok/s at 8k; we measure 35.4 and 216 (HTTP bench). 1.9x decode and 5-7x prefill behind, cause not isolated; chunk-size changes on our side (512 rows) did not close it. Quality of its output on this file not checked. Details: local-setup `RESULTS.md`.

### What RustingStrata 1.5.2 does differently (read from its source and comments, described in our own words, nothing copied; its license requires its terms for any substantial copied portion)
- **Decode with misses:** the GPU runs the router, resolves each routed expert to a VRAM slot or "on the CPU", and writes ids, weights and the normed activation into host-mapped pinned memory, then raises a per-layer flag with no stream sync. A spinning CPU worker computes only the missed experts (integer dot kernels, activations as Q8_K) and writes their weighted sum back; the GPU combine waits for it only when that layer missed. The shared expert and rotation run on the GPU while the CPU works. Decode replays recorded graphs. So a miss costs CPU time, not a PCIe transfer.
- **VRAM expert cache:** per-expert slots in shared pools with a slot table per layer; routing counts decay and `adapt` swaps the coldest resident for the hottest missed expert every 8 tokens (we use 128); a long-memory profile is kept separately, and prompt routing is deliberately kept out of it (placing for the prompt's experts hurt decode).
- **Prefill:** chunks of 4096 tokens by default (calibrated per machine); routed experts run as grouped GEMMs over the chunk's (token, expert) pairs sorted by expert; missed experts are staged in groups of 16 with the next group's copy overlapped with the previous group's GEMMs, and an adaptive share of the missed experts (steps of 0.02, balancing CPU against GPU time) runs on the CPU instead of being copied. Their own measurement: for this architecture a 1024 chunk beat 4096 at a 943-token prompt, but long prompts gain from large chunks because every chunk re-stages the missing experts.
- **Why our chunk is 256 rows:** our prompt attention path materialises a scores scratch proportional to context (chunk x context x heads), which is why the chunk shrank with context (fixed in a88ea3b7) and cannot grow. Whether that, the per-chunk expert re-staging, or the decode-miss path accounts for most of the 1.9x / 5-7x gap is not measured (our 512-row test also cut the expert cache, so it did not separate them).
- **Candidate experiments for us:** `expert_adapt_every` 8-32 (cheap); an adaptive CPU share for missed prefill experts; chunk size with an attention path that does not need a context-sized scratch; a miss-on-CPU decode path without PCIe staging (our CPU pool is capped at 3 experts).

### CPU pool size and adapt interval sweep (`local-setup/.../sweep_pool.py`, results `sweep-pool.json`)
Qwen4 Q5_K_XL, ctx 16384, int8 KV, dense 3072 + cache 7424 MiB, one fresh server per arm (no saved profile), warmed with 4 x 400 generated tokens, then `strata bench --url` 4096 prompt / 128 gen x3, decode median; two rounds, second in reverse order. Decode tok/s (mean of two rounds): k=0 27.2, k=1 30.7, k=2 35.0, k=3 38.0, k=4 38.8, k=8 37.7; with k=3, `expert_adapt_every` 8/16/32/128 = 38.5/38.2/38.7/38.0. Prefill about 289 tok/s in every arm. So the pool is worth +40% on a cold placement (not +5-10%, which was measured with a warmed, saved profile), plateaus at 3, and the adapt interval does not matter. Neither closes the gap to the reference engine's 66-75 tok/s (ADR 0051).

### Decode profile, step 0 of ADR 0051 (`rocprofv3 --kernel-trace`, pool k=3, adapt 128, cache 7424 MiB, 4 requests x ~350 tokens, ~1,400 decode tokens, 35.2 s of kernel time)
- `native_small_mmvq_kernel` (resident experts and dense matvecs): 8.3 s + 2.3 s, 563,200 + 193,600 calls at 14.7 / 12.1 us: about 10 small launches per layer-token, launch-bound.
- `k_matvec_q8k_exact_pair` (expert gate/up, host-resident experts read by the GPU): 7.5 s, 51,200 calls at 147 us; `k_matvec_q6k_lanes` (down): 4.4 s, 89,600 calls at 49 us. These two are about a third of all kernel time for roughly one call per layer-token, so the host-resident experts the CPU pool does not take still cost as much as every resident expert combined.
- `k_cpu_join` (the GPU waiting for the CPU worker): 3.3 s, 60,065 calls at 55 us, 9% of kernel time.
- Reading (not yet measured): with k = 3 the pool does not take every host-resident expert (about 0.9 pair calls per layer-token remain on the GPU), and k = 8 gains nothing, so the CPU side is limited by its own job time (one job in flight, rayon wake) before it is limited by k. Next: per-layer counts of host-resident experts taken by the CPU vs left to the GPU, CPU job time vs the GPU's remaining layer time, and the same profile of the reference engine's `bench` for kernel names and call counts (no source).

### ADR 0051 step 1 and 3 results: counters, spinning CPU pool, and what limits decode now
- **Baseline for this stage** (fresh server, `local` config, int8 KV, ctx 16384, dense 3072 + cache **7168** MiB because 7424 tripped the 1100 MiB watchdog on the 8k prefill, adapt 128, pool k=3 rayon, warm 3 x 2048/400, then `strata bench --url` 8192/128 x3): prefill 245-249, decode 36.8-37.6 tok/s.
- Counters (`HipQwen4::cpu_pool_counts`, debug log "CPU expert pool counters" after an adapt pass; lifetime totals, diff two lines): per layer step 3.6 host-resident routed experts of 8 over a warm 400-token decode (2.97 over the 8k run, 5.5 on the first cold request); the CPU took 2.3-2.6 at k=3, left 0.7-0.95 to the GPU. Job time 0.21 ms (rayon) per layer at k=3.
- **Spinning pool** (`spin_pool.rs`: a coordinator thread plus 5 spinning helpers, park after 4 ms idle; `STRATA_CPU_SPIN=0` opts out; same output bits as the rayon path, tested). Paired fresh-server arms, 8k decode: rayon k=3 37.55, spin k=3 38.86 (+3.5%), spin k=8 (CPU takes every host-resident expert, 0 left to the GPU) 39.19 (+4.4%). Job time 0.17 ms at k=3. Prefill unchanged (248). One run per arm.
- **Profile of spin k=8** (`rocprofv3 --kernel-trace`, ~546 decode tokens): `k_cpu_join` 125 us per layer (5 ms per token, the GPU waiting for the CPU), `native_small_mmvq` about 7 ms per token (10 small launches per layer), expert pair/down kernels now only resident experts (57 us / 15 us); about 5 ms per token is neither kernel nor join (host gaps).
- **Why the CPU cannot go faster**: one Q5_K_XL expert is about 2.25 MB (720 MB per token / 320 routed), so 3.6 host-resident experts per layer is about 8 MB, which is 0.17 ms at the 50 GB/s DRAM ceiling: the job is already at it. Every miss costs about 45 us of DRAM time wherever it is computed, so the lever is the **miss count**, not the CPU kernel.
- **The reference's number is a hit rate** (its own log, same file, same card): 3,106 of 10,240 experts on the GPU in 6,984 MB (we hold about the same 7,168 MiB), hit rate 95.7% on its built-in prose and 85.3% on real prompts, at 75 and 66 tok/s. Our warm host-resident share is 22-45% of routed experts (hit 55-78%). So the gap to 60+ tok/s is mostly cache policy and what the placement learns, not the pool. The two benchmarks are not the same prompts, so the hit rates are not directly comparable; a same-prompt comparison needs the route counts of both engines on one text.
- Next (ADR 0051 step 2, now first): measure our hit rate on the reference's real-prompt text; find what the reference does that raises it (re-rank interval 8, prompt routing kept out of the long-term profile, a persisted profile) by experiment on our side.

### ADR 0051 step 2, first part: keep the prompt out of the route counts
- Trace replay (`STRATA_ROUTE_TRACE` on a real Qwen4 run: 10 chat requests built from repo docs, 2-4.5k-token prompts, 400 generated tokens, cache 5632 MiB; simulator in the scratchpad, not kept): decode hit rate with the old rule (prompt + decode counts, pass every 128 ticks, 32 swaps, decay 7/8) 0.674; prompt counts removed 0.774; with passes every 16-32 decode tokens and 8-16 swaps per layer 0.80-0.81. Passes at request boundaries only (what the server does now) with prompt counts 0.636, without 0.721. The reference engine reports 0.853 on real prompts.
- Built: `STRATA_ROUTE_COUNT_PROMPT` (default off) leaves prefill out of the `qwen4exp` HIP route counts, and a prompt no longer advances the adaptive-pass tick on that model. Live, same workload: host-resident share of routed experts 3.68 -> 2.77 of 8 (hit 0.539 -> 0.654, cache 5632 MiB).
- Bench (fresh server, cache 7168, warm 3 x 2048/400, then 8192/128 x3, one run per arm): decode 37.5 (rayon) -> 40.2 (spin + new counts, k=3) -> 41.5 (k=8); prefill unchanged (238-248).
- Not yet: passes inside a request (the replay says 16-32 tokens gains another 5-8 points; a pass is a stall), a persisted learned profile, per-layer slot allocation.

### ADR 0051 step 3, prefill: tall chunks, batched QSA rows, a double-sized buffer bug
- Profile of an 8k prefill at 256-row chunks (`rocprofv3 --kernel-trace`, 2 x ~3.6k tokens): grouped expert kernels 12.9 s of 25 s kernel time (each gate/up/down launch about 5 ms per layer-chunk: the host-resident experts read over PCIe, once per chunk), prompt attention 5.5 s, and about 35% of the 39 s span idle. The idle sat in the per-token sparse-attention loop (one-token indexer query, scores, rank, cells, attention, copies: about 11 launches per token per attention layer, 30,000 iterations, launch-bound).
- Found: `Chunk4` sized the shared-expert buffers (`sgate`, `sup`, `stmp`, `sscalar`) as `n * cap` through a closure that already multiplies by `cap` (cap squared): 770 MiB at 256 rows, 3 GiB at 512, which is what stopped every bigger-chunk test (including the 512-row test, which "cut the expert cache"). Fixed: 1,204 -> 438 MiB at 256 rows, 1,182 MiB at 1024.
- Built: (1) the chunk is `rows` tall whatever the scores scratch holds; attention runs its queries in sub-blocks of `acap` rows (`attn_subblock_hip.rs`, bit-equal to one launch); (2) the server's prefill piece is the model's chunk capacity for `qwen4exp`; (3) QSA rows: `indexer_scores_rows`, `qsa_select_rows`, `attention_cell_rows` (kernels row-batched, per-row cell lists; `qsa_rows_device.rs` bit-equal to the one-query launches), used for chunks past the indexer's window; `STRATA_QSA_ROWS=0` keeps the per-token loop; (4) `qwen4exp` default chunk 1024 rows (`STRATA_HIP_CHUNK_ROWS` overrides).
- Result (fresh server, cache 7168, int8 KV, ctx 16384; one run per arm): 8k prefill 245 -> 616 tok/s; greedy text on a 2.7k-token prompt identical with and without the rows path (80 tokens, same hash); decode 40-44 tok/s (decode did not change in code here; the freed chunk memory and run variance are not separated).
- Still open for prefill: the 800 tok/s target (now about 75% of it): next profile.

### ADR 0051 step 2/3 follow-ups (later): what did not move decode, and what limits prefill
Fresh server per arm, int8 KV, ctx 16384, cache 7168 MiB, warm 3 x 2048/400, `strata bench --url` 8192/128 x3. Run-to-run state drifted (the same binary read 47.4 tok/s decode in one hour and 42.9 in the next), so only back-to-back pairs below are comparable.
- **Hit rate is not the decode limit on the bench text.** Per request, after the first two requests the host-resident share is 0.065-0.085 of the routed experts (hit 0.915-0.935; the cumulative figure, 0.72, includes the cold first requests). A trace replay of that text gives the static oracle 0.92 and the live policy matches it. On the real-document workload (cache 5632) the oracle is 0.71 and the live policy 0.64-0.68. Decode is nearly insensitive to the cache size (4608 vs 7168 MiB: 41-42.5 vs 43 tok/s).
- **Mid-request adaptive passes (built, measured, removed):** a pass every 16/32 decode tokens inside a request (swap pass between steps, 8 swaps per layer) raised the real-document hit rate 0.642 -> 0.676 but lowered bench decode (47.4 -> 43.6 at 16, 45.7 at 32): a pass is a stall, and the bench text has already converged. Not kept.
- **Device-side split of the routed slots (built, measured, removed):** a kernel after the router keeps the device-resident slots and zeroes the rest, the expert launches follow without waiting for the host, and the CPU pool takes every host-resident slot after the launches are queued (the old path waited for the ids first). Decode 43.08 / 43.09 against 42.96 / 42.83 (split off) at cache 7168, and 41.0 / 42.6 against 41.5 / 42.3 at cache 4608: no change. A `rocprofv3` decode window shows the GPU busy for 92% of the span (gaps over 5 us total 8%), so decode is bound by about 1,900 small dependent launches per token (about 11 us each on average), not by the host round trip. `STRATA_HOST_EXPERT_CACHE=0` (everything pinned, no ids round trip) decodes 41-43 too.
- **Largest decode kernel entries (per token, rocprof under the tracer):** `native_small_mmvq` 352 launches 5.0 ms plus 121 launches 1.4 ms, `k_matvec_q8k_exact_pair` (resident gate/up, 100 us per launch against about 18 us at the VRAM rate) 3.25 ms, `k_matvec_q6k_lanes` 1.04 ms, `native_mmvq_multi` 0.6 ms. The exact kernels keep CPU-engine summation order (the bit-identity gates); a faster order would change the text. Not built.
- **Prefill is not PCIe-bound.** 8k prefill at cache 3584 / 5120 MiB: 664 / 673 tok/s, the same as at 7168 (675): the host-resident share of the experts does not matter. The grouped expert kernels for Q5_K and Q6_K had no decode-once `Split` trait (`kSplit<13>`, `kSplit<14>` were false), so each of the 16 columns of a tile re-decoded the weight block: they were 5.65 s of an 11.4 s prefill window at 7% of the dp4a peak. Tile size 8 -> 16 -> 32 gave 656 -> 676 -> 662 and the four-row kernel did nothing for these types (it only exists for `Split` types), which is what that reading predicts.
- **Built: `Split<13>` (Q5_K) and `Split<14>` (Q6_K)** in `iq_kernels.cu`: the weight part is decoded once per (row, k-step) and applied to every column of the tile, with the same integer and float operations in the same order as `vec_dot_q5_K_q8_1` / `vec_dot_q6_K_q8_1` (the grouped result hash over the multi test's data is identical before and after: `23a56257575728c2`). It also enables the four-rows-per-warp grouped kernel for these types. Same-config pairs (cache 5632 MiB because the desktop held 3.5 GB of VRAM that hour): prefill 8k 698 -> 730 tok/s (four-row kernel off vs on; the two-step change from 675 at cache 7168 is 8%); the profile's grouped kernels fell from 9.5 / 6.4 ms to 5.6 / 3.5 ms per call (4.1 s of a 9.6 s kernel span, still the largest entry, at about 12% of the dp4a peak: the per-column scale arithmetic, not the weight decode, is what is left).
- **Built: Q5_K / Q6_K grouped experts on the gfx12 int8 matrix cores** (`mmq_grouped_wmma_kernel` in `iq_kernels.cu`, `STRATA_GROUPED_WMMA=0` opts out): one workgroup owns 64 weight rows and one 16-pair tile of one expert; the activation rows, their block scales and block sums are staged in LDS per 256 values of K, each lane builds its A fragment straight from the packed Q5_K / Q6_K bits, `wmma_i32_16x16x16_iu8` gives the exact integer dots, and the block scales fold in float as the dp4a kernels do (lane layout copied from the ternary prompt kernel's verified one). Against the per-pair native launch the worst relative difference is 1e-7 (the existing `the_grouped_expert_launch_equals_the_per_pair_native_launch`, which covers Q5_K and Q6_K at 512 columns, 96 rows, partial tiles). 8k prefill, same session and config (cache 5632 MiB, a dp4a-split baseline of 791 that hour): **888 tok/s WMMA vs 791 dp4a-split** (another arm pair 835 vs 758); the earlier 675 was the pre-split kernel. The greedy 2.7k-token reply differs from the first token (a near tie in the thinking preamble: float order of the prefill changed by 1e-7), so the text gate is a tolerance gate here, not a hash.
- **Shared expert on a second stream (built, measured, removed):** a fork/join pair (event record + stream wait on both sides, two per layer) put the shared expert beside the routed experts. Decode 19.0 / 19.0 tok/s against 41.3 / 41.2 with the single stream (two paired runs, same config): a cross-stream event wait costs on the order of 250 us on this stack (ROCm 10.1, gfx1201), more than the 60-80 us the overlap hides. Not kept; decode stays on one stream.

## ADR 0051 step 3, decode launch work (late)
Decode profile (`rocprofv3 --kernel-trace`, cache 5632, 8k): ~47 dependent launches per layer, a **fixed ~3.7 us gap between every dependent pair** (30% of the span; a micro-benchmark of 1,500 tiny dependent kernels gives 3.0 us per kernel plain and 2.5 us per kernel in a HIP graph, so graphs would save only ~0.5 us per launch: not built), the dense Q8_0 matvecs read at 0.5-0.6 TB/s (about 6.4 ms of the token, a floor of the file), `HIP_FORCE_DEV_KERNARG=1` no effect. The launching thread is not the limit (it spends its time waiting for the ids). So decode time is (launch count) x (~10 us each, gap plus host plus kernel floor) plus the bandwidth floor, and the lever is the launch count and the slow kernels. Each step below is bit-identical to the one before (same 200-token greedy text hash `eb93d36670` on the 2757-token prompt) and was measured as paired fresh-server arms (8k decode, back to back; drift between runs is 5-10%, so only pairs count):
- **`k_matvec_q8k_kfast_pair`** (routed gate/up, Q4_K/Q5_K, <= 8 blocks per row): one wave per row, four lanes per block, each taking one 64-value quarter (packed integer sums are exact under any split), then the block's float terms and the row's ordered chain from shuffled terms. 101 us -> 35 us per launch; decode 39.6 -> 43 (+8%). `STRATA_KFAST=0` opts out. Test `the_routed_pair_launch_is_the_cpu_engines_bit_for_bit` (against the CPU engine, Q4_K/Q5_K/Q2_K, 1-16 blocks).
- **`k_matvec_q6k_wave`** (Q6_K down): the same idea, 8 value lanes x 4 group quarters per block; 22 -> ~15 us; decode 43 -> 44.2 (+2.5%). Covered by the existing Q6_K CPU-bit test (1-40 blocks).
- **One publish launch** (`k_pub_words3`) for the CPU pool's ids, weights and activation (three launches before): about +4%; **route counts in that launch** on the pool path: +1%.
- **Slot lists in pinned host memory** (`Buffer::write_host`, `ids_g`/`wts_g`): the two `hipMemcpyAsync` copy launches per layer are gone (the host writes the lists after the device published the ids, which sit behind the previous layer's kernels in stream order): +3%.
- **`k_combine_join_gate`**: the routed combine, the CPU pool's join and the shared expert's gated add in one launch after the pool job is spawned: +1%.
Net: about 41 -> 53 tok/s on the same desk state (the desktop's VRAM and clock state moves the whole scale by +-10%: the same binary measured 47 and 52 on different days). `STRATA_CPU_EXPERTS` 3/5/8 are equal again with these kernels (50.0/50.3/50.3, then 51.8/52.5/51.5). Target 60 still **not met**; what is left is launches (about 42 per layer) and the slow kernels (attention 37 us, the large dense matvecs at the bandwidth floor).
- **hc combine+norm also writes the Q8_1 row** (`k_hc_combine_norm_q81`, the down matvec takes it with `matvec_pre_q81`): one quantise launch less, +1% (inside the noise), bit-identical (test `the_combine_norm_q81_launch_writes_the_quantised_row_of_xn`).
- **Not worth building** (measured): HIP graphs (micro-benchmark 2.5 us per kernel against 3.0 plain), `hipExtAnyOrderLaunch` for independent neighbours (2.1 against 3.0 us), `HIP_FORCE_DEV_KERNARG=1` (no change), a second stream (event wait ~250 us). The per-kernel floor on this stack is 2-3 us, about 1,700 launches per token remain, so 60 tok/s needs a lower launch count (megakernel-style fusion of whole sub-blocks), not a cheaper launch.


## ADR 0051: the reference profiled with rocprofv3 (late; kernel names, counts and durations only, no source)
`rustingstrata bench --gpu --backend hip` (the binary has a HIP backend) runs under `rocprofv3 --kernel-trace`. Same file, `--pp 512 --tg 256 --kv q8 --vram-margin 2800 --mtp 0`, decode window of 3 s, **one stream** (stream 0 only carries 1 `copyBuffer` per token), 3,334 experts (7.5 GB) on the card, hit 96.4%:
- **1,300 launches per token** (about 32 per layer), kernel-busy 10.1 ms of a 15.3 ms token under the tracer (65 tok/s; 66% busy, 4.0 us per launch of gap). Ours, same tracer, after this session's fusions: **1,385 launches per token** (so the launch count is now at par), busy **13.6 ms**, token 20.9 ms (47.6 tok/s; 5.3 us of gap per launch).
- Per token: dense `gemv_q8_0` 402 launches, 6.2 ms (15.5 us each; ours 6.4-6.8 ms: **the dense floor is the same**); `moe_gemv_q5_k` 0.8/layer at 23.9 us (gate and up of all 8 experts in one launch) and `moe_gemv_q6_k` 1.2/layer at 16.6 us (ours 35 and 22 us); `moe_route` 6.6 us + `moe_combine` 6.1 us; `gemv_f32` router 4.7 us; `rms_norm` 1.9, `hc_mix` 1.8, `hc_write` 1.5, `hc_silu` 1.0, `quant_xq` 1.2 (only 83 per token against our 343 before the work; their dense matvec reads the activation without a separate quantise launch per matrix), `swiglu_q` 1.3, `deltanet_seq` 6.8 (ours 12), `attn_decode` 16.4 + merge 3.2 (ours 42), one `rms_norm_rope` launch per attention layer.
- The CPU experts are joined inside `moe_combine` (no separate join or publish kernels). Ours: `k_combine_join_gate` averages 28 us over 26 launches per token (0.74 ms a token of the GPU waiting for the pool), `k_hc_combine_norm_q81` 8.6 us x 2 per layer (theirs: `hc_write` 1.5 + `rms_norm` 1.9, no double-precision reduction).
- Back to back (desktop VRAM 1.5 GB): reference **78.7 tok/s decode, 2,431 tok/s prefill at 8k** on its built-in prose (hit 97.1%) and **70.7 decode, 1,570 prefill at 6k** on a real text file (hit 82.2% including prefill); ours on `strata bench --url` 8k: decode 46-55 (drifts with the desktop), prefill 864-913; real text through the server: 47-49.5 decode. So the ADR's 66 tok/s was not the ceiling: the reference measures 71-79 here.
- What is left against the reference, in order of size (each estimated from the two profiles): our kernels are 3.5 ms slower per token (dense 0.5, CPU join wait 0.7, hc combine+norm 0.4, attention 0.25, GDN delta 0.15, expert kernels 0.2, the rest small ones at 2-3 us against their 1-2 us), and the gap per launch is 1.3 us larger (1.8 ms). Hit rate is not the lever (their decode is 66-79 at 82-97% hit).

## ADR 0051: clues from the upstream Strata docs and the RustingStrata docs and code
**Clean-room status.** The user explicitly asked for a read of the upstream docs (`Niko1221/Strata/docs`, 89 files), RustingStrata's docs and its code, after the earlier profile-only rule. This note records *designs in words*; no code is copied. ADR 0051's "clean-room" claim holds only up to this date.

**What the code shows (RustingStrata, HIP backend, one source for CUDA and HIP):**
- The whole token forward is **one recorded hipGraph** keyed by (token count, attention regime, sequence slot, rope mode); position and sequence come from a small device `step` buffer the host rewrites per token, and attention runs both short- and long-context kernels with a device-side early exit. Our measured per-launch gap (3.7 us, 1,385 launches) is already at par with their traced 4.0 us (1,300 launches), so the graph is **not** where the 20.9 vs 15.3 ms/token comes from; it would need position-in-device-buffer kernels, a mailbox CPU join and device-side QSA branches (multi-day).
- Activations are quantised **by the producer's epilogue** (norm, swiglu, hc mix, attention merge write int8 + per-32 scales); the GEMVs read that buffer directly. We have since done this for the hc combine/sum and the beta/alpha, qkv/gate pairs; the same is open for swiglu -> down and attention merge -> o-proj.
- MoE gate+up of all 8 experts is one launch (grid.z = 2), one warp per row, 4 rows per warp when cols <= 512, dp4a over 256-value super-blocks, activation `int2` loads shared by the block's rows. CPU join: `moe_route` writes ids/weights/h into host-mapped memory and raises a request flag (fence skipped when nothing missed); the CPU pool spins on it; `moe_combine` spins on the result only for missed slots. Fully resident layers take a null-mailbox path.
- **PLE is host-side there too**: 16 rows hashed and dequantised from the page-cached GGUF per token, no row cache, no overlap. Their token boundary: device argmax, 4-byte readback, four small uploads, graph launch; no pipelining.
- Expert cache: slots pooled across layers, filled from a persisted per-model profile (decayed counts, decay 0.999 long-term / 0.95 short-term), `adapt` every **8** tokens with hysteresis (`hot >= 1.5*cold + 2`), prefill may swap at most 10% of slots.

**What the docs add:** profile persistence (+10-20% decode there; 54.7% -> 96% hit); `--pcie-frac`-style dynamic split of misses between CPU and PCIe (+10-26% on an R9700); a late-forked shared-expert stream helps when the CPU wait is large and loses when everything is resident; keep >= 1 GiB VRAM free (a 0-free run fell 102 -> 13.7 tok/s); `STRATA_HC_Q8` halves the hyper-connection weight reads (+8% on Strix Halo, **not bit-exact**, KL 0.025: not taken without the user's decision); CPU pool: one spinning worker per physical core except the host core.

**What the traces say we should fix first (prof13 gap analysis):** the idle time per token is 7.25 ms; 2.08 ms of it sits in four big host stalls, the rest is a uniform 3.7 us per launch. The stalls are: the **PLE host lookup before layer 1 (1.0-1.4 ms, GPU idle)**, a 0.42 ms gap before the head matvec, and the logits copy and sampling. Fixing the PLE stall alone is worth about 6% of the token.

## ADR 0051: expert adaptation cadence (late)
The reference re-places experts every 8 tokens with hysteresis; our daily config adapted every 128. Paired `strata bench --url` 8k decode, `--mtp 0`, int8 KV, **4,608 MiB expert cache** (the desktop now holds ~4.7 GB of VRAM, so the 5,632 MiB config trips the 1,100 MiB-free watchdog; absolute numbers are therefore lower than the 55 tok/s measured earlier at 1.5 GB desktop use), two passes each: `expert_adapt_every` 128: 43.6, 46.2 (mean 44.9); 32: 48.0, 47.9, 47.4, 48.1; 16: 48.2, 47.5; 8: 47.2, 47.2; 4: 46.6, 48.1. **Adapting every 8-32 tokens is worth about +3 tok/s (+7%) over 128 and is flat below 32.** The setting only moves experts between the device and host tiers (no numeric change). Recommended `expert_adapt_every = 32` for Qwen4 on this card; the 128 in the older configs (and in `run_qwen4.sh`'s `EXTRA`) predates this measurement. Not measured: hit rate per setting, the effect at 5,632 MiB, and the effect on prefill or quality (placement only, so none expected).

## ADR 0051: like-for-like re-measure in today's VRAM state (desktop using ~2.4-2.6 GB)
- Ours, `strata bench --url` 8k, cache 5,632 MiB, `--mtp 0`, int8 KV, two passes each, `arm.sh` now marks watchdog-killed runs `VOID`: `expert_adapt_every=128` 46.9 / 49.8 tok/s, `=32` 49.5 / 50.0 (hit rate not logged by the harness). So adaptation 32 is worth about +1.5 tok/s here (+3 at the 4,608 MiB cache).
- Reference, same minute, `bench --pp 8192 --tg 256 --reps 3 --kv q8 --vram-margin 2800 --mtp 0`: **decode 78.6 tok/s (77.6-79.2), prefill 2,049**, with only 2,866 experts (6.4 GB) on the card, hit rate 96.6% on its built-in prose.
- So under the same desktop state the reference decodes about 57% faster than our best (50 tok/s) while holding *fewer* experts than the 5.6 GB we hold: expert residency does not explain the gap. It is kernel time (about 3.5 ms/token) plus host stalls (token boundary, PLE, the 0.42 ms gap before the head matvec) plus the CPU join. The decode target (60) is not met under any VRAM state measured this session; the best figure was ~55 at 1.5 GB desktop use.
- Open and not done: a non-bit-exact Q8_1-activation gate/up/down kernel (ADR 0051 only requires quality gates "not worse"; CPU-order bit-identity is our own stricter check, so this needs the user's decision before it becomes the default); `STRATA_PLE_STREAM=0` on the lazy-PLE build; whole-forward graph capture (needs position-in-device-buffer kernels and a mailbox CPU join); the unexplained 0.42 ms gap before the head matvec.

## ADR 0051: token-boundary stalls and the logits readback (session end)
- Gap analysis of a trace taken after the lazy-PLE change (prof14, `expert_adapt_every=32`, 1,385 launches/token, span 21.6 ms, busy 13.8 ms): the remaining >40 us gaps total 2.6-3.1 ms/token and all sit next to `__amd_rocclr_copyBuffer` (the runtime's blit for `hipMemcpy`): after the last layer's `k_hc_combine` (~0.8-1.0 ms), after the head matvec (~0.5 ms, the logits D2H) and next to the PLE and embedding H2D uploads. They are latency of the runtime memcpy path, not our kernels.
- Change committed: the single-token logits readback is a copy kernel into a persistent pinned host buffer plus a stream sync (`Hip::download_f32_pinned`), not `hipMemcpyAsync` into a fresh pageable `Vec`. Bit-identical (greedy 2,757-token hash `eb93d36670` unchanged; `cpu_pool_hip` passes). Paired 8k decode, `q4a32` config (cache 5,632 MiB, adapt 32): before 44.6 / 49.6, after 47.6 / 50.7 tok/s (+3.0, +1.2; two pairs of three planned, the rest not run because the session was stopped). Not re-profiled.
- **Next (not done):** replace the other per-token `hipMemcpy` calls on the decode path the same way: the embedding upload (`upload_f32(&c.x, ..)` then `repeat_rows`) and the PLE upload (`upload_f32(&c.ple_x, ..)`) as host writes into pinned buffers that the kernels read directly (only safe when the previous step ended in a sync; track that); and check what makes the last-layer `k_hc_combine` -> next copy gap ~0.8 ms. Those stalls are ~2-3 ms of the ~20 ms token, i.e. most of the way from ~50 to 60 tok/s.
- Harness lessons: `arm.sh` now prints `VOID` when the VRAM watchdog (`vram_watchdog.sh`, kills under 1,100 MiB free) or a crash ended the run; two A/Bs were lost to silent watchdog kills when the desktop's VRAM use rose from 1.5 to 4.7 GB. Never `pkill -f`/`pgrep -f` a pattern that appears in your own command line. `rocprofv3` children are named after the binary (`pkill -INT -x <binary name>`).

## ADR 0051: pinned embedding/PLE rows (built, measured, removed)
- Built: the one-token step wrote its embedding row and PLE row into pinned host buffers that `repeat_rows` / the Q8 quantise and PLE matvecs read over the bus (only when the previous step ended in a logits readback; `STRATA_PINNED_STEP=0` for the A/B), replacing the two `hipMemcpy` uploads per token. Synthetic tests passed; real file not hash-checked because the speed did not move.
- Paired fresh-server arms, 8k decode via `strata bench --url`, cache 5,632 MiB, adapt 32, int8 KV, three reps each (first rep cold): off 46.4 (first arm, cold), 50.71; on 50.67, 50.62 tok/s. **No effect**: the runtime copy path is not the limiting stall (the gaps next to `copyBuffer` in the trace are the wait for the device work to finish, not the copy). Reverted; not in the tree.
- Fresh decode profile (`rocprofv3 --kernel-trace`, 1k prompt, 300 tokens, under the tracer 40 tok/s): per token `native_small_mmvq` ~413 launches ~6.4 ms (the dense Q8_0 floor, same file as the reference), `k_matvec_q8k_kfast_pair` ~32 launches ~3.8 ms (avg 119 us, min 20, max 630: the long ones are layers with a host-resident slot), `k_matvec_q6k_wave` ~56 launches ~3.7 ms, `k_gdn_delta_rows_regs` ~1.0, `k_attention` ~1.0, `k_hc_combine_norm_q81` ~0.7. Consistent with the earlier finding that cache size and the device-side split do not move decode.
- Lesson: the old `vram_watchdog.sh` and `pkill -x strata` kill `strata.service` too (it is the same binary name); I stopped the service once this way and restarted it with `sudo -n systemctl start strata.service`. Use own-PID kills.
- Left: kernel work with a numerics decision (Q8_1-activation expert kernels), fewer dependent launches (fusions), whole-forward graph capture. None started.

## ADR 0051: decode attention 1,024-thread block (built, +5%, bit-identical)
- Steady-state 8k decode profile (rocprofv3, decode launches only): `k_attention` 10 launches/token at **192 us** (1.9 ms/token) and `k_qsa_rank` 88 us (0.9 ms), together ~13% of the token; the QSA width is 2,051 cells. The kernel ran 16 blocks (one per head) of 256 threads: the K phase was 8 cells per thread, the V phase one dimension per thread over 64 serial 32-cell steps, each step three dependent global loads (cell index, row scale, byte).
- Tried and rejected: `#pragma unroll 3` on the batched dot (649 us, register spills); an LDS-tiled K phase with four lanes per cell (worse than the original K phase even with its compute removed: the staging loop, not the dot, was the cost).
- Built (`STRATA_ATTN_WIDE=0` opts out): for an int8 cache with at most 2,304 cells, the decode launch uses a 1,024-thread block. Cell indices are staged once in shared memory; the V rows are staged 128 cells at a time (one 16-byte load per lane, all issued before the first store); output dimension `d` is shared by four threads, one per accumulator group `j` of the CPU's 32-accumulator dot order (cells `8j..8j+7` of each 32-cell step), combined through shared memory in the same tree, the tail unchanged. Bit-identical: greedy hash `f788b1ddbf90` (short prompt) and `2975479086ce` (3,340-token prompt, QSA active) equal with and without; golden-hash and CPU bit-equality attention tests pass.
- Measured: `k_attention` 157.6 -> 60.7 us at a 5k prompt (V-only 256-thread tiling gave 131.9); 8k decode, paired fresh-server arms, off 51.49 / 51.72, on 54.18 / 54.16 tok/s (+2.5). The first-token/short-context path and non-int8 caches are unchanged.
- Left: `k_qsa_rank` (~59 us per layer), the same treatment for f16/q4 caches, and the K phase.
- `k_qsa_rank` (single-row decode form) rewritten: 64 blocks per workgroup, four threads per block each counting a quarter of the comparison range through wave-uniform loads, partial counts added in shared memory (integer counts, so ranks are unchanged): **59 -> 7.9 us per layer** at a 5k prompt (it was 7 workgroups each running a dependent LDS loop over all blocks). Greedy hashes unchanged (`f788b1ddbf90`, `2975479086ce` on a 3,340-token prompt); 8k decode 54.2 -> 56.4 / 55.9 tok/s (two arms, not paired against the old kernel in the same minute).

## ADR 0051: reference re-measure, dense-byte accounting, any-order launches (evening)
- **The reference runs on Vulkan (RADV), not HIP** (its log: "CUDA unavailable ... using Vulkan"), so `rocprofv3` cannot trace its kernels. Same-minute `bench --gpu --pp 8192 --tg 200 --reps 1 --kv q8 --vram-margin 2800 --mtp 0` with the desktop at ~1 GB: **decode 90.6 tok/s, prefill 749**, 3,866 of 10,240 experts on the card (8,692 MB), hit rate 98.5%. Our bigger cache (8,192 MiB, same session) measured 55.3 tok/s, so residency does not explain the gap; it is per-layer kernel/launch efficiency. (The earlier 78.6 was taken at a heavier desktop state and 2,866 experts.)
- Dense (non-expert) bytes in the GGUF: Q8_0 2,401 MB (token_embd 417 MB is a row lookup; output.weight 540 MB), Q6_K 459 MB: about 2.0 GB per token, i.e. 3.6 ms at 0.55 TB/s. Our `native_small_mmvq` launches take ~6.5 ms/token under the tracer (413 launches), so small matrices are fixed-cost bound, not bandwidth bound.
- Decode trace, one layer pair (rocprofv3, 8k): a fixed ~4.5 us gap (3.7 us untraced) before every one of ~27 launches per layer; the hyper-connection mix is five tiny launches twice per layer (norm, down, silu_scale+quant, up, sum+quant), ~70 us of a ~400 us layer.
- **Any-order launches** (`hipExtLaunchKernelGGL(..., hipExtAnyOrderLaunch, ...)`, supported on gfx12; standalone micro-benchmark: three independent small kernels + one dependent: 16.7 -> 13.2 us per group, i.e. ~3.5 us saved per independent group). Candidate groups: q/k/v (10 attention layers), the GDN qkv/z/beta triple (30), the router chain vs the shared expert (40). Estimated ~10 us per layer (~2%); not built (needs a launch-flag path through the `<<<>>>` wrappers).
- Built this session (all bit-identical, CI exit 0 at 0b2973a0, 428 s): fused routed SwiGLU+Q8_K, 1,024-thread int8 decode attention, QSA rank kernel. Decode 50.7 -> ~56 tok/s at 8k; target 60 and parity (90.6 on this card) NOT met.

## ADR 0051: any-order launches in the one-token decode (built, ~+2.6 tok/s, bit-identical)
- `hipExtAnyOrderLaunch` through `launch_pdl`/`launch_ordered` (`pdl.hpp`, a thread-local flag set by `Hip::any_order`, `STRATA_ANY_ORDER=0` opts out). Marked: attention `k`,`v` after `q`; the delta-net `gate` and the beta/alpha pair after `qkv`; the shared expert's gate/up pair beside the router chain (only when its Q8_1 row was made before the chain). Rule: the first member of a group stays in-order (its barrier covers the shared producer); only launches that read inputs finished before that first launch, and write their own buffers, may follow any-order. Matvecs that quantise inside themselves are not marked (the quantise would race).
- Paired fresh-server arms (8k, cache 5,632, adapt 32), on vs off: 58.43 vs 55.85, 61.61 vs 60.30, long-prompt (3,340 tokens, QSA) 56.26 vs 52.21 tok/s; greedy hashes equal in every arm (`f788b1ddbf90`, `2975479086ce`). Peak reps reach 60-62 tok/s.
- Left: the router's f32 matvec and the shared gate scalar, the routed pair vs shared down, the hyper-connection mix (5 tiny dependent launches twice per layer).
- Extended to the routed gate/up pair (any-order when the shared chain was queued ahead of it, i.e. the host-cache overlap path) and the shared gate scalar's float matvec (`k_matvec_f32_fast`, `k_matvec_q8k_kfast_pair` now go through `launch_ordered`). Paired arms, 8k, on vs off: 61.92 vs 60.45, 61.99 vs 60.39 tok/s (the machine ran faster than earlier in the session: the same off-arm read 55.8 earlier, so only pairs mean anything); hashes `f788b1ddbf90` / `2975479086ce` unchanged. **The ADR 0051 decode target (>= 60 at 8k) is met in this machine state**; the reference on this card measured 90.6 tok/s the same hour, so parity is not.

## ADR 0051: where the large decode gaps are (evening; measured, nothing built)
- Trace after the any-order commits (8k, rocprofv3): 1,396 launches/token, median gap 3.7 us, 11% of gaps now < 0.5 us (overlapped); gaps over 12 us total ~1.15 ms/token. They are (a) ~0.6 ms/token a ~1.1 ms stall once per two tokens next to three `__amd_rocclr_copyBuffer` blits in the routed-expert path (the host staging a missing expert into the pinned LRU: `ensure_host` runs for every selected expert before the CPU pool picks its slots), (b) ~0.33 ms/token between the logits copy kernel and the next token's upload (sampling and request handling), (c) ~0.1 ms of blit-to-blit gaps.
- **Not the PLE lookup**: `STRATA_PLE_STREAM=0` (page-cache table) decodes 62.01 warm against 61.63 / 61.84 streamed (first arm 53.0 while the table was cold); greedy hash unchanged. The streamed lookup costs nothing measurable.
- Levers left, each ~1-3%: skip the pinned staging for experts the CPU pool will take (the pool reads host memory anyway), prefetch the next layer's missing experts (the earlier Q5b prefetch measured a wash), device-side argmax for greedy requests, router+publish fusion, the hyper-connection mix epilogues. Parity (90.6 tok/s Vulkan) needs the whole-forward graph / fewer-launch design, not these.
- **Correction (HIP runtime trace)**: the ~1.1 ms gaps beside the `copyBuffer` blits are `hipHostMalloc` calls (20 of ~1 ms each in a 200-token window; `HostExpertCache::grow_by` adds pinned chunks on demand), i.e. fresh-server warm-up, ~0.1 ms/token and not present once the cache has grown. The "cold-expert staging stall" attributed above is therefore not a steady-state lever; only the first requests after start-up pay it (growing the cache at load would remove it; unmeasured benefit, small). The reproducible steady-state loss stays the launch count (1,396/token at ~3.7 us).

## ADR 0051: whole-token HIP graph, ceiling measured (micro-benchmark only, nothing built)
- The decode token is already one device-side submission: the API trace shows 1.0 `hipStreamSynchronize`, 8.9 small `hipMemcpyAsync`, ~1,387 kernel launches per token (host launch CPU ~4.9 ms of the ~16 ms token; not host-bound).
- `ai-docs/research/graph-launch-microbench.hip` (1,400 dependent one-block-or-more kernels, this card): direct launch 2.93 us/launch (1 block) and 7.3 us/launch (64-256 blocks, host-submission bound in the benchmark), **captured graph 2.35 us/launch** in all three. Our measured real gap is 3.7 us, so a graph would save at most ~1.3 us x ~1,400 = ~1.9 ms/token, i.e. **about +10-12% (62 -> ~69 tok/s), not the 90.6 of the reference**.
- Cost: every per-token scalar kernel argument (position, KV length, ring offsets, expert-table pointers) would have to move to device memory or be patched per node (`hipGraphExecKernelNodeSetParams` x 1,400 per token is itself ~host cost); the any-order groups would become real parallel graph branches. Multi-day refactor of every launch site for ~+10%. Not started; decision for the user.

## ADR 0051: dense-matvec efficiency by launch class (rocprofv3 8k; measured, nothing built)
- `native_small_mmvq` is 6.23 ms/token (43% of 14.5 ms kernel-busy). By grid (32-thread workgroups, so rows ~ grid/32): output.weight (248,320 rows, 540 MB) 857 us = ~630 GB/s, **at bandwidth**; 8,192-row class 40/tok x 32.2 us (~17.8 MB each) at bandwidth; 4,096-row class 30/tok x 17.5 us (~510 GB/s) near it. The loss is in the small classes: 2,048-row 121/tok x 16.6 us (~270 GB/s, ~2.0 ms vs ~1.0 ideal), 512-row 60/tok x 13.0 us (~85 GB/s, latency-bound, 0.78 ms vs ~0.1), 256-row 81/tok x 5.9 us, 4-row 80/tok x 3.7 us.
- Ceiling: closing the small classes to bandwidth would save ~1.5-2 ms/token (~+10%); a whole-token graph ~1.9 ms (~+10-12%, see the graph note); together roughly 62 -> ~75 tok/s. The 90.6 of the reference (11 ms/token) is below our kernel-busy time (14.5 ms) plus a perfect-gap floor, so parity also needs fewer bytes or fewer, larger kernels per layer (e.g. one persistent kernel per layer block), not just launch removal. No single bit-identical change reaches it.
- **Negative: one wave32 per row for the non-small-K `native_small_mmvq`** (each lane carrying the four virtual warps' accumulators and adding them in the original order, so bit-identical; hash `f788b1ddbf90` equal): paired 8k arms 57.68 / 57.60 tok/s against 61.82 / 62.11 with the one-block-per-row kernel, i.e. **-4 tok/s**; long-prompt 49.8. The 4x deeper per-lane dependent chain costs more than the dropped `__syncthreads`/LDS and three quarters of the waves save. Reverted. The small-class loss is more likely the ramp/tail of a 15 us kernel than the block structure; remaining ideas are batching several small matrices per launch (more rows per launch hides the ramp) rather than reshaping one.
- **CPU pool sweep (paired fresh-server arms, 8k)**: `k_combine_join_gate` waits ~35-41 us in 26 of 40 layers (~0.93 ms/token): the join on the CPU experts, which finish after the device's own chain. The defaults are still the optimum: `STRATA_CPU_EXPERTS` default(3) 61.76 / 62.23, 2 -> 57.97, 4 -> 60.19 tok/s; `STRATA_CPU_SPIN_THREADS` default(5) ~62, 3 -> 60.76, 8 -> 62.07. (Greedy hashes differ across expert counts, as expected: CPU and device numerics are not identical; the default keeps `f788b1ddbf90`.) Lever not taken: start the CPU experts earlier than the id publish (needs the router result, so it cannot) or shrink their per-expert time.
