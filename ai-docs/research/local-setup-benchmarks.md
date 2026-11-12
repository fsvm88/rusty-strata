# local-setup benchmarks on the rusty-strata server (opened, partly done, blocked on a GPU hang)

Request (user): look at `~/src/local-setup/` (the testing methodology) and run the same benchmarks with the models rusty-strata can now run. Harness and raw results:
`~/src/local-setup/freshbench/rusty-strata-eval/` (`rs_bench.py`, `run_all.sh`, `summarize.py`, `results/*.json`, its own README). **Not committed in the local-setup repo.**

## The reference artifacts (checked)
Two published pages named "Local LLM Benchmarks" (the second is the same page with the repo path removed) hold the Lemonade/llama.cpp benchmark table for this GPU (RX 9070 XT, 13.5 GB weights budget):
weights VRAM, tok/s at 8k/32k/64k/128k/256k context, quality check, HellaSwag/WinoGrande, freshbench, RWS v2. They contain no rusty-strata data. Internal check: the RWS arithmetic reproduces
(Ling 80.36, Granite 78.49, driver 89.84 recomputed from their inputs); the Round 14 callout says Ling's throughput goes "81.3 to 92.9 tok/s" over 8k-131k while the table row has 81.3, 81.4, 81.4, 74.7 at 128k (inconsistent).
Like-for-like speed references from it (llama.cpp, 8k context, other quants): gpt-oss-20b 123, Qwen3-4B 151, Coder-30B UD-Q3_K_XL 151, LFM2-8B 247, Granite Q6_K 92, Ling Q8_0 81, Gemma 4 UD-IQ3_S 168 (fully on the GPU), Nemotron-3 UD-Q3_K_XL 61 (fully on the GPU), GLM-4.7-Flash Q3 98.

## Method differences (all recorded in the harness README)
Server path (HTTP streaming, thinking off) not a direct engine bench; **12288 MiB cap** (standing rusty-strata test cap, not the 13.5 GB weights budget); KV f16 for the speed sweep (f32 fallback when the engine refuses it);
**HellaSwag/WinoGrande are generative multiple choice** (no logprobs on this server), so they and the RWS built from them are **not comparable** with the artifact; the speed scenarios are stand-ins for `lemonade bench`'s code-short/code-explain;
quality check = the round 13 run-length-encoding bug, graded by executing the returned function (the first judge concatenated all code blocks and wrongly failed a correct answer; fixed); freshbench graded with the original `run_bench.py` functions, server-default sampling (temperature 0).

## Results so far (single runs; the HIP engine in fast mode)

| model (quant) | layers on device | weights VRAM GB | tok/s @8k/32k/64k/128k/256k | quality check | HellaSwag/WinoGrande (gen. MC) | freshbench | RWS (not comparable) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 Q4_K_M | 36/36 | 3.58 | 62.4 / 62.3 / 19.1 / 15.1 / 13.3 | pass 3.6 s | 89.0 / 62.3 | 7/7 | 87.8 |
| LFM2.5-8B-A1B Q4_K_M | 24/24 | not measured | 250.0 / 250.2 / 250.0 / 249.9 / 249.7 | pass 3.2 s | 63.2 / 62.3 | 7/7 | 81.4 |
| granite-4.0-h-tiny Q4_K_M | 40/40 | 5.09 | 111.3 / 113.3 / 112.3 / 112.8 / 112.5 | pass 2.1 s | 80.0 / 59.3 | 5/7 (can_balance, max_gapped_sum) | 76.3 |
| gpt-oss-20b MXFP4 | 24/24 | 12.43 | 99.6 / 106.8 / 106.9 / 39.1 / 39.1 | pass 3.3 s | **invalid (0/0)** | 7/7 | invalid |
| Ling-3.0-tiny Q4_K_M | 24/24 | 5.32 | 99.2 / 103.4 / 103.5 / 103.6 / 103.5 | pass 3.4 s | not run (server hung) | not run | none |
| Qwen3.5-9B Q4_K_M | 32/32 | 6.76 | 41.8 / 41.9 / 42.3 / 16.0 / 10.7 | pass 3.8 s | not run (server hung) | not run | none |
Not started: GLM-4.7-Flash UD-IQ2_M (only partly run, aborted), Qwen3-Coder-30B UD-IQ2_XXS, Gemma 4 UD-Q4_K_M and Nemotron-3 Q4_K_M (both hybrid device+CPU), Ornith-1.5, Qwen3.5-35B.

Readings (with the caveats above): the long-context rows fall where the planner has to move layers to the CPU engine to fit the 12 GiB budget (Qwen3-4B with f16 KV: 36 of 36 layers at 8k/32k, 20 of 36 at 64k, 11 at 128k, 5 at 256k),
not because attention gets slower; models with small or no KV growth (LFM2, Granite, Ling) stay flat. gpt-oss at 12.43 GB weights-alone is over the 12 GiB cap at 128k+ (39 tok/s).
The recurrent/short-conv models run at their direct-bench speeds (LFM2 250, Granite 112-113); the dense and MoE attention models run slower through the server than in `strata bench` (Qwen3-4B 62 tok/s here against 96-106 direct, **cause not investigated**:
suspected per-token sampling/logit transfer in the server path).
Freshbench: Qwen3-4B 7/7 here against 6/7 for the Lemonade row (it is non-thinking and answered in 96-610 tokens); Granite 5/7 matches its Lemonade row (same two problems missed).

## Open problems
1. **GPU hang (not fixed, not reproduced).** The server stopped answering mid-MC on Ling-3.0-tiny (request 146, a 290-token prompt) and on Qwen3.5-9B (request 273, a 262-token prompt). The kernel log shows `amdgpu: MES(0) failed to respond to msg=REMOVE_QUEUE` at both moments; the first time the driver reset the GPU and recovered,
   the second time it did not and **the GPU compute queue has been wedged since** (a plain `strata bench --device hip` on Qwen3-4B times out; the CPU engine and `rocminfo` work). Both prompts are just over one 256-row prefill chunk (second chunk of 6 or 34 rows), a path no real-file test exercised (earlier real runs used 128, 512, 2048 tokens);
   that is a hypothesis only, other chunk sizes in the same MC runs (169-257 tokens) were fine. Needs: a GPU reset or reboot (no root here), then a watchdog repro on prompts of 257-300 tokens for the Qwen3.5-9B (model35 chunk path) and Ling (`bailing` chunk path) engines.
2. **gpt-oss MC is invalid**: `reasoning_effort: none` leaves a reasoning model without an answer in the content (and the phase ran 2151 s); rerun with low effort and a larger budget.
3. The speed gap between the server path and the direct engine (above).
4. LFM2.5's weights-VRAM entry is missing (the first harness version tried f16 KV for that step; fixed for later models).
5. Comparisons to the Lemonade table are indicative only: other engine, other quants (Q4_K_M here against UD-Q3_K_XL / Q6_K / Q8_0 / IQ3_S there), other KV format, other VRAM cap, generative MC.
