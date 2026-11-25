# Ternary Bonsai 2.5 27B on the HIP engine

Model: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, the three `-mtp` files in `/data/rusty-strata-models/bonsai25/`. Hardware: RX 9070 XT (gfx1201, 16 GB, 640 GB/s measured with a plain streaming kernel), 12000 MiB device cap, `strata.service` untouched. Decisions: ADR 0045. Spec: S17-R009 (device addendum), S01-R033.

## Baseline: PrismML's own llama.cpp fork on this GPU (plain decode, no MTP)
Built from tag `prism-b12178-03ec600` with `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201` (`/data/scratch-strata-oracle/prism-new`, `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 2`):

| file | pp512 tok/s | tg128 tok/s |
|---|---:|---:|
| Q2_0 | 1319 | 50.8 |
| PQ2_0 | 1308 | 53.2 |
| PTQ1_0 | 192 | 58.8 |

(Only `llama-bench` of the fork was built; its logits were not compared with ours.)

## This engine, `strata bench --device hip --vram-budget-mib 12000`, f32 KV, synthetic tokens, same GPU
| step | what | Q2_0 decode | PQ2_0 decode | PTQ1_0 decode | pp512 (Q2_0) |
|---|---|---:|---:|---:|---:|
| CPU engine | 16 threads | 3.95 | 3.71 | 1.37 | 5.3 |
| 1 | Hadamard on the device | 27.8 | - | - | 71 (64 tok) |
| 2 | PQ2_0, PTQ1_0 kernels | 27.8 | 28.0 | 14.4 | - |
| 3 | device gates, GEMM limit 96 Mi | 37.5 | 38.6 | 24.4 | 452 |
| 4 | decode lane | 43.7 | - | - | - |
| 5 | fused residual add + norm | 45.0 | 46.3 | 26.3 | 531 |
| 6 | SWAR PTQ1_0 + launch layouts | 47.6 | 49.7 | 43.1 | - |

Numbers are single runs of 2 to 3 repetitions on a machine that drifts a few percent between sessions: only same-session A/B (lane on/off, `STRATA_MMVQ1=`) is a comparison.

## Final figures (same session, `strata bench --model ... --prompt-tokens 512 --gen 128 --reps 3`, f32 KV, 12000 MiB cap)
| file | pp512 tok/s (steady rep) | decode tok/s | PrismML fork pp512 / tg128 |
|---|---:|---:|---|
| Q2_0 | 571 | 49.3 | 1319 / 50.8 |
| PQ2_0 | 573 | 51.4 | 1308 / 53.2 |
| PTQ1_0 | 568 | 45.5 | 192 / 58.8 |

Later steps than the table above: delta-rule prefill kernel stages k/q in LDS (pp +3%), PTQ1_0 trits decoded one factor of 3 at a time (decode 42.7 -> 44.6), the Q8_0 quantise launches nothing reads are skipped on the chunk path (pp +4%), and one-row delta-net steps use the fused conv+gates+l2 and delta+norm-gate launches (decode +4.5%: Q2_0 47.3 -> 49.3 to 50.0, PQ2_0 -> 51.4 to 52.2). The first prefill repetition runs 25% slower (rocBLAS warm-up). Chunk rows 256, 512 and 1024 prefill equally fast (`STRATA_HIP_CHUNK_ROWS`). Server path (`strata bench --url`, server clock, PTQ1_0): decode 43.1 tok/s. Matvec kernels run at about 560 GB/s (88% of the measured 640 GB/s) on PQ2_0; what is left of decode is 1.4 ms of norm/Hadamard launches, the delta rule (0.8 ms) and about 21% idle between roughly 900 launches per token.

## Evaluation (local-setup `rusty-strata-eval/rs_bench.py bonsai25-ptq1_0`, PTQ1_0 file, server-default sampling, KV f16 in the sweep)
- **freshbench 7/7**: five coding problems 5/5 tests each (261 to 2420 tokens) and both reasoning problems correct; the Bonsai 2 run on the PrismML fork scored 7/7 as well (`local-setup/ai-docs/benchmark-results.md`, Round 6-9).
- Quality check (run-length-encoding bug fix, graded by execution): pass, 334 tokens.
- Weights VRAM 6.98 GB (idle desktop subtracted); peak VRAM during the sweep 8.26 / 9.75 / 11.70 GB at 8k / 32k / 64k context (Bonsai 2 on the fork: 15.77 GB at 32k and no start at 64k, so the cap and the hybrid layout matter: only 16 of 64 layers keep a KV cache). Contexts 128k and 262k were not run (a 262k cache does not fit the 12 GB cap).
- Speed rows from the harness: 32.4 / 30.3 / 32.3 tok/s at 8k / 32k / 64k. **That figure is SSE chunks per second, not tokens:** this server merges some tokens into one chunk (a code answer of 256 tokens arrived as 95 chunks with `reasoning_effort: none`), so code prompts read about 20% low; the same server measures 41 tok/s on its own clock and from a client counting tokens. Treat the harness column as a lower bound until the chunking is fixed or the harness counts tokens.
- HellaSwag/WinoGrande (generative multiple choice) not run: the harness reads `~/src/strata-eval/bench/data/hellaswag.txt`, which no longer exists; so there is no RWS v2 for this model.
- Sampling: the harness uses the server's defaults; Bonsai's card recommends temperature 1.0, top-p 0.95, top-k 20, min-p 0 and default reasoning effort `xhigh` (not set here).

## Correctness evidence (and its limits)
- The device transform is bit-identical to `Transform::apply` (signs, block butterfly, scale, `ssm_out` reorder): `hadamard_tests` in `strata-hip`. The fused launches equal the separate ones bit for bit (the norm launch to its sum order: the residual add is exact, the raw row is within 1e-5).
- Greedy text of the CPU engine against HIP on three chat prompts (60 tokens, first 150 characters compared) for all three packings: identical. Lane on/off greedy text identical for remainder windows of 1, 4 and 7 rows on the real `Q2_0` file.
- Not done: logit/KL comparison with the PrismML fork or between the CPU and HIP engines (`strata kld` is HIP-only), long contexts, the vision tower, text quality beyond the eval below.

## Known gaps
- Prefill is 2.3x behind the fork on `Q2_0`/`PQ2_0` (571 against 1319 tok/s; the fork's `PTQ1_0` prefill is 192, ours 568): rocBLAS fp16 GEMMs after a per-chunk dequantise (about 80 TFLOPS), and the delta rule is sequential per token (a quarter of prefill; the kernel spills 670 bytes of registers per thread). The fork's speed needs integer matrix kernels on the quantised weights, not built here.
- `PTQ1_0` decode is 23% behind the fork (45.5 against 58.8); `Q2_0` and `PQ2_0` are within 3% (49.3 against 50.8, 51.4 against 53.2). The PTQ1_0 kernel is ALU-bound (about 5 operations per weight); a lookup-table decode is the next idea.
- MTP: the files carry a one-layer draft head (`blk.64.nextn.*`); this engine ignores it. PrismML reports 1.5 to 1.8x decode on NVIDIA with it.
