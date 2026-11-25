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

## Final figures (`strata bench --model ... --prompt-tokens 512 --gen 64 --reps 3`, f32 KV, 12000 MiB cap, same GPU as the fork)
| file | pp512 tok/s | decode tok/s | PrismML fork pp512 / tg128 |
|---|---:|---:|---|
| Q2_0 | 818 | 52.7 | 1319 / 50.8 |
| PQ2_0 | 815 | 54.8 | 1308 / 53.2 |
| PTQ1_0 | 812 | 54.9 | 192 / 58.8 |

So: decode is ahead of the fork on `Q2_0` (+4%) and `PQ2_0` (+3%) and 7% behind on `PTQ1_0`; prefill is 38% behind on `Q2_0`/`PQ2_0` and 4.2x ahead on `PTQ1_0` (the fork's PTQ1_0 prefill kernel is slow). Single runs of 3 repetitions; the machine drifts a few percent between sessions, so only same-session A/B (the `STRATA_*` switches) is a comparison.

What got it there after the first table (decode, `Q2_0` tok/s unless noted): fused conv+gates+l2 and delta+norm-gate launches for one-row steps 47.3 -> 50.0; the register/shuffle 1024-block norm launch with 16-byte loads 50.0 -> 52.5; `PTQ1_0` repacked to the 2-bit layout 47.1 -> 54.9 (PTQ1_0 only). Prefill (`PQ2_0` pp512): delta-rule launch bounds 573 -> 654; int8 matrix-core kernel 654 -> 815 (tile width 4 token fragments: 8 -> 787, 4 -> 818, 2 -> 773). Server path (`strata bench --url`, PTQ1_0): decode 43 tok/s before the last steps; a long freshbench answer (8960 tokens) streamed at about 47 tok/s end to end.

Where the time goes now (PQ2_0, per decoded token ~18 ms): matvecs 13.3 ms at about 560 GB/s (88% of the 640 GB/s peak), then norm/Hadamard launches, the delta rule and roughly 20% idle across about 900 launches. Prefill (512 tokens, 680 ms): the int8 kernel 314 ms (about 88 TOPS of the card's ~390: the per-chunk scale application costs about three VALU operations per accumulator element, and the kernel uses all 256 registers), delta rule 127 ms (280 bytes of spill left), attention 25 ms, the rest launches.

## Host time inside the measured prefill (late): pp512 1197 -> 1308
Comparing the profiler's kernel timeline (the prefill kernels ran back to back for about 382 ms, no gaps) with the bench's wall time (449 ms) showed about 65 ms of host time inside the measured prefill. Two causes, both timed with temporary instrumentation: `reset()` rebuilt the CPU engine's whole sequence state on every call (31-34 ms; only the layers from `split` on are ever read, so a model wholly on the device now skips it), and the host embedding gather (dequantise plus the 5120-wide Hadamard of each row, 6 ms per 256-row chunk) now runs one row per rayon task. PQ2_0 pp512 1197 -> 1308 (the fork's 1308), PTQ1_0 1195 -> 1305, Q2_0 1117 -> 1210 (the fork's 1319). Every new request pays the reset, so this also shortens time to first token in the server. Lesson: compare kernel span with wall time before tuning kernels.

## The few-token (window) int8 kernel: what it costs and what did not help (late)
In an MTP chat the kernel (`native_mmq_wmma_kernel<128,1>`) is 56% of the GPU time (1451 of 2570 ms in a 300-token answer). Per launch: the 17408-row FFN matrices (272 workgroups, no split-K) 67.7 us against about 37 us at the 640 GB/s read bandwidth (55% of peak), the 5120-row down projection (split 4) 50.9 us (73%), the others 30-49 us. Replacing the eight 2-byte weight loads per lane and step by two 16-byte loads (the same K order) left the per-launch times unchanged (67.4 and 51.2 us), so the load-instruction count is not the limit; a K permutation that gives each lane one contiguous 16-byte load is not possible with 32-value activation scales (each matrix instruction must stay inside one 32-value chunk; the unit test failed at once). An earlier register-prefetch pipelining of this kernel was also negative. Splitting K over 2 workgroups on that shape (`STRATA_MMQ_WAVES=2304`, then 3072: more waves, more bytes in flight) left it at 66.6-66.7 us, so latency/memory-level parallelism is not the limit either (the other shapes: 52.3-52.6, 44.7, 29.4, 49.8-50.8 us, no better than at the default 1536). Open: why the kernel reaches only about half the read bandwidth (350 GB/s on the 272-workgroup shape); not load count, not occupancy, not pipelining depth; the dp4a multi-column kernel (`STRATA_MMQ=0`, windows of 4 columns) lands in the same range per shape (17408 rows 76.0 us against the int8 kernel's 67.7; 5120 rows 47.8 against 50.9; 10240 rows 46.1 against 42.0; 6144 rows 29.2 against 30.2; 12288 rows 54.6 against 49.1; 1024 rows 15.2 against 7.9), so a per-shape choice would save about 1%, and both sit near 300-350 GB/s on the big shape, which points at the memory side rather than the kernel; an isolated benchmark of the kernel on one 22 MB matrix (`cargo test -p strata-hip --lib the_few_token_kernel_in_isolation -- --ignored --nocapture`, 0.15 s) reproduces the in-model speed (69 us, 345 GB/s at 4 tokens; 77 us / 306 GB/s at 1 token) against 591 GB/s read + 591 GB/s write for a device copy of the same bytes, so the kernel itself leaves about 40% of the read bandwidth unused; issuing the weight loads before the activation staging changed nothing (68 us); further isolated ablations (device time confirmed with rocprofv3: 71.9 us per launch, 3.6 us between launches, so the benchmark is device-bound): removing the matrix instruction 62.6 us, the activation loads 66.4, the scale loads 65.3, the epilogue scaling 61.3, the weight loads alone 69.3 (the scale loads still touch a line of nearly every group, so the matrix streams through the memory system either way), all three of weights, activations and matrix instruction 57.9, and every weight-matrix read removed 75 (slower, not faster: not interpretable); four K-steps per iteration with all loads issued together 69.1 (unchanged, bit-identical); the per-128 activation-scale kernel at one token tile (quantisation included) 62-65 us against 69 (8%) at 2-8 tokens. No single part is the bound, as in the prefill kernel (see its ablations above); a restructured kernel is the open item, not a tweak. Candidate not tried: the row-strided access pattern (16 rows of 34-byte groups per wave) against DRAM page locality, and a weight layout made for the kernel (16-row tiles stored contiguously), which would also change the decode kernels' layout; the per-128 prompt kernel (activation scale per 128 values) could use the permuted single load, not tried.

## Q2_0 prefill: the two group products combine first (late)
`Q2_0` has two 64-value weight groups per 128-value step; the per-128 kernel now keeps their two integer products apart and combines `(c0 * d0 + c1 * d1) * da` (three operations per element instead of four): pp512 1210 -> 1232 (the fork's 1319); `PQ2_0` (one group per step) unchanged at 1304-1306. The summation order differs from the previous form by float rounding only; the scalar-reference test passes.

## Latest MTP chat figures (`d87b8b1`, PQ2_0, 300 tokens greedy, end to end)
Code answer 77.2 tok/s, prose answer 63.0 tok/s with the default draft length 3 (plain decode 54.7 tok/s on the direct bench; the server's plain decode matches it: 300 tokens in about 5.4 s). With `STRATA_MMQ=0` (the multi-column matrix-vector kernel for the windows instead of the int8 matrix-core kernel) 73.5 and 59.6: the int8 window kernel is still the better one at 4 rows. One run each: indicative only.

## Per-request cost of the session snapshots (streamed chat, MTP on)
A streamed 300-token answer shows 0.24-0.28 s to the first token for a ~30-token prompt (a prefill of that size takes well under 0.1 s) and 0.207 s between the last token and the end of the stream. Both are the server's session snapshots (S19-R105): one after the prompt, one after the last token, each `slot_bytes` = device readback of the 150+ MB recurrent state, `layers_to` serialisation and a single-threaded SHA-256 of the whole body (about 55% of the cost: `perf` shows `sha2::digest_blocks` 16%, `slotfile::layers_to` 9%, `download_f32` 3% of the server's CPU samples). That is about 5% of a 300-token answer and about 0.2 s of every first-token time. Changed afterwards (same day): the slot trailer is now SHA-256 over a domain tag and the SHA-256 of every 4 MiB chunk of the body, hashed in parallel (`slotfile::body_sum`); `Slot::decode` accepts it and the earlier plain SHA-256 trailer (tested), an older binary reading a new file reports it damaged. First token 0.245 -> 0.19 s, after the last token 0.207 -> 0.139 s (about 0.12 s per request). The remaining 0.14 s is the device readback, `layers_to` serialisation and the page zeroing of the 150 MB buffers; moving the encode to a background thread would need the snapshot store to hold a pending value (not done). Also visible in the same profile: the window path downloads every row's logits (4 MB per 4-row window), scans them for non-finite values and samples on the host, about 1 ms per window; a device-side greedy argmax would remove it but loses the host non-finite check unless that moves to the device too.

## Where a verify window's 28 ms goes (rocprofv3 on an MTP chat)
GPU busy 80% of the profiled span; of the 20% idle, 398 ms (of 517) are the usual 3.5 us dispatch gaps between ~112k launches, 100 ms are 133 gaps over 200 us, 86 of them 70 gaps of about 1.2 ms right after a window's results return: the host syncs, copies a few bytes, spends about 0.8-1 ms on the verify/accept bookkeeping and the next step's setup, and only then launches the rewind copies (144 `k_copy_at` launches, about 0.5 ms of GPU). The window itself is about 23 ms of GPU (the wait of the readback copy). So a 28 ms window is about 23 ms of kernels, 1.2 ms of host between windows and the drafter's steps; the kernel part (the few-token int8 kernel at about half the single-column read bandwidth, even after split-K) is the open item, the host gap is worth about 4% of MTP throughput and was not removed.

## Where a plain decode token goes (rocprofv3, PQ2_0, MTP off)
About 19.7 ms wall per token (54.8 tok/s): 16.0 ms of kernel time and 3.7 ms of gaps between about 930 launches per token. Of the kernel time 83% is the quantised matrix-vector kernels (13.3 ms per token, about 500 GB/s of the 640 GB/s measured read bandwidth, 400 launches), then the delta rule 0.7 ms (48 launches), the fused norm/Hadamard/quantise launches 1.1 ms (257), the f32 matvecs 0.3 ms, conv+gates 0.2, attention 0.2. So decode is limited by the weight reads (about 78% of peak) and by about 4 us of dispatch latency per launch; the other kernels are small. A HIP runtime trace of the same run (rocprofv3 --hip-runtime-trace) shows the host is ahead of the GPU: `hipLaunchKernel` costs 3.5 us a call (97 ms of a 618 ms span, 27,286 launches), and the host's main wait is the per-token copy back (88 waits of about 5 ms), i.e. it is waiting for the GPU, not the reverse. The 3.7 ms of gaps is therefore device-side dispatch latency, not host launch cost, so HIP graphs (which would also need per-step node updates for the position, KV cell and token) are not expected to help much and were not built. The remaining lever is fewer, fatter launches (fusing small kernels across a layer's matrices). The 7% `PTQ1_0` gap to the fork is not a bytes question (see the native layout result above).

## MTP gain depends on the text (late)
The 73-74 tok/s chat figures are for a code answer (a binary-search-tree explanation with a Python implementation, 300 tokens, greedy). On a prose answer (an essay on why the sea is salty, 300 tokens) the same build gives about 60 tok/s with the default draft length 3 against about 53 plain (+14%, not +40%): drafts are accepted less on prose. Draft length sweep, PQ2_0, end to end including prefill, code / prose tok/s: k=2 69.0/59.4, k=3 73.4/60.5, k=4 76.5/59.2, k=5 76.8/57.1, k=6 78.4/54.5. Prose peaks at 3 and code keeps gaining, so the default stays 3. Two prompts, one run each: indicative only.

## Final prefill and MTP figures (evening)
`strata bench --model ... --prompt-tokens 512 --gen 16 --reps 3`, MTP off for the prefill rows (it adds a head pass per chunk), f32 KV, 12000 MiB cap:

| file | pp512 ours | pp512 fork | decode plain ours / fork | chat decode with MTP |
|---|---:|---:|---:|---:|
| Q2_0 | 1044 | 1319 | 52.7 / 50.8 | 73 |
| PQ2_0 | 1100 | 1308 | 54.8 / 53.2 | 74 |
| PTQ1_0 | 1093 | 192 | 54.9 / 58.8 | 74 |

Chat decode with MTP is the streamed greedy 300-token BST answer through the server (end to end, including the 0.6 s prefill). Freshbench on this build: 7/7, quality check passes, one 22,090-token answer sustained about 63 tok/s; the harness speed rows read 71 chunks/s at 8k and 32k context (peak VRAM 10.0 and 11.6 GB). Prefill steps since the earlier table (PQ2_0 pp512): per-128 activation scale 802 -> 875, four-lane delta rule 889 -> 969, decode lane for chunks 969 -> 1055, double-buffered kernel 1100. The grid order puts the token tiles of one weight tile next to each other (pp512 1100 -> 1113). Ablations of the per-128 kernel, each removing one part and timing the whole prefill (the output is then wrong; timing only): without the matrix instruction 1113 -> 1235, without the per-lane weight loads 1166, without the activation loads 1173, with a bare accumulate instead of the scaling 1219: the kernel's time is spread over those parts with little overlap, not one bottleneck, so further gains there need a restructured kernel rather than a tweak. Native `PTQ1_0` (`STRATA_PTQ1_REPACK=0`, 1.75 bits per weight, 7% fewer bytes than the repacked layout) decodes at 48.4-48.9 tok/s against 55.9 repacked and prefills at 591 against 1113 (no per-128 int8 path for it, so the chunk lane is off). Decode is therefore not bytes-bound here: the trit decoder's arithmetic and its uneven split over four threads cost more than the saved bytes, and the repack stays the default; the fork's 58.8 on this file is not reached by either. A wider tile (8 waves, 128 weight rows per workgroup, halving the activation staging per output; `STRATA_MMQ128_WIDE=0` restores 4 waves) took pp512 to 1094 (Q2_0), 1167 (PQ2_0), 1164 (PTQ1_0); the chunk size (128/256/512 rows: 1059/1103/1106) and the occupancy bound (2/3/4 workgroups: 1113/1113/1112) do not matter. The convolution of a prompt chunk now splits its rows over the grid (`k_gdn_conv_par`, bit-identical to the sequential kernel, tested; `STRATA_CONV_PAR=0` restores it): 24 -> 11 ms, pp512 PQ2_0 1167 -> 1198. A shuffle-based tail for the gated norm's double-precision reduction changed nothing and was dropped. Prefetching the next row's inputs into registers in the four-lane delta kernel also changed nothing (1190 against 1197): the serial chain is not waiting on global loads. What is left in a 512-token prefill (about 375 ms: int8 kernel 174, delta rule 70, `PQ2_0` multi-column 27, attention 24, gated norm 15, conv 11): the int8 kernel about 200 ms (about a third of the matrix cores' peak), the delta rule 70 ms, attention 24 ms, conv+gates 24 ms, the gated norm 14 ms.

## MTP
The `-mtp` files' draft head now runs: ADR 0045 items 13 and 14. Streamed greedy decode of a 160-token chat answer through the server (client-side token rate, no prefill, 12 GB cap), same session:

| file | plain | MTP, 3 drafts | PrismML fork plain (tg128) |
|---|---:|---:|---:|
| Q2_0 | 50.6 | 70.8 | 50.8 |
| PQ2_0 | 52.9 | 68.2 | 53.2 |
| PTQ1_0 | 52.9 | 68.2 | 58.8 |

Draft length sweep on `PQ2_0` (300 tokens, end to end incl. a 0.6 s prefill): 2 drafts 63.0, 3 drafts 67.4, 4 drafts 69.9, 5 drafts 70.9, 6 drafts 71.0 tok/s against 51.0 plain; about 70% of drafts are accepted at 2 drafts. Default 3: more rows cost 155 MB of rewind state each. Freshbench with MTP on: 7/7, quality check passes. On a repetitive prompt prompt-lookup drafting (the same windows, no head) reaches 73.6 tok/s against 47.9. The fork reports 1.5 to 1.8x with its MTP on NVIDIA GPUs; its MTP was not measured on this GPU (only `llama-bench` of the fork was built).

Where a 4-row window spends its time (PQ2_0, 32 ms against 18.5 ms for one token): the int8 kernel for few tokens takes 62 us per matrix on average against 33 us for the single-column kernel (per matrix shape: 17408 rows 69 us, the long-K 5120-row matrices 77 us). Tried without effect: prefetching the next step's operands in registers (with and without an LDS-only barrier), a one-wave-per-tile kernel, coalesced LDS staging of the weight bytes (slower). Not tried: split-K for the long-K matrices.

Limits: the head's cache is rebuilt only from tokens fed after a session restore (prefix reuse of a recurrent snapshot), so acceptance is lower for the first tokens of a continued conversation; the draft cache is f32 (8 KB per cell); the head, a state per window row and its cache take about 1.7 GB, hence off by default past a 32768-cell context.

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
- Prefill is 1.2x behind the fork on `Q2_0`/`PQ2_0` (1044/1100 against 1319/1308 tok/s). The int8 kernel runs at about a third of the matrix cores' peak; the delta rule is sequential per token (70 ms of 420).
- `PTQ1_0` decode is 7% behind the fork (54.9 against 58.8) after the repack; the 1.75-bit layout itself decodes slower (47 tok/s with `STRATA_PTQ1_REPACK=0`).
- MTP is implemented (section above); the window kernel for few tokens runs at about half the single-column bandwidth, which caps the gain at about 1.35x.
