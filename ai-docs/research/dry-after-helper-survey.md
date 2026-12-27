# Remaining duplication after the helper survey, 2026-12-27

Survey of `7b979d5d`. This follows [section 14](refactor-survey.md#14-sixth-survey-2026-12-27-small-pure-helpers-function-by-function); its completion table supersedes the original helper tickets. Paths below abbreviate `crates/strata-X/src/` as `X/`. Line numbers refer to the surveyed revision.

## Implementation gate

Compare with a clean release build of `895b7ee0` (HIP and Vulkan). Run one server at a time, 2,048 context, 16 threads, no CPU affinity, governor off. Bonsai Q2_0 with embedded draft, f16 KV and 12,800 MiB budget; Qwen4-35B Q5_K_XL int8 with 3,072 MiB budget, 6,144 MiB expert cache, q5xl-profile and adaptation interval 1,000,000. Three greedy chat prompts per backend (reverse a list, explain the blue sky, check five primes; 64 token cap), then HTTP bench 128/64, three repetitions. Compare messages including reasoning. Short timings during concurrent work are diagnostic only; Qwen4's host cache is warming up.

`scripts/ci.sh` passed in 476 s with HIP and Vulkan required for NemoChonk: 2,642 default and 1,033 device-feature tests passed, 192 and 8 skipped respectively. Spec coverage: 760 of 780 requirements have tests. The two test configurations overlap.

All nine greedy messages matched `895b7ee0`, including reasoning. Decode tokens/s, three repetitions per cell:

| Model and device | Baseline median (range) | After median (range) |
|---|---:|---:|
| Bonsai HIP | 113.51 (112.30–113.51) | 114.75 (114.75–114.96) |
| Bonsai Vulkan | 101.12 (97.83–105.18) | 138.16 (137.55–139.69) |
| Qwen4 HIP | 37.72 (24.86–38.67) | 38.27 (34.75–41.50) |

These runs showed no median slowdown. Background load differed. Repeating Bonsai Vulkan back-to-back gave 133.19 baseline and 136.66 after, with identical messages. The large initial difference did not reproduce; no speedup claim.

`REAL_FILES_STRICT=1 scripts/real-files.sh nemochonk hip vulkan` passed on both devices. The short, 2,624-token and 7,024-token replies matched the reference, automatic expert storage was active, and slot saves, restores, continuations and rewinds matched including state hashes. Both devices performed matrix products with zero failed device calls.

### Completed changes

- HIP: shared convolution and last-position checks, Q8 layouts, bucket eligibility, host staging, preload and retry budgets, and swap/resize setup. Nonempty route counts are borrowed. An overflowing preload total stops selection even at `u64::MAX`. The public native/stub sizing query, GPT-OSS unpadded buffers, exclusive QSA end and Qwen4 placement policy remain separate. Granite and LFM2 share slot traversal; selected hybrid engines share attention and routed launches. The 18 synthetic hybrid/residual and 19 CPU-pool/swap/resize device tests passed serially without skips. No allocator or kernel-launch instrumentation.
- A stub-to-ROCm rebuild left `stub.o` in the archive and silently skipped the first HIP run. The new regression check failed on that archive and passed after rebuilding it, also passing in a separate stub build (ADR 0019, `f22e727d`). Only native reruns count above.
- Test support: common metadata overlay and expert tensor generation in testkit (28 temporary fixture digests matched the original); shared trace comparisons, fixture readers and model loops in engine tests; shared server fixtures, requests, HTTP helpers and pressure holders. Model-dependent oracle runs without local files remain unverified.
- CLI and tokenizer: shared punctuation fallback, bench summary formatting, device flag and context checks, URL record conversion and launch port selection. CPU engine: shared Q/K preparation and per-head recurrence, DeepSeek dimension checks, table sizes and batched head widths. The public single-row heads stay separate: routing them through a last-row slice would alter handling of a nonstandard input length.
- Server: one HIP outcome handler for steps, prompts, verify windows, residual variants and top-K. Eight ordinary sequence slot binders use `SeqLm`; CPU snapshots use one retained-byte calculation. Vulkan: shared host/device allocation and row rounding. The device allocation/transfer/drop test passed; no fault injection for allocation or binding failure. Real Bonsai Q2_0 on Vulkan, drafts accepted of 72: f16 45, int8 45, q4 43, k8v4 36.
- `tools/oracle/oracle_trace_common.h` shares trace selection, strided writes, the llama.cpp runner and ordinary argv parsing. The manual check passed on the fork and master. Synthetic Qwen2MoE, Qwen4, DeepSeek4.1 short and long (200 tokens and 600 truncated to 512) gave byte-identical traces and logits to the old tools. No real-file C trace comparison.

### Repeat scan at `8ff03774`

Compared with `895b7ee0`, `crates/` and `tools/` changed by +2,927 / −3,640 across 105 files, including tests (713 fewer lines). The scan below repeated on 1,023 files and 275,722 retained lines found 596 exact groups, down from 632. Exact extra lines fell from 10,384 to 9,059 (−12.8%); masked extra lines fell from 21,815 to 20,406. Verified exact matches and disjoint spans. The exact reduction splits into 664 lines in tests/testkit, 425 in other files and 236 in core Rust. The frozen wgpu and device-source counts stayed unchanged. Some individual changes grew, especially the HIP layout definitions and their boundary tests.

## How much is repeated?

| Group, in classification order | Exact groups | Extra lines | Extra lines after masking names and literals |
|---|---:|---:|---:|
| Touches frozen `strata-gpu`, including its tests | 141 | 2,113 | 6,175 |
| Tests, examples, testkit | 252 | 4,222 | 7,956 |
| Device source (`hip`, `cu`, `comp`, `glsl`, `wgsl`) | 64 | 1,204 | 1,583 |
| Other (tools, templates, web, scripts, headers, etc.) | 22 | 809 | 985 |
| Remaining Rust in the core crates | 153 | 2,036 | 5,116 |
| **Total** | **632** | **10,384** | **21,815** |

Counting one copy per group as necessary leaves 3.75% of the scanned lines repeated exactly. The two scans overlap; never add the columns. Even the exact count includes signatures, opening and closing braces, independent checks and matches across function boundaries. For example, 66 extra lines across `deepseek2:1076`, `deepseek4:1297`, `deepseek41:1724` and `gptoss:678` include the public batch methods and the start of `run_batch`. A trait that needs the same forwarding methods would save little. Masking also makes distinct registry entries in `config/env.rs` look alike. These figures are a search aid, not a deletion target.

**Method.** Full codebase-memory index (25,782 nodes, 117 partial parses, 730 unresolved calls, 40 files excluded by design). Checked callers against source. Independently scanned 1,014 tracked files (276,601 retained lines): Rust, C/C++ and headers, HIP/CUDA, shaders, shell, Python, HTML/CSS/JS and Jinja, including research programs. Excluded `ggml/`, `tables.rs` and Unicode tables. Trimmed each line, dropping blanks and lines beginning `//`, `/*` or `# `; inline comments and some block comments remain. Match windows of 8 retained lines with at least 140 characters, extend equal runs, take groups greedily by length times extra copies, skipping overlapping occurrences. Repeat with 12 lines masking strings and word tokens except common control keywords. Verified all reported ranges are disjoint within each scan and rechecked equality of every exact group. Classify a whole group by the first matching row above. Tests means `tests/`, `examples/`, `*_tests.rs` or testkit; inline tests stay in their file. This differs from earlier surveys; counts do not measure progress against them. Shorter rules, reordered code and semantic equivalence need separate inspection. The shortlist below is a judgement call, not a manual review of every masked hit.

## Pure helpers first

Each row is independently testable. Prefer a private function in the existing owner. For hot paths keep the same allocation count, operation order and dispatch; compare before/after output and speed. For validation preserve error precedence, names and accepted inputs. A changed policy gets a separate patch.

| Priority and sites | What to share | Test first |
|---|---|---|
| 1. `hip/shapes.rs`, `lib.rs:2606,3845,3902`, `batch.rs:1872` (W7) | `conv_need(channels, kernel, rows)` returning state, weight and row byte counts, following `delta_need`. Keep gate and L2 extras local. | Kernel 1/2, zero channels, one vs many rows, overflow at each product, each buffer one byte short. |
| 2. HIP `lib.rs:4905`, `batch.rs`, `gemm.rs`, `Work` allocations including `model35.rs:295` (W8) | Checked Q8 sizes per layout. Distinguish a rounded scratch from an aligned input, split Q8_0 scales/data from packed weights and Q8_1 from MMQ128. Use the same calculation for allocation and validation where the contracts match. | Width 0/31/32/33/127/128/129, multiple rows and overflow. Cross-check against the native size function. Keep the native ABI check independent. |
| 3. `hip/batch.rs:145`, `lib.rs:1177,2890` (W17) | One checked last-position calculation with a step. Keep inclusive last and exclusive end explicit at the call sites. | Empty, one row, non-unit step, last at `i32::MAX`, addition and multiplication overflow. |
| 4. `engine/model4.rs:814`, `deepseek41.rs:913` (E18) | `table_rows_needed` over offset/size pairs in `ngram.rs`. Select Qwen's first `n_heads()` before calling. DeepSeek uses every module. Keep the rank checks local. | Non-monotone offsets, max before last, unused suffix, empty input, checked addition; run `load_golden`. |
| 5. `server/hip.rs:657,696–807` | Six paths repeat the history, adaptation and failure rules. Compute ticks from operation, model family and count; use one small result handler for the mutations. Keep `guard_pass` before the operation. | Qwen4 prompt adds zero ticks, window adds its length, step adds one. With/without residuals: model failure marks failed without appending; guard failure returns before that handler. |
| 6. `engine/deltanet.rs:156,205` | A single per-head update after decay, with state/output slices supplied by the caller. The scalar and channel decays stay separate. | Compare state **and** output bits after several steps, unequal channel decays, zero beta and multiple heads. No new scratch. |
| 7. `tok/pretok.rs:245,371`; `cli/bench.rs:505`, `bench_url.rs:306` | Two small independent changes: punctuation plus whitespace fallback after the word/digit rules; common benchmark summary lines beside `windows_line`. | Byte counts on marks, leading space, CR/LF and slash, digits and contractions. Snapshot missing and present rates, units, spacing and rounding. |
| 8. `engine/deepseek4.rs:237,298`, `deepseek41.rs:299,367` | Share the four-stream restriction, even partial RoPE width and common checked dimension products. Leave model-specific checks in sequence. | Width equal to head size, odd widths, stream count, each overflow, first error with two invalid fields. |

Also finish the smaller open rules in [the previous inventory](helper-survey/README.md): H10 `moe.rs` expert eligibility, H18 host preload/replan/counts, S17 retained snapshot bytes, R15 rounding cooperative rows to 128, R18 bench flag exclusions and launch port precedence, R23 request-record numbers. Use boundary tables (exact fit/one short, 127/128/129, conflicting sources, missing or wrong-typed fields). **Keep H14 separate**: changing the Qwen4 planner's f32 KV charge changes placement and can change reply bits.

## Where the most lines can come out

Figures here are extra exact lines for groups wholly inside each named scope. They are subsets of the table, not estimates of net savings.

1. **`tools/oracle/oracle_trace*.c` (418 across four files).** One trace writer, suffix matcher, stride walk and llama setup. Pass the wanted names, token limit, input and context sizes from thin entry points. `long` reads a file, allows 512 tokens and uses `n + 16` context; the ordinary harness takes argv and uses 64. Test `name-12`, nonnumeric suffixes, strided tensors and byte-compare dumps on the same libllama build. Keep the reference computation independent of Rust. This is the largest concentrated opportunity.
2. **`strata-testkit/src` (299).** Start at `lib.rs:176,387,1113,1317,1479,1742,1999,2171,2335,2468,2671,2927,3067`. Extract metadata overlay (prefix policy, replace, then optional drops and sort), leaving family rewrites in their current order. Then share the four `_exps.weight` Q8/F32 tensor builders at 2342, 2475, 2934, 3074. Freeze tiny GGUF bytes first, including duplicate overrides, global keys, drops and seeded RNG consumption. Avoid sharing production validation with malformed-fixture builders.
3. **`strata-engine/tests` (1,068).** `qwen35moe_oracle.rs:37` and `qwen4exp_oracle.rs:35` repeat 82 lines. Share trace collection/comparison in test support, with synthetic dumps for the last-token suffix, missing names and per-token L2 diagnostics. Preserve each acceptance threshold. Use the same approach for `moe_real_oracle.rs:109` onward and the synthetic `oracle_gguf_bytes` helpers. Keep model construction explicit.
4. **`strata-server/tests` (888).** Reuse fixture opening and request builders in `gumbel.rs:25`, `mtp.rs:26,171,249`, `no_pack.rs:49`; use `common/http.rs` for repeated POST setup. Factor the HIP memory holder in `offload_auto.rs` and `offload_guard.rs`. Leave client disconnect timing, cancellation and per-test assertions visible.
5. **`strata-hip/tests` (935), `strata-vulkan/tests` (171).** Share the deterministic expert workload in `expert_resize_hip.rs:424` and `expert_swap_hip.rs:389`; keep operation schedules independent. Parameterize the Bonsai MTP loop at `bonsai_real.rs:733,839,946` by cache kind with separately named tests. Keep serial execution and the original skip conditions. A skipped real-file test provides no parity evidence.

## Larger changes with side effects

- **HIP slots:** Granite and LFM2 share 23 + 20 lines at `granite.rs:723,753` and `lfm2.rs:697,727`. `whole_model::check_state` already validates before writing. Share only the layer traversal if the mixer adapters stay small. In `server/hip.rs:362` use existing `SeqLm::slot_decode` where `cpu()` implements it, keeping shape-only MoE and `SeqState4` separate. Test a malformed final layer, format/position mismatch and a round trip. Preserve the sequence of writes and dirty-flag updates.
- **HIP launches:** `granite.rs:419` and `nemotron.rs:385` share 45 lines of Q/K/V, optional RoPE, append, attention and output. `bailing.rs:638`, `granite.rs:498`, `lfm2.rs:491` share 20 lines of routed projection. Start with the quantization decisions, then consider a borrowed view of the required buffers. Keep router scaling and shared-expert addition outside. Stop if the adapters cost more than the calls. Compare launch order and CPU parity on synthetic models. No real files here for these families.
- **HIP CPU pool:** `cpu_pool.rs:75,194` both stage the three matrices in ID order. Share that preparation and error mapping. Keep Rayon and spin scheduling separate; test unstaged and repeated IDs and compare output bits, allocations and decode speed at fixed placement.
- **Vulkan:** `lib.rs:631,800` repeats buffer creation, allocation and cleanup. Share the fallible allocation path with explicit memory policy. Keep host preference fallback and device-only live/peak accounting. Test memory selection without a card, then allocation failure cleanup, drop counters and upload/readback on device.
- **CPU heads:** `model_support::head_logits` already handles batched projection. Consider reusing its single-row path in `deepseek2.rs:1047`, `gptoss.rs:649` and `seq_surface_base!` only if it simplifies the calls. Keep scaling, softcap, finite checks and trace order explicit. Avoid a new generic model driver.

## Stop conditions

Keep wgpu frozen, all architectures and analysis tools present. Keep independent scalar/SIMD and CPU/device oracles, upstream templates, kernel specializations and FFI declarations. `Keys::refuse_tensors` already shares the mechanism; the lists in Qwen2 and Qwen3 encode different support. Avoid macros solely to compress registry data or public signatures. Review each patch for net lines including adapters, testability, hot-path allocations and arithmetic order. Apply the [existing parity gate](refactor-survey.md#13-pure-functions-and-one-tensor-reader-2026-12-27) where relevant. The original survey was static; the implementation checks are recorded above.
