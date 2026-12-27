# hip1 findings (strata-hip: model4, model35, moe, mat, expert placement, host cache, offload, CPU pool)
All paths are under crates/strata-hip/src/. Read-only survey: nothing was compiled or run, so every BUG? rests on reading the code.

### H01 Host expert cache never returns a grant smaller than one slot (BUG?)
Sites: host_cache.rs:541-543 (returns false, no release), host_cache.rs:547-551 (the release comes after; a failed `buffer_host_uninit` also keeps the bytes), host_cache.rs:132-139 (`force`), host_cache.rs:152-171 (`grant`), lib.rs:1385
What: `grant`/`force` add to `granted`; when `0 < granted < stride`, `grow_with` returns without giving it back. Trigger: `MemAvailable - reserve` (or `limit - granted`) is below one stride: each later miss with no free slot leaks that headroom until `granted` reaches the ceiling, so the cache cannot grow again when memory frees.
Helper: `fn whole_slots(granted: u64, stride: usize, max_slots: usize) -> (usize /*slots*/, u64 /*refund*/)` in host_cache.rs; `grow_with` releases the refund before any early return (and on allocation failure).
Tests it allows: granted 0, stride-1, stride, 3*stride+7, more than max; policy `granted` unchanged after a refused growth.
Behaviour change: fixes the leak. Hot path: no.

### H22 A verify window or decode step records its rows for the MTP head twice (BUG?)
Sites: model35.rs:2565-2567 (first `record`, any `mtp.is_some()`), model35.rs:2606-2609 (second `record`, same `tokens` and `pos0`, when `want_logits && n <= wn.w`), model35/mtp.rs:101-106 (`record`), model35/mtp.rs:368-370 (row 0 skipped without a previous hidden)
What: the second call is not contiguous (`pend_pos0 + len == pos0 + n`), so it clears `pend_tok` and sets `have_prev = false` before re-adding the same rows. With the head armed, every logits step of at most `k + 1` rows drops the prompt's or earlier pending rows, and the catch-up skips the first row of the window while `cells` moves past it: holes in the draft head's KV. Replies stay correct (drafts are verified); draft acceptance suffers. By reading only; no test looks at the pending rows.
Helper: the `pend_window` rule of H04 as a small `Pending { pos0, tok, have_prev }` state in model35/mtp.rs, with re-recording the same span a no-op; or drop the second call.
Tests it allows: record(pos0, n) twice leaves earlier rows and `have_prev`; prefill, then one step, keeps the prompt rows.
Behaviour change: draft head sees all rows (acceptance changes; measure). Hot path: yes (per step; bookkeeping only).

### H03 The verify-window row limit is checked after the chunk has been committed (BUG?)
Sites: model4.rs:4879-4881 (`cpu_state`, `pos` advanced), model4.rs:4889-4895 (`n > MAX_VERIFY_ROWS` -> error), model4.rs:1536-1541 (`window` does not check)
What: `window` with 9 or more tokens decodes all of them, moves the sequence, then returns `Unsupported`. The server's windows look capped at 8 (comment at strata-server/src/hip.rs:2821), so this is an API hazard.
Helper: `fn check_window(n: usize, want_logits: bool) -> Result<(), HipError>` in model4.rs, called with the other preconditions at model4.rs:3674-3689.
Tests it allows: n = 1, 8, 9 with and without logits.
Behaviour change: the same error, with the state untouched. Hot path: no.

### H04 MTP pending buffer holds 256 rows but a chunk can be larger (BUG?)
Sites: model35/mtp.rs:15 (`PEND = 256`), model35/mtp.rs:101-110 (`record`), model35.rs:1984-1992 (catch-up cannot help when `tokens.len() > PEND`), model35.rs:1914 (`cap` up to `chunk_rows`, lib.rs:982-985 allows 8192)
What: with the MTP head armed and `STRATA_HIP_CHUNK_ROWS` above 256 (dense folded file, context small enough for the scores budget), a prompt chunk of more than 256 rows fails with "copy span outside the buffers" after its KV and GDN work is done. Not run; needs the env var.
Helper: `fn pend_window(pend_pos0: usize, pend_len: usize, pos0: usize, n: usize, cap: usize) -> (bool /*restart*/, usize /*first row kept*/, usize /*at*/)` in model35/mtp.rs.
Tests it allows: contiguous append, gap, overflow, n == 256, n == 257 (keep the last 256).
Behaviour change: keeps the tail instead of failing. Hot path: no (prefill, once a chunk).

### H02 A one-row verify window takes no snapshot but can be rewound (BUG?)
Sites: model35.rs:2226-2229 (snapshot only for `n >= 2`), model35.rs:1011 (accepts `rows == 1, kept == 0`), model35.rs:1022-1047 (copies `w.s`, `conv_pre`, `conv_hist`)
What: `window_rows(&[t])` then `rewind_window(0)` restores the GDN state from an older or never-written buffer. Server callers: speculate.rs rewinds with `kept + 1` (at least two window rows). `device_rollback` (strata-server/src/hip.rs:298) calls `rewind_window(0)`; its caller `restore` on this path is in the overlapped proposer (strata-engine/src/speculate.rs:722-730), which can have a one-row window but runs only for a drafter that wants residuals, which the server offers for qwen4exp only. So: public API only, as far as I traced. Also in this function, the conv-history spans at model35.rs:1034-1046 are untested arithmetic (`.min(ck)` is redundant).
Helper: `fn rewind_ok(rows: usize, kept: usize, snapshotted: bool) -> bool`, or store `rows = 0` when no snapshot was taken; and `fn rewind_spans(ck: usize, kept: usize) -> (usize /*from_pre*/, usize /*first hist row*/, usize /*hist rows*/)`, both in model35.rs.
Tests it allows: rows 1/kept 0 refused; rows 2/kept 0 and 1 accepted; kept == rows refused; spans for kept 0, ck-1, ck, ck+3 always total `ck`.
Behaviour change: an error instead of corrupt state. Hot path: no.

### H05 MTP catch-up planning is pure and untested (BURIED)
Sites: model35/mtp.rs:359-384 (valid rows, row list, anchor source), model35/mtp.rs:388-394 (batch sizes; 9..=15 -> 8), model35/mtp.rs:408-417 (state after)
What: which rows are fed, from which stored hidden state, at which position, and in what batches is pure index arithmetic over `(pend_pos0, pend_len, cells, have_prev, pos, anchor)`; only device tests reach it. `mtp_forward` also assumes a chunk's positions are consecutive (`q0 - 1 ..`), which nothing states or checks.
Helper: `fn plan_catch_up(pend_pos0: usize, pend_tok: &[u32], cells: usize, have_prev: bool, pos: usize, anchor: Option<u32>) -> Option<Vec<Vec<(usize, u32, Option<usize>)>>>` in model35/mtp.rs.
Tests it allows: pos below pend_pos0 (after a rewind), no previous hidden, anchor at pos 0, batches of 9/15/16/33, consecutive positions.
Behaviour change: none. Hot path: yes (per speculation round; cheap).

### H06 The expert stager's copy planning is inside the launch loop (BURIED)
Sites: expert_stage.rs:122-169
What: grouping adjacent homes of one chunk into runs, aligning, fitting into the remaining scratch and assigning device addresses decides what the GPU reads; only the copy at expert_stage.rs:155 is a device call.
Helper: `fn plan_stage(lists: [(&[(usize, usize, usize)], usize /*stride*/, usize /*per*/); 3], cap: usize) -> (Vec<Copy{off, src, len}>, [Vec<(usize, usize /*off*/)>; 3])` in expert_stage.rs.
Tests it allows: a gap or chunk change ends a run; room exactly `per`; full at matrix 0 leaves 1 and 2 empty; stride < per skipped; offsets 256-aligned.
Behaviour change: none. Hot path: yes (prefill, per layer; keep it allocation-light).

### H07 The prompt precondition is written seven times next to `whole_model::check_prompt` (REPEATED)
Sites: moe.rs:920-928 and 1174-1182; model35.rs:1069-1077 and 2007-2015; model4.rs:1503-1511, 1550-1558, 3681-3689; helper at whole_model.rs:130 (already used by shared_impl.rs:180)
What: token < vocab and `pos + n <= context`, by hand. `check_prompt` and model4's `prefill_chunks` (1503-1511) test the context first; the other six test the vocabulary first. `pos >= context` and `pos + 1 > context` are the same rule in two spellings.
Helper: the existing `check_prompt(tokens, pos, context, n_vocab)`.
Tests it allows: exact fill, one past, token == vocab, both wrong at once (which error wins).
Behaviour change: only which error is reported when both apply. Hot path: yes (trivial cost).

### H08 Slot-state validation exists in three hand-written forms (REPEATED)
Sites: model35.rs:1727-1778; model4.rs:2570-2655; dense_seq.rs:195-231; position/layer rule also whole_model.rs:189
What: layer count, `pos <= context`, `pos * width` cache sizes, recurrent-state sizes, CPU-tail kind. All validate before writing (good), but the messages and rules are separate copies, model35/model4 do not use `check_slot`, and none checks the sizes of a CPU-tail layer (only its kind).
Helper: `fn check_slot_layers(layers: &[LayerState], pos: usize, context: usize, want: &[Want]) -> Result<(), HipError>` with `enum Want { Attn{width, index: Option<(dim, ratio)>}, Linear{conv, s}, Tail(Discriminant) }`, in whole_model.rs. Model4's indexer geometry (model4.rs:2612-2631) is then testable without a device.
Tests it allows: each mismatch per kind; pos 0; indexer keys of another ratio.
Behaviour change: unified messages. Hot path: no.

### H09 QSA window geometry is restated in a dozen places (REPEATED)
Sites: `ratios.get(il).copied().unwrap_or(0).max(1)` model4.rs:1695, 2284, 2344, 2617, 3610, 3898, 3977; width `top_k + ratio - 1` model4.rs:968, 1709, 3610, 3978; dense rows model4.rs:1710, 3612, 3983-3987; index lengths `pos*dim`, `pos/ratio*dim` model4.rs:2286, 2347-2349, 2618, plan 421-426, alloc 674/700-702; chunk QSA tuple model4.rs:965-968
What: the spellings differ (`- 1` against `saturating_sub(1)`; `r > 0` filters against `.max(1)`), and the last-block count is `context / r + 1` for allocation but `pos / ratio` for use. No unit test.
Helper: `struct QsaGeom { ratio, width }` with `new(top_k, ratio)`, `dense_rows(pos0, n)`, `index_lens(pos, dim) -> (raw, pooled)`, in model4.rs (or strata-engine qsa, which the crate already imports).
Tests it allows: pos0 at width-1/width/width+1; ratio 0; raw and pooled lengths at a block boundary.
Behaviour change: none. Hot path: yes (integer arithmetic only).

### H10 Expert-path eligibility is spelled as long inline conjunctions (REPEATED / BURIED)
Sites: model4.rs:4473-4489 (`win_overlap`, `overlap`), 4623-4635 (`win_seq`), 4498-4503 and 4707-4708 (q8k condition twice), 4375-4382, 4422-4434, 4452-4455 (`n == 1 && used <= CHUNK_ROWS && host cache` in each); moe.rs:861-869 against 1141-1150 (`expert_bucketed` / `bucket_ok`, same shape test twice; only the chunk path also needs `offloaded > 0`); path order moe.rs:1406-1471, model35.rs:2433-2473
What: `win_overlap` is meant to be a subset of `win_seq` (it launches the shared expert early for the sequential window path) but the two lists are kept in step by hand: about a dozen identical terms. Nothing tests the implication.
Helper: `fn window_seq_shape(n, window_seq, used, e, n_ff, q8k: bool, pairs: bool, down_q8_0: bool) -> bool` and `fn ffn_path(dense, n, used, bucketed) -> FfnPath`, in model4.rs / chunk.rs.
Tests it allows: win_overlap => win_seq over a grid; n = 1, 2, window_seq, window_seq+1; used 16/17.
Behaviour change: none. Hot path: yes (booleans).

### H11 "Where a non-resident expert's table entry points" is written three ways (REPEATED)
Sites: mat.rs:509-515 (load), mat.rs:935-940 (`demoted_entry`), mat.rs:1031-1036 + 1059 (`detach_segment`); the resident address `segs[i / k] + (i % k) * stride` mat.rs:499
What: cached homes -> the dummy `buf.address()`, else `home + e * per`. The three agree today; a disagreement would make the device read another expert's weights.
Helper: `fn home_entry(home: usize, e: usize, per: usize, cached: bool) -> (usize, bool)`, plus `fn placed_entries(slot_of, seg_addrs, per_segment, stride, home, per, cached)` and `fn demote_range(entries, lo, hi, home, per, cached) -> Vec<usize>`, in mat.rs.
Tests it allows: cached/uncached; short last segment; demotion at `lo` and `hi - 1`, not at `hi`; host entries left alone.
Behaviour change: none. Hot path: no.

### H12 The byte range of expert `id` is checked differently by two neighbours (REPEATED, disagree)
Sites: host_cache.rs:664-667 (`file_bytes`: unchecked `offset + per_expert`), host_cache.rs:717-732 (`copy`: checked), host_cache.rs:682 and 705; "needs staging" also host_cache.rs:261-267, 401, 471-473, 703-704; live free slots counted twice at 437-441 and 480-484
What: one rule, one copy with the overflow check and one without (debug panic / release wrap for an absurd id).
Helper: `fn expert_range(id: usize, per: usize, len: usize) -> Result<Range<usize>, HipError>`; `fn missing(host, slot_of, id) -> bool`.
Tests it allows: id 0, last, one past, `usize::MAX`.
Behaviour change: none for valid ids. Hot path: yes (cheap).

### H17 Only qwen4's batched path stages cold experts when the host cache is on (BUG?, latent)
Sites: mat.rs:509-515 (every non-resident entry points at one zeroed dummy), model4.rs:4566-4568 (the only `ensure_host` on an inference path), mat.rs:151-169 and 2202-2206 (`matvec` reads the table entry as is), model4.rs:2128-2133 (`moe4`), model35.rs:1553-1561, moe.rs:1063-1068
What: a one-token or non-qwen4 path over a host-cached matrix would multiply by zeros with no error. Guards today: the server turns the cache on only for `Qwen4Exp` with `expert_vram` and a profile (strata-server/src/hip.rs:1115-1116), and `expert_vram` puts every layer on the device; the remaining route is model4.rs:1357-1366 (`step` when `chunk_ok(1)` is false: no chunk, or the doc(hidden) host-selection/record diagnostics past the narrowest window). A library caller can also turn the cache on before loading another architecture. Not run.
Helper: `fn host_cache_path_ok(host_cache: bool, batched: bool) -> Result<(), HipError>`, checked at load or in `matvec` (an entry equal to the dummy is an error).
Tests it allows: the four combinations; (device) a cold expert through `matvec` is refused.
Behaviour change: an error instead of zeros. Hot path: yes (one compare).

### H13 Environment switches are parsed by two conventions (REPEATED, disagree)
Sites, not trimmed: model4.rs:1032; model35.rs:718, 1338; gemm.rs:209, 217, 225, 236, 244; host_cache.rs:63-64; mat.rs:29; lib.rs:690. Trimmed: model4.rs:1027, 1033-1036, 1043, 2916, 4757; cpu_pool.rs:189; lib.rs:687, 1824, 5967. Numbers trimmed: model4.rs:1024, 1030; cpu_pool.rs:174. Not: model35.rs:1912, model4.rs:2904, lib.rs:984, host_cache.rs:75-79
What: `STRATA_FUSE_QUANT="0 "` leaves the feature on while `STRATA_ROUTE_PUB="0 "` turns it off. `HostExpertPolicy::from_env` also mixes reading with defaults, clamps and the soft/hard swap, none tested.
Helper: `fn is_off(v: Option<&OsStr>) -> bool`, `fn is_on(..)`, `fn number(v, default, lo, hi)` in a small env module; `HostExpertPolicy::from_values(enabled, total, get: impl Fn(&str) -> Option<String>)`.
Tests it allows: unset, "0", " 0", "1", junk; percentages 0/101; soft > hard swapped.
Behaviour change: padded values now honoured everywhere. Hot path: no.

### H14 Split planning repeats its cost rules across three planners (REPEATED)
Sites: per-layer tensor sum moe.rs:292-296, model35.rs:311-315, model4.rs:415-419, whole_model.rs:54-65; "longest prefix that fits" moe.rs:290-308, model35.rs:309-333; base moe.rs:284-289, model35.rs:275-280; recurrent-state bytes model35.rs:320-321 and model4.rs:401-402 (alloc model35.rs:537-538, model4.rs:599-600); output-or-tied model4.rs:407-411 against `whole_model::output_name`; `Hp35` built twice model35.rs:281-308 / 378-405, `Hp4` twice model4.rs:374-395 / 467-488
What: the planners disagree on the KV cache: `model4::plan_layers` always charges f32 (model4.rs:396-400), while model35.rs:318 charges `cell_bytes(kv, ..)` and moe.rs:283 `KvPlan::layer_bytes`; qwen4's load allocates the packed format, so with int8/q4 KV it over-charges and can leave layers off the card. The doc comment (model4.rs:359-364) states the f32 charge, so it is known, but the server passes no format (strata-server/src/hip.rs:1152). Also none of the three `plan_*` sum-and-fit loops has a unit test; the dense remap (`n_expert == 0` -> 1) is also repeated at moe.rs:129-139.
Helper: `whole_model::layer_bytes(set, il) -> u64`, `fn fit_prefix(base: u64, costs: &[u64], budget: u64) -> Result<usize, u64>`, `fn linear_state_bytes(kernel, conv_dim, n_v, head) -> u64`, `Hp35::from`, `Hp4::from`.
Tests it allows: nothing fits, exact fit, budget one short; kernel 1.
Behaviour change: none for the helpers; charging qwen4's real KV format would be a separate, deliberate change. Hot path: no.

### H15 Scores-scratch capacity and stride formulas are copied (REPEATED, differ)
Sites: model35.rs:1900-1916; model35/mtp.rs:143-144 and 194; model4.rs:2898-2912 and 2925-2930; mat.rs:2455-2456
What: `cap = clamp((budget_mib << 20) / per_row, 1, rows)` four times; `STRATA_HIP_SCORES_MIB` is honoured by qwen35 and qwen4 but not by `ChunkWork`; its default is computed (128..512) in model35 and fixed 128 in model4, where the comment at 2901 still says "between 128 and 512". The shift is unchecked for a huge value. The prompt stride formula is duplicated between Chunk35 and MTP and must stay equal to what the kernels expect.
Helper: `fn rows_in_budget(budget_mib, per_row_bytes, rows) -> usize` (saturating), `fn partial_strides(context, rows, head_dim, compact) -> (usize, usize)` in chunk.rs.
Tests it allows: per_row 0, budget 0, huge budget, 64k context giving fewer than `rows`.
Behaviour change: none (no overflow). Hot path: no.

### H16 `hc_mix_rows` decides its kernel path inline, with one predicate written twice (BURIED)
Sites: model4.rs:3365-3375 (`down_q81`), 3422-3430 and 3448-3455 (the same fused-sum-inject test verbatim), 3488 and 3527-3530 (the `silu_epilogue_ok && rows == hc` rule again)
What: if the two fused-sum copies drift, `up_done`/`sum_done` disagree with what was launched and a sum is skipped. The function has no unit test of the choice.
Helper: `fn hc_plan(HcShape{e, hc, rank, n, fuse, combine}, down: MatFacts, up: MatFacts, inject: Option<MatFacts>) -> HcPlan` in model4.rs; `MatFacts` is plain booleans and sizes.
Tests it allows: n 1/8, rank 1023/1024, hc 4/3, e % 256, inject absent.
Behaviour change: none. Hot path: yes (booleans; the launches stay where they are).

### H18 Resize and swap bookkeeping around the planners is untested (BURIED / REPEATED)
Sites: expert_place.rs:724-748 (host preload choice: profile ranking, per-layer bytes, `break` at the budget, unlike `plan_grow`'s skip; `mask[l * n + e]` relies on `e < n`), expert_place.rs:1163-1194 (three matrices' segments -> `SegInfo`, with the agreement check), 1209-1210 (removal order: later index first), 812-836 against 1080-1108 (in-request rule, count check and `by_layer` built twice; `swap_pass` refuses empty counts, `resize_setup` zero-fills), 386-411 (when a failed load replans and with what budget)
What: each is a decision reachable only with a device. The removal order is what keeps `detach_segment` indices valid.
Helper: `fn seg_infos(layer, [&[(usize, Vec<usize>)]; 3]) -> Result<Vec<SegInfo>, HipError>`, `fn removal_order(victims)`, `fn check_counts(n, pairs, len)`, `fn choose_preload(ranked, resident: &[bool], n_expert, per_layer: &[Option<u64>], budget) -> Vec<Vec<usize>>`, `fn next_budget(resident_bytes, budget, segment_failure, other_failure, replans) -> Option<u64>`.
Tests it allows: matrices with unequal segment lists; two victims in one layer; 0 experts; failure with nothing resident; preload with budget 0, exact fit, resident skipped, ranking order kept.
Behaviour change: none. Hot path: no.

### H19 The `attn_kv_b` split and Q8_0 block serialisation are inside a loader (BURIED / REPEATED)
Sites: mat.rs:657-689 (split and re-quantise), mat.rs:684-687 and 2310-2313 (`d` + 32 `qs` bytes, twice)
What: the slicing of each head's `[nope][vd]` rows and the column-wise quantisation are pure; `legacy_kv_b` has only device integration coverage (`requantize_rows_q8_0` is tested).
Helper: `fn split_kv_b(kind, data, (nope, vd, kl, nh), row_bytes) -> Result<(Vec<u8>, Vec<u8>), HipError>`; `fn push_q8_0(&mut Vec<u8>, &[f32])`, in mat.rs.
Tests it allows: two heads with marked values; nope 32/64; vd 0; nope 31 refused.
Behaviour change: none. Hot path: no.

### H20 Packed KV bytes are encoded twice and decoded in an untested match (REPEATED)
Sites: kvfmt.rs:243-248 and 271-276 (encode), 201-219 (decode by `pack_code`, `_` = Q4), 279-293 (row validation on one write path only)
What: `kv_write_store` checks whole rows and scale count; `kv_write` does not check `values.len()` against `hd`. No round-trip test without a device.
Helper: `fn store_to_bytes(&KvStore) -> (Vec<u8>, Vec<f32>)`, `fn store_from_bytes(code, bytes, scales, hd) -> Result<KvStore, HipError>` in kvfmt.rs.
Tests it allows: round trip per format; ragged length; unknown code.
Behaviour change: none (unknown code could become an error). Hot path: no (slot save/restore).

### H21 Routed-expert checks and slot partitioning are repeated (REPEATED)
Sites: router id check moe.rs:1053-1061, model35.rs:1545-1551, model4.rs:2120-2127 (model4 drops the id from the "negative" message); "slots the device keeps" model4.rs:2072 and 4588
What: the same validation of device output three times, and `shadow_split` re-derives the partition it is checking (that independence is worth keeping only if meant; today it is the same expression).
Helper: `moe::expert_index(id: i32, n_expert: usize) -> Result<usize, HipError>`; `cpu_pool::kept_slots(used, taken: &[usize]) -> Vec<usize>` for the live path.
Tests it allows: -1, n-1, n; taken empty / all.
Behaviour change: one message. Hot path: yes (trivial).

### H23 `window_experts_seq` re-implements `chunk::view` with a stronger bound check (REPEATED, disagree)
Sites: model4.rs:3309-3320 (release `assert!` via `f32_fits`), chunk.rs:90-103 (`debug_assert!` only; used by model4.rs:3008, 4013-4015, 4106-4110)
What: the same sub-buffer view; the shared helper is unchecked in release builds.
Helper: use `chunk::view`, and make its check `assert!(f32_fits(..))`.
Tests it allows: the existing past-the-end test then holds in release too.
Behaviour change: release builds panic instead of reading past the buffer. Hot path: yes (one compare).

### H24 Saved rollback/draft state is not invalidated when the sequence is replaced (BUG?, not sure)
Sites: model4.rs:1320-1344 `reset` and 2698-2702 `install_slot_state` leave `mark.valid` (checked only at 2540); model35.rs:1803-1806 `install_slot_state` does not call `mtp_reset`; model35.rs:868-890 `reset` leaves `win.rows`
What: `rollback`/`rewind_window` after a reset would restore the previous request's position; after a slot install the MTP head keeps `cells`/pending rows of the old conversation (draft quality only, drafts are verified). I found no server path doing the first.
Helper: none needed beyond one `invalidate_saved()` per model; a test belongs with H02's rule.
Tests it allows: (device) mark, reset, rollback is refused.
Behaviour change: stale rollback refused. Hot path: no.

### H25 CPU pool coordinator swallows a failed thread spawn (BUG?, edge)
Sites: spin_pool.rs:242-277 (`.ok()`), spin_pool.rs:281-292 `submit`, cpu_pool.rs:356-361 (`Inflight` drop waits forever)
What: if the OS refuses the thread, the job is stored and never run: the device join times out and dropping the handle spins without end. (`SpinPool::new` is safe: the caller drains.)
Helper: not a pure helper; `submit` should run the job inline when `thread` is `None`.
Tests it allows: a coordinator built with no thread still runs a submitted job.
Behaviour change: inline fallback. Hot path: no.
