Survey of hip2 (117 functions, crates/strata-hip/src; paths below are relative to it). All 117 were read. Nothing was run: every BUG is from reading the code.

On the size checks before FFI: yes, they can be tested pure code, and the primitives already exist (`fits`, `product`, `cells_fit`, `f32_fits`, lib.rs:55-75). What is missing is one shape function per kernel family (W4, W6-W8). A C-side check (codes 2001-2011) cannot see buffer sizes, so a missing Rust size check is not covered there.

### W1 Split planner for gemma4/nemotron can put the head on the device unbudgeted (BUG?, confirmed by reading)
Sites: whole_model.rs:68 (all-fits test includes `head_bytes`), whole_model.rs:80 (`used = base`, no head), gemma4.rs:131-137, nemotron.rs:117-135 (`base` has no head either), `all = split == n_layer` in load_masked.
What: for `base + layers <= budget < base + layers + head` the first test fails, the greedy pass then takes every layer, and `load_masked` loads the head too. The budget is exceeded by up to the head's size.
Helper: `fn pick_layers(cost: &[(u64,u64)], base: u64, head: u64, budget: u64) -> Option<Vec<bool>>` in whole_model.rs, charging the head when the mask is full.
Tests it allows: budget one byte below all+head (must leave one layer off); ties in active/total; no layer fits.
Behaviour change: in that window one layer goes to the CPU. No unit test of the planner exists in whole_model.rs.
Hot path: no

### W2 deepseek2 plan_split leaves out tensors that load_split uploads (BUG?, confirmed by reading)
Sites: deepseek2.rs:178-199 (name list), deepseek2.rs:150 (doc: absorbed attention tensors "stay with the CPU engine"), deepseek2.rs:545-555 (loads `attn_k_b`, `attn_v_b`, `attn_kv_b`), deepseek2.rs:174-175 (scratch for 16 rows) against the chunk buffers up to deepseek2.rs:760 (`crows` = 256 when grouped).
What: with device attention on, the per-head matrices of every device layer go to the card but are not counted. The 256-row chunk buffers are also covered only by the 64 MiB allowance (their size not computed by me). moe.rs:270 sums by `blk.N.` prefix, so it cannot drift this way.
Helper: a pure `fn layer_device_bytes(names, size_of, device_attn) -> u64`, sharing the `device_attn` predicate of W26.
Tests it allows: names list with and without device attention; legacy `attn_kv_b`.
Behaviour change: fewer device layers on tight budgets.
Hot path: no

### W26 deepseek2 takes a per-head matrix kind that its batched prefill cannot launch (BUG?, confirmed by reading; BURIED)
Sites: mla.rs:53-60 (`per_head_ok`: ids support only), deepseek2.rs:445-468 (`device_attn`, inline, layer 0 only), deepseek2.rs:645-650 (`grouped` needs `grouped_ok`), deepseek2.rs:1274-1275 (`t >= 2` calls `mla_rows` whatever `grouped` says), deepseek2.rs:392 and 412 (`matvec_grouped`, unguarded); ids list hip/native_mmvq.cu:2543, grouped list hip/iq_kernels.cu:1910.
What: trigger: Q3_K (type 11) `attn_k_b`/`attn_v_b`, fast mode, a prompt of 2+ tokens. Type 11 is in the ids list and not in `STRATA_GROUPED_FMTS`, so `device_attn` is on, `crows` is 16, and prefill calls the grouped launch for a kind it does not list (I expect an error from the C side; not checked). Not run; no such file is known to me.
Helper: `fn device_attn_ok(&AttnFacts) -> bool` in deepseek2.rs (as gptoss.rs:241 `device_attn_enabled`, which planner and loader share; W2), requiring `grouped_supported` too or routing `t >= 2` through `mla_token` when not grouped.
Tests it allows: kind in ids list but not grouped list; each condition alone; legacy vs split matrices.
Behaviour change: such a file prefills instead of failing.
Hot path: no

### W3 Safe wrappers that leave a buffer unchecked, some of which a sibling checks (BUG?, latent)
Sites: scratch unchecked in `mmvq_f32` lib.rs:2065 and `mmvq_at` lib.rs:4120 (`quantize_q8_1`, `quantize_q8_1_native`, `mmvq_pre*` check theirs); `mmvq_ids` lib.rs:4476 (pub, no size check at all); `mmvq_grouped` lib.rs:4974 and `bucket_matvec` batch.rs:1530 (caller-sized by comment); hadamard `signs` never checked (batch.rs:645, 683, 718, 771) although `gain` is; `q` unchecked in `attention_rows_impl` batch.rs:1172, `attention` lib.rs:3543, `attention_sink` lib.rs:5503 (checked in `attention_cell_rows` batch.rs:1060); `gate` checked in none; views are range-checked only by `debug_assert` (chunk.rs:90-103 `view`, gptoss.rs:136-149 `view_bytes`; one `cells_fit` rule would serve both), so in release an oversized view passes every check here; `idx_select` `wts` lib.rs:4829-4851, `kda_step` `g_raw`/`beta_raw` lib.rs:5027-5054, `mamba2_conv` `conv_b` lib.rs:5132-5152, `group_build` `ids` lib.rs:4902-4920 (comment asserts it, nothing checks it); router outputs unchecked in `router` lib.rs:3630, `router_rows` batch.rs:1415, `route_ds2` (checked in `begin_routed` lib.rs:7007).
What: a public `mmvq_f32` call with a short `scratch` passes every check and the device writes past it. Latent: the only callers of `mmvq_f32` found under crates/ are tests (qwen3moe_hip.rs, api_guards_hip.rs, q80_kinds_hip.rs).
Helper: the shape functions of W4; `mmvq_f32` needs only `scratch.bytes >= q8_1_bytes(n_in, ncols)`.
Tests it allows: each buffer one byte short is refused (device test as for the sibling; the shape function unit-tested).
Behaviour change: new `Invalid` refusals for undersized buffers only.
Hot path: yes (a comparison per launch)

### W4 One dense-matvec need computation, written many ways (REPEATED)
Sites: two row-bytes functions: batch.rs:137 `weight_row_bytes` and `Mat::row_bytes_checked` (mat.rs:245). `row*n_out` then `ntok*n_in`, `ntok*n_out` with their own overflow errors: batch.rs:199, 247, 475 (`matvec_mxfp4_groups`), 523; gemm.rs:179, 289, 401; lib.rs:2080, 4140, 4278, 4336, 4394, 4439. f32/bf16 ladders: lib.rs:2230 (checked_mul), 2287 (saturating), 2338 (`product`), 2385 (checked_mul), 3801 (saturating). Attention score/out sizes: batch.rs:1172, lib.rs:3543, lib.rs:5503.
What: same rule, four overflow styles. `rows == 0` is Ok in `matvec_f32_fast_rows` and an error in the pair form. The `n_in > 1024 && n_in % 8 == 0` shape rule is written twice (lib.rs:2348, 3810). `matvec_q8k_at` (lib.rs:6081) has its own block-byte table and truncates `n_in/256` (the C side refuses the remainder, so no overread).
Helper: `fn matvec_need(kind, n_in, n_out, rows) -> Result<Need{w, x, y}>` in a new strata-hip `shapes.rs`, on `product` (usize::MAX on overflow), modelled on `ple_conv_shapes`; delete `weight_row_bytes`.
Tests it allows: partial block, overflow, zero rows, each kind against `block_bytes`.
Behaviour change: overflow error text becomes "does not fit" (mat.rs:2553 asserts "overflow" on row_bytes_checked, which stays).
Hot path: yes

### W5 exact_q8k_id maps every unknown kind to IQ1_M (BUG?, latent)
Sites: batch.rs:173-188 (`_ => 29`), batch.rs:199 `matvec_q8k_pair_rows` (pub; doc promises `Invalid` for a kind it does not take); second id table lib.rs:6093.
What: e.g. `GgmlType::Q4_0` has whole blocks, passes the size check (its rows are larger than IQ1_M's) and launches the IQ1_M kernel: wrong output, no error. In-tree callers gate the kind first (`pairs_in_one_launch`).
Helper: `fn exact_q8k_id(kind) -> Option<i32>`, used by both wrappers, row bytes from `block_bytes()`.
Tests it allows: every GgmlType: id or None; table equals the old one.
Behaviour change: an error instead of wrong numbers.
Hot path: yes

### W6 Delta-rule buffer checks differ across five entry points (REPEATED)
Sites: batch.rs:2104 `gdn_delta_rows` (no buffer checked), batch.rs:2158 and 2201 (`_x4`, `_snap`: state and snap only, same expression twice), lib.rs:2681 `gdn_delta_at` (q/k/v views only), lib.rs:3991 `gdn_delta_norm_gate_q81` (everything, including `n_v % n_k`).
What: the state size `n_v*hd*hd*4` and the views inside a stride are one shape; only one entry point checks all of it.
Helper: `fn delta_need(n_v, n_k, hd, rows, offs, stride) -> Result<DeltaNeed>` in shapes.rs.
Tests it allows: view crossing the stride, `n_v` not a multiple of `n_k`, state one value short.
Behaviour change: new refusals for short buffers / bad head counts.
Hot path: yes

### W7 GDN conv window/weight sizes written four times (REPEATED)
Sites: lib.rs:2576 `gdn_conv` and batch.rs:1945 `gdn_conv_rows` (checked_mul + `is_none_or`), lib.rs:3851 `gdn_conv_gates_rows` and lib.rs:3908 `gdn_conv_gates_l2` (saturating).
What: `(kernel-1)*channels*4`, `channels*kernel*4`, `rows*channels*4`, with `kernel >= 2`. All agree today; `ple_conv_shapes` already did this for PLE.
Helper: `fn gdn_conv_shapes(channels, kernel, rows) -> Result<(state, weights, vec)>`.
Tests it allows: kernel 1 (write before the allocation), 0 channels, overflow.
Behaviour change: none
Hot path: yes

### W8 Quantised-copy byte sizes hand-written everywhere (REPEATED)
Sites: Q8_1 `n/32*36`: lib.rs:132, lib.rs:3221 (`hc_up_sum_inject`), 3265 (`silu_scale_q81`), 4001 (`gdn_delta_norm_gate_q81`), batch.rs:2488, 2531, and `n/128*144` in gemm.rs (mmq128), while other sites call `q8_1_rows_bytes`. Q8_0 `n/32*2` / `*32`: lib.rs:131, 3783 (`check_quant_fusion`), 5879 (`quantize_q8_0`); about 20 scratch allocations with `div_ceil(32)` (deepseek2.rs:598-606, 702-703, gptoss.rs:359-403, bailing.rs:380-465, granite.rs:288-343, and the lfm2/gemma4/nemotron `Work`). Q8_0 weight `rank/32*34`: lib.rs:3298, `hc_up_sum_inject`.
What: one format rule per kind, rounding differs (gptoss `q8as` is `used*nff` unrounded, others `div_ceil(32)*32`; equal only when the width is a multiple of 32).
Helper: `fn q8_0_bytes(n) -> (d, q)`, `fn q8_1_bytes_pure(n)`, `fn q8_k_bytes(n)` in shapes.rs, with one device test that `q8_1` equals the C size.
Tests it allows: non-multiple widths, overflow.
Behaviour change: none
Hot path: yes (trivial)

### W9 Only gpt-oss checks the device residual before the CPU tail (BUG?)
Sites: gptoss.rs:709, 988 (check); deepseek2.rs:1017 and 1450, shared_impl.rs:617 and 675 (`split_step_fns!`: gemma4, nemotron) do not.
What: ADR 0042 names the device layer that produced a non-finite residual; the other split engines hand it to the CPU tail. Not checked whether those tails report it themselves (they would name their own first layer).
Helper: exists: `check_device_residual`; call it.
Tests it allows: already covered by its own behaviour.
Behaviour change: clearer error.
Hot path: yes (a scan of the residual already downloaded)

### W10 gptoss::step advances the position before the fallible tail (BUG?)
Sites: gptoss.rs:691 (`pos += 1`) before gptoss.rs:709-712 (residual check, `forward_layers`); deepseek2.rs:1017-1020 advances after.
What: a tail error leaves `pos` one ahead of the host tail's cache, so a retry appends at the wrong cell. Needs a failing tail to trigger.
Helper: none needed; move the increment (the device-head branch keeps it).
Tests it allows: a non-finite residual leaves `pos` unchanged.
Behaviour change: position stays put on error.
Hot path: yes

### W11 Rope-table reuse policy is buried behind a lock and an upload (BURIED, BUG?)
Sites: lib.rs:1102-1200 (`rope_cfg_step`; push at 1179/1189, upload at 1194).
What: position bound, step normalisation and hit/rewrite/grow are pure decisions. A new or grown table is pushed with its final `pos0`/`rows` before `upload`; if the upload fails, the next identical call hits a table that was never filled (needs a device fault).
Helper: `fn table_plan(&[TableMeta], n_rot, step, pos0, rows, need) -> Hit(i)|Rewrite(i)|Grow(i)|New`; record `pos0/rows` only after the upload.
Tests it allows: shorter rows hit, other `pos0` rewrites, larger grows, one-row and multi-row tables stay apart. Today only device tests (rope_vs_cpu_hip.rs).
Behaviour change: none except after an upload error.
Hot path: yes

### W12 theta_scale written in ten places that must agree to the bit (REPEATED)
Sites: lib.rs:1129 (`want`), deepseek2.rs:760, gptoss.rs:425, bailing.rs:385, granite.rs:294, lfm2.rs:280, nemotron.rs:317, moe.rs:519, model35.rs:418, model4.rs:489 (gemma4.rs:144 is the same formula for its own tables).
What: `rope_cfg_step` hands out the CPU's cos/sin table only when the bits match; a drifted copy silently falls back to device trigonometry, with different output bits. granite/nemotron use `n_rot.max(2)`.
Helper: `fn theta_scale(freq_base, n_rot: usize) -> f32` in lib.rs.
Tests it allows: bit equality with `want`; n_rot 0.
Behaviour change: none
Hot path: no

### W13 Slot-state validation: one rule, per-engine copies that differ (REPEATED)
Sites: deepseek2.rs:1096-1173, dense_seq.rs:185-240, granite.rs:734, lfm2.rs:713, bailing.rs:901, gemma4.rs:595, nemotron.rs:533; whole_model.rs:174, 189 (`check_kv`, `check_slot`).
What: deepseek2 does not use `check_slot`; its no-`dkv` branch (1163) checks only the layer count, not the layer kinds. Its device branch checks `k` only; bailing checks `conv` and `s`, lfm2 `conv` only. Split engines check host-tail kinds but not their lengths.
Helper: `fn check_layers(state, expected: &[Expect{Attn{k,v}|Linear{conv,s}|Any}]) -> Result<pos>` in whole_model.rs; also the pure row split/join of `[latent | indexer key]` (deepseek2.rs:1078, 1150) with a round trip test.
Tests it allows: wrong kind at layer N refuses before any write; short v; pos over context.
Behaviour change: new refusals of malformed slots.
Hot path: no

### W14 Leading-layer budget loop in three planners (REPEATED, BURIED)
Sites: deepseek2.rs:176-213, gptoss.rs:207-236, moe.rs:283-309.
What: add layers while `used + layer(+head if last) <= budget`, error if the first does not fit. moe.rs charges the head always, the other two only with the last layer.
Helper: `fn prefix_split(base, head, budget, layers: impl Iterator<Item=u64>) -> Result<usize, u64>` in whole_model.rs.
Tests it allows: exact fit, head pushes the last layer out, first layer too big. Today only device/real-file tests.
Behaviour change: none (pass moe's head inside `base`)
Hot path: no

### W15 indexer_pool_chunk block arithmetic (BURIED)
Sites: lib.rs:2856-2910.
What: which blocks cells `pos0+1..=pos0+n` complete (`b0`, `nb`, `first`, `last_end`) and the range checks sit between two launches.
Helper: `fn completed_blocks(pos0, n, ratio) -> Result<Option<(b0, nb)>>`.
Tests it allows: n=1 on and off a boundary, ratio larger than the chunk, i32::MAX end. Today only indexer_pool_chunk_hip.rs (device).
Behaviour change: none
Hot path: yes

### W16 QSA budget split (BURIED)
Sites: lib.rs:2983-3025 (`qsa_select`), batch.rs:988 `qsa_select_rows` (checks `cells0 > width` only; the per-row tail rule lives in C), strata-reference/src/qsa.rs:30-33 (the oracle's form).
What: `tail, n_blocks, budget, whole, rest` and their refusals are only reachable with a device.
Helper: `fn qsa_budget(n_cells, ratio, width) -> Result<Budget>` in strata-hip (not shared with the reference; test it against `selection`); the rows form can loop it for an early, named refusal.
Tests it allows: width below the tail, width = n_cells-1, ratio 1.
Behaviour change: none (the rows form would refuse in Rust what C refuses now)
Hot path: yes

### W17 "Last row's position fits i32" written several ways (REPEATED)
Sites: batch.rs:159 `check_last_row`, lib.rs:1112-1125 (`rope_cfg_step`, with step), lib.rs:2870 (`indexer_pool_chunk`, end <= i32::MAX), batch.rs:1172 `attention_rows_impl` (`widest`: usize overflow only).
What: same rule; attention relies on the later stride check instead.
Helper: `fn last_position(pos0, rows, step) -> Result<usize>`.
Tests it allows: rows 0 and 1, i32::MAX edge, step overflow.
Behaviour change: none in practice
Hot path: yes

### W18 PinnedFetch range, count and generation rules twice (REPEATED)
Sites: lib.rs:6883-6915 (`begin`) and lib.rs:6957-6985 (`regions`): the landing-range test, the `layer >= layers || bytes/4 > 64` test, "next generation, never 0"; `layer * n_expert` offset in `begin`, `begin_with`, `begin_routed`; lib.rs:7016-7030 (`begin_routed` shape check with its own `fits` closure equal to `f32_fits`).
What: the range, count and generation rules of a pinned fetch are copied between the two publishers and reachable only with a device.
Helper: `fn next_gen(u32) -> u32`, `fn publish_range_ok(bytes, src, landing) -> bool`, `fn routed_shape_need(n_in, n, k)`.
Tests it allows: wrap from u32::MAX to 1, odd byte counts, k > min(n,64).
Behaviour change: none
Hot path: yes (inline)

### W19 gemm_f16: fp16-input sharing state machine buried; device failures reported as Invalid (BURIED, BUG?)
Sites: gemm.rs:424-490 (share/reuse/ready), gemm.rs:443-448 (local `check`).
What: reuse/invalidate is a pure transition on `Share` under the lock. The local closure turns a HIP error code into `HipError::Invalid`, while the doc promises `HipError::Hip` and every other wrapper uses the crate's `check`.
Helper: `fn share_reuse(Option<&mut Share>, addr, vals, scratch_bytes) -> bool` and `share_converted(..)`; use `crate::check`.
Tests it allows: other input invalidates, regrow, size mismatch, failed convert leaves not-ready.
Behaviour change: error variant of a failed launch.
Hot path: yes

### W20 Int8 matrix-core eligibility and sizes three times (REPEATED)
Sites: batch.rs:523-550 (`mmq_rows_with`), gemm.rs:168-191 (`mmq128_pre_with`), gemm.rs:266-294 (`mmq_f32`: predicate and weight/y check again, written with `product`); split condition `ntok <= 16 && n_out < SPLIT_MAX_ROWS` gemm.rs:118 and 145.
What: xq size is `q8_1_rows_bytes(n_in,ntok)` in one and `ntok*(n_in/128)*144` in the other (equal). `part` is not checked against PART_BYTES (crate-internal callers ensure it).
Helper: `fn mmq_takes(kind,n_in,n_out,ntok) -> bool`, `fn mmq_need(..) -> (w, xq, y)`, `fn splits_k(ntok, n_out) -> bool`.
Tests it allows: n_in%128, n_out%64, ntok 0/16/17.
Behaviour change: none
Hot path: yes

### W22 Attention kernel choice and head/rope/top-k argument rules (BURIED, REPEATED)
Sites: batch.rs:1227-1238 (packed_ok/min_cells), lib.rs:3590-3595 (second min_cells rule); head size: `hd > 256` in batch.rs:819, 1036, lib.rs:2492, 2535, `> 256 && packed` in lib.rs:3543, none in `attention_rows_impl`, `<= 512` in lib.rs:5503 (its doc says 256 and "no packed cache"; neither is enforced); `qk_norm_rope` doc promises an odd-rotate refusal that only C makes; whole_model.rs:115 `check_head` is re-written inline in bailing.rs:219 and lfm2.rs:183; top-k 1..=64 and k<=n in `router`, `router_rows`, `begin_routed`.
What: the split-attention crossover is decided in two places, and the head-size, top-k and rotate-length rules differ between sibling wrappers and their docs.
Helper: `fn attn_min_cells(bonsai, rows, packed) -> (packed_ok, min_cells)`, `fn check_top_k(k, n)`, use `check_head` in lfm2.
Tests it allows: the crossover table (1536/3072/128/384); k 0, 64, 65, n+1.
Behaviour change: none; fix the two doc comments.
Hot path: yes

### W23 logits_topk readback decode (BURIED)
Sites: lib.rs:5711-5750.
What: turning `2+2k` i32 words into `LogitsTop` (count clamp, first-bad sentinel, bit-cast values) is pure and sits after a sync and unsafe read.
Helper: `fn decode_topk(words: &[i32], k) -> Result<Vec<(f32,u32)>, usize /* first bad id */>`.
Tests it allows: count 0, count > k, sentinel i32::MAX, negative bit patterns.
Behaviour change: none
Hot path: yes

### W24 hc_sum_inject can overflow after its saturating multiply (BUG?, small)
Sites: batch.rs:2367-2368.
What: `he = h.saturating_mul(e)` then `he * 2`: `hc_sum_inject(.., e = usize::MAX, h = 2, ..)` panics in a debug build instead of returning `Invalid` (release wraps and is refused).
Helper: `he.saturating_mul(2)` or a `hc_shapes(e, h, n_out)` with W4.
Tests it allows: huge e returns Invalid.
Behaviour change: none otherwise
Hot path: yes
