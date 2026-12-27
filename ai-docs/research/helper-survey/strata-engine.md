# strata-engine findings (paths relative to crates/strata-engine/src). Nothing was run; all from reading.

### E01 deepseek32 YaRN attention factor cancels where llama.cpp does not   (BUG?)
Sites: deepseek2.rs:563-578; ai-docs/specs/S17f-deepseek2.md:20-23 (states the same rule)
What: `mscale = if yarn_log_mul != 1.0 {yarn_log_mul} else {1.0}` is always `yarn_log_mul`, so the ratio is 1. llama.cpp cancels only for `arch == DEEPSEEK2` (models/deepseek2.cpp:3-12); `deepseek32` uses the base class, `get_mscale(f,1)/get_mscale(f,mul)` (llama-model.cpp:2968). Trigger: a deepseek32 file with YaRN and `yarn_log_multiplier` not 0 and not 0.1 (mul = key/0.1). Latent: the converter value 0.1 gives ratio 1 (reference read, not run).
Helper: `fn yarn_attn_factor(is_dsa: bool, f: f32, log_mul: f32) -> f32` in deepseek2.rs.
Tests it allows: v2 vs v32 at log_mul 0, 1, 0.5; f <= 1.
Behaviour change: deepseek32 only, for those files.
Hot path: no

### E02 nemochonk multiplies hostile widths unchecked   (BUG?)
Sites: nemochonk.rs:201-209 (conv_dim, gdp_state_len), 217-263 (validate: no bound, no dim_mul), 826 (`s * s`), 837 (`h*dk*HOUSEHOLDER`), 847 (`conv_dim()*conv_kernel`); contrast model.rs:479-491 `dim_mul`/`dim_add`
What: every other loader checks these products (ADR 0040); this file has no checked multiplication. Trigger (not run): `ssm.state_size = 1<<62` with `ssm.group_count >= 2` should panic in debug and wrap in release. tests/load_golden.rs damages keys but I saw no huge-value case for it.
Helper: check the products in `NemoChonkHparams::validate` with `dim_mul`/`dim_add`.
Tests it allows: each product at overflow gives a typed `Hparam` error.
Behaviour change: typed error instead of panic/wrap.
Hot path: no

### E03 Linear-layer shape checked three ways; two check less than the load multiplies   (REPEATED)
Sites: model.rs:456-460 and 656; model4.rs:300-304 and 918; mamba2.rs:75-134
What: the two qwen `validate` blocks are near-identical and check `(conv_kernel-1)*conv_dim`, while both loads multiply `conv_kernel * conv_dim()` (`conv_dim` itself is rebuilt there with checked steps). Mamba2Shape checks `conv_dim*d_conv` explicitly.
Helper: `LinearShape::validate(&self) -> Result<(), ModelError>` in deltanet.rs, covering every product a load or `new_state` takes.
Tests it allows: kernel < 2; k*cd overflow where (k-1)*cd fits; s-state overflow.
Behaviour change: typed error for a narrow hostile window.
Hot path: no

### E04 Expert-group validation disagrees between deepseek2 and bailingmoe3   (REPEATED)
Sites: deepseek2.rs:280-299; bailingmoe3.rs:639-647; moe.rs:153-168
What: deepseek2 rejects `used >= groups` and requires the kept groups to hold >= expert_used experts; bailing allows `used == groups` and has no capacity check. With expert_count 8, group_count 4, group_used 1, used 4, the router picks from -inf-masked groups and weights them by their real probabilities. llama.cpp's shared MoE graph (llama-graph.cpp:2494-2522) masks the same way, so the router matches it; only the two validators differ.
Helper: `check_expert_groups(n_expert, groups, kept, used)` in model_support.rs.
Tests it allows: capacity just below/at `used`; kept 0; non-divisible.
Behaviour change: bailing would refuse such files (a decision; llama.cpp appears to accept them).
Hot path: no

### E19 Truncated trace files read as complete   (BUG?)
Sites: actdump.rs:341-375 (`for_each_route`), 376-422 (`for_each_act`); routetrace.rs:308-358 (`read`)
What: both actdump readers document an error for a truncated record, but `UnexpectedEof` on the fixed-size read returns `Ok(())`: a route.bin cut mid-record, or an acts.bin cut inside the 16-byte header, is silently accepted, while a cut act body is an error. (`routetrace::read` drops the tail on purpose and says so.) `for_each_act` also allocates `len * 2` (u32 len, up to 8 GiB) from the unchecked header.
Helper: `parse_act_head(&[u8;16]) -> Result<(ActRec, len), String>`, `parse_route_rec(&[u8], used)`, and an `fn record_end(got, want) -> End|Truncated` rule.
Tests it allows: cut at every offset; unknown kind; huge len; NO_EXPERT.
Behaviour change: partial records become errors (or the doc is corrected).
Hot path: no

### E05 nemochonk re-writes the expert weighted sum and work list   (REPEATED)
Sites: moe.rs:193-224 (`routed_sum_grouped`, the same grouping as per-expert Vecs); nemochonk.rs:1565-1579 and 1608-1622 (copies of moe.rs:228-242 `combine_slots`; same loop again moe.rs:637-648); work list nemochonk.rs:622-633 vs 1524-1530; device-skip index 627-631 (running item number) vs 1547 (`t * n_expert_used + slot`)
What: of the moe helpers the brief names, only `combine_slots` exists at HEAD (no `group_by_expert`/`gather_rows`/`scatter_rows` in moe.rs); it is private and unused here (`Route` is the same tuple type as `picks`). Grouping by expert has three forms. The two skip-index rules agree when there is one token or every `sel` has `n_expert_used` entries; `with_experts_device` (677-681) numbers items over the real `sel` lengths.
Helper: make `combine_slots` pub(crate); `expert_work(picks) -> Vec<(ex, token, slot)>` in moe.rs, used by both; leave skip filtering and the two dispatch bodies where they are (timing-sensitive).
Tests it allows: unequal `sel` lengths; grouping order; slot-0 assign.
Behaviour change: none
Hot path: yes (same code; measure, the token path is timing-sensitive)

### E06 Draft-commit bookkeeping written four times in the speculative loop   (REPEATED)
Sites: speculate.rs:449-463 (`accept_token`), 645-653, 709-714, 830-836; sample timing 632-639, 794-799, 822-826, missing at 706
What: only the Prob path uses `accept_token`. The overlapped path calls `drafter.observe` unguarded (fine, it implies drafting) and, unlike the other three picks, never reports its `sample_token` time to `d.note_sample`/`timing.sample`, so the sample phase is under-counted there.
Helper: none new; use the existing `accept_token` at all four (the timing gap is a plain disagreement to fix in place).
Tests it allows: history/produced/observe order; one `note_sample` per sampled pick (rejected picks too) with a mock Decoder.
Behaviour change: overlapped path now reports sampling time.
Hot path: yes (trivial)

### E07 Session restore: per-layer shape check in 8 places   (REPEATED)
Sites: slotfile.rs:469-489 (check_shape), 492-520 (check_layers), 844-866 (into_seq), 903-937, 944-984, 1001-1049, 1055-1101, 1116-1155 (the into_* methods)
What: layer count, per-kind size predicate, "position and prompt length differ". They differ: attention-only `v.is_empty()` vs `v.len()==k.len()`; `index.dim == 0` vs `index.dim==0 || cells()==pos`. nemochonk also has its own raw-only indexer-key predicate (`RAW_ONLY_RATIO`), and nemotron_h an `is_attention(i)` empty-layer rule. The differences look intended but are only reachable through a whole model.
Helper: pure `check_restored(layers, &[LayerExpect], pos, prompt_len)` in slotfile.rs.
Tests it allows: wrong kind, short v, non-empty v on a latent layer, pos != prompt, extra layer.
Behaviour change: none
Hot path: no

### E08 N-gram row hash implemented twice; its context cut is untested   (REPEATED)
Sites: model4.rs:1777-1829 (hash 1794-1800); deepseek41.rs:1091-1126 (hash 1117-1122)
What: same rolling xor-of-products, mod prime, plus offset. Context rules differ (qwen4 stops at eos / negative; dsv4.1 pads), and each is reachable only through a model.
Helper: `ngram_row_ids(ctx: &[u64], mults, sizes, offsets, per_ngram) -> Vec<usize>` and `ple_context(prev, token, eos, n)`.
Tests it allows: wrapping multiply; eos inside the window; history shorter than n-1.
Behaviour change: none
Hot path: yes (once per token)

### E09 Lightning-indexer score and weight scale in four engines   (REPEATED)
Sites: deepseek2.rs:828, 853-866; deepseek4.rs:1071-1086; deepseek41.rs:1314-1360; nemochonk.rs:1316, 1395-1416
What: `ws = 1/sqrt(dim*heads)`, score = sum over heads of `max(dot,0)*w`, then "all rows if n <= top_k else best k". Selection differs on purpose (`partial_sort_top_k` vs `best_cells`); leave that.
Helper: `indexer_scale(dim, heads)`, `indexer_score(q: &[f32], w: &[f32], key: &[f32], dot) -> f32` in attention.rs. Keep it `#[inline]`.
Tests it allows: all-negative dots score 0; one head; NaN.
Behaviour change: none (check bit identity: deepseek2's dot is inline)
Hot path: yes

### E10 Token check hand-written in eight loaders plus the macro   (REPEATED)
Sites: deepseek2.rs:1144, deepseek4.rs:1365, deepseek41.rs:1823, gptoss.rs:721, moe_lm.rs:853, model.rs:854, model4.rs:1583, nemochonk.rs:1808; existing model_support.rs:244
What: empty / out-of-vocabulary rejection, currently all alike.
Helper: `check_tokens(tokens: &[u32], n_vocab) -> Result<(), ModelError>` in model_support.rs; the macro calls it.
Tests it allows: empty; n_vocab-1; n_vocab.
Behaviour change: none
Hot path: no

### E11 deepseek41 two-level candidate block selection is inline in attention   (BURIED)
Sites: deepseek41.rs:1326-1356 (inside attend_core)
What: block maxima, `+1e30` for the block of the newest visible row, top-k blocks, then masking rows of dropped blocks at later layers.
Helper: `candidate_blocks(scores, block_size, keep) -> Vec<usize>`, `mask_outside(scores, &sel, block_size)`.
Tests it allows: partial last block; newest block with the worst scores; keep > blocks; n_visible 0.
Behaviour change: none
Hot path: yes

### E12 deepseek4 compression window mapping is inline   (BURIED)
Sites: deepseek4.rs:931-985
What: which (position, channel range) feeds each pooled row: previous window's first `width` channels when coff == 2 (none before the sequence start), then the current window; plus the 2*ratio ring bound.
Helper: `compress_window(start, ratio, coff, width) -> Vec<(Option<usize>, Range<usize>)>`.
Tests it allows: first block (start 0); ratio boundary; coff 1 vs 2.
Behaviour change: none
Hot path: no (once per block)

### E13 Hparam checks not using the existing helpers   (REPEATED)
Sites: expert_used <= count: model.rs:419, model4.rs:275, gptoss.rs:147, deepseek2.rs:277, deepseek4.rs:258, deepseek41.rs:323; head_kv: model.rs:416, model4.rs:272, gptoss.rs:144; eps/rope base: model.rs:467, model4.rs:370, gptoss.rs:173, deepseek2.rs:359, deepseek4.rs:316, deepseek41.rs:398, bailingmoe3.rs:685, gemma4.rs:627; twin helpers moe_lm.rs:308/316/343 vs model_support.rs:39/47/77
What: the same three rules in two helper sets and many inline copies. `check_head_kv` accepts `n_head_kv == 0`, `check_gqa` and the inline forms reject it; model.rs:387, model4.rs:239 and gptoss.rs:133 already list head_count_kv in their zero check, which must stay.
Helper: the model_support ones; delete the moe_lm twins.
Tests it allows: already exist (model_support.rs:300-322).
Behaviour change: error texts only
Hot path: no

### E14 QSA cell budget `top_k + ratio - 1` in three forms; dense limit buried   (REPEATED)
Sites: model4.rs:343-358 (checked_add), 997-1006 (plain +/-), qsa.rs:34-36 (saturating); context check model4.rs:1270 and 1589
What: one rule, three overflow treatments (safe today because validate runs first). The dense-limit fold is only reachable through `load_with`.
Helper: `qsa::budget(top_k, ratio)`; `dense_limit(ratios, has_index, top_k) -> usize`; `check_context(pos, n, limit)`.
Tests it allows: no sparse layer = usize::MAX; mixed ratios; pos+n == limit.
Behaviour change: none
Hot path: no

### E15 Saved indexer-key consistency rule written twice   (REPEATED)
Sites: slotfile.rs:387-396 and 429-438
What: identical rule for the two layer tags.
Helper: `index_consistent(dim, ratio, raw_len, pooled_len) -> bool` in slotfile.rs.
Tests it allows: dim 0 with data; partial row; pooled off by one block; ratio 0.
Behaviour change: none
Hot path: no

### E16 N-gram history window kept in three places   (REPEATED)
Sites: model4.rs:1479-1486, 1607-1616; deepseek41.rs:1613-1624
What: push then drop the oldest beyond n-1 (two use `remove(0)` once, one drains). `into_qwen4` restore relies on the same length rule.
Helper: `push_window(hist, tok, keep)`.
Tests it allows: keep 0; over-long history.
Behaviour change: none
Hot path: no

### E17 Full-attention interval rule in two CPU loaders and HIP   (REPEATED)
Sites: model.rs:648, model4.rs:158, crates/strata-hip/src/model35.rs:91 (inverse)
What: same rule, HIP spells the complement.
Helper: `is_recurrent_layer(il, interval) -> bool` in deltanet.rs, pub.
Tests it allows: interval 1; layer interval-1.
Behaviour change: none
Hot path: no

### E18 PLE / Engram table size check   (REPEATED)
Sites: model4.rs:855-874; deepseek41.rs:916-933
What: `rows needed = max(offset + size)` then shape check; qwen4 takes the first n_heads and requires rank 2, dsv4.1 takes all and reads rows loosely.
Helper: `table_rows_needed(offsets, sizes) -> Option<u64>` (checked) in model_support.rs.
Tests it allows: overflow; unequal lengths.
Behaviour change: none
Hot path: no

### E20 residency: the two profile paths repeat the stack checks   (REPEATED)
Sites: residency.rs:249 vs 313 (up/down mismatch), 257 vs 320 (expert range)
What: same checks before and after building uploads; messages differ by "upload" vs "block".
Helper: `check_expert_pair(up, down, expert) -> Result<(), &str>` in residency.rs.
Tests it allows: n mismatch; expert == n.
Behaviour change: none
Hot path: no

### E21 Tied-output fallback and bias add copied   (REPEATED)
Sites: deepseek2.rs:661, model4.rs:848 (copies of moe_lm.rs:475 `tied_output`); gptoss.rs:788, blocks.rs:981 (copies of moe_lm.rs:280 `add_bias`)
What: existing helpers not used; gptoss's `add_opt` adds one row only, the others per row.
Helper: the moe_lm ones (add_bias taking `Option<&[f32]>`).
Tests it allows: multi-row bias.
Behaviour change: none
Hot path: yes (bias, inlined)

### E22 RoPE scaling defaults written twice; bounds worded differently   (REPEATED)
Sites: rope.rs:67-72, 115-119, 203-209; strata-reference/src/rope.rs:211-216
What: the YaRN auto ext factor (1 else 0) is written in read_rope_scaling and in resolve. `check` accepts orig_ctx in (0,1) ("above 0") that `validate` then refuses. A negative file `yarn_ext_factor` is refused although a negative flag means auto (not sure any file has one).
Helper: `auto_ext_factor(kind) -> f64`.
Tests it allows: orig_ctx 0.5; negative ext from file and flag.
Behaviour change: none for the helper
Hot path: no
