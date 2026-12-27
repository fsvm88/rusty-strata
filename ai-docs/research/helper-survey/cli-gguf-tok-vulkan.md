# rest survey: strata-cli, strata-config, strata-gguf, strata-tok, strata-template, strata-vulkan, xtask

All 171 ledger functions read. Paths are under `crates/` unless they start with `xtask/`. Nothing was run; every bug below is from reading.

### R01 strata_stop signals a busy server when /unload answers 409 without force   (BUG?)
Sites: strata-cli/src/mcp_server.rs:1389-1414 (run-state path); :1350-1362 (external path handles 409 as busy); strata-server/src/admin.rs:196-212 (409 model_busy)
What: the run-state path checks `busy` from an earlier probe, then only treats 401 specially. A request that starts between probe and unload gets 409, `unloaded = Some(false)`, and `runstate::stop` kills the server anyway, against the tool's "refuses while a request is running unless force=true". Trigger: request arriving in that window.
Second bug, same function (:1371-1415): the pre-check loop tests only the refused key, not `busy`; with server A idle and B busy, A is unloaded and stopped, then the call returns an error about B and never says A was stopped. Decide for all servers before stopping any.
Helper: `fn stop_allowed(&[Probed], force) -> Result<(), Refusal>` for the whole list, then `fn unload_outcome(status: u16, body: Option<&Value>, force: bool) -> Result<bool, Refusal>` in mcp_server.rs, used by both paths.
Tests it allows: (409,false) refuses; (409,true) proceeds; idle+busy stops nothing; 401; 200 without "unloaded".
Behaviour change: refuses on 409 without force.
Hot path: no

### R02 `strata bench --url` silently ignores --cpu-set and --vram-budget-mib   (BUG?)
Sites: strata-cli/src/cmd/bench.rs:304-325 (refused list), fields at :37 and :51
What: the list of in-process-only options has 10 of the 12; `--url X --cpu-set ccd` or `--vram-budget-mib 4000` runs and the option has no effect.
Helper: `fn in_process_only_given(a: &BenchArgs) -> Vec<&'static str>` in cmd/bench.rs.
Tests it allows: one case per option; none given.
Behaviour change: two more options refused with --url.
Hot path: no

### R03 MCP connect_info prints its own app configs, and they disagree with `strata connect`   (BUG?)
Sites: strata-cli/src/mcp_server.rs:1582-1643; strata-cli/src/connect.rs:158-231
What: the MCP Codex TOML has no `env_key` even when a key is required, so a pasted config sends no key (401); connect.rs adds `env_key = "STRATA_API_KEY"`. It also lacks `show_raw_agent_reasoning`/`stream_idle_timeout_ms`, and the OpenCode JSON has only `limit.context` while connect.rs says OpenCode needs `limit.input`/`output`.
Helper: use the existing `connect::render(app, &Target{url, key: placeholder, model, context}, true)` for claude-code, codex, opencode.
Tests it allows: for key/no-key, MCP examples equal render() output; codex has env_key iff key.
Behaviour change: example text in the tool reply.
Hot path: no

### R04 URL bench: the "server counted a median of N tokens" note includes unattributed reps as 0   (BUG?)
Sites: strata-cli/src/bench_url.rs:169-176; zeros created at :563-574
What: reps that are Contended/NoRecord carry prompt_tokens=0. With 2 of 3 contended the note reads "median of 0".
Helper: `fn median_counted(reps: &[UrlRep]) -> Option<usize>` (Attribution::Ours only) in bench_url.rs.
Tests it allows: mixed attribution; none attributed (no note).
Behaviour change: note value, or note omitted.
Hot path: no

### R05 `strata tune` printed config lines are a second copy of config_edits and disagree   (BUG?)
Sites: strata-cli/src/tune.rs:645-685 (render_human) vs :390-413 (config_edits), :235-237 (bench_args)
What: for an unpinned candidate `--write` writes `model.cpu_set = "none"` (what was measured), but the "put these lines in your config yourself" text and the recommended command omit it. `cpuset::apply(None, Some(t))` then pins to the first domain when the machine has several and t <= its core count, and an existing `model.cpu_set = "ccd"` in the config stays. Triggers: `tune --threads N` with such an N, or a config that already pins (the default unpinned layouts use more threads than one domain and stay unpinned). prefill is also printed raw ("007" is invalid TOML) while config_edits parses it. A test `the_printed_config_lines_are_accepted_by_the_config_parser` exists; it does not compare them with the edits.
Helper: render the "config:" lines from `config_edits(c, asked)`; `fn edit_line(&Edit) -> String`.
Tests it allows: cpu_set None; rendered lines parse as TOML and equal the applied edits.
Behaviour change: output gains the cpu_set line / `--cpu-set none`.
Hot path: no

### R06 A malformed --sha256 downloads the whole model and then deletes it   (BUG?)
Sites: strata-cli/src/download.rs:415-425; cmd/models.rs:132 (no check); strata-cli/src/catalog.rs:91-95 (catalog entries are checked)
What: `models pull URL --sha256 <truncated or with "sha256:" prefix>` transfers everything, fails the compare and removes the partial file.
Helper: `fn is_sha256_hex(&str) -> bool` (catalog.rs), used at the top of `pull` on the trimmed value.
Tests it allows: 63/65 chars, prefix, surrounding space, upper case.
Behaviour change: refused before any request.
Hot path: no

### R07 starting_jobs polls each child twice and can lose a failed start   (BUG?)
Sites: strata-cli/src/mcp_server.rs:699-727; consumer :1256-1276
What: the loop calls `try_wait` and `retain_mut` calls it again. A child that fails between the two is listed as live, then dropped without a `failed_starts` record; `tool_start` then finds the job missing with no failure and answers "loading" at its deadline. Narrow window.
Helper: `fn split_jobs(statuses: &[Option<ExitStatus>]) -> (live, failed, keep)` from one poll per job.
Tests it allows: running, exit 0, exit 1, signal; every job lands in exactly one list.
Behaviour change: none outside the race.
Hot path: no

### R08 actstat: report text states a filter the code does not apply; dump check and head width untested   (BUG?)
Sites: strata-cli/src/cmd/actstat.rs:787-792 (text) vs :807-810 (filter)
What: text says each pair needs at least min_samples/2 activations per half; the code needs total >= min_samples and >= 1 per half. A 63/1 split with min 64 is counted.
Helper: `fn eligible(n: [u32;2], min: usize) -> bool`, and `fn held_out_kept(&ExpertStatic) -> ([f64;3],[f64;3])` for :813-838.
Tests it allows: 63/1, 32/32, 0/64.
Behaviour change: either the text or the filter (author's choice).
Hot path: no
Also (BURIED, same file): the completeness gate :353-385 sits behind the dump reader and has no test: `fn dump_problems(&[(u64,u64)], want: Option<u64>, summary: Option<&[(String,u64)]>) -> Vec<String>`; the head-width rule is written twice, :421-430 and :888-892: `fn head_width(mixout, kind, ssm_head, head_dim)`. I found no actstat tests.

### R09 advise_tensor_range checks the declared tensor size, not the mapped length   (BUG?)
Sites: strata-gguf/src/file.rs:722-779 (own checks) vs :685-703 `tensor_range` (checks against `tensor_data`, i.e. the file)
What: on a truncated file (parse does not check data bounds) a range inside the declared size but past the map reaches `unchecked_advise_range(DontNeed)`. memmap2 0.9.12 `advise` rejects only `offset > len || len > len`, not `offset+len > len`, so madvise can cover memory past the mapping from a safe API. Loaders run `check_complete` first, so I know of no reachable caller today.
Helper: reuse `tensor_range` (or a pure `absolute_range(data_start, t_off, offset, len, n, file_len) -> Result<(usize, usize)>`), which also serves the non-unix twin.
Tests it allows: truncated file + range past EOF errors; offset+len overflow; exact end.
Behaviour change: error instead of madvise on truncated files.
Hot path: no

### R10 Model-name lists: the string form is trimmed, the array form is not   (REPEATED)
Sites: strata-config/src/fields.rs:273-297
What: `"a, b"` stores trimmed names and limits the trimmed length; `[" b "]` passes `trim()` for emptiness but stores the padding and limits the untrimmed length, so the alias never equals "b".
Helper: `fn model_name(&str) -> Option<&str>` used by both arms.
Tests it allows: padded name in both forms; 128/129 bytes with padding; blank entry.
Behaviour change: array entries are trimmed (or padded ones refused).
Hot path: no

### R11 MTP catch-up row planning is only reachable on a Vulkan device   (BURIED)
Sites: strata-vulkan/src/engine/mtp.rs:572-606, 620-640 (plan and state update), 296-313 (mtp_prepare's pending-row transitions)
What: which positions to feed, from which hidden source (Prev/Pend(i)), how pend_pos0/cells/have_prev advance: index arithmetic with several edge cases. `mtp_forward` also assumes a chunk's positions are consecutive (only `chunk[0].0` is passed).
Helper: `struct PendState{pend_pos0, pend_len, cells, have_prev}` with `prepare(n,pos0)` and `plan(pos, anchor) -> Option<Vec<(usize, Option<u32>, HSrc)>>`, in engine/mtp.rs.
Tests it allows: rewind inside pending rows; non-contiguous feed; q==0; rows already in cells; anchor with nothing pending; consecutive positions invariant.
Behaviour change: none
Hot path: no (per draft round, trivial cost)

### R12 Vulkan snapshot and rewind rules written twice   (REPEATED)
Sites: strata-vulkan/src/engine.rs:1449 and :1993 (`t <= SNAP_ROWS+1 ? t-1 : 0`); :1332-1337 (rewind condition); delta hist/state byte sizes at :774-780, :963-970, :1340-1341
What: run_chunk records how many rewind points exist and record() decides how many to write; they must agree. Delta-state sizes are computed three times. Related: install_state (:1172-1225) validates each layer while uploading, so a bad later layer leaves earlier ones overwritten with `pos` unchanged.
Helper: `fn snap_rows(t) -> usize`, `fn delta_bytes(&LinearHp) -> (u64, u64)`, `fn rewind_target(base, saved, mark, pos, rows) -> Option<usize>`, `fn check_state(shape, &SeqState)` run before any upload.
Tests it allows: t=1, SNAP_ROWS+1, SNAP_ROWS+2; rewind to base/beyond; state with a wrong last layer.
Behaviour change: none (check_state: no partial install on error)
Hot path: no

### R13 Atomic file replace written three times with different durability   (REPEATED)
Sites: strata-cli/src/connect.rs:323-338 (no sync_all); strata-cli/src/presets.rs:121-139 (file sync, no directory sync); strata-cli/src/tune.rs:535-561 (both)
What: a crash after `connect --write` can leave an empty app config. `strata_engine::expert_plan::write_atomic` (:321) exists but sets no mode and syncs no directory, so it does not fit as is (these need 0600/0644/preserved mode). Not a pure helper.
Helper: `fn replace_file(path, bytes, mode) -> io::Result<()>` in strata-cli/src/fsutil.rs.
Tests it allows: mode kept, stale tmp, planted symlink, failure leaves the old file.
Behaviour change: added fsyncs.
Hot path: no

### R14 MCP and launch pick "the default running server" by different rules   (REPEATED)
Sites: strata-cli/src/mcp_server.rs:657-662 (latest started_at), :1551-1555 (first by file name), :1443-1474 (refuses if several); cmd/launch.rs:249-252 (first)
What: with two servers, strata_benchmark/start uses the newest server's model while strata_connect_info describes the lowest-sorted port.
Helper: `fn default_server(states: &[RunState]) -> Option<&RunState>` in runstate.rs.
Tests it allows: two states, ports and start times in opposite order.
Behaviour change: connect_info/show-key may pick another server.
Hot path: no

### R15 Vulkan expert sizes and padding rounding repeated; run() validates less than the engine's helper   (REPEATED)
Sites: strata-vulkan/src/experts.rs:222-223, :339-340, :395 (bytes per expert raw/packed); :295-314 `whole` vs strata-engine/src/residency.rs:205 `stack_bytes`; rpad `(rows*g) rounded to 128` at engine.rs:803, :2264, engine/mtp.rs:181, :478
What: `run` does not reject lat==0 (stack_bytes and preload do): with empty stack data AND an empty `job.x` it reaches `job.x.len() / lat` and divides by zero (a non-empty x returns None first). Not reachable with real model shapes.
Helper: `fn expert_bytes(lat, ffe) -> (usize, usize)`; make `stack_bytes` pub and call it from a pure `check_job(&Experts) -> bool`; `fn coop_rows(n, g) -> (usize, usize)`.
Tests it allows: zero lat/ffe, id out of range, token count mismatch, overflow sizes.
Behaviour change: none in real use
Hot path: yes (expert run; a few integer checks)

### R16 Loopback/URL rule written three ways   (REPEATED)
Sites: strata-cli/src/catalog.rs:88; strata-cli/src/download.rs:223-232 (`is_local_host`, http.rs:23); cmd/serve.rs:283
What: catalog accepts `http://127.0.0.1.example.com/x` and rejects `http://localhost` (download then enforces the real rule, so no exposure); serve warns "without an API key" for host `::1`.
Helper: `fn download_url_ok(url) -> bool` next to is_local_host; serve uses is_local_host.
Tests it allows: prefix host, userinfo `127.0.0.1@evil`, localhost, ::1, uppercase scheme.
Behaviour change: catalog validation stricter/looser as above; one warning gone for ::1.
Hot path: no

### R17 MCP tool decisions buried behind processes and files   (BURIED)
Sites: strata-cli/src/mcp_server.rs:828-866 (status summary), :643-684 (model choice: asked/running/newest), :1443-1502 (log port and file choice)
What: three precedence chains with no unit test; strata-cli/tests/mcp_server.rs covers some cases end to end (fake server, "choose the only server"), not the mtime and several-candidate branches.
Helper: `status_summary(running, starting, failed, download, n_models) -> String`, `choose_model(&[Value], want, running, mtime: impl Fn(&str)->u64)`, `choose_log(live, launch: Option<SystemTime>, mcp: Option<SystemTime>) -> Option<Which>`.
Tests it allows: failed-only summary; equal mtimes; live server with both logs; mcp log newer.
Behaviour change: none
Hot path: no

### R18 CLI option rules inline and repeated   (REPEATED)
Sites: cmd/bench.rs:91-141 (device-only flags, context sizing); default draft length cmd/bench.rs:147-151, cmd/serve.rs:144-146, cmd/launch/plan.rs:175-179; `--output human|json` hand-written at cmd/connect.rs:46-50, cmd/doctor.rs:8-10, cmd/kld.rs:239-247 although `common::wants_json` exists; preset precedence cmd/launch.rs:176, 205-214, 248, 266 (all under strata-cli/src)
What: the device-only flag rules are covered only end to end (strata-cli/tests/bench.rs `the_device_flags_are_checked_before_any_engine_is_built`); the draft default, --output and preset precedence are copies. Related: decode rate `(produced-1)/time` has a zero-duration guard in mcp_server.rs:1772-1785 and none in cmd/generate.rs:70-74 (prints inf).
Helper: `fn check_bench(a, device) -> Result<usize /*ctx*/, String>`; `fn draft_len(given: Option<usize>, has_mtp) -> usize` in cmd/common.rs; `launch::wanted_port(arg, preset)`.
Tests it allows: CPU with each device flag; context one short; --kv-resident 0; preset overridden by flag.
Behaviour change: none (error wording for --output may unify)
Hot path: no

### R19 Two parsers for one MCP server entry   (REPEATED)
Sites: strata-config/src/import.rs:256-280 and :325-408; strata-config/src/mcp.rs:313-437
What: type checks of disabled/type/command/url/args/cwd are written twice. Differences: both command and url is a warning on import and an error in the file; import merges `mcp_servers` and `mcpServers`, the file reader uses only `mcpServers` when present. Not sure whether intended.
Helper: `fn parse_entry(name, &Map) -> Result<RawEntry, String>` in mcp.rs, each caller keeping its policy.
Tests it allows: one table run through both.
Behaviour change: none if policies stay.
Hot path: no

### R20 Harmony/tool-response EOG rule and add_bos rule written twice   (REPEATED)
Sites: strata-tok/src/tokenizer.rs:820-848 vs strata-tok/src/special.rs:181-191; add_bos: tokenizer.rs:352-364 vs special.rs:99-105
What: harmony agrees today, in two shapes (flags vs id set). add_bos differs: a non-boolean key is an error in special.rs and silently the default in from_gguf.
Helper: `fn is_harmony(has: impl Fn(&str)->bool) -> bool` in special.rs; one `fn add_bos(model, value, default) -> Result<bool>`.
Tests it allows: return+call, call+flush, call only; non-boolean add_bos.
Behaviour change: none (harmony)
Hot path: no

### R21 kld scoring rule written twice (negated) and file row codec inline   (REPEATED)
Sites: strata-cli/src/cmd/kld.rs:375 (`i < last && i >= skip`) and :408 (`i >= last || i < skip`); context sizing :263-267; row encode/decode :365-368 and :399-407
What: perplexity and KLD must score the same positions. `max_tokens + 16` is unchecked.
Helper: `fn scored(i, len, skip) -> bool`, `fn kld_context(docs_max, max_tokens) -> Option<usize>`, `row_to_le`/`le_to_row`.
Tests it allows: len 2, skip >= len, huge max_tokens.
Behaviour change: none
Hot path: no

### R22 Vulkan sizing/planning arithmetic with no host test   (BURIED)
Sites: strata-vulkan/src/engine.rs:1508-1515 (coop splits); lib.rs:757-778 (readback batches); offload.rs:151-183 (memory need); experts.rs:397-408 (scratch bytes); offload.rs:732-735 and :776-777 (batch from x.len()/cols)
What: `load_on`'s `need` counts y_dev but not x_dev/d_dev (:220-224); the 64 MiB base may be meant to cover them.
Helper: `coop_splits(nkv, rpad, total) -> (ns, split)`, `plan_readback(&[u64], stage) -> Vec<Vec<(usize,u64,u64)>>`, `offload_need(shapes, on_card) -> u64`, `batch_of(len, cols) -> Option<usize>`.
Tests it allows: 2047/2048 cells; pieces over the stage size, lengths not multiple of 16; budget one byte short.
Behaviour change: none
Hot path: yes for coop splits/batch (integer math only)

### R23 URL bench: stream line and request record parsing are inside network loops   (BURIED)
Sites: strata-cli/src/bench_url.rs:445-464 (SSE line: skip/done/error/has text); :544-574 (before_id, newest record, ms->s fields)
What: the decisions that produce every URL-bench number can only be tested with a fake server; strata-cli/tests/bench_url.rs runs one for the normal path, and I saw no case for the malformed-event branches.
Helper: `fn stream_event(line: &str) -> Result<Event /*Skip|Done|Text|Empty*/, String>`, `fn record_numbers(rec: &Value, reused_delta) -> Numbers`.
Tests it allows: "data:" without space, error event, empty delta, reasoning_content, missing fields.
Behaviour change: none
Hot path: yes-ish (per stream line; same work)

### R24 Copied parsers: xtask route-trace reading, and the shard file name   (REPEATED)
Sites: xtask/src/main.rs:249-268 and xtask/src/routecurve.rs:286-303 (same file listing); main.rs:297-327 and routecurve.rs:37-51, 76-83 (shape match, bounds, flat expert index)
What: trace-counts should call `routecurve::expand`; dims and bounds checks are copies.
Helper: `fn flat_expert(layer, expert, dims) -> Option<usize>`, `fn same_dims(prev, this) -> Result<_, String>` in routecurve.rs.
Tests it allows: mismatched files, layer/expert at the limit.
Behaviour change: none
Hot path: no
Also: the 5-digit `-NNNNN-of-NNNNN` shard name rule is identical in strata-gguf/src/set.rs:17-23 `split_name` and strata-cli/src/models.rs:34-40 `shard_of`; make `split_name` pub so `models list` and the loader cannot drift.
