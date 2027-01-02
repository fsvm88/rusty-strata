# S27 - `nemochonk`: routing trace, CPU engine with a Vulkan matvec offload and expert store

The CPU engine runs the model; with `--device vulkan` (or `auto`) the dense matrices and a store of routed experts are on the
card ([ADR 0058](../decisions/0058-nemochonk-on-hip.md) "Interim stage I1"). The file name keeps the retired backend's name
because code cites these ids. A whole-model device graph (ADR 0058 D11 N1-N7) is the
last sections: opt-in (R045), not the default, and its whole-model form has run on the real file with the CPU's bits, at about half the offload's speed ([design](../research/nemochonk-device-graph.md)). Every figure here is marked measured or estimated.

## N0 - routing trace and the hit-rate curve (CPU engine)

Why first: the expert cache holds about 16-20% of the 14,336 routed experts (ADR 0058 D1, an estimate). How much of the Qwen4 cache
machinery (per-expert placement, learned profile, adaptive swaps) is worth porting depends on how skewed the real routing is. The CPU engine
answers that with no device code.

- **S27-R001 Trace hook.** `STRATA_ROUTE_TRACE=DIR` (and `STRATA_ROUTE_TRACE_MAX_GIB`, default 200) makes the CPU `NemoChonk` engine append
  every router decision to the ADR 0044 trace format (`strata_engine::routetrace`): header `n_layer` = the block count (40), `used` = 10,
  `n_expert` = 512; a token record per token fed, then one layer record per MoE block (block index as the layer id) with the ten expert ids
  and their final weights. Dense and attention-only blocks write nothing. It never fails a request (the ADR 0044 rules: an I/O error or the
  cap stops the trace and logs one line). It is off unless the variable is set.
- **S27-R002 No effect on the result.** Logits with the trace on are bit-identical to logits with it off, for every token (test).
- **S27-R003 Counts.** `cargo run -p xtask -- trace-counts DIR OUT.counts` (exists, ADR 0044) sums the trace into the route-counts file that seeds an expert placement; it must accept this trace unchanged (40 x 512, ids below 512).
- **S27-R004 The hit-rate curve.** `cargo run -p xtask -- route-curve <trace files or dirs...> [--sizes N,N,...] [--every 32] [--decay F]`
  prints, for each cache size (in experts, with the GiB at the model's expert size), the fraction of routed expert reads that hit a cache of
  that size, for five placements:
  1. **uniform**: `size / total experts`, the no-skew baseline;
  2. **static, held out**: the global top-`size` experts by counts over the training sequences (the first half of the sequences, by `seq`),
     evaluated on the held-out second half; the figure to believe;
  3. **static, in sample**: the same ranking evaluated on the sequences it was built from; an upper bound, not a result;
  4. **adaptive**: a cache that every `--every` tokens re-ranks by exponentially decayed counts (`--decay` per period) and takes the top
     `size`, evaluated online over all sequences in order; **optimistic** (unlimited swaps per period; the real swap rule moves fewer);
  5. **built**: the policy of S27-R018 itself (`strata_engine::residency::Residency`), replayed over all sequences in order from an empty
     store, one token a call, with its admissions and uploaded MiB per token. A hit was already resident; the read that causes an admission
     is not a hit (the engine runs both on the device, so its held share is hits plus admissions). Compare it with the adaptive column, not
     with the held-out one. It does not model the 32-token prompt chunks of S27-R016, and it is wrong for traces written in chunks, whose layer records all join the chunk's last token; `nemochonk` traces have one token a call.
  Unit-tested on synthetic traces: the built column must equal what `ExpertStore::admit` does on the same tokens; a skewed distribution
  must beat uniform on the held-out column; a uniform-random trace must stay within
  a stated tolerance of the uniform baseline on it; the adaptive column must follow a distribution that changes between sequences where the
  static one does not.
  The model's expert total is (blocks that appear in the trace) x `n_expert`: dense and attention-only blocks have no experts and must
  not dilute the uniform baseline, nor take a slot in a ranking: ids are numbered over the routing blocks of all files, prompt rows
  included, so the curve does not depend on the block numbers (test).
  **Decode only:** `--prompt-lens N,N,...` gives the prompt length of each sequence, in trace order; rows at `pos < N` are dropped, so the
  curve covers generated tokens alone (the gate is about decode). The count must equal the number of sequences, else the tool refuses.
- S27-R005 (informative) **What the numbers can and cannot say.** The curve is over the corpora named in ADR 0058; it measures the model's routing on that text, not the user's traffic, and it is computed with equal-size experts (every expert is
  3,342,336 bytes in this file). It does not include the host tier, the CPU pool's cost, or PCIe. This rule has no automated test: it
  constrains how the measured numbers are interpreted, not executable behaviour.

## I1 - dense matrices on the device (Vulkan matvec offload)

The CPU engine runs unchanged and the device computes the products of the dense matrices through
`strata_engine::offload::MatvecOffload` (ADR 0025).

- **S27-R006 Tensor set.** `nemochonk::dense_tensors` lists every `Q8_0` matrix the engine multiplies by (all blocks that run, plus
  `output.weight`): no expert stack (`*_exps`), no `token_embd.weight`, no vector or `F32` tensor, and not `ffn_latent_down` (it
  belongs to the experts' task, which runs beside the mixer's device work).
- S27-R007 (retired, ADR 0061; see R008) HIP matrix offload.
- **S27-R008 Vulkan.** `VkOffload` holds the whole set, or refuses with the bytes needed against the budget, and its products are
  the CPU's bits: logits with the offload registered equal logits without it at every position. The shader keeps the CPU's order
  (eight lane accumulators per row, one fused multiply-add per block, the fixed horizontal sum). Several activations are taken
  four at a time, each with accumulators of its own, from one read of the weights (`matvec_q8_0_exact4`); the first `n % 4` of
  them, and a token alone, go through the shader for one activation (`matvec_q8_0_exact`). Checked against the scalar CPU kernel
  for 1 to 32 activations, in groups and in FFNs (`strata-testkit/src/dense_chunks.rs`).
- **S27-R009 Selection.** `--device vulkan` on a `nemochonk` file (unless `STRATA_NEMOCHONK_GRAPH=1`, R045) serves the CPU engine with the offload attached: slots,
  prompt cache and lifecycle are the CPU path's; unloading frees the device memory. A device that cannot load refuses the request;
  it does not silently serve on the CPU (`auto` does, and says so: R011). Nor does a file without one `Q8_0` matrix of R006: the
  refusal names the kinds it has. (A file with only some in `Q8_0` is served with those; the load log gives their number.) The
  load log names the device, "matvec offload", the matrices and the bound of the expert store, or "no expert store" when one was
  asked for and there is none. `/health` has `device` (`cpu`, `vulkan`; null while unloaded) and `offload` (`"matvec"`; null
  while unloaded and without one), and `strata:model_info` ends with `mode="matvec"` when there is an offload. Untested: a file
  with only some `Q8_0` matrices.
- **S27-R010 Visibility and failures.**
  - A device call that fails (upload, recording, launch, read-back; dense or expert) is computed by the CPU with the same bits and
    counted once, whatever it carried. The first one since the load is logged, the later ones are only counted.
  - After a failed call the device is waited for before a buffer is used again. A failed expert call also empties the store: no
    slot is trusted after an error. The next calls fill it again, so a card on which every launch fails also uploads on every call
    (its cost is not measured).
  - When that wait fails too, it is not known what the device still reads or writes (a lost Vulkan device runs nothing more and
    counts as waited for). The store is then neither used nor freed until the model is loaded again: state `failed`, one warning,
    the experts on the CPU. The guard does not count its memory as given back. Seen only with injected errors.
  - The store has its own logical device and waits for its uploads, so a dense failure leaves it alone.
  - A store that cannot be allocated is one warning and no failed call; it stays off until the model is loaded again. One that only
    finds no room beside the reserve can come back with the guard of S27-R025, and so can one of a size that nobody gave (R018)
    whose allocation finds no memory. What such a store does not find is an info line, not a warning.
  - A panic inside an expert call leaves the store unused until R025 drops it: that empties and frees it like any other.
  - `MatvecOffload::stats` reads relaxed counters and never waits for a running call. `/metrics` has them as `strata:offload_*`
    (S23-R017), read at the scrape, from zero again after a reload.
- **S27-R011 `auto`** puts `nemochonk` on Vulkan when it loads it, else on the CPU. An explicit `--device vulkan` keeps refusing
  with its reason (R009).
  - *When.* At each load of the model, after one run of `lifecycle.before_load`. A model that is unloaded and loaded again can so
    end on another backend.
  - *Ruled out before the load.* A backend that is not in the build, and an option that the offload does not have
    (`device.kv_resident`, `device.expert_adapt_every`, `--mtp`, and where there is no store (R018) also
    `device.vram_governor = true` or a profile option of R027): `auto` does not refuse the launch for it, the backend is skipped
    with that reason. (`--mtp` then fails on the CPU engine, as on every device: it is for `qwen4exp`.)
  - *Log.* One info line for each skipped backend, `device auto: skipped NAME: REASON`, at every load; when none loads, one warning
    that the CPU engine serves. Only a device that cannot load is skipped: a broken file or a failing `before_load` fails the load.
  - *The CPU fallback lasts* until the model is loaded again; nothing looks at the card meanwhile. *A device failure after the
    load* does not change the backend either: those products are the CPU's, with the same bits (R010).
  - *What is reported* is what serves: `device`, `offload` and `expert_store` in `/health`, `strata:model_info`, the `model loaded`
    line, `engine` in `strata bench` and in each candidate of `strata tune`. The guard of R025 is that of the backend that serves;
    on the CPU there is none, but the sampler thread runs when a backend could bring one.
  - *What a failed attempt leaves on the card.* All buffers are freed. Vulkan reads the free memory at its own attempt, for the
    matrices and again for the store (a driver without `VK_EXT_memory_budget` gives no figure: the reserve is then not checked,
    only `device.vram_budget_mib` and `device.expert_cache_mib` bound what goes on the card, and a size that nobody gave is no
    store, R018).
  - *Threads* are fixed before the load, so before it is known what serves: with a backend to try they are those of R015, also when
    the CPU ends up serving. A CPU fallback was not slower for it on the 16-core machine (measured: real file,
    `strata bench --device cpu`, three alternated pairs, 12 unpinned workers against 8 pinned). Other machines: not measured.
  - `strata bench --device auto` that ends on the CPU loads the model twice (the attempt, then the engine it times); `load_s` has
    both.

- **S27-R012 Reasoning split.** This model writes its reasoning as `[THINK]...[/THINK]` (its chat template). A reply that starts with
  `[THINK]` is split into `reasoning_content` and `content` on that pair; the tag anywhere else is plain text, also in the answer behind `[/THINK]`.

**Test coverage.** Synthetic models, unless said otherwise.
- R009: `strata-server/tests/offload_reporting.rs` with a mock offload (`/health`, `/metrics`, unload, a factory that fails). That
  dropping a real offload gives the card's memory back is not checked through the server.
- R010: failures are injected in `strata-vulkan/src/offload_fault_tests.rs` (cases and places in `strata-testkit/src/faults.rs`,
  hooks only under `cfg(test)`); `strata-engine/tests/nemochonk_offload_faults.rs` does the same to the engine with a mock.
  Checked by reading only: that Vulkan waits for the queue after a failed read-back. Never seen: a real failure (a lost device, an
  allocation that fails for lack of memory).
- R011: `strata-server/tests/offload_auto.rs` with mock backends on every build and with a card; `strata-cli/tests/offload_auto.rs`
  runs `serve`, `bench` and `tune`.
- R018, R025: the decision in `strata-server/src/vram_governor.rs` (`store_guard_tests`, card and clock made up);
  `strata-server/tests/offload_guard.rs` with a mock offload and with a real card while another process takes its memory; the
  backends' fault tests drop and rebuild the store. The wait-then-free order is checked on Vulkan by reading only. The
  `_under_pressure_` tests look at the whole card's memory, so nothing else may use it beside them (`.config/nextest.toml`).
- Real file (measured by hand on Vulkan): the store drops 0.1 to 0.2 s after another process leaves less than the reserve in the
  middle of a reply, the reply has the same text, and the store comes back. Untested: a real game, a session of hours, a driver
  without a free-memory figure (other than by the decision's own test).
- The CPU makes a failed device call good with the same bits, so a reply hash does not show that the device worked.
  `scripts/real-files.sh nemochonk vulkan` also fails when `offload_failed_calls_total` is not 0 or `offload_products_total` is 0.
- A green run is proof that a device ran only under `STRATA_REQUIRE_DEVICE` (S27-R026), and only for the tests listed there.

The projections that share an activation go to the device in one submission (`matvec_group`).

## I1 performance

- **S27-R013 Bits.** No speed change may alter a logit: the offload tests, the llama.cpp oracle test and the real-file probe text stay
  as they are.
- **S27-R014 Phase profile.** `STRATA_PHASE_PROFILE=1` prints, every 64 tokens, the per-token time of each phase (`strata_engine::prof`).
  Off by default; it changes nothing else. Every speed step is measured with it and listed in ADR 0058, kept or rejected.

- **S27-R015 Threads with an offload.** When a device offloads part of the model and neither `--threads` nor `--cpu-set` (nor the
  config) says otherwise, `serve` and `bench` leave the process unpinned with three quarters of the physical cores as workers. Under
  `auto` that is so when there is a backend to try, whatever serves in the end (S27-R011).

- **S27-R016 Chunked prompts.** A prompt is taken through a block 32 tokens at a time: the recurrence and the K/V cache advance
  token by token; what does not depend on that order (matrix products, the choice of the experts, the routed experts) is taken together,
  the choice as one task a token on the CPU pool. The logits, the
  state and the replies are bit-identical to one token at a time (`strata-engine/tests/nemochonk_batch.rs`, and the real-file reply
  hash). A prompt token that is not the last gets no output head and so no logit finite check; block outputs are still checked. With
  the router trace on, tokens go one at a time.
  Where the logits of every token are wanted (`forward_batch_all`, which checks the drafts of the prompt lookup), the head too is
  one product a chunk, and each token's logits are checked (`strata-engine/tests/nemochonk_batch_head.rs`, and the device tests).
  The real file's 262,144 tokens of vocabulary make that 32 MiB of logits a full chunk; Vulkan's buffers have that size from the
  load on. On the real file, `--lookup-draft 4` on a reply that repeats a piece of code gave the text of plain decoding, 35.3
  against 31.8 tok/s (measured, one run per arm). Lookup is off by default. The batched head was not timed against one head
  product per token.

- S27-R017 (retired, ADR 0061; see R020) HIP fused FFN.

- **S27-R018 Expert store.** The device keeps routed experts in a slot store, on by default: when the size is absent it takes the
  free card memory minus the reserve, gives memory back when other programs need it, an explicit value is the upper limit and 0
  turns it off.
  - *Size.* `device.expert_cache_mib` unset: what is free when the store is allocated, less the reserve and the guard's 512 MiB
    (S27-R025). A number: at most that many MiB, its device scratch buffers included, and never more than the same room. 0: no
    store. In every case the store is no larger than the file's experts need, and with the matrices it stays within
    `device.vram_budget_mib`.
  - *Unset needs the guard and a figure.* With `device.vram_governor = false` nothing would give the memory back, so unset is then
    no store. Nor is there one without `VK_EXT_memory_budget` (nothing says what the other programs hold). One info line says so.
    A number keeps working in both cases.
  - *Unset is no complaint.* What only makes the store impossible or small (no room, a file whose experts it does not take, no
    memory when it is allocated, a card without double precision) is an info line; only an option that was set is worth a warning.
    Any other device error is a warning in both cases.
  - *What is reported.* The line of the allocation and `expert_store_size` in `/health` (R025) have the real size and whether it
    was automatic.
  - *Allocation.* The free memory is read at the load (the bound in the load log) and again at the first token, just before the
    slots are allocated (`strata_engine::residency::store_slots`). If not one expert fits, or the allocation fails (what it had
    allocated is freed), the CPU computes the experts, with the same bits (R010). Without the guard the size is fixed after that.
  - *Replacement* is least-recently-used with a frequency gate (`strata-engine/src/residency.rs`): once full, a newcomer takes the
    oldest slot only when it has been chosen clearly more often; an expert is never evicted by the launch that uses it. The counts
    are halved every 64 tokens.
  - *Running.* Held experts run on the device, for a decode token and for a prompt chunk, while the others run on the CPU pool;
    outputs are combined in the CPU engine's slot order, so logits and replies are bit-identical with the store off, partly filled
    or holding everything (checked for experts of 1 to 32 tokens, `strata-testkit/src/expert_chunks.rs`). A request that finds the
    store busy runs its experts on the CPU.
  - *Kinds.* The store takes the stacks of `strata_vulkan::EXPERT_KINDS`, `MXFP4` only, the same in every block because its slots
    have one shape. For any other file no store is made: one line at the load (a warning when a size was given) names the file's
    kinds and the supported ones, or says that the file has no routed experts.
  - Untested: the 512 MiB margin, and that 1,536 MiB stay free by default.
- **S27-R019 Expert store on Vulkan.** The store of R018 runs on a second logical Vulkan device and needs `shaderFloat64`. Both
  logical devices ask for queue 0 of the same family, so nothing says that the card runs their work side by side (a second queue
  made no measured difference). When the store cannot be made at the load (no `shaderFloat64`, or the second device or its
  pipelines fail) the model is served with its matrices on the card and without the store, with "no expert store" in the load
  line; a store that fails later does not stop the model either (S27-R010). Tested on a device opened without the feature; a card
  that lacks it was never seen, and the other two failures are not tested.
  - *Memory.* A stack is below 4 GiB. The free memory is the device-local heap's budget less its usage
    (`VK_EXT_memory_budget`), an estimate of what this process can still allocate; on RADV (Mesa 26.3.3) it was the kernel's free
    memory to the MiB (`strata-vulkan/tests/vram_accounting.rs`; other drivers not looked at). Without the extension only the
    configured caps bound the matrices and a store of a given size, and a warning at the load says that the reserve cannot be
    checked (untested).
  - *Matrices* are refused at the load when they do not fit beside the reserve. Counted are the repacked weights, the output buffer
    (where host buffers are the card's memory), an FFN's hidden values, 96 KiB for each matrix's command buffer and 64 MiB for the
    rest (measured on the real file: 4,517 MiB counted, 4,455 taken). One warning follows a load that ends below the reserve.
  - *Command buffers* take about 96 KiB each on RADV, which gives freed ones to the next recording and not back to the card. Only
    those that decode uses are kept (one a matrix, and in the store those for up to 16 experts); the others are recorded for each
    launch. Keeping them for every prompt length went 439 MiB into the reserve; recording again cost no measurable speed.
  - *Uploads.* Newcomers go through a host stage of two halves of four experts: the CPU pool repacks them (17 -> 20 bytes a block)
    straight into the mapped stage, and each half is one copy submission, waited for only when its half is needed again; every
    copy is waited for by the end of the call. A copy that fails is a failed call (R010).
  - A launch reads an expert again for each of its tokens (grouping the tokens gave under 3%, ADR 0058).
  - *Exactness.* The activation is `tanhf` rebuilt in double precision in the shader, and the `Q8_0` quantisation after it takes
    the correctly rounded quotient by an exact residual (a shader division came out one ULP off on RADV)
    (`strata-vulkan/tests/nemochonk_expert_cache_vk.rs`). The exhaustive test over all 2^32 inputs is `--ignored`; it passed with
    glibc 2.44 and RADV of Mesa 26.3.3 (denormal results may be flushed to zero), so a C library change needs that run again.
    Where a block's stored `f16` scale is 0 the quants may differ; such blocks add 0 either way. The shaders set no denormal mode;
    tested on RADV only. A weight block with the scale byte 255 adds 0, as on the CPU (S01-R028).
- **S27-R020 Fused FFN.** A dense or shared FFN whose two `Q8_0` matrices the device holds runs as one submission: `up`, the
  activation `max(tanh(x / c) * c, 0)^2` with the CPU engine's bits (R019) and its quantisation, `down`. Without `shaderFloat64`,
  or for a matrix the set does not hold, the two products stay separate submissions, with the same bits
  (`strata-vulkan/tests/nemochonk_offload.rs`, on a device opened with the feature and without).
- **S27-R021 No staging copies, completion by event.** The CPU quantises the activations straight into the card's
  memory (resizable BAR; host memory without it), on the calling thread, with the AVX2 quantiser of S11-R001; the last shader writes
  its output into host memory, and the command buffer ends by setting a Vulkan event that the host polls for up to 2 ms before it
  sleeps on the fence. A submission's fence is waited for before the next submission and before any buffer is dropped.
- **S27-R022 CPU side of the mixers.** The softmax's `expf` runs on AVX2 and FMA with the one-lane reference's bits on every `f32`
  (`strata-reference/tests/expf_simd.rs`), the attention adds four values per pass (`strata-gguf/tests/simd_parity.rs`), the GDP
  convolution runs lag by lag, and a token alone shares out its convolution channels and delta-rule heads on the side pool (S27-R024).
  Untested: splitting one convolution over several side-pool tasks needs more than 2,048 channels; the synthetic model has fewer.
- S27-R023 (retired, ADR 0061; see R008) HIP exact `Q8_0` product.
- **S27-R024 The side pool follows the thread setting.** The second pool of the mixers has half as many threads as there are
  workers (`--threads`, `model.threads` or the default), at most six, and does not exist with one worker, where its work runs on the
  calling thread. It comes on top of the workers. The defaults keep the size they had: 6 beside the 12 workers of an offload
  (S27-R015) and 4 beside the 8 of the CPU engine on the two-domain 16-core machine, 6 beside 32 unpinned ones. The `model loaded`
  log line gives `threads`, and for this model `side_threads` (0 is none); `strata bench` and `strata tune` print the workers only.
  Logits do not depend on either (synthetic models, 1 to 32 workers against the default, `strata-engine/tests/expert_threads.rs`;
  `strata-server/tests/load_log_threads.rs`). The speed at other counts than the defaults was not measured with this rule.
- **S27-R025 The reserve while serving.** When another program takes the card's memory after the store was
  allocated, the server gives the store back, between two requests or inside one, computes the routed experts on the CPU with the same
  bits, and lets the store come back when the memory is free again.
  - *Switch.* `device.vram_governor` unset or `true`: on unless `device.expert_cache_mib` is 0. `true` with 0 is
    refused, since there would be nothing to give back; the message names both keys. `false`: no guard, a store only for a given size,
    and that one is sized and kept as before this requirement.
  - *When, between requests.* A tick every 2 s while no request runs or waits (the sampler thread of S19-R158, so also on an idle
    server), and one at the start of each request, because requests one after the other leave the sampler no gap. A tick does nothing
    while a request holds the model, while the model loads and while none is loaded; a request that arrives during a tick waits for it.
  - *When, inside a request.* Before each pass of the prompt and each pass of the decoding (a token, or a token with its drafts), so
    never while the request itself uses the device. The free memory is asked for at the first of them and then at most every 2 s (0.004 ms, measured); a pass in between costs one clock reading. It is the store of the request's own weights that is looked at, also when the model was
    unloaded or loaded again meanwhile. This check only drops: it never lets a store come back, and does not count for the 30 s below.
    When another request is using the store at that moment, the drop is tried again at every following pass, without asking for the free
    memory again, until it is done or the store is gone. With a guard a prompt pass takes at most 64 tokens (the default), so
    `--prefill` above that has no effect: a longer pass could last more than the 2 s.
  - *Dropping.* Less than `device.vram_reserve_mib` free: at once. The store is one allocation, so all of it goes. The device is waited
    for (uploads in flight included), every residency is forgotten, then the memory is freed. The matrices stay on the card. A store whose
    last call panicked goes the same way and is fit for use after it came back.
  - *Coming back.* When the reserve, 512 MiB (as under *Sizing*) and a useful store have been free for 30 s (ADR 0056's dwell). Useful is
    1 GiB, or `device.expert_cache_mib` or all experts of the file when that is less: chosen, not measured. The store is then only
    allowed to take memory: it does so at the next expert call, as after a load, sized by what is free then, and starts empty. Until
    then "on" holds no memory. The 30 s are those between ticks that saw the room: a dip during a long request does not start them
    again, unless the request dropped the store for it. Every return starts a new 30 s.
  - *An allocation that finds no memory* although the figure showed room, with the size unset: the store is dropped, not failed, and the
    30 s double with each such failure in a row, up to ten minutes. One that works sets them back to 30 s.
  - *Sizing.* With the guard a store leaves the reserve and 512 MiB more free (`vram_governor::STORE_MARGIN`; chosen, not measured).
    Otherwise one that fills the card up to the reserve would be dropped by the first few MiB the desktop takes. So where the free
    memory is the limit, and not the option, the store is 512 MiB smaller than with `false`. The load does not limit it by the memory
    free then (that would outlast the pressure), so the load line shows the option less what `device.vram_budget_mib` cuts off, or says
    that the size is automatic; the line of the allocation has the real size.
  - *No room* beside the reserve when the store is to be allocated is the state "dropped". With the guard it can come back; with
    `vram_governor = false` nothing brings it back, and "dropped" stays until the model is loaded again. An allocation that
    fails, or an option too small for one expert, is "failed": off until the model is loaded again (S27-R010). With the size unset, a
    `device.vram_budget_mib` that leaves no room for one expert is "off", and an allocation without memory is "dropped" (above).
  - *Visible.* `/health` has `expert_store`: `off` (none asked for, or none possible for this file or device), `on`, `dropped` or
    `failed`; null while unloaded and without an offload. `expert_store_size` beside it is what the store holds of the card now:
    `{"experts": N, "mib": N, "automatic": bool}`, null while it holds nothing (also when it is "on" and no expert call has come yet).
    `/metrics` has `strata:offload_expert_store{state="..."}`, one series for each of the four, 1 for the present one. The log has one
    warning for a drop and one line when the store may come back.
  - *Limits.* Inside a request the memory comes back after up to 2 s and the pass that is running; a program that takes the whole reserve
    faster than that can still run out of memory. The rest of that request computes its experts on the CPU, also when the memory is
    free again soon. A client that stops reading a streamed reply halts its request once the buffers are full: until it reads on
    or goes away no pass runs, so nothing looks at the card, and the tick between requests does not act either. The matrices never go while the model is loaded. A store that came back small does not grow until it is dropped
    again or the model is reloaded. Without a free-memory figure (no `VK_EXT_memory_budget`) the guard never acts. RADV keeps the memory of the store's command buffers (1.8 MiB at most). `POST /v1/vram` does not work for this model.
  - The decision is `vram_governor::StoreGuard`, pure. It has the hysteresis and the dwell of ADR 0056 G3 and that sampler's thread, but
    not its `Governor`: that one resizes in steps, and its dwell also runs while there is too little room for a useful store.
- **S27-R026 A required device.** `STRATA_REQUIRE_DEVICE=vulkan` lists the backends whose device tests must run: without the
  device, or without what they need of it (the shaders, double precision, the memory budget), they fail and say why, where they
  otherwise print `SKIP` and pass. Unset or empty requires nothing. A name other than `vulkan` fails every such test that finds
  something missing. A backend whose cargo feature is off is never missing; one built as a stub, without its compiler, is. One
  helper, `strata-testkit/src/require.rs`.
  - *Who uses it:* the tests of this model only: `strata-vulkan` (`nemochonk_offload`, `nemochonk_expert_cache_vk`,
    `vram_accounting`, `recorder`, `offload_fault_tests`, `nemochonk_gdp_graph`, `nemochonk_block_graph`), `strata-server` (`offload_device` unit tests, `offload_guard`,
    `offload_auto`) and `strata-cli` (`offload_auto`). Files run these tests again with the card hidden to check the switch.
  - *What still prints `SKIP`:* a card with too little free memory for the test; `nemochonk_real_oracle` and `strata-tok`'s
    `nemochonk_real` skip without their files, whatever the switch says. The other device tests of the repo skip too.
  - *`scripts/ci.sh`* sets it to `vulkan`, unless the caller has set it (also to nothing), when it finds `glslc`, a Vulkan driver
    and a render node. It prints the value.

## Warm expert profile and store policy (opt-in)

- **S27-R027 Warm profile and measured policy.** The `nemochonk` matvec-offload store may learn a stable `(block, expert)`
  routing profile, using the existing Qwen4-compatible `STRP` version-1 ranking and `STRC` version-1 live-count sidecar.
  Block numbers are the GGUF block indices (including non-MoE blocks in the dimensions), not mapping addresses or process-local
  slot numbers. The profile is written from counts of actual routed uses, including prompt and decode uses, and is admitted in
  descending count order, with deterministic block/expert tie breaking, at load or on first use until the allocated store or its
  byte limit is full. Stable keys are translated to the store's address-based keys without changing the computed expert order or
  any valid-output bits. A profile is only a warm start: the store still persists between requests and adapts thereafter.
  - *What a preloaded expert counts for.* The profile's counts order the uploads; in the replacement policy a preloaded expert counts as
    chosen once at most, however large its count. An expert that a new text chooses in every token so can have a slot of a full store
    from the fourth token on: it gets one when the oldest resident is then one that the text has not chosen. The counts in the files
    are not changed by this.
  - *Loading and validation.* `device.expert_profile` names a file that is read and checked before device allocation. Bad magic,
    version, length, rank table, dimensions, duplicate/out-of-range entries, and dimensions foreign to the loaded model are
    refused with the option and path in the error, never a panic or a silent fallback. A missing/unreadable file is likewise
    named. `device.expert_profile_save` writes the ranking and its live-count sidecar atomically on unload/drop;
    `device.expert_profile_save_every` is minutes between periodic saves, with zero disabling periodic saves and requiring the
    save path. These three options must either take effect or be refused by name; none may be silently ignored. They need a store
    (S27-R018): with the size unset they work, with `device.expert_cache_mib = 0`, or with `device.vram_governor = false` and the size
    unset, they are refused. With the size unset and no store possible (no room, a file whose experts the store does not take, no figure
    of the free memory) or a warm start that fails on the device, the model loads without the warm start and one line says so; with a
    given size that stays an error. A bad or foreign profile file is an error in both cases. The explicit-device refusals and the `auto` skip and CPU fallback of R009 and R011 hold, and a bad profile is checked before a backend is tried.
  - *Acceptance of a change of default.* Build a profile on one prompt set and measure the first request after a fresh load on
    disjoint prompts against an empty store and against the policy without a profile, with at least three alternated pairs. A
    profile that does not beat today's policy beyond the measured noise must not become a default. A policy constant (halving
    period 64, margin 2) changes only for a gain beyond noise.
  - *Measured (negative).* The profile is opt-in and there is no default one: on texts of another kind than the training it saves
    2-5% of the first 256 tokens on Vulkan (code only), and with the load counted loses 0-6% (ADR 0058, "The expert kernel for a
    token alone, and the profile's counts"). Other halving periods (128, 256) and margins (0, 6) were no better than 64 and 2.
  - The rules for an unset size are tested on synthetic models only; no profile was timed with an automatic store.

## N-graph stage 1 - the gated delta mixer on the device (test-only)

Design of the whole graph: [nemochonk-device-graph.md](../research/nemochonk-device-graph.md). Only this stage has
requirements. It is not reachable from the server, the CLI or the matvec offload; their behaviour is unchanged. The kernels
are GLSL (an ADR 0061 exception: they need `shaderFloat64`, and rust-gpu's capabilities are crate-wide).

- **S27-R028 Scalar maths of the C library in shaders.** `shaders/exact.glsl` gives `expf` and `logf` with glibc's results
  (its double-precision algorithm and tables) and a correctly rounded `f32` division and square root. The match is with
  glibc's FMA builds (`__expf_fma`, `__logf_fma`), which it picks on a CPU with FMA and AVX2: another CPU or C library can
  round a few arguments otherwise. A Rust twin of the
  algorithm, reading the tables from the shader file, equals `f32::exp` and `f32::ln` (sampled by default; every `f32` with
  `--ignored`). The shader itself is compared with the CPU on a sample of bit patterns. Results or operands that are
  subnormal are outside this requirement: the shaders set no denormal mode.
- **S27-R029 GDP mixer graph.** `strata_vulkan::nemochonk::GdpGraph` runs one GDP block's mixer for 1 to 32 tokens in one
  submission: six `Q8_0` products, convolution and SiLU, L2 norm of q and k, beta and decay, the three-step delta rule, output
  gate and head norm, `Q8_0` quantisation and the output product. Output, recurrent state and convolution history have the CPU
  engine's bits, with the state carried from call to call; so has each intermediate buffer (inputs, gates, delta output,
  normed heads), which is how a failure is located.
- **S27-R030 State layout.** The device state is `LayerState::Linear`'s: `s` `[head][dv][dk]` and the raw projections of the
  last `conv_kernel - 1` tokens `[lag][q | k | v]`, both `f32`; a state moves between the CPU and the device by copying bytes.
- **S27-R031 Refusals.** `GdpGraph::new` refuses, naming the reason: a device without `shaderFloat64`, a build without shaders,
  `dk` or `dv` above 256, `h * dv` or `n_embd` not a multiple of 32, a matrix that is not `Q8_0`; `run` refuses an input that
  is not 1 to 32 rows. Tested: the matrix type, the input length and `shaderFloat64`; the width and multiple-of-32 refusals
  are untested.
- **S27-R032 Stream kernels.** The device read is `RMSNorm(sum_s w[s] stream[s]) * norm` and the write
  `stream[o] = sum_i mix[o,i] stream[i] + write[o] update`, both with the CPU engine's bits: the sum starts at `+0.0` and adds
  stream by stream, unfused; the sum of the `f32` squares is taken in `f64` element by element in order. Checked at
  `n_embd` 3072 on its own (`strata_vulkan::nemochonk::stream_probe`).
  Speed: the `f64` sum is taken in 64 lanes. Its `f32` mean is used only when both ends of a
  bracket on the lane total (`(4n + 64) 2^-53` either side) round to the same `f32`, which then is the CPU's mean
  (`mean_bracket`, `exact.glsl`). Otherwise the serial sum is taken as before (`force_serial` forces it; `strata_vulkan::nemochonk::stream_read_probe`, `tests/nemochonk_stream_read.rs`).
  The same bracket in `attn_attend` (`inv_bracket`) takes its `1/sum` from 64 lanes. A CPU mirror of the arithmetic (not the
  device) gave no wrong result: 200k sums placed next to a float rounding boundary, per bracket, with the bound's worst-case
  perturbation; with the bound removed (`b = 0`) the same test gives wrong results, so the test can fail. Random sums fall back
  about 4 times in 10^5 at n ≈ 4000 (the bracket's width over the float spacing). On the card (2027-01-02, real file): `stream_read` fell
  from 183 to 52 us a call and the server gave the same reply as the offload path. A run of the tests
  `nemochonk_stream_read`, `nemochonk_block_graph` and `nemochonk_whole` with this path is not recorded.
- **S27-R033 Dense blocks and head.** `strata_vulkan::nemochonk::BlockGraph` runs a list of GDP blocks (with a dense FFN or
  none; routed FFNs S27-R035, attention blocks S27-R037) and optionally the output head over 1 to 32 tokens in one submission. Streams, recurrent state, convolution history
  and logits have the CPU engine's bits, chunk after chunk. The head can select the top-K of the last token's logits in the
  same submission, ties to the lower id (the kernel's ties are covered by `strata-vulkan/tests/topk.rs`; the graph's test
  compares candidates on random logits, which do not tie). Served only through `NemoVk` (R041, opt-in R045).
- **S27-R034 Block graph refusals.** `BlockGraph::new` refuses, naming the reason: a device without `shaderFloat64`, a
  folded mixer matrix, for an attention block an `indexer.top_k` of 0 or above 2,048 or a cache of 0 or more than 2^20
  cells, more than 8 streams, `n_embd` above 4064, a dense or shared FFN matrix or output matrix that
  is not `Q8_0`, a router or latent matrix that is neither `Q8_0` nor `F32`, a latent width above 4064, a dense or shared FFN width that is not a multiple of 32, and what S27-R031 refuses for the mixer. A stream buffer
  that is not 1 to 32 rows of `streams x n_embd` is refused. Tested: `top_k` above 2,048, the FFN width, a mixer matrix
  that is not `Q8_0`, the stream length and `shaderFloat64`; the refusals for folded mixers, the cache size, `top_k` 0, streams, widths,
  the router and latent types and the dense, shared and output matrix types are untested.
- **S27-R035 Routed blocks, experts on the host.** `BlockGraph` also runs a GDP block with a routed FFN. The device reads
  the streams from before the mixer's update, and does the router product (`F32` in `ops::dot`'s order, or `Q8_0`), the latent
  projection, the mixer, the shared FFN, then the slot-order weighted sum (slot 0 assigns), the routed norm, the projection
  back, the sum with the shared FFN and the stream write. The host takes the router logits and the latent vectors, selects,
  and computes **every** expert with the CPU kernels. Streams and state have the CPU engine's bits. Each routed block so
  ends a submission. Expert hits on the device are S27-R036. Not built: the flag and event
  round trip that replaces the fence wait.
- **S27-R036 Routed blocks with the expert store on the graph's device.** `BlockGraph` can be given the expert store of
  S27-R019 on its own device (`add_expert_store`), as allocations of its own. `run_stored` then routes on the host from the
  device's router logits; the resident experts are computed on the card and the others with the CPU kernels, at the same
  time. Streams and state have the CPU engine's bits whatever part the store holds, and the store's counters give the items
  each side computed. Expert stacks the store does not take (not MXFP4, a latent width that is not a multiple of 32) are all
  computed on the CPU. Not built: the hits' outputs still come back through the host before the weighted sum, and each routed
  block still ends in a fence wait (no flag and event round trip).
- **S27-R037 Attention blocks.** `BlockGraph` also runs an attention block, with either kind of FFN. The keys, values and
  LayerNormed indexer keys stay on the card in `f32`, `KvCache`'s layout, in buffers of a fixed number of cells
  (`new_with_cells`; `new` takes 4,096); a run that would pass them is refused before anything is recorded. A run appends all
  its tokens' cells, then token `t` reads the cells up to its own. Streams, keys, values and indexer keys have the CPU
  engine's bits.
- **S27-R038 Indexer and selection.** Once a token sees more cells than `indexer.top_k` (decided per token), the card takes
  the LayerNorms, the query and head-weight products and one score per cell (`ops::dot`'s order, positive parts times
  weights, summed head by head), and chooses the cells `best_cells` gives: the `top_k` best, ties to the lower cell, NaN
  below every number, `-0.0` equal to `0.0`, listed in ascending order.
- **S27-R039 Exact attention.** Per head, over the chosen cells in order: `ops::dot` times `1/sqrt(head_dim)`,
  `ops::softmax` (ggml's `expf` in whole groups of eight, libm's in the tail, an `f64` sum, its reciprocal as `f32`), then
  the value rows summed unfused in cell order. **Not covered:** weights whose exponential is subnormal (a score about 87 or
  more below the head's best): the shaders set no denormal mode. `indexer.top_k` above 2,048 is refused.

## N-graph stage 5 - the whole model, opt-in (`STRATA_NEMOCHONK_GRAPH`)

- **S27-R040 Memory plan and admission.** `strata_engine::nemo_graph::graph_bytes` gives, without a device, what the graph puts on
  the card: the weights as the shaders read them (36 bytes for 32 `Q8_0` values, 4 bytes an `F32` value), the GDP states and
  histories with their rewind copy, the keys, values and indexer keys of `context` cells, and the buffers between the kernels.
  A load whose plan is above the card's room (`room_bytes_now`, above the floor) or above `device.vram_budget_mib` is refused
  with both figures before the first buffer; each buffer still goes through the allocator's admission. The expert store takes
  what is left: it is allocated at the first routed block, leaves the configured reserve (at least the floor and its slack) and
  512 MiB free, and is no larger than `device.expert_cache_mib` or what the budget leaves beside the plan (0: no store).
- **S27-R041 Whole-model sequence.** `strata_vulkan::nemochonk::NemoVk` runs tokens through every block from the token
  embedding, up to 32 at a time. It computes the logits of the last token (a step), of every token (a verify window) or of none
  (a prompt that is not over). Logits, and the state of R042, have the CPU engine's bits. The embedding lookup stays on the host.
- **S27-R042 State is the CPU engine's.** The sequence's state reads back as the CPU engine's `SeqState` (`F32` caches) and
  uploads from one, so a slot is the CPU engine's `nemochonk` slot in both directions. Refused, with the state unchanged: a
  cache of another format, a shape that is not the model's, more cells than the context.
- **S27-R043 Rewind.** A mark copies the GDP states and histories to a second set of buffers on the card and notes the cell
  count; a rollback copies them back and truncates the caches. The kept tokens of a verify window are then fed again. A rollback
  without a mark, or to a mark that a reset or an upload made stale, is refused.
- **S27-R044 Failure.** The sequence is marked failed before the first submission of a call and cleared only after the last one
  succeeded, so a device error, a host error or a panic leaves it failed (the GDP states change in place, block by block). A
  non-finite logit fails it too. Only logits are checked: the CPU engine checks every block's output, so the graph does not
  see a non-finite value in a prompt chunk until a later token's logits, and may not see it at all. While failed, feeding, reading the state, marking and rolling back are refused. Only a reset or
  a complete upload clears it. A call refused before anything ran (context full, a bad token) does not fail the sequence.
- **S27-R045 Selection.** With `STRATA_NEMOCHONK_GRAPH=1` and an explicit `--device vulkan`, a `nemochonk` file is served by
  the graph. With the variable unset (or anything but `1`), and always under `auto` and `cpu`, nothing changes: the matvec
  offload of R009 serves as before. With the graph, refused by name: `--kv` other than `f32`, `--mtp`, `--mtp-draft-vocab`,
  `device.kv_resident`, the expert profile, adaptive-tier and segment keys, and a rope scaling.
  `device.vram_governor` (default on, off with `device.expert_cache_mib = 0`) keeps R046; without it there is a store only for a
  given `device.expert_cache_mib`, as in R018. No router trace is written.
- **S27-R046 The store gives memory back.** With the governor on, the server's Vulkan guard treats the graph's expert store as
  its expert pool: inside a request and between requests a shortage of the reserve drops the whole store (the CPU then computes
  the experts, same bits), and it may be allocated again when the governor grows the pool.
