# S27 - `nemochonk` on the devices (HIP and Vulkan)

Status: **N0 done** (gate passed, numbers in ADR 0058 "N0 result"; S27-R003 checked on the real file: `trace-counts` took the 40 x 512 trace unchanged); the interim stage **I1** (matvec offload) is built; the server path is **Vulkan-only since 2026-12-29** (queue item 2: the HIP offload is retired, while the HIP crate remains until item 19); N1-N7 are listed in [ADR 0058](../decisions/0058-nemochonk-on-hip.md) D11 and
have **no requirements written yet**: they are written when each step starts (spec first), not before. Of N1-N7 nothing is built.
Honesty rule: every figure here is marked measured or estimated; the routing curve is measured on the corpora named, which are small and
not the user's real traffic.

## N0 - routing trace and the hit-rate curve (CPU engine)

Why first: the expert cache holds about 16-20% of the 14,336 routed experts (ADR 0058 D1, an estimate). How much of the Qwen4 cache
machinery (per-expert placement, learned profile, adaptive swaps) is worth porting depends on how skewed the real routing is. The CPU engine
can answer that now, with no device code.

- **S27-R001 Trace hook.** `STRATA_ROUTE_TRACE=DIR` (and `STRATA_ROUTE_TRACE_MAX_GIB`, default 200) makes the CPU `NemoChonk` engine append
  every router decision to the ADR 0044 trace format (`strata_engine::routetrace`): header `n_layer` = the block count (40), `used` = 10,
  `n_expert` = 512; a token record per token fed, then one layer record per MoE block (block index as the layer id) with the ten expert ids
  and their final weights. Dense and attention-only blocks write nothing. It never fails a request (the ADR 0044 rules: an I/O error or the
  cap stops the trace and logs one line). It is off unless the variable is set.
- **S27-R002 No effect on the result.** Logits with the trace on are bit-identical to logits with it off, for every token (test).
- **S27-R003 Counts.** `cargo run -p xtask -- trace-counts DIR OUT.counts` (exists, ADR 0044) sums the trace into the route-counts file the
  HIP engine seeds a placement from; it must accept this trace unchanged (40 x 512, ids below 512).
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
     with the held-out one. It does not model the 32-token prompt chunks of S27-R016, and it is wrong for traces written in chunks (HIP
     prompts of other models), whose layer records all join the chunk's last token; `nemochonk` traces have one token a call.
  Unit-tested on synthetic traces: the built column must equal what `ExpertStore::admit` does on the same tokens; a skewed distribution
  must beat uniform on the held-out column; a uniform-random trace must stay within
  a stated tolerance of the uniform baseline on it; the adaptive column must follow a distribution that changes between sequences where the
  static one does not.
  The model's expert total is (blocks that appear in the trace) x `n_expert`: dense and attention-only blocks have no experts and must
  not dilute the uniform baseline, nor take a slot in a ranking: ids are numbered over the routing blocks of all files, prompt rows
  included, so the curve does not depend on the block numbers (test).
  **Decode only:** `--prompt-lens N,N,...` gives the prompt length of each sequence, in trace order; rows at `pos < N` are dropped, so the
  curve covers generated tokens alone (the gate is about decode). The count must equal the number of sequences, else the tool refuses.
- S27-R005 (informative) **What the numbers can and cannot say.** The curve is over the corpora named in the ADR's status (ordered by when they are
  run); it measures the model's routing on that text, not the user's traffic, and it is computed with equal-size experts (every expert is
  3,342,336 bytes in this file). It does not include the host tier, the CPU pool's cost, or PCIe. This rule has no automated test: it
  constrains how the measured numbers are interpreted, not executable behaviour.

## I1 - dense matrices on the device (matvec offload, HIP and Vulkan)

User, 2026-12-24: "implement Nemochonk Nano on HIP and Vulkan paths, no need to make it super-fast yet, just make it work". This is an
interim stage before N1-N7 (ADR 0058 "Interim stage I1"): the CPU engine runs unchanged and a device computes the products of the dense
matrices through `strata_engine::offload::MatvecOffload` (ADR 0025). It also brings `nemochonk` to Vulkan, against ADR 0047's
Bonsai-only scope, on the same request.

- **S27-R006 Tensor set.** `nemochonk::dense_tensors` lists every `Q8_0` matrix the engine multiplies by (all blocks that run, plus
  `output.weight`): no expert stack (`*_exps`), no `token_embd.weight`, no vector or `F32` tensor, and not `ffn_latent_down` (it
  belongs to the experts' task, which runs beside the mixer's device work).
- S27-R007 (superseded by S27-R008, ADR 0061) **HIP.** `HipOffload` holds the whole set (or refuses with the bytes needed against the budget) and its products are the CPU's
  bits: logits with the offload registered equal logits without it at every position (synthetic Q8_0 model with the indexer path, and
  the real file). The test also asserts the device ran (`calls > 0`, `failed_calls == 0`).
- **S27-R008 Vulkan.** `VkOffload` with the same set and the same bit-exactness requirement as R007: the shader keeps the CPU's order
  (eight lane accumulators per row, one fused multiply-add per block, the fixed horizontal sum). Several activations are taken four
  at a time, each with accumulators of its own, from one read of the weights (`matvec_q8_0_exact4`); the first `n % 4` of them, and a
  token alone, go through the shader for one activation (`matvec_q8_0_exact`). Both backends are checked against the scalar CPU kernel
  for 1 to 32 activations, in groups and in FFNs (`strata-testkit/src/dense_chunks.rs`).
- **S27-R009 Selection.** `--device hip|vulkan` on a `nemochonk` file serves the CPU engine with the offload attached: slots, prompt
  cache and lifecycle are the CPU path's; unloading frees the device memory. A device that cannot load refuses the request; it does not
  silently serve on the CPU (`auto` does, and says so: R011). Nor does a file without one `Q8_0` matrix of R006: the refusal names the
  kinds it has. (A file with only some in `Q8_0` is served with those; the load log gives their number.) The load
  log names the device, "matvec offload", the matrices and the bound of the expert store, or "no expert store" when one was asked for and there is none.
  `/health` has `device` (`cpu`, `hip`, ...; null while unloaded) and `offload` (`"matvec"`; null while unloaded and without one), and
  `strata:model_info` ends with `mode="matvec"` when there is an offload.
  **Coverage (2026-12-31; HIP wording above is historical):** `--device vulkan` on a `nemochonk` file runs the CPU engine with the offload; health and metrics report it; a device that cannot load refuses the request; a file with no `Q8_0` matrix is refused. Untested: a file with only some `Q8_0` matrices.
- **S27-R010 Visibility and failures.** The same policy on both backends:
  - A device call that fails (upload, recording, launch, read-back; dense or expert) is computed by the CPU with the same bits and
    counted once, whatever it carried. The first one since the load is logged, the later ones are only counted.
  - After a failed call the device is waited for before a buffer is used again. A failed expert call also empties the store: on HIP the
    uploads are only queued, so a copy that failed can show at any later step, and no slot is trusted after an error. The next calls
    fill it again, so a card on which every launch fails also uploads on every call (its cost is not measured).
  - When that wait fails too, it is not known what the device still reads or writes (a lost Vulkan device runs nothing more and counts as
    waited for). The store is then neither used nor freed until the model is loaded again: state `failed`, one warning, the experts on the
    CPU. The guard does not count its memory as given back. Seen only with injected errors.
  - On HIP the dense products share the stream with the experts, so the error of an expert's upload may be reported to a dense call. A
    dense failure therefore empties the store too: before the next expert call, or at the end of the one it ran beside, whose values
    are then dropped (misses, not a second failed call). A dense failure that shows after that check is caught only at the next expert
    call. Whether ROCm reports a failed copy this way is not known; this is the safe reading. Vulkan's store has its own device and
    waits for its uploads, so a dense failure leaves it alone.
  - A store that cannot be allocated is one warning and no failed call; it stays off until the model is loaded again. One that only finds
    no room beside the reserve can come back with the guard of S27-R025, and so can one of a size that nobody gave (R018) whose allocation
    finds no memory. What such a store does not find is an info line, not a warning.
  - A panic inside an expert call leaves the store unused, as before, until R025 drops it: that empties and frees it like any other.
  - `MatvecOffload::stats` reads relaxed counters and never waits for a running call. `/metrics` has them as
    `strata:offload_*` (S23-R017), read at the scrape, from zero again after a reload.
- **S27-R011 `auto`** (user, 2026-12-24; amended 2026-12-29 by queue item 2, Vulkan-only port) puts `nemochonk` on Vulkan
  when it loads it, else on the CPU. An explicit `--device vulkan` keeps refusing with its reason (R009); `--device hip` on a
  `nemochonk` file is refused as retired. The old order (HIP, then Vulkan; the user's decision, 2026-12-25) was chosen when
  with 6,000 MiB of experts prompts were equal on the real file and HIP in its fast state decoded faster (4% short context,
  7% after 2,624 tokens) and loaded faster (0.9-1.0 s against 2.3-2.9 s); in its slow state (a video decoding on the card) it
  was 3% slower in short context and 3% faster after 2,624 tokens. Without a store (`device.expert_cache_mib = 0`) prompts
  were equal and HIP decoded 1% and 4% faster, its state not known. Figures: ADR 0058, "HIP against Vulkan today"; the older
  ones that had put Vulkan first: `research/nemochonk-freshbench-2026-12-24.md`. The HIP offload was retired after Vulkan
  reached reply and freshbench parity; the other models keep the order of S19-R117 until item 19. wgpu has no path for this
  model and is not tried.
  - *When.* At each load of the model, from the first backend on, after one run of `lifecycle.before_load`. A model that is unloaded
    and loaded again can so end on another backend.
  - *Ruled out before the load.* A backend that is not in the build, and an option that the offload does not have
    (`device.kv_resident`, `device.expert_adapt_every`, `--mtp`, and where there is no store (R018) also `device.vram_governor = true` or
    a profile option of R027): `auto` does not refuse the launch for it, the backends are skipped with that reason. (`--mtp` then
    fails on the CPU engine, as on every device: it is for `qwen4exp`.)
  - *Log.* One info line for each skipped backend, `device auto: skipped NAME: REASON`, in order, at every load; when none loads, one
    warning that the CPU engine serves. Only a device that cannot load is skipped: a broken file or a failing `before_load` fails the load.
  - *The CPU fallback lasts* until the model is loaded again; nothing looks at the card meanwhile. *A device failure after the load* does
    not change the backend either: those products are the CPU's, with the same bits (R010).
  - *What is reported* is what serves: `device`, `offload` and `expert_store` in `/health`, `strata:model_info`, the `model loaded` line,
    `engine` in `strata bench` and in each candidate of `strata tune`. The guard of R025 is that of the backend that serves; on the CPU
    there is none, but the sampler thread runs when a backend could bring one.
  - *What a failed attempt leaves on the card.* All buffers are freed. The HIP runtime, once opened, keeps memory until the process ends,
    also with every device closed: 198 MiB after the first open, 286 from the fourth on (RX 9070 XT, HIP 10.2). HIP is therefore not opened
    when the matrices are over `device.vram_budget_mib`, nor under `auto` when they are over the free memory less the reserve by the
    kernel's counters (the amdgpu card with the most free memory). In a process that has not opened HIP yet, 200 MiB for the runtime are
    taken off that too, so where only the matrices fit HIP is skipped unopened and Vulkan has the room. An open that failed counts as
    one: whether the runtime then keeps memory is not known.
    `--device hip` does not ask the counters before it opens HIP: where HIP offers more than they show (an APU),
    a load that works must not be refused; under `auto` it would be skipped. Vulkan reads the free memory at its own attempt, for the
    matrices and again for the store (a driver without `VK_EXT_memory_budget` gives no figure: the reserve is then not checked, only
    `device.vram_budget_mib` and `device.expert_cache_mib` bound what goes on the card, and a size that nobody gave is no store, R018).
    *What is left:* a HIP load that fails after the open (another program took memory meanwhile, no counters, a device error) leaves the
    runtime's memory, and Vulkan has that much less room. A server that HIP served keeps the runtime's memory after the model is
    unloaded; the counters then show it as used, and nothing more is taken off. A later open can take up to 88 MiB more, which are not counted.
  - *Threads* are fixed before the load, so before it is known what serves: with a backend to try they are those of R015, also when the
    CPU ends up serving; with none left they are the CPU engine's. A CPU fallback was not slower for it on the 16-core machine: 12 unpinned
    workers against the CPU engine's 8 pinned ones gave prompts of 256 tokens at 24.2-25.2 against 19.8-20.4 tok/s and decode at 7.4-7.8
    against 7.2-7.4 (real file, `strata bench --device cpu`, three alternated pairs, two video players running). Other machines: not measured.
  - `strata bench --device auto` that ends on the CPU loads the model twice (the attempt, then the engine it times); `load_s` has both
    (0.5 s for one CPU load of the real file from the page cache).

- **S27-R012 Reasoning split.** This model writes its reasoning as `[THINK]...[/THINK]` (its chat template). A reply that starts with
  `[THINK]` is split into `reasoning_content` and `content` on that pair; the tag anywhere else is plain text, also in the answer behind `[/THINK]`.

**State (2026-12-26):** built; the store is on by default (R018, R025). What is open is in ADR 0058, "Open work". Tests cover R006 to R012, on synthetic models.
- R009: `strata-server/tests/offload_reporting.rs`, with a mock offload: `/health`, `/metrics`, unloading drops the offload, a factory
  that fails refuses the request. That dropping a real offload gives the card's memory back was not checked through the server. Both
  backends were served by hand on the real file on 2026-12-24, before `/health` and `/metrics` had the new fields.
- R010: failures are injected in the backends' unit tests (`offload_fault_tests.rs` in `strata-hip` and `strata-vulkan`; the cases and
  the places are in `strata-testkit/src/faults.rs`, and the hooks exist only under `cfg(test)`): allocation, upload, launch and
  read-back of the experts, launch and read-back of the dense products (also before and during an expert call), and on Vulkan the
  recording of a command buffer. Logits are
  bit-identical during and after them. `strata-engine/tests/nemochonk_offload_faults.rs` does the same to the engine with a mock.
  Checked by reading only: that Vulkan waits for the queue after a failed read-back. Never seen: a real failure (a lost device, an
  allocation that fails for lack of memory), on either backend or on the real file.
- R011: `strata-server/tests/offload_auto.rs` with mock backends (order, skips, fallback, reload, guard, `before_load`, log lines) on
  every build; with a card, both backends there: the first one serves, matrices that do not fit, a load that fails with everything on the
  card, a failed HIP attempt that keeps memory which Vulkan's check then counts (1,400 MiB held by the test, not the runtime's own
  198-286), and another process that holds the memory and gives it back. `strata-cli/tests/offload_auto.rs` runs `serve`, `bench` and
  `tune`. A load that fails halfway leaves no buffer: by injection in each backend's `offload_fault_tests.rs`. Real file, 2026-12-26,
  `expert_cache_mib = 6000`, reserve 1,024 MiB, one run each: card free, HIP serves; with HIP hidden from the process, Vulkan serves; with
  10 GiB held by another process both are skipped with what they need (4,538 and 4,517 MiB) and what is available (2,035), the CPU serves
  and the card's use stays the same. Same reply hash in all three, and in the runs of 2026-12-25 with the old order, Vulkan first. Loads
  only, no store, three times: with 4,638 MiB free beside the reserve HIP was opened, kept 198 MiB and was refused with 4,439 available,
  Vulkan was refused with the same, and the CPU served; `--device vulkan` and the old order's `auto` loaded on Vulkan there. With 5,138
  MiB HIP served. Since then the runtime's 200 MiB are taken off before the open: tested through the binary with a synthetic model and
  the card hidden from HIP, not repeated on the real file.
  When HIP is opened and when not, by name and under `auto`, is tested the same way.
  Untested: a machine without the amdgpu counters, and an APU.
- R025: the decision in `strata-server/src/vram_governor.rs` (`store_guard_tests`, with a clock and a card made up); ticks, requests,
  `/health` and `/metrics` in `strata-server/tests/offload_guard.rs` with a mock offload, and there with a real card too: another
  process takes its memory, the kernel's counters show the store's 256 MiB come back, the text stays the CPU's. The backends'
  `offload_fault_tests.rs` drop and rebuild the store; the order (wait, then free) is tested on HIP, on Vulkan by reading only. The
  `_under_pressure_` tests look at the whole card's memory, so nothing else may use it beside them (one lock in the test file, and the
  filter in `.config/nextest.toml` for the other binaries). The real file was served through a drop and a return once on each backend
  (ADR 0058). Untested: a driver without a free-memory figure, other than by the decision's own test.
  Inside a request (2026-12-26): the same test file, with the mock (the drop comes before the next pass, a busy store is asked for again,
  how often the card is asked, a reload meanwhile, the prompt's passes) and on both backends with another process that takes the memory
  during a reply. Real file, 2026-12-26, one run on each backend: another process took 600 MiB in the middle of a reply, the store was
  gone 0.1 to 0.2 s after the counters showed less than the reserve, the reply had the same text, and the store came back after the
  memory was released (ADR 0058). Untested: a real game.
- R018, the automatic size (2026-12-26): the store is on with the option unset, holds all experts of a small file and no more, is off
  with 0, and one without room, or for experts it does not take, only leaves an info line (`offload_device.rs`, both backends; `serve`,
  `bench` and `tune` in `strata-cli/tests/offload_auto.rs`). An allocation without memory is injected in the backends' tests. Untested:
  a card without a figure that counts the other programs, other than by the decision's own test. Real file, 2026-12-26, three
  alternated pairs against 6,000 MiB on each backend: same reply hashes, 1,365 to 1,552 MiB free afterwards; the speeds are in ADR 0058
  ("On by default"). Untested: a session of hours at the automatic size, and how often the desktop makes it drop.
- The CPU makes a failed device call good with the same bits, so a reply hash does not show that the device worked. Since 2026-12-25
  `scripts/real-files.sh nemochonk hip|vulkan` also fails when `offload_failed_calls_total` is not 0 or `offload_products_total` is 0 at the
  end of a server; the runs before that date compared replies and slot files only.
- **A green run is proof that a device ran only under `STRATA_REQUIRE_DEVICE`** (S27-R026), and only for the tests listed there. The other
  device tests of the repo still print `SKIP` and pass; `STRATA_TEST_HIP=0` and `STRATA_TEST_GPU=0` force some of them to skip and do
  nothing here.

The projections that share an activation go to the device in one submission on both backends (`matvec_group`). On HIP that is one upload
and one quantisation of the activation, a kernel launch for each matrix (two when R023 splits the chunk), and one wait for all the results.

## I1 performance (user goal 2026-12-24: improve the HIP and Vulkan paths)

- **S27-R013 Bits.** No speed change may alter a logit: both offload tests, the llama.cpp oracle test and the real-file probe text stay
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
  Where the logits of every token are wanted (`forward_batch_all`, which checks the drafts of the prompt lookup), the head too is one
  product a chunk, and each token's logits are checked (`strata-engine/tests/nemochonk_batch_head.rs`, and the device tests). The
  real file's 262,144 tokens of vocabulary make that 32 MiB of logits a full chunk beside the result: HIP's pinned output buffer grows
  to it and stays, HIP and the CPU each have one more copy while the product runs, and Vulkan's buffers have that size from the load
  on. On both devices a full chunk through a head of 262,144 rows, but only 64 inputs wide, has the CPU's bits (`nemochonk_offload_hip`,
  `nemochonk_offload`). On the real file (head 3,072 wide), `--lookup-draft 4` on a 604-token reply that repeats a piece of code gave the
  text of plain decoding on both devices, over 166 verify windows in two replies; second reply 33.3 against 30.7 tok/s on HIP and 35.3
  against 31.8 on Vulkan (one run per arm). Lookup is off by default. The batched head was not timed against one head product per token.

- S27-R017 (superseded by S27-R020, ADR 0061) **Fused FFN (HIP).** A dense or shared FFN whose two matrices the HIP device holds runs as one submission: `up`, the
  activation `max(tanh(x / c) * c, 0)^2`, `down`. The device's activation gives the CPU engine's bits for every `f32`
  (`strata-hip/tests/relu_sq_exact.rs`, exhaustive with `--ignored`; glibc 2.44's `tanhf` is matched by the double `tanh` rounded to
  float, so a C library change needs that run again). Last exhaustive run: 2026-12-24 at `13eb156d`, all 2^32 inputs, none differ,
  25 s (glibc 2.44, HIP runtime 10.2). Vulkan does it its own way (S27-R020).

- **S27-R018 Expert cache (HIP).** The HIP device keeps routed experts in a slot store, on by default (the user's decision,
  2026-12-26: "When the setting is absent, use the free card memory minus the existing reserve (1,024 MiB by default), and give memory
  back when other programs need it. An explicit value is still the upper limit, and 0 turns it off.").
  - *Size.* `device.expert_cache_mib` unset: what is free when the store is allocated, less the reserve and the guard's 512 MiB
    (S27-R025), so 1,536 MiB stay free by default. A number: at most that many MiB, its device scratch buffers included, and never more
    than the same room. 0: no store. In every case the store is no larger than the file's experts need, and with the matrices it stays
    within `device.vram_budget_mib`.
  - *Unset needs the guard and a figure.* With `device.vram_governor = false` nothing would give the memory back, so unset is then no
    store. Nor is there one when nothing says what the other programs hold: on HIP without the amdgpu counters (`hipMemGetInfo` does not
    see graphics programs), on Vulkan without `VK_EXT_memory_budget`. One info line says so. A number keeps working in both cases.
  - *Unset is no complaint.* What only makes the store impossible or small (no room, a file whose experts it does not take, no
    memory when it is allocated, on Vulkan a card without double precision) is an info line; only an option that was set is worth a
    warning. Any other device error is a warning in both cases.
  - *Larger than measured.* The largest stores run on the real file had 7,914 MiB on HIP and 8,029 on Vulkan (2026-12-26, automatic size,
    about 14 GiB of the card free before the load). A card with less on it gives a larger one by default. By reading: HIP's offsets into the slots are 64-bit, and on Vulkan a stack ends below 4 GiB and the number of slots with it. Buffers
    of these sizes were allocated on the RX 9070 XT.
  - *What is reported.* The line of the allocation and `expert_store_size` in `/health` (R025) have the real size and whether it was
    automatic.

  The rest of this paragraph is the store with a number and `device.vram_governor = false`; S27-R025 says what
  its guard, on by default, changes. The free memory is read at the load (the bound in the load log) and again at the
  first token, just before the slots are allocated; the log then says once how many experts and MiB were allocated and how much was
  free. If not one expert fits, at either point, or the allocation fails (what it had allocated is freed), one warning gives the
  reason and the CPU computes the experts, with the same bits, until the model is loaded again. The size is fixed after that: what
  another program takes later, or between the query and the allocation, can still eat into the reserve, and without the guard nothing
  gives the store back. The sizing is `strata_engine::residency::store_slots`, shared with Vulkan; in the server's tests
  another process takes memory between the load and the first token, on the synthetic model.
  What the matrices take is counted before the load, against the free memory less the reserve and against `device.vram_budget_mib`:
  each matrix as the driver allocates it (above 1 MiB in whole steps of 2 MiB; measured on the RX 9070 XT, not documented by ROCm)
  and 64 MiB for the scratch buffers. Real file, 2026-12-24, one run: 365 matrices, 4,134 MiB, counted as 4,538; the load took 4,476
  (the sum of the file's sizes, as before, was 278 too low). Opening the device takes 199 MiB more, already gone from the
  free memory that is read. After the load that memory is read again: when less than the reserve is left, one warning says so and the
  model is served. That is tested with another process that takes memory during the load.
  The free memory is the smaller of `hipMemGetInfo` and the kernel's counters (`mem_info_vram_total` less `_used`). Raw
  `hipMemGetInfo` follows other HIP processes but not Vulkan ones (measured with 2 GiB held by each) and gives 3.5 GiB more than the
  counters with nothing but the desktop beside it; only the counters see everything. Without the amdgpu counters the reserve is
  therefore blind to the desktop and to graphics programs (untested).
  On the real file at 6,000 MiB (2026-12-24, one run, reserve 1,024): 1,878
  experts, 5,999 MiB of which 13 scratch, 9,254 MiB free before, at most 13,051 of the card's 16,304 MiB in use (sampled every
  0.25 s). With a reserve of 5,000 MiB, which is then the limit (one run): 1,330 experts, 4,252 MiB, 5,000 MiB left at the peak of
  the bench and 4,998 after 40 prompts of growing length. The failed allocation is tested by injection (R010). Replacement is least-recently-used with a frequency gate
  (`strata-engine/src/residency.rs`): once full, a newcomer takes the oldest slot only when it has been chosen clearly more often;
  an expert is never evicted by the launch that uses it. Held experts run on the device, for a decode token and for a prompt chunk
  (one launch of up to 512 expert-token pairs), while the others run on the CPU pool; outputs are combined in the CPU engine's slot
  order, so logits and replies are bit-identical with the store off, partly filled or holding everything. The read-back is queued
  with the launch and waited for by event, so it does not wait for what other threads queue on the stream meanwhile. A request that
  finds the store busy runs its experts on the CPU. Newcomers are uploaded one matrix after the other
  through `Hip::upload_at`; a stage filled by the CPU pool, as on Vulkan, was measured and not kept (ADR 0058).
  A launch for several tokens (a prompt's chunk, a verify window of prompt lookup) reads an `MXFP4` expert once for up to four of its
  tokens: its pairs are sorted by slot, and `k_matvec_mxfp4_group` takes the row of an expert as words, eight blocks ahead, with an
  accumulator for each token. A token alone (decode) takes a second form of the same kernel, with one accumulator and four blocks ahead:
  all its experts read the one activation in `up`, each its own hidden values in `down`, and each pair is a group of one. Stacks of
  another kind keep the kernel that reads the expert for every pair. The bits are the scalar CPU kernel's for experts of 1 to 32 tokens,
  for 1, 7, 10 and 16 experts of a token alone, and rows of 1, 3, 8, 24, 27 and 128 blocks (`strata-testkit/src/expert_chunks.rs`).
  Vulkan reads an expert again for each of its tokens: the same grouping gave under 3% there (ADR 0058).
  The store takes `F32`, `Q8_0`, `Q4_0` and `MXFP4` stacks (`EXPERT_KINDS`), with the same kinds in every block, because its slots have
  one shape. For any other file no store is made: one line at the load (a warning when a size was given) names the file's kinds and the
  supported ones, or says that the file has no routed experts, the load line says "no expert store", and the expert counters stay 0.
  **Coverage (2026-12-31; HIP wording above is historical):** The store is bounded by the setting, free memory less the reserve, the budget less the matrices and the file's experts; 0 means none. Untested: the 512 MiB margin and the 1,536 MiB default reserve.
- **S27-R019 Expert cache (Vulkan).** The same option and policy on `--device vulkan`, for MXFP4 experts, on a second logical Vulkan
  device; it needs `shaderFloat64`. Both logical devices ask for queue 0 of the same family, so nothing says that the card runs their
  work side by side; the one measurement is that the store on the family's second queue made no difference (ADR 0058). Other kinds are handled as in S27-R018. When the store cannot be made at the load (no
  `shaderFloat64`, or the second device or its pipelines fail) the model is served with its matrices on the card and without the
  store, with one warning and "no expert store" in the load line: the refusal of S27-R009 is for the matrices, and a store that fails
  later does not stop the model either (S27-R010). Tested on a device opened without the feature; a card that lacks it was never
  seen, and the other two failures are not tested. Sizing, default, log, warning and limits are those of S27-R018, plus 4 GiB a stack (a larger room is not used); the free
  memory is the device-local heap's budget less its usage (`VK_EXT_memory_budget`), and host buffers count when the driver puts them
  in the card's memory. By the Vulkan specification that is an estimate of what this process can still allocate, not the card's free memory.
  On RADV (Mesa 26.3.3) it was the kernel's free memory to the MiB, also with another process holding 2 GiB and with 512 MiB of our
  own (`strata-vulkan/tests/vram_accounting.rs`); other drivers were not looked at. This card has one device-local heap, the one that
  is asked about, and the weights, the inputs and the FFN's hidden values are in it.
  The query needs no enabling: "Physical-Device-Level functionality does not have any enabling mechanism and can be used as long as
  the `VkPhysicalDevice` supports the device extension [...]" (<https://raw.githubusercontent.com/KhronosGroup/Vulkan-Docs/main/chapters/extensions.adoc>,
  for instance and device versions from 1.1; the instance asks for 1.3).
  The matrices too are refused at the load when they do not fit beside the reserve, as on HIP. Counted are the repacked weights, the
  output buffer (the eight widest matrices for 32 tokens), an FFN's hidden values (3 MiB; until 2026-12-26 a second buffer of the
  outputs' size), 96 KiB for each matrix's command buffer and 64 MiB for the rest. Real
  file, 2026-12-24, one run: 4,377 + 41 + 34 + 64 = 4,517 MiB counted, 4,455 taken (with the 64 MiB alone, as before, 14 too low). The
  warning after the load is that of S27-R018. Without the
  extension only the configured caps bound the matrices and a store of a given size, and a warning at the load says that the reserve cannot be
  checked (untested: no such driver here). Same real-file run as in S27-R018: 1,596 experts, 5,996 MiB of which 11 scratch, 9,474 MiB
  free before, at most 12,862 MiB in use.
  Command buffers take the card's memory too, about 96 KiB each on RADV, which gives freed ones to the next recording and not back to
  the card. Kept for every prompt length they went 439 MiB into the reserve after 40 prompts of growing length, so only those that
  decode uses are kept: one a matrix from the load on, which a group or an FFN of one token replaces when it is first seen, and in
  the store those for up to 16 experts; the others are recorded for each launch. The store's own (19 at most, 1.8 MiB) are left out
  of the free memory it is sized from, but are not in the logged size nor in `expert_cache_mib`. Same 40 prompts afterwards, reserve
  5,000 MiB (the limit there), three runs: about 1,200 experts, 5,000-5,003 MiB left after the first prompt. In the run that also
  read the server's own memory (DRM fdinfo) it went from 8,987 to 8,988 MiB. In another the card had 4,870-4,917 MiB left from the
  25th prompt on; the server's own memory was not read there, so that other programs took it is likely but not shown.
  Recording again costs no measurable speed (three alternated pairs each, before / after, same hashes): short decode 33.4 / 33.6
  tok/s, prompt of 2,624 tokens 70.5, 93.9, 94.2 / 92.8, 95.4, 94.5 tok/s, decode after it 19.9, 25.3, 26.1 / 24.4, 25.3, 25.2.
  Newcomers go through a host stage of two halves of four experts: the CPU pool repacks them (17 -> 20 bytes a block) straight into the
  mapped stage, in tasks of 8,192 blocks so that a single newcomer is shared out too, and each half is one copy submission. A copy is
  waited for only when its half is needed again in the same launch, so not before the CPU's share starts; the launch comes after the
  copies on the same queue, behind the barrier that ends each. Every copy is waited for by the end of the call. A copy that fails, at
  the submission or at a later wait, is a failed call (R010): the queue is waited for and nothing stays resident.
  The activation is `tanhf` rebuilt in double precision in the shader (every `f32` checked against the CPU, denormal results may be
  flushed to zero), and the `Q8_0` quantisation after it takes the correctly rounded quotient by an exact residual: a shader
  division, through a double too, came out one ULP off on RADV and changed one quant in about 55,000 blocks
  (`strata-vulkan/tests/nemochonk_expert_cache_vk.rs`). Last exhaustive run of the activation: 2026-12-24 at `13eb156d`, all 2^32
  inputs, none differ, 39 s (glibc 2.44, RADV of Mesa 26.3.3).
  At the ends of the `f32` range (block maxima from the smallest denormal to `f32::MAX`) the stored scales have the CPU's bits on
  Vulkan and on HIP. The quants may differ only in blocks whose scale, an `f16`, is 0 (4,700 of 5,912 such test blocks on Vulkan,
  2,656 on HIP): those blocks add 0 either way, so the outputs are equal, also through the store. The model can reach such
  tiny activations (not looked for on the real file) but none above 256, the clamp squared. The shaders set no denormal mode;
  tested on RADV only. A weight block with the scale byte 255 adds 0, as on the CPU (S01-R028).
- **S27-R020 Fused FFN (Vulkan).** As S27-R017 on `--device vulkan`, with the activation and quantisation of S27-R019, on the
  offload's own Vulkan device; without `shaderFloat64`, or for a matrix the set does not hold, the two products stay separate
  submissions, with the same bits (`strata-vulkan/tests/nemochonk_offload.rs`, on a device opened with the feature and without).
- **S27-R021 No staging copies, completion by event (Vulkan offload).** The CPU quantises the activations straight into the card's
  memory (resizable BAR; host memory without it), on the calling thread, with the AVX2 quantiser of S11-R001; the last shader writes
  its output into host memory, and the command buffer ends by setting a Vulkan event that the host polls for up to 2 ms before it
  sleeps on the fence. A submission's fence is waited for before the next submission and before any buffer is dropped.
- **S27-R022 CPU side of the mixers.** The softmax's `expf` runs on AVX2 and FMA with the one-lane reference's bits on every `f32`
  (`strata-reference/tests/expf_simd.rs`), the attention adds four values per pass (`strata-gguf/tests/simd_parity.rs`), the GDP
  convolution runs lag by lag, and a token alone shares out its convolution channels and delta-rule heads on the side pool (S27-R024).
  Untested: splitting one convolution over several side-pool tasks needs more than 2,048 channels; the synthetic model has fewer.
- S27-R023 (superseded by S27-R008, ADR 0061) **Exact `Q8_0` product on HIP.** The kernel reads its blocks as words, multiplies with the packed dot product and converts
  the block scales in hardware; the bits are the CPU's for every finite half-precision scale (`strata-hip/tests/rows_hip.rs`). The
  offload quantises from pinned host memory and its last kernels write into pinned host memory; a failed call waits for what it
  queued before the buffers are used again. Several activations of one matrix are taken eight at a time from one read of the weights
  (`k_matvec_q8_0_exact8`), the last `n % 8` in a second launch of the kernel for one activation; so are the `Q8_0` products of the
  other architectures that run several tokens in one launch. Rows that each choose their expert on the device keep the kernel for one.
  Both are tested with up to 19 rows, the first also with padded strides and one activation for all rows (`rows_hip.rs`).
- **S27-R024 The side pool follows the thread setting.** The second pool of the mixers has half as many threads as there are
  workers (`--threads`, `model.threads` or the default), at most six, and does not exist with one worker, where its work runs on the
  calling thread. It comes on top of the workers. The defaults keep the size they had: 6 beside the 12 workers of an offload
  (S27-R015) and 4 beside the 8 of the CPU engine on the two-domain 16-core machine, 6 beside 32 unpinned ones. The `model loaded`
  log line gives `threads`, and for this model `side_threads` (0 is none); `strata bench` and `strata tune` print the workers only.
  Logits do not depend on either (synthetic models, 1 to 32 workers against the default, `strata-engine/tests/expert_threads.rs`;
  `strata-server/tests/load_log_threads.rs`). The speed at other counts than the defaults was not measured with this rule.
- **S27-R025 The reserve while serving (HIP and Vulkan).** When another program takes the card's memory after the store was
  allocated, the server gives the store back, between two requests or inside one, computes the routed experts on the CPU with the same
  bits, and lets the store come back when the memory is free again.
  - *Switch.* `device.vram_governor` unset or `true`: on unless `device.expert_cache_mib` is 0. `true` with 0 is
    refused, since there would be nothing to give back; the message names both keys. `false`: no guard, a store only for a given size,
    and that one is sized and kept as before this requirement.
  - *When, between requests.* A tick every 2 s while no request runs or waits (the sampler thread of S19-R158, so also on an idle
    server), and one at the start of each request, because requests one after the other leave the sampler no gap. A tick does nothing
    while a request holds the model, while the model loads and while none is loaded; a request that arrives during a tick waits for it.
  - *When, inside a request.* Before each pass of the prompt and each pass of the decoding (a token, or a token with its drafts), so
    never while the request itself uses the device. The free memory is asked for at the first of them and then at most every 2 s (0.05 ms
    on HIP, 0.004 on Vulkan, ADR 0058); a pass in between costs one clock reading. It is the store of the request's own weights that is looked at, also when the model was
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
    again or the model is reloaded. Without a free-memory figure (Vulkan without `VK_EXT_memory_budget`) the guard never acts. RADV keeps the memory of the store's command buffers (1.8 MiB at most). `POST /v1/vram` does not work for this model.
  - The decision is `vram_governor::StoreGuard`, pure. It has the hysteresis and the dwell of ADR 0056 G3 and that sampler's thread, but
    not its `Governor`: that one resizes in steps, and its dwell also runs while there is too little room for a useful store.
- **S27-R026 A required device.** `STRATA_REQUIRE_DEVICE` lists the backends (`hip`, `vulkan`, `gpu`, separated by commas) whose device tests
  must run: without the device, or without what they need of it (the shaders, double precision, the memory budget), they fail and say
  why, where they otherwise print `SKIP` and pass. Unset or empty requires nothing. A name that is none of the three fails every such
  test that finds something missing. A backend whose cargo feature is off is never missing; one built as a stub, without its compiler,
  is. One helper, `strata-testkit/src/require.rs`.
  - *Who uses it:* the tests of this model only. `strata-hip`: `nemochonk_offload_hip`, `nemochonk_expert_cache`, `vram_accounting_hip`,
    `relu_sq_exact`, `offload_fault_tests`; `strata-vulkan`: `nemochonk_offload`, `nemochonk_expert_cache_vk`, `vram_accounting`,
    `offload_fault_tests`; `strata-server`: `offload_device`, `offload_guard`, `offload_auto`; `strata-cli`: `offload_auto`; and in files
    shared with other models the tests of R018, R021 and R023: one in `strata-hip`'s `q80_kinds_hip`, two in its `rows_hip`, one in
    `strata-vulkan`'s `recorder`. None of them uses wgpu, so `gpu` is accepted and changes nothing today. Each file runs these tests
    again with the card hidden to check the switch.
  - *What still prints `SKIP`:* a card with too little free memory for the test (a load refused because the matrices do not fit
    included; any other failed load counts as a missing device), and a machine without the amdgpu counters. `nemochonk_real_oracle` and `strata-tok`'s `nemochonk_real` skip without their files, whatever the switch says.
  - *`scripts/ci.sh`* sets it, unless the caller has (also to nothing): `hip` when it finds `hipcc` and `/dev/kfd`, `vulkan` when it finds
    `glslc`, a Vulkan driver and a render node. It prints the value.

## Q4 - warm expert profile and store policy (opt-in; measured 2026-12-25)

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
    given size that stays an error. A bad or foreign profile file is an error in both cases. The existing
    explicit-device refusal behavior and `auto` per-backend skip/CPU-fallback behavior are preserved, including validation of a
    bad profile before a backend is tried.
  - *Held-out acceptance.* Build a profile on one prompt set, then measure the first request after a fresh load on disjoint
    prompts against both an empty store and today's policy, with at least three alternated pairs on each of HIP and Vulkan.
    Record total and first-token seconds, prompt/decode throughput, admissions per token, hit/miss counters, reply hashes, and
    other CPU/GPU load for every pair. A profile that does not beat today's policy beyond the measured noise is a negative
    result and must not become a default. No default changes without this evidence.
  - *Policy sweep.* Replay the existing `route-curve` built policy on the named real traces for halving periods 64/128/256 and
    margins 0/2/6 (using environment overrides or a scratch build, not an unmeasured source-default change), then compare the two
    best candidates with today in at least three alternated real-file pairs on both backends for prompt/decode throughput and
    admissions. Change a constant only for a gain beyond noise on both backends; otherwise retain 64 and 2 and record the
    negative result. Every timing pair includes a same-binary base run because HIP has fast and slow states.

**State (2026-12-25): implemented and measured, opt-in only.** Both backends preload validated STRP/STRC profiles and save live counts atomically; explicit and `auto` option errors are named, and corrupt/foreign inputs and upload failures have synthetic and device tests. Three held-out pairs per backend and shape beat a cold empty first request by 6.17-12.34% mean total time, but did not beat the adaptive warm baseline beyond noise and did not clear 3% after load-time upload was included. The nine-policy replay and real-file A/B were negative for the two alternatives; **period 64 and margin 2 are retained**. Reply hashes stayed `aff82d32f73c` (short) and `219e14068cb3` (long). These timings are from before the cap on a preloaded expert's count. With it, and on texts of another kind than the training, the profile saves 0-17% of the first 256 tokens on HIP and 2-5% on Vulkan (code only), but with the load counted about nothing on HIP and it loses 0-6% on Vulkan (ADR 0058, "The expert kernel for a token alone, and the profile's counts"). Conditions, all tables and local evidence paths are in ADR 0058 "Q4 warm profile and residency policy"; no default profile or policy change is shipped. Final `scripts/ci.sh` passed at `aa5e415c` (395 s; 2,366 default + 920 device tests), and the real-file reply and slot round-trip gate passed on both backends. The rules for an unset size (2026-12-26) are tested on synthetic models only, a warm start that fails on the device among them; no profile was timed with an automatic store.

## Later steps (no requirements yet)

N1 exact device kernels, N2 whole-model device forward with experts on the CPU pool, N3 per-expert VRAM cache, N4 overlap, N5 host tiers and
the governor, N6 prefill, adaptive tier and speed pass, N7 selection and docs: see ADR 0058 D11.

Next in the queue (ADR 0058, "Open work" 14, 2026-12-26): prompts on the card, in passes far longer than today's 64 tokens, then decode on the same
state. Its requirements are written here after the measurements of step 14a. They have to replace the limit of 64 tokens a pass under
S27-R025 with something that still gives the memory back within about 2 s.
