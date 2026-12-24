# S27 - `nemochonk` on the devices (HIP and Vulkan)

Status: **N0 done** (gate passed, numbers in ADR 0058 "N0 result"; S27-R003 checked on the real file: `trace-counts` took the 40 x 512 trace unchanged); the interim stage **I1** (matvec offload) is built (below); N1-N7 are listed in [ADR 0058](../decisions/0058-nemochonk-on-hip.md) D11 and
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
- **S27-R005 What the numbers can and cannot say.** The curve is over the corpora named in the ADR's status (ordered by when they are
  run); it measures the model's routing on that text, not the user's traffic, and it is computed with equal-size experts (every expert is
  3,342,336 bytes in this file). It does not include the host tier, the CPU pool's cost, or PCIe.

## I1 - dense matrices on the device (matvec offload, HIP and Vulkan)

User, 2026-12-24: "implement Nemochonk Nano on HIP and Vulkan paths, no need to make it super-fast yet, just make it work". This is an
interim stage before N1-N7 (ADR 0058 "Interim stage I1"): the CPU engine runs unchanged and a device computes the products of the dense
matrices through `strata_engine::offload::MatvecOffload` (ADR 0025). It also brings `nemochonk` to Vulkan, against ADR 0047's
Bonsai-only scope, on the same request.

- **S27-R006 Tensor set.** `nemochonk::dense_tensors` lists every `Q8_0` matrix the engine multiplies by (all blocks, plus
  `output.weight`): no expert stack (`*_exps`), no `token_embd.weight`, no vector or `F32` tensor, and not `ffn_latent_down` (it
  belongs to the experts' task, which runs beside the mixer's device work).
- **S27-R007 HIP.** `HipOffload` holds the whole set (or refuses with the bytes needed against the budget) and its products are the CPU's
  bits: logits with the offload registered equal logits without it at every position (synthetic Q8_0 model with the indexer path, and
  the real file). The test also asserts the device ran (`calls > 0`, `failed_calls == 0`).
- **S27-R008 Vulkan.** `VkOffload` with the same set and the same bit-exactness requirement as R007: the shader keeps the CPU's order
  (eight lane accumulators per row, one fused multiply-add per block, the fixed horizontal sum).
- **S27-R009 Selection.** `--device hip|vulkan` on a `nemochonk` file serves the CPU engine with the offload attached: slots, prompt
  cache and lifecycle are the CPU path's; unloading frees the device memory. A device that cannot load refuses the request; it does not
  silently serve on the CPU. Nor does a file without one `Q8_0` matrix of R006: the refusal names the kinds it has. (A file with only
  some in `Q8_0` is served with those; the load log gives their number.) The load log names the device, "matvec offload", the matrices
  and the bound of the expert store, or "no expert store" when one was asked for and there is none.
  `/health` has `device` (`cpu`, `hip`, ...; null while unloaded) and `offload` (`"matvec"`; null while unloaded and without one), and
  `strata:model_info` ends with `mode="matvec"` when there is an offload. `deepseek4`/`deepseek41` on HIP (S24) run a matvec offload
  inside the device engine and do not report it as one.
- **S27-R010 Visibility and failures.** The same policy on both backends:
  - A device call that fails (upload, recording, launch, read-back; dense or expert) is computed by the CPU with the same bits and
    counted once, whatever it carried. The first one since the load is logged, the later ones are only counted.
  - After a failed call the device is waited for before a buffer is used again. A failed expert call also empties the store: on HIP the
    uploads are only queued, so a copy that failed can show at any later step, and no slot is trusted after an error. The next calls
    fill it again, so a card on which every launch fails also uploads on every call (its cost is not measured).
  - On HIP the dense products share the stream with the experts, so the error of an expert's upload may be reported to a dense call. A
    dense failure therefore empties the store too: before the next expert call, or at the end of the one it ran beside, whose values
    are then dropped (misses, not a second failed call). A dense failure that shows after that check is caught only at the next expert
    call. Whether ROCm reports a failed copy this way is not known; this is the safe reading. Vulkan's store has its own device and
    waits for its uploads, so a dense failure leaves it alone.
  - A store that cannot be allocated is one warning and no failed call; it stays off until the model is loaded again.
  - `MatvecOffload::stats` reads relaxed counters and never waits for a running call. `/metrics` has them as
    `strata:offload_*` (S23-R017), read at the scrape, from zero again after a reload.
- **S27-R011 `auto`** keeps the CPU engine for `nemochonk`. The measurements now favour the card on both backends (freshbench report of
  2026-12-24), but `auto` promises a working fallback and this path has none: the offload is made when the model loads, and a factory
  that fails (a full card, say) refuses the request instead of running it on the CPU (R009). Changing the default needs that fallback
  first, and is the user's choice.

- **S27-R012 Reasoning split.** This model writes its reasoning as `[THINK]...[/THINK]` (its chat template). A reply that starts with
  `[THINK]` is split into `reasoning_content` and `content` on that pair; the tag anywhere else is plain text.

**State (2026-12-24):** built. Tests cover R006 to R010 and R012, on synthetic models. **R011 has no test** (by code reading only).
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
- **A green run is not proof that a device ran.** These print `SKIP` and pass without a device, its compiler or the real file, and there
  is no switch that makes them fail instead (`STRATA_TEST_HIP=0` and `STRATA_TEST_GPU=0` only force other tests to skip): `strata-hip`
  `nemochonk_offload_hip`, `nemochonk_expert_cache`, `vram_accounting_hip`, `relu_sq_exact` and `offload_fault_tests`; `strata-vulkan`
  `nemochonk_offload`, `nemochonk_expert_cache_vk`, `vram_accounting` and `offload_fault_tests`; the device tests in `strata-server/src/offload_device.rs`; `strata-engine`
  `nemochonk_real_oracle`; `strata-tok` `nemochonk_real`. Look for `SKIP` with `-- --nocapture`.

On Vulkan the projections that share an activation go to the device in one submission (`matvec_group`); HIP launches them one at a time.

## I1 performance (user goal 2026-12-24: improve the HIP and Vulkan paths)

- **S27-R013 Bits.** No speed change may alter a logit: both offload tests, the llama.cpp oracle test and the real-file probe text stay
  as they are.
- **S27-R014 Phase profile.** `STRATA_PHASE_PROFILE=1` prints, every 64 tokens, the per-token time of each phase (`strata_engine::prof`).
  Off by default; it changes nothing else. Every speed step is measured with it and listed in ADR 0058, kept or rejected.

- **S27-R015 Threads with an offload.** When a device offloads part of the model and neither `--threads` nor `--cpu-set` (nor the
  config) says otherwise, `serve` and `bench` leave the process unpinned with three quarters of the physical cores as workers.

- **S27-R016 Chunked prompts.** A prompt is taken through a block 32 tokens at a time: the recurrence, the K/V cache and the expert choice
  advance token by token; what does not depend on that order (matrix products, the routed experts) is taken together. The logits, the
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

- **S27-R017 Fused FFN (HIP).** A dense or shared FFN whose two matrices the HIP device holds runs as one submission: `up`, the
  activation `max(tanh(x / c) * c, 0)^2`, `down`. The device's activation gives the CPU engine's bits for every `f32`
  (`strata-hip/tests/relu_sq_exact.rs`, exhaustive with `--ignored`; glibc 2.44's `tanhf` is matched by the double `tanh` rounded to
  float, so a C library change needs that run again). Last exhaustive run: 2026-12-24 at `13eb156d`, all 2^32 inputs, none differ,
  25 s (glibc 2.44, HIP runtime 10.2). Vulkan does it its own way (S27-R020).

- **S27-R018 Expert cache (HIP).** With `device.expert_cache_mib` set (off when unset: nothing yet shrinks it for other programs),
  the HIP device keeps routed experts in a slot store of at most that many MiB, its device scratch buffers included, never more than
  the free memory less `device.vram_reserve_mib`. The free memory is read at the load (the bound in the load log) and again at the
  first token, just before the slots are allocated; the log then says once how many experts and MiB were allocated and how much was
  free. If not one expert fits, at either point, or the allocation fails (what it had allocated is freed), one warning gives the
  reason and the CPU computes the experts, with the same bits, until the model is loaded again. The size is fixed after that: what
  another program takes later, or between the query and the allocation, can still eat into the reserve, and nothing shrinks the
  store (no governor, ADR 0058). The sizing is `strata_engine::residency::store_slots`, shared with Vulkan; in the server's tests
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
  The store takes `F32`, `Q8_0`, `Q4_0` and `MXFP4` stacks (`EXPERT_KINDS`), with the same kinds in every block, because its slots have
  one shape. For any other file no store is made: one warning at the load names the file's kinds and the supported ones, or says that
  the file has no routed experts, the load line says "no expert store", and the expert counters stay 0.
- **S27-R019 Expert cache (Vulkan).** The same option and policy on `--device vulkan`, for MXFP4 experts, on a second logical Vulkan
  device; it needs `shaderFloat64`. Both logical devices ask for queue 0 of the same family, so nothing says that the card runs their
  work side by side; the one measurement is that the store on the family's second queue made no difference (ADR 0058). Other kinds are handled as in S27-R018. When the store cannot be made at the load (no
  `shaderFloat64`, or the second device or its pipelines fail) the model is served with its matrices on the card and without the
  store, with one warning and "no expert store" in the load line: the refusal of S27-R009 is for the matrices, and a store that fails
  later does not stop the model either (S27-R010). Tested on a device opened without the feature; a card that lacks it was never
  seen, and the other two failures are not tested. Sizing, log, warning and limits are those of S27-R018, plus 4 GiB a stack; the free
  memory is the device-local heap's budget less its usage (`VK_EXT_memory_budget`), and host buffers count when the driver puts them
  in the card's memory. By the Vulkan specification that is an estimate of what this process can still allocate, not the card's free memory.
  On RADV (Mesa 26.3.3) it was the kernel's free memory to the MiB, also with another process holding 2 GiB and with 512 MiB of our
  own (`strata-vulkan/tests/vram_accounting.rs`); other drivers were not looked at. This card has one device-local heap, the one that
  is asked about, and the weights, the inputs and the FFN's hidden values are in it.
  The query needs no enabling: "Physical-Device-Level functionality does not have any enabling mechanism and can be used as long as
  the `VkPhysicalDevice` supports the device extension [...]" (<https://raw.githubusercontent.com/KhronosGroup/Vulkan-Docs/main/chapters/extensions.adoc>,
  for instance and device versions from 1.1; the instance asks for 1.3).
  The matrices too are refused at the load when they do not fit beside the reserve, as on HIP. Counted are the repacked weights, the
  output buffer (the eight widest matrices for 32 tokens), 96 KiB for each matrix's command buffer and 64 MiB for the rest. Real
  file, 2026-12-24, one run: 4,377 + 41 + 34 + 64 = 4,517 MiB counted, 4,455 taken (with the 64 MiB alone, as before, 14 too low). The
  warning after the load is that of S27-R018. Without the
  extension only the configured caps bound the matrices and the store, and a warning at the load says that the reserve cannot be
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
- **S27-R021 No staging copies, completion by event (Vulkan offload).** The CPU writes the quantised activations into the card's
  memory (resizable BAR; host memory without it), the last shader writes its output into host memory, and the command buffer ends by
  setting a Vulkan event that the host polls for up to 2 ms before it sleeps on the fence. A submission's fence is waited for before
  the next submission and before any buffer is dropped.
- **S27-R022 CPU side of the mixers.** The softmax's `expf` runs on AVX2 and FMA with the one-lane reference's bits on every `f32`
  (`strata-reference/tests/expf_simd.rs`), the attention adds four values per pass (`strata-gguf/tests/simd_parity.rs`), the GDP
  convolution runs lag by lag, and a token alone shares out its convolution channels and delta-rule heads on the side pool (S27-R024).
- **S27-R023 Exact `Q8_0` product on HIP.** The kernel reads its blocks as words, multiplies with the packed dot product and converts
  the block scales in hardware; the bits are the CPU's for every finite half-precision scale (`strata-hip/tests/rows_hip.rs`). The
  offload quantises from pinned host memory and its last kernels write into pinned host memory; a failed call waits for what it
  queued before the buffers are used again.
- **S27-R024 The side pool follows the thread setting.** The second pool of the mixers has half as many threads as there are
  workers (`--threads`, `model.threads` or the default), at most six, and does not exist with one worker, where its work runs on the
  calling thread. It comes on top of the workers. The defaults keep the size they had: 6 beside the 12 workers of an offload
  (S27-R015) and 4 beside the 8 of the CPU engine on the two-domain 16-core machine, 6 beside 32 unpinned ones. The `model loaded`
  log line gives `threads`, and for this model `side_threads` (0 is none); `strata bench` and `strata tune` print the workers only.
  Logits do not depend on either (synthetic models, 1 to 32 workers against the default, `strata-engine/tests/expert_threads.rs`;
  `strata-server/tests/load_log_threads.rs`). The speed at other counts than the defaults was not measured with this rule.

## Later steps (no requirements yet)

N1 exact device kernels, N2 whole-model device forward with experts on the CPU pool, N3 per-expert VRAM cache, N4 overlap, N5 host tiers and
the governor, N6 prefill, adaptive tier and speed pass, N7 selection and docs: see ADR 0058 D11.
