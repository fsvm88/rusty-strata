# S19: Vulkan device backend

Requirements of the device decode path: `crates/strata-vulkan` behind `strata-server/src/{device,device_seq,vulkan,vram_governor}.rs`
(feature `vulkan`, `--device vulkan|auto`; ADR 0047, ADR 0061). Kernels and architectures are described in
[vulkan-engines](../research/vulkan-engines.md), expert placement in [S08](S08-expert-placement.md) and ADR 0056. Ids
that are absent belonged to backends that no longer exist. **Not met:** marks a live requirement the code does not meet.

## Purpose and numerics

The CPU engine (`strata-engine`) is the reference. Activations stay on the device inside a token and layers or prompt
chunks are batched into few submissions, because a host round trip per operation loses to the CPU.

- S19-R010 (informative) "Relative error" below is norm-wise, `max|got - want| / max|want|`. Bit identity is required only
  where stated. A float-order difference of about 1e-7 can flip an activation quant or an expert route, so a fixed logit cap
  does not judge a device against the CPU on a large real file (the CPU engine alone moves its logits by up to 1.8e-1 on
  Qwen3-30B-A3B Q4_K_M when its layer inputs are perturbed by 1e-7). Judge by per-operation checks and by argmax agreement
  inside the flip bound `2 * rel * max|logit|`.

## Operations

- **S19-R002 Persistent device state.** Weights are uploaded once at load (`Q8_0` and `Q5_0` repacked to the aligned block
  layout, the K-quants as stored; routed experts may be loaded on demand into an expert cache); the KV cache stays on the
  device.
- **S19-R003 Device Q8_0 activation quantisation.** The row is quantised on the device exactly as
  `strata_engine::quant::quantize_q8_0` (quant words and binary16 scales bit for bit).
- **S19-R004 `Q8_0` matvec.** The exact kernel gives the CPU scalar kernel's bits.
- **S19-R005 RMS norm.** One row per workgroup, f32 sum of squares (the CPU sums in f64); relative difference below 1e-5.
- **S19-R006 RoPE NEOX.** Pairs `(i, i + n_rot/2)` with a host-computed angle table, rotated on the device; within 1e-6 of
  the CPU.
- **S19-R007 Decode attention with GQA.** One workgroup per query head reading KV head `h / (n_head / n_kv)` over the causal
  cells, `head_dim` up to 256; within 2e-4 of an f64 CPU reference.
- **S19-R008 Elementwise.** The residual add is bit-identical to the CPU; SwiGLU `silu(gate) * up` is within 1e-5.
- **S19-R009 Dense qwen3 layer.** The dense layer (norms, attention, SwiGLU, residuals) matches the CPU over 24
  teacher-forced tokens in F32 and Q8_0.

## Routed experts

- **S19-R013 Router logits.** The router is `[E][n_embd]` F32 and its logits are those of the CPU within one rounding.
  **Not met:** `matvec_f32_t` and `matvec_f32_router` reduce in their own order, about 2 ulp from the CPU
  (`conformance_kernels`), so a near-tie can select another expert than the CPU (route ids are not compared on the family
  engines).
- **S19-R014 Softmax, top-k, renormalisation.** For the same router logits, expert selection on the device returns the CPU
  order of `moe::top_k` (ties to the lower index), probabilities within 2e-5, and zeros for non-finite logits.
- **S19-R015 Indexed `Q8_0` expert matvec.** The kernel reads the selected expert ids from the router's buffer and each
  expert's matrix by device address; bit-identical to the plain exact kernel, with shared or per-slot activations.
- **S19-R016 Fused SwiGLU with `Q8_0` quantisation.** `silu(gate) * up` is kept as f32 and quantised in the same dispatch,
  bit for bit as S19-R003 quantises it.
- **S19-R017 Combine and shared expert.** `out = x1 + sum w_s d_s` in slot order, plus the sigmoid-gated shared expert where
  the family has one.

## K-quant and IQ kernels

The CPU reference is `strata_gguf::vecdot::vec_dot_scalar` on the activation the device quantised.

- **S19-R022 Device Q8_K quantiser.** Quants equal `strata_engine::quant::quantize_q8_k` bit for bit (a zero block
  included), `d` within 1e-5.
- **S19-R023 Integer form of the K-quant kernels.** Exact integer sums per sub-block; rows within 1e-5 of `vec_dot` for
  Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, IQ2_XXS and IQ3_XXS. IQ2_S, IQ3_S, IQ1_M and Q2_0 have no Vulkan K-quant matvec (the folded `qwen35` engine runs Q2_0 through its 2-bit
  kernels).
- **S19-R025 IQ2_S kernel.** The item is one 32-value sub-block, with the grid lookup and sign and scale handling of
  `vecdot::iq2_s_bsum_scalar`. **Not met:** there is no Vulkan matvec for IQ2_S (nor IQ3_S or IQ1_M; Q2_0 only in the folded
  `qwen35` engine); such a projection is refused.
- **S19-R026 Q4_K kernel.** One item per 32-value half-group with the six-bit scale and min of `get_scale_min_k4`; matches
  the CPU dot.
- **S19-R027 Q6_K kernel.** One item per 16-value group, six-bit values from nibbles and the two high bits, signed scale
  bytes; matches the CPU dot.
- **S19-R028 SwiGLU with Q8_K activation.** The fused kernel writes the same f32 activation and Q8_K block as the two-kernel
  path.
- **S19-R029 Weight kinds per role.** Each matrix role has its own accepted tensor types; the router is F32.
- **S19-R030 K-quant kernel parity shapes.** Every K-quant kind with a Vulkan matvec is within 1e-5 of the CPU at 1, 3, 7,
  10, 33 and 65,535 rows.
- **S19-R031 Stored bytes per weight.** Kinds kept as stored take their GGUF block bytes: `Q8_0` 1.0625, `Q2_0` 0.281,
  `IQ4_NL` 0.5625, `IQ2_S` 0.320, `IQ2_XXS` 0.258, `IQ3_XXS` 0.383, `IQ3_S` 0.430, `IQ1_M` 0.219, `IQ4_XS` 0.531,
  `Q4_K` 0.5625, `Q5_K` 0.6875, `Q6_K` 0.820 per weight.
- **S19-R033 Lookup tables of the IQ kinds.** IQ4_NL, IQ2_XXS and IQ3_XXS kernels read their tables from the
  `strata_gguf::vecdot` accessors (no copies in shader source) and match the CPU.

## Errors, loading and families

- **S19-R012 Failure modes.** No adapter is a typed refusal (`--device auto` runs on the CPU), a full context is the typed
  context-full error and a ranking of the wrong size is refused before any upload. A lost device is S19-R038.
- **S19-R035 Typed errors, no panics on the host path.** A range or shape a caller gets wrong is a `VkError` before anything
  is recorded.
- **S19-R037 Host pre-checks of sizes.** A buffer over `maxMemoryAllocationSize` or a binding over `maxStorageBufferRange` is
  a `VkError` naming both sizes, before the driver is called. Untested: the binding check (unreachable where the two limits
  are equal).
- **S19-R038 Device loss.** A lost device is a typed error, never a hang. An error naming `ERROR_DEVICE_LOST` unloads the
  server engine and drops its saved sessions; the next request reloads. **Bounded waits:** every wait for a submission
  gives up after 60 s and reports `ERROR_DEVICE_LOST` (a submission that is still running then is taken for hung). The
  card may still be using the command buffer, buffers and device of that submission, so from that moment the device is
  poisoned: nothing of it is freed, recycled or destroyed (it is leaked until the process ends), and every later
  submission or wait on it fails at once with the same error. **Not met:** there is no pre-call device check, and no test
  forces a real loss (the timeout is tested with an injected limit).
- **S19-R040 Device memory accounting.** Live and peak device bytes are counted for every device buffer (host buffers
  excluded) and released on drop.
- **S19-R041 One attention shape.** A layer whose attention tensors have another shape than the others is refused at open,
  naming the tensor.
- **S19-R042 Head and argmax.** The device engines return the logits row (or, S05-R014, its candidates) to the host sampler;
  the device argmax (MTP) takes the lowest index on equal values.
- **S19-R047 Architectures and validation.** A family engine loads through the CPU engine's own loader, so a file that loader
  refuses (another architecture included) is refused with its error.
- **S19-R048 Accepted weight types.** A tensor type outside the role's accepted list is refused naming the tensor, the type
  and the role.
- **S19-R049 F32 projections.** `F32` matrices are multiplied with no activation quantisation; a whole-model decode with F32
  weights is within 2e-4 of the CPU.
- **S19-R051 Tied head.** Without `output.weight` the head is the embedding table.
- **S19-R052 Architecture flags on the device.** RoPE style, QK norm, QKV biases and the shared expert follow each family
  (checked by whole-model parity of qwen2moe, mixtral and qwen3moe).
- **S19-R053 Budget before upload.** Before any device buffer, a lower bound of what the model needs on the card
  (non-expert weights as stored, without the draft block; the KV cache unless the heads differ by layer; one layer's
  routed experts) is checked against `device.vram_budget_mib` and the free memory above the floor, and a model over
  either is refused naming both figures (`auto` then takes the CPU). Not bounded: `deepseek4`, `deepseek41` (part of
  the work stays on the host) and `bailingmoe3` (its estimate was not added with S19-R192). **Not met:** it is a lower bound, not a plan of every buffer,
  so a model just over the card can still fail during its load.
- **S19-R056 Parity over greedy streams.** For `qwen3moe`, `qwen2moe` and `mixtral`, in F32 and quantised forms, 24 tokens
  teacher forced against the CPU: argmax agrees unless the CPU's top-two gap is inside the flip bound; F32 logits within 1e-3;
  quantised within 5e-2 on every token with at most 2 of 24 above 2e-2. **Not met:** IQ2_S projections, F16/BF16 routers and
  the comparison of F16/BF16 norms and embeddings (below). In `conformance_engines`, F32, Q8_0 and
  Q4_K weights and F16/BF16 projections and experts pass (worst `qwen2moe` BF16, 4.7e-3; F16 sits at 1e-4 to 9e-4, cause not
  established). IQ2_S projections are not built, F16/BF16 routers are refused, and F16/BF16 norms and embeddings are not
  compared.
- **S19-R059 Synthetic corpus parity.** The same three families over at least 6 prompts of at least 16 steps each, with a
  reset between prompts on one engine, within the bounds of S19-R056 per prompt. Argmax and the 5e-2 cap hold on every token.
  **Not met:** `qwen3moe` Q8_0 has 4 tokens of one prompt between 2e-2 and 2.6e-2 where 2 are allowed (cause not
  established).
- S19-R072 (informative) A position past the context is the typed `EngineError::ContextFull`.

## Embeddings and tied heads

- **S19-R075 Embedding rows of K-quant tables.** The row is read on the host through the CPU engine's dequantiser, bit-equal
  to `dequantize_row` for Q4_K, Q5_K and Q6_K.
- **S19-R076 Tied K-quant head.** A tied table of a K-quant kind is the head, as the integer matvec of that kind on the
  table's own bytes. Tied Q4_K, Q5_K and Q6_K heads match. **Not met:** tied Q2_K and Q3_K heads have no matvec and are
  refused.
- **S19-R078 Model parity with a K-quant table.** Synthetic `qwen3moe` files with a `Q4_K` or `Q6_K` table, tied and untied,
  decode within the bounds of S19-R056.
- **S19-R100 Embedding rows of the IQ and Q2_0 tables.** As S19-R075 for `Q2_0`, `IQ4_NL`, `IQ4_XS`, `IQ2_S`, `IQ2_XXS`,
  `IQ3_XXS`, `IQ3_S` and `IQ1_M`.
- **S19-R102 Mixed-kind shared expert.** The three shared-expert matrices each keep their own weight and activation kind.

## qwen4exp and qwen35moe

- **S19-R061 CPU partial forward (`strata-engine`).** For `qwen3moe`, `qwen2moe` and `mixtral` the one-token forward splits
  into `embed`, `forward_layers(range)` (which does not advance the position) and `head`, bit-identical to `forward`.
- **S19-R087 Split forward of the recurrent models.** `qwen4exp` and `qwen35moe` split the same way into embedding (with PLE),
  a layer range and head, bit-identical to `forward` at every split.
- **S19-R089 BF16/F16 matrices.** A BF16 matrix reaches the device as the exact f32 values of its stored halves.
- **S19-R090 Delta-net mixer on the device.** The delta-net layer is within 2e-4 of the CPU, state included.
- **S19-R091 Gated attention on the device.** The gated-attention layer is within 2e-4 of the CPU.
- **S19-R092 MoE block on the device.** Router, routed experts and combine are within 2e-4 of the CPU.
- **S19-R093 qwen4exp layers from a GGUF.** Delta-net and gated-attention layers with hyper-connections and MoE load with the
  engine's hyperparameters; teacher-forced decode stays within 5e-2 of the CPU (1.2e-1 with sparse attention) on synthetic
  files.
- **S19-R094 qwen4exp split between device and CPU layers.** A leading prefix of layers runs on the device and the rest on
  the CPU, within the bounds of S19-R093. **Not met:** there is no layer split on Vulkan; every layer runs on the device and
  only routed experts may run or stay on the host (expert cache, CPU expert pool).
- **S19-R095 qwen4exp in the server.** `VulkanBackedEngine` serves `qwen4exp` with the CPU engine's greedy tokens.
- **S19-R097 PLE block on the device.** The per-layer-embedding block runs on the device at whichever layer the file names;
  its rows are bit-identical between chunk and single-token runs.
- **S19-R098 One qwen35moe layer from a GGUF.** Each MoE, delta and attention layer is within 2e-4 of the CPU.
- **S19-R099 qwen35moe in the server.** `VulkanBackedEngine` serves `qwen35moe` with the CPU engine's greedy tokens (its experts
  sit in a resizable pool, S19-R172; the rest is on the device).

## Device selection

- **S19-R068 Config and option.** `--device cpu|auto|vulkan` on `strata serve` and `strata launch`, and the config keys
  `device.kind` (same names; default `cpu`) and `device.vram_reserve_mib` (a whole number; default 1,024 MiB). The command
  line overrides the file; other values are refused naming the key or flag. Untested: the reserve's default and the
  precedence.
- **S19-R069 Selection policy.** `cpu` never probes the device. `vulkan` builds the device engine or refuses with one reason.
  `auto` falls back to the CPU engine and reports the reason. Every refusal that needs no device is made first. Untested: the
  log line and the check order.
- **S19-R070 Architectures on the device.** The device path serves `qwen4exp`, `qwen35moe`/dense `qwen35`, `qwen3moe`/dense
  `qwen3`, `qwen2moe`, `mixtral`, `gpt-oss`, `deepseek2`/`deepseek32`, `deepseek4`/`deepseek41`, `gemma4`, `nemotron_h_moe`,
  `lfm2moe`, `granitehybrid`, `bailingmoe3` and the Hadamard-folded `qwen35`; `nemochonk` goes through the matvec offload
  ([S27](S27-nemochonk-hip.md)). Another architecture is refused by name.
- **S19-R071 Budget and placement.** The device allocation fits the free device memory less `device.vram_reserve_mib`;
  `vulkan` refuses with the bytes needed and the budget, `auto` falls back. **Not met:** only the `qwen4exp` expert cache
  (S19-R149), the expert pools (S19-R174) and the `nemochonk` store are sized against free memory; dense models and the
  engines without a pool upload the whole model and fail if the allocation does.
- **S19-R073 Refused on the device.** An option the device engine does not implement is refused naming it, never
  approximated: a KV format other than f32 (`qwen4exp` and folded `qwen35` also take f16, int8, q4_0 and k8v4),
  `device.kv_resident` outside S19-R195, `--mtp` outside `qwen4exp`, rope scaling, and the governor on an engine with neither the
  `qwen4exp` expert cache nor an expert pool.
- **S19-R117 `auto` order (ADR 0026, ADR 0061).** `--device auto` tries the Vulkan engine, then the CPU engine. Each backend
  tried and skipped is listed in order with its own reason; the CPU choice's reason is the last refusal. `--device vulkan`
  never falls through to the CPU.

## Sequences, sessions and slots

- **S19-R065 Device loss and fallback.** A device loss inside a sequence is not returned to the caller: the history is
  replayed on the CPU engine and the sequence continues there. **Not met:** the request fails and the engine reloads on the
  next one (S19-R038).
- **S19-R101 Prefix reuse by rollback.** Models whose state is only KV caches (`qwen3moe`, `qwen2moe`, `mixtral`) reuse the
  longest common prefix by rolling the position back, always feeding the last prompt token, and report it as `cached_tokens`.
  **Not met:** the Vulkan sequence treats every model as recurrent (no `truncate_to`), so reuse is S19-R105. The rollback
  branch of `device_seq.rs` is exercised only by its mock.
- **S19-R103 Slot save and restore on the device engines.** A slot saved by a device engine restores and re-saves to the same
  bytes, in the CPU engine's slot format (S10-R004).
- **S19-R104 Slot save and restore on the recurrent device engines.** Delta state, KV cells and PLE history are read back and
  uploaded again; a restored slot re-saves to the same bytes.
- **S19-R105 Saved sessions and prefix reuse.** The server keeps up to `SNAPSHOT_ENTRIES` (6) sessions in memory, oldest
  evicted first once the entries or the byte budget (S19-R119) are over. A session is the slot bytes keyed by the token ids
  it covers, saved at the prompt end, the reply end and a `strata_prefix` pin. A request reuses the live sequence when it is a
  strict prefix of the prompt, else the longest saved session that is a prefix (one covering the whole prompt starts the reply
  from its stored logits), else it resets. `cached_tokens` reports the reused length. A restored slot file also becomes a
  session; `unload` drops them; a failed sequence is never reused.
- **S19-R118 Turn-boundary session.** A recurrent sequence saves one more session at the last turn marker of the prompt
  (S10-R008), which is what the next turn repeats, when the request has `checkpoint` on, the marker is past the reused length
  and at least `DEVICE_TURN_MIN` (256) tokens in, and is not the last token. A `strata_prefix` pin wins. With a boundary
  session neither the prompt-end nor the reply-end session is kept. Text never changes (S10-R001).
- **S19-R119 Session budget.** The byte budget of saved sessions is `STRATA_SNAPSHOT_MIB` when set, else a quarter of
  `MemAvailable` clamped to 1..8 GiB. A save that would not fit is skipped.
- **S19-R125 A session saved on the prompt path is encoded beside the rest of the request.** The state is read at its point
  and encoded on a worker thread while the request goes on. The bytes reach the session cache in the order read, also when the
  request fails or is cancelled. An engine without a split read encodes at once.
- **S19-R126 A packed KV cache is saved as stored.** With `f16`, `int8` or 4-bit device KV the slot carries the rows as
  packed, and the restored sequence continues bit for bit.

## Prefill

- **S19-R106 Chunked prefill.** A chunk of prompt tokens gives the token-by-token logits (within 1e-4) and the same positions
  and state.
- **S19-R107 Tiled matvec kernels.** A chunk's row of a tiled matvec is bit-identical to the one-token kernel.
- **S19-R108 Chunk-shaped layer path.** The batched row kernels of the chunk path are bit-identical to their single-token
  forms.
- **S19-R194 Tiled k-quant prompt product.** Where the shared layer path (`matvec_rows`, `matvec_rows_shared`) multiplies
  4 or more rows by a k-quant matrix (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ4_NL`, `IQ2_XXS`, `IQ3_XXS`, `Q2_K`), one
  dispatch of `kquant_matvec_tiled` decodes each weight item once for up to 8 rows. Every row is bit-identical to the
  one-token kernel (S19-R107), for every row count, and nothing past the last row is written. Fewer than 4 rows run
  `kquant_matvec_t`. A cooperative-matrix product on weights rounded to f16 is not used here: it cannot give the same
  bits. GLSL, by the integer dot product exception of ADR 0061.
- **S19-R109 Prefill parity.** The chunk path gives the token path's last logits within 1e-4 (not bit for bit).
- **S19-R193 Chunked prefill of the one-row engines.** `gemma4`, `lfm2moe`, `granitehybrid` and `nemotron_h_moe` take a
  prompt in pieces of at most 64 rows, and report that as their prefill piece, so the governor still acts between pieces
  (S19-R159). A piece of one row records exactly the one-token work. A piece gives the token path's logits within 1e-4
  (S19-R106) with the same positions and state: attention caches and sliding window, convolution window and recurrent
  state carry over from piece to piece, and a slot saved after it restores. Every scratch buffer is shared by the layers
  and sized once at load. The pool's size never changes the bits (S19-R173), a pool too small for the routed experts runs
  them in batches, and a route that names an expert twice for one row fails the piece. A failed piece does not advance
  the position; the in-place recurrent state of the layers already run is not rolled back (as for a failed token), and
  the sequence is not reused (S19-R105). Real-file figures: `research/vulkan-engines.md`.

## Sparse (QSA) attention

`qwen4exp` sparse layers select the CPU engine's cells (S04-R060/R061).

- **S19-R110 Indexer weights and caches on the device.** A sparse layer's indexer is uploaded per layer and its pooled keys
  match `strata_engine::qsa` within 1e-4.
- **S19-R111 Selection on the device.** The device selects exactly the CPU's cells.
- **S19-R112 Sparse attention on the device.** Masked attention over exactly the selected cells; within 2e-2 of the scalar
  kernel.
- **S19-R113 Sparse attention bounds.** Pooled keys within 1e-4, selected cells equal, and a sparse synthetic file decodes
  past the dense budget within the bound of S19-R093.
- **S19-R123 A prompt chunk across the indexer windows.** In a chunk that crosses a layer's dense width
  (`top_k + ratio - 1`), rows inside it stay dense and the chunk's block and key counts follow from its position. Untested:
  that a straddling chunk equals chunks cut at each window.
- **S19-R168 QSA cell selection is a radix select.** `qsa_select` selects in O(blocks) and returns the CPU's cells at every
  budget edge.

## Speculation

- **S19-R114 Window logits.** A verify window returns the logits after every token, row after row, and advances the sequence
  exactly as feeding the tokens one by one would. **Not met:** only the Bonsai engine has a window pass; the other engines
  feed the window token by token (`VkEngine::window`), so the rows are returned but nothing is batched.
- **S19-R115 Server device speculation.** With `model.lookup_draft` / `--lookup-draft` above 0 the server's decode loop drafts
  by prompt lookup on every device architecture and verifies with windows. A rejected round restores the device rollback point
  (`qwen4exp`, folded `qwen35`) or a full state snapshot. Text never changes (S06-R001/R002). `qwen4exp` also drafts with MTP;
  the draft head runs on the CPU.
- **S19-R116 Tests.** With drafts on, the emitted tokens equal those with drafts off and the CPU engine's
  (`strata-server/tests/vulkan_*.rs`), the rejected-draft path runs, and an MTP file is refused outside `qwen4exp`. Untested:
  MTP with a separate `--mtp` draft file on a real model.

## VRAM governor and expert host cache

For the `qwen4exp` expert cache; `nemochonk`'s store is in [S27](S27-nemochonk-hip.md).

- **S19-R149 The VRAM governor's switch and sizing (ADR 0056).** `device.vram_governor` (for `qwen4exp`, unset: on whenever a
  per-expert placement is set, `device.expert_profile` or `device.expert_adapt_every`, and `true` without one is refused;
  the engines with an expert pool are on when unset (S19-R174); `true` on any other engine is refused; `false` opts out) sizes the expert cache from `device.vram_reserve_mib`: free minus reserve minus the non-expert
  bytes, capped by `device.expert_cache_mib` (then a ceiling) and the experts' total, never negative. Untested: the
  on-by-default rule and the refusal of `true` without a placement.
- **S19-R150 The settle after a load.** With the governor on, a load ends by measuring free memory and resizing: below the
  reserve the cache shrinks by the shortfall; above it grows up to the ceiling, by at least 64 MiB. Untested: that the load
  ends with it, and a failed settle.
- **S19-R151 Grow order.** A grow loads non-resident experts in the global order (count descending, then layer, then expert),
  not a layer at a time.
- **S19-R152 Re-preload after a shrink.** With the host expert cache on, a resize that freed device bytes stages the demoted
  experts in the host cache before it returns.
- **S19-R153 A governed load warms the device up before the settle.** One prompt piece and one decode step, then a reset, so
  memory allocated on first use is on the card when the settle measures it. **Not met:** there is no warm-up.
- **S19-R155 Device allocations after load are counted.** An allocation after the warm-up outside a declared resize is counted
  and logged. **Not met:** late allocations are not tracked.
- **S19-R156 `POST /v1/vram` under the governor.** The new reserve resizes the `qwen4exp` expert cache in place, and the text
  stays the same. Untested: the reply of an unloaded engine.
- **S19-R157 The between-requests governor policy.** `vram_governor::Governor::observe` returns shrink, grow or hold: below
  the reserve it shrinks by the shortfall at once, even within the 5 s after one of its own resizes, during which it otherwise
  holds. A grow needs `free - reserve` above the margin (512 MiB plus two standard deviations of other programs' use) for 30 s,
  is at most 512 MiB and at least 64 MiB, within the ceiling.
- **S19-R158 Governor tick.** With the governor on, a tick that finds the card short of the reserve shrinks the expert cache at
  once and counts the resize. Untested: the 2 s thread, its skip while a request runs, and the grow back.
- **S19-R159 The in-request guard.** While a request runs, a pass boundary (before a decode step or a prompt piece) that
  finds free memory under the reserve shrinks the expert pool by the shortfall, keeping the reply's text. With the
  governor on, every engine with an expert pool does this, `qwen4exp` included. It looks at most every 250 ms, never
  grows (growing stays with the between-request tick), and holds the configured reserve only: the prompt headroom of
  S19-R158's reserve is what the running request itself uses. It does not refill the host expert cache mid-request. A
  resize that fails is logged and the request goes on.
- **S19-R178 Every device-local allocation is admitted** (ADR 0066). Before it allocates from a device-local heap the
  engine reads the card's free memory and refuses, with the typed out-of-memory error, what would leave less than the
  floor (768 MiB; `STRATA_VRAM_FLOOR_MIB`, at least 256). No free figure means refusal. A filling expert pool stops at
  a refusal and keeps what it has. Card runs: ADR 0067.
- **S19-R179 Pooled experts live in slabs** (ADR 0066). The shared expert pool puts an expert's matrices in one slot of a
  slab (128 MiB, one expert shape a slab, each matrix its own buffer at an offset) and evicts whole slabs, coldest first,
  when it shrinks, so the memory returns to the card. Card runs: ADR 0067.
- **S19-R160 A governed load counts the KV cache of its context.** The load's fixed bytes include a KV estimate (attention
  layers x KV heads x (key + value) x element bytes, plus indexer keys), scaling with context and format. Untested: the
  recurrent-layer exclusion and the fixed allowance.
- **S19-R162 A swap pass stages its demoted experts from the device, not the file.** A demoted expert is copied from its device
  slot into the host cache before the slot is overwritten. **Not met:** the Vulkan cache has no device-to-host copy on a swap.
- **S19-R170 Host-cache staging.** An expert the preload stages in the host cache holds the GGUF bytes of its three matrices.
- **S19-R171 A host-cache miss never evicts an expert the running layer reads.** The LRU keeps the layer's experts and grows
  past its ceiling when it must.
- S19-R142 (informative) The host cache is an LRU under a soft and a hard ceiling that follows the hit rate
  (`qwen4_host_cache.rs`).

## Expert pools of the other MoE engines (ADR 0063 part 2)

- **S19-R172 Routed experts live in a resizable pool.** A Vulkan MoE engine holds at most the pool's budget of expert
  bytes and loads a routed expert that is not resident before it runs it; a step or chunk that needs more than fits runs
  in batches. A budget below one expert still holds one. A `gpt-oss` MXFP4 stack holds at least one slot per layer.
  A resize that fails leaves a pool that still computes the same rows and takes the next resize.
- **S19-R173 The pool's size never changes the logits.** Full, at its smallest, and after a shrink and a grow give
  bit-identical rows (`engine_contract.rs`, every pooled engine, synthetic models). `deepseek2`/`deepseek32` with
  shader-routable experts and `gpt-oss` MXFP4 are the exception: a full pool routes in the shader and a smaller one on the host, and the two
  differ. Sizes on the same path are bit-identical (checked on the real V2-Lite file too); across the paths the synthetic
  models agree within 2e-5, but on the real Q4_K_M file the logits differ by up to about 1 relative and greedy text can
  change (there both paths are about equally far from the CPU engine).
- **S19-R174 A load sizes the pool from measured memory.** After the other weights, the KV cache and the scratch buffers,
  the pool takes what is free less `device.vram_reserve_mib` (raised to the floor and slack, S19-R186), capped by
  `device.expert_cache_mib` and `device.vram_budget_mib`. `device.vram_governor = false` without a byte limit loads every
  expert the card admits.
- **S19-R175 A model that cannot give memory back warns.** A dense model, or an engine without a pool, that looks larger
  than the free memory less the reserve logs the figures and tries to load; an allocation that would cross the floor is
  refused (S19-R178) and fails the load. An explicit `device.vram_budget_mib` is
  still refused for them. Untested: the warning on a real load (its rule has a unit test).

## Host-side rules

- **S19-R143 Fused delta head gate.** The fused delta-rule head gate writes the same output, Q8 words and scales as the
  separate kernels.
- **S19-R147 Fused hyper-connection up matvec.** The fused up matvec and gate equals silu, quantise, matvec and gate run apart.
- **S19-R163 The sampler's per-token pass.** The vectorised finite and argmax passes return the plain loop's result, ties,
  NaN, infinities and signed zeros included.
- **S19-R164 An idle CPU expert pool stays parked** (`strata-engine/src/spin_pool.rs`). A thread that wakes without work
  parks again at once; only work restarts the spin window.
- **S19-R166 Streamed PLE rows are positioned reads, cached ones inline** (`PleTable`, `read_tensor_range` /
  `try_read_tensor_range`). The reads return the mapped bytes for owned and file-backed sets. Untested: that the PLE gather
  drops no mapping and reads cached rows inline.

## Making room (ADR 0067)

- **S19-R180 A refusal carries the missing bytes.** The typed out-of-memory error says how many bytes would have had to be
  free beyond what was. Card runs: ADR 0067.
- **S19-R181 Freed memory is waited for.** Before it asks again after freeing, the engine waits until the free figure shows
  it, 2 s at most.
- **S19-R182 Card memory for staging falls back.** A refused host-visible allocation on the card's heap is made in host
  memory instead. Untested on a card: the fallback to host memory.
- **S19-R183 `qwen4exp` resizes stay usable.** A shrink frees whole segments until the target is met, never below the
  slots a layer needs. A grow or rebuild that is refused keeps the segments that fit. Card runs: ADR 0067; a refused grow or rebuild is untested on a card.
- **S19-R184 `gpt-oss` stacks give way.** A resize, shrink or grow, that cannot hold both stacks of a layer frees the old
  stacks of that layer and of those still to be resized first (until 2027-01-02 only that layer's, which could leave
  every later request failing). A
  refused size is retried with fewer slots; every layer always has a stack. Card runs: ADR 0067; freeing first is tested on a card with injected refusals only.
- **S19-R185 A miss makes room.** A routed expert that cannot be allocated evicts experts the step does not read, whole
  slabs first, and is loaded again; a batch that does not fit beside itself runs in halves. Tested on a card with a raised floor and a synthetic model, and seen on real Qwen3.6-35B under a second process's memory
  (ADR 0067); a batch run in halves is untested there.
- **S19-R186 Sizing keeps the floor.** What sizes a buffer or a pool against free memory keeps the floor, and 256 MiB of
  slack for what follows (the slack is not measured). A configured reserve below that is raised. Card runs: ADR 0067.
- **S19-R187 A shrink starts from what is held.** The governor takes a shortfall off the memory the pool holds, not off
  a budget it has not filled. Card runs: ADR 0067.

- **S19-R188 An allocation is checked again.** One that leaves the card below the floor is given back and refused.
  Untested: on a card.

- **S19-R189 The card's total is the heap's size**, not the driver's budget, which RADV already reduces by other
  programs. What they hold, which the grow margin watches, is the total less the free figure less this process's bytes.

- **S19-R190 Dense weights share slabs.** A weight under 64 MiB is bound beside others in a slab (1 MiB, doubling up to
  128 MiB); a larger one, or one whose slab the floor refuses, is its own allocation. A slab goes with its last buffer.
  Real `qwen3` 4B, `qwen35` 9B and Bonsai 27B (2027-01-02): the same replies as before, decode the same or up to 13%
  faster (two alternations). The number of allocations on a real file was not counted.

- **S19-R191 A token routed on the card is one submission.** `qwen3moe`, `qwen2moe` and Mixtral decode a chunk of one
  row in one submission when every expert is resident (checked per token) and every routed expert matrix is `Q8_0`,
  `Q4_K`, `Q5_K`, `Q6_K` or `IQ4_XS`, with one kind and shape across the experts of a layer (ADR 0064, step B). The
  experts are read through their device addresses, selected by the ids the router wrote; the address table is rebuilt
  after the pool changes. Anything else (a pool short of one expert, `F32`, `IQ4_NL`, `Q2_K` and the other kinds,
  no buffer device address, a prompt chunk) takes the host-routed path. The host-routed token reads its k-quant experts
  with the same id-indexed kernel (the ids written by the host), so the pool's size does not choose the kernel; logits
  are bit-identical between the two. The
  route counts, hits and recency of every layer are recorded after the token; a token that fails, including one whose
  route repeats an expert, does not advance the position. The command buffer is recorded again for every token.
  Real-file figures: `research/vulkan-engines.md`.
- **S19-R192 `bailingmoe3` runs a token on the card with one wait per routed layer.** A decode token is `1 + routed
  layers` submissions when every routed expert is resident (more only by expert batches). The KDA convolution window and
  state and the MLA latent caches live on the card; the host keeps a copy of each new latent row, and `state()` and slot
  files read the KDA state back. Slot files do not change. The per-head MLA matrices are multiplied by the shared matvec
  kernels, so their activations are rounded as the CPU engine rounds them. Routing is `route_ds2`. `open` refuses, by
  name, what the kernels cannot run: a KDA head wider than 256, an MLA cache row (`kv_lora + rope`) above 576, more
  than 256 experts, more than 16 used or 16 kept groups, more than 64 groups, groups of fewer than 2 experts.

- **S19-R195 Resident KV window.** With `device.kv_resident = N` below the context, `qwen3`, `qwen3moe`, `qwen2moe`
  and Mixtral keep K and V of all cells in host memory (never a device-local type), the newest `N` a layer in a ring on
  the card, and one staging pair of `context - N` cells into which a layer's older cells are copied before its attention
  (ADR 0068). Logits are bit-identical to the full cache's at every position, after a slot restore to a shorter or longer
  state, after a reset and after a failed submission; slot files are byte-identical and move between windowed and full
  engines. `N >= context` is the full-cache path. `N = 0` and any other architecture are refused by name. The KV bytes
  reported are the ring's cells as device and the sequence's cells as host. Real `qwen3-4b`: the same reply, less card
  memory, slower decode (ADR 0068, "Real file").

- **S19-R196 Missed routed experts on the CPU (opt-in).** With `STRATA_VK_CPU_MISSES=1` (default off), a `qwen3moe`,
  `qwen2moe` or Mixtral decode token (a chunk of one row) on a pool that does not hold every routed expert of a layer
  does not load the missing ones: the host computes their SwiGLU feed-forwards from the file with the CPU engine's
  kernels while the card computes the resident ones, and the layer's submission waits on a host event before copying
  the CPU rows into its combine. The mode is off for a file with any routed expert matrix that is not `Q8_0`, `Q4_K`,
  `Q5_K`, `Q6_K` or `IQ4_XS` (the file's type, not the card's form), for a dense model, and for prompt chunks, which
  load experts as before; a full pool routes on the card as before (S19-R191). **Not bit-identical** to the card:
  SwiGLU differs by up to 1e-5 (S19-R008) and K-quant rows by up to 1e-5 (S19-R023), so with the mode on the logits
  depend on which experts are resident; parity against the CPU engine is held to S19-R056's bounds. Because a decode
  token then loads nothing, every 16 such tokens up to 16 hotter experts are swapped in between tokens (both numbers
  chosen, not measured). Counted since the load: layer steps that ran this way or could have, routed experts in them,
  experts the CPU computed, and the CPU's wall time (`CpuPoolCounts`, in the engine's metrics). On the card (2027-01-02,
  `qwen3moe` 30B, three alternations): 49.8-51.9 tok/s off against 47.9-50.7 on, 7% of routed experts on the CPU, another
  reply. No gain, as audit M6 predicted; it stays off.

## Real-file evidence

- S19-R079 (informative) Real-file parity: teacher-forced greedy agreement with the CPU engine, per S19-R010.
- S19-R083 (informative) Real-file acceptance. S19-R083 (a): a per-layer check on the device's own inputs (the CPU side is the
  layer probes, `strata-engine/tests/layer_probe.rs`). S19-R083 (b): the argmax rule of S19-R010. S19-R083 (c): the logit
  error judged against the CPU engine's own sensitivity to float-order noise (`moe_trio`).

Figures and open limits per model are in [vulkan-engines](../research/vulkan-engines.md).

## Tests

`crates/strata-vulkan/tests` (kernel and engine parity; `conformance_kernels`, `conformance_engines`),
`crates/strata-server/tests/{device_select,vulkan_*}.rs`, and `device_seq.rs` unit tests. Device tests print `SKIP` and pass without
a suitable device; a skip is not a pass.
