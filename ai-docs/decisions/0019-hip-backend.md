# ADR 0019: the HIP (ROCm) backend

Status: **superseded by ADR 0061** (retired 2026-12-31: `strata-hip`, feature `hip`, `--device hip` and the HIP-only
tools and options were removed). The historical text below records what was built and measured on HIP.
The scope was all five shipped architectures — `qwen3moe`, `qwen2moe`,
`mixtral`, `qwen35moe` and `qwen4exp` — on an AMD GPU (layer/device-layer split to fit a budget), with the CPU reference's
arithmetic orders, strict parity tests on the synthetic fixtures and real-file runs on Qwen3-30B Q4_K_M, Qwen1.5-MoE
Q2_K, Mixtral-8x7B Q2_K, Qwen3.6-35B IQ2_M and the Swift IQ2_XS pack under the 6 GB cap; the remaining device features of
S19 (batched prefill, speculation, slots) are not part of this slice.

## Switching build modes (2026-12-27, S11-R013)

Rebuild the kernel archive from scratch in both modes. Cargo can reuse `OUT_DIR` after `ROCM_PATH` changes. `ar crs` replaces named members but keeps omitted ones: a stub followed by a native build left `stub.o` first and every device test skipped. Check the archive membership against the selected build mode.

## Context

`strata-gpu` is the wgpu/Vulkan device path (ADR 0009/0014/0015). It covers every shipped architecture, but it is a
portable backend, not the native AMD path: the upstream project's HIP build (`build-hip/`, `src/kernels/cuda/*.cu`
through `include/strata/hip_compat`) is a large, tuned kernel set. This machine has ROCm 7.2, `hipcc` and a gfx1201
card (RX 9070 XT, 16 GB), so a native backend can be built and measured here.

The upstream quantised matvec kernels are MIT and already written against the CUDA runtime behind a HIP compatibility
layer; they compile for gfx1201 unchanged. They are the fast path for every GGUF kind that has a kernel. The model graph
kernels (norm, rope, attention, router, SiLU) are small and were written here, with the CPU engine's exact orders
(S17c-U12), so a whole-model comparison can be strict instead of tolerance-bounded.

## Decision

**1. `strata-hip` is a separate optional crate** (like `strata-gpu`), with `strata-server/hip` and `strata-cli` feature
`hip`. A build without ROCm's `hipcc` compiles `hip/stub.c` instead: the API exists and every call reports
`HipError::Missing`, so the workspace builds everywhere. `--device hip` is an explicit choice; `auto` remains the wgpu
path's auto.

**2. The vendored kernels are the upstream Strata sources, unchanged, under MIT.** `hip/native_mmvq.cu`,
`hip/iq_kernels.cu`, `hip/s26_tsum.cuh`, `hip/include/strata/kernels/*`, `hip/include/strata/hip_compat/*` and
`hip/ggml/ggml-common.h` are copied from the read-only upstream checkout; `hip/README.md` and
`THIRD_PARTY_NOTICES.md` carry the attribution. `kernels.hip` is ours.

**3. The exact path is the CPU's arithmetic, not an approximation.** Q8_0 matvec: 8 exact lane sums of four products per
block, one fma per lane per block, ggml's `hsum_float_8` reduction. F32/F16/BF16 matvecs: 32 elements into four 8-lane
fma accumulators, ggml's reduction and the two compiled leftover forms. RMS norm accumulates in f64; QK norm + NEOX rope
use the fma forms; attention is one f32 dot per output dimension; softmax/SiLU use the `ggml_v_expf` polynomial per
8-group with a libm tail; the router is softmax + top-k with the CPU's tie order and normalisation floor. The whole-model
synthetic Q8_0 test is therefore **bit-identical** to the CPU engine (0 differing logits).

**4. The first slice is all five architectures, layer-split, one sequence.** `HipQwen3Moe` uploads every tensor of the first
`split` layers once, allocates their KV caches at the requested context, and runs one token at a time; the remaining
layers and the head run on the CPU reference (`forward_layers` + `head`) against the same GGUF, and the device's
residual stream crosses the bus once per token. `plan_split` chooses the largest prefix whose weights fit the free
memory minus `device.vram_reserve_mib`, capped by `device.vram_budget_mib`, with the embedding table and a 64 MiB scratch
allowance counted. F32/F16/BF16/Q8_0 and the K-quants (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K) run on the exact path — the
Q8_K activation quantiser and the block integer sums are ported, so their matvecs are the CPU's (bit-identical to the
CPU's scalar/AVX2 kernels on the blocks tested); IQ2_XXS and IQ3_XXS are ported the same way (the Qwen3.6 pack's expert
kinds), and IQ4_NL/IQ4_XS/Q2_0 use the vendored native kernels (Q8_1 activations, tolerance-bounded). The embedding gather runs on the device for F32/F16/BF16/Q8_0 and as one host-dequantised row per
token for every other kind (no second full table). Other kinds, rope scaling and the server features listed below are
typed refusals, not silent fallbacks. The architecture differences are the engine's: `qwen2moe`'s QKV biases, shared
expert and unnormalised top-k; `mixtral`'s NORM rope, optional biases and renormalised top-k; `qwen35moe`'s alternating
GDN layers (causal conv, L2 norms, delta-rule recurrence, gated head norm) and gated full-attention layers (QK norm, RoPE
on the first `n_rot` dimensions, sigmoid output gate, text imrope sections), with the renormalised shared-expert MoE;
`qwen4exp`'s hyper-connection mix/combine, sigmoid-gated delta net, gated attention, MoE and dense attention (the PLE layer
and the head run on the CPU in this slice, and the context is refused past the indexer's dense-equivalent budget).

**5. Server scope.** `HipEngine` implements the same `Engine` trait: tokenizer/template, prompt reading, greedy or
sampled decoding with the engine sampler, stop ids, context-full errors, load/unload. It refuses speculation, MTP, prefix
cache, slot files, a KV window, an expert cache and rope scaling — each is a typed `--device hip` refusal. Requests are
serialized by a mutex.

## Evidence (RX 9070 XT, gfx1201)

- `crates/strata-hip/src/lib.rs`: device open/info; buffer round trip; exact F32 and Q8_0 matvecs bit-identical to
  `strata_engine`'s kernels.
- `crates/strata-hip/tests/qwen3moe_hip.rs`: whole-model Q8_0 **bit-identical** to the CPU engine over a prompt plus six
  greedy tokens; F32 4.6e-7 relative; tied head + F16 norm/router 1.7e-7; every vendored kind within 6.8e-3 on a 256x256
  matvec.
- `crates/strata-hip/tests/qwen3moe_real_hip.rs` (ignored, hand-run): the real **Qwen3-30B-A3B Q4_K_M** file, layer-split
  under 6144 MiB, puts **15 of 48 layers** on the device and runs the same five-token prompt as the CPU oracle:
  **top-1 5/5**, worst relative **5.656e-2 = 0.68x the file's own 8.309e-2 CPU float-order floor** (the S17b noise
  measurement), in 6.1 s including the load.
- `crates/strata-hip/tests/moe_real_hip.rs` (ignored, hand-run): **Qwen1.5-MoE-A2.7B Q2_K** puts **24 of 24 layers** on
  the device under 6144 MiB, **top-1 5/5**, worst **7.710e-2 = 0.78x the file's 9.835e-2 CPU floor**; **Mixtral-8x7B
  Q2_K** puts **11 of 32 layers** on the device, **top-1 5/5**, worst **6.210e-2 = 0.34x the file's 1.804e-1 floor**.
- `crates/strata-hip/tests/qwen35_real_hip.rs` (ignored, hand-run): the real **Qwen3.6-35B-A3B IQ2_M** file puts
  **21 of 40 layers** (GDN and attention mixed) on the device under 6144 MiB; teacher-forced on the five-token CPU oracle
  prompt: **top-1 5/5, worst 4.999e-2**. The qwen35 model is numerically sensitive (the CPU-vs-llama layer oracle's
  worst is 6.94e-2), so no self-generated text-equality claim is made on this pack.
- `crates/strata-hip/tests/qwen4_real_hip.rs` (ignored, hand-run): the real **Swift IQ2_XS** pack (68 GB, two shards)
  puts **7 of 48 layers** on the device under 6144 MiB, the PLE layer and the hyper-connection head among them;
  teacher-forced on the five-token CPU oracle prompt: **top-1 5/5, worst 1.1418e-1 = 0.32x the pack's own 3.62e-1 CPU
  float-order floor**. The same test file also has a hand-run prompt **past the indexer's dense width** (2060 tokens; the
  width is `2048 + 4 - 1 = 2051`): the indexer's projections, pooling, norm/rope and block scores are device kernels, the
  shared `selection` picks the cells from the downloaded scores, and the device attention masks to them. The server loads
  the same pack and reports `qwen4exp 7 of 48 layers`.
- `crates/strata-hip/tests/qwen4_synth_qsa.rs`: a synthetic `qwen4exp` with `top_k = 4` and `ratio = 4` (dense width 7)
  runs all four layers, the PLE block and the device head: eight tokens, **top-1 8/8**, worst relative 1.2816e-1 (the
  native IQ4_XS tolerance), and the QSA selection fires at position 7 (two selections). This is the device indexer test:
  the worst is the same value the host-indexer version produced, so the selected cells agree.
- `crates/strata-hip/tests/qsa_kernels.rs`: the QSA indexer kernels against the CPU `IndexCache` on **identical**
  activations (key/query projections, block pooling, norm + rope, block scores, selection): 17 sparse selections, **0
  differing cell sets**, pooled keys within **6.55e-9** relative. This is the kernel-level indexer evidence; the real
  hybrid's cell differences below are stream drift, not kernel error.
- `crates/strata-hip/tests/qwen4_real_hip.rs` also has a run on a **copy of the Swift shard with
  `attention.indexer.top_k` patched to 64** (weights untouched; the creation command is in the test), so the dense
  width is 67 and the sparse regime starts at token 68: **23 selections, top-1 0/3, worst 2.96e-1 = 0.82x the pack's
  3.62e-1 floor**. The hybrid and CPU streams drift over the prompt, so 10 of 23 cell sets differ from the CPU's own
  (7 when the device's query is scored against the CPU's stored keys); the kernel test above is the exact comparison.
- The 2060-token run of the **original** pack (top_k 2048) **passed**: **9 QSA selections**, worst **6.73e-1 = 1.86x
  the floor** (inside the 2x envelope S19-R096 uses for this pack), 5 top-1 flips inside that envelope. The test asserts
  the 2x envelope and reports the flips instead of requiring exact top-1 over 2000 tokens.

- `crates/strata-hip/tests/moe_hip.rs`: synthetic `qwen2moe` and `mixtral` (F32, Q8_0, Q2_K, tied head + biases) within
  1e-4 of the CPU engine; Q8_0 and most Q2_K cases are bit-identical. One real bug found by these runs: the device
  `f16_to_f32` mishandled **subnormal** half scales (a Q6_K super-scale), which the exact Q6_K test pinned; fixed.
- `crates/strata-server/tests/hip_backed.rs`: `HipEngine` produces the CPU engine's tokens on the synthetic file; a
  prompt over the context is `EngineError::ContextFull`.
- Gates: `scripts/ci.sh` **exit 0**, workspace **1,072 tests / 226 binaries**, coverage **530/520**; it
  also builds/tests the `hip` feature (a stub build without ROCm links too).

## Limits / next slices

- **`qwen4exp` slice limits:** the QSA top-k is on the device (eighth pass below; the host path is kept as a
  reference switch); the context is limited by the allocated cache and the server's own limit, not by the
  dense width. Batched prefill and the S19 speculation/slot/prefix/KV-window/expert-cache features are still open.
- **Layer split only**: the leading prefix fits VRAM and crosses the bus once per token; there is no batching, and the
  CPU tail's speed dominates. `device.vram_reserve_mib` / `device.vram_budget_mib` choose the split (the 30B run used the
  6 GB cap); the split plan is an estimate from tensor bytes plus KV and a 64 MiB scratch, and an allocation failure is
  still possible if another process takes memory.
- One sequence, f32 KV only.
- No batched prefill, speculation, slot files, prefix cache, KV window or expert cache; no timing claim (the real-file run
  measures correctness, not speed).
- The native kernels are the upstream CUDA source through upstream's HIP compatibility layer; their numeric path is
  Q8_1, not the CPU's Q8_0/Q8_K. The exact path is bit-identical only for F32/F16/BF16/Q8_0 weights.
- Hosts without `hipcc` get the stub and `--device hip` refuses with `NotBuiltHip`; a host with the runtime but no visible
  AMD GPU refuses with `NoHipDevice`.

## Addendum: server features, the exactness finding and kernel speed

Goal set by the maintainer: make the HIP backend feature-complete. Done so far on this machine (gfx1201, 6 GB cap
where a real file is named); everything not listed here is still open and is listed under "Still open" below.

**Built**
- *Position rollback, prefix reuse, `strata_prefix` pins, lookup speculation, slot files* on `qwen3moe`/`qwen2moe`/`mixtral`
  (`truncate_to`, `slot_state`/`install_slot_state` in `dense_seq.rs`; the server's decode loop is the shared
  `speculate::decode`; window rows are per-token steps with a position rollback, so the text never changes; correctness,
  not a batching speedup). Tests: `tests/dense_seq_hip.rs` (bit-exact rollback and a slot round trip through
  `Slot::encode_*`/`decode` at splits 1 and 3 of 3), `crates/strata-server/tests/hip_backed.rs` (reuse, drafts, slots,
  pins; a mutation of the rollback fails the speculation test).
- *Slot files, saved sessions and draft rollback* on the recurrent `qwen35moe`/`qwen4exp` (GDN conv/recurrent state, KV,
  indexer raw and pooled keys, PLE history, n-gram ring read back and uploaded; the verify window rolls back with a state
  snapshot, as the wgpu engine does). Tests: `tests/recurrent_seq_hip.rs` (bit-exact continuation after a restore into a
  dirtied model, split and whole), the server test with a fixed-point prompt so drafts are proposed and rejected.
- *Prefill without logits* on all five models (`prefill`): the head and, on a split model, the CPU tail's head matvec
  are skipped for prompt tokens; the server reads prompts in pieces of 64 and takes logits only where used (the last
  token, a pin's end). Bit-identical state to token-by-token `forward` (tested). This is **not** batched-matmul prefill.
- `--device hip` now accepts all five architectures and `--lookup-draft`/gumbel (the old "qwen3moe only" refusal in
  `device.rs` was stale).

**Findings fixed (found by the new tests; the earlier real-file numbers predate them)**
1. `HipQwen35` never advanced the CPU tail's position, so the tail's attention layers rotated every token at position
   0. Synthetic split 1: worst 1.9e-1 -> 4.99e-2 against the CPU engine; the real Qwen3.6-35B IQ2_M run (21/40 layers, 6144
   MiB) is now top-1 5/5 with worst **4.479e-2** (was 4.999e-2).
2. Device allocations are not zeroed, and the GDN/PLE state started from whatever the allocation held (the old server
   called `reset()` before every request and hid it). Both recurrent models now `reset()` at load.
3. **The serial K-quant matvec was not the CPU engine's for rows of more than one block**: hipcc's default
   `-ffp-contract=fast` fuses `a * b + c` even through `__fmul_rn`/`__fadd_rn`, so the per-block float chain differed
   from the CPU's plain f32 operations in the last bits (and the Q8_K quantiser differed on near-tie values). The ADR text
   above ("bit-identical for F32/F16/BF16/Q8_0 and the K-quants") held for one-block rows only. `kernels.hip` is now
   built with `-ffp-contract=off`, and the new K-quant/IQ matvec is **bit-identical to the CPU engine for every kind at
   1..40 blocks per row** (`tests/exact_kernels_hip.rs`, 60 kind/shape pairs, plus the Q8_K quantiser on 3 stress inputs).
   The vendored upstream kernels (`native_mmvq.cu`, `iq_kernels.cu`) keep their own flags and stay tolerance-bounded.
   Known remaining deviation: the router's softmax probabilities differ from the CPU's by 1-2 ulps on about 3 of 18,000
   random entries (the vector `expf` too, not only the libm tail; independent of this change); selection and
   normalisation are exact on the device's own probabilities.

**Speed (real Qwen3-30B-A3B Q4_K_M, 5500 MiB cap, 13 of 48 layers on the device; `tests/bench_hip.rs`, hand-run, the
machine was shared so the CPU row moves between runs)**
- Before the kernel work the device layers cost about 6.6 ms each and HIP was slower than the CPU engine (decode 167 vs
  112 ms/token). rocprofv3 showed three serial kernels (the K-quant matvec, the Q8_K quantiser, the router) at 85% of
  the device time.
- After: block-parallel K-quant matvec (one thread per row and block, the order-sensitive float chain done by one thread
  per row in block order), one workgroup per block for the quantiser, a parallel router: **decode 112 ms/token (8.9
  tok/s) vs the CPU engine's 114 ms (8.8 tok/s); prompt without the head 93 ms/token vs the CPU's 111**. About 2.3 ms per
  device layer; the K-quant matvec is still 62% of the device kernel time (30 us average), and the CPU tail of 35 layers
  is now the larger cost. No claim is made about the full model on the device (it does not fit the 6 GB cap).

**Built after the first addendum text (same day)**
- *Token-batched, device-routed path* for `qwen3moe`, `qwen2moe`, `mixtral` (`step_rows`): up to 16 token rows per launch
  (`blockIdx.y` is the token), the routed expert of each token chosen **on the device** from the router's ids (no
  per-layer host sync), causal attention per row, shared-expert gate on the device. Every output element is the
  single-token kernel's arithmetic, so a chunk equals token-by-token **bit for bit** (`tests/rows_hip.rs`: 9 weight
  kinds with indirect experts, norm/rope/KV/attention/router/accumulate against one-token launches; `dense_seq_hip.rs`:
  prefill chunks at Q8_0, Q2_K and F32). Falls back to the one-token path when a matrix has only a vendored native
  kernel (IQ4_NL/IQ4_XS/Q2_0). The recurrent models still step one token at a time.
- *Expert offload* (the HIP form of the expert cache, S08): `--expert-cache-mib N` / `device.expert_cache_mib` keeps N MiB
  of routed experts in video memory and puts the rest in **pinned host memory the kernels read over the bus** (zero copy),
  so **every layer runs on the device** with no CPU tail. Works on all five architectures (placement is by load order;
  `Hip::set_expert_vram_budget`). `POST /v1/vram` resizes by reloading with the new split of experts. Synthetic tests: the
  text is identical with all experts in host memory on every architecture, and across a resize.
- *KV residency window* (`--kv-resident N`, S07-R005) on the attention-only models: a ring of N cells per layer on the
  device plus the full history in coherent pinned host memory that the attention kernel reads for the older cells;
  bit-identical to the full cache (windows 1/4/7, token by token, prefill chunks longer than the window, rollbacks inside
  and past it, slot round trips: `dense_seq_hip.rs`). A bug found on the way: chunk rows write the ring from separate
  blocks, so cells that a later cell of the chunk overwrites must not be written (they raced). The recurrent engines refuse
  a window (typed). Not measured: process VRAM saved, and the PCIe cost of long windows.
- *MTP drafting on `qwen4exp`* (the model's own `mtp.*` head or `--mtp`, `--mtp-draft-vocab`, adaptive length): the head
  runs on the CPU against a second view of the same mapped weights, fed each token's residual stream from the device;
  prefix reuse is off while MTP is on (as on the CPU and wgpu engines). Synthetic evidence only (21 drafts proposed, text
  unchanged; the verify window rolls back by a state snapshot).

**Speed, real Qwen3-30B-A3B Q4_K_M (`tests/bench_hip.rs`; the card was free, up to 13 GiB used)**
| configuration | prompt (no logits) | decode |
| --- | --- | --- |
| CPU engine | 111 ms/token (9.0 tok/s) | 113 ms/token (8.9 tok/s) |
| 13/48 layers on the device (5500 MiB) | 83 ms/token | 105 ms/token (9.5 tok/s) |
| 35/48 layers on the device (13000 MiB) | 57 ms/token (17.5 tok/s) | 88 ms/token (11.3 tok/s) |
| 48/48 layers, 2048 MiB of experts resident, rest over the bus | 61 ms/token | **76 ms/token (13.1 tok/s)** |
| 48/48 layers, 8192 MiB of experts resident | 47 ms/token | **63 ms/token (16.0 tok/s)** |
The prompt column is the sustained rate of 16-token chunks; the batched kernels are not compute-tiled (a weight is still
read once per token row from L2, not once per chunk), so prefill gains less than the wgpu path's tiled kernels. The
K-quant matvec is still the largest device kernel (about 40 us per call). All rows were measured on a shared machine
once or twice; treat them as ratios, not benchmarks. Real-file parity (13000 MiB): Qwen3-30B 35/48 layers top-1 5/5 worst
4.864e-2 (0.59x its floor); Qwen3.6-35B-A3B IQ2_M **40/40 layers** top-1 5/5 worst 6.897e-2; the offload run's last prompt
row 3.787e-2 against the CPU engine.

**Built in the third pass (same day)**
- *IQ4_XS, IQ4_NL and Q2_0 are CPU-exact* (an IQ4_XS contribution in the block-parallel K-quant kernel, a Q8_0-activation
  kernel for IQ4_NL/Q2_0; `tests/exact_kernels_hip.rs`, bit-identical to `Matrix::matvec` at 1..36 blocks per row). The
  vendored upstream native matvec kernels are no longer used by any model (they remain in the crate and one tolerance
  test); every weight kind the loader accepts now runs the exact path, so the token-batched path, expert offload and the
  KV window apply to all of them. The synthetic `qwen4exp` fixture (IQ kinds) now produces the CPU engine's text with MTP
  drafting.
- *`--kv f16|int8|q4_0|k8v4`* (S07-R004): appended cells are rounded to exactly what the CPU engine's quantised cache
  stores and returns (per-head-row scale, `round` half away from zero), so attention is the CPU's arithmetic at that
  format: **bit-identical to the CPU engine** at every format, with and without the window (`dense_seq_hip.rs`), and the
  server text equals the CPU engine's (`hip_backed.rs`). **The device cache itself stays f32**, so the format gives the
  CPU's numbers, not a memory saving; the window and expert offload are the memory levers.
- *RoPE scaling (linear/YaRN, S20)* on every rope kernel (`qk_norm_rope`, `rope`, the rows forms, the QSA indexer): the
  host computes the f32 constants with the engine's own functions and the kernels apply the CPU's per-pair formula
  (`rope_pair_cos_sin`); **bit-identical to the CPU engine** for `qwen3moe`, `qwen2moe` and `mixtral` (NEOX and NORM
  pairings), the flags resolved against the file as on the CPU engine. `qwen35moe`/`qwen4exp` use the same kernels and no
  longer refuse scaling, but are **not tested** under it.

**Measured: the KV window** (`tests/bench_hip.rs`, real Qwen3-30B, 6 layers on the device, context 16384, window 256):
video memory 2924 MiB -> 2546 MiB (**378 MiB saved**, the 64 MiB per layer the full cache needs), decode 229 vs 231
ms/token at 600 cached cells (the 344 cells beyond the window are read over the bus; the cost grows with the history
outside the window and is not measured at long context).

**Fourth pass (same day): the items the third pass had left out**
- *Packed int8 dot products*: the Q4_K/Q5_K block sums use `v_dot4` (`__builtin_amdgcn_sudot4`, exact integer math), and the
  Q6_K block no longer builds a 256-int local array. Single-row matvec of 6144x2048: Q4_K 186 -> 34 us, Q6_K 116 -> 38 us;
  still bit-identical to the CPU engine. Real Qwen3-30B at 13000 MiB (35/48 layers): decode 88 -> 61-69 ms/token (CPU
  engine 111-117), prefill 57 -> 32 ms/token. (Measured: before the change a Q4_K matvec cost about 128 us per token row
  whatever the row count, i.e. it was compute-bound, not memory-bound.)
- *Compute-tiled matvec* (S19-R107/R108's idea) for matrices every token shares (attention, shared expert, dense): Q4_K and
  Q5_K decode each weight block once per four token rows (`k_matvec_q8k_tiled4`): 4 rows 25.5 -> 12.5 us/row, 16 rows 20.4
  -> 15.2 us/row, bit-identical to single-row launches (`rows_hip.rs`). Not tiled: routed experts (each token reads a
  different expert, so there is no weight to share without bucketing tokens by expert), and the other kinds. Prefill on the
  real Qwen3 file did not move (32 ms/token), since its time is the experts and the CPU tail.
- *Batched prefill on the recurrent models*: `qwen35moe` always (GDN conv and delta rule run the chunk's tokens in order
  inside one kernel launch; the gates that use `exp`/`ln` and the shared expert's `silu(z)/z` are computed on the host,
  one download per layer per chunk, so they are the CPU's): bit-identical to the CPU engine and chunk == token-by-token.
  Real Qwen3.6-35B-A3B IQ2_M, 40/40 layers: **41 ms/token one at a time, 9.3 ms/token in chunks**. `qwen4exp` for the
  **whole model on the device in the dense attention range** (hyper-connections, PLE, indexer keys and pooling, delta-net,
  gated attention, MoE): bit-identical to its own one-token path at chunk sizes 1/3/5/11 on a synthetic file with PLE and a
  QSA indexer. A `qwen4exp` with any CPU layer (the real Swift pack never fits) or a chunk past the sparse threshold uses
  the one-token path: **no real-file batched-prefill evidence for `qwen4exp`**. `token_batched()` on every model lets tests
  assert which path ran.
- *RoPE scaling on the recurrent models*: `qwen35moe` under YaRN bit-identical to the CPU engine, with and without imrope
  sections; `qwen4exp` tracks the CPU within its own unscaled gap (6.7e-4) while its logits demonstrably move under scaling.

**Fifth pass (same day): the remaining gaps the third and fourth passes listed**
- *Exact `exp`*: two constants of the vector `expf` differed from the CPU engine's by one f32 ulp (`log2e` 0x3fb8aa3b vs
  0x3fb8aa3c, one polynomial coefficient), and the scalar `exp` used by the softmax tails, the SiLU/sigmoid gates and the
  delta rule was the device's. The vector constants are now the engine's bit patterns, and the scalar `exp` is a port of the
  host C library's `expf` (32-entry table + one double polynomial), checked against `f32::exp` on 60 million random inputs
  in [-80, 10] (one float differs). The router is bit-identical to the CPU for every length, tails included
  (`exact_kernels_hip.rs`); the 3-in-18,000 deviation is gone. `cos`/`sin` for RoPE are still the device's (exact in every
  test run; not proven beyond them).
- *Packed KV storage* (`--kv f16|int8|q4_0|k8v4`): the device cache holds the CPU's quantised representation (f16 bit
  patterns, or int8/4-bit values with an f32 scale per head row); the append kernels pack as `KvStore::push` does and the
  attention kernels dequantise on read as `KvStore::read` does. **2x (f16), 3.9x (int8), 7.5x (q4) smaller than f32** at 4096
  cells, 4 kv heads of 128 (`dense_seq_hip.rs`). Bit-identical to the CPU engine at every format on `qwen3moe`/`qwen2moe`/
  `mixtral` (with a CPU tail, windowed and not), `qwen35moe` and `qwen4exp` (`recurrent_seq_hip.rs`). The CPU tail of a split
  model now uses the configured format too (it used f32 before). A KV window with a format keeps f32 ring/mirror storage
  rounded to the format (numerics exact, no ring saving beyond the window's own).
- *A real bug found by the new exactness tests: the PLE conv shifted only `kernel - 2` history columns* (the CPU shifts all
  `(kernel - 1) * ngram`). `qwen4exp` with a PLE layer diverged from the CPU engine from position 3 (up to 1e-1 on the
  synthetic file) and the earlier real-pack numbers carried it. Fixed: with PLE the synthetic `qwen4exp` is **bit-identical**
  to the CPU engine at every token, every KV format and under YaRN. Real Swift IQ2_XS pack, 16/48 layers (13000 MiB): top-1
  5/5, the first three tokens bit-identical, the last two 5.5e-2 and 8.5e-2 against the pack's own 3.62e-1 CPU noise
  floor (the earlier 7/48 run had 1.14e-1).
- *Real-file MTP on HIP*: the Swift pack with its real draft head (`Strata-data/mtp/mtp-q2_0.gguf`, whose Q2_0 weights are
  an exact kind now) at 16/48 layers: 27 drafts proposed, 2 accepted, text identical to plain decoding (12 tokens, greedy).
  A small sample: the acceptance rate (7%) says nothing about speed.
- *Q2_K with packed dots; Q3_K unrolled.* Single-row times for 6144x2048 (RX 9070 XT, stable across runs), 1 row / 16 rows:
  Q2_K 8 / 3.7 us per row, Q3_K 28 / 16.7, Q4_K 35-70 / 14.5, Q5_K 67 / 13.7, Q6_K 86 / 29, IQ2_XXS 15 / 9.2, IQ3_XXS 19 /
  10, IQ2_S 16 / 10, IQ3_S 21 / 11, IQ1_M 11 / 6.7, IQ4_XS 24 / 10.8, Q8_0 30 / 12.8. The IQ kinds were not rewritten; they
  are already in the same range as the packed-dot K-quants. **Q6_K is the slowest left** (29 us/row at 16 rows).
- *Repeated timings* (`tests/bench_hip.rs::the_real_qwen3_file_repeated_timing`, five runs per configuration on one loaded
  model, machine idle at the start: load average 0.76), real Qwen3-30B-A3B Q4_K_M, 48-token prompt through `prefill` and 16
  decoded tokens, medians (min-max):

| configuration | prompt ms/token | decode ms/token |
| --- | --- | --- |
| CPU engine | 102.4 (101.8-112.1) | 107.9 (107.1-114.7) |
| HIP 13/48 layers (5500 MiB) | 72.7 (72.2-75.4) | 89.7 (89.4-95.8) |
| HIP 35/48 layers (13000 MiB) | 32.0 (32.0-32.2) | 58.3 (58.1-61.3) |
| HIP 48/48, 8192 MiB of experts resident | 20.9 (20.9-22.1) | 48.2 (48.2-48.9) |

  (so the decode rate is 20.7 tok/s with every layer on the device and 8 GiB of the experts in VRAM, against the CPU
  engine's 9.3 tok/s; prompt reading 48 tok/s against 9.8.)

**Limits that remain**
- *No real-file batched-prefill evidence for `qwen4exp`*: its token-batched path needs the whole model on the device, and the
  68 GB Swift pack cannot fit (16 GB card, 62 GB of RAM; routed experts are 60 GB). **Corrected (last addendum): the routed experts are 35.5 GB and the pack runs 48 of 48 layers on the device with its experts in host memory.** The batched path is tested against the
  one-token path on a synthetic file only (PLE, indexer, delta-net, gated attention, MoE). A third real model on this
  machine (`Qwen3.8-35B-A3B-Distill-Q6_K.gguf`) is an incomplete download and could not be used.
- Routed experts are not weight-shared across tokens (no expert-bucketed kernel); Q6_K and Q3_K are the slowest kernels.
  *(Superseded in part by the second-pass addendum below: Q6_K is faster, and an expert-bucketed prefill path exists for offloaded experts.)*
- The window and offload numbers elsewhere in this ADR are single runs; only the table above has repetitions.
- MTP evidence: one real run (above) and synthetic runs; no speed claim.

## Addendum (second pass): Q6_K, expert buckets, QSA

Commits `cd05ed6` (Q6_K) and `7afd7df` (expert buckets). The three open items from the first pass were: expert-bucketed
kernels, Q6_K speed, and the QSA top-k on the device.

**Built**
- *Q6_K matvec, one thread per (row, block, lane)* (`k_matvec_q6k_lanes`): the eight integer lane sums are computed by
  their own threads, and the float chain is unchanged, so the output is bit-identical (`exact_kernels_hip.rs`, the full
  suite). Interleaved A/B, release build, `rows_hip matvec_time_by_token_rows`, 6144x2048, five runs each, medians: **1 row
  86.7 -> 26.0 us; 16 rows 466 -> 302 us**. On the real Qwen3-30B file (the bench below, with and without the old kernel behind a temporary switch): the last-logits hash
  is identical in both, and the decode gain is small: 61.8 -> 60.7 and 61.6 -> 60.7 ms/token offloaded (about 1.5%), 91.0 ->
  88.8 ms/token with 13 layers resident (about 2.4%). Offloaded, the expert reads are bound by the bus, which hides most of the
  kernel gain.
- *Expert-bucketed prefill* for offloaded Q4_K/Q5_K/Q6_K experts. A chunk of n >= 2 rows routes n x used pairs; `k_bucket_build`
  groups them by expert (one block), `k_bucket_q8k_tiled4` / `k_bucket_q6k_lanes4` read each expert block once per tile of up to
  four pairs, and `k_combine_pairs` keeps the slot order. Each pair's arithmetic is the tiled kernel's, so the chunk's logits
  are bit-identical to the per-slot path (same last-logits hash on the real file in both modes; the synthetic test
  `the_expert_bucketed_chunks_are_the_token_by_token_rows` checks chunk == token by token on a 256-wide and a 512/768-wide
  fixture, and a one-slot break in the combine fails it, re-checked on the final code). The no-ROCm stub exports the three new
  symbols (`hip/stub.c`); a build with `ROCM_PATH` pointing at a missing root links (the test binaries, checked).
  Measured reach: on real text the 128 pairs of a 16-token chunk touch about **43 distinct experts** (Qwen3-30B), an upper
  bound of about 3x fewer expert-block reads.

**Measured (real Qwen3-30B-A3B Q4_K_M, 48-token prompt, prefill ms/token, medians (min-max) of five; `bench_bucket_hip.rs`)**

| configuration | per-slot (before) | expert-bucketed (after) |
| --- | --- | --- |
| 48/48 layers, 2048 MiB of experts resident (offloaded; about 3.1 GB VRAM), fixed paragraph prompt | 30.30 (30.29-31.51); 30.27 (30.26-30.82) | 16.80 (16.79-18.12); 16.10 (16.06-16.60) |
| 13/48 layers on the device (5500 MiB; experts VRAM-resident), earlier two-document prompt | 134, 101, 95 (medians; the last on the final build, per-slot path) | 165, 136, 122, 97 (medians of experiments with the bucketed path forced on; not kept) |

The first offload pairs (commit `7afd7df`, two-document prompt) read per-slot 30.09 and 29.76, bucketed 16.48 and 20.85; the
fixed paragraph prompt (the bench's prompt from this pass on) is the one in the table. The resident rows are from the earlier
prompt: that path is off there, so they were not re-measured.

Decode (one token) runs the same code in both modes: 60.8 vs 60.8 ms/token on the fixed prompt (63.6 vs 60.9 in the earlier
pair, noise). Both prefill modes give the same last-logits hash. The two fixed-prompt offload pairs are interleaved
(per-slot, bucketed, bucketed, per-slot): about 1.8x. The earlier two-document pairs gave 1.4x-1.8x, partly under contention.

**Not kept, and why.** With VRAM-resident experts the bucketed kernels were not faster (97-165 ms/token against 95-134 for
the per-slot path, medians of five, noisy), so the path runs only
when `offloaded_bytes() > 0`; the resident path is the per-slot code unchanged. The cause is not closed: the bucketed
kernels average about 390 us per call (Q4_K) and 690 us (Q6_K, the down projection) against about 13 us per per-slot call.
Registers are fine (no spills; VGPRs 64 and 181). Two variants were tried (a block loops over the tiles with a grid of 16
in y, and one block per tile); neither changed the per-call time, so the per-tile body is the cost, not the launch shape.
Rewriting that body is the open item before the bucketed path can be enabled for resident experts. The gate is model-wide
(`offloaded_bytes() > 0`), but with 2048 MiB resident some layers' experts sit in VRAM, where bucketing measured no gain; a
per-layer gate would be the refinement. Not built.

**Measurement conditions.** During the first runs another agent's GPU tests and host builds shared the card and CPU
(load average up to about 70 on 32 cores); those numbers are noisy and are reported as ranges. The final offload pairs were
taken when the card was idle (load about 30). VRAM during the offload run was about 3.1 GB, under the 6 GB cap.

**Not done**
- *QSA top-k on the device* (the last of the three items): not built. `strata_engine::qsa::selection` orders blocks by score
  (descending) with ties to the lower block index and NaN treated as equal, so a device port must reproduce that order exactly,
  and the test for it needs deliberately tied scores. Its benefit only exists past the 2051-cell dense width on the 68 GB Swift
  pack, which cannot be timed under the 6 GB cap on this machine, so nothing would be measured. Left as is.
- *Mixtral and Qwen2-MoE* (`moe.rs`) have no bucketed path; Mixtral's top-2 of 8 would share more than Qwen3's 8 of 128.
- *Decode* gains nothing from bucketing (one token per launch).
- *Real-file check against the CPU engine* was not repeated for the new paths in this pass; the real-file check is HIP
  against HIP (per-slot vs bucketed, identical bits).

## Addendum (third pass): KV window timing on HIP

Measured what the open list had as unmeasured. Test: `crates/strata-hip/tests/kv_window_timing_hip.rs` (ignored, hand-run).

**Setup.** Machine: testbox, RX 9070 XT (gfx1201), ROCm 7.2, card idle before the run (GPU 0-8% in rocm-smi). Model:
real `Qwen3-30B-A3B-Q4_K_M.gguf`. Split K = 13 of 48 layers, fixed for all three configurations from `plan_split` at
context 4096 and budget 5500 MiB (under the 6 GB cap). Prompt: 2048 deterministic ids, prefilled once per configuration
(`prefill` plus one `forward` for the last token); each of five repetitions rolls back with `truncate_to(2048)` and
decodes 32 greedy tokens; only the decode loop is timed, and the logits are hashed after the timer stops.

**Result** (decode ms/token, median of 5 with min..max; prefill wall time; free-VRAM delta from one load each):

| window | VRAM delta (MiB) | prefill (s) | decode ms/token | logits hash | equal to full |
|---|---|---|---|---|---|
| full | 5194 | 649.0 | 525.5 (523.7..529.1) | `6078d2f32361eb42` | (reference) |
| 256 | 4998 | 552.1 | 548.8 (548.3..549.8) | `6078d2f32361eb42` | yes |
| 1024 | 5038 | 550.2 | 537.3 (536.7..540.0) | `6078d2f32361eb42` | yes |

All five repetitions inside each configuration hash equal, and the 32 greedy token ids equal across configurations.
Test passed (`2015 s` total). `cargo clippy -D warnings` and `cargo fmt --check` clean on the new test.

**What this says.** The window is bit-identical to the full cache at 2048 cells (logits and tokens), as the first pass
claimed, and it costs decode time here: +4.4% at window 256 and +2.2% at window 1024. The VRAM column is a free-memory
difference from one load per configuration, not a clean saving: the 256 and 1024 windows read 196 and 156 MiB less than
the full cache in this single run, which is in the noise of the allocator, so no memory-saving figure is claimed beyond
the earlier process-VRAM measurement (S07-R005). Only the window values are repeated; the full-vs-window
gap is one run per configuration, not a repeated comparison.

**Discrepancies, stated rather than explained.** The decode here is about 525 ms/token at split 13, while the first addendum
above reports 112 ms/token at 13 layers resident (a shorter context and a different measurement setup). The cause is not
established. The run overlapped other host load (load average about 5 to 11 on 32 cores during the run) and the 17 GB file
is read through the page cache for the CPU tail; neither was isolated. Treat the absolute numbers as this run only.

**The server refused the window on HIP (fixed).** `strata serve --device hip --kv-resident 256` used to exit at
startup with "a KV residency window is not on the HIP engine (first slice, S11-R013)": a stale check in
`crates/strata-server/src/device.rs` (`hip_attempt`) that ran before `HipEngine::open_full`, which does take the window
(and itself refuses the recurrent models). The check is removed and `device_select.rs` pins that the window is no longer
refused up front. Untested: a real `serve --device hip --kv-resident` run on the large file (the timings above went through
the library).

## Addendum (fourth pass): MTP acceptance and speed on real English text (Swift IQ2_XS pack)

Driver (not in the repo; scratch): one `strata serve` per (device, config) on port 8093, greedy chat completions with
`chat_template_kwargs.enable_thinking = false`, `max_tokens` 144, `server.api_monitor` on, `model.prompt_cache = 0`.
Three prompts (a bill-to-law explainer, a 300-word lighthouse story, a houseplant repotting guide), 3 reps each, one
discarded warm-up. Every measured request produced the full 144 tokens (finish `length`). Pack: Swift IQ2_XS first shard;
draft file `mtp-q2_0.gguf`; draft vocab `data/draft_vocab.bin` (English + CJK, 106,299 ids), and without it.

Decode rate per request = 143 / (wall - time to first token), from `/api/requests`. Acceptance = `drafts` log lines
(accepted / proposed, summed over the nine measured requests). Machine: testbox, 62 GB RAM with a 68 GB pack, so the
CPU runs page the pack; load average 17 to 20 on 32 cores during the MTP runs (our server, not foreign work).

**CPU (no GPU), 144 tokens, 3 prompts x 3 reps**

| config | decode tok/s, pooled median (min..max) | draft proposed / accepted | acceptance | text equal to plain |
|---|---|---|---|---|
| plain | 1.96 (1.81..1.96) | - | - | (reference) |
| `--mtp` | 0.98 (0.74..1.07) | 1521 / 786 | 51.7% (38.3% to 66.7% by prompt) | yes, all nine |
| `--mtp --mtp-draft-vocab` | **3 requests only** (rep 0, prompts 0 to 2) | 516 / 259 | 50.2% | not checked (no saved text) |

The vocab config was stopped by the coordinator after three requests; rep 1 prompt 0 was cut off by the stop and is
excluded. Its wall-clock rates (144 tokens over the whole request, prefill included) were 0.82, 0.69 and 0.87 tok/s, so
these are not comparable to the decode-only figures above; they show no visible speed change against `--mtp`.

**HIP (RX 9070 XT), 144 tokens, 3 prompts x 3 reps, split 6 of 48 layers under a 5500 MiB plan budget**

Device VRAM for the whole process was 6.98 GB (`rocm-smi`, one server; the card had about 1.3 GB of other use). That is
over the 6 GB default but inside the 12 GB allowance the user gave for these runs, so the HIP results use that allowance.

| config | decode tok/s, pooled median (min..max) | draft proposed / accepted | acceptance | text equal to plain |
|---|---|---|---|---|
| plain | 1.92 (1.86..1.96) | - | - | (reference) |
| `--mtp` | 0.84 (0.54..0.94) | 1608 / 758 | 47.1% (36.4% to 55.3% by prompt) | yes, all nine |
| `--mtp --mtp-draft-vocab` (`data/draft_vocab.bin`, English + CJK, 106,299 ids) | 0.82 (0.56..0.97) | 1653 / 742 | 44.9% (34.1% to 54.8% by prompt) | yes, all nine |

The vocab row is a later run with the same pack, prompts, nonce, split and budget, the same `strata` build
as the `--mtp` row above (binary md5 d210d22e, copied to scratch), so the vocab flag is the only change. Its plain
comparison is the plain row above; the text comparison is against the plain run of the same prompts. Stated as measured:
the pooled median is 0.82 against 0.84 for `--mtp` (within the spread: 0.56..0.97 against 0.54..0.94), and acceptance
is 44.9% against 47.1%. Per-prompt acceptance: 48.8%, 34.1%, 54.8% (no-vocab: 52.4%, 36.4%, 55.3%).

**Protocol corrections (stated, not hidden).** The first HIP plain attempt repeated the warm-up prompt and the device
reused the whole prompt (`cached_tokens` 54 on that repeat), so its numbers were discarded. The runs above add a
per-request leading system line ("Request rep<r>-prompt<p>.") so no request shares a live prefix; every measured request
then shows `cached_tokens` 0. The CPU runs were made before that change and had `cached_tokens` 0 without it. The CPU
and HIP texts therefore differ (different leading line), so text equality is checked within a device only.

**What this says.** On this pack and these prompts, MTP drafting gives about 47 to 52% acceptance but roughly halves
decode speed on both the CPU and HIP (1.96 to 0.98 tok/s; 1.92 to 0.84 tok/s), and the draft vocabulary changes neither
the speed nor the greedy text in the three CPU requests measured, and on HIP (nine requests, below) the vocab config
gives the same text and no visible speed change either. The accepted fraction on the English prompts is about the
same as the earlier server runs on prose and code. The CPU and HIP plain rates are equal within the run-to-run spread.
Limits: three prompts; medians over three reps of each prompt; one server start per config; the MTP runs overlapped a
load average of about 17 (the HIP vocab run had no foreign KFD process; VRAM about 5.7 GB for the process at the plan
budget); the vocab HIP config is three prompts x three reps like the others (nine measured requests), but not repeated
with a second server start; no timing for a longer context.

## Addendum (fifth pass): the 525 ms/token decode is prompt length, not a regression

Question: the third-pass window run measured decode at about 525 ms/token at split 13 of 48 (context 4096, 2048-token
prompt), against 112 ms/token recorded earlier at the same split. Regression in our code, or a measurement difference?

**Answer: a measurement difference, and the cost is position-dependent in the device attention.** No code change was
needed for it. Decode time per token grows with the number of cached cells, and the earlier 112 ms was measured at a
short context.

Setup: testbox, RX 9070 XT (gfx1201), ROCm 7.2; no KFD process on the card before each run (rocm-smi). Real
`Qwen3-30B-A3B-Q4_K_M.gguf`, budget 5500 MiB, split 13 of 48 from `plan_split`, full device KV only, one GPU process at a
time. `tests/kv_window_timing_hip.rs` now takes `STRATA_KV_TIMING_PROMPT`, `_REPS` and `_WINDOWS` (defaults unchanged),
so the same test runs the prompt-length sweep. Context 4096 in all rows. Logs are hand-run, not in the repo.

| prompt (tokens) | reps | prefill (s) | decode ms/token median (min..max) | logits hash |
|---|---|---|---|---|
| 16 | 3 | 5.3 | 99.5 (98.7..167.7) | `3e91395aa6c602ce` |
| 48 | 5 | 4.9 | 143.2 (108.3..146.3) | `c8528ac7ff19f2fb` |
| 2048 | 3 | 759.2 | 643.0 (610.5..701.0) | `6078d2f32361eb42` |

(The 2048-token hash equals the third-pass run's; the 525.5 ms median of that run, five reps, is the same configuration.)

Reading the table:
- At 16 tokens the decode is 99.5 ms/token, the same level as the earlier 112 ms (the first rep, 167.7 ms, is warm-up).
- At 48 tokens the five reps were 145.8, 143.2, 146.3, 113.5 and 108.3 ms/token: the later two match the 112 level, the
  first three are a slower plateau. The host was shared with other load, so the 48-token row is noisy; it is not claimed
  as a clean reproduction of 112.
- At 2048 tokens every rep is 610 to 701 ms/token: about 6.5 times the 16-token rate, for 128 times the cached cells.
  The prefill shows the same trend (759 s for 2048 tokens, about 371 ms/token, against 5.3 s for 16).

Where the position cost sits (not isolated; a hypothesis with the code read, not a profile): `k_attention`
(`crates/strata-hip/hip/kernels.hip`) runs the score pass on thread 0 of each head's block over all `n_pos` cells
(a dot product of `hd` = 128 per cell, then a serial softmax), and each output dimension of the V pass is a serial dot
over `n_pos`. Its cost is therefore linear in the cell count with one thread per head doing the walk. This loop comes
from the first HIP slice (7eb9ddd), so it is not a recent change. The CPU tail (35 layers) also attends over
the cached cells on the host, and was not separated out. The device share can be confirmed with a kernel trace (rocprofv3)
at two prompt lengths; not done here.

**Not a regression.** No commit between the 112 ms run and now changed the decode path in a way that the prompt-length
sweep cannot explain: the 16-token run at context 4096 gives the same level as the earlier number. The bisect (step 3)
was not triggered, because the short-context run did not stay slow.

**Consequences for the record.** The "112 ms/token" figure is a short-context number (48-token prompt, 16 decode tokens
in `tests/bench_hip.rs::the_real_qwen3_file_repeated_timing`); it is not a 2048-cell figure and should not be quoted as
one. The 525 ms figure is the 2048-cell figure. The window's one-run result in the third pass (window 256 and 1024
against full) stands as measured at 2048 cells: the window was not faster there.

**Limits.** Three to five reps per row; a shared host (load average 2 to 11 on 32 cores during these runs); one split;
the bench test's own 35/48 config at 13000 MiB was not re-run because it exceeds the 12 GB VRAM limit for these runs.
The 48-token row used the window test (context 4096, five reps), not the bench test (context 256); the bench test itself
was not run as-is for that reason.

## Addendum (sixth pass): the decode attention kernel, parallel score and softmax, bit-identical

Question: the fifth pass named `k_attention` (thread 0 ran the score pass and the softmax over all cells) as the cause of the
position cost. Does parallelising those passes speed decode without changing one output bit?

**Measured first: the device attention is a small part of a decode token.** A rocprofv3 kernel trace of the baseline
(prompt 1024, one rep, real Qwen3-30B-A3B Q4_K_M, split 13 of 48, budget 5500 MiB) gives 429 decode-shaped `k_attention`
launches (13 layers x 32 tokens, plus the last prefill token), 860.6 ms in total, 2.0 ms per call, **26.9 ms per decode token**
against a profiled decode token of 418 ms (about 6%). Prefill attention is 2.5 s of a 238 s prefill. The rest of the position
cost is outside the device kernel (the 35 CPU layers, which attend on the host, were not separated out). So even a free device
attention kernel would bound the decode gain at about 6% at this context. This is a trace, not a time split of the host.

**Change (`crates/strata-hip/hip/kernels.hip`, `k_attention`, shared by the single-token and token-batched launches):**
- the score of cell p is the same serial head-dim dot, now on thread p mod 256 (cells are independent);
- the softmax keeps the CPU's order: the exponentials are computed in parallel (`expf_ggml` per full 8-cell group, `expf_libm`
  per tail cell); the f64 sum is sequential on thread 0, the group sums in cell order then the tail in cell order (group sums
  live in shared memory for up to 512 groups, beyond that thread 0 recomputes them from the scores); the reciprocal is `float(1/sum)`;
- each V output dimension is unchanged (one thread per dimension, serial cell sum in order);
- **one deviation from the brief**: the maximum is a block tree of `fmaxf`, not a serial scan. `fmaxf` returns the same value in
  any order; the only difference possible is the sign of a zero maximum, and `exp(+-0) = 1` either way, so no output bit changes.
  The max feeds only `x - max`, so this is the one place a reduction order is not literally the CPU's; it is argued above, not
  separately tested beyond the golden hashes below.
- `-ffp-contract=off` is unchanged; no atomics and no tree reduction over cells.

**Bit identity.** A new golden test, `crates/strata-hip/tests/attention_golden_hip.rs` (committed before the kernel change,
`4567316`), runs 768 cases: head shapes (32/4/128, 8/2/64, 4/4/80), cell counts 1 to 2053 (1024 and above included), KV
formats f32, f16, int8, q4 and the mixed k8v4, gate on and off, a cell list, token-batched rows (3), and the windowed ring plus
host mirror. Its FNV-1a total over the output bits is `9a0b67c9f381ff0b` before and after the change. On the real file the
logits hash matches at every length measured (below), and the full strata-hip suite passes serially.

**Timing (real file, full cache, `tests/kv_window_timing_hip.rs`, medians of three reps, one GPU process at a time, no foreign
KFD process on the card):**

| prompt | kernel | prefill (s) | decode ms/token median (min..max) | logits hash |
|---|---|---|---|---|
| 16 | before (`e3dbe75`) | 1.5 | 99.1 (96.9..102.5) | `3e91395aa6c602ce` |
| 16 | after | 1.5 | 98.0 (97.6..136.5) | `3e91395aa6c602ce` |
| 1024 | before | 178.7 | 316.2 (315.5..327.6) | `a126d34817da2d54` |
| 1024 | after | 179.8 | 294.7 (292.1..320.6) | `a126d34817da2d54` |
| 2048 | after, one rep only | 571.5 | 517.5 (one rep) | `6078d2f32361eb42` |

Reading the table: at 1024 cells decode is about 7% faster (316.2 to 294.7 ms/token); at 16 cells there is no measurable change,
as expected. The 2048 row is one rep and has no same-session baseline (the 643 ms of the fifth pass is the earlier median,
and its prefill, 571 s against the 759 s of the fifth pass, was not compared under the same conditions), so it is a hash check,
not a timing claim. The kernel was not re-profiled after the change, so its per-call time before and after is not measured;
the 7% is the end-to-end decode median only. Logs are hand-run, not in the repo.

**Not changed.** Only `k_attention` is an attention kernel in the file; the KV window and the chunk paths reach it through
`strata_hip_attention` and `strata_hip_attention_rows`, so they are covered by the same rewrite and the window and chunk
hashes above. The QSA indexer kernels (`k_indexer_*`) were not touched and not checked for the same pattern.

**Consequences.** The fifth pass's "the cost is in the device attention" was only partly right: that kernel is a few percent of a
2048-cell decode token, and the larger part is elsewhere (the CPU tail is the next suspect; a host-side split is the next
measurement, not done here). This change is a real but bounded gain (about 7% at 1024 cells), and the golden hash is the proof
of exactness for it.

## Addendum (seventh pass): the HIP expert tier, counts and profile, and why there is no HIP swap (S08-R013)

**Why HIP has no adaptive swap (verified in the source, not assumed).** The expert offload's unit is the fused tensor.
`Mat::load_expert` decides per `ffn_{gate,up,down}_exps` tensor, in load order, whether it fits the budget
(`Hip::claim_expert_bytes`) or goes to pinned host memory (`Hip::buffer_host`). The expert kernels index one buffer by
expert id, so there is no per-expert location and no slot map. `POST /v1/vram` on HIP reloads the model with a new byte
budget (`resize_expert_cache` → `unload` → `load`), so it moves whole tensors and drops the sequence's device state; it is
not a per-expert rebuild-and-replay. Every row routes exactly `used` distinct experts in each device layer, so the layers
are equally hot, and a whole-tensor move has no per-expert signal to act on.

**What a real swap would need (not built; new device-memory management).** Each fused tensor split into video-memory slots
plus a host remainder; a per-layer slot map (`expert id -> slot | host`) uploaded as a device buffer; every expert kernel
reading that map: the per-token matvec (`matvec` with `Some(expert)`), the token-batched `RowSel` rows path, the
expert-bucketed prefill kernels (`k_bucket_*`), and the quantised variants of each; a move between the two memories
between requests, with the sequence state untouched. That is a change in four model families' kernels and buffers, so it
is the next task if wanted.

**What is built.** Exact routed-expert counts on the device, opt-in:
- `strata-hip`: a counting kernel (`k_count_routes`) launched after each router call (the per-token and the token-batched
  router in all four families: `qwen3moe`, `moe` (`qwen2moe`, `mixtral`), `model35`, `model4`) when the model loaded with
  counting on (`Hip::set_route_counting`, read once at load). One atomic increment per routed (row, slot) at
  `counts[layer * n_expert + expert]`, u32, on the device. `RouteCounts::take` reads and zeroes them (one download); the
  server keeps host `u64` totals. Off: no buffer, no launch.
- The readback question. The counters need no per-token readback, which was the design constraint. Two facts about the
  default decode, measured in the source: the token-batched path (`step_rows`) that `qwen3moe`, `qwen2moe`, `mixtral` and
  `qwen35moe` take for loadable files never downloads the router ids; but `qwen4exp`'s per-token step (`moe4`, taken when
  the batched path is not allowed, for example past the QSA window, `chunk_ok`) already downloads the ids and weights of
  every layer to drive the routed matvecs from the host loop. That readback predates the tier and is unchanged; the
  counters add no readback to it (the kernel runs on the device ids). The `qwen3moe`/`moe` per-token `step` also downloads
  ids, but for loadable files it is not reached (`chunk` is always built, since `exact_kind` covers every kind `Mat::load`
  accepts). The earlier statement "the default decode never reads router ids back" is therefore true for the batched
  paths and not for `qwen4exp`'s per-token step.
- `strata-server` (`hip.rs`): `HipTier` (fixed at open: the counters are enabled when the model loads, so it cannot come
  through `HipOptions`), host totals folded at each request end, on unload and on drop; the profile written from them with
  `Profile::from_counts` and `write_atomic`; the periodic save at the request end once the interval has passed. The counts
  carry across unloads, reloads and `/v1/vram` resizes. The profile's `slots` is the number of device layers whose three
  expert tensors are all in video memory, times the experts per layer, at the last fold.
- *(Superseded by ADR 0021 stage 4: `device.expert_adapt_every` is taken on HIP with the budget.)* `device.rs` at this point: `device.expert_adapt_every` was refused on HIP (no swap path, the message said why); the profile keys are
  accepted with `device.expert_cache_mib` and refused without it, the periodic one also without a path.

**Hit and miss on HIP.** With per-expert counts measured, a hit rate could be computed from them. It would equal the
placement-derived rate by construction, because each layer's hit or miss is decided by its tensors' placement and each
row routes exactly `used` experts. So the S23-R018 derived flag stays **true**, and no HIP rate is published. The per-expert
counts are the new measured thing; a per-expert hit rate becomes meaningful only with a per-expert placement (above).

**Evidence (synthetic only; RX 9070 XT, gfx1201).** `strata-hip/tests/route_counts_hip.rs` (2 tests): the kernel's
per-layer counts against a host histogram of the router's own ids for a token batch and a per-token call, and the
off-by-default. `strata-server/tests/hip_expert_tier.rs` (7 tests on a synthetic two-layer, eight-expert qwen3moe with a
zero budget, every expert in host memory): the text is identical with the tier off and on (and against the resident
engine); the tier off reads no counters (`route_count_reads() == 0`, the counters are not enabled); the counts sum to the
placement-derived uses of the request; the profile is written on unload, carried across a reload and written on drop,
and it parses with `Profile::from_bytes` and ranks the counts hottest first with no temp file left; the periodic save
writes while loaded once due and waits for the unload otherwise; a resize keeps the counts and the text; the open-time
refusals. `device_select.rs` (two HIP tests): the refusals by name. Mutation checks: ten (one in the kernel, nine in the
server), each caught and restored; the unload-time fold survived (the request-end fold has already read the counts).

**Cost (synthetic, medians, `measure_the_tier_cost_on_the_synthetic_file`, run by hand).** Decode with the tier off:
0.466, 0.472 and 0.470 ms/token; with the tier on: 0.475, 0.481 and 0.479 ms/token. A one-token request: 0.470, 0.475 and
0.474 ms off and 0.511, 0.526 and 0.515 ms on. The per-token difference (about 0.01 ms) is two launches per token (one per
device layer) at about 5 µs each on this tiny model, where launch overhead dominates; a 48-layer model would pay about 48
launches per token (an estimate, not measured). The one-token difference (about 0.04 ms) is the request-end readback
plus the launches for one token; it is not separated. Not measured: any real file, the readback at a real layer count,
and a real workload's counts.

**Limits.** Counts include every routed row the device computes: prompt rows, verify windows of rejected drafts, and rows
recomputed after a rollback, so they are the device's routed work, not the accepted tokens' routing. The counters are u32
per request (folded at each request end). No swap, no per-expert placement, no HIP rate, and no real-file run.

## Addendum (eighth pass): the QSA cell selection on the device (S19-R111)

**Built.** The per-token `qwen4exp` indexer path chooses its cells on the device: `k_qsa_rank` (the CPU's sort position of
every complete block, one thread per block over a 256-entry LDS tile, O(blocks^2) comparisons) and `k_qsa_cells` (the
ascending cell list: the full blocks in block order, the rank-`whole` block's first `rest` cells, then the incomplete tail
at the budget offset), launched by `Hip::qsa_select` with no readback. The cell count is the width (with `n_cells > width`
the budget always ends inside the blocks, so the count needs no readback). The per-layer download of the block scores and
the upload of the cell list are gone from the default path. The host reference path (`HipQwen4::debug_host_selection`)
keeps the old download, `strata_engine::qsa::selection` and upload unchanged.

**Why the order is the CPU's.** Every score is a sum of `max(dot, 0)` terms, so no score is NaN (the CPU's `f32::max` and
HIP's `fmaxf` both return the non-NaN operand), and the CPU's comparator (score descending, equal scores by lower index,
`-0.0 == 0.0`) is a total order whose ranks are a permutation. The attention kernel walks the list in order with 8-cell
softmax groups, so the device list is ascending, exactly as `selection` sorts it.

**Tested (synthetic only; `hip` build, RX 9070 XT).**
- `crates/strata-hip/tests/qsa_select_device.rs`: 400 seeds (ratios 1..16, ragged tails, widths both `top_k + ratio - 1`
  and random in range, scores from continuous, few-level, all-zero, all-equal, `+inf`/`-0.0` mixes, 332 with ties): 0 differing
  cell sets and 0 differing rank vectors against `selection` and a CPU sort; the 2051 budget edge (dense refusal at 2051,
  identical selections at 2052..2200); the ascending order under full ties.
- `crates/strata-hip/tests/qwen4_synth_qsa.rs`: the same synthetic `qwen4exp` run on the device and on the host switch, in two
  configurations: every layer on the device, and layer 0 on the CPU (the layer split the real pack runs under the 6 GB cap;
  there the per-token path serves every position). Logits are bit-identical at every position with recording off (the shipped
  default) and on (40 tokens, width 7; 2060 tokens past the 2051 budget, `top_k = 2048`, 18 selections): 0 differing elements
  in all four runs. The recorded cell sets and scores are identical and the device cells equal `selection` over the scores.
- Mutations (one each, restored, diff clean): tie-break flipped (kernel tests fail: 318 differing sets), partial block
  from its end (258 differing sets), tail dropped (kernel and engine tests fail; logits differ, 3072 elements on the
  40-token run), offset off by one (kernel tests fail), and the per-token dense guard `>` changed to `>=` (caught on the
  layer-split run: the device refuses the 7-cell selection, `hip forward: Invalid(...)` at position 6). The first engine
  test version ran only the all-device model, where positions up to the width go through the token-batched path, so the
  guard was not reached there; the split configuration closes that gap.

**Readback avoided (exact arithmetic, per sparse layer per token).** The block-score download was `4 * floor(n_cells / ratio)`
bytes and the cell-list upload `4 * width` bytes. At the 2060-token example (`ratio` 4, 515 blocks, width 2051): 2060 bytes
down and 8204 bytes up per sparse layer per token. The default path has no QSA readback at all.

**Not claimed.** No speedup: no timing was taken (the Swift pack cannot run whole under the 6 GB cap on this machine, and the
synthetic model is too small to time the selection). The rank kernel is O(blocks^2); at 8192 blocks (32k cells at ratio 4)
that is 67 M comparisons per sparse layer per token, not measured. The delta-net layers still download `beta_raw`/`alpha_raw`
per token, and the MoE router ids are still read back per layer on the per-token path, so the token still has host syncs.
No real-file run of the device selection.

## Addendum (ninth pass): where decode time goes on a layer split at long context (CPU-tail attention)

The open item was "profile the CPU-tail attention at long context: its cost is not separated from the HIP layers". Measured with the
engine's own phase accounting (S23-R018 `layers_device`, `layers_cpu`, `head`, `embed`, `sample`; no timer was added to the CPU
engine, ADR 0020) and `perf record` on the real file. Hand-run test: `crates/strata-server/tests/hip_cpu_tail_profile.rs`
(ignored; `STRATA_REAL_QWEN3MOE=... STRATA_REAL_CAP_MIB=6144 cargo test --release -p strata-server --features hip --test
hip_cpu_tail_profile -- --ignored --nocapture`; `STRATA_REAL_PERF=<file>` runs `perf record -p` around the last length's decode).

**Setup.** Qwen3-30B-A3B Q4_K_M, `HipEngine::open_with_budget` with a 6144 MiB cap: 15 of 48 layers on the device, 33 layers and the
head on the CPU (32 hardware threads available, default thread pool). For each context length L the prompt prefix is read by a
request (this also measures the prompt read), then the same prompt is decoded for 24 tokens; the prefix cache serves the prompt, so the
timed request is decode at context about L. Milliseconds per generated token, one run per length (the phase seconds sum
over the 24 tokens), card idle, `strata.service` unloaded, no build running:

| context L | device layers | CPU layers | head | other (wall minus the named phases) | total | prompt read (new tokens) |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 13.8 | 70.7 | 5.5 | 3.8 | 94.0 | 4.8 s (64) |
| 256 | 13.8 | 106.4 | 5.6 | 5.4 | 131.3 | 17.9 s |
| 512 | 14.2 | 147.9 | 5.5 | 7.3 | 175.1 | 33.3 s |
| 1024 | 14.9 | 245.8 | 5.5 | 11.4 | 277.8 | 100.9 s |
| 2048 | 13.1 | 433.3 | 5.4 | 19.4 | 471.4 | 357.9 s |

**Finding 1: the CPU layers are the whole growth.** The device layers (about 14 ms) and the head (5.5 ms) do not move with context. The
CPU layers grow linearly, about 0.18 ms per context token (0.16 to 0.19 between the steps), from a floor of about 59 ms (the 33
layers' MoE, projections and norms at L near 0). At 2048 tokens the attention part is about 374 ms: 86% of the CPU layers and 79% of
the decode step. The unattributed "other" time also grows (3.8 to 19.4 ms); its cause was not isolated (4% of the step at 2048).
The prompt read on the CPU tail is slow at long context for the same reason (358 s for the last 1024 tokens at about 0.35 s each).

**Finding 2: it is serial attention.** `perf record -F 199 -g` on the decode of 40 tokens at context 1024 (a separate run, 10.7 s
window, all 32 threads, CPU layers 244 ms/token, as in the table): the calling thread is the busiest (1526 samples of about
16,300 in all; each of the 31 rayon workers about 470), and about 85% of its samples are `strata_engine::attention::attend_core`
with its `dot_f32`, `softmax` and `fmaf`. `attend_core` alone is 7.7% of all samples, which is one thread busy for about 60% of
the window. So the attention of a token runs on one thread, in `attend_core`, while the pool's workers wait; the waiting shows
as rayon's `crossbeam_epoch`/`Stealer::steal`/`sched_yield` and kernel scheduling (about 30% of all samples). The K-quant
matvec (`simd::x86::k_block`, `dispatch`, `unpack_scales_mins`) is about 33% of all samples and is spread over the workers.

**What this does not say.** One model, one split (15 of 48), one run per length; the 1024 row differs by about 4% between the two
runs (277.8 and 267.0 ms/token), so read the table to that precision. The perf run's function shares are over all threads and a
single decode window. Nothing was changed in the engines.

**Option, built in the tenth pass below.** Run `attend_core` across the heads on the rayon pool. The heads are independent and each
head's arithmetic would stay as it is, so the logits would stay bit-identical (the S17 snapshot harness and the llama.cpp oracle
tests would be the check); the reference CPU engine's `attend_core` is shared by every architecture. If the 31 idle workers could
take the attention of a token, the 374 ms at 2048 tokens could drop toward the floor of the MoE part; not estimated further.
Alternatively, run more layers on the device (a larger cap) or the HIP attention for the tail (not built).

## Addendum (tenth pass): `attend_core` spreads the query heads over the rayon pool

The option of the ninth pass, built. `strata_engine::attention::attend_core` (shared by every CPU architecture, the reference
engine and the CPU tail of every device layer split) now runs its query heads on the rayon pool from 64 attended cells on
(`PAR_MIN_CELLS`; below it the pool's wake-up costs more than a head's work). The keys and values are dequantised in parallel
into one buffer per kv head, then each query head computes its own scores, softmax and value sums into its own slice of the output.
Every head's arithmetic is the same instructions in the same order as before, with no reduction across heads, so the output is
bit-identical. The one-thread path stays as it was and is the path below the threshold.

**Evidence.** `attention::tests::the_parallel_heads_give_the_single_thread_bits`: parallel and one-thread bits equal for the five
cache formats (F32, F16, Int8, Q4, K8V4), with and without the output gate and the QSA selection, grouped heads (8 query over
2 kv), cell counts 1, 5, 63, 64 and 200; a mutant (the kv head taken as `h % nkv`) fails it. `scripts/ci.sh` exit 0 (1303 + 572
tests), which includes the llama.cpp bit-identity oracles on the synthetic models, the real-file ones are hand-run and were not
re-run. Clippy `-D warnings` clean.

**Real file** (the ninth pass's setup and test, ms per generated token, one run per length, before in brackets):

| context L | device layers | CPU layers | total | prompt read of the new tokens |
| --- | --- | --- | --- | --- |
| 64 | 13.5 | 70.7 (70.7) | 93.8 (94.0) | 5.1 s (4.8) |
| 256 | 13.7 | 75.7 (106.4) | 99.2 (131.3) | 15.0 s (17.9) |
| 512 | 13.8 | 88.8 (147.9) | 112.9 (175.1) | 21.1 s (33.3) |
| 1024 | 15.5 | 133.3 (245.8) | 161.4 (277.8) | 57.2 s (100.9) |
| 2048 | 16.8 | 208.2 (433.3) | 240.3 (471.4) | 172.2 s (357.9) |

At 2048 tokens a decode step takes 240 ms instead of 471 (1.96x) and the prompt read 172 s instead of 358. The CPU layers still
grow with context, now about 0.073 ms per context token (0.18 before), from the same floor of about 59 ms, so attention is still the
growth driver and still the larger part of the CPU layers at 2048 (about 149 of 208 ms). Not done: where the rest of the
attention time goes (the per-head gather of the value column, `col`, is a strided pass over the values and runs once per output
dimension per head; the dequantisation is cheap for f32 and f16 caches), no `perf` run after the change, one run per length
(about 4% run-to-run, as before), one model and one split.

**Real-file bit-identity (checked afterwards).** The real-file llama.cpp oracles read 5-token prompts, below the threshold, so
they exercise only the one-thread path (they reproduce their documented numbers exactly after the change: Qwen3-30B 5.093e-2 = 0.61x,
Qwen1.5-MoE 9.511e-2 = 0.97x, Mixtral 5.685e-2 = 0.32x, Qwen3.6 worst 6.941e-2 and KL 4.190e-3, which shows nothing else moved).
The parallel path is checked by `crates/strata-engine/tests/long_context_real.rs` (ignored): a 300-token prompt read as one batch
plus eight greedy decode steps, all logits hashed (FNV-1a over the f32 bits). Built at the commit before the change and at the
change, on the real Qwen1.5-MoE Q2_K and Qwen3-30B Q4_K_M files: the prompt-row hashes (`82160df9286c1573`, `cc269c0b163ede36`), the
decode hashes (`c9abc5d8457e94b9`, `d9d45648cdfea9ff`) and the greedy tokens are identical. The other three architectures were
checked the same way afterwards (same two builds; `STRATA_REAL_MIXTRAL`, `STRATA_REAL_QWEN35`, `STRATA_REAL_QWEN4EXP`): Mixtral-8x7B Q2_K
(300 prompt tokens, 8 decode steps: prompt `4fac130f4e618901`, decode `1b8f3fb4afc0937e`), Qwen3.6-35B-A3B IQ2_M (`e674dd3259457105`,
`a5c9d598beeacd68`) and the Swift IQ2_XS pack, `qwen4exp` with its gated attention (100 prompt tokens, 4 decode steps because the pack reads
about two tokens a second: `47d2f5107b7ea1ec`, `20e6714706fd0e3c`): identical on both builds, tokens included. So all five architectures
are bit-identical across the change at a context that reaches the parallel path. Not covered: quantised KV formats and the QSA selection
on a real file (the unit test covers every format and a selection on synthetic data), and prompts past the Swift pack's dense range.

## Addendum (eleventh pass): the value columns are transposed once per kv head

**Profile (`perf`, Qwen3-30B Q4_K_M, 2048 tokens, 24 decode steps, 6144 MiB cap, one run).** In `attend_cells` the per-head closure was
40.2% of self time, nearly all of it the scalar strided gather `col[p] = vbuf[p * hd + d]` that fed each value dot. The Q4_K matvec
(`k_block` and dispatch) was about 13.7%, `dot_f32` 4.4%, rayon steal and spin about 10-12%, `KvStore::read` 1.4%. The gather ran once
per query head, so each kv head's values were gathered `group` times (8 for Qwen3).

**Change.** The values of each kv head are transposed once (`vt[d * n_pos + p]`, parallel over `(kv head, d)`), and each query head dots
a contiguous column. The dot order is unchanged. The one-thread path transposes once per kv head the same way.

**Evidence.** The parallel-equals-serial unit test passes. The real-file long-context fingerprints (`long_context_real`) are identical to the
recorded hashes on Qwen1.5-MoE Q2_K, Qwen3-30B Q4_K_M and Mixtral Q2_K (hashes above). Qwen3.6 and the Swift `qwen4exp` pack were NOT
re-run (the files are not in `/data/rusty-strata-models`); their recorded hashes rest on the tenth pass, and the change is the same
arithmetic in the same order.

**Speed: modest and not cleanly measured.** One run at 2048 tokens: CPU layers 180.8 ms against 193.1, total 212.2 against 225.8 ms/token
(about 6%), but the host load average was 7-12 during the run and the run-to-run noise is about 4%, so the gain is real only in direction.
The profile suggests more than 6% was available from the gather, so the remaining cost is probably the memory traffic of `fill` (dequantise
the whole cache every token) rather than the gather. Not measured: a profile after the change.

## Addendum (twelfth pass): a device-side kernel trace of one decode token

**Setup (one run, no repeats).** `rocprofv3 --kernel-trace --memory-copy-trace` around `where_decode_time_goes_on_a_layer_split_at_long_context`,
Qwen3-30B-A3B Q4_K_M, 6144 MiB cap, 15 device layers, 256-token prompt, 16 decode tokens. Test totals: device 12.5, CPU layers 74.1, head 5.5,
total 98.3 ms/token. Per token: kernel time 7.1 ms, gaps between kernels 5.8 ms (about 1416 dispatches, about 4 us each, about 94 per layer).

**Kernel shares (of kernel time).** `k_matvec_q8k_exact` 38.4% (340 calls, 8 us), `k_quantize_q8_0` 13.9% (165 calls), `k_quantize_q8_k` 13.7%
(421 calls), `k_matvec_q6k_lanes` 7.6%, `k_silu_mul` 5.1%, `k_attention` 5.0% (15 calls, 24 us), router matvec 3.9%, `k_router` 3.1%,
`k_rms_norm` 2.8%, `k_axpy_weight_dev` 2.7%, the rest under 2% each. The expert matvecs are launch-bound (8 us average).

**Candidates (estimates from the trace, none implemented or measured).**
1. Quantise the layer input to Q8_K once instead of per matvec (`qwen3moe.rs` `Mat::matvec`/`matvec_rows`): about 270 launches per token.
2. The 165 `quantize_q8_0` launches per token have no consumer on this file (no `k_matvec_q8_0` in the trace); verify before skipping, since it needs a per-model flag.
3. One launch per layer for the 8 experts' gate and up matvecs (about 240 launches per token).
4. Fuse `silu_mul` with the following quantise; fold `fill_zero` into the first axpy.
5. A HIP graph per device-layer block, against the 5.8 ms of gaps (unverified whether enqueue or the GPU is the limit).

**Why none is scheduled.** The whole device section is 12.9 ms of a 98 ms token at 256 tokens (17 of 212 ms at 2048): even removing all of it
leaves the CPU tail, which is where the time is. The realistic gain of candidates 1-3 together is a few ms per token (a few percent), for changes
in the largest HIP file. Do them if the device share grows (a model with more device layers, or a faster CPU tail); the trace is the starting point.

## Addendum (thirteenth pass): the layer input is quantised once, and dead Q8_0 quantisations are skipped

**Change** (`crates/strata-hip/src/qwen3moe.rs`, the chunk path `step_rows` only; the single-token `step` path is unchanged). The Q8_K rows of a layer
input are made once into `tq_d/tq_qs` and read by q, k, v (attention input) and by the router, gate and up of every slot (FFN input), through
`Mat::matvec_rows_pre`; before, each matrix quantised the same input into its own scratch (19 times per layer at 8 used experts). `quantize_q8_0` now runs
only when a consuming matrix is Q8_0, IQ4_NL or Q2_0 (`Mat::wants_q8_0`); on the Qwen3-30B Q4_K_M file nothing consumed it (it was 165 launches per token).
The bucketed branch reuses the same `tq` rows instead of quantising again.

**Evidence.** Bit-identical to the commit before it on the three real files that were run (Qwen3-30B Q4_K_M 15 of 48 layers, Qwen1.5-MoE Q2_K 24 of 24,
Mixtral Q2_K 11 of 32): the same worst-case numbers, run against the old tree. strata-hip 111 passed, strata-server hip 410 passed. Decode, device
section at 256 tokens: 10.3 and 10.3 ms/token in two plain runs against 13.3 in one plain run of the old tree (and 12.5 in the earlier traced runs);
traced, it is 992 dispatches per token against about 1416 and 0 `quantize_q8_0` launches against 165, but the trace windows were segmented differently,
so only the launch counts are comparable, not the kernel times. One control run is thin: treat about 3 ms as the estimate, not a measurement.

**Not covered.** Qwen3.6 and the `qwen4exp` pack (no files here). The Mixtral and Qwen3 HIP-vs-CPU parity tests fail at the commit before this change
(see the next addendum, if present): their documented numbers do not reproduce.

## Addendum (fourteenth pass): the Qwen3-30B and Mixtral HIP-vs-CPU real-file parity numbers moved; bisected, not explained

**Observation.** On this machine at `c12f607` the hand-run real-file parity tests (`tests/moe_real_hip.rs` for Mixtral and the Qwen3-30B test, 6144 MiB, 15 of 48
and 11 of 32 layers) fail: Qwen3-30B worst relative 1.147e-1 against the 8.309e-2 floor (documented 5.656e-2), Mixtral 2.105e-1 against 1.804e-1 (documented 6.210e-2);
top-1 agrees on all five tokens. Qwen1.5-MoE passes (7.306e-2). These tests are `#[ignore]` and not in `scripts/ci.sh`, so nothing flagged it.

**Bisect (Qwen3-30B, 205 candidate commits, each built in its own worktree).** Token-1 worst relative: 5.656e-2 up to `1cfbe1b` (the documented value);
`7e19061` ("block-parallel K-quant/IQ matvec ... `-ffp-contract=off`") makes it 5.939e-2, makes token 0 exactly 0 (from 6.3e-3) and adds a top-1 flip at token 3
(HIP 220, CPU 262); `3424c8ac` ("exact expf") makes it 1.147e-1 and removes that flip (tokens 2-4 move closer to the CPU: token 4 from 3.97e-2 to 2.63e-2). Every later commit
up to HEAD gives the same 1.147e-1. Neither commit touched the CPU engine or the test.

**What this does and does not say.** Both commits made the device arithmetic closer to the CPU engine's, and the documented numbers predate them. The jump is a
single constant value, which suggested one discrete difference. A first candidate, the device attention kernel's float order, was **tested and is wrong**
(`tests/attention_vs_cpu_hip.rs`: 33 shape/length cases, device equals the CPU engine bit for bit). The cause is in the sixteenth pass below.

**Status (superseded by the sixteenth pass).** At the time of this entry the two tests failed and were not loosened, because the cause was not shown.

## Addendum (fifteenth pass): one launch per matrix for the routed experts of a single token

**Change** (`qwen3moe.rs` `step_rows`, only for `n == 1` and the non-bucketed branch). The `used` slots' gate, up and down matvecs were one launch each per slot
(plus `silu_mul`, the Q8 quantisation and a `k_axpy_weight_dev`: about 48 launches per layer at 8 used experts). They are now `used` rows of one launch per matrix:
`Mat::matvec_slots` reads one broadcast activation row (strides 0) with expert `ids[r]` for row `r`, outputs go to the pair buffers (`pgate`, `pup`, `pout`), and
`combine_pairs` adds the slots in order from 0.0, which is the order of the fill-zero-then-axpy sequence it replaces. No kernel changed; the rows kernel already
read an expert id per row. A chunk of two or more tokens keeps the old per-slot path (or the bucketed one).

**Evidence.** strata-hip 111 passed, strata-server hip 410 passed (as before). The per-token 'worst relative' lines of the three real-file HIP tests (Qwen1.5-MoE, Mixtral,
Qwen3-30B) are identical to the previous commit's. Device ms/token at 256 tokens, 15 of 48 layers, three alternating runs each: 8.5, 8.5, 8.4 against 10.3, 10.6, 10.5
(about 19%); a traced run gave 347 dispatches per token. **Not covered:** only `qwen3moe`'s `step_rows` changed. `moe.rs` (Qwen2/Mixtral, which reuse `Mat` and the chunk
buffers), `model35.rs` and `model4.rs` each have their own `step_rows` and still run one launch per slot, so the same grouping is open there; the bucketed branch is unchanged; no HIP fingerprint test exists for a long context.

## Addendum (sixteenth pass): the device `cosf`/`sinf` were not the host's; the rotary angles now come from a host table, and the HIP logits equal the CPU engine's bit for bit

**Cause.** The rotary kernels computed `cos` and `sin` of each pair's angle with the device math library. The CPU engine uses the host libm. They differ in
the last bit for 77,143 of 537,600 values (14%) over the angles Qwen3 uses (`tests/rope_vs_cpu_hip.rs`, before the fix). Position 0 has angle 0 for every
pair, where both give 1 and 0 exactly, which is why token 0 was exact and token 1 was not; the first layer alone (`STRATA_HIP_SPLIT=1`) already differed at
token 1. One last-bit difference in a rotation then moves the logits by up to 1e-1 relative to the largest (the file's own sensitivity, 8.309e-2 under a 1e-5
nudge, S17b). This was not a regression of the "exact expf" and "-ffp-contract=off" commits (`3424c8ac`, `7e19061`): they made the other kernels exact, which
made the remaining difference stand out; the documented numbers (5.656e-2 and 6.210e-2) were never exactness.

**Fix.** `Hip::rope_cfg` builds, for each launch, a device table of the (cos, sin) pairs of the launch's positions with the engine's own
`rope_pair_cos_sin` (so the values are the CPU's by construction, whatever libm the host has, and the linear and YaRN scalings are covered), and
`RopeCfg::tab` carries its address to `k_qk_norm_rope` and `k_rope`. The tables are cached per (rotate length, rows) and refilled only when the first position
changes, so a token costs one small upload, not one per layer; a change of scaling clears them. The pairs on the imrope extra track (angle 0) and a
`theta_scale` that is not the scaling's (a hand-made value in kernel tests) keep the device computation. No FFI signature changed.

**Evidence.** Hand-run real files, logits equal to the CPU engine on all five prompt tokens (worst relative 0e0, top-1 agrees): Qwen3-30B Q4_K_M at
`STRATA_HIP_SPLIT` 1 and at the default 15 of 48 layers, Mixtral Q2_K 11 of 32, Qwen1.5-MoE Q2_K 24 of 24. `scripts/ci.sh` exit 0 (1306 + 572 tests);
strata-hip and strata-server hip suites pass. **Not run:** Qwen3.6 and the `qwen4exp` pack (no files here), which use the same rope kernels with the
extra track; their real-file floors in `qwen35_real_hip.rs` / `qwen4_real_hip.rs` are unchanged and unverified against this change.

**Tests added.** `tests/rope_vs_cpu_hip.rs`: device (cos, sin) equal the CPU's for base 1e6 and 1e4, linear x4 and YaRN x8, rotate lengths 128 and 64, positions 0..2100
one token at a time and row-batched chunks of 2, 3 and 16 at six start positions, plus a cache test (two rotate lengths alternating at one position, then a scaling
change); with the table disabled it fails at position 1. `tests/attention_vs_cpu_hip.rs`: the decode attention equals the CPU engine's `attend_ungated` bit for
bit (three head shapes, 1 to 200 cells; passes). The three real-file parity tests (`moe_real_hip.rs`, `qwen3moe_real_hip.rs`) now assert logit equality to the CPU
engine instead of a noise floor, and `STRATA_HIP_SPLIT=n` selects the split.

## Addendum (seventeenth pass): the other three architectures take the fifteenth pass's grouped launches

**Change.** For a single token (`n == 1`, `used <= 16`) the routed experts run as `used` rows of one launch per matrix, then `combine_pairs`, in `moe.rs` (Qwen2-MoE,
Mixtral), `model35.rs` (Qwen3.6) and `model4.rs` (`qwen4exp`); a chunk of two or more tokens keeps the per-slot path. `moe.rs` also takes the thirteenth pass's
shared Q8_K quantisation of the layer inputs (attention input, and the FFN input shared by the router, the routed gate and up, and the shared expert) and skips
`quantize_q8_0` calls no matrix reads. `model35.rs` and `model4.rs` got three buffers each (`pgate`, `pup`, `pout`) in their chunk work; their down matrices use their
own Q8_K scratch (it holds 16 rows) for the `used` rows, and their attention/GDN halves and shared-expert path are unchanged.

**Evidence.**
- Real files, Mixtral Q2_K (11 of 32 layers) and Qwen1.5-MoE Q2_K (24 of 24): the hand-run parity tests assert the logits equal the CPU engine's bit for bit (sixteenth pass) and pass.
- strata-hip and strata-server hip suites pass; `scripts/ci.sh` exit 0.
- The qwen4exp test `qwen4exp_token_batched_chunks_equal_the_one_token_path` (hyper-connections, delta-net, gated attention, a QSA indexer, PLE) compares chunks of 1, 3, 5 and 11 tokens (the one-token chunks now take the grouped path)
  with the unchanged one-token `forward_residual` path, bit for bit, and passes. The recurrent Qwen3.6 fixtures pass likewise.

**Not covered.** No real Qwen3.6 or `qwen4exp` file here, so those two are checked on synthetic fixtures only. **No timing was taken** for any of the three: the gain is estimated from the launch count
(about 40 fewer launches per layer at 8 used experts) and measured only for Qwen3 (fifteenth pass). The Qwen3.6 and `qwen4exp` shared-expert gate still downloads one value per row per layer
to the host (the CPU's `exp`); that round trip is a separate cost not touched here.

## Eighteenth pass: real-file re-runs after the rope fix and grouped launches

Hand-run, one at a time, under the 12 GB cap, on `dca9ee4` (`scripts/ci.sh` exit 0, 87 s):
- **Qwen3.6-35B-A3B UD-IQ2_M** (`~/src/strata-eval/baseline/`, 11.5 GB; the earlier "no files here" note was stale): `qwen35_real_hip`, budget 6144 MiB (21 of 40 layers) and 11000 MiB (39 of 40): worst relative **0e0**, top-1 5/5 (was 4.479e-2 before the host-made rope table). HIP logits equal the CPU engine bit for bit on this file too. Grouped expert launches (17th) are exercised on a real recurrent file by this run.
- **`expert_place_real`** (Qwen3-30B Q4_K_M, three placement configs): top-1 16/16, worst 0.000e0 (0.00x the 8.309e-2 floor) in all three.
- The `Qwen3.8-...-Distill-Q6_K.gguf` in the same directory is a truncated download (515 MB file, tensor data ends at 845 MB): unusable.
- Still not covered: `qwen4exp` (no pack that fits), Qwen3.6 grouped-launch *timing*.

**Shared-expert gate left on the device (same pass).** `model35.rs` and `model4.rs` (one-token and chunk paths) no longer download the gate input, run `silu(z)/z` on the host and upload it: they call the existing `axpy_silu_gate` kernel (glibc `expf` port, the one `moe.rs` already uses). Evidence: `cargo clippy -D warnings` clean, `cargo test -p strata-hip` all pass, the real Qwen3.6 IQ2_M file stays at worst 0e0 through the one-token path. The chunk paths are covered by synthetic tests only, and **no timing was taken** (it removes one sync per layer per chunk; the size of the gain is unmeasured). The `sgate` buffers are gone.

## Addendum: open-list triage (nothing built; reasons recorded)

Checked against the twelfth-pass trace and the current numbers, for the items the README open list still carried:

- **Faster Q6_K kernel: not scheduled.** `k_matvec_q6k_lanes` is 7.6% of 7.1 ms kernel time per token (about 0.5 ms) in a 98 ms token on Qwen3-30B; even a 2x kernel gains about 0.3 ms (0.3%), and it would have to stay bit-identical to the CPU engine. Revisit only if a model puts many more Q6_K layers on the device or the CPU tail shrinks.
- **Expert-bucketed path for Mixtral / Qwen2-MoE: not scheduled.** The Qwen3 gain (prefill about 1.8x) is measured only on the 48/48 offload configuration and only for offloaded experts; with VRAM-resident experts it was not faster. Mixtral Q2_K runs 11 of 32 layers here and Qwen2-MoE 24 of 24 (resident), so neither real file exercises the offloaded-expert prefill. Nothing measured says a user of either file waits on it.
- **MTP re-measurements (longer or more prompts, sampling modes): not run.** The Swift pack is 68 GB on a 62 GB machine and MTP decodes at about half the plain rate (0.84 against 1.92 tok/s on HIP, fourth pass), so each configuration is tens of minutes per nine requests for a conclusion that more prompts would only refine. Open if wanted.
- Cross-layer slot rebalancing: designed (ADR 0021 addendum), small expected gain on the one file measured.

## Addendum: MTP on four new prompts, a long prompt and seeded sampling (HIP, Swift IQ2_XS)

**Setup.** `strata serve --device hip --mtp mtp-q2_0.gguf` against plain `strata serve --device hip`, same pack, `device.vram_budget_mib = 5500` (6 of 48 layers on the device, 8192 context), VRAM
guarded at 12.8 GB (never tripped; the card idled at 2.2 GB afterwards). Four prompts not used before (a hash-map explainer, the fall of Rome, a pasta recipe, and a
1063-token prompt: a design note to summarise), each greedy and sampled (temperature 0.8, top_p 0.95, seed 7), 144 tokens each, one request per cell, one warm-up. Decode rate = output
tokens / the server's own decode time; drafts from the `/metrics` totals. Driver: scratch, not in the repo.

| | plain | `--mtp` |
|---|---|---|
| greedy decode tok/s, median (min..max) of 4 | 4.78 (4.29..4.87) | 1.88 (1.67..2.17) |
| sampled decode tok/s, median (min..max) of 4 | 4.58 (4.37..4.76) | 1.74 (1.45..1.89) |
| greedy acceptance | - | 357 / 651 = 54.8% (by prompt 60%, 50%, 54%, 56%) |
| sampled acceptance | - | 330 / 735 = 44.9% (by prompt 51%, 43%, 47%, 39%) |
| text equal to plain | (reference) | **8 of 8**, sampled included (same seed) |

**Reading.** Acceptance is about 55% greedy and 45% sampled, in line with the 47-52% of the earlier runs; the long prompt did not change greedy acceptance (56%) and lowered
sampled (39%). MTP decodes at about 0.4x the plain rate here, so the finding stands and is stronger than before: the plain rate on this run (4.6-4.8 tok/s) is much higher than
the 1.92 run (the pack is now cached and the CPU decode fast paths of ADR 0022 landed in between), while the MTP path did not speed up with it. Text equality holds in
both modes.

**Limits.** One request per cell (no repeats), one pack, one split (6 of 48 layers), 144 tokens. The vocab config (`--mtp-draft-vocab`) was not re-run. The plain sampled requests show a
first-token time of 0.2-0.3 s on a prompt just served greedy (probably the engine's own prefix reuse, which is separate from `model.prompt_cache`; not verified), while the MTP runs paid the full prefill each time (227 s for the long one);
this asymmetry affects first-token times only, not the decode rates above, and was not checked further.

## Addendum: MTP repeats, the draft-vocab config, and the prefix-reuse question (same setup as the addendum)

Three more passes of the same eight requests (4 prompts x greedy/seeded-sampled, 144 tokens, HIP 6 of 48 layers, 5500 MiB), one request per cell per pass, `cached_tokens` recorded this time.

| pass | greedy decode tok/s, median (min..max) | sampled | greedy acceptance | sampled acceptance | text equal to the first plain pass |
|---|---|---|---|---|---|
| plain (11-08) | 4.78 (4.29..4.87) | 4.58 | - | - | (reference) |
| plain, repeat | 5.10 (4.92..5.12) | 5.09 | - | - | 8 of 8 |
| `--mtp` (11-08) | 1.88 (1.67..2.17) | 1.74 | 357/651 = 54.8% | 330/735 = 44.9% | 8 of 8 |
| `--mtp`, repeat | 1.96 (1.75..2.20) | 1.74 | 357/651 = 54.8% | 330/735 = 44.9% | 8 of 8 |
| `--mtp --mtp-draft-vocab data/draft_vocab.bin` | 1.76 (1.69..2.27) | 1.62 | 345/687 = 50.2% | 322/759 = 42.4% | 8 of 8 |

**Reading.**
- Acceptance counts repeat *exactly* (357/651 and 330/735 in both `--mtp` passes: the run is deterministic, so a repeat tells nothing about acceptance); decode medians moved by 4-7% between passes (plain 4.78 -> 5.10, `--mtp` 1.88 -> 1.96), which is the spread to read the other differences against.
- The draft vocab lowers acceptance (50.2% against 54.8% greedy, 42.4% against 44.9% sampled) and decode (1.76 against 1.88-1.96, 1.62 against 1.74): inside or at the edge of the pass-to-pass spread for decode, but not better in any cell, so there is no case for it on this pack. Text equals plain in all eight requests.
- MTP stays at about 0.35-0.4x the plain decode rate in every pass.
- **Prefix reuse (answered).** The plain server reported `cached_tokens` of 38, 33, 33 and 1063 on the four sampled requests, each the full prompt of the greedy request just before it (and 0 on the greedy ones), with `model.prompt_cache = 0`. Both MTP passes reported 0 everywhere. So the plain device engine reuses the previous sequence's prefix on its own (the S19-R101/R105 prefix reuse, separate from the saved-prompt cache), and the MTP path does not: a repeated prompt pays its whole prefill again (227-241 s for the 1063-token one). That is a behaviour difference of the MTP path, measured here, not a fix; whether the MTP path should reuse prefixes is open.

**Limits.** One request per cell per pass; three passes of the same eight requests; one pack and split; the draft vocab is the shipped English + CJK one.

## Addendum: the Swift pack runs whole on the device with its experts in host memory (correction of an earlier claim)

**Correction.** This ADR (limits of the third pass) and ADR 0021 said the 68 GB Swift pack "cannot fit" because its routed experts are 60 GB. Measured from the GGUF tensor offsets
(both shards, 68.1 GB): routed experts `ffn_gate/up/down_exps` = **35.5 GB** (12.1 + 12.1 + 11.3), the single largest tensor is `per_layer_token_embd.weight` at **28.8 GB** (a lookup table, one
row gathered per token, it stays on the host), attention/dense/head about 3 GB. With 58 GB of `MemAvailable`, pinning 29.7 GB of experts fits. The earlier "can't run here" notes were wrong and
nothing had been tried.

**What ran** (`strata serve --device hip` with `device.vram_budget_mib = 6144`, `device.expert_cache_mib = 4096`, `device.expert_adapt_every = 128`, guarded at 12.3-12.8 GB VRAM and 6 GB of free RAM):
`qwen4exp 48 of 48 layers on the device, 29716 MiB of experts in host memory`; VRAM 10.8-11.0 GB, MemAvailable about 21-23 GB afterwards.

| | 6 of 48 layers (plain) | 48 of 48, experts in host memory |
|---|---|---|
| decode, 38-token prompt, greedy | 4.73 tok/s | 6.44 tok/s |
| decode, 1063-token prompt | 4.29 | 6.76 |
| first token, 1063-token prompt (batched prefill) | 241 s | 40.2 s (6.0x) |
| text, greedy, both prompts | (reference) | equal |

This is the first real-file evidence for `qwen4exp`'s token-batched path (the whole model on the device was the stated requirement). The CPU engine on this pack decodes at about 1.9 tok/s.

**Parity (the open "real-file floor after the rope change").** `qwen4_real_hip::the_real_swift_pack_runs_on_hip` at 5500 MiB (6 of 48 layers, the test's own split), five teacher-forced tokens:
worst relative difference **0e0** on every token, top-1 equal on all five: the HIP logits are bit-identical to the CPU engine on the real pack (the numbers were 1.1e-1 against a 3.6e-1 floor; the rope table fixed in the 16th pass made them exact).
The 48/48 placement is checked by text only (greedy and seeded-sampled equal to the 6 of 48 run), not by logits.

**Caveats.** One pack, five tokens for the logit check, two prompts for the 48/48 text check; the 48/48 numbers include the host-memory expert reads (the placement decides the hit rate). A `POST /v1/vram` grow of 7144 MiB I issued first took the
card to 14.3 GB, over the 12 GB test cap; the guard killed the server there (my error: the reserve I asked for was too small), nothing else was affected.

**MTP on the 48 of 48 placement (same eight requests, same day).** Plain: greedy 7.05 tok/s (6.96..7.31), sampled 7.36 (6.67..7.57); the 1063-token prompt's first token 39 s (greedy; 0.6 s on the sampled repeat, prefix reuse). `--mtp`: greedy 1.71 (1.61..1.92), sampled 1.61 (1.34..1.75); first token of the long prompt 157-169 s (no prefix reuse, and a slower prefill than the plain 48/48 path); acceptance identical to the 6-of-48 runs (357/651 and 330/735); text equal to the 6-of-48 plain run on 16 of 16 requests. So putting the whole model on the device speeds plain decoding (4.8 -> 7.1 tok/s) but not MTP (1.9 -> 1.7): MTP is now about 0.23x plain. One request per cell; the MTP head runs on the CPU (S19-R116), which is the likely limit, not measured here.

## Nineteenth pass: Qwen3.6 grouped-launch timing, measured

Hand-run under the 12 GB cap (budgets 11000 and 6144 MiB), one run at a time, `strata bench --device hip --threads 8 --prompt-tokens 64 --gen 32 --reps 3`, Qwen3.6-35B-A3B UD-IQ2_M, two runs per row, decode tok/s (min-to-max inside a run was under 1 tok/s). Three builds, each with only the `bench --vram-budget-mib` flag backported (4077ff8) so the cap holds: **before** = `ea06763~1`, **grouped** = `ea06763` (the seventeenth pass's Qwen3.6/qwen4exp grouped launches), **head** = this tree run with `--cpu-set none` so none of the three pins.

| budget | before | grouped | head |
|---|---|---|---|
| 11000 MiB (39 of 40 layers) | 20.60, 20.54 | 27.61, 27.05 | 28.96, 29.51 |
| 6144 MiB (21 of 40 layers) | 13.22, 13.47 | 14.65, 14.86 | 18.24, 19.24 |

The grouped launches alone are worth +33% decode at 39 of 40 layers and +11% at 21 of 40 (where the CPU share is larger and unchanged). The step from `grouped` to `head` is every later change together (the device shared-expert gate, the rope table, the expert-cache work, the CPU decode speedups of ADR 0022), not attributable to one. Prefill: 106-114 -> 111-114 -> 120-122 tok/s at 11000, about 20 -> 20 -> 29.5 at 6144. One machine, one model, no concurrent load; the `before` and `grouped` builds are not the shipped tree. Closes "Qwen3.6 grouped-launch timing" in the eighteenth pass's open list. `qwen4exp` (no pack that fits) is still untimed.

## Update: the expert-indexed matvec for narrow rows

Measured on the real Qwen3-30B-A3B Q4_K_M file (`strata bench --device hip --vram-budget-mib 12000`, 32 of 48 layers on the card, `rocprofv3`): the expert down projection (K = 768, three Q4_K blocks per row) took 69.2 us per call, 102 GB/s, against 272 GB/s for gate/up, because `native_mmvq_ids_kernel` gives every row a 128-thread workgroup of which most threads have no block. `native_mmvq_ids_narrow_kernel` runs one warp per row and four rows per workgroup, evaluating the four warps' partial sums in the old order (bit-identical outputs); used for Q4_K and Q6_K rows of at most one iteration of blocks (`STRATA_IDS_NARROW=0` opts out). Gate/up 26.0 -> 19.9 us, down 69.2 -> 26.2 us (Q4_K) and 43.2 -> 30.1 us (Q6_K); expert kernel time -38%; the real-file logits equal the CPU engine's (worst relative 0e0). End to end about +2% (inside the bench noise: a third of the layers run on the CPU). Other quant kinds are not measured and keep the old kernel. Details: `research/memory-utilization-audit.md`.

