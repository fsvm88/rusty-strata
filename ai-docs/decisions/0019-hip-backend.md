# ADR 0019: the HIP (ROCm) backend

Status: **implemented, first slice**; **server features and kernel speed added** (see "Addendum" at the end). The scope is all five shipped architectures — `qwen3moe`, `qwen2moe`,
`mixtral`, `qwen35moe` and `qwen4exp` — on an AMD GPU (layer/device-layer split to fit a budget), with the CPU reference's
arithmetic orders, strict parity tests on the synthetic fixtures and real-file runs on Qwen3-30B Q4_K_M, Qwen1.5-MoE
Q2_K, Mixtral-8x7B Q2_K, Qwen3.6-35B IQ2_M and the Swift IQ2_XS pack under the 6 GB cap; the remaining device features of
S19 (batched prefill, speculation, slots) are not part of this slice.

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

- **`qwen4exp` slice limits:** the QSA top-k itself still runs on the host over the downloaded block scores (the
  projections, pooling, norm/rope and scores are device kernels, and the selection is the engine's own function so both
  paths choose the same cells); the context is limited by the allocated cache and the server's own limit, not by the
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

**Still open** (not built; each is a typed refusal or absent): batched-matmul prefill (the chunk kernels of S19-R107/R108);
a KV residency window (`--kv-resident`, S07-R005); an expert cache (S08); KV formats other than f32; rope scaling; MTP
drafting on `qwen4exp` and `--mtp-draft-vocab`; the device-side expert dispatch that would remove the per-layer host
sync; the vendored native kernels (IQ4_NL/IQ4_XS/Q2_0) are not CPU-exact.
