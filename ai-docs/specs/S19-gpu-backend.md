# S19: GPU backend (device graph, wgpu/WGSL)

Status: **G1 implemented** (test-only harness in the optional `strata-gpu` crate, ADR 0009); G2-G5 not started. No model-file integration, no `--device` option, no engine wiring. One G1 requirement is amended, see S19-R010. Crate target: `strata-gpu` (later: a `Backend` implementation behind `strata-engine`, S11-R001).

## Purpose

Say how a GPU decode path must be organised to be worth building, what it computes, how close it must stay to the CPU reference, how much device memory it may use, and in what stages it is delivered. The spike (ADR 0009, S11-R013) measured that a call-by-call GPU matvec loses to the CPU: each call pays about 80 us of host round trip. So the design rule here is that activations never leave the device inside a token, and the host reads back once per token.

## Sources studied

- `crates/strata-gpu` spike (`src/matvec.rs`, `src/gdn.rs`, `src/gpu.rs`, shaders), ADR 0009 measurements (dispatch gap 5.5-7.2 us, round trip ~80 us, Q8_0 kernel 23 us for 2048x4096).
- `crates/strata-engine/src/{qwen3moe.rs (forward, attend_token), attention.rs (attend_ungated, KvCache), rope.rs (rope_text, pair_cos_sin), ops.rs (rms_norm_weighted, silu, softmax), linear.rs (Matrix::matvec, Q8_0 integer path), quant.rs (quantize_q8_0)}`, `crates/strata-gguf/src/vecdot.rs` (`q8_0_dot_with`: `dall = f16(w) * d_act; sumf += dall * sum_i32`).
- wgpu 30.0.1 (already pinned, ADR 0009): storage buffers, one compute pass with implicit barriers between dispatches, `queue.write_buffer` ordered before submission.

## Execution model: the device graph (S19-R001, S19-R002)

- **S19-R001 One submission per token.** A token's device work is recorded once as an ordered list of dispatches (a `Graph`), executed in one compute pass of one command encoder, and submitted once. Host writes that the graph reads (the input activation, the rope table, the per-token uniform) are `queue.write_buffer` calls issued before the submission. The host reads back once per token, after the submission completes. No host round trip happens between layers or ops.
- **S19-R002 Persistent device state.** Weights are uploaded once as the raw GGUF quant bytes (no host re-layout, S19-R004 reads the blocks in place). Norm gains are f32 and uploaded once. The KV cache is device-resident f32 `[max_ctx][n_kv][head_dim]` per layer and side, appended at the token's position by a kernel inside the graph. Bind groups and per-op parameter uniforms are created at graph construction; the only per-token writes are the input, the rope table and one token uniform `{pos, n_cells}`.

## Ops (S19-R003..R008)

Priority order for quant types: Q8_0 (G1), then IQ2_S (the spike kernel, Q8_K activations, the Swift pack's largest type), Q4_K and Q6_K, then the remaining integer-kernel types (S11-R002). Only Q8_0 exists on the device today.

- **S19-R003 Device Q8_0 activation quantisation.** The activation row is quantised on the device exactly as `strata_engine::quant::quantize_q8_0` (S11-R001): per 32-value block, `amax = max|x|`, `d = amax / 127` (f32), `id = 1/d` (0 when `d == 0`), `q = roundf(x * id)` (half away from zero) clamped to [-127, 127], and the stored scale is `d` rounded to binary16 with round-to-nearest-even (done in integer ops, not with `pack2x16float`). `id` uses the unrounded f32 `d`. Division is WGSL f32 division (accurate to about 2.5 ULP), so a quant can differ from the CPU by one LSB; the quantiser test counts those and allows at most 1 LSB. Measured: 0 of 17,536 quants differ in the test, 2 of 2,097,152 in a random sample, and one origin flip in the layer on shape D, which cascaded (see S19-R010); scales were bit-identical in all samples.
- **S19-R004 Q8_0 x Q8_0 matvec.** Weight blocks are the 34-byte GGUF blocks, read in place. Per block: `dall = f16(w_d) * act_d` (the scale as stored, binary16 decoded exactly, subnormals included); `sumi` is an exact i32 sum of 32 products; the block contribution `dall * f32(sumi)` is accumulated in f32. The integer sum and the per-block combine follow `vecdot::q8_0_dot_with`. The accumulation order across blocks is the device's (one workgroup per row, strided blocks, tree reduction), so results differ from the CPU by float rounding only.
- **S19-R005 RMS norm.** One workgroup per row; f32 sum of squares (the CPU uses f64, so results differ by float rounding); `y = (x * s) * gain`. Used per layer and per head for the query/key norm of qwen3moe (`rows = heads`, `n = head_dim`).
- **S19-R006 RoPE NEOX.** Pair `i` rotates `(i, i + n_rot/2)`, with `n_rot = head_dim` (the only case qwen3moe uses, S17b-R001). The `(cos, sin)` table of the position is computed on the host with the same repeated f32 multiplication as `strata_engine::rope` (`theta *= theta_scale`), then uploaded once per token. WGSL `sin`/`cos` are not used, because their accuracy is only specified near [-pi, pi] and `pos * theta` is far outside it. The rotation itself runs on the device. The rotated key is written straight into the device KV cache at the token's position.
- **S19-R007 Decode attention with GQA.** One workgroup per query head `h`, reading KV head `h / (n_head / n_kv)`. Attends cells `0..n_cells` (`n_cells = pos + 1`, causal). Scores go to a storage scratch of shape `[n_head][max_ctx]`, not workgroup memory (workgroup storage is about 32 KiB on RADV). Softmax in f32 with a max, then a sum, then the weighted V sum. The kernel is correct for `head_dim <= 256`; `n_cells <= max_ctx` is checked on the host.
- **S19-R008 Elementwise.** Residual add and SwiGLU `silu(gate) * up`, f32.
- **S19-R009 Dense SwiGLU layer (qwen3moe attention, dense FFN).** Order: RMS norm; Q, K, V matvecs on the quantised activation; per-head QK norm; NEOX rope on Q and K; K and V appended to the cache; attention; output matvec; residual; RMS norm; gate and up matvecs; silu-mul; down matvec; residual. Each matvec quantises its own input on the device. The attention output and the FFN output are kept in buffers so that the branches can be compared with the CPU on their own.

## Numerics contract (S19-R010)

- **S19-R010 Tolerance, not identity.** Three checks:
  1. **Per stage, chained (STAGE_TOL 1e-3, norm-wise `max|got - want| / max|want|`).** For every stage of S19-R009 the CPU op is run on the device's own output of the previous stage, so each check measures that op alone. Checked on every token of every shape: h1, q, k, v (cache cell), qn, kn, q_rot, the rotated key (cache cell), att, att_o, x1, h2, act, ffn_o, and the output sum. G1 measured worst **4.4e-7**.
  2. **End to end, flip-aware.** The device layer output against the CPU layer run on its own chain, on every token. The CPU chain counts how many Q8_0 quants differ from the device's on the four quantised activations of the token (attention input, attention output, FFN input, SwiGLU activation; each side quantised with `quantize_q8_0`). **If that count is zero, the output must be within 1e-3** (STRICT_TOL). **If it is not zero, the output must be within 2e-2** (END_TO_END_TOL), and the count per stage is printed. Measured: shapes A to C had no quant difference on any token, worst end-to-end 1.6e-7 to 2.3e-7. Shape D had one token (6) with differences `[h1 0, att 1, h2 13, act 128]`, and an end-to-end error of **4.8e-3**.
  3. **KV cache at the end** (STRICT_TOL 1e-3): worst 3.3e-7 measured.
- **What the shape-D exception is.** One attention-output quant on token 6 differs by one step (device -35, CPU -34). The attention output differs by 5e-7 relative between the two sides (f32 accumulation order), which moves one value across a rounding boundary. That single quant step changes the attention branch by about 3e-4 at one element. The residual carries it into the FFN input, where it changes 13 quants, and those changes reach 128 SwiGLU activations. The FFN amplifies the cascade to 4.8e-3 at the output. No stage is wrong: check 1 passes on that token, and check 2 passes against its 2e-2 bound. A float-order difference before any quantiser can flip a quant; the rate on random data is about 1 in 1e6 (2 in 2.1e6 measured). The strict 1e-3 bound therefore holds on every token where the two sides quantise identically, and the layer's output is not bit-stable against a CPU chain. The G4 acceptance criterion is greedy-token agreement over a corpus, not elementwise closeness of the logits.
- Bit-identity is not required. The quantiser is the one exception where a mismatch is counted rather than tolerated (S19-R003).
- **Greedy-token agreement** is a G4 requirement (full model, top-1 under greedy decoding over a corpus). It cannot be tested before a whole model runs.

## Memory budget (S19-R011)

- **S19-R011 Device residency.** Weights resident on the device = the sum of the raw GGUF bytes of the tensors the graph uses (plus f32 norm gains). KV cache = `2 * max_ctx * n_kv * head_dim * 4` bytes per attention layer (f32). The scratch is `n_head * max_ctx * 4` per layer (shareable across layers in G2+). Total device use must stay under the configured budget; the target for the machine is below 1.5 GiB for any test, and the S08 expert plan decides what does not fit. Allocations are per graph and released when the graph is dropped.
- Weights that do not fit are a G3 concern: a RAM-mapped fallback (S08-R012 residency table, updated between tokens, never during one). G1 does not implement it, and a device allocation failure is reported as an error, not a fallback.

## Failure modes (S19-R012)

- **S19-R012 Typed errors, CPU fallback.** No adapter: `Gpu::new` returns `Ok(None)`, and the caller runs on the CPU (`--device auto`, G5). Shape or size mismatches are `GpuError::Shape` before any upload. Device request failures are `GpuError::Device`. A full context (`pos >= max_ctx`) is an error to the caller (S07-R006); the KV cache never wraps. wgpu validation errors currently panic (the default uncaptured-error handler); turning them into typed errors is G2. Device loss is detected only as a failed poll (`GpuError::Device`); a proper device-lost handler, after which the engine discards device state and falls back to the CPU, is G2.

## Config (planned, G5)

`--device cpu|gpu|auto`, default `cpu` until G5 is accepted. `auto` uses the GPU when an adapter exists and the model's device residency fits the budget, otherwise the CPU. Not implemented in G1.

## Milestones and exit criteria

- **G1 (implemented as a test-only harness; S19-R010 amended as recorded there).** Device graph and buffers; WGSL kernels for RMS norm, Q8_0 activation quantisation, Q8_0 matvec, NEOX rope, residual add, silu-mul, KV append and single-token GQA attention; one dense layer (S19-R009) in one submission. **Exit:** per-op host tests against the CPU ops pass (quantiser within 1 LSB, others within 1e-4 norm-wise); the layer passes S19-R010 check 1 on every stage of four shapes (GQA group 1 and >1, head dims 64 and 128) and 12 tokens each, and check 2 with its flip-aware bounds (the strict 1e-3 holds on every token without a quant difference; the one token with differences is explained in S19-R010); mutation checks fail the tests; `scripts/ci.sh` green with and without an adapter; timing reported honestly (adapter, median wall time of encode+submit+wait+readback, GPU timestamp time of the pass, CPU time on the rayon pool; the 50 MB layer may partly sit in the 64 MB last-level cache, so the GPU number is optimistic).
- **G2.** IQ2_S matvec with a device Q8_K quantiser; Q4_K and Q6_K; typed device-lost handling; wgpu validation errors turned into typed errors; shared scratch between layers. **Exit:** each type within 1e-4 of the CPU integer path (S11-R002); a device-lost test (forced if possible, otherwise by review) reports a typed error.
- **G3.** MoE on the device: router softmax and top-k on the device, grouped expert matvec with indirect expert ids read from a device buffer, the gated shared expert (qwen35moe/qwen4exp shape) and the qwen3moe routed-only form; residency with a RAM-mapped fallback per S08. **Exit:** layer-level MoE matches the CPU routing decisions exactly on a fixed seed and the outputs within S19-R010; memory budget test passes at a real expert count.
- **G4.** Full model graph for `qwen3moe` on a synthetic GGUF (embedding, all layers, output head, argmax or sampler readback once per token). **Exit:** greedy tokens equal the CPU engine's over a corpus of prompts; logit relative error within S19-R010 on every step.
- **G5.** `--device cpu|gpu|auto` in config and CLI (S13, S14); real-file runs (the Swift IQ2_XS pack, when it fits the budget, and Qwen3.6). **Exit:** greedy parity on real files; speed measured against the CPU engine on the same machine, with the upstream HIP service not touched (`strata.service` is never stopped or restarted for this).

## Test plan

- Per-op host tests (`crates/strata-gpu/tests/ops.rs`): each op against its CPU counterpart on seeded random data. Quantiser: block scales equal, quants within 1 LSB, mismatch count printed.
- Layer test (`crates/strata-gpu/tests/dense_layer.rs`): shapes A (group 1, head 64), B (group 4, head 64), C (group 4, head 128), D (larger, group 8, head 128); 12 consecutive tokens each; S19-R010 checks 1 and 2 on each token; the final KV cache against the CPU `KvCache`. The CPU reference is `tests/common/layer_ref.rs`.
- Timing (`#[ignore]`, `crates/strata-gpu/tests/bench.rs`, `bench_dense_layer`): median per token for the device layer (wall and GPU pass time) and the CPU layer.
- Every GPU test prints `SKIP` and passes without an adapter or with `STRATA_TEST_GPU=0`. Pass/skip status is checked with a grep of the test output (a skip is not a pass).
- Mutation checks (run, sources restored after each): a rope sign flip fails the layer test and the per-op rope test; a one-cell offset of the K cache write fails the layer test. Recorded in S11 R013.

## Open questions

1. ADR 0002 purity: WGSL shaders are non-Rust source text of our own. The maintainer has not ruled on this (ADR 0009). G1 proceeds under the reading that ADR 0009 records; a backend cannot be accepted until the maintainer confirms it.
2. Subnormal f16 scales: the device decodes weight scales (`f16_to_f32`) and rounds activation scales (`f16_round`) including subnormals, in integer-exact ops. No test uses subnormal scales yet.
3. Whether the per-token host rope table (S19-R006) stays acceptable at long contexts. It is a 64-to-128-float upload per token, so it should; G4 measures it.
4. Attention is one workgroup per head and reads the cache once per head. Long contexts will need a split-KV kernel. Not in G1; measured only at the context lengths the tests use.
