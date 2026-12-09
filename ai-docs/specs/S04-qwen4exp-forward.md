# S04: `qwen4exp` forward pass (reference graph)

Status: **implemented and tested; reviewed**. `strata_engine::model4` (+ `qsa`, `deltanet`, `blocks`, `moe`, `ple`). **12/12** requirement ids have tests. Verified on real files: `qwen35moe` (the shared machinery) against llama.cpp layer by layer (re-run after U12: input embedding bit-exact, `l_out-0` 3.770e-7, worst 6.941e-2 at `result_norm` (worst layer 6.124e-2 at layer 31), next-token KL 4.190e-3, top-5 set identical (the last two swap order)) and `qwen4exp` on the Swift IQ2_XS pack (KL 1.6e-2, inside llama.cpp's own flash-attention noise floor). QSA has no context cap once every sparse layer carries its indexer (R020/R060). **Validation tightened** (S04-R001): a file that declares `attention.compress_ratios > 0` but omits the indexer's hyperparameters is now a typed error instead of silently running dense attention, and an indexer with a zero head count or key length is refused (`tests/hp4_validate.rs`, +2 cases). **Dense range and slots:** `dense_limit` is the smallest `top_k + ratio - 1` over sparse layers that lack indexer weights (taking the largest ratio ran a small-ratio layer past its budget), and a file with no sparse layers is uncapped (`usize::MAX`) instead of being refused at `top_k` tokens (`tests/qsa.rs::a_file_with_indexer_metadata_but_no_sparse_layers_is_not_capped_at_top_k`). A slot's n-gram history must be exactly `min(pos, ngram - 1)` tokens inside the vocabulary (`tests/synthetic4.rs::a_ple_slot_with_an_alien_or_extra_ngram_history_is_refused`). The indexer's selection sorts NaN scores last instead of letting them displace finite blocks (`tests/qsa.rs`). **Hostile hyperparameters:** `Hp4::validate` now refuses a zero `hyper_connection.count`/`low_rank` (they divided the stream mix and sized its low-rank state), product overflows in the linear-attention state/window and attention widths, and a broken PLE block: a zero `ple.conv_kernel` used to underflow in `new_state`, a huge `ngram_size * heads_per_ngram` overflowed at load, and a huge derived convolution history could ask for an unbounded per-sequence allocation (now capped at 64 Mi floats, far above any real block). A `ple.layers` entry must name a linear-attention layer. Tests: `tests/synthetic4.rs::hostile_ple_hyperparameters_are_errors_not_panics`, `tests/hp4_validate.rs` (+3 cases, including the linear width overflow). Device-side work for this architecture is S19 (batched prefill, speculation, slot files: all built). Training-side numerics of upstream's own engine (BF16 HC vs this f32 reference) remain out of scope, as the header always said.

## Purpose
Define, mathematically and with exact tensor shapes, what one forward pass of `general.architecture = qwen4exp`
computes: the *reference graph*. This is the contract the CPU reference engine implements first; GPU backends and
optimised kernels must agree with it within the tolerances set in S11.

## Sources studied (all read in full unless noted)
- `third_party/llama.cpp/src/models/qwen4exp.cpp` (1294 lines): hparams loading, tensor shapes, whole graph. **Primary source.** It is upstream's fork of llama.cpp; its header cites transformers/vLLM/SGLang `qwen4_exp` configs as the origin (not checked).
- `conversion/qwen4exp.py` (HF -> GGUF conversion: which gammas are folded to `1+w`, the indexer q/k split, PLE shard concat).
- `src/models/delta-net-base.cpp` L289-L445 (recurrent step), `src/models/models.h` (`build_gdn_l2_norm`), `src/llama-graph.cpp` L1993-L2200 (`build_moe_ffn`), `ggml-cpu/ops.cpp` L5988-L6240 (rope), `src/llama-memory-hybrid-idx.cpp` L273-L570 (QSA block bookkeeping).
- Strata headers `include/strata/kernels/{gr,mrope}.hpp` (confirm the HC maths and rope sector rule; add the numerics notes).
- GGUF header of Swift IQ2_XS (shapes below verified against it).
- **Not read:** `delta-net-base.cpp` chunked/prefill path (L16-L288; must equal the sequential recurrence, spec'd as such), `build_attn` / `build_attn_mha` plain attention internals (standard GQA softmax attention assumed `[UNVERIFIED]`), Strata's own kernels (`src/kernels/*`), the paper (non-technical).

## Implementation status
The shared machinery (hybrid delta-net / attention layers, MoE with gated shared expert, IMRoPE, activation-quantised matmuls) is implemented in `strata-engine` for **`qwen35moe`** and verified against llama.cpp on the real Qwen3.6-35B-A3B IQ2_M model (ADR 0004 M1): layer 0 matches at ~1e-7 relative error, the next-token distribution at KL 4.6e-3 with an identical top-5 (llama.cpp vs itself with flash-attention toggled: KL 2.2e-3). Differences between the two architectures found while doing this: **`qwen35moe` gates the delta-net output with SiLU, `qwen4exp` with a sigmoid** (the line "sigmoid, not silu" in `qwen4exp.cpp` is a real difference, not a comment about the reference); `qwen35moe` has ordinary pre/post RMS norms and `output_norm` instead of hyper-connections; no indexer / PLE. **`qwen4exp` itself is implemented (`strata-engine::model4`) and verified on the real Swift 1.5 IQ2_XS pack** (HC read/write, sigmoid-gated delta net, gated attention, MoE, PLE block, HC output head; dense attention exact while the cache holds <= `indexer_top_k + ratio - 1` = 2051 cells, and the sparse path beyond it once every sparse layer carries its indexer (see the R020/R060 status below; the earlier `Unsupported` refusal is gone)): 48 layers x 5 tokens run in ~7 s on CPU; next-token KL vs llama.cpp 1.6e-2 with an identical top-5 (llama.cpp vs itself, flash-attention on/off: KL 2.6e-2, rel L2 9.8e-2, i.e. the engine is inside the oracle's own noise floor). Layer 0's delta-net internals match to ~2e-7; the first elementwise deviations (5e-4) are single flipped Q8 activation integers (chaotic amplification, see S11). **The earlier gaps in this paragraph are closed:** QSA sparse selection has no context cap once every sparse layer carries its indexer weights (S04-R020/R060), MTP drafting is implemented in `strata-engine::mtp` (S06), and `forward_batch`/`run_batch` provide batch prefill. On the same real pack a session slot round-trips through a model reload (`tests/slotfile_real.rs`: 8-token prompt, 119,487,279-byte slot, same four greedy tokens after the restore). The device work named here has since been built (batched device prefill S19-R107/R108, device speculation R114-R116, device slot files R103/R104); what remains is the unmeasured/limited list in S19.

## Notation
`E`=n_embd=2560, `H`=hc=4 streams, `Dh`=H*E=10240, `R`=hc_lr=320, `V`=n_vocab=248320, `L`=n_layer=48, `T`=tokens in the batch.
GGUF dims list the contiguous axis first: weight `[in, out]` means `y = W x` with `W` stored row-major as `out` rows of `in` (so a GGUF `[2560, 640, 512]` expert tensor is 512 experts of (640 rows x 2560)).
All activations are f32 in this reference unless said otherwise. `rms(x) = x / sqrt(mean(x^2) + eps)`, eps = `attention.layer_norm_rms_epsilon` = 1e-6. `sigmoid`, `silu(x)=x*sigmoid(x)`, `softplus(x)=ln(1+e^x)`.

## Hyperparameters (read from GGUF `qwen4exp.*`; Swift value)
| key | value | use |
| --- | --- | --- |
| block_count | 48 | L |
| embedding_length | 2560 | E |
| attention.head_count / head_count_kv | 24 / 2 | full-attention heads |
| attention.key_length = value_length | 256 | head dim `dh` (must be equal) |
| rope.dimension_count / freq_base / dimension_sections | 64 / 1e7 / [11,11,10,0] | IMRoPE |
| expert_count / expert_used_count | 512 / 10 | MoE |
| expert_feed_forward_length / expert_shared_feed_forward_length | 640 / 640 | FFN widths |
| ssm.conv_kernel / state_size / group_count / time_step_rank / inner_size | 4 / 128 / 16 / 48 / 6144 | linear attention: conv width, head dim `dk=dv`, K heads `Hk`, V heads `Hv`, `Hv*dv` |
| full_attention_interval | 4 | layer `i` is recurrent iff `(i+1) % 4 != 0`; or explicit `attention.recurrent_layers` bool array (wins if present) |
| hyper_connection.count / low_rank | 4 / 320 | H, R; `count <= 1` is an error; `low_rank == 0` is an error |
| attention.indexer.head_count / key_length / top_k | 4 / 128 / 2048 | QSA |
| attention.compress_ratios | 0,0,0,4 repeating | per-layer ratio `r`; 4 on attention layers, 0 = dense attention |
| ple.layers / ngram_size / heads_per_ngram / conv_kernel / eos_token_id / image_token_id | [1] / 3 / 8 / 4 / 248044 / 248056 | PLE |
| embedding_length_per_layer_input | 160 | PLE row dim |
| ple.layer_multipliers / head_offsets / head_vocab_sizes | 3 u64 / 16 u64 / 16 u64 | PLE hash |
| (absent in Swift) expert_weights_scale, attention.scale | default 0.0 | 0 means "no scaling" / `1/sqrt(dh)` |

Derived: `n_k_heads=ssm.group_count`, `n_v_heads=ssm.time_step_rank`, `key_dim=dk*n_k_heads=2048`, `value_dim=dv*n_v_heads=6144`, `conv_dim=2*key_dim+value_dim=10240`, `ple_n_heads=(ngram_size-1)*heads_per_ngram=16`, `n_out_embd = H*E`.
- **S04-R001 Validation** (errors, never panics/asserts): `conv_kernel, inner_size, state_size, time_step_rank, group_count, hc_low_rank, indexer.*` all > 0; `hc_count > 1`; `inner_size == dv*n_v_heads` and `n_v_heads % n_k_heads == 0`; key_length == value_length; PLE: `ngram_size` in [2, max], `ple_n_heads` in [1, max], exactly **one** PLE layer, it is a recurrent layer, `layer_multipliers.len >= ngram_size`, `head_offsets.len / head_vocab_sizes.len >= ple_n_heads`, each head vocab > 0 and `offset+vocab <= i32::MAX`; `per_layer_token_embd` rows >= max(offset+vocab). (Max values are `LLAMA_MAX_PLE_*` constants: **not yet looked up**.)
- **S04-R002** Layer kind: recurrent iff `recurrent_layers[i]` if the array exists else `(i+1) % full_attention_interval != 0` (interval default 4, must be > 0).

## Tensors (names `blk.N.*` per layer; shapes `[ne0, ne1, ...]` as in GGUF; verified against the Swift shard headers where marked ✓)
Global: `token_embd.weight [E,V]` ✓; `output.weight [E,V]` ✓ (if absent, tied to `token_embd`); `output_hc_norm.weight [Dh]` (reshape to `[E,H]`) ✓; `output_hc_down.weight [Dh,R]` ✓; `output_hc_up.weight [R,Dh]` ✓; `per_layer_token_embd.weight [160, rows]` ✓ (rows 320,001,536 >= max(offset+vocab)=320,001,446).
Every layer, two HC modules `hc_attn_*` and `hc_ffn_*`: `norm [Dh]`(->[E,H]), `down [Dh,R]`, `up [R,Dh]`, `inject [Dh,H]` ✓.
MoE (every layer): `ffn_gate_inp [E,512]` (router, F32 ✓), `ffn_up_exps [E,640,512]`, `ffn_gate_exps [E,640,512]` (or fused `ffn_gate_up_exps`), `ffn_down_exps [640,E,512]` ✓, shared expert `ffn_{gate,up}_shexp [E,640]`, `ffn_down_shexp [640,E]`, scalar gate `ffn_gate_inp_shexp [E]` ✓.
Attention layers (12): `attn_q [E, 2*dh*24=12288]` (q and gate interleaved per head) ✓, `attn_k [E, dh*2=512]` ✓, `attn_v [E,512]` ✓, `attn_output [dh*24=6144, E]` ✓, `attn_q_norm [dh]`, `attn_k_norm [dh]` ✓, `indexer.q_proj [E, 4*128=512]` ✓, `indexer.k_proj [E,128]` ✓, `indexer.q_norm [128]`, `indexer.k_norm [128]` ✓.
Recurrent layers (36): `attn_qkv [E, conv_dim=10240]` ✓, `attn_gate [E, value_dim=6144]` ✓, `ssm_conv1d [4, conv_dim]` ✓, `ssm_dt.bias [48]` ✓, `ssm_a [48]` ✓ (no `.weight` suffix), `ssm_beta [E,48]`, `ssm_alpha [E,48]` (BF16 ✓), `ssm_norm [dv=128]` ✓, `ssm_out [6144, E]` ✓.
PLE layer (index 1): `ple_key [2560,10240]` ✓ (input is the 2560-wide gathered embedding `160*16`, output `Dh`); `ple_value [2560,2560]` ✓; `ple_norm_{key,query,conv} [Dh]`(->[E,H]) ✓; `ple_conv1d [4, Dh]` ✓.
- **Gamma convention (converter, verified in `conversion/qwen.py` L401-402):** every tensor whose name ends in `norm.weight` gets `+1` at conversion **except** `linear_attn.norm.weight` (= `ssm_norm`); `qwen4exp.py` adds the same fold for `ple.norm_{key,query,conv}`, `indexer.{q,k}_layernorm` and states the HC gammas are `(1+w)`. Consequence: **at runtime every RMS-norm gamma, including `attn_q_norm`/`attn_k_norm`/`hc_*_norm`/`ple_norm_*`/`indexer.*_norm`, multiplies exactly as stored; `ssm_norm` too (it simply was not shifted).** No `+1` at runtime anywhere.

## Forward pass
Input tokens `t[0..T)` (or image embeddings), positions `pos` (3 tracks t,h,w; text: all equal).

1. `x = token_embd[t]` (f32 dequantised rows) `[E,T]`. Residual stack `res` shape `[E,H,T]`: **H identical copies of x**.
2. If PLE enabled: `ple_emb = gather(per_layer_token_embd, rows)` (below) -> `[160*16 = 2560, T]`.
3. For layer `il` in 0..L:
   a. If `il` is the PLE layer: `res = ple(res, ple_emb, il)`.
   b. `(cur, inj) = hc_mix(res, hc_attn_*)`; `cur` is `[E,T]`, `inj` is `[H,T]`.
   c. Recurrent layer: `cur = linear_attn(cur)`; else `cur = full_attn(cur, pos)`.
   d. (Last layer only, when only some positions need logits: select those rows from `cur`, `inj`, `res` before combining.)
   e. `res = hc_combine(res, cur, inj)`.
   f. `(cur, inj) = hc_mix(res, hc_ffn_*)`; `cur = moe_ffn(cur)`; `res = hc_combine(res, cur, inj)`.
4. Final: `cur = hc_mix(res, output_hc_*)` with **no inject** (this is the output norm; there is no separate `output_norm`) -> `[E,T]`; `logits = output · cur` -> `[V,T]` (f32).

### hc_mix (**S04-R010**)
Given `res [E,H,T]`, gamma `g [E,H]`, `Wd [R,Dh]` (GGUF `[Dh,R]`), `Wu [Dh,R]`, optional `Wi [H,Dh]`:
```
xn   = rms_per_stream(res) * g          # RMS over E, separately for each of the H streams; then elementwise gamma; reshaped to [Dh,T]
lo   = silu( (Wd · xn) / H )            # [R,T]; the division by H is INSIDE the silu
gate = Wu · lo                          # [Dh,T] -> [E,H,T]
mixed = (1/H) * sum_over_streams( xn * sigmoid(gate) )   # [E,T]; accumulate streams in index order 0..H
inj   = Wi · xn                         # [H,T], only when Wi given
```
Upstream's Strata engine rounds activations to BF16 before the two projections by default (`gr.hpp`: "historical BF16-rounded reference"; opt-in FP32 contract). The reference graph above is the f32 one. The BF16 rounding is an engine numerics option in S11.

### hc_combine (**S04-R011**)
`w[c,t] = 2 * sigmoid(inj[c,t] / H)`; `res_out[:,c,t] = res[:,c,t] + cur[:,t] * w[c,t]` (the same `cur` is added to every stream, scaled per stream; zero injection == plain residual add).

### Full attention layer (12 of 48) (**S04-R020**)
Input `cur [E,T]` (the HC-mixed vector).
1. Optional QSA (if layer ratio `r > 0` and the indexer cache exists): `top_k = qsa_top_k(cur, ...)` (below).
2. `Qfull = Wq · cur` -> per head h (24): `[q_h(256) | gate_h(256)]` interleaved; `q = RMSnorm(q_h, attn_q_norm)`; `gate = gate_h`. (Reshape order: `Qfull` is viewed as `[2*dh, n_head, T]`, q = first dh of each head, gate = the next dh.)
3. `K = Wk · cur` -> `[dh, 2, T]`, `K = RMSnorm(K, attn_k_norm)` per kv-head; `V = Wv · cur` -> `[dh, 2, T]` (no norm on V).
4. IMRoPE on `q` and `K` (see Rope).
5. Attention: scale `1/sqrt(dh)` (or `attention.scale` if non-zero), causal, GQA (24 q-heads / 2 kv-heads: head h uses kv-head `h / 12`), softmax over keys. With QSA only the cells in `top_k` participate (mask), else all causal cells. Standard softmax attention `[UNVERIFIED: build_attn internals not read; sliding window / softcap / sinks absent in this graph]`.
6. `out = attn_out * sigmoid(gate)` (elementwise, per element of the 24*256 vector); `y = Wo · out` -> `[E,T]`.

### Rope: IMRoPE (**S04-R021**)
`n_rot = 64` of the 256 head dims are rotated; the other 192 pass through unchanged. NEOX-style pairing: pair `i` (0..32) rotates elements `(i, i+32)` of the rotated slice. Angle of pair `i`: `theta_i = P_track(i) * freq_base^(-2i/64)` with `freq_scale=1, ext_factor=0, attn_factor=1` `[UNVERIFIED: yarn params not read from GGUF; no rope scaling keys exist in the Swift file]`.
`track(i)`: `sector = i % 32` (sect_dims = 11+11+10+0 = 32); if `sector%3==1 && sector < 3*11` -> **h**; elif `sector%3==2 && sector < 3*10` -> **w**; elif `sector%3==0 && sector < 3*11` -> **t**; else the 4th ("extra") position. For pairs 0..31 this reduces to `i % 3` (t,h,w repeating) as stated in `mrope.hpp`. Text has `P_t=P_h=P_w=pos` and `P_e=0` on the fourth ("extra") track (llama.cpp feeds 0 there for text); a pair whose sector maps to the fourth track therefore has angle 0 (not rotated). The sections come from `rope.dimension_sections`. Image tokens: `t=p, h=p+y, w=p+x`; text after an image continues at `p+max(nx,ny)` (vision is out of scope, S18).
`cos/sin` computed in f32 (`rope_yarn` with ext_factor 0 reduces to `cos(theta*freq_scale)`). Strata's CUDA path may use a float64-built table instead (`STRATA_ROPE_TABLE`); S11.

> **Status: implemented, verified on synthetic models against llama.cpp.** The engine reads
> `rope.dimension_sections` (`model::read_rope_sections`) and, for text, gives a pair on the fourth track angle 0
> (`rope::rope_text_with`), as llama.cpp does: `llm_graph_input_pos::set_input` (`src/llama-graph.cpp`) feeds 0 on
> track 4 for text, and `ggml_mrope_cache_init` (`ggml/src/ggml-cpu/ops.cpp`, imrope branch) assigns a pair outside the
> t/h/w ranges to track 4. The rule applies to the main attention Q and K (`qwen35moe`, `qwen4exp`), to the QSA indexer
> query (`qsa::select_with`) and to the MTP draft layer, which takes the main model's sections. **Not applied to the QSA
> indexer keys:** for text, llama.cpp's `set_input_qsa` (`src/llama-memory-hybrid-idx.cpp`) gives all four rows of
> `blk_pos` the block index (its `ranked` flag, which would use image positions, is set only for duplicate 2-D image
> positions), so keys rotate every pair at the block start (`qsa::IndexCache::append`). The MTP draft has
> no llama.cpp oracle in this checkout, so its sections are unverified.
> Validation (`ModelError::Hparam`): exactly 4 `int32`/`uint32` values, none negative, at least one of the first three
> positive, and sum <= head dimension (llama.cpp asserts `sect_dims <= ne0`); for `qwen4exp` also sum <= the indexer key
> length when an indexer exists. Deviation: an **absent** key keeps the old all-tracks-equal behaviour, where llama.cpp
> refuses the file. Evidence: `tests/qwen35moe_synth_oracle.rs` and `tests/qwen4exp_synth_oracle.rs` pass for `2,1,1,0`
> and for `1,1,1,1` (worst absolute logit difference 3.0e-5 and 1.8e-6; before the fix 1.58e-3 and 4.3e-4).
> Bit identity with the previous code, checked by hashing every logit and traced tensor of the synthetic models
> (temporary harness, not committed): 20 of 24 hashed cases identical, namely qwen35moe, qwen4exp dense and PLE (no key,
> `2,1,1,0`), qwen3moe (no key, and with a `1,1,1,1` key that it must ignore), and the real Swift layout rope at head 256.
> The QSA sparse-selection path was hashed over 40 tokens (past the 11-cell budget, 29 indexer queries): identical to the
> previous code with `2,1,1,0`. The four `1,1,1,1` hashed lines (qwen35moe and qwen4exp, token by token and batched) changed, as designed. The MTP draft was not hashed; it is covered
> only by its reference tests, which pass. The sparse query with a pair on track 4 has no oracle here and is untested.
> Real files: `Qwen3.6-35B-A3B-UD-IQ2_M.gguf` (`qwen35moe`) and the Swift 1.5 IQ2_XS pack (`qwen4exp`, first shard) both load
> under the new validator; both carry `rope.dimension_sections` as I32 `[11,11,10,0]` with head dimension 256 (the Swift
> indexer key length is 128). The real-file oracle tests need llama.cpp dumps. **Re-run** on `qwen35moe`: a
> CPU-only llama.cpp build of the fork (`tools/oracle/README.md` section 9) dumped `model.input_embed`, `result_norm`,
> `result_output` and all 40 `l_out-*` tensors for the five-token prompt, using llama.cpp's default context (F16 K/V,
> flash attention auto, which is what `qwen35moe_oracle.rs` defaults to). The engine matches: embedding bit-exact,
> `l_out-0` 3.77e-7, drift growing with depth to 6.124e-2 at layer 31 (2-bit experts), `result_norm` 6.941e-2,
> `result_output` 8.11e-2, next-token KL 4.190e-3 (after U12), top-5 set identical (`11751 264 279 799 271`, our order swapping the
> last two), top-1 ` Paris`. The `qwen4exp` real-file oracle was not re-run (its dumps would need the same harness on the
> Swift pack, which `real_qwen4exp_parity` on the device already covers against the CPU engine).
> `qwen3moe` is NEOX and does not read the key (llama.cpp uses no sections for it), so it is unaffected.

### Linear-attention (gated DeltaNet) layer (36 of 48) (**S04-R030**)
Persistent state per sequence per layer: `conv_state [3, conv_dim]` (last `conv_kernel-1` inputs) and `S [dv, dv, Hv]` (f32).
```
qkv  = Wqkv · cur                       # [conv_dim, T]
z    = Wgate · cur                      # [value_dim, T]
beta = sigmoid(Wbeta · cur)             # [Hv, T]
a    = Walpha · cur + ssm_dt.bias       # [Hv, T]
g    = softplus(a) * ssm_a              # [Hv, T]   (ssm_a already holds -exp(A_log); g <= 0)
conv_in = concat(conv_state, qkv along time)          # [conv_dim, 3+T]
c[t] = silu( sum_{k=0..3} conv1d[k, ch] * conv_in[ch, t+k] )   # depthwise causal conv, per channel; taps oldest->newest = k 0..3
new conv_state = last 3 columns of conv_in
q = c[0:key_dim] -> [dk, Hk, T]; k = c[key_dim:2*key_dim] -> [dk, Hk, T]; v = c[2*key_dim:] -> [dv, Hv, T]
q = l2n(q); k = l2n(k)      with l2n(x) = rms(x; eps/n) / sqrt(n),  n = dk   (so ~ x/||x||, eps scaled by 1/n)
q, k repeated along heads so that each K head serves Hv/Hk = 3 consecutive V heads (ggml `repeat_4d` tiles: V head j <- K head `j % Hk`, not `j / 3`; verified from the converter, see O3)
per token t (sequential recurrence), per V head h:
   S = S * exp(g[h,t])
   d = (v[:,h,t] - S^T k[:,h,t]) * beta[h,t]        # S^T k : sum over the first S axis (sk[j] = sum_i S[i,j]*k[i])
   S = S + k[:,h,t] ⊗ d                              # outer product, S[i,j] += k[i]*d[j]
   o[:,h,t] = S^T (q[:,h,t] / sqrt(dk))              # o[j] = sum_i S[i,j]*q[i]*scale
out = rms(o per (dv)) * ssm_norm * sigmoid(z)        # gated RMSNorm: normalise o over dv, times gamma, times sigmoid(z) (sigmoid, not silu: the one difference to Qwen3.5)
y = Wout · out_flattened [value_dim, T] -> [E,T]
```
The chunked (prefill) algorithm in `delta-net-base.cpp` must equal this sequential recurrence mathematically; implementations may use any equivalent (chunked) form but must stay within S11 tolerance. State shapes: `S[dv,dv,Hv]` with first axis = the "k" side (index i), second = "v" side (j) per the ggml layout `[S_v, S_v, H_v]`.

### MoE FFN (**S04-R040**)
```
logits = Wr · cur                       # [512,T], router weight F32
p      = softmax(logits)                # over all 512 experts
sel    = top-10 indices of p            # no selection bias; ties -> lowest index [UNVERIFIED tie rule]
w      = p[sel]; w = w / max(sum(w), 6.103515625e-5)    # renormalise top-k (norm_w = true)
if expert_weights_scale not in {0,1}: w *= scale        # absent in Swift
y_moe  = sum_k w_k * Wdown_{sel_k} · ( silu(Wgate_{sel_k} · cur) * (Wup_{sel_k} · cur) )
shared = Wdown_sh · ( silu(Wgate_sh · cur) * (Wup_sh · cur) )
y      = y_moe + shared * sigmoid( dot(Wsg, cur) )      # Wsg is the [E] vector ffn_gate_inp_shexp; scalar per token
```
No expert groups (n_expert_groups<=1), no bias. The expert FFN is SwiGLU: `silu(gate) * up`. The engine evaluates the
scalar gate in llama.cpp's `silu(z) / z` form, which equals `sigmoid(z)` away from the removable singularity: at `z == 0`
the quotient alone would be `0 / 0`, so the engine takes the limit `0.5` (S04-R040 test).

### PLE (per-layer n-gram hash embedding), layer index 1 (**S04-R050**)
Hash (host side, exact integer arithmetic in **u64 with wrapping not specified: uses plain `(uint64_t) token * multiplier` which can overflow mod 2^64**; Rust must use `wrapping_mul`):
```
for token position i with window ctx[0]=t[i], ctx[s]=t[i-s] for s=1..ngram-1:
   cut=false; for s in 1..ngram: tok = cut ? NULL : t[i-s] (missing before sequence start -> NULL);
                 cut = cut || tok<0 || tok==eos; ctx[s] = cut ? eos : tok      # EOS in the window resets everything older; the token's own EOS does not cut its own context
for n in 2..=ngram:   mixed = (ctx[0]*m[0]) ^ (ctx[1]*m[1]) ^ ... ^ (ctx[n-1]*m[n-1])   # u64 wrapping mul, xor
   for g in 0..heads_per_ngram: h=(n-2)*heads_per_ngram+g;  row[h] = (mixed % head_vocab[h]) + head_offset[h]   # u64 modulo, then add; must fit i32
emb[:,i] = concat over h in 0..16 of per_layer_token_embd[:, row[h]]   (each 160 wide) -> 2560
```
Image-embedding positions (no token id) use `image_token_id` (else eos) as `ctx[0]`. Predecessor tokens come from the sequence's already-processed tokens (also across chunked prefill and, with speculation, from the accepted history).
Block (`ple(res, emb, il)`, applied to `res [E,H,T]` before layer `il`'s attention mixer):
```
key   = Wple_key · emb          # [Dh,T]
value = Wple_value · emb        # [E,T]
key   = rms_per_stream(key)   * g_key            # grouped norm like hc_mix, gamma ple_norm_key
query = rms_per_stream(res)   * g_query
s     = sum_over_E(key * query) / sqrt(E)        # [H,T]  per-stream dot product
gate  = sigmoid( sign(s) * sqrt(max(|s|, 1e-6)) )
gated = value (broadcast to H streams) * gate    # [E,H,T]
normed= rms_per_stream(gated) * g_conv           # gamma ple_norm_conv, on the flattened [Dh,T]
conv  = silu( depthwise causal conv over time of `normed` (flattened [Dh,T]), kernel 4, DILATION = ngram_size (3):
              out[c,t] = sum_{k=0..3} w[k,c] * normed[c, t - (3-k)*3] )     # history (K-1)*dil = 9 steps carried in a per-sequence state
res_out = res + gated + conv
```
Conv history is part of recurrent state (`(K-1)*dil = 9` columns × Dh channels); chunked prefill must equal single-shot.

> **Status: implemented and checked against llama.cpp** (`strata_engine::qsa`, `Mixer::Attn.index`, `attend(.. Select, ..)`; no context cap once every sparse layer has its indexer weights; slot files are format v2 and carry the indexer keys). Verified on the real Swift IQ2_XS pack with the rebuilt oracle (recipe in `tools/README.md`, `tools/oracle/dump_tensors.cpp` now sizes its context to the prompt):
> - Last-token stages at the first sparse layer (3), prompt of 2304 random-ish tokens (past the 2051-cell budget): indexer raw key 0.0077, pooled keys 0.0103, query 0.0075, **block scores 0.0035** relative L2, layer input 0.0071, attention output 0.019. A wrong formula would give order-1 score errors; the errors then grow with depth (layers 7, 47: layer output 0.028, 0.046) like the layer outputs themselves, i.e. numerical drift between the engines, not a QSA difference.
> - Final logits: QSA 0.0524, dense attention 0.0839 relative L2 vs llama.cpp (top-5 sets equal). A 2000-token prompt, still dense in both, gives 0.0487: that is the drift floor for this prompt length. QSA closes nearly all of the dense/sparse gap.
> - Hermetic tests (`tests/qsa.rs`, tiny model with budget 11 cells): dense equivalence inside the budget (R061, bit-exact), selection properties against a brute-force ranking, chunked prefill == token by token, rollback, slot files.
> - **Not verified:** which cells of a tied block llama.cpp keeps when the budget ends mid-block (ggml `top_k` is a `std::partial_sort` with unspecified tie order; we keep the lowest cells); the exact selected-cell sets (the fork's `indexer_top_k` is an int tensor the dump tool skips); multi-sequence caches and 2-D image positions (out of scope). Stage and logit comparisons: `STRATA_TEST_SWIFT=... STRATA_QSA_DUMPS=... STRATA_QSA_IDS=... [STRATA_QSA_STAGES=1|STRATA_QSA_ALSO_DENSE=1] cargo test --release -p strata-engine --test qwen4exp_qsa_oracle -- --nocapture` (each run is 20-45 minutes of CPU prefill).

### QSA: sparse attention block selection (attention layers with `r > 0`) (**S04-R060**)

**Status.** The CPU engine (`strata_engine::qsa`) is the contract. The HIP device selects the same cells on the device (`Hip::qsa_select`, a radix select of the boundary block plus the ascending list since S19-R168, ranks before; S19-R111, ADR 0019 eighth pass), tested on synthetic files only (400-seed tie-heavy kernel test; whole-model logit bit-equality with the host reference path, 2060 tokens past the 2051 budget).

Indexer keys are cached **raw** (per cell): `k_raw = Wik · cur [128]`. Blocks = groups of `r=4` consecutive positions (position index `idx`; block `b = idx / r`); only **complete** blocks (all r slots present) are pooled; cells in the incomplete tail are never pooled and always visible to the current query.
```
pooled_b = mean over the r raw keys of block b;  pooled_b = rms(pooled_b)*g_ik;  then IMRoPE at the block's position ( = block start index b*r on all four tracks for text, as llama.cpp's `set_input_qsa`; so no extra-track rule for keys ).
q_i      = rope( rms( Wiq · cur ) * g_iq )  per indexer head (4 heads × 128), rope with the query token's position
score(b) = sum_{head=0..3} relu( q_i[head] · pooled_b )          # DeepSeek "lightning indexer"
(token-level) every cell inherits its block's score; the visible tail (tokens at index >= ((q_idx+1)/r)*r, i.e. incomplete block containing/after the query) gets +1e9 so it always wins top-k; cells that are future/foreign get -inf (the ordinary attention mask is added)
top-k width = min(n_kv, indexer_top_k + r - 1) over cells ( = 2048+3 cells, i.e. up to 2048 cells' worth of whole blocks plus the tail )
attention mask for this query = original causal mask restricted to the selected cells (everything else -inf)
```
This is exactly specified only for a single text sequence with no gaps; the llama.cpp implementation also handles multi-sequence caches, unpooled leftover cells ("dead block" with finite bias), and 2D image positions (ranking cells by (t,y,x)). For our scope: **single-sequence text positions contiguous from 0** are normative; other cases are `[OPEN]`.
Edge: context shorter than `top_k` cells ⇒ all causal cells selected ⇒ QSA == dense attention (**S04-R061**, a strong test: for contexts <= 2048 tokens QSA layers must equal dense attention up to tie behaviour at the boundary).

### Output (**S04-R070**)
`logits[v,t] = sum_e output[e,v] * cur[e,t]`, f32 `[V,T]`. Only positions that need logits are computed (prompt prefill needs the last one only).

> **Status: covered** (`crates/strata-engine/tests/qwen4exp_output.rs`, tiny f32 fixture, not a real model). Logits equal the stored output matrix applied to the traced final norm, in f64, within 1e-5 of the term magnitude (floored at 1 for near-zero magnitudes). `forward_batch` returns one row; `forward_batch_all` returns one row per position, and its last row equals `forward_batch` bit for bit. The projection count itself is not observable through the API, so only the output shape is tested.

## Qwen4-35B-A3B packs (added; ADR 0049, `research/qwen4-35b-a3b.md`)

The unsloth `Qwen4-35B-A3B` GGUFs keep `general.architecture = qwen4exp` and the same hyperparameter keys; they differ in tensor packing and
in carrying the MTP block inside the main file. Layouts are read from upstream llama.cpp master (`src/models/qwen4exp.cpp`, `create_merged`
and the graph's view code),. Status of each requirement below: **spec only until the Status line says otherwise.**

- **S04-R071 Main layer count.** The main model has `n_layer = block_count - nextn_predict_layers` layers (`nextn_predict_layers` defaults to
  0). `recurrent_layers` and `compress_ratios` may carry `block_count` entries; only the first `n_layer` are used. The remaining
  `blk.{n_layer}.*` tensors (an attention + MoE block plus `nextn.{eh_proj,enorm,hnorm,hc_head_down,hc_head_norm,hc_head_up}`) are not
  bound by the main model and their absence or presence is not an error. Running them as a main layer would give wrong output without an error.
- **S04-R072 Fused linear-layer tensors.** A recurrent layer may store `attn_qkv_gate.weight [n_embd, qkv_dim + value_dim]` instead of
  `attn_qkv.weight [n_embd, qkv_dim]` + `attn_gate.weight [n_embd, value_dim]`: output rows `[qkv | gate]`. It may store
  `ssm_beta_alpha.weight [n_embd, 2 * n_v_heads]` instead of `ssm_beta.weight` + `ssm_alpha.weight`: output rows `[beta | alpha]`
  (plain concatenation, not qwen3next's grouped `ssm_ba`). The loader accepts either form per tensor; when the merged name exists it is used
  and split by rows (zero-copy: a `Matrix` is row-major, so the two parts are byte slices). The unsplit names remain valid.
- **S04-R073 Fused hyper-connection tensors.** `hc_attn_down_inject.weight` / `hc_ffn_down_inject.weight [dh, hc_rank + hc]` may replace
  `hc_*_down.weight [dh, hc_rank]` + `hc_*_inject.weight [dh, hc]`: output rows `[down | inject]`. Same rule as S04-R072. (llama.cpp scales
  both parts by `1/hc` before the split; the existing forward already applies each part's own scale, so nothing else changes.)
- **S04-R074 Geometry independence.** Nothing may assume the Swift geometry (48 layers, 2560 wide, 512 experts, 10 used, PLE row width 160).
  The Qwen4-35B-A3B values are 40 + 1 layers, 2048, 256 experts, 8 used, expert/shared FFN 512, 16 heads, 32 V heads, PLE row width 128.
- **Status (real file):** S04-R071..R073 implemented in the CPU engine (`Qwen4Exp::load`, `matrix_pair`), tested on a synthetic packed model
  (`strata_testkit::tiny_qwen4_packed_*`, `tests/packed4.rs`: bit-identical logits to the unpacked file; a wrong-height fused tensor is refused) **and run on
  the real unsloth Qwen4-35B-A3B UD-Q5_K_XL** (40 main layers; greedy "The capital of France is" -> " Paris."). Against llama.cpp 8b8de44 (CPU, one thread, F32 KV,
  `tools/oracle/oracle_qwen3moe.c`, 8 tokens, `tests/qwen4_real_oracle.rs`): top-1 agrees at every position, top-5 overlap >= 4/5, KL(llama||strata)
  0.0011 / 0.0048 / 0.0085 / 0.0054 / 0.0036 / 0.073 / 0.034 / 0.073. The same file against *itself* in llama.cpp (F16 KV + flash attention) gives 0.0007 / 0.0025 /
  0.0084 / 0.0023 / 0.0038 / 0.062 / 0.041 / 0.111, so the engine is inside the reference's own noise floor: tiny numeric differences flip the 8-of-256 expert
  choice (a per-layer trace, `tools/oracle/oracle_trace_qwen4.c` + the ignored `dump_trace`, shows layer 0 `ffn_out` bit-identical, `linear_attn_out` of layers 0-1
  bit-identical, then ~1e-3 relative differences that grow). This confirms the `[qkv|gate]` and `[beta|alpha]` row orders and the `[down|inject]` split on the
  real file (the two largest fused tensors would give garbage otherwise); the Q5_1 PLE table decodes as an independent Python decode of the same bytes
  (`tests/qwen4_table_real.rs`). Chat-template path and `compress_ratios` truncation ran on the real file. **Not done:** longer contexts (8 tokens only; sparse
  attention beyond 2051 cells, the indexer, is untested on this model), a perplexity comparison, the wgpu loader (`strata-gpu/src/layer4.rs`,: `matrix_pair` splits the fused qkv/gate and beta/alpha by rows; the fused hyper-connection tensor is dequantised and rounded to f16 for the device (a quantised Q8_0 file gives f16-rounded weights, not bit-identical to the CPU engine); test `layer4_runs_the_packed_qwen4_35b_tensors_like_the_engine`: packed tiny model on the device against the CPU engine, stream error under 3e-6, BF16 and F16). **Real file on wgpu** (`tests/real_qwen4exp.rs`, UD-Q5_K_XL, 19 of 40 layers under an 11,800 MiB budget): worst relative 3.213e-1 against the CPU engine's own perturbation floor of 3.201e-1, 38 of 48 argmax agree and all ten disagreements are near-ties inside the flip bound; the harness's VRAM assertion failed at first (plan 11,705 MiB, card +12,370 MiB) because `plan_of` counted the Q8_0 hyper-connection matrices at their file size while the device holds them as f32 (~29 MiB per layer); fixed (`engine4.rs`: `hc_*_down/up/inject/down_inject` count 4 bytes per value): **UD-Q5_K_XL, budget 12,000 MiB: 18 of 40 layers, plan 11,519 MiB, measured +11,680 MiB (peak +11,683), parity worst relative 3.394e-1 against the 3.201e-1 floor, 39 of 48 argmax agree, test passes**. The wgpu path is not a daily path: HIP is, and the MTP block of the main file (S06).
- **HIP:** `Mat::load_pair` (`strata-hip/src/mat.rs`) splits a merged tensor by rows into two device matrices of the file's own blocks;
  `HipQwen4::load_split` uses it for `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject` (the unsplit names still load; `STRATA_HC_Q8_0` does not apply to
  the merged tensor). Tested: synthetic packed model on the device == CPU packed == CPU unpacked (`tests/qwen4_packed.rs`, relative 1e-3, top-1), and the real
  UD-Q5_K_XL with 12 of 40 layers on the device under an 8 GiB budget: **worst relative 0, top-1 agrees on all five tokens** (`tests/qwen4_real_hip.rs`,
  `STRATA_REAL_QWEN4=<first shard> STRATA_HIP_BUDGET_MIB=8192`).

## Tolerances / parity metric
Defined in S11. Proposed: greedy top-1 token agreement with the upstream oracle over the corpus; relative L2 on final logits < 1e-2 for the CPU f32 reference vs the oracle (to be set from oracle self-variance, since Strata rounds HC activations to BF16 by default).

## Test-vector plan
1. **Op-level vectors** from tiny random weights generated in Python (numpy f32 straight from the formulas above) *and* cross-checked against `llama.cpp` graph via a synthetic tiny GGUF of arch qwen4exp (the converter + upstream `llama-cli`/`test-*` build in scratch): hc_mix, hc_combine, gated DeltaNet step + chunk, gated rms, MoE router (incl. ties), PLE hash (incl. EOS reset, u64 overflow cases), PLE block incl. conv history across chunk boundaries, IMRoPE angles, QSA top-k (short and long contexts, tail handling).
2. **Layer-level:** one recurrent layer and one attention layer from the real Swift weights (needs lazily loaded blocks) vs upstream's per-layer dumps (`ref/load.py` hints at a reference loader; Strata has `tests/core`, `tests/data` fixtures to mine).
3. **Model-level:** first N prompts' logits/top-5 from the running oracle `strata.service` (OpenAI `logprobs`), greedy token sequences of 64 tokens.
4. **Invariants:** chunked prefill == token-by-token decode (recurrent state, conv state, PLE conv state); batch-size independence; QSA == dense when n_kv <= top_k; permuting experts order irrelevant.

## Open questions
- **O1 (precision half answered)** Does Strata's engine implement this graph with the same operation order/precision (BF16-rounded HC activations, Q8-quantised activations for quantised matmuls)? Required to know how tight parity can be (S11, reading `src/kernels`).
- **O2** `build_attn` / mask semantics (sliding windows? none expected). Read `llama-graph.cpp::build_attn_mha`.
- **O3 (resolved)** Head-repeat: `_LinearAttentionVReorderBase` (conversion/qwen.py L453-476) reorders V heads from HF's grouped order (`[G0_v0..v{r-1}, G1_v0..]`) to tiled order (`[G0_v0, G1_v0, .., G0_v1, ..]`) so ggml's tiled `repeat` works. In the GGUF the rule is therefore **V head `j` uses K head `j % Hk`** (S04 body is correct; remove `[UNVERIFIED]` there once the oracle test passes). Applies to `attn_qkv` (V rows), `attn_gate`, `ssm_beta/alpha/a/dt`, `ssm_out` columns: all already reordered in the file.
- **O4 (resolved)** see the gamma convention above.
- **O5** `LLAMA_MAX_PLE_NGRAM`, `LLAMA_MAX_PLE_HEADS` constants; PLE for multiple layers is unsupported upstream, we mirror that.
- **O6** MTP draft layer (separate GGUF `mtp-q2_0.gguf`, 31 tensors) is S06.
- **O7** DeepSeek V4.1-Flash and Qwen3.6-35B-A3B are other families (`dsv4_*` fields hint that DSV4 shares HC/compressed-attention machinery); S17.
