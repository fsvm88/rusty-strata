# S04: `qwen4exp` forward pass (reference graph)

Status: **implemented and tested.** `strata_engine::model4` (+ `qsa`, `deltanet`, `blocks`, `moe`). Verified on real files: `qwen35moe` (the shared machinery) against llama.cpp layer by layer (input embedding bit-exact, `l_out-0` 3.770e-7, worst 6.941e-2 at `result_norm`, next-token KL 4.190e-3, top-5 set identical) and `qwen4exp` on the Swift IQ2_XS pack (KL 1.6e-2, inside llama.cpp's own flash-attention noise floor; that GGUF is no longer on disk) and on Qwen4-35B-A3B (below). Upstream's BF16-rounded HC activations are not reproduced by this f32 reference.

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
- Not read: `delta-net-base.cpp` chunked/prefill path (L16-L288; must equal the sequential recurrence, spec'd as such), `build_attn` / `build_attn_mha` plain attention internals (standard GQA softmax attention assumed `[UNVERIFIED]`), Strata's own kernels (`src/kernels/*`), the paper (non-technical).

## Implementation notes
The shared machinery (hybrid delta-net / attention layers, MoE with gated shared expert, IMRoPE, activation-quantised matmuls) also serves **`qwen35moe`**, which was verified against llama.cpp on Qwen3.6-35B-A3B IQ2_M (ADR 0004 M1). Differences between the two architectures: **`qwen35moe` gates the delta-net output with SiLU, `qwen4exp` with a sigmoid** ("sigmoid, not silu" in `qwen4exp.cpp` is a real difference); `qwen35moe` has ordinary pre/post RMS norms and `output_norm` instead of hyper-connections, and no indexer or PLE. MTP drafting is `strata-engine::mtp` (S06), batch prefill is `forward_batch`/`run_batch`, and a session slot round-trips through a model reload (`tests/slotfile_real.rs`).

**Validation.** A file that declares `attention.compress_ratios > 0` but omits the indexer's hyperparameters is a typed error, as is an indexer with a zero head count or key length. `Hp4::validate` refuses a zero `hyper_connection.count`/`low_rank`, product overflows in the linear-attention state/window and attention widths, and a broken PLE block (kernel below 2, overflowing `ngram_size * heads_per_ngram`, a convolution history over 64 Mi floats, a `ple.layers` entry that is not a linear-attention layer). Tests: `tests/hp4_validate.rs`, `tests/synthetic4.rs`. A slot's n-gram history must be exactly `min(pos, ngram - 1)` tokens inside the vocabulary.

**Dense range.** `dense_limit` is the smallest `top_k + ratio - 1` over sparse layers that lack indexer weights; a file with no sparse layers, or whose sparse layers all have an indexer, has no cap (`tests/qsa.rs`). The indexer's selection sorts NaN scores last.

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
- **S04-R001 Validation** (errors, never panics/asserts): `conv_kernel, inner_size, state_size, time_step_rank, group_count, hc_low_rank, indexer.*` all > 0; `hc_count > 1`; `inner_size == dv*n_v_heads` and `n_v_heads % n_k_heads == 0`; key_length == value_length; PLE: `ngram_size` in [2, max], `ple_n_heads` in [1, max], exactly **one** PLE layer, it is a recurrent layer, `layer_multipliers.len >= ngram_size`, `head_offsets.len / head_vocab_sizes.len >= ple_n_heads`, each head vocab > 0 and `offset+vocab <= i32::MAX`; `per_layer_token_embd` rows >= max(offset+vocab). **Not met:** the `offset+vocab <= i32::MAX` bound is not checked (only u64 overflow and the table's row count). (llama.cpp's `LLAMA_MAX_PLE_*` upper bounds are not enforced; the derived convolution history is capped at 64 Mi floats.)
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
`cos/sin` computed in f32 (`rope_yarn` with ext_factor 0 reduces to `cos(theta*freq_scale)`). Upstream Strata's CUDA path may use a float64-built table instead (`STRATA_ROPE_TABLE`, not read here); S11.

> Verified on synthetic models against llama.cpp. The engine reads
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
> length when an indexer exists. Deviation: an **absent** key keeps all-tracks-equal behaviour, where llama.cpp
> refuses the file. Evidence: `tests/qwen35moe_synth_oracle.rs` and `tests/qwen4exp_synth_oracle.rs` pass for `2,1,1,0`
> and for `1,1,1,1` (worst absolute logit difference 3.0e-5 and 1.8e-6).
> Real files: `Qwen3.6-35B-A3B-UD-IQ2_M.gguf` and the Swift 1.5 IQ2_XS pack carry `rope.dimension_sections` `[11,11,10,0]` with head dimension 256; on the former the engine matches llama.cpp as above. The sparse query with a pair on track 4 has no oracle and is untested.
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
q, k repeated along heads so that each K head serves Hv/Hk = 3 consecutive V heads (ggml `repeat_4d` tiles: V head j <- K head `j % Hk`, not `j / 3`; verified from the converter, see Limits)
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

> Checked against llama.cpp (`strata_engine::qsa`, `Mixer::Attn.index`, `attend(.. Select, ..)`; slot files carry the indexer keys). Measured on the real Swift IQ2_XS pack with the rebuilt oracle (recipe in `tools/README.md`, `tools/oracle/dump_tensors.cpp` now sizes its context to the prompt):
> - Last-token stages at the first sparse layer (3), prompt of 2304 random-ish tokens (past the 2051-cell budget): indexer raw key 0.0077, pooled keys 0.0103, query 0.0075, **block scores 0.0035** relative L2, layer input 0.0071, attention output 0.019. A wrong formula would give order-1 score errors; the errors then grow with depth (layers 7, 47: layer output 0.028, 0.046) like the layer outputs themselves, i.e. numerical drift between the engines, not a QSA difference.
> - Final logits: QSA 0.0524, dense attention 0.0839 relative L2 vs llama.cpp (top-5 sets equal). A 2000-token prompt, still dense in both, gives 0.0487: that is the drift floor for this prompt length. QSA closes nearly all of the dense/sparse gap.
> - Hermetic tests (`tests/qsa.rs`, tiny model with budget 11 cells): dense equivalence inside the budget (R061, bit-exact), selection properties against a brute-force ranking, chunked prefill == token by token, rollback, slot files.
> - **Not verified:** which cells of a tied block llama.cpp keeps when the budget ends mid-block (ggml `top_k` is a `std::partial_sort` with unspecified tie order; we keep the lowest cells); the exact selected-cell sets (the fork's `indexer_top_k` is an int tensor the dump tool skips); multi-sequence caches and 2-D image positions (out of scope). Stage and logit comparisons: `STRATA_TEST_SWIFT=... STRATA_QSA_DUMPS=... STRATA_QSA_IDS=... [STRATA_QSA_STAGES=1|STRATA_QSA_ALSO_DENSE=1] cargo test --release -p strata-engine --test qwen4exp_qsa_oracle -- --nocapture` (each run is 20-45 minutes of CPU prefill).

### QSA: sparse attention block selection (attention layers with `r > 0`) (**S04-R060**)

The CPU engine (`strata_engine::qsa`) is the contract. The Vulkan engine selects the cells on the device (`qsa_select`; `strata-vulkan` `tests/qsa_select_rust.rs`, `tests/qwen4_qsa_rust.rs`).

Indexer keys are cached **raw** (per cell): `k_raw = Wik · cur [128]`. Blocks = groups of `r=4` consecutive positions (position index `idx`; block `b = idx / r`); only **complete** blocks (all r slots present) are pooled; cells in the incomplete tail are never pooled and always visible to the current query.
```
pooled_b = mean over the r raw keys of block b;  pooled_b = rms(pooled_b)*g_ik;  then IMRoPE at the block's position ( = block start index b*r on all four tracks for text, as llama.cpp's `set_input_qsa`; so no extra-track rule for keys ).
q_i      = rope( rms( Wiq · cur ) * g_iq )  per indexer head (4 heads × 128), rope with the query token's position
score(b) = sum_{head=0..3} relu( q_i[head] · pooled_b )          # DeepSeek "lightning indexer"
(token-level) every cell inherits its block's score; the visible tail (tokens at index >= ((q_idx+1)/r)*r, i.e. incomplete block containing/after the query) is always selected (llama.cpp adds +1e9 to its score; `strata_reference::qsa::selection` reserves it from the budget); cells that are future/foreign get -inf (the ordinary attention mask is added)
top-k width = min(n_kv, indexer_top_k + r - 1) over cells ( = 2048+3 cells; the tail counts against it, and the best blocks fill the rest )
attention mask for this query = original causal mask restricted to the selected cells (everything else -inf)
```
This is exactly specified only for a single text sequence with no gaps; the llama.cpp implementation also handles multi-sequence caches, unpooled leftover cells ("dead block" with finite bias), and 2D image positions (ranking cells by (t,y,x)). For our scope: **single-sequence text positions contiguous from 0** are normative; other cases are not specified.
Edge: context shorter than `top_k` cells ⇒ all causal cells selected ⇒ QSA == dense attention (**S04-R061**, a strong test: for contexts <= 2048 tokens QSA layers must equal dense attention up to tie behaviour at the boundary).

### Output (**S04-R070**)
`logits[v,t] = sum_e output[e,v] * cur[e,t]`, f32 `[V,T]`. Only positions that need logits are computed (prompt prefill needs the last one only).

> Covered (`crates/strata-engine/tests/qwen4exp_output.rs`, tiny f32 fixture, not a real model). Logits equal the stored output matrix applied to the traced final norm, in f64, within 1e-5 of the term magnitude (floored at 1 for near-zero magnitudes). `forward_batch` returns one row; `forward_batch_all` returns one row per position, and its last row equals `forward_batch` bit for bit. The projection count itself is not observable through the API, so only the output shape is tested.

## Qwen4-35B-A3B packs (ADR 0049, `research/qwen4-35b-a3b.md`)

The unsloth `Qwen4-35B-A3B` GGUFs keep `general.architecture = qwen4exp` and the same hyperparameter keys; they differ in tensor packing and
in carrying the MTP block inside the main file. Layouts are read from upstream llama.cpp master (`src/models/qwen4exp.cpp`, `create_merged`
and the graph's view code).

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
- **S04-R074 No assumed geometry.** Nothing may assume the Swift geometry (48 layers, 2560 wide, 512 experts, 10 used, PLE row width 160); the device tests run a much smaller synthetic `qwen4exp`.
- **Evidence:** R071-R073 are implemented in the CPU engine (`Qwen4Exp::load`, `matrix_pair`) and the Vulkan loader, tested on a synthetic packed model (`strata_testkit::tiny_qwen4_packed_*`, `tests/packed4.rs`: bit-identical logits to the unpacked file; a wrong-height fused tensor is refused) and on the real unsloth UD-Q5_K_XL (40 main layers). Against llama.cpp 8b8de44 (CPU, one thread, F32 KV, `tools/oracle/oracle_qwen3moe.c`, 8 tokens, `tests/qwen4_real_oracle.rs`): top-1 agrees at every position, top-5 overlap >= 4/5, KL(llama||strata) 0.0011 / 0.0048 / 0.0085 / 0.0054 / 0.0036 / 0.073 / 0.034 / 0.073, inside llama.cpp's own noise floor against itself with F16 KV and flash attention (0.0007 to 0.111). Tiny differences flip the 8-of-256 expert choice. The Q5_1 PLE table decodes as an independent Python decode of the same bytes (`tests/qwen4_table_real.rs`). **Not covered:** a perplexity comparison, and sparse attention beyond 2051 cells against llama.cpp on this model.

## Tolerances / parity metric
Defined in S11.

## Limits
- Plain dense attention is assumed to be standard GQA softmax attention (llama.cpp's `build_attn` internals were not read) `[UNVERIFIED]`.
- The engine supports exactly one PLE layer, as upstream does.
- QSA is specified for one text sequence with contiguous positions; multi-sequence caches and 2-D image positions are not built (vision is S18).
- The linear-attention head repeat is verified from the converter: V head `j` uses K head `j % Hk` (`_LinearAttentionVReorderBase`, `conversion/qwen.py`); the V rows of `attn_qkv`, `attn_gate`, `ssm_beta/alpha/a/dt` and the `ssm_out` columns are already reordered in the file.
