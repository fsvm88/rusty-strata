# S06: Speculative decoding (MTP draft layer, prompt lookup / suffix drafts, verify window)

Status: **implemented.** `strata_engine::{speculate, mtp, coupled, spec_controller}`: prompt-lookup drafting, the MTP draft head (the separate `mtp-q2_0.gguf` and the in-file block of Qwen4-35B-A3B), the verify/rollback loop, the opt-in coupled and probabilistic acceptance, the adaptive window and the draft-vocabulary subset head. MTP is not a speed gain on the CPU engine (Swift pack server runs: 6-22% slower decoding at 91-100% acceptance); its speed on the Vulkan engine is not recorded here.

## Purpose
Emit several tokens per full-model pass without changing what is emitted. The *only* normative guarantee is output
invariance; speed policy is tunable and not part of the compatibility contract.

## Sources
- `include/strata/core/mtp.hpp` (whole file, 279 lines): API and header maths (the header says "fc_hidden per stream"; checked below).
- `src/core/mtp.cpp` (upstream, MIT, read-only): L58-80 (catch-up env), L184-330 (`make_q4_*`, `load`: dense/expert files, required tensor list, KV ring), L664-800 (`record_front`: embedding, fc projections, attention HC, K/V), L787-1000 (`record_rest`: q/gate/rope, dense attention, o_proj, MLP HC, router, experts, shared expert, final mixer, head, argmax), L1021-1110 (prefill and round/step capture, `draft` cell layout), L1137-1375 (`prefill`, `draft`), L1486-1501 (`draft_first`). Not read in mtp.cpp: L330-660 (KV ring, coupled setup, top-2 diagnostic), L1377-1485 (`stage_source_R`, `prepare_chain`, `chain_launch`: pipelining and forcing, which do not change the cell maths).
- `src/kernels/cuda/verify_kernels.cu` L564-580 (`mtp_select`: next step's residual is the layer's output residual row, token is the row's argmax); `src/kernels/cuda/native_router.cu` L95-97 and L147-149 (router: softmax over 512, top-10, renormalise with floor `6.1035e-5`, the same rule as S04-R040); `include/strata/core/coupled_draft.hpp` (read in full for R020/R021: the cell/counter arithmetic, the penalty-ring rule and the 4096 cap) and `include/strata/core/spec_prob.hpp` (read in full: `spec_verify_row`/`spec_pick`, the three draw spaces, the q list, the "no q means point mass" decision), `src/kernels/cuda/sampler.cu` L845-1110 (`coupled_merge_kernel`, `spec_draft_merge_kernel`, `spec_verify_merge_kernel`: the coupled draw is the verifier's own `philox(seed, pos)`; the prob draft's is `pos | 1<<61`) and `src/core/coupled_draft_test.cpp` (ported to `tests/coupled_draft.rs`).
- `tools/mtp_pack.py` (how the GGUF was written: raw HF tensors, F32 for 1-D, experts Q2_0 with per-block MSE scale), `tools/mtp_rt.py` L26-28, L61-111 (the runtime files: experts blob layout, `+1` on every F32 tensor, Q8 list), `tools/draft_vocab.py` (draft-head subset, header only).
- Runtime artefacts already on disk: `/var/lib/strata/Strata-data/mtp/rt/{dense.bin,dense.txt,experts.bin,draft_vocab.bin}`. Checked: `experts.bin` = 512 x 1,382,400 B = 707,788,800 B, equal to the two Q2_0 tensors in the GGUF; `dense.bin` F32 entries equal the GGUF's raw values **plus 1** (e.g. `pre_fc_norm_embedding[0]` raw -0.64453 -> runtime 0.35547).
- The real MTP GGUF `/var/lib/strata/Strata-data/mtp/mtp-q2_0.gguf` (header read with the strata-gguf reader from a scratch crate, nothing committed): 31 tensors, 5 metadata keys (table below).
- `crates/strata-engine/src/{model4.rs (L100-260 load, L572-625 hc_mix/hc_combine, L809-1070 run_batch), moe.rs (L1-80 `ExpertSet`, `MoeWeights`), attention.rs (L300-330 `attend`), linear.rs (L60-135 `Matrix`), model.rs (L298-330 `f32_tensor`, `matrix`), speculate.rs (whole file), tests/speculate.rs, tests/speculate_sources.rs, tests/common/mod.rs (tiny qwen4exp builder), tests/qwen4exp_oracle.rs (skip-on-missing pattern)}`.
- `third_party/llama.cpp` (in `/var/lib/strata/strata`): **no MTP graph for qwen4exp** (grep for mtp/nextn finds only the converter flags). So llama.cpp is *not* an MTP oracle.
- `tools/mtp_probe.py`: cited by `mtp.hpp` (the acceptance numbers); **not present in the checkout** (`tools/` has `mtp_fetch.py`, `mtp_pack.py`, `mtp_rt.py` only). The acceptance numbers below are therefore quoted, not re-measured.

## Normative requirements
- **S06-R001 Output invariance (greedy):** with temperature 0, the token stream is identical with speculation on or off and for any draft source/length. A draft is accepted iff it equals the token plain decode would produce (argmax of the verify row computed with the same arithmetic as single-token decode: upstream makes the multi-token kernels bit-identical per token; our requirement is "same token", realised however our backend guarantees it; where a backend cannot guarantee bitwise-equal logits across window sizes, the invariance claim weakens to "equal up to S11 tolerance" and must be stated per backend).
- **S06-R002 Output invariance (sampled, default mode):** with temperature > 0 a draft is kept only if it equals the token the *sampler* picks for that row using the same Philox draw it would use in plain decode (`counter = position`, S05-R009). Hence a seeded request produces the same text with or without drafts (given equal logits). Rejection/ coupled modes (S06-R020/R021) are opt-in and weaker.
- **S06-R003 Verify window:** a window of `T` tokens at consecutive positions `p0..p0+T-1` = [last accepted token, drafts...] runs through all layers in one pass; row `t`'s sampler output is the token for position `p0+t+1`. Accepted prefix length `n` = number of leading drafts that match their row; **always at least one new token is committed** (row `n`'s own pick, the "bonus" token). Committed tokens this window = `n+1`.
- **S06-R004 State commit/rollback:** after verification `commit(n_keep = n+1 tokens of the window)` makes only the kept tokens permanent:
  KV cells and indexer keys past the kept prefix are dead (overwritten when those positions are processed again); **recurrent state** (GDN conv history + S matrix, PLE conv history) must equal the state obtained by processing exactly the kept tokens sequentially (upstream: replay kept tokens from stored inputs; llama.cpp fork: per-slot rollback snapshots `n_rs_seq+1`); the **indexer key tail** (incomplete block under construction) is restored from a snapshot then re-appended with accepted keys (a rejected key could otherwise pollute a block still in use). Our implementation may choose any mechanism meeting: *state after commit == state of plain sequential processing of the same tokens* (testable: S04 invariant 4 extended).
- **S06-R005 Penalty history:** row `t` of the window uses penalty history = tail ++ window[0..=t] (S05 `penalty_rows`), so drafting never changes which tokens are penalised.
- **S06-R006 Stop conditions inside a window:** EOS / stop token inside accepted tokens ends generation at that token; tokens after it are discarded; `max_new` is respected exactly (never emit more than requested even if the window accepted more).
- **S06-R007 Cancellation/STOP** between windows only (the window is atomic); the committed prefix is exactly what has been emitted.
- **S06-R008 Mixed sources:** drafts may come from (a) the MTP layer, (b) prompt lookup / suffix match over the context, (c) none; the choice per round is a policy (below); a round never mixes sources. A draft with no distribution (lookup) uses exact-match acceptance (R002) **by default**; with the opt-in R021 mode it is a point mass (`q = delta(d)`, R021), which has the same acceptance probability and is opt-in only.

## MTP draft layer (S06-R010..R019) — `mtp-q2_0.gguf`

### What the file is (verified)
- `general.architecture = "qwen4exp-mtp"` (not `qwen4exp`: the main loader must reject it and this loader must reject a `qwen4exp` file **without** `mtp.*` tensors (one carrying them is accepted, S17-R006)). Metadata has **no hyper-parameters**: only `strata.mtp.source` ("Qwen/Qwen3.8-Flash-Next BF16 checkpoint"), `strata.mtp.source_sha256`, `strata.mtp.expert_format = "q2_0"`, `strata.mtp.expert_quantizer`. Every shape comes from the main model (below).
- GGUF v3, alignment 32, **31 tensors**, 889,014,272 bytes: 707,788,800 B of routed experts (Q2_0) + 181,225,472 B of dense tensors. Names are the HF names with the `mtp.` prefix (`mtp.layers.0.*`), **not** the main model's `blk.N.*`. Dims are stored innermost first, so a linear `[in, out]` is written `[in, out]` (same convention as S04).
- Type census: **20 BF16, 9 F32, 2 Q2_0** (`ggml` ids 30, 0, 42; all already decodable by `strata-gguf`, no new quant type).

| # | GGUF name | dims (stored) | type | used by the draft | runtime role |
|---|---|---|---|---|---|
| 1 | `mtp.fc_embedding.weight` | [2560, 2560] | BF16 | yes | `e = W_fe · en` |
| 2 | `mtp.fc_hidden.weight` | [2560, 2560] | BF16 | yes | `h_c = W_fh · hn_c`, applied to each stream |
| 3 | `mtp.pre_fc_norm_embedding.weight` | [2560] | F32 | yes | gamma of `en` (+1 at load, R011) |
| 4 | `mtp.pre_fc_norm_hidden.weight` | [10240] | F32 | yes | gamma of `hn` over `HC*E` (+1, R011) |
| 5 | `mtp.hyper_connection_mixer.hc_norm.weight` | [10240] | F32 | yes | final mixer norm (+1) |
| 6 | `mtp.hyper_connection_mixer.input_mix_weight_down.weight` | [10240, 320] | BF16 | yes | final mixer `down` |
| 7 | `mtp.hyper_connection_mixer.input_mix_weight_up.weight` | [320, 10240] | BF16 | yes | final mixer `up` |
| 8 | `mtp.layers.0.attn_hyper_connection.hc_norm.weight` | [10240] | F32 | yes | attention HC norm (+1) |
| 9 | `mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight` | [10240, 320] | BF16 | yes | attention HC `down` |
| 10 | `mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight` | [320, 10240] | BF16 | yes | attention HC `up` |
| 11 | `mtp.layers.0.attn_hyper_connection.block_inject_weight.weight` | [10240, 4] | BF16 | yes | attention HC `inject` (`[HC, DH]`) |
| 12 | `mtp.layers.0.mlp_hyper_connection.hc_norm.weight` | [10240] | F32 | yes | MLP HC norm (+1) |
| 13 | `mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight` | [10240, 320] | BF16 | yes | MLP HC `down` |
| 14 | `mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight` | [320, 10240] | BF16 | yes | MLP HC `up` |
| 15 | `mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight` | [10240, 4] | BF16 | yes | MLP HC `inject` |
| 16 | `mtp.layers.0.self_attn.q_proj.weight` | [2560, 12288] | BF16 | yes | `Qfull`, per head `[q(256) \| gate(256)]` |
| 17 | `mtp.layers.0.self_attn.k_proj.weight` | [2560, 512] | BF16 | yes | K (2 kv heads x 256) |
| 18 | `mtp.layers.0.self_attn.v_proj.weight` | [2560, 512] | BF16 | yes | V (no norm) |
| 19 | `mtp.layers.0.self_attn.o_proj.weight` | [6144, 2560] | BF16 | yes | attention output projection |
| 20 | `mtp.layers.0.self_attn.q_norm.weight` | [256] | F32 | yes | per-head q norm (+1) |
| 21 | `mtp.layers.0.self_attn.k_norm.weight` | [256] | F32 | yes | per-kv-head k norm (+1) |
| 22 | `mtp.layers.0.self_attn.indexer.index_qk_proj.weight` | [2560, 640] | BF16 | **no** | upstream's dense attention never reads it (loaded or ignored, R010) |
| 23 | `mtp.layers.0.self_attn.indexer.q_layernorm.weight` | [128] | F32 | **no** | (+1 in the runtime file, unused) |
| 24 | `mtp.layers.0.self_attn.indexer.k_layernorm.weight` | [128] | F32 | **no** | (+1 in the runtime file, unused) |
| 25 | `mtp.layers.0.mlp.gate.weight` | [2560, 512] | BF16 | yes | router, 512 x 2560 (**BF16 here, F32 in the main model**) |
| 26 | `mtp.layers.0.mlp.experts.gate_up_proj` | [2560, 1280, 512] | Q2_0 | yes | per expert: rows 0..639 = gate, 640..1279 = up |
| 27 | `mtp.layers.0.mlp.experts.down_proj` | [640, 2560, 512] | Q2_0 | yes | per expert down, 2560 x 640 |
| 28 | `mtp.layers.0.mlp.shared_expert.gate_proj.weight` | [2560, 640] | BF16 | yes | shared expert gate |
| 29 | `mtp.layers.0.mlp.shared_expert.up_proj.weight` | [2560, 640] | BF16 | yes | shared expert up |
| 30 | `mtp.layers.0.mlp.shared_expert.down_proj.weight` | [640, 2560] | BF16 | yes | shared expert down |
| 31 | `mtp.layers.0.mlp.shared_expert_gate.weight` | [2560, 1] | BF16 | yes | scalar gate: `sigmoid(dot(w, x))` over 2560 values |

- **Not in the file (taken from the main model):** `token_embd.weight` (the draft embeds with the main table, upstream `wt_->find("token_embd.weight")`) and `output.weight` (+ the main output HC is **not** used; the draft has its own final mixer, rows 5-7, and then the main head). No PLE block: the draft never adds a per-layer embedding.
- Checked against the runtime file: `rt/dense.txt` lists the same 29 dense tensors (the 26 used plus the 3 indexer tensors; `index_qk_proj` is re-packed as Q8_0 there and still unused upstream) and `experts.bin` holds the 2 expert tensors.
- Storage cost to the engine: BF16 dense ~0.18 GB; experts stay Q2_0 (read by the existing Q2_0 dot).

### Hyper-parameters (bind against the main model, not the MTP file)
Taken from the main `Hp4` (`qwen4exp.*` keys of the main GGUF): `E = n_embd = 2560`, `HC = hc_count = 4`, `DH = HC*E = 10240`, `HCR = hc_low_rank = 320`, `NH = 24`, `HD = 256`, `NKV = 2`, `n_rot = 64`, `rope_base`, `NE = 512`, `K = 10`, `FF = 640` (expert and shared), `V = n_vocab`. Each must equal the shape implied by the table above (R010). `eps = 1e-6` is the constant `EPS` in `mtp.cpp` (the main model's `attention.layer_norm_rms_epsilon` is the same value in S04). The rope (`n_rot`, base, sections) is the main model's (upstream shares `ModelGeometry`); attention scale `1/sqrt(HD)`: the value is passed in by `qsa_decode_attn_batch`, not read; **[UNVERIFIED: the scale constant, assumed as in S04-R020]**.

### Cell input: `e` and `h` (**S06-R012**), verified from `record_front`
```
en  = rms_E(emb(tok))  * g_pe            # g_pe = 1 + stored #3 ; emb = main token_embd row; rms over E only
e   = W_fe · en                          # W_fe = #1 (rows = out 2560, cols = in 2560), [E]
hn  = rms_DH(flat(R))  * g_ph            # ONE RMS over all DH = HC*E values; g_ph = 1 + stored #4 (length DH)
for each stream c in 0..HC:  h_c = W_fh · hn[c*E .. (c+1)*E]        # the same [E,E] matrix per stream, [E] out
R'_c = h_c + e                           # e broadcast to every stream
```
`fc_hidden` is `[2560, 2560]` so it takes one stream's slice, and it is applied once per stream (upstream `record_front`: one `native_mmvq` per group of up to 8 stream rows, then `add_streams_broadcast`). The opt-in `--mtp-hnorm stream` (upstream) replaces the single RMS by one RMS per stream with its own slice of `g_ph`; it is **not** normative here and gets no requirement (drafts only).

### The attention HC read (**S06-R013**)
`(cur, inj) = hc_mix(attn_hc, R')` with the S04-R010 formula, using #8 (norm), #9/#10 (down/up), #11 (inject). `cur` is `[E]`, `inj` is `[HC]`. **[UNVERIFIED: `fused_gr_read_multi` is assumed to be the same arithmetic as the main layer's `gr_read` (both upstream `gr` kernels); the test for this is the f64 cell oracle, R018.]**

### The layer (**S06-R013**)
```
K  = W_k · cur      -> [NKV, HD]; k_h = rms_HD(K_h) * g_k (g_k = 1 + #21); rope(k_h, pos) on the first n_rot dims
V  = W_v · cur      -> [NKV, HD]; no norm, no rope
Qf = W_q · cur      -> [NH, 2*HD]; q_h = first HD of each chunk, gate_h = second HD
q_h = rope(rms_HD(q_h) * g_q, pos)     (g_q = 1 + #20)
att = softmax(q_h · k_{kvh}^T / sqrt(HD)) · v over ALL cells 0..=pos of this layer's own cache (dense, causal, GQA: query head h uses kv head h / (NH/NKV))
att_h *= sigmoid(gate_h)            # elementwise, [NH*HD]
bo  = W_o · att                      # [E]
R'' = R' + bo * 2*sigmoid(inj / HC)  # hc_combine (S04-R011): per stream c, weight w_c = 2 sigmoid(inj_c/HC)
(cur2, inj2) = hc_mix(mlp_hc, R'')   # #12 norm, #13/#14 down/up, #15 inject
logits_r = W_r · cur2                # #25, [NE], BF16 router
p = softmax(logits_r); sel = top-10 (ties to the lowest index, as S04-R040); w = p[sel] / max(sum, 6.1035e-5)
y_moe = sum_k w_k · Wdown_{sel_k} ( silu(Wgate_{sel_k} cur2) * (Wup_{sel_k} cur2) )   # Wgate = rows 0..639 of expert sel_k's #26 block, Wup = rows 640..1279
s   = W_sd ( silu(W_sg cur2) * (W_su cur2) )          # #28-#30
y   = y_moe + s * sigmoid(dot(#31, cur2))
R_out = hc_combine(R'', y, inj2)     # the layer's output residual, [HC, E]
```
- The K/V of a cell depend only on `R'` (the front), not on the attention: a cell's K/V can be written without running the rest (**used by catch-up**, R014).
- The ordering "K norm then rope, V appended unrotated, then attention reads the cell itself" matches upstream (`record_front` appends before `record_rest` attends; `attend` in Rust pushes before reading, the same).
- The router and expert arithmetic is the main model's (`moe.rs`); the renormalisation rule and floor are verified against `native_router.cu` L114-149 (same as S04-R040). **[UNVERIFIED: tie order of the top-10 selection in the upstream kernel.]**

### The output head (**S06-R014**)
```
fin    = hc_mix_noinject(hyper_connection_mixer, R_out)   # #5 (+1), #6/#7; no inject: [E]
logits = W_out · fin                                         # W_out = the MAIN output.weight [V, E]; or only the rows of rt/draft_vocab.bin
draft  = argmax(logits)  (mapped back to real token ids when a subset is used)
prob   = softmax top-1 probability (informative, used by a min_p policy only)
```
Upstream's draft uses the main head (`head_->weights()`) or the subset (`dhead_`), greedy only (`argmax_rows` / `sample_tokens` with `greedy = true`). **[UNVERIFIED: the argmax tie rule of the upstream kernel; we use the lowest index, which S05's greedy sampler is expected to use.]**

### Cell bookkeeping and rounds (**S06-R014**), verified from `prefill`, `draft`, `capture_round`, `capture_step`, `mtp_select`
- **Cell index = absolute position.** Cell `c` pairs `R_c` (the main model's residual of position `c`) with `tok_{c+1}` (the token at position `c+1`) and has rope position `c`. Its output predicts the token at `c+2`.
- **Prefill:** cells `0..P-2` of a P-token prompt, from `R_0..R_{P-2}` and `prompt[1..P-1]`. Front only (K/V), no output needed. Cell `P-1` is not prefilled: it needs the first sampled token.
- **Round** `round(p, rows, picks, a, max_drafts)`: `rows` are the residuals of window rows `0..=a` (positions `p..p+a`), `picks[t]` is the token at position `p+t+1` (`picks[t] = drafts[t]` for the accepted rows, and `picks[a]` = the bonus token, which is the next token the main model emits).
  1. Truncate the MTP cache to `p` cells (cells `< p` are the accepted path; everything from `p` on is dropped).
  2. Front (K/V only) for cells `p..p+a-1` with `picks[t]`.
  3. Full cell for cell `p+a` with `rows[a]` and `picks[a]`: its output token is **draft 0** (predicts position `p+a+2`) and its `R_out` is the next input.
  4. For `j = 1..max_drafts`: full cell for cell `p+a+j` with input residual = the previous `R_out` (**not** the final-mixer output: upstream `mtp_select` copies the layer's output residual `R_`) and token `draft_{j-1}` (which is the token at position `p+a+j+1`). Its output is draft `j`. A chain may stop early (policy), not earlier than draft 0.
  5. Return the drafts. The next round's `p` is the position of the new window's row 0 (the bonus token), i.e. `p+a+1`, so the speculative cells `>= p+a+1` are truncated before reuse.
- **First round** (`draft_first`): after the prompt, `round(p = P-1, rows = [R_{P-1}], picks = [next], a = 0)`: the prompt's last residual with the first sampled token. Upstream does the same with `T` identical copies of the row for batching; a single row is equivalent.
- Upstream's default catch-up is `T = a+1` rows (`STRATA_MTP_CATCHUP_ALL=1` also catches up the rejected rows; off by default). We use the default: rejected rows are never caught up.
- Cell count bookkeeping: after a round with `a` accepted drafts the cache holds cells `0..=p+a` (all accepted) plus the speculative cells of the chain, which the next round drops.

### Residuals of the main model (**S06-R015**, new engine API)
The MTP needs `R_c` (the residual after the last layer, **before** the output HC mix: `run_batch`'s `res`) for every position it prefills and for each verify-window row. `run_batch` takes an optional residual sink (R015). The residual rows are exactly the `res` rows that the existing `hc_mix(&self.head, r)` consumes; returning them costs no extra arithmetic.

### Draft plug-in (**S06-R016**)
`speculate::Drafter`: `observe(token)` for every committed token, `propose(max)` / `propose_detailed(max, ctx)` for drafts, `on_round(accepted, committed)` after each verify window, `wants_residuals` / `observe_residuals(rows)` for a drafter that needs the main model's residual rows (fed through `Decoder::feed_traced`, default `feed`/`feed_all` and no rows), and `can_overlap` for one that may propose on another thread. A drafter sees only committed tokens, so any proposal is safe. A decoder with a draft head built in proposes through `Decoder::self_draft` instead (device MTP heads). The first round needs the prompt's last residual with the first sampled token; prompt residuals are streamed to the drafter per prefill chunk, never the whole prompt (40 KB per token).


### Requirement list (new engine API, verified targets)
- **S06-R010 MTP binding and shapes:** `MtpDrafter::load(mtp: &GgufSet, main: &Qwen4Exp)` (`strata_engine::mtp`) checks `general.architecture == "qwen4exp-mtp"` (else `ModelError::Mtp`); binds the dense tensors of the table (#1-#21, #25-#31) with the dims of the table, checked against the main `Hp4` (E, HC, HCR, NH, HD, NKV, NE, FF; the FF values are the new `Hp4::n_ff_exp` and `n_ff_shexp`). The experts are checked by dims only (`[E, 2FF, NE]` gate_up, read as two `rows_view`s, and `[FF, E, NE]` down), not required to be `Q2_0`: the real file is Q2_0, but a Q2_0 `down_proj` needs FF to be a multiple of 64 and the tiny fixture has FF=32, so the synthetic fixture is F32. `K` (`expert_used_count`) is not a tensor shape; it is read from `Hp4` at each cell. The 3 indexer tensors (#22-#24) may be present or absent and are never read. Errors are `ModelError`s naming the tensor (`Tensor`, `Shape`), never panics. The main model's `token_embd` and `output` are borrowed from `main`, not copied. Tested by `tests/mtp_bind.rs` (valid, indexer absent, missing tensor, wrong matrix shape, wrong expert count, wrong architecture both ways, zero gammas).
- **S06-R011 Norm gamma convention:** every F32 norm of the MTP file (the 9 F32 tensors: #3, #4, #5, #8, #12, #20, #21, #23, #24) is applied as `1 + stored` (`x / sqrt(mean(x^2)+eps) * (1 + w)`). This differs from the main model, whose converter folded the `+1` into the GGUF (S04 "gamma convention"): the MTP packer did not, and upstream's `mtp_rt.py` adds it when writing `dense.bin` (checked: `dense.bin` = GGUF + 1). Without the fold the output is off by a per-channel factor that is near 0 for `pre_fc_norm_embedding` (stored mean -0.76). `mtp.rs` `gain`; tested through the R018 oracle (fold on, zero-stored-gamma file).
- **S06-R012 Cell input:** `e`, `h_c` and `R'_c` as in "Cell input" above, one RMS over `DH` for the hidden side, the same `fc_hidden` for every stream, `e` broadcast.
- **S06-R013 Cell layer:** the attention HC read, dense causal attention over the layer's own K/V cache (the cell's own K/V appended before its attention, a cell attends to cells `0..=pos`), gated output, the attention write (`hc_combine`), the MLP HC read, the MoE with a fused-gate-up expert set and the BF16 router, the shared expert with scalar gate, the MLP write. Output: `R_out`.
- **S06-R014 Head, bookkeeping and rounds:** final mixer without inject, main head (or the subset), greedy argmax; the cell/position rules and round algorithm above (truncate, front-only catch-up for rows `< a`, full cell for `a`, chain with the output residual, drafts `>= 0`). `MtpDrafter::cell`, `front`, `truncate`, and the round in `Drafter::propose`). Draft wall time is counted in `MtpStats::draft_ns`. Deviations: the round does not truncate to `p` first, it keeps only the committed cells in the cache and drops the chain cells at the end of `propose` (same cache, one truncation fewer); the first round is the prompt's last residual with the first sampled token (no separate `draft_first`); the chain length is `max_draft`, or the adaptive window (Part B). Tested: `tests/mtp_decode.rs` (R017 oracle over the rounds).
- **S06-R015 Residuals of the main model:** `Qwen4Exp::forward_batch_all_residuals(st, tokens) -> (logits_rows, residual_rows)` returns the same logits as `forward_batch_all` **bit for bit**, and `residual_rows[t]` is the `res` after the last layer for `tokens[t]`; `head(hc_mix(residual_rows[last]))` reproduces the last logits row exactly (the same code path). (`model4.rs`; `forward_batch` and `forward_batch_all` pass `None`; `forward` is a separate per-token path and does not call `run_batch`). Tested in `tests/qwen4exp_residuals.rs`: residual rows bit-equal across chunk splits and token-by-token feeding, with and without the PLE block; logits bit-equal to `forward_batch_all` and to per-token `forward`; a rejected chunk returns nothing and leaves the state alone. **Not tested:** the `head(hc_mix(residual_rows[t]))` = logits row clause. The head is private and no public head API was added, so this clause is true by construction only (same `res`), not checked.
- **S06-R016 Drafter plug-in:** `decode` with a `Drafter` returns the same token stream as plain decoding for any drafts (S06-R001/R002 for greedy and seeded sampling), with the MTP drafter and with scripted drafters (the R010-R014 rules are not needed for invariance; invariance must hold for any draft values). Only the committed rows `0..=kept` of each verify window (rows of rejected drafts are never reported) and the row of each plain step reach the drafter. Tests: `tests/mtp_decode.rs` (greedy and seeded invariance over 4 prompts and several `max_draft`; forced mixed accept/reject patterns; a decoder without residuals gets no drafts and the same text; the coupled and probabilistic acceptance of S06-R020/R021 on the same fixture); `crates/strata-server/tests/mtp.rs` (`--mtp` text equals no-draft text; prefix reuse off under MTP; wrong file or model refused at configuration; a mis-shaped file is a load error, not a panic; an embedded head drafts without `--mtp` and a head-carrying file is accepted as `--mtp`). `last_window` is the number of drafts the last round built, not the window chosen before the `min_p` gate cut it.
- **S06-R017 Speculative cells are never read stale:** after any sequence of rounds and rejections, the MTP cache of cells `0..p` equals the cache a fresh drafter would build from the same accepted residuals and tokens (state hash over the K/V of each cell, as S06 test plan 2). A rejected chain's cells never affect a later draft. `tests/mtp_cache.rs`: truncate then recompute equals a fresh build bit for bit; truncate beyond the count is a no-op. `tests/mtp_decode.rs`: after 20-token MTP decodes (random drafts, and forced accept/reject patterns), the K and V bits of every cell equal those of a fresh drafter built from a reference forward pass over the committed sequence. Invariance tests alone cannot show R017. **Memory:** the prompt's residual rows are written to the cache as prefill chunks arrive, so the drafter holds at most one row (tested: `tests/mtp_decode.rs::prompt_rows_fed_per_chunk_give_the_same_drafts_and_cache_holding_one_row` checks, for chunks of 1, 3 and 4 tokens, equal tokens, counters and K/V bits against the whole-prompt path, the peak at most the chunk size, and that the whole-prompt path holds all rows; `crates/strata-server/tests/mtp.rs::chunked_prefill_with_mtp_holds_at_most_one_residual_row_and_keeps_the_text` checks it through `CpuEngine` with 3-token prefill passes). Ordering limit: a round needs its last row still pending, which the decode loop guarantees; a caller that reports rows after all tokens and proposes at once breaks the drafter (no drafts, same output) instead of corrupting the cache. `MtpStats::draft_ns` includes the front-only catch-up run during prefill, so a `draft_ns > 0` check can pass on prefill alone.
- **S06-R018 Independent cell oracle:** the cell output of R012-R014 equals an independent f64 reference, written from this spec's formulas on the same weights, to relative L2 `1e-4` (synthetic fixture; the bound is a test choice, not S11). This catches arithmetic and fold errors that invariance (R016) cannot see, because a wrong draft only costs speed. (`tests/mtp_reference.rs`: an f64 reference written from these formulas and S04-R010/R011/R040; 3 seeds x 6 positions with the KV history; relative L2 at most `1e-4` on residual and logits; plus a zero-gamma file). Limits: the fixture is F32, so the BF16 and Q2_0 activation roundings (`ActQuant`) are **not** covered by this oracle.
- **S06-R019 Real-file binding and one cell:** with `STRATA_TEST_MTP` (default `/var/lib/strata/Strata-data/mtp/mtp-q2_0.gguf`, present) and `STRATA_TEST_SWIFT` (the Swift IQ2_XS GGUF), the real MTP file binds (R010), one cell over a residual is finite, and greedy and seeded text through the draft equals plain decoding (`tests/mtp_real.rs`, ignored). Acceptance is printed, not asserted. The Swift GGUF is no longer on disk, so these tests skip on this machine.

### Numerics of the draft (**non-normative**, S06-R001 makes any draft safe)
- Upstream runs the attention, `fc_*` and shared-expert projections as Q8_0 (`mtp_rt.py` `Q8` list), the experts as Q2_0 with a Q8 activation, and the router and HC matrices as BF16. Ours runs BF16 tensors through the existing dequant+f32-dot path (`linear.rs` `matvec` fallback; activation quantisation as for the main model's BF16 tensors **[UNVERIFIED: `ActQuant::for_type(BF16)`]**). Drafts may differ from upstream's; the output may not.
- **Cost (computed from shapes, not measured):** per draft step the dense cell is about 160 MMAC (q 31 M, o 16 M, MoE 49 M (10 experts x 3 x 2560 x 640), shared 5 M, fc_hidden 26 M (four streams), fc_embedding 7 M, HC matrices 20 M, K/V 3 M, router 1 M), and the head is `2560 x 248320 = 636 MMAC`, so **the head is about 80% of a draft step (about 4x the cell)**. `rt/draft_vocab.bin` holds **106,299** int32 ids (425,196 B; the doc comment in `tools/draft_vocab.py` and `mtp.hpp` quote 40K for the `_en` file), which cuts the head to about 43%. The ratio of a draft step to a main decode token is **not computed here** (it needs the main model's active-parameter count and the type of `output.weight`); measure before choosing the default.
- Measured acceptance (upstream `tools/mtp_probe.py`, greedy, not in this checkout): 0.89 / 0.86 / 0.85 at draft steps 1/2/3; "2.4-3.2 tokens per pass" (HOW_IT_WORKS). Performance targets only.

### Limit: the draft model is from a different checkpoint
The file's metadata names `Qwen/Qwen3.8-Flash-Next`; our main pack is the Swift Qwen4exp IQ2_XS. **Verified:** all shapes match the main model's table (E, HC, HCR, 512 experts, top-10, FF 640). **[UNVERIFIED]:** that the draft weights are meaningful for our main pack. Only measured acceptance can show it.

## Prompt-lookup drafts (S06-R030)
- **S06-R030 Prompt-lookup drafts:** the draft is the continuation (at most `max_draft` tokens, capped at `MAX_DRAFT` = 16) of the most recent earlier occurrence of the context's last three tokens; no earlier occurrence (the suffix itself does not count) means no draft. Which occurrence or how long is non-normative (S06-R001 makes any draft safe). `speculate::LookupDrafter` keeps a `HashMap` from each trigram to the index of the token that last followed it.


## Part B: draft policy, subset head and adaptive window
All of these change only drafts, never the text.
- **Adaptive window** (`speculation.adaptive`, off by default; `spec_controller.rs`, a port of upstream `spec/controller`): a per-position acceptance EMA and upstream's cost model choose each round's chain length, with a 5% margin over plain decoding.
- **Draft-vocabulary subset head** (`--mtp-draft-vocab`; `MtpSubsetHead`): gathers the main output rows of the `draft_vocab.bin` ids (106,299 of 248,320 for the file beside the Swift draft) and computes the draft logits over them, cached once per engine. Proposals equal the masked full head's bit for bit.
- **Chain cuts:** `--spec-min-p` / `speculation.min_p` ends the MTP chain before the first draft whose draft-head probability is below P; `STRATA_SPEC_MIN_TEMP=x` keeps argmax drafts below that request temperature; `STRATA_SPEC_PROB_GATE=top` gates on q's top probability instead of the drawn token's; `STRATA_SPEC_PROB_DT=x` runs the probabilistic drafter chain at `x` times the request temperature. `min_p` can only shorten the window the controller chose. Tests: the probability helper and gate unit tests, proposal counts monotone in `min_p` with the text unchanged, the temperature floor's argmax fallback, and the engine wiring.


## Opt-in sampled modes (S06-R020/R021)

Upstream has two sampled modes (`include/strata/core/coupled_draft.hpp`, `spec_prob.hpp`, both off by default), read here as the
requirements below. Upstream measured neither as faster than exact-match.

- **S06-R020 Coupled drafting.** A drafter that samples its draft uses the verify row's own draw, so the output is a function of the
  seed alone. **For a drafter with no distribution (prompt lookup, suffix drafts) there is nothing to sample**: the draft is a point
  mass and the rule is the default exact-match rule of R002 (the row's draw decides, the draft is kept iff equal). So R020 is met for
  lookup drafts by R002, with the inverse-CDF draw and with the Gumbel draw (S05-R010); no separate mode. Tested in
  `tests/speculate.rs` (seeded output equal with and without drafts, Philox and Gumbel).
  Built for the MTP draft layer. The decode loop calls `Drafter::propose_detailed(max, Some(&DraftCtx))`
  and the context carries the target's `SamplerParams`, the acceptance rule, and `first_row` — the draw row of the window's first draft, so
  draft `j` is verified with the draw `counter + first_row + j`. Under `DraftAccept::Coupled` the MTP drafter samples chain step `j`
  with `sample_token(logits_j, hist_j, params, first_row + j)`, i.e. exactly the uniform the verifier's exact-match draw takes
  (Gumbel included: the noise is keyed by the same counter and token id), over the penalty window the verify row will count:
  the committed tokens plus this chain's earlier drafts (the ring rule of `coupled_draft.hpp`: `coupled_hist_base` /
  `coupled_hist_start` and the 4096 cap are ported in `coupled.rs`; our drafter and verifier both window the same
  uncapped history, so the cap never separates them). Verification is unchanged, so the text stays the seeded text whatever the
  drafter does; coupling only raises the acceptance rate. Evidence: a scripted coupled drafter on a position-independent fixture
  keeps **every** draft for every seed, Philox and Gumbel (32 runs, > 100 windows), and reproduces the plain text; the argmax
  control on the same fixture rejects at least one window per 16 seeds (so the full acceptance is not vacuous)
  (`tests/speculate.rs`); the tiny-fixture MTP run under `Coupled` equals plain for 3 seeds x 2 lengths (`tests/mtp_decode.rs`);
  the arithmetic vectors of `coupled_draft_test.cpp` are ported (`tests/coupled_draft.rs`: the cell/counter chain, the penalty
  ring against `sampler::penalty_rows`, the window-length table). Wiring: `speculation.accept = "coupled"` (S13-R011) or `STRATA_SPEC_COUPLED=1`; `STRATA_SPEC_PROB=1` wins over both.
- **S06-R021 Probabilistic acceptance.** For a draft `d` with distribution `q` (a list) the standard rule is: accept with probability
  `min(1, p(d)/q(d))`; on reject, sample from `norm(max(0, p - q))`. `p` is the **post-chain** list the sampler draws from (penalties,
  top_k, top_p, min_p, temperature, renormalised), never the raw softmax. Output is distributed exactly as `p`, whatever `q` is.
  **Point mass (decision):** a drafter without a list (prompt lookup) has `q = delta(d)`, so it is accepted with probability
  `p(d)` and the residual is `p` with `d` removed. Upstream's `spec_prob.hpp` says the same ("NO q MEANS POINT MASS, NEVER q = 0").
  Point-mass drafts: `speculate.rs`, `DecodeParams::accept = DraftAccept::Prob`, default `Exact`.
  For MTP drafts with a q list, A `Drafter` returns `Draft { token, q }` from `propose_detailed`;
  the verify loop builds `p` from the row and calls the ported `spec_verify_row` (upstream `spec_prob.hpp`): accept
  `d` iff `pd > 0 && u_accept * qd < pd` (point: `u_accept < pd`), residual weights `max(0, p - q)` over `p`'s support (up to 64
  entries; point: `p` without `d`), the inverse-CDF pick `spec_pick` with `u_resid`; `sum <= 0` accepts (p and q agree). The MTP
  drafter computes each step's q with the target's chain over the draft head's logits and the verify row's penalty history,
  samples the step from q with its own stream `philox(seed, draw | 1<<61)` (draw = `counter + first_row + j`), and exposes q.
  Direct vectors (`tests/coupled_draft.rs`): the min(1, p/q) bound, the residual (never the rejected draft, never a zero-weight
  token), point mass for a missing list or a missing `d`, a listed `d` with `q(d) = 0`, `d` outside `p`'s support, and q = p
  accepting for every uniform. Statistical contract (`tests/speculate.rs`, 20000 seeds, a scripted q drafter over a
  position-independent fixture): the emitted frequencies are within 0.02 of `p` at every position and the kept fraction within
  0.02 of `sum min(p, q)`; q = p accepts 100% for 8 seeds. The tiny-fixture MTP run under `Prob` keeps the cache at the
  committed tokens (S06-R017).
  - Draws: the verify row at position `pos` (draw `c = counter + pos`, S05-R007) uses `u_accept = philox_uniform(seed, c | 1<<62)` and,
    on reject, `u_resid = philox_uniform(seed, c | 1<<63)`, inverse-CDF over the residual weights (S05-R007 tail rule). Accept iff
    `u_accept < p(d)`. The bonus token after a full window is a plain sample (S05-R007 and the Gumbel switch as configured).
  - A residual token is the committed token for its position, not a fresh draw: the decode loop carries it into the next step and
    checks the stop and `max_new` rules on it. A draft that is a stop token is not decided by the verify row: the loop resamples
    the position plainly, which has the same distribution (`p(stop)` either way).
  - Greedy (`temperature <= 0`) uses exact-match (identical by construction: `p` is one-hot).
  - **Why it is opt-in with no gain:** for a point mass the acceptance probability is `p(d)`, the same as exact-match, and the
    residual is the same distribution. The only difference is the random stream: separate uniforms, so a seed no longer gives the
    same text with speculation off. Expected speed gain on lookup drafts: none.
  - **Test contract (statistical, deterministic seeds):** a model-free decoder with fixed logits per row, a drafter that always
    proposes one token `d`, and `N = 20000` seeds. The empirical frequency of each emitted token at every position must be within
    `0.02` (absolute) of the analytic `p` from the post-chain list, and the kept fraction of drafts within `0.02` of `p(d)`, for
    `d` with high, low and zero probability. The tolerance is a test choice (one standard deviation of the largest bin is 0.0035
    at `N = 20000`, so 0.02 is about 5.7 of them), not S11. Measured on the fixture: largest token deviation 0.0046,
    largest kept-fraction deviation 0.0022, under both rules.
  - **State test:** output under `Prob` differs from plain by design, so the model state is checked directly: after
    any reject the model holds exactly the committed tokens (`tests/speculate.rs`, 16 seeds, rollbacks counted).
  - **Wiring:** config `speculation.accept = "probabilistic"` (S13-R011) sets it for every request through `CpuEngine::with_accept`; the default is `exact`. Reachable from `serve --config` / `launch --config` and `STRATA_SPEC_PROB=1` (no command-line flag). Evidence is synthetic only: the statistical test on the model-free decoder and the server test on the tiny fixture (`strata-server/tests/speculation_accept.rs`). No measurement on the real pack.

## Tests
Invariance (R016: greedy and seeded, scripted and MTP drafters, random/perfect/wrong/variable windows), state after commit equals sequential processing, the MTP cache against a fresh build (R017), the f64 reference cell (R018), and the residual API (`tests/qwen4exp_residuals.rs`). Synthetic MTP fixture: a `qwen4exp-mtp` GGUF with the 31 names of the table, sized to the tiny `qwen4exp` fixture, F32 values (Q2_0 experts do not fit FF=32), norms written raw so the R011 fold is exercised.

## Limits
- llama.cpp has no graph for the separate `mtp-q2_0.gguf` head, so it has no layer-level oracle; R018 is the f64 reference of this spec's formulas. The upstream argmax and top-10 tie orders are `[UNVERIFIED]` (drafts only).
- The draft policy of upstream's controller beyond Part B is not built.

## In-file MTP block of the Qwen4-35B-A3B packing (S06-R030)

- **S06-R030:** a `qwen4exp` file that carries `blk.{n_layer}.nextn.*` (llama.cpp's layout: one attention + MoE block `blk.{n_layer}.*` with hyper-connections, `nextn.eh_proj [2E, E]`, `nextn.enorm [E]`, `nextn.hnorm [HC*E]`, `nextn.hc_head_{norm,down,up}`) is a draft source by itself (`draft_head_report(..).embedded`, `MtpWeights::bind_nextn`). The cell input is `eh_proj` over `concat(enorm(e), hnorm_s(h_c))` per stream `c` (the hidden stream is normalised per stream; llama.cpp `graph_mtp`), the norm gains are stored folded (no `+1`), the final mixer is `nextn.hc_head_*`, and the logits use the main output head. Attention is dense (the indexer tensors of the block are not read, as for the HF head), so drafts past the indexer's window are lower quality; verification keeps the text identical.
- Tested on the packed tiny model (binds, finite logits, deterministic; `tests/mtp_nextn.rs`); **oracle:** `tools/oracle/oracle_mtp_qwen4.c` runs llama.cpp `8b8de44`'s own MTP context (`LLAMA_CONTEXT_TYPE_MTP`) on the real UD-Q5_K_XL for 8 tokens; `tests/mtp_nextn_oracle.rs` (gated: `STRATA_QWEN4_MTP_ORACLE`, `STRATA_QWEN4_TOKENS`) feeds the engine's draft head llama.cpp's own `h_nextn` rows: the draft logits of pairs 1-3 are **bit-identical** to llama.cpp's, pairs 4-7 have KL(llama||strata) 0.0048 / 0.0017 / 0.0009 / 0.0014 (relative L2 2-2.5%; pair 4 flips a near-tie, llama.cpp's top two logits 0.17 apart), the same noise-floor picture as the main model. The engine's own `h_nextn` rows (the head's input) differ from llama.cpp's by 1.8%-17% relative L2 over 8 tokens (40 layers of accumulated noise; the main logits stay inside llama.cpp's own noise floor). On the Vulkan engine its speed is not recorded here; on the retired HIP engine it was slower than plain decoding, so it stays opt-in (it runs only when the draft length is above 0).

## Hardening

- A draft chain is capped at `MAX_DRAFT` (16, the config's ceiling) in `LookupDrafter::new`, `draft_upto` and MTP's `propose_detailed`; the lookup slice uses `saturating_add` (`strata-engine/tests/speculate.rs`).
