# S06: Speculative decoding (MTP draft layer, prompt lookup / suffix drafts, verify window)

Status: **drafted, shallow** (MTP section rewritten from upstream source and the real GGUF, not yet reviewed; server-level measurement and the decision not to implement Part B recorded, see the Measured paragraph): invariants and the MTP layer are specified; the adaptive policy is recorded as non-normative tuning. **Prompt-lookup drafting implemented** (`strata_engine::speculate`: `LookupDrafter`, the generic `decode` loop with verify window and rollback, `forward_batch_all`, `SeqState::{checkpoint,restore}` for qwen35moe and qwen4exp; R001-R007 and R030 tested with a model-free scripted decoder (many seeds, penalties, stop tokens, `max_new` cut inside a window, rollbacks and full accepts all exercised) plus the tiny real-model path). Enabled with `serve --lookup-draft N` / `launch --lookup-draft N` / config `model.lookup_draft` (**default 0 = off**). Live on Qwen3.6 IQ2_M (CPU), "repeat this text" prompt, greedy: identical output, 16.5 s -> 14.4 s for 33 tokens (about 13%, prefill included; a wider window reads more experts, so the gain is modest on this engine). No adaptive policy (always drafts when a trigram matches, replays kept tokens after a miss). **MTP draft layer (R010-R019) is built as a working draft source (step 4); its speed is NOT measured as a gain.** Step 2: **S06-R015** (`Qwen4Exp::forward_batch_all_residuals`, `forward_batch_residuals`; the head clause is untested) and the fused gate/up row-offset view (`ExpertSet::rows_view`, `tests/expert_view.rs`). Step 3: the binder (R010, dims-only amendment below), the `1 + w` fold (R011), the cell and head (R012-R014), front-only catch-up and truncate, the f64 reference oracle (R018), the real-file bind (R019). Step 4: the draft round of R014 (`MtpDrafter` implements `Drafter`), the residual hook of R016 (`Decoder::feed_traced`, `Drafter::{wants_residuals, observe_residuals}`), the server and CLI wiring (`serve --mtp PATH`, `launch --mtp PATH`, config `model.mtp`: MTP replaces prompt lookup when set and `--lookup-draft N` gives its length, default 3, 0 = off), the cache rollback test of R017, and the real-model greedy test of R019. Limits of step 4: (a) a request with MTP reads its prompt from the start, because prefix snapshots hold no residual rows (no prefix reuse under MTP); (b) memory, fixed for the prompt: the prompt's residual rows were held until decoding started (about 40 KB per token, HC * E f32 values), and are now written to the MTP cache as each prefill chunk arrives (`MtpDrafter::expect_prompt`, S06-R017); at most one row is held (`MtpStats::peak_rows`). Not measured on the real pack: the prefill chunk's own residual buffer (chunk x 40 KB, transient) still exists in `cpu.rs`, and the MTP KV cache (F32) still grows by one cell per prompt token; (c) the chain is always `max_draft` cells (no policy); (d) the greedy argmax keeps the lowest index on ties `[UNVERIFIED]`; (e) the full output head is used (no draft-vocab subset, O6 open); (f) `proposed` counts drafts before the decode loop cuts them to `max_new`. **Measured (release, real Swift IQ2_XS pack + `mtp-q2_0.gguf`, greedy, 8 new tokens, max_draft 3, raw token ids since the engine tests have no tokenizer, one process per prompt):** prompt `[760,3253,1196,760,3253]`: output identical to plain; 4 rounds, 12 proposed, 4 accepted; plain 14.1 s, MTP 18.7 s. Prompt `[151644,872,198,151645,198,151644,77091,198]`: identical; 4 rounds, 12 proposed, 4 accepted; plain 14.6 s, MTP 16.7 s. Two short runs (8/24 accepted) do not measure acceptance on real text, and in both runs the MTP decode was slower than plain decode: the drafter's three chained cells and heads per round cost more than they save at this acceptance. Speed claims for MTP are not made. **Server measurement (`strata serve`, release, Swift IQ2_XS first shard, CPU, context 4096, with and without `--mtp mtp-q2_0.gguf`; three chat requests per batch, greedy, `max_tokens` 48, `enable_thinking` false, prompts: prose continuation (48 prompt tokens), code (32), repeat-the-text (40); **single runs per batch, two batches per configuration**; the 68 GB pack does not fit the 57 GB free RAM, so every number is paging-bound).** Decode = server `seconds - ttft`. Batch 2 (same binary for both configurations): prose: plain decode 30.7 s, MTP 95.8 s (draft rounds 5.6 s, 81 proposed, 21 accepted); code: plain 30.7 s, MTP 32.5 s (draft 2.9 s, 36 proposed, 36 accepted); repeat: plain 26.7 s, MTP 32.5 s (draft 3.0 s, 33 proposed, 30 accepted). Batch 1: plain 33.6 / 35.9 / 29.7 s, MTP 101.0 / 38.3 / 33.7 s (same proposal and acceptance counts, greedy). Output identical with and without MTP for all three prompts, both batches (content, token counts, finish reasons). Plain decode varies by up to about 15% between batches. Reading: the draft rounds are 6-9% of MTP decode time. On prose, where acceptance is 26%, about 60 s of the 65 s overhead is outside the draft rounds (the verify windows; not separately instrumented). On code and repeat, where acceptance is 100% and 91%, MTP decode is 6-22% slower than plain. So MTP is not a speed gain on this pack. Acceptance on prose (26%) is far below upstream's 0.86 per step; that fits open issue O8 (the draft file is from another checkpoint), but one prompt does not show it. Part B (draft-vocab subset, adaptive length) was **not implemented**: the gate (draft cost dominates the MTP overhead) is not met. Counters are exposed as `vllm:spec_decode_num_{draft,accepted}_tokens_total` in `/metrics` and per request in the log (`drafts`, `mtp draft time`). **S06-R020/R021 (MTP half): R021 implemented for point-mass drafts (prompt lookup) in the engine, opt-in by `DecodeParams::accept = Prob`, default `Exact`; reachable from config `speculation.accept` (S13-R011) with `serve --config` / `launch --config` and, from the upstream environment switches `STRATA_SPEC_PROB` / `STRATA_SPEC_COUPLED`; synthetic evidence only.** R020 is met for lookup drafts by R002 (see the opt-in section). **R020/R021 with the MTP draft layer:** `MtpDrafter` samples its chain steps (`Drafter::propose_detailed`, `DraftCtx`) — coupled drafts with the verify row's own uniform (`DraftAccept::Coupled`), or from the step's q list with its own stream and the q exposed (`DraftAccept::Prob`) — and the verify loop's probabilistic path is the ported `spec_verify_row` (`min(1, p/q)`, residual `norm(max(0, p - q))`, the `|1<<61`/`|1<<62`/`|1<<63` draw spaces). Evidence: the ported `coupled_draft.hpp` arithmetic vectors (`tests/coupled_draft.rs`), a scripted coupled drafter that keeps every draft for every seed on a position-independent fixture (and reproduces the plain text; the argmax control rejects), a 20000-seed q-list test whose emitted frequencies match `p` and whose kept fraction matches `sum min(p, q)`, and the tiny-fixture MTP runs under both modes. Crate target: `strata-engine` (`speculate.rs`, `sampler.rs`, `mtp.rs`, `coupled.rs`).

## Purpose
Emit several tokens per full-model pass without changing what is emitted. The *only* normative guarantee is output
invariance; speed policy is tunable and not part of the compatibility contract.

## Sources studied
- `include/strata/core/mtp.hpp` (whole file, 279 lines): API and header maths (the header says "fc_hidden per stream"; checked below).
- `src/core/mtp.cpp` (upstream, MIT, read-only): L58-80 (catch-up env), L184-330 (`make_q4_*`, `load`: dense/expert files, required tensor list, KV ring), L664-800 (`record_front`: embedding, fc projections, attention HC, K/V), L787-1000 (`record_rest`: q/gate/rope, dense attention, o_proj, MLP HC, router, experts, shared expert, final mixer, head, argmax), L1021-1110 (prefill and round/step capture, `draft` cell layout), L1137-1375 (`prefill`, `draft`), L1486-1501 (`draft_first`). Not read in mtp.cpp: L330-660 (KV ring, coupled setup, top-2 diagnostic), L1377-1485 (`stage_source_R`, `prepare_chain`, `chain_launch`: pipelining and forcing, which do not change the cell maths).
- `src/kernels/cuda/verify_kernels.cu` L564-580 (`mtp_select`: next step's residual is the layer's output residual row, token is the row's argmax); `src/kernels/cuda/native_router.cu` L95-97 and L147-149 (router: softmax over 512, top-10, renormalise with floor `6.1035e-5`, the same rule as S04-R040); `include/strata/core/coupled_draft.hpp` (read in full for R020/R021: the cell/counter arithmetic, the penalty-ring rule and the 4096 cap) and `include/strata/core/spec_prob.hpp` (read in full: `spec_verify_row`/`spec_pick`, the three draw spaces, the q list, the "no q means point mass" decision), `src/kernels/cuda/sampler.cu` L845-1110 (`coupled_merge_kernel`, `spec_draft_merge_kernel`, `spec_verify_merge_kernel`: the coupled draw is the verifier's own `philox(seed, pos)`; the prob draft's is `pos | 1<<61`) and `src/core/coupled_draft_test.cpp` (ported to `tests/coupled_draft.rs`).
- `tools/mtp_pack.py` (how the GGUF was written: raw HF tensors, F32 for 1-D, experts Q2_0 with per-block MSE scale), `tools/mtp_rt.py` L26-28, L61-111 (the runtime files: experts blob layout, `+1` on every F32 tensor, Q8 list), `tools/draft_vocab.py` (draft-head subset, header only).
- Runtime artefacts already on disk: `/var/lib/strata/Strata-data/mtp/rt/{dense.bin,dense.txt,experts.bin,draft_vocab.bin}`. Checked: `experts.bin` = 512 x 1,382,400 B = 707,788,800 B, equal to the two Q2_0 tensors in the GGUF; `dense.bin` F32 entries equal the GGUF's raw values **plus 1** (e.g. `pre_fc_norm_embedding[0]` raw -0.64453 -> runtime 0.35547).
- The real MTP GGUF `/var/lib/strata/Strata-data/mtp/mtp-q2_0.gguf` (header read with the strata-gguf reader from a scratch crate, nothing committed): 31 tensors, 5 metadata keys (table below).
- `crates/strata-engine/src/{model4.rs (L100-260 load, L572-625 hc_mix/hc_combine, L809-1070 run_batch), moe.rs (L1-80 `ExpertSet`, `MoeWeights`), attention.rs (L300-330 `attend`), linear.rs (L60-135 `Matrix`), model.rs (L298-330 `f32_tensor`, `matrix`), speculate.rs (whole file), tests/speculate.rs, tests/speculate_sources.rs, tests/common/mod.rs (tiny qwen4exp builder), tests/qwen4exp_oracle.rs (skip-on-missing pattern)}`.
- `third_party/llama.cpp` (in `/var/lib/strata/strata`): **no MTP graph for qwen4exp** (grep for mtp/nextn finds only the converter flags). So llama.cpp is *not* an MTP oracle.
- `tools/mtp_probe.py`: cited by `mtp.hpp` (the acceptance numbers); **not present in the checkout** (`tools/` has `mtp_fetch.py`, `mtp_pack.py`, `mtp_rt.py` only). The acceptance numbers below are therefore quoted, not re-measured.
Not read: `verify.cpp` (3128 lines), `src/spec/*`, `docs/DETAILS.md`, the `native_qsa_*` kernels beyond their call sites (their scale constants are assumed, see below), the GGUF tensor data beyond a few norm values.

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
- `general.architecture = "qwen4exp-mtp"` (not `qwen4exp`: the main loader must reject it and this loader must reject `qwen4exp`). Metadata has **no hyper-parameters**: only `strata.mtp.source` ("Qwen/Qwen3.8-Flash-Next BF16 checkpoint"), `strata.mtp.source_sha256`, `strata.mtp.expert_format = "q2_0"`, `strata.mtp.expert_quantizer`. Every shape comes from the main model (below).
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
Resolved: the spec's old `[UNVERIFIED: shapes]` is settled: `fc_hidden` is `[2560, 2560]` so it takes one stream's slice, and it is applied once per stream (upstream `record_front`: one `native_mmvq` per group of up to 8 stream rows, then `add_streams_broadcast`). The opt-in `--mtp-hnorm stream` (upstream) replaces the single RMS by one RMS per stream with its own slice of `g_ph`; it is **not** normative here and gets no requirement (drafts only).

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
The MTP needs `R_c` (the residual after the last layer, **before** the output HC mix: `run_batch`'s `res`) for every position it prefills and for each verify-window row. Before step 2, `run_batch` returned logits only; it now takes an optional residual sink (R015 entry below). The residual rows are exactly the `res` rows that the existing `hc_mix(&self.head, r)` consumes; returning them costs no extra arithmetic.

### Draft plug-in (**S06-R016**)
Today `speculate::decode` hard-wires `LookupDrafter` (`max_draft: usize`) and `Decoder::{feed, feed_all}` return logits only. Proposed: a `Drafter` trait with two calls, `observe(Window)` and `propose(max) -> Vec<u32>`, where (**drift:** the step-1 trait in `speculate.rs` (commit `bffc28a`) is token-wise instead: `observe(u32)`, `propose(max)`, `on_round(accepted, committed)`; the `Window` form below was not built, and `Window` is still the form the MTP drafter needs for residuals)
```
Window { pos: usize,           // position of window row 0
         residuals: &[f32],     // rows 0..=a, HC*E each (verify window rows that were kept, causal, so equal to a re-feed)
         picks: &[u32] }        // a+1 tokens: picks[t] = token at pos+t+1; picks[a] = the bonus
```
- `LookupDrafter` implements `observe` by appending `picks`; `propose` is the current trigram draft.
- `decode` gets a `&mut dyn Drafter` (the current `max_draft` becomes a `LookupDrafter::new(max_draft)` built by the caller, so the existing call sites keep their results). It calls `observe(Window)` after each verify, then `propose(max_new - produced)`.
- The rows `0..=a` of the verify call are reused after a mismatch: the restore-and-refeed path (`d.restore(&ck); d.feed(&window[..=kept])`) recomputes the same rows, so the residual rows of the first call are valid. `Decoder` gains `feed_all_residuals(&mut self, tokens) -> Result<(logits_rows, residual_rows)>` with a default that returns `ModelError::Unsupported`; qwen35moe does not implement it (no MTP for that family, S17).
- The first round needs the prompt's last residual and the first sampled token: the caller passes them in an initial `observe(Window { pos: P-1, residuals: [R_{P-1}], picks: [next] })`.
- Prompt prefill: the caller streams `forward_batch_all_residuals` chunks into `MtpDrafter::prefill` (per chunk, not the whole prompt: 40 KB per token, 335 MB for 8K tokens and 1.3 GB at 32K).

### Requirement list (new engine API, verified targets)
- **S06-R010 MTP binding and shapes:** `MtpDrafter::load(mtp: &GgufSet, main: &Qwen4Exp)` (`strata_engine::mtp`) checks `general.architecture == "qwen4exp-mtp"` (else `ModelError::Mtp`); binds the dense tensors of the table (#1-#21, #25-#31) with the dims of the table, checked against the main `Hp4` (E, HC, HCR, NH, HD, NKV, NE, FF; the FF values are the new `Hp4::n_ff_exp` and `n_ff_shexp`). **Amended:** the experts are checked by dims only (`[E, 2FF, NE]` gate_up, read as two `rows_view`s, and `[FF, E, NE]` down), not required to be `Q2_0`: the real file is Q2_0, but a Q2_0 `down_proj` needs FF to be a multiple of 64 and the tiny fixture has FF=32, so the synthetic fixture is F32. `K` (`expert_used_count`) is not a tensor shape; it is read from `Hp4` at each cell. The 3 indexer tensors (#22-#24) may be present or absent and are never read. Errors are `ModelError`s naming the tensor (`Tensor`, `Shape`), never panics. The main model's `token_embd` and `output` are borrowed from `main`, not copied. **Status: implemented; tested by `tests/mtp_bind.rs` (valid, indexer absent, missing tensor, wrong matrix shape, wrong expert count, wrong architecture both ways, zero gammas).**
- **S06-R011 Norm gamma convention:** every F32 norm of the MTP file (the 9 F32 tensors: #3, #4, #5, #8, #12, #20, #21, #23, #24) is applied as `1 + stored` (`x / sqrt(mean(x^2)+eps) * (1 + w)`). This differs from the main model, whose converter folded the `+1` into the GGUF (S04 "gamma convention"): the MTP packer did not, and upstream's `mtp_rt.py` adds it when writing `dense.bin` (checked: `dense.bin` = GGUF + 1). Without the fold the output is off by a per-channel factor that is near 0 for `pre_fc_norm_embedding` (stored mean -0.76). **Status: implemented** (`mtp.rs` `gain`); tested through the R018 oracle (fold on, zero-stored-gamma file), and by a hand mutant that drops the fold, which the oracle fails.
- **S06-R012 Cell input:** `e`, `h_c` and `R'_c` as in "Cell input" above, one RMS over `DH` for the hidden side, the same `fc_hidden` for every stream, `e` broadcast.
- **S06-R013 Cell layer:** the attention HC read, dense causal attention over the layer's own K/V cache (the cell's own K/V appended before its attention, a cell attends to cells `0..=pos`), gated output, the attention write (`hc_combine`), the MLP HC read, the MoE with a fused-gate-up expert set and the BF16 router, the shared expert with scalar gate, the MLP write. Output: `R_out`.
- **S06-R014 Head, bookkeeping and rounds:** final mixer without inject, main head (or the subset), greedy argmax; the cell/position rules and round algorithm above (truncate, front-only catch-up for rows `< a`, full cell for `a`, chain with the output residual, drafts `>= 0`). **Status: implemented** (`MtpDrafter::cell`, `front`, `truncate`, and the round in `Drafter::propose`). Draft wall time is counted in `MtpStats::draft_ns`. Deviations, recorded: the round does not truncate to `p` first, it keeps only the committed cells in the cache and drops the chain cells at the end of `propose` (same cache, one truncation fewer); the first round is the prompt's last residual with the first sampled token (no separate `draft_first`); the chain length is the fixed `max_draft` (no policy). Tested: `tests/mtp_decode.rs` (R017 oracle over the rounds).
- **S06-R015 Residuals of the main model:** `Qwen4Exp::forward_batch_all_residuals(st, tokens) -> (logits_rows, residual_rows)` returns the same logits as `forward_batch_all` **bit for bit**, and `residual_rows[t]` is the `res` after the last layer for `tokens[t]`; `head(hc_mix(residual_rows[last]))` reproduces the last logits row exactly (the same code path). **Status: implemented** (`model4.rs`, `run_batch` takes an optional residual sink; `forward_batch` and `forward_batch_all` pass `None`; `forward` is a separate per-token path and does not call `run_batch`). Tested in `tests/qwen4exp_residuals.rs`: residual rows bit-equal across chunk splits and token-by-token feeding, with and without the PLE block; logits bit-equal to `forward_batch_all` and to per-token `forward`; a rejected chunk returns nothing and leaves the state alone. **Not tested:** the `head(hc_mix(residual_rows[t]))` = logits row clause. The head is private and no public head API was added, so this clause is true by construction only (same `res`), not checked.
- **S06-R016 Drafter plug-in:** `decode` with a `Drafter` returns the same token stream as plain decoding for any drafts (S06-R001/R002 for greedy and seeded sampling), with the MTP drafter and with scripted drafters (the R010-R014 rules are not needed for invariance; invariance must hold for any draft values). **Status: implemented, with the shape below as built:** `Decoder::feed_traced(tokens, all_rows) -> (logits, Option<residual rows>)` (default: `feed` or `feed_all` and no residuals; qwen4exp returns them, qwen35moe does not); `Drafter::wants_residuals` (default false: `decode` then calls `feed`/`feed_all` exactly as before) and `Drafter::observe_residuals(rows)`, which gets only the committed rows `0..=kept` of each verify window (rows of rejected drafts are never reported) and the row of each plain step. Tests: `tests/mtp_decode.rs` (greedy and seeded invariance over 4 prompts and several `max_draft`; forced mixed accept/reject patterns; a decoder without residuals gets no drafts and the same text); `crates/strata-server/tests/mtp.rs` (`--mtp` text equals no-draft text; prefix reuse off under MTP; wrong file or model refused at configuration; a mis-shaped file is a load error, not a panic). `speculate.rs` tests are unchanged.
- **S06-R017 Speculative cells are never read stale:** after any sequence of rounds and rejections, the MTP cache of cells `0..p` equals the cache a fresh drafter would build from the same accepted residuals and tokens (state hash over the K/V of each cell, as S06 test plan 2). A rejected chain's cells never affect a later draft. **Status: implemented.** `tests/mtp_cache.rs`: truncate then recompute equals a fresh build bit for bit; truncate beyond the count is a no-op. `tests/mtp_decode.rs`: after 20-token MTP decodes (random drafts, and forced accept/reject patterns), the K and V bits of every cell equal those of a fresh drafter built from a reference forward pass over the committed sequence. Mutation check: removing the chain truncation fails both round tests while every invariance test still passes, so invariance alone cannot show R017. **Memory:** the prompt's residual rows are written to the cache as prefill chunks arrive, so the drafter holds at most one row (tested: `tests/mtp_decode.rs::prompt_rows_fed_per_chunk_give_the_same_drafts_and_cache_holding_one_row` checks, for chunks of 1, 3 and 4 tokens, equal tokens, counters and K/V bits against the whole-prompt path, the peak at most the chunk size, and that the whole-prompt path holds all rows; `crates/strata-server/tests/mtp.rs::chunked_prefill_with_mtp_holds_at_most_one_residual_row_and_keeps_the_text` checks it through `CpuEngine` with 3-token prefill passes). Ordering limit: a round needs its last row still pending, which the decode loop guarantees; a caller that reports rows after all tokens and proposes at once breaks the drafter (no drafts, same output) instead of corrupting the cache. **Timing change:** `MtpStats::draft_ns` used to count only the draft rounds (the catch-up ran in `propose`); the front-only catch-up now also runs as prefill rows arrive and is counted there too, so the prefill work moved from decode time into time to first token. **The timings in the Measured paragraph above predate this change** and are not comparable to numbers taken now; the server test's `draft_ns > 0` can pass on prefill catch-up alone.
- **S06-R018 Independent cell oracle:** the cell output of R012-R014 equals an independent f64 reference, written from this spec's formulas on the same weights, to relative L2 `1e-4` (synthetic fixture; the bound is a test choice, not S11). This catches arithmetic and fold errors that invariance (R016) cannot see, because a wrong draft only costs speed. **Status: implemented** (`tests/mtp_reference.rs`: an f64 reference written from these formulas and S04-R010/R011/R040; 3 seeds x 6 positions with the KV history; relative L2 at most `1e-4` on residual and logits; plus a zero-gamma file). Limits: the fixture is F32, so the BF16 and Q2_0 activation roundings (`ActQuant`) are **not** covered by this oracle. Two mutants (no `1+w` fold; per-stream hnorm as default) were applied by hand and both fail it.
- **S06-R019 Real-file binding and one cell:** with `STRATA_TEST_MTP` (and the main model's `STRATA_TEST_SWIFT`) set, the real `mtp-q2_0.gguf` binds (R010), one cell over a real residual is finite, and the first draft for the prompt "repeat" is in vocabulary range. Without the variables the test prints `SKIP:` and passes (the `qwen4exp_oracle.rs` pattern). The greedy acceptance smoke test is `#[ignore]`d with a loose floor (acceptance is a target, not a gate; see the upstream numbers). **Status: partly.** `tests/mtp_real.rs` (ignored, passed in release against the real `mtp-q2_0.gguf` and the Swift IQ2_XS first shard): the file binds, and one cell with a fixed pseudo-random residual is finite (the real Q2_0 experts and BF16 dense weights). Step 4 adds `greedy_text_with_the_real_draft_equals_plain_decoding` (ignored, release, real main residuals through the decode loop): greedy text identical to plain decoding on two prompts, with the measured counters and times in the Measured paragraph above. **Not done:** the prompt for "repeat" (the engine tests have no tokenizer: raw ids are used; `STRATA_TEST_PROMPT_IDS` overrides them), and the acceptance is printed, not asserted (no floor).

### Numerics of the draft (**non-normative**, S06-R001 makes any draft safe)
- Upstream runs the attention, `fc_*` and shared-expert projections as Q8_0 (`mtp_rt.py` `Q8` list), the experts as Q2_0 with a Q8 activation, and the router and HC matrices as BF16. Ours runs BF16 tensors through the existing dequant+f32-dot path (`linear.rs` `matvec` fallback; activation quantisation as for the main model's BF16 tensors **[UNVERIFIED: `ActQuant::for_type(BF16)`]**). Drafts may differ from upstream's; the output may not.
- **Cost (computed from shapes, not measured):** per draft step the dense cell is about 160 MMAC (q 31 M, o 16 M, MoE 49 M (10 experts x 3 x 2560 x 640), shared 5 M, fc_hidden 26 M (four streams), fc_embedding 7 M, HC matrices 20 M, K/V 3 M, router 1 M), and the head is `2560 x 248320 = 636 MMAC`, so **the head is about 80% of a draft step (about 4x the cell)**. `rt/draft_vocab.bin` holds **106,299** int32 ids (425,196 B; the doc comment in `tools/draft_vocab.py` and `mtp.hpp` quote 40K for the `_en` file), which cuts the head to about 43%. The ratio of a draft step to a main decode token is **not computed here** (it needs the main model's active-parameter count and the type of `output.weight`); measure before choosing the default.
- Measured acceptance (upstream `tools/mtp_probe.py`, greedy, not in this checkout): 0.89 / 0.86 / 0.85 at draft steps 1/2/3; "2.4-3.2 tokens per pass" (HOW_IT_WORKS). Performance targets only.

### Open issue: the draft model is from a different checkpoint
The file's metadata names `Qwen/Qwen3.8-Flash-Next`; our main pack is the Swift Qwen4exp IQ2_XS. **Verified:** all shapes match the main model's table (E, HC, HCR, 512 experts, top-10, FF 640). **[UNVERIFIED]:** that the draft weights are meaningful for our main pack. Only measured acceptance can show it.

## Prompt lookup / suffix drafts (S06-R030..)
- **S06-R030 Prompt-lookup drafts:** the draft is the continuation (at most `max_draft` tokens) of the most recent earlier occurrence of the context's last three tokens; no earlier occurrence (the suffix itself does not count) means no draft. Which occurrence or how long is non-normative (S06-R001 makes any draft safe).
- History hash table keyed on the last 3 tokens (`min_match >= 3`, default window up to 5-6 drafted tokens, `max_match` bounds match length), open-addressing, load factor <= 0.5, capacity in tokens; `reset()` per conversation; if the history outgrows capacity the table stops inserting (draft quality only).
- Draft = continuation of the most recent (or longest) earlier occurrence of the current suffix. Output invariance makes the exact structure non-normative; the constants above are informative.

## Policy (non-normative; tuning notes)
Upstream's `Controller` maximises expected tokens/ms: `E[tokens](k) = 1 + sum_{i<k} prod_{j<=i} p_j` using per-position MTP acceptance priors (0.86 each) and match-length bucketed lookup acceptance priors (0.35/0.6/0.8/0.92 or 0.75/0.88/0.93/0.96 in `DraftPolicy`; buckets by match length <6, <12, <24, else), learned online with EMA (α 0.05-0.1), against a measured cost model of window cost vs size (`kShape` = 0,1,1.35,1.7,2.05,2.45,2.85,3.25,3.6 relative to one token), only drafting if the gain exceeds a margin. `K_MAX` and `kMaxT=8`.
Our requirement: a policy interface (`choose(context) -> {source, k}` + `observe(outcome)`) so policies are swappable and testable with a fake cost model; ship upstream's as default. The MTP's chain stop rule (`pj >= min_p`, upstream `draft`) is one input of this policy.

## Opt-in sampled modes (S06-R020/R021)

Upstream has two sampled modes (`include/strata/core/coupled_draft.hpp`, `spec_prob.hpp`, both off by default), read here as the
requirements below. Upstream measured neither as faster than exact-match.

- **S06-R020 Coupled drafting.** A drafter that samples its draft uses the verify row's own draw, so the output is a function of the
  seed alone. **For a drafter with no distribution (prompt lookup, suffix drafts) there is nothing to sample**: the draft is a point
  mass and the rule is the default exact-match rule of R002 (the row's draw decides, the draft is kept iff equal). So R020 is met for
  lookup drafts by R002, with the inverse-CDF draw and with the Gumbel draw (S05-R010); no separate mode. Tested in
  `tests/speculate.rs` (seeded output equal with and without drafts, Philox and Gumbel).
  **Implemented for the MTP draft layer.** The decode loop calls `Drafter::propose_detailed(max, Some(&DraftCtx))`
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
  ring against `sampler::penalty_rows`, the window-length table). Mutation: `first_row` off by one fails the coupled acceptance
  test. Wiring: `speculation.accept = "coupled"` (S13-R011) or `STRATA_SPEC_COUPLED=1`; `STRATA_SPEC_PROB=1` wins over both.
- **S06-R021 Probabilistic acceptance.** For a draft `d` with distribution `q` (a list) the standard rule is: accept with probability
  `min(1, p(d)/q(d))`; on reject, sample from `norm(max(0, p - q))`. `p` is the **post-chain** list the sampler draws from (penalties,
  top_k, top_p, min_p, temperature, renormalised), never the raw softmax. Output is distributed exactly as `p`, whatever `q` is.
  **Point mass (decision):** a drafter without a list (prompt lookup) has `q = delta(d)`, so it is accepted with probability
  `p(d)` and the residual is `p` with `d` removed. Upstream's `spec_prob.hpp` says the same ("NO q MEANS POINT MASS, NEVER q = 0").
  Implemented for point-mass drafts (`speculate.rs`, `DecodeParams::accept = DraftAccept::Prob`, default `Exact`).
  **Implemented for MTP drafts with a q list.** A `Drafter` returns `Draft { token, q }` from `propose_detailed`;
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
  committed tokens (S06-R017). Mutations: the residual clamp `max(0, p - q)` dropped and q ignored in the accept rule each fail
  the statistical/vector tests. Tuning switches of upstream (`STRATA_SPEC_PROB_GATE`, `_DT`, `STRATA_SPEC_MIN_TEMP`, the
  `--spec-min-p` draft-length gate) remain unimplemented: drafts are always `max_draft` long and q runs at the request's
  temperature.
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
    largest kept-fraction deviation 0.0022, under both rules. Mutation check (by hand): always accepting `d` fails
    (frequency 1.0000 vs p 0.6285), and resampling fresh from `p` on reject fails (0.8621 vs 0.6285).
  - **State test:** output under `Prob` differs from plain by design, so the model state is checked directly: after
    any reject the model holds exactly the committed tokens (`tests/speculate.rs`, 16 seeds, rollbacks counted; a mutant that
    skips the restore fails it).
  - **Wiring:** config `speculation.accept = "probabilistic"` (S13-R011) sets it for every request through `CpuEngine::with_accept`; the default is `exact`. Reachable from `serve --config` / `launch --config` and, from `STRATA_SPEC_PROB=1` (no command-line flag). Evidence is still synthetic only: the statistical test on the model-free decoder and the server test on the tiny fixture (`strata-server/tests/speculation_accept.rs`). No measurement on the real pack.

## Test-vector plan
1. Invariance tests (core of this spec): for a fixed model (tiny synthetic first) and several prompts: plain decode vs speculation with (a) perfect oracle drafts, (b) adversarial random drafts, (c) drafts always wrong, (d) variable-length windows, greedy and seeded-sampled — token streams identical. **R016.** With the MTP drafter this is the same test with a real drafter; it proves nothing about the cell math (a wrong MTP is just slow).
2. State commit tests: after any accepted-length pattern, recurrent/conv/PLE/KV/indexer state equals sequential processing (state hash comparison, upstream has `STRATA_STATE_HASH` as a precedent). For the MTP cache, **R017**.
3. Suffix drafter unit tests (port `suffix_drafter_test.cpp`, `draft_policy_test.cpp`, `controller_test.cpp`: read for cases in Stage B).
4. MTP cell parity. **Upstream oracle is not available in this checkout**: no `mtp_probe.py`, no MTP graph in the llama.cpp fork, and upstream's runtime has only the top-2 diagnostic (`STRATA_MTP_TOP2`, token ids, no residuals). Therefore: (a) the **f64 reference cell** from this spec's formulas (R018), and (b) a statistical acceptance test on a corpus once the real file binds (R019, ignored, loose floor). If a dump of `R_c`, `e`, `h`, cell output from upstream is wanted later, it needs a small instrumented build (open question O5).
5. Policy: with a deterministic fake cost model, choice sequence matches upstream's on recorded traces.

### Synthetic MTP fixture (for R010-R018)
A builder in `crates/strata-engine/tests/common` that writes a `qwen4exp-mtp` GGUF with the 31 names and shapes of the table, sized to the existing tiny qwen4exp fixture (E=2560 is too large for a fast test, so the fixture must use the tiny `E`, `HC`, `NH`, `HD`, `NE`, `K`, `FF` of `tiny_qwen4_bytes`; the binder's shape check takes these from the main `Hp4`, so the table's *names and rank* are kept and only the sizes shrink). Small random F32 values for every tensor (Q2_0 experts do not fit FF=32; see the R010 amendment), norms written **raw** (`w` centred on 0), so the fold of R011 is exercised. Expected values for the f64 reference cell come from the same weights.
- A test with `w = 0` for every norm must give a non-zero output (the effective gamma is 1); a second test with the fold removed must fail R018 (checked once by hand, then kept as a documented mutation, not as CI).

### Engine-side tests
- R015: `forward_batch_all_residuals` vs `forward_batch_all` on the tiny qwen4exp fixture: logits bit-equal; residual rows fed to `hc_mix` + output reproduce the logits (bit-equal).
- R016: scripted drafters (random, perfect, always wrong, variable `a`) through the generic `decode` and the MTP drafter on the tiny fixture, greedy and seeded, many seeds (the `speculate.rs` harness).
- R017: many random accept patterns with rollbacks; state hash of the MTP cache vs a fresh build.

## Open questions
- **O1** Whether bit-identical logits between window sizes are achievable on our CPU/GPU kernels (determines S06-R001 strength; relates to S11).
- **O2 (resolved)** `h`/`e` shapes: `fc_hidden` is `[2560,2560]` and applied per stream to one RMS over the 10240 values (`mtp.cpp` L698-709); `e` is broadcast. Settled in "Cell input".
- **O3** How batch slots interact (`--batch-mtp`); batching is S09/S12 scope decision (see S12: upstream default is one request at a time).
- **O4** Is MTP available for other MoE families? (Only if the GGUF provides it; S17.)
- **O5** Upstream MTP oracle: needs an instrumented upstream build (dump `R_c`, `e`, `h`, the cell output per draft). Not blocking R010-R018 (f64 reference); needed only for a true layer-level parity test.
- **O6** (partly answered: `rt/draft_vocab.bin` is raw int32, 106,299 unique ids, all below the 248,320 vocabulary, read the way upstream's `mtp.cpp` reads it; no subset implemented, the Part B gate was not met) Draft head subset: which of `rt/draft_vocab.bin` (106,299 ids) and `data/draft_vocab_en.bin` (quoted as 40K) the engine should use, and whether a subset changes greedy drafts only (it does, by construction; S06-R001 covers it).
- **O7** The argmax tie rule of upstream's greedy head and the top-10 tie order (both `[UNVERIFIED]`; drafts only).
- **O8** Whether the MTP weights are meaningful for the Swift pack (see "Open issue").
