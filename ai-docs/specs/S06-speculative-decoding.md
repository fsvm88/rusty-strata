# S06: Speculative decoding (MTP draft layer, prompt lookup / suffix drafts, verify window)

Status: **drafted, shallow**: invariants and the MTP layer are specified; the adaptive policy is recorded as non-normative tuning. **Prompt-lookup drafting implemented** (`strata_engine::speculate`: `LookupDrafter`, the generic `decode` loop with verify window and rollback, `forward_batch_all`, `SeqState::{checkpoint,restore}` for qwen35moe and qwen4exp; R001-R007 and R030 tested with a model-free scripted decoder (many seeds, penalties, stop tokens, `max_new` cut inside a window, rollbacks and full accepts all exercised) plus the tiny real-model path). Enabled with `serve --lookup-draft N` / `launch --lookup-draft N` / config `model.lookup_draft` (**default 0 = off**). Live on Qwen3.6 IQ2_M (CPU), "repeat this text" prompt, greedy: identical output, 16.5 s -> 14.4 s for 33 tokens (about 13%, prefill included; a wider window reads more experts, so the gain is modest on this engine). No adaptive policy (always drafts when a trigram matches, replays kept tokens after a miss), **MTP draft layer (R010+) and sampled coupled/probabilistic modes not implemented**. Requirement coverage: **S06-R008** covered for the sources that exist, (b) lookup and (c) none (`crates/strata-engine/tests/speculate_sources.rs`, scripted decoder with a brute-force lookup oracle; a round is a lookup window or a single step, and a rejected lookup draft is replayed); source (a) MTP is absent, so the per-round policy between sources is not tested. **S06-R020/R021 (coupled, probabilistic): skipped, not implemented**, no test; the opt-in modes need the same design decision as S05-R010. Crate target: `strata-engine` (spec module).

## Purpose
Emit several tokens per full-model pass without changing what is emitted. The *only* normative guarantee is output
invariance; speed policy is tunable and not part of the compatibility contract.

## Sources studied
`include/strata/core/mtp.hpp` (header comment: layer maths), `include/strata/core/verify.hpp` (window + commit semantics), `src/spec/{controller,draft_policy,suffix_drafter}.cpp` (heads), `docs/DETAILS.md` L1075 (sampled drafting), `docs/BATCHING.md` (batch slots), MTP inventory `/var/lib/strata/Strata-data/mtp/mtp-inventory.md` and GGUF census (S01).
Not read: `src/core/mtp.cpp` (1501 lines), `verify.cpp` (3128), `src/spec/draft_source.cpp`, `coupled_draft.hpp`, `spec_prob.hpp`; the exact vLLM/HF MTP reference (`tools/mtp_probe.py`, cited by mtp.hpp, not looked up).

## Normative requirements
- **S06-R001 Output invariance (greedy):** with temperature 0, the token stream is identical with speculation on or off and for any draft source/length. A draft is accepted iff it equals the token plain decode would produce (argmax of the verify row computed with the same arithmetic as single-token decode: upstream makes the multi-token kernels bit-identical per token; our requirement is "same token", realised however our backend guarantees it; where a backend cannot guarantee bitwise-equal logits across window sizes, the invariance claim weakens to "equal up to S11 tolerance" and must be stated per backend).
- **S06-R002 Output invariance (sampled, default mode):** with temperature > 0 a draft is kept only if it equals the token the *sampler* picks for that row using the same Philox draw it would use in plain decode (`counter = position`, S05-R009). Hence a seeded request produces the same text with or without drafts (given equal logits). Rejection/ coupled modes (S06-R020/R021) are opt-in and weaker.
- **S06-R003 Verify window:** a window of `T` tokens at consecutive positions `p0..p0+T-1` = [last accepted token, drafts...] runs through all layers in one pass; row `t`'s sampler output is the token for position `p0+t+1`. Accepted prefix length `n` = number of leading drafts that match their row; **always at least one new token is committed** (row `n`'s own pick, the "bonus" token). Committed tokens this window = `n+1`.
- **S06-R004 State commit/rollback:** after verification `commit(n_keep = n+1 tokens of the window)` makes only the kept tokens permanent:
  KV cells and indexer keys past the kept prefix are dead (overwritten when those positions are processed again); **recurrent state** (GDN conv history + S matrix, PLE conv history) must equal the state obtained by processing exactly the kept tokens sequentially (upstream: replay kept tokens from stored inputs; llama.cpp fork: per-slot rollback snapshots `n_rs_seq+1`); the **indexer key tail** (incomplete block under construction) is restored from a snapshot then re-appended with accepted keys (a rejected key could otherwise pollute a block still in use). Our implementation may choose any mechanism meeting: *state after commit == state of plain sequential processing of the same tokens* (testable: S04 invariant 4 extended).
- **S06-R005 Penalty history:** row `t` of the window uses penalty history = tail ++ window[0..=t] (S05 `penalty_rows`), so drafting never changes which tokens are penalised.
- **S06-R006 Stop conditions inside a window:** EOS / stop token inside accepted tokens ends generation at that token; tokens after it are discarded; `max_new` is respected exactly (never emit more than requested even if the window accepted more).
- **S06-R007 Cancellation/STOP** between windows only (the window is atomic); the committed prefix is exactly what has been emitted.
- **S06-R008 Mixed sources:** drafts may come from (a) the MTP layer, (b) prompt lookup / suffix match over the context, (c) none; the choice per round is a policy (below); a round never mixes sources. A draft with no distribution (lookup) always uses exact-match acceptance.

## MTP draft layer (S06-R010..) — `mtp-q2_0.gguf` (31 tensors, 889 MB as Q2_0; 5.2 GB in BF16)
Sequence of cells: **cell `i` pairs the main model's final multi-stream residual `R_i` at position `i` with the token embedding of the token at position `i+1`, rotary position `i`**; its output predicts the token at position `i+2`; its own residual feeds the next draft step (for drafts beyond the first).
```
e  = fc_embedding · ( rms(embed(tok_{i+1})) * (1+w_pre_fc_norm_embedding) )     # [E]
h  = fc_hidden   · ( rms_over_10240(R_i)     * (1+w_pre_fc_norm_hidden) )        # one RMS over all 4 streams (default) ; opt-in per-stream norm (--mtp-hnorm stream) matches llama.cpp's graph
R' = h + e                                                                      # (per stream: h is per-stream [E,H]; e broadcast [UNVERIFIED: shapes; mtp.hpp says "fc_hidden per stream"])
R' -> attention hyper-connection (hc_mix/hc_combine as S04) -> QSA attention (own K/V cache, own indexer; full attention block with the same shape as the main model's attention layers: q_proj 12288, k/v 512, o_proj, q/k norm, indexer qk) -> MLP hyper-connection -> MoE (512 experts, top-10, gate_up fused, shared expert + gate) -> R += y*2*sigmoid(inject/hc) -> final mixer (hyper_connection_mixer: hc_norm, down, up) -> main model's output head
```
- Drafts are *greedy* draws of the MTP's own head (optionally a reduced "draft vocab" subset file for speed; **affects draft quality only**).
- Attention inside the MTP is dense over all its cells in upstream's runtime (identical to QSA below 2,051 cells); a Rust implementation may do either since it only changes draft quality (**S06-R001**).
- Measured acceptance (upstream `tools/mtp_probe.py`, greedy): 0.89 / 0.86 / 0.85 at draft steps 1/2/3; end-to-end "2.4-3.2 tokens per pass" (HOW_IT_WORKS). Treat as performance targets, not tests.
- The MTP file is separate from the main GGUF (`--mtp <dir>`: an `rt` directory produced by `tools/mtp_rt.py` with Q8-quantised projections; the GGUF is the master). Our pipeline reads the GGUF directly (S16 decides on a runtime repack).

## Prompt lookup / suffix drafts (S06-R030..)
- **S06-R030 Prompt-lookup drafts:** the draft is the continuation (at most `max_draft` tokens) of the most recent earlier occurrence of the context's last three tokens; no earlier occurrence (the suffix itself does not count) means no draft. Which occurrence or how long is non-normative (S06-R001 makes any draft safe).
- History hash table keyed on the last 3 tokens (`min_match >= 3`, default window up to 5-6 drafted tokens, `max_match` bounds match length), open-addressing, load factor <= 0.5, capacity in tokens; `reset()` per conversation; if the history outgrows capacity the table stops inserting (draft quality only).
- Draft = continuation of the most recent (or longest) earlier occurrence of the current suffix. Output invariance makes the exact structure non-normative; the constants above are informative.

## Policy (non-normative; tuning notes)
Upstream's `Controller` maximises expected tokens/ms: `E[tokens](k) = 1 + sum_{i<k} prod_{j<=i} p_j` using per-position MTP acceptance priors (0.86 each) and match-length bucketed lookup acceptance priors (0.35/0.6/0.8/0.92 or 0.75/0.88/0.93/0.96 in `DraftPolicy`; buckets by match length <6, <12, <24, else), learned online with EMA (α 0.05-0.1), against a measured cost model of window cost vs size (`kShape` = 0,1,1.35,1.7,2.05,2.45,2.85,3.25,3.6 relative to one token), only drafting if the gain exceeds a margin. `K_MAX` and `kMaxT=8`.
Our requirement: a policy interface (`choose(context) -> {source, k}` + `observe(outcome)`) so policies are swappable and testable with a fake cost model; ship upstream's as default.

## Opt-in sampled modes (S06-R020/R021, lower priority)
- **Coupled** (`STRATA_SPEC_COUPLED=1`): the drafter samples with the request's own params and the same random number the verify row will use; seed->text unchanged.
- **Probabilistic/rejection** (`STRATA_SPEC_PROB=1`): drafter samples from its distribution `q`; accept with prob `min(1, p/q)`; on reject sample from `norm(max(0, p-q))`; distribution-exact, text for a seed depends on drafts. Upstream proof: chi-square test with 2M trials per case.
- **Gumbel** coupling (`STRATA_SPEC_GUMBEL=1`) see S05-R010.
Upstream measured none of these as faster; **decision: not implemented in the first milestones; spec'd as extension points only.**

## Test-vector plan
1. Invariance tests (core of this spec): for a fixed model (tiny synthetic first) and several prompts: plain decode vs speculation with (a) perfect oracle drafts, (b) adversarial random drafts, (c) drafts always wrong, (d) variable-length windows, greedy and seeded-sampled — token streams identical.
2. State commit tests: after any accepted-length pattern, recurrent/conv/PLE/KV/indexer state equals sequential processing (state hash comparison, upstream has `STRATA_STATE_HASH` as a precedent).
3. Suffix drafter unit tests (port `suffix_drafter_test.cpp`, `draft_policy_test.cpp`, `controller_test.cpp`: read for cases in Stage B).
4. MTP layer parity vs oracle on recorded (R_i, token) -> draft logits (needs oracle dump support; else acceptance-rate statistical test on a corpus).
5. Policy: with a deterministic fake cost model, choice sequence matches upstream's on recorded traces.

## Open questions
- **O1** Whether bit-identical logits between window sizes are achievable on our CPU/GPU kernels (determines S06-R001 strength; relates to S11).
- **O2** MTP shapes of `h`/`e` combination exactly (read `src/core/mtp.cpp` or `tools/mtp_probe.py`).
- **O3** How batch slots interact (`--batch-mtp`); batching is S09/S12 scope decision (see S12: upstream default is one request at a time).
- **O4** Is MTP available for other MoE families? (Only if the GGUF provides it; S17.)
