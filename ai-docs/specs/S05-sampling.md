# S05: Sampling

Status: **implemented and tested; reviewed** (`strata-engine::sampler`, 12/12 requirements covered as then; R010 Gumbel mode is wired into the CPU engine: flag, env, config and serve/launch, see R010). Fixtures are generated from a host-C transcription of the CUDA reference (testdata/sampler/PROVENANCE.md), so they validate our reading of the spec, not the GPU kernel. Open: O1 (tie rule) resolved: total order = value desc, index asc, NaN/-inf never selected, missing slots read as (-inf, id 0); O2 (NaN handling) defined: a fully masked row returns one-hot token 0 and a non-finite temperature falls back to the top candidate, not checked against upstream.

## Purpose
Pick the next token from logits exactly like upstream's sampler chain, with reproducible seeded sampling, and define the
request-level sampling parameters and their defaults/validation (shared with S12).

## Sources studied
`include/strata/kernels/sampler.hpp`, `src/kernels/cuda/sampler.cu` L1-L150 and L482-L552 (`sampled_tail_warp`; the split/one-block variants are optimisations that "pick the same token, bit for bit" per the file header), `serve/server.py` `sampling_keys` L903-L965 + config parsing L5225-L5320, `src/program/generate.cpp` L9539-L9560 (per-request setup).
Not read: the split top-k path beyond the kernels read for S06-R020/R021 (`src/kernels/cuda/sampler.cu` L845-1110: `coupled_merge_kernel`, `spec_draft_merge_kernel`, `spec_verify_merge_kernel`), `sampler_parity.cpp` (1383 lines; the best source of test vectors, mine in Stage B).

## Parameters (engine spelling) and defaults
| param | default (engine) | range / semantics |
| --- | --- | --- |
| `temperature` | 0 = greedy when absent | `<= 0` greedy (argmax, ties -> lowest index). The server forwards it only when `> 0`. |
| `top_k` | 20 (`SamplerParams`) | integer; sampled path keeps at most **64** candidates: `0` (off) or `>64` => 64; server clamps `1..64` |
| `top_p` | 0.95 (struct) but server forwards only `< 1.0` | `1.0` disables |
| `min_p` | 0 | `0 < min_p <= 1` forwarded, 0 disables |
| `penalty_repeat` | 1.0 | `!= 1` enables |
| `penalty_freq`, `penalty_present` | 0 | `!= 0` enables |
| `penalty_last_n` | 0 in struct; **64 when any penalty is on and none given** | window = last N tokens of history |
| `seed` | random (steady-clock ticks) when absent/0 | positive int; reproducible |
| `min_keep` | 1 | top_p keeps at least this many |
Model GGUF sampling defaults (`general.sampling.{top_k=20, top_p=0.95, temp=1.0}`) exist in the pack; whether the *server* applies them when a client sends none is S12/S13 (config `sampling{}` section: "a plain client gets configured sampling instead of greedy").

## Algorithm (requirements)
Order is normative (it is "the whole content" of upstream's file, issue #53): **penalties -> top_k -> top_p -> min_p -> temperature -> pick**, one penalties stage, temperature after truncation.
- **S05-R001 Greedy:** if `greedy` (temperature <= 0): result = argmax of (penalised) logits, **lowest index wins ties**. Penalties apply before argmax if enabled.
- **S05-R002 Penalties:** for each candidate token `v` with `count = occurrences of v in the last penalty_last_n history tokens` (ids outside `[0,n_vocab)` ignored; history slots `-1` ignored): if `count > 0`: `logit = logit <= 0 ? logit*repeat : logit/repeat`; then `logit -= count*freq + (count>0 ? 1 : 0)*present`. (Presence is boolean, not the count. Repeat multiplies non-positive logits and divides positive ones.) Applied to f32 logits.
- **S05-R003 top_k:** candidates = the `k` highest penalised logits, descending by logit, ties by lowest index `[UNVERIFIED: one-block variant takes block-argmax rounds, lowest index first on ties]`; `k = clamp(top_k, 1, 64)` after the 0/>64 rule.
- **S05-R004 top_p** (only if `top_p < 1.0`): softmax over the k candidates in f64 (`exp(l - max)`, sum in index order, normalise), cumulative sum in descending order; cut at the first index where `cum >= top_p`, keep `cut = i+1` entries; `cut = max(cut, min_keep)` (capped at k).
- **S05-R005 min_p** (only if `min_p > 0`), on top_p survivors: `thresh = l[0] + ln(min_p)` in **f32** (`logf`); keep the longest prefix with `l[i] >= thresh` (stop at the first failure).
- **S05-R006 temperature:** `inv_t = 1/temperature` (f32); scaled logits `l*inv_t` in f32; f64 softmax over the kept prefix: `ex[i] = exp(f64(l_i*inv_t) - f64(max))`, `sum` in index order, `ex[i] /= sum`.
- **S05-R007 draw:** `u = philox_uniform(seed, counter + t)` where `t` is the row index within the call and `counter` the absolute draw index of row 0 (**the stream is a function of (seed, token position), not of draw history**); cumulative sum of `ex` in order; first `i` with `(f64)u < cum` is picked; if none (rounding), the **last kept** candidate. Result id = candidate id.
- **S05-R008 Philox4x32-10:** counter = `(c0=lo32(counter), c1=hi32(counter), c2=lo32(seed), c3=hi32(seed))`, 10 rounds with multipliers `0x9E3779B9` applied to c0 and `0xBB67AE85` to c2: `hi0=mulhi(0x9E3779B9,c0), lo0=mul, hi1=mulhi(0xBB67AE85,c2), lo1=mul; (c0,c1,c2,c3) = (hi1^c1^k0, lo1, hi0^c3^k1, lo0)` with round key `k0 = round index i`, `k1 = 0` (**non-standard key schedule: key is the round counter, not bumped by Weyl constants; replicate exactly**). Output `u = (c0 >> 8) * 2^-24` (f32 in [0,1)).
- **S05-R009 Counter advance:** token at absolute sequence position `p` (or draw index) uses `counter = p`-style indexing: a verify window's row `t` draws at `pos0 + t` (generate.cpp L11154 comment), so speculation does not change the stream: a seeded run yields the same tokens with or without speculation **only if accepted drafts are exact-match; rejection-sampling modes (S06) are different**. Decode loop advances `counter` by the number of tokens emitted `[UNVERIFIED: exact start value is 0 per request per req_sp.counter=0]`.
- **S05-R010 Gumbel mode** (`STRATA_SPEC_GUMBEL=1`, off by default): pick = argmax over the kept candidates i of `ex[i] / E_i`, where `ex[i]` is the normalised temperature softmax (S05-R006) and `E_i = gumbel_exp(seed, counter + t, id_i)` = `-ln u` with `u` from a splitmix64-style hash of `(seed, counter, token id)` (the hash is `gumbel_exp` in `strata-engine::sampler`, transcribed from upstream `src/kernels/sampler_parity.cpp` `host_gumbel_exp`). Ties keep the first candidate in selection order; greedy decoding ignores the flag.
  *Status: **implemented and wired for the CPU engine.** `SamplerParams::gumbel` (default false). Config `sampling.gumbel` (bool, default false, `[sampling]`); env `STRATA_SPEC_GUMBEL` (`1` or `0`, registered in `strata_config::env::REGISTRY`); `serve --gumbel` and `launch --gumbel` (forwarded to the child serve, shown in the launch plan). Precedence: flag > env > config. `CpuEngine::with_gumbel` sets the flag on every request; greedy decoding ignores it. Tests: sampler golden values, determinism and a 20000-draw frequency check against softmax (sampler tests); config parse, true/false/garbage rejected, env `1`/`0` only (`strata-config/tests/config.rs`); server-level determinism for one seed, greedy unchanged, and the flag reaching the draw on the synthetic fixture (`strata-server/tests/gumbel.rs`). Golden values come from a g++ build of the upstream transcription, not from the GPU kernel, and the GPU kernel's output is not compared (no GPU parity test; there is no GPU backend). **Update:** the S06 coupled/probabilistic use of Gumbel is implemented (S06-R020/R021, see S06): a coupled MTP draft draws with the verifier's own Gumbel noise (same `(seed, counter, token id)`), covered by the coupled whole-window acceptance test with `gumbel: true`; the probabilistic rule's residual keeps its own `u_resid` inverse-CDF by design (upstream's `spec_verify_merge_kernel` does the same), and its acceptance uniforms are independent of the Gumbel switch.*
- **S05-R011 Validation (server side, 400 on violation):** `top_p` in `(0,1]`, `top_k` integer `1..64`, `seed` positive int, `min_p` in `[0,1]`, `presence/frequency_penalty >= 0` (config); request-level `temperature >= 0`.
- **S05-R012 Determinism:** same (logits bits, params, seed, counter) => same token on any backend; this requires the f64 softmax and fixed accumulation order as above. Logits themselves differ across backends within S11 tolerance, so cross-backend token identity is **not** promised, only per-backend reproducibility and *given identical logits* identity (unit-testable).
- **S05-R013 The candidate selection skips chunks that cannot enter.** With neutral penalties the top-k selection of S05-R003 walks the row in chunks of 256 values; once `k` candidates are held, a chunk whose largest value is not above the `k`-th candidate's value is skipped. Exact: every id of the chunk is above every held id, so an equal value loses the tie and a smaller one cannot enter; NaN is skipped by the chunk maximum as by the selection. Same candidates bit for bit as the one-value-at-a-time loop (unit test `the_candidates_are_the_one_at_a_time_selection_bit_for_bit`: vocabularies 1-248,320, ties, NaN/+-inf/+-0, all masked, rising and falling rows, k 1-64, with and without penalties). Timing probe `sampler_time_on_a_qwen4_vocabulary` (248,320 values, release, one run): temperature 1 / top-k 20 / top-p 0.95 (the Qwen4 GGUF defaults) 419 -> 78 us a token, top-k 0 (64 candidates) 435 -> 122 us; the same tokens (checksums unchanged). Penalised rows keep the full walk.

## Not supported upstream (so out of scope): logprobs / top_logprobs (grep finds only empty `logprobs=[]` in `responses.py`), DRY, XTC, typical_p, top_n_sigma, mirostat, grammar-constrained sampling in the engine (structured output is done server-side, S12), logit_bias `[UNVERIFIED]`, `n>1`.
Opportunity (Rust improvement, optional): add logprobs and logit_bias as *additive* features later, with spec'd defaults off.

## Test-vector plan
1. Port `sampler_parity.cpp` cases: distribution-level checks against an independent f64 reference of the chain for random logits (n_vocab small and 248320), every stage on/off combination, edge cases (k=1, k>64, top_p tiny -> min_keep, min_p=1, all-equal logits ties, penalties with ids outside vocab, history shorter than window, NaN/Inf logits: O2).
2. Philox known-answer vectors: compute with a C reference built from the 20 lines above; assert (seed, counter) -> u bits for 100 pairs incl. 0, 2^32 boundaries, u64 max.
3. Seeded determinism: fixed logits stream + seed -> fixed token list; the same with the window/`penalty_rows` helper.
4. `penalty_rows` helper (from `sampler.hpp`): row t = last h tokens of (tail ++ window[0..=t]), most recent last, -1 front padding.

## Open questions
- **O1** Exact tie rule inside top-k selection and between equal cumulative thresholds (read split kernels or `sampler_parity`).
- **O2** NaN handling. **Defined (not checked against upstream):** a NaN or `-inf` logit never enters the kept candidate list (O1's total order). A row whose every logit is masked (all NaN/`-inf`) returns the one-hot token 0 instead of an empty draw; a non-finite `1 / temperature` or a scaled logit that overflows falls back to a one-hot on the top candidate. Tests in `strata-engine/tests/sampler.rs`.
- **O3** What the upstream server does when a request carries `n`, `logit_bias`, `logprobs` (ignored? 400?). Part of S12.
- **O4** Whether top_k default on the wire is 20 when the client sends none and temperature > 0 (struct default is 20, server clamps).

## Hardening

- The overflow fallback (O2) also catches all-negative candidates whose scaled logits become `-inf`: `-inf - -inf` used to produce NaN probabilities and the inverse-CDF draw then returned the last candidate instead of the top one. The `-inf` padding slots of a short vocabulary are still expected and are excluded from the check (`strata-engine/tests/sampler.rs`, negative logits at `temperature = 1e-38`).
