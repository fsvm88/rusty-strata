# S05: Sampling

Status: **implemented and tested.** `strata_engine::sampler` (re-export of `strata_reference::sampler`). Fixtures are generated from a host-C transcription of upstream's CUDA sampler (`testdata/sampler/PROVENANCE.md`), so they validate our reading of the spec, not a GPU kernel.

## Purpose
Pick the next token from logits like upstream's sampler chain, with reproducible seeded sampling, and define the
request-level sampling parameters and their defaults/validation (shared with S12).

## Sources
`include/strata/kernels/sampler.hpp`, `src/kernels/cuda/sampler.cu` (`sampled_tail_warp`), `serve/server.py` `sampling_keys` and config parsing, `src/program/generate.cpp` (per-request setup).

## Parameters (engine spelling) and defaults
| param | default (engine) | range / semantics |
| --- | --- | --- |
| `temperature` | 0 = greedy when absent | `<= 0` greedy (argmax, ties -> lowest index) |
| `top_k` | 20 (`SamplerParams`) | integer; the sampled path keeps at most **64** candidates: `0` (off) or `>64` => 64 |
| `top_p` | 0.95 | `1.0` disables |
| `min_p` | 0 | `0 < min_p <= 1`; 0 disables |
| `penalty_repeat` | 1.0 | `!= 1` enables |
| `penalty_freq`, `penalty_present` | 0 | `!= 0` enables |
| `penalty_last_n` | 0 in the struct; **64 when any penalty is on and none given** | window = last N tokens of history |
| `seed` | random when absent | positive int (0 is a 400); reproducible |
| `min_keep` | 1 | top_p keeps at least this many |

A model file's `general.sampling.*` recommendations are applied by the server (S13-R009).

## Algorithm (requirements)
Order is normative: **penalties -> top_k -> top_p -> min_p -> temperature -> pick**, one penalties stage, temperature after truncation. The total order of candidates is value descending, index ascending; NaN and `-inf` are never selected and missing slots read as `(-inf, id 0)`.
- **S05-R001 Greedy:** if `greedy` (temperature <= 0): result = argmax of (penalised) logits, **lowest index wins ties**. Penalties apply before argmax if enabled.
- **S05-R002 Penalties:** for each candidate token `v` with `count = occurrences of v in the last penalty_last_n history tokens` (ids outside `[0,n_vocab)` ignored; history slots `-1` ignored): if `count > 0`: `logit = logit <= 0 ? logit*repeat : logit/repeat`; then `logit -= count*freq + (count>0 ? 1 : 0)*present`. (Presence is boolean, not the count. Repeat multiplies non-positive logits and divides positive ones.) Applied to f32 logits.
- **S05-R003 top_k:** candidates = the `k` highest penalised logits, descending by logit, ties by lowest index; `k = clamp(top_k, 1, 64)` after the 0/>64 rule.
- **S05-R004 top_p** (only if `top_p < 1.0`): softmax over the k candidates in f64 (`exp(l - max)`, sum in index order, normalise), cumulative sum in descending order; cut at the first index where `cum >= top_p`, keep `cut = i+1` entries; `cut = max(cut, min_keep)` (capped at k).
- **S05-R005 min_p** (only if `min_p > 0`), on top_p survivors: `thresh = l[0] + ln(min_p)` in **f32** (`logf`); keep the longest prefix with `l[i] >= thresh` (stop at the first failure).
- **S05-R006 temperature:** `inv_t = 1/temperature` (f32); scaled logits `l*inv_t` in f32; f64 softmax over the kept prefix: `ex[i] = exp(f64(l_i*inv_t) - f64(max))`, `sum` in index order, `ex[i] /= sum`.
- **S05-R007 draw:** `u = philox_uniform(seed, counter + t)` where `t` is the row index within the call and `counter` the absolute draw index of row 0 (**the stream is a function of (seed, token position), not of draw history**); cumulative sum of `ex` in order; first `i` with `(f64)u < cum` is picked; if none (rounding), the **last kept** candidate. Result id = candidate id.
- **S05-R008 Philox4x32-10:** counter = `(c0=lo32(counter), c1=hi32(counter), c2=lo32(seed), c3=hi32(seed))`, 10 rounds with multipliers `0x9E3779B9` applied to c0 and `0xBB67AE85` to c2: `hi0=mulhi(0x9E3779B9,c0), lo0=mul, hi1=mulhi(0xBB67AE85,c2), lo1=mul; (c0,c1,c2,c3) = (hi1^c1^k0, lo1, hi0^c3^k1, lo0)` with round key `k0 = round index i`, `k1 = 0` (**non-standard key schedule: key is the round counter, not bumped by Weyl constants; replicate exactly**). Output `u = (c0 >> 8) * 2^-24` (f32 in [0,1)).
- **S05-R009 Counter advance:** the token at sequence position `p` draws with `counter = p`-style indexing: a verify window's row `t` draws at `pos0 + t`, so speculation does not change the stream: a seeded run yields the same tokens with or without speculation when accepted drafts are exact-match (rejection-sampling modes, S06, differ). The decode loop advances `counter` by the number of tokens emitted.
- **S05-R010 Gumbel mode** (off by default): pick = argmax over the kept candidates i of `ex[i] / E_i`, where `ex[i]` is the normalised temperature softmax (S05-R006) and `E_i = gumbel_exp(seed, counter + t, id_i)` = `-ln u` with `u` from a splitmix64-style hash of `(seed, counter, token id)` (`gumbel_exp` in the sampler, transcribed from upstream `src/kernels/sampler_parity.cpp` `host_gumbel_exp`). Ties keep the first candidate in selection order; greedy decoding ignores the flag.
  Config `sampling.gumbel` (default false), env `STRATA_SPEC_GUMBEL` (`1` or `0`), `serve --gumbel` and `launch --gumbel`; precedence flag > env > config. The CPU and Vulkan engines take it. Tests: golden values, determinism and a 20000-draw frequency check (sampler tests); config and env parsing (`strata-config/tests/config.rs`); server determinism (`strata-server/tests/gumbel.rs`). Golden values come from a g++ build of the upstream transcription; no upstream GPU output is compared. A coupled MTP draft draws with the verifier's own noise (S06-R020).
- **S05-R011 Validation (server side, 400 on violation):** `top_p` in `(0,1]`, `top_k` integer `1..64`, `seed` positive int, `min_p` in `[0,1]`, `presence/frequency_penalty >= 0` (config); request-level `temperature >= 0`.
- **S05-R012 Determinism:** same (logits bits, params, seed, counter) => same token on any backend; this requires the f64 softmax and fixed accumulation order as above. Logits themselves differ across backends within S11 tolerance, so cross-backend token identity is **not** promised, only per-backend reproducibility and identity *given identical logits*.
- **S05-R013 The candidate selection skips chunks that cannot enter.** With neutral penalties the top-k selection of S05-R003 walks the row in chunks of 256 values; once `k` candidates are held, a chunk whose largest value is not above the `k`-th candidate's value is skipped. Exact: every id of the chunk is above every held id, so an equal value loses the tie and a smaller one cannot enter; NaN is skipped by the chunk maximum as by the selection. Same candidates bit for bit as the one-value-at-a-time loop (unit test `the_candidates_are_the_one_at_a_time_selection_bit_for_bit`: vocabularies 1-248,320, ties, NaN/±inf/±0, all masked, k 1-64, with and without penalties). `sampler_time_on_a_qwen4_vocabulary` (248,320 values, release, one run): temperature 1 / top-k 20 / top-p 0.95 419 -> 78 us a token, top-k 0 435 -> 122 us. Penalised rows keep the full walk.
- **S05-R014 Device top-K candidates for plain decoding.** With neutral penalties every sampler path reads only the row's first `K` candidates in the selection order of S05-R003 (`K` = 1 for greedy, else `top_k` when `0 < top_k < 64`, else 64) and the vocabulary size. `sampler::top_k_for(params)` gives that `K` (`None` with penalties) and `sampler::sample_token_top` picks from the list exactly as `sample_token` picks from the full row. A decoder may offer `Decoder::feed_top(token, K)`: the logits stay on the device and only candidates come back. `speculate::decode` uses it only for plain decoding (`max_draft == 0`) and calls `Decoder::sync_last` on every successful exit, before the session save reads the row. The Vulkan `qwen4exp` engine implements it (kernel `topk::topk`, rust-gpu): every slice of 2,048 values returns its own top `K` (bisection over integer keys made from the f32 bits, so subnormals and NaN order as on the CPU) and the host merges the slices; NaN and `-inf` are never candidates, `-0.0` ties `0.0`, and the first non-finite id fails the request as the full-row check would. While a row is pending the sequence's `last` is empty. Other engines keep the full row (the default `feed_top` is `None`). `STRATA_DEVICE_TOPK=0` keeps the full row. Tests: `sampler` `the_candidate_list_samples_the_token_the_full_row_does`; `decode_top`; `strata-vulkan` `tests/topk.rs`; `device_seq` `the_candidate_steps_give_the_same_tokens_and_save_the_last_row`; `strata-server` `tests/vulkan_qwen4.rs`. Measured 2026-12-31 (Qwen4-35B-A3B UD-Q5_K_XL, 8k context, int8 KV, fixed 6 GiB expert cache, three alternated server runs per setting): identical replies, decode 72.3 tok/s with the full row and 74.4 with candidates (mean of per-run medians of 6 x 256 tokens).

## Edge cases
A row whose every logit is masked (all NaN/`-inf`) returns the one-hot token 0. A non-finite `1 / temperature`, or a scaled logit that overflows, falls back to a one-hot on the top candidate (including all-negative candidates whose scaled logits become `-inf`). Not checked against upstream. Tests: `strata-engine/tests/sampler.rs`.

## Not built
logprobs / top_logprobs (responses carry an empty list), DRY, XTC, typical_p, top_n_sigma, mirostat, engine-side grammar-constrained sampling (structured output is server-side, S12), logit_bias, `n > 1`.
