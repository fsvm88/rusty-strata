# S02: Tokenizer (byte-level BPE, `gpt2` model, pre-tokenizers `qwen35`, `qwen2`, `llama-bpe`; SentencePiece, `llama` model, R025-R045)

Status: **implemented and tested; reviewed**. Crate `strata-tok`; **45/45** requirement ids have tests (4 of them added with the SentencePiece and `clean_spaces` work; the count in the old header, 15/15, was the pre-SPM figure). Open items: O2 resolved (zero differences over all code points), O4's SentencePiece part resolved (R025-R045), O5 partly answered, **O6 resolved** (llama.cpp's `clean_up_tokenization_spaces` passes ported byte-exactly from the extracted upstream block, 571 strings), O1/O3 informational. O7 was decided (the server strips at most one leading space, see the bullet); **O8 decided** (keep: BOS is added even when the template puts no BOS text in the prompt, as llama.cpp's `add_special` does). **O9 resolved** (llama.cpp's unstable special-cache sort decides the winner of overlapping equal-length literals; the libstdc++ sort is ported and checked against the oracle, and the split is now shared by BPE and SPM, F1). No open tokenizer item remains; O7's divergence from llama.cpp's server is deliberate and kept (see O7). Still unverified anywhere: a real `llama-bpe` vocabulary (none on disk) and a real Mixtral template.

Registry update (S02-R016..R019): `qwen2` and `llama-bpe` (with llama.cpp's aliases) are implemented and tested; the registry (`crates/strata-tok/src/registry.rs`) is the single list of accepted `pre` names. Real-vocabulary goldens (R019) passed 1704/1704 comparisons; the qwen2/llama-bpe splits are also differential-tested against the llama.cpp patterns (Python `regex`, 1508 strings). Not verified: any real llama-bpe GGUF (none on disk; the llama-bpe ids were checked on the Qwen vocabulary and a synthetic vocabulary, R019). llama.cpp's detokenize cleanup for llama-bpe (O6) is implemented and byte-exact against the extracted upstream block.

## Purpose
Encode text to token ids and decode ids to bytes/text exactly like the reference, including special-token handling and
incremental (streaming) UTF-8 decoding. Bit-exact: a one-id difference changes the model input.

## Sources studied
- `tools/strata_tokenizer.py` (332 lines): upstream's **reference of record** (its own header says a C++ port was tested against it
  and against llama.cpp via a `tokenize_oracle_check`, 1875 strings; that checker is not in the local checkout, `[UNVERIFIED]` claim).
- llama.cpp `src/llama-vocab.cpp` L392-L400 (`LLAMA_VOCAB_PRE_TYPE_QWEN35` regex), `ggml.h` token types.
- Pack `tokenizer/` dir (`vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, `chat_template.jinja`), and GGUF keys `tokenizer.ggml.*`.
- `serve/server.py` `Detokenizer` (L2253), `StopMatcher` (L2306, belongs to S12), `serve/test_detok.py`.

## Measurements (Swift pack tokenizer)
- 248,320 tokens, all unique; 247,587 merges (`merges.txt` = one `"a b"` pair per line, rank = line index, no trailing newline).
- Token types: 248,044 NORMAL(1); **27 CONTROL(3)** ids 248044..248076 range (e.g. 248044 `<|endoftext|>`, 248045 `<|im_start|>`, 248046 `<|im_end|>`, ..., `<|audio_pad|>`);
  **6 USER_DEFINED(4)**: `<tool_call>`(248058), `</tool_call>`(248059), `<tool_response>`(248066), `</tool_response>`(248067), `<think>`(248068), `</think>`(248069);
  243 UNUSED(5) named `[PAD<id>]` (248077..248319).
- `bos=padding=248044`, `eos=248046`, `add_bos_token=false`. GGUF metadata `tokenizer.ggml.eos_token_id` etc.; `tokenizer.ggml.pre='qwen35'`.

- **Cross-oracle check (`tools/oracle/tokcmp.py`):** upstream's `strata_tokenizer.py` (with `parse_special=True`) and the llama.cpp fork's `llama-tokenize` (built CPU-only, ADR 0005) produced **identical ids on 39/39 test strings** (ASCII, CRLF runs, tabs, CJK, Arabic, Devanagari, Hangul, emoji incl. flags, combining marks, NBSP/zero-width/BOM, control chars, contractions, special/control tokens, near-miss `<|im_star`, 300×`x`). So the reference tokenizer == llama.cpp on that corpus. Not yet covered: all-code-point Unicode differential, random fuzz, very long inputs, `parse_special=false`.

- **Unicode scan (`tools/oracle/uniscan.py`):** all 1,112,064 non-surrogate code points, each as `x<cp>x`, tokenise identically in upstream's Python reference and llama.cpp. **Zero mismatches**, so the `regex` module's L/M/N/\\s classes (used to generate the Rust tables) equal llama.cpp's behaviour for this tokenizer. Corpus `testdata/tokenizer/corpus.json`: 742 cases (371 texts × parse_special on/off, incl. 300 seeded random), 0 disagreements between the two oracles.

## Requirements
- **S02-R001 Construction** from GGUF metadata (`tokenizer.ggml.{model,pre,tokens,token_type,merges,*_token_id}`, `add_bos_token`); `model` must be `gpt2`, else error naming it. `pre` selects a pre-tokenizer from the registry (R016): `qwen35` (R004), `qwen2` (R017), `llama-bpe` (R018) and their listed aliases. Unknown `pre` = typed error naming it and listing the supported names (never a silent default).
- **S02-R002 Validation:** tokens must be unique; each merge is exactly two space-separated tokens, both in the vocabulary; error otherwise (reference raises on all three).
- **S02-R003 Byte alphabet:** GPT-2 `bytes_to_unicode`: bytes 0x21..0x7E, 0xA1..0xAC, 0xAE..0xFF map to the same code point; the other 68 bytes, in increasing byte order, map to U+0100, U+0101, ... Every token string is composed only of those 256 characters (token_bytes errors otherwise).
- **S02-R004 Pre-tokenizer `qwen35`**, applied to each non-special text segment, left to right, first alternative that matches at the current position wins (regex semantics, leftmost, ordered alternation):
  1. `'s|'t|'re|'ve|'m|'ll|'d` (ASCII-case-insensitive, spelled out as classes)
  2. `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`
  3. `\p{N}` (a single code point)
  4. ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
  5. `\s*[\r\n]+`
  6. `\s+(?!\S)` (whitespace run backing off one char before a non-space)
  7. `\s+`
  The `\p{M}` in 2 and 4 is deliberate (differs from `qwen3`); using the wrong pattern round-trips fine and is silently wrong.
  The Rust `regex` crate has no lookahead, so rule 6 needs a hand-written matcher or `fancy-regex`; either way it must be differential-tested against Python `regex`. (design choice goes in S02 review, not decided.)
- **S02-R005 Unicode classes:** `\p{L}`, `\p{M}`, `\p{N}`, `\s` follow the reference's regex engine (Python `regex`) / llama.cpp's own unicode tables. **Unicode-version drift between these implementations is a risk** (O2); the spec fixes behavior by differential test over all code points 0..=0x10FFFF, not by naming a Unicode version.
- **S02-R006 BPE:** for each pre-token piece, map UTF-8 bytes through the byte alphabet, start with one symbol per character, repeatedly merge the adjacent pair with the **lowest rank**, leftmost among equal ranks (strict `<` in the reference scan), until no ranked pair remains. The heap variant (>64 symbols) must give the identical result. Every resulting symbol must be in the vocabulary (else error).
- **S02-R007 Special tokens:** CONTROL(3) literals (and UNKNOWN(2),: llama.cpp's special cache includes UNKNOWN for every vocabulary type, `llama-vocab.cpp:3029`, and the `unknown_pair` golden shows it matches) are matched in the raw text only when `parse_special=true`; USER_DEFINED(4) literals are matched **always** (measured: this reproduces llama.cpp). Matching is llama.cpp's split of the raw text before pre-tokenization, the same for every type (`strata-tok/src/split.rs`, the S02-R029 partition): the literals in llama.cpp's special-cache order (longest first, equal lengths in the order of libstdc++'s `std::sort`, O9), each claiming all its occurrences in the raw text the literals before it left; text between matches is tokenized normally (`<|im_star` stays ordinary text). UNUSED(5) and NORMAL tokens are never matched as literals.
- **S02-R008 `plain` spans:** the encoder accepts byte/char spans of the input that must be treated as plain text even if they spell a special literal (server uses this so a quoted `</think>` in a user message is not the control token; upstream issue #537). A match whose start lies inside a plain span is skipped.
- **S02-R009 No BOS/EOS insertion** by `encode` (templates add them).
- **S02-R010 `token_bytes(id)`:** the raw bytes of a token (inverse byte alphabet); out-of-range id is an error. Special tokens decode to their literal text bytes (what the reference returns, since their strings are made of ordinary characters; `[UNVERIFIED]` for non-ASCII special names).
- **S02-R011 `decode(ids)`** = concatenated token bytes, UTF-8 decoded with replacement of invalid sequences by U+FFFD (Python `errors="replace"` semantics: maximal-subpart replacement; Rust `String::from_utf8_lossy` has the same WHATWG semantics, to be confirmed by test). For a BPE type whose pre-tokenizer keeps llama.cpp's `clean_up_tokenization_spaces` — `llama-bpe` in this registry — the three cleanup passes of S02-O6 run over the assembled bytes first, as in `llama_vocab::impl::tokenizer_decode`; `qwen2` and `qwen35` clear the flag and decode raw bytes.
- **S02-R012 Round trip:** `decode(encode(s)) == s` for all valid UTF-8 `s` with `parse_special=false` (property test + the boundary corpus below), except for the types that run the S02-O6 cleanup: there `decode(encode(s))` is `s` after the three passes (the byte round trip is exact; the cleanup is a text rewrite).
- **S02-R013 Incremental detokenizer:** feeding token bytes through an incremental UTF-8 decoder (errors→U+FFFD) emits complete characters, holds a split multi-byte character until complete, reports `pending()` while bytes are held, and the concatenation of all emitted chunks equals `decode(all ids)`. Constant time per token (no re-decode).
- **S02-R015 Hostile metadata:** `Tokenizer::from_gguf` on any change to the tokenizer keys of a valid file (truncation at every byte, seeded damage, hostile array counts) either returns a typed error or a tokenizer whose `encode`, `decode` and `token_bytes` return values or errors. Never a panic. Status: tested in `tests/hostile_gguf.rs` (the parse is the GGUF reader's, S01-R008/R025; this covers the construction and the calls after it).
- **S02-R014 Performance floor:** encode of a 5,000-char single-token-class string must not be quadratic (heap path); reference needed 8K-char CJK run fix (#268).

- **S02-R016 Pre-tokenizer registry** (`crates/strata-tok/src/registry.rs`, `pub fn registry()`): the `tokenizer.ggml.pre` value is looked up in this table; the entry gives the splitter variant, the `ignore_merges` flag, and the regex llama.cpp documents, with its source lines. Only these entries exist; any other name is `TokError::UnknownPre`.

  | canonical (aliases) | splitter | llama.cpp regex (`llama-vocab.cpp`) | other llama.cpp settings used | source lines |
  |---|---|---|---|---|
  | `qwen35` | R004 | `(?:'[sS]\|'[tT]\|'[rR][eE]\|'[vV][eE]\|'[mM]\|'[lL][lL]\|'[dD])\|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+\|\p{N}\| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*\|\s*[\r\n]+\|\s+(?!\S)\|\s+` | `clean_spaces=false` | L392-397, names L2266-2267, clean_spaces L2268; custom splitter `unicode.cpp` L610 |
  | `qwen2` (`deepseek-r1-qwen`, `kormo`, `f2llmv2`) | R017 | as `qwen35` with `[\p{L}]+` for the letter run and `[^\s\p{L}\p{N}]+` for punctuation | `clean_spaces=false` | L383-390, names L2259-2262, clean_spaces L2264 (aliases: same branch, **not tested against a real file or llama.cpp**) [UNVERIFIED]; `unicode.cpp` L474 |
  | `llama-bpe` (`llama3`, `llama-v3`) | R018 | as `qwen2` with `\p{N}{1,3}` for digits | `ignore_merges=true` (L2184); `add_bos=true` (L2185, not applied by `encode`, R009); `clean_spaces` left at its BPE default `true` (L2158), so `decode` runs the three cleanup passes (O6, resolved) | L284-291, names L2174-2176 (aliases `llama3`, `llama-v3`: same branch, **not tested against a real file or llama.cpp** [UNVERIFIED]); `unicode.cpp` L333 |

  llama.cpp also maps `falcon3`, `pixtral`, `lfm2`, `deepseek-llm`, `gpt-2` and others to other types or to these with other flags; none of those names is accepted here. The `pre` value written by Qwen3.6 is `qwen35` (verified). That real qwen2-family files write `qwen2` is **[UNVERIFIED]**: no such file is on disk (see S17c U5).

- **S02-R017 `qwen2` pre-tokenizer:** the R004 alternation, except that the letter run is `\p{L}+` (a combining mark is not a letter; it falls in the punctuation alternative `[^\s\p{L}\p{N}]`), digits are a single `\p{N}`, and the contractions are unchanged. Consequence: `a\u0301b` splits as `a` | `\u0301b` under qwen2 and as one piece under qwen35. The code shares one splitter with R004 and R018 (`pretok.rs`, `Variant`). Verified: differential against Python `regex` over the llama.cpp pattern (`tests/pretok_variants.rs`, fixture `testdata/tokenizer/pretok_variants.json`, 1508 strings), hand-checked cases in the same file; a deliberate swap of the mark class makes both fail. Ids: R019.

- **S02-R018 `llama-bpe` pre-tokenizer and `ignore_merges`:** the R017 alternation with `\p{N}{1,3}`: a digit run is cut into groups of up to three from the left (`1234567` gives `123`, `456`, `7`). `ignore_merges` (llama.cpp L633-634): for each pre-token, if its byte-alphabet string is a vocabulary entry, that id is emitted without BPE; otherwise BPE runs as usual. Not applied: `add_bos` (R009). The detokenize cleanup is implemented (O6, resolved): `decode` runs llama.cpp's three `clean_spaces` passes for this type. Verified on the synthetic vocabulary (`tests/pre_synth.rs`): `12` is one id under llama-bpe, two digits under qwen2; `xy` is one id under llama-bpe (`ignore_merges`), two under qwen2.

- **S02-R019 Oracle goldens for R004, R017, R018:** the ids equal llama.cpp's `llama_tokenize(vocab_only, add_special=false, parse_special=flag)` (`tools/oracle/tokenize_batch.c`, the same settings as `llama-tokenize --ids --no-bos`), for both `parse_special` settings. Two fixtures: (a) `testdata/tokenizer/pre_golden.json`: 284 strings (hand-picked and seeded: digits, contractions, CJK, newlines, emoji, mixed and Unicode whitespace, marks, specials) over the real Qwen3.6 vocabulary, one vocabulary-only copy per pre name made from the same GGUF with only `tokenizer.ggml.pre` rewritten (`tools/oracle/gguf_pre_vocab.py`); test `tests/pre_golden.rs`, **gated** on `STRATA_TEST_TOKENIZER_GGUF` (ran: 1704/1704 comparisons matched; prints SKIP otherwise). (b) `testdata/tokenizer/pre_synth.json`: a 260-token synthetic vocabulary built so the pre-split shows in the ids; CI-runnable (`tests/pre_synth.rs`). **Finding:** on the real Qwen vocabulary, qwen2 and llama-bpe give identical ids on all 568 cases, because that vocabulary has no digit merges and no whole-word token that BPE cannot build. The real-vocabulary golden therefore does not discriminate the llama-bpe-only behaviour; only (b) and the split fixture do. Provenance is in each JSON file's `provenance`: llama.cpp source hashes for the two llama-derived files, and vocabulary copy hashes for `pre_golden.json`. `pretok_variants.json` comes from Python `regex`, so it records the regex module version and the pattern source lines instead.

- **S02-R020 Special-token metadata** (`crates/strata-tok/src/special.rs`, `SpecialTokens::from_gguf`): reads `tokenizer.ggml.bos_token_id`, `eos_token_id`, `eot_token_id`, `eom_token_id` (each a non-negative integer, `eos` may also be an array), `tokenizer.ggml.eos_token_ids` (an array; **not read by llama.cpp** at the pinned checkout, so this is an extension, `[UNVERIFIED]` on any real file) and `tokenizer.ggml.add_bos_token` (boolean, false when absent). A missing key gives no role (`None`, empty, `false`); there is **no default id** (deviation: llama.cpp keeps its built-in ids for BPE, bos 1 and eos 2, when the key is absent). An id outside the vocabulary is skipped and recorded in `warnings` (deviation: llama.cpp falls back to its default id for that key, `llama-vocab.cpp` "bad special token ... using default id", which may itself be out of range). A value of the wrong type (string, negative number, nested array, an array where one id is named, a non-boolean `add_bos_token`) is `TokError::BadSpecialToken`. `add_bos` and `bos` are recorded only: `encode` never adds them (R009). Status: tested in `tests/special.rs` (synthetic), the Qwen3.6 values in `tests/special_real.rs`.
- **S02-R021 End-of-generation set:** `eog` (ascending) = the ids of `eos`, `eot`, `eom` **plus** every token whose text is in `EOG_TEXTS` (the 22 texts of llama.cpp's `special_eog_ids` list, matched on text whatever the token type), minus two llama.cpp workarounds: `<|end|>` is removed when a return and call marker (or a call and flush marker) are present (o200k_harmony, solar-open); `</s>` is removed when `<|tool_response>` is present (gemma4, paddleocr). **Deliberate deviation:** llama.cpp also adds the FIM pad, repo-name and file-separator tokens (`<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`, found by text) to the EOG set. This crate does not, because on the real Qwen3.6 file those three ids (248063, 248064, 248065) would add stops that the Qwen path never had. The consequence is that a model which emits FIM tokens as turn ends would not stop on them here. The text list is applied to the whole vocabulary, not only to CONTROL tokens, as llama.cpp does. The eot and eom ids are taken only from metadata: llama.cpp's text-based guess for `eot` (the first match in an unordered map) is not used. The EOG set is the only stop input: chat-template text is not read for stop tokens (S10-R009 warns instead).
- **S02-R022 Empty set:** when `eog` is empty, `warnings` says generation stops only at `max_tokens`, and `CpuEngine::open_lazy` logs it at load (`strata::load`). Generation is not refused and no default id is substituted. The same applies to any vocabulary with no metadata end id and no text-list token.
- **S02-R023 Hostile special metadata:** for any mix of value types and out-of-range numbers in the R020 keys, `SpecialTokens::from_gguf` returns `TokError::BadSpecialToken` or a set whose ids are in the vocabulary, sorted and unique. Never a panic. Status: seeded test (600 combinations) in `tests/special.rs`; not run on byte-level damage of a real file.
- **S02-R024 Real-file check (gated):** on the Qwen3.6 IQ2_M file, `eog` = `[248044, 248046]` (`<|endoftext|>`, `<|im_end|>`), `eos` = `[248046]`, `bos` = 248044, no `eot` or `eom`, `add_bos` false, no warnings. These equal the ids the Qwen path hardcoded before this change. Gate: `STRATA_TEST_TOKENIZER_GGUF`, in `tests/special_real.rs` (tokenizer) and `strata-server/tests/special_real.rs` (engine stop set and turn marker). Status: passed on the real file. The FIM tokens listed in R021 were checked in the same file: they are present and are not in `eog`.

## SentencePiece (`llama`) tokenizer: R025..R045 (added)

Scope: the SentencePiece unigram-with-scores tokenizer that llama.cpp selects with `tokenizer.ggml.model = llama` (Mixtral and
the llama-1/2 family). Source: llama.cpp `src/llama-vocab.cpp` in the read-only checkout `third_party/llama.cpp` (the tree
whose digest is in the fixture headers). Line numbers are that file's. This is a separate code path; R001-R019 (BPE) are
unchanged. Each requirement's status line says what has been run.

- **S02-R025 Construction.** `tokenizer.ggml.model = llama` builds the SPM tokenizer (L1972). Inputs:
  `tokenizer.ggml.tokens` (string array, unique, R002), `tokenizer.ggml.scores` (f32 array of the same length, **required**;
  deviation: llama.cpp accepts an absent array and uses 0.0, L2470-2476), `tokenizer.ggml.token_type` (optional; absent means
  every token is NORMAL, L2515-2524). `tokenizer.ggml.merges` and `tokenizer.ggml.pre` are not read (the SPM branch sets the
  pre-type to DEFAULT, L2425-2426). A NaN or infinite score is a typed error (deviation: C++ comparison with NaN has no
  defined result for the queue order). Status: verified. Goldens on the synthetic vocabulary (`spm_synth`), and on llama.cpp's real file (`spm_real`, gated, passes). Score count and NaN errors: `score_count_and_finiteness_are_checked`.
- **S02-R026 `add_space_prefix`.** `tokenizer.ggml.add_space_prefix` (bool) controls the prefix rule of R028. Default **true**
  for SPM (L2427), overridden by the key (L2452). A non-boolean value is a typed error. Status: verified (goldens for both `spm_synth.gguf` and `spm_synth_nopref.gguf`; `no_prefix_space_when_the_flag_is_false`).
- **S02-R027 Whitespace escape.** Before tokenisation every U+0020 of a raw fragment becomes U+2581 (`▁`, bytes E2 96 81).
  No other character changes (tabs, newlines and NBSP stay as they are; L3385-3387, applied at L3457). Status: verified (goldens; the tab, newline and NBSP cases are in the corpus).
- **S02-R028 Prefix space.** A raw fragment gets one leading U+0020, before R027, when `add_space_prefix` is on and the piece
  before the fragment is a special token **or there is no piece before it** (`is_prev_special` starts true, L3435; L3448).
  So `x` is `▁x`, and `<s>x` is `<s>` then `▁x`. The rule applies after every special token. Status: verified (goldens; `prefix_space_follows_a_special_token`). Mutation M3 (prefix only at the start) fails 3 tests.
- **S02-R029 Special literals.** Literals are the texts of tokens of type CONTROL (3) and UNKNOWN (2), matched only when
  `parse_special` is true, and of type USER_DEFINED (4), always (cache L3033-3034; skip L3256). The literals are processed one
  at a time in order of decreasing text length (L3038). For each literal, every raw fragment is split at its non-overlapping
  occurrences, left to right (L3262-3300). So a longer literal beats an overlapping shorter literal that starts earlier: with
  literals `wx` and `xyz` on `wxyz`, the result is `w` `xyz`. The BPE path does the same (finding F1, resolved:
  one split for every type). Equal lengths: llama.cpp sorts with an unstable `std::sort` (L3038); the port reproduces it (O9);
  this crate uses ascending id [UNVERIFIED: no fixture depends on it]. A literal whose first byte lies in a `plain` span is not
  split (R045). Status: verified (goldens; `longer_literal_wins_over_an_earlier_overlapping_one`, `user_defined_matches_without_parse_special_but_control_does_not`). Mutation M4 (shortest first) fails 2 tests. The tie order for equal-length literals is not tested [UNVERIFIED].
- **S02-R030 Symbol merging.** The escaped fragment becomes one symbol per UTF-8 character. A candidate is a pair of adjacent
  symbols whose concatenated text is a vocabulary text of **any** type (`text_to_token`, L4029). So plain text can merge into a
  CONTROL token: `</` + `s>` gives `</s>` even with `parse_special` off. The candidate with the highest score goes first; on
  equal scores the one with the smaller left position goes first (comparator L99-101: `l.score < r.score || (l.score ==
  r.score && l.left > r.left)`). Scores compare with C `==`, so `-0.0` equals `0.0` (not `total_cmp`). A merge replaces the
  pair and adds the two new neighbour pairs as candidates (L203-215, L118-160). A queued candidate is stale when one side has
  merged or the combined size differs, and is skipped (L131-136). The loop ends when no candidate is left. Status: verified (goldens; `equal_scores_merge_leftmost_first`, `negative_zero_equals_zero_in_the_queue_order`, `higher_score_wins_over_position`, `plain_text_forms_a_control_token_by_merging`). Mutations: M1 (rightmost tie) and M2 (total_cmp) each fail the goldens and the tie tests. M6 (size check removed) is an equivalent mutant: the size check cannot fire once the `n == 0` checks are in place (a candidate's right symbol only ever goes to n = 0, and its left symbol only grows by absorbing that same right symbol).
- **S02-R031 Resegmentation and byte fallback.** Walking the final symbols left to right: a symbol whose text is a vocabulary
  text becomes that token. Otherwise each of its bytes `b` becomes the token `<0xBB>` (uppercase hex, any type, L3996-4003). If
  that is absent, the one-byte token whose text is `b`. If that is absent too: `TokError::NoByteFallback(b)` (llama.cpp calls
  `.at()` and throws, L4001-4009; [UNVERIFIED end-to-end]). SPM never emits the UNKNOWN token. The `rev_merge` recursion of
  llama.cpp (L177-200) is not ported: its entries are created only for texts that are vocabulary tokens (L203-215), and
  `resegment` checks the vocabulary before it reaches the recursion, so the branch cannot run. Status: verified for the order of the fallbacks (`a_character_with_no_fallback_is_a_typed_error`: `<0xC3>` missing gives the typed error, a one-byte token stands in for `<0x61>`). The throw in llama.cpp is not exercised by the oracle [UNVERIFIED end-to-end].
- **S02-R032 Empty input.** `encode("")` is `[]`, with and without `parse_special` (no fragment, L3424-3426). Status: verified (`empty_text_has_no_tokens`, and the empty string in the goldens).
- **S02-R033 BOS.** `encode` adds neither BOS nor EOS (R009). `Tokenizer::add_bos_id()` gives the id llama.cpp prepends for
  `add_special = true`: `tokenizer.ggml.bos_token_id` when `tokenizer.ggml.add_bos_token` is true, which is the SPM default
  (L2429, L2636-2640). The golden for `add_special = true` is `[bos]` followed by the `add_special = false` ids. EOS is not
  added: `tokenizer.ggml.add_eos_token` is not read (llama.cpp default false, L2430). Status: verified (goldens for `add_special = 1`: `[bos] + encode`; `encode_adds_no_bos_and_the_bos_id_is_the_metadata_one`). EOS not added: `add_eos_token` is not read.
- **S02-R034 Piece per token (decode).** From `token_to_piece` (L3655-3775): UNDEFINED (0) and UNUSED (5) give empty text;
  NORMAL (1) gives its text with `▁` replaced by a space; UNKNOWN (2), CONTROL (3) and USER_DEFINED (4) give their text
  unchanged; BYTE (6) gives the single byte of `<0xXX>`. A BYTE token whose text is not `<0xXX>` (two hex digits) is
  `TokError::BadByteToken` (deviation: llama.cpp reads it with `strtol`). Status: verified (decode goldens over every token type; `every_token_type_has_its_piece`; `a_byte_token_with_bad_text_is_a_typed_error`). Mutation of the first-token rule (M5) fails 3 tests.
- **S02-R035 Leading space.** When `add_space_prefix` is on, the first token of a decode sequence loses one leading U+0020 byte
  of its piece, if it has one (`remove_space`, L3801; `_try_copy` skips at most one, L3655-3670). Only the first token is
  affected, even when it contributes no text (`remove_space = false` after each token, L3815-3816). The byte token `<0x20>` is
  affected, since its piece is the space byte. Status: verified (`first_space_byte_is_stripped_and_an_unused_first_token_is_not`; decode goldens for `<0x20>` first and for UNUSED first).
- **S02-R036 Decode.** `decode(ids)` is the concatenation of the pieces (R034) with R035, then UTF-8 decoded with U+FFFD
  replacement (R011). `clean_spaces` is **false** for SPM (L2428) and no key sets it, so llama.cpp's
  `clean_up_tokenization` passes (L3835-3901) never run for this type; not applied for SPM. Specials are kept (the oracle call is
  `remove_special = false, unparse_special = true`). Status: verified (decode goldens compared byte for byte through `decode_bytes`, 426 cases). `clean_spaces` does not apply to SPM, as stated.
- **S02-R037 Streaming detokenizer.** The incremental `Detokenizer` (R013) emits each token's piece **without** the R035
  strip, which is llama.cpp's `lstrip = 0` path (`common_token_to_piece`, used by `tools/server/server-context.cpp`). So the
  concatenation of its output is `decode(ids)` with one leading space restored when the first piece began with a space.
  Status: verified (`streaming_output_is_the_decode_without_the_leading_space_rule`).
- **S02-R038 Round trip.** For valid UTF-8 `s` with no special literal in it, `decode(encode(s)) == s`: leading spaces, space
  runs, newlines, byte-fallback characters and combining marks included. If `s` contains special literals, each raw fragment
  after a special token gains one leading space (R028), so the round trip is not exact; the test asserts that normalisation.
  A literal U+2581 decodes as a space, so it does not round-trip. Status: verified (`round_trip_on_the_corpus_without_specials`, the fuzz test, `a_special_is_followed_by_one_extra_space_after_the_round_trip`). The fuzz test excludes `wx` and `xyz` from the exact comparison because they are USER_DEFINED literals without a `<`.
- **S02-R039 Model names.** `tokenizer.ggml.model` must be `gpt2` (R001) or `llama` (SPM). Any other value is
  `TokError::UnsupportedModel`, which names it and lists both (as `UnknownPre` lists its names). Status: verified (`unknown_model_is_a_typed_error_naming_it` in `tests/registry.rs`).
- **S02-R040 Special metadata for SPM.** `SpecialTokens::from_gguf` (R020) applies, with two SPM differences: the absent-key
  default of `add_bos` is **true** for SPM (L2429, L2636) and **false** for BPE (unchanged); llama.cpp's SPM id defaults for
  bos 1 and eos 2 (L1975-1976) are **not** applied, as R020 already says for BPE. Status: verified (`spm_special_metadata_defaults_and_ids`: add_bos true with the key absent, bos 1, eos 2).
- **S02-R041 Oracle goldens (synthetic vocabulary).** `testdata/tokenizer/spm_synth.gguf` (`add_space_prefix` absent) and
  `spm_synth_nopref.gguf` (`add_space_prefix` false) are vocabulary-only GGUFs written by `tools/oracle/gen_spm_synth.py`. The
  vocabulary has every token type, all 256 byte tokens, a `-0.0`/`0.0` tie, equal-score ties, overlapping specials and a `</s>`
  that plain text can form by merging. `testdata/tokenizer/spm_synth.json` holds llama.cpp's answers from
  `tools/oracle/tokenize_batch.c` (`add_special` 0/1, `parse_special` 0/1) for a corpus of strings, and from
  `tools/oracle/detokenize_batch.c` (`remove_special = false`, `unparse_special = true`) for id sequences. `tests/spm_synth.rs`
  compares id for id and byte for byte. Status: verified: `encode_and_decode_match_llama_cpp_on_the_synthetic_vocabulary` compares every golden id for id and every decode byte for byte (532 encode and 426 decode cases in the JSON; the test asserts more than 500 encode checks per file and more than 400 decode cases).
- **S02-R042 Real vocabulary (gated).** llama.cpp ships `models/ggml-vocab-llama-spm.gguf` (vocabulary only) and its
  `.inp` inputs. `tests/spm_real.rs` is gated on `STRATA_TEST_SPM_GGUF` (the file is not committed). It compares the ids for
  the `.inp` strings and the synthetic corpus with `tokenize_batch` on that file. The `.out` file (HF reference) is reported as
  an agreement count, not used as the golden. Status: verified on llama.cpp's `ggml-vocab-llama-spm.gguf` (723,869 bytes), run with `STRATA_TEST_SPM_GGUF`: 112 strings, four comparisons each, all equal. Without the variable the test skips. The `.out` file is not compared (its format is not the llama.cpp ids).
- **S02-R043 Seeded fuzz.** `tests/spm_fuzz.rs` draws strings from fixed seeds, over ASCII with space runs, `\n`, `\t`, `é`,
  CJK, an emoji, combining marks, `▁`, and `< > / s` (which reach specials and the merges into them). Asserts: no panic; encode
  succeeds (all 256 byte tokens present); every id is in the vocabulary; `decode(encode(s)) == s` when `s` has no `<`
  (R038). Invariants only; not compared with llama.cpp. Status: verified (`random_text_never_panics_and_round_trips_without_angle_brackets`, `random_text_with_specials_and_marks_encodes_and_decodes_without_panic`, `long_runs_encode_without_error`; seeded, 3000 strings each).
- **S02-R044 Server end to end.** A `llama` file with experts (Mixtral, S17d) loads through `CpuEngine::open_lazy`. Template
  variables `bos_token` and `eos_token` are the texts of the BOS and EOS tokens when those ids exist, else empty
  (`common/chat.cpp` L811-830, L918). When `add_bos` holds and the rendered prompt starts with the BOS text, the server removes
  that text and prepends the BOS id (`common/chat.cpp` L959-960 with `add_special`; the server tokenizes with `add_special =
  true`, `tools/server/server-context.cpp` L2239, L4299). So a template starting with `{{ bos_token }}` yields exactly one
  BOS. Templates that use neither variable are unaffected. Status: verified at the server boundary (`strata-server/tests/spm_mixtral.rs`: prompt_tokens 3 for BOS + `▁a` + `b`, with the template BOS variable and without it; a template-less file is refused at load). The CLI uses the same `encode_prompt`.
- **S02-R045 `plain` spans (server extension, not llama.cpp).** `encode_with_plain` (R008) applies to SPM with the same meaning:
  a literal whose first byte lies in a `plain` span is not split, and the search goes on after the literal's end, as for BPE.
  Status: verified (`a_literal_inside_a_plain_span_stays_text`).
- **S02-R046 Real llama.cpp vocabularies, BPE (gated).** llama.cpp ships `models/ggml-vocab-llama-bpe.gguf` (the Llama-3
- **S02-R047 `gpt-4o` pre-tokenizer** (added for gpt-oss, S17e; names `gpt-4o`, `llama4`, `kanana2`, `talkie`; `ignore_merges` off, `clean_spaces` off, `llama-vocab.cpp:438-445`, `2337-2342`): the case-aware alternation `[^\r\n\p{L}\p{N}]?U*L+(?:contraction)? | [^\r\n\p{L}\p{N}]?U+L*(?:contraction)? | \p{N}{1,3} | ' ?[^\s\p{L}\p{N}]+[\r\n/]*' | \s*[\r\n]+ | \s+(?!\S) | \s+`, with `U` the letters that are not `a-z` and `L` the letters that are not `A-Z` (written in llama.cpp with lookaheads), implemented by hand in `pretok.rs` (`match_gpt4o`). The pre-token splits equal Python `regex` over the llama.cpp pattern on 1528 cases (`pretok_variants.json`), and the ids equal libllama's over a synthetic vocabulary whose merges make the case split visible (`pre_synth_gpt4o.json`, 43 texts). Not covered: a real gpt-oss vocabulary, and the Harmony chat template.
  vocabulary, vocabulary only) with `<file>.inp` (cases split by a `__ggml_vocab_test__` line) and `<file>.out` (one line of
  ids per case, made by llama.cpp itself with no special parsing and no BOS). `tests/bpe_llama_real.rs` is gated on
  `STRATA_TEST_LLAMA_BPE_GGUF` (the file is not committed; without the variable it skips) and compares our ids to the `.out` lines.
  Status: verified on the upstream checkout's files: `ggml-vocab-llama-bpe.gguf` 47 of 47 cases equal; the same test
  on `ggml-vocab-qwen2.gguf` (47/47) and `ggml-vocab-qwen35.gguf` (51/51) also equal (pre-tokenizers `qwen2`, `qwen35`); a golden with one line altered fails
  (1 of 47), so the comparison is not vacuous. `gpt-2` and `deepseek-llm` vocabularies are refused (no such pre-tokenizer
  is shipped). The cases are llama.cpp's short test strings (47), not a corpus: the claim is those cases, not every input.

**Deviations and not implemented (SPM):** no `clean_spaces` (R036); no per-token LSTRIP/RSTRIP attributes and no name-based
attribute fixups (L3088-3115 match names such as phi-3 and jina, not the llama family) [UNVERIFIED that no llama-family name
triggers them]; no `add_eos_token`; no `unknown_token_id` (SPM never emits UNKNOWN); absent `scores` is an error (R025); no
BOS/EOS id defaults (R040); a missing byte token with no single-byte token is an error (R031), where llama.cpp throws.

**Findings:** F1 (resolved): the BPE scan and the SPM partition differed on overlapping literals (the scan was leftmost,
llama.cpp's split is per literal in cache order). The BPE path now uses the R029 partition, so both types match llama.cpp on
overlapping literals, byte for byte (`tests/overlap_literals.rs`, goldens from `tools/oracle/gen_overlap_literal.py`, BPE and SPM).
The old scan would have failed the `pair_ba` cases. F2: llama.cpp's streaming path does not strip the leading space
(R037); the server keeps llama.cpp's behaviour (O7).

## Test-vector plan
1. Python reference (`strata_tokenizer.py`, run read-only) over the corpus in its `--check` list plus a larger corpus (code, multilingual, emoji, combining marks, `\r\n` runs, NBSP, U+2028/2029, C0 controls, 5k-char runs, special-literal edge cases, near-miss literals) -> `(text, parse_special, plain, expected ids)` JSON with the reference commit and pack sha256.
2. Independent cross-check against llama.cpp's tokenizer (build `llama-tokenize` from `third_party/llama.cpp` in scratch, feed same corpus, `--no-bos`) to confirm reference == llama.cpp, and record disagreements as spec findings, not silently accepted.
3. Unicode-class differential: for every code point, classify with Python `regex` (`\p{L}`,`\p{M}`,`\p{N}`,`\s`) -> table; compare with the Rust implementation.
4. Detokenizer: port `serve/test_detok.py` cases (random id streams, split multi-byte), equivalence to full decode.
5. Fuzz: random UTF-8 and random bytes-as-text, round trip.

## Open questions
- **O1** Pre-tokenizer implementation choice in Rust (hand-coded vs fancy-regex) and its Unicode tables source (crate `unicode-*` vs generated from Python `regex`/llama.cpp tables). Decide in review after measuring O2.
- **O2 (resolved for llama.cpp)** zero differences over all code points (see Measurements). Whether the model's *training* tokenizer (HF `tokenizers`) differs from both is out of scope.
- **Implementation decisions:** hand-written pre-tokenizer (no regex crate), Unicode range tables generated from the reference engine (`tools/gen_unicode_tables.py`), id-based merge table `(left,right)->(rank,merged)`, heap BPE for all lengths with (rank, position) ordering, flat token-text arena.
- **O3** `tokenizer.json`/`pre_pattern` shipped in the pack vs the pattern hard-coded per `pre` name: spec says registry by `pre` name, pack's `pre_pattern` is informational. Confirm no pack overrides it.
- **O4 (SentencePiece part resolved, R025-R045)** Other tokenizer families for "any MoE" (tiktoken-style for gpt-oss, DeepSeek's) remain open; the llama/SentencePiece family is implemented (R025-R045, the Mixtral path). Other tokenizer families for "any MoE" (SentencePiece/llama-style for Mixtral, tiktoken-style for gpt-oss, DeepSeek's) are S17.
- **O5** Whether `ignore_merges`, `add_space_prefix`, NFC normalization apply for `gpt2`/`qwen35` in llama.cpp. Partly answered: `qwen35` and `qwen2` set no `ignore_merges` (L2266-2267, L2259-2262); `add_space_prefix` is false for every BPE type (L2155); the qwen35 golden (R019) matches llama.cpp on 284 strings. NFC: no normalization step in the registry types [UNVERIFIED beyond those goldens].
- **O6 (resolved) llama.cpp detokenize cleanup for `llama-bpe`:** `clean_spaces` stays `true` for this type (L2158, not reset at L2184-2185) and is cleared for `qwen2` (L2264) and `qwen35` (L2268); llama.cpp runs three cleanup passes over the decoded bytes (L3835-3901). `Tokenizer::decode` / `decode_bytes` now run the same three passes for a type whose flag is set (`Tokenizer::clean_spaces`), and only for those. The port is byte-exact against the llama.cpp block itself: `tools/oracle/clean_spaces.c` is the `if (clean_spaces)` block copied verbatim and compiled standalone, `tools/oracle/gen_clean_spaces.py` ran it over 571 strings (curated edge cases, a systematic matrix of space+punctuation and space+apostrophe+letter, and 400 seeded random strings) and `tests/clean_spaces.rs` reproduces every output through `encode`+`decode` on a `llama-bpe` tokenizer, plus a `qwen2` control that must not change. Honest limits: no real `llama-bpe` GGUF is on this machine (the vocabulary is the 256 byte tokens), and the oracle is the extracted block, not a running `llama-tokenize` binary; the streaming `Detokenizer` does **not** apply the passes, matching llama.cpp's server, whose per-token `token_to_piece` path has no `clean_spaces` stage either (S02-O7) [UNVERIFIED end-to-end against a running server].
- **O7 (resolved: strip one) streaming leading space.** llama.cpp's server streams pieces with `lstrip = 0` (`common_token_to_piece`), so a generated first SentencePiece token keeps its `▁` as a space (R037). `decode` (the whole-sequence path) strips it (R035). The server streams with the detokenizer, so a streamed reply to a Mixtral-type model starts with a space. Verified on a real Mixtral reply and **decided**: the server now strips one, see the decision below.
  **Decision:** the server strips **at most one** leading space from a reply's first content piece
  (`strata-server::reply::ReplyStart`), in the streaming and the non-streaming body alike, so `strata serve` and
  `strata generate` print what `decode` of the same ids would and no reply starts with whitespace. This is a
  deliberate divergence from llama.cpp's *server* (`lstrip = 0`); the raw ids are unchanged and `decode`/`Detokenizer`
  keep their documented behaviour (R035/R037). Measured on the real Mixtral-8x7B Q2_K file: `stream: false` and
  `stream: true` both return `"Hello can be shortened to"` (deltas `Hello`, ` can`, …). The rule is unconditional
  because the artifact is in the `▁` piece, not in `add_space_prefix` (Mixtral's GGUF sets that to false and still
  starts a reply with a space). Evidence: 5 unit tests in `crates/strata-server/src/reply.rs`; the mock engine cannot
  test it, because `ThinkSplitter` consumes the whitespace after `</s>` before the reply boundary is reached.
- **O8 (decided: keep as is) BOS when the template has no BOS text.** Evidence: llama.cpp's `add_special = 1` goldens for SPM (`testdata/tokenizer/spm_synth.json`, S02-R041, compared in `tests/spm_synth.rs`), and the server test `a_template_without_the_bos_variable_still_gets_one_bos` (`strata-server/tests/spm_mixtral.rs`). The rest of this bullet is the original analysis. R044 follows llama.cpp: `add_special = true` always adds BOS for SPM (`add_bos_token` defaults to true). A template that puts no BOS text in the prompt therefore still gets one BOS id. Whether every target template expects that is not checked; no real Mixtral template is on disk.
  **Measured on a real file:** Mixtral-8x7B Q2_K has `add_bos_token = 1` and a template whose first line is
  `{{- bos_token }}`; the prompt ids are `[1, 733, 16289, …]` — exactly one BOS. `encode_prompt` strips the BOS *text* the
  template rendered and prepends the BOS *id*, so the double-BOS case does not arise. The remaining case is a template that
  emits no BOS text at all: the GGUF key still adds one, which is what llama.cpp does (`add_special = true`). **Recommended
  decision: keep as is** — no real model here shows it harming, and an override can be added if one ever does.
- **O9 (resolved: ported and verified) equal-length literal order.** The first version of this note said the order was unobservable. That was wrong: two equal-length literals that overlap at different offsets (`PQRST`, `STUVW` in `PQRSTUVW`) give different ids depending on which comes first in the cache, and llama.cpp's order for 17 or more specials is the unstable sort's, not the id order (the oracle shows it: with 30 fillers `STUVW` wins the overlap in both id orders). The fix ports libstdc++'s `std::sort` step for step (`strata-tok/src/stdsort.rs`: introsort, median of three, heap fallback, final insertion) and checks it against the GNU `std::sort` permutation on 173 cases (the parity claim holds against libstdc++ builds only: a llama.cpp built with MSVC's or libc++'s sort may break ties differently, upstream's Windows builds included, and that is not checked here) (`testdata/tokenizer/std_sort.json`, `tools/oracle/std_sort_order.cpp`, including structured inputs that reach the heap fallback). The overlap goldens (BPE and SPM, 3 to 64 fillers) match llama.cpp; with a stable sort instead, 24 of 168 checks differ. Duplicate texts are refused at load by llama.cpp (`GGML_ASSERT`, `llama-vocab.cpp:2539`, `tools/oracle/gen_dup_literal.py`) and by us (`DuplicateToken`). The earlier note follows, for the record: llama.cpp sorts the special cache by text length with an unstable `std::sort` (`llama-vocab.cpp:3038`), so equal-length literals are ordered by the sort, not the source. Two *different* literals of equal length cannot both match at one position, so the order matters only for two tokens with the same text. llama.cpp refuses that at load: `GGML_ASSERT(id_to_token.size == token_to_id.size)` (`llama-vocab.cpp:2539`). Reproduced with the built oracle (`tools/oracle/gen_dup_literal.py`): 20 distinct specials load and tokenize (rc 0); the same with a repeated `<dup>` aborts. This crate refuses duplicate texts too (`DuplicateToken`, `tests/bpe.rs::validation_errors`). Verified.
