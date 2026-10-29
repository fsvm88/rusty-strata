# S02: Tokenizer (byte-level BPE, `gpt2` model, pre-tokenizers `qwen35`, `qwen2`, `llama-bpe`)

Status: **implemented and tested** (crate `strata-tok`, 15/15 requirements covered by `xtask spec-coverage`, CI green). Spec not yet formally reviewed. O2 resolved, O5 partially.

Registry update (S02-R016..R019): `qwen2` and `llama-bpe` (with llama.cpp's aliases) are implemented and tested; the registry (`crates/strata-tok/src/registry.rs`) is the single list of accepted `pre` names. Real-vocabulary goldens (R019) passed 1704/1704 comparisons; the qwen2/llama-bpe splits are also differential-tested against the llama.cpp patterns (Python `regex`, 1508 strings). Not verified: any real llama-bpe GGUF (none on disk; the llama-bpe ids were checked on the Qwen vocabulary and a synthetic vocabulary, R019); llama.cpp's detokenize cleanup for llama-bpe (O6).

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
- **S02-R007 Special tokens:** CONTROL(3) literals are matched in the raw text only when `parse_special=true`; USER_DEFINED(4) literals are matched **always** (measured: this reproduces llama.cpp). Matching is longest-literal-first on the raw text before pre-tokenization; text between matches is tokenized normally (`<|im_star` stays ordinary text). UNUSED(5) and NORMAL tokens are never matched as literals.
- **S02-R008 `plain` spans:** the encoder accepts byte/char spans of the input that must be treated as plain text even if they spell a special literal (server uses this so a quoted `</think>` in a user message is not the control token; upstream issue #537). A match whose start lies inside a plain span is skipped.
- **S02-R009 No BOS/EOS insertion** by `encode` (templates add them).
- **S02-R010 `token_bytes(id)`:** the raw bytes of a token (inverse byte alphabet); out-of-range id is an error. Special tokens decode to their literal text bytes (what the reference returns, since their strings are made of ordinary characters; `[UNVERIFIED]` for non-ASCII special names).
- **S02-R011 `decode(ids)`** = concatenated token bytes, UTF-8 decoded with replacement of invalid sequences by U+FFFD (Python `errors="replace"` semantics: maximal-subpart replacement; Rust `String::from_utf8_lossy` has the same WHATWG semantics, to be confirmed by test).
- **S02-R012 Round trip:** `decode(encode(s)) == s` for all valid UTF-8 `s` with `parse_special=false` (property test + the boundary corpus below).
- **S02-R013 Incremental detokenizer:** feeding token bytes through an incremental UTF-8 decoder (errors→U+FFFD) emits complete characters, holds a split multi-byte character until complete, reports `pending()` while bytes are held, and the concatenation of all emitted chunks equals `decode(all ids)`. Constant time per token (no re-decode).
- **S02-R015 Hostile metadata:** `Tokenizer::from_gguf` on any change to the tokenizer keys of a valid file (truncation at every byte, seeded damage, hostile array counts) either returns a typed error or a tokenizer whose `encode`, `decode` and `token_bytes` return values or errors. Never a panic. Status: tested in `tests/hostile_gguf.rs` (the parse is the GGUF reader's, S01-R008/R025; this covers the construction and the calls after it).
- **S02-R014 Performance floor:** encode of a 5,000-char single-token-class string must not be quadratic (heap path); reference needed 8K-char CJK run fix (#268).

- **S02-R016 Pre-tokenizer registry** (`crates/strata-tok/src/registry.rs`, `pub fn registry()`): the `tokenizer.ggml.pre` value is looked up in this table; the entry gives the splitter variant, the `ignore_merges` flag, and the regex llama.cpp documents, with its source lines. Only these entries exist; any other name is `TokError::UnknownPre`.

  | canonical (aliases) | splitter | llama.cpp regex (`llama-vocab.cpp`) | other llama.cpp settings used | source lines |
  |---|---|---|---|---|
  | `qwen35` | R004 | `(?:'[sS]\|'[tT]\|'[rR][eE]\|'[vV][eE]\|'[mM]\|'[lL][lL]\|'[dD])\|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+\|\p{N}\| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*\|\s*[\r\n]+\|\s+(?!\S)\|\s+` | `clean_spaces=false` | L392-397, names L2266-2267, clean_spaces L2268; custom splitter `unicode.cpp` L610 |
  | `qwen2` (`deepseek-r1-qwen`, `kormo`, `f2llmv2`) | R017 | as `qwen35` with `[\p{L}]+` for the letter run and `[^\s\p{L}\p{N}]+` for punctuation | `clean_spaces=false` | L383-390, names L2259-2262, clean_spaces L2264 (aliases: same branch, **not tested against a real file or llama.cpp**) [UNVERIFIED]; `unicode.cpp` L474 |
  | `llama-bpe` (`llama3`, `llama-v3`) | R018 | as `qwen2` with `\p{N}{1,3}` for digits | `ignore_merges=true` (L2184); `add_bos=true` (L2185, not applied by `encode`, R009); `clean_spaces` left at its BPE default `true` (L2158), see O6 | L284-291, names L2174-2176 (aliases `llama3`, `llama-v3`: same branch, **not tested against a real file or llama.cpp** [UNVERIFIED]); `unicode.cpp` L333 |

  llama.cpp also maps `falcon3`, `pixtral`, `lfm2`, `deepseek-llm`, `gpt-2` and others to other types or to these with other flags; none of those names is accepted here. The `pre` value written by Qwen3.6 is `qwen35` (verified). That real qwen2-family files write `qwen2` is **[UNVERIFIED]**: no such file is on disk (see S17c U5).

- **S02-R017 `qwen2` pre-tokenizer:** the R004 alternation, except that the letter run is `\p{L}+` (a combining mark is not a letter; it falls in the punctuation alternative `[^\s\p{L}\p{N}]`), digits are a single `\p{N}`, and the contractions are unchanged. Consequence: `a\u0301b` splits as `a` | `\u0301b` under qwen2 and as one piece under qwen35. The code shares one splitter with R004 and R018 (`pretok.rs`, `Variant`). Verified: differential against Python `regex` over the llama.cpp pattern (`tests/pretok_variants.rs`, fixture `testdata/tokenizer/pretok_variants.json`, 1508 strings), hand-checked cases in the same file; a deliberate swap of the mark class makes both fail. Ids: R019.

- **S02-R018 `llama-bpe` pre-tokenizer and `ignore_merges`:** the R017 alternation with `\p{N}{1,3}`: a digit run is cut into groups of up to three from the left (`1234567` gives `123`, `456`, `7`). `ignore_merges` (llama.cpp L633-634): for each pre-token, if its byte-alphabet string is a vocabulary entry, that id is emitted without BPE; otherwise BPE runs as usual. Not applied: `add_bos` (R009). Not implemented: llama.cpp's detokenize cleanup (O6), so text decoded for this pre-tokenizer can differ from llama.cpp's. Verified on the synthetic vocabulary (`tests/pre_synth.rs`): `12` is one id under llama-bpe, two digits under qwen2; `xy` is one id under llama-bpe (`ignore_merges`), two under qwen2.

- **S02-R019 Oracle goldens for R004, R017, R018:** the ids equal llama.cpp's `llama_tokenize(vocab_only, add_special=false, parse_special=flag)` (`tools/oracle/tokenize_batch.c`, the same settings as `llama-tokenize --ids --no-bos`), for both `parse_special` settings. Two fixtures: (a) `testdata/tokenizer/pre_golden.json`: 284 strings (hand-picked and seeded: digits, contractions, CJK, newlines, emoji, mixed and Unicode whitespace, marks, specials) over the real Qwen3.6 vocabulary, one vocabulary-only copy per pre name made from the same GGUF with only `tokenizer.ggml.pre` rewritten (`tools/oracle/gguf_pre_vocab.py`); test `tests/pre_golden.rs`, **gated** on `STRATA_TEST_TOKENIZER_GGUF` (ran: 1704/1704 comparisons matched; prints SKIP otherwise). (b) `testdata/tokenizer/pre_synth.json`: a 260-token synthetic vocabulary built so the pre-split shows in the ids; CI-runnable (`tests/pre_synth.rs`). **Finding:** on the real Qwen vocabulary, qwen2 and llama-bpe give identical ids on all 568 cases, because that vocabulary has no digit merges and no whole-word token that BPE cannot build. The real-vocabulary golden therefore does not discriminate the llama-bpe-only behaviour; only (b) and the split fixture do. Provenance is in each JSON file's `provenance`: llama.cpp source hashes for the two llama-derived files, and vocabulary copy hashes for `pre_golden.json`. `pretok_variants.json` comes from Python `regex`, so it records the regex module version and the pattern source lines instead.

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
- **O4** Other tokenizer families for "any MoE" (SentencePiece/llama-style for Mixtral, tiktoken-style for gpt-oss, DeepSeek's) are S17.
- **O5** Whether `ignore_merges`, `add_space_prefix`, NFC normalization apply for `gpt2`/`qwen35` in llama.cpp. Partly answered: `qwen35` and `qwen2` set no `ignore_merges` (L2266-2267, L2259-2262); `add_space_prefix` is false for every BPE type (L2155); the qwen35 golden (R019) matches llama.cpp on 284 strings. NFC: no normalization step in the registry types [UNVERIFIED beyond those goldens].
- **O6 (open) llama.cpp detokenize cleanup for `llama-bpe`:** `clean_spaces` stays `true` for this type (L2158, not reset at L2184-2185), and llama.cpp applies `clean_up_tokenization` in its detokenize path (`llama-vocab.cpp` L3835). This crate's `decode` returns raw token bytes (R010/R011) and does not implement the cleanup. Text decoded for `llama-bpe` can therefore differ from llama.cpp's detokenized text. Not implemented; the encode side is unaffected. Source reading only [UNVERIFIED end-to-end].
