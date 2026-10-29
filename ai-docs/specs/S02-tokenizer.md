# S02: Tokenizer (byte-level BPE, `gpt2` model, `qwen35` pre-tokenizer)

Status: **implemented and tested** (crate `strata-tok`, 15/15 requirements covered by `xtask spec-coverage`, CI green). Spec not yet formally reviewed. O2 resolved, O5 partially.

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
- **S02-R001 Construction** from GGUF metadata (`tokenizer.ggml.{model,pre,tokens,token_type,merges,*_token_id}`, `add_bos_token`); `model` must be `gpt2`, else error naming it. `pre` selects a pre-tokenizer from a registry; only `qwen35` is specified now (S17 adds others). Unknown `pre` = error (never a silent default).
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
- **O5** Whether `ignore_merges`, `add_space_prefix`, NFC normalization apply for `gpt2`/`qwen35` in llama.cpp (reference does none; verify against `llama-tokenize`).
