//! The tokenizer: construction (S02-R001/R002, R025-R026), BPE (R006), SentencePiece (R029-R031, see `spm.rs`), specials
//! (R007/R008), decode (R010-R013, R034-R037).

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use strata_gguf::{GgufSet, Value};

use crate::alphabet::{byte_to_char, char_to_byte};
use crate::error::{Result, TokError};
use crate::pretok::{self, Variant};
use crate::{gemma4, registry, split, spm, stdsort};

const NONE: u32 = u32::MAX;
pub(crate) const TYPE_UNDEFINED: i32 = 0;
pub(crate) const TYPE_NORMAL: i32 = 1;
pub(crate) const TYPE_UNKNOWN: i32 = 2;
pub(crate) const TYPE_CONTROL: i32 = 3;
pub(crate) const TYPE_USER_DEFINED: i32 = 4;
pub(crate) const TYPE_UNUSED: i32 = 5;
pub(crate) const TYPE_BYTE: i32 = 6;

const K_MODEL: &str = "tokenizer.ggml.model";
const K_TOKENS: &str = "tokenizer.ggml.tokens";
const K_MERGES: &str = "tokenizer.ggml.merges";
const K_TYPES: &str = "tokenizer.ggml.token_type";
const K_PRE: &str = "tokenizer.ggml.pre";
const K_SCORES: &str = "tokenizer.ggml.scores";
const K_PREFIX: &str = "tokenizer.ggml.add_space_prefix";
const K_BOS: &str = "tokenizer.ggml.bos_token_id";
const K_EOS: &str = "tokenizer.ggml.eos_token_id";
const K_ADD_BOS: &str = "tokenizer.ggml.add_bos_token";

/// The byte of a text `<0xHH>` piece: exactly two ASCII hex digits (either case, no sign). Shared by the BPE, SPM
/// and Gemma 4 arms so the three cannot disagree (`u8::from_str_radix` alone accepts a leading `+`).
pub(crate) fn byte_piece(text: &str) -> Option<u8> {
    let h = text.strip_prefix("<0x")?.strip_suffix('>')?;
    if h.len() != 2 || !h.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(h, 16).ok()
}

/// The model-specific part of a tokenizer.
enum Kind {
    /// Byte-level BPE (`gpt2`, S02-R001..R019).
    Bpe(Bpe),
    /// SentencePiece unigram-with-scores (`llama`, S02-R025..R045).
    Spm(spm::Spm),
    /// Gemma 4's BPE over raw characters (`gemma4`, S02-R052).
    Gemma4(Box<gemma4::G4>),
}

/// Byte-level BPE data (S02-R003, R006, R016..R018).
struct Bpe {
    /// Splitter variant of the pre-tokenizer named in the GGUF.
    variant: Variant,
    /// llama.cpp `ignore_merges` for this pre-tokenizer (S02-R018).
    ignore_merges: bool,
    /// llama.cpp `clean_up_tokenization_spaces` for this pre-tokenizer (S02-O6): the detokenizer runs the cleanup
    /// passes of [`crate::clean`].
    clean_spaces: bool,
    /// id of the single-character token for each byte (`NONE` if absent)
    byte_ids: [u32; 256],
    /// (left id, right id) -> (rank, merged id or `NONE`)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// raw bytes of each token (concatenated), `NONE` offset when the token has non-alphabet characters
    bytes: Vec<u8>,
    byte_offsets: Vec<u32>,
    byte_ok: Vec<bool>,
}

/// The vocabulary parts shared by both models.
struct Vocab {
    /// All token strings, concatenated; `offsets[i]..offsets[i+1]` is token `i`'s text.
    text: String,
    offsets: Vec<u32>,
    /// token text -> id
    ids: HashMap<Box<str>, u32>,
    /// ggml token type per id (S02-R034, R037 for SPM); NORMAL when the GGUF has no `token_type` array.
    types: Vec<i32>,
    /// literals matched even without `parse_special` (USER_DEFINED), longest first
    always: Vec<(Box<str>, u32)>,
    /// all special literals (see [`Tokenizer::literals`]), longest first
    all_special: Vec<(Box<str>, u32)>,
}

/// A tokenizer for `gpt2` (BPE) or `llama` (SentencePiece) vocabularies.
pub struct Tokenizer {
    kind: Kind,
    vocab: Vocab,
    /// `tokenizer.ggml.bos_token_id` when it is inside the vocabulary (S02-R033).
    bos: Option<u32>,
    /// `tokenizer.ggml.eos_token_id` when it is inside the vocabulary.
    eos: Option<u32>,
    /// `tokenizer.ggml.add_bos_token` after its default (true for SPM, false for BPE; S02-R033, R040).
    add_bos: bool,
}

impl Tokenizer {
    /// Builds a byte-level BPE tokenizer from its parts (the GGUF `tokenizer.ggml.*` arrays).
    ///
    /// `merges` are `"left right"` strings in rank order; `token_types` are ggml token types (3 = CONTROL, 4 = USER_DEFINED).
    ///
    /// # Errors
    /// Duplicate tokens, malformed merges, unknown `pre` (see [`crate::SUPPORTED_PRE`]).
    pub fn new(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Option<Vec<i32>>,
        pre: &str,
    ) -> Result<Self> {
        let spec = registry::lookup(pre).ok_or_else(|| TokError::UnknownPre(pre.to_owned()))?;
        // a present token-type array shorter than the tokens is damaged in llama.cpp too (`n_toktypes < n_tokens`)
        let types = padded_types(&tokens, token_types, true)?;
        // UNKNOWN literals join the special cache as in llama.cpp, for every vocabulary type (S02-R007, S02-O9)
        let vocab = build_vocab(
            &tokens,
            types,
            &[TYPE_UNKNOWN, TYPE_CONTROL, TYPE_USER_DEFINED],
        )?;
        let mut byte_ids = [NONE; 256];
        for b in 0..=255u8 {
            let mut buf = [0u8; 4];
            if let Some(&id) = vocab.ids.get(&*byte_to_char(b).encode_utf8(&mut buf)) {
                byte_ids[usize::from(b)] = id;
            }
        }
        let mut table = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            let bad = |reason| TokError::BadMerge {
                index: i,
                merge: m.clone(),
                reason,
            };
            let mut parts = m.split(' ');
            let (Some(l), Some(r), None) = (parts.next(), parts.next(), parts.next()) else {
                return Err(bad("not a pair"));
            };
            let (Some(&li), Some(&ri)) = (vocab.ids.get(l), vocab.ids.get(r)) else {
                return Err(bad("names a token outside the vocabulary"));
            };
            let merged = vocab
                .ids
                .get(format!("{l}{r}").as_str())
                .copied()
                .unwrap_or(NONE);
            table.entry((li, ri)).or_insert((i as u32, merged)); // first occurrence = lowest rank
        }
        let mut bytes = Vec::new();
        let mut byte_offsets = Vec::with_capacity(tokens.len() + 1);
        let mut byte_ok = Vec::with_capacity(tokens.len());
        for t in &tokens {
            byte_offsets.push(u32::try_from(bytes.len()).map_err(|_| TokError::TooLarge)?);
            let start = bytes.len();
            let ok = t
                .chars()
                .all(|c| char_to_byte(c).map(|b| bytes.push(b)).is_some());
            if !ok {
                bytes.truncate(start);
            }
            byte_ok.push(ok);
        }
        byte_offsets.push(u32::try_from(bytes.len()).map_err(|_| TokError::TooLarge)?);
        Ok(Self {
            kind: Kind::Bpe(Bpe {
                variant: spec.variant,
                ignore_merges: spec.ignore_merges,
                clean_spaces: spec.clean_spaces,
                byte_ids,
                merges: table,
                bytes,
                byte_offsets,
                byte_ok,
            }),
            vocab,
            bos: None,
            eos: None,
            add_bos: false,
        })
    }

    /// Builds a SentencePiece (`llama`) tokenizer from its parts (S02-R025): token strings, one score per token (finite),
    /// optional ggml token types, and the `add_space_prefix` flag (S02-R026).
    ///
    /// The BOS/EOS ids and `add_bos` are set by [`Self::from_gguf`] (none here, `add_bos` false).
    ///
    /// # Errors
    /// Duplicate tokens, a score array of the wrong length, a score that is not finite, a token-type array shorter than
    /// the vocabulary.
    pub fn new_spm(
        tokens: Vec<String>,
        scores: Vec<f32>,
        token_types: Option<Vec<i32>>,
        add_space_prefix: bool,
    ) -> Result<Self> {
        if scores.len() != tokens.len() {
            return Err(TokError::BadKey {
                key: K_SCORES,
                reason: "one score per token is required",
            });
        }
        if let Some(i) = scores.iter().position(|s| !s.is_finite()) {
            return Err(TokError::NonFiniteScore(i));
        }
        let types = padded_types(&tokens, token_types, true)?;
        let vocab = build_vocab(
            &tokens,
            types,
            &[TYPE_UNKNOWN, TYPE_CONTROL, TYPE_USER_DEFINED],
        )?;
        let byte_ids = spm::byte_fallback_ids(|s| vocab.ids.get(s).copied());
        Ok(Self {
            kind: Kind::Spm(spm::Spm {
                scores,
                add_space_prefix,
                byte_ids,
            }),
            vocab,
            bos: None,
            eos: None,
            add_bos: false,
        })
    }

    /// Builds a Gemma 4 tokenizer (`gemma4`, S02-R052) from its token strings, `"left right"` merges and token types.
    ///
    /// # Errors
    /// Duplicate tokens, a malformed merge.
    pub fn new_gemma4(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Option<Vec<i32>>,
    ) -> Result<Self> {
        // as for BPE: llama.cpp refuses a present array shorter than the tokens
        let types = padded_types(&tokens, token_types, true)?;
        let vocab = build_vocab(
            &tokens,
            types,
            &[TYPE_UNKNOWN, TYPE_CONTROL, TYPE_USER_DEFINED],
        )?;
        let g4 = gemma4::G4::new(&merges, |s| vocab.ids.get(s).copied())?;
        Ok(Self {
            kind: Kind::Gemma4(Box::new(g4)),
            vocab,
            bos: None,
            eos: None,
            add_bos: true,
        })
    }

    /// Builds the tokenizer from a model's GGUF metadata (S02-R001, R025, R039).
    ///
    /// `tokenizer.ggml.model` selects the model: `gpt2` (BPE, which needs `tokenizer.ggml.pre` and `merges`) or `llama`
    /// (SentencePiece, which needs `scores`). `add_bos_token` defaults to true for SPM and false for BPE (S02-R033).
    ///
    /// # Errors
    /// Missing or malformed keys, an unsupported model, an unknown `pre`, and the validation errors of the constructors.
    pub fn from_gguf(set: &GgufSet) -> Result<Self> {
        let model = set.get_str(K_MODEL).ok_or(TokError::MissingKey(K_MODEL))?;
        let strings = |key: &'static str| -> Result<Vec<String>> {
            match set.get(key) {
                Some(Value::Array(a)) => a
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .ok_or(TokError::MissingKey(key))
                    })
                    .collect(),
                _ => Err(TokError::MissingKey(key)),
            }
        };
        let tokens = strings(K_TOKENS)?;
        let types = match set.get(K_TYPES) {
            Some(Value::Array(a)) => Some(
                a.iter()
                    .map(|v| {
                        // llama.cpp maps any type outside 0..=6 to UNDEFINED (including -1) instead of failing
                        v.as_i64()
                            .map(|x| if (0..=6).contains(&x) { x as i32 } else { 0 })
                            .ok_or(TokError::MissingKey(K_TYPES))
                    })
                    .collect::<Result<Vec<_>>>()?,
            ),
            _ => None,
        };
        let spm = match model {
            "gpt2" => {
                let merges = strings(K_MERGES)?;
                let pre = set.get_str(K_PRE).ok_or(TokError::MissingKey(K_PRE))?;
                Self::new(tokens, merges, types, pre)?
            }
            "gemma4" => {
                let merges = strings(K_MERGES)?;
                Self::new_gemma4(tokens, merges, types)?
            }
            "llama" => {
                let mut scores = match set.get(K_SCORES) {
                    Some(Value::Array(a)) => a
                        .iter()
                        .map(|v| match v {
                            Value::F32(f) => Ok(*f),
                            // llama.cpp reads the scores with `get_key`, which casts INT32 (and UINT32) scores;
                            // converters that store whole scores produce such files
                            Value::I32(i) => Ok(*i as f32),
                            Value::U32(u) => Ok(*u as f32),
                            _ => Err(TokError::BadKey {
                                key: K_SCORES,
                                reason: "expected one number per token",
                            }),
                        })
                        .collect::<Result<Vec<f32>>>()?,
                    _ => return Err(TokError::MissingKey(K_SCORES)),
                };
                // llama.cpp requires at least one score per token and ignores extras; a shorter array is refused
                if scores.len() < tokens.len() {
                    return Err(TokError::BadKey {
                        key: K_SCORES,
                        reason: "one score per token is required",
                    });
                }
                scores.truncate(tokens.len());
                let add_space_prefix = match set.get(K_PREFIX) {
                    None => true,
                    Some(Value::Bool(b)) => *b,
                    Some(_) => {
                        return Err(TokError::BadKey {
                            key: K_PREFIX,
                            reason: "expected a boolean",
                        });
                    }
                };
                Self::new_spm(tokens, scores, types, add_space_prefix)?
            }
            other => return Err(TokError::UnsupportedModel(other.to_owned())),
        };
        let mut t = spm;
        let n = t.vocab_size() as u64;
        let id_in_vocab = |key: &str| -> Option<u32> {
            set.get(key)
                .and_then(Value::as_u64)
                .filter(|&x| x < n)
                .map(|x| x as u32)
        };
        t.bos = id_in_vocab(K_BOS);
        t.eos = id_in_vocab(K_EOS);
        // A non-boolean value keeps the default here; `SpecialTokens::from_gguf` reports it (S02-R020). The default
        // follows llama.cpp: SentencePiece adds BOS, each BPE pre-tokenizer has its own default (`llama-bpe` adds it,
        // `llama-vocab.cpp:2185`), and Gemma 4 forces it on even when the file says off (PR 21500).
        let default_add_bos = match model {
            "gemma4" | "llama" => true,
            "gpt2" => set
                .get_str(K_PRE)
                .and_then(crate::registry::lookup)
                .is_some_and(|s| s.add_bos),
            _ => false,
        };
        t.add_bos = match set.get(K_ADD_BOS) {
            _ if model == "gemma4" => true,
            Some(Value::Bool(b)) => *b,
            _ => default_add_bos,
        };
        Ok(t)
    }

    /// Number of tokens.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab.offsets.len() - 1
    }

    /// Whether this is the SentencePiece (`llama`) tokenizer (S02-R025).
    #[must_use]
    pub fn is_sentencepiece(&self) -> bool {
        matches!(self.kind, Kind::Spm(_))
    }

    /// The BOS id that [`crate::Tokenizer::encode`] callers prepend for `add_special` (S02-R033): present when the
    /// metadata sets a BOS id and `add_bos_token` holds. `encode` itself never adds it.
    #[must_use]
    pub fn add_bos_id(&self) -> Option<u32> {
        if self.add_bos { self.bos } else { None }
    }

    /// The BOS id from `tokenizer.ggml.bos_token_id`, when it is inside the vocabulary.
    #[must_use]
    pub fn bos_id(&self) -> Option<u32> {
        self.bos
    }

    /// The EOS id from `tokenizer.ggml.eos_token_id`, when it is inside the vocabulary.
    #[must_use]
    pub fn eos_id(&self) -> Option<u32> {
        self.eos
    }

    /// The text of a token exactly as the GGUF stores it (no decoding). `None` outside the vocabulary.
    #[must_use]
    pub fn token_text(&self, id: u32) -> Option<&str> {
        ((id as usize) < self.vocab_size()).then(|| self.token_str(id))
    }

    pub(crate) fn token_str(&self, id: u32) -> &str {
        let v = &self.vocab;
        &v.text[v.offsets[id as usize] as usize..v.offsets[id as usize + 1] as usize]
    }

    pub(crate) fn token_type(&self, id: u32) -> i32 {
        self.vocab.types[id as usize]
    }

    /// The literals to match in raw text (S02-R007, R029): all specials when `parse_special`, else USER_DEFINED only.
    pub(crate) fn literals(&self, parse_special: bool) -> &[(Box<str>, u32)] {
        if parse_special {
            &self.vocab.all_special
        } else {
            &self.vocab.always
        }
    }

    pub(crate) fn sentencepiece(&self) -> Option<&spm::Spm> {
        match &self.kind {
            Kind::Spm(s) => Some(s),
            Kind::Bpe(_) | Kind::Gemma4(_) => None,
        }
    }

    /// Whether [`Self::decode`] runs llama.cpp's detokenizer cleanup passes (S02-O6): true for a BPE type whose
    /// pre-tokenizer keeps `clean_up_tokenization_spaces`. Gemma 4 is a BPE type with the default `true` (its branch
    /// sets `escape_whitespaces` but never clears the cleanup, `llama-vocab.cpp:2110-2158`).
    #[must_use]
    pub fn clean_spaces(&self) -> bool {
        match &self.kind {
            Kind::Bpe(b) => b.clean_spaces,
            Kind::Gemma4(_) => true,
            Kind::Spm(_) => false,
        }
    }

    /// BPE of one pre-token piece.
    fn bpe(&self, b: &Bpe, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut syms: Vec<u32> = piece.bytes().map(|x| b.byte_ids[usize::from(x)]).collect();
        let n = syms.len();
        if n == 0 {
            return Ok(());
        }
        let n32 = u32::try_from(n).map_err(|_| TokError::TooLarge)?;
        let mut next: Vec<u32> = (1..=n32).collect();
        let mut prev: Vec<u32> = (0..n32).map(|i| i.wrapping_sub(1)).collect();
        next[n - 1] = NONE;
        let mut alive = vec![true; n];
        // Each live symbol is a contiguous run of the piece starting at its own index; a merge to an id the vocabulary
        // lacks keeps the run so the final symbol can be emitted as its byte tokens (llama.cpp's fallback).
        let mut lens = vec![1usize; n];
        // (rank, position, left, right): lowest rank first, leftmost among equal ranks
        let mut heap: BinaryHeap<Reverse<(u32, u32, u32, u32)>> = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, i: usize, j: u32, syms: &[u32]| {
            if j != NONE {
                let (l, r) = (syms[i], syms[j as usize]);
                if l != NONE
                    && r != NONE
                    && let Some(&(rank, _)) = b.merges.get(&(l, r))
                {
                    heap.push(Reverse((rank, i as u32, l, r)));
                }
            }
        };
        for (i, &nx) in next.iter().enumerate() {
            push(&mut heap, i, nx, &syms);
        }
        while let Some(Reverse((_, i, l, r))) = heap.pop() {
            let i = i as usize;
            let j = next[i];
            if !alive[i] || j == NONE || syms[i] != l || syms[j as usize] != r {
                continue; // stale entry: one of the symbols has merged since it was pushed
            }
            // `NONE` means the concatenation is not a token: llama.cpp merges by rank anyway and decomposes the final
            // symbol into byte tokens below, so the merge must not abort the encode here.
            syms[i] = b.merges[&(l, r)].1;
            lens[i] += lens[j as usize];
            alive[j as usize] = false;
            let k = next[j as usize];
            next[i] = k;
            if k != NONE {
                prev[k as usize] = i as u32;
            }
            push(&mut heap, i, next[i], &syms);
            let p = prev[i];
            if p != NONE && alive[p as usize] {
                push(&mut heap, p as usize, i as u32, &syms);
            }
        }
        let mut i = 0usize;
        while i != NONE as usize && i < n {
            if !alive[i] {
                i += 1;
                continue;
            }
            if syms[i] == NONE {
                // the final symbol is not a vocabulary entry: one byte token per byte, as llama.cpp's BPE arm does
                for &byte in &piece.as_bytes()[i..i + lens[i]] {
                    let id = b.byte_ids[usize::from(byte)];
                    if id == NONE {
                        // llama.cpp would silently drop this byte; an incomplete byte alphabet is a broken vocabulary,
                        // and dropping text is worse than naming it
                        return Err(TokError::NotInVocab(format!(
                            "byte 0x{byte:02x} of a merged symbol is missing from the vocabulary"
                        )));
                    }
                    out.push(id);
                }
            } else {
                out.push(syms[i]);
            }
            let nx = next[i];
            if nx == NONE {
                break;
            }
            i = nx as usize;
        }
        Ok(())
    }

    /// The id of a pre-token whose byte-alphabet string is itself a vocabulary entry (llama.cpp `ignore_merges`).
    fn whole_piece_id(&self, piece: &str) -> Option<u32> {
        let mapped: String = piece.bytes().map(byte_to_char).collect();
        self.vocab.ids.get(mapped.as_str()).copied()
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let b = match &self.kind {
            Kind::Bpe(b) => b,
            Kind::Gemma4(g) => {
                g.encode(text, &|s| self.vocab.ids.get(s).copied(), out);
                return Ok(());
            }
            Kind::Spm(_) => {
                return Err(TokError::UnsupportedModel(
                    "SentencePiece has its own encoder".into(),
                ));
            }
        };
        for piece in pretok::split(b.variant, text) {
            if b.ignore_merges
                && let Some(id) = self.whole_piece_id(piece)
            {
                out.push(id);
                continue;
            }
            self.bpe(b, piece, out)?;
        }
        Ok(())
    }

    /// Tokenises `text`. `parse_special` enables CONTROL literals (and UNKNOWN ones for SPM); USER_DEFINED literals always
    /// match. No BOS/EOS is added (see [`Self::add_bos_id`]).
    ///
    /// # Errors
    /// [`TokError::NotInVocab`] only when a byte of a merged symbol has no byte token (a broken vocabulary; llama.cpp
    /// silently drops it); a merge whose concatenation is not itself a token falls back to the byte tokens, as in
    /// llama.cpp. For SPM, [`TokError::NoByteFallback`] when a character has no byte token.
    pub fn encode(&self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        self.encode_with_plain(text, parse_special, &[])
    }

    /// Like [`Self::encode`], but literals that start inside any byte span `[a, b)` of `plain` stay ordinary text.
    ///
    /// # Errors
    /// As [`Self::encode`].
    pub fn encode_with_plain(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
    ) -> Result<Vec<u32>> {
        match &self.kind {
            Kind::Spm(s) => spm::encode(self, s, text, parse_special, plain),
            Kind::Bpe(_) | Kind::Gemma4(_) => self.encode_bpe(text, parse_special, plain),
        }
    }

    fn encode_bpe(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
    ) -> Result<Vec<u32>> {
        let lits = self.literals(parse_special);
        let mut out = Vec::new();
        if lits.is_empty() {
            self.encode_plain(text, &mut out)?;
            return Ok(out);
        }
        // llama.cpp's split, the same for every type (S02-O9): the literals in cache order, each claiming its occurrences
        // in the raw fragments left by the ones before it; each raw fragment is pre-tokenised on its own
        for f in split::partition(text, lits, plain) {
            match f {
                split::Frag::Raw(s, e) => self.encode_plain(&text[s..e], &mut out)?,
                split::Frag::Tok(id) => out.push(id),
            }
        }
        Ok(out)
    }

    /// The piece of one token, as llama.cpp's `token_to_piece` gives it, without any leading-space rule (S02-R034, R037).
    /// For BPE, the raw bytes of the token.
    ///
    /// # Errors
    /// [`TokError::BadId`], [`TokError::NotByteToken`] (BPE), or [`TokError::BadByteToken`] (SPM).
    pub fn token_bytes(&self, id: u32) -> Result<Cow<'_, [u8]>> {
        let i = id as usize;
        if i >= self.vocab_size() {
            return Err(TokError::BadId(id));
        }
        match &self.kind {
            Kind::Spm(_) => spm::piece(self, id),
            Kind::Gemma4(_) => Ok(Cow::Owned(gemma4::piece(
                self.token_str(id),
                self.token_type(id),
            ))),
            Kind::Bpe(b) => {
                // llama.cpp's BPE piece (llama-vocab.cpp:3711-3733): a special (or unsupported) token is its raw text,
                // a BYTE token is the one byte its `<0xXX>` text names, and a NORMAL token is byte-decoded.
                if matches!(
                    self.vocab.types[i],
                    TYPE_CONTROL | TYPE_UNKNOWN | TYPE_USER_DEFINED
                ) {
                    return Ok(Cow::Borrowed(self.token_str(id).as_bytes()));
                }
                // llama.cpp's BPE arm has no case for these: an UNUSED (or UNDEFINED) token decodes to nothing, not
                // to its placeholder text (the SPM arm already does this)
                if matches!(self.vocab.types[i], TYPE_UNUSED | TYPE_UNDEFINED) {
                    return Ok(Cow::Borrowed(&[]));
                }
                if self.vocab.types[i] == TYPE_BYTE {
                    let byte = byte_piece(self.token_str(id)).ok_or(TokError::NotByteToken(id))?;
                    return Ok(Cow::Owned(vec![byte]));
                }
                if !b.byte_ok[i] {
                    return Err(TokError::NotByteToken(id));
                }
                Ok(Cow::Borrowed(
                    &b.bytes[b.byte_offsets[i] as usize..b.byte_offsets[i + 1] as usize],
                ))
            }
        }
    }

    /// Decodes ids to text (invalid UTF-8 becomes U+FFFD). For SPM the first token loses one leading space when
    /// `add_space_prefix` is on (S02-R035).
    ///
    /// # Errors
    /// As [`Self::token_bytes`].
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(ids)?).into_owned())
    }

    /// The bytes of [`Self::decode`] before UTF-8 replacement (the form llama.cpp's `llama_detokenize` returns).
    ///
    /// For a tokenizer whose type keeps llama.cpp's `clean_up_tokenization_spaces` (`llama-bpe`, see
    /// [`Self::clean_spaces`]) the three cleanup passes run over the assembled bytes, as they do in
    /// `llama_vocab::impl::tokenizer_decode` (S02-O6).
    ///
    /// # Errors
    /// As [`Self::token_bytes`].
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let strip = self.sentencepiece().is_some_and(|s| s.add_space_prefix);
        let mut raw = Vec::new();
        for (k, &id) in ids.iter().enumerate() {
            let piece = self.token_bytes(id)?;
            let piece: &[u8] = &piece;
            if k == 0 && strip {
                raw.extend_from_slice(piece.strip_prefix(b" ").unwrap_or(piece));
            } else {
                raw.extend_from_slice(piece);
            }
        }
        if self.clean_spaces() {
            crate::clean::clean_spaces(&mut raw);
        }
        Ok(raw)
    }

    /// A streaming decoder that holds back incomplete multi-byte characters.
    #[must_use]
    pub fn detokenizer(&self) -> Detokenizer {
        Detokenizer {
            pending: Vec::new(),
        }
    }

    /// Texts of all special-token literals (CONTROL and USER_DEFINED, plus UNKNOWN for SPM), longest first.
    #[must_use]
    pub fn special_literals(&self) -> Vec<String> {
        self.vocab
            .all_special
            .iter()
            .map(|(l, _)| l.to_string())
            .collect()
    }

    /// Looks a token up by its exact text.
    #[must_use]
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.vocab.ids.get(text).copied()
    }

    /// Whether `id` is a special token: CONTROL or USER_DEFINED (S02-R007; UNKNOWN too for SPM). False for ids outside
    /// the vocabulary.
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        self.vocab.all_special.iter().any(|(_, i)| *i == id)
    }
}

/// Incremental UTF-8 decoder over token bytes (S02-R013): emits complete characters, holds a split character.
///
/// For SPM the leading space of the first token is not removed here (S02-R037), so the concatenation of the output is
/// `decode` without that one rule.
#[derive(Debug, Default)]
pub struct Detokenizer {
    pending: Vec<u8>,
}

impl Detokenizer {
    /// Feeds one token; returns the text that became complete.
    ///
    /// # Errors
    /// As [`Tokenizer::token_bytes`].
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> Result<String> {
        self.pending.extend_from_slice(&tok.token_bytes(id)?);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return Ok(out);
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    // the prefix is valid UTF-8, so the lossy conversion is exact
                    out.push_str(&String::from_utf8_lossy(
                        self.pending.get(..good).unwrap_or_default(),
                    ));
                    match e.error_len() {
                        Some(n) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..good + n);
                        }
                        None => {
                            self.pending.drain(..good); // incomplete tail: keep for the next token
                            return Ok(out);
                        }
                    }
                }
            }
        }
    }

    /// Whether the start of a multi-byte character is being held.
    #[must_use]
    pub fn pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Ends the stream: a held incomplete character becomes one U+FFFD.
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            String::new()
        } else {
            self.pending.clear();
            "\u{FFFD}".to_owned()
        }
    }
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut d = f.debug_struct("Tokenizer");
        d.field("vocab_size", &self.vocab_size());
        match &self.kind {
            Kind::Bpe(b) => d.field("merges", &b.merges.len()),
            Kind::Spm(_) => d.field("model", &"llama"),
            Kind::Gemma4(_) => d.field("model", &"gemma4"),
        };
        d.finish()
    }
}

/// The token types, one per token: the given array (which must not be shorter than the vocabulary for SPM), padded with
/// NORMAL for BPE as before.
fn padded_types(tokens: &[String], types: Option<Vec<i32>>, strict: bool) -> Result<Vec<i32>> {
    match types {
        None => Ok(vec![TYPE_NORMAL; tokens.len()]),
        Some(mut t) => {
            if t.len() < tokens.len() {
                if strict {
                    return Err(TokError::BadKey {
                        key: K_TYPES,
                        reason: "shorter than the token array",
                    });
                }
                t.resize(tokens.len(), TYPE_NORMAL);
            }
            t.truncate(tokens.len());
            Ok(t)
        }
    }
}

/// Texts llama.cpp marks USER_DEFINED after load (its gpt-oss harmony workaround, `llama-vocab.cpp:2920-2929`).
const HARMONY_TEXTS: [&str; 4] = ["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"];

/// Builds the shared vocabulary: text arena, id map, the special literals (types in `specials`, USER_DEFINED also in
/// `always`), longest first.
///
/// The token types are first rewritten the way llama.cpp does after loading a file (`llama-vocab.cpp:2883-2937`): a
/// token whose text is an end-of-generation literal becomes CONTROL (so it is skipped without `parse_special`, and it
/// is no longer in the always-matched USER_DEFINED set), and the harmony literals become USER_DEFINED (so they are
/// matched even without `parse_special`).
fn build_vocab(tokens: &[String], mut types: Vec<i32>, specials: &[i32]) -> Result<Vocab> {
    // the harmony/gemma4 workarounds below look at these five markers (`llama-vocab.cpp:2960-3020`)
    let (mut has_return, mut has_call, mut has_flush) = (false, false, false);
    let (mut end_id, mut tool_response, mut s_id) = (None, false, None);
    for (i, t) in tokens.iter().enumerate() {
        if crate::special::EOG_TEXTS.contains(&t.as_str()) {
            types[i] = TYPE_CONTROL;
            match t.as_str() {
                "<|return|>" => has_return = true,
                "<|call|>" | "<|calls|>" => has_call = true,
                "<|flush|>" => has_flush = true,
                "<|end|>" => end_id = Some(i as u32),
                "<|tool_response>" => tool_response = true,
                "</s>" => s_id = Some(i as u32),
                _ => {}
            }
        } else if HARMONY_TEXTS.contains(&t.as_str()) {
            types[i] = TYPE_USER_DEFINED;
        }
    }
    // llama.cpp changes the *type* of these two, not only their place in the eog list: `<|end|>` becomes
    // USER_DEFINED (matched even without `parse_special`), and `</s>` becomes NORMAL (no longer special at all, so
    // `</s>` in a prompt is ordinary text; `special::end_of_generation` drops both from the eog set by the same rule)
    if (has_return && has_call || has_call && has_flush)
        && let Some(id) = end_id
    {
        types[id as usize] = TYPE_USER_DEFINED;
    }
    if tool_response && let Some(id) = s_id {
        types[id as usize] = TYPE_NORMAL;
    }
    let n_tokens = u32::try_from(tokens.len()).map_err(|_| TokError::TooLarge)?;
    let mut text = String::new();
    let mut offsets = Vec::with_capacity(tokens.len() + 1);
    let mut ids: HashMap<Box<str>, u32> = HashMap::with_capacity(tokens.len());
    for (i, t) in tokens.iter().enumerate() {
        offsets.push(u32::try_from(text.len()).map_err(|_| TokError::TooLarge)?);
        text.push_str(t);
        if ids.insert(t.as_str().into(), i as u32).is_some() {
            return Err(TokError::DuplicateToken(t.clone()));
        }
    }
    offsets.push(u32::try_from(text.len()).map_err(|_| TokError::TooLarge)?);
    // llama.cpp's special cache (S02-O9): every special id in id order, sorted by text length, longest first, with the
    // same unstable sort (`stdsort`), so equal-length literals end up in llama.cpp's order. Empty texts are in the sort
    // input (as in llama.cpp) and are dropped after it.
    let mut cache: Vec<u32> = (0..n_tokens)
        .filter(|&i| specials.contains(&types[i as usize]))
        .collect();
    // Every encode scans all special literals over every raw fragment (`split::partition`): a hostile vocabulary with
    // hundreds of thousands of one-character CONTROL tokens would make each request quadratic. Real files have a few
    // hundred at most.
    const MAX_SPECIAL_LITERALS: usize = 4096;
    if cache.len() > MAX_SPECIAL_LITERALS {
        return Err(TokError::BadKey {
            key: K_TYPES,
            reason: "more than 4096 special tokens",
        });
    }
    stdsort::sort(&mut cache, |&a, &b| {
        tokens[a as usize].len() > tokens[b as usize].len()
    });
    let mut all_special: Vec<(Box<str>, u32)> = Vec::with_capacity(cache.len());
    let mut always: Vec<(Box<str>, u32)> = Vec::new();
    for &i in &cache {
        let lit: Box<str> = tokens[i as usize].as_str().into();
        if lit.is_empty() {
            continue;
        }
        if types[i as usize] == TYPE_USER_DEFINED {
            always.push((lit.clone(), i));
        }
        all_special.push((lit, i));
    }
    Ok(Vocab {
        text,
        offsets,
        ids,
        types,
        always,
        all_special,
    })
}

#[cfg(test)]
mod tests {
    use super::byte_piece;

    #[test]
    fn a_byte_piece_is_exactly_two_unsigned_hex_digits() {
        assert_eq!(byte_piece("<0x0a>"), Some(10));
        assert_eq!(byte_piece("<0x0A>"), Some(10));
        assert_eq!(byte_piece("<0xff>"), Some(255));
        // `from_str_radix` accepts a sign: a leading `+` must not turn "<0x+1>" into byte 1
        assert_eq!(byte_piece("<0x+1>"), None);
        assert_eq!(byte_piece("<0x-1>"), None);
        assert_eq!(byte_piece("<0x1>"), None);
        assert_eq!(byte_piece("<0x123>"), None);
        assert_eq!(byte_piece("<0xzz>"), None);
        assert_eq!(byte_piece("0x01"), None);
    }
}
