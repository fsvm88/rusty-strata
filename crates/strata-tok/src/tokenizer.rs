//! The tokenizer: construction (S02-R001/R002), BPE (R006), specials (R007/R008), decode (R010-R013).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use strata_gguf::{GgufSet, Value};

use crate::alphabet::{byte_to_char, char_to_byte};
use crate::error::{Result, TokError};
use crate::pretok::{self, Variant};
use crate::registry;

const NONE: u32 = u32::MAX;
const TYPE_CONTROL: i32 = 3;
const TYPE_USER_DEFINED: i32 = 4;

/// Byte-level BPE tokenizer with one of the registry pre-tokenizers (S02-R016: `qwen35`, `qwen2`, `llama-bpe`).
pub struct Tokenizer {
    /// Splitter variant of the pre-tokenizer named in the GGUF.
    variant: Variant,
    /// llama.cpp `ignore_merges` for this pre-tokenizer (S02-R018).
    ignore_merges: bool,
    /// All token strings, concatenated; `offsets[i]..offsets[i+1]` is token `i`'s text.
    text: String,
    offsets: Vec<u32>,
    /// token text -> id
    ids: HashMap<Box<str>, u32>,
    /// id of the single-character token for each byte (`NONE` if absent)
    byte_ids: [u32; 256],
    /// (left id, right id) -> (rank, merged id or `NONE`)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// raw bytes of each token (concatenated), `NONE` offset when the token has non-alphabet characters
    bytes: Vec<u8>,
    byte_offsets: Vec<u32>,
    byte_ok: Vec<bool>,
    /// literals matched even without `parse_special` (USER_DEFINED), longest first
    always: Vec<(Box<str>, u32)>,
    /// all special literals (CONTROL + USER_DEFINED), longest first
    all_special: Vec<(Box<str>, u32)>,
}

impl Tokenizer {
    /// Builds a tokenizer from its parts (the GGUF `tokenizer.ggml.*` arrays).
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
        let mut text = String::new();
        let mut offsets = Vec::with_capacity(tokens.len() + 1);
        let mut ids: HashMap<Box<str>, u32> = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            offsets.push(text.len() as u32);
            text.push_str(t);
            if ids.insert(t.as_str().into(), i as u32).is_some() {
                return Err(TokError::DuplicateToken(t.clone()));
            }
        }
        offsets.push(text.len() as u32);
        let mut byte_ids = [NONE; 256];
        for b in 0..=255u8 {
            let mut buf = [0u8; 4];
            if let Some(&id) = ids.get(&*byte_to_char(b).encode_utf8(&mut buf)) {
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
            let (Some(&li), Some(&ri)) = (ids.get(l), ids.get(r)) else {
                return Err(bad("names a token outside the vocabulary"));
            };
            let merged = ids.get(format!("{l}{r}").as_str()).copied().unwrap_or(NONE);
            table.entry((li, ri)).or_insert((i as u32, merged)); // first occurrence = lowest rank
        }
        let mut bytes = Vec::new();
        let mut byte_offsets = Vec::with_capacity(tokens.len() + 1);
        let mut byte_ok = Vec::with_capacity(tokens.len());
        for t in &tokens {
            byte_offsets.push(bytes.len() as u32);
            let start = bytes.len();
            let ok = t
                .chars()
                .all(|c| char_to_byte(c).map(|b| bytes.push(b)).is_some());
            if !ok {
                bytes.truncate(start);
            }
            byte_ok.push(ok);
        }
        byte_offsets.push(bytes.len() as u32);
        let (mut always, mut all_special) = (Vec::new(), Vec::new());
        if let Some(types) = token_types {
            for (i, &ty) in types.iter().enumerate().take(tokens.len()) {
                if ty == TYPE_CONTROL || ty == TYPE_USER_DEFINED {
                    let lit: Box<str> = tokens[i].as_str().into();
                    all_special.push((lit.clone(), i as u32));
                    if ty == TYPE_USER_DEFINED {
                        always.push((lit, i as u32));
                    }
                }
            }
            for v in [&mut always, &mut all_special] {
                v.retain(|(l, _)| !l.is_empty());
                v.sort_by_key(|(l, _)| Reverse(l.len()));
            }
        }
        Ok(Self {
            variant: spec.variant,
            ignore_merges: spec.ignore_merges,
            text,
            offsets,
            ids,
            byte_ids,
            merges: table,
            bytes,
            byte_offsets,
            byte_ok,
            always,
            all_special,
        })
    }

    /// Builds the tokenizer from a model's GGUF metadata.
    ///
    /// # Errors
    /// Missing keys, non-`gpt2` model, unknown `pre`, and validation errors from [`Self::new`].
    pub fn from_gguf(set: &GgufSet) -> Result<Self> {
        let model = set
            .get_str("tokenizer.ggml.model")
            .ok_or(TokError::MissingKey("tokenizer.ggml.model"))?;
        if model != "gpt2" {
            return Err(TokError::UnsupportedModel(model.to_owned()));
        }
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
        let tokens = strings("tokenizer.ggml.tokens")?;
        let merges = strings("tokenizer.ggml.merges")?;
        let types = match set.get("tokenizer.ggml.token_type") {
            Some(Value::Array(a)) => Some(
                a.iter()
                    .map(|v| {
                        v.as_u64()
                            .map(|x| x as i32)
                            .ok_or(TokError::MissingKey("tokenizer.ggml.token_type"))
                    })
                    .collect::<Result<Vec<_>>>()?,
            ),
            _ => None,
        };
        let pre = set
            .get_str("tokenizer.ggml.pre")
            .ok_or(TokError::MissingKey("tokenizer.ggml.pre"))?;
        Self::new(tokens, merges, types, pre)
    }

    /// Number of tokens.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.offsets.len() - 1
    }

    /// BPE of one pre-token piece.
    fn bpe(&self, piece: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut syms: Vec<u32> = piece
            .bytes()
            .map(|b| self.byte_ids[usize::from(b)])
            .collect();
        let n = syms.len();
        if n == 0 {
            return Ok(());
        }
        let mut next: Vec<u32> = (1..=n as u32).collect();
        let mut prev: Vec<u32> = (0..n as u32).map(|i| i.wrapping_sub(1)).collect();
        next[n - 1] = NONE;
        let mut alive = vec![true; n];
        // (rank, position, left, right): lowest rank first, leftmost among equal ranks
        let mut heap: BinaryHeap<Reverse<(u32, u32, u32, u32)>> = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, i: usize, j: u32, syms: &[u32]| {
            if j != NONE {
                let (l, r) = (syms[i], syms[j as usize]);
                if l != NONE
                    && r != NONE
                    && let Some(&(rank, _)) = self.merges.get(&(l, r))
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
            let merged = self.merges[&(l, r)].1;
            if merged == NONE {
                let (a, b) = (self.token_str(l), self.token_str(r));
                return Err(TokError::NotInVocab(format!("{a}{b}")));
            }
            syms[i] = merged;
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
                return Err(TokError::NotInVocab(
                    "<single character missing from the vocabulary>".to_owned(),
                ));
            }
            out.push(syms[i]);
            let nx = next[i];
            if nx == NONE {
                break;
            }
            i = nx as usize;
        }
        Ok(())
    }

    fn token_str(&self, id: u32) -> &str {
        &self.text[self.offsets[id as usize] as usize..self.offsets[id as usize + 1] as usize]
    }

    /// The id of a pre-token whose byte-alphabet string is itself a vocabulary entry (llama.cpp `ignore_merges`).
    fn whole_piece_id(&self, piece: &str) -> Option<u32> {
        let mapped: String = piece.bytes().map(byte_to_char).collect();
        self.ids.get(mapped.as_str()).copied()
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        for piece in pretok::split(self.variant, text) {
            if self.ignore_merges
                && let Some(id) = self.whole_piece_id(piece)
            {
                out.push(id);
                continue;
            }
            self.bpe(piece, out)?;
        }
        Ok(())
    }

    /// Tokenises `text`. `parse_special` enables CONTROL literals; USER_DEFINED literals always match. No BOS/EOS is added.
    ///
    /// # Errors
    /// [`TokError::NotInVocab`] when the merge table yields a symbol the vocabulary lacks.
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
        let lits = if parse_special {
            &self.all_special
        } else {
            &self.always
        };
        let mut out = Vec::new();
        if lits.is_empty() {
            self.encode_plain(text, &mut out)?;
            return Ok(out);
        }
        let mut first = [false; 256];
        for (l, _) in lits {
            first[usize::from(l.as_bytes()[0])] = true;
        }
        let b = text.as_bytes();
        let (mut done, mut i) = (0usize, 0usize);
        while i < b.len() {
            if first[usize::from(b[i])]
                && let Some((lit, id)) = lits.iter().find(|(l, _)| b[i..].starts_with(l.as_bytes()))
            {
                let end = i + lit.len();
                if !plain.iter().any(|&(a, e)| a <= i && i < e) {
                    self.encode_plain(&text[done..i], &mut out)?;
                    out.push(*id);
                    done = end;
                }
                i = end; // a skipped match is still consumed, as a regex scan would
                continue;
            }
            i += 1;
        }
        self.encode_plain(&text[done..], &mut out)?;
        Ok(out)
    }

    /// The raw bytes of one token.
    ///
    /// # Errors
    /// [`TokError::BadId`] or [`TokError::NotByteToken`].
    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        let i = id as usize;
        if i >= self.vocab_size() {
            return Err(TokError::BadId(id));
        }
        if !self.byte_ok[i] {
            return Err(TokError::NotByteToken(id));
        }
        Ok(&self.bytes[self.byte_offsets[i] as usize..self.byte_offsets[i + 1] as usize])
    }

    /// Decodes ids to text (invalid UTF-8 becomes U+FFFD).
    ///
    /// # Errors
    /// As [`Self::token_bytes`].
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut raw = Vec::new();
        for &id in ids {
            raw.extend_from_slice(self.token_bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    /// A streaming decoder that holds back incomplete multi-byte characters.
    #[must_use]
    pub fn detokenizer(&self) -> Detokenizer {
        Detokenizer {
            pending: Vec::new(),
        }
    }

    /// Texts of all special-token literals (CONTROL and USER_DEFINED), longest first.
    #[must_use]
    pub fn special_literals(&self) -> Vec<String> {
        self.all_special
            .iter()
            .map(|(l, _)| l.to_string())
            .collect()
    }

    /// Looks a token up by its exact text.
    #[must_use]
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.ids.get(text).copied()
    }

    /// Whether `id` is a special token: CONTROL or USER_DEFINED (S02-R007). False for ids outside the vocabulary.
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        self.all_special.iter().any(|(_, i)| *i == id)
    }
}

/// Incremental UTF-8 decoder over token bytes (S02-R013): emits complete characters, holds a split character.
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
        self.pending.extend_from_slice(tok.token_bytes(id)?);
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
                    out.push_str(
                        std::str::from_utf8(&self.pending[..good]).expect("validated prefix"),
                    );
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
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab_size())
            .field("merges", &self.merges.len())
            .finish()
    }
}
