//! `tokenizer.ggml.model = gemma4` (S02-R052): BPE over raw UTF-8 characters, after llama.cpp's `llm_tokenizer_bpe`
//! with `LLAMA_VOCAB_PRE_TYPE_GEMMA4` (`byte_encode` off, `escape_whitespaces` on).
//!
//! Spaces become `▁` before the split; the text splits into alternating runs of non-newline and newline characters
//! (`[^\n]+|[\n]+`); a run of newlines that is itself a token stays one token; every other run starts as its characters
//! and merges by rank on the *texts* of the two neighbours (a merged text need not be a token: llama.cpp only looks the
//! final symbols up, and a symbol that is no token falls back to its `<0xXX>` byte tokens, one per byte, a missing byte
//! token being skipped).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::error::{Result, TokError};

/// The `▁` that stands for a space.
pub(crate) const SPACE: char = '\u{2581}';

/// A candidate merge: (rank, left, right, left length, right length); the lengths detect a stale entry.
type Bigram = (u32, usize, usize, usize, usize);

/// The merge table and the byte-fallback ids.
pub(crate) struct G4 {
    /// left text -> right text -> rank (the first occurrence of a pair has the lowest rank)
    merges: HashMap<Box<str>, HashMap<Box<str>, u32>>,
    /// id of `<0xXX>` for each byte (`None` when the vocabulary lacks it)
    pub(crate) byte_ids: [Option<u32>; 256],
}

impl G4 {
    /// Builds the table from the `"left right"` merge strings (llama.cpp splits at the first space after byte 0) and an
    /// id lookup.
    ///
    /// # Errors
    /// [`TokError::BadMerge`] for a merge with no separating space.
    pub(crate) fn new(merges: &[String], id: impl Fn(&str) -> Option<u32>) -> Result<Self> {
        let mut table: HashMap<Box<str>, HashMap<Box<str>, u32>> = HashMap::new();
        for (i, m) in merges.iter().enumerate() {
            let Some(pos) = m
                .char_indices()
                .skip(1)
                .find(|&(_, c)| c == ' ')
                .map(|(p, _)| p)
            else {
                return Err(TokError::BadMerge {
                    index: i,
                    merge: m.clone(),
                    reason: "not a pair",
                });
            };
            let (l, r) = (&m[..pos], &m[pos + 1..]);
            table
                .entry(l.into())
                .or_default()
                .entry(r.into())
                .or_insert(i as u32);
        }
        let mut byte_ids = [None; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            *slot = id(&format!("<0x{b:02X}>"));
        }
        Ok(Self {
            merges: table,
            byte_ids,
        })
    }

    fn rank(&self, l: &str, r: &str) -> Option<u32> {
        self.merges.get(l)?.get(r).copied()
    }

    /// Tokenises one raw fragment (spaces not yet escaped) into `out`; `id` looks a token text up.
    pub(crate) fn encode(&self, text: &str, id: &impl Fn(&str) -> Option<u32>, out: &mut Vec<u32>) {
        let escaped: String = text
            .chars()
            .map(|c| if c == ' ' { SPACE } else { c })
            .collect();
        let mut rest = escaped.as_str();
        while !rest.is_empty() {
            let nl = rest.starts_with('\n');
            let end = rest.find(|c: char| (c == '\n') != nl).unwrap_or(rest.len());
            self.word(&rest[..end], nl, id, out);
            rest = &rest[end..];
        }
    }

    fn word(
        &self,
        word: &str,
        all_newlines: bool,
        id: &impl Fn(&str) -> Option<u32>,
        out: &mut Vec<u32>,
    ) {
        // spans of the symbols inside `word` (start, len); len 0 means merged away
        let mut start: Vec<usize> = Vec::new();
        let mut len: Vec<usize> = Vec::new();
        if all_newlines && let Some(t) = id(word) {
            out.push(t);
            return;
        }
        for (p, c) in word.char_indices() {
            start.push(p);
            len.push(c.len_utf8());
        }
        let n = start.len();
        let text = |s: &[usize], l: &[usize], i: usize| &word[s[i]..s[i] + l[i]];
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let none = usize::MAX;
        if n > 0 {
            next[n - 1] = none;
        }
        // (rank, left, right, left len, right len): lowest rank first, leftmost among equals
        let mut heap: BinaryHeap<Reverse<Bigram>> = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, s: &[usize], l: &[usize], a: usize, b: usize| {
            if a != none
                && b != none
                && let Some(r) = self.rank(text(s, l, a), text(s, l, b))
            {
                heap.push(Reverse((r, a, b, l[a], l[b])));
            }
        };
        for i in 1..n {
            push(&mut heap, &start, &len, i - 1, i);
        }
        while let Some(Reverse((_, a, b, la, lb))) = heap.pop() {
            if len[a] == 0 || len[b] == 0 || len[a] != la || len[b] != lb {
                continue; // stale: one side has merged since
            }
            len[a] += len[b];
            len[b] = 0;
            let k = next[b];
            next[a] = k;
            if k != none {
                prev[k] = a;
            }
            push(&mut heap, &start, &len, prev[a], a);
            push(&mut heap, &start, &len, a, next[a]);
        }
        for i in 0..n {
            if len[i] == 0 {
                continue;
            }
            let s = text(&start, &len, i);
            match id(s) {
                Some(t) => out.push(t),
                None => out.extend(s.bytes().filter_map(|b| self.byte_ids[usize::from(b)])),
            }
        }
    }
}

/// The bytes of one token for decoding, following llama.cpp's BPE arm for the escape-whitespaces (Gemma 4) type:
/// a special token (control, unknown, user-defined) is its raw text, a BYTE token is the one byte its `<0xXX>` text
/// names, a NORMAL token has `▁` turned into a space, and an UNUSED/UNDEFINED token decodes to nothing
/// (`llama-vocab.cpp:3713-3731`).
pub(crate) fn piece(text: &str, ty: i32) -> Vec<u8> {
    match ty {
        crate::tokenizer::TYPE_CONTROL
        | crate::tokenizer::TYPE_UNKNOWN
        | crate::tokenizer::TYPE_USER_DEFINED => text.as_bytes().to_vec(),
        crate::tokenizer::TYPE_UNUSED | crate::tokenizer::TYPE_UNDEFINED => Vec::new(),
        crate::tokenizer::TYPE_BYTE => {
            if let Some(h) = text.strip_prefix("<0x").and_then(|t| t.strip_suffix('>'))
                && h.len() == 2
                && h.bytes().all(|c| c.is_ascii_hexdigit())
                && let Ok(b) = u8::from_str_radix(h, 16)
            {
                return vec![b];
            }
            text.replace(SPACE, " ").into_bytes()
        }
        _ => text.replace(SPACE, " ").into_bytes(),
    }
}
