//! SentencePiece (`tokenizer.ggml.model = llama`) rules: S02-R025..R037, after llama.cpp's `src/llama-vocab.cpp` (the
//! read-only copy under `third_party/llama.cpp`). Line references in comments are to that file.
//!
//! The merge loop is a direct port of `llm_tokenizer_spm_session` (L115-L215): one symbol per character, a queue of
//! candidate pairs ordered by score then leftmost position, stale entries skipped by size. The one part not ported is the
//! `rev_merge` recursion of `resegment` (L177-L200); see [`resegment`].

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::error::{Result, TokError};
use crate::tokenizer::Tokenizer;

/// U+2581, the space marker of SentencePiece (S02-R027, L3385-3387).
pub(crate) const SPACE_MARK: char = '\u{2581}';
const NONE: u32 = u32::MAX;

// ggml token types (llama.h L93-L99)
const TYPE_NORMAL: i32 = 1;
const TYPE_UNKNOWN: i32 = 2;
const TYPE_CONTROL: i32 = 3;
const TYPE_USER_DEFINED: i32 = 4;
const TYPE_BYTE: i32 = 6;

/// The SentencePiece data of a tokenizer.
pub(crate) struct Spm {
    /// Score per token id (S02-R025).
    pub(crate) scores: Vec<f32>,
    /// `add_space_prefix` (S02-R026, R028, R035).
    pub(crate) add_space_prefix: bool,
    /// The token that each byte falls back to (S02-R031), `NONE` when there is none.
    pub(crate) byte_ids: [u32; 256],
}

/// The fallback token of each byte (S02-R031, L3996-4010): `<0xHH>` with uppercase hex when the vocabulary has it, else the
/// one-byte token whose text is that byte (ASCII only, since token texts are `str`), else `NONE`.
pub(crate) fn byte_fallback_ids(lookup: impl Fn(&str) -> Option<u32>) -> [u32; 256] {
    let mut out = [NONE; 256];
    for b in 0..=255u8 {
        let hex = format!("<0x{b:02X}>");
        out[usize::from(b)] = lookup(&hex)
            .or_else(|| {
                if b < 0x80 {
                    lookup(&char::from(b).to_string())
                } else {
                    None
                }
            })
            .unwrap_or(NONE);
    }
    out
}

/// A piece of the input after the special-literal split (S02-R029).
enum Frag {
    /// Raw text: the byte range `[start, end)` of the input.
    Raw(usize, usize),
    /// A special token that matched a literal.
    Tok(u32),
}

/// Splits `text` on the literals `lits` (longest first, as the tokenizer keeps them), one literal at a time over all raw
/// fragments (S02-R029, L3250-L3300). A literal whose first byte lies inside a `plain` span is skipped and the search goes
/// on after it (S02-R045, a server extension).
fn partition(text: &str, lits: &[(Box<str>, u32)], plain: &[(usize, usize)]) -> Vec<Frag> {
    let mut frags = if text.is_empty() {
        Vec::new()
    } else {
        vec![Frag::Raw(0, text.len())]
    };
    for (lit, id) in lits {
        let mut next = Vec::with_capacity(frags.len() + 2);
        for f in frags {
            match f {
                Frag::Tok(_) => next.push(f),
                Frag::Raw(s, e) => {
                    let (mut start, mut scan) = (s, s);
                    while let Some(off) = text[scan..e].find(&**lit) {
                        let m = scan + off;
                        if plain.iter().any(|&(a, b)| a <= m && m < b) {
                            scan = m + lit.len();
                            continue;
                        }
                        if m > start {
                            next.push(Frag::Raw(start, m));
                        }
                        next.push(Frag::Tok(*id));
                        start = m + lit.len();
                        scan = start;
                    }
                    if start < e {
                        next.push(Frag::Raw(start, e));
                    }
                }
            }
        }
        frags = next;
    }
    frags
}

/// Encodes `text` (S02-R027..R031, R033). BOS is not added here.
pub(crate) fn encode(
    tok: &Tokenizer,
    spm: &Spm,
    text: &str,
    parse_special: bool,
    plain: &[(usize, usize)],
) -> Result<Vec<u32>> {
    let frags = partition(text, tok.literals(parse_special), plain);
    let mut out = Vec::new();
    // llama.cpp starts with `is_prev_special = true` (L3435): the first fragment gets the prefix space too
    let mut prev_special = true;
    for f in frags {
        match f {
            Frag::Tok(id) => {
                out.push(id);
                prev_special = true;
            }
            Frag::Raw(s, e) => {
                let mut escaped = String::with_capacity(e - s + 4);
                if spm.add_space_prefix && prev_special {
                    escaped.push(SPACE_MARK);
                }
                for c in text[s..e].chars() {
                    escaped.push(if c == ' ' { SPACE_MARK } else { c });
                }
                session(tok, spm, &escaped, &mut out)?;
                prev_special = false;
            }
        }
    }
    Ok(out)
}

/// One symbol of the merge chain: the bytes `[start, start + n)` of the escaped text (`n == 0` once merged into its left
/// neighbour), linked by index (`-1` for none), as llama.cpp's `llm_symbol` (L1-L30).
#[derive(Clone, Copy)]
struct Sym {
    start: usize,
    n: usize,
    prev: isize,
    next: isize,
}

/// A candidate merge (`llm_bigram_spm`, L97-L109). The greater candidate is popped first: higher score, and for equal
/// scores the smaller left position. Equality is C `==` on the scores, so `-0.0` equals `0.0`.
#[derive(Clone, Copy)]
struct Bigram {
    score: f32,
    left: usize,
    right: usize,
    /// Combined byte length when queued; a candidate whose symbols changed since is stale (L131-L136).
    size: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Bigram {}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // scores are finite (checked at construction), so `partial_cmp` is total here
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.left.cmp(&self.left))
    }
}

/// Queues the candidate `(left, right)` when the text of both symbols together is a vocabulary text (L203-L215).
fn try_add(
    tok: &Tokenizer,
    spm: &Spm,
    text: &str,
    syms: &[Sym],
    queue: &mut BinaryHeap<Bigram>,
    left: isize,
    right: isize,
) {
    if left < 0 || right < 0 {
        return;
    }
    let (l, r) = (syms[left as usize], syms[right as usize]);
    let Some(piece) = text.get(l.start..l.start + l.n + r.n) else {
        return;
    };
    if let Some(id) = tok.token_id(piece) {
        queue.push(Bigram {
            score: spm.scores[id as usize],
            left: left as usize,
            right: right as usize,
            size: piece.len(),
        });
    }
}

/// The merge loop of `llm_tokenizer_spm_session::tokenize` (L118-L175) on one escaped fragment.
fn session(tok: &Tokenizer, spm: &Spm, text: &str, out: &mut Vec<u32>) -> Result<()> {
    let n = text.chars().count();
    if n == 0 {
        return Ok(());
    }
    let mut syms: Vec<Sym> = text
        .char_indices()
        .enumerate()
        .map(|(i, (start, c))| Sym {
            start,
            n: c.len_utf8(),
            prev: i as isize - 1,
            next: if i + 1 < n { i as isize + 1 } else { -1 },
        })
        .collect();
    let mut queue = BinaryHeap::new();
    for i in 1..n {
        try_add(
            tok,
            spm,
            text,
            &syms,
            &mut queue,
            i as isize - 1,
            i as isize,
        );
    }
    while let Some(b) = queue.pop() {
        let (l, r) = (b.left, b.right);
        // a symbol merged away has n == 0; a changed neighbour changes the size (L131-L136)
        if syms[l].n == 0 || syms[r].n == 0 || syms[l].n + syms[r].n != b.size {
            continue;
        }
        let rn = syms[r].n;
        syms[l].n += rn;
        syms[r].n = 0;
        let rnext = syms[r].next;
        syms[l].next = rnext;
        if rnext >= 0 {
            syms[rnext as usize].prev = l as isize;
        }
        let (lprev, lnext) = (syms[l].prev, syms[l].next);
        try_add(tok, spm, text, &syms, &mut queue, lprev, l as isize);
        try_add(tok, spm, text, &syms, &mut queue, l as isize, lnext);
    }
    // symbol 0 is never merged into a left neighbour, so the chain starts there (L177 walk, L172-L174)
    let mut i: isize = 0;
    while i >= 0 {
        let s = syms[i as usize];
        resegment(tok, spm, &text[s.start..s.start + s.n], out)?;
        i = s.next;
    }
    Ok(())
}

/// Emits one final symbol (L177-L200). A symbol whose text is a vocabulary text is that token; otherwise each byte is its
/// fallback token (S02-R031).
///
/// The `rev_merge` branch of llama.cpp is not ported. It is reached only for a text that is not a vocabulary text but has a
/// `rev_merge` entry. Entries are added only for texts that are vocabulary texts (L203-L215), and this function checks
/// the vocabulary first, so the branch cannot run.
fn resegment(tok: &Tokenizer, spm: &Spm, piece: &str, out: &mut Vec<u32>) -> Result<()> {
    if let Some(id) = tok.token_id(piece) {
        out.push(id);
        return Ok(());
    }
    for b in piece.bytes() {
        let id = spm.byte_ids[usize::from(b)];
        if id == NONE {
            return Err(TokError::NoByteFallback(b));
        }
        out.push(id);
    }
    Ok(())
}

/// The piece of one token (S02-R034): NORMAL with the marker replaced by a space, UNKNOWN/CONTROL/USER_DEFINED as their
/// text, BYTE as its one byte, UNDEFINED and UNUSED (and any other type value) as nothing. No leading-space rule here.
pub(crate) fn piece(tok: &Tokenizer, id: u32) -> Result<Cow<'_, [u8]>> {
    let text = tok.token_str(id);
    match tok.token_type(id) {
        TYPE_NORMAL => Ok(Cow::Owned(text.replace(SPACE_MARK, " ").into_bytes())),
        TYPE_UNKNOWN | TYPE_CONTROL | TYPE_USER_DEFINED => Ok(Cow::Borrowed(text.as_bytes())),
        TYPE_BYTE => byte_of(text)
            .map(|b| Cow::Owned(vec![b]))
            .ok_or(TokError::BadByteToken(id)),
        _ => Ok(Cow::Borrowed(&[][..])),
    }
}

/// The byte of a text `<0xHH>` (two hex digits, either case, as llama.cpp's `strtol` reads it).
fn byte_of(text: &str) -> Option<u8> {
    let h = text.strip_prefix("<0x")?.strip_suffix('>')?;
    if h.len() != 2 || !h.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(h, 16).ok()
}
