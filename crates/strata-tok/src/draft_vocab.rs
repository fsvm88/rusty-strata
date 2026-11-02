//! The MTP draft head's token subset (S16-R007, upstream `data/draft_vocab*.bin`): a plain little-endian `i32` list of
//! token ids with no header (`include/strata/core/mtp.hpp` reads it as `size / 4` ids). This module reads and writes that
//! format and builds a subset from a tokenizer (whole scripts and/or a text corpus's most frequent tokens), the job
//! upstream's `tools/draft_vocab.py` does (MIT; the selection rules here are re-derived from its source, not copied).
//!
//! The file is model-specific: the ids are indices into one model's vocabulary. A generated subset never changes the
//! model's text (the draft head may only propose tokens in it; a token outside it can never be drafted).

use std::collections::HashMap;

use crate::Tokenizer;

/// A Unicode script group the generator can add wholesale. The ranges are upstream `tools/draft_vocab.py`'s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Script {
    /// Han ideographs (the CJK unified blocks).
    Han,
    /// Hiragana and katakana.
    Kana,
    /// Hangul syllables and jamo.
    Hangul,
    /// CJK punctuation and fullwidth forms.
    CjkPunct,
    /// Cyrillic letters and punctuation.
    Cyrillic,
}

impl Script {
    /// The script's code-point ranges, in upstream's order.
    #[must_use]
    pub fn ranges(self) -> &'static [(u32, u32)] {
        match self {
            Self::Han => &[
                (0x3400, 0x4DBF),
                (0x4E00, 0x9FFF),
                (0xF900, 0xFAFF),
                (0x20000, 0x2FA1F),
            ],
            Self::Kana => &[(0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)],
            Self::Hangul => &[(0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7AF)],
            Self::CjkPunct => &[(0x3000, 0x303F), (0xFF00, 0xFF65), (0xFFA0, 0xFFEF)],
            Self::Cyrillic => &[
                (0x0400, 0x04FF),
                (0x0500, 0x052F),
                (0x1C80, 0x1C8F),
                (0x2DE0, 0x2DFF),
                (0xA640, 0xA69F),
            ],
        }
    }

    /// The script's name, as the CLI's `--add` list spells it.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Han => "han",
            Self::Kana => "kana",
            Self::Hangul => "hangul",
            Self::CjkPunct => "cjk_punct",
            Self::Cyrillic => "cyrillic",
        }
    }

    /// Parses one `--add` name (`han`, `kana`, `hangul`, `cjk_punct`, `cyrillic`, or the group `cjk` = the first four).
    ///
    /// # Errors
    /// [`DraftVocabError::Script`] for an unknown name.
    pub fn parse(name: &str) -> Result<Vec<Self>, DraftVocabError> {
        Ok(match name {
            "han" => vec![Self::Han],
            "kana" => vec![Self::Kana],
            "hangul" => vec![Self::Hangul],
            "cjk_punct" => vec![Self::CjkPunct],
            "cyrillic" => vec![Self::Cyrillic],
            "cjk" => vec![Self::Han, Self::Kana, Self::Hangul, Self::CjkPunct],
            other => {
                return Err(DraftVocabError::Script {
                    name: other.to_owned(),
                });
            }
        })
    }

    /// Every script the text contains.
    #[must_use]
    pub fn of(text: &str) -> Vec<Self> {
        let mut found = Vec::new();
        for ch in text.chars() {
            let c = ch as u32;
            for s in [
                Self::Han,
                Self::Kana,
                Self::Hangul,
                Self::CjkPunct,
                Self::Cyrillic,
            ] {
                if s.ranges().iter().any(|&(a, b)| a <= c && c <= b) && !found.contains(&s) {
                    found.push(s);
                }
            }
        }
        found
    }
}

/// Why a draft vocabulary cannot be read or built.
#[derive(Debug, thiserror::Error)]
pub enum DraftVocabError {
    /// The byte length is not a multiple of 4.
    #[error("a draft vocabulary is a list of i32 ids: {len} bytes is not a multiple of 4")]
    Length {
        /// The byte length.
        len: usize,
    },
    /// A stored id is negative (the format is signed upstream, but ids are not).
    #[error("draft vocabulary id {id} at index {at} is negative")]
    Negative {
        /// The index in the file.
        at: usize,
        /// The stored value.
        id: i32,
    },
    /// An id is outside the model's vocabulary.
    #[error("draft vocabulary id {id} is outside the vocabulary of {vocab}")]
    Outside {
        /// The id.
        id: u32,
        /// The model's vocabulary size.
        vocab: usize,
    },
    /// An unknown `--add` script name.
    #[error("unknown script {name:?} (expected han, kana, hangul, cjk_punct, cjk or cyrillic)")]
    Script {
        /// The name.
        name: String,
    },
    /// A coverage outside `(0, 1]`.
    #[error("coverage {0} is outside (0, 1]")]
    Coverage(f64),
    /// The tokenizer failed.
    #[error(transparent)]
    Tokenizer(#[from] crate::TokError),
}

/// The draft head's token subset: ids in the file's order (the base keeps its order; added ids follow in id order).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DraftVocab {
    ids: Vec<u32>,
}

impl DraftVocab {
    /// A subset of `ids`, keeping the order.
    #[must_use]
    pub fn from_ids(ids: Vec<u32>) -> Self {
        Self { ids }
    }

    /// Reads the upstream format: little-endian `i32` ids, no header.
    ///
    /// # Errors
    /// [`DraftVocabError::Length`] or [`DraftVocabError::Negative`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DraftVocabError> {
        if !bytes.len().is_multiple_of(4) {
            return Err(DraftVocabError::Length { len: bytes.len() });
        }
        let mut ids = Vec::with_capacity(bytes.len() / 4);
        for (at, c) in bytes.as_chunks::<4>().0.iter().enumerate() {
            let v = i32::from_le_bytes(*c);
            if v < 0 {
                return Err(DraftVocabError::Negative { at, id: v });
            }
            ids.push(v as u32);
        }
        Ok(Self { ids })
    }

    /// Writes the upstream format: little-endian `i32` ids, no header.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.ids
            .iter()
            .flat_map(|&i| (i as i32).to_le_bytes())
            .collect()
    }

    /// The ids, in order.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Number of ids.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the subset is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Whether `id` is in the subset.
    #[must_use]
    pub fn contains(&self, id: u32) -> bool {
        self.ids.contains(&id)
    }

    /// Checks every id against a vocabulary size.
    ///
    /// # Errors
    /// [`DraftVocabError::Outside`] for the first bad id.
    pub fn check(&self, vocab: usize) -> Result<(), DraftVocabError> {
        if let Some(&id) = self.ids.iter().find(|&&id| id as usize >= vocab) {
            return Err(DraftVocabError::Outside { id, vocab });
        }
        Ok(())
    }

    /// Builds a subset from a tokenizer: `base` first (its order kept), then every token not in the base whose text
    /// contains one of `scripts`, then the corpus's most frequent tokens that together cover `coverage` of its token
    /// occurrences (upstream's rule: frequency descending, lower id first on a tie). The added ids are in id order.
    ///
    /// # Errors
    /// [`DraftVocabError::Coverage`] for a bad share; [`DraftVocabError::Tokenizer`] from the tokenizer; or an id of
    /// `base` outside the vocabulary ([`DraftVocabError::Outside`]).
    pub fn from_tokenizer(
        tok: &Tokenizer,
        base: &DraftVocab,
        scripts: &[Script],
        corpus: &[&str],
        coverage: f64,
    ) -> Result<Self, DraftVocabError> {
        if !(coverage > 0.0 && coverage <= 1.0) {
            return Err(DraftVocabError::Coverage(coverage));
        }
        let n = tok.vocab_size();
        base.check(n)?;
        let have: Vec<bool> = {
            let mut h = vec![false; n];
            for &id in &base.ids {
                h[id as usize] = true;
            }
            h
        };
        // the corpus's counts, if any
        let mut counts: HashMap<u32, u64> = HashMap::new();
        for text in corpus {
            for id in tok.encode(text, false)? {
                *counts.entry(id).or_insert(0) += 1;
            }
        }
        let mut from_corpus = Vec::new();
        let mut covered = 0u64;
        let total: u64 = counts.values().sum();
        if total > 0 {
            let mut ranked: Vec<(u32, u64)> = counts.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            for (id, c) in ranked {
                if covered as f64 >= coverage * total as f64 {
                    break;
                }
                from_corpus.push(id);
                covered += c;
            }
        }
        let from_corpus: Vec<bool> = {
            let mut h = vec![false; n];
            for id in from_corpus {
                h[id as usize] = true;
            }
            h
        };
        let mut ids = base.ids.clone();
        for id in 0..n as u32 {
            if have[id as usize] {
                continue;
            }
            let by_script = match tok.token_bytes(id) {
                Ok(bytes) => match std::str::from_utf8(&bytes) {
                    Ok(text) => Script::of(text).iter().any(|s| scripts.contains(s)),
                    Err(_) => false, // a partial UTF-8 piece: no whole character to classify
                },
                Err(_) => false,
            };
            if by_script || from_corpus[id as usize] {
                ids.push(id);
            }
        }
        Ok(Self { ids })
    }
}
