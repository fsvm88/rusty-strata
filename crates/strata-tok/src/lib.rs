//! Byte-level BPE tokenizer with a registry of pre-tokenizers (spec S02; `qwen35`, `qwen2`, `llama-bpe`).
//!
//! `ai-docs/specs/S02-tokenizer.md`. Unicode class tables come from the reference engine and were verified against
//! llama.cpp over every code point.

mod alphabet;
mod clean;
mod draft_vocab;
mod error;
mod gemma4;
mod pretok;
mod pretok_seq;
mod registry;
mod special;
mod split;
mod spm;
mod stdsort;
mod tokenizer;
mod unicode;
mod unicode_case_tables;
mod unicode_tables;

pub use alphabet::{byte_to_char, char_to_byte};
pub use draft_vocab::{DraftVocab, DraftVocabError, Script};
pub use error::{Result, TokError};
pub use pretok::pretokenize;
pub use registry::{PreSpec, SUPPORTED_PRE, pretokenize_as, registry};
pub use special::{EOG_TEXTS, SpecialTokens};
pub use tokenizer::{Detokenizer, Tokenizer};
pub use unicode::{class_digest, is_letter, is_mark, is_number, is_punct, is_space, is_symbol};
