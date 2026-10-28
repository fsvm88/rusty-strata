//! Byte-level BPE tokenizer with the `qwen35` pre-tokenizer (spec S02).
//!
//! `ai-docs/specs/S02-tokenizer.md`. Unicode class tables come from the reference engine and were verified against
//! llama.cpp over every code point.

mod alphabet;
mod error;
mod pretok;
mod tokenizer;
mod unicode;
mod unicode_tables;

pub use alphabet::{byte_to_char, char_to_byte};
pub use error::{Result, TokError};
pub use pretok::pretokenize;
pub use tokenizer::{Detokenizer, Tokenizer};
pub use unicode::{class_digest, is_letter, is_mark, is_number, is_space};
