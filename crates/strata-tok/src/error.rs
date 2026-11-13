//! Tokenizer errors (S02-R001, R002, R006, R010).

/// Errors from building or using a [`crate::Tokenizer`].
#[derive(Debug, thiserror::Error)]
pub enum TokError {
    /// Two vocabulary entries are identical.
    #[error("vocabulary has a duplicate token: {0:?}")]
    DuplicateToken(String),
    /// A merge rule is not `left right`, or names a token outside the vocabulary.
    #[error("merge {index} is invalid ({reason}): {merge:?}")]
    BadMerge {
        /// Index in the merge list (its rank).
        index: usize,
        /// The rule text.
        merge: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// The `tokenizer.ggml.pre` name is not in the registry (S02-R016); the message lists the supported names.
    #[error("unknown pre-tokenizer {0:?} (supported: {supported})", supported = crate::SUPPORTED_PRE.join(", "))]
    UnknownPre(String),
    /// `tokenizer.ggml.model` names no supported model (S02-R039, R052): `gpt2` (byte-level BPE), `llama` (SentencePiece) or `gemma4`.
    #[error(
        "unsupported tokenizer model {0:?} (supported: gpt2 (byte-level BPE), llama (SentencePiece), gemma4)"
    )]
    UnsupportedModel(String),
    /// A metadata key used by the SentencePiece tokenizer has the wrong shape (S02-R025, R026).
    #[error("GGUF key {key} is unusable: {reason}")]
    BadKey {
        /// The GGUF key.
        key: &'static str,
        /// What the key must hold.
        reason: &'static str,
    },
    /// A SentencePiece score is NaN or infinite (S02-R025); the index is the token id.
    #[error("token {0} has a score that is not finite")]
    NonFiniteScore(usize),
    /// A character has no `<0xHH>` token and no one-byte token (S02-R031).
    #[error("byte 0x{0:02X} has neither a <0x{0:02X}> token nor a one-byte token")]
    NoByteFallback(u8),
    /// A BYTE-typed token whose text is not `<0xHH>` (S02-R034).
    #[error("token {0} has the byte type but its text is not <0xHH>")]
    BadByteToken(u32),
    /// A GGUF key needed to build the tokenizer is missing or has the wrong type.
    #[error("GGUF key {0} is missing or malformed")]
    MissingKey(&'static str),
    /// BPE produced a symbol that is not in the vocabulary.
    #[error("BPE produced a token outside the vocabulary: {0:?}")]
    NotInVocab(String),
    /// Token id out of range.
    #[error("token id {0} is outside the vocabulary")]
    BadId(u32),
    /// The vocabulary text arena (or one pre-token) exceeds the 4 GiB its `u32` offsets can address.
    #[error("the vocabulary text is too large (more than 4 GiB)")]
    TooLarge,
    /// A token string contains characters outside the byte alphabet.
    #[error("token {0} contains a character outside the byte alphabet")]
    NotByteToken(u32),
    /// A special-token metadata key holds a value of the wrong type (S02-R020).
    #[error("GGUF key {key} is unusable: {reason}")]
    BadSpecialToken {
        /// The GGUF key.
        key: &'static str,
        /// What the key must hold.
        reason: &'static str,
    },
    /// Error reading the GGUF.
    #[error(transparent)]
    Gguf(#[from] strata_gguf::GgufError),
}

/// Crate result alias.
pub type Result<T, E = TokError> = std::result::Result<T, E>;
