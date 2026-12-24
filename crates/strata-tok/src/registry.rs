//! The pre-tokenizer registry (S02-R016): `tokenizer.ggml.pre` name to splitter variant and flags.
//!
//! Only the entries listed here exist. Any other name is [`crate::TokError::UnknownPre`], never a silent default.
//! Each `regex` is the pattern llama.cpp documents for its type (the splitter in `pretok.rs` implements it by hand); the
//! `source` field names the llama.cpp lines it was taken from (`third_party/llama.cpp/src`, read-only upstream copy).

use crate::error::TokError;
use crate::pretok::{
    self, DEEPSEEK_CODER, DEEPSEEK_LLM, DEEPSEEK_V3, GPT4O, LLAMA3, QWEN2, QWEN35, TEKKEN_NUM3,
    Variant,
};

/// One pre-tokenizer as the registry knows it (read-only view, S02-R016).
pub struct PreSpec {
    /// Canonical name (the one real GGUF files write).
    pub name: &'static str,
    /// Other names llama.cpp maps to the same type with the same settings.
    pub aliases: &'static [&'static str],
    pub(crate) variant: Variant,
    /// llama.cpp `ignore_merges`: a pre-token whose byte-alphabet string is a vocabulary entry is emitted as that token
    /// without BPE (`llama-vocab.cpp` L633-634, set for this type at L2184).
    pub ignore_merges: bool,
    /// llama.cpp `clean_up_tokenization_spaces` (`clean_spaces`, S02-O6): the detokenizer runs three ASCII cleanup
    /// passes over the decoded bytes (`llama-vocab.cpp` L3835-3901). True for every BPE type by default (L2158);
    /// cleared for the types whose own branch clears it (L2264 `qwen2`, L2268 `qwen35`).
    pub clean_spaces: bool,
    /// llama.cpp's default for `add_bos_token` with this pre-tokenizer (`add_bos = true` for the `llama-bpe` family,
    /// `llama-vocab.cpp:2185`); a file's `tokenizer.ggml.add_bos_token` still wins.
    pub add_bos: bool,
    /// The regex llama.cpp documents for this type (the splitter implements it by hand).
    pub regex: &'static str,
    /// llama.cpp source lines (names, settings, regex, custom splitter).
    pub source: &'static str,
}

/// The whole registry, in registry order.
#[must_use]
pub fn registry() -> &'static [PreSpec] {
    REGISTRY
}

/// Every supported `tokenizer.ggml.pre` name (S02-R016). Keep in step with [`SUPPORTED_PRE`].
const REGISTRY: &[PreSpec] = &[
    PreSpec {
        name: "qwen35",
        aliases: &[],
        variant: QWEN35,
        ignore_merges: false,
        clean_spaces: false,
        add_bos: false,
        regex: r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        source: "llama-vocab.cpp:392-397 (regex, LLAMA_VOCAB_PRE_TYPE_QWEN35), 2266-2268 (name L2266-2267, clean_spaces L2268); unicode.cpp:610 (custom splitter)",
    },
    PreSpec {
        name: "qwen4",
        aliases: &[],
        variant: QWEN35,
        ignore_merges: true,
        clean_spaces: false,
        add_bos: false,
        regex: r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        source: "llama.cpp #33626 `llama-vocab.cpp` (`tokenizer_pre == \"qwen4\"`: LLAMA_VOCAB_PRE_TYPE_QWEN35, ignore_merges = true, clean_spaces = false); the regex and splitter are qwen35's",
    },
    PreSpec {
        name: "qwen2",
        aliases: &["deepseek-r1-qwen", "kormo", "f2llmv2"],
        variant: QWEN2,
        ignore_merges: false,
        clean_spaces: false,
        add_bos: false,
        regex: r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        source: "llama-vocab.cpp:383-390 (regex, LLAMA_VOCAB_PRE_TYPE_QWEN2), 2259-2264 (names L2259-2262, clean_spaces L2264); unicode.cpp:474 (custom splitter)",
    },
    PreSpec {
        name: "llama-bpe",
        aliases: &[
            "llama3",
            "llama-v3",
            "pixtral",
            "midm-2.0",
            "lfm2",
            "jina-v5-nano",
        ],
        variant: LLAMA3,
        ignore_merges: true,
        clean_spaces: true,
        add_bos: true,
        regex: r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        source: "llama-vocab.cpp:284-291 (regex, LLAMA_VOCAB_PRE_TYPE_LLAMA3), 2174-2176 (names), 2184 (ignore_merges), 2185 (add_bos, not used by encode), 2158 (clean_spaces stays true for this type), 3835-3901 (the cleanup passes); unicode.cpp:333 (custom splitter)",
    },
    PreSpec {
        name: "gpt-4o",
        aliases: &["llama4", "kanana2", "talkie"],
        variant: GPT4O,
        ignore_merges: false,
        clean_spaces: false,
        add_bos: false,
        regex: r"[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        source: "llama-vocab.cpp:438-445 (regex, LLAMA_VOCAB_PRE_TYPE_GPT4O), 2337-2342 (names, clean_spaces false)",
    },
    PreSpec {
        name: "deepseek-llm",
        aliases: &[],
        variant: DEEPSEEK_LLM,
        ignore_merges: false,
        clean_spaces: false,
        add_bos: false,
        regex: r"applied in order, each to the pieces of the one before: [\r\n] | \s?[A-Za-z + 85 listed ranges]+ | \s?[!-/:-~！-／：-～‘-‟　-。]+ | \s+$ | [一-龥ࠀ-一가-퟿]+ | \p{N}+",
        source: "llama-vocab.cpp:309-317 (regexes, LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM), 2186-2189 (name, clean_spaces false); unicode.cpp:1216 (the list splitter, std::regex on collapsed text for \\p classes)",
    },
    PreSpec {
        name: "deepseek-coder",
        aliases: &[],
        variant: DEEPSEEK_CODER,
        ignore_merges: false,
        clean_spaces: false,
        add_bos: false,
        regex: r"applied in order: [\r\n] | \s?\p{L}+ | \s?\p{P}+ | [一-龥ࠀ-一가-퟿]+ | \p{N}",
        source: "llama-vocab.cpp:343-350 (regexes, LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_CODER), 2190-2193 (name, clean_spaces false); unicode.cpp:1216",
    },
    PreSpec {
        name: "deepseek-v3",
        aliases: &["joyai-llm"],
        variant: DEEPSEEK_V3,
        ignore_merges: false,
        clean_spaces: false,
        add_bos: false,
        regex: r"applied in order: \p{N}{1,3} | [一-龥぀-ゟ゠-ヿ]+ | [!-~punctuation][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        source: "llama-vocab.cpp:319-326 (regexes, LLAMA_VOCAB_PRE_TYPE_DEEPSEEK3_LLM; the same list serves hunyuan-dense, joyai-llm and hy-v4; only joyai-llm, which DeepSeek-V4-Flash files name, is accepted here as an alias, 2388 for its name and clean_spaces false), 2194-2197 (name, clean_spaces false); unicode.cpp:1216",
    },
    PreSpec {
        name: "dbrx",
        aliases: &["smaug-bpe"],
        variant: LLAMA3,
        ignore_merges: false,
        clean_spaces: true,
        add_bos: false,
        regex: r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        source: "llama-vocab.cpp:302-308 (regex, LLAMA_VOCAB_PRE_TYPE_DBRX and SMAUG: the llama-bpe pattern), 2275-2280 (names dbrx and smaug-bpe; ignore_merges and clean_spaces keep their defaults, false and true)",
    },
    PreSpec {
        name: "glm4",
        aliases: &["chatglm-bpe"],
        variant: LLAMA3,
        ignore_merges: false,
        clean_spaces: true,
        add_bos: false,
        regex: r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        source: "llama-vocab.cpp:406-410 (regex, LLAMA_VOCAB_PRE_TYPE_CHATGLM4: the llama-bpe pattern), 2285-2289 (names glm4 and chatglm-bpe, special_bos_id cleared; ignore_merges and clean_spaces keep their defaults, false and true)",
    },
    PreSpec {
        name: "bailingmoe",
        aliases: &["bailingmoe2", "llada-moe"],
        variant: QWEN2,
        ignore_merges: false,
        clean_spaces: false,
        add_bos: false,
        regex: r"'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+",
        source: "llama-vocab.cpp:476-483 (regex, LLAMA_VOCAB_PRE_TYPE_BAILINGMOE; it matches exactly as qwen2's: the contraction set is the same and `\\s*[\\r\\n]` ends at the last newline of a whitespace run as `\\s*[\\r\\n]+` does), 2365-2370 (names bailingmoe, bailingmoe2 and llada-moe, clean_spaces false)",
    },
    PreSpec {
        name: "tekken-num3",
        aliases: &[],
        variant: TEKKEN_NUM3,
        ignore_merges: true,
        clean_spaces: false,
        add_bos: true,
        regex: r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        source: "llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 regexes, `tekken_words` and `num3_right`; name, clean_spaces false, ignore_merges true, add_bos true at the `tekken-num3` branch of the pre-type table), llama-vocab-regex.cpp (case categories; its `Lm` set is a copy of `Lo` there, which this entry does not copy: `\\p{Lm}` is the real category, as in Mistral's tokenizer.json)",
    },
];

/// The canonical names, in registry order. Shown in the error for an unknown `pre`.
pub const SUPPORTED_PRE: &[&str] = &[
    "qwen35",
    "qwen4",
    "qwen2",
    "llama-bpe",
    "gpt-4o",
    "deepseek-llm",
    "deepseek-coder",
    "deepseek-v3",
    "dbrx",
    "glm4",
    "bailingmoe",
    "tekken-num3",
];

/// Looks up a `tokenizer.ggml.pre` value (canonical name or alias).
pub(crate) fn lookup(pre: &str) -> Option<&'static PreSpec> {
    REGISTRY
        .iter()
        .find(|s| s.name == pre || s.aliases.contains(&pre))
}

/// Splits `text` with the pre-tokenizer named `pre` (canonical name or alias).
///
/// # Errors
/// [`TokError::UnknownPre`] when `pre` is not in the registry.
pub fn pretokenize_as<'a>(pre: &str, text: &'a str) -> Result<Vec<&'a str>, TokError> {
    let spec = lookup(pre).ok_or_else(|| TokError::UnknownPre(pre.to_owned()))?;
    Ok(pretok::split(spec.variant, text))
}
