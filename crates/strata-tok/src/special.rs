//! Special-token roles read from GGUF metadata, and the end-of-generation (EOG) set (spec S02-R020..R023).
//!
//! The rules follow llama.cpp's `src/llama-vocab.cpp` (the read-only checkout under `third_party/llama.cpp`), with
//! these deliberate differences, each stated in the spec: a missing key gets no default id (llama.cpp keeps its
//! built-in ids, bos 1 and eos 2 for BPE); the FIM pad, repo and file-separator tokens are not end-of-generation;
//! `tokenizer.ggml.eos_token_ids` is read, although llama.cpp does not read that key.

use std::collections::BTreeSet;

use strata_gguf::{GgufSet, Value};

use crate::{Result, TokError, Tokenizer};

const BOS: &str = "tokenizer.ggml.bos_token_id";
const EOS: &str = "tokenizer.ggml.eos_token_id";
const EOS_IDS: &str = "tokenizer.ggml.eos_token_ids";
const EOT: &str = "tokenizer.ggml.eot_token_id";
const EOM: &str = "tokenizer.ggml.eom_token_id";
const ADD_BOS: &str = "tokenizer.ggml.add_bos_token";

/// Token texts that end generation, matched against the text of every token whatever its type (S02-R021). This is the
/// list llama.cpp uses for `special_eog_ids` (`llama-vocab.cpp`, the loop that fills it), in the same order.
pub const EOG_TEXTS: [&str; 22] = [
    "<|eot_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|return|>",
    "<|call|>",
    "<|flush|>",
    "<|calls|>",
    "<end_of_turn>",
    "<|endoftext|>",
    "</s>",
    "<|eom_id|>",
    "<EOT>",
    "_<EOT>",
    "[EOT]",
    "[EOS]",
    "<|end_of_text|>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[e~[",
];

/// Special-token roles of one model and its end-of-generation set (spec S02-R020/R021).
///
/// Absent keys give no role (`None`, empty, `false`); nothing is guessed. A key whose value is outside the vocabulary is
/// ignored and reported in [`Self::warnings`]. A key with the wrong type is a typed error.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpecialTokens {
    /// `tokenizer.ggml.bos_token_id`. Recorded only: [`Tokenizer::encode`] never adds BOS (S02-R009).
    pub bos: Option<u32>,
    /// `tokenizer.ggml.eos_token_id` (scalar or array), then `tokenizer.ggml.eos_token_ids` (array; an extension,
    /// `[UNVERIFIED]` on a real file), duplicates removed, in file order.
    pub eos: Vec<u32>,
    /// `tokenizer.ggml.eot_token_id`. Metadata only: llama.cpp's text-based guess for it is not used.
    pub eot: Option<u32>,
    /// `tokenizer.ggml.eom_token_id`. Metadata only.
    pub eom: Option<u32>,
    /// `tokenizer.ggml.add_bos_token`, false when absent. Recorded only (see `bos`).
    pub add_bos: bool,
    /// The end-of-generation ids in ascending order (S02-R021). Empty means generation never stops on a token.
    pub eog: Vec<u32>,
    /// Notes for the operator, not errors: ignored out-of-range ids, and an empty end-of-generation set (S02-R022).
    pub warnings: Vec<String>,
}

impl SpecialTokens {
    /// Whether `id` ends generation.
    #[must_use]
    pub fn is_eog(&self, id: u32) -> bool {
        self.eog.binary_search(&id).is_ok()
    }

    /// Reads the special-token keys of `set` and derives the end-of-generation set against `tok`.
    ///
    /// # Errors
    /// [`TokError::BadSpecialToken`] when a key holds a value of the wrong type (a string, a negative number, a nested
    /// array, a single id given as an array, or a non-boolean `add_bos_token`).
    pub fn from_gguf(set: &GgufSet, tok: &Tokenizer) -> Result<Self> {
        let n = tok.vocab_size() as u64;
        let mut warnings = Vec::new();
        let bos = single(set, BOS, n, &mut warnings)?;
        let eot = single(set, EOT, n, &mut warnings)?;
        let eom = single(set, EOM, n, &mut warnings)?;
        let mut eos = ids(set, EOS, n, &mut warnings)?;
        // a hostile `eos_token_ids` can hold a million ids: `Vec::contains` per element is quadratic, so de-duplicate
        // through a set while keeping the first list's order
        let mut seen: std::collections::BTreeSet<u32> = eos.iter().copied().collect();
        for id in ids(set, EOS_IDS, n, &mut warnings)? {
            if seen.insert(id) {
                eos.push(id);
            }
        }
        // absent: the tokenizer's own default (SPM true; per pre-tokenizer for BPE, `llama-bpe` true, S02-R040)
        let add_bos = match set.get(ADD_BOS) {
            // Gemma 4 forces it on even when the file says off (llama.cpp PR 21500), as `Tokenizer::from_gguf` does
            _ if set.get_str("tokenizer.ggml.model") == Some("gemma4") => true,
            None => tok.add_bos_id().is_some(),
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(bad(ADD_BOS, "expected a boolean")),
        };
        let eog = end_of_generation(tok, &eos, eot, eom);
        if eog.is_empty() {
            warnings.push(
                "no end-of-generation token in the model metadata or the vocabulary: generation stops only at max_tokens"
                    .to_owned(),
            );
        }
        Ok(Self {
            bos,
            eos,
            eot,
            eom,
            add_bos,
            eog,
            warnings,
        })
    }
}

fn bad(key: &'static str, reason: &'static str) -> TokError {
    TokError::BadSpecialToken { key, reason }
}

/// One id stored as a scalar. An array here is an error (the key names one token).
fn single(
    set: &GgufSet,
    key: &'static str,
    n: u64,
    warnings: &mut Vec<String>,
) -> Result<Option<u32>> {
    if matches!(set.get(key), Some(Value::Array(_))) {
        return Err(bad(key, "expected one token id, not an array"));
    }
    Ok(ids(set, key, n, warnings)?.first().copied())
}

/// The ids under `key`, a scalar or an array of non-negative integers. Ids outside `0..n` are skipped with a warning.
fn ids(set: &GgufSet, key: &'static str, n: u64, warnings: &mut Vec<String>) -> Result<Vec<u32>> {
    let items: Vec<&Value> = match set.get(key) {
        None => return Ok(Vec::new()),
        Some(Value::Array(a)) => a.iter().collect(),
        Some(v) => vec![v],
    };
    let mut out = Vec::with_capacity(items.len());
    for v in items {
        let Some(x) = v.as_u64() else {
            return Err(bad(key, "expected a non-negative integer token id"));
        };
        if x < n {
            // `x < n` and `n` is a vocabulary size, which fits in u32
            out.push(x as u32);
        } else {
            warnings.push(format!(
                "{key} = {x} is outside the vocabulary of {n} tokens: ignored"
            ));
        }
    }
    Ok(out)
}

/// Whether a vocabulary whose end-of-generation texts are those that `has` knows is a harmony one, in which `<|end|>` ends a message and
/// not the generation (`llama-vocab.cpp:2960-3020`; o200k_harmony, solar-open): a call marker, and a return or a flush marker.
pub(crate) fn is_harmony(has: impl Fn(&str) -> bool) -> bool {
    (has("<|call|>") || has("<|calls|>")) && (has("<|return|>") || has("<|flush|>"))
}

/// Whether the token whose text is `text` exists and is in `set`.
fn in_set(tok: &Tokenizer, set: &BTreeSet<u32>, text: &str) -> bool {
    tok.token_id(text).is_some_and(|id| set.contains(&id))
}

/// Metadata ids and the text list, then llama.cpp's two text workarounds (`llama-vocab.cpp`, after the list): `<|end|>`
/// is not end-of-generation when a return/call marker and a call/flush marker are present (o200k_harmony, solar-open),
/// and `</s>` is not when `<|tool_response>` is (gemma4, paddleocr).
fn end_of_generation(tok: &Tokenizer, eos: &[u32], eot: Option<u32>, eom: Option<u32>) -> Vec<u32> {
    let mut set: BTreeSet<u32> = eos.iter().copied().chain(eot).chain(eom).collect();
    for text in EOG_TEXTS {
        if let Some(id) = tok.token_id(text) {
            set.insert(id);
        }
    }
    if is_harmony(|text| in_set(tok, &set, text))
        && let Some(id) = tok.token_id("<|end|>")
    {
        set.remove(&id);
    }
    if in_set(tok, &set, "<|tool_response>")
        && let Some(id) = tok.token_id("</s>")
    {
        set.remove(&id);
    }
    set.into_iter().collect()
}

#[cfg(test)]
mod harmony_tests {
    use super::is_harmony;

    // covers S02-R020
    #[test]
    fn a_harmony_vocabulary_has_a_call_and_an_end_of_its_own() {
        for (texts, harmony) in [
            (&["<|return|>", "<|call|>"][..], true),
            (&["<|calls|>", "<|flush|>"], true),
            (&["<|call|>", "<|end|>"], false),
            (&["<|return|>", "<|flush|>"], false),
            (&[], false),
        ] {
            assert_eq!(is_harmony(|t| texts.contains(&t)), harmony, "{texts:?}");
        }
    }
}
