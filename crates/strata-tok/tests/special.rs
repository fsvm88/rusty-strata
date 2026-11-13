//! S02-R020..R023 on synthetic tokenizers: special-token metadata, the end-of-generation set, the missing-EOS case,
//! llama-style `</s>`, the Qwen shape (with FIM tokens that are deliberately not end-of-generation), and hostile values.
#![allow(missing_docs)]

use strata_gguf::{GgufSet, Value, writer::write_gguf};
use strata_tok::{SpecialTokens, TokError, Tokenizer, byte_to_char};

const EOS: &str = "tokenizer.ggml.eos_token_id";
const EOS_IDS: &str = "tokenizer.ggml.eos_token_ids";
const BOS: &str = "tokenizer.ggml.bos_token_id";
const EOT: &str = "tokenizer.ggml.eot_token_id";
const EOM: &str = "tokenizer.ggml.eom_token_id";
const ADD_BOS: &str = "tokenizer.ggml.add_bos_token";

/// A GPT-2 style vocabulary: 256 byte tokens, then `extra` as CONTROL tokens (ids 256, 257, ...). The metadata in
/// `meta` is added to the tokenizer keys.
fn load(extra: &[&str], meta: Vec<(&str, Value)>) -> (GgufSet, Tokenizer) {
    let mut tokens: Vec<Value> = (0..=255u8)
        .map(|b| Value::Str(byte_to_char(b).to_string()))
        .collect();
    tokens.extend(extra.iter().map(|t| Value::Str((*t).to_owned())));
    let mut types: Vec<Value> = vec![Value::U32(1); 256];
    types.extend(extra.iter().map(|_| Value::U32(3)));
    let mut kv: Vec<(String, Value)> = vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
        ("tokenizer.ggml.token_type".into(), Value::Array(types)),
        ("tokenizer.ggml.merges".into(), Value::Array(vec![])),
    ];
    kv.extend(meta.into_iter().map(|(k, v)| (k.to_owned(), v)));
    let set = GgufSet::from_bytes(write_gguf(&kv, &[], 32)).expect("synthetic GGUF");
    let tok = Tokenizer::from_gguf(&set).expect("synthetic tokenizer");
    (set, tok)
}

fn special(extra: &[&str], meta: Vec<(&str, Value)>) -> (SpecialTokens, Tokenizer) {
    let (set, tok) = load(extra, meta);
    let s = SpecialTokens::from_gguf(&set, &tok).expect("special tokens");
    (s, tok)
}

// covers S02-R020
// covers S02-R021
#[test]
fn eos_only_is_the_stop_set() {
    let (s, _) = special(&["<|done|>"], vec![(EOS, Value::U32(256))]);
    assert_eq!(s.eos, vec![256]);
    assert_eq!(s.eog, vec![256]);
    assert_eq!(s.bos, None);
    assert_eq!(s.eot, None);
    assert_eq!(s.eom, None);
    assert!(!s.add_bos);
    assert!(s.warnings.is_empty(), "{:?}", s.warnings);
    assert!(s.is_eog(256) && !s.is_eog(0));
}

// covers S02-R020
// covers S02-R021
#[test]
fn several_end_ids_from_array_eos_eot_and_eom() {
    let meta = vec![
        (EOS, Value::Array(vec![Value::U32(256), Value::U32(257)])),
        (
            EOS_IDS,
            Value::Array(vec![Value::U32(257), Value::U32(258)]),
        ),
        (EOT, Value::U32(259)),
        (EOM, Value::U32(260)),
        (BOS, Value::U32(261)),
    ];
    let (s, _) = special(&["<a>", "<b>", "<c>", "<d>", "<e>", "<f>"], meta);
    assert_eq!(
        s.eos,
        vec![256, 257, 258],
        "duplicates removed, file order kept"
    );
    assert_eq!(s.eot, Some(259));
    assert_eq!(s.eom, Some(260));
    assert_eq!(s.bos, Some(261));
    assert_eq!(s.eog, vec![256, 257, 258, 259, 260]);
    assert!(s.warnings.is_empty(), "{:?}", s.warnings);
}

// covers S02-R022
#[test]
fn missing_eos_gives_an_empty_set_and_a_warning() {
    let (s, _) = special(&["<|plain|>"], vec![]);
    assert!(s.eos.is_empty());
    assert!(s.eog.is_empty());
    assert_eq!(s.warnings.len(), 1, "{:?}", s.warnings);
    assert!(s.warnings[0].contains("max_tokens"), "{:?}", s.warnings);
}

// covers S02-R021
#[test]
fn llama_style_end_of_sequence_is_found_by_its_text() {
    // no eos key: llama.cpp's text list still finds `</s>`
    let (s, _) = special(&["<s>", "</s>"], vec![(BOS, Value::U32(256))]);
    assert_eq!(s.bos, Some(256));
    assert!(s.eos.is_empty());
    assert_eq!(s.eog, vec![257]);
    // with the key, the same id
    let (s, _) = special(
        &["<s>", "</s>"],
        vec![(BOS, Value::U32(256)), (EOS, Value::U32(257))],
    );
    assert_eq!(s.eos, vec![257]);
    assert_eq!(s.eog, vec![257]);
    assert!(s.warnings.is_empty(), "{:?}", s.warnings);
}

// covers S02-R021
#[test]
fn qwen_shape_stops_on_endoftext_and_im_end_only() {
    // FIM and repo/file tokens are present in the vocabulary, as in the real Qwen3.6 file; they are not end-of-generation
    // here (deliberate: the stop set of the Qwen path is unchanged, see S02-R021)
    let extra = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|fim_pad|>",
        "<|file_sep|>",
        "<|repo_name|>",
    ];
    let (s, tok) = special(&extra, vec![(BOS, Value::U32(256)), (EOS, Value::U32(258))]);
    assert_eq!(s.eog, vec![256, 258]);
    assert_eq!(tok.token_id("<|fim_pad|>"), Some(259));
    assert!(!s.is_eog(259) && !s.is_eog(260) && !s.is_eog(261));
}

// covers S02-R021
#[test]
fn o200k_harmony_drops_end_only_with_return_and_call() {
    let (s, _) = special(&["<|return|>", "<|call|>", "<|end|>"], vec![]);
    assert_eq!(s.eog, vec![256, 257], "<|end|> removed by the workaround");
    let (s, _) = special(&["<|end|>"], vec![]);
    assert_eq!(s.eog, vec![256], "<|end|> alone stays");
    let (s, _) = special(&["<|calls|>", "<|flush|>", "<|end|>"], vec![]);
    assert_eq!(s.eog, vec![256, 257], "calls and flush also remove <|end|>");
}

// covers S02-R021
#[test]
fn tool_response_drops_end_of_sequence() {
    let (s, _) = special(&["</s>", "<|tool_response>"], vec![]);
    assert_eq!(s.eog, vec![257], "</s> removed next to <|tool_response>");
    let (s, _) = special(&["</s>"], vec![]);
    assert_eq!(s.eog, vec![256]);
}

// covers S02-R020
#[test]
fn out_of_range_ids_are_ignored_with_a_warning() {
    let (s, _) = special(&["<|done|>"], vec![(EOS, Value::U32(9999))]);
    assert!(s.eos.is_empty());
    assert!(s.eog.is_empty());
    assert!(
        s.warnings
            .iter()
            .any(|w| w.contains("outside the vocabulary")),
        "{:?}",
        s.warnings
    );
    assert!(
        s.warnings.iter().any(|w| w.contains("max_tokens")),
        "{:?}",
        s.warnings
    );
}

// covers S02-R020
#[test]
fn wrong_types_are_typed_errors() {
    let cases: Vec<(&str, Value)> = vec![
        (EOS, Value::Str("248046".into())),
        (EOS, Value::I32(-1)),
        (EOS, Value::Array(vec![Value::Array(vec![Value::U32(256)])])),
        (BOS, Value::Array(vec![Value::U32(256)])),
        (EOT, Value::Array(vec![Value::U32(256)])),
        (ADD_BOS, Value::U32(1)),
        (ADD_BOS, Value::Str("true".into())),
    ];
    for (key, value) in cases {
        let (set, tok) = load(&["<|done|>"], vec![(key, value)]);
        match SpecialTokens::from_gguf(&set, &tok) {
            Err(TokError::BadSpecialToken { key: k, .. }) => assert_eq!(k, key),
            other => panic!("{key}: expected BadSpecialToken, got {other:?}"),
        }
    }
}

// covers S02-R020
#[test]
fn add_bos_token_is_read_and_defaults_false() {
    let (s, _) = special(&["<|done|>"], vec![(ADD_BOS, Value::Bool(true))]);
    assert!(s.add_bos);
    let (s, _) = special(&["<|done|>"], vec![]);
    assert!(!s.add_bos);
}

/// Seeded values for the special-token keys, including hostile ones. The result must be a typed error or a set of
/// in-vocabulary ids; never a panic.
// covers S02-R023
#[test]
fn hostile_special_metadata_never_panics() {
    let shapes = |r: u64| -> Value {
        match r % 13 {
            0 => Value::U32(0),
            1 => Value::U32(256),
            2 => Value::U32(u32::MAX),
            3 => Value::I32(-5),
            4 => Value::I64(i64::MAX),
            5 => Value::U64(u64::MAX),
            6 => Value::F32(1.0),
            7 => Value::Str("256".into()),
            8 => Value::Bool(true),
            9 => Value::Array(vec![]),
            10 => Value::Array(vec![Value::Str("x".into())]),
            11 => Value::Array(vec![Value::Array(vec![Value::U32(1)])]),
            _ => Value::Array(vec![Value::U32(256), Value::I32(-1), Value::U32(257)]),
        }
    };
    let keys = [BOS, EOS, EOS_IDS, EOT, EOM, ADD_BOS];
    let mut state: u64 = 0x5EED_0002;
    for _ in 0..600 {
        let mut meta = Vec::new();
        for key in keys {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            if (state >> 60) & 1 == 0 {
                meta.push((key, shapes(state >> 33)));
            }
        }
        let (set, tok) = load(&["<|done|>", "<|x|>"], meta);
        match SpecialTokens::from_gguf(&set, &tok) {
            Ok(s) => {
                let n = tok.vocab_size() as u32;
                assert!(s.eog.iter().all(|&id| id < n));
                assert!(s.eos.iter().all(|&id| id < n));
                assert!(
                    s.eog.windows(2).all(|w| w[0] < w[1]),
                    "eog sorted and unique"
                );
            }
            Err(TokError::BadSpecialToken { .. }) => {}
            Err(e) => panic!("unexpected error kind: {e}"),
        }
    }
}

// covers S02-R007
#[test]
fn eog_and_harmony_texts_get_llama_cpp_s_attributes() {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
    let eog = tokens.len() as u32;
    tokens.push("</s>".to_owned());
    let tool = tokens.len() as u32;
    tokens.push("<|tool_response>".to_owned());
    let harm = tokens.len() as u32;
    tokens.push("<|message|>".to_owned());
    let mut types = vec![1i32; 256];
    types.push(1); // `</s>` is NORMAL in the file
    types.push(4); // `<|tool_response>` is USER_DEFINED
    types.push(1); // `<|message|>` is NORMAL
    let t = Tokenizer::new(tokens, Vec::new(), Some(types), "qwen2").unwrap();
    assert!(t.is_special(eog) && t.is_special(tool) && t.is_special(harm));
    // EOG promotion: `</s>` becomes CONTROL, so only parse_special matches it
    assert_eq!(t.encode("</s>", true).unwrap(), vec![eog]);
    assert_ne!(t.encode("</s>", false).unwrap(), vec![eog]);
    // harmony: forced USER_DEFINED, always matched
    assert_eq!(t.encode("<|message|>", false).unwrap(), vec![harm]);
    // an EOG token that was USER_DEFINED loses the always-match (the CONTROL bit wins for parsing)
    assert_ne!(t.encode("<|tool_response>", false).unwrap(), vec![tool]);
}

// covers S02-R034
#[test]
fn a_bpe_byte_token_is_its_one_byte_and_a_special_keeps_its_text() {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_to_char(b).to_string()).collect();
    let byte = tokens.len() as u32;
    tokens.push("<0x41>".to_owned());
    let ctrl = tokens.len() as u32;
    tokens.push("<|中|>".to_owned());
    let mut types = vec![1i32; 256];
    types.push(6); // BYTE
    types.push(3); // CONTROL, outside the byte alphabet
    let t = Tokenizer::new(tokens, Vec::new(), Some(types), "qwen2").unwrap();
    assert_eq!(&*t.token_bytes(byte).unwrap(), b"A");
    assert_eq!(&*t.token_bytes(ctrl).unwrap(), "<|中|>".as_bytes());
    assert_eq!(t.decode(&[byte, ctrl]).unwrap(), "A<|中|>");
}
