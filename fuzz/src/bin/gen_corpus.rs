//! Writes the seed corpora for the fuzz targets (run once from `fuzz/`: `cargo +nightly run --bin gen_corpus`).
//! The seeds are small valid inputs so coverage-guided fuzzing starts inside the parsers instead of on random bytes.

use std::fs;

use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value};

fn main() {
    let dir = std::path::Path::new("corpus");
    for target in ["gguf_parse", "tokenizer_vocab", "quant_blocks"] {
        fs::create_dir_all(dir.join(target)).unwrap();
    }

    // A readable set with a float and a quantised tensor: the target walks the directory, the data slices and one
    // dequantised row per tensor.
    let f32_data: Vec<u8> = (0..64)
        .flat_map(|i| ((i as f32) * 0.5).to_le_bytes())
        .collect();
    let q8_data = vec![0u8; 34 * 2];
    let ts = vec![
        TensorSpec {
            name: "w.f32".into(),
            dims: vec![64],
            ty: GgmlType::F32,
            data: f32_data,
        },
        TensorSpec {
            name: "w.q8".into(),
            dims: vec![64],
            ty: GgmlType::Q8_0,
            data: q8_data,
        },
    ];
    let kv = vec![
        ("general.architecture".to_owned(), Value::Str("fuzz".into())),
        ("general.name".to_owned(), Value::Str("seed".into())),
        ("fuzz.block_count".to_owned(), Value::U32(1)),
    ];
    fs::write(dir.join("gguf_parse/seed.gguf"), write_gguf(&kv, &ts, 32)).unwrap();

    // The 256 byte tokens of a byte-level BPE vocabulary plus two specials.
    let mut tokens: Vec<Value> = (0..=255u8)
        .map(|b| Value::Str(strata_tok::byte_to_char(b).to_string()))
        .collect();
    tokens.push(Value::Str("<|endoftext|>".into()));
    tokens.push(Value::Str("<|im_start|>".into()));
    let mut types: Vec<Value> = vec![Value::U32(1); 256];
    types.extend([Value::U32(3), Value::U32(4)]);
    let kv = vec![
        ("tokenizer.ggml.model".to_owned(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".to_owned(), Value::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".to_owned(), Value::Array(tokens)),
        ("tokenizer.ggml.token_type".to_owned(), Value::Array(types)),
        ("tokenizer.ggml.merges".to_owned(), Value::Array(vec![])),
        ("tokenizer.ggml.eos_token_id".to_owned(), Value::U32(256)),
        (
            "tokenizer.ggml.add_bos_token".to_owned(),
            Value::Bool(false),
        ),
        ("general.architecture".to_owned(), Value::Str("fuzz".into())),
    ];
    fs::write(
        dir.join("tokenizer_vocab/seed.gguf"),
        write_gguf(&kv, &[], 32),
    )
    .unwrap();

    // One block of every dequantisable type, tagged with its type id.
    for id in 0..=30u32 {
        let Ok(ty) = GgmlType::from_id(id) else {
            continue;
        };
        let mut bytes = vec![ty.id() as u8];
        bytes.extend(vec![0xA5u8; ty.block_bytes()]);
        fs::write(dir.join(format!("quant_blocks/type-{}", ty.name())), bytes).unwrap();
    }
}
