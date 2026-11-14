//! The public GGUF writer round-trips through the reader.
#![allow(missing_docs)]

use strata_gguf::writer::{TensorSpec, write_gguf, write_gguf_with_array_types};
use strata_gguf::{GgmlType, GgufFile, Value};

// covers S01-R024
#[test]
fn written_files_read_back_identically() {
    let kv = vec![
        ("general.architecture".to_owned(), Value::Str("test".into())),
        ("a.u32".to_owned(), Value::U32(7)),
        ("a.f32".to_owned(), Value::F32(0.5)),
        (
            "a.arr".to_owned(),
            Value::Array(vec![Value::U32(1), Value::U32(2)]),
        ),
        (
            "a.strs".to_owned(),
            Value::Array(vec![Value::Str("x".into())]),
        ),
        ("a.empty".to_owned(), Value::Array(vec![])),
        ("a.bool".to_owned(), Value::Bool(true)),
    ];
    let t1 = TensorSpec {
        name: "w1".into(),
        dims: vec![64, 2],
        ty: GgmlType::Q8_0,
        data: (0..(2 * 2 * 34)).map(|i| i as u8).collect(),
    };
    let t2 = TensorSpec {
        name: "w2".into(),
        dims: vec![4],
        ty: GgmlType::F32,
        data: [1f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect(),
    };
    for align in [32u64, 64] {
        let bytes = write_gguf(&kv, &[t1.clone(), t2.clone()], align);
        let g = GgufFile::from_bytes(bytes).unwrap();
        assert_eq!(g.alignment(), align);
        for (k, v) in &kv {
            assert_eq!(g.get(k), Some(v), "{k}");
        }
        assert_eq!(
            g.tensor_data(g.tensor("w1").unwrap()).unwrap(),
            &t1.data[..]
        );
        assert_eq!(
            g.tensor_data(g.tensor("w2").unwrap()).unwrap(),
            &t2.data[..]
        );
        assert_eq!(g.tensor("w1").unwrap().ty, GgmlType::Q8_0);
    }
}

// covers S01-R024
#[test]
#[should_panic(expected = "duplicate metadata key")]
fn a_duplicate_metadata_key_is_a_caller_bug() {
    let _ = write_gguf(
        &[
            ("a".to_owned(), Value::U32(1)),
            ("a".to_owned(), Value::U32(2)),
        ],
        &[],
        32,
    );
}

// covers S01-R024
#[test]
#[should_panic(expected = "duplicate tensor name")]
fn a_duplicate_tensor_name_is_a_caller_bug() {
    let t = TensorSpec {
        name: "w".into(),
        dims: vec![4],
        ty: GgmlType::F32,
        data: vec![0; 16],
    };
    let _ = write_gguf(&[], &[t.clone(), t], 32);
}

// covers S01-R024
#[test]
#[should_panic(expected = "general.alignment")]
fn a_conflicting_alignment_key_would_make_an_unreadable_file() {
    let _ = write_gguf(&[("general.alignment".to_owned(), Value::U32(64))], &[], 32);
}

// covers S01-R024
#[test]
#[should_panic(expected = "power of two")]
fn a_non_power_of_two_alignment_is_refused() {
    let _ = write_gguf(&[], &[], 48);
}

// covers S01-R024
#[test]
fn a_declared_alignment_of_the_same_value_is_written_once() {
    let bytes = write_gguf(&[("general.alignment".to_owned(), Value::U32(64))], &[], 64);
    let g = GgufFile::from_bytes(bytes).unwrap();
    assert_eq!(g.alignment(), 64);
    assert_eq!(
        g.metadata()
            .iter()
            .filter(|(k, _)| k == "general.alignment")
            .count(),
        1,
        "the writer must not append a second key"
    );
}

// covers S01-R024
#[test]
#[should_panic(expected = "innermost dimension")]
fn a_row_that_is_not_a_whole_number_of_blocks_is_a_caller_bug() {
    // the product (4 x 8 = 32) is one Q8_0 block, but the reader derives each row from `dims[0]` = 4 and refuses it:
    // the writer must not produce a file its own reader calls damaged
    let t = TensorSpec {
        name: "w".into(),
        dims: vec![4, 8],
        ty: GgmlType::Q8_0,
        data: vec![0; 34],
    };
    let _ = write_gguf(&[], &[t], 32);
}

// covers S01-R024
#[test]
#[should_panic(expected = "every dimension must be positive")]
fn a_zero_dimension_is_a_caller_bug() {
    // the reader refuses `ne0 == 0` (and any zero dimension); 0 passed the block checks (`0 % 32 == 0`)
    let _ = write_gguf(
        &[],
        &[TensorSpec {
            name: "a".into(),
            dims: vec![32, 0],
            ty: GgmlType::Q8_0,
            data: vec![],
        }],
        32,
    );
}

// covers S01-R024
#[test]
#[should_panic(expected = "do not match its dimensions")]
fn a_tensor_whose_data_is_short_for_its_dims_is_a_caller_bug() {
    // the layout came from `data.len()`, so the reader took padding and the next tensor's bytes as this one's weights
    let _ = write_gguf(
        &[],
        &[TensorSpec {
            name: "a".into(),
            dims: vec![32],
            ty: GgmlType::F32,
            data: vec![0; 4],
        }],
        32,
    );
}

// covers S01-R024
#[test]
fn an_empty_array_can_declare_its_element_type() {
    let kv = vec![("a.empty".to_owned(), Value::Array(vec![]))];
    let f64_bytes = write_gguf_with_array_types(&kv, &[], 32, &[("a.empty", 12)]);
    // header 24 bytes, key (u64 len + "a.empty"), value type u32 = 9 (array), then the element type u32 = 12 (f64)
    let at = 24 + 8 + "a.empty".len();
    assert_eq!(
        u32::from_le_bytes(f64_bytes[at..at + 4].try_into().unwrap()),
        9,
        "the metadata value type is ARRAY"
    );
    assert_eq!(
        u32::from_le_bytes(f64_bytes[at + 4..at + 8].try_into().unwrap()),
        12,
        "the declared element type is F64"
    );
    let g = GgufFile::from_bytes(f64_bytes.clone()).unwrap();
    assert_eq!(g.get("a.empty"), Some(&Value::Array(vec![])));
    // the reader accepts it, and writing again with the same declaration is byte-identical
    assert_eq!(
        f64_bytes,
        write_gguf_with_array_types(&kv, &[], 32, &[("a.empty", 12)])
    );
    // the old default (U32) is a different file, so the declaration is not silently ignored
    let default = write_gguf(&kv, &[], 32);
    assert_eq!(
        u32::from_le_bytes(default[at + 4..at + 8].try_into().unwrap()),
        4
    );
    assert_ne!(f64_bytes, default);
}

// covers S01-R024
#[test]
#[should_panic(expected = "does not match the elements")]
fn a_declared_type_for_a_non_empty_array_must_match() {
    let _ = write_gguf_with_array_types(
        &[("a".to_owned(), Value::Array(vec![Value::U32(1)]))],
        &[],
        32,
        &[("a", 10)],
    );
}

// covers S01-R024
#[test]
#[should_panic(expected = "not a scalar GGUF type")]
fn an_empty_array_type_must_be_a_scalar_gguf_type() {
    let _ = write_gguf_with_array_types(
        &[("a".to_owned(), Value::Array(vec![]))],
        &[],
        32,
        &[("a", 9)],
    );
}

// covers S01-R024
#[test]
#[should_panic(expected = "one element type")]
fn a_mixed_array_is_a_caller_bug() {
    // the length prefix takes the first element's type; a mixed array used to write a file its own reader calls
    // truncated
    let _ = write_gguf(
        &[(
            "a.mixed".to_owned(),
            Value::Array(vec![Value::U32(1), Value::U64(2)]),
        )],
        &[],
        32,
    );
}

// covers S01-R024
#[test]
#[should_panic(expected = "cannot be nested")]
fn a_nested_array_is_a_caller_bug() {
    let _ = write_gguf(
        &[(
            "a.nested".to_owned(),
            Value::Array(vec![Value::Array(vec![Value::U32(1)])]),
        )],
        &[],
        32,
    );
}
