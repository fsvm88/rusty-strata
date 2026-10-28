//! The public GGUF writer round-trips through the reader.
#![allow(missing_docs)]

use strata_gguf::writer::{TensorSpec, write_gguf};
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
