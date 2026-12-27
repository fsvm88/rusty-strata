//! The checked tensor view (S01-R035, ADR 0059): the shape rules as pure functions, then on a file.
#![allow(missing_docs)]

use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{Dims, GgmlType, GgufError, GgufSet, check_shape};

const TYPES: [GgmlType; 27] = [
    GgmlType::F32,
    GgmlType::F16,
    GgmlType::Bf16,
    GgmlType::I32,
    GgmlType::Q4_0,
    GgmlType::Q4_1,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q8_0,
    GgmlType::Q2K,
    GgmlType::Q3K,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Iq1S,
    GgmlType::Iq1M,
    GgmlType::Iq2Xxs,
    GgmlType::Iq2Xs,
    GgmlType::Iq2S,
    GgmlType::Iq3Xxs,
    GgmlType::Iq3S,
    GgmlType::Iq4Nl,
    GgmlType::Iq4Xs,
    GgmlType::Mxfp4,
    GgmlType::Q2_0,
    GgmlType::Pq2_0,
    GgmlType::Ptq1_0,
];

// covers S01-R035, S26-R003
#[test]
fn each_rule_accepts_its_dims_and_no_others() {
    use Dims::{Count, Exact, Padded, PaddedOrFlat};
    // stored, wanted, and which of Exact, Padded, PaddedOrFlat, Count take it
    let cases: [(&[u64], &[u64], [bool; 4]); 15] = [
        (&[64, 32], &[64, 32], [true, true, true, true]),
        (&[64, 32, 1, 1], &[64, 32], [false, true, true, true]),
        (&[64], &[64, 1], [false, true, true, true]),
        (&[64, 1, 1], &[64, 1], [false, true, true, true]),
        (&[32, 64], &[64, 32], [false, false, false, true]),
        (&[64, 33], &[64, 32], [false, false, false, false]),
        (&[64, 32, 2], &[64, 32], [false, false, false, false]),
        (&[64, 32, 8], &[64, 32, 8], [true, true, true, true]),
        (&[64, 256], &[64, 32, 8], [false, false, true, true]),
        (&[128, 128], &[64, 32, 8], [false, false, false, true]),
        (&[4, 1, 128], &[512], [false, false, false, true]),
        (&[64, 32, 8, 1], &[64, 32, 8], [false, true, true, true]),
        (&[64, 32], &[64, 32, 8], [false, false, false, false]),
        // a one in the middle is not padding
        (&[64, 1, 32], &[64, 32], [false, false, false, true]),
        // a product that overflows matches nothing by count, not even itself
        (&[u64::MAX, 2], &[u64::MAX, 2], [true, true, true, false]),
    ];
    for (found, want, takes) in cases {
        for (rule, takes) in [Exact, Padded, PaddedOrFlat, Count].into_iter().zip(takes) {
            assert_eq!(
                rule.accept(found, want),
                takes,
                "{rule:?}: {found:?} as {want:?}"
            );
        }
    }
    // a flat stack whose size overflows is not a match
    assert!(!PaddedOrFlat.accept(&[64, 0], &[64, 1 << 63, 2]));
}

// covers S01-R035
#[test]
fn every_type_is_measured_in_whole_blocks() {
    for ty in TYPES {
        let (block, bytes) = (ty.block_elems(), ty.block_bytes());
        assert_eq!(ty.row_bytes(3 * block), Some(3 * bytes), "{}", ty.name());
        let dims = [3 * block as u64, 5, 2];
        let len = 30 * bytes;
        let row = check_shape("t", (ty, &dims, len), &dims, Dims::Exact).unwrap();
        assert_eq!(row, 3 * bytes, "{}", ty.name());
        for wrong in [len - 1, len + 1, 0] {
            let e = check_shape("t", (ty, &dims, wrong), &dims, Dims::Exact).unwrap_err();
            assert!(
                matches!(e, GgufError::WrongLength { found, want, .. } if found == wrong && want == len),
                "{}: {e}",
                ty.name()
            );
        }
        if block > 1 {
            assert_eq!(ty.row_bytes(3 * block + 1), None, "{}", ty.name());
            let dims = [3 * block as u64 + 1, 5];
            let e = check_shape("t", (ty, &dims, len), &dims, Dims::Exact).unwrap_err();
            assert!(
                matches!(e, GgufError::RowNotBlockMultiple { .. }),
                "{}: {e}",
                ty.name()
            );
        }
    }
}

// covers S01-R035
#[test]
fn sizes_that_overflow_are_errors_not_wrapped_lengths() {
    assert_eq!(GgmlType::F32.row_bytes(usize::MAX), None);
    for dims in [
        vec![1 << 62, 1],
        vec![4, 1 << 62],
        vec![4, u64::MAX, 2],
        vec![],
    ] {
        let e = check_shape("t", (GgmlType::F32, &dims, 0), &dims, Dims::Exact).unwrap_err();
        assert!(matches!(e, GgufError::BadDims { .. }), "{dims:?}: {e}");
    }
}

/// A file of one `F32` tensor `m` (`[4, 6]`, the values 0..24) and one `Q8_0` tensor `q` (`[32, 2]`).
fn file() -> GgufSet {
    let m = (0..24).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let spec = |name: &str, dims: &[u64], ty, data| TensorSpec {
        name: name.into(),
        dims: dims.to_vec(),
        ty,
        data,
    };
    let tensors = [
        spec("m", &[4, 6], GgmlType::F32, m),
        spec("q", &[32, 2], GgmlType::Q8_0, vec![0; 68]),
    ];
    GgufSet::from_bytes(write_gguf(&[], &tensors, 32)).unwrap()
}

// covers S01-R035
#[test]
fn a_view_of_a_file_has_the_tensors_rows() {
    let set = file();
    let m = set.view("m", &[4, 6], Dims::Exact).unwrap();
    assert_eq!((m.ty, m.row_bytes, m.data.len()), (GgmlType::F32, 16, 96));
    let (a, b) = m.split_rows(2).unwrap();
    assert_eq!(
        a.to_f32().unwrap(),
        (0..8).map(|i| i as f32).collect::<Vec<_>>()
    );
    assert_eq!(
        b.to_f32().unwrap(),
        (8..24).map(|i| i as f32).collect::<Vec<_>>()
    );
    assert!(
        m.split_rows(6)
            .is_some_and(|(_, rest)| rest.data.is_empty())
    );
    assert!(m.split_rows(7).is_none());
    assert!(m.split_rows(usize::MAX).is_none());

    assert_eq!(set.values("m", 24).unwrap(), m.to_f32().unwrap());
    let q = set.view("q", &[32, 2], Dims::Padded).unwrap();
    assert_eq!((q.ty, q.row_bytes), (GgmlType::Q8_0, 34));
    assert_eq!(set.values("q", 64).unwrap(), vec![0.0; 64]);
}

// covers S01-R035
#[test]
fn a_refused_view_names_the_tensor() {
    let set = file();
    let text = |r: Result<Vec<f32>, GgufError>| r.unwrap_err().to_string();
    assert_eq!(text(set.values("gone", 4)), "no tensor named `gone`");
    assert_eq!(
        text(set.values("m", 23)),
        "tensor m: expected dims [23], found [4, 6]"
    );
    let e = set.view("m", &[6, 4], Dims::PaddedOrFlat).unwrap_err();
    assert_eq!(
        e.to_string(),
        "tensor m: expected dims [6, 4], found [4, 6]"
    );
}
