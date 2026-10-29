//! S17-R007 (quant types): every type S01 specifies has block geometry matching S01, a dequant path and a
//! product path (integer kernel or dequantise-then-dot); any other ggml id is a typed error naming the id.
#![allow(missing_docs)]

use strata_engine::linear::Matrix;
use strata_gguf::vecdot::has_kernel;
use strata_gguf::{GgmlType, GgufError, dequantize_row};

/// (id, type, elems per block, bytes per block) as written in S01's block-format table and R021-R023.
const S01_TYPES: [(u32, GgmlType, usize, usize); 15] = [
    (0, GgmlType::F32, 1, 4),
    (1, GgmlType::F16, 1, 2),
    (30, GgmlType::Bf16, 1, 2),
    (8, GgmlType::Q8_0, 32, 34),
    (12, GgmlType::Q4K, 256, 144),
    (13, GgmlType::Q5K, 256, 176),
    (14, GgmlType::Q6K, 256, 210),
    (16, GgmlType::Iq2Xxs, 256, 66),
    (18, GgmlType::Iq3Xxs, 256, 98),
    (20, GgmlType::Iq4Nl, 32, 18),
    (21, GgmlType::Iq3S, 256, 110),
    (22, GgmlType::Iq2S, 256, 82),
    (23, GgmlType::Iq4Xs, 256, 136),
    (29, GgmlType::Iq1M, 256, 56),
    (42, GgmlType::Q2_0, 64, 18),
];

// covers S17-R007
#[test]
fn s01_types_have_spec_geometry_and_are_the_only_supported_ids() {
    for &(id, ty, be, bb) in &S01_TYPES {
        assert_eq!(GgmlType::from_id(id).unwrap(), ty, "id {id}");
        assert_eq!(ty.id(), id, "{ty:?} maps back to its id");
        assert_eq!((ty.block_elems(), ty.block_bytes()), (be, bb), "{ty:?}");
    }
    // exactly the S01 set is accepted; every other id in the ggml range is a typed error naming the id
    let spec_ids: Vec<u32> = S01_TYPES.iter().map(|t| t.0).collect();
    for id in 0..=63u32 {
        match GgmlType::from_id(id) {
            Ok(ty) => assert!(spec_ids.contains(&id), "id {id} ({ty:?}) is not in S01"),
            Err(e) => {
                assert!(!spec_ids.contains(&id), "S01 id {id} was rejected");
                assert!(
                    matches!(e, GgufError::UnknownType { id: got, .. } if got == id),
                    "id {id}: {e:?}"
                );
                assert!(
                    e.to_string().contains(&id.to_string()),
                    "message must name id {id}: {e}"
                );
            }
        }
    }
}

// covers S17-R007
#[test]
fn qwen36_census_types_have_integer_kernels() {
    // ids 12, 13, 14, 16, 18, 23 (Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ3_XXS, IQ4_XS) from the Qwen3.6 IQ2_M census (S17 facts)
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq4Xs,
    ] {
        assert!(has_kernel(ty), "{ty:?} must have an integer dot kernel");
    }
}

// covers S17-R007
#[test]
fn every_s01_type_dequantises_and_multiplies_zero_blocks() {
    // 256 is a whole number of blocks for every S01 type (block sizes 1, 32, 64, 256).
    let (rows, cols) = (2usize, 256usize);
    let x = vec![1.0f32; cols];
    for &(_, ty, be, bb) in &S01_TYPES {
        let zeros = vec![0u8; rows * (cols / be) * bb];

        let mut out = vec![f32::NAN; cols];
        dequantize_row(ty, &zeros[..cols / be * bb], &mut out)
            .unwrap_or_else(|e| panic!("{ty:?}: dequant failed: {e}"));
        assert!(
            out.iter().all(|v| *v == 0.0),
            "{ty:?}: zero blocks must dequantise to zero"
        );

        let m = Matrix::new(&zeros, ty, rows, cols)
            .unwrap_or_else(|e| panic!("{ty:?}: matrix rejected: {e}"));
        let mut y = vec![f32::NAN; rows];
        m.matvec(&x, &mut y);
        assert!(
            y.iter().all(|v| *v == 0.0),
            "{ty:?}: zero weights must give zero products"
        );
    }
}
