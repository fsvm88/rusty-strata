//! Checksums of the generated lookup tables, computed independently from ggml-common.h (S01-R020).

use crate::tables::*;

fn fnv(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

// covers S01-R020
#[test]
fn tables_match_checksums_computed_independently_from_ggml_common_h() {
    // FNV-1a over little-endian entries, computed by a separate script directly from ggml-common.h
    assert_eq!(fnv(KMASK_IQ2XS.iter().copied()), 0x0af7003a53c25e16);
    assert!(
        KMASK_IQ2XS.iter().enumerate().all(|(j, &m)| m == 1 << j),
        "dequant relies on kmask[j] == 1 << j"
    );
    assert_eq!(fnv(KSIGNS_IQ2XS.iter().copied()), 0xf19ba8f8c3292ba5);
    assert_eq!(
        fnv(IQ2XXS_GRID.iter().flat_map(|v| v.to_le_bytes())),
        0xbb4ee025b5ac6e8e
    );
    assert_eq!(
        fnv(IQ2XS_GRID.iter().flat_map(|v| v.to_le_bytes())),
        0xc9b1ee61e79909bd
    );
    assert_eq!(
        fnv(IQ2S_GRID.iter().flat_map(|v| v.to_le_bytes())),
        0x123edd38a3b62b90
    );
    assert_eq!(
        fnv(IQ3S_GRID.iter().flat_map(|v| v.to_le_bytes())),
        0xfa37020c25b44829
    );
    assert_eq!(
        fnv(IQ3XXS_GRID.iter().flat_map(|v| v.to_le_bytes())),
        0xdfa5dc83d6a155d5
    );
    assert_eq!(
        fnv(IQ1S_GRID.iter().flat_map(|v| v.to_le_bytes())),
        0x6703ed863501ae2e
    );
    assert_eq!(
        fnv(KVALUES_IQ4NL.iter().map(|&v| v as u8)),
        0x055d06d2d8fa0f75
    );
    assert_eq!(IQ1S_GRID.len(), 2048);
}
