//! The public HIP wrappers turn a sizing bug into `HipError::Invalid` instead of a device read/write past an
//! allocation (S11-R011). Each case passes a buffer that is one cell or one block too short.
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;
use strata_hip::HipError;

fn refused(r: Result<(), HipError>) -> bool {
    matches!(r, Err(HipError::Invalid(_)))
}

// covers S11-R011
#[test]
fn a_short_source_or_range_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    // 64 f32 values need 256 source bytes; a 32-float buffer used to be read past its end
    let short = hip.alloc(32 * 4).unwrap();
    let d = hip.alloc(2 * 4).unwrap();
    let qs = hip.alloc(32).unwrap();
    assert!(refused(hip.quantize_q8_0(&short, &d, &qs, 64)));
    assert!(refused(hip.quantize_q8_k(&short, &d, &qs, 256)));

    let src = hip.alloc(4).unwrap();
    let dst = hip.alloc(64).unwrap();
    assert!(refused(hip.copy_at(&src, &dst, 0, 4)));
    assert!(refused(hip.copy_at(&src, &dst, 8, 4)));
}

// covers S11-R011
#[test]
fn an_indexer_range_outside_its_buffers_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    let dim = 8;
    let raw = hip.alloc(dim * 4).unwrap(); // one cell
    let out = hip.alloc(dim * 4).unwrap();
    assert!(refused(hip.indexer_pool(&raw, 1, 1, dim, &out)));
    assert!(refused(hip.indexer_append_rows(&raw, &raw, 1, dim, 1)));

    let qn = hip.alloc(dim * 4).unwrap();
    let pooled = hip.alloc(dim * 4).unwrap();
    let scores = hip.alloc(8 * 4).unwrap();
    assert!(refused(
        hip.indexer_scores(&qn, &pooled, 2, 1, dim, &scores)
    ));
}
