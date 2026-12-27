//! Focused regressions for host values that reach the HIP C ABI as `int`.
//! The row-geometry cases use exact, small allocations: an accepted call must not need a huge buffer to hide the bad launch.
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;
use strata_hip::{Hip, HipError};

fn refused(r: &Result<(), HipError>) -> bool {
    matches!(r, Err(HipError::Invalid(_)))
}

// covers S11-R011: the last row's cell count, not just each argument separately, must fit the C `int`
#[test]
fn indexer_row_geometry_refuses_a_last_cell_past_c_int() {
    let Some(hip) = hip_or_skip() else { return };
    let dim = 8usize;
    let last = i32::MAX as usize;
    let ratio = last;
    // Two query rows, one pooled block and one score per row are enough for the host-side geometry checks.
    let qn = hip.alloc(2 * dim * 4).unwrap();
    let pooled = hip.alloc(dim * 4).unwrap();
    let scores = hip.alloc(2 * 4).unwrap();
    let call =
        |cells0| hip.indexer_scores_rows(&qn, &pooled, (cells0, ratio, 2), (1, dim), &scores, 1);
    // The last row at i32::MAX is valid and launches with these same small buffers.
    call(last - 1).expect("the last representable row");
    hip.sync().unwrap();
    // cells0 + rows - 1 is i32::MAX + 1. The block count is still one, so the old wrapper reached C and returned success
    // without a valid launch rather than refusing the geometry.
    let r = call(last);
    let sync = hip.sync();
    assert!(
        refused(&r),
        "the row ending at i32::MAX + 1 was accepted: {r:?}; sync={sync:?}"
    );
}

// covers S11-R011: the adjacent QSA row wrapper has the same last-row geometry and must refuse it too
#[test]
fn qsa_row_geometry_refuses_a_last_cell_past_c_int() {
    let Some(hip) = hip_or_skip() else { return };
    let last = i32::MAX as usize;
    let scores = hip.alloc(2 * 4).unwrap();
    let cells = hip.alloc(2 * 4).unwrap();
    let r = hip.qsa_select_rows(&scores, &cells, (last, last, 1, 2), 1);
    let sync = hip.sync();
    assert!(
        refused(&r),
        "QSA accepted a row ending at i32::MAX + 1: {r:?}; sync={sync:?}"
    );
}

// covers S11-R011: the setter stores the value that attention_split later casts to C `int`
#[test]
fn matrix_core_row_threshold_is_clamped_before_the_c_cast() {
    let Some(hip) = hip_or_skip() else { return };
    let last = i32::MAX as usize;
    let mut wrong = Vec::new();
    for (input, want) in [
        (0, 1),
        (1, 1),
        (last, last),
        (last + 1, last),
        ((1usize << 32) + 1, last),
        (usize::MAX, last),
    ] {
        hip.set_attn_matrix_core_rows(input);
        let got = hip.attn_matrix_core_rows();
        if got != want {
            wrong.push(format!("setting {input}: got {got}, want {want}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// covers S11-R011: a capacity query returns its invalid sentinel instead of truncating 2^32 + 1 to a valid C `int`
#[test]
fn group_tile_capacity_does_not_truncate_a_huge_input() {
    if !Hip::is_built() {
        eprintln!("SKIP: the real HIP backend is not built");
        return;
    }
    let cut = 1usize << 32;
    assert!(Hip::group_max_tiles(1, 1) > 0, "valid baseline");
    let huge = (
        Hip::group_max_tiles(cut + 1, 1),
        Hip::group_max_tiles(1, cut + 1),
    );
    assert_eq!(
        huge,
        (0, 0),
        "n_pairs and experts were truncated to one: {huge:?}"
    );
}

// covers S11-R011: a shape whose size does not fit is a refusal, in debug builds too
#[test]
fn a_huge_stream_width_is_refused_by_the_sum_and_inject_launch() {
    if !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().unwrap();
    let b = hip.alloc(256).unwrap();
    for (e, h) in [(usize::MAX, 2), (usize::MAX / 2 + 1, 1), (12, 1)] {
        let r = hip.hc_sum_inject(&b, &b, e, h, &b, &b, &b, 4);
        assert!(
            matches!(r, Err(strata_hip::HipError::Invalid(_))),
            "{e} x {h}"
        );
    }
}
