//! S26-R006: the indexer's choice of cells is the reference's `top_k`, whatever the scores look like.
#![allow(missing_docs)]

use strata_engine::nemochonk::best_cells;
use strata_reference::routing::top_k;

fn check(scores: &[f32], k: usize) {
    let mut want = top_k(scores, k);
    want.sort_unstable();
    assert_eq!(
        best_cells(scores, k),
        want,
        "{} cells, {k} kept",
        scores.len()
    );
}

fn series(n: usize, of: impl Fn(f32) -> f32) -> Vec<f32> {
    let mut s = 1u64;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            of((s >> 40) as f32 / 16_777_216.0)
        })
        .collect()
}

// covers S26-R006
#[test]
fn the_best_cells_are_the_reference_order_s() {
    for n in [1, 2, 9, 300, 5000] {
        for k in [1, 2, 8, 299, 2048] {
            check(&series(n, |u| u * 3.0 - 1.0), k);
            // ties go to the lower cell
            check(&series(n, |u| (u * 8.0).floor() - 3.0), k);
            check(&vec![0.5; n], k);
        }
    }
}

// covers S26-R006
#[test]
fn zeros_of_either_sign_tie_and_the_ends_of_f32_are_in_order() {
    let ends = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.0,
        -1.0,
    ];
    let scores = series(600, |u| ends[(u * ends.len() as f32) as usize]);
    for k in 1..=600 {
        check(&scores, k);
    }
}

// covers S26-R006: around the kept count, and past 16 bits of cells
#[test]
fn the_edges_of_the_count() {
    for n in [0, 1, 2047, 2048, 2049, 65_535, 65_536, 65_537] {
        let scores = series(n, |u| (u * 1000.0).floor() - 500.0);
        check(&scores, 0);
        check(&scores, 2048);
    }
}

// covers S26-R006: a score that is not a number loses to every number, minus infinity too
#[test]
fn a_nan_is_kept_only_when_the_numbers_run_out() {
    let mut scores = series(500, |u| u);
    scores[3] = f32::NAN;
    scores[77] = -f32::NAN;
    scores[90] = f32::NEG_INFINITY;
    let numbers: Vec<usize> = (0..500).filter(|c| ![3, 77].contains(c)).collect();
    assert_eq!(best_cells(&scores, 498), numbers);
    let with_the_first: Vec<usize> = (0..500).filter(|&c| c != 77).collect();
    assert_eq!(best_cells(&scores, 499), with_the_first);
}
