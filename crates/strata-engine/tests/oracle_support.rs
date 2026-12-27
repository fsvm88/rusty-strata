//! Synthetic checks of `support/`: trace collection and comparison (last-token suffix, missing names, per-token
//! diagnostics), the next-token bounds and the nudged-layer loop.
#![allow(missing_docs)]

mod support;

use std::collections::HashMap;
use support::trace::{check_next_token, collect, compare, per_token};

fn traces(pairs: &[(&str, &[f32])]) -> HashMap<String, Vec<f32>> {
    pairs
        .iter()
        .map(|&(name, data)| (name.to_owned(), data.to_vec()))
        .collect()
}

#[test]
fn trace_collection_concatenates_names_across_tokens_and_returns_the_last_logits() {
    let (by_name, last) = collect(&[7, 8, 9], |tok, tracer| {
        tracer
            .unwrap()
            .trace("layer-0", &[tok as f32, (tok * 2) as f32]);
        vec![tok as f32]
    });
    assert_eq!(by_name["layer-0"], vec![7.0, 14.0, 8.0, 16.0, 9.0, 18.0]);
    assert_eq!(last, vec![9.0]);
}

#[test]
fn compare_uses_the_last_token_suffix_and_skips_missing_names() {
    let by_name = traces(&[
        ("layer-0", &[100.0, 200.0, 300.0, 400.0, 3.0, 5.0]),
        ("missing-1", &[9.0, 9.0]),
    ]);
    let dump = |n: &str| match n {
        "layer-0" => Some((vec![2, 1, 1, 1], vec![3.0, 4.0])),
        _ => None,
    };
    let worst = compare(&by_name, 3, dump);
    assert!((worst.0 - 0.2).abs() < 1e-12, "{}", worst.0);
    assert_eq!(worst.1, "layer-0");
    let only_missing = traces(&[("absent-0", &[1.0])]);
    assert_eq!(compare(&only_missing, 1, |_| None), (0.0, String::new()));
}

#[test]
fn per_token_reports_only_large_errors_with_a_divisible_shape() {
    let got = [1.0, 0.0, 1.0, 0.0];
    let want = [1.0, 0.0, 0.0, 1.0];
    let per = per_token(&got, &want, 2, 1.0).expect("per-token diagnostics");
    assert_eq!(per.len(), 2);
    assert!(per[0].abs() < 1e-12, "{}", per[0]);
    assert!((per[1] - 2f64.sqrt()).abs() < 1e-12, "{}", per[1]);
    assert!(per_token(&[1.0, 0.0, 0.0], &[0.0; 3], 2, 1.0).is_none());
    assert!(per_token(&got, &want, 2, 1e-2).is_none());
}

#[test]
fn check_next_token_accepts_under_the_qwen4exp_bound() {
    let want = [10.0, 9.8, 0.0, 0.0, 0.0];
    let last = [10.0, 9.3, 0.0, 0.0, 0.0];
    check_next_token(&want, &last, 0, 4e-2, &(0.0, String::new()));
}

#[test]
#[should_panic(expected = "KL")]
fn check_next_token_refuses_over_the_qwen35moe_bound() {
    let want = [10.0, 9.8, 0.0, 0.0, 0.0];
    let last = [10.0, 9.3, 0.0, 0.0, 0.0];
    check_next_token(&want, &last, 0, 1e-2, &(0.0, String::new()));
}

#[test]
fn nudged_layers_applies_the_nudge_before_each_layer() {
    let mut seen = Vec::new();
    let out = support::nudged_layers(
        3,
        vec![1.0],
        &mut |h| {
            seen.push(h[0]);
            h[0] += 1.0;
        },
        |mut h, il| {
            assert_eq!(h[0], [2.0, 5.0, 11.0][il]);
            h[0] *= 2.0;
            h
        },
    );
    assert_eq!(seen, [1.0, 4.0, 10.0]);
    assert_eq!(out, [22.0]);
    let same = support::nudged_layers(
        0,
        vec![5.0],
        &mut |_| panic!("no nudge"),
        |_, _| unreachable!(),
    );
    assert_eq!(same, [5.0]);
}
