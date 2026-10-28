//! S05 sampler vs the host-C transcription of upstream's chain (testdata/sampler, see PROVENANCE.md).
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_engine::sampler::{
    SamplerError, SamplerParams, penalty_rows, philox_uniform, sample_token,
};

fn data(name: &str) -> Vec<u8> {
    std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/sampler")
            .join(name),
    )
    .unwrap()
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn u64le(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}
fn f32le(b: &[u8], at: usize) -> f32 {
    f32::from_bits(u32le(b, at))
}

// covers S05-R008
#[test]
fn philox_known_answers() {
    let b = data("philox.bin");
    let n = u32le(&b, 0) as usize;
    assert_eq!(n, 256);
    for i in 0..n {
        let o = 4 + i * 20;
        let (seed, counter, bits) = (u64le(&b, o), u64le(&b, o + 8), u32le(&b, o + 16));
        assert_eq!(
            philox_uniform(seed, counter).to_bits(),
            bits,
            "seed {seed:#x} counter {counter:#x}"
        );
    }
}

// covers S05-R008
#[test]
fn philox_outputs_are_in_unit_interval_and_vary() {
    let mut seen = std::collections::HashSet::new();
    for c in 0..1000u64 {
        let u = philox_uniform(42, c);
        assert!((0.0..1.0).contains(&u));
        seen.insert(u.to_bits());
    }
    assert!(seen.len() > 990, "stream should not repeat");
}

// covers S05-R001
// covers S05-R002
// covers S05-R003
// covers S05-R004
// covers S05-R005
// covers S05-R006
// covers S05-R007
// covers S05-R012
#[test]
fn chain_matches_reference_on_300_random_cases() {
    let b = data("cases.bin");
    assert_eq!(&b[..4], b"SMP1");
    let n = u32le(&b, 4) as usize;
    let (mut off, mut greedy, mut sampled, mut penalised) = (8usize, 0, 0, 0);
    for case in 0..n {
        let n_vocab = u32le(&b, off) as usize;
        let params = SamplerParams {
            top_k: u32le(&b, off + 4) as i32,
            top_p: f32le(&b, off + 8),
            min_p: f32le(&b, off + 12),
            temperature: f32le(&b, off + 16),
            penalty_last_n: u32le(&b, off + 20) as i32,
            penalty_repeat: f32le(&b, off + 24),
            penalty_freq: f32le(&b, off + 28),
            penalty_present: f32le(&b, off + 32),
            seed: u64le(&b, off + 40),
            counter: u64le(&b, off + 48),
            min_keep: u32le(&b, off + 60) as i32,
        };
        let hist_len = u32le(&b, off + 56) as usize;
        let expected = u32le(&b, off + 64);
        off += 72;
        let logits: Vec<f32> = (0..n_vocab).map(|i| f32le(&b, off + 4 * i)).collect();
        off += 4 * n_vocab;
        let hist: Vec<i32> = (0..hist_len)
            .map(|i| u32le(&b, off + 4 * i) as i32)
            .collect();
        off += 4 * hist_len;
        let got = sample_token(&logits, &hist, &params, 0).unwrap();
        assert_eq!(
            got,
            expected,
            "case {case}: {params:?} n_vocab={n_vocab} hist={}",
            hist.len()
        );
        if params.temperature <= 0.0 {
            greedy += 1
        } else {
            sampled += 1
        }
        if params.penalty_last_n > 0
            && (params.penalty_repeat != 1.0
                || params.penalty_freq != 0.0
                || params.penalty_present != 0.0)
            && hist_len > 0
        {
            penalised += 1;
        }
    }
    assert_eq!(off, b.len());
    assert!(
        greedy > 20 && sampled > 150 && penalised > 30,
        "fixture coverage: greedy {greedy} sampled {sampled} penalised {penalised}"
    );
}

// covers S05-R001
#[test]
fn greedy_is_argmax_with_lowest_index_on_ties_and_ignores_nan() {
    let p = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    assert_eq!(sample_token(&[1.0, 3.0, 3.0, 2.0], &[], &p, 0).unwrap(), 1);
    assert_eq!(
        sample_token(&[f32::NAN, 0.5, f32::NAN], &[], &p, 0).unwrap(),
        1
    );
    assert_eq!(
        sample_token(&[f32::NEG_INFINITY, f32::NEG_INFINITY], &[], &p, 0).unwrap(),
        0
    );
}

// covers S05-R002
#[test]
fn penalties_follow_llama_cpp_semantics() {
    // repeat multiplies non-positive logits and divides positive ones; presence is boolean; freq scales with count
    let p = SamplerParams {
        temperature: 0.0,
        penalty_last_n: 10,
        penalty_repeat: 2.0,
        penalty_freq: 0.5,
        penalty_present: 1.0,
        ..SamplerParams::default()
    };
    // token 0: logit 4 seen twice -> 4/2 - (2*0.5 + 1) = 0 ; token 1: -1 seen once -> -2 - (0.5+1) = -3.5; token 2: 0.5 unseen
    assert_eq!(
        sample_token(&[4.0, -1.0, 0.5], &[0, 1, 0], &p, 0).unwrap(),
        2
    );
    // ids outside the vocabulary and -1 are ignored, and only the last penalty_last_n entries count
    let p2 = SamplerParams {
        penalty_last_n: 1,
        ..p
    };
    assert_eq!(
        sample_token(&[4.0, -1.0, 0.5], &[0, 0, 99, -1, 1], &p2, 0).unwrap(),
        0,
        "only the last entry (1) is in the window"
    );
}

// covers S05-R004
#[test]
fn top_p_keeps_at_least_min_keep_and_stops_at_cumulative_mass() {
    // one dominant token: top_p 0.05 keeps just it whatever the draw
    let p = SamplerParams {
        temperature: 1.0,
        top_k: 5,
        top_p: 0.05,
        seed: 7,
        ..SamplerParams::default()
    };
    for c in 0..50 {
        assert_eq!(
            sample_token(
                &[10.0, 1.0, 0.0, -1.0],
                &[],
                &SamplerParams { counter: c, ..p },
                0
            )
            .unwrap(),
            0
        );
    }
}

// covers S05-R005
#[test]
fn min_p_one_keeps_only_the_top_candidate() {
    let p = SamplerParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 1.0,
        seed: 3,
        ..SamplerParams::default()
    };
    for c in 0..50 {
        assert_eq!(
            sample_token(
                &[1.0, 0.99, 0.5],
                &[],
                &SamplerParams { counter: c, ..p },
                0
            )
            .unwrap(),
            0
        );
    }
}

// covers S05-R007
#[test]
fn draw_is_a_function_of_seed_and_position_not_of_history() {
    let logits: Vec<f32> = (0..64).map(|i| ((i * 37 % 11) as f32) * 0.3).collect();
    let p = SamplerParams {
        temperature: 1.0,
        top_k: 20,
        top_p: 1.0,
        seed: 99,
        counter: 1000,
        ..SamplerParams::default()
    };
    // row t of a window at counter c draws exactly like a single call at counter c + t
    for t in 0..8u64 {
        let a = sample_token(&logits, &[], &p, t).unwrap();
        let b = sample_token(
            &logits,
            &[],
            &SamplerParams {
                counter: 1000 + t,
                ..p
            },
            0,
        )
        .unwrap();
        assert_eq!(a, b);
    }
    // different seeds explore different tokens
    let toks: std::collections::HashSet<u32> = (0..200u64)
        .map(|s| sample_token(&logits, &[], &SamplerParams { seed: s + 1, ..p }, 0).unwrap())
        .collect();
    assert!(toks.len() > 3, "{toks:?}");
}

// covers S05-R011
#[test]
fn parameter_validation() {
    let ok = SamplerParams::default();
    assert!(ok.validate().is_ok());
    for bad in [
        SamplerParams { top_p: 0.0, ..ok },
        SamplerParams { top_p: 1.5, ..ok },
        SamplerParams { min_p: -0.1, ..ok },
        SamplerParams { min_p: 1.1, ..ok },
        SamplerParams {
            temperature: -1.0,
            ..ok
        },
        SamplerParams { top_k: -1, ..ok },
        SamplerParams {
            top_p: f32::NAN,
            ..ok
        },
    ] {
        assert!(
            matches!(bad.validate(), Err(SamplerError::BadParam { .. })),
            "{bad:?}"
        );
    }
    assert!(matches!(
        sample_token(&[], &[], &ok, 0),
        Err(SamplerError::EmptyVocab)
    ));
}

// covers S05-R009
#[test]
fn penalty_rows_helper_matches_plain_decode_history() {
    // tail = tokens before the window, window = [fed-back token, drafts...]; row t = last h of tail ++ window[..=t]
    let rows = penalty_rows(&[1, 2, 3], &[4, 5, 6], 4);
    assert_eq!(rows[0], vec![1, 2, 3, 4]);
    assert_eq!(rows[1], vec![2, 3, 4, 5]);
    assert_eq!(rows[2], vec![3, 4, 5, 6]);
    // short history is front-padded with -1
    let rows = penalty_rows(&[], &[9], 3);
    assert_eq!(rows[0], vec![-1, -1, 9]);
    let rows = penalty_rows(&[7], &[8, 9], 5);
    assert_eq!(rows[0], vec![-1, -1, -1, 7, 8]);
    assert_eq!(rows[1], vec![-1, -1, 7, 8, 9]);
}
