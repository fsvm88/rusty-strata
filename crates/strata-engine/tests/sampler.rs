//! S05 sampler vs the host-C transcription of upstream's chain (testdata/sampler, see PROVENANCE.md).
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_engine::sampler::{
    SamplerError, SamplerParams, penalty_rows, philox_uniform, sample_distribution, sample_token,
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
            gumbel: false,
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

// covers S05-R001 (a vocabulary of many chunks, S19-R163: the spec's loop, ties across chunk boundaries, NaN, infinities, signed zeros)
#[test]
fn greedy_over_a_large_vocabulary_is_the_plain_argmax_loop() {
    let p = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    // the definition (S05-R001): first strictly greater wins, NaN never wins, nothing above -inf gives index 0
    let plain = |l: &[f32]| -> u32 {
        let (mut best, mut bv) = (l.len(), f32::NEG_INFINITY);
        for (v, &s) in l.iter().enumerate() {
            if s > bv {
                (bv, best) = (s, v);
            }
        }
        if best < l.len() { best as u32 } else { 0 }
    };
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for case in 0..400 {
        let n = 1 + (next() % 3000) as usize;
        let mut l: Vec<f32> = (0..n)
            .map(|_| (next() % 2001) as f32 * 0.01 - 10.0)
            .collect();
        // a tied maximum in several places, some across the 256-value chunk boundaries
        let top = 11.0 + (case % 3) as f32;
        for _ in 0..(case % 4) {
            let at = (next() as usize) % n;
            l[at] = top;
        }
        for &at in &[255usize, 256, 511, 512] {
            if case % 5 == 0 && at < n {
                l[at] = top;
            }
        }
        match case % 7 {
            0 => l.iter_mut().for_each(|x| *x = f32::NEG_INFINITY),
            1 => {
                let at = (next() as usize) % n;
                l[at] = f32::NAN;
            }
            2 => {
                let at = (next() as usize) % n;
                l[at] = f32::INFINITY;
            }
            3 => l
                .iter_mut()
                .for_each(|x| *x = if next() % 2 == 0 { 0.0 } else { -0.0 }),
            4 => l.iter_mut().for_each(|x| *x = f32::NAN),
            _ => {}
        }
        assert_eq!(
            sample_token(&l, &[], &p, 0).unwrap(),
            plain(&l),
            "case {case}, {n} logits"
        );
    }
}

// covers S05-R002
// covers S05-R006
#[test]
fn all_masked_logits_give_a_finite_one_hot_instead_of_nan() {
    let p = SamplerParams {
        temperature: 1.0,
        ..SamplerParams::default()
    };
    for logits in [
        vec![f32::NEG_INFINITY; 4],
        vec![f32::NAN, f32::NEG_INFINITY, f32::NAN],
    ] {
        let (ids, ex) = sample_distribution(&logits, &[], &p).unwrap();
        assert_eq!(ids, vec![0]);
        assert_eq!(ex, vec![1.0]);
        assert_eq!(sample_token(&logits, &[], &p, 0).unwrap(), 0);
        // the gumbel path must not resurrect the NaN either
        let (gids, gex) =
            sample_distribution(&logits, &[], &SamplerParams { gumbel: true, ..p }).unwrap();
        assert_eq!(gids, vec![0]);
        assert_eq!(gex, vec![1.0]);
    }
    // greedy agrees with the sampled fallback
    let greedy = SamplerParams {
        temperature: 0.0,
        ..p
    };
    assert_eq!(
        sample_token(&[f32::NAN, f32::NEG_INFINITY], &[], &greedy, 0).unwrap(),
        0
    );
}

// covers S05-R002
// covers S05-R006
#[test]
fn tiny_positive_temperature_degrades_to_greedy_without_nan() {
    // 1/t is infinite for a subnormal temperature
    let subnormal = SamplerParams {
        temperature: f32::MIN_POSITIVE / 2.0,
        top_p: 1.0,
        ..SamplerParams::default()
    };
    let logits = [1.0f32, 3.0, 2.0];
    let (ids, ex) = sample_distribution(&logits, &[], &subnormal).unwrap();
    assert_eq!(ids, vec![1]);
    assert_eq!(ex, vec![1.0]);
    assert_eq!(sample_token(&logits, &[], &subnormal, 0).unwrap(), 1);

    // a finite 1/t can still overflow the scaled logits: inf - inf used to become NaN
    let overflow = SamplerParams {
        temperature: 1e-30,
        top_p: 1.0,
        ..SamplerParams::default()
    };
    let (ids, ex) = sample_distribution(&[1e30, 0.0], &[], &overflow).unwrap();
    assert_eq!(ids, vec![0]);
    assert_eq!(ex, vec![1.0]);
    assert!(ex.iter().all(|p| p.is_finite() && *p >= 0.0));

    // all-negative logits can overflow to -inf on every candidate: -inf - -inf used to be NaN, and the draw then
    // fell through to the worst candidate instead of the best
    let negative_overflow = SamplerParams {
        temperature: 1e-38,
        top_p: 1.0,
        ..SamplerParams::default()
    };
    let logits = [-4.0f32, -5.0, -6.0];
    let (ids, ex) = sample_distribution(&logits, &[], &negative_overflow).unwrap();
    assert_eq!(ids, vec![0], "the top candidate, not the last");
    assert_eq!(ex, vec![1.0]);
    assert_eq!(
        sample_token(&logits, &[], &negative_overflow, 0).unwrap(),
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

// covers S05-R010
#[test]
fn gumbel_exp_matches_upstream_host_transcription() {
    // Golden values from a g++ build of upstream's host_gumbel_exp (sampler_parity.cpp), printed with %.17g.
    // (seed, counter, token, %.17g of upstream's value). Kept as text so the digits stay exactly as printed.
    let golden: [(u64, u64, u32, &str); 8] = [
        (0, 0, 0, "0.12407814913061165"),
        (1, 0, 0, "0.56816951038327912"),
        (0, 1, 0, "0.84042288748465221"),
        (0, 0, 1, "1.737199908275707"),
        (42, 7, 1234, "0.40525531553958943"),
        (
            0xDEAD_BEEF_CAFE_BABE,
            u64::MAX,
            u32::MAX,
            "0.25459142590337341",
        ),
        (
            0x0123_4567_89AB_CDEF,
            1 << 32,
            248_319,
            "1.5945686932935432",
        ),
        (12_345_678_901_234, 999_999, 65_535, "0.11823258614539056"),
    ];
    for (seed, counter, token, text) in golden {
        let want: f64 = text.parse().unwrap();
        let got = strata_engine::sampler::gumbel_exp(seed, counter, token);
        assert!(
            (got - want).abs() <= 1e-12 * want,
            "seed {seed} counter {counter} token {token}: got {got:.17}, want {text}"
        );
    }
}

// covers S05-R010
#[test]
fn gumbel_draw_is_deterministic_and_seed_dependent() {
    let logits = [1.0f32, 0.5, 0.25, -0.5, 2.0, 1.5];
    let p = SamplerParams {
        gumbel: true,
        seed: 7,
        ..SamplerParams::default()
    };
    for c in 0..200u64 {
        let q = SamplerParams { counter: c, ..p };
        let first = sample_token(&logits, &[], &q, 0).unwrap();
        for _ in 0..3 {
            assert_eq!(sample_token(&logits, &[], &q, 0).unwrap(), first);
        }
    }
    // a different seed changes the stream somewhere in 200 draws
    let differs = (0..200u64).any(|c| {
        let a = sample_token(&logits, &[], &SamplerParams { counter: c, ..p }, 0).unwrap();
        let b = sample_token(
            &logits,
            &[],
            &SamplerParams {
                counter: c,
                seed: 8,
                ..p
            },
            0,
        )
        .unwrap();
        a != b
    });
    assert!(differs);
}

// covers S05-R010
#[test]
fn gumbel_frequencies_match_softmax_within_two_points() {
    let logits = [2.0f32, 1.0, 0.5, -1.0];
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = logits.iter().map(|&l| f64::from(l - max).exp()).collect();
    let total: f64 = exps.iter().sum();
    let want: Vec<f64> = exps.iter().map(|e| e / total).collect();

    // top_p = 1 and min_p = 0 keep the full softmax; top_k = 20 keeps all four candidates
    let p = SamplerParams {
        gumbel: true,
        top_p: 1.0,
        seed: 1234,
        ..SamplerParams::default()
    };
    const N: u64 = 20_000;
    let mut count = [0u64; 4];
    for c in 0..N {
        let t = sample_token(&logits, &[], &SamplerParams { counter: c, ..p }, 0).unwrap();
        count[t as usize] += 1;
    }
    for (i, (&n, &w)) in count.iter().zip(&want).enumerate() {
        let freq = n as f64 / N as f64;
        assert!(
            (freq - w).abs() < 0.02,
            "token {i}: empirical {freq:.4} vs softmax {w:.4}"
        );
    }
}

// covers S05-R010
#[test]
fn greedy_is_unchanged_by_gumbel() {
    let rows: [&[f32]; 3] = [
        &[1.0, 3.0, 3.0, 2.0],
        &[-5.0, -1.0, -7.0],
        &[0.1, 0.2, 9.0, 9.0, -2.0],
    ];
    for logits in rows {
        for c in 0..50u64 {
            let base = SamplerParams {
                temperature: 0.0,
                seed: 99,
                counter: c,
                ..SamplerParams::default()
            };
            let on = SamplerParams {
                gumbel: true,
                ..base
            };
            assert_eq!(
                sample_token(logits, &[], &on, 0).unwrap(),
                sample_token(logits, &[], &base, 0).unwrap()
            );
        }
    }
}

/// Timing probe (ignored, not a check): the sampler on one 248,320-value row, greedy and the Qwen4 GGUF defaults.
#[test]
#[ignore = "timing probe"]
fn sampler_time_on_a_qwen4_vocabulary() {
    let n = 248_320usize;
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let logits: Vec<f32> = (0..n)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32) * 30.0
                - 10.0
        })
        .collect();
    let history: Vec<i32> = (0..8192).map(|i| (i * 31) % n as i32).collect();
    for (name, p) in [
        (
            "greedy",
            SamplerParams {
                temperature: 0.0,
                ..SamplerParams::default()
            },
        ),
        (
            "defaults t1 k20 p0.95",
            SamplerParams {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                ..SamplerParams::default()
            },
        ),
        (
            "top_k 0",
            SamplerParams {
                temperature: 1.0,
                top_k: 0,
                ..SamplerParams::default()
            },
        ),
    ] {
        let reps = 200;
        let t = std::time::Instant::now();
        let mut acc = 0u64;
        for r in 0..reps {
            acc += u64::from(sample_token(&logits, &history, &p, r).expect("sample"));
        }
        let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(reps as u32);
        println!("{name}: {us:.1} us a token (checksum {acc})");
    }
}
