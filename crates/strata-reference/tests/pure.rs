//! Hardware-free property tests of the reference kernels. The device backends are checked against these same
//! functions, so a mistake here is caught before any GPU is opened.
#![allow(missing_docs)]

use strata_reference::kv::{KvFormat, KvStore};
use strata_reference::ops::{dot, expf_ggml, rms_norm_weighted, sigmoid, silu, softmax};
use strata_reference::qsa::selection;
use strata_reference::quant::{quantize_q8_0, quantize_q8_k};
use strata_reference::rope::{RopeScaling, pair_on_extra_track, rope_text, rope_text_interleaved};
use strata_reference::routing::top_k;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        lo + (hi - lo) * u
    }
}

#[test]
fn top_k_is_sorted_descending_and_breaks_ties_by_index() {
    assert_eq!(top_k(&[1.0, 3.0, 3.0, 2.0], 2), vec![1, 2]);
    assert_eq!(top_k(&[1.0, 2.0], 8), vec![1, 0]);
    assert!(top_k(&[], 3).is_empty());
    let mut r = Rng(0x51ED);
    for _ in 0..200 {
        let p: Vec<f32> = (0..32).map(|_| r.f(-4.0, 4.0)).collect();
        let k = top_k(&p, 5);
        assert_eq!(k.len(), 5);
        for w in k.windows(2) {
            assert!(p[w[0]] >= p[w[1]], "{p:?} -> {k:?}");
        }
    }
}

#[test]
fn softmax_and_norms_are_stable_and_normalised() {
    let mut r = Rng(0x50F7);
    for _ in 0..100 {
        let x: Vec<f32> = (0..17).map(|_| r.f(-20.0, 20.0)).collect();
        let mut s = x.clone();
        softmax(&mut s);
        let sum: f64 = s.iter().map(|&v| f64::from(v)).sum();
        assert!((sum - 1.0).abs() < 1e-6, "{s:?}");
        assert!(s.iter().all(|v| v.is_finite() && *v >= 0.0));
        let mut out = vec![0f32; x.len()];
        rms_norm_weighted(&x, &vec![1.0; x.len()], 1e-6, &mut out);
        assert!(out.iter().all(|v| v.is_finite()));
        // silu/sigmoid/expf are finite on ordinary inputs and monotone where they should be
        assert!(silu(3.0) > silu(2.0));
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!((expf_ggml(0.0) - 1.0).abs() < 1e-6);
    }
}

#[test]
fn dot_matches_a_naive_f64_reference() {
    let mut r = Rng(0xD07);
    for n in [0usize, 1, 7, 8, 31, 32, 33, 100] {
        let a: Vec<f32> = (0..n).map(|_| r.f(-2.0, 2.0)).collect();
        let b: Vec<f32> = (0..n).map(|_| r.f(-2.0, 2.0)).collect();
        let want: f64 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let got = f64::from(dot(&a, &b));
        assert!(
            (got - want).abs() <= 1e-4 * want.abs().max(1.0),
            "n {n}: {got} vs {want}"
        );
    }
}

#[test]
fn quantisers_keep_their_block_invariants() {
    let mut r = Rng(0x9A07);
    let x: Vec<f32> = (0..512).map(|_| r.f(-8.0, 8.0)).collect();
    for b in quantize_q8_k(&x) {
        assert!(b.d.is_finite());
        assert!(b.qs.iter().all(|&q| (-127..=127).contains(&q)));
    }
    for b in quantize_q8_0(&x) {
        assert!(b.d != 0);
        assert!(b.qs.iter().all(|&q| (-127..=127).contains(&q)));
    }
    // an all-zero block has a zero scale, not a division by zero
    for b in quantize_q8_k(&vec![0.0; 512]) {
        assert_eq!(b.d, 0.0);
        assert!(b.qs.iter().all(|&q| q == 0));
    }
}

#[test]
fn every_kv_format_round_trips_a_row() {
    let mut r = Rng(0x4B07);
    for fmt in [
        KvFormat::F32,
        KvFormat::F16,
        KvFormat::Int8,
        KvFormat::Q4,
        KvFormat::K8V4,
    ] {
        for hd in [1usize, 7, 16, 64] {
            let x: Vec<f32> = (0..hd * 3).map(|_| r.f(-3.0, 3.0)).collect();
            let s = KvStore::from_f32(fmt, &x, hd);
            assert_eq!(s.len(), x.len(), "{fmt:?} hd {hd}");
            let back = s.to_f32();
            assert_eq!(back.len(), x.len());
            assert!(back.iter().all(|v| v.is_finite()), "{fmt:?} hd {hd}");
            // F32 is exact; the packed formats are within their quantisation step
            if fmt == KvFormat::F32 {
                assert_eq!(back, x);
            }
        }
    }
}

// covers S07-R004
#[test]
fn a_zero_quantisation_row_is_a_no_op_not_a_chunks_panic() {
    // `KvStore` is public; the slot loader refuses a quantised store with row 0, but a direct caller can pass it
    for fmt in [KvFormat::Int8, KvFormat::Q4] {
        let mut s = KvStore::new(fmt);
        s.push(&[1.0, 2.0], 0);
        assert!(s.is_empty(), "{fmt:?}");
        let mut out = [7.0f32; 2];
        s.read(0, &mut out, 0);
        assert_eq!(out, [7.0, 7.0], "{fmt:?}: a zero row reads nothing");
        s.truncate(0);
        assert!(s.is_empty(), "{fmt:?}");
    }
}

#[test]
fn rope_preserves_the_pair_norm_and_the_two_pairings_differ() {
    let mut r = Rng(0x0F0E);
    let x: Vec<f32> = (0..8).map(|_| r.f(-1.0, 1.0)).collect();
    let before: f32 = x.chunks(2).map(|p| p[0] * p[0] + p[1] * p[1]).sum();
    let mut neox = x.clone();
    rope_text(&mut neox, 8, 8, 3, 10_000.0);
    let after: f32 = neox.chunks(2).map(|p| p[0] * p[0] + p[1] * p[1]).sum();
    assert!((before - after).abs() < 1e-5, "{before} vs {after}");
    let mut norm = x.clone();
    rope_text_interleaved(&mut norm, 8, 8, 3, 10_000.0);
    assert_ne!(neox, norm, "the NEOX and NORM pairings must differ");
    // position 0 is the identity for both
    let mut zero = x.clone();
    rope_text(&mut zero, 8, 8, 0, 10_000.0);
    assert_eq!(zero, x);
    let scaled = RopeScaling::unscaled(10_000.0);
    assert!(scaled.validate().is_ok());
}

#[test]
fn selection_is_ascending_and_within_the_cell_count() {
    let mut r = Rng(0x5E1);
    for n in [0usize, 1, 15, 16, 17, 100] {
        let scores: Vec<f32> = (0..n / 4 + 1).map(|_| r.f(-1.0, 1.0)).collect();
        let cells = selection(&scores, n, 4, 8);
        assert!(cells.windows(2).all(|w| w[0] < w[1]), "{cells:?}");
        assert!(cells.iter().all(|&c| c < n));
    }
}

// covers S17c-U12
#[test]
fn expf_ggml_keeps_ggmls_exact_hex_constants() {
    // ggml's AVX2 `ggml_v_expf` uses `0x1.715476p+0` and `0x1.573e2ep-5`. Both round to a *different* f32 than the
    // shortest decimal literal, and these inputs are where that 1 ULP reaches the result; the expected bits are the
    // oracle kernel's. A decimal literal in the source would drift here silently (no tolerance test can see it).
    for (x, want) in [
        (12.210_582f32, 0x4844_31f7u32),
        (-22.615_46f32, 0x2f25_bdc2),
        (48.234_49f32, 0x6240_5bf2),
    ] {
        assert_eq!(
            expf_ggml(x).to_bits(),
            want,
            "expf_ggml({x}) must reproduce ggml's constants"
        );
    }
    // the ordinary values stay what they were
    assert_eq!(expf_ggml(0.0).to_bits(), 1.0f32.to_bits());
    assert!((expf_ggml(1.0) - std::f32::consts::E).abs() < 1e-6);
    assert_eq!(expf_ggml(1000.0), f32::INFINITY);
    assert_eq!(expf_ggml(-1000.0), 0.0);
}

#[test]
fn an_empty_imrope_section_sum_is_no_extra_track() {
    // the loader refuses an all-zero `rope.dimension_sections`, but a direct caller used to get a division by zero
    for pair in [0usize, 1, 7] {
        assert!(!pair_on_extra_track(pair, &[0, 0, 0, 0]));
    }
    // a sectioning with no temporal pair puts every pair on the extra track
    assert!(pair_on_extra_track(0, &[0, 1, 0, 0]));
    assert!(!pair_on_extra_track(0, &[1, 0, 0, 0]));
}
