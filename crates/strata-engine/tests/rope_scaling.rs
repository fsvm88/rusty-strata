//! Rope scaling (spec S20): the three types, the ggml math against independent references, the model-file keys,
//! the flag/config resolution, the interactions (imrope sections, the NORM pairing) and the end-to-end invariant
//! that `none` is bit-identical to the pre-S20 engine.
#![allow(missing_docs)]
use strata_testkit as common;

use common::{Qwen3Opts, tiny_qwen3moe_bytes, tiny_qwen3moe_opts};
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::rope::{
    RopeScaling, RopeScalingArgs, RopeScalingType, Sections, pair_on_extra_track,
    rope_pair_cos_sin, rope_text_interleaved_scaling, rope_text_scaling, rope_text_with_scaling,
};
use strata_gguf::{GgufSet, Value};

/// Deterministic values in [-2, 2) (a plain LCG), so the tests need no extra dependency.
fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
        })
        .collect()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// ---------------------------------------------------------------------------------------------------------
// The pre-S20 code, transcribed: the bitwise reference for `none` (S20-R005). This is what `pair_cos_sin`,
// `rope_text_with` and `rope_text_interleaved` computed before the scaling existed.

fn old_pair_cos_sin(
    n_rot: usize,
    pos: u32,
    freq_base: f32,
    sections: Option<&Sections>,
) -> Vec<(f32, f32)> {
    let half = n_rot / 2;
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
    let mut cs = Vec::with_capacity(half);
    let mut theta = pos as f32;
    for pair in 0..half {
        let on_extra = sections.is_some_and(|s| pair_on_extra_track(pair, s));
        cs.push(if on_extra {
            (1.0, 0.0)
        } else {
            (theta.cos(), theta.sin())
        });
        theta *= theta_scale;
    }
    cs
}

fn old_neox(
    x0: &[f32],
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    base: f32,
    sections: Option<&Sections>,
) -> Vec<f32> {
    let mut x = x0.to_vec();
    let half = n_rot / 2;
    let cs = old_pair_cos_sin(n_rot, pos, base, sections);
    for head in x.chunks_exact_mut(head_dim) {
        for (i, &(c, s)) in cs.iter().enumerate() {
            let (a, b) = (head[i], head[i + half]);
            head[i] = a.mul_add(c, -(b * s));
            head[i + half] = a.mul_add(s, b * c);
        }
    }
    x
}

fn old_norm(x0: &[f32], head_dim: usize, n_rot: usize, pos: u32, base: f32) -> Vec<f32> {
    let mut x = x0.to_vec();
    let cs = old_pair_cos_sin(n_rot, pos, base, None);
    for head in x.chunks_exact_mut(head_dim) {
        for (i, &(c, s)) in cs.iter().enumerate() {
            let (a, b) = (head[2 * i], head[2 * i + 1]);
            head[2 * i] = a.mul_add(c, -(b * s));
            head[2 * i + 1] = a.mul_add(s, b * c);
        }
    }
    x
}

// ---------------------------------------------------------------------------------------------------------

// covers S20-R005
#[test]
fn none_matches_the_pre_s20_angles_bit_for_bit() {
    let layouts: [Option<Sections>; 4] = [
        None,
        Some([11, 11, 10, 0]),
        Some([2, 1, 1, 0]),
        Some([1, 1, 1, 1]),
    ];
    for &base in &[10_000f32, 1_000_000.0, 1.0e7] {
        for &n_rot in &[2usize, 4, 8, 16, 32, 64, 128] {
            for &pos in &[0u32, 1, 2, 7, 63, 100, 4095, 65_535, 999_999] {
                for layout in &layouts {
                    let sections = layout.as_ref();
                    let got = rope_pair_cos_sin(n_rot, pos, &RopeScaling::unscaled(base), sections);
                    let want = old_pair_cos_sin(n_rot, pos, base, sections);
                    assert_eq!(got.len(), want.len());
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            g.0.to_bits(),
                            w.0.to_bits(),
                            "cos base={base} n_rot={n_rot} pos={pos} pair={i} layout={layout:?}"
                        );
                        assert_eq!(
                            g.1.to_bits(),
                            w.1.to_bits(),
                            "sin base={base} n_rot={n_rot} pos={pos} pair={i} layout={layout:?}"
                        );
                    }
                }
            }
        }
    }
}

// covers S20-R005
#[test]
fn none_matches_the_pre_s20_rotations_bit_for_bit() {
    for &(head_dim, n_rot) in &[
        (4usize, 4usize),
        (8, 8),
        (16, 8),
        (16, 16),
        (64, 32),
        (128, 64),
    ] {
        for &base in &[10_000f32, 1.0e7] {
            for &pos in &[0u32, 1, 5, 13, 100, 4095, 65_535, 999_999] {
                for &layout in &[
                    None,
                    Some([2, 1, 1, 0]),
                    Some([1, 1, 1, 1]),
                    Some([11, 11, 10, 0]),
                ] {
                    let sections = layout.as_ref();
                    let x0 = data(3 * head_dim, pos + 9);
                    let mut got = x0.clone();
                    rope_text_with_scaling(
                        &mut got,
                        head_dim,
                        n_rot,
                        pos,
                        &RopeScaling::unscaled(base),
                        sections,
                    );
                    let want = old_neox(&x0, head_dim, n_rot, pos, base, sections);
                    assert!(
                        same_bits(&got, &want),
                        "NEOX base={base} head={head_dim} n_rot={n_rot} pos={pos} layout={layout:?}"
                    );
                }
                // NORM has no sections; the all-tracks-equal form is `rope_text_scaling`.
                let x0 = data(3 * head_dim, pos + 21);
                let mut got = x0.clone();
                rope_text_scaling(&mut got, head_dim, n_rot, pos, &RopeScaling::unscaled(base));
                let want = old_neox(&x0, head_dim, n_rot, pos, base, None);
                assert!(
                    same_bits(&got, &want),
                    "all-tracks=NEOX base={base} head={head_dim} n_rot={n_rot} pos={pos}"
                );
                let mut got_norm = x0.clone();
                rope_text_interleaved_scaling(
                    &mut got_norm,
                    head_dim,
                    n_rot,
                    pos,
                    &RopeScaling::unscaled(base),
                );
                let want_norm = old_norm(&x0, head_dim, n_rot, pos, base);
                assert!(
                    same_bits(&got_norm, &want_norm),
                    "NORM base={base} head={head_dim} n_rot={n_rot} pos={pos}"
                );
            }
        }
    }
}

/// The engine accumulates the unscaled angle by one f32 multiply per pair (that is the ggml contract), so a
/// reference computed purely in f64 differs from it by a few ulps of the angle; the scaling adds one rounding
/// per arithmetic step. The bound grows with `|angle|` and is capped at a fraction of the cos/sin range.
fn angle_tol(angle: f64) -> f64 {
    (2e-6 * (1.0 + angle.abs())).min(0.15)
}

// covers S20-R003
#[test]
fn linear_matches_the_hand_formula() {
    let base = 1.0e7f64;
    let n_rot = 64usize;
    for &factor in &[2.0f64, 4.0, 3.0, 1.5] {
        let scaling = RopeScaling {
            kind: RopeScalingType::Linear,
            factor,
            freq_base: base,
            ..RopeScaling::none()
        };
        for &pos in &[0u32, 1, 17, 1023, 65_535, 999_999, 1_000_000] {
            let got = rope_pair_cos_sin(n_rot, pos, &scaling, None);
            for (i, &(c, s)) in got.iter().enumerate() {
                // the hand formula: theta_i = pos * base^(-2i/n_rot) / factor, in f64
                let angle = f64::from(pos) * base.powf(-2.0 * i as f64 / n_rot as f64) / factor;
                let tol = angle_tol(angle);
                assert!(
                    (f64::from(c) - angle.cos()).abs() <= tol,
                    "factor {factor} pos {pos} pair {i}: cos {c} vs {}",
                    angle.cos()
                );
                assert!(
                    (f64::from(s) - angle.sin()).abs() <= tol,
                    "factor {factor} pos {pos} pair {i}: sin {s} vs {}",
                    angle.sin()
                );
            }
        }
    }
}

/// The independent f64 transcription of ggml's correction window and mscale (the formulas the spec pins).
fn ref_corr_dims(
    orig_ctx: f64,
    beta_fast: f64,
    beta_slow: f64,
    base: f64,
    n_rot: usize,
) -> (f64, f64) {
    let dim = |beta: f64| {
        n_rot as f64 * (orig_ctx / (beta * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln())
    };
    (
        dim(beta_fast).floor().max(0.0),
        dim(beta_slow).ceil().min(n_rot as f64 - 1.0),
    )
}

/// ggml `rope_yarn_ramp`, in f64 and pair indices: `1 - clamp((i - low) / max(0.001, high - low))`.
fn ref_ramp(low: f64, high: f64, pair: usize) -> f64 {
    let span = if high - low > 0.001 {
        high - low
    } else {
        0.001
    };
    let y = (pair as f64 - low) / span;
    1.0 - y.clamp(0.0, 1.0)
}

// covers S20-R003
#[test]
fn yarn_matches_the_independent_f64_reference() {
    let base = 1.0e7f64;
    let n_rot = 64usize;
    let cases: [(f64, f64, f64, f64, f64); 5] = [
        // (factor, orig_ctx, attn_factor, beta_fast, beta_slow)
        (2.0, 262_144.0, 1.0, 32.0, 1.0),
        (4.0, 262_144.0, 1.0, 32.0, 1.0),
        (4.0, 131_072.0, 1.0, 32.0, 1.0),
        (2.0, 262_144.0, 1.2, 16.0, 2.0),
        (1.5, 32_768.0, 1.0, 32.0, 1.0),
    ];
    for &(factor, orig_ctx, attn, beta_fast, beta_slow) in &cases {
        let scaling = RopeScaling {
            kind: RopeScalingType::Yarn,
            factor,
            freq_base: base,
            orig_ctx,
            ext_factor: 1.0,
            attn_factor: attn,
            beta_fast,
            beta_slow,
            ..RopeScaling::none()
        };
        let freq_scale = 1.0 / factor;
        let mscale = attn * (1.0 + 0.1 * (1.0 / freq_scale).ln());
        let (low, high) = ref_corr_dims(orig_ctx, beta_fast, beta_slow, base, n_rot);
        for &pos in &[
            0u32, 1, 7, 63, 255, 1023, 4095, 65_535, 262_143, 999_999, 1_000_000,
        ] {
            let got = rope_pair_cos_sin(n_rot, pos, &scaling, None);
            // the engine's documented f32 accumulation of the extrapolated angle, then the f64 ggml formula
            let mut theta = pos as f32;
            let theta_scale = (base as f32).powf(-2.0 / n_rot as f32);
            for (i, &(c, s)) in got.iter().enumerate() {
                let extrap = f64::from(theta);
                let ramp = ref_ramp(low, high, i);
                let interp = freq_scale * extrap;
                let angle = interp * (1.0 - ramp) + extrap * ramp;
                let tol = angle_tol(angle);
                assert!(
                    (f64::from(c) - angle.cos() * mscale).abs() <= tol,
                    "factor {factor} ctx {orig_ctx} pos {pos} pair {i}: cos {c} vs {}",
                    angle.cos() * mscale
                );
                assert!(
                    (f64::from(s) - angle.sin() * mscale).abs() <= tol,
                    "factor {factor} ctx {orig_ctx} pos {pos} pair {i}: sin {s} vs {}",
                    angle.sin() * mscale
                );
                theta *= theta_scale;
            }
        }
        // position 0: every pair's angle is 0, so the whole magnitude correction stands naked
        let at_zero = rope_pair_cos_sin(n_rot, 0, &scaling, None);
        for (i, &(c, s)) in at_zero.iter().enumerate() {
            assert!(
                (f64::from(c) - mscale).abs() <= 1e-6,
                "factor {factor}: pair {i} cos at pos 0 is {c}, mscale {mscale}"
            );
            assert_eq!(s, 0.0, "factor {factor}: pair {i} sin at pos 0");
        }
    }
    // structure a tolerance cannot fake: with the default knobs the first pair extrapolates and the last
    // interpolates at a far position (the YaRN design)
    let scaling = RopeScaling {
        kind: RopeScalingType::Yarn,
        factor: 2.0,
        freq_base: base,
        orig_ctx: 262_144.0,
        ext_factor: 1.0,
        ..RopeScaling::none()
    };
    let far = rope_pair_cos_sin(n_rot, 1_000_000, &scaling, None);
    let ms = scaling.mscale();
    // pair 0: `theta_extrap = pos` (exactly representable in f32), the ramp is saturated to pure extrapolation
    assert!(
        (f64::from(far[0].0) - 1_000_000f64.cos() * ms).abs() < 1e-6,
        "pair 0 must extrapolate: {} vs {}",
        far[0].0,
        1_000_000f64.cos() * ms
    );
    // the last pair interpolates: its angle is tiny, so the extrapolated and interpolated values differ
    let mut theta = 1_000_000f32;
    let theta_scale = (base as f32).powf(-2.0 / n_rot as f32);
    for _ in 0..(n_rot / 2 - 1) {
        theta *= theta_scale;
    }
    let extrap = f64::from(theta);
    let interp = extrap / 2.0;
    assert!(
        (f64::from(far[31].1) - interp.sin() * ms).abs()
            < (f64::from(far[31].1) - extrap.sin() * ms).abs(),
        "the last pair must be closer to interpolation than to extrapolation"
    );
}

// covers S20-R004
#[test]
fn yarn_with_sections_keeps_the_extra_track_angle_at_zero() {
    let scaling = RopeScaling {
        kind: RopeScalingType::Yarn,
        factor: 2.0,
        freq_base: 1.0e7,
        orig_ctx: 262_144.0,
        ext_factor: 1.0,
        ..RopeScaling::none()
    };
    let sections: Sections = [1, 1, 1, 1];
    let ms = scaling.mscale();
    let got = rope_pair_cos_sin(8, 1000, &scaling, Some(&sections));
    let plain = rope_pair_cos_sin(8, 1000, &scaling, None);
    for (i, &(c, s)) in got.iter().enumerate() {
        if pair_on_extra_track(i, &sections) {
            // angle 0: no rotation, and the magnitude correction still applies to a pair at angle 0
            assert_eq!(s, 0.0, "pair {i} sin");
            assert!(
                (f64::from(c) - ms).abs() <= 1e-6,
                "pair {i} cos {c} vs mscale {ms}"
            );
        } else {
            assert_eq!(c.to_bits(), plain[i].0.to_bits(), "pair {i} cos");
            assert_eq!(s.to_bits(), plain[i].1.to_bits(), "pair {i} sin");
        }
    }
    // and the rotation itself leaves the extra-track pairs unrotated (their cos is the magnitude correction,
    // their sin is zero), while the other pairs rotate as usual
    let mut x = data(8, 3);
    let x0 = x.clone();
    rope_text_with_scaling(&mut x, 8, 8, 1000, &scaling, Some(&sections));
    let (c3, s3) = got[3];
    assert_eq!(s3, 0.0);
    let want3 = x0[3] * c3 - x0[7] * s3;
    let want7 = x0[3] * s3 + x0[7] * c3;
    assert_eq!(x[3].to_bits(), want3.to_bits(), "element 3");
    assert_eq!(x[7].to_bits(), want7.to_bits(), "element 7");
    // the same elements under `none` are untouched exactly
    let mut x_none = x0.clone();
    rope_text_with_scaling(
        &mut x_none,
        8,
        8,
        1000,
        &RopeScaling::unscaled(1.0e7),
        Some(&sections),
    );
    for i in [3usize, 7] {
        assert_eq!(x_none[i].to_bits(), x0[i].to_bits(), "none, element {i}");
    }
}

// covers S20-R004
#[test]
fn norm_pairing_under_scaling_is_the_neox_rotation_of_the_permuted_layout() {
    for scaling in [
        RopeScaling {
            kind: RopeScalingType::Linear,
            factor: 2.0,
            freq_base: 1.0e7,
            ..RopeScaling::none()
        },
        RopeScaling {
            kind: RopeScalingType::Yarn,
            factor: 4.0,
            freq_base: 1.0e7,
            orig_ctx: 131_072.0,
            ext_factor: 1.0,
            ..RopeScaling::none()
        },
    ] {
        let (hd, n_rot) = (16usize, 16usize);
        for pos in [0u32, 1, 13, 777] {
            let x0 = data(2 * hd, pos + 5);
            let mut norm = x0.clone();
            rope_text_interleaved_scaling(&mut norm, hd, n_rot, pos, &scaling);
            let half = n_rot / 2;
            let mut permuted = vec![0f32; x0.len()];
            for (h, head) in x0.chunks(hd).enumerate() {
                for i in 0..half {
                    permuted[h * hd + i] = head[2 * i];
                    permuted[h * hd + half + i] = head[2 * i + 1];
                }
            }
            rope_text_scaling(&mut permuted, hd, n_rot, pos, &scaling);
            let mut back = vec![0f32; x0.len()];
            for (h, head) in permuted.chunks(hd).enumerate() {
                for i in 0..half {
                    back[h * hd + 2 * i] = head[i];
                    back[h * hd + 2 * i + 1] = head[half + i];
                }
            }
            assert!(same_bits(&norm, &back), "scaling {scaling:?} pos {pos}");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------

/// Opens the tiny qwen3moe fixture with `meta` added and runs `f` on the loaded model.
fn with_scaled_model<R>(meta: Vec<(String, Value)>, f: impl FnOnce(&Qwen3Moe) -> R) -> R {
    let bytes = tiny_qwen3moe_opts(
        5,
        &Qwen3Opts {
            meta,
            ..Qwen3Opts::default()
        },
    );
    let set = GgufSet::from_bytes(bytes).unwrap();
    let m = Qwen3Moe::load(&set).unwrap();
    f(&m)
}

// covers S20-R001
// covers S20-R002
#[test]
fn model_file_rope_scaling_keys_are_read_as_defaults() {
    // a full yarn key set
    let s = with_scaled_model(
        vec![
            ("rope.scaling.type".into(), Value::Str("yarn".into())),
            ("rope.scaling.factor".into(), Value::F32(2.0)),
            (
                "rope.scaling.original_context_length".into(),
                Value::U32(131_072),
            ),
            ("rope.scaling.yarn_ext_factor".into(), Value::F32(0.5)),
            ("rope.scaling.yarn_attn_factor".into(), Value::F32(1.1)),
            ("rope.scaling.yarn_beta_fast".into(), Value::F32(16.0)),
            ("rope.scaling.yarn_beta_slow".into(), Value::F32(2.0)),
        ],
        |m| m.rope_scaling(),
    );
    assert_eq!(s.kind, RopeScalingType::Yarn);
    assert_eq!(s.factor, 2.0);
    assert_eq!(s.freq_base, 10_000.0, "the model's rope.freq_base");
    assert_eq!(s.orig_ctx, 131_072.0);
    assert_eq!(s.ext_factor, 0.5);
    assert_eq!(s.attn_factor, f64::from(1.1f32));
    assert_eq!(s.beta_fast, 16.0);
    assert_eq!(s.beta_slow, 2.0);

    // absent keys: the trained rotation with the model's base
    let s = with_scaled_model(vec![], |m| m.rope_scaling());
    assert!(s.is_none());
    assert_eq!(s.freq_base, 10_000.0);

    // a yarn type without a knob gets the auto ext factor (1)
    let s = with_scaled_model(
        vec![
            ("rope.scaling.type".into(), Value::Str("yarn".into())),
            ("rope.scaling.factor".into(), Value::F32(2.0)),
        ],
        |m| m.rope_scaling(),
    );
    assert_eq!(s.ext_factor, 1.0);

    // type `none` resets the scaling knobs (the base survives)
    let s = with_scaled_model(
        vec![
            ("rope.scaling.type".into(), Value::Str("none".into())),
            ("rope.scaling.factor".into(), Value::F32(2.0)),
        ],
        |m| m.rope_scaling(),
    );
    assert!(s.is_none());
    assert_eq!(s.factor, 1.0);

    // the legacy `rope.scale_linear` alone means linear scaling with that factor
    let s = with_scaled_model(vec![("rope.scale_linear".into(), Value::F32(4.0))], |m| {
        m.rope_scaling()
    });
    assert_eq!(s.kind, RopeScalingType::Linear);
    assert_eq!(s.factor, 4.0);
}

// covers S20-R008
#[test]
fn invalid_file_values_are_refused() {
    let bad = |meta: Vec<(String, Value)>| -> String {
        let bytes = tiny_qwen3moe_opts(
            5,
            &Qwen3Opts {
                meta,
                ..Qwen3Opts::default()
            },
        );
        let set = GgufSet::from_bytes(bytes).unwrap();
        match Qwen3Moe::load(&set) {
            Ok(_) => panic!("the load must fail"),
            Err(e) => e.to_string(),
        }
    };
    let e = bad(vec![
        ("rope.scaling.type".into(), Value::Str("yarn".into())),
        ("rope.scaling.factor".into(), Value::F32(0.5)),
    ]);
    assert!(e.contains("scaling factor") && e.contains(">= 1"), "{e}");
    let e = bad(vec![
        ("rope.scaling.type".into(), Value::Str("yarn".into())),
        ("rope.scaling.factor".into(), Value::F32(f32::NAN)),
    ]);
    assert!(e.contains("scaling factor"), "{e}");
    let e = bad(vec![(
        "rope.scaling.type".into(),
        Value::Str("yarn2".into()),
    )]);
    assert!(e.contains("rope.scaling.type"), "{e}");
    let e = bad(vec![(
        "rope.scaling.original_context_length".into(),
        Value::Str("soon".into()),
    )]);
    assert!(e.contains("rope.scaling.original_context_length"), "{e}");
}

// covers S20-R002
#[test]
fn flags_override_the_model_file_and_the_defaults() {
    let file = RopeScaling {
        kind: RopeScalingType::Yarn,
        factor: 2.0,
        freq_base: 1.0e7,
        orig_ctx: 131_072.0,
        ext_factor: 0.5,
        attn_factor: 1.1,
        beta_fast: 16.0,
        beta_slow: 2.0,
        ..RopeScaling::none()
    };
    // nothing given: the file's keys stand
    assert_eq!(RopeScalingArgs::default().resolve(&file).unwrap(), file);
    // an explicit `none` opts out (the base survives)
    let s = RopeScalingArgs {
        kind: Some(RopeScalingType::None),
        ..RopeScalingArgs::default()
    }
    .resolve(&file)
    .unwrap();
    assert!(s.is_none());
    assert_eq!(s.freq_base, 1.0e7);
    // explicit values win
    let s = RopeScalingArgs {
        kind: Some(RopeScalingType::Linear),
        factor: Some(4.0),
        freq_base: Some(1.0e6),
        freq_scale: Some(0.3),
        orig_ctx: Some(65_536.0),
        attn_factor: Some(1.0),
        ..RopeScalingArgs::default()
    }
    .resolve(&file)
    .unwrap();
    assert_eq!(s.kind, RopeScalingType::Linear);
    assert_eq!(s.factor, 4.0);
    assert_eq!(s.freq_base, 1.0e6);
    assert_eq!(s.freq_scale(), 0.3);
    assert_eq!(s.orig_ctx, 65_536.0);
    // switching the type with no explicit ext factor follows the resolved type's auto rule
    let s = RopeScalingArgs {
        kind: Some(RopeScalingType::Yarn),
        factor: Some(2.0),
        ..RopeScalingArgs::default()
    }
    .resolve(&RopeScaling::unscaled(10_000.0))
    .unwrap();
    assert_eq!(s.ext_factor, 1.0, "auto ext for yarn");
    let s = RopeScalingArgs {
        kind: Some(RopeScalingType::Linear),
        factor: Some(2.0),
        ..RopeScalingArgs::default()
    }
    .resolve(&RopeScaling::unscaled(10_000.0))
    .unwrap();
    assert_eq!(s.ext_factor, 0.0, "auto ext for linear");
    // a flag factor of exactly 1 is kept (the trained angles, explicitly)
    let s = RopeScalingArgs {
        kind: Some(RopeScalingType::Linear),
        factor: Some(1.0),
        ..RopeScalingArgs::default()
    }
    .resolve(&RopeScaling::unscaled(10_000.0))
    .unwrap();
    assert_eq!(s.factor, 1.0);
    assert_eq!(s.freq_scale(), 1.0);
}

// covers S20-R008
#[test]
fn invalid_flag_values_are_rejected_before_any_model() {
    const MESSAGES: [&str; 8] = [
        "the rope scale must be a finite value >= 1 (it extends the context, not shrinks it)",
        "the rope frequency base must be a finite value above 1",
        "the rope frequency scale must be finite and not negative (0 = 1/factor)",
        "the original (trained) context must be a finite value above 0",
        "the YaRN ext factor must be finite (negative = auto)",
        "the attention factor must be finite and above 0",
        "the YaRN beta-fast must be finite and above 0",
        "the YaRN beta-slow must be finite and above 0",
    ];
    let flag = |field: usize, value: f64| {
        let mut a = RopeScalingArgs::default();
        match field {
            0 => a.factor = Some(value),
            1 => a.freq_base = Some(value),
            2 => a.freq_scale = Some(value),
            3 => a.orig_ctx = Some(value),
            4 => a.ext_factor = Some(value),
            5 => a.attn_factor = Some(value),
            6 => a.beta_fast = Some(value),
            _ => a.beta_slow = Some(value),
        }
        a
    };
    let message = |field: usize, value: f64| format!("{}, not {value}", MESSAGES[field]);
    let err = |field: usize, value: f64| Err(message(field, value));
    for field in 0..8 {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(flag(field, value).check(), err(field, value));
        }
    }
    let next_up = f64::from_bits(1.0f64.to_bits() + 1);
    let next_down = f64::from_bits(1.0f64.to_bits() - 1);
    let bounds: [(usize, &[f64], &[f64]); 8] = [
        (0, &[1.0, 2.0], &[0.5, next_down]),
        (1, &[next_up, 2.0], &[1.0, next_down]),
        (2, &[0.0, 1.0], &[-f64::MIN_POSITIVE]),
        (3, &[f64::MIN_POSITIVE, 1.0], &[0.0]),
        (4, &[-1.0, 0.0, 1.0], &[]),
        (5, &[f64::MIN_POSITIVE, 1.0], &[0.0]),
        (6, &[f64::MIN_POSITIVE, 32.0], &[0.0]),
        (7, &[f64::MIN_POSITIVE, 1.0], &[0.0]),
    ];
    for (field, accepted, rejected) in bounds {
        for &v in accepted {
            assert_eq!(flag(field, v).check(), Ok(()), "field {field} accepts {v}");
        }
        for &v in rejected {
            assert_eq!(flag(field, v).check(), err(field, v), "field {field}");
        }
    }
    // two invalid flags report the first in field order; check() runs before file validation
    let mut two = flag(1, 1.0);
    two.factor = Some(0.5);
    assert_eq!(two.check(), err(0, 0.5));
    let bad_file = RopeScaling {
        kind: RopeScalingType::Yarn,
        factor: 0.25,
        ..RopeScaling::none()
    };
    assert_eq!(
        flag(0, 0.5).resolve(&bad_file).unwrap_err(),
        message(0, 0.5)
    );
    assert!(
        RopeScalingArgs::default()
            .resolve(&bad_file)
            .unwrap_err()
            .contains("factor")
    );
}

// ---------------------------------------------------------------------------------------------------------

// covers S20-R005
// covers S20-R003
#[test]
fn none_matches_the_unscaled_logits_and_a_scaled_run_differs() {
    let prompt: [u32; 8] = [5, 17, 3, 90, 41, 41, 8, 63];
    let logits = |scaling: Option<RopeScaling>| -> Vec<f32> {
        let bytes = tiny_qwen3moe_bytes(31);
        let set = GgufSet::from_bytes(bytes).unwrap();
        let mut m = Qwen3Moe::load(&set).unwrap();
        if let Some(s) = scaling {
            m.set_rope_scaling(s).unwrap();
        }
        let mut st = m.new_state();
        m.forward_batch(&mut st, &prompt).unwrap()
    };
    let base = logits(None);
    // re-installing the file's own (unscaled) configuration is a no-op, bit for bit
    let explicit_none = logits(Some(RopeScaling::unscaled(10_000.0)));
    assert!(
        same_bits(&base, &explicit_none),
        "none must be bit-identical to the unscaled engine"
    );
    // a scaled run is finite and different
    let yarn = logits(Some(RopeScaling {
        kind: RopeScalingType::Yarn,
        factor: 2.0,
        orig_ctx: 262_144.0,
        ext_factor: 1.0,
        ..RopeScaling::unscaled(10_000.0)
    }));
    assert!(yarn.iter().all(|v| v.is_finite()));
    assert!(
        base.iter()
            .zip(&yarn)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "a scaled run must move the logits"
    );
    let linear = logits(Some(RopeScaling {
        kind: RopeScalingType::Linear,
        factor: 2.0,
        ..RopeScaling::unscaled(10_000.0)
    }));
    assert!(linear.iter().all(|v| v.is_finite()));
    assert!(
        base.iter()
            .zip(&linear)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "linear scaling must move the logits"
    );
}
