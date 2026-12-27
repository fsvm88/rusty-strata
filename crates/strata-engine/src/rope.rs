//! Rotary position embedding and its context-extension scaling (spec S04-R021, S17-R004, S20).

pub use strata_reference::rope::*;

use strata_gguf::{GgufSet, Value};

use crate::model::ModelError;

/// The rope-scaling values a command line or a config file carries (spec S20). `None` means the setting is
/// absent; every field overrides the model file's key of the same meaning ([`RopeScalingArgs::resolve`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RopeScalingArgs {
    /// The type (`--rope-scaling` / `model.rope_scaling`); `Some(None)` is the explicit opt-out.
    pub kind: Option<RopeScalingType>,
    /// `--rope-scale` / `model.rope_scale`.
    pub factor: Option<f64>,
    /// `--rope-freq-base` / `model.rope_freq_base`.
    pub freq_base: Option<f64>,
    /// `--rope-freq-scale` / `model.rope_freq_scale` (0 = `1/factor`).
    pub freq_scale: Option<f64>,
    /// `--yarn-orig-ctx` / `model.yarn_orig_ctx`.
    pub orig_ctx: Option<f64>,
    /// `--yarn-ext-factor` / `model.yarn_ext_factor` (negative = auto: 1 for yarn, 0 otherwise).
    pub ext_factor: Option<f64>,
    /// `--yarn-attn-factor` / `model.yarn_attn_factor`.
    pub attn_factor: Option<f64>,
    /// `--yarn-beta-fast` / `model.yarn_beta_fast`.
    pub beta_fast: Option<f64>,
    /// `--yarn-beta-slow` / `model.yarn_beta_slow`.
    pub beta_slow: Option<f64>,
}

impl RopeScalingArgs {
    /// Whether anything was given at all (all defaults = the flags and config say nothing).
    #[must_use]
    pub fn any(&self) -> bool {
        *self != Self::default()
    }

    /// Checks the given values' ranges, so a bad flag dies at startup and not inside the first rotation (spec
    /// S20). Finite first: a NaN passes every comparison.
    ///
    /// # Errors
    /// A message naming the offending value.
    pub fn check(&self) -> Result<(), String> {
        if let Some(f) = self.factor
            && !(f.is_finite() && f >= 1.0)
        {
            return Err(format!(
                "the rope scale must be a finite value >= 1 (it extends the context, not shrinks it), not {f}"
            ));
        }
        if let Some(b) = self.freq_base
            && !(b.is_finite() && b > 1.0)
        {
            return Err(format!(
                "the rope frequency base must be a finite value above 1, not {b}"
            ));
        }
        if let Some(s) = self.freq_scale
            && !(s.is_finite() && s >= 0.0)
        {
            return Err(format!(
                "the rope frequency scale must be finite and not negative (0 = 1/factor), not {s}"
            ));
        }
        if let Some(c) = self.orig_ctx
            && !(c.is_finite() && c > 0.0)
        {
            return Err(format!(
                "the original (trained) context must be a finite value above 0, not {c}"
            ));
        }
        if let Some(e) = self.ext_factor
            && !e.is_finite()
        {
            return Err(format!(
                "the YaRN ext factor must be finite (negative = auto), not {e}"
            ));
        }
        if let Some(a) = self.attn_factor
            && !(a.is_finite() && a > 0.0)
        {
            return Err(format!(
                "the attention factor must be finite and above 0, not {a}"
            ));
        }
        if let Some(b) = self.beta_fast
            && !(b.is_finite() && b > 0.0)
        {
            return Err(format!(
                "the YaRN beta-fast must be finite and above 0, not {b}"
            ));
        }
        if let Some(b) = self.beta_slow
            && !(b.is_finite() && b > 0.0)
        {
            return Err(format!(
                "the YaRN beta-slow must be finite and above 0, not {b}"
            ));
        }
        Ok(())
    }

    /// Resolves the flags/config over the model file's keys (`file`) and the defaults, the precedence of spec S20:
    /// an explicit setting wins over the model file, which wins over the defaults. `none` resets the scaling knobs
    /// (keeping the base); an absent ext factor is auto (1 for yarn, 0 otherwise). The result is validated as a
    /// whole.
    ///
    /// # Errors
    /// The message [`Self::check`] or [`RopeScaling::validate`] returns.
    pub fn resolve(&self, file: &RopeScaling) -> Result<RopeScaling, String> {
        self.check()?;
        let kind = self.kind.unwrap_or(file.kind);
        let auto_ext = auto_ext_factor(kind);
        let ext_factor = match self.ext_factor {
            Some(v) if v >= 0.0 => v,
            // auto: the file's own resolved value when its type stands, else the resolved type's default
            _ => {
                if self.kind.is_some() && self.kind != Some(file.kind) {
                    auto_ext
                } else {
                    file.ext_factor
                }
            }
        };
        let mut out = RopeScaling {
            kind,
            freq_base: self.freq_base.unwrap_or(file.freq_base),
            factor: self.factor.unwrap_or(file.factor),
            freq_scale_in: self.freq_scale.unwrap_or(0.0),
            orig_ctx: self.orig_ctx.unwrap_or(file.orig_ctx),
            ext_factor,
            attn_factor: self.attn_factor.unwrap_or(file.attn_factor),
            beta_fast: self.beta_fast.unwrap_or(file.beta_fast),
            beta_slow: self.beta_slow.unwrap_or(file.beta_slow),
        };
        if out.kind == RopeScalingType::None {
            // none is the trained rotation: the scaling knobs are inert, only the base survives (upstream generate.cpp)
            let base = out.freq_base;
            out = RopeScaling::none();
            out.freq_base = base;
        }
        out.validate()?;
        Ok(out)
    }
}

/// The extrapolation mix of a scaling type that none is given for (S20): all of it for YaRN, which is the only type that has one.
fn auto_ext_factor(kind: RopeScalingType) -> f64 {
    f64::from(u8::from(kind == RopeScalingType::Yarn))
}

/// Reads the `<arch>.rope.scaling.*` keys into a [`RopeScaling`] (spec S20). `base` is the model's
/// `rope.freq_base`, which is the scaling base unless overridden; absent keys leave the defaults (`none`).
///
/// Read keys: `rope.scaling.type` (`none`/`linear`/`yarn`, anything else is [`ModelError::Unsupported`]),
/// `rope.scaling.factor`, `rope.scaling.original_context_length` (all number types), `rope.scaling.yarn_ext_factor`
/// (absent = auto: 1 for yarn), `yarn_attn_factor`, `yarn_beta_fast`, `yarn_beta_slow`, and the legacy
/// `rope.scale_linear` (llama.cpp's old factor key: with no type key it means `linear` with that factor).
/// A `none` type resets the scaling knobs, keeping the base.
///
/// # Errors
/// [`ModelError::Key`] for a key of the wrong type, [`ModelError::Unsupported`] for an unknown type name,
/// [`ModelError::Hparam`] for a value that fails [`RopeScaling::validate`].
pub fn read_rope_scaling(
    set: &GgufSet,
    p: &dyn Fn(&str) -> String,
    base: f32,
) -> Result<RopeScaling, ModelError> {
    let type_key = p("rope.scaling.type");
    let kind = match set.get(&type_key) {
        None => RopeScalingType::None,
        Some(Value::Str(s)) => RopeScalingType::parse(s)
            .map_err(|why| ModelError::Unsupported(format!("{type_key}: {why}")))?,
        Some(_) => return Err(ModelError::Key(type_key)),
    };
    let number = |k: &str| -> Result<Option<f64>, ModelError> {
        match set.get(&p(k)) {
            None => Ok(None),
            Some(Value::F32(v)) => Ok(Some(f64::from(*v))),
            Some(Value::F64(v)) => Ok(Some(*v)),
            Some(v) => v
                .as_u64()
                .map(|n| Some(n as f64))
                .ok_or_else(|| ModelError::Key(p(k))),
        }
    };
    let explicit_factor = number("rope.scaling.factor")?;
    let mut kind = kind;
    let mut factor = explicit_factor.unwrap_or(1.0);
    if let Some(v) = number("rope.scale_linear")?
        && v != 1.0
    {
        if kind == RopeScalingType::None {
            // the legacy key alone means linear scaling with that factor (llama.cpp's old `rope.scale_linear`)
            kind = RopeScalingType::Linear;
            factor = v;
        } else if explicit_factor.is_none() {
            // an explicit `rope.scaling.factor` wins when it is there; otherwise the legacy key supplies it
            factor = v;
        }
    }
    let orig_ctx = number("rope.scaling.original_context_length")?.unwrap_or(262_144.0);
    let ext_factor =
        number("rope.scaling.yarn_ext_factor")?.unwrap_or_else(|| auto_ext_factor(kind));
    let mut scaling = RopeScaling {
        kind,
        freq_base: f64::from(base),
        factor,
        freq_scale_in: 0.0,
        orig_ctx,
        ext_factor,
        attn_factor: number("rope.scaling.yarn_attn_factor")?.unwrap_or(1.0),
        beta_fast: number("rope.scaling.yarn_beta_fast")?.unwrap_or(32.0),
        beta_slow: number("rope.scaling.yarn_beta_slow")?.unwrap_or(1.0),
    };
    if scaling.kind == RopeScalingType::None {
        scaling = RopeScaling::unscaled(base);
    }
    scaling
        .validate()
        .map_err(|why| ModelError::Hparam(format!("rope scaling: {why}")))?;
    Ok(scaling)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1u32 << 24) as f32 * 4.0 - 2.0
            })
            .collect()
    }

    #[test]
    fn real_layout_has_no_extra_track_pair() {
        // Swift and Qwen3.6: n_rot 64 (32 pairs), sections 11,11,10,0 (sum 32): no pair is on the extra track.
        let s: Sections = [11, 11, 10, 0];
        assert!((0..32).all(|p| !pair_on_extra_track(p, &s)));
        // [2,1,1,0] (the synthetic oracle layout): sum 4, none on the extra track.
        let s: Sections = [2, 1, 1, 0];
        assert!((0..4).all(|p| !pair_on_extra_track(p, &s)));
        // [1,1,1,1]: pair 3 is on the extra track (ggml: sector 3, 3 % 3 == 0 but 3 >= 3 * 1).
        let s: Sections = [1, 1, 1, 1];
        let extra: Vec<usize> = (0..8).filter(|&p| pair_on_extra_track(p, &s)).collect();
        assert_eq!(extra, vec![3, 7]);
    }

    #[test]
    fn real_layout_is_bit_identical_to_the_all_tracks_equal_rotation() {
        // The Swift layout at full size: head 256, n_rot 64, sections 11,11,10,0.
        let s: Sections = [11, 11, 10, 0];
        for pos in [0u32, 1, 5, 100, 1000, 4095] {
            let mut want = data(512, pos + 7);
            let mut got = want.clone();
            rope_text(&mut want, 256, 64, pos, 10_000.0);
            rope_text_with(&mut got, 256, 64, pos, 10_000.0, Some(&s));
            assert!(
                want.iter()
                    .zip(&got)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "pos {pos}: sections 11,11,10,0 changed bits"
            );
        }
    }

    #[test]
    fn extra_track_pair_is_not_rotated_and_the_others_are_unchanged() {
        // [1,1,1,1], n_rot 8 (4 pairs), head 8: pair 3 is on the extra track and must pass through.
        let s: Sections = [1, 1, 1, 1];
        for pos in [1u32, 2, 9] {
            let x0 = data(8, 3);
            let mut legacy = x0.clone();
            let mut got = x0.clone();
            rope_text(&mut legacy, 8, 8, pos, 10_000.0);
            rope_text_with(&mut got, 8, 8, pos, 10_000.0, Some(&s));
            // pair 3 elements are (3, 7): untouched
            assert_eq!(got[3].to_bits(), x0[3].to_bits());
            assert_eq!(got[7].to_bits(), x0[7].to_bits());
            // pairs 0..3 are the legacy rotation
            for i in [0usize, 1, 2, 4, 5, 6] {
                assert_eq!(
                    got[i].to_bits(),
                    legacy[i].to_bits(),
                    "pos {pos} element {i}"
                );
            }
        }
    }

    #[test]
    fn none_sections_is_the_legacy_rotation() {
        let mut a = data(32, 11);
        let mut b = a.clone();
        rope_text(&mut a, 16, 8, 5, 10_000.0);
        rope_text_with(&mut b, 16, 8, 5, 10_000.0, None);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    // covers S17d-R012
    #[test]
    fn norm_pairing_at_position_zero_is_the_identity() {
        let x0 = data(16, 21);
        let mut x = x0.clone();
        rope_text_interleaved(&mut x, 8, 8, 0, 10_000.0);
        assert!(x.iter().zip(&x0).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    // covers S17d-R012
    #[test]
    fn norm_pairing_matches_a_hand_computed_rotation() {
        // head 4, n_rot 4, base 10000: theta_scale = 10000^(-1/2) = 0.01. Pair 0 is (x0, x1) at angle 1 * pos,
        // pair 1 is (x2, x3) at angle 0.01 * pos. Input [1, 0, 0, 1] at pos 1.
        let mut x = [1.0f32, 0.0, 0.0, 1.0];
        rope_text_interleaved(&mut x, 4, 4, 1, 10_000.0);
        let (c0, s0) = (1f64.cos(), 1f64.sin());
        let (c1, s1) = (0.01f64.cos(), 0.01f64.sin());
        let want = [c0, s0, -s1, c1];
        for (g, w) in x.iter().zip(want) {
            assert!((f64::from(*g) - w).abs() < 1e-6, "got {g}, want {w}");
        }
    }

    // covers S17d-R012
    #[test]
    fn norm_pairing_is_the_neox_rotation_of_the_de_interleaved_layout_bit_for_bit() {
        // De-interleaving puts element 2i at slot i and 2i+1 at slot half + i, so the NEOX pair i of the permuted vector
        // is the NORM pair i of the original: the two rotations must agree bit for bit.
        let (hd, n_rot, pos) = (8usize, 8usize, 13u32);
        let x0 = data(3 * hd, 5);
        let mut norm = x0.clone();
        rope_text_interleaved(&mut norm, hd, n_rot, pos, 10_000.0);

        let half = n_rot / 2;
        let mut permuted = vec![0f32; x0.len()];
        for (h, head) in x0.chunks(hd).enumerate() {
            for i in 0..half {
                permuted[h * hd + i] = head[2 * i];
                permuted[h * hd + half + i] = head[2 * i + 1];
            }
        }
        rope_text(&mut permuted, hd, n_rot, pos, 10_000.0);
        let mut back = vec![0f32; x0.len()];
        for (h, head) in permuted.chunks(hd).enumerate() {
            for i in 0..half {
                back[h * hd + 2 * i] = head[i];
                back[h * hd + 2 * i + 1] = head[half + i];
            }
        }
        assert!(
            norm.iter()
                .zip(&back)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "NORM pairing differs from NEOX on the permuted layout"
        );
    }

    // covers S17d-R012
    #[test]
    fn norm_pairing_leaves_elements_beyond_n_rot_alone() {
        let x0 = data(16, 9);
        let mut x = x0.clone();
        rope_text_interleaved(&mut x, 8, 4, 7, 10_000.0);
        for h in 0..2 {
            for j in 4..8 {
                assert_eq!(x[h * 8 + j].to_bits(), x0[h * 8 + j].to_bits());
            }
        }
    }

    // covers S20-R002
    #[test]
    fn scaling_type_parses_llama_cpp_spellings() {
        assert_eq!(RopeScalingType::parse("none"), Ok(RopeScalingType::None));
        assert_eq!(
            RopeScalingType::parse("linear"),
            Ok(RopeScalingType::Linear)
        );
        assert_eq!(RopeScalingType::parse(" yarn "), Ok(RopeScalingType::Yarn));
        assert!(RopeScalingType::parse("yarn2").is_err());
        assert_eq!(RopeScalingType::None.name(), "none");
        assert_eq!(RopeScalingType::Linear.name(), "linear");
        assert_eq!(RopeScalingType::Yarn.name(), "yarn");
    }

    // covers S20-R003
    #[test]
    fn the_validity_rule_rejects_ranges_and_nan() {
        let mut s = RopeScaling {
            kind: RopeScalingType::Yarn,
            factor: 2.0,
            ext_factor: 1.0,
            ..RopeScaling::none()
        };
        assert_eq!(s.validate(), Ok(()));
        s.factor = 0.5;
        assert!(s.validate().unwrap_err().contains(">= 1"), "factor 0.5");
        s.factor = f64::NAN;
        assert!(s.validate().is_err(), "NaN factor passes no comparison");
        s.factor = 2.0;
        s.freq_base = 1.0;
        assert!(s.validate().is_err(), "base 1");
        s.freq_base = f64::INFINITY;
        assert!(s.validate().is_err(), "infinite base");
        s.freq_base = 1e7;
        s.attn_factor = 0.0;
        assert!(s.validate().is_err(), "zero attention factor");
        s.attn_factor = 1.0;
        s.beta_fast = 0.0;
        assert!(s.validate().is_err(), "zero beta");
        // none passes with any knobs (they are inert)
        let mut n = RopeScaling::none();
        n.factor = 0.0;
        n.ext_factor = -1.0;
        assert!(n.validate().is_ok());
    }

    // covers S20-R003
    #[test]
    fn corr_dims_clamps_low_and_high() {
        // The window is in PAIR indices. ggml clamps to `MAX(start, 0)` / `MIN(end, n_rot - 1)`.
        let mut s = RopeScaling {
            kind: RopeScalingType::Yarn,
            factor: 2.0,
            ext_factor: 1.0,
            ..RopeScaling::none()
        };
        s.orig_ctx = 8.0;
        assert_eq!(s.corr_dims(64), (0.0, 1.0));
        s.orig_ctx = 262_144.0;
        assert_eq!(s.corr_dims(64), (14.0, 22.0));
        s.orig_ctx = 1e15;
        assert_eq!(s.corr_dims(64), (58.0, 63.0));
    }
}
