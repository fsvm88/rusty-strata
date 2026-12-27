//! Rotary position embedding for text positions (spec S04-R021, S17-R004, S20).
//!
//! Two pairings. NEOX (`qwen35moe`, `qwen4exp`, `qwen3moe`, `qwen2moe`, [`rope_text`]): pair `i` (`0..n_rot/2`) rotates elements
//! `(i, i + n_rot/2)`. NORM (`llama`, Mixtral, [`rope_text_interleaved`]): pair `i` rotates the adjacent elements `(2i, 2i+1)`. In both,
//! the angle is `pos * freq_base^(-2i/n_rot)`, accumulated by repeated multiplication as ggml does.
//!
//! Position tracks. An imrope model (`qwen35moe`, `qwen4exp`) reads four position tracks `[t, h, w, extra]` and
//! `rope.dimension_sections` assigns each pair to one of them (llama.cpp `ggml_mrope_cache_init`, imrope branch). A text
//! token has `P_t = P_h = P_w = pos` and `P_extra = 0` (llama.cpp `llm_graph_input_pos::set_input`). So for text, a pair
//! on the extra track has angle 0 (no rotation), and every other pair has angle `pos * freq_base^(-2i/n_rot)`.
//!
//! [`rope_text`] is the all-tracks-equal rotation (NEOX models, and the indexer keys of `qwen4exp`, which llama.cpp
//! rotates on the block position for all four tracks). [`rope_text_with`] applies the extra-track rule when given
//! sections.
//!
//! Context extension past the trained length is [`RopeScaling`] (spec S20): `none` (the default, the trained
//! angles), `linear` (position interpolation) or `yarn`. The scaled functions are [`rope_text_scaling`],
//! [`rope_text_with_scaling`] and [`rope_text_interleaved_scaling`]; the functions taking a bare `freq_base` are the
//! unscaled convenience wrappers (the pre-S20 signature, kept for callers and tests).

use std::f64::consts::PI;

/// `rope.dimension_sections` of an imrope model: the number of rotary pairs on each track `[t, h, w, extra]`.
pub type Sections = [usize; 4];

/// Whether rotary pair `pair` (`0..n_rot/2`) is on the extra position track, as in ggml's imrope branch.
/// `sections` must have a positive sum (the model loader checks this).
pub fn pair_on_extra_track(pair: usize, sections: &Sections) -> bool {
    let total: usize = sections.iter().sum();
    if total == 0 {
        // no track owns a pair: the loader refuses such a file, and a direct caller gets no extra-track pair
        // rather than a division by zero
        return false;
    }
    let [s_t, s_h, s_w, _] = *sections;
    let sector = pair % total;
    let on_t = sector.is_multiple_of(3) && sector < 3 * s_t;
    let on_h = sector % 3 == 1 && sector < 3 * s_h;
    let on_w = sector % 3 == 2 && sector < 3 * s_w;
    !(on_t || on_h || on_w)
}

/// Which context-extension scheme is applied (spec S20): llama.cpp's three rope scaling types.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RopeScalingType {
    /// The trained angles, exactly: the default, and a scaled run computes what it computed before S20.
    #[default]
    None,
    /// Position interpolation: every angle is shrunk by `freq_scale = 1/factor`, so `factor` positions cover the
    /// trained range.
    Linear,
    /// YaRN: the high-frequency pairs keep their trained angles (extrapolate), the low-frequency pairs are
    /// interpolated, the pairs between blend by a ramp, and a magnitude correction (`mscale`) keeps the attention
    /// temperature where training put it.
    Yarn,
}

impl RopeScalingType {
    /// The spelling the flags, the config file and the model file use.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Linear => "linear",
            Self::Yarn => "yarn",
        }
    }

    /// Parses `none`, `linear` or `yarn`.
    ///
    /// # Errors
    /// A message naming the valid spellings.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim() {
            "none" => Ok(Self::None),
            "linear" => Ok(Self::Linear),
            "yarn" => Ok(Self::Yarn),
            other => Err(format!(
                "unknown rope scaling type {other:?}: choose none, linear or yarn"
            )),
        }
    }
}

/// The one rope configuration (spec S20): the resolved values the rotation uses. The default is [`Self::none`],
/// the exact pre-S20 behaviour.
///
/// The math is ggml's `rope_yarn`/`rope_yarn_corr_dims`/`rope_yarn_ramp`, transcribed (the constants of upstream's
/// `rope_scaling.hpp`, which is itself the numerical contract). Angles are accumulated in f32 exactly as the
/// unscaled rotation does; the scaling multiplies/mixes that accumulated angle and the magnitude correction
/// multiplies cos/sin, as in ggml's `rope_yarn`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeScaling {
    /// Which scheme; `None` makes every other knob inert.
    pub kind: RopeScalingType,
    /// The rotation frequency base (`rope.freq_base`, the model's value unless overridden).
    pub freq_base: f64,
    /// How far past the trained context the run goes (`--rope-scale`); 1 = no extension.
    pub factor: f64,
    /// The raw ggml knob `freq_scale` (`--rope-freq-scale`); 0 = `1/factor`.
    pub freq_scale_in: f64,
    /// The context the model was trained over (`--yarn-orig-ctx`, `rope.scaling.original_context_length`).
    pub orig_ctx: f64,
    /// The YaRN correction depth (`--yarn-ext-factor`); 0 = interpolation only, 1 = full YaRN.
    pub ext_factor: f64,
    /// The extra magnitude scale (ggml's `attn_factor`, `--yarn-attn-factor`).
    pub attn_factor: f64,
    /// `--yarn-beta-fast`: the pair below which angles extrapolate.
    pub beta_fast: f64,
    /// `--yarn-beta-slow`: the pair above which angles interpolate.
    pub beta_slow: f64,
}

impl Default for RopeScaling {
    fn default() -> Self {
        Self::none()
    }
}

/// The factor between the angles of two neighbouring pairs, `freq_base ^ (-2 / n_rot)`. The angles come from repeated f32
/// multiplication with it, so every engine takes it from here: one that differs in the last bit gives other angles.
#[must_use]
pub fn theta_scale(freq_base: f32, n_rot: usize) -> f32 {
    freq_base.powf(-2.0 / n_rot as f32)
}

impl RopeScaling {
    /// [`theta_scale`] of this configuration's base.
    #[must_use]
    pub fn theta_scale(&self, n_rot: usize) -> f32 {
        theta_scale(self.freq_base as f32, n_rot)
    }

    /// The identity configuration: `freq_scale` 1, no correction, magnitude 1, base 1e7 (a model replaces the base
    /// with its own `rope.freq_base`). With it a scaled run computes exactly what the code computed before S20.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            kind: RopeScalingType::None,
            freq_base: 1.0e7,
            factor: 1.0,
            freq_scale_in: 0.0,
            orig_ctx: 262_144.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }

    /// No scaling with this frequency base: the rotation exactly as the pre-S20 functions computed it.
    #[must_use]
    pub const fn unscaled(freq_base: f32) -> Self {
        let mut s = Self::none();
        s.freq_base = freq_base as f64;
        s
    }

    /// Whether the trained angles are used (every knob is then inert).
    #[must_use]
    pub fn is_none(&self) -> bool {
        self.kind == RopeScalingType::None
    }

    /// The angle shrink. ggml's `freq_scale`: 1 means "the trained angles"; `1/factor` squeezes `factor`
    /// positions into the trained range. `none` is always 1.
    #[must_use]
    pub fn freq_scale(&self) -> f64 {
        if self.kind == RopeScalingType::None {
            return 1.0;
        }
        if self.freq_scale_in > 0.0 {
            self.freq_scale_in
        } else {
            1.0 / self.factor
        }
    }

    /// The magnitude correction ggml's `rope_yarn` multiplies cos and sin by. The log term rides on
    /// `ext_factor != 0` (not on the type): with the default knobs YaRN factor `F` gives `1 + 0.1*ln(F)`.
    #[must_use]
    pub fn mscale(&self) -> f64 {
        if self.ext_factor == 0.0 {
            self.attn_factor
        } else {
            self.attn_factor * (1.0 + 0.1 * (1.0 / self.freq_scale()).ln())
        }
    }

    /// The correction window in PAIR indices `(low, high)`: below `low` pairs extrapolate (keep the trained
    /// angles), above `high` they interpolate, in between they blend. Transcribed from ggml's
    /// `rope_yarn_corr_dims`.
    #[must_use]
    pub fn corr_dims(&self, n_rot: usize) -> (f64, f64) {
        let start =
            rope_yarn_corr_dim(n_rot as f64, self.orig_ctx, self.beta_fast, self.freq_base).floor();
        let end =
            rope_yarn_corr_dim(n_rot as f64, self.orig_ctx, self.beta_slow, self.freq_base).ceil();
        (start.max(0.0), end.min(n_rot as f64 - 1.0))
    }

    /// Why this configuration is unusable, or `None`. The one validity rule (spec S20): every value is tested with
    /// `is_finite` first, because a NaN passes every range comparison. `none` passes with any knob values - the
    /// knobs are inert there. Mirrors upstream's `rope_scaling_invalid`.
    #[must_use]
    pub fn invalid(&self) -> Option<String> {
        let finite = |v: f64| v.is_finite();
        if !finite(self.freq_base) || self.freq_base <= 1.0 {
            return Some("the frequency base must be a finite value above 1".into());
        }
        if self.kind == RopeScalingType::None {
            return None;
        }
        if !finite(self.factor) || self.factor < 1.0 {
            return Some("the scaling factor must be a finite value >= 1".into());
        }
        if !finite(self.freq_scale_in) || self.freq_scale_in < 0.0 {
            return Some("the frequency scale must be finite and positive (0 = 1/factor)".into());
        }
        let fs = self.freq_scale();
        if !finite(fs) || fs <= 0.0 {
            return Some("the resolved frequency scale must be a finite positive value".into());
        }
        if !finite(self.orig_ctx) || self.orig_ctx < 1.0 {
            return Some("the original (trained) context must be finite and > 0".into());
        }
        if !finite(self.ext_factor) || self.ext_factor < 0.0 {
            return Some("the YaRN ext factor must be finite and >= 0".into());
        }
        if !finite(self.attn_factor) || self.attn_factor <= 0.0 {
            return Some("the attention factor must be finite and > 0".into());
        }
        if !finite(self.beta_fast)
            || self.beta_fast <= 0.0
            || !finite(self.beta_slow)
            || self.beta_slow <= 0.0
        {
            return Some("the YaRN betas must be finite and > 0".into());
        }
        if !finite(self.mscale()) || self.mscale() <= 0.0 {
            return Some("the resolved magnitude correction must be finite and > 0".into());
        }
        None
    }

    /// [`Self::invalid`] as a `Result`.
    ///
    /// # Errors
    /// The message [`Self::invalid`] returns.
    pub fn validate(&self) -> Result<(), String> {
        match self.invalid() {
            Some(why) => Err(why),
            None => Ok(()),
        }
    }
}

/// ggml/src/ggml.c: "Apparently solving `n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims)` for x, we get
/// `corr_dim(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))`", with `n_rot` here the
/// `beta_fast`/`beta_slow` knob. float64, as upstream's transcription of it.
fn rope_yarn_corr_dim(n_dims: f64, n_ctx_orig: f64, beta: f64, base: f64) -> f64 {
    n_dims * (n_ctx_orig / (beta * 2.0 * PI)).ln() / (2.0 * base.ln())
}

/// The ramp between extrapolation (1) and interpolation (0), at PAIR index `pair`.
///
/// ggml `rope_yarn_ramp`: `1 - clamp(y, 0, 1)` with `y = (pair - low) / max(0.001, high - low)`. llama.cpp passes
/// the even dim index `i0`; this takes the pair index (`i0/2`), the convention every Strata rope kernel uses. The
/// 0.001 floor on the denominator is ggml's, kept verbatim: `corr_dims` can produce `low == high`.
#[must_use]
pub fn rope_yarn_ramp(low: f32, high: f32, pair: usize) -> f32 {
    let span = if high - low > 0.001 {
        high - low
    } else {
        0.001
    };
    let y = (pair as f32 - low) / span;
    1.0 - y.clamp(0.0, 1.0)
}

/// The `(cos, sin)` of every rotary pair (`n_rot / 2` of them) at text position `pos` under `scaling`, shared by
/// both pairings. Pairs on the extra imrope track get angle 0 (with scaling, the magnitude correction still
/// applies, exactly as it does to any pair at angle 0).
///
/// The angle of pair `i` is `pos * theta_scale^i` (`theta_scale = freq_base^(-2/n_rot)`), accumulated by repeated
/// f32 multiplication exactly as ggml does; `scaling` then applies ggml's `rope_yarn` to that angle (with `none`
/// the angle passes through unchanged, bit for bit).
#[must_use]
pub fn rope_pair_cos_sin(
    n_rot: usize,
    pos: u32,
    scaling: &RopeScaling,
    sections: Option<&Sections>,
) -> Vec<(f32, f32)> {
    let half = n_rot / 2;
    let base = scaling.freq_base as f32;
    let theta_scale = theta_scale(base, n_rot);
    let none = scaling.is_none();
    let (corr_low, corr_high, freq_scale, attn_factor, ext_factor) = if none {
        (0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.0f32)
    } else {
        let (low, high) = scaling.corr_dims(n_rot);
        (
            low as f32,
            high as f32,
            scaling.freq_scale() as f32,
            scaling.attn_factor as f32,
            scaling.ext_factor as f32,
        )
    };
    let mut cs = Vec::with_capacity(half);
    let mut theta = pos as f32;
    for pair in 0..half {
        let on_extra = sections.is_some_and(|s| pair_on_extra_track(pair, s));
        let theta_extrap = if on_extra { 0.0 } else { theta };
        cs.push(if none {
            (theta_extrap.cos(), theta_extrap.sin())
        } else {
            // ggml-cuda/rope.cu `rope_yarn`: the interpolation always, the correction mixed on top.
            let mut angle = freq_scale * theta_extrap;
            let mut mscale = attn_factor;
            if ext_factor != 0.0 {
                let ramp_mix = rope_yarn_ramp(corr_low, corr_high, pair) * ext_factor;
                angle = angle * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
                mscale *= 1.0 + 0.1 * (1.0 / freq_scale).ln();
            }
            (angle.cos() * mscale, angle.sin() * mscale)
        });
        theta *= theta_scale;
    }
    cs
}

/// Rotates the first `n_rot` elements of every head in `x` (`heads * head_dim` values) for position `pos` under
/// `scaling`, with every pair at the text position (no extra track). Elements beyond `n_rot` pass through.
pub fn rope_text_scaling(
    x: &mut [f32],
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    scaling: &RopeScaling,
) {
    rope_text_with_scaling(x, head_dim, n_rot, pos, scaling, None);
}

/// As [`rope_text_scaling`]. With `sections`, the pairs on the extra track (see [`pair_on_extra_track`]) get angle
/// 0, as llama.cpp computes them for a text token. With `None` this is exactly [`rope_text_scaling`].
pub fn rope_text_with_scaling(
    x: &mut [f32],
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    scaling: &RopeScaling,
    sections: Option<&Sections>,
) {
    let half = n_rot / 2;
    let cs = rope_pair_cos_sin(n_rot, pos, scaling, sections);
    for head in x.chunks_exact_mut(head_dim) {
        for (i, &(c, s)) in cs.iter().enumerate() {
            let (x0, x1) = (head[i], head[i + half]);
            // llama.cpp's compiled rope: one fma per output (S17c-U12)
            head[i] = x0.mul_add(c, -(x1 * s));
            head[i + half] = x0.mul_add(s, x1 * c);
        }
    }
}

/// Rotates the first `n_rot` elements of every head in `x` under `scaling`, with the NORM pairing of llama.cpp
/// `LLAMA_ROPE_TYPE_NORM` (used by `llama`, spec S17d-R012): pair `i` is the adjacent elements `(2i, 2i + 1)`, and
/// its angle is the same angle [`rope_text_scaling`] gives pair `i` of the NEOX layout. Elements beyond `n_rot`
/// pass through.
pub fn rope_text_interleaved_scaling(
    x: &mut [f32],
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    scaling: &RopeScaling,
) {
    let cs = rope_pair_cos_sin(n_rot, pos, scaling, None);
    for head in x.chunks_exact_mut(head_dim) {
        for (i, &(c, s)) in cs.iter().enumerate() {
            let (x0, x1) = (head[2 * i], head[2 * i + 1]);
            head[2 * i] = x0.mul_add(c, -(x1 * s));
            head[2 * i + 1] = x0.mul_add(s, x1 * c);
        }
    }
}

/// Rotates the first `n_rot` elements of every head in `x` (`heads * head_dim` values) for position `pos`, with every
/// pair at the text position (no extra track). Elements beyond `n_rot` pass through. This is
/// [`rope_text_scaling`] with the unscaled rotation: the pre-S20 function.
pub fn rope_text(x: &mut [f32], head_dim: usize, n_rot: usize, pos: u32, freq_base: f32) {
    rope_text_with(x, head_dim, n_rot, pos, freq_base, None);
}

/// As [`rope_text`]. With `sections`, the pairs on the extra track (see [`pair_on_extra_track`]) get angle 0, as llama.cpp
/// computes them for a text token. With `None` this is exactly [`rope_text`].
///
/// The angle of a pair is `pos * theta_scale^i` accumulated by repeated f32 multiplication exactly as ggml does
/// (`theta_scale = freq_base^(-2/n_rot)`), then `cos`/`sin` in f32.
pub fn rope_text_with(
    x: &mut [f32],
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    freq_base: f32,
    sections: Option<&Sections>,
) {
    rope_text_with_scaling(
        x,
        head_dim,
        n_rot,
        pos,
        &RopeScaling::unscaled(freq_base),
        sections,
    );
}

/// Rotates the first `n_rot` elements of every head in `x` for text position `pos`, with the NORM pairing of llama.cpp
/// `LLAMA_ROPE_TYPE_NORM` (used by `llama`, spec S17d-R012): pair `i` is the adjacent elements `(2i, 2i + 1)`, and its
/// angle is `pos * freq_base^(-2i/n_rot)`, the same angle [`rope_text`] gives pair `i` of the NEOX layout. Elements
/// beyond `n_rot` pass through. This is [`rope_text_interleaved_scaling`] with the unscaled rotation.
pub fn rope_text_interleaved(
    x: &mut [f32],
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    freq_base: f32,
) {
    rope_text_interleaved_scaling(x, head_dim, n_rot, pos, &RopeScaling::unscaled(freq_base));
}
