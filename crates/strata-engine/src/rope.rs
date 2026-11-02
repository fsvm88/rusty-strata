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

use strata_gguf::{GgufSet, Value};

use crate::model::ModelError;

/// `rope.dimension_sections` of an imrope model: the number of rotary pairs on each track `[t, h, w, extra]`.
pub type Sections = [usize; 4];

/// Whether rotary pair `pair` (`0..n_rot/2`) is on the extra position track, as in ggml's imrope branch.
/// `sections` must have a positive sum (the model loader checks this).
pub fn pair_on_extra_track(pair: usize, sections: &Sections) -> bool {
    let total: usize = sections.iter().sum();
    debug_assert!(total > 0, "imrope sections must have a positive sum");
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

impl RopeScaling {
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
    let theta_scale = base.powf(-2.0 / n_rot as f32);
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
        let auto_ext = if kind == RopeScalingType::Yarn {
            1.0
        } else {
            0.0
        };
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
    let ext_factor = number("rope.scaling.yarn_ext_factor")?.unwrap_or_else(|| {
        if kind == RopeScalingType::Yarn {
            1.0
        } else {
            0.0
        }
    });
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
