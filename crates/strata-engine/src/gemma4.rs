//! The `gemma4` model (Google Gemma 4 text models, spec S17-R013): sliding-window and full attention layers with different
//! head widths, proportional rope on the full layers, and a feed-forward that is a dense GELU MLP, plus, in the MoE variants, a
//! parallel routed-expert branch.
//!
//! Per layer: `x -> attn_norm -> attention -> attn_post_norm -> + x`; then either one branch (`ffn_norm`, GELU MLP) or, with
//! experts, two (`ffn_norm`, MLP, `post_ffw_norm_1`; and `pre_ffw_norm_2`, a softmax-routed GELU expert FFN with a per-expert
//! output scale, `post_ffw_norm_2`) added together; then `post_ffw_norm` and the residual; finally an optional per-layer output
//! scale. The embedding is scaled by `sqrt(n_embd)` and the logits are soft-capped (`tanh(l / cap) * cap`). Attention has no
//! score scale (1.0), normalises the query, the key and the value (the value without weights), and, on layers without a value
//! projection, takes the value from the key projection.
//!
//! Not implemented (refused by name): per-layer embeddings (`embedding_length_per_layer_input` > 0), shared KV layers
//! (`attention.shared_kv_layers` > 0), bidirectional (non-causal) attention.
//!
//! Reference: llama.cpp `src/models/gemma4.cpp` (MIT, see `THIRD_PARTY_NOTICES.md`); the graph is re-derived from the spec, not
//! copied. CPU engine only.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use strata_gguf::{GgufSet, Value, f16_to_f32, f32_to_f16};

use crate::attention::{KvCache, KvFormat};
use crate::gqa::gqa_attend;
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::model_support::{
    check_expert_used, f_or, opt_f32_tensor, per_layer, reject_zero, seq_surface,
};
use crate::moe::{DenseFfn, ExpertSet, Routing, routed_sum};
use crate::moe_lm::{load_dense, tied_output};
use crate::ops::{rms_norm, rms_norm_weighted};
use crate::qwen3moe::opt_u;
use crate::rope::RopeScaling;

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "gemma4";

/// ggml's CPU GELU, as `ggml_vec_gelu_f32` runs it with `GGML_GELU_FP16` (llama.cpp's default): zero at or below -10, the
/// input at or above 10, and in between the tanh-approximated GELU of the input rounded to binary16, rounded to binary16
/// again (the lookup table `ggml_table_gelu_f16`). The synthetic oracle sees this rounding (about 1e-3 relative).
fn gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const COEF: f32 = 0.044_715;
    if x <= -10.0 {
        return 0.0;
    }
    if x >= 10.0 {
        return x;
    }
    let x = f16_to_f32(f32_to_f16(x));
    let y = 0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + COEF * x * x)).tanh());
    f16_to_f32(f32_to_f16(y))
}

/// Hyperparameters of a `gemma4` model.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4Hparams {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Head width of the full-attention layers.
    pub head_dim: usize,
    /// Head width of the sliding-window layers.
    pub head_dim_swa: usize,
    /// Rotated width of the full layers.
    pub n_rot: usize,
    /// Rotated width of the sliding-window layers.
    pub n_rot_swa: usize,
    /// RoPE base of the full layers.
    pub rope_base: f32,
    /// RoPE base of the sliding-window layers.
    pub rope_base_swa: f32,
    /// Sliding-window length.
    pub window: usize,
    /// RMS epsilon.
    pub eps: f32,
    /// Final logit soft-cap (0: none).
    pub softcap: f32,
    /// Dense MLP width.
    pub n_ff: usize,
    /// Routed experts (0: dense model).
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Routed expert width.
    pub n_ff_exp: usize,
    /// Vocabulary size.
    pub n_vocab: usize,
}

/// The attention weights of one layer.
struct Attn<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Option<Matrix<'a>>,
    o: Matrix<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_norm: Vec<f32>,
    swa: bool,
    n_head_kv: usize,
}

struct MoeBranch<'a> {
    router: Matrix<'a>,
    /// `ffn_gate_inp.scale`: the router input's per-channel scale.
    router_scale: Vec<f32>,
    pre_norm_2: Vec<f32>,
    post_norm_1: Vec<f32>,
    post_norm_2: Vec<f32>,
    /// The gate and the up projections; both are views of one tensor (`2 * n_ff_exp` rows: gate first) in a file that fuses them.
    gate: ExpertSet<'a>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
    /// `ffn_down_exps.scale`: one factor per expert on its down-projection output.
    down_scale: Option<Vec<f32>>,
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    attn: Attn<'a>,
    ffn_norm: Vec<f32>,
    mlp: DenseFfn<'a>,
    post_ffw_norm: Vec<f32>,
    moe: Option<Box<MoeBranch<'a>>>,
    out_scale: Option<f32>,
}

/// A loaded `gemma4` model borrowing the GGUF mapping.
pub struct Gemma4<'a> {
    /// Hyperparameters.
    pub hp: Gemma4Hparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    /// `rope_freqs.weight`: the frequency factors of the full layers (`n_rot / 2` values), when present.
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<Layer<'a>>,
}

fn bools(set: &GgufSet, key: &str, n: usize) -> Result<Vec<bool>, ModelError> {
    match set.get(key) {
        Some(Value::Array(a)) => {
            let v: Option<Vec<bool>> = a
                .iter()
                .map(|x| match x {
                    Value::Bool(b) => Some(*b),
                    _ => None,
                })
                .collect();
            let v = v.ok_or_else(|| ModelError::Key(key.to_owned()))?;
            if v.len() < n {
                return Err(ModelError::Key(key.to_owned()));
            }
            Ok(v[..n].to_vec())
        }
        _ => Err(ModelError::Key(key.to_owned())),
    }
}

impl<'a> Gemma4<'a> {
    /// Binds the model's hyperparameters and tensors from `set`.
    ///
    /// # Errors
    /// Wrong architecture (named), missing keys or tensors (named), shape mismatches (named), unsupported features and
    /// hyperparameters that cannot describe a runnable model.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if arch != ARCH {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let p = |s: &str| format!("{ARCH}.{s}");
        let n_layer = key_u(set, &p("block_count"))?;
        check_layer_count(n_layer)?;
        if n_layer == 0 {
            // the per-layer arrays below are indexed by layer, and `n_ff[0]` would panic on an empty one
            return Err(ModelError::Hparam("block_count is zero".into()));
        }
        if opt_u(set, &p("embedding_length_per_layer_input"))?.unwrap_or(0) > 0 {
            return Err(ModelError::Unsupported(
                "per-layer embeddings (embedding_length_per_layer_input > 0) are not implemented for gemma4".into(),
            ));
        }
        if opt_u(set, &p("attention.shared_kv_layers"))?.unwrap_or(0) > 0 {
            return Err(ModelError::Unsupported(
                "shared KV layers (attention.shared_kv_layers > 0) are not implemented for gemma4"
                    .into(),
            ));
        }
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        let n_kv = per_layer(set, &p("attention.head_count_kv"), n_layer)?;
        let swa = bools(set, &p("attention.sliding_window_pattern"), n_layer)?;
        let n_ff = per_layer(set, &p("feed_forward_length"), n_layer)?;
        if n_ff.iter().any(|&f| f != n_ff[0]) {
            return Err(ModelError::Unsupported(
                "per-layer feed_forward_length (double-wide MLPs) is not implemented for gemma4"
                    .into(),
            ));
        }
        let head_dim = key_u(set, &p("attention.key_length"))?;
        let head_dim_swa = opt_u(set, &p("attention.key_length_swa"))?.unwrap_or(head_dim);
        if key_u(set, &p("attention.value_length"))? != head_dim
            || opt_u(set, &p("attention.value_length_swa"))?.unwrap_or(head_dim_swa) != head_dim_swa
        {
            return Err(ModelError::Unsupported(
                "gemma4 needs attention.value_length equal to key_length (and the same for the sliding-window layers)"
                    .into(),
            ));
        }
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let n_expert = opt_u(set, &p("expert_count"))?.unwrap_or(0);
        let hp = Gemma4Hparams {
            n_layer,
            n_embd,
            n_head,
            head_dim,
            head_dim_swa,
            n_rot: opt_u(set, &p("rope.dimension_count"))?.unwrap_or(head_dim),
            n_rot_swa: opt_u(set, &p("rope.dimension_count_swa"))?.unwrap_or(head_dim_swa),
            rope_base: key_f(set, &p("rope.freq_base"))?,
            rope_base_swa: f_or(
                set,
                &p("rope.freq_base_swa"),
                key_f(set, &p("rope.freq_base"))?,
            )?,
            window: key_u(set, &p("attention.sliding_window"))?,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            softcap: f_or(set, &p("final_logit_softcapping"), 0.0)?,
            n_ff: n_ff[0],
            n_expert,
            n_expert_used: opt_u(set, &p("expert_used_count"))?.unwrap_or(0),
            n_ff_exp: opt_u(set, &p("expert_feed_forward_length"))?.unwrap_or(0),
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate(&n_kv, &swa)?;
        let e = n_embd;
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = tied_output(set, tok_embd, e, hp.n_vocab)?;
        let rope_freqs = opt_f32_tensor(set, "rope_freqs.weight", hp.n_rot / 2)?;
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let hd = if swa[il] { head_dim_swa } else { head_dim };
            let nkv = n_kv[il];
            let attn = Attn {
                q: matrix(set, &t("attn_q.weight"), e, n_head * hd)?,
                k: matrix(set, &t("attn_k.weight"), e, nkv * hd)?,
                v: if set.tensor_info(&t("attn_v.weight")).is_some() {
                    Some(matrix(set, &t("attn_v.weight"), e, nkv * hd)?)
                } else {
                    None
                },
                o: matrix(set, &t("attn_output.weight"), n_head * hd, e)?,
                q_norm: f32_tensor(set, &t("attn_q_norm.weight"), hd)?,
                k_norm: f32_tensor(set, &t("attn_k_norm.weight"), hd)?,
                post_norm: f32_tensor(set, &t("post_attention_norm.weight"), e)?,
                swa: swa[il],
                n_head_kv: nkv,
            };
            let moe = if set.tensor_info(&t("ffn_gate_inp.weight")).is_some() {
                let ff = hp.n_ff_exp;
                let (gate, up) = if set.tensor_info(&t("ffn_gate_up_exps.weight")).is_some() {
                    let both = experts(set, &t("ffn_gate_up_exps.weight"), e, 2 * ff, n_expert)?;
                    (both.rows_view(0, ff), both.rows_view(ff, ff))
                } else {
                    (
                        experts(set, &t("ffn_gate_exps.weight"), e, ff, n_expert)?,
                        experts(set, &t("ffn_up_exps.weight"), e, ff, n_expert)?,
                    )
                };
                Some(Box::new(MoeBranch {
                    router: matrix(set, &t("ffn_gate_inp.weight"), e, n_expert)?,
                    router_scale: f32_tensor(set, &t("ffn_gate_inp.scale"), e)?,
                    pre_norm_2: f32_tensor(set, &t("pre_ffw_norm_2.weight"), e)?,
                    post_norm_1: f32_tensor(set, &t("post_ffw_norm_1.weight"), e)?,
                    post_norm_2: f32_tensor(set, &t("post_ffw_norm_2.weight"), e)?,
                    gate,
                    up,
                    down: experts(set, &t("ffn_down_exps.weight"), hp.n_ff_exp, e, n_expert)?,
                    down_scale: opt_f32_tensor(set, &t("ffn_down_exps.scale"), n_expert)?,
                }))
            } else {
                None
            };
            layers.push(Layer {
                attn_norm: f32_tensor(set, &t("attn_norm.weight"), e)?,
                attn,
                ffn_norm: f32_tensor(set, &t("ffn_norm.weight"), e)?,
                mlp: load_dense(set, &t, "", e, hp.n_ff)?,
                post_ffw_norm: f32_tensor(set, &t("post_ffw_norm.weight"), e)?,
                moe,
                out_scale: opt_f32_tensor(set, &t("layer_output_scale.weight"), 1)?.map(|s| s[0]),
            });
        }
        Ok(Self {
            output_norm: f32_tensor(set, "output_norm.weight", e)?,
            hp,
            tok_embd,
            output,
            rope_freqs,
            layers,
        })
    }

    /// The width of one KV row of layer `il`.
    #[must_use]
    pub fn kv_row_width(&self, il: usize) -> usize {
        let a = &self.layers[il].attn;
        a.n_head_kv
            * if a.swa {
                self.hp.head_dim_swa
            } else {
                self.hp.head_dim
            }
    }

    /// The rope scaling in force: always the default (gemma4 applies none; S17-R013).
    #[must_use]
    pub fn rope_scaling(&self) -> RopeScaling {
        RopeScaling::default()
    }

    /// Accepts only the default scaling: gemma4 uses its own `rope_freqs` factors and no YaRN-style scaling.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] for any non-default scaling.
    pub fn set_rope_scaling(&mut self, scaling: RopeScaling) -> Result<(), ModelError> {
        if scaling == RopeScaling::default() {
            Ok(())
        } else {
            Err(ModelError::Hparam(
                "gemma4 does not support rope scaling overrides".to_owned(),
            ))
        }
    }

    /// The frequency factors of the full layers' rope (`n_rot / 2` values), when the file has them, for a device engine.
    #[must_use]
    pub fn rope_freqs(&self) -> Option<&[f32]> {
        self.rope_freqs.as_deref()
    }

    /// Is layer `il` a sliding-window layer?
    #[must_use]
    pub fn is_swa(&self, il: usize) -> bool {
        self.layers[il].attn.swa
    }

    /// A fresh sequence state (a KV cache per layer).
    #[must_use]
    pub fn new_state_with(&self, kv: KvFormat) -> SeqState {
        SeqState {
            pos: 0,
            layers: (0..self.hp.n_layer)
                .map(|_| LayerState::Attn(KvCache::new(kv)))
                .collect(),
        }
    }

    /// A fresh sequence state with full-precision KV.
    #[must_use]
    pub fn new_state(&self) -> SeqState {
        self.new_state_with(KvFormat::F32)
    }

    seq_surface!(
        tok = tok_embd,
        norm = output_norm,
        out = output,
        embed_sqrt = embed_sqrt,
        softcap = softcap
    );

    /// NEOX rope over the first `n_rot` elements of every `hd`-wide head of `x`, with the frequencies divided by `factors`
    /// when given (ggml `rope_ext` with `freq_factors`; the angle of pair `i` is `pos * base^(-2i/n_rot) / factors[i]`,
    /// accumulated by repeated f32 multiplication as ggml does).
    fn rope(x: &mut [f32], hd: usize, n_rot: usize, pos: u32, base: f32, factors: Option<&[f32]>) {
        let half = n_rot / 2;
        let theta_scale = base.powf(-2.0 / n_rot as f32);
        let mut theta = pos as f32;
        let mut cs = Vec::with_capacity(half);
        for i in 0..half {
            let ff = factors.map_or(1.0, |f| f[i]);
            let a = theta / ff;
            cs.push((a.cos(), a.sin()));
            theta *= theta_scale;
        }
        for head in x.chunks_mut(hd) {
            for (i, &(c, s)) in cs.iter().enumerate() {
                let (x0, x1) = (head[i], head[i + half]);
                head[i] = x0 * c - x1 * s;
                head[i + half] = x0 * s + x1 * c;
            }
        }
    }

    fn attend(&self, il: usize, cache: &mut KvCache, cur: &[f32], pos: u32) -> Vec<f32> {
        let hp = &self.hp;
        let a = &self.layers[il].attn;
        let (hd, n_rot, base) = if a.swa {
            (hp.head_dim_swa, hp.n_rot_swa, hp.rope_base_swa)
        } else {
            (hp.head_dim, hp.n_rot, hp.rope_base)
        };
        let (nh, nkv) = (hp.n_head, a.n_head_kv);
        let mut q = vec![0f32; nh * hd];
        let mut k = vec![0f32; nkv * hd];
        let mut v;
        match &a.v {
            Some(wv) => {
                v = vec![0f32; nkv * hd];
                Matrix::matvec_group(&mut [(&a.q, &mut q), (&a.k, &mut k), (wv, &mut v)], cur);
            }
            None => {
                Matrix::matvec_group(&mut [(&a.q, &mut q), (&a.k, &mut k)], cur);
                v = k.clone(); // no value projection: the value is the (raw) key projection
            }
        }
        // per-head RMS norms (the value's has no weights), then rope on the query and the key
        let norm_heads = |x: &[f32], w: Option<&[f32]>| -> Vec<f32> {
            let mut out = vec![0f32; x.len()];
            for (src, dst) in x.chunks(hd).zip(out.chunks_mut(hd)) {
                match w {
                    Some(w) => rms_norm_weighted(src, w, hp.eps, dst),
                    None => rms_norm(src, hp.eps, dst),
                }
            }
            out
        };
        let mut qn = norm_heads(&q, Some(&a.q_norm));
        let mut kn = norm_heads(&k, Some(&a.k_norm));
        let vn = norm_heads(&v, None);
        let factors = if a.swa {
            None
        } else {
            self.rope_freqs.as_deref()
        };
        Self::rope(&mut qn, hd, n_rot, pos, base, factors);
        Self::rope(&mut kn, hd, n_rot, pos, base, factors);
        let window = a.swa.then_some(hp.window);
        let att = gqa_attend(cache, &qn, &kn, &vn, (nh, nkv, hd), 1.0, window);
        a.o.rows(&att, 1, false)
    }

    /// `down(gelu(gate x) * (up x))` for the `t` rows of `xs`; `seq` as in [`Matrix::rows`].
    fn geglu_rows(m: [&Matrix<'_>; 3], xs: &[f32], t: usize, seq: bool) -> Vec<f32> {
        let mut g = m[0].rows(xs, t, seq);
        for (gv, uv) in g.iter_mut().zip(m[1].rows(xs, t, seq)) {
            *gv = gelu(*gv) * uv;
        }
        m[2].rows(&g, t, seq)
    }

    /// The routed branch for the `t` token rows of `attn_out`: the router reads the plain-normalised attention output, scaled per
    /// channel; the experts read it under their own norm.
    fn moe(&self, m: &MoeBranch<'_>, attn_out: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let e = hp.n_embd;
        let inv = 1.0 / (e as f32).sqrt();
        let mut router_in = vec![0f32; t * e];
        let mut xs = vec![0f32; t * e];
        for ((a, r), x) in attn_out
            .chunks(e)
            .zip(router_in.chunks_mut(e))
            .zip(xs.chunks_mut(e))
        {
            rms_norm(a, hp.eps, r);
            for (v, &sc) in r.iter_mut().zip(&m.router_scale) {
                *v = (*v * inv) * sc;
            }
            rms_norm_weighted(a, &m.pre_norm_2, hp.eps, x);
        }
        let routing = Routing {
            sigmoid: false,
            groups: (1, 1),
            used: hp.n_expert_used,
            norm: true,
            scale: 0.0,
        };
        let logits = m.router.rows(&router_in, t, false);
        let routes: Vec<_> = logits
            .chunks(hp.n_expert)
            .map(|lg| routing.route(lg, None))
            .collect();
        routed_sum(&xs, &routes, hp.n_expert, e, &|ex, x, n, seq| {
            let mats = [&m.gate.get(ex), &m.up.get(ex), &m.down.get(ex)];
            let mut o = Self::geglu_rows(mats, x, n, seq);
            if let Some(sc) = &m.down_scale {
                o.iter_mut().for_each(|v| *v *= sc[ex]);
            }
            o
        })
    }

    /// Runs the layers in `range` on the `t` hidden vectors of `xs` (the tokens at positions `pos0 .. pos0 + t`): layer by layer, which gives the
    /// one-token path's result bit for bit because a layer's KV cache only depends on earlier tokens at that layer. Attention and the dense MLP take
    /// the tokens in order; the routed experts take the chunk ([`Self::moe`]).
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn forward_layers_batch(
        &self,
        st: &mut SeqState,
        mut xs: Vec<f32>,
        range: std::ops::Range<usize>,
        pos0: u32,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let e = hp.n_embd;
        assert!(!xs.is_empty() && xs.len().is_multiple_of(e), "hidden rows");
        let t = xs.len() / e;
        for il in range {
            let layer = &self.layers[il];
            let LayerState::Attn(cache) = &mut st.layers[il] else {
                unreachable!("gemma4 states hold attention caches only")
            };
            // attention, post norm, residual: token by token (the cache grows in order)
            let mut attn_out = vec![0f32; t * e];
            for i in 0..t {
                let x = &xs[i * e..(i + 1) * e];
                let mut cur = vec![0f32; e];
                rms_norm_weighted(x, &layer.attn_norm, hp.eps, &mut cur);
                let att = self.attend(il, cache, &cur, pos0 + i as u32);
                let mut post = vec![0f32; e];
                rms_norm_weighted(&att, &layer.attn.post_norm, hp.eps, &mut post);
                for (o, (a, r)) in attn_out[i * e..(i + 1) * e]
                    .iter_mut()
                    .zip(post.iter().zip(x))
                {
                    *o = a + r;
                }
            }
            ensure_finite(&attn_out, il, "attention output")?;
            // the dense branch per token, the routed branch batched
            let moe_out = layer.moe.as_ref().map(|m| self.moe(m, &attn_out, t));
            let mut next = vec![0f32; t * e];
            for i in 0..t {
                let ao = &attn_out[i * e..(i + 1) * e];
                let mut normed = vec![0f32; e];
                rms_norm_weighted(ao, &layer.ffn_norm, hp.eps, &mut normed);
                let mlp = &layer.mlp;
                let mut ffn = Self::geglu_rows([&mlp.gate, &mlp.up, &mlp.down], &normed, 1, false);
                if let (Some(m), Some(mo)) = (&layer.moe, &moe_out) {
                    let mut one = vec![0f32; e];
                    rms_norm_weighted(&ffn, &m.post_norm_1, hp.eps, &mut one);
                    let mut two = vec![0f32; e];
                    rms_norm_weighted(&mo[i * e..(i + 1) * e], &m.post_norm_2, hp.eps, &mut two);
                    ffn = one.iter().zip(&two).map(|(a, b)| a + b).collect();
                }
                let mut fp = vec![0f32; e];
                rms_norm_weighted(&ffn, &layer.post_ffw_norm, hp.eps, &mut fp);
                let o = &mut next[i * e..(i + 1) * e];
                for (ov, (a, r)) in o.iter_mut().zip(fp.iter().zip(ao)) {
                    *ov = a + r;
                }
                if let Some(sc) = layer.out_scale {
                    o.iter_mut().for_each(|v| *v *= sc);
                }
            }
            ensure_finite(&next, il, "layer output")?;
            xs = next;
        }
        Ok(xs)
    }
}

impl Gemma4Hparams {
    /// Rejects values that would divide by zero, index out of range, or describe a graph this engine does not run.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self, n_kv: &[usize], swa: &[bool]) -> Result<(), ModelError> {
        check_layer_count(self.n_layer)?;
        let positive = [
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.key_length", self.head_dim),
            ("attention.key_length_swa", self.head_dim_swa),
            ("attention.sliding_window", self.window),
            ("feed_forward_length", self.n_ff),
            ("vocabulary size", self.n_vocab),
        ];
        reject_zero(&positive)?;
        if n_kv
            .iter()
            .any(|&k| k == 0 || !self.n_head.is_multiple_of(k))
        {
            return Err(ModelError::Hparam(
                "attention.head_count_kv must be positive and divide attention.head_count".into(),
            ));
        }
        // the query and output projections are `n_head * head_width` wide, on both the full and the SWA layers
        dim_mul(
            "attention.head_count * attention.key_length",
            self.n_head,
            self.head_dim,
        )?;
        dim_mul(
            "attention.head_count * attention.key_length_swa",
            self.n_head,
            self.head_dim_swa,
        )?;
        for (name, rot, hd) in [
            ("rope.dimension_count", self.n_rot, self.head_dim),
            (
                "rope.dimension_count_swa",
                self.n_rot_swa,
                self.head_dim_swa,
            ),
        ] {
            if rot > hd || !rot.is_multiple_of(2) {
                return Err(ModelError::Hparam(format!(
                    "{name} must be even and at most the head width"
                )));
            }
        }
        if self.n_expert > 0 {
            for (name, v) in [
                ("expert_used_count", self.n_expert_used),
                ("expert_feed_forward_length", self.n_ff_exp),
            ] {
                if v == 0 {
                    return Err(ModelError::Hparam(format!("{name} is zero")));
                }
            }
            dim_mul(
                "2 * expert_feed_forward_length (the fused gate+up width)",
                self.n_ff_exp,
                2,
            )?;
            check_expert_used(self.n_expert_used, self.n_expert)?;
        }
        if !(self.eps.is_finite() && self.eps > 0.0)
            || !(self.rope_base.is_finite() && self.rope_base > 0.0)
            || !(self.rope_base_swa.is_finite() && self.rope_base_swa > 0.0)
        {
            return Err(ModelError::Hparam(
                "rms epsilon and the rope bases must be positive and finite".into(),
            ));
        }
        let _ = swa;
        Ok(())
    }
}
