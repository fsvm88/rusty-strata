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

use rayon::prelude::*;
use strata_gguf::{GgufSet, Value, f16_to_f32, f32_to_f16};

use crate::attention::{KvCache, KvFormat};
use crate::granitehybrid::gqa_attend_window;
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::moe::{ExpertSet, top_k};
use crate::moe_lm::tied_output;
use crate::ops::{dot, rms_norm, rms_norm_weighted, softmax};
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

struct Mlp<'a> {
    gate: Matrix<'a>,
    up: Matrix<'a>,
    down: Matrix<'a>,
}

struct MoeBranch<'a> {
    router: Matrix<'a>,
    /// `ffn_gate_inp.scale`: the router input's per-channel scale.
    router_scale: Vec<f32>,
    pre_norm_2: Vec<f32>,
    post_norm_1: Vec<f32>,
    post_norm_2: Vec<f32>,
    /// Fused gate/up (`2 * n_ff_exp` rows: gate first), or separate gate and up.
    gate_up: Option<ExpertSet<'a>>,
    gate: Option<ExpertSet<'a>>,
    up: Option<ExpertSet<'a>>,
    down: ExpertSet<'a>,
    /// `ffn_down_exps.scale`: one factor per expert on its down-projection output.
    down_scale: Option<Vec<f32>>,
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    attn: Attn<'a>,
    ffn_norm: Vec<f32>,
    mlp: Mlp<'a>,
    post_ffw_norm: Vec<f32>,
    moe: Option<Box<MoeBranch<'a>>>,
    out_scale: Option<f32>,
}

/// Prompt tokens per chunk of the batched forward.
const BATCH_CHUNK: usize = 64;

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

fn ints(set: &GgufSet, key: &str, n: usize) -> Result<Vec<usize>, ModelError> {
    match set.get(key) {
        Some(Value::Array(a)) => {
            let v: Option<Vec<usize>> = a
                .iter()
                .map(|x| match x {
                    Value::U32(v) => Some(*v as usize),
                    Value::I32(v) => usize::try_from(*v).ok(),
                    Value::U64(v) => Some(*v as usize),
                    _ => None,
                })
                .collect();
            let v = v.ok_or_else(|| ModelError::Key(key.to_owned()))?;
            if v.len() < n {
                return Err(ModelError::Key(key.to_owned()));
            }
            Ok(v[..n].to_vec())
        }
        Some(_) => Ok(vec![key_u(set, key)?; n]),
        None => Err(ModelError::Key(key.to_owned())),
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
        let n_kv = ints(set, &p("attention.head_count_kv"), n_layer)?;
        let swa = bools(set, &p("attention.sliding_window_pattern"), n_layer)?;
        let n_ff = ints(set, &p("feed_forward_length"), n_layer)?;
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
            rope_base_swa: if set.get(&p("rope.freq_base_swa")).is_some() {
                key_f(set, &p("rope.freq_base_swa"))?
            } else {
                key_f(set, &p("rope.freq_base"))?
            },
            window: key_u(set, &p("attention.sliding_window"))?,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            softcap: if set.get(&p("final_logit_softcapping")).is_some() {
                key_f(set, &p("final_logit_softcapping"))?
            } else {
                0.0
            },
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
        let rope_freqs = if set.tensor_info("rope_freqs.weight").is_some() {
            Some(f32_tensor(set, "rope_freqs.weight", hp.n_rot / 2)?)
        } else {
            None
        };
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
                let gate_up = if set.tensor_info(&t("ffn_gate_up_exps.weight")).is_some() {
                    Some(experts(
                        set,
                        &t("ffn_gate_up_exps.weight"),
                        e,
                        2 * hp.n_ff_exp,
                        n_expert,
                    )?)
                } else {
                    None
                };
                let (gate, up) = if gate_up.is_none() {
                    (
                        Some(experts(
                            set,
                            &t("ffn_gate_exps.weight"),
                            e,
                            hp.n_ff_exp,
                            n_expert,
                        )?),
                        Some(experts(
                            set,
                            &t("ffn_up_exps.weight"),
                            e,
                            hp.n_ff_exp,
                            n_expert,
                        )?),
                    )
                } else {
                    (None, None)
                };
                Some(Box::new(MoeBranch {
                    router: matrix(set, &t("ffn_gate_inp.weight"), e, n_expert)?,
                    router_scale: f32_tensor(set, &t("ffn_gate_inp.scale"), e)?,
                    pre_norm_2: f32_tensor(set, &t("pre_ffw_norm_2.weight"), e)?,
                    post_norm_1: f32_tensor(set, &t("post_ffw_norm_1.weight"), e)?,
                    post_norm_2: f32_tensor(set, &t("post_ffw_norm_2.weight"), e)?,
                    gate_up,
                    gate,
                    up,
                    down: experts(set, &t("ffn_down_exps.weight"), hp.n_ff_exp, e, n_expert)?,
                    down_scale: if set.tensor_info(&t("ffn_down_exps.scale")).is_some() {
                        Some(f32_tensor(set, &t("ffn_down_exps.scale"), n_expert)?)
                    } else {
                        None
                    },
                }))
            } else {
                None
            };
            layers.push(Layer {
                attn_norm: f32_tensor(set, &t("attn_norm.weight"), e)?,
                attn,
                ffn_norm: f32_tensor(set, &t("ffn_norm.weight"), e)?,
                mlp: Mlp {
                    gate: matrix(set, &t("ffn_gate.weight"), e, hp.n_ff)?,
                    up: matrix(set, &t("ffn_up.weight"), e, hp.n_ff)?,
                    down: matrix(set, &t("ffn_down.weight"), hp.n_ff, e)?,
                },
                post_ffw_norm: f32_tensor(set, &t("post_ffw_norm.weight"), e)?,
                moe,
                out_scale: if set.tensor_info(&t("layer_output_scale.weight")).is_some() {
                    Some(f32_tensor(set, &t("layer_output_scale.weight"), 1)?[0])
                } else {
                    None
                },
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

    /// The (scaled) embedding row of `token`.
    ///
    /// # Errors
    /// [`ModelError::BadToken`].
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        if token as usize >= self.hp.n_vocab {
            return Err(ModelError::BadToken(token));
        }
        let mut x = vec![0f32; self.hp.n_embd];
        self.tok_embd.row_into(token as usize, &mut x);
        let s = (self.hp.n_embd as f32).sqrt();
        x.iter_mut().for_each(|v| *v *= s);
        Ok(x)
    }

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
        let att = gqa_attend_window(cache, &qn, &kn, &vn, (nh, nkv, hd), 1.0, window);
        let mut res = vec![0f32; hp.n_embd];
        a.o.matvec(&att, &mut res);
        res
    }

    fn mlp(&self, m: &Mlp<'_>, x: &[f32]) -> Vec<f32> {
        let mut g = vec![0f32; m.gate.rows];
        let mut u = vec![0f32; m.up.rows];
        m.gate.matvec(x, &mut g);
        m.up.matvec(x, &mut u);
        for (gv, &uv) in g.iter_mut().zip(&u) {
            *gv = gelu(*gv) * uv;
        }
        let mut out = vec![0f32; m.down.rows];
        m.down.matvec(&g, &mut out);
        out
    }

    fn moe(&self, m: &MoeBranch<'_>, attn_out: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let e = hp.n_embd;
        // the router reads the plain-normalised attention output, scaled per channel
        let mut tmp = vec![0f32; e];
        rms_norm(attn_out, hp.eps, &mut tmp);
        let inv = 1.0 / (e as f32).sqrt();
        for (t, &s) in tmp.iter_mut().zip(&m.router_scale) {
            *t = (*t * inv) * s;
        }
        let mut logits = vec![0f32; hp.n_expert];
        m.router.matvec(&tmp, &mut logits);
        softmax(&mut logits);
        let sel = top_k(&logits, hp.n_expert_used);
        let mut weights: Vec<f32> = sel.iter().map(|&i| logits[i]).collect();
        let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
        weights.iter_mut().for_each(|w| *w /= sum);
        let mut x = vec![0f32; e];
        rms_norm_weighted(attn_out, &m.pre_norm_2, hp.eps, &mut x);
        let ff = hp.n_ff_exp;
        let runs: Vec<Vec<f32>> = sel
            .par_iter()
            .map(|&ex| {
                let mut g;
                let u;
                if let Some(gu) = &m.gate_up {
                    let mut both = vec![0f32; 2 * ff];
                    gu.get(ex).matvec_seq(&x, &mut both);
                    u = both.split_off(ff);
                    g = both;
                } else {
                    g = vec![0f32; ff];
                    let mut uu = vec![0f32; ff];
                    #[allow(clippy::expect_used, reason = "load() guarantees a separate gate and up when there is no fused gate_up (ADR 0040)")]
                    m.gate
                        .as_ref()
                        .expect("separate gate")
                        .get(ex)
                        .matvec_seq(&x, &mut g);
                    #[allow(clippy::expect_used, reason = "load() guarantees a separate gate and up when there is no fused gate_up (ADR 0040)")]
                    m.up.as_ref()
                        .expect("separate up")
                        .get(ex)
                        .matvec_seq(&x, &mut uu);
                    u = uu;
                }
                for (gv, &uv) in g.iter_mut().zip(&u) {
                    *gv = gelu(*gv) * uv;
                }
                let mut o = vec![0f32; e];
                m.down.get(ex).matvec_seq(&g, &mut o);
                if let Some(s) = &m.down_scale {
                    o.iter_mut().for_each(|v| *v *= s[ex]);
                }
                o
            })
            .collect();
        let mut out = vec![0f32; e];
        for (slot, run) in runs.iter().enumerate() {
            for (o, &t) in out.iter_mut().zip(run) {
                if slot == 0 {
                    *o = t * weights[slot];
                } else {
                    *o += t * weights[slot];
                }
            }
        }
        out
    }

    /// The routed branch for the `t` token rows of `attn_out` at once: the arithmetic of [`Self::moe`] per token (router input, softmax, top-k,
    /// weights, the order of the weighted sum), with the router and every routed expert applied to all the tokens that selected it through `matmul`,
    /// so each expert's weight rows are read once per chunk; every result is bit-identical to the one-token path.
    fn moe_batch(&self, m: &MoeBranch<'_>, attn_out: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let e = hp.n_embd;
        let inv = 1.0 / (e as f32).sqrt();
        let mut tmp = vec![0f32; t * e];
        for (a, o) in attn_out.chunks(e).zip(tmp.chunks_mut(e)) {
            rms_norm(a, hp.eps, o);
            for (v, &sc) in o.iter_mut().zip(&m.router_scale) {
                *v = (*v * inv) * sc;
            }
        }
        let mut logits = vec![0f32; t * hp.n_expert];
        m.router.matmul(&tmp, t, &mut logits);
        let mut sel_all: Vec<Vec<usize>> = Vec::with_capacity(t);
        let mut wts_all: Vec<Vec<f32>> = Vec::with_capacity(t);
        for lg in logits.chunks_mut(hp.n_expert) {
            softmax(lg);
            let sel = top_k(lg, hp.n_expert_used);
            let mut weights: Vec<f32> = sel.iter().map(|&i| lg[i]).collect();
            let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
            weights.iter_mut().for_each(|w| *w /= sum);
            sel_all.push(sel);
            wts_all.push(weights);
        }
        let mut xs = vec![0f32; t * e];
        for (a, o) in attn_out.chunks(e).zip(xs.chunks_mut(e)) {
            rms_norm_weighted(a, &m.pre_norm_2, hp.eps, o);
        }
        let ff = hp.n_ff_exp;
        let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); hp.n_expert];
        for (ti, s) in sel_all.iter().enumerate() {
            for (slot, &ex) in s.iter().enumerate() {
                by_expert[ex].push((ti, slot));
            }
        }
        let mut results: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); hp.n_expert_used]; t];
        for (ex, items) in by_expert.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let n = items.len();
            let gather: Vec<f32> = items
                .iter()
                .flat_map(|&(ti, _)| xs[ti * e..(ti + 1) * e].iter().copied())
                .collect();
            // activations `gelu(gate) * up` of the n gathered tokens, `[n][ff]`
            let mut act = vec![0f32; n * ff];
            if let Some(gu) = &m.gate_up {
                let mut both = vec![0f32; n * 2 * ff];
                gu.get(ex).matmul(&gather, n, &mut both);
                for k in 0..n {
                    let (g, u) = both[k * 2 * ff..(k + 1) * 2 * ff].split_at(ff);
                    for j in 0..ff {
                        act[k * ff + j] = gelu(g[j]) * u[j];
                    }
                }
            } else {
                let mut g = vec![0f32; n * ff];
                let mut u = vec![0f32; n * ff];
                #[allow(
                    clippy::expect_used,
                    reason = "load() guarantees a separate gate and up when there is no fused gate_up (ADR 0040)"
                )]
                m.gate
                    .as_ref()
                    .expect("separate gate")
                    .get(ex)
                    .matmul(&gather, n, &mut g);
                #[allow(
                    clippy::expect_used,
                    reason = "load() guarantees a separate gate and up when there is no fused gate_up (ADR 0040)"
                )]
                m.up.as_ref()
                    .expect("separate up")
                    .get(ex)
                    .matmul(&gather, n, &mut u);
                for j in 0..n * ff {
                    act[j] = gelu(g[j]) * u[j];
                }
            }
            let mut o = vec![0f32; n * e];
            m.down.get(ex).matmul(&act, n, &mut o);
            if let Some(sc) = &m.down_scale {
                o.iter_mut().for_each(|v| *v *= sc[ex]);
            }
            for (k, &(ti, slot)) in items.iter().enumerate() {
                results[ti][slot] = o[k * e..(k + 1) * e].to_vec();
            }
        }
        let mut out = vec![0f32; t * e];
        for ti in 0..t {
            let o = &mut out[ti * e..(ti + 1) * e];
            for (slot, run) in results[ti].iter().enumerate() {
                for (ov, &v) in o.iter_mut().zip(run) {
                    if slot == 0 {
                        *ov = v * wts_all[ti][slot];
                    } else {
                        *ov += v * wts_all[ti][slot];
                    }
                }
            }
        }
        out
    }

    /// Runs the layers in `range` on the `t` hidden vectors of `xs` (the tokens at positions `pos0 .. pos0 + t`): layer by layer, which gives the
    /// one-token path's result bit for bit because a layer's KV cache only depends on earlier tokens at that layer. Attention and the dense MLP take
    /// the tokens in order; the routed experts run batched ([`Self::moe_batch`]).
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
            let moe_out = layer.moe.as_ref().map(|m| self.moe_batch(m, &attn_out, t));
            let mut next = vec![0f32; t * e];
            for i in 0..t {
                let ao = &attn_out[i * e..(i + 1) * e];
                let mut normed = vec![0f32; e];
                rms_norm_weighted(ao, &layer.ffn_norm, hp.eps, &mut normed);
                let mut ffn = self.mlp(&layer.mlp, &normed);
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

    /// Runs the layers in `range` on the hidden vector of the token at position `pos`.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn forward_layers(
        &self,
        st: &mut SeqState,
        mut x: Vec<f32>,
        range: std::ops::Range<usize>,
        pos: u32,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let e = hp.n_embd;
        assert_eq!(x.len(), e, "hidden width");
        for il in range {
            let layer = &self.layers[il];
            let LayerState::Attn(cache) = &mut st.layers[il] else {
                unreachable!("gemma4 states hold attention caches only")
            };
            let mut cur = vec![0f32; e];
            rms_norm_weighted(&x, &layer.attn_norm, hp.eps, &mut cur);
            let att = self.attend(il, cache, &cur, pos);
            let mut post = vec![0f32; e];
            rms_norm_weighted(&att, &layer.attn.post_norm, hp.eps, &mut post);
            let attn_out: Vec<f32> = post.iter().zip(&x).map(|(a, r)| a + r).collect();
            ensure_finite(&attn_out, il, "attention output")?;
            // the dense MLP branch (and, with experts, the routed branch next to it)
            let mut normed = vec![0f32; e];
            rms_norm_weighted(&attn_out, &layer.ffn_norm, hp.eps, &mut normed);
            let mut ffn = self.mlp(&layer.mlp, &normed);
            if let Some(m) = &layer.moe {
                let mut one = vec![0f32; e];
                rms_norm_weighted(&ffn, &m.post_norm_1, hp.eps, &mut one);
                let moe = self.moe(m, &attn_out);
                let mut two = vec![0f32; e];
                rms_norm_weighted(&moe, &m.post_norm_2, hp.eps, &mut two);
                ffn = one.iter().zip(&two).map(|(a, b)| a + b).collect();
            }
            let mut fp = vec![0f32; e];
            rms_norm_weighted(&ffn, &layer.post_ffw_norm, hp.eps, &mut fp);
            x = fp.iter().zip(&attn_out).map(|(a, r)| a + r).collect();
            if let Some(s) = layer.out_scale {
                x.iter_mut().for_each(|v| *v *= s);
            }
            ensure_finite(&x, il, "layer output")?;
        }
        Ok(x)
    }

    /// The output norm and head on the residual `hidden` after the last layer, soft-capped.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let mut cur = vec![0f32; hp.n_embd];
        rms_norm_weighted(hidden, &self.output_norm, hp.eps, &mut cur);
        let mut logits = vec![0f32; hp.n_vocab];
        self.output.matvec(&cur, &mut logits);
        if hp.softcap != 0.0 {
            let c = hp.softcap;
            logits.iter_mut().for_each(|v| *v = (*v / c).tanh() * c);
        }
        ensure_finite(&logits, hp.n_layer, "logits")?;
        let _ = dot;
        Ok(logits)
    }

    /// Runs one token through the model and returns the logits.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
        let x = self.embed(token)?;
        let pos = st.pos;
        let x = self.forward_layers(st, x, 0..self.hp.n_layer, pos)?;
        let logits = self.head(&x)?;
        st.pos += 1;
        Ok(logits)
    }

    /// Runs `tokens` and returns the logits after the last one (token by token).
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.check_tokens(tokens)?;
        // all but the last token in chunks (layer by layer, the routed experts batched), the last one for its logits
        let (body, last) = tokens.split_at(tokens.len() - 1);
        for chunk in body.chunks(BATCH_CHUNK) {
            let mut xs = Vec::with_capacity(chunk.len() * self.hp.n_embd);
            for &t in chunk {
                xs.extend(self.embed(t)?);
            }
            let pos = st.pos;
            self.forward_layers_batch(st, xs, 0..self.hp.n_layer, pos)?;
            st.pos += chunk.len() as u32;
        }
        self.forward(st, last[0])
    }

    /// As [`Self::forward_batch`], returning the logits after every token, row after row.
    ///
    /// # Errors
    /// As [`Self::forward_batch`].
    pub fn forward_batch_all(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.check_tokens(tokens)?;
        let mut out = Vec::with_capacity(tokens.len() * self.hp.n_vocab);
        for &t in tokens {
            out.extend(self.forward(st, t)?);
        }
        Ok(out)
    }

    fn check_tokens(&self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::EmptyBatch);
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= self.hp.n_vocab) {
            return Err(ModelError::BadToken(bad));
        }
        Ok(())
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
        if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
        }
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
            if self.n_expert_used > self.n_expert {
                return Err(ModelError::Hparam(
                    "expert_used_count exceeds expert_count".into(),
                ));
            }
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
