//! `gpt-oss` (llama.cpp `LLM_ARCH_OPENAI_MOE`, spec S17e): grouped-query attention with biases, NEOX RoPE, a learned
//! attention sink per head and a sliding window on every other layer, then a post-attention RMS norm and a MoE
//! feed-forward with biased experts, a biased router, softmax over the selected logits and the clamped `swiglu_oai`
//! activation. The expert weights are normally MXFP4 (S01-R028). No shared expert, no QK-norm.
//!
//! Reference: llama.cpp `src/models/openai-moe.cpp`, `llama-graph.cpp` (`build_moe_ffn` with
//! `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT`, `LLM_FFN_SWIGLU_OAI_MOE`), `ggml-cpu/ops.cpp` (`swiglu_oai`,
//! `soft_max_ext` with sinks) and `llama-hparams.cpp` (`set_swa_pattern`, `is_masked_swa`), MIT, see
//! `THIRD_PARTY_NOTICES.md`. The graph is re-derived from the spec, not copied.
//!
//! The KV cache keeps every position, also on the sliding-window layers: the window is applied by the score loop. That is
//! the same arithmetic as llama.cpp's masked attention; it costs memory a window-sized cache would save (S17e-U3).
//! `forward_batch` runs the tokens of a chunk one after another and is bit-identical to feeding them one by one by
//! construction (S17e-R008); it has no batched kernels yet.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use std::ops::Range;

use rayon::prelude::*;
use strata_gguf::{GgufSet, Value};

use crate::attention::{KvCache, KvFormat};
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::moe::{ExpertSet, top_k};
use crate::ops::{dot, rms_norm_weighted, softmax, softmax_with_sink};
use crate::qwen3moe::opt_u;
use crate::rope::{RopeScaling, read_rope_scaling, rope_text_scaling};

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "gpt-oss";

/// The `swiglu_oai` constants (llama.cpp hard-codes them in `build_moe_ffn`).
const SWIGLU_ALPHA: f32 = 1.702;
const SWIGLU_LIMIT: f32 = 7.0;

/// Hyperparameters of a `gpt-oss` model (spec S17e, hparams table).
#[derive(Debug, Clone, PartialEq)]
pub struct GptOssHparams {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads.
    pub n_head_kv: usize,
    /// Head dimension (keys, values and the rotated part).
    pub head_dim: usize,
    /// Experts per layer.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Expert FFN width.
    pub n_ff_exp: usize,
    /// RoPE base.
    pub rope_base: f32,
    /// RMS epsilon.
    pub eps: f32,
    /// Sliding-window length of the windowed layers.
    pub n_swa: usize,
    /// Which layers use the sliding window.
    pub swa: Vec<bool>,
    /// Scale applied to the selected expert weights (`0` or `1`: none).
    pub expert_weights_scale: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

impl GptOssHparams {
    /// Rejects values that would divide by zero, index out of range or describe a graph the reference does not run.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        let bad = |m: &str| Err(ModelError::Hparam(m.to_owned()));
        check_layer_count(self.n_layer)?;
        let positive = [
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.head_count_kv", self.n_head_kv),
            ("attention.key_length", self.head_dim),
            ("expert_count", self.n_expert),
            ("expert_used_count", self.n_expert_used),
            ("expert_feed_forward_length", self.n_ff_exp),
            ("attention.sliding_window", self.n_swa),
            ("vocabulary size", self.n_vocab),
        ];
        if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
        }
        if !self.n_head.is_multiple_of(self.n_head_kv) {
            return bad("attention.head_count is not a multiple of head_count_kv");
        }
        if self.n_expert_used > self.n_expert {
            return bad("expert_used_count exceeds expert_count");
        }
        if !self.head_dim.is_multiple_of(2) {
            return bad("attention.key_length (the rotated width) must be even");
        }
        dim_mul(
            "attention.head_count * attention.key_length",
            self.n_head,
            self.head_dim,
        )?;
        // the per-expert bias vectors are `n_expert * n_ff_exp` and `n_expert * n_embd` long
        dim_mul(
            "expert_feed_forward_length * expert_count",
            self.n_ff_exp,
            self.n_expert,
        )?;
        dim_mul(
            "embedding_length * expert_count",
            self.n_embd,
            self.n_expert,
        )?;
        if self.swa.len() != self.n_layer {
            return bad("the sliding-window pattern does not cover every layer");
        }
        if !(self.eps.is_finite()
            && self.eps > 0.0
            && self.rope_base.is_finite()
            && self.rope_base > 0.0
            && self.expert_weights_scale.is_finite())
        {
            return bad(
                "rms epsilon, rope base and expert weight scale must be finite and the first two positive",
            );
        }
        Ok(())
    }
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    bo: Vec<f32>,
    sinks: Vec<f32>,
    router: Matrix<'a>,
    router_b: Vec<f32>,
    gate: ExpertSet<'a>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
    gate_b: Vec<f32>,
    up_b: Vec<f32>,
    down_b: Vec<f32>,
}

/// The routing probe of [`GptOss::forward_traced`]: called with `(layer, selected experts, their weights)`.
pub type RouteProbe<'a> = dyn FnMut(usize, &[usize], &[f32]) + 'a;

/// The attention biases (each absent when the file has none) and sink logits of one layer ([`GptOss::attn_bias_sinks`]).
pub struct AttnBiasSinks<'a> {
    /// The query bias.
    pub q: Option<&'a [f32]>,
    /// The key bias.
    pub k: Option<&'a [f32]>,
    /// The value bias.
    pub v: Option<&'a [f32]>,
    /// The sink logit of every query head.
    pub sinks: &'a [f32],
}

/// A loaded `gpt-oss` model borrowing the GGUF mapping.
pub struct GptOss<'a> {
    /// Hyperparameters.
    pub hp: GptOssHparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    rope_scaling: RopeScaling,
}

/// Tensors that change the arithmetic and that this engine does not implement (S17e-R003). Their presence is an error.
fn reject_unsupported_tensors(set: &GgufSet, n_layer: usize) -> Result<(), ModelError> {
    for il in 0..n_layer {
        for s in [
            "attn_qkv.weight",
            "attn_qkv.bias",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_gate_up_exps.weight",
            "ffn_gate_up_exps.bias",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "rope_freqs.weight",
            "ffn_gate_exps.scale",
            "ffn_up_exps.scale",
            "ffn_down_exps.scale",
            "attn_q.scale",
            "attn_k.scale",
            "attn_v.scale",
            "attn_output.scale",
        ] {
            let name = format!("blk.{il}.{s}");
            if set.tensor_info(&name).is_some() {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name}: fused QKV or gate/up, QK-norm, a shared expert, RoPE factors and scales are not part \
                     of the gpt-oss graph in this engine"
                )));
            }
        }
    }
    Ok(())
}

impl<'a> GptOss<'a> {
    /// Binds the model's hyperparameters and tensors from `set` (S17e-R001, R002, R003).
    ///
    /// # Errors
    /// Wrong architecture (named), missing keys or tensors (named), shape mismatches (named), unsupported features
    /// and hyperparameters that cannot describe a runnable model.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if arch != ARCH {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let p = |s: &str| format!("{ARCH}.{s}");
        for key in ["expert_feed_forward_length", "attention.head_count_kv"] {
            if matches!(set.get(&p(key)), Some(Value::Array(_))) {
                return Err(ModelError::Unsupported(format!(
                    "{} is per-layer (an array); only one value is implemented",
                    p(key)
                )));
            }
        }
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        let default_head = n_embd.checked_div(n_head).unwrap_or(0);
        let head_dim = opt_u(set, &p("attention.key_length"))?.unwrap_or(default_head);
        let value_len = opt_u(set, &p("attention.value_length"))?.unwrap_or(default_head);
        if value_len != head_dim {
            return Err(ModelError::Hparam(format!(
                "attention.value_length ({value_len}) must equal attention.key_length ({head_dim}) for gpt-oss"
            )));
        }
        let n_rot = opt_u(set, &p("rope.dimension_count"))?.unwrap_or(head_dim);
        if n_rot != head_dim {
            return Err(ModelError::Hparam(format!(
                "rope.dimension_count ({n_rot}) must equal attention.key_length ({head_dim}) for gpt-oss"
            )));
        }
        let n_layer = key_u(set, &p("block_count"))?;
        check_layer_count(n_layer)?;
        let swa = match set.get(&p("attention.sliding_window_pattern")) {
            None => swa_pattern(n_layer, 2),
            Some(Value::Array(_)) => {
                return Err(ModelError::Unsupported(format!(
                    "{} is a per-layer array; only a numeric pattern is implemented",
                    p("attention.sliding_window_pattern")
                )));
            }
            Some(_) => swa_pattern(n_layer, key_u(set, &p("attention.sliding_window_pattern"))?),
        };
        let rope_base = if set.get(&p("rope.freq_base")).is_some() {
            key_f(set, &p("rope.freq_base"))?
        } else {
            10_000.0
        };
        if set.get(&p("rope.freq_base_swa")).is_some()
            && key_f(set, &p("rope.freq_base_swa"))? != rope_base
        {
            return Err(ModelError::Unsupported(
                "rope.freq_base_swa differs from rope.freq_base: a second rope base is not implemented".into(),
            ));
        }
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let hp = GptOssHparams {
            n_layer,
            n_embd,
            n_head,
            n_head_kv: opt_u(set, &p("attention.head_count_kv"))?.unwrap_or(n_head),
            head_dim,
            n_expert: key_u(set, &p("expert_count"))?,
            n_expert_used: key_u(set, &p("expert_used_count"))?,
            n_ff_exp: key_u(set, &p("expert_feed_forward_length"))?,
            rope_base,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            n_swa: key_u(set, &p("attention.sliding_window"))?,
            swa,
            expert_weights_scale: if set.get(&p("expert_weights_scale")).is_some() {
                key_f(set, &p("expert_weights_scale"))?
            } else {
                0.0
            },
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate()?;
        reject_unsupported_tensors(set, hp.n_layer)?;
        let rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;

        let (e, hd, nh, nkv, ne, nff) = (
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
            hp.n_expert,
            hp.n_ff_exp,
        );
        let bias = |name: &str, len: usize| -> Result<Option<Vec<f32>>, ModelError> {
            if set.tensor_info(name).is_some() {
                f32_tensor(set, name, len).map(Some)
            } else {
                Ok(None)
            }
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            layers.push(Layer {
                attn_norm: f32_tensor(set, &t("attn_norm.weight"), e)?,
                post_norm: f32_tensor(set, &t("post_attention_norm.weight"), e)?,
                q: matrix(set, &t("attn_q.weight"), e, nh * hd)?,
                k: matrix(set, &t("attn_k.weight"), e, nkv * hd)?,
                v: matrix(set, &t("attn_v.weight"), e, nkv * hd)?,
                o: matrix(set, &t("attn_output.weight"), nh * hd, e)?,
                bq: bias(&t("attn_q.bias"), nh * hd)?,
                bk: bias(&t("attn_k.bias"), nkv * hd)?,
                bv: bias(&t("attn_v.bias"), nkv * hd)?,
                bo: f32_tensor(set, &t("attn_output.bias"), e)?,
                sinks: f32_tensor(set, &t("attn_sinks.weight"), nh)?,
                router: matrix(set, &t("ffn_gate_inp.weight"), e, ne)?,
                router_b: f32_tensor(set, &t("ffn_gate_inp.bias"), ne)?,
                gate: experts(set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                up: experts(set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                down: experts(set, &t("ffn_down_exps.weight"), nff, e, ne)?,
                gate_b: f32_tensor(set, &t("ffn_gate_exps.bias"), nff * ne)?,
                up_b: f32_tensor(set, &t("ffn_up_exps.bias"), nff * ne)?,
                down_b: f32_tensor(set, &t("ffn_down_exps.bias"), e * ne)?,
            });
        }
        Ok(Self {
            output_norm: f32_tensor(set, "output_norm.weight", e)?,
            output: matrix(set, "output.weight", e, hp.n_vocab)?,
            tok_embd: matrix(set, "token_embd.weight", e, hp.n_vocab)?,
            hp,
            layers,
            rope_scaling,
        })
    }

    /// The rope scaling the file carries (spec S20), before any flag/config override.
    #[must_use]
    pub fn rope_scaling(&self) -> RopeScaling {
        self.rope_scaling
    }

    /// Replaces the file's rope scaling with the configuration resolved from the flags and the config file
    /// (spec S20). Must be called before any token is run: the KV cache stores keys after rotation.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] when the configuration fails its validity rule.
    pub fn set_rope_scaling(&mut self, scaling: RopeScaling) -> Result<(), ModelError> {
        scaling
            .validate()
            .map_err(|why| ModelError::Hparam(format!("rope scaling: {why}")))?;
        self.rope_scaling = scaling;
        Ok(())
    }

    /// A fresh sequence state (every layer a KV cache) with the given storage format.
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

    /// The embedding row of `token`.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed).
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        if token as usize >= self.hp.n_vocab {
            return Err(ModelError::BadToken(token));
        }
        let mut x = vec![0f32; self.hp.n_embd];
        self.tok_embd.row_into(token as usize, &mut x);
        Ok(x)
    }

    /// The attention of layer `il` for the token at `pos`: appends its key and value to `cache` and returns the output
    /// projection (with its bias) of the attended values. `hidden` is the layer input.
    fn attention(&self, il: usize, cache: &mut KvCache, hidden: &[f32], pos: u32) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        let mut cur = vec![0f32; hp.n_embd];
        rms_norm_weighted(hidden, &layer.attn_norm, hp.eps, &mut cur);
        let (mut q, mut k, mut v) = (
            vec![0f32; nh * hd],
            vec![0f32; nkv * hd],
            vec![0f32; nkv * hd],
        );
        layer.q.matvec(&cur, &mut q);
        add_opt(&mut q, layer.bq.as_deref());
        layer.k.matvec(&cur, &mut k);
        add_opt(&mut k, layer.bk.as_deref());
        layer.v.matvec(&cur, &mut v);
        add_opt(&mut v, layer.bv.as_deref());
        let att = self.attend(il, cache, q, k, v, pos);
        let mut out = vec![0f32; hp.n_embd];
        layer.o.matvec(&att, &mut out);
        add_opt(&mut out, Some(&layer.bo));
        out
    }

    /// The attention of layer `il` for the token at `pos` from its projections `q`, `k`, `v` (biases added): rotates `q` and
    /// `k`, appends `k` and `v` to `cache`, and returns the attended values (before the output projection). Shared by the
    /// one-token and the chunked paths, so they cannot differ.
    fn attend(
        &self,
        il: usize,
        cache: &mut KvCache,
        mut q: Vec<f32>,
        mut k: Vec<f32>,
        v: Vec<f32>,
        pos: u32,
    ) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        rope_text_scaling(&mut q, hd, hd, pos, &self.rope_scaling);
        rope_text_scaling(&mut k, hd, hd, pos, &self.rope_scaling);
        cache.k.push(&k, hd);
        cache.v.push(&v, hd);
        let n_cells = cache.k.len() / (nkv * hd);
        // the window: a cell at position p0 is visible from position p when p - p0 < n_swa (llama.cpp is_masked_swa)
        let lo = if hp.swa[il] {
            n_cells.saturating_sub(hp.n_swa)
        } else {
            0
        };
        let n = n_cells - lo;
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut att = vec![0f32; nh * hd];
        let (mut kbuf, mut vt) = (vec![0f32; n * hd], vec![0f32; n * hd]);
        let mut vrow = vec![0f32; hd];
        for kvh in 0..nkv {
            for p in 0..n {
                let at = ((lo + p) * nkv + kvh) * hd;
                cache.k.read(at, &mut kbuf[p * hd..(p + 1) * hd], hd);
                cache.v.read(at, &mut vrow, hd);
                for (d, &x) in vrow.iter().enumerate() {
                    vt[d * n + p] = x;
                }
            }
            // the heads of a group are independent: one rayon task each (the result does not depend on the schedule)
            att[kvh * group * hd..(kvh + 1) * group * hd]
                .par_chunks_mut(hd)
                .enumerate()
                .for_each(|(i, out)| {
                    let h = kvh * group + i;
                    let qh = &q[h * hd..(h + 1) * hd];
                    let mut scores: Vec<f32> = (0..n)
                        .map(|p| dot(qh, &kbuf[p * hd..(p + 1) * hd]) * scale)
                        .collect();
                    softmax_with_sink(&mut scores, layer.sinks[h]);
                    for (d, o) in out.iter_mut().enumerate() {
                        *o = dot(&vt[d * n..(d + 1) * n], &scores);
                    }
                });
        }
        att
    }

    /// The stateful part of layer `il`'s attention for one token from matrix products made elsewhere (a device engine, ADR 0025):
    /// `q`, `k`, `v` are the raw projections (this adds the biases), rotates, appends to the layer's cache in `st`, attends with the
    /// sinks and the window, and returns the attended values before the output projection.
    ///
    /// # Panics
    /// If `il` is not a layer of the model.
    pub fn attend_projected(
        &self,
        il: usize,
        st: &mut SeqState,
        pos: u32,
        mut q: Vec<f32>,
        mut k: Vec<f32>,
        mut v: Vec<f32>,
    ) -> Vec<f32> {
        let layer = &self.layers[il];
        add_opt(&mut q, layer.bq.as_deref());
        add_opt(&mut k, layer.bk.as_deref());
        add_opt(&mut v, layer.bv.as_deref());
        let LayerState::Attn(cache) = &mut st.layers[il] else {
            unreachable!("gpt-oss states hold only attention caches")
        };
        self.attend(il, cache, q, k, v, pos)
    }

    /// The experts and weights layer `il` selects from the router's raw logits for one token (the router bias added here, top-k on
    /// the biased logits, softmax over the selected ones, the weight scale).
    #[must_use]
    pub fn route_logits(&self, il: usize, raw: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let hp = &self.hp;
        let mut logits = raw.to_vec();
        add_opt(&mut logits, Some(&self.layers[il].router_b));
        let sel = top_k(&logits, hp.n_expert_used);
        let mut weights: Vec<f32> = sel.iter().map(|&e| logits[e]).collect();
        softmax(&mut weights);
        let s = hp.expert_weights_scale;
        if s != 0.0 && s != 1.0 {
            weights.iter_mut().for_each(|w| *w *= s);
        }
        (sel, weights)
    }

    /// The activation of one routed expert of layer `il` from its raw gate and up products (the biases added here, then
    /// `swiglu_oai`): the input of the expert's down projection.
    #[must_use]
    pub fn expert_activation(
        &self,
        il: usize,
        expert: usize,
        gate: &[f32],
        up: &[f32],
    ) -> Vec<f32> {
        let layer = &self.layers[il];
        let nff = self.hp.n_ff_exp;
        let (mut g, mut u) = (gate.to_vec(), up.to_vec());
        add_opt(
            &mut g,
            Some(&layer.gate_b[expert * nff..(expert + 1) * nff]),
        );
        add_opt(&mut u, Some(&layer.up_b[expert * nff..(expert + 1) * nff]));
        g.iter().zip(&u).map(|(&g, &u)| swiglu_oai(g, u)).collect()
    }

    /// Layer `il`'s attention biases and per-head sink logits, for a device that runs the attention itself.
    #[must_use]
    pub fn attn_bias_sinks(&self, il: usize) -> AttnBiasSinks<'_> {
        let l = &self.layers[il];
        AttnBiasSinks {
            q: l.bq.as_deref(),
            k: l.bk.as_deref(),
            v: l.bv.as_deref(),
            sinks: &l.sinks,
        }
    }

    /// Layer `il`'s router bias (`n_expert` values), for a device that routes itself.
    #[must_use]
    pub fn router_bias(&self, il: usize) -> &[f32] {
        &self.layers[il].router_b
    }

    /// Layer `il`'s experts' gate and up biases (`n_expert * n_ff_exp` values each, expert-major), for a device that
    /// applies `swiglu_oai` itself.
    #[must_use]
    pub fn gate_up_bias(&self, il: usize) -> (&[f32], &[f32]) {
        (&self.layers[il].gate_b, &self.layers[il].up_b)
    }

    /// Layer `il`'s down-projection biases, `n_expert * n_embd` values (expert-major), for a device that adds them itself.
    #[must_use]
    pub fn down_bias(&self, il: usize) -> &[f32] {
        &self.layers[il].down_b
    }

    /// The routed experts' sum for one token from their raw down products `downs[slot]` (the down bias added here), in slot order:
    /// what [`Self::forward`]'s MoE adds to the residual.
    #[must_use]
    pub fn moe_combine(
        &self,
        il: usize,
        sel: &[usize],
        weights: &[f32],
        downs: &[Vec<f32>],
    ) -> Vec<f32> {
        let layer = &self.layers[il];
        let e = self.hp.n_embd;
        let mut out = vec![0f32; e];
        for (slot, (&ex, run)) in sel.iter().zip(downs).enumerate() {
            let mut d = run.clone();
            add_opt(&mut d, Some(&layer.down_b[ex * e..(ex + 1) * e]));
            for (o, &t) in out.iter_mut().zip(&d) {
                if slot == 0 {
                    *o = t * weights[slot];
                } else {
                    *o += t * weights[slot];
                }
            }
        }
        out
    }

    /// Layer `il`'s routed MoE on the normed input `x`: the selected experts, their weights and the weighted sum.
    fn moe(&self, il: usize, x: &[f32]) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let mut logits = vec![0f32; hp.n_expert];
        layer.router.matvec(x, &mut logits);
        add_opt(&mut logits, Some(&layer.router_b));
        // selection on the biased logits; the weights are a softmax over the selected logits only (SOFTMAX_WEIGHT)
        let sel = top_k(&logits, hp.n_expert_used);
        let mut weights: Vec<f32> = sel.iter().map(|&e| logits[e]).collect();
        softmax(&mut weights);
        let s = hp.expert_weights_scale;
        if s != 0.0 && s != 1.0 {
            weights.iter_mut().for_each(|w| *w *= s);
        }
        let (nff, e) = (hp.n_ff_exp, hp.n_embd);
        let runs: Vec<Vec<f32>> = sel
            .par_iter()
            .map(|&ex| {
                let (gate, up, down) = (layer.gate.get(ex), layer.up.get(ex), layer.down.get(ex));
                let (mut g, mut u) = (vec![0f32; nff], vec![0f32; nff]);
                gate.matvec_seq(x, &mut g);
                add_opt(&mut g, Some(&layer.gate_b[ex * nff..(ex + 1) * nff]));
                up.matvec_seq(x, &mut u);
                add_opt(&mut u, Some(&layer.up_b[ex * nff..(ex + 1) * nff]));
                let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu_oai(g, u)).collect();
                let mut d = vec![0f32; e];
                down.matvec_seq(&act, &mut d);
                add_opt(&mut d, Some(&layer.down_b[ex * e..(ex + 1) * e]));
                d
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
        (sel, weights, out)
    }

    /// Layer `il`'s routed MoE for `t` normed rows `xs`: the same selection, weights and sums as [`Self::moe`] per row, with
    /// each expert's matrices read once for all the rows that chose it (`matmul`; every result is bit-identical to the
    /// one-row path). The per-row sum runs in slot order.
    fn moe_chunk(&self, il: usize, xs: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (nff, e, ne) = (hp.n_ff_exp, hp.n_embd, hp.n_expert);
        let mut logits = vec![0f32; t * ne];
        layer.router.matmul(xs, t, &mut logits);
        let mut sel: Vec<Vec<usize>> = Vec::with_capacity(t);
        let mut wts: Vec<Vec<f32>> = Vec::with_capacity(t);
        for lg in logits.chunks_mut(ne) {
            add_opt(lg, Some(&layer.router_b));
            let s = top_k(lg, hp.n_expert_used);
            let mut w: Vec<f32> = s.iter().map(|&x| lg[x]).collect();
            softmax(&mut w);
            let sc = hp.expert_weights_scale;
            if sc != 0.0 && sc != 1.0 {
                w.iter_mut().for_each(|v| *v *= sc);
            }
            sel.push(s);
            wts.push(w);
        }
        let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for (ti, s) in sel.iter().enumerate() {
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
            let (gate, up, down) = (layer.gate.get(ex), layer.up.get(ex), layer.down.get(ex));
            let (mut g, mut u) = (vec![0f32; n * nff], vec![0f32; n * nff]);
            gate.matmul(&gather, n, &mut g);
            up.matmul(&gather, n, &mut u);
            for (gr, ur) in g.chunks_mut(nff).zip(u.chunks_mut(nff)) {
                add_opt(gr, Some(&layer.gate_b[ex * nff..(ex + 1) * nff]));
                add_opt(ur, Some(&layer.up_b[ex * nff..(ex + 1) * nff]));
            }
            let act: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu_oai(g, u)).collect();
            let mut d = vec![0f32; n * e];
            down.matmul(&act, n, &mut d);
            for (k, &(ti, slot)) in items.iter().enumerate() {
                let mut row = d[k * e..(k + 1) * e].to_vec();
                add_opt(&mut row, Some(&layer.down_b[ex * e..(ex + 1) * e]));
                results[ti][slot] = row;
            }
        }
        let mut out = vec![0f32; t * e];
        for ti in 0..t {
            let o = &mut out[ti * e..(ti + 1) * e];
            for (slot, res) in results[ti].iter().enumerate() {
                for (ov, &v) in o.iter_mut().zip(res) {
                    if slot == 0 {
                        *ov = v * wts[ti][slot];
                    } else {
                        *ov += v * wts[ti][slot];
                    }
                }
            }
        }
        out
    }

    /// All layers for `t` rows `x` (their residuals) at positions `base..base + t`: the projections, the output projection
    /// and every expert matrix run once for the chunk; attention runs row by row in order (each row sees the cells appended
    /// before it). Every row's result is bit-identical to [`Self::run_layers`] on that row alone.
    fn run_layers_chunk(
        &self,
        st: &mut SeqState,
        mut x: Vec<f32>,
        t: usize,
        base: u32,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let (e, hd, nh, nkv) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv);
        assert_eq!(x.len(), t * e, "chunk width");
        for il in 0..hp.n_layer {
            let layer = &self.layers[il];
            let mut cur = vec![0f32; t * e];
            for (c, xi) in cur.chunks_mut(e).zip(x.chunks(e)) {
                rms_norm_weighted(xi, &layer.attn_norm, hp.eps, c);
            }
            let (mut q, mut k, mut v) = (
                vec![0f32; t * nh * hd],
                vec![0f32; t * nkv * hd],
                vec![0f32; t * nkv * hd],
            );
            layer.q.matmul(&cur, t, &mut q);
            layer.k.matmul(&cur, t, &mut k);
            layer.v.matmul(&cur, t, &mut v);
            for row in q.chunks_mut(nh * hd) {
                add_opt(row, layer.bq.as_deref());
            }
            for row in k.chunks_mut(nkv * hd) {
                add_opt(row, layer.bk.as_deref());
            }
            for row in v.chunks_mut(nkv * hd) {
                add_opt(row, layer.bv.as_deref());
            }
            let LayerState::Attn(cache) = &mut st.layers[il] else {
                unreachable!("gpt-oss states hold only attention caches")
            };
            let mut att = vec![0f32; t * nh * hd];
            for ti in 0..t {
                let a = self.attend(
                    il,
                    cache,
                    q[ti * nh * hd..(ti + 1) * nh * hd].to_vec(),
                    k[ti * nkv * hd..(ti + 1) * nkv * hd].to_vec(),
                    v[ti * nkv * hd..(ti + 1) * nkv * hd].to_vec(),
                    base + ti as u32,
                );
                att[ti * nh * hd..(ti + 1) * nh * hd].copy_from_slice(&a);
            }
            let mut mixed = vec![0f32; t * e];
            layer.o.matmul(&att, t, &mut mixed);
            for (m, r) in mixed.chunks_mut(e).zip(x.chunks(e)) {
                add_opt(m, Some(&layer.bo));
                for (mv, &rv) in m.iter_mut().zip(r) {
                    *mv += rv;
                }
            }
            ensure_finite(&mixed, il, "attention output")?;
            for (c, mi) in cur.chunks_mut(e).zip(mixed.chunks(e)) {
                rms_norm_weighted(mi, &layer.post_norm, hp.eps, c);
            }
            let ffn = self.moe_chunk(il, &cur, t);
            x = ffn.iter().zip(&mixed).map(|(f, r)| f + r).collect();
            ensure_finite(&x, il, "layer output")?;
        }
        Ok(x)
    }

    /// Runs the layers in `layers` (half-open) on the residual `hidden` of the token at position `pos`, appending that
    /// token's key and value to those layers' KV caches. Does not advance `st.pos`.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    ///
    /// # Panics
    /// If `layers` is not inside `0..n_layer`, or `hidden` is not `n_embd` long.
    pub fn forward_layers(
        &self,
        st: &mut SeqState,
        hidden: Vec<f32>,
        layers: Range<usize>,
        pos: u32,
    ) -> Result<Vec<f32>, ModelError> {
        self.run_layers(st, hidden, layers, pos, &mut |_, _, _| {})
    }

    fn run_layers(
        &self,
        st: &mut SeqState,
        mut x: Vec<f32>,
        layers: Range<usize>,
        pos: u32,
        on_route: &mut RouteProbe<'_>,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        assert_eq!(x.len(), hp.n_embd, "hidden width");
        for il in layers {
            let LayerState::Attn(cache) = &mut st.layers[il] else {
                unreachable!("gpt-oss states hold only attention caches")
            };
            let att = self.attention(il, cache, &x, pos);
            let mixed: Vec<f32> = att.iter().zip(&x).map(|(a, r)| a + r).collect();
            ensure_finite(&mixed, il, "attention output")?;
            let mut normed = vec![0f32; hp.n_embd];
            rms_norm_weighted(&mixed, &self.layers[il].post_norm, hp.eps, &mut normed);
            let (sel, weights, ffn) = self.moe(il, &normed);
            on_route(il, &sel, &weights);
            x = ffn.iter().zip(&mixed).map(|(f, r)| f + r).collect();
            ensure_finite(&x, il, "layer output")?;
        }
        Ok(x)
    }

    /// The output norm and the output matrix on the residual `hidden` after the last layer: the logits.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let mut cur = vec![0f32; hp.n_embd];
        rms_norm_weighted(hidden, &self.output_norm, hp.eps, &mut cur);
        let mut logits = vec![0f32; hp.n_vocab];
        self.output.matvec(&cur, &mut logits);
        ensure_finite(&logits, hp.n_layer, "logits")?;
        Ok(logits)
    }

    /// Runs one token through the model and returns the logits.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed); [`ModelError::NonFinite`] (the state must then be discarded or
    /// restored from a checkpoint).
    pub fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
        self.forward_traced(st, token, &mut |_, _, _| {})
    }

    /// [`Self::forward`] with a probe called once per layer with the selected experts and their weights.
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_traced(
        &self,
        st: &mut SeqState,
        token: u32,
        on_route: &mut RouteProbe<'_>,
    ) -> Result<Vec<f32>, ModelError> {
        let x = self.embed(token)?;
        let pos = st.pos;
        let x = self.run_layers(st, x, 0..self.hp.n_layer, pos, on_route)?;
        let logits = self.head(&x)?;
        st.pos += 1;
        Ok(logits)
    }

    /// Runs `tokens` as one chunk and returns the logits after the last one.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.run_batch(st, tokens, false)
    }

    /// As [`Self::forward_batch`], returning the logits after every token, row after row (`tokens.len() * n_vocab`).
    ///
    /// # Errors
    /// As [`Self::forward_batch`].
    pub fn forward_batch_all(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.run_batch(st, tokens, true)
    }

    fn run_batch(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
        all_rows: bool,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        if tokens.is_empty() {
            return Err(ModelError::EmptyBatch);
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
            return Err(ModelError::BadToken(bad));
        }
        let t0 = std::time::Instant::now();
        let e = hp.n_embd;
        let base = st.pos;
        let n = tokens.len();
        // the chunk is bounded so the per-layer buffers stay small; the state carries across chunks
        const CHUNK: usize = 128;
        let mut finals = vec![0f32; n * e];
        let mut t_embed = 0f64;
        for (ci, chunk) in tokens.chunks(CHUNK).enumerate() {
            let te = std::time::Instant::now();
            let mut x = vec![0f32; chunk.len() * e];
            for (xi, &tok) in x.chunks_mut(e).zip(chunk) {
                xi.copy_from_slice(&self.embed(tok)?);
            }
            t_embed += te.elapsed().as_secs_f64();
            let out = self.run_layers_chunk(st, x, chunk.len(), base + (ci * CHUNK) as u32)?;
            finals[ci * CHUNK * e..ci * CHUNK * e + out.len()].copy_from_slice(&out);
        }
        let t1 = std::time::Instant::now();
        let t2 = t1;
        let first = if all_rows { 0 } else { n - 1 };
        let rows = n - first;
        let mut normed = vec![0f32; rows * e];
        for (nr, xi) in normed.chunks_mut(e).zip(finals[first * e..].chunks(e)) {
            rms_norm_weighted(xi, &self.output_norm, hp.eps, nr);
        }
        let mut logits = vec![0f32; rows * hp.n_vocab];
        if rows == 1 {
            self.output.matvec(&normed, &mut logits);
        } else {
            self.output.matmul(&normed, rows, &mut logits);
        }
        ensure_finite(&logits, hp.n_layer, "logits")?;
        let _ = t_embed;
        crate::phases::record(crate::phases::CpuPhase::Embed, t_embed);
        crate::phases::record(
            crate::phases::CpuPhase::Layers,
            (t1 - t0).as_secs_f64() - t_embed,
        );
        crate::phases::record(crate::phases::CpuPhase::Head, t2.elapsed().as_secs_f64());
        st.pos += tokens.len() as u32;
        Ok(logits)
    }
}

/// llama.cpp `set_swa_pattern(n_pattern, dense_first = false)`: with a pattern of `n`, layer `il` is windowed when
/// `il % n < n - 1` (so the last layer of each group of `n` is full attention); `0` windows every layer.
fn swa_pattern(n_layer: usize, n_pattern: usize) -> Vec<bool> {
    (0..n_layer)
        .map(|il| n_pattern == 0 || il % n_pattern < n_pattern - 1)
        .collect()
}

/// `x += b` when a bias is present.
fn add_opt(x: &mut [f32], b: Option<&[f32]>) {
    if let Some(b) = b {
        for (v, &bv) in x.iter_mut().zip(b) {
            *v += bv;
        }
    }
}

/// ggml `swiglu_oai` for one value pair (`x` the gate side, `y` the linear side): `x` is clamped above at the limit, `y`
/// on both sides, then `x * sigmoid(alpha * x) * (y + 1)`, with `expf` as in `ggml_compute_forward_swiglu_oai_f32`.
#[must_use]
pub fn swiglu_oai(gate: f32, up: f32) -> f32 {
    let x = gate.min(SWIGLU_LIMIT);
    let y = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
    let glu = x / (1.0 + (SWIGLU_ALPHA * (-x)).exp());
    glu * (y + 1.0)
}
