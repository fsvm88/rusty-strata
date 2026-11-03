//! The `qwen2moe` model (spec S17c): plain grouped-query attention with optional QKV biases and NEOX RoPE (no QK-norm), then
//! a softmax-routed MoE feed-forward whose selected weights are not renormalised, plus a shared expert with a sigmoid gate.
//!
//! Reference: llama.cpp `src/models/qwen2moe.cpp` and `build_moe_ffn` with `norm_w = false` (MIT, see
//! `THIRD_PARTY_NOTICES.md`); the graph is re-derived from the spec, not copied. Shares the attention cache and kernel
//! ([`crate::attention`]), the RoPE ([`crate::rope`]), the state and checkpoint types of [`crate::model`], the hyperparameter
//! and feature checks of [`crate::qwen3moe`], and the MoE arithmetic of [`crate::moe`] (routed experts plus shared expert).
//! `forward` runs one token; `forward_batch` runs a chunk and is bit-identical to running its tokens one by one (S17c-R005).

use std::ops::Range;

use strata_gguf::GgufSet;

use crate::attention::{AttnShape, KvCache, KvFormat};
use crate::blocks::{AttnDims, AttnLayer, UngatedQk, attn_token_layers, attn_ungated_token};
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, NoTrace, SeqState, Tracer, ensure_finite, experts, f32_tensor, key_f,
    key_u, matrix,
};
use crate::moe::{MoeWeights, moe_forward_batch_probed_with, moe_forward_with};
use crate::ops::{dot, rms_norm_weighted};
use crate::qwen3moe::{LayerProbe, opt_u, reject_unsupported_keys};
use crate::rope::{RopeScaling, read_rope_scaling};

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "qwen2moe";

/// Whether the selected router weights are divided by their sum. `qwen2moe` does not (llama.cpp `build_moe_ffn` is called
/// with `norm_w = false`); `qwen3moe` does (S17b). The value is passed to the shared MoE code as a flag.
const NORM_TOPK: bool = false;

/// Hyperparameters of a `qwen2moe` model (spec S17c, hparams table). The query and output projections are square
/// (`n_head * head_dim == n_embd`), and the rotated width is the head width.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2MoeHparams {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads.
    pub n_head_kv: usize,
    /// Head dimension (keys, values, and the rotated part).
    pub head_dim: usize,
    /// Experts per layer.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Routed expert FFN width.
    pub n_ff_exp: usize,
    /// Shared expert FFN width.
    pub n_ff_shexp: usize,
    /// RoPE base.
    pub rope_base: f32,
    /// RMS epsilon.
    pub eps: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

impl Qwen2MoeHparams {
    /// Rejects values that would divide by zero, index out of range, or describe a graph the reference does not run
    /// (S17c-R001).
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        let bad = |m: &str| Err(ModelError::Hparam(m.to_owned()));
        let positive = [
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.head_count_kv", self.n_head_kv),
            ("attention.key_length", self.head_dim),
            ("expert_count", self.n_expert),
            ("expert_used_count", self.n_expert_used),
            ("expert_feed_forward_length", self.n_ff_exp),
            ("expert_shared_feed_forward_length", self.n_ff_shexp),
            ("vocabulary size", self.n_vocab),
        ];
        if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
        }
        if !self.n_head.is_multiple_of(self.n_head_kv) {
            return bad("attention.head_count is not a multiple of head_count_kv");
        }
        if self.n_head * self.head_dim != self.n_embd {
            return bad(
                "attention.head_count * attention.key_length must equal embedding_length (the query and output \
                 projections are square in the reference)",
            );
        }
        if self.n_expert_used > self.n_expert {
            return bad("expert_used_count exceeds expert_count");
        }
        if !self.head_dim.is_multiple_of(2) {
            return bad("attention.key_length (the rotated width) must be even");
        }
        if !(self.eps.is_finite()
            && self.eps > 0.0
            && self.rope_base.is_finite()
            && self.rope_base > 0.0)
        {
            return bad("rms epsilon and rope base must be positive and finite");
        }
        Ok(())
    }
}

/// Tensors that exist in other files of this family or in other architectures, and change the arithmetic this engine does
/// not implement (S17c-R003). Their presence is an error, not an ignored extra.
fn reject_unsupported_tensors(set: &GgufSet, n_layer: usize) -> Result<(), ModelError> {
    for il in 0..n_layer {
        for s in [
            "attn_qkv.weight",
            "attn_output.bias",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
        ] {
            let name = format!("blk.{il}.{s}");
            if set.tensor_info(&name).is_some() {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name}: fused QKV, an output bias and QK-norm are not part of qwen2moe in this engine"
                )));
            }
        }
    }
    Ok(())
}

/// Adds a bias vector to every `b.len()`-long row of `x` (the query, key or value projection of one token or of a chunk).
pub(crate) fn add_bias(x: &mut [f32], b: &Option<Vec<f32>>) {
    if let Some(b) = b {
        for row in x.chunks_mut(b.len()) {
            for (v, &bv) in row.iter_mut().zip(b) {
                *v += bv;
            }
        }
    }
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    /// Optional projection biases (each present or absent on its own, as in llama.cpp `build_qkv`).
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    moe: MoeWeights<'a>,
}

/// A loaded `qwen2moe` model borrowing the GGUF mapping.
pub struct Qwen2Moe<'a> {
    /// Hyperparameters.
    pub hp: Qwen2MoeHparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    /// The rope scaling the file carries (spec S20); flags/config replace it before any token runs.
    rope_scaling: RopeScaling,
}

impl<'a> Qwen2Moe<'a> {
    /// Binds the model's hyperparameters and tensors from `set` (S17c-R001, R002, R003).
    ///
    /// # Errors
    /// Wrong architecture, missing keys or tensors (named), shape mismatches (named), unsupported features, and
    /// hyperparameters that cannot describe a runnable model.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if arch != ARCH {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let p = |s: &str| format!("{ARCH}.{s}");
        reject_unsupported_keys(set, &p)?;
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        // the fork's defaults: n_embd / n_head for the head widths, n_head for the kv heads
        let default_head = n_embd.checked_div(n_head).unwrap_or(0);
        let head_dim = opt_u(set, &p("attention.key_length"))?.unwrap_or(default_head);
        let value_len = opt_u(set, &p("attention.value_length"))?.unwrap_or(default_head);
        if value_len != head_dim {
            return Err(ModelError::Hparam(format!(
                "attention.value_length ({value_len}) must equal attention.key_length ({head_dim}) for qwen2moe"
            )));
        }
        let n_rot = opt_u(set, &p("rope.dimension_count"))?.unwrap_or(head_dim);
        if n_rot != head_dim {
            return Err(ModelError::Hparam(format!(
                "rope.dimension_count ({n_rot}) must equal attention.key_length ({head_dim}) for qwen2moe"
            )));
        }
        let n_expert_used = key_u(set, &p("expert_used_count"))?;
        // the fork's fallbacks: routed width n_ff / n_expert_used, shared width n_ff (feed_forward_length)
        let n_ff_exp = match opt_u(set, &p("expert_feed_forward_length"))? {
            Some(n) => n,
            None => key_u(set, &p("feed_forward_length"))?
                .checked_div(n_expert_used)
                .unwrap_or(0),
        };
        let n_ff_shexp = match opt_u(set, &p("expert_shared_feed_forward_length"))? {
            Some(n) => n,
            None => key_u(set, &p("feed_forward_length"))?,
        };
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let hp = Qwen2MoeHparams {
            n_layer: key_u(set, &p("block_count"))?,
            n_embd,
            n_head,
            n_head_kv: opt_u(set, &p("attention.head_count_kv"))?.unwrap_or(n_head),
            head_dim,
            n_expert: key_u(set, &p("expert_count"))?,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            rope_base: if set.get(&p("rope.freq_base")).is_some() {
                key_f(set, &p("rope.freq_base"))?
            } else {
                10_000.0
            },
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate()?;
        reject_unsupported_tensors(set, hp.n_layer)?;
        let rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;

        let (e, hd, nh, nkv, ne, nff, nsh) = (
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
            hp.n_expert,
            hp.n_ff_exp,
            hp.n_ff_shexp,
        );
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        // required: the reference has no tied-embedding fallback for this architecture (S17c, U8)
        let output = matrix(set, "output.weight", e, hp.n_vocab)?;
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
                q: matrix(set, &t("attn_q.weight"), e, nh * hd)?,
                k: matrix(set, &t("attn_k.weight"), e, nkv * hd)?,
                v: matrix(set, &t("attn_v.weight"), e, nkv * hd)?,
                o: matrix(set, &t("attn_output.weight"), nh * hd, e)?,
                bq: bias(&t("attn_q.bias"), nh * hd)?,
                bk: bias(&t("attn_k.bias"), nkv * hd)?,
                bv: bias(&t("attn_v.bias"), nkv * hd)?,
                ffn_norm: f32_tensor(set, &t("ffn_norm.weight"), e)?,
                moe: MoeWeights {
                    router: matrix(set, &t("ffn_gate_inp.weight"), e, ne)?,
                    gate: experts(set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                    up: experts(set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                    down: experts(set, &t("ffn_down_exps.weight"), nff, e, ne)?,
                    sh_gate: matrix(set, &t("ffn_gate_shexp.weight"), e, nsh)?,
                    sh_up: matrix(set, &t("ffn_up_shexp.weight"), e, nsh)?,
                    sh_down: matrix(set, &t("ffn_down_shexp.weight"), nsh, e)?,
                    sh_gate_inp: f32_tensor(set, &t("ffn_gate_inp_shexp.weight"), e)?,
                },
            });
        }
        Ok(Self {
            output_norm: f32_tensor(set, "output_norm.weight", e)?,
            hp,
            tok_embd,
            output,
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

    /// The per-layer structure as data (S17-R002, pass 6; see [`crate::layer_plan`]): ungated attention with no QK-norm,
    /// the QKV biases where the layer has them, plain residuals, and a routed MoE with a sigmoid-gated shared expert.
    #[must_use]
    pub fn layer_plan(&self) -> crate::layer_plan::LayerPlan {
        use crate::layer_plan::{Ffn, LayerKind, LayerPlan, Mixer, Residual};
        let layers = self
            .layers
            .iter()
            .map(|l| LayerKind {
                mixer: Mixer::Attention {
                    gated: false,
                    qk_norm: false,
                    bias: l.bq.is_some() || l.bk.is_some() || l.bv.is_some(),
                    sparse: false,
                },
                residual: Residual::Plain,
                ffn: Ffn {
                    shared_expert: true,
                    shared_gate: true,
                },
                ple: false,
            })
            .collect();
        LayerPlan { layers }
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

    /// Rotates one token's raw projections `(q, k, v)` (biases already added), appends its key and value to `cache`, and
    /// writes the attention output (`n_head * head_dim`) to `att`. There is no QK-norm: RoPE only. `pos` is the token's
    /// position.
    fn attend_token(
        &self,
        cache: &mut KvCache,
        pos: u32,
        (qraw, kraw, vraw): (&[f32], &[f32], &[f32]),
        att: &mut [f32],
        (il, tr): (usize, &mut dyn Tracer),
    ) {
        // NEOX rope (llama.cpp `LLM_ARCH_QWEN2MOE`) in the shared arm (S17-R002); the rotated query and key are traced
        let hp = &self.hp;
        attn_ungated_token(
            &AttnShape {
                n_head: hp.n_head,
                n_kv_head: hp.n_head_kv,
                head_dim: hp.head_dim,
            },
            cache,
            UngatedQk::Neox,
            &self.rope_scaling,
            pos,
            (qraw, kraw, vraw),
            |q, k| {
                if tr.enabled() {
                    tr.trace(&format!("Qcur-{il}"), q);
                    tr.trace(&format!("Kcur-{il}"), k);
                }
            },
            att,
        );
    }

    /// The embedding row of `token`, the first step of [`Self::forward`] (S19-R061).
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed).
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        if token as usize >= hp.n_vocab {
            return Err(ModelError::BadToken(token));
        }
        let mut x = vec![0f32; hp.n_embd];
        self.tok_embd.row_into(token as usize, &mut x);
        Ok(x)
    }

    /// Runs the layers in `layers` (half-open) on the residual `hidden` of the token at position `pos`, appending that
    /// token's key and value to the KV caches of those layers only (S19-R061). Does not advance `st.pos`: the caller
    /// advances it once per token. With `0..n_layer` this is the layer loop of [`Self::forward`].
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
        attn_token_layers(
            &self.layer_plan(),
            self.attn_dims(),
            |il| self.attn_layer(il),
            &mut st.layers,
            hidden,
            layers,
            pos,
            |il, cache, pos, qkv, att| self.attend_token(cache, pos, qkv, att, (il, &mut NoTrace)),
            |il, cur, ffn| {
                moe_forward_with(
                    &self.layers[il].moe,
                    cur,
                    self.hp.n_expert_used,
                    NORM_TOPK,
                    ffn,
                    &mut |_, _| {},
                );
            },
        )
    }

    /// The sizes [`attn_token_layers`] reads (S17-R002, pass 6).
    fn attn_dims(&self) -> AttnDims {
        let hp = &self.hp;
        AttnDims {
            n_embd: hp.n_embd,
            n_head: hp.n_head,
            n_head_kv: hp.n_head_kv,
            head_dim: hp.head_dim,
            eps: hp.eps,
        }
    }

    /// Layer `il`'s weights as [`attn_token_layers`] reads them.
    fn attn_layer(&self, il: usize) -> AttnLayer<'_> {
        let l = &self.layers[il];
        AttnLayer {
            attn_norm: &l.attn_norm,
            q: &l.q,
            k: &l.k,
            v: &l.v,
            o: &l.o,
            bq: l.bq.as_deref(),
            bk: l.bk.as_deref(),
            bv: l.bv.as_deref(),
            ffn_norm: &l.ffn_norm,
        }
    }

    /// The output norm and the output matrix on the residual `hidden` after the last layer: the logits (S19-R061).
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    pub fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        self.head_traced(hidden, &mut NoTrace)
    }

    /// Runs one token through the model and returns the logits (S17c, one-token path). This is
    /// [`Self::embed`], then [`Self::forward_layers`] over all layers, then [`Self::head`].
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed); [`ModelError::NonFinite`] (the state must then be discarded or
    /// restored from a checkpoint).
    pub fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
        let x = self.embed(token)?;
        let pos = st.pos;
        let x = self.forward_layers(st, x, 0..self.hp.n_layer, pos)?;
        let logits = self.head(&x)?;
        st.pos += 1;
        Ok(logits)
    }

    /// Layer `il`'s routed experts as the CPU's own [`crate::moe::RoutedMoe`] (ADR 0018 slice 4: the host completes the
    /// experts a partially resident device layer does not hold).
    #[must_use]
    pub fn routed_moe(&self, il: usize) -> Option<crate::moe::RoutedMoe<'_>> {
        self.layers.get(il).map(|l| l.moe.routed())
    }

    /// One layer on the caller's own input, in the shape the device tests compare against (S19-R083 (a), the role
    /// [`crate::qwen3moe::Qwen3Moe::layer_probe`] plays for that architecture): the attention output, the FFN input, the
    /// router's logits, probabilities, expert ids and weights, and the layer output. The CPU cache of `il` is filled from
    /// the same input, so a device layer fed its own output can be compared stage by stage.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    ///
    /// # Panics
    /// If `il` is outside `0..n_layer` or `hidden` is not `n_embd` long.
    pub fn layer_probe(
        &self,
        st: &mut SeqState,
        hidden: &[f32],
        il: usize,
        pos: u32,
    ) -> Result<LayerProbe, ModelError> {
        let hp = &self.hp;
        let (e, hd, nh, nkv) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv);
        let layer = &self.layers[il];
        assert_eq!(hidden.len(), e, "hidden width");
        let mut cur = vec![0f32; e];
        rms_norm_weighted(hidden, &layer.attn_norm, hp.eps, &mut cur);
        let (mut qraw, mut kraw, mut vraw) = (
            vec![0f32; nh * hd],
            vec![0f32; nkv * hd],
            vec![0f32; nkv * hd],
        );
        layer.q.matvec(&cur, &mut qraw);
        add_bias(&mut qraw, &layer.bq);
        layer.k.matvec(&cur, &mut kraw);
        add_bias(&mut kraw, &layer.bk);
        layer.v.matvec(&cur, &mut vraw);
        add_bias(&mut vraw, &layer.bv);
        let mut att = vec![0f32; nh * hd];
        let LayerState::Attn(cache) = &mut st.layers[il] else {
            unreachable!("qwen2moe states hold only attention caches")
        };
        self.attend_token(
            cache,
            pos,
            (&qraw, &kraw, &vraw),
            &mut att,
            (il, &mut NoTrace),
        );
        let mut mixed = vec![0f32; e];
        layer.o.matvec(&att, &mut mixed);
        for (m, &r) in mixed.iter_mut().zip(hidden) {
            *m += r;
        }
        let mut h2 = vec![0f32; e];
        rms_norm_weighted(&mixed, &layer.ffn_norm, hp.eps, &mut h2);
        let mut ffn = vec![0f32; e];
        let (mut logits, mut probs) = (Vec::new(), Vec::new());
        let (ids, weights) = moe_forward_with(
            &layer.moe,
            &h2,
            hp.n_expert_used,
            NORM_TOPK,
            &mut ffn,
            &mut |name, data| match name {
                "ffn_moe_logits" => logits = data.to_vec(),
                "ffn_moe_probs" => probs = data.to_vec(),
                _ => {}
            },
        );
        let out: Vec<f32> = ffn.iter().zip(&mixed).map(|(f, r)| f + r).collect();
        ensure_finite(&out, il, "layer probe output")?;
        Ok(LayerProbe {
            mixed,
            h2,
            router_logits: logits,
            probs,
            ids,
            weights,
            out,
            att,
        })
    }

    /// [`Self::forward`] with the intermediate activations passed to `tr`, named as llama.cpp names its graph nodes
    /// (`attn_norm-N`, `Qcur-N` and `Kcur-N` after RoPE, `Vcur-N`, `kqv_out-N`, `ffn_inp-N`, `ffn_norm-N`,
    /// `ffn_moe_logits-N`, `ffn_moe_probs-N`, `ffn_moe_weights-N`, `ffn_moe_out-N` (routed sum), `ffn_shexp_gate_inp-N`
    /// (the shared gate's logit `z`), `ffn_shexp_gate-N` (this engine's `sigmoid(z)`; llama.cpp's is `silu(z)/z`),
    /// `ffn_shexp-N`, `ffn_out-N`, `l_out-N`, `result_norm`, `result_output`). Tracing does not change the output
    /// (S17c-U12 diagnostics).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_traced(
        &self,
        st: &mut SeqState,
        token: u32,
        tr: &mut dyn Tracer,
    ) -> Result<Vec<f32>, ModelError> {
        let x = self.embed(token)?;
        let pos = st.pos;
        let x = self.run_layers(st, x, 0..self.hp.n_layer, pos, tr)?;
        let logits = self.head_traced(&x, tr)?;
        st.pos += 1;
        Ok(logits)
    }

    /// The traced layer loop of [`Self::forward_traced`] (the untraced one is [`attn_token_layers`]).
    fn run_layers(
        &self,
        st: &mut SeqState,
        hidden: Vec<f32>,
        layers: Range<usize>,
        pos: u32,
        tr: &mut dyn Tracer,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        assert!(
            layers.start <= layers.end && layers.end <= hp.n_layer,
            "layer range {layers:?} outside 0..{}",
            hp.n_layer
        );
        assert_eq!(hidden.len(), hp.n_embd, "hidden width");
        let (e, hd, nh, nkv) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv);
        let mut x = hidden;
        let (mut cur, mut mixed, mut ffn) = (vec![0f32; e], vec![0f32; e], vec![0f32; e]);
        for il in layers {
            let layer = &self.layers[il];
            rms_norm_weighted(&x, &layer.attn_norm, hp.eps, &mut cur);
            if tr.enabled() {
                tr.trace(&format!("attn_norm-{il}"), &cur);
            }
            let (mut qraw, mut kraw, mut vraw) = (
                vec![0f32; nh * hd],
                vec![0f32; nkv * hd],
                vec![0f32; nkv * hd],
            );
            layer.q.matvec(&cur, &mut qraw);
            add_bias(&mut qraw, &layer.bq);
            layer.k.matvec(&cur, &mut kraw);
            add_bias(&mut kraw, &layer.bk);
            layer.v.matvec(&cur, &mut vraw);
            add_bias(&mut vraw, &layer.bv);
            if tr.enabled() {
                tr.trace(&format!("Vcur-{il}"), &vraw);
            }
            let mut att = vec![0f32; nh * hd];
            let LayerState::Attn(cache) = &mut st.layers[il] else {
                unreachable!("qwen2moe states hold only attention caches")
            };
            self.attend_token(cache, pos, (&qraw, &kraw, &vraw), &mut att, (il, tr));
            if tr.enabled() {
                tr.trace(&format!("kqv_out-{il}"), &att);
            }
            layer.o.matvec(&att, &mut mixed);
            for (m, &r) in mixed.iter_mut().zip(&x) {
                *m += r;
            }
            ensure_finite(&mixed, il, "attention output")?;
            if tr.enabled() {
                tr.trace(&format!("ffn_inp-{il}"), &mixed);
            }
            rms_norm_weighted(&mixed, &layer.ffn_norm, hp.eps, &mut cur);
            if tr.enabled() {
                tr.trace(&format!("ffn_norm-{il}"), &cur);
                tr.trace(
                    &format!("ffn_shexp_gate_inp-{il}"),
                    &[dot(&layer.moe.sh_gate_inp, &cur)],
                );
            }
            moe_forward_with(
                &layer.moe,
                &cur,
                hp.n_expert_used,
                NORM_TOPK,
                &mut ffn,
                &mut |n, d| {
                    if !tr.enabled() {
                        return;
                    }
                    match n {
                        "ffn_moe_logits" | "ffn_moe_probs" => {
                            tr.trace(&format!("{n}-{il}"), d);
                        }
                        "ffn_moe_weights_norm" => tr.trace(&format!("ffn_moe_weights-{il}"), d),
                        "ffn_moe_routed" => tr.trace(&format!("ffn_moe_out-{il}"), d),
                        "shared_expert_gate_sigmoid" => {
                            tr.trace(&format!("ffn_shexp_gate-{il}"), d);
                        }
                        "ffn_shexp" => tr.trace(&format!("ffn_shexp-{il}"), d),
                        // per-expert gate, up, swiglu and down outputs: not compared with llama.cpp
                        _ => {}
                    }
                },
            );
            ensure_finite(&ffn, il, "expert output")?;
            if tr.enabled() {
                tr.trace(&format!("ffn_out-{il}"), &ffn);
            }
            for ((xo, &f), &r) in x.iter_mut().zip(&ffn).zip(&mixed) {
                *xo = f + r;
            }
            if tr.enabled() {
                tr.trace(&format!("l_out-{il}"), &x);
            }
        }
        Ok(x)
    }

    /// The head shared by [`Self::head`] and [`Self::forward_traced`].
    fn head_traced(&self, hidden: &[f32], tr: &mut dyn Tracer) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let mut cur = vec![0f32; hp.n_embd];
        rms_norm_weighted(hidden, &self.output_norm, hp.eps, &mut cur);
        tr.trace("result_norm", &cur);
        let mut logits = vec![0f32; hp.n_vocab];
        self.output.matvec(&cur, &mut logits);
        tr.trace("result_output", &logits);
        ensure_finite(&logits, hp.n_layer, "logits")?;
        Ok(logits)
    }

    /// Runs `tokens` as one chunk and returns the logits after the last one (S17c-R005: bit-identical to feeding the
    /// tokens one by one with [`Self::forward`]).
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed); [`ModelError::NonFinite`] as
    /// [`Self::forward`].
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
        let (t, e, hd, nh, nkv) = (
            tokens.len(),
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
        );
        let base = st.pos;
        let mut x = vec![0f32; t * e];
        for (xi, &tok) in x.chunks_mut(e).zip(tokens) {
            self.tok_embd.row_into(tok as usize, xi);
        }
        let mut cur = vec![0f32; t * e];
        let mut mixed = vec![0f32; t * e];
        for (il, layer) in self.layers.iter().enumerate() {
            for (c, xi) in cur.chunks_mut(e).zip(x.chunks(e)) {
                rms_norm_weighted(xi, &layer.attn_norm, hp.eps, c);
            }
            let (mut qraw, mut kraw, mut vraw) = (
                vec![0f32; t * nh * hd],
                vec![0f32; t * nkv * hd],
                vec![0f32; t * nkv * hd],
            );
            layer.q.matmul(&cur, t, &mut qraw);
            add_bias(&mut qraw, &layer.bq);
            layer.k.matmul(&cur, t, &mut kraw);
            add_bias(&mut kraw, &layer.bk);
            layer.v.matmul(&cur, t, &mut vraw);
            add_bias(&mut vraw, &layer.bv);
            let mut att = vec![0f32; t * nh * hd];
            let LayerState::Attn(cache) = &mut st.layers[il] else {
                unreachable!("qwen2moe states hold only attention caches")
            };
            // attention is sequential: each token sees the cells appended before it
            for ti in 0..t {
                self.attend_token(
                    cache,
                    base + ti as u32,
                    (
                        &qraw[ti * nh * hd..(ti + 1) * nh * hd],
                        &kraw[ti * nkv * hd..(ti + 1) * nkv * hd],
                        &vraw[ti * nkv * hd..(ti + 1) * nkv * hd],
                    ),
                    &mut att[ti * nh * hd..(ti + 1) * nh * hd],
                    (0, &mut NoTrace),
                );
            }
            layer.o.matmul(&att, t, &mut mixed);
            for (m, &r) in mixed.iter_mut().zip(&x) {
                *m += r;
            }
            ensure_finite(&mixed, il, "attention output")?;
            for (c, mi) in cur.chunks_mut(e).zip(mixed.chunks(e)) {
                rms_norm_weighted(mi, &layer.ffn_norm, hp.eps, c);
            }
            let mut ffn = vec![0f32; t * e];
            moe_forward_batch_probed_with(
                &layer.moe,
                &cur,
                t,
                hp.n_expert_used,
                NORM_TOPK,
                &mut ffn,
                &mut |_, _| {},
            );
            ensure_finite(&ffn, il, "expert output")?;
            for ((xo, &f), &r) in x.iter_mut().zip(&ffn).zip(&mixed) {
                *xo = f + r;
            }
        }
        let first = if all_rows { 0 } else { t - 1 };
        let rows = t - first;
        let mut normed = vec![0f32; rows * e];
        for (n, xi) in normed.chunks_mut(e).zip(x[first * e..].chunks(e)) {
            rms_norm_weighted(xi, &self.output_norm, hp.eps, n);
        }
        let mut logits = vec![0f32; rows * hp.n_vocab];
        if rows == 1 {
            self.output.matvec(&normed, &mut logits);
        } else {
            self.output.matmul(&normed, rows, &mut logits);
        }
        ensure_finite(&logits, hp.n_layer, "logits")?;
        st.pos += t as u32;
        Ok(logits)
    }
}
