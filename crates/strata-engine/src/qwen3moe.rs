//! The `qwen3moe` model (spec S17b): plain grouped-query attention with per-head RMS QK-norm and NEOX RoPE, then a
//! softmax-routed MoE feed-forward with no shared expert and no output gate.
//!
//! Reference: llama.cpp `src/models/qwen3moe.cpp` and `build_moe_ffn` (MIT, see `THIRD_PARTY_NOTICES.md`); the graph is
//! re-derived from the spec, not copied. Shares the MoE routing and expert arithmetic ([`crate::moe`]), the attention
//! cache and kernel ([`crate::attention`]), the query/key norm-then-rotate step ([`crate::blocks::norm_rope_heads`]) and
//! the state and checkpoint types of [`crate::model`]. `forward` runs one token; `forward_batch` runs a chunk and is
//! bit-identical to running its tokens one by one (S17b-R005).

use std::ops::Range;

use strata_gguf::{GgufSet, Value};

use crate::attention::{AttnShape, KvCache, KvFormat};
use crate::blocks::{UngatedQk, attn_ungated_token};
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, ensure_finite, experts, f32_tensor, key_f, key_u, matrix,
};
use crate::moe::{RoutedMoe, moe_forward_batch_routed_probed, moe_forward_routed};
use crate::ops::rms_norm_weighted;
use crate::rope::{RopeScaling, read_rope_scaling};

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "qwen3moe";

/// The values of one layer from [`Qwen3Moe::layer_probe`] (diagnostic).
#[derive(Clone, Debug, Default)]
pub struct LayerProbe {
    /// The attention output plus the layer input (the FFN residual) `[n_embd]`.
    pub mixed: Vec<f32>,
    /// The FFN input after RMS norm `[n_embd]`.
    pub h2: Vec<f32>,
    /// Router logits `[n_expert]`.
    pub router_logits: Vec<f32>,
    /// Router probabilities `[n_expert]` (after the softmax).
    pub probs: Vec<f32>,
    /// The selected experts, in selection order.
    pub ids: Vec<usize>,
    /// The selected weights (normalised, as the engine does).
    pub weights: Vec<f32>,
    /// The layer output `[n_embd]`.
    pub out: Vec<f32>,
    /// The attention output before the output projection `[n_head * head_dim]`.
    pub att: Vec<f32>,
}

/// Hyperparameters of a `qwen3moe` model (spec S17b, hparams table). The rotated width is always the head width: the
/// reference asserts `n_rot == head_dim` (S17b-R001).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3MoeHparams {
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
    /// Expert FFN width.
    pub n_ff_exp: usize,
    /// RoPE base.
    pub rope_base: f32,
    /// RMS epsilon.
    pub eps: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

impl Qwen3MoeHparams {
    /// Rejects values that would divide by zero, index out of range, or describe a graph the reference does not run
    /// (S17b-R001).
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

/// An optional unsigned key: `None` when absent, an error when present with the wrong type.
pub(crate) fn opt_u(set: &GgufSet, k: &str) -> Result<Option<usize>, ModelError> {
    match set.get(k) {
        None => Ok(None),
        Some(_) => Ok(Some(
            set.get_u64(k)
                .ok_or_else(|| ModelError::Key(k.to_owned()))? as usize,
        )),
    }
}

/// Rejects the GGUF features this engine does not run (S17b-R003) and returns nothing when they are absent.
pub(crate) fn reject_unsupported_keys(
    set: &GgufSet,
    p: &dyn Fn(&str) -> String,
) -> Result<(), ModelError> {
    if let Some(v) = set.get(&p("expert_feed_forward_length"))
        && matches!(v, Value::Array(_))
    {
        return Err(ModelError::Unsupported(format!(
            "{} is per-layer (an array); only one expert width is implemented",
            p("expert_feed_forward_length")
        )));
    }
    Ok(())
}

/// Tensors that exist in other `qwen3moe`-named files but change the arithmetic this engine does not implement
/// (S17b-R003). Their presence is an error, not an ignored extra.
fn reject_unsupported_tensors(set: &GgufSet, n_layer: usize) -> Result<(), ModelError> {
    for il in 0..n_layer {
        for s in [
            "attn_qkv.weight",
            "attn_q.bias",
            "attn_k.bias",
            "attn_v.bias",
            "attn_output.bias",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_inp_shexp.weight",
        ] {
            let name = format!("blk.{il}.{s}");
            if set.tensor_info(&name).is_some() {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name}: fused QKV, attention biases and a shared expert are not implemented for qwen3moe"
                )));
            }
        }
    }
    Ok(())
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    moe: RoutedMoe<'a>,
}

/// A loaded `qwen3moe` model borrowing the GGUF mapping.
pub struct Qwen3Moe<'a> {
    /// Hyperparameters.
    pub hp: Qwen3MoeHparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    /// The rope scaling the file carries (spec S20); flags/config replace it before any token runs.
    rope_scaling: RopeScaling,
}

impl<'a> Qwen3Moe<'a> {
    /// Binds the model's hyperparameters and tensors from `set` (S17b-R001, R002, R003).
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
                "attention.value_length ({value_len}) must equal attention.key_length ({head_dim}) for qwen3moe"
            )));
        }
        let n_rot = opt_u(set, &p("rope.dimension_count"))?.unwrap_or(head_dim);
        if n_rot != head_dim {
            return Err(ModelError::Hparam(format!(
                "rope.dimension_count ({n_rot}) must equal attention.key_length ({head_dim}) for qwen3moe"
            )));
        }
        let n_expert_used = key_u(set, &p("expert_used_count"))?;
        let n_ff_exp = match opt_u(set, &p("expert_feed_forward_length"))? {
            Some(n) => n,
            // the fork's fallback when the expert width is not given
            None => key_u(set, &p("feed_forward_length"))?
                .checked_div(n_expert_used)
                .unwrap_or(0),
        };
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let hp = Qwen3MoeHparams {
            n_layer: key_u(set, &p("block_count"))?,
            n_embd,
            n_head,
            n_head_kv: opt_u(set, &p("attention.head_count_kv"))?.unwrap_or(n_head),
            head_dim,
            n_expert: key_u(set, &p("expert_count"))?,
            n_expert_used,
            n_ff_exp,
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

        let (e, hd, nh, nkv, ne, nff) = (
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
            hp.n_expert,
            hp.n_ff_exp,
        );
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = if set.tensor_info("output.weight").is_some() {
            matrix(set, "output.weight", e, hp.n_vocab)?
        } else {
            // tied embeddings (the fork's TENSOR_DUPLICATED): the output head is the input table
            tok_embd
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
                q_norm: f32_tensor(set, &t("attn_q_norm.weight"), hd)?,
                k_norm: f32_tensor(set, &t("attn_k_norm.weight"), hd)?,
                ffn_norm: f32_tensor(set, &t("ffn_norm.weight"), e)?,
                moe: RoutedMoe {
                    router: matrix(set, &t("ffn_gate_inp.weight"), e, ne)?,
                    gate: experts(set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                    up: experts(set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                    down: experts(set, &t("ffn_down_exps.weight"), nff, e, ne)?,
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

    /// The per-layer structure as data (S17-R002, pass 6; see [`crate::layer_plan`]): ungated attention with QK-norm on
    /// every layer, plain residuals, and a routed MoE with no shared expert.
    #[must_use]
    pub fn layer_plan(&self) -> crate::layer_plan::LayerPlan {
        use crate::layer_plan::{Ffn, LayerKind, LayerPlan, Mixer, Residual};
        let layers = self
            .layers
            .iter()
            .map(|_| LayerKind {
                mixer: Mixer::Attention {
                    gated: false,
                    qk_norm: true,
                    bias: false,
                    sparse: false,
                },
                residual: Residual::Plain,
                ffn: Ffn {
                    shared_expert: false,
                    shared_gate: false,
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

    /// Normalises and rotates one token's raw projections `(q, k, v)`, appends its key and value to `cache`, and writes
    /// the attention output (`n_head * head_dim`) to `att`. `pos` is the token's position.
    fn attend_token(
        &self,
        layer: &Layer,
        cache: &mut KvCache,
        pos: u32,
        (qraw, kraw, vraw): (&[f32], &[f32], &[f32]),
        att: &mut [f32],
    ) {
        // QK-norm, then NEOX rope (llama.cpp `LLM_ARCH_QWEN3MOE`), in the shared arm (S17-R002)
        let hp = &self.hp;
        attn_ungated_token(
            &AttnShape {
                n_head: hp.n_head,
                n_kv_head: hp.n_head_kv,
                head_dim: hp.head_dim,
            },
            cache,
            UngatedQk::NormNeox {
                q_norm: &layer.q_norm,
                k_norm: &layer.k_norm,
                eps: hp.eps,
            },
            &self.rope_scaling,
            pos,
            (qraw, kraw, vraw),
            |_, _| {},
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
            let (mut qraw, mut kraw, mut vraw) = (
                vec![0f32; nh * hd],
                vec![0f32; nkv * hd],
                vec![0f32; nkv * hd],
            );
            layer.q.matvec(&cur, &mut qraw);
            layer.k.matvec(&cur, &mut kraw);
            layer.v.matvec(&cur, &mut vraw);
            let mut att = vec![0f32; nh * hd];
            let LayerState::Attn(cache) = &mut st.layers[il] else {
                unreachable!("qwen3moe states hold only attention caches")
            };
            self.attend_token(layer, cache, pos, (&qraw, &kraw, &vraw), &mut att);
            layer.o.matvec(&att, &mut mixed);
            for (m, &r) in mixed.iter_mut().zip(&x) {
                *m += r;
            }
            ensure_finite(&mixed, il, "attention output")?;
            rms_norm_weighted(&mixed, &layer.ffn_norm, hp.eps, &mut cur);
            moe_forward_routed(&layer.moe, &cur, hp.n_expert_used, &mut ffn, &mut |_, _| {});
            ensure_finite(&ffn, il, "expert output")?;
            for ((xo, &f), &r) in x.iter_mut().zip(&ffn).zip(&mixed) {
                *xo = f + r;
            }
        }
        Ok(x)
    }

    /// Diagnostic (S19-R079 bisect, `doc(hidden)`, not a path): layer `il` at `pos` on `hidden`, with the cache of `st`
    /// (as [`Self::forward_layers`] does for that layer; it writes the layer's cache at `pos`), and its router decision.
    /// The router logits and probabilities are the engine's own (`ffn_moe_logits`, `ffn_moe_probs`).
    ///
    /// # Errors
    /// [`ModelError`] when a value is not finite.
    #[doc(hidden)]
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
        let mut cur = vec![0f32; e];
        rms_norm_weighted(hidden, &layer.attn_norm, hp.eps, &mut cur);
        let (mut qraw, mut kraw, mut vraw) = (
            vec![0f32; nh * hd],
            vec![0f32; nkv * hd],
            vec![0f32; nkv * hd],
        );
        layer.q.matvec(&cur, &mut qraw);
        layer.k.matvec(&cur, &mut kraw);
        layer.v.matvec(&cur, &mut vraw);
        let LayerState::Attn(cache) = &mut st.layers[il] else {
            unreachable!("qwen3moe states hold only attention caches")
        };
        let mut att = vec![0f32; nh * hd];
        self.attend_token(layer, cache, pos, (&qraw, &kraw, &vraw), &mut att);
        let mut mixed = vec![0f32; e];
        layer.o.matvec(&att, &mut mixed);
        for (m, &r) in mixed.iter_mut().zip(hidden) {
            *m += r;
        }
        let mut h2 = vec![0f32; e];
        rms_norm_weighted(&mixed, &layer.ffn_norm, hp.eps, &mut h2);
        let mut ffn = vec![0f32; e];
        let (mut logits, mut probs) = (Vec::new(), Vec::new());
        let (ids, weights) = moe_forward_routed(
            &layer.moe,
            &h2,
            hp.n_expert_used,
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

    /// Layer `il`'s routed experts as the CPU's own [`crate::moe::RoutedMoe`] (ADR 0018 slice 4: the host completes the
    /// experts a partially resident device layer does not hold).
    #[must_use]
    pub fn routed_moe(&self, il: usize) -> Option<crate::moe::RoutedMoe<'_>> {
        self.layers.get(il).map(|l| l.moe)
    }

    /// The output norm and the output matrix on the residual `hidden` after the last layer: the logits (S19-R061).
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    pub fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let mut cur = vec![0f32; hp.n_embd];
        rms_norm_weighted(hidden, &self.output_norm, hp.eps, &mut cur);
        let mut logits = vec![0f32; hp.n_vocab];
        self.output.matvec(&cur, &mut logits);
        ensure_finite(&logits, hp.n_layer, "logits")?;
        Ok(logits)
    }

    /// Runs one token through the model and returns the logits (S17b, one-token path). This is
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

    /// Runs `tokens` as one chunk and returns the logits after the last one (S17b-R005: bit-identical to feeding the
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
            layer.k.matmul(&cur, t, &mut kraw);
            layer.v.matmul(&cur, t, &mut vraw);
            let mut att = vec![0f32; t * nh * hd];
            let LayerState::Attn(cache) = &mut st.layers[il] else {
                unreachable!("qwen3moe states hold only attention caches")
            };
            // attention is sequential: each token sees the cells appended before it
            for ti in 0..t {
                self.attend_token(
                    layer,
                    cache,
                    base + ti as u32,
                    (
                        &qraw[ti * nh * hd..(ti + 1) * nh * hd],
                        &kraw[ti * nkv * hd..(ti + 1) * nkv * hd],
                        &vraw[ti * nkv * hd..(ti + 1) * nkv * hd],
                    ),
                    &mut att[ti * nh * hd..(ti + 1) * nh * hd],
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
            moe_forward_batch_routed_probed(
                &layer.moe,
                &cur,
                t,
                hp.n_expert_used,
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
