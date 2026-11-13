//! DeepSeek V2 / V3 (`general.architecture = deepseek2`, spec S17f): multi-head latent attention (MLA) in llama.cpp's absorbed
//! form, NORM RoPE on the trailing `rope` dimensions only, leading dense layers, then a routed MoE with a shared expert whose
//! router is softmax or sigmoid gated, optionally biased for selection and limited to the best expert groups.
//!
//! Reference: llama.cpp `src/models/deepseek2.cpp` (`llama_model_deepseek2`, the `is_mla` branch of `graph`), `llama-graph.cpp`
//! (`build_moe_ffn`), `llama-context.cpp` (the YaRN `attn_factor` set-up) and `llama-model.cpp` (`llama_model_rope_type`: NORM),
//! MIT, see `THIRD_PARTY_NOTICES.md`. The graph is re-derived from the spec, not copied.
//!
//! One layer's attention, per token: the query is `wq_b . rms(wq_a . x)` (or `wq . x` in the "lite" variant), split per head into
//! `nope` and `rope` parts; the compressed key/value is `kv = wkv_a_mqa . x`, split into the latent `c` (`kv_lora` wide, RMS
//! normed) and the rotary key `k_pe` (`rope` wide, rotated). The query's `nope` part is absorbed into the latent space with
//! `wk_b[h]`, so every head scores against the single cached row `[c, k_pe]`, and the weighted sum of the cached latents is
//! expanded with `wv_b[h]` before the output projection. The cache therefore holds one row `[c, k_pe]` per position on the key
//! side and nothing on the value side: the values are the latent half of the key row (as in llama.cpp's K-only MLA cache). The
//! checkpoint and truncate of [`crate::model::SeqState`] count the key side only, which is why the value side stays empty.
//!
//! The legacy unsplit `attn_kv_b.weight` (older conversions: no `attn_k_b` / `attn_v_b`, no `*_mla` keys; the head widths come
//! from `attention.key_length` / `value_length`) is accepted by splitting it at load (S17f-R003): per head, its first `nope`
//! rows are the key projection (dequantised once to f32 and used as `q_nope^T . W`, the absorbed form) and the next `v_dim`
//! rows are the value projection (read in place, in the stored type). Same values as llama.cpp's non-absorbed path; rounding
//! differs.
//!
//! `general.architecture = deepseek32` (V3.2, spec S17g) is the same graph plus DeepSeek Sparse Attention: a "lightning indexer"
//! picks, per token, the `top_k` cached positions the MLA attention may read. Per layer: `iq = indexer.attn_q_b . rms(wq_a . x)`
//! (`indexer_heads` heads of `indexer_dim`), `ik = LayerNorm(indexer.attn_k . x)` (weight, bias, eps 1e-6), both rotated NEOX-style
//! on their first `rope` elements, the weights `w = indexer.proj . x / sqrt(indexer_dim * indexer_heads)`, and the score of cached
//! position `j` is `sum_h relu(iq_h . ik_j) * w_h`. The attention softmax runs over the `top_k` best positions only (all of them while
//! the cache is shorter). llama.cpp rotates `iq` and `ik` by a Hadamard matrix after the rope; the matrix is orthonormal and applied to
//! both, so every dot product is unchanged and the rotation is not applied here (S17g-R005: rounding differs, not values). The
//! indexer key joins the cache row after `[c, k_pe]`. V3.2 has no expert groups (llama.cpp does not read them for it).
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
    LayerState, ModelError, SeqState, check_layer_count, dim_add, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::moe::{ExpertSet, top_k};
use crate::ops::{dot, rms_norm_weighted, sigmoid, silu_mul, softmax};
use crate::qwen3moe::opt_u;
use crate::rope::{
    RopeScaling, read_rope_scaling, rope_text_interleaved_scaling, rope_text_scaling,
};

/// The `general.architecture` string of V2/V3.
pub const ARCH: &str = "deepseek2";

/// The `general.architecture` string of V3.2 (DeepSeek Sparse Attention).
pub const ARCH_DSA: &str = "deepseek32";

/// LayerNorm epsilon of the indexer key (`hparams.f_norm_eps = 1e-6` in `deepseek32.cpp`).
const INDEXER_NORM_EPS: f32 = 1e-6;

/// How the router scores turn into expert probabilities (`expert_gating_func`; absent means softmax).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gating {
    /// Softmax over all experts (V2).
    Softmax,
    /// Independent sigmoids (V3).
    Sigmoid,
}

/// The lightning indexer of a `deepseek32` model (spec S17g).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerHparams {
    /// Indexer heads (`attention.indexer.head_count`).
    pub n_head: usize,
    /// Width of an indexer head (`attention.indexer.key_length`); its first `rope` elements are rotated.
    pub head_dim: usize,
    /// Positions the attention may read per token (`attention.indexer.top_k`).
    pub top_k: usize,
}

/// Hyperparameters of a `deepseek2` / `deepseek32` model (spec S17f, S17g, hparams table).
#[derive(Debug, Clone, PartialEq)]
pub struct Deepseek2Hparams {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Width of the latent key/value (`attention.kv_lora_rank`).
    pub kv_lora: usize,
    /// Width of the latent query (`attention.q_lora_rank`); 0 for the lite variant (a plain `attn_q.weight`).
    pub q_lora: usize,
    /// Per-head query/key width without rotation (`key_length_mla - rope.dimension_count`).
    pub nope: usize,
    /// Rotated width (`rope.dimension_count`).
    pub rope: usize,
    /// Per-head value width (`attention.value_length_mla`).
    pub v_dim: usize,
    /// Layers at the start that use a dense FFN (`leading_dense_block_count`).
    pub n_dense_lead: usize,
    /// Dense FFN width (`feed_forward_length`).
    pub n_ff: usize,
    /// Routed experts.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Routed expert width.
    pub n_ff_exp: usize,
    /// Shared experts (their widths add up to one FFN of `n_ff_exp * n_expert_shared`).
    pub n_expert_shared: usize,
    /// Scale of the selected weights (`0` or `1`: none).
    pub expert_weights_scale: f32,
    /// Whether the selected weights are divided by their sum.
    pub expert_weights_norm: bool,
    /// The router's activation.
    pub gating: Gating,
    /// Expert groups for group-limited routing (`0` or `1`: none).
    pub n_expert_groups: usize,
    /// Groups kept per token.
    pub n_group_used: usize,
    /// RoPE base.
    pub rope_base: f32,
    /// RMS epsilon.
    pub eps: f32,
    /// `rope.scaling.yarn_log_multiplier / 0.1` (llama.cpp cancels the converter's factor); 0 when absent.
    pub yarn_log_mul: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
    /// The sparse-attention indexer (`deepseek32` only).
    pub indexer: Option<IndexerHparams>,
}

impl Deepseek2Hparams {
    /// The per-head query/key width (`nope + rope`).
    #[must_use]
    pub fn k_dim(&self) -> usize {
        self.nope + self.rope
    }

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
            ("attention.kv_lora_rank", self.kv_lora),
            (
                "attention.key_length_mla minus rope.dimension_count",
                self.nope,
            ),
            ("rope.dimension_count", self.rope),
            ("attention.value_length_mla", self.v_dim),
            ("vocabulary size", self.n_vocab),
        ];
        if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
        }
        if !self.rope.is_multiple_of(2) {
            return bad("rope.dimension_count (the rotated width) must be even");
        }
        if self.n_dense_lead > self.n_layer {
            return bad("leading_dense_block_count exceeds block_count");
        }
        if self.n_dense_lead > 0 && self.n_ff == 0 {
            return bad("feed_forward_length is zero but the model has dense layers");
        }
        if self.n_dense_lead < self.n_layer {
            let positive = [
                ("expert_count", self.n_expert),
                ("expert_used_count", self.n_expert_used),
                ("expert_feed_forward_length", self.n_ff_exp),
            ];
            if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
                return Err(ModelError::Hparam(format!("{name} is zero")));
            }
            if self.n_expert_used > self.n_expert {
                return bad("expert_used_count exceeds expert_count");
            }
            if self.n_expert_groups > 1 {
                if !self.n_expert.is_multiple_of(self.n_expert_groups) {
                    return bad("expert_count is not a multiple of expert_group_count");
                }
                if self.n_group_used == 0 || self.n_group_used >= self.n_expert_groups {
                    return bad("expert_group_used_count must be in 1..expert_group_count");
                }
                // the group score is the sum of each group's two best selection scores
                if self.n_expert / self.n_expert_groups < 2 {
                    return bad("expert groups of fewer than two experts cannot be scored");
                }
                if dim_mul(
                    "expert_group_used_count * experts per group",
                    self.n_group_used,
                    self.n_expert / self.n_expert_groups,
                )? < self.n_expert_used
                {
                    return bad("the kept groups hold fewer experts than expert_used_count");
                }
            }
        }
        // the per-head widths and the projections built from them (load multiplies these before binding tensors)
        let k_dim = dim_add("attention.key_length_mla", self.nope, self.rope)?;
        dim_mul(
            "attention.head_count * attention.key_length_mla",
            self.n_head,
            k_dim,
        )?;
        dim_mul(
            "attention.head_count * attention.value_length_mla",
            self.n_head,
            self.v_dim,
        )?;
        let per = dim_add(
            "attention.key_length_mla + attention.value_length_mla",
            self.nope,
            self.v_dim,
        )?;
        dim_mul(
            "attention.head_count * per-head key/value width",
            self.n_head,
            per,
        )?;
        let nope_rows = dim_mul("attention.head_count * nope", self.n_head, self.nope)?;
        dim_mul("legacy attn_kv_b row count", nope_rows, self.kv_lora)?;
        // the cache key row is `kv_lora + rope`, plus the indexer key on V3.2 (`cache_row_width`, the bind of
        // `attn_kv_a_mqa`), and the shared expert is `n_ff_exp * n_expert_shared` wide
        let kv_row = dim_add(
            "attention.kv_lora_rank + rope.dimension_count",
            self.kv_lora,
            self.rope,
        )?;
        dim_mul(
            "expert_feed_forward_length * expert_shared_count",
            self.n_ff_exp,
            self.n_expert_shared,
        )?;
        if let Some(ix) = &self.indexer {
            if ix.n_head == 0 || ix.head_dim == 0 || ix.top_k == 0 {
                return bad("attention.indexer head_count, key_length and top_k must be positive");
            }
            if ix.head_dim < self.rope {
                return bad("attention.indexer.key_length is below rope.dimension_count");
            }
            if self.q_lora == 0 {
                return bad("deepseek32 needs the low-rank query (attn_q_a)");
            }
            dim_mul(
                "attention.indexer.head_count * attention.indexer.key_length",
                ix.n_head,
                ix.head_dim,
            )?;
            dim_add(
                "the cache key row (latent + rope + indexer key)",
                kv_row,
                ix.head_dim,
            )?;
        }
        if !(self.eps.is_finite()
            && self.eps > 0.0
            && self.rope_base.is_finite()
            && self.rope_base > 0.0
            && self.expert_weights_scale.is_finite()
            && self.yarn_log_mul.is_finite())
        {
            return bad("rms epsilon and rope base must be positive and finite, scales finite");
        }
        Ok(())
    }
}

/// The FFN of one layer.
// the MoE variant is several times the dense one, and there is one value per layer: not worth a box
#[allow(clippy::large_enum_variant)]
enum Ffn<'a> {
    Dense {
        gate: Matrix<'a>,
        up: Matrix<'a>,
        down: Matrix<'a>,
    },
    Moe {
        router: Matrix<'a>,
        /// `exp_probs_b.bias`: added to the probabilities for the selection only.
        select_bias: Option<Vec<f32>>,
        gate: ExpertSet<'a>,
        up: ExpertSet<'a>,
        down: ExpertSet<'a>,
        sh_gate: Matrix<'a>,
        sh_up: Matrix<'a>,
        sh_down: Matrix<'a>,
    },
}

/// One layer's lightning indexer tensors.
struct Indexer<'a> {
    /// `[q_lora -> indexer_heads * indexer_dim]`.
    attn_q_b: Matrix<'a>,
    /// `[n_embd -> indexer_dim]`.
    attn_k: Matrix<'a>,
    /// `[n_embd -> indexer_heads]`.
    proj: Matrix<'a>,
    k_norm: Vec<f32>,
    k_norm_b: Vec<f32>,
}

/// The per-head key expansion in the absorbed form: `out = W_h^T . x` mapping `nope` to `kv_lora`.
enum KeyB<'a> {
    /// `attn_k_b.weight`: stored transposed, one matrix per head.
    Split(ExpertSet<'a>),
    /// Rows of the legacy `attn_kv_b.weight`, dequantised: `[head][nope][kv_lora]`.
    Legacy(Vec<f32>),
}

impl KeyB<'_> {
    fn apply(&self, h: usize, nope: usize, kl: usize, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Split(set) => set.get(h).matvec_seq(x, out),
            Self::Legacy(w) => {
                out.fill(0.0);
                for (c, &xc) in x.iter().enumerate().take(nope) {
                    let row = &w[(h * nope + c) * kl..][..kl];
                    for (o, &r) in out.iter_mut().zip(row) {
                        *o += xc * r;
                    }
                }
            }
        }
    }
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    indexer: Option<Indexer<'a>>,
    /// `Some((wq_a, q_a_norm, wq_b))` or, in the lite variant, `None` with `wq` set.
    q_lora: Option<(Matrix<'a>, Vec<f32>, Matrix<'a>)>,
    wq: Option<Matrix<'a>>,
    wkv_a: Matrix<'a>,
    kv_a_norm: Vec<f32>,
    /// `[nope -> kv_lora]` per head.
    wk_b: KeyB<'a>,
    /// `[kv_lora -> v_dim]` per head.
    wv_b: ExpertSet<'a>,
    wo: Matrix<'a>,
    ffn_norm: Vec<f32>,
    ffn: Ffn<'a>,
}

/// One token's attention projections (see [`Deepseek2::project_chunk`]).
struct Proj {
    q: Vec<f32>,
    kv: Vec<f32>,
    idx_q: Vec<f32>,
    idx_k_raw: Vec<f32>,
    idx_wts: Vec<f32>,
}

/// The matrix products of one token's attention at one layer, for [`Deepseek2::attend_projected`]: the query (`n_head * (nope +
/// rope)`), the latent key/value row (`kv_lora + rope`), and with the V3.2 indexer its query heads, raw key and head weights
/// (empty otherwise).
pub struct AttnProjections {
    /// The query rows of every head, before the rotation.
    pub q: Vec<f32>,
    /// The latent key/value row.
    pub kv: Vec<f32>,
    /// The indexer's query heads (V3.2).
    pub idx_q: Vec<f32>,
    /// The indexer's raw key (V3.2).
    pub idx_k_raw: Vec<f32>,
    /// The indexer's head weights (V3.2).
    pub idx_wts: Vec<f32>,
}

/// The routing probe of [`Deepseek2::forward_traced`]: called with `(layer, selected experts, their weights)` for MoE layers.
pub type RouteProbe<'a> = dyn FnMut(usize, &[usize], &[f32]) + 'a;

/// A loaded `deepseek2` model borrowing the GGUF mapping.
pub struct Deepseek2<'a> {
    /// Hyperparameters.
    pub hp: Deepseek2Hparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    rope_scaling: RopeScaling,
    /// Rows per block of a chunked prefill (default 256; results do not depend on it).
    prefill_rows: usize,
}

/// llama.cpp's `get_mscale` (llama-context.cpp).
fn get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// Splits the legacy `attn_kv_b.weight` (`[kv_lora -> n_head * (nope + v_dim)]`, per head `nope` key rows then `v_dim` value
/// rows) into the absorbed key expansion (dequantised) and the value expansion (a view of the stored rows).
fn legacy_kv_b<'a>(
    set: &'a GgufSet,
    name: &str,
    nope: usize,
    vd: usize,
    kl: usize,
    nh: usize,
) -> Result<(KeyB<'a>, ExpertSet<'a>), ModelError> {
    let per = nope + vd;
    let info = set
        .tensor_info(name)
        .ok_or_else(|| ModelError::Tensor(name.to_owned()))?;
    let expected = vec![kl as u64, (nh * per) as u64];
    if info.dims != expected {
        return Err(ModelError::Shape {
            name: name.to_owned(),
            expected,
            found: info.dims.clone(),
        });
    }
    let all = ExpertSet::new(set.tensor_data(name)?, info.ty, per, kl, nh)?;
    let mut w = vec![0f32; nh * nope * kl];
    for h in 0..nh {
        let m = all.rows_view(0, nope).get(h);
        for c in 0..nope {
            m.row_into(c, &mut w[(h * nope + c) * kl..][..kl]);
        }
    }
    Ok((KeyB::Legacy(w), all.rows_view(nope, vd)))
}

/// Tensors that change the arithmetic and that this engine does not implement (S17f-R003). Their presence is an error.
fn reject_unsupported_tensors(set: &GgufSet, n_layer: usize) -> Result<(), ModelError> {
    for il in 0..n_layer {
        for s in [
            "ffn_gate_up_exps.weight",
            "ffn_gate_inp.bias",
            "ffn_gate_exps.bias",
            "ffn_up_exps.bias",
            "ffn_down_exps.bias",
            "attn_q.bias",
            "attn_output.bias",
            "rope_freqs.weight",
            "attn_output.scale",
            "ffn_gate_exps.scale",
            "ffn_up_exps.scale",
            "ffn_down_exps.scale",
        ] {
            let name = format!("blk.{il}.{s}");
            if set.tensor_info(&name).is_some() {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name}: the unsplit KV projection, fused gate/up, biases, RoPE factors and scales are not part \
                     of the deepseek2 graph in this engine"
                )));
            }
        }
    }
    // next-token-prediction blocks past the last layer are not run
    if set
        .tensor_info(&format!("blk.{n_layer}.nextn.eh_proj.weight"))
        .is_some()
    {
        return Err(ModelError::Unsupported(
            "this file carries a next-token-prediction (MTP) block; it is not run by the deepseek2 engine".into(),
        ));
    }
    Ok(())
}

impl<'a> Deepseek2<'a> {
    /// Binds the model's hyperparameters and tensors from `set` (S17f-R001, R002, R003).
    ///
    /// # Errors
    /// Wrong architecture (named), missing keys or tensors (named), shape mismatches (named), unsupported features
    /// and hyperparameters that cannot describe a runnable model.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        let dsa = arch == ARCH_DSA;
        if arch != ARCH && !dsa {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let p = |s: &str| format!("{arch}.{s}");
        for key in ["expert_feed_forward_length", "feed_forward_length"] {
            if matches!(set.get(&p(key)), Some(Value::Array(_))) {
                return Err(ModelError::Unsupported(format!(
                    "{} is per-layer (an array); only one value is implemented",
                    p(key)
                )));
            }
        }
        let n_layer = key_u(set, &p("block_count"))?;
        check_layer_count(n_layer)?;
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        let rope = key_u(set, &p("rope.dimension_count"))?;
        // the MLA key lengths are what the graph uses; without them the file is the legacy non-MLA layout
        let mut k_mla = opt_u(set, &p("attention.key_length_mla"))?;
        let mut v_dim = opt_u(set, &p("attention.value_length_mla"))?;
        // the legacy layout (unsplit `attn_kv_b`) carries the head widths under the plain names
        let legacy = set.tensor_info("blk.0.attn_kv_b.weight").is_some()
            && set.tensor_info("blk.0.attn_k_b.weight").is_none();
        if legacy && k_mla.is_none() {
            k_mla = opt_u(set, &p("attention.key_length"))?;
            v_dim = opt_u(set, &p("attention.value_length"))?;
        }
        let (Some(k_mla), Some(v_dim)) = (k_mla, v_dim) else {
            return Err(ModelError::Unsupported(
                "attention.key_length_mla / value_length_mla are absent: only the MLA (absorbed) layout is implemented"
                    .into(),
            ));
        };
        if k_mla <= rope {
            return Err(ModelError::Hparam(format!(
                "attention.key_length_mla ({k_mla}) must exceed rope.dimension_count ({rope})"
            )));
        }
        let q_lora = if set.tensor_info("blk.0.attn_q_a.weight").is_some() || dsa {
            key_u(set, &p("attention.q_lora_rank"))?
        } else {
            0
        };
        let gating = match opt_u(set, &p("expert_gating_func"))? {
            None | Some(1) => Gating::Softmax,
            Some(2) => Gating::Sigmoid,
            Some(g) => {
                return Err(ModelError::Unsupported(format!(
                    "{} = {g}: only softmax (1) and sigmoid (2) gating are implemented",
                    p("expert_gating_func")
                )));
            }
        };
        let rope_base = if set.get(&p("rope.freq_base")).is_some() {
            key_f(set, &p("rope.freq_base"))?
        } else {
            10_000.0
        };
        let weights_norm = match set.get(&p("expert_weights_norm")) {
            None => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(ModelError::Key(p("expert_weights_norm"))),
        };
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let hp = Deepseek2Hparams {
            n_layer,
            n_embd,
            n_head,
            kv_lora: key_u(set, &p("attention.kv_lora_rank"))?,
            q_lora,
            nope: k_mla - rope,
            rope,
            v_dim,
            n_dense_lead: opt_u(set, &p("leading_dense_block_count"))?.unwrap_or(0),
            n_ff: opt_u(set, &p("feed_forward_length"))?.unwrap_or(0),
            n_expert: opt_u(set, &p("expert_count"))?.unwrap_or(0),
            n_expert_used: opt_u(set, &p("expert_used_count"))?.unwrap_or(0),
            n_ff_exp: opt_u(set, &p("expert_feed_forward_length"))?.unwrap_or(0),
            n_expert_shared: opt_u(set, &p("expert_shared_count"))?.unwrap_or(0),
            expert_weights_scale: if set.get(&p("expert_weights_scale")).is_some() {
                key_f(set, &p("expert_weights_scale"))?
            } else {
                0.0
            },
            expert_weights_norm: weights_norm,
            gating,
            // llama.cpp's deepseek32 loader does not read the group keys: no group-limited routing there
            n_expert_groups: if dsa {
                0
            } else {
                opt_u(set, &p("expert_group_count"))?.unwrap_or(0)
            },
            n_group_used: if dsa {
                0
            } else {
                opt_u(set, &p("expert_group_used_count"))?.unwrap_or(0)
            },
            rope_base,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            yarn_log_mul: if set.get(&p("rope.scaling.yarn_log_multiplier")).is_some() {
                key_f(set, &p("rope.scaling.yarn_log_multiplier"))? / 0.1
            } else {
                0.0
            },
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
            indexer: if dsa {
                Some(IndexerHparams {
                    n_head: key_u(set, &p("attention.indexer.head_count"))?,
                    head_dim: key_u(set, &p("attention.indexer.key_length"))?,
                    top_k: key_u(set, &p("attention.indexer.top_k"))?,
                })
            } else {
                None
            },
        };
        hp.validate()?;
        if hp.n_dense_lead < hp.n_layer && hp.n_expert_shared == 0 {
            return Err(ModelError::Hparam(
                "expert_shared_count is zero: the shared expert is required (the reference loads its tensors)".into(),
            ));
        }
        reject_unsupported_tensors(set, hp.n_layer)?;
        let mut rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;
        // llama-context.cpp: the YaRN attention factor the graph's RoPE sees
        if rope_scaling.ext_factor != 0.0 {
            let factor = (1.0 / rope_scaling.freq_scale()) as f32;
            let mut a = if hp.yarn_log_mul != 0.0 {
                // DeepSeek V2 special case: `mscale = mscale_all_dim` unless that is 1
                let mscale = if hp.yarn_log_mul != 1.0 {
                    hp.yarn_log_mul
                } else {
                    1.0
                };
                get_mscale(factor, mscale) / get_mscale(factor, hp.yarn_log_mul)
            } else {
                get_mscale(factor, 1.0)
            };
            a *= 1.0 / (1.0 + 0.1 * factor.ln());
            rope_scaling.attn_factor = f64::from(a);
        }
        if set.get(&p("rope.scaling.attn_factor")).is_some() {
            rope_scaling.attn_factor *= f64::from(key_f(set, &p("rope.scaling.attn_factor"))?);
        }

        let (e, nh, nope, rp, vd, kl) =
            (hp.n_embd, hp.n_head, hp.nope, hp.rope, hp.v_dim, hp.kv_lora);
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let lite = set.tensor_info(&t("attn_q.weight")).is_some();
            if lite == (hp.q_lora > 0) {
                return Err(ModelError::Unsupported(format!(
                    "layer {il}: the file mixes the plain and the low-rank query projection across layers"
                )));
            }
            let (q_lora, wq) = if lite {
                (
                    None,
                    Some(matrix(set, &t("attn_q.weight"), e, nh * (nope + rp))?),
                )
            } else {
                (
                    Some((
                        matrix(set, &t("attn_q_a.weight"), e, hp.q_lora)?,
                        f32_tensor(set, &t("attn_q_a_norm.weight"), hp.q_lora)?,
                        matrix(set, &t("attn_q_b.weight"), hp.q_lora, nh * (nope + rp))?,
                    )),
                    None,
                )
            };
            let ffn = if il < hp.n_dense_lead {
                Ffn::Dense {
                    gate: matrix(set, &t("ffn_gate.weight"), e, hp.n_ff)?,
                    up: matrix(set, &t("ffn_up.weight"), e, hp.n_ff)?,
                    down: matrix(set, &t("ffn_down.weight"), hp.n_ff, e)?,
                }
            } else {
                let (ne, nff) = (hp.n_expert, hp.n_ff_exp);
                let shared = nff * hp.n_expert_shared;
                Ffn::Moe {
                    router: matrix(set, &t("ffn_gate_inp.weight"), e, ne)?,
                    select_bias: if set.tensor_info(&t("exp_probs_b.bias")).is_some() {
                        Some(f32_tensor(set, &t("exp_probs_b.bias"), ne)?)
                    } else {
                        None
                    },
                    gate: experts(set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                    up: experts(set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                    down: experts(set, &t("ffn_down_exps.weight"), nff, e, ne)?,
                    sh_gate: matrix(set, &t("ffn_gate_shexp.weight"), e, shared)?,
                    sh_up: matrix(set, &t("ffn_up_shexp.weight"), e, shared)?,
                    sh_down: matrix(set, &t("ffn_down_shexp.weight"), shared, e)?,
                }
            };
            let indexer = match &hp.indexer {
                Some(ix) => Some(Indexer {
                    attn_q_b: matrix(
                        set,
                        &t("indexer.attn_q_b.weight"),
                        hp.q_lora,
                        ix.n_head * ix.head_dim,
                    )?,
                    attn_k: matrix(set, &t("indexer.attn_k.weight"), e, ix.head_dim)?,
                    proj: matrix(set, &t("indexer.proj.weight"), e, ix.n_head)?,
                    k_norm: f32_tensor(set, &t("indexer.k_norm.weight"), ix.head_dim)?,
                    k_norm_b: f32_tensor(set, &t("indexer.k_norm.bias"), ix.head_dim)?,
                }),
                None => None,
            };
            let (wk_b, wv_b) = if legacy {
                legacy_kv_b(set, &t("attn_kv_b.weight"), nope, vd, kl, nh)?
            } else {
                (
                    KeyB::Split(experts(set, &t("attn_k_b.weight"), nope, kl, nh)?),
                    experts(set, &t("attn_v_b.weight"), kl, vd, nh)?,
                )
            };
            layers.push(Layer {
                indexer,
                attn_norm: f32_tensor(set, &t("attn_norm.weight"), e)?,
                q_lora,
                wq,
                wkv_a: matrix(set, &t("attn_kv_a_mqa.weight"), e, kl + rp)?,
                kv_a_norm: f32_tensor(set, &t("attn_kv_a_norm.weight"), kl)?,
                wk_b,
                wv_b,
                wo: matrix(set, &t("attn_output.weight"), nh * vd, e)?,
                ffn_norm: f32_tensor(set, &t("ffn_norm.weight"), e)?,
                ffn,
            });
        }
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        // untied when the file has output.weight; otherwise the reference's TENSOR_DUPLICATED fallback (the input table)
        let output = if set.tensor_info("output.weight").is_some() {
            matrix(set, "output.weight", e, hp.n_vocab)?
        } else {
            tok_embd
        };
        Ok(Self {
            output_norm: f32_tensor(set, "output_norm.weight", e)?,
            hp,
            tok_embd,
            output,
            layers,
            rope_scaling,
            prefill_rows: 256,
        })
    }

    /// Sets the rows per block of a chunked prefill (at least 1). Every result is bit-identical whatever the value; larger
    /// blocks read each weight once for more rows.
    pub fn set_prefill_rows(&mut self, rows: usize) {
        self.prefill_rows = rows.max(1);
    }

    /// The width of one cached key row: `kv_lora + rope`, plus the indexer key on a V3.2 model (S17f-R004, S17g-R003). The
    /// value side of the cache is empty.
    #[must_use]
    pub fn cache_row_width(&self) -> usize {
        self.hp.kv_lora + self.hp.rope + self.hp.indexer.map_or(0, |i| i.head_dim)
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

    /// The score scale of the graph: `mscale^2 / sqrt(nope + rope)` with llama.cpp's YaRN pre-scaling of the attention factor
    /// (deepseek2.cpp: "pre-scale kq_scale and attn_factor to make the YaRN RoPE work").
    fn kq_scale(&self) -> f32 {
        let s = &self.rope_scaling;
        let log_inv = if s.is_none() {
            0.0
        } else {
            (1.0 / s.freq_scale()).ln() as f32
        };
        let attn_factor = if s.is_none() {
            1.0
        } else {
            s.attn_factor as f32
        };
        let org = attn_factor * (1.0 + 0.1 * log_inv);
        let mscale = org * (1.0 + 0.1 * self.hp.yarn_log_mul * log_inv);
        mscale * mscale / (self.hp.k_dim() as f32).sqrt()
    }

    /// The attention of layer `il` for the token at `pos`: appends the cell to `cache` and returns the output projection.
    fn attention(&self, il: usize, cache: &mut KvCache, hidden: &[f32], pos: u32) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let mut cur = vec![0f32; hp.n_embd];
        rms_norm_weighted(hidden, &layer.attn_norm, hp.eps, &mut cur);
        let pj = self.project_chunk(il, &cur, 1, false).remove(0);
        let att = self.attend_core(il, cache, pos, pj);
        let mut out = vec![0f32; hp.n_embd];
        layer.wo.matvec(&att, &mut out);
        out
    }

    /// The matrix products of layer `il`'s attention for `t` normed rows `cur`: the query, the latent key/value row and, with
    /// the indexer, its query heads, key and head weights. `batched` selects `matmul` (each weight row read once for all the
    /// rows) over `matvec`; row `i` is bit-identical either way.
    fn project_chunk(&self, il: usize, cur: &[f32], t: usize, batched: bool) -> Vec<Proj> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (nh, nope, rp, kl) = (hp.n_head, hp.nope, hp.rope, hp.kv_lora);
        let kd = nope + rp;
        let mul = |m: &Matrix<'_>, x: &[f32], width: usize| -> Vec<f32> {
            let mut out = vec![0f32; t * width];
            if batched {
                m.matmul(x, t, &mut out);
            } else {
                for (xi, oi) in x.chunks(x.len() / t).zip(out.chunks_mut(width)) {
                    m.matvec(xi, oi);
                }
            }
            out
        };
        let mut q = vec![0f32; t * nh * kd];
        // the normed latent query, kept for the indexer (empty in the lite variant, which has no indexer)
        let mut an = Vec::new();
        if let Some((wq_a, norm, wq_b)) = &layer.q_lora {
            let a = mul(wq_a, cur, hp.q_lora);
            an = vec![0f32; t * hp.q_lora];
            for (o, i) in an.chunks_mut(hp.q_lora).zip(a.chunks(hp.q_lora)) {
                rms_norm_weighted(i, norm, hp.eps, o);
            }
            q = mul(wq_b, &an, nh * kd);
        } else if let Some(wq) = &layer.wq {
            q = mul(wq, cur, nh * kd);
        }
        let kv = mul(&layer.wkv_a, cur, kl + rp);
        let ix = hp.indexer;
        let (mut iq, mut ik, mut iw) = (Vec::new(), Vec::new(), Vec::new());
        if let (Some(ixh), Some(ixl)) = (ix, &layer.indexer) {
            iq = mul(&ixl.attn_q_b, &an, ixh.n_head * ixh.head_dim);
            ik = mul(&ixl.attn_k, cur, ixh.head_dim);
            iw = mul(&ixl.proj, cur, ixh.n_head);
        }
        let take = |v: &[f32], i: usize, w: usize| -> Vec<f32> {
            if v.is_empty() {
                Vec::new()
            } else {
                v[i * w..(i + 1) * w].to_vec()
            }
        };
        let iwid = ix.map_or(0, |i| i.n_head * i.head_dim);
        (0..t)
            .map(|i| Proj {
                q: q[i * nh * kd..(i + 1) * nh * kd].to_vec(),
                kv: kv[i * (kl + rp)..(i + 1) * (kl + rp)].to_vec(),
                idx_q: take(&iq, i, iwid),
                idx_k_raw: take(&ik, i, ix.map_or(0, |x| x.head_dim)),
                idx_wts: take(&iw, i, ix.map_or(0, |x| x.n_head)),
            })
            .collect()
    }

    /// The stateful part of layer `il`'s attention for one token from its projections: the rotations, the cache append, the
    /// indexer selection and the attention itself. Returns the attention values (before `wo`).
    fn attend_core(&self, il: usize, cache: &mut KvCache, pos: u32, pj: Proj) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (nh, nope, rp, kl, vd) = (hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
        let kd = nope + rp;
        let Proj {
            mut q,
            mut kv,
            idx_q: mut idx_q_in,
            idx_k_raw,
            idx_wts: mut idx_wts_in,
        } = pj;
        let (c_raw, k_pe) = kv.split_at_mut(kl);
        rope_text_interleaved_scaling(k_pe, rp, rp, pos, &self.rope_scaling);
        let mut c = vec![0f32; kl];
        rms_norm_weighted(c_raw, &layer.kv_a_norm, hp.eps, &mut c);
        // the lightning indexer (V3.2): rotated query heads, the normed rotated key, the head weights
        let ix = hp.indexer;
        let idx_dim = ix.map_or(0, |i| i.head_dim);
        let mut idx_k = Vec::new();
        let mut idx_q = Vec::new();
        let mut idx_wts = Vec::new();
        if let (Some(ixh), Some(ixl)) = (ix, &layer.indexer) {
            idx_q = std::mem::take(&mut idx_q_in);
            rope_text_scaling(&mut idx_q, ixh.head_dim, rp, pos, &self.rope_scaling);
            idx_k = layer_norm(&idx_k_raw, &ixl.k_norm, &ixl.k_norm_b, INDEXER_NORM_EPS);
            rope_text_scaling(&mut idx_k, ixh.head_dim, rp, pos, &self.rope_scaling);
            idx_wts = std::mem::take(&mut idx_wts_in);
            let scale = 1.0 / ((ixh.head_dim * ixh.n_head) as f32).sqrt();
            idx_wts.iter_mut().for_each(|v| *v *= scale);
        }
        // the query per head: absorb the nope part into the latent space, rotate the rope part
        let mut qa = vec![0f32; nh * (kl + rp)];
        for h in 0..nh {
            let qh = &mut q[h * kd..(h + 1) * kd];
            rope_text_interleaved_scaling(&mut qh[nope..], rp, rp, pos, &self.rope_scaling);
            let out = &mut qa[h * (kl + rp)..(h + 1) * (kl + rp)];
            layer.wk_b.apply(h, nope, kl, &qh[..nope], &mut out[..kl]);
            out[kl..].copy_from_slice(&qh[nope..]);
        }
        // the cache row of keys is [latent, rotated k_pe, indexer key]; values are the latent
        let w = kl + rp + idx_dim;
        let mut krow = c.clone();
        krow.extend_from_slice(k_pe);
        krow.extend_from_slice(&idx_k);
        cache.k.push(&krow, w);
        let n = cache.k.len() / w;
        let scale = self.kq_scale();
        // dequantise the cells once, shared by every head (there is one kv head)
        let mut kbuf = vec![0f32; n * w];
        cache.k.read(0, &mut kbuf, w);
        // the positions the attention reads: all of them, or the indexer's best `top_k` (in position order)
        let sel: Vec<usize> = match ix {
            Some(ixh) if n > ixh.top_k => {
                let scores: Vec<f32> = (0..n)
                    .map(|j| {
                        let kj = &kbuf[j * w + kl + rp..(j + 1) * w];
                        let mut sum = 0f32;
                        for (h, &wt) in idx_wts.iter().enumerate() {
                            let d = dot(&idx_q[h * ixh.head_dim..(h + 1) * ixh.head_dim], kj);
                            sum += d.max(0.0) * wt;
                        }
                        sum
                    })
                    .collect();
                let mut best = partial_sort_top_k(&scores, ixh.top_k);
                best.sort_unstable();
                best
            }
            _ => (0..n).collect(),
        };
        let m = sel.len();
        // the values are the latent half of the key rows, transposed once so each dimension is one contiguous run
        let mut vt = vec![0f32; m * kl];
        for (i, &p) in sel.iter().enumerate() {
            for d in 0..kl {
                vt[d * m + i] = kbuf[p * w + d];
            }
        }
        let mut att = vec![0f32; nh * vd];
        // the heads are independent: one rayon task each (the result does not depend on the schedule)
        att.par_chunks_mut(vd).enumerate().for_each(|(h, out)| {
            let qh = &qa[h * (kl + rp)..(h + 1) * (kl + rp)];
            let mut scores: Vec<f32> = sel
                .iter()
                .map(|&p| dot(qh, &kbuf[p * w..p * w + kl + rp]) * scale)
                .collect();
            softmax(&mut scores);
            // the weighted latent, then the per-head value expansion
            let lat: Vec<f32> = (0..kl)
                .map(|d| dot(&vt[d * m..(d + 1) * m], &scores))
                .collect();
            layer.wv_b.get(h).matvec_seq(&lat, out);
        });
        att
    }

    /// The stateful part of layer `il`'s attention for one token, from matrix products made elsewhere (a device engine, ADR 0025):
    /// appends the token's cell to the layer's cache in `st`, selects the positions and attends. Returns the attention values
    /// before `wo`. Bit-identical to [`Self::forward`]'s own attention when the products are the CPU engine's.
    ///
    /// # Panics
    /// If `il` is not a layer of the model.
    pub fn attend_projected(
        &self,
        il: usize,
        st: &mut SeqState,
        pos: u32,
        p: AttnProjections,
    ) -> Vec<f32> {
        let LayerState::Attn(cache) = &mut st.layers[il] else {
            unreachable!("deepseek2 states hold only attention caches")
        };
        self.attend_core(
            il,
            cache,
            pos,
            Proj {
                q: p.q,
                kv: p.kv,
                idx_q: p.idx_q,
                idx_k_raw: p.idx_k_raw,
                idx_wts: p.idx_wts,
            },
        )
    }

    /// The attention score scale (`kq_scale`, with the YaRN magnitude correction when the scaling asks for it), for a device that runs the
    /// attention itself.
    #[must_use]
    pub fn attn_scale(&self) -> f32 {
        self.kq_scale()
    }

    /// Layer `il`'s expert selection bias (`None` for a dense layer or a model without one), for a device that routes itself.
    #[must_use]
    pub fn select_bias(&self, il: usize) -> Option<&[f32]> {
        match &self.layers[il].ffn {
            Ffn::Moe { select_bias, .. } => select_bias.as_deref(),
            Ffn::Dense { .. } => None,
        }
    }

    /// The experts and weights layer `il` selects from the router's logits for one token (`build_moe_ffn`), from logits made
    /// elsewhere. `None` for a dense layer.
    #[must_use]
    pub fn route_logits(&self, il: usize, logits: &[f32]) -> Option<(Vec<usize>, Vec<f32>)> {
        match &self.layers[il].ffn {
            Ffn::Dense { .. } => None,
            Ffn::Moe { select_bias, .. } => {
                Some(self.route_from_logits(logits.to_vec(), select_bias.as_deref()))
            }
        }
    }

    /// The expert selection for one token: the experts and their weights (`build_moe_ffn`).
    fn route(
        &self,
        router: &Matrix<'_>,
        select_bias: Option<&[f32]>,
        x: &[f32],
    ) -> (Vec<usize>, Vec<f32>) {
        let mut logits = vec![0f32; self.hp.n_expert];
        router.matvec(x, &mut logits);
        self.route_from_logits(logits, select_bias)
    }

    /// [`Self::route`] from the router's logits.
    fn route_from_logits(
        &self,
        logits: Vec<f32>,
        select_bias: Option<&[f32]>,
    ) -> (Vec<usize>, Vec<f32>) {
        let hp = &self.hp;
        let probs: Vec<f32> = match hp.gating {
            Gating::Softmax => {
                let mut p = logits;
                softmax(&mut p);
                p
            }
            Gating::Sigmoid => logits.iter().map(|&v| sigmoid(v)).collect(),
        };
        let mut sel_scores: Vec<f32> = match select_bias {
            Some(b) => probs.iter().zip(b).map(|(p, b)| p + b).collect(),
            None => probs.clone(),
        };
        if hp.n_expert_groups > 1 {
            let per = hp.n_expert / hp.n_expert_groups;
            // a group's score is the sum of its two best selection scores
            let group_scores: Vec<f32> = (0..hp.n_expert_groups)
                .map(|g| {
                    let top = top_k(&sel_scores[g * per..(g + 1) * per], 2);
                    top.iter().map(|&i| sel_scores[g * per + i]).sum()
                })
                .collect();
            let keep = top_k(&group_scores, hp.n_group_used);
            for g in 0..hp.n_expert_groups {
                if !keep.contains(&g) {
                    sel_scores[g * per..(g + 1) * per]
                        .iter_mut()
                        .for_each(|s| *s = f32::NEG_INFINITY);
                }
            }
        }
        let sel = top_k(&sel_scores, hp.n_expert_used);
        let mut weights: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
        if hp.expert_weights_norm {
            let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
            weights.iter_mut().for_each(|w| *w /= sum);
        }
        let s = hp.expert_weights_scale;
        if s != 0.0 && s != 1.0 {
            weights.iter_mut().for_each(|w| *w *= s);
        }
        (sel, weights)
    }

    /// Layer `il`'s FFN on the normed input `x`; MoE layers report their routing to `on_route`.
    fn ffn(&self, il: usize, x: &[f32], on_route: &mut RouteProbe<'_>) -> Vec<f32> {
        use rayon::prelude::*;
        let e = self.hp.n_embd;
        match &self.layers[il].ffn {
            Ffn::Dense { gate, up, down } => swiglu(gate, up, down, x),
            Ffn::Moe {
                router,
                select_bias,
                gate,
                up,
                down,
                sh_gate,
                sh_up,
                sh_down,
            } => {
                let (sel, weights) = self.route(router, select_bias.as_deref(), x);
                on_route(il, &sel, &weights);
                let runs: Vec<Vec<f32>> = sel
                    .par_iter()
                    .map(|&ex| swiglu_seq(&gate.get(ex), &up.get(ex), &down.get(ex), x))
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
                let shared = swiglu(sh_gate, sh_up, sh_down, x);
                out.iter().zip(&shared).map(|(a, b)| a + b).collect()
            }
        }
    }

    /// [`Self::ffn`] for `t` normed rows: every matrix runs once for the chunk (`matmul`); the selection, the weights and the
    /// slot-order sum are per row. Row `i` is bit-identical to `ffn` on that row.
    fn ffn_chunk(&self, il: usize, xs: &[f32], t: usize) -> Vec<f32> {
        let e = self.hp.n_embd;
        let swiglu_chunk =
            |gate: &Matrix<'_>, up: &Matrix<'_>, down: &Matrix<'_>, x: &[f32], n: usize| {
                let (mut g, mut u) = (vec![0f32; n * gate.rows], vec![0f32; n * up.rows]);
                gate.matmul(x, n, &mut g);
                up.matmul(x, n, &mut u);
                silu_mul(&mut g, &u);
                let mut out = vec![0f32; n * down.rows];
                down.matmul(&g, n, &mut out);
                out
            };
        match &self.layers[il].ffn {
            Ffn::Dense { gate, up, down } => swiglu_chunk(gate, up, down, xs, t),
            Ffn::Moe {
                router,
                select_bias,
                gate,
                up,
                down,
                sh_gate,
                sh_up,
                sh_down,
            } => {
                let ne = self.hp.n_expert;
                let mut logits = vec![0f32; t * ne];
                router.matmul(xs, t, &mut logits);
                let routes: Vec<(Vec<usize>, Vec<f32>)> = logits
                    .chunks(ne)
                    .map(|lg| self.route_from_logits(lg.to_vec(), select_bias.as_deref()))
                    .collect();
                let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
                for (ti, (sel, _)) in routes.iter().enumerate() {
                    for (slot, &ex) in sel.iter().enumerate() {
                        by_expert[ex].push((ti, slot));
                    }
                }
                let mut results: Vec<Vec<Vec<f32>>> =
                    vec![vec![Vec::new(); self.hp.n_expert_used]; t];
                for (ex, items) in by_expert.iter().enumerate() {
                    if items.is_empty() {
                        continue;
                    }
                    let gather: Vec<f32> = items
                        .iter()
                        .flat_map(|&(ti, _)| xs[ti * e..(ti + 1) * e].iter().copied())
                        .collect();
                    let d = swiglu_chunk(
                        &gate.get(ex),
                        &up.get(ex),
                        &down.get(ex),
                        &gather,
                        items.len(),
                    );
                    for (k, &(ti, slot)) in items.iter().enumerate() {
                        results[ti][slot] = d[k * e..(k + 1) * e].to_vec();
                    }
                }
                let shared = swiglu_chunk(sh_gate, sh_up, sh_down, xs, t);
                let mut out = vec![0f32; t * e];
                for ti in 0..t {
                    let weights = &routes[ti].1;
                    let mut acc = vec![0f32; e];
                    for (slot, run) in results[ti].iter().enumerate() {
                        for (o, &v) in acc.iter_mut().zip(run) {
                            if slot == 0 {
                                *o = v * weights[slot];
                            } else {
                                *o += v * weights[slot];
                            }
                        }
                    }
                    for ((o, a), sv) in out[ti * e..(ti + 1) * e]
                        .iter_mut()
                        .zip(&acc)
                        .zip(&shared[ti * e..(ti + 1) * e])
                    {
                        *o = a + sv;
                    }
                }
                out
            }
        }
    }

    /// One layer for a block of rows at once (positions `base..base + t`): the projections, `wo` and the FFN as matrix
    /// products, the stateful attention core row by row in order. `x[i]` are the residuals in and out. Row `i` is bit-identical
    /// to the single-token layer pass on that row.
    fn layer_chunk(
        &self,
        il: usize,
        cache: &mut KvCache,
        x: &mut [Vec<f32>],
        base: u32,
    ) -> Result<(), ModelError> {
        let hp = &self.hp;
        let (e, t) = (hp.n_embd, x.len());
        let layer = &self.layers[il];
        let mut normed = vec![0f32; t * e];
        for (i, xi) in x.iter().enumerate() {
            rms_norm_weighted(
                xi,
                &layer.attn_norm,
                hp.eps,
                &mut normed[i * e..(i + 1) * e],
            );
        }
        let projs = self.project_chunk(il, &normed, t, true);
        let row = hp.n_head * hp.v_dim;
        let mut att = vec![0f32; t * row];
        for (i, pj) in projs.into_iter().enumerate() {
            let a = self.attend_core(il, cache, base + i as u32, pj);
            att[i * row..(i + 1) * row].copy_from_slice(&a);
        }
        let mut attn_out = vec![0f32; t * e];
        layer.wo.matmul(&att, t, &mut attn_out);
        let mut mixed = Vec::with_capacity(t);
        let mut ffn_in = vec![0f32; t * e];
        for i in 0..t {
            let m: Vec<f32> = attn_out[i * e..(i + 1) * e]
                .iter()
                .zip(&x[i])
                .map(|(a, r)| a + r)
                .collect();
            ensure_finite(&m, il, "attention output")?;
            rms_norm_weighted(&m, &layer.ffn_norm, hp.eps, &mut ffn_in[i * e..(i + 1) * e]);
            mixed.push(m);
        }
        let ffn = self.ffn_chunk(il, &ffn_in, t);
        for i in 0..t {
            let out: Vec<f32> = ffn[i * e..(i + 1) * e]
                .iter()
                .zip(&mixed[i])
                .map(|(f, r)| f + r)
                .collect();
            ensure_finite(&out, il, "layer output")?;
            x[i] = out;
        }
        Ok(())
    }

    /// Runs the layers in `layers` (half-open) on the residual `hidden` of the token at position `pos`, appending that
    /// token's cell to those layers' KV caches. Does not advance `st.pos`.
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
                unreachable!("deepseek2 states hold only attention caches")
            };
            let att = self.attention(il, cache, &x, pos);
            let mixed: Vec<f32> = att.iter().zip(&x).map(|(a, r)| a + r).collect();
            ensure_finite(&mixed, il, "attention output")?;
            let mut normed = vec![0f32; hp.n_embd];
            rms_norm_weighted(&mixed, &self.layers[il].ffn_norm, hp.eps, &mut normed);
            let ffn = self.ffn(il, &normed, on_route);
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

    /// [`Self::forward`] with a probe called once per MoE layer with the selected experts and their weights.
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
        let base = st.pos;
        let mut finals: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        let mut t1 = t0;
        // blocks of rows share each weight read; the caches carry across blocks
        for (ci, chunk) in tokens.chunks(self.prefill_rows).enumerate() {
            let start = ci * self.prefill_rows;
            let mut x = Vec::with_capacity(chunk.len());
            for &tok in chunk {
                x.push(self.embed(tok)?);
            }
            if ci == 0 {
                t1 = std::time::Instant::now();
            }
            for il in 0..hp.n_layer {
                let LayerState::Attn(cache) = &mut st.layers[il] else {
                    unreachable!("deepseek2 states hold only attention caches")
                };
                self.layer_chunk(il, cache, &mut x, base + start as u32)?;
            }
            finals.extend(x);
        }
        let t2 = std::time::Instant::now();
        let first = if all_rows { 0 } else { tokens.len() - 1 };
        let mut logits = Vec::with_capacity((tokens.len() - first) * hp.n_vocab);
        for x in &finals[first..] {
            logits.extend(self.head(x)?);
        }
        crate::phases::record(crate::phases::CpuPhase::Embed, (t1 - t0).as_secs_f64());
        crate::phases::record(crate::phases::CpuPhase::Layers, (t2 - t1).as_secs_f64());
        crate::phases::record(crate::phases::CpuPhase::Head, t2.elapsed().as_secs_f64());
        st.pos += tokens.len() as u32;
        Ok(logits)
    }
}

/// The set of indices ggml's `top_k` keeps (`ggml_compute_forward_top_k_f32`): `std::partial_sort` of the indices with the
/// comparator `data[a] > data[b]`, as libstdc++ implements it (a heap selection, then a heap sort). Ties are resolved by that
/// algorithm, not by index, so the selection among equal scores (a ReLU gives many exact zeros) only matches llama.cpp when
/// the same algorithm runs. The order of the result is not meaningful.
pub(crate) fn partial_sort_top_k(data: &[f32], k: usize) -> Vec<usize> {
    let gt = |a: usize, b: usize| data[a] > data[b];
    let mut v: Vec<usize> = (0..data.len()).collect();
    let k = k.min(v.len());
    // __push_heap
    fn push_heap(
        v: &mut [usize],
        mut hole: usize,
        top: usize,
        value: usize,
        gt: &impl Fn(usize, usize) -> bool,
    ) {
        while hole > top {
            let parent = (hole - 1) / 2;
            if !gt(v[parent], value) {
                break;
            }
            v[hole] = v[parent];
            hole = parent;
        }
        v[hole] = value;
    }
    // __adjust_heap over v[..len]
    fn adjust_heap(
        v: &mut [usize],
        mut hole: usize,
        len: usize,
        value: usize,
        gt: &impl Fn(usize, usize) -> bool,
    ) {
        let top = hole;
        let mut child = hole;
        while child < len.saturating_sub(1) / 2 {
            child = 2 * (child + 1);
            if gt(v[child], v[child - 1]) {
                child -= 1;
            }
            v[hole] = v[child];
            hole = child;
        }
        if len.is_multiple_of(2) && child == (len - 2) / 2 {
            child = 2 * (child + 1);
            v[hole] = v[child - 1];
            hole = child - 1;
        }
        push_heap(v, hole, top, value, gt);
    }
    if k >= 2 {
        // __make_heap(first, middle)
        let mut parent = (k - 2) / 2;
        loop {
            let value = v[parent];
            adjust_heap(&mut v, parent, k, value, &gt);
            if parent == 0 {
                break;
            }
            parent -= 1;
        }
    }
    if k >= 1 {
        // __heap_select: every later element that beats the heap's top replaces it
        for i in k..v.len() {
            if gt(v[i], v[0]) {
                let value = v[i];
                v[i] = v[0];
                adjust_heap(&mut v, 0, k, value, &gt);
            }
        }
    }
    v.truncate(k);
    v
}

/// LayerNorm with weight and bias, as ggml's `NORM` computes it: the mean and the variance in double precision.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let scale = 1.0 / (var + f64::from(eps)).sqrt() as f32;
    x.iter()
        .enumerate()
        .map(|(i, &v)| ((v - mean as f32) * scale) * w[i] + b[i])
        .collect()
}

/// `down(silu(gate x) * up x)` with the matrices' own parallel matvecs.
fn swiglu(gate: &Matrix<'_>, up: &Matrix<'_>, down: &Matrix<'_>, x: &[f32]) -> Vec<f32> {
    let (mut g, mut u) = (vec![0f32; gate.rows], vec![0f32; up.rows]);
    gate.matvec(x, &mut g);
    up.matvec(x, &mut u);
    silu_mul(&mut g, &u);
    let mut out = vec![0f32; down.rows];
    down.matvec(&g, &mut out);
    out
}

/// [`swiglu`] on the calling thread (one routed expert per rayon task).
fn swiglu_seq(gate: &Matrix<'_>, up: &Matrix<'_>, down: &Matrix<'_>, x: &[f32]) -> Vec<f32> {
    let (mut g, mut u) = (vec![0f32; gate.rows], vec![0f32; up.rows]);
    gate.matvec_seq(x, &mut g);
    up.matvec_seq(x, &mut u);
    silu_mul(&mut g, &u);
    let mut out = vec![0f32; down.rows];
    down.matvec_seq(&g, &mut out);
    out
}
