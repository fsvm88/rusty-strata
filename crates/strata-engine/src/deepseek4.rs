//! DeepSeek V4 (`general.architecture = deepseek4`, spec S17h): hyper-connections around every layer, multi-query attention over a
//! sliding window of raw keys plus compressed keys (every 4 or 128 positions one block, built by a learned softmax pooling), a
//! lightning indexer that picks the compressed blocks of the 4-ratio layers, attention sinks, a grouped low-rank output projection,
//! and an MoE with sqrt-softplus gating, hash-routed leading layers, a shared expert and a clamped SwiGLU.
//!
//! Reference: llama.cpp `src/models/deepseek4.cpp` (`llama_model_deepseek4`, graph and loader), `src/llama-kv-cache-dsv4.cpp`
//! (`dsv4_build_comp_plan`: which positions form a block, which blocks a token may read), `src/llama-graph.cpp` (`build_moe_ffn`),
//! MIT, see `THIRD_PARTY_NOTICES.md`. The graph is re-derived from the spec, not copied.
//!
//! The residual stream is `hc_mult` (4) parallel streams of `n_embd`. Before attention and again before the FFN a layer mixes them:
//! `pre` (a sigmoid per stream) weights them into one `n_embd` input, `post` and `comb` (a Sinkhorn-normalised `hc x hc` matrix)
//! spread the sublayer's output and the old streams back over the new ones. A final head mixes the streams once more before the output
//! norm. Everything here runs per token on the CPU in f32.
//!
//! Per layer and token: `qr = rms(wq_a . x)`, `q = rms_per_head(wq_b . qr)` rotated on its trailing `rope` elements, `kv = rms(wkv . x)`
//! rotated the same way (one key/value head shared by every query head, `K = V`). The raw keys of the last `sliding_window` tokens are
//! kept. A layer with a compression ratio `r` (4 or 128) also pools every `r` consecutive positions into one block: per position
//! `kv_state = wkv_c . x` and `score = wgate_c . x + ape[pos mod r]`; when a block completes the block's key is the softmax-weighted
//! (per channel, over the block's positions) sum of the `kv_state` rows, RMS normed and rotated at the block's first position. Ratio 4
//! overlaps: each block pools the previous window's first half-width channels and its own window's second half (the first block has no
//! previous window). A token reads the raw window and the blocks completed up to and including itself, `(pos + 1) / r` of them; on
//! 4-ratio layers only the best `top_k` of them as scored by the indexer (a second compressor over the same positions, scores
//! `sum_h relu(iq_h . ik_b) * w_h`). The attention output is rotated back (the inverse rotation at the token's position) before the
//! grouped output projection (`wo_a` per group, then `wo_b`).
//!
//! llama.cpp rotates queries, keys and the output by a Hadamard matrix around the attention and the indexer; the matrix is
//! orthonormal and applied on both sides of every dot product, so it is not applied here (rounding differs, values do not).
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use std::collections::VecDeque;

use rayon::prelude::*;

use strata_gguf::{GgufSet, Value};

use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::moe::{ExpertSet, gather_rows, scatter_rows, top_k};
use crate::ops::{dot, rms_norm, rms_norm_weighted, sigmoid, softmax, softmax_with_sink, softplus};
use crate::qwen3moe::opt_u;
use crate::rope::{RopeScaling, read_rope_scaling, rope_pair_cos_sin};

#[path = "deepseek4/dspark.rs"]
mod dspark;
pub use dspark::{Dspark, DsparkDraft, DsparkDrafter, DsparkState};

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "deepseek4";

/// Compression ratios the reference supports besides 0 (none).
const CSA_RATIO: usize = 4;
const HCA_RATIO: usize = 128;

/// The lightning indexer of a `deepseek4` model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Indexer4Hparams {
    /// Indexer heads (`attention.indexer.head_count`).
    pub n_head: usize,
    /// Width of an indexer head (`attention.indexer.key_length`); its trailing `rope` elements are rotated.
    pub head_dim: usize,
    /// Compressed blocks a token reads on a 4-ratio layer (`attention.indexer.top_k`).
    pub top_k: usize,
}

/// Hyperparameters of a `deepseek4` model (spec S17h, hparams table).
#[derive(Debug, Clone, PartialEq)]
pub struct Deepseek4Hparams {
    /// Layers (without any next-token-prediction block).
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Width of a head (`attention.key_length`, equal to `attention.value_length`).
    pub head_dim: usize,
    /// Rotated trailing width of a head (`rope.dimension_count`).
    pub rope: usize,
    /// Width of the latent query (`attention.q_lora_rank`).
    pub q_lora: usize,
    /// Output groups (`attention.output_group_count`).
    pub o_groups: usize,
    /// Width of one group's latent (`attention.output_lora_rank`).
    pub o_lora: usize,
    /// Raw keys kept per layer (`attention.sliding_window`).
    pub n_swa: usize,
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
    /// Per-layer SwiGLU clamp of the routed experts (`<= 1e-6`: none).
    pub swiglu_clamp_exp: Vec<f32>,
    /// Per-layer SwiGLU clamp of the shared expert.
    pub swiglu_clamp_shexp: Vec<f32>,
    /// Leading layers whose experts come from a per-token table (`hash_layer_count`).
    pub hash_layers: usize,
    /// The indexer.
    pub indexer: Indexer4Hparams,
    /// Compression ratio per layer: 0, 4 or 128.
    pub ratios: Vec<usize>,
    /// RoPE base of the layers that compress (`attention.compress_rope_freq_base`).
    pub compress_rope_base: f32,
    /// RoPE base of the other layers.
    pub rope_base: f32,
    /// Hyper-connection streams (`hyper_connection.count`; 4 is the only value the reference runs).
    pub hc_mult: usize,
    /// Sinkhorn iterations (`hyper_connection.sinkhorn_iterations`).
    pub hc_sinkhorn_iters: usize,
    /// Hyper-connection epsilon (`hyper_connection.epsilon`).
    pub hc_eps: f32,
    /// RMS epsilon.
    pub eps: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

impl Deepseek4Hparams {
    /// The width of the non-rotated leading part of a head.
    #[must_use]
    pub fn nope(&self) -> usize {
        self.head_dim - self.rope
    }

    /// Rejects values that would divide by zero, index out of range or describe a graph the reference does not run.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] / [`ModelError::Unsupported`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        let bad = |m: &str| Err(ModelError::Hparam(m.to_owned()));
        check_layer_count(self.n_layer)?;
        let positive = [
            ("block_count", self.n_layer),
            ("embedding_length", self.n_embd),
            ("attention.head_count", self.n_head),
            ("attention.key_length", self.head_dim),
            ("rope.dimension_count", self.rope),
            ("attention.q_lora_rank", self.q_lora),
            ("attention.output_group_count", self.o_groups),
            ("attention.output_lora_rank", self.o_lora),
            ("attention.sliding_window", self.n_swa),
            ("expert_count", self.n_expert),
            ("expert_used_count", self.n_expert_used),
            ("expert_feed_forward_length", self.n_ff_exp),
            ("expert_shared_count", self.n_expert_shared),
            ("attention.indexer.head_count", self.indexer.n_head),
            ("attention.indexer.key_length", self.indexer.head_dim),
            ("attention.indexer.top_k", self.indexer.top_k),
            (
                "hyper_connection.sinkhorn_iterations",
                self.hc_sinkhorn_iters,
            ),
            ("vocabulary size", self.n_vocab),
        ];
        if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
        }
        if self.hc_mult != 4 {
            return Err(ModelError::Unsupported(format!(
                "hyper_connection.count = {}: the reference graph only runs 4 streams",
                self.hc_mult
            )));
        }
        if self.rope >= self.head_dim || !self.rope.is_multiple_of(2) {
            return bad("rope.dimension_count must be even and below attention.key_length");
        }
        if self.indexer.head_dim < self.rope {
            return bad("attention.indexer.key_length is below rope.dimension_count");
        }
        if !self.n_head.is_multiple_of(self.o_groups) {
            return bad("attention.head_count is not a multiple of attention.output_group_count");
        }
        if self.n_expert_used > self.n_expert {
            return bad("expert_used_count exceeds expert_count");
        }
        if self.hash_layers > self.n_layer {
            return bad("hash_layer_count exceeds block_count");
        }
        if self.ratios.len() != self.n_layer {
            return bad("attention.compress_ratios does not have one entry per layer");
        }
        if let Some(r) = self
            .ratios
            .iter()
            .find(|&&r| r != 0 && r != CSA_RATIO && r != HCA_RATIO)
        {
            return Err(ModelError::Unsupported(format!(
                "compression ratio {r}: only 0, 4 and 128 are implemented"
            )));
        }
        // the projection widths the load multiplies from the metadata
        dim_mul(
            "attention.head_count * attention.key_length",
            self.n_head,
            self.head_dim,
        )?;
        dim_mul(
            "attention.indexer.head_count * attention.indexer.key_length",
            self.indexer.n_head,
            self.indexer.head_dim,
        )?;
        // the compressor pools `coff * width` values per row and stores `coff * width * ratio` position
        // embeddings; the ratio is 4 or 128 and `coff` 1 or 2, so the bind's largest products are
        // `128 * key_length` and `8 * indexer.key_length`
        dim_mul(
            "the compressor position-embedding width (128 * attention.key_length)",
            self.head_dim,
            128,
        )?;
        dim_mul(
            "the indexer compressor width (8 * attention.indexer.key_length)",
            self.indexer.head_dim,
            8,
        )?;
        dim_mul(
            "embedding_length * hyper_connection.count",
            self.n_embd,
            self.hc_mult,
        )?;
        dim_mul(
            "expert_feed_forward_length * expert_shared_count",
            self.n_ff_exp,
            self.n_expert_shared,
        )?;
        dim_mul(
            "attention.output_lora_rank * attention.output_group_count",
            self.o_lora,
            self.o_groups,
        )?;
        if !(self.eps.is_finite()
            && self.eps > 0.0
            && self.rope_base.is_finite()
            && self.rope_base > 0.0
            && self.compress_rope_base.is_finite()
            && self.compress_rope_base > 0.0
            && self.hc_eps.is_finite()
            && self.expert_weights_scale.is_finite())
        {
            return bad("epsilons and rope bases must be positive and finite, scales finite");
        }
        Ok(())
    }
}

/// The three hyper-connection tensors of one sublayer.
pub(crate) struct Hc<'a> {
    /// `[hc * n_embd -> (2 + hc) * hc]`.
    pub(crate) fn_: Matrix<'a>,
    /// `(2 + hc) * hc` offsets: `pre` (hc), `post` (hc), `comb` (hc * hc).
    pub(crate) base: Vec<f32>,
    /// `[pre, post, comb]` multipliers.
    pub(crate) scale: [f32; 3],
}

/// An attention compressor's tensors.
struct Compressor<'a> {
    /// `[n_embd -> coff * width]`: the values pooled.
    wkv: Matrix<'a>,
    /// `[n_embd -> coff * width]`: the pooling scores.
    wgate: Matrix<'a>,
    /// `[ratio][coff * width]` position embeddings added to the scores.
    ape: Vec<f32>,
    /// `[width]` RMS norm of a pooled block.
    norm: Vec<f32>,
}

/// The lightning indexer of one 4-ratio layer.
struct Lid<'a> {
    /// `[n_embd -> indexer_heads]`.
    proj: Matrix<'a>,
    /// `[q_lora -> indexer_heads * indexer_dim]`.
    q_b: Matrix<'a>,
    comp: Compressor<'a>,
}

/// Where a layer's experts come from.
enum Select {
    /// `exp_probs_b.bias` added to the probabilities for the selection only.
    Bias(Vec<f32>),
    /// `ffn_gate_tid2eid`: `n_expert_used` experts per token id.
    Hash(Vec<i32>),
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    sinks: Vec<f32>,
    wq_a: Matrix<'a>,
    q_a_norm: Vec<f32>,
    wq_b: Matrix<'a>,
    wkv: Matrix<'a>,
    kv_norm: Vec<f32>,
    /// `[o_group_dim -> o_lora]` per group.
    wo_a: ExpertSet<'a>,
    /// `[o_groups * o_lora -> n_embd]`.
    wo_b: Matrix<'a>,
    hc_attn: Hc<'a>,
    hc_ffn: Hc<'a>,
    comp: Option<Compressor<'a>>,
    lid: Option<Lid<'a>>,
    router: Matrix<'a>,
    select: Select,
    ffn_norm: Vec<f32>,
    gate: ExpertSet<'a>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
    sh_gate: Matrix<'a>,
    sh_up: Matrix<'a>,
    sh_down: Matrix<'a>,
}

/// What a compressor remembers: the rows of the last `2 * ratio` positions (the pooling inputs) and the blocks completed so far.
#[derive(Clone, Default)]
pub struct CompState {
    /// Position of the oldest row kept.
    first_pos: u32,
    kv: VecDeque<Vec<f32>>,
    score: VecDeque<Vec<f32>>,
    /// Completed blocks, oldest first: the key of each (rotated, normed).
    blocks: Vec<Vec<f32>>,
}

impl CompState {
    fn bytes(&self) -> usize {
        let rows = |d: &VecDeque<Vec<f32>>| d.iter().map(Vec::len).sum::<usize>();
        (rows(&self.kv) + rows(&self.score) + self.blocks.iter().map(Vec::len).sum::<usize>()) * 4
    }
}

/// The state of one `deepseek4` layer: the raw window and the compressors (cloned whole by a checkpoint).
#[derive(Clone, Default)]
pub struct Dsv4Layer {
    /// The raw keys (= values) of the last `sliding_window` tokens, oldest first.
    raw: VecDeque<Vec<f32>>,
    comp: CompState,
    lid: CompState,
}

impl Dsv4Layer {
    /// Heap bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.raw.iter().map(Vec::len).sum::<usize>() * 4 + self.comp.bytes() + self.lid.bytes()
    }
}

/// The widths a layer's state rows have (what a session file needs to cut its flat vectors back into rows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dsv4Shape {
    /// Width of a raw key row (`head_dim`).
    pub raw: usize,
    /// Compression ratio of the layer (0: none).
    pub ratio: usize,
    /// Width of an attention-compressor pooling row (`coff * head_dim`) and of its block (`head_dim`); 0 without compression.
    pub comp: (usize, usize),
    /// The same for the indexer's compressor; 0 on layers without an indexer.
    pub lid: (usize, usize),
}

/// One compressor's state as flat vectors (session files).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompFlat {
    /// Position of the oldest pooling row.
    pub first_pos: u32,
    /// Pooling values, row after row.
    pub kv: Vec<f32>,
    /// Pooling scores, row after row.
    pub score: Vec<f32>,
    /// Closed blocks, block after block.
    pub blocks: Vec<f32>,
}

/// A layer's state as flat vectors (session files, S17h-R012).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dsv4Flat {
    /// The raw window, row after row.
    pub raw: Vec<f32>,
    /// The attention compressor.
    pub comp: CompFlat,
    /// The indexer's compressor.
    pub lid: CompFlat,
}

impl CompState {
    fn to_flat(&self) -> CompFlat {
        let cat = |d: &VecDeque<Vec<f32>>| d.iter().flatten().copied().collect();
        CompFlat {
            first_pos: self.first_pos,
            kv: cat(&self.kv),
            score: cat(&self.score),
            blocks: self.blocks.iter().flatten().copied().collect(),
        }
    }

    /// Rebuilds a compressor from flat vectors, checking that they are what a sequence of `pos` positions leaves: the last
    /// `min(pos, 2 * ratio)` pooling rows, ending at `pos - 1`, and `pos / ratio` blocks.
    fn from_flat(
        f: &CompFlat,
        row: usize,
        block: usize,
        ratio: usize,
        pos: u32,
    ) -> Result<Self, String> {
        if row == 0 {
            return if f == &CompFlat::default() {
                Ok(Self::default())
            } else {
                Err("state for a compressor the layer does not have".into())
            };
        }
        let rows = (pos as usize).min(2 * ratio);
        if f.kv.len() != rows * row || f.score.len() != rows * row {
            return Err(format!("expected {rows} pooling rows of {row} values"));
        }
        if rows > 0 && f.first_pos as usize != pos as usize - rows {
            return Err("the pooling rows do not end at the sequence position".into());
        }
        let blocks = pos as usize / ratio;
        if f.blocks.len() != blocks * block {
            return Err(format!("expected {blocks} blocks of {block} values"));
        }
        let rows_of = |v: &[f32]| v.chunks_exact(row).map(<[f32]>::to_vec).collect();
        Ok(Self {
            first_pos: f.first_pos,
            kv: rows_of(&f.kv),
            score: rows_of(&f.score),
            blocks: f.blocks.chunks_exact(block).map(<[f32]>::to_vec).collect(),
        })
    }
}

impl Dsv4Layer {
    /// The state as flat vectors.
    #[must_use]
    pub fn to_flat(&self) -> Dsv4Flat {
        Dsv4Flat {
            raw: self.raw.iter().flatten().copied().collect(),
            comp: self.comp.to_flat(),
            lid: self.lid.to_flat(),
        }
    }

    /// Rebuilds a layer's state after `pos` positions from flat vectors, refusing anything a real run could not have left.
    ///
    /// # Errors
    /// A sentence naming what does not add up.
    pub fn from_flat(
        f: &Dsv4Flat,
        shape: Dsv4Shape,
        n_swa: usize,
        pos: u32,
    ) -> Result<Self, String> {
        let raw_rows = (pos as usize).min(n_swa);
        if f.raw.len() != raw_rows * shape.raw {
            return Err(format!(
                "expected {raw_rows} window rows of {} values",
                shape.raw
            ));
        }
        let (comp_row, comp_block) = shape.comp;
        let (lid_row, lid_block) = shape.lid;
        Ok(Self {
            raw: f.raw.chunks_exact(shape.raw).map(<[f32]>::to_vec).collect(),
            comp: CompState::from_flat(&f.comp, comp_row, comp_block, shape.ratio, pos)?,
            lid: CompState::from_flat(&f.lid, lid_row, lid_block, shape.ratio, pos)?,
        })
    }
}

/// The routing probe of [`Deepseek4::forward_traced`]: called with `(layer, selected experts, their weights)`.
pub type RouteProbe<'a> = dyn FnMut(usize, &[usize], &[f32]) + 'a;

/// A loaded `deepseek4` model borrowing the GGUF mapping.
pub struct Deepseek4<'a> {
    /// Hyperparameters.
    pub hp: Deepseek4Hparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    head: Hc<'a>,
    layers: Vec<Layer<'a>>,
    /// The file's rope scaling (before any flag/config override); the compressing layers apply it.
    rope_scaling: RopeScaling,
    /// Rows per block of a chunked prefill (default 256; results do not depend on it).
    prefill_rows: usize,
}

/// The embedding and output matrices a DSpark drafter borrows from its target (spec S25-R001).
#[derive(Clone, Copy)]
pub(crate) struct SharedEmbd<'a> {
    tok_embd: Matrix<'a>,
    output: Matrix<'a>,
    n_vocab: usize,
}

/// A float key that is one value for every layer or one per layer.
pub(crate) fn per_layer_f32(
    set: &GgufSet,
    key: &str,
    n_layer: usize,
    required: bool,
) -> Result<Option<Vec<f32>>, ModelError> {
    let as_f = |v: &Value| match v {
        Value::F32(x) => Some(*x),
        Value::F64(x) => Some(*x as f32),
        _ => None,
    };
    match set.get(key) {
        None if required => Err(ModelError::Key(key.to_owned())),
        None => Ok(None),
        Some(Value::Array(a)) => {
            if a.len() < n_layer {
                return Err(ModelError::Hparam(format!(
                    "{key} has {} entries for {n_layer} layers",
                    a.len()
                )));
            }
            a.iter()
                .take(n_layer)
                .map(|v| as_f(v).ok_or_else(|| ModelError::Key(key.to_owned())))
                .collect::<Result<Vec<_>, _>>()
                .map(Some)
        }
        Some(v) => as_f(v)
            .map(|x| Some(vec![x; n_layer]))
            .ok_or_else(|| ModelError::Key(key.to_owned())),
    }
}

/// Tensors that change the arithmetic and that this engine does not implement (S17h-R003). Their presence is an error.
fn reject_unsupported_tensors(set: &GgufSet, n_layer: usize) -> Result<(), ModelError> {
    for il in 0..n_layer {
        for s in [
            "ffn_gate_up_exps.weight",
            "ffn_exp_probs_b_vl.bias",
            "ffn_gate_inp.bias",
            "ffn_gate_exps.bias",
            "ffn_up_exps.bias",
            "ffn_down_exps.bias",
            "rope_freqs.weight",
            "attn_output.scale",
            "ffn_gate_exps.scale",
            "ffn_up_exps.scale",
            "ffn_down_exps.scale",
        ] {
            let name = format!("blk.{il}.{s}");
            if set.tensor_info(&name).is_some() {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name}: fused gate/up, biases, the image-token routing bias, RoPE factors and scales are not part \
                     of the deepseek4 graph in this engine"
                )));
            }
        }
    }
    if set
        .tensor_info(&format!("blk.{n_layer}.nextn.eh_proj.weight"))
        .is_some()
    {
        return Err(ModelError::Unsupported(
            "this file carries a next-token-prediction (MTP) block; it is not run by the deepseek4 engine".into(),
        ));
    }
    Ok(())
}

pub(crate) fn hc_tensors<'a>(
    set: &'a GgufSet,
    il: usize,
    which: &str,
    hc_dim: usize,
    mix: usize,
) -> Result<Hc<'a>, ModelError> {
    let t = |s: &str| format!("blk.{il}.hc_{which}_{s}.weight");
    let scale = f32_tensor(set, &t("scale"), 3)?;
    Ok(Hc {
        fn_: matrix(set, &t("fn"), hc_dim, mix)?,
        base: f32_tensor(set, &t("base"), mix)?,
        scale: [scale[0], scale[1], scale[2]],
    })
}

/// The grouped low-rank output projection of `t` rows: gather each group's slice, project with `wo_a`, write it back
/// group by group, then `wo_b`. Row `i` is bit-identical to the one-row projection on that row.
#[allow(
    clippy::too_many_arguments,
    reason = "the two model versions pass the same hparams and the layer's two matrices; a struct would only rename the call"
)]
pub(crate) fn out_proj_chunk(
    wo_a: &ExpertSet<'_>,
    wo_b: &Matrix<'_>,
    n_head: usize,
    head_dim: usize,
    o_groups: usize,
    o_lora: usize,
    n_embd: usize,
    att: &[f32],
    t: usize,
) -> Vec<f32> {
    let (og, ol) = (o_groups, o_lora);
    let row = n_head * head_dim;
    let gd = row / og;
    let mut oa = vec![0f32; t * og * ol];
    for g in 0..og {
        let gather: Vec<f32> = (0..t)
            .flat_map(|i| {
                att[i * row + g * gd..i * row + (g + 1) * gd]
                    .iter()
                    .copied()
            })
            .collect();
        let mut part = vec![0f32; t * ol];
        wo_a.get(g).matmul(&gather, t, &mut part);
        for i in 0..t {
            oa[i * og * ol + g * ol..i * og * ol + (g + 1) * ol]
                .copy_from_slice(&part[i * ol..(i + 1) * ol]);
        }
    }
    let mut out = vec![0f32; t * n_embd];
    wo_b.matmul(&oa, t, &mut out);
    out
}

fn compressor<'a>(
    set: &'a GgufSet,
    name: &str,
    il: usize,
    n_embd: usize,
    width: usize,
    coff: usize,
    ratio: usize,
) -> Result<Compressor<'a>, ModelError> {
    let t = |s: &str| format!("blk.{il}.{name}_{s}.weight");
    Ok(Compressor {
        wkv: matrix(set, &t("kv"), n_embd, coff * width)?,
        wgate: matrix(set, &t("gate"), n_embd, coff * width)?,
        ape: f32_tensor(set, &t("ape"), coff * width * ratio)?,
        norm: f32_tensor(set, &t("norm"), width)?,
    })
}

impl<'a> Deepseek4<'a> {
    /// Binds the model's hyperparameters and tensors from `set` (S17h-R001, R002, R003).
    ///
    /// # Errors
    /// Wrong architecture (named), missing keys or tensors (named), shape mismatches (named), unsupported features
    /// and hyperparameters that cannot describe a runnable model.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        Self::load_arch(set, ARCH, None)
    }

    /// Binds a file whose `general.architecture` is `want` and whose hyperparameters sit under that prefix. A DSpark drafter
    /// (spec S25-R001, `dflash`) has the same blocks as a V4 model but no embedding or output matrix: `shared` supplies the
    /// target's, and the vocabulary size comes from it.
    fn load_arch(
        set: &'a GgufSet,
        want: &str,
        shared: Option<SharedEmbd<'a>>,
    ) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if arch != want {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let p = |s: &str| format!("{want}.{s}");
        let n_all = key_u(set, &p("block_count"))?;
        check_layer_count(n_all)?;
        // a next-token-prediction block makes `block_count` larger than the trunk; llama.cpp drops the count when the tensors are absent
        let nextn = opt_u(set, &p("nextn_predict_layers"))?.unwrap_or(0);
        let has_mtp = nextn > 0
            && nextn < n_all
            && set
                .tensor_info(&format!("blk.{}.nextn.eh_proj.weight", n_all - nextn))
                .is_some();
        let n_layer = if has_mtp { n_all - nextn } else { n_all };
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_head = key_u(set, &p("attention.head_count"))?;
        let head_dim = key_u(set, &p("attention.key_length"))?;
        if let Some(v) = opt_u(set, &p("attention.value_length"))?
            && v != head_dim
        {
            return Err(ModelError::Unsupported(format!(
                "attention.value_length ({v}) differs from attention.key_length ({head_dim})"
            )));
        }
        let gating = key_u(set, &p("expert_gating_func"))?;
        if gating != 4 {
            return Err(ModelError::Unsupported(format!(
                "{} = {gating}: only sqrt-softplus gating (4) is implemented",
                p("expert_gating_func")
            )));
        }
        let ratios: Vec<usize> = match set.get(&p("attention.compress_ratios")) {
            Some(Value::Array(a)) => {
                if a.len() < n_all {
                    return Err(ModelError::Hparam(
                        "attention.compress_ratios is shorter than block_count".into(),
                    ));
                }
                a.iter()
                    .take(n_layer)
                    .map(|v| match v {
                        Value::U32(x) => Ok(*x as usize),
                        Value::I32(x) if *x >= 0 => Ok(*x as usize),
                        Value::U8(x) => Ok(usize::from(*x)),
                        Value::U64(x) => Ok(*x as usize),
                        _ => Err(ModelError::Key(p("attention.compress_ratios"))),
                    })
                    .collect::<Result<_, _>>()?
            }
            _ => return Err(ModelError::Key(p("attention.compress_ratios"))),
        };
        let weights_norm = match set.get(&p("expert_weights_norm")) {
            Some(Value::Bool(b)) => *b,
            _ => return Err(ModelError::Key(p("expert_weights_norm"))),
        };
        let clamp_exp = per_layer_f32(set, &p("swiglu_clamp_exp"), n_all, true)?
            .ok_or_else(|| ModelError::Key(p("swiglu_clamp_exp")))?;
        let clamp_sh = per_layer_f32(set, &p("swiglu_clamp_shexp"), n_all, false)?
            .unwrap_or_else(|| clamp_exp.clone());
        let n_vocab = match &shared {
            Some(s) => s.n_vocab,
            None => {
                let tok = set
                    .tensor_info("token_embd.weight")
                    .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
                tok.dims.get(1).copied().unwrap_or(0) as usize
            }
        };
        let rope_base = key_f(set, &p("rope.freq_base"))?;
        let hp = Deepseek4Hparams {
            n_layer,
            n_embd,
            n_head,
            head_dim,
            rope: key_u(set, &p("rope.dimension_count"))?,
            q_lora: key_u(set, &p("attention.q_lora_rank"))?,
            o_groups: key_u(set, &p("attention.output_group_count"))?,
            o_lora: key_u(set, &p("attention.output_lora_rank"))?,
            n_swa: key_u(set, &p("attention.sliding_window"))?,
            n_expert: key_u(set, &p("expert_count"))?,
            n_expert_used: key_u(set, &p("expert_used_count"))?,
            n_ff_exp: key_u(set, &p("expert_feed_forward_length"))?,
            n_expert_shared: key_u(set, &p("expert_shared_count"))?,
            expert_weights_scale: key_f(set, &p("expert_weights_scale"))?,
            expert_weights_norm: weights_norm,
            swiglu_clamp_exp: clamp_exp[..n_layer].to_vec(),
            swiglu_clamp_shexp: clamp_sh[..n_layer].to_vec(),
            hash_layers: key_u(set, &p("hash_layer_count"))?,
            indexer: Indexer4Hparams {
                n_head: key_u(set, &p("attention.indexer.head_count"))?,
                head_dim: key_u(set, &p("attention.indexer.key_length"))?,
                top_k: key_u(set, &p("attention.indexer.top_k"))?,
            },
            ratios,
            compress_rope_base: key_f(set, &p("attention.compress_rope_freq_base"))?,
            rope_base,
            hc_mult: key_u(set, &p("hyper_connection.count"))?,
            hc_sinkhorn_iters: key_u(set, &p("hyper_connection.sinkhorn_iterations"))?,
            hc_eps: key_f(set, &p("hyper_connection.epsilon"))?,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            n_vocab,
        };
        hp.validate()?;
        reject_unsupported_tensors(set, hp.n_layer)?;
        let rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;

        let (e, nh, d, rp) = (hp.n_embd, hp.n_head, hp.head_dim, hp.rope);
        let hc = hp.hc_mult;
        let (hc_dim, mix) = (hc * e, (2 + hc) * hc);
        let (og, ol) = (hp.o_groups, hp.o_lora);
        let o_group_dim = nh / og * d;
        let ix = hp.indexer;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let ratio = hp.ratios[il];
            let comp = if ratio != 0 {
                let coff = if ratio == CSA_RATIO { 2 } else { 1 };
                Some(compressor(set, "attn_compressor", il, e, d, coff, ratio)?)
            } else {
                None
            };
            let lid = if ratio == CSA_RATIO {
                Some(Lid {
                    proj: matrix(set, &t("indexer.proj.weight"), e, ix.n_head)?,
                    q_b: matrix(
                        set,
                        &t("indexer.attn_q_b.weight"),
                        hp.q_lora,
                        ix.n_head * ix.head_dim,
                    )?,
                    comp: compressor(set, "indexer_compressor", il, e, ix.head_dim, 2, ratio)?,
                })
            } else {
                None
            };
            let select = if il < hp.hash_layers {
                let name = t("ffn_gate_tid2eid.weight");
                let info = set
                    .tensor_info(&name)
                    .ok_or_else(|| ModelError::Tensor(name.clone()))?;
                if info.dims != [hp.n_expert_used as u64, hp.n_vocab as u64]
                    || info.ty != strata_gguf::GgmlType::I32
                {
                    return Err(ModelError::Shape {
                        name,
                        expected: vec![hp.n_expert_used as u64, hp.n_vocab as u64],
                        found: info.dims.clone(),
                    });
                }
                let table: Vec<i32> = set
                    .tensor_data(&t("ffn_gate_tid2eid.weight"))?
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| i32::from_le_bytes(*b))
                    .collect();
                if let Some(bad) = table.iter().find(|&&x| x < 0 || x as usize >= hp.n_expert) {
                    return Err(ModelError::Hparam(format!(
                        "{}: expert id {bad} outside 0..{}",
                        t("ffn_gate_tid2eid.weight"),
                        hp.n_expert
                    )));
                }
                Select::Hash(table)
            } else {
                Select::Bias(f32_tensor(set, &t("exp_probs_b.bias"), hp.n_expert)?)
            };
            let (ne, nff) = (hp.n_expert, hp.n_ff_exp);
            let shared = nff * hp.n_expert_shared;
            // the file stores wo_a as [o_group_dim, o_lora * o_groups]; the reference reads it as [o_group_dim, o_lora, o_groups]
            let wo_a_name = t("attn_output_a.weight");
            let info = set
                .tensor_info(&wo_a_name)
                .ok_or_else(|| ModelError::Tensor(wo_a_name.clone()))?;
            let ok = info.dims == [o_group_dim as u64, (ol * og) as u64]
                || info.dims == [o_group_dim as u64, ol as u64, og as u64];
            if !ok {
                return Err(ModelError::Shape {
                    name: wo_a_name,
                    expected: vec![o_group_dim as u64, ol as u64, og as u64],
                    found: info.dims.clone(),
                });
            }
            let wo_a = ExpertSet::new(set.tensor_data(&wo_a_name)?, info.ty, ol, o_group_dim, og)?;
            layers.push(Layer {
                attn_norm: f32_tensor(set, &t("attn_norm.weight"), e)?,
                sinks: f32_tensor(set, &t("attn_sinks.weight"), nh)?,
                wq_a: matrix(set, &t("attn_q_a.weight"), e, hp.q_lora)?,
                q_a_norm: f32_tensor(set, &t("attn_q_a_norm.weight"), hp.q_lora)?,
                wq_b: matrix(set, &t("attn_q_b.weight"), hp.q_lora, nh * d)?,
                wkv: matrix(set, &t("attn_kv.weight"), e, d)?,
                kv_norm: f32_tensor(set, &t("attn_kv_a_norm.weight"), d)?,
                wo_a,
                wo_b: matrix(set, &t("attn_output_b.weight"), og * ol, e)?,
                hc_attn: hc_tensors(set, il, "attn", hc_dim, mix)?,
                hc_ffn: hc_tensors(set, il, "ffn", hc_dim, mix)?,
                comp,
                lid,
                router: matrix(set, &t("ffn_gate_inp.weight"), e, ne)?,
                select,
                ffn_norm: f32_tensor(set, &t("ffn_norm.weight"), e)?,
                gate: experts(set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                up: experts(set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                down: experts(set, &t("ffn_down_exps.weight"), nff, e, ne)?,
                sh_gate: matrix(set, &t("ffn_gate_shexp.weight"), e, shared)?,
                sh_up: matrix(set, &t("ffn_up_shexp.weight"), e, shared)?,
                sh_down: matrix(set, &t("ffn_down_shexp.weight"), shared, e)?,
            });
        }
        let _ = rp;
        let (tok_embd, output) = match shared {
            Some(s) => (s.tok_embd, s.output),
            None => (
                matrix(set, "token_embd.weight", e, hp.n_vocab)?,
                matrix(set, "output.weight", e, hp.n_vocab)?,
            ),
        };
        let head_scale = f32_tensor(set, "output_hc_scale.weight", 1)?;
        let head = Hc {
            fn_: matrix(set, "output_hc_fn.weight", hc_dim, hc)?,
            base: f32_tensor(set, "output_hc_base.weight", hc)?,
            scale: [head_scale[0], 0.0, 0.0],
        };
        Ok(Self {
            output_norm: f32_tensor(set, "output_norm.weight", e)?,
            hp,
            tok_embd,
            output,
            head,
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

    /// The widths of layer `il`'s state rows (what a session file needs, S17h-R012).
    #[must_use]
    pub fn layer_shape(&self, il: usize) -> Dsv4Shape {
        let hp = &self.hp;
        let ratio = hp.ratios[il];
        let coff = if ratio == CSA_RATIO { 2 } else { 1 };
        Dsv4Shape {
            raw: hp.head_dim,
            ratio,
            comp: if ratio == 0 {
                (0, 0)
            } else {
                (coff * hp.head_dim, hp.head_dim)
            },
            lid: if ratio == CSA_RATIO {
                (2 * hp.indexer.head_dim, hp.indexer.head_dim)
            } else {
                (0, 0)
            },
        }
    }

    /// The rope scaling the file carries (spec S20), before any flag/config override.
    #[must_use]
    pub fn rope_scaling(&self) -> RopeScaling {
        self.rope_scaling
    }

    /// Replaces the file's rope scaling with the configuration resolved from the flags and the config file
    /// (spec S20). Must be called before any token is run: the state stores keys after rotation.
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

    /// A fresh sequence state. The storage format of the keys is f32 whatever the caller asks (the compressed blocks and the
    /// pooling rows are not a KV cache the quantised formats apply to; S17h-U4).
    #[must_use]
    pub fn new_state_with(&self, _kv: crate::attention::KvFormat) -> SeqState {
        SeqState {
            pos: 0,
            layers: (0..self.hp.n_layer)
                .map(|_| LayerState::Dsv4(Dsv4Layer::default()))
                .collect(),
        }
    }

    /// A fresh sequence state.
    #[must_use]
    pub fn new_state(&self) -> SeqState {
        self.new_state_with(crate::attention::KvFormat::F32)
    }

    /// The embedding row of `token`, repeated into the four residual streams.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] (nothing is consumed).
    pub fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        embed_streams(
            &self.tok_embd,
            self.hp.n_vocab,
            self.hp.n_embd,
            self.hp.hc_mult,
            token,
        )
    }

    /// The rope of layer `il`: the file's scaling at the compress base on layers that compress (with llama.cpp's attention
    /// factor, which cancels the magnitude term of YaRN), no scaling at the plain base on the others.
    fn layer_rope(&self, il: usize) -> RopeScaling {
        layer_rope_scaling(
            &self.hp.ratios,
            self.hp.rope_base,
            self.hp.compress_rope_base,
            self.rope_scaling,
            il,
        )
    }

    /// Rotates the trailing `rope` elements of `x` (one head) by `pos` (`invert`: the inverse rotation).
    fn rope_tail(&self, x: &mut [f32], pos: u32, sc: &RopeScaling, invert: bool) {
        rotate_rope_tail(self.hp.rope, x, pos, sc, invert);
    }

    /// One hyper-connection input: the mixed `n_embd` vector and the `post` / `comb` that spread the sublayer's output.
    fn hc_pre(&self, x: &[f32], hc: &Hc<'_>) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (e, n) = (self.hp.n_embd, self.hp.hc_mult);
        let eps = self.hp.hc_eps;
        let mut flat = vec![0f32; x.len()];
        rms_norm(x, self.hp.eps, &mut flat);
        let mut mixes = vec![0f32; (2 + n) * n];
        hc.fn_.matvec(&flat, &mut mixes);
        let pre: Vec<f32> = (0..n)
            .map(|i| sigmoid(mixes[i] * hc.scale[0] + hc.base[i]) + eps)
            .collect();
        let post: Vec<f32> = (0..n)
            .map(|i| 2.0 * sigmoid(mixes[n + i] * hc.scale[1] + hc.base[n + i]))
            .collect();
        // comb[dst + n * src]
        let mut comb: Vec<f32> = (0..n * n)
            .map(|k| mixes[2 * n + k] * hc.scale[2] + hc.base[2 * n + k])
            .collect();
        self.sinkhorn(&mut comb);
        let mut cur = vec![0f32; e];
        for (h, &w) in pre.iter().enumerate() {
            let xh = &x[h * e..(h + 1) * e];
            for (c, &v) in cur.iter_mut().zip(xh) {
                *c = if h == 0 { v * w } else { *c + v * w };
            }
        }
        (cur, post, comb)
    }

    /// llama.cpp's `build_hc_sinkhorn`: a softmax over `dst` for every `src`, `+ eps`, then alternating normalisations.
    fn sinkhorn(&self, m: &mut [f32]) {
        hc_sinkhorn(
            self.hp.hc_mult,
            self.hp.hc_eps,
            self.hp.hc_sinkhorn_iters,
            m,
        );
    }

    /// The streams after a sublayer: `out[dst] = post[dst] * y + sum_src comb[dst][src] * residual[src]`.
    fn hc_post(&self, y: &[f32], residual: &[f32], post: &[f32], comb: &[f32]) -> Vec<f32> {
        hc_post_streams(self.hp.n_embd, self.hp.hc_mult, y, residual, post, comb)
    }

    /// Pools one completed block: `rows` are the pooling inputs in position order (`None`: the missing previous window of the
    /// first block, a zero value with a score of minus infinity). `half` selects the channel range of each row.
    fn pool(
        &self,
        rows: &[Option<(&[f32], &[f32])>],
        range: &[std::ops::Range<usize>],
        width: usize,
        norm: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0f32; width];
        for (c, o) in out.iter_mut().enumerate() {
            // softmax over the rows for channel c
            let mut sc: Vec<f32> = rows
                .iter()
                .zip(range)
                .map(|(r, rg)| r.map_or(f32::NEG_INFINITY, |(_, s)| s[rg.start + c]))
                .collect();
            softmax(&mut sc);
            let mut acc = 0f32;
            for ((r, rg), w) in rows.iter().zip(range).zip(&sc) {
                let v = r.map_or(0.0, |(k, _)| k[rg.start + c]);
                acc += v * w;
            }
            *o = acc;
        }
        let mut normed = vec![0f32; width];
        rms_norm_weighted(&out, norm, self.hp.eps, &mut normed);
        normed
    }

    /// Feeds position `pos`'s pooling row to a compressor and, when a block completes, appends the block's key.
    #[allow(clippy::too_many_arguments)]
    fn compress(
        &self,
        st: &mut CompState,
        comp: &Compressor<'_>,
        cur: &[f32],
        pos: u32,
        ratio: usize,
        width: usize,
        sc: &RopeScaling,
    ) {
        let coff = if ratio == CSA_RATIO { 2 } else { 1 };
        let mut kv = vec![0f32; coff * width];
        comp.wkv.matvec(cur, &mut kv);
        let mut score = vec![0f32; coff * width];
        comp.wgate.matvec(cur, &mut score);
        let ape = &comp.ape[(pos as usize % ratio) * coff * width..][..coff * width];
        score.iter_mut().zip(ape).for_each(|(s, a)| *s += a);
        if st.kv.is_empty() {
            st.first_pos = pos;
        }
        st.kv.push_back(kv);
        st.score.push_back(score);
        while st.kv.len() > 2 * ratio {
            st.kv.pop_front();
            st.score.pop_front();
            st.first_pos += 1;
        }
        if !(pos as usize + 1).is_multiple_of(ratio) {
            return;
        }
        let start = pos as usize + 1 - ratio;
        let row = |p: usize| -> Option<(&[f32], &[f32])> {
            let i = p.checked_sub(st.first_pos as usize)?;
            Some((st.kv.get(i)?.as_slice(), st.score.get(i)?.as_slice()))
        };
        let mut rows: Vec<Option<(&[f32], &[f32])>> = Vec::new();
        let mut range = Vec::new();
        if coff == 2 {
            // the previous window contributes its first `width` channels; before the start of the sequence it is empty
            for j in 0..ratio {
                rows.push((start + j).checked_sub(ratio).and_then(&row));
                range.push(0..width);
            }
        }
        for j in 0..ratio {
            rows.push(row(start + j));
            let from = if coff == 2 { width } else { 0 };
            range.push(from..from + width);
        }
        let mut block = self.pool(&rows, &range, width, &comp.norm);
        self.rope_tail(&mut block, start as u32, sc, false);
        st.blocks.push(block);
    }

    /// The attention of layer `il` for the token at `pos`: updates the layer's state and returns the output projection.
    fn attention(&self, il: usize, ls: &mut Dsv4Layer, cur: &[f32], pos: u32) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (nh, d) = (hp.n_head, hp.head_dim);
        // the query: latent, normed, expanded
        let mut a = vec![0f32; hp.q_lora];
        layer.wq_a.matvec(cur, &mut a);
        let mut qr = vec![0f32; hp.q_lora];
        rms_norm_weighted(&a, &layer.q_a_norm, hp.eps, &mut qr);
        let mut q = vec![0f32; nh * d];
        layer.wq_b.matvec(&qr, &mut q);
        let mut kv_raw = vec![0f32; d];
        layer.wkv.matvec(cur, &mut kv_raw);
        let att = self.attend_core(il, ls, cur, &qr, q, &kv_raw, pos);
        let mut out = vec![0f32; hp.n_embd];
        self.out_proj(il, &att, &mut out);
        out
    }

    /// The matrix products of layer `il`'s attention for `t` normed rows at once (`matmul`): the normed latent query, the
    /// query and the raw key/value row of each. Row `i` is bit-identical to the matvecs of [`Self::attention`] on that row.
    fn project_chunk(
        &self,
        il: usize,
        cur: &[f32],
        t: usize,
    ) -> Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (nh, d) = (hp.n_head, hp.head_dim);
        let mut a = vec![0f32; t * hp.q_lora];
        layer.wq_a.matmul(cur, t, &mut a);
        let mut qr = vec![0f32; t * hp.q_lora];
        for (o, i) in qr.chunks_mut(hp.q_lora).zip(a.chunks(hp.q_lora)) {
            rms_norm_weighted(i, &layer.q_a_norm, hp.eps, o);
        }
        let mut q = vec![0f32; t * nh * d];
        layer.wq_b.matmul(&qr, t, &mut q);
        let mut kv_raw = vec![0f32; t * d];
        layer.wkv.matmul(cur, t, &mut kv_raw);
        (0..t)
            .map(|i| {
                (
                    qr[i * hp.q_lora..(i + 1) * hp.q_lora].to_vec(),
                    q[i * nh * d..(i + 1) * nh * d].to_vec(),
                    kv_raw[i * d..(i + 1) * d].to_vec(),
                )
            })
            .collect()
    }

    /// The grouped low-rank output projection of the attention values `att` into `out` (`n_embd`).
    fn out_proj(&self, il: usize, att: &[f32], out: &mut [f32]) {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (og, ol) = (hp.o_groups, hp.o_lora);
        let gd = hp.n_head / og * hp.head_dim;
        let mut oa = vec![0f32; og * ol];
        for g in 0..og {
            layer
                .wo_a
                .get(g)
                .matvec_seq(&att[g * gd..(g + 1) * gd], &mut oa[g * ol..(g + 1) * ol]);
        }
        layer.wo_b.matvec(&oa, out);
    }

    /// [`Self::out_proj`] for `t` rows of attention values (`matmul`); row `i` is bit-identical to `out_proj` on that row.
    fn out_proj_chunk(&self, il: usize, att: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        out_proj_chunk(
            &layer.wo_a,
            &layer.wo_b,
            hp.n_head,
            hp.head_dim,
            hp.o_groups,
            hp.o_lora,
            hp.n_embd,
            att,
            t,
        )
    }

    /// The stateful part of layer `il`'s attention for one token from its projections (`cur` the normed input, `qr` the
    /// normed latent query, `q` the query, `kv_raw` the raw key/value row): updates the layer's state, selects the compressed
    /// blocks and attends. Returns the values after the inverse rotation (before the output projection).
    #[allow(clippy::too_many_arguments)]
    fn attend_core(
        &self,
        il: usize,
        ls: &mut Dsv4Layer,
        cur: &[f32],
        qr: &[f32],
        mut q: Vec<f32>,
        kv_raw: &[f32],
        pos: u32,
    ) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (nh, d) = (hp.n_head, hp.head_dim);
        let sc = self.layer_rope(il);
        let ratio = hp.ratios[il];
        for h in 0..nh {
            let head = &mut q[h * d..(h + 1) * d];
            let src = head.to_vec();
            rms_norm(&src, hp.eps, head);
            self.rope_tail(head, pos, &sc, false);
        }
        // the key/value row of this token
        let mut kv = vec![0f32; d];
        rms_norm_weighted(kv_raw, &layer.kv_norm, hp.eps, &mut kv);
        self.rope_tail(&mut kv, pos, &sc, false);
        ls.raw.push_back(kv);
        while ls.raw.len() > hp.n_swa {
            ls.raw.pop_front();
        }
        // the compressors
        if let Some(comp) = &layer.comp {
            self.compress(&mut ls.comp, comp, cur, pos, ratio, d, &sc);
        }
        // which compressed blocks this token reads
        let n_visible = (pos as usize + 1).checked_div(ratio).unwrap_or(0);
        let blocks: Vec<usize> = match &layer.lid {
            Some(lid) => {
                let ix = hp.indexer;
                self.compress(&mut ls.lid, &lid.comp, cur, pos, ratio, ix.head_dim, &sc);
                let mut iq = vec![0f32; ix.n_head * ix.head_dim];
                lid.q_b.matvec(qr, &mut iq);
                for h in 0..ix.n_head {
                    self.rope_tail(
                        &mut iq[h * ix.head_dim..(h + 1) * ix.head_dim],
                        pos,
                        &sc,
                        false,
                    );
                }
                let mut w = vec![0f32; ix.n_head];
                lid.proj.matvec(cur, &mut w);
                let wscale = 1.0 / ((ix.head_dim * ix.n_head) as f32).sqrt();
                w.iter_mut().for_each(|v| *v *= wscale);
                if n_visible > ix.top_k {
                    let scores: Vec<f32> = ls.lid.blocks[..n_visible]
                        .iter()
                        .map(|k| {
                            let mut sum = 0f32;
                            for (h, &wt) in w.iter().enumerate() {
                                let dd = dot(&iq[h * ix.head_dim..(h + 1) * ix.head_dim], k);
                                sum += dd.max(0.0) * wt;
                            }
                            sum
                        })
                        .collect();
                    let mut best = crate::deepseek2::partial_sort_top_k(&scores, ix.top_k);
                    best.sort_unstable();
                    best
                } else {
                    (0..n_visible).collect()
                }
            }
            None => (0..n_visible).collect(),
        };
        let rows: Vec<&[f32]> = ls
            .raw
            .iter()
            .map(Vec::as_slice)
            .chain(blocks.iter().map(|&b| ls.comp.blocks[b].as_slice()))
            .collect();
        let scale = 1.0 / (d as f32).sqrt();
        let mut att = vec![0f32; nh * d];
        // the heads are independent: one rayon task each (the result does not depend on the schedule)
        att.par_chunks_mut(d).enumerate().for_each(|(h, out)| {
            let qh = &q[h * d..(h + 1) * d];
            let mut scores: Vec<f32> = rows.iter().map(|r| dot(qh, r) * scale).collect();
            softmax_with_sink(&mut scores, layer.sinks[h]);
            for (r, &p) in rows.iter().zip(&scores) {
                for (o, &v) in out.iter_mut().zip(*r) {
                    *o += p * v;
                }
            }
            self.rope_tail(out, pos, &sc, true);
        });
        att
    }

    /// The expert selection for one token (`build_moe_ffn`): the experts and their weights.
    fn route(&self, il: usize, x: &[f32], token: u32) -> (Vec<usize>, Vec<f32>) {
        let mut logits = vec![0f32; self.hp.n_expert];
        self.layers[il].router.matvec(x, &mut logits);
        self.route_from_logits(il, &logits, token)
    }

    /// [`Self::route`] from the router's logits.
    fn route_from_logits(&self, il: usize, logits: &[f32], token: u32) -> (Vec<usize>, Vec<f32>) {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let probs: Vec<f32> = logits.iter().map(|&l| softplus(l).sqrt()).collect();
        let sel: Vec<usize> = match &layer.select {
            Select::Hash(table) => table[token as usize * hp.n_expert_used..][..hp.n_expert_used]
                .iter()
                .map(|&e| e as usize)
                .collect(),
            Select::Bias(b) => {
                let sel_scores: Vec<f32> = probs.iter().zip(b).map(|(p, b)| p + b).collect();
                top_k(&sel_scores, hp.n_expert_used)
            }
        };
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

    /// Layer `il`'s FFN on the normed input `x`.
    fn ffn(&self, il: usize, x: &[f32], token: u32, on_route: &mut RouteProbe<'_>) -> Vec<f32> {
        let layer = &self.layers[il];
        let (sel, weights) = self.route(il, x, token);
        on_route(il, &sel, &weights);
        let (routed, shared) = moe_ffn_parts(
            &layer.gate,
            &layer.up,
            &layer.down,
            &layer.sh_gate,
            &layer.sh_up,
            &layer.sh_down,
            &sel,
            &weights,
            x,
            self.hp.n_embd,
            self.hp.swiglu_clamp_exp[il],
            self.hp.swiglu_clamp_shexp[il],
        );
        routed.iter().zip(&shared).map(|(a, b)| a + b).collect()
    }

    /// [`Self::ffn`] for `t` normed rows: the router, every expert matrix and the shared expert run once for the chunk
    /// (`matmul`); the selection, the weights and the slot-order sum are per row. Row `i` is bit-identical to `ffn` on that row.
    fn ffn_chunk(&self, il: usize, xs: &[f32], tokens: &[u32]) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        moe_ffn_chunk(
            &layer.router,
            &layer.gate,
            &layer.up,
            &layer.down,
            &layer.sh_gate,
            &layer.sh_up,
            &layer.sh_down,
            xs,
            hp.n_embd,
            hp.n_ff_exp,
            hp.n_expert,
            hp.n_expert_used,
            hp.swiglu_clamp_exp[il],
            hp.swiglu_clamp_shexp[il],
            |ti, lg| self.route_from_logits(il, lg, tokens[ti]),
        )
    }

    /// One layer for a block of rows at once (positions `base..base + t`): per row the hyper-connection mixes and norms, for the
    /// block the projections, the output projection and the FFN as matrix products, per row (in order) the stateful attention
    /// core. On return `x[i]` are the streams out. Row `i` is bit-identical to the single-token layer pass on that row.
    fn layer_chunk(
        &self,
        il: usize,
        ls: &mut Dsv4Layer,
        x: &mut [Vec<f32>],
        tokens: &[u32],
        base: u32,
    ) -> Result<(), ModelError> {
        let hp = &self.hp;
        let (e, t) = (hp.n_embd, x.len());
        let layer = &self.layers[il];
        let mut attn_hc = Vec::with_capacity(t);
        let mut normed = vec![0f32; t * e];
        for i in 0..t {
            let (cur, post, comb) = self.hc_pre(&x[i], &layer.hc_attn);
            rms_norm_weighted(
                &cur,
                &layer.attn_norm,
                hp.eps,
                &mut normed[i * e..(i + 1) * e],
            );
            attn_hc.push((post, comb));
        }
        let projs = self.project_chunk(il, &normed, t);
        let row = hp.n_head * hp.head_dim;
        let mut att = vec![0f32; t * row];
        for (i, (qr, q, kv_raw)) in projs.into_iter().enumerate() {
            let a = self.attend_core(
                il,
                ls,
                &normed[i * e..(i + 1) * e],
                &qr,
                q,
                &kv_raw,
                base + i as u32,
            );
            att[i * row..(i + 1) * row].copy_from_slice(&a);
        }
        let attn_out = self.out_proj_chunk(il, &att, t);
        let mut mixed = Vec::with_capacity(t);
        let mut ffn_hc = Vec::with_capacity(t);
        let mut ffn_in = vec![0f32; t * e];
        for i in 0..t {
            let ao = &attn_out[i * e..(i + 1) * e];
            ensure_finite(ao, il, "attention output")?;
            let m = self.hc_post(ao, &x[i], &attn_hc[i].0, &attn_hc[i].1);
            let (cur, post, comb) = self.hc_pre(&m, &layer.hc_ffn);
            rms_norm_weighted(
                &cur,
                &layer.ffn_norm,
                hp.eps,
                &mut ffn_in[i * e..(i + 1) * e],
            );
            ffn_hc.push((post, comb));
            mixed.push(m);
        }
        let ffn = self.ffn_chunk(il, &ffn_in, tokens);
        for i in 0..t {
            let out = self.hc_post(
                &ffn[i * e..(i + 1) * e],
                &mixed[i],
                &ffn_hc[i].0,
                &ffn_hc[i].1,
            );
            ensure_finite(&out, il, "layer output")?;
            x[i] = out;
        }
        Ok(())
    }

    fn run_layers(
        &self,
        st: &mut SeqState,
        mut x: Vec<f32>,
        token: u32,
        pos: u32,
        on_route: &mut RouteProbe<'_>,
        nudge: &mut dyn FnMut(&mut [f32]),
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        assert_eq!(x.len(), hp.n_embd * hp.hc_mult, "hidden width");
        for il in 0..hp.n_layer {
            nudge(&mut x);
            let LayerState::Dsv4(ls) = &mut st.layers[il] else {
                unreachable!("deepseek4 states hold only Dsv4 layers")
            };
            let layer = &self.layers[il];
            let residual = x;
            let (cur, post, comb) = self.hc_pre(&residual, &layer.hc_attn);
            let mut normed = vec![0f32; hp.n_embd];
            rms_norm_weighted(&cur, &layer.attn_norm, hp.eps, &mut normed);
            let att = self.attention(il, ls, &normed, pos);
            ensure_finite(&att, il, "attention output")?;
            let mixed = self.hc_post(&att, &residual, &post, &comb);
            let (cur, post, comb) = self.hc_pre(&mixed, &layer.hc_ffn);
            rms_norm_weighted(&cur, &layer.ffn_norm, hp.eps, &mut normed);
            let ffn = self.ffn(il, &normed, token, on_route);
            x = self.hc_post(&ffn, &mixed, &post, &comb);
            ensure_finite(&x, il, "layer output")?;
        }
        Ok(x)
    }

    /// The hyper-connection head, the output norm and the output matrix on the streams after the last layer: the logits.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let cur = self.head_hidden(hidden);
        let mut logits = vec![0f32; hp.n_vocab];
        self.output.matvec(&cur, &mut logits);
        ensure_finite(&logits, hp.n_layer, "logits")?;
        Ok(logits)
    }

    /// The head's hidden vector: the hyper-connection head over the streams and the output norm (what the output matrix reads).
    fn head_hidden(&self, hidden: &[f32]) -> Vec<f32> {
        let hp = &self.hp;
        let (e, n) = (hp.n_embd, hp.hc_mult);
        let mut flat = vec![0f32; hidden.len()];
        rms_norm(hidden, hp.eps, &mut flat);
        let mut mixes = vec![0f32; n];
        self.head.fn_.matvec(&flat, &mut mixes);
        let mut mixed = vec![0f32; e];
        for h in 0..n {
            let w = sigmoid(mixes[h] * self.head.scale[0] + self.head.base[h]) + hp.hc_eps;
            for (m, &v) in mixed.iter_mut().zip(&hidden[h * e..(h + 1) * e]) {
                *m = if h == 0 { v * w } else { *m + v * w };
            }
        }
        let mut cur = vec![0f32; e];
        rms_norm_weighted(&mixed, &self.output_norm, hp.eps, &mut cur);
        cur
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
        let x = self.run_layers(st, x, token, pos, on_route, &mut |_| {})?;
        let logits = self.head(&x)?;
        st.pos += 1;
        Ok(logits)
    }

    /// [`Self::forward`] with `nudge` called on the residual streams before every layer (the float-order sensitivity
    /// measurement of the real-file oracle test: it perturbs each layer input by a tiny relative amount).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_nudged(
        &self,
        st: &mut SeqState,
        token: u32,
        nudge: &mut dyn FnMut(&mut [f32]),
    ) -> Result<Vec<f32>, ModelError> {
        let x = self.embed(token)?;
        let pos = st.pos;
        let x = self.run_layers(st, x, token, pos, &mut |_, _, _| {}, nudge)?;
        let logits = self.head(&x)?;
        st.pos += 1;
        Ok(logits)
    }

    /// Runs `tokens` as one chunk and returns the logits after the last one.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed); [`ModelError::NonFinite`].
    pub fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.run_batch(st, tokens, false, &[]).map(|(l, _)| l)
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
        self.run_batch(st, tokens, true, &[]).map(|(l, _)| l)
    }

    /// As [`Self::forward_batch`] / [`Self::forward_batch_all`] (`all_rows`), also returning, for every fed token, the stacked taps of
    /// `layers` (spec S25-R002): for an id below the layer count the mean over the hyper-connection streams of the residual entering
    /// that layer, for the layer count itself the same mean of the last layer's output; each `n_embd` wide, `layers.len() * n_embd` per
    /// token, in the order given. The logits equal [`Self::forward_batch`]'s / [`Self::forward_batch_all`]'s bit for bit.
    ///
    /// # Errors
    /// As [`Self::forward_batch`]; [`ModelError::Hparam`] when a layer id is above the layer count.
    pub fn forward_batch_taps(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
        layers: &[usize],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        if let Some(&bad) = layers.iter().find(|&&l| l > self.hp.n_layer) {
            return Err(ModelError::Hparam(format!(
                "tap layer {bad} is above the layer count {}",
                self.hp.n_layer
            )));
        }
        self.run_batch(st, tokens, all_rows, layers)
    }

    /// The mean over the hyper-connection streams of `x` (`hc_mult * n_embd`), as llama.cpp's `build_hc_mean`: the sum divided by the
    /// stream count.
    fn hc_mean(&self, x: &[f32]) -> Vec<f32> {
        let (e, n) = (self.hp.n_embd, self.hp.hc_mult);
        (0..e)
            .map(|i| {
                let mut s = 0f32;
                for h in 0..n {
                    s += x[h * e + i];
                }
                s / n as f32
            })
            .collect()
    }

    fn run_batch(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
        all_rows: bool,
        taps: &[usize],
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let hp = &self.hp;
        if tokens.is_empty() {
            return Err(ModelError::EmptyBatch);
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
            return Err(ModelError::BadToken(bad));
        }
        let base = st.pos;
        let mut logits = Vec::new();
        let mut tap_rows = Vec::with_capacity(tokens.len() * taps.len() * hp.n_embd);
        // blocks of rows share each weight read; the state carries across blocks
        let chunk_rows = self.prefill_rows;
        let total = tokens.len();
        for (ci, chunk) in tokens.chunks(chunk_rows).enumerate() {
            let start = ci * chunk_rows;
            let mut x = Vec::with_capacity(chunk.len());
            for &tok in chunk {
                x.push(self.embed(tok)?);
            }
            // `chunk_taps[row][k]` is the tap of `taps[k]`, filled when the sweep reaches that layer
            let mut chunk_taps: Vec<Vec<Vec<f32>>> =
                vec![vec![Vec::new(); taps.len()]; chunk.len()];
            let mut tap_at = |x: &[Vec<f32>], il: usize| {
                for (k, &t) in taps.iter().enumerate() {
                    if t == il {
                        for (row, xi) in x.iter().enumerate() {
                            chunk_taps[row][k] = self.hc_mean(xi);
                        }
                    }
                }
            };
            for il in 0..hp.n_layer {
                tap_at(&x, il);
                let LayerState::Dsv4(ls) = &mut st.layers[il] else {
                    unreachable!("deepseek4 states hold only Dsv4 layers")
                };
                self.layer_chunk(il, ls, &mut x, chunk, base + start as u32)?;
            }
            tap_at(&x, hp.n_layer);
            for row in &chunk_taps {
                for t in row {
                    tap_rows.extend_from_slice(t);
                }
            }
            for (i, xi) in x.iter().enumerate() {
                if all_rows || start + i + 1 == total {
                    logits.extend(self.head(xi)?);
                }
            }
        }
        st.pos += tokens.len() as u32;
        Ok((logits, tap_rows))
    }
}

/// `g = swiglu(g, u)` elementwise: with `limit > 1e-6` ggml's `swiglu_clamp`, else the plain SwiGLU. Independent per element, so
/// a whole chunk's rows can be passed at once.
pub(crate) fn swiglu_apply(g: &mut [f32], u: &[f32], limit: f32) {
    if limit > 1e-6 {
        for (gv, &uv) in g.iter_mut().zip(u) {
            let gate = gv.min(limit);
            let up = uv.clamp(-limit, limit);
            *gv = gate / (1.0 + (-gate).exp()) * up;
        }
    } else {
        crate::ops::silu_mul(g, u);
    }
}

/// `down(swiglu(gate x, up x))`: with `limit > 1e-6` ggml's `swiglu_clamp` (`min(gate, limit)`, `clamp(up, -limit, limit)`), else the
/// plain SwiGLU. `seq` runs the three matrix products on the calling thread (one routed expert per rayon task).
pub(crate) fn swiglu_clamped(
    gate: &Matrix<'_>,
    up: &Matrix<'_>,
    down: &Matrix<'_>,
    x: &[f32],
    limit: f32,
    seq: bool,
) -> Vec<f32> {
    let (mut g, mut u) = (vec![0f32; gate.rows], vec![0f32; up.rows]);
    if seq {
        gate.matvec_seq(x, &mut g);
        up.matvec_seq(x, &mut u);
    } else {
        gate.matvec(x, &mut g);
        up.matvec(x, &mut u);
    }
    swiglu_apply(&mut g, &u, limit);
    let mut out = vec![0f32; down.rows];
    if seq {
        down.matvec_seq(&g, &mut out);
    } else {
        down.matvec(&g, &mut out);
    }
    out
}

/// One token's routed experts and shared expert: `(routed, shared)` separately, so a caller can trace them before adding
/// (deepseek41) or add them at once (deepseek4). The routed expert FFNs run in parallel; every sum is in slot order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_ffn_parts(
    gate: &ExpertSet<'_>,
    up: &ExpertSet<'_>,
    down: &ExpertSet<'_>,
    sh_gate: &Matrix<'_>,
    sh_up: &Matrix<'_>,
    sh_down: &Matrix<'_>,
    sel: &[usize],
    weights: &[f32],
    x: &[f32],
    e: usize,
    limit: f32,
    sh_limit: f32,
) -> (Vec<f32>, Vec<f32>) {
    let runs: Vec<Vec<f32>> = sel
        .par_iter()
        .map(|&ex| swiglu_clamped(&gate.get(ex), &up.get(ex), &down.get(ex), x, limit, true))
        .collect();
    let mut routed = vec![0f32; e];
    for (slot, run) in runs.iter().enumerate() {
        for (o, &v) in routed.iter_mut().zip(run) {
            if slot == 0 {
                *o = v * weights[slot];
            } else {
                *o += v * weights[slot];
            }
        }
    }
    let shared = swiglu_clamped(sh_gate, sh_up, sh_down, x, sh_limit, false);
    (routed, shared)
}

/// The token-batched form of [`moe_ffn_parts`]: the router and every expert matrix run once for the chunk (`matmul`), the
/// selection, weights and slot-order sum once per row. `route(row, logits)` is the caller's router (deepseek4 also hashes
/// the token); row `i` is bit-identical to the one-token form on that row.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_ffn_chunk(
    router: &Matrix<'_>,
    gate: &ExpertSet<'_>,
    up: &ExpertSet<'_>,
    down: &ExpertSet<'_>,
    sh_gate: &Matrix<'_>,
    sh_up: &Matrix<'_>,
    sh_down: &Matrix<'_>,
    xs: &[f32],
    e: usize,
    nff: usize,
    ne: usize,
    used: usize,
    limit: f32,
    sh_limit: f32,
    mut route: impl FnMut(usize, &[f32]) -> (Vec<usize>, Vec<f32>),
) -> Vec<f32> {
    let t = xs.len().checked_div(e).unwrap_or(0);
    let mut logits = vec![0f32; t * ne];
    router.matmul(xs, t, &mut logits);
    let routes: Vec<(Vec<usize>, Vec<f32>)> = logits
        .chunks(ne)
        .enumerate()
        .map(|(ti, lg)| route(ti, lg))
        .collect();
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
    for (ti, (sel, _)) in routes.iter().enumerate() {
        for (slot, &ex) in sel.iter().enumerate() {
            by_expert[ex].push((ti, slot));
        }
    }
    let mut results: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); used]; t];
    for (ex, items) in by_expert.iter().enumerate() {
        if items.is_empty() {
            continue;
        }
        let n = items.len();
        let gather = gather_rows(xs, items, e);
        let (mut g, mut u) = (vec![0f32; n * nff], vec![0f32; n * nff]);
        gate.get(ex).matmul(&gather, n, &mut g);
        up.get(ex).matmul(&gather, n, &mut u);
        swiglu_apply(&mut g, &u, limit);
        let mut d = vec![0f32; n * e];
        down.get(ex).matmul(&g, n, &mut d);
        scatter_rows(&mut results, items, &d, e);
    }
    let shared_w = sh_gate.rows;
    let (mut sg, mut su) = (vec![0f32; t * shared_w], vec![0f32; t * shared_w]);
    sh_gate.matmul(xs, t, &mut sg);
    sh_up.matmul(xs, t, &mut su);
    swiglu_apply(&mut sg, &su, sh_limit);
    let mut shared = vec![0f32; t * e];
    sh_down.matmul(&sg, t, &mut shared);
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

/// `embed` of the deepseek4 and deepseek41 models: the embedding row of `token`, repeated `hc_mult` times.
pub(crate) fn embed_streams(
    tok_embd: &Matrix<'_>,
    n_vocab: usize,
    n_embd: usize,
    hc_mult: usize,
    token: u32,
) -> Result<Vec<f32>, ModelError> {
    if token as usize >= n_vocab {
        return Err(ModelError::BadToken(token));
    }
    let e = n_embd;
    let mut row = vec![0f32; e];
    tok_embd.row_into(token as usize, &mut row);
    let mut x = Vec::with_capacity(e * hc_mult);
    for _ in 0..hc_mult {
        x.extend_from_slice(&row);
    }
    Ok(x)
}

/// `layer_rope` of the deepseek4 and deepseek41 models, from the four hparams and the rope scaling it reads.
pub(crate) fn layer_rope_scaling(
    ratios: &[usize],
    rope_base: f32,
    compress_rope_base: f32,
    rope_scaling: RopeScaling,
    il: usize,
) -> RopeScaling {
    if ratios[il] == 0 {
        return RopeScaling::unscaled(rope_base);
    }
    let mut s = rope_scaling;
    s.freq_base = f64::from(compress_rope_base);
    if s.ext_factor != 0.0 {
        let fs = s.freq_scale() as f32;
        s.attn_factor = f64::from(1.0 / (1.0 + 0.1 * (1.0 / fs).ln()));
    }
    s
}

/// `rope_tail` of the deepseek4 and deepseek41 models: rotates the trailing `rp` elements of `x` (one head) by `pos`
/// (`invert`: the inverse rotation).
pub(crate) fn rotate_rope_tail(rp: usize, x: &mut [f32], pos: u32, sc: &RopeScaling, invert: bool) {
    let n = x.len();
    let tail = &mut x[n - rp..];
    let cs = rope_pair_cos_sin(rp, pos, sc, None);
    for (i, &(c, s)) in cs.iter().enumerate() {
        let s = if invert { -s } else { s };
        let (x0, x1) = (tail[2 * i], tail[2 * i + 1]);
        tail[2 * i] = x0.mul_add(c, -(x1 * s));
        tail[2 * i + 1] = x0.mul_add(s, x1 * c);
    }
}

/// `sinkhorn` of the deepseek4 and deepseek41 models over the `n x n` matrix `m`, with `eps` and `iters` the hparams.
pub(crate) fn hc_sinkhorn(n: usize, eps: f32, iters: usize, m: &mut [f32]) {
    for src in 0..n {
        softmax(&mut m[src * n..(src + 1) * n]);
    }
    m.iter_mut().for_each(|v| *v += eps);
    // divide every [dst][..] by the sum over src
    let norm_dst = |m: &mut [f32]| {
        for dst in 0..n {
            let s: f32 = (0..n).map(|src| m[dst + n * src]).sum::<f32>() + eps;
            (0..n).for_each(|src| m[dst + n * src] /= s);
        }
    };
    // divide every [..][src] by the sum over dst
    let norm_src = |m: &mut [f32]| {
        for src in 0..n {
            let s: f32 = m[src * n..(src + 1) * n].iter().sum::<f32>() + eps;
            m[src * n..(src + 1) * n].iter_mut().for_each(|v| *v /= s);
        }
    };
    norm_dst(m);
    for _ in 1..iters {
        norm_src(m);
        norm_dst(m);
    }
}

/// `hc_post` of the deepseek4 and deepseek41 models: the streams after a sublayer, `e` = `n_embd`, `n` = `hc_mult`.
pub(crate) fn hc_post_streams(
    e: usize,
    n: usize,
    y: &[f32],
    residual: &[f32],
    post: &[f32],
    comb: &[f32],
) -> Vec<f32> {
    let mut out = vec![0f32; e * n];
    for dst in 0..n {
        let o = &mut out[dst * e..(dst + 1) * e];
        for (i, v) in o.iter_mut().enumerate() {
            let mut acc = y[i] * post[dst];
            for src in 0..n {
                acc += residual[src * e + i] * comb[dst + n * src];
            }
            *v = acc;
        }
    }
    out
}
