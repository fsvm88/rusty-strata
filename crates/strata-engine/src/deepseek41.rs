//! DeepSeek V4.1 (`general.architecture = deepseek41`, spec S17i): the V4 residual structure (four hyper-connection streams around
//! every sublayer, multi-query attention over a sliding window plus compressed keys, attention sinks, a grouped low-rank output
//! projection, an MoE with sqrt-softplus gating, a shared expert and a clamped SwiGLU) with these differences, all from llama.cpp's
//! `src/models/deepseek41.cpp` (ggml-org/llama.cpp commit recorded in ADR 0024's addendum, MIT, see `THIRD_PARTY_NOTICES.md`; the
//! graph is re-derived from the spec, not copied):
//!
//! - **Lagged pre-mix.** Each sublayer still computes its own `pre`, `post` and `comb` from the streams, but the vector that goes
//!   *into* a sublayer is collapsed with the previous sublayer's `pre`: the FFN reads `attn_mix.pre`, the next layer's attention
//!   reads the previous layer's `ffn_mix.pre`, the first layer's attention reads stream 0 as it is, and the output reads the last
//!   FFN's `pre`. There is no hyper-connection head.
//! - **No per-head query norm** (V4 normed every query head).
//! - **Ratios 1 and 2 without overlap.** A block pools `ratio` consecutive positions (ratio 1: the position itself, scores 0) by a
//!   per-channel softmax of the compressor's gate (no position embedding), is RMS normed and rotated at its first position. A token
//!   reads the blocks completed up to and including itself, `(pos + 1) / ratio`.
//! - **Shared compressor and indexer rows.** Only the layers listed in `attention.kv_source_layers` own a compressor; a block's row is
//!   `[compressed key | index key]` where the index key is `RMS(indexer.attn_k . latent) * indexer.k_norm` of the latent *before* its
//!   rotation, rotated at the block's first position on its trailing `rope` elements. A layer reads the rows of the latest kv source at
//!   or before it. Only the layers in `attention.indexer.source_layers` score the rows (`sum_h relu(iq_h . ik_j) * w_h`, keeping the
//!   best `top_k`); a layer reads the selection of the latest index source at or before it.
//! - **Candidate blocks (optional).** With `attention.indexer.candidate_source_layer` `c`, layer `c` also keeps the
//!   `candidate_top_k_blocks` best groups of `candidate_block_size` rows (a group scores its best row, the group holding the newest
//!   visible row is always kept); every later index source scores only the rows inside those groups.
//! - **Engram layers (optional).** At the start of each layer in `ple.layers` the streams receive an n-gram embedding: the token and
//!   its previous `ngram_size - 1` tokens are mapped through `engram.token_map`, hashed per head (`ple.layer_multipliers`,
//!   `ple.head_offsets`, `ple.head_vocab_sizes`), the rows of `per_layer_token_embd` are looked up, projected by `engram_kv` into a key
//!   per stream and one value, and `x_h += value * sigmoid(copysign(sqrt(max(|d_h|, 1e-6)), d_h))` with `d_h` the scaled sum of
//!   `rms(x_h) * rms(key_h) * engram_gate_h`.
//!
//! llama.cpp rotates by a Hadamard matrix around a *quantised* K cache only; this engine keeps f32 keys, so the rotation is not applied.
//! Everything runs per token on the CPU in f32.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use std::collections::VecDeque;

use rayon::prelude::*;

use strata_gguf::{GgufSet, Value};

use crate::deepseek4::{
    embed_streams, hc_post_streams, hc_sinkhorn, layer_rope_scaling, per_layer_f32,
    rotate_rope_tail,
};
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, SeqState, check_layer_count, dim_mul, ensure_finite, experts,
    f32_tensor, key_f, key_u, matrix,
};
use crate::moe::{ExpertSet, top_k};
use crate::ops::{dot, rms_norm, rms_norm_weighted, sigmoid, softmax, softmax_with_sink, softplus};
use crate::qwen3moe::opt_u;
use crate::rope::{RopeScaling, read_rope_scaling};

/// The `general.architecture` string this module loads.
pub const ARCH: &str = "deepseek41";

/// The n-gram embedding (Engram) of the layers listed in `ple.layers`.
#[derive(Debug, Clone, PartialEq)]
pub struct EngramHparams {
    /// The layers that have one, ascending.
    pub layers: Vec<usize>,
    /// Tokens hashed together (`ple.ngram_size`).
    pub n_gram: usize,
    /// Hash heads per n-gram order (`ple.heads_per_ngram`).
    pub heads_per_ngram: usize,
    /// Width of one table row (`embedding_length_per_layer_input`).
    pub head_dim: usize,
    /// Per module (layer) `n_gram` multipliers, back to back (`ple.layer_multipliers`).
    pub mult: Vec<u64>,
    /// Per module `(n_gram - 1) * heads_per_ngram` row offsets (`ple.head_offsets`).
    pub offsets: Vec<u64>,
    /// The same shape: the hash moduli (`ple.head_vocab_sizes`).
    pub primes: Vec<u64>,
    /// The compressed id of padding (`engram.token_map[engram.pad_token_id]`).
    pub pad: i64,
    /// Token id to compressed id (`engram.token_map`).
    pub token_map: Vec<i64>,
}

impl EngramHparams {
    /// Hash columns per module: `(n_gram - 1) * heads_per_ngram`.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.n_gram
            .saturating_sub(1)
            .saturating_mul(self.heads_per_ngram)
    }
}

/// Two-level selection of the indexer (`attention.indexer.candidate_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidates {
    /// The index source layer that picks the blocks.
    pub src: usize,
    /// Groups kept.
    pub top_k_blocks: usize,
    /// Rows per group.
    pub block_size: usize,
}

/// Hyperparameters of a `deepseek41` model (spec S17i).
#[derive(Debug, Clone, PartialEq)]
pub struct Deepseek41Hparams {
    /// Layers (without any trailing entries of `compress_ratios`).
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Width of a head (`attention.key_length`, equal to `attention.value_length`).
    pub head_dim: usize,
    /// Rotated trailing width of a head (`rope.dimension_count`).
    pub rope: usize,
    /// Width of the latent query.
    pub q_lora: usize,
    /// Output groups.
    pub o_groups: usize,
    /// Width of one group's latent.
    pub o_lora: usize,
    /// Raw keys kept per layer.
    pub n_swa: usize,
    /// Routed experts.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Routed expert width.
    pub n_ff_exp: usize,
    /// Shared experts.
    pub n_expert_shared: usize,
    /// Scale of the selected weights (`0` or `1`: none).
    pub expert_weights_scale: f32,
    /// Whether the selected weights are divided by their sum (only when more than one expert is used).
    pub expert_weights_norm: bool,
    /// Per-layer SwiGLU clamp of the routed experts (`<= 1e-6`: none).
    pub swiglu_clamp_exp: Vec<f32>,
    /// Per-layer SwiGLU clamp of the shared expert.
    pub swiglu_clamp_shexp: Vec<f32>,
    /// Indexer heads.
    pub idx_heads: usize,
    /// Width of an indexer head.
    pub idx_dim: usize,
    /// Compressed rows a token reads on an index source layer.
    pub top_k: usize,
    /// Compression ratio per layer: 0, 1 or 2.
    pub ratios: Vec<usize>,
    /// The kv source layer each compressed layer reads (`-1`: none).
    pub kv_src: Vec<i32>,
    /// The index source layer each compressed layer reads the selection of (`-1`: none).
    pub topk_src: Vec<i32>,
    /// Two-level selection, when the file has it.
    pub cand: Option<Candidates>,
    /// The n-gram embedding, when the file has it.
    pub engram: Option<EngramHparams>,
    /// RoPE base of the layers that compress.
    pub compress_rope_base: f32,
    /// RoPE base of the other layers.
    pub rope_base: f32,
    /// Hyper-connection streams (4 only).
    pub hc_mult: usize,
    /// Sinkhorn iterations.
    pub hc_sinkhorn_iters: usize,
    /// Hyper-connection epsilon.
    pub hc_eps: f32,
    /// RMS epsilon.
    pub eps: f32,
    /// Vocabulary size.
    pub n_vocab: usize,
}

impl Deepseek41Hparams {
    /// Rejects values that would divide by zero, index out of range or describe a graph the reference does not run.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] / [`ModelError::Unsupported`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
        let bad = |m: String| Err(ModelError::Hparam(m));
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
            ("attention.indexer.head_count", self.idx_heads),
            ("attention.indexer.key_length", self.idx_dim),
            ("attention.indexer.top_k", self.top_k),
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
            return bad(
                "rope.dimension_count must be even and below attention.key_length".to_owned(),
            );
        }
        if self.idx_dim < self.rope {
            return bad("attention.indexer.key_length is below rope.dimension_count".to_owned());
        }
        if !self.n_head.is_multiple_of(self.o_groups) {
            return bad(
                "attention.head_count is not a multiple of attention.output_group_count".to_owned(),
            );
        }
        if self.n_expert_used > self.n_expert {
            return bad("expert_used_count exceeds expert_count".to_owned());
        }
        if self.ratios.len() != self.n_layer
            || self.kv_src.len() != self.n_layer
            || self.topk_src.len() != self.n_layer
        {
            return bad("per-layer tables do not have one entry per layer".to_owned());
        }
        if let Some(r) = self.ratios.iter().find(|&&r| r > 2) {
            return Err(ModelError::Unsupported(format!(
                "compression ratio {r}: only 0, 1 and 2 are implemented"
            )));
        }
        if let Some(c) = self.cand {
            if c.block_size == 0 || c.top_k_blocks == 0 {
                return bad(
                    "candidate_block_size and candidate_top_k_blocks must be positive".to_owned(),
                );
            }
            // a restricted layer must still find `top_k` rows inside the kept groups, or the reference would pick rows
            // outside them in an order this engine does not reproduce
            let span = dim_mul(
                "(candidate_top_k_blocks - 1) * candidate_block_size",
                c.top_k_blocks - 1,
                c.block_size,
            )?;
            if span < self.top_k {
                return Err(ModelError::Unsupported(format!(
                    "(candidate_top_k_blocks - 1) * candidate_block_size ({span}) is below the indexer top_k ({})",
                    self.top_k
                )));
            }
        }
        // the projection widths the load multiplies from the metadata
        dim_mul(
            "attention.head_count * attention.key_length",
            self.n_head,
            self.head_dim,
        )?;
        dim_mul(
            "attention.indexer.head_count * attention.indexer.key_length",
            self.idx_heads,
            self.idx_dim,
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
        if let Some(g) = &self.engram {
            // the Engram KV row is `cols * head_dim` wide and `embedding_length * (hc + 1)` long
            let cols = dim_mul(
                "(ple.ngram_size - 1) * ple.heads_per_ngram",
                g.n_gram.saturating_sub(1),
                g.heads_per_ngram,
            )?;
            dim_mul("the Engram KV row width", cols, g.head_dim)?;
            dim_mul(
                "embedding_length * (hyper_connection.count + 1)",
                self.n_embd,
                self.hc_mult + 1,
            )?;
        }
        if !(self.eps.is_finite()
            && self.eps > 0.0
            && self.rope_base.is_finite()
            && self.rope_base > 0.0
            && self.compress_rope_base.is_finite()
            && self.compress_rope_base > 0.0
            && self.hc_eps.is_finite()
            && self.expert_weights_scale.is_finite())
        {
            return bad(
                "epsilons and rope bases must be positive and finite, scales finite".to_owned(),
            );
        }
        Ok(())
    }
}

/// The three hyper-connection tensors of one sublayer.
struct Hc<'a> {
    fn_: Matrix<'a>,
    base: Vec<f32>,
    scale: [f32; 3],
}

/// What one hyper-connection computes from the streams.
struct Mix {
    pre: Vec<f32>,
    post: Vec<f32>,
    comb: Vec<f32>,
}

/// The compressor and the index-key projection of a kv source layer.
struct Source<'a> {
    wkv: Matrix<'a>,
    /// Absent at ratio 1 (the scores are zero).
    wgate: Option<Matrix<'a>>,
    norm: Vec<f32>,
    /// `[head_dim -> idx_dim]`.
    idx_k: Matrix<'a>,
    idx_k_norm: Vec<f32>,
}

/// The scoring tensors of an index source layer.
struct Scorer<'a> {
    /// `[q_lora -> idx_heads * idx_dim]`.
    q_b: Matrix<'a>,
    /// `[n_embd -> idx_heads]`.
    proj: Matrix<'a>,
}

struct EngramLayer<'a> {
    /// `[heads * head_dim -> n_embd * (hc + 1)]`.
    kv: Matrix<'a>,
    /// `[hc][n_embd]`, dequantised.
    gate: Vec<f32>,
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    sinks: Vec<f32>,
    wq_a: Matrix<'a>,
    q_a_norm: Vec<f32>,
    wq_b: Matrix<'a>,
    wkv: Matrix<'a>,
    kv_norm: Vec<f32>,
    wo_a: ExpertSet<'a>,
    wo_b: Matrix<'a>,
    hc_attn: Hc<'a>,
    hc_ffn: Hc<'a>,
    source: Option<Source<'a>>,
    scorer: Option<Scorer<'a>>,
    engram: Option<EngramLayer<'a>>,
    router: Matrix<'a>,
    select_bias: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: ExpertSet<'a>,
    up: ExpertSet<'a>,
    down: ExpertSet<'a>,
    sh_gate: Matrix<'a>,
    sh_up: Matrix<'a>,
    sh_down: Matrix<'a>,
}

/// The state of one `deepseek41` layer (cloned whole by a checkpoint).
#[derive(Clone, Default)]
pub struct Dsv41Layer {
    /// The raw keys (= values) of the last `sliding_window` tokens, oldest first.
    raw: VecDeque<Vec<f32>>,
    /// Pooling inputs of the block being filled (kv source layers): per position the value row and the score row.
    pend_kv: Vec<Vec<f32>>,
    pend_score: Vec<Vec<f32>>,
    /// Closed blocks, oldest first (kv source layers): `[key (head_dim) | index key (idx_dim)]`.
    rows: Vec<Vec<f32>>,
    /// The previous tokens, oldest first, at most `ngram_size - 1` (layer 0 only, for the Engram hash).
    hist: Vec<u32>,
}

impl Dsv41Layer {
    /// Heap bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        let n = |v: &[Vec<f32>]| v.iter().map(Vec::len).sum::<usize>();
        let raw: usize = self.raw.iter().map(Vec::len).sum();
        (raw + n(&self.pend_kv) + n(&self.pend_score) + n(&self.rows)) * 4 + self.hist.len() * 4
    }
}

/// The widths a layer's state has (what a session file needs to cut its flat vectors back into rows).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dsv41Shape {
    /// Width of a raw key row (`head_dim`).
    pub raw: usize,
    /// Compression ratio of the layer (0: none).
    pub ratio: usize,
    /// Whether the layer owns a compressor (a kv source): it then keeps pooling rows and closed blocks.
    pub source: bool,
    /// Width of a closed block (`head_dim + idx_dim`); 0 without a compressor.
    pub row: usize,
    /// Tokens of history kept (`ngram_size - 1` on layer 0 of a model with an n-gram embedding, else 0).
    pub hist: usize,
}

/// A layer's state as flat vectors (session files, S17i-R012).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dsv41Flat {
    /// The raw window, row after row.
    pub raw: Vec<f32>,
    /// Pooling values of the open block, row after row.
    pub pend_kv: Vec<f32>,
    /// Pooling scores of the open block, row after row.
    pub pend_score: Vec<f32>,
    /// Closed blocks, block after block.
    pub rows: Vec<f32>,
    /// The previous tokens, oldest first.
    pub hist: Vec<u32>,
}

impl Dsv41Layer {
    /// The state as flat vectors.
    #[must_use]
    pub fn to_flat(&self) -> Dsv41Flat {
        let cat = |v: &[Vec<f32>]| v.iter().flatten().copied().collect();
        Dsv41Flat {
            raw: self.raw.iter().flatten().copied().collect(),
            pend_kv: cat(&self.pend_kv),
            pend_score: cat(&self.pend_score),
            rows: cat(&self.rows),
            hist: self.hist.clone(),
        }
    }

    /// Rebuilds a layer's state after `pos` positions from flat vectors, refusing anything a real run could not have left:
    /// a window of `min(pos, sliding_window)` rows, on a compressing layer `pos mod ratio` pooling rows and `pos / ratio`
    /// closed blocks (none on a layer without a compressor), and `min(pos, hist)` history tokens.
    ///
    /// # Errors
    /// A sentence naming what does not add up.
    pub fn from_flat(
        f: &Dsv41Flat,
        shape: Dsv41Shape,
        n_swa: usize,
        pos: u32,
        n_vocab: usize,
    ) -> Result<Self, String> {
        let pos = pos as usize;
        let raw_rows = pos.min(n_swa);
        if f.raw.len() != raw_rows * shape.raw {
            return Err(format!(
                "expected {raw_rows} window rows of {} values",
                shape.raw
            ));
        }
        let (pend, closed) = if shape.source {
            (pos % shape.ratio, pos / shape.ratio)
        } else {
            (0, 0)
        };
        if f.pend_kv.len() != pend * shape.raw || f.pend_score.len() != pend * shape.raw {
            return Err(format!(
                "expected {pend} open-block rows of {} values",
                shape.raw
            ));
        }
        if f.rows.len() != closed * shape.row {
            return Err(format!("expected {closed} blocks of {} values", shape.row));
        }
        if f.hist.len() != pos.min(shape.hist) {
            return Err(format!("expected {} history tokens", pos.min(shape.hist)));
        }
        if let Some(t) = f.hist.iter().find(|&&t| t as usize >= n_vocab) {
            return Err(format!("history token {t} is outside the vocabulary"));
        }
        let rows_of = |v: &[f32], w: usize| -> Vec<Vec<f32>> {
            if w == 0 {
                Vec::new()
            } else {
                v.chunks_exact(w).map(<[f32]>::to_vec).collect()
            }
        };
        Ok(Self {
            raw: rows_of(&f.raw, shape.raw).into(),
            pend_kv: rows_of(&f.pend_kv, shape.raw),
            pend_score: rows_of(&f.pend_score, shape.raw),
            rows: rows_of(&f.rows, shape.row),
            hist: f.hist.clone(),
        })
    }
}

/// The streams entering a layer and the previous FFN's pre-mix (`forward_teacher_forced`).
#[doc(hidden)]
pub type TeacherInput = (Vec<f32>, Option<Vec<f32>>);

/// What one token's pass shares between its layers.
struct TokenCtx {
    /// The Engram row ids of every module.
    engram_ids: Vec<Vec<usize>>,
    /// The rows each index source selected for this token.
    topk_of: Vec<Option<Vec<usize>>>,
    /// The candidate groups of the candidate source layer.
    cand_sel: Option<Vec<usize>>,
}

/// One row's attention projections (see `Deepseek41::project`).
struct AttnProj {
    /// The normed latent query.
    qr: Vec<f32>,
    /// `wq_b . qr`, not yet rotated.
    q: Vec<f32>,
    /// `wkv . x`, not yet normed or rotated.
    kv_raw: Vec<f32>,
    /// The compressor's value and score rows (kv source layers).
    pool: Option<(Vec<f32>, Vec<f32>)>,
    /// The index query, not yet rotated (index source layers; empty otherwise).
    iq: Vec<f32>,
    /// The index weights, not yet scaled (index source layers; empty otherwise).
    w: Vec<f32>,
}

/// The routing probe: called with `(layer, selected experts, their weights)`.
pub type RouteProbe<'a> = dyn FnMut(usize, &[usize], &[f32]) + 'a;

/// A loaded `deepseek41` model borrowing the GGUF mapping.
pub struct Deepseek41<'a> {
    /// Hyperparameters.
    pub hp: Deepseek41Hparams,
    tok_embd: Matrix<'a>,
    output_norm: Vec<f32>,
    output: Matrix<'a>,
    /// The Engram table: `[rows][head_dim]`, read row by row.
    engram_table: Option<Matrix<'a>>,
    layers: Vec<Layer<'a>>,
    rope_scaling: RopeScaling,
    /// Rows per block of a chunked prefill (default 256; results do not depend on it).
    prefill_rows: usize,
}

/// An integer array key as `u64`s (any integer element type).
fn int_array(set: &GgufSet, key: &str) -> Result<Option<Vec<u64>>, ModelError> {
    let Some(v) = set.get(key) else {
        return Ok(None);
    };
    let Value::Array(a) = v else {
        return Err(ModelError::Key(key.to_owned()));
    };
    a.iter()
        .map(|v| match v {
            Value::U8(x) => Ok(u64::from(*x)),
            Value::U16(x) => Ok(u64::from(*x)),
            Value::U32(x) => Ok(u64::from(*x)),
            Value::U64(x) => Ok(*x),
            Value::I8(x) if *x >= 0 => Ok(*x as u64),
            Value::I16(x) if *x >= 0 => Ok(*x as u64),
            Value::I32(x) if *x >= 0 => Ok(*x as u64),
            _ => Err(ModelError::Key(key.to_owned())),
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// A signed integer array key (the token map has `-1` entries).
fn signed_array(set: &GgufSet, key: &str) -> Result<Vec<i64>, ModelError> {
    let Some(Value::Array(a)) = set.get(key) else {
        return Err(ModelError::Key(key.to_owned()));
    };
    a.iter()
        .map(|v| match v {
            Value::U8(x) => Ok(i64::from(*x)),
            Value::I8(x) => Ok(i64::from(*x)),
            Value::U16(x) => Ok(i64::from(*x)),
            Value::I16(x) => Ok(i64::from(*x)),
            Value::U32(x) => Ok(i64::from(*x)),
            Value::I32(x) => Ok(i64::from(*x)),
            Value::U64(x) => i64::try_from(*x).map_err(|_| ModelError::Key(key.to_owned())),
            _ => Err(ModelError::Key(key.to_owned())),
        })
        .collect()
}

/// Tensors that change the arithmetic and that this engine does not implement. Their presence is an error.
fn reject_unsupported_tensors(set: &GgufSet, n_layer: usize) -> Result<(), ModelError> {
    for il in 0..n_layer {
        for s in [
            "ffn_gate_up_exps.weight",
            "ffn_gate_tid2eid.weight",
            "ffn_gate_inp.bias",
            "ffn_gate_exps.bias",
            "ffn_up_exps.bias",
            "ffn_down_exps.bias",
            "rope_freqs.weight",
            "attn_output.scale",
            "ffn_gate_exps.scale",
            "ffn_up_exps.scale",
            "ffn_down_exps.scale",
            "attn_compressor_ape.weight",
        ] {
            let name = format!("blk.{il}.{s}");
            if set.tensor_info(&name).is_some() {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name}: hash routing, fused gate/up, biases, RoPE factors, scales and position embeddings are not \
                     part of the deepseek41 graph in this engine"
                )));
            }
        }
    }
    if set
        .tensor_info(&format!("blk.{n_layer}.nextn.eh_proj.weight"))
        .is_some()
    {
        return Err(ModelError::Unsupported(
            "this file carries a next-token-prediction (MTP) block; deepseek41 has no MTP graph"
                .into(),
        ));
    }
    Ok(())
}

fn hc_tensors<'a>(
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

/// Reads a float or integer-valued array of per-layer numbers as `i32`s (`kv_source_layers` and friends hold layer indexes).
fn layer_list(set: &GgufSet, key: &str) -> Result<Vec<usize>, ModelError> {
    Ok(int_array(set, key)?
        .ok_or_else(|| ModelError::Key(key.to_owned()))?
        .into_iter()
        .map(|v| v as usize)
        .collect())
}

impl<'a> Deepseek41<'a> {
    /// Binds the model's hyperparameters and tensors from `set` (S17i-R001, R002, R003).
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
        let n_layer = key_u(set, &p("block_count"))?;
        check_layer_count(n_layer)?;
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
        if opt_u(set, &p("hash_layer_count"))?.unwrap_or(0) != 0 {
            return Err(ModelError::Unsupported(
                "hash_layer_count > 0: deepseek41 has no hash-routed layers in the reference graph"
                    .into(),
            ));
        }
        let gating = key_u(set, &p("expert_gating_func"))?;
        if gating != 4 {
            return Err(ModelError::Unsupported(format!(
                "{} = {gating}: only sqrt-softplus gating (4) is implemented",
                p("expert_gating_func")
            )));
        }
        let ratios_all = int_array(set, &p("attention.compress_ratios"))?
            .ok_or_else(|| ModelError::Key(p("attention.compress_ratios")))?;
        if ratios_all.len() < n_layer {
            return Err(ModelError::Hparam(
                "attention.compress_ratios is shorter than block_count".into(),
            ));
        }
        let ratios: Vec<usize> = ratios_all[..n_layer].iter().map(|&r| r as usize).collect();
        // which layer each compressed layer reads rows and a selection from (llama_model_deepseek41::load_arch_hparams)
        let kv_list = layer_list(set, &p("attention.kv_source_layers"))?;
        let idx_list = layer_list(set, &p("attention.indexer.source_layers"))?;
        if kv_list.iter().chain(&idx_list).any(|&l| l >= n_layer) {
            return Err(ModelError::Hparam(
                "a kv or index source layer is out of range".into(),
            ));
        }
        let (mut kv_src, mut topk_src) = (vec![-1i32; n_layer], vec![-1i32; n_layer]);
        let (mut last_kv, mut last_idx) = (-1i32, -1i32);
        for il in 0..n_layer {
            let (is_kv, is_idx) = (kv_list.contains(&il), idx_list.contains(&il));
            if (is_kv || is_idx) && ratios[il] == 0 {
                return Err(ModelError::Hparam(format!(
                    "source layer {il} has compress ratio 0"
                )));
            }
            if is_kv {
                last_kv = il as i32;
            }
            if is_idx {
                last_idx = il as i32;
            }
            if ratios[il] == 0 {
                continue;
            }
            if ratios[il] > 2
                || last_kv < 0
                || last_idx < last_kv
                || ratios[last_kv as usize] != ratios[il]
                || ratios[last_idx as usize] != ratios[il]
            {
                return Err(ModelError::Hparam(format!(
                    "layer {il}: ratio {} without a matching kv and index source",
                    ratios[il]
                )));
            }
            kv_src[il] = last_kv;
            topk_src[il] = last_idx;
        }
        let cand = match opt_u(set, &p("attention.indexer.candidate_source_layer"))? {
            Some(src) => {
                let c = Candidates {
                    src,
                    top_k_blocks: key_u(set, &p("attention.indexer.candidate_top_k_blocks"))?,
                    block_size: key_u(set, &p("attention.indexer.candidate_block_size"))?,
                };
                if c.src >= n_layer || topk_src[c.src] != c.src as i32 {
                    return Err(ModelError::Hparam(
                        "candidate_source_layer must be an index source layer".into(),
                    ));
                }
                for il in c.src + 1..n_layer {
                    if topk_src[il] == il as i32 && ratios[il] != ratios[c.src] {
                        return Err(ModelError::Hparam(
                            "candidate consumers must share the source's compress ratio".into(),
                        ));
                    }
                }
                Some(c)
            }
            None => None,
        };
        let engram = match int_array(set, &p("ple.layers"))? {
            Some(layers) if !layers.is_empty() => {
                let n_gram = key_u(set, &p("ple.ngram_size"))?;
                let heads = key_u(set, &p("ple.heads_per_ngram"))?;
                let head_dim_e = key_u(set, &p("embedding_length_per_layer_input"))?;
                let mult = int_array(set, &p("ple.layer_multipliers"))?
                    .ok_or_else(|| ModelError::Key(p("ple.layer_multipliers")))?;
                let offsets = int_array(set, &p("ple.head_offsets"))?
                    .ok_or_else(|| ModelError::Key(p("ple.head_offsets")))?;
                let primes = int_array(set, &p("ple.head_vocab_sizes"))?
                    .ok_or_else(|| ModelError::Key(p("ple.head_vocab_sizes")))?;
                let pad_id = key_u(set, &p("engram.pad_token_id"))?;
                let token_map = signed_array(set, &p("engram.token_map"))?;
                let n_e = layers.len();
                let cols = if n_gram >= 2 {
                    dim_mul(
                        "(ple.ngram_size - 1) * ple.heads_per_ngram",
                        n_gram - 1,
                        heads,
                    )?
                } else {
                    0
                };
                let mult_len = n_e.checked_mul(n_gram).filter(|&n| n == mult.len());
                let head_len = n_e
                    .checked_mul(cols)
                    .filter(|&n| n == primes.len() && n == offsets.len());
                if cols == 0
                    || head_dim_e == 0
                    || mult_len.is_none()
                    || head_len.is_none()
                    || mult.len() > 8
                    || primes.len() > 64
                    || pad_id >= token_map.len()
                {
                    return Err(ModelError::Hparam("engram metadata is inconsistent".into()));
                }
                let layers: Vec<usize> = layers.into_iter().map(|l| l as usize).collect();
                if layers
                    .iter()
                    .enumerate()
                    .any(|(i, &l)| l >= n_layer || (i > 0 && l <= layers[i - 1]))
                {
                    return Err(ModelError::Hparam(
                        "engram layers are out of range or out of order".into(),
                    ));
                }
                for (&pr, &of) in primes.iter().zip(&offsets) {
                    if pr < 2 || of.checked_add(pr).is_none_or(|end| end > i32::MAX as u64) {
                        return Err(ModelError::Hparam(
                            "an engram head's bucket range is out of range".into(),
                        ));
                    }
                }
                let pad = token_map[pad_id];
                Some(EngramHparams {
                    layers,
                    n_gram,
                    heads_per_ngram: heads,
                    head_dim: head_dim_e,
                    mult,
                    offsets,
                    primes,
                    pad,
                    token_map,
                })
            }
            _ => None,
        };
        let clamp_exp = per_layer_f32(set, &p("swiglu_clamp_exp"), n_layer, true)?
            .ok_or_else(|| ModelError::Key(p("swiglu_clamp_exp")))?;
        let clamp_sh = per_layer_f32(set, &p("swiglu_clamp_shexp"), n_layer, false)?
            .unwrap_or_else(|| clamp_exp.clone());
        let weights_norm = match set.get(&p("expert_weights_norm")) {
            Some(Value::Bool(b)) => *b,
            _ => return Err(ModelError::Key(p("expert_weights_norm"))),
        };
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let rope_base = key_f(set, &p("rope.freq_base"))?;
        let hp = Deepseek41Hparams {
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
            idx_heads: key_u(set, &p("attention.indexer.head_count"))?,
            idx_dim: key_u(set, &p("attention.indexer.key_length"))?,
            top_k: key_u(set, &p("attention.indexer.top_k"))?,
            ratios,
            kv_src,
            topk_src,
            cand,
            engram,
            compress_rope_base: key_f(set, &p("attention.compress_rope_freq_base"))?,
            rope_base,
            hc_mult: key_u(set, &p("hyper_connection.count"))?,
            hc_sinkhorn_iters: key_u(set, &p("hyper_connection.sinkhorn_iterations"))?,
            hc_eps: key_f(set, &p("hyper_connection.epsilon"))?,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
        };
        hp.validate()?;
        reject_unsupported_tensors(set, hp.n_layer)?;
        let rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;

        let (e, nh, d) = (hp.n_embd, hp.n_head, hp.head_dim);
        let hc = hp.hc_mult;
        let (hc_dim, mix) = (hc * e, (2 + hc) * hc);
        let (og, ol) = (hp.o_groups, hp.o_lora);
        let o_group_dim = nh / og * d;
        let (ne, nff) = (hp.n_expert, hp.n_ff_exp);
        let shared = nff * hp.n_expert_shared;
        let eng = hp.engram.as_ref();
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let ratio = hp.ratios[il];
            let source = if hp.kv_src[il] == il as i32 {
                Some(Source {
                    wkv: matrix(set, &t("attn_compressor_kv.weight"), e, d)?,
                    wgate: if ratio > 1 {
                        Some(matrix(set, &t("attn_compressor_gate.weight"), e, d)?)
                    } else {
                        None
                    },
                    norm: f32_tensor(set, &t("attn_compressor_norm.weight"), d)?,
                    idx_k: matrix(set, &t("indexer.attn_k.weight"), d, hp.idx_dim)?,
                    idx_k_norm: f32_tensor(set, &t("indexer.k_norm.weight"), hp.idx_dim)?,
                })
            } else {
                None
            };
            let scorer = if hp.topk_src[il] == il as i32 {
                Some(Scorer {
                    q_b: matrix(
                        set,
                        &t("indexer.attn_q_b.weight"),
                        hp.q_lora,
                        hp.idx_heads * hp.idx_dim,
                    )?,
                    proj: matrix(set, &t("indexer.proj.weight"), e, hp.idx_heads)?,
                })
            } else {
                None
            };
            let engram = match eng {
                Some(g) if g.layers.contains(&il) => {
                    let gate_name = t("engram_gate.weight");
                    let gm = matrix(set, &gate_name, e, hc)?;
                    let mut gate = vec![0f32; hc * e];
                    for h in 0..hc {
                        gm.row_into(h, &mut gate[h * e..(h + 1) * e]);
                    }
                    Some(EngramLayer {
                        kv: matrix(
                            set,
                            &t("engram_kv.weight"),
                            g.cols() * g.head_dim,
                            e * (hc + 1),
                        )?,
                        gate,
                    })
                }
                _ => None,
            };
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
                source,
                scorer,
                engram,
                router: matrix(set, &t("ffn_gate_inp.weight"), e, ne)?,
                select_bias: f32_tensor(set, &t("exp_probs_b.bias"), ne)?,
                ffn_norm: f32_tensor(set, &t("ffn_norm.weight"), e)?,
                gate: experts(set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                up: experts(set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                down: experts(set, &t("ffn_down_exps.weight"), nff, e, ne)?,
                sh_gate: matrix(set, &t("ffn_gate_shexp.weight"), e, shared)?,
                sh_up: matrix(set, &t("ffn_up_shexp.weight"), e, shared)?,
                sh_down: matrix(set, &t("ffn_down_shexp.weight"), shared, e)?,
            });
        }
        let engram_table = match eng {
            Some(g) => {
                let name = "per_layer_token_embd.weight";
                let info = set
                    .tensor_info(name)
                    .ok_or_else(|| ModelError::Tensor(name.into()))?;
                let need = g
                    .offsets
                    .iter()
                    .zip(&g.primes)
                    .map(|(o, p)| o + p)
                    .max()
                    .unwrap_or(0);
                let rows = info.dims.get(1).copied().unwrap_or(0);
                if info.dims.first() != Some(&(g.head_dim as u64)) || rows < need {
                    return Err(ModelError::Shape {
                        name: name.into(),
                        expected: vec![g.head_dim as u64, need],
                        found: info.dims.clone(),
                    });
                }
                Some(matrix(set, name, g.head_dim, rows as usize)?)
            }
            None => None,
        };
        let tok_embd = matrix(set, "token_embd.weight", e, hp.n_vocab)?;
        let output = matrix(set, "output.weight", e, hp.n_vocab)?;
        Ok(Self {
            output_norm: f32_tensor(set, "output_norm.weight", e)?,
            hp,
            tok_embd,
            output,
            engram_table,
            layers,
            rope_scaling,
            prefill_rows: 256,
        })
    }

    /// The widths of layer `il`'s state (what a session file needs, S17i-R012).
    #[must_use]
    pub fn layer_shape(&self, il: usize) -> Dsv41Shape {
        let hp = &self.hp;
        let source = hp.kv_src[il] == il as i32;
        Dsv41Shape {
            raw: hp.head_dim,
            ratio: hp.ratios[il].max(1),
            source,
            row: if source { hp.head_dim + hp.idx_dim } else { 0 },
            hist: match (&hp.engram, il) {
                (Some(g), 0) => g.n_gram - 1,
                _ => 0,
            },
        }
    }

    /// Sets the rows per block of a chunked prefill (at least 1). Every result is bit-identical whatever the value; larger
    /// blocks read each weight once for more rows (a file that does not fit in memory is limited by that read).
    pub fn set_prefill_rows(&mut self, rows: usize) {
        self.prefill_rows = rows.max(1);
    }

    /// The rope scaling the file carries (spec S20), before any flag/config override.
    #[must_use]
    pub fn rope_scaling(&self) -> RopeScaling {
        self.rope_scaling
    }

    /// Replaces the file's rope scaling with the configuration resolved from the flags and the config file. Must be called
    /// before any token is run: the state stores keys after rotation.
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

    /// A fresh sequence state (keys are f32 whatever the caller asks).
    #[must_use]
    pub fn new_state_with(&self, _kv: crate::attention::KvFormat) -> SeqState {
        SeqState {
            pos: 0,
            layers: (0..self.hp.n_layer)
                .map(|_| LayerState::Dsv41(Dsv41Layer::default()))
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

    /// Rotates the trailing `rope` elements of `x` (a head or an indexer head) by `pos` (`invert`: the inverse rotation).
    fn rope_tail(&self, x: &mut [f32], pos: u32, sc: &RopeScaling, invert: bool) {
        rotate_rope_tail(self.hp.rope, x, pos, sc, invert);
    }

    /// One hyper-connection's `pre`, `post` and `comb` from the streams.
    fn mixes(&self, x: &[f32], hc: &Hc<'_>) -> Mix {
        let n = self.hp.hc_mult;
        let eps = self.hp.hc_eps;
        let mut flat = vec![0f32; x.len()];
        rms_norm(x, self.hp.eps, &mut flat);
        let mut mixes = vec![0f32; (2 + n) * n];
        hc.fn_.matvec(&flat, &mut mixes);
        let pre = (0..n)
            .map(|i| sigmoid(mixes[i] * hc.scale[0] + hc.base[i]) + eps)
            .collect();
        let post = (0..n)
            .map(|i| 2.0 * sigmoid(mixes[n + i] * hc.scale[1] + hc.base[n + i]))
            .collect();
        // comb[dst + n * src]
        let mut comb: Vec<f32> = (0..n * n)
            .map(|k| mixes[2 * n + k] * hc.scale[2] + hc.base[2 * n + k])
            .collect();
        self.sinkhorn(&mut comb);
        Mix { pre, post, comb }
    }

    /// The streams weighted by `pre` into one `n_embd` vector.
    fn collapse(&self, x: &[f32], pre: &[f32]) -> Vec<f32> {
        let e = self.hp.n_embd;
        let mut cur = vec![0f32; e];
        for (h, &w) in pre.iter().enumerate() {
            let xh = &x[h * e..(h + 1) * e];
            for (c, &v) in cur.iter_mut().zip(xh) {
                *c = if h == 0 { v * w } else { *c + v * w };
            }
        }
        cur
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

    /// The Engram row ids of module `m` for the token `token` whose previous tokens are `prev` (oldest first, at most
    /// `n_gram - 1`; fewer than that at the start of a sequence): `llama_model_deepseek41::engram_hash`.
    #[allow(
        clippy::expect_used,
        reason = "only called for models whose hyperparameters carry an Engram block (checked at load) (ADR 0040)"
    )]
    fn engram_ids(&self, m: usize, token: u32, prev: &[u32]) -> Vec<usize> {
        let g = self.hp.engram.as_ref().expect("engram layers exist");
        let (n_gram, n_head, cols) = (g.n_gram, g.heads_per_ngram, g.cols());
        let mult = &g.mult[m * n_gram..(m + 1) * n_gram];
        let primes = &g.primes[m * cols..(m + 1) * cols];
        let offs = &g.offsets[m * cols..(m + 1) * cols];
        let cid = |t: u32| g.token_map.get(t as usize).copied().filter(|&c| c >= 0);
        // shift 0 is the token itself; once a shift is blocked (sequence start or an unmapped token) every longer one is too
        let mut blocked = false;
        let mut toks = vec![0u64; n_gram];
        for (s, slot) in toks.iter_mut().enumerate() {
            let c = if s == 0 {
                cid(token)
            } else if prev.len() >= s {
                cid(prev[prev.len() - s])
            } else {
                None
            };
            blocked = blocked || c.is_none();
            *slot = if blocked {
                g.pad as u64
            } else {
                c.unwrap_or(0) as u64
            };
        }
        let mut ids = vec![0usize; cols];
        let mut rolling = toks[0].wrapping_mul(mult[0]);
        for o in 1..n_gram {
            rolling ^= toks[o].wrapping_mul(mult[o]);
            for h in 0..n_head {
                let col = (o - 1) * n_head + h;
                ids[col] = (rolling % primes[col] + offs[col]) as usize;
            }
        }
        ids
    }

    /// Adds layer `il`'s n-gram embedding to the streams `x`.
    #[allow(
        clippy::expect_used,
        reason = "only called for Engram layers of a model that loaded its Engram table (checked at load) (ADR 0040)"
    )]
    fn engram(&self, il: usize, x: &mut [f32], ids: &[usize]) {
        let (e, hc) = (self.hp.n_embd, self.hp.hc_mult);
        let g = self.hp.engram.as_ref().expect("engram layers exist");
        let layer = self.layers[il].engram.as_ref().expect("an engram layer");
        let table = self.engram_table.as_ref().expect("engram table");
        let mut rows = vec![0f32; ids.len() * g.head_dim];
        for (c, &id) in ids.iter().enumerate() {
            table.row_into(id, &mut rows[c * g.head_dim..(c + 1) * g.head_dim]);
        }
        let mut kv = vec![0f32; e * (hc + 1)];
        layer.kv.matvec(&rows, &mut kv);
        let (key, value) = kv.split_at(hc * e);
        let mut xn = vec![0f32; e];
        let mut kn = vec![0f32; e];
        for h in 0..hc {
            let xh = &mut x[h * e..(h + 1) * e];
            rms_norm(xh, self.hp.eps, &mut xn);
            rms_norm(&key[h * e..(h + 1) * e], self.hp.eps, &mut kn);
            let sum: f32 = (0..e).map(|i| xn[i] * kn[i] * layer.gate[h * e + i]).sum();
            let d = sum * (1.0 / (e as f32).sqrt());
            let mag = d.abs().max(1e-6).sqrt();
            let signed = if d.is_sign_negative() && d != 0.0 {
                -mag
            } else {
                mag
            };
            let gate = sigmoid(signed);
            for (xv, &v) in xh.iter_mut().zip(value) {
                *xv += v * gate;
            }
        }
    }

    /// Pools the block just completed on a kv source layer into its row `[key | index key]`.
    fn close_block(
        &self,
        src: &Source<'_>,
        ls: &mut Dsv41Layer,
        pos: u32,
        ratio: usize,
        sc: &RopeScaling,
    ) {
        let d = self.hp.head_dim;
        let mut latent = vec![0f32; d];
        for (c, o) in latent.iter_mut().enumerate() {
            let mut w: Vec<f32> = ls.pend_score.iter().map(|s| s[c]).collect();
            softmax(&mut w);
            *o = ls.pend_kv.iter().zip(&w).map(|(k, &p)| k[c] * p).sum();
        }
        let mut normed = vec![0f32; d];
        rms_norm_weighted(&latent, &src.norm, self.hp.eps, &mut normed);
        // the index key comes from the latent before its rotation
        let mut ik_raw = vec![0f32; self.hp.idx_dim];
        src.idx_k.matvec(&normed, &mut ik_raw);
        let mut ik = vec![0f32; self.hp.idx_dim];
        rms_norm_weighted(&ik_raw, &src.idx_k_norm, self.hp.eps, &mut ik);
        let start = pos + 1 - ratio as u32;
        self.rope_tail(&mut ik, start, sc, false);
        self.rope_tail(&mut normed, start, sc, false);
        normed.extend_from_slice(&ik);
        ls.rows.push(normed);
        ls.pend_kv.clear();
        ls.pend_score.clear();
    }

    /// The compressed rows layer `il` may read for the token at `pos`: positions in the rows of its kv source, ascending, as
    /// chosen by the layer's index source (`sel`), or all visible ones.
    /// The matrix products of layer `il`'s attention for one normed row `cur`: the latent query, the query, the key/value row,
    /// the compressor's pooling row (kv sources), the index query and the index weights (index sources).
    fn project(&self, il: usize, cur: &[f32]) -> AttnProj {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (nh, d) = (hp.n_head, hp.head_dim);
        let mut a = vec![0f32; hp.q_lora];
        layer.wq_a.matvec(cur, &mut a);
        let mut qr = vec![0f32; hp.q_lora];
        rms_norm_weighted(&a, &layer.q_a_norm, hp.eps, &mut qr);
        let mut q = vec![0f32; nh * d];
        layer.wq_b.matvec(&qr, &mut q);
        let mut kv_raw = vec![0f32; d];
        layer.wkv.matvec(cur, &mut kv_raw);
        let pool = layer.source.as_ref().map(|src| {
            let mut v = vec![0f32; d];
            src.wkv.matvec(cur, &mut v);
            let s = match &src.wgate {
                Some(g) => {
                    let mut s = vec![0f32; d];
                    g.matvec(cur, &mut s);
                    s
                }
                None => vec![0f32; d],
            };
            (v, s)
        });
        let (mut iq, mut w) = (Vec::new(), Vec::new());
        if let Some(sc_l) = &layer.scorer {
            iq = vec![0f32; hp.idx_heads * hp.idx_dim];
            sc_l.q_b.matvec(&qr, &mut iq);
            w = vec![0f32; hp.idx_heads];
            sc_l.proj.matvec(cur, &mut w);
        }
        AttnProj {
            qr,
            q,
            kv_raw,
            pool,
            iq,
            w,
        }
    }

    /// [`Self::project`] for `t` normed rows at once (`matmul`: each weight row is read once for all the rows); row `i` of the
    /// result is bit-identical to `project` on that row alone.
    fn project_chunk(&self, il: usize, cur: &[f32], t: usize) -> Vec<AttnProj> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (nh, d, e) = (hp.n_head, hp.head_dim, hp.n_embd);
        debug_assert_eq!(cur.len(), t * e);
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
        let pool = layer.source.as_ref().map(|src| {
            let mut v = vec![0f32; t * d];
            src.wkv.matmul(cur, t, &mut v);
            let s = match &src.wgate {
                Some(g) => {
                    let mut s = vec![0f32; t * d];
                    g.matmul(cur, t, &mut s);
                    s
                }
                None => vec![0f32; t * d],
            };
            (v, s)
        });
        let (mut iq, mut w) = (Vec::new(), Vec::new());
        if let Some(sc_l) = &layer.scorer {
            iq = vec![0f32; t * hp.idx_heads * hp.idx_dim];
            sc_l.q_b.matmul(&qr, t, &mut iq);
            w = vec![0f32; t * hp.idx_heads];
            sc_l.proj.matmul(cur, t, &mut w);
        }
        (0..t)
            .map(|i| AttnProj {
                qr: qr[i * hp.q_lora..(i + 1) * hp.q_lora].to_vec(),
                q: q[i * nh * d..(i + 1) * nh * d].to_vec(),
                kv_raw: kv_raw[i * d..(i + 1) * d].to_vec(),
                pool: pool.as_ref().map(|(v, s)| {
                    (
                        v[i * d..(i + 1) * d].to_vec(),
                        s[i * d..(i + 1) * d].to_vec(),
                    )
                }),
                iq: if iq.is_empty() {
                    Vec::new()
                } else {
                    let n = hp.idx_heads * hp.idx_dim;
                    iq[i * n..(i + 1) * n].to_vec()
                },
                w: if w.is_empty() {
                    Vec::new()
                } else {
                    w[i * hp.idx_heads..(i + 1) * hp.idx_heads].to_vec()
                },
            })
            .collect()
    }

    /// The output projection of layer `il`'s attention values `att` (`wo_a` per group, then `wo_b`).
    fn out_proj(
        &self,
        il: usize,
        att: &[f32],
        trace: &mut dyn FnMut(&str, usize, &[f32]),
    ) -> Vec<f32> {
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
        trace("attn_wo_a", il, &oa);
        let mut out = vec![0f32; hp.n_embd];
        layer.wo_b.matvec(&oa, &mut out);
        out
    }

    /// [`Self::out_proj`] for `t` rows of attention values (`matmul`); row `i` is bit-identical to `out_proj` on that row.
    fn out_proj_chunk(&self, il: usize, att: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (og, ol) = (hp.o_groups, hp.o_lora);
        let row = hp.n_head * hp.head_dim;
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
            layer.wo_a.get(g).matmul(&gather, t, &mut part);
            for i in 0..t {
                oa[i * og * ol + g * ol..i * og * ol + (g + 1) * ol]
                    .copy_from_slice(&part[i * ol..(i + 1) * ol]);
            }
        }
        let mut out = vec![0f32; t * hp.n_embd];
        layer.wo_b.matmul(&oa, t, &mut out);
        out
    }

    /// The attention of layer `il` for one token from its projections: updates the layer's state (window, pooling, blocks),
    /// scores and selects rows, attends, and returns the values after the inverse rotation (before the output projection).
    #[allow(clippy::too_many_arguments)]
    fn attend_core(
        &self,
        il: usize,
        ls: &mut Dsv41Layer,
        src_rows: Option<&[Vec<f32>]>,
        pj: AttnProj,
        pos: u32,
        topk_of: &mut [Option<Vec<usize>>],
        cand_sel: &mut Option<Vec<usize>>,
        trace: &mut dyn FnMut(&str, usize, &[f32]),
    ) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (nh, d) = (hp.n_head, hp.head_dim);
        let sc = self.layer_rope(il);
        let ratio = hp.ratios[il];
        let AttnProj {
            qr: _,
            mut q,
            kv_raw,
            pool,
            mut iq,
            mut w,
        } = pj;
        // V4.1 has no per-head query norm
        for h in 0..nh {
            self.rope_tail(&mut q[h * d..(h + 1) * d], pos, &sc, false);
        }
        trace("q", il, &q);
        let mut kv = vec![0f32; d];
        rms_norm_weighted(&kv_raw, &layer.kv_norm, hp.eps, &mut kv);
        self.rope_tail(&mut kv, pos, &sc, false);
        trace("kv", il, &kv);
        ls.raw.push_back(kv);
        while ls.raw.len() > hp.n_swa {
            ls.raw.pop_front();
        }
        // a kv source layer pools this position into its block
        if let (Some(src), Some((v, s))) = (&layer.source, pool) {
            ls.pend_kv.push(v);
            ls.pend_score.push(s);
            if (pos as usize + 1).is_multiple_of(ratio) {
                self.close_block(src, ls, pos, ratio, &sc);
            }
        }
        let rows_all: &[Vec<f32>] = match src_rows {
            Some(r) => r,
            None => &ls.rows,
        };
        let n_visible = (pos as usize + 1).checked_div(ratio).unwrap_or(0);
        // which of the visible rows this layer reads
        let chosen: Vec<usize> = if ratio == 0 {
            Vec::new()
        } else {
            if layer.scorer.is_some() {
                for h in 0..hp.idx_heads {
                    self.rope_tail(
                        &mut iq[h * hp.idx_dim..(h + 1) * hp.idx_dim],
                        pos,
                        &sc,
                        false,
                    );
                }
                let wscale = 1.0 / ((hp.idx_dim * hp.idx_heads) as f32).sqrt();
                w.iter_mut().for_each(|v| *v *= wscale);
                let mut scores: Vec<f32> = rows_all[..n_visible]
                    .iter()
                    .map(|row| {
                        let k = &row[d..];
                        let mut sum = 0f32;
                        for (h, &wt) in w.iter().enumerate() {
                            sum += dot(&iq[h * hp.idx_dim..(h + 1) * hp.idx_dim], k).max(0.0) * wt;
                        }
                        sum
                    })
                    .collect();
                if let Some(c) = hp.cand {
                    if c.src == il {
                        // level one: keep the groups holding the best rows, and always the group of the newest visible row
                        *cand_sel = if n_visible > 0 {
                            let n_blk = n_visible.div_ceil(c.block_size);
                            let mut bmax: Vec<f32> = (0..n_blk)
                                .map(|b| {
                                    scores
                                        [b * c.block_size..((b + 1) * c.block_size).min(n_visible)]
                                        .iter()
                                        .copied()
                                        .fold(f32::NEG_INFINITY, f32::max)
                                })
                                .collect();
                            bmax[(n_visible - 1) / c.block_size] += 1e30;
                            let k = c.top_k_blocks.min(n_blk);
                            Some(crate::deepseek2::partial_sort_top_k(&bmax, k))
                        } else {
                            None
                        };
                    } else if c.src < il
                        && let Some(sel) = cand_sel.as_ref()
                    {
                        // level two: only the rows inside the kept groups compete
                        for (j, s) in scores.iter_mut().enumerate() {
                            if !sel.contains(&(j / c.block_size)) {
                                *s = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
                let best = if n_visible > hp.top_k {
                    let mut best = crate::deepseek2::partial_sort_top_k(&scores, hp.top_k);
                    best.sort_unstable();
                    best
                } else {
                    (0..n_visible).collect()
                };
                topk_of[il] = Some(best);
            }
            let from = hp.topk_src[il] as usize;
            topk_of[from].clone().unwrap_or_default()
        };
        let rows: Vec<&[f32]> = ls
            .raw
            .iter()
            .map(Vec::as_slice)
            .chain(chosen.iter().map(|&b| &rows_all[b][..d]))
            .collect();
        let scale = 1.0 / (d as f32).sqrt();
        let mut att = vec![0f32; nh * d];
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
        trace("attn_derope", il, &att);
        att
    }

    /// The attention of layer `il` for one normed row `cur` at `pos`: [`Self::project`], [`Self::attend_core`] and
    /// [`Self::out_proj`].
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        il: usize,
        ls: &mut Dsv41Layer,
        src_rows: Option<&[Vec<f32>]>,
        cur: &[f32],
        pos: u32,
        topk_of: &mut [Option<Vec<usize>>],
        cand_sel: &mut Option<Vec<usize>>,
        trace: &mut dyn FnMut(&str, usize, &[f32]),
    ) -> Vec<f32> {
        let pj = self.project(il, cur);
        trace("qr_norm", il, &pj.qr);
        let att = self.attend_core(il, ls, src_rows, pj, pos, topk_of, cand_sel, trace);
        self.out_proj(il, &att, trace)
    }

    /// The expert selection for one token: the experts and their weights.
    fn route(&self, il: usize, x: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let mut logits = vec![0f32; hp.n_expert];
        layer.router.matvec(x, &mut logits);
        self.route_from_logits(il, &logits)
    }

    /// The selection and weights from a token's router logits.
    fn route_from_logits(&self, il: usize, logits: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let probs: Vec<f32> = logits.iter().map(|&l| softplus(l).sqrt()).collect();
        let sel_scores: Vec<f32> = probs
            .iter()
            .zip(&layer.select_bias)
            .map(|(p, b)| p + b)
            .collect();
        let sel = top_k(&sel_scores, hp.n_expert_used);
        let mut weights: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
        // the reference normalises only when it routes to more than one expert
        if hp.expert_weights_norm && hp.n_expert_used > 1 {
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
    fn ffn(
        &self,
        il: usize,
        x: &[f32],
        on_route: &mut RouteProbe<'_>,
        trace: &mut dyn FnMut(&str, usize, &[f32]),
    ) -> Vec<f32> {
        let layer = &self.layers[il];
        trace("ffn_norm", il, x);
        let (sel, weights) = self.route(il, x);
        trace("ffn_moe_weights", il, &weights);
        on_route(il, &sel, &weights);
        let limit = self.hp.swiglu_clamp_exp[il];
        let runs: Vec<Vec<f32>> = sel
            .par_iter()
            .map(|&ex| {
                crate::deepseek4::swiglu_clamped(
                    &layer.gate.get(ex),
                    &layer.up.get(ex),
                    &layer.down.get(ex),
                    x,
                    limit,
                    true,
                )
            })
            .collect();
        let mut out = vec![0f32; self.hp.n_embd];
        for (slot, run) in runs.iter().enumerate() {
            for (o, &t) in out.iter_mut().zip(run) {
                if slot == 0 {
                    *o = t * weights[slot];
                } else {
                    *o += t * weights[slot];
                }
            }
        }
        trace("ffn_moe_out", il, &out);
        let shared = crate::deepseek4::swiglu_clamped(
            &layer.sh_gate,
            &layer.sh_up,
            &layer.sh_down,
            x,
            self.hp.swiglu_clamp_shexp[il],
            false,
        );
        trace("ffn_shexp", il, &shared);
        out.iter().zip(&shared).map(|(a, b)| a + b).collect()
    }

    /// Layer `il`'s attention output for the first token of a sequence (`pos` 0, empty state) on a given normed input (the
    /// real-file isolation test of `tests/moe_real_oracle.rs`).
    #[doc(hidden)]
    #[must_use]
    pub fn attention_isolated(
        &self,
        il: usize,
        cur: &[f32],
        trace: &mut dyn FnMut(&str, usize, &[f32]),
    ) -> Vec<f32> {
        let mut ls = Dsv41Layer::default();
        let mut topk_of = vec![None; self.hp.n_layer];
        let mut cand = None;
        self.attention(il, &mut ls, None, cur, 0, &mut topk_of, &mut cand, trace)
    }

    /// Layer `il`'s routed and shared FFN outputs and the routing on a given normed input (the real-file isolation test of
    /// `tests/moe_real_oracle.rs`: it feeds llama.cpp's own `ffn_norm` and compares what comes out).
    #[doc(hidden)]
    #[must_use]
    pub fn ffn_isolated(&self, il: usize, x: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<usize>, Vec<f32>) {
        let mut parts: Vec<(String, Vec<f32>)> = Vec::new();
        let (sel, weights) = self.route(il, x);
        let _ = self.ffn(il, x, &mut |_, _, _| {}, &mut |n, _, v| {
            parts.push((n.to_owned(), v.to_vec()));
        });
        let get = |n: &str| {
            parts
                .iter()
                .find(|(k, _)| k == n)
                .map(|(_, v)| v.clone())
                .unwrap_or_default()
        };
        (get("ffn_moe_out"), get("ffn_shexp"), sel, weights)
    }

    /// [`Self::ffn`] for `t` normed rows: the router, every expert matrix and the shared expert run once for the chunk
    /// (`matmul`); the selection, the weights and the slot-order sum are per row. Row `i` is bit-identical to `ffn` on that row.
    fn ffn_chunk(&self, il: usize, xs: &[f32], t: usize) -> Vec<f32> {
        let hp = &self.hp;
        let layer = &self.layers[il];
        let (e, nff, ne) = (hp.n_embd, hp.n_ff_exp, hp.n_expert);
        let mut logits = vec![0f32; t * ne];
        layer.router.matmul(xs, t, &mut logits);
        let routes: Vec<(Vec<usize>, Vec<f32>)> = logits
            .chunks(ne)
            .map(|lg| self.route_from_logits(il, lg))
            .collect();
        let limit = hp.swiglu_clamp_exp[il];
        let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for (ti, (sel, _)) in routes.iter().enumerate() {
            for (slot, &ex) in sel.iter().enumerate() {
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
            let (mut g, mut u) = (vec![0f32; n * nff], vec![0f32; n * nff]);
            layer.gate.get(ex).matmul(&gather, n, &mut g);
            layer.up.get(ex).matmul(&gather, n, &mut u);
            crate::deepseek4::swiglu_apply(&mut g, &u, limit);
            let mut d = vec![0f32; n * e];
            layer.down.get(ex).matmul(&g, n, &mut d);
            for (k, &(ti, slot)) in items.iter().enumerate() {
                results[ti][slot] = d[k * e..(k + 1) * e].to_vec();
            }
        }
        let shared_w = layer.sh_gate.rows;
        let (mut sg, mut su) = (vec![0f32; t * shared_w], vec![0f32; t * shared_w]);
        layer.sh_gate.matmul(xs, t, &mut sg);
        layer.sh_up.matmul(xs, t, &mut su);
        crate::deepseek4::swiglu_apply(&mut sg, &su, hp.swiglu_clamp_shexp[il]);
        let mut shared = vec![0f32; t * e];
        layer.sh_down.matmul(&sg, t, &mut shared);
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

    /// One layer for `t` tokens at once (positions `base..base + t`): per row the hyper-connection mixes and norms, for the
    /// chunk the projections, the output projection and the FFN as matrix products, per row (in order) the stateful attention
    /// core. `x[i]` are the streams entering the layer, `pre_prev[i]` the previous FFN's pre-mix of row `i`, `ctxs[i]` the
    /// row's selections so far; on return `x[i]` are the streams out and `pre_prev[i]` this layer's FFN pre-mix. Row `i` is
    /// bit-identical to [`Self::layer_step`] on that row alone.
    #[allow(clippy::too_many_arguments)]
    fn layer_chunk(
        &self,
        il: usize,
        layers: &mut [LayerState],
        x: &mut [Vec<f32>],
        pre_prev: &mut [Option<Vec<f32>>],
        base: u32,
        ctxs: &mut [TokenCtx],
    ) -> Result<(), ModelError> {
        let hp = &self.hp;
        let (e, t) = (hp.n_embd, x.len());
        let layer = &self.layers[il];
        let no_trace: &mut dyn FnMut(&str, usize, &[f32]) = &mut |_, _, _| {};
        // per row: the n-gram embedding, the attention mixes and the normed attention input
        let mut attn_mix = Vec::with_capacity(t);
        let mut normed = vec![0f32; t * e];
        for i in 0..t {
            if let Some(g) = &hp.engram
                && let Some(m) = g.layers.iter().position(|&l| l == il)
            {
                self.engram(il, &mut x[i], &ctxs[i].engram_ids[m]);
            }
            attn_mix.push(self.mixes(&x[i], &layer.hc_attn));
            let cur = match &pre_prev[i] {
                Some(p) => self.collapse(&x[i], p),
                None => x[i][..e].to_vec(),
            };
            rms_norm_weighted(
                &cur,
                &layer.attn_norm,
                hp.eps,
                &mut normed[i * e..(i + 1) * e],
            );
        }
        let projs = self.project_chunk(il, &normed, t);
        // the stateful core, row by row in order
        let src = hp.kv_src[il];
        let (head, tail) = layers.split_at_mut(il);
        let LayerState::Dsv41(ls) = &mut tail[0] else {
            unreachable!("deepseek41 states hold only Dsv41 layers")
        };
        let src_rows: Option<&[Vec<f32>]> = if src >= 0 && src as usize != il {
            let LayerState::Dsv41(s) = &head[src as usize] else {
                unreachable!("deepseek41 states hold only Dsv41 layers")
            };
            Some(&s.rows)
        } else {
            None
        };
        let row = hp.n_head * hp.head_dim;
        let mut att = vec![0f32; t * row];
        for (i, pj) in projs.into_iter().enumerate() {
            let a = self.attend_core(
                il,
                ls,
                src_rows,
                pj,
                base + i as u32,
                &mut ctxs[i].topk_of,
                &mut ctxs[i].cand_sel,
                no_trace,
            );
            att[i * row..(i + 1) * row].copy_from_slice(&a);
        }
        let attn_out = self.out_proj_chunk(il, &att, t);
        // per row: the attention residual streams, the FFN mixes and the normed FFN input
        let mut mixed = Vec::with_capacity(t);
        let mut ffn_mix = Vec::with_capacity(t);
        let mut ffn_in = vec![0f32; t * e];
        for i in 0..t {
            let ao = &attn_out[i * e..(i + 1) * e];
            ensure_finite(ao, il, "attention output")?;
            let m = self.hc_post(ao, &x[i], &attn_mix[i].post, &attn_mix[i].comb);
            ffn_mix.push(self.mixes(&m, &layer.hc_ffn));
            let cur = self.collapse(&m, &attn_mix[i].pre);
            rms_norm_weighted(
                &cur,
                &layer.ffn_norm,
                hp.eps,
                &mut ffn_in[i * e..(i + 1) * e],
            );
            mixed.push(m);
        }
        let ffn = self.ffn_chunk(il, &ffn_in, t);
        for i in 0..t {
            let out = self.hc_post(
                &ffn[i * e..(i + 1) * e],
                &mixed[i],
                &ffn_mix[i].post,
                &ffn_mix[i].comb,
            );
            ensure_finite(&out, il, "layer output")?;
            x[i] = out;
            pre_prev[i] = Some(std::mem::take(&mut ffn_mix[i].pre));
        }
        Ok(())
    }

    /// What one token's pass shares between its layers: the Engram row ids, the selections made so far.
    fn token_ctx(&self, st: &SeqState, token: u32) -> TokenCtx {
        let engram_ids = match &self.hp.engram {
            Some(g) => {
                let LayerState::Dsv41(l0) = &st.layers[0] else {
                    unreachable!("deepseek41 states hold only Dsv41 layers")
                };
                (0..g.layers.len())
                    .map(|m| self.engram_ids(m, token, &l0.hist))
                    .collect()
            }
            None => Vec::new(),
        };
        TokenCtx {
            engram_ids,
            topk_of: vec![None; self.hp.n_layer],
            cand_sel: None,
        }
    }

    /// Remembers `token` for the next ones' n-gram hash.
    fn push_history(&self, st: &mut SeqState, token: u32) {
        if let Some(g) = &self.hp.engram {
            let LayerState::Dsv41(l0) = &mut st.layers[0] else {
                unreachable!("deepseek41 states hold only Dsv41 layers")
            };
            l0.hist.push(token);
            let keep = g.n_gram - 1;
            if l0.hist.len() > keep {
                l0.hist.drain(..l0.hist.len() - keep);
            }
        }
    }

    /// One layer for one token: `x` the streams in, `pre_prev` the previous FFN's pre-mix (`None` on the first layer). Returns
    /// the streams out and this layer's FFN pre-mix.
    #[allow(clippy::too_many_arguments)]
    fn layer_step(
        &self,
        il: usize,
        layers: &mut [LayerState],
        mut x: Vec<f32>,
        pre_prev: Option<&[f32]>,
        pos: u32,
        ctx: &mut TokenCtx,
        on_route: &mut RouteProbe<'_>,
        trace: &mut dyn FnMut(&str, usize, &[f32]),
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let hp = &self.hp;
        if let Some(g) = &hp.engram
            && let Some(m) = g.layers.iter().position(|&l| l == il)
        {
            self.engram(il, &mut x, &ctx.engram_ids[m]);
            trace("engram_out", il, &x);
        }
        let layer = &self.layers[il];
        let src = hp.kv_src[il];
        let (head, tail) = layers.split_at_mut(il);
        let LayerState::Dsv41(ls) = &mut tail[0] else {
            unreachable!("deepseek41 states hold only Dsv41 layers")
        };
        let src_rows: Option<&[Vec<f32>]> = if src >= 0 && src as usize != il {
            let LayerState::Dsv41(s) = &head[src as usize] else {
                unreachable!("deepseek41 states hold only Dsv41 layers")
            };
            Some(&s.rows)
        } else {
            None
        };
        let residual = x;
        let attn_mix = self.mixes(&residual, &layer.hc_attn);
        // the first layer's attention reads stream 0; later ones collapse with the previous FFN's pre-mix
        let cur = match pre_prev {
            Some(p) => self.collapse(&residual, p),
            None => residual[..hp.n_embd].to_vec(),
        };
        let mut normed = vec![0f32; hp.n_embd];
        rms_norm_weighted(&cur, &layer.attn_norm, hp.eps, &mut normed);
        let att = self.attention(
            il,
            ls,
            src_rows,
            &normed,
            pos,
            &mut ctx.topk_of,
            &mut ctx.cand_sel,
            trace,
        );
        ensure_finite(&att, il, "attention output")?;
        trace("attn_out", il, &att);
        let mixed = self.hc_post(&att, &residual, &attn_mix.post, &attn_mix.comb);
        trace("hc_attn_post", il, &mixed);
        let ffn_mix = self.mixes(&mixed, &layer.hc_ffn);
        // the FFN input is collapsed with the attention's pre-mix
        let cur = self.collapse(&mixed, &attn_mix.pre);
        rms_norm_weighted(&cur, &layer.ffn_norm, hp.eps, &mut normed);
        let ffn = self.ffn(il, &normed, on_route, trace);
        trace("ffn_out", il, &ffn);
        let out = self.hc_post(&ffn, &mixed, &ffn_mix.post, &ffn_mix.comb);
        ensure_finite(&out, il, "layer output")?;
        trace("l_out", il, &out);
        Ok((out, ffn_mix.pre))
    }

    /// Runs one token through every layer; returns the streams collapsed with the last FFN's `pre` (the head's input).
    #[allow(clippy::too_many_arguments)]
    fn run_layers(
        &self,
        st: &mut SeqState,
        mut x: Vec<f32>,
        token: u32,
        pos: u32,
        on_route: &mut RouteProbe<'_>,
        nudge: &mut dyn FnMut(&mut [f32]),
        trace: &mut dyn FnMut(&str, usize, &[f32]),
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        assert_eq!(x.len(), hp.n_embd * hp.hc_mult, "hidden width");
        let mut ctx = self.token_ctx(st, token);
        let mut pre_prev: Option<Vec<f32>> = None;
        for il in 0..hp.n_layer {
            nudge(&mut x);
            let (out, pre) = self.layer_step(
                il,
                &mut st.layers,
                x,
                pre_prev.as_deref(),
                pos,
                &mut ctx,
                on_route,
                trace,
            )?;
            x = out;
            pre_prev = Some(pre);
        }
        self.push_history(st, token);
        let pre = pre_prev.ok_or_else(|| ModelError::Hparam("the model has no layers".into()))?;
        Ok(self.collapse(&x, &pre))
    }

    /// One token with every layer fed an input from outside instead of the previous layer's output (the real-file
    /// teacher-forcing test of `tests/moe_real_oracle.rs`): `feed(il)` returns the streams entering layer `il` and the
    /// previous FFN's pre-mix (`None` on layer 0); `got(il, streams)` receives what the layer produced. The state advances
    /// as in a normal run.
    ///
    /// # Errors
    /// As [`Self::forward`].
    #[doc(hidden)]
    pub fn forward_teacher_forced(
        &self,
        st: &mut SeqState,
        token: u32,
        feed: &mut dyn FnMut(&Self, usize) -> TeacherInput,
        got: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<(), ModelError> {
        let pos = st.pos;
        let mut ctx = self.token_ctx(st, token);
        for il in 0..self.hp.n_layer {
            let (x, pre_prev) = feed(self, il);
            let (out, _) = self.layer_step(
                il,
                &mut st.layers,
                x,
                pre_prev.as_deref(),
                pos,
                &mut ctx,
                &mut |_, _, _| {},
                &mut |_, _, _| {},
            )?;
            got(il, &out);
        }
        self.push_history(st, token);
        st.pos += 1;
        Ok(())
    }

    /// The FFN pre-mix of layer `il` computed from the streams `x` entering its FFN (the teacher-forcing test needs the
    /// previous layer's, which the trace does not carry).
    #[doc(hidden)]
    #[must_use]
    pub fn ffn_pre(&self, il: usize, x: &[f32]) -> Vec<f32> {
        self.mixes(x, &self.layers[il].hc_ffn).pre
    }

    /// The output norm and the output matrix on the collapsed streams: the logits.
    ///
    /// # Errors
    /// [`ModelError::NonFinite`].
    pub fn head(&self, collapsed: &[f32]) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        let mut cur = vec![0f32; hp.n_embd];
        rms_norm_weighted(collapsed, &self.output_norm, hp.eps, &mut cur);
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
        let x = self.run_layers(st, x, token, pos, on_route, &mut |_| {}, &mut |_, _, _| {})?;
        let logits = self.head(&x)?;
        st.pos += 1;
        Ok(logits)
    }

    /// [`Self::forward`] with `nudge` called on the residual streams before every layer (the float-order sensitivity
    /// measurement of the real-file oracle test).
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
        let x = self.run_layers(
            st,
            x,
            token,
            pos,
            &mut |_, _, _| {},
            nudge,
            &mut |_, _, _| {},
        )?;
        let logits = self.head(&x)?;
        st.pos += 1;
        Ok(logits)
    }

    /// [`Self::forward`] with `trace` called with the name, the layer and the values of the main intermediate tensors
    /// (`engram_out`, `attn_out`, `hc_attn_post`, `ffn_out`, `l_out`; then `hc_out` and `result_norm` with layer `usize::MAX`),
    /// named as llama.cpp's graph names them (tools/oracle/oracle_trace41.c).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_trace(
        &self,
        st: &mut SeqState,
        token: u32,
        trace: &mut dyn FnMut(&str, usize, &[f32]),
    ) -> Result<Vec<f32>, ModelError> {
        let x = self.embed(token)?;
        let pos = st.pos;
        let x = self.run_layers(st, x, token, pos, &mut |_, _, _| {}, &mut |_| {}, trace)?;
        trace("hc_out", usize::MAX, &x);
        let mut normed = vec![0f32; self.hp.n_embd];
        rms_norm_weighted(&x, &self.output_norm, self.hp.eps, &mut normed);
        trace("result_norm", usize::MAX, &normed);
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
        let base = st.pos;
        let mut logits = Vec::new();
        // blocks of rows share each weight read; the state carries across blocks
        let chunk_rows = self.prefill_rows;
        let total = tokens.len();
        for (ci, chunk) in tokens.chunks(chunk_rows).enumerate() {
            let start = ci * chunk_rows;
            // the n-gram row ids of every row, from the tokens and the history (updated as each token is passed)
            let mut ctxs = Vec::with_capacity(chunk.len());
            for &tok in chunk {
                ctxs.push(self.token_ctx(st, tok));
                self.push_history(st, tok);
            }
            let mut x = Vec::with_capacity(chunk.len());
            for &tok in chunk {
                x.push(self.embed(tok)?);
            }
            let mut pre_prev: Vec<Option<Vec<f32>>> = vec![None; chunk.len()];
            for il in 0..hp.n_layer {
                self.layer_chunk(
                    il,
                    &mut st.layers,
                    &mut x,
                    &mut pre_prev,
                    base + start as u32,
                    &mut ctxs,
                )?;
            }
            for (i, xi) in x.iter().enumerate() {
                if all_rows || start + i + 1 == total {
                    let collapsed = self.collapse(
                        xi,
                        pre_prev
                            .get(i)
                            .and_then(Option::as_ref)
                            .ok_or_else(|| ModelError::Hparam("the model has no layers".into()))?,
                    );
                    logits.extend(self.head(&collapsed)?);
                }
            }
        }
        st.pos += tokens.len() as u32;
        Ok(logits)
    }
}
