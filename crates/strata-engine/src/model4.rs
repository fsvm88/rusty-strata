//! The `qwen4exp` model (Qwen3.8-Flash-Next): hyper-connection residual streams, gated delta net with a sigmoid output
//! gate, gated GQA attention, MoE with a gated shared expert, and one per-layer n-gram embedding block (spec S04).
//!
//! Reference implementation, one token at a time, f32 activations. Attention is dense: it is exactly what the sparse
//! indexer selects while the cache holds at most `indexer_top_k + ratio - 1` cells; longer contexts return
//! [`ModelError::Unsupported`] instead of silently diverging.
#![allow(
    clippy::unreachable,
    reason = "layer kind and state kind are built together by the same constructor, so the mismatch arms cannot run; the trait and hot-path signatures carry no error (ADR 0040)"
)]

use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use strata_gguf::{GgufSet, TensorAdvice, Value};

use crate::attention::{AttnShape, KvCache, KvFormat};
use crate::blocks::{
    AttnWeights, LinearStage, LinearWeights, OutGate, attn_batch, attn_token, linear_batch,
    linear_token,
};
use crate::blocks::{HyperStreams, hyper_batch_layers, hyper_token_layers};
use crate::deltanet::LinearShape;
use crate::layer_plan as lp;
use crate::linear::Matrix;
use crate::model::{
    LayerState, ModelError, NoTrace, Tracer, check_layer_count, dim_add, dim_mul, ensure_finite,
    experts, f32_tensor, key_f, key_u, matrix, read_rope_sections,
};
use crate::model_support::set_rope_scaling_fn;
use crate::moe::{MoeWeights, moe_forward, moe_forward_batch};
use crate::ops::{rms_norm_weighted, sigmoid, silu};
use crate::qsa::{IndexHp, IndexWeights, RopeCfg};
use crate::rope::{RopeScaling, Sections, read_rope_scaling};

/// Most f32 values one PLE convolution history may hold (256 MiB). A real block is far below 1 MiB, so this only
/// rejects a hostile `ple.conv_kernel`/`ple.ngram_size` that would turn a small file into a huge per-sequence
/// allocation.
const MAX_PLE_HISTORY: usize = 1 << 26;

/// How the PLE/ngram table is kept in memory (Q1 in `ai-docs/research/qwen4exp-ssd-queue.md`).
///
/// The table is a 28.8 GB lookup table read 16 rows per token. With `enabled`, the model marks its tensor
/// `MADV_RANDOM`, drops each read row's pages from the page cache, and keeps a small dequantised row cache; the table
/// can then live on SSD without the OS caching all of it. The default is off: the existing page-cache behaviour is
/// unchanged, and the A/B (Q2) compares the two.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PleStream {
    /// Drop the table's pages after each row and keep them out of readahead.
    pub enabled: bool,
    /// Dequantised row cache size in MiB; `0` disables the cache and leaves only the page-drop path.
    pub cache_mib: usize,
}

impl PleStream {
    /// The existing page-cache behaviour.
    #[must_use]
    pub fn off() -> Self {
        Self {
            enabled: false,
            cache_mib: 0,
        }
    }

    /// The environment's setting: `STRATA_PLE_STREAM` (unset or any value except `0` is on; `0` is off) and
    /// `STRATA_PLE_CACHE_MIB` (default 0, capped at 4096 so a bad value cannot ask for a huge allocation).
    #[must_use]
    pub fn from_env() -> Self {
        let enabled =
            std::env::var_os("STRATA_PLE_STREAM").is_none_or(|v| v != std::ffi::OsStr::new("0"));
        let cache_mib = if enabled {
            std::env::var("STRATA_PLE_CACHE_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
                .min(4096)
        } else {
            0
        };
        Self { enabled, cache_mib }
    }
}

impl Default for PleStream {
    fn default() -> Self {
        Self::off()
    }
}

/// Per-layer-embedding hyperparameters.
#[derive(Debug, Clone)]
pub struct PleHp {
    /// Index of the (single) layer that has the block.
    pub layer: usize,
    /// n-gram size.
    pub ngram: usize,
    /// Hash heads per n-gram order.
    pub heads_per_ngram: usize,
    /// Convolution kernel width.
    pub conv_kernel: usize,
    /// End-of-sequence id (resets the hash window).
    pub eos: i64,
    /// Width of one table row.
    pub row_dim: usize,
    /// Hash multipliers, one per window position.
    pub multipliers: Vec<u64>,
    /// First table row of each head.
    pub offsets: Vec<u64>,
    /// Number of rows each head hashes into.
    pub vocab_sizes: Vec<u64>,
}

impl Hp4 {
    /// Rejects values that would divide by zero or index out of range later (spec S17-R003).
    ///
    /// # Errors
    /// [`ModelError::Hparam`] naming the first offending field.
    pub fn validate(&self) -> Result<(), ModelError> {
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
            ("expert_shared_feed_forward_length", self.n_ff_shexp),
            ("ssm.conv_kernel", self.linear.conv_kernel),
            ("ssm.state_size", self.linear.head_dim),
            ("ssm.group_count", self.linear.n_k_heads),
            ("ssm.time_step_rank", self.linear.n_v_heads),
            ("hyper_connection.count", self.hc),
            ("hyper_connection.low_rank", self.hc_rank),
            ("vocabulary size", self.n_vocab),
        ];
        let bad = |m: &str| Err(ModelError::Hparam(m.to_owned()));
        if let Some((name, _)) = positive.iter().find(|(_, v)| *v == 0) {
            return Err(ModelError::Hparam(format!("{name} is zero")));
        }
        // the linear convolution keeps `conv_kernel - 1` columns; kernel 1 underflows the shift in `conv_step`
        // (`deltanet.rs`), exactly like the `qwen35moe` check in `Hparams::validate`
        if self.linear.conv_kernel < 2 {
            return Err(ModelError::Hparam(
                "ssm.conv_kernel must be at least 2".into(),
            ));
        }
        if self.recurrent.len() != self.n_layer {
            return bad("recurrent layer map does not match block_count");
        }
        dim_mul(
            "embedding_length * hyper_connection.count",
            self.n_embd,
            self.hc,
        )?;
        if !self.n_head.is_multiple_of(self.n_head_kv) {
            return bad("attention.head_count is not a multiple of head_count_kv");
        }
        if self.n_expert_used > self.n_expert {
            return bad("expert_used_count exceeds expert_count");
        }
        if self.n_rot > self.head_dim || !self.n_rot.is_multiple_of(2) {
            return bad("rope.dimension_count must be even and at most key_length");
        }
        if !self.linear.n_v_heads.is_multiple_of(self.linear.n_k_heads) {
            return bad("ssm.time_step_rank is not a multiple of ssm.group_count");
        }
        // the linear-attention state and convolution widths (`deltanet::LinearShape`)
        let key_dim = dim_mul(
            "ssm.group_count * ssm.state_size",
            self.linear.n_k_heads,
            self.linear.head_dim,
        )?;
        let value_dim = dim_mul(
            "ssm.time_step_rank * ssm.state_size",
            self.linear.n_v_heads,
            self.linear.head_dim,
        )?;
        let conv_dim = dim_add(
            "the linear convolution width",
            dim_mul("2 * the key width", key_dim, 2)?,
            value_dim,
        )?;
        dim_mul(
            "the linear convolution window",
            self.linear.conv_kernel - 1,
            conv_dim,
        )?;
        dim_mul(
            "the linear recurrent state size",
            value_dim,
            self.linear.head_dim,
        )?;
        // A file that declares sparse layers must carry the indexer's hyperparameters. Without them the engine would
        // silently attend every cell while the file means "masked attention beyond the ratio's window", i.e. it would
        // compute a different model (S04-R001: validation is a typed error, never a silent fallback).
        if self.ratios.iter().any(|&r| r > 0) && self.index.is_none() {
            return bad(
                "attention.compress_ratios is non-zero but attention.indexer.head_count/key_length are missing",
            );
        }
        if self
            .index
            .is_some_and(|(heads, dim, _)| heads == 0 || dim == 0)
        {
            return bad("attention.indexer.head_count and key_length must be positive");
        }
        // the indexer query projection is `head_count * key_length` wide: a hostile pair was multiplied at load, before
        // any tensor shape could bound it (a debug panic, a wrapped width in release)
        if let Some((heads, dim, _)) = self.index {
            dim_mul(
                "attention.indexer.head_count * attention.indexer.key_length",
                heads,
                dim,
            )?;
        }
        // a present `compress_ratios` must have one entry per layer: a short array silently made its missing layers
        // dense while the file still declared an indexer (S04-R001)
        if !self.ratios.is_empty() && self.ratios.len() != self.n_layer {
            return bad("attention.compress_ratios must have block_count entries");
        }
        // the QSA indexer rotates the trailing `rope.dimension_count` elements of each head; a head shorter than that
        // indexes past it in `rope_text_with_scaling` on the first completed block (deepseek4 has the same check)
        if let Some((_, dim, _)) = self.index
            && self.n_rot > dim
        {
            return bad("attention.indexer.key_length is below rope.dimension_count");
        }
        // `QsaHp::budget` is `top_k + ratio - 1` cells; a hostile top_k/ratio pair must be a typed error, not an
        // overflow panic on the first token (ADR 0040)
        if let (Some((_, _, top_k)), Some(&max_ratio)) = (self.index, self.ratios.iter().max())
            && max_ratio > 0
            && (top_k == 0 || top_k.checked_add(max_ratio - 1).is_none())
        {
            return bad(
                "the indexer cell budget (attention.indexer.top_k + attention.compress_ratios - 1) overflows",
            );
        }
        let attn_width = dim_mul(
            "attention.head_count * attention.key_length",
            self.n_head,
            self.head_dim,
        )?;
        // the query projection carries both q and its gate (`2 * n_head * head_dim`)
        dim_mul(
            "2 * attention.head_count * attention.key_length",
            attn_width,
            2,
        )?;
        if let Some(p) = &self.ple {
            p.validate(self.n_layer, &self.recurrent, self.n_embd, self.hc)?;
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

impl PleHp {
    /// Hash heads: `(ngram - 1) * heads_per_ngram`.
    #[must_use]
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Checks the values the hash heads and the convolution derive from. `n_layer` and `recurrent` locate the block's
    /// layer, `n_embd` is the model width the gather must fill and `hc` the stream count of the convolution history. A
    /// hostile file must get a typed error, never an underflow (a zero kernel), an overflow or an allocation abort.
    fn validate(
        &self,
        n_layer: usize,
        recurrent: &[bool],
        n_embd: usize,
        hc: usize,
    ) -> Result<(), ModelError> {
        let bad = |m: &str| Err(ModelError::Hparam(format!("ple.*: {m}")));
        if self.layer >= n_layer || !recurrent.get(self.layer).copied().unwrap_or(false) {
            return bad("layers must name a linear-attention layer");
        }
        if self.ngram < 2 {
            return bad("ngram_size must be at least 2");
        }
        if self.heads_per_ngram == 0 || self.conv_kernel == 0 || self.row_dim == 0 {
            return bad("heads_per_ngram, conv_kernel and the embedding width must be positive");
        }
        // the PLE convolution keeps `conv_kernel - 1` n-gram columns; kernel 1 underflows the shift and the history
        if self.conv_kernel < 2 {
            return bad("conv_kernel must be at least 2");
        }
        let heads = (self.ngram - 1)
            .checked_mul(self.heads_per_ngram)
            .ok_or_else(|| {
                ModelError::Hparam(
                    "ple.*: ngram_size * heads_per_ngram overflows the head count".into(),
                )
            })?;
        if self.multipliers.len() < self.ngram
            || self.offsets.len() < heads
            || self.vocab_sizes.len() < heads
        {
            return bad("the multipliers, offsets or vocabulary sizes are shorter than the heads");
        }
        if self.vocab_sizes.iter().take(heads).any(|&v| v == 0) {
            return bad("a head vocabulary size is zero");
        }
        for (&offset, &vocab) in self.offsets.iter().zip(&self.vocab_sizes).take(heads) {
            if offset.checked_add(vocab).is_none() {
                return bad("a head's offset + vocabulary size overflows");
            }
        }
        if dim_mul("ple.row_dim * ple.head_count", self.row_dim, heads)? != n_embd {
            return bad("the gather width differs from the model width");
        }
        let hist = (self.conv_kernel - 1)
            .checked_mul(self.ngram)
            .and_then(|x| x.checked_mul(hc))
            .and_then(|x| x.checked_mul(n_embd))
            .ok_or_else(|| {
                ModelError::Hparam("ple.*: the convolution history size overflows".into())
            })?;
        if hist > MAX_PLE_HISTORY {
            return Err(ModelError::Unsupported(format!(
                "ple.*: a convolution history of {hist} values is too large"
            )));
        }
        Ok(())
    }
}

/// Hyperparameters of a `qwen4exp` model.
#[derive(Debug, Clone)]
pub struct Hp4 {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// KV heads.
    pub n_head_kv: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// Experts per layer.
    pub n_expert: usize,
    /// Experts used per token.
    pub n_expert_used: usize,
    /// Width of one routed expert (`expert_feed_forward_length`).
    pub n_ff_exp: usize,
    /// Width of the shared expert (`expert_shared_feed_forward_length`).
    pub n_ff_shexp: usize,
    /// RoPE base.
    pub rope_base: f32,
    /// Rotated dimensions per head.
    pub n_rot: usize,
    /// RMS eps.
    pub eps: f32,
    /// Residual streams.
    pub hc: usize,
    /// Hyper-connection bottleneck rank.
    pub hc_rank: usize,
    /// Linear-attention shape.
    pub linear: LinearShape,
    /// Layers that are recurrent (linear attention).
    pub recurrent: Vec<bool>,
    /// Longest context the engine can run densely: unlimited when no sparse layer lacks its indexer weights (an
    /// all-dense file has no sparse layer at all), else the smallest `indexer_top_k + ratio - 1` over the layers that
    /// do lack them.
    pub dense_limit: usize,
    /// Indexer heads, key length and `top_k` (the ratio is per layer, see `ratios`).
    pub index: Option<(usize, usize, usize)>,
    /// Compress ratio of each layer (0 = dense attention).
    pub ratios: Vec<usize>,
    /// Vocabulary size.
    pub n_vocab: usize,
    /// The PLE block, when present.
    pub ple: Option<PleHp>,
}

/// One hyper-connection block (spec S04-R010/R011): norm gamma `[H*E]`, bottleneck `down`/`up`, and the optional
/// per-stream `inject`. Shared with the MTP draft layer (S06).
pub(crate) struct Hc<'a> {
    pub(crate) norm: Vec<f32>,
    pub(crate) down: Matrix<'a>,
    pub(crate) up: Matrix<'a>,
    pub(crate) inject: Option<Matrix<'a>>,
}

enum Mixer<'a> {
    Linear {
        qkv: Matrix<'a>,
        gate: Matrix<'a>,
        conv_w: Vec<f32>,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        beta: Matrix<'a>,
        alpha: Matrix<'a>,
        norm: Vec<f32>,
        out: Matrix<'a>,
    },
    Attn {
        q: Matrix<'a>,
        k: Matrix<'a>,
        v: Matrix<'a>,
        o: Matrix<'a>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        /// Sparse-attention indexer (spec S04-R060), when this layer has one.
        index: Option<IndexWeights<'a>>,
    },
}

/// The per-layer n-gram table plus its optional on-demand storage path (Q1).
struct PleTable<'a> {
    table: Matrix<'a>,
    set: &'a GgufSet,
    name: &'static str,
    row_bytes: usize,
    row_dim: usize,
    /// `true` for the streamed table: rows are positioned reads (`pread`), off this process's resident set; the pages stay
    /// in the shared, reclaimable page cache (S19-R166; before it, read through the mapping and unmapped after each row).
    stream: bool,
    /// A bounded direct-mapped cache of dequantised rows, when enabled.
    cache: Option<Mutex<RowCache>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

/// A bounded direct-mapped cache of dequantised PLE rows. One slot is one `row_dim` f32 row.
struct RowCache {
    slots: Vec<Option<(u32, Box<[f32]>)>>,
    mask: usize,
}

impl RowCache {
    fn new(cache_mib: usize, row_dim: usize) -> Option<Self> {
        let per_row = row_dim.checked_mul(std::mem::size_of::<f32>())?;
        if cache_mib == 0 || per_row == 0 {
            return None;
        }
        let slots = (cache_mib.checked_mul(1 << 20)? / per_row)
            .next_power_of_two()
            .clamp(1, 1 << 20);
        Some(Self {
            slots: (0..slots).map(|_| None).collect(),
            mask: slots - 1,
        })
    }

    fn slot(&self, r: usize) -> usize {
        // the row index is already a hash; a multiply spreads the low bits before the mask
        r.wrapping_mul(0x9E37_79B9) & self.mask
    }

    fn get(&self, r: usize) -> Option<&[f32]> {
        let key = u32::try_from(r).ok()?;
        self.slots[self.slot(r)]
            .as_ref()
            .filter(|(k, _)| *k == key)
            .map(|(_, row)| &row[..])
    }

    fn insert(&mut self, r: usize, row: &[f32]) {
        if let Ok(key) = u32::try_from(r) {
            let slot = self.slot(r);
            self.slots[slot] = Some((key, row.to_vec().into_boxed_slice()));
        }
    }
}

impl<'a> PleTable<'a> {
    fn new(
        table: Matrix<'a>,
        set: &'a GgufSet,
        name: &'static str,
        row_dim: usize,
        opts: PleStream,
    ) -> Self {
        if opts.enabled {
            // advisory: a file that is not page-mapped (a test set) or an OS that refuses the hint is not an error.
            // Drop any resident pages first (a previous process may have cached the table), then disable readahead.
            let _ = set.advise_tensor(name, TensorAdvice::DontNeed);
            let _ = set.advise_tensor(name, TensorAdvice::Random);
        }
        Self {
            row_bytes: table.row_bytes(),
            table,
            set,
            name,
            row_dim,
            stream: opts.enabled,
            cache: if opts.enabled {
                RowCache::new(opts.cache_mib, row_dim).map(Mutex::new)
            } else {
                None
            },
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    fn row_into(&self, r: usize, out: &mut [f32]) {
        let read = self.row_read(r, out, true);
        debug_assert!(read, "a waiting read always reads");
    }

    /// Row `r` into `out`: `true` when it is there. Without `wait`, a streamed row that is neither in the row cache nor in
    /// the page cache is not read (`false`, nothing counted, `out` unspecified): the caller reads it with `wait` later.
    fn row_read(&self, r: usize, out: &mut [f32], wait: bool) -> bool {
        debug_assert_eq!(out.len(), self.row_dim);
        if let Some(cache) = &self.cache {
            let cache = cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(row) = cache.get(r) {
                out.copy_from_slice(row);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        let offset = (r as u64).saturating_mul(self.row_bytes as u64);
        // S19-R166: a streamed row is a positioned read of its bytes, not a read through the mapping: the pages never
        // enter this process's page tables, so there is nothing to drop (the per-row `DontNeed` cost ~8 us in TLB
        // shootdowns, on the decode's critical path). The bytes are the mapped row's, the values the same.
        // Without `wait` the read must not block (`preadv2(RWF_NOWAIT)`): a cached row costs ~1 us, so a token's rows are
        // read inline and only the others go to the pool (whose round trip cost more than all the cached reads).
        let read = self.stream && {
            let mut buf = vec![0u8; self.row_bytes];
            let ok = if wait {
                self.set
                    .read_tensor_range(self.name, offset, &mut buf)
                    .is_ok()
            } else {
                self.set
                    .try_read_tensor_range(self.name, offset, &mut buf)
                    .unwrap_or(false)
            };
            if ok {
                self.table.row_from_bytes(&buf, out);
            }
            ok
        };
        if !read && !wait && self.stream {
            return false;
        }
        if !read {
            self.table.row_into(r, out);
            if self.stream {
                // the positioned read failed: the row came through the mapping, so its pages are dropped as before
                let _ = self
                    .set
                    .drop_tensor_range(self.name, offset, self.row_bytes as u64);
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        if let Some(cache) = &self.cache {
            cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .insert(r, out);
        }
        true
    }

    fn cache_stats(&self) -> Option<(u64, u64)> {
        self.stream.then(|| {
            (
                self.hits.load(Ordering::Relaxed),
                self.misses.load(Ordering::Relaxed),
            )
        })
    }
}

struct PleWeights<'a> {
    key: Matrix<'a>,
    value: Matrix<'a>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv_w: Vec<f32>,
}

struct Layer<'a> {
    hc_attn: Hc<'a>,
    hc_ffn: Hc<'a>,
    mixer: Mixer<'a>,
    moe: MoeWeights<'a>,
    ple: Option<PleWeights<'a>>,
}

/// All state of one sequence.
#[derive(Clone)]
pub struct SeqState4 {
    /// Next position.
    pub pos: u32,
    /// Per-layer mixer state.
    pub layers: Vec<LayerState>,
    /// PLE convolution history: `[(kernel-1)*ngram][hc*E]`, oldest first.
    pub ple_hist: Vec<f32>,
    /// Latest token ids (for the n-gram hash), oldest first.
    pub prev: Vec<i64>,
}

/// A loaded `qwen4exp` model borrowing the GGUF mapping.
pub struct Qwen4Exp<'a> {
    /// Hyperparameters.
    pub hp: Hp4,
    pub(crate) tok_embd: Matrix<'a>,
    ple_table: Option<PleTable<'a>>,
    head: Hc<'a>,
    pub(crate) output: Matrix<'a>,
    layers: Vec<Layer<'a>>,
    /// The per-layer plan (S17-R002), built once at load from `layers`; nothing changes the layer kinds after load.
    plan: crate::layer_plan::LayerPlan,
    /// imrope sections (`rope.dimension_sections`), `None` when the key is absent (see [`read_rope_sections`]).
    pub(crate) rope_sections: Option<Sections>,
    /// The rope scaling the file carries (spec S20); flags/config replace it before any token runs.
    pub(crate) rope_scaling: RopeScaling,
}

impl HyperStreams for Qwen4Exp<'_> {
    fn mix(&self, il: usize, ffn: bool, res: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let site = if ffn {
            &self.layers[il].hc_ffn
        } else {
            &self.layers[il].hc_attn
        };
        self.hc_mix(site, res)
    }

    fn combine(&self, res: &mut [f32], block_out: &[f32], inject: &[f32]) {
        self.hc_combine(res, block_out, inject);
    }
}

fn u64_array(set: &GgufSet, k: &str) -> Result<Vec<u64>, ModelError> {
    match set.get(k) {
        Some(Value::Array(a)) => a
            .iter()
            .map(|v| v.as_u64().ok_or_else(|| ModelError::Key(k.to_owned())))
            .collect(),
        _ => Err(ModelError::Key(k.to_owned())),
    }
}

pub(crate) fn hc_weights<'a>(
    set: &'a GgufSet,
    prefix: &str,
    dh: usize,
    rank: usize,
    hc: usize,
    with_inject: bool,
) -> Result<Hc<'a>, ModelError> {
    let (down, inject) = if with_inject {
        // `{prefix}_down_inject` stores the two as one tensor, down rows first (S04-R073)
        let (down, inject) = matrix_pair(
            set,
            &format!("{prefix}_down_inject.weight"),
            &format!("{prefix}_down.weight"),
            &format!("{prefix}_inject.weight"),
            dh,
            rank,
            hc,
        )?;
        (down, Some(inject))
    } else {
        (
            matrix(set, &format!("{prefix}_down.weight"), dh, rank)?,
            None,
        )
    };
    Ok(Hc {
        norm: f32_tensor(set, &format!("{prefix}_norm.weight"), dh)?,
        down,
        up: matrix(set, &format!("{prefix}_up.weight"), rank, dh)?,
        inject,
    })
}

/// Binds two weights that read the same input and are stored either as two tensors (`a`, `b`) or as one `merged` tensor whose output rows
/// are `a`'s then `b`'s (S04-R072/R073). The merged form is split into two zero-copy row slices; a merged tensor of any other shape is
/// refused by name.
fn matrix_pair<'a>(
    set: &'a GgufSet,
    merged: &str,
    a: &str,
    b: &str,
    cols: usize,
    rows_a: usize,
    rows_b: usize,
) -> Result<(Matrix<'a>, Matrix<'a>), ModelError> {
    let Some(info) = set.tensor_info(merged) else {
        return Ok((matrix(set, a, cols, rows_a)?, matrix(set, b, cols, rows_b)?));
    };
    let rows = rows_a
        .checked_add(rows_b)
        .ok_or_else(|| ModelError::Hparam(format!("{merged}: row count overflows")))?;
    let shape_err = || ModelError::Shape {
        name: merged.to_owned(),
        expected: vec![cols as u64, rows as u64],
        found: info.dims.clone(),
    };
    if info.dims != [cols as u64, rows as u64] {
        return Err(shape_err());
    }
    let data = set.tensor_data(merged)?;
    let (be, bb) = (info.ty.block_elems(), info.ty.block_bytes());
    if be == 0 || !cols.is_multiple_of(be) {
        return Err(shape_err());
    }
    let row_bytes = cols / be * bb;
    let split = rows_a
        .checked_mul(row_bytes)
        .filter(|s| data.len() == rows.saturating_mul(row_bytes) && *s <= data.len())
        .ok_or_else(shape_err)?;
    let (da, db) = data.split_at(split);
    Ok((
        Matrix::new(da, info.ty, rows_a, cols)?,
        Matrix::new(db, info.ty, rows_b, cols)?,
    ))
}

impl<'a> Qwen4Exp<'a> {
    /// Binds the model's tensors from `set` with the environment's PLE storage setting (`STRATA_PLE_STREAM`).
    ///
    /// # Errors
    /// Wrong architecture, missing keys or tensors, shape mismatches.
    pub fn load(set: &'a GgufSet) -> Result<Self, ModelError> {
        Self::load_with(set, PleStream::from_env())
    }

    /// Binds the model's tensors from `set` with explicit PLE storage options (Q1 in
    /// `ai-docs/research/qwen4exp-ssd-queue.md`).
    ///
    /// # Errors
    /// Wrong architecture, missing keys or tensors, shape mismatches.
    pub fn load_with(set: &'a GgufSet, ple_stream: PleStream) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if arch != "qwen4exp" {
            return Err(ModelError::Arch(arch.to_owned()));
        }
        let p = |s: &str| format!("qwen4exp.{s}");
        let n_embd = key_u(set, &p("embedding_length"))?;
        let n_blocks = key_u(set, &p("block_count"))?;
        // the Qwen4-35B-A3B packs append the MTP block to the main file: it is not a main layer (S04-R071)
        let nextn = set.get_u64(&p("nextn_predict_layers")).unwrap_or(0) as usize;
        if nextn >= n_blocks {
            return Err(ModelError::Hparam(format!(
                "nextn_predict_layers {nextn} leaves no main layer of the {n_blocks} blocks"
            )));
        }
        let n_layer = n_blocks - nextn;
        check_layer_count(n_layer)?;
        let hc = key_u(set, &p("hyper_connection.count"))?;
        let hc_rank = key_u(set, &p("hyper_connection.low_rank"))?;
        if hc <= 1 || hc_rank == 0 {
            return Err(ModelError::Key(p("hyper_connection.count/low_rank")));
        }
        let dh = dim_mul("embedding_length * hyper_connection.count", n_embd, hc)?;
        let linear = LinearShape {
            conv_kernel: key_u(set, &p("ssm.conv_kernel"))?,
            head_dim: key_u(set, &p("ssm.state_size"))?,
            n_k_heads: key_u(set, &p("ssm.group_count"))?,
            n_v_heads: key_u(set, &p("ssm.time_step_rank"))?,
        };
        let interval = set.get_u64(&p("full_attention_interval")).unwrap_or(4) as usize;
        if interval == 0 {
            return Err(ModelError::Hparam("full_attention_interval is zero".into()));
        }
        let recurrent: Vec<bool> = match set.get(&p("attention.recurrent_layers")) {
            Some(Value::Array(a)) if a.len() >= n_layer => a
                .iter()
                .take(n_layer)
                .map(|v| match v {
                    // an integer-encoded array (0/1) is a common spelling; a non-bool element used to mean "dense"
                    Value::Bool(b) => *b,
                    Value::U32(n) => *n != 0,
                    Value::I32(n) => *n != 0,
                    Value::U64(n) => *n != 0,
                    Value::I64(n) => *n != 0,
                    _ => false,
                })
                .collect(),
            _ => (0..n_layer).map(|i| (i + 1) % interval != 0).collect(),
        };
        let top_k = key_u(set, &p("attention.indexer.top_k"))?;
        let mut ratios: Vec<usize> = match set.get(&p("attention.compress_ratios")) {
            Some(Value::Array(a)) => a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect(),
            _ => Vec::new(),
        };
        // one entry per block, the MTP block's included: keep the main layers' (any other length stays for `validate`)
        if nextn > 0 && ratios.len() == n_blocks {
            ratios.truncate(n_layer);
        }
        let index_hp = (
            key_u(set, &p("attention.indexer.head_count")).unwrap_or(0),
            key_u(set, &p("attention.indexer.key_length")).unwrap_or(0),
            top_k,
        );
        let ple = match set.get(&p("ple.layers")) {
            Some(Value::Array(a)) if !a.is_empty() => {
                if a.len() != 1 {
                    return Err(ModelError::Unsupported("more than one PLE layer".into()));
                }
                let layer = a[0]
                    .as_u64()
                    .ok_or_else(|| ModelError::Key(p("ple.layers")))?
                    as usize;
                if layer >= n_layer || !recurrent[layer] {
                    return Err(ModelError::Key(p(
                        "ple.layers (must name a linear-attention layer)",
                    )));
                }
                let hp = PleHp {
                    layer,
                    ngram: key_u(set, &p("ple.ngram_size"))?,
                    heads_per_ngram: key_u(set, &p("ple.heads_per_ngram"))?,
                    conv_kernel: key_u(set, &p("ple.conv_kernel"))?,
                    eos: key_u(set, &p("ple.eos_token_id"))? as i64,
                    row_dim: key_u(set, &p("embedding_length_per_layer_input"))?,
                    multipliers: u64_array(set, &p("ple.layer_multipliers"))?,
                    offsets: u64_array(set, &p("ple.head_offsets"))?,
                    vocab_sizes: u64_array(set, &p("ple.head_vocab_sizes"))?,
                };
                // `Hp4::validate` checks the derived head count, widths and history size before anything uses them
                Some(hp)
            }
            _ => None,
        };
        let tok = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| ModelError::Tensor("token_embd.weight".into()))?;
        let n_ff_exp = key_u(set, &p("expert_feed_forward_length"))?;
        let n_ff_shexp = key_u(set, &p("expert_shared_feed_forward_length"))?;
        let mut hp = Hp4 {
            n_layer,
            n_embd,
            n_head: key_u(set, &p("attention.head_count"))?,
            n_head_kv: key_u(set, &p("attention.head_count_kv"))?,
            head_dim: key_u(set, &p("attention.key_length"))?,
            n_expert: key_u(set, &p("expert_count"))?,
            n_expert_used: key_u(set, &p("expert_used_count"))?,
            n_ff_exp,
            n_ff_shexp,
            rope_base: key_f(set, &p("rope.freq_base"))?,
            n_rot: key_u(set, &p("rope.dimension_count"))?,
            eps: key_f(set, &p("attention.layer_norm_rms_epsilon"))?,
            hc,
            hc_rank,
            linear,
            recurrent,
            // set after the layers are known: only a sparse layer without indexer weights needs the dense window
            dense_limit: usize::MAX,
            index: (index_hp.0 > 0 && index_hp.1 > 0).then_some(index_hp),
            ratios,
            n_vocab: tok.dims.get(1).copied().unwrap_or(0) as usize,
            ple,
        };
        hp.validate()?;
        let tok_embd = matrix(set, "token_embd.weight", n_embd, hp.n_vocab)?;
        let output = if set.tensor_info("output.weight").is_some() {
            matrix(set, "output.weight", n_embd, hp.n_vocab)?
        } else {
            tok_embd
        };
        let ple_table = match &hp.ple {
            Some(h) => {
                let info = set
                    .tensor_info("per_layer_token_embd.weight")
                    .ok_or_else(|| ModelError::Tensor("per_layer_token_embd.weight".into()))?;
                let need = h
                    .offsets
                    .iter()
                    .zip(&h.vocab_sizes)
                    .take(h.n_heads())
                    .map(|(o, v)| o + v)
                    .max()
                    .unwrap_or(0);
                if info.dims.len() != 2 || info.dims[0] as usize != h.row_dim || info.dims[1] < need
                {
                    return Err(ModelError::Shape {
                        name: "per_layer_token_embd.weight".into(),
                        expected: vec![h.row_dim as u64, need],
                        found: info.dims.clone(),
                    });
                }
                Some(PleTable::new(
                    matrix(
                        set,
                        "per_layer_token_embd.weight",
                        h.row_dim,
                        info.dims[1] as usize,
                    )?,
                    set,
                    "per_layer_token_embd.weight",
                    h.row_dim,
                    ple_stream,
                ))
            }
            None => None,
        };
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let mixer = if hp.recurrent[il] {
                // `attn_qkv_gate` and `ssm_beta_alpha` store two projections of the same input as one tensor (S04-R072)
                let (qkv, gate) = matrix_pair(
                    set,
                    &t("attn_qkv_gate.weight"),
                    &t("attn_qkv.weight"),
                    &t("attn_gate.weight"),
                    n_embd,
                    linear.conv_dim(),
                    linear.value_dim(),
                )?;
                let (beta, alpha) = matrix_pair(
                    set,
                    &t("ssm_beta_alpha.weight"),
                    &t("ssm_beta.weight"),
                    &t("ssm_alpha.weight"),
                    n_embd,
                    linear.n_v_heads,
                    linear.n_v_heads,
                )?;
                Mixer::Linear {
                    qkv,
                    gate,
                    conv_w: f32_tensor(
                        set,
                        &t("ssm_conv1d.weight"),
                        linear.conv_kernel * linear.conv_dim(),
                    )?,
                    dt_bias: f32_tensor(set, &t("ssm_dt.bias"), linear.n_v_heads)?,
                    a: f32_tensor(set, &t("ssm_a"), linear.n_v_heads)?,
                    beta,
                    alpha,
                    norm: f32_tensor(set, &t("ssm_norm.weight"), linear.head_dim)?,
                    out: matrix(set, &t("ssm_out.weight"), linear.value_dim(), n_embd)?,
                }
            } else {
                let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
                // sparse layers carry an indexer; a layer with a ratio but no weights stays limited to the dense range
                let index = match (hp.index, hp.ratios.get(il).copied().unwrap_or(0)) {
                    (Some((heads, dim, _)), r)
                        if r > 0 && set.tensor_info(&t("indexer.q_proj.weight")).is_some() =>
                    {
                        Some(IndexWeights {
                            q_proj: matrix(set, &t("indexer.q_proj.weight"), n_embd, heads * dim)?,
                            k_proj: matrix(set, &t("indexer.k_proj.weight"), n_embd, dim)?,
                            q_norm: f32_tensor(set, &t("indexer.q_norm.weight"), dim)?,
                            k_norm: f32_tensor(set, &t("indexer.k_norm.weight"), dim)?,
                        })
                    }
                    _ => None,
                };
                Mixer::Attn {
                    q: matrix(set, &t("attn_q.weight"), n_embd, 2 * hd * nh)?,
                    k: matrix(set, &t("attn_k.weight"), n_embd, hd * nkv)?,
                    v: matrix(set, &t("attn_v.weight"), n_embd, hd * nkv)?,
                    o: matrix(set, &t("attn_output.weight"), hd * nh, n_embd)?,
                    q_norm: f32_tensor(set, &t("attn_q_norm.weight"), hd)?,
                    k_norm: f32_tensor(set, &t("attn_k_norm.weight"), hd)?,
                    index,
                }
            };
            let ple = match &hp.ple {
                Some(h) if h.layer == il => Some(PleWeights {
                    key: matrix(set, &t("ple_key.weight"), n_embd, dh)?,
                    value: matrix(set, &t("ple_value.weight"), n_embd, n_embd)?,
                    norm_key: f32_tensor(set, &t("ple_norm_key.weight"), dh)?,
                    norm_query: f32_tensor(set, &t("ple_norm_query.weight"), dh)?,
                    norm_conv: f32_tensor(set, &t("ple_norm_conv.weight"), dh)?,
                    conv_w: f32_tensor(set, &t("ple_conv1d.weight"), h.conv_kernel * dh)?,
                }),
                _ => None,
            };
            layers.push(Layer {
                hc_attn: hc_weights(set, &t("hc_attn"), dh, hc_rank, hc, true)?,
                hc_ffn: hc_weights(set, &t("hc_ffn"), dh, hc_rank, hc, true)?,
                mixer,
                moe: MoeWeights {
                    router: matrix(set, &t("ffn_gate_inp.weight"), n_embd, hp.n_expert)?,
                    gate: experts(
                        set,
                        &t("ffn_gate_exps.weight"),
                        n_embd,
                        n_ff_exp,
                        hp.n_expert,
                    )?,
                    up: experts(set, &t("ffn_up_exps.weight"), n_embd, n_ff_exp, hp.n_expert)?,
                    down: experts(
                        set,
                        &t("ffn_down_exps.weight"),
                        n_ff_exp,
                        n_embd,
                        hp.n_expert,
                    )?,
                    sh_gate: matrix(set, &t("ffn_gate_shexp.weight"), n_embd, n_ff_shexp)?,
                    sh_up: matrix(set, &t("ffn_up_shexp.weight"), n_embd, n_ff_shexp)?,
                    sh_down: matrix(set, &t("ffn_down_shexp.weight"), n_ff_shexp, n_embd)?,
                    sh_gate_inp: f32_tensor(set, &t("ffn_gate_inp_shexp.weight"), n_embd)?,
                },
                ple,
            });
        }
        // A sparse layer without indexer weights falls back to dense attention, which is only the layer's masked
        // attention up to *its own* budget `top_k + ratio - 1`. The model-wide limit is therefore the smallest such
        // budget over those layers; with no such layer (or no sparse layer at all) the context is limited only by
        // what the server allows. Taking the largest ratio here would run a small-ratio layer past its budget.
        for (il, l) in layers.iter().enumerate() {
            let Mixer::Attn { index, .. } = &l.mixer else {
                continue;
            };
            let ratio = hp.ratios.get(il).copied().unwrap_or(0);
            if ratio > 0 && index.is_none() {
                let top_k = hp.index.map_or(0, |(_, _, k)| k);
                hp.dense_limit = hp.dense_limit.min(top_k + ratio - 1);
            }
        }
        let rope_sections = read_rope_sections(set, &p("rope.dimension_sections"), hp.head_dim)?;
        // llama.cpp asserts the sections also fit the indexer's query rope (its head dimension) when there is an indexer
        if let Some(sec) = rope_sections {
            let idx_dim = key_u(set, &p("attention.indexer.key_length")).unwrap_or(0);
            let sum: usize = sec.iter().sum();
            if idx_dim > 0 && sum > idx_dim {
                return Err(ModelError::Hparam(format!(
                    "rope.dimension_sections sums to {sum}, more than the indexer key length {idx_dim}"
                )));
            }
        }
        let rope_scaling = read_rope_scaling(set, &p, hp.rope_base)?;
        let plan = Self::build_plan(&layers);
        Ok(Self {
            head: hc_weights(set, "output_hc", dh, hc_rank, hc, false)?,
            hp,
            tok_embd,
            ple_table,
            output,
            layers,
            plan,
            rope_sections,
            rope_scaling,
        })
    }

    /// The per-layer structure as data (S17-R002, pass 6; see [`crate::layer_plan`]): sigmoid-gated delta net or gated
    /// attention (sparse where the layer has indexer weights), hyper-connection residuals, a routed MoE with a shared
    /// expert and its gate, and the PLE block where the layer has one.
    #[must_use]
    pub fn layer_plan(&self) -> lp::LayerPlan {
        self.plan.clone()
    }

    /// Builds the plan from the loaded layers (called once, by `load`).
    fn build_plan(layers: &[Layer<'_>]) -> lp::LayerPlan {
        let layers = layers
            .iter()
            .map(|l| lp::LayerKind {
                mixer: match &l.mixer {
                    Mixer::Linear { .. } => lp::Mixer::Linear { silu_out: false },
                    Mixer::Attn { index, .. } => lp::Mixer::Attention {
                        gated: true,
                        qk_norm: true,
                        bias: false,
                        sparse: index.is_some(),
                    },
                },
                residual: lp::Residual::HyperConnection,
                ffn: lp::Ffn {
                    shared_expert: true,
                    shared_gate: true,
                    dense: false,
                },
                ple: l.ple.is_some(),
            })
            .collect();
        lp::LayerPlan { layers }
    }

    /// A fresh sequence state.
    #[must_use]
    pub fn new_state_with(&self, kv: KvFormat) -> SeqState4 {
        let layers = self
            .layers
            .iter()
            .map(|l| match l.mixer {
                Mixer::Linear { .. } => LayerState::Linear(self.hp.linear.new_state()),
                Mixer::Attn { .. } => LayerState::Attn(KvCache::new(kv)),
            })
            .collect();
        let hist = self.hp.ple.as_ref().map_or(0, |p| {
            (p.conv_kernel - 1) * p.ngram * self.hp.hc * self.hp.n_embd
        });
        SeqState4 {
            pos: 0,
            layers,
            ple_hist: vec![0.0; hist],
            prev: Vec::new(),
        }
    }

    /// A fresh sequence state with full-precision KV.
    #[must_use]
    pub fn new_state(&self) -> SeqState4 {
        self.new_state_with(KvFormat::F32)
    }

    /// The imrope sections (`rope.dimension_sections`) this model was loaded with, `None` when the key is absent.
    /// The device layers take them as they are (spec S19-R093).
    #[must_use]
    pub fn rope_sections(&self) -> Option<Sections> {
        self.rope_sections
    }

    /// The rope scaling the file carries (spec S20), before any flag/config override.
    #[must_use]
    pub fn rope_scaling(&self) -> RopeScaling {
        self.rope_scaling
    }

    set_rope_scaling_fn! {
    /// Replaces the file's rope scaling with the configuration resolved from the flags and the config file
    /// (spec S20). Must be called before any token is run; the MTP draft layer reads the main model's scaling.
    }

    /// For a sparse layer: stores this token's indexer key and returns the cells the query attends (`None` = all).
    fn sparse_cells(
        &self,
        il: usize,
        index: Option<&IndexWeights>,
        cache: &mut KvCache,
        cur: &[f32],
        pos: u32,
        tr: &mut dyn Tracer,
    ) -> Option<Vec<usize>> {
        let (w, (heads, dim, top_k)) = (index?, self.hp.index?);
        let hp = IndexHp {
            n_head: heads,
            dim,
            top_k,
            ratio: self.hp.ratios.get(il).copied().filter(|&r| r > 0)?,
        };
        let rope = RopeCfg {
            n_rot: self.hp.n_rot,
            scaling: self.rope_scaling,
            eps: self.hp.eps,
        };
        cache.index.append(w, &hp, &rope, cur);
        let name = |n: &str| format!("{n}-{il}");
        tr.trace(
            &name("indexer_k_raw"),
            &cache.index.raw[cache.index.raw.len() - dim..],
        );
        tr.trace(&name("indexer_k"), &cache.index.pooled);
        let cells = cache.index.select_with(
            w,
            &hp,
            &rope,
            cur,
            pos as usize,
            self.rope_sections.as_ref(),
            &mut |n, d| tr.trace(&name(n), d),
        );
        if let Some(c) = &cells {
            let as_f32: Vec<f32> = c.iter().map(|&x| x as f32).collect();
            tr.trace(&name("indexer_cells"), &as_f32);
        }
        cells
    }

    /// Hyper-connection read: returns `(mixed [E], inject [H], normed stack [H*E])`.
    pub(crate) fn hc_mix(&self, w: &Hc, res: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (e, h) = (self.hp.n_embd, self.hp.hc);
        let mut xn = vec![0f32; h * e];
        for c in 0..h {
            rms_norm_weighted(
                &res[c * e..(c + 1) * e],
                &w.norm[c * e..(c + 1) * e],
                self.hp.eps,
                &mut xn[c * e..(c + 1) * e],
            );
        }
        let inv = 1.0 / h as f32;
        let mut lo = vec![0f32; self.hp.hc_rank];
        w.down.matvec(&xn, &mut lo);
        lo.iter_mut().for_each(|v| *v = silu(*v * inv));
        let mut gate = vec![0f32; h * e];
        w.up.matvec(&lo, &mut gate);
        let mut mixed = vec![0f32; e];
        for c in 0..h {
            for i in 0..e {
                let g = xn[c * e + i] * sigmoid(gate[c * e + i]);
                if c == 0 {
                    mixed[i] = g;
                } else {
                    mixed[i] += g;
                }
            }
        }
        mixed.iter_mut().for_each(|v| *v *= inv);
        let mut inject = vec![0f32; h];
        if let Some(wi) = &w.inject {
            wi.matvec(&xn, &mut inject);
        }
        (mixed, inject)
    }

    /// Hyper-connection write: adds `block_out` to every stream, weighted per stream by `2 * sigmoid(inject / H)`.
    pub(crate) fn hc_combine(&self, res: &mut [f32], block_out: &[f32], inject: &[f32]) {
        let (e, h) = (self.hp.n_embd, self.hp.hc);
        let inv = 1.0 / h as f32;
        for c in 0..h {
            let w = sigmoid(inject[c] * inv) * 2.0;
            for i in 0..e {
                res[c * e + i] += block_out[i] * w;
            }
        }
    }

    /// The QSA cells layer `il` selects at `pos` from the indexer store the CPU reference already filled (no append):
    /// a device engine uses this to check its own selection against the reference on the same input. `None` means the
    /// context is inside the dense-equivalent budget.
    #[doc(hidden)]
    pub fn select_cells_for(
        &self,
        st: &SeqState4,
        il: usize,
        cur: &[f32],
        pos: u32,
    ) -> Option<Vec<usize>> {
        let layer = self.layers.get(il)?;
        let LayerState::Attn(cache) = st.layers.get(il)? else {
            return None;
        };
        let (w, (heads, dim, top_k)) = match (&layer.mixer, self.hp.index) {
            (Mixer::Attn { index, .. }, Some(hp)) => (index.as_ref()?, hp),
            _ => return None,
        };
        let hp = IndexHp {
            n_head: heads,
            dim,
            top_k,
            ratio: self.hp.ratios.get(il).copied().filter(|&r| r > 0)?,
        };
        let rope = RopeCfg {
            n_rot: self.hp.n_rot,
            scaling: self.rope_scaling,
            eps: self.hp.eps,
        };
        cache.index.select_with(
            w,
            &hp,
            &rope,
            cur,
            pos as usize,
            self.rope_sections.as_ref(),
            &mut |_, _| {},
        )
    }

    /// The stream of `token` (the embedding repeated `hc` times), after layer 0's per-layer-embedding block when layer 0
    /// has one: the first step of [`Self::forward`] (S19-R087 G6a).
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::Unsupported`] when the context outgrows the dense-equivalent window
    /// (both before anything is changed).
    pub fn embed(
        &self,
        st: &mut SeqState4,
        token: u32,
        tracer: Option<&mut dyn Tracer>,
    ) -> Result<Vec<f32>, ModelError> {
        let mut no = NoTrace;
        let tr: &mut dyn Tracer = match tracer {
            Some(t) => t,
            None => &mut no,
        };
        let hp = &self.hp;
        if token as usize >= hp.n_vocab {
            return Err(ModelError::BadToken(token));
        }
        if st.pos as usize + 1 > hp.dense_limit {
            return Err(ModelError::Unsupported(format!(
                "context beyond {} cells needs the sparse (QSA) attention, which is not implemented yet",
                hp.dense_limit
            )));
        }
        let (e, h) = (hp.n_embd, hp.hc);
        let mut x = vec![0f32; e];
        self.tok_embd.row_into(token as usize, &mut x);
        tr.trace("model.input_embed", &x);
        let mut res: Vec<f32> = x.iter().copied().cycle().take(h * e).collect();
        if !self.layers.is_empty() {
            self.ple_for_layer(0, &st.prev, &mut st.ple_hist, token, &mut res, tr);
        }
        Ok(res)
    }

    /// Layer `il`'s per-layer-embedding block on `res`, when the layer has one (the n-gram embedding of `token` is
    /// gathered from `st.prev`; the block updates `st.ple_hist`).
    fn ple_for_layer(
        &self,
        il: usize,
        prev: &[i64],
        hist: &mut [f32],
        token: u32,
        res: &mut [f32],
        tr: &mut dyn Tracer,
    ) {
        if let (Some(w), Some(ph)) = (&self.layers[il].ple, &self.hp.ple)
            && let Some(emb) = self.ple_embedding_after(prev, token)
        {
            self.ple_block(w, ph, hist, &emb, res, tr, il);
        }
    }

    /// Runs the layers in `range` (half-open) on the stream `res` of `token` (S19-R087 G6a). Layer 0's per-layer
    /// embedding is applied by [`Self::embed`], so `forward_layers(0..n)` after it applies each other layer's exactly
    /// once. Does not advance `st.pos`: the caller advances it once per token ([`Self::advance`]).
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    ///
    /// # Panics
    /// If `range` is not inside `0..n_layer`, or `res` is not `hc * n_embd` long.
    pub fn forward_layers(
        &self,
        st: &mut SeqState4,
        res: &mut [f32],
        range: Range<usize>,
        token: u32,
        tracer: Option<&mut dyn Tracer>,
    ) -> Result<(), ModelError> {
        let mut no = NoTrace;
        let tr: &mut dyn Tracer = match tracer {
            Some(t) => t,
            None => &mut no,
        };
        let hp = &self.hp;
        assert!(
            range.start <= range.end && range.end <= hp.n_layer,
            "layer range {range:?} outside 0..{}",
            hp.n_layer
        );
        assert_eq!(res.len(), hp.hc * hp.n_embd, "stream width");
        let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
        let e = hp.n_embd;
        let pos = st.pos;
        // the loop runs over the plan (S17-R002, pass 8); layer 0's per-layer embedding is applied by `embed`, so the
        // PLE hook applies the others (S19-R087 G6a)
        hyper_token_layers(
            &self.plan,
            self,
            e,
            |il, res, tr| {
                if il > 0 {
                    self.ple_for_layer(il, &st.prev, &mut st.ple_hist, token, res, tr);
                }
            },
            &mut st.layers,
            res,
            range,
            |il, state, cur, mixed, tr| match (&self.layers[il].mixer, state) {
                (
                    Mixer::Linear {
                        qkv,
                        gate,
                        conv_w,
                        dt_bias,
                        a,
                        beta,
                        alpha,
                        norm,
                        out,
                    },
                    LayerState::Linear(ls),
                ) => {
                    // the shared delta-net arm (S17-R002) with the sigmoid output gate; the trace-only stages that
                    // `qwen4exp` never traced are dropped here, so its trace names are unchanged
                    let w = LinearWeights {
                        qkv,
                        gate,
                        conv_w,
                        dt_bias,
                        a,
                        beta,
                        alpha,
                        norm,
                        out,
                    };
                    linear_token(
                        &hp.linear,
                        ls,
                        &w,
                        cur,
                        hp.eps,
                        OutGate::Sigmoid,
                        &mut |stage, data| match stage {
                            LinearStage::AlphaSoftplus
                            | LinearStage::QPredelta
                            | LinearStage::KPredelta
                            | LinearStage::VPredelta => {}
                            _ => tr.trace(&format!("{}-{il}", stage.name()), data),
                        },
                        mixed,
                    );
                }
                (
                    Mixer::Attn {
                        q,
                        k,
                        v,
                        o,
                        q_norm,
                        k_norm,
                        index,
                    },
                    LayerState::Attn(cache),
                ) => {
                    // the indexer selection first: `apply_with` does not touch the cache and the indexer store is
                    // separate from the key/value store, so its order against the projections is free (S04-R060).
                    let selected = self.sparse_cells(il, index.as_ref(), cache, cur, pos, tr);
                    let mut att = vec![0f32; hd * nh];
                    attn_token(
                        &AttnWeights {
                            q,
                            k,
                            v,
                            q_norm,
                            k_norm,
                        },
                        &AttnShape {
                            n_head: nh,
                            n_kv_head: nkv,
                            head_dim: hd,
                        },
                        cache,
                        hp.eps,
                        hp.n_rot,
                        self.rope_scaling,
                        cur,
                        pos,
                        self.rope_sections.as_ref(),
                        selected.as_deref(),
                        &mut att,
                    );
                    o.matvec(&att, mixed);
                    tr.trace(&format!("attn_output-{il}"), mixed);
                }
                _ => unreachable!("state kind always matches the layer kind"),
            },
            |il, cur, out| {
                moe_forward(
                    &self.layers[il].moe,
                    cur,
                    hp.n_expert_used,
                    out,
                    &mut |_, _| {},
                );
            },
            tr,
        )
    }

    /// The output norm and the output matrix on the stream after the last layer: the logits (S19-R087 G6a).
    ///
    /// # Errors
    /// [`ModelError::NonFinite`] (the state must then be discarded or restored from a checkpoint).
    pub fn head(
        &self,
        res: &[f32],
        tracer: Option<&mut dyn Tracer>,
    ) -> Result<Vec<f32>, ModelError> {
        let mut no = NoTrace;
        let tr: &mut dyn Tracer = match tracer {
            Some(t) => t,
            None => &mut no,
        };
        let hp = &self.hp;
        let (fin, _) = self.hc_mix(&self.head, res);
        tr.trace("result_norm", &fin);
        let mut logits = vec![0f32; hp.n_vocab];
        self.output.matvec(&fin, &mut logits);
        ensure_finite(&logits, hp.n_layer, "logits")?;
        tr.trace("result_output", &logits);
        Ok(logits)
    }

    /// Moves `st` past `token`: the position, and the n-gram history of the per-layer embedding (S19-R087 G6a). The
    /// last step of [`Self::forward`].
    pub fn advance(&self, st: &mut SeqState4, token: u32) {
        st.pos += 1;
        if let Some(p) = &self.hp.ple {
            st.prev.push(i64::from(token));
            if st.prev.len() > p.ngram - 1 {
                st.prev.remove(0);
            }
        }
    }

    /// Runs one token and returns the logits: [`Self::embed`], [`Self::forward_layers`] over all layers,
    /// [`Self::head`], [`Self::advance`].
    ///
    /// # Errors
    /// [`ModelError::BadToken`]; [`ModelError::Unsupported`] when the context outgrows the dense-equivalent window.
    pub fn forward(
        &self,
        st: &mut SeqState4,
        token: u32,
        tracer: Option<&mut dyn Tracer>,
    ) -> Result<Vec<f32>, ModelError> {
        let mut no = NoTrace;
        let tr: &mut dyn Tracer = match tracer {
            Some(t) => t,
            None => &mut no,
        };
        let mut res = self.embed(st, token, Some(&mut *tr))?;
        self.forward_layers(st, &mut res, 0..self.hp.n_layer, token, Some(&mut *tr))?;
        let logits = self.head(&res, Some(tr))?;
        self.advance(st, token);
        Ok(logits)
    }

    /// Runs a chunk of tokens through the model and returns the logits after the last one. The projections and the
    /// experts see the whole chunk at once (each weight is read once per chunk, not once per token); the recurrent
    /// state, attention and per-layer-embedding steps still run in token order, so the result equals feeding the
    /// tokens one by one bit for bit.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] or [`ModelError::EmptyBatch`] (nothing is consumed);
    /// [`ModelError::Unsupported`] when the chunk would outgrow the dense-equivalent window.
    pub fn forward_batch(
        &self,
        st: &mut SeqState4,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.run_batch(st, tokens, false, None)
    }

    /// As [`Self::forward_batch`], but returns the logits after every token, row after row.
    ///
    /// # Errors
    /// As [`Self::forward_batch`].
    pub fn forward_batch_all(
        &self,
        st: &mut SeqState4,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.run_batch(st, tokens, true, None)
    }

    /// As [`Self::forward_batch_all`], and also returns the main residual streams of every token (S06-R015): row `t`
    /// of the second value is `HC * n_embd` floats, the residual after the last layer for `tokens[t]`, before the
    /// output head. The logits and residuals are bit-identical to those of [`Self::forward_batch_all`] and of
    /// token-by-token feeding.
    ///
    /// # Errors
    /// As [`Self::forward_batch`]; on error the state is unspecified (layers that already ran stay advanced) and
    /// nothing is returned.
    pub fn forward_batch_all_residuals(
        &self,
        st: &mut SeqState4,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let mut residuals = Vec::new();
        let logits = self.run_batch(st, tokens, true, Some(&mut residuals))?;
        Ok((logits, residuals))
    }

    /// As [`Self::forward_batch`] (logits after the last token only), and also returns the residual rows of every
    /// token (S06-R015). Used by prompt prefill of the MTP drafter, which needs every row but only the last logits.
    ///
    /// # Errors
    /// As [`Self::forward_batch`]; on error the state is unspecified (layers that already ran stay advanced) and
    /// nothing is returned.
    pub fn forward_batch_residuals(
        &self,
        st: &mut SeqState4,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let mut residuals = Vec::new();
        let logits = self.run_batch(st, tokens, false, Some(&mut residuals))?;
        Ok((logits, residuals))
    }

    /// `res_out`, when given, receives the residual rows once the whole chunk has succeeded (none otherwise).
    fn run_batch(
        &self,
        st: &mut SeqState4,
        tokens: &[u32],
        all_rows: bool,
        res_out: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>, ModelError> {
        let hp = &self.hp;
        if tokens.is_empty() {
            return Err(ModelError::EmptyBatch);
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= hp.n_vocab) {
            return Err(ModelError::BadToken(bad));
        }
        if st.pos as usize + tokens.len() > hp.dense_limit {
            return Err(ModelError::Unsupported(format!(
                "context beyond {} cells needs the sparse (QSA) attention, which is not implemented yet",
                hp.dense_limit
            )));
        }
        let (t, e, h) = (tokens.len(), hp.n_embd, hp.hc);
        let dh = h * e;
        let t0 = std::time::Instant::now();
        let mut res = vec![0f32; t * dh];
        let mut x = vec![0f32; e];
        for (row, &tok) in res.chunks_mut(dh).zip(tokens) {
            self.tok_embd.row_into(tok as usize, &mut x);
            for stream in row.chunks_mut(e) {
                stream.copy_from_slice(&x);
            }
        }
        // each token's n-gram context is the tokens before it, including those earlier in this chunk
        let mut prev = st.prev.clone();
        let mut ple_embs: Vec<Option<Vec<f32>>> = Vec::with_capacity(t);
        for &tok in tokens {
            ple_embs.push(self.ple_embedding_after(&prev, tok));
            if let Some(p) = &hp.ple {
                prev.push(i64::from(tok));
                if prev.len() > p.ngram - 1 {
                    prev.remove(0);
                }
            }
        }
        // the layer loop runs over the plan (S17-R002, pass 8); the per-layer embedding of each row, the stream reads and
        // writes and the chunk calls are the model's own, as before
        let base = st.pos;
        let mut no = NoTrace;
        let t1 = std::time::Instant::now();
        hyper_batch_layers(
            &self.plan,
            self,
            e,
            t,
            |il, res| {
                if let (Some(w), Some(ph)) = (&self.layers[il].ple, &hp.ple) {
                    for (ti, emb) in ple_embs.iter().enumerate() {
                        if let Some(emb) = emb {
                            self.ple_block(
                                w,
                                ph,
                                &mut st.ple_hist,
                                emb,
                                &mut res[ti * dh..(ti + 1) * dh],
                                &mut no,
                                il,
                            );
                        }
                    }
                }
            },
            &mut st.layers,
            &mut res,
            |il, state, cur, rows, mixed| match (&self.layers[il].mixer, state) {
                (
                    Mixer::Linear {
                        qkv,
                        gate,
                        conv_w,
                        dt_bias,
                        a,
                        beta,
                        alpha,
                        norm,
                        out,
                    },
                    LayerState::Linear(ls),
                ) => {
                    let w = LinearWeights {
                        qkv,
                        gate,
                        conv_w,
                        dt_bias,
                        a,
                        beta,
                        alpha,
                        norm,
                        out,
                    };
                    linear_batch(
                        &hp.linear,
                        ls,
                        &w,
                        cur,
                        rows,
                        hp.eps,
                        OutGate::Sigmoid,
                        mixed,
                    );
                }
                (
                    Mixer::Attn {
                        q,
                        k,
                        v,
                        o,
                        q_norm,
                        k_norm,
                        index,
                    },
                    LayerState::Attn(cache),
                ) => {
                    let (hd, nh, nkv) = (hp.head_dim, hp.n_head, hp.n_head_kv);
                    let mut att = vec![0f32; rows * hd * nh];
                    attn_batch(
                        &AttnWeights {
                            q,
                            k,
                            v,
                            q_norm,
                            k_norm,
                        },
                        &AttnShape {
                            n_head: nh,
                            n_kv_head: nkv,
                            head_dim: hd,
                        },
                        cache,
                        hp.eps,
                        hp.n_rot,
                        self.rope_scaling,
                        cur,
                        rows,
                        base,
                        self.rope_sections.as_ref(),
                        |cache, x, pos| {
                            self.sparse_cells(il, index.as_ref(), cache, x, pos, &mut NoTrace)
                        },
                        &mut att,
                    );
                    o.matmul(&att, rows, mixed);
                }
                _ => unreachable!("state kind always matches the layer kind"),
            },
            |il, cur, rows, out| {
                moe_forward_batch(&self.layers[il].moe, cur, rows, hp.n_expert_used, out);
            },
        )?;
        let t2 = std::time::Instant::now();
        let first = if all_rows { 0 } else { t - 1 };
        let rows = t - first;
        let mut fin = vec![0f32; rows * e];
        for (f, r) in fin.chunks_mut(e).zip(res[first * dh..].chunks(dh)) {
            f.copy_from_slice(&self.hc_mix(&self.head, r).0);
        }
        let mut logits = vec![0f32; rows * hp.n_vocab];
        if rows == 1 {
            self.output.matvec(&fin, &mut logits);
        } else {
            self.output.matmul(&fin, rows, &mut logits);
        }
        crate::phases::record(crate::phases::CpuPhase::Embed, (t1 - t0).as_secs_f64());
        crate::phases::record(crate::phases::CpuPhase::Layers, (t2 - t1).as_secs_f64());
        crate::phases::record(crate::phases::CpuPhase::Head, t2.elapsed().as_secs_f64());
        ensure_finite(&logits, hp.n_layer, "logits")?;
        if let Some(out) = res_out {
            *out = res;
        }
        st.pos += t as u32;
        st.prev = prev;
        Ok(logits)
    }

    /// The gathered n-gram embedding for `token` (`n_embd` values), or `None` without a PLE block.
    fn ple_embedding(&self, st: &SeqState4, token: u32) -> Option<Vec<f32>> {
        self.ple_embedding_after(&st.prev, token)
    }

    /// The per-layer-embedding input of `token` after the tokens of `st`: the `n_embd` values the block's key and value
    /// projections read, or `None` without a PLE block. The device's PLE block takes it as its input (spec S19-R097);
    /// the host computes it before [`Self::advance`] moves `st` past `token`.
    #[must_use]
    pub fn ple_embedding_for(&self, st: &SeqState4, token: u32) -> Option<Vec<f32>> {
        self.ple_embedding(st, token)
    }

    /// `(hits, misses)` of the PLE row cache when `STRATA_PLE_STREAM`/`PleStream` is on, `None` when the table is in
    /// its default page-cached mode or the model has no PLE block. Each miss is one row read from the file.
    #[must_use]
    pub fn ple_cache_stats(&self) -> Option<(u64, u64)> {
        self.ple_table.as_ref()?.cache_stats()
    }

    /// As [`Self::ple_embedding`], with the previous tokens given explicitly (a batch advances them itself).
    fn ple_embedding_after(&self, prev: &[i64], token: u32) -> Option<Vec<f32>> {
        let (p, table) = (self.hp.ple.as_ref()?, self.ple_table.as_ref()?);
        let mut ctx = vec![i64::from(token)];
        let mut cut = false;
        for s in 1..p.ngram {
            let raw = if s <= prev.len() {
                prev[prev.len() - s]
            } else {
                -1
            };
            cut = cut || raw < 0 || raw == p.eos;
            ctx.push(if cut { p.eos } else { raw });
        }
        // the table row of every head, in head order
        let mut rows = Vec::with_capacity(p.n_heads());
        for n in 2..=p.ngram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(p.multipliers[0]);
            for (c, m) in ctx.iter().zip(&p.multipliers).take(n).skip(1) {
                mixed ^= (*c as u64).wrapping_mul(*m);
            }
            for g in 0..p.heads_per_ngram {
                let head = (n - 2) * p.heads_per_ngram + g;
                rows.push((mixed % p.vocab_sizes[head] + p.offsets[head]) as usize);
            }
        }
        let mut emb = vec![0f32; rows.len() * p.row_dim];
        if table.stream {
            // A streamed row not in the page cache is a storage read: one after another the token's rows would cost one
            // storage latency each, with a one-token decode's device idle behind them (Q1 in
            // `ai-docs/research/qwen4exp-ssd-queue.md`), so those go to the pool together (they cost about one). S19-R166:
            // the rows in memory are read first, inline (~1.3 us each: a decode token's cached rows took ~28 us inline
            // against ~65 us through the pool). Each row lands in its own head's slice: the same bytes.
            use rayon::prelude::*;
            let pending: Vec<bool> = emb
                .chunks_mut(p.row_dim)
                .zip(&rows)
                .map(|(out, &r)| !table.row_read(r, out, false))
                .collect();
            if pending.contains(&true) {
                emb.par_chunks_mut(p.row_dim)
                    .zip(rows.par_iter())
                    .zip(pending.par_iter())
                    .filter(|(_, todo)| **todo)
                    .for_each(|((out, &r), _)| table.row_into(r, out));
            }
        } else {
            for (out, &r) in emb.chunks_mut(p.row_dim).zip(&rows) {
                table.row_into(r, out);
            }
        }
        Some(emb)
    }

    /// The per-layer-embedding block: gates a token-specific value into every stream, adds a dilated causal convolution.
    #[allow(clippy::too_many_arguments)]
    fn ple_block(
        &self,
        w: &PleWeights,
        p: &PleHp,
        hist: &mut [f32],
        emb: &[f32],
        res: &mut [f32],
        tr: &mut dyn Tracer,
        il: usize,
    ) {
        let (e, h) = (self.hp.n_embd, self.hp.hc);
        let dh = h * e;
        let (mut key, mut value) = (vec![0f32; dh], vec![0f32; e]);
        w.key.matvec(emb, &mut key);
        w.value.matvec(emb, &mut value);
        let grouped = |x: &[f32], g: &[f32]| -> Vec<f32> {
            let mut out = vec![0f32; dh];
            for c in 0..h {
                rms_norm_weighted(
                    &x[c * e..(c + 1) * e],
                    &g[c * e..(c + 1) * e],
                    self.hp.eps,
                    &mut out[c * e..(c + 1) * e],
                );
            }
            out
        };
        let key = grouped(&key, &w.norm_key);
        let query = grouped(res, &w.norm_query);
        let scale = 1.0 / (e as f32).sqrt();
        let mut gated = vec![0f32; dh];
        let mut gates = Vec::with_capacity(h);
        for c in 0..h {
            let s = crate::ops::dot(&key[c * e..(c + 1) * e], &query[c * e..(c + 1) * e]) * scale;
            let mag = s.abs().max(1e-6).sqrt();
            let sign = if s > 0.0 {
                1.0
            } else if s < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = sigmoid(sign * mag);
            gates.push(gate);
            for i in 0..e {
                gated[c * e + i] = value[i] * gate;
            }
        }
        tr.trace(&format!("ple_gate-{il}"), &gates);
        tr.trace(&format!("ple_gated_value-{il}"), &gated);
        let normalized = grouped(&gated, &w.norm_conv);
        // dilated depthwise causal convolution over the carried history: out[c] = sum_k w[k][c] * x[t - (K-1-k)*dil]
        let (kern, dil) = (p.conv_kernel, p.ngram);
        let hist_cols = (kern - 1) * dil;
        let mut conv = vec![0f32; dh];
        for k in 0..kern {
            let back = (kern - 1 - k) * dil; // columns back from the current one
            for ch in 0..dh {
                let xv = if back == 0 {
                    normalized[ch]
                } else {
                    hist[(hist_cols - back) * dh + ch]
                };
                // weights are stored [kernel][channel]-major: ple_conv1d dims [kernel, dh] -> index ch*kernel + k
                conv[ch] += w.conv_w[ch * kern + k] * xv;
            }
        }
        // shift the history and append the current column
        hist.copy_within(dh.., 0);
        let tail = (hist_cols - 1) * dh;
        hist[tail..tail + dh].copy_from_slice(&normalized);
        conv.iter_mut().for_each(|v| *v = silu(*v));
        tr.trace(&format!("ple_conv_out-{il}"), &conv);
        for i in 0..dh {
            res[i] += gated[i] + conv[i];
        }
    }
}

/// A point of a qwen4exp sequence to roll back to (spec S06-R004).
#[derive(Clone)]
pub struct Checkpoint4 {
    pos: u32,
    layers: Vec<crate::model::LayerCheckpoint>,
    ple_hist: Vec<f32>,
    prev: Vec<i64>,
}

impl SeqState4 {
    /// Notes the current point (recurrent and PLE state are copied; KV cells are not).
    #[must_use]
    pub fn checkpoint(&self) -> Checkpoint4 {
        Checkpoint4 {
            pos: self.pos,
            layers: self.layers.iter().map(LayerState::checkpoint).collect(),
            ple_hist: self.ple_hist.clone(),
            prev: self.prev.clone(),
        }
    }

    /// Rolls back to `ck`, taken from this sequence earlier.
    pub fn restore(&mut self, ck: &Checkpoint4) {
        self.pos = ck.pos;
        self.ple_hist.clone_from(&ck.ple_hist);
        self.prev.clone_from(&ck.prev);
        for (l, c) in self.layers.iter_mut().zip(&ck.layers) {
            l.restore(c);
        }
    }

    /// Approximate heap bytes held (what a cached copy costs).
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(LayerState::bytes).sum::<usize>()
            + self.ple_hist.len() * 4
            + self.prev.len() * 8
    }

    /// Heap bytes of the attention KV the sequence holds (keys, values and indexer keys of its attention layers, the
    /// cells written so far), by the same rule as `SeqState::kv_bytes` (S23-R018 `kv_bytes`). The delta-net state, the
    /// PLE history and the n-gram ring are not counted. A layer the sequence does not hold (a device layer's empty
    /// placeholder in a split tail) counts 0.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        crate::model::kv_bytes(&self.layers)
    }
}
