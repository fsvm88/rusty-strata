//! QSA: the sparse-attention cell selection of `qwen4exp` (spec S04-R060, "lightning indexer").
//!
//! Each attention layer with a compress ratio `r > 0` keeps one raw indexer key per cell. Every complete block of `r`
//! consecutive cells is pooled (mean), normalised and rotated once. A query scores each complete past block as
//! `sum over heads of relu(q_head . pooled_block)`; the incomplete tail is always visible; the best blocks fill a
//! budget of `top_k + r - 1` cells. While the context is no longer than that budget every cell is selected and the
//! layer is plain dense attention. Single text sequence with contiguous positions only (other cases are open in the
//! spec).

use crate::blocks::norm_rope_heads;
use crate::linear::Matrix;
use crate::ops::dot;
use crate::rope::{RopeScaling, Sections};

/// Indexer shape.
#[derive(Debug, Clone, Copy)]
pub struct IndexHp {
    /// Indexer heads.
    pub n_head: usize,
    /// Indexer key length.
    pub dim: usize,
    /// Cell budget in whole blocks of cells (`top_k + ratio - 1` cells are attended).
    pub top_k: usize,
    /// Cells per block.
    pub ratio: usize,
}

impl IndexHp {
    /// Cells attended once the context outgrows the budget.
    #[must_use]
    pub fn width(&self) -> usize {
        self.top_k + self.ratio - 1
    }
}

/// The cell set a query selects from `scores` (one per complete block): the incomplete tail is always visible, then
/// the best complete blocks fill the `top_k + ratio - 1` cell budget, the last block contributing a partial slice when
/// the budget does not end on a block boundary. Ascending. Ties keep the lower block first (ggml leaves them
/// unspecified). The HIP host reference path calls this; the device kernels reproduce its order (S19-R111).
#[must_use]
pub fn selection(scores: &[f32], n_cells: usize, ratio: usize, width: usize) -> Vec<usize> {
    let tail_start = n_cells / ratio * ratio;
    let n_blocks = tail_start / ratio;
    let mut order: Vec<usize> = (0..n_blocks).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let budget = width - (n_cells - tail_start);
    let (whole, rest) = (budget / ratio, budget % ratio);
    let mut cells: Vec<usize> = (tail_start..n_cells).collect();
    for &b in &order[..whole] {
        cells.extend(b * ratio..(b + 1) * ratio);
    }
    if rest > 0 {
        let b = order[whole];
        cells.extend(b * ratio..b * ratio + rest);
    }
    cells.sort_unstable();
    cells
}

/// One layer's indexer weights.
pub struct IndexWeights<'a> {
    /// Query projection `[n_embd] -> [n_head * dim]`.
    pub q_proj: Matrix<'a>,
    /// Key projection `[n_embd] -> [dim]`.
    pub k_proj: Matrix<'a>,
    /// Query norm gamma `[dim]`.
    pub q_norm: Vec<f32>,
    /// Pooled-key norm gamma `[dim]`.
    pub k_norm: Vec<f32>,
}

/// Rope settings shared with the attention layers.
#[derive(Debug, Clone, Copy)]
pub struct RopeCfg {
    /// Rotated dimensions per head.
    pub n_rot: usize,
    /// The resolved rope scaling (spec S20); `none` is the trained rotation.
    pub scaling: RopeScaling,
    /// RMS epsilon.
    pub eps: f32,
}

/// Per-sequence indexer state of one layer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IndexCache {
    /// Key length (0 until the first key).
    pub dim: usize,
    /// Cells per block (0 until the first key).
    pub ratio: usize,
    /// Raw keys, `[cell][dim]`.
    pub raw: Vec<f32>,
    /// Pooled, normalised, rotated keys of the complete blocks, `[block][dim]`.
    pub pooled: Vec<f32>,
}

impl IndexCache {
    /// Cells with a key.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.raw.len().checked_div(self.dim).unwrap_or(0)
    }

    /// Heap bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        (self.raw.len() + self.pooled.len()) * 4
    }

    /// Drops everything after the first `cells` cells (rollback).
    pub fn truncate(&mut self, cells: usize) {
        if self.dim == 0 {
            return;
        }
        self.raw.truncate(cells * self.dim);
        self.pooled.truncate(cells / self.ratio * self.dim);
    }

    /// Adds the key of the next cell (`cur` is the layer input of that token); pools the block it completes.
    pub fn append(&mut self, w: &IndexWeights, hp: &IndexHp, rope: &RopeCfg, cur: &[f32]) {
        (self.dim, self.ratio) = (hp.dim, hp.ratio);
        let mut k = vec![0f32; hp.dim];
        w.k_proj.matvec(cur, &mut k);
        self.raw.extend_from_slice(&k);
        let cells = self.cells();
        if cells.is_multiple_of(hp.ratio) {
            let block = cells / hp.ratio - 1;
            let first = block * hp.ratio;
            // mean over the block's keys: slices added in order, then scaled
            let mut pooled = self.raw[first * hp.dim..(first + 1) * hp.dim].to_vec();
            for i in 1..hp.ratio {
                for (p, &r) in pooled
                    .iter_mut()
                    .zip(&self.raw[(first + i) * hp.dim..(first + i + 1) * hp.dim])
                {
                    *p += r;
                }
            }
            let scale = 1.0 / hp.ratio as f32;
            pooled.iter_mut().for_each(|p| *p *= scale);
            // Keys use every track at the block's first position (llama.cpp `set_input_qsa`: for text blocks all four
            // rows of `blk_pos` are the block index), so no extra-track rule applies to them.
            let normed = norm_rope_heads(
                &pooled,
                &w.k_norm,
                rope.eps,
                hp.dim,
                rope.n_rot,
                first as u32,
                &rope.scaling,
                None,
            );
            self.pooled.extend_from_slice(&normed);
        }
    }

    /// The cells the query at position `pos` attends, ascending, or `None` for all of them (the context fits the
    /// budget). Call after [`Self::append`] for this token.
    #[must_use]
    pub fn select(
        &self,
        w: &IndexWeights,
        hp: &IndexHp,
        rope: &RopeCfg,
        cur: &[f32],
        pos: usize,
        trace: &mut dyn FnMut(&str, &[f32]),
    ) -> Option<Vec<usize>> {
        self.select_with(w, hp, rope, cur, pos, None, trace)
    }

    /// As [`Self::select`], with the model's imrope `sections` for the query rotation (llama.cpp rotates the indexer
    /// query with `inp_pos`, which is 0 on the extra track for text). `None` is [`Self::select`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn select_with(
        &self,
        w: &IndexWeights,
        hp: &IndexHp,
        rope: &RopeCfg,
        cur: &[f32],
        pos: usize,
        sections: Option<&Sections>,
        trace: &mut dyn FnMut(&str, &[f32]),
    ) -> Option<Vec<usize>> {
        let (r, n_cells, width) = (hp.ratio, pos + 1, hp.width());
        if n_cells <= width {
            return None;
        }
        let mut q = vec![0f32; hp.n_head * hp.dim];
        w.q_proj.matvec(cur, &mut q);
        let qn = norm_rope_heads(
            &q,
            &w.q_norm,
            rope.eps,
            hp.dim,
            rope.n_rot,
            pos as u32,
            &rope.scaling,
            sections,
        );
        trace("indexer_q", &qn);
        // the incomplete tail is always visible; complete blocks before it compete
        let tail_start = n_cells / r * r;
        let n_blocks = tail_start / r;
        let score = |b: usize| -> f32 {
            let key = &self.pooled[b * hp.dim..(b + 1) * hp.dim];
            let mut sum = 0f32;
            for (h, qh) in qn.chunks(hp.dim).enumerate() {
                let s = dot(qh, key).max(0.0);
                sum = if h == 0 { s } else { sum + s };
            }
            sum
        };
        let scores: Vec<f32> = (0..n_blocks).map(score).collect();
        trace("indexer_score", &scores);
        Some(selection(&scores, n_cells, r, width))
    }
}
