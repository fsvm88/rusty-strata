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
pub use strata_reference::qsa::selection;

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

/// Cells attended once the context outgrows the budget: `top_k`, and the rest of a block that is not whole yet. Saturating so a shape
/// built outside the validated load path cannot overflow (the load rejects a hostile pair, S17-R003).
pub(crate) fn width(top_k: usize, ratio: usize) -> usize {
    top_k.saturating_add(ratio).saturating_sub(1)
}

impl IndexHp {
    /// Cells attended once the context outgrows the budget.
    #[must_use]
    pub fn width(&self) -> usize {
        width(self.top_k, self.ratio)
    }

    /// Of a chunk of `n` tokens at `pos0`, the leading rows that attend to every cell; the others select.
    #[must_use]
    pub fn dense_rows(&self, pos0: usize, n: usize) -> usize {
        self.width().saturating_sub(pos0).min(n)
    }

    /// Complete blocks in a cache of `cells` cells (none for a zero ratio, which the load refuses).
    #[must_use]
    pub fn blocks(&self, cells: usize) -> usize {
        cells.checked_div(self.ratio).unwrap_or(0)
    }

    /// Values of the raw and of the pooled keys that a cache of `cells` cells keeps.
    #[must_use]
    pub fn key_lens(&self, cells: usize) -> (usize, usize) {
        (cells * self.dim, self.blocks(cells) * self.dim)
    }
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

    /// Drops everything after the first `cells` cells (rollback). A zero width or ratio (an empty cache, or a shape
    /// built outside the validated load path) is a no-op: both divide below.
    pub fn truncate(&mut self, cells: usize) {
        if self.dim == 0 || self.ratio == 0 {
            return;
        }
        self.raw.truncate(cells * self.dim);
        self.pooled.truncate(cells / self.ratio * self.dim);
    }

    /// Adds the key of the next cell (`cur` is the layer input of that token); pools the block it completes.
    ///
    /// A zero width or ratio is a no-op: the validated load path refuses both (S17-R003), and the public constructor can
    /// build them, so this must not divide by zero.
    pub fn append(&mut self, w: &IndexWeights, hp: &IndexHp, rope: &RopeCfg, cur: &[f32]) {
        if hp.dim == 0 || hp.ratio == 0 {
            return;
        }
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
        // a zero ratio divides below; the validated load path refuses it, but `IndexHp` is public
        if n_cells <= width || hp.dim == 0 || r == 0 {
            return None;
        }
        // a caller that did not append the cells before `pos` (or a restored placeholder whose keys were dropped) has
        // no pooled blocks to score: fall back to the dense attention instead of indexing past the store
        if self.pooled.len() / hp.dim < n_cells / r {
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

// `selection` is `strata_reference::qsa::selection` re-exported; its unit tests live with the implementation

#[cfg(test)]
mod geometry_tests {
    use super::IndexHp;

    // covers S19-R123
    #[test]
    fn a_chunk_is_dense_up_to_the_window_and_blocks_are_whole() {
        let g = |top_k, ratio| IndexHp {
            n_head: 2,
            dim: 8,
            top_k,
            ratio,
        };
        let four = g(16, 4);
        assert_eq!(four.width(), 19);
        for (pos0, n, dense) in [
            (0, 5, 5),
            (14, 5, 5),
            (15, 5, 4),
            (18, 5, 1),
            (19, 5, 0),
            (90, 5, 0),
        ] {
            assert_eq!(four.dense_rows(pos0, n), dense, "{pos0}");
        }
        for (cells, blocks) in [(0, 0), (3, 0), (4, 1), (7, 1), (8, 2)] {
            assert_eq!(four.blocks(cells), blocks);
            assert_eq!(four.key_lens(cells), (cells * 8, blocks * 8));
        }
        assert_eq!((g(0, 0).width(), g(0, 0).blocks(9)), (0, 0));
        assert_eq!(g(usize::MAX, 4).width(), usize::MAX - 1);
    }
}
