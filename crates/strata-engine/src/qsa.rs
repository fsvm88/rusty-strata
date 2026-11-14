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

impl IndexHp {
    /// Cells attended once the context outgrows the budget. Saturating so a shape built outside the validated load
    /// path cannot overflow (the load rejects a hostile pair, S17-R003).
    #[must_use]
    pub fn width(&self) -> usize {
        self.top_k.saturating_add(self.ratio).saturating_sub(1)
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

#[cfg(test)]
mod tests {
    use super::selection;

    #[test]
    fn the_best_blocks_fill_the_budget_in_ascending_cell_order() {
        // 4 complete blocks of 4 cells, a budget of 8 cells: the two highest scores win
        let cells = selection(&[1.0, 5.0, 0.5, 3.0], 16, 4, 8);
        assert_eq!(cells, vec![4, 5, 6, 7, 12, 13, 14, 15]);
        // the incomplete tail (cells 12..15 here) is always visible and counts against the budget; the one cell left
        // in the budget comes from the next-best block (block 0)
        let cells = selection(&[1.0, 5.0, 0.5], 15, 4, 8);
        assert_eq!(cells, vec![0, 4, 5, 6, 7, 12, 13, 14]);
    }

    #[test]
    fn a_nan_score_never_displaces_a_finite_block() {
        // with NaN compared as "equal" the sort order would be unspecified; it must sort last
        let cells = selection(&[f32::NAN, 5.0, 0.5, 3.0], 16, 4, 8);
        assert_eq!(cells, vec![4, 5, 6, 7, 12, 13, 14, 15]);
        // all scores unusable: still deterministic (the lowest block indices)
        let cells = selection(&[f32::NAN, f32::NAN], 8, 4, 4);
        assert_eq!(cells, vec![0, 1, 2, 3]);
        // an infinite score is a real score, and sorts above every finite one
        let cells = selection(&[f32::INFINITY, 5.0], 8, 4, 4);
        assert_eq!(cells, vec![0, 1, 2, 3]);
        let cells = selection(&[f32::NEG_INFINITY, 5.0], 8, 4, 4);
        assert_eq!(cells, vec![4, 5, 6, 7]);
    }

    #[test]
    fn a_shape_outside_the_loader_cannot_panic() {
        // `IndexHp::width` is saturating and the loader rejects these, but the function is public and is the host
        // reference the device kernels are checked against
        assert_eq!(selection(&[1.0, 2.0, 3.0], 15, 4, 2), vec![12, 13, 14]);
        assert_eq!(
            selection(&[1.0], 16, 4, 8),
            vec![4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        assert_eq!(selection(&[1.0], 4, 0, 4), vec![0, 1, 2, 3]);
        assert!(selection(&[], 0, 4, 4).is_empty());
    }
}
