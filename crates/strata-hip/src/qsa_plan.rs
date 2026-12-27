//! The index arithmetic of the sparse attention's indexer (S04-R060), apart from the launches that use it: a block is `ratio` consecutive
//! cells, and the cells past the last whole block are the tail.
use std::ops::Range;

use crate::HipError;

/// The blocks that `n` more cells complete after `pos0` cached ones; empty when they end inside a block.
///
/// # Errors
/// [`HipError::Invalid`] when the last cell does not fit the kernels' `i32`.
pub(crate) fn completed_blocks(
    pos0: usize,
    n: usize,
    ratio: usize,
) -> Result<Range<usize>, HipError> {
    if ratio == 0 || n == 0 {
        return Ok(0..0);
    }
    let end = pos0
        .checked_add(n)
        .filter(|&e| i32::try_from(e).is_ok())
        .ok_or_else(|| HipError::Invalid(format!("indexer chunk of {n} cells from {pos0}")))?;
    Ok(pos0 / ratio..end / ratio)
}

/// How a query spends its `width` cells: the tail first, then the best blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Budget {
    /// Whole blocks among the cells, each with a score.
    pub(crate) blocks: usize,
    /// Cells past the last whole block, always visible.
    pub(crate) tail: usize,
    /// Cells left for the blocks.
    pub(crate) cells: usize,
    /// The best blocks that are visible whole.
    pub(crate) whole: usize,
    /// Cells visible of the block after those.
    pub(crate) rest: usize,
}

/// The [`Budget`] of a query that sees `n_cells` cells.
///
/// # Errors
/// [`HipError::Invalid`] when there is nothing to select (`n_cells <= width`), the ratio is zero, the tail alone is wider than `width`,
/// or the budget is not used up inside the blocks.
pub(crate) fn budget(n_cells: usize, ratio: usize, width: usize) -> Result<Budget, HipError> {
    let refuse = |why: &str| Err(HipError::Invalid(why.into()));
    if ratio == 0 || n_cells <= width {
        return refuse("QSA selection needs a ratio and more cells than the width");
    }
    let (blocks, tail) = (n_cells / ratio, n_cells % ratio);
    let Some(cells) = width.checked_sub(tail) else {
        return refuse("QSA width below the tail");
    };
    let (whole, rest) = (cells / ratio, cells % ratio);
    if whole >= blocks {
        return refuse("QSA budget reaches past the blocks");
    }
    Ok(Budget {
        blocks,
        tail,
        cells,
        whole,
        rest,
    })
}

#[cfg(test)]
mod tests {
    use super::{Budget, budget, completed_blocks};

    #[test]
    fn a_block_is_completed_by_its_last_cell() {
        for ratio in 1..=5 {
            for pos0 in 0..12 {
                for n in 0..12 {
                    // the counts of cells on the way that end a block
                    let ends = (pos0 + 1..=pos0 + n).filter(|c| c % ratio == 0);
                    let want: Vec<usize> = ends.map(|c| c / ratio - 1).collect();
                    let got = completed_blocks(pos0, n, ratio).unwrap();
                    assert_eq!(got.collect::<Vec<_>>(), want, "{pos0} + {n} by {ratio}");
                }
            }
        }
        assert!(completed_blocks(5, 3, 0).unwrap().is_empty());
        let max = i32::MAX as usize;
        assert_eq!(completed_blocks(max - 1, 1, 1).unwrap(), max - 1..max);
        assert!(completed_blocks(max, 1, 1).is_err());
        assert!(completed_blocks(usize::MAX, 1, 4).is_err());
    }

    #[test]
    fn the_budget_is_what_the_reference_selection_shows() {
        for ratio in 1..=5 {
            for n_cells in 1..24 {
                for width in 0..24 {
                    let Ok(b) = budget(n_cells, ratio, width) else {
                        // refused: nothing to select, or a tail wider than the width
                        assert!(n_cells <= width || n_cells % ratio > width);
                        continue;
                    };
                    assert_eq!(b.blocks * ratio + b.tail, n_cells);
                    // falling scores: the best blocks are the first ones
                    let scores: Vec<f32> = (0..b.blocks).map(|i| -(i as f32)).collect();
                    let cells = strata_reference::qsa::selection(&scores, n_cells, ratio, width);
                    let first = b.whole * ratio + b.rest;
                    let want: Vec<usize> = (0..first).chain(n_cells - b.tail..n_cells).collect();
                    assert_eq!(cells, want, "{n_cells} cells by {ratio}, width {width}");
                    assert_eq!((first, first + b.tail), (b.cells, width));
                }
            }
        }
    }

    #[test]
    fn a_budget_that_cannot_be_spent_is_refused() {
        let b = budget(15, 4, 8).unwrap();
        let want = Budget {
            blocks: 3,
            tail: 3,
            cells: 5,
            whole: 1,
            rest: 1,
        };
        assert_eq!(b, want);
        for (n_cells, ratio, width) in [(8, 4, 8), (7, 4, 8), (9, 0, 8), (15, 4, 2)] {
            assert!(
                budget(n_cells, ratio, width).is_err(),
                "{n_cells} {ratio} {width}"
            );
        }
    }
}
