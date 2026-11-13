//! The QSA cell-selection reference (spec S19-R111): the host path the device kernels reproduce.

/// The cell set a query selects from `scores` (one per complete block): the incomplete tail is always visible, then
/// the best complete blocks fill the `top_k + ratio - 1` cell budget, the last block contributing a partial slice when
/// the budget does not end on a block boundary. Ascending. Ties keep the lower block first (ggml leaves them
/// unspecified). The HIP host reference path calls this; the device kernels reproduce its order (S19-R111).
#[must_use]
pub fn selection(scores: &[f32], n_cells: usize, ratio: usize, width: usize) -> Vec<usize> {
    // a shape built outside the validated load path must not panic: ratio 0 has no blocks, and a score list shorter
    // than the complete-block count can only describe the blocks it carries
    if ratio == 0 {
        return (0..n_cells).collect();
    }
    let n_blocks = (n_cells / ratio).min(scores.len());
    let tail_start = n_blocks * ratio;
    let mut order: Vec<usize> = (0..n_blocks).collect();
    order.sort_by(|&a, &b| {
        // A NaN score (a bad weight or input) never beats a real one: it sorts last, so the selection stays
        // deterministic instead of depending on the sort's treatment of incomparable values. The layer output is
        // checked by `ensure_finite` further down either way.
        let (sa, sb) = (scores[a], scores[b]);
        let cmp = match (sa.is_nan(), sb.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal),
        };
        cmp.then(a.cmp(&b))
    });
    // the incomplete tail (and any block without a score) is always visible and counts against the budget
    let budget = width.saturating_sub(n_cells - tail_start);
    let (whole, rest) = (budget / ratio, budget % ratio);
    let whole = whole.min(order.len());
    let mut cells: Vec<usize> = (tail_start..n_cells).collect();
    for &b in &order[..whole] {
        cells.extend(b * ratio..(b + 1) * ratio);
    }
    if rest > 0 && whole < order.len() {
        let b = order[whole];
        cells.extend(b * ratio..b * ratio + rest);
    }
    cells.sort_unstable();
    cells
}

#[cfg(test)]
mod tests {
    use super::selection;

    #[test]
    fn the_best_blocks_fill_the_budget_in_ascending_cell_order() {
        let cells = selection(&[1.0, 5.0, 0.5, 3.0], 16, 4, 8);
        assert_eq!(cells, vec![4, 5, 6, 7, 12, 13, 14, 15]);
        let cells = selection(&[1.0, 5.0, 0.5], 15, 4, 8);
        assert_eq!(cells, vec![0, 4, 5, 6, 7, 12, 13, 14]);
    }

    #[test]
    fn a_nan_score_never_displaces_a_finite_block() {
        let cells = selection(&[f32::NAN, 5.0, 0.5, 3.0], 16, 4, 8);
        assert_eq!(cells, vec![4, 5, 6, 7, 12, 13, 14, 15]);
        let cells = selection(&[f32::NAN, f32::NAN], 8, 4, 4);
        assert_eq!(cells, vec![0, 1, 2, 3]);
        let cells = selection(&[f32::INFINITY, 5.0], 8, 4, 4);
        assert_eq!(cells, vec![0, 1, 2, 3]);
        let cells = selection(&[f32::NEG_INFINITY, 5.0], 8, 4, 4);
        assert_eq!(cells, vec![4, 5, 6, 7]);
    }

    #[test]
    fn a_shape_outside_the_loader_cannot_panic() {
        assert_eq!(selection(&[1.0, 2.0, 3.0], 15, 4, 2), vec![12, 13, 14]);
        assert_eq!(
            selection(&[1.0], 16, 4, 8),
            vec![4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        );
        assert_eq!(selection(&[1.0], 4, 0, 4), vec![0, 1, 2, 3]);
        assert!(selection(&[], 0, 4, 4).is_empty());
    }
}
