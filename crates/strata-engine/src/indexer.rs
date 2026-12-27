//! The lightning indexer of `deepseek32`, `deepseek4`, `deepseek41` and `nemochonk`: a small attention without a softmax that says which
//! cells or blocks the real one reads.
use crate::deepseek2::partial_sort_top_k;
use crate::ops::dot;

/// What the head weights are multiplied by.
pub(crate) fn weight_scale(dim: usize, heads: usize) -> f32 {
    1.0 / ((dim * heads) as f32).sqrt()
}

/// The score of `key`: over the heads, in order, the positive part of its product with the head's query in `q`, times the head's weight.
#[inline]
pub(crate) fn score(q: &[f32], weights: &[f32], key: &[f32]) -> f32 {
    let mut sum = 0f32;
    for (q, &w) in q.chunks_exact(key.len()).zip(weights) {
        sum += dot(q, key).max(0.0) * w;
    }
    sum
}

/// The `k` best of `n` places in ascending order; all of them, without a score, when there are no more. Which of equal scores stay is
/// llama.cpp's choice ([`partial_sort_top_k`]).
pub(crate) fn best(n: usize, k: usize, score: impl Fn(usize) -> f32) -> Vec<usize> {
    if n <= k {
        return (0..n).collect();
    }
    let scores: Vec<f32> = (0..n).map(score).collect();
    let mut best = partial_sort_top_k(&scores, k);
    best.sort_unstable();
    best
}

/// Level one of the two-level choice of `deepseek41`: of the groups of `size` rows, the `keep` whose best row scores highest, the group of
/// the newest row always among them. `None` without a row.
pub(crate) fn best_groups(scores: &[f32], size: usize, keep: usize) -> Option<Vec<usize>> {
    let mut groups: Vec<f32> = scores
        .chunks(size)
        .map(|g| g.iter().copied().fold(f32::NEG_INFINITY, f32::max))
        .collect();
    *groups.last_mut()? += 1e30;
    Some(partial_sort_top_k(&groups, keep.min(groups.len())))
}

/// Level two: only rows inside the kept groups compete.
pub(crate) fn drop_other_groups(scores: &mut [f32], size: usize, kept: &[usize]) {
    for (g, rows) in scores.chunks_mut(size).enumerate() {
        if !kept.contains(&g) {
            rows.fill(f32::NEG_INFINITY);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{best, best_groups, drop_other_groups, score, weight_scale};

    #[test]
    fn only_heads_that_agree_with_the_key_count() {
        // head 0: 1*3 + 2*4 = 11; head 1: -3
        let q = [1.0f32, 2.0, -1.0, 0.0];
        assert_eq!(score(&q, &[0.5, 100.0], &[3.0, 4.0]), 5.5);
        assert_eq!(score(&q, &[0.5, 100.0], &[-3.0, -4.0]), 300.0);
        assert_eq!(score(&q, &[0.5, 100.0], &[0.0, -1.0]), 0.0);
        assert_eq!(weight_scale(8, 2), 0.25);
    }

    #[test]
    fn few_places_are_all_read_without_a_score() {
        let never = |_| -> f32 { panic!("no choice, no score") };
        assert_eq!(best(3, 3, never), [0, 1, 2]);
        assert!(best(0, 3, never).is_empty());
        let scores = [1.0f32, 5.0, 0.0, 3.0];
        assert_eq!(best(4, 2, |i| scores[i]), [1, 3]);
    }

    #[test]
    fn the_newest_group_is_kept_whatever_it_scores() {
        // groups of two: 9, 4, 7, and a last one of a single row that scores worst
        let scores = [1.0f32, 9.0, 4.0, 0.0, 7.0, 2.0, -5.0];
        let kept = |keep| {
            let mut g = best_groups(&scores, 2, keep).unwrap();
            g.sort_unstable();
            g
        };
        assert_eq!(kept(1), [3]);
        assert_eq!(kept(2), [0, 3]);
        assert_eq!(kept(3), [0, 2, 3]);
        assert_eq!(kept(9), [0, 1, 2, 3]);
        assert_eq!(best_groups(&[], 2, 3), None);

        let mut left = scores;
        drop_other_groups(&mut left, 2, &[3, 0]);
        let no = f32::NEG_INFINITY;
        assert_eq!(left, [1.0, 9.0, no, no, no, no, -5.0]);
    }
}
