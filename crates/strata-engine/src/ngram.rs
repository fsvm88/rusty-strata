//! The hashed n-gram tables of `qwen4exp` (per-layer embeddings) and `deepseek41` (Engram): which rows a token reads, given the tokens
//! before it.
use std::iter;

/// The `n` ids that are hashed together, newest first: those of `ids` up to the first that is missing, then `pad`. Once an id is missing
/// (the start of the sequence, a token that ends a text) nothing older counts.
pub(crate) fn context(ids: impl Iterator<Item = Option<u64>>, n: usize, pad: u64) -> Vec<u64> {
    let known = ids.map_while(|id| id);
    known.chain(iter::repeat(pad)).take(n).collect()
}

/// The table row of every hash head, in head order: `heads` of them for the newest two ids of `ctx`, `heads` for the newest three, and so
/// on. `sizes` and `offsets` are each head's part of the table.
pub(crate) fn rows(
    ctx: &[u64],
    multipliers: &[u64],
    (sizes, offsets): (&[u64], &[u64]),
    heads: usize,
) -> Vec<usize> {
    let mut mixed = 0u64;
    let orders = ctx.iter().zip(multipliers).map(|(id, m)| {
        mixed ^= id.wrapping_mul(*m);
        mixed
    });
    let hashes = orders.skip(1).flat_map(|h| iter::repeat_n(h, heads));
    let parts = sizes.iter().zip(offsets);
    hashes
        .zip(parts)
        .map(|(h, (size, offset))| (h % size + offset) as usize)
        .collect()
}

/// The rows a hashed table needs: the largest `offset + size` of its parts, checked; `Some(0)` for an empty table.
pub(crate) fn table_rows_needed<'a>(
    parts: impl IntoIterator<Item = (&'a u64, &'a u64)>,
) -> Option<u64> {
    parts.into_iter().try_fold(0u64, |max, (offset, size)| {
        Some(max.max(offset.checked_add(*size)?))
    })
}

/// Appends `token` to the last `keep` tokens.
pub(crate) fn remember<T>(last: &mut Vec<T>, token: T, keep: usize) {
    last.push(token);
    last.drain(..last.len().saturating_sub(keep));
}

#[cfg(test)]
mod tests {
    use super::{context, remember, rows, table_rows_needed};

    #[test]
    fn nothing_older_than_a_missing_id_counts() {
        let ctx = |ids: &[Option<u64>], n| context(ids.iter().copied(), n, 99);
        assert_eq!(ctx(&[Some(5), Some(4), Some(3), Some(2)], 3), [5, 4, 3]);
        assert_eq!(ctx(&[Some(5), None, Some(3)], 3), [5, 99, 99]);
        assert_eq!(ctx(&[None, Some(4)], 3), [99, 99, 99]);
        assert_eq!(ctx(&[Some(5)], 3), [5, 99, 99]);
    }

    #[test]
    fn each_head_hashes_its_order_into_its_part_of_the_table() {
        // two heads an order: 5*3 ^ 4*7 = 15 ^ 28 = 19, then 19 ^ 2*11 = 5
        let (sizes, offsets) = ([10, 7, 4, 3], [0, 10, 17, 21]);
        let got = rows(&[5, 4, 2], &[3, 7, 11], (&sizes, &offsets), 2);
        assert_eq!(got, [9, 10 + 5, 17 + 1, 21 + 2]);
        // the products wrap: 2^63 * 2 is 0
        let got = rows(&[1 << 63, 1], &[2, 6], (&[100], &[0]), 1);
        assert_eq!(got, [6]);
    }

    #[test]
    fn the_table_bound_is_the_furthest_checked_offset_plus_size() {
        let rows = |offsets: &[u64], sizes: &[u64]| table_rows_needed(offsets.iter().zip(sizes));
        assert_eq!(rows(&[], &[]), Some(0));
        assert_eq!(rows(&[10, 0, 4], &[5, 3, 2]), Some(15));
        assert_eq!(rows(&[0, 10, 4], &[3, 5, 20]), Some(24));
        let offsets = [0u64, 100, 500];
        let sizes = [5u64, 7, 3];
        assert_eq!(
            table_rows_needed(offsets.iter().zip(&sizes).take(2)),
            Some(107)
        );
        assert_eq!(rows(&[u64::MAX], &[1]), None);
        assert_eq!(rows(&[u64::MAX - 3, 0], &[4, 10]), None);
        assert_eq!(rows(&[u64::MAX - 1], &[1]), Some(u64::MAX));
    }

    #[test]
    fn the_window_keeps_the_newest_tokens() {
        let mut last = vec![1, 2, 3, 4];
        remember(&mut last, 5, 2);
        assert_eq!(last, [4, 5]);
        let mut last = Vec::new();
        remember(&mut last, 5, 2);
        assert_eq!(last, [5]);
        remember(&mut last, 6, 0);
        assert!(last.is_empty());
    }
}
