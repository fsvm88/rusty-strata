//! libstdc++'s `std::sort`, ported step for step (S02-O9).
//!
//! llama.cpp orders its special-token cache with `std::sort` on the text length alone (`llama-vocab.cpp`, the
//! `cache_special_tokens` sort). That sort is not stable, and the order it leaves equal-length literals in decides which
//! literal wins an overlap (see `split.rs`), so matching llama.cpp's splits means reproducing the algorithm, not just the
//! key. This is the GNU libstdc++ introsort: median-of-three pivot with an unguarded partition, a heap sort when the
//! depth budget runs out, and the final insertion pass. The steps follow `bits/stl_algo.h` (threshold 16, depth
//! `2 * floor(log2 n)`). Verified against the oracle on overlapping literals (`tests/overlap_literals.rs`).

/// The insertion threshold of libstdc++ (`_S_threshold`).
const THRESHOLD: usize = 16;

/// Sorts `v` in place with libstdc++'s algorithm. `less(a, b)` is the strict order (`comp` of libstdc++).
pub(crate) fn sort<T: Copy>(v: &mut [T], less: impl Fn(&T, &T) -> bool) {
    let n = v.len();
    if n < 2 {
        return;
    }
    let depth = 2 * floor_log2(n);
    introsort_loop(v, 0, n, depth, &less);
    final_insertion_sort(v, 0, n, &less);
}

fn floor_log2(n: usize) -> usize {
    (usize::BITS - 1 - n.leading_zeros()) as usize
}

fn introsort_loop<T: Copy>(
    v: &mut [T],
    first: usize,
    mut last: usize,
    mut depth: usize,
    less: &impl Fn(&T, &T) -> bool,
) {
    while last - first > THRESHOLD {
        if depth == 0 {
            partial_sort(v, first, last, less);
            return;
        }
        depth -= 1;
        let cut = unguarded_partition_pivot(v, first, last, less);
        introsort_loop(v, cut, last, depth, less);
        last = cut;
    }
}

fn unguarded_partition_pivot<T: Copy>(
    v: &mut [T],
    first: usize,
    last: usize,
    less: &impl Fn(&T, &T) -> bool,
) -> usize {
    let mid = first + (last - first) / 2;
    move_median_to_first(v, first, first + 1, mid, last - 1, less);
    unguarded_partition(v, first + 1, last, first, less)
}

/// `__move_median_to_first`: the median of `a`, `b`, `c` is swapped into `result`.
fn move_median_to_first<T: Copy>(
    v: &mut [T],
    result: usize,
    a: usize,
    b: usize,
    c: usize,
    less: &impl Fn(&T, &T) -> bool,
) {
    let pick = if less(&v[a], &v[b]) {
        if less(&v[b], &v[c]) {
            b
        } else if less(&v[a], &v[c]) {
            c
        } else {
            a
        }
    } else if less(&v[a], &v[c]) {
        a
    } else if less(&v[b], &v[c]) {
        c
    } else {
        b
    };
    v.swap(result, pick);
}

/// `__unguarded_partition`: `pivot` is an index outside `[first, last)`, so its value does not move.
fn unguarded_partition<T: Copy>(
    v: &mut [T],
    mut first: usize,
    mut last: usize,
    pivot: usize,
    less: &impl Fn(&T, &T) -> bool,
) -> usize {
    loop {
        while less(&v[first], &v[pivot]) {
            first += 1;
        }
        last -= 1;
        while less(&v[pivot], &v[last]) {
            last -= 1;
        }
        if first >= last {
            return first;
        }
        v.swap(first, last);
        first += 1;
    }
}

/// `__partial_sort(first, last, last)`: a heap select over the whole range, then the heap sort.
fn partial_sort<T: Copy>(v: &mut [T], first: usize, last: usize, less: &impl Fn(&T, &T) -> bool) {
    make_heap(v, first, last, less);
    sort_heap(v, first, last, less);
}

fn make_heap<T: Copy>(v: &mut [T], first: usize, last: usize, less: &impl Fn(&T, &T) -> bool) {
    let len = last - first;
    if len < 2 {
        return;
    }
    let mut parent = (len - 2) / 2;
    loop {
        let value = v[first + parent];
        adjust_heap(v, first, parent, len, value, less);
        if parent == 0 {
            return;
        }
        parent -= 1;
    }
}

/// `__adjust_heap` on the heap at `first` of `len` elements, from `hole` down, then `__push_heap` of `value`.
fn adjust_heap<T: Copy>(
    v: &mut [T],
    first: usize,
    mut hole: usize,
    len: usize,
    value: T,
    less: &impl Fn(&T, &T) -> bool,
) {
    let top = hole;
    let mut second = hole;
    while second < (len - 1) / 2 {
        second = 2 * (second + 1);
        if less(&v[first + second], &v[first + second - 1]) {
            second -= 1;
        }
        v[first + hole] = v[first + second];
        hole = second;
    }
    if len.is_multiple_of(2) && second == (len - 2) / 2 {
        second = 2 * (second + 1);
        v[first + hole] = v[first + second - 1];
        hole = second - 1;
    }
    push_heap(v, first, hole, top, value, less);
}

fn push_heap<T: Copy>(
    v: &mut [T],
    first: usize,
    mut hole: usize,
    top: usize,
    value: T,
    less: &impl Fn(&T, &T) -> bool,
) {
    let mut parent = (hole as isize - 1) / 2;
    while hole > top && less(&v[first + parent as usize], &value) {
        v[first + hole] = v[first + parent as usize];
        hole = parent as usize;
        parent = (hole as isize - 1) / 2;
    }
    v[first + hole] = value;
}

/// `__sort_heap`: repeatedly moves the heap's top to the end of the shrinking range.
fn sort_heap<T: Copy>(v: &mut [T], first: usize, mut last: usize, less: &impl Fn(&T, &T) -> bool) {
    while last - first > 1 {
        last -= 1;
        // `__pop_heap(first, last, last)`: the top goes to `last`, the element at `last` re-enters the heap
        let value = v[last];
        v[last] = v[first];
        adjust_heap(v, first, 0, last - first, value, less);
    }
}

/// `__final_insertion_sort`: the first 16 elements by insertion, the rest unguarded.
fn final_insertion_sort<T: Copy>(
    v: &mut [T],
    first: usize,
    last: usize,
    less: &impl Fn(&T, &T) -> bool,
) {
    if last - first > THRESHOLD {
        insertion_sort(v, first, first + THRESHOLD, less);
        for i in first + THRESHOLD..last {
            unguarded_linear_insert(v, i, less);
        }
    } else {
        insertion_sort(v, first, last, less);
    }
}

fn insertion_sort<T: Copy>(v: &mut [T], first: usize, last: usize, less: &impl Fn(&T, &T) -> bool) {
    for i in first + 1..last {
        if less(&v[i], &v[first]) {
            let val = v[i];
            v.copy_within(first..i, first + 1);
            v[first] = val;
        } else {
            unguarded_linear_insert(v, i, less);
        }
    }
}

/// `__unguarded_linear_insert`: the element at `last` moves left past every greater element. The first element of the
/// block is never greater than the moved one (the caller checked it, or the block holds the minimum), so the walk stops
/// there; the bound check only keeps this total.
fn unguarded_linear_insert<T: Copy>(v: &mut [T], last: usize, less: &impl Fn(&T, &T) -> bool) {
    let val = v[last];
    let mut pos = last;
    while pos > 0 && less(&val, &v[pos - 1]) {
        v[pos] = v[pos - 1];
        pos -= 1;
    }
    v[pos] = val;
}

#[cfg(test)]
mod tests {
    use super::sort;

    #[test]
    fn sorts_like_a_sort_by_key_when_keys_are_distinct() {
        let mut v: Vec<u32> = (0..200u32).map(|i| (i * 7919) % 200).collect();
        sort(&mut v, |a, b| a < b);
        assert_eq!(v, (0..200u32).collect::<Vec<_>>());
    }

    #[test]
    fn sorts_descending_by_length_with_ties_in_some_order() {
        let mut v: Vec<(usize, u32)> = (0..50u32).map(|i| ((i as usize * 13) % 7, i)).collect();
        sort(&mut v, |a, b| a.0 > b.0);
        assert!(v.windows(2).all(|w| w[0].0 >= w[1].0));
        let mut ids: Vec<u32> = v.iter().map(|x| x.1).collect();
        ids.sort_unstable();
        assert_eq!(ids, (0..50u32).collect::<Vec<_>>());
    }

    // covers S02-R007
    #[test]
    fn matches_the_std_sort_permutation_on_the_golden_cases() {
        // tools/oracle/gen_std_sort.py: GNU libstdc++'s std::sort permutation of 0..n on length keys (138 cases)
        let doc: serde_json::Value =
            serde_json::from_str(include_str!("../../../testdata/tokenizer/std_sort.json"))
                .unwrap();
        let cases = doc["cases"].as_array().unwrap();
        assert!(cases.len() >= 130);
        for case in cases {
            let lens: Vec<usize> = case["lens"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            let want: Vec<u32> = case["order"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let mut ids: Vec<u32> = (0..lens.len() as u32).collect();
            sort(&mut ids, |&a, &b| lens[a as usize] > lens[b as usize]);
            assert_eq!(ids, want, "lengths {lens:?}");
        }
    }

    #[test]
    fn small_ranges_are_stable_as_libstdcxx_insertion_sort_is() {
        // 16 elements or fewer: libstdc++ only insertion-sorts, which keeps equal keys in their input order
        let mut v: Vec<(usize, u32)> = (0..16u32).map(|i| (usize::from(i % 2 == 0), i)).collect();
        sort(&mut v, |a, b| a.0 > b.0);
        let ids: Vec<u32> = v.iter().map(|x| x.1).collect();
        assert_eq!(
            ids,
            (0..16u32)
                .filter(|i| i % 2 == 0)
                .chain((0..16u32).filter(|i| i % 2 == 1))
                .collect::<Vec<_>>()
        );
    }
}
