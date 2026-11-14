//! The special-literal split of the raw text (S02-R029, S02-O9), shared by every vocabulary type.
//!
//! llama.cpp's `tokenizer_st_partition` (`llama-vocab.cpp`) runs for every type: it takes the literals in its special
//! cache order (longest first, equal lengths in the order of [`crate::stdsort`]), and each literal claims every
//! occurrence in the raw fragments the literals before it left. So when two literals overlap, the one that comes first in
//! the cache wins the overlap, wherever it starts in the text.

/// A piece of the input after the special-literal split (S02-R029).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Frag {
    /// Raw text: the byte range `[start, end)` of the input.
    Raw(usize, usize),
    /// A special token that matched a literal.
    Tok(u32),
}

/// Splits `text` on the literals `lits` (in cache order), one literal at a time over all raw fragments. A literal whose
/// first byte lies inside a `plain` span is skipped and the search goes on after it (S02-R045, a server extension).
/// An empty literal matches nothing (llama.cpp's search would not advance on it).
pub(crate) fn partition(
    text: &str,
    lits: &[(Box<str>, u32)],
    plain: &[(usize, usize)],
) -> Vec<Frag> {
    let mut frags = if text.is_empty() {
        Vec::new()
    } else {
        vec![Frag::Raw(0, text.len())]
    };
    // `plain` holds the server's marker spans, sorted and non-overlapping. The old scan compared every candidate match
    // against every span (`any` from index 0), which was quadratic in the occurrences of a literal the user typed; a
    // binary search per match keeps an 8 MiB prompt at milliseconds. Unsorted input (a public caller) keeps the old,
    // always-correct scan.
    let sorted = plain.windows(2).all(|w| w[0].0 <= w[1].0);
    let inside = |m: usize| -> bool {
        if sorted {
            let i = plain.partition_point(|&(a, _)| a <= m);
            i > 0 && m < plain[i - 1].1
        } else {
            plain.iter().any(|&(a, b)| a <= m && m < b)
        }
    };
    for (lit, id) in lits {
        if lit.is_empty() {
            continue;
        }
        let mut next = Vec::with_capacity(frags.len() + 2);
        for f in frags {
            match f {
                Frag::Tok(_) => next.push(f),
                Frag::Raw(s, e) => {
                    let (mut start, mut scan) = (s, s);
                    while let Some(off) = text[scan..e].find(&**lit) {
                        let m = scan + off;
                        if inside(m) {
                            // only the occurrence whose *first byte* is inside the span is skipped; resume one
                            // character later so an occurrence that starts after the span can still match
                            scan = m + text[m..].chars().next().map_or(1, char::len_utf8);
                            continue;
                        }
                        if m > start {
                            next.push(Frag::Raw(start, m));
                        }
                        next.push(Frag::Tok(*id));
                        start = m + lit.len();
                        scan = start;
                    }
                    if start < e {
                        next.push(Frag::Raw(start, e));
                    }
                }
            }
        }
        frags = next;
    }
    frags
}

#[cfg(test)]
mod tests {
    use super::{Frag, partition};

    fn lits(v: &[(&str, u32)]) -> Vec<(Box<str>, u32)> {
        v.iter().map(|(s, i)| ((*s).into(), *i)).collect()
    }

    #[test]
    fn the_first_literal_in_cache_order_claims_an_overlap() {
        // PQRST (id 1) before STUVW (id 2): PQRST takes offset 0, STUVW keeps only UVW (no match)
        let f = partition("PQRSTUVW", &lits(&[("PQRST", 1), ("STUVW", 2)]), &[]);
        assert_eq!(f, vec![Frag::Tok(1), Frag::Raw(5, 8)]);
        // the other order: STUVW claims the overlap at offset 3 (bytes 3..8, the end of the text); PQRST then has
        // only "PQR" left and does not match
        let f = partition("PQRSTUVW", &lits(&[("STUVW", 2), ("PQRST", 1)]), &[]);
        assert_eq!(f, vec![Frag::Raw(0, 3), Frag::Tok(2)]);
    }

    #[test]
    fn empty_literals_are_skipped() {
        let f = partition("ab", &lits(&[("", 9), ("a", 1)]), &[]);
        assert_eq!(f, vec![Frag::Tok(1), Frag::Raw(1, 2)]);
    }

    #[test]
    fn a_literal_starting_after_a_plain_span_is_still_found() {
        // the plain span quotes the first byte only; resuming at the end of the rejected occurrence lost the match
        // that starts at byte 1 (S02-R045)
        let f = partition("aaa", &lits(&[("aa", 1)]), &[(0, 1)]);
        assert_eq!(f, vec![Frag::Raw(0, 1), Frag::Tok(1)]);
        let f = partition("aaaa", &lits(&[("aa", 1)]), &[(0, 1)]);
        assert_eq!(f, vec![Frag::Raw(0, 1), Frag::Tok(1), Frag::Raw(3, 4)]);
        // a match entirely outside the span still matches as before
        let f = partition("xaa", &lits(&[("aa", 1)]), &[(0, 1)]);
        assert_eq!(f, vec![Frag::Raw(0, 1), Frag::Tok(1)]);
    }
}
