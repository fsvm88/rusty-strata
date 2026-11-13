//! Router primitives shared by the CPU engine and the device test harnesses (spec S04-R040).

/// Indices of the `k` largest entries in descending order (ties: lower index first).
#[must_use]
pub fn top_k(p: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| {
        p[b].partial_cmp(&p[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx
}
