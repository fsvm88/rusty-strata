//! Grouped-query causal attention with a gate (spec S04-R020), dense, f32 KV cache.

pub use strata_reference::kv::{KvFormat, KvStore};

use crate::ops::{dot, sigmoid, softmax};

/// Per-sequence KV cache of one attention layer.
#[derive(Clone, Default)]
pub struct KvCache {
    /// Storage precision.
    pub format: KvFormat,
    /// Keys, `[pos][kv_head][head_dim]`.
    pub k: KvStore,
    /// Values, `[pos][kv_head][head_dim]`.
    pub v: KvStore,
    /// Indexer keys of QSA layers (empty elsewhere).
    pub index: crate::qsa::IndexCache,
}

impl KvCache {
    /// An empty cache of `format`.
    #[must_use]
    pub fn new(format: KvFormat) -> Self {
        Self {
            format,
            k: KvStore::new(format),
            v: KvStore::new_values(format),
            index: crate::qsa::IndexCache::default(),
        }
    }

    /// Heap bytes held.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.k.bytes() + self.v.bytes() + self.index.bytes()
    }

    /// Drops cells past the first `values` stored values of each side (rollback after a rejected draft), and the
    /// indexer keys past the first `index_cells` cells.
    pub fn truncate(&mut self, values: usize, index_cells: usize) {
        self.k.truncate(values);
        self.v.truncate(values);
        self.index.truncate(index_cells);
    }
}

/// The KV bytes a device engine's sequence holds now, by place (S23-R018 `kv_bytes`). `None` = not held in that place:
/// no device cache (a lost device, `K = 0`), or no host-side cell (no window and no CPU layer).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvUsage {
    /// Cells written to the device caches, in bytes (in the device's stored format).
    pub device: Option<u64>,
    /// Window history plus the CPU layers' cells, in bytes.
    pub host: Option<u64>,
}

/// Attention shape.
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads.
    pub n_kv_head: usize,
    /// Head dimension.
    pub head_dim: usize,
}

/// Appends this token's `k`, `v` (already normed and rotated) and returns `softmax(q k^T / sqrt(d)) v * sigmoid(gate)`
/// for every query head. `q` and `gate` are `n_head * head_dim`. `select` limits the keys to those cells (ascending,
/// from the QSA indexer); `None` attends every cell.
///
/// # Panics
/// When `select` names a cell outside the cache (`>= cache.len() / (n_kv_head * head_dim)`): the selection is the
/// caller's contract, as in [`strata_reference::qsa::selection`], which never returns such a cell.
#[allow(clippy::too_many_arguments)] // the attention call: shape, cache, q, gate, k, v, selection, output
pub fn attend(
    shape: &AttnShape,
    cache: &mut KvCache,
    q: &[f32],
    gate: &[f32],
    k: &[f32],
    v: &[f32],
    select: Option<&[usize]>,
    out: &mut [f32],
) {
    attend_core(shape, cache, q, Some(gate), k, v, select, out);
}

/// As [`attend`] without the output gate: returns `softmax(q k^T / sqrt(d)) v` (no sigmoid factor). Used by
/// architectures whose attention has no gate, such as `qwen3moe` (S17b-R002).
#[allow(clippy::too_many_arguments)] // the attention call: shape, cache, q, k, v, selection, output
pub fn attend_ungated(
    shape: &AttnShape,
    cache: &mut KvCache,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    select: Option<&[usize]>,
    out: &mut [f32],
) {
    attend_core(shape, cache, q, None, k, v, select, out);
}

/// From this many attended cells on, [`attend_core`] spreads the query heads over the rayon pool. Below it the pool's wake-up
/// costs more than the heads' work (a head at 64 cells is about 30 microseconds). The result does not depend on it.
const PAR_MIN_CELLS: usize = 64;

/// The shared body of [`attend`] and [`attend_ungated`]. With a gate, each output value is multiplied by
/// `sigmoid(gate)` after the weighted sum; without one, it is left as the sum.
///
/// Every query head is computed on its own (its scores, its softmax, its value sums), so running the heads on several
/// threads changes no bit of the output: the arithmetic of a head is the same instructions in the same order. The keys
/// and values are dequantised once per kv head and shared by the heads of its group in both paths.
#[allow(clippy::too_many_arguments)] // see `attend`
fn attend_core(
    shape: &AttnShape,
    cache: &mut KvCache,
    q: &[f32],
    gate: Option<&[f32]>,
    k: &[f32],
    v: &[f32],
    select: Option<&[usize]>,
    out: &mut [f32],
) {
    let hd = shape.head_dim;
    cache.k.push(k, hd);
    cache.v.push(v, hd);
    let n_cells = cache.k.len() / (shape.n_kv_head * hd);
    let n_pos = select.map_or(n_cells, <[usize]>::len);
    attend_cells(
        shape,
        cache,
        q,
        gate,
        select,
        n_pos,
        n_pos >= PAR_MIN_CELLS,
        out,
    );
}

/// The attention over the `n_pos` selected cells of an already updated cache, one thread (`parallel` false) or the heads
/// spread over the rayon pool (`parallel` true); the two give identical bits.
#[allow(clippy::too_many_arguments)] // see `attend`
fn attend_cells(
    shape: &AttnShape,
    cache: &KvCache,
    q: &[f32],
    gate: Option<&[f32]>,
    select: Option<&[usize]>,
    n_pos: usize,
    parallel: bool,
    out: &mut [f32],
) {
    use rayon::prelude::*;
    let (hd, nkv) = (shape.head_dim, shape.n_kv_head);
    let group = shape.n_head / nkv;
    let scale = 1.0 / (hd as f32).sqrt();
    // one kv head's keys and values are dequantised once and shared by the query heads of its group
    let fill = |kvh: usize, p: usize, kb: &mut [f32], vb: &mut [f32]| {
        let cell = select.map_or(p, |s| s[p]);
        let at = (cell * nkv + kvh) * hd;
        cache.k.read(at, kb, hd);
        cache.v.read(at, vb, hd);
    };
    // one query head: its scores, softmax and value sums, with the optional output gate
    let head = |h: usize, kbuf: &[f32], vbuf: &[f32], o: &mut [f32]| {
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores = vec![0f32; n_pos];
        for (p, s) in scores.iter_mut().enumerate() {
            *s = dot(qh, &kbuf[p * hd..(p + 1) * hd]) * scale;
        }
        softmax(&mut scores);
        // one f32 dot per output dimension over the cells, as llama.cpp's V mul_mat (S17c-U12)
        // `vbuf` is the kv head's values transposed (`vbuf[d * n_pos + p]`), so each column is one contiguous slice
        for (d, ov) in o.iter_mut().enumerate() {
            *ov = dot(&vbuf[d * n_pos..(d + 1) * n_pos], &scores);
        }
        if let Some(gate) = gate {
            for (ov, &gv) in o.iter_mut().zip(&gate[h * hd..(h + 1) * hd]) {
                *ov *= sigmoid(gv);
            }
        }
    };
    let out = &mut out[..nkv * group * hd];
    if parallel {
        let (mut kbuf, mut vbuf) = (vec![0f32; nkv * n_pos * hd], vec![0f32; nkv * n_pos * hd]);
        kbuf.par_chunks_mut(hd)
            .zip(vbuf.par_chunks_mut(hd))
            .enumerate()
            .with_min_len(32)
            .for_each(|(i, (kb, vb))| fill(i / n_pos, i % n_pos, kb, vb));
        // transpose once per kv head (not once per query head): column `d` of kv head `kvh` becomes one contiguous run
        let mut vt = vec![0f32; nkv * hd * n_pos];
        vt.par_chunks_mut(n_pos).enumerate().for_each(|(i, col)| {
            let (kvh, d) = (i / hd, i % hd);
            let base = kvh * n_pos * hd;
            for (p, c) in col.iter_mut().enumerate() {
                *c = vbuf[base + p * hd + d];
            }
        });
        out.par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
            let kvh = h / group;
            let base = kvh * n_pos * hd;
            head(
                h,
                &kbuf[base..base + n_pos * hd],
                &vt[base..base + n_pos * hd],
                o,
            );
        });
    } else {
        let (mut kbuf, mut vbuf) = (vec![0f32; n_pos * hd], vec![0f32; n_pos * hd]);
        let mut vt = vec![0f32; n_pos * hd];
        for kvh in 0..nkv {
            for p in 0..n_pos {
                let (kb, vb) = (
                    &mut kbuf[p * hd..(p + 1) * hd],
                    &mut vbuf[p * hd..(p + 1) * hd],
                );
                fill(kvh, p, kb, vb);
            }
            for d in 0..hd {
                for p in 0..n_pos {
                    vt[d * n_pos + p] = vbuf[p * hd + d];
                }
            }
            for h in kvh * group..(kvh + 1) * group {
                head(h, &kbuf, &vt, &mut out[h * hd..(h + 1) * hd]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-random value in about -1..1.
    fn val(i: usize, salt: u64) -> f32 {
        let x = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        let x = x ^ (x >> 29);
        ((x.wrapping_mul(0xBF58_476D_1CE4_E5B9) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn a_non_finite_value_poisons_a_quantised_row_instead_of_becoming_zero() {
        // a NaN or infinity has no representation in int8/q4; storing a finite zero would hide a poisoned model from
        // the engine's non-finite guard (S11-R012)
        for format in [KvFormat::Int8, KvFormat::Q4] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let s = KvStore::from_f32(format, &[1.0, bad, 2.0, 3.0], 4);
                let mut out = [0f32; 4];
                s.read(0, &mut out, 4);
                assert!(
                    out.iter().any(|v| !v.is_finite()),
                    "{format:?} with {bad}: {out:?} must not look like a healthy row"
                );
            }
            // a healthy row is unaffected
            let s = KvStore::from_f32(format, &[1.0, 2.0, 3.0, 4.0], 4);
            let mut out = [0f32; 4];
            s.read(0, &mut out, 4);
            assert!(out.iter().all(|v| v.is_finite()), "{format:?}: {out:?}");
        }
    }

    #[test]
    fn a_short_int8_store_round_trips_instead_of_panicking() {
        // a damaged store (q not a multiple of the scales) used to read `scales[len]` in `to_f32`
        let s = KvStore::from_f32(KvFormat::Int8, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 4);
        let out = s.to_f32();
        assert_eq!(out.len(), 7);
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        // truncating such a store keeps whole rows at the rounded-up width
        let mut t = s;
        t.truncate(6);
        assert_eq!(t.len(), 4);
    }

    #[test]
    fn a_truncate_inside_a_quantised_row_drops_the_whole_row() {
        // two Int8 rows of four values; cutting at six values must not leave a half row (q longer than the scales)
        let mut s = KvStore::from_f32(KvFormat::Int8, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 4);
        assert_eq!(s.len(), 8);
        s.truncate(6);
        assert_eq!(s.len(), 4, "rows are the unit of a quantised store");
        let mut out = [0f32; 4];
        s.read(0, &mut out, 4);
        for (got, want) in out.iter().zip([1.0, 2.0, 3.0, 4.0]) {
            assert!((got - want).abs() < 0.05, "{out:?}");
        }
    }

    /// The parallel path and the one-thread path give the same bits, for every cache format, with and without a gate and a
    /// selection, with grouped query heads, at sizes on both sides of the threshold.
    #[test]
    fn the_parallel_heads_give_the_single_thread_bits() {
        let shape = AttnShape {
            n_head: 8,
            n_kv_head: 2,
            head_dim: 16,
        };
        let hd = shape.head_dim;
        for format in [
            KvFormat::F32,
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::K8V4,
        ] {
            for cells in [1usize, 5, PAR_MIN_CELLS - 1, PAR_MIN_CELLS, 200] {
                let mut cache = KvCache::new(format);
                for c in 0..cells {
                    let k: Vec<f32> = (0..shape.n_kv_head * hd)
                        .map(|i| val(c * 97 + i, 1))
                        .collect();
                    let v: Vec<f32> = (0..shape.n_kv_head * hd)
                        .map(|i| val(c * 89 + i, 2))
                        .collect();
                    cache.k.push(&k, hd);
                    cache.v.push(&v, hd);
                }
                let q: Vec<f32> = (0..shape.n_head * hd).map(|i| val(i, 3)).collect();
                let gate: Vec<f32> = (0..shape.n_head * hd).map(|i| val(i, 4)).collect();
                let picked: Vec<usize> = (0..cells).filter(|c| c % 3 != 1).collect();
                for (gate, select) in [
                    (None, None),
                    (Some(&gate[..]), None),
                    (None, Some(&picked[..])),
                    (Some(&gate[..]), Some(&picked[..])),
                ] {
                    let n_pos = select.map_or(cells, <[usize]>::len);
                    let (mut one, mut many) = (vec![0f32; q.len()], vec![0f32; q.len()]);
                    attend_cells(&shape, &cache, &q, gate, select, n_pos, false, &mut one);
                    attend_cells(&shape, &cache, &q, gate, select, n_pos, true, &mut many);
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&one),
                        bits(&many),
                        "{format:?}, {cells} cells, gate {}, selection {}",
                        gate.is_some(),
                        select.is_some()
                    );
                    assert!(
                        one.iter().any(|&x| x != 0.0),
                        "premise: a non-trivial output"
                    );
                }
            }
        }
    }
}
