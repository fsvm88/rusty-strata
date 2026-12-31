//! Matrix-vector products over (possibly quantised) GGUF weights (spec S04/S11).
//!
//! Two paths, chosen by weight type (S11-R002, S11-R010):
//! - **Integer kernels** (`strata_gguf::vecdot`): the activation row is quantised the way ggml quantises it for that type
//!   (Q8_K for Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ3_XXS, IQ4_XS, IQ2_S, IQ3_S, IQ1_M; Q8_0 for Q2_0, Q8_0, IQ4_NL) and the row is
//!   dotted in exact integer sums. On x86_64 with AVX2 those sums use SIMD, bit-identical to the scalar kernels.
//! - **Scalar fallback** (F32, F16, BF16; no integer kernel): the activation is rounded as the type requires (F16 or BF16
//!   rounding, nothing for F32), each row is dequantised (bit-exact to ggml, S01) and dotted with the fixed-order
//!   [`crate::ops::dot`].
//!
//! Parallel over rows (rayon's global pool, see [`crate::threads`]); every output element is computed by exactly one
//! thread in a fixed order, so the result is independent of the thread count (N1).

use crate::hadamard::Transform;
use rayon::prelude::*;
use strata_gguf::vecdot::{has_kernel, has_kernel_q8_0, vec_dot, vec_dot_q8_0, vec_dot_q8_0_many};
use strata_gguf::{GgmlType, GgufError, dequantize_row, f16_to_f32};

use crate::ops::dot;
use crate::quant::{ActQuant, quantize_q8_0, quantize_q8_k};

/// An activation row quantised the way the weight type's integer kernel reads it: Q8_K (256-value blocks) or Q8_0
/// (32-value blocks), as flat scales and quants. Public for callers that reuse one quantisation across many row
/// ranges ([`Matrix::rows_with`], the Vulkan engine's CPU expert pool).
pub struct QAct {
    d: Vec<f32>,
    qs: Vec<i8>,
    q8_0: bool,
}

impl QAct {
    /// `None` when `ty` has no integer kernel.
    #[must_use]
    pub fn for_type(ty: GgmlType, x: &[f32]) -> Option<Self> {
        // PQ2_0 reads Q8_K activations when the row is a whole number of 256-value blocks and Q8_0 otherwise (ggml's rule,
        // S01-R033); every other type has one activation kind
        let q8k = has_kernel(ty) && !(ty == GgmlType::Pq2_0 && !x.len().is_multiple_of(256));
        if q8k {
            let blocks = quantize_q8_k(x);
            Some(Self {
                d: blocks.iter().map(|b| b.d).collect(),
                qs: blocks.iter().flat_map(|b| b.qs).collect(),
                q8_0: false,
            })
        } else if has_kernel_q8_0(ty) {
            let blocks = quantize_q8_0(x);
            Some(Self {
                d: blocks.iter().map(|b| f16_to_f32(b.d)).collect(),
                qs: blocks.iter().flat_map(|b| b.qs).collect(),
                q8_0: true,
            })
        } else {
            None
        }
    }

    /// [`Self::dot`] of one row with each of `acts`, decoding the row once; `false` (nothing written) when there is no such
    /// kernel.
    fn dot_many(ty: GgmlType, row: &[u8], acts: &[(&[f32], &[i8])], out: &mut [f32]) -> bool {
        vec_dot_q8_0_many(ty, row, acts, out)
    }

    #[allow(
        clippy::expect_used,
        reason = "QAct::for_type succeeded for this type, so the kernel exists (ADR 0040)"
    )]
    fn dot(&self, ty: GgmlType, row: &[u8]) -> f32 {
        let r = if self.q8_0 {
            vec_dot_q8_0(ty, row, &self.d, &self.qs)
        } else {
            vec_dot(ty, row, &self.d, &self.qs)
        };
        r.expect("the kernel exists: QAct::for_type succeeded for this type")
    }
}

/// A row-major weight matrix view: `rows` outputs of `cols` inputs each.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    data: &'a [u8],
    ty: GgmlType,
    /// Number of output rows.
    pub rows: usize,
    /// Row length (inputs).
    pub cols: usize,
    row_bytes: usize,
    /// A Hadamard-folded weight: the transform applied to every activation before the product (S17-R009).
    pre: Option<&'static Transform>,
    /// A latent embedding table: the transform applied to every looked-up row (S17-R009).
    row_tx: Option<&'static Transform>,
}

impl<'a> Matrix<'a> {
    /// Wraps `data` (exactly `rows` rows of `cols` elements of `ty`).
    ///
    /// # Errors
    /// [`GgufError::BadBuffer`] when the size or row length does not fit the type's blocks.
    pub fn new(data: &'a [u8], ty: GgmlType, rows: usize, cols: usize) -> Result<Self, GgufError> {
        let (be, bb) = (ty.block_elems(), ty.block_bytes());
        if !cols.is_multiple_of(be) || data.len() != rows * (cols / be) * bb {
            return Err(GgufError::BadBuffer {
                ty: ty.name(),
                src: data.len(),
                dst: rows * cols,
            });
        }
        Ok(Self {
            data,
            ty,
            rows,
            cols,
            row_bytes: cols / be * bb,
            pre: None,
            row_tx: None,
        })
    }

    /// This matrix as a Hadamard-folded weight: `t` is applied to each input before the product (`None` leaves it as is).
    #[must_use]
    pub fn with_input_transform(mut self, t: Option<&'static Transform>) -> Self {
        self.pre = t;
        self
    }

    /// This matrix as a latent embedding table: `t` is applied to each row [`Self::row_into`] returns.
    #[must_use]
    pub fn with_row_transform(mut self, t: Option<&'static Transform>) -> Self {
        self.row_tx = t;
        self
    }

    /// Is the matrix a Hadamard-folded weight?
    #[must_use]
    pub fn is_folded(&self) -> bool {
        self.pre.is_some()
    }

    /// The rows `ids` (in that order) as one byte buffer of the same kind, and the kind: the subset-head gather
    /// (`MtpDrafter::with_draft_vocab`, S16-R007). `None` when an id is outside `rows`.
    #[must_use]
    pub fn gather_rows(&self, ids: &[usize]) -> Option<(Vec<u8>, GgmlType)> {
        if ids.iter().any(|&r| r >= self.rows) {
            return None;
        }
        let mut data = Vec::with_capacity(ids.len() * self.row_bytes);
        for &r in ids {
            data.extend_from_slice(self.row_bytes_of(r));
        }
        Some((data, self.ty))
    }

    /// Bytes of one stored row (the quantised row, not `cols * element size`).
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Dequantises row `r` into `out` (`out.len() == cols`).    /// Dequantises row `r` into `out` (`out.len() == cols`).
    ///
    /// # Panics
    /// If `r >= rows` or `out` has the wrong length (programming errors).
    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        self.row_plain(r, out);
        if let Some(t) = self.row_tx {
            out.copy_from_slice(&t.apply(out));
        }
    }

    /// [`Self::row_into`] for a row's bytes read elsewhere (a positioned file read of the same row, S19-R166): `src` must
    /// be the bytes of one row of this matrix; the same dequantisation and transform, so the same values.
    ///
    /// # Panics
    /// If `src` is not one row's bytes or `out` has the wrong length (programming errors).
    #[allow(
        clippy::expect_used,
        reason = "the lengths are asserted; the type was validated in Matrix::new"
    )]
    pub fn row_from_bytes(&self, src: &[u8], out: &mut [f32]) {
        assert_eq!(src.len(), self.row_bytes, "one row's bytes");
        assert_eq!(out.len(), self.cols, "one row's values");
        dequantize_row(self.ty, src, out).expect("sizes validated in Matrix::new");
        if let Some(t) = self.row_tx {
            out.copy_from_slice(&t.apply(out));
        }
    }

    /// The dequantised row without the latent-table transform (the product paths use it: their activation carries the
    /// folded weight's transform instead).
    #[allow(
        clippy::expect_used,
        reason = "Matrix::new validated the row sizes (ADR 0040)"
    )]
    fn row_plain(&self, r: usize, out: &mut [f32]) {
        let src = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
        dequantize_row(self.ty, src, out).expect("sizes validated in Matrix::new");
    }

    fn row_bytes_of(&self, r: usize) -> &[u8] {
        &self.data[r * self.row_bytes..(r + 1) * self.row_bytes]
    }

    /// `out[r] = dot(row r, x)` for all rows, by the path the module header describes. [`Self::row_dot`] gives exactly
    /// the same value for one row.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        if let Some(t) = self.pre {
            return self.matvec_plain(&t.apply(x), out);
        }
        self.matvec_plain(x, out);
    }

    fn matvec_plain(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        if crate::offload::try_matvec(self.data, self.ty, self.rows, self.cols, x, out) {
            return;
        }
        if let Some(act) = QAct::for_type(self.ty, x) {
            out.par_chunks_mut(32).enumerate().for_each(|(ci, chunk)| {
                for (k, o) in chunk.iter_mut().enumerate() {
                    *o = act.dot(self.ty, self.row_bytes_of(ci * 32 + k));
                }
            });
            return;
        }
        // F32 rows are read where they are: copying each one to a scratch row first cost more than its dot
        if self.ty == GgmlType::F32
            && let Some(weights) = strata_gguf::vecdot::f32_view(self.data)
        {
            out.par_chunks_mut(32).enumerate().for_each(|(ci, chunk)| {
                for (k, o) in chunk.iter_mut().enumerate() {
                    let at = (ci * 32 + k) * self.cols;
                    *o = dot(&weights[at..at + self.cols], x);
                }
            });
            return;
        }
        // the activation as ggml's quantised dot sees it (S11-R002)
        let quantised = ActQuant::for_type(self.ty).apply(x);
        let x = quantised.as_slice();
        out.par_chunks_mut(32).enumerate().for_each_init(
            || vec![0f32; self.cols],
            |scratch, (ci, chunk)| {
                for (k, o) in chunk.iter_mut().enumerate() {
                    self.row_plain(ci * 32 + k, scratch);
                    *o = dot(scratch, x);
                }
            },
        );
    }

    /// Every matrix of `jobs` on each of the `n` activations in `xs` (`n` rows of `cols`): `jobs[i].1` holds `n` rows of
    /// `jobs[i].0.rows`, row `t` being what `jobs[i].0.matvec(xs[t])` gives, bit for bit. A device that can takes all of it in one
    /// submission; otherwise the activations go one at a time through [`Self::matvec_group`].
    pub fn matvec_batch(jobs: &mut [(&Matrix<'_>, &mut [f32])], xs: &[f32]) {
        let Some(cols) = jobs.first().map(|(m, _)| m.cols) else {
            return;
        };
        let n = xs.len() / cols.max(1);
        if n <= 1 {
            // one product is one product: no group, which would hand it to the pool or gather it on the device
            if let [(m, out)] = jobs {
                return m.matvec(xs, out);
            }
            return Self::matvec_group(jobs, xs);
        }
        if Self::offload(jobs, cols, n, xs) {
            return;
        }
        // no device: each weight row is read once for all the activations
        if !crate::offload::active() {
            for (m, out) in jobs.iter_mut() {
                m.matmul(xs, n, out);
            }
            return;
        }
        for (t, x) in xs.chunks(cols).enumerate() {
            let mut row: Vec<(&Matrix<'_>, &mut [f32])> = jobs
                .iter_mut()
                .map(|(m, out)| (*m, &mut out[t * m.rows..(t + 1) * m.rows]))
                .collect();
            Self::matvec_group(&mut row, x);
        }
    }

    /// The matrix as a device offload names it, or `None` for one with a folded transform.
    pub(crate) fn stored(&self) -> Option<crate::offload::Stored<'a>> {
        self.pre.is_none().then_some(crate::offload::Stored {
            data: self.data,
            ty: self.ty,
            rows: self.rows,
            cols: self.cols,
        })
    }

    /// Several matrices on the same activation `x` at once: each `jobs[i].1` gets what `jobs[i].0.matvec(x, ..)` would give,
    /// bit for bit. The matrices are issued inside one `rayon` scope, so the pool wakes once and the small ones (the key and
    /// value projections) fill the threads the big one leaves idle, instead of three regions one after another.
    pub fn matvec_group(jobs: &mut [(&Matrix<'_>, &mut [f32])], x: &[f32]) {
        // a device that holds them all takes the group in one submission
        if Self::offload(jobs, x.len(), 1, x) {
            return;
        }
        rayon::scope(|s| {
            for (m, out) in jobs.iter_mut() {
                let (m, out): (&Matrix<'_>, &mut [f32]) = (m, out);
                s.spawn(move |_| m.matvec(x, out));
            }
        });
    }

    /// Device jobs for `jobs` when all are unfolded, have `cols` inputs and write `n` rows of `rows` outputs.
    #[inline]
    fn offload_jobs<'b>(
        jobs: &'b mut [(&Matrix<'_>, &mut [f32])],
        cols: usize,
        n: usize,
    ) -> Option<Vec<crate::offload::Job<'b>>> {
        jobs.iter()
            .all(|(m, out)| m.pre.is_none() && m.cols == cols && out.len() == n * m.rows)
            .then(|| {
                jobs.iter_mut()
                    .map(|(m, out)| crate::offload::Job {
                        data: m.data,
                        ty: m.ty,
                        rows: m.rows,
                        cols: m.cols,
                        out,
                    })
                    .collect()
            })
    }

    /// Runs `jobs` as one device group on `n` activations in `x` (`cols` values each) when an offload is active.
    #[inline]
    fn offload(jobs: &mut [(&Matrix<'_>, &mut [f32])], cols: usize, n: usize, x: &[f32]) -> bool {
        crate::offload::active()
            && Self::offload_jobs(jobs, cols, n)
                .is_some_and(|mut group| crate::offload::try_matvec_group(&mut group, x))
    }

    /// `out[i] = dot(row r0 + i, x)` against an activation already quantised for this matrix's type
    /// ([`QAct::for_type`] with the same `ty`): each value is the one [`Self::matvec`]'s integer path gives for that row,
    /// bit for bit.
    /// `false` (nothing written) for a matrix with a folded transform, whose activation must be transformed first, or a
    /// range outside the matrix.
    pub fn rows_with(&self, act: &QAct, r0: usize, out: &mut [f32]) -> bool {
        if self.pre.is_some() || r0 + out.len() > self.rows {
            return false;
        }
        for (k, o) in out.iter_mut().enumerate() {
            *o = act.dot(self.ty, self.row_bytes_of(r0 + k));
        }
        true
    }

    /// The weight type.
    #[must_use]
    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// [`Self::matvec`] on the calling thread, with no parallel region: every `out[r]` is the same value, bit for bit
    /// (the same activation quantisation, the same kernel or fallback per row). For callers that already run one task per
    /// expert, where a region per matrix would cost more than the matrix.
    pub fn matvec_seq(&self, x: &[f32], out: &mut [f32]) {
        if let Some(t) = self.pre {
            return self.matvec_seq_plain(&t.apply(x), out);
        }
        self.matvec_seq_plain(x, out);
    }

    fn matvec_seq_plain(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        if crate::offload::try_matvec(self.data, self.ty, self.rows, self.cols, x, out) {
            return;
        }
        if let Some(act) = QAct::for_type(self.ty, x) {
            for (r, o) in out.iter_mut().enumerate() {
                *o = act.dot(self.ty, self.row_bytes_of(r));
            }
            return;
        }
        let quantised = ActQuant::for_type(self.ty).apply(x);
        let x = quantised.as_slice();
        let mut scratch = vec![0f32; self.cols];
        for (r, o) in out.iter_mut().enumerate() {
            self.row_plain(r, &mut scratch);
            *o = dot(&scratch, x);
        }
    }

    /// The stored bytes of all rows.
    #[must_use]
    pub fn stored_bytes(&self) -> usize {
        self.rows * self.row_bytes
    }

    /// The products with the `t` rows of `xs`, one after the other. `seq` keeps one row on the calling thread, for a caller that
    /// is a task itself. [`Self::matvec`], [`Self::matvec_seq`] and [`Self::matmul`] give a row the same bits.
    pub(crate) fn rows(&self, xs: &[f32], t: usize, seq: bool) -> Vec<f32> {
        let mut out = vec![0f32; t * self.rows];
        match (t, seq) {
            (1, true) => self.matvec_seq(xs, &mut out),
            (1, false) => self.matvec(xs, &mut out),
            _ => self.matmul(xs, t, &mut out),
        }
        out
    }

    /// `out[t][r] = dot(row r, x[t])` for `t` activation rows (`x` is `t * cols`, `out` is `t * rows`).
    ///
    /// Each weight row is read once for all `t` activations (integer-kernel types: one row decode per output row;
    /// scalar types: one dequantisation per row). Each result is bit-identical to what [`Self::matvec`] gives for that
    /// activation alone (same quantisation, same dot).
    #[inline(never)]
    pub fn matmul(&self, x: &[f32], t: usize, out: &mut [f32]) {
        if let Some(tx) = self.pre {
            let xt: Vec<f32> = x.chunks(self.cols).flat_map(|r| tx.apply(r)).collect();
            return self.matmul_plain(&xt, t, out);
        }
        self.matmul_plain(x, t, out);
    }

    #[allow(
        clippy::expect_used,
        reason = "has_kernel was checked for this type just above (ADR 0040)"
    )]
    fn matmul_plain(&self, x: &[f32], t: usize, out: &mut [f32]) {
        assert_eq!(x.len(), t * self.cols);
        assert_eq!(out.len(), t * self.rows);
        if t == 0 {
            return;
        }
        if has_kernel(self.ty) || has_kernel_q8_0(self.ty) {
            let acts: Vec<QAct> = x
                .chunks(self.cols)
                .map(|r| QAct::for_type(self.ty, r).expect("checked"))
                .collect();
            let mut tmp = vec![0f32; self.rows * t];
            let parts: Vec<(&[f32], &[i8])> = acts.iter().map(|a| (&a.d[..], &a.qs[..])).collect();
            tmp.par_chunks_mut(t * 8)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    for (k, res) in chunk.chunks_mut(t).enumerate() {
                        let row = self.row_bytes_of(ci * 8 + k);
                        if !QAct::dot_many(self.ty, row, &parts, res) {
                            for (o, a) in res.iter_mut().zip(&acts) {
                                *o = a.dot(self.ty, row);
                            }
                        }
                    }
                });
            for r in 0..self.rows {
                for ti in 0..t {
                    out[ti * self.rows + r] = tmp[r * t + ti];
                }
            }
            return;
        }
        let q = ActQuant::for_type(self.ty);
        let xs: Vec<Vec<f32>> = x.chunks(self.cols).map(|row| q.apply(row)).collect();
        // as `matvec`: `F32` rows are read where they are mapped
        let mapped = (self.ty == GgmlType::F32)
            .then(|| strata_gguf::vecdot::f32_view(self.data))
            .flatten();
        // computed row-major (row, token) so each worker owns whole rows, then transposed into token-major order
        let mut tmp = vec![0f32; self.rows * t];
        tmp.par_chunks_mut(t * 8).enumerate().for_each_init(
            || vec![0f32; self.cols],
            |scratch, (ci, chunk)| {
                for (k, res) in chunk.chunks_mut(t).enumerate() {
                    let r = ci * 8 + k;
                    let row = match mapped {
                        Some(w) => &w[r * self.cols..(r + 1) * self.cols],
                        None => {
                            self.row_plain(r, scratch);
                            &scratch[..]
                        }
                    };
                    for (o, xt) in res.iter_mut().zip(&xs) {
                        *o = dot(row, xt);
                    }
                }
            },
        );
        for r in 0..self.rows {
            for ti in 0..t {
                out[ti * self.rows + r] = tmp[r * t + ti];
            }
        }
    }

    /// Dot of row `r` with `x`: the value [`Self::matvec`] writes to `out[r]`, bit for bit, for every weight type
    /// (same activation quantisation, same kernel or fallback).
    #[must_use]
    pub fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        if let Some(t) = self.pre {
            return self.row_dot_plain(r, &t.apply(x));
        }
        self.row_dot_plain(r, x)
    }

    fn row_dot_plain(&self, r: usize, x: &[f32]) -> f32 {
        assert_eq!(x.len(), self.cols);
        assert!(r < self.rows, "row {r} of {}", self.rows);
        if let Some(act) = QAct::for_type(self.ty, x) {
            return act.dot(self.ty, self.row_bytes_of(r));
        }
        let mut scratch = vec![0f32; self.cols];
        self.row_plain(r, &mut scratch);
        dot(&scratch, &ActQuant::for_type(self.ty).apply(x))
    }
}

#[cfg(test)]
mod tests {
    use strata_gguf::writer::write_gguf;
    use strata_gguf::{GgufSet, Value};

    use super::*;
    use crate::hadamard::Hadamard;

    fn mat(bytes: &[u8], rows: usize, cols: usize) -> Matrix<'_> {
        Matrix::new(bytes, GgmlType::F32, rows, cols).unwrap()
    }

    fn folded_transform(width: usize) -> &'static Transform {
        let s = |v: &str| Value::Str(v.into());
        let kv: Vec<(String, Value)> = [
            ("prism.hadamard.version", Value::U32(1)),
            ("prism.hadamard.block_size", Value::U32(2)),
            (
                "prism.hadamard.transform",
                s("normalized-sylvester-walsh-hadamard"),
            ),
            ("prism.hadamard.axis", s("input-last-dimension")),
            ("prism.hadamard.sign_mode", s("identity")),
            ("prism.hadamard.weight_names", Value::Array(vec![s("w")])),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
        let set = GgufSet::from_bytes(write_gguf(&kv, &[], 32)).unwrap();
        let h = Hadamard::from_gguf(&set).unwrap().unwrap();
        h.input_for("w", width, None).unwrap().unwrap()
    }

    #[test]
    fn offload_jobs_accepts_empty_and_exact_geometry() {
        let empty: &mut [(&Matrix<'_>, &mut [f32])] = &mut [];
        assert!(Matrix::offload_jobs(empty, 4, 2).unwrap().is_empty());

        let (b0, b1) = (vec![0u8; 4 * 4], vec![0u8; 2 * 4 * 4]);
        let (m0, m1) = (mat(&b0, 1, 4), mat(&b1, 2, 4));
        let mut o0 = [0f32; 1];
        let mut one = [(&m0, o0.as_mut_slice())];
        let group = Matrix::offload_jobs(&mut one, 4, 1).unwrap();
        assert_eq!((group.len(), group[0].out.len()), (1, 1));

        let (mut out0, mut out1) = ([0f32; 2], [0f32; 4]);
        let (p0, p1) = (out0.as_ptr() as usize, out1.as_ptr() as usize);
        let mut jobs = [(&m0, out0.as_mut_slice()), (&m1, out1.as_mut_slice())];
        let group = Matrix::offload_jobs(&mut jobs, 4, 2).unwrap();
        assert_eq!(group.len(), 2);
        let want = [(&b0, 1, 2, 4, p0), (&b1, 2, 4, 4, p1)];
        for (job, (data, rows, out_len, cols, ptr)) in group.iter().zip(want) {
            assert_eq!(job.data.as_ptr(), data.as_ptr());
            assert_eq!(job.ty, GgmlType::F32);
            assert_eq!((job.rows, job.out.len(), job.cols), (rows, out_len, cols));
            assert_eq!(job.out.as_ptr() as usize, ptr);
        }
    }

    #[test]
    fn offload_jobs_rejects_wrong_cols_and_output_lengths() {
        let (b0, b1) = (vec![0u8; 2 * 4 * 4], vec![0u8; 2 * 2 * 4]);
        let (m0, m1) = (mat(&b0, 2, 4), mat(&b1, 2, 2));
        let (mut o0, mut o1) = ([0f32; 2], [0f32; 2]);
        assert!(Matrix::offload_jobs(&mut [(&m0, o0.as_mut_slice())], 8, 1).is_none());
        let mut mixed = [(&m0, o0.as_mut_slice()), (&m1, o1.as_mut_slice())];
        assert!(Matrix::offload_jobs(&mut mixed, 4, 1).is_none());
        for out in [&mut [0f32; 3][..], &mut [0f32; 5][..]] {
            assert!(Matrix::offload_jobs(&mut [(&m0, out)], 4, 2).is_none());
        }
    }

    #[test]
    fn offload_jobs_rejects_a_folded_matrix() {
        let (folded_bytes, plain_bytes) = (vec![0u8; 2 * 4 * 4], vec![0u8; 4 * 4]);
        let folded = mat(&folded_bytes, 2, 4).with_input_transform(Some(folded_transform(4)));
        let plain = mat(&plain_bytes, 1, 4);
        let (mut o0, mut o1) = ([0f32; 2], [0f32; 1]);
        let mut jobs = [(&folded, o0.as_mut_slice()), (&plain, o1.as_mut_slice())];
        assert!(Matrix::offload_jobs(&mut jobs, 4, 1).is_none());
    }
}
