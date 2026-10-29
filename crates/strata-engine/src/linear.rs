//! Matrix-vector products over (possibly quantised) GGUF weights (spec S04/S11).
//!
//! Reference semantics: each row is dequantised to f32 (bit-exact to ggml, S01) and dotted with the f32 activation using
//! the fixed-order [`crate::ops::dot`]. Parallel over rows; every output element is computed by exactly one thread, so the
//! result is independent of the thread count (N1).

use rayon::prelude::*;
use strata_gguf::vecdot::{has_kernel, vec_dot};
use strata_gguf::{GgmlType, GgufError, dequantize_row};

use crate::ops::dot;
use crate::quant::{ActQuant, quantize_q8_k};

/// An activation row quantised to Q8_K, as flat scales and quants (what the integer kernels read).
struct Q8KRow {
    d: Vec<f32>,
    qs: Vec<i8>,
}

impl Q8KRow {
    fn new(x: &[f32]) -> Self {
        let blocks = quantize_q8_k(x);
        Self {
            d: blocks.iter().map(|b| b.d).collect(),
            qs: blocks.iter().flat_map(|b| b.qs).collect(),
        }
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
        })
    }

    /// Dequantises row `r` into `out` (`out.len() == cols`).
    ///
    /// # Panics
    /// If `r >= rows` or `out` has the wrong length (programming errors).
    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        let src = &self.data[r * self.row_bytes..(r + 1) * self.row_bytes];
        dequantize_row(self.ty, src, out).expect("sizes validated in Matrix::new");
    }

    fn row_bytes_of(&self, r: usize) -> &[u8] {
        &self.data[r * self.row_bytes..(r + 1) * self.row_bytes]
    }

    /// `out[r] = dot(row r, x)` for all rows.
    ///
    /// Types with an integer kernel multiply the Q8_K-quantised activation directly (ggml's `vec_dot`); the rest
    /// dequantise the row and take the fixed-order f32 dot.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
        if has_kernel(self.ty) {
            let act = Q8KRow::new(x);
            out.par_chunks_mut(32).enumerate().for_each(|(ci, chunk)| {
                for (k, o) in chunk.iter_mut().enumerate() {
                    *o = vec_dot(self.ty, self.row_bytes_of(ci * 32 + k), &act.d, &act.qs)
                        .expect("has_kernel was checked");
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
                    self.row_into(ci * 32 + k, scratch);
                    *o = dot(scratch, x);
                }
            },
        );
    }

    /// `out[t][r] = dot(row r, x[t])` for `t` activation rows (`x` is `t * cols`, `out` is `t * rows`).
    ///
    /// Every weight row is dequantised once for all `t` activations; each result is bit-identical to what
    /// [`Self::matvec`] gives for that activation alone (same quantisation, same dot).
    pub fn matmul(&self, x: &[f32], t: usize, out: &mut [f32]) {
        assert_eq!(x.len(), t * self.cols);
        assert_eq!(out.len(), t * self.rows);
        if t == 0 {
            return;
        }
        if has_kernel(self.ty) {
            let acts: Vec<Q8KRow> = x.chunks(self.cols).map(Q8KRow::new).collect();
            let mut tmp = vec![0f32; self.rows * t];
            tmp.par_chunks_mut(t * 8)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    for (k, res) in chunk.chunks_mut(t).enumerate() {
                        let row = self.row_bytes_of(ci * 8 + k);
                        for (o, a) in res.iter_mut().zip(&acts) {
                            *o =
                                vec_dot(self.ty, row, &a.d, &a.qs).expect("has_kernel was checked");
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
        // computed row-major (row, token) so each worker owns whole rows, then transposed into token-major order
        let mut tmp = vec![0f32; self.rows * t];
        tmp.par_chunks_mut(t * 8).enumerate().for_each_init(
            || vec![0f32; self.cols],
            |scratch, (ci, chunk)| {
                for (k, res) in chunk.chunks_mut(t).enumerate() {
                    self.row_into(ci * 8 + k, scratch);
                    for (o, xt) in res.iter_mut().zip(&xs) {
                        *o = dot(scratch, xt);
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

    /// Dot of a single row with `x` (used for the one-output router/gate vectors).
    #[must_use]
    pub fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        let mut scratch = vec![0f32; self.cols];
        self.row_into(r, &mut scratch);
        dot(&scratch, &ActQuant::for_type(self.ty).apply(x))
    }
}
