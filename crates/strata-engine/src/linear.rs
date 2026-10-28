//! Matrix-vector products over (possibly quantised) GGUF weights (spec S04/S11).
//!
//! Reference semantics: each row is dequantised to f32 (bit-exact to ggml, S01) and dotted with the f32 activation using
//! the fixed-order [`crate::ops::dot`]. Parallel over rows; every output element is computed by exactly one thread, so the
//! result is independent of the thread count (N1).

use rayon::prelude::*;
use strata_gguf::{GgmlType, GgufError, dequantize_row};

use crate::ops::dot;
use crate::quant::ActQuant;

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

    /// `out[r] = dot(row r, x)` for all rows.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(out.len(), self.rows);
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
