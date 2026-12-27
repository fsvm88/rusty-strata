//! A tensor's bytes, checked against the shape a loader expects (S01-R035, ADR 0059).
//!
//! The rules are pure functions over types, dims and lengths; [`GgufSet::view`] applies them to a named tensor.

use crate::dequant::dequantize_row;
use crate::error::{GgufError, Result};
use crate::set::GgufSet;
use crate::types::GgmlType;

/// How the stored dims must match the wanted ones (innermost first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dims {
    /// The same dims.
    Exact,
    /// The same dims once trailing ones are dropped from both: some converters pad a matrix to `[cols, rows, 1, 1]`, and
    /// a matrix of one row may be stored as a vector.
    Padded,
    /// As [`Self::Padded`], and a stack `[cols, rows, n]` may also be stored as `[cols, rows * n]`: the same bytes.
    PaddedOrFlat,
    /// Any dims with as many values as wanted.
    Count,
}

/// The product of `dims`, or `None` when it overflows.
fn product(dims: &[u64]) -> Option<u64> {
    dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d))
}

/// `dims` without its trailing ones.
fn trimmed(dims: &[u64]) -> &[u64] {
    let end = dims.iter().rposition(|&d| d != 1).map_or(0, |i| i + 1);
    &dims[..end]
}

impl Dims {
    /// Does a tensor stored with the dims `found` have the shape `want` under this rule?
    #[must_use]
    pub fn accept(self, found: &[u64], want: &[u64]) -> bool {
        match self {
            Self::Exact => found == want,
            Self::Padded => trimmed(found) == trimmed(want),
            Self::PaddedOrFlat => {
                Self::Padded.accept(found, want)
                    || matches!((found, want), (&[c, all], &[cols, rows, n])
                        if c == cols && rows.checked_mul(n) == Some(all))
            }
            Self::Count => product(found).is_some_and(|n| Some(n) == product(want)),
        }
    }
}

impl GgmlType {
    /// The bytes of one row of `cols` values; `None` when that is not a whole number of blocks, or overflows.
    #[must_use]
    pub fn row_bytes(self, cols: usize) -> Option<usize> {
        let block = self.block_elems();
        if !cols.is_multiple_of(block) {
            return None;
        }
        (cols / block).checked_mul(self.block_bytes())
    }
}

/// The bytes of one row of the tensor `name`, stored as `len` bytes of `ty` with the dims `found`, when it has the shape
/// `want` under `rule`. Under [`Dims::Count`] the whole tensor is one row.
///
/// # Errors
/// [`GgufError::Shape`], [`GgufError::RowNotBlockMultiple`], [`GgufError::BadDims`] when the size overflows, and
/// [`GgufError::WrongLength`].
pub fn check_shape(
    name: &str,
    (ty, found, len): (GgmlType, &[u64], usize),
    want: &[u64],
    rule: Dims,
) -> Result<usize> {
    if !rule.accept(found, want) {
        return Err(GgufError::Shape {
            tensor: name.to_owned(),
            want: want.to_vec(),
            found: found.to_vec(),
        });
    }
    let overflow = || GgufError::BadDims {
        tensor: name.to_owned(),
        dims: want.to_vec(),
    };
    let (width, rows) = match (rule, want) {
        (Dims::Count, _) => (product(want), Some(1)),
        (_, [width, rest @ ..]) => (Some(*width), product(rest)),
        (_, []) => (None, None),
    };
    let width = width.ok_or_else(overflow)?;
    let block = ty.block_elems() as u64;
    if !width.is_multiple_of(block) {
        return Err(GgufError::RowNotBlockMultiple {
            tensor: name.to_owned(),
            ne0: width,
            block,
            ty: ty.name(),
        });
    }
    let row = usize::try_from(width)
        .ok()
        .and_then(|w| ty.row_bytes(w))
        .ok_or_else(overflow)?;
    let total = rows
        .and_then(|r| usize::try_from(r).ok())
        .and_then(|r| r.checked_mul(row))
        .ok_or_else(overflow)?;
    if len != total {
        return Err(GgufError::WrongLength {
            tensor: name.to_owned(),
            found: len,
            want: total,
        });
    }
    Ok(row)
}

/// A tensor's type and bytes, known to have the shape they were asked for with.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    /// Storage type.
    pub ty: GgmlType,
    /// The tensor's bytes.
    pub data: &'a [u8],
    /// Bytes of one row (of the whole tensor under [`Dims::Count`]).
    pub row_bytes: usize,
}

impl<'a> TensorView<'a> {
    /// The first `rows` rows and the others; `None` when there are not that many.
    #[must_use]
    pub fn split_rows(self, rows: usize) -> Option<(Self, Self)> {
        let (a, b) = self
            .data
            .split_at_checked(rows.checked_mul(self.row_bytes)?)?;
        Some((Self { data: a, ..self }, Self { data: b, ..self }))
    }

    /// Every value as `f32` (exact for the float types).
    ///
    /// # Errors
    /// As [`dequantize_row`]; not for a view [`GgufSet::view`] returned.
    pub fn to_f32(self) -> Result<Vec<f32>> {
        let n = self.data.len() / self.ty.block_bytes() * self.ty.block_elems();
        let mut out = vec![0f32; n];
        dequantize_row(self.ty, self.data, &mut out)?;
        Ok(out)
    }
}

impl GgufSet {
    /// The tensor `name` as the shape `want` (innermost dim first), with its dims compared by `rule`.
    ///
    /// # Errors
    /// [`GgufError::NoSuchTensor`], those of [`check_shape`] and of [`GgufSet::tensor_data`].
    pub fn view(&self, name: &str, want: &[usize], rule: Dims) -> Result<TensorView<'_>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| GgufError::NoSuchTensor(name.to_owned()))?;
        let want: Vec<u64> = want.iter().map(|&d| d as u64).collect();
        let data = self.tensor_data(name)?;
        let row_bytes = check_shape(name, (info.ty, &info.dims, data.len()), &want, rule)?;
        Ok(TensorView {
            ty: info.ty,
            data,
            row_bytes,
        })
    }

    /// The `n` values of the tensor `name` as `f32`, whatever its dims.
    ///
    /// # Errors
    /// As [`Self::view`].
    pub fn values(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        self.view(name, &[n], Dims::Count)?.to_f32()
    }
}
