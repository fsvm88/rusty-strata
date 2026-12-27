//! A model file's tensors as the device loaders take them: checked by the shared reader (S01-R035, ADR 0059), of a kind the
//! kernels run and without non-finite values. No device is needed for any of this.

use rayon::prelude::*;
use strata_engine::hadamard::Transform;
use strata_gguf::{Dims, GgmlType, GgufError, GgufSet, TensorView, dequantize_row};

use crate::HipError;
use crate::mat::check_finite_values;

impl From<GgufError> for HipError {
    fn from(e: GgufError) -> Self {
        Self::Invalid(e.to_string())
    }
}

/// The tensor `name` as a `[cols, rows]` matrix or a stack of `experts` of them, which the file may pad with ones or store
/// flat; `runs` says which kinds the caller has kernels for.
///
/// # Errors
/// [`HipError::Invalid`] for a missing tensor, another shape or length, or a non-finite value; [`HipError::Unsupported`] for
/// a kind without a kernel.
pub(crate) fn weights<'a>(
    set: &'a GgufSet,
    name: &str,
    (cols, rows, experts): (usize, usize, usize),
    runs: fn(GgmlType) -> bool,
) -> Result<TensorView<'a>, HipError> {
    let t = set.view(name, &[cols, rows, experts], Dims::PaddedOrFlat)?;
    if !runs(t.ty) {
        return Err(HipError::Unsupported(format!(
            "{name}: weight kind {} has no HIP kernel",
            t.ty.name()
        )));
    }
    check_finite_values(name, t.ty, t.data)?;
    Ok(t)
}

/// The rows `tokens` of the embedding table `data` (`e` values of `kind` each), one after the other, mapped back by `latent`
/// when the table is stored rotated. The rows are independent: a prompt chunk's are read in parallel.
///
/// # Errors
/// [`HipError::Invalid`] for a token outside the table.
pub(crate) fn embed_rows(
    (kind, data): (GgmlType, &[u8]),
    e: usize,
    tokens: &[u32],
    latent: Option<&Transform>,
) -> Result<Vec<f32>, HipError> {
    let rb = crate::mat::Mat::row_bytes_checked(kind, e)?;
    let read = |out: &mut [f32], token: u32| -> Result<(), HipError> {
        let src = (token as usize)
            .checked_mul(rb)
            .and_then(|at| data.get(at..at.checked_add(rb)?))
            .ok_or_else(|| HipError::Invalid(format!("embedding row {token} outside the table")))?;
        dequantize_row(kind, src, out)
            .map_err(|e| HipError::Invalid(format!("embedding row {token}: {e}")))?;
        if let Some(t) = latent {
            out.copy_from_slice(&t.apply(out));
        }
        Ok(())
    };
    let mut rows = vec![0f32; tokens.len() * e];
    if let [token] = tokens {
        read(&mut rows, *token)?;
    } else {
        rows.par_chunks_mut(e)
            .zip(tokens.par_iter())
            .try_for_each(|(out, &token)| read(out, token))?;
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::{exact_kind, loadable_kind};
    use strata_gguf::writer::{TensorSpec, write_gguf};

    fn file(tensors: &[(&str, &[u64], GgmlType, Vec<u8>)]) -> GgufSet {
        let ts: Vec<TensorSpec> = tensors
            .iter()
            .map(|(name, dims, ty, data)| TensorSpec {
                name: (*name).to_owned(),
                dims: dims.to_vec(),
                ty: *ty,
                data: data.clone(),
            })
            .collect();
        GgufSet::from_bytes(write_gguf(&[], &ts, 32)).unwrap()
    }

    fn floats(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn a_stack_is_taken_however_the_file_stores_it() {
        let data = floats(&[1.0; 24]);
        let f32s = GgmlType::F32;
        let set = file(&[
            ("stack", &[4, 3, 2], f32s, data.clone()),
            ("flat", &[4, 6], f32s, data.clone()),
            ("padded", &[4, 6, 1, 1], f32s, data.clone()),
            ("turned", &[3, 4, 2], f32s, data.clone()),
            ("vector", &[24], f32s, data),
        ]);
        for name in ["stack", "flat"] {
            let t = weights(&set, name, (4, 3, 2), exact_kind).unwrap();
            assert_eq!((t.data.len(), t.row_bytes), (96, 16), "{name}");
        }
        assert!(weights(&set, "padded", (4, 6, 1), exact_kind).is_ok());
        assert!(weights(&set, "vector", (24, 1, 1), exact_kind).is_ok());
        for name in ["turned", "vector", "gone"] {
            let e = weights(&set, name, (4, 3, 2), exact_kind);
            assert!(
                matches!(&e, Err(HipError::Invalid(m)) if m.contains(name)),
                "{e:?}"
            );
        }
    }

    #[test]
    fn a_kind_without_a_kernel_and_a_bad_value_are_refused() {
        let set = file(&[
            ("trits", &[128, 1], GgmlType::Ptq1_0, vec![0; 28]),
            ("nan", &[2, 1], GgmlType::F32, floats(&[1.0, f32::NAN])),
        ]);
        let e = weights(&set, "trits", (128, 1, 1), exact_kind);
        assert!(matches!(e, Err(HipError::Unsupported(m)) if m.contains("no HIP kernel")));
        assert!(weights(&set, "trits", (128, 1, 1), loadable_kind).is_ok());
        let e = weights(&set, "nan", (2, 1, 1), exact_kind);
        assert!(matches!(e, Err(HipError::Invalid(m)) if m.contains("at value 1")));
    }

    #[test]
    fn embedding_rows_come_in_the_order_of_the_tokens() {
        let table = floats(&(0..12).map(|v| v as f32).collect::<Vec<_>>());
        let rows = |tokens: &[u32]| embed_rows((GgmlType::F32, &table), 3, tokens, None);
        assert_eq!(rows(&[3]).unwrap(), [9.0, 10.0, 11.0]);
        assert_eq!(
            rows(&[2, 0, 2]).unwrap(),
            [6.0, 7.0, 8.0, 0.0, 1.0, 2.0, 6.0, 7.0, 8.0]
        );
        assert_eq!(rows(&[]).unwrap(), [0f32; 0]);
        for tokens in [&[4][..], &[0, 4], &[u32::MAX]] {
            assert!(
                rows(tokens)
                    .unwrap_err()
                    .to_string()
                    .contains("outside the table")
            );
        }
        // half a block per row cannot be read
        assert!(embed_rows((GgmlType::Q8_0, &table), 16, &[0], None).is_err());
    }
}
