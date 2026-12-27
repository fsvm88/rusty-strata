//! What a dense product needs of its buffers (ADR 0041): one computation for the safe wrappers around the kernels. A size that does not
//! fit `usize` comes out as `usize::MAX`, which no buffer holds.
use strata_gguf::GgmlType;

use crate::mat::Mat;
use crate::{Buffer, HipError, fits, product};

/// The bytes of `rows` products of an `n_out` x `n_in` matrix with f32 rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MatvecNeed {
    /// The matrix, in its own blocks.
    pub(crate) weights: usize,
    /// The activation rows, as f32.
    pub(crate) input: usize,
    /// The result rows, as f32.
    pub(crate) output: usize,
}

/// A buffer and the byte its part of the product starts at.
type At<'a> = (&'a Buffer, usize);

/// # Errors
/// [`HipError::Invalid`] for a width that is not whole blocks of `kind`.
pub(crate) fn matvec_need(
    kind: GgmlType,
    n_in: usize,
    n_out: usize,
    rows: usize,
) -> Result<MatvecNeed, HipError> {
    Ok(MatvecNeed {
        weights: product(&[Mat::row_bytes_checked(kind, n_in)?, n_out]),
        input: product(&[rows, n_in, 4]),
        output: product(&[rows, n_out, 4]),
    })
}

impl MatvecNeed {
    /// Refuses the launch `what` when one of `weights`, `inputs` or `outputs` is too short; an activation in another form than f32
    /// is the wrapper's to check, with no `inputs` here.
    pub(crate) fn check(
        &self,
        what: &str,
        weights: &[At<'_>],
        inputs: &[At<'_>],
        outputs: &[At<'_>],
    ) -> Result<(), HipError> {
        for (part, buffers, need) in [
            ("weights", weights, self.weights),
            ("input", inputs, self.input),
            ("output", outputs, self.output),
        ] {
            if let Some((b, at)) = buffers.iter().find(|(b, at)| !fits(*at, need, b.bytes)) {
                return Err(HipError::Invalid(format!(
                    "{what}: the {part} needs {need} bytes at {at} of a {}-byte buffer",
                    b.bytes
                )));
            }
        }
        Ok(())
    }
}

/// Refuses the launch `what` when the quantised activation `b` is shorter than `need` bytes.
pub(crate) fn check_activation(what: &str, b: &Buffer, need: usize) -> Result<(), HipError> {
    if b.bytes < need {
        return Err(HipError::Invalid(format!(
            "{what}: the quantised input needs {need} bytes of a {}-byte buffer",
            b.bytes
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(bytes: usize) -> std::mem::ManuallyDrop<Buffer> {
        // only its size is read
        Buffer::borrowed(std::ptr::null_mut(), bytes, true)
    }

    // covers S11-R011
    #[test]
    fn a_product_needs_whole_blocks_and_f32_rows() {
        for (kind, n_in, weights) in [
            (GgmlType::F32, 64, 64 * 4 * 3),
            (GgmlType::Bf16, 64, 64 * 2 * 3),
            (GgmlType::Q8_0, 64, 68 * 3),
            (GgmlType::Q4K, 512, 288 * 3),
        ] {
            let need = matvec_need(kind, n_in, 3, 5).unwrap();
            assert_eq!(need.weights, weights, "{}", kind.name());
            assert_eq!((need.input, need.output), (5 * n_in * 4, 5 * 3 * 4));
        }
        assert!(matvec_need(GgmlType::Q8_0, 33, 3, 1).is_err());
        let huge = matvec_need(GgmlType::F32, 1 << 40, 1 << 40, 1 << 40).unwrap();
        assert_eq!(
            (huge.weights, huge.input, huge.output),
            (usize::MAX, usize::MAX, usize::MAX)
        );
    }

    // covers S11-R011
    #[test]
    fn each_buffer_one_byte_short_is_named() {
        let need = matvec_need(GgmlType::Q8_0, 64, 3, 2).unwrap();
        let (w, x, y) = (buffer(204 + 8), buffer(512), buffer(24 + 4));
        let check = |w_at, x_at, y_at| {
            need.check("test", &[(&w, 0), (&w, w_at)], &[(&x, x_at)], &[(&y, y_at)])
                .map_err(|e| e.to_string())
        };
        assert_eq!(check(8, 0, 4), Ok(()));
        for (r, says) in [
            (check(9, 0, 0), "weights"),
            (check(0, 1, 0), "input"),
            (check(0, 0, 5), "output"),
            (check(usize::MAX, 0, 0), "weights"),
        ] {
            assert!(r.clone().unwrap_err().contains(says), "{r:?}");
        }
        assert!(check_activation("test", &x, 512).is_ok());
        assert!(check_activation("test", &x, 513).is_err());
    }
}
