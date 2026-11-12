//! The prefill GEMM (ADR 0030): for a large batch of token rows, a quantised weight matrix is dequantised to fp16 on the
//! device and multiplied by the fp16 activations with rocBLAS (f32 accumulation, f32 result), as llama.cpp's cuBLAS path
//! does for large batches. The weight scratch is shared by every matrix (stream order serialises its use) and grows on
//! demand; matrices over [`MAX_ELEMS`] values (an output head) never take this path.
#![allow(
    clippy::expect_used,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

use std::ffi::c_void;
use std::sync::Mutex;

use strata_gguf::GgmlType;

use crate::{Buffer, Hip, HipError, ffi};

/// The largest matrix (in values) the GEMM path dequantises into its scratch: 64 Mi values, 128 MiB of fp16.
pub(crate) const MAX_ELEMS: usize = 64 << 20;
/// The fewest token rows for which the GEMM beats the multi-column native launches.
pub(crate) const MIN_ROWS: usize = 32;

#[derive(Default)]
pub(crate) struct GemmState {
    inner: Mutex<Inner>,
}

#[derive(Default)]
struct Inner {
    /// The rocBLAS handle; 0 means not made yet, `usize::MAX` that making it failed.
    handle: usize,
    w: Option<Buffer>,
    x: Option<Buffer>,
}

impl Inner {
    fn ensure(slot: &mut Option<Buffer>, hip: &Hip, bytes: usize) -> Result<(), HipError> {
        if slot.as_ref().is_none_or(|b| b.bytes < bytes) {
            *slot = None;
            *slot = Some(hip.alloc(bytes)?);
        }
        Ok(())
    }
}

impl Drop for GemmState {
    fn drop(&mut self) {
        if let Ok(g) = self.inner.get_mut()
            && g.handle != 0
            && g.handle != usize::MAX
        {
            // SAFETY: the handle came from `strata_hip_blas_create` and is destroyed once.
            unsafe { ffi::strata_hip_blas_destroy(g.handle as *mut c_void) };
        }
    }
}

impl Hip {
    /// Whether `kind` has a device dequantiser for the GEMM path.
    #[must_use]
    pub fn gemm_kind_supported(kind: GgmlType) -> bool {
        // SAFETY: a pure capability query.
        unsafe { ffi::strata_hip_dequant_supported(kind.id() as i32) != 0 }
    }

    /// Whether the prefill GEMM is available on this device (rocBLAS opens and the build has the HIP backend).
    #[must_use]
    pub fn gemm_available(&self) -> bool {
        let mut g = self
            .gemm
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if g.handle == 0 {
            let mut h: *mut c_void = std::ptr::null_mut();
            // SAFETY: `h` receives the new handle; the stream is this device's own.
            let ok = unsafe { ffi::strata_hip_blas_create(&mut h, self.stream) == 0 };
            g.handle = if ok { h as usize } else { usize::MAX };
        }
        g.handle != usize::MAX
    }

    /// `y[t * n_out + r] = sum_k W[r][k] * x[t * n_in + k]` for `ntok` rows, through the fp16 GEMM: `weights` holds
    /// `n_out` rows of `n_in` values of `kind` (from byte `w_off`), `x` and `y` are f32.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a kind or size the path does not take or without rocBLAS; [`HipError::Hip`] on a
    /// failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        w_off: usize,
        x: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        ntok: usize,
    ) -> Result<(), HipError> {
        {
            let total = n_in * n_out;
            if !Self::gemm_kind_supported(kind) || total > MAX_ELEMS || !total.is_multiple_of(8) {
                return Err(HipError::Unsupported(
                    "the GEMM path does not take this matrix".into(),
                ));
            }
            if !self.gemm_available() {
                return Err(HipError::Unsupported("rocBLAS did not open".into()));
            }
            let mut g = self
                .gemm
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Inner::ensure(&mut g.w, self, total * 2)?;
            Inner::ensure(&mut g.x, self, ntok * n_in * 2)?;
            let (wb, xb) = (g.w.as_ref().expect("made"), g.x.as_ref().expect("made"));
            let check = |what: &str, code: i32| {
                if code == 0 {
                    Ok(())
                } else {
                    Err(HipError::Invalid(format!("{what} failed ({code})")))
                }
            };
            // SAFETY: the scratch buffers are sized for the shapes; `weights` holds `total` values from `w_off`.
            unsafe {
                check(
                    "dequantise",
                    ffi::strata_hip_dequant_f16(
                        kind.id() as i32,
                        weights.ptr.cast::<u8>().add(w_off).cast(),
                        wb.ptr,
                        total,
                        self.stream,
                    ),
                )?;
                check(
                    "f32 to f16",
                    ffi::strata_hip_f32_to_f16(x.ptr.cast(), xb.ptr, ntok * n_in, self.stream),
                )?;
                // row-major Y (ntok x n_out) = X (ntok x n_in) * W^T: column-major, C (n_out x ntok) = op(A) * B with
                // A = W as a column-major n_in x n_out matrix, transposed
                check(
                    "gemm",
                    ffi::strata_hip_gemm_f16(
                        g.handle as *mut c_void,
                        n_out as i32,
                        ntok as i32,
                        n_in as i32,
                        wb.ptr,
                        xb.ptr,
                        y.ptr,
                    ),
                )?;
            }
            Ok(())
        }
    }
}
