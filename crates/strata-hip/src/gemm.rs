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

use crate::shapes::{check_activation, matvec_need};
use crate::{Buffer, Hip, HipError, check, ffi};

/// The largest matrix (in values) the GEMM path dequantises into its scratch: 96 Mi values, 192 MiB of fp16 (a 27B dense
/// model's FFN matrices are 89 Mi values).
pub(crate) const MAX_ELEMS: usize = 96 << 20;
/// The fewest token rows for which the GEMM beats the multi-column native launches.
pub(crate) const MIN_ROWS: usize = 32;
/// The most K splits of the few-token int8 kernel, and the widest matrix (in rows) that may split: the partial planes take
/// `SPLIT_MAX * 16 * SPLIT_MAX_ROWS` floats.
pub(crate) const SPLIT_MAX: usize = 8;
pub(crate) const SPLIT_MAX_ROWS: usize = 24576;
pub(crate) const PART_BYTES: usize = SPLIT_MAX * 16 * SPLIT_MAX_ROWS * 4;

/// Whether the int8 matrix cores take a matrix: ternary weights of whole blocks across and whole tiles down.
pub(crate) fn mmq_takes(kind: GgmlType, (n_in, n_out): (usize, usize)) -> bool {
    matches!(kind, GgmlType::Q2_0 | GgmlType::Pq2_0)
        && n_in.is_multiple_of(128)
        && n_out.is_multiple_of(64)
}

/// # Errors
/// [`HipError::Unsupported`] for a matrix the int8 matrix cores do not take ([`mmq_takes`]) or no tokens.
pub(crate) fn check_mmq(
    kind: GgmlType,
    shape: (usize, usize),
    ntok: usize,
) -> Result<(), HipError> {
    if mmq_takes(kind, shape) && ntok > 0 {
        return Ok(());
    }
    Err(HipError::Unsupported(
        "the int8 matrix-core path takes Q2_0 or PQ2_0 with n_in % 128 == 0 and n_out % 64 == 0"
            .into(),
    ))
}

/// Whether few tokens on a narrow matrix split K over more workgroups; their partial planes fit [`PART_BYTES`].
fn splits(n_out: usize, ntok: usize) -> bool {
    ntok <= 16 && n_out < SPLIT_MAX_ROWS
}

/// The kernels' arguments for the partial planes `part`: where they are and into how many parts K splits.
pub(crate) fn split_args(part: Option<&Buffer>) -> (*mut f32, i32) {
    part.map_or((std::ptr::null_mut(), 1), |p| {
        (p.ptr.cast(), SPLIT_MAX as i32)
    })
}

#[cfg(test)]
mod mmq_shape_tests {
    use super::{GgmlType, PART_BYTES, SPLIT_MAX, SPLIT_MAX_ROWS, check_mmq, mmq_takes, splits};

    #[test]
    fn the_int8_cores_take_whole_ternary_tiles() {
        for kind in [GgmlType::Q2_0, GgmlType::Pq2_0] {
            assert!(mmq_takes(kind, (128, 64)) && mmq_takes(kind, (5120, 27_648)));
            for shape in [(64, 64), (129, 64), (128, 32), (128, 65)] {
                assert!(!mmq_takes(kind, shape), "{shape:?}");
            }
            assert!(check_mmq(kind, (128, 64), 1).is_ok());
            assert!(check_mmq(kind, (128, 64), 0).is_err());
            assert!(check_mmq(kind, (128, 32), 1).is_err());
        }
        assert!(!mmq_takes(GgmlType::Ptq1_0, (128, 64)) && !mmq_takes(GgmlType::Q8_0, (128, 64)));
    }

    #[test]
    fn a_split_product_fits_the_partial_planes() {
        for (n_out, ntok, want) in [
            (SPLIT_MAX_ROWS - 64, 16, true),
            (SPLIT_MAX_ROWS, 16, false),
            (64, 17, false),
            (64, 1, true),
        ] {
            assert_eq!(splits(n_out, ntok), want, "{n_out} {ntok}");
            assert!(!want || SPLIT_MAX * ntok * n_out * 4 <= PART_BYTES);
        }
    }
}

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
    /// The Q8_1 rows of the int8 matrix-core path ([`Hip::mmq_f32`]).
    q: Option<Buffer>,
    /// The partial-sum planes of the split-K form for few tokens ([`Hip::mmq_rows`]).
    part: Option<Buffer>,
    /// The activation matrix a [`Hip::gemm_share_input`] scope converts once.
    share: Option<Share>,
    /// fp16 conversions of a GEMM input so far (S19-R127's test counts them).
    converts: u64,
}

/// The input a [`Hip::gemm_share_input`] scope names: its address and f32 count, and whether the input scratch `x` holds
/// its fp16 copy now.
struct Share {
    addr: usize,
    vals: usize,
    ready: bool,
}

/// The scope of [`Hip::gemm_share_input`]: the sharing ends when it drops.
#[must_use = "the sharing ends when the guard drops"]
pub(crate) struct GemmShare<'a> {
    hip: &'a Hip,
}

impl Drop for GemmShare<'_> {
    fn drop(&mut self) {
        self.hip
            .gemm
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .share = None;
    }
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

    /// The prompt-chunk or window product on Ternary Bonsai weights with the int8 matrix cores for `ntok` Q8_1 rows (see
    /// [`Self::mmq_rows_with`]); a narrow matrix with few tokens splits K over more workgroups through a shared scratch.
    ///
    /// # Errors
    /// As [`Self::mmq_rows_with`].
    pub(crate) fn mmq_rows(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        xq: &Buffer,
        y: &Buffer,
        (n_in, n_out): (usize, usize),
        ntok: usize,
    ) -> Result<(), HipError> {
        self.with_split(n_out, ntok, |part| {
            self.mmq_rows_with(kind, weights, xq, y, (n_in, n_out), ntok, part)
        })
    }

    /// Runs `launch` with the shared scratch for the partial planes when the product splits K ([`splits`]), else without.
    fn with_split(
        &self,
        n_out: usize,
        ntok: usize,
        launch: impl FnOnce(Option<&Buffer>) -> Result<(), HipError>,
    ) -> Result<(), HipError> {
        if !splits(n_out, ntok) {
            return launch(None);
        }
        let mut g = self
            .gemm
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Inner::ensure(&mut g.part, self, PART_BYTES)?;
        launch(g.part.as_ref())
    }

    /// The prompt-chunk product on activation rows already quantised with one scale per 128 values (the fused launches'
    /// per-128 output): `y[t * n_out + r]` for `ntok` rows of `xq`.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for another kind or shape; [`HipError::Invalid`] for a short buffer.
    pub(crate) fn mmq128_pre(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        xq: &Buffer,
        y: &Buffer,
        (n_in, n_out): (usize, usize),
        ntok: usize,
    ) -> Result<(), HipError> {
        self.with_split(n_out, ntok, |part| {
            self.mmq128_pre_with(kind, weights, xq, y, (n_in, n_out), ntok, part)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn mmq128_pre_with(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        xq: &Buffer,
        y: &Buffer,
        (n_in, n_out): (usize, usize),
        ntok: usize,
        part: Option<&Buffer>,
    ) -> Result<(), HipError> {
        check_mmq(kind, (n_in, n_out), ntok)?;
        matvec_need(kind, n_in, n_out, ntok)?.check("mmq128", &[(weights, 0)], &[], &[(y, 0)])?;
        check_activation("mmq128", xq, mmq128_bytes(n_in, ntok))?;
        let (planes, parts) = split_args(part);
        // SAFETY: the buffers hold the shapes checked above.
        check("mmq128 pre", unsafe {
            ffi::strata_hip_mmq128_pre(
                kind.id() as i32,
                weights.ptr,
                xq.ptr,
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                ntok as i32,
                planes,
                parts,
                self.stream,
            )
        })
    }

    /// Whether the int8 matrix-core path for the ternary types is on (default yes; `STRATA_MMQ=0` keeps the fp16 GEMM).
    #[must_use]
    pub(crate) fn mmq_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| strata_gguf::switch::default_on("STRATA_MMQ"))
    }

    /// Whether a one-row Ternary Bonsai decode launches the gate and up projections as one pair kernel (default yes;
    /// `STRATA_BONSAI_PAIR=0` launches them singly).
    #[must_use]
    pub(crate) fn pair_launch_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| strata_gguf::switch::default_on("STRATA_BONSAI_PAIR"))
    }

    /// Whether a one-row Ternary Bonsai decode launches the q, k and v projections of an attention layer as one triple kernel
    /// (default yes, and only with the pair launches on; `STRATA_BONSAI_TRIPLE=0` launches q and then the k+v pair).
    #[must_use]
    pub(crate) fn triple_launch_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| strata_gguf::switch::default_on("STRATA_BONSAI_TRIPLE"))
    }

    /// Whether verify windows of 2 to 8 rows use one activation scale per 128 values too (default no; `STRATA_MMQ128_WINDOWS=1`
    /// turns it on: about 3-4% more MTP chat throughput, but the window then rounds its activations differently from the one-row
    /// decode, so the text can leave plain decoding's a few hundred tokens earlier than with Q8_1 windows).
    #[must_use]
    pub(crate) fn mmq128_windows_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            Self::mmq128_enabled() && strata_gguf::switch::default_off("STRATA_MMQ128_WINDOWS")
        })
    }

    /// Whether prompt chunks use one activation scale per 128 values (default yes; `STRATA_MMQ128=0` keeps Q8_1 blocks of 32).
    #[must_use]
    pub(crate) fn mmq128_enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| strata_gguf::switch::default_on("STRATA_MMQ128"))
    }

    /// `y[t * n_out + r] = sum_k W[r][k] * x[t * n_in + k]` for `ntok` f32 rows through the int8 matrix cores: the rows are
    /// quantised to Q8_1 into a shared scratch (stream order serialises its use), then multiplied with the Q2_0 or PQ2_0
    /// weights without dequantising them ([`Self::mmq_rows`]).
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a kind or shape the path does not take; [`HipError::Invalid`] for a short buffer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mmq_f32(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        x: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        ntok: usize,
    ) -> Result<(), HipError> {
        if !Self::mmq_enabled() || !self.fast_matvec() {
            return Err(HipError::Unsupported(
                "the int8 matrix-core path is off".into(),
            ));
        }
        check_mmq(kind, (n_in, n_out), ntok)?;
        if !crate::f32_fits(0, n_in.saturating_mul(ntok), x.bytes) {
            return Err(HipError::Invalid(
                "mmq: the activation buffer is too small".into(),
            ));
        }
        let mut g = self
            .gemm
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if ntok > 16 && Self::mmq128_enabled() {
            // a prompt chunk: one activation scale per 128 values, one scaling per accumulator per step
            Inner::ensure(&mut g.q, self, mmq128_bytes(n_in, ntok))?;
            let q = g.q.as_ref().expect("scratch just ensured");
            matvec_need(kind, n_in, n_out, ntok)?.check(
                "mmq128",
                &[(weights, 0)],
                &[],
                &[(y, 0)],
            )?;
            // SAFETY: the activation, scratch, weight and output buffers hold the shapes checked above.
            return check("mmq128", unsafe {
                ffi::strata_hip_mmq128(
                    kind.id() as i32,
                    weights.ptr,
                    x.ptr.cast(),
                    q.ptr,
                    y.ptr.cast(),
                    n_in as i32,
                    n_out as i32,
                    ntok as i32,
                    self.stream,
                )
            });
        }
        let need = Self::q8_1_rows_bytes(n_in, ntok);
        Inner::ensure(&mut g.q, self, need)?;
        let q = g.q.as_ref().expect("scratch just ensured");
        self.quantize_q8_1(x, q, n_in, ntok)?;
        self.mmq_rows_with(kind, weights, q, y, (n_in, n_out), ntok, None)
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

    /// Until the returned guard drops, the fp16 GEMMs ([`Self::gemm_f16`]) whose input is `x` with `vals` f32 values convert
    /// it to fp16 once (S19-R127): the first such call makes the copy in the GEMM's input scratch and the next ones read
    /// it. A GEMM on any other input takes that scratch, so the next call on `x` converts it again. The results are the
    /// unshared calls' bit for bit (the same fp16 bits go into the same GEMM). The caller must not write `x` while the
    /// guard lives; the stream orders everything else. One scope at a time: a new one replaces the last, and either
    /// guard's drop ends the sharing.
    pub(crate) fn gemm_share_input(&self, x: &Buffer, vals: usize) -> GemmShare<'_> {
        self.gemm
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .share = Some(Share {
            addr: x.ptr as usize,
            vals,
            ready: false,
        });
        GemmShare { hip: self }
    }

    /// fp16 conversions of GEMM inputs made so far.
    #[cfg(test)]
    pub(crate) fn gemm_input_converts(&self) -> u64 {
        self.gemm
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .converts
    }

    /// `y[t * n_out + r] = sum_k W[r][k] * x[t * n_in + k]` for `ntok` rows, through the fp16 GEMM: `weights` holds
    /// `n_out` rows of `n_in` values of `kind` (from byte `w_off`), `x` and `y` are f32. Inside a
    /// [`Self::gemm_share_input`] scope on `x` the fp16 copy of `x` is made once.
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
            let total = n_in
                .checked_mul(n_out)
                .ok_or_else(|| HipError::Invalid("the GEMM matrix size overflows".into()))?;
            if ntok == 0 || n_in == 0 || n_out == 0 {
                return Err(HipError::Invalid(
                    "the GEMM needs a nonzero row count and matrix shape".into(),
                ));
            }
            if !Self::gemm_kind_supported(kind) || total > MAX_ELEMS || !total.is_multiple_of(8) {
                return Err(HipError::Unsupported(
                    "the GEMM path does not take this matrix".into(),
                ));
            }
            if !self.gemm_available() {
                return Err(HipError::Unsupported("rocBLAS did not open".into()));
            }
            // A safe API must not hand rocBLAS/hipBLASLt a short buffer: check the weight rows and both activation
            // matrices before any launch (the sibling `matvec_rows` does the same).
            matvec_need(kind, n_in, n_out, ntok)?.check(
                "gemm_f16",
                &[(weights, w_off)],
                &[(x, 0)],
                &[(y, 0)],
            )?;
            // the check above has shown that the product fits
            let x_vals = ntok * n_in;
            let mut g = self
                .gemm
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Inner::ensure(&mut g.w, self, total * 2)?;
            // S19-R127: inside a sharing scope on this input the scratch may already hold its fp16 copy; a GEMM on any
            // other input is about to overwrite (or regrow) the scratch, so the copy is gone
            let shared = g
                .share
                .as_ref()
                .is_some_and(|s| s.addr == x.ptr as usize && s.vals == x_vals);
            let fits = g.x.as_ref().is_some_and(|b| b.bytes >= x_vals * 2);
            let reuse = shared && fits && g.share.as_ref().is_some_and(|s| s.ready);
            if let Some(s) = g.share.as_mut() {
                s.ready &= shared;
            }
            Inner::ensure(&mut g.x, self, x_vals * 2)?;
            let (wb, xb) = (g.w.as_ref().expect("made"), g.x.as_ref().expect("made"));
            // SAFETY: the scratch buffers are sized for the shapes; `weights` holds `total` values from `w_off`.
            unsafe {
                crate::check(
                    "dequantise",
                    ffi::strata_hip_dequant_f16(
                        kind.id() as i32,
                        weights.ptr.cast::<u8>().add(w_off).cast(),
                        wb.ptr,
                        total,
                        self.stream,
                    ),
                )?;
                if !reuse {
                    crate::check(
                        "f32 to f16",
                        ffi::strata_hip_f32_to_f16(x.ptr.cast(), xb.ptr, x_vals, self.stream),
                    )?;
                }
                // row-major Y (ntok x n_out) = X (ntok x n_in) * W^T: column-major, C (n_out x ntok) = op(A) * B with
                // A = W as a column-major n_in x n_out matrix, transposed
                gemm_status(ffi::strata_hip_gemm_f16(
                    g.handle as *mut c_void,
                    n_out as i32,
                    ntok as i32,
                    n_in as i32,
                    wb.ptr,
                    xb.ptr,
                    y.ptr,
                ))?;
            }
            if !reuse {
                g.converts += 1;
                if let Some(s) = g.share.as_mut().filter(|_| shared) {
                    // the scratch holds this input's fp16 copy until a GEMM on another input
                    s.ready = true;
                }
            }
            Ok(())
        }
    }
}

/// Bytes of `rows` activation rows with one scale per 128 values: 128 codes, a scale and their sums.
fn mmq128_bytes(n_in: usize, rows: usize) -> usize {
    crate::product(&[rows, n_in / 128, 144])
}

/// The result of the GEMM call: our own argument checks and a missing backend as every wrapper reports them, another code is a
/// rocBLAS status, which has no HIP error text.
fn gemm_status(code: i32) -> Result<(), HipError> {
    if code <= 0 || (crate::FIRST_VALIDATION..=crate::LAST_VALIDATION).contains(&code) {
        return check("gemm", code);
    }
    Err(HipError::Hip {
        op: "gemm",
        code,
        message: format!("rocBLAS status {code}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_gemm_is_a_device_error_and_a_refused_one_is_not() {
        assert!(gemm_status(0).is_ok());
        assert!(matches!(
            gemm_status(4),
            Err(HipError::Hip { op: "gemm", code: 4, message }) if message == "rocBLAS status 4"
        ));
        assert!(matches!(
            gemm_status(crate::FIRST_VALIDATION),
            Err(HipError::Invalid(_))
        ));
    }
}
