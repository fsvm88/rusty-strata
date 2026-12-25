//! AVX2 versions of the integer kernels in [`crate::vecdot`] (spec S11-R010, ADR 0007).
//!
//! This is the workspace's only SIMD module. It is one of the audited `unsafe` sites in
//! `ai-docs/unsafe-allowlist.txt`. Each kernel computes exactly the integer quantities its scalar twin computes; the
//! float combination is the shared generic code in `vecdot` (the `*_dot_with` functions), so results are bit-identical
//! to `vecdot::vec_dot_scalar`.
//!
//! Dispatch: [`enabled`] is true when the CPU reports AVX2 at run time and `STRATA_NO_SIMD` is unset, empty or `0`.
//! It is read once per process. On other architectures it is always false.

#![allow(unsafe_code)]

use std::sync::OnceLock;

use crate::GgmlType;

/// Whether the AVX2 kernels are used: AVX2 detected at run time and `STRATA_NO_SIMD` not set to a value other than
/// `0` or empty. Read once per process.
#[must_use]
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !disabled_by_env() && cpu_has_avx2())
}

fn disabled_by_env() -> bool {
    std::env::var_os("STRATA_NO_SIMD").is_some_and(|v| !v.is_empty() && v != "0")
}

#[cfg(target_arch = "x86_64")]
fn cpu_has_avx2() -> bool {
    // every AVX2 x86-64 CPU has FMA and F16C; the llama-order Q8_0 kernel needs FMA, the four-block drivers F16C
    std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c")
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu_has_avx2() -> bool {
    false
}

/// AVX2 dot of one weight row with the Q8_K activation, or `None` when the kernel is off or `ty` has no SIMD kernel
/// (the caller then uses the scalar kernel). Same arguments as [`crate::vecdot::vec_dot`].
#[must_use]
pub(crate) fn vec_dot(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if !enabled() {
            return None;
        }
        // SAFETY: `enabled()` returned true, so the running CPU supports AVX2, the only feature `dispatch` requires.
        unsafe { x86::dispatch(ty, row, d, qs) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ty, row, d, qs);
        None
    }
}

/// AVX2 dot for a Q8_0-activation type (Q8_0, IQ4_NL, Q2_0), or `None` when the kernel is off or `ty` has none.
/// Same arguments as [`crate::vecdot::vec_dot_q8_0`].
#[must_use]
pub(crate) fn vec_dot_q8_0(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
    #[cfg(target_arch = "x86_64")]
    {
        if !enabled() {
            return None;
        }
        // SAFETY: `enabled()` returned true, so the running CPU supports AVX2, FMA and F16C, the features `dispatch_q8_0`
        // requires.
        unsafe { x86::dispatch_q8_0(ty, row, d, qs) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (ty, row, d, qs);
        None
    }
}

/// AVX2 f32 dot with the same operations and order as `vecdot::dot_f32_scalar`, or `None` when the kernel is off.
#[must_use]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> Option<f32> {
    // the AVX2 kernel derives its bounds from `a` only; unequal lengths would read past `b` (the scalar twin panics)
    if a.len() != b.len() {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !enabled() {
            return None;
        }
        // SAFETY: `enabled()` returned true, so the running CPU supports AVX2, the only feature `x86::dot_f32` requires.
        Some(unsafe { x86::dot_f32(a, b) })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (a, b);
        None
    }
}

/// [`crate::vecdot::vec_dot_q8_0_many`] for `MXFP4` with AVX2, or `false` when the kernel is off.
#[must_use]
pub(crate) fn mxfp4_many(row: &[u8], acts: &[(&[f32], &[i8])], out: &mut [f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !enabled() {
            return false;
        }
        // SAFETY: `enabled()` returned true, so the running CPU supports AVX2, the only feature `x86::mxfp4_many` requires;
        // it reads its slices with bounds checks.
        unsafe { x86::mxfp4_many(row, acts, out) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (row, acts, out);
        false
    }
}

/// `y += x * k` with AVX2, one rounded multiply then one rounded add per element as the scalar loop does (no FMA), or `false`
/// when the kernel is off or the lengths differ.
#[must_use]
pub(crate) fn axpy_f32(y: &mut [f32], x: &[f32], k: f32) -> bool {
    if y.len() != x.len() {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !enabled() {
            return false;
        }
        // SAFETY: `enabled()` returned true, so the running CPU supports AVX2, the only feature `x86::axpy_f32` requires.
        unsafe { x86::axpy_f32(y, x, k) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = k;
        false
    }
}

/// [`crate::vecdot::axpy4_f32`] with AVX2, or `false` when the kernel is off or a length differs.
#[must_use]
pub(crate) fn axpy4_f32(y: &mut [f32], rows: [&[f32]; 4], k: [f32; 4]) -> bool {
    if rows.iter().any(|r| r.len() != y.len()) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !enabled() {
            return false;
        }
        // SAFETY: `enabled()` returned true, so the running CPU supports AVX2, the only feature `x86::axpy4_f32` requires.
        unsafe { x86::axpy4_f32(y, rows, k) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = k;
        false
    }
}

/// [`crate::vecdot::expf_ggml_f32`], or `false` when the kernel is off or the length is not a multiple of eight.
#[must_use]
pub(crate) fn expf_ggml_f32(x: &mut [f32], shift: f32) -> bool {
    if !x.len().is_multiple_of(8) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !enabled() || !std::arch::is_x86_feature_detected!("fma") {
            return false;
        }
        // SAFETY: AVX2 (`enabled()`) and FMA were both detected on the running CPU.
        unsafe { x86::expf_ggml_f32(x, shift) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = shift;
        false
    }
}

/// [`crate::vecdot::quantize_q8_0`], or `false` (nothing written) when the kernel is off. The caller has checked the lengths.
#[must_use]
pub(crate) fn quantize_q8_0(x: &[f32], d: &mut [f32], qs: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if !enabled() {
            return false;
        }
        // SAFETY: `enabled()` returned true, so the running CPU supports AVX2 and F16C, the features `x86::quantize_q8_0`
        // requires; it goes through its slices block by block, so lengths that do not fit cannot take it out of them.
        unsafe { x86::quantize_q8_0(x, d, qs) };
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (x, d, qs);
        false
    }
}

/// `bytes` as little-endian `f32`s without copying, or `None` when the address or length does not allow it.
#[must_use]
pub(crate) fn f32_view(bytes: &[u8]) -> Option<&[f32]> {
    if !cfg!(target_endian = "little") {
        return None;
    }
    // SAFETY: every bit pattern is a valid `f32`, and `align_to` puts only correctly aligned whole values in the middle part.
    let (head, mid, tail) = unsafe { bytes.align_to::<f32>() };
    (head.is_empty() && tail.is_empty()).then_some(mid)
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use crate::GgmlType;
    use crate::dequant::unpack_q3_k_scales;
    use crate::tables::{
        IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
        KVALUES_IQ4NL, KVALUES_MXFP4,
    };
    use crate::vecdot::{
        e8m0_to_f32_half, iq1_m_dot_with, iq2_s_dot_with, iq2_xs_dot_with, iq2_xxs_dot_with,
        iq3_s_dot_with, iq3_xxs_dot_with, k_dot_with, lanes_dot_with, mxfp4_dot_with,
        pq2_0_q8_k_with, q2_k_dot_with, q8_0_dot_with, q8_0_x4_dot_with, q8_1_style_dot_with,
        unpack_scales_mins,
    };

    /// `mxfp4_dot_with` for several activations: a block's nibbles are mapped and widened once, then each activation takes its
    /// integer sum and adds its own scaled term, in block order as alone.
    #[target_feature(enable = "avx2")]
    pub(super) fn mxfp4_many(row: &[u8], acts: &[(&[f32], &[i8])], out: &mut [f32]) {
        let table = load16_i8(&KVALUES_MXFP4);
        let m4 = _mm_set1_epi8(0x0F);
        out.fill(0.0);
        for (i, b) in row.as_chunks::<17>().0.iter().enumerate() {
            let q = load16_u8(&b[1..17]);
            let lo = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(table, _mm_and_si128(q, m4)));
            let hi = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(
                table,
                _mm_and_si128(_mm_srli_epi16::<4>(q), m4),
            ));
            let half = e8m0_to_f32_half(b[0]);
            for (&(d, qs), o) in acts.iter().zip(out.iter_mut()) {
                let q8 = &qs[i * 32..(i + 1) * 32];
                let y_lo = _mm256_cvtepi8_epi16(load16_i8(&q8[..16]));
                let y_hi = _mm256_cvtepi8_epi16(load16_i8(&q8[16..32]));
                let sum = hsum(_mm256_add_epi32(
                    _mm256_madd_epi16(y_lo, lo),
                    _mm256_madd_epi16(y_hi, hi),
                ));
                *o += (d[i] * half) * sum as f32;
            }
        }
    }

    /// `vecdot::quantize_q8_0_scalar`, eight values at a time.
    #[target_feature(enable = "avx2,f16c")]
    pub(super) fn quantize_q8_0(x: &[f32], d: &mut [f32], qs: &mut [u8]) {
        let magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MAX));
        let sign = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
        // the float before 0.5: added to a value just under a half, 0.5 itself would round the sum up to one
        let half = _mm256_set1_ps(0.5f32.next_down());
        let top = _mm256_set1_ps(127.0);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let blocks = x.as_chunks::<32>().0.iter();
        for ((x, d), qs) in blocks.zip(d).zip(qs.as_chunks_mut::<32>().0) {
            // SAFETY: the four loads read the block's 32 values; they take any address.
            let v = [0, 8, 16, 24].map(|at| unsafe { _mm256_loadu_ps(x.as_ptr().add(at)) });
            let mut most = _mm256_setzero_ps();
            for v in v {
                // of a NaN and a number `max` gives its second operand, so a NaN is never the largest, as with `f32::max`
                most = _mm256_max_ps(_mm256_and_ps(v, magnitude), most);
            }
            let m = _mm_max_ps(
                _mm256_castps256_ps128(most),
                _mm256_extractf128_ps::<1>(most),
            );
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let scale = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehdup_ps(m))) / 127.0;
            let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            let stored = _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_set_ss(scale));
            *d = _mm_cvtss_f32(_mm_cvtph_ps(stored));
            let inverse = _mm256_set1_ps(inverse);
            let q = v.map(|v| {
                let s = _mm256_mul_ps(v, inverse);
                // what `as i8` does with a NaN (0) and with a value above the range; the packs below saturate at -128
                let s = _mm256_and_ps(s, _mm256_cmp_ps::<_CMP_ORD_Q>(s, s));
                let s = _mm256_min_ps(s, top);
                // half away from zero, as `f32::round`
                let away = _mm256_or_ps(_mm256_and_ps(s, sign), half);
                _mm256_cvttps_epi32(_mm256_add_ps(s, away))
            });
            let packed = _mm256_packs_epi16(
                _mm256_packs_epi32(q[0], q[1]),
                _mm256_packs_epi32(q[2], q[3]),
            );
            let packed = _mm256_permutevar8x32_epi32(packed, order);
            // SAFETY: the store writes the block's 32 bytes and takes any address.
            unsafe { _mm256_storeu_si256(qs.as_mut_ptr().cast(), packed) };
        }
    }

    /// Entry point: only called after `enabled()` confirmed AVX2, which every kernel below is compiled for.
    #[target_feature(enable = "avx2")]
    pub(super) fn axpy_f32(y: &mut [f32], x: &[f32], k: f32) {
        let kv = _mm256_set1_ps(k);
        let (ys, yt) = y.as_chunks_mut::<8>();
        let (xs, xt) = x.as_chunks::<8>();
        for (y8, x8) in ys.iter_mut().zip(xs) {
            // SAFETY: both chunks are exactly eight `f32`s; the unaligned load and store take any address.
            unsafe {
                let v = _mm256_add_ps(
                    _mm256_loadu_ps(y8.as_ptr()),
                    _mm256_mul_ps(_mm256_loadu_ps(x8.as_ptr()), kv),
                );
                _mm256_storeu_ps(y8.as_mut_ptr(), v);
            }
        }
        for (y, &x) in yt.iter_mut().zip(xt) {
            *y += x * k;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn axpy4_f32(y: &mut [f32], rows: [&[f32]; 4], k: [f32; 4]) {
        let kv = k.map(|k| _mm256_set1_ps(k));
        let whole = y.len() / 8;
        let (ys, yt) = y.as_chunks_mut::<8>();
        let xs = rows.map(|r| r.as_chunks::<8>());
        let [a, b, c, d] = xs.map(|(x, _)| &x[..whole]);
        for ((((y8, a), b), c), d) in ys.iter_mut().zip(a).zip(b).zip(c).zip(d) {
            // SAFETY: every chunk is exactly eight `f32`s; the unaligned loads and store take any address.
            unsafe {
                let mut v = _mm256_loadu_ps(y8.as_ptr());
                for (x8, kv) in [a, b, c, d].into_iter().zip(kv) {
                    v = _mm256_add_ps(v, _mm256_mul_ps(_mm256_loadu_ps(x8.as_ptr()), kv));
                }
                _mm256_storeu_ps(y8.as_mut_ptr(), v);
            }
        }
        for ((_, xt), k) in xs.into_iter().zip(k) {
            for (y, &x) in yt.iter_mut().zip(xt) {
                *y += x * k;
            }
        }
    }

    /// ggml's `ggml_v_expf` (AVX2 and FMA) on `x - shift`; the one-lane form with its comments is `expf_ggml` in
    /// `strata-reference`. A length that is not a multiple of eight leaves the tail untouched (the caller rules it out).
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn expf_ggml_f32(x: &mut [f32], shift: f32) {
        let set = |v: f32| _mm256_set1_ps(v);
        let bits = |v: u32| _mm256_set1_epi32(v.cast_signed());
        let r = set(12_582_912.0);
        let log2e = set(f32::from_bits(0x3fb8_aa3b));
        let abs = _mm256_castsi256_ps(bits(0x7fff_ffff));
        let shift = set(shift);
        for x8 in x.as_chunks_mut::<8>().0 {
            // SAFETY: the chunk is exactly eight `f32`s; the unaligned load takes any address.
            let x = _mm256_sub_ps(unsafe { _mm256_loadu_ps(x8.as_ptr()) }, shift);
            let z = _mm256_fmadd_ps(x, log2e, r);
            let n = _mm256_sub_ps(z, r);
            let inner = _mm256_fnmadd_ps(n, set(0.693_145_75), x);
            let b = _mm256_fnmadd_ps(n, set(1.428_606_8e-6), inner);
            let e = _mm256_slli_epi32::<23>(_mm256_castps_si256(z));
            let k = _mm256_castsi256_ps(_mm256_add_epi32(e, bits(0x3f80_0000)));
            let u = _mm256_mul_ps(b, b);
            let t1 = _mm256_fmadd_ps(set(0.008_247_39), b, set(f32::from_bits(0x3d2b_9f17)));
            let t2 = _mm256_fmadd_ps(set(0.166_683_96), b, set(0.499_991_27));
            let j = _mm256_fmadd_ps(
                _mm256_fmadd_ps(t1, u, t2),
                u,
                _mm256_mul_ps(set(0.999_999_4), b),
            );
            let mut out = _mm256_fmadd_ps(j, k, k);
            let size = _mm256_and_ps(n, abs);
            let far = _mm256_cmp_ps::<_CMP_GT_OQ>(size, set(126.0));
            if _mm256_movemask_ps(far) != 0 {
                let low = _mm256_cmp_ps::<_CMP_LE_OQ>(n, _mm256_setzero_ps());
                let g = _mm256_and_si256(_mm256_castps_si256(low), bits(0x8200_0000));
                let s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, bits(0x7f00_0000)));
                let s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
                let two_steps = _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1);
                let beyond = _mm256_cmp_ps::<_CMP_GT_OQ>(size, set(192.0));
                let special = _mm256_blendv_ps(two_steps, _mm256_mul_ps(s1, s1), beyond);
                out = _mm256_blendv_ps(out, special, far);
            }
            // SAFETY: as the load.
            unsafe { _mm256_storeu_ps(x8.as_mut_ptr(), out) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn dispatch(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
        // The closures inherit `avx2` from this function, so the kernels they call need no `unsafe`.
        Some(match ty {
            GgmlType::Q2K => q2_k_dot_with(row, d, qs, |b, q8| q2_k_block(b, q8)),
            GgmlType::Q3K => lanes_dot_with(row, d, qs, 110, 108, |b, q8| q3_block(b, q8)),
            GgmlType::Q4K => k_dot_with(row, d, qs, 144, |b, q8| k_block(b, q8, false)),
            GgmlType::Q5K => k_dot_with(row, d, qs, 176, |b, q8| k_block(b, q8, true)),
            GgmlType::Q6K => lanes_dot_with(row, d, qs, 210, 208, |b, q8| q6_block(b, q8)),
            GgmlType::Iq4Xs => iq4_xs_row(row, d, qs),
            GgmlType::Iq2Xxs => iq2_xxs_dot_with(row, d, qs, |b, q8| iq2_xxs_bsum(b, q8)),
            GgmlType::Iq3Xxs => iq3_xxs_dot_with(row, d, qs, |b, q8| iq3_xxs_bsum(b, q8)),
            GgmlType::Iq2Xs => iq2_xs_dot_with(row, d, qs, |b, q8| iq2_xs_bsum(b, q8)),
            GgmlType::Iq2S => iq2_s_dot_with(row, d, qs, |b, q8| iq2_s_bsum(b, q8)),
            GgmlType::Iq3S => iq3_s_dot_with(row, d, qs, |b, q8| iq3_s_bsum(b, q8)),
            GgmlType::Iq1M => iq1_m_dot_with(row, d, qs, |b, q8| iq1_m_sums(b, q8)),
            GgmlType::Pq2_0 => pq2_0_q8_k_with(row, d, qs, |b, q8| pq2_0_sums(b, q8).iter().sum()),
            _ => return None,
        })
    }

    /// Entry point for the Q8_0-activation types: only called after `enabled()` confirmed AVX2.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) fn dispatch_q8_0(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
        Some(match ty {
            GgmlType::Q8_0 => q8_0_llama(row, d, qs),
            GgmlType::Iq4Nl => iq4_nl_row(row, d, qs),
            GgmlType::Q4_0 => q8_0_dot_with(row, d, qs, 18, |b, q8| q4_0_sum_avx(b, q8)),
            GgmlType::Q5_0 => q8_0_dot_with(row, d, qs, 22, |b, q8| q5_0_sum_avx(b, q8)),
            GgmlType::Q4_1 => {
                q8_1_style_dot_with(row, d, qs, 20, |b, q8, bb| q8_1_sums_avx(b, q8, bb))
            }
            GgmlType::Q5_1 => {
                q8_1_style_dot_with(row, d, qs, 24, |b, q8, bb| q8_1_sums_avx(b, q8, bb))
            }
            GgmlType::Q2_0 => q2_0_row(row, d, qs),
            GgmlType::Pq2_0 => q8_0_x4_dot_with::<34>(row, d, qs, 0, |b, q8| pq2_0_sums(b, q8)),
            GgmlType::Ptq1_0 => q8_0_x4_dot_with::<28>(row, d, qs, 26, |b, q8| ptq1_0_sums(b, q8)),
            GgmlType::Mxfp4 => mxfp4_dot_with(row, d, qs, |b, q8| mxfp4_sum(b, q8)),
            _ => return None,
        })
    }

    /// 32 bytes from the start of `s` (panics when shorter), unaligned.
    #[target_feature(enable = "avx2")]
    #[allow(
        clippy::expect_used,
        reason = "bounds-checked load: a short slice is a caller bug and must stop here, not read out of bounds (ADR 0040)"
    )]
    fn load32(s: &[u8]) -> __m256i {
        let a: &[u8; 32] = s[..32].try_into().expect("slice of 32 bytes");
        // SAFETY: `a` is a live 32-byte array, and an unaligned load needs no further alignment.
        unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
    }

    /// 32 signed bytes from the start of `s` (panics when shorter), unaligned.
    #[target_feature(enable = "avx2")]
    #[allow(
        clippy::expect_used,
        reason = "bounds-checked load: a short slice is a caller bug and must stop here, not read out of bounds (ADR 0040)"
    )]
    fn load32_i8(s: &[i8]) -> __m256i {
        let a: &[i8; 32] = s[..32].try_into().expect("slice of 32 bytes");
        // SAFETY: `a` is a live 32-byte array, and an unaligned load needs no further alignment.
        unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
    }

    /// 16 bytes from the start of `s` (panics when shorter), unaligned.
    #[target_feature(enable = "avx2")]
    #[allow(
        clippy::expect_used,
        reason = "bounds-checked load: a short slice is a caller bug and must stop here, not read out of bounds (ADR 0040)"
    )]
    fn load16_u8(s: &[u8]) -> __m128i {
        let a: &[u8; 16] = s[..16].try_into().expect("slice of 16 bytes");
        // SAFETY: `a` is a live 16-byte array, and an unaligned load needs no further alignment.
        unsafe { _mm_loadu_si128(a.as_ptr().cast()) }
    }

    /// 16 signed bytes from the start of `s` (panics when shorter), unaligned.
    #[target_feature(enable = "avx2")]
    #[allow(
        clippy::expect_used,
        reason = "bounds-checked load: a short slice is a caller bug and must stop here, not read out of bounds (ADR 0040)"
    )]
    fn load16_i8(s: &[i8]) -> __m128i {
        let a: &[i8; 16] = s[..16].try_into().expect("slice of 16 bytes");
        // SAFETY: `a` is a live 16-byte array, and an unaligned load needs no further alignment.
        unsafe { _mm_loadu_si128(a.as_ptr().cast()) }
    }

    /// Sum of the eight i32 lanes.
    #[target_feature(enable = "avx2")]
    fn hsum(v: __m256i) -> i32 {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x4E>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
        _mm_cvtsi128_si32(s)
    }

    /// Exact integer sums of one Q4_K (`has_qh` false) or Q5_K (true) block: `(total, sumi)` as in the scalar
    /// `vecdot::k_block_scalar`. The nibbles are at most 31, so `maddubs` (u8 x i8 into i16 pairs) cannot saturate.
    #[target_feature(enable = "avx2")]
    fn k_block(b: &[u8], q8: &[i8], has_qh: bool) -> (i32, i32) {
        let (scales, mins) = unpack_scales_mins(&b[4..16]);
        let (hm, ql) = if has_qh {
            (&b[16..48], &b[48..176])
        } else {
            (&b[0..0], &b[16..144])
        };
        let m4 = _mm256_set1_epi8(0x0F);
        let ones8 = _mm256_set1_epi8(1);
        // The sums are exact integers, so they accumulate in vector lanes and are reduced once at the end: the scale
        // (at most 63) multiplies the i16 pair sums inside `madd_epi16`, which cannot overflow (a pair sum is at most
        // 31 * 127 * 2, and its product with a scale at most 63 fits an i32 many times over). Integer addition is
        // associative, so the totals equal the per-product horizontal sums of the scalar kernel exactly.
        let (mut total, mut sumi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for j in 0..4 {
            let q = load32(&ql[j * 32..]);
            let mut lo = _mm256_and_si256(q, m4);
            let mut hi = _mm256_and_si256(_mm256_srli_epi16::<4>(q), m4);
            if has_qh {
                let h = load32(hm);
                let m_lo = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
                let m_hi = _mm256_set1_epi8((1u8 << (2 * j + 1)) as i8);
                let add16 = _mm256_set1_epi8(16);
                // the 5th bit adds 16 where it is set: compare the masked byte with the mask bit
                let set_lo =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h, m_lo), m_lo), add16);
                let set_hi =
                    _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h, m_hi), m_hi), add16);
                lo = _mm256_add_epi8(lo, set_lo);
                hi = _mm256_add_epi8(hi, set_hi);
            }
            let y_lo = load32_i8(&q8[j * 64..]);
            let y_hi = load32_i8(&q8[j * 64 + 32..]);
            let (sc_lo, sc_hi) = (
                _mm256_set1_epi16(i16::from(scales[2 * j])),
                _mm256_set1_epi16(i16::from(scales[2 * j + 1])),
            );
            let (mn_lo, mn_hi) = (
                _mm256_set1_epi16(i16::from(mins[2 * j])),
                _mm256_set1_epi16(i16::from(mins[2 * j + 1])),
            );
            total = _mm256_add_epi32(
                total,
                _mm256_madd_epi16(_mm256_maddubs_epi16(lo, y_lo), sc_lo),
            );
            total = _mm256_add_epi32(
                total,
                _mm256_madd_epi16(_mm256_maddubs_epi16(hi, y_hi), sc_hi),
            );
            sumi = _mm256_add_epi32(
                sumi,
                _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y_lo), mn_lo),
            );
            sumi = _mm256_add_epi32(
                sumi,
                _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y_hi), mn_hi),
            );
        }
        (hsum(total), hsum(sumi))
    }

    /// Per-lane sums `lanes[k]` of one Q6_K block, as the scalar `vecdot::q6_block_scalar` (exact i32).
    #[target_feature(enable = "avx2")]
    fn q6_block(b: &[u8], q8: &[i8]) -> [i32; 8] {
        let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
        let m4 = _mm256_set1_epi8(0x0F);
        let m30 = _mm256_set1_epi8(0x30);
        let c32 = _mm256_set1_epi8(32);
        let mut acc = _mm256_setzero_si256();
        for n in 0..2 {
            let q0 = load32(&ql[n * 64..]);
            let q1 = load32(&ql[n * 64 + 32..]);
            let h = load32(&qh[n * 32..]);
            // the four 6-bit groups of 32 values, as signed (value - 32); group t covers positions n*128 + 32t + l
            let groups = [
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(q0, m4),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(h), m30),
                    ),
                    c32,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(q1, m4),
                        _mm256_and_si256(_mm256_slli_epi16::<2>(h), m30),
                    ),
                    c32,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(q0), m4),
                        _mm256_and_si256(h, m30),
                    ),
                    c32,
                ),
                _mm256_sub_epi8(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(q1), m4),
                        _mm256_and_si256(_mm256_srli_epi16::<2>(h), m30),
                    ),
                    c32,
                ),
            ];
            for (t, a) in groups.into_iter().enumerate() {
                let pos = n * 128 + 32 * t;
                let y = load32_i8(&q8[pos..]);
                // lanes 0..16 belong to 16-value group pos/16, lanes 16..32 to group pos/16 + 1
                let p_lo = _mm256_mullo_epi16(
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(y)),
                    _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a)),
                );
                let p_hi = _mm256_mullo_epi16(
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(y)),
                    _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(a)),
                );
                // the scalar `lanes[l % 8]` fold: element k and k + 8 of each group land in lane k
                let f_lo = _mm_add_epi16(
                    _mm256_castsi256_si128(p_lo),
                    _mm256_extracti128_si256::<1>(p_lo),
                );
                let f_hi = _mm_add_epi16(
                    _mm256_castsi256_si128(p_hi),
                    _mm256_extracti128_si256::<1>(p_hi),
                );
                let s_lo = i32::from(sc[pos / 16] as i8);
                let s_hi = i32::from(sc[pos / 16 + 1] as i8);
                acc = _mm256_add_epi32(
                    acc,
                    _mm256_mullo_epi32(_mm256_cvtepi16_epi32(f_lo), _mm256_set1_epi32(s_lo)),
                );
                acc = _mm256_add_epi32(
                    acc,
                    _mm256_mullo_epi32(_mm256_cvtepi16_epi32(f_hi), _mm256_set1_epi32(s_hi)),
                );
            }
        }
        let mut out = [0i32; 8];
        // SAFETY: `out` is 32 writable bytes, and the store is unaligned.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), acc) };
        out
    }

    /// Sum of the four i32 lanes of a 128-bit vector.
    #[target_feature(enable = "avx2")]
    fn hsum128(v: __m128i) -> i32 {
        let s = _mm_add_epi32(v, _mm_shuffle_epi32::<0x4E>(v));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0xB1>(s));
        _mm_cvtsi128_si32(s)
    }

    /// The sums of the two 128-bit halves of eight i32 lanes: for a vector of 32 values folded to 16-bit pair sums,
    /// lanes `0..4` are the first 16 values and lanes `4..8` the last 16 (see [`q2_k_block`]).
    #[target_feature(enable = "avx2")]
    fn halves(v: __m256i) -> (i32, i32) {
        (
            hsum128(_mm256_castsi256_si128(v)),
            hsum128(_mm256_extracti128_si256::<1>(v)),
        )
    }

    /// Exact integer sums `(isum, summs)` of one Q2_K block, as `vecdot::q2_k_block_scalar`. The 2-bit fields are
    /// shifted down inside 16-bit lanes and masked to a byte, so the bits a lane shift carries between the two bytes of
    /// a word are masked off. `maddubs` (u8 x i8 into i16 pairs) cannot saturate: the quants are at most 3 and the
    /// activations 127, so a pair is at most 762 and its i32 pair sum 1524.
    #[target_feature(enable = "avx2")]
    fn q2_k_block(b: &[u8], q8: &[i8]) -> (i32, i32) {
        let (scales, qs) = (&b[0..16], &b[16..80]);
        let m3 = _mm256_set1_epi8(0x03);
        let ones8 = _mm256_set1_epi8(1);
        let ones16 = _mm256_set1_epi16(1);
        let (mut isum, mut summs) = (0i32, 0i32);
        for g in 0..8 {
            let q = load32(&qs[(g / 4) * 32..]);
            let q = match g % 4 {
                0 => q,
                1 => _mm256_srli_epi16::<2>(q),
                2 => _mm256_srli_epi16::<4>(q),
                _ => _mm256_srli_epi16::<6>(q),
            };
            let q = _mm256_and_si256(q, m3);
            let y = load32_i8(&q8[g * 32..]);
            let (lo, hi) = halves(_mm256_madd_epi16(_mm256_maddubs_epi16(q, y), ones16));
            let (y_lo, y_hi) = halves(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y), ones16));
            let (s_lo, s_hi) = (scales[2 * g], scales[2 * g + 1]);
            isum += i32::from(s_lo & 0xF) * lo + i32::from(s_hi & 0xF) * hi;
            summs += i32::from(s_lo >> 4) * y_lo + i32::from(s_hi >> 4) * y_hi;
        }
        (isum, summs)
    }

    /// Per-lane exact integer sums of one Q3_K block, as `vecdot::q3_block_scalar`. The 2-bit fields are shifted down
    /// inside 16-bit lanes and masked to a byte, so the bits a lane shift carries between the two bytes of a word are
    /// masked off. The fourth bit of a value is its bit of `hmask`; where it is clear the level is 4 lower, so 4 is
    /// removed with `andnot` (the byte holds -4 exactly). `mullo_epi16` is exact: a level is at most 4 in magnitude and
    /// an activation at most 128, so a pair sum is at most 1024.
    #[target_feature(enable = "avx2")]
    fn q3_block(b: &[u8], q8: &[i8]) -> [i32; 8] {
        let (hm, qs) = (&b[0..32], &b[32..96]);
        let scales = unpack_q3_k_scales(&b[96..108]);
        let m3 = _mm256_set1_epi8(0x03);
        let c4 = _mm256_set1_epi8(4);
        let h = load32(hm);
        let mut acc = _mm256_setzero_si256();
        for g in 0..8 {
            let bit = _mm256_set1_epi8((1u8 << g) as i8);
            let set = _mm256_cmpeq_epi8(_mm256_and_si256(h, bit), bit);
            let q = load32(&qs[(g / 4) * 32..]);
            let q = match g % 4 {
                0 => q,
                1 => _mm256_srli_epi16::<2>(q),
                2 => _mm256_srli_epi16::<4>(q),
                _ => _mm256_srli_epi16::<6>(q),
            };
            let level = _mm256_sub_epi8(_mm256_and_si256(q, m3), _mm256_andnot_si256(set, c4));
            let y = load32_i8(&q8[g * 32..]);
            // the 32 values are two 16-value sub-blocks with their own scale: lanes 0..8 take values l and l + 8
            for half in 0..2 {
                let (a, v) = if half == 0 {
                    (_mm256_castsi256_si128(level), _mm256_castsi256_si128(y))
                } else {
                    (
                        _mm256_extracti128_si256::<1>(level),
                        _mm256_extracti128_si256::<1>(y),
                    )
                };
                let p = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(a), _mm256_cvtepi8_epi16(v));
                let f = _mm_add_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
                let sc = i32::from(scales[2 * g + half]) - 32;
                acc = _mm256_add_epi32(
                    acc,
                    _mm256_mullo_epi32(_mm256_cvtepi16_epi32(f), _mm256_set1_epi32(sc)),
                );
            }
        }
        let mut out = [0i32; 8];
        // SAFETY: `out` is 32 writable bytes, and the store is unaligned.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), acc) };
        out
    }

    /// Exact i32 sum of the 32 products `w[j] * y[j]`, both operands signed. The bytes are widened to i16 before
    /// `madd`, so `-128` is handled exactly (no `sign_epi8`/`maddubs` wrap).
    #[target_feature(enable = "avx2")]
    fn dot32_i8(w: &[u8], y: &[i8]) -> i32 {
        let (w, y) = (load32(w), load32_i8(y));
        let lo = _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w)),
            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(y)),
        );
        let hi = _mm256_madd_epi16(
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w)),
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(y)),
        );
        hsum(_mm256_add_epi32(lo, hi))
    }

    /// llama.cpp's AVX2 Q8_0 dot order: the 8 exact lane sums of four products, one fma per lane per block, then
    /// `hsum_float_8`. Bit-identical to `vecdot::q8_0_dot_llama`'s scalar path.
    #[target_feature(enable = "avx2,fma")]
    fn q8_0_llama(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
        let order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
        let mut acc = _mm256_setzero_ps();
        for (i, b) in row.as_chunks::<34>().0.iter().enumerate() {
            let dall = crate::f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
            let w = load32(&b[2..]);
            let y = load32_i8(&qs[i * 32..(i + 1) * 32]);
            let wlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
            let ylo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(y));
            let whi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w));
            let yhi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(y));
            let lo = _mm256_madd_epi16(wlo, ylo);
            let hi = _mm256_madd_epi16(whi, yhi);
            let q = _mm256_cvtepi32_ps(_mm256_permutevar8x32_epi32(
                _mm256_hadd_epi32(lo, hi),
                order,
            ));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(dall), q, acc);
        }
        let mut r = _mm_add_ps(_mm256_extractf128_ps::<1>(acc), _mm256_castps256_ps128(acc));
        r = _mm_add_ps(r, _mm_movehl_ps(r, r));
        r = _mm_add_ss(r, _mm_movehdup_ps(r));
        _mm_cvtss_f32(r)
    }

    /// The four i32 lane sums of `v[0..4]` as one vector (`[sum v0, sum v1, sum v2, sum v3]`): one `hadd` tree for four
    /// blocks instead of four horizontal sums.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn hsum4(v: [__m256i; 4]) -> __m128i {
        let a = _mm256_hadd_epi32(v[0], v[1]);
        let b = _mm256_hadd_epi32(v[2], v[3]);
        let c = _mm256_hadd_epi32(a, b);
        _mm_add_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256::<1>(c))
    }

    /// The 32 signed IQ4_NL weights of one block, low nibbles in bytes 0..16, high nibbles in 16..32.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn iq4_nl_values(b: &[u8]) -> __m256i {
        iq4_values16(&b[2..18])
    }

    /// `sum(x * y)` over 32 lanes as i32x8, exact for every `y` (`-128` included) and `|x| <= 127`: `maddubs` of `|y|`
    /// (as u8) with `x` carrying `y`'s sign (`-x` fits in i8 because `x != -128`); each pair is at most 2 * 128 * 127.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn dot32_signed(x: __m256i, y: __m256i) -> __m256i {
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(y), _mm256_sign_epi8(x, y)),
            _mm256_set1_epi16(1),
        )
    }

    /// `f16(w[k]) * d[k] * (s[k] as f32)` for four blocks, each product rounded exactly as the scalar
    /// `dall * sum as f32` (`dall = f16 * d`): IEEE multiplies and the i32 -> f32 conversion are the same in SIMD.
    /// F16C quiets a signalling-NaN scale where the software conversion keeps it, but the multiply by `d` that
    /// follows quiets it in the scalar path too, so the products' bits are equal.
    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    fn block_products(w: [u16; 4], d: &[f32], s: __m128i) -> [f32; 4] {
        let wh = _mm_set_epi16(
            0,
            0,
            0,
            0,
            w[3] as i16,
            w[2] as i16,
            w[1] as i16,
            w[0] as i16,
        );
        let dv = _mm_setr_ps(d[0], d[1], d[2], d[3]);
        let dall = _mm_mul_ps(_mm_cvtph_ps(wh), dv);
        let p = _mm_mul_ps(dall, _mm_cvtepi32_ps(s));
        let mut out = [0f32; 4];
        // SAFETY: `out` is a live 16-byte array; an unaligned store needs no further alignment.
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), p) };
        out
    }

    /// `sumf + p[0] + p[1] + p[2] + p[3]`, left to right: the scalar loop's order.
    #[inline]
    fn add4_in_order(sumf: f32, p: [f32; 4]) -> f32 {
        (((sumf + p[0]) + p[1]) + p[2]) + p[3]
    }

    /// The 32 signed IQ4 weights of 16 nibble bytes (low nibbles first), as IQ4_NL and each IQ4_XS sub-block store them.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn iq4_values16(q4: &[u8]) -> __m256i {
        let table = load16_i8(&KVALUES_IQ4NL);
        let q = load16_u8(q4);
        let m4 = _mm_set1_epi8(0x0F);
        let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, m4));
        let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), m4));
        _mm256_set_m128i(hi, lo)
    }

    /// Sub-block `k` of an IQ4_XS block `b` against its 32 activations: exact i32x8 partial sums.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn iq4_sub(b: &[u8], q8: &[i8], k: usize) -> __m256i {
        dot32_signed(iq4_values16(&b[8 + 16 * k..]), load32_i8(&q8[32 * k..]))
    }

    /// IQ4_XS row against Q8_K, bit-identical to `vecdot::iq4_xs_dot_with`: the eight exact sub-block sums of a block
    /// through two `hsum4` trees, the eight products `(d4d8 * (ls - 32) as f32) * s as f32` in one 8-lane multiply
    /// chain (the scalar's operand order), then the adds in sub-block order.
    #[target_feature(enable = "avx2")]
    fn iq4_xs_row(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
        let mut sumf = 0f32;
        for (i, b) in row.as_chunks::<136>().0.iter().enumerate() {
            let d4d8 = crate::f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
            let h = u16::from_le_bytes([b[2], b[3]]);
            let q8 = &qs[256 * i..256 * (i + 1)];
            let lo = hsum4([
                iq4_sub(b, q8, 0),
                iq4_sub(b, q8, 1),
                iq4_sub(b, q8, 2),
                iq4_sub(b, q8, 3),
            ]);
            let hi = hsum4([
                iq4_sub(b, q8, 4),
                iq4_sub(b, q8, 5),
                iq4_sub(b, q8, 6),
                iq4_sub(b, q8, 7),
            ]);
            let sums = _mm256_set_m128i(hi, lo);
            // ls[k] - 32: low nibble of scale byte k / 2 (k even) or its high nibble (k odd), with bits 2k, 2k + 1
            // of `h` as bits 4 and 5
            let sl = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            let h = u32::from(h);
            let ls = |k: u32| -> i32 {
                let nib = (sl >> (4 * k)) & 0xF;
                (nib | (((h >> (2 * k)) & 3) << 4)) as i32 - 32
            };
            let lsv = _mm256_setr_epi32(ls(0), ls(1), ls(2), ls(3), ls(4), ls(5), ls(6), ls(7));
            let p = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_set1_ps(d4d8), _mm256_cvtepi32_ps(lsv)),
                _mm256_cvtepi32_ps(sums),
            );
            let mut out = [0f32; 8];
            // SAFETY: `out` is a live 32-byte array; an unaligned store needs no further alignment.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr(), p) };
            for v in out {
                sumf += v;
            }
        }
        sumf
    }

    /// `sum((field - 1) * y)` over one 32-value half of a Q2_0 block (`w` = its 8 code bytes, weight `j` in bits
    /// `2 * (j % 4)` of byte `j / 4`) as i32x8 partial sums, exact. Each 128-bit lane holds four code bytes repeated in
    /// its four 32-bit slots, shifted by 0, 2, 4, 6 (`srlv`), so lane byte `4p + c` is weight `4c + p` of that lane;
    /// the activations are transposed the same way inside each lane (`pshufb`), which pairs every weight with its own
    /// activation.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn q2_0_half(w: u64, y: __m256i) -> __m256i {
        let (lo, hi) = (w as u32 as i32, (w >> 32) as u32 as i32);
        let rep = _mm256_setr_epi32(lo, lo, lo, lo, hi, hi, hi, hi);
        let f = _mm256_and_si256(
            _mm256_srlv_epi32(rep, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)),
            _mm256_set1_epi8(3),
        );
        let x = _mm256_sub_epi8(f, _mm256_set1_epi8(1));
        let t = _mm256_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6,
            10, 14, 3, 7, 11, 15,
        );
        dot32_signed(x, _mm256_shuffle_epi8(y, t))
    }

    /// Half `k` of Q2_0 block `blk` in `row` against its activations.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn q2_0_at(row: &[u8], qs: &[i8], blk: usize, k: usize) -> __m256i {
        q2_0_half(
            u64_at(row, 18 * blk + 2 + 8 * k),
            load32_i8(&qs[64 * blk + 32 * k..]),
        )
    }

    /// `f16(w[k]) * v[k]` for four lanes, each the scalar product's bits (`d0 * sumi`). F16C quiets a signalling-NaN
    /// scale where the software conversion keeps it; the product is NaN either way and the multiply quiets the scalar
    /// one too, so the bits agree.
    #[target_feature(enable = "avx2,f16c")]
    #[inline]
    fn scaled_by_f16(w: [u16; 4], v: __m128) -> [f32; 4] {
        let wh = _mm_set_epi16(
            0,
            0,
            0,
            0,
            w[3] as i16,
            w[2] as i16,
            w[1] as i16,
            w[0] as i16,
        );
        let p = _mm_mul_ps(_mm_cvtph_ps(wh), v);
        let mut out = [0f32; 4];
        // SAFETY: `out` is a live 16-byte array; an unaligned store needs no further alignment.
        unsafe { _mm_storeu_ps(out.as_mut_ptr(), p) };
        out
    }

    /// Q2_0 row against Q8_0, bit-identical to `vecdot::q2_0_dot_with`: four blocks per step, their eight exact half
    /// sums through two `hsum4` trees, the products `d[2i + k] * s` in one 8-lane multiply, then per block the scalar
    /// order (`0 + p0`, `+ p1`, then `sumf += d0 * sumi`).
    #[target_feature(enable = "avx2,f16c")]
    fn q2_0_row(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
        let blocks = row.len() / 18;
        let mut sumf = 0f32;
        let mut i = 0;
        while i + 4 <= blocks {
            // first halves of the four blocks, then second halves
            let s0 = hsum4([
                q2_0_at(row, qs, i, 0),
                q2_0_at(row, qs, i + 1, 0),
                q2_0_at(row, qs, i + 2, 0),
                q2_0_at(row, qs, i + 3, 0),
            ]);
            let s1 = hsum4([
                q2_0_at(row, qs, i, 1),
                q2_0_at(row, qs, i + 1, 1),
                q2_0_at(row, qs, i + 2, 1),
                q2_0_at(row, qs, i + 3, 1),
            ]);
            let dv = &d[2 * i..2 * i + 8];
            let p0 = _mm_mul_ps(_mm_setr_ps(dv[0], dv[2], dv[4], dv[6]), _mm_cvtepi32_ps(s0));
            let p1 = _mm_mul_ps(_mm_setr_ps(dv[1], dv[3], dv[5], dv[7]), _mm_cvtepi32_ps(s1));
            // `let mut sumi = 0.0; sumi += p0; sumi += p1;` lane by lane (the `0.0 +` keeps a `-0.0` product's sign
            // as the scalar loop does)
            let sumi = _mm_add_ps(_mm_add_ps(_mm_setzero_ps(), p0), p1);
            let w: [u16; 4] = [
                u16::from_le_bytes([row[18 * i], row[18 * i + 1]]),
                u16::from_le_bytes([row[18 * (i + 1)], row[18 * (i + 1) + 1]]),
                u16::from_le_bytes([row[18 * (i + 2)], row[18 * (i + 2) + 1]]),
                u16::from_le_bytes([row[18 * (i + 3)], row[18 * (i + 3) + 1]]),
            ];
            sumf = add4_in_order(sumf, scaled_by_f16(w, sumi));
            i += 4;
        }
        // the tail blocks continue the same accumulator, as the scalar loop does
        while i < blocks {
            let blk = &row[18 * i..18 * (i + 1)];
            let d0 = crate::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let s = q2_0_sums(blk, &qs[64 * i..64 * (i + 1)]);
            let mut sumi = 0f32;
            for k in 0..2 {
                sumi += d[2 * i + k] * s[k] as f32;
            }
            sumf += d0 * sumi;
            i += 1;
        }
        sumf
    }

    /// IQ4_NL row against Q8_0 activations, bit-identical to `vecdot::q8_0_dot_with` with `iq4_nl_sum`: the exact
    /// integer sums of four blocks at a time, then the scalar float combination in block order.
    #[target_feature(enable = "avx2,f16c")]
    fn iq4_nl_row(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
        let blocks = row.len() / 18;
        let mut sumf = 0f32;
        let mut i = 0;
        while i + 4 <= blocks {
            let v: [__m256i; 4] = [
                dot32_signed(iq4_nl_values(&row[18 * i..]), load32_i8(&qs[32 * i..])),
                dot32_signed(
                    iq4_nl_values(&row[18 * (i + 1)..]),
                    load32_i8(&qs[32 * (i + 1)..]),
                ),
                dot32_signed(
                    iq4_nl_values(&row[18 * (i + 2)..]),
                    load32_i8(&qs[32 * (i + 2)..]),
                ),
                dot32_signed(
                    iq4_nl_values(&row[18 * (i + 3)..]),
                    load32_i8(&qs[32 * (i + 3)..]),
                ),
            ];
            let scales: [u16; 4] = std::array::from_fn(|k| {
                u16::from_le_bytes([row[18 * (i + k)], row[18 * (i + k) + 1]])
            });
            sumf = add4_in_order(sumf, block_products(scales, &d[i..i + 4], hsum4(v)));
            i += 4;
        }
        while i < blocks {
            let b = &row[18 * i..18 * (i + 1)];
            let dall = crate::f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
            sumf += dall * iq4_nl_sum(b, &qs[32 * i..32 * (i + 1)]) as f32;
            i += 1;
        }
        sumf
    }

    /// Exact integer sum of one IQ4_NL block: nibbles mapped through the IQ4_NL table with `pshufb`.
    #[target_feature(enable = "avx2")]
    fn iq4_nl_sum(b: &[u8], q8: &[i8]) -> i32 {
        let table = load16_i8(&KVALUES_IQ4NL);
        let q = load16_u8(&b[2..18]);
        let m4 = _mm_set1_epi8(0x0F);
        let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, m4));
        let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), m4));
        let y_lo = _mm256_cvtepi8_epi16(load16_i8(&q8[..16]));
        let y_hi = _mm256_cvtepi8_epi16(load16_i8(&q8[16..32]));
        hsum(_mm256_add_epi32(
            _mm256_madd_epi16(y_lo, _mm256_cvtepi8_epi16(lo)),
            _mm256_madd_epi16(y_hi, _mm256_cvtepi8_epi16(hi)),
        ))
    }

    /// The 32 unsigned weights of a legacy block as bytes (value `j` of the block at byte `j`): the low nibbles of the 16 packed bytes `q` are the
    /// first 16 values, the high nibbles the last 16; with `qh` (Q5_x) the fifth bit of value `j` is bit `j` of the 32-bit word.
    #[target_feature(enable = "avx2")]
    fn legacy_values(q: __m128i, qh: Option<u32>) -> __m256i {
        let m4 = _mm_set1_epi8(0x0F);
        let lo = _mm_and_si128(q, m4);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(q), m4);
        let nib = _mm256_set_m128i(hi, lo);
        let Some(qh) = qh else { return nib };
        // byte `k` of the mask word comes from byte `k / 8` of `qh` (the low 128 bits take values 0..15, the high 128 bits 16..31)
        let words = _mm256_set_m128i(
            _mm_set1_epi32((qh >> 16) as i32),
            _mm_set1_epi32((qh & 0xFFFF) as i32),
        );
        let pick = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
        let spread = _mm256_shuffle_epi8(words, _mm256_set_m128i(pick, pick));
        let bit = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64,
            -128, 1, 2, 4, 8, 16, 32, 64, -128,
        );
        let set = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit);
        _mm256_add_epi8(nib, _mm256_and_si256(set, _mm256_set1_epi8(16)))
    }

    /// `(sum of w * y, sum of y)` for 32 unsigned weights `w` (at most 31) against 32 signed quants: `maddubs` pair sums stay under 7874 in
    /// magnitude, so nothing saturates and the integer sums are exact.
    #[target_feature(enable = "avx2")]
    fn legacy_sums(w: __m256i, q8: &[i8]) -> (i32, i32) {
        let y = load32_i8(q8);
        let ones16 = _mm256_set1_epi16(1);
        let dot = _mm256_madd_epi16(_mm256_maddubs_epi16(w, y), ones16);
        let sy = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), y), ones16);
        (hsum(dot), hsum(sy))
    }

    /// Exact integer sum of one Q4_0 block: `sum (nibble - 8) * y`.
    #[target_feature(enable = "avx2")]
    fn q4_0_sum_avx(b: &[u8], q8: &[i8]) -> i32 {
        let (dot, sy) = legacy_sums(legacy_values(load16_u8(&b[2..18]), None), q8);
        dot - 8 * sy
    }

    /// Exact integer sum of one Q5_0 block: `sum (5-bit value - 16) * y`.
    #[target_feature(enable = "avx2")]
    fn q5_0_sum_avx(b: &[u8], q8: &[i8]) -> i32 {
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let (dot, sy) = legacy_sums(legacy_values(load16_u8(&b[6..22]), Some(qh)), q8);
        dot - 16 * sy
    }

    /// The exact integer sums of one Q4_1 (`block_bytes` 20) or Q5_1 (24) block: `(sum w * y, sum y)`.
    #[target_feature(enable = "avx2")]
    fn q8_1_sums_avx(b: &[u8], q8: &[i8], block_bytes: usize) -> (i32, i32) {
        if block_bytes == 20 {
            legacy_sums(legacy_values(load16_u8(&b[4..20]), None), q8)
        } else {
            let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            legacy_sums(legacy_values(load16_u8(&b[8..24]), Some(qh)), q8)
        }
    }

    /// Exact integer sum of one MXFP4 block: nibbles mapped through the E2M1 table (as integers) with `pshufb`.
    #[target_feature(enable = "avx2")]
    fn mxfp4_sum(b: &[u8], q8: &[i8]) -> i32 {
        let table = load16_i8(&KVALUES_MXFP4);
        let q = load16_u8(&b[1..17]);
        let m4 = _mm_set1_epi8(0x0F);
        let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, m4));
        let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), m4));
        let y_lo = _mm256_cvtepi8_epi16(load16_i8(&q8[..16]));
        let y_hi = _mm256_cvtepi8_epi16(load16_i8(&q8[16..32]));
        hsum(_mm256_add_epi32(
            _mm256_madd_epi16(y_lo, _mm256_cvtepi8_epi16(lo)),
            _mm256_madd_epi16(y_hi, _mm256_cvtepi8_epi16(hi)),
        ))
    }

    /// The four 2-bit fields of a byte as values `field - 1` in the four bytes of a u32 (field `p` in byte `p`).
    const fn q2_expand() -> [u32; 256] {
        let mut t = [0u32; 256];
        let mut b = 0usize;
        while b < 256 {
            let mut w = 0u32;
            let mut p = 0usize;
            while p < 4 {
                let v = ((b >> (2 * p)) & 3) as i32 - 1;
                w |= ((v as i8) as u8 as u32) << (8 * p);
                p += 1;
            }
            t[b] = w;
            b += 1;
        }
        t
    }

    static Q2_EXPAND: [u32; 256] = q2_expand();

    /// Exact integer sums of the two 32-value sub-blocks of one Q2_0 block (`value = field - 1`).
    #[target_feature(enable = "avx2")]
    fn q2_0_sums(b: &[u8], q8: &[i8]) -> [i32; 2] {
        std::array::from_fn(|k| {
            let mut buf = [0u8; 32];
            for (chunk, &byte) in buf
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&b[2 + 8 * k..][..8])
            {
                chunk.copy_from_slice(&Q2_EXPAND[usize::from(byte)].to_le_bytes());
            }
            dot32_i8(&buf, &q8[32 * k..][..32])
        })
    }

    /// Exact integer sums of the four 32-value sub-blocks of one PQ2_0 block, as `vecdot::pq2_0_sums_scalar`.
    #[target_feature(enable = "avx2")]
    fn pq2_0_sums(b: &[u8], q8: &[i8]) -> [i32; 4] {
        std::array::from_fn(|k| {
            let mut buf = [0u8; 32];
            for (chunk, &byte) in buf
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&b[2 + 8 * k..][..8])
            {
                chunk.copy_from_slice(&Q2_EXPAND[usize::from(byte)].to_le_bytes());
            }
            dot32_i8(&buf, &q8[32 * k..][..32])
        })
    }

    /// Exact integer sums of the four 32-value sub-blocks of one PTQ1_0 block, as `vecdot::ptq1_0_sums_scalar`: the trits
    /// are decoded into element order (a table lookup per byte), then each 32 are an exact int8 dot.
    #[target_feature(enable = "avx2")]
    fn ptq1_0_sums(b: &[u8], q8: &[i8]) -> [i32; 4] {
        let trits = crate::dequant::ptq1_0_trits(b);
        let bytes: [u8; 128] = std::array::from_fn(|i| trits[i] as u8);
        std::array::from_fn(|k| dot32_i8(&bytes[32 * k..][..32], &q8[32 * k..][..32]))
    }

    /// `sum(grid * sign * y)` over 32 lanes as 16 i16 pair sums, exact for every activation (`-128` included): the
    /// sign goes onto the grid (at most 62, so `(g ^ m) - m` cannot wrap), `y`'s own sign moves onto it too
    /// (`sign_epi8`), and `maddubs` multiplies by `|y|` read as u8 (128 for `-128`). Each pair is at most
    /// 2 * 128 * 62 = 15,872 in magnitude (62 is the largest grid byte of the IQ2/IQ3 tables), so i16 cannot saturate.
    #[target_feature(enable = "avx2")]
    fn signed_grid_pairs(grid: __m256i, neg: __m256i, y: __m256i) -> __m256i {
        let g = _mm256_sub_epi8(_mm256_xor_si256(grid, neg), neg);
        _mm256_maddubs_epi16(_mm256_abs_epi8(y), _mm256_sign_epi8(g, y))
    }

    /// 0xFF in byte `8 * l + j` where bit `j` of sign byte `l` (of the four in `signs`) is set: the sign mask of one
    /// 32-lane group.
    #[target_feature(enable = "avx2")]
    fn sign_mask(signs: u32) -> __m256i {
        let spread = _mm256_shuffle_epi8(
            _mm256_set1_epi32(signs as i32),
            _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            ),
        );
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit)
    }

    /// One 32-value group of [`iq2_s_bsum`]: the scaled pair sums as i32 lanes.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn iq2_s_group(
        s16: __m256i,
        q8: &[i8],
        qs_b: &[u8],
        signs: &[u8],
        qh: &[u8],
        ib: usize,
    ) -> __m256i {
        let h = usize::from(qh[ib]);
        let q = &qs_b[4 * ib..4 * ib + 4];
        // masked to the table size, so the lookups need no bounds check
        let grid = _mm256_set_epi64x(
            IQ2S_GRID[(usize::from(q[3]) | ((h << 2) & 0x300)) & 1023] as i64,
            IQ2S_GRID[(usize::from(q[2]) | ((h << 4) & 0x300)) & 1023] as i64,
            IQ2S_GRID[(usize::from(q[1]) | ((h << 6) & 0x300)) & 1023] as i64,
            IQ2S_GRID[(usize::from(q[0]) | ((h << 8) & 0x300)) & 1023] as i64,
        );
        let neg = sign_mask(u32::from_le_bytes([
            signs[4 * ib],
            signs[4 * ib + 1],
            signs[4 * ib + 2],
            signs[4 * ib + 3],
        ]));
        let pairs = signed_grid_pairs(grid, neg, load32_i8(&q8[32 * ib..]));
        let w = (2 * ib) as u8;
        let sc = _mm256_shuffle_epi8(s16, _mm256_set1_epi16(i16::from_le_bytes([w, w + 1])));
        _mm256_madd_epi16(pairs, sc)
    }

    /// Exact integer `bsum` of one IQ2_S block, as `vecdot::iq2_s_bsum_scalar`. After ggml's AVX2
    /// `ggml_vec_dot_iq2_s_q8_K` (MIT, llama.cpp): two 32-value groups per step, the scales applied by `madd` into one
    /// i32 accumulator, a single horizontal sum per block (the float combination stays the scalar one, so the result
    /// is bit-identical). Per group the low 128-bit lane holds the first 16 products (scale `ls[0]`), the high lane the
    /// last 16 (`ls[1]`).
    #[target_feature(enable = "avx2")]
    fn iq2_s_bsum(b: &[u8], q8: &[i8]) -> i32 {
        let (qs_b, qh, scales) = (&b[2..66], &b[66..74], &b[74..82]);
        let signs = &qs_b[32..];
        let aux = u64::from_le_bytes(scales.try_into().unwrap_or([0; 8]));
        // ls = 1 + 2 * nibble, low nibbles in words 0..8, high nibbles in words 8..16
        let m4 = _mm_set1_epi8(0xF);
        let s8 = _mm_add_epi8(
            _mm_slli_epi16::<1>(_mm_and_si128(
                _mm_set_epi64x((aux >> 4) as i64, aux as i64),
                m4,
            )),
            _mm_set1_epi8(1),
        );
        let s16 = _mm256_cvtepi8_epi16(s8);
        // the low 128-bit lane of `s16` is ls[0] of groups 0..8, the high lane ls[1]: broadcasting word `ib` inside
        // each lane gives the group's scale vector
        let (q8, qs_b, signs, qh) = (&q8[..256], &qs_b[..32], &signs[..32], &qh[..8]);
        let (mut a0, mut a1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for ib in (0..8).step_by(2) {
            a0 = _mm256_add_epi32(a0, iq2_s_group(s16, q8, qs_b, signs, qh, ib));
            a1 = _mm256_add_epi32(a1, iq2_s_group(s16, q8, qs_b, signs, qh, ib + 1));
        }
        let acc = _mm256_add_epi32(a0, a1);
        hsum(acc)
    }

    /// One 32-value grid group: `madd` of the exact signed pair sums with the i16 scale vector `sc` (see
    /// [`signed_grid_pairs`]), as i32 lanes for the block accumulator. `neg` is 0xFF in each lane to negate.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn grid_group(g: [u64; 4], neg: __m256i, y: &[i8], sc: __m256i) -> __m256i {
        let grid = _mm256_set_epi64x(g[3] as i64, g[2] as i64, g[1] as i64, g[0] as i64);
        grid_group_v(grid, neg, y, sc)
    }

    /// [`grid_group`] with the 32 grid bytes already in a vector.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn grid_group_v(grid: __m256i, neg: __m256i, y: &[i8], sc: __m256i) -> __m256i {
        _mm256_madd_epi16(signed_grid_pairs(grid, neg, load32_i8(y)), sc)
    }

    /// `KSIGNS_IQ2XS[i]` spread to a byte mask: byte `j` is 0xFF where bit `j` is set (ggml's `keven_signs_q2xs` idea).
    static KSIGN_MASKS: [u64; 128] = {
        let mut t = [0u64; 128];
        let mut i = 0;
        while i < 128 {
            let s = KSIGNS_IQ2XS[i];
            let mut j = 0;
            while j < 8 {
                if (s >> j) & 1 != 0 {
                    t[i] |= 0xFF << (8 * j);
                }
                j += 1;
            }
            i += 1;
        }
        t
    };

    /// The negate mask of four 7-bit `KSIGNS_IQ2XS` indexes `i[l]`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn ksign_mask(i: [usize; 4]) -> __m256i {
        _mm256_set_epi64x(
            KSIGN_MASKS[i[3] & 127] as i64,
            KSIGN_MASKS[i[2] & 127] as i64,
            KSIGN_MASKS[i[1] & 127] as i64,
            KSIGN_MASKS[i[0] & 127] as i64,
        )
    }

    /// The four 7-bit sign indexes packed in `a` (bits `7l..7l+7`).
    #[inline]
    fn ksign_idx(a: u32) -> [usize; 4] {
        [
            (a & 127) as usize,
            ((a >> 7) & 127) as usize,
            ((a >> 14) & 127) as usize,
            ((a >> 21) & 127) as usize,
        ]
    }

    /// The little-endian u64 at `at` in one load (the block was length-checked by the caller's slice).
    #[inline]
    fn u64_at(b: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(b[at..at + 8].try_into().unwrap_or([0; 8]))
    }

    /// Sums `group(0..8)` with two i32 accumulators, two groups per step, and one horizontal sum: the shared driver of
    /// the grid kernels below (written out so the loop unrolls; a branch on `ib % 2` did not).
    macro_rules! two_acc_bsum {
        ($group:expr) => {{
            let (mut a0, mut a1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
            let mut ib = 0;
            while ib < 8 {
                a0 = _mm256_add_epi32(a0, $group(ib));
                a1 = _mm256_add_epi32(a1, $group(ib + 1));
                ib += 2;
            }
            hsum(_mm256_add_epi32(a0, a1))
        }};
    }

    /// One IQ2_XXS group: 4 grid bytes and a word of 4 x 7 sign bits plus the 4-bit scale.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn iq2_xxs_group(b: &[u8], q8: &[i8], ib: usize) -> __m256i {
        let w = u64_at(b, 2 + 8 * ib);
        let (w0, w1) = (w as u32, (w >> 32) as u32);
        let g = [
            IQ2XXS_GRID[(w0 & 0xFF) as usize],
            IQ2XXS_GRID[((w0 >> 8) & 0xFF) as usize],
            IQ2XXS_GRID[((w0 >> 16) & 0xFF) as usize],
            IQ2XXS_GRID[(w0 >> 24) as usize],
        ];
        let sc = _mm256_set1_epi16((2 * (w1 >> 28) + 1) as i16);
        grid_group(g, ksign_mask(ksign_idx(w1)), &q8[32 * ib..], sc)
    }

    /// Exact integer `bsum` of one IQ2_XXS block, as `vecdot::iq2_xxs_bsum_scalar`: one scale per group, one
    /// horizontal sum per block (after ggml's AVX2 `ggml_vec_dot_iq2_xxs_q8_K`, MIT).
    #[target_feature(enable = "avx2")]
    fn iq2_xxs_bsum(b: &[u8], q8: &[i8]) -> i32 {
        let (b, q8) = (&b[..66], &q8[..256]);
        two_acc_bsum!(|ib| iq2_xxs_group(b, q8, ib))
    }

    /// One IQ3_XXS group: 8 grid bytes (lane group `l` is `g1 | g2 << 32`) and a word of 4 x 7 sign bits plus the scale.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn iq3_xxs_group(b: &[u8], q8: &[i8], ib: usize) -> __m256i {
        let q = u64_at(b, 2 + 8 * ib);
        let aux = u32::from_le_bytes(b[66 + 4 * ib..70 + 4 * ib].try_into().unwrap_or([0; 4]));
        let gw = |k: u32| IQ3XXS_GRID[((q >> (8 * k)) & 0xFF) as usize] as i32;
        let grid = _mm256_set_epi32(gw(7), gw(6), gw(5), gw(4), gw(3), gw(2), gw(1), gw(0));
        let sc = _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16);
        grid_group_v(grid, ksign_mask(ksign_idx(aux)), &q8[32 * ib..], sc)
    }

    /// Exact integer `bsum` of one IQ3_XXS block, as `vecdot::iq3_xxs_bsum_scalar` (after ggml's AVX2
    /// `ggml_vec_dot_iq3_xxs_q8_K`, MIT).
    #[target_feature(enable = "avx2")]
    fn iq3_xxs_bsum(b: &[u8], q8: &[i8]) -> i32 {
        let (b, q8) = (&b[..98], &q8[..256]);
        two_acc_bsum!(|ib| iq3_xxs_group(b, q8, ib))
    }

    /// One IQ2_XS group: four u16 of a 9-bit grid index and a 7-bit sign index; `ls[0]` on the low 128-bit lane (the
    /// first 16 products), `ls[1]` on the high one.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn iq2_xs_group(b: &[u8], q8: &[i8], ib: usize) -> __m256i {
        let w = u64_at(b, 2 + 8 * ib);
        let q = [
            w as u16,
            (w >> 16) as u16,
            (w >> 32) as u16,
            (w >> 48) as u16,
        ];
        let g = [
            IQ2XS_GRID[usize::from(q[0] & 511)],
            IQ2XS_GRID[usize::from(q[1] & 511)],
            IQ2XS_GRID[usize::from(q[2] & 511)],
            IQ2XS_GRID[usize::from(q[3] & 511)],
        ];
        let neg = ksign_mask([
            usize::from(q[0] >> 9),
            usize::from(q[1] >> 9),
            usize::from(q[2] >> 9),
            usize::from(q[3] >> 9),
        ]);
        let sb = b[66 + ib];
        let sc = _mm256_set_m128i(
            _mm_set1_epi16((1 + 2 * (sb >> 4)).into()),
            _mm_set1_epi16((1 + 2 * (sb & 0xF)).into()),
        );
        grid_group(g, neg, &q8[32 * ib..], sc)
    }

    /// Exact integer `bsum` of one IQ2_XS block, as `vecdot::iq2_xs_bsum_scalar` (after ggml's AVX2
    /// `ggml_vec_dot_iq2_xs_q8_K`, MIT).
    #[target_feature(enable = "avx2")]
    fn iq2_xs_bsum(b: &[u8], q8: &[i8]) -> i32 {
        let (b, q8) = (&b[..74], &q8[..256]);
        two_acc_bsum!(|ib| iq2_xs_group(b, q8, ib))
    }

    /// One IQ3_S group: 8 grid bytes with a ninth index bit each from `qh`, 4 raw sign bytes, one scale nibble.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn iq3_s_group(b: &[u8], q8: &[i8], ib: usize) -> __m256i {
        let q = u64_at(b, 2 + 8 * ib);
        let h = u64::from(b[66 + ib]);
        // grid index k: byte k of `q` plus bit k of `h` as bit 8
        let gw =
            |k: u64| IQ3S_GRID[(((q >> (8 * k)) & 0xFF) | (((h >> k) & 1) << 8)) as usize] as i32;
        let grid = _mm256_set_epi32(gw(7), gw(6), gw(5), gw(4), gw(3), gw(2), gw(1), gw(0));
        let sbyte = b[106 + ib / 2];
        let nib = if ib.is_multiple_of(2) {
            sbyte & 0xF
        } else {
            sbyte >> 4
        };
        let sc = _mm256_set1_epi16(2 * i16::from(nib) + 1);
        let sg = u32::from_le_bytes(b[74 + 4 * ib..78 + 4 * ib].try_into().unwrap_or([0; 4]));
        grid_group_v(grid, sign_mask(sg), &q8[32 * ib..], sc)
    }

    /// Exact integer `bsum` of one IQ3_S block, as `vecdot::iq3_s_bsum_scalar` (after ggml's AVX2
    /// `ggml_vec_dot_iq3_s_q8_K`, MIT).
    #[target_feature(enable = "avx2")]
    fn iq3_s_bsum(b: &[u8], q8: &[i8]) -> i32 {
        let (b, q8) = (&b[..110], &q8[..256]);
        two_acc_bsum!(|ib| iq3_s_group(b, q8, ib))
    }

    /// Exact integer `(sumi1, sumi2)` of one IQ1_M block, as `vecdot::iq1_m_sums_scalar`. The grid bytes are signed
    /// here (-1/0/1 style values), so they are widened as signed; each 16-bit product is at most 128 * 128 in magnitude,
    /// so `mullo_epi16` is exact.
    #[target_feature(enable = "avx2")]
    fn iq1_m_sums(b: &[u8], q8: &[i8]) -> (i32, i32) {
        let (qs_b, qh) = (&b[0..32], &b[32..48]);
        let sc: [u16; 4] =
            std::array::from_fn(|k| u16::from_le_bytes([b[48 + 2 * k], b[49 + 2 * k]]));
        let ones = _mm256_set1_epi16(1);
        let (mut sumi1, mut sumi2) = (0i32, 0i32);
        for ib in 0..8 {
            let (q, h) = (&qs_b[ib * 4..], &qh[ib * 2..]);
            let delta = [
                if h[0] & 0x08 != 0 { -1i32 } else { 1 },
                if h[0] & 0x80 != 0 { -1 } else { 1 },
                if h[1] & 0x08 != 0 { -1 } else { 1 },
                if h[1] & 0x80 != 0 { -1 } else { 1 },
            ];
            let g: [u64; 4] = std::array::from_fn(|l| {
                let idx =
                    usize::from(q[l]) | ((usize::from(h[l / 2]) << (8 - 4 * (l % 2))) & 0x700);
                IQ1S_GRID[idx]
            });
            let (mut sum1, mut sum2) = ([0i32; 2], [0i32; 2]);
            for half in 0..2 {
                // group l = 2*half is the low 8 bytes of the half, l = 2*half + 1 the high 8 bytes
                let grid = _mm_set_epi64x(g[2 * half + 1] as i64, g[2 * half] as i64);
                let yv = load16_i8(&q8[ib * 32 + 16 * half..]);
                let p = _mm256_mullo_epi16(_mm256_cvtepi8_epi16(grid), _mm256_cvtepi8_epi16(yv));
                sum1[half] = hsum(_mm256_madd_epi16(p, ones));
                let ys = _mm256_madd_epi16(_mm256_cvtepi8_epi16(yv), ones);
                let y_lo = hsum128(_mm256_castsi256_si128(ys));
                let y_hi = hsum128(_mm256_extracti128_si256::<1>(ys));
                sum2[half] = y_lo * delta[2 * half] + y_hi * delta[2 * half + 1];
            }
            let ls1 = 2 * i32::from((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1;
            let ls2 = 2 * i32::from((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1;
            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
        }
        (sumi1, sumi2)
    }

    /// llama.cpp's AVX2 f32 dot: 32 elements per step into four fma accumulators, ggml's reduce and `vhaddps` pair,
    /// then the two leftover forms (non-fused 8-wide, fused < 8). Bit-identical to `vecdot::dot_f32_scalar`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let np = a.len() & !31;
        let mut acc = [
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        ];
        for i in (0..np).step_by(32) {
            for (j, acc) in acc.iter_mut().enumerate() {
                // SAFETY: the step bounds `i + j*8 + 8` by `np <= a.len()`; unaligned loads need no alignment.
                let (x, y) = unsafe {
                    (
                        _mm256_loadu_ps(a.as_ptr().add(i + j * 8)),
                        _mm256_loadu_ps(b.as_ptr().add(i + j * 8)),
                    )
                };
                *acc = _mm256_fmadd_ps(x, y, *acc);
            }
        }
        let x0 = _mm256_add_ps(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
        let t0 = _mm_add_ps(_mm256_castps256_ps128(x0), _mm256_extractf128_ps::<1>(x0));
        let t1 = _mm_hadd_ps(t0, t0);
        let mut sumf = _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
        let mut i = np;
        while i + 8 <= a.len() {
            for j in 0..8 {
                sumf += a[i + j] * b[i + j];
            }
            i += 8;
        }
        while i < a.len() {
            sumf = a[i].mul_add(b[i], sumf);
            i += 1;
        }
        sumf
    }
}
