//! Integer dot products of quantised weight rows with Q8_K activations: ports of ggml's `ggml_vec_dot_*_q8_K_generic`
//! (spec S11-R001/R002). The integer sums are exact; the float accumulation order follows the C reference, so a
//! result differs from ggml's SIMD builds only by float rounding of the per-block combination.

use crate::dequant::unpack_q3_k_scales;
use crate::dequant::{f16_to_f32, f32_to_f16};
use crate::simd;
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_IQ4NL, KVALUES_MXFP4,
};
use crate::types::GgmlType;

pub(crate) const QK_K: usize = 256;

pub(crate) fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// The IQ2_S grid: 1024 entries of 8 weight bytes each (little-endian: byte `j` is bits `8j..8j+8`). Exposed for the
/// wgpu spike (`strata-gpu`, ADR 0009), which uploads the same table; the integer kernels here read it too.
#[must_use]
pub fn iq2s_grid() -> &'static [u64; 1024] {
    &IQ2S_GRID
}

/// The IQ2_XXS grid: 256 entries of 8 weight bytes each (little-endian). Exposed for the device kernels (`strata-gpu`,
/// spec S19 G2b, ADR 0011); the integer kernels here read the same table.
#[must_use]
pub fn iq2xxs_grid() -> &'static [u64; 256] {
    &IQ2XXS_GRID
}

/// The IQ2_XS grid: 512 entries of 8 weight bytes each (little-endian). Exposed for the device kernels.
#[must_use]
pub fn iq2xs_grid() -> &'static [u64; 512] {
    &IQ2XS_GRID
}

/// The IQ3_XXS grid: 256 entries of 4 weight bytes each, one u32 per entry (little-endian). Exposed for `strata-gpu`.
#[must_use]
pub fn iq3xxs_grid() -> &'static [u32; 256] {
    &IQ3XXS_GRID
}

/// The IQ3_S grid: 512 entries of 4 weight bytes each, one u32 per entry (little-endian). Exposed for `strata-gpu`.
#[must_use]
pub fn iq3s_grid() -> &'static [u32; 512] {
    &IQ3S_GRID
}

/// The IQ1_S grid used by IQ1_M: 2048 entries of 8 signed weight bytes each (little-endian). Exposed for `strata-gpu`.
#[must_use]
pub fn iq1s_grid() -> &'static [u64; 2048] {
    &IQ1S_GRID
}

/// `ksigns_iq2xs`: the 128 sign masks of the IQ2_XXS, IQ3_XXS sign words (bit `j` set = negate value `j`). Exposed for
/// `strata-gpu`.
#[must_use]
pub fn ksigns_iq2xs() -> &'static [u8; 128] {
    &KSIGNS_IQ2XS
}

/// ggml's `ggml_e8m0_to_fp32_half`: `2^(x - 128)`, with the two smallest codes as denormals. Unlike there, 255 (NaN, a corrupt
/// block) gives 0, as on the devices (ADR 0042).
#[must_use]
#[inline]
pub fn e8m0_to_f32_half(x: u8) -> f32 {
    let bits = match x {
        0 | 1 => 0x0020_0000u32 << x,
        255 => 0,
        _ => (u32::from(x) - 1) << 23,
    };
    f32::from_bits(bits)
}

/// `kvalues_iq4nl`: the 16 IQ4_NL (and IQ4_XS) codebook values, signed. Exposed for `strata-gpu`.
#[must_use]
pub fn kvalues_iq4nl() -> &'static [i8; 16] {
    &KVALUES_IQ4NL
}

/// Is there an integer kernel for `ty` (Q8_K activations)?
#[must_use]
pub fn has_kernel(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq2Xs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq4Xs
            | GgmlType::Iq2S
            | GgmlType::Iq3S
            | GgmlType::Iq1S
            | GgmlType::Iq1M
            | GgmlType::Pq2_0
    )
}

/// Is there an integer kernel for `ty` with Q8_0 activations?
#[must_use]
pub fn has_kernel_q8_0(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q2_0
            | GgmlType::Pq2_0
            | GgmlType::Ptq1_0
            | GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Q4_1
            | GgmlType::Q5_1
            | GgmlType::Iq4Nl
            | GgmlType::Mxfp4
    )
}

/// Like [`vec_dot`] for types whose activation is Q8_0: `d[i]` is the scale of 32-value block `i`, `qs[i * 32 ..]`
/// its quants. `None` when [`has_kernel_q8_0`] is false.
#[must_use]
pub fn vec_dot_q8_0(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
    if let Some(v) = simd::vec_dot_q8_0(ty, row, d, qs) {
        return Some(v);
    }
    vec_dot_q8_0_scalar(ty, row, d, qs)
}

/// The scalar kernel for a Q8_0-activation type, never the AVX2 one; same contract as [`vec_dot_q8_0`].
#[must_use]
pub fn vec_dot_q8_0_scalar(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
    Some(match ty {
        GgmlType::Q2_0 => q2_0(row, d, qs),
        GgmlType::Pq2_0 => pq2_0_q8_0(row, d, qs),
        GgmlType::Ptq1_0 => ptq1_0_q8_0(row, d, qs),
        GgmlType::Q8_0 => q8_0(row, d, qs),
        GgmlType::Q4_0 => q8_0_dot_with(row, d, qs, 18, q4_0_sum),
        GgmlType::Q5_0 => q8_0_dot_with(row, d, qs, 22, q5_0_sum),
        GgmlType::Q4_1 => q8_1_style_dot(row, d, qs, 20),
        GgmlType::Q5_1 => q8_1_style_dot(row, d, qs, 24),
        GgmlType::Iq4Nl => iq4_nl(row, d, qs),
        GgmlType::Mxfp4 => mxfp4(row, d, qs),
        _ => return None,
    })
}

/// [`vec_dot_q8_0`] of one row against several activations `(d, qs)` at once, `out[a]` for activation `a`, decoding each
/// weight block once. `true` for the types with such a kernel (`MXFP4`), with the bits [`vec_dot_q8_0`] gives each
/// activation; `false` (nothing written) otherwise.
#[must_use]
pub fn vec_dot_q8_0_many(
    ty: GgmlType,
    row: &[u8],
    acts: &[(&[f32], &[i8])],
    out: &mut [f32],
) -> bool {
    if ty != GgmlType::Mxfp4 || acts.len() != out.len() {
        return false;
    }
    if simd::mxfp4_many(row, acts, out) {
        return true;
    }
    for ((d, qs), o) in acts.iter().zip(out) {
        *o = mxfp4(row, d, qs);
    }
    true
}

/// Dot of one weight row (`row` = whole blocks of `ty`) with the activation: `d[i]` is the scale of Q8_K block `i`
/// and `qs[i * 256 ..]` its quants. `None` when [`has_kernel`] is false. Lengths must match (checked by the caller).
#[must_use]
pub fn vec_dot(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
    if let Some(v) = simd::vec_dot(ty, row, d, qs) {
        return Some(v);
    }
    vec_dot_scalar(ty, row, d, qs)
}

/// The scalar kernel for `ty`, never the AVX2 one; same contract as [`vec_dot`]. [`vec_dot`] falls back to it when
/// SIMD is off or `ty` has no SIMD kernel; tests and benches call it as the reference.
#[must_use]
pub fn vec_dot_scalar(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
    Some(match ty {
        GgmlType::Q2K => q2_k(row, d, qs),
        GgmlType::Q3K => q3_k(row, d, qs),
        GgmlType::Q4K => q4_k(row, d, qs),
        GgmlType::Q5K => q5_k(row, d, qs),
        GgmlType::Q6K => q6_k(row, d, qs),
        GgmlType::Iq2Xxs => iq2_xxs(row, d, qs),
        GgmlType::Iq2Xs => iq2_xs(row, d, qs),
        GgmlType::Pq2_0 => pq2_0_q8_k(row, d, qs),
        GgmlType::Iq3Xxs => iq3_xxs(row, d, qs),
        GgmlType::Iq4Xs => iq4_xs(row, d, qs),
        GgmlType::Iq2S => iq2_s(row, d, qs),
        GgmlType::Iq3S => iq3_s(row, d, qs),
        GgmlType::Iq1S => iq1_s(row, d, qs),
        GgmlType::Iq1M => iq1_m(row, d, qs),
        _ => return None,
    })
}

/// ggml's `quantize_row_q8_0` into flat arrays: the scale of block `i`, widened again from the f16 it is stored as, goes into
/// `d[i]`, its 32 int8 quants, as bytes, into `qs[i * 32 ..]`. Each `qs` block is written once and never read, so it may be
/// write-combined memory. AVX2 when active; the bits are [`quantize_q8_0_scalar`]'s either way (S11-R001).
///
/// # Panics
/// When `x` is not whole blocks of 32, or `d` or `qs` is not as long as they need.
pub fn quantize_q8_0(x: &[f32], d: &mut [f32], qs: &mut [u8]) {
    check_q8_0_lengths(x, d, qs);
    if !simd::quantize_q8_0(x, d, qs) {
        quantize_q8_0_scalar(x, d, qs);
    }
}

/// The scalar form of [`quantize_q8_0`], never the AVX2 one; same contract.
///
/// # Panics
/// As [`quantize_q8_0`].
pub fn quantize_q8_0_scalar(x: &[f32], d: &mut [f32], qs: &mut [u8]) {
    check_q8_0_lengths(x, d, qs);
    let blocks = x.as_chunks::<32>().0.iter();
    for ((x, d), qs) in blocks.zip(d).zip(qs.as_chunks_mut::<32>().0) {
        let scale = x.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        let inverse = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        *d = f16_to_f32(f32_to_f16(scale));
        *qs = x.map(|v| ((v * inverse).round() as i8).to_le_bytes()[0]);
    }
}

fn check_q8_0_lengths(x: &[f32], d: &[f32], qs: &[u8]) {
    assert!(
        x.len().is_multiple_of(32) && d.len() == x.len() / 32 && qs.len() == x.len(),
        "{} values into {} scales and {} quants",
        x.len(),
        d.len(),
        qs.len()
    );
}

/// Is the AVX2 kernel in use for [`vec_dot`]? False when the CPU lacks AVX2 or `STRATA_NO_SIMD` is set (see
/// `simd.rs`). Both paths give bit-identical results.
#[must_use]
pub fn simd_enabled() -> bool {
    simd::enabled()
}

/// ggml's six-bit scales and mins of a K-quant, unpacked from 12 bytes (`utmp` shuffling of the C reference).
#[inline(always)]
pub(crate) fn unpack_scales_mins(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut utmp0, mut utmp1, utmp2) = (u32_at(s, 0), u32_at(s, 4), u32_at(s, 8));
    const K1: u32 = 0x3f3f_3f3f;
    const K2: u32 = 0x0f0f_0f0f;
    const K3: u32 = 0x0303_0303;
    let utmp3 = ((utmp2 >> 4) & K2) | (((utmp1 >> 6) & K3) << 4);
    let uaux = utmp1 & K1;
    utmp1 = (utmp2 & K2) | (((utmp0 >> 6) & K3) << 4);
    let utmp2 = uaux;
    utmp0 &= K1;
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    scales[..4].copy_from_slice(&utmp0.to_le_bytes());
    scales[4..].copy_from_slice(&utmp1.to_le_bytes());
    mins[..4].copy_from_slice(&utmp2.to_le_bytes());
    mins[4..].copy_from_slice(&utmp3.to_le_bytes());
    (scales, mins)
}

/// `bytes` borrowed as little-endian `f32`s, or `None` when misaligned or not a whole number of values.
#[must_use]
pub fn f32_view(bytes: &[u8]) -> Option<&[f32]> {
    simd::f32_view(bytes)
}

/// `y[i] += x[i] * k` over the shorter of the two, AVX2 when active; the same bits either way.
pub fn axpy_f32(y: &mut [f32], x: &[f32], k: f32) {
    if !simd::axpy_f32(y, x, k) {
        for (y, &x) in y.iter_mut().zip(x) {
            *y += x * k;
        }
    }
}

/// Four [`axpy_f32`] in turn (`rows[0]` first) in one pass over `y`: the same rounded operations per element, so the same bits.
///
/// # Panics
/// When a row is not as long as `y`.
pub fn axpy4_f32(y: &mut [f32], rows: [&[f32]; 4], k: [f32; 4]) {
    assert!(
        rows.iter().all(|r| r.len() == y.len()),
        "rows of another length"
    );
    if !simd::axpy4_f32(y, rows, k) {
        for (row, k) in rows.iter().zip(k) {
            axpy_f32(y, row, k);
        }
    }
}

/// `x = expf(x - shift)` with ggml's `ggml_v_expf` on AVX2 and FMA, for a length that is a multiple of eight; `false` (nothing
/// written) for another length or without those features, and the caller runs its one-lane form (the same bits).
#[must_use]
pub fn expf_ggml_f32(x: &mut [f32], shift: f32) -> bool {
    simd::expf_ggml_f32(x, shift)
}

/// Eight-lane f32 dot with a fixed combination order: `a` and `b` must have the same length. AVX2 when active; the
/// result is bit-identical to [`dot_f32_scalar`] either way, so it does not depend on the SIMD width or the thread count.
#[must_use]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    simd::dot_f32(a, b).unwrap_or_else(|| dot_f32_scalar(a, b))
}

/// The scalar f32 dot in llama.cpp's AVX2 order: 32 elements per step into four 8-lane fma accumulators, the
/// `GGML_F32x8_REDUCE`/`vhaddps` reduction, then the leftovers in the two compiled forms (S17c-U12): eight or more
/// remaining elements are products followed by sequential non-fused adds, fewer than eight are a fused chain.
#[must_use]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let np = a.len() & !31;
    let mut acc = [[0f32; 8]; 4];
    for i in (0..np).step_by(32) {
        for (j, lane) in acc.iter_mut().enumerate() {
            for (l, acc) in lane.iter_mut().enumerate() {
                let at = i + j * 8 + l;
                *acc = a[at].mul_add(b[at], *acc);
            }
        }
    }
    let mut r = [0f32; 8];
    for (l, r) in r.iter_mut().enumerate() {
        *r = (acc[0][l] + acc[2][l]) + (acc[1][l] + acc[3][l]);
    }
    let mut sumf = ((r[0] + r[4]) + (r[1] + r[5])) + ((r[2] + r[6]) + (r[3] + r[7]));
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

/// Sum of `q8[l] * v[l]` over one 32-value group, exact in i32 (written as a plain reduction so it vectorises).
fn dot32(q8: &[i8], v: impl Iterator<Item = u8>) -> i32 {
    q8.iter()
        .zip(v)
        .map(|(&x, y)| i32::from(x) * i32::from(y))
        .sum()
}

/// Float combination of a Q2_K row. Q2_K stores `d` and `dmin` at the end of its 84-byte block (bytes 80..84), so
/// [`k_dot_with`] cannot be reused as is; the accumulation order is that function's (per block, `dd * d[i] * isum` into
/// `sumf` and `dmin * d[i] * summs` into `neg`, one subtraction at the end) instead of the C reference's
/// `sumf += dall * isum - dmin * summs` per block, a difference of float rounding only. `block(b, q8)` returns the
/// exact integer sums `(isum, summs)` of one block: the low-nibble-weighted quant dot and the high-nibble-weighted
/// activation sums. The scalar and AVX2 kernels share this function.
#[inline(always)]
pub(crate) fn q2_k_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    block: impl Fn(&[u8], &[i8]) -> (i32, i32),
) -> f32 {
    let mut sumf = 0f32;
    let mut neg = 0f32;
    for (i, b) in row.as_chunks::<84>().0.iter().enumerate() {
        let (dd, dmin) = (
            f16_to_f32(u16::from_le_bytes([b[80], b[81]])),
            f16_to_f32(u16::from_le_bytes([b[82], b[83]])),
        );
        let (isum, summs) = block(b, &qs[i * QK_K..(i + 1) * QK_K]);
        sumf += dd * d[i] * isum as f32;
        neg += dmin * d[i] * summs as f32;
    }
    sumf - neg
}

/// Exact integer sums `(isum, summs)` of one Q2_K block, as ggml's `ggml_vec_dot_q2_K_q8_K_generic`: `isum` is the
/// 2-bit quant dot of the eight 32-value groups, each weighted by the low nibble (scale) of the two sub-block scale
/// bytes that cover it; `summs` is the sixteen 16-value activation sums weighted by the high nibble (min).
pub(crate) fn q2_k_block_scalar(b: &[u8], q8: &[i8]) -> (i32, i32) {
    let (scales, qs) = (&b[0..16], &b[16..80]);
    let mut summs = 0i32;
    for j in 0..16 {
        let bsum: i32 = q8[j * 16..][..16].iter().map(|&v| i32::from(v)).sum();
        summs += bsum * i32::from(scales[j] >> 4);
    }
    let mut isum = 0i32;
    for g in 0..8 {
        let shift = 2 * (g % 4);
        let q = &qs[(g / 4) * 32..][..32];
        let y = &q8[g * 32..][..32];
        let lo = dot32(&y[..16], q[..16].iter().map(|&v| (v >> shift) & 3));
        let hi = dot32(&y[16..], q[16..].iter().map(|&v| (v >> shift) & 3));
        isum += i32::from(scales[2 * g] & 0xF) * lo + i32::from(scales[2 * g + 1] & 0xF) * hi;
    }
    (isum, summs)
}

fn q2_k(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    q2_k_dot_with(row, d, qs, q2_k_block_scalar)
}

/// Q4_K and Q5_K share everything but how the 5th bit is added. `high_bit(l, g)` is the extra 16 for value `l` of
/// 32-value group `g` (0 for Q4_K).
/// Float combination of a K-quant row (Q4_K, Q5_K). `block(b, q8)` returns the exact integer sums `(total, sumi)` of
/// one block: the scaled quant dot and the scaled activation sum for the mins. The scalar and AVX2 kernels share this
/// function, so only the integer sums differ between them.
#[inline(always)]
pub(crate) fn k_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    block_bytes: usize,
    block: impl Fn(&[u8], &[i8]) -> (i32, i32),
) -> f32 {
    let mut sumf = 0f32;
    let mut neg = 0f32;
    for (i, b) in row.chunks_exact(block_bytes).enumerate() {
        let (dd, dmin) = (
            f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
            f16_to_f32(u16::from_le_bytes([b[2], b[3]])),
        );
        let (total, sumi) = block(b, &qs[i * QK_K..(i + 1) * QK_K]);
        sumf += dd * d[i] * total as f32;
        neg += dmin * d[i] * sumi as f32;
    }
    sumf - neg
}

/// Exact integer sums of one Q4_K (`has_qh` false) or Q5_K (true) block: `(total, sumi)`.
pub(crate) fn k_block_scalar(b: &[u8], q8: &[i8], has_qh: bool) -> (i32, i32) {
    let (scales, mins) = unpack_scales_mins(&b[4..16]);
    let (hm, ql) = if has_qh {
        (&b[16..48], &b[48..176])
    } else {
        (&b[0..0], &b[16..144])
    };
    let (mut total, mut sumi) = (0i32, 0i32);
    for j in 0..4 {
        let q = &ql[j * 32..(j + 1) * 32];
        let (lo_q8, hi_q8) = (&q8[j * 64..j * 64 + 32], &q8[j * 64 + 32..(j + 1) * 64]);
        let (lo, hi) = if has_qh {
            let (m_lo, m_hi) = (1u8 << (2 * j), 1u8 << (2 * j + 1));
            (
                dot32(
                    lo_q8,
                    q.iter()
                        .zip(hm)
                        .map(|(&v, &h)| (v & 0xF) + (u8::from(h & m_lo != 0) << 4)),
                ),
                dot32(
                    hi_q8,
                    q.iter()
                        .zip(hm)
                        .map(|(&v, &h)| (v >> 4) + (u8::from(h & m_hi != 0) << 4)),
                ),
            )
        } else {
            (
                dot32(lo_q8, q.iter().map(|&v| v & 0xF)),
                dot32(hi_q8, q.iter().map(|&v| v >> 4)),
            )
        };
        total += i32::from(scales[2 * j]) * lo + i32::from(scales[2 * j + 1]) * hi;
        let (s_lo, s_hi): (i32, i32) = (
            lo_q8.iter().map(|&v| i32::from(v)).sum(),
            hi_q8.iter().map(|&v| i32::from(v)).sum(),
        );
        sumi += i32::from(mins[2 * j]) * s_lo + i32::from(mins[2 * j + 1]) * s_hi;
    }
    (total, sumi)
}

fn q4_k(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    k_dot_with(row, d, qs, 144, |b, q8| k_block_scalar(b, q8, false))
}

fn q5_k(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    k_dot_with(row, d, qs, 176, |b, q8| k_block_scalar(b, q8, true))
}

/// Float combination of a K-quant row whose block holds sixteen 16-value sub-blocks over eight accumulation lanes:
/// Q6_K and Q3_K. `d_at` is the byte offset of the f16 super-scale in a block of `block_bytes`; `block(b, q8)` returns
/// the eight per-lane exact integer sums of one block (the scalar and AVX2 kernels share this function). The order is
/// ggml's: per block `sums[l] += (block d * activation d[i]) * lanes[l]`, then the eight lanes are summed in order.
#[inline(always)]
pub(crate) fn lanes_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    block_bytes: usize,
    d_at: usize,
    block: impl Fn(&[u8], &[i8]) -> [i32; 8],
) -> f32 {
    let (mut sums, mut sumf) = ([0f32; 8], 0f32);
    for (i, b) in row.chunks_exact(block_bytes).enumerate() {
        let dd = f16_to_f32(u16::from_le_bytes([b[d_at], b[d_at + 1]]));
        let lanes = block(b, &qs[i * QK_K..(i + 1) * QK_K]);
        let dall = dd * d[i];
        for l in 0..8 {
            sums[l] += dall * lanes[l] as f32;
        }
    }
    for s in sums {
        sumf += s;
    }
    sumf
}

/// Per-lane exact integer sums of one Q6_K block (the eight `lanes` of the reference, before the scale).
fn q6_block_scalar(b: &[u8], q8: &[i8]) -> [i32; 8] {
    let mut lanes = [0i32; 8];
    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
    let mut a = [0i8; QK_K];
    for n in 0..2 {
        for l in 0..32 {
            let (q0, q1, h) = (ql[n * 64 + l], ql[n * 64 + 32 + l], qh[n * 32 + l]);
            a[n * 128 + l] = ((q0 & 0xF) | ((h & 3) << 4)) as i8 - 32;
            a[n * 128 + 32 + l] = ((q1 & 0xF) | (((h >> 2) & 3) << 4)) as i8 - 32;
            a[n * 128 + 64 + l] = ((q0 >> 4) | (((h >> 4) & 3) << 4)) as i8 - 32;
            a[n * 128 + 96 + l] = ((q1 >> 4) | (((h >> 6) & 3) << 4)) as i8 - 32;
        }
    }
    for j in 0..16 {
        let scale = i32::from(sc[j] as i8);
        for l in 0..16 {
            lanes[l % 8] += scale * i32::from(q8[j * 16 + l]) * i32::from(a[j * 16 + l]);
        }
    }
    lanes
}

fn q6_k(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    lanes_dot_with(row, d, qs, 210, 208, q6_block_scalar)
}

/// Per-lane exact integer sums of one Q3_K block (see [`lanes_dot_with`]): sub-block `j`'s 16 values are weighted by
/// its scale `sc - 32`, lane `l` taking values `l` and `l + 8` of the sub-block, as the reference's `aux32`. The signed
/// 3-bit level of a value is the 2-bit field of `qs` minus 4 when the value's bit of `hmask` is clear.
pub(crate) fn q3_block_scalar(b: &[u8], q8: &[i8]) -> [i32; 8] {
    let (hm, qs) = (&b[0..32], &b[32..96]);
    let scales = unpack_q3_k_scales(&b[96..108]);
    let mut lanes = [0i32; 8];
    for k in 0..2 {
        for (j, shift) in [0u32, 2, 4, 6].into_iter().enumerate() {
            let m = 1u8 << (4 * k + j);
            let q = &qs[k * 32..][..32];
            for half in 0..2 {
                let sc = i32::from(scales[8 * k + 2 * j + half]) - 32;
                let y = &q8[k * 128 + j * 32 + half * 16..][..16];
                for l in 0..16 {
                    let h = hm[half * 16 + l];
                    let level =
                        i32::from((q[half * 16 + l] >> shift) & 3) - if h & m != 0 { 0 } else { 4 };
                    lanes[l % 8] += sc * i32::from(y[l]) * level;
                }
            }
        }
    }
    lanes
}

fn q3_k(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    lanes_dot_with(row, d, qs, 110, 108, q3_block_scalar)
}

/// Float combination of an IQ2_XXS or IQ3_XXS row: `bsum(b, q8)` is the exact integer sum of one block (sub-block sums
/// weighted by their scales). The scalar and AVX2 kernels share this function.
#[inline(always)]
pub(crate) fn bsum_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    block_bytes: usize,
    bsum: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.chunks_exact(block_bytes).enumerate() {
        let dall = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
        sumf += dall * bsum(b, &qs[i * QK_K..(i + 1) * QK_K]) as f32;
    }
    sumf
}

/// IQ2_XXS row: `0.125 * sum` over blocks of 66 bytes (see [`bsum_dot_with`]).
#[inline(always)]
pub(crate) fn iq2_xxs_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    bsum: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    0.125 * bsum_dot_with(row, d, qs, 66, bsum)
}

/// IQ3_XXS row: `0.25 * sum` over blocks of 98 bytes (see [`bsum_dot_with`]).
#[inline(always)]
pub(crate) fn iq3_xxs_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    bsum: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    0.25 * bsum_dot_with(row, d, qs, 98, bsum)
}

fn iq2_xxs(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    iq2_xxs_dot_with(row, d, qs, iq2_xxs_bsum_scalar)
}

fn iq3_xxs(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    iq3_xxs_dot_with(row, d, qs, iq3_xxs_bsum_scalar)
}

/// Exact integer `bsum` of one IQ2_XXS block: per 32-value group, the signed grid-times-activation sum times the
/// group's scale.
pub(crate) fn iq2_xxs_bsum_scalar(b: &[u8], q8: &[i8]) -> i32 {
    let mut bsum = 0i32;
    for ib32 in 0..8 {
        let o = 2 + 8 * ib32;
        let (a0, a1) = (u32_at(b, o), u32_at(b, o + 4));
        let ls = (2 * (a1 >> 28) + 1) as i32;
        let mut sumi = 0i32;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[usize::from(a0.to_le_bytes()[l])].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            let y = &q8[ib32 * 32 + l * 8..][..8];
            for j in 0..8 {
                let v = i32::from(grid[j]) * i32::from(y[j]);
                sumi += if (signs >> j) & 1 != 0 { -v } else { v };
            }
        }
        bsum += sumi * ls;
    }
    bsum
}

/// Exact integer `bsum` of one IQ3_XXS block (same shape as IQ2_XXS; each 8-value group is two grid words).
pub(crate) fn iq3_xxs_bsum_scalar(b: &[u8], q8: &[i8]) -> i32 {
    let (q3, gas) = (&b[2..66], &b[66..98]);
    let mut bsum = 0i32;
    for ib32 in 0..8 {
        let aux = u32_at(gas, 4 * ib32);
        let ls = (2 * (aux >> 28) + 1) as i32;
        let mut sumi = 0i32;
        for l in 0..4 {
            let g1 = IQ3XXS_GRID[usize::from(q3[ib32 * 8 + 2 * l])].to_le_bytes();
            let g2 = IQ3XXS_GRID[usize::from(q3[ib32 * 8 + 2 * l + 1])].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let y = &q8[ib32 * 32 + l * 8..][..8];
            for j in 0..4 {
                let (v1, v2) = (
                    i32::from(g1[j]) * i32::from(y[j]),
                    i32::from(g2[j]) * i32::from(y[j + 4]),
                );
                sumi += if (signs >> j) & 1 != 0 { -v1 } else { v1 };
                sumi += if (signs >> (j + 4)) & 1 != 0 { -v2 } else { v2 };
            }
        }
        bsum += sumi * ls;
    }
    bsum
}

/// Float combination of an IQ4_XS row. `sums(q4, q8)` returns the eight exact integer half-group sums
/// `sum_j y[j]*kv[lo_j] + y[j+16]*kv[hi_j]` (index `kk` = `ib + half`, 16 nibble bytes and 32 activations each); the
/// scalar and AVX2 kernels share this function.
#[inline(always)]
pub(crate) fn iq4_xs_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    sums: impl Fn(&[u8], &[i8]) -> [i32; 8],
) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<136>().0.iter().enumerate() {
        let d4d8 = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
        let mut h = u16::from_le_bytes([b[2], b[3]]);
        let scales_l = &b[4..8];
        let s = sums(&b[8..136], &qs[i * QK_K..(i + 1) * QK_K]);
        for ib in (0..8).step_by(2) {
            let ls1 = i32::from((scales_l[ib / 2] & 0xF) | ((h << 4) as u8 & 0x30));
            let ls2 = i32::from((scales_l[ib / 2] >> 4) | ((h << 2) as u8 & 0x30));
            h >>= 4;
            for (half, ls) in [(0usize, ls1), (1, ls2)] {
                sumf += d4d8 * (ls - 32) as f32 * s[ib + half] as f32;
            }
        }
    }
    sumf
}

/// Exact integer half-group sums of one IQ4_XS block (see [`iq4_xs_dot_with`]).
fn iq4_xs_sums_scalar(q4: &[u8], q8: &[i8]) -> [i32; 8] {
    std::array::from_fn(|kk| {
        let q = &q4[kk * 16..][..16];
        let y = &q8[kk * 32..][..32];
        let (mut s1, mut s2) = (0i32, 0i32);
        for j in 0..16 {
            s1 += i32::from(y[j]) * i32::from(KVALUES_IQ4NL[usize::from(q[j] & 0xF)]);
            s2 += i32::from(y[j + 16]) * i32::from(KVALUES_IQ4NL[usize::from(q[j] >> 4)]);
        }
        s1 + s2
    })
}

fn iq4_xs(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    iq4_xs_dot_with(row, d, qs, iq4_xs_sums_scalar)
}

/// IQ2_S row: `0.125 * sum` over blocks of 82 bytes (see [`bsum_dot_with`]).
#[inline(always)]
pub(crate) fn iq2_s_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    bsum: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    0.125 * bsum_dot_with(row, d, qs, 82, bsum)
}

/// IQ3_S row: blocks of 110 bytes, no extra factor (see [`bsum_dot_with`]).
#[inline(always)]
pub(crate) fn iq3_s_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    bsum: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    bsum_dot_with(row, d, qs, 110, bsum)
}

fn iq2_s(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    iq2_s_dot_with(row, d, qs, iq2_s_bsum_scalar)
}

/// IQ2_XS row: `0.125 * sum` over blocks of 74 bytes (see [`bsum_dot_with`]).
#[inline(always)]
pub(crate) fn iq2_xs_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    bsum: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    0.125 * bsum_dot_with(row, d, qs, 74, bsum)
}

fn iq2_xs(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    iq2_xs_dot_with(row, d, qs, iq2_xs_bsum_scalar)
}

/// Exact integer `bsum` of one IQ2_XS block (ggml `ggml_vec_dot_iq2_xs_q8_K`): per 32-value group, `ls[0]` times the
/// first 16 signed products plus `ls[1]` times the last 16.
pub(crate) fn iq2_xs_bsum_scalar(b: &[u8], q8: &[i8]) -> i32 {
    let scales = &b[66..74];
    let mut bsum = 0i32;
    for ib32 in 0..8 {
        let ls = [
            1 + 2 * i32::from(scales[ib32] & 0xF),
            1 + 2 * i32::from(scales[ib32] >> 4),
        ];
        let mut sumi = [0i32; 2];
        for l in 0..4 {
            let q = u16::from_le_bytes([b[2 + 2 * (4 * ib32 + l)], b[3 + 2 * (4 * ib32 + l)]]);
            let grid = IQ2XS_GRID[usize::from(q & 511)].to_le_bytes();
            let sg = KSIGNS_IQ2XS[usize::from(q >> 9)];
            let y = &q8[ib32 * 32 + l * 8..][..8];
            for j in 0..8 {
                let v = i32::from(y[j]) * i32::from(grid[j]);
                sumi[l / 2] += if (sg >> j) & 1 != 0 { -v } else { v };
            }
        }
        bsum += ls[0] * sumi[0] + ls[1] * sumi[1];
    }
    bsum
}

/// Exact integer `bsum` of one IQ2_S block: per 32-value group, `ls[0]` times the first 16 products plus `ls[1]`
/// times the last 16.
pub(crate) fn iq2_s_bsum_scalar(b: &[u8], q8: &[i8]) -> i32 {
    let (qs_b, qh, scales) = (&b[2..66], &b[66..74], &b[74..82]);
    let signs = &qs_b[32..];
    let mut bsum = 0i32;
    for ib32 in 0..8 {
        let ls = [
            1 + 2 * i32::from(scales[ib32] & 0xF),
            1 + 2 * i32::from(scales[ib32] >> 4),
        ];
        let mut sumi = [0i32; 2];
        for l in 0..4 {
            let idx =
                usize::from(qs_b[ib32 * 4 + l]) | ((usize::from(qh[ib32]) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[idx].to_le_bytes();
            let sg = signs[ib32 * 4 + l];
            let y = &q8[ib32 * 32 + l * 8..][..8];
            for j in 0..8 {
                let v = i32::from(y[j]) * i32::from(grid[j]);
                sumi[l / 2] += if (sg >> j) & 1 != 0 { -v } else { v };
            }
        }
        bsum += ls[0] * sumi[0] + ls[1] * sumi[1];
    }
    bsum
}

fn iq3_s(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    iq3_s_dot_with(row, d, qs, iq3_s_bsum_scalar)
}

/// Exact integer `bsum` of one IQ3_S block: four 32-value sub-blocks, each `(sum of signed grid products) * ls`.
pub(crate) fn iq3_s_bsum_scalar(b: &[u8], q8: &[i8]) -> i32 {
    let (q3, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
    let mut bsum = 0i32;
    for ib32 in (0..8).step_by(2) {
        for pass in 0..2 {
            let ls = 2 * i32::from(if pass == 0 {
                scales[ib32 / 2] & 0xF
            } else {
                scales[ib32 / 2] >> 4
            }) + 1;
            let blk = ib32 + pass;
            let h = usize::from(qh[blk]);
            let mut sumi = 0i32;
            for l in 0..4 {
                let g1 = IQ3S_GRID[usize::from(q3[blk * 8 + 2 * l]) | ((h << (8 - 2 * l)) & 256)]
                    .to_le_bytes();
                let g2 = IQ3S_GRID
                    [usize::from(q3[blk * 8 + 2 * l + 1]) | ((h << (7 - 2 * l)) & 256)]
                    .to_le_bytes();
                let sg = signs[blk * 4 + l];
                let y = &q8[blk * 32 + l * 8..][..8];
                for j in 0..4 {
                    let (v1, v2) = (
                        i32::from(g1[j]) * i32::from(y[j]),
                        i32::from(g2[j]) * i32::from(y[j + 4]),
                    );
                    sumi += if (sg >> j) & 1 != 0 { -v1 } else { v1 };
                    sumi += if (sg >> (j + 4)) & 1 != 0 { -v2 } else { v2 };
                }
            }
            bsum += sumi * ls;
        }
    }
    bsum
}

/// Float combination of an IQ1_M row. The block scale is the f16 assembled from the top nibbles of the four u16 words
/// at bytes 48..56. `sums(b, q8)` returns the exact integer `(sumi1, sumi2)` of one block: the signed grid dot and the
/// delta-weighted activation sum (see [`iq1_m_sums_scalar`]). The scalar and AVX2 kernels share this function.
#[inline(always)]
pub(crate) fn iq1_m_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    sums: impl Fn(&[u8], &[i8]) -> (i32, i32),
) -> f32 {
    const DELTA: f32 = 0.125;
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<56>().0.iter().enumerate() {
        let sc: [u16; 4] =
            std::array::from_fn(|k| u16::from_le_bytes([b[48 + 2 * k], b[49 + 2 * k]]));
        let scale =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let (sumi1, sumi2) = sums(b, &qs[i * QK_K..(i + 1) * QK_K]);
        sumf += f16_to_f32(scale) * d[i] * (sumi1 as f32 + DELTA * sumi2 as f32);
    }
    sumf
}

/// IQ1_S weights (50-byte blocks) against Q8_K activations, as ggml's `ggml_vec_dot_iq1_s_q8_K` generic kernel: per 32-value
/// sub-block `ls = 2*scale3 + 1`, the exact integer sums of grid x activation (`sumi`) and of the activations signed by the
/// sub-block's delta (`sumi1`); the block gives `d * y.d * (sumi + 0.125 * sumi1)`.
fn iq1_s(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<50>().0.iter().enumerate() {
        let q8 = &qs[i * QK_K..(i + 1) * QK_K];
        let (mut sumi, mut sumi1) = (0i32, 0i32);
        for ib in 0..8 {
            let qh = u16::from_le_bytes([b[34 + 2 * ib], b[35 + 2 * ib]]);
            let ls = 2 * i32::from((qh >> 12) & 7) + 1;
            let delta = if qh & 0x8000 != 0 { -1i32 } else { 1 };
            let (mut l1, mut l2) = (0i32, 0i32);
            for l in 0..4 {
                let idx = usize::from(b[2 + ib * 4 + l]) | (usize::from((qh >> (3 * l)) & 7) << 8);
                let grid = IQ1S_GRID[idx].to_le_bytes();
                let y = &q8[ib * 32 + l * 8..][..8];
                for j in 0..8 {
                    l1 += i32::from(y[j]) * i32::from(grid[j] as i8);
                    l2 += i32::from(y[j]);
                }
            }
            sumi += ls * l1;
            sumi1 += ls * l2 * delta;
        }
        let dw = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        sumf += dw * d[i] * (sumi as f32 + 0.125 * sumi1 as f32);
    }
    sumf
}

fn iq1_m(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    iq1_m_dot_with(row, d, qs, iq1_m_sums_scalar)
}

/// Exact integer `(sumi1, sumi2)` of one IQ1_M block (see [`iq1_m_dot_with`]).
pub(crate) fn iq1_m_sums_scalar(b: &[u8], q8: &[i8]) -> (i32, i32) {
    let (qs_b, qh) = (&b[0..32], &b[32..48]);
    let sc: [u16; 4] = std::array::from_fn(|k| u16::from_le_bytes([b[48 + 2 * k], b[49 + 2 * k]]));
    let (mut sumi1, mut sumi2) = (0i32, 0i32);
    for ib in 0..8 {
        let (q, h) = (&qs_b[ib * 4..], &qh[ib * 2..]);
        let delta = [
            if h[0] & 0x08 != 0 { -1i32 } else { 1 },
            if h[0] & 0x80 != 0 { -1 } else { 1 },
            if h[1] & 0x08 != 0 { -1 } else { 1 },
            if h[1] & 0x80 != 0 { -1 } else { 1 },
        ];
        let (mut sum1, mut sum2) = ([0i32; 2], [0i32; 2]);
        for l in 0..4 {
            let idx = usize::from(q[l]) | ((usize::from(h[l / 2]) << (8 - 4 * (l % 2))) & 0x700);
            let grid = IQ1S_GRID[idx].to_le_bytes();
            let y = &q8[ib * 32 + l * 8..][..8];
            let (mut l1, mut l2) = (0i32, 0i32);
            for j in 0..8 {
                l1 += i32::from(y[j]) * i32::from(grid[j] as i8);
                l2 += i32::from(y[j]);
            }
            sum1[l / 2] += l1;
            sum2[l / 2] += l2 * delta[l];
        }
        let ls1 = 2 * i32::from((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1;
        let ls2 = 2 * i32::from((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1;
        sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
        sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
    }
    (sumi1, sumi2)
}

/// Float combination of a row with Q8_0 activations (32-value blocks, `d[i]` and `qs[i * 32..]`) and 18- or 34-byte
/// weight blocks with an f16 scale in bytes 0..2. `sum(b, q8)` is the exact integer sum of one block. The scalar and
/// AVX2 kernels share this function.
#[inline(always)]
pub(crate) fn q8_0_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    block_bytes: usize,
    sum: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.chunks_exact(block_bytes).enumerate() {
        let dall = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
        sumf += dall * sum(b, &qs[i * 32..(i + 1) * 32]) as f32;
    }
    sumf
}

/// Q8_0 weights (34-byte blocks): `sum_j w[j] * y[j]` per block.
fn q8_0(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    q8_0_dot_llama(row, d, qs, q8_0_lanes_scalar)
}

/// llama.cpp's AVX2 Q8_0 accumulation order: per block the 8 lane sums of four exact products, fused into 8 float
/// accumulators with `acc = fma(dall, lane, acc)`, reduced by `hsum_float_8` (S17c-U12).
pub(crate) fn q8_0_dot_llama(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    lanes: impl Fn(&[u8], &[i8]) -> [i32; 8],
) -> f32 {
    let mut acc = [0f32; 8];
    for (i, b) in row.as_chunks::<34>().0.iter().enumerate() {
        let dall = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
        let q = lanes(b, &qs[i * 32..(i + 1) * 32]);
        for (a, &q) in acc.iter_mut().zip(&q) {
            *a = dall.mul_add(q as f32, *a);
        }
    }
    ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]))
}

/// The 8 lane sums of one Q8_0 block: lane `l` is the exact sum of products `4l..4l+4`.
pub(crate) fn q8_0_lanes_scalar(b: &[u8], q8: &[i8]) -> [i32; 8] {
    let mut lanes = [0i32; 8];
    for (l, lane) in lanes.iter_mut().enumerate() {
        let mut s = 0i32;
        for j in 0..4 {
            s += i32::from(b[2 + 4 * l + j] as i8) * i32::from(q8[4 * l + j]);
        }
        *lane = s;
    }
    lanes
}

/// IQ4_NL weights (18-byte blocks, 16 nibbles, the IQ4_NL table): `sum_j y[j]*kv[lo_j] + y[j+16]*kv[hi_j]` per block.
/// MXFP4 weights (17-byte blocks) against Q8_0 activations, as ggml's `ggml_vec_dot_mxfp4_q8_0_generic`: per block the
/// exact integer sum of both nibble halves, scaled by `y.d * e8m0_half(e)` and accumulated in order.
fn mxfp4(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    mxfp4_dot_with(row, d, qs, mxfp4_sum_scalar)
}

/// MXFP4 float combination: per block the exact integer sum `sum(b, q8)` scaled by `y.d * e8m0_half(e)`, accumulated in order.
/// The scalar and AVX2 kernels share this function, so they differ only in how the integer sum is computed.
#[inline(always)]
pub(crate) fn mxfp4_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    sum: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<17>().0.iter().enumerate() {
        sumf += (d[i] * e8m0_to_f32_half(b[0])) * sum(b, &qs[i * 32..(i + 1) * 32]) as f32;
    }
    sumf
}

/// Exact integer sum of one MXFP4 block (byte 0 the scale, bytes 1..17 the nibbles) against 32 Q8_0 quants.
pub(crate) fn mxfp4_sum_scalar(b: &[u8], q8: &[i8]) -> i32 {
    let (mut s1, mut s2) = (0i32, 0i32);
    for j in 0..16 {
        s1 += i32::from(q8[j]) * i32::from(KVALUES_MXFP4[usize::from(b[1 + j] & 0xF)]);
        s2 += i32::from(q8[j + 16]) * i32::from(KVALUES_MXFP4[usize::from(b[1 + j] >> 4)]);
    }
    s1 + s2
}

/// Q4_0 block (18 bytes) against 32 Q8_0 quants: the exact integer sum of `(nibble - 8) * y` (ggml's generic kernel).
pub(crate) fn q4_0_sum(b: &[u8], q8: &[i8]) -> i32 {
    let mut s = 0i32;
    for j in 0..16 {
        s += i32::from(q8[j]) * (i32::from(b[2 + j] & 0xF) - 8);
        s += i32::from(q8[j + 16]) * (i32::from(b[2 + j] >> 4) - 8);
    }
    s
}

/// Q4_1 (20-byte blocks: `d`, `m`, 16 nibble bytes) and Q5_1 (24 bytes: `d`, `m`, 32 high bits, 16 nibble bytes) weights
/// against Q8_0 activations (S01-R034). ggml pairs these types with Q8_1 activations, whose block carries `s = f16(d_y *
/// sum(q_y))`; here the Q8_0 quantisation is reused and `s` is made from it, so the activation is the same as ggml's
/// (`d_y` is the stored f16 scale, ggml rounds the unrounded one: the min term can differ by one f16 rounding step).
/// Per block `term = (d * d_y) * sumi + m * s` (the exact integer `sumi` of the unsigned 4/5-bit values against the
/// quants), accumulated in block order; the HIP kernel does the same operations in the same order.
fn q8_1_style_dot(row: &[u8], d: &[f32], qs: &[i8], block_bytes: usize) -> f32 {
    q8_1_style_dot_with(row, d, qs, block_bytes, q8_1_sums_scalar)
}

/// The exact integer sums of one Q4_1 / Q5_1 block (`block_bytes` 20 or 24) against 32 Q8_0 quants: `(sum of unsigned weight * y, sum of y)`.
pub(crate) fn q8_1_sums_scalar(b: &[u8], q8: &[i8], block_bytes: usize) -> (i32, i32) {
    let (mut sumi, mut sumq) = (0i32, 0i32);
    if block_bytes == 20 {
        for j in 0..16 {
            sumi += i32::from(q8[j]) * i32::from(b[4 + j] & 0xF)
                + i32::from(q8[j + 16]) * i32::from(b[4 + j] >> 4);
        }
    } else {
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        for j in 0..16 {
            let x0 = i32::from(b[8 + j] & 0xF) | (((qh >> j) & 1) << 4) as i32;
            let x1 = i32::from(b[8 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4) as i32;
            sumi += i32::from(q8[j]) * x0 + i32::from(q8[j + 16]) * x1;
        }
    }
    for &q in q8 {
        sumq += i32::from(q);
    }
    (sumi, sumq)
}

/// The float combination of [`q8_1_style_dot`] with the integer sums supplied by `sums` (the scalar and the AVX2 kernels share it).
#[inline(always)]
pub(crate) fn q8_1_style_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    block_bytes: usize,
    sums: impl Fn(&[u8], &[i8], usize) -> (i32, i32),
) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.chunks_exact(block_bytes).enumerate() {
        let q8 = &qs[i * 32..(i + 1) * 32];
        let dw = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let m = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        let (sumi, sumq) = sums(b, q8, block_bytes);
        let s = f16_to_f32(f32_to_f16(d[i] * sumq as f32));
        let term = (dw * d[i]) * sumi as f32 + m * s;
        sumf += term;
    }
    sumf
}

/// Q5_0 block (22 bytes: scale, 32 high bits, 16 nibble bytes) against 32 Q8_0 quants: the exact integer sum of
/// `(5-bit - 16) * y`.
pub(crate) fn q5_0_sum(b: &[u8], q8: &[i8]) -> i32 {
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    let mut s = 0i32;
    for j in 0..16 {
        let x0 = i32::from(b[6 + j] & 0xF) | (((qh >> j) & 1) << 4) as i32;
        let x1 = i32::from(b[6 + j] >> 4) | (((qh >> (j + 16)) & 1) << 4) as i32;
        s += i32::from(q8[j]) * (x0 - 16) + i32::from(q8[j + 16]) * (x1 - 16);
    }
    s
}

fn iq4_nl(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    q8_0_dot_with(row, d, qs, 18, iq4_nl_sum_scalar)
}

pub(crate) fn iq4_nl_sum_scalar(b: &[u8], q8: &[i8]) -> i32 {
    let mut s = 0i32;
    for j in 0..16 {
        s += i32::from(q8[j]) * i32::from(KVALUES_IQ4NL[usize::from(b[2 + j] & 0xF)]);
        s += i32::from(q8[j + 16]) * i32::from(KVALUES_IQ4NL[usize::from(b[2 + j] >> 4)]);
    }
    s
}

/// Float combination of a Q2_0 row with Q8_0 activations: 18-byte blocks of 64 weights, each two 32-value sub-blocks
/// with their own activation scale. `sums(b, q8)` returns the exact integer sum of each sub-block. The scalar and AVX2
/// kernels share this function.
#[inline(always)]
pub(crate) fn q2_0_dot_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    sums: impl Fn(&[u8], &[i8]) -> [i32; 2],
) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<18>().0.iter().enumerate() {
        let d0 = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let s = sums(b, &qs[i * 64..(i + 1) * 64]);
        let mut sumi = 0f32;
        for k in 0..2 {
            sumi += d[i * 2 + k] * s[k] as f32;
        }
        sumf += d0 * sumi;
    }
    sumf
}

/// PQ2_0 row with Q8_K activations (ggml `ggml_vec_dot_pq2_0_q8_K_generic`, S01-R033): 34-byte blocks of 128 weights, each
/// half of a 256-value Q8_K block; `sumf += (d0 * yd) * sumi` per block. `sum(b, q8)` is the exact integer sum of one
/// block's 128 products; the scalar and AVX2 kernels share this function.
#[inline(always)]
pub(crate) fn pq2_0_q8_k_with(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    sum: impl Fn(&[u8], &[i8]) -> i32,
) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<34>().0.iter().enumerate() {
        let d0 = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let sumi = sum(b, &qs[i * 128..(i + 1) * 128]);
        sumf += (d0 * d[i >> 1]) * sumi as f32;
    }
    sumf
}

/// A block of `block_bytes` bytes of 128 weights read against four 32-value Q8_0 activation blocks (PQ2_0 rows whose width
/// is not a multiple of 256, and PTQ1_0; ggml `ggml_vec_dot_pq2_0_q8_0_generic` and `ggml_vec_dot_ptq1_0_q8_0_generic`):
/// `sumi += d1 * sumi_block` over the four, then `sumf += d0 * sumi`. `scale_at` is the offset of the f16 scale and
/// `sums(b, q8)` the exact integer sum of each 32-value sub-block.
#[inline(always)]
pub(crate) fn q8_0_x4_dot_with<const BYTES: usize>(
    row: &[u8],
    d: &[f32],
    qs: &[i8],
    scale_at: usize,
    sums: impl Fn(&[u8], &[i8]) -> [i32; 4],
) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<BYTES>().0.iter().enumerate() {
        let d0 = f16_to_f32(u16::from_le_bytes([b[scale_at], b[scale_at + 1]]));
        let s = sums(b, &qs[i * 128..(i + 1) * 128]);
        let mut sumi = 0f32;
        for k in 0..4 {
            sumi += d[i * 4 + k] * s[k] as f32;
        }
        sumf += d0 * sumi;
    }
    sumf
}

fn pq2_0_q8_k(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    pq2_0_q8_k_with(row, d, qs, |b, q8| pq2_0_sums_scalar(b, q8).iter().sum())
}

fn pq2_0_q8_0(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    q8_0_x4_dot_with::<34>(row, d, qs, 0, pq2_0_sums_scalar)
}

fn ptq1_0_q8_0(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    q8_0_x4_dot_with::<28>(row, d, qs, 26, ptq1_0_sums_scalar)
}

/// Exact integer sums of the four 32-value sub-blocks of one PQ2_0 block (`value = bits - 1`).
pub(crate) fn pq2_0_sums_scalar(b: &[u8], q8: &[i8]) -> [i32; 4] {
    std::array::from_fn(|k| {
        let mut block = 0i32;
        for (bi, &byte) in b[2 + k * 8..][..8].iter().enumerate() {
            for p in 0..4 {
                block +=
                    (i32::from((byte >> (2 * p)) & 3) - 1) * i32::from(q8[k * 32 + bi * 4 + p]);
            }
        }
        block
    })
}

/// Exact integer sums of the four 32-value sub-blocks of one PTQ1_0 block (the trits decoded into element order).
pub(crate) fn ptq1_0_sums_scalar(b: &[u8], q8: &[i8]) -> [i32; 4] {
    let trits = crate::dequant::ptq1_0_trits(b);
    std::array::from_fn(|k| {
        trits[k * 32..][..32]
            .iter()
            .zip(&q8[k * 32..][..32])
            .map(|(&t, &a)| i32::from(t) * i32::from(a))
            .sum()
    })
}

fn q2_0(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    q2_0_dot_with(row, d, qs, q2_0_sums_scalar)
}

/// Exact integer sums of the two 32-value sub-blocks of one Q2_0 block (`value = bits - 1`).
pub(crate) fn q2_0_sums_scalar(b: &[u8], q8: &[i8]) -> [i32; 2] {
    std::array::from_fn(|k| {
        let q = &b[2 + k * 8..][..8];
        let y = &q8[k * 32..][..32];
        let mut block = 0i32;
        for (bi, &byte) in q.iter().enumerate() {
            for p in 0..4 {
                block += (i32::from((byte >> (2 * p)) & 3) - 1) * i32::from(y[bi * 4 + p]);
            }
        }
        block
    })
}
