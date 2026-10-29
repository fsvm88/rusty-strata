//! Integer dot products of quantised weight rows with Q8_K activations: ports of ggml's `ggml_vec_dot_*_q8_K_generic`
//! (spec S11-R001/R002). The integer sums are exact; the float accumulation order follows the C reference, so a
//! result differs from ggml's SIMD builds only by float rounding of the per-block combination.

use crate::dequant::f16_to_f32;
use crate::tables::{IQ2XXS_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use crate::types::GgmlType;

const QK_K: usize = 256;

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// Is there an integer kernel for `ty` (Q8_K activations)?
#[must_use]
pub fn has_kernel(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq2Xxs
            | GgmlType::Iq3Xxs
            | GgmlType::Iq4Xs
    )
}

/// Dot of one weight row (`row` = whole blocks of `ty`) with the activation: `d[i]` is the scale of Q8_K block `i`
/// and `qs[i * 256 ..]` its quants. `None` when [`has_kernel`] is false. Lengths must match (checked by the caller).
#[must_use]
pub fn vec_dot(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
    Some(match ty {
        GgmlType::Q4K => q4_k(row, d, qs),
        GgmlType::Q5K => q5_k(row, d, qs),
        GgmlType::Q6K => q6_k(row, d, qs),
        GgmlType::Iq2Xxs => iq2_xxs(row, d, qs),
        GgmlType::Iq3Xxs => iq3_xxs(row, d, qs),
        GgmlType::Iq4Xs => iq4_xs(row, d, qs),
        _ => return None,
    })
}

/// ggml's six-bit scales and mins of a K-quant, unpacked from 12 bytes (`utmp` shuffling of the C reference).
fn unpack_scales_mins(s: &[u8]) -> ([u8; 8], [u8; 8]) {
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

/// Sum of `q8[l] * v[l]` over one 32-value group, exact in i32 (written as a plain reduction so it vectorises).
fn dot32(q8: &[i8], v: impl Iterator<Item = u8>) -> i32 {
    q8.iter()
        .zip(v)
        .map(|(&x, y)| i32::from(x) * i32::from(y))
        .sum()
}

/// Q4_K and Q5_K share everything but how the 5th bit is added. `high_bit(l, g)` is the extra 16 for value `l` of
/// 32-value group `g` (0 for Q4_K).
fn k_dot(row: &[u8], d: &[f32], qs: &[i8], block_bytes: usize, has_qh: bool) -> f32 {
    let mut sumf = 0f32;
    let mut neg = 0f32;
    for (i, b) in row.chunks_exact(block_bytes).enumerate() {
        let (dd, dmin) = (
            f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
            f16_to_f32(u16::from_le_bytes([b[2], b[3]])),
        );
        let (scales, mins) = unpack_scales_mins(&b[4..16]);
        let (hm, ql) = if has_qh {
            (&b[16..48], &b[48..176])
        } else {
            (&b[0..0], &b[16..144])
        };
        let q8 = &qs[i * QK_K..(i + 1) * QK_K];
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
        sumf += dd * d[i] * total as f32;
        neg += dmin * d[i] * sumi as f32;
    }
    sumf - neg
}

fn q4_k(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    k_dot(row, d, qs, 144, false)
}

fn q5_k(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    k_dot(row, d, qs, 176, true)
}

fn q6_k(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    let (mut sums, mut sumf) = ([0f32; 8], 0f32);
    for (i, b) in row.as_chunks::<210>().0.iter().enumerate() {
        let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
        let dd = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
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
        let q8 = &qs[i * QK_K..(i + 1) * QK_K];
        let mut lanes = [0i32; 8];
        for j in 0..16 {
            let scale = i32::from(sc[j] as i8);
            for l in 0..16 {
                lanes[l % 8] += scale * i32::from(q8[j * 16 + l]) * i32::from(a[j * 16 + l]);
            }
        }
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

fn iq2_xxs(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<66>().0.iter().enumerate() {
        let dall = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
        let q8 = &qs[i * QK_K..(i + 1) * QK_K];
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
        sumf += dall * bsum as f32;
    }
    0.125 * sumf
}

fn iq3_xxs(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<98>().0.iter().enumerate() {
        let dall = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
        let (q3, gas) = (&b[2..66], &b[66..98]);
        let q8 = &qs[i * QK_K..(i + 1) * QK_K];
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
        sumf += dall * bsum as f32;
    }
    0.25 * sumf
}

fn iq4_xs(row: &[u8], d: &[f32], qs: &[i8]) -> f32 {
    let mut sumf = 0f32;
    for (i, b) in row.as_chunks::<136>().0.iter().enumerate() {
        let d4d8 = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * d[i];
        let mut h = u16::from_le_bytes([b[2], b[3]]);
        let (scales_l, q4) = (&b[4..8], &b[8..136]);
        let q8 = &qs[i * QK_K..(i + 1) * QK_K];
        for ib in (0..8).step_by(2) {
            let ls1 = i32::from((scales_l[ib / 2] & 0xF) | ((h << 4) as u8 & 0x30));
            let ls2 = i32::from((scales_l[ib / 2] >> 4) | ((h << 2) as u8 & 0x30));
            h >>= 4;
            for (half, ls) in [(0usize, ls1), (1, ls2)] {
                let q = &q4[(ib + half) * 16..][..16];
                let y = &q8[(ib + half) * 32..][..32];
                let (mut s1, mut s2) = (0i32, 0i32);
                for j in 0..16 {
                    s1 += i32::from(y[j]) * i32::from(KVALUES_IQ4NL[usize::from(q[j] & 0xF)]);
                    s2 += i32::from(y[j + 16]) * i32::from(KVALUES_IQ4NL[usize::from(q[j] >> 4)]);
                }
                sumf += d4d8 * (ls - 32) as f32 * (s1 + s2) as f32;
            }
        }
    }
    sumf
}
