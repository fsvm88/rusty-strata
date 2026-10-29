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
    std::is_x86_feature_detected!("avx2")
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

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use crate::GgmlType;
    use crate::tables::{IQ2XXS_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
    use crate::vecdot::{
        iq2_xxs_dot_with, iq3_xxs_dot_with, iq4_xs_dot_with, k_dot_with, q6_dot_with, u32_at,
        unpack_scales_mins,
    };

    /// Entry point: only called after `enabled()` confirmed AVX2, which every kernel below is compiled for.
    #[target_feature(enable = "avx2")]
    pub(super) fn dispatch(ty: GgmlType, row: &[u8], d: &[f32], qs: &[i8]) -> Option<f32> {
        // The closures inherit `avx2` from this function, so the kernels they call need no `unsafe`.
        Some(match ty {
            GgmlType::Q4K => k_dot_with(row, d, qs, 144, |b, q8| k_block(b, q8, false)),
            GgmlType::Q5K => k_dot_with(row, d, qs, 176, |b, q8| k_block(b, q8, true)),
            GgmlType::Q6K => q6_dot_with(row, d, qs, |b, q8| q6_block(b, q8)),
            GgmlType::Iq4Xs => iq4_xs_dot_with(row, d, qs, |q4, q8| iq4_xs_sums(q4, q8)),
            GgmlType::Iq2Xxs => iq2_xxs_dot_with(row, d, qs, |b, q8| iq2_xxs_bsum(b, q8)),
            GgmlType::Iq3Xxs => iq3_xxs_dot_with(row, d, qs, |b, q8| iq3_xxs_bsum(b, q8)),
            _ => return None,
        })
    }

    /// 32 bytes from the start of `s` (panics when shorter), unaligned.
    #[target_feature(enable = "avx2")]
    fn load32(s: &[u8]) -> __m256i {
        let a: &[u8; 32] = s[..32].try_into().expect("slice of 32 bytes");
        // SAFETY: `a` is a live 32-byte array, and an unaligned load needs no further alignment.
        unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
    }

    /// 32 signed bytes from the start of `s` (panics when shorter), unaligned.
    #[target_feature(enable = "avx2")]
    fn load32_i8(s: &[i8]) -> __m256i {
        let a: &[i8; 32] = s[..32].try_into().expect("slice of 32 bytes");
        // SAFETY: `a` is a live 32-byte array, and an unaligned load needs no further alignment.
        unsafe { _mm256_loadu_si256(a.as_ptr().cast()) }
    }

    /// 16 bytes from the start of `s` (panics when shorter), unaligned.
    #[target_feature(enable = "avx2")]
    fn load16_u8(s: &[u8]) -> __m128i {
        let a: &[u8; 16] = s[..16].try_into().expect("slice of 16 bytes");
        // SAFETY: `a` is a live 16-byte array, and an unaligned load needs no further alignment.
        unsafe { _mm_loadu_si128(a.as_ptr().cast()) }
    }

    /// 16 signed bytes from the start of `s` (panics when shorter), unaligned.
    #[target_feature(enable = "avx2")]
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
        let ones16 = _mm256_set1_epi16(1);
        let (mut total, mut sumi) = (0i32, 0i32);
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
            let lo_s = hsum(_mm256_madd_epi16(_mm256_maddubs_epi16(lo, y_lo), ones16));
            let hi_s = hsum(_mm256_madd_epi16(_mm256_maddubs_epi16(hi, y_hi), ones16));
            let s_lo = hsum(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y_lo), ones16));
            let s_hi = hsum(_mm256_madd_epi16(_mm256_maddubs_epi16(ones8, y_hi), ones16));
            total += i32::from(scales[2 * j]) * lo_s + i32::from(scales[2 * j + 1]) * hi_s;
            sumi += i32::from(mins[2 * j]) * s_lo + i32::from(mins[2 * j + 1]) * s_hi;
        }
        (total, sumi)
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

    /// Sum over one 32-value group of `grid * sign * y`, exact in i32. `g[l]` holds the eight grid bytes of lanes
    /// `8l..8l+8` (little-endian u64); `signs[l]` has bit `k` set when lane `8l+k` is negated. Grid bytes are
    /// unsigned (up to 255), so they are widened as unsigned and the sign is applied to the 16-bit product by
    /// `(p ^ m) - m`, which is exact for every activation value (no `-128` wrap as in `sign_epi8`).
    #[target_feature(enable = "avx2")]
    fn grid_group_sum(g: [u64; 4], signs: [u8; 4], y: &[i8]) -> i32 {
        let grid = _mm256_set_epi64x(g[3] as i64, g[2] as i64, g[1] as i64, g[0] as i64);
        // byte k of the lane group l gets sign byte l: broadcast the four sign bytes, then select per lane
        let packed = u32::from_le_bytes(signs) as i32;
        let spread = _mm256_shuffle_epi8(
            _mm256_set1_epi32(packed),
            _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            ),
        );
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        // 0xFF where the lane's sign bit is set
        let neg = _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit);
        let yv = load32_i8(y);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        for half in 0..2 {
            let (gb, nb, yb) = if half == 0 {
                (
                    _mm256_castsi256_si128(grid),
                    _mm256_castsi256_si128(neg),
                    _mm256_castsi256_si128(yv),
                )
            } else {
                (
                    _mm256_extracti128_si256::<1>(grid),
                    _mm256_extracti128_si256::<1>(neg),
                    _mm256_extracti128_si256::<1>(yv),
                )
            };
            let p = _mm256_mullo_epi16(_mm256_cvtepu8_epi16(gb), _mm256_cvtepi8_epi16(yb));
            let m = _mm256_cvtepi8_epi16(nb); // -1 (0xFFFF) where negated, else 0
            let p = _mm256_sub_epi16(_mm256_xor_si256(p, m), m);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
        }
        hsum(acc)
    }

    /// Exact integer `bsum` of one IQ2_XXS block, as `vecdot::iq2_xxs_bsum_scalar`.
    #[target_feature(enable = "avx2")]
    fn iq2_xxs_bsum(b: &[u8], q8: &[i8]) -> i32 {
        let mut bsum = 0i32;
        for ib32 in 0..8 {
            let o = 2 + 8 * ib32;
            let (a0, a1) = (u32_at(b, o), u32_at(b, o + 4));
            let ls = (2 * (a1 >> 28) + 1) as i32;
            let bytes = a0.to_le_bytes();
            let g: [u64; 4] = std::array::from_fn(|l| IQ2XXS_GRID[usize::from(bytes[l])]);
            let signs: [u8; 4] =
                std::array::from_fn(|l| KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize]);
            bsum += grid_group_sum(g, signs, &q8[ib32 * 32..]) * ls;
        }
        bsum
    }

    /// Exact integer `bsum` of one IQ3_XXS block, as `vecdot::iq3_xxs_bsum_scalar`: lane group `l` is the two grid
    /// words `g1` (lanes 0..4) and `g2` (lanes 4..8), so the u64 is `g1 | g2 << 32`.
    #[target_feature(enable = "avx2")]
    fn iq3_xxs_bsum(b: &[u8], q8: &[i8]) -> i32 {
        let (q3, gas) = (&b[2..66], &b[66..98]);
        let mut bsum = 0i32;
        for ib32 in 0..8 {
            let aux = u32_at(gas, 4 * ib32);
            let ls = (2 * (aux >> 28) + 1) as i32;
            let g: [u64; 4] = std::array::from_fn(|l| {
                let g1 = u64::from(IQ3XXS_GRID[usize::from(q3[ib32 * 8 + 2 * l])]);
                let g2 = u64::from(IQ3XXS_GRID[usize::from(q3[ib32 * 8 + 2 * l + 1])]);
                g1 | (g2 << 32)
            });
            let signs: [u8; 4] =
                std::array::from_fn(|l| KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize]);
            bsum += grid_group_sum(g, signs, &q8[ib32 * 32..]) * ls;
        }
        bsum
    }

    /// IQ4_XS: the eight 16-value half-groups `kk` (`q4[kk*16..]`, `q8[kk*32..]`), each `sum_j y[j]*kv[lo_j] +
    /// y[j+16]*kv[hi_j]` with `kv` the IQ4_NL table, computed with `pshufb` lookups (exact i32).
    #[target_feature(enable = "avx2")]
    fn iq4_xs_sums(q4: &[u8], q8: &[i8]) -> [i32; 8] {
        let table = load16_i8(&KVALUES_IQ4NL);
        let m4 = _mm_set1_epi8(0x0F);
        let mut out = [0i32; 8];
        for (kk, o) in out.iter_mut().enumerate() {
            let q = load16_u8(&q4[kk * 16..]);
            let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, m4));
            let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), m4));
            let y_lo = _mm256_cvtepi8_epi16(load16_i8(&q8[kk * 32..]));
            let y_hi = _mm256_cvtepi8_epi16(load16_i8(&q8[kk * 32 + 16..]));
            let s = _mm256_add_epi32(
                _mm256_madd_epi16(y_lo, _mm256_cvtepi8_epi16(lo)),
                _mm256_madd_epi16(y_hi, _mm256_cvtepi8_epi16(hi)),
            );
            *o = hsum(s);
        }
        out
    }
}
