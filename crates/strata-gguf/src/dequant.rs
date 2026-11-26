//! Bit-exact ports of ggml's `dequantize_row_*` (S01-R010..R019). Evaluation order follows the C reference.

use crate::error::{GgufError, Result};
use crate::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_IQ4NL, KVALUES_MXFP4,
};
use crate::types::GgmlType;

const IQ1S_DELTA: f32 = 0.125;

/// IEEE binary16 to binary32, exact for every input including subnormals, infinities and NaNs.
#[must_use]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let man = u32::from(h & 0x3FF);
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            // subnormal: normalise
            let shift = man.leading_zeros() - 21; // man has 10 significant bits in a u32
            let m = (man << shift) & 0x3FF;
            let e = 127 - 15 + 1 - shift;
            sign | (e << 23) | (m << 13)
        }
        (31, _) => sign | 0x7F80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

fn rd_f16(b: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn rd_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn rd_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// `v` negated when bit `j` of `signs` is set (the i-quants' `signs & kmask[j]`, where `kmask[j] == 1 << j`).
///
/// Flipping the sign bit equals multiplying by `-1.0` or `1.0` for every value a valid file can produce, and has no
/// branch, so the loops around it vectorise.
#[inline(always)]
fn signed(v: f32, signs: u8, j: usize) -> f32 {
    f32::from_bits(v.to_bits() ^ (u32::from((signs >> j) & 1) << 31))
}

/// Dequantises whole blocks of `ty` from `src` into `dst`.
///
/// `dst.len()` must be a multiple of the type's block size and `src.len()` exactly the matching number of block bytes.
///
/// # Errors
/// [`GgufError::BadBuffer`] when sizes do not match.
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let (be, bb) = (ty.block_elems(), ty.block_bytes());
    if !dst.len().is_multiple_of(be) || src.len() != dst.len() / be * bb {
        return Err(GgufError::BadBuffer {
            ty: ty.name(),
            src: src.len(),
            dst: dst.len(),
        });
    }
    // the plain float types: one tight loop, not a `match` per element (the F32 router matrix is read this way on every layer)
    match ty {
        GgmlType::F32 => {
            for (b, y) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                *y = f32::from_le_bytes(*b);
            }
            return Ok(());
        }
        // integer tables read as floats (exact below 2^24); they are lookup tables, not weights
        GgmlType::I32 => {
            for (b, y) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                *y = i32::from_le_bytes(*b) as f32;
            }
            return Ok(());
        }
        GgmlType::Bf16 => {
            for (b, y) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *y = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
            }
            return Ok(());
        }
        _ => {}
    }
    for (b, y) in src.chunks_exact(bb).zip(dst.chunks_exact_mut(be)) {
        match ty {
            GgmlType::F32 => y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            GgmlType::I32 => y[0] = i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            GgmlType::F16 => y[0] = rd_f16(b, 0),
            GgmlType::Bf16 => y[0] = f32::from_bits(u32::from(rd_u16(b, 0)) << 16),
            GgmlType::Q4_0 => q4_0(b, y),
            GgmlType::Q4_1 => q4_1(b, y),
            GgmlType::Q5_0 => q5_0(b, y),
            GgmlType::Q5_1 => q5_1(b, y),
            GgmlType::Q8_0 => q8_0(b, y),
            GgmlType::Q2_0 => q2_0(b, y),
            GgmlType::Q2K => q2_k(b, y),
            GgmlType::Q3K => q3_k(b, y),
            GgmlType::Q4K => q4_k(b, y),
            GgmlType::Q5K => q5_k(b, y),
            GgmlType::Q6K => q6_k(b, y),
            GgmlType::Iq4Nl => iq4_nl(b, y),
            GgmlType::Mxfp4 => mxfp4(b, y),
            GgmlType::Iq4Xs => iq4_xs(b, y),
            GgmlType::Iq2Xxs => iq2_xxs(b, y),
            GgmlType::Iq2Xs => iq2_xs(b, y),
            GgmlType::Pq2_0 => pq2_0(b, y),
            GgmlType::Ptq1_0 => ptq1_0(b, y),
            GgmlType::Iq2S => iq2_s(b, y),
            GgmlType::Iq3S => iq3_s(b, y),
            GgmlType::Iq3Xxs => iq3_xxs(b, y),
            GgmlType::Iq1S => iq1_s(b, y),
            GgmlType::Iq1M => iq1_m(b, y),
        }
    }
    Ok(())
}

fn q4_0(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    for j in 0..16 {
        y[j] = f32::from(i16::from(b[2 + j] & 0xF) - 8) * d;
        y[j + 16] = f32::from(i16::from(b[2 + j] >> 4) - 8) * d;
    }
}

fn q4_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (rd_f16(b, 0), rd_f16(b, 2));
    for j in 0..16 {
        y[j] = f32::from(b[4 + j] & 0xF) * d + m;
        y[j + 16] = f32::from(b[4 + j] >> 4) * d + m;
    }
}

/// The 5th bits of a Q5_0 / Q5_1 block's 32 weights, `qh` little-endian at `at`: element `j` of the low half is bit `j`,
/// of the high half bit `j + 16`.
fn q5_high(b: &[u8], at: usize, j: usize) -> (u8, u8) {
    let qh = u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    (((qh >> j) & 1) as u8, ((qh >> (j + 16)) & 1) as u8)
}

fn q5_0(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    for j in 0..16 {
        let (h0, h1) = q5_high(b, 2, j);
        y[j] = f32::from(i16::from((b[6 + j] & 0xF) | (h0 << 4)) - 16) * d;
        y[j + 16] = f32::from(i16::from((b[6 + j] >> 4) | (h1 << 4)) - 16) * d;
    }
}

fn q5_1(b: &[u8], y: &mut [f32]) {
    let (d, m) = (rd_f16(b, 0), rd_f16(b, 2));
    for j in 0..16 {
        let (h0, h1) = q5_high(b, 4, j);
        y[j] = f32::from((b[8 + j] & 0xF) | (h0 << 4)) * d + m;
        y[j + 16] = f32::from((b[8 + j] >> 4) | (h1 << 4)) * d + m;
    }
}

fn q8_0(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    for j in 0..32 {
        y[j] = f32::from(b[2 + j] as i8) * d;
    }
}

/// PQ2_0 (S01-R033): `d` then 32 bytes of 2-bit codes, `value = (code - 1) * d` (the `Q2_0` codec at group 128).
fn pq2_0(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    for j in 0..128 {
        let q = (b[2 + j / 4] >> ((j % 4) * 2)) & 3;
        y[j] = f32::from(i16::from(q) - 1) * d;
    }
}

/// The five trits of every byte value, `TRITS[v][n] = (((v * 3^n) mod 256) * 3 >> 8) - 1` (PTQ1_0 packs five trits per byte as
/// `t0 + 3 t1 + 9 t2 + 27 t3 + 81 t4` and reads trit `n` back this way; S01-R033).
pub(crate) static TRITS: [[i8; 5]; 256] = {
    let mut t = [[0i8; 5]; 256];
    let pow3 = [1u32, 3, 9, 27, 81];
    let mut v = 0usize;
    while v < 256 {
        let mut n = 0;
        while n < 5 {
            let q = (v as u32 * pow3[n]) & 0xFF;
            t[v][n] = (((q * 3) >> 8) as i8) - 1;
            n += 1;
        }
        v += 1;
    }
    t
};

/// The 128 trits of one PTQ1_0 block (`-1, 0, 1`) in element order (S01-R033): 24 bytes `qs` (five trits per byte) in
/// three stages of 32, 16 and 8 bytes (within a stage chunk of `c` bytes, trit `n` of byte `m` is element `n * c + m`),
/// then 2 bytes `qh` (four trits per byte, trit `n` of byte `h` is element `n * 2 + h`); the f16 scale is the last two
/// bytes.
#[allow(clippy::needless_range_loop)] // `n` selects a trit of a different table row per byte; an iterator would hide the layout
pub(crate) fn ptq1_0_trits(b: &[u8]) -> [i8; 128] {
    let (qs, qh) = (&b[..24], &b[24..26]);
    let mut out = [0i8; 128];
    let (mut o, mut j) = (0usize, 0usize);
    for c in [32usize, 16, 8] {
        while j + c <= qs.len() {
            for n in 0..5 {
                for m in 0..c {
                    out[o] = TRITS[usize::from(qs[j + m])][n];
                    o += 1;
                }
            }
            j += c;
        }
    }
    for n in 0..4 {
        for &h in qh {
            out[o] = TRITS[usize::from(h)][n];
            o += 1;
        }
    }
    debug_assert_eq!(o, 128);
    out
}

/// One PTQ1_0 block (28 bytes: 24 `qs`, 2 `qh`, the f16 scale) as one PQ2_0 block (34 bytes: the same scale, then 2-bit codes
/// `trit + 1`), the same 128 weights. The trit order is the file format's (S01-R033, [`ptq1_0_trits`]). The device engines repack a
/// PTQ1_0 matrix once at load so that it runs the 2-bit kernels (decoding five trits per byte costs more arithmetic than a
/// weight read saves).
///
/// # Panics
/// If `b` is not 28 bytes or `o` not 34.
pub fn ptq1_0_block_as_pq2_0(b: &[u8], o: &mut [u8]) {
    assert!(
        b.len() == 28 && o.len() == 34,
        "a PTQ1_0 block is 28 bytes and a PQ2_0 block 34"
    );
    o[0] = b[26];
    o[1] = b[27];
    o[2..].fill(0);
    for (e, t) in ptq1_0_trits(b).iter().enumerate() {
        o[2 + e / 4] |= ((*t + 1) as u8) << (2 * (e % 4));
    }
}

fn ptq1_0(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 26);
    for (o, t) in y.iter_mut().zip(ptq1_0_trits(b)) {
        *o = f32::from(t) * d;
    }
}

fn q2_0(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    for j in 0..64 {
        let q = (b[2 + j / 4] >> ((j % 4) * 2)) & 3;
        y[j] = f32::from(i16::from(q) - 1) * d;
    }
}

fn q6_k(b: &[u8], y: &mut [f32]) {
    let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
    let d = rd_f16(b, 208);
    for n in 0..2 {
        let (ql, qh, sc) = (&ql[n * 64..], &qh[n * 32..], &sc[n * 8..]);
        let y = &mut y[n * 128..];
        for l in 0..32 {
            let is = l / 16;
            let q1 = i32::from((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32;
            let q2 = i32::from((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            let q3 = i32::from((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            let q4 = i32::from((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            let s = |k: usize| f32::from(sc[is + k] as i8);
            y[l] = d * s(0) * q1 as f32;
            y[l + 32] = d * s(2) * q2 as f32;
            y[l + 64] = d * s(4) * q3 as f32;
            y[l + 96] = d * s(6) * q4 as f32;
        }
    }
}

/// MXFP4 (ggml `dequantize_row_mxfp4`): one E8M0 scale byte (halved, because the codebook is doubled) and 16 bytes of
/// nibbles; the low nibbles are values 0..16 of the block, the high nibbles 16..32.
fn mxfp4(b: &[u8], y: &mut [f32]) {
    let d = crate::vecdot::e8m0_to_f32_half(b[0]);
    for j in 0..16 {
        let q = b[1 + j];
        y[j] = f32::from(KVALUES_MXFP4[usize::from(q & 0xF)]) * d;
        y[j + 16] = f32::from(KVALUES_MXFP4[usize::from(q >> 4)]) * d;
    }
}

fn iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    for j in 0..16 {
        let q = b[2 + j];
        y[j] = d * f32::from(KVALUES_IQ4NL[usize::from(q & 0xF)]);
        y[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
    }
}

fn iq4_xs(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    let scales_h = rd_u16(b, 2);
    let scales_l = &b[4..8];
    let qs = &b[8..136];
    for ib in 0..8 {
        let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF)
            | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            let q = qs[ib * 16 + j];
            y[ib * 32 + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q & 0xF)]);
            y[ib * 32 + j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
        }
    }
}

fn iq2_xxs(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    for ib32 in 0..8 {
        let o = 2 + 8 * ib32; // each 32-element group is two u32 (8 bytes) after the f16 scale
        let a0 = rd_u32(b, o);
        let a1 = rd_u32(b, o + 4);
        let db = d * (0.5f32 + (a1 >> 28) as f32) * 0.25f32;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[usize::from(a0.to_le_bytes()[l])].to_le_bytes();
            let signs = KSIGNS_IQ2XS[((a1 >> (7 * l)) & 127) as usize];
            let out = &mut y[ib32 * 32 + l * 8..][..8];
            for (j, (o, &g)) in out.iter_mut().zip(&grid).enumerate() {
                *o = signed(db * f32::from(g), signs, j);
            }
        }
    }
}

/// IQ2_XS (S01-R032): `d`, 32 u16 (`grid index (9 bits) | sign index (7 bits) << 9`), 8 bytes of two 4-bit scales.
fn iq2_xs(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    let scales = &b[66..74];
    for ib32 in 0..8 {
        let db = [
            d * (0.5f32 + f32::from(scales[ib32] & 0xF)) * 0.25f32,
            d * (0.5f32 + f32::from(scales[ib32] >> 4)) * 0.25f32,
        ];
        for l in 0..4 {
            let q = u16::from_le_bytes([b[2 + 2 * (4 * ib32 + l)], b[3 + 2 * (4 * ib32 + l)]]);
            let grid = IQ2XS_GRID[usize::from(q & 511)].to_le_bytes();
            let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
            let dl = db[l / 2];
            let out = &mut y[ib32 * 32 + l * 8..][..8];
            for (j, (o, &g)) in out.iter_mut().zip(&grid).enumerate() {
                *o = signed(dl * f32::from(g), signs, j);
            }
        }
    }
}

fn iq2_s(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    let qs = &b[2..66];
    let qh = &b[66..74];
    let scales = &b[74..82];
    for ib32 in 0..8 {
        let db = [
            d * (0.5f32 + f32::from(scales[ib32] & 0xF)) * 0.25f32,
            d * (0.5f32 + f32::from(scales[ib32] >> 4)) * 0.25f32,
        ];
        for l in 0..4 {
            let dl = db[l / 2];
            let idx =
                usize::from(qs[ib32 * 4 + l]) | ((usize::from(qh[ib32]) << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[idx].to_le_bytes();
            let signs = qs[32 + ib32 * 4 + l];
            let out = &mut y[ib32 * 32 + l * 8..][..8];
            for (j, (o, &g)) in out.iter_mut().zip(&grid).enumerate() {
                *o = signed(dl * f32::from(g), signs, j);
            }
        }
    }
}

fn iq3_s(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    let qs = &b[2..66];
    let qh = &b[66..74];
    let signs = &b[74..106];
    let scales = &b[106..110];
    let (mut qo, mut so, mut yo) = (0usize, 0usize, 0usize);
    for ib32 in (0..8).step_by(2) {
        let db1 = d * (1 + 2 * i32::from(scales[ib32 / 2] & 0xF)) as f32;
        let db2 = d * (1 + 2 * i32::from(scales[ib32 / 2] >> 4)) as f32;
        for (pass, db) in [db1, db2].into_iter().enumerate() {
            let h = usize::from(qh[ib32 + pass]);
            for l in 0..4 {
                let g1 = IQ3S_GRID[usize::from(qs[qo + 2 * l]) | ((h << (8 - 2 * l)) & 256)]
                    .to_le_bytes();
                let g2 = IQ3S_GRID[usize::from(qs[qo + 2 * l + 1]) | ((h << (7 - 2 * l)) & 256)]
                    .to_le_bytes();
                let sg = signs[so + l];
                let out = &mut y[yo..][..8];
                for j in 0..4 {
                    out[j] = signed(db * f32::from(g1[j]), sg, j);
                    out[j + 4] = signed(db * f32::from(g2[j]), sg, j + 4);
                }
                yo += 8;
            }
            qo += 8;
            so += 4;
        }
    }
}

fn iq1_s(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    for ib in 0..8 {
        let qh = rd_u16(b, 34 + 2 * ib);
        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 { -0.125f32 } else { 0.125 };
        for l in 0..4 {
            let idx = usize::from(b[2 + ib * 4 + l]) | (usize::from((qh >> (3 * l)) & 7) << 8);
            let grid = IQ1S_GRID[idx].to_le_bytes();
            for j in 0..8 {
                y[ib * 32 + l * 8 + j] = dl * (f32::from(grid[j] as i8) + delta);
            }
        }
    }
}

fn iq1_m(b: &[u8], y: &mut [f32]) {
    let qs = &b[0..32];
    let qh = &b[32..48];
    let sc = [rd_u16(b, 48), rd_u16(b, 50), rd_u16(b, 52), rd_u16(b, 54)];
    let scale =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    let d = f16_to_f32(scale);
    for ib in 0..8 {
        let dl1 = d * (2 * i32::from((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1) as f32;
        let dl2 = d * (2 * i32::from((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
        let (q, h) = (&qs[ib * 4..], &qh[ib * 2..]);
        let idx = [
            usize::from(q[0]) | ((usize::from(h[0]) << 8) & 0x700),
            usize::from(q[1]) | ((usize::from(h[0]) << 4) & 0x700),
            usize::from(q[2]) | ((usize::from(h[1]) << 8) & 0x700),
            usize::from(q[3]) | ((usize::from(h[1]) << 4) & 0x700),
        ];
        let delta = [
            if h[0] & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if h[0] & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if h[1] & 0x08 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
            if h[1] & 0x80 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            },
        ];
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let grid = IQ1S_GRID[idx[l]].to_le_bytes();
            for j in 0..8 {
                y[ib * 32 + l * 8 + j] = dl * (f32::from(grid[j] as i8) + delta[l]);
            }
        }
    }
}

/// `dequantize_row_q2_K` (upstream `ggml/src/ggml-quants.c`): 16 sub-blocks of 16 values, each with a 4-bit scale
/// (low nibble of `scales[j]`) and a 4-bit min (high nibble), the 2-bit quants in `qs` and the super-scales at the end
/// of the block.
fn q2_k(b: &[u8], y: &mut [f32]) {
    let (scales, qs) = (&b[0..16], &b[16..80]);
    let (d, min) = (rd_f16(b, 80), rd_f16(b, 82));
    let (mut is, mut at) = (0usize, 0usize);
    for k in 0..2 {
        let q = &qs[k * 32..][..32];
        for shift in [0u32, 2, 4, 6] {
            for half in 0..2 {
                let sc = scales[is];
                is += 1;
                let (dl, ml) = (d * f32::from(sc & 0xF), min * f32::from(sc >> 4));
                for (l, o) in y[at..][..16].iter_mut().enumerate() {
                    *o = dl * f32::from((q[half * 16 + l] >> shift) & 3) - ml;
                }
                at += 16;
            }
        }
    }
}

/// `dequantize_row_q3_K` (upstream `ggml/src/ggml-quants.c`): the 2-bit quants in `qs` plus the fourth (high) bit in
/// `hmask` give signed levels -4..3, and the sixteen 6-bit sub-block scales in `scales` are unsigned fields biased by
/// 32 (the scale is the field minus 32).
///
/// The packing of `scales` is ggml's `dequantize_row_q3_K` / `ggml_vec_dot_q3_K_q8_K_generic` shuffle: sub-block `j`
/// of 0..8 has its low nibble in `scales[j]` and sub-blocks 8..16 in the high nibble, with the top two bits of every
/// sub-block scale in the 2-bit fields of `scales[8 + j%4]` (see [`unpack_q3_k_scales`]).
fn q3_k(b: &[u8], y: &mut [f32]) {
    let (hm, qs) = (&b[0..32], &b[32..96]);
    let d = rd_f16(b, 108);
    let scales = unpack_q3_k_scales(&b[96..108]);
    for k in 0..2 {
        let q = &qs[k * 32..][..32];
        for (j, shift) in [0u32, 2, 4, 6].into_iter().enumerate() {
            // the 4th bit of half-block 4k + j of the block: bit 4k+j of every hmask byte
            let m = 1u8 << (4 * k + j);
            for half in 0..2 {
                let dl = d * (f32::from(scales[8 * k + 2 * j + half]) - 32.0);
                for (l, o) in y[(k * 128 + j * 32 + half * 16)..][..16]
                    .iter_mut()
                    .enumerate()
                {
                    let (q2, h) = (q[half * 16 + l], hm[half * 16 + l]);
                    let level = i32::from((q2 >> shift) & 3) - if h & m != 0 { 0 } else { 4 };
                    *o = dl * level as f32;
                }
            }
        }
    }
}

/// The sixteen unsigned 6-bit scales of a Q3_K block, unpacked from the 12 bytes ggml packs them in. Each is a scale
/// biased by +32 (`scale - 32` spans -32..31). This is `dequantize_row_q3_K`'s `uint32_t aux[4]` shuffle, word for
/// word: sub-blocks 0..8 have their low nibbles in `s[0..8]` and sub-blocks 8..16 their high nibbles, and the top two
/// bits of every sub-block scale are the 2-bit field `j/4` of `s[8 + j%4]`.
pub(crate) fn unpack_q3_k_scales(s: &[u8]) -> [u8; 16] {
    const K1: u32 = 0x0303_0303;
    const K2: u32 = 0x0f0f_0f0f;
    let (a0, a1, top) = (rd_u32(s, 0), rd_u32(s, 4), rd_u32(s, 8));
    let (b0, b1) = (a0, a1);
    // the second half of the sixteen scales, and the top bits of the first half
    let a2 = ((b0 >> 4) & K2) | (((top >> 4) & K1) << 4);
    let a3 = ((b1 >> 4) & K2) | (((top >> 6) & K1) << 4);
    let a0 = (a0 & K2) | ((top & K1) << 4);
    let a1 = (a1 & K2) | (((top >> 2) & K1) << 4);
    let mut out = [0u8; 16];
    out[..4].copy_from_slice(&a0.to_le_bytes());
    out[4..8].copy_from_slice(&a1.to_le_bytes());
    out[8..12].copy_from_slice(&a2.to_le_bytes());
    out[12..].copy_from_slice(&a3.to_le_bytes());
    out
}

/// ggml `get_scale_min_k4`: the 6-bit scale and min of sub-block `j` packed in 12 bytes.
fn scale_min_k4(j: usize, s: &[u8]) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        (
            (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4),
            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
        )
    }
}

fn q4_k(b: &[u8], y: &mut [f32]) {
    let (d, min) = (rd_f16(b, 0), rd_f16(b, 2));
    let (scales, qs) = (&b[4..16], &b[16..144]);
    for g in 0..4 {
        let (sc, m) = scale_min_k4(2 * g, scales);
        let (d1, m1) = (d * f32::from(sc), min * f32::from(m));
        let (sc, m) = scale_min_k4(2 * g + 1, scales);
        let (d2, m2) = (d * f32::from(sc), min * f32::from(m));
        let q = &qs[g * 32..][..32];
        let (lo, hi) = y[g * 64..][..64].split_at_mut(32);
        for ((l, h), &qv) in lo.iter_mut().zip(hi.iter_mut()).zip(q) {
            *l = d1 * f32::from(qv & 0xF) - m1;
            *h = d2 * f32::from(qv >> 4) - m2;
        }
    }
}

fn q5_k(b: &[u8], y: &mut [f32]) {
    let (d, min) = (rd_f16(b, 0), rd_f16(b, 2));
    let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
    let (mut u1, mut u2) = (1u8, 2u8);
    for g in 0..4 {
        let (sc, m) = scale_min_k4(2 * g, scales);
        let (d1, m1) = (d * f32::from(sc), min * f32::from(m));
        let (sc, m) = scale_min_k4(2 * g + 1, scales);
        let (d2, m2) = (d * f32::from(sc), min * f32::from(m));
        let ql = &qs[g * 32..][..32];
        let (ylo, yhi) = y[g * 64..][..64].split_at_mut(32);
        for (((o1, o2), &q), &h) in ylo.iter_mut().zip(yhi.iter_mut()).zip(ql).zip(qh) {
            let lo = f32::from((q & 0xF) + (u8::from(h & u1 != 0) << 4));
            let hi = f32::from((q >> 4) + (u8::from(h & u2 != 0) << 4));
            *o1 = d1 * lo - m1;
            *o2 = d2 * hi - m2;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn iq3_xxs(b: &[u8], y: &mut [f32]) {
    let d = rd_f16(b, 0);
    let (qs, sas) = (&b[2..98], &b[2 + 64..98]);
    for ib32 in 0..8 {
        let aux = rd_u32(sas, 4 * ib32);
        let db = d * (0.5f32 + (aux >> 28) as f32) * 0.5f32;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[usize::from(qs[ib32 * 8 + 2 * l])].to_le_bytes();
            let g2 = IQ3XXS_GRID[usize::from(qs[ib32 * 8 + 2 * l + 1])].to_le_bytes();
            let out = &mut y[ib32 * 32 + l * 8..][..8];
            for j in 0..4 {
                out[j] = signed(db * f32::from(g1[j]), signs, j);
                out[j + 4] = signed(db * f32::from(g2[j]), signs, j + 4);
            }
        }
    }
}

/// IEEE binary32 to binary16, round to nearest even; overflow gives infinity, NaN stays NaN (quiet).
#[must_use]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x007F_FFFF;
    if exp == 0xFF {
        return sign
            | 0x7C00
            | if man != 0 {
                0x0200 | (man >> 13) as u16
            } else {
                0
            };
    }
    let e = exp - 127 + 15; // rebiased exponent
    if e >= 0x1F {
        return sign | 0x7C00; // overflow
    }
    if e <= 0 {
        // subnormal half (or zero): shift the significand with its implicit bit right
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32; // 13 + (1 - e)
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && half & 1 == 1);
        return sign | (half + u32::from(round_up)) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1FFF;
    let round_up = rem > 0x1000 || (rem == 0x1000 && half & 1 == 1);
    sign | (half + u32::from(round_up)) as u16 // a carry into the exponent is correct (rounds up to the next binade or infinity)
}

/// IEEE binary32 to bfloat16, round to nearest even (ggml `ggml_fp32_to_bf16`); NaN stays NaN (quiet).
#[must_use]
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) | 64) as u16;
    }
    ((u.wrapping_add(0x7FFF + ((u >> 16) & 1))) >> 16) as u16
}
