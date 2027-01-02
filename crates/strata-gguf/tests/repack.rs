//! Exact repacks, and a host mirror of the Q2_K device kernel's block indexing (S17d-R016, R017).
#![allow(missing_docs)]

use strata_gguf::vecdot::vec_dot;
use strata_gguf::{GgmlType, dequantize_row, f32_to_f16, q3_k_to_q6_k};

/// xorshift64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// `n` blocks of `ty` with random bytes everywhere and finite f16 scales of either sign at `scale_at`.
fn blocks(r: &mut Rng, ty: GgmlType, n: usize, scale_at: &[usize]) -> Vec<u8> {
    let bb = ty.block_bytes();
    let mut out: Vec<u8> = (0..n * bb).map(|_| (r.next() >> 24) as u8).collect();
    for b in out.chunks_mut(bb) {
        for &at in scale_at {
            let mag = 0.001 + (r.next() % 1000) as f32 * 1e-6;
            let d = if r.next() & 1 == 0 { mag } else { -mag };
            b[at..at + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        }
    }
    out
}

fn dequant(ty: GgmlType, bytes: &[u8]) -> Vec<f32> {
    let mut out = vec![0f32; bytes.len() / ty.block_bytes() * ty.block_elems()];
    dequantize_row(ty, bytes, &mut out).unwrap();
    out
}

// covers S17d-R016
#[test]
fn q3_k_repacked_as_q6_k_dequantises_to_the_same_bits() {
    let mut r = Rng(0x17d0_0016);
    let src = blocks(&mut r, GgmlType::Q3K, 400, &[108]);
    let got = q3_k_to_q6_k(&src);
    assert_eq!(got.len(), 400 * 210);
    let want = dequant(GgmlType::Q3K, &src);
    let have = dequant(GgmlType::Q6K, &got);
    assert_eq!(want.len(), have.len());
    for (i, (w, h)) in want.iter().zip(&have).enumerate() {
        assert_eq!(w.to_bits(), h.to_bits(), "value {i}: {w} vs {h}");
    }
}

// covers S17d-R016
#[test]
fn q3_k_and_its_q6_k_repack_give_the_same_dot() {
    let mut r = Rng(0x17d0_0116);
    for _ in 0..50 {
        let src = blocks(&mut r, GgmlType::Q3K, 4, &[108]);
        let d: Vec<f32> = (0..4).map(|i| 0.01 * (i + 1) as f32).collect();
        let qs: Vec<i8> = (0..1024).map(|_| (r.next() % 255) as i8).collect();
        let a = vec_dot(GgmlType::Q3K, &src, &d, &qs).unwrap();
        let b = vec_dot(GgmlType::Q6K, &q3_k_to_q6_k(&src), &d, &qs).unwrap();
        assert!((a - b).abs() <= 1e-5 * a.abs().max(1.0), "{a} vs {b}");
    }
}

/// The arithmetic of `q2_k_item` in `strata-vulkan/shaders/kquant_matvec*.glsl`, word for word: item `j` of the
/// 84-byte block `w` (21 words) against the 64 activation words `qa` of one Q8_K block with scale `da`.
fn q2_k_item(w: &[u32], j: usize, qa: &[u32], da: f32) -> f32 {
    let (n, s, half) = (j >> 3, (j & 7) >> 1, j & 1);
    let sc = (w[j >> 2] >> (8 * (j & 3))) & 0xFF;
    let (mut tdot, mut sq) = (0i32, 0i32);
    for q in 0..4 {
        let au = (w[4 + n * 8 + half * 4 + q] >> (2 * s)) & 0x0303_0303;
        for (x, a) in au.to_le_bytes().iter().zip(qa[j * 4 + q].to_le_bytes()) {
            tdot += i32::from(*x as i8) * i32::from(a as i8);
            sq += i32::from(a as i8);
        }
    }
    let f16 = |bits: u32| strata_gguf::f16_to_f32(bits as u16);
    let (d, dmin) = (f16(w[20]), f16(w[20] >> 16));
    da * (d * ((sc & 15) as i32 * tdot) as f32 - dmin * ((sc >> 4) as i32 * sq) as f32)
}

// covers S17d-R017
/// The device kernel cannot run here, so its indexing is checked by this mirror against the CPU kernel.
#[test]
fn the_q2_k_kernel_indexing_gives_the_cpu_dot() {
    let mut r = Rng(0x17d0_0017);
    for _ in 0..200 {
        let row = blocks(&mut r, GgmlType::Q2K, 1, &[80, 82]);
        let words: Vec<u32> = row
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let qs: Vec<i8> = (0..256).map(|_| (r.next() % 255) as i8).collect();
        let qa: Vec<u32> = qs
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]))
            .collect();
        let da = 0.013f32;
        let got: f32 = (0..16).map(|j| q2_k_item(&words, j, &qa, da)).sum();
        let want = vec_dot(GgmlType::Q2K, &row, &[da], &qs).unwrap();
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1.0),
            "{got} vs {want}"
        );
    }
}
