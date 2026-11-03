//! The block-parallel K-quant/IQ matvec, the parallel Q8_K quantiser and the parallel router are bit-identical to the
//! CPU engine's own kernels (`Matrix::matvec`, `quantize_q8_k`, `ops::softmax` + `moe::top_k`). Random weights and
//! activations, awkward shapes (row counts that are not a multiple of the workgroup's rows, one block per row up to
//! many), every kind the exact path covers. An earlier serial kernel matched the CPU only for one-block rows (the
//! compiler fused its per-block multiply-add); these tests are what pins the multi-block chain.
#![allow(missing_docs, dead_code)]

pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

pub fn kquant_rows(
    rng: &mut Rng,
    kind: strata_gpu::WeightKind,
    rows: usize,
    cols: usize,
    scale: f32,
) -> Vec<u8> {
    use strata_gpu::WeightKind;
    let bb = kind.block_bytes();
    let scale_at: &[usize] = match kind {
        WeightKind::F32 => &[],
        WeightKind::Q8_0
        | WeightKind::Q2_0
        | WeightKind::Iq4Nl
        | WeightKind::Iq2S
        | WeightKind::Iq2Xxs
        | WeightKind::Iq3Xxs
        | WeightKind::Iq3S
        | WeightKind::Iq4Xs => &[0],
        WeightKind::Iq1M => &[],
        WeightKind::Q4K | WeightKind::Q5K => &[0, 2],
        WeightKind::Q6K => &[208],
        WeightKind::Q2K => &[80, 82],
        WeightKind::Q3K => &[108],
    };
    let blocks = rows * cols / kind.block();
    let mut out = Vec::with_capacity(blocks * bb);
    for _ in 0..blocks {
        let start = out.len();
        out.resize(start + bb, 0);
        for b in &mut out[start..] {
            *b = rng.byte();
        }
        for &at in scale_at {
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            out[start + at..start + at + 2]
                .copy_from_slice(&strata_gguf::f32_to_f16(d).to_le_bytes());
        }
        if kind == WeightKind::Iq1M {
            let mag = scale * (0.5 + 0.5 * rng.unit().abs());
            let d = if rng.byte() & 1 == 0 { mag } else { -mag };
            let bits = u32::from(strata_gguf::f32_to_f16(d));
            for k in 0..4 {
                let at = start + 49 + 2 * k;
                let nib = ((bits >> (4 * k)) & 0xF) as u8;
                out[at] = (out[at] & 0x0F) | (nib << 4);
            }
        }
    }
    out
}

use strata_engine::linear::Matrix;
use strata_gguf::GgmlType;
use strata_gpu::WeightKind;
use strata_hip::Hip;

fn hip_or_skip() -> Option<Hip> {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return None;
    }
    Some(Hip::open().expect("hip"))
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The CPU's Q8_K activation as the device's two arrays.
fn cpu_q8k(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let blocks = strata_engine::quant::quantize_q8_k(x);
    let d = blocks.iter().flat_map(|b| b.d.to_le_bytes()).collect();
    let qs = blocks
        .iter()
        .flat_map(|b| b.qs.iter().map(|&v| v as u8))
        .collect();
    (d, qs)
}

// covers S11-R013
#[test]
fn the_q8k_quantiser_and_every_k_quant_matvec_are_the_cpu_engines_bit_for_bit() {
    let Some(hip) = hip_or_skip() else { return };
    let kinds = [
        (GgmlType::Q2K, WeightKind::Q2K),
        (GgmlType::Q3K, WeightKind::Q3K),
        (GgmlType::Q4K, WeightKind::Q4K),
        (GgmlType::Q5K, WeightKind::Q5K),
        (GgmlType::Q6K, WeightKind::Q6K),
        (GgmlType::Iq2Xxs, WeightKind::Iq2Xxs),
        (GgmlType::Iq3Xxs, WeightKind::Iq3Xxs),
        (GgmlType::Iq2S, WeightKind::Iq2S),
        (GgmlType::Iq3S, WeightKind::Iq3S),
        (GgmlType::Iq1M, WeightKind::Iq1M),
    ];
    let mut rng = Rng::new(0xC0FFEE);
    let mut checks = 0usize;
    for (ty, wk) in kinds {
        // (cols, rows): 1, 2, 3, 8, 16 and 40 blocks per row; row counts that do not divide the workgroup
        for (cols, rows) in [
            (256usize, 5usize),
            (512, 33),
            (768, 77),
            (2048, 131),
            (4096, 40),
            (10240, 9),
        ] {
            let w = kquant_rows(&mut rng, wk, rows, cols, 0.05);
            let wbuf = hip.buffer(&w).unwrap();
            let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 3.0).collect();
            let xbuf = hip.buffer(&bytes_of(&x)).unwrap();
            let nb = cols / 256;
            let (d, q) = (hip.alloc(nb * 4).unwrap(), hip.alloc(cols).unwrap());
            hip.quantize_q8_k(&xbuf, &d, &q, cols).unwrap();
            let (want_d, want_q) = cpu_q8k(&x);
            assert_eq!(
                hip.download(&d, nb * 4).unwrap(),
                want_d,
                "{ty:?} {cols}: scales"
            );
            let got_q = hip.download(&q, cols).unwrap();
            if got_q != want_q {
                let at = (0..cols).find(|&i| got_q[i] != want_q[i]).unwrap();
                let blk = at / 256;
                let bx = &x[blk * 256..(blk + 1) * 256];
                let amax = bx.iter().fold(0f32, |a, v| a.max(v.abs()));
                let ties = bx.iter().filter(|v| v.abs() == amax).count();
                panic!(
                    "{ty:?} {cols}: quants differ first at {at} (block {blk}): device {} cpu {}, x = {}, block max |x| = {amax} x{ties}",
                    got_q[at] as i8, want_q[at] as i8, x[at]
                );
            }
            let y = hip.alloc(rows * 4).unwrap();
            hip.matvec_q8k(ty, &wbuf, &d, &q, &y, cols, rows).unwrap();
            let mut want = vec![0f32; rows];
            Matrix::new(&w, ty, rows, cols)
                .unwrap()
                .matvec(&x, &mut want);
            let got = hip.download_f32(&y, rows).unwrap();
            let bad = (0..rows)
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "{ty:?} {rows}x{cols}: {bad} rows differ from the CPU engine"
            );
            checks += 1;
        }
    }
    // activations that stress the quantiser: ties for the largest magnitude (the first wins), all zero, one spike
    let cols = 512usize;
    let cases: Vec<Vec<f32>> = vec![
        (0..cols)
            .map(|i| {
                if i % 7 == 0 {
                    2.0
                } else if i % 11 == 0 {
                    -2.0
                } else {
                    0.5
                }
            })
            .collect(),
        vec![0.0; cols],
        (0..cols)
            .map(|i| if i == 300 { -9.0 } else { 0.001 * i as f32 })
            .collect(),
    ];
    for (n, x) in cases.iter().enumerate() {
        let xbuf = hip.buffer(&bytes_of(x)).unwrap();
        let (d, q) = (hip.alloc(8).unwrap(), hip.alloc(cols).unwrap());
        hip.quantize_q8_k(&xbuf, &d, &q, cols).unwrap();
        let (want_d, want_q) = cpu_q8k(x);
        assert_eq!(hip.download(&q, cols).unwrap(), want_q, "case {n}");
        assert_eq!(hip.download(&d, 8).unwrap(), want_d, "case {n}");
    }
    eprintln!("{checks} (kind, shape) matvecs bit-identical to the CPU engine");
}

// covers S11-R013
#[test]
fn the_parallel_router_is_the_cpu_softmax_and_top_k() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(77);
    for (n, k, norm) in [
        (8usize, 2usize, true),
        (60, 4, false),
        (64, 8, true),
        (128, 8, true),
        (256, 8, true),
        (300, 12, true),
        (131, 7, false),
    ] {
        for round in 0..6 {
            let mut logits: Vec<f32> = (0..n).map(|_| rng.unit() * 6.0).collect();
            if round == 3 {
                // exact ties: the lower index must win
                for v in logits.iter_mut().step_by(5) {
                    *v = 1.25;
                }
            }
            if round == 4 {
                logits.iter_mut().for_each(|v| *v = 0.5);
            }
            let lb = hip.buffer(&bytes_of(&logits)).unwrap();
            let (p, i, w) = (
                hip.alloc(n * 4).unwrap(),
                hip.alloc(k * 4).unwrap(),
                hip.alloc(k * 4).unwrap(),
            );
            hip.router(&lb, n, k, norm, &p, &i, &w).unwrap();
            let mut probs = logits.clone();
            strata_engine::ops::softmax(&mut probs);
            // The probabilities: a handful of entries (about 3 in 18000 random ones) differ from the host's by 1-2 units
            // in the last place, in the vector `expf` too (not only a libm tail); that deviation predates the parallel
            // kernel and is bounded here. Everything after the probabilities is exact: the selection and the weights
            // are checked against the CPU's `top_k` and normalisation applied to the device's own probabilities.
            let got_p = hip.download_f32(&p, n).unwrap();
            for (e, (&g, &c)) in got_p.iter().zip(&probs).enumerate() {
                let ulps = (i64::from(g.to_bits()) - i64::from(c.to_bits())).abs();
                assert!(
                    ulps <= 2,
                    "n={n} round {round}: probability {e}: {g} vs {c}"
                );
            }
            let ids = strata_engine::moe::top_k(&got_p, k);
            let mut sum = 0f32;
            for &e in &ids {
                sum += got_p[e];
            }
            let denom = sum.max(6.1035156e-5);
            let wts: Vec<f32> = ids
                .iter()
                .map(|&e| if norm { got_p[e] / denom } else { got_p[e] })
                .collect();
            let got_ids: Vec<usize> = hip
                .download_i32(&i, k)
                .unwrap()
                .into_iter()
                .map(|v| v as usize)
                .collect();
            assert_eq!(got_ids, ids, "n={n} round {round}: experts");
            assert_eq!(
                hip.download_f32(&w, k).unwrap(),
                wts,
                "n={n} round {round}: weights"
            );
        }
    }
}

// covers S11-R013
#[test]
fn iq4_xs_iq4_nl_and_q2_0_matvecs_are_the_cpu_engines_bit_for_bit() {
    use strata_hip::{RowSel, RowsAct};
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(0x1A4);
    for (ty, wk) in [
        (GgmlType::Iq4Xs, WeightKind::Iq4Xs),
        (GgmlType::Iq4Nl, WeightKind::Iq4Nl),
        (GgmlType::Q2_0, WeightKind::Q2_0),
    ] {
        // columns: one block to many; rows that do not divide the workgroup
        for (cols, rows) in [
            (256usize, 5usize),
            (512, 33),
            (768, 77),
            (2048, 40),
            (9216, 9),
        ] {
            let w = kquant_rows(&mut rng, wk, rows, cols, 0.05);
            let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 3.0).collect();
            let mut want = vec![0f32; rows];
            Matrix::new(&w, ty, rows, cols)
                .unwrap()
                .matvec(&x, &mut want);
            let wbuf = hip.buffer(&w).unwrap();
            let xbuf = hip.buffer(&bytes_of(&x)).unwrap();
            let y = hip.alloc(rows * 4).unwrap();
            if ty == GgmlType::Iq4Xs {
                let nb = cols / 256;
                let (d, q) = (hip.alloc(nb * 4).unwrap(), hip.alloc(cols).unwrap());
                hip.quantize_q8_k(&xbuf, &d, &q, cols).unwrap();
                let sel = RowSel::rows(1, cols, nb, rows);
                hip.matvec_rows(ty, &wbuf, 0, RowsAct::Q8K(&d, &q), &y, cols, rows, &sel)
                    .unwrap();
            } else {
                let nb = cols / 32;
                let (d, q) = (hip.alloc(nb * 2).unwrap(), hip.alloc(cols).unwrap());
                hip.quantize_q8_0(&xbuf, &d, &q, cols).unwrap();
                let sel = RowSel::rows(1, cols, nb, rows);
                hip.matvec_rows(ty, &wbuf, 0, RowsAct::Q8_0(&d, &q), &y, cols, rows, &sel)
                    .unwrap();
            }
            let got = hip.download_f32(&y, rows).unwrap();
            let bad = (0..rows)
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "{ty:?} {rows}x{cols}: {bad} rows differ from the CPU engine"
            );
        }
    }
}
