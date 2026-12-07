//! The fast-mode BF16 and f32 matvecs over many token rows (ADR 0051): a tall launch runs the output-and-row tiled
//! kernels (each block reuses its weights across the rows and the rows across the outputs), and every value equals the
//! one-row launch's bit for bit (each dot keeps the one-block-per-value kernel's fma chain and wave tree).
#![allow(clippy::expect_used, clippy::unwrap_used)]

use strata_gguf::GgmlType;

use crate::{Hip, f32_buffer_of};

fn hip() -> Option<Hip> {
    // no device: the test passes without running (as the other in-crate HIP tests do)
    if !Hip::is_available() {
        return None;
    }
    Some(Hip::open().expect("open"))
}

struct Lcg(u32);
impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((self.0 >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

/// (n_in, n_out, rows): tile multiples and not, the PLE/indexer widths of Qwen4, a short tail of rows.
const SHAPES: [(usize, usize, usize); 6] = [
    (2048, 64, 16),
    (2048, 37, 19),
    (1032, 13, 9),
    (4096, 24, 41),
    (2048, 128, 7),
    (1040, 3, 70),
];

fn bits(hip: &Hip, b: &crate::Buffer, n: usize) -> Vec<u32> {
    hip.download_f32(b, n)
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn tall_fast_matvecs_equal_the_one_row_launches_bit_for_bit() {
    let Some(hip) = hip() else {
        return;
    };
    let mut rng = Lcg(5);
    for (n_in, n_out, rows) in SHAPES {
        let x: Vec<f32> = (0..rows * n_in).map(|_| rng.unit() * 3.0).collect();
        let xb = f32_buffer_of(&hip, &x).unwrap();
        let wf: Vec<f32> = (0..n_out * n_in).map(|_| rng.unit() * 0.2).collect();
        let w16: Vec<u8> = wf
            .iter()
            .flat_map(|&v| strata_gguf::f32_to_bf16(v).to_le_bytes())
            .collect();
        let wb16 = hip.buffer(&w16).unwrap();
        let wb32 = f32_buffer_of(&hip, &wf).unwrap();
        let y = hip.alloc(rows * n_out * 4).unwrap();
        let y1 = hip.alloc(n_out * 4).unwrap();
        for kind in [GgmlType::Bf16, GgmlType::F32] {
            let launch = |xs: &crate::Buffer, ys: &crate::Buffer, r: usize| match kind {
                GgmlType::Bf16 => hip.matvec_half_fast_rows(kind, &wb16, xs, ys, n_in, n_out, r),
                _ => hip.matvec_f32_fast_rows(&wb32, xs, ys, n_in, n_out, r),
            };
            launch(&xb, &y, rows).unwrap();
            let got = bits(&hip, &y, rows * n_out);
            for r in 0..rows {
                let xr = f32_buffer_of(&hip, &x[r * n_in..(r + 1) * n_in]).unwrap();
                launch(&xr, &y1, 1).unwrap();
                let want = bits(&hip, &y1, n_out);
                assert_eq!(
                    &got[r * n_out..(r + 1) * n_out],
                    &want[..],
                    "{kind:?} {n_in}x{n_out}, row {r} of {rows}"
                );
            }
        }
    }
}
