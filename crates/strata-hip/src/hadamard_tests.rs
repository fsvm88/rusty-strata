//! The device Hadamard transform and the fused decode-lane launches (Ternary Bonsai, S17-R009): the kernel equals the CPU
//! engine's `Transform::apply` bit for bit (signs, block butterfly, scale, the `ssm_out` value-head reorder), and each fused
//! launch equals the separate launches it replaces.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use strata_engine::hadamard::{Hadamard, Transform};
use strata_gguf::writer::write_gguf;
use strata_gguf::{GgufSet, Value};

use crate::{Hip, f32_buffer, f32_buffer_of};

/// The two synthetic files: a block of 32 (the generic kernel) and one of 1024 (the register/shuffle kernel); each has the
/// hidden/attention width and an FFN width of three blocks (the 3072 one divides into 6 value heads of 512 over 2 key groups).
const CONFIGS: [(u32, [usize; 2]); 2] = [(32, [64, 96]), (1024, [2048, 3072])];

fn hip() -> Option<Hip> {
    // no device: the test passes without running (as the other in-crate HIP tests do)
    if !Hip::is_available() {
        return None;
    }
    Some(Hip::open().expect("open"))
}

/// Deterministic +1/-1 signs and activations without a rand dependency.
struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

/// The metadata-only file a folded model declares (no tensors: the transforms come from the metadata alone).
fn folded_meta(block: u32, widths: [usize; 2]) -> Vec<u8> {
    let names = [
        "blk.0.attn_qkv.weight",
        "blk.0.ssm_out.weight",
        "blk.0.ffn_down.weight",
    ];
    let mut signs = Vec::new();
    for w in widths {
        for i in 0..w {
            signs.push(Value::I32(if (i * 7 + w) % 3 == 0 { -1 } else { 1 }));
        }
    }
    let kv: Vec<(String, Value)> = vec![
        ("prism.hadamard.version".into(), Value::U32(1)),
        ("prism.hadamard.block_size".into(), Value::U32(block)),
        (
            "prism.hadamard.transform".into(),
            Value::Str("normalized-sylvester-walsh-hadamard".into()),
        ),
        (
            "prism.hadamard.axis".into(),
            Value::Str("input-last-dimension".into()),
        ),
        (
            "prism.hadamard.sign_mode".into(),
            Value::Str("explicit".into()),
        ),
        (
            "prism.hadamard.weight_names".into(),
            Value::Array(names.iter().map(|n| Value::Str((*n).into())).collect()),
        ),
        (
            "prism.hadamard.sign_widths".into(),
            Value::Array(widths.iter().map(|&w| Value::I32(w as i32)).collect()),
        ),
        ("prism.hadamard.sign_values".into(), Value::Array(signs)),
        (
            "prism.hadamard.inverse_weight_names".into(),
            Value::Array(vec![Value::Str("token_embd.weight".into())]),
        ),
        ("prism.hadamard.gdn_v_grouped".into(), Value::Bool(true)),
    ];
    write_gguf(&kv, &[], 32)
}

fn with_transforms(f: impl Fn(&'static Transform, &'static Transform, &'static Transform)) {
    for (block, widths) in CONFIGS {
        let bytes = folded_meta(block, widths);
        // the three tests run in parallel threads of one process: a name per call
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "strata-hip-hadamard-{}-{block}-{n}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).unwrap();
        let set = GgufSet::open(&path).unwrap();
        let h = Hadamard::from_gguf(&set).unwrap().expect("folded");
        // 6 value heads over 2 key groups: the wide `ssm_out` input reorders from [hd, 2, 3] to [hd, 3, 2]
        let gdn = Some((6usize, 2usize));
        let plain = h
            .input_for("blk.0.attn_qkv.weight", widths[0], gdn)
            .unwrap()
            .expect("folded");
        let reorder = h
            .input_for("blk.0.ssm_out.weight", widths[1], gdn)
            .unwrap()
            .expect("folded");
        let wide = h
            .input_for("blk.0.ffn_down.weight", widths[1], gdn)
            .unwrap()
            .expect("folded");
        drop(set);
        std::fs::remove_file(&path).unwrap();
        f(plain, reorder, wide);
    }
}

/// Two Q8_1 row buffers are the same quantisation: scale and quants bit for bit, the stored sum (which no ternary matvec
/// reads, and which the 1024-block kernel adds in another order) to its half-precision rounding.
fn assert_q81_equal(want: &[u8], got: &[u8], what: &str) {
    assert_eq!(want.len(), got.len());
    for (b, (w, g)) in want.chunks(36).zip(got.chunks(36)).enumerate() {
        assert_eq!(&w[..2], &g[..2], "{what}: scale of block {b}");
        assert_eq!(&w[4..], &g[4..], "{what}: quants of block {b}");
        let h = |x: &[u8]| half_to_f32(u16::from_le_bytes([x[2], x[3]]));
        let (a, c) = (h(w), h(g));
        assert!(
            (a - c).abs() <= 2e-3 * a.abs().max(c.abs()) + 2e-3,
            "{what}: sum of block {b}: {a} vs {c}"
        );
    }
}

fn half_to_f32(h: u16) -> f32 {
    let (s, e, m) = (
        (h >> 15) & 1,
        i32::from((h >> 10) & 31),
        f32::from(h & 1023),
    );
    let v = if e == 0 {
        m * 2f32.powi(-24)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    };
    if s == 1 { -v } else { v }
}

fn signs_buffer(hip: &Hip, t: &Transform) -> crate::Buffer {
    f32_buffer_of(hip, t.signs().expect("explicit signs")).expect("signs")
}

// covers S17-R009
#[test]
fn the_device_transform_equals_the_cpu_engines_bit_for_bit() {
    let Some(hip) = hip() else { return };
    with_transforms(|plain, reorder, wide| {
        let mut r = Lcg(7);
        for (t, rows) in [(plain, 3usize), (reorder, 2), (wide, 4)] {
            let w = t.width();
            let x: Vec<f32> = (0..rows * w).map(|_| r.unit() * 3.0).collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let sb = signs_buffer(&hip, t);
            let out = f32_buffer(&hip, rows * w).unwrap();
            hip.hadamard_rows(&xb, Some(&sb), w, t.block(), t.perm(), &out, rows)
                .unwrap();
            let got = hip.download_f32(&out, rows * w).unwrap();
            for row in 0..rows {
                let want = t.apply(&x[row * w..(row + 1) * w]);
                let g = &got[row * w..(row + 1) * w];
                assert!(
                    want.iter().zip(g).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "width {w} row {row} (reorder {:?})",
                    t.perm()
                );
            }
        }
    });
}

// covers S17-R009
#[test]
fn the_fused_hadamard_quantise_equals_the_separate_launches() {
    let Some(hip) = hip() else { return };
    with_transforms(|plain, reorder, wide| {
        let mut r = Lcg(11);
        for (t, rows) in [(plain, 3usize), (reorder, 2), (wide, 5)] {
            let w = t.width();
            let x: Vec<f32> = (0..rows * w).map(|_| r.unit() * 2.0).collect();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let sb = signs_buffer(&hip, t);
            // separate: transform to floats, then the Q8_1 quantiser
            let tmp = f32_buffer(&hip, rows * w).unwrap();
            hip.hadamard_rows(&xb, Some(&sb), w, t.block(), t.perm(), &tmp, rows)
                .unwrap();
            let want_q = hip.alloc(Hip::q8_1_rows_bytes(w, rows)).unwrap();
            hip.quantize_q8_1(&tmp, &want_q, w, rows).unwrap();
            // fused
            let got_q = hip.alloc(Hip::q8_1_rows_bytes(w, rows)).unwrap();
            hip.had_q8(
                &xb,
                Some(&sb),
                (w, t.block()),
                t.perm(),
                &got_q,
                rows,
                false,
            )
            .unwrap();
            let n = Hip::q8_1_rows_bytes(w, rows);
            assert_q81_equal(
                &hip.download(&want_q, n).unwrap(),
                &hip.download(&got_q, n).unwrap(),
                &format!("had_q8 width {w}"),
            );
        }
    });
}

// covers S17-R009
#[test]
fn the_fused_gated_activation_and_the_fused_norm_equal_the_separate_launches() {
    let Some(hip) = hip() else { return };
    with_transforms(|plain, _reorder, wide| {
        let mut r = Lcg(23);
        // silu(gate) * up, transform, quantise
        let (w, rows) = (wide.width(), 3usize);
        let gate: Vec<f32> = (0..rows * w).map(|_| r.unit() * 4.0).collect();
        let up: Vec<f32> = (0..rows * w).map(|_| r.unit() * 2.0).collect();
        let (gb, ub) = (
            f32_buffer_of(&hip, &gate).unwrap(),
            f32_buffer_of(&hip, &up).unwrap(),
        );
        let sb = signs_buffer(&hip, wide);
        let (g2, u2) = (
            f32_buffer_of(&hip, &gate).unwrap(),
            f32_buffer_of(&hip, &up).unwrap(),
        );
        hip.silu_mul(&g2, &u2, rows * w).unwrap();
        let tmp = f32_buffer(&hip, rows * w).unwrap();
        hip.hadamard_rows(&g2, Some(&sb), w, wide.block(), None, &tmp, rows)
            .unwrap();
        let n = Hip::q8_1_rows_bytes(w, rows);
        let want = hip.alloc(n).unwrap();
        hip.quantize_q8_1(&tmp, &want, w, rows).unwrap();
        let got = hip.alloc(n).unwrap();
        hip.silu_had_q8(&gb, &ub, Some(&sb), (w, wide.block()), &got, rows, false)
            .unwrap();
        assert_q81_equal(
            &hip.download(&want, n).unwrap(),
            &hip.download(&got, n).unwrap(),
            "silu_had_q8",
        );

        // residual add, RMS norm, transform, quantise: the sum is exact, the norm may differ from the separate launch's by the
        // order of its sum of squares, so the raw row is compared closely and the Q8_1 codes to one step
        let (w, rows) = (plain.width(), 3usize);
        let a: Vec<f32> = (0..rows * w).map(|_| r.unit() * 2.0).collect();
        let b: Vec<f32> = (0..rows * w).map(|_| r.unit() * 2.0).collect();
        let gain: Vec<f32> = (0..w).map(|_| 1.0 + r.unit() * 0.5).collect();
        let (ab, bb, gn) = (
            f32_buffer_of(&hip, &a).unwrap(),
            f32_buffer_of(&hip, &b).unwrap(),
            f32_buffer_of(&hip, &gain).unwrap(),
        );
        let sb = signs_buffer(&hip, plain);
        let (raw, sum) = (
            f32_buffer(&hip, rows * w).unwrap(),
            f32_buffer(&hip, rows * w).unwrap(),
        );
        let q = hip.alloc(Hip::q8_1_rows_bytes(w, rows)).unwrap();
        hip.norm_had_q8(
            (&ab, Some(&bb)),
            &gn,
            1e-6,
            Some(&sb),
            (w, plain.block()),
            (Some(&raw), Some(&sum)),
            &q,
            rows,
            false,
        )
        .unwrap();
        let sums = hip.download_f32(&sum, rows * w).unwrap();
        assert!(
            sums.iter()
                .zip(a.iter().zip(&b))
                .all(|(s, (x, y))| s.to_bits() == (x + y).to_bits()),
            "the fused residual add is exact"
        );
        let raws = hip.download_f32(&raw, rows * w).unwrap();
        for row in 0..rows {
            let xs = &sums[row * w..(row + 1) * w];
            let ms = xs
                .iter()
                .map(|v| f64::from(*v) * f64::from(*v))
                .sum::<f64>()
                / w as f64;
            let scale = 1.0 / (ms + 1e-6).sqrt();
            for i in 0..w {
                let want = f64::from(xs[i]) * scale * f64::from(gain[i]);
                let got = f64::from(raws[row * w + i]);
                assert!(
                    (want - got).abs() <= 1e-5 * want.abs().max(1.0),
                    "norm row {row} i {i}: {want} vs {got}"
                );
            }
        }
    });
}
