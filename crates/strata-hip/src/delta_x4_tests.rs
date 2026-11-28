//! The four-lane delta rule (`k_gdn_delta_rows_x4`, the prompt path of the dense Bonsai model) against the one-lane-per-column kernel
//! (the CPU engine's summation order) within float tolerance, and its own output and state against a recorded hash: a change to how the
//! kernel loads or schedules (not to its arithmetic) must leave every bit as it was.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use crate::{Hip, f32_buffer, f32_buffer_of};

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

/// FNV-1a over the bit patterns.
fn hash(xs: &[f32]) -> u64 {
    xs.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
        (h ^ u64::from(x.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The hash of the x4 kernel's output and final state on the fixed input below, recorded with the kernel before its loads were
/// software-pipelined.
const GOLDEN: (u64, u64) = (0x35a5_718a_83ed_9aab, 0x9979_ef92_e441_1836);

// covers S11-R013
#[test]
fn the_four_lane_delta_rule_matches_the_one_lane_kernel_and_its_recorded_bits() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let (n_v, n_k, rows) = (6usize, 3usize, 41usize);
    let hd = 128usize;
    let stride = (2 * n_k + n_v) * hd;
    let (q_off, k_off, v_off) = (0, n_k * hd, 2 * n_k * hd);
    let mut r = Lcg(0x5eed);
    let conv: Vec<f32> = (0..rows * stride).map(|_| r.unit()).collect();
    let g: Vec<f32> = (0..rows * n_v).map(|_| -0.2 * (1.0 + r.unit())).collect();
    let beta: Vec<f32> = (0..rows * n_v).map(|_| 0.5 + 0.4 * r.unit()).collect();
    let state0: Vec<f32> = (0..n_v * hd * hd).map(|_| 0.1 * r.unit()).collect();
    let cb = f32_buffer_of(&hip, &conv).expect("conv");
    let gb = f32_buffer_of(&hip, &g).expect("g");
    let bb = f32_buffer_of(&hip, &beta).expect("beta");
    let n_out = rows * n_v * hd;
    let (s1, o1) = (
        f32_buffer_of(&hip, &state0).expect("s1"),
        f32_buffer(&hip, n_out).expect("o1"),
    );
    let (s4, o4) = (
        f32_buffer_of(&hip, &state0).expect("s4"),
        f32_buffer(&hip, n_out).expect("o4"),
    );
    hip.gdn_delta_rows(
        &s1,
        &cb,
        (q_off, k_off, v_off),
        stride,
        &gb,
        &bb,
        &o1,
        n_v,
        n_k,
        hd,
        rows,
    )
    .expect("regs");
    hip.gdn_delta_rows_x4(
        (&s4, &cb),
        (q_off, k_off, v_off),
        stride,
        (&gb, &bb, &o4),
        (n_v, n_k),
        rows,
        None,
    )
    .expect("x4");
    hip.sync().expect("sync");
    let (a, b) = (
        hip.download_f32(&o1, n_out).unwrap(),
        hip.download_f32(&o4, n_out).unwrap(),
    );
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    let worst = a
        .iter()
        .zip(&b)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs() / scale));
    let (sa, sb) = (
        hip.download_f32(&s1, state0.len()).unwrap(),
        hip.download_f32(&s4, state0.len()).unwrap(),
    );
    let sscale = sa.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    let sworst = sa
        .iter()
        .zip(&sb)
        .fold(0f32, |m, (x, y)| m.max((x - y).abs() / sscale));
    assert!(
        worst < 1e-4,
        "output differs from the one-lane kernel by {worst:e}"
    );
    assert!(
        sworst < 1e-4,
        "state differs from the one-lane kernel by {sworst:e}"
    );
    let (ho, hs) = (hash(&b), hash(&sb));
    assert_eq!(
        (ho, hs),
        GOLDEN,
        "the x4 kernel's bits changed (now {ho:#x}, {hs:#x})"
    );
}

/// The hashes of `gdn_norm_gate_rows` on the fixed input of the test below, per (head width, gate): recorded with the kernel that
/// reduced in shared memory (the CPU engine's order); the wave-per-head kernel must give the same bits.
const NORM_GATE_GOLDEN: [(usize, bool, u64); 4] = [
    (128, false, 0x3dce_79f6_1e2d_d496),
    (128, true, 0x90fc_98fe_7446_6490),
    (96, false, 0xa34d_1fbb_36de_171b),
    (96, true, 0x8d56_44bf_b2ba_1f93),
];

// covers S11-R013
#[test]
fn the_gated_head_norm_rows_keep_their_recorded_bits() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let (n_v, rows) = (5usize, 37usize);
    for (hd, sigmoid, want) in NORM_GATE_GOLDEN {
        let mut r = Lcg(0x6a7e + hd as u32);
        let n = rows * n_v * hd;
        let o: Vec<f32> = (0..n).map(|_| 3.0 * r.unit()).collect();
        let z: Vec<f32> = (0..n).map(|_| 4.0 * r.unit()).collect();
        let norm: Vec<f32> = (0..hd).map(|_| 1.0 + 0.5 * r.unit()).collect();
        let (ob, zb, nb) = (
            f32_buffer_of(&hip, &o).expect("o"),
            f32_buffer_of(&hip, &z).expect("z"),
            f32_buffer_of(&hip, &norm).expect("norm"),
        );
        let out = f32_buffer(&hip, n).expect("out");
        hip.gdn_norm_gate_rows(&ob, &zb, &nb, 1e-6, n_v, hd, sigmoid, &out, rows)
            .expect("norm gate");
        hip.sync().expect("sync");
        let got = hip.download_f32(&out, n).unwrap();
        // a plain f64 check of the maths (the kernel's order is the CPU's: this only guards against a wrong formula)
        for (row, head) in [(0usize, 0usize), (rows - 1, n_v - 1)] {
            let base = (row * n_v + head) * hd;
            let ss: f64 = o[base..base + hd]
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum();
            let s = 1.0 / (ss / hd as f64 + 1e-6).sqrt();
            for i in 0..hd {
                let zz = f64::from(z[(row * n_v) * hd + head * hd + i]);
                let gate = if sigmoid {
                    1.0 / (1.0 + (-zz).exp())
                } else {
                    zz / (1.0 + (-zz).exp())
                };
                let w = f64::from(o[base + i]) * s * f64::from(norm[i]) * gate;
                assert!(
                    (f64::from(got[base + i]) - w).abs() < 1e-4 * (1.0 + w.abs()),
                    "hd {hd} row {row} head {head} i {i}"
                );
            }
        }
        let h = hash(&got);
        assert_eq!(
            h, want,
            "hd {hd} sigmoid {sigmoid}: the kernel's bits changed (now {h:#x})"
        );
    }
}

/// Unit-norm k and q rows per head (what the model feeds), so the recurrence is stable and a float-order difference stays a float-order
/// difference.
fn unit_rows(r: &mut Lcg, rows: usize, heads: usize, hd: usize) -> Vec<Vec<f32>> {
    (0..rows * heads)
        .map(|_| {
            let v: Vec<f32> = (0..hd).map(|_| r.unit()).collect();
            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / n).collect()
        })
        .collect()
}

// covers S11-R013
#[test]
fn the_chunked_delta_rule_matches_the_sequential_one_over_partial_and_whole_chunks() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let (n_v, n_k, hd) = (6usize, 3usize, 128usize);
    let stride = (2 * n_k + n_v) * hd;
    let (q_off, k_off, v_off) = (0, n_k * hd, 2 * n_k * hd);
    // 5 and 15 (one partial chunk), 16 (one whole), 17, 31, 32, 33, 41, 100 (several, the last partial), 256 (a prompt piece)
    for rows in [5usize, 15, 16, 17, 31, 32, 33, 41, 100, 256] {
        let mut r = Lcg(0xc4a7 + rows as u32);
        let qs = unit_rows(&mut r, rows, n_k, hd);
        let ks = unit_rows(&mut r, rows, n_k, hd);
        let mut conv = vec![0f32; rows * stride];
        for t in 0..rows {
            for h in 0..n_k {
                conv[t * stride + q_off + h * hd..][..hd].copy_from_slice(&qs[t * n_k + h]);
                conv[t * stride + k_off + h * hd..][..hd].copy_from_slice(&ks[t * n_k + h]);
            }
            for i in 0..n_v * hd {
                conv[t * stride + v_off + i] = r.unit();
            }
        }
        let g: Vec<f32> = (0..rows * n_v).map(|_| -0.15 * (1.0 + r.unit())).collect();
        let beta: Vec<f32> = (0..rows * n_v).map(|_| 0.5 + 0.4 * r.unit()).collect();
        let state0: Vec<f32> = (0..n_v * hd * hd).map(|_| 0.05 * r.unit()).collect();
        let cb = f32_buffer_of(&hip, &conv).expect("conv");
        let gb = f32_buffer_of(&hip, &g).expect("g");
        let bb = f32_buffer_of(&hip, &beta).expect("beta");
        let n_out = rows * n_v * hd;
        let (s1, o1) = (
            f32_buffer_of(&hip, &state0).expect("s1"),
            f32_buffer(&hip, n_out).expect("o1"),
        );
        let (s2, o2) = (
            f32_buffer_of(&hip, &state0).expect("s2"),
            f32_buffer(&hip, n_out).expect("o2"),
        );
        hip.gdn_delta_rows(
            &s1,
            &cb,
            (q_off, k_off, v_off),
            stride,
            &gb,
            &bb,
            &o1,
            n_v,
            n_k,
            hd,
            rows,
        )
        .expect("sequential");
        hip.gdn_delta_rows_chunk(
            (&s2, &cb),
            (q_off, k_off, v_off),
            stride,
            (&gb, &bb, &o2),
            (n_v, n_k),
            rows,
        )
        .expect("chunked");
        hip.sync().expect("sync");
        let rel = |a: &[f32], b: &[f32]| {
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
            a.iter()
                .zip(b)
                .fold(0f32, |m, (x, y)| m.max((x - y).abs() / scale))
        };
        let (oa, ob) = (
            hip.download_f32(&o1, n_out).unwrap(),
            hip.download_f32(&o2, n_out).unwrap(),
        );
        let (sa, sb) = (
            hip.download_f32(&s1, state0.len()).unwrap(),
            hip.download_f32(&s2, state0.len()).unwrap(),
        );
        assert!(
            ob.iter().all(|v| v.is_finite()),
            "rows {rows}: non-finite output"
        );
        let (wo, ws) = (rel(&oa, &ob), rel(&sa, &sb));
        assert!(wo < 2e-3, "rows {rows}: output differs by {wo:e}");
        assert!(ws < 2e-3, "rows {rows}: state differs by {ws:e}");
    }
}
