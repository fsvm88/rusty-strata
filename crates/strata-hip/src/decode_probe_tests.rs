//! Timing probes for small one-token decode kernels at Qwen4-35B-A3B's shapes (hidden 2,048, four hyper-connection streams).
//! Hand-run (`--ignored --nocapture`, one at a time on an idle card); each prints the time a launch and a fold of the outputs, so a
//! change to how a kernel schedules its work (not its arithmetic) can be checked for the same bits as well as for speed.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use crate::{Hip, f32_buffer, f32_buffer_of};

fn rand_floats(seed: u32, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn fold(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Runs `launch` for a second (clocks up), then times `reps` launches; returns microseconds a launch.
fn time_us(hip: &Hip, reps: u32, launch: &dyn Fn()) -> f64 {
    let warm = std::time::Instant::now();
    while warm.elapsed().as_secs_f64() < 1.0 {
        launch();
        hip.sync().expect("sync");
    }
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        launch();
    }
    hip.sync().expect("sync");
    t0.elapsed().as_secs_f64() * 1e6 / f64::from(reps)
}

#[test]
#[ignore = "timing probe, run by hand"]
fn probe_hc_combine_norm_q81_time() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let (e, h) = (2048usize, 4usize);
    let res0 = rand_floats(31, h * e, 3.0);
    let res = f32_buffer_of(&hip, &res0).expect("res");
    let blk = f32_buffer_of(&hip, &rand_floats(32, e, 2.0)).expect("block");
    let inj = f32_buffer_of(&hip, &rand_floats(33, h, 4.0)).expect("inject");
    let norm = f32_buffer_of(&hip, &rand_floats(34, h * e, 1.5)).expect("norm");
    let xn = f32_buffer(&hip, h * e).expect("xn");
    let q = hip.alloc(Hip::q8_1_rows_bytes(h * e, 1)).expect("q81");
    let run = |r: &crate::Buffer| {
        hip.hc_combine_norm_q81_rows((r, &blk, &inj, &norm), (e, h, 1e-6), (&xn, &q), 1)
            .expect("launch");
    };
    let us = time_us(&hip, 2000, &|| run(&res));
    // the bits of one launch from the fixed residual (the timed launches kept adding to it)
    let r0 = f32_buffer_of(&hip, &res0).expect("res0");
    run(&r0);
    hip.sync().expect("sync");
    let f = fold(&hip.download(&xn, h * e * 4).expect("xn"))
        ^ fold(&hip.download(&q, Hip::q8_1_rows_bytes(h * e, 1)).expect("q")).rotate_left(1)
        ^ fold(&hip.download(&r0, h * e * 4).expect("res")).rotate_left(2);
    eprintln!("hc combine+norm+q81, {h} x {e}: {us:.2} us a launch; fold {f:016x}");
}
