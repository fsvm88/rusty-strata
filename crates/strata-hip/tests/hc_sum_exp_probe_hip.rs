//! Hand-run probe (ignored): what the exact sigmoid costs the hyper-connection stream sum (`k_hc_sum`) at Qwen4-35B-A3B's
//! prompt-chunk shape. The same launch runs twice: once with gate values in the range where the glibc `expf` port works in
//! double precision, once with gate values of magnitude 100 (its float fallback branch), same memory traffic. The
//! difference is the double-precision arithmetic's share of the launch.
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;
use strata_hip::{f32_buffer, f32_buffer_of};

#[test]
#[ignore = "hand-run timing"]
fn probe_hc_sum_exp_cost() {
    let Some(hip) = hip_or_skip() else { return };
    let rows: usize = std::env::var("PROBE_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let (e, h) = (2048usize, 4usize);
    let n = rows * h * e;
    let xn = f32_buffer_of(
        &hip,
        &(0..n)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    // spread values in (-6, 6) with every mantissa bit in play (a cycle of a few round values would put an exact 0, whose
    // e^0 = 1 is a boundary case, in every wave)
    let mut seed = 0x9e37_79b9u32;
    let small = f32_buffer_of(
        &hip,
        &(0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 8) as f32 / (1u32 << 24) as f32) * 12.0 - 6.0
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let big = f32_buffer_of(
        &hip,
        &(0..n)
            .map(|i| if i % 2 == 0 { 100.0 } else { -100.0 })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let out = f32_buffer(&hip, rows * e).unwrap();
    let time = |gate: &strata_hip::Buffer| {
        // a second of launches first, so the clocks have ramped
        let warm = std::time::Instant::now();
        while warm.elapsed().as_secs_f64() < 1.0 {
            hip.hc_sum_rows(&xn, gate, e, h, &out, rows).unwrap();
            hip.sync().unwrap();
        }
        let t = std::time::Instant::now();
        for _ in 0..20 {
            hip.hc_sum_rows(&xn, gate, e, h, &out, rows).unwrap();
        }
        hip.sync().unwrap();
        t.elapsed().as_secs_f64() / 20.0 * 1e3
    };
    let (a, b) = (time(&small), time(&big));
    let mb = (2 * n + rows * e) as f64 * 4.0 / 1e6;
    eprintln!(
        "k_hc_sum {rows} rows: libm range {a:.3} ms ({:.0} GB/s), float branch {b:.3} ms ({:.0} GB/s), {mb:.0} MB a launch",
        mb / a,
        mb / b
    );
}
