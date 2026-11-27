//! Hand-run probe of the 2-bit matvec kernels (ADR 0047): GPU time and effective weight bandwidth of `matvec_pq2x` (one row) and
//! `matvec_pq2x_q8_r<N>` (N rows) on the 27B model's FFN shape, weights larger than the last-level cache.
//! `cargo test -p strata-vulkan --release --test matvec_rows_bench -- --ignored --nocapture --test-threads=1`.
#![allow(missing_docs)]

use strata_vulkan::{Vulkan, shader};

#[test]
#[ignore = "needs a Vulkan device; hand-run"]
fn the_few_row_matvec_scales_with_the_rows() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let (n, k) = (69632u32, 5120u32); // 100 MB of weights: past the infinity cache
    // STRATA_BENCH_KERNEL: pq2x (default, 36-byte blocks) | ptq1 (the native 28-byte blocks)
    let ptq1 = std::env::var("STRATA_BENCH_KERNEL").is_ok_and(|v| v == "ptq1");
    let (stem, blk) = if ptq1 {
        ("matvec_ptq1_q8_r", 28)
    } else {
        ("matvec_pq2x_q8_r", 36)
    };
    let wbytes = u64::from(n) * u64::from(k) / 128 * blk;
    let w = vk.buffer(wbytes).expect("W");
    let xq = vk.buffer(8 * u64::from(k)).expect("xq");
    let meta = vk.buffer(8 * 8 * u64::from(k) / 32).expect("meta");
    let y = vk.buffer(4 * 8 * u64::from(n)).expect("y");
    let mut base = 0.0;
    for rows in 1u32..=8 {
        let name = format!("{stem}{rows}");
        let push: Vec<u8> = [n, k].iter().flat_map(|v| v.to_le_bytes()).collect();
        let Some(spv) = shader(&name) else {
            eprintln!("SKIP: no {name}");
            return;
        };
        let pipe = vk.pipeline(spv, 4, 8, Some(32)).expect("pipeline");
        let groups = if ptq1 { [n / 32, 1, 1] } else { [n / 8, 1, 1] };
        let _ = vk
            .time_dispatches(
                &pipe,
                &[&w, &xq, &meta, &y],
                &push,
                groups,
                2,
                Some(0x3F80_0000),
            )
            .expect("warm");
        let iters = 20;
        let ns = vk
            .time_dispatches(&pipe, &[&w, &xq, &meta, &y], &push, groups, iters, None)
            .expect("time");
        let us = ns / f64::from(iters) / 1e3;
        if rows == 1 {
            base = us;
        }
        eprintln!(
            "{rows} rows: {us:7.1} us = {:.2}x one row, weights {:.0} GB/s",
            us / base,
            wbytes as f64 / (us * 1e-6) / 1e9
        );
    }
}
