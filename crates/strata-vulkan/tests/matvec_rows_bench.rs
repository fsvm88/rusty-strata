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

/// How much of the weight read the last-level cache serves: the same one-row matvec repeated over weights of growing size. A matrix that
/// fits the infinity cache reads far faster than DRAM when it is warm, which is what a prefetch ahead of the matvec could exploit.
#[test]
#[ignore = "needs a Vulkan device; hand-run"]
fn the_repeated_matvec_shows_the_last_level_cache() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let k = 5120u32;
    let Some(spv) = shader("matvec_pq2x_q8_r1") else {
        return;
    };
    let pipe = vk.pipeline(spv, 4, 8, Some(32)).expect("pipeline");
    for n in [2176u32, 4352, 8704, 17408, 26112, 34816, 52224, 69632] {
        let wbytes = u64::from(n) * u64::from(k) / 128 * 36;
        let w = vk.buffer(wbytes).expect("W");
        let xq = vk.buffer(8 * u64::from(k)).expect("xq");
        let meta = vk.buffer(8 * 8 * u64::from(k) / 32).expect("meta");
        let y = vk.buffer(4 * 8 * u64::from(n)).expect("y");
        let push: Vec<u8> = [n, k].iter().flat_map(|v| v.to_le_bytes()).collect();
        let groups = [n / 8, 1, 1];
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
        let iters = 50;
        let ns = vk
            .time_dispatches(&pipe, &[&w, &xq, &meta, &y], &push, groups, iters, None)
            .expect("time");
        let us = ns / f64::from(iters) / 1e3;
        eprintln!(
            "{:6.1} MB: {us:7.1} us, {:.0} GB/s",
            wbytes as f64 / 1e6,
            wbytes as f64 / (us * 1e-6) / 1e9
        );
    }
}

/// The one-row matvec at the layer shapes of the 27B model with cold weights (twelve distinct matrices per shape, so each read comes from
/// DRAM), recorded back to back with a barrier between dispatches and without: what a layer's matvecs reach and what the barrier drain costs.
#[test]
#[ignore = "needs a Vulkan device; hand-run"]
fn the_matvec_at_layer_sizes_with_cold_weights() {
    use std::time::Instant;
    use strata_vulkan::Bind;
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let Some(spv) = shader("matvec_pq2x_q8_r1") else {
        return;
    };
    let pipe = vk.pipeline(spv, 4, 8, Some(32)).expect("pipeline");
    let k = 5120u32;
    let xq = vk.buffer(8 * u64::from(k)).expect("xq");
    let meta = vk.buffer(8 * 8 * u64::from(k) / 32).expect("meta");
    for n in [1024u32, 4096, 6144, 10240, 17408, 34816] {
        let wbytes = u64::from(n) * u64::from(k) / 128 * 36;
        let mats: Vec<_> = (0..12).map(|_| vk.buffer(wbytes).expect("W")).collect();
        let y = vk.buffer(4 * 8 * u64::from(n)).expect("y");
        let push: Vec<u8> = [n, k].iter().flat_map(|v| v.to_le_bytes()).collect();
        for barrier in [true, false] {
            let mut rec = vk.record().expect("rec");
            let reps = 40;
            for _ in 0..reps {
                for w in &mats {
                    vk.dispatch(
                        &mut rec,
                        &pipe,
                        &[
                            Bind::all(w),
                            Bind::all(&xq),
                            Bind::all(&meta),
                            Bind::all(&y),
                        ],
                        &push,
                        [n / 8, 1, 1],
                    )
                    .expect("dispatch");
                    if barrier {
                        vk.barrier(&mut rec);
                    }
                }
            }
            vk.finish(&rec).expect("finish");
            vk.submit(&rec).expect("warm");
            let t = Instant::now();
            vk.submit(&rec).expect("submit");
            let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(reps * 12);
            eprintln!(
                "{:5.1} MB {}: {us:7.1} us, {:.0} GB/s",
                wbytes as f64 / 1e6,
                if barrier { "barrier   " } else { "no barrier" },
                wbytes as f64 / (us * 1e-6) / 1e9
            );
            vk.free_recorder(rec);
        }
    }
}

/// GPU time of a Q4_K prompt product of `rows` activation rows: `kquant_matvec_t` (each row reads and decodes the weights)
/// against the tiled kernels of 8 and 16 rows (S19-R194), at the k, q and gate/up shape of a 4B-class model and at the
/// width of a routed expert. The buffers hold a fill pattern: times only, no values are checked.
#[test]
#[ignore = "needs a Vulkan device; hand-run"]
fn the_tiled_kquant_product_against_the_per_row_one() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let pipe = |name: &str| {
        let spv = shader(name).unwrap_or_else(|| panic!("{name} missing"));
        vk.pipeline(spv, 5, 16, None).expect("pipeline")
    };
    let kernels = [
        ("kquant_matvec_t", 1u32, pipe("kquant_matvec_t")),
        ("kquant_matvec_tiled", 8, pipe("kquant_matvec_tiled")),
        ("kquant_matvec_tiled16", 16, pipe("kquant_matvec_tiled16")),
    ];
    for (n, k) in [
        (2560u32, 2560u32),
        (10240, 2560),
        (2560, 10240),
        (768, 2048),
    ] {
        let wbytes = u64::from(n) * u64::from(k / 256) * 144 + 16;
        let w = vk.buffer(wbytes).expect("W");
        let qa = vk.buffer(256 * u64::from(k / 256) * 128).expect("qa");
        let da = vk.buffer(4 * u64::from(k / 256) * 128).expect("da");
        let y = vk.buffer(4 * u64::from(n) * 128).expect("y");
        let kv = vk.buffer(4096).expect("kvt");
        for rows in [1u32, 2, 4, 8, 16, 64, 128] {
            for (name, tile, p) in &kernels {
                let push: Vec<u8> = [n, k, 0, rows]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let groups = [n.div_ceil(8), rows.div_ceil(*tile), 1];
                let bufs = [&w, &qa, &da, &y, &kv];
                let _ = vk
                    .time_dispatches(p, &bufs, &push, groups, 2, Some(0x3F80_0000))
                    .expect("warm");
                let iters = 10;
                let ns = vk
                    .time_dispatches(p, &bufs, &push, groups, iters, None)
                    .expect("time");
                eprintln!(
                    "{n}x{k} rows {rows:3} {name:22}: {:9.1} us",
                    ns / f64::from(iters) / 1e3
                );
            }
        }
    }
}
