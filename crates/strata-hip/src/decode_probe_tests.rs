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

/// Random bytes for `n` weight bytes (the kernels' arithmetic is the same whatever the values, and every launch is compared by
/// its output bits).
fn rand_bytes(seed: u32, n: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(7);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 24) as u8
        })
        .collect()
}

/// The routed expert matvecs of one decode token at Qwen4-35B-A3B's shape: eight experts read through the expert table
/// (ADR 0021 stage 1, the production layout), the Q5_K gate/up pair (2,048 -> 512) and the Q6_K down (512 -> 2,048).
#[test]
#[ignore = "timing probe, run by hand"]
fn probe_routed_expert_matvecs_time() {
    use crate::RowSel;
    use strata_gguf::GgmlType;
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let (e, f, used) = (2048usize, 512usize, 8usize);
    let table_of = |w: &crate::Buffer, per: usize| {
        // the slots out of order, as the cache places them
        let order = [5usize, 2, 7, 0, 3, 6, 1, 4];
        let addrs: Vec<u8> = order
            .iter()
            .flat_map(|&k| (w.ptr as u64 + (k * per) as u64).to_le_bytes())
            .collect();
        hip.buffer(&addrs).expect("table")
    };
    let ids_host: Vec<u8> = (0..used as i32).flat_map(|v| v.to_le_bytes()).collect();
    let ids = hip.buffer(&ids_host).expect("ids");

    // gate/up: one broadcast Q8_K row
    let per_gu = f * (e / 256) * GgmlType::Q5K.block_bytes();
    let (wg, wu) = (
        hip.buffer(&rand_bytes(51, per_gu * used)).expect("gate"),
        hip.buffer(&rand_bytes(52, per_gu * used)).expect("up"),
    );
    let (tg, tu) = (table_of(&wg, per_gu), table_of(&wu, per_gu));
    let x = f32_buffer_of(&hip, &rand_floats(53, e, 2.0)).expect("x");
    let (xd, xq) = (
        hip.alloc(e / 256 * 4).expect("xd"),
        hip.alloc(e).expect("xq"),
    );
    hip.quantize_q8_k(&x, &xd, &xq, e).expect("q8k");
    let (yg, yu) = (
        f32_buffer(&hip, used * f).expect("yg"),
        f32_buffer(&hip, used * f).expect("yu"),
    );
    // SAFETY: `ids` holds `used` host-built ids `0..used` and both tables point into the live `wg`/`wu` expert rows.
    let sg = unsafe {
        RowSel::rows(used, 0, 0, f)
            .with_experts(&ids, 0, 1, per_gu)
            .with_table(&tg)
    };
    // SAFETY: as above, for the up matrix's live table.
    let su = unsafe {
        RowSel::rows(used, 0, 0, f)
            .with_experts(&ids, 0, 1, per_gu)
            .with_table(&tu)
    };
    let gu = || {
        // SAFETY: `sg`/`su` satisfy the selection contracts for these matrices and the activation/output buffers.
        unsafe {
            hip.matvec_q8k_pair_rows(
                GgmlType::Q5K,
                (&wg, &wu),
                (&xd, &xq),
                (&yg, &yu),
                e,
                f,
                (&sg, &su),
            )
            .expect("pair");
        }
    };
    let us_gu = time_us(&hip, 2000, &gu);
    let f_gu = fold(&hip.download(&yg, used * f * 4).expect("yg"))
        ^ fold(&hip.download(&yu, used * f * 4).expect("yu")).rotate_left(1);

    // down: one Q8_K row per expert
    let per_d = e * (f / 256) * GgmlType::Q6K.block_bytes();
    let wd = hip.buffer(&rand_bytes(54, per_d * used)).expect("down");
    let td = table_of(&wd, per_d);
    let xa = f32_buffer_of(&hip, &rand_floats(55, used * f, 2.0)).expect("act");
    let (ad, aq) = (
        hip.alloc(used * f / 256 * 4).expect("ad"),
        hip.alloc(used * f).expect("aq"),
    );
    hip.quantize_q8_k(&xa, &ad, &aq, used * f)
        .expect("q8k rows");
    let yd = f32_buffer(&hip, used * e).expect("yd");
    // SAFETY: `ids` holds `used` host-built ids `0..used` and `td` points into the live `wd` expert rows.
    let sd = unsafe {
        RowSel::rows(used, f, f / 256, e)
            .with_experts(&ids, 0, 1, per_d)
            .with_table(&td)
    };
    let down = || {
        // SAFETY: `sd` satisfies its selection contract for `wd` and the activation/output buffers hold `used` rows.
        unsafe {
            hip.matvec_rows(
                GgmlType::Q6K,
                &wd,
                0,
                crate::RowsAct::Q8K(&ad, &aq),
                &yd,
                f,
                e,
                &sd,
            )
            .expect("down");
        }
    };
    let us_d = time_us(&hip, 2000, &down);
    let f_d = fold(&hip.download(&yd, used * e * 4).expect("yd"));
    let gb = |bytes: usize, us: f64| bytes as f64 / us / 1e3;
    eprintln!(
        "routed gate/up Q5_K {used} x 2 x {f}x{e}: {us_gu:.2} us ({:.0} GB/s), fold {f_gu:016x}; down Q6_K {used} x {e}x{f}: \
         {us_d:.2} us ({:.0} GB/s), fold {f_d:016x}",
        gb(2 * per_gu * used, us_gu),
        gb(per_d * used, us_d)
    );
}

/// The QSA indexer's BF16 query projection of one decode token (2,048 -> 512, the fast BF16 path).
#[test]
#[ignore = "timing probe, run by hand"]
fn probe_bf16_indexer_projection_time() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    // the indexer's query and key projections, then the PLE value and key projections (also 2,048 inputs)
    for n_out in [512usize, 128, 2048, 8192] {
        bf16_projection(&hip, 2048, n_out);
    }
}

fn bf16_projection(hip: &Hip, n_in: usize, n_out: usize) {
    use strata_gguf::GgmlType;
    let w: Vec<u8> = rand_floats(61, n_in * n_out, 0.2)
        .iter()
        .flat_map(|v| strata_gguf::f32_to_bf16(*v).to_le_bytes())
        .collect();
    let wb = hip.buffer(&w).expect("w");
    let x = f32_buffer_of(hip, &rand_floats(62, n_in, 3.0)).expect("x");
    let y = f32_buffer(hip, n_out).expect("y");
    let run = || {
        hip.matvec_half_fast_rows(GgmlType::Bf16, &wb, &x, &y, n_in, n_out, 1)
            .expect("launch");
    };
    let us = time_us(hip, 2000, &run);
    let f = fold(&hip.download(&y, n_out * 4).expect("y"));
    eprintln!("bf16 {n_in} -> {n_out}: {us:.2} us a launch; fold {f:016x}");
}

/// [`probe_routed_expert_matvecs_time`] with cold weights, as decode reads them: 96 experts per matrix (gate and up 138 MB,
/// down 83 MB, more than the card's 64 MB last-level cache) and each launch a different set of eight through its own expert
/// table, so a launch finds none of its weights cached by the previous ones. The fold is of one launch on set 0.
#[test]
#[ignore = "timing probe, run by hand"]
fn probe_routed_expert_matvecs_cold_time() {
    use crate::RowSel;
    use std::cell::Cell;
    use strata_gguf::GgmlType;
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let (e, f, used, sets) = (2048usize, 512usize, 8usize, 12usize);
    let tables_of = |w: &crate::Buffer, per: usize| -> Vec<crate::Buffer> {
        let order = [5usize, 2, 7, 0, 3, 6, 1, 4];
        (0..sets)
            .map(|set| {
                let addrs: Vec<u8> = order
                    .iter()
                    .flat_map(|&k| (w.ptr as u64 + ((set * used + k) * per) as u64).to_le_bytes())
                    .collect();
                hip.buffer(&addrs).expect("table")
            })
            .collect()
    };
    let ids_host: Vec<u8> = (0..used as i32).flat_map(|v| v.to_le_bytes()).collect();
    let ids = hip.buffer(&ids_host).expect("ids");
    let n_exp = sets * used;

    let per_gu = f * (e / 256) * GgmlType::Q5K.block_bytes();
    let (wg, wu) = (
        hip.buffer(&rand_bytes(51, per_gu * n_exp)).expect("gate"),
        hip.buffer(&rand_bytes(52, per_gu * n_exp)).expect("up"),
    );
    let (tg, tu) = (tables_of(&wg, per_gu), tables_of(&wu, per_gu));
    let x = f32_buffer_of(&hip, &rand_floats(53, e, 2.0)).expect("x");
    let (xd, xq) = (
        hip.alloc(e / 256 * 4).expect("xd"),
        hip.alloc(e).expect("xq"),
    );
    hip.quantize_q8_k(&x, &xd, &xq, e).expect("q8k");
    let (yg, yu) = (
        f32_buffer(&hip, used * f).expect("yg"),
        f32_buffer(&hip, used * f).expect("yu"),
    );
    let sel_gu: Vec<(RowSel, RowSel)> = (0..sets)
        .map(|k| {
            // SAFETY: `ids` holds host-built ids `0..used`; the `sets` tables all point into the live `wg`/`wu`
            // expert rows.
            unsafe {
                (
                    RowSel::rows(used, 0, 0, f)
                        .with_experts(&ids, 0, 1, per_gu)
                        .with_table(&tg[k]),
                    RowSel::rows(used, 0, 0, f)
                        .with_experts(&ids, 0, 1, per_gu)
                        .with_table(&tu[k]),
                )
            }
        })
        .collect();
    let at = Cell::new(0usize);
    let gu_set = |k: usize| {
        // SAFETY: `sel_gu[k]` satisfies both selection contracts for `wg`/`wu` and the buffers hold `used` rows.
        unsafe {
            hip.matvec_q8k_pair_rows(
                GgmlType::Q5K,
                (&wg, &wu),
                (&xd, &xq),
                (&yg, &yu),
                e,
                f,
                (&sel_gu[k].0, &sel_gu[k].1),
            )
            .expect("pair");
        }
    };
    let gu = || {
        let k = at.get();
        at.set((k + 1) % sets);
        gu_set(k);
    };
    let us_gu = time_us(&hip, 2400, &gu);
    gu_set(0);
    hip.sync().expect("sync");
    let f_gu = fold(&hip.download(&yg, used * f * 4).expect("yg"))
        ^ fold(&hip.download(&yu, used * f * 4).expect("yu")).rotate_left(1);

    let per_d = e * (f / 256) * GgmlType::Q6K.block_bytes();
    let wd = hip.buffer(&rand_bytes(54, per_d * n_exp)).expect("down");
    let td = tables_of(&wd, per_d);
    let xa = f32_buffer_of(&hip, &rand_floats(55, used * f, 2.0)).expect("act");
    let (ad, aq) = (
        hip.alloc(used * f / 256 * 4).expect("ad"),
        hip.alloc(used * f).expect("aq"),
    );
    hip.quantize_q8_k(&xa, &ad, &aq, used * f)
        .expect("q8k rows");
    let yd = f32_buffer(&hip, used * e).expect("yd");
    let sel_d: Vec<RowSel> = (0..sets)
        .map(|k| {
            // SAFETY: `ids` holds host-built ids `0..used`; each table points into the live `wd` expert rows.
            unsafe {
                RowSel::rows(used, f, f / 256, e)
                    .with_experts(&ids, 0, 1, per_d)
                    .with_table(&td[k])
            }
        })
        .collect();
    let down_set = |k: usize| {
        // SAFETY: `sel_d[k]` satisfies its selection contract for `wd` and the activation/output buffers hold `used` rows.
        unsafe {
            hip.matvec_rows(
                GgmlType::Q6K,
                &wd,
                0,
                crate::RowsAct::Q8K(&ad, &aq),
                &yd,
                f,
                e,
                &sel_d[k],
            )
            .expect("down");
        }
    };
    let down = || {
        let k = at.get();
        at.set((k + 1) % sets);
        down_set(k);
    };
    let us_d = time_us(&hip, 2400, &down);
    down_set(0);
    hip.sync().expect("sync");
    let f_d = fold(&hip.download(&yd, used * e * 4).expect("yd"));
    let gb = |bytes: usize, us: f64| bytes as f64 / us / 1e3;
    eprintln!(
        "cold routed gate/up Q5_K {used} x 2 x {f}x{e}: {us_gu:.2} us ({:.0} GB/s), fold {f_gu:016x}; down Q6_K {used} x {e}x{f}: \
         {us_d:.2} us ({:.0} GB/s), fold {f_d:016x}",
        gb(2 * per_gu * used, us_gu),
        gb(per_d * used, us_d)
    );
}

/// The CPU pool's router chain at Qwen4-35B's shape (256 experts of 2,048 inputs, top 8, the 2,048-word activation published), with 40
/// router matrices taken in turn so their 2 MB each are not cache-resident (as in decode): the three launches against the fused
/// `k_route_pub` (S19-R137/R138), and each part alone.
#[test]
#[ignore = "timing probe, run by hand"]
fn probe_route_publish_time() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let (n, k, e, sets) = (256usize, 8usize, 2048usize, 40usize);
    let ws: Vec<_> = (0..sets)
        .map(|i| f32_buffer_of(&hip, &rand_floats(100 + i as u32, n * e, 0.05)).unwrap())
        .collect();
    let w2s: Vec<_> = (0..sets)
        .map(|i| f32_buffer_of(&hip, &rand_floats(900 + i as u32, e, 0.05)).unwrap())
        .collect();
    let x = f32_buffer_of(&hip, &rand_floats(7, e, 1.0)).unwrap();
    let (logits, probs) = (f32_buffer(&hip, n).unwrap(), f32_buffer(&hip, n).unwrap());
    let (ids, wts, y2) = (
        f32_buffer(&hip, k).unwrap(),
        f32_buffer(&hip, k).unwrap(),
        f32_buffer(&hip, 1).unwrap(),
    );
    let fetch = crate::PinnedFetch::new(&hip, 4 * k).unwrap();
    let fw = crate::PinnedFetch::new(&hip, 4 * k).unwrap();
    let fx = crate::PinnedFetch::new(&hip, 4 * e).unwrap();
    let done = hip.alloc(4).unwrap();
    hip.upload(&done, &[0u8; 4]).unwrap();
    let at = std::cell::Cell::new(0usize);
    let next = || {
        let i = at.get();
        at.set((i + 1) % sets);
        i
    };
    let matvec = || {
        let i = next();
        hip.matvec_f32_fast_rows(&ws[i], &x, &logits, e, n, 1)
            .unwrap();
    };
    let select = || {
        hip.router_fast(&logits, n, k, true, &probs, &ids, &wts, 1)
            .unwrap()
    };
    let publish = || {
        fetch
            .begin_with(
                &hip,
                (&ids, 4 * k, None),
                [(&fw, &wts, 4 * k), (&fx, &x, 4 * e)],
            )
            .unwrap();
    };
    let three = || {
        let i = next();
        hip.matvec_f32_fast_rows(&w2s[i], &x, &y2, e, 1, 1).unwrap();
        hip.matvec_f32_fast_rows(&ws[i], &x, &logits, e, n, 1)
            .unwrap();
        select();
        publish();
    };
    let fused = || {
        let i = next();
        fetch
            .begin_routed(
                &hip,
                (&ws[i], &x, e, n, k, true),
                (&logits, &probs, &ids, &wts),
                None,
                [(&fw, 4 * k), (&fx, 4 * e)],
                (&done, Some((&w2s[i], &y2))),
            )
            .unwrap();
    };
    let reps = 4000;
    let us_m = time_us(&hip, reps, &matvec);
    let us_s = time_us(&hip, reps, &select);
    let us_p = time_us(&hip, reps, &publish);
    let us_3 = time_us(&hip, reps, &three);
    let us_f = time_us(&hip, reps, &fused);
    at.set(0);
    fused();
    hip.sync().unwrap();
    let f = [&logits, &probs, &ids, &wts, &y2]
        .iter()
        .enumerate()
        .fold(0u64, |a, (i, b)| {
            a ^ fold(&hip.download(b, b.bytes()).unwrap()).rotate_left(i as u32)
        });
    eprintln!(
        "router chain, {n} x {e} F32 cold: matvec {us_m:.2} us, selection {us_s:.2}, publish {us_p:.2}; gate + three launches \
         {us_3:.2}; fused {us_f:.2} us a launch; fold {f:016x}"
    );
}

/// A fold of `router_fast`'s outputs (ids, weights, probabilities) over awkward rows: exact ties (logits on a coarse grid), -inf and
/// NaN logits, widths that are not a multiple of 32, k up to 64. Run before and after a change to the selection's schedule: the
/// fold must not move.
#[test]
#[ignore = "same-bits probe, run by hand"]
fn probe_router_fast_fold() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut h = 0u64;
    for (case, &(n, k, norm)) in [
        (256usize, 8usize, true),
        (256, 8, false),
        (60, 4, true),
        (200, 10, true),
        (512, 64, true),
        (512, 33, false),
        (33, 33, true),
        (128, 1, true),
    ]
    .iter()
    .enumerate()
    {
        let rows = 7usize;
        let mut l = rand_floats(31 + case as u32, rows * n, 4.0);
        for (i, v) in l.iter_mut().enumerate() {
            match (i / n, i % 7) {
                // coarse grid: many exact ties
                (0 | 1, _) => *v = (*v * 2.0).round() / 2.0,
                (2, 3) => *v = f32::NEG_INFINITY,
                (3, 5) => *v = f32::NAN,
                (4, _) => *v = f32::NEG_INFINITY,
                _ => {}
            }
        }
        let lb = f32_buffer_of(&hip, &l).unwrap();
        let probs = f32_buffer(&hip, rows * n).unwrap();
        let ids = f32_buffer(&hip, rows * k).unwrap();
        let wts = f32_buffer(&hip, rows * k).unwrap();
        hip.router_fast(&lb, n, k, norm, &probs, &ids, &wts, rows)
            .unwrap();
        hip.sync().unwrap();
        let parts = [
            fold(&hip.download(&ids, rows * k * 4).unwrap()),
            fold(&hip.download(&wts, rows * k * 4).unwrap()),
            fold(&hip.download(&probs, rows * n * 4).unwrap()),
        ];
        if std::env::var_os("PROBE_PARTS").is_some() {
            eprintln!(
                "case {case} n {n} k {k}: ids {:016x} wts {:016x} probs {:016x}",
                parts[0], parts[1], parts[2]
            );
        }
        for f in parts {
            h ^= f;
            h = h.rotate_left(7);
        }
    }
    eprintln!("router_fast fold {h:016x}");
}

/// The Q8_1-quantising decode kernels at Qwen4-35B's shapes (`hc_sum_q81` over four streams of 2,048, `silu_scale_q81` over 2,048,
/// `quantize_triple` with all three formats over 2,048): time a launch and fold the outputs, so a change to their wave reductions
/// can be checked for the same bits.
#[test]
#[ignore = "timing probe, run by hand"]
fn probe_q81_quantisers_time() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let (e, h) = (2048usize, 4usize);
    let xn = f32_buffer_of(&hip, &rand_floats(41, h * e, 2.0)).expect("xn");
    let gate = f32_buffer_of(&hip, &rand_floats(42, h * e, 3.0)).expect("gate");
    let out = f32_buffer(&hip, e).expect("out");
    let q = hip.alloc(Hip::q8_1_rows_bytes(e, 1)).expect("q81");
    let hc = || {
        hip.hc_sum_q81((&xn, &gate), (e, h), (&out, &q))
            .expect("hc_sum_q81");
    };
    let us_hc = time_us(&hip, 2000, &hc);
    hip.sync().expect("sync");
    let f_hc = fold(&hip.download(&out, e * 4).expect("out"))
        ^ fold(&hip.download(&q, e / 32 * 36).expect("q")).rotate_left(1);
    let x0 = rand_floats(43, e, 4.0);
    let x = f32_buffer_of(&hip, &x0).expect("x");
    let silu = || hip.silu_scale_q81(&x, e, 0.75, &q).expect("silu_scale_q81");
    let us_silu = time_us(&hip, 2000, &silu);
    let xs = f32_buffer_of(&hip, &x0).expect("x0");
    hip.silu_scale_q81(&xs, e, 0.75, &q)
        .expect("silu_scale_q81");
    hip.sync().expect("sync");
    let f_silu = fold(&hip.download(&xs, e * 4).expect("x"))
        ^ fold(&hip.download(&q, e / 32 * 36).expect("q")).rotate_left(1);
    let (d8, q8) = (
        hip.alloc(e / 32 * 2).expect("d8"),
        hip.alloc(e).expect("q8"),
    );
    let (kd, kq) = (
        hip.alloc(e / 256 * 4).expect("kd"),
        hip.alloc(e).expect("kq"),
    );
    let tri = || {
        hip.quantize_triple(&xs, e, Some((&d8, &q8)), Some(&q), Some((&kd, &kq)))
            .expect("quantize_triple");
    };
    let us_tri = time_us(&hip, 2000, &tri);
    hip.sync().expect("sync");
    let f_tri = [&d8, &q8, &q, &kd, &kq]
        .iter()
        .enumerate()
        .fold(0u64, |a, (k, b)| {
            a ^ fold(&hip.download(b, b.bytes()).expect("tri")).rotate_left(k as u32)
        });
    eprintln!(
        "hc_sum_q81 {us_hc:.2} us fold {f_hc:016x}; silu_scale_q81 {us_silu:.2} us fold {f_silu:016x}; quantize_triple {us_tri:.2} us \
         fold {f_tri:016x}"
    );
}
