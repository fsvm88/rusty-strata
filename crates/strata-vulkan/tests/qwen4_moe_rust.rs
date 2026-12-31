//! Qwen4 router and MoE combine kernels ported to rust-gpu (`route`, `route_t`, `moe_combine`, `moe_combine_t`)
//! against CPU references on the same inputs.
#![allow(
    missing_docs,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::if_same_then_else,
    clippy::chunks_exact_to_as_chunks,
    clippy::excessive_precision,
    clippy::single_element_loop
)]
mod common;
use common::{Rng, buf, device, floats, pc};
use strata_vulkan::{Bind, Buffer, Vulkan, shader};

fn run(vk: &Vulkan, name: &str, bufs: &[&Buffer], push: &[u8], groups: [u32; 3]) -> Vec<Vec<f32>> {
    let spv = strata_vulkan::rust_shader(name).unwrap_or_else(|| panic!("rust shader {name}"));
    let pipe = vk
        .pipeline_named(name, spv, bufs.len() as u32, push.len() as u32, None)
        .expect("pipeline");
    let binds: Vec<_> = bufs.iter().map(|b| Bind::all(b)).collect();
    let mut rec = vk.record().unwrap();
    vk.dispatch(&mut rec, &pipe, &binds, push, groups).unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let out = bufs
        .iter()
        .map(|b| {
            let n = (b.size() / 4) as usize;
            floats(&vk.download(b, b.size()).unwrap()[..n * 4]).to_vec()
        })
        .collect();
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    out
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what} length");
    let mut worst = 0.0f32;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs() / w.abs().max(1e-2);
        worst = worst.max(d);
        assert!(
            d <= tol,
            "{what}[{i}]: got {g}, want {w} (diff {d} > {tol})"
        );
    }
    eprintln!("{what}: worst relative {worst:.2e}");
}

fn id_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// CPU reference router decision for one token: softmax with f32 `exp`, then k rounds of argmax over (probability,
/// lower index on ties), renormalised with the 6.1035156e-5 floor when `norm`.
fn route_cpu(lg: &[f32], n: usize, k: usize, norm: bool) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    let mut mx = -3.0e38f32;
    for &v in lg {
        mx = mx.max(v);
    }
    let mut probs = vec![0.0f32; n];
    let mut sm = 0.0f32;
    for i in 0..n {
        let e = (lg[i] - mx).exp();
        probs[i] = e;
        sm += e;
    }
    let inv = 1.0f32 / sm;
    for p in &mut probs {
        *p *= inv;
    }
    let mut sel = vec![0u32; k];
    let mut selw = vec![0.0f32; k];
    for s in 0..k {
        let mut bv = -1.0f32;
        let mut bi = 0xFFFF_FFFFu32;
        for i in 0..n as u32 {
            if sel[..s].contains(&i) {
                continue;
            }
            let v = probs[i as usize];
            if v > bv || (v == bv && i < bi) {
                bv = v;
                bi = i;
            }
        }
        if bi == 0xFFFF_FFFFu32 {
            sel[s] = 0;
            selw[s] = 0.0;
        } else {
            sel[s] = bi;
            selw[s] = bv;
        }
    }
    let sum: f32 = selw.iter().sum();
    let d = sum.max(6.1035156e-5);
    let wts: Vec<f32> = selw.iter().map(|&w| if norm { w / d } else { w }).collect();
    (probs, sel, wts)
}

/// Logits with several duplicated high scores so top-k tie-breaking (lower index first) is exercised.
fn tied_logits(rng: &mut Rng, n: usize) -> Vec<f32> {
    let mut lg = rng.vec(n, 2.0);
    lg[0] = 5.0;
    lg[3] = 5.0;
    lg[5] = 4.0;
    lg[n - 1] = 4.0;
    lg
}

// covers S19-R014
#[test]
fn route_fast_matches_cpu() {
    let Some(vk) = device() else { return };
    let Some(spv) = shader("route_fast") else {
        return;
    };
    let pipe = vk.pipeline(spv, 4, 16, Some(32)).unwrap();
    let mut rng = Rng(311);
    let cases = [
        (256usize, 8usize, true, false),
        (256, 8, true, true),
        (17, 1, false, false),
        (8, 4, true, true),
    ];
    for &(n, k, norm, ties) in &cases {
        let lg = if ties {
            tied_logits(&mut rng, n)
        } else {
            rng.vec(n, 2.0)
        };
        let blg = buf(&vk, &lg);
        let bprobs = vk.buffer((n * 4) as u64).unwrap();
        let bids = vk.buffer((k * 4) as u64).unwrap();
        let bwts = vk.buffer((k * 4) as u64).unwrap();
        let push = pc(&[n as u32, k as u32, u32::from(norm), 0]);
        let binds = [
            Bind::all(&blg),
            Bind::all(&bprobs),
            Bind::all(&bids),
            Bind::all(&bwts),
        ];
        let mut rec = vk.record().unwrap();
        vk.dispatch(&mut rec, &pipe, &binds, &push, [1, 1, 1])
            .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let probs = floats(&vk.download(&bprobs, (n * 4) as u64).unwrap());
        let ids_raw = vk.download(&bids, (k * 4) as u64).unwrap();
        let got_ids: Vec<u32> = ids_raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let wts = floats(&vk.download(&bwts, (k * 4) as u64).unwrap());
        let (probs_ref, ids, wts_ref) = route_cpu(&lg, n, k, norm);
        assert_eq!(got_ids, ids, "fast ids n={n} k={k} ties={ties}");
        assert_close(&probs, &probs_ref, 2e-5, "fast probs");
        assert_close(&wts, &wts_ref, 2e-5, "fast wts");
        for b in [blg, bprobs, bids, bwts] {
            vk.free_buffer(b);
        }
    }
    // Non-finite row selects expert 0 with weight 0.
    let n = 8usize;
    let k = 4usize;
    let lg = vec![f32::NAN; n];
    let blg = buf(&vk, &lg);
    let bprobs = vk.buffer((n * 4) as u64).unwrap();
    let bids = vk.buffer((k * 4) as u64).unwrap();
    let bwts = vk.buffer((k * 4) as u64).unwrap();
    let push = pc(&[n as u32, k as u32, 1, 0]);
    let binds = [
        Bind::all(&blg),
        Bind::all(&bprobs),
        Bind::all(&bids),
        Bind::all(&bwts),
    ];
    let mut rec = vk.record().unwrap();
    vk.dispatch(&mut rec, &pipe, &binds, &push, [1, 1, 1])
        .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let ids = vk.download(&bids, (k * 4) as u64).unwrap();
    let wts = floats(&vk.download(&bwts, (k * 4) as u64).unwrap());
    assert!(ids.iter().all(|&b| b == 0), "fast non-finite ids");
    assert!(wts.iter().all(|&x| x == 0.0), "fast non-finite wts");
    for b in [blg, bprobs, bids, bwts] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(pipe);
}

#[test]
fn route_matches_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(301);
    // (n, k, norm, ties)
    let cases = [
        (8usize, 4usize, true, true),
        (8, 8, false, true),
        (17, 1, false, false),
        (64, 8, true, false),
        (100, 3, false, true),
        (255, 4, true, false),
        (257, 8, false, false),
        (300, 2, true, true),
    ];
    for &(n, k, norm, ties) in &cases {
        let lg = if ties {
            tied_logits(&mut rng, n)
        } else {
            rng.vec(n, 2.0)
        };
        let blg = buf(&vk, &lg);
        let bprobs = vk.buffer((n * 4) as u64).unwrap();
        let bids = vk.buffer((k * 4) as u64).unwrap();
        let bwts = vk.buffer((k * 4) as u64).unwrap();
        let push = pc(&[n as u32, k as u32, u32::from(norm), 0]);
        let out = run(
            &vk,
            "route::route",
            &[&blg, &bprobs, &bids, &bwts],
            &push,
            [1, 1, 1],
        );
        let (probs, ids, wts) = route_cpu(&lg, n, k, norm);
        let label = format!("route n={n} k={k} norm={norm} ties={ties}");
        assert_eq!(
            id_bits(&out[2][..k]),
            ids,
            "{label} ids: got {:?}, want {:?}",
            id_bits(&out[2][..k]),
            ids
        );
        assert_close(&out[1][..n], &probs, 1e-5, &format!("{label} probs"));
        assert_close(&out[3][..k], &wts, 1e-5, &format!("{label} wts"));
        for b in [blg, bprobs, bids, bwts] {
            vk.free_buffer(b);
        }
    }

    // Non-finite logit row: no candidate is selected, so ids are 0 and weights 0 (never 0xFFFFFFFF).
    let n = 8usize;
    let k = 4usize;
    let lg = vec![f32::NAN; n];
    let blg = buf(&vk, &lg);
    let bprobs = vk.buffer((n * 4) as u64).unwrap();
    let bids = vk.buffer((k * 4) as u64).unwrap();
    let bwts = vk.buffer((k * 4) as u64).unwrap();
    let push = pc(&[n as u32, k as u32, 1, 0]);
    let out = run(
        &vk,
        "route::route",
        &[&blg, &bprobs, &bids, &bwts],
        &push,
        [1, 1, 1],
    );
    assert_eq!(id_bits(&out[2][..k]), vec![0u32; k], "non-finite ids");
    assert_eq!(&out[3][..k], &vec![0.0f32; k], "non-finite wts");
    for b in [blg, bprobs, bids, bwts] {
        vk.free_buffer(b);
    }
}

#[test]
fn route_t_matches_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(401);
    let t = 3usize;
    // (n, k, norm)
    for &(n, k, norm) in &[(100usize, 4usize, true), (300, 8, false)] {
        let mut lg = vec![0.0f32; t * n];
        for tok in 0..t {
            let row = tied_logits(&mut rng, n);
            lg[tok * n..(tok + 1) * n].copy_from_slice(&row);
        }
        let blg = buf(&vk, &lg);
        let bprobs = vk.buffer((t * n * 4) as u64).unwrap();
        let bids = vk.buffer((t * k * 4) as u64).unwrap();
        let bwts = vk.buffer((t * k * 4) as u64).unwrap();
        let push = pc(&[n as u32, k as u32, u32::from(norm), t as u32]);
        let out = run(
            &vk,
            "route::route_t",
            &[&blg, &bprobs, &bids, &bwts],
            &push,
            [t as u32, 1, 1],
        );
        for tok in 0..t {
            let row = &lg[tok * n..(tok + 1) * n];
            let (probs, ids, wts) = route_cpu(row, n, k, norm);
            let label = format!("route_t tok={tok} n={n} k={k} norm={norm}");
            assert_eq!(id_bits(&out[2][tok * k..(tok + 1) * k]), ids, "{label} ids");
            assert_close(
                &out[1][tok * n..(tok + 1) * n],
                &probs,
                1e-5,
                &format!("{label} probs"),
            );
            assert_close(
                &out[3][tok * k..(tok + 1) * k],
                &wts,
                1e-5,
                &format!("{label} wts"),
            );
        }
        for b in [blg, bprobs, bids, bwts] {
            vk.free_buffer(b);
        }
    }
}

fn combine_cpu(
    n: usize,
    k: usize,
    has_sh: bool,
    residual: bool,
    x1: &[f32],
    down: &[f32],
    wts: &[f32],
    sh: &[f32],
    sg: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let mut acc = 0.0f64;
        for s in 0..k {
            let v = down[s * n + i] as f64 * wts[s] as f64;
            if s == 0 {
                acc = v;
            } else {
                acc += v;
            }
        }
        if has_sh {
            let sig = 1.0 / (1.0 + (-f64::from(sg)).exp());
            acc += sh[i] as f64 * sig;
        }
        out[i] = if residual {
            (x1[i] as f64 + acc) as f32
        } else {
            acc as f32
        };
    }
    out
}

// covers S19-R017
#[test]
fn moe_combine_matches_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(501);
    let n = 130usize;
    for has_sh in [false, true] {
        for residual in [false, true] {
            for k in [1usize, 2, 4] {
                let x1 = rng.vec(n, 2.0);
                let down = rng.vec(k * n, 1.0);
                let wts = rng.vec(k, 1.0);
                let sh = rng.vec(n, 2.0);
                let sg = [rng.unit()];
                let bx1 = buf(&vk, &x1);
                let bdown = buf(&vk, &down);
                let bwts = buf(&vk, &wts);
                let bsh = buf(&vk, &sh);
                let bsg = buf(&vk, &sg);
                let bout = vk.buffer((n * 4) as u64).unwrap();
                let push = pc(&[n as u32, k as u32, u32::from(has_sh), u32::from(residual)]);
                let out = run(
                    &vk,
                    "moe::moe_combine",
                    &[&bx1, &bdown, &bwts, &bsh, &bsg, &bout],
                    &push,
                    [(n as u32).div_ceil(64), 1, 1],
                );
                let want = combine_cpu(n, k, has_sh, residual, &x1, &down, &wts, &sh, sg[0]);
                let label = format!("moe_combine has_sh={has_sh} residual={residual} k={k}");
                assert_close(&out[5], &want, 1e-5, &label);
                for b in [bx1, bdown, bwts, bsh, bsg, bout] {
                    vk.free_buffer(b);
                }
            }
        }
    }
}

#[test]
fn moe_combine_t_matches_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(601);
    let (n, t) = (130usize, 2usize);
    for has_sh in [false, true] {
        for residual in [false, true] {
            let k = 1 + usize::from(has_sh) * 2 + usize::from(residual); // 1..4
            let x1 = rng.vec(t * n, 2.0);
            let down = rng.vec(t * k * n, 1.0);
            let wts = rng.vec(t * k, 1.0);
            let sh = rng.vec(t * n, 2.0);
            let sg: Vec<f32> = (0..t).map(|_| rng.unit()).collect();
            let bx1 = buf(&vk, &x1);
            let bdown = buf(&vk, &down);
            let bwts = buf(&vk, &wts);
            let bsh = buf(&vk, &sh);
            let bsg = buf(&vk, &sg);
            let bout = vk.buffer((t * n * 4) as u64).unwrap();
            let push = pc(&[
                n as u32,
                k as u32,
                u32::from(has_sh),
                u32::from(residual),
                t as u32,
                0,
                0,
                0,
            ]);
            let out = run(
                &vk,
                "moe::moe_combine_t",
                &[&bx1, &bdown, &bwts, &bsh, &bsg, &bout],
                &push,
                [(n as u32).div_ceil(64), t as u32, 1],
            );
            let mut want = vec![0.0f32; t * n];
            for tok in 0..t {
                let row = combine_cpu(
                    n,
                    k,
                    has_sh,
                    residual,
                    &x1[tok * n..(tok + 1) * n],
                    &down[tok * k * n..(tok + 1) * k * n],
                    &wts[tok * k..(tok + 1) * k],
                    &sh[tok * n..(tok + 1) * n],
                    sg[tok],
                );
                want[tok * n..(tok + 1) * n].copy_from_slice(&row);
            }
            let label = format!("moe_combine_t has_sh={has_sh} residual={residual} k={k}");
            assert_close(&out[5], &want, 1e-5, &label);
            for b in [bx1, bdown, bwts, bsh, bsg, bout] {
                vk.free_buffer(b);
            }
        }
    }
}

#[test]
fn hc_gate_q8_matches_hc_gate_then_quant_q8_0_fast_bit_for_bit() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(801);
    let (h, e) = (4usize, 128usize);
    let n = h * e;
    let x = rng.vec(n, 1.0);
    let g = rng.vec(n, 2.0);
    let bx = buf(&vk, &x);
    let bg = buf(&vk, &g);
    let by1 = vk.buffer((n * 4) as u64).unwrap();
    let by2 = vk.buffer((n * 4) as u64).unwrap();
    let nb = e / 32;
    let bqa1 = vk.buffer((nb * 8 * 4) as u64).unwrap();
    let bda1 = vk.buffer((nb * 4) as u64).unwrap();
    let bqa2 = vk.buffer((nb * 8 * 4) as u64).unwrap();
    let bda2 = vk.buffer((nb * 4) as u64).unwrap();
    let mut push = Vec::new();
    for w in [n as u32, e as u32, 0u32, (1.0f32 / h as f32).to_bits()] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    let gate_spv = strata_vulkan::rust_shader("hc::hc_gate").unwrap();
    let gate = vk
        .pipeline_named("hc::hc_gate", gate_spv, 3, 16, None)
        .unwrap();
    let fused_spv = strata_vulkan::rust_shader("hc::hc_gate_q8").unwrap();
    let fused = vk
        .pipeline_named("hc::hc_gate_q8", fused_spv, 6, 16, Some(32))
        .unwrap();
    let binj = buf(&vk, &[0.0f32; 4]);
    let quant_spv = shader("quant_q8_0_fast").unwrap();
    let quant = vk.pipeline(quant_spv, 3, 16, Some(32)).unwrap();
    let qpush: Vec<u8> = [nb as u32, 0, 0, 0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &gate,
        &[Bind::all(&bx), Bind::all(&bg), Bind::all(&by1)],
        &push,
        [2, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &quant,
        &[Bind::all(&by1), Bind::all(&bqa1), Bind::all(&bda1)],
        &qpush,
        [1, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &fused,
        &[
            Bind::all(&bx),
            Bind::all(&bg),
            Bind::all(&by2),
            Bind::all(&bqa2),
            Bind::all(&bda2),
            Bind::all(&binj),
        ],
        &push,
        [2, 1, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    // Both `hc_gate` and the fused kernel write the mixed column (`e` values); the rest of the `n = h * e` buffers
    // is uninitialised.
    let y1 = floats(&vk.download(&by1, (e * 4) as u64).unwrap());
    let y2 = floats(&vk.download(&by2, (e * 4) as u64).unwrap());
    assert_eq!(
        y1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        y2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "hc_gate output"
    );
    let q1 = vk.download(&bqa1, (nb * 8 * 4) as u64).unwrap();
    let q2 = vk.download(&bqa2, (nb * 8 * 4) as u64).unwrap();
    assert_eq!(q1, q2, "qa");
    let d1 = vk.download(&bda1, (nb * 4) as u64).unwrap();
    let d2 = vk.download(&bda2, (nb * 4) as u64).unwrap();
    assert_eq!(d1, d2, "da");
    for b in [bx, bg, by1, by2, bqa1, bqa2, bda1, bda2, binj] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(gate);
    vk.free_pipeline(fused);
    vk.free_pipeline(quant);
}

#[test]
fn hc_combine_norm_q8_glsl_matches_the_two_kernels_bit_for_bit() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(911);
    let (h, e) = (4usize, 2048usize);
    let he = h * e;
    let res0 = rng.vec(he, 1.0);
    let block = rng.vec(e, 1.0);
    let inject = rng.vec(h, 1.0);
    let norm = rng.vec(he, 1.0);
    let bres1 = buf(&vk, &res0);
    let bres2 = buf(&vk, &res0);
    let bblock = buf(&vk, &block);
    let binj = buf(&vk, &inject);
    let bnorm = buf(&vk, &norm);
    let by1 = vk.buffer((he * 4) as u64).unwrap();
    let by2 = vk.buffer((he * 4) as u64).unwrap();
    let blocks = e / 32;
    let bq1 = vk.buffer((h * blocks * 8 * 4) as u64).unwrap();
    let bq2 = vk.buffer((h * blocks * 8 * 4) as u64).unwrap();
    let bd1 = vk.buffer((h * blocks * 4) as u64).unwrap();
    let bd2 = vk.buffer((h * blocks * 4) as u64).unwrap();
    let mut push = Vec::new();
    for w in [
        he as u32,
        e as u32,
        1e-6f32.to_bits(),
        (1.0f32 / h as f32).to_bits(),
    ] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    let mut cpush = Vec::new();
    for w in [he as u32, e as u32, (1.0f32 / h as f32).to_bits(), 1u32] {
        cpush.extend_from_slice(&w.to_le_bytes());
    }
    let comb_spv = strata_vulkan::rust_shader("hc::hc_combine").unwrap();
    let comb = vk
        .pipeline_named("hc::hc_combine", comb_spv, 3, 16, None)
        .unwrap();
    let ones = buf(&vk, &vec![1.0f32; e]);
    let zeros = buf(&vk, &vec![0.0f32; he]);
    let bwords = buf(&vk, &vec![1.0f32; he]);
    // Extract w from hc_combine: res = 0 + 1 * w.
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &comb,
        &[Bind::all(&zeros), Bind::all(&ones), Bind::all(&binj)],
        &cpush,
        [he as u32 / 64, 1, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let wres = floats(&vk.download(&zeros, (he * 4) as u64).unwrap());
    let wvals: Vec<f32> = (0..h).map(|c| wres[c * e]).collect();
    let bw = buf(&vk, &wvals);
    let norm_spv = shader("hc_norm_q8").unwrap();
    let normt = vk.pipeline(norm_spv, 5, 16, Some(32)).unwrap();
    let fused_spv = shader("hc_combine_norm_q8").unwrap();
    let fused = vk.pipeline(fused_spv, 7, 16, Some(32)).unwrap();
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &comb,
        &[Bind::all(&bres1), Bind::all(&bblock), Bind::all(&binj)],
        &cpush,
        [he as u32 / 64, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &normt,
        &[
            Bind::all(&bres1),
            Bind::all(&bnorm),
            Bind::all(&by1),
            Bind::all(&bq1),
            Bind::all(&bd1),
        ],
        &push,
        [h as u32, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &fused,
        &[
            Bind::all(&bres2),
            Bind::all(&bnorm),
            Bind::all(&by2),
            Bind::all(&bq2),
            Bind::all(&bd2),
            Bind::all(&bblock),
            Bind::all(&bw),
        ],
        &push,
        [h as u32, 1, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let r1 = floats(&vk.download(&bres1, (he * 4) as u64).unwrap());
    let r2 = floats(&vk.download(&bres2, (he * 4) as u64).unwrap());
    assert_eq!(
        r1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        r2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "res"
    );
    let y1 = floats(&vk.download(&by1, (he * 4) as u64).unwrap());
    let y2 = floats(&vk.download(&by2, (he * 4) as u64).unwrap());
    assert_eq!(
        y1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        y2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "y"
    );
    assert_eq!(
        vk.download(&bq1, (h * blocks * 8 * 4) as u64).unwrap(),
        vk.download(&bq2, (h * blocks * 8 * 4) as u64).unwrap(),
        "qa"
    );
    assert_eq!(
        vk.download(&bd1, (h * blocks * 4) as u64).unwrap(),
        vk.download(&bd2, (h * blocks * 4) as u64).unwrap(),
        "da"
    );
    for b in [
        bres1, bres2, bblock, binj, bnorm, by1, by2, bq1, bq2, bd1, bd2, ones, zeros, bwords, bw,
    ] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(comb);
    vk.free_pipeline(normt);
    vk.free_pipeline(fused);
}

#[test]
fn hc_combine_moe_norm_q8_glsl_matches_moe_combine_and_hc_combine_norm_q8_bit_for_bit() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(912);
    let (h, e, k) = (4usize, 2048usize, 4usize);
    let he = h * e;
    let res0 = rng.vec(he, 1.0);
    let down = rng.vec(k * e, 1.0);
    let wts = rng.vec(k, 1.0);
    let sh = rng.vec(e, 1.0);
    let sg = [rng.unit()];
    let norm = rng.vec(he, 1.0);
    let wvals = rng.vec(h, 1.0);
    let bres1 = buf(&vk, &res0);
    let bres2 = buf(&vk, &res0);
    let bdown = buf(&vk, &down);
    let bwts = buf(&vk, &wts);
    let bsh = buf(&vk, &sh);
    let bsg = buf(&vk, &sg);
    let bnorm = buf(&vk, &norm);
    let bw = buf(&vk, &wvals);
    let bzero = buf(&vk, &vec![0.0f32; e]);
    let by1 = vk.buffer((he * 4) as u64).unwrap();
    let by2 = vk.buffer((he * 4) as u64).unwrap();
    let blocks = e / 32;
    let bq1 = vk.buffer((h * blocks * 8 * 4) as u64).unwrap();
    let bq2 = vk.buffer((h * blocks * 8 * 4) as u64).unwrap();
    let bd1 = vk.buffer((h * blocks * 4) as u64).unwrap();
    let bd2 = vk.buffer((h * blocks * 4) as u64).unwrap();
    let bffn = vk.buffer((e * 4) as u64).unwrap();
    // Reference: moe_combine -> hc_combine_norm_q8.
    let mcomb = strata_vulkan::rust_shader("moe::moe_combine").unwrap();
    let mcomb_pipe = vk
        .pipeline_named("moe::moe_combine", mcomb, 6, 16, None)
        .unwrap();
    let ncomb = shader("hc_combine_norm_q8").unwrap();
    let ncomb_pipe = vk.pipeline(ncomb, 7, 16, Some(32)).unwrap();
    let mpush = pc(&[e as u32, k as u32, 1, 0]);
    let mut push = Vec::new();
    for w in [
        he as u32,
        e as u32,
        1e-6f32.to_bits(),
        (1.0f32 / h as f32).to_bits(),
    ] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &mcomb_pipe,
        &[
            Bind::all(&bzero),
            Bind::all(&bdown),
            Bind::all(&bwts),
            Bind::all(&bsh),
            Bind::all(&bsg),
            Bind::all(&bffn),
        ],
        &mpush,
        [e as u32 / 64, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &ncomb_pipe,
        &[
            Bind::all(&bres1),
            Bind::all(&bnorm),
            Bind::all(&by1),
            Bind::all(&bq1),
            Bind::all(&bd1),
            Bind::all(&bffn),
            Bind::all(&bw),
        ],
        &push,
        [h as u32, 1, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    // Fused: hc_combine_moe_norm_q8.
    let fused_spv = shader("hc_combine_moe_norm_q8").unwrap();
    let fused = vk.pipeline(fused_spv, 10, 32, Some(32)).unwrap();
    let mp = pc(&[
        he as u32,
        e as u32,
        1e-6f32.to_bits(),
        (1.0f32 / h as f32).to_bits(),
        k as u32,
        1,
        0,
        0,
    ]);
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &fused,
        &[
            Bind::all(&bres2),
            Bind::all(&bnorm),
            Bind::all(&by2),
            Bind::all(&bq2),
            Bind::all(&bd2),
            Bind::all(&bdown),
            Bind::all(&bwts),
            Bind::all(&bsh),
            Bind::all(&bsg),
            Bind::all(&bw),
        ],
        &mp,
        [h as u32, 1, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let r1 = floats(&vk.download(&bres1, (he * 4) as u64).unwrap());
    let r2 = floats(&vk.download(&bres2, (he * 4) as u64).unwrap());
    assert_eq!(id_bits(&r1), id_bits(&r2), "res");
    let y1 = floats(&vk.download(&by1, (he * 4) as u64).unwrap());
    let y2 = floats(&vk.download(&by2, (he * 4) as u64).unwrap());
    assert_eq!(id_bits(&y1), id_bits(&y2), "y");
    assert_eq!(
        vk.download(&bq1, (h * blocks * 8 * 4) as u64).unwrap(),
        vk.download(&bq2, (h * blocks * 8 * 4) as u64).unwrap(),
        "qa"
    );
    assert_eq!(
        vk.download(&bd1, (h * blocks * 4) as u64).unwrap(),
        vk.download(&bd2, (h * blocks * 4) as u64).unwrap(),
        "da"
    );
    for b in [
        bres1, bres2, bdown, bwts, bsh, bsg, bnorm, bw, bzero, by1, by2, bq1, bq2, bd1, bd2, bffn,
    ] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(mcomb_pipe);
    vk.free_pipeline(ncomb_pipe);
    vk.free_pipeline(fused);
}
