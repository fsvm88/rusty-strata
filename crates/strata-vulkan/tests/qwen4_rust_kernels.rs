//! Qwen4 kernels ported to rust-gpu (`hc_*`, `ple_*`) against CPU references on the same inputs.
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
use common::{Rng, buf, device, floats};
use strata_vulkan::{Bind, Buffer, Vulkan};

fn run(vk: &Vulkan, name: &str, bufs: &[&Buffer], push: &[u8], groups: [u32; 3]) -> Vec<Vec<f32>> {
    let spv = strata_vulkan::rust_shader(name).unwrap_or_else(|| panic!("rust shader {name}"));
    let entry = name;
    let pipe = vk
        .pipeline_named(entry, spv, bufs.len() as u32, push.len() as u32, None)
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

#[test]
fn hc_norm_silu_gate_combine_match_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(101);
    let (h, e) = (3usize, 64usize);
    let he = h * e;
    let eps = 1e-6f32;
    // hc_norm
    let x = rng.vec(he, 2.0);
    let g = rng.vec(he, 1.0);
    let bx = buf(&vk, &x);
    let bg = buf(&vk, &g);
    let by = vk.buffer((he * 4) as u64).unwrap();
    let mut push = Vec::new();
    push.extend_from_slice(&[he as u32, e as u32].map(u32::to_le_bytes).concat());
    push.extend_from_slice(&eps.to_le_bytes());
    push.extend_from_slice(&(1.0f32 / h as f32).to_le_bytes());
    let out = run(
        &vk,
        "hc::hc_norm",
        &[&bx, &bg, &by],
        &push,
        [h as u32, 1, 1],
    );
    let mut want = vec![0.0f32; he];
    for c in 0..h {
        let row = &x[c * e..(c + 1) * e];
        let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let s = 1.0 / (ss / e as f64 + f64::from(eps)).sqrt();
        for i in 0..e {
            want[c * e + i] = (row[i] as f64 * s * g[c * e + i] as f64) as f32;
        }
    }
    assert_close(&out[2], &want, 1e-5, "hc::hc_norm");

    // hc_silu in place on y
    let y0 = rng.vec(he, 1.0);
    let by2 = buf(&vk, &y0);
    let out = run(
        &vk,
        "hc::hc_silu",
        &[&by2],
        &push,
        [(he as u32).div_ceil(64), 1, 1],
    );
    let want: Vec<f32> = y0
        .iter()
        .map(|&v| {
            let v = v / h as f32;
            v / (1.0 + (-v).exp())
        })
        .collect();
    assert_close(&out[0], &want, 1e-6, "hc::hc_silu");

    // hc_gate: x = xn, g = up, y = mixed (E)
    let up = rng.vec(he, 1.0);
    let bg2 = buf(&vk, &up);
    let bm = vk.buffer((e * 4) as u64).unwrap();
    let out = run(
        &vk,
        "hc::hc_gate",
        &[&bx, &bg2, &bm],
        &push,
        [(e as u32).div_ceil(64), 1, 1],
    );
    let mut want = vec![0.0f32; e];
    for i in 0..e {
        let mut acc = 0.0f64;
        for c in 0..h {
            let k = c * e + i;
            acc += (x[k] as f64) / (1.0 + (-(up[k] as f64)).exp());
        }
        want[i] = (acc / h as f64) as f32;
    }
    assert_close(&out[2], &want, 1e-5, "hc::hc_gate");

    // hc_combine with and without inject
    for has_inject in [0u32, 1u32] {
        let res0 = rng.vec(he, 1.0);
        let block = rng.vec(e, 2.0);
        let inject = rng.vec(h, 1.0);
        let br = buf(&vk, &res0);
        let bb = buf(&vk, &block);
        let bi = buf(&vk, &inject);
        let mut cp = Vec::new();
        cp.extend_from_slice(&(he as u32).to_le_bytes());
        cp.extend_from_slice(&(e as u32).to_le_bytes());
        cp.extend_from_slice(&(1.0f32 / h as f32).to_le_bytes());
        cp.extend_from_slice(&has_inject.to_le_bytes());
        let out = run(
            &vk,
            "hc::hc_combine",
            &[&br, &bb, &bi],
            &cp,
            [(he as u32).div_ceil(64), 1, 1],
        );
        let mut want = res0.clone();
        for k in 0..he {
            let c = k / e;
            let i = k % e;
            let w = if has_inject != 0 {
                2.0 / (1.0 + (-(inject[c] / h as f32)).exp())
            } else {
                1.0
            };
            want[k] += block[i] * w;
        }
        assert_close(&out[0], &want, 1e-4, "hc::hc_combine");
        for b in [br, bb, bi] {
            vk.free_buffer(b);
        }
    }
    for b in [bx, bg, by, by2, bg2, bm] {
        vk.free_buffer(b);
    }
}

#[test]
fn ple_gate_conv_match_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(202);
    let (h, e) = (3usize, 64usize);
    let he = h * e;
    let key_n = rng.vec(he, 1.0);
    let query_n = rng.vec(he, 1.0);
    let value = rng.vec(e, 2.0);
    let vk_k = buf(&vk, &key_n);
    let vq = buf(&vk, &query_n);
    let vv = buf(&vk, &value);
    let vgated = vk.buffer((he * 4) as u64).unwrap();
    let vgates = vk.buffer((h * 4) as u64).unwrap();
    let scale = 1.0f32 / (e as f32).sqrt();
    let mut push = Vec::new();
    push.extend_from_slice(&(h as u32).to_le_bytes());
    push.extend_from_slice(&(e as u32).to_le_bytes());
    push.extend_from_slice(&scale.to_le_bytes());
    push.extend_from_slice(&0u32.to_le_bytes());
    let out = run(
        &vk,
        "ple::ple_gate",
        &[&vk_k, &vq, &vv, &vgated, &vgates],
        &push,
        [h as u32, 1, 1],
    );
    let mut want_gates = vec![0.0f32; h];
    let mut want_gated = vec![0.0f32; he];
    for c in 0..h {
        let mut s = 0.0f64;
        for i in 0..e {
            s += key_n[c * e + i] as f64 * query_n[c * e + i] as f64;
        }
        let s = s * scale as f64;
        let mag = s.abs().max(1e-6).sqrt();
        let sg = if s > 0.0 {
            1.0
        } else if s < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate = 1.0 / (1.0 + (-(sg * mag)).exp());
        want_gates[c] = gate as f32;
        for i in 0..e {
            want_gated[c * e + i] = value[i] * gate as f32;
        }
    }
    assert_close(&out[4], &want_gates, 1e-4, "ple_gate gates");
    assert_close(&out[3], &want_gated, 1e-4, "ple_gate gated");

    // ple_conv
    let (kern, dil) = (3usize, 2usize);
    let hist_cols = (kern - 1) * dil;
    let hist0 = rng.vec(hist_cols * he, 1.0);
    let xn = rng.vec(he, 1.0);
    let cw = rng.vec(he * kern, 1.0);
    let gsrc = rng.vec(he, 1.0);
    let res0 = rng.vec(he, 1.0);
    let bh = buf(&vk, &hist0);
    let bxn = buf(&vk, &xn);
    let bcw = buf(&vk, &cw);
    let bgs = buf(&vk, &gsrc);
    let bres = buf(&vk, &res0);
    let bco = vk.buffer((he * 4) as u64).unwrap();
    let mut cp = Vec::new();
    cp.extend_from_slice(&(he as u32).to_le_bytes());
    cp.extend_from_slice(&(kern as u32).to_le_bytes());
    cp.extend_from_slice(&(dil as u32).to_le_bytes());
    cp.extend_from_slice(&0u32.to_le_bytes());
    let out = run(
        &vk,
        "ple::ple_conv",
        &[&bh, &bxn, &bcw, &bgs, &bres, &bco],
        &cp,
        [(he as u32).div_ceil(64), 1, 1],
    );
    let mut want_co = vec![0.0f32; he];
    let mut want_res = res0.clone();
    let mut want_hist = hist0.clone();
    for ch in 0..he {
        let mut acc = 0.0f64;
        for k in 0..kern {
            let back = (kern - 1 - k) * dil;
            let xv = if back != 0 {
                hist0[(hist_cols - back) * he + ch]
            } else {
                xn[ch]
            };
            acc += cw[ch * kern + k] as f64 * xv as f64;
        }
        let v = acc / (1.0 + (-acc).exp());
        want_co[ch] = v as f32;
        want_res[ch] = res0[ch] + (gsrc[ch] + v as f32);
        for j in 0..hist_cols - 1 {
            want_hist[j * he + ch] = hist0[(j + 1) * he + ch];
        }
        if hist_cols > 0 {
            want_hist[(hist_cols - 1) * he + ch] = xn[ch];
        }
    }
    assert_close(&out[5], &want_co, 1e-4, "ple_conv conv_out");
    assert_close(&out[4], &want_res, 1e-4, "ple_conv res");
    assert_close(&out[0], &want_hist, 0.0, "ple_conv hist");
    for b in [vk_k, vq, vv, vgated, vgates, bh, bxn, bcw, bgs, bres, bco] {
        vk.free_buffer(b);
    }
}
