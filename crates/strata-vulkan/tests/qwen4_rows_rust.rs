//! Row-batched Qwen4 kernels (`hc_*_rows`, `ple_*_rows`) against `T` single-token invocations (bit-identical) and
//! CPU arithmetic, including the history carried across rows by `ple_conv_rows`.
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
use strata_vulkan::{Bind, Buffer, Vulkan};

fn exec(vk: &Vulkan, name: &str, binds: &[Bind<'_>], push: &[u8], groups: [u32; 3]) {
    let spv = strata_vulkan::rust_shader(name).unwrap_or_else(|| panic!("rust shader {name}"));
    let pipe = vk
        .pipeline_named(name, spv, binds.len() as u32, push.len() as u32, None)
        .expect("pipeline");
    let mut rec = vk.record().unwrap();
    vk.dispatch(&mut rec, &pipe, binds, push, groups).unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
}

fn run(vk: &Vulkan, name: &str, bufs: &[&Buffer], push: &[u8], groups: [u32; 3]) -> Vec<Vec<f32>> {
    let binds: Vec<_> = bufs.iter().map(|b| Bind::all(b)).collect();
    exec(vk, name, &binds, push, groups);
    bufs.iter().map(|b| download(vk, b)).collect()
}

fn download(vk: &Vulkan, b: &Buffer) -> Vec<f32> {
    floats(&vk.download(b, b.size()).unwrap())
}

fn assert_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what} length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}[{i}]: got {g}, want {w}");
    }
    eprintln!("{what}: bit-identical ({} values)", got.len());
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

// covers S19-R108
#[test]
fn hc_rows_match_single_and_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(404);
    let (h, e) = (3usize, 64usize);
    let he = h * e;
    let eps = 1e-6f32;
    let inv = 1.0f32 / h as f32;
    for t in [1usize, 2, 5] {
        // hc_norm_rows: res [T][H][E], gains [H][E], xn [T][H][E]
        let res = rng.vec(t * he, 2.0);
        let gains = rng.vec(he, 1.0);
        let bres = buf(&vk, &res);
        let bg = buf(&vk, &gains);
        let bxn = vk.buffer((t * he * 4) as u64).unwrap();
        let push_rows = pc(&[he as u32, e as u32, eps.to_bits(), 0, t as u32]);
        let got = run(
            &vk,
            "hc::hc_norm_rows",
            &[&bres, &bg, &bxn],
            &push_rows,
            [h as u32, t as u32, 1],
        )[2]
        .clone();
        let push_single = pc(&[he as u32, e as u32, eps.to_bits(), 0]);
        let mut want_single = Vec::new();
        for r in 0..t {
            let xr = buf(&vk, &res[r * he..(r + 1) * he]);
            let yr = vk.buffer((he * 4) as u64).unwrap();
            let out = run(
                &vk,
                "hc::hc_norm",
                &[&xr, &bg, &yr],
                &push_single,
                [h as u32, 1, 1],
            );
            want_single.extend_from_slice(&out[2]);
            vk.free_buffer(xr);
            vk.free_buffer(yr);
        }
        assert_bits(&got, &want_single, &format!("hc_norm_rows T={t} vs single"));
        let mut want_cpu = vec![0.0f32; t * he];
        for r in 0..t {
            for c in 0..h {
                let row = &res[r * he + c * e..r * he + (c + 1) * e];
                let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let s = 1.0 / (ss / e as f64 + f64::from(eps)).sqrt();
                for i in 0..e {
                    want_cpu[r * he + c * e + i] =
                        (row[i] as f64 * s * gains[c * e + i] as f64) as f32;
                }
            }
        }
        assert_close(&got, &want_cpu, 1e-5, &format!("hc_norm_rows T={t} vs cpu"));
        for b in [bres, bg, bxn] {
            vk.free_buffer(b);
        }

        // hc_gate_rows: xn and gates [T][H][E], mixed [T][E]
        let xn = rng.vec(t * he, 2.0);
        let gates = rng.vec(t * he, 1.0);
        let mixed = vk.buffer((t * e * 4) as u64).unwrap();
        let bxn = buf(&vk, &xn);
        let bgates = buf(&vk, &gates);
        let push_rows = pc(&[he as u32, e as u32, 0, inv.to_bits(), t as u32]);
        let got = run(
            &vk,
            "hc::hc_gate_rows",
            &[&bxn, &bgates, &mixed],
            &push_rows,
            [((t * e) as u32).div_ceil(64), 1, 1],
        )[2]
        .clone();
        let push_single = pc(&[he as u32, e as u32, 0, inv.to_bits()]);
        let mut want_single = Vec::new();
        for r in 0..t {
            let xr = buf(&vk, &xn[r * he..(r + 1) * he]);
            let gr = buf(&vk, &gates[r * he..(r + 1) * he]);
            let yr = vk.buffer((e * 4) as u64).unwrap();
            let out = run(
                &vk,
                "hc::hc_gate",
                &[&xr, &gr, &yr],
                &push_single,
                [(e as u32).div_ceil(64), 1, 1],
            );
            want_single.extend_from_slice(&out[2]);
            vk.free_buffer(xr);
            vk.free_buffer(gr);
            vk.free_buffer(yr);
        }
        assert_bits(&got, &want_single, &format!("hc_gate_rows T={t} vs single"));
        let mut want_cpu = vec![0.0f32; t * e];
        for r in 0..t {
            for i in 0..e {
                let mut acc = 0.0f64;
                for c in 0..h {
                    let k = r * he + c * e + i;
                    acc += xn[k] as f64 / (1.0 + (-(gates[k] as f64)).exp());
                }
                want_cpu[r * e + i] = (acc / h as f64) as f32;
            }
        }
        assert_close(&got, &want_cpu, 1e-5, &format!("hc_gate_rows T={t} vs cpu"));
        for b in [bxn, bgates, mixed] {
            vk.free_buffer(b);
        }

        // hc_combine_rows: res [T][H][E] in place, block [T][E], inject [T][H]
        for has_inject in [0u32, 1u32] {
            let res0 = rng.vec(t * he, 1.0);
            let block = rng.vec(t * e, 2.0);
            let inject = rng.vec(t * h, 1.0);
            let bres = buf(&vk, &res0);
            let bblock = buf(&vk, &block);
            let binject = buf(&vk, &inject);
            let push_rows = pc(&[he as u32, e as u32, inv.to_bits(), has_inject, t as u32]);
            let got = run(
                &vk,
                "hc::hc_combine_rows",
                &[&bres, &bblock, &binject],
                &push_rows,
                [((t * he) as u32).div_ceil(64), 1, 1],
            )[0]
            .clone();
            let push_single = pc(&[he as u32, e as u32, inv.to_bits(), has_inject]);
            let mut want_single = Vec::new();
            for r in 0..t {
                let rr = buf(&vk, &res0[r * he..(r + 1) * he]);
                let br = buf(&vk, &block[r * e..(r + 1) * e]);
                let ir = buf(&vk, &inject[r * h..(r + 1) * h]);
                let out = run(
                    &vk,
                    "hc::hc_combine",
                    &[&rr, &br, &ir],
                    &push_single,
                    [(he as u32).div_ceil(64), 1, 1],
                );
                want_single.extend_from_slice(&out[0]);
                vk.free_buffer(rr);
                vk.free_buffer(br);
                vk.free_buffer(ir);
            }
            assert_bits(
                &got,
                &want_single,
                &format!("hc_combine_rows T={t} inject={has_inject} vs single"),
            );
            let mut want_cpu = res0.clone();
            for r in 0..t {
                for k in 0..he {
                    let c = k / e;
                    let i = k % e;
                    let w = if has_inject != 0 {
                        2.0 / (1.0 + (-(inject[r * h + c] * inv)).exp())
                    } else {
                        1.0
                    };
                    want_cpu[r * he + k] += block[r * e + i] * w;
                }
            }
            assert_close(
                &got,
                &want_cpu,
                1e-4,
                &format!("hc_combine_rows T={t} inject={has_inject} vs cpu"),
            );
            for b in [bres, bblock, binject] {
                vk.free_buffer(b);
            }
        }
    }
}

// covers S19-R097
#[test]
fn ple_rows_match_single_and_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(505);
    let (h, e) = (3usize, 64usize);
    let he = h * e;
    let scale = 1.0f32 / (e as f32).sqrt();
    for t in [1usize, 2, 5] {
        // ple_gate_rows: key_n/query_n/gated [T][H][E], value [T][E], gates [T][H]
        let key_n = rng.vec(t * he, 1.0);
        let query_n = rng.vec(t * he, 1.0);
        let value = rng.vec(t * e, 2.0);
        let bkey = buf(&vk, &key_n);
        let bquery = buf(&vk, &query_n);
        let bvalue = buf(&vk, &value);
        let bgated = vk.buffer((t * he * 4) as u64).unwrap();
        let bgates = vk.buffer((t * h * 4) as u64).unwrap();
        let push_rows = pc(&[h as u32, e as u32, scale.to_bits(), t as u32]);
        let out = run(
            &vk,
            "ple::ple_gate_rows",
            &[&bkey, &bquery, &bvalue, &bgated, &bgates],
            &push_rows,
            [h as u32, t as u32, 1],
        );
        let (got_gated, got_gates) = (out[3].clone(), out[4].clone());
        let push_single = pc(&[h as u32, e as u32, scale.to_bits(), 0]);
        let mut want_gated_single = Vec::new();
        let mut want_gates_single = Vec::new();
        for r in 0..t {
            let kr = buf(&vk, &key_n[r * he..(r + 1) * he]);
            let qr = buf(&vk, &query_n[r * he..(r + 1) * he]);
            let vr = buf(&vk, &value[r * e..(r + 1) * e]);
            let gr = vk.buffer((he * 4) as u64).unwrap();
            let gsr = vk.buffer((h * 4) as u64).unwrap();
            let o = run(
                &vk,
                "ple::ple_gate",
                &[&kr, &qr, &vr, &gr, &gsr],
                &push_single,
                [h as u32, 1, 1],
            );
            want_gated_single.extend_from_slice(&o[3]);
            want_gates_single.extend_from_slice(&o[4]);
            for b in [kr, qr, vr, gr, gsr] {
                vk.free_buffer(b);
            }
        }
        assert_bits(
            &got_gated,
            &want_gated_single,
            &format!("ple_gate_rows T={t} gated vs single"),
        );
        assert_bits(
            &got_gates,
            &want_gates_single,
            &format!("ple_gate_rows T={t} gates vs single"),
        );
        let mut want_gated_cpu = vec![0.0f32; t * he];
        let mut want_gates_cpu = vec![0.0f32; t * h];
        for r in 0..t {
            for c in 0..h {
                let mut dot = 0.0f64;
                for i in 0..e {
                    dot += key_n[r * he + c * e + i] as f64 * query_n[r * he + c * e + i] as f64;
                }
                let s = dot * scale as f64;
                let mag = s.abs().max(1e-6).sqrt();
                let sg = if s > 0.0 {
                    1.0
                } else if s < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = 1.0 / (1.0 + (-(sg * mag)).exp());
                want_gates_cpu[r * h + c] = gate as f32;
                for i in 0..e {
                    want_gated_cpu[r * he + c * e + i] = value[r * e + i] * gate as f32;
                }
            }
        }
        assert_close(
            &got_gates,
            &want_gates_cpu,
            1e-4,
            &format!("ple_gate_rows T={t} gates vs cpu"),
        );
        assert_close(
            &got_gated,
            &want_gated_cpu,
            1e-4,
            &format!("ple_gate_rows T={t} gated vs cpu"),
        );
        for b in [bkey, bquery, bvalue, bgated, bgates] {
            vk.free_buffer(b);
        }

        // ple_conv_rows: history carried across the T rows, hist and res updated in place
        for (kern, dil) in [(3usize, 2usize), (4, 1), (1, 1)] {
            let hist_cols = (kern - 1) * dil;
            let hist0 = rng.vec(hist_cols * he, 1.0);
            let xn = rng.vec(t * he, 1.0);
            let cw = rng.vec(he * kern, 1.0);
            let gsrc = rng.vec(t * he, 1.0);
            let res0 = rng.vec(t * he, 1.0);
            let bhist = buf(&vk, &hist0);
            let bxn = buf(&vk, &xn);
            let bcw = buf(&vk, &cw);
            let bgsrc = buf(&vk, &gsrc);
            let bres = buf(&vk, &res0);
            let bconv = vk.buffer((t * he * 4) as u64).unwrap();
            let push_rows = pc(&[he as u32, kern as u32, dil as u32, t as u32]);
            let out = run(
                &vk,
                "ple::ple_conv_rows",
                &[&bhist, &bxn, &bcw, &bgsrc, &bres, &bconv],
                &push_rows,
                [(he as u32).div_ceil(64), 1, 1],
            );
            let got_hist = out[0][..hist_cols * he].to_vec();
            let got_res = out[4].clone();
            let got_conv = out[5].clone();

            // T sequential single-token invocations on the same history buffer
            let bhist_single = buf(&vk, &hist0);
            let push_single = pc(&[he as u32, kern as u32, dil as u32, 0]);
            let mut want_res_single = Vec::new();
            let mut want_conv_single = Vec::new();
            for r in 0..t {
                let xnr = buf(&vk, &xn[r * he..(r + 1) * he]);
                let gsr = buf(&vk, &gsrc[r * he..(r + 1) * he]);
                let rr = buf(&vk, &res0[r * he..(r + 1) * he]);
                let cor = vk.buffer((he * 4) as u64).unwrap();
                let o = run(
                    &vk,
                    "ple::ple_conv",
                    &[&bhist_single, &xnr, &bcw, &gsr, &rr, &cor],
                    &push_single,
                    [(he as u32).div_ceil(64), 1, 1],
                );
                want_res_single.extend_from_slice(&o[4]);
                want_conv_single.extend_from_slice(&o[5]);
                for b in [xnr, gsr, rr, cor] {
                    vk.free_buffer(b);
                }
            }
            let want_hist_single = download(&vk, &bhist_single)[..hist_cols * he].to_vec();
            assert_bits(
                &got_conv,
                &want_conv_single,
                &format!("ple_conv_rows T={t} kern={kern} dil={dil} conv vs single"),
            );
            assert_bits(
                &got_res,
                &want_res_single,
                &format!("ple_conv_rows T={t} kern={kern} dil={dil} res vs single"),
            );
            assert_bits(
                &got_hist,
                &want_hist_single,
                &format!("ple_conv_rows T={t} kern={kern} dil={dil} hist vs single"),
            );

            // CPU reference over the T rows in order
            let mut want_hist_cpu = hist0.clone();
            let mut want_res_cpu = res0.clone();
            let mut want_conv_cpu = vec![0.0f32; t * he];
            for r in 0..t {
                for ch in 0..he {
                    let mut acc = 0.0f64;
                    for k in 0..kern {
                        let back = (kern - 1 - k) * dil;
                        let xv = if back != 0 {
                            want_hist_cpu[(hist_cols - back) * he + ch]
                        } else {
                            xn[r * he + ch]
                        };
                        acc += cw[ch * kern + k] as f64 * xv as f64;
                    }
                    let v = acc / (1.0 + (-acc).exp());
                    want_conv_cpu[r * he + ch] = v as f32;
                    want_res_cpu[r * he + ch] = res0[r * he + ch] + (gsrc[r * he + ch] + v as f32);
                }
                for j in 0..hist_cols.saturating_sub(1) {
                    for ch in 0..he {
                        want_hist_cpu[j * he + ch] = want_hist_cpu[(j + 1) * he + ch];
                    }
                }
                if hist_cols > 0 {
                    for ch in 0..he {
                        want_hist_cpu[(hist_cols - 1) * he + ch] = xn[r * he + ch];
                    }
                }
            }
            assert_close(
                &got_conv,
                &want_conv_cpu,
                1e-4,
                &format!("ple_conv_rows T={t} kern={kern} dil={dil} conv vs cpu"),
            );
            assert_close(
                &got_res,
                &want_res_cpu,
                1e-4,
                &format!("ple_conv_rows T={t} kern={kern} dil={dil} res vs cpu"),
            );
            assert_bits(
                &got_hist,
                &want_hist_cpu,
                &format!("ple_conv_rows T={t} kern={kern} dil={dil} hist vs cpu"),
            );
            for b in [bhist, bxn, bcw, bgsrc, bres, bconv, bhist_single] {
                vk.free_buffer(b);
            }
        }
    }
}
