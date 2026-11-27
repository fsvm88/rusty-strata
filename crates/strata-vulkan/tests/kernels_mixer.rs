//! The mixer kernels of the native Vulkan engine (ADR 0047 stage 3): rope, the query/gate split, the sigmoid gate, the delta-net conv, gates,
//! head norm and recurrence (over a chunk of tokens in one dispatch) against the CPU engine's own functions (`strata_engine::deltanet`).
#![allow(missing_docs)]

use strata_engine::deltanet::{LinearShape, conv_step, delta_step};
use strata_vulkan::{Bind, Buffer, Vulkan, shader};

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}
fn pc(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn device() -> Option<Vulkan> {
    let vk = Vulkan::new().ok();
    if vk.is_none() {
        eprintln!("SKIP: no Vulkan device with cooperative matrices");
    }
    vk
}

fn buf(vk: &Vulkan, data: &[f32]) -> Buffer {
    let b = vk.buffer((data.len().max(1) * 4) as u64).expect("buffer");
    if !data.is_empty() {
        vk.upload(&b, &bytes(data)).expect("upload");
    }
    b
}

/// One dispatch of `name` over `bufs` (in binding order), then reads back buffer `read` (all f32).
fn run(
    vk: &Vulkan,
    name: &str,
    bufs: &[&Buffer],
    push: &[u8],
    groups: [u32; 3],
    read: &[usize],
) -> Option<Vec<Vec<f32>>> {
    let spv = shader(name)?;
    let pipe = vk
        .pipeline(
            spv,
            bufs.len() as u32,
            push.len() as u32,
            // the split attention sums its dot products over a 32-lane subgroup
            name.starts_with("attention_split").then_some(32),
        )
        .expect("pipeline");
    let binds: Vec<Bind> = bufs.iter().map(|b| Bind::all(b)).collect();
    let mut rec = vk.record().expect("record");
    vk.dispatch(&mut rec, &pipe, &binds, push, groups)
        .expect("dispatch");
    vk.finish(&rec).expect("finish");
    vk.submit(&rec).expect("submit");
    let out = read
        .iter()
        .map(|&i| floats(&vk.download(bufs[i], bufs[i].size()).expect("download")))
        .collect();
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    Some(out)
}

fn close(got: &[f32], want: &[f32], tol: f64, what: &str) {
    let scale = want
        .iter()
        .fold(0f64, |a, &b| a.max(f64::from(b.abs())))
        .max(1e-6);
    let worst = got
        .iter()
        .zip(want)
        .fold(0f64, |a, (&g, &w)| a.max(f64::from((g - w).abs())));
    eprintln!("{what}: worst abs {worst:.2e} of scale {scale:.2e}");
    assert!(worst / scale < tol, "{what}: {:.2e}", worst / scale);
}

#[test]
fn rope_split_and_gate_match_the_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(3);
    let (rows, hd, n_rot, t, pos0) = (4usize, 64usize, 32usize, 3usize, 5usize);
    let src = rng.vec(t * rows * hd, 2.0);
    let cs = rng.vec(t * n_rot, 1.0);
    let stride = rows * hd;
    let dst = buf(&vk, &vec![0.0; (pos0 + t) * stride]);
    let (bs, bc) = (buf(&vk, &src), buf(&vk, &cs));
    let push = pc(&[
        rows as u32,
        hd as u32,
        n_rot as u32,
        stride as u32,
        pos0 as u32,
        t as u32,
    ]);
    let Some(out) = run(
        &vk,
        "rope_neox",
        &[&bs, &bc, &dst],
        &push,
        [(t * rows * hd).div_ceil(64) as u32, 1, 1],
        &[2],
    ) else {
        return;
    };
    let mut want = vec![0f32; (pos0 + t) * stride];
    for ti in 0..t {
        for r in 0..rows {
            for j in 0..hd {
                let at = ti * rows * hd + r * hd;
                let half = n_rot / 2;
                let v = if j < half {
                    src[at + j] * cs[ti * n_rot + 2 * j]
                        - src[at + j + half] * cs[ti * n_rot + 2 * j + 1]
                } else if j < n_rot {
                    let i = j - half;
                    src[at + i] * cs[ti * n_rot + 2 * i + 1] + src[at + j] * cs[ti * n_rot + 2 * i]
                } else {
                    src[at + j]
                };
                want[(pos0 + ti) * stride + r * hd + j] = v;
            }
        }
    }
    close(&out[0], &want, 1e-6, "rope");

    let (nh, hd2, t2) = (3usize, 16usize, 2usize);
    let qfull = rng.vec(t2 * nh * 2 * hd2, 1.0);
    let (bq, bo, bg) = (
        buf(&vk, &qfull),
        buf(&vk, &vec![0.0; t2 * nh * hd2]),
        buf(&vk, &vec![0.0; t2 * nh * hd2]),
    );
    let Some(out) = run(
        &vk,
        "attn_split",
        &[&bq, &bo, &bg],
        &pc(&[nh as u32, hd2 as u32, t2 as u32]),
        [(t2 * nh * hd2).div_ceil(64) as u32, 1, 1],
        &[1, 2],
    ) else {
        return;
    };
    for ti in 0..t2 {
        for h in 0..nh {
            for d in 0..hd2 {
                let base = (ti * nh + h) * 2 * hd2;
                assert_eq!(out[0][(ti * nh + h) * hd2 + d], qfull[base + d]);
                assert_eq!(out[1][(ti * nh + h) * hd2 + d], qfull[base + hd2 + d]);
            }
        }
    }

    let n = 1000usize;
    let (o, g) = (rng.vec(n, 2.0), rng.vec(n, 4.0));
    let (bo, bg) = (buf(&vk, &o), buf(&vk, &g));
    let Some(out) = run(
        &vk,
        "sigmoid_gate",
        &[&bo, &bg],
        &pc(&[n as u32]),
        [n.div_ceil(64) as u32, 1, 1],
        &[0],
    ) else {
        return;
    };
    let want: Vec<f32> = o
        .iter()
        .zip(&g)
        .map(|(&a, &b)| a * (1.0 / (1.0 + (-b).exp())))
        .collect();
    close(&out[0], &want, 1e-6, "sigmoid gate");
}

#[test]
fn the_delta_net_kernels_match_the_cpu_engine_over_a_chunk() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(17);
    let shape = LinearShape {
        conv_kernel: 4,
        head_dim: 128,
        n_k_heads: 2,
        n_v_heads: 4,
    };
    let (cd, nv, t) = (shape.conv_dim(), shape.n_v_heads, 5usize);
    let eps = 1e-6f32;
    // conv
    let w = rng.vec(cd * 4, 0.5);
    let qkv = rng.vec(t * cd, 1.0);
    let mut st = shape.new_state();
    st.conv = rng.vec(3 * cd, 1.0);
    let hist0 = st.conv.clone();
    let mut want_conv = vec![0f32; t * cd];
    // the history after each of the first t-1 rows: the rewind points of a verify window
    let mut want_hsnap = Vec::new();
    for ti in 0..t {
        conv_step(
            &shape,
            &mut st,
            &qkv[ti * cd..(ti + 1) * cd],
            &w,
            &mut want_conv[ti * cd..(ti + 1) * cd],
        );
        if ti + 1 < t {
            want_hsnap.extend_from_slice(&st.conv);
        }
    }
    let (bh, bq, bw, bo, bp) = (
        buf(&vk, &hist0),
        buf(&vk, &qkv),
        buf(&vk, &w),
        buf(&vk, &vec![0.0; t * cd]),
        buf(&vk, &vec![0.0; (t - 1) * 3 * cd]),
    );
    let Some(out) = run(
        &vk,
        "delta_conv",
        &[&bh, &bq, &bw, &bo, &bp],
        &pc(&[cd as u32, 4, t as u32, (t - 1) as u32]),
        [cd.div_ceil(64) as u32, 1, 1],
        &[0, 3, 4],
    ) else {
        return;
    };
    close(&out[0], &st.conv, 1e-6, "conv history");
    close(&out[1], &want_conv, 1e-5, "conv out");
    close(&out[2], &want_hsnap, 1e-6, "conv history rewind points");
    // gates
    let (braw, araw) = (rng.vec(t * nv, 3.0), rng.vec(t * nv, 3.0));
    let (dt, ag) = (
        rng.vec(nv, 1.0),
        rng.vec(nv, 1.0)
            .iter()
            .map(|v| -v.abs() - 0.1)
            .collect::<Vec<_>>(),
    );
    let (b0, b1, b2, b3, b4) = (
        buf(&vk, &braw),
        buf(&vk, &araw),
        buf(&vk, &dt),
        buf(&vk, &ag),
        buf(&vk, &vec![0.0; t * 2 * nv]),
    );
    let Some(out) = run(
        &vk,
        "delta_gates",
        &[&b0, &b1, &b2, &b3, &b4],
        &pc(&[nv as u32, t as u32]),
        [(t * nv).div_ceil(64) as u32, 1, 1],
        &[4],
    ) else {
        return;
    };
    let mut gb = vec![0f32; t * 2 * nv];
    for ti in 0..t {
        for h in 0..nv {
            let x = araw[ti * nv + h] + dt[h];
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            gb[ti * 2 * nv + h] = sp * ag[h];
            gb[ti * 2 * nv + nv + h] = 1.0 / (1.0 + (-braw[ti * nv + h]).exp());
        }
    }
    close(&out[0], &gb, 1e-5, "gates");
    // recurrence over the chunk
    let mut st2 = shape.new_state();
    st2.s = rng.vec(nv * 128 * 128, 0.1);
    let s0 = st2.s.clone();
    let mut want_o = vec![0f32; t * nv * 128];
    let mut want_ssnap = Vec::new();
    for ti in 0..t {
        let (g, beta) = (
            gb[ti * 2 * nv..][..nv].to_vec(),
            gb[ti * 2 * nv + nv..][..nv].to_vec(),
        );
        delta_step(
            &shape,
            &mut st2,
            &want_conv[ti * cd..(ti + 1) * cd],
            &g,
            &beta,
            eps,
            &mut want_o[ti * nv * 128..(ti + 1) * nv * 128],
        );
        if ti + 1 < t {
            want_ssnap.extend_from_slice(&st2.s);
        }
    }
    let (bs, bc, bg, bout, bp) = (
        buf(&vk, &s0),
        buf(&vk, &want_conv),
        buf(&vk, &gb),
        buf(&vk, &vec![0.0; t * nv * 128]),
        buf(&vk, &vec![0.0; (t - 1) * nv * 128 * 128]),
    );
    let Some(out) = run(
        &vk,
        "gdn",
        &[&bs, &bc, &bg, &bout, &bp],
        &pc(&[2, nv as u32, t as u32, eps.to_bits(), (t - 1) as u32]),
        [nv as u32, 1, 1],
        &[0, 3, 4],
    ) else {
        return;
    };
    close(&out[1], &want_o, 1e-4, "recurrence out");
    close(&out[0], &st2.s, 1e-4, "recurrence state");
    close(&out[2], &want_ssnap, 1e-4, "recurrence rewind points");
    // head norm: out = ((o * s) * norm) * act(z)
    let (o, z, nm) = (
        rng.vec(t * nv * 128, 1.0),
        rng.vec(t * nv * 128, 2.0),
        rng.vec(128, 1.0),
    );
    for silu in [1u32, 0] {
        let (bo, bz, bn, br) = (
            buf(&vk, &o),
            buf(&vk, &z),
            buf(&vk, &nm),
            buf(&vk, &vec![0.0; t * nv * 128]),
        );
        let Some(out) = run(
            &vk,
            "delta_head_gate",
            &[&bo, &bz, &bn, &br],
            &pc(&[silu, eps.to_bits()]),
            [(t * nv) as u32, 1, 1],
            &[3],
        ) else {
            return;
        };
        let mut want = vec![0f32; o.len()];
        for r in 0..t * nv {
            let row = &o[r * 128..(r + 1) * 128];
            let s = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / 128.0 + eps).sqrt();
            for j in 0..128 {
                let zv = z[r * 128 + j];
                let act = if silu != 0 {
                    zv / (1.0 + (-zv).exp())
                } else {
                    1.0 / (1.0 + (-zv).exp())
                };
                want[r * 128 + j] = ((row[j] * s) * nm[j]) * act;
            }
        }
        close(
            &out[0],
            &want,
            1e-5,
            if silu != 0 {
                "head gate (silu)"
            } else {
                "head gate (sigmoid)"
            },
        );
    }
}

/// The gated head norm folded into the recurrence's epilogue is `gdn` then `delta_head_gate`, bit for bit (rows, state and the normed rows).
#[test]
fn gdn_gate_is_bit_identical_to_gdn_then_the_head_gate() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(77);
    let eps = 1e-6f32;
    for (n_k, nv, t) in [(2usize, 4usize, 1usize), (2, 6, 3), (4, 8, 8)] {
        let cstride = 2 * n_k * 128 + nv * 128;
        let s0 = rng.vec(nv * 128 * 128, 0.3);
        let conv = rng.vec(t * cstride, 1.0);
        let gb: Vec<f32> = (0..t * 2 * nv)
            .map(|i| {
                if i % (2 * nv) < nv {
                    -0.5 + 0.2 * rng.unit()
                } else {
                    0.5 + 0.4 * rng.unit()
                }
            })
            .collect();
        let (z, nm) = (rng.vec(t * nv * 128, 2.0), rng.vec(128, 1.0));
        let snaps = vec![0.0; t.saturating_sub(1).max(1) * nv * 128 * 128];
        let push = pc(&[
            n_k as u32,
            nv as u32,
            t as u32,
            eps.to_bits(),
            t.saturating_sub(1) as u32,
        ]);
        let groups = [nv as u32, 1, 1];
        // reference: the recurrence, then the head norm over its rows
        let (bs, bc, bg, bo, bp) = (
            buf(&vk, &s0),
            buf(&vk, &conv),
            buf(&vk, &gb),
            buf(&vk, &vec![0.0; t * nv * 128]),
            buf(&vk, &snaps),
        );
        let Some(a) = run(
            &vk,
            "gdn",
            &[&bs, &bc, &bg, &bo, &bp],
            &push,
            groups,
            &[0, 3],
        ) else {
            return;
        };
        let (bo2, bz, bn, br) = (
            buf(&vk, &a[1]),
            buf(&vk, &z),
            buf(&vk, &nm),
            buf(&vk, &vec![0.0; t * nv * 128]),
        );
        let Some(h) = run(
            &vk,
            "delta_head_gate",
            &[&bo2, &bz, &bn, &br],
            &pc(&[1, eps.to_bits()]),
            [(t * nv) as u32, 1, 1],
            &[3],
        ) else {
            return;
        };
        // fused
        let (bs, bc, bg, bo, bp) = (
            buf(&vk, &s0),
            buf(&vk, &conv),
            buf(&vk, &gb),
            buf(&vk, &vec![0.0; t * nv * 128]),
            buf(&vk, &snaps),
        );
        let (bz, bn, br) = (
            buf(&vk, &z),
            buf(&vk, &nm),
            buf(&vk, &vec![0.0; t * nv * 128]),
        );
        let Some(f) = run(
            &vk,
            "gdn_gate",
            &[&bs, &bc, &bg, &bo, &bp, &bz, &bn, &br],
            &push,
            groups,
            &[0, 3, 7],
        ) else {
            return;
        };
        assert!(a[0] == f[0], "n_v {nv} t {t}: state differs");
        assert!(a[1] == f[1], "n_v {nv} t {t}: raw rows differ");
        assert!(h[0] == f[2], "n_v {nv} t {t}: normed rows differ");
    }
}

#[test]
fn prompt_attention_matches_a_cpu_softmax_over_the_cache() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(31);
    // (n_head, n_kv, hd, pos0, T): a history, chunk boundaries across 256-cell groups
    for (n_head, n_kv, hd, pos0, t) in [
        (8usize, 2usize, 64usize, 0usize, 5usize),
        (6, 2, 256, 300, 4),
        (4, 1, 128, 250, 9),
    ] {
        let cells = pos0 + t;
        let q = rng.vec(t * n_head * hd, 1.0);
        let k = rng.vec(cells * n_kv * hd, 1.0);
        let v = rng.vec(cells * n_kv * hd, 1.0);
        let scale = 1.0 / (hd as f32).sqrt();
        let (bq, bk, bv, bo) = (
            buf(&vk, &q),
            buf(&vk, &k),
            buf(&vk, &v),
            buf(&vk, &vec![0.0; t * n_head * hd]),
        );
        let push: Vec<u8> = [
            n_head as u32,
            n_kv as u32,
            hd as u32,
            pos0 as u32,
            scale.to_bits(),
            t as u32,
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        let Some(out) = run(
            &vk,
            "attention_prompt",
            &[&bq, &bk, &bv, &bo],
            &push,
            [n_head as u32, t as u32, 1],
            &[3],
        ) else {
            return;
        };
        let mut want = vec![0f32; t * n_head * hd];
        let g = n_head / n_kv;
        for ti in 0..t {
            for h in 0..n_head {
                let kvh = h / g;
                let n = pos0 + ti + 1;
                let sc: Vec<f64> = (0..n)
                    .map(|c| {
                        (0..hd)
                            .map(|d| {
                                f64::from(q[(ti * n_head + h) * hd + d])
                                    * f64::from(k[(c * n_kv + kvh) * hd + d])
                            })
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let mx = sc.iter().fold(f64::MIN, |a, &b| a.max(b));
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let tot: f64 = ex.iter().sum();
                for d in 0..hd {
                    let o: f64 = (0..n)
                        .map(|c| ex[c] * f64::from(v[(c * n_kv + kvh) * hd + d]))
                        .sum();
                    want[(ti * n_head + h) * hd + d] = (o / tot) as f32;
                }
            }
        }
        close(
            &out[0],
            &want,
            1e-5,
            &format!("attention heads {n_head}/{n_kv} hd {hd} pos0 {pos0} T {t}"),
        );
    }
}

#[test]
fn the_cooperative_matrix_attention_matches_a_cpu_softmax() {
    let Some(vk) = device() else { return };
    let (Some(s_pack), Some(s_att), Some(s_unpack), Some(s_part), Some(s_merge)) = (
        shader("q_pack"),
        shader("attention_coop"),
        shader("attn_unpack"),
        shader("attention_coop_part"),
        shader("attention_coop_merge"),
    ) else {
        return;
    };
    let p_pack = vk.pipeline(s_pack, 2, 20, None).expect("q_pack");
    let p_att = vk.pipeline(s_att, 4, 32, Some(32)).expect("attention_coop");
    let p_part = vk
        .pipeline(s_part, 5, 32, Some(32))
        .expect("attention_coop_part");
    let p_merge = vk
        .pipeline(s_merge, 3, 12, None)
        .expect("attention_coop_merge");
    let p_unpack = vk.pipeline(s_unpack, 3, 20, None).expect("attn_unpack");
    let mut rng = Rng(77);
    let (n_head, n_kv, hd) = (24usize, 4usize, 256usize);
    let g = n_head / n_kv;
    // (pos0, T, splits): short, ragged row counts, a history across 32-cell blocks, a full chunk; splits > 1 runs the cell-range kernel
    // and the merge (ranges that end mid-block, rows whose causal limit falls inside a range, a range past a row's cells)
    for (pos0, t, ns) in [
        (0usize, 5usize, 1usize),
        (0, 11, 1),
        (300, 70, 1),
        (37, 64, 1),
        (700, 256, 1),
        (700, 256, 3),
        (2500, 64, 4),
        (100, 9, 5),
    ] {
        let cells = pos0 + t;
        let r = t * g;
        let rpad = r.div_ceil(128) * 128;
        let q = rng.vec(t * n_head * hd, 1.0);
        let k = rng.vec(cells * n_kv * hd, 1.0);
        let v = rng.vec(cells * n_kv * hd, 1.0);
        let gate = vec![40.0f32; t * n_head * hd];
        let (bq, bk, bv, bgate) = (buf(&vk, &q), buf(&vk, &k), buf(&vk, &v), buf(&vk, &gate));
        let bqg = vk.buffer((n_kv * rpad * hd * 2) as u64).expect("qg");
        let bog = vk.buffer((n_kv * rpad * hd * 4) as u64).expect("og");
        let batt = buf(&vk, &vec![0.0; t * n_head * hd]);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rec = vk.record().expect("record");
        let pk = pc(&[n_head as u32, n_kv as u32, hd as u32, t as u32, rpad as u32]);
        vk.dispatch(
            &mut rec,
            &p_pack,
            &[Bind::all(&bq), Bind::all(&bqg)],
            &pk,
            [(n_kv * rpad * hd).div_ceil(256) as u32, 1, 1],
        )
        .expect("pack");
        vk.barrier(&mut rec);
        let split = (pos0 + t).div_ceil(ns).next_multiple_of(32);
        let pa = pc(&[
            n_head as u32,
            n_kv as u32,
            pos0 as u32,
            t as u32,
            r as u32,
            rpad as u32,
            scale.to_bits(),
            if ns > 1 { split as u32 } else { 0 },
        ]);
        // the partial buffers live until the submission below
        let bpart = vk.buffer((ns * n_kv * rpad * hd * 4) as u64).expect("part");
        let bml = vk.buffer((ns * n_kv * rpad * 8) as u64).expect("ml");
        if ns == 1 {
            vk.dispatch(
                &mut rec,
                &p_att,
                &[
                    Bind::all(&bqg),
                    Bind::all(&bk),
                    Bind::all(&bv),
                    Bind::all(&bog),
                ],
                &pa,
                [n_kv as u32, (rpad / 128) as u32, 1],
            )
            .expect("attention");
        } else {
            vk.dispatch(
                &mut rec,
                &p_part,
                &[
                    Bind::all(&bqg),
                    Bind::all(&bk),
                    Bind::all(&bv),
                    Bind::all(&bpart),
                    Bind::all(&bml),
                ],
                &pa,
                [n_kv as u32, (rpad / 128) as u32, ns as u32],
            )
            .expect("attention part");
            vk.barrier(&mut rec);
            vk.dispatch(
                &mut rec,
                &p_merge,
                &[Bind::all(&bpart), Bind::all(&bml), Bind::all(&bog)],
                &pc(&[n_kv as u32, rpad as u32, ns as u32]),
                [n_kv as u32, rpad as u32, 1],
            )
            .expect("attention merge");
        }
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &p_unpack,
            &[Bind::all(&bog), Bind::all(&bgate), Bind::all(&batt)],
            &pk,
            [(t * n_head * hd).div_ceil(256) as u32, 1, 1],
        )
        .expect("unpack");
        vk.finish(&rec).expect("finish");
        vk.submit(&rec).expect("submit");
        vk.free_recorder(rec);
        let got = floats(
            &vk.download(&batt, (t * n_head * hd * 4) as u64)
                .expect("download"),
        );
        let mut want = vec![0f32; t * n_head * hd];
        for ti in 0..t {
            for h in 0..n_head {
                let kvh = h / g;
                let n = pos0 + ti + 1;
                let sc: Vec<f64> = (0..n)
                    .map(|c| {
                        (0..hd)
                            .map(|d| {
                                f64::from(q[(ti * n_head + h) * hd + d])
                                    * f64::from(k[(c * n_kv + kvh) * hd + d])
                            })
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let mx = sc.iter().fold(f64::MIN, |a, &b| a.max(b));
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let tot: f64 = ex.iter().sum();
                for d in 0..hd {
                    let o: f64 = (0..n)
                        .map(|c| ex[c] * f64::from(v[(c * n_kv + kvh) * hd + d]))
                        .sum();
                    want[(ti * n_head + h) * hd + d] = (o / tot) as f32;
                }
            }
        }
        close(
            &got,
            &want,
            5e-3,
            &format!("coop attention pos0 {pos0} T {t}"),
        );
        for b in [bq, bk, bv, bgate, bqg, bog, batt] {
            vk.free_buffer(b);
        }
    }
    vk.free_pipeline(p_pack);
    vk.free_pipeline(p_att);
    vk.free_pipeline(p_unpack);
}

#[test]
fn split_attention_matches_a_cpu_softmax_and_a_row_ignores_the_others() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(77);
    // (n_head, n_kv, hd, pos0, T), six heads per KV head, hd 256: one split, several, a row ending on a split edge, a window across one
    for (n_head, n_kv, hd, pos0, t) in [
        (6usize, 1usize, 256usize, 10usize, 1usize),
        (12, 2, 256, 1300, 1),
        (24, 4, 256, 1300, 4),
        (12, 2, 256, 509, 5),
        (6, 1, 256, 511, 8),
    ] {
        let cells = pos0 + t;
        let ns_max = cells.div_ceil(512) + 1;
        let q = rng.vec(t * n_head * hd, 1.0);
        let k = rng.vec(cells * n_kv * hd, 1.0);
        let v = rng.vec(cells * n_kv * hd, 1.0);
        let scale = 1.0 / (hd as f32).sqrt();
        let words = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let attend = |q: &[f32], rows: usize, p0: usize| -> Vec<f32> {
            let (bq, bk, bv, bp, bo) = (
                buf(&vk, q),
                buf(&vk, &k),
                buf(&vk, &v),
                buf(&vk, &vec![0.0; rows * n_head * ns_max * (hd + 2)]),
                buf(&vk, &vec![0.0; rows * n_head * hd]),
            );
            let ns = (p0 + rows).div_ceil(512);
            let push = words(&[
                n_head as u32,
                n_kv as u32,
                hd as u32,
                p0 as u32,
                scale.to_bits(),
                rows as u32,
                ns_max as u32,
            ]);
            run(
                &vk,
                "attention_split",
                &[&bq, &bk, &bv, &bp],
                &push,
                [n_kv as u32, rows as u32, ns as u32],
                &[],
            )
            .expect("split shader");
            let push = words(&[n_head as u32, hd as u32, p0 as u32, ns_max as u32]);
            run(
                &vk,
                "attention_merge",
                &[&bp, &bo],
                &push,
                [n_head as u32, rows as u32, 1],
                &[1],
            )
            .expect("merge shader")
            .remove(0)
        };
        let got = attend(&q, t, pos0);
        let g = n_head / n_kv;
        let mut want = vec![0f32; t * n_head * hd];
        for ti in 0..t {
            for h in 0..n_head {
                let kvh = h / g;
                let n = pos0 + ti + 1;
                let sc: Vec<f64> = (0..n)
                    .map(|c| {
                        (0..hd)
                            .map(|d| {
                                f64::from(q[(ti * n_head + h) * hd + d])
                                    * f64::from(k[(c * n_kv + kvh) * hd + d])
                            })
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let mx = sc.iter().fold(f64::MIN, |a, &b| a.max(b));
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let tot: f64 = ex.iter().sum();
                for d in 0..hd {
                    let a: f64 = (0..n)
                        .map(|c| ex[c] * f64::from(v[(c * n_kv + kvh) * hd + d]))
                        .sum();
                    want[(ti * n_head + h) * hd + d] = (a / tot) as f32;
                }
            }
        }
        close(
            &got,
            &want,
            2e-4,
            &format!("split attention {n_head}/{n_kv}/{hd} pos0 {pos0} T {t}"),
        );
        // the last row alone gives the same bits as inside the window
        if t > 1 {
            let last = (t - 1) * n_head * hd;
            let alone = attend(&q[last..], 1, pos0 + t - 1);
            assert_eq!(
                &got[last..],
                &alone[..],
                "a window row equals the single step"
            );
        }
    }
}

/// One dispatch of a sequence: the pipeline name, the indices of its buffers, the push constants and the group counts.
type Step<'a> = (&'a str, &'a [usize], Vec<u8>, [u32; 3]);

/// Runs `dispatches` (pipeline name, buffer indices into `bufs`, push, groups) in order with a barrier after each, then reads buffer `read`.
fn run_seq(
    vk: &Vulkan,
    bufs: &[&Buffer],
    dispatches: &[Step<'_>],
    read: &[usize],
) -> Option<Vec<Vec<f32>>> {
    let mut pipes = Vec::new();
    for (name, ids, push, _) in dispatches {
        let spv = shader(name)?;
        pipes.push(
            vk.pipeline(spv, ids.len() as u32, push.len() as u32, None)
                .expect("pipeline"),
        );
    }
    let mut rec = vk.record().expect("rec");
    for ((_, ids, push, groups), pipe) in dispatches.iter().zip(&pipes) {
        let binds: Vec<Bind<'_>> = ids.iter().map(|&i| Bind::all(bufs[i])).collect();
        vk.dispatch(&mut rec, pipe, &binds, push, *groups)
            .expect("dispatch");
        vk.barrier(&mut rec);
    }
    vk.finish(&rec).expect("finish");
    vk.submit(&rec).expect("submit");
    let out = read
        .iter()
        .map(|&i| floats(&vk.download(bufs[i], bufs[i].size()).expect("download")))
        .collect();
    vk.free_recorder(rec);
    for p in pipes {
        vk.free_pipeline(p);
    }
    Some(out)
}

/// The token-parallel conv of a prompt chunk (`delta_conv_par`: one thread per (channel, token) reading the history or the chunk's own
/// rows, then `delta_conv_hist`: the new history) is bit-identical to the sequential `delta_conv` (no rewind points) and to the CPU engine.
#[test]
fn the_parallel_conv_equals_the_sequential_conv_on_a_chunk() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(23);
    let shape = LinearShape {
        conv_kernel: 4,
        head_dim: 128,
        n_k_heads: 2,
        n_v_heads: 4,
    };
    let cd = shape.conv_dim();
    for t in [3usize, 4, 70, 256] {
        let w = rng.vec(cd * 4, 0.5);
        let qkv = rng.vec(t * cd, 1.0);
        let hist0 = rng.vec(3 * cd, 1.0);
        let mut st = shape.new_state();
        st.conv = hist0.clone();
        let mut want = vec![0f32; t * cd];
        for ti in 0..t {
            conv_step(
                &shape,
                &mut st,
                &qkv[ti * cd..(ti + 1) * cd],
                &w,
                &mut want[ti * cd..(ti + 1) * cd],
            );
        }
        let snap = buf(&vk, &[0.0]);
        let (h1, o1) = (buf(&vk, &hist0), buf(&vk, &vec![0.0; t * cd]));
        let (h2, o2) = (buf(&vk, &hist0), buf(&vk, &vec![0.0; t * cd]));
        let (bq, bw) = (buf(&vk, &qkv), buf(&vk, &w));
        let bufs = [&h1, &bq, &bw, &o1, &snap, &h2, &o2];
        let Some(seq) = run_seq(
            &vk,
            &bufs,
            &[(
                "delta_conv",
                &[0, 1, 2, 3, 4],
                pc(&[cd as u32, 4, t as u32, 0]),
                [cd.div_ceil(64) as u32, 1, 1],
            )],
            &[0, 3],
        ) else {
            return;
        };
        let Some(par) = run_seq(
            &vk,
            &bufs,
            &[
                (
                    "delta_conv_par",
                    &[5, 1, 2, 6],
                    pc(&[cd as u32, 4, t as u32]),
                    [cd.div_ceil(64) as u32, t as u32, 1],
                ),
                (
                    "delta_conv_hist",
                    &[5, 1],
                    pc(&[cd as u32, 4, t as u32]),
                    [cd.div_ceil(64) as u32, 1, 1],
                ),
            ],
            &[5, 6],
        ) else {
            return;
        };
        let same = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(
            same(&seq[1], &par[1]),
            "t {t}: conv out differs from the sequential kernel"
        );
        assert!(
            same(&seq[0], &par[0]),
            "t {t}: history differs from the sequential kernel"
        );
        close(&par[1], &want, 1e-5, "parallel conv out vs CPU");
        close(&par[0], &st.conv, 1e-6, "parallel conv history vs CPU");
        eprintln!("parallel conv t {t}: bit-identical to the sequential kernel");
    }
}

/// `matvec_f32_t_r4` (four weight rows per workgroup, one read of the activation row) is bit-identical to `matvec_f32_t` and close to f64.
#[test]
fn the_four_row_f32_matvec_equals_the_one_row_kernel() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(41);
    for (n, k, t) in [
        (48usize, 5120usize, 1usize),
        (48, 5120, 7),
        (48, 5120, 256),
        (8, 512, 33),
    ] {
        let w = rng.vec(n * k, 0.1);
        let x = rng.vec(t * k, 1.0);
        let (bw, bx) = (buf(&vk, &w), buf(&vk, &x));
        let (y1, y4) = (buf(&vk, &vec![0.0; t * n]), buf(&vk, &vec![0.0; t * n]));
        let bufs = [&bw, &bx, &y1, &y4];
        let push = pc(&[n as u32, k as u32, t as u32]);
        let Some(out) = run_seq(
            &vk,
            &bufs,
            &[
                (
                    "matvec_f32_t",
                    &[0, 1, 2],
                    push.clone(),
                    [n as u32, t as u32, 1],
                ),
                (
                    "matvec_f32_t_r4",
                    &[0, 1, 3],
                    push,
                    [(n / 4) as u32, t as u32, 1],
                ),
            ],
            &[2, 3],
        ) else {
            return;
        };
        assert!(
            out[0]
                .iter()
                .zip(&out[1])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "n {n} k {k} t {t}: the four-row kernel differs from the one-row kernel"
        );
        let want: Vec<f32> = (0..t * n)
            .map(|i| {
                let (ti, r) = (i / n, i % n);
                (0..k)
                    .map(|c| f64::from(w[r * k + c]) * f64::from(x[ti * k + c]))
                    .sum::<f64>() as f32
            })
            .collect();
        close(&out[1], &want, 1e-4, "four-row f32 matvec vs f64");
        eprintln!(
            "f32 matvec n {n} k {k} t {t}: four-row kernel bit-identical to the one-row kernel"
        );
    }
}

/// `gdn_norm` (the q/k L2 normalisation of every token of a chunk, in parallel) followed by `gdn_pre` (the recurrence reading the normalised
/// rows, one barrier per token) is bit-identical to the sequential `gdn` kernel (outputs and final state), no rewind points.
#[test]
fn the_prenormalised_recurrence_equals_the_sequential_one() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(53);
    let (nk, nv, eps) = (2usize, 4usize, 1e-6f32);
    let cstride = 2 * nk * 128 + nv * 128;
    for t in [1usize, 9, 70, 256] {
        let conv = rng.vec(t * cstride, 1.0);
        let gb: Vec<f32> = (0..t * 2 * nv)
            .map(|i| {
                if i % (2 * nv) < nv {
                    -rng.unit().abs()
                } else {
                    0.5 + 0.5 * rng.unit()
                }
            })
            .collect();
        let s0 = rng.vec(nv * 128 * 128, 0.1);
        let (s1, s2) = (buf(&vk, &s0), buf(&vk, &s0));
        let (bc, bg) = (buf(&vk, &conv), buf(&vk, &gb));
        let (o1, o2) = (
            buf(&vk, &vec![0.0; t * nv * 128]),
            buf(&vk, &vec![0.0; t * nv * 128]),
        );
        let snap = buf(&vk, &[0.0]);
        let nrm = buf(&vk, &vec![0.0; t * nk * 2 * 128]);
        let bufs = [&s1, &bc, &bg, &o1, &snap, &s2, &o2, &nrm];
        let push = pc(&[nk as u32, nv as u32, t as u32, eps.to_bits(), 0]);
        let Some(seq) = run_seq(
            &vk,
            &bufs,
            &[("gdn", &[0, 1, 2, 3, 4], push.clone(), [nv as u32, 1, 1])],
            &[0, 3],
        ) else {
            return;
        };
        let Some(pre) = run_seq(
            &vk,
            &bufs,
            &[
                ("gdn_norm", &[1, 7], push.clone(), [nk as u32, t as u32, 1]),
                ("gdn_pre", &[5, 7, 1, 2, 6], push, [nv as u32, 1, 1]),
            ],
            &[5, 6],
        ) else {
            return;
        };
        // the chunk kernel splits every state row over four lanes (a shorter dependent chain per token), so its dot products sum in a
        // different order than the sequential kernel's: equal up to float rounding, not bit for bit
        let worst = |a: &[f32], b: &[f32]| {
            let scale = b.iter().fold(1e-6f32, |m, x| m.max(x.abs()));
            a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
        };
        let (wo, ws) = (worst(&pre[1], &seq[1]), worst(&pre[0], &seq[0]));
        assert!(wo < 2e-5, "t {t}: outputs differ by {wo:e}");
        assert!(ws < 2e-5, "t {t}: final state differs by {ws:e}");
        eprintln!("recurrence t {t}: outputs {wo:e}, state {ws:e} (relative to the largest value)");
    }
}
