//! Q8_K activation quantisation rust-gpu kernels against a CPU reference and against each other.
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
use strata_vulkan::{Bind, Buffer, Vulkan, rust_shader, shader};

fn dispatch_named(
    vk: &Vulkan,
    name: &str,
    entry: &str,
    spv: &[u8],
    sg: Option<u32>,
    bufs: &[&Buffer],
    push: &[u8],
    groups: [u32; 3],
) -> Vec<Vec<u8>> {
    let pipe = vk
        .pipeline_named(entry, spv, bufs.len() as u32, push.len() as u32, sg)
        .expect("pipeline");
    let binds: Vec<_> = bufs.iter().map(|b| Bind::all(b)).collect();
    let mut rec = vk.record().unwrap();
    vk.dispatch(&mut rec, &pipe, &binds, push, groups).unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let out = bufs
        .iter()
        .map(|b| vk.download(b, b.size()).unwrap())
        .collect();
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    let _ = name;
    out
}

fn dispatch(
    vk: &Vulkan,
    name: &str,
    bufs: &[&Buffer],
    push: &[u8],
    groups: [u32; 3],
) -> Vec<Vec<u8>> {
    let spv = rust_shader(name).unwrap_or_else(|| panic!("rust shader {name}"));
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
        .map(|b| vk.download(b, b.size()).unwrap())
        .collect();
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    out
}

fn round_even(x: f32) -> f32 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 {
        f + 1.0
    } else if d < 0.5 {
        f
    } else if (f as i32) & 1 == 0 {
        f
    } else {
        f + 1.0
    }
}

fn cpu_q8k(x: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let nb = x.len() / 256;
    let mut qa = vec![0u32; nb * 64];
    let mut da = vec![0f32; nb];
    for b in 0..nb {
        let block = &x[b * 256..(b + 1) * 256];
        let mut best = 0usize;
        for i in 1..256 {
            if block[i].abs() > block[best].abs() {
                best = i;
            }
        }
        let amax = block[best].abs();
        let (isc, d) = if amax > 0.0 {
            let isc = -127.0f32 / block[best];
            (isc, 1.0 / isc)
        } else {
            (0.0, 0.0)
        };
        da[b] = d;
        for lane in 0..64 {
            let mut word = 0u32;
            for k in 0..4 {
                let q = if isc != 0.0 {
                    round_even(isc * block[lane * 4 + k]).clamp(-127.0, 127.0)
                } else {
                    0.0
                };
                word |= ((q as i32 as u32) & 0xFF) << (8 * k);
            }
            qa[b * 64 + lane] = word;
        }
    }
    (qa, da)
}

// covers S19-R022
#[test]
fn quant_q8_k_matches_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(909);
    for (nb, zero_block) in [(1usize, false), (3, false), (2, true)] {
        let mut x: Vec<f32> = (0..nb * 256).map(|_| rng.unit() * 3.0).collect();
        if zero_block {
            x[256..512].fill(0.0);
        }
        let bx = buf(&vk, &x);
        let bq = vk.buffer((nb * 64 * 4) as u64).unwrap();
        let bd = vk.buffer((nb * 4) as u64).unwrap();
        let mut push = Vec::new();
        push.extend_from_slice(&(nb as u32).to_le_bytes());
        push.extend_from_slice(&[0u8; 12]);
        let out = dispatch(
            &vk,
            "q8k::quant_q8_k",
            &[&bx, &bq, &bd],
            &push,
            [nb as u32, 1, 1],
        );
        let qa: Vec<u32> = out[1]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let da = floats(&out[2]);
        let (wqa, wda) = cpu_q8k(&x);
        assert_eq!(qa, wqa, "qa nb={nb} zero={zero_block}");
        for i in 0..nb {
            let d = (da[i] - wda[i]).abs() / wda[i].abs().max(1e-6);
            assert!(
                d < 1e-5,
                "da[{i}] nb={nb}: got {} want {} (rel {d})",
                da[i],
                wda[i]
            );
        }
        vk.free_buffer(bx);
        vk.free_buffer(bq);
        vk.free_buffer(bd);
    }
}

// covers S19-R028
#[test]
fn swiglu_quant_k_matches_cpu_silu_and_quant_q8_k() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(919);
    let nb = 2usize;
    let n = nb * 256;
    let g: Vec<f32> = (0..n).map(|_| rng.unit() * 2.5).collect();
    let u: Vec<f32> = (0..n).map(|_| rng.unit() * 2.0).collect();
    let bg = buf(&vk, &g);
    let bu = buf(&vk, &u);
    let bact = vk.buffer((n * 4) as u64).unwrap();
    let bq1 = vk.buffer((nb * 64 * 4) as u64).unwrap();
    let bd1 = vk.buffer((nb * 4) as u64).unwrap();
    let mut push = Vec::new();
    push.extend_from_slice(&(nb as u32).to_le_bytes());
    push.extend_from_slice(&[0u8; 12]);
    let out = dispatch(
        &vk,
        "q8k::swiglu_quant_k",
        &[&bg, &bu, &bact, &bq1, &bd1],
        &push,
        [nb as u32, 1, 1],
    );
    let act = floats(&out[2]);
    // Act matches silu(g) * u (device exp vs libm: a few ulp).
    for i in 0..n {
        let want = (g[i] / (1.0 + (-g[i]).exp())) * u[i];
        assert!(
            (act[i] - want).abs() / want.abs().max(1e-2) < 1e-4,
            "act[{i}] {} vs {want}",
            act[i]
        );
    }
    // Its quant output equals quant_q8_k of the same act values.
    let ba = buf(&vk, &act);
    let bq2 = vk.buffer((nb * 64 * 4) as u64).unwrap();
    let bd2 = vk.buffer((nb * 4) as u64).unwrap();
    let out2 = dispatch(
        &vk,
        "q8k::quant_q8_k",
        &[&ba, &bq2, &bd2],
        &push,
        [nb as u32, 1, 1],
    );
    assert_eq!(out[3], out2[1], "qa");
    assert_eq!(out[4], out2[2], "da");
    for b in [bg, bu, bact, bq1, bd1, ba, bq2, bd2] {
        vk.free_buffer(b);
    }
}

#[test]
fn quant_q8_k_fast_is_bit_identical() {
    let Some(vk) = device() else { return };
    let Some(spv) = shader("quant_q8_k_fast") else {
        eprintln!("SKIP: quant_q8_k_fast shader not built");
        return;
    };
    let mut rng = Rng(0x9093);
    let nb = 5usize;
    let mut x: Vec<f32> = (0..nb * 256).map(|_| rng.unit() * 4.0).collect();
    x[256..512].fill(0.0);
    // A tie for the max absolute value: the lower index must win.
    x[512] = 2.5;
    x[512 + 200] = -2.5;
    let bx = buf(&vk, &x);
    let bq1 = vk.buffer((nb * 64 * 4) as u64).unwrap();
    let bd1 = vk.buffer((nb * 4) as u64).unwrap();
    let bq2 = vk.buffer((nb * 64 * 4) as u64).unwrap();
    let bd2 = vk.buffer((nb * 4) as u64).unwrap();
    let push = pc(&[nb as u32, 0, 0, 0]);
    let a = dispatch(
        &vk,
        "q8k::quant_q8_k",
        &[&bx, &bq1, &bd1],
        &push,
        [nb as u32, 1, 1],
    );
    let b = dispatch_named(
        &vk,
        "quant_q8_k_fast",
        "main",
        spv,
        Some(32),
        &[&bx, &bq2, &bd2],
        &push,
        [nb as u32, 1, 1],
    );
    assert_eq!(a[1], b[1], "qa");
    assert_eq!(a[2], b[2], "da");
    vk.free_buffer(bx);
    for b in [bq1, bd1, bq2, bd2] {
        vk.free_buffer(b);
    }
}

#[test]
fn quant_q8_0_fast_is_bit_identical() {
    let Some(vk) = device() else { return };
    let Some(spv) = shader("quant_q8_0_fast") else {
        eprintln!("SKIP: quant_q8_0_fast shader not built");
        return;
    };
    let mut rng = Rng(1939);
    let mut x: Vec<f32> = (0..32 * 9).map(|_| rng.unit() * 6.0).collect();
    x[32..64].fill(0.0);
    x[64..96].fill(-0.0);
    let edge = [1e-30, -1e-30, 1e30, -1e30, 0.0, 1.0, -1.0, 0.5];
    for i in 0..32 {
        x[96 + i] = edge[i % 8];
    }
    let nb = x.len() / 32;
    let bx = buf(&vk, &x);
    let bq1 = vk.buffer((nb * 8 * 4) as u64).unwrap();
    let bd1 = vk.buffer((nb * 4) as u64).unwrap();
    let bq2 = vk.buffer((nb * 8 * 4) as u64).unwrap();
    let bd2 = vk.buffer((nb * 4) as u64).unwrap();
    let mut push = Vec::new();
    push.extend_from_slice(&(nb as u32).to_le_bytes());
    push.extend_from_slice(&[0u8; 12]);
    let a = dispatch(
        &vk,
        "q8k::quant_q8_0",
        &[&bx, &bq1, &bd1],
        &push,
        [nb as u32, 1, 1],
    );
    let b = dispatch_named(
        &vk,
        "quant_q8_0_fast",
        "main",
        spv,
        Some(32),
        &[&bx, &bq2, &bd2],
        &push,
        [(nb as u32).div_ceil(8), 1, 1],
    );
    assert_eq!(a[1], b[1], "packed words");
    assert_eq!(a[2], b[2], "scales");
    vk.free_buffer(bx);
    for b in [bq1, bd1, bq2, bd2] {
        vk.free_buffer(b);
    }
}

#[test]
fn quant_f16_dequantises_q8_0_and_q8_k() {
    let Some(vk) = device() else { return };
    let Some(spv) = shader("quant_f16") else {
        eprintln!("SKIP: quant_f16 shader not built");
        return;
    };
    let mut rng = Rng(0x1938);
    // Q8_0: 9 blocks so the second workgroup has one active block.
    let x: Vec<f32> = (0..9 * 32).map(|_| rng.unit() * 3.0).collect();
    let blocks0 = strata_engine::quant::quantize_q8_0(&x);
    let mut qa = Vec::new();
    let mut da = Vec::new();
    let mut want = Vec::new();
    for b in &blocks0 {
        for w in 0..8 {
            let mut bytes = [0u8; 4];
            for j in 0..4 {
                bytes[j] = b.qs[w * 4 + j] as u8;
            }
            qa.extend_from_slice(&u32::from_le_bytes(bytes).to_le_bytes());
        }
        let d = strata_gguf::f16_to_f32(b.d);
        da.push(d);
        for &q in &b.qs {
            want.extend_from_slice(&strata_gguf::f32_to_f16(d * f32::from(q)).to_le_bytes());
        }
    }
    let bq = vk.buffer(qa.len() as u64).unwrap();
    let bd = vk.buffer((da.len() * 4) as u64).unwrap();
    let bx = vk.buffer(want.len() as u64).unwrap();
    vk.upload(&bq, &qa).unwrap();
    vk.upload(
        &bd,
        &da.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    let push = pc(&[blocks0.len() as u32, 0, 0, 0]);
    dispatch_named(
        &vk,
        "quant_f16",
        "main",
        spv,
        None,
        &[&bq, &bd, &bx],
        &push,
        [(blocks0.len() as u32).div_ceil(8), 1, 1],
    );
    let got = vk.download(&bx, want.len() as u64).unwrap();
    assert_eq!(got, want, "Q8_0 f16 dequant");
    for b in [bq, bd, bx] {
        vk.free_buffer(b);
    }

    // Q8_K: 2 blocks of 256.
    let xk: Vec<f32> = (0..2 * 256).map(|_| rng.unit() * 5.0).collect();
    let blocksk = strata_engine::quant::quantize_q8_k(&xk);
    let mut qa = Vec::new();
    let mut da = Vec::new();
    let mut want = Vec::new();
    for b in &blocksk {
        for w in 0..64 {
            let mut bytes = [0u8; 4];
            for j in 0..4 {
                bytes[j] = b.qs[w * 4 + j] as u8;
            }
            qa.extend_from_slice(&u32::from_le_bytes(bytes).to_le_bytes());
        }
        da.push(b.d);
        for &q in &b.qs {
            want.extend_from_slice(&strata_gguf::f32_to_f16(b.d * f32::from(q)).to_le_bytes());
        }
    }
    let bq = vk.buffer(qa.len() as u64).unwrap();
    let bd = vk.buffer((da.len() * 4) as u64).unwrap();
    let bx = vk.buffer(want.len() as u64).unwrap();
    vk.upload(&bq, &qa).unwrap();
    vk.upload(
        &bd,
        &da.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    let push = pc(&[blocksk.len() as u32, 1, 0, 0]);
    dispatch_named(
        &vk,
        "quant_f16",
        "main",
        spv,
        None,
        &[&bq, &bd, &bx],
        &push,
        [blocksk.len() as u32, 1, 1],
    );
    let got = vk.download(&bx, want.len() as u64).unwrap();
    assert_eq!(got, want, "Q8_K f16 dequant");
    for b in [bq, bd, bx] {
        vk.free_buffer(b);
    }
}

// covers S19-R003
#[test]
fn quant_q8_0_matches_cpu() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(929);
    for nb in [1usize, 3, 7] {
        let x: Vec<f32> = (0..nb * 32).map(|_| rng.unit() * 4.0).collect();
        let bx = buf(&vk, &x);
        let bq = vk.buffer((nb * 8 * 4) as u64).unwrap();
        let bd = vk.buffer((nb * 4) as u64).unwrap();
        let mut push = Vec::new();
        push.extend_from_slice(&(nb as u32).to_le_bytes());
        push.extend_from_slice(&[0u8; 12]);
        let out = dispatch(
            &vk,
            "q8k::quant_q8_0",
            &[&bx, &bq, &bd],
            &push,
            [nb as u32, 1, 1],
        );
        let qa: Vec<u32> = out[1]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let da = floats(&out[2]);
        let blocks = strata_engine::quant::quantize_q8_0(&x);
        for b in 0..nb {
            assert_eq!(
                da[b].to_bits(),
                strata_gguf::f16_to_f32(blocks[b].d).to_bits(),
                "da[{b}]"
            );
            for w in 0..8 {
                let mut bytes = [0u8; 4];
                for j in 0..4 {
                    bytes[j] = blocks[b].qs[w * 4 + j] as u8;
                }
                assert_eq!(
                    qa[b * 8 + w],
                    u32::from_le_bytes(bytes),
                    "qa block {b} word {w}"
                );
            }
        }
        vk.free_buffer(bx);
        vk.free_buffer(bq);
        vk.free_buffer(bd);
    }
}

// covers S19-R028
#[test]
fn swiglu_quant_k_exp_matches_silu_mul_then_quant_q8_k() {
    let Some(vk) = device() else { return };
    let mut rng = Rng(941);
    let nb = 3usize;
    let n = nb * 256;
    let g: Vec<f32> = (0..n).map(|_| rng.unit() * 2.5).collect();
    let u: Vec<f32> = (0..n).map(|_| rng.unit() * 2.0).collect();
    let bg = buf(&vk, &g);
    let bu = buf(&vk, &u);
    let bact = vk.buffer((n * 4) as u64).unwrap();
    let bq = vk.buffer((nb * 64 * 4) as u64).unwrap();
    let bd = vk.buffer((nb * 4) as u64).unwrap();
    let mut push = Vec::new();
    push.extend_from_slice(&(nb as u32).to_le_bytes());
    push.extend_from_slice(&[0u8; 12]);
    let out = dispatch(
        &vk,
        "q8k::swiglu_quant_k_exp",
        &[&bg, &bu, &bact, &bq, &bd],
        &push,
        [nb as u32, 1, 1],
    );
    let b_act = vk.buffer((n * 4) as u64).unwrap();
    let bq2 = vk.buffer((nb * 64 * 4) as u64).unwrap();
    let bd2 = vk.buffer((nb * 4) as u64).unwrap();
    let push_silu = (n as u32).to_le_bytes().to_vec();
    let out_silu = dispatch(
        &vk,
        "silu_mul",
        &[&bg, &bu, &b_act],
        &push_silu,
        [(n as u32).div_ceil(64), 1, 1],
    );
    let _ = out_silu;
    let _ = dispatch(
        &vk,
        "q8k::quant_q8_k",
        &[&b_act, &bq2, &bd2],
        &push,
        [nb as u32, 1, 1],
    );
    let act_fused = floats(&out[2]);
    let act_seq = floats(&vk.download(&b_act, (n * 4) as u64).unwrap());
    assert_eq!(act_fused, act_seq, "act bits");
    let qa_seq = vk.download(&bq2, (nb * 64 * 4) as u64).unwrap();
    let d_seq = vk.download(&bd2, (nb * 4) as u64).unwrap();
    assert_eq!(out[3], qa_seq, "qa");
    assert_eq!(out[4], d_seq, "da");
    for b in [bg, bu, bact, bq, bd, b_act, bq2, bd2] {
        vk.free_buffer(b);
    }
}
