//! `attention_decode` rust-gpu kernel against a CPU reference (dense and rank-masked).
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
use strata_vulkan::{Bind, Buffer, Vulkan, rust_shader};

fn run(vk: &Vulkan, name: &str, bufs: &[&Buffer], push: &[u8], groups: [u32; 3]) -> Vec<Vec<f32>> {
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
        .map(|b| floats(&vk.download(b, b.size()).unwrap()))
        .collect();
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
    out
}

fn case(
    nh: usize,
    nkv: usize,
    hd: usize,
    n_cells: usize,
    ratio: u32,
    whole: u32,
    rest: u32,
    tail_start: u32,
) {
    let Some(vk) = device() else { return };
    let mut rng = Rng(4242 + nh as u64 + hd as u64);
    let max_ctx = 16usize;
    let q = rng.vec(nh * hd, 1.0);
    let kc = rng.vec(n_cells * nkv * hd, 1.0);
    let vc = rng.vec(n_cells * nkv * hd, 1.0);
    let n_blocks = if ratio == 0 {
        0
    } else {
        (n_cells as u32).div_ceil(ratio) as usize
    };
    let mut rank = vec![0u32; n_blocks.max(1)];
    for (i, r) in rank.iter_mut().enumerate() {
        *r = ((i * 7 + 1) % n_blocks.max(1)) as u32;
    }
    let bq = buf(&vk, &q);
    let bk = buf(&vk, &kc);
    let bv = buf(&vk, &vc);
    let bsc = vk.buffer((nh * max_ctx * 4) as u64).unwrap();
    let bout = vk.buffer((nh * hd * 4) as u64).unwrap();
    let rank_u32 = rank
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<u8>>();
    let brank = vk.buffer((rank.len() * 4) as u64).unwrap();
    vk.upload(&brank, &rank_u32).unwrap();
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut push = Vec::new();
    for w in [nh as u32, nkv as u32, hd as u32, max_ctx as u32] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    push.extend_from_slice(&scale.to_le_bytes());
    for w in [
        ratio,
        whole,
        rest,
        tail_start,
        (n_cells - 1) as u32,
        n_cells as u32,
        n_blocks as u32,
    ] {
        push.extend_from_slice(&w.to_le_bytes());
    }
    let out = run(
        &vk,
        "attention::attention_decode",
        &[&bq, &bk, &bv, &bsc, &bout, &brank],
        &push,
        [nh as u32, 1, 1],
    );
    let att = &out[4];
    // CPU reference
    let group = nh / nkv;
    for h in 0..nh {
        let kvh = h / group;
        let mut scores = vec![f32::NEG_INFINITY; n_cells];
        let mut mx = -3.0e38f32;
        for j in 0..n_cells {
            let attends = if ratio == 0 {
                true
            } else if j as u32 >= tail_start {
                true
            } else {
                let b = j as u32 / ratio;
                if b as usize >= n_blocks {
                    true
                } else {
                    let r = rank[b as usize];
                    r < whole || (r == whole && j as u32 % ratio < rest)
                }
            };
            if !attends {
                continue;
            }
            let mut dot = 0.0f64;
            for d in 0..hd {
                dot += q[h * hd + d] as f64 * kc[j * nkv * hd + kvh * hd + d] as f64;
            }
            let s = dot as f32 * scale;
            scores[j] = s;
            mx = mx.max(s);
        }
        let mut exps = vec![0.0f64; n_cells];
        let mut sum = 0.0f64;
        for j in 0..n_cells {
            if scores[j] > f32::NEG_INFINITY {
                let e = ((scores[j] - mx) as f64).exp();
                exps[j] = e;
                sum += e;
            }
        }
        for d in 0..hd {
            let mut acc = 0.0f64;
            for j in 0..n_cells {
                acc += exps[j] * vc[j * nkv * hd + kvh * hd + d] as f64;
            }
            let want = (acc / sum) as f32;
            let got = att[h * hd + d];
            assert!(
                (got - want).abs() <= 2e-4,
                "h={h} d={d}: got {got} want {want}"
            );
        }
    }
    for b in [bq, bk, bv, bsc, bout, brank] {
        vk.free_buffer(b);
    }
}

// covers S19-R007
#[test]
fn attention_decode_matches_cpu_dense_and_masked() {
    case(4, 2, 64, 5, 0, 0, 0, 5);
    case(8, 2, 256, 7, 0, 0, 0, 7);
    case(4, 2, 64, 11, 4, 1, 2, 9);
}
