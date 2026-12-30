//! Qwen4 Vulkan bit-exactness: the CPU-order expert kernels, Q8_K activation quantisation and placement invariance
//! between a full device cache and a small cache that computes cold experts on the CPU.
#![allow(
    missing_docs,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::excessive_precision
)]
mod common;

use common::{Rng, device, floats, pc};
use strata_engine::model4::Qwen4Exp;
use strata_engine::quant::quantize_q8_k;
use strata_gguf::vecdot::vec_dot;
use strata_gguf::{GgmlType, f32_to_f16};
use strata_testkit::device::qwen4::{Cfg4, Kinds4, set_of};
use strata_vulkan::{Bind, Qwen4Vk, rust_shader, shader};

fn buf_bytes(vk: &strata_vulkan::Vulkan, data: &[u8]) -> strata_vulkan::Buffer {
    let b = vk.buffer(data.len().max(4) as u64).unwrap();
    if !data.is_empty() {
        vk.upload(&b, data).unwrap();
    }
    b
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn cpu_q8k(x: &[f32]) -> (Vec<u32>, Vec<u8>) {
    let blocks = quantize_q8_k(x);
    let mut qa = Vec::with_capacity(blocks.len() * 64);
    let mut da = Vec::with_capacity(blocks.len() * 4);
    for b in &blocks {
        for w in 0..64 {
            let mut word = 0u32;
            for k in 0..4 {
                word |= u32::from(b.qs[w * 4 + k] as u8) << (8 * k);
            }
            qa.push(word);
        }
        da.extend_from_slice(&b.d.to_le_bytes());
    }
    (qa, da)
}

fn u32_words(raw: &[u8]) -> Vec<u32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

#[test]
fn device_id_kquant_cpu_shader_matches_cpu_vecdot() {
    let Some(vk) = device() else { return };
    let Some(spv) = shader("kquant_matvec_ids_cpu") else {
        return;
    };
    let pipe = vk.pipeline(spv, 6, 16, None).unwrap();
    let mut rng = Rng(0xabc1_51a7);
    for (rows, kind, cols, block, ty) in [
        (512usize, 0u32, 512usize, 144usize, GgmlType::Q4K),
        (512, 0, 2048, 144, GgmlType::Q4K),
        (512, 1, 512, 176, GgmlType::Q5K),
        (512, 1, 2048, 176, GgmlType::Q5K),
        (512, 2, 512, 210, GgmlType::Q6K),
        (512, 2, 2048, 210, GgmlType::Q6K),
        (100, 1, 512, 176, GgmlType::Q5K),
        (100, 2, 512, 210, GgmlType::Q6K),
    ] {
        let blocks = cols / 256;
        let row_bytes = blocks * block;
        let make_weights = |rng: &mut Rng| -> Vec<u8> {
            let mut w = vec![0u8; rows * row_bytes];
            for blk in w.chunks_exact_mut(block) {
                for x in blk.iter_mut() {
                    *x = (rng.next() & 0xFF) as u8;
                }
                if kind == 2 {
                    let d = f32_to_f16(0.001 + 0.002 * rng.unit().abs()).to_le_bytes();
                    blk[208..210].copy_from_slice(&d);
                } else {
                    let d = f32_to_f16(0.004 + 0.012 * rng.unit().abs()).to_le_bytes();
                    let dmin = f32_to_f16(0.002 + 0.006 * rng.unit().abs()).to_le_bytes();
                    blk[0..2].copy_from_slice(&d);
                    blk[2..4].copy_from_slice(&dmin);
                }
            }
            w
        };
        let w0 = make_weights(&mut rng);
        let w1 = make_weights(&mut rng);
        let mut w0_pad = w0.clone();
        w0_pad.extend_from_slice(&[0u8; 8]);
        let mut w1_pad = w1.clone();
        w1_pad.extend_from_slice(&[0u8; 8]);
        let bw0 = buf_bytes(&vk, &w0_pad);
        let bw1 = buf_bytes(&vk, &w1_pad);
        // Two slots: id 0 reads slot 0's address (`addr[base + id*3]`), id 1 reads addr[3].
        let mut addr = vec![0u8; 6 * 8];
        for (i, a) in [(0usize, bw0.device_address()), (3, bw1.device_address())] {
            addr[i * 8..i * 8 + 8].copy_from_slice(&a.to_le_bytes());
        }
        let baddr = buf_bytes(&vk, &addr);
        let ids = buf_bytes(&vk, &[0u32.to_le_bytes(), 1u32.to_le_bytes()].concat());

        let act0: Vec<f32> = (0..cols).map(|_| rng.unit() * 2.0).collect();
        let act1: Vec<f32> = (0..cols).map(|_| rng.unit() * 2.0).collect();
        let q0 = quantize_q8_k(&act0);
        let q1 = quantize_q8_k(&act1);
        let mut qa = Vec::with_capacity(2 * blocks * 64);
        let mut da = Vec::with_capacity(2 * blocks * 4);
        for act in [&q0, &q1] {
            for b in act {
                for w in 0..64 {
                    let mut word = 0u32;
                    for k in 0..4 {
                        word |= u32::from(b.qs[w * 4 + k] as u8) << (8 * k);
                    }
                    qa.push(word);
                }
                da.extend_from_slice(&b.d.to_le_bytes());
            }
        }
        let qa_bytes: Vec<u8> = qa.iter().flat_map(|w| w.to_le_bytes()).collect();
        let bqa = buf_bytes(&vk, &qa_bytes);
        let bda = buf_bytes(&vk, &da);
        let bkv = buf_bytes(&vk, &0u32.to_le_bytes());
        let y = vk.buffer((2 * rows * 4) as u64).unwrap();

        for per_slot in [false, true] {
            let mut rec = vk.record().unwrap();
            let kind_word = kind | if per_slot { 0x100 } else { 0 };
            vk.dispatch(
                &mut rec,
                &pipe,
                &[
                    Bind::all(&ids),
                    Bind::all(&baddr),
                    Bind::all(&bqa),
                    Bind::all(&bda),
                    Bind::all(&y),
                    Bind::all(&bkv),
                ],
                &pc(&[rows as u32, cols as u32, kind_word, 0]),
                [(rows as u32).div_ceil(32), 2, 1],
            )
            .unwrap();
            vk.finish(&rec).unwrap();
            vk.submit(&rec).unwrap();
            vk.free_recorder(rec);
            let raw = vk.download(&y, (2 * rows * 4) as u64).unwrap();
            let got = floats(&raw);
            for slot in 0..2usize {
                let w = if slot == 0 { &w0 } else { &w1 };
                let q = if per_slot && slot == 1 { &q1 } else { &q0 };
                let ds: Vec<f32> = q.iter().map(|b| b.d).collect();
                let qs: Vec<i8> = q.iter().flat_map(|b| b.qs).collect();
                for r in 0..rows {
                    let want =
                        vec_dot(ty, &w[r * row_bytes..(r + 1) * row_bytes], &ds, &qs).unwrap();
                    let g = got[slot * rows + r];
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "kind {kind} cols {cols} per_slot {per_slot} slot {slot} row {r}"
                    );
                }
            }
        }
        for b in [bw0, bw1, baddr, ids, bqa, bda, bkv, y] {
            vk.free_buffer(b);
        }
    }
    vk.free_pipeline(pipe);
}

#[test]
fn swiglu_quant_k_cpu_matches_cpu_silu_and_quant_q8_k_bits() {
    let Some(vk) = device() else { return };
    let Some(spv) = rust_shader("q8k::swiglu_quant_k_cpu") else {
        return;
    };
    let pipe = vk
        .pipeline_named("q8k::swiglu_quant_k_cpu", spv, 5, 16, None)
        .unwrap();
    let mut rng = Rng(0x9199);
    let nb = 4usize;
    let n = nb * 256;
    let g: Vec<f32> = (0..n).map(|_| rng.unit() * 2.5).collect();
    let u: Vec<f32> = (0..n).map(|_| rng.unit() * 2.0).collect();
    let mut g = g;
    let mut u = u;
    // Edge block: signed zeros, the exp special-branch range, and ordinary values.
    let edge = [
        0.0f32, -0.0, 1.0, -1.0, 0.5, -0.5, 126.0, -126.0, 150.0, -150.0, 20.0, -20.0, 0.333,
        -0.333, 3.0, -3.0,
    ];
    for i in 0..256 {
        g[256 + i] = edge[i % edge.len()];
        u[256 + i] = 0.75 + 0.1 * (i % 5) as f32;
    }
    let bg = buf_bytes(&vk, &bytes_of(&g));
    let bu = buf_bytes(&vk, &bytes_of(&u));
    let bact = vk.buffer((n * 4) as u64).unwrap();
    let bq = vk.buffer((nb * 64 * 4) as u64).unwrap();
    let bd = vk.buffer((nb * 4) as u64).unwrap();
    let mut push = (nb as u32).to_le_bytes().to_vec();
    push.extend_from_slice(&[0u8; 12]);
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &pipe,
        &[
            Bind::all(&bg),
            Bind::all(&bu),
            Bind::all(&bact),
            Bind::all(&bq),
            Bind::all(&bd),
        ],
        &push,
        [nb as u32, 1, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let act = floats(&vk.download(&bact, (n * 4) as u64).unwrap());
    let mut want = g.clone();
    strata_engine::ops::silu_mul(&mut want, &u);
    for i in 0..n {
        assert_eq!(
            act[i].to_bits(),
            want[i].to_bits(),
            "act[{i}] g {} u {}",
            g[i],
            u[i]
        );
    }
    let (qa_want, da_want) = cpu_q8k(&want);
    let qa_got = u32_words(&vk.download(&bq, (nb * 64 * 4) as u64).unwrap());
    assert_eq!(qa_got, qa_want, "qa");
    assert_eq!(vk.download(&bd, (nb * 4) as u64).unwrap(), da_want, "da");
    for b in [bg, bu, bact, bq, bd] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(pipe);
}

#[test]
fn full_cache_and_cpu_miss_replies_are_bit_identical() {
    let q5 = Kinds4 {
        mix: GgmlType::Q8_0,
        exp_gu: GgmlType::Q5K,
        exp_down: GgmlType::Q6K,
        sh_gu: GgmlType::Q8_0,
        sh_down: GgmlType::Q8_0,
    };
    let q6 = Kinds4 {
        exp_gu: GgmlType::Q6K,
        ..q5
    };
    let cfg = Cfg4 {
        state: 128,
        e: 1024,
        ne: 4,
        k: 2,
        ff: 256,
        shff: 256,
        rank: 32,
        hc: 4,
        half: GgmlType::Q8_0,
        pack: true,
        qscale: 0.0005,
        layer_kinds: Some(vec![q5, q5, q6, q6]),
        ..Cfg4::base(91, Kinds4::b(), GgmlType::Q8_0)
    };
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu load");
    let hp = &cpu.hp;
    let mut full = Qwen4Vk::open_with(&set, 64, 64 << 20, None).expect("open full");
    let slots = full.expert_slots();
    assert_eq!(
        full.expert_resident_slots(),
        slots,
        "full cache not resident"
    );
    let cap = full.expert_cache_capacity_bytes();
    let slot_bytes = cap / slots.max(1) as u64;
    let small_budget = (2 * slot_bytes).max(1 << 20);
    let mut small = Qwen4Vk::open_with(&set, 64, small_budget, None).expect("open small");
    assert!(small.expert_slots() < slots, "small cache is not smaller");
    let scores: Vec<u64> = (0..(hp.n_layer * hp.n_expert) as u64)
        .map(|i| 1000 - i)
        .collect();
    let loaded = small
        .preload_hottest(&scores, usize::MAX)
        .expect("preload small");
    assert_eq!(
        small.expert_resident_slots(),
        small.expert_slots(),
        "small cache did not fill its {loaded} slots"
    );
    for &tok in &[3u32, 17, 41, 8, 55, 9] {
        let (fl, fr) = full.step_residual(tok).expect("full step");
        let (sl, sr) = small.step_residual(tok).expect("small step");
        for i in 0..hp.n_vocab {
            assert_eq!(
                fl[i].to_bits(),
                sl[i].to_bits(),
                "logits differ at token {tok} index {i}: {} vs {}",
                fl[i],
                sl[i]
            );
        }
        assert_eq!(fr.len(), sr.len());
        for i in 0..fr.len() {
            assert_eq!(
                fr[i].to_bits(),
                sr[i].to_bits(),
                "residual differs at token {tok} index {i}: {} vs {}",
                fr[i],
                sr[i]
            );
        }
    }
    let fs = full.take_expert_stats();
    let ss = small.take_expert_stats();
    assert_eq!(fs.misses, 0, "the full cache missed");
    assert!(
        ss.misses > 0,
        "the small cache had no misses (CPU path not exercised)"
    );
}
