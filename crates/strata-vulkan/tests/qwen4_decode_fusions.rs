//! Bit-exact checks of the Qwen4 decode producer+Q8_0 fusions against their multi-kernel sequences:
//! `delta_head_gate_q8` vs `delta_head_gate` + `quant_q8_0_fast`, `sigmoid_gate_q8` vs `sigmoid_gate` +
//! `quant_q8_0_fast`, and `matvec_q8_0_up_gate` vs `hc_silu_q8` + `matvec_q8_0_coalesced` + `hc_gate_q8`.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used)]

use strata_vulkan::{Bind, Vulkan, shader};

fn floats(raw: Vec<u8>) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn push_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// covers S19-R143
#[test]
fn delta_head_gate_q8_matches_base_then_quant() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(base_s), Some(quant_s), Some(fused_s)) = (
        shader("delta_head_gate"),
        shader("quant_q8_0_fast"),
        shader("delta_head_gate_q8"),
    ) else {
        return;
    };
    let base = vk.pipeline(base_s, 4, 8, None).unwrap();
    let quant = vk.pipeline(quant_s, 3, 16, Some(32)).unwrap();
    let fused = vk.pipeline(fused_s, 6, 8, Some(32)).unwrap();
    let nv = 8usize;
    let hd = 128usize;
    let n = nv * hd;
    let mk = |seed: u64| -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .flat_map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((s >> 33) as u32 % 2001) as f32 - 1000.0)
                    .to_le_bytes()
                    .to_vec()
            })
            .collect()
    };
    let o = mk(11);
    let z = mk(22);
    let norm_b = mk(33);
    let bo = vk.buffer((n * 4) as u64).unwrap();
    let bz = vk.buffer((n * 4) as u64).unwrap();
    let bn = vk.buffer((n * 4) as u64).unwrap();
    vk.upload(&bo, &o).unwrap();
    vk.upload(&bz, &z).unwrap();
    vk.upload(&bn, &norm_b).unwrap();
    let b_base = vk.buffer((n * 4) as u64).unwrap();
    let b_fused = vk.buffer((n * 4) as u64).unwrap();
    let blocks = n / 32;
    let bq_a = vk.buffer((blocks * 8 * 4) as u64).unwrap();
    let bd_a = vk.buffer((blocks * 4) as u64).unwrap();
    let bq_b = vk.buffer((blocks * 8 * 4) as u64).unwrap();
    let bd_b = vk.buffer((blocks * 4) as u64).unwrap();
    let push8 = push_words(&[0, 1e-6f32.to_bits()]);
    let pushq = push_words(&[blocks as u32, 0, 0, 0]);
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &base,
        &[
            Bind::all(&bo),
            Bind::all(&bz),
            Bind::all(&bn),
            Bind::all(&b_base),
        ],
        &push8,
        [nv as u32, 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &quant,
        &[Bind::all(&b_base), Bind::all(&bq_a), Bind::all(&bd_a)],
        &pushq,
        [(blocks as u32).div_ceil(8), 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &fused,
        &[
            Bind::all(&bo),
            Bind::all(&bz),
            Bind::all(&bn),
            Bind::all(&b_fused),
            Bind::all(&bq_b),
            Bind::all(&bd_b),
        ],
        &push8,
        [nv as u32, 1, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let a = floats(vk.download(&b_base, (n * 4) as u64).unwrap());
    let b = floats(vk.download(&b_fused, (n * 4) as u64).unwrap());
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b), "delta head gate output");
    assert_eq!(
        vk.download(&bq_a, (blocks * 8 * 4) as u64).unwrap(),
        vk.download(&bq_b, (blocks * 8 * 4) as u64).unwrap(),
        "delta head gate q8 words"
    );
    assert_eq!(
        vk.download(&bd_a, (blocks * 4) as u64).unwrap(),
        vk.download(&bd_b, (blocks * 4) as u64).unwrap(),
        "delta head gate q8 scales"
    );
    for buf in [bo, bz, bn, b_base, b_fused, bq_a, bd_a, bq_b, bd_b] {
        vk.free_buffer(buf);
    }
    vk.free_pipeline(base);
    vk.free_pipeline(quant);
    vk.free_pipeline(fused);
}

// covers S19-R147
#[test]
fn up_gate_matvec_matches_silu_up_then_hc_gate_q8() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(silu_s), Some(coal_s), Some(fused_s)) = (
        shader("hc_silu_q8"),
        shader("matvec_q8_0_coalesced"),
        shader("matvec_q8_0_up_gate"),
    ) else {
        return;
    };
    let Some(gate_spv) = strata_vulkan::rust_shader("hc::hc_gate_q8") else {
        return;
    };
    let silu = vk.pipeline(silu_s, 3, 16, Some(32)).unwrap();
    let coal = vk.pipeline(coal_s, 4, 8, None).unwrap();
    let gate = vk
        .pipeline_named("hc::hc_gate_q8", gate_spv, 6, 16, Some(32))
        .unwrap();
    let fused = vk.pipeline(fused_s, 7, 16, Some(32)).unwrap();
    let (e, hc, rank) = (2048usize, 4usize, 256usize);
    let he = hc * e;
    let rows = he;
    let nb = rank / 32;
    let mut s = 0x51a7_0005u64;
    let mut next = || -> u64 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s >> 33
    };
    let mut w = Vec::with_capacity(rows * nb * 9 * 4);
    for _ in 0..rows {
        let mut scales = Vec::with_capacity(nb);
        let mut words = Vec::with_capacity(nb * 32);
        for _ in 0..nb {
            scales.push(0.002 + 0.02 * (next() % 1000) as f32 / 1000.0);
            for _ in 0..8 {
                words.extend_from_slice(&(next() as u32).to_le_bytes());
            }
        }
        for sc in scales {
            w.extend_from_slice(&sc.to_bits().to_le_bytes());
        }
        w.extend_from_slice(&words);
    }
    let nbytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let lo_cases: Vec<Vec<f32>> = vec![
        (0..rank)
            .map(|_| ((next() % 2001) as f32 - 1000.0) / 500.0)
            .collect(),
        vec![0.0; rank],
        (0..rank).map(|i| -(i as f32) * 0.01).collect(),
        (0..rank)
            .map(|i| {
                if i % 7 == 0 {
                    1e-20
                } else {
                    (i as f32 - 128.0) * 3.0
                }
            })
            .collect(),
    ];
    let xn: Vec<f32> = (0..he)
        .map(|_| ((next() % 2001) as f32 - 1000.0) / 333.0)
        .collect();
    let inject: Vec<f32> = (0..hc)
        .map(|_| ((next() % 2001) as f32 - 1000.0) / 333.0)
        .collect();
    let inv = 1.0f32 / hc as f32;
    let bw = vk.buffer(w.len() as u64).unwrap();
    let blo = vk.buffer((rank * 4) as u64).unwrap();
    let blo2 = vk.buffer((rank * 4) as u64).unwrap();
    let bxn = vk.buffer(nbytes(&xn).len() as u64).unwrap();
    let bxn2 = vk.buffer(nbytes(&xn).len() as u64).unwrap();
    let binj = vk.buffer(nbytes(&inject).len() as u64).unwrap();
    let binj2 = vk.buffer(nbytes(&inject).len() as u64).unwrap();
    let bq = vk.buffer((nb * 8 * 4) as u64).unwrap();
    let bd = vk.buffer((nb * 4) as u64).unwrap();
    vk.upload(&bw, &w).unwrap();
    vk.upload(&bxn, &nbytes(&xn)).unwrap();
    vk.upload(&bxn2, &nbytes(&xn)).unwrap();
    let bhcgate = vk.buffer((he * 4) as u64).unwrap();
    let bcur1 = vk.buffer((e * 4) as u64).unwrap();
    let bcur2 = vk.buffer((e * 4) as u64).unwrap();
    let bqa1 = vk.buffer((64 * 8 * 4) as u64).unwrap();
    let bda1 = vk.buffer((64 * 4) as u64).unwrap();
    let bqa2 = vk.buffer((64 * 8 * 4) as u64).unwrap();
    let bda2 = vk.buffer((64 * 4) as u64).unwrap();
    for (ci, lo) in lo_cases.iter().enumerate() {
        vk.upload(&blo, &nbytes(lo)).unwrap();
        vk.upload(&blo2, &nbytes(lo)).unwrap();
        vk.upload(&binj, &nbytes(&inject)).unwrap();
        vk.upload(&binj2, &nbytes(&inject)).unwrap();
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &silu,
            &[Bind::all(&blo), Bind::all(&bq), Bind::all(&bd)],
            &push_words(&[rank as u32, 0, 0, inv.to_bits()]),
            [1, 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        let mut push_coal = Vec::new();
        for v in [rows as u32, nb as u32] {
            push_coal.extend_from_slice(&v.to_le_bytes());
        }
        vk.dispatch(
            &mut rec,
            &coal,
            &[
                Bind::all(&bw),
                Bind::all(&bq),
                Bind::all(&bd),
                Bind::all(&bhcgate),
            ],
            &push_coal,
            [(rows as u32).div_ceil(8), 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        let flag = 1.0f32.to_bits();
        vk.dispatch(
            &mut rec,
            &gate,
            &[
                Bind::all(&bxn),
                Bind::all(&bhcgate),
                Bind::all(&bcur1),
                Bind::all(&bqa1),
                Bind::all(&bda1),
                Bind::all(&binj),
            ],
            &push_words(&[he as u32, e as u32, flag, inv.to_bits()]),
            [(e as u32).div_ceil(64), 1, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &fused,
            &[
                Bind::all(&bw),
                Bind::all(&blo2),
                Bind::all(&bxn2),
                Bind::all(&bcur2),
                Bind::all(&bqa2),
                Bind::all(&bda2),
                Bind::all(&binj2),
            ],
            &push_words(&[e as u32, inv.to_bits(), flag, 0]),
            [(e as u32 / 32).max(1), 1, 1],
        )
        .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let c1 = floats(vk.download(&bcur1, (e * 4) as u64).unwrap());
        let c2 = floats(vk.download(&bcur2, (e * 4) as u64).unwrap());
        assert_eq!(bits(&c1), bits(&c2), "cur case {ci}");
        assert_eq!(
            vk.download(&bqa1, (64 * 8 * 4) as u64).unwrap(),
            vk.download(&bqa2, (64 * 8 * 4) as u64).unwrap(),
            "qa case {ci}"
        );
        assert_eq!(
            vk.download(&bda1, (64 * 4) as u64).unwrap(),
            vk.download(&bda2, (64 * 4) as u64).unwrap(),
            "da case {ci}"
        );
        let i1 = floats(vk.download(&binj, (hc * 4) as u64).unwrap());
        let i2 = floats(vk.download(&binj2, (hc * 4) as u64).unwrap());
        assert_eq!(bits(&i1), bits(&i2), "inject weights case {ci}");
    }
    for b in [
        bw, blo, blo2, bxn, bxn2, binj, binj2, bq, bd, bhcgate, bcur1, bcur2, bqa1, bda1, bqa2,
        bda2,
    ] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(silu);
    vk.free_pipeline(coal);
    vk.free_pipeline(gate);
    vk.free_pipeline(fused);
}

#[test]
fn sigmoid_gate_q8_matches_base_then_quant() {
    let Ok(vk) = Vulkan::new() else { return };
    let (Some(base_s), Some(quant_s), Some(fused_s)) = (
        shader("sigmoid_gate"),
        shader("quant_q8_0_fast"),
        shader("sigmoid_gate_q8"),
    ) else {
        return;
    };
    let base = vk.pipeline(base_s, 2, 4, None).unwrap();
    let quant = vk.pipeline(quant_s, 3, 16, Some(32)).unwrap();
    let fused = vk.pipeline(fused_s, 4, 4, Some(32)).unwrap();
    let n = 512usize;
    let mk = |seed: u64| -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .flat_map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((s >> 33) as u32 % 2001) as f32 - 1000.0)
                    .to_le_bytes()
                    .to_vec()
            })
            .collect()
    };
    let o = mk(44);
    let g = mk(55);
    let bo_a = vk.buffer((n * 4) as u64).unwrap();
    let bo_b = vk.buffer((n * 4) as u64).unwrap();
    let bg = vk.buffer((n * 4) as u64).unwrap();
    vk.upload(&bo_a, &o).unwrap();
    vk.upload(&bo_b, &o).unwrap();
    vk.upload(&bg, &g).unwrap();
    let blocks = n / 32;
    let bq_a = vk.buffer((blocks * 8 * 4) as u64).unwrap();
    let bd_a = vk.buffer((blocks * 4) as u64).unwrap();
    let bq_b = vk.buffer((blocks * 8 * 4) as u64).unwrap();
    let bd_b = vk.buffer((blocks * 4) as u64).unwrap();
    let push = push_words(&[n as u32]);
    let pushq = push_words(&[blocks as u32, 0, 0, 0]);
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &base,
        &[Bind::all(&bo_a), Bind::all(&bg)],
        &push,
        [(n as u32).div_ceil(64), 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &quant,
        &[Bind::all(&bo_a), Bind::all(&bq_a), Bind::all(&bd_a)],
        &pushq,
        [(blocks as u32).div_ceil(8), 1, 1],
    )
    .unwrap();
    vk.barrier(&mut rec);
    vk.dispatch(
        &mut rec,
        &fused,
        &[
            Bind::all(&bo_b),
            Bind::all(&bg),
            Bind::all(&bq_b),
            Bind::all(&bd_b),
        ],
        &push,
        [(n as u32).div_ceil(64), 1, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    vk.free_recorder(rec);
    let a = floats(vk.download(&bo_a, (n * 4) as u64).unwrap());
    let b = floats(vk.download(&bo_b, (n * 4) as u64).unwrap());
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b), "sigmoid gate output");
    assert_eq!(
        vk.download(&bq_a, (blocks * 8 * 4) as u64).unwrap(),
        vk.download(&bq_b, (blocks * 8 * 4) as u64).unwrap(),
        "sigmoid gate q8 words"
    );
    assert_eq!(
        vk.download(&bd_a, (blocks * 4) as u64).unwrap(),
        vk.download(&bd_b, (blocks * 4) as u64).unwrap(),
        "sigmoid gate q8 scales"
    );
    for buf in [bo_a, bo_b, bg, bq_a, bd_a, bq_b, bd_b] {
        vk.free_buffer(buf);
    }
    vk.free_pipeline(base);
    vk.free_pipeline(quant);
    vk.free_pipeline(fused);
}
