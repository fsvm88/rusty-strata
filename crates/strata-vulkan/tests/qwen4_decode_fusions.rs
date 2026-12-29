//! Bit-exact checks of the Qwen4 decode producer+Q8_0 fusions against their two-kernel sequences:
//! `delta_head_gate_q8` vs `delta_head_gate` + `quant_q8_0_fast`, and `sigmoid_gate_q8` vs `sigmoid_gate` +
//! `quant_q8_0_fast`.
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
