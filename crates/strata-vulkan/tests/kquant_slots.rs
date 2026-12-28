//! The slot-indexed k-quant matvec (`kquant_matvec_slots`): two different weight slots in one launch through
//! `bufferDeviceAddress` (`GL_EXT_buffer_reference`), against `strata_gguf::vecdot` on the same blocks.
#![allow(
    missing_docs,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::needless_range_loop
)]

mod common;
use common::{Rng, pc};
use strata_engine::quant::quantize_q8_k;
use strata_gguf::vecdot::vec_dot;
use strata_gguf::{GgmlType, f32_to_f16};
use strata_vulkan::{Bind, Vulkan, shader};

fn random_q5k_rows(rows: usize, rng: &mut Rng) -> Vec<u8> {
    let block = 176usize;
    let mut raw = vec![0u8; rows * block];
    for blk in raw.chunks_exact_mut(block) {
        for x in blk.iter_mut() {
            *x = (rng.next() & 0xFF) as u8;
        }
        let d = f32_to_f16(0.004 + 0.012 * rng.unit().abs()).to_le_bytes();
        let dmin = f32_to_f16(0.002 + 0.006 * rng.unit().abs()).to_le_bytes();
        blk[0..2].copy_from_slice(&d);
        blk[2..4].copy_from_slice(&dmin);
    }
    raw
}

#[test]
fn slot_table_matvec_matches_scalar_per_slot() {
    let Ok(vk) = Vulkan::new() else { return };
    eprintln!("bufferDeviceAddress: {}", vk.buffer_device_address());
    assert!(
        vk.buffer_device_address(),
        "the slot-indexed expert path needs bufferDeviceAddress"
    );
    let Some(ps) = shader("kquant_matvec_slots") else {
        return;
    };
    let pipe = vk.pipeline(ps, 5, 16, None).unwrap();
    let mut rng = Rng(0x5107_0002);
    let rows = 16usize;
    let cols = 256usize;
    let blocks = cols / 256;
    let kind = 1u32; // Q5_K
    let w0 = random_q5k_rows(rows, &mut rng);
    let w1 = random_q5k_rows(rows, &mut rng);
    let pad = |w: &mut Vec<u8>| {
        let n = w.len().next_multiple_of(4) + 8;
        w.resize(n, 0);
    };
    let (mut w0, mut w1) = (w0, w1);
    pad(&mut w0);
    pad(&mut w1);
    let bw0 = vk.buffer(w0.len() as u64).unwrap();
    let bw1 = vk.buffer(w1.len() as u64).unwrap();
    vk.upload(&bw0, &w0).unwrap();
    vk.upload(&bw1, &w1).unwrap();
    // two activation rows, quantised Q8_K; slot 0 uses row 0 (base 0), slot 1 uses row 1 (base blocks).
    let acts: [Vec<f32>; 2] = [
        (0..cols).map(|_| rng.unit() * 2.0).collect(),
        (0..cols).map(|_| rng.unit() * 2.0).collect(),
    ];
    let mut qa = Vec::new();
    let mut da = Vec::new();
    let mut qs_all = Vec::new();
    for a in &acts {
        for b in quantize_q8_k(a) {
            for w in 0..64 {
                let mut word = [0u8; 4];
                for j in 0..4 {
                    word[j] = b.qs[w * 4 + j] as u8;
                }
                qa.extend_from_slice(&u32::from_le_bytes(word).to_le_bytes());
            }
            da.push(b.d);
            qs_all.push((b.d, b.qs));
        }
    }
    let bqa = vk.buffer(qa.len() as u64).unwrap();
    vk.upload(&bqa, &qa).unwrap();
    let bda = vk.buffer((da.len() * 4) as u64).unwrap();
    let da_bytes: Vec<u8> = da.iter().flat_map(|v| v.to_le_bytes()).collect();
    vk.upload(&bda, &da_bytes).unwrap();
    let by = vk.buffer((2 * rows * 4) as u64).unwrap();
    let bkv = vk.buffer(4).unwrap();
    vk.upload(&bkv, &0u32.to_le_bytes()).unwrap();
    let mut info = Vec::new();
    for (g, addr, abase) in [
        (0usize, bw0.device_address(), 0u32),
        (1, bw1.device_address(), blocks as u32),
    ] {
        info.extend_from_slice(&(addr as u32).to_le_bytes());
        info.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
        info.extend_from_slice(&(g as u32).to_le_bytes());
        info.extend_from_slice(&abase.to_le_bytes());
    }
    let btab = vk.buffer(info.len() as u64).unwrap();
    vk.upload(&btab, &info).unwrap();
    let mut rec = vk.record().unwrap();
    vk.dispatch(
        &mut rec,
        &pipe,
        &[
            Bind::all(&btab),
            Bind::all(&bqa),
            Bind::all(&bda),
            Bind::all(&by),
            Bind::all(&bkv),
        ],
        &pc(&[rows as u32, cols as u32, kind, 0]),
        [(rows as u32).div_ceil(8), 2, 1],
    )
    .unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let raw = vk.download(&by, (2 * rows * 4) as u64).unwrap();
    let got: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    for g in 0..2 {
        let w = if g == 0 { &w0 } else { &w1 };
        let (d, qs) = &qs_all[g];
        let want: Vec<f32> = (0..rows)
            .map(|r| {
                vec_dot(
                    GgmlType::Q5K,
                    &w[r * 176..(r + 1) * 176],
                    std::slice::from_ref(d),
                    qs,
                )
                .unwrap()
            })
            .collect();
        for r in 0..rows {
            let (gotv, wantv) = (got[g * rows + r], want[r]);
            let diff = (f64::from(gotv) - f64::from(wantv)).abs();
            let scale = f64::from(wantv.abs()).max(1.0);
            assert!(
                diff <= 1e-5 * scale,
                "slot {g} row {r}: got {gotv} want {wantv} diff {diff:.2e}"
            );
        }
    }
    vk.free_recorder(rec);
    for b in [bw0, bw1, bqa, bda, by, bkv, btab] {
        vk.free_buffer(b);
    }
    vk.free_pipeline(pipe);
}
