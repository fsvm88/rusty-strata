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

#[test]
fn four_pair_slots_match_scalar_slots_bit_for_bit() {
    let Ok(vk) = Vulkan::new() else { return };
    if !vk.buffer_device_address() {
        return;
    }
    let (Some(p1), Some(p4)) = (
        shader("kquant_matvec_slots"),
        shader("kquant_matvec_slots4"),
    ) else {
        return;
    };
    let scalar = vk.pipeline(p1, 5, 16, None).unwrap();
    let quad = vk.pipeline(p4, 5, 16, None).unwrap();
    let mut rng = Rng(0x5107_0005);
    let rows = 8usize;
    // kinds 0/1/2 are Q4_K/Q5_K/Q6_K; 5 pairs exercise the padded tail of the second four-pair group.
    for (kind, cols, np) in [
        (0u32, 2048usize, 4usize),
        (1, 2048, 4),
        (2, 512, 4),
        (0, 1024, 5),
        (1, 2048, 6),
        (2, 512, 7),
    ] {
        let blocks = cols / 256;
        let block = match kind {
            0 => 144usize,
            1 => 176usize,
            _ => 210usize,
        };
        let n = rows * blocks * block;
        let mut w = vec![0u8; n];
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
        let padded = w.len().next_multiple_of(4) + 8;
        w.resize(padded, 0);
        let bw = vk.buffer(w.len() as u64).unwrap();
        vk.upload(&bw, &w).unwrap();
        // `np` activation rows (Q8_K), each pair reads its own row.
        let mut qa = Vec::new();
        let mut da = Vec::new();
        for _ in 0..np {
            let act: Vec<f32> = (0..cols).map(|_| rng.unit() * 2.0).collect();
            for b in quantize_q8_k(&act) {
                for word_i in 0..64 {
                    let mut word = [0u8; 4];
                    for j in 0..4 {
                        word[j] = b.qs[word_i * 4 + j] as u8;
                    }
                    qa.extend_from_slice(&u32::from_le_bytes(word).to_le_bytes());
                }
                da.push(b.d);
            }
        }
        let bqa = vk.buffer(qa.len() as u64).unwrap();
        vk.upload(&bqa, &qa).unwrap();
        let bda = vk.buffer((da.len() * 4) as u64).unwrap();
        let da_bytes: Vec<u8> = da.iter().flat_map(|v| v.to_le_bytes()).collect();
        vk.upload(&bda, &da_bytes).unwrap();
        let bkv = vk.buffer(4).unwrap();
        vk.upload(&bkv, &0u32.to_le_bytes()).unwrap();
        let addr = bw.device_address();
        let mut scalar_info = Vec::new();
        for g in 0..np {
            scalar_info.extend_from_slice(&(addr as u32).to_le_bytes());
            scalar_info.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
            scalar_info.extend_from_slice(&(g as u32).to_le_bytes());
            scalar_info.extend_from_slice(&((g * blocks) as u32).to_le_bytes());
        }
        let groups = np.div_ceil(4);
        let mut quad_info = Vec::new();
        for grp in 0..groups {
            let first = grp * 4;
            for k in 0..4 {
                let g = first + k;
                quad_info.extend_from_slice(&(addr as u32).to_le_bytes());
                quad_info.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
                if g < np {
                    quad_info.extend_from_slice(&(g as u32).to_le_bytes());
                    quad_info.extend_from_slice(&((g * blocks) as u32).to_le_bytes());
                } else {
                    // inactive padded entries: output bit 31, activation base of the group's first pair
                    quad_info.extend_from_slice(&0x8000_0000u32.to_le_bytes());
                    quad_info.extend_from_slice(&((first * blocks) as u32).to_le_bytes());
                }
            }
        }
        let btab1 = vk.buffer(scalar_info.len() as u64).unwrap();
        vk.upload(&btab1, &scalar_info).unwrap();
        let btab4 = vk.buffer(quad_info.len() as u64).unwrap();
        vk.upload(&btab4, &quad_info).unwrap();
        let y1 = vk.buffer((np * rows * 4) as u64).unwrap();
        // Extra rows check that the padded group tail never writes past the real pair count.
        let y4 = vk.buffer(((groups * 4) * rows * 4) as u64).unwrap();
        vk.upload(&y4, &vec![0u8; groups * 4 * rows * 4]).unwrap();
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &scalar,
            &[
                Bind::all(&btab1),
                Bind::all(&bqa),
                Bind::all(&bda),
                Bind::all(&y1),
                Bind::all(&bkv),
            ],
            &pc(&[rows as u32, cols as u32, kind, 0]),
            [(rows as u32).div_ceil(8), np as u32, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &quad,
            &[
                Bind::all(&btab4),
                Bind::all(&bqa),
                Bind::all(&bda),
                Bind::all(&y4),
                Bind::all(&bkv),
            ],
            &pc(&[rows as u32, cols as u32, kind, 0]),
            [(rows as u32).div_ceil(8), groups as u32, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        let a = vk.download(&y1, (np * rows * 4) as u64).unwrap();
        let b = vk.download(&y4, (groups * 4 * rows * 4) as u64).unwrap();
        assert_eq!(
            a.as_slice(),
            &b[..a.len()],
            "kind {kind} np {np}: scalar and 4-pair outputs differ"
        );
        assert!(
            b[a.len()..].iter().all(|&byte| byte == 0),
            "kind {kind} np {np}: padded group wrote past the real pair count"
        );
        vk.free_recorder(rec);
        for buf in [bw, bqa, bda, bkv, btab1, btab4, y1, y4] {
            vk.free_buffer(buf);
        }
    }
    vk.free_pipeline(scalar);
    vk.free_pipeline(quad);
}

#[test]
fn coop_grouped_kquant_matches_scalar_slots() {
    let Ok(vk) = Vulkan::new() else { return };
    if !vk.buffer_device_address() {
        return;
    }
    let (Some(p1), Some(pcoop)) = (shader("kquant_matvec_slots"), shader("kquant_matvec_coop"))
    else {
        return;
    };
    let scalar = vk.pipeline(p1, 5, 16, None).unwrap();
    let coop = vk.pipeline(pcoop, 5, 16, Some(32)).unwrap();
    let mut rng = Rng(0x5107_0006);
    let rows = 128usize;
    let cols = 512usize;
    let blocks = cols / 256;
    let np = 200usize;
    let groups = np.div_ceil(128);
    for kind in 0u32..=2u32 {
        let block = match kind {
            0 => 144usize,
            1 => 176usize,
            _ => 210usize,
        };
        let n = rows * blocks * block;
        let mut w = vec![0u8; n];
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
        let padded = w.len().next_multiple_of(4) + 8;
        w.resize(padded, 0);
        let bw = vk.buffer(w.len() as u64).unwrap();
        vk.upload(&bw, &w).unwrap();
        let mut qa = Vec::new();
        let mut da = Vec::new();
        for _ in 0..np {
            let act: Vec<f32> = (0..cols).map(|_| rng.unit() * 2.0).collect();
            for b in quantize_q8_k(&act) {
                for word_i in 0..64 {
                    let mut word = [0u8; 4];
                    for j in 0..4 {
                        word[j] = b.qs[word_i * 4 + j] as u8;
                    }
                    qa.extend_from_slice(&u32::from_le_bytes(word).to_le_bytes());
                }
                da.push(b.d);
            }
        }
        let bqa = vk.buffer(qa.len() as u64).unwrap();
        vk.upload(&bqa, &qa).unwrap();
        let bda = vk.buffer((da.len() * 4) as u64).unwrap();
        let da_bytes: Vec<u8> = da.iter().flat_map(|v| v.to_le_bytes()).collect();
        vk.upload(&bda, &da_bytes).unwrap();
        let bkv = vk.buffer(4).unwrap();
        vk.upload(&bkv, &0u32.to_le_bytes()).unwrap();
        let addr = bw.device_address();
        let mut scalar_info = Vec::new();
        for g in 0..np {
            scalar_info.extend_from_slice(&(addr as u32).to_le_bytes());
            scalar_info.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
            scalar_info.extend_from_slice(&(g as u32).to_le_bytes());
            scalar_info.extend_from_slice(&((g * blocks) as u32).to_le_bytes());
        }
        let mut coop_info = Vec::new();
        for grp in 0..groups {
            let first = grp * 128;
            for k in 0..128 {
                let g = first + k;
                coop_info.extend_from_slice(&(addr as u32).to_le_bytes());
                coop_info.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
                if g < np {
                    coop_info.extend_from_slice(&(g as u32).to_le_bytes());
                    coop_info.extend_from_slice(&((g * blocks) as u32).to_le_bytes());
                } else {
                    coop_info.extend_from_slice(&0x8000_0000u32.to_le_bytes());
                    coop_info.extend_from_slice(&0u32.to_le_bytes());
                }
            }
        }
        let btab1 = vk.buffer(scalar_info.len() as u64).unwrap();
        vk.upload(&btab1, &scalar_info).unwrap();
        let btabc = vk.buffer(coop_info.len() as u64).unwrap();
        vk.upload(&btabc, &coop_info).unwrap();
        let y1 = vk.buffer((np * rows * 4) as u64).unwrap();
        let yc = vk.buffer((groups * 128 * rows * 4) as u64).unwrap();
        vk.upload(&yc, &vec![0u8; groups * 128 * rows * 4]).unwrap();
        let mut rec = vk.record().unwrap();
        vk.dispatch(
            &mut rec,
            &scalar,
            &[
                Bind::all(&btab1),
                Bind::all(&bqa),
                Bind::all(&bda),
                Bind::all(&y1),
                Bind::all(&bkv),
            ],
            &pc(&[rows as u32, cols as u32, kind, 0]),
            [(rows as u32).div_ceil(8), np as u32, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.dispatch(
            &mut rec,
            &coop,
            &[
                Bind::all(&btabc),
                Bind::all(&bqa),
                Bind::all(&bda),
                Bind::all(&yc),
                Bind::all(&bkv),
            ],
            &pc(&[rows as u32, cols as u32, kind, 0]),
            [(rows as u32).div_ceil(64), groups as u32, 1],
        )
        .unwrap();
        vk.barrier(&mut rec);
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        let a = vk.download(&y1, (np * rows * 4) as u64).unwrap();
        let b = vk.download(&yc, (groups * 128 * rows * 4) as u64).unwrap();
        let av: Vec<f32> = a
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let bv: Vec<f32> = b
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let mut max = 0f32;
        let mut scale = 0f32;
        for i in 0..np * rows {
            let d = (av[i] - bv[i]).abs();
            max = max.max(d);
            scale = scale.max(av[i].abs());
        }
        let rel = max / scale.max(1e-6);
        eprintln!("coop grouped kind {kind}: rel {rel:.3e}");
        assert!(rel < 5e-3, "coop grouped kind {kind}: rel {rel:.3e}");
        assert!(
            bv[np * rows..].iter().all(|&v| v == 0.0),
            "coop grouped kind {kind}: padded group wrote past the real pairs"
        );
        vk.free_recorder(rec);
        for buf in [bw, bqa, bda, bkv, btab1, btabc, y1, yc] {
            vk.free_buffer(buf);
        }
    }
    vk.free_pipeline(scalar);
    vk.free_pipeline(coop);
}

#[test]
fn production_shape_q5_q6_slots_match_scalar_within_rounding() {
    let Ok(vk) = Vulkan::new() else { return };
    if !vk.buffer_device_address() {
        return;
    }
    let Some(ps) = shader("kquant_matvec_slots") else {
        return;
    };
    let pipe = vk.pipeline(ps, 5, 16, None).unwrap();
    let mut rng = Rng(0x5107_0007);
    for (kind, rows, cols) in [(1u32, 512usize, 2048usize), (2, 512, 2048), (2, 2048, 512)] {
        let blocks = cols / 256;
        let block = if kind == 1 { 176usize } else { 210usize };
        let mut w = vec![0u8; rows * blocks * block];
        for blk in w.chunks_exact_mut(block) {
            for x in blk.iter_mut() {
                *x = (rng.next() & 0xFF) as u8;
            }
            if kind == 2 {
                let d = f32_to_f16(0.001 + 0.002 * rng.unit().abs()).to_le_bytes();
                blk[208..210].copy_from_slice(&d);
                for b in &mut blk[192..208] {
                    *b = (*b & 0x1F) as i8 as u8;
                }
            } else {
                let d = f32_to_f16(0.004 + 0.012 * rng.unit().abs()).to_le_bytes();
                let dmin = f32_to_f16(0.002 + 0.006 * rng.unit().abs()).to_le_bytes();
                blk[0..2].copy_from_slice(&d);
                blk[2..4].copy_from_slice(&dmin);
            }
        }
        let padded = w.len().next_multiple_of(4) + 8;
        w.resize(padded, 0);
        let bw = vk.buffer(w.len() as u64).unwrap();
        vk.upload(&bw, &w).unwrap();
        let act: Vec<f32> = (0..cols).map(|_| rng.unit() * 2.0).collect();
        let q8 = quantize_q8_k(&act);
        let mut qa = Vec::new();
        let mut da = Vec::new();
        for b in &q8 {
            for word_i in 0..64 {
                let mut word = [0u8; 4];
                for j in 0..4 {
                    word[j] = b.qs[word_i * 4 + j] as u8;
                }
                qa.extend_from_slice(&u32::from_le_bytes(word).to_le_bytes());
            }
            da.push(b.d);
        }
        let bqa = vk.buffer(qa.len() as u64).unwrap();
        vk.upload(&bqa, &qa).unwrap();
        let bda = vk.buffer((da.len() * 4) as u64).unwrap();
        vk.upload(
            &bda,
            &da.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap();
        let by = vk.buffer((rows * 4) as u64).unwrap();
        let bkv = vk.buffer(4).unwrap();
        vk.upload(&bkv, &0u32.to_le_bytes()).unwrap();
        let addr = bw.device_address();
        let mut info = Vec::new();
        info.extend_from_slice(&(addr as u32).to_le_bytes());
        info.extend_from_slice(&((addr >> 32) as u32).to_le_bytes());
        info.extend_from_slice(&0u32.to_le_bytes());
        info.extend_from_slice(&0u32.to_le_bytes());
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
            [(rows as u32).div_ceil(8), 1, 1],
        )
        .unwrap();
        vk.finish(&rec).unwrap();
        vk.submit(&rec).unwrap();
        vk.free_recorder(rec);
        let raw = vk.download(&by, (rows * 4) as u64).unwrap();
        let got: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let (d, qs) = {
            let q8 = strata_engine::quant::quantize_q8_k(&act);
            let d: Vec<f32> = q8.iter().map(|b| b.d).collect();
            let qs: Vec<i8> = q8.iter().flat_map(|b| b.qs).collect();
            (d, qs)
        };
        let ty = if kind == 1 {
            GgmlType::Q5K
        } else {
            GgmlType::Q6K
        };
        for r in [0usize, 1, 7, 8, rows / 2, rows - 2, rows - 1] {
            let row = &w[r * blocks * block..(r + 1) * blocks * block];
            let want = vec_dot(ty, row, &d, &qs).unwrap();
            let diff = (f64::from(got[r]) - f64::from(want)).abs();
            let scale = f64::from(want.abs()).max(1.0);
            assert!(
                diff <= 2e-5 * scale,
                "kind {kind} rows {rows} cols {cols} row {r}: got {} want {want} diff {diff:.2e}",
                got[r]
            );
        }
        for buf in [bw, bqa, bda, by, bkv, btab] {
            vk.free_buffer(buf);
        }
    }
    vk.free_pipeline(pipe);
}
