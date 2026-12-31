//! The Qwen4 k-quant single-activation matvec (`kquant_matvec`, GLSL exception of ADR 0061) against
//! `strata_gguf::vecdot` on the same random weight blocks and quantised activation.
#![allow(missing_docs, clippy::too_many_arguments, clippy::needless_range_loop)]

mod common;
use common::{Rng, bytes, device, floats, pc};
use strata_engine::quant::{quantize_q8_0, quantize_q8_k};
use strata_gguf::vecdot::{
    iq2xxs_grid, iq3xxs_grid, ksigns_iq2xs, kvalues_iq4nl, vec_dot, vec_dot_q8_0,
};
use strata_gguf::{GgmlType, f16_to_f32, f32_to_f16};
use strata_vulkan::{Bind, Vulkan, shader};

/// `(values per block, bytes per block)` of the kernel kind.
fn layout(kind: u32) -> (usize, usize) {
    match kind {
        0 => (256, 144),
        1 => (256, 176),
        2 => (256, 210),
        3 => (256, 136),
        4 => (32, 18),
        5 => (256, 66),
        _ => (256, 98),
    }
}

/// Random raw weight rows of `rows` x `cols` for `kind`: random quant bytes and packed scales, with small finite f16 scale fields
/// (so every block is valid and the dot is moderate).
fn random_weights(kind: u32, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let (elems, block) = layout(kind);
    assert_eq!(cols % elems, 0, "cols {cols} is not whole blocks");
    let mut raw = vec![0u8; rows * (cols / elems) * block];
    for blk in raw.chunks_exact_mut(block) {
        for x in blk.iter_mut() {
            *x = (rng.next() & 0xFF) as u8;
        }
        let d = f32_to_f16(0.004 + 0.012 * rng.unit().abs()).to_le_bytes();
        match kind {
            0 | 1 => {
                blk[0..2].copy_from_slice(&d);
                let dmin = f32_to_f16(0.002 + 0.006 * rng.unit().abs()).to_le_bytes();
                blk[2..4].copy_from_slice(&dmin);
            }
            2 => blk[208..210].copy_from_slice(&d),
            _ => blk[0..2].copy_from_slice(&d),
        }
    }
    raw
}

fn kvt_table() -> Vec<u8> {
    let mut words: Vec<u32> = kvalues_iq4nl()
        .iter()
        .map(|&v| u32::from(v as u8))
        .collect();
    for &e in iq2xxs_grid() {
        words.push(e as u32);
        words.push((e >> 32) as u32);
    }
    words.extend_from_slice(iq3xxs_grid());
    words.extend(ksigns_iq2xs().iter().map(|&b| u32::from(b)));
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn run_kind(
    vk: &Vulkan,
    pipe: &strata_vulkan::Pipeline,
    kind: u32,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    rng: &mut Rng,
) {
    let (elems, block) = layout(kind);
    let row_bytes = (cols / elems) * block;
    let raw = random_weights(kind, rows, cols, rng);
    let act: Vec<f32> = (0..cols).map(|_| rng.unit() * 2.0).collect();

    // Quantise the single activation row and pack it as the kernel's `qa` words and `da` scales; the same `d`/`qs` feed the CPU
    // reference.
    let (qa_words, d, qs) = if kind == 4 {
        let blocks = quantize_q8_0(&act);
        let mut qa_words = Vec::with_capacity(blocks.len() * 8);
        let mut d = Vec::with_capacity(blocks.len());
        let mut qs = Vec::with_capacity(blocks.len() * 32);
        for b in &blocks {
            for w in 0..8 {
                let mut word = [0u8; 4];
                for j in 0..4 {
                    word[j] = b.qs[w * 4 + j] as u8;
                }
                qa_words.push(u32::from_le_bytes(word));
            }
            d.push(f16_to_f32(b.d));
            qs.extend_from_slice(&b.qs);
        }
        (qa_words, d, qs)
    } else {
        let blocks = quantize_q8_k(&act);
        let mut qa_words = Vec::with_capacity(blocks.len() * 64);
        let mut d = Vec::with_capacity(blocks.len());
        let mut qs = Vec::with_capacity(blocks.len() * 256);
        for b in &blocks {
            for w in 0..64 {
                let mut word = [0u8; 4];
                for j in 0..4 {
                    word[j] = b.qs[w * 4 + j] as u8;
                }
                qa_words.push(u32::from_le_bytes(word));
            }
            d.push(b.d);
            qs.extend_from_slice(&b.qs);
        }
        (qa_words, d, qs)
    };
    let qa: Vec<u8> = qa_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let want: Vec<f32> = (0..rows)
        .map(|r| {
            let row = &raw[r * row_bytes..(r + 1) * row_bytes];
            if kind == 4 {
                vec_dot_q8_0(ty, row, &d, &qs).expect("IQ4_NL vec_dot_q8_0")
            } else {
                vec_dot(ty, row, &d, &qs).expect("vec_dot")
            }
        })
        .collect();

    // Pad the weight words past the end: byte_word can touch the word after an unaligned block end.
    let mut wbuf = raw;
    let padded = wbuf.len().next_multiple_of(4) + 8;
    wbuf.resize(padded, 0);
    let kvt = kvt_table();

    let bw = vk.buffer(wbuf.len() as u64).expect("w");
    vk.upload(&bw, &wbuf).expect("up w");
    let bqa = vk.buffer(qa.len() as u64).expect("qa");
    vk.upload(&bqa, &qa).expect("up qa");
    let bda = vk.buffer((d.len() * 4) as u64).expect("da");
    vk.upload(&bda, &bytes(&d)).expect("up da");
    let by = vk.buffer((rows * 4) as u64).expect("y");
    let bkv = vk.buffer(kvt.len() as u64).expect("kvt");
    vk.upload(&bkv, &kvt).expect("up kvt");

    let push = pc(&[rows as u32, cols as u32, kind, 0]);
    let mut rec = vk.record().expect("rec");
    vk.dispatch(
        &mut rec,
        pipe,
        &[
            Bind::all(&bw),
            Bind::all(&bqa),
            Bind::all(&bda),
            Bind::all(&by),
            Bind::all(&bkv),
        ],
        &push,
        [rows.div_ceil(8) as u32, 1, 1],
    )
    .expect("dispatch");
    vk.finish(&rec).expect("finish");
    vk.submit(&rec).expect("submit");
    let got = floats(&vk.download(&by, (rows * 4) as u64).expect("down"));
    vk.free_recorder(rec);
    vk.free_buffer(bw);
    vk.free_buffer(bqa);
    vk.free_buffer(bda);
    vk.free_buffer(by);
    vk.free_buffer(bkv);

    assert_eq!(got.len(), rows, "output length");
    assert!(
        got.iter().any(|v| *v != 0.0),
        "all-zero output proves nothing"
    );
    // the requirement is norm-wise; rows of the two small shapes are also held one by one
    let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>().sqrt();
    let off = norm(
        &mut got
            .iter()
            .zip(&want)
            .map(|(&g, &w)| f64::from(g) - f64::from(w)),
    );
    let size = norm(&mut want.iter().map(|&w| f64::from(w)));
    assert!(
        off <= 1e-5 * size,
        "kind {kind} {rows}x{cols}: norm-wise {off:.2e} of {size:.2e}"
    );
    let mut worst = 0f64;
    let per_row = if matches!((rows, cols), (3, 256) | (10, 1536)) {
        rows
    } else {
        0
    };
    for r in 0..per_row {
        let (g, w) = (got[r], want[r]);
        let diff = (f64::from(g) - f64::from(w)).abs();
        let scale = f64::from(w.abs()).max(1.0);
        assert!(
            diff <= 1e-5 * scale,
            "kind {kind} {rows}x{cols} row {r}: got {g}, want {w} (|diff| {diff:.2e}, bound {:.2e})",
            1e-5 * scale
        );
        worst = worst.max(diff / scale);
    }
    eprintln!("kquant kind {kind} {rows}x{cols}: worst {worst:.2e}");
}

// covers S19-R023, S19-R026, S19-R027, S19-R033, S19-R030
#[test]
fn kquant_matvec_matches_the_cpu() {
    let Some(vk) = device() else { return };
    let Some(spv) = shader("kquant_matvec") else {
        return;
    };
    let pipe = vk.pipeline(spv, 5, 16, None).expect("pipeline");
    let mut rng = Rng(0x4b51_4e54);
    let kinds = [
        (0u32, GgmlType::Q4K),
        (1, GgmlType::Q5K),
        (2, GgmlType::Q6K),
        (3, GgmlType::Iq4Xs),
        (4, GgmlType::Iq4Nl),
        (5, GgmlType::Iq2Xxs),
        (6, GgmlType::Iq3Xxs),
    ];
    for (kind, ty) in kinds {
        // (3, 256): a partial workgroup; (10, 1536): two workgroups with a partial tail, and items beyond one per lane.
        run_kind(&vk, &pipe, kind, ty, 3, 256, &mut rng);
        run_kind(&vk, &pipe, kind, ty, 10, 1536, &mut rng);
    }
    // one row, one over a workgroup's worth of rows, and the widest row count a `u16` indexes (their own generator, so
    // the data of the two shapes above stays what it was)
    let mut rng = Rng(0x4b51_0030);
    for (kind, ty) in kinds {
        for (rows, cols) in [(1, 256), (7, 256), (33, 512), (65_535, 256)] {
            run_kind(&vk, &pipe, kind, ty, rows, cols, &mut rng);
        }
    }
    vk.free_pipeline(pipe);
}
