//! The Qwen4 multi-token k-quant matvec (`kquant_matvec_t`, GLSL exception of ADR 0061) against
//! T single-token dispatches of `kquant_matvec` (bit-for-bit) and `strata_gguf::vecdot` on the same
//! random weight blocks and per-token quantised activations.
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
        7 => (256, 84),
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
            7 => {
                blk[80..82].copy_from_slice(&d);
                let dmin = f32_to_f16(0.002 + 0.006 * rng.unit().abs()).to_le_bytes();
                blk[82..84].copy_from_slice(&dmin);
            }
            _ => blk[0..2].copy_from_slice(&d),
        }
    }
    raw
}

/// One quantised activation row: `qa` words (`qa` bytes), block scales `d`, and the raw int8 values `qs` for the CPU reference.
fn quantise_row(kind: u32, act: &[f32]) -> (Vec<u8>, Vec<f32>, Vec<i8>) {
    let (qa_bytes, d, qs) = if kind == 4 {
        let blocks = quantize_q8_0(act);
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
        let blocks = quantize_q8_k(act);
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
    let qa: Vec<u8> = qa_bytes.iter().flat_map(|w| w.to_le_bytes()).collect();
    (qa, d, qs)
}

fn iq4nl_kvt(_kind: u32) -> Vec<u8> {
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

/// Runs `kquant_matvec` for one token row and returns its `rows` outputs.
fn run_single(
    vk: &Vulkan,
    pipe: &strata_vulkan::Pipeline,
    kind: u32,
    rows: usize,
    cols: usize,
    wbuf: &[u8],
    qa: &[u8],
    d: &[f32],
    kvt: &[u8],
) -> Vec<f32> {
    let bw = vk.buffer(wbuf.len() as u64).expect("w");
    vk.upload(&bw, wbuf).expect("up w");
    let bqa = vk.buffer(qa.len() as u64).expect("qa");
    vk.upload(&bqa, qa).expect("up qa");
    let bda = vk.buffer((d.len() * 4) as u64).expect("da");
    vk.upload(&bda, &bytes(d)).expect("up da");
    let by = vk.buffer((rows * 4) as u64).expect("y");
    let bkv = vk.buffer(kvt.len() as u64).expect("kvt");
    vk.upload(&bkv, kvt).expect("up kvt");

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
    got
}

/// Runs `kquant_matvec_t` or a tiled variant (`tile` tokens per workgroup; 1 for `kquant_matvec_t`) for `t_count` tokens,
/// optionally with room and workgroups for `extra_tokens` rows past `pc.T`, which must stay untouched.
fn run_multi(
    vk: &Vulkan,
    pipe: &strata_vulkan::Pipeline,
    kind: u32,
    rows: usize,
    cols: usize,
    wbuf: &[u8],
    qa: &[u8],
    d: &[f32],
    kvt: &[u8],
    t_count: usize,
    extra_tokens: usize,
    tile: usize,
) -> Vec<f32> {
    let total_tokens = t_count + extra_tokens;
    let bw = vk.buffer(wbuf.len() as u64).expect("w");
    vk.upload(&bw, wbuf).expect("up w");
    let bqa = vk.buffer(qa.len() as u64).expect("qa");
    vk.upload(&bqa, qa).expect("up qa");
    let bda = vk.buffer((d.len() * 4) as u64).expect("da");
    vk.upload(&bda, &bytes(d)).expect("up da");
    let y0: Vec<f32> = (0..total_tokens * rows)
        .map(|i| f32::from_bits(0x7fc0_0000 + i as u32))
        .collect();
    let by = vk.buffer((y0.len() * 4) as u64).expect("y");
    vk.upload(&by, &bytes(&y0)).expect("up y sentinel");
    let bkv = vk.buffer(kvt.len() as u64).expect("kvt");
    vk.upload(&bkv, kvt).expect("up kvt");

    let push = pc(&[rows as u32, cols as u32, kind, t_count as u32]);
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
        [
            rows.div_ceil(8) as u32,
            total_tokens.div_ceil(tile) as u32,
            1,
        ],
    )
    .expect("dispatch");
    vk.finish(&rec).expect("finish");
    vk.submit(&rec).expect("submit");
    let mut got = floats(&vk.download(&by, (y0.len() * 4) as u64).expect("down"));
    vk.free_recorder(rec);
    vk.free_buffer(bw);
    vk.free_buffer(bqa);
    vk.free_buffer(bda);
    vk.free_buffer(by);
    vk.free_buffer(bkv);
    assert_eq!(got.len(), y0.len(), "output length");
    // Tokens at or past pc.T must be untouched.
    for i in t_count * rows..got.len() {
        assert_eq!(
            got[i].to_bits(),
            y0[i].to_bits(),
            "token beyond T wrote y[{i}]"
        );
    }
    got.truncate(t_count * rows);
    got
}

fn check_kind(
    vk: &Vulkan,
    single: &strata_vulkan::Pipeline,
    multi: &strata_vulkan::Pipeline,
    kind: u32,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    t_counts: &[usize],
    rng: &mut Rng,
) {
    let (elems, block) = layout(kind);
    let row_bytes = (cols / elems) * block;
    let raw = random_weights(kind, rows, cols, rng);
    // Pad the weight words past the end: byte_word can touch the word after an unaligned block end.
    let mut wbuf = raw.clone();
    let padded = wbuf.len().next_multiple_of(4) + 8;
    wbuf.resize(padded, 0);
    let kvt = iq4nl_kvt(kind);

    for &t_count in t_counts {
        let mut qa_all = Vec::new();
        let mut d_all = Vec::new();
        let mut rows_qa = Vec::with_capacity(t_count);
        let mut rows_d = Vec::with_capacity(t_count);
        let mut cpu_want = Vec::with_capacity(t_count * rows);
        for t in 0..t_count {
            // Distinct activation per token so a wrong token offset shows up directly.
            let scale = 0.5 + 0.75 * t as f32;
            let act: Vec<f32> = (0..cols)
                .map(|i| rng.unit() * scale + if i % 37 == t { 0.25 } else { 0.0 })
                .collect();
            let (qa, d, qs) = quantise_row(kind, &act);
            qa_all.extend_from_slice(&qa);
            d_all.extend_from_slice(&d);
            for r in 0..rows {
                let row = &raw[r * row_bytes..(r + 1) * row_bytes];
                let want = if kind == 4 {
                    vec_dot_q8_0(ty, row, &d, &qs).expect("IQ4_NL vec_dot_q8_0")
                } else {
                    vec_dot(ty, row, &d, &qs).expect("vec_dot")
                };
                cpu_want.push(want);
            }
            rows_qa.push(qa);
            rows_d.push(d);
        }

        // Reference: one `kquant_matvec` dispatch per token row.
        let mut want_single = Vec::with_capacity(t_count * rows);
        for t in 0..t_count {
            let got = run_single(
                vk,
                single,
                kind,
                rows,
                cols,
                &wbuf,
                &rows_qa[t],
                &rows_d[t],
                &kvt,
            );
            assert_eq!(got.len(), rows);
            want_single.extend_from_slice(&got);
        }

        let got = run_multi(
            vk, multi, kind, rows, cols, &wbuf, &qa_all, &d_all, &kvt, t_count, 0, 1,
        );
        assert!(
            got.iter().any(|v| *v != 0.0),
            "all-zero output proves nothing (kind {kind}, T {t_count})"
        );
        for i in 0..t_count * rows {
            assert_eq!(
                got[i].to_bits(),
                want_single[i].to_bits(),
                "kind {kind} {rows}x{cols} T {t_count} token {} row {}: multi {} != single {}",
                i / rows,
                i % rows,
                got[i],
                want_single[i]
            );
            let diff = (f64::from(got[i]) - f64::from(cpu_want[i])).abs();
            let scale = f64::from(cpu_want[i].abs()).max(1.0);
            assert!(
                diff <= 1e-4 * scale,
                "kind {kind} {rows}x{cols} T {t_count} token {} row {}: got {}, cpu {} (|diff| {diff:.2e})",
                i / rows,
                i % rows,
                got[i],
                cpu_want[i]
            );
        }

        // Extra workgroup rows past pc.T must be ignored; check with two extra tokens.
        if t_count == 2 {
            let got_extra = run_multi(
                vk, multi, kind, rows, cols, &wbuf, &qa_all, &d_all, &kvt, t_count, 2, 1,
            );
            for i in 0..t_count * rows {
                assert_eq!(
                    got_extra[i].to_bits(),
                    want_single[i].to_bits(),
                    "kind {kind} {rows}x{cols} with extra workgroups changed token {} row {}",
                    i / rows,
                    i % rows
                );
            }
        }
        eprintln!("kquant_t kind {kind} {rows}x{cols} T {t_count}: ok");
    }
}

// covers S19-R107, S17d-R017
#[test]
fn kquant_matvec_t_matches_single_token() {
    let Some(vk) = device() else { return };
    let Some(spv_single) = shader("kquant_matvec") else {
        return;
    };
    let Some(spv_multi) = shader("kquant_matvec_t") else {
        panic!("kquant_matvec_t shader missing from the compiled table");
    };
    let single = vk
        .pipeline(spv_single, 5, 16, None)
        .expect("single pipeline");
    let multi = vk.pipeline(spv_multi, 5, 16, None).expect("multi pipeline");
    let mut rng = Rng(0x4b51_4e54_0054);
    let kinds = [
        (0u32, GgmlType::Q4K),
        (1, GgmlType::Q5K),
        (2, GgmlType::Q6K),
        (3, GgmlType::Iq4Xs),
        (4, GgmlType::Iq4Nl),
        (5, GgmlType::Iq2Xxs),
        (6, GgmlType::Iq3Xxs),
        (7, GgmlType::Q2K),
    ];
    let t_counts = [1usize, 2, 3, 4, 5];
    for (kind, ty) in kinds {
        // (3, 256): partial workgroup, one block; (10, 1536): two workgroups with a partial tail and
        // items beyond one per lane.
        check_kind(&vk, &single, &multi, kind, ty, 3, 256, &t_counts, &mut rng);
        check_kind(
            &vk, &single, &multi, kind, ty, 10, 1536, &t_counts, &mut rng,
        );
    }
    vk.free_pipeline(single);
    vk.free_pipeline(multi);
}

const KINDS: [(u32, GgmlType); 8] = [
    (0, GgmlType::Q4K),
    (1, GgmlType::Q5K),
    (2, GgmlType::Q6K),
    (3, GgmlType::Iq4Xs),
    (4, GgmlType::Iq4Nl),
    (5, GgmlType::Iq2Xxs),
    (6, GgmlType::Iq3Xxs),
    (7, GgmlType::Q2K),
];

/// Every tiled variant against one `kquant_matvec` dispatch per row, bit for bit, at each of `t_counts`. The rows of a
/// shorter chunk are the first rows of the longest one, so the reference runs once.
fn check_tiled(
    vk: &Vulkan,
    single: &strata_vulkan::Pipeline,
    tiled: &[(usize, strata_vulkan::Pipeline)],
    (kind, _): (u32, GgmlType),
    (rows, cols): (usize, usize),
    t_counts: &[usize],
    rng: &mut Rng,
) {
    let (elems, block) = layout(kind);
    let row_bytes = (cols / elems) * block;
    let raw = random_weights(kind, rows, cols, rng);
    assert_eq!(raw.len(), rows * row_bytes);
    let mut wbuf = raw;
    let padded = wbuf.len().next_multiple_of(4) + 8;
    wbuf.resize(padded, 0);
    let kvt = iq4nl_kvt(kind);

    let longest = t_counts.iter().copied().max().expect("a row count");
    let (mut qa_all, mut d_all, mut want) = (Vec::new(), Vec::new(), Vec::new());
    // bytes and scales per row, to cut a prefix
    let (mut qa_row, mut d_row) = (0, 0);
    for t in 0..longest {
        let scale = 0.5 + 0.05 * t as f32;
        let act: Vec<f32> = (0..cols)
            .map(|i| rng.unit() * scale + if i % 137 == t { 0.25 } else { 0.0 })
            .collect();
        let (qa, d, _) = quantise_row(kind, &act);
        (qa_row, d_row) = (qa.len(), d.len());
        want.extend(run_single(
            vk, single, kind, rows, cols, &wbuf, &qa, &d, &kvt,
        ));
        qa_all.extend_from_slice(&qa);
        d_all.extend_from_slice(&d);
    }
    assert!(want.iter().any(|v| *v != 0.0), "all-zero proves nothing");

    for &(tile, ref pipe) in tiled {
        for &t in t_counts {
            // room for a whole tile past T: the unused slots of the last workgroup and one workgroup more
            let got = run_multi(
                vk,
                pipe,
                kind,
                rows,
                cols,
                &wbuf,
                &qa_all[..t * qa_row],
                &d_all[..t * d_row],
                &kvt,
                t,
                tile,
                tile,
            );
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "tile {tile} kind {kind} {rows}x{cols} T {t} token {} row {}: {g} != {w}",
                    i / rows,
                    i % rows,
                );
            }
        }
        eprintln!("kquant_tiled tile {tile} kind {kind} {rows}x{cols}: ok");
    }
}

// covers S19-R194, S19-R107
#[test]
fn kquant_matvec_tiled_matches_single_token_at_every_row_count() {
    let Some(vk) = device() else { return };
    let Some(spv_single) = shader("kquant_matvec") else {
        return;
    };
    let single = vk
        .pipeline(spv_single, 5, 16, None)
        .expect("single pipeline");
    let tiled: Vec<(usize, strata_vulkan::Pipeline)> = [8, 16]
        .into_iter()
        .map(|tile| {
            let name = if tile == 8 {
                "kquant_matvec_tiled"
            } else {
                "kquant_matvec_tiled16"
            };
            let spv = shader(name).unwrap_or_else(|| panic!("{name} missing from the table"));
            (tile, vk.pipeline(spv, 5, 16, None).expect("tiled pipeline"))
        })
        .collect();
    let mut rng = Rng(0x4b51_7469_6c65);
    let every: Vec<usize> = (1..=128).collect();
    let edges = [1, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65, 128];
    for kind in KINDS {
        // a partial workgroup of matrix rows, one block; then two workgroups with a tail and several items per lane
        check_tiled(&vk, &single, &tiled, kind, (3, 256), &every, &mut rng);
        check_tiled(&vk, &single, &tiled, kind, (10, 1536), &edges, &mut rng);
    }
    vk.free_pipeline(single);
    for (_, p) in tiled {
        vk.free_pipeline(p);
    }
}
