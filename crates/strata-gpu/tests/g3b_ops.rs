//! Per-op checks of the G3b device pieces (spec S19-R049, S19-R050, S19-R052) against the engine's own functions.
mod common;

use common::{Rng, gpu_or_skip, rel_err, unit_vec};
use strata_engine::linear::Matrix;
use strata_engine::quant::ActQuant;
use strata_engine::rope::rope_text_interleaved;
use strata_gguf::GgmlType;
use strata_gpu::{EmbedKind, ExpertDims, Gpu, Graph, Ops, RopeStyle, WeightKind};

/// Reads `n` f32 values the graph's `out` buffer holds after one execution.
fn read(gpu: &Gpu, graph: &Graph, out: &wgpu::Buffer, n: usize) -> Vec<f32> {
    let staging = gpu.staging((n * 4) as u64);
    graph
        .execute(gpu, Some((out, &staging, (n * 4) as u64)))
        .expect("graph");
    gpu.map_read_f32(&staging, n).expect("readback")
}

fn f32_rows(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    (0..rows * cols)
        .flat_map(|_| (rng.unit() * 0.5).to_le_bytes())
        .collect()
}

// covers S19-R049
#[test]
fn f32_matvec_and_expert_follow_the_cpu_order() {
    let Some(gpu) = gpu_or_skip("f32_matvec_and_expert_follow_the_cpu_order") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x3B_0001);
    let (rows, cols) = (37, 256);
    let w = f32_rows(&mut rng, rows, cols);
    let x = unit_vec(&mut rng, cols);
    let got = ops
        .matvec_kind_host(WeightKind::F32, &w, rows, cols, &x)
        .expect("f32 matvec");
    let m = Matrix::new(&w, GgmlType::F32, rows, cols).expect("matrix");
    let mut want = vec![0f32; rows];
    m.matvec(&x, &mut want);
    let err = rel_err(&got, &want);
    println!("f32 matvec rel err {err:.3e}");
    assert!(err < 1e-6, "f32 matvec relative error {err}");

    // grouped expert form: 4 experts, 3 slots with ids [2, 0, 3], one shared activation
    let (er, ec, ne) = (21usize, 256usize, 4usize);
    let stack = f32_rows(&mut rng, ne * er, ec);
    let ids = [2u32, 0, 3];
    let dims = ExpertDims {
        rows: er as u32,
        cols: ec as u32,
        slots: 3,
        per_slot: false,
    };
    let got = ops
        .expert_matvec_kind_host(WeightKind::F32, &stack, dims, &ids, &x)
        .expect("f32 expert matvec");
    let mut want = Vec::new();
    for &e in &ids {
        let me = Matrix::new(
            &stack[e as usize * er * ec * 4..(e as usize + 1) * er * ec * 4],
            GgmlType::F32,
            er,
            ec,
        )
        .expect("expert");
        let mut y = vec![0f32; er];
        me.matvec(&x, &mut y);
        want.extend(y);
    }
    let err = rel_err(&got, &want);
    println!("f32 expert matvec rel err {err:.3e}");
    assert!(err < 1e-6, "f32 expert relative error {err}");
}

// covers S19-R052
#[test]
fn norm_rope_pairs_adjacent_elements_like_the_engine() {
    let Some(gpu) = gpu_or_skip("norm_rope_pairs_adjacent_elements_like_the_engine") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x3B_0002);
    for (rows, hd, pos) in [(2usize, 64usize, 0u32), (4, 64, 7), (3, 16, 123)] {
        let x = unit_vec(&mut rng, rows * hd);
        let got = ops
            .rope_style_host(&x, rows, hd, pos, 10_000.0, RopeStyle::Norm)
            .expect("norm rope");
        let mut want = x.clone();
        for row in want.chunks_mut(hd) {
            rope_text_interleaved(row, hd, hd, pos, 10_000.0);
        }
        let err = rel_err(&got, &want);
        assert!(
            err < 1e-6,
            "norm rope rows {rows} hd {hd} pos {pos}: rel err {err}"
        );
        // NEOX stays the default and still differs from NORM for this shape (the flag is read)
        let neox = ops
            .rope_style_host(&x, rows, hd, pos, 10_000.0, RopeStyle::Neox)
            .expect("neox rope");
        if pos > 0 {
            assert!(rel_err(&neox, &want) > 1e-2, "NORM and NEOX must differ");
        }
    }
}

// covers S19-R050
#[test]
fn gather_is_bit_exact_against_the_engine_row() {
    let Some(gpu) = gpu_or_skip("gather_is_bit_exact_against_the_engine_row") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x3B_0003);
    let (vocab, e) = (11usize, 256usize);
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let f32s: Vec<f32> = unit_vec(&mut rng, vocab * e);
    let tables: Vec<(EmbedKind, GgmlType, Vec<u8>)> = vec![
        (
            EmbedKind::F32,
            GgmlType::F32,
            f32s.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            EmbedKind::F16,
            GgmlType::F16,
            f32s.iter()
                .flat_map(|v| strata_gguf::f32_to_f16(*v).to_le_bytes())
                .collect(),
        ),
        (
            EmbedKind::Bf16,
            GgmlType::Bf16,
            f32s.iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
        ),
        (EmbedKind::Q8_0, GgmlType::Q8_0, {
            let mut out = Vec::new();
            for _ in 0..vocab * e / 32 {
                out.extend(strata_gguf::f32_to_f16(0.01 + 0.02 * rng.unit().abs()).to_le_bytes());
                out.extend((0..32).map(|_| (rng.unit() * 120.0) as i8 as u8));
            }
            out
        }),
    ];
    for (kind, ty, table) in &tables {
        let dev_table = gpu.upload(table);
        for row in [0usize, 5, vocab - 1] {
            let tok = gpu.upload(&(row as u32).to_le_bytes());
            let out = gpu.buffer((e * 4) as u64, usage).expect("out");
            let mut g = Graph::new();
            g.push(ops.gather(&dev_table, *kind, &tok, &out, e as u32));
            let got = read(&gpu, &g, &out, e);
            let m = Matrix::new(table, *ty, vocab, e).expect("matrix");
            let mut want = vec![0f32; e];
            m.row_into(row, &mut want);
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{kind:?} row {row}: device gather differs from Matrix::row_into"
            );
        }
    }
}

/// A K-quant table of `vocab` rows of `e` values (`e` a multiple of 256): the `d` and `dmin` of each block are finite and
/// normal (set by hand at their offsets), the other bytes are random, so every scale, min, high bit and 6-bit value of
/// the blocks occurs. Q6_K and Q3_K have only `d` (at 208 and 108); Q2_K has `d` at 80 and `dmin` at 82.
fn kquant_table(rng: &mut Rng, ty: GgmlType, vocab: usize, e: usize) -> Vec<u8> {
    let bytes = match ty {
        GgmlType::Q2K => 84,
        GgmlType::Q3K => 110,
        GgmlType::Q4K => 144,
        GgmlType::Q5K => 176,
        GgmlType::Q6K => 210,
        other => panic!("{other:?} is not a K-quant gathered here"),
    };
    let mut out = Vec::with_capacity(vocab * e / 256 * bytes);
    for _ in 0..vocab * e / 256 {
        let mut blk: Vec<u8> = (0..bytes).map(|_| rng.byte()).collect();
        // magnitudes in [1e-4, 4e-4] (normal f16), either sign
        let mut finite = || {
            let sign = if rng.byte() & 1 == 0 { 1.0 } else { -1.0 };
            strata_gguf::f32_to_f16(sign * (1e-4 + 3e-4 * rng.unit().abs()))
        };
        match ty {
            GgmlType::Q6K => blk[208..210].copy_from_slice(&finite().to_le_bytes()),
            GgmlType::Q3K => blk[108..110].copy_from_slice(&finite().to_le_bytes()),
            GgmlType::Q2K => {
                blk[80..82].copy_from_slice(&finite().to_le_bytes());
                blk[82..84].copy_from_slice(&finite().to_le_bytes());
            }
            _ => {
                blk[0..2].copy_from_slice(&finite().to_le_bytes());
                blk[2..4].copy_from_slice(&finite().to_le_bytes());
            }
        }
        out.extend(blk);
    }
    out
}

// covers S19-R075
// covers S19-R050
#[test]
fn kquant_gather_is_bit_exact_against_the_engine_row() {
    let Some(gpu) = gpu_or_skip("kquant_gather_is_bit_exact_against_the_engine_row") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x3D_0001);
    // two blocks per row, so the block index inside a row is exercised
    let (vocab, e) = (11usize, 512usize);
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    for (kind, ty) in [
        (EmbedKind::Q2K, GgmlType::Q2K),
        (EmbedKind::Q3K, GgmlType::Q3K),
        (EmbedKind::Q4K, GgmlType::Q4K),
        (EmbedKind::Q5K, GgmlType::Q5K),
        (EmbedKind::Q6K, GgmlType::Q6K),
    ] {
        let table = kquant_table(&mut rng, ty, vocab, e);
        let dev_table = gpu.upload(&table);
        for row in [0usize, 5, vocab - 1] {
            let tok = gpu.upload(&(row as u32).to_le_bytes());
            let out = gpu.buffer((e * 4) as u64, usage).expect("out");
            let mut g = Graph::new();
            g.push(ops.gather(&dev_table, kind, &tok, &out, e as u32));
            let got = read(&gpu, &g, &out, e);
            let m = Matrix::new(&table, ty, vocab, e).expect("matrix");
            let mut want = vec![0f32; e];
            m.row_into(row, &mut want);
            let bad = got
                .iter()
                .zip(&want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                bad, 0,
                "{kind:?} row {row}: {bad} of {e} values differ from Matrix::row_into"
            );
        }
    }
}

// covers S19-R048
#[test]
fn router_input_rounding_is_exact_against_the_cpu_rule() {
    let Some(gpu) = gpu_or_skip("router_input_rounding_is_exact_against_the_cpu_rule") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x3B_0004);
    // midpoints of the f16 and bf16 grids (ties to even), subnormals, large magnitudes, signs, and random values
    let mut x: Vec<f32> = vec![
        1.0 + 2f32.powi(-11),
        1.0 + 3.0 * 2f32.powi(-11),
        1.0 + 2f32.powi(-8),
        1.0 + 3.0 * 2f32.powi(-8),
        -(1.0 + 2f32.powi(-11)),
        3.0e-6,
        -7.5e-8,
        2.4e-5,
        60000.0,
        -65000.0,
        1.0e-3 * 1.2345,
        0.0,
        -0.0,
    ];
    x.extend((0..243).map(|_| rng.unit() * 40.0));
    x.extend((0..256).map(|_| rng.unit() * 1.0e-3));
    let n = x.len();
    let usage =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let xb = gpu.upload(&common::f32_bytes_of(&x));
    let yb = gpu.buffer((n * 4) as u64, usage).expect("out");
    for (bf16, cpu) in [(false, ActQuant::F16), (true, ActQuant::Bf16)] {
        let mut g = Graph::new();
        g.push(ops.round_act(&xb, &yb, n as u32, bf16));
        let got = read(&gpu, &g, &yb, n);
        let want = cpu.apply(&x);
        let bad: Vec<usize> = (0..n)
            .filter(|&i| got[i].to_bits() != want[i].to_bits())
            .collect();
        assert!(
            bad.is_empty(),
            "bf16 = {bf16}: {} of {n} values round differently, first at {:?}: device {:?} cpu {:?}",
            bad.len(),
            bad.first(),
            bad.first().map(|&i| got[i]),
            bad.first().map(|&i| want[i])
        );
    }
}
