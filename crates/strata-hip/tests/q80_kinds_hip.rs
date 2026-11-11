//! The Q4_0, Q5_0, Q4_1, Q5_1 and MXFP4 matvecs of the HIP engine are the CPU engine's bit for bit (ADR 0025; spec S24-R001).
//!
//! The kinds read the Q8_0 quantisation of the activation (the kernel is `k_matvec_q80act_exact`, the CPU's
//! `q8_0_dot_with` / `mxfp4_dot_with` arithmetic). Skips when no device is visible.

mod common;
use common::f32_bytes;
use strata_engine::linear::Matrix;
use strata_gguf::GgmlType;
use strata_hip::{Hip, RowSel, RowsAct};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn byte(&mut self) -> u8 {
        (self.next() >> 56) as u8
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn blocks(rng: &mut Rng, ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let (bb, per) = (ty.block_bytes(), ty.block_elems());
    let mut out = vec![0u8; rows * cols / per * bb];
    for blk in out.chunks_mut(bb) {
        for b in blk.iter_mut() {
            *b = rng.byte();
        }
        match ty {
            GgmlType::Mxfp4 => blk[0] = 118 + rng.byte() % 14,
            _ => {
                let mag = 0.05 * (0.5 + 0.5 * rng.unit().abs());
                let d = if rng.byte() & 1 == 0 { mag } else { -mag };
                blk[..2].copy_from_slice(&strata_gguf::f32_to_f16(d).to_le_bytes());
                if matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1) {
                    // the block's `m` (S01-R034), either sign
                    let m = 0.05 * rng.unit();
                    blk[2..4].copy_from_slice(&strata_gguf::f32_to_f16(m).to_le_bytes());
                }
            }
        }
    }
    out
}

// covers S24-R001
// covers S01-R034
#[test]
fn q4_0_q5_0_q4_1_q5_1_and_mxfp4_matvecs_are_the_cpu_engines_bit_for_bit() {
    if !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().unwrap();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for ty in [
        GgmlType::Q4_0,
        GgmlType::Q5_0,
        GgmlType::Q4_1,
        GgmlType::Q5_1,
        GgmlType::Mxfp4,
    ] {
        for (cols, rows) in [
            (32usize, 5usize),
            (256, 33),
            (736, 77),
            (2048, 40),
            (2880, 9),
            (9216, 9),
        ] {
            let w = blocks(&mut rng, ty, rows, cols);
            let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 3.0).collect();
            let mut want = vec![0f32; rows];
            Matrix::new(&w, ty, rows, cols)
                .unwrap()
                .matvec(&x, &mut want);
            let wbuf = hip.buffer(&w).unwrap();
            let xbuf = hip.buffer(&f32_bytes(&x)).unwrap();
            let y = hip.alloc(rows * 4).unwrap();
            let nb = cols / 32;
            let (d, q) = (hip.alloc(nb * 2).unwrap(), hip.alloc(cols).unwrap());
            hip.quantize_q8_0(&xbuf, &d, &q, cols).unwrap();
            let sel = RowSel::rows(1, cols, nb, rows);
            hip.matvec_rows(ty, &wbuf, 0, RowsAct::Q8_0(&d, &q), &y, cols, rows, &sel)
                .unwrap();
            let got = hip.download_f32(&y, rows).unwrap();
            let bad = (0..rows)
                .filter(|&i| got[i].to_bits() != want[i].to_bits())
                .count();
            assert_eq!(bad, 0, "{ty:?} {rows}x{cols}: {bad} rows differ");
        }
    }
}

// covers S01-R034
/// The real Q4_1 / Q5_1 tensors of a model file through the CPU engine and the device, bit for bit (gated: set
/// `STRATA_REAL_Q51_GGUF` to a file that has such tensors, e.g. a Gemma 4 or Nemotron-3 Q4_K_M; up to 4 tensors of each
/// kind (a 3-D expert tensor: its first expert), the first 512 rows of each, one random activation per tensor).
#[test]
#[ignore = "real file: set STRATA_REAL_Q51_GGUF; run by hand"]
fn real_q4_1_and_q5_1_tensors_match_the_cpu_engine_bit_for_bit() {
    let Some(path) = std::env::var_os("STRATA_REAL_Q51_GGUF") else {
        eprintln!("SKIP: STRATA_REAL_Q51_GGUF not set");
        return;
    };
    if !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().unwrap();
    let set = strata_gguf::GgufSet::open(std::path::Path::new(&path)).unwrap();
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let mut seen = std::collections::HashMap::<GgmlType, usize>::new();
    let names: Vec<String> = set.tensor_names().map(str::to_owned).collect();
    for name in names {
        let info = set.tensor_info(&name).unwrap().clone();
        let ty = info.ty;
        if !matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1) || !(2..=3).contains(&info.dims.len()) {
            continue;
        }
        let n = seen.entry(ty).or_insert(0);
        if *n >= 4 {
            continue;
        }
        *n += 1;
        let (cols, all_rows) = (info.dims[0] as usize, info.dims[1] as usize);
        let rows = all_rows.min(512);
        let data = set.tensor_data(&name).unwrap();
        let w = &data[..rows * cols / 32 * ty.block_bytes()];
        let x: Vec<f32> = (0..cols).map(|_| rng.unit() * 3.0).collect();
        let mut want = vec![0f32; rows];
        Matrix::new(w, ty, rows, cols)
            .unwrap()
            .matvec(&x, &mut want);
        let wbuf = hip.buffer(w).unwrap();
        let xbuf = hip.buffer(&f32_bytes(&x)).unwrap();
        let y = hip.alloc(rows * 4).unwrap();
        let nb = cols / 32;
        let (d, q) = (hip.alloc(nb * 2).unwrap(), hip.alloc(cols).unwrap());
        hip.quantize_q8_0(&xbuf, &d, &q, cols).unwrap();
        let sel = RowSel::rows(1, cols, nb, rows);
        hip.matvec_rows(ty, &wbuf, 0, RowsAct::Q8_0(&d, &q), &y, cols, rows, &sel)
            .unwrap();
        let got = hip.download_f32(&y, rows).unwrap();
        let bad = (0..rows)
            .filter(|&i| got[i].to_bits() != want[i].to_bits())
            .count();
        eprintln!("{name} ({ty:?}, {rows}x{cols}): {bad} rows differ");
        assert_eq!(bad, 0, "{name}: {bad} rows differ");
    }
    assert!(!seen.is_empty(), "the file has no Q4_1 or Q5_1 tensor");
}
