//! S17-R007 (quant types): every type S01 specifies has block geometry matching S01, a dequant path and a
//! product path (integer kernel or dequantise-then-dot); any other ggml id is a typed error naming the id.
#![allow(missing_docs)]

#[path = "common/experts.rs"]
mod experts;

use experts::{Dims, Layer, Rng, random_layer, weights};
use strata_engine::linear::Matrix;
use strata_engine::moe::expert_ffn_add;
use strata_engine::quant::ActQuant;
use strata_gguf::vecdot::has_kernel;
use strata_gguf::{GgmlType, GgufError, dequantize_row};

/// (id, type, elems per block, bytes per block) as written in S01's block-format table and R021-R023, R026, R027.
const S01_TYPES: [(u32, GgmlType, usize, usize); 27] = [
    (0, GgmlType::F32, 1, 4),
    (1, GgmlType::F16, 1, 2),
    (30, GgmlType::Bf16, 1, 2),
    (26, GgmlType::I32, 1, 4),
    (39, GgmlType::Mxfp4, 32, 17),
    (2, GgmlType::Q4_0, 32, 18),
    (3, GgmlType::Q4_1, 32, 20),
    (6, GgmlType::Q5_0, 32, 22),
    (7, GgmlType::Q5_1, 32, 24),
    (8, GgmlType::Q8_0, 32, 34),
    (10, GgmlType::Q2K, 256, 84),
    (11, GgmlType::Q3K, 256, 110),
    (12, GgmlType::Q4K, 256, 144),
    (13, GgmlType::Q5K, 256, 176),
    (14, GgmlType::Q6K, 256, 210),
    (16, GgmlType::Iq2Xxs, 256, 66),
    (17, GgmlType::Iq2Xs, 256, 74),
    (18, GgmlType::Iq3Xxs, 256, 98),
    (19, GgmlType::Iq1S, 256, 50),
    (20, GgmlType::Iq4Nl, 32, 18),
    (21, GgmlType::Iq3S, 256, 110),
    (22, GgmlType::Iq2S, 256, 82),
    (23, GgmlType::Iq4Xs, 256, 136),
    (29, GgmlType::Iq1M, 256, 56),
    (42, GgmlType::Q2_0, 64, 18),
    (142, GgmlType::Pq2_0, 128, 34),
    (143, GgmlType::Ptq1_0, 128, 28),
];

// covers S01-R029
// covers S17-R007
#[test]
fn s01_types_have_spec_geometry_and_are_the_only_supported_ids() {
    for &(id, ty, be, bb) in &S01_TYPES {
        assert_eq!(GgmlType::from_id(id).unwrap(), ty, "id {id}");
        assert_eq!(ty.id(), id, "{ty:?} maps back to its id");
        assert_eq!((ty.block_elems(), ty.block_bytes()), (be, bb), "{ty:?}");
    }
    // exactly the S01 set is accepted; every other id in the ggml range is a typed error naming the id
    let spec_ids: Vec<u32> = S01_TYPES.iter().map(|t| t.0).collect();
    for id in 0..=63u32 {
        match GgmlType::from_id(id) {
            Ok(ty) => assert!(spec_ids.contains(&id), "id {id} ({ty:?}) is not in S01"),
            Err(e) => {
                assert!(!spec_ids.contains(&id), "S01 id {id} was rejected");
                assert!(
                    matches!(e, GgufError::UnknownType { id: got, .. } if got == id),
                    "id {id}: {e:?}"
                );
                assert!(
                    e.to_string().contains(&id.to_string()),
                    "message must name id {id}: {e}"
                );
            }
        }
    }
}

// covers S17-R007
#[test]
fn qwen36_census_types_have_integer_kernels() {
    // ids 12, 13, 14, 16, 18, 23 (Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ3_XXS, IQ4_XS) from the Qwen3.6 IQ2_M census (S17 facts)
    for ty in [
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Iq2Xxs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq4Xs,
    ] {
        assert!(has_kernel(ty), "{ty:?} must have an integer dot kernel");
    }
}

// covers S17-R007
#[test]
fn every_s01_type_dequantises_and_multiplies_zero_blocks() {
    // 256 is a whole number of blocks for every S01 type (block sizes 1, 32, 64, 256).
    let (rows, cols) = (2usize, 256usize);
    let x = vec![1.0f32; cols];
    for &(_, ty, be, bb) in &S01_TYPES {
        let zeros = vec![0u8; rows * (cols / be) * bb];

        let mut out = vec![f32::NAN; cols];
        dequantize_row(ty, &zeros[..cols / be * bb], &mut out)
            .unwrap_or_else(|e| panic!("{ty:?}: dequant failed: {e}"));
        assert!(
            out.iter().all(|v| *v == 0.0),
            "{ty:?}: zero blocks must dequantise to zero"
        );

        let m = Matrix::new(&zeros, ty, rows, cols)
            .unwrap_or_else(|e| panic!("{ty:?}: matrix rejected: {e}"));
        let mut y = vec![f32::NAN; rows];
        m.matvec(&x, &mut y);
        assert!(
            y.iter().all(|v| *v == 0.0),
            "{ty:?}: zero weights must give zero products"
        );
    }
}

// ---- S08-R014: the expert FFN path, every S01 type ----

/// Seed of the expert weights and inputs (recorded in the failure message, S11-R014).
const EXPERT_SEED: u64 = 0x0814_e7ff_0000_0001;

/// Every row of a `rows x cols` matrix of `ty` (bytes in GGUF layout) dequantised to f64.
fn dequant_rows(ty: GgmlType, bytes: &[u8], rows: usize, cols: usize) -> Vec<Vec<f64>> {
    let (be, bb) = (ty.block_elems(), ty.block_bytes());
    let rb = cols / be * bb;
    (0..rows)
        .map(|r| {
            let mut out = vec![0f32; cols];
            dequantize_row(ty, &bytes[r * rb..(r + 1) * rb], &mut out)
                .unwrap_or_else(|e| panic!("{ty:?}: dequant failed: {e}"));
            out.iter().map(|&v| f64::from(v)).collect()
        })
        .collect()
}

fn matvec64(rows: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    rows.iter()
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

/// Expert `e`'s SwiGLU FFN in f64 over the dequantised weights. The activation entering each product is quantised as
/// the engine's weight type requires (`ActQuant`, S11-R002), so this is the dequantised reference of the quantised
/// path, not an unquantised one.
fn expert_ffn_f64(ty: GgmlType, l: &Layer, d: Dims, e: usize, x: &[f32]) -> Vec<f64> {
    let rb = |cols: usize| cols / ty.block_elems() * ty.block_bytes();
    let gate = dequant_rows(
        ty,
        &l.gate[e * d.ff * rb(d.e)..(e + 1) * d.ff * rb(d.e)],
        d.ff,
        d.e,
    );
    let up = dequant_rows(
        ty,
        &l.up[e * d.ff * rb(d.e)..(e + 1) * d.ff * rb(d.e)],
        d.ff,
        d.e,
    );
    let down = dequant_rows(
        ty,
        &l.down[e * d.e * rb(d.ff)..(e + 1) * d.e * rb(d.ff)],
        d.e,
        d.ff,
    );
    let act = |v: &[f32]| -> Vec<f64> {
        ActQuant::for_type(ty)
            .apply(v)
            .iter()
            .map(|&a| f64::from(a))
            .collect()
    };
    let xq = act(x);
    let g = matvec64(&gate, &xq);
    let u = matvec64(&up, &xq);
    let h: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&g, &u)| ((g / (1.0 + (-g).exp())) * u) as f32)
        .collect();
    matvec64(&down, &act(&h))
}

/// Largest |got - want| relative to the largest |want| of one expert's output.
fn relative_error(got: &[f32], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let err = got
        .iter()
        .zip(want)
        .fold(0f64, |m, (&g, &w)| m.max((f64::from(g) - w).abs()));
    err / scale
}

// covers S08-R014
#[test]
fn expert_ffn_runs_every_s01_type_within_its_tolerance_of_the_f64_reference() {
    let d = Dims {
        e: 256,
        ff: 256,
        n_expert: 3,
    };
    for ty in experts::ALL_TYPES {
        let mut rng = Rng(EXPERT_SEED ^ ((ty.id() as u64) << 8));
        let layer = random_layer(ty, d, &mut rng);
        let w = weights(&layer, ty, d);
        let mut worst = 0f64;
        for e in 0..d.n_expert {
            let x: Vec<f32> = (0..d.e).map(|_| rng.unit()).collect();
            let mut got = vec![0f32; d.e];
            expert_ffn_add(&w, e, &x, 1.0, &mut got);
            let want = expert_ffn_f64(ty, &layer, d, e, &x);
            let err = relative_error(&got, &want);
            assert!(
                err.is_finite(),
                "{ty:?} expert {e}: non-finite output (seed {EXPERT_SEED:#x})"
            );
            worst = worst.max(err);
        }
        // one bound for every type: the worst case measured when this was written was 6e-7 (F16 activations) and 3e-7
        // (integer kernels), so 1e-5 leaves room for summation order without hiding a wrong layout (which is O(1))
        let tol = 1e-5;
        assert!(
            worst <= tol,
            "{ty:?} ({:?} activations): worst relative error {worst:e} > {tol:e} (seed {EXPERT_SEED:#x})",
            ActQuant::for_type(ty)
        );
        eprintln!("S08-R014 {ty:?}: worst relative error {worst:.3e}");
    }
}

// covers S01-R029
#[test]
fn i32_tables_read_back_as_exact_floats() {
    let vals = [0i32, 1, -1, 7, -123_456, 16_777_216, i32::MIN + 1];
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out = vec![f32::NAN; vals.len()];
    dequantize_row(GgmlType::I32, &bytes, &mut out).unwrap();
    for (o, v) in out.iter().zip(vals) {
        assert_eq!(*o, v as f32);
    }
    // a length that is not a whole number of values is a typed error
    assert!(dequantize_row(GgmlType::I32, &bytes[..9], &mut out[..2]).is_err());
}
