//! The CPU decode fast paths give the same bits as the plain ones: the single-threaded matvec (`matvec_seq`), the grouped
//! projections (`matvec_group`), and the routed experts of a token computed one per task (`moe_forward_routed`) against the
//! batch path and across worker counts, with the trace calls in the order a one-expert-at-a-time loop makes them.
#![allow(missing_docs)]

#[path = "common/experts.rs"]
mod experts;

use experts::{ALL_TYPES, Dims, Rng, random_layer, random_matrix, weights};
use strata_engine::linear::Matrix;
use strata_engine::moe::moe_forward_routed;
use strata_gguf::GgmlType;

const SEED: u64 = 0xc9d0_dec0_de57_0001;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

#[test]
fn the_single_threaded_matvec_is_the_parallel_one_for_every_weight_type() {
    for ty in ALL_TYPES {
        let (rows, cols) = (70usize, 512usize);
        let mut rng = Rng(SEED ^ ty.id() as u64);
        let bytes = random_matrix(ty, rows, cols, &mut rng);
        let m = Matrix::new(&bytes, ty, rows, cols).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
        let (mut par, mut seq) = (vec![0f32; rows], vec![0f32; rows]);
        m.matvec(&x, &mut par);
        m.matvec_seq(&x, &mut seq);
        assert_eq!(bits(&seq), bits(&par), "{ty:?} (seed {SEED:#x} ^ id)");
    }
}

#[test]
fn grouped_projections_are_the_separate_matvecs() {
    // three matrices of different types and heights on one activation, as q, k and v are
    let cols = 512usize;
    let mut rng = Rng(SEED ^ 0x77);
    let kinds = [
        (GgmlType::Q4K, 300usize),
        (GgmlType::Q4K, 40),
        (GgmlType::Q6K, 40),
    ];
    let data: Vec<Vec<u8>> = kinds
        .iter()
        .map(|&(ty, rows)| random_matrix(ty, rows, cols, &mut rng))
        .collect();
    let ms: Vec<Matrix> = kinds
        .iter()
        .zip(&data)
        .map(|(&(ty, rows), d)| Matrix::new(d, ty, rows, cols).unwrap())
        .collect();
    let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
    let mut want: Vec<Vec<f32>> = kinds.iter().map(|&(_, r)| vec![0f32; r]).collect();
    for (m, w) in ms.iter().zip(want.iter_mut()) {
        m.matvec(&x, w);
    }
    let mut got: Vec<Vec<f32>> = kinds.iter().map(|&(_, r)| vec![0f32; r]).collect();
    let [g0, g1, g2] = &mut got[..] else {
        unreachable!()
    };
    Matrix::matvec_group(&mut [(&ms[0], g0), (&ms[1], g1), (&ms[2], g2)], &x);
    for i in 0..3 {
        assert_eq!(bits(&got[i]), bits(&want[i]), "matrix {i}");
    }
}

/// One token through the routed experts under a pool of `threads` workers: the output, and the names of the trace calls.
fn routed(ty: GgmlType, threads: usize) -> (Vec<u32>, Vec<String>) {
    let d = Dims {
        e: 256,
        ff: 256,
        n_expert: 16,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(|| {
        let mut rng = Rng(SEED ^ ty.id() as u64);
        let layer = random_layer(ty, d, &mut rng);
        let w = weights(&layer, ty, d);
        let x: Vec<f32> = (0..d.e).map(|_| 0.5 * rng.unit()).collect();
        let mut out = vec![0f32; d.e];
        let mut names = Vec::new();
        moe_forward_routed(&w.routed(), &x, 6, &mut out, &mut |n, _| {
            names.push(n.to_owned());
        });
        (bits(&out), names)
    })
}

#[test]
fn the_routed_experts_of_a_token_are_the_same_on_any_worker_count_and_trace_in_order() {
    for ty in [GgmlType::Q4K, GgmlType::Q6K, GgmlType::F32, GgmlType::Q2K] {
        let (one, names1) = routed(ty, 1);
        for threads in [2, 4, 8] {
            let (many, names) = routed(ty, threads);
            assert_eq!(many, one, "{ty:?}: {threads} workers (seed {SEED:#x} ^ id)");
            assert_eq!(names, names1, "{ty:?}: trace order with {threads} workers");
        }
        // router logits, probabilities and weights, then (gate, up, swiglu, down) for each of the 6 experts in order
        let mut want: Vec<String> = ["ffn_moe_logits", "ffn_moe_probs", "ffn_moe_weights_norm"]
            .map(String::from)
            .to_vec();
        for _ in 0..6 {
            want.extend(
                [
                    "ffn_moe_gate",
                    "ffn_moe_up",
                    "ffn_moe_swiglu",
                    "ffn_moe_down",
                ]
                .map(String::from),
            );
        }
        assert_eq!(names1, want, "{ty:?}: the trace calls and their order");
    }
}
