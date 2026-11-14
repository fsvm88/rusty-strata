//! S08-R014 (CPU expert compute runs multi-threaded on a bounded pool): the expert path and the matrix products give
//! bit-identical output with 1 worker and with 4, and the thread count is validated. Each pool is local
//! (`ThreadPoolBuilder::build` + `install`), so one process can compare counts; the global pool is set once by
//! `strata_engine::threads::init_global_pool` at serve start.
#![allow(missing_docs)]

#[path = "common/experts.rs"]
mod experts;

use experts::{Dims, Rng, random_layer, random_matrix, weights};
use strata_engine::linear::Matrix;
use strata_engine::moe::moe_forward_batch;
use strata_engine::threads::init_global_pool;
use strata_gguf::GgmlType;

const D: Dims = Dims {
    e: 256,
    ff: 256,
    n_expert: 8,
};
const SEED: u64 = 0x0814_7b00_d5ee_d001;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

/// Expert batch, a Q4_K and an F32 matrix product, all on the calling thread's current pool.
fn run_all(ty: GgmlType, threads: usize) -> Vec<Vec<u32>> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a local pool");
    pool.install(|| {
        assert_eq!(rayon::current_num_threads(), threads);
        let mut rng = Rng(SEED ^ ty.id() as u64);
        let layer = random_layer(ty, D, &mut rng);
        let w = weights(&layer, ty, D);
        let t = 12;
        let xs: Vec<f32> = (0..t * D.e).map(|_| 0.5 * rng.unit()).collect();
        let mut experts_out = vec![0f32; t * D.e];
        moe_forward_batch(&w, &xs, t, 2, &mut experts_out);

        let (rows, cols) = (300, 512);
        let bytes = random_matrix(ty, rows, cols, &mut rng);
        let m = Matrix::new(&bytes, ty, rows, cols).expect("valid matrix");
        let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
        let mut mv = vec![0f32; rows];
        m.matvec(&x, &mut mv);
        let xb: Vec<f32> = (0..3 * cols).map(|_| rng.unit()).collect();
        let mut mm = vec![0f32; 3 * rows];
        m.matmul(&xb, 3, &mut mm);

        vec![bits(&experts_out), bits(&mv), bits(&mm)]
    })
}

// covers S08-R014
#[test]
fn one_worker_and_four_workers_give_the_same_bits() {
    for ty in [
        GgmlType::F32,
        GgmlType::Q8_0,
        GgmlType::Q4K,
        GgmlType::Iq2S,
        GgmlType::Q2_0,
    ] {
        let one = run_all(ty, 1);
        let four = run_all(ty, 4);
        assert_eq!(
            one, four,
            "{ty:?}: output depends on the thread count (seed {SEED:#x})"
        );
    }
}

// covers S08-R014
#[test]
fn the_thread_count_must_be_between_one_and_the_documented_maximum() {
    // rejected before rayon is touched, so this does not fix the global pool for the other tests
    let err = init_global_pool(0).expect_err("zero threads");
    assert!(err.contains("at least 1"), "{err}");
    // `--threads` promises 1 to 256 (S13-R010); 257 must be a usage error, not an attempt to spawn 257 threads
    let err = init_global_pool(257).expect_err("257 threads");
    assert!(err.contains("at most 256"), "{err}");
    let err = init_global_pool(usize::MAX).expect_err("usize::MAX threads");
    assert!(err.contains("at most 256"), "{err}");
}
