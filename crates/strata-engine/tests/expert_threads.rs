//! S08-R014 (CPU expert compute runs multi-threaded on a bounded pool): the expert path and the matrix products give
//! bit-identical output with 1 worker and with 4, and the thread count is validated. Each pool is local
//! (`ThreadPoolBuilder::build` + `install`), so one process can compare counts; the global pool is set once by
//! `strata_engine::threads::init_global_pool` at serve start.
#![allow(missing_docs)]

use std::hash::{DefaultHasher, Hash, Hasher};

use strata_testkit::{experts, tiny_nemochonk_mxfp4, tiny_nemochonk_with};

use experts::{Dims, Rng, random_layer, random_matrix, weights};
use strata_engine::attention::KvFormat;
use strata_engine::linear::{Matrix, QAct};
use strata_engine::moe::moe_forward_batch;
use strata_engine::nemochonk::NemoChonk;
use strata_engine::threads::{init_global_pool, side_pool, side_threads};
use strata_gguf::{GgmlType, Value};
use strata_testkit::moe_engine::with_bytes;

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

// covers S27-R013: a routed expert of the real file's shape, one activation quantised once and shared by row chunks and by the
// serial form, against the plain product. The tiny models' experts have 32 rows, one chunk, so they cannot show a wrong offset.
#[test]
fn a_shared_activation_gives_the_bits_of_the_plain_product_at_the_real_expert_shape() {
    let mut rng = Rng(SEED ^ 0x5027);
    for (rows, cols) in [(4096usize, 768usize), (768, 4096), (70, 768)] {
        let bytes = random_matrix(GgmlType::Mxfp4, rows, cols, &mut rng);
        let m = Matrix::new(&bytes, GgmlType::Mxfp4, rows, cols).unwrap();
        let x: Vec<f32> = (0..2 * cols).map(|_| rng.unit()).collect();
        let mut both = vec![0f32; 2 * rows];
        m.matmul(&x, 2, &mut both);
        for (x, grouped) in x.chunks(cols).zip(both.chunks(rows)) {
            let mut want = vec![0f32; rows];
            m.matvec(x, &mut want);
            let want = bits(&want);
            assert_eq!(bits(grouped), want, "matmul {rows}x{cols}");
            let mut seq = vec![0f32; rows];
            m.matvec_seq(x, &mut seq);
            assert_eq!(bits(&seq), want, "matvec_seq {rows}x{cols}");
            let act = QAct::for_type(GgmlType::Mxfp4, x).expect("an integer kernel");
            let mut whole = vec![0f32; rows];
            assert!(m.rows_with(&act, 0, &mut whole));
            assert_eq!(bits(&whole), want, "rows_with {rows}x{cols}");
            let mut parts = vec![0f32; rows];
            for (i, part) in parts.chunks_mut(32).enumerate() {
                assert!(m.rows_with(&act, i * 32, part));
            }
            assert_eq!(bits(&parts), want, "rows_with by chunks {rows}x{cols}");
        }
    }
}

/// The variable that makes [`side_pool_child`] run: a worker count, or `default` for a process that sets none.
const CHILD: &str = "STRATA_TEST_SIDE_POOL_CHILD";

/// The logits of a prompt chunk and of single tokens after it, as one number.
fn nemochonk_hash(bytes: &[u8], prompt: usize) -> u64 {
    let mut h = DefaultHasher::new();
    with_bytes(bytes, |set| {
        let m = NemoChonk::load(set).unwrap();
        let mut st = m.new_state_with(KvFormat::F32);
        let tokens: Vec<u32> = (0..prompt as u32).map(|i| (i * 7 + 3) % 30).collect();
        bits(&m.forward_batch(&mut st, &tokens).unwrap()).hash(&mut h);
        for t in [4, 9, 1] {
            bits(&m.forward(&mut st, t).unwrap()).hash(&mut h);
        }
    });
    h.finish()
}

/// Not a check of its own: the body of the processes [`child`] starts, because the global pool and the side pool are fixed once per
/// process.
#[test]
fn side_pool_child() {
    let Ok(count) = std::env::var(CHILD) else {
        return;
    };
    if count != "default" {
        init_global_pool(count.parse().unwrap()).unwrap();
    }
    let side = side_pool().map_or(0, rayon::ThreadPool::current_num_threads);
    let mut out = vec![
        nemochonk_hash(&tiny_nemochonk_with(3, &[]), 40),
        nemochonk_hash(&tiny_nemochonk_mxfp4(5), 40),
    ];
    if count == "default" || count == "1" {
        // over 4,096 cells chosen by two heads: a single token's cell scores and heads go to the side pool too
        let wide = [
            ("context_length", Value::U32(8192)),
            ("attention.indexer.top_k", Value::U32(4100)),
        ];
        out.push(nemochonk_hash(&tiny_nemochonk_with(3, &wide), 4200));
    }
    let out: Vec<String> = out.iter().map(|h| format!("{h:016x}")).collect();
    println!(
        "\nCHILD workers={} side={side} hashes={} END",
        rayon::current_num_threads(),
        out.join(",")
    );
}

/// `(workers, side pool threads, hashes)` of a fresh process with `count` workers.
fn child(count: &str) -> (usize, usize, Vec<String>) {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "side_pool_child", "--nocapture"])
        .env(CHILD, count)
        .env_remove("RAYON_NUM_THREADS")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "child {count}: {out:?}");
    let field = |name: &str| {
        let at = text
            .find(name)
            .unwrap_or_else(|| panic!("child {count}: no {name} in {text}"));
        text[at + name.len()..]
            .split_whitespace()
            .next()
            .unwrap()
            .to_owned()
    };
    (
        field("workers=").parse().unwrap(),
        field("side=").parse().unwrap(),
        field("hashes=").split(',').map(str::to_owned).collect(),
    )
}

// covers S27-R024, S27-R022: a token alone, with and without a side pool for its convolution and heads
#[test]
fn the_side_pool_follows_the_worker_count_and_changes_no_bit() {
    let cpus = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let default = child("default");
    assert_eq!(default.0, cpus, "rayon's own default");
    if cpus > 1 {
        // what every build before S27-R024 had
        assert_eq!(default.1, (cpus / 2).clamp(1, 6), "the default's size");
    }
    let mut wrong = Vec::new();
    for (count, side) in [(1, 0), (2, 1), (4, 2), (8, 4), (12, 6), (32, 6)] {
        let got = child(&count.to_string());
        assert_eq!(got.0, count);
        let n = got.2.len();
        assert_eq!(got.2, default.2[..n], "{count} workers: other logits");
        if got.1 != side {
            wrong.push(format!(
                "{count} workers: {} side threads, not {side}",
                got.1
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

// covers S27-R024
#[test]
fn the_side_pool_size_is_at_most_half_the_workers_and_at_most_six() {
    let want = [
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 1),
        (4, 2),
        (8, 4), // the CPU engine's default on two 8-core domains: pinned to the first
        (11, 5),
        (12, 6), // a device offload's default on the same machine
        (13, 6),
        (16, 6),
        (32, 6),
        (256, 6),
    ];
    let got = want.map(|(n, _)| (n, side_threads(n)));
    assert_eq!(got, want);
}
