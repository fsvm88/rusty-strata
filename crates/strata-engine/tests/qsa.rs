//! QSA (spec S04-R060/R061): the indexer's cell selection and the sparse layer on the tiny qwen4exp model.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::linear::Matrix;
use strata_engine::model4::Qwen4Exp;
use strata_engine::qsa::{IndexCache, IndexHp, IndexWeights, RopeCfg};
use strata_engine::rope::RopeScaling;
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet, Value};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn pseudo(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

const E: usize = 24;
const HP: IndexHp = IndexHp {
    n_head: 2,
    dim: 16,
    top_k: 8,
    ratio: 4,
};
const ROPE: RopeCfg = RopeCfg {
    n_rot: 8,
    scaling: RopeScaling::unscaled(10_000.0),
    eps: 1e-6,
};

struct Weights {
    q: Vec<u8>,
    k: Vec<u8>,
}

fn weights() -> Weights {
    Weights {
        q: f32_bytes(&pseudo(1, HP.n_head * HP.dim * E)),
        k: f32_bytes(&pseudo(2, HP.dim * E)),
    }
}

fn index_weights(w: &Weights) -> IndexWeights<'_> {
    IndexWeights {
        q_proj: Matrix::new(&w.q, GgmlType::F32, HP.n_head * HP.dim, E).unwrap(),
        k_proj: Matrix::new(&w.k, GgmlType::F32, HP.dim, E).unwrap(),
        q_norm: pseudo(3, HP.dim).iter().map(|x| 1.0 + 0.1 * x).collect(),
        k_norm: pseudo(4, HP.dim).iter().map(|x| 1.0 + 0.1 * x).collect(),
    }
}

// covers S04-R060
// covers S04-R061
#[test]
fn a_short_store_or_a_zero_shape_falls_back_to_dense_instead_of_panicking() {
    let w = weights();
    let iw = index_weights(&w);
    // a restored placeholder whose pooled blocks were dropped (or a caller that appended fewer cells than `pos`)
    let mut cache = IndexCache::default();
    let acts: Vec<Vec<f32>> = (0..12).map(|i| pseudo(200 + i as u64, E)).collect();
    for cur in &acts {
        cache.append(&iw, &HP, &ROPE, cur);
    }
    assert!(!cache.pooled.is_empty());
    cache.pooled.clear();
    assert!(
        cache
            .select(&iw, &HP, &ROPE, &acts[11], 11, &mut |_, _| {})
            .is_none(),
        "no pooled blocks to score: dense attention, not an index past the store"
    );
    cache.truncate(5);
    assert_eq!(cache.cells(), 5);
    // `IndexHp` is public: a zero width or ratio is a no-op / None, never a division by zero
    for (dim, ratio) in [(0, 4), (16, 0), (0, 0)] {
        let hp = IndexHp {
            n_head: HP.n_head,
            dim,
            top_k: HP.top_k,
            ratio,
        };
        let mut c = IndexCache::default();
        c.append(&iw, &hp, &ROPE, &acts[0]);
        assert_eq!(c.cells(), 0, "dim {dim}, ratio {ratio}");
        c.truncate(3);
        assert_eq!(c.cells(), 0, "dim {dim}, ratio {ratio}");
        assert!(
            c.select(&iw, &hp, &ROPE, &acts[0], 100, &mut |_, _| {})
                .is_none(),
            "dim {dim}, ratio {ratio}"
        );
    }
}

// covers S04-R060
// covers S04-R061
#[test]
fn selection_is_the_whole_context_until_the_budget_then_tail_plus_best_blocks() {
    let w = weights();
    let iw = index_weights(&w);
    let mut cache = IndexCache::default();
    let width = HP.width();
    assert_eq!(width, 11);
    let acts: Vec<Vec<f32>> = (0..60).map(|i| pseudo(100 + i as u64, E)).collect();
    for (pos, cur) in acts.iter().enumerate() {
        cache.append(&iw, &HP, &ROPE, cur);
        assert_eq!(cache.cells(), pos + 1);
        assert_eq!(
            cache.pooled.len(),
            (pos + 1) / HP.ratio * HP.dim,
            "a block is pooled when it completes"
        );
        let sel = cache.select(&iw, &HP, &ROPE, cur, pos, &mut |_, _| {});
        if pos < width {
            assert!(
                sel.is_none(),
                "the whole context fits the budget at position {pos}: dense attention"
            );
            continue;
        }
        let cells = sel.expect("past the budget");
        assert_eq!(
            cells.len(),
            width,
            "exactly the budget at position {pos} (activations pseudo(100 + pos))"
        );
        assert!(
            cells.windows(2).all(|p| p[0] < p[1]),
            "ascending, no duplicates"
        );
        let tail_start = (pos + 1) / HP.ratio * HP.ratio;
        for c in tail_start..=pos {
            assert!(cells.contains(&c), "tail cell {c} is always visible");
        }
        // whole blocks, except possibly one partial block at the end of the budget
        let mut per_block = std::collections::BTreeMap::new();
        for &c in cells.iter().filter(|&&c| c < tail_start) {
            *per_block.entry(c / HP.ratio).or_insert(0usize) += 1;
        }
        let partial = per_block.values().filter(|&&n| n != HP.ratio).count();
        assert!(partial <= 1, "at most one partial block: {per_block:?}");
        let expect_partial = !(width - (pos + 1 - tail_start)).is_multiple_of(HP.ratio);
        assert_eq!(
            partial == 1,
            expect_partial,
            "position {pos} (activations pseudo(100 + pos))"
        );
    }
}

// covers S04-R060
#[test]
fn the_chosen_blocks_are_the_highest_scoring_ones() {
    let w = weights();
    let iw = index_weights(&w);
    let mut cache = IndexCache::default();
    let acts: Vec<Vec<f32>> = (0..48).map(|i| pseudo(500 + i as u64, E)).collect();
    for cur in &acts {
        cache.append(&iw, &HP, &ROPE, cur);
    }
    let pos = 47; // 48 cells: 12 complete blocks, no tail; budget 11 = two whole blocks + 3 cells of a third
    let cur = &acts[pos];
    let cells = cache
        .select(&iw, &HP, &ROPE, cur, pos, &mut |_, _| {})
        .unwrap();
    // an independent brute-force ranking of the blocks
    let mut q = vec![0f32; HP.n_head * HP.dim];
    iw.q_proj.matvec(cur, &mut q);
    let mut qn = vec![0f32; q.len()];
    for (s, d) in q.chunks(HP.dim).zip(qn.chunks_mut(HP.dim)) {
        strata_engine::ops::rms_norm_weighted(s, &iw.q_norm, ROPE.eps, d);
    }
    strata_engine::rope::rope_text_scaling(&mut qn, HP.dim, ROPE.n_rot, pos as u32, &ROPE.scaling);
    let mut scored: Vec<(usize, f32)> = (0..12)
        .map(|b| {
            let key = &cache.pooled[b * HP.dim..(b + 1) * HP.dim];
            let s: f32 = qn
                .chunks(HP.dim)
                .map(|h| h.iter().zip(key).map(|(a, b)| a * b).sum::<f32>().max(0.0))
                .sum();
            (b, s)
        })
        .collect();
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    let best: Vec<usize> = scored.iter().take(3).map(|x| x.0).collect();
    let mut blocks: Vec<usize> = cells.iter().map(|c| c / HP.ratio).collect();
    blocks.dedup();
    let mut want = best.clone();
    want.sort_unstable();
    assert_eq!(
        blocks, want,
        "the three best blocks (scores {scored:?}) carry the budget"
    );
    let whole: Vec<usize> = best[..2].to_vec();
    for b in whole {
        assert!(
            (b * 4..b * 4 + 4).all(|c| cells.contains(&c)),
            "block {b} is whole"
        );
    }
    assert_eq!(
        cells.iter().filter(|&&c| c / 4 == best[2]).count(),
        3,
        "the third block gives 3 cells"
    );
}

// covers S04-R060
#[test]
fn truncating_the_indexer_cache_equals_never_having_seen_the_cells() {
    let w = weights();
    let iw = index_weights(&w);
    let acts: Vec<Vec<f32>> = (0..30).map(|i| pseudo(900 + i as u64, E)).collect();
    let (mut a, mut b) = (IndexCache::default(), IndexCache::default());
    for cur in &acts {
        a.append(&iw, &HP, &ROPE, cur);
    }
    for cur in &acts[..18] {
        b.append(&iw, &HP, &ROPE, cur);
    }
    a.truncate(18);
    assert_eq!(
        (bits(&a.raw), bits(&a.pooled)),
        (bits(&b.raw), bits(&b.pooled))
    );
    a.truncate(7); // inside a block: the incomplete block has no pooled key
    assert_eq!((a.cells(), a.pooled.len()), (7, HP.dim));
}

fn open_qsa() -> (GgufSet, std::path::PathBuf) {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("strata-qsa-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, common::tiny_qwen4_qsa_bytes(31)).unwrap();
    (GgufSet::open(&path).unwrap(), path)
}

const TOKENS: [u32; 44] = [
    5, 17, 3, 90, 41, 41, 8, 63, 2, 77, 30, 12, 55, 6, 19, 71, 4, 4, 38, 91, 22, 14, 9, 66, 31, 48,
    7, 80, 25, 52, 11, 60, 35, 1, 44, 84, 29, 13, 58, 76, 20, 33, 69, 16,
];

// covers S04-R001
#[test]
fn a_file_with_indexer_metadata_but_no_sparse_layers_is_not_capped_at_top_k() {
    // `attention.compress_ratios` is optional; without it every layer is dense, so there is no budget to enforce
    let bytes = common::tiny_qwen4_with(
        33,
        &[
            ("attention.indexer.head_count", Value::U32(2)),
            ("attention.indexer.key_length", Value::U32(16)),
        ],
    );
    let path = std::env::temp_dir().join(format!("strata-qsa-dense-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    assert_eq!(
        m.hp.dense_limit,
        usize::MAX,
        "an all-dense file must not be capped at the indexer's top_k"
    );
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S04-R060
// covers S04-R061
#[test]
fn the_sparse_model_is_dense_inside_the_budget_and_differs_beyond_it() {
    let (set, path) = open_qsa();
    let mut m = Qwen4Exp::load(&set).unwrap();
    assert_eq!(
        m.hp.dense_limit,
        usize::MAX,
        "no context cap once the indexer is present"
    );
    let width = HP.width();
    let run = |m: &Qwen4Exp, n: usize| {
        let mut st = m.new_state();
        TOKENS[..n]
            .iter()
            .map(|&t| m.forward(&mut st, t, None).unwrap())
            .last()
            .unwrap()
    };
    let sparse_short = run(&m, width);
    let sparse_long = run(&m, TOKENS.len());
    m.hp.ratios.clear(); // selection off: every layer dense
    let dense_short = run(&m, width);
    let dense_long = run(&m, TOKENS.len());
    assert_eq!(
        bits(&sparse_short),
        bits(&dense_short),
        "up to the budget QSA is exactly dense attention"
    );
    assert!(sparse_long.iter().all(|x| x.is_finite()));
    assert_ne!(
        bits(&sparse_long),
        bits(&dense_long),
        "past the budget the selection changes the result"
    );
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S04-R060
// covers S09-R001
// covers S07-R002
#[test]
fn chunking_rollback_and_slot_files_keep_the_sparse_model_exact() {
    let (set, path) = open_qsa();
    let m = Qwen4Exp::load(&set).unwrap();
    let mut seq = m.new_state();
    let want = TOKENS
        .iter()
        .map(|&t| m.forward(&mut seq, t, None).unwrap())
        .last()
        .unwrap();
    for split in [vec![44], vec![11, 33], vec![1, 12, 5, 26], vec![7; 6]] {
        let split: Vec<usize> = if split.iter().sum::<usize>() > 44 {
            split[..split.len() - 1].to_vec()
        } else {
            split
        };
        let total: usize = split.iter().sum();
        let mut st = m.new_state();
        let (mut at, mut got) = (0, Vec::new());
        for n in &split {
            got = m.forward_batch(&mut st, &TOKENS[at..at + n]).unwrap();
            at += n;
        }
        let mut reference = m.new_state();
        let r = TOKENS[..total]
            .iter()
            .map(|&t| m.forward(&mut reference, t, None).unwrap())
            .last()
            .unwrap();
        assert_eq!(bits(&got), bits(&r), "chunks {split:?}");
        if total == 44 {
            assert_eq!(bits(&got), bits(&want));
        }
    }
    // rollback: process a window, reject it, replay what was kept
    let mut st = m.new_state();
    m.forward_batch(&mut st, &TOKENS[..30]).unwrap();
    let ck = st.checkpoint();
    m.forward_batch_all(&mut st, &TOKENS[30..40]).unwrap();
    st.restore(&ck);
    let got = m.forward_batch(&mut st, &TOKENS[30..36]).unwrap();
    let mut seq2 = m.new_state();
    let want2 = TOKENS[..36]
        .iter()
        .map(|&t| m.forward(&mut seq2, t, None).unwrap())
        .last()
        .unwrap();
    assert_eq!(bits(&got), bits(&want2), "rollback, then replay");
    assert_eq!(st.bytes(), seq2.bytes(), "no stale indexer keys left");
    // a saved session resumes bit-identically
    let id = set.model_id().to_string();
    let logits = m.forward_batch(&mut st, &TOKENS[36..40]).unwrap();
    let bytes = Slot::encode_qwen4(&id, &TOKENS[..40], &st, &logits);
    let mut resumed = Slot::decode(&bytes, &id).unwrap().into_qwen4(&m).unwrap();
    assert_eq!(
        bits(&m.forward(&mut resumed, 7, None).unwrap()),
        bits(&m.forward(&mut st, 7, None).unwrap()),
        "the indexer keys survive a slot file"
    );
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}
