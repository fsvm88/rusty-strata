//! The device QSA cell selection (`Hip::qsa_select`: rank kernel, then the ascending cell list) against the CPU's
//! `strata_engine::qsa::selection` on identical block scores. The selected sets must be the same cells in the same
//! order, and the device ranks must be the CPU's sort position of every block (spec S04-R060, S19-R111, ADR 0019).
//! Scores are drawn with heavy exact ties (small value sets, all-equal, all-zero, +inf and -0.0), which is where the
//! tie order matters.
#![allow(missing_docs)]

use strata_engine::qsa::selection;
use strata_hip::{Hip, HipError, f32_buffer};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in `lo ..= hi`.
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() % ((hi - lo + 1) as u64)) as usize
    }
}

fn hip_or_skip() -> Option<Hip> {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return None;
    }
    Some(Hip::open().expect("hip"))
}

/// The CPU's order of the blocks: score descending, equal scores by lower index (the sort in `qsa::selection`).
fn cpu_rank(scores: &[f32]) -> Vec<i32> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut rank = vec![0i32; scores.len()];
    for (pos, &b) in order.iter().enumerate() {
        rank[b] = pos as i32;
    }
    rank
}

fn scores_for(rng: &mut Rng, n: usize, mode: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match mode {
            // continuous values
            0 => (rng.next_u64() % 1_000_003) as f32 / 1_000_003.0,
            // a few integer levels: heavy ties
            1 => (rng.next_u64() % 3) as f32,
            // all zero (every block tied)
            2 => 0.0,
            // all equal and non-zero
            3 => 0.5,
            // +inf, zero and negative zero among the ties (the CPU compares them equal)
            4 => match rng.next_u64() % 4 {
                0 => f32::INFINITY,
                1 => 0.0,
                2 => -0.0,
                _ => 1.0,
            },
            // two values, the second rarer, so the boundary block is a tie of the top level
            _ => {
                if i % 5 == 0 {
                    0.25
                } else {
                    0.75
                }
            }
        })
        .collect()
}

/// Runs the device selection on `scores` and returns (device cells, device ranks, the CPU's cells).
fn run(
    hip: &Hip,
    scores: &[f32],
    n_cells: usize,
    ratio: usize,
    width: usize,
) -> (Vec<usize>, Vec<i32>) {
    let n_blocks = scores.len();
    let mut bytes = Vec::with_capacity(n_blocks * 4);
    for v in scores {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let s = f32_buffer(hip, n_blocks.max(1)).expect("scores");
    hip.upload(&s, &bytes).expect("upload scores");
    let rank = f32_buffer(hip, n_blocks.max(1)).expect("rank");
    let cells = f32_buffer(hip, width.max(1)).expect("cells");
    let n = hip
        .qsa_select(&s, &rank, &cells, n_cells, ratio, width)
        .expect("qsa_select");
    assert_eq!(n, width, "the device count is the width");
    let cell_bytes = hip.download(&cells, width * 4).expect("download cells");
    let cells: Vec<usize> = cell_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
        .collect();
    let rank_bytes = hip.download(&rank, n_blocks * 4).expect("download rank");
    let ranks: Vec<i32> = rank_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (cells, ranks)
}

// covers S19-R111
#[test]
fn the_device_selection_is_the_cpu_selection_over_random_and_tied_scores() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(7);
    let (mut checks, mut cell_mismatch, mut rank_mismatch, mut ties_checked) =
        (0usize, 0usize, 0usize, 0usize);
    for seed in 0..400u64 {
        let mut r = Rng::new(seed + 1);
        let ratio = [1usize, 2, 3, 4, 5, 7, 8, 16][r.range(0, 7)];
        // mostly short contexts, some past 256 blocks (several tiles in the kernels)
        let n_cells = if seed % 4 == 0 {
            r.range(ratio + 1, 2200)
        } else {
            r.range(ratio + 1, 260)
        };
        // a width the CPU selects for: at least one cell, at most n_cells - 1, not below ratio - 1
        let lo = (ratio - 1).max(1);
        let width = if seed % 2 == 0 {
            // top_k + ratio - 1 with top_k >= 1
            let top_k = r.range(1, (n_cells - ratio).max(1));
            (top_k + ratio - 1).min(n_cells - 1)
        } else {
            r.range(lo, n_cells - 1)
        };
        if width < lo {
            continue;
        }
        let n_blocks = n_cells / ratio;
        let mode = rng.range(0, 5);
        let scores = scores_for(&mut rng, n_blocks, mode);
        if mode != 0 {
            ties_checked += 1;
        }
        let want = selection(&scores, n_cells, ratio, width);
        assert_eq!(want.len(), width, "the CPU selects exactly the width");
        let want_rank = cpu_rank(&scores);
        let (got, got_rank) = run(&hip, &scores, n_cells, ratio, width);
        checks += 1;
        if got != want {
            cell_mismatch += 1;
            eprintln!(
                "seed {seed}: ratio {ratio} n_cells {n_cells} width {width} mode {mode}: cells differ"
            );
        }
        if got_rank != want_rank {
            rank_mismatch += 1;
            eprintln!("seed {seed}: ratio {ratio} n_cells {n_cells} mode {mode}: ranks differ");
        }
    }
    eprintln!(
        "device QSA selection: {checks} selections ({ties_checked} with tied scores), {cell_mismatch} differing cell sets, {rank_mismatch} differing rank vectors"
    );
    assert!(checks >= 300, "too few selections ran: {checks}");
    assert_eq!(
        cell_mismatch, 0,
        "device and CPU cell sets must be identical"
    );
    assert_eq!(rank_mismatch, 0, "device and CPU ranks must be identical");
}

// covers S19-R111
#[test]
fn the_device_selection_matches_at_the_2051_cell_budget_edge() {
    let Some(hip) = hip_or_skip() else { return };
    // top_k 2048, ratio 4: width 2051. At 2051 cells the layer is dense (no selection, the device refuses);
    // from 2052 on the budget ends inside block 512 (512 whole blocks and a 3-cell partial block).
    let (ratio, width) = (4usize, 2051usize);
    let mut rng = Rng::new(99);
    for n_cells in [
        2051usize, 2052, 2053, 2054, 2055, 2056, 2057, 2058, 2059, 2060, 2063, 2064, 2100, 2200,
    ] {
        let n_blocks = n_cells / ratio;
        let scores = scores_for(&mut rng, n_blocks, (n_cells % 5) % 5);
        let bytes = n_blocks * 4;
        let s = f32_buffer(&hip, n_blocks).expect("scores");
        let mut raw = Vec::with_capacity(bytes);
        for v in &scores {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        hip.upload(&s, &raw).expect("upload");
        let rank = f32_buffer(&hip, n_blocks).expect("rank");
        let cells = f32_buffer(&hip, width).expect("cells");
        if n_cells <= width {
            let err = hip.qsa_select(&s, &rank, &cells, n_cells, ratio, width);
            assert!(
                matches!(err, Err(HipError::Invalid(_))),
                "n_cells {n_cells} is dense: the device must refuse, got {err:?}"
            );
            continue;
        }
        let want = selection(&scores, n_cells, ratio, width);
        let (got, got_rank) = run(&hip, &scores, n_cells, ratio, width);
        assert_eq!(got, want, "n_cells {n_cells}: cell sets differ");
        assert_eq!(
            got_rank,
            cpu_rank(&scores),
            "n_cells {n_cells}: ranks differ"
        );
    }
    eprintln!("2051-cell edge: dense at 2051, selections 2052..2200 identical to the CPU");
}

// covers S19-R111
#[test]
fn the_device_selection_keeps_the_ascending_order_the_attention_relies_on() {
    let Some(hip) = hip_or_skip() else { return };
    // every block tied: the CPU keeps the lowest block indices, the device must too, and the cells come out ascending
    let (n_cells, ratio, width) = (40usize, 4usize, 9usize);
    let scores = vec![1.0f32; n_cells / ratio];
    let (got, _) = run(&hip, &scores, n_cells, ratio, width);
    assert!(
        got.windows(2).all(|w| w[0] < w[1]),
        "not ascending: {got:?}"
    );
    assert_eq!(got, selection(&scores, n_cells, ratio, width));
    // width 9 at tail 0: blocks 0 and 1 (8 cells) and the first cell of block 2, then nothing in the tail
    assert_eq!(got, vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);
}
