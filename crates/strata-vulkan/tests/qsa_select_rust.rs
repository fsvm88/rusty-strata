//! `qsa_select` rust-gpu kernel against `strata_engine::qsa::selection` (the re-exported
//! `strata_reference::qsa::selection` oracle): exact cell-list equality over random/tied scores, NaN and
//! infinity orderings, ratios 1/4/7, and large contexts (up to 16,384 blocks / 65,536 cells).
#![allow(
    missing_docs,
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::if_same_then_else,
    clippy::chunks_exact_to_as_chunks,
    clippy::excessive_precision,
    clippy::single_element_loop
)]
mod common;
use common::{Rng, buf, device, pc};
use strata_engine::qsa::selection as reference_selection;
use strata_vulkan::{Bind, Buffer, Pipeline, Vulkan, rust_shader};

fn run_with(
    vk: &Vulkan,
    pipe: &Pipeline,
    bufs: &[&Buffer],
    push: &[u8],
    groups: [u32; 3],
) -> Vec<Vec<u8>> {
    let binds: Vec<_> = bufs.iter().map(|b| Bind::all(b)).collect();
    let mut rec = vk.record().unwrap();
    vk.dispatch(&mut rec, pipe, &binds, push, groups).unwrap();
    vk.finish(&rec).unwrap();
    vk.submit(&rec).unwrap();
    let out = bufs
        .iter()
        .map(|b| vk.download(b, b.size()).unwrap())
        .collect();
    vk.free_recorder(rec);
    out
}

fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The budget plan of the task: `tail_start = (cells / ratio) * ratio`, `n_blocks = tail_start / ratio`,
/// `width = top_k + ratio - 1`, `budget = width - (cells - tail_start)`, `whole = budget / ratio`,
/// `rest = budget % ratio`. Returns `None` when the plan falls outside the kernel/host contract (no whole block
/// boundary to select, `width < tail`, or the budget reaches past the blocks).
fn plan(n_cells: usize, ratio: usize, width: usize) -> Option<(u32, u32, u32, u32, u32)> {
    let tail_start = (n_cells / ratio) * ratio;
    let n_blocks = tail_start / ratio;
    let rem = n_cells - tail_start;
    if n_blocks == 0 || width < rem {
        return None;
    }
    let budget = width - rem;
    let (whole, rest) = (budget / ratio, budget % ratio);
    if whole >= n_blocks {
        return None;
    }
    Some((
        n_blocks as u32,
        whole as u32,
        rest as u32,
        rem as u32,
        budget as u32,
    ))
}

fn select(
    vk: &Vulkan,
    pipe: &Pipeline,
    scores: &[f32],
    ratio: usize,
    n_cells: usize,
    width: usize,
    what: &str,
) {
    let (n_blocks, whole, rest, rem, budget) =
        plan(n_cells, ratio, width).unwrap_or_else(|| panic!("{what}: invalid plan"));
    let n_out = (budget + rem) as usize;
    assert_eq!(n_blocks as usize, scores.len(), "{what}: score count");
    let bs = buf(vk, scores);
    let bc = vk.buffer(((n_out.max(1)) * 4) as u64).unwrap();
    let push = pc(&[n_blocks, ratio as u32, whole, rest, rem, budget]);
    assert_eq!(push.len(), 24);
    let out = run_with(vk, pipe, &[&bs, &bc], &push, [1, 1, 1]);
    let mut got = u32s(&out[1]);
    got.truncate(n_out);
    let want: Vec<u32> = reference_selection(scores, n_cells, ratio, width)
        .into_iter()
        .map(|c| c as u32)
        .collect();
    assert_eq!(
        want.len(),
        n_out,
        "{what}: reference length {} vs plan output {n_out} (width {width})",
        want.len()
    );
    assert_eq!(want.len(), width, "{what}: valid plan writes width cells");
    assert_eq!(got, want, "{what}: selected cells");
    assert!(
        got.windows(2).all(|w| w[0] < w[1]),
        "{what}: cells not strictly ascending"
    );
    vk.free_buffer(bs);
    vk.free_buffer(bc);
}

/// Score patterns covering the CPU total-order edge cases.
fn mode_scores(mode: usize, n: usize, rng: &mut Rng) -> Vec<f32> {
    match mode {
        0 => vec![1.25; n],
        1 => (0..n).map(|_| (rng.unit() * 4.0).round() / 8.0).collect(),
        2 => (0..n)
            .map(|i| match i % 4 {
                0 => 0.0,
                1 => -0.0,
                2 => 1.0,
                _ => -1.0,
            })
            .collect(),
        3 => {
            let mut v: Vec<f32> = (0..n).map(|i| ((i % 17) as f32) * 0.25 - 2.0).collect();
            for i in (0..n).step_by(23) {
                v[i] = f32::INFINITY;
            }
            v
        }
        4 => {
            let mut v: Vec<f32> = (0..n).map(|i| ((i % 11) as f32) * 0.125 - 0.5).collect();
            for i in (0..n).step_by(19) {
                v[i] = f32::NEG_INFINITY;
            }
            for i in (7..n).step_by(37) {
                v[i] = f32::NEG_INFINITY;
            }
            v
        }
        5 => {
            let mut v = mode_scores(1, n, rng);
            for i in (0..n).step_by(29) {
                v[i] = f32::NAN;
            }
            for i in (3..n).step_by(41) {
                v[i] = f32::NEG_INFINITY;
            }
            for i in (11..n).step_by(101) {
                v[i] = f32::INFINITY;
            }
            if n > 10 {
                v[0] = f32::NAN;
                v[n - 1] = f32::NEG_INFINITY;
            }
            v
        }
        6 => vec![f32::NAN; n],
        7 => vec![f32::NEG_INFINITY; n],
        _ => unreachable!(),
    }
}

// covers S19-R168
#[test]
fn selection_edge_scores_across_ratios_and_sizes() {
    let Some(vk) = device() else { return };
    let spv = rust_shader("qsa_select::qsa_select").expect("rust shader qsa_select");
    let pipe = vk
        .pipeline_named("qsa_select::qsa_select", spv, 2, 24, Some(32))
        .expect("pipeline");
    let mut rng = Rng(0x51ec_7102);
    let modes = 8usize;
    for &ratio in &[1usize, 4, 7] {
        for &n_blocks in &[512usize, 513, 1024] {
            // A ragged tail that varies with the block count, plus the exact-tail case.
            let tail = n_blocks % ratio;
            let n_cells = n_blocks * ratio + tail;
            for mode in 0..modes {
                let scores = mode_scores(mode, n_blocks, &mut rng);
                let top_k = 32 + 13 * mode;
                let width = top_k + ratio - 1;
                let what = format!(
                    "ratio={ratio} n_blocks={n_blocks} n_cells={n_cells} width={width} mode={mode}"
                );
                select(&vk, &pipe, &scores, ratio, n_cells, width, &what);
            }
        }
    }
    vk.free_pipeline(pipe);
}

// covers S19-R168
#[test]
fn selection_covers_budget_edges_and_rest_zero() {
    let Some(vk) = device() else { return };
    let spv = rust_shader("qsa_select::qsa_select").expect("rust shader qsa_select");
    let pipe = vk
        .pipeline_named("qsa_select::qsa_select", spv, 2, 24, Some(32))
        .expect("pipeline");
    let mut rng = Rng(0x00b0_d9e7);
    for &ratio in &[1usize, 4, 7] {
        let n_blocks = 17usize;
        let tail = if ratio == 1 { 0 } else { 3.min(ratio - 1) };
        let n_cells = n_blocks * ratio + tail;
        let widths = [
            tail,
            tail + 1,
            tail + ratio,
            tail + ratio + 1,
            tail + 2 * ratio,
            tail + 2 * ratio + (ratio / 2),
        ];
        for (wi, &width) in widths.iter().enumerate() {
            if plan(n_cells, ratio, width).is_none() {
                continue;
            }
            let scores = mode_scores(1 + (wi % 6), n_blocks, &mut rng);
            let what = format!("edge ratio={ratio} n_cells={n_cells} width={width}");
            select(&vk, &pipe, &scores, ratio, n_cells, width, &what);
        }
    }
    vk.free_pipeline(pipe);
}

// covers S19-R111, S19-R113
#[test]
fn selection_matches_at_long_contexts() {
    let Some(vk) = device() else { return };
    let spv = rust_shader("qsa_select::qsa_select").expect("rust shader qsa_select");
    let pipe = vk
        .pipeline_named("qsa_select::qsa_select", spv, 2, 24, Some(32))
        .expect("pipeline");
    let mut rng = Rng(0x0001_6a4e);
    // Qwen4's real width: top_k 2048 + ratio 4 - 1 = 2051.
    let width = 2048 + 4 - 1;
    // Cells just past the width: ratio 4, 513 blocks, no tail, whole = 512, rest = 3.
    let n_cells = 2052;
    let scores = mode_scores(1, n_cells / 4, &mut rng);
    select(
        &vk,
        &pipe,
        &scores,
        4,
        n_cells,
        width,
        "ratio=4 n_cells=2052 width=2051 (ties)",
    );

    // Near 64k cells, ratio 4: 16,384 blocks, no tail and with a ragged tail.
    for (n_cells, mode) in [(65_536usize, 5usize), (65_539, 1)] {
        let n_blocks = n_cells / 4;
        let scores = mode_scores(mode, n_blocks, &mut rng);
        let what =
            format!("ratio=4 n_cells={n_cells} n_blocks={n_blocks} width={width} mode={mode}");
        select(&vk, &pipe, &scores, 4, n_cells, width, &what);
    }

    // Ratio 1 near 64k cells: 65,536 blocks (the largest block count, eight ordered-pass chunks).
    for (n_cells, mode) in [(16_384usize, 5usize), (65_536, 1)] {
        let scores = mode_scores(mode, n_cells, &mut rng);
        let what = format!("ratio=1 n_cells={n_cells} width={width} mode={mode}");
        select(&vk, &pipe, &scores, 1, n_cells, width, &what);
    }

    // Ratio 7 with 16,384 blocks and a ragged tail (cells slightly past 114k).
    let n_cells = 16_384 * 7 + 5;
    let scores = mode_scores(1, 16_384, &mut rng);
    select(
        &vk,
        &pipe,
        &scores,
        7,
        n_cells,
        width,
        "ratio=7 n_blocks=16384 ragged tail",
    );
    vk.free_pipeline(pipe);
}
