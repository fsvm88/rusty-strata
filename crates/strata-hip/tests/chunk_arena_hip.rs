//! S19-R124: a prompt chunk's buffers that only one phase of a layer uses share one allocation. A model loaded with that
//! arena gives the same residual streams and logits, bit for bit, as one loaded with every buffer separate, over prompt
//! chunks that run every phase (the embedding rows, the PLE step, the attention mixer before and past the indexer window,
//! the delta-net mixer, the grouped routed experts, the shared expert) and over the one-token steps after them (which take
//! the same chunk buffers), and it loads in fewer device bytes. Synthetic `qwen4exp` fixture; skips without a HIP device.
#![allow(missing_docs)]

mod common;
use common::device::qwen4::{self, Cfg4, Kinds4};
use common::hip_enabled_for;
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::model4::HipQwen4;
use strata_hip::{Hip, live_device_bytes};

const CONTEXT: usize = 1024;
/// Prompt rows of the two prefill calls (one chunk each), then the one-token steps.
const PROMPT: [usize; 2] = [300, 280];
const STEPS: usize = 4;

struct Run {
    residual: Vec<f32>,
    logits: Vec<Vec<f32>>,
    load_bytes: u64,
}

fn run(set: &GgufSet, n_layer: usize, arena: bool) -> Run {
    let hip = Hip::open().expect("HIP opens");
    // the grouped expert launches run in fast mode, as the server's
    hip.set_fast_matvec(true);
    hip.set_chunk_arena(arena);
    let before = live_device_bytes();
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, set, CONTEXT, &mask).expect("load");
    let load_bytes = live_device_bytes().saturating_sub(before);
    assert!(
        m.chunk_capacity() >= PROMPT[0],
        "the grouped chunk path: {}",
        m.chunk_capacity()
    );
    let total = PROMPT[0] + PROMPT[1];
    let tokens: Vec<u32> = (0..total + STEPS)
        .map(|i| ((i * 37 + 11) % 90) as u32)
        .collect();
    let residual = m
        .prefill_residual(&tokens[..PROMPT[0]])
        .expect("first chunk");
    m.prefill(&tokens[PROMPT[0]..total]).expect("second chunk");
    let logits = tokens[total..]
        .iter()
        .map(|&t| m.forward(t).expect("forward"))
        .collect();
    Run {
        residual,
        logits,
        load_bytes,
    }
}

fn differing(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "same lengths");
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

// covers S19-R124
#[test]
fn the_chunk_arena_gives_the_separate_buffers_bits_in_less_memory() {
    if !hip_enabled_for("the_chunk_arena_gives_the_separate_buffers_bits_in_less_memory") {
        return;
    }
    // PLE on layer 2, an indexer with a 7-cell window (`top_k = 4`, ratio 4), so both chunks straddle it; quantised
    // experts on the grouped launches
    let cfg = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 4,
        index_tensors: true,
        ..Cfg4::base(11, Kinds4::b(), GgmlType::Bf16)
    };
    let set = GgufSet::from_bytes(qwen4::write(&cfg)).expect("fixture gguf");
    let separate = run(&set, cfg.n_layer, false);
    let arena = run(&set, cfg.n_layer, true);
    let res_diff = differing(&arena.residual, &separate.residual);
    let logit_diff: usize = arena
        .logits
        .iter()
        .zip(&separate.logits)
        .map(|(a, b)| differing(a, b))
        .sum();
    eprintln!(
        "chunk arena: {} residual values, {res_diff} differing; {STEPS} logit rows, {logit_diff} differing; load {} bytes \
         with the arena, {} without",
        arena.residual.len(),
        arena.load_bytes,
        separate.load_bytes
    );
    assert_eq!(
        arena.residual.len(),
        PROMPT[0] * cfg.hc * cfg.e,
        "every row's streams"
    );
    assert_eq!(
        res_diff, 0,
        "the chunk's residual streams are the same bits"
    );
    assert_eq!(
        logit_diff, 0,
        "the steps after the chunks give the same bits"
    );
    assert!(
        arena.load_bytes < separate.load_bytes,
        "the arena takes less device memory: {} against {}",
        arena.load_bytes,
        separate.load_bytes
    );
}
