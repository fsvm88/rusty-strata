//! The qwen4exp layer with its QSA indexer on the device (spec S19-R110..R113): the chained run goes past the dense
//! range `top_k + ratio - 1`, so the device has to select the cells itself and must match the engine's
//! `forward_layers`, which runs `qsa::select_with`. The fixture carries the `indexer.*` tensors and the per-layer
//! compress ratios (the engine's `dense_limit` is then unlimited, as on a real sparse file).

mod common;

use common::gpu_or_skip;
use common::layer4_run::{BOUND, chained, per_token};
use common::qwen4::{Cfg4, Kinds4, set_of};
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgmlType;
use strata_gpu::Ops;

/// The sparse fixture: a ratio of 4, indexer key length 32, two indexer heads and a budget of 8 blocks, so the dense
/// range is `8 + 4 - 1 = 11` cells.
fn sparse_cfg(seed: u64) -> Cfg4 {
    let mut c = Cfg4::base(seed, Kinds4::a(), GgmlType::Bf16);
    c.index_ratio = 4;
    c.index_heads = 2;
    c.index_dim = 32;
    c.index_top_k = 8;
    c
}

/// The 16 input tokens of the runs (a few beyond the dense range of 11, so positions 11 to 15 select cells).
fn tokens() -> Vec<u32> {
    (0..16u32).map(|i| (i * 7 + 3) % 96).collect()
}

// covers S19-R112
// covers S19-R113
#[test]
fn a_sparse_attention_layer_past_the_dense_limit_matches_the_engine() {
    let Some(gpu) = gpu_or_skip("a_sparse_attention_layer_past_the_dense_limit_matches_the_engine")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let c = sparse_cfg(0x5D_1101);
    let set = set_of(&c);
    let model = Qwen4Exp::load(&set).expect("engine load");
    // every sparse layer carries its indexer: the engine's dense range is unlimited, so the CPU reference runs its
    // own sparse selection and the device must match it past 11 cells
    assert_eq!(
        model.hp.dense_limit,
        usize::MAX,
        "the fixture's sparse layers must all carry indexer weights"
    );
    assert!(
        model.hp.ratios.iter().any(|&r| r > 0),
        "the fixture must declare compress ratios"
    );
    let tokens = tokens();
    for il in [1usize, 3] {
        let pt = per_token(&gpu, &ops, &set, &model, il, &tokens);
        let ch = chained(&gpu, &ops, &set, &model, il, &tokens);
        eprintln!(
            "qsa layer {il}: per token stream {:.2e}, contribution {:.2e} ({:.2e} of the stream); chained 16 tokens stream {:.2e}, contribution {:.2e}; CPU chain noise floor {:.2e}",
            pt.stream, pt.delta, pt.ratio, ch.stream, ch.delta, ch.noise
        );
        assert!(
            pt.stream < BOUND,
            "layer {il}: per-token stream {:.2e} over {BOUND:.0e}",
            pt.stream
        );
        assert!(
            ch.stream < BOUND,
            "layer {il}: chained stream {:.2e} over {BOUND:.0e}",
            ch.stream
        );
    }
}
