//! qwen4exp hyperparameter validation (S17-R003): bad values are errors, never panics.
#![allow(missing_docs)]

use strata_engine::deltanet::LinearShape;
use strata_engine::model4::Hp4;

fn good() -> Hp4 {
    Hp4 {
        n_layer: 4,
        n_embd: 64,
        n_head: 8,
        n_head_kv: 2,
        head_dim: 16,
        n_expert: 8,
        n_expert_used: 2,
        n_ff_exp: 16,
        n_ff_shexp: 16,
        rope_base: 1e6,
        n_rot: 8,
        eps: 1e-6,
        hc: 4,
        hc_rank: 8,
        linear: LinearShape {
            conv_kernel: 4,
            head_dim: 16,
            n_k_heads: 2,
            n_v_heads: 4,
        },
        recurrent: vec![true, true, true, false],
        dense_limit: 100,
        index: None,
        ratios: vec![],
        n_vocab: 100,
        ple: None,
    }
}

// covers S17-R003
// covers S04-R001
#[test]
fn bad_qwen4exp_hyperparameters_are_errors() {
    good().validate().unwrap();
    type Mutate = fn(&mut Hp4);
    let cases: [(&str, Mutate); 15] = [
        ("ssm.conv_kernel", |h| h.linear.conv_kernel = 1),
        ("head_count_kv", |h| h.n_head_kv = 0),
        ("multiple of head_count_kv", |h| h.n_head_kv = 3),
        ("exceeds expert_count", |h| h.n_expert_used = 9),
        ("expert_feed_forward_length", |h| h.n_ff_exp = 0),
        ("expert_shared_feed_forward_length", |h| h.n_ff_shexp = 0),
        ("rope.dimension_count", |h| h.n_rot = 18),
        ("recurrent layer map", |h| {
            h.recurrent.pop().map(drop).unwrap_or_default()
        }),
        ("ssm.group_count", |h| h.linear.n_k_heads = 0),
        ("hyper_connection.count", |h| h.hc = 0),
        ("hyper_connection.low_rank", |h| h.hc_rank = 0),
        ("overflows", |h| h.linear.head_dim = usize::MAX / 2),
        ("positive and finite", |h| h.rope_base = f32::INFINITY),
        // a file that declares sparse layers must carry the indexer's hyperparameters (S04-R001)
        ("compress_ratios is non-zero", |h| {
            h.ratios = vec![0, 0, 4, 0];
            h.index = None;
        }),
        ("indexer.head_count and key_length", |h| {
            h.ratios = vec![0, 4, 0, 0];
            h.index = Some((0, 128, 8));
        }),
    ];
    for (needle, mutate) in cases {
        let mut h = good();
        mutate(&mut h);
        let err = h.validate().unwrap_err().to_string();
        assert!(err.contains(needle), "{needle}: {err}");
    }
}
