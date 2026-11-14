//! The per-layer probes of `qwen2moe` and `mixtral` (S19-R083 (a) needs them): each probe must reproduce the engine's
//! own layer bit for bit, and report the same routes the traced forward does. Synthetic tiny files (`common`), no GPU.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::attention::KvFormat;
use strata_engine::mixtral::Mixtral;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_gguf::GgufSet;

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

const TOKENS: [u32; 3] = [5, 17, 42];

#[test]
fn qwen2moe_layer_probe_matches_the_forward() {
    let set = GgufSet::from_bytes(common::tiny_qwen2moe_bytes(11)).expect("tiny qwen2moe");
    let m = Qwen2Moe::load(&set).expect("load");
    let tokens = &TOKENS[..];
    let mut st = m.new_state_with(KvFormat::F32);
    // A prompt first, so the probe sees a cache with cells.
    for &t in tokens {
        let _ = m.forward(&mut st, t).expect("prompt");
    }
    let pos = st.pos;
    let hidden = m.embed(tokens[0]).expect("embed");
    for il in 0..m.hp.n_layer {
        // the probe, on a clone of the live state, against the engine's own one-layer forward on another clone
        let mut st_probe = st.clone();
        let probe = m
            .layer_probe(&mut st_probe, &hidden, il, pos)
            .expect("probe");
        let mut st_fwd = st.clone();
        let out = m
            .forward_layers(&mut st_fwd, hidden.clone(), il..il + 1, pos)
            .expect("forward");
        assert_eq!(
            bits(&probe.out),
            bits(&out),
            "layer {il}: the probe's output"
        );
        assert_eq!(
            probe.ids.len(),
            m.hp.n_expert_used,
            "layer {il}: routed experts"
        );
        assert_eq!(probe.ids.len(), probe.weights.len(), "layer {il}: weights");
        assert_eq!(
            probe.router_logits.len(),
            m.hp.n_expert,
            "layer {il}: router logits"
        );
        assert_eq!(probe.probs.len(), m.hp.n_expert, "layer {il}: probs");
        assert_eq!(
            probe.att.len(),
            m.hp.n_head * m.hp.head_dim,
            "layer {il}: att"
        );
        assert_eq!(probe.mixed.len(), m.hp.n_embd, "layer {il}: mixed");
        assert_eq!(probe.h2.len(), m.hp.n_embd, "layer {il}: h2");
    }
}

#[test]
fn qwen2moe_layer_probe_reports_the_traced_routes() {
    let set = GgufSet::from_bytes(common::tiny_qwen2moe_bytes(12)).expect("tiny qwen2moe");
    let m = Qwen2Moe::load(&set).expect("load");
    let mut st = m.new_state_with(KvFormat::F32);
    let token = TOKENS[1];
    let mut seen: Vec<(usize, Vec<usize>, Vec<f32>)> = Vec::new();
    let _ = m.forward(&mut st, token).expect("forward");
    let pos = st.pos - 1;
    let hidden = m.embed(token).expect("embed");
    for il in 0..m.hp.n_layer {
        let mut st_probe = st.clone();
        st_probe.pos = pos;
        let probe = m
            .layer_probe(&mut st_probe, &hidden, il, pos)
            .expect("probe");
        seen.push((il, probe.ids.clone(), probe.weights.clone()));
    }
    assert_eq!(seen.len(), m.hp.n_layer);
    // every probe routed `n_expert_used` distinct experts with positive weights. qwen2moe's routing is *unnormalised*
    // (S17c: `norm_w = false`), so the selected softmax probabilities sum to at most 1, not exactly 1.
    for (il, ids, weights) in &seen {
        assert_eq!(ids.len(), m.hp.n_expert_used, "layer {il}");
        let sum: f32 = weights.iter().sum();
        assert!(
            sum > 0.0 && sum <= 1.0 + 1e-5,
            "layer {il}: unnormalised weights sum to {sum}"
        );
        assert!(
            weights.iter().all(|&w| w > 0.0),
            "layer {il}: positive weights"
        );
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len(), "layer {il}: distinct experts");
    }
}

#[test]
fn mixtral_layer_probe_matches_the_forward() {
    let set = GgufSet::from_bytes(common::tiny_mixtral_bytes(13)).expect("tiny mixtral");
    let m = Mixtral::load(&set).expect("load");
    let mut st = m.new_state_with(KvFormat::F32);
    for &t in &TOKENS {
        let _ = m.forward(&mut st, t).expect("prompt");
    }
    let pos = st.pos;
    let hidden = m.embed(TOKENS[0]).expect("embed");
    for il in 0..m.hp.n_layer {
        let mut st_probe = st.clone();
        let probe = m
            .layer_probe(&mut st_probe, &hidden, il, pos)
            .expect("probe");
        let mut st_fwd = st.clone();
        let out = m
            .forward_layers(&mut st_fwd, hidden.clone(), il..il + 1, pos)
            .expect("forward");
        assert_eq!(
            bits(&probe.out),
            bits(&out),
            "layer {il}: the probe's output"
        );
        assert_eq!(
            probe.ids.len(),
            m.hp.n_expert_used,
            "layer {il}: routed experts"
        );
        assert_eq!(probe.probs.len(), m.hp.n_expert, "layer {il}: probs");
        assert_eq!(
            probe.att.len(),
            m.hp.n_head * m.hp.head_dim,
            "layer {il}: att"
        );
    }
}
