//! S19-R121: a prompt chunk that copies each layer's host-cached experts to the device on a second stream (while the
//! layer before it runs) reads the same bytes as the zero-copy launches, so the KV and state it leaves, and every logit
//! after it, are bit-identical with the staging on, off, or limited to part of a layer. Synthetic `qwen4exp` fixture with
//! most experts in host memory; skips without a HIP device.

#![allow(missing_docs)]

mod common;
use common::{Rng, hip_enabled_for, n_experts, slot_bytes};
#[path = "common/expert.rs"]
mod expert;
use expert::fixture_set_qwen4_experts;

use strata_engine::expert_plan::Profile;
use strata_gguf::GgufSet;
use strata_hip::model4::HipQwen4;
use strata_hip::{Hip, StageCounts};

/// Prompt rows of the two calls: each one chunk of at least the staging threshold (256).
const PROMPT: [usize; 2] = [300, 280];
const CONTEXT: usize = 1024;

fn profile(n_layer: usize, n_expert: usize) -> Profile {
    let mut rng = Rng::new(7);
    let counts: Vec<u64> = (0..n_layer * n_expert)
        .map(|_| rng.below(1000) + 1)
        .collect();
    Profile::from_counts(n_layer as u32, n_expert as u32, 0, &counts)
}

fn run(
    set: &GgufSet,
    n_layer: usize,
    budget: u64,
    stage_mib: usize,
) -> (Vec<Vec<f32>>, StageCounts) {
    let hip = Hip::open().expect("HIP opens");
    // the grouped expert launches (the only path that stages) run in fast mode, as the server's
    hip.set_fast_matvec(true);
    hip.set_expert_vram_budget(budget);
    hip.set_expert_profile(Some(profile(n_layer, n_experts(set))));
    hip.set_host_mem_available_bytes(Some(u64::MAX / 4));
    hip.set_host_expert_cache_from_env();
    assert!(hip.host_expert_cache_enabled(), "the host cache is on");
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, set, CONTEXT, &mask).expect("load");
    assert!(
        m.chunk_capacity() >= PROMPT[0],
        "the grouped chunk path: {}",
        m.chunk_capacity()
    );
    m.set_prefill_stage_mib(stage_mib);
    let total = PROMPT[0] + PROMPT[1];
    let tokens: Vec<u32> = (0..total + 4)
        .map(|i| ((i * 37 + 11) % 96) as u32)
        .collect();
    // two chunks: the second one stages layer 0 at its start and reads the first one's KV
    m.prefill(&tokens[..PROMPT[0]]).expect("prefill");
    m.prefill(&tokens[PROMPT[0]..total])
        .expect("second prefill");
    let steps = tokens[total..]
        .iter()
        .map(|&t| m.forward(t).expect("forward"))
        .collect();
    (steps, m.prefill_stage_counts())
}

// covers S19-R121
#[test]
fn staged_prompt_chunks_equal_the_zero_copy_ones_bit_for_bit() {
    if !hip_enabled_for("staged_prompt_chunks_equal_the_zero_copy_ones_bit_for_bit") {
        return;
    }
    if std::env::var_os("STRATA_HOST_EXPERT_CACHE").is_some_and(|v| v == "0") {
        eprintln!("SKIP: STRATA_HOST_EXPERT_CACHE=0");
        return;
    }
    let (set, n_layer) = fixture_set_qwen4_experts(32);
    let n_expert = n_experts(&set);
    // a quarter of the experts on the card, the rest in the host cache
    let budget = (0..n_layer).map(|l| slot_bytes(&set, l)).sum::<u64>() * n_expert as u64 / 4;
    let (off, off_c) = run(&set, n_layer, budget, 0);
    assert_eq!(off_c, StageCounts::default(), "staging off stages nothing");
    let (on, on_c) = run(&set, n_layer, budget, 64);
    eprintln!("staged: {on_c:?}");
    assert!(
        on_c.layers >= 2 * n_layer as u64,
        "every layer of both chunks was staged: {on_c:?}"
    );
    assert!(
        on_c.experts > 0 && on_c.bytes > 0 && on_c.copies > 0,
        "{on_c:?}"
    );
    assert_eq!(
        on_c.used, on_c.layers,
        "every staged slot was read: {on_c:?}"
    );
    assert_eq!(
        on, off,
        "staged experts are the same bytes: bit-equal logits"
    );
    // a scratch too small for a whole layer: part of each layer staged, the rest read in place
    let slot_one = slot_bytes(&set, 0) as usize;
    let tiny_mib = 1usize.max((3 * slot_one) >> 20);
    let (part, part_c) = run(&set, n_layer, budget, tiny_mib);
    eprintln!("partial: {part_c:?} (slot of one expert {slot_one} bytes)");
    assert!(part_c.experts > 0, "{part_c:?}");
    assert_eq!(part, off, "a partly staged layer is bit-equal too");
}
