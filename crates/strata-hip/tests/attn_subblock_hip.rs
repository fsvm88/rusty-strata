//! A prompt chunk taller than the attention scratch runs its queries in sub-blocks and gives the same logits as one launch
//! (ADR 0051 step 3). Synthetic `qwen4exp` fixture; skips without a HIP device.

#![allow(missing_docs)]

mod common;
use common::{Arch, CTX, Quant, hip_enabled_for};
#[path = "common/expert.rs"]
mod expert;
use expert::fixture_set;

use strata_hip::Hip;
use strata_hip::model4::HipQwen4;

const TOKENS: [u32; 13] = [5, 17, 3, 90, 41, 41, 8, 63, 12, 7, 22, 30, 58];

fn logits(cap: usize) -> Vec<f32> {
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let hip = Hip::open().expect("HIP opens");
    hip.set_attn_rows_cap(cap);
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, &set, CTX, &mask).expect("load");
    m.prefill(&TOKENS[..12]).expect("prefill");
    m.forward(TOKENS[12]).expect("forward")
}

#[test]
fn sub_block_attention_matches_one_launch() {
    if !hip_enabled_for("sub_block_attention_matches_one_launch") {
        return;
    }
    let whole = logits(0);
    for cap in [1, 3, 5] {
        assert_eq!(whole, logits(cap), "attention rows capped at {cap}");
    }
}
