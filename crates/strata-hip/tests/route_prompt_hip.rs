//! The route counts rank decode routing: the prompt's routing stays out of them unless asked (ADR 0051 step 2; a replay of
//! a real Qwen4 trace measured the decode hit rate 0.674 with prompt counts and 0.774 without). Synthetic `qwen4exp`
//! fixture; skips without a HIP device.

#![allow(missing_docs)]

mod common;
use common::{Arch, CTX, PREFILL, Quant, hip_enabled_for};
#[path = "common/expert.rs"]
mod expert;
use expert::fixture_set;

use strata_hip::Hip;
use strata_hip::model4::HipQwen4;

const TOKENS: [u32; 13] = [5, 17, 3, 90, 41, 41, 8, 63, 12, 7, 22, 30, 58];

fn counts(count_prompt: bool) -> (u64, u64) {
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let hip = Hip::open().expect("HIP opens");
    hip.set_route_counting(true);
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, &set, CTX, &mask).expect("load");
    m.set_count_prompt_routes(count_prompt);
    m.prefill(&TOKENS[..PREFILL]).expect("prefill");
    let after_prompt: u64 = m
        .take_route_counts()
        .expect("read")
        .map_or(0, |c| c.iter().map(|&v| u64::from(v)).sum());
    for &t in &TOKENS[PREFILL..] {
        m.forward(t).expect("forward");
    }
    let after_decode: u64 = m
        .take_route_counts()
        .expect("read")
        .map_or(0, |c| c.iter().map(|&v| u64::from(v)).sum());
    (after_prompt, after_decode)
}

#[test]
fn the_prompt_is_not_counted_unless_asked() {
    if !hip_enabled_for("the_prompt_is_not_counted_unless_asked") {
        return;
    }
    let (prompt, decode) = counts(false);
    assert_eq!(prompt, 0, "prefill adds nothing to the counts");
    assert!(decode > 0, "decode steps are counted");
    let (prompt_on, decode_on) = counts(true);
    assert!(prompt_on > 0, "the old behaviour is available");
    assert_eq!(decode_on, decode, "decode counts are the same either way");
}
