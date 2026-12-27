//! The device-side rollback point of `HipQwen4` (`mark` / `rollback`, the MTP verify window's checkpoint): after a
//! rollback the same tokens give bit-identical logits, whether they are replayed one at a time or as a window. Synthetic
//! `qwen4exp` fixture; skips without a HIP device.

#![allow(missing_docs)]

mod common;
use common::{Arch, CTX, Quant, hip_enabled_for};
#[path = "common/expert.rs"]
mod expert;
use expert::fixture_set;

use strata_hip::Hip;
use strata_hip::model4::HipQwen4;

const PREFIX: [u32; 6] = [5, 17, 3, 90, 41, 8];
const REJECTED: [u32; 4] = [63, 12, 7, 22];
const REPLAY: [u32; 4] = [30, 58, 9, 44];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_device_rollback_point_restores_the_recurrent_state_bit_for_bit() {
    if !hip_enabled_for("a_device_rollback_point_restores_the_recurrent_state_bit_for_bit") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let hip = Hip::open().expect("HIP opens");
    let mask = vec![true; n_layer];
    let mut m = HipQwen4::load_split(hip, &set, CTX, &mask).expect("load");
    assert!(m.can_mark(), "every layer on the device");
    assert!(m.rollback().is_err(), "no point taken yet");
    m.prefill(&PREFIX).expect("prefill");

    // reference: the replay straight after the prefix, token by token
    m.mark().expect("mark");
    let reference: Vec<Vec<u32>> = REPLAY
        .iter()
        .map(|&t| bits(&m.forward(t).expect("forward")))
        .collect();
    m.rollback().expect("rollback");

    // a rejected window, then back, then the replay one token at a time
    m.mark().expect("mark");
    m.window_residual(&REJECTED).expect("window");
    m.rollback().expect("rollback");
    let again: Vec<Vec<u32>> = REPLAY
        .iter()
        .map(|&t| bits(&m.forward(t).expect("forward")))
        .collect();
    assert_eq!(again, reference, "one-token replay after a rejected window");

    // the second rollback returns to the same point again (a point survives being restored)
    m.rollback().expect("rollback again");
    let third: Vec<Vec<u32>> = REPLAY
        .iter()
        .map(|&t| bits(&m.forward(t).expect("forward")))
        .collect();
    assert_eq!(third, reference, "a second rollback to the same point");
}

#[test]
fn a_window_through_the_per_token_expert_path_equals_the_token_by_token_logits() {
    if !hip_enabled_for(
        "a_window_through_the_per_token_expert_path_equals_the_token_by_token_logits",
    ) {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let mask = vec![true; n_layer];
    let load =
        || HipQwen4::load_split(Hip::open().expect("HIP opens"), &set, CTX, &mask).expect("load");
    let mut single = load();
    single.prefill(&PREFIX).expect("prefill");
    let want: Vec<u32> = REPLAY
        .iter()
        .flat_map(|&t| bits(&single.forward(t).expect("forward")))
        .collect();
    for (seq, ov) in [(0usize, false), (4, false), (4, true)] {
        let mut m = load();
        m.set_window_seq(seq);
        m.set_window_overlap(ov);
        m.prefill(&PREFIX).expect("prefill");
        let (rows, _) = m.window_residual(&REPLAY).expect("window");
        assert_eq!(bits(&rows), want, "window_seq {seq}");
    }
}

#[test]
fn a_window_over_the_row_limit_is_refused_before_it_moves_the_sequence() {
    if !hip_enabled_for("a_window_over_the_row_limit_is_refused_before_it_moves_the_sequence") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let mask = vec![true; n_layer];
    let mut m =
        HipQwen4::load_split(Hip::open().expect("HIP opens"), &set, CTX, &mask).expect("load");
    m.prefill(&PREFIX).expect("prefill");
    let at = m.position();
    let window = [REPLAY[0]; 9];
    assert!(m.window(&window).is_err());
    assert_eq!(m.position(), at);
    m.window(&window[..8]).expect("eight rows fit");
    assert_eq!(m.position(), at + 8);
}

#[test]
fn a_rollback_point_does_not_outlive_its_sequence() {
    if !hip_enabled_for("a_rollback_point_does_not_outlive_its_sequence") {
        return;
    }
    let (set, n_layer) = fixture_set(Arch::Qwen4, Quant::Mixed);
    let mask = vec![true; n_layer];
    let mut m =
        HipQwen4::load_split(Hip::open().expect("HIP opens"), &set, CTX, &mask).expect("load");
    m.prefill(&PREFIX).expect("prefill");
    let slot = m.slot_state().expect("state");
    m.mark().expect("mark");
    m.reset().expect("reset");
    assert!(m.rollback().is_err(), "after a reset");
    assert_eq!(m.position(), 0);
    m.prefill(&REPLAY).expect("prefill");
    m.mark().expect("mark");
    m.install_slot_state(slot).expect("install");
    assert!(m.rollback().is_err(), "after another state was installed");
    assert_eq!(m.position(), PREFIX.len());
}
