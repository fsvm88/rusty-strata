//! A saved state whose layers do not hold what the model needs is refused, on the layers that stay on the host too.
#![allow(missing_docs)]

#[path = "common/mod.rs"]
mod hip_common;

use hip_common::{skip, with_set};
use strata_engine::model::LayerState;
use strata_hip::Hip;
use strata_hip::deepseek2::HipDeepseek2;
use strata_hip::gptoss::HipGptOss;
use strata_testkit::{self as common, Deepseek2Opts, GptOssOpts};

macro_rules! check {
    ($name:literal, $dev:ident, $bytes:expr) => {
        with_set(concat!($name, "-slot"), &$bytes, |set| {
            let load = || $dev::load_split(Hip::open().unwrap(), set, 64, 1).unwrap();
            let mut m = load();
            m.prefill(&[1, 2, 3]).unwrap();
            let good = m.slot_state().unwrap();
            let next = m.forward(4).unwrap();
            for il in 0..good.layers.len() {
                let mut short = good.clone();
                let LayerState::Attn(c) = &mut short.layers[il] else {
                    panic!("layer {il}")
                };
                let row = c.k.len() / 3;
                c.k.truncate(2 * row);
                let mut other = load();
                let e = other
                    .install_slot_state(short)
                    .expect_err(&format!("{} layer {il}", $name));
                assert!(e.to_string().contains(&format!("layer {il} ")), "{e}");
                assert_eq!(other.position(), 0);
                other.install_slot_state(good.clone()).unwrap();
                assert_eq!(other.forward(4).unwrap(), next, "{} layer {il}", $name);
            }
        });
    };
}

// covers S24-R005
#[test]
fn a_state_with_a_short_cache_is_refused_on_every_layer() {
    if skip() {
        return;
    }
    // the exact mode: both keep their caches on the host
    check!(
        "gptoss",
        HipGptOss,
        common::tiny_gptoss_opts(3, &GptOssOpts::default())
    );
    check!(
        "deepseek2",
        HipDeepseek2,
        common::tiny_deepseek2_opts(3, &Deepseek2Opts::default())
    );
}
