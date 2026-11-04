//! The routed-expert counts of the expert offload on HIP (S23-R018) for the three dense-MoE families: a routed use is a hit
//! when its layer's gate, up and down tensors are all in video memory and a miss otherwise, and a miss reads its host
//! matrices' expert slices. The expected counts come from the fixture file (its tensor sizes and top-k), not from the
//! code under test. Synthetic fixtures; skips without a HIP device.

#![allow(missing_docs)]

/// xorshift64*: the GPU fixture suite's generator (the fixture reads it as `super::Rng`).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[path = "../../strata-gpu/tests/common/fixture.rs"]
mod fixture;

use fixture::{Cfg, Family};
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::moe::{HipMoe, MoeFamily};
use strata_hip::qwen3moe::HipQwen3Moe;
use strata_hip::{ExpertStats, Hip};

fn hip_or_skip(test: &str) -> bool {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_HIP=0");
        return false;
    }
    if !Hip::is_available() {
        eprintln!("SKIP {test}: no HIP device");
        return false;
    }
    true
}

/// The stored bytes of each layer's gate, up and down tensors (whole fused tensors, as the budget claims them).
fn tensor_bytes(set: &GgufSet, il: usize) -> [u64; 3] {
    ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].map(|t| {
        set.tensor_data(&format!("blk.{il}.{t}.weight"))
            .expect("expert tensor")
            .len() as u64
    })
}

/// The expected counts of `rows` routed rows: `resident[il]` says which of the layer's gate, up and down are in video
/// memory; a use is a hit when all three are, else a miss that reads the host ones' expert slices (`ne` experts).
fn expected(
    resident: &[[bool; 3]],
    bytes: &[[u64; 3]],
    ne: u64,
    used: u64,
    rows: u64,
) -> ExpertStats {
    let mut e = ExpertStats::default();
    for (res, b) in resident.iter().zip(bytes) {
        if res.iter().all(|&r| r) {
            e.hits += rows * used;
        } else {
            e.misses += rows * used;
            for i in 0..3 {
                if !res[i] {
                    e.read_bytes += rows * used * (b[i] / ne);
                }
            }
        }
    }
    e
}

/// The budget that leaves the first layer's gate and up in video memory and its down, and every later layer, in host
/// memory: the claims are made in load order, gate then up then down, per layer.
fn mixed_budget(bytes: &[[u64; 3]]) -> u64 {
    bytes[0][0] + bytes[0][1]
}

fn residency_mixed(n: usize) -> Vec<[bool; 3]> {
    (0..n)
        .map(|il| {
            if il == 0 {
                [true, true, false]
            } else {
                [false; 3]
            }
        })
        .collect()
}

fn residency_first_layer_only(n: usize) -> Vec<[bool; 3]> {
    (0..n)
        .map(|il| if il == 0 { [true; 3] } else { [false; 3] })
        .collect()
}

/// Three routed rows: a two-token prefill and one step (the prompt and the decode both count).
const TOKENS: [u32; 3] = [5, 17, 3];

// covers S23-R018
#[test]
fn qwen3moe_counts_a_mixed_layer_as_a_miss_and_its_host_slices_as_bytes() {
    let name = "qwen3moe_counts_a_mixed_layer_as_a_miss_and_its_host_slices_as_bytes";
    if !hip_or_skip(name) {
        return;
    }
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        ..Cfg::base(Family::Qwen3Moe, 71)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let bytes: Vec<[u64; 3]> = (0..cfg.n_layer).map(|il| tensor_bytes(&set, il)).collect();
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(mixed_budget(&bytes));
    let mut m = HipQwen3Moe::load_split(hip, &set, 64, cfg.n_layer).expect("load");
    assert_eq!(m.device_layers(), cfg.n_layer, "every layer on the device");
    m.prefill(&TOKENS[..2]).expect("prefill");
    m.forward(TOKENS[2]).expect("forward");
    let want = expected(
        &residency_mixed(cfg.n_layer),
        &bytes,
        cfg.ne as u64,
        cfg.k as u64,
        3,
    );
    // no layer is fully resident here, so a mixed layer must count as misses and not as a hit
    assert_eq!(want.hits, 0, "{want:?}");
    assert!(want.misses > 0 && want.read_bytes > 0, "{want:?}");
    assert_eq!(
        m.take_expert_stats(),
        Some(want),
        "the prompt and the decode rows"
    );
    assert_eq!(
        m.take_expert_stats(),
        Some(ExpertStats::default()),
        "the take clears the counts"
    );
}

// covers S23-R018
#[test]
fn qwen3moe_counts_hits_when_a_layer_fits_whole() {
    let name = "qwen3moe_counts_hits_when_a_layer_fits_whole";
    if !hip_or_skip(name) {
        return;
    }
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        ..Cfg::base(Family::Qwen3Moe, 72)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let bytes: Vec<[u64; 3]> = (0..cfg.n_layer).map(|il| tensor_bytes(&set, il)).collect();
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(bytes[0].iter().sum());
    let mut m = HipQwen3Moe::load_split(hip, &set, 64, cfg.n_layer).expect("load");
    for &t in &TOKENS {
        m.forward(t).expect("forward");
    }
    let want = expected(
        &residency_first_layer_only(cfg.n_layer),
        &bytes,
        cfg.ne as u64,
        cfg.k as u64,
        3,
    );
    assert_eq!(want.hits, 3 * cfg.k as u64, "layer 0 is all hits");
    assert_eq!(m.take_expert_stats(), Some(want));
}

// covers S23-R018
#[test]
fn qwen3moe_with_the_whole_model_resident_counts_no_misses() {
    let name = "qwen3moe_with_the_whole_model_resident_counts_no_misses";
    if !hip_or_skip(name) {
        return;
    }
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        ..Cfg::base(Family::Qwen3Moe, 73)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let hip = Hip::open().expect("HIP opens");
    hip.set_expert_vram_budget(u64::MAX / 2);
    let mut m = HipQwen3Moe::load_split(hip, &set, 64, cfg.n_layer).expect("load");
    m.prefill(&TOKENS).expect("prefill");
    let rows = TOKENS.len() as u64;
    assert_eq!(
        m.take_expert_stats(),
        Some(ExpertStats {
            hits: rows * cfg.k as u64 * cfg.n_layer as u64,
            misses: 0,
            read_bytes: 0,
        })
    );
}

// covers S23-R018
#[test]
fn a_model_without_an_expert_budget_reports_no_expert_counts() {
    let name = "a_model_without_an_expert_budget_reports_no_expert_counts";
    if !hip_or_skip(name) {
        return;
    }
    let cfg = Cfg {
        weight: GgmlType::Q8_0,
        ..Cfg::base(Family::Qwen3Moe, 74)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let hip = Hip::open().expect("HIP opens");
    let mut m = HipQwen3Moe::load_split(hip, &set, 64, cfg.n_layer).expect("load");
    m.forward(TOKENS[0]).expect("forward");
    assert_eq!(
        m.take_expert_stats(),
        None,
        "no --expert-cache-mib: nothing is counted and nothing is reported (as the wgpu engine)"
    );
}

// covers S23-R018
#[test]
fn qwen2moe_and_mixtral_count_their_routed_uses_the_same_way() {
    let name = "qwen2moe_and_mixtral_count_their_routed_uses_the_same_way";
    if !hip_or_skip(name) {
        return;
    }
    for (family, moe, seed) in [
        (Family::Qwen2Moe, MoeFamily::Qwen2, 75u64),
        (Family::Mixtral, MoeFamily::Mixtral, 76u64),
    ] {
        let cfg = Cfg {
            weight: GgmlType::Q8_0,
            ..Cfg::base(family, seed)
        };
        let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
        let bytes: Vec<[u64; 3]> = (0..cfg.n_layer).map(|il| tensor_bytes(&set, il)).collect();
        let hip = Hip::open().expect("HIP opens");
        hip.set_expert_vram_budget(mixed_budget(&bytes));
        let mut m =
            HipMoe::load_split(hip, &set, 64, cfg.n_layer, moe).expect("load under a budget");
        m.prefill(&TOKENS[..2]).expect("prefill");
        m.forward(TOKENS[2]).expect("forward");
        let want = expected(
            &residency_mixed(cfg.n_layer),
            &bytes,
            cfg.ne as u64,
            cfg.k as u64,
            3,
        );
        assert_eq!(m.take_expert_stats(), Some(want), "{family:?}");
    }
}
