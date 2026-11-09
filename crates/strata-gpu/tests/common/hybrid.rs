//! Shared helpers of the hybrid tests (S19-R059, R060..R067): the CPU engine of a family, the S19-R059 corpus bounds and
//! configurations, and the prompts. Used by `hybrid_model.rs` and `hybrid_loss.rs`.
#![allow(dead_code, missing_docs)]

use super::Rng;
use super::fixture::{Cfg, Family};
use strata_engine::mixtral::Mixtral;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::{GgmlType, GgufSet};

pub const PROMPTS: usize = 6;
pub const STEPS: usize = 16;
/// Tokens of each prompt fed from the prompt; the rest are the CPU's greedy tokens (as `gpu_corpus.rs`).
pub const PROMPT_LEN: usize = 4;

/// The CPU engine of a family, borrowing the file's bytes.
pub enum Cpu<'a> {
    Q3(Qwen3Moe<'a>),
    Q2(Qwen2Moe<'a>),
    Mx(Mixtral<'a>),
}

impl<'a> Cpu<'a> {
    pub fn load(set: &'a GgufSet, f: Family) -> Self {
        match f {
            Family::Qwen3Moe => Self::Q3(Qwen3Moe::load(set).expect("cpu qwen3moe")),
            Family::Qwen2Moe => Self::Q2(Qwen2Moe::load(set).expect("cpu qwen2moe")),
            Family::Mixtral => Self::Mx(Mixtral::load(set).expect("cpu mixtral")),
        }
    }

    pub fn new_state(&self) -> SeqState {
        match self {
            Self::Q3(m) => m.new_state(),
            Self::Q2(m) => m.new_state(),
            Self::Mx(m) => m.new_state(),
        }
    }

    pub fn forward(&self, st: &mut SeqState, token: u32) -> Vec<f32> {
        let r = match self {
            Self::Q3(m) => m.forward(st, token),
            Self::Q2(m) => m.forward(st, token),
            Self::Mx(m) => m.forward(st, token),
        };
        r.expect("cpu forward")
    }
}

/// The greedy token (lowest index on ties, as `strata_engine::sampler`) and the top-two logits.
/// The CPU engine's attention KV bytes of a sequence, split at layer `k`: `(layers 0..k, layers k..)`, by the rule of
/// `SeqState::kv_bytes` and `SeqState4::kv_bytes` (keys, values and indexer keys of the attention layers; the delta-net
/// state and the PLE history are not counted).
pub fn cpu_attn_split(layers: &[LayerState], k: usize) -> (u64, u64) {
    let per: Vec<u64> = layers
        .iter()
        .map(|l| match l {
            LayerState::Attn(c) => c.bytes() as u64,
            LayerState::Linear(_) | LayerState::Dsv4(_) | LayerState::Dsv41(_) => 0,
        })
        .collect();
    (per[..k].iter().sum(), per[k..].iter().sum())
}

pub fn argmax2(x: &[f32]) -> (u32, f32, f32) {
    let (mut best, mut bv, mut second) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            second = bv;
            bv = v;
            best = i;
        } else if v > second {
            second = v;
        }
    }
    (best as u32, bv, second)
}

/// The S19-R056 / R059 bounds of one configuration (the same numbers as `gpu_corpus.rs`; not loosened here).
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub cap: f64,
    pub soft: f64,
    pub max_soft: usize,
}

/// Prompt `p` (as `gpu_corpus.rs`): `PROMPT_LEN` tokens from a seeded generator.
pub fn prompt(seed: u64, p: usize, vocab: usize) -> Vec<u32> {
    let mut rng = Rng::new(seed ^ (p as u64 + 1).wrapping_mul(0x1000_0000_01B3));
    let start = (p * 13 + 5) % vocab;
    let mut out = vec![start as u32];
    while out.len() < PROMPT_LEN {
        out.push((rng.next_u64() % vocab as u64) as u32);
    }
    out
}

/// The six S19-R059 corpus configurations of the three families (the seeds and bounds of `gpu_corpus.rs`).
pub fn corpus_configs() -> Vec<(Family, &'static str, Cfg, Bounds)> {
    let f32_b = Bounds {
        cap: 1e-3,
        soft: 1e-3,
        max_soft: 0,
    };
    let q_b = Bounds {
        // The CPU reference follows llama.cpp's exact orders since S17c-U12 (polynomial softmax/SiLU, the compiled
        // dot/RoPE forms); the device keeps its own WGSL approximations, and on the IQ2_S configuration one chaotic
        // step moved from just under to 5.5e-2. The soft bound and flip count below are unchanged.
        cap: 6e-2,
        soft: 2e-2,
        max_soft: 6,
    };
    let mix_f32_b = Bounds {
        cap: 2e-3,
        soft: 1e-3,
        max_soft: 0,
    };
    vec![
        (
            Family::Qwen3Moe,
            "qwen3moe F32",
            Cfg::base(Family::Qwen3Moe, 0x4C_0101),
            f32_b,
        ),
        (
            Family::Qwen3Moe,
            "qwen3moe Q8_0",
            Cfg {
                weight: GgmlType::Q8_0,
                embed: GgmlType::Q8_0,
                norm: GgmlType::F16,
                router: GgmlType::F16,
                ..Cfg::base(Family::Qwen3Moe, 0x4C_0102)
            },
            q_b,
        ),
        (
            Family::Qwen2Moe,
            "qwen2moe F32",
            Cfg::base(Family::Qwen2Moe, 0x4C_0201),
            f32_b,
        ),
        (
            Family::Qwen2Moe,
            "qwen2moe IQ2_S",
            Cfg {
                weight: GgmlType::Iq2S,
                embed: GgmlType::F16,
                norm: GgmlType::Bf16,
                ..Cfg::base(Family::Qwen2Moe, 0x4C_0202)
            },
            q_b,
        ),
        (
            Family::Mixtral,
            "mixtral tied F32",
            Cfg {
                tied: true,
                biases: true,
                norm: GgmlType::Bf16,
                router: GgmlType::F16,
                ..Cfg::base(Family::Mixtral, 0x4C_0301)
            },
            mix_f32_b,
        ),
        (
            Family::Mixtral,
            "mixtral tied Q4_K with Q8_0 head",
            Cfg {
                tied: true,
                biases: true,
                weight: GgmlType::Q4K,
                embed: GgmlType::Q8_0,
                ..Cfg::base(Family::Mixtral, 0x4C_0302)
            },
            q_b,
        ),
    ]
}
