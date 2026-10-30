//! G4 synthetic corpus (spec S19-R059): a `GpuEngine` on one device runs several prompts on synthetic GGUF files, with
//! `reset()` between prompts, teacher forced against the CPU engine. Synthetic files only: no real model file is loaded
//! (S19-R059, VRAM is shared with `strata.service`). Prefill is not built: every prompt token is one step. Every test
//! skips with no adapter or with `STRATA_TEST_GPU=0`.
mod common;

use common::fixture::{self, Cfg, Family};
use common::{Rng, gpu_or_skip, rel_err};
use strata_engine::mixtral::Mixtral;
use strata_engine::model::SeqState;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::{EngineOptions, GpuEngine};

const PROMPTS: usize = 6;
const STEPS: usize = 16;
/// Tokens of each prompt that are fed from the prompt (the rest are the CPU's greedy tokens).
const PROMPT_LEN: usize = 4;

/// The CPU engine of a family, borrowing the file's bytes (the forward pass only).
enum Cpu<'a> {
    Q3(Qwen3Moe<'a>),
    Q2(Qwen2Moe<'a>),
    Mx(Mixtral<'a>),
}

impl<'a> Cpu<'a> {
    fn load(set: &'a GgufSet, f: Family) -> Self {
        match f {
            Family::Qwen3Moe => Self::Q3(Qwen3Moe::load(set).expect("cpu qwen3moe")),
            Family::Qwen2Moe => Self::Q2(Qwen2Moe::load(set).expect("cpu qwen2moe")),
            Family::Mixtral => Self::Mx(Mixtral::load(set).expect("cpu mixtral")),
        }
    }

    fn new_state(&self) -> SeqState {
        match self {
            Self::Q3(m) => m.new_state(),
            Self::Q2(m) => m.new_state(),
            Self::Mx(m) => m.new_state(),
        }
    }

    fn forward(&self, st: &mut SeqState, token: u32) -> Vec<f32> {
        let r = match self {
            Self::Q3(m) => m.forward(st, token),
            Self::Q2(m) => m.forward(st, token),
            Self::Mx(m) => m.forward(st, token),
        };
        r.expect("cpu forward")
    }
}

/// The greedy token (lowest index on ties, as `strata_engine::sampler`) and the top-two logits.
fn argmax2(x: &[f32]) -> (u32, f32, f32) {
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

/// The S19-R056 bounds of one configuration: the cap on every token, the soft bound, and the soft tokens allowed over the whole corpus.
#[derive(Clone, Copy)]
struct Bounds {
    cap: f64,
    soft: f64,
    max_soft: usize,
}

/// Prompt `p`: `PROMPT_LEN` tokens from a seeded generator, the first one also depends on `p` (the starting token).
fn prompt(seed: u64, p: usize, vocab: usize) -> Vec<u32> {
    let mut rng = Rng::new(seed ^ (p as u64 + 1).wrapping_mul(0x1000_0000_01B3));
    let start = (p * 13 + 5) % vocab;
    let mut out = vec![start as u32];
    while out.len() < PROMPT_LEN {
        out.push((rng.next_u64() % vocab as u64) as u32);
    }
    out
}

/// Runs the corpus on one engine: `PROMPTS` prompts of `STEPS` steps, `reset()` between prompts, the CPU's greedy token
/// fed after the prompt (teacher forced). Asserts the cap and the corpus-wide soft count on every step, and the argmax rule
/// (a disagreement is allowed only inside the flip bound); returns the counts for the report.
fn corpus(
    label: &str,
    gpu_eng: &mut GpuEngine,
    bytes: &[u8],
    family: Family,
    b: Bounds,
    seed: u64,
) {
    let set = GgufSet::from_bytes(bytes.to_vec()).expect("fixture gguf");
    let cpu = Cpu::load(&set, family);
    let vocab = gpu_eng.vocab();
    let (mut tokens, mut agree, mut flips, mut soft) = (0usize, 0usize, 0usize, 0usize);
    let mut max_rel = 0f64;
    let mut max_flip_margin = 0f32;
    for p in 0..PROMPTS {
        if p > 0 {
            gpu_eng.reset();
        }
        let ids = prompt(seed, p, vocab);
        let mut st = cpu.new_state();
        let mut soft_rel: Vec<String> = Vec::new();
        let mut tok = ids[0];
        for step in 0..STEPS {
            let want = cpu.forward(&mut st, tok);
            let (dev_tok, got) = gpu_eng.step_logits(tok).expect("device step");
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{label} prompt {p} step {step}: non-finite device logits"
            );
            let rel = rel_err(&got, &want);
            max_rel = max_rel.max(rel);
            assert!(
                rel <= b.cap,
                "{label} prompt {p} step {step}: logit relative error {rel:.3e} over the cap {:.1e}",
                b.cap
            );
            if rel > b.soft {
                soft_rel.push(format!("step {step}: {rel:.3e}"));
                soft += 1;
            }
            let (cpu_tok, top, second) = argmax2(&want);
            let margin = top - second;
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            if dev_tok == cpu_tok {
                agree += 1;
            } else {
                let flip_bound = 2.0 * rel as f32 * scale;
                assert!(
                    margin <= flip_bound,
                    "{label} prompt {p} step {step}: device argmax {dev_tok} vs CPU {cpu_tok}, CPU margin {margin:.3e} is outside the flip bound {flip_bound:.3e}"
                );
                flips += 1;
                max_flip_margin = max_flip_margin.max(margin);
            }
            tokens += 1;
            tok = if step + 1 < PROMPT_LEN {
                ids[step + 1]
            } else {
                cpu_tok
            };
        }
    }
    assert_eq!(tokens, PROMPTS * STEPS);
    assert_eq!(agree + flips, tokens);
    println!(
        "{label}: {PROMPTS} prompts x {STEPS} steps = {tokens} tokens, {agree} agree, {flips} disagreements (all inside the flip bound; largest CPU margin {max_flip_margin:.2e}), {soft} above soft {:.0e}, worst logit rel err {max_rel:.3e} (cap {:.0e})",
        b.soft, b.cap
    );
    // reported first, so the counts of every prompt are printed even when a prompt is over its soft allowance
    assert!(
        soft <= b.max_soft,
        "{label}: {soft} steps over the soft bound {:.1e} (at most {} allowed in total)",
        b.soft,
        b.max_soft
    );
}

/// Writes the synthetic bytes to a temp file, opens one `GpuEngine` on it, and runs the corpus.
fn run_config(test: &str, cfg: &Cfg, b: Bounds, label: &str) {
    let Some(_gpu) = gpu_or_skip(test) else {
        return;
    };
    let bytes = fixture::write(cfg);
    let path = std::env::temp_dir().join(format!(
        "strata-g4-corpus-{}-{}.gguf",
        std::process::id(),
        cfg.seed
    ));
    std::fs::write(&path, &bytes).expect("write fixture");
    let mut eng = GpuEngine::new(
        &path,
        EngineOptions {
            budget: u64::MAX,
            kv_capacity: STEPS,
        },
    )
    .expect("engine");
    let _ = std::fs::remove_file(&path);
    corpus(label, &mut eng, &bytes, cfg.family, b, cfg.seed);
}

// covers S19-R059
#[test]
fn corpus_qwen3moe_matches_the_cpu_engine() {
    let f32_cfg = Cfg::base(Family::Qwen3Moe, 0x4C_0101);
    run_config(
        "corpus_qwen3moe_matches_the_cpu_engine",
        &f32_cfg,
        Bounds {
            cap: 1e-3,
            soft: 1e-3,
            max_soft: 0,
        },
        "corpus qwen3moe F32",
    );
    let q_cfg = Cfg {
        weight: GgmlType::Q8_0,
        embed: GgmlType::Q8_0,
        norm: GgmlType::F16,
        router: GgmlType::F16,
        ..Cfg::base(Family::Qwen3Moe, 0x4C_0102)
    };
    run_config(
        "corpus_qwen3moe_matches_the_cpu_engine",
        &q_cfg,
        Bounds {
            cap: 5e-2,
            soft: 2e-2,
            max_soft: 6,
        },
        "corpus qwen3moe Q8_0",
    );
}

// covers S19-R059
#[test]
fn corpus_qwen2moe_matches_the_cpu_engine() {
    let f32_cfg = Cfg::base(Family::Qwen2Moe, 0x4C_0201);
    run_config(
        "corpus_qwen2moe_matches_the_cpu_engine",
        &f32_cfg,
        Bounds {
            cap: 1e-3,
            soft: 1e-3,
            max_soft: 0,
        },
        "corpus qwen2moe F32",
    );
    let q_cfg = Cfg {
        weight: GgmlType::Iq2S,
        embed: GgmlType::F16,
        norm: GgmlType::Bf16,
        ..Cfg::base(Family::Qwen2Moe, 0x4C_0202)
    };
    run_config(
        "corpus_qwen2moe_matches_the_cpu_engine",
        &q_cfg,
        Bounds {
            cap: 5e-2,
            soft: 2e-2,
            max_soft: 6,
        },
        "corpus qwen2moe IQ2_S",
    );
}

// covers S19-R059
#[test]
fn corpus_mixtral_matches_the_cpu_engine() {
    let f32_cfg = Cfg {
        tied: true,
        biases: true,
        norm: GgmlType::Bf16,
        router: GgmlType::F16,
        ..Cfg::base(Family::Mixtral, 0x4C_0301)
    };
    run_config(
        "corpus_mixtral_matches_the_cpu_engine",
        &f32_cfg,
        Bounds {
            cap: 2e-3,
            soft: 1e-3,
            max_soft: 0,
        },
        "corpus mixtral tied F32",
    );
    let q_cfg = Cfg {
        tied: true,
        biases: true,
        weight: GgmlType::Q4K,
        embed: GgmlType::Q8_0,
        ..Cfg::base(Family::Mixtral, 0x4C_0302)
    };
    run_config(
        "corpus_mixtral_matches_the_cpu_engine",
        &q_cfg,
        Bounds {
            cap: 5e-2,
            soft: 2e-2,
            max_soft: 6,
        },
        "corpus mixtral tied Q4_K with Q8_0 head",
    );
}
