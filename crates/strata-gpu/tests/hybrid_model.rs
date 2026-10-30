//! G3c step 2 tests (spec S19-R060..R066): the hybrid engine, a device prefix of `K` layers and the CPU engine for the rest,
//! on synthetic GGUF files (S19-R058). Teacher forced against the CPU engine with the S19-R059 corpus shape and bounds.
//! The planner tests need no adapter; every other test skips with no adapter or with `STRATA_TEST_GPU=0`.
mod common;

use common::fixture::{self, Cfg, Family};
use common::{Rng, gpu_or_skip, rel_err};
use strata_engine::mixtral::Mixtral;
use strata_engine::model::SeqState;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::{
    Embedding, EngineError, EngineOptions, Gpu, GpuError, HybridEngine, Ops, Spec, Split, Stack,
    load_on,
};

const PROMPTS: usize = 6;
const STEPS: usize = 16;
/// Tokens of each prompt fed from the prompt; the rest are the CPU's greedy tokens (as `gpu_corpus.rs`).
const PROMPT_LEN: usize = 4;

/// The CPU engine of a family, borrowing the file's bytes.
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

/// The S19-R056 / R059 bounds of one configuration (the same numbers as `gpu_corpus.rs`; not loosened here).
#[derive(Clone, Copy)]
struct Bounds {
    cap: f64,
    soft: f64,
    max_soft: usize,
}

/// Prompt `p` (as `gpu_corpus.rs`): `PROMPT_LEN` tokens from a seeded generator.
fn prompt(seed: u64, p: usize, vocab: usize) -> Vec<u32> {
    let mut rng = Rng::new(seed ^ (p as u64 + 1).wrapping_mul(0x1000_0000_01B3));
    let start = (p * 13 + 5) % vocab;
    let mut out = vec![start as u32];
    while out.len() < PROMPT_LEN {
        out.push((rng.next_u64() % vocab as u64) as u32);
    }
    out
}

/// The six S19-R059 corpus configurations of the three families (the seeds and bounds of `gpu_corpus.rs`).
fn corpus_configs() -> Vec<(Family, &'static str, Cfg, Bounds)> {
    let f32_b = Bounds {
        cap: 1e-3,
        soft: 1e-3,
        max_soft: 0,
    };
    let q_b = Bounds {
        cap: 5e-2,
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

/// Runs the corpus on a hybrid engine: `PROMPTS` prompts of `STEPS` steps, `reset()` between prompts, the CPU's greedy
/// token fed after the prompt (teacher forced). Asserts the cap on every step, the soft count over the corpus, and the
/// argmax rule (a disagreement is allowed only inside the flip bound).
#[allow(clippy::too_many_arguments)]
fn corpus(
    label: &str,
    gpu: &Gpu,
    eng: &mut HybridEngine,
    set: &GgufSet,
    family: Family,
    b: Bounds,
    seed: u64,
) {
    let cpu = Cpu::load(set, family);
    let vocab = eng.vocab();
    let (mut tokens, mut agree, mut flips, mut soft) = (0usize, 0usize, 0usize, 0usize);
    let mut max_rel = 0f64;
    let mut max_flip_margin = 0f32;
    for p in 0..PROMPTS {
        if p > 0 {
            eng.reset();
        }
        let ids = prompt(seed, p, vocab);
        let mut st = cpu.new_state();
        let mut tok = ids[0];
        for step in 0..STEPS {
            let want = cpu.forward(&mut st, tok);
            let (dev_tok, got) = eng.step_logits(gpu, tok).expect("hybrid step");
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{label} prompt {p} step {step}: non-finite logits"
            );
            let rel = rel_err(&got, &want);
            max_rel = max_rel.max(rel);
            assert!(
                rel <= b.cap,
                "{label} prompt {p} step {step}: logit relative error {rel:.3e} over the cap {:.1e}",
                b.cap
            );
            if rel > b.soft {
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
                    "{label} prompt {p} step {step}: hybrid argmax {dev_tok} vs CPU {cpu_tok}, CPU margin {margin:.3e} is outside the flip bound {flip_bound:.3e}"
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
    assert!(
        soft <= b.max_soft,
        "{label}: {soft} steps over the soft bound {:.1e} (at most {} allowed in total)",
        b.soft,
        b.max_soft
    );
}

/// Opens one hybrid engine on the bytes of `cfg` with `split` and runs the corpus on it.
fn run_corpus(test: &str, cfg: &Cfg, split: Split, k_want: usize, b: Bounds, label: &str) {
    let Some(gpu) = gpu_or_skip(test) else {
        return;
    };
    let bytes = fixture::write(cfg);
    let set = GgufSet::from_bytes(bytes).expect("fixture gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: STEPS,
    };
    let mut eng = HybridEngine::load(&gpu, &set, opts, split).expect("hybrid load");
    assert_eq!(eng.split_k(), k_want, "{label}: device layers");
    corpus(label, &gpu, &mut eng, &set, cfg.family, b, cfg.seed);
}

// covers S19-R060
// covers S19-R061
// covers S19-R062
// covers S19-R064
// covers S19-R066
#[test]
fn hybrid_k1_corpus_matches_the_cpu_engine_at_two_layers() {
    // the calibrated corpus shape (two layers, the S19-R059 seeds): K = 1 is K = N - 1 here
    for (_family, label, cfg, b) in corpus_configs() {
        run_corpus(
            "hybrid_k1_corpus_matches_the_cpu_engine_at_two_layers",
            &cfg,
            Split::Layers(1),
            1,
            b,
            &format!("hybrid K=1 of 2, {label}"),
        );
    }
}

// covers S19-R060
// covers S19-R062
// covers S19-R064
// covers S19-R066
#[test]
fn hybrid_splits_of_three_layers_match_the_cpu_engine() {
    // three layers (not in the calibrated set): K = 1 and K = N - 1 = 2, the same seeds and bounds, so any excess is
    // reported as it is (S19-R066 b)
    for (_family, label, cfg, b) in corpus_configs() {
        let cfg3 = Cfg { n_layer: 3, ..cfg };
        for k in [1usize, 2] {
            run_corpus(
                "hybrid_splits_of_three_layers_match_the_cpu_engine",
                &cfg3,
                Split::Layers(k),
                k,
                b,
                &format!("hybrid K={k} of 3, {label}"),
            );
        }
    }
}

/// `K = 0` is the CPU engine alone (S19-R060 D2): the hybrid logits equal `forward`, bit for bit, and no device buffer
/// exists.
// covers S19-R060
// covers S19-R066
#[test]
fn k_zero_is_the_cpu_engine_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("k_zero_is_the_cpu_engine_bit_for_bit") else {
        return;
    };
    for family in [Family::Qwen3Moe, Family::Qwen2Moe, Family::Mixtral] {
        let cfg = Cfg {
            n_layer: 3,
            ..Cfg::base(family, 0x3C_0001)
        };
        let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
        let opts = EngineOptions {
            budget: u64::MAX,
            kv_capacity: 12,
        };
        let mut eng = HybridEngine::load(&gpu, &set, opts, Split::Layers(0)).expect("k = 0");
        assert_eq!(eng.split_k(), 0);
        assert_eq!(eng.device_plan().total(), 0, "K = 0 holds no device bytes");
        let cpu = Cpu::load(&set, family);
        let mut st = cpu.new_state();
        let mut tok = 1u32;
        for t in 0..12 {
            let want = cpu.forward(&mut st, tok);
            let (next, got) = eng.step_logits(&gpu, tok).expect("hybrid k = 0");
            let (cpu_next, _, _) = argmax2(&want);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{family:?} token {t}: K = 0 logits differ from the CPU engine"
            );
            assert_eq!(next, cpu_next);
            tok = next;
        }
    }
}

/// `K = N` is the G3b device path (S19-R060): the hybrid's logits and token equal `load_on`'s stack, bit for bit.
// covers S19-R060
// covers S19-R066
#[test]
fn k_n_is_the_device_path_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("k_n_is_the_device_path_bit_for_bit") else {
        return;
    };
    for family in [Family::Qwen3Moe, Family::Qwen2Moe, Family::Mixtral] {
        let cfg = Cfg {
            n_layer: 3,
            ..Cfg::base(family, 0x3C_0002)
        };
        let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
        let opts = EngineOptions {
            budget: u64::MAX,
            kv_capacity: 12,
        };
        let mut eng = HybridEngine::load(&gpu, &set, opts, Split::Layers(3)).expect("k = n");
        let mut stack = load_on(&gpu, &set, opts).expect("device").stack;
        let mut tok = 2u32;
        for t in 0..12 {
            let out = stack.forward_token(&gpu, tok).expect("device token");
            let want = stack.logits_host(&gpu).expect("device logits");
            let (next, got) = eng.step_logits(&gpu, tok).expect("hybrid k = n");
            assert_eq!(next, out.token, "{family:?} token {t}: greedy token");
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{family:?} token {t}: K = N logits differ from the device path"
            );
            tok = next;
        }
    }
}

/// S19-R063 planner, device free: `plan_prefix(N)` is `plan()`; `Auto` picks the largest `K` whose plan fits, checked
/// against a brute-force scan (no monotonicity is assumed); a budget below every non-empty plan gives 0.
// covers S19-R063
// covers S19-R066
#[test]
fn planner_chooses_the_largest_fitting_prefix() {
    for family in [Family::Qwen3Moe, Family::Qwen2Moe, Family::Mixtral] {
        let cfg = Cfg {
            n_layer: 3,
            ..Cfg::base(family, 0x3C_0003)
        };
        let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
        let spec = Spec::from_set(&set).expect("spec");
        let n = spec.layers.len();
        let kv = 12;
        assert_eq!(
            spec.plan_prefix(kv, n),
            spec.plan(kv),
            "{family:?}: plan_prefix(N) = plan()"
        );
        assert_eq!(
            spec.plan_prefix(kv, 0).total(),
            0,
            "{family:?}: plan_prefix(0)"
        );
        let totals: Vec<u64> = (0..=n).map(|k| spec.plan_prefix(kv, k).total()).collect();
        let brute =
            |budget: u64| -> usize { (0..=n).rev().find(|&k| totals[k] <= budget).unwrap_or(0) };
        for (k, &total) in totals.iter().enumerate().skip(1) {
            for budget in [total, total - 1] {
                assert_eq!(
                    spec.largest_prefix(kv, budget),
                    brute(budget),
                    "{family:?}: budget {budget} (plan of {k} layers)"
                );
            }
        }
        assert_eq!(
            spec.largest_prefix(kv, totals[1] - 1),
            0,
            "{family:?}: below one layer"
        );
        assert_eq!(spec.largest_prefix(kv, u64::MAX), n);
    }
}

/// S19-R053, S19-R060: a refused load creates no device buffer; `Refuse` (the default) keeps `WouldExceedBudget`;
/// `Layers(k)` past `N` is `SplitOutOfRange`.
// covers S19-R053
// covers S19-R063
// covers S19-R066
#[test]
fn refusals_are_typed_and_create_nothing() {
    let Some(gpu) = gpu_or_skip("refusals_are_typed_and_create_nothing") else {
        return;
    };
    let cfg = Cfg {
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_0004)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let kv = 12;
    let spec = Spec::from_set(&set).expect("spec");
    let total = spec.plan(kv).total();
    let one = spec.plan_prefix(kv, 1).total();
    let before = gpu.created_bytes();
    match HybridEngine::load(
        &gpu,
        &set,
        EngineOptions {
            budget: one,
            kv_capacity: kv,
        },
        Split::Refuse,
    ) {
        Err(EngineError::WouldExceedBudget { need, budget }) => {
            assert_eq!(need, total);
            assert_eq!(budget, one);
        }
        other => panic!("want WouldExceedBudget under Refuse, got {:?}", other.err()),
    }
    assert_eq!(
        gpu.created_bytes(),
        before,
        "a refused load creates no buffer"
    );
    match HybridEngine::load(
        &gpu,
        &set,
        EngineOptions {
            budget: u64::MAX,
            kv_capacity: kv,
        },
        Split::Layers(4),
    ) {
        Err(EngineError::SplitOutOfRange { k: 4, layers: 3 }) => {}
        other => panic!(
            "want SplitOutOfRange {{ k: 4, layers: 3 }}, got {:?}",
            other.err()
        ),
    }
    assert_eq!(
        gpu.created_bytes(),
        before,
        "a refused split creates no buffer"
    );
}

/// S19-R063 D4 and S19-R060: over the whole model's budget, `Refuse` is `WouldExceedBudget` (the default, unchanged),
/// and `Auto` runs the largest prefix that fits as a hybrid, which then matches the CPU engine (F32 bounds).
// covers S19-R060
// covers S19-R063
// covers S19-R066
#[test]
fn over_budget_runs_hybrid_under_auto() {
    let Some(gpu) = gpu_or_skip("over_budget_runs_hybrid_under_auto") else {
        return;
    };
    let cfg = Cfg {
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_0005)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let kv = 32;
    let spec = Spec::from_set(&set).expect("spec");
    // a budget that holds two layers and the fixed part, but not the whole model
    let budget = spec.plan_prefix(kv, 2).total();
    assert!(budget < spec.plan(kv).total());
    let opts = EngineOptions {
        budget,
        kv_capacity: kv,
    };
    assert!(matches!(
        HybridEngine::load(&gpu, &set, opts, Split::Refuse),
        Err(EngineError::WouldExceedBudget { .. })
    ));
    let mut eng = HybridEngine::load(&gpu, &set, opts, Split::Auto).expect("auto hybrid");
    assert_eq!(eng.split_k(), spec.largest_prefix(kv, budget));
    assert_eq!(eng.split_k(), 2, "two layers fit");
    assert!(eng.device_plan().total() <= budget);
    let cpu = Cpu::load(&set, Family::Qwen3Moe);
    let mut st = cpu.new_state();
    let mut tok = 3u32;
    let mut worst = 0f64;
    for t in 0..24 {
        let want = cpu.forward(&mut st, tok);
        let (next, got) = eng.step_logits(&gpu, tok).expect("auto step");
        let rel = rel_err(&got, &want);
        worst = worst.max(rel);
        assert!(rel <= 1e-3, "token {t}: logit rel err {rel:.3e} over 1e-3");
        tok = argmax2(&want).0;
        assert_eq!(next, tok, "token {t}: greedy token (F32, no flip expected)");
    }
    println!("over-budget hybrid K=2 of 3: 24 tokens, worst logit rel err {worst:.3e}");
}

/// S19-R064: `reset()` reproduces the hybrid stream bit for bit, and a full cache refuses the token before any write.
// covers S19-R064
// covers S19-R066
#[test]
fn hybrid_reset_reproduces_and_context_is_typed() {
    let Some(gpu) = gpu_or_skip("hybrid_reset_reproduces_and_context_is_typed") else {
        return;
    };
    let cfg = Cfg {
        n_layer: 3,
        weight: GgmlType::Q8_0,
        embed: GgmlType::Q8_0,
        ..Cfg::base(Family::Mixtral, 0x3C_0006)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: 8,
    };
    let mut eng = HybridEngine::load(&gpu, &set, opts, Split::Layers(1)).expect("hybrid");
    let run = |eng: &mut HybridEngine| -> Vec<(u32, Vec<u32>)> {
        let mut tok = 2u32;
        (0..8)
            .map(|_| {
                let (next, logits) = eng.step_logits(&gpu, tok).expect("step");
                tok = next;
                (next, logits.iter().map(|v| v.to_bits()).collect())
            })
            .collect()
    };
    let first = run(&mut eng);
    assert!(matches!(
        eng.step_logits(&gpu, 3),
        Err(EngineError::ContextFull { pos: 8, max: 8 })
    ));
    assert_eq!(eng.positions(), 8, "a refused token does not advance");
    eng.reset();
    assert_eq!(eng.positions(), 0);
    let second = run(&mut eng);
    assert_eq!(
        first, second,
        "a reset run must reproduce the first run exactly"
    );
}

/// S19-R063 against the device: the bytes the counter grows by at each split, less the plan, is the `Ops` tables of one
/// load (about 30 KB) plus a few hundred bytes per device layer (small per-dispatch buffers that the plan does not count;
/// measured 336 and 384 bytes on these files, the second including the head). Each step of `K` must add at most 1 KiB
/// of overhead, and the total must stay within the tolerance of the whole-model check in `gpu_model.rs`. `K = 0` creates
/// nothing. This checks `plan_prefix` against allocation, not against its own arithmetic.
// covers S19-R063
// covers S19-R066
#[test]
fn created_bytes_match_the_prefix_plan_per_split() {
    let Some(gpu) = gpu_or_skip("created_bytes_match_the_prefix_plan_per_split") else {
        return;
    };
    for family in [Family::Qwen3Moe, Family::Qwen2Moe, Family::Mixtral] {
        let cfg = Cfg {
            n_layer: 3,
            ..Cfg::base(family, 0x3C_0007)
        };
        let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
        let kv = 12;
        let spec = Spec::from_set(&set).expect("spec");
        let mut overheads = Vec::new();
        for k in 0..=3usize {
            let plan = spec.plan_prefix(kv, k).total();
            let opts = EngineOptions {
                budget: u64::MAX,
                kv_capacity: kv,
            };
            let before = gpu.created_bytes();
            let eng = HybridEngine::load(&gpu, &set, opts, Split::Layers(k)).expect("load");
            let grown = gpu.created_bytes() - before;
            drop(eng);
            if k == 0 {
                assert_eq!(grown, 0, "{family:?}: K = 0 creates no device buffer");
                continue;
            }
            assert!(
                grown >= plan,
                "{family:?} K={k}: the counter grew by {grown}, less than the plan {plan}"
            );
            let over = grown - plan;
            assert!(
                over <= plan / 100 + 64 * 1024,
                "{family:?} K={k}: the counter grew by {grown}, more than 1% over the plan {plan}"
            );
            println!("{family:?} K={k}: plan {plan}, created {grown}, overhead {over}");
            overheads.push(over);
        }
        // each device layer (and the head at K = N) adds a few hundred bytes the plan does not count
        let steps: Vec<i64> = overheads
            .windows(2)
            .map(|w| w[1] as i64 - w[0] as i64)
            .collect();
        assert!(
            steps.iter().all(|&d| (0..=1024).contains(&d)),
            "{family:?}: the overhead steps {steps:?} across K are not a few hundred bytes each"
        );
    }
}

/// S19-R062: the prefix and head paths refuse each other's call with `Unsupported`, and a prefix stack with no layers is
/// a typed `Shape` error that creates nothing.
// covers S19-R062
// covers S19-R066
#[test]
fn prefix_misuse_is_typed() {
    let Some(gpu) = gpu_or_skip("prefix_misuse_is_typed") else {
        return;
    };
    let cfg = Cfg {
        n_layer: 2,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_0008)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: 4,
    };
    let mut full = load_on(&gpu, &set, opts).expect("device").stack;
    assert!(
        matches!(full.forward_prefix(&gpu, 1), Err(GpuError::Unsupported(_))),
        "forward_prefix on a stack with a head"
    );
    let spec = Spec::from_set(&set).expect("spec");
    let embed = Embedding {
        kind: spec.embed.kind,
        table: spec.embed.table,
        vocab: spec.n_vocab,
        tied: spec.embed.tied,
    };
    let ops = Ops::new(&gpu);
    let before = gpu.created_bytes();
    assert!(
        matches!(
            Stack::new_prefix_with_embedding(&ops, &[], &embed, false),
            Err(GpuError::Shape(_))
        ),
        "a prefix stack with no layers"
    );
    assert_eq!(
        gpu.created_bytes(),
        before,
        "a refused prefix creates no buffer"
    );
}
