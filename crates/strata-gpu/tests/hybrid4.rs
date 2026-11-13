//! G6f-3 tests (spec S19-R094): the qwen4exp hybrid engine, the first `K` layers on the device (`Layer4`) and the rest on
//! the CPU through the engine's split API, on the synthetic qwen4exp files of `common/qwen4.rs` (S19-R093, S19-R058). The
//! comparisons are teacher forced against the CPU engine (`Qwen4Exp::forward`) over 12 tokens. Every test with a device
//! skips with no adapter or with `STRATA_TEST_GPU=0`; the planner and the refusals of `Split` need no adapter.
mod common;
#[path = "common/shared.rs"]
mod shared;

use common::hybrid::{argmax2, cpu_attn_split};
use common::qwen4::{Cfg4, Kinds4, set_of};
use common::{gpu_or_skip, rel_err};
use shared::{Fake, KV_STREAM, LOGIT_BOUND, RESERVE, START, TOKENS, bits, opts};
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgmlType;
use strata_gpu::{EngineError, EngineOptions, GpuError, Hybrid4Engine, Ops, Plan4, Split};

/// The CPU's own floor for the PLE/BF16 shape (3.2e-2, `the_cpu_noise_floor_is_reported` config D): since the CPU now
/// uses llama.cpp's polynomial softmax/SiLU (S17c-U12) while the device keeps WGSL's `exp`, the device-vs-CPU bound for
/// this shape is the CPU's sensitivity, not the tightest configuration's floor.
const LOGIT_BOUND_PLE: f64 = 3.5e-2;
/// Three configurations of the qwen4exp fixture: the BF16 hyper-connections with the first kinds, the F16 ones with the
/// second kinds, and the first kinds with the per-layer-embedding block on layer 0 (the host runs it inside `embed`).
fn configs() -> Vec<(&'static str, Cfg4)> {
    vec![
        ("A bf16", Cfg4::base(7, Kinds4::a(), GgmlType::Bf16)),
        ("B f16", Cfg4::base(11, Kinds4::b(), GgmlType::F16)),
        (
            "C bf16 + PLE",
            Cfg4 {
                ple_layer: Some(0),
                ..Cfg4::base(13, Kinds4::a(), GgmlType::Bf16)
            },
        ),
        // the block on layer 1 (S19-R097): the device runs it on layers 1.., so K = 1 leaves it to the CPU tail and K >= 2
        // puts it on the device; layer 3 is the attention layer of this pattern
        (
            "D bf16 + PLE on layer 1",
            Cfg4 {
                ple_layer: Some(1),
                interval: 4,
                ple_type: GgmlType::Bf16,
                ..Cfg4::base(17, Kinds4::a(), GgmlType::Bf16)
            },
        ),
    ]
}

/// Teacher-forced run of `eng` against the CPU engine over `TOKENS` tokens: the CPU's greedy token is fed next. Every
/// step's logits are within `bound` (relative) of the CPU's, and a different greedy token is allowed only where the CPU's
/// margin is inside the flip bound (`2 * rel * scale`, as the corpus tests). Returns the worst relative error, the number
/// of agreeing and flipped tokens, and the worst flip margin.
struct Stats {
    max_rel: f64,
    agree: usize,
    flips: usize,
    max_margin: f32,
}

fn teacher_forced(
    label: &str,
    eng: &mut Hybrid4Engine<'_>,
    cpu: &Qwen4Exp<'_>,
    start: u32,
    bound: f64,
    steps: usize,
) -> Stats {
    let mut st = cpu.new_state();
    let mut tok = start;
    let mut s = Stats {
        max_rel: 0.0,
        agree: 0,
        flips: 0,
        max_margin: 0.0,
    };
    for step in 0..steps {
        let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
        let (dev_tok, got) = eng
            .step_logits(tok)
            .unwrap_or_else(|e| panic!("{label} step {step}: {e}"));
        assert!(
            got.iter().all(|v| v.is_finite()),
            "{label} step {step}: non-finite logits"
        );
        let rel = rel_err(&got, &want);
        s.max_rel = s.max_rel.max(rel);
        assert!(
            rel <= bound,
            "{label} step {step}: logit relative error {rel:.3e} over the bound {bound:.1e}"
        );
        let (cpu_tok, top, second) = argmax2(&want);
        if dev_tok == cpu_tok {
            s.agree += 1;
        } else {
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let margin = top - second;
            let flip_bound = 2.0 * rel as f32 * scale;
            assert!(
                margin <= flip_bound,
                "{label} step {step}: hybrid argmax {dev_tok} vs CPU {cpu_tok}, CPU margin {margin:.3e} is outside the flip bound {flip_bound:.3e}"
            );
            s.flips += 1;
            s.max_margin = s.max_margin.max(margin);
        }
        tok = cpu_tok;
    }
    s
}

// covers S19-R094
#[test]
fn k_zero_is_the_cpu_engine_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("k_zero_is_the_cpu_engine_bit_for_bit") else {
        return;
    };
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        let mut eng = Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(0)).expect("k=0");
        assert_eq!(eng.split_k(), 0, "{label}");
        assert_eq!(
            eng.device_plan().total(),
            0,
            "{label}: K = 0 holds no device bytes"
        );
        assert!(eng.device_lost().is_none());
        let cpu = Qwen4Exp::load(&set).expect("cpu");
        let mut st = cpu.new_state();
        let mut tok = START;
        for t in 0..TOKENS {
            let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
            let (next, got) = eng.step_logits(tok).expect("k=0 step");
            assert_eq!(
                bits(&got),
                bits(&want),
                "{label} token {t}: K = 0 logits differ"
            );
            assert_eq!(next, argmax2(&want).0, "{label} token {t}: greedy token");
            tok = next;
        }
    }
}

// covers S19-R094
#[test]
fn every_split_matches_the_cpu_engine_over_twelve_tokens() {
    let Some(gpu) = gpu_or_skip("every_split_matches_the_cpu_engine_over_twelve_tokens") else {
        return;
    };
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        let cpu = Qwen4Exp::load(&set).expect("cpu");
        let n = cfg.n_layer;
        for k in 0..=n {
            // a separate engine for each K (varying K is not a run-time change)
            let mut eng = Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k))
                .unwrap_or_else(|e| panic!("{label} K={k}: load: {e}"));
            assert_eq!(eng.split_k(), k, "{label}: device layers");
            let s = teacher_forced(
                &format!("{label} K={k}"),
                &mut eng,
                &cpu,
                START,
                LOGIT_BOUND,
                TOKENS,
            );
            println!(
                "hybrid4 {label} K={k} of {n}: {TOKENS} tokens, {} agree, {} flips, worst logit rel err {:.3e} (bound {LOGIT_BOUND:.0e})",
                s.agree, s.flips, s.max_rel
            );
        }
    }
}

// covers S19-R094
#[test]
fn reset_reuses_the_engine_and_zeroes_the_device_state() {
    let Some(gpu) = gpu_or_skip("reset_reuses_the_engine_and_zeroes_the_device_state") else {
        return;
    };
    let cfg = Cfg4 {
        ple_layer: Some(0),
        ..Cfg4::base(13, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu");
    for k in [2usize, 4] {
        let mut eng =
            Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
        let first = teacher_forced(
            &format!("reset K={k} first"),
            &mut eng,
            &cpu,
            START,
            LOGIT_BOUND_PLE,
            TOKENS,
        );
        assert_eq!(eng.positions(), TOKENS);
        eng.reset();
        assert_eq!(eng.positions(), 0, "K={k}: reset goes back to position 0");
        assert!(eng.history().is_empty(), "K={k}: the history is cleared");
        // the second sequence starts from another token: a leaked conv history or recurrent state would show
        let second = teacher_forced(
            &format!("reset K={k} second"),
            &mut eng,
            &cpu,
            7,
            LOGIT_BOUND_PLE,
            TOKENS,
        );
        println!(
            "hybrid4 reset K={k}: first sequence worst rel err {:.3e}, after reset {:.3e}",
            first.max_rel, second.max_rel
        );
    }
}

// covers S19-R112
// covers S19-R113
#[test]
fn a_sparse_file_runs_past_the_dense_limit_on_the_device() {
    let Some(gpu) = gpu_or_skip("a_sparse_file_runs_past_the_dense_limit_on_the_device") else {
        return;
    };
    // a ratio of 4 with a budget of 8 blocks: the dense range is 11 cells, the runs feed 16
    let cfg = Cfg4 {
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 8,
        ..Cfg4::base(0x5D_1201, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu");
    assert_eq!(
        cpu.hp.dense_limit,
        usize::MAX,
        "every sparse layer carries its indexer: the engine has no dense range"
    );
    let kv = 16;
    for k in [1usize, 2, 4] {
        let mut eng = Hybrid4Engine::load(&gpu, &set, opts(kv), Split::Layers(k)).expect("load");
        let s = teacher_forced(
            &format!("sparse K={k}"),
            &mut eng,
            &cpu,
            START,
            LOGIT_BOUND,
            kv,
        );
        println!(
            "sparse qwen4exp K={k} of 4, {kv} tokens (sparse from cell 12): {} agree, {} flips, worst logit rel err {:.3e} (bound {LOGIT_BOUND:.0e})",
            s.agree, s.flips, s.max_rel
        );
    }
}

// covers S19-R094
#[test]
fn refusals_come_before_any_device_buffer() {
    let Some(gpu) = gpu_or_skip("refusals_come_before_any_device_buffer") else {
        return;
    };
    let cfg = Cfg4::base(7, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let plan = |k: usize| {
        Hybrid4Engine::plan_prefix(&set, TOKENS, k)
            .expect("plan")
            .total()
    };

    // the budget: one byte short of the K = 2 plan, and of the whole model under Refuse
    let before = gpu.created_bytes();
    let tight = EngineOptions {
        budget: plan(2) - 1,
        kv_capacity: TOKENS,
    };
    match Hybrid4Engine::load(&gpu, &set, tight, Split::Layers(2)) {
        Err(EngineError::WouldExceedBudget { need, budget }) => {
            assert_eq!(need, plan(2));
            assert_eq!(budget, plan(2) - 1);
        }
        other => panic!(
            "K=2 over budget: want WouldExceedBudget, got {:?}",
            other.err()
        ),
    }
    let whole = EngineOptions {
        budget: plan(4) - 1,
        kv_capacity: TOKENS,
    };
    match Hybrid4Engine::load(&gpu, &set, whole, Split::Refuse) {
        Err(EngineError::WouldExceedBudget { need, .. }) => assert_eq!(need, plan(4)),
        other => panic!(
            "Refuse over budget: want WouldExceedBudget, got {:?}",
            other.err()
        ),
    }
    assert_eq!(
        gpu.created_bytes(),
        before,
        "a refused load creates no device buffer (the pipelines are not built either)"
    );

    // a split past the model's layers
    match Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(5)) {
        Err(EngineError::SplitOutOfRange { k: 5, layers: 4 }) => {}
        other => panic!("K=5 of 4: want SplitOutOfRange, got {:?}", other.err()),
    }

    // a context beyond the dense range of the model (the fixture's indexer keeps 64 cells): refused for every K,
    // including K = 0, so the CPU engine never runs past it
    let dense = Qwen4Exp::load(&set).expect("cpu").hp.dense_limit;
    if dense == usize::MAX {
        // the fixture has no compress ratios: it is dense everywhere and has no range to be past
        assert_eq!(dense, usize::MAX);
    } else {
        for k in [0usize, 2] {
            match Hybrid4Engine::load(&gpu, &set, opts(dense + 1), Split::Layers(k)) {
                Err(EngineError::Load(_)) => {}
                other => panic!(
                    "K={k} with {} cells: want a load refusal, got {:?}",
                    dense + 1,
                    other.err()
                ),
            }
        }
    }
    println!(
        "refusals: budget {} / plan K=2 {}, dense range {dense}",
        plan(2) - 1,
        plan(2)
    );
}

// covers S19-R094
#[test]
fn a_device_loss_mid_stream_continues_on_the_cpu() {
    if gpu_or_skip("a_device_loss_mid_stream_continues_on_the_cpu").is_none() {
        return;
    }
    let loss_at = 5usize;
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        let cpu = Qwen4Exp::load(&set).expect("cpu");
        for k in [1usize, 2, 4] {
            // a fresh device for each case: a loss destroys the device handle
            let Some(gpu) = gpu_or_skip("a_device_loss_mid_stream_continues_on_the_cpu") else {
                return;
            };
            let mut eng =
                Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
            let mut st = cpu.new_state();
            let mut tok = START;
            for step in 0..TOKENS {
                if step == loss_at {
                    gpu.destroy();
                }
                let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
                let (next, got) = eng.step_logits(tok).unwrap_or_else(|e| {
                    panic!("{label} K={k} step {step}: the stream must not fail: {e}")
                });
                if step < loss_at {
                    let rel = rel_err(&got, &want);
                    assert!(
                        rel <= LOGIT_BOUND,
                        "{label} K={k} step {step}: rel err {rel:.3e} before the loss"
                    );
                } else {
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{label} K={k} step {step}: after the loss the logits are the CPU engine's, bit for bit"
                    );
                }
                assert_eq!(
                    next,
                    argmax2(&want).0,
                    "{label} K={k} step {step}: greedy token"
                );
                tok = next;
            }
            let loss = eng.device_lost().expect("the loss is recorded");
            assert_eq!(
                eng.split_k(),
                0,
                "{label} K={k}: the engine stays on the CPU"
            );
            assert_eq!(
                loss.at_position(),
                loss_at,
                "{label} K={k}: position of the loss"
            );
            assert_eq!(loss.replayed(), loss_at, "{label} K={k}: tokens replayed");
            assert!(
                loss.reason().contains("Destroyed"),
                "{label} K={k}: reason {:?}",
                loss.reason()
            );
        }
    }
}

// covers S19-R094, S19-R097
#[test]
fn a_device_loss_after_the_ple_history_is_filled_replays_it() {
    // config D (the block on layer 1, device for K >= 2): the loss comes after 8 tokens, when the PLE history's deepest tap
    // (6 tokens back) holds the device's values, so the replay must rebuild a history the CPU then carries.
    let loss_at = 8usize;
    let (label, cfg) = configs()
        .into_iter()
        .find(|(l, _)| l.starts_with('D'))
        .expect("config D");
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu");
    for k in [2usize, 4] {
        let Some(gpu) = gpu_or_skip("a_device_loss_after_the_ple_history_is_filled_replays_it")
        else {
            return;
        };
        let mut eng =
            Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
        let mut st = cpu.new_state();
        let mut tok = START;
        let mut flips = 0usize;
        for step in 0..TOKENS {
            if step == loss_at {
                gpu.destroy();
            }
            let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
            let (next, got) = eng.step_logits(tok).unwrap_or_else(|e| {
                panic!("{label} K={k} step {step}: the stream must not fail: {e}")
            });
            let rel = rel_err(&got, &want);
            let (cpu_tok, top, second) = argmax2(&want);
            if step < loss_at {
                assert!(
                    rel <= LOGIT_BOUND,
                    "{label} K={k} step {step}: rel err {rel:.3e} before the loss"
                );
                if next != cpu_tok {
                    // a near tie of the CPU (its margin inside the rounding floor), as `teacher_forced` allows
                    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                    assert!(
                        top - second <= 2.0 * rel as f32 * scale,
                        "{label} K={k} step {step}: greedy {next} vs CPU {cpu_tok} outside the flip bound"
                    );
                    flips += 1;
                }
            } else {
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "{label} K={k} step {step}: after the loss the logits are the CPU engine's, bit for bit"
                );
                assert_eq!(
                    next, cpu_tok,
                    "{label} K={k} step {step}: greedy token after the loss"
                );
            }
            tok = next;
        }
        let loss = eng.device_lost().expect("the loss is recorded");
        assert_eq!(
            eng.split_k(),
            0,
            "{label} K={k}: the engine stays on the CPU"
        );
        assert_eq!(
            loss.at_position(),
            loss_at,
            "{label} K={k}: the loss position"
        );
        println!(
            "hybrid4 {label} K={k} loss after {loss_at} tokens: {flips} near-tie flip(s) before the loss"
        );
    }
}

// covers S19-R094
#[test]
fn auto_picks_k_from_the_plan_and_retries_on_injected_oom() {
    let Some(gpu) = gpu_or_skip("auto_picks_k_from_the_plan_and_retries_on_injected_oom") else {
        return;
    };
    let cfg = Cfg4::base(7, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu");
    let n = cfg.n_layer;
    let plan = |k: usize| {
        Hybrid4Engine::plan_prefix(&set, TOKENS, k)
            .expect("plan")
            .total()
    };
    // (free memory, expected K): the limit is min(budget, free - reserve), so each row checks one arm of it
    let rows: Vec<(Option<u64>, usize)> = vec![
        (None, n),
        (Some(plan(2) + RESERVE), 2),
        (Some(plan(3) + RESERVE - 1), 2),
        (Some(plan(1) + RESERVE - 1), 0),
        (Some(RESERVE / 2), 0),
    ];
    for (free, want_k) in rows {
        let probe = Fake { free, fail: vec![] };
        let eng = Hybrid4Engine::load_with(&gpu, &set, opts(TOKENS), Split::Auto, &probe, RESERVE)
            .expect("auto load");
        assert_eq!(eng.split_k(), want_k, "free {free:?}: K");
        assert_eq!(eng.placement().free, free, "the free figure is reported");
        assert_eq!(eng.placement().retries, 0);
    }

    // an injected OOM at K = 4 and K = 3 retries down to K = 2, and the stream is the hybrid's
    let probe = Fake {
        free: None,
        fail: vec![4, 3],
    };
    let mut eng = Hybrid4Engine::load_with(&gpu, &set, opts(TOKENS), Split::Auto, &probe, RESERVE)
        .expect("auto survives two injected failures");
    assert_eq!(eng.split_k(), 2, "the first K whose build succeeds");
    assert_eq!(eng.placement().retries, 2);
    let s = teacher_forced("auto retry K=2", &mut eng, &cpu, START, LOGIT_BOUND, TOKENS);
    println!(
        "auto retry: K=2 of 4 after two injected OOMs, worst logit rel err {:.3e}",
        s.max_rel
    );

    // every build refused: the CPU alone, with the retries counted
    let all = Fake {
        free: None,
        fail: vec![1, 2, 3, 4],
    };
    let eng = Hybrid4Engine::load_with(&gpu, &set, opts(TOKENS), Split::Auto, &all, RESERVE)
        .expect("auto");
    assert_eq!(eng.split_k(), 0);
    assert_eq!(eng.placement().retries, 4);
    assert_eq!(eng.device_plan().total(), 0);

    // Refuse and explicit splits do not retry: the out-of-memory error is returned
    let oom = Fake {
        free: None,
        fail: vec![4],
    };
    match Hybrid4Engine::load_with(&gpu, &set, opts(TOKENS), Split::Refuse, &oom, RESERVE) {
        Err(EngineError::Gpu(GpuError::OutOfMemory { .. })) => {}
        other => panic!(
            "Refuse: want the OutOfMemory of the build, got {:?}",
            other.err()
        ),
    }
}

// covers S19-R094
#[test]
fn the_plan_is_at_least_the_device_allocation() {
    let Some(gpu) = gpu_or_skip("the_plan_is_at_least_the_device_allocation") else {
        return;
    };
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        // the pipelines are not part of the plan (they are the same for every K); measure them on their own
        let before = gpu.created_bytes();
        let _ops = Ops::new(&gpu);
        let ops_bytes = gpu.created_bytes() - before;
        drop(_ops);
        for k in 0..=cfg.n_layer {
            let plan: Plan4 = Hybrid4Engine::plan_prefix(&set, TOKENS, k).expect("plan");
            let before = gpu.created_bytes();
            let eng =
                Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
            let made = gpu.created_bytes() - before;
            let built = made.saturating_sub(if k == 0 { 0 } else { ops_bytes });
            println!(
                "plan {label} K={k}: plan {} bytes (weights {}, kv {}, state {}, arena {}, per layer {}), device allocation {built} bytes, margin {}",
                plan.total(),
                plan.weights,
                plan.kv,
                plan.state,
                plan.arena,
                plan.per_layer,
                plan.total() as i128 - built as i128
            );
            assert!(
                built <= plan.total(),
                "{label} K={k}: the device allocation {built} is over the plan {}",
                plan.total()
            );
            drop(eng);
        }
    }
}

// covers S19-R094
/// A sparse layer builds a `QsaDev` besides its attention buffers; the plan must count those too, or `Refuse`/`Layers(k)`
/// approves a plan that does not fit and the build fails with `OutOfMemory` instead of `WouldExceedBudget`.
#[test]
fn a_sparse_plan_is_at_least_the_device_allocation() {
    let Some(gpu) = gpu_or_skip("a_sparse_plan_is_at_least_the_device_allocation") else {
        return;
    };
    let cfg = Cfg4 {
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 8,
        ..Cfg4::base(0x5D_1202, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    // the pipelines are not part of the plan (they are the same for every K); measure them on their own
    let before = gpu.created_bytes();
    let _ops = Ops::new(&gpu);
    let ops_bytes = gpu.created_bytes() - before;
    drop(_ops);
    for k in 1..=cfg.n_layer {
        let plan: Plan4 = Hybrid4Engine::plan_prefix(&set, TOKENS, k).expect("plan");
        let before = gpu.created_bytes();
        let eng = Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
        let built = (gpu.created_bytes() - before).saturating_sub(ops_bytes);
        println!(
            "sparse plan K={k}: plan {} bytes, device allocation {built} bytes, margin {}",
            plan.total(),
            plan.total() as i128 - built as i128
        );
        assert!(
            built <= plan.total(),
            "K={k}: the device allocation {built} is over the plan {}",
            plan.total()
        );
        drop(eng);
    }
}

// covers S19-R094
#[test]
fn the_cpu_tail_holds_no_rows_for_the_device_layers() {
    let Some(gpu) = gpu_or_skip("the_cpu_tail_holds_no_rows_for_the_device_layers") else {
        return;
    };
    let cfg = Cfg4::base(7, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let mut sizes = Vec::new();
    for k in 0..=cfg.n_layer {
        let eng = Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
        sizes.push(eng.tail_bytes());
    }
    println!("CPU tail state bytes for K = 0..=N: {sizes:?}");
    for w in sizes.windows(2) {
        assert!(
            w[1] <= w[0],
            "more device layers, more CPU state: {sizes:?}"
        );
    }
    assert!(
        sizes[4] < sizes[0],
        "the device layers take their state off the CPU: {sizes:?}"
    );
}

/// The CPU engine's own sensitivity to rounding-sized noise (no device): the same teacher-forced stream run twice, once
/// clean and once with each token's embedding stream multiplied by `1 +- NOISE` (alternating values), the state of each
/// chain carried on its own. The worst per-step logit error of the perturbed chain is the noise floor a device split is
/// measured against: a split whose rounding is of this size cannot be closer to the CPU than this (S19-R094).
const NOISE: f32 = 1e-6;

fn cpu_noise_floor(cpu: &Qwen4Exp<'_>) -> Vec<f64> {
    let (mut clean, mut noisy) = (cpu.new_state(), cpu.new_state());
    let mut tok = START;
    let mut per_step = Vec::with_capacity(TOKENS);
    for _ in 0..TOKENS {
        let mut a = cpu.embed(&mut clean, tok, None).expect("embed");
        let want = {
            cpu.forward_layers(&mut clean, &mut a, 0..cpu.hp.n_layer, tok, None)
                .expect("layers");
            cpu.head(&a, None).expect("head")
        };
        cpu.advance(&mut clean, tok);
        let mut b = cpu.embed(&mut noisy, tok, None).expect("embed");
        for (i, v) in b.iter_mut().enumerate() {
            *v *= 1.0 + if i % 2 == 0 { NOISE } else { -NOISE };
        }
        cpu.forward_layers(&mut noisy, &mut b, 0..cpu.hp.n_layer, tok, None)
            .expect("layers");
        let got = cpu.head(&b, None).expect("head");
        cpu.advance(&mut noisy, tok);
        per_step.push(rel_err(&got, &want));
        tok = argmax2(&want).0;
    }
    per_step
}

// covers S19-R094
#[test]
fn the_cpu_noise_floor_is_reported() {
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        let cpu = Qwen4Exp::load(&set).expect("cpu");
        let floor = cpu_noise_floor(&cpu);
        let worst = floor.iter().fold(0f64, |m, v| m.max(*v));
        let steps: Vec<String> = floor.iter().map(|v| format!("{v:.1e}")).collect();
        println!(
            "CPU noise floor {label} (per-token 1e-6 input noise): worst logit rel err {worst:.3e}, per step {steps:?}"
        );
    }
}

// covers S19-R116
/// The residual stream the MTP draft head consumes (`step_logits_residual`): on the CPU path (`K = 0`) it is bit for bit
/// a fresh CPU engine's, and with device layers it is the CPU reference's within the corpus bound; the logits are the
/// same bits `step_logits` returns.
#[test]
fn the_residual_step_returns_the_cpu_stream() {
    let Some(gpu) = gpu_or_skip("the_residual_step_returns_the_cpu_stream") else {
        return;
    };
    let cfg = Cfg4::base(7, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    // the CPU reference: its own residual rows for these tokens
    let cpu = Qwen4Exp::load(&set).expect("cpu");
    let mut st = cpu.new_state();
    let tokens: Vec<u32> = (0..6).map(|i| START + i).collect();
    let (_, want_res) = cpu
        .forward_batch_residuals(&mut st, &tokens)
        .expect("cpu residuals");
    let e = want_res.len() / tokens.len();
    for (k, bound) in [(0usize, 0f64), (1, LOGIT_BOUND), (2, LOGIT_BOUND)] {
        let mut eng = Hybrid4Engine::load(&gpu, &set, opts(16), Split::Layers(k)).expect("load");
        let mut resid = Vec::new();
        let mut logits = Vec::new();
        for &t in &tokens {
            let (_, l, r) = eng.step_logits_residual(t).expect("step");
            logits.extend_from_slice(&l);
            resid.extend_from_slice(&r);
        }
        assert_eq!(resid.len(), want_res.len(), "K={k}: residual width");
        if k == 0 {
            assert_eq!(
                bits(&resid),
                bits(&want_res),
                "K=0: the CPU stream, bit for bit"
            );
        } else {
            let err = rel_err(&resid, &want_res);
            assert!(
                err < bound,
                "K={k}: the residual stream differs from the CPU's, rel err {err:.3e}"
            );
        }
        // the same stream does not change what `step_logits` returns: run a second engine and compare
        let mut plain = Hybrid4Engine::load(&gpu, &set, opts(16), Split::Layers(k)).expect("load");
        let mut plain_logits = Vec::new();
        for &t in &tokens {
            let (_, l) = plain.step_logits(t).expect("plain step");
            plain_logits.extend_from_slice(&l);
        }
        assert_eq!(
            bits(&logits),
            bits(&plain_logits),
            "K={k}: logits unchanged"
        );
        println!("K={k}: residual width {e}, {} tokens", tokens.len());
    }
}

// covers S23-R018
/// `kv_usage` on the device is the CPU engine's attention KV split by layer: after every position of the stream, the
/// device half is the cells of the device layers `0..K` (f32 keys and values, and the indexer keys of a sparse layer) and
/// the host half the cells of layers `K..N`. `K = 0` has no device and `K = N` no host. The fixtures cover a PLE block
/// (its history must stay out of the count) and a sparse file with ratio 4, where the pooled blocks at positions 5 and 9
/// (`pos / ratio` complete blocks, not `ceil`) are what the check tells apart.
#[test]
fn the_kv_bytes_by_place_are_the_cpu_attention_cells_split_by_layer() {
    let Some(gpu) = gpu_or_skip("the_kv_bytes_by_place_are_the_cpu_attention_cells_split_by_layer")
    else {
        return;
    };
    let mut cases = configs();
    cases.push((
        "E sparse ratio 4",
        Cfg4 {
            index_ratio: 4,
            index_heads: 2,
            index_dim: 32,
            index_top_k: 16,
            ..Cfg4::base(19, Kinds4::a(), GgmlType::Bf16)
        },
    ));
    for (label, cfg) in cases {
        let set = set_of(&cfg);
        let cpu = Qwen4Exp::load(&set).expect("cpu");
        let n = cfg.n_layer;
        for k in 0..=n {
            let mut eng =
                Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
            let mut st = cpu.new_state();
            for (step, &tok) in KV_STREAM.iter().enumerate() {
                cpu.forward(&mut st, tok, None).expect("cpu forward");
                eng.step_logits(tok)
                    .unwrap_or_else(|e| panic!("{label} K={k} step {step}: {e}"));
                let (dev, host) = cpu_attn_split(&st.layers, k);
                assert_eq!(
                    dev + host,
                    st.kv_bytes() as u64,
                    "{label}: the split covers every layer"
                );
                let got = eng.kv_usage();
                let at = format!("{label} K={k} pos {}", step + 1);
                assert_eq!(got.device, (k > 0).then_some(dev), "{at}: device half");
                assert_eq!(
                    got.host,
                    (k < n || k == 0).then_some(host),
                    "{at}: host half"
                );
            }
        }
    }
}

// covers S23-R018
/// After a device loss the sequence is replayed on the CPU (S19-R065): `kv_usage` then has no device half, and the host
/// half is every layer's attention KV, the CPU engine's total.
#[test]
fn kv_bytes_after_a_device_loss_are_the_cpu_total_on_the_host() {
    let Some(gpu) = gpu_or_skip("kv_bytes_after_a_device_loss_are_the_cpu_total_on_the_host")
    else {
        return;
    };
    let cfg = Cfg4::base(7, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu");
    let mut eng = Hybrid4Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(2)).expect("load");
    let mut st = cpu.new_state();
    for &tok in &KV_STREAM[..5] {
        cpu.forward(&mut st, tok, None).expect("cpu forward");
        eng.step_logits(tok).expect("step");
    }
    gpu.destroy();
    for &tok in &KV_STREAM[5..8] {
        cpu.forward(&mut st, tok, None).expect("cpu forward");
        eng.step_logits(tok)
            .expect("the stream continues on the CPU");
    }
    assert!(eng.device_lost().is_some(), "the loss is recorded");
    let got = eng.kv_usage();
    assert_eq!(got.device, None, "no device after the loss");
    assert_eq!(
        got.host,
        Some(st.kv_bytes() as u64),
        "every cell is on the host"
    );
}
