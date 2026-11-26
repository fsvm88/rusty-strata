//! G7b tests (spec S19-R099): the qwen35moe hybrid engine, the first `K` layers on the device (`Layer35`) and the rest on
//! the CPU through the engine's split API, on the synthetic qwen35moe files of `common/qwen35.rs` (S19-R098). The
//! comparisons are teacher forced against the CPU engine (`Qwen35Moe::forward`) over 12 tokens. Every test with a device
//! skips with no adapter or with `STRATA_TEST_GPU=0`; the planner, the refusals and the context limit of `Split` need no
//! adapter for their host parts.
mod common;
#[path = "common/shared.rs"]
mod shared;

use common::hybrid::{argmax2, cpu_attn_split};
use common::qwen4::Kinds4;
use common::qwen35::{Cfg35, set_of};
use common::{gpu_or_skip, rel_err};
use shared::{Fake, KV_STREAM, LOGIT_BOUND, RESERVE, START, TOKENS, bits, opts};
use strata_engine::model::Qwen35Moe;
use strata_gguf::{GgmlType, Value};
use strata_gpu::{EngineError, EngineOptions, GpuError, Hybrid35Engine, Ops, Plan35, Split};

/// The two configurations of the qwen35moe layer tests (`tests/layer35.rs`): A with BF16 `ssm_alpha`/`ssm_beta` and the
/// first kinds, B with F16 ones, the second kinds and imrope sections.
fn configs() -> Vec<(&'static str, Cfg35)> {
    vec![
        ("A bf16", Cfg35::base(41, Kinds4::a(), GgmlType::Bf16)),
        (
            "B f16 + sections",
            Cfg35 {
                sections: Some([8, 4, 4, 0]),
                ..Cfg35::base(43, Kinds4::b(), GgmlType::F16)
            },
        ),
    ]
}

/// Statistics of one teacher-forced run.
struct Stats {
    max_rel: f64,
    agree: usize,
    flips: usize,
    per_step: Vec<f64>,
}

/// Teacher-forced run of `eng` against the CPU engine over `TOKENS` tokens: the engine's greedy token is fed next, and the
/// CPU runs the same tokens. Every step's logits are within `bound` (relative) of the CPU's, and the greedy token is the
/// CPU's argmax (lowest index among the largest, `argmax2`) unless the CPU's margin is inside the flip bound
/// (`2 * rel * scale`, as the corpus tests).
fn teacher_forced(
    label: &str,
    eng: &mut Hybrid35Engine<'_>,
    cpu: &Qwen35Moe<'_>,
    start: u32,
    bound: f64,
) -> Stats {
    let mut st = cpu.new_state();
    let mut tok = start;
    let mut s = Stats {
        max_rel: 0.0,
        agree: 0,
        flips: 0,
        per_step: Vec::with_capacity(TOKENS),
    };
    for step in 0..TOKENS {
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
        s.per_step.push(rel);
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
        }
        tok = cpu_tok;
    }
    s
}

// covers S19-R099
#[test]
fn k_zero_is_the_cpu_engine_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("k_zero_is_the_cpu_engine_bit_for_bit") else {
        return;
    };
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        let mut eng =
            Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(0)).expect("k=0");
        assert_eq!(eng.split_k(), 0, "{label}");
        assert_eq!(
            eng.device_plan().total(),
            0,
            "{label}: K = 0 holds no device bytes"
        );
        assert!(eng.device_lost().is_none());
        let cpu = Qwen35Moe::load(&set).expect("cpu");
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

// covers S19-R099
#[test]
fn every_split_matches_the_cpu_engine_over_twelve_tokens() {
    let Some(gpu) = gpu_or_skip("every_split_matches_the_cpu_engine_over_twelve_tokens") else {
        return;
    };
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        let cpu = Qwen35Moe::load(&set).expect("cpu");
        let n = cfg.n_layer;
        for k in 0..=n {
            // a separate engine for each K (varying K is not a run-time change)
            let mut eng = Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k))
                .unwrap_or_else(|e| panic!("{label} K={k}: load: {e}"));
            assert_eq!(eng.split_k(), k, "{label}: device layers");
            let s = teacher_forced(
                &format!("{label} K={k}"),
                &mut eng,
                &cpu,
                START,
                LOGIT_BOUND,
            );
            let steps: Vec<String> = s.per_step.iter().map(|v| format!("{v:.1e}")).collect();
            println!(
                "hybrid35 {label} K={k} of {n}: {TOKENS} tokens, {} agree, {} flips, worst logit rel err {:.3e} (bound {LOGIT_BOUND:.0e}), per step {steps:?}",
                s.agree, s.flips, s.max_rel
            );
        }
    }
}

// covers S19-R099
#[test]
fn a_dense_qwen35_runs_as_one_expert_layers_and_matches_the_cpu_engine() {
    // queue item Q1b on wgpu: the dense `qwen35` FFN is the one routed "expert" of the layer (a zero router, no shared expert), the
    // dense gate, up and down as the expert stacks; whole model on the device, then a CPU tail from layer 1
    let Some(gpu) =
        gpu_or_skip("a_dense_qwen35_runs_as_one_expert_layers_and_matches_the_cpu_engine")
    else {
        return;
    };
    let cfg = Cfg35 {
        dense: true,
        ..Cfg35::base(43, Kinds4::a(), GgmlType::Bf16)
    };
    let set = set_of(&cfg);
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    for k in [cfg.n_layer, 1] {
        let mut eng = Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k))
            .unwrap_or_else(|e| panic!("dense K={k}: load: {e}"));
        assert_eq!(eng.split_k(), k);
        let s = teacher_forced(&format!("dense K={k}"), &mut eng, &cpu, START, LOGIT_BOUND);
        println!(
            "hybrid35 dense K={k}: {TOKENS} tokens, {} agree, {} flips, worst logit rel err {:.3e}",
            s.agree, s.flips, s.max_rel
        );
    }
}

/// The `prism.hadamard.*` metadata of a folded dense fixture: every layer matrix of `c` is listed as folded (the weights are random
/// bytes, so the file is not a true fold: the test compares the device against the CPU engine on the same file, and both must apply
/// the same transforms), `ssm_alpha`/`ssm_beta` are not, two sign widths (the model width and the FFN width), value heads in grouped
/// order (the `ssm_out` reorder).
fn folded_meta(c: &Cfg35, block: u32) -> Vec<(String, Value)> {
    let mut names: Vec<Value> = Vec::new();
    for il in 0..c.n_layer {
        let t = |n: &str| Value::Str(format!("blk.{il}.{n}.weight"));
        let ms: &[&str] = if (il + 1).is_multiple_of(c.interval) {
            &["attn_q", "attn_k", "attn_v", "attn_output"]
        } else {
            &["attn_qkv", "attn_gate", "ssm_out"]
        };
        names.extend(ms.iter().map(|n| t(n)));
        names.extend(["ffn_gate", "ffn_up", "ffn_down"].iter().map(|n| t(n)));
    }
    names.push(Value::Str("output.weight".into()));
    let widths = [c.e, c.ff];
    let mut signs = Vec::new();
    for w in widths {
        for i in 0..w {
            signs.push(Value::I32(if (i * 7 + w) % 3 == 0 { -1 } else { 1 }));
        }
    }
    let kv = |k: &str, v: Value| (format!("prism.hadamard.{k}"), v);
    vec![
        kv("version", Value::U32(1)),
        kv("block_size", Value::U32(block)),
        kv(
            "transform",
            Value::Str("normalized-sylvester-walsh-hadamard".into()),
        ),
        kv("axis", Value::Str("input-last-dimension".into())),
        kv("sign_mode", Value::Str("explicit".into())),
        kv("weight_names", Value::Array(names)),
        kv(
            "sign_widths",
            Value::Array(widths.iter().map(|&w| Value::I32(w as i32)).collect()),
        ),
        kv("sign_values", Value::Array(signs)),
        kv("gdn_v_grouped", Value::Bool(true)),
    ]
}

// covers S19-R073
// covers S19-R099
#[test]
fn a_folded_dense_qwen35_applies_the_hadamard_transforms_on_the_device_like_the_cpu_engine() {
    // Ternary Bonsai on wgpu (ADR 0046): the four transform sites of the layers (normed input, attention output, delta-net output with the
    // value-head reorder, FFN activation) against the CPU engine on a synthetic folded dense file, whole model on the device and with a CPU tail
    let Some(gpu) = gpu_or_skip(
        "a_folded_dense_qwen35_applies_the_hadamard_transforms_on_the_device_like_the_cpu_engine",
    ) else {
        return;
    };
    let mut cfg = Cfg35 {
        dense: true,
        ff: 512,
        // seed 3: the random fixture sometimes flips an activation's int8 rounding between two engines that differ by one ulp upstream
        // (about one in three seeds, folded or not, 1e-3 of the logit scale); this seed does not, so the check is tight (below 1e-6)
        ..Cfg35::base(3, Kinds4::a(), GgmlType::F32)
    };
    cfg.extra_meta = folded_meta(&cfg, 64);
    let set = set_of(&cfg);
    assert!(
        strata_engine::hadamard::is_folded(&set),
        "the fixture is folded"
    );
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    for k in [cfg.n_layer, 2] {
        let mut eng = Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k))
            .unwrap_or_else(|e| panic!("folded dense K={k}: load: {e}"));
        let s = teacher_forced(
            &format!("folded dense K={k}"),
            &mut eng,
            &cpu,
            START,
            LOGIT_BOUND,
        );
        println!(
            "hybrid35 folded dense K={k}: {TOKENS} tokens, {} agree, {} flips, worst logit rel err {:.3e}",
            s.agree, s.flips, s.max_rel
        );
        assert!(
            s.max_rel < 1e-5,
            "folded dense K={k}: worst {:.3e}",
            s.max_rel
        );
    }
}

// covers S19-R099
#[test]
fn the_head_on_the_device_matches_the_cpu_head_for_quantised_outputs_folded_or_not() {
    // all layers on the device with a quantised output matrix: the final norm, the (folded) input transform and the output
    // projection run in the same graph and the logits are read back; the CPU engine runs the same file
    let Some(gpu) = gpu_or_skip(
        "the_head_on_the_device_matches_the_cpu_head_for_quantised_outputs_folded_or_not",
    ) else {
        return;
    };
    for (tag, folded, output) in [
        ("q6_k", false, GgmlType::Q6K),
        ("q2_0", false, GgmlType::Q2_0),
        ("q2_0 folded", true, GgmlType::Q2_0),
        ("pq2_0 folded", true, GgmlType::Pq2_0),
    ] {
        let mut cfg = Cfg35 {
            dense: true,
            ff: 512,
            output,
            ..Cfg35::base(3, Kinds4::a(), GgmlType::F32)
        };
        if folded {
            cfg.extra_meta = folded_meta(&cfg, 64);
        }
        let set = set_of(&cfg);
        let cpu = Qwen35Moe::load(&set).expect("cpu");
        let mut eng = Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(cfg.n_layer))
            .unwrap_or_else(|e| panic!("{tag}: load: {e}"));
        let s = teacher_forced(tag, &mut eng, &cpu, START, LOGIT_BOUND);
        println!(
            "hybrid35 device head {tag}: {TOKENS} tokens, {} agree, {} flips, worst logit rel err {:.3e}",
            s.agree, s.flips, s.max_rel
        );
        let phases = eng.take_phase_secs();
        assert!(
            phases[3] == 0.0,
            "{tag}: the head ran on the CPU ({:.3} s)",
            phases[3]
        );
    }
}

// covers S19-R106
#[test]
fn a_chunked_dense_qwen35_prefill_matches_the_token_by_token_stream_bit_for_bit() {
    // the chunked prefill of the recurrent hybrid engine (layer by layer, each token's mixer in its own submission, the dense FFN once
    // per chunk through the tiled kernels) against feeding the same tokens one at a time: the logits of the last prompt token and of
    // three more decode steps must be the same bits, folded or not, with a chunk of 16 and a partial one of 4
    let Some(gpu) =
        gpu_or_skip("a_chunked_dense_qwen35_prefill_matches_the_token_by_token_stream_bit_for_bit")
    else {
        return;
    };
    for (tag, folded) in [("unfolded", false), ("folded", true)] {
        let mut cfg = Cfg35 {
            dense: true,
            ff: 512,
            output: GgmlType::Q2_0,
            ..Cfg35::base(3, Kinds4::a(), GgmlType::F32)
        };
        if folded {
            cfg.extra_meta = folded_meta(&cfg, 64);
        }
        let set = set_of(&cfg);
        let toks: Vec<u32> = (0..40u32).map(|i| (i * 5 + 1) % 96).collect();
        let load = || {
            Hybrid35Engine::load(&gpu, &set, opts(48), Split::Layers(cfg.n_layer)).expect("load")
        };
        let (mut a, mut b) = (load(), load());
        a.prefill_tokens(&toks[..36]).expect("chunked prefill");
        for &t in &toks[..36] {
            b.step_logits(t).expect("step");
        }
        assert_eq!(a.history(), b.history(), "{tag}: history");
        for &t in &toks[36..] {
            let (na, la) = a.step_logits(t).expect("a");
            let (nb, lb) = b.step_logits(t).expect("b");
            assert_eq!(na, nb, "{tag}: greedy token");
            assert!(
                la.iter().zip(&lb).all(|(x, y)| x.to_bits() == y.to_bits()),
                "{tag}: logits after the chunked prefill differ from the token-by-token stream"
            );
        }
    }
}

// covers S19-R099
#[test]
fn q8_0_alpha_and_beta_run_through_the_quantised_matvec_and_match_the_cpu_engine() {
    // a file that stores `ssm_alpha` / `ssm_beta` as Q8_0 (Qwen3.5-9B does): they run as quantised projections, not as host-dequantised BF16
    let Some(gpu) = gpu_or_skip(
        "q8_0_alpha_and_beta_run_through_the_quantised_matvec_and_match_the_cpu_engine",
    ) else {
        return;
    };
    let cfg = Cfg35::base(47, Kinds4::a(), GgmlType::Q8_0);
    let set = set_of(&cfg);
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    for k in [cfg.n_layer, 2] {
        let mut eng = Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k))
            .unwrap_or_else(|e| panic!("q8 alpha K={k}: load: {e}"));
        let s = teacher_forced(
            &format!("q8 alpha K={k}"),
            &mut eng,
            &cpu,
            START,
            LOGIT_BOUND,
        );
        println!(
            "hybrid35 q8 alpha/beta K={k}: {TOKENS} tokens, {} agree, {} flips, worst logit rel err {:.3e}",
            s.agree, s.flips, s.max_rel
        );
    }
}

/// The CPU engine's own sensitivity to rounding-sized noise (no device): the same teacher-forced stream run twice, once
/// clean and once with each token's embedding vector multiplied by `1 +- NOISE` (alternating values), the state of each
/// chain carried on its own. The worst per-step logit error of the perturbed chain is the noise floor a device split is
/// measured against (S19-R099, as `hybrid4.rs`).
const NOISE: f32 = 1e-6;

fn cpu_noise_floor(cpu: &Qwen35Moe<'_>) -> Vec<f64> {
    let (mut clean, mut noisy) = (cpu.new_state(), cpu.new_state());
    let mut tok = START;
    let mut per_step = Vec::with_capacity(TOKENS);
    for _ in 0..TOKENS {
        let mut a = cpu.embed(tok, None).expect("embed");
        let want = {
            cpu.forward_layers(&mut clean, &mut a, 0..cpu.hp.n_layer, None)
                .expect("layers");
            cpu.head(&a, None).expect("head")
        };
        cpu.advance(&mut clean);
        let mut b = cpu.embed(tok, None).expect("embed");
        for (i, v) in b.iter_mut().enumerate() {
            *v *= 1.0 + if i % 2 == 0 { NOISE } else { -NOISE };
        }
        cpu.forward_layers(&mut noisy, &mut b, 0..cpu.hp.n_layer, None)
            .expect("layers");
        let got = cpu.head(&b, None).expect("head");
        cpu.advance(&mut noisy);
        per_step.push(rel_err(&got, &want));
        tok = argmax2(&want).0;
    }
    per_step
}

// covers S19-R099
#[test]
fn the_cpu_noise_floor_is_reported() {
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        let cpu = Qwen35Moe::load(&set).expect("cpu");
        let floor = cpu_noise_floor(&cpu);
        let worst = floor.iter().fold(0f64, |m, v| m.max(*v));
        let steps: Vec<String> = floor.iter().map(|v| format!("{v:.1e}")).collect();
        println!(
            "CPU noise floor {label} (per-token 1e-6 input noise): worst logit rel err {worst:.3e}, per step {steps:?}"
        );
    }
}

// covers S19-R099
#[test]
fn reset_reuses_the_engine_and_zeroes_the_device_state() {
    let Some(gpu) = gpu_or_skip("reset_reuses_the_engine_and_zeroes_the_device_state") else {
        return;
    };
    let cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    for k in [2usize, 4] {
        let mut eng =
            Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
        let first = teacher_forced(
            &format!("reset K={k} first"),
            &mut eng,
            &cpu,
            START,
            LOGIT_BOUND,
        );
        assert_eq!(eng.positions(), TOKENS);
        eng.reset();
        assert_eq!(eng.positions(), 0, "K={k}: reset goes back to position 0");
        assert!(eng.history().is_empty(), "K={k}: the history is cleared");
        // the second sequence starts from another token: a leaked conv history, recurrent state or KV row would show
        let second = teacher_forced(
            &format!("reset K={k} second"),
            &mut eng,
            &cpu,
            7,
            LOGIT_BOUND,
        );
        println!(
            "hybrid35 reset K={k}: first sequence worst rel err {:.3e}, after reset {:.3e}",
            first.max_rel, second.max_rel
        );
    }
}

// covers S19-R099
#[test]
fn refusals_come_before_any_device_buffer() {
    let Some(gpu) = gpu_or_skip("refusals_come_before_any_device_buffer") else {
        return;
    };
    let cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let plan = |k: usize| {
        Hybrid35Engine::plan_prefix(&set, TOKENS, k)
            .expect("plan")
            .total()
    };

    // the budget: one byte short of the K = 2 plan, and of the whole model under Refuse
    let before = gpu.created_bytes();
    let tight = EngineOptions {
        budget: plan(2) - 1,
        kv_capacity: TOKENS,
    };
    match Hybrid35Engine::load(&gpu, &set, tight, Split::Layers(2)) {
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
    match Hybrid35Engine::load(&gpu, &set, whole, Split::Refuse) {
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
    match Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(5)) {
        Err(EngineError::SplitOutOfRange { k: 5, layers: 4 }) => {}
        other => panic!("K=5 of 4: want SplitOutOfRange, got {:?}", other.err()),
    }

    // a KV capacity of 0 is refused for every K, K = 0 included, before any device buffer
    for k in [0usize, 2] {
        match Hybrid35Engine::load(&gpu, &set, opts(0), Split::Layers(k)) {
            Err(EngineError::Load(_)) => {}
            other => panic!(
                "K={k} with 0 cells: want a load refusal, got {:?}",
                other.err()
            ),
        }
    }
    assert_eq!(
        gpu.created_bytes(),
        before,
        "the KV refusal creates no device buffer"
    );
    println!("refusals: budget {} / plan K=2 {}", plan(2) - 1, plan(2));
}

// covers S19-R099
#[test]
fn a_device_loss_mid_stream_continues_on_the_cpu() {
    let loss_at = 5usize;
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        let cpu = Qwen35Moe::load(&set).expect("cpu");
        for k in [1usize, 2, 4] {
            // a fresh device for each case: a loss destroys the device handle
            let Some(gpu) = gpu_or_skip("a_device_loss_mid_stream_continues_on_the_cpu") else {
                return;
            };
            let mut eng =
                Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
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

// covers S19-R099
#[test]
fn auto_picks_k_from_the_plan_and_retries_on_injected_oom() {
    let Some(gpu) = gpu_or_skip("auto_picks_k_from_the_plan_and_retries_on_injected_oom") else {
        return;
    };
    let cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let n = cfg.n_layer;
    let plan = |k: usize| {
        Hybrid35Engine::plan_prefix(&set, TOKENS, k)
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
        let eng = Hybrid35Engine::load_with(&gpu, &set, opts(TOKENS), Split::Auto, &probe, RESERVE)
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
    let mut eng = Hybrid35Engine::load_with(&gpu, &set, opts(TOKENS), Split::Auto, &probe, RESERVE)
        .expect("auto survives two injected failures");
    assert_eq!(eng.split_k(), 2, "the first K whose build succeeds");
    assert_eq!(eng.placement().retries, 2);
    let s = teacher_forced("auto retry K=2", &mut eng, &cpu, START, LOGIT_BOUND);
    println!(
        "auto retry: K=2 of 4 after two injected OOMs, worst logit rel err {:.3e}",
        s.max_rel
    );

    // every build refused: the CPU alone, with the retries counted
    let all = Fake {
        free: None,
        fail: vec![1, 2, 3, 4],
    };
    let eng = Hybrid35Engine::load_with(&gpu, &set, opts(TOKENS), Split::Auto, &all, RESERVE)
        .expect("auto");
    assert_eq!(eng.split_k(), 0);
    assert_eq!(eng.placement().retries, 4);
    assert_eq!(eng.device_plan().total(), 0);

    // Refuse and explicit splits do not retry: the out-of-memory error is returned
    let oom = Fake {
        free: None,
        fail: vec![4],
    };
    match Hybrid35Engine::load_with(&gpu, &set, opts(TOKENS), Split::Refuse, &oom, RESERVE) {
        Err(EngineError::Gpu(GpuError::OutOfMemory { .. })) => {}
        other => panic!(
            "Refuse: want the OutOfMemory of the build, got {:?}",
            other.err()
        ),
    }
}

// covers S19-R099
#[test]
fn the_plan_is_at_least_the_device_allocation() {
    let Some(gpu) = gpu_or_skip("the_plan_is_at_least_the_device_allocation") else {
        return;
    };
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        // the pipelines are not part of the plan (they are the same for every K); measure them on their own
        let before = gpu.created_bytes();
        let ops = Ops::new(&gpu);
        let ops_bytes = gpu.created_bytes() - before;
        drop(ops);
        for k in 0..=cfg.n_layer {
            let plan: Plan35 = Hybrid35Engine::plan_prefix(&set, TOKENS, k).expect("plan");
            let before = gpu.created_bytes();
            let eng =
                Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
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

// covers S19-R099
#[test]
fn the_cpu_tail_holds_no_rows_for_the_device_layers() {
    let Some(gpu) = gpu_or_skip("the_cpu_tail_holds_no_rows_for_the_device_layers") else {
        return;
    };
    let cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let mut sizes = Vec::new();
    for k in 0..=cfg.n_layer {
        let eng = Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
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

// covers S19-R099
#[test]
fn the_context_limit_is_the_kv_capacity_for_every_k() {
    let Some(gpu) = gpu_or_skip("the_context_limit_is_the_kv_capacity_for_every_k") else {
        return;
    };
    let cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    const CELLS: usize = 4;
    for k in [0usize, 2, 4] {
        let mut eng =
            Hybrid35Engine::load(&gpu, &set, opts(CELLS), Split::Layers(k)).expect("load");
        let mut st = cpu.new_state();
        let mut tok = START;
        for step in 0..CELLS {
            let want = cpu.forward(&mut st, tok, None).expect("cpu forward");
            let (next, got) = eng.step_logits(tok).expect("step inside the cache");
            assert!(rel_err(&got, &want) <= LOGIT_BOUND, "K={k} step {step}");
            tok = next;
        }
        // the next token takes cell 4 of 4: refused, nothing written, and the sequence is not failed
        for _ in 0..2 {
            match eng.step_logits(tok) {
                Err(EngineError::ContextFull { pos, max }) => {
                    assert_eq!((pos, max), (CELLS, CELLS), "K={k}");
                }
                other => panic!("K={k}: want ContextFull, got {:?}", other.map(|r| r.0)),
            }
        }
        assert_eq!(
            eng.positions(),
            CELLS,
            "K={k}: a refused token takes no position"
        );
        assert_eq!(eng.history().len(), CELLS, "K={k}: nor enters the history");
        // a reset makes the cache usable again
        eng.reset();
        let (_, got) = eng.step_logits(START).expect("after reset");
        let mut st = cpu.new_state();
        let want = cpu.forward(&mut st, START, None).expect("cpu forward");
        assert!(rel_err(&got, &want) <= LOGIT_BOUND, "K={k} after reset");
    }
}

// covers S23-R018
/// `kv_usage` on the device is the CPU engine's attention KV split by layer: after every position of the stream, the
/// device half is the cells of the device layers `0..K` (f32 keys and values; a delta-net layer holds none) and the host
/// half the cells of layers `K..N`. `K = 0` has no device and `K = N` no host. The attention layers of the fixture are
/// layers 1 and 3, so `K = 2` puts one on each side and `K = 1` leaves the device with a delta-net layer only (a
/// measured zero, not an absent value).
#[test]
fn the_kv_bytes_by_place_are_the_cpu_attention_cells_split_by_layer() {
    let Some(gpu) = gpu_or_skip("the_kv_bytes_by_place_are_the_cpu_attention_cells_split_by_layer")
    else {
        return;
    };
    for (label, cfg) in configs() {
        let set = set_of(&cfg);
        let cpu = Qwen35Moe::load(&set).expect("cpu");
        let n = cfg.n_layer;
        for k in 0..=n {
            let mut eng =
                Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(k)).expect("load");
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
    let cfg = Cfg35::base(7, Kinds4::a(), GgmlType::Bf16);
    let set = set_of(&cfg);
    let cpu = Qwen35Moe::load(&set).expect("cpu");
    let mut eng = Hybrid35Engine::load(&gpu, &set, opts(TOKENS), Split::Layers(2)).expect("load");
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
