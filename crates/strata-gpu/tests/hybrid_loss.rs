//! G3c step 3 tests (spec S19-R065, R066 c, D9, D10): a device loss in the middle of a token stream. The hybrid engine
//! must not return an error for the stream: it replays the tokens seen so far into a fresh CPU state (all layers, D9),
//! continues with `K = 0`, and records the loss. The device loss is forced with `Gpu::destroy` (S19-R038). Synthetic
//! files (S19-R058); every test skips with no adapter or with `STRATA_TEST_GPU=0`.
mod common;

use common::fixture::{self, Cfg, Family};
use common::hybrid::{Bounds, Cpu, STEPS, argmax2, corpus_configs, prompt};
use common::{gpu_or_skip, rel_err};
use strata_gguf::{GgmlType, GgufSet};
use strata_gpu::{EngineError, EngineOptions, HybridEngine, Split};

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// A teacher-forced stream of one prompt on a hybrid engine, with `Gpu::destroy` before step `loss_at`. Before the loss
/// the logits are within the corpus cap `b.cap` of the CPU engine; from the loss step on (the loss step included) they
/// are bit for bit the CPU engine's logits, and the greedy tokens agree.
fn run_with_loss(test: &str, cfg: &Cfg, k: usize, b: Bounds, loss_at: usize, label: &str) {
    let Some(gpu) = gpu_or_skip(test) else {
        return;
    };
    let set = GgufSet::from_bytes(fixture::write(cfg)).expect("gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: STEPS,
    };
    let mut eng = HybridEngine::load(&gpu, &set, opts, Split::Layers(k)).expect("hybrid load");
    assert_eq!(eng.split_k(), k, "{label}: device layers");
    assert!(eng.device_lost().is_none(), "{label}: no loss yet");
    let cpu = Cpu::load(&set, cfg.family);
    let mut st = cpu.new_state();
    let mut tok = prompt(cfg.seed, 0, eng.vocab())[0];
    let mut worst_before = 0f64;
    for step in 0..STEPS {
        if step == loss_at {
            gpu.destroy();
        }
        let want = cpu.forward(&mut st, tok);
        let (dev_tok, got) = eng
            .step_logits(&gpu, tok)
            .unwrap_or_else(|e| panic!("{label} step {step}: the stream must not fail: {e}"));
        let (cpu_tok, _, _) = argmax2(&want);
        if step < loss_at {
            let rel = rel_err(&got, &want);
            worst_before = worst_before.max(rel);
            assert!(
                rel <= b.cap,
                "{label} step {step} (device): logit rel err {rel:.3e} over the cap {:.1e}",
                b.cap
            );
        } else {
            assert_eq!(
                bits(&got),
                bits(&want),
                "{label} step {step} (after the loss at {loss_at}): logits differ from the CPU engine"
            );
            assert_eq!(dev_tok, cpu_tok, "{label} step {step}: greedy token");
        }
        tok = cpu_tok;
    }
    let loss = eng.device_lost().expect("the loss is recorded");
    assert_eq!(eng.split_k(), 0, "{label}: the engine stays on the CPU");
    assert_eq!(loss.at_position(), loss_at, "{label}: position of the loss");
    assert_eq!(loss.replayed(), loss_at, "{label}: tokens replayed");
    assert!(
        loss.reason().contains("Destroyed"),
        "{label}: reason {:?}",
        loss.reason()
    );
    assert!(
        matches!(
            eng.step_logits(&gpu, 1),
            Err(EngineError::ContextFull {
                pos: STEPS,
                max: STEPS
            })
        ),
        "{label}: the cache is full after {STEPS} tokens, and the refusal is typed"
    );
    println!(
        "{label}: loss at step {loss_at} of {STEPS}, {loss_at} tokens replayed, device part worst logit rel err {worst_before:.3e}"
    );
}

// covers S19-R065
// covers S19-R066
#[test]
fn device_loss_at_any_step_continues_on_the_cpu_stream() {
    // every S19-R059 configuration, K = 1 and K = N of three layers, a loss at step 0, in the middle and at the last
    // step (the cache's last cell); a fresh device for each case
    for (family, label, cfg, b) in corpus_configs() {
        let cfg3 = Cfg { n_layer: 3, ..cfg };
        for k in [1usize, 3] {
            for loss_at in [0usize, 7, STEPS - 1] {
                let name = format!("{family:?} {label} K={k} loss at {loss_at}");
                run_with_loss(
                    "device_loss_at_any_step_continues_on_the_cpu_stream",
                    &cfg3,
                    k,
                    b,
                    loss_at,
                    &name,
                );
            }
        }
    }
}

// covers S19-R065
// covers S19-R066
#[test]
fn a_second_destroy_after_the_fallback_is_harmless() {
    let Some(gpu) = gpu_or_skip("a_second_destroy_after_the_fallback_is_harmless") else {
        return;
    };
    let cfg = Cfg {
        n_layer: 3,
        weight: GgmlType::Q8_0,
        embed: GgmlType::Q8_0,
        norm: GgmlType::F16,
        router: GgmlType::F16,
        ..Cfg::base(Family::Qwen3Moe, 0x3C_0101)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: STEPS,
    };
    let mut eng = HybridEngine::load(&gpu, &set, opts, Split::Layers(1)).expect("hybrid");
    let cpu = Cpu::load(&set, Family::Qwen3Moe);
    let mut st = cpu.new_state();
    let mut tok = prompt(cfg.seed, 1, eng.vocab())[0];
    for step in 0..12 {
        if step == 4 {
            gpu.destroy();
        }
        if step == 8 {
            // the device is gone and the engine no longer calls it: a second destroy changes nothing
            gpu.destroy();
        }
        let want = cpu.forward(&mut st, tok);
        let (next, got) = eng
            .step_logits(&gpu, tok)
            .expect("stream across two destroys");
        if step >= 4 {
            assert_eq!(
                bits(&got),
                bits(&want),
                "step {step}: bit for bit after the loss"
            );
        }
        tok = argmax2(&want).0;
        assert_eq!(next, tok, "step {step}: greedy token");
    }
    let loss = eng.device_lost().expect("recorded once");
    assert_eq!(loss.at_position(), 4, "the record keeps the first loss");
    assert_eq!(loss.replayed(), 4);
    assert_eq!(eng.split_k(), 0);
}

// covers S19-R065
// covers S19-R066
#[test]
fn reset_after_the_fallback_runs_the_cpu_stream_and_keeps_the_record() {
    let Some(gpu) =
        gpu_or_skip("reset_after_the_fallback_runs_the_cpu_stream_and_keeps_the_record")
    else {
        return;
    };
    let cfg = Cfg {
        n_layer: 3,
        ..Cfg::base(Family::Mixtral, 0x3C_0102)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: 8,
    };
    let mut eng = HybridEngine::load(&gpu, &set, opts, Split::Layers(2)).expect("hybrid");
    let mut tok = 5u32;
    for step in 0..6 {
        if step == 3 {
            gpu.destroy();
        }
        tok = eng.step_logits(&gpu, tok).expect("step").0;
    }
    assert_eq!(eng.device_lost().map(|l| l.at_position()), Some(3));
    eng.reset();
    assert_eq!(eng.positions(), 0);
    assert_eq!(eng.split_k(), 0);
    assert!(
        eng.device_lost().is_some(),
        "the loss record is kept across reset"
    );
    let cpu = Cpu::load(&set, Family::Mixtral);
    let mut st = cpu.new_state();
    let mut tok = 2u32;
    for step in 0..8 {
        let want = cpu.forward(&mut st, tok);
        let (next, got) = eng.step_logits(&gpu, tok).expect("after reset");
        assert_eq!(
            bits(&got),
            bits(&want),
            "step {step}: a reset run is the CPU stream"
        );
        tok = argmax2(&want).0;
        assert_eq!(next, tok);
    }
}
