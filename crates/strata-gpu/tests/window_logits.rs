//! S19-R114 tests: `HybridEngine::window_logits`, the verify window the server's lookup drafts run on (S19-R115). A
//! window returns the logits after **every** token, bit-for-bit the per-token path's, and leaves the same state; the
//! refusals are typed, and a device loss inside a window replays the history and runs it on the CPU. Synthetic
//! qwen3moe files (S19-R058); every test skips with no adapter or with `STRATA_TEST_GPU=0`.
mod common;

use common::fixture::{self, Cfg, Family};
use common::gpu_or_skip;
use common::hybrid::Cpu;
use strata_gguf::GgufSet;
use strata_gpu::{EngineError, EngineOptions, Gpu, GpuError, HybridEngine, Split};

/// Layers of the fixture; the split tests run `K` in `0..LAYERS`.
const LAYERS: usize = 3;

fn config() -> Cfg {
    Cfg {
        n_layer: LAYERS,
        ..Cfg::base(Family::Qwen3Moe, 0x5D_1501)
    }
}

fn opts() -> EngineOptions {
    EngineOptions {
        budget: u64::MAX,
        kv_capacity: 16,
    }
}

fn load<'a>(gpu: &Gpu, set: &'a GgufSet, k: usize) -> HybridEngine<'a> {
    HybridEngine::load(gpu, set, opts(), Split::Layers(k)).expect("hybrid load")
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

// covers S19-R114
#[test]
fn a_window_returns_every_row_and_leaves_the_same_state() {
    let Some(gpu) = gpu_or_skip("a_window_returns_every_row_and_leaves_the_same_state") else {
        return;
    };
    let set = GgufSet::from_bytes(fixture::write(&config())).expect("fixture gguf");
    let a: Vec<u32> = (1..=6).collect();
    for k in 0..LAYERS {
        // the per-token path: one row per token
        let mut one = load(&gpu, &set, k);
        let mut want = Vec::new();
        for &t in &a {
            let (_, logits) = one.step_logits(&gpu, t).expect("step");
            want.extend(logits);
        }
        // the window path: the same rows in one call
        let mut win = load(&gpu, &set, k);
        let got = win.window_logits(&gpu, &a).expect("window");
        let n = got.len() / a.len();
        assert_eq!(bits(&got), bits(&want), "K={k}: the window rows");
        assert_eq!(win.positions(), one.positions(), "K={k}: position");
        assert_eq!(win.history(), one.history(), "K={k}: history");
        // the whole state, as the slot file (with the logits of the last row)
        let last = got[(a.len() - 1) * n..].to_vec();
        let want_last = want[(a.len() - 1) * n..].to_vec();
        let win_bytes = win.slot_bytes(&gpu, &last).expect("window slot");
        let one_bytes = one.slot_bytes(&gpu, &want_last).expect("step slot");
        assert_eq!(
            win_bytes, one_bytes,
            "K={k}: the states after the window and after one-by-one differ"
        );
        println!("window K={k}: 6 tokens, 6 rows bit-equal, state and slot file equal");
    }
    // K = N: no CPU tail, so the window head is not built: a typed refusal
    let mut full = load(&gpu, &set, LAYERS);
    match full.window_logits(&gpu, &a) {
        Err(EngineError::Gpu(GpuError::Unsupported(m))) => {
            assert!(m.contains("CPU tail"), "{m}");
        }
        other => panic!("K=N: expected an Unsupported refusal, got {other:?}"),
    }
    assert_eq!(full.positions(), 0, "a refusal changes nothing");
    println!("window K=N: refused (the whole-model window head is not built, S19-R114)");
}

// covers S19-R114
#[test]
fn a_window_refuses_bad_inputs_without_changing_the_sequence() {
    let Some(gpu) = gpu_or_skip("a_window_refuses_bad_inputs_without_changing_the_sequence") else {
        return;
    };
    let set = GgufSet::from_bytes(fixture::write(&config())).expect("fixture gguf");
    let mut eng = load(&gpu, &set, 1);
    eng.window_logits(&gpu, &[1, 2, 3]).expect("a first window");
    match eng.window_logits(&gpu, &[]) {
        Err(EngineError::Gpu(GpuError::Shape(m))) => assert!(m.contains("at least one"), "{m}"),
        other => panic!("an empty window: expected a shape error, got {other:?}"),
    }
    match eng.window_logits(&gpu, &[96]) {
        Err(EngineError::TokenOutOfRange { token, vocab }) => {
            assert_eq!((token, vocab), (96, 96));
        }
        other => panic!("a token outside the vocabulary: got {other:?}"),
    }
    match eng.window_logits(&gpu, &[1; 14]) {
        Err(EngineError::ContextFull { pos: p, max }) => assert_eq!((p, max), (3, 16)),
        other => panic!("a window past the context: got {other:?}"),
    }
    assert_eq!(eng.positions(), 3, "a refusal changed the position");
    assert_eq!(eng.history(), &[1, 2, 3], "a refusal changed the history");
    println!("window refusals: empty, bad id and oversized windows change nothing");
}

// covers S19-R114
#[test]
fn a_device_loss_at_the_window_start_replays_the_history_and_runs_it_on_the_cpu() {
    for k in 1..LAYERS {
        let test = "a_device_loss_at_the_window_start_replays_the_history_and_runs_it_on_the_cpu";
        let Some(gpu) = gpu_or_skip(test) else {
            return;
        };
        let set = GgufSet::from_bytes(fixture::write(&config())).expect("fixture gguf");
        let mut eng = load(&gpu, &set, k);
        eng.window_logits(&gpu, &[1, 2]).expect("the first window");
        gpu.destroy();
        let got = eng
            .window_logits(&gpu, &[3, 4])
            .expect("the loss must not fail the window");
        let loss = eng.device_lost().expect("the loss is recorded");
        assert_eq!(loss.at_position(), 2, "K={k}: the loss position");
        assert_eq!(loss.replayed(), 2, "K={k}: the history is replayed");
        assert_eq!(eng.split_k(), 0, "K={k}: the engine stays on the CPU");
        assert_eq!(
            eng.positions(),
            4,
            "K={k}: the window advanced the position"
        );
        // the window's rows are the CPU engine's on the window's tokens (after the same prefix)
        let cpu = Cpu::load(&set, Family::Qwen3Moe);
        let mut st = cpu.new_state();
        for &t in &[1, 2] {
            cpu.forward(&mut st, t);
        }
        let mut want = Vec::new();
        for &t in &[3, 4] {
            want.extend(cpu.forward(&mut st, t));
        }
        assert_eq!(
            bits(&got),
            bits(&want),
            "K={k}: the window's logits after the replay"
        );
        println!(
            "window K={k}: loss before a 2-token window; 2 tokens replayed, the window on the CPU"
        );
    }
}
