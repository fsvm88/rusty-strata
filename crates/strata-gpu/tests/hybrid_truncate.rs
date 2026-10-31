//! S19-R101 tests: prefix reuse by rollback on the attention-only engines. `HybridEngine::truncate_to` sets the device
//! position and the CPU tail's KV caches back to a shared prefix, the continued stream is bit for bit a fresh engine's,
//! and a device loss after a rollback replays only the shortened history. Synthetic qwen3moe files (S19-R058); every
//! test skips with no adapter or with `STRATA_TEST_GPU=0`.
mod common;

use common::fixture::{self, Cfg, Family};
use common::gpu_or_skip;
use common::hybrid::Cpu;
use strata_gguf::GgufSet;
use strata_gpu::{EngineError, EngineOptions, Gpu, HybridEngine, Split};

/// Layers of the fixture; the split tests run `K` in `0..=LAYERS`.
const LAYERS: usize = 3;
/// The tokens of A, fed first.
const A_LEN: usize = 12;
/// The rollback point: the shared prefix a second request would reuse.
const PREFIX: usize = 7;
/// Values of one side of one KV cell (2 kv heads of 64, `Cfg::base`).
const KV_CELL: usize = 2 * 64;

fn config() -> Cfg {
    Cfg {
        n_layer: LAYERS,
        ..Cfg::base(Family::Qwen3Moe, 0x5D_0101)
    }
}

fn opts(cap: usize) -> EngineOptions {
    EngineOptions {
        budget: u64::MAX,
        kv_capacity: cap,
    }
}

/// The fixture's file, the 12 tokens of A (ids 1..=12, vocabulary 96) and a different 3-token suffix (80..=82; A's
/// cell 7 holds 8, so a skipped rollback would read that stale cell instead).
fn setup() -> (GgufSet, Vec<u32>, Vec<u32>) {
    let set = GgufSet::from_bytes(fixture::write(&config())).expect("fixture gguf");
    let a: Vec<u32> = (1..=A_LEN as u32).collect();
    let suffix: Vec<u32> = (80..83).collect();
    (set, a, suffix)
}

fn load<'a>(gpu: &Gpu, set: &'a GgufSet, k: usize) -> HybridEngine<'a> {
    HybridEngine::load(gpu, set, opts(16), Split::Layers(k)).expect("hybrid load")
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

// covers S19-R101
#[test]
fn a_rollback_continues_bit_for_bit_like_a_fresh_engine() {
    let Some(gpu) = gpu_or_skip("a_rollback_continues_bit_for_bit_like_a_fresh_engine") else {
        return;
    };
    let (set, a, suffix) = setup();
    for k in 0..=LAYERS {
        let mut rolled = load(&gpu, &set, k);
        for &t in &a {
            rolled.step_logits(&gpu, t).expect("feed A");
        }
        assert_eq!(rolled.positions(), A_LEN, "K={k}: A is fed");
        rolled.truncate_to(PREFIX).expect("truncate");
        assert_eq!(
            rolled.positions(),
            PREFIX,
            "K={k}: position after the rollback"
        );
        assert_eq!(
            rolled.history(),
            &a[..PREFIX],
            "K={k}: history after the rollback"
        );
        let mut rolled_logits = Vec::new();
        for &t in &suffix {
            rolled_logits = rolled.step_logits(&gpu, t).expect("feed the suffix").1;
        }
        assert!(
            rolled_logits.iter().all(|v| v.is_finite()),
            "K={k}: finite logits"
        );
        // a fresh engine of the same split, fed the same 7 + 3 tokens: bit for bit (the device stack and the CPU
        // tail are both deterministic), which the stale cells of A would break if either side were not rolled back
        let mut fresh = load(&gpu, &set, k);
        let mut fresh_logits = Vec::new();
        for &t in a[..PREFIX].iter().chain(suffix.iter()) {
            fresh_logits = fresh.step_logits(&gpu, t).expect("feed the fresh engine").1;
        }
        assert_eq!(
            bits(&rolled_logits),
            bits(&fresh_logits),
            "K={k}: the logits after the rollback differ from a fresh engine"
        );
        println!(
            "K={k}: A({A_LEN}) -> truncate_to({PREFIX}) -> {} suffix tokens; logits bit-equal to a fresh engine",
            suffix.len()
        );
    }
}

// covers S19-R101
#[test]
fn truncate_to_zero_is_a_reset() {
    let Some(gpu) = gpu_or_skip("truncate_to_zero_is_a_reset") else {
        return;
    };
    let (set, a, _) = setup();
    for k in 0..=LAYERS {
        let mut rolled = load(&gpu, &set, k);
        for &t in &a {
            rolled.step_logits(&gpu, t).expect("feed A");
        }
        rolled.truncate_to(0).expect("truncate to 0");
        assert_eq!(rolled.positions(), 0, "K={k}: position");
        assert!(rolled.history().is_empty(), "K={k}: history");
        let (token, logits) = rolled.step_logits(&gpu, 5).expect("after truncate_to(0)");

        let mut reset = load(&gpu, &set, k);
        for &t in &a {
            reset.step_logits(&gpu, t).expect("feed A");
        }
        reset.reset();
        assert_eq!(reset.positions(), 0, "K={k}");
        let (want_token, want) = reset.step_logits(&gpu, 5).expect("after reset");
        assert_eq!(token, want_token, "K={k}: greedy token");
        assert_eq!(
            bits(&logits),
            bits(&want),
            "K={k}: truncate_to(0) differs from reset"
        );
    }
}

// covers S19-R101
#[test]
fn truncate_past_the_position_is_refused_and_changes_nothing() {
    let Some(gpu) = gpu_or_skip("truncate_past_the_position_is_refused_and_changes_nothing") else {
        return;
    };
    let (set, a, _) = setup();
    for k in 0..=LAYERS {
        let mut eng = load(&gpu, &set, k);
        for &t in &a {
            eng.step_logits(&gpu, t).expect("feed A");
        }
        match eng.truncate_to(A_LEN + 1) {
            Err(EngineError::TruncateOutOfRange { n, pos }) => {
                assert_eq!(
                    (n, pos),
                    (A_LEN + 1, A_LEN),
                    "K={k}: the error carries its numbers"
                );
            }
            other => panic!("K={k}: expected TruncateOutOfRange, got {other:?}"),
        }
        assert_eq!(
            eng.positions(),
            A_LEN,
            "K={k}: the refusal changed the position"
        );
        assert_eq!(
            eng.history(),
            a.as_slice(),
            "K={k}: the refusal changed the history"
        );
        // the current position is the boundary and is allowed (a no-op)
        eng.truncate_to(A_LEN)
            .expect("the current position is allowed");
        // the sequence goes on exactly like a control that never saw the refusal
        let (token, logits) = eng.step_logits(&gpu, 9).expect("step after the refusal");
        let mut control = load(&gpu, &set, k);
        for &t in &a {
            control.step_logits(&gpu, t).expect("feed A");
        }
        let (want_token, want) = control.step_logits(&gpu, 9).expect("control step");
        assert_eq!(token, want_token, "K={k}: greedy token");
        assert_eq!(
            bits(&logits),
            bits(&want),
            "K={k}: the refusal changed the stream"
        );
    }
}

// covers S19-R101
#[test]
fn a_device_loss_after_a_rollback_replays_only_the_shortened_history() {
    for k in 1..=LAYERS {
        let test = "a_device_loss_after_a_rollback_replays_only_the_shortened_history";
        let Some(gpu) = gpu_or_skip(test) else {
            return;
        };
        let (set, a, _) = setup();
        let mut eng = load(&gpu, &set, k);
        for &t in &a {
            eng.step_logits(&gpu, t).expect("feed A");
        }
        eng.truncate_to(PREFIX).expect("truncate");
        eng.step_logits(&gpu, 77).expect("token after the rollback");
        assert_eq!(eng.positions(), PREFIX + 1, "K={k}");
        gpu.destroy();
        let (_, got) = eng
            .step_logits(&gpu, 78)
            .expect("the loss must not fail the stream");
        let loss = eng.device_lost().expect("the loss is recorded");
        assert_eq!(loss.at_position(), PREFIX + 1, "K={k}: the loss position");
        assert_eq!(
            loss.replayed(),
            PREFIX + 1,
            "K={k}: only the shortened history is replayed"
        );
        assert_eq!(eng.split_k(), 0, "K={k}: the engine stays on the CPU");
        // the continued stream is the CPU engine's on the same tokens: A[..7], 77, 78
        let cpu = Cpu::load(&set, Family::Qwen3Moe);
        let mut st = cpu.new_state();
        let mut want = Vec::new();
        for &t in a[..PREFIX].iter().chain([77u32, 78].iter()) {
            want = cpu.forward(&mut st, t);
        }
        assert_eq!(bits(&got), bits(&want), "K={k}: logits after the replay");
        println!(
            "K={k}: loss after A({A_LEN}) -> truncate_to({PREFIX}) -> 77; {PREFIX} + 1 tokens replayed, the CPU stream"
        );
    }
}

// covers S19-R101
#[test]
fn the_cpu_tail_kv_cache_is_truncated() {
    let Some(gpu) = gpu_or_skip("the_cpu_tail_kv_cache_is_truncated") else {
        return;
    };
    let (set, a, _) = setup();
    for k in 0..LAYERS {
        let mut eng = load(&gpu, &set, k);
        for &t in &a {
            eng.step_logits(&gpu, t).expect("feed A");
        }
        for layer in 0..LAYERS {
            // D6: the layers below K hold no values; the tail's layers hold one cell per token
            let want = if layer < k { 0 } else { A_LEN * KV_CELL };
            assert_eq!(
                eng.cpu_tail_kv_values(layer),
                Some(want),
                "K={k}, layer {layer}: values before the truncation"
            );
        }
        eng.truncate_to(PREFIX).expect("truncate");
        for layer in 0..LAYERS {
            let want = if layer < k { 0 } else { PREFIX * KV_CELL };
            assert_eq!(
                eng.cpu_tail_kv_values(layer),
                Some(want),
                "K={k}, layer {layer}: values after the truncation"
            );
        }
    }
    // K = N holds no CPU tail at all
    let mut eng = load(&gpu, &set, LAYERS);
    for &t in &a {
        eng.step_logits(&gpu, t).expect("feed A");
    }
    assert_eq!(eng.cpu_tail_kv_values(0), None, "K = N has no CPU tail");
    println!(
        "CPU tail caches: {KV_CELL} values per cell, checked before and after truncate_to({PREFIX})"
    );
}
