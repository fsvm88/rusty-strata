//! S19-R106 tests: the chunked device prefill. `HybridEngine::prefill_prefix` runs a chunk of prompt tokens through
//! the device prefix in one submission and the CPU tail on the host, and the state and the stream equal the
//! token-by-token path bit for bit. Synthetic qwen3moe files (S19-R058); every test skips with no adapter or with
//! `STRATA_TEST_GPU=0`.
mod common;

use common::fixture::{self, Cfg, Family};
use common::gpu_or_skip;
use common::hybrid::Cpu;
use strata_gguf::GgufSet;
use strata_gpu::{EngineError, EngineOptions, Gpu, GpuError, HybridEngine, Split};

/// Layers of the fixture; the split tests run `K` in `0..=LAYERS`.
const LAYERS: usize = 3;
/// The tokens of the prompt.
const A_LEN: usize = 12;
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

fn load<'a>(gpu: &Gpu, set: &'a GgufSet, k: usize) -> HybridEngine<'a> {
    HybridEngine::load(gpu, set, opts(16), Split::Layers(k)).expect("hybrid load")
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn setup() -> (GgufSet, Vec<u32>) {
    let set = GgufSet::from_bytes(fixture::write(&config())).expect("fixture gguf");
    (set, (1..=A_LEN as u32).collect())
}

// covers S19-R106
// covers S19-R108
#[test]
fn a_tiled_prefill_matches_the_token_by_token_stream_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("a_tiled_prefill_matches_the_token_by_token_stream_bit_for_bit")
    else {
        return;
    };
    for (family, seed) in [
        (Family::Qwen3Moe, 0x5D_0201u64),
        (Family::Qwen2Moe, 0x5D_0202),
        (Family::Mixtral, 0x5D_0203),
    ] {
        let cfg = Cfg {
            n_layer: LAYERS,
            ..Cfg::base(family, seed)
        };
        let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
        let a: Vec<u32> = (1..=A_LEN as u32).collect();
        for k in 0..=LAYERS {
            for t in [2usize, 4, 8, 16] {
                // the streaming engine: every token through `step_logits`
                let mut streamed = load(&gpu, &set, k);
                let mut streamed_logits = Vec::new();
                for &token in &a {
                    streamed_logits = streamed.step_logits(&gpu, token).expect("feed").1;
                }
                // the tiled engine: the chunk graph, then the prompt minus its last token in chunks of at most `t`
                let mut chunked = load(&gpu, &set, k);
                chunked.build_chunk(&gpu, t).expect("chunk graph");
                assert_eq!(
                    chunked.chunk_capacity().is_some(),
                    k > 0,
                    "{family:?} K={k}: the chunk graph is built only with a device"
                );
                chunked
                    .prefill_prefix(&gpu, &a[..A_LEN - 1])
                    .expect("tiled prefill");
                assert_eq!(
                    chunked.positions(),
                    A_LEN - 1,
                    "{family:?} K={k} t={t}: the chunk advanced the position"
                );
                assert_eq!(
                    chunked.history(),
                    &a[..A_LEN - 1],
                    "{family:?} K={k} t={t}: the chunk is in the history"
                );
                let logits = chunked
                    .step_logits(&gpu, a[A_LEN - 1])
                    .expect("last token")
                    .1;
                assert_eq!(
                    bits(&logits),
                    bits(&streamed_logits),
                    "{family:?} K={k} t={t}: the tiled state differs from the streamed one"
                );
                // the whole state, as the slot file of the engine: the device KV, the tail's KV, the position and the logits
                let want = streamed
                    .slot_bytes(&gpu, &streamed_logits)
                    .expect("streamed slot");
                let got = chunked.slot_bytes(&gpu, &logits).expect("chunked slot");
                assert_eq!(
                    got, want,
                    "{family:?} K={k} t={t}: the saved sessions differ"
                );
            }
            println!(
                "{family:?} K={k}: tiled prefill bit-equal to the streamed one at t in {{2, 4, 8, 16}}"
            );
        }
    }
}

// covers S19-R108
#[test]
fn the_chunk_capacity_is_checked_and_a_second_chunk_continues_the_sequence() {
    let Some(gpu) =
        gpu_or_skip("the_chunk_capacity_is_checked_and_a_second_chunk_continues_the_sequence")
    else {
        return;
    };
    let (set, a) = setup();
    for k in 0..=LAYERS {
        let mut eng = load(&gpu, &set, k);
        // the capacity is validated (nothing is built); without a device the call is a no-op
        for bad in [0usize, strata_gpu::KQ_MAX_T as usize + 1] {
            match (k, eng.build_chunk(&gpu, bad)) {
                (0, Ok(())) => {}
                (_, Err(GpuError::Shape(m))) => assert!(m.contains("chunk capacity"), "{m}"),
                other => panic!("K={k}: expected a shape error for {bad}, got {other:?}"),
            }
        }
        assert_eq!(
            eng.chunk_capacity(),
            None,
            "K={k}: capacity after refused builds"
        );
        // a good capacity is built; a second call replaces it (same capacity)
        eng.build_chunk(&gpu, 4).expect("chunk graph");
        eng.build_chunk(&gpu, 4).expect("chunk graph again");
        assert_eq!(eng.chunk_capacity(), (k > 0).then_some(4), "K={k}");
        // two full chunks and a remainder (the S19-R106 staged path) in one call
        eng.prefill_prefix(&gpu, &a[..11]).expect("chunks");
        // and a second call on top of them: the chunk graph runs at the continuing positions
        eng.prefill_prefix(&gpu, &a[11..]).expect("the rest");
        assert_eq!(eng.positions(), A_LEN, "K={k}: the position");
        assert_eq!(eng.history(), &a, "K={k}: the history");
        let mut control = load(&gpu, &set, k);
        for &t in &a {
            control.step_logits(&gpu, t).expect("control");
        }
        // one more token on both: the chunked sequence continues exactly like the streamed one
        let got = eng.step_logits(&gpu, a[2]).expect("step").1;
        let want = control.step_logits(&gpu, a[2]).expect("control step").1;
        assert_eq!(bits(&got), bits(&want), "K={k}: the sequence diverged");
    }
}

// covers S19-R106
#[test]
fn a_chunked_prefill_matches_the_token_by_token_stream_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("a_chunked_prefill_matches_the_token_by_token_stream_bit_for_bit")
    else {
        return;
    };
    let (set, a) = setup();
    // K = 0 has no device at all: the chunk runs on the CPU tail (the same arm one token takes after a device loss)
    for k in 0..=LAYERS {
        // the streaming engine: every token through `step_logits`
        let mut streamed = load(&gpu, &set, k);
        let mut streamed_logits = Vec::new();
        for &t in &a {
            streamed_logits = streamed.step_logits(&gpu, t).expect("feed").1;
        }
        // the prefill engine: the prompt minus its last token in one chunk, then the last token for the logits
        let mut chunked = load(&gpu, &set, k);
        chunked
            .prefill_prefix(&gpu, &a[..A_LEN - 1])
            .expect("chunked prefill");
        assert_eq!(
            chunked.positions(),
            A_LEN - 1,
            "K={k}: the chunk advanced the position"
        );
        assert_eq!(
            chunked.history(),
            &a[..A_LEN - 1],
            "K={k}: the chunk is in the history"
        );
        let logits = chunked
            .step_logits(&gpu, a[A_LEN - 1])
            .expect("last token")
            .1;
        assert_eq!(
            bits(&logits),
            bits(&streamed_logits),
            "K={k}: the chunked state differs from the streamed one"
        );
        assert_eq!(
            chunked.positions(),
            A_LEN,
            "K={k}: position after the last token"
        );
        // the whole state, as the slot file of the engine: the device KV, the tail's KV, the position and the logits
        let want = streamed
            .slot_bytes(&gpu, &streamed_logits)
            .expect("streamed slot");
        let got = chunked.slot_bytes(&gpu, &logits).expect("chunked slot");
        assert_eq!(got, want, "K={k}: the saved sessions differ");
        // the tail's caches hold one cell per token, and none on the device layers (D6); K = N has no tail at all
        for layer in 0..LAYERS {
            let want = if layer >= k {
                Some(A_LEN * KV_CELL)
            } else {
                Some(0)
            };
            let want = if k == LAYERS { None } else { want };
            assert_eq!(
                chunked.cpu_tail_kv_values(layer),
                want,
                "K={k}, layer {layer}: tail cache values"
            );
        }
        if k == 0 {
            // no device layers at all: every cache is the tail's
            assert_eq!(chunked.split_k(), 0);
        }
        println!("K={k}: {A_LEN} tokens, chunked vs streamed bit-equal");
    }
}

// covers S19-R106
#[test]
fn a_chunk_that_does_not_fit_or_is_invalid_is_refused_and_changes_nothing() {
    let Some(gpu) =
        gpu_or_skip("a_chunk_that_does_not_fit_or_is_invalid_is_refused_and_changes_nothing")
    else {
        return;
    };
    let (set, a) = setup();
    for k in 0..=LAYERS {
        let mut eng = load(&gpu, &set, k);
        eng.prefill_prefix(&gpu, &a[..4]).expect("a first chunk");
        let pos = eng.positions();
        // an empty chunk
        match eng.prefill_prefix(&gpu, &[]) {
            Err(EngineError::Gpu(GpuError::Shape(m))) => assert!(m.contains("empty"), "{m}"),
            other => panic!("K={k}: expected a shape error, got {other:?}"),
        }
        // an id outside the vocabulary (the fixture has 96 rows)
        match eng.prefill_prefix(&gpu, &[96]) {
            Err(EngineError::TokenOutOfRange { token, vocab }) => {
                assert_eq!((token, vocab), (96, 96), "K={k}");
            }
            other => panic!("K={k}: expected TokenOutOfRange, got {other:?}"),
        }
        // a chunk longer than the context (16 cells, four fed)
        match eng.prefill_prefix(&gpu, &[1; 13]) {
            Err(EngineError::ContextFull { pos: p, max }) => {
                assert_eq!((p, max), (4, 16), "K={k}");
            }
            other => panic!("K={k}: expected ContextFull, got {other:?}"),
        }
        assert_eq!(
            eng.positions(),
            pos,
            "K={k}: a refusal changed the position"
        );
        assert_eq!(
            eng.history(),
            &a[..4],
            "K={k}: a refusal changed the history"
        );
        // the sequence goes on exactly like a control that never saw the refusals
        let rest = &a[4..A_LEN];
        let want = {
            let mut control = load(&gpu, &set, k);
            control
                .prefill_prefix(&gpu, &a[..4])
                .expect("control chunk");
            control.step_logits(&gpu, rest[0]).expect("control step").1
        };
        let got = eng
            .step_logits(&gpu, rest[0])
            .expect("step after refusals")
            .1;
        assert_eq!(bits(&got), bits(&want), "K={k}: the stream changed");
        println!("K={k}: empty, bad-id and oversized chunks refused, the sequence untouched");
    }
}

// covers S19-R106
#[test]
fn a_device_loss_at_the_start_of_a_chunk_replays_the_history_and_runs_the_chunk_on_the_cpu() {
    for k in 1..=LAYERS {
        let test = "a_device_loss_at_the_start_of_a_chunk_replays_the_history_and_runs_the_chunk_on_the_cpu";
        let Some(gpu) = gpu_or_skip(test) else {
            return;
        };
        let (set, a) = setup();
        let mut eng = load(&gpu, &set, k);
        eng.prefill_prefix(&gpu, &a[..4]).expect("the first chunk");
        gpu.destroy();
        // the chunk did not reach the CPU: the history is replayed and the chunk runs on the CPU tail
        eng.prefill_prefix(&gpu, &a[4..8])
            .expect("the loss must not fail the chunk");
        let loss = eng.device_lost().expect("the loss is recorded");
        assert_eq!(loss.at_position(), 4, "K={k}: the loss position");
        assert_eq!(loss.replayed(), 4, "K={k}: the history is replayed");
        assert_eq!(eng.split_k(), 0, "K={k}: the engine stays on the CPU");
        assert_eq!(eng.positions(), 8, "K={k}: the chunk advanced the position");
        assert_eq!(eng.history(), &a[..8], "K={k}: the history");
        // the stream is the CPU engine's on the same tokens
        let (_, got) = eng.step_logits(&gpu, a[8]).expect("the next token");
        let cpu = Cpu::load(&set, Family::Qwen3Moe);
        let mut st = cpu.new_state();
        for &t in &a[..8] {
            cpu.forward(&mut st, t);
        }
        let want = cpu.forward(&mut st, a[8]);
        assert_eq!(
            bits(&got),
            bits(&want),
            "K={k}: the logits after the replay"
        );
        println!(
            "K={k}: loss before a 4-token chunk; 4 tokens replayed, the chunk and the next token on the CPU"
        );
    }
}
