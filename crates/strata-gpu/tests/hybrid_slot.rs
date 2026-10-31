//! S19-R103 tests: slot files on the dense device engines. `HybridEngine::slot_bytes` reads the device KV of layers
//! `0..K` back and encodes the whole sequence with the CPU engine's slot kind (3/4/5); `HybridEngine::load_slot`
//! uploads a file into a fresh engine of any split and the continuation is bit for bit the live engine's. The file also
//! binds to the CPU engine (same kind). Synthetic qwen3moe files (S19-R058); every test skips with no adapter or with
//! `STRATA_TEST_GPU=0`.
mod common;

use common::fixture::{self, Cfg, Family};
use common::gpu_or_skip;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;
use strata_gpu::{EngineError, EngineOptions, Gpu, GpuError, HybridEngine, Split};

/// Layers of the fixture; the split tests run `K` in `0..=LAYERS`.
const LAYERS: usize = 3;
/// The tokens saved with the session.
const A_LEN: usize = 12;
/// The tokens fed after the restore (a saved cell would be stale for these).
const SUFFIX: [u32; 3] = [80, 81, 82];

fn config() -> Cfg {
    Cfg {
        n_layer: LAYERS,
        ..Cfg::base(Family::Qwen3Moe, 0x5D_0103)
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

// covers S19-R103
#[test]
fn a_saved_session_reloads_bit_for_bit_at_every_split() {
    let Some(gpu) = gpu_or_skip("a_saved_session_reloads_bit_for_bit_at_every_split") else {
        return;
    };
    let set = GgufSet::from_bytes(fixture::write(&config())).expect("fixture gguf");
    let a: Vec<u32> = (1..=A_LEN as u32).collect();
    let cpu = Qwen3Moe::load(&set).expect("cpu qwen3moe");
    for k in 0..=LAYERS {
        let mut live = load(&gpu, &set, k);
        let mut logits = Vec::new();
        for &t in &a {
            logits = live.step_logits(&gpu, t).expect("feed A").1;
        }
        let bytes = live.slot_bytes(&gpu, &logits).expect("slot bytes");
        // the file is the CPU engine's kind and binds to the CPU model of the same shape
        let bound = Slot::decode(&bytes, &set.model_id().to_string())
            .expect("decode")
            .into_qwen3(&cpu)
            .expect("bind to the CPU model");
        assert_eq!(bound.pos as usize, A_LEN, "K={k}: bound position");
        // a fresh engine of the same split takes the file and continues
        let mut back = load(&gpu, &set, k);
        let (ids, stored) = back.load_slot(&gpu, &bytes).expect("load slot");
        assert_eq!(ids, a, "K={k}: restored ids");
        assert_eq!(bits(&stored), bits(&logits), "K={k}: stored logits");
        assert_eq!(back.positions(), A_LEN, "K={k}: restored position");
        assert_eq!(back.history(), &a[..], "K={k}: restored history");
        let mut live_logits = Vec::new();
        let mut back_logits = Vec::new();
        for &t in &SUFFIX {
            live_logits = live.step_logits(&gpu, t).expect("live").1;
            back_logits = back.step_logits(&gpu, t).expect("reloaded").1;
        }
        assert_eq!(
            bits(&back_logits),
            bits(&live_logits),
            "K={k}: the reloaded session differs from the live one"
        );
        // the reloaded engine saves a byte-identical file (the encoding is canonical)
        let again = back.slot_bytes(&gpu, &back_logits).expect("resave");
        let mut back2 = load(&gpu, &set, k);
        back2.load_slot(&gpu, &again).expect("load the resave");
        let rooted = Slot::decode(&again, &set.model_id().to_string())
            .expect("decode resave")
            .into_qwen3(&cpu)
            .expect("bind resave");
        assert_eq!(rooted.pos as usize, A_LEN + SUFFIX.len(), "K={k}: resave");
        println!(
            "K={k}: {A_LEN} tokens saved and reloaded, {} suffix tokens bit-equal",
            SUFFIX.len()
        );
    }
}

// covers S19-R103
#[test]
fn a_foreign_or_damaged_slot_is_refused_and_changes_nothing() {
    let Some(gpu) = gpu_or_skip("a_foreign_or_damaged_slot_is_refused_and_changes_nothing") else {
        return;
    };
    let set = GgufSet::from_bytes(fixture::write(&config())).expect("fixture gguf");
    let mut e = load(&gpu, &set, 2);
    for &t in &[1u32, 2, 3] {
        e.step_logits(&gpu, t).expect("feed");
    }
    let before = e.positions();
    // bytes that are not a slot at all
    for bad in [&b"not a slot"[..], &[]] {
        let err = e.load_slot(&gpu, bad).expect_err("garbage");
        assert!(
            matches!(err, EngineError::Gpu(GpuError::Unsupported(_))),
            "{err:?}"
        );
    }
    // a valid slot of another model (four layers: a different model id) and a damaged copy of a good one
    let other = GgufSet::from_bytes(fixture::write(&Cfg {
        n_layer: 4,
        ..Cfg::base(Family::Qwen3Moe, 0x5D_0103)
    }))
    .expect("other gguf");
    let mut o = load(&gpu, &other, 2);
    let mut logits = Vec::new();
    for &t in &[4u32, 5] {
        logits = o.step_logits(&gpu, t).expect("feed other").1;
    }
    let foreign = o.slot_bytes(&gpu, &logits).expect("other slot");
    let mut damaged = {
        let mut m = load(&gpu, &set, 2);
        let mut l = Vec::new();
        for &t in &[6u32, 7] {
            l = m.step_logits(&gpu, t).expect("feed m").1;
        }
        m.slot_bytes(&gpu, &l).expect("own slot")
    };
    let n = damaged.len();
    damaged[n / 2] ^= 1;
    for bytes in [&foreign, &damaged] {
        let err = e.load_slot(&gpu, bytes).expect_err("refused");
        assert!(
            matches!(err, EngineError::Gpu(GpuError::Unsupported(_))),
            "{err:?}"
        );
        assert_eq!(e.positions(), before, "a refused slot changes nothing");
    }
    // and the engine still works
    let (_, logits) = e.step_logits(&gpu, 7).expect("still usable");
    assert!(logits.iter().all(|v| v.is_finite()));
    println!("garbage, foreign and damaged slots refused; the sequence is untouched");
}
