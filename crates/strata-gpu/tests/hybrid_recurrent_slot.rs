//! S19-R104 tests: slot files on the recurrent device engines (`qwen4exp`, `qwen35moe`). The device layers' conv,
//! recurrent, KV and PLE state is read back and encoded with the CPU engine's own slot kinds (2 and 1), a fresh engine
//! of any split reloads the file, and the continuation is bit for bit the live engine's. Synthetic files only
//! (S19-R058); every test skips with no adapter or with `STRATA_TEST_GPU=0`.
mod common;

use common::gpu_or_skip;
use common::qwen4::{Cfg4, Kinds4, set_of};
use common::qwen35::{Cfg35, set_of as set35};
use strata_engine::model::Qwen35Moe;
use strata_engine::model4::Qwen4Exp;
use strata_engine::slotfile::Slot;
use strata_gguf::GgmlType;
use strata_gpu::{EngineError, EngineOptions, Gpu, GpuError, Hybrid4Engine, Hybrid35Engine, Split};

/// Layers of both fixtures; the split tests run `K` in `0..=LAYERS`.
const LAYERS: usize = 4;
/// The tokens saved with the session.
const A_LEN: usize = 12;
/// The tokens fed after the restore (a saved cell would be stale for these).
const SUFFIX: [u32; 3] = [80, 81, 82];

fn opts(cap: usize) -> EngineOptions {
    EngineOptions {
        budget: u64::MAX,
        kv_capacity: cap,
    }
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

/// The qwen4exp fixture with the per-layer-embedding block on layer 1, so the device runs it from `K = 2` on
/// (S19-R097): the slot must carry the block's conv history back and forth.
fn cfg4() -> Cfg4 {
    Cfg4 {
        ple_layer: Some(1),
        interval: 4,
        ple_type: GgmlType::Bf16,
        ..Cfg4::base(17, Kinds4::a(), GgmlType::Bf16)
    }
}

/// The sparse qwen4exp fixture (S19-R112): attention layers with a compress ratio of 4 and a budget of 8 blocks, so
/// the dense range is 11 cells and the 12-token session is already past it (the indexer has state to carry).
fn cfg4_sparse() -> Cfg4 {
    Cfg4 {
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 8,
        ..Cfg4::base(0x5D_1301, Kinds4::a(), GgmlType::Bf16)
    }
}

fn cfg35() -> Cfg35 {
    Cfg35::base(41, Kinds4::a(), GgmlType::Bf16)
}

fn load4<'a>(gpu: &'a Gpu, set: &'a strata_gguf::GgufSet, k: usize) -> Hybrid4Engine<'a> {
    Hybrid4Engine::load(gpu, set, opts(16), Split::Layers(k)).expect("hybrid4 load")
}

fn load35<'a>(gpu: &'a Gpu, set: &'a strata_gguf::GgufSet, k: usize) -> Hybrid35Engine<'a> {
    Hybrid35Engine::load(gpu, set, opts(16), Split::Layers(k)).expect("hybrid35 load")
}

// covers S19-R104
// covers S19-R112
#[test]
fn a_sparse_qwen4exp_session_round_trips_through_a_slot() {
    let Some(gpu) = gpu_or_skip("a_sparse_qwen4exp_session_round_trips_through_a_slot") else {
        return;
    };
    let set = set_of(&cfg4_sparse());
    let cpu = Qwen4Exp::load(&set).expect("cpu qwen4exp");
    assert_eq!(
        cpu.hp.dense_limit,
        usize::MAX,
        "every sparse layer carries its indexer"
    );
    let a: Vec<u32> = (1..=A_LEN as u32).collect();
    for k in 0..=LAYERS {
        let mut live = load4(&gpu, &set, k);
        let mut logits = Vec::new();
        for &t in &a {
            logits = live.step_logits(t).expect("feed A").1;
        }
        let bytes = live.slot_bytes(&logits).expect("slot bytes");
        // the file binds to the CPU model and carries the indexer caches (the CPU's own `IndexCache`)
        let bound = Slot::decode(&bytes, &set.model_id().to_string())
            .expect("decode")
            .into_qwen4(&cpu)
            .expect("bind to the CPU model");
        assert_eq!(bound.pos as usize, A_LEN, "K={k}: bound position");
        let indexed = bound.layers.iter().filter(
            |l| matches!(l, strata_engine::model::LayerState::Attn(c) if !c.index.raw.is_empty()),
        );
        assert!(
            indexed.count() > 0,
            "K={k}: the slot must carry the indexer keys of the sparse layers"
        );
        // a fresh engine of the same split takes the file and continues bit for bit past the dense range
        let mut back = load4(&gpu, &set, k);
        let (ids, stored) = back.load_slot(&bytes).expect("load slot");
        assert_eq!(ids, a, "K={k}: restored ids");
        assert_eq!(bits(&stored), bits(&logits), "K={k}: stored logits");
        assert_eq!(back.positions(), A_LEN, "K={k}: restored position");
        let mut live_logits = Vec::new();
        let mut back_logits = Vec::new();
        for &t in &SUFFIX {
            live_logits = live.step_logits(t).expect("live").1;
            back_logits = back.step_logits(t).expect("reloaded").1;
        }
        assert_eq!(
            bits(&back_logits),
            bits(&live_logits),
            "K={k}: the reloaded sparse session differs from the live one"
        );
        println!(
            "sparse slot K={k} of {LAYERS}: {A_LEN} tokens (past the 11-cell dense range) restored, {} suffix tokens bit-equal",
            SUFFIX.len()
        );
    }
}

// covers S19-R104
#[test]
fn a_qwen4exp_session_reloads_bit_for_bit_at_every_split() {
    let Some(gpu) = gpu_or_skip("a_qwen4exp_session_reloads_bit_for_bit_at_every_split") else {
        return;
    };
    let set = set_of(&cfg4());
    let cpu = Qwen4Exp::load(&set).expect("cpu qwen4exp");
    let a: Vec<u32> = (1..=A_LEN as u32).collect();
    for k in 0..=LAYERS {
        let mut live = load4(&gpu, &set, k);
        let mut logits = Vec::new();
        for &t in &a {
            logits = live.step_logits(t).expect("feed A").1;
        }
        let bytes = live.slot_bytes(&logits).expect("slot bytes");
        // the file is the CPU engine's kind (2) and binds to the CPU model of the same shape
        let bound = Slot::decode(&bytes, &set.model_id().to_string())
            .expect("decode")
            .into_qwen4(&cpu)
            .expect("bind to the CPU model");
        assert_eq!(bound.pos as usize, A_LEN, "K={k}: bound position");
        // a fresh engine of the same split takes the file and continues
        let mut back = load4(&gpu, &set, k);
        let (ids, stored) = back.load_slot(&bytes).expect("load slot");
        assert_eq!(ids, a, "K={k}: restored ids");
        assert_eq!(bits(&stored), bits(&logits), "K={k}: stored logits");
        assert_eq!(back.positions(), A_LEN, "K={k}: restored position");
        assert_eq!(back.history(), &a[..], "K={k}: restored history");
        let mut live_logits = Vec::new();
        let mut back_logits = Vec::new();
        for &t in &SUFFIX {
            live_logits = live.step_logits(t).expect("live").1;
            back_logits = back.step_logits(t).expect("reloaded").1;
        }
        assert_eq!(
            bits(&back_logits),
            bits(&live_logits),
            "K={k}: the reloaded session differs from the live one"
        );
        // the reloaded engine saves a file that loads again (the encoding is canonical: the same state, the extra
        // suffix tokens) and binds to the CPU model at the longer position
        let again = back.slot_bytes(&back_logits).expect("resave");
        let mut back2 = load4(&gpu, &set, k);
        let (ids2, _) = back2.load_slot(&again).expect("load the resave");
        assert_eq!(ids2.len(), A_LEN + SUFFIX.len(), "K={k}: resave ids");
        let rooted = Slot::decode(&again, &set.model_id().to_string())
            .expect("decode resave")
            .into_qwen4(&cpu)
            .expect("bind resave");
        assert_eq!(
            rooted.pos as usize,
            A_LEN + SUFFIX.len(),
            "K={k}: resave position"
        );
        println!(
            "qwen4exp K={k}: {A_LEN} tokens saved and reloaded, {} suffix tokens bit-equal",
            SUFFIX.len()
        );
    }
}

// covers S19-R104
#[test]
fn a_qwen35moe_session_reloads_bit_for_bit_at_every_split() {
    let Some(gpu) = gpu_or_skip("a_qwen35moe_session_reloads_bit_for_bit_at_every_split") else {
        return;
    };
    let set = set35(&cfg35());
    let cpu = Qwen35Moe::load(&set).expect("cpu qwen35moe");
    let a: Vec<u32> = (1..=A_LEN as u32).collect();
    for k in 0..=LAYERS {
        let mut live = load35(&gpu, &set, k);
        let mut logits = Vec::new();
        for &t in &a {
            logits = live.step_logits(t).expect("feed A").1;
        }
        let bytes = live.slot_bytes(&logits).expect("slot bytes");
        let bound = Slot::decode(&bytes, &set.model_id().to_string())
            .expect("decode")
            .into_qwen35(&cpu)
            .expect("bind to the CPU model");
        assert_eq!(bound.pos as usize, A_LEN, "K={k}: bound position");
        let mut back = load35(&gpu, &set, k);
        let (ids, stored) = back.load_slot(&bytes).expect("load slot");
        assert_eq!(ids, a, "K={k}: restored ids");
        assert_eq!(bits(&stored), bits(&logits), "K={k}: stored logits");
        assert_eq!(back.positions(), A_LEN, "K={k}: restored position");
        assert_eq!(back.history(), &a[..], "K={k}: restored history");
        let mut live_logits = Vec::new();
        let mut back_logits = Vec::new();
        for &t in &SUFFIX {
            live_logits = live.step_logits(t).expect("live").1;
            back_logits = back.step_logits(t).expect("reloaded").1;
        }
        assert_eq!(
            bits(&back_logits),
            bits(&live_logits),
            "K={k}: the reloaded session differs from the live one"
        );
        let again = back.slot_bytes(&back_logits).expect("resave");
        let mut back2 = load35(&gpu, &set, k);
        let (ids2, _) = back2.load_slot(&again).expect("load the resave");
        assert_eq!(ids2.len(), A_LEN + SUFFIX.len(), "K={k}: resave ids");
        println!(
            "qwen35moe K={k}: {A_LEN} tokens saved and reloaded, {} suffix tokens bit-equal",
            SUFFIX.len()
        );
    }
}

// covers S19-R104
#[test]
fn a_foreign_or_damaged_slot_is_refused_and_changes_nothing() {
    let Some(gpu) = gpu_or_skip("a_foreign_or_damaged_slot_is_refused_and_changes_nothing") else {
        return;
    };
    let set = set_of(&cfg4());
    let mut e = load4(&gpu, &set, 2);
    for &t in &[1u32, 2, 3] {
        e.step_logits(t).expect("feed");
    }
    let before = e.positions();
    // bytes that are not a slot at all
    for bad in [&b"not a slot"[..], &[]] {
        let err = e.load_slot(bad).expect_err("garbage");
        assert!(
            matches!(err, EngineError::Gpu(GpuError::Unsupported(_))),
            "{err:?}"
        );
    }
    // a valid slot of another model (three layers: a different model id) and a damaged copy of a good one
    let other = set_of(&Cfg4 {
        n_layer: 3,
        ..cfg4()
    });
    let mut o = load4(&gpu, &other, 2);
    let mut logits = Vec::new();
    for &t in &[4u32, 5] {
        logits = o.step_logits(t).expect("feed other").1;
    }
    let foreign = o.slot_bytes(&logits).expect("other slot");
    let mut damaged = {
        let mut m = load4(&gpu, &set, 2);
        let mut l = Vec::new();
        for &t in &[6u32, 7] {
            l = m.step_logits(t).expect("feed m").1;
        }
        m.slot_bytes(&l).expect("own slot")
    };
    let n = damaged.len();
    damaged[n / 2] ^= 1;
    for bytes in [&foreign, &damaged] {
        let err = e.load_slot(bytes).expect_err("refused");
        assert!(
            matches!(err, EngineError::Gpu(GpuError::Unsupported(_))),
            "{err:?}"
        );
        assert_eq!(e.positions(), before, "a refused slot changes nothing");
    }
    // a slot of the other architecture is refused by its kind byte
    let set35 = set35(&cfg35());
    let mut m35 = load35(&gpu, &set35, 2);
    let mut l35 = Vec::new();
    for &t in &[8u32, 9] {
        l35 = m35.step_logits(t).expect("feed 35").1;
    }
    let foreign_kind = m35.slot_bytes(&l35).expect("qwen35 slot");
    let err = e.load_slot(&foreign_kind).expect_err("kind");
    assert!(
        matches!(err, EngineError::Gpu(GpuError::Unsupported(_))),
        "{err:?}"
    );
    // and the engine still works
    let (_, logits) = e.step_logits(7).expect("still usable");
    assert!(logits.iter().all(|v| v.is_finite()));
    println!("garbage, foreign, damaged and cross-kind slots refused; the sequence is untouched");
}
