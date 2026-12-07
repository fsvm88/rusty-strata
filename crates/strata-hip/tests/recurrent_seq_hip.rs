//! Sequence-state round trips of the recurrent HIP models (`qwen35moe`, `qwen4exp`): the state read back from the
//! device, encoded as a slot file, decoded and installed into a fresh model continues bit-for-bit (S19-R104 on HIP).
#![allow(missing_docs, dead_code)]

use common::device::{qwen4, qwen35};

mod common;
use common::hip_or_skip;
use qwen4::{Cfg4, Kinds4};
use qwen35::Cfg35;
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;
use strata_hip::model4::{HipQwen4, plan_layers};
use strata_hip::model35::HipQwen35;

const SEQ: [u32; 9] = [5, 17, 3, 90, 41, 41, 8, 63, 12];

// covers S19-R104
#[test]
fn qwen35moe_state_round_trips_through_a_slot() {
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-hip-seq35-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen35::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let id = set.model_id().to_string();
    let n = cfg.n_layer;
    for split in [1usize, n] {
        let mut a = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, split).unwrap();
        let rows: Vec<Vec<f32>> = SEQ.iter().map(|&t| a.forward(t).unwrap()).collect();
        let mut pf = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, split).unwrap();
        assert!(
            pf.token_batched(),
            "the fixture must take the token-batched path"
        );
        assert!(
            pf.token_batched(),
            "the fixture must take the token-batched path"
        );
        pf.prefill(&SEQ[..8]).unwrap();
        assert_eq!(
            pf.forward(SEQ[8]).unwrap(),
            rows[8],
            "split {split}: prefill"
        );
        assert!(pf.prefill(&[1; 100]).is_err());
        let mut b = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, split).unwrap();
        for &t in &SEQ[..5] {
            b.forward(t).unwrap();
        }
        let st = b.slot_state().unwrap();
        let bytes = Slot::encode_qwen35(&id, &SEQ[..5], &st, &rows[4]);
        let slot = Slot::decode(&bytes, &id).unwrap();
        assert_eq!(slot.logits, rows[4]);
        let restored = slot.into_qwen35(b.cpu()).expect("shape");
        let mut c = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, split).unwrap();
        // dirty the target first: the install must replace the whole state
        for &t in &SEQ[..3] {
            c.forward(t + 1).unwrap();
        }
        c.install_slot_state(restored).unwrap();
        assert_eq!(c.position(), 5);
        for (i, &t) in SEQ[5..].iter().enumerate() {
            assert_eq!(
                c.forward(t).unwrap(),
                rows[5 + i],
                "split {split}: row {}",
                5 + i
            );
        }
    }
    let _ = std::fs::remove_file(&p);
}

// covers S19-R104
#[test]
fn qwen4exp_state_round_trips_through_a_slot() {
    if hip_or_skip().is_none() {
        return;
    }
    // PLE layer and a QSA indexer with a 7-cell dense width: the slot carries PLE history and indexer keys, and the
    // continuation crosses the first sparse selection
    let cfg = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 4,
        index_tensors: true,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-hip-seq4-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let id = set.model_id().to_string();
    let full = plan_layers(&set, 16, u64::MAX / 2).unwrap();
    assert!(full.iter().all(|&b| b));
    let mut partial = full.clone();
    for m in partial.iter_mut().skip(2) {
        *m = false;
    }
    for (name, mask) in [("all", full), ("first two", partial)] {
        let mut a = HipQwen4::load_split(Hip::open().unwrap(), &set, 16, &mask).unwrap();
        let rows: Vec<Vec<f32>> = SEQ.iter().map(|&t| a.forward(t).unwrap()).collect();
        let mut pf = HipQwen4::load_split(Hip::open().unwrap(), &set, 16, &mask).unwrap();
        pf.prefill(&SEQ[..8]).unwrap();
        assert_eq!(pf.forward(SEQ[8]).unwrap(), rows[8], "{name}: prefill");
        assert!(pf.prefill(&[1; 100]).is_err());
        let mut b = HipQwen4::load_split(Hip::open().unwrap(), &set, 16, &mask).unwrap();
        for (i, &t) in SEQ[..5].iter().enumerate() {
            assert_eq!(
                b.forward(t).unwrap(),
                rows[i],
                "{name}: a second run is deterministic (row {i})"
            );
        }
        b.reset().unwrap();
        for &t in &SEQ[..5] {
            b.forward(t).unwrap();
        }
        let st = b.slot_state().unwrap();
        let bytes = Slot::encode_qwen4(&id, &SEQ[..5], &st, &rows[4]);
        let slot = Slot::decode(&bytes, &id).unwrap();
        assert_eq!(slot.logits, rows[4]);
        let restored = slot.into_qwen4(b.cpu()).expect("shape");
        let mut c = HipQwen4::load_split(Hip::open().unwrap(), &set, 16, &mask).unwrap();
        for &t in &SEQ[..3] {
            c.forward(t + 1).unwrap();
        }
        c.install_slot_state(restored).unwrap();
        assert_eq!(c.position(), 5);
        for (i, &t) in SEQ[5..].iter().enumerate() {
            assert_eq!(c.forward(t).unwrap(), rows[5 + i], "{name}: row {}", 5 + i);
        }
    }
    let _ = std::fs::remove_file(&p);
}

/// A store's tag and bit patterns, as [`store_bits`] gives them.
type Bits = (u8, Vec<u32>);

/// One side of a cache as its storage tag and bit patterns (values, then scales; a 4-bit store's row length first).
fn store_bits(s: &strata_engine::attention::KvStore) -> Bits {
    use strata_engine::attention::KvStore;
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    match s {
        KvStore::F32(v) => (0, bits(v)),
        KvStore::F16(v) => (1, v.iter().map(|&x| u32::from(x)).collect()),
        KvStore::Int8 { q, scales } => (
            2,
            q.iter()
                .map(|&x| u32::from(x as u8))
                .chain(bits(scales))
                .collect(),
        ),
        KvStore::Q4 { q, scales, row_len } => (
            3,
            std::iter::once(*row_len as u32)
                .chain(q.iter().map(|&x| u32::from(x)))
                .chain(bits(scales))
                .collect(),
        ),
    }
}

// covers S19-R126
#[test]
fn a_packed_qwen4exp_cache_round_trips_through_a_slot_as_stored() {
    use strata_engine::attention::KvFormat;
    use strata_engine::model::LayerState;
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 4,
        index_tensors: true,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-hip-seq4p-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let id = set.model_id().to_string();
    let full = plan_layers(&set, 16, u64::MAX / 2).unwrap();
    let mut partial = full.clone();
    for m in partial.iter_mut().skip(2) {
        *m = false;
    }
    let stores = |st: &strata_engine::model4::SeqState4| -> Vec<(KvFormat, Bits, Bits)> {
        st.layers
            .iter()
            .filter_map(|l| match l {
                LayerState::Attn(c) => Some((c.format, store_bits(&c.k), store_bits(&c.v))),
                _ => None,
            })
            .collect()
    };
    for (fmt, codes) in [
        (KvFormat::F16, (1, 1)),
        (KvFormat::Int8, (2, 2)),
        (KvFormat::Q4, (3, 3)),
        (KvFormat::K8V4, (2, 3)),
    ] {
        for (name, mask) in [("all", &full), ("first two", &partial)] {
            let mk = || {
                let hip = Hip::open().unwrap();
                hip.set_kv_format(codes.0, codes.1);
                HipQwen4::load_split(hip, &set, 16, mask).unwrap()
            };
            let mut a = mk();
            let rows: Vec<Vec<f32>> = SEQ.iter().map(|&t| a.forward(t).unwrap()).collect();
            let mut b = mk();
            for &t in &SEQ[..5] {
                b.forward(t).unwrap();
            }
            let st = b.slot_state().unwrap();
            let saved = stores(&st);
            assert!(!saved.is_empty(), "the fixture has attention layers");
            // every attention layer, device or CPU tail, carries the cache in its own packing
            for (l, (f, _, _)) in saved.iter().enumerate() {
                assert_eq!(
                    *f, fmt,
                    "{fmt:?} {name}: attention layer {l} is kept as stored"
                );
            }
            let bytes = Slot::encode_qwen4(&id, &SEQ[..5], &st, &rows[4]);
            let restored = Slot::decode(&bytes, &id)
                .unwrap()
                .into_qwen4(b.cpu())
                .expect("shape");
            let mut c = mk();
            for &t in &SEQ[..3] {
                c.forward(t + 1).unwrap();
            }
            c.install_slot_state(restored).unwrap();
            assert_eq!(c.position(), 5);
            // the restored caches hold the bytes that were saved, and the continuation is the uninterrupted one
            assert!(
                stores(&c.slot_state().unwrap()) == saved,
                "{fmt:?} {name}: the caches round-trip bit for bit"
            );
            for (i, &t) in SEQ[5..].iter().enumerate() {
                assert_eq!(
                    c.forward(t).unwrap(),
                    rows[5 + i],
                    "{fmt:?} {name}: row {}",
                    5 + i
                );
            }
        }
    }
    let _ = std::fs::remove_file(&p);
}

// covers S23-R010
/// The per-token phases of the split `qwen35moe` step (S23-R010): one device layer and the CPU tail give a timed device
/// phase, a timed CPU-layer phase and a timed head; the take clears them. Timing has no numeric effect.
#[test]
fn qwen35moe_split_step_reports_its_device_and_cpu_phases() {
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-hip-phase35-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen35::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let mut m = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, 1).unwrap();
    assert!(m.device_layers() == 1 && m.device_layers() < cfg.n_layer);
    for &t in &SEQ[..4] {
        m.forward(t).unwrap();
    }
    let ph = m.take_phase_secs();
    assert_eq!(
        ph[0], 0.0,
        "the embedding is inside the device phase: {ph:?}"
    );
    assert!(ph[1] > 0.0 && ph[2] > 0.0 && ph[3] > 0.0, "{ph:?}");
    assert_eq!(m.take_phase_secs(), [0.0; 4], "the take clears the phases");
    let _ = std::fs::remove_file(&p);
}

// covers S23-R010
/// The per-token phases of `qwen4exp` on HIP (S23-R010): an interleaved mask (device, CPU, device, CPU) times its CPU
/// runs and its device runs, the device head sits in `layers_device`, and a whole-model device step (the token-batched
/// path) times `layers_device` alone. The take clears them. Timing has no numeric effect.
#[test]
fn qwen4exp_split_step_reports_its_device_and_cpu_phases() {
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg4::base(43, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-hip-phase4-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let interleaved = [true, false, true, false];
    let mut m = HipQwen4::load_split(Hip::open().unwrap(), &set, 16, &interleaved).unwrap();
    assert_eq!(m.device_layers(), 2, "the mask is the device plan");
    assert!(!m.token_batched(), "CPU layers take the one-token path");
    for &t in &SEQ[..4] {
        m.forward(t).unwrap();
    }
    let ph = m.take_phase_secs();
    assert_eq!(
        ph[0], 0.0,
        "the embedding is inside the device phase: {ph:?}"
    );
    assert!(ph[1] > 0.0 && ph[2] > 0.0, "{ph:?}");
    assert_eq!(ph[3], 0.0, "the head is on the device: {ph:?}");
    assert_eq!(m.take_phase_secs(), [0.0; 4], "the take clears the phases");

    let all = plan_layers(&set, 16, u64::MAX / 2).unwrap();
    let mut d = HipQwen4::load_split(Hip::open().unwrap(), &set, 16, &all).unwrap();
    assert!(
        d.token_batched(),
        "the whole model on the device takes the token-batched path"
    );
    for &t in &SEQ[..4] {
        d.forward(t).unwrap();
    }
    let ph = d.take_phase_secs();
    assert!(ph[1] > 0.0, "{ph:?}");
    assert_eq!(ph[2], 0.0, "no CPU layer ran: {ph:?}");
    assert_eq!(ph[3], 0.0, "{ph:?}");
    let _ = std::fs::remove_file(&p);
}

// covers S23-R018
/// The routed-expert counts of the two recurrent families under an expert budget (S23-R018): every layer on the device,
/// layer 0's gate and up resident and the rest in host memory, so layer 0 is a miss (a mixed layer) and every later
/// layer is a miss. The expected counts come from the file's tensor sizes; the prompt and the decode rows both count.
#[test]
fn qwen4exp_and_qwen35moe_count_their_routed_uses_under_an_expert_budget() {
    if hip_or_skip().is_none() {
        return;
    }
    let rows_of = |tokens: &[u32]| tokens.len() as u64;
    let tensor = |set: &GgufSet, il: usize| -> [u64; 3] {
        ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].map(|t| {
            set.tensor_data(&format!("blk.{il}.{t}.weight"))
                .expect("expert tensor")
                .len() as u64
        })
    };
    // misses: every row, every layer, `used` uses; read bytes: the host matrices' expert slices (all three per layer
    // but layer 0's gate and up)
    let want = |bytes: &[[u64; 3]], ne: u64, used: u64, rows: u64| {
        let mut read = 0u64;
        for (il, b) in bytes.iter().enumerate() {
            let host: [bool; 3] = if il == 0 {
                [false, false, true]
            } else {
                [true; 3]
            };
            for i in 0..3 {
                if host[i] {
                    read += rows * used * (b[i] / ne);
                }
            }
        }
        strata_hip::ExpertStats {
            hits: 0,
            misses: rows * used * bytes.len() as u64,
            read_bytes: read,
        }
    };
    // qwen4exp: the whole model on the device
    let cfg = Cfg4::base(44, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-hip-experts4-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let bytes: Vec<[u64; 3]> = (0..cfg.n_layer).map(|il| tensor(&set, il)).collect();
    let hip = Hip::open().unwrap();
    hip.set_expert_vram_budget(bytes[0][0] + bytes[0][1]);
    let all = plan_layers(&set, 16, u64::MAX / 2).unwrap();
    let mut a = HipQwen4::load_split(hip, &set, 16, &all).unwrap();
    a.prefill(&SEQ[..3]).unwrap();
    a.forward(SEQ[3]).unwrap();
    let rows = rows_of(&SEQ[..4]);
    assert_eq!(
        a.take_expert_stats(),
        Some(want(&bytes, cfg.ne as u64, cfg.k as u64, rows)),
        "qwen4exp"
    );
    assert_eq!(a.take_expert_stats(), Some(Default::default()));
    let _ = std::fs::remove_file(&p);

    // qwen35moe: the whole model on the device, the same placement
    let cfg = Cfg35::base(45, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-hip-experts35-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen35::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let bytes: Vec<[u64; 3]> = (0..cfg.n_layer).map(|il| tensor(&set, il)).collect();
    let hip = Hip::open().unwrap();
    hip.set_expert_vram_budget(bytes[0][0] + bytes[0][1]);
    let mut b = HipQwen35::load_split(hip, &set, 16, cfg.n_layer).unwrap();
    b.prefill(&SEQ[..3]).unwrap();
    b.forward(SEQ[3]).unwrap();
    assert_eq!(
        b.take_expert_stats(),
        Some(want(&bytes, cfg.ne as u64, cfg.k as u64, rows)),
        "qwen35moe"
    );
    let _ = std::fs::remove_file(&p);
}

// covers S11-R013
#[test]
fn qwen35moe_cpu_tail_layers_see_the_right_positions() {
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-hip-pos35-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen35::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let cpu = strata_engine::model::Qwen35Moe::load(&set).expect("cpu qwen35");
    let mut st = cpu.new_state();
    let want: Vec<Vec<f32>> = SEQ
        .iter()
        .map(|&t| cpu.forward(&mut st, t, None).unwrap())
        .collect();
    // a CPU tail from layer 1: its attention layer rotates by the position the HIP model must advance
    let mut m = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, 1).unwrap();
    let mut worst = 0f32;
    for (i, &t) in SEQ.iter().enumerate() {
        let got = m.forward(t).unwrap();
        let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        for (&g, &w) in got.iter().zip(&want[i]) {
            worst = worst.max((g - w).abs() / scale);
        }
    }
    eprintln!("qwen35moe split 1, worst relative {worst:e}");
    assert!(worst < 5e-2, "worst relative {worst:e}");
    let _ = std::fs::remove_file(&p);
}

// covers S20
#[test]
fn rope_scaling_on_the_recurrent_models_matches_the_cpu_engine() {
    use strata_engine::rope::{RopeScalingArgs, RopeScalingType};
    if hip_or_skip().is_none() {
        return;
    }
    let args = RopeScalingArgs {
        kind: Some(RopeScalingType::Yarn),
        factor: Some(8.0),
        orig_ctx: Some(8.0),
        ..RopeScalingArgs::default()
    };
    // qwen35moe, with and without the imrope sections
    for sections in [None, Some([2u32, 1, 1, 0])] {
        let mut cfg = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
        cfg.sections = sections;
        let p = std::env::temp_dir().join(format!(
            "strata-hip-rope35-{}-{}.gguf",
            sections.is_some(),
            std::process::id()
        ));
        std::fs::write(&p, qwen35::write(&cfg)).unwrap();
        let set = GgufSet::open(&p).unwrap();
        let mut cpu = strata_engine::model::Qwen35Moe::load(&set).unwrap();
        cpu.set_rope_scaling(args.resolve(&cpu.rope_scaling()).unwrap())
            .unwrap();
        let mut st = cpu.new_state();
        let hip = Hip::open().unwrap();
        hip.set_rope_args(Some(args));
        let mut m = HipQwen35::load_split(hip, &set, 16, cfg.n_layer).unwrap();
        let mut worst = 0f32;
        for &t in &SEQ {
            let want = cpu.forward(&mut st, t, None).unwrap();
            let got = m.forward(t).unwrap();
            let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            for (&g, &w) in got.iter().zip(&want) {
                worst = worst.max((g - w).abs() / scale);
            }
        }
        eprintln!("qwen35moe yarn, sections {sections:?}: worst relative {worst:e}");
        assert!(
            worst < 1e-3,
            "qwen35moe yarn sections {sections:?}: {worst:e}"
        );
        let _ = std::fs::remove_file(&p);
    }
    // qwen4exp (its own imrope sections come from the fixture), unscaled and scaled: the unscaled gap is the model's own
    // (BF16 hyper-connections, libm in the gates), so the scaled gap must not exceed it by more than noise
    let cfg = Cfg4::base(81, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-hip-rope4-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let mut gaps = Vec::new();
    let mut hip_last = Vec::new();
    for scaled in [false, true] {
        let mut cpu = strata_engine::model4::Qwen4Exp::load(&set).unwrap();
        let hip = Hip::open().unwrap();
        if scaled {
            cpu.set_rope_scaling(args.resolve(&cpu.rope_scaling()).unwrap())
                .unwrap();
            hip.set_rope_args(Some(args));
        }
        let mut st = cpu.new_state();
        let mask = plan_layers(&set, 16, u64::MAX / 2).unwrap();
        let mut m = HipQwen4::load_split(hip, &set, 16, &mask).unwrap();
        let mut worst = 0f32;
        let mut last = Vec::new();
        for &t in &SEQ {
            let want = cpu.forward(&mut st, t, None).unwrap();
            let got = m.forward(t).unwrap();
            let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            for (&g, &w) in got.iter().zip(&want) {
                worst = worst.max((g - w).abs() / scale);
            }
            last = got;
        }
        gaps.push(worst);
        hip_last.push(last);
    }
    eprintln!(
        "qwen4exp worst relative: unscaled {:e}, yarn {:e}",
        gaps[0], gaps[1]
    );
    assert_eq!(
        gaps,
        [0.0, 0.0],
        "qwen4exp is bit-identical to the CPU engine, unscaled and under YaRN"
    );
    let _ = std::fs::remove_file(&p);
}

// covers S19-R107
#[test]
fn qwen4exp_token_batched_chunks_equal_the_one_token_path() {
    if hip_or_skip().is_none() {
        return;
    }
    // PLE layer, a QSA indexer whose dense range (19 cells) covers the whole run, hyper-connections, delta-net and
    // gated attention: every part of the chunk path. `forward_residual` is the one-token path (the reference here).
    let cfg = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 16,
        index_tensors: true,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-hip-chunk4-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let mask = plan_layers(&set, 24, u64::MAX / 2).unwrap();
    let toks: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 12, 77, 20, 33];
    let mut one = HipQwen4::load_split(Hip::open().unwrap(), &set, 24, &mask).unwrap();
    assert!(
        one.token_batched(),
        "the fixture must take the token-batched path"
    );
    let rows: Vec<Vec<f32>> = toks
        .iter()
        .map(|&t| one.forward_residual(t).unwrap().0)
        .collect();
    for chunk in [1usize, 3, 5, 11] {
        let mut m = HipQwen4::load_split(Hip::open().unwrap(), &set, 24, &mask).unwrap();
        let mut at = 0;
        while at + chunk < toks.len() {
            m.prefill(&toks[at..at + chunk]).unwrap();
            at += chunk;
        }
        for (i, &t) in toks[at..].iter().enumerate() {
            assert_eq!(
                m.forward(t).unwrap(),
                rows[at + i],
                "chunk {chunk}: row {}",
                at + i
            );
        }
    }
    // a slot taken mid-chunk-run restores to the same continuation
    let mut a = HipQwen4::load_split(Hip::open().unwrap(), &set, 24, &mask).unwrap();
    a.prefill(&toks[..7]).unwrap();
    let st = a.slot_state().unwrap();
    let mut b = HipQwen4::load_split(Hip::open().unwrap(), &set, 24, &mask).unwrap();
    b.install_slot_state(st).unwrap();
    for (i, &t) in toks[7..].iter().enumerate() {
        assert_eq!(b.forward(t).unwrap(), rows[7 + i], "restored row {}", 7 + i);
    }
    let _ = std::fs::remove_file(&p);
}

// covers S11-R017
#[test]
fn a_fast_mode_qwen4exp_prompt_chunk_runs_the_grouped_experts_within_tolerance_of_the_one_token_path()
 {
    // ADR 0034: in fast mode a `qwen4exp` model whose every chunk-path matrix has a row-batched fast kernel takes prompt chunks of up to 256
    // rows through the grouped expert launch (i-quant and Q2_0 experts here). A 17-token prompt (one chunk over the 16-row limit) and the two
    // tokens after it stay within tolerance of the one-token path, with PLE, the QSA indexer (whose dense range covers the 19 cells),
    // hyper-connections, delta-net and gated attention.
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 16,
        index_tensors: true,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-hip-grp4-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let mask = plan_layers(&set, 24, u64::MAX / 2).unwrap();
    let toks: Vec<u32> = (0..19).map(|i| (i * 7 + 3) % 90).collect();
    let fast = || {
        let hip = Hip::open().unwrap();
        hip.set_fast_matvec(true);
        HipQwen4::load_split(hip, &set, 24, &mask).unwrap()
    };
    let mut one = fast();
    let rows: Vec<Vec<f32>> = toks.iter().map(|&t| one.forward(t).unwrap()).collect();
    let mut m = fast();
    assert!(m.chunk_capacity() > 16, "the grouped path is not on");
    m.prefill(&toks[..17]).unwrap();
    for i in 17..19 {
        let got = m.forward(toks[i]).unwrap();
        let scale = rows[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        let worst = got
            .iter()
            .zip(&rows[i])
            .map(|(g, w)| (g - w).abs() / scale)
            .fold(0f32, f32::max);
        eprintln!("grouped qwen4exp row {i}: worst relative {worst:e}");
        assert!(worst < 1e-1, "row {i}: worst relative {worst:e}");
    }
    // A verify window (S19-R115): the all-rows head and the n > 1 grouped launch, compared with the one-token path.
    let mut win_model = fast();
    let nv = rows[0].len();
    let win = win_model.window(&toks[..5]).unwrap();
    assert_eq!(win.len(), 5 * nv);
    for i in 0..5 {
        let scale = rows[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        let worst = win[i * nv..(i + 1) * nv]
            .iter()
            .zip(&rows[i])
            .map(|(g, w)| (g - w).abs() / scale)
            .fold(0f32, f32::max);
        eprintln!("qwen4exp window row {i}: worst relative {worst:e}");
        assert!(worst < 1e-1, "window row {i}: worst relative {worst:e}");
    }
    let _ = std::fs::remove_file(&p);
}

// covers S07-R004
#[test]
fn the_recurrent_models_at_every_kv_format_match_the_cpu_engine() {
    use strata_engine::attention::KvFormat;
    if hip_or_skip().is_none() {
        return;
    }
    let cfg35 = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let p35 = std::env::temp_dir().join(format!("strata-hip-kv35-{}.gguf", std::process::id()));
    std::fs::write(&p35, qwen35::write(&cfg35)).unwrap();
    let set35 = GgufSet::open(&p35).unwrap();
    // PLE layer and an indexer whose dense range covers the run: the format is what is compared, not the sparse selection
    let cfg4 = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 16,
        index_tensors: true,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    };
    let p4 = std::env::temp_dir().join(format!("strata-hip-kv4-{}.gguf", std::process::id()));
    std::fs::write(&p4, qwen4::write(&cfg4)).unwrap();
    let set4 = GgufSet::open(&p4).unwrap();
    for (fmt, codes) in [
        (KvFormat::F32, (0, 0)),
        (KvFormat::F16, (1, 1)),
        (KvFormat::Int8, (2, 2)),
        (KvFormat::Q4, (3, 3)),
        (KvFormat::K8V4, (2, 3)),
    ] {
        // qwen35moe: split 1 (a CPU tail on the same format) and whole
        for split in [1usize, cfg35.n_layer] {
            let cpu = strata_engine::model::Qwen35Moe::load(&set35).unwrap();
            let mut st = cpu.new_state_with(fmt);
            let hip = Hip::open().unwrap();
            hip.set_kv_format(codes.0, codes.1);
            let mut m = HipQwen35::load_split(hip, &set35, 16, split).unwrap();
            for (i, &t) in SEQ.iter().enumerate() {
                let want = cpu.forward(&mut st, t, None).unwrap();
                assert_eq!(
                    m.forward(t).unwrap(),
                    want,
                    "qwen35moe {fmt:?} split {split}: row {i}"
                );
            }
        }
        // qwen4exp: the whole model, bit for bit against the CPU engine
        let cpu = strata_engine::model4::Qwen4Exp::load(&set4).unwrap();
        let mut st = cpu.new_state_with(fmt);
        let mask = plan_layers(&set4, 16, u64::MAX / 2).unwrap();
        let mk = || {
            let hip = Hip::open().unwrap();
            hip.set_kv_format(codes.0, codes.1);
            HipQwen4::load_split(hip, &set4, 16, &mask).unwrap()
        };
        let mut m = mk();
        for (i, &t) in SEQ.iter().enumerate() {
            let want = cpu.forward(&mut st, t, None).unwrap();
            assert_eq!(m.forward(t).unwrap(), want, "qwen4exp {fmt:?}: row {i}");
        }
        // the token-batched path agrees with the one-token path at this format too
        let (mut a, mut b) = (mk(), mk());
        let rows: Vec<Vec<f32>> = SEQ
            .iter()
            .map(|&t| a.forward_residual(t).unwrap().0)
            .collect();
        b.prefill(&SEQ[..8]).unwrap();
        assert_eq!(
            b.forward(SEQ[8]).unwrap(),
            rows[8],
            "qwen4exp {fmt:?}: chunk vs one-token"
        );
    }
    let _ = std::fs::remove_file(&p35);
    let _ = std::fs::remove_file(&p4);
}

/// The expected KV halves from the CPU engine's own per-layer bytes (the rule of `SeqState4::kv_bytes`): the device
/// layers (`mask[l]`) and the CPU layers, each present only when such a layer exists.
fn cpu_halves(
    layers: &[strata_engine::model::LayerState],
    mask: &[bool],
) -> (Option<u64>, Option<u64>) {
    use strata_engine::model::LayerState;
    let per = |l: &LayerState| match l {
        LayerState::Attn(c) => c.bytes() as u64,
        LayerState::Linear(_) | LayerState::Dsv4(_) | LayerState::Dsv41(_) => 0,
    };
    let (mut dev, mut host) = (0u64, 0u64);
    for (l, &on_device) in layers.iter().zip(mask) {
        if on_device {
            dev += per(l);
        } else {
            host += per(l);
        }
    }
    let n_dev = mask.iter().filter(|&&m| m).count();
    (
        (n_dev > 0).then_some(dev),
        (n_dev < mask.len()).then_some(host),
    )
}

// covers S23-R018
/// `kv_usage` on HIP is the CPU engine's attention KV split by the device layers, at every position of a 9-token run and
/// in all five KV formats. The qwen35moe split runs `1..=4`; the qwen4exp masks are interleaved, one attention layer on
/// each side, both attention layers on the device, and the whole model. The qwen4exp file is sparse (ratio 4, so
/// positions 5 and 9 separate `pos / ratio` complete blocks from a rounded-up count) and carries a PLE block. The
/// whole-model prefill (the token-batched path) gives the same count as the one-token run.
#[test]
fn the_hip_recurrent_kv_bytes_by_place_are_the_cpu_cells_split_by_layer() {
    use strata_engine::attention::KvFormat;
    use strata_engine::model::Qwen35Moe;
    use strata_engine::model4::Qwen4Exp;
    if hip_or_skip().is_none() {
        return;
    }
    let cfg35 = Cfg35::base(41, Kinds4::a(), GgmlType::Bf16);
    let p35 = std::env::temp_dir().join(format!("strata-hip-kvb35-{}.gguf", std::process::id()));
    std::fs::write(&p35, qwen35::write(&cfg35)).unwrap();
    let set35 = GgufSet::open(&p35).unwrap();
    let cfg4 = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 16,
        index_tensors: true,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    };
    let p4 = std::env::temp_dir().join(format!("strata-hip-kvb4-{}.gguf", std::process::id()));
    std::fs::write(&p4, qwen4::write(&cfg4)).unwrap();
    let set4 = GgufSet::open(&p4).unwrap();
    let masks4: [[bool; 4]; 5] = [
        [true, false, true, false],
        [false, true, false, true],
        [true, true, false, false],
        [false, false, true, true],
        [true, true, true, true],
    ];
    for (fmt, codes) in [
        (KvFormat::F32, (0, 0)),
        (KvFormat::F16, (1, 1)),
        (KvFormat::Int8, (2, 2)),
        (KvFormat::Q4, (3, 3)),
        (KvFormat::K8V4, (2, 3)),
    ] {
        for split in 1..=cfg35.n_layer {
            let cpu = Qwen35Moe::load(&set35).unwrap();
            let mut st = cpu.new_state_with(fmt);
            let hip = Hip::open().unwrap();
            hip.set_kv_format(codes.0, codes.1);
            let mut m = HipQwen35::load_split(hip, &set35, 16, split).unwrap();
            let mask: Vec<bool> = (0..cfg35.n_layer).map(|l| l < split).collect();
            for (i, &t) in SEQ.iter().enumerate() {
                cpu.forward(&mut st, t, None).unwrap();
                m.forward(t).unwrap();
                let (dev, host) = cpu_halves(&st.layers, &mask);
                let got = m.kv_usage();
                assert_eq!(
                    got.device, dev,
                    "qwen35moe {fmt:?} split {split} row {i}: device"
                );
                assert_eq!(
                    got.host, host,
                    "qwen35moe {fmt:?} split {split} row {i}: host"
                );
            }
        }
        let cpu = Qwen4Exp::load(&set4).unwrap();
        for mask in masks4 {
            let mk = || {
                let hip = Hip::open().unwrap();
                hip.set_kv_format(codes.0, codes.1);
                HipQwen4::load_split(hip, &set4, 16, &mask).unwrap()
            };
            let mut m = mk();
            let mut st = cpu.new_state_with(fmt);
            for (i, &t) in SEQ.iter().enumerate() {
                cpu.forward(&mut st, t, None).unwrap();
                m.forward(t).unwrap();
                let (dev, host) = cpu_halves(&st.layers, &mask);
                let got = m.kv_usage();
                assert_eq!(
                    got.device, dev,
                    "qwen4exp {fmt:?} mask {mask:?} row {i}: device"
                );
                assert_eq!(
                    got.host, host,
                    "qwen4exp {fmt:?} mask {mask:?} row {i}: host"
                );
            }
        }
        // the whole model through the token-batched prefill: the same cells as the one-token run after 8 tokens
        let all = [true; 4];
        let mut d = {
            let hip = Hip::open().unwrap();
            hip.set_kv_format(codes.0, codes.1);
            HipQwen4::load_split(hip, &set4, 16, &all).unwrap()
        };
        d.prefill(&SEQ[..8]).unwrap();
        let mut st = cpu.new_state_with(fmt);
        for &t in &SEQ[..8] {
            cpu.forward(&mut st, t, None).unwrap();
        }
        let (dev, host) = cpu_halves(&st.layers, &all);
        assert_eq!(d.kv_usage().device, dev, "qwen4exp {fmt:?} prefill: device");
        assert_eq!(d.kv_usage().host, host, "qwen4exp {fmt:?} prefill: host");
    }
    let _ = std::fs::remove_file(&p35);
    let _ = std::fs::remove_file(&p4);
}

// covers S17-R008
#[test]
fn a_dense_qwen35_runs_on_the_device_and_matches_the_cpu_engine() {
    // queue item Q1b: the dense `qwen35` FFN is the one routed "expert" of the layer (zero router), no shared expert;
    // whole model on the device, then a CPU tail from layer 1
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg35 {
        dense: true,
        ..Cfg35::base(43, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-hip-dense35-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen35::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let cpu = strata_engine::model::Qwen35Moe::load(&set).expect("cpu dense qwen35");
    let mut st = cpu.new_state();
    let want: Vec<Vec<f32>> = SEQ
        .iter()
        .map(|&t| cpu.forward(&mut st, t, None).unwrap())
        .collect();
    for split in [cfg.n_layer, 1] {
        let mut m = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, split).unwrap();
        let mut worst = 0f32;
        for (i, &t) in SEQ.iter().enumerate() {
            let got = m.forward(t).unwrap();
            let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            for (&g, &w) in got.iter().zip(&want[i]) {
                worst = worst.max((g - w).abs() / scale);
            }
        }
        eprintln!("dense qwen35 split {split}, worst relative {worst:e}");
        assert!(worst < 5e-2, "split {split}: worst relative {worst:e}");
    }
    let _ = std::fs::remove_file(&p);
}

// covers S11-R013
#[test]
fn a_128_wide_gdn_head_through_the_batched_prefill_matches_the_cpu_engine_bit_for_bit() {
    // the register-resident delta kernel (ADR 0030 follow-up) serves 128-wide heads, the real Qwen3.5 shape; the rest of
    // the fixtures use 32. Whole model on the device, a 7-token prefill (the rows kernel), then one decode step.
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg35 {
        state: 128,
        groups: 2,
        nv: 4,
        dense: true,
        ..Cfg35::base(47, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-hip-gdn128-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen35::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let cpu = strata_engine::model::Qwen35Moe::load(&set).expect("cpu");
    let mut st = cpu.new_state();
    let mut want = Vec::new();
    for &t in &SEQ[..8] {
        want = cpu.forward(&mut st, t, None).unwrap();
    }
    let mut m = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, cfg.n_layer).unwrap();
    m.prefill(&SEQ[..7]).unwrap();
    let got = m.forward(SEQ[7]).unwrap();
    let bad = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(bad, 0, "{bad} logits differ from the CPU engine");
    let _ = std::fs::remove_file(&p);
}

// covers S11-R017
#[test]
fn a_fast_mode_qwen35moe_prompt_chunk_runs_the_grouped_experts_within_tolerance_of_the_cpu_engine()
{
    // ADR 0034: in fast mode a `qwen35moe` model whose matrices all have fast kernels takes prompt chunks of up to 256 rows through the
    // grouped expert launch (i-quant gate and up, Q6_K/Q8_0/Q4_K elsewhere); a 37-token prompt (one chunk over the 16-row limit) and the
    // tokens after it stay within tolerance of the CPU engine, whole model on the device and with a CPU tail.
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg35::base(47, Kinds4::b(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-hip-grp35-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen35::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let toks: Vec<u32> = (0..42).map(|i| (i * 7 + 3) % 90).collect();
    let cpu = strata_engine::model::Qwen35Moe::load(&set).expect("cpu qwen35moe");
    let mut st = cpu.new_state();
    let want: Vec<Vec<f32>> = toks
        .iter()
        .map(|&t| cpu.forward(&mut st, t, None).unwrap())
        .collect();
    for split in [cfg.n_layer, 1] {
        let hip = Hip::open().unwrap();
        hip.set_fast_matvec(true);
        let mut m = HipQwen35::load_split(hip, &set, 64, split).unwrap();
        assert!(
            m.chunk_capacity() > 16,
            "split {split}: the grouped path is not on"
        );
        m.prefill(&toks[..37]).unwrap();
        let mut worst = 0f32;
        for i in 37..42 {
            let got = m.forward(toks[i]).unwrap();
            let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            for (&g, &w) in got.iter().zip(&want[i]) {
                worst = worst.max((g - w).abs() / scale);
            }
        }
        eprintln!("grouped qwen35moe split {split}: worst relative {worst:e}");
        assert!(worst < 1e-1, "split {split}: worst relative {worst:e}");
    }
    let _ = std::fs::remove_file(&p);
}

// covers S11-R013
#[test]
fn a_wide_expert_ffn_fits_the_q8_scratch() {
    if hip_or_skip().is_none() {
        return;
    }
    // 1536 is wider than every other dimension the scratch used to be sized from (256 here): the base fixture cannot
    // see a q8 scratch that forgets the expert FFN width, this one writes past it without the fix
    let cfg = Cfg35 {
        ff: 1536,
        shff: 1536,
        ..Cfg35::base(43, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-hip-wide35-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen35::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let cpu = strata_engine::model::Qwen35Moe::load(&set).expect("cpu qwen35moe");
    let mut st = cpu.new_state();
    let want: Vec<Vec<f32>> = SEQ
        .iter()
        .map(|&t| cpu.forward(&mut st, t, None).unwrap())
        .collect();
    let mut m = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, cfg.n_layer).unwrap();
    let mut worst = 0f32;
    for (i, &t) in SEQ.iter().enumerate() {
        let got = m.forward(t).unwrap();
        let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        for (&g, &w) in got.iter().zip(&want[i]) {
            worst = worst.max((g - w).abs() / scale);
        }
    }
    eprintln!("wide-ffn qwen35moe: worst relative {worst:e}");
    assert!(worst < 5e-2, "worst relative {worst:e}");
    let _ = std::fs::remove_file(&p);
}

// covers S11-R013
#[test]
fn a_wide_expert_ffn_fits_the_q8_scratch_qwen4exp() {
    use strata_engine::model4::Qwen4Exp;
    if hip_or_skip().is_none() {
        return;
    }
    let cfg = Cfg4 {
        ff: 1536,
        shff: 1536,
        ..Cfg4::base(83, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-hip-wide4-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let cpu = Qwen4Exp::load(&set).expect("cpu qwen4exp");
    let mut st = cpu.new_state();
    let want: Vec<Vec<f32>> = SEQ
        .iter()
        .map(|&t| cpu.forward(&mut st, t, None).unwrap())
        .collect();
    let mask = plan_layers(&set, 16, u64::MAX / 2).unwrap();
    let mut m = HipQwen4::load_split(Hip::open().unwrap(), &set, 16, &mask).unwrap();
    let mut worst = 0f32;
    for (i, &t) in SEQ.iter().enumerate() {
        let got = m.forward(t).unwrap();
        let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
        for (&g, &w) in got.iter().zip(&want[i]) {
            worst = worst.max((g - w).abs() / scale);
        }
    }
    eprintln!("wide-ffn qwen4exp: worst relative {worst:e}");
    assert!(worst < 1e-1, "worst relative {worst:e}");
    let _ = std::fs::remove_file(&p);
}

// covers S19-R104 (a refused slot install writes nothing on a split engine)
#[test]
fn qwen35moe_refuses_a_late_layer_slot_without_writing() {
    if hip_or_skip().is_none() {
        return;
    }
    use strata_engine::model::LayerState;
    let cfg = Cfg35::base(43, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-hip-seq35b-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen35::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let id = set.model_id().to_string();
    let mut m = HipQwen35::load_split(Hip::open().unwrap(), &set, 16, cfg.n_layer).unwrap();
    m.prefill(&SEQ[..6]).unwrap();
    let good = m.slot_state().unwrap();
    let before = Slot::encode_qwen35(&id, &SEQ[..6], &good, &[]);
    let mut bad = good.clone();
    let last = bad.layers.len() - 1;
    match &mut bad.layers[last] {
        LayerState::Linear(s) => {
            assert!(!s.conv.is_empty(), "premise: the last layer holds a state");
            s.conv.pop();
        }
        LayerState::Attn(c) => {
            let mut k = c.k.to_f32();
            k.pop();
            c.k = strata_engine::attention::KvStore::from_f32(
                strata_engine::attention::KvFormat::F32,
                &k,
                1,
            );
        }
        _ => panic!("premise: the fixture's last layer is recurrent or attention"),
    }
    assert!(
        m.install_slot_state(bad).is_err(),
        "the corrupt slot is refused"
    );
    let after = Slot::encode_qwen35(&id, &SEQ[..6], &m.slot_state().unwrap(), &[]);
    assert_eq!(
        after, before,
        "the refused slot must not write the layers before the failing one"
    );
    m.forward(SEQ[6]).unwrap();
    let _ = std::fs::remove_file(&p);
}

// covers S19-R104 (a refused slot install writes nothing on a split engine; the PLE history is validated first)
#[test]
fn qwen4exp_refuses_a_late_layer_or_ple_slot_without_writing() {
    if hip_or_skip().is_none() {
        return;
    }
    use strata_engine::attention::{KvFormat, KvStore};
    use strata_engine::model::LayerState;
    let cfg = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        ..Cfg4::base(83, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-hip-seq4b-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let id = set.model_id().to_string();
    let mask = plan_layers(&set, 16, u64::MAX / 2).unwrap();
    let mut m = HipQwen4::load_split(Hip::open().unwrap(), &set, 16, &mask).unwrap();
    m.prefill(&SEQ[..6]).unwrap();
    let good = m.slot_state().unwrap();
    let before = Slot::encode_qwen4(&id, &SEQ[..6], &good, &[]);

    // (1) a device layer's state of the wrong width, on the last layer that holds one
    let mut bad = good.clone();
    let mut hit = false;
    for i in (0..bad.layers.len()).rev() {
        match &mut bad.layers[i] {
            LayerState::Linear(s) if !s.conv.is_empty() => {
                s.conv.pop();
                hit = true;
                break;
            }
            LayerState::Attn(c) if !c.k.is_empty() => {
                let mut k = c.k.to_f32();
                k.pop();
                c.k = KvStore::from_f32(KvFormat::F32, &k, 1);
                hit = true;
                break;
            }
            _ => {}
        }
    }
    assert!(hit, "premise: a device layer holds a state");
    assert!(
        m.install_slot_state(bad).is_err(),
        "the corrupt slot is refused"
    );
    assert_eq!(
        Slot::encode_qwen4(&id, &SEQ[..6], &m.slot_state().unwrap(), &[]),
        before,
        "the refused slot must not write the layers before the failing one"
    );

    // (2) a PLE history of the wrong length: the layers are all valid, so a write-as-validate would half-install
    let mut bad = good.clone();
    bad.ple_hist.clear();
    assert!(
        m.install_slot_state(bad).is_err(),
        "the PLE history is refused"
    );
    assert_eq!(
        Slot::encode_qwen4(&id, &SEQ[..6], &m.slot_state().unwrap(), &[]),
        before,
        "the refused PLE history must not write the device layers"
    );
    m.forward(SEQ[6]).unwrap();
    let _ = std::fs::remove_file(&p);
}
