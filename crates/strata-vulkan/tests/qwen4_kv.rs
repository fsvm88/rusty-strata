//! Qwen4 Vulkan f16 KV cache: decode/prefill parity, lowered cache size and CPU-format slot round trips.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use strata_engine::attention::KvFormat;
use strata_engine::model::LayerState;
use strata_engine::model4::Qwen4Exp;
use strata_engine::slotfile::Slot;
use strata_gguf::GgmlType;
use strata_testkit::device::qwen4::{Cfg4, Kinds4, set_of};
use strata_vulkan::{KvKind, Qwen4Vk};

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f64, |m, (x, y)| {
        m.max(f64::from((x - y).abs()) / f64::from(scale))
    })
}

fn cfg() -> Cfg4 {
    Cfg4 {
        state: 128,
        ple_layer: Some(1),
        interval: 4,
        ple_type: GgmlType::Bf16,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 4,
        ..Cfg4::base(61, Kinds4::a(), GgmlType::Bf16)
    }
}

#[test]
fn qwen4_f16_kv_matches_cpu_and_halves_the_cache() {
    let cfg = cfg();
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu load");
    let tokens = [3u32, 17, 41, 8, 90, 2, 55, 7, 12, 33];
    let mut st16 = cpu.new_state_with(KvFormat::F16);
    let mut st32 = cpu.new_state();
    let mut last_cpu16 = Vec::new();
    let mut last_cpu32 = Vec::new();
    for &t in &tokens {
        last_cpu16 = cpu.forward(&mut st16, t, None).expect("cpu f16");
        last_cpu32 = cpu.forward(&mut st32, t, None).expect("cpu f32");
    }
    let mut vk16 =
        Qwen4Vk::open_with_kv(&set, 1024, 4096 << 20, None, KvKind::F16).expect("open f16");
    let mut vk32 = Qwen4Vk::open(&set, 1024).expect("open f32");
    let mut last16 = Vec::new();
    let mut last32 = Vec::new();
    for &t in &tokens {
        last16 = vk16.step(t).expect("step f16");
        last32 = vk32.step(t).expect("step f32");
    }
    let d_cpu16 = rel(&last16, &last_cpu16);
    let d_cpu32 = rel(&last16, &last_cpu32);
    let d_f32 = rel(&last16, &last32);
    eprintln!("f16 vs cpu16 {d_cpu16:.3e}, cpu32 {d_cpu32:.3e}, vk32 {d_f32:.3e}");
    assert!(d_cpu16 < 1.5e-1, "f16 vs cpu f16 {d_cpu16:.3e}");
    assert!(d_cpu32 < 2e-1, "f16 vs cpu f32 {d_cpu32:.3e}");
    let b16 = vk16.kv_bytes();
    let b32 = vk32.kv_bytes();
    let hp = &cpu.hp;
    let attn = hp.recurrent.iter().filter(|&&r| !r).count();
    let width = hp.n_head_kv * hp.head_dim;
    let saved = attn * tokens.len() * width * 2 * 2;
    assert_eq!(b32 - b16, saved, "f16 cache is half the KV bytes");

    // The state saves as an f16 KV store, loads back into both f16 and f32 engines, and continues identically.
    let id = set.model_id().to_string();
    let slot16 = vk16.slot_bytes(&tokens, &last16).expect("slot16");
    let st_from_slot = Slot::decode(&slot16, &id)
        .expect("decode")
        .into_qwen4(&cpu)
        .expect("into qwen4");
    assert!(matches!(
        &st_from_slot.layers[3],
        LayerState::Attn(c) if c.format == KvFormat::F16
    ));
    let mut vk16_b =
        Qwen4Vk::open_with_kv(&set, 1024, 4096 << 20, None, KvKind::F16).expect("open f16 b");
    vk16_b.load_slot(&slot16).expect("load f16 slot");
    let next = 71u32;
    assert_eq!(
        vk16_b.step(next).expect("step f16 b"),
        vk16.step(next).expect("step f16 a"),
        "f16 slot round trip and continuation"
    );

    // Cross-format loads: CPU slot (f32 store) into f16 engine and f16 slot into CPU/f32 engine.
    let mut vk32_from_f16 = Qwen4Vk::open(&set, 1024).expect("open f32 b");
    vk32_from_f16.load_slot(&slot16).expect("load f16 into f32");
    let got32 = vk32_from_f16.step(next).expect("step f32 from f16");
    let cpu_next = cpu.forward(&mut st16, next, None).expect("cpu next");
    let d_cross = rel(&got32, &cpu_next);
    assert!(d_cross < 2e-1, "f16 slot into f32 engine {d_cross:.3e}");
    let cpu_slot = Slot::encode_qwen4(&id, &tokens, &st32, &last_cpu32);
    let mut vk16_from_f32 =
        Qwen4Vk::open_with_kv(&set, 1024, 4096 << 20, None, KvKind::F16).expect("open f16 c");
    vk16_from_f32
        .load_slot(&cpu_slot)
        .expect("load f32 slot into f16");
    let got16 = vk16_from_f32.step(next).expect("step f16 from f32");
    let d_in = rel(&got16, &cpu_next);
    assert!(d_in < 2e-1, "f32 slot into f16 engine {d_in:.3e}");
}

#[test]
fn qwen4_f16_kv_prefill_matches_token_steps() {
    let cfg = cfg();
    let set = set_of(&cfg);
    let tokens = [3u32, 17, 41, 8, 90, 2, 55, 7, 12, 33];
    let mut step_vk =
        Qwen4Vk::open_with_kv(&set, 1024, 4096 << 20, None, KvKind::F16).expect("open step");
    let mut step_last = Vec::new();
    for &t in &tokens {
        step_last = step_vk.step(t).expect("step");
    }
    let mut chunk_vk =
        Qwen4Vk::open_with_kv(&set, 1024, 4096 << 20, None, KvKind::F16).expect("open chunk");
    let chunk_last = chunk_vk.prefill(&tokens).expect("prefill");
    let d = rel(&chunk_last, &step_last);
    eprintln!("f16 prefill vs step {d:.3e}");
    assert!(d < 1e-4, "f16 prefill vs step {d:.3e}");
    let id = set.model_id().to_string();
    let a = step_vk.slot_bytes(&tokens, &step_last).expect("slot a");
    let b = chunk_vk.slot_bytes(&tokens, &chunk_last).expect("slot b");
    let da = Slot::decode(&a, &id).expect("decode a");
    let db = Slot::decode(&b, &id).expect("decode b");
    assert_eq!(da.ids, db.ids);
    assert_eq!(da.logits, db.logits);
}

#[test]
fn qwen4_f16_kv_quant_fixture_parity() {
    let cfg = Cfg4 {
        state: 128,
        vocab: 256,
        ..Cfg4::base(
            7,
            Kinds4 {
                mix: GgmlType::Q8_0,
                exp_gu: GgmlType::Q5K,
                exp_down: GgmlType::Q6K,
                sh_gu: GgmlType::Q8_0,
                sh_down: GgmlType::Q4K,
            },
            GgmlType::Bf16,
        )
    };
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu");
    let tokens = [5u32, 17, 3, 9, 41, 2];
    let mut st = cpu.new_state_with(KvFormat::F16);
    let mut st32 = cpu.new_state();
    let mut c16 = Vec::new();
    let mut c32 = Vec::new();
    for &t in &tokens {
        c16 = cpu.forward(&mut st, t, None).expect("cpu f16");
        c32 = cpu.forward(&mut st32, t, None).expect("cpu f32");
    }
    let mut vk16 = Qwen4Vk::open_with_kv(&set, 64, 4096 << 20, None, KvKind::F16).unwrap();
    let mut vk32 = Qwen4Vk::open(&set, 64).unwrap();
    let mut l16 = Vec::new();
    let mut l32 = Vec::new();
    for &t in &tokens {
        l16 = vk16.step(t).unwrap();
        l32 = vk32.step(t).unwrap();
    }
    eprintln!(
        "quant f16 vs cpu16 {:.3e}, cpu32 {:.3e}, vk32 {:.3e}; cpu16 vs cpu32 {:.3e}",
        rel(&l16, &c16),
        rel(&l16, &c32),
        rel(&l16, &l32),
        rel(&c16, &c32)
    );
    let top = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let d16 = rel(&l16, &c16);
    assert!(d16 < 1.5e-1, "quant fixture f16 vs cpu f16 {d16:.3e}");
    assert_eq!(top(&l16), top(&c16), "quant fixture f16 top-1");
    let _ = (c32, l32);
}

// covers S19-R126
#[test]
fn qwen4_quant_kv_formats_match_cpu_and_round_trip() {
    let cfg = cfg();
    let set = set_of(&cfg);
    let cpu = Qwen4Exp::load(&set).expect("cpu load");
    let id = set.model_id().to_string();
    let tokens = [3u32, 17, 41, 8, 90, 2, 55, 7, 12, 33];
    for (kind, fmt) in [
        (KvKind::Int8, KvFormat::Int8),
        (KvKind::Q4, KvFormat::Q4),
        (KvKind::K8V4, KvFormat::K8V4),
    ] {
        let mut st = cpu.new_state_with(fmt);
        let mut cpu_last = Vec::new();
        for &t in &tokens {
            cpu_last = cpu.forward(&mut st, t, None).expect("cpu forward");
        }
        let mut vk = Qwen4Vk::open_with_kv(&set, 1024, 4096 << 20, None, kind)
            .unwrap_or_else(|e| panic!("open {kind:?}: {e}"));
        let mut vk_last = Vec::new();
        for &t in &tokens {
            vk_last = vk.step(t).expect("step");
        }
        let d = rel(&vk_last, &cpu_last);
        eprintln!("{kind:?}: vk vs cpu {d:.3e}, kv bytes {}", vk.kv_bytes());
        assert!(d < 1.5e-1, "{kind:?}: vk vs cpu {d:.3e}");
        let hp = &cpu.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let pos = tokens.len();
        let attn = hp.recurrent.iter().filter(|&&r| !r).count();
        let qsa_keys = if let Some((_, dim, _)) = hp.index {
            let ratio = hp.ratios[3].max(1);
            4 * (pos * dim + (pos / ratio) * dim)
        } else {
            0
        };
        let f32_bytes = attn * pos * width * 2 * 4 + qsa_keys;
        assert!(
            vk.kv_bytes() < f32_bytes,
            "{kind:?}: quant cache should be smaller than f32"
        );
        // Slot saves the quantised store and loads back into the same format; continuation is exact.
        let slot = vk.slot_bytes(&tokens, &vk_last).expect("slot");
        let decoded = Slot::decode(&slot, &id).expect("decode");
        let state = decoded.into_qwen4(&cpu).expect("into_qwen4");
        assert!(matches!(
            &state.layers[3],
            LayerState::Attn(c) if c.format == fmt
        ));
        let mut vk2 = Qwen4Vk::open_with_kv(&set, 1024, 4096 << 20, None, kind).expect("open 2");
        vk2.load_slot(&slot).expect("load slot");
        let next = 71u32;
        assert_eq!(
            vk2.step(next).expect("step 2"),
            vk.step(next).expect("step 1"),
            "{kind:?}: slot round trip"
        );
        // Cross-format load into f32 works through dequantisation.
        let mut vk32 = Qwen4Vk::open(&set, 1024).expect("open f32");
        vk32.load_slot(&slot).expect("load quant into f32");
        let next_f32 = vk32.step(next).expect("step f32");
        let cpu_next = cpu.forward(&mut st, next, None).expect("cpu next");
        let dx = rel(&next_f32, &cpu_next);
        assert!(dx < 2e-1, "{kind:?}: quant slot into f32 {dx:.3e}");
    }
}

#[test]
fn qwen4_quant_kv_prefill_matches_token_steps() {
    let cfg = cfg();
    let set = set_of(&cfg);
    let tokens = [3u32, 17, 41, 8, 90, 2, 55, 7, 12, 33];
    for kind in [KvKind::Int8, KvKind::Q4, KvKind::K8V4] {
        let mut by_step =
            Qwen4Vk::open_with_kv(&set, 1024, 4096 << 20, None, kind).expect("open step");
        let mut step_last = Vec::new();
        for &t in &tokens {
            step_last = by_step.step(t).expect("step");
        }
        let mut by_chunk =
            Qwen4Vk::open_with_kv(&set, 1024, 4096 << 20, None, kind).expect("open chunk");
        let chunk_last = by_chunk.prefill(&tokens).expect("prefill");
        let d = rel(&chunk_last, &step_last);
        eprintln!("{kind:?}: prefill vs step {d:.3e}");
        assert!(d < 1e-4, "{kind:?}: prefill vs step {d:.3e}");
    }
}
