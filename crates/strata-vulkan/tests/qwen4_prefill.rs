//! Chunked prefill on the Qwen4 Vulkan engine: a chunk matches token-by-token decode and the CPU reference.
#![allow(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgmlType;
use strata_testkit::device::qwen4::{Cfg4, Kinds4, set_of};
use strata_vulkan::{CHUNK as _BONSAI_CHUNK, Qwen4Vk};

trait ChainMax {
    fn chain_max(self, name: &'static str, d: f64) -> (&'static str, f64);
}
impl ChainMax for (&'static str, f64) {
    fn chain_max(self, name: &'static str, d: f64) -> (&'static str, f64) {
        if d > self.1 { (name, d) } else { self }
    }
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).fold(0f64, |m, (x, y)| {
        m.max(f64::from((x - y).abs()) / f64::from(scale))
    })
}

fn check(label: &str, cfg: &Cfg4, tokens: &[u32], tol: f64) {
    let set = set_of(cfg);
    let ctx = tokens.len().max(1024);
    let cpu = Qwen4Exp::load(&set).expect("cpu load");
    let mut st = cpu.new_state();
    let mut cpu_last = Vec::new();
    for &t in tokens {
        cpu_last = cpu.forward(&mut st, t, None).expect("cpu forward");
    }
    let mut by_step = Qwen4Vk::open(&set, ctx).expect("open step");
    let mut step_last = Vec::new();
    for &t in tokens {
        step_last = by_step.step(t).expect("step");
    }
    let mut by_chunk = Qwen4Vk::open(&set, ctx).expect("open chunk");
    let chunk_last = by_chunk.prefill(tokens).expect("prefill");
    let d_step = rel(&chunk_last, &step_last);
    let d_cpu = rel(&chunk_last, &cpu_last);
    eprintln!("{label}: prefill vs step {d_step:.3e}, vs cpu {d_cpu:.3e}");
    assert!(d_step < 1e-4, "{label}: prefill vs step {d_step:.3e}");
    assert!(d_cpu < tol, "{label}: prefill vs cpu {d_cpu:.3e}");
    let id = set.model_id().to_string();
    let a = by_step.slot_bytes(tokens, &step_last).expect("slot step");
    let b = by_chunk
        .slot_bytes(tokens, &chunk_last)
        .expect("slot chunk");
    let da = strata_engine::slotfile::Slot::decode(&a, &id).expect("decode step");
    let db = strata_engine::slotfile::Slot::decode(&b, &id).expect("decode chunk");
    let sa = da.into_qwen4(&cpu).expect("into step");
    let sb = db.into_qwen4(&cpu).expect("into chunk");
    assert_eq!(sa.pos, sb.pos);
    assert_eq!(sa.prev, sb.prev);
    let state_diff = sa
        .layers
        .iter()
        .zip(&sb.layers)
        .enumerate()
        .map(|(il, (x, y))| {
            let (label, d) = match (x, y) {
                (
                    strata_engine::model::LayerState::Linear(a),
                    strata_engine::model::LayerState::Linear(b),
                ) => ("conv", rel(&a.conv, &b.conv)).chain_max("s", rel(&a.s, &b.s)),
                (
                    strata_engine::model::LayerState::Attn(a),
                    strata_engine::model::LayerState::Attn(b),
                ) => ("k", rel(&a.k.to_f32(), &b.k.to_f32()))
                    .chain_max("v", rel(&a.v.to_f32(), &b.v.to_f32()))
                    .chain_max("raw", rel(&a.index.raw, &b.index.raw))
                    .chain_max("pooled", rel(&a.index.pooled, &b.index.pooled)),
                _ => ("kind", 1.0),
            };
            if d > 1e-4 {
                eprintln!("{label}: layer {il} {d:.3e}");
                if let (
                    strata_engine::model::LayerState::Attn(a),
                    strata_engine::model::LayerState::Attn(b),
                ) = (x, y)
                {
                    eprintln!(
                        "raw {:.3e} pooled {:.3e}; pooled step {:?} chunk {:?}",
                        rel(&a.index.raw, &b.index.raw),
                        rel(&a.index.pooled, &b.index.pooled),
                        &a.index.pooled[..a.index.pooled.len().min(8)],
                        &b.index.pooled[..b.index.pooled.len().min(8)]
                    );
                }
            }
            d
        })
        .fold(0.0f64, f64::max)
        .max(rel(&sa.ple_hist, &sb.ple_hist));
    eprintln!(
        "{label}: state diff {state_diff:.3e} (ple_hist {:.3e})",
        rel(&sa.ple_hist, &sb.ple_hist)
    );
    assert!(state_diff < 1e-4, "{label}: state diff {state_diff:.3e}");
    let _ = _BONSAI_CHUNK;
}

// covers S19-R106, S19-R109
#[test]
fn qwen4_prefill_matches_token_steps() {
    let tokens = [3u32, 17, 41, 8, 90, 2, 55, 7, 12, 33];
    check(
        "base",
        &Cfg4 {
            state: 128,
            ..Cfg4::base(41, Kinds4::a(), GgmlType::Bf16)
        },
        &tokens,
        5e-2,
    );
    check(
        "ple+qsa",
        &Cfg4 {
            state: 128,
            ple_layer: Some(1),
            interval: 4,
            ple_type: GgmlType::Bf16,
            index_ratio: 4,
            index_heads: 2,
            index_dim: 32,
            index_top_k: 4,
            ..Cfg4::base(43, Kinds4::a(), GgmlType::Bf16)
        },
        &tokens,
        1.5e-1,
    );
    check(
        "ple layer0",
        &Cfg4 {
            state: 128,
            ple_layer: Some(0),
            interval: 4,
            ple_type: GgmlType::Bf16,
            ..Cfg4::base(47, Kinds4::a(), GgmlType::Bf16)
        },
        &tokens,
        5e-2,
    );
    check(
        "quant experts",
        &Cfg4 {
            state: 128,
            index_ratio: 4,
            index_heads: 2,
            index_dim: 32,
            index_top_k: 4,
            ..Cfg4::base(
                53,
                Kinds4 {
                    mix: GgmlType::Q8_0,
                    exp_gu: GgmlType::Q5K,
                    exp_down: GgmlType::Q6K,
                    sh_gu: GgmlType::Q8_0,
                    sh_down: GgmlType::Q4K,
                },
                GgmlType::Bf16,
            )
        },
        &tokens,
        1.5e-1,
    );
}

#[test]
fn qwen4_prefill_splits_long_prompts_into_chunks() {
    // The synthetic fixture uses its 512-row chunk height; more than one chunk exercises the split path.
    let tokens: Vec<u32> = (0..517).map(|i| (i * 7 + 1) as u32 % 90).collect();
    let cfg = Cfg4 {
        state: 128,
        ple_layer: Some(1),
        interval: 4,
        ple_type: GgmlType::Bf16,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 4,
        ..Cfg4::base(59, Kinds4::a(), GgmlType::Bf16)
    };
    check("long", &cfg, &tokens, 1.5e-1);
}
