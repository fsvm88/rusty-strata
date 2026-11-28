//! Whole-model parity of the HIP `gpt-oss` engine with the CPU engine (spec S24-R005, ADR 0025): every logit is bit-identical, with F32
//! and with MXFP4 experts, at every layer split tried (the head moves to the device with the last layer). Skips without a device.

#![allow(missing_docs)]

use strata_testkit as common;

#[path = "common/mod.rs"]
mod hip_common;
use common::{GptOssOpts, N_VOCAB};
use hip_common::{bits, with_set};
use strata_engine::attention::KvFormat;
use strata_engine::gptoss::GptOss;
use strata_hip::Hip;
use strata_hip::KvPlan;
use strata_hip::gptoss::HipGptOss;

// covers S24-R005
#[test]
fn the_device_engine_is_the_cpu_engine_bit_for_bit_with_f32_and_mxfp4_experts() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    // 40 tokens cross the sliding window of the fixture, so the windowed layers drop cells
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for mxfp4 in [false, true] {
        let bytes = common::tiny_gptoss_opts(
            9,
            &GptOssOpts {
                mxfp4,
                ..GptOssOpts::default()
            },
        );
        with_set("gptoss", &bytes, |set| {
            let cpu = GptOss::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            let n = cpu.hp.n_layer;
            for split in [1, 2, n] {
                let mut dev = HipGptOss::load_split(Hip::open().unwrap(), set, 64, split).unwrap();
                assert_eq!(dev.device_layers(), split);
                for (i, &t) in toks.iter().enumerate() {
                    let got = dev.forward(t).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&want[i]),
                        "mxfp4 {mxfp4}, split {split}, token {i}"
                    );
                }
                assert_eq!(dev.position(), toks.len());
            }
        });
    }
}

// covers S24-R005, S11-R015
#[test]
fn the_fast_mode_routes_and_activates_on_the_device_within_tolerance_of_the_cpu_engine() {
    // ADR 0031: in fast mode the router (bias, top-k, softmax) and `swiglu_oai` with the expert biases run on the device and the
    // experts take the native kernels; the logits stay within tolerance of the CPU engine (the device `expf`, the Q8_1 activation
    // rounding and the top-k softmax computed as a renormalised full softmax are the differences), for F32 and MXFP4 experts.
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for mxfp4 in [false, true] {
        let bytes = common::tiny_gptoss_opts(
            9,
            &GptOssOpts {
                mxfp4,
                ..GptOssOpts::default()
            },
        );
        with_set("gptoss", &bytes, |set| {
            let cpu = GptOss::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            for split in [1, cpu.hp.n_layer] {
                let hip = Hip::open().unwrap();
                hip.set_fast_matvec(true);
                let mut dev = HipGptOss::load_split(hip, set, 64, split).unwrap();
                let mut worst = 0f32;
                for (i, &t) in toks.iter().enumerate() {
                    let got = dev.forward(t).unwrap();
                    let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                    for (&g, &w) in got.iter().zip(&want[i]) {
                        worst = worst.max((g - w).abs() / scale);
                    }
                }
                eprintln!("fast gpt-oss mxfp4 {mxfp4}, split {split}: worst relative {worst:e}");
                assert!(
                    worst <= 5e-2,
                    "mxfp4 {mxfp4}, split {split}: worst relative {worst:e}"
                );
            }
        });
    }
}

// covers S24-R012, S24-R013
#[test]
fn the_device_attention_prefills_saves_restores_and_rolls_back_like_the_cpu_engine() {
    // ADR 0032: with the device attention the KV cache of the device layers lives on the device; a chunked prefill, a slot round trip
    // (`slot_state` then `install_slot_state` into a fresh engine) and `truncate_to` must leave logits within tolerance of the CPU engine.
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let toks: Vec<u32> = (0..44).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for mxfp4 in [false, true] {
        let bytes = common::tiny_gptoss_opts(
            9,
            &GptOssOpts {
                mxfp4,
                ..GptOssOpts::default()
            },
        );
        with_set("gptoss", &bytes, |set| {
            let cpu = GptOss::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            let close = |got: &[f32], want: &[f32], what: &str| {
                let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                let worst = got
                    .iter()
                    .zip(want)
                    .map(|(g, w)| (g - w).abs() / scale)
                    .fold(0f32, f32::max);
                assert!(
                    worst <= 5e-2,
                    "mxfp4 {mxfp4}, {what}: worst relative {worst:e}"
                );
            };
            for split in [1, cpu.hp.n_layer] {
                let open = || {
                    let hip = Hip::open().unwrap();
                    hip.set_fast_matvec(true);
                    HipGptOss::load_split(hip, set, 64, split).unwrap()
                };
                let mut dev = open();
                // MXFP4 experts qualify for the grouped prompt chunks (ADR 0034): one chunk of 37 rows
                assert_eq!(
                    dev.chunk_capacity() > 16,
                    mxfp4,
                    "mxfp4 {mxfp4}, split {split}"
                );
                // 37 tokens past the fixture's window
                dev.prefill(&toks[..37]).unwrap();
                // the slot round trip into a fresh engine
                let saved = dev.slot_state().unwrap();
                assert_eq!(saved.pos, 37);
                let mut other = open();
                other.install_slot_state(saved).unwrap();
                for i in 37..40 {
                    close(&other.forward(toks[i]).unwrap(), &want[i], "restored");
                    close(&dev.forward(toks[i]).unwrap(), &want[i], "prefilled");
                }
                // roll back to 30 and replay
                dev.truncate_to(30).unwrap();
                assert_eq!(dev.position(), 30);
                for i in 30..44 {
                    close(&dev.forward(toks[i]).unwrap(), &want[i], "rolled back");
                }
                assert!(dev.kv_usage().device.is_some());
            }
        });
    }
}

// covers S24-R011
#[test]
fn a_refused_prefill_writes_nothing() {
    // the whole prompt is checked before the first chunk commits: a prompt past the context or a bad token in a later
    // chunk must leave the position where it was (a retry would otherwise append twice)
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let bytes = common::tiny_gptoss_opts(9, &GptOssOpts::default());
    with_set("gptoss", &bytes, |set| {
        let n = GptOss::load(set).unwrap().hp.n_layer;
        let mut dev = HipGptOss::load_split(Hip::open().unwrap(), set, 64, n).unwrap();
        // 100 tokens do not fit the 64-cell context
        assert!(dev.prefill(&[1; 100]).is_err());
        assert_eq!(dev.position(), 0);
        // the bad token is in the second chunk (chunks of 16)
        let mut bad: Vec<u32> = (0..20).map(|i| (i + 1) % N_VOCAB as u32).collect();
        bad.push(100_000);
        assert!(dev.prefill(&bad).is_err());
        assert_eq!(dev.position(), 0);
    });
}

// covers S24-R011
#[test]
fn a_chunked_prefill_leaves_the_state_the_cpu_engine_would() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    // 37 tokens = chunks of 16, 16 and 5 (past the fixture's window); then single tokens must give the CPU's logits
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    for mxfp4 in [false, true] {
        let bytes = common::tiny_gptoss_opts(
            9,
            &GptOssOpts {
                mxfp4,
                ..GptOssOpts::default()
            },
        );
        with_set("gptoss", &bytes, |set| {
            let cpu = GptOss::load(set).unwrap();
            let mut st = cpu.new_state();
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            for split in [1, 2, cpu.hp.n_layer] {
                let mut dev = HipGptOss::load_split(Hip::open().unwrap(), set, 64, split).unwrap();
                dev.prefill(&toks[..37]).unwrap();
                assert_eq!(dev.position(), 37);
                for i in 37..40 {
                    let got = dev.forward(toks[i]).unwrap();
                    assert_eq!(
                        bits(&got),
                        bits(&want[i]),
                        "mxfp4 {mxfp4}, split {split}, token {i}"
                    );
                }
            }
        });
    }
}

// covers S24-R015
#[test]
fn a_fast_mode_prompt_chunk_runs_the_grouped_experts_within_tolerance_of_the_cpu_engine() {
    // ADR 0034: with the device routing and attention on and MXFP4 experts, a prefill takes grouped chunks (up to 256 rows); a 37-token
    // prompt and the tokens after it stay within tolerance of the CPU engine.
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    let bytes = common::tiny_gptoss_opts(
        9,
        &GptOssOpts {
            mxfp4: true,
            ..GptOssOpts::default()
        },
    );
    with_set("gptoss", &bytes, |set| {
        let cpu = GptOss::load(set).unwrap();
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).unwrap())
            .collect();
        for split in [1, cpu.hp.n_layer] {
            let hip = Hip::open().unwrap();
            hip.set_fast_matvec(true);
            let mut dev = HipGptOss::load_split(hip, set, 64, split).unwrap();
            dev.prefill(&toks[..37]).unwrap();
            assert_eq!(dev.position(), 37);
            let mut worst = 0f32;
            for i in 37..40 {
                let got = dev.forward(toks[i]).unwrap();
                let scale = want[i].iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                for (&g, &w) in got.iter().zip(&want[i]) {
                    worst = worst.max((g - w).abs() / scale);
                }
            }
            eprintln!("fast gpt-oss prefill, split {split}: worst relative {worst:e}");
            assert!(worst <= 5e-2, "split {split}: worst relative {worst:e}");
        }
    });
}

// covers S24-R005
#[test]
fn the_split_plan_counts_every_uploaded_byte_of_a_layer_including_the_down_biases() {
    // no device needed: the plan is arithmetic over the file's tensors. The exact budget that holds the whole stack is the 64 MiB scratch
    // allowance, every tensor a device layer uploads and the head; one byte less must drop the last layer (which also carries the head).
    let bytes = common::tiny_gptoss_opts(9, &GptOssOpts::default());
    with_set("gptoss", &bytes, |set| {
        let size = |name: &str| -> u64 {
            set.tensor_info(name).map_or(0, |i| {
                (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
            })
        };
        let model = GptOss::load(set).unwrap();
        let n_layer = model.hp.n_layer;
        let attn_per_layer =
            64 * (2 * model.hp.n_head_kv * model.hp.head_dim + model.hp.n_head) as u64 * 4;
        let chunk_scores = 16 * (model.hp.n_head * 64) as u64 * 4;
        let mut total =
            (64u64 << 20) + chunk_scores + size("output.weight") + size("output_norm.weight");
        for il in 0..n_layer {
            for s in [
                "attn_norm.weight",
                "post_attention_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_output.bias",
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_down_exps.bias",
            ] {
                let b = size(&format!("blk.{il}.{s}"));
                assert!(b > 0, "blk.{il}.{s} is missing from the fixture");
                total += b;
            }
            total += attn_per_layer;
        }
        assert_eq!(
            strata_hip::gptoss::plan_split(set, 64, total, KvPlan::default(), true).unwrap(),
            n_layer
        );
        assert_eq!(
            strata_hip::gptoss::plan_split(set, 64, total - 1, KvPlan::default(), true).unwrap(),
            n_layer - 1,
            "one byte under the exact total must leave the last layer out: the down biases are part of it"
        );
    });
}

// covers S24-R024
#[test]
fn the_split_plan_counts_the_device_kv_cache_only_when_the_device_attention_runs() {
    // At 64 cells the device attention runs: every device layer keeps both KV sides (in the plan's format) and a score
    // row per cell, plus the shared 16-row score block. At 2M cells that block alone is over 256 MiB, so the attention
    // stays on the host, none of those caches is ever allocated on the device, and the weights are all the plan counts.
    let bytes = common::tiny_gptoss_opts(10, &GptOssOpts::default());
    with_set("gptoss-plan-kv", &bytes, |set| {
        let model = GptOss::load(set).unwrap();
        let hp = &model.hp;
        let n_layer = hp.n_layer;
        let size = |name: &str| -> u64 {
            set.tensor_info(name).map_or(0, |i| {
                (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
            })
        };
        // exactly the tensors and the head the plan charges
        let mut weights = size("output.weight") + size("output_norm.weight");
        for il in 0..n_layer {
            for s in [
                "attn_norm.weight",
                "post_attention_norm.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_output.bias",
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_down_exps.bias",
            ] {
                weights += size(&format!("blk.{il}.{s}"));
            }
        }
        let plan = |ctx, budget, kv| strata_hip::gptoss::plan_split(set, ctx, budget, kv, true);
        let f32_plan = KvPlan {
            format: KvFormat::F32,
            window: None,
        };
        let f16_plan = KvPlan {
            format: KvFormat::F16,
            ..f32_plan
        };
        // one cell's two sides: f32 stores four bytes a value, f16 two
        let cell = |bytes: usize| 2 * hp.n_head_kv * hp.head_dim * bytes;
        let per_layer = |bytes: usize| 64 * cell(bytes) + 64 * hp.n_head * 4;
        let exact = weights
            + (64 << 20)
            + n_layer as u64 * per_layer(4) as u64
            + (16 * hp.n_head * 64 * 4) as u64;
        assert_eq!(plan(64, exact, f32_plan).unwrap(), n_layer);
        assert_eq!(
            plan(64, exact - 1, f32_plan).unwrap(),
            n_layer - 1,
            "one byte under the f32 total must leave the last layer out: the cache is part of it"
        );
        // f16 halves the per-cell sides, so the budget one byte under the f32 total holds the whole stack
        assert!(
            n_layer as u64 * (per_layer(4) - per_layer(2)) as u64 > 1,
            "the f16 saving must be able to make the difference"
        );
        assert_eq!(plan(64, exact - 1, f16_plan).unwrap(), n_layer);
        // the block is 16 * n_head * context * 4 bytes: at 2M cells it cannot fit, so the device attention is off and the
        // plan must not charge the KV or the score rows (a refused layer would mean it did)
        assert!(16 * hp.n_head * (2 << 20) * 4 > 256 << 20);
        assert_eq!(
            plan(2 << 20, weights + (64 << 20), f32_plan).unwrap(),
            n_layer
        );
        // one byte under the weights alone must leave the last layer out (the head goes with it)
        assert_eq!(
            plan(2 << 20, weights + (64 << 20) - 1, f32_plan).unwrap(),
            n_layer - 1
        );
    });
}

// covers S24-R024
#[test]
fn the_device_attention_runs_packed_kv_formats_like_the_cpu_engine() {
    // ADR 0036 addendum: a packed KV cache (f16, int8, q4, int8 keys with q4 values) no longer sends the layers to the host core; the sink
    // attention reads it through the same dequantisation as the CPU engine's `KvStore::read`. Prefill, a slot round trip and a rollback.
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let toks: Vec<u32> = (0..44).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
    let bytes = common::tiny_gptoss_opts(9, &GptOssOpts::default());
    with_set("gptoss", &bytes, |set| {
        let cpu = GptOss::load(set).unwrap();
        for (codes, fmt) in [
            ((1, 1), KvFormat::F16),
            ((2, 2), KvFormat::Int8),
            ((3, 3), KvFormat::Q4),
            ((2, 3), KvFormat::K8V4),
        ] {
            let mut st = cpu.new_state_with(fmt);
            let want: Vec<Vec<f32>> = toks
                .iter()
                .map(|&t| cpu.forward(&mut st, t).unwrap())
                .collect();
            let close = |got: &[f32], want: &[f32], what: &str| {
                let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
                let worst = got
                    .iter()
                    .zip(want)
                    .map(|(g, w)| (g - w).abs() / scale)
                    .fold(0f32, f32::max);
                eprintln!("gpt-oss {fmt:?} {what}: worst relative {worst:e}");
                assert!(worst <= 5e-2, "{fmt:?}, {what}: worst relative {worst:e}");
            };
            let open = || {
                let hip = Hip::open().unwrap();
                hip.set_fast_matvec(true);
                hip.set_kv_format(codes.0, codes.1);
                HipGptOss::load_split(hip, set, 64, cpu.hp.n_layer).unwrap()
            };
            let mut dev = open();
            dev.prefill(&toks[..37]).unwrap();
            assert!(
                dev.kv_usage().device.is_some_and(|d| d > 0),
                "{fmt:?} stays on the device"
            );
            let saved = dev.slot_state().unwrap();
            let mut other = open();
            other.install_slot_state(saved).unwrap();
            for i in 37..40 {
                close(&other.forward(toks[i]).unwrap(), &want[i], "restored");
                close(&dev.forward(toks[i]).unwrap(), &want[i], "prefilled");
            }
            dev.truncate_to(30).unwrap();
            for i in 30..44 {
                close(&dev.forward(toks[i]).unwrap(), &want[i], "rolled back");
            }
        }
    });
}
