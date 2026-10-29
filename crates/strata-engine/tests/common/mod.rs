//! A tiny random `qwen35moe` model written as a real GGUF file (hermetic engine tests).
#![allow(dead_code, missing_docs)]

use std::path::PathBuf;
use strata_gguf::writer::{TensorSpec, write_gguf};
use strata_gguf::{GgmlType, Value};

pub const N_VOCAB: usize = 96;
const E: usize = 64;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn f32_bytes(r: &mut Rng, n: usize, scale: f32, offset: f32) -> Vec<u8> {
    (0..n)
        .flat_map(|_| (offset + r.next() * scale).to_le_bytes())
        .collect()
}

/// Random Q8_0 blocks: small finite scale, arbitrary quants.
fn q8_bytes(r: &mut Rng, n_elems: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..n_elems / 32 {
        let d = strata_gguf::f32_to_f16(0.004 + 0.002 * r.next());
        out.extend(d.to_le_bytes());
        out.extend((0..32).map(|_| (r.next() * 100.0) as i8 as u8));
    }
    out
}

pub fn tiny_model_bytes(seed: u64, quantised: bool) -> Vec<u8> {
    tiny_model_impl(seed, quantised, None)
}

/// As [`tiny_model_bytes`] with a NaN planted in the first value of the (f32) tensor `poison`.
pub fn tiny_model_poisoned(seed: u64, poison: &str) -> Vec<u8> {
    tiny_model_impl(seed, false, Some(poison))
}

fn tiny_model_impl(seed: u64, quantised: bool, poison: Option<&str>) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let mut meta = vec![
        kv("general.architecture", Value::Str("qwen35moe".into())),
        kv("qwen35moe.block_count", Value::U32(4)),
        kv("qwen35moe.embedding_length", Value::U32(E as u32)),
        kv("qwen35moe.attention.head_count", Value::U32(4)),
        kv("qwen35moe.attention.head_count_kv", Value::U32(2)),
        kv("qwen35moe.attention.key_length", Value::U32(16)),
        kv(
            "qwen35moe.attention.layer_norm_rms_epsilon",
            Value::F32(1e-6),
        ),
        kv("qwen35moe.expert_count", Value::U32(8)),
        kv("qwen35moe.expert_used_count", Value::U32(2)),
        kv("qwen35moe.expert_feed_forward_length", Value::U32(32)),
        kv(
            "qwen35moe.expert_shared_feed_forward_length",
            Value::U32(32),
        ),
        kv("qwen35moe.rope.freq_base", Value::F32(10000.0)),
        kv("qwen35moe.rope.dimension_count", Value::U32(8)),
        kv("qwen35moe.full_attention_interval", Value::U32(4)),
        kv("qwen35moe.ssm.conv_kernel", Value::U32(4)),
        kv("qwen35moe.ssm.state_size", Value::U32(16)),
        kv("qwen35moe.ssm.group_count", Value::U32(2)),
        kv("qwen35moe.ssm.time_step_rank", Value::U32(4)),
        kv("qwen35moe.ssm.inner_size", Value::U32(64)),
    ];
    meta.sort_by(|a, b| a.0.cmp(&b.0));
    let mut ts: Vec<TensorSpec> = Vec::new();
    let mut add = |name: String, dims: &[u64], big: bool, r: &mut Rng, scale: f32, offset: f32| {
        let n: usize = dims.iter().product::<u64>() as usize;
        let (ty, mut data) = if big && quantised {
            (GgmlType::Q8_0, q8_bytes(r, n))
        } else {
            (GgmlType::F32, f32_bytes(r, n, scale, offset))
        };
        if poison == Some(name.as_str()) {
            data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        }
        ts.push(TensorSpec {
            name,
            dims: dims.to_vec(),
            ty,
            data,
        });
    };
    let e = E as u64;
    add(
        "token_embd.weight".into(),
        &[e, N_VOCAB as u64],
        false,
        &mut r,
        0.5,
        0.0,
    );
    add("output_norm.weight".into(), &[e], false, &mut r, 0.1, 1.0);
    add(
        "output.weight".into(),
        &[e, N_VOCAB as u64],
        false,
        &mut r,
        0.3,
        0.0,
    );
    for il in 0..4 {
        let t = |s: &str| format!("blk.{il}.{s}");
        add(t("attn_norm.weight"), &[e], false, &mut r, 0.1, 1.0);
        add(
            t("post_attention_norm.weight"),
            &[e],
            false,
            &mut r,
            0.1,
            1.0,
        );
        if il < 3 {
            add(t("attn_qkv.weight"), &[e, 128], true, &mut r, 0.25, 0.0);
            add(t("attn_gate.weight"), &[e, 64], true, &mut r, 0.25, 0.0);
            add(t("ssm_conv1d.weight"), &[4, 128], false, &mut r, 0.5, 0.0);
            add(t("ssm_dt.bias"), &[4], false, &mut r, 0.5, 0.0);
            add(t("ssm_a"), &[4], false, &mut r, 0.4, -0.6);
            add(t("ssm_beta.weight"), &[e, 4], false, &mut r, 0.3, 0.0);
            add(t("ssm_alpha.weight"), &[e, 4], false, &mut r, 0.3, 0.0);
            add(t("ssm_norm.weight"), &[16], false, &mut r, 0.1, 1.0);
            add(t("ssm_out.weight"), &[64, e], true, &mut r, 0.25, 0.0);
        } else {
            add(t("attn_q.weight"), &[e, 128], true, &mut r, 0.25, 0.0);
            add(t("attn_k.weight"), &[e, 32], true, &mut r, 0.25, 0.0);
            add(t("attn_v.weight"), &[e, 32], true, &mut r, 0.25, 0.0);
            add(t("attn_output.weight"), &[64, e], true, &mut r, 0.25, 0.0);
            add(t("attn_q_norm.weight"), &[16], false, &mut r, 0.1, 1.0);
            add(t("attn_k_norm.weight"), &[16], false, &mut r, 0.1, 1.0);
        }
        add(t("ffn_gate_inp.weight"), &[e, 8], false, &mut r, 0.6, 0.0);
        add(
            t("ffn_gate_exps.weight"),
            &[e, 32, 8],
            true,
            &mut r,
            0.25,
            0.0,
        );
        add(
            t("ffn_up_exps.weight"),
            &[e, 32, 8],
            true,
            &mut r,
            0.25,
            0.0,
        );
        add(
            t("ffn_down_exps.weight"),
            &[32, e, 8],
            true,
            &mut r,
            0.25,
            0.0,
        );
        add(
            t("ffn_gate_shexp.weight"),
            &[e, 32],
            true,
            &mut r,
            0.25,
            0.0,
        );
        add(t("ffn_up_shexp.weight"), &[e, 32], true, &mut r, 0.25, 0.0);
        add(
            t("ffn_down_shexp.weight"),
            &[32, e],
            true,
            &mut r,
            0.25,
            0.0,
        );
        add(
            t("ffn_gate_inp_shexp.weight"),
            &[e],
            false,
            &mut r,
            0.5,
            0.0,
        );
    }
    write_gguf(&meta, &ts, 32)
}

/// Writes the tiny model to a temp file and returns its path (callers delete it).
pub fn tiny_model_file(tag: &str, seed: u64, quantised: bool) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "strata-tiny-{tag}-{}-{seed}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, tiny_model_bytes(seed, quantised)).unwrap();
    p
}

/// A tiny random `qwen4exp` model (hyper-connections, no per-layer-embedding block, dense attention range only).
pub fn tiny_qwen4_bytes(seed: u64) -> Vec<u8> {
    tiny_qwen4_with(seed, &[])
}

/// As [`tiny_qwen4_bytes`], with `extra` metadata keys added or replacing the defaults.
pub fn tiny_qwen4_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_qwen4_impl(seed, extra, None)
}

/// A tiny qwen4exp model with a NaN planted in the first value of the tensor `poison`.
pub fn tiny_qwen4_poisoned(seed: u64, poison: &str) -> Vec<u8> {
    tiny_qwen4_impl(seed, &[], Some(poison))
}

fn tiny_qwen4_impl(seed: u64, extra: &[(&str, Value)], poison: Option<&str>) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let (hc, rank) = (2u64, 8u64);
    let dh = hc * E as u64;
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("qwen4exp.{s}");
    let mut meta = vec![
        kv("general.architecture", Value::Str("qwen4exp".into())),
        kv(&p("block_count"), Value::U32(4)),
        kv(&p("embedding_length"), Value::U32(E as u32)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(&p("attention.head_count_kv"), Value::U32(2)),
        kv(&p("attention.key_length"), Value::U32(16)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        kv(&p("attention.indexer.top_k"), Value::U32(64)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("expert_feed_forward_length"), Value::U32(32)),
        kv(&p("expert_shared_feed_forward_length"), Value::U32(32)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("rope.dimension_count"), Value::U32(8)),
        kv(&p("full_attention_interval"), Value::U32(4)),
        kv(&p("hyper_connection.count"), Value::U32(hc as u32)),
        kv(&p("hyper_connection.low_rank"), Value::U32(rank as u32)),
        kv(&p("ssm.conv_kernel"), Value::U32(4)),
        kv(&p("ssm.state_size"), Value::U32(16)),
        kv(&p("ssm.group_count"), Value::U32(2)),
        kv(&p("ssm.time_step_rank"), Value::U32(4)),
        kv(&p("ssm.inner_size"), Value::U32(64)),
    ];
    for (k, v) in extra {
        // `tokenizer.*` keys are not architecture-prefixed (a test can add a tokenizer this way)
        let key = if k.starts_with("tokenizer.") {
            (*k).to_owned()
        } else {
            p(k)
        };
        meta.retain(|(have, _)| have != &key);
        meta.push((key, v.clone()));
    }
    meta.sort_by(|a, b| a.0.cmp(&b.0));
    let mut ts: Vec<TensorSpec> = Vec::new();
    let mut add = |name: String, dims: &[u64], r: &mut Rng, scale: f32, offset: f32| {
        let n: usize = dims.iter().product::<u64>() as usize;
        let mut data = f32_bytes(r, n, scale, offset);
        if poison == Some(name.as_str()) {
            data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        }
        ts.push(TensorSpec {
            name,
            dims: dims.to_vec(),
            ty: GgmlType::F32,
            data,
        });
    };
    let e = E as u64;
    add(
        "token_embd.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.5,
        0.0,
    );
    add(
        "output.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.3,
        0.0,
    );
    let qsa = extra
        .iter()
        .any(|(k, _)| *k == "attention.indexer.head_count");
    let ple_layer = extra
        .iter()
        .find(|(k, _)| *k == "ple.layers")
        .and_then(|(_, v)| match v {
            Value::Array(a) => match a.first() {
                Some(Value::U32(l)) => Some(*l as usize),
                _ => None,
            },
            _ => None,
        });
    if ple_layer.is_some() {
        add(
            "per_layer_token_embd.weight".into(),
            &[16, 400],
            &mut r,
            0.5,
            0.0,
        );
    }
    add("output_hc_norm.weight".into(), &[dh], &mut r, 0.1, 1.0);
    add(
        "output_hc_down.weight".into(),
        &[dh, rank],
        &mut r,
        0.2,
        0.0,
    );
    add("output_hc_up.weight".into(), &[rank, dh], &mut r, 0.2, 0.0);
    for il in 0..4 {
        let t = |s: &str| format!("blk.{il}.{s}");
        for hcn in ["hc_attn", "hc_ffn"] {
            add(t(&format!("{hcn}_norm.weight")), &[dh], &mut r, 0.1, 1.0);
            add(
                t(&format!("{hcn}_down.weight")),
                &[dh, rank],
                &mut r,
                0.2,
                0.0,
            );
            add(
                t(&format!("{hcn}_up.weight")),
                &[rank, dh],
                &mut r,
                0.2,
                0.0,
            );
            add(
                t(&format!("{hcn}_inject.weight")),
                &[dh, hc],
                &mut r,
                0.2,
                0.0,
            );
        }
        if il < 3 {
            add(t("attn_qkv.weight"), &[e, 128], &mut r, 0.25, 0.0);
            add(t("attn_gate.weight"), &[e, 64], &mut r, 0.25, 0.0);
            add(t("ssm_conv1d.weight"), &[4, 128], &mut r, 0.5, 0.0);
            add(t("ssm_dt.bias"), &[4], &mut r, 0.5, 0.0);
            add(t("ssm_a"), &[4], &mut r, 0.4, -0.6);
            add(t("ssm_beta.weight"), &[e, 4], &mut r, 0.3, 0.0);
            add(t("ssm_alpha.weight"), &[e, 4], &mut r, 0.3, 0.0);
            add(t("ssm_norm.weight"), &[16], &mut r, 0.1, 1.0);
            add(t("ssm_out.weight"), &[64, e], &mut r, 0.25, 0.0);
        } else {
            add(t("attn_q.weight"), &[e, 128], &mut r, 0.25, 0.0);
            add(t("attn_k.weight"), &[e, 32], &mut r, 0.25, 0.0);
            add(t("attn_v.weight"), &[e, 32], &mut r, 0.25, 0.0);
            add(t("attn_output.weight"), &[64, e], &mut r, 0.25, 0.0);
            add(t("attn_q_norm.weight"), &[16], &mut r, 0.1, 1.0);
            add(t("attn_k_norm.weight"), &[16], &mut r, 0.1, 1.0);
        }
        if qsa && il == 3 {
            add(t("indexer.q_proj.weight"), &[e, 32], &mut r, 0.4, 0.0);
            add(t("indexer.k_proj.weight"), &[e, 16], &mut r, 0.4, 0.0);
            add(t("indexer.q_norm.weight"), &[16], &mut r, 0.1, 1.0);
            add(t("indexer.k_norm.weight"), &[16], &mut r, 0.1, 1.0);
        }
        if ple_layer == Some(il) {
            add(t("ple_key.weight"), &[e, dh], &mut r, 0.25, 0.0);
            add(t("ple_value.weight"), &[e, e], &mut r, 0.25, 0.0);
            add(t("ple_norm_key.weight"), &[dh], &mut r, 0.1, 1.0);
            add(t("ple_norm_query.weight"), &[dh], &mut r, 0.1, 1.0);
            add(t("ple_norm_conv.weight"), &[dh], &mut r, 0.1, 1.0);
            add(t("ple_conv1d.weight"), &[3, dh], &mut r, 0.5, 0.0);
        }
        add(t("ffn_gate_inp.weight"), &[e, 8], &mut r, 0.6, 0.0);
        add(t("ffn_gate_exps.weight"), &[e, 32, 8], &mut r, 0.25, 0.0);
        add(t("ffn_up_exps.weight"), &[e, 32, 8], &mut r, 0.25, 0.0);
        add(t("ffn_down_exps.weight"), &[32, e, 8], &mut r, 0.25, 0.0);
        add(t("ffn_gate_shexp.weight"), &[e, 32], &mut r, 0.25, 0.0);
        add(t("ffn_up_shexp.weight"), &[e, 32], &mut r, 0.25, 0.0);
        add(t("ffn_down_shexp.weight"), &[32, e], &mut r, 0.25, 0.0);
        add(t("ffn_gate_inp_shexp.weight"), &[e], &mut r, 0.5, 0.0);
    }
    write_gguf(&meta, &ts, 32)
}

/// Writes the tiny qwen4exp model to a temp file (callers delete it).
pub fn tiny_qwen4_file(tag: &str, seed: u64) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "strata-tiny4-{tag}-{}-{seed}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, tiny_qwen4_bytes(seed)).unwrap();
    p
}

/// A tiny qwen4exp model with a per-layer-embedding block on layer 1.
pub fn tiny_qwen4_ple_bytes(seed: u64) -> Vec<u8> {
    let u = |v: &[u64]| Value::Array(v.iter().map(|x| Value::U64(*x)).collect());
    tiny_qwen4_with(
        seed,
        &[
            ("ple.layers", Value::Array(vec![Value::U32(1)])),
            ("ple.ngram_size", Value::U32(3)),
            ("ple.heads_per_ngram", Value::U32(2)),
            ("ple.conv_kernel", Value::U32(3)),
            ("ple.eos_token_id", Value::U32(2)),
            ("embedding_length_per_layer_input", Value::U32(16)),
            (
                "ple.layer_multipliers",
                u(&[1_000_003, 998_244_353, 19_260_817]),
            ),
            ("ple.head_offsets", u(&[0, 100, 200, 300])),
            ("ple.head_vocab_sizes", u(&[97, 89, 83, 79])),
        ],
    )
}

/// A tiny qwen4exp model whose last layer is a sparse (QSA) attention layer: 2 indexer heads of 16, blocks of 4
/// cells and a budget of `top_k = 8` blocks' worth, i.e. 11 cells, so a context of a few dozen tokens is sparse.
pub fn tiny_qwen4_qsa_bytes(seed: u64) -> Vec<u8> {
    tiny_qwen4_with(
        seed,
        &[
            ("attention.indexer.head_count", Value::U32(2)),
            ("attention.indexer.key_length", Value::U32(16)),
            ("attention.indexer.top_k", Value::U32(8)),
            (
                "attention.compress_ratios",
                Value::Array(vec![
                    Value::U32(0),
                    Value::U32(0),
                    Value::U32(0),
                    Value::U32(4),
                ]),
            ),
        ],
    )
}
