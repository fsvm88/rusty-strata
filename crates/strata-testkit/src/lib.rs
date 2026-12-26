//! Hermetic fixtures and oracle helpers shared by the integration tests of every crate: tiny random models written as
//! real GGUF files (starting with `qwen35moe`), the MoE oracle harness, and the device-backend fixture writers.
//!
//! This is a test-only crate (`publish = false`, never a dependency of a shipped binary). It exists so the fixtures are
//! compiled once instead of being `#[path]`-included and recompiled by every integration-test binary.
#![allow(dead_code, missing_docs)]
// The crate is test-only, but the CI panic-policy step compiles the workspace's libs (`--lib --bins`); its helpers
// panic on purpose (fixture invariants, test-side `unwrap`s), so the panic family is allowed here by construction.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable
)]

pub mod dense_chunks;
pub mod device;
pub mod expert_chunks;
pub mod experts;
pub mod faults;
pub mod moe_engine;
pub mod moe_trio;
pub mod oracle;
pub mod q8_extremes;
pub mod require;
pub mod vram;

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

/// Random Q8_0 blocks with quants of both signs (zero mean), for fixtures whose products must not add up coherently.
fn q8_signed_bytes(r: &mut Rng, n_elems: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..n_elems / 32 {
        let d = strata_gguf::f32_to_f16(0.004 + 0.002 * r.next());
        out.extend(d.to_le_bytes());
        out.extend((0..32).map(|_| ((r.next() - 0.5) * 200.0) as i8 as u8));
    }
    out
}

/// Random MXFP4 blocks: a small E8M0 scale (2^-9 .. 2^-7), arbitrary nibbles.
fn mxfp4_bytes(r: &mut Rng, n_elems: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for _ in 0..n_elems / 32 {
        out.push(118 + ((r.next() + 1.0) * 1.49) as u8);
        out.extend((0..16).map(|_| ((r.next() + 1.0) * 127.9) as u8));
    }
    out
}

pub fn tiny_model_bytes(seed: u64, quantised: bool) -> Vec<u8> {
    tiny_model_impl(seed, quantised, None, &[], false)
}

/// A tiny random dense `qwen35` model: the [`tiny_model_bytes`] layers (three gated delta-net layers, then attention) with
/// a dense SwiGLU FFN of width 96 in every layer instead of experts (queue item Q1); `quantised` makes the big matrices Q8_0.
pub fn tiny_qwen35_dense_bytes(seed: u64, quantised: bool) -> Vec<u8> {
    tiny_model_impl(seed, quantised, None, &[], true)
}

/// As [`tiny_qwen35_dense_bytes`] with `extra` metadata keys (`tokenizer.*` and `prism.*` as they are, others get the `qwen35.` prefix).
pub fn tiny_qwen35_dense_with(seed: u64, quantised: bool, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_model_impl(seed, quantised, None, extra, true)
}

/// The parts of [`tiny_qwen35_dense_with`] (metadata and tensors) for tests that rewrite tensors before writing.
pub fn tiny_qwen35_dense_parts(
    seed: u64,
    extra: &[(&str, Value)],
) -> (Vec<(String, Value)>, Vec<TensorSpec>) {
    tiny_model_parts(seed, false, None, extra, true)
}

/// As [`tiny_model_bytes`] with a NaN planted in the first value of the (f32) tensor `poison`.
pub fn tiny_model_poisoned(seed: u64, poison: &str) -> Vec<u8> {
    tiny_model_impl(seed, false, Some(poison), &[], false)
}

fn tiny_model_impl(
    seed: u64,
    quantised: bool,
    poison: Option<&str>,
    extra: &[(&str, Value)],
    dense: bool,
) -> Vec<u8> {
    let (meta, ts) = tiny_model_parts(seed, quantised, poison, extra, dense);
    write_gguf(&meta, &ts, 32)
}

/// The metadata and tensors of the tiny `qwen35moe` / dense `qwen35` model, before they are written (tests that rewrite
/// tensors, such as the Hadamard fold, start from these).
pub fn tiny_model_parts(
    seed: u64,
    quantised: bool,
    poison: Option<&str>,
    extra: &[(&str, Value)],
    dense: bool,
) -> (Vec<(String, Value)>, Vec<TensorSpec>) {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let arch = if dense { "qwen35" } else { "qwen35moe" };
    let mut meta = vec![
        kv("general.architecture", Value::Str(arch.into())),
        kv(&format!("{arch}.block_count"), Value::U32(4)),
        kv(&format!("{arch}.embedding_length"), Value::U32(E as u32)),
        kv(&format!("{arch}.attention.head_count"), Value::U32(4)),
        kv(&format!("{arch}.attention.head_count_kv"), Value::U32(2)),
        kv(&format!("{arch}.attention.key_length"), Value::U32(16)),
        kv(
            &format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-6),
        ),
        kv(&format!("{arch}.rope.freq_base"), Value::F32(10000.0)),
        kv(&format!("{arch}.rope.dimension_count"), Value::U32(8)),
        kv(&format!("{arch}.full_attention_interval"), Value::U32(4)),
        kv(&format!("{arch}.ssm.conv_kernel"), Value::U32(4)),
        kv(&format!("{arch}.ssm.state_size"), Value::U32(16)),
        kv(&format!("{arch}.ssm.group_count"), Value::U32(2)),
        kv(&format!("{arch}.ssm.time_step_rank"), Value::U32(4)),
        kv(&format!("{arch}.ssm.inner_size"), Value::U32(64)),
    ];
    if dense {
        meta.push(kv(&format!("{arch}.feed_forward_length"), Value::U32(96)));
    } else {
        meta.push(kv(&format!("{arch}.expert_count"), Value::U32(8)));
        meta.push(kv(&format!("{arch}.expert_used_count"), Value::U32(2)));
        meta.push(kv(
            &format!("{arch}.expert_feed_forward_length"),
            Value::U32(32),
        ));
        meta.push(kv(
            &format!("{arch}.expert_shared_feed_forward_length"),
            Value::U32(32),
        ));
    }
    for (k, v) in extra {
        // `tokenizer.*` keys are not architecture-prefixed (as in tiny_qwen4_impl); others are qwen35moe keys
        let key = if k.starts_with("tokenizer.") || k.starts_with("prism.") {
            (*k).to_owned()
        } else {
            format!("{arch}.{k}")
        };
        meta.retain(|(have, _)| have != &key);
        meta.push((key, v.clone()));
    }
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
        if dense {
            add(t("ffn_gate.weight"), &[e, 96], true, &mut r, 0.25, 0.0);
            add(t("ffn_up.weight"), &[e, 96], true, &mut r, 0.25, 0.0);
            add(t("ffn_down.weight"), &[96, e], true, &mut r, 0.25, 0.0);
        } else {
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
    }
    (meta, ts)
}

/// Writes the tiny model to a temp file and returns its path (callers delete it).
/// As [`tiny_model_bytes`] (unquantised), with `extra` metadata keys added or replacing the defaults (`tokenizer.*`
/// keys as they are; other keys get the `qwen35moe.` prefix).
pub fn tiny_model_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_model_impl(seed, false, None, extra, false)
}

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
    let (meta, ts) = tiny_qwen4_parts(seed, extra, poison);
    write_gguf(&meta, &ts, 32)
}

/// The metadata and tensors of the tiny qwen4exp model, for callers that compose them with another file's (the
/// embedded draft-head fixture of [`tiny_qwen4_embedded_bytes`], S17-R006).
/// The parts of [`tiny_qwen4_with`] (metadata and tensors) for tests that rewrite a tensor before writing.
pub fn tiny_qwen4_parts(
    seed: u64,
    extra: &[(&str, Value)],
    poison: Option<&str>,
) -> (Vec<(String, Value)>, Vec<TensorSpec>) {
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
    (meta, ts)
}

/// The tiny qwen4exp model packed the way the llama.cpp converter writes the Qwen4-35B-A3B GGUFs (S04-R071..R073): the same weights as
/// [`tiny_qwen4_with`] for the same seed, but with `attn_qkv`+`attn_gate`, `ssm_beta`+`ssm_alpha` and `hc_*_down`+`hc_*_inject` stored
/// as one tensor each (rows concatenated in that order), and a fifth block that is the MTP layer (`nextn_predict_layers = 1`,
/// `block_count = 5`, `attention.recurrent_layers` with five entries, an attention + MoE block `blk.4.*` and the `nextn.*` tensors).
/// A loader that runs `blk.4` as a main layer gives different logits from the unpacked model; one that does not know the fused names
/// refuses the file.
pub fn tiny_qwen4_packed_parts(
    seed: u64,
    extra: &[(&str, Value)],
) -> (Vec<(String, Value)>, Vec<TensorSpec>) {
    let (mut meta, ts) = tiny_qwen4_parts(seed, extra, None);
    let p = |s: &str| format!("qwen4exp.{s}");
    let by_name: std::collections::HashMap<String, TensorSpec> =
        ts.iter().cloned().map(|t| (t.name.clone(), t)).collect();
    // (merged name suffix, first part, second part)
    let pairs: Vec<(String, String, String)> = {
        let mut v = Vec::new();
        for il in 0..4 {
            let t = |s: &str| format!("blk.{il}.{s}");
            v.push((
                t("attn_qkv_gate.weight"),
                t("attn_qkv.weight"),
                t("attn_gate.weight"),
            ));
            v.push((
                t("ssm_beta_alpha.weight"),
                t("ssm_beta.weight"),
                t("ssm_alpha.weight"),
            ));
            for hcn in ["hc_attn", "hc_ffn"] {
                v.push((
                    t(&format!("{hcn}_down_inject.weight")),
                    t(&format!("{hcn}_down.weight")),
                    t(&format!("{hcn}_inject.weight")),
                ));
            }
        }
        v
    };
    let mut out: Vec<TensorSpec> = Vec::new();
    let mut dropped = std::collections::HashSet::new();
    let mut merged_at = std::collections::HashMap::new();
    for (m, a, b) in &pairs {
        if let (Some(ta), Some(tb)) = (by_name.get(a), by_name.get(b)) {
            assert_eq!(ta.dims[0], tb.dims[0], "{a}/{b} must share the input width");
            let mut data = ta.data.clone();
            data.extend_from_slice(&tb.data);
            merged_at.insert(
                a.clone(),
                TensorSpec {
                    name: m.clone(),
                    dims: vec![ta.dims[0], ta.dims[1] + tb.dims[1]],
                    ty: ta.ty,
                    data,
                },
            );
            dropped.insert(b.clone());
        }
    }
    for t in &ts {
        if dropped.contains(&t.name) {
            continue;
        }
        out.push(merged_at.remove(&t.name).unwrap_or_else(|| t.clone()));
    }
    // the MTP layer: an attention + MoE block (a copy of the last main layer's, so it is a valid layer) and the nextn tensors
    let n_main = 4;
    let last = format!("blk.{}.", n_main - 1);
    let mtp = format!("blk.{n_main}.");
    let copies: Vec<TensorSpec> = out
        .iter()
        .filter(|t| t.name.starts_with(&last))
        .map(|t| TensorSpec {
            name: format!("{mtp}{}", &t.name[last.len()..]),
            ..t.clone()
        })
        .collect();
    out.extend(copies);
    let mut r = Rng(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
    let (e, hc, rank) = (E as u64, 2u64, 8u64);
    let dh = hc * e;
    for (name, dims, scale, offset) in [
        ("nextn.eh_proj.weight", vec![2 * e, e], 0.2f32, 0.0f32),
        ("nextn.enorm.weight", vec![e], 0.1, 1.0),
        ("nextn.hnorm.weight", vec![dh], 0.1, 1.0),
        ("nextn.hc_head_norm.weight", vec![dh], 0.1, 1.0),
        ("nextn.hc_head_down.weight", vec![dh, rank], 0.2, 0.0),
        ("nextn.hc_head_up.weight", vec![rank, dh], 0.2, 0.0),
    ] {
        let n: usize = dims.iter().product::<u64>() as usize;
        out.push(TensorSpec {
            name: format!("{mtp}{name}"),
            dims,
            ty: GgmlType::F32,
            data: f32_bytes(&mut r, n, scale, offset),
        });
    }
    meta.retain(|(k, _)| {
        k != &p("block_count")
            && k != &p("nextn_predict_layers")
            && k != &p("attention.recurrent_layers")
    });
    meta.push((p("block_count"), Value::U32(5)));
    meta.push((p("nextn_predict_layers"), Value::U32(1)));
    let recurrent = [true, true, true, false, false].map(Value::Bool).to_vec();
    meta.push((p("attention.recurrent_layers"), Value::Array(recurrent)));
    meta.sort_by(|a, b| a.0.cmp(&b.0));
    (meta, out)
}

/// The bytes of [`tiny_qwen4_packed_parts`] (no extra metadata).
pub fn tiny_qwen4_packed_bytes(seed: u64) -> Vec<u8> {
    let (meta, ts) = tiny_qwen4_packed_parts(seed, &[]);
    write_gguf(&meta, &ts, 32)
}

/// Writes the packed model to a temp file (callers delete it).
pub fn tiny_qwen4_packed_file(tag: &str, seed: u64) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "strata-tiny4pack-{tag}-{}-{seed}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, tiny_qwen4_packed_bytes(seed)).unwrap();
    path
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
    tiny_qwen4_ple_with(seed, &[])
}

/// As [`tiny_qwen4_ple_bytes`], with `extra` metadata keys added or replacing the PLE and default keys (same rules as
/// [`tiny_qwen4_with`]).
pub fn tiny_qwen4_ple_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    let u = |v: &[u64]| Value::Array(v.iter().map(|x| Value::U64(*x)).collect());
    let mut all: Vec<(&str, Value)> = vec![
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
    ];
    all.extend(extra.iter().cloned());
    tiny_qwen4_with(seed, &all)
}

/// A tiny qwen4exp model whose last layer is a sparse (QSA) attention layer: 2 indexer heads of 16, blocks of 4
/// cells and a budget of `top_k = 8` blocks' worth, i.e. 11 cells, so a context of a few dozen tokens is sparse.
pub fn tiny_qwen4_qsa_bytes(seed: u64) -> Vec<u8> {
    tiny_qwen4_qsa_with(seed, &[])
}

/// [`tiny_qwen4_qsa_bytes`] with `extra` metadata added or replacing the defaults.
pub fn tiny_qwen4_qsa_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    let mut all: Vec<(&str, Value)> = vec![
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
    ];
    all.extend(extra.iter().cloned());
    tiny_qwen4_with(seed, &all)
}

/// Options of the synthetic MTP draft file (see [`tiny_mtp_bytes`]). The default is the valid file.
#[derive(Clone)]
pub struct MtpFixture {
    /// `general.architecture` (the valid value is `qwen4exp-mtp`).
    pub arch: &'static str,
    /// Every F32 norm is written as zero (the effective gamma is then `1 + 0 = 1`, S06-R011).
    pub zero_norms: bool,
    /// Whether the three indexer tensors are written (the draft never reads them, S06-R010).
    pub indexer: bool,
    /// A tensor to leave out of the file.
    pub omit: Option<&'static str>,
    /// A tensor to write with other dims (same element count not required).
    pub reshape: Option<(&'static str, Vec<u64>)>,
}

impl Default for MtpFixture {
    fn default() -> Self {
        Self {
            arch: "qwen4exp-mtp",
            zero_norms: false,
            indexer: true,
            omit: None,
            reshape: None,
        }
    }
}

/// One tensor of the draft file: name, dims (innermost first), whether it is an RMS gamma, and the random scale.
type Spec = (String, Vec<u64>, bool, f32);

fn spec(name: &str, dims: Vec<u64>, norm: bool, scale: f32) -> Spec {
    (name.to_owned(), dims, norm, scale)
}

/// The tensors of one hyper-connection block under `prefix` (S06-R013).
fn hyper_specs(prefix: &str, dh: u64, rank: u64, hc: u64, inject: bool) -> Vec<Spec> {
    let mut v = vec![
        spec(&format!("{prefix}.hc_norm.weight"), vec![dh], true, 0.3),
        spec(
            &format!("{prefix}.input_mix_weight_down.weight"),
            vec![dh, rank],
            false,
            0.2,
        ),
        spec(
            &format!("{prefix}.input_mix_weight_up.weight"),
            vec![rank, dh],
            false,
            0.2,
        ),
    ];
    if inject {
        v.push(spec(
            &format!("{prefix}.block_inject_weight.weight"),
            vec![dh, hc],
            false,
            0.2,
        ));
    }
    v
}

/// A tiny `qwen4exp-mtp` draft file for the tiny qwen4exp model of [`tiny_qwen4_bytes`] (same `Hp4`: E=64, HC=2,
/// HCR=8, NH=4, HD=16, NKV=2, NE=8, K=2, FF=32, V=96). All tensors are F32 (Q2_0 blocks are 64 values, which does
/// not fit FF=32; the real file is Q2_0/BF16 and is checked by the ignored real-file test). Norms are written raw,
/// centred on zero, so the `1 + w` fold of S06-R011 is exercised.
pub fn tiny_mtp_bytes(seed: u64, fx: &MtpFixture) -> Vec<u8> {
    let (meta, ts) = tiny_mtp_parts(seed, fx);
    write_gguf(&meta, &ts, 32)
}

/// The metadata and tensors of the draft file, for the embedded fixture of [`tiny_qwen4_embedded_bytes`].
fn tiny_mtp_parts(seed: u64, fx: &MtpFixture) -> (Vec<(String, Value)>, Vec<TensorSpec>) {
    let mut r = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let (e, dh, rank, hc) = (E as u64, 2 * E as u64, 8u64, 2u64);
    let (hd, nh, nkv, ne, ff) = (16u64, 4u64, 2u64, 8u64, 32u64);
    let meta = vec![
        (
            "general.architecture".to_owned(),
            Value::Str(fx.arch.into()),
        ),
        (
            "strata.mtp.source".to_owned(),
            Value::Str("synthetic test fixture".into()),
        ),
    ];
    let mut list: Vec<Spec> = vec![
        spec("mtp.fc_embedding.weight", vec![e, e], false, 0.25),
        spec("mtp.fc_hidden.weight", vec![e, e], false, 0.25),
        spec("mtp.pre_fc_norm_embedding.weight", vec![e], true, 0.3),
        spec("mtp.pre_fc_norm_hidden.weight", vec![dh], true, 0.3),
    ];
    list.extend(hyper_specs(
        "mtp.hyper_connection_mixer",
        dh,
        rank,
        hc,
        false,
    ));
    list.extend(hyper_specs(
        "mtp.layers.0.attn_hyper_connection",
        dh,
        rank,
        hc,
        true,
    ));
    list.extend(hyper_specs(
        "mtp.layers.0.mlp_hyper_connection",
        dh,
        rank,
        hc,
        true,
    ));
    let l = "mtp.layers.0";
    list.extend([
        spec(
            &format!("{l}.self_attn.q_proj.weight"),
            vec![e, 2 * hd * nh],
            false,
            0.25,
        ),
        spec(
            &format!("{l}.self_attn.k_proj.weight"),
            vec![e, hd * nkv],
            false,
            0.25,
        ),
        spec(
            &format!("{l}.self_attn.v_proj.weight"),
            vec![e, hd * nkv],
            false,
            0.25,
        ),
        spec(
            &format!("{l}.self_attn.o_proj.weight"),
            vec![hd * nh, e],
            false,
            0.25,
        ),
        spec(&format!("{l}.self_attn.q_norm.weight"), vec![hd], true, 0.3),
        spec(&format!("{l}.self_attn.k_norm.weight"), vec![hd], true, 0.3),
        spec(&format!("{l}.mlp.gate.weight"), vec![e, ne], false, 0.6),
        spec(
            &format!("{l}.mlp.experts.gate_up_proj"),
            vec![e, 2 * ff, ne],
            false,
            0.25,
        ),
        spec(
            &format!("{l}.mlp.experts.down_proj"),
            vec![ff, e, ne],
            false,
            0.25,
        ),
        spec(
            &format!("{l}.mlp.shared_expert.gate_proj.weight"),
            vec![e, ff],
            false,
            0.25,
        ),
        spec(
            &format!("{l}.mlp.shared_expert.up_proj.weight"),
            vec![e, ff],
            false,
            0.25,
        ),
        spec(
            &format!("{l}.mlp.shared_expert.down_proj.weight"),
            vec![ff, e],
            false,
            0.25,
        ),
        spec(
            &format!("{l}.mlp.shared_expert_gate.weight"),
            vec![e, 1],
            false,
            0.5,
        ),
    ]);
    if fx.indexer {
        list.extend([
            spec(
                &format!("{l}.self_attn.indexer.index_qk_proj.weight"),
                vec![e, 20],
                false,
                0.3,
            ),
            spec(
                &format!("{l}.self_attn.indexer.q_layernorm.weight"),
                vec![8],
                true,
                0.3,
            ),
            spec(
                &format!("{l}.self_attn.indexer.k_layernorm.weight"),
                vec![8],
                true,
                0.3,
            ),
        ]);
    }
    let mut ts: Vec<TensorSpec> = Vec::new();
    for (name, dims, norm, scale) in list {
        if fx.omit == Some(name.as_str()) {
            continue;
        }
        let dims = match &fx.reshape {
            Some((n, d)) if *n == name.as_str() => d.clone(),
            _ => dims,
        };
        let n: usize = dims.iter().product::<u64>() as usize;
        let data = if norm && fx.zero_norms {
            vec![0u8; 4 * n]
        } else {
            f32_bytes(&mut r, n, scale, 0.0)
        };
        ts.push(TensorSpec {
            name,
            dims,
            ty: GgmlType::F32,
            data,
        });
    }
    (meta, ts)
}

/// Writes the draft file for [`tiny_mtp_bytes`] to a temp file (callers delete it).
pub fn tiny_mtp_file(tag: &str, seed: u64, fx: &MtpFixture) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "strata-tinymtp-{tag}-{}-{seed}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, tiny_mtp_bytes(seed, fx)).unwrap();
    p
}

/// The tiny qwen4exp model with the draft-head tensors embedded in the same file (S17-R006): its two halves are byte
/// for byte the tensors of [`tiny_qwen4_bytes`] and [`tiny_mtp_bytes`] for the same seed, so a drafter bound to this
/// file proposes exactly what one bound to the sibling file does.
pub fn tiny_qwen4_embedded_bytes(seed: u64, fx: &MtpFixture) -> Vec<u8> {
    tiny_qwen4_embedded_with(seed, &[], fx)
}

/// As [`tiny_qwen4_embedded_bytes`], with `extra` main-model metadata (the server fixtures add a tokenizer).
pub fn tiny_qwen4_embedded_with(seed: u64, extra: &[(&str, Value)], fx: &MtpFixture) -> Vec<u8> {
    let (mut meta, mut ts) = tiny_qwen4_parts(seed, extra, None);
    let (mmeta, mts) = tiny_mtp_parts(seed, fx);
    // the main file keeps `general.architecture = qwen4exp`; the draft half contributes its tensors and metadata
    // (everything but its architecture key)
    meta.extend(
        mmeta
            .into_iter()
            .filter(|(k, _)| k != "general.architecture"),
    );
    ts.extend(mts);
    write_gguf(&meta, &ts, 32)
}

/// Writes the embedded fixture to a temp file (callers delete it).
pub fn tiny_qwen4_embedded_file(tag: &str, seed: u64, fx: &MtpFixture) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "strata-tiny4emb-{tag}-{}-{seed}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, tiny_qwen4_embedded_bytes(seed, fx)).unwrap();
    p
}

/// Options of the synthetic `qwen3moe`, `qwen2moe` and Mixtral models (see [`tiny_qwen3moe_opts`], [`tiny_qwen2moe_opts`]
/// and [`tiny_mixtral_opts`]). The three per-arch names are aliases of this type: the fields are the same. The default is
/// the valid untied F32 model.
#[derive(Clone, Default)]
pub struct MoeOpts {
    /// Metadata to add or replace: `tokenizer.*` keys as they are, other keys get the arch's prefix.
    pub meta: Vec<(String, Value)>,
    /// Metadata keys (full names) to leave out of the file.
    pub drop_meta: Vec<String>,
    /// Tensors (full names) to leave out.
    pub omit: Vec<String>,
    /// Tensors (full names) to write with these dims instead of the valid ones (the data length follows the dims).
    pub dims: Vec<(String, Vec<u64>)>,
    /// Extra F32 tensors (full name, dims) to write.
    pub extra: Vec<(String, Vec<u64>)>,
    /// Write the large matrices and expert stacks as Q8_0 instead of F32.
    pub quantised: bool,
}

/// Options of the synthetic `qwen3moe` model (see [`tiny_qwen3moe_opts`]).
pub type Qwen3Opts = MoeOpts;
/// Options of the synthetic `qwen2moe` model (see [`tiny_qwen2moe_opts`]).
pub type Qwen2Opts = MoeOpts;
/// Options of the synthetic Mixtral model (`general.architecture = llama` with experts; see [`tiny_mixtral_opts`]).
pub type MixtralOpts = MoeOpts;

/// What differs between the three synthetic MoE fixtures. Everything else (the three layers, the widths, the vocabulary,
/// the random stream and the order in which the tensors draw from it) is shared by [`moe_fixture`].
struct MoeShape {
    /// `general.architecture`, and the prefix of the arch's own metadata keys.
    arch: &'static str,
    /// `feed_forward_length`, when the arch writes it.
    feed_forward: Option<u32>,
    /// `expert_feed_forward_length`, when the arch writes it.
    expert_ff: Option<u32>,
    /// The shared expert's width (`expert_shared_feed_forward_length` and its tensors), when the arch has one.
    shared: Option<u64>,
    /// The QKV biases (`attn_{q,k,v}.bias`).
    biases: bool,
    /// The per-head RMS norm of the query and key (`attn_{q,k}_norm.weight`).
    qk_norm: bool,
    /// A dense SwiGLU FFN (`ffn_{gate,up,down}.weight` of width `feed_forward`) instead of routed experts: no
    /// `expert_count`/`expert_used_count` keys and no router or expert tensors (`qwen3`).
    dense: bool,
}

const QWEN3MOE: MoeShape = MoeShape {
    arch: "qwen3moe",
    feed_forward: None,
    expert_ff: Some(32),
    shared: None,
    biases: false,
    qk_norm: true,
    dense: false,
};
const QWEN3: MoeShape = MoeShape {
    arch: "qwen3",
    feed_forward: Some(96),
    expert_ff: None,
    shared: None,
    biases: false,
    qk_norm: true,
    dense: true,
};
const QWEN2MOE: MoeShape = MoeShape {
    arch: "qwen2moe",
    feed_forward: Some(96),
    expert_ff: Some(32),
    shared: Some(64),
    biases: true,
    qk_norm: false,
    dense: false,
};
const MIXTRAL: MoeShape = MoeShape {
    arch: "llama",
    feed_forward: Some(32),
    expert_ff: None,
    shared: None,
    biases: true,
    qk_norm: false,
    dense: false,
};

/// The synthetic MoE model of `shape` with `seed` and options `o`: 3 layers, width 64, 4 query and 2 kv heads of 16, 8
/// experts with 2 used and width 32, vocabulary [`N_VOCAB`], output untied unless `o.omit` drops it.
fn moe_fixture(shape: &MoeShape, seed: u64, o: &MoeOpts) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("{}.{s}", shape.arch);
    let mut meta = vec![
        kv("general.architecture", Value::Str(shape.arch.into())),
        kv(&p("block_count"), Value::U32(3)),
        // required by llama.cpp's loader (the fork); this engine does not read it
        kv(&p("context_length"), Value::U32(256)),
        kv(&p("embedding_length"), Value::U32(64)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(&p("attention.head_count_kv"), Value::U32(2)),
        kv(&p("attention.key_length"), Value::U32(16)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("rope.dimension_count"), Value::U32(16)),
    ];
    if !shape.dense {
        meta.push(kv(&p("expert_count"), Value::U32(8)));
        meta.push(kv(&p("expert_used_count"), Value::U32(2)));
    }
    if let Some(w) = shape.feed_forward {
        meta.push(kv(&p("feed_forward_length"), Value::U32(w)));
    }
    if let Some(w) = shape.expert_ff {
        meta.push(kv(&p("expert_feed_forward_length"), Value::U32(w)));
    }
    if let Some(w) = shape.shared {
        meta.push(kv(
            &p("expert_shared_feed_forward_length"),
            Value::U32(w as u32),
        ));
    }
    for (k, v) in &o.meta {
        let key = if k.starts_with("tokenizer.")
            || k.starts_with("prism.")
            || k.starts_with("general.")
        {
            k.clone()
        } else {
            p(k)
        };
        meta.retain(|(have, _)| have != &key);
        meta.push((key, v.clone()));
    }
    meta.retain(|(k, _)| !o.drop_meta.contains(k));
    meta.sort_by(|a, b| a.0.cmp(&b.0));

    // (name, dims innermost first, big (quantisable), scale, offset)
    let mut specs: Vec<(String, Vec<u64>, bool, f32, f32)> = Vec::new();
    let mut push = |name: &str, dims: &[u64], big: bool, scale: f32, offset: f32| {
        specs.push((name.to_owned(), dims.to_vec(), big, scale, offset));
    };
    let (e, v, hd) = (64u64, N_VOCAB as u64, 16u64);
    push("token_embd.weight", &[e, v], true, 0.5, 0.0);
    push("output_norm.weight", &[e], false, 0.1, 1.0);
    push("output.weight", &[e, v], true, 0.3, 0.0);
    for il in 0..3 {
        let t = |s: &str| format!("blk.{il}.{s}");
        push(&t("attn_norm.weight"), &[e], false, 0.1, 1.0);
        push(&t("attn_q.weight"), &[e, 4 * hd], true, 0.25, 0.0);
        if shape.biases {
            push(&t("attn_q.bias"), &[4 * hd], false, 0.2, 0.0);
        }
        push(&t("attn_k.weight"), &[e, 2 * hd], true, 0.25, 0.0);
        if shape.biases {
            push(&t("attn_k.bias"), &[2 * hd], false, 0.2, 0.0);
        }
        push(&t("attn_v.weight"), &[e, 2 * hd], true, 0.25, 0.0);
        if shape.biases {
            push(&t("attn_v.bias"), &[2 * hd], false, 0.2, 0.0);
        }
        push(&t("attn_output.weight"), &[4 * hd, e], true, 0.25, 0.0);
        if shape.qk_norm {
            push(&t("attn_q_norm.weight"), &[hd], false, 0.1, 1.0);
            push(&t("attn_k_norm.weight"), &[hd], false, 0.1, 1.0);
        }
        push(&t("ffn_norm.weight"), &[e], false, 0.1, 1.0);
        if shape.dense {
            let ff = u64::from(
                shape
                    .feed_forward
                    .expect("a dense shape has feed_forward_length"),
            );
            push(&t("ffn_gate.weight"), &[e, ff], true, 0.25, 0.0);
            push(&t("ffn_up.weight"), &[e, ff], true, 0.25, 0.0);
            push(&t("ffn_down.weight"), &[ff, e], true, 0.25, 0.0);
        } else {
            push(&t("ffn_gate_inp.weight"), &[e, 8], false, 0.6, 0.0);
            push(&t("ffn_gate_exps.weight"), &[e, 32, 8], true, 0.25, 0.0);
            push(&t("ffn_up_exps.weight"), &[e, 32, 8], true, 0.25, 0.0);
            push(&t("ffn_down_exps.weight"), &[32, e, 8], true, 0.25, 0.0);
        }
        if let Some(nsh) = shape.shared {
            push(&t("ffn_gate_inp_shexp.weight"), &[e], false, 0.5, 0.0);
            push(&t("ffn_gate_shexp.weight"), &[e, nsh], true, 0.25, 0.0);
            push(&t("ffn_up_shexp.weight"), &[e, nsh], true, 0.25, 0.0);
            push(&t("ffn_down_shexp.weight"), &[nsh, e], true, 0.25, 0.0);
        }
    }
    for (name, dims) in &o.extra {
        specs.push((name.clone(), dims.clone(), false, 0.2, 0.0));
    }
    let mut ts: Vec<TensorSpec> = Vec::new();
    for (name, dims, big, scale, offset) in specs {
        if o.omit.contains(&name) {
            continue;
        }
        let dims = o
            .dims
            .iter()
            .find(|(n, _)| *n == name)
            .map_or(dims, |(_, d)| d.clone());
        let n: usize = dims.iter().product::<u64>() as usize;
        let (ty, data) = if big && o.quantised {
            (GgmlType::Q8_0, q8_bytes(&mut r, n))
        } else {
            (GgmlType::F32, f32_bytes(&mut r, n, scale, offset))
        };
        ts.push(TensorSpec {
            name,
            dims,
            ty,
            data,
        });
    }
    write_gguf(&meta, &ts, 32)
}

/// Writes a MoE fixture's `bytes` to a unique temp file named `{prefix}-{tag}-{pid}-{seed}-{n}.gguf` (callers delete it).
fn moe_file(prefix: &str, tag: &str, seed: u64, bytes: Vec<u8>) -> PathBuf {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "{prefix}-{tag}-{}-{seed}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&p, bytes).unwrap();
    p
}

/// The valid untied F32 `qwen3moe` model of [`tiny_qwen3moe_opts`] with `seed`.
pub fn tiny_qwen3moe_bytes(seed: u64) -> Vec<u8> {
    tiny_qwen3moe_opts(seed, &MoeOpts::default())
}

/// A tiny random `qwen3moe` model: 3 layers, width 64, 4 query heads and 2 kv heads of 16, 8 experts with 2 used and
/// width 32, vocabulary [`N_VOCAB`], plain GQA with QK-norm and no output gate, no shared expert (spec S17b).
pub fn tiny_qwen3moe_opts(seed: u64, o: &Qwen3Opts) -> Vec<u8> {
    moe_fixture(&QWEN3MOE, seed, o)
}

/// A tiny random dense `qwen3` model: the [`tiny_qwen3moe_opts`] attention (3 layers, width 64, 4 query and 2 kv heads of
/// 16, QK-norm) with a dense SwiGLU FFN of width 96 in every layer, vocabulary [`N_VOCAB`], output untied (queue item Q1).
pub fn tiny_qwen3_dense_opts(seed: u64, o: &Qwen3Opts) -> Vec<u8> {
    moe_fixture(&QWEN3, seed, o)
}

/// Writes the valid model of [`tiny_qwen3moe_bytes`] to a temp file (callers delete it).
pub fn tiny_qwen3moe_file(tag: &str, seed: u64) -> PathBuf {
    moe_file("strata-tiny3", tag, seed, tiny_qwen3moe_bytes(seed))
}

/// The valid untied F32 `qwen2moe` model of [`tiny_qwen2moe_opts`] with `seed`.
pub fn tiny_qwen2moe_bytes(seed: u64) -> Vec<u8> {
    tiny_qwen2moe_opts(seed, &MoeOpts::default())
}

/// A tiny random `qwen2moe` model: 3 layers, width 64, 4 query heads and 2 kv heads of 16 (so `n_head * head_dim = n_embd`),
/// QKV biases, plain RoPE (no QK-norm), 8 routed experts with 2 used (width 32, weights not renormalised), a shared expert of
/// width 64 with a sigmoid gate, vocabulary [`N_VOCAB`], output untied (spec S17c). `feed_forward_length` is 96, so the
/// shared-expert fallback (when its own key is dropped) is distinguishable.
pub fn tiny_qwen2moe_opts(seed: u64, o: &Qwen2Opts) -> Vec<u8> {
    moe_fixture(&QWEN2MOE, seed, o)
}

/// Writes the valid model of [`tiny_qwen2moe_bytes`] to a temp file (callers delete it).
pub fn tiny_qwen2moe_file(tag: &str, seed: u64) -> PathBuf {
    moe_file("strata-tiny2", tag, seed, tiny_qwen2moe_bytes(seed))
}

/// The valid untied F32 Mixtral model of [`tiny_mixtral_opts`] with `seed`.
pub fn tiny_mixtral_bytes(seed: u64) -> Vec<u8> {
    tiny_mixtral_opts(seed, &MoeOpts::default())
}

/// A tiny random Mixtral model (`general.architecture = llama`, `llama.expert_count = 8`): 3 layers, width 64, 4 query and
/// 2 kv heads of 16, QKV biases, NORM RoPE with base 10000 over the full head, 8 experts with 2 used and width 32
/// (`feed_forward_length`, the reference's expert width), renormalised top-k, no shared expert, vocabulary [`N_VOCAB`],
/// output untied (spec S17d).
pub fn tiny_mixtral_opts(seed: u64, o: &MixtralOpts) -> Vec<u8> {
    moe_fixture(&MIXTRAL, seed, o)
}

/// Writes the valid model of [`tiny_mixtral_bytes`] to a temp file (callers delete it).
pub fn tiny_mixtral_file(tag: &str, seed: u64) -> PathBuf {
    moe_file("strata-tinymx", tag, seed, tiny_mixtral_bytes(seed))
}

/// Options of [`tiny_gptoss_opts`].
#[derive(Clone, Default)]
pub struct GptOssOpts {
    /// Metadata to add or replace: `tokenizer.*` keys as they are, other keys get the `gpt-oss.` prefix.
    pub meta: Vec<(String, Value)>,
    /// Metadata keys (full names) to leave out of the file.
    pub drop_meta: Vec<String>,
    /// Tensors (full names) to leave out.
    pub omit: Vec<String>,
    /// Extra F32 tensors (full name, dims) to write.
    pub extra: Vec<(String, Vec<u64>)>,
    /// Write the expert stacks as MXFP4 (the type gpt-oss ships) instead of F32.
    pub mxfp4: bool,
}

/// A tiny random `gpt-oss` model (spec S17e): 4 layers, width 64, 4 query and 2 kv heads of 16, a sliding window of 4
/// positions on layers 0 and 2 (the default pattern of 2), NEOX RoPE with base 10000, attention sinks and biases, 8
/// experts with 2 used and width 32, a biased router, vocabulary [`N_VOCAB`], output untied. The experts are F32 or, with
/// [`GptOssOpts::mxfp4`], MXFP4.
pub fn tiny_gptoss_opts(seed: u64, o: &GptOssOpts) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("gpt-oss.{s}");
    let mut meta = vec![
        kv("general.architecture", Value::Str("gpt-oss".into())),
        kv(&p("block_count"), Value::U32(4)),
        kv(&p("context_length"), Value::U32(256)),
        kv(&p("embedding_length"), Value::U32(64)),
        kv(&p("feed_forward_length"), Value::U32(32)),
        kv(&p("expert_feed_forward_length"), Value::U32(32)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(&p("attention.head_count_kv"), Value::U32(2)),
        kv(&p("attention.key_length"), Value::U32(16)),
        kv(&p("attention.value_length"), Value::U32(16)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        kv(&p("attention.sliding_window"), Value::U32(4)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("rope.dimension_count"), Value::U32(16)),
    ];
    for (k, v) in &o.meta {
        let key = if k.starts_with("tokenizer.") {
            k.clone()
        } else {
            p(k)
        };
        meta.retain(|(have, _)| have != &key);
        meta.push((key, v.clone()));
    }
    meta.retain(|(k, _)| !o.drop_meta.contains(k));
    meta.sort_by(|a, b| a.0.cmp(&b.0));

    // (name, dims innermost first, expert stack (MXFP4 when asked), scale, offset)
    let mut specs: Vec<(String, Vec<u64>, bool, f32, f32)> = Vec::new();
    let mut push = |name: &str, dims: &[u64], exp: bool, scale: f32, offset: f32| {
        specs.push((name.to_owned(), dims.to_vec(), exp, scale, offset));
    };
    let (e, v, hd) = (64u64, N_VOCAB as u64, 16u64);
    push("token_embd.weight", &[e, v], false, 0.5, 0.0);
    push("output_norm.weight", &[e], false, 0.1, 1.0);
    push("output.weight", &[e, v], false, 0.3, 0.0);
    for il in 0..4 {
        let t = |s: &str| format!("blk.{il}.{s}");
        push(&t("attn_norm.weight"), &[e], false, 0.1, 1.0);
        push(&t("post_attention_norm.weight"), &[e], false, 0.1, 1.0);
        push(&t("attn_q.weight"), &[e, 4 * hd], false, 0.25, 0.0);
        push(&t("attn_q.bias"), &[4 * hd], false, 0.2, 0.0);
        push(&t("attn_k.weight"), &[e, 2 * hd], false, 0.25, 0.0);
        push(&t("attn_k.bias"), &[2 * hd], false, 0.2, 0.0);
        push(&t("attn_v.weight"), &[e, 2 * hd], false, 0.25, 0.0);
        push(&t("attn_v.bias"), &[2 * hd], false, 0.2, 0.0);
        push(&t("attn_output.weight"), &[4 * hd, e], false, 0.25, 0.0);
        push(&t("attn_output.bias"), &[e], false, 0.2, 0.0);
        push(&t("attn_sinks.weight"), &[4], false, 1.0, 0.0);
        push(&t("ffn_gate_inp.weight"), &[e, 8], false, 0.6, 0.0);
        push(&t("ffn_gate_inp.bias"), &[8], false, 0.3, 0.0);
        push(&t("ffn_gate_exps.weight"), &[e, 32, 8], true, 0.5, 0.0);
        push(&t("ffn_gate_exps.bias"), &[32, 8], false, 0.3, 0.0);
        push(&t("ffn_up_exps.weight"), &[e, 32, 8], true, 0.5, 0.0);
        push(&t("ffn_up_exps.bias"), &[32, 8], false, 0.3, 0.0);
        push(&t("ffn_down_exps.weight"), &[32, e, 8], true, 0.5, 0.0);
        push(&t("ffn_down_exps.bias"), &[e, 8], false, 0.3, 0.0);
    }
    for (name, dims) in &o.extra {
        specs.push((name.clone(), dims.clone(), false, 0.2, 0.0));
    }
    let mut ts: Vec<TensorSpec> = Vec::new();
    for (name, dims, exp, scale, offset) in specs {
        if o.omit.contains(&name) {
            continue;
        }
        let n: usize = dims.iter().product::<u64>() as usize;
        let (ty, data) = if exp && o.mxfp4 {
            (GgmlType::Mxfp4, mxfp4_bytes(&mut r, n))
        } else {
            (GgmlType::F32, f32_bytes(&mut r, n, scale, offset))
        };
        ts.push(TensorSpec {
            name,
            dims,
            ty,
            data,
        });
    }
    write_gguf(&meta, &ts, 32)
}

/// Options of [`tiny_deepseek2_opts`].
#[derive(Clone, Default)]
pub struct Deepseek2Opts {
    /// Metadata to add or replace: `tokenizer.*` keys as they are, other keys get the `deepseek2.` prefix.
    pub meta: Vec<(String, Value)>,
    /// Metadata keys (full names) to leave out of the file.
    pub drop_meta: Vec<String>,
    /// Tensors (full names) to leave out.
    pub omit: Vec<String>,
    /// Extra F32 tensors (full name, dims) to write.
    pub extra: Vec<(String, Vec<u64>)>,
    /// The "lite" variant: 27 layers, a plain `attn_q.weight` instead of the low-rank query.
    pub lite: bool,
    /// The V3 routing: sigmoid gating, a selection bias tensor, four expert groups with two kept, normalised and scaled weights.
    /// Without it, V2's softmax gating with a scale and no normalisation.
    pub v3: bool,
    /// V3.2 (`deepseek32`, spec S17g): V3's sigmoid routing with a bias, no expert groups, and a lightning indexer of 2 heads of
    /// width 64 (the width llama.cpp's Hadamard rotation needs) keeping 3 positions. Implies the low-rank query.
    pub dsa: bool,
    /// The legacy layout of older conversions (spec S17f-R003): no `*_mla` keys (the head widths under `key_length` /
    /// `value_length`) and one `attn_kv_b.weight` per layer holding the same values the split `attn_k_b` / `attn_v_b` would.
    pub legacy_kv_b: bool,
    /// A wider MLA: the key nope part and the latent 32 wide (instead of 16 and 24) and the per-head `attn_k_b` / `attn_v_b` and the routed
    /// expert stacks stored as Q8_0, so a device engine can run them through its quantised and grouped kernels (ADR 0033, 0034). With
    /// `legacy_kv_b` the unsplit `attn_kv_b.weight` is Q8_0 random blocks (not derived from the split values).
    pub wide_mla: bool,
}

/// A tiny random DeepSeek V2/V3 model (spec S17f): width 64, 4 query heads with `nope` 16 + `rope` 8 and value width 16, a latent
/// of 24 and (unless lite) a query latent of 32, one leading dense layer of width 48, then MoE layers of 8 experts (2 used,
/// width 32) with one shared expert; 4 layers (27 when lite); vocabulary [`N_VOCAB`], output untied, all weights F32.
pub fn tiny_deepseek2_opts(seed: u64, o: &Deepseek2Opts) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let arch = if o.dsa { "deepseek32" } else { "deepseek2" };
    let p = |s: &str| format!("{arch}.{s}");
    let v3 = o.v3 || o.dsa;
    let n_layer = if o.lite { 27 } else { 4 };
    // the widths of the key nope part and the latent: 16 and 24, or 32 and 32 with `wide_mla` (so the per-head matrices are whole Q8_0 blocks)
    let (nope, kl) = if o.wide_mla {
        (32u32, 32u32)
    } else {
        (16u32, 24u32)
    };
    let mut meta = vec![
        kv("general.architecture", Value::Str(arch.into())),
        kv(&p("block_count"), Value::U32(n_layer)),
        kv(&p("context_length"), Value::U32(256)),
        kv(&p("embedding_length"), Value::U32(64)),
        kv(&p("feed_forward_length"), Value::U32(48)),
        kv(&p("expert_feed_forward_length"), Value::U32(32)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(&p("attention.head_count_kv"), Value::U32(1)),
        kv(&p("attention.key_length"), Value::U32(kl + 8)),
        kv(&p("attention.value_length"), Value::U32(kl)),
        kv(&p("attention.key_length_mla"), Value::U32(nope + 8)),
        kv(&p("attention.value_length_mla"), Value::U32(16)),
        kv(&p("attention.kv_lora_rank"), Value::U32(kl)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        kv(&p("leading_dense_block_count"), Value::U32(1)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("expert_shared_count"), Value::U32(1)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("rope.dimension_count"), Value::U32(8)),
    ];
    if !o.lite {
        meta.push(kv(&p("attention.q_lora_rank"), Value::U32(32)));
    }
    if o.dsa {
        meta.extend([
            kv(&p("attention.indexer.head_count"), Value::U32(2)),
            kv(&p("attention.indexer.key_length"), Value::U32(64)),
            kv(&p("attention.indexer.top_k"), Value::U32(3)),
        ]);
    }
    if v3 {
        meta.extend([
            kv(&p("expert_gating_func"), Value::U32(2)),
            kv(&p("expert_weights_norm"), Value::Bool(true)),
            kv(&p("expert_weights_scale"), Value::F32(2.5)),
        ]);
        if !o.dsa {
            meta.extend([
                kv(&p("expert_group_count"), Value::U32(4)),
                kv(&p("expert_group_used_count"), Value::U32(2)),
            ]);
        }
    } else {
        meta.extend([
            kv(&p("expert_gating_func"), Value::U32(1)),
            kv(&p("expert_weights_norm"), Value::Bool(false)),
            kv(&p("expert_weights_scale"), Value::F32(1.5)),
        ]);
    }
    for (k, v) in &o.meta {
        let key = if k.starts_with("tokenizer.") {
            k.clone()
        } else {
            p(k)
        };
        meta.retain(|(have, _)| have != &key);
        meta.push((key, v.clone()));
    }
    meta.retain(|(k, _)| !o.drop_meta.contains(k));
    if o.legacy_kv_b {
        meta.retain(|(k, _)| !k.ends_with("_mla"));
        for (k, w) in [
            ("attention.key_length", nope + 8),
            ("attention.value_length", 16),
        ] {
            meta.retain(|(have, _)| have != &p(k));
            meta.push((p(k), Value::U32(w)));
        }
    }
    meta.sort_by(|a, b| a.0.cmp(&b.0));

    // (name, dims innermost first, scale, offset)
    let mut specs: Vec<(String, Vec<u64>, f32, f32)> = Vec::new();
    let mut push = |name: &str, dims: &[u64], scale: f32, offset: f32| {
        specs.push((name.to_owned(), dims.to_vec(), scale, offset));
    };
    let (e, v) = (64u64, N_VOCAB as u64);
    push("token_embd.weight", &[e, v], 0.5, 0.0);
    push("output_norm.weight", &[e], 0.1, 1.0);
    push("output.weight", &[e, v], 0.3, 0.0);
    for il in 0..n_layer {
        let t = |s: &str| format!("blk.{il}.{s}");
        push(&t("attn_norm.weight"), &[e], 0.1, 1.0);
        if o.lite {
            push(
                &t("attn_q.weight"),
                &[e, 4 * (u64::from(nope) + 8)],
                0.25,
                0.0,
            );
        } else {
            push(&t("attn_q_a.weight"), &[e, 32], 0.25, 0.0);
            push(&t("attn_q_a_norm.weight"), &[32], 0.1, 1.0);
            push(
                &t("attn_q_b.weight"),
                &[32, 4 * (u64::from(nope) + 8)],
                0.25,
                0.0,
            );
        }
        push(
            &t("attn_kv_a_mqa.weight"),
            &[e, u64::from(kl) + 8],
            0.25,
            0.0,
        );
        push(&t("attn_kv_a_norm.weight"), &[u64::from(kl)], 0.1, 1.0);
        push(
            &t("attn_k_b.weight"),
            &[u64::from(nope), u64::from(kl), 4],
            0.25,
            0.0,
        );
        push(&t("attn_v_b.weight"), &[u64::from(kl), 16, 4], 0.25, 0.0);
        push(&t("attn_output.weight"), &[4 * 16, e], 0.25, 0.0);
        push(&t("ffn_norm.weight"), &[e], 0.1, 1.0);
        if o.dsa {
            push(&t("indexer.k_norm.weight"), &[64], 0.1, 1.0);
            push(&t("indexer.k_norm.bias"), &[64], 0.1, 0.0);
            push(&t("indexer.proj.weight"), &[e, 2], 0.25, 0.1);
            push(&t("indexer.attn_k.weight"), &[e, 64], 0.25, 0.0);
            push(&t("indexer.attn_q_b.weight"), &[32, 2 * 64], 0.25, 0.0);
        }
        if il < 1 {
            push(&t("ffn_gate.weight"), &[e, 48], 0.25, 0.0);
            push(&t("ffn_up.weight"), &[e, 48], 0.25, 0.0);
            push(&t("ffn_down.weight"), &[48, e], 0.25, 0.0);
        } else {
            push(&t("ffn_gate_inp.weight"), &[e, 8], 0.6, 0.0);
            if v3 {
                push(&t("exp_probs_b.bias"), &[8], 0.3, 0.0);
            }
            push(&t("ffn_gate_exps.weight"), &[e, 32, 8], 0.25, 0.0);
            push(&t("ffn_up_exps.weight"), &[e, 32, 8], 0.25, 0.0);
            push(&t("ffn_down_exps.weight"), &[32, e, 8], 0.25, 0.0);
            push(&t("ffn_gate_shexp.weight"), &[e, 32], 0.25, 0.0);
            push(&t("ffn_up_shexp.weight"), &[e, 32], 0.25, 0.0);
            push(&t("ffn_down_shexp.weight"), &[32, e], 0.25, 0.0);
        }
    }
    for (name, dims) in &o.extra {
        specs.push((name.clone(), dims.clone(), 0.2, 0.0));
    }
    let mut ts: Vec<TensorSpec> = Vec::new();
    for (name, dims, scale, offset) in specs {
        if o.omit.contains(&name) {
            continue;
        }
        let n: usize = dims.iter().product::<u64>() as usize;
        // `wide_mla` writes the per-head key and value matrices and the routed expert stacks as Q8_0 (random blocks, as the other quantised
        // fixtures)
        if o.wide_mla
            && (name.ends_with("attn_k_b.weight")
                || name.ends_with("attn_v_b.weight")
                || name.ends_with("ffn_gate_exps.weight")
                || name.ends_with("ffn_up_exps.weight")
                || name.ends_with("ffn_down_exps.weight"))
        {
            ts.push(TensorSpec {
                name,
                dims,
                ty: GgmlType::Q8_0,
                data: q8_signed_bytes(&mut r, n),
            });
            continue;
        }
        ts.push(TensorSpec {
            name,
            dims,
            ty: GgmlType::F32,
            data: f32_bytes(&mut r, n, scale, offset),
        });
    }
    if o.legacy_kv_b {
        // per head: `nope` key rows then 16 value rows of `kl` latent columns, from the split tensors' values (random Q8_0 blocks with
        // `wide_mla`)
        let (nope, kl) = (nope as usize, kl as usize);
        let per = nope + 16;
        let f = |b: &[u8]| -> Vec<f32> {
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        for il in 0..n_layer {
            let kn = format!("blk.{il}.attn_k_b.weight");
            let vn = format!("blk.{il}.attn_v_b.weight");
            let (ty, data) = if o.wide_mla {
                // the key rows share one scale and the first row of each head holds the extreme quant (127), so a device engine's
                // transposed Q8_0 requantisation of them is lossless and the comparison checks the plumbing, not the rounding
                let mut d = q8_signed_bytes(&mut r, 4 * per * kl);
                let row = (kl / 32) * 34;
                let d0 = strata_gguf::f32_to_f16(0.005).to_le_bytes();
                for h in 0..4 {
                    for c in 0..nope {
                        for b in 0..kl / 32 {
                            let at = (h * per + c) * row + b * 34;
                            d[at..at + 2].copy_from_slice(&d0);
                            if c == 0 {
                                d[at + 2..at + 34].fill(127);
                            }
                        }
                    }
                }
                (GgmlType::Q8_0, d)
            } else {
                let kb = f(&ts.iter().find(|t| t.name == kn).unwrap().data);
                let vb = f(&ts.iter().find(|t| t.name == vn).unwrap().data);
                let mut kvb = vec![0f32; 4 * per * kl];
                for h in 0..4 {
                    for c in 0..nope {
                        for rr in 0..kl {
                            kvb[(h * per + c) * kl + rr] = kb[h * kl * nope + rr * nope + c];
                        }
                    }
                    for rr in 0..16 {
                        for c in 0..kl {
                            kvb[(h * per + nope + rr) * kl + c] = vb[h * 16 * kl + rr * kl + c];
                        }
                    }
                }
                (
                    GgmlType::F32,
                    kvb.iter().flat_map(|v| v.to_le_bytes()).collect(),
                )
            };
            ts.retain(|t| t.name != kn && t.name != vn);
            ts.push(TensorSpec {
                name: format!("blk.{il}.attn_kv_b.weight"),
                dims: vec![kl as u64, (4 * per) as u64],
                ty,
                data,
            });
        }
    }
    write_gguf(&meta, &ts, 32)
}

/// Options of [`tiny_deepseek4_opts`].
#[derive(Clone, Default)]
pub struct Deepseek4Opts {
    /// Metadata to add or replace: `tokenizer.*` keys as they are, other keys get the `deepseek4.` prefix.
    pub meta: Vec<(String, Value)>,
    /// Metadata keys (full names) to leave out of the file.
    pub drop_meta: Vec<String>,
    /// Tensors (full names) to leave out.
    pub omit: Vec<String>,
    /// Extra F32 tensors (full name, dims) to write.
    pub extra: Vec<(String, Vec<u64>)>,
    /// Write expert id 9 (of 8) into token 3's entry of layer 0's hash table.
    pub bad_hash: bool,
}

/// Compression ratio of each layer of [`tiny_deepseek4_opts`].
pub const DS4_RATIOS: [u32; 6] = [0, 4, 128, 4, 128, 0];

/// A tiny random DeepSeek V4 model (spec S17h): width 64 over 4 hyper-connection streams, 4 heads of 64 (16 rotated), a query latent
/// of 32, output groups 2 x 16, a window of 16 raw keys, six layers with compression ratios [`DS4_RATIOS`], an indexer of 2 heads x 64
/// keeping 8 blocks, the first two layers hash-routed, 8 experts (2 used, width 32) with one shared expert, SwiGLU clamps on some
/// layers; vocabulary [`N_VOCAB`], all weights F32 (the hash table I32).
pub fn tiny_deepseek4_opts(seed: u64, o: &Deepseek4Opts) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("deepseek4.{s}");
    let n_layer = DS4_RATIOS.len() as u32;
    let mut meta = vec![
        kv("general.architecture", Value::Str("deepseek4".into())),
        kv(&p("block_count"), Value::U32(n_layer)),
        kv(&p("context_length"), Value::U32(1024)),
        kv(&p("embedding_length"), Value::U32(64)),
        kv(&p("feed_forward_length"), Value::U32(48)),
        kv(&p("expert_feed_forward_length"), Value::U32(32)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(&p("attention.head_count_kv"), Value::U32(1)),
        kv(&p("attention.key_length"), Value::U32(64)),
        kv(&p("attention.value_length"), Value::U32(64)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        kv(&p("attention.q_lora_rank"), Value::U32(32)),
        kv(&p("attention.output_group_count"), Value::U32(2)),
        kv(&p("attention.output_lora_rank"), Value::U32(16)),
        kv(&p("attention.sliding_window"), Value::U32(16)),
        kv(&p("attention.indexer.head_count"), Value::U32(2)),
        kv(&p("attention.indexer.key_length"), Value::U32(64)),
        kv(&p("attention.indexer.top_k"), Value::U32(8)),
        kv(
            &p("attention.compress_ratios"),
            Value::Array(DS4_RATIOS.iter().map(|&r| Value::U32(r)).collect()),
        ),
        kv(&p("attention.compress_rope_freq_base"), Value::F32(50000.0)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("expert_shared_count"), Value::U32(1)),
        kv(&p("expert_weights_scale"), Value::F32(1.5)),
        kv(&p("expert_weights_norm"), Value::Bool(true)),
        kv(&p("expert_gating_func"), Value::U32(4)),
        kv(
            &p("swiglu_clamp_exp"),
            Value::Array(
                [2.0f32, 0.0, 1.5, 0.0, 3.0, 0.0]
                    .iter()
                    .map(|&x| Value::F32(x))
                    .collect(),
            ),
        ),
        kv(&p("hash_layer_count"), Value::U32(2)),
        kv(&p("hyper_connection.count"), Value::U32(4)),
        kv(&p("hyper_connection.sinkhorn_iterations"), Value::U32(3)),
        kv(&p("hyper_connection.epsilon"), Value::F32(1e-6)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("rope.dimension_count"), Value::U32(16)),
    ];
    for (k, v) in &o.meta {
        let key = if k.starts_with("tokenizer.") {
            k.clone()
        } else {
            p(k)
        };
        meta.retain(|(have, _)| have != &key);
        meta.push((key, v.clone()));
    }
    meta.retain(|(k, _)| !o.drop_meta.contains(k));
    meta.sort_by(|a, b| a.0.cmp(&b.0));

    // (name, dims innermost first, scale, offset)
    let mut specs: Vec<(String, Vec<u64>, f32, f32)> = Vec::new();
    let mut push = |name: &str, dims: &[u64], scale: f32, offset: f32| {
        specs.push((name.to_owned(), dims.to_vec(), scale, offset));
    };
    let (e, v, d, ql, hc) = (64u64, N_VOCAB as u64, 64u64, 32u64, 4u64);
    push("token_embd.weight", &[e, v], 0.5, 0.0);
    push("output_norm.weight", &[e], 0.1, 1.0);
    push("output.weight", &[e, v], 0.3, 0.0);
    push("output_hc_fn.weight", &[hc * e, hc], 0.15, 0.0);
    push("output_hc_base.weight", &[hc], 0.5, 0.0);
    push("output_hc_scale.weight", &[1], 0.1, 1.0);
    for (il, &ratio) in DS4_RATIOS.iter().enumerate() {
        let t = |s: &str| format!("blk.{il}.{s}");
        push(&t("attn_norm.weight"), &[e], 0.1, 1.0);
        push(&t("attn_sinks.weight"), &[4], 0.8, 0.0);
        push(&t("attn_q_a.weight"), &[e, ql], 0.25, 0.0);
        push(&t("attn_q_a_norm.weight"), &[ql], 0.1, 1.0);
        push(&t("attn_q_b.weight"), &[ql, 4 * d], 0.25, 0.0);
        push(&t("attn_kv.weight"), &[e, d], 0.25, 0.0);
        push(&t("attn_kv_a_norm.weight"), &[d], 0.1, 1.0);
        push(&t("attn_output_a.weight"), &[2 * d, 2 * 16], 0.2, 0.0);
        push(&t("attn_output_b.weight"), &[2 * 16, e], 0.25, 0.0);
        for which in ["attn", "ffn"] {
            push(
                &t(&format!("hc_{which}_fn.weight")),
                &[hc * e, (2 + hc) * hc],
                0.15,
                0.0,
            );
            push(
                &t(&format!("hc_{which}_base.weight")),
                &[(2 + hc) * hc],
                0.5,
                0.0,
            );
            push(&t(&format!("hc_{which}_scale.weight")), &[3], 0.2, 1.0);
        }
        if ratio != 0 {
            let coff = if ratio == 4 { 2 } else { 1 };
            push(&t("attn_compressor_kv.weight"), &[e, coff * d], 0.25, 0.0);
            push(&t("attn_compressor_gate.weight"), &[e, coff * d], 0.25, 0.0);
            push(
                &t("attn_compressor_ape.weight"),
                &[coff * d, u64::from(ratio)],
                0.3,
                0.0,
            );
            push(&t("attn_compressor_norm.weight"), &[d], 0.1, 1.0);
        }
        if ratio == 4 {
            push(&t("indexer.proj.weight"), &[e, 2], 0.25, 0.15);
            push(&t("indexer.attn_q_b.weight"), &[ql, 2 * 64], 0.25, 0.0);
            push(&t("indexer_compressor_kv.weight"), &[e, 2 * 64], 0.25, 0.0);
            push(
                &t("indexer_compressor_gate.weight"),
                &[e, 2 * 64],
                0.25,
                0.0,
            );
            push(&t("indexer_compressor_ape.weight"), &[2 * 64, 4], 0.3, 0.0);
            push(&t("indexer_compressor_norm.weight"), &[64], 0.1, 1.0);
        }
        push(&t("ffn_gate_inp.weight"), &[e, 8], 0.6, 0.0);
        if il >= 2 {
            push(&t("exp_probs_b.bias"), &[8], 0.3, 0.0);
        }
        push(&t("ffn_norm.weight"), &[e], 0.1, 1.0);
        push(&t("ffn_gate_exps.weight"), &[e, 32, 8], 0.25, 0.0);
        push(&t("ffn_up_exps.weight"), &[e, 32, 8], 0.25, 0.0);
        push(&t("ffn_down_exps.weight"), &[32, e, 8], 0.25, 0.0);
        push(&t("ffn_gate_shexp.weight"), &[e, 32], 0.25, 0.0);
        push(&t("ffn_up_shexp.weight"), &[e, 32], 0.25, 0.0);
        push(&t("ffn_down_shexp.weight"), &[32, e], 0.25, 0.0);
    }
    for (name, dims) in &o.extra {
        specs.push((name.clone(), dims.clone(), 0.2, 0.0));
    }
    let mut ts: Vec<TensorSpec> = Vec::new();
    for (name, dims, scale, offset) in specs {
        if o.omit.contains(&name) {
            continue;
        }
        let n: usize = dims.iter().product::<u64>() as usize;
        ts.push(TensorSpec {
            name,
            dims,
            ty: GgmlType::F32,
            data: f32_bytes(&mut r, n, scale, offset),
        });
    }
    // the hash-routed layers' token -> experts tables: two distinct experts per token
    for il in 0..2 {
        let name = format!("blk.{il}.ffn_gate_tid2eid.weight");
        if o.omit.contains(&name) {
            continue;
        }
        let mut data = Vec::with_capacity(N_VOCAB * 2 * 4);
        for _ in 0..N_VOCAB {
            let a = ((r.next() + 1.0) * 3.99) as i32;
            let b = (a + 1 + ((r.next() + 1.0) * 3.49) as i32) % 8;
            let a = if o.bad_hash && il == 0 && data.len() == 3 * 8 {
                9
            } else {
                a
            };
            data.extend(a.to_le_bytes());
            data.extend(b.to_le_bytes());
        }
        ts.push(TensorSpec {
            name,
            dims: vec![2, N_VOCAB as u64],
            ty: GgmlType::I32,
            data,
        });
    }
    write_gguf(&meta, &ts, 32)
}

/// Options of [`tiny_dspark_opts`].
#[derive(Clone, Default)]
pub struct DsparkOpts {
    /// Metadata to add or replace: `tokenizer.*` keys as they are, other keys get the `dflash.` prefix.
    pub meta: Vec<(String, Value)>,
    /// Metadata keys (full names) to leave out of the file.
    pub drop_meta: Vec<String>,
    /// Tensors (full names) to leave out.
    pub omit: Vec<String>,
    /// Extra F32 tensors (full name, dims) to write.
    pub extra: Vec<(String, Vec<u64>)>,
    /// Scale of `markov_w2` (the Markov head's output side); 0 makes the head a no-op. `None` is the default 0.6.
    pub markov_gain: Option<f32>,
    /// The width of `fc` in taps (default 3, matching `dflash.target_layers`).
    pub fc_taps: Option<u64>,
}

/// Rank of the Markov head of [`tiny_dspark_opts`].
pub const DSPARK_RANK: u64 = 8;

/// A tiny random DSpark drafter (spec S25) for the model of [`tiny_deepseek4_opts`]: `dflash` architecture, width 64 over 4 streams, two blocks
/// of 4 heads x 64 (16 rotated) with no compression and a window of 16, 8 experts (2 used) with a shared expert, `fc` over the taps of target
/// layers 2, 4 and 6 (the last one is the output of the target's sixth layer), blocks of up to 4 drafts, a Markov head of rank
/// [`DSPARK_RANK`] and a confidence head; the mask token is id 7; all weights F32.
pub fn tiny_dspark_opts(seed: u64, o: &DsparkOpts) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("dflash.{s}");
    let n_layer = 2u32;
    let mut meta = vec![
        kv("general.architecture", Value::Str("dflash".into())),
        kv(&p("block_count"), Value::U32(n_layer)),
        kv(&p("context_length"), Value::U32(1024)),
        kv(&p("embedding_length"), Value::U32(64)),
        kv(&p("expert_feed_forward_length"), Value::U32(32)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(&p("attention.head_count_kv"), Value::U32(1)),
        kv(&p("attention.key_length"), Value::U32(64)),
        kv(&p("attention.value_length"), Value::U32(64)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        kv(&p("attention.q_lora_rank"), Value::U32(32)),
        kv(&p("attention.output_group_count"), Value::U32(2)),
        kv(&p("attention.output_lora_rank"), Value::U32(16)),
        kv(&p("attention.sliding_window"), Value::U32(16)),
        kv(&p("attention.indexer.head_count"), Value::U32(2)),
        kv(&p("attention.indexer.key_length"), Value::U32(64)),
        kv(&p("attention.indexer.top_k"), Value::U32(8)),
        kv(
            &p("attention.compress_ratios"),
            Value::Array(vec![Value::U32(0), Value::U32(0)]),
        ),
        kv(&p("attention.compress_rope_freq_base"), Value::F32(50000.0)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("expert_shared_count"), Value::U32(1)),
        kv(&p("expert_weights_scale"), Value::F32(1.5)),
        kv(&p("expert_weights_norm"), Value::Bool(true)),
        kv(&p("expert_gating_func"), Value::U32(4)),
        kv(
            &p("swiglu_clamp_exp"),
            Value::Array(vec![Value::F32(2.0), Value::F32(1.5)]),
        ),
        kv(&p("hash_layer_count"), Value::U32(0)),
        kv(&p("hyper_connection.count"), Value::U32(4)),
        kv(&p("hyper_connection.sinkhorn_iterations"), Value::U32(3)),
        kv(&p("hyper_connection.epsilon"), Value::F32(1e-6)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("rope.dimension_count"), Value::U32(16)),
        kv(&p("block_size"), Value::U32(4)),
        kv(
            &p("target_layers"),
            Value::Array(vec![Value::U32(2), Value::U32(4), Value::U32(6)]),
        ),
        kv("tokenizer.ggml.mask_token_id", Value::U32(7)),
    ];
    for (k, v) in &o.meta {
        let key = if k.starts_with("tokenizer.") {
            k.clone()
        } else {
            p(k)
        };
        meta.retain(|(have, _)| have != &key);
        meta.push((key, v.clone()));
    }
    meta.retain(|(k, _)| !o.drop_meta.contains(k));
    meta.sort_by(|a, b| a.0.cmp(&b.0));

    let mut specs: Vec<(String, Vec<u64>, f32, f32)> = Vec::new();
    let mut push = |name: &str, dims: &[u64], scale: f32, offset: f32| {
        specs.push((name.to_owned(), dims.to_vec(), scale, offset));
    };
    let (e, v, d, ql, hc) = (64u64, N_VOCAB as u64, 64u64, 32u64, 4u64);
    push("fc.weight", &[o.fc_taps.unwrap_or(3) * e, e], 0.1, 0.0);
    push("enc.output_norm.weight", &[e], 0.1, 1.0);
    push("output_norm.weight", &[e], 0.1, 1.0);
    push("output_hc_fn.weight", &[hc * e, hc], 0.15, 0.0);
    push("output_hc_base.weight", &[hc], 0.5, 0.0);
    push("output_hc_scale.weight", &[1], 0.1, 1.0);
    push("markov_w1.weight", &[DSPARK_RANK, v], 0.5, 0.0);
    push(
        "markov_w2.weight",
        &[DSPARK_RANK, v],
        o.markov_gain.unwrap_or(0.6),
        0.0,
    );
    push("conf_proj.weight", &[e + DSPARK_RANK], 0.3, 0.0);
    for il in 0..n_layer {
        let t = |s: &str| format!("blk.{il}.{s}");
        push(&t("attn_norm.weight"), &[e], 0.1, 1.0);
        push(&t("attn_sinks.weight"), &[4], 0.8, 0.0);
        push(&t("attn_q_a.weight"), &[e, ql], 0.25, 0.0);
        push(&t("attn_q_a_norm.weight"), &[ql], 0.1, 1.0);
        push(&t("attn_q_b.weight"), &[ql, 4 * d], 0.25, 0.0);
        push(&t("attn_kv.weight"), &[e, d], 0.25, 0.0);
        push(&t("attn_kv_a_norm.weight"), &[d], 0.1, 1.0);
        push(&t("attn_output_a.weight"), &[2 * d, 2 * 16], 0.2, 0.0);
        push(&t("attn_output_b.weight"), &[2 * 16, e], 0.25, 0.0);
        for which in ["attn", "ffn"] {
            push(
                &t(&format!("hc_{which}_fn.weight")),
                &[hc * e, (2 + hc) * hc],
                0.15,
                0.0,
            );
            push(
                &t(&format!("hc_{which}_base.weight")),
                &[(2 + hc) * hc],
                0.5,
                0.0,
            );
            push(&t(&format!("hc_{which}_scale.weight")), &[3], 0.2, 1.0);
        }
        push(&t("ffn_gate_inp.weight"), &[e, 8], 0.6, 0.0);
        push(&t("exp_probs_b.bias"), &[8], 0.3, 0.0);
        push(&t("ffn_norm.weight"), &[e], 0.1, 1.0);
        push(&t("ffn_gate_exps.weight"), &[e, 32, 8], 0.25, 0.0);
        push(&t("ffn_up_exps.weight"), &[e, 32, 8], 0.25, 0.0);
        push(&t("ffn_down_exps.weight"), &[32, e, 8], 0.25, 0.0);
        push(&t("ffn_gate_shexp.weight"), &[e, 32], 0.25, 0.0);
        push(&t("ffn_up_shexp.weight"), &[e, 32], 0.25, 0.0);
        push(&t("ffn_down_shexp.weight"), &[32, e], 0.25, 0.0);
    }
    for (name, dims) in &o.extra {
        specs.push((name.clone(), dims.clone(), 0.2, 0.0));
    }
    let mut ts: Vec<TensorSpec> = Vec::new();
    for (name, dims, scale, offset) in specs {
        if o.omit.contains(&name) {
            continue;
        }
        let n: usize = dims.iter().product::<u64>() as usize;
        ts.push(TensorSpec {
            name,
            dims,
            ty: GgmlType::F32,
            data: f32_bytes(&mut r, n, scale, offset),
        });
    }
    write_gguf(&meta, &ts, 32)
}

/// Options of [`tiny_deepseek41_opts`].
#[derive(Clone, Default)]
pub struct Deepseek41Opts {
    /// Metadata to add or replace: `tokenizer.*` keys as they are, other keys get the `deepseek41.` prefix.
    pub meta: Vec<(String, Value)>,
    /// Metadata keys (full names) to leave out of the file.
    pub drop_meta: Vec<String>,
    /// Tensors (full names) to leave out.
    pub omit: Vec<String>,
    /// Extra F32 tensors (full name, dims) to write.
    pub extra: Vec<(String, Vec<u64>)>,
    /// Leave the n-gram embedding out (no `ple.*` keys, no tensors).
    pub no_engram: bool,
    /// Leave the two-level selection out (no `candidate_*` keys).
    pub no_cand: bool,
}

/// Compression ratio of each layer of [`tiny_deepseek41_opts`].
pub const DS41_RATIOS: [u32; 6] = [0, 2, 2, 1, 1, 0];

/// A tiny random DeepSeek V4.1 model (spec S17i): width 64 over 4 hyper-connection streams, 4 heads of 64 (16 rotated), a query
/// latent of 32, output groups 2 x 16, a window of 16 raw keys, six layers with compression ratios [`DS41_RATIOS`] (kv sources 1 and
/// 3, index sources 1, 3 and 4), an indexer of 2 heads x 32 keeping 3 rows, candidate groups of 2 rows keeping 3, an n-gram
/// embedding on layers 1 and 3 (3-grams, 2 heads per order, rows of 8, 2 modules); 8 experts (2 used, width 32) with one shared
/// expert; vocabulary [`N_VOCAB`], all weights F32.
pub fn tiny_deepseek41_opts(seed: u64, o: &Deepseek41Opts) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("deepseek41.{s}");
    let n_layer = 6u32;
    let u32s = |v: &[u32]| Value::Array(v.iter().map(|&x| Value::U32(x)).collect());
    let u64s = |v: &[u64]| Value::Array(v.iter().map(|&x| Value::U64(x)).collect());
    let mut ratios: Vec<u32> = DS41_RATIOS.to_vec();
    // llama.cpp's array also carries entries past the last layer
    ratios.extend([0, 0]);
    let mut meta = vec![
        kv("general.architecture", Value::Str("deepseek41".into())),
        kv(&p("block_count"), Value::U32(n_layer)),
        kv(&p("context_length"), Value::U32(1024)),
        kv(&p("embedding_length"), Value::U32(64)),
        kv(&p("feed_forward_length"), Value::U32(48)),
        kv(&p("expert_feed_forward_length"), Value::U32(32)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(&p("attention.head_count_kv"), Value::U32(1)),
        kv(&p("attention.key_length"), Value::U32(64)),
        kv(&p("attention.value_length"), Value::U32(64)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        kv(&p("attention.q_lora_rank"), Value::U32(32)),
        kv(&p("attention.output_group_count"), Value::U32(2)),
        kv(&p("attention.output_lora_rank"), Value::U32(16)),
        kv(&p("attention.sliding_window"), Value::U32(16)),
        kv(&p("attention.indexer.head_count"), Value::U32(2)),
        kv(&p("attention.indexer.key_length"), Value::U32(32)),
        kv(&p("attention.indexer.top_k"), Value::U32(3)),
        kv(&p("attention.compress_ratios"), u32s(&ratios)),
        kv(&p("attention.kv_source_layers"), u32s(&[1, 3])),
        kv(&p("attention.indexer.source_layers"), u32s(&[1, 3, 4])),
        kv(&p("attention.compress_rope_freq_base"), Value::F32(50000.0)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("expert_shared_count"), Value::U32(1)),
        kv(&p("expert_weights_scale"), Value::F32(1.5)),
        kv(&p("expert_weights_norm"), Value::Bool(true)),
        kv(&p("expert_gating_func"), Value::U32(4)),
        kv(
            &p("swiglu_clamp_exp"),
            Value::Array(
                [2.0f32, 0.0, 1.5, 0.0, 3.0, 0.0]
                    .iter()
                    .map(|&x| Value::F32(x))
                    .collect(),
            ),
        ),
        kv(&p("hash_layer_count"), Value::U32(0)),
        kv(&p("hyper_connection.count"), Value::U32(4)),
        kv(&p("hyper_connection.sinkhorn_iterations"), Value::U32(3)),
        kv(&p("hyper_connection.epsilon"), Value::F32(1e-6)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("rope.dimension_count"), Value::U32(16)),
    ];
    if !o.no_cand {
        meta.extend([
            kv(
                &p("attention.indexer.candidate_source_layer"),
                Value::I32(3),
            ),
            kv(
                &p("attention.indexer.candidate_top_k_blocks"),
                Value::U32(3),
            ),
            kv(&p("attention.indexer.candidate_block_size"), Value::U32(2)),
        ]);
    }
    // the n-gram embedding: 2 modules (layers 1 and 3) of 4 hash columns each
    let primes: [u64; 8] = [7, 11, 13, 17, 19, 23, 29, 31];
    let mut offsets = [0u64; 8];
    for c in 1..8 {
        offsets[c] = offsets[c - 1] + primes[c - 1];
    }
    let n_rows = offsets[7] + primes[7];
    if !o.no_engram {
        let token_map: Vec<Value> = (0..N_VOCAB)
            .map(|t| Value::I32(if t % 11 == 5 { -1 } else { (t % 9) as i32 }))
            .collect();
        meta.extend([
            kv(&p("ple.layers"), u32s(&[1, 3])),
            kv(&p("ple.ngram_size"), Value::U32(3)),
            kv(&p("ple.heads_per_ngram"), Value::U32(2)),
            kv(&p("embedding_length_per_layer_input"), Value::U32(8)),
            kv(
                &p("ple.layer_multipliers"),
                u64s(&[
                    76_632_096_046_245,
                    4_839_876_093_313,
                    35_959_672_319_349,
                    73_987_337_458_391,
                    67_716_810_739_261,
                    51_510_806_800_915,
                ]),
            ),
            kv(&p("ple.head_offsets"), u64s(&offsets)),
            kv(&p("ple.head_vocab_sizes"), u64s(&primes)),
            kv(&p("engram.pad_token_id"), Value::U32(2)),
            kv(&p("engram.token_map"), Value::Array(token_map)),
        ]);
    }
    for (k, v) in &o.meta {
        let key = if k.starts_with("tokenizer.") {
            k.clone()
        } else {
            p(k)
        };
        meta.retain(|(have, _)| have != &key);
        meta.push((key, v.clone()));
    }
    meta.retain(|(k, _)| !o.drop_meta.contains(k));
    meta.sort_by(|a, b| a.0.cmp(&b.0));

    // (name, dims innermost first, scale, offset)
    let mut specs: Vec<(String, Vec<u64>, f32, f32)> = Vec::new();
    let mut push = |name: &str, dims: &[u64], scale: f32, offset: f32| {
        specs.push((name.to_owned(), dims.to_vec(), scale, offset));
    };
    let (e, v, d, ql, hc, idx) = (64u64, N_VOCAB as u64, 64u64, 32u64, 4u64, 32u64);
    push("token_embd.weight", &[e, v], 0.5, 0.0);
    push("output_norm.weight", &[e], 0.1, 1.0);
    push("output.weight", &[e, v], 0.3, 0.0);
    if !o.no_engram {
        push("per_layer_token_embd.weight", &[8, n_rows], 0.6, 0.0);
    }
    for (il, &ratio) in DS41_RATIOS.iter().enumerate() {
        let t = |s: &str| format!("blk.{il}.{s}");
        push(&t("attn_norm.weight"), &[e], 0.1, 1.0);
        push(&t("attn_sinks.weight"), &[4], 0.8, 0.0);
        push(&t("attn_q_a.weight"), &[e, ql], 0.25, 0.0);
        push(&t("attn_q_a_norm.weight"), &[ql], 0.1, 1.0);
        push(&t("attn_q_b.weight"), &[ql, 4 * d], 0.25, 0.0);
        push(&t("attn_kv.weight"), &[e, d], 0.25, 0.0);
        push(&t("attn_kv_a_norm.weight"), &[d], 0.1, 1.0);
        push(&t("attn_output_a.weight"), &[2 * d, 2 * 16], 0.2, 0.0);
        push(&t("attn_output_b.weight"), &[2 * 16, e], 0.25, 0.0);
        for which in ["attn", "ffn"] {
            push(
                &t(&format!("hc_{which}_fn.weight")),
                &[hc * e, (2 + hc) * hc],
                0.15,
                0.0,
            );
            push(
                &t(&format!("hc_{which}_base.weight")),
                &[(2 + hc) * hc],
                0.5,
                0.0,
            );
            push(&t(&format!("hc_{which}_scale.weight")), &[3], 0.2, 1.0);
        }
        // kv sources: layers 1 and 3
        if il == 1 || il == 3 {
            push(&t("attn_compressor_kv.weight"), &[e, d], 0.25, 0.0);
            if ratio > 1 {
                push(&t("attn_compressor_gate.weight"), &[e, d], 0.25, 0.0);
            }
            push(&t("attn_compressor_norm.weight"), &[d], 0.1, 1.0);
            push(&t("indexer.attn_k.weight"), &[d, idx], 0.25, 0.0);
            push(&t("indexer.k_norm.weight"), &[idx], 0.1, 1.0);
        }
        // index sources: layers 1, 3 and 4
        if il == 1 || il == 3 || il == 4 {
            push(&t("indexer.attn_q_b.weight"), &[ql, 2 * idx], 0.25, 0.0);
            push(&t("indexer.proj.weight"), &[e, 2], 0.25, 0.15);
        }
        if !o.no_engram && (il == 1 || il == 3) {
            push(&t("engram_kv.weight"), &[32, e * (hc + 1)], 0.3, 0.0);
            push(&t("engram_gate.weight"), &[e, hc], 0.4, 0.0);
        }
        push(&t("ffn_gate_inp.weight"), &[e, 8], 0.6, 0.0);
        push(&t("exp_probs_b.bias"), &[8], 0.3, 0.0);
        push(&t("ffn_norm.weight"), &[e], 0.1, 1.0);
        push(&t("ffn_gate_exps.weight"), &[e, 32, 8], 0.25, 0.0);
        push(&t("ffn_up_exps.weight"), &[e, 32, 8], 0.25, 0.0);
        push(&t("ffn_down_exps.weight"), &[32, e, 8], 0.25, 0.0);
        push(&t("ffn_gate_shexp.weight"), &[e, 32], 0.25, 0.0);
        push(&t("ffn_up_shexp.weight"), &[e, 32], 0.25, 0.0);
        push(&t("ffn_down_shexp.weight"), &[32, e], 0.25, 0.0);
    }
    for (name, dims) in &o.extra {
        specs.push((name.clone(), dims.clone(), 0.2, 0.0));
    }
    let mut ts: Vec<TensorSpec> = Vec::new();
    for (name, dims, scale, offset) in specs {
        if o.omit.contains(&name) {
            continue;
        }
        let n: usize = dims.iter().product::<u64>() as usize;
        ts.push(TensorSpec {
            name,
            dims,
            ty: GgmlType::F32,
            data: f32_bytes(&mut r, n, scale, offset),
        });
    }
    write_gguf(&meta, &ts, 32)
}

/// A tiny random `bailingmoe3` model (spec S17-R010): four layers (three Kimi Delta Attention layers, then an MLA layer),
/// width 64, four heads, KDA head width 16, convolution width 4, MLA with a 32-wide query latent, a 32-wide KV latent, a
/// 16-wide nope part, an 8-wide rotated part and 16-wide values, one dense leading layer (width 96), 8 experts with 2 used
/// in 2 groups of which 1 is kept (width 32), a 32-wide shared expert, sigmoid gating with a selection bias, vocabulary
/// [`N_VOCAB`]. `extra` adds metadata (`tokenizer.*` and `general.*` as they are, other keys get the `bailingmoe3.` prefix).
pub fn tiny_bailingmoe3_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_bailingmoe3_impl(seed, extra, false, &[])
}

/// [`tiny_bailingmoe3_with`] with a 32-wide MLA nope part and the per-head `attn_k_b` / `attn_v_b` and the routed expert stacks stored as
/// Q8_0 (signed quants), so a device engine runs them through its quantised expert-indexed kernels (ADR 0035).
pub fn tiny_bailingmoe3_q8(seed: u64) -> Vec<u8> {
    tiny_bailingmoe3_impl(seed, &[], true, &[])
}

/// [`tiny_bailingmoe3_with`] with `drop` metadata keys left out (architecture-prefixed like `extra`). It lets a test
/// reach the defaulted keys a file would otherwise always carry.
pub fn tiny_bailingmoe3_drop(seed: u64, extra: &[(&str, Value)], drop: &[&str]) -> Vec<u8> {
    tiny_bailingmoe3_impl(seed, extra, false, drop)
}

fn tiny_bailingmoe3_impl(seed: u64, extra: &[(&str, Value)], q8: bool, drop: &[&str]) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("bailingmoe3.{s}");
    let (e, nh, hd, dc) = (64u64, 4u64, 16u64, 4u64);
    let (ql, kl, rp, vd) = (32u64, 32u64, 8u64, 16u64);
    let nope = if q8 { 32u64 } else { 16u64 };
    let di = nh * hd;
    let mut meta = vec![
        kv("general.architecture", Value::Str("bailingmoe3".into())),
        kv(&p("block_count"), Value::U32(4)),
        kv(&p("context_length"), Value::U32(256)),
        kv(&p("embedding_length"), Value::U32(e as u32)),
        kv(&p("feed_forward_length"), Value::U32(96)),
        kv(&p("attention.head_count"), Value::U32(nh as u32)),
        kv(
            &p("attention.head_count_kv"),
            Value::Array(vec![
                Value::U32(0),
                Value::U32(0),
                Value::U32(0),
                Value::U32(1),
            ]),
        ),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("expert_group_count"), Value::U32(2)),
        kv(&p("expert_group_used_count"), Value::U32(1)),
        kv(&p("expert_gating_func"), Value::U32(2)),
        kv(&p("attention.key_length"), Value::U32((kl + rp) as u32)),
        kv(&p("attention.value_length"), Value::U32(vd as u32)),
        kv(&p("vocab_size"), Value::U32(N_VOCAB as u32)),
        kv(&p("ssm.conv_kernel"), Value::U32(dc as u32)),
        kv(&p("kda.head_dim"), Value::U32(hd as u32)),
        kv(&p("kda.safe_gate"), Value::Bool(true)),
        kv(&p("kda.gate_lower_bound"), Value::F32(-5.0)),
        kv(&p("attention.q_lora_rank"), Value::U32(ql as u32)),
        kv(&p("attention.kv_lora_rank"), Value::U32(kl as u32)),
        kv(&p("rope.dimension_count"), Value::U32(rp as u32)),
        kv(
            &p("attention.key_length_mla"),
            Value::U32((nope + rp) as u32),
        ),
        kv(&p("attention.value_length_mla"), Value::U32(vd as u32)),
        kv(&p("expert_feed_forward_length"), Value::U32(32)),
        kv(&p("expert_shared_feed_forward_length"), Value::U32(32)),
        kv(&p("expert_shared_count"), Value::U32(1)),
        kv(&p("leading_dense_block_count"), Value::U32(1)),
        kv(&p("expert_weights_scale"), Value::F32(2.5)),
        kv(&p("expert_weights_norm"), Value::Bool(true)),
    ];
    for (k, v) in extra {
        let key = if k.starts_with("tokenizer.") || k.starts_with("general.") {
            (*k).to_owned()
        } else {
            p(k)
        };
        meta.retain(|(have, _)| have != &key);
        meta.push((key, v.clone()));
    }
    for k in drop {
        let key = if k.starts_with("tokenizer.") || k.starts_with("general.") {
            (*k).to_owned()
        } else {
            p(k)
        };
        meta.retain(|(have, _)| have != &key);
    }
    meta.sort_by(|a, b| a.0.cmp(&b.0));
    let mut ts: Vec<TensorSpec> = Vec::new();
    let mut add = |name: String, dims: &[u64], r: &mut Rng, scale: f32, offset: f32| {
        let n: usize = dims.iter().product::<u64>() as usize;
        if q8
            && (name.ends_with("_exps.weight")
                || name.ends_with("attn_k_b.weight")
                || name.ends_with("attn_v_b.weight"))
        {
            ts.push(TensorSpec {
                name,
                dims: dims.to_vec(),
                ty: GgmlType::Q8_0,
                data: q8_signed_bytes(r, n),
            });
            return;
        }
        ts.push(TensorSpec {
            name,
            dims: dims.to_vec(),
            ty: GgmlType::F32,
            data: f32_bytes(r, n, scale, offset),
        });
    };
    add(
        "token_embd.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.5,
        0.0,
    );
    add("output_norm.weight".into(), &[e], &mut r, 0.1, 1.0);
    add(
        "output.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.3,
        0.0,
    );
    for il in 0..4 {
        let t = |s: &str| format!("blk.{il}.{s}");
        add(t("attn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        if il < 3 {
            for n in ["attn_q", "attn_k", "attn_v"] {
                add(t(&format!("{n}.weight")), &[e, di], &mut r, 0.25, 0.0);
            }
            for n in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                add(t(&format!("{n}.weight")), &[dc, 1, di], &mut r, 0.5, 0.0);
            }
            add(t("ssm_f_a.weight"), &[e, di], &mut r, 0.25, 0.0);
            add(t("ssm_dt.bias"), &[di], &mut r, 0.5, 0.0);
            add(t("ssm_a"), &[1, nh], &mut r, 0.4, 0.6);
            add(t("ssm_beta.weight"), &[e, nh], &mut r, 0.3, 0.0);
            add(t("ssm_g_a.weight"), &[e, di], &mut r, 0.25, 0.0);
            add(t("ssm_norm.weight"), &[hd], &mut r, 0.1, 1.0);
            add(t("attn_output.weight"), &[di, e], &mut r, 0.25, 0.0);
        } else {
            add(t("attn_q_a.weight"), &[e, ql], &mut r, 0.25, 0.0);
            add(t("attn_q_a_norm.weight"), &[ql], &mut r, 0.1, 1.0);
            add(
                t("attn_q_b.weight"),
                &[ql, nh * (nope + rp)],
                &mut r,
                0.25,
                0.0,
            );
            add(t("attn_kv_a_mqa.weight"), &[e, kl + rp], &mut r, 0.25, 0.0);
            add(t("attn_kv_a_norm.weight"), &[kl], &mut r, 0.1, 1.0);
            add(t("attn_k_b.weight"), &[nope, kl, nh], &mut r, 0.25, 0.0);
            add(t("attn_v_b.weight"), &[kl, vd, nh], &mut r, 0.25, 0.0);
            add(t("attn_gate.weight"), &[e, nh], &mut r, 0.3, 0.0);
            add(t("attn_output.weight"), &[nh * vd, e], &mut r, 0.25, 0.0);
        }
        add(t("ffn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        if il == 0 {
            add(t("ffn_gate.weight"), &[e, 96], &mut r, 0.25, 0.0);
            add(t("ffn_up.weight"), &[e, 96], &mut r, 0.25, 0.0);
            add(t("ffn_down.weight"), &[96, e], &mut r, 0.25, 0.0);
        } else {
            add(t("ffn_gate_inp.weight"), &[e, 8], &mut r, 0.6, 0.0);
            add(t("exp_probs_b.bias"), &[8], &mut r, 0.2, 0.0);
            add(t("ffn_gate_exps.weight"), &[e, 32, 8], &mut r, 0.25, 0.0);
            add(t("ffn_up_exps.weight"), &[e, 32, 8], &mut r, 0.25, 0.0);
            add(t("ffn_down_exps.weight"), &[32, e, 8], &mut r, 0.25, 0.0);
            add(t("ffn_gate_shexp.weight"), &[e, 32], &mut r, 0.25, 0.0);
            add(t("ffn_up_shexp.weight"), &[e, 32], &mut r, 0.25, 0.0);
            add(t("ffn_down_shexp.weight"), &[32, e], &mut r, 0.25, 0.0);
        }
    }
    write_gguf(&meta, &ts, 32)
}

/// A tiny random `granitehybrid` model (spec S17-R011): four layers (Mamba2, Mamba2, attention, Mamba2), width 64, a Mamba2
/// inner width of 128 in 4 heads with state size 16 and 2 groups, grouped-query attention (4 heads, 2 key/value heads of
/// width 16, no rope, `attention.scale` 0.05), 8 experts with 2 used (width 32) and a 48-wide shared expert, Granite's
/// embedding (3), residual (0.3) and logit (2) scales, vocabulary [`N_VOCAB`]. `extra` adds metadata (`tokenizer.*` and
/// `general.*` as they are, other keys get the `granitehybrid.` prefix).
pub fn tiny_granitehybrid_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_granitehybrid_impl(seed, extra, false)
}

/// [`tiny_granitehybrid_with`] with the routed expert stacks stored as Q8_0 (signed quants), so a device engine runs them through its
/// quantised expert-indexed kernels (ADR 0035).
pub fn tiny_granitehybrid_q8(seed: u64) -> Vec<u8> {
    tiny_granitehybrid_impl(seed, &[], true)
}

fn tiny_granitehybrid_impl(seed: u64, extra: &[(&str, Value)], q8: bool) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("granitehybrid.{s}");
    let (e, di, ds, nh, ng, dc) = (64u64, 128u64, 16u64, 4u64, 2u64, 4u64);
    let cd = di + 2 * ng * ds;
    let mut meta = vec![
        kv("general.architecture", Value::Str("granitehybrid".into())),
        kv(&p("block_count"), Value::U32(4)),
        kv(&p("context_length"), Value::U32(256)),
        kv(&p("embedding_length"), Value::U32(e as u32)),
        kv(&p("feed_forward_length"), Value::U32(32)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(
            &p("attention.head_count_kv"),
            Value::Array(vec![
                Value::U32(0),
                Value::U32(0),
                Value::U32(2),
                Value::U32(0),
            ]),
        ),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("vocab_size"), Value::U32(N_VOCAB as u32)),
        kv(&p("rope.dimension_count"), Value::U32(16)),
        kv(&p("attention.scale"), Value::F32(0.05)),
        kv(&p("embedding_scale"), Value::F32(3.0)),
        kv(&p("residual_scale"), Value::F32(0.3)),
        kv(&p("logit_scale"), Value::F32(2.0)),
        kv(&p("expert_shared_feed_forward_length"), Value::U32(48)),
        kv(&p("ssm.conv_kernel"), Value::U32(dc as u32)),
        kv(&p("ssm.state_size"), Value::U32(ds as u32)),
        kv(&p("ssm.group_count"), Value::U32(ng as u32)),
        kv(&p("ssm.inner_size"), Value::U32(di as u32)),
        kv(&p("ssm.time_step_rank"), Value::U32(nh as u32)),
        kv(&p("rope.scaling.finetuned"), Value::Bool(false)),
    ];
    for (k, v) in extra {
        let key = if k.starts_with("tokenizer.") || k.starts_with("general.") {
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
        if q8 && name.ends_with("_exps.weight") {
            ts.push(TensorSpec {
                name,
                dims: dims.to_vec(),
                ty: GgmlType::Q8_0,
                data: q8_signed_bytes(r, n),
            });
            return;
        }
        ts.push(TensorSpec {
            name,
            dims: dims.to_vec(),
            ty: GgmlType::F32,
            data: f32_bytes(r, n, scale, offset),
        });
    };
    add(
        "token_embd.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.5,
        0.0,
    );
    add("output_norm.weight".into(), &[e], &mut r, 0.1, 1.0);
    add(
        "output.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.3,
        0.0,
    );
    for il in 0..4 {
        let t = |s: &str| format!("blk.{il}.{s}");
        add(t("attn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        if il != 2 {
            add(
                t("ssm_in.weight"),
                &[e, 2 * di + 2 * ng * ds + nh],
                &mut r,
                0.25,
                0.0,
            );
            add(t("ssm_conv1d.weight"), &[dc, cd], &mut r, 0.5, 0.0);
            add(t("ssm_conv1d.bias"), &[cd], &mut r, 0.2, 0.0);
            add(t("ssm_dt.bias"), &[nh], &mut r, 0.5, 0.0);
            add(t("ssm_a"), &[1, nh], &mut r, 0.5, -1.0);
            add(t("ssm_d"), &[1, nh], &mut r, 0.5, 1.0);
            add(t("ssm_norm.weight"), &[di / ng, ng], &mut r, 0.1, 1.0);
            add(t("ssm_out.weight"), &[di, e], &mut r, 0.25, 0.0);
        } else {
            add(t("attn_q.weight"), &[e, 64], &mut r, 0.25, 0.0);
            add(t("attn_k.weight"), &[e, 32], &mut r, 0.25, 0.0);
            add(t("attn_v.weight"), &[e, 32], &mut r, 0.25, 0.0);
            add(t("attn_output.weight"), &[64, e], &mut r, 0.25, 0.0);
        }
        add(t("ffn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        add(t("ffn_gate_inp.weight"), &[e, 8], &mut r, 0.6, 0.0);
        add(t("ffn_gate_exps.weight"), &[e, 32, 8], &mut r, 0.25, 0.0);
        add(t("ffn_up_exps.weight"), &[e, 32, 8], &mut r, 0.25, 0.0);
        add(t("ffn_down_exps.weight"), &[32, e, 8], &mut r, 0.25, 0.0);
        add(t("ffn_gate_shexp.weight"), &[e, 48], &mut r, 0.25, 0.0);
        add(t("ffn_up_shexp.weight"), &[e, 48], &mut r, 0.25, 0.0);
        add(t("ffn_down_shexp.weight"), &[48, e], &mut r, 0.25, 0.0);
    }
    write_gguf(&meta, &ts, 32)
}

/// A tiny random `nemotron_h_moe` model (spec S17-R011): six blocks (Mamba2, MoE, attention, Mamba2, MoE, MoE; with experts
/// every feed-forward block is an MoE, as in llama.cpp), width 64, Mamba2 as in [`tiny_granitehybrid_with`], attention with 4 heads and 2 key/value heads of width 16 (no
/// rope), 8 experts with 2 used (width 32, sigmoid routing with a selection bias, weights normalised and scaled by 2.5), a
/// 48-wide shared expert, vocabulary [`N_VOCAB`]. `extra` adds metadata (`tokenizer.*` and `general.*` as they are, other keys
/// get the `nemotron_h_moe.` prefix).
pub fn tiny_nemotron_h_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_nemotron_h_impl(seed, extra, false)
}

/// [`tiny_nemotron_h_with`] with the routed expert stacks stored as Q8_0 (signed quants), so a device engine runs them through its quantised
/// expert-indexed kernels (ADR 0035).
pub fn tiny_nemotron_h_q8(seed: u64) -> Vec<u8> {
    tiny_nemotron_h_impl(seed, &[], true)
}

fn tiny_nemotron_h_impl(seed: u64, extra: &[(&str, Value)], q8: bool) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("nemotron_h_moe.{s}");
    let (e, di, ds, nh, ng, dc) = (64u64, 128u64, 16u64, 4u64, 2u64, 4u64);
    let cd = di + 2 * ng * ds;
    let u32s = |v: &[u32]| Value::Array(v.iter().map(|&x| Value::U32(x)).collect());
    let mut meta = vec![
        kv("general.architecture", Value::Str("nemotron_h_moe".into())),
        kv(&p("block_count"), Value::U32(6)),
        kv(&p("context_length"), Value::U32(256)),
        kv(&p("embedding_length"), Value::U32(e as u32)),
        kv(&p("feed_forward_length"), u32s(&[0, 48, 0, 0, 48, 48])),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(&p("attention.head_count_kv"), u32s(&[0, 0, 2, 0, 0, 0])),
        kv(&p("attention.key_length"), Value::U32(16)),
        kv(&p("attention.value_length"), Value::U32(16)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        kv(&p("attention.layer_norm_epsilon"), Value::F32(1e-5)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("expert_group_count"), Value::U32(1)),
        kv(&p("expert_group_used_count"), Value::U32(1)),
        kv(&p("vocab_size"), Value::U32(N_VOCAB as u32)),
        kv(&p("rope.dimension_count"), Value::U32(16)),
        kv(&p("expert_feed_forward_length"), Value::U32(32)),
        kv(&p("expert_shared_feed_forward_length"), Value::U32(48)),
        kv(&p("expert_shared_count"), Value::U32(1)),
        kv(&p("expert_weights_norm"), Value::Bool(true)),
        kv(&p("expert_weights_scale"), Value::F32(2.5)),
        kv(&p("ssm.conv_kernel"), Value::U32(dc as u32)),
        kv(&p("ssm.state_size"), Value::U32(ds as u32)),
        kv(&p("ssm.group_count"), Value::U32(ng as u32)),
        kv(&p("ssm.inner_size"), Value::U32(di as u32)),
        kv(&p("ssm.time_step_rank"), Value::U32(nh as u32)),
        kv(&p("rope.scaling.finetuned"), Value::Bool(false)),
    ];
    for (k, v) in extra {
        let key = if k.starts_with("tokenizer.") || k.starts_with("general.") {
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
        if q8 && name.ends_with("_exps.weight") {
            ts.push(TensorSpec {
                name,
                dims: dims.to_vec(),
                ty: GgmlType::Q8_0,
                data: q8_signed_bytes(r, n),
            });
            return;
        }
        ts.push(TensorSpec {
            name,
            dims: dims.to_vec(),
            ty: GgmlType::F32,
            data: f32_bytes(r, n, scale, offset),
        });
    };
    add(
        "token_embd.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.5,
        0.0,
    );
    add("output_norm.weight".into(), &[e], &mut r, 0.1, 1.0);
    add(
        "output.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.3,
        0.0,
    );
    // 0 and 3 Mamba2, 2 attention, 1, 4 and 5 MoE
    for il in 0..6 {
        let t = |s: &str| format!("blk.{il}.{s}");
        add(t("attn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        match il {
            0 | 3 => {
                add(
                    t("ssm_in.weight"),
                    &[e, 2 * di + 2 * ng * ds + nh],
                    &mut r,
                    0.25,
                    0.0,
                );
                add(t("ssm_conv1d.weight"), &[dc, cd], &mut r, 0.5, 0.0);
                add(t("ssm_conv1d.bias"), &[cd], &mut r, 0.2, 0.0);
                add(t("ssm_dt.bias"), &[nh], &mut r, 0.5, 0.0);
                add(t("ssm_a"), &[1, nh], &mut r, 0.5, -1.0);
                add(t("ssm_d"), &[1, nh], &mut r, 0.5, 1.0);
                add(t("ssm_norm.weight"), &[di / ng, ng], &mut r, 0.1, 1.0);
                add(t("ssm_out.weight"), &[di, e], &mut r, 0.25, 0.0);
            }
            2 => {
                add(t("attn_q.weight"), &[e, 64], &mut r, 0.25, 0.0);
                add(t("attn_k.weight"), &[e, 32], &mut r, 0.25, 0.0);
                add(t("attn_v.weight"), &[e, 32], &mut r, 0.25, 0.0);
                add(t("attn_output.weight"), &[64, e], &mut r, 0.25, 0.0);
            }
            _ => {
                add(t("ffn_gate_inp.weight"), &[e, 8], &mut r, 0.6, 0.0);
                add(t("exp_probs_b.bias"), &[8], &mut r, 0.2, 0.0);
                add(t("ffn_up_exps.weight"), &[e, 32, 8], &mut r, 0.25, 0.0);
                add(t("ffn_down_exps.weight"), &[32, e, 8], &mut r, 0.25, 0.0);
                add(t("ffn_up_shexp.weight"), &[e, 48], &mut r, 0.25, 0.0);
                add(t("ffn_down_shexp.weight"), &[48, e], &mut r, 0.25, 0.0);
            }
        }
    }
    write_gguf(&meta, &ts, 32)
}

/// A tiny random `nemochonk` model (ADR 0057, spec S26): six blocks (GDP + dense FFN, GDP alone, sparse attention + MoE, GDP + MoE,
/// sparse attention + MoE, GDP + dense FFN), width 64, three residual streams, two GDP heads (state 128, value 64, three Householder
/// steps, as llama.cpp's loader requires), two attention heads of 16 with one KV head and an indexer of two heads, width 8 and
/// `top_k` 4 (so a prompt of five tokens already selects), 8 experts with 3 used (latent 24, width 32, sigmoid gating with a
/// selection bias in `score` space, weights normalised and scaled by 3.16), a 32-wide shared expert, vocabulary [`N_VOCAB`].
/// `extra` adds metadata (`tokenizer.*` and `general.*` as they are, other keys get the `nemochonk.` prefix).
pub fn tiny_nemochonk_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_nemochonk_bytes(seed, extra, false, None, (8, 32))
}

/// [`tiny_nemochonk_with`] with the matrices the real file stores as `Q8_0` (every 2D product matrix with a whole number of 32-blocks
/// per row, except the router and the indexer's head weights) stored as random `Q8_0` blocks (spec S27-R006..R008).
pub fn tiny_nemochonk_q8(seed: u64) -> Vec<u8> {
    tiny_nemochonk_bytes(seed, &[], true, None, (8, 32))
}

/// [`tiny_nemochonk_q8`] with the expert stacks in MXFP4 and a latent width of 32.
#[must_use]
pub fn tiny_nemochonk_mxfp4(seed: u64) -> Vec<u8> {
    tiny_nemochonk_experts(seed, &|_| GgmlType::Mxfp4)
}

/// [`tiny_nemochonk_mxfp4`] with the metadata `extra`, as [`tiny_nemochonk_with`] takes it.
#[must_use]
pub fn tiny_nemochonk_mxfp4_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_nemochonk_bytes(seed, extra, true, Some(&|_| GgmlType::Mxfp4), (8, 32))
}

/// [`tiny_nemochonk_mxfp4_with`] with `experts` in each of its three blocks that have some, of [`LARGE_EXPERT`] bytes each: a file
/// whose experts fill a store of a size that shows on the card. Every eighth expert has the same weights.
#[must_use]
pub fn tiny_nemochonk_many_experts(seed: u64, extra: &[(&str, Value)], experts: u64) -> Vec<u8> {
    let kind = |_: &str| GgmlType::Mxfp4;
    tiny_nemochonk_bytes(seed, extra, true, Some(&kind), (experts, 4096))
}

/// Both matrices of an expert of [`tiny_nemochonk_many_experts`].
pub const LARGE_EXPERT: u64 = 2 * 32 * 4096 / 32 * 17;

/// [`tiny_nemochonk_mxfp4`] with the kind `kind_of` gives for each expert stack's name: `F32`, `F16`, `Q8_0` or `MXFP4`.
#[must_use]
pub fn tiny_nemochonk_experts(seed: u64, kind_of: &dyn Fn(&str) -> GgmlType) -> Vec<u8> {
    tiny_nemochonk_bytes(seed, &[], true, Some(kind_of), (8, 32))
}

/// Ranked profile uploads for the six-block, eight-expert tiny NemoChonk fixture. `counts` is layer-major and has 48 entries.
///
/// # Panics
/// If `counts` has another length or the fixture's validated stacks cannot make the plan (a fixture bug).
pub fn tiny_nemochonk_uploads(
    set: &strata_gguf::GgufSet,
    counts: Vec<u64>,
) -> Vec<strata_engine::residency::ProfileUpload<'_>> {
    assert_eq!(counts.len(), 6 * 8, "one count per fixture expert");
    let stacks = strata_engine::nemochonk::expert_stacks(set).expect("fixture expert stacks");
    let profile = strata_engine::expert_plan::Profile::from_counts(6, 8, 24, &counts);
    let mapping: Vec<_> = stacks
        .iter()
        .map(|(block, up, _)| (*block, up.data.as_ptr() as usize))
        .collect();
    let log = strata_engine::residency::ProfileLog::new(&mapping, Some((6, 8, counts)))
        .expect("fixture profile log");
    strata_engine::residency::profile_uploads(&log, &profile, &stacks).expect("fixture uploads")
}

fn tiny_nemochonk_bytes(
    seed: u64,
    extra: &[(&str, Value)],
    quantised: bool,
    experts: Option<&dyn Fn(&str) -> GgmlType>,
    (nx, ffe): (u64, u64),
) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("nemochonk.{s}");
    let (e, nl, ng, dk, dv, hr) = (64u64, 6usize, 2u64, 128u64, 64u64, 3u64);
    let d_inner = ng * dv;
    let cd = ng * (dk + hr * (dk + dv));
    // MXFP4 blocks hold 32 values: the latent width is one block then
    let lat = if experts.is_some() { 32u64 } else { 24u64 };
    let (nxu, ffs) = (3u32, ffe);
    let (nh, hd, ih, idim) = (2u64, 16u64, 2u64, 8u64);
    let kvh = [0u32, 0, 1, 0, 1, 0];
    let ff = [48u32, 0, 0, 0, 0, 48];
    let fe = [0, 0, ffe as u32, ffe as u32, ffe as u32, 0];
    let u32s = |v: &[u32]| Value::Array(v.iter().map(|&x| Value::U32(x)).collect());
    let mut meta = vec![
        kv("general.architecture", Value::Str("nemochonk".into())),
        kv(&p("block_count"), Value::U32(nl as u32)),
        kv(&p("context_length"), Value::U32(256)),
        kv(&p("embedding_length"), Value::U32(e as u32)),
        kv(&p("feed_forward_length"), u32s(&ff)),
        kv(&p("attention.head_count"), Value::U32(nh as u32)),
        kv(&p("attention.head_count_kv"), u32s(&kvh)),
        kv(&p("attention.key_length"), Value::U32(hd as u32)),
        kv(&p("attention.value_length"), Value::U32(hd as u32)),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        kv(&p("attention.layer_norm_epsilon"), Value::F32(1e-6)),
        kv(&p("attention.indexer.head_count"), Value::U32(ih as u32)),
        kv(&p("attention.indexer.key_length"), Value::U32(idim as u32)),
        kv(&p("attention.indexer.top_k"), Value::U32(4)),
        kv(&p("expert_count"), Value::U32(nx as u32)),
        kv(&p("expert_used_count"), Value::U32(nxu)),
        kv(&p("expert_shared_count"), Value::U32(1)),
        kv(&p("expert_feed_forward_length"), u32s(&fe)),
        kv(&p("expert_weights_norm"), Value::Bool(true)),
        kv(&p("expert_weights_scale"), Value::F32(3.16)),
        kv(&p("expert_gating_func"), Value::U32(2)),
        kv(&p("moe_latent_size"), Value::U32(lat as u32)),
        kv(&p("router_bias_space"), Value::Str("score".into())),
        kv(&p("hyper_connection.count"), Value::U32(3)),
        kv(&p("vocab_size"), Value::U32(N_VOCAB as u32)),
        kv(&p("ssm.conv_kernel"), Value::U32(4)),
        kv(&p("ssm.state_size"), Value::U32(dk as u32)),
        kv(&p("ssm.group_count"), Value::U32(ng as u32)),
        kv(&p("ssm.inner_size"), Value::U32(d_inner as u32)),
        kv(&p("ssm.time_step_rank"), Value::U32(ng as u32)),
    ];
    for (k, v) in extra {
        let key = if k.starts_with("tokenizer.") || k.starts_with("general.") {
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
        let q8 = quantised
            && dims.len() == 2
            && dims[0].is_multiple_of(32)
            && name != "token_embd.weight"
            && !name.ends_with("ffn_gate_inp.weight")
            && !name.ends_with("indexer.proj.weight")
            && !name.ends_with("ssm_conv1d.weight");
        let (ty, data) = if q8 {
            (GgmlType::Q8_0, q8_bytes(r, n))
        } else if nx > 8 && name.ends_with("_exps.weight") {
            // gigabytes as F32, and replaced below
            (GgmlType::F32, Vec::new())
        } else {
            (GgmlType::F32, f32_bytes(r, n, scale, offset))
        };
        let mut dims = dims.to_vec();
        if quantised {
            // as the real file's converter writes its matrices: four dimensions, the last two 1
            dims.resize(dims.len().max(4), 1);
        }
        ts.push(TensorSpec {
            name,
            dims,
            ty,
            data,
        });
    };
    add(
        "token_embd.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.5,
        0.0,
    );
    add("output_norm.weight".into(), &[e], &mut r, 0.1, 1.0);
    add("hc_head_read.weight".into(), &[3], &mut r, 0.2, 0.4);
    add(
        "output.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.3,
        0.0,
    );
    for il in 0..nl {
        let t = |s: &str| format!("blk.{il}.{s}");
        add(t("attn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        add(t("hc_attn_read.weight"), &[3], &mut r, 0.2, 0.4);
        add(t("hc_attn_write.weight"), &[3], &mut r, 0.3, 0.8);
        add(t("hc_attn_mix.weight"), &[3, 3], &mut r, 0.2, 0.3);
        if kvh[il] == 0 {
            add(t("attn_q.weight"), &[e, ng * dk], &mut r, 0.25, 0.0);
            add(t("attn_k.weight"), &[e, ng * dk * hr], &mut r, 0.25, 0.0);
            add(t("attn_v.weight"), &[e, d_inner * hr], &mut r, 0.25, 0.0);
            add(t("attn_output.weight"), &[d_inner, e], &mut r, 0.25, 0.0);
            add(t("attn_gate.weight"), &[e, d_inner], &mut r, 0.25, 0.0);
            add(t("ssm_conv1d.weight"), &[4, cd], &mut r, 0.5, 0.0);
            add(t("ssm_alpha.weight"), &[e, ng], &mut r, 0.25, 0.0);
            add(t("ssm_beta.weight"), &[e, ng * hr], &mut r, 0.25, 0.0);
            add(t("ssm_a.weight"), &[ng], &mut r, 0.5, -1.0);
            add(t("ssm_dt.bias"), &[ng], &mut r, 0.5, 0.0);
            add(t("ssm_norm.weight"), &[d_inner], &mut r, 0.1, 1.0);
        } else {
            add(t("attn_q.weight"), &[e, nh * hd], &mut r, 0.25, 0.0);
            add(t("attn_k.weight"), &[e, hd], &mut r, 0.25, 0.0);
            add(t("attn_v.weight"), &[e, hd], &mut r, 0.25, 0.0);
            add(t("attn_output.weight"), &[nh * hd, e], &mut r, 0.25, 0.0);
            add(t("indexer.q_norm.weight"), &[e], &mut r, 0.1, 1.0);
            add(t("indexer.q_norm.bias"), &[e], &mut r, 0.1, 0.0);
            add(t("indexer.k_norm.weight"), &[idim], &mut r, 0.1, 1.0);
            add(t("indexer.k_norm.bias"), &[idim], &mut r, 0.1, 0.0);
            add(
                t("indexer.attn_q_b.weight"),
                &[e, idim * ih],
                &mut r,
                0.4,
                0.0,
            );
            add(t("indexer.attn_k.weight"), &[e, idim], &mut r, 0.4, 0.0);
            add(t("indexer.proj.weight"), &[e, ih], &mut r, 0.6, 0.0);
        }
        if ff[il] == 0 && fe[il] == 0 {
            continue;
        }
        add(t("ffn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        add(t("hc_ffn_read.weight"), &[3], &mut r, 0.2, 0.4);
        add(t("hc_ffn_write.weight"), &[3], &mut r, 0.3, 0.8);
        add(t("hc_ffn_mix.weight"), &[3, 3], &mut r, 0.2, 0.3);
        if fe[il] == 0 {
            add(
                t("ffn_up.weight"),
                &[e, u64::from(ff[il])],
                &mut r,
                0.25,
                0.0,
            );
            add(
                t("ffn_down.weight"),
                &[u64::from(ff[il]), e],
                &mut r,
                0.25,
                0.0,
            );
        } else {
            add(t("hc_moe_read.weight"), &[3], &mut r, 0.2, 0.4);
            add(t("ffn_pre_exp_norm.weight"), &[e], &mut r, 0.1, 1.0);
            add(t("ffn_gate_inp.weight"), &[e, nx], &mut r, 0.6, 0.0);
            add(t("exp_probs_b.bias"), &[nx], &mut r, 0.2, 0.0);
            add(t("ffn_latent_down.weight"), &[e, lat], &mut r, 0.25, 0.0);
            add(t("ffn_latent_up.weight"), &[lat, e], &mut r, 0.25, 0.0);
            add(t("ffn_routed_norm.weight"), &[lat], &mut r, 0.1, 1.0);
            add(t("ffn_up_exps.weight"), &[lat, ffe, nx], &mut r, 0.25, 0.0);
            add(
                t("ffn_down_exps.weight"),
                &[ffe, lat, nx],
                &mut r,
                0.25,
                0.0,
            );
            add(t("ffn_up_shexp.weight"), &[e, ffs], &mut r, 0.25, 0.0);
            add(t("ffn_down_shexp.weight"), &[ffs, e], &mut r, 0.25, 0.0);
        }
    }
    if let Some(kind_of) = experts {
        let mut r = Rng(seed.wrapping_add(17) | 1);
        for t in ts.iter_mut().filter(|t| t.name.ends_with("_exps.weight")) {
            let n = t.dims.iter().product::<u64>() as usize;
            t.ty = kind_of(&t.name);
            t.data = match t.ty {
                GgmlType::F32 => f32_bytes(&mut r, n, 0.25, 0.0),
                GgmlType::F16 => (0..n)
                    .flat_map(|_| strata_gguf::f32_to_f16(0.25 * r.next()).to_le_bytes())
                    .collect(),
                GgmlType::Q8_0 => q8_signed_bytes(&mut r, n),
                GgmlType::Q4_0 => (0..n / 32)
                    .flat_map(|_| {
                        let mut block = [0u8; 18];
                        block[..2].copy_from_slice(&strata_gguf::f32_to_f16(0.03).to_le_bytes());
                        block[2..].fill_with(|| ((r.next() + 1.0) * 127.9) as u8);
                        block
                    })
                    .collect(),
                GgmlType::Mxfp4 if nx > 8 => {
                    let eight = mxfp4_bytes(&mut r, n / nx as usize * 8);
                    let all = eight.iter().copied().cycle();
                    all.take(n / 32 * 17).collect()
                }
                GgmlType::Mxfp4 => mxfp4_bytes(&mut r, n),
                other => panic!("no {} expert stacks here", other.name()),
            };
        }
    }
    write_gguf(&meta, &ts, 32)
}

/// A file of one `Q8_0` `output.weight` with as many rows as `nemochonk`'s real vocabulary, 64 values each.
#[must_use]
pub fn large_head() -> Vec<u8> {
    let (rows, cols) = (262_144u64, 64u64);
    let head = TensorSpec {
        name: "output.weight".into(),
        dims: vec![cols, rows],
        ty: GgmlType::Q8_0,
        data: q8_signed_bytes(&mut Rng(77), (rows * cols) as usize),
    };
    write_gguf(&[], &[head], 32)
}

/// `off`, which holds the matrix of [`large_head`], multiplies a full chunk of activations by it with the CPU's bits.
pub fn check_large_head(
    set: &strata_gguf::GgufSet,
    off: &dyn strata_engine::offload::MatvecOffload,
) {
    let (rows, cols, n) = (262_144, 64, strata_engine::offload::BATCH_MAX);
    let data = set.tensor_data("output.weight").unwrap();
    let mut r = Rng(5);
    let x: Vec<f32> = (0..n * cols).map(|_| r.next()).collect();
    let mut want = vec![0f32; n * rows];
    strata_engine::linear::Matrix::new(data, GgmlType::Q8_0, rows, cols)
        .unwrap()
        .matmul(&x, n, &mut want);
    let mut got = vec![0f32; n * rows];
    let mut jobs = [strata_engine::offload::Job {
        data,
        ty: GgmlType::Q8_0,
        rows,
        cols,
        out: &mut got,
    }];
    assert!(off.matvec_group(&mut jobs, &x), "the device declined");
    assert_eq!(off.stats().failed_calls, 0);
    let bad = got
        .iter()
        .zip(&want)
        .filter(|(a, b)| a.to_bits() != b.to_bits());
    assert_eq!(bad.count(), 0, "of {} logits", want.len());
}

/// A tiny random `lfm2moe` model (spec S17-R012): four layers (short convolution, short convolution, attention, short
/// convolution), width 64, convolution width 3, attention with 4 heads and 2 key/value heads of width 16 (per-head QK norm,
/// NEOX rope), one dense leading layer (width 96), 8 experts with 2 used (width 32, sigmoid gating with a selection bias),
/// vocabulary [`N_VOCAB`]. `extra` adds metadata (`tokenizer.*` and `general.*` as they are, other keys get the `lfm2moe.`
/// prefix).
pub fn tiny_lfm2moe_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_lfm2moe_impl(seed, extra, false)
}

/// [`tiny_lfm2moe_with`] with the routed expert stacks stored as Q8_0 (signed quants), so a device engine runs them through its quantised
/// expert-indexed kernels (ADR 0035).
pub fn tiny_lfm2moe_q8(seed: u64) -> Vec<u8> {
    tiny_lfm2moe_impl(seed, &[], true)
}

fn tiny_lfm2moe_impl(seed: u64, extra: &[(&str, Value)], q8: bool) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("lfm2moe.{s}");
    let (e, lc) = (64u64, 3u64);
    let mut meta = vec![
        kv("general.architecture", Value::Str("lfm2moe".into())),
        kv(&p("block_count"), Value::U32(4)),
        kv(&p("context_length"), Value::U32(256)),
        kv(&p("embedding_length"), Value::U32(e as u32)),
        kv(&p("feed_forward_length"), Value::U32(96)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(
            &p("attention.head_count_kv"),
            Value::Array(vec![
                Value::U32(0),
                Value::U32(0),
                Value::U32(2),
                Value::U32(0),
            ]),
        ),
        kv(&p("rope.freq_base"), Value::F32(10000.0)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("expert_feed_forward_length"), Value::U32(32)),
        kv(&p("leading_dense_block_count"), Value::U32(1)),
        kv(&p("expert_gating_func"), Value::U32(2)),
        kv(&p("vocab_size"), Value::U32(N_VOCAB as u32)),
        kv(&p("shortconv.l_cache"), Value::U32(lc as u32)),
    ];
    for (k, v) in extra {
        let key = if k.starts_with("tokenizer.") || k.starts_with("general.") {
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
        if q8 && name.ends_with("_exps.weight") {
            ts.push(TensorSpec {
                name,
                dims: dims.to_vec(),
                ty: GgmlType::Q8_0,
                data: q8_signed_bytes(r, n),
            });
            return;
        }
        ts.push(TensorSpec {
            name,
            dims: dims.to_vec(),
            ty: GgmlType::F32,
            data: f32_bytes(r, n, scale, offset),
        });
    };
    add(
        "token_embd.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.5,
        0.0,
    );
    add("token_embd_norm.weight".into(), &[e], &mut r, 0.1, 1.0);
    add(
        "output.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.3,
        0.0,
    );
    for il in 0..4 {
        let t = |s: &str| format!("blk.{il}.{s}");
        add(t("attn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        if il == 2 {
            add(t("attn_q.weight"), &[e, 64], &mut r, 0.25, 0.0);
            add(t("attn_k.weight"), &[e, 32], &mut r, 0.25, 0.0);
            add(t("attn_v.weight"), &[e, 32], &mut r, 0.25, 0.0);
            add(t("attn_output.weight"), &[64, e], &mut r, 0.25, 0.0);
            add(t("attn_q_norm.weight"), &[16], &mut r, 0.1, 1.0);
            add(t("attn_k_norm.weight"), &[16], &mut r, 0.1, 1.0);
        } else {
            add(
                t("shortconv.in_proj.weight"),
                &[e, 3 * e],
                &mut r,
                0.25,
                0.0,
            );
            add(t("shortconv.conv.weight"), &[lc, e], &mut r, 0.5, 0.0);
            add(t("shortconv.out_proj.weight"), &[e, e], &mut r, 0.25, 0.0);
        }
        add(t("ffn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        if il == 0 {
            add(t("ffn_gate.weight"), &[e, 96], &mut r, 0.25, 0.0);
            add(t("ffn_up.weight"), &[e, 96], &mut r, 0.25, 0.0);
            add(t("ffn_down.weight"), &[96, e], &mut r, 0.25, 0.0);
        } else {
            add(t("ffn_gate_inp.weight"), &[e, 8], &mut r, 0.6, 0.0);
            add(t("exp_probs_b.bias"), &[8], &mut r, 0.2, 0.0);
            add(t("ffn_gate_exps.weight"), &[e, 32, 8], &mut r, 0.25, 0.0);
            add(t("ffn_up_exps.weight"), &[e, 32, 8], &mut r, 0.25, 0.0);
            add(t("ffn_down_exps.weight"), &[32, e, 8], &mut r, 0.25, 0.0);
        }
    }
    write_gguf(&meta, &ts, 32)
}

/// A tiny random `gemma4` model (spec S17-R013): four layers (three sliding-window layers of head width 16 and window 4, one
/// full layer of head width 32 without `attn_v`, so its value is the raw key projection, with `rope_freqs.weight`), width 64,
/// 4 heads, a dense MLP of width 48 on every layer and a routed branch (8 experts, 2 used, width 16, per-expert output
/// scale, `layer_output_scale`) on layers 0, 2 and 3 (layer 0 with the fused `gate_up` tensor, layers 2 and 3 with separate
/// gate and up), layer 1 dense only; final logit softcap 30; tied output; vocabulary [`N_VOCAB`]. `extra` adds metadata
/// (`tokenizer.*` and `general.*` as they are, other keys get the `gemma4.` prefix).
pub fn tiny_gemma4_with(seed: u64, extra: &[(&str, Value)]) -> Vec<u8> {
    tiny_gemma4_impl(seed, extra, false)
}

/// [`tiny_gemma4_with`] with 32-wide routed experts stored as Q8_0 (signed quants), so a device engine runs them through its quantised
/// expert-indexed kernels (ADR 0035).
pub fn tiny_gemma4_q8(seed: u64) -> Vec<u8> {
    tiny_gemma4_impl(seed, &[], true)
}

fn tiny_gemma4_impl(seed: u64, extra: &[(&str, Value)], q8: bool) -> Vec<u8> {
    let mut r = Rng(seed | 1);
    let ffe: u64 = if q8 { 32 } else { 16 };
    let kv = |k: &str, v: Value| (k.to_owned(), v);
    let p = |s: &str| format!("gemma4.{s}");
    let e = 64u64;
    let swa = [true, true, true, false];
    let mut meta = vec![
        kv("general.architecture", Value::Str("gemma4".into())),
        kv(&p("block_count"), Value::U32(4)),
        kv(&p("context_length"), Value::U32(256)),
        kv(&p("embedding_length"), Value::U32(e as u32)),
        kv(&p("feed_forward_length"), Value::U32(48)),
        kv(&p("attention.head_count"), Value::U32(4)),
        kv(
            &p("attention.head_count_kv"),
            Value::Array(vec![
                Value::U32(2),
                Value::U32(2),
                Value::U32(2),
                Value::U32(1),
            ]),
        ),
        kv(
            &p("attention.sliding_window_pattern"),
            Value::Array(swa.iter().map(|&b| Value::Bool(b)).collect()),
        ),
        kv(&p("attention.sliding_window"), Value::U32(4)),
        kv(&p("attention.key_length"), Value::U32(32)),
        kv(&p("attention.value_length"), Value::U32(32)),
        kv(&p("attention.key_length_swa"), Value::U32(16)),
        kv(&p("attention.value_length_swa"), Value::U32(16)),
        kv(&p("rope.dimension_count"), Value::U32(32)),
        kv(&p("rope.dimension_count_swa"), Value::U32(16)),
        kv(&p("rope.freq_base"), Value::F32(1.0e6)),
        kv(&p("rope.freq_base_swa"), Value::F32(1.0e4)),
        kv(&p("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        kv(&p("final_logit_softcapping"), Value::F32(30.0)),
        kv(&p("embedding_length_per_layer_input"), Value::U32(0)),
        kv(&p("expert_count"), Value::U32(8)),
        kv(&p("expert_used_count"), Value::U32(2)),
        kv(&p("expert_feed_forward_length"), Value::U32(ffe as u32)),
    ];
    for (k, v) in extra {
        let key = if k.starts_with("tokenizer.") || k.starts_with("general.") {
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
        if q8 && name.ends_with("_exps.weight") {
            ts.push(TensorSpec {
                name,
                dims: dims.to_vec(),
                ty: GgmlType::Q8_0,
                data: q8_signed_bytes(r, n),
            });
            return;
        }
        ts.push(TensorSpec {
            name,
            dims: dims.to_vec(),
            ty: GgmlType::F32,
            data: f32_bytes(r, n, scale, offset),
        });
    };
    add(
        "token_embd.weight".into(),
        &[e, N_VOCAB as u64],
        &mut r,
        0.5,
        0.0,
    );
    add("output_norm.weight".into(), &[e], &mut r, 0.1, 1.0);
    add("rope_freqs.weight".into(), &[16], &mut r, 0.2, 1.0);
    for (il, &is_swa) in swa.iter().enumerate() {
        let t = |s: &str| format!("blk.{il}.{s}");
        let (hd, nkv) = if is_swa { (16u64, 2u64) } else { (32, 1) };
        add(t("attn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        add(t("attn_q.weight"), &[e, 4 * hd], &mut r, 0.25, 0.0);
        add(t("attn_k.weight"), &[e, nkv * hd], &mut r, 0.25, 0.0);
        if is_swa {
            add(t("attn_v.weight"), &[e, nkv * hd], &mut r, 0.25, 0.0);
        }
        add(t("attn_output.weight"), &[4 * hd, e], &mut r, 0.25, 0.0);
        add(t("attn_q_norm.weight"), &[hd], &mut r, 0.1, 1.0);
        add(t("attn_k_norm.weight"), &[hd], &mut r, 0.1, 1.0);
        add(t("post_attention_norm.weight"), &[e], &mut r, 0.1, 1.0);
        add(t("ffn_norm.weight"), &[e], &mut r, 0.1, 1.0);
        add(t("ffn_gate.weight"), &[e, 48], &mut r, 0.25, 0.0);
        add(t("ffn_up.weight"), &[e, 48], &mut r, 0.25, 0.0);
        add(t("ffn_down.weight"), &[48, e], &mut r, 0.25, 0.0);
        add(t("post_ffw_norm.weight"), &[e], &mut r, 0.1, 1.0);
        add(t("layer_output_scale.weight"), &[1], &mut r, 0.1, 0.8);
        if il != 1 {
            add(t("ffn_gate_inp.weight"), &[e, 8], &mut r, 0.6, 0.0);
            add(t("ffn_gate_inp.scale"), &[e], &mut r, 0.2, 1.0);
            add(t("pre_ffw_norm_2.weight"), &[e], &mut r, 0.1, 1.0);
            add(t("post_ffw_norm_1.weight"), &[e], &mut r, 0.1, 1.0);
            add(t("post_ffw_norm_2.weight"), &[e], &mut r, 0.1, 1.0);
            if il == 0 {
                add(
                    t("ffn_gate_up_exps.weight"),
                    &[e, 2 * ffe, 8],
                    &mut r,
                    0.25,
                    0.0,
                );
            } else {
                add(t("ffn_gate_exps.weight"), &[e, ffe, 8], &mut r, 0.25, 0.0);
                add(t("ffn_up_exps.weight"), &[e, ffe, 8], &mut r, 0.25, 0.0);
            }
            add(t("ffn_down_exps.weight"), &[ffe, e, 8], &mut r, 0.25, 0.0);
            add(t("ffn_down_exps.scale"), &[8], &mut r, 0.2, 1.0);
        }
    }
    write_gguf(&meta, &ts, 32)
}

/// A byte digest of a sequence state: the position, each layer's kind, and every stored value. The device tests use it to
/// prove that a refused slot install wrote nothing: `install_slot_state` must validate every layer before its first write.
pub fn state_digest(st: &strata_engine::model::SeqState) -> Vec<u8> {
    use strata_engine::model::LayerState;
    let mut out = st.pos.to_le_bytes().to_vec();
    let put = |x: &[f32], out: &mut Vec<u8>| {
        for v in x {
            out.extend(v.to_bits().to_le_bytes());
        }
    };
    for l in &st.layers {
        match l {
            LayerState::Attn(c) => {
                out.push(1);
                put(&c.k.to_f32(), &mut out);
                out.push(2);
                put(&c.v.to_f32(), &mut out);
            }
            LayerState::Linear(s) => {
                out.push(3);
                put(&s.conv, &mut out);
                out.push(4);
                put(&s.s, &mut out);
            }
            LayerState::Dsv4(_) => out.push(5),
            LayerState::Dsv41(_) => out.push(6),
        }
    }
    out
}

/// Drops one stored value from `layer` of `st`, so an install must refuse it (the validate pass). Returns `false` for a layer
/// kind the helper does not know.
pub fn corrupt_layer_state(st: &mut strata_engine::model::SeqState, layer: usize) -> bool {
    use strata_engine::model::LayerState;
    match &mut st.layers[layer] {
        LayerState::Attn(c) => {
            let mut k = c.k.to_f32();
            if k.is_empty() {
                return false;
            }
            k.pop();
            c.k = strata_engine::attention::KvStore::from_f32(
                strata_engine::attention::KvFormat::F32,
                &k,
                1,
            );
            true
        }
        LayerState::Linear(s) => {
            if s.conv.is_empty() {
                return false;
            }
            s.conv.pop();
            true
        }
        _ => false,
    }
}
