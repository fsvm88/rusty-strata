//! Hostile GGUF hyperparameters that reach an unchecked product, subtraction or index in a load path (S17-R003,
//! S04-R001): every case must be a typed load error, never a panic or a wrapped dimension.
#![allow(missing_docs)]
use strata_testkit as common;

use common::{Deepseek2Opts, Deepseek4Opts, Deepseek41Opts, GptOssOpts, MoeOpts};
use strata_engine::bailingmoe3::BailingMoe3;
use strata_engine::deepseek2::Deepseek2;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek41::Deepseek41;
use strata_engine::gemma4::Gemma4;
use strata_engine::gptoss::GptOss;
use strata_engine::granitehybrid::GraniteHybrid;
use strata_engine::lfm2::Lfm2Moe;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::Qwen35Moe;
use strata_engine::model4::Qwen4Exp;
use strata_engine::nemotron_h::NemotronH;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::{GgufSet, Value};

fn with_bytes<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "strata-hostile-meta-{tag}-{}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

fn refused(
    tag: &str,
    bytes: &[u8],
    load: impl for<'a> FnOnce(&'a GgufSet) -> Result<(), strata_engine::model::ModelError>,
    needle: &str,
) {
    let err = with_bytes(tag, bytes, |set| match load(set) {
        Ok(()) => panic!("{tag}: the load must fail"),
        Err(e) => e.to_string(),
    });
    assert!(err.contains(needle), "{tag}: {err}");
}

// covers S17-R003
#[test]
fn absurd_qwen35_attention_widths_are_errors() {
    // `2 * head_dim * head_count` (the query gate) used to overflow in the bind
    refused(
        "qwen35-heads",
        &common::tiny_model_with(
            5,
            &[
                ("attention.head_count", Value::U64(u64::MAX)),
                ("attention.head_count_kv", Value::U64(1)),
            ],
        ),
        |set| Qwen35Moe::load(set).map(drop),
        "overflows",
    );
    // the delta-net convolution width `2 * groups * state + heads * head_dim` used to overflow in the bind
    refused(
        "qwen35-gdn",
        &common::tiny_model_with(
            5,
            &[
                ("ssm.group_count", Value::U64(1 << 32)),
                ("ssm.time_step_rank", Value::U64(1 << 32)),
                ("ssm.state_size", Value::U64(1 << 32)),
            ],
        ),
        |set| Qwen35Moe::load(set).map(drop),
        "overflows",
    );
    // the convolution window keeps `conv_kernel - 1` columns: kernel 1 underflowed the shift on the first token
    refused(
        "qwen35-conv-1",
        &common::tiny_model_with(5, &[("ssm.conv_kernel", Value::U32(1))]),
        |set| Qwen35Moe::load(set).map(drop),
        "at least 2",
    );
}

// covers S17-R003
#[test]
fn absurd_qwen4exp_indexer_budgets_are_errors() {
    // the QSA cell budget is `top_k + ratio - 1`: a hostile pair used to overflow on the first token
    let ratios =
        |last: Value| Value::Array(vec![Value::U64(0), Value::U64(0), Value::U64(0), last]);
    refused(
        "qwen4-qsa-ratio",
        &common::tiny_qwen4_qsa_with(
            5,
            &[("attention.compress_ratios", ratios(Value::U64(u64::MAX)))],
        ),
        |set| Qwen4Exp::load(set).map(drop),
        "overflows",
    );
    refused(
        "qwen4-qsa-top-k",
        &common::tiny_qwen4_qsa_with(5, &[("attention.indexer.top_k", Value::U32(0))]),
        |set| Qwen4Exp::load(set).map(drop),
        "overflows",
    );
    // the QSA indexer rotates the trailing rope width of a head; a head shorter than that panicked on the first block
    refused(
        "qwen4-qsa-rope",
        &common::tiny_qwen4_qsa_with(5, &[("attention.indexer.key_length", Value::U32(4))]),
        |set| Qwen4Exp::load(set).map(drop),
        "below rope.dimension_count",
    );
    // the indexer's query width is `head_count * key_length`: computed before any tensor shape could bound it
    refused(
        "qwen4-qsa-width",
        &common::tiny_qwen4_qsa_with(
            5,
            &[
                ("attention.indexer.head_count", Value::U64(1 << 33)),
                ("attention.indexer.key_length", Value::U64(1 << 32)),
            ],
        ),
        |set| Qwen4Exp::load(set).map(drop),
        "overflows",
    );
    // a present `compress_ratios` array must describe every layer; a short one silently made layers dense
    refused(
        "qwen4-ratios-short",
        &common::tiny_qwen4_qsa_with(
            5,
            &[(
                "attention.compress_ratios",
                Value::Array(vec![Value::U64(4), Value::U64(4)]),
            )],
        ),
        |set| Qwen4Exp::load(set).map(drop),
        "block_count entries",
    );
}

// covers S17-R003
#[test]
fn absurd_qwen4exp_hyper_connection_width_is_an_error() {
    // `hyper_connection.count * embedding_length` (`hc_dim`) used to overflow before validation
    refused(
        "qwen4-hc",
        &common::tiny_qwen4_with(5, &[("hyper_connection.count", Value::U64(u64::MAX))]),
        |set| Qwen4Exp::load(set).map(drop),
        "overflows",
    );
}

// covers S17-R003
#[test]
fn absurd_qwen4exp_ple_offsets_are_errors() {
    // an offset + vocabulary size above `u64::MAX` used to overflow while the table bound was computed
    let offsets = Value::Array(vec![
        Value::U64(u64::MAX),
        Value::U64(100),
        Value::U64(200),
        Value::U64(300),
    ]);
    refused(
        "qwen4-ple-offsets",
        &common::tiny_qwen4_ple_with(5, &[("ple.head_offsets", offsets)]),
        |set| Qwen4Exp::load(set).map(drop),
        "overflows",
    );
    // the PLE convolution keeps `conv_kernel - 1` n-gram columns: kernel 1 underflowed the shift on the first token
    refused(
        "qwen4-ple-conv-1",
        &common::tiny_qwen4_ple_with(5, &[("ple.conv_kernel", Value::U32(1))]),
        |set| Qwen4Exp::load(set).map(drop),
        "at least 2",
    );
}

// covers S17-R003
#[test]
fn a_gemma4_file_with_no_layers_is_an_error() {
    // an empty per-layer array was indexed before validation
    refused(
        "gemma4-zero-layers",
        &common::tiny_gemma4_with(5, &[("block_count", Value::U32(0))]),
        |set| Gemma4::load(set).map(drop),
        "block_count",
    );
}

// covers S17-R003
#[test]
fn an_absurd_gemma4_fused_expert_width_is_an_error() {
    // `2 * expert_feed_forward_length` (the fused gate+up tensor) used to overflow before the shape check
    refused(
        "gemma4-fused-width",
        &common::tiny_gemma4_with(5, &[("expert_feed_forward_length", Value::U64(u64::MAX))]),
        |set| Gemma4::load(set).map(drop),
        "overflows",
    );
}

// covers S17-R003
#[test]
fn absurd_deepseek4_layer_counts_and_output_widths_are_errors() {
    // `block_count - nextn_predict_layers` used to underflow; a count above block_count is ignored like the other
    // architectures ignore a next-token-prediction count without its tensors, but it must not panic
    with_bytes(
        "ds4-nextn",
        &common::tiny_deepseek4_opts(
            5,
            &Deepseek4Opts {
                meta: vec![("nextn_predict_layers".into(), Value::U64(u64::MAX))],
                ..Deepseek4Opts::default()
            },
        ),
        |set| drop(Deepseek4::load(set)),
    );
    // `output_lora_rank * output_group_count` used to overflow in the bind
    refused(
        "ds4-lora",
        &common::tiny_deepseek4_opts(
            5,
            &Deepseek4Opts {
                meta: vec![("attention.output_lora_rank".into(), Value::U64(u64::MAX))],
                ..Deepseek4Opts::default()
            },
        ),
        |set| Deepseek4::load(set).map(drop),
        "overflows",
    );
    // the compressed position embeddings are `128 * key_length` wide (ratio 128, one pooled value)
    refused(
        "ds4-compressor",
        &common::tiny_deepseek4_opts(
            5,
            &Deepseek4Opts {
                meta: vec![
                    ("attention.key_length".into(), Value::U64(1 << 60)),
                    ("attention.value_length".into(), Value::U64(1 << 60)),
                ],
                ..Deepseek4Opts::default()
            },
        ),
        |set| Deepseek4::load(set).map(drop),
        "overflows",
    );
    // the indexer compressor is `8 * indexer.key_length` wide (ratio 4, two pooled values)
    refused(
        "ds4-indexer-compressor",
        &common::tiny_deepseek4_opts(
            5,
            &Deepseek4Opts {
                meta: vec![("attention.indexer.key_length".into(), Value::U64(1 << 61))],
                ..Deepseek4Opts::default()
            },
        ),
        |set| Deepseek4::load(set).map(drop),
        "overflows",
    );
}

// covers S17-R003
#[test]
fn absurd_deepseek41_engram_metadata_is_an_error() {
    // `(ngram_size - 1) * heads_per_ngram` (the hash-column count) used to overflow
    for (key, v) in [
        ("ple.heads_per_ngram", Value::U64(u64::MAX)),
        ("ple.ngram_size", Value::U64(u64::MAX)),
    ] {
        refused(
            "ds41-engram-cols",
            &common::tiny_deepseek41_opts(
                5,
                &Deepseek41Opts {
                    meta: vec![(key.into(), v)],
                    ..Deepseek41Opts::default()
                },
            ),
            |set| Deepseek41::load(set).map(drop),
            "overflows",
        );
    }
    // `output_lora_rank * output_group_count` used to overflow in the bind
    refused(
        "ds41-lora",
        &common::tiny_deepseek41_opts(
            5,
            &Deepseek41Opts {
                meta: vec![("attention.output_lora_rank".into(), Value::U64(u64::MAX))],
                ..Deepseek41Opts::default()
            },
        ),
        |set| Deepseek41::load(set).map(drop),
        "overflows",
    );
    // the Engram KV row is `columns * head_dim` wide
    refused(
        "ds41-engram-row",
        &common::tiny_deepseek41_opts(
            5,
            &Deepseek41Opts {
                meta: vec![(
                    "embedding_length_per_layer_input".into(),
                    Value::U64(1 << 62),
                )],
                ..Deepseek41Opts::default()
            },
        ),
        |set| Deepseek41::load(set).map(drop),
        "overflows",
    );
    // the Engram gate is `embedding_length * (hyper_connection.count + 1)` long
    refused(
        "ds41-engram-gate",
        &common::tiny_deepseek41_opts(
            5,
            &Deepseek41Opts {
                meta: vec![(
                    "embedding_length".into(),
                    Value::U64(4_000_000_000_000_000_000),
                )],
                ..Deepseek41Opts::default()
            },
        ),
        |set| Deepseek41::load(set).map(drop),
        "overflows",
    );
    // `offset + vocabulary size` used to overflow in the head-range check
    let mut offsets = vec![Value::U64(0); 8];
    offsets[0] = Value::U64(u64::MAX);
    refused(
        "ds41-engram-offsets",
        &common::tiny_deepseek41_opts(
            5,
            &Deepseek41Opts {
                meta: vec![("ple.head_offsets".into(), Value::Array(offsets))],
                ..Deepseek41Opts::default()
            },
        ),
        |set| Deepseek41::load(set).map(drop),
        "out of range",
    );
}

// covers S17-R003
#[test]
fn absurd_bailingmoe3_widths_are_errors() {
    // the derived shared-expert width `expert_feed_forward_length * expert_shared_count` used to overflow in the bind
    // (the fixture always carries the explicit width, so drop it to reach the fallback)
    refused(
        "bailing-shared",
        &common::tiny_bailingmoe3_drop(
            5,
            &[
                ("expert_shared_count", Value::U64(2)),
                ("expert_feed_forward_length", Value::U64(u64::MAX)),
            ],
            &["expert_shared_feed_forward_length"],
        ),
        |set| BailingMoe3::load(set).map(drop),
        "overflows",
    );
    // the KDA convolution window `3 * d_inner * conv_kernel` used to overflow (each factor passes validation alone)
    refused(
        "bailing-conv",
        &common::tiny_bailingmoe3_with(
            5,
            &[
                ("attention.head_count", Value::U64(1 << 16)),
                ("kda.head_dim", Value::U64(1 << 16)),
                ("ssm.conv_kernel", Value::U64(1 << 32)),
            ],
        ),
        |set| BailingMoe3::load(set).map(drop),
        "overflows",
    );
}

// covers S17-R003
#[test]
fn absurd_deepseek2_widths_are_errors() {
    // the shared expert is `expert_feed_forward_length * expert_shared_count` wide
    refused(
        "ds2-shared",
        &common::tiny_deepseek2_opts(
            5,
            &Deepseek2Opts {
                meta: vec![
                    ("expert_feed_forward_length".into(), Value::U64(u64::MAX)),
                    ("expert_shared_count".into(), Value::U64(2)),
                ],
                ..Deepseek2Opts::default()
            },
        ),
        |set| Deepseek2::load(set).map(drop),
        "overflows",
    );
    // the cached key row is `kv_lora_rank + rope.dimension_count`
    refused(
        "ds2-kv-row",
        &common::tiny_deepseek2_opts(
            5,
            &Deepseek2Opts {
                meta: vec![("attention.kv_lora_rank".into(), Value::U64(u64::MAX))],
                ..Deepseek2Opts::default()
            },
        ),
        |set| Deepseek2::load(set).map(drop),
        "overflows",
    );
    // the indexer query block is `indexer.head_count * indexer.key_length` wide (V3.2)
    refused(
        "ds32-indexer",
        &common::tiny_deepseek2_opts(
            5,
            &Deepseek2Opts {
                dsa: true,
                meta: vec![("attention.indexer.head_count".into(), Value::U64(u64::MAX))],
                ..Deepseek2Opts::default()
            },
        ),
        |set| Deepseek2::load(set).map(drop),
        "overflows",
    );
}

// covers S17-R003
#[test]
fn an_absurd_block_count_is_an_error() {
    // every loader preallocates its layer vector from `block_count`; a huge count used to abort the process in the
    // allocator instead of returning a typed error
    let n = || Value::U64(1 << 40);
    refused(
        "qwen35-layers",
        &common::tiny_model_with(5, &[("block_count", n())]),
        |set| Qwen35Moe::load(set).map(drop),
        "block_count",
    );
    refused(
        "qwen4-layers",
        &common::tiny_qwen4_with(5, &[("block_count", n())]),
        |set| Qwen4Exp::load(set).map(drop),
        "block_count",
    );
    refused(
        "ds2-layers",
        &common::tiny_deepseek2_opts(
            5,
            &Deepseek2Opts {
                meta: vec![("block_count".into(), n())],
                ..Deepseek2Opts::default()
            },
        ),
        |set| Deepseek2::load(set).map(drop),
        "block_count",
    );
    refused(
        "ds4-layers",
        &common::tiny_deepseek4_opts(
            5,
            &Deepseek4Opts {
                meta: vec![("block_count".into(), n())],
                ..Deepseek4Opts::default()
            },
        ),
        |set| Deepseek4::load(set).map(drop),
        "block_count",
    );
    refused(
        "ds41-layers",
        &common::tiny_deepseek41_opts(
            5,
            &Deepseek41Opts {
                meta: vec![("block_count".into(), n())],
                ..Deepseek41Opts::default()
            },
        ),
        |set| Deepseek41::load(set).map(drop),
        "block_count",
    );
    refused(
        "bailing-layers",
        &common::tiny_bailingmoe3_with(5, &[("block_count", n())]),
        |set| BailingMoe3::load(set).map(drop),
        "block_count",
    );
    refused(
        "qwen3moe-layers",
        &common::tiny_qwen3moe_opts(
            5,
            &MoeOpts {
                meta: vec![("block_count".into(), n())],
                ..MoeOpts::default()
            },
        ),
        |set| Qwen3Moe::load(set).map(drop),
        "block_count",
    );
    refused(
        "mixtral-layers",
        &common::tiny_mixtral_opts(
            5,
            &MoeOpts {
                meta: vec![("block_count".into(), n())],
                ..MoeOpts::default()
            },
        ),
        |set| Mixtral::load(set).map(drop),
        "block_count",
    );
    refused(
        "gptoss-layers",
        &common::tiny_gptoss_opts(
            5,
            &GptOssOpts {
                meta: vec![("block_count".into(), n())],
                ..GptOssOpts::default()
            },
        ),
        |set| GptOss::load(set).map(drop),
        "block_count",
    );
}

// covers S17-R003
#[test]
fn absurd_lfm2_widths_are_errors() {
    // `3 * embedding_length` (the short-conv input projection)
    refused(
        "lfm2-proj",
        &common::tiny_lfm2moe_with(5, &[("embedding_length", Value::U64(u64::MAX))]),
        |set| Lfm2Moe::load(set).map(drop),
        "overflows",
    );
    // `embedding_length * shortconv.l_cache` (the short-conv state)
    refused(
        "lfm2-window",
        &common::tiny_lfm2moe_with(5, &[("shortconv.l_cache", Value::U64(u64::MAX))]),
        |set| Lfm2Moe::load(set).map(drop),
        "overflows",
    );
}

// covers S17-R003
#[test]
fn a_zero_required_hyperparameter_is_a_named_error() {
    // The zero-field tables in `validate` (one per architecture): a 0 must be a typed `Hparam` that names the field,
    // never a division by zero, an empty allocation or a tensor-shape error further down.
    refused(
        "lfm2-block-count",
        &common::tiny_lfm2moe_with(5, &[("block_count", Value::U32(0))]),
        |set| Lfm2Moe::load(set).map(drop),
        "block_count is zero",
    );
    refused(
        "lfm2-embedding",
        &common::tiny_lfm2moe_with(5, &[("embedding_length", Value::U32(0))]),
        |set| Lfm2Moe::load(set).map(drop),
        "embedding_length is zero",
    );
    refused(
        "lfm2-heads",
        &common::tiny_lfm2moe_with(5, &[("attention.head_count", Value::U32(0))]),
        |set| Lfm2Moe::load(set).map(drop),
        "attention.head_count is zero",
    );
    refused(
        "lfm2-l-cache",
        &common::tiny_lfm2moe_with(5, &[("shortconv.l_cache", Value::U32(0))]),
        |set| Lfm2Moe::load(set).map(drop),
        "shortconv.l_cache is zero",
    );
    refused(
        "lfm2-l-cache-one",
        &common::tiny_lfm2moe_with(5, &[("shortconv.l_cache", Value::U32(1))]),
        |set| Lfm2Moe::load(set).map(drop),
        "at least 2",
    );
    refused(
        "lfm2-eps",
        &common::tiny_lfm2moe_with(5, &[("attention.layer_norm_rms_epsilon", Value::F32(0.0))]),
        |set| Lfm2Moe::load(set).map(drop),
        "positive and finite",
    );
    refused(
        "lfm2-experts-used",
        &common::tiny_lfm2moe_with(5, &[("expert_used_count", Value::U32(999))]),
        |set| Lfm2Moe::load(set).map(drop),
        "exceeds expert_count",
    );
    refused(
        "lfm2-dense-lead",
        &common::tiny_lfm2moe_with(5, &[("leading_dense_block_count", Value::U32(999))]),
        |set| Lfm2Moe::load(set).map(drop),
        "exceeds block_count",
    );

    refused(
        "nemotron-block-count",
        &common::tiny_nemotron_h_with(6, &[("block_count", Value::U32(0))]),
        |set| NemotronH::load(set).map(drop),
        "block_count is zero",
    );
    refused(
        "nemotron-embedding",
        &common::tiny_nemotron_h_with(6, &[("embedding_length", Value::U32(0))]),
        |set| NemotronH::load(set).map(drop),
        "embedding_length is zero",
    );
    refused(
        "nemotron-conv",
        &common::tiny_nemotron_h_with(6, &[("ssm.conv_kernel", Value::U32(1))]),
        |set| NemotronH::load(set).map(drop),
        "at least 2",
    );
    refused(
        "nemotron-experts-used",
        &common::tiny_nemotron_h_with(6, &[("expert_used_count", Value::U32(999))]),
        |set| NemotronH::load(set).map(drop),
        "exceeds expert_count",
    );

    refused(
        "granite-block-count",
        &common::tiny_granitehybrid_with(7, &[("block_count", Value::U32(0))]),
        |set| GraniteHybrid::load(set).map(drop),
        "block_count is zero",
    );
    refused(
        "granite-embedding",
        &common::tiny_granitehybrid_with(7, &[("embedding_length", Value::U32(0))]),
        |set| GraniteHybrid::load(set).map(drop),
        "embedding_length is zero",
    );
    refused(
        "granite-ff",
        &common::tiny_granitehybrid_with(7, &[("feed_forward_length", Value::U32(0))]),
        |set| GraniteHybrid::load(set).map(drop),
        "feed_forward_length is zero",
    );
    refused(
        "granite-experts-used",
        &common::tiny_granitehybrid_with(7, &[("expert_used_count", Value::U32(999))]),
        |set| GraniteHybrid::load(set).map(drop),
        "exceeds expert_count",
    );

    refused(
        "bailing-block-count",
        &common::tiny_bailingmoe3_with(8, &[("block_count", Value::U32(0))]),
        |set| BailingMoe3::load(set).map(drop),
        "block_count is zero",
    );
    refused(
        "bailing-embedding",
        &common::tiny_bailingmoe3_with(8, &[("embedding_length", Value::U32(0))]),
        |set| BailingMoe3::load(set).map(drop),
        "embedding_length is zero",
    );
    refused(
        "bailing-head-dim",
        &common::tiny_bailingmoe3_with(8, &[("kda.head_dim", Value::U32(0))]),
        |set| BailingMoe3::load(set).map(drop),
        "kda.head_dim is zero",
    );
    refused(
        "bailing-conv",
        &common::tiny_bailingmoe3_with(8, &[("ssm.conv_kernel", Value::U32(1))]),
        |set| BailingMoe3::load(set).map(drop),
        "at least 2",
    );
    refused(
        "bailing-experts-used",
        &common::tiny_bailingmoe3_with(8, &[("expert_used_count", Value::U32(999))]),
        |set| BailingMoe3::load(set).map(drop),
        "exceeds expert_count",
    );

    refused(
        "gemma4-block-count",
        &common::tiny_gemma4_with(9, &[("block_count", Value::U32(0))]),
        |set| Gemma4::load(set).map(drop),
        "block_count is zero",
    );
    refused(
        "gemma4-embedding",
        &common::tiny_gemma4_with(9, &[("embedding_length", Value::U32(0))]),
        |set| Gemma4::load(set).map(drop),
        "embedding_length is zero",
    );
    refused(
        "gemma4-key-length",
        &common::tiny_gemma4_with(9, &[("attention.key_length", Value::U32(0))]),
        |set| Gemma4::load(set).map(drop),
        // the value-length consistency check runs before validate and names both fields
        "attention.value_length",
    );
    refused(
        "gemma4-window",
        &common::tiny_gemma4_with(9, &[("attention.sliding_window", Value::U32(0))]),
        |set| Gemma4::load(set).map(drop),
        "attention.sliding_window is zero",
    );
    refused(
        "gemma4-rope",
        &common::tiny_gemma4_with(9, &[("rope.freq_base", Value::F32(0.0))]),
        |set| Gemma4::load(set).map(drop),
        "positive and finite",
    );
    refused(
        "gemma4-value-length",
        &common::tiny_gemma4_with(9, &[("attention.value_length", Value::U32(0))]),
        |set| Gemma4::load(set).map(drop),
        "attention.value_length",
    );
}

// covers S17-R003
#[test]
fn a_one_dimensional_token_table_is_an_error_not_a_panic() {
    // `token_embd.weight` with nd = 1 (a legal `[n_embd]` F32 tensor the reader accepts) used to be indexed at
    // `dims[1]` before `validate`; every other loader already used `dims.get(1)`
    for (tag, arch, (meta, mut ts)) in [
        (
            "qwen35moe",
            "qwen35moe",
            common::tiny_model_parts(11, false, None, &[], false),
        ),
        (
            "qwen4exp",
            "qwen4exp",
            common::tiny_qwen4_parts(12, &[], None),
        ),
    ] {
        let t = ts
            .iter_mut()
            .find(|t| t.name == "token_embd.weight")
            .expect("the token table");
        let n_embd = t.dims[0];
        t.dims = vec![n_embd];
        t.data.truncate(n_embd as usize * 4);
        let bytes = strata_gguf::writer::write_gguf(&meta, &ts, 32);
        let load: fn(&GgufSet) -> Result<(), strata_engine::model::ModelError> =
            if arch == "qwen35moe" {
                |set| Qwen35Moe::load(set).map(drop)
            } else {
                |set| Qwen4Exp::load(set).map(drop)
            };
        refused(tag, &bytes, load, "vocabulary size is zero");
    }
}
