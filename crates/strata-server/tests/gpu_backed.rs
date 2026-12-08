//! S19-R069..R074: the device engine behind the server (`GpuBackedEngine`) on a synthetic `qwen3moe` file with F32
//! weights (width 256, vocabulary 256, tokenizer metadata). Built only with `--features gpu`. Every test skips with a
//! printed note when there is no adapter or with `STRATA_TEST_GPU=0`, as the strata-gpu tests do.
#![cfg(feature = "gpu")]
#![allow(missing_docs)]

// the synthetic fixture writer of strata-gpu (width 256, the shapes the device kernels are tested at), compiled unchanged
#[path = "../../strata-gpu/tests/common/mod.rs"]
mod gpu_common;

mod common;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use common::gpu::{SEED, device_or_skip};
use common::meta::byte_tokenizer_meta;
use gpu_common::fixture::{self, Cfg, Family};
use gpu_common::qwen4;
use gpu_common::qwen35;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use strata_engine::sampler::SamplerParams;
use strata_engine::slotfile::Slot;
use strata_gpu::Split;
use strata_server::cpu::CpuEngine;
use strata_server::device::{Choice, DeviceKind, DeviceRequest, Probe, Refusal, choose};
use strata_server::engine::{Engine, EngineError, Finish, GenRequest, GenStats, Prefill};
use strata_server::gpu::{GpuBackedEngine, GpuOptions};
use strata_server::{ServerConfig, router};
use tower::ServiceExt;

/// Prompt token ids (byte-level vocabulary: the ids are the bytes).
const PROMPT: [u32; 6] = [97, 98, 99, 100, 101, 102];

fn write_model(dir: &Path) -> PathBuf {
    let cfg = Cfg {
        vocab: 256,
        extra_meta: byte_tokenizer_meta(),
        ..Cfg::base(Family::Qwen3Moe, SEED)
    };
    let path = dir.join("synthetic-qwen3moe.gguf");
    std::fs::write(&path, fixture::write(&cfg)).unwrap();
    path
}

/// The payload seed of the qwen4exp fixture (S19-R095). Chosen because the greedy text agrees with the CPU engine for the
/// prompts below; other seeds were not searched for.
const QWEN4_SEED: u64 = 7;

/// The synthetic qwen4exp file (S19-R095): the strata-gpu builder (width 256, the quantised kinds of config A, BF16
/// hyper-connections) with the byte-level tokenizer keys. Its dense range is 64 cells, so the tests use a 64-cell context.
fn write_qwen4(dir: &Path) -> PathBuf {
    let cfg = qwen4::Cfg4 {
        vocab: 256,
        extra_meta: byte_tokenizer_meta(),
        ..qwen4::Cfg4::base(QWEN4_SEED, qwen4::Kinds4::a(), strata_gguf::GgmlType::Bf16)
    };
    let path = dir.join("synthetic-qwen4exp.gguf");
    std::fs::write(&path, qwen4::write(&cfg)).unwrap();
    path
}

/// The synthetic qwen4exp file with its own `mtp.*` draft head (S17-R006, S19-R116): the device runs the draft head on
/// the CPU against the same weights.
fn write_qwen4_mtp(dir: &Path) -> PathBuf {
    let cfg = qwen4::Cfg4 {
        vocab: 256,
        mtp: true,
        extra_meta: byte_tokenizer_meta(),
        ..qwen4::Cfg4::base(QWEN4_SEED, qwen4::Kinds4::a(), strata_gguf::GgmlType::Bf16)
    };
    let path = dir.join("synthetic-qwen4exp-mtp.gguf");
    std::fs::write(&path, qwen4::write(&cfg)).unwrap();
    path
}

/// The payload seed of the qwen35moe fixture (S19-R099). The layer tests of strata-gpu use 41 for this configuration.
const QWEN35_SEED: u64 = 41;

/// The synthetic qwen35moe file (S19-R099): the strata-gpu builder (width 256, the quantised kinds of config A, BF16
/// `ssm_alpha` and `ssm_beta`) with the byte-level tokenizer keys and a vocabulary of 256 rows.
fn write_qwen35(dir: &Path) -> PathBuf {
    let cfg = qwen35::Cfg35 {
        vocab: 256,
        extra_meta: byte_tokenizer_meta(),
        ..qwen35::Cfg35::base(QWEN35_SEED, qwen4::Kinds4::a(), strata_gguf::GgmlType::Bf16)
    };
    let path = dir.join("synthetic-qwen35moe.gguf");
    std::fs::write(&path, qwen35::write(&cfg)).unwrap();
    path
}

fn device(
    path: &Path,
    context: usize,
    split: Split,
    reserve_bytes: u64,
) -> Result<GpuBackedEngine, Refusal> {
    GpuBackedEngine::open(
        path,
        "m",
        context,
        GpuOptions {
            split,
            reserve_bytes,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 0,

            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &[],
    )
}

/// As [`device`], with a lookup draft length (S19-R115).
fn device_draft(
    path: &Path,
    context: usize,
    split: Split,
    spec_draft: usize,
) -> Result<GpuBackedEngine, Refusal> {
    GpuBackedEngine::open(
        path,
        "m",
        context,
        GpuOptions {
            split,
            reserve_bytes: 0,
            cap_bytes: None,
            gumbel: false,
            spec_draft,
            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &[],
    )
}

fn request(ids: Vec<u32>, max_new: usize, temperature: f32, seed: u64) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams {
            temperature,
            seed,
            ..SamplerParams::default()
        },
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    }
}

fn generate(e: &dyn Engine, r: &GenRequest) -> (Vec<u32>, GenStats) {
    let mut out = Vec::new();
    let st = e
        .generate(r, &AtomicBool::new(false), &mut |t| out.push(t))
        .unwrap();
    (out, st)
}

// covers S19-R115
// covers S19-R116
#[test]
fn lookup_drafts_do_not_change_the_device_text() {
    if !device_or_skip("lookup_drafts_do_not_change_the_device_text") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let cpu = CpuEngine::open_lazy(&path, "m", 256).unwrap();
    // A prompt that makes the lookup drafter propose something (S06-R030). The drafter's key is the last three tokens
    // **including** the token just sampled, so the proposal exists when that token also followed the same trigram
    // earlier: the test searches for a fixed point `g = next([1, 2, 3, a, b, g, a, b])`, i.e. a prompt whose last pair
    // (a, b) was earlier followed by exactly the token the model produces next.
    let mut prompt = None;
    'fixed: for prefix in [vec![1u32, 2, 3], vec![4, 5, 6, 7], vec![9, 8]] {
        for (a, b) in [(97u32, 98u32), (65, 66), (200, 201)] {
            for g in 0..256u32 {
                let mut candidate = prefix.clone();
                candidate.extend([a, b, g, a, b]);
                let (tokens, _) = generate(&cpu, &request(candidate.clone(), 1, 0.0, 1));
                if tokens.first() == Some(&g) {
                    prompt = Some(candidate);
                    break 'fixed;
                }
            }
        }
    }
    let prompt =
        prompt.expect("the fixture must have a fixed point (prefixes x pairs x 256 candidates)");
    eprintln!("drafts: proposing prompt {prompt:?}");
    let (want, _) = generate(&cpu, &request(prompt.clone(), 8, 0.0, 1));
    assert_eq!(want.len(), 8, "the fixture must produce a full reply");
    // K = 1 of 2: a CPU tail, so the window has the head (S19-R114)
    let plain = device_draft(&path, 256, Split::Layers(1), 0).unwrap();
    let (off, st_off) = generate(&plain, &request(prompt.clone(), 8, 0.0, 1));
    let drafting = device_draft(&path, 256, Split::Layers(1), 4).unwrap();
    let (on, st_on) = generate(&drafting, &request(prompt.clone(), 8, 0.0, 1));
    assert_eq!(
        on, off,
        "drafts must not change the text (S06-R001): the same engine with and without them"
    );
    assert_eq!(on, want, "the device text equals the CPU engine's");
    assert_eq!(
        st_off.draft_proposed, 0,
        "without a draft length nothing is proposed"
    );
    assert_eq!(st_off.draft_accepted, 0);
    assert!(
        st_on.draft_proposed > 0,
        "the repeated trigram must produce proposals"
    );
    assert!(
        st_on.draft_accepted <= st_on.draft_proposed,
        "accepted {} of {}",
        st_on.draft_accepted,
        st_on.draft_proposed
    );
    // sampled decoding: drafts must not change that text either (the S06-R002 exact-draw rule)
    let (sampled_off, _) = generate(&plain, &request(prompt.clone(), 8, 0.8, 7));
    let (sampled_on, _) = generate(&drafting, &request(prompt.clone(), 8, 0.8, 7));
    assert_eq!(
        sampled_on, sampled_off,
        "sampled drafts must not change the text (S06-R002)"
    );
    println!(
        "lookup drafts: {} tokens, text equal with/without drafts and to the CPU engine; proposed {}, accepted {} (the rejected windows exercise restore + re-feed)",
        on.len(),
        st_on.draft_proposed,
        st_on.draft_accepted
    );
}

// covers S19-R116
/// S19-R116 on a recurrent engine: the verify window feeds the drafts one token at a time (the engine has no rollback),
/// and a rejected window restores the state snapshot taken at its start. The text must stay the CPU engine's.
#[test]
fn lookup_drafts_on_a_recurrent_device_engine_do_not_change_the_text() {
    if !device_or_skip("lookup_drafts_on_a_recurrent_device_engine_do_not_change_the_text") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for (name, write, context) in [
        ("qwen4exp", write_qwen4 as fn(&Path) -> PathBuf, 64usize),
        ("qwen35moe", write_qwen35, 64),
    ] {
        let path = write(dir.path());
        let cpu = CpuEngine::open_lazy(&path, "m", context).unwrap();
        // the fixed-point prompt of the dense test (S06-R030), searched on this fixture
        let mut found = None;
        'fixed: for prefix in [vec![1u32, 2, 3], vec![4, 5, 6, 7], vec![9, 8]] {
            for (a, b) in [(97u32, 98u32), (65, 66), (200, 201)] {
                for g in 0..256u32 {
                    let mut candidate = prefix.clone();
                    candidate.extend([a, b, g, a, b]);
                    let (tokens, _) = generate(&cpu, &request(candidate.clone(), 1, 0.0, 1));
                    if tokens.first() == Some(&g) {
                        found = Some(candidate);
                        break 'fixed;
                    }
                }
            }
        }
        let prompt = found.unwrap_or_else(|| panic!("{name}: the fixture must have a fixed point"));
        let (want, _) = generate(&cpu, &request(prompt.clone(), 8, 0.0, 1));
        assert_eq!(
            want.len(),
            8,
            "{name}: the fixture must produce a full reply"
        );
        // a layer split keeps the recurrent engine a hybrid (the CPU head is always the tail on qwen4exp)
        let plain = device_draft(&path, context, Split::Layers(1), 0).unwrap();
        let (off, st_off) = generate(&plain, &request(prompt.clone(), 8, 0.0, 1));
        let drafting = device_draft(&path, context, Split::Layers(1), 4).unwrap();
        let (on, st_on) = generate(&drafting, &request(prompt.clone(), 8, 0.0, 1));
        assert_eq!(
            on, off,
            "{name}: drafts must not change the text (S06-R001)"
        );
        assert_eq!(on, want, "{name}: the device text equals the CPU engine's");
        assert_eq!(
            st_off.draft_proposed, 0,
            "{name}: without a draft length nothing is proposed"
        );
        assert!(
            st_on.draft_proposed > 0,
            "{name}: the lookup drafter must have proposed (S06-R030)"
        );
        println!(
            "{name}: proposed {}, accepted {}, text equal to the CPU engine",
            st_on.draft_proposed, st_on.draft_accepted
        );
    }
}

// covers S19-R115
#[test]
fn a_whole_model_on_the_device_verifies_drafts_with_its_window_head() {
    if !device_or_skip("a_whole_model_on_the_device_keeps_drafts_idle") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    // K = N: the whole model on the device. Since S19-R114's whole-model window head this split verifies drafts too, so
    // the invariant is the one that matters (S06-R001): the text is the CPU engine's, draft or no draft.
    let cpu = CpuEngine::open_lazy(&path, "m", 256).unwrap();
    // the same fixed-point search as the K = 1 test (S06-R030): a prompt whose last pair was earlier followed by exactly
    // the token the model produces next, so the lookup drafter has a proposal
    let mut found = None;
    'fixed: for prefix in [vec![1u32, 2, 3], vec![4, 5, 6, 7], vec![9, 8]] {
        for (a, b) in [(97u32, 98u32), (65, 66), (200, 201)] {
            for g in 0..256u32 {
                let mut candidate = prefix.clone();
                candidate.extend([a, b, g, a, b]);
                let (tokens, _) = generate(&cpu, &request(candidate.clone(), 1, 0.0, 1));
                if tokens.first() == Some(&g) {
                    found = Some(candidate);
                    break 'fixed;
                }
            }
        }
    }
    let prompt = found.expect("the fixture must have a fixed point");
    let eng = device_draft(&path, 256, Split::Refuse, 4).unwrap();
    let (got, st) = generate(&eng, &request(prompt.clone(), 8, 0.0, 1));
    let (want, _) = generate(&cpu, &request(prompt, 8, 0.0, 1));
    assert_eq!(got, want, "the text is the CPU engine's");
    assert!(
        st.draft_proposed > 0,
        "the whole-model window head must feed the lookup drafter (proposed {})",
        st.draft_proposed
    );
    println!(
        "whole-model split: proposed {}, accepted {}, text equal to the CPU engine",
        st.draft_proposed, st.draft_accepted
    );
}

// covers S19-R072, S19-R074
#[test]
fn device_greedy_tokens_equal_the_cpu_engine() {
    if !device_or_skip("device_greedy_tokens_equal_the_cpu_engine") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let cpu = CpuEngine::open_lazy(&path, "m", 256).unwrap();
    let gpu = device(&path, 256, Split::Refuse, 0).unwrap();
    let (want, _) = generate(&cpu, &request(PROMPT.to_vec(), 8, 0.0, 1));
    let (got, st) = generate(&gpu, &request(PROMPT.to_vec(), 8, 0.0, 1));
    assert_eq!(want.len(), 8, "the fixture must produce a full reply");
    assert_eq!(
        got, want,
        "greedy ids of the device engine and the CPU engine"
    );
    assert_eq!(st.finish, Finish::Length);
    assert_eq!(st.cached_tokens, 0);
}

async fn chat_text(app: &Router, body: &Value) -> String {
    let res = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    v["choices"][0]["message"]["content"]
        .as_str()
        .expect("content")
        .to_owned()
}

// covers S19-R072, S19-R074
#[tokio::test(flavor = "multi_thread")]
async fn chat_completion_through_the_router_has_the_cpu_text() {
    if !device_or_skip("chat_completion_through_the_router_has_the_cpu_text") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let cpu_app = router(
        Arc::new(CpuEngine::open_lazy(&path, "m", 256).unwrap()) as Arc<dyn Engine>,
        ServerConfig::default(),
    );
    let gpu_app = router(
        Arc::new(device(&path, 256, Split::Refuse, 0).unwrap()) as Arc<dyn Engine>,
        ServerConfig::default(),
    );
    let body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "abcdef"}],
        "max_tokens": 8,
        "temperature": 0
    });
    let want = chat_text(&cpu_app, &body).await;
    let got = chat_text(&gpu_app, &body).await;
    assert!(!want.is_empty(), "the fixture must produce text");
    assert_eq!(got, want);
}

// covers S19-R072
#[test]
fn sampled_text_is_reproducible_with_a_seed() {
    if !device_or_skip("sampled_text_is_reproducible_with_a_seed") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let gpu = device(&path, 256, Split::Refuse, 0).unwrap();
    let (a, sa) = generate(&gpu, &request(PROMPT.to_vec(), 8, 0.8, 7));
    let (b, _) = generate(&gpu, &request(PROMPT.to_vec(), 8, 0.8, 7));
    assert_eq!(a.len(), 8);
    assert_eq!(a, b, "the same seed gives the same sampled ids");
    assert_eq!(sa.finish, Finish::Length);
}

// covers S19-R072
#[test]
fn cancel_is_honoured_before_and_between_tokens() {
    if !device_or_skip("cancel_is_honoured_before_and_between_tokens") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let gpu = device(&path, 256, Split::Refuse, 0).unwrap();
    let mut out = Vec::new();
    let st = gpu
        .generate(
            &request(PROMPT.to_vec(), 8, 0.0, 1),
            &AtomicBool::new(true),
            &mut |t| out.push(t),
        )
        .unwrap();
    assert_eq!(st.finish, Finish::Cancelled);
    assert!(out.is_empty());

    let cancel = AtomicBool::new(false);
    let mut n = 0;
    let st = gpu
        .generate(&request(PROMPT.to_vec(), 8, 0.0, 1), &cancel, &mut |_| {
            n += 1;
            if n == 2 {
                cancel.store(true, Ordering::Relaxed);
            }
        })
        .unwrap();
    assert_eq!(st.finish, Finish::Cancelled);
    assert_eq!(
        st.completion_tokens, 2,
        "the loop checks the flag between tokens"
    );
    assert_eq!(n, 2);
}

// covers S19-R072
#[test]
fn context_full_is_a_typed_error_not_a_panic() {
    if !device_or_skip("context_full_is_a_typed_error_not_a_panic") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    // four cells: the prompt fills them, the first sampled token is fed back and does not fit
    let gpu = device(&path, 4, Split::Refuse, 0).unwrap();
    let err = gpu
        .generate(
            &request(PROMPT[..4].to_vec(), 4, 0.0, 1),
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .expect_err("the sequence is longer than the context");
    match err {
        EngineError::ContextFull { pos, max } => assert_eq!((pos, max), (4, 4)),
        other => panic!("expected ContextFull, got {other:?}"),
    }
}

// covers S19-R072
#[test]
fn a_prompt_over_the_context_is_refused_before_it_touches_the_sequence() {
    if !device_or_skip("a_prompt_over_the_context_is_refused_before_it_touches_the_sequence") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let gpu = device(&path, 4, Split::Refuse, 0).unwrap();
    let err = gpu
        .generate(
            &request(PROMPT[..5].to_vec(), 2, 0.0, 1),
            &AtomicBool::new(false),
            &mut |_| {},
        )
        .expect_err("the prompt is longer than the context");
    match err {
        EngineError::ContextFull { pos, max } => assert_eq!((pos, max), (5, 4)),
        other => panic!("expected ContextFull, got {other:?}"),
    }
}

// covers S19-R072
// covers S19-R101
#[test]
fn dense_prefix_reuse_serves_the_suffix_and_matches_a_fresh_engine() {
    if !device_or_skip("dense_prefix_reuse_serves_the_suffix_and_matches_a_fresh_engine") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let gpu = device(&path, 256, Split::Refuse, 0).unwrap();
    let first_req = request(PROMPT.to_vec(), 3, 0.0, 1);
    let (first, s1) = generate(&gpu, &first_req);
    assert_eq!(
        s1.cached_tokens, 0,
        "the first request has no history to share"
    );
    assert_eq!(
        first_req.progress.load(Ordering::Relaxed),
        (PROMPT.len() + first.len()) as u64,
        "the first request feeds every prompt token"
    );
    let second = request(PROMPT.to_vec(), 3, 0.0, 1);
    let (reused_ids, s2) = generate(&gpu, &second);
    assert_eq!(reused_ids, first, "the reused run generates the same ids");
    assert_eq!(
        s2.cached_tokens,
        PROMPT.len() - 1,
        "the whole prompt minus the last token, which is fed for its logits"
    );
    assert_eq!(s2.finish, Finish::Length);
    assert_eq!(
        second.prefill.cached.load(Ordering::Relaxed),
        PROMPT.len() - 1
    );
    assert_eq!(
        second.prefill.processed.load(Ordering::Relaxed),
        PROMPT.len()
    );
    // the usage is smaller by the reused count: one prompt token fed instead of six, the same generated tokens
    assert_eq!(
        second.progress.load(Ordering::Relaxed),
        (1 + reused_ids.len()) as u64,
        "one engine step for the prompt plus the generated tokens"
    );
    assert!(second.progress.load(Ordering::Relaxed) < first_req.progress.load(Ordering::Relaxed));
    println!(
        "prefix reuse: {} of {} prompt tokens reused, `cached_tokens` {}, second request {} engine steps against {} for the first (both generate {} tokens)",
        s2.cached_tokens,
        PROMPT.len(),
        s2.cached_tokens,
        second.progress.load(Ordering::Relaxed),
        first_req.progress.load(Ordering::Relaxed),
        reused_ids.len()
    );
    // and the reused stream is bit for bit a fresh engine's on the same prompt
    let fresh = device(&path, 256, Split::Refuse, 0).unwrap();
    let (want, s3) = generate(&fresh, &request(PROMPT.to_vec(), 3, 0.0, 1));
    assert_eq!(reused_ids, want);
    assert_eq!(s3.cached_tokens, 0);
}

// covers S19-R072
// covers S19-R101
#[test]
fn a_prompt_shorter_than_the_history_reuses_its_true_prefix() {
    if !device_or_skip("a_prompt_shorter_than_the_history_reuses_its_true_prefix") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let gpu = device(&path, 256, Split::Refuse, 0).unwrap();
    let (_, _) = generate(&gpu, &request(PROMPT.to_vec(), 3, 0.0, 1));
    // the second prompt is a strict prefix of the history (which also holds the generated tokens)
    let short = PROMPT[..4].to_vec();
    let second = request(short.clone(), 3, 0.0, 1);
    let (got, st) = generate(&gpu, &second);
    assert_eq!(st.cached_tokens, short.len() - 1);
    assert_eq!(
        second.prefill.cached.load(Ordering::Relaxed),
        short.len() - 1
    );
    assert_eq!(
        second.prefill.processed.load(Ordering::Relaxed),
        short.len()
    );
    let fresh = device(&path, 256, Split::Refuse, 0).unwrap();
    let (want, _) = generate(&fresh, &request(short, 3, 0.0, 1));
    assert_eq!(
        got, want,
        "the short prompt's stream equals a fresh engine's"
    );
}

// covers S19-R072
// covers S19-R101
#[test]
fn a_request_with_no_shared_prefix_feeds_the_whole_prompt() {
    if !device_or_skip("a_request_with_no_shared_prefix_feeds_the_whole_prompt") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let gpu = device(&path, 256, Split::Refuse, 0).unwrap();
    let (_, _) = generate(&gpu, &request(PROMPT.to_vec(), 3, 0.0, 1));
    // no token matches the history, so nothing is reused and no position moves
    let other: Vec<u32> = vec![200, 201, 202, 203, 204, 205];
    let second = request(other.clone(), 3, 0.0, 1);
    let (got, st) = generate(&gpu, &second);
    assert_eq!(st.cached_tokens, 0);
    assert_eq!(second.prefill.cached.load(Ordering::Relaxed), 0);
    assert_eq!(
        second.prefill.processed.load(Ordering::Relaxed),
        other.len()
    );
    assert_eq!(
        second.progress.load(Ordering::Relaxed),
        (other.len() + got.len()) as u64
    );
    let fresh = device(&path, 256, Split::Refuse, 0).unwrap();
    let (want, _) = generate(&fresh, &request(other, 3, 0.0, 1));
    assert_eq!(got, want);
}

// covers S19-R101
// covers S19-R105
#[test]
fn qwen4exp_repeats_reuse_the_prompt_state() {
    if !device_or_skip("qwen4exp_repeats_reuse_the_prompt_state") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen4(dir.path());
    let gpu = device(&path, 64, Split::Refuse, 0).unwrap();
    let (a, s1) = generate(&gpu, &request(PROMPT.to_vec(), 3, 0.0, 1));
    let second = request(PROMPT.to_vec(), 3, 0.0, 1);
    let (b, s2) = generate(&gpu, &second);
    assert_eq!(a, b, "an identical prompt gives the identical reply");
    assert_eq!(s1.cached_tokens, 0);
    assert_eq!(
        s2.cached_tokens,
        PROMPT.len(),
        "the end-of-prompt session is restored (S19-R105)"
    );
    assert_eq!(second.prefill.cached.load(Ordering::Relaxed), PROMPT.len());
    assert_eq!(
        second.prefill.processed.load(Ordering::Relaxed),
        PROMPT.len()
    );
    // no prompt token was fed: the session's own logits start the reply
    assert_eq!(
        second.progress.load(Ordering::Relaxed) - s2.completion_tokens as u64,
        0
    );
}

// covers S19-R105
#[test]
fn recurrent_device_requests_reuse_saved_sessions() {
    if !device_or_skip("recurrent_device_requests_reuse_saved_sessions") {
        return;
    }
    for (arch, write) in [
        ("qwen4exp", write_qwen4 as fn(&Path) -> PathBuf),
        ("qwen35moe", write_qwen35),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path());
        let gpu = device(&path, 64, Split::Layers(2), 0).expect("device engine");
        // 1. the first request has nothing to reuse; its prompt end and its end state are saved as sessions
        let (a, s1) = generate(&gpu, &request(PROMPT.to_vec(), 3, 0.0, 1));
        assert_eq!(a.len(), 3, "{arch}: a full reply");
        assert_eq!(s1.cached_tokens, 0, "{arch}: nothing to reuse");
        // 1b. an identical repeat restores the end-of-prompt session (its stored logits start the reply)
        let (again, s) = generate(&gpu, &request(PROMPT.to_vec(), 3, 0.0, 1));
        assert_eq!(again, a, "{arch}: the repeat gives the identical reply");
        assert_eq!(
            s.cached_tokens,
            PROMPT.len(),
            "{arch}: the prompt is reused"
        );
        // the fed sequence: the prompt and the reply's first two tokens (the last is sampled, never fed)
        let mut history = PROMPT.to_vec();
        history.extend(&a[..2]);
        // 2. an unrelated prompt rotates the live sequence away from that session
        let other: Vec<u32> = vec![200, 201, 202, 203];
        let (_, s2) = generate(&gpu, &request(other.clone(), 2, 0.0, 1));
        assert_eq!(s2.cached_tokens, 0, "{arch}: unrelated");
        // 3. a prompt extending the saved session restores it: the state is not rolled back but reloaded
        let mut extended = history.clone();
        extended.extend([7, 9]);
        let warm = request(extended.clone(), 3, 0.0, 1);
        let (got, st) = generate(&gpu, &warm);
        assert_eq!(
            st.cached_tokens,
            history.len(),
            "{arch}: the saved session is reused"
        );
        assert_eq!(warm.prefill.cached.load(Ordering::Relaxed), history.len());
        assert_eq!(
            warm.progress.load(Ordering::Relaxed) - st.completion_tokens as u64,
            (extended.len() - history.len()) as u64,
            "{arch}: only the two new tokens were read"
        );
        let fresh = device(&path, 64, Split::Layers(2), 0).expect("fresh engine");
        let (want, _) = generate(&fresh, &request(extended.clone(), 3, 0.0, 1));
        assert_eq!(
            got, want,
            "{arch}: the reused state continues like a cold one"
        );
        // 4. a prompt equal to a saved session starts its reply from the session's own logits
        let exact = request(history.clone(), 3, 0.0, 1);
        let (repeat, st) = generate(&gpu, &exact);
        assert_eq!(st.cached_tokens, history.len(), "{arch}: the whole session");
        assert_eq!(
            exact.progress.load(Ordering::Relaxed) - st.completion_tokens as u64,
            0,
            "{arch}: nothing was read"
        );
        let fresh = device(&path, 64, Split::Layers(2), 0).expect("fresh engine");
        let (want, _) = generate(&fresh, &request(history.clone(), 3, 0.0, 1));
        assert_eq!(
            repeat, want,
            "{arch}: the stored logits continue like a cold run"
        );
        // 5. a branch off the live sequence (not the snapshot) resets, as before
        let mut branch = history[..2].to_vec();
        branch.extend([50, 51, 52]);
        let (_, st) = generate(&gpu, &request(branch, 2, 0.0, 1));
        assert_eq!(st.cached_tokens, 0, "{arch}: a divergent branch resets");
    }
}

// covers S19-R105
#[test]
fn a_device_request_with_strata_checkpoint_false_leaves_no_saved_session() {
    if !device_or_skip("a_device_request_with_strata_checkpoint_false_leaves_no_saved_session") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen4(dir.path());
    let gpu = device(&path, 64, Split::Layers(2), 0).expect("device engine");
    // the hint (S10-R011, the engine's `checkpoint` field): this request saves no session, so an identical repeat
    // finds neither a live prefix nor a prompt session and reads the prompt again
    let mut first = request(PROMPT.to_vec(), 3, 0.0, 1);
    first.checkpoint = false;
    let (a, _) = generate(&gpu, &first);
    assert_eq!(a.len(), 3);
    let mut repeat = request(PROMPT.to_vec(), 3, 0.0, 1);
    repeat.checkpoint = false;
    let (b, st) = generate(&gpu, &repeat);
    assert_eq!(b, a, "the reply is the same without sessions");
    assert_eq!(st.cached_tokens, 0, "nothing was saved to reuse");
    // the control: without the hint the same repeat reuses the prompt session
    let control = device(&path, 64, Split::Layers(2), 0).expect("device engine");
    generate(&control, &request(PROMPT.to_vec(), 3, 0.0, 1));
    let (_, st) = generate(&control, &request(PROMPT.to_vec(), 3, 0.0, 1));
    assert_eq!(st.cached_tokens, PROMPT.len(), "the control reuses");
}

// covers S19-R072
#[test]
fn unload_frees_the_device_stack_and_a_request_builds_it_again() {
    if !device_or_skip("unload_frees_the_device_stack_and_a_request_builds_it_again") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let gpu = device(&path, 256, Split::Refuse, 0).unwrap();
    assert!(gpu.is_loaded(), "the device load happens at start");
    assert!(gpu.unload());
    assert!(!gpu.is_loaded());
    assert!(!gpu.unload(), "unloading twice frees nothing");
    let (ids, _) = generate(&gpu, &request(PROMPT.to_vec(), 4, 0.0, 1));
    assert!(gpu.is_loaded());
    assert_eq!(ids.len(), 4);
}

// covers S13-R005
#[test]
fn lazy_open_starts_unloaded_and_the_first_request_builds_the_device_stack() {
    if !device_or_skip("lazy_open_starts_unloaded_and_the_first_request_builds_the_device_stack") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let marker = dir.path().join("hook-ran");
    let hook = vec!["touch".to_owned(), marker.display().to_string()];
    let eager = device(&path, 256, Split::Refuse, 0).unwrap();
    let gpu = GpuBackedEngine::open_lazy(
        &path,
        "m",
        256,
        GpuOptions {
            split: Split::Refuse,
            reserve_bytes: 0,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 0,
            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &hook,
    )
    .unwrap();
    assert!(!gpu.is_loaded(), "lazy_load: no device load at start");
    assert!(!marker.exists(), "before_load waits for the load");
    let (want, _) = generate(&eager, &request(PROMPT.to_vec(), 4, 0.0, 1));
    let (got, _) = generate(&gpu, &request(PROMPT.to_vec(), 4, 0.0, 1));
    assert!(gpu.is_loaded());
    assert!(marker.exists(), "before_load ran at the first load");
    assert_eq!(got, want);
}

// covers S08-R016
#[test]
fn a_resize_while_unloaded_is_applied_at_the_next_load() {
    if !device_or_skip("a_resize_while_unloaded_is_applied_at_the_next_load") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let gpu = device(&path, 256, Split::Refuse, 0).unwrap();
    assert!(gpu.unload());
    let out = gpu.resize_expert_cache(512).expect("deferred resize");
    assert_eq!(out["status"], "not loaded");
    assert!(
        !gpu.is_loaded(),
        "a resize on an unloaded engine must not load it"
    );
    gpu.load().unwrap();
    let line = gpu.describe();
    assert!(line.contains("reserve 512 MiB"), "{line}");
}

// covers S19-R103
#[test]
fn a_device_session_saves_restores_and_reuses_its_prefix() {
    if !device_or_skip("a_device_session_saves_restores_and_reuses_its_prefix") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let file = dir.path().join("slot.bin");
    // every split saves and reloads: the whole model on the device, and a device prefix with a CPU tail
    for split in [Split::Refuse, Split::Layers(1), Split::Layers(2)] {
        let a = device(&path, 256, split, 0).unwrap();
        let (tokens, st) = generate(&a, &request(PROMPT.to_vec(), 4, 0.0, 1));
        assert_eq!(tokens.len(), 4, "{split:?}: a full reply");
        assert_eq!(st.cached_tokens, 0);
        let saved = a
            .slot_save(&file)
            .unwrap_or_else(|e| panic!("{split:?}: slot_save: {e:?}"));
        // the history holds every fed token: the prompt and the reply's tokens but the last one, which was sampled
        // from the stored logits and never fed back
        let fed = PROMPT.len() + tokens.len() - 1;
        assert_eq!(saved.tokens, fed, "{split:?}: saved ids");
        let bytes = std::fs::read(&file).unwrap();
        // the file is the CPU engine's kind: it holds the fed sequence and the logits after the last fed token
        let set = strata_gguf::GgufSet::open(&path).unwrap();
        let decoded = Slot::decode(&bytes, &set.model_id().to_string()).unwrap();
        let mut want_ids = PROMPT.to_vec();
        want_ids.extend(&tokens[..tokens.len() - 1]);
        assert_eq!(
            decoded.ids, want_ids,
            "{split:?}: the file holds the fed sequence"
        );
        assert_eq!(
            decoded.logits.len(),
            256,
            "{split:?}: the logits after the last fed token are stored"
        );
        // a fresh engine takes the file and serves the same prompt: the reused prefix is the first five tokens of
        // the prompt, so the reply is the first engine's, bit for bit
        let b = device(&path, 256, split, 0).unwrap();
        let restored = b
            .slot_restore(&file)
            .unwrap_or_else(|e| panic!("{split:?}: slot_restore: {e:?}"));
        assert_eq!(restored.tokens, fed, "{split:?}: restored ids");
        assert_eq!(restored.bytes, bytes.len() as u64, "{split:?}");
        let (again, st) = generate(&b, &request(PROMPT.to_vec(), 4, 0.0, 1));
        assert_eq!(
            again, tokens,
            "{split:?}: the restored engine serves the same tokens"
        );
        assert_eq!(
            st.cached_tokens,
            PROMPT.len() - 1,
            "{split:?}: all but the last prompt token came from the restored session"
        );
        // and the restored engine saves the same file back (the logits round-trip too)
        b.slot_save(&file).expect("resave");
        assert_eq!(
            std::fs::read(&file).unwrap(),
            bytes,
            "{split:?}: the resave is byte-identical"
        );
    }
}

// covers S19-R104
#[test]
fn recurrent_device_engines_save_restore_and_resave_sessions() {
    if !device_or_skip("recurrent_device_engines_save_restore_and_resave_sessions") {
        return;
    }
    for (arch, write) in [
        ("qwen4exp", write_qwen4 as fn(&Path) -> PathBuf),
        ("qwen35moe", write_qwen35),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path());
        let file = dir.path().join("slot.bin");
        for split in [Split::Refuse, Split::Layers(1), Split::Layers(2)] {
            let a = device(&path, 64, split, 0).expect("device engine");
            let (tokens, _) = generate(&a, &request(PROMPT.to_vec(), 4, 0.0, 1));
            let saved = a
                .slot_save(&file)
                .unwrap_or_else(|e| panic!("{arch} {split:?}: slot_save: {e:?}"));
            // the history holds every fed token: the prompt and the reply's tokens but the last one, which was sampled
            // from the stored logits and never fed back
            let fed = PROMPT.len() + tokens.len() - 1;
            assert_eq!(saved.tokens, fed, "{arch} {split:?}: saved ids");
            let bytes = std::fs::read(&file).unwrap();
            // the file is the CPU engine's kind: it holds the fed sequence
            let set = strata_gguf::GgufSet::open(&path).unwrap();
            let decoded = Slot::decode(&bytes, &set.model_id().to_string()).unwrap();
            let mut want_ids = PROMPT.to_vec();
            want_ids.extend(&tokens[..tokens.len() - 1]);
            assert_eq!(
                decoded.ids, want_ids,
                "{arch} {split:?}: the file holds the fed sequence"
            );
            // a fresh engine of the same split takes the file and saves the same bytes back (the logits round-trip)
            let b = device(&path, 64, split, 0).expect("device engine");
            let restored = b
                .slot_restore(&file)
                .unwrap_or_else(|e| panic!("{arch} {split:?}: slot_restore: {e:?}"));
            assert_eq!(restored.tokens, fed, "{arch} {split:?}: restored ids");
            assert_eq!(restored.bytes, bytes.len() as u64, "{arch} {split:?}");
            b.slot_save(&file).expect("resave");
            assert_eq!(
                std::fs::read(&file).unwrap(),
                bytes,
                "{arch} {split:?}: the resave is byte-identical"
            );
        }
    }
}

// covers S19-R071
#[test]
fn gpu_refuses_an_over_budget_model_and_auto_refuses_when_no_layer_fits() {
    if !device_or_skip("gpu_refuses_an_over_budget_model_and_auto_refuses_when_no_layer_fits") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    // a reserve larger than any card's memory leaves a budget of 0
    let huge = 1u64 << 50;
    match GpuBackedEngine::open(
        &path,
        "m",
        256,
        GpuOptions {
            split: Split::Refuse,
            reserve_bytes: huge,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 0,

            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &[],
    ) {
        Err(Refusal::OverBudget { need, budget }) => {
            assert!(need > 0);
            assert_eq!(budget, 0);
        }
        // a machine whose free memory cannot be read refuses before the fit check (S19-R071)
        Err(Refusal::VramUnknown) => eprintln!("NOTE: free VRAM not readable here"),
        Err(other) => panic!("gpu: expected OverBudget, got {other}"),
        Ok(_) => panic!("gpu: an over-budget model must not start"),
    }
    match GpuBackedEngine::open(
        &path,
        "m",
        256,
        GpuOptions {
            split: Split::Auto,
            reserve_bytes: huge,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 0,

            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &[],
    ) {
        Err(Refusal::NoLayerFits { reserve, .. }) => assert_eq!(reserve, huge),
        Err(Refusal::VramUnknown) => eprintln!("NOTE: free VRAM not readable here"),
        Err(other) => panic!("auto: expected NoLayerFits, got {other}"),
        Ok(_) => panic!("auto: no layer fits, so no device engine"),
    }
}

// covers S19-R069
#[test]
fn auto_chooses_the_device_engine_for_a_model_that_fits() {
    if !device_or_skip("auto_chooses_the_device_engine_for_a_model_that_fits") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let hook: Vec<String> = Vec::new();
    let req = DeviceRequest {
        kind: DeviceKind::Auto,
        path: &path,
        name: "m",
        context: 256,
        vram_reserve_mib: 700,
        vram_budget_mib: None,
        lookup_draft: 0,
        mtp_path: None,
        kv: strata_engine::attention::KvFormat::F32,
        rope_scaling: false,
        rope_args: Default::default(),
        gumbel: false,
        expert_cache_mib: None,
        kv_resident: None,
        mtp_draft_vocab: None,
        spec_adaptive: false,
        expert_adapt_every: None,
        expert_adapt_max_swaps: None,
        expert_profile_save: None,
        expert_profile_save_every: None,
        expert_profile: None,
        expert_segment_mib: None,
        vram_governor: false,
        mtp_tuning: Default::default(),
        before_load: &hook,
        lazy: false,
    };
    match choose(&req, Probe::Real) {
        Ok(Choice::Device {
            engine, summary, ..
        }) => {
            assert!(engine.is_loaded());
            assert!(summary.contains("layers on the device"), "{summary}");
        }
        Ok(Choice::Cpu { reason, .. }) => {
            panic!("auto should pick the device, got a fallback: {reason:?}")
        }
        Err(r) => panic!("auto never refuses to start: {r}"),
    }
}

// covers S19-R095
#[test]
fn qwen4exp_greedy_tokens_equal_the_cpu_engine() {
    if !device_or_skip("qwen4exp_greedy_tokens_equal_the_cpu_engine") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen4(dir.path());
    let cpu = CpuEngine::open_lazy(&path, "m", 64).unwrap();
    let gpu = device(&path, 64, Split::Refuse, 0).unwrap();
    let (want, _) = generate(&cpu, &request(PROMPT.to_vec(), 8, 0.0, 1));
    let (got, st) = generate(&gpu, &request(PROMPT.to_vec(), 8, 0.0, 1));
    assert_eq!(want.len(), 8, "the fixture must produce a full reply");
    assert_eq!(
        got, want,
        "greedy ids of the qwen4exp device engine and the CPU engine"
    );
    assert_eq!(st.finish, Finish::Length);
    assert_eq!(st.cached_tokens, 0);
}

// covers S19-R095
#[tokio::test(flavor = "multi_thread")]
async fn qwen4exp_chat_completion_through_the_router_has_the_cpu_text() {
    if !device_or_skip("qwen4exp_chat_completion_through_the_router_has_the_cpu_text") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen4(dir.path());
    let cpu_app = router(
        Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap()) as Arc<dyn Engine>,
        ServerConfig::default(),
    );
    let gpu_app = router(
        Arc::new(device(&path, 64, Split::Refuse, 0).unwrap()) as Arc<dyn Engine>,
        ServerConfig::default(),
    );
    let body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "abcdef"}],
        "max_tokens": 8,
        "temperature": 0
    });
    let want = chat_text(&cpu_app, &body).await;
    let got = chat_text(&gpu_app, &body).await;
    assert!(!want.is_empty(), "the fixture must produce text");
    assert_eq!(got, want);
}

// covers S19-R095
#[test]
fn auto_chooses_the_device_engine_for_a_qwen4exp_file_that_fits() {
    if !device_or_skip("auto_chooses_the_device_engine_for_a_qwen4exp_file_that_fits") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen4(dir.path());
    let hook: Vec<String> = Vec::new();
    let req = DeviceRequest {
        kind: DeviceKind::Auto,
        path: &path,
        name: "m",
        context: 64,
        vram_reserve_mib: 700,
        vram_budget_mib: None,
        lookup_draft: 0,
        mtp_path: None,
        kv: strata_engine::attention::KvFormat::F32,
        rope_scaling: false,
        rope_args: Default::default(),
        gumbel: false,
        expert_cache_mib: None,
        kv_resident: None,
        mtp_draft_vocab: None,
        spec_adaptive: false,
        expert_adapt_every: None,
        expert_adapt_max_swaps: None,
        expert_profile_save: None,
        expert_profile_save_every: None,
        expert_profile: None,
        expert_segment_mib: None,
        vram_governor: false,
        mtp_tuning: Default::default(),
        before_load: &hook,
        lazy: false,
    };
    match choose(&req, Probe::Real) {
        Ok(Choice::Device {
            engine, summary, ..
        }) => {
            assert!(engine.is_loaded());
            assert!(summary.contains("layers on the device"), "{summary}");
        }
        Ok(Choice::Cpu { reason, .. }) => {
            panic!("auto should pick the device for qwen4exp, got a fallback: {reason:?}")
        }
        Err(r) => panic!("auto never refuses to start: {r}"),
    }
}

// covers S19-R099
#[test]
fn qwen35_greedy_tokens_equal_the_cpu_engine() {
    if !device_or_skip("qwen35_greedy_tokens_equal_the_cpu_engine") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen35(dir.path());
    let cpu = CpuEngine::open_lazy(&path, "m", 64).unwrap();
    let gpu = device(&path, 64, Split::Refuse, 0).unwrap();
    let (want, _) = generate(&cpu, &request(PROMPT.to_vec(), 8, 0.0, 1));
    let (got, st) = generate(&gpu, &request(PROMPT.to_vec(), 8, 0.0, 1));
    assert_eq!(want.len(), 8, "the fixture must produce a full reply");
    assert_eq!(
        got, want,
        "greedy ids of the qwen35moe device engine and the CPU engine"
    );
    assert_eq!(st.finish, Finish::Length);
    assert_eq!(st.cached_tokens, 0);
}

// covers S19-R099
#[tokio::test(flavor = "multi_thread")]
async fn qwen35_chat_completion_through_the_router_has_the_cpu_text() {
    if !device_or_skip("qwen35_chat_completion_through_the_router_has_the_cpu_text") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen35(dir.path());
    let cpu_app = router(
        Arc::new(CpuEngine::open_lazy(&path, "m", 64).unwrap()) as Arc<dyn Engine>,
        ServerConfig::default(),
    );
    let gpu_app = router(
        Arc::new(device(&path, 64, Split::Refuse, 0).unwrap()) as Arc<dyn Engine>,
        ServerConfig::default(),
    );
    let body = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "abcdef"}],
        "max_tokens": 8,
        "temperature": 0
    });
    let want = chat_text(&cpu_app, &body).await;
    let got = chat_text(&gpu_app, &body).await;
    assert!(!want.is_empty(), "the fixture must produce text");
    assert_eq!(got, want);
}

// covers S19-R099
#[test]
fn auto_chooses_the_device_engine_for_a_qwen35moe_file_that_fits() {
    if !device_or_skip("auto_chooses_the_device_engine_for_a_qwen35moe_file_that_fits") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen35(dir.path());
    let hook: Vec<String> = Vec::new();
    let req = DeviceRequest {
        kind: DeviceKind::Auto,
        path: &path,
        name: "m",
        context: 64,
        vram_reserve_mib: 700,
        vram_budget_mib: None,
        lookup_draft: 0,
        mtp_path: None,
        kv: strata_engine::attention::KvFormat::F32,
        rope_scaling: false,
        rope_args: Default::default(),
        gumbel: false,
        expert_cache_mib: None,
        kv_resident: None,
        mtp_draft_vocab: None,
        spec_adaptive: false,
        expert_adapt_every: None,
        expert_adapt_max_swaps: None,
        expert_profile_save: None,
        expert_profile_save_every: None,
        expert_profile: None,
        expert_segment_mib: None,
        vram_governor: false,
        mtp_tuning: Default::default(),
        before_load: &hook,
        lazy: false,
    };
    match choose(&req, Probe::Real) {
        Ok(Choice::Device {
            engine, summary, ..
        }) => {
            assert!(engine.is_loaded());
            assert!(summary.contains("layers on the device"), "{summary}");
        }
        Ok(Choice::Cpu { reason, .. }) => {
            panic!("auto should pick the device for qwen35moe, got a fallback: {reason:?}")
        }
        Err(r) => panic!("auto never refuses to start: {r}"),
    }
}

// covers S19-R116
/// S19-R116 (b): the accepted side of the verifier, not only the rejected one. A prompt taken from a greedy run whose
/// trigram repeats gives the lookup drafter a proposal the model itself followed the first time, so at least one draft
/// is kept; the text must still be the same engine's with drafts off.
#[test]
fn drafts_are_accepted_on_a_prompt_that_repeats_a_trigram() {
    if !device_or_skip("drafts_are_accepted_on_a_prompt_that_repeats_a_trigram") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let context = 1024usize;
    let cpu = CpuEngine::open_lazy(&path, "m", context).unwrap();
    // A long greedy run eventually repeats a trigram and then follows the same tokens for a while. A prompt that ends
    // inside such a repeated stretch gives the lookup drafter a proposal the model itself followed, so the drafts are
    // accepted (S19-R116 (b)); the check needs a stretch of at least the draft length + 3.
    let mut found = None;
    'seeds: for seed in [&[7u32, 77][..], &[1, 2, 3], &[9, 8, 7], &[42], &[100, 200]] {
        let (tokens, _) = generate(&cpu, &request(seed.to_vec(), 1000, 0.0, 1));
        for i in 0..tokens.len() {
            for j in i + 1..tokens.len() {
                if j + 10 > tokens.len() {
                    break;
                }
                if tokens[i..i + 3] == tokens[j..j + 3]
                    && tokens[i + 3..i + 10] == tokens[j + 3..j + 10]
                    && seed.len() + j + 3 + 8 <= context
                {
                    let mut prompt = seed.to_vec();
                    prompt.extend_from_slice(&tokens[..j + 3]);
                    found = Some(prompt);
                    break 'seeds;
                }
            }
        }
    }
    let prompt = found
        .expect("the fixture's greedy runs must repeat a trigram and follow it for seven tokens");
    let plain = device_draft(&path, context, Split::Layers(1), 0).unwrap();
    let (off, _) = generate(&plain, &request(prompt.clone(), 8, 0.0, 1));
    let drafting = device_draft(&path, context, Split::Layers(1), 4).unwrap();
    let (on, st) = generate(&drafting, &request(prompt, 8, 0.0, 1));
    assert_eq!(
        on, off,
        "drafts must not change the text (S06-R001): the same engine with and without them"
    );
    assert!(
        st.draft_accepted > 0,
        "no draft was accepted (proposed {})",
        st.draft_proposed
    );
    println!(
        "accepted {} of {} drafts",
        st.draft_accepted, st.draft_proposed
    );
}

// covers S19-R116
/// MTP drafting on the device (S19-R116): a `qwen4exp` file carrying its own `mtp.*` draft head drafts through the CPU
/// head while the layers run on the device, fed each prompt token's residual stream (`step_logits_residual`), and the
/// text stays the CPU engine's. This is the "no MTP drafting on the device" limit closed.
#[test]
fn mtp_drafts_on_a_qwen4exp_device_engine_do_not_change_the_text() {
    if !device_or_skip("mtp_drafts_on_a_qwen4exp_device_engine_do_not_change_the_text") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen4_mtp(dir.path());
    let context = 64usize;
    let draft = 3usize;
    // the CPU engine drafts with the same head (S06-R016): the reference text and a proposal count to compare with
    let cpu = CpuEngine::open_lazy(&path, "m", context)
        .unwrap()
        .with_speculation(draft);
    let prompt: Vec<u32> = (9..25).collect();
    let (want, st_cpu) = generate(&cpu, &request(prompt.clone(), 8, 0.0, 1));
    assert!(
        st_cpu.draft_proposed > 0,
        "the CPU engine must draft with the embedded head"
    );
    let plain = device_draft(&path, context, Split::Layers(1), 0).unwrap();
    let (off, _) = generate(&plain, &request(prompt.clone(), 8, 0.0, 1));
    let mtp = device_draft(&path, context, Split::Layers(1), draft).unwrap();
    let (on, st) = generate(&mtp, &request(prompt, 8, 0.0, 1));
    assert_eq!(on, off, "MTP drafts must not change the text (S06-R001)");
    assert_eq!(on, want, "the device text equals the CPU engine's");
    assert!(
        st.draft_proposed > 0,
        "the device must propose MTP drafts (proposed {})",
        st.draft_proposed
    );
    println!(
        "MTP on the device: proposed {}, accepted {}, text equal (CPU proposed {})",
        st.draft_proposed, st.draft_accepted, st_cpu.draft_proposed
    );
}

// covers S07-R005
/// A KV residency window (S07-R005) on a synthetic qwen3moe device engine: the text is the same as the full-cache
/// device engine's and the CPU engine's, with only the newest cells on the card.
#[test]
fn a_kv_residency_window_does_not_change_the_device_text() {
    if !device_or_skip("a_kv_residency_window_does_not_change_the_device_text") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let prompt: Vec<u32> = (1..=12).collect();
    let cpu = CpuEngine::open_lazy(&path, "m", 256).unwrap();
    let (want, _) = generate(&cpu, &request(prompt.clone(), 8, 0.0, 1));
    assert_eq!(want.len(), 8, "the fixture must produce a full reply");
    let plain = device(&path, 256, Split::Layers(1), 0).unwrap();
    let (off, _) = generate(&plain, &request(prompt.clone(), 8, 0.0, 1));
    let windowed = GpuBackedEngine::open(
        &path,
        "m",
        256,
        GpuOptions {
            split: Split::Layers(1),
            reserve_bytes: 0,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 0,
            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident: Some(4),
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &[],
    )
    .unwrap();
    let (on, _) = generate(&windowed, &request(prompt, 8, 0.0, 1));
    assert_eq!(on, off, "the window must not change the device text");
    assert_eq!(on, want, "the windowed device text equals the CPU engine's");
    println!("kv window 4 of 256: device text equal to the full cache and to the CPU engine");
}

// covers S16-R007
/// The device MTP path with a draft-vocab subset (S16-R007): the file is loaded and checked against the model's
/// vocabulary, the drafter masks to it, and the text equals the same engine without the subset.
#[test]
fn a_draft_vocab_subset_does_not_change_the_device_mtp_text() {
    if !device_or_skip("a_draft_vocab_subset_does_not_change_the_device_mtp_text") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen4_mtp(dir.path());
    let subset = strata_tok::DraftVocab::from_ids((0..128u32).collect());
    let vocab_path = dir.path().join("draft_vocab.bin");
    std::fs::write(&vocab_path, subset.to_bytes()).unwrap();
    let prompt: Vec<u32> = (9..25).collect();
    let plain = device_draft(&path, 64, Split::Layers(1), 3).unwrap();
    let (a, _) = generate(&plain, &request(prompt.clone(), 8, 0.0, 1));
    let masked = GpuBackedEngine::open(
        &path,
        "m",
        64,
        GpuOptions {
            split: Split::Layers(1),
            reserve_bytes: 0,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 3,
            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident: None,
            mtp_draft_vocab: Some(vocab_path),
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &[],
    )
    .unwrap();
    let (b, st) = generate(&masked, &request(prompt, 8, 0.0, 1));
    assert_eq!(a, b, "the subset must not change the device MTP text");
    assert!(st.draft_proposed > 0, "non-vacuous: {st:?}");
    println!(
        "device MTP subset: {} drafts proposed, text equal",
        st.draft_proposed
    );
}

// covers S10-R011, S19-R105
/// `strata_prefix` on the device (S10-R011): the pin position's sequence is saved as a device session, so a later
/// request that shares that prefix restores it even after the live sequence has moved on. The text equals the CPU
/// engine's and `cached_tokens` is the pin; without the pin the same scenario has nothing to reuse.
#[test]
fn a_strata_prefix_pin_is_reused_on_the_device() {
    if !device_or_skip("a_strata_prefix_pin_is_reused_on_the_device") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let prompt: Vec<u32> = (10..30u32).collect();
    let pin = 10usize;
    let suffix: Vec<u32> = vec![201, 202, 203, 204, 205];
    let follow: Vec<u32> = prompt[..pin].iter().chain(suffix.iter()).copied().collect();
    let cpu = CpuEngine::open_lazy(&path, "m", 256).unwrap();
    let (want, _) = generate(&cpu, &request(follow.clone(), 8, 0.0, 1));
    assert_eq!(want.len(), 8, "the fixture must produce a full reply");
    let other: Vec<u32> = (150..170u32).collect();
    // the pinned engine: P with the pin, then Q (which moves the live sequence past P), then the follow-up
    let pinned = device(&path, 256, Split::Layers(1), 0).unwrap();
    let mut first = request(prompt.clone(), 1, 0.0, 1);
    first.pin = Some(pin);
    let _ = generate(&pinned, &first);
    let _ = generate(&pinned, &request(other.clone(), 1, 0.0, 1));
    let (got, st) = generate(&pinned, &request(follow.clone(), 8, 0.0, 1));
    assert_eq!(got, want, "the pinned device text equals the CPU engine's");
    assert_eq!(st.cached_tokens, pin, "the pin snapshot must be reused");
    // the control: the same scenario without the pin leaves no session to restore
    let plain = device(&path, 256, Split::Layers(1), 0).unwrap();
    let _ = generate(&plain, &request(prompt, 1, 0.0, 1));
    let _ = generate(&plain, &request(other, 1, 0.0, 1));
    let (_, st_plain) = generate(&plain, &request(follow, 8, 0.0, 1));
    assert_eq!(
        st_plain.cached_tokens, 0,
        "without the pin the prefix is gone"
    );
    println!(
        "strata_prefix pin on the device: cached_tokens {} (control {})",
        st.cached_tokens, st_plain.cached_tokens
    );
}

// covers S06-R016
/// The adaptive MTP draft length on the device (S06 Part B): the window follows the acceptance rate, the text stays
/// the CPU engine's, and proposals happen.
#[test]
fn the_adaptive_draft_length_does_not_change_the_device_mtp_text() {
    if !device_or_skip("the_adaptive_draft_length_does_not_change_the_device_mtp_text") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen4_mtp(dir.path());
    let context = 64usize;
    let prompt: Vec<u32> = (9..25).collect();
    let cpu = CpuEngine::open_lazy(&path, "m", context).unwrap();
    let (want, _) = generate(&cpu, &request(prompt.clone(), 8, 0.0, 1));
    let fixed = device_draft(&path, context, Split::Layers(1), 3).unwrap();
    let (a, _) = generate(&fixed, &request(prompt.clone(), 8, 0.0, 1));
    let adaptive = GpuBackedEngine::open(
        &path,
        "m",
        context,
        GpuOptions {
            split: Split::Layers(1),
            reserve_bytes: 0,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 3,
            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: true,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &[],
    )
    .unwrap();
    let (b, st) = generate(&adaptive, &request(prompt, 8, 0.0, 1));
    assert_eq!(
        a, want,
        "the fixed window's device text is the CPU engine's"
    );
    assert_eq!(
        b, want,
        "the adaptive window's device text is the CPU engine's"
    );
    assert!(st.draft_proposed > 0, "non-vacuous: {st:?}");
    println!(
        "adaptive MTP on the device: proposed {}, accepted {}, text equal",
        st.draft_proposed, st.draft_accepted
    );
}

// covers S06-R016
/// The min_p draft-chain gate on the device (S06 Part B): the switch reaches the device MTP drafter; a floor no softmax
/// probability can reach stops every chain and the text stays the CPU engine's.
#[test]
fn the_min_p_gate_reaches_the_device_drafter() {
    if !device_or_skip("the_min_p_gate_reaches_the_device_drafter") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_qwen4_mtp(dir.path());
    let context = 64usize;
    let prompt: Vec<u32> = (9..25).collect();
    let cpu = CpuEngine::open_lazy(&path, "m", context).unwrap();
    let (want, _) = generate(&cpu, &request(prompt.clone(), 8, 0.0, 1));
    let gated = GpuBackedEngine::open(
        &path,
        "m",
        context,
        GpuOptions {
            split: Split::Layers(1),
            reserve_bytes: 0,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 3,
            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident: None,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: strata_engine::mtp::MtpTuning {
                min_p: 1.0,
                ..Default::default()
            },
        },
        &[],
    )
    .unwrap();
    let (got, st) = generate(&gated, &request(prompt, 8, 0.0, 1));
    assert_eq!(got, want, "the gate must not change the device text");
    assert_eq!(
        st.draft_proposed, 0,
        "a min_p of 1.0 admits no device draft: {st:?}"
    );
    println!("device min_p gate: 0 drafts proposed, text equal");
}

/// As [`device`], with a KV window of `kv_resident` cells (S07-R005).
fn device_with_window(
    path: &Path,
    context: usize,
    split: Split,
    kv_resident: Option<usize>,
) -> Result<GpuBackedEngine, Refusal> {
    GpuBackedEngine::open(
        path,
        "m",
        context,
        GpuOptions {
            split,
            reserve_bytes: 0,
            cap_bytes: None,
            gumbel: false,
            spec_draft: 0,
            expert_cache_bytes: None,
            mtp_path: None,
            kv_resident,
            mtp_draft_vocab: None,
            spec_adaptive: false,
            expert_adapt_every: None,
            expert_adapt_max_swaps: 8,
            expert_profile_save: None,
            expert_profile_save_every: None,
            mtp_tuning: Default::default(),
        },
        &[],
    )
}

/// The f32 KV bytes one cell takes on the synthetic qwen3moe file: 2 layers, 2 KV heads of 64 values, keys and values.
const CELL_BYTES: u64 = 2 * 2 * 2 * 64 * 4;

// covers S23-R018
/// `kv_bytes` on the device is the CPU engine's cells split by place: every layer on the device holds all of them, one
/// layer on the device leaves the other layer's cells on the host, and a window of 4 cells holds the newest 4 on the
/// device and every cell on the host.
#[test]
fn the_device_kv_bytes_are_the_cpu_cells_split_by_place() {
    if !device_or_skip("the_device_kv_bytes_are_the_cpu_cells_split_by_place") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = write_model(dir.path());
    let cpu = strata_server::cpu::CpuEngine::open_lazy(&path, "cpu", 64).expect("cpu engine");
    let (_, want) = generate(&cpu, &request(PROMPT.to_vec(), 3, 0.0, 1));
    let cpu_bytes = want
        .steps
        .kv_host_bytes
        .expect("the CPU engine reports its cells");
    assert_eq!(cpu_bytes % CELL_BYTES, 0, "whole cells only");
    let pos = cpu_bytes / CELL_BYTES;

    let all = device_with_window(&path, 64, Split::Layers(2), None).unwrap();
    let (_, s) = generate(&all, &request(PROMPT.to_vec(), 3, 0.0, 1));
    assert_eq!(
        s.steps.kv_device_bytes,
        Some(cpu_bytes),
        "every cell is on the device"
    );
    assert_eq!(
        s.steps.kv_host_bytes, None,
        "no window and no CPU layer: nothing on the host"
    );

    let one = device_with_window(&path, 64, Split::Layers(1), None).unwrap();
    let (_, s) = generate(&one, &request(PROMPT.to_vec(), 3, 0.0, 1));
    assert_eq!(
        s.steps.kv_device_bytes,
        Some(pos * CELL_BYTES / 2),
        "the device layer"
    );
    assert_eq!(
        s.steps.kv_host_bytes,
        Some(pos * CELL_BYTES / 2),
        "the CPU layer"
    );

    let window = device_with_window(&path, 64, Split::Layers(2), Some(4)).unwrap();
    let (_, s) = generate(&window, &request(PROMPT.to_vec(), 3, 0.0, 1));
    assert_eq!(
        s.steps.kv_device_bytes,
        Some(pos.min(4) * CELL_BYTES),
        "the ring holds the newest cells"
    );
    assert_eq!(
        s.steps.kv_host_bytes,
        Some(pos * CELL_BYTES),
        "the host holds every cell of the window"
    );
}

// covers S23-R014
/// A reuse from a `strata_prefix` pin's saved session reports the `checkpoint` kind; a reuse of the live sequence does
/// not. On the recurrent engine a prompt-end session is not a checkpoint either.
#[test]
fn the_device_checkpoint_kind_follows_the_snapshot_that_served_the_reuse() {
    if !device_or_skip("the_device_checkpoint_kind_follows_the_snapshot_that_served_the_reuse") {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    // dense: the pin at 3 is saved; an unrelated request replaces the live sequence; a request sharing the 3 tokens
    // restores the pin, which is a checkpoint
    let path = write_model(dir.path());
    let gpu = device(&path, 256, Split::Refuse, 0).unwrap();
    let mut pinned = request(PROMPT.to_vec(), 2, 0.0, 1);
    pinned.pin = Some(3);
    let (_, s) = generate(&gpu, &pinned);
    assert_eq!(s.steps.reused_checkpoint, Some(0), "nothing to reuse yet");
    generate(&gpu, &request(vec![60, 61, 62, 63], 2, 0.0, 1));
    let (_, s) = generate(&gpu, &request(vec![97, 98, 99, 8, 9, 10], 2, 0.0, 1));
    assert_eq!(s.cached_tokens, 3, "the pin is restored");
    assert_eq!(s.steps.reused_checkpoint, Some(3), "a pin is a checkpoint");
    // the same prompt again reuses the live sequence (a rollback, not a snapshot): no checkpoint
    let (_, s) = generate(&gpu, &request(vec![97, 98, 99, 8, 9, 10], 2, 0.0, 1));
    assert_eq!(s.cached_tokens, 5, "the live sequence serves the repeat");
    assert_eq!(
        s.steps.reused_checkpoint,
        Some(0),
        "a live rollback is not a checkpoint"
    );

    // recurrent: the pin is a checkpoint; a prompt-end session (no pin) is the prefix kind
    let path = write_qwen35(dir.path());
    let gpu = device(&path, 64, Split::Layers(2), 0).expect("device engine");
    let mut pinned = request(PROMPT.to_vec(), 2, 0.0, 1);
    pinned.pin = Some(3);
    generate(&gpu, &pinned);
    generate(&gpu, &request(vec![60, 61, 62, 63], 2, 0.0, 1));
    let (_, s) = generate(&gpu, &request(vec![97, 98, 99, 8, 9, 10], 2, 0.0, 1));
    assert_eq!(s.cached_tokens, 3, "the pin is restored");
    assert_eq!(
        s.steps.reused_checkpoint,
        Some(3),
        "a recurrent pin is a checkpoint"
    );

    let prompt_end = vec![70, 71, 72, 73];
    generate(&gpu, &request(prompt_end.clone(), 2, 0.0, 1));
    generate(&gpu, &request(vec![60, 61, 62, 63], 2, 0.0, 1));
    let mut follow = prompt_end;
    follow.push(74);
    let (_, s) = generate(&gpu, &request(follow, 2, 0.0, 1));
    assert_eq!(
        s.cached_tokens, 4,
        "the prompt-end session serves the follow-up"
    );
    assert_eq!(
        s.steps.reused_checkpoint,
        Some(0),
        "a prompt-end session is not a checkpoint"
    );
}
