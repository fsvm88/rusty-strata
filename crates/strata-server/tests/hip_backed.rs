//! The HIP engine behind the server's `Engine` trait (spec S11-R013): a synthetic qwen3moe file, greedy generation
//! against the CPU engine, and the typed refusals. Skips with a note when no AMD GPU is visible.
#![cfg(feature = "hip")]
#![allow(missing_docs)]

mod common;
use std::sync::atomic::AtomicBool;

use strata_engine::attention::KvFormat;
use strata_engine::slotfile::Slot;
use strata_gguf::Value;
use strata_server::engine::{Engine, GenRequest, SlotFail};
use strata_server::hip::{HipEngine, HipOptions};

use strata_testkit::device;

use common::generation::request_default;
use common::meta::sized_tokenizer_meta;
use device::fixture::{self, Cfg, Family};

fn model_file(dir: &std::path::Path, family: Family, seed: u64) -> std::path::PathBuf {
    let cfg = Cfg {
        vocab: 96,
        extra_meta: sized_tokenizer_meta(96),
        ..Cfg::base(family, seed)
    };
    let path = dir.join(format!("synthetic-hip-{family:?}.gguf"));
    std::fs::write(&path, fixture::write(&cfg)).unwrap();
    path
}

fn run(engine: &dyn Engine, req: &GenRequest) -> (Vec<u32>, usize) {
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let stats = engine
        .generate(req, &cancel, &mut |t| out.push(t))
        .expect("generate");
    (out, stats.completion_tokens)
}

// covers S11-R013
#[test]
fn the_hip_engine_generates_the_cpu_engines_text() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let hip = HipEngine::open(&path, "hip-synthetic", 64).expect("hip engine");
    let cpu =
        strata_server::cpu::CpuEngine::open_lazy(&path, "cpu-synthetic", 64).expect("cpu engine");
    for ids in [vec![5, 17, 3, 90], vec![9, 42, 1]] {
        let req = request_default(ids, 6);
        let (want, n) = run(&cpu, &req);
        let (got, m) = run(&hip, &req);
        assert_eq!(got, want, "HIP text differs from the CPU engine's");
        assert_eq!(m, n);
        assert!(!got.is_empty(), "non-vacuous");
    }
    eprintln!(
        "HIP engine: {} (loaded {})",
        hip.describe(),
        hip.is_loaded()
    );
}

// covers S11-R013
#[test]
fn a_context_too_small_is_the_typed_refusal() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let engine = HipEngine::open(&path, "hip-synthetic", 4).expect("hip engine");
    let cancel = AtomicBool::new(false);
    let e = engine
        .generate(
            &request_default(vec![1, 2, 3, 4, 5], 2),
            &cancel,
            &mut |_| {},
        )
        .expect_err("prompt over the context");
    assert!(
        matches!(e, strata_server::engine::EngineError::ContextFull { .. }),
        "{e:?}"
    );
}

// covers S11-R013
#[test]
fn the_hip_engine_serves_qwen2moe_and_mixtral() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for (family, seed) in [(Family::Qwen2Moe, 72), (Family::Mixtral, 73)] {
        let path = model_file(dir.path(), family, seed);
        let hip = HipEngine::open(&path, "hip-synthetic", 64).expect("hip engine");
        let cpu = strata_server::cpu::CpuEngine::open_lazy(&path, "cpu-synthetic", 64)
            .expect("cpu engine");
        let req = request_default(vec![5, 17, 3, 90], 5);
        let (want, n) = run(&cpu, &req);
        let (got, m) = run(&hip, &req);
        assert_eq!(
            got, want,
            "{family:?}: HIP text differs from the CPU engine's"
        );
        assert_eq!(m, n);
        assert!(!got.is_empty());
        eprintln!("HIP {family:?}: {}", hip.describe());
    }
}

// covers S11-R013
#[test]
#[ignore = "real file + HIP device; hand-run"]
fn the_real_qwen35_engine_loads_and_reports_the_split() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN35") else {
        eprintln!("SKIP: STRATA_REAL_QWEN35 is not set");
        return;
    };
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = HipEngine::open_with_budget(
        std::path::Path::new(&path),
        "hip-qwen35",
        64,
        0,
        Some(6144 << 20),
    )
    .expect("hip engine");
    let text = hip.describe();
    assert!(text.contains("qwen35moe"), "{text}");
    assert!(text.contains("of 40 layers"), "{text}");
    assert_eq!(hip.max_context(), 64);
    assert!(hip.is_loaded());
    eprintln!("HIP qwen35 engine: {text}");
}

// covers S11-R013
#[test]
#[ignore = "real 68 GB pack + HIP device; hand-run"]
fn the_real_qwen4_engine_loads_and_reports_the_layers() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN4") else {
        eprintln!("SKIP: STRATA_REAL_QWEN4 is not set");
        return;
    };
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = HipEngine::open_with_budget(
        std::path::Path::new(&path),
        "hip-qwen4",
        64,
        0,
        Some(6144 << 20),
    )
    .expect("hip engine");
    let text = hip.describe();
    assert!(text.contains("qwen4exp"), "{text}");
    assert_eq!(hip.max_context(), 64);
    assert!(hip.is_loaded());
    eprintln!("HIP qwen4 engine: {text}");
}

fn gen_stats(engine: &dyn Engine, req: &GenRequest) -> (Vec<u32>, strata_server::engine::GenStats) {
    let cancel = AtomicBool::new(false);
    let mut out = Vec::new();
    let stats = engine
        .generate(req, &cancel, &mut |t| out.push(t))
        .expect("generate");
    (out, stats)
}

fn fresh(path: &std::path::Path, opts: HipOptions) -> HipEngine {
    HipEngine::open(path, "hip-synthetic", 64)
        .expect("hip engine")
        .with_options(opts)
}

// covers S19-R101
#[test]
fn a_follow_up_reuses_the_live_prefix_and_keeps_the_text() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for family in [Family::Qwen3Moe, Family::Qwen2Moe, Family::Mixtral] {
        let path = model_file(dir.path(), family, 71);
        let engine = fresh(&path, HipOptions::default());
        let first = request_default(vec![5, 17, 3, 90], 5);
        let (g1, s1) = gen_stats(&engine, &first);
        assert_eq!(s1.cached_tokens, 0);
        // the follow-up repeats the prompt, the reply and a new tail
        let mut ids = vec![5, 17, 3, 90];
        ids.extend(&g1);
        ids.extend([7, 11]);
        let second = request_default(ids, 5);
        let (got, s2) = gen_stats(&engine, &second);
        let (want, s3) = gen_stats(&fresh(&path, HipOptions::default()), &second);
        assert_eq!(s3.cached_tokens, 0);
        assert!(
            s2.cached_tokens >= 4,
            "{family:?}: cached {}",
            s2.cached_tokens
        );
        assert_eq!(got, want, "{family:?}: reuse changed the text");
        // an identical repeat still feeds the last token
        let (again, s4) = gen_stats(&engine, &second);
        assert_eq!(again, want);
        assert!(s4.cached_tokens < second.ids.len());
    }
}

// covers S19-R115
#[test]
fn lookup_drafts_never_change_the_text() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut proposed = 0;
    for family in [Family::Qwen3Moe, Family::Qwen2Moe, Family::Mixtral] {
        let path = model_file(dir.path(), family, 71);
        let plain = fresh(&path, HipOptions::default());
        let spec = fresh(
            &path,
            HipOptions {
                spec_draft: 4,
                ..HipOptions::default()
            },
        );
        // A prompt that makes the lookup drafter propose (S06-R030): its key is the last three tokens including the one
        // just sampled, so search for a fixed point `g = next([p.., a, b, g, a, b])`.
        let mut found = None;
        'fixed: for prefix in [vec![1u32, 2, 3], vec![4, 5, 6, 7], vec![9, 8]] {
            for (a, b) in [(50u32, 51u32), (65, 66), (90, 91)] {
                for g in 0..96u32 {
                    let mut candidate = prefix.clone();
                    candidate.extend([a, b, g, a, b]);
                    let (t, _) = gen_stats(&plain, &request_default(candidate.clone(), 1));
                    if t.first() == Some(&g) {
                        found = Some(candidate);
                        break 'fixed;
                    }
                }
            }
        }
        let found = found.expect("the fixture has a fixed point");
        for ids in [found, vec![5, 17, 3, 90]] {
            let req = request_default(ids, 12);
            let (want, _) = gen_stats(&plain, &req);
            let (got, stats) = gen_stats(&spec, &req);
            assert_eq!(got, want, "{family:?}: drafts changed the text");
            assert!(stats.draft_accepted <= stats.draft_proposed);
            proposed += stats.draft_proposed;
        }
    }
    eprintln!("lookup drafts proposed {proposed} tokens in total");
    assert!(proposed > 0, "non-vacuous: some draft was proposed");
}

// covers S19-R103
#[test]
fn a_slot_round_trips_through_a_fresh_engine() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for family in [Family::Qwen3Moe, Family::Qwen2Moe, Family::Mixtral] {
        let path = model_file(dir.path(), family, 71);
        let a = fresh(&path, HipOptions::default());
        let (g1, _) = gen_stats(&a, &request_default(vec![5, 17, 3, 90], 6));
        let slot = dir.path().join(format!("{family:?}.slot"));
        let info = a.slot_save(&slot).expect("slot save");
        assert!(info.tokens >= 4 && info.bytes > 0);
        let mut ids = vec![5, 17, 3, 90];
        ids.extend(&g1);
        ids.extend([21, 33]);
        let follow = request_default(ids, 6);
        let (want, _) = gen_stats(&a, &follow);
        let b = fresh(&path, HipOptions::default());
        let back = b.slot_restore(&slot).expect("slot restore");
        assert_eq!(back.tokens, info.tokens);
        let (got, stats) = gen_stats(&b, &follow);
        assert_eq!(
            stats.cached_tokens, info.tokens,
            "{family:?}: the restored prefix is served"
        );
        assert_eq!(got, want, "{family:?}: restored session changed the text");
        // a file with a short logits row is refused, and the engine starts over
        if family == Family::Qwen3Moe {
            let set = strata_gguf::GgufSet::open(&path).unwrap();
            let cpu = strata_engine::qwen3moe::Qwen3Moe::load(&set).unwrap();
            let id = set.model_id().to_string();
            let whole = Slot::decode(&std::fs::read(&slot).unwrap(), &id).unwrap();
            let (ids, row) = (whole.ids.clone(), whole.logits.clone());
            let state = whole.into_qwen3(&cpu).unwrap();
            let short = Slot::encode_qwen3(&id, &ids, &state, &row[1..]);
            let file = dir.path().join("short.slot");
            std::fs::write(&file, short).unwrap();
            let e = b.slot_restore(&file).unwrap_err();
            assert!(
                matches!(&e, SlotFail::Refused(m) if m.contains("logits")),
                "{e:?}"
            );
            assert!(b.slot_save(&file).is_err());
            assert_eq!(gen_stats(&b, &follow).0, want);
        }
        // a file of another model is refused, and nothing is saved before a request
        let empty = fresh(&path, HipOptions::default());
        assert!(empty.slot_save(&dir.path().join("none.slot")).is_err());
    }
}

// covers S10-R011
#[test]
fn a_pinned_prefix_survives_an_unrelated_request() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let engine = fresh(&path, HipOptions::default());
    let mut one = request_default(vec![5, 17, 3, 90, 41], 3);
    one.pin = Some(3);
    gen_stats(&engine, &one);
    gen_stats(&engine, &request_default(vec![60, 61, 62, 63], 3)); // overwrites the live sequence
    let three = request_default(vec![5, 17, 3, 8, 9, 10], 4);
    let (got, stats) = gen_stats(&engine, &three);
    assert_eq!(stats.cached_tokens, 3, "the pin is restored");
    let (want, _) = gen_stats(&fresh(&path, HipOptions::default()), &three);
    assert_eq!(got, want);
    // checkpoint: false leaves nothing behind
    let engine = fresh(&path, HipOptions::default());
    let mut one = request_default(vec![5, 17, 3, 90, 41], 3);
    one.pin = Some(3);
    one.checkpoint = false;
    gen_stats(&engine, &one);
    gen_stats(&engine, &request_default(vec![60, 61, 62, 63], 3));
    let (_, stats) = gen_stats(&engine, &three);
    assert_eq!(stats.cached_tokens, 0);
}

/// The byte-level tokenizer keys: one token per byte, vocabulary 256.
fn byte_tokenizer_meta() -> Vec<(String, Value)> {
    let tokens: Vec<Value> = (0..=255u8)
        .map(|b| Value::Str(strata_tok::byte_to_char(b).to_string()))
        .collect();
    vec![
        ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
        ("tokenizer.ggml.merges".into(), Value::Array(Vec::new())),
        (
            "tokenizer.chat_template".into(),
            Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
        ),
    ]
}

fn recurrent_files(dir: &std::path::Path) -> Vec<(&'static str, std::path::PathBuf)> {
    use device::{qwen4, qwen35};
    let q4 = qwen4::Cfg4 {
        vocab: 256,
        extra_meta: byte_tokenizer_meta(),
        ..qwen4::Cfg4::base(7, qwen4::Kinds4::a(), strata_gguf::GgmlType::Bf16)
    };
    let q35 = qwen35::Cfg35 {
        vocab: 256,
        extra_meta: byte_tokenizer_meta(),
        ..qwen35::Cfg35::base(41, qwen4::Kinds4::a(), strata_gguf::GgmlType::Bf16)
    };
    let (p4, p35) = (dir.join("q4.gguf"), dir.join("q35.gguf"));
    std::fs::write(&p4, qwen4::write(&q4)).unwrap();
    std::fs::write(&p35, qwen35::write(&q35)).unwrap();
    vec![("qwen4exp", p4), ("qwen35moe", p35)]
}

// covers S19-R104, S19-R105, S19-R116
#[test]
fn the_recurrent_models_reuse_sessions_roll_back_drafts_and_keep_slots() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for (name, path) in recurrent_files(dir.path()) {
        let mk = |opts| {
            HipEngine::open(&path, name, 64)
                .expect("hip engine")
                .with_options(opts)
        };
        let engine = mk(HipOptions::default());
        // a follow-up continues from the live state
        let (g1, s1) = gen_stats(&engine, &request_default(vec![5, 17, 3, 90], 5));
        assert_eq!(s1.cached_tokens, 0, "{name}");
        let mut ids = vec![5, 17, 3, 90];
        ids.extend(&g1);
        ids.extend([7, 11]);
        let follow = request_default(ids, 5);
        let (got, s2) = gen_stats(&engine, &follow);
        let (want, _) = gen_stats(&mk(HipOptions::default()), &follow);
        assert!(s2.cached_tokens >= 4, "{name}: cached {}", s2.cached_tokens);
        assert_eq!(got, want, "{name}: reuse changed the text");
        // an unrelated request overwrites the live state; the saved session still serves the prefix
        gen_stats(&engine, &request_default(vec![200, 201, 202], 3));
        let (again, s3) = gen_stats(&engine, &follow);
        assert!(
            s3.cached_tokens >= 4,
            "{name}: restored {}",
            s3.cached_tokens
        );
        assert_eq!(again, want, "{name}: a restored session changed the text");
        // slot file round trip
        let slot = dir.path().join(format!("{name}.slot"));
        let info = engine.slot_save(&slot).expect("save");
        let fresh = mk(HipOptions::default());
        assert_eq!(
            fresh.slot_restore(&slot).expect("restore").tokens,
            info.tokens
        );
        // the very prompt of the restored session: a recurrent state cannot step back one token for its logits, so the
        // session is served from the saved ones
        let saved = strata_engine::slotfile::Slot::decode(
            &std::fs::read(&slot).unwrap(),
            &strata_gguf::GgufSet::open(&path)
                .unwrap()
                .model_id()
                .to_string(),
        )
        .unwrap();
        let same = request_default(saved.ids.clone(), 4);
        let (again, st) = gen_stats(&fresh, &same);
        assert_eq!(st.cached_tokens, saved.ids.len(), "{name}: read again");
        assert_eq!(
            again,
            gen_stats(&mk(HipOptions::default()), &same).0,
            "{name}"
        );
        fresh.slot_restore(&slot).expect("restore");
        let mut more = follow.ids.clone();
        more.extend(&got);
        more.extend([33]);
        let tail = request_default(more, 4);
        let (a, _) = gen_stats(&engine, &tail);
        let (b, sb) = gen_stats(&fresh, &tail);
        assert_eq!(a, b, "{name}: a restored slot continues differently");
        assert!(sb.cached_tokens > 0);
        // lookup drafts never change the text; the window rolls back by a state snapshot
        let spec = mk(HipOptions {
            spec_draft: 4,
            ..HipOptions::default()
        });
        let plain = mk(HipOptions::default());
        // a prompt whose last pair was earlier followed by exactly the token the model produces next (S06-R030)
        let mut found = None;
        'fixed: for prefix in [vec![1u32, 2, 3], vec![4, 5, 6, 7], vec![9, 8]] {
            for (a, b) in [(97u32, 98u32), (65, 66), (200, 201)] {
                for g in 0..256u32 {
                    let mut candidate = prefix.clone();
                    candidate.extend([a, b, g, a, b]);
                    let (t, _) = gen_stats(&plain, &request_default(candidate.clone(), 1));
                    if t.first() == Some(&g) {
                        found = Some(candidate);
                        break 'fixed;
                    }
                }
            }
        }
        let found = found.expect("the fixture has a fixed point");
        let mut proposed = 0;
        for ids in [found, vec![9, 8, 9, 8, 9, 8, 9]] {
            let req = request_default(ids, 10);
            let (p, _) = gen_stats(&plain, &req);
            let (q, st) = gen_stats(&spec, &req);
            assert_eq!(q, p, "{name}: drafts changed the text");
            eprintln!(
                "{name}: proposed {} accepted {}",
                st.draft_proposed, st.draft_accepted
            );
            proposed += st.draft_proposed;
        }
        assert!(
            proposed > 0,
            "{name}: a draft was proposed, so the snapshot rollback ran"
        );
    }
}

// covers S19-R116
#[test]
fn mtp_drafts_on_a_hip_qwen4exp_engine_do_not_change_the_text() {
    use device::qwen4;
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let cfg = qwen4::Cfg4 {
        vocab: 256,
        mtp: true,
        extra_meta: byte_tokenizer_meta(),
        ..qwen4::Cfg4::base(7, qwen4::Kinds4::a(), strata_gguf::GgmlType::Bf16)
    };
    let path = dir.path().join("q4mtp.gguf");
    std::fs::write(&path, qwen4::write(&cfg)).unwrap();
    let draft = 3usize;
    let cpu = strata_server::cpu::CpuEngine::open_lazy(&path, "cpu", 64)
        .unwrap()
        .with_speculation(draft);
    let prompt: Vec<u32> = (9..25).collect();
    let req = request_default(prompt, 8);
    let (want, st_cpu) = gen_stats(&cpu, &req);
    assert!(
        st_cpu.draft_proposed > 0,
        "the CPU engine drafts with the embedded head"
    );
    let mk = |spec_draft| {
        HipEngine::open(&path, "hip", 64)
            .unwrap()
            .with_options(HipOptions {
                spec_draft,
                ..HipOptions::default()
            })
    };
    let (off, _) = gen_stats(&mk(0), &req);
    let (on, st) = gen_stats(&mk(draft), &req);
    assert_eq!(on, off, "MTP drafts must not change the text (S06-R001)");
    assert_eq!(on, want, "the HIP text equals the CPU engine's");
    assert!(
        st.draft_proposed > 0,
        "MTP drafts proposed: {}",
        st.draft_proposed
    );
    eprintln!(
        "HIP MTP: proposed {}, accepted {}",
        st.draft_proposed, st.draft_accepted
    );
}

// covers S08-R010
#[test]
fn offloaded_experts_give_the_same_text_on_every_architecture() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut files: Vec<(String, std::path::PathBuf)> =
        [Family::Qwen3Moe, Family::Qwen2Moe, Family::Mixtral]
            .into_iter()
            .map(|f| (format!("{f:?}"), model_file(dir.path(), f, 71)))
            .collect();
    for (n, p) in recurrent_files(dir.path()) {
        files.push((n.to_string(), p));
    }
    for (name, path) in files {
        let req = request_default(vec![5, 17, 3, 90], 6);
        let resident = HipEngine::open(&path, &name, 64).expect("resident");
        let offloaded =
            HipEngine::open_with_offload(&path, &name, 64, 0, None, Some(0)).expect("offloaded");
        assert!(
            offloaded.describe().contains("of experts in host memory"),
            "{name}: {}",
            offloaded.describe()
        );
        let (a, _) = gen_stats(&resident, &req);
        let (b, _) = gen_stats(&offloaded, &req);
        assert_eq!(a, b, "{name}: the offloaded experts changed the text");
        assert!(!a.is_empty());
    }
}

// covers S23-R018
/// The HIP expert-offload counters of a request (S23-R018) through the server engine: with a zero budget every device
/// layer's experts sit in host memory, so no routed use is a hit and every one is a miss that reads its expert slices.
/// The counts are per request: a request on a reused engine reports what a fresh engine reports for it. Without an
/// expert budget nothing is reported.
#[test]
fn the_hip_offload_counts_per_request_and_reports_none_without_a_budget() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 77);
    let req1 = request_default(vec![5, 17, 3, 90], 6);
    let req2 = request_default(vec![40, 41, 42], 4);
    let offloaded = HipEngine::open_with_offload(&path, "hip", 64, 0, None, Some(0)).unwrap();
    let (_, s1) = gen_stats(&offloaded, &req1);
    let (_, s2) = gen_stats(&offloaded, &req2);
    let fresh = HipEngine::open_with_offload(&path, "hip", 64, 0, None, Some(0)).unwrap();
    let (_, f2) = gen_stats(&fresh, &req2);
    assert_eq!(
        s1.steps.expert_cache_hits,
        Some(0),
        "no resident expert: no hit"
    );
    assert!(s1.steps.expert_cache_misses.is_some_and(|m| m > 0));
    // no `last_hit_rate` from placement-derived counts (S23-R018): the flag that suppresses it is set
    assert!(s1.steps.expert_counts_derived);
    assert!(s1.steps.expert_cache_read_bytes.is_some_and(|b| b > 0));
    assert_eq!(s2.steps.expert_cache_hits, Some(0));
    assert_eq!(
        s2.steps.expert_cache_misses, f2.steps.expert_cache_misses,
        "the second request counts its own rows, not the sum"
    );
    assert_eq!(
        s2.steps.expert_cache_read_bytes, f2.steps.expert_cache_read_bytes,
        "the bytes too"
    );
    let plain = HipEngine::open(&path, "hip", 64).unwrap();
    let (_, p1) = gen_stats(&plain, &req1);
    assert_eq!(
        p1.steps.expert_cache_hits, None,
        "no expert budget: not counted"
    );
    assert_eq!(p1.steps.expert_cache_misses, None);
    assert_eq!(p1.steps.expert_cache_read_bytes, None);
}

// covers S08-R016
#[test]
fn resizing_the_expert_cache_moves_experts_without_changing_the_text() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let req = request_default(vec![5, 17, 3, 90], 6);
    let engine = HipEngine::open(&path, "hip", 64).unwrap();
    let (before, _) = gen_stats(&engine, &req);
    // a reserve larger than the card leaves no room for experts: all of them go to host memory
    let out = engine.resize_expert_cache(1 << 20).expect("resize");
    assert_eq!(out["expert_cache_mib"], 0);
    assert!(
        engine.describe().contains("of experts in host memory")
            || out["expert_cache_full_mib"] == 0
    );
    let (after, _) = gen_stats(&engine, &req);
    assert_eq!(before, after);
    // a small reserve brings them back
    let out = engine.resize_expert_cache(0).expect("resize");
    assert!(out["status"] == "ok");
    let (again, _) = gen_stats(&engine, &req);
    assert_eq!(before, again);
}

// covers S08-R016
#[test]
fn a_resize_while_unloaded_waits_for_the_next_load() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let engine = HipEngine::open(&path, "hip", 64).unwrap();
    assert!(engine.unload());
    let out = engine
        .resize_expert_cache(1 << 20)
        .expect("deferred resize");
    assert_eq!(out["status"], "not loaded");
    assert!(
        !engine.is_loaded(),
        "a resize on an unloaded engine must not load it"
    );
    engine.load().expect("load with the stored budget");
    assert!(engine.is_loaded());
    assert!(
        engine.describe().contains("of experts in host memory"),
        "the stored budget (no expert fits under the reserve) must apply: {}",
        engine.describe()
    );
}

// covers S07-R005
#[test]
fn a_kv_window_keeps_the_text_and_is_refused_on_recurrent_models() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    for (family, dense) in [
        (Family::Qwen3Moe, false),
        (Family::Qwen3Moe, true),
        (Family::Qwen2Moe, false),
        (Family::Mixtral, false),
    ] {
        let path = model_file(dir.path(), family, 71);
        if dense {
            let cfg = Cfg {
                dense,
                vocab: 96,
                extra_meta: sized_tokenizer_meta(96),
                ..Cfg::base(family, 71)
            };
            std::fs::write(&path, fixture::write(&cfg)).unwrap();
        }
        let req = request_default(vec![5, 17, 3, 90, 41, 8, 63, 12, 77, 20], 8);
        let full = HipEngine::open(&path, "hip", 64).unwrap();
        let windowed = HipEngine::open_full(
            &path,
            "hip",
            64,
            0,
            None,
            None,
            Some(4),
            strata_engine::attention::KvFormat::F32,
            None,
        )
        .unwrap();
        let (a, _) = gen_stats(&full, &req);
        let (b, _) = gen_stats(&windowed, &req);
        assert_eq!(a, b, "{family:?}: the window changed the text");
        // a follow-up reuses the prefix through a rollback and a ring refill
        let mut more = req.ids.clone();
        more.extend(&a);
        more.extend([7, 9]);
        let follow = request_default(more, 5);
        let (c, s) = gen_stats(&windowed, &follow);
        let (d, _) = gen_stats(&full, &follow);
        assert_eq!(c, d, "{family:?}: follow-up with a window");
        assert!(s.cached_tokens > 0);
    }
    for (_, path) in recurrent_files(dir.path()) {
        let e = HipEngine::open_full(
            &path,
            "hip",
            64,
            0,
            None,
            None,
            Some(4),
            strata_engine::attention::KvFormat::F32,
            None,
        )
        .err();
        assert!(
            matches!(e, Some(strata_server::hip::HipLoadError::Unsupported(_))),
            "{e:?}"
        );
    }
}

// covers S20
#[test]
fn a_scaled_rope_and_a_quantised_kv_give_the_cpu_engines_text() {
    use strata_engine::attention::KvFormat;
    use strata_engine::rope::{RopeScalingArgs, RopeScalingType};
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let rope = RopeScalingArgs {
        kind: Some(RopeScalingType::Yarn),
        factor: Some(8.0),
        orig_ctx: Some(16.0),
        ..RopeScalingArgs::default()
    };
    for kv in [KvFormat::F32, KvFormat::Int8, KvFormat::K8V4] {
        let req = request_default(vec![5, 17, 3, 90, 41, 8, 63, 12, 77, 20, 33], 10);
        let cpu = strata_server::cpu::CpuEngine::open_lazy(&path, "cpu", 64)
            .unwrap()
            .with_rope_scaling(rope)
            .with_kv(kv);
        let hip =
            HipEngine::open_full(&path, "hip", 64, 0, None, None, None, kv, Some(rope)).unwrap();
        let (want, _) = gen_stats(&cpu, &req);
        let (got, _) = gen_stats(&hip, &req);
        assert_eq!(
            got, want,
            "{kv:?}: scaled rope + kv format text differs from the CPU engine"
        );
        assert!(!got.is_empty());
    }
}

// covers S19-R116
#[test]
#[ignore = "real 68 GB pack + HIP device; hand-run"]
fn the_real_swift_pack_drafts_with_its_own_mtp_head_on_hip() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN4") else {
        eprintln!("SKIP: STRATA_REAL_QWEN4 is not set");
        return;
    };
    let path = std::path::PathBuf::from(path);
    let set = strata_gguf::GgufSet::open(&path).expect("open");
    let mtp = std::env::var_os("STRATA_REAL_MTP").map(std::path::PathBuf::from);
    eprintln!(
        "draft head embedded in the pack: {}; separate head file: {mtp:?}",
        strata_engine::mtp::draft_head_report(&set, None).embedded
    );
    drop(set);
    let budget: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(13000);
    let mk = |spec_draft| {
        HipEngine::open_with_budget(&path, "swift", 256, 0, Some(budget << 20))
            .expect("engine")
            .with_options(HipOptions {
                spec_draft,
                mtp_path: mtp.clone(),
                ..HipOptions::default()
            })
    };
    let prompt: Vec<u32> = (0..24u32).map(|i| 200 + (i * 41) % 3000).collect();
    let req = request_default(prompt, 12);
    let (plain, _) = gen_stats(&mk(0), &req);
    let (drafted, st) = gen_stats(&mk(3), &req);
    eprintln!(
        "MTP on the real pack: proposed {}, accepted {}; text equal: {}",
        st.draft_proposed,
        st.draft_accepted,
        plain == drafted
    );
    assert_eq!(plain, drafted, "MTP drafts must not change the text");
}

/// The f32 KV bytes one cell takes on the synthetic qwen3moe file: 2 layers, 2 KV heads of 64 values, keys and values.
const HIP_CELL_F32: u64 = 2 * 2 * 2 * 64 * 4;

// covers S23-R018
/// `kv_bytes` on HIP: with every layer on the device the device holds the CPU engine's cells in every KV format (the
/// bytes per cell the CPU store counts), and a window of 4 cells keeps the newest 4 on the device and every cell in the
/// host mirror.
#[test]
fn the_hip_kv_bytes_are_the_cpu_cells_in_each_format_and_split_by_place() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let ids = vec![5, 17, 3, 90];
    let mut f32_pos = None;
    for fmt in [
        KvFormat::F32,
        KvFormat::F16,
        KvFormat::Int8,
        KvFormat::Q4,
        KvFormat::K8V4,
    ] {
        let cpu = strata_server::cpu::CpuEngine::open_lazy(&path, "cpu", 64)
            .expect("cpu engine")
            .with_kv(fmt);
        let (_, want) = gen_stats(&cpu, &request_default(ids.clone(), 5));
        let cpu_bytes = want.steps.kv_host_bytes.expect("the CPU engine's cells");
        if fmt == KvFormat::F32 {
            assert_eq!(cpu_bytes % HIP_CELL_F32, 0, "whole f32 cells");
            f32_pos = Some(cpu_bytes / HIP_CELL_F32);
        }
        let hip = HipEngine::open_full(&path, "hip", 64, 0, None, None, None, fmt, None)
            .expect("hip engine")
            .with_options(HipOptions::default());
        let (_, s) = gen_stats(&hip, &request_default(ids.clone(), 5));
        assert_eq!(
            s.steps.kv_device_bytes,
            Some(cpu_bytes),
            "{fmt:?}: every cell on the device"
        );
        assert_eq!(
            s.steps.kv_host_bytes, None,
            "{fmt:?}: no window, no CPU layer"
        );
    }
    let pos = f32_pos.expect("the f32 run");
    let hip = HipEngine::open_full(
        &path,
        "hip",
        64,
        0,
        None,
        None,
        Some(4),
        KvFormat::F32,
        None,
    )
    .expect("hip engine")
    .with_options(HipOptions::default());
    let (_, s) = gen_stats(&hip, &request_default(ids, 5));
    assert_eq!(
        s.steps.kv_device_bytes,
        Some(pos.min(4) * HIP_CELL_F32),
        "the ring holds the newest 4 cells"
    );
    assert_eq!(
        s.steps.kv_host_bytes,
        Some(pos * HIP_CELL_F32),
        "the host mirror holds every cell"
    );
}

// covers S23-R014
/// A HIP reuse from a `strata_prefix` pin's saved session reports the `checkpoint` kind, on the dense family and on the
/// recurrent ones; a reuse of the live sequence does not.
#[test]
fn the_hip_checkpoint_kind_follows_the_snapshot_that_served_the_reuse() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let dense = model_file(dir.path(), Family::Qwen3Moe, 71);
    let mut files = vec![("qwen3moe", dense)];
    files.extend(recurrent_files(dir.path()));
    for (name, path) in files {
        let engine = fresh(&path, HipOptions::default());
        let mut pinned = request_default(vec![5, 17, 3, 90, 41], 3);
        pinned.pin = Some(3);
        let (_, s) = gen_stats(&engine, &pinned);
        assert_eq!(
            s.steps.reused_checkpoint,
            Some(0),
            "{name}: nothing to reuse yet"
        );
        gen_stats(&engine, &request_default(vec![60, 61, 62, 63], 3)); // replaces the live sequence
        let (_, s) = gen_stats(&engine, &request_default(vec![5, 17, 3, 8, 9, 10], 4));
        assert_eq!(s.cached_tokens, 3, "{name}: the pin is restored");
        assert_eq!(
            s.steps.reused_checkpoint,
            Some(3),
            "{name}: a pin is a checkpoint"
        );
    }
}

// covers S19-R117
#[test]
fn auto_chooses_the_hip_engine_first_when_a_device_opens() {
    use strata_server::device::{Choice, DeviceKind, DeviceRequest, Probe, choose};
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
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
        kv: KvFormat::F32,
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
        vram_governor: None,
        mtp_tuning: Default::default(),
        before_load: &hook,
        lazy: false,
    };
    match choose(&req, Probe::Real) {
        Ok(Choice::Device {
            engine,
            summary,
            skipped,
        }) => {
            assert!(summary.starts_with("HIP "), "{summary}");
            assert!(skipped.is_empty(), "nothing was skipped before HIP");
            assert!(engine.is_loaded());
        }
        Ok(Choice::Cpu { reason, skipped }) => {
            panic!("auto should pick HIP, got a fallback: {reason:?} {skipped:?}")
        }
        Err(r) => panic!("auto never refuses to start: {r}"),
    }
}

// covers S13-R005
#[test]
fn lazy_load_starts_the_hip_engine_unloaded_and_the_first_request_loads_it() {
    use strata_server::device::{Choice, DeviceKind, DeviceRequest, Probe, choose};
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = model_file(dir.path(), Family::Qwen3Moe, 71);
    let marker = dir.path().join("hook-ran");
    let hook = vec!["touch".to_owned(), marker.display().to_string()];
    let req = DeviceRequest {
        kind: DeviceKind::Hip,
        path: &path,
        name: "m",
        context: 64,
        vram_reserve_mib: 700,
        vram_budget_mib: None,
        lookup_draft: 0,
        mtp_path: None,
        kv: KvFormat::F32,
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
        vram_governor: None,
        mtp_tuning: Default::default(),
        before_load: &hook,
        lazy: true,
    };
    let Ok(Choice::Device { engine, .. }) = choose(&req, Probe::Real) else {
        panic!("the lazy HIP choice must build an engine");
    };
    assert!(!engine.is_loaded(), "lazy_load: no device load at start");
    assert!(
        !marker.exists(),
        "lazy_load: before_load waits for the load"
    );
    let cpu =
        strata_server::cpu::CpuEngine::open_lazy(&path, "cpu-synthetic", 64).expect("cpu engine");
    let r = request_default(vec![5, 17, 3, 90], 6);
    let (got, _) = run(engine.as_ref(), &r);
    assert!(engine.is_loaded(), "the first request loads the model");
    assert!(marker.exists(), "before_load ran at the first load");
    assert_eq!(
        got,
        run(&cpu, &r).0,
        "text after a lazy load matches the CPU engine"
    );
    assert!(engine.unload());
    assert!(!engine.is_loaded());
}

// covers S05-R014
#[test]
fn the_device_top_k_gives_the_full_rows_text_through_sessions_and_slots() {
    if !strata_hip::Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let (name, path) = recurrent_files(dir.path())
        .into_iter()
        .find(|(n, _)| *n == "qwen4exp")
        .expect("the qwen4exp fixture");
    let mk = |off: bool| {
        HipEngine::open(&path, name, 64)
            .expect("hip engine")
            .with_options(HipOptions {
                no_device_topk: off,
                ..HipOptions::default()
            })
    };
    for greedy in [true, false] {
        let req = |ids: Vec<u32>, n: usize| {
            if greedy {
                common::generation::request_greedy(ids, n)
            } else {
                let mut r = request_default(ids, n);
                r.sampling.seed = 1234;
                r
            }
        };
        // the same request sequence on both engines: a reply, a follow-up on the live state, an unrelated request,
        // the follow-up again (restored from the saved session), then a slot round trip into a fresh engine
        let script = |engine: &HipEngine, slot: &std::path::Path| {
            let mut out = Vec::new();
            let (g1, _) = gen_stats(engine, &req(vec![5, 17, 3, 90], 6));
            let mut ids = vec![5, 17, 3, 90];
            ids.extend(&g1);
            ids.extend([7, 11]);
            let (g2, s2) = gen_stats(engine, &req(ids.clone(), 6));
            assert!(
                s2.cached_tokens >= 4,
                "greedy {greedy}: cached {}",
                s2.cached_tokens
            );
            let (g3, _) = gen_stats(engine, &req(vec![200, 201, 202], 4));
            let (g4, s4) = gen_stats(engine, &req(ids.clone(), 6));
            assert!(
                s4.cached_tokens >= 4,
                "greedy {greedy}: restored {}",
                s4.cached_tokens
            );
            engine.slot_save(slot).expect("save");
            let fresh = mk(true);
            fresh.slot_restore(slot).expect("restore");
            let mut more = ids;
            more.extend(&g4);
            more.extend([33]);
            let (g5, s5) = gen_stats(&fresh, &req(more, 5));
            assert!(s5.cached_tokens > 0);
            out.extend([g1, g2, g3, g4, g5]);
            out
        };
        let on = script(&mk(false), &dir.path().join(format!("on-{greedy}.slot")));
        let off = script(&mk(true), &dir.path().join(format!("off-{greedy}.slot")));
        assert_eq!(
            on, off,
            "greedy {greedy}: the device top-K changed the text"
        );
        assert!(on.iter().all(|g| !g.is_empty()));
    }
}
