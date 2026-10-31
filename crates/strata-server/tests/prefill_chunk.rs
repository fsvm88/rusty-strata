//! Prefill chunk size as a runtime setting (spec S09-R002), progress and cancellation between chunks (S09-R004), and
//! the out-of-memory retry at half size (S09-R006).
#![allow(missing_docs)]

// the tiny random qwen4exp fixture from the engine tests (included from its file, not copied; tokenizer keys added
// through its `extra` hook)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use strata_engine::sampler::SamplerParams;
use strata_gguf::Value;
use strata_server::cpu::{
    CpuEngine, DEFAULT_PREFILL_CHUNK, OutOfMemory, PrefillProbe, parse_prefill,
};
use strata_server::engine::{Engine, EngineError, Finish, GenRequest, GenStats, Prefill};

// covers S09-R002
#[test]
fn prefill_setting_parses_auto_and_whole_numbers_and_rejects_the_rest() {
    assert_eq!(parse_prefill("auto"), Ok(DEFAULT_PREFILL_CHUNK));
    assert_eq!(parse_prefill(" AUTO "), Ok(DEFAULT_PREFILL_CHUNK));
    assert_eq!(DEFAULT_PREFILL_CHUNK, 64);
    assert_eq!(parse_prefill("1"), Ok(1));
    assert_eq!(parse_prefill("512"), Ok(512));
    for zero in ["0", "00"] {
        let e = parse_prefill(zero).expect_err(zero);
        assert!(e.contains("at least 1"), "{e}");
    }
    for garbage in ["", "-3", "2.5", "64k", "fast", "autos"] {
        let e = parse_prefill(garbage).expect_err(garbage);
        assert!(e.contains("auto or a whole number"), "{garbage}: {e}");
    }
}

fn greedy(max_new: usize, ids: Vec<u32>) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(Prefill::default()),
        pin: None,
        checkpoint: true,
    }
}

/// Writes the tiny qwen4exp fixture (with tokenizer and chat template) to a file unique to `tag`.
fn fixture(tag: &str) -> PathBuf {
    // the fixture has no tokenizer or template; the CPU engine needs both to load
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    let bytes = common::tiny_qwen4_with(
        11,
        &[
            ("tokenizer.ggml.model", Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Value::Str("qwen35".into())),
            ("tokenizer.ggml.tokens", Value::Array(tokens)),
            (
                "tokenizer.ggml.merges",
                Value::Array(vec![Value::Str("a b".into())]),
            ),
            (
                "tokenizer.chat_template",
                Value::Str("{% for m in messages %}{{ m['content'] }}{% endfor %}".into()),
            ),
        ],
    );
    let path =
        std::env::temp_dir().join(format!("strata-prefill-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// A 40-token prompt: five passes at chunk 8.
fn prompt() -> Vec<u32> {
    (0..40u32)
        .map(|i| (i * 37 + 5) % common::N_VOCAB as u32)
        .collect()
}

/// Generates from a fresh engine at `chunk`, with `probe` if given.
fn run(path: &Path, chunk: usize, probe: Option<PrefillProbe>) -> (Vec<u32>, GenRequest) {
    let mut e = CpuEngine::open_lazy(path, "m", 1024)
        .unwrap()
        .with_prefill(chunk);
    if let Some(p) = probe {
        e = e.with_prefill_probe(p);
    }
    let req = greedy(8, prompt());
    let mut out = Vec::new();
    e.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
        .unwrap();
    (out, req)
}

// covers S09-R002
#[test]
fn a_request_gives_identical_tokens_for_chunk_sizes_1_and_64() {
    // Its dense-exact window is indexer_top_k - 1 = 63 cells (no compress ratios), so prompt + reply stay under that:
    // chunk 1 is 40 passes, chunk 64 is one pass. Multi-pass chunking is covered by synthetic4.rs.
    let path = fixture("chunk");
    let run_chunk = |chunk: usize| {
        let e = CpuEngine::open_lazy(&path, "m", 1024)
            .unwrap()
            .with_prefill(chunk);
        let req = greedy(8, prompt());
        let mut out = Vec::new();
        e.generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
            .unwrap();
        (out, req.progress.load(Ordering::Relaxed))
    };
    let (one, passes_1) = run_chunk(1);
    let (sixty_four, passes_64) = run_chunk(64);
    std::fs::remove_file(&path).unwrap();
    assert!(
        !one.is_empty(),
        "the fixture must generate something to compare"
    );
    assert_eq!(one, sixty_four, "chunk size must not change the text");
    // the setting is in effect: chunk 1 reports one progress step per prompt token, chunk 64 only one for the prompt
    assert!(passes_1 >= 40, "chunk 1 progress {passes_1}");
    assert!(passes_64 < 40, "chunk 64 progress {passes_64}");
}

// covers S09-R004
#[test]
fn progress_is_strictly_increasing_one_report_per_chunk_and_ends_at_the_prompt_length() {
    let path = fixture("progress");
    // what the probe sees before each pass: (tokens done as passed in, chunk length, Prefill.processed)
    let seen: Arc<Mutex<Vec<(usize, usize, usize)>>> = Arc::new(Mutex::new(Vec::new()));
    let req = greedy(4, prompt());
    let (sink, prefill) = (seen.clone(), req.prefill.clone());
    let e = CpuEngine::open_lazy(&path, "m", 1024)
        .unwrap()
        .with_prefill(8)
        .with_prefill_probe(Arc::new(move |done, chunk: &[u32]| {
            let reported = prefill.processed.load(Ordering::Relaxed);
            sink.lock().unwrap().push((done, chunk.len(), reported));
            Ok(())
        }));
    e.generate(&req, &AtomicBool::new(false), &mut |_| {})
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(
        seen.len(),
        5,
        "40 tokens at 8 per pass is five passes: {seen:?}"
    );
    assert!(seen.iter().all(|&(_, len, _)| len == 8), "{seen:?}");
    // each pass starts where the previous one ended, and the report matches
    assert!(
        seen.iter().all(|&(done, _, reported)| done == reported),
        "{seen:?}"
    );
    // the reports before each pass, then the final one after the last pass
    let mut reports: Vec<usize> = seen.iter().map(|&(_, _, r)| r).collect();
    reports.push(req.prefill.processed.load(Ordering::Relaxed));
    assert_eq!(reports, vec![0, 8, 16, 24, 32, 40]);
    assert!(reports.windows(2).all(|w| w[0] < w[1]), "{reports:?}");
    assert_eq!(req.prefill.total.load(Ordering::Relaxed), 40);
    assert_eq!(req.prefill.cached.load(Ordering::Relaxed), 0);
}

// covers S09-R004
#[test]
fn cancel_set_during_prefill_stops_before_the_remaining_chunks() {
    let path = fixture("cancel");
    let cancel = Arc::new(AtomicBool::new(false));
    let passes = Arc::new(AtomicUsize::new(0));
    let (flag, count) = (cancel.clone(), passes.clone());
    let e = CpuEngine::open_lazy(&path, "m", 1024)
        .unwrap()
        .with_prefill(8)
        .with_prefill_probe(Arc::new(move |_, _| {
            // the second of five passes raises the flag; that pass still runs, the next one must not
            if count.fetch_add(1, Ordering::SeqCst) == 1 {
                flag.store(true, Ordering::Relaxed);
            }
            Ok(())
        }));
    let req = greedy(8, prompt());
    let stats: GenStats = e
        .generate(&req, &cancel, &mut |_| panic!("no token after cancel"))
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(stats.finish, Finish::Cancelled);
    assert_eq!(stats.completion_tokens, 0);
    assert_eq!(passes.load(Ordering::SeqCst), 2, "chunks 3-5 must not run");
    assert_eq!(req.prefill.processed.load(Ordering::Relaxed), 16);
}

// covers S09-R006
#[test]
fn an_out_of_memory_pass_retries_at_half_size_and_gives_the_same_text() {
    let path = fixture("oom");
    let (plain, _) = run(&path, 8, None);
    // chunks longer than 4 tokens run out of memory; the rest fit
    let sizes: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
    let log = sizes.clone();
    let (faulty, _) = run(
        &path,
        8,
        Some(Arc::new(move |_, chunk: &[u32]| {
            log.lock().unwrap().push(chunk.len());
            if chunk.len() > 4 {
                Err(OutOfMemory)
            } else {
                Ok(())
            }
        })),
    );
    std::fs::remove_file(&path).unwrap();
    assert!(
        !plain.is_empty(),
        "the fixture must generate something to compare"
    );
    assert_eq!(faulty, plain, "the retry must not change the text");
    let sizes = sizes.lock().unwrap();
    // one failed pass of 8, then the same tokens at 4, and 4 stays in effect for the rest of the prompt
    assert_eq!(sizes[0], 8);
    assert_eq!(sizes[1], 4);
    assert_eq!(sizes.len(), 1 + 10, "{sizes:?}");
    assert!(sizes[1..].iter().all(|&n| n == 4), "{sizes:?}");
}

// covers S09-R006
#[test]
fn out_of_memory_at_one_token_is_an_error_not_a_retry_loop() {
    let path = fixture("oom-all");
    let sizes: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
    let log = sizes.clone();
    let e = CpuEngine::open_lazy(&path, "m", 1024)
        .unwrap()
        .with_prefill(8)
        .with_prefill_probe(Arc::new(move |_, chunk: &[u32]| {
            log.lock().unwrap().push(chunk.len());
            Err(OutOfMemory)
        }));
    let req = greedy(8, prompt());
    let result = e.generate(&req, &AtomicBool::new(false), &mut |_| {});
    std::fs::remove_file(&path).unwrap();
    let Err(EngineError::Failed(msg)) = result else {
        panic!("every pass out of memory must fail the request");
    };
    assert!(msg.contains("out of memory"), "{msg}");
    assert_eq!(*sizes.lock().unwrap(), vec![8, 4, 2, 1]);
}
