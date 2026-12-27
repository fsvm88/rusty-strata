//! The bodies the CPU-engine architecture tests share (S17b to S17f): the tiny fixtures' tokenizer keys, the greedy loop of the
//! engine alone, and the serve, MTP-refusal and session round-trip checks. Each architecture's test file keeps its own `#[test]`
//! functions and passes in the model and the expected strings.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use strata_gguf::Value;
use strata_server::cpu::CpuEngine;
use strata_server::engine::Engine;

use super::generation::{PROMPT, greedy};

/// The tokenizer and chat template keys every tiny fixture carries (the CPU engine needs both), as `tiny_*_with` takes them.
pub fn tokenizer_extra() -> Vec<(&'static str, Value)> {
    let tokens: Vec<Value> = ["a", "b", "ab", "<unused>"]
        .iter()
        .map(|t| Value::Str((*t).into()))
        .collect();
    vec![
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
    ]
}

/// The tokenizer and chat template keys every tiny fixture carries (the CPU engine needs both).
pub fn tokenizer_meta() -> Vec<(String, Value)> {
    tokenizer_extra()
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect()
}

/// Writes a fixture to `<temp dir>/<stem>-<pid>.gguf` and returns its path.
pub fn write_fixture(stem: &str, bytes: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("{stem}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// The tiny qwen4exp fixture bytes with the shared tokenizer and chat template.
pub fn qwen4_bytes() -> Vec<u8> {
    strata_testkit::tiny_qwen4_with(11, &tokenizer_extra())
}

/// Writes [`qwen4_bytes`] to `<temp dir>/<stem>-<pid>.gguf` and returns its path.
pub fn qwen4_fixture(stem: &str) -> PathBuf {
    write_fixture(stem, &qwen4_bytes())
}

/// The greedy continuation of `prompt` computed by a model's own loop: `prefill` runs the prompt, then `step` feeds each chosen
/// token (no server, no cache, no chunking beyond the prompt). Ties go to the lowest index.
pub fn greedy_run<M, S>(
    m: &M,
    st: &mut S,
    prompt: &[u32],
    n: usize,
    prefill: impl Fn(&M, &mut S, &[u32]) -> Vec<f32>,
    step: impl Fn(&M, &mut S, u32) -> Vec<f32>,
) -> Vec<u32> {
    let mut logits = prefill(m, st, prompt);
    let mut out = Vec::new();
    for _ in 0..n {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        out.push(best as u32);
        logits = step(m, st, best as u32);
    }
    out
}

/// `serve_generates_the_engine_greedy_tokens`: the server's greedy reply to the fixture prompt equals the engine's own loop.
pub fn serve_generates_engine_greedy(
    path: &Path,
    engine_greedy: impl Fn(&Path, usize) -> Vec<u32>,
) {
    let e = CpuEngine::open_lazy(path, "m", 1024).unwrap();
    let mut out = Vec::new();
    e.generate(
        &greedy(6, PROMPT.to_vec()),
        &AtomicBool::new(false),
        &mut |t| out.push(t),
    )
    .unwrap();
    let want = engine_greedy(path, 6);
    std::fs::remove_file(path).unwrap();
    assert_eq!(out.len(), 6, "the fixture must generate a full reply");
    assert_eq!(out, want);
}

/// `mtp_is_refused_for_<arch>_with_a_message`: `--mtp` is refused, and the message names every string in `must_contain`.
pub fn refuses_mtp(path: &Path, arch: &str, must_contain: &[&str]) {
    let e = CpuEngine::open_lazy(path, "m", 1024).unwrap();
    let mtp_msg = match e.with_mtp(path) {
        Err(err) => err.to_string(),
        Ok(_) => panic!("--mtp must be refused for {arch}"),
    };
    std::fs::remove_file(path).unwrap();
    assert!(
        must_contain.iter().all(|s| mtp_msg.contains(s)),
        "{mtp_msg}"
    );
}

/// `a_session_saves_and_restores_through_the_cpu_engine`: a session saved by one engine is restored into a second, which serves the
/// same prompt from the restored state; its reply equals the engine's own loop. Slot files are named `<prefix>-slot-<pid>.bin`.
pub fn saves_and_restores_through_the_cpu_engine(
    prefix: &str,
    path: &Path,
    engine_greedy: impl Fn(&Path, usize) -> Vec<u32>,
) {
    let e = CpuEngine::open_lazy(path, "m", 1024).unwrap();
    e.generate(
        &greedy(2, PROMPT.to_vec()),
        &AtomicBool::new(false),
        &mut |_| {},
    )
    .unwrap();
    let slot = std::env::temp_dir().join(format!("{prefix}-slot-{}.bin", std::process::id()));
    let saved = e.slot_save(&slot).expect("the session must save");
    assert_eq!(saved.tokens, PROMPT.len());
    assert_eq!(std::fs::metadata(&slot).unwrap().len(), saved.bytes);
    // a second engine restores the file, and serving the same prompt from the restored state produces the same tokens
    let e2 = CpuEngine::open_lazy(path, "m", 1024).unwrap();
    let restored = e2.slot_restore(&slot).expect("the session must restore");
    assert_eq!(restored.tokens, saved.tokens);
    assert_eq!(restored.bytes, saved.bytes);
    assert_eq!(restored.bytes, std::fs::metadata(&slot).unwrap().len());
    let mut out = Vec::new();
    e2.generate(
        &greedy(2, PROMPT.to_vec()),
        &AtomicBool::new(false),
        &mut |t| out.push(t),
    )
    .unwrap();
    assert_eq!(out, engine_greedy(path, 2));
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(&slot).unwrap();
}
