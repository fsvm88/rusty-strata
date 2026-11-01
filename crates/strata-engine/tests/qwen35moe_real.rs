//! A real `qwen35moe` file on the reference CPU engine (spec S04, S09-R001, S10-R004/R006, S17).
//!
//! `qwen35moe` is the M1 target architecture (S17-R004), but until now its engine had only ever run on synthetic files:
//! the layer-level oracle (`qwen35moe_oracle.rs`) needs a llama.cpp dump, which this machine has no build for, and no test
//! loaded a real file. This one does, and it asserts the properties that hold without a reference implementation:
//!
//! * the file loads and its metadata is what the architecture expects;
//! * real text survives `encode` -> `decode`;
//! * the prompt is read twice from a fresh state with identical logits (determinism);
//! * a chunk read is bit-identical to feeding the same tokens one at a time (S09-R001);
//! * a session saved through a slot file, with the model dropped and reloaded, resumes bit-for-bit (S10-R004/R006);
//! * every logit is finite, and the greedy continuation is the same after the reload.
//!
//! It makes **no parity claim**: there is no llama.cpp reference for this file on this machine (S17-R004's oracle
//! requirement is open for it). Run by hand in release, one file at a time:
//!
//! ```text
//! STRATA_REAL_QWEN35=~/src/strata-eval/baseline/Qwen3.6-35B-A3B-UD-IQ2_M.gguf \
//!     cargo test --release -p strata-engine --test qwen35moe_real -- --ignored --nocapture
//! ```
#![allow(missing_docs)]

use std::path::{Path, PathBuf};

use strata_engine::model::Qwen35Moe;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

/// The continuation length compared after the reload.
const NEXT: usize = 4;

fn real_path(test: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("STRATA_REAL_QWEN35") {
        Some(PathBuf::from(p))
    } else {
        eprintln!("SKIP {test}: STRATA_REAL_QWEN35 is not set");
        None
    }
}

fn open(path: &Path) -> GgufSet {
    let set = GgufSet::open(path).expect("open the real file");
    set.check_complete().expect("the file is complete");
    set
}

/// The greedy continuation of `n` tokens, feeding the chosen token back each time.
fn greedy(mut logits: Vec<f32>, n: usize, mut step: impl FnMut(u32) -> Vec<f32>) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut best = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        out.push(best as u32);
        logits = step(best as u32);
    }
    out
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

// covers S04-R010
// covers S09-R001
// covers S10-R004
// covers S10-R006
#[test]
#[ignore = "real file: set STRATA_REAL_QWEN35; run by hand, release"]
fn real_qwen35moe_file_runs_the_reference_engine() {
    let Some(path) = real_path("real_qwen35moe_file_runs_the_reference_engine") else {
        return;
    };
    let set = open(&path);
    let tok = Tokenizer::from_gguf(&set).expect("the real tokenizer");
    println!(
        "file: {}, vocab {}, id {}",
        path.display(),
        tok.vocab_size(),
        set.model_id()
    );

    // Real text round trip through the real vocabulary.
    for text in [
        "The capital of France is",
        "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.",
        "Water boils at 100 °C, übrigens.",
    ] {
        let ids = tok.encode(text, false).expect("encode");
        let back = tok.decode(&ids).expect("decode");
        assert_eq!(back, text, "round trip of {text:?}");
        println!("tokenizer: {text:?} -> {} ids -> {back:?}", ids.len());
    }

    let prompt: Vec<u32> = tok
        .encode("The capital of France is", false)
        .expect("encode the prompt");
    assert!(!prompt.is_empty());

    // The engine.
    let t0 = std::time::Instant::now();
    let m = Qwen35Moe::load(&set).expect("load qwen35moe");
    let load_s = t0.elapsed().as_secs_f64();
    println!("engine: loaded in {load_s:.1} s");

    // Determinism: a fresh state reads the same prompt to the same logits, bit for bit.
    let mut st_a = m.new_state();
    let t0 = std::time::Instant::now();
    let logits_a = m
        .forward_batch(&mut st_a, &prompt)
        .expect("read the prompt");
    let read_s = t0.elapsed().as_secs_f64();
    println!(
        "engine: {} prompt tokens in {read_s:.2} s ({:.2} tok/s), {} logits",
        prompt.len(),
        prompt.len() as f64 / read_s,
        logits_a.len()
    );
    assert!(logits_a.iter().all(|v| v.is_finite()), "logits are finite");
    let mut st_b = m.new_state();
    let logits_b = m
        .forward_batch(&mut st_b, &prompt)
        .expect("read the prompt again");
    assert_eq!(
        bits(&logits_a),
        bits(&logits_b),
        "the prompt is deterministic"
    );

    // A chunk read equals the token-by-token read (S09-R001), bit for bit.
    let mut st_c = m.new_state();
    let mut logits_c = Vec::new();
    for &t in &prompt {
        logits_c = m.forward(&mut st_c, t, None).expect("one token");
    }
    assert_eq!(
        bits(&logits_a),
        bits(&logits_c),
        "chunk read equals the token-by-token read"
    );
    println!("engine: chunk read bit-identical to the token-by-token read");

    // The slot round trip: save, drop the model, reload, restore, continue.
    let id = set.model_id().to_string();
    let slot_path = std::env::temp_dir().join(format!(
        "strata-real-qwen35-slot-{}.bin",
        std::process::id()
    ));
    // The slot is encoded from the state as it stands after the prompt; the continuation below advances it.
    let bytes = Slot::encode_qwen35(&id, &prompt, &st_a, &logits_a);
    std::fs::write(&slot_path, &bytes).expect("write the slot");
    let want = greedy(logits_a.clone(), NEXT, |t| {
        m.forward(&mut st_a, t, None).expect("continue")
    });
    println!(
        "slot: {} tokens, {} KiB, continuation {:?}",
        prompt.len(),
        bytes.len() / 1024,
        want
    );
    drop(m);
    drop(set);

    let set = open(&path);
    let m = Qwen35Moe::load(&set).expect("load qwen35moe again");
    let back = Slot::decode(&bytes, &id).expect("decode the slot");
    assert_eq!(back.ids, prompt);
    let logits = back.logits.clone();
    let mut st = back.into_qwen35(&m).expect("bind the slot to the model");
    assert_eq!(
        Slot::encode_qwen35(&id, &prompt, &st, &logits),
        bytes,
        "the restored state re-encodes to the same bytes"
    );
    let first = want[0];
    let logits = m.forward(&mut st, first, None).expect("first continuation");
    let got = greedy(logits, NEXT - 1, |t| {
        m.forward(&mut st, t, None).expect("continue")
    });
    let mut got_all = vec![first];
    got_all.extend(got);
    assert_eq!(got_all, want, "the restored session resumes identically");
    println!("slot: continuation {want:?} equal after the reload");
    drop(m);
    drop(set);
    std::fs::remove_file(&slot_path).expect("remove the slot");
}
