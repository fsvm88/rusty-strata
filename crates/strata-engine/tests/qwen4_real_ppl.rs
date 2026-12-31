//! Developer measurement: teacher-forced perplexity of a real Qwen4-35B-A3B file on the CPU engine (no spec requirement).
//!
//! The device `strata kld --perplexity` path refuses this model's layer-split plan (`chunk_ok`), so the CPU engine scores it.
//! Gated and ignored: `STRATA_QWEN4_MODEL` (first shard), `STRATA_QWEN4_VOCAB` (a GGUF with the tokenizer keys, e.g.
//! `qwen4_vocab.gguf`), `STRATA_PPL_TEXT` (a text file), optional `STRATA_PPL_TOKENS` (token cap, default 2048) and
//! `STRATA_PPL_SKIP` (leading positions left out, default 0). Prints `PPL positions=N mean_nll=X ppl=Y`.
//! It is a narrow check (one text, one run), not a benchmark: compare two files only on the same text and token cap.
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

/// Negative log-likelihood (nats) of `target` under the softmax of `row`.
fn nll(row: &[f32], target: usize) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = row.iter().map(|&v| (f64::from(v) - max).exp()).sum();
    max + sum.ln() - f64::from(row[target])
}

#[test]
fn nll_of_a_uniform_row_is_ln_vocab() {
    assert!((nll(&[0.25f32; 16], 5) - 16f64.ln()).abs() < 1e-12);
}

#[test]
#[ignore = "developer measurement; needs the real model, vocabulary and text"]
fn real_perplexity() {
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(model), Some(vocab), Some(text)) = (
        var("STRATA_QWEN4_MODEL"),
        var("STRATA_QWEN4_VOCAB"),
        var("STRATA_PPL_TEXT"),
    ) else {
        return eprintln!(
            "SKIP: STRATA_QWEN4_MODEL / STRATA_QWEN4_VOCAB / STRATA_PPL_TEXT not set"
        );
    };
    let num = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .map_or(d, |v| v.parse().expect("a number"))
    };
    let (cap, skip) = (num("STRATA_PPL_TOKENS", 2048), num("STRATA_PPL_SKIP", 0));
    let tok = Tokenizer::from_gguf(&GgufSet::open(&vocab).unwrap()).unwrap();
    let mut ids = Vec::new();
    if let Some(b) = tok.add_bos_id() {
        ids.push(b);
    }
    ids.extend(
        tok.encode(&std::fs::read_to_string(text).unwrap(), false)
            .unwrap(),
    );
    ids.truncate(cap);
    assert!(ids.len() > skip + 1, "text too short");
    let set = GgufSet::open(&model).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let mut st = m.new_state();
    let (mut sum, mut n) = (0f64, 0u64);
    let started = std::time::Instant::now();
    for i in 0..ids.len() - 1 {
        let row = m.forward(&mut st, ids[i], None).unwrap();
        if i >= skip {
            let v = nll(&row, ids[i + 1] as usize);
            assert!(v.is_finite(), "non-finite NLL at position {i}");
            sum += v;
            n += 1;
        }
        if i % 256 == 255 {
            eprintln!(
                "pos {} running ppl {:.4} ({:.0} s)",
                i + 1,
                (sum / n.max(1) as f64).exp(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    let mean = sum / n as f64;
    println!("PPL positions={n} mean_nll={mean:.6} ppl={:.4}", mean.exp());
}
