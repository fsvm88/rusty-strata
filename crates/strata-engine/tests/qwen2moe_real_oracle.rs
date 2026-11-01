//! The real `qwen2moe` file against llama.cpp (spec S17c-R011, ADR 0005). This is the check S17c listed as missing: the
//! architecture had only synthetic fixtures because no loadable real file was on this machine.
//!
//! The reference is computed by hand with the oracle harness (`tools/oracle/README.md` section 9) on
//! `Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf`, the first real file that exercises the **Q2_K and Q3_K** weight types (it was a
//! Q2_K/Q3_K/IQ4_NL/Q6_K/F32 mix, so it only loaded once type 11 was supported):
//!
//! ```text
//! "$SCRATCH/oracle/oracle_qwen3moe" /data/rusty-strata-models/Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf \
//!     760 6511 314 9338 369 > "$SCRATCH/qwen2moe_real.logits"
//! STRATA_REAL_QWEN2MOE=/data/rusty-strata-models/Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf \
//!     STRATA_LLAMA_LOGITS="$SCRATCH/qwen2moe_real.logits" \
//!     cargo test --release -p strata-engine --test qwen2moe_real_oracle -- --ignored --nocapture
//! ```
//!
//! The oracle harness pins the configuration the engine reproduces: CPU, one thread, F32 K/V, flash attention off, all
//! tokens in one batch. The comparison is relative, as in `qwen3moe_real_oracle.rs`, against the model's own float-order
//! sensitivity measured by the same test, because two quantised implementations cannot be bit-equal.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_engine::attention::KvFormat;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_gguf::GgufSet;

/// The oracle prompt ids (the same five as the other real-file oracles; all are inside this vocabulary).
const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];

/// The relative bound on every logit, as a multiple of the model's own float-order sensitivity (S19-R083 (c)'s
/// construction).
const NOISE_FACTOR: f64 = 2.0;

/// The relative perturbations of every layer input that measure that sensitivity.
const NOISE_EPS: [f64; 3] = [1e-7, 1e-6, 1e-5];

/// A tiny deterministic xorshift generator (`u` in `[-1, 1)`).
struct XorShift(u64);

impl XorShift {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
}

fn env_path(var: &str, test: &str) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(var) {
        Some(PathBuf::from(p))
    } else {
        eprintln!("SKIP {test}: {var} is not set");
        None
    }
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

// covers S17c-R011
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_QWEN2MOE and STRATA_LLAMA_LOGITS; run by hand, release"]
fn real_qwen2moe_logits_match_llama_cpp() {
    let test = "real_qwen2moe_logits_match_llama_cpp";
    let Some(model) = env_path("STRATA_REAL_QWEN2MOE", test) else {
        return;
    };
    let Some(logits_path) = env_path("STRATA_LLAMA_LOGITS", test) else {
        return;
    };

    let text = std::fs::read_to_string(&logits_path).expect("the oracle's logits file");
    let want: Vec<Vec<f32>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|x| x.parse::<f32>().expect("oracle logit"))
                .collect()
        })
        .collect();
    assert_eq!(want.len(), PROMPT.len(), "one oracle row per prompt token");

    let set = GgufSet::open(&model).expect("open the real file");
    set.check_complete().expect("the file is complete");
    let m = Qwen2Moe::load(&set).expect("load qwen2moe");
    let mut st = m.new_state_with(KvFormat::F32);
    let rows = m
        .forward_batch_all(&mut st, &PROMPT)
        .expect("read the prompt");
    let n_vocab = want[0].len();
    assert_eq!(rows.len(), PROMPT.len() * n_vocab, "one row per token");

    // The model's own float-order sensitivity, on the same prompt.
    let mut noise_worst = (0f64, String::new());
    for &eps in &NOISE_EPS {
        let mut rng = XorShift(0x5eed_1234_abcd_ef01);
        let mut st = m.new_state_with(KvFormat::F32);
        let mut noise = Vec::with_capacity(PROMPT.len() * n_vocab);
        for (i, &tok) in PROMPT.iter().enumerate() {
            let mut hidden = m.embed(tok).expect("embed");
            for il in 0..m.hp.n_layer {
                for v in hidden.iter_mut() {
                    *v *= (1.0 + eps * rng.next_f64()) as f32;
                }
                hidden = m
                    .forward_layers(&mut st, hidden, il..il + 1, i as u32)
                    .expect("one layer");
            }
            noise.extend(m.head(&hidden).expect("head"));
        }
        let mut worst_eps = (0f64, 0usize);
        for i in 0..PROMPT.len() {
            let clean = &rows[i * n_vocab..(i + 1) * n_vocab];
            let noisy = &noise[i * n_vocab..(i + 1) * n_vocab];
            let scale = f64::from(clean.iter().fold(0f32, |a, &b| a.max(b.abs())));
            for (&c, &n) in clean.iter().zip(noisy) {
                let e = f64::from((c - n).abs()) / scale.max(1e-30);
                if e > worst_eps.0 {
                    worst_eps = (e, i);
                }
            }
        }
        println!(
            "noise floor: a {eps:.0e} relative nudge of every layer input moves the logits by up to {:.3e} (token {})",
            worst_eps.0, worst_eps.1
        );
        if worst_eps.0 > noise_worst.0 {
            noise_worst = (worst_eps.0, format!("{eps:.0e}, token {}", worst_eps.1));
        }
    }
    println!(
        "noise floor used: {:.3e} ({})",
        noise_worst.0, noise_worst.1
    );

    let mut worst = (0f64, 0usize);
    let mut mismatched = Vec::new();
    for (i, w) in want.iter().enumerate() {
        assert_eq!(w.len(), n_vocab, "row {i} has {} logits", w.len());
        let got = &rows[i * n_vocab..(i + 1) * n_vocab];
        let scale = f64::from(w.iter().fold(0f32, |a, &b| a.max(b.abs())));
        for (j, &g) in got.iter().enumerate() {
            let e = f64::from((g - w[j]).abs()) / scale.max(1e-30);
            if e > worst.0 {
                worst = (e, i);
            }
            assert!(
                e <= NOISE_FACTOR * noise_worst.0,
                "token {i} logit {j}: engine {g:.6e} vs llama.cpp {:.6e}, relative {e:.3e} over {NOISE_FACTOR}x the \
                 model's own {:.3e}",
                w[j],
                noise_worst.0
            );
        }
        if argmax(got) != argmax(w) {
            mismatched.push((i, argmax(got), argmax(w)));
        }
        println!(
            "token {i} (id {}): top-1 engine {} llama.cpp {}, row scale {scale:.4}",
            PROMPT[i],
            argmax(got),
            argmax(w)
        );
    }
    println!(
        "qwen2moe real file: {} tokens, {} logits each, worst relative error vs llama.cpp {:.3e} (token {}), {:.2}x the \
         model's own {:.3e}, top-1 mismatches {}",
        PROMPT.len(),
        n_vocab,
        worst.0,
        worst.1,
        worst.0 / noise_worst.0,
        noise_worst.0,
        mismatched.len()
    );
    assert!(
        mismatched.is_empty(),
        "top-1 disagreement at {:?}",
        mismatched
    );
}
