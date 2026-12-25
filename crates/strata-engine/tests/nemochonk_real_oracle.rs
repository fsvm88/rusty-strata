//! The real Mistral 5 Nano file against llama.cpp (ADR 0057, spec S26). The reference is computed by hand with the oracle
//! harness (`tools/oracle/README.md`) on the Unsloth `UD-Q4_K_XL` shards:
//!
//! ```text
//! "$SCRATCH/oracle_nc" "$STRATA_REAL_NEMOCHONK" 1 2599 9056 1398 10188 1460 > "$SCRATCH/real_p1.logits"
//! STRATA_REAL_NEMOCHONK=<first shard> STRATA_LLAMA_LOGITS="$SCRATCH/real_p1.logits" STRATA_LLAMA_TOKENS="1 2599 9056 1398 10188 1460" \
//!     cargo test --release -p strata-engine --test nemochonk_real_oracle -- --ignored --nocapture
//! ```
//!
//! The harness pins CPU, one thread, F32 K/V, flash attention off, one batch. Two quantised implementations cannot be bit-equal,
//! so the report is the top-1 agreement, the worst absolute logit difference and the KL divergence per position.
#![allow(missing_docs)]

use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::NemoChonk;
use strata_gguf::GgufSet;

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = x.iter().map(|&v| f64::from(v - m).exp()).sum();
    x.iter().map(|&v| f64::from(v - m) - z.ln()).collect()
}

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

// covers S26-R003, S26-R004, S26-R005, S26-R007: the prompts run so far are too short for the indexer's selection (S26-R006)
#[test]
#[ignore = "real file + llama.cpp oracle: set STRATA_REAL_NEMOCHONK, STRATA_LLAMA_LOGITS and STRATA_LLAMA_TOKENS; run by hand, release"]
fn real_nemochonk_logits_match_llama_cpp() {
    let (Some(model), Some(logits), Some(tokens)) = (
        std::env::var_os("STRATA_REAL_NEMOCHONK"),
        std::env::var_os("STRATA_LLAMA_LOGITS"),
        std::env::var("STRATA_LLAMA_TOKENS").ok(),
    ) else {
        eprintln!(
            "SKIP: STRATA_REAL_NEMOCHONK / STRATA_LLAMA_LOGITS / STRATA_LLAMA_TOKENS not set"
        );
        return;
    };
    let tokens: Vec<u32> = tokens
        .split_whitespace()
        .map(|t| t.parse().expect("token id"))
        .collect();
    let want: Vec<Vec<f32>> = std::fs::read_to_string(logits)
        .expect("the oracle's logits file")
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|x| x.parse().expect("logit"))
                .collect()
        })
        .collect();
    assert_eq!(want.len(), tokens.len(), "one oracle row per token");
    let set = GgufSet::open(std::path::Path::new(&model)).expect("open the real file");
    set.check_complete().expect("the file is complete");
    let m = NemoChonk::load(&set).expect("load");
    let mut st = m.new_state_with(KvFormat::F32);
    let mut agree = 0;
    let mut worst_llama = 0f32;
    for (pos, &t) in tokens.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let got = m.forward(&mut st, t).expect("forward");
        let w = &want[pos];
        assert_eq!(got.len(), w.len(), "vocabulary size");
        let worst = got
            .iter()
            .zip(w)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let (lg, lw) = (log_softmax(&got), log_softmax(w));
        let kl: f64 = lw.iter().zip(&lg).map(|(&p, &q)| p.exp() * (p - q)).sum();
        let (a, b) = (argmax(&got), argmax(w));
        agree += usize::from(a == b);
        worst_llama = worst_llama.max(worst);
        eprintln!(
            "pos {pos} token {t}: top-1 ours {a} llama {b}{} worst |dlogit| {worst:.4} KL {kl:.3e} ({:.1}s)",
            if a == b { " (same)" } else { " (DIFFERENT)" },
            t0.elapsed().as_secs_f32()
        );
    }
    // The model's own float-order sensitivity: the same prompt with every embedding element scaled by 1 + eps * u, u in
    // [-1, 1) (a fixed xorshift), against the clean run. A real discrepancy shows as a distance well above this.
    let clean: Vec<Vec<f32>> = {
        let mut st = m.new_state_with(KvFormat::F32);
        tokens
            .iter()
            .map(|&t| m.forward(&mut st, t).expect("forward"))
            .collect()
    };
    let mut noise_floor = 0f32;
    for eps in [1e-6f32, 1e-5, 1e-4] {
        let mut rng = 0x5eed_1234_abcd_ef01u64;
        let mut st = m.new_state_with(KvFormat::F32);
        let (mut worst, mut flips, mut ours_vs_llama_worse) = (0f32, 0usize, 0usize);
        for (pos, &t) in tokens.iter().enumerate() {
            let mut x = m.embed(t).expect("embed");
            for v in &mut x {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let u = (rng >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
                *v *= 1.0 + eps * u as f32;
            }
            let got = m.forward_embedding(&mut st, x).expect("forward");
            let d = got
                .iter()
                .zip(&clean[pos])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            worst = worst.max(d);
            flips += usize::from(argmax(&got) != argmax(&clean[pos]));
            let to_llama = clean[pos]
                .iter()
                .zip(&want[pos])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            ours_vs_llama_worse += usize::from(to_llama > d);
        }
        if eps == 1e-6 {
            noise_floor = worst;
        }
        eprintln!(
            "noise eps {eps:e}: worst |dlogit| vs clean {worst:.4}, top-1 flips {flips}, positions where the llama distance is larger {ours_vs_llama_worse}/{}",
            tokens.len()
        );
    }
    // The file is far more float-order sensitive than a plain MoE (a 1e-6 relative nudge of the embedding moves the logits by
    // about 1.4 and flips a top-1 now and then), so exact top-1 agreement is not the criterion. The distance to llama.cpp must
    // stay within twice the model's own noise at the smallest probe, and the top-1 agreement at 95% or more.
    eprintln!(
        "top-1 agreement {agree}/{}, worst |dlogit| vs llama.cpp {worst_llama:.4}, noise floor (eps 1e-6) {noise_floor:.4}",
        tokens.len()
    );
    assert!(
        worst_llama <= 2.0 * noise_floor,
        "distance to llama.cpp {worst_llama} exceeds twice the noise floor {noise_floor}"
    );
    assert!(
        agree * 20 >= tokens.len() * 19,
        "top-1 agrees at {agree} of {} positions",
        tokens.len()
    );
}
