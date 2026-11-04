//! Decode timing of the KV residency window on HIP against the full device KV, on the real Qwen3-30B-A3B Q4_K_M file
//! (S07-R005 on the device; hand-run, ignored by default).
//!
//! The split K is fixed by `plan_split` at the budget and the context, once, and reused for every configuration, so the
//! window is the only variable. Each configuration prefills the same 2048-token prompt once, then runs five decode
//! repetitions of 32 greedy tokens, each from the same position (`truncate_to` back to the prompt end). The decode loop is
//! timed alone; the logits are hashed after the timer stops. Every repetition's logits and token ids must hash equal
//! within a configuration, and every configuration must hash equal to the full cache (bit-identical is the claim).
//!
//! ```text
//! STRATA_REAL_QWEN3MOE=/data/rusty-strata-models/Qwen3-30B-A3B-Q4_K_M.gguf STRATA_HIP_BUDGET_MIB=5500 \
//!     cargo test --release -p strata-hip --test kv_window_timing_hip -- --ignored --nocapture
//! ```
#![allow(missing_docs)]

use std::time::Instant;

use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::qwen3moe::{HipQwen3Moe, plan_split};

const CONTEXT: usize = 4096;
const DECODE: usize = 32;

/// Optional overrides for hand-run diagnosis: `STRATA_KV_TIMING_PROMPT` (tokens), `STRATA_KV_TIMING_REPS`,
/// `STRATA_KV_TIMING_WINDOWS` (comma-separated window sizes; `full` is always included as the reference).
fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// FNV-1a over the little-endian bytes of the f32 bits (and the token ids), in order.
fn fnv_f32(h: &mut u64, row: &[f32]) {
    for x in row {
        for b in x.to_bits().to_le_bytes() {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn fnv_tok(h: &mut u64, t: u32) {
    for b in t.to_le_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// One configuration's result: free-VRAM delta, prefill seconds, per-rep decode ms/token, per-rep logits hash, and the
/// greedy token ids of the first repetition.
struct Row {
    window: Option<usize>,
    vram_mib: u64,
    prefill_s: f64,
    ms_per_token: Vec<f64>,
    hashes: Vec<u64>,
    tokens: Vec<u32>,
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

#[test]
#[ignore = "real 17 GB file + HIP device; hand-run"]
fn kv_window_decode_timing_on_hip_medians_of_five() {
    let Some(path) = std::env::var_os("STRATA_REAL_QWEN3MOE") else {
        eprintln!("SKIP: STRATA_REAL_QWEN3MOE is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5500);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the real file");
    let split = plan_split(&set, CONTEXT, budget_mib << 20).expect("a layer fits the budget");
    let prompt_len = env_usize("STRATA_KV_TIMING_PROMPT", 2048);
    let reps = env_usize("STRATA_KV_TIMING_REPS", 5);
    let windows: Vec<Option<usize>> = match std::env::var("STRATA_KV_TIMING_WINDOWS") {
        Ok(v) => std::iter::once(None)
            .chain(v.split(',').filter_map(|w| w.trim().parse().ok().map(Some)))
            .collect(),
        Err(_) => vec![None, Some(256), Some(1024)],
    };
    let prompt: Vec<u32> = (0..prompt_len as u32)
        .map(|i| 100 + (i * 37) % 5000)
        .collect();

    let mut rows = Vec::new();
    for window in windows {
        let hip = Hip::open().expect("HIP device");
        hip.set_kv_window(window);
        let before = hip.free_bytes_now().expect("free VRAM");
        let mut m = HipQwen3Moe::load_split(hip, &set, CONTEXT, split).expect("HIP model");
        let after = m.hip().free_bytes_now().expect("free VRAM");
        let vram_mib = (before.saturating_sub(after) >> 20) as u64;
        let t = Instant::now();
        m.prefill(&prompt[..prompt_len - 1]).expect("prefill");
        let logits0 = m
            .forward(prompt[prompt_len - 1])
            .expect("last prompt token");
        let prefill_s = t.elapsed().as_secs_f64();

        let mut row = Row {
            window,
            vram_mib,
            prefill_s,
            ms_per_token: Vec::new(),
            hashes: Vec::new(),
            tokens: Vec::new(),
        };
        for rep in 0..reps {
            m.truncate_to(prompt_len)
                .expect("roll back to the prompt end");
            let mut cur = logits0.clone();
            let mut rows_out: Vec<Vec<f32>> = Vec::with_capacity(DECODE);
            let mut toks = Vec::with_capacity(DECODE);
            let t = Instant::now();
            for _ in 0..DECODE {
                let next = argmax(&cur);
                toks.push(next);
                cur = m.forward(next).expect("decode step");
                rows_out.push(cur.clone());
            }
            let elapsed = t.elapsed();
            let mut h = FNV_OFFSET;
            fnv_f32(&mut h, &logits0);
            for (r, tok) in rows_out.iter().zip(&toks) {
                fnv_f32(&mut h, r);
                fnv_tok(&mut h, *tok);
            }
            row.ms_per_token
                .push(elapsed.as_secs_f64() * 1000.0 / DECODE as f64);
            row.hashes.push(h);
            if rep == 0 {
                row.tokens = toks;
            }
        }
        eprintln!(
            "window {window:?}: split {split} of {} layers, VRAM +{vram_mib} MiB, prefill {prefill_s:.1} s, \
             decode ms/token {:?}",
            m.total_layers(),
            row.ms_per_token
        );
        rows.push(row);
        drop(m);
    }

    let full_hash = rows[0].hashes[0];
    let full_tokens = rows[0].tokens.clone();
    eprintln!(
        "KV window timing on HIP, real Qwen3-30B-A3B Q4_K_M, split {split} (budget {budget_mib} MiB), context {CONTEXT}, prompt {prompt_len}, decode {DECODE}, reps {reps}"
    );
    eprintln!(
        "| window | VRAM (MiB) | prefill (s) | decode ms/token median (min..max) | logits hash (rep 1) | reps equal | equal to full |"
    );
    eprintln!("|---|---|---|---|---|---|---|");
    for r in &rows {
        let med = median(&r.ms_per_token);
        let min = r.ms_per_token.iter().copied().fold(f64::INFINITY, f64::min);
        let max = r.ms_per_token.iter().copied().fold(0f64, f64::max);
        let reps_equal = r.hashes.iter().all(|&h| h == r.hashes[0]);
        let equal_full = r.hashes[0] == full_hash && r.tokens == full_tokens;
        eprintln!(
            "| {} | {} | {:.1} | {med:.1} ({min:.1}..{max:.1}) | {:016x} | {reps_equal} | {equal_full} |",
            r.window.map_or("full".to_owned(), |w| w.to_string()),
            r.vram_mib,
            r.prefill_s,
            r.hashes[0]
        );
    }
    for r in &rows {
        assert!(
            r.hashes.iter().all(|&h| h == r.hashes[0]),
            "window {:?}: repetitions differ",
            r.window
        );
        assert_eq!(
            r.hashes[0], full_hash,
            "window {:?}: logits differ from the full cache",
            r.window
        );
    }
}
