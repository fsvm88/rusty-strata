//! A long-context fingerprint of the reference CPU engine on a real file (hand-run; ignored): the logits of a 300-token prompt
//! read as one batch, then eight greedy decode steps, hashed (FNV-1a over the f32 bit patterns) and printed.
//!
//! Run it on two builds and compare the printed hashes: they must be equal. It exists to show that a change to the attention
//! (the head-parallel `attend_core`, ADR 0019 tenth pass, which only runs from 64 attended cells on) moves no bit on a real
//! model; the real-file llama.cpp oracles read 5-token prompts and never reach it. Nothing is asserted here: the claim is
//! the equality of two runs.
//!
//! ```text
//! STRATA_REAL_QWEN2MOE=/var/lib/strata/Strata-data/models/Qwen1.5-MoE-A2.7B-Chat-Q2_K.gguf \
//!   cargo test --release -p strata-engine --test long_context_real -- --ignored --nocapture
//! ```
//! `STRATA_REAL_QWEN3MOE`, `STRATA_REAL_MIXTRAL`, `STRATA_REAL_QWEN35` (Qwen3.6) and `STRATA_REAL_QWEN4EXP` (the first shard of the
//! Swift pack) do the same for the other files.
#![allow(missing_docs)]

use strata_engine::attention::KvFormat;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::Qwen35Moe;
use strata_engine::model4::Qwen4Exp;
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;

const TEXT: &str = "The night train left the station just after nine, and by midnight the fields outside the window \
    had turned to dark water under a low moon. Anna counted the stops on the printed timetable, folded it twice, and tried \
    to sleep, though the carriage smelled of coffee and wet wool. In the morning the sea would be waiting at the end of \
    the line, grey and loud, and she intended to be the first off the platform. Photosynthesis converts light energy into \
    chemical energy; chlorophyll absorbs mostly blue and red light, which is why leaves look green. ";
/// Prompt tokens (default 300) and decode steps (default 8); `STRATA_LC_PROMPT` / `STRATA_LC_DECODE` override them (the 68 GB
/// pack reads about two tokens a second on this machine).
fn env_n(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn fnv(h: &mut u64, v: &[f32]) {
    for x in v {
        for b in x.to_bits().to_le_bytes() {
            *h = (*h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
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

fn prompt(set: &GgufSet) -> Vec<u32> {
    let tok = strata_tok::Tokenizer::from_gguf(set).expect("tokenizer");
    let mut ids = Vec::new();
    let n = env_n("STRATA_LC_PROMPT", 300);
    while ids.len() < n {
        ids.extend(tok.encode(TEXT, false).expect("encode"));
    }
    ids.truncate(n);
    ids
}

macro_rules! fingerprint {
    ($name:ident, $env:literal, $ty:ident) => {
        #[test]
        #[ignore = "real file; hand-run, compare two builds"]
        fn $name() {
            let Some(path) = std::env::var_os($env) else {
                eprintln!("SKIP: {} is not set", $env);
                return;
            };
            let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
            let m = $ty::load(&set).expect("load");
            let ids = prompt(&set);
            let mut st = m.new_state_with(KvFormat::F32);
            let t = std::time::Instant::now();
            let rows = m.forward_batch_all(&mut st, &ids).expect("prompt");
            let n_vocab = rows.len() / ids.len();
            let (mut h_prompt, mut h_decode) = (0xcbf2_9ce4_8422_2325u64, 0xcbf2_9ce4_8422_2325u64);
            fnv(&mut h_prompt, &rows);
            let mut next = argmax(&rows[(ids.len() - 1) * n_vocab..]);
            let mut toks = vec![next];
            for _ in 0..env_n("STRATA_LC_DECODE", 8) {
                let r = m.forward_batch_all(&mut st, &[next]).expect("decode");
                fnv(&mut h_decode, &r);
                next = argmax(&r);
                toks.push(next);
            }
            println!(
                "{}: {} prompt tokens, prompt rows hash {h_prompt:016x}, {} decode steps hash {h_decode:016x}, greedy {toks:?} ({:.1}s)",
                stringify!($name),
                ids.len(),
                toks.len() - 1,
                t.elapsed().as_secs_f64()
            );
        }
    };
}

fingerprint!(qwen2moe_long_context, "STRATA_REAL_QWEN2MOE", Qwen2Moe);
fingerprint!(qwen3moe_long_context, "STRATA_REAL_QWEN3MOE", Qwen3Moe);
fingerprint!(mixtral_long_context, "STRATA_REAL_MIXTRAL", Mixtral);
fingerprint!(qwen35moe_long_context, "STRATA_REAL_QWEN35", Qwen35Moe);
fingerprint!(qwen4exp_long_context, "STRATA_REAL_QWEN4EXP", Qwen4Exp);
