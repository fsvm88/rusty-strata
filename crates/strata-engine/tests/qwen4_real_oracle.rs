//! Real Qwen4-35B-A3B (UD-Q5_K_XL) logits against llama.cpp (S04-R071..R073 on a real file).
//!
//! Gated: `STRATA_QWEN4_ORACLE` names a file of llama.cpp logits, one line per input token, `%.9e` values
//! (`tools/oracle/oracle_qwen3moe.c`, built against upstream llama.cpp >= 8b8de44, one thread, F32 KV), and
//! `STRATA_QWEN4_TOKENS` the space-separated token ids it was run with. The model is `STRATA_QWEN4_MODEL`, else
//! `$STRATA_TEST_MODELS/qwen4-35b-a3b/UD-Q5_K_XL/*-00001-of-00002.gguf`. Skips when any is missing.
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;

// covers S04-R071
// covers S04-R072
// covers S04-R073
#[test]
fn real_logits_match_llama_cpp() {
    let (Some(oracle), Some(toks)) = (
        std::env::var_os("STRATA_QWEN4_ORACLE"),
        std::env::var("STRATA_QWEN4_TOKENS").ok(),
    ) else {
        eprintln!("SKIP: STRATA_QWEN4_ORACLE / STRATA_QWEN4_TOKENS not set");
        return;
    };
    let model = match std::env::var_os("STRATA_QWEN4_MODEL") {
        Some(p) => PathBuf::from(p),
        None => match std::env::var_os("STRATA_TEST_MODELS") {
            Some(r) => PathBuf::from(r)
                .join("qwen4-35b-a3b/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf"),
            None => return eprintln!("SKIP: no model path"),
        },
    };
    if !model.exists() {
        return eprintln!("SKIP: {} missing", model.display());
    }
    let tokens: Vec<u32> = toks
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    let want: Vec<Vec<f32>> = std::fs::read_to_string(oracle)
        .unwrap()
        .lines()
        .map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect())
        .collect();
    assert_eq!(want.len(), tokens.len(), "one oracle line per token");

    let set = GgufSet::open(&model).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    assert_eq!(m.hp.n_layer, 40);
    let mut st = m.new_state();
    let (mut worst, mut sum, mut n, mut worst_kl) = (0f32, 0f64, 0u64, 0f64);
    for (i, &t) in tokens.iter().enumerate() {
        let got = m.forward(&mut st, t, None).unwrap();
        assert_eq!(got.len(), want[i].len());
        let arg = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        let d: f32 = got
            .iter()
            .zip(&want[i])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let md: f64 = got
            .iter()
            .zip(&want[i])
            .map(|(a, b)| f64::from((a - b).abs()))
            .sum::<f64>()
            / got.len() as f64;
        let (kl, overlap) = kl_and_top5(&want[i], &got);
        eprintln!(
            "pos {i}: max|d| {d:.5} mean|d| {md:.6} KL(llama||strata) {kl:.5} top5 overlap {overlap}/5 top1 strata {} llama {}",
            arg(&got),
            arg(&want[i])
        );
        worst_kl = worst_kl.max(kl);
        assert_eq!(arg(&got), arg(&want[i]), "top-1 differs at position {i}");
        assert!(overlap >= 4, "top-5 overlap {overlap}/5 at position {i}");
        worst = worst.max(d);
        sum += md;
        n += 1;
    }
    eprintln!(
        "worst max|d| {worst:.5}, mean of means {:.6}, worst KL {worst_kl:.5}",
        sum / n as f64
    );
    // llama.cpp against itself (F16 KV + flash attention instead of F32 KV, same file and tokens) gives KL 7e-4 .. 0.111 over these
    // eight positions: tiny numeric noise flips the 8-of-256 expert choice, so the bound is that floor, not a bit-exact match
    assert!(worst_kl < 0.15, "KL(llama||strata) up to {worst_kl}");
}

/// KL(p || q) of the two softmaxes (p from `p_logits`) and how many of p's five best tokens are among q's five best.
fn kl_and_top5(p_logits: &[f32], q_logits: &[f32]) -> (f64, usize) {
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        f64::from(m) + v.iter().map(|x| f64::from(x - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p_logits), lse(q_logits));
    let kl = p_logits
        .iter()
        .zip(q_logits)
        .map(|(p, q)| {
            let lpp = f64::from(*p) - lp;
            lpp.exp() * (lpp - (f64::from(*q) - lq))
        })
        .sum();
    let top5 = |v: &[f32]| {
        let mut ix: Vec<usize> = (0..v.len()).collect();
        ix.sort_by(|a, b| v[*b].total_cmp(&v[*a]));
        ix.truncate(5);
        ix
    };
    let (tp, tq) = (top5(p_logits), top5(q_logits));
    (kl, tp.iter().filter(|i| tq.contains(i)).count())
}

/// Writes the engine's per-layer trace in the format of `tools/oracle/oracle_trace.c` (`name token v0 v1 ...`), for
/// `tools/oracle/compare_trace.py`: `STRATA_QWEN4_TRACE_OUT=engine.txt` with the model and `STRATA_QWEN4_TOKENS` set.
/// Names are the engine's (`l_last-N` is the residual after layer N, llama.cpp's last `hc_combine-N`; `ffn_out-N`).
#[test]
#[ignore = "developer trace dump; needs the real model and STRATA_QWEN4_TRACE_OUT"]
fn dump_trace() {
    use std::io::Write;
    let out = std::env::var("STRATA_QWEN4_TRACE_OUT").expect("STRATA_QWEN4_TRACE_OUT");
    let toks = std::env::var("STRATA_QWEN4_TOKENS").expect("STRATA_QWEN4_TOKENS");
    let root = std::env::var_os("STRATA_TEST_MODELS").expect("STRATA_TEST_MODELS");
    let model = PathBuf::from(root)
        .join("qwen4-35b-a3b/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf");
    let set = GgufSet::open(&model).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let mut st = m.new_state();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).unwrap());
    for (i, t) in toks.split_whitespace().enumerate() {
        let t: u32 = t.parse().unwrap();
        let mut tr = |name: &str, data: &[f32]| {
            write!(f, "{name} {i}").unwrap();
            for v in data {
                write!(f, " {v:.9e}").unwrap();
            }
            writeln!(f).unwrap();
        };
        m.forward(&mut st, t, Some(&mut tr)).unwrap();
    }
}
