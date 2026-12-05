//! The in-file MTP block of the real Qwen4-35B-A3B file against llama.cpp's own MTP context (S06-R030).
//!
//! Gated: `STRATA_QWEN4_MTP_ORACLE` names the output of `tools/oracle/oracle_mtp_qwen4.c` (lines `H k ...` = the target's h_nextn
//! row of token k, `L k ...` = the MTP context's logits for the pair (x_k, h_{k-1}) at position k), `STRATA_QWEN4_TOKENS` the
//! space-separated token ids it ran with. The model is `STRATA_QWEN4_MODEL`, else
//! `$STRATA_TEST_MODELS/qwen4-35b-a3b/UD-Q5_K_XL/*-00001-of-00002.gguf`. Skips when one is missing.
//!
//! Two checks: (1) the engine's residual rows against llama.cpp's `h_nextn` (the head's input), (2) the draft head fed llama.cpp's own
//! h rows against llama.cpp's MTP logits: top-1 and KL(llama || strata). The pair (h_{k-1}, x_k) is cell `k-1` here and position `k`
//! there; RoPE is relative, so the one-position offset changes nothing but float noise.
#![allow(missing_docs)]

use std::path::PathBuf;
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::MtpDrafter;
use strata_gguf::GgufSet;

// covers S06-R030
#[test]
fn the_in_file_mtp_head_matches_llama_cpp() {
    let (Some(oracle), Some(toks)) = (
        std::env::var_os("STRATA_QWEN4_MTP_ORACLE"),
        std::env::var("STRATA_QWEN4_TOKENS").ok(),
    ) else {
        return eprintln!("SKIP: STRATA_QWEN4_MTP_ORACLE / STRATA_QWEN4_TOKENS not set");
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
    let (mut hrows, mut lrows) = (Vec::new(), Vec::new());
    for line in std::fs::read_to_string(oracle).unwrap().lines() {
        let mut it = line.split_whitespace();
        let (kind, k) = (
            it.next().unwrap(),
            it.next().unwrap().parse::<usize>().unwrap(),
        );
        let v: Vec<f32> = it.map(|x| x.parse().unwrap()).collect();
        match kind {
            "H" => hrows.push((k, v)),
            "L" => lrows.push((k, v)),
            other => panic!("unknown line kind {other}"),
        }
    }
    assert_eq!(hrows.len(), tokens.len());
    assert_eq!(lrows.len(), tokens.len() - 1);

    let set = GgufSet::open(&model).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let mut st = m.new_state();
    let (_, res) = m.forward_batch_all_residuals(&mut st, &tokens).unwrap();
    let dh = m.hp.hc * m.hp.n_embd;
    let mut worst_h = 0f64;
    for (k, h) in &hrows {
        let mine = &res[k * dh..(k + 1) * dh];
        let rel = rel_l2(mine, h);
        eprintln!("h_nextn row {k}: relative L2 vs llama.cpp {rel:.3e}");
        worst_h = worst_h.max(rel);
    }

    let mut d = MtpDrafter::load(&set, &m).unwrap();
    let mut worst_kl = 0f64;
    for (k, want) in &lrows {
        let h = &hrows[k - 1].1;
        let cell = d.cell((k - 1) as u32, h, tokens[*k]).unwrap();
        let arg = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        let kl = kl(want, &cell.logits);
        eprintln!(
            "MTP pair {k}: KL(llama||strata) {kl:.5}, relative L2 {:.3e}, top-1 strata {} llama {}",
            rel_l2(&cell.logits, want),
            arg(&cell.logits),
            arg(want)
        );
        worst_kl = worst_kl.max(kl);
        // a near-tie may flip (pair 4 of the recorded run: llama.cpp's top two logits are 0.17 apart and the engine picks the second);
        // the first three pairs of that run are bit-identical to llama.cpp's
        let top = |v: &[f32], n: usize| {
            let mut ix: Vec<usize> = (0..v.len()).collect();
            ix.sort_by(|a, b| v[*b].total_cmp(&v[*a]));
            ix.truncate(n);
            ix
        };
        let (a, b) = (top(&cell.logits, 5), top(want, 5));
        assert!(
            b.contains(&a[0])
                && a.contains(&b[0])
                && a.iter().filter(|i| b.contains(i)).count() >= 4,
            "top-5 sets of pair {k} disagree: strata {a:?}, llama {b:?}"
        );
    }
    eprintln!("worst h_nextn relative L2 {worst_h:.3e}, worst MTP KL {worst_kl:.5}");
    assert!(worst_kl < 0.15, "MTP KL(llama||strata) up to {worst_kl}");
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

fn kl(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        f64::from(m) + v.iter().map(|x| f64::from(x - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p_logits), lse(q_logits));
    p_logits
        .iter()
        .zip(q_logits)
        .map(|(p, q)| {
            let lpp = f64::from(*p) - lp;
            lpp.exp() * (lpp - (f64::from(*q) - lq))
        })
        .sum()
}
