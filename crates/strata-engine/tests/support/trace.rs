//! Layer-trace collection and comparison against the `tools/oracle/dump_tensors` dumps (`qwen35moe_oracle.rs`,
//! `qwen4exp_oracle.rs`).
#![allow(dead_code, missing_docs)]

use std::collections::HashMap;

use strata_engine::model::Tracer;
use strata_testkit::oracle::rel_l2;

/// Runs `forward` for every token of `prompt`, collecting each named trace across the prompt and returning the named
/// traces with the last token's logits.
pub fn collect(
    prompt: &[u32],
    mut forward: impl FnMut(u32, Option<&mut dyn Tracer>) -> Vec<f32>,
) -> (HashMap<String, Vec<f32>>, Vec<f32>) {
    let mut by_name: HashMap<String, Vec<f32>> = HashMap::new();
    let mut last = Vec::new();
    for &t in prompt {
        let mut tr = |name: &str, d: &[f32]| {
            by_name
                .entry(name.to_owned())
                .or_default()
                .extend_from_slice(d);
        };
        last = forward(t, Some(&mut tr));
    }
    (by_name, last)
}

/// The per-token relative L2 distances of `got` from `want` when the error exceeds 1e-2 and `want` is a whole multiple
/// of `prompt_len` tokens wide; otherwise `None`.
pub fn per_token(got: &[f32], want: &[f32], prompt_len: usize, error: f64) -> Option<Vec<f64>> {
    if prompt_len == 0 || error <= 1e-2 || !want.len().is_multiple_of(prompt_len) {
        return None;
    }
    let w = want.len() / prompt_len;
    Some(
        (0..prompt_len)
            .map(|t| rel_l2(&got[t * w..(t + 1) * w], &want[t * w..(t + 1) * w]))
            .collect(),
    )
}

/// Compares all traced layers with the dumps `dump(name)` returns (missing names are skipped). A trace longer than its
/// dump (the oracle's `result_output` only keeps the last token) is compared on its last-token suffix. Returns the worst
/// relative L2 and its trace name.
pub fn compare(
    by_name: &HashMap<String, Vec<f32>>,
    prompt_len: usize,
    mut dump: impl FnMut(&str) -> Option<(Vec<usize>, Vec<f32>)>,
) -> (f64, String) {
    let mut names: Vec<_> = by_name.keys().cloned().collect();
    names.sort_by_key(|n| {
        (
            n.rsplit('-')
                .next()
                .and_then(|x| x.parse::<i32>().ok())
                .unwrap_or(-1),
            n.clone(),
        )
    });
    let mut worst: (f64, String) = (0.0, String::new());
    for n in &names {
        let Some((ne, want)) = dump(n) else {
            continue;
        };
        let got = &by_name[n];
        // the oracle's result_output only keeps the last token
        let got: &[f32] = if got.len() > want.len() {
            &got[got.len() - want.len()..]
        } else {
            got
        };
        assert_eq!(got.len(), want.len(), "{n}: shape {ne:?}");
        let e = rel_l2(got, &want);
        eprintln!("{n:>22}  rel_l2 {e:.3e}");
        if let Some(per) = per_token(got, &want, prompt_len, e) {
            let text: Vec<String> = per.iter().map(|x| format!("{x:.2e}")).collect();
            eprintln!("{:>22}  per token: {}", "", text.join(" "));
        }
        if e > worst.0 {
            worst = (e, n.clone());
        }
    }
    worst
}

/// Compares the final-token distribution with the oracle's `result_output` and asserts the model-level criteria: the
/// expected `top1` (Paris, as in llama.cpp), agreement with the oracle's top-1, `kl < kl_bound`, a top-5 overlap of at
/// least four and the layer-wise `worst.0 < 0.2`.
pub fn check_next_token(
    want: &[f32],
    last: &[f32],
    top1: usize,
    kl_bound: f64,
    worst: &(f64, String),
) {
    let softmax = |v: &[f32]| -> Vec<f64> {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = v.iter().map(|&x| f64::from(x - m).exp()).collect();
        let s: f64 = e.iter().sum();
        e.into_iter().map(|x| x / s).collect()
    };
    let (pw, pg) = (softmax(want), softmax(last));
    let kl: f64 = pw
        .iter()
        .zip(&pg)
        .map(|(a, b)| a * ((a + 1e-30).ln() - (b + 1e-30).ln()))
        .sum();
    let top_n = |v: &[f32], n: usize| -> Vec<usize> {
        let mut i: Vec<usize> = (0..v.len()).collect();
        i.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap());
        i.truncate(n);
        i
    };
    let (t5w, t5g) = (top_n(want, 5), top_n(last, 5));
    eprintln!(
        "worst layer-wise {:.3e} at {}; next-token KL(oracle||ours) {kl:.3e}; top-5 oracle {t5w:?} ours {t5g:?}",
        worst.0, worst.1
    );
    assert_eq!(
        t5g[0], top1,
        "next token should be ' Paris' as in llama.cpp"
    );
    assert_eq!(t5g[0], t5w[0]);
    assert!(kl < kl_bound, "KL {kl}");
    let overlap = t5w.iter().filter(|t| t5g.contains(t)).count();
    assert!(overlap >= 4, "top-5 overlap {overlap}");
    assert!(
        worst.0 < 0.2,
        "worst relative error {} at {}",
        worst.0,
        worst.1
    );
}
