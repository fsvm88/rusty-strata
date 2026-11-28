//! How many distinct routed experts a verify window touches on the real V4-Flash file (spec S25-R009, hand-run; ignored by default).
//!
//! The DSpark drafter is verified by one batched pass over a window of `n + 1` tokens. On an MoE whose weights are read from disk that pass reads the *union*
//! of the window's experts, per layer. This runs a real greedy continuation token by token with the route probe and reports, per window length, the mean number of
//! distinct experts per layer against the 6 a single token reads: the "bytes read per pass" amplification that the real-file timing of S25-R009 suggests.
//!
//! ```text
//! STRATA_REAL_DSV4=/var/lib/strata/Strata-data/models/dsv4-flash/UD-Q4_K_XL/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf \
//!     cargo test --release -p strata-server --test dspark_real_routes -- --ignored --nocapture
//! ```
#![allow(missing_docs)]

use std::collections::BTreeSet;

use strata_engine::deepseek4::Deepseek4;
use strata_gguf::GgufSet;
use strata_tok::Tokenizer;

#[test]
#[ignore = "hand-run: needs the real V4-Flash file (STRATA_REAL_DSV4)"]
fn a_verify_window_touches_several_times_the_experts_of_one_token() {
    let Some(path) = std::env::var_os("STRATA_REAL_DSV4") else {
        eprintln!("SKIP: STRATA_REAL_DSV4 is not set");
        return;
    };
    let set = GgufSet::open(std::path::Path::new(&path)).unwrap();
    let tok = Tokenizer::from_gguf(&set).unwrap();
    let m = Deepseek4::load(&set).unwrap();
    let (n_layer, used) = (m.hp.n_layer, m.hp.n_expert_used);
    let mut st = m.new_state();
    let prompt = tok
        .encode(
            "Write a short paragraph explaining how a hash table handles collisions.",
            false,
        )
        .unwrap();
    let mut logits = m.forward_batch(&mut st, &prompt).unwrap();
    // per generated token, per layer: the experts it selected
    let mut routes: Vec<Vec<BTreeSet<usize>>> = Vec::new();
    for _ in 0..48 {
        let next = logits
            .iter()
            .enumerate()
            .fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| {
                if v > b.1 { (i, v) } else { b }
            })
            .0 as u32;
        let mut layers = vec![BTreeSet::new(); n_layer];
        logits = m
            .forward_traced(&mut st, next, &mut |il, sel, _| {
                layers[il].extend(sel.iter().copied());
            })
            .unwrap();
        routes.push(layers);
    }
    eprintln!(
        "{} generated tokens, {n_layer} layers, {used} experts per token",
        routes.len()
    );
    for window in [1usize, 2, 3, 4, 6] {
        let mut total = 0usize;
        let mut count = 0usize;
        for start in 0..=routes.len() - window {
            for il in 0..n_layer {
                let union: BTreeSet<usize> = routes[start..start + window]
                    .iter()
                    .flat_map(|t| t[il].iter().copied())
                    .collect();
                total += union.len();
                count += 1;
            }
        }
        let mean = total as f64 / count as f64;
        eprintln!(
            "window of {window} tokens: {mean:.2} distinct experts per layer ({:.2}x one token's {used})",
            mean / used as f64
        );
    }
}
