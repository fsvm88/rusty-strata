//! Layer-level parity of the reference engine with llama.cpp on `qwen35moe` (needs the model and an oracle dump).
//!
//! STRATA_TEST_QWEN35 = path of Qwen3.6-35B-A3B-UD-IQ2_M.gguf; STRATA_ORACLE_DUMPS = directory written by
//! `tools/oracle/dump_tensors` for the prompt ids 760,6511,314,9338,369 (see tools/README.md). Run with `--release`.
#![allow(missing_docs)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use strata_engine::attention::KvFormat;
use strata_engine::model::Qwen35Moe;
use strata_gguf::GgufSet;

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];

fn read_dump(dir: &Path, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(dir.join(format!("{name}.f32"))).ok()?;
    assert_eq!(&b[..4], b"TFX1");
    let ne: Vec<usize> = (0..4)
        .map(|i| i32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize)
        .collect();
    let data = b[20..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Some((ne, data))
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += f64::from(x - y).powi(2);
        den += f64::from(*y).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

// covers S04-R010
// covers S04-R030
// covers S04-R040
#[test]
fn layers_match_llama_cpp() {
    let (Some(model), Some(dumps)) = (
        std::env::var_os("STRATA_TEST_QWEN35"),
        std::env::var_os("STRATA_ORACLE_DUMPS"),
    ) else {
        eprintln!("SKIP: STRATA_TEST_QWEN35 / STRATA_ORACLE_DUMPS not set");
        return;
    };
    let dumps = PathBuf::from(dumps);
    let set = GgufSet::open(Path::new(&model)).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    let kv = if std::env::var_os("STRATA_TEST_KV_F32").is_some() {
        KvFormat::F32
    } else {
        KvFormat::F16
    };
    let mut st = m.new_state_with(kv);
    let mut traces: HashMap<String, Vec<f32>> = HashMap::new();
    let mut last = Vec::new();
    for &t in &PROMPT {
        let mut tr = |name: &str, d: &[f32]| {
            traces
                .entry(name.to_owned())
                .or_default()
                .extend_from_slice(d)
        };
        last = m.forward(&mut st, t, Some(&mut tr)).unwrap();
    }
    let mut names: Vec<_> = traces.keys().cloned().collect();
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
        let Some((ne, want)) = read_dump(&dumps, n) else {
            continue;
        };
        let got = &traces[n];
        // the oracle's result_output only keeps the last token
        let got: &[f32] = if got.len() == want.len() {
            got
        } else {
            &got[got.len() - want.len()..]
        };
        assert_eq!(got.len(), want.len(), "{n}: shape {ne:?}");
        let e = rel_l2(got, &want);
        eprintln!("{n:>22}  rel_l2 {e:.3e}");
        if e > 1e-2 && want.len() % PROMPT.len() == 0 {
            let w = want.len() / PROMPT.len();
            let per: Vec<String> = (0..PROMPT.len())
                .map(|t| {
                    format!(
                        "{:.2e}",
                        rel_l2(&got[t * w..(t + 1) * w], &want[t * w..(t + 1) * w])
                    )
                })
                .collect();
            eprintln!("{:>22}  per token: {}", "", per.join(" "));
        }
        if e > worst.0 {
            worst = (e, n.clone());
        }
    }
    // next-token distribution vs the oracle's: llama.cpp itself differs from itself by KL ~2e-3 / rel_l2 ~3.5e-2 when only
    // flash-attention is toggled (measured), so the model-level criterion is distributional, not elementwise.
    let (want, _) = read_dump(&dumps, "result_output")
        .map(|(_, d)| (d, ()))
        .unwrap();
    let softmax = |v: &[f32]| -> Vec<f64> {
        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f64> = v.iter().map(|&x| f64::from(x - m).exp()).collect();
        let s: f64 = e.iter().sum();
        e.into_iter().map(|x| x / s).collect()
    };
    let (pw, pg) = (softmax(&want), softmax(&last));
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
    let (t5w, t5g) = (top_n(&want, 5), top_n(&last, 5));
    eprintln!(
        "worst layer-wise {:.3e} at {}; next-token KL(oracle||ours) {kl:.3e}; top-5 oracle {t5w:?} ours {t5g:?}",
        worst.0, worst.1
    );
    assert_eq!(
        t5g[0], 11751,
        "next token should be ' Paris' as in llama.cpp"
    );
    assert_eq!(t5g[0], t5w[0]);
    assert!(kl < 1e-2, "KL {kl}");
    let overlap = t5w.iter().filter(|t| t5g.contains(t)).count();
    assert!(overlap >= 4, "top-5 overlap {overlap}");
    assert!(
        worst.0 < 0.2,
        "worst relative error {} at {}",
        worst.0,
        worst.1
    );
}
