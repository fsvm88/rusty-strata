//! QSA parity (spec S04-R060/R061): a 2304-token prompt, past the 2051-cell budget, through the real Swift pack, against
//! the llama.cpp fork's final logits.
//!
//! Needs: STRATA_TEST_SWIFT = first Swift shard; STRATA_QSA_DUMPS = directory written by `tools/oracle/dump_tensors` for
//! the ids in STRATA_QSA_IDS (a file of comma-separated ids) with the regex that includes `result_output`.
//! Run with `--release`; the prefill takes tens of minutes on CPU. STRATA_QSA_ALSO_DENSE=1 also runs the same prompt
//! with sparse selection switched off, to show the test can tell the two apart.
#![allow(missing_docs)]

use std::path::Path;
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;

fn read_dump(dir: &Path, name: &str) -> Option<Vec<f32>> {
    let b = std::fs::read(dir.join(format!("{name}.f32"))).ok()?;
    assert_eq!(&b[..4], b"TFX1");
    Some(
        b[20..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    )
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += f64::from(x - y).powi(2);
        den += f64::from(*y).powi(2);
    }
    (num / den.max(1e-30)).sqrt()
}

fn top5(v: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(5);
    idx
}

fn run(m: &Qwen4Exp, ids: &[u32]) -> Vec<f32> {
    let mut st = m.new_state();
    let mut last = Vec::new();
    for chunk in ids.chunks(128) {
        last = m.forward_batch(&mut st, chunk).unwrap();
    }
    last
}

// covers S04-R060
#[test]
fn logits_after_a_prompt_past_the_dense_budget_match_llama_cpp() {
    let (Ok(model), Ok(dumps), Ok(ids_file)) = (
        std::env::var("STRATA_TEST_SWIFT"),
        std::env::var("STRATA_QSA_DUMPS"),
        std::env::var("STRATA_QSA_IDS"),
    ) else {
        eprintln!("skipped: STRATA_TEST_SWIFT, STRATA_QSA_DUMPS and STRATA_QSA_IDS are not set");
        return;
    };
    let ids: Vec<u32> = std::fs::read_to_string(ids_file)
        .unwrap()
        .trim()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let sparse = ids.len() > 2051;
    eprintln!(
        "{} prompt tokens ({})",
        ids.len(),
        if sparse {
            "past the budget: sparse layers"
        } else {
            "within the budget: dense baseline"
        }
    );

    let want = read_dump(Path::new(&dumps), "result_output").expect("result_output dump");
    let set = GgufSet::open(Path::new(&model)).unwrap();
    let mut m = Qwen4Exp::load(&set).unwrap();
    assert_eq!(
        m.hp.dense_limit,
        usize::MAX,
        "all sparse layers have their indexers"
    );
    let got = run(&m, &ids);
    let err = rel_l2(&got, &want);
    eprintln!(
        "QSA vs llama.cpp: relative L2 {err:.5}, top5 ours {:?} theirs {:?}",
        top5(&got),
        top5(&want)
    );
    if std::env::var("STRATA_QSA_ALSO_DENSE").is_ok() {
        m.hp.ratios.clear(); // no ratio, no selection: every layer attends every cell
        let dense = run(&m, &ids);
        let derr = rel_l2(&dense, &want);
        eprintln!(
            "dense vs llama.cpp: relative L2 {derr:.5}, top5 {:?}",
            top5(&dense)
        );
        assert!(
            err < derr,
            "QSA must be closer to the reference than dense attention is ({err} vs {derr})"
        );
    }
    // random-token prompts give flat distributions, so the exact order of the leaders is not a fair test
    assert!(
        top5(&got).contains(&top5(&want)[0]),
        "the reference's top token is among our top five"
    );
    // the bound is loose on purpose: a 2000+ token prefill drifts numerically (see the S04 spec for the measured values)
    assert!(err < 0.1, "relative L2 {err}");
}

fn read_dump_shaped(dir: &Path, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(dir.join(format!("{name}.f32"))).ok()?;
    assert_eq!(&b[..4], b"TFX1");
    let ne: Vec<usize> = (0..4)
        .map(|i| i32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()) as usize)
        .collect();
    Some((
        ne,
        b[20..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    ))
}

// covers S04-R060
#[test]
fn indexer_stages_of_the_last_token_match_llama_cpp() {
    let (Ok(model), Ok(dumps), Ok(ids_file), Ok(_)) = (
        std::env::var("STRATA_TEST_SWIFT"),
        std::env::var("STRATA_QSA_DUMPS"),
        std::env::var("STRATA_QSA_IDS"),
        std::env::var("STRATA_QSA_STAGES"),
    ) else {
        eprintln!(
            "skipped: set STRATA_QSA_STAGES=1 (with the other STRATA_ variables) to compare the indexer stages"
        );
        return;
    };
    let ids: Vec<u32> = std::fs::read_to_string(ids_file)
        .unwrap()
        .trim()
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let dumps = Path::new(&dumps);
    let set = GgufSet::open(Path::new(&model)).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let mut st = m.new_state();
    for chunk in ids[..ids.len() - 1].chunks(128) {
        m.forward_batch(&mut st, chunk).unwrap();
    }
    let mut seen: Vec<(String, Vec<f32>)> = Vec::new();
    m.forward(
        &mut st,
        *ids.last().unwrap(),
        Some(&mut |n: &str, d: &[f32]| seen.push((n.to_owned(), d.to_vec()))),
    )
    .unwrap();
    let mut worst: f64 = 0.0;
    for (name, ours) in &seen {
        let base = name.split('-').next().unwrap();
        let Some((ne, theirs)) = read_dump_shaped(dumps, name) else {
            continue;
        };
        // the reference holds every token of the prompt; the last token's slice is what this single step produced
        let want: &[f32] = match base {
            "indexer_k" => &theirs[..ours.len()],
            "indexer_score" => {
                &theirs[theirs.len() - ne[0] * ne[2].max(1) * ne[3].max(1)..][..ours.len()]
            }
            _ => &theirs[theirs.len() - ours.len()..],
        };
        let err = rel_l2(ours, want);
        eprintln!("{name:<22} relative L2 {err:.6} ({} values)", ours.len());
        // layer 3 is the first sparse layer: little drift has built up there, so a wrong formula would show at once
        if base.starts_with("indexer") && name.ends_with("-3") {
            worst = worst.max(err);
        }
    }
    assert!(
        seen.iter().any(|(n, _)| n.starts_with("indexer_score")),
        "the sparse path ran"
    );
    assert!(
        worst < 2e-2,
        "layer-3 indexer stages differ from llama.cpp by {worst}"
    );
}
