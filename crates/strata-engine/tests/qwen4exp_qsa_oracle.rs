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
    assert!(
        ids.len() > 2051 + 100,
        "the prompt must be well past the budget"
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
    assert_eq!(top5(&got)[0], top5(&want)[0], "same top token");
    // the bound is loose on purpose: a 2000+ token prefill drifts numerically (see the S04 spec for the measured values)
    assert!(err < 0.1, "relative L2 {err}");
}
