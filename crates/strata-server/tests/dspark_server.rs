//! S25-R007/R008 at the server boundary: the CPU engine runs a `deepseek4` file with a DSpark drafter (same text, counts reported, no prefix
//! reuse for that request) and refuses the combinations the spec names. Tiny random target and drafter from the engine tests' fixtures.
#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod engine_common;

mod common;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use common::arch::{tokenizer_meta, write_fixture};
use common::generation::greedy;
use strata_server::cpu::CpuEngine;
use strata_server::engine::{Engine, GenStats};

fn target(tag: &str) -> PathBuf {
    let bytes = engine_common::tiny_deepseek4_opts(
        13,
        &engine_common::Deepseek4Opts {
            meta: tokenizer_meta(),
            ..engine_common::Deepseek4Opts::default()
        },
    );
    write_fixture(&format!("strata-dsp-t-{tag}"), &bytes)
}

fn drafter(tag: &str, opts: &engine_common::DsparkOpts) -> PathBuf {
    write_fixture(
        &format!("strata-dsp-d-{tag}"),
        &engine_common::tiny_dspark_opts(9, opts),
    )
}

fn prompt() -> Vec<u32> {
    (0..20u32).map(|i| (i * 7 + 3) % 90).collect()
}

fn run(e: &CpuEngine, ids: Vec<u32>, n: usize) -> (Vec<u32>, GenStats) {
    let mut out = Vec::new();
    let stats = e
        .generate(&greedy(n, ids), &AtomicBool::new(false), &mut |t| {
            out.push(t)
        })
        .unwrap();
    (out, stats)
}

fn cleanup(paths: &[&PathBuf]) {
    for p in paths {
        let _ = std::fs::remove_file(p);
    }
}

// covers S25-R007
#[test]
fn the_drafter_leaves_the_text_alone_and_reports_its_counts() {
    let (t, d) = (
        target("gen"),
        drafter("gen", &engine_common::DsparkOpts::default()),
    );
    let plain = CpuEngine::open_lazy(&t, "m", 1024).unwrap();
    let with = CpuEngine::open_lazy(&t, "m", 1024)
        .unwrap()
        .with_speculation(3)
        .with_dspark(&d)
        .unwrap();
    let (want, plain_stats) = run(&plain, prompt(), 16);
    let (got, stats) = run(&with, prompt(), 16);
    assert_eq!(got, want, "the drafter must not change the text");
    assert_eq!(plain_stats.steps.drafter, None);
    assert_eq!(stats.steps.drafter, Some("dspark"));
    assert!(stats.draft_proposed > 0, "the drafter proposed nothing");
    assert!(stats.draft_accepted <= stats.draft_proposed);
    // the taps of a reused prefix are gone, so a repeated prompt is read from the start (as with MTP)
    let (again, second) = run(&with, prompt(), 16);
    assert_eq!(again, want);
    assert_eq!(second.cached_tokens, 0);
    // a drafter of length 0 is plain decoding
    let off = CpuEngine::open_lazy(&t, "m", 1024)
        .unwrap()
        .with_speculation(0)
        .with_dspark(&d)
        .unwrap();
    let (same, st) = run(&off, prompt(), 16);
    assert_eq!(same, want);
    assert_eq!(st.steps.drafter, None);
    cleanup(&[&t, &d]);
}

// covers S25-R008
#[test]
fn the_refusals_name_their_reason() {
    let (t, d) = (
        target("ref"),
        drafter("ref", &engine_common::DsparkOpts::default()),
    );
    let engine = || CpuEngine::open_lazy(&t, "m", 1024).unwrap();
    // a file that is not a drafter
    let e = engine().with_dspark(&t).err().unwrap().to_string();
    assert!(e.contains("not a DSpark drafter"), "{e}");
    // two draft sources, whichever order they are set in
    let e = engine()
        .with_dspark(&d)
        .unwrap()
        .with_mtp(&t)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("pick one"), "{e}");
    let e = engine()
        .with_mtp(&t)
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    assert!(
        e.contains("qwen4exp"),
        "mtp on deepseek4 is refused first: {e}"
    );
    // a model that is not deepseek4
    let q = write_fixture(
        "strata-dsp-q",
        &engine_common::tiny_deepseek2_opts(
            11,
            &engine_common::Deepseek2Opts {
                meta: tokenizer_meta(),
                ..Default::default()
            },
        ),
    );
    let e = CpuEngine::open_lazy(&q, "m", 1024)
        .unwrap()
        .with_dspark(&d)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("deepseek4"), "{e}");
    // V4.1 has no drafter
    let v41 = write_fixture(
        "strata-dsp-v41",
        &engine_common::tiny_deepseek41_opts(
            5,
            &engine_common::Deepseek41Opts {
                meta: tokenizer_meta(),
                ..Default::default()
            },
        ),
    );
    let e = CpuEngine::open_lazy(&v41, "m", 1024)
        .unwrap()
        .with_dspark(&d)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("V4.1"), "{e}");
    // a drafter that does not fit the target is a failure at load, with the tensor named
    let bad = drafter(
        "bad",
        &engine_common::DsparkOpts {
            fc_taps: Some(2),
            ..Default::default()
        },
    );
    let e = engine().with_dspark(&bad).unwrap();
    let err = e
        .generate(&greedy(2, prompt()), &AtomicBool::new(false), &mut |_| {})
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("fc.weight"), "{err}");
    cleanup(&[&t, &d, &q, &v41, &bad]);
}
