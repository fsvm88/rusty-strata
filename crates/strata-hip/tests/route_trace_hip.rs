//! The always-on router trace (`STRATA_ROUTE_TRACE`, ADR 0044) on a synthetic `qwen4exp`: every token row and every
//! layer of a token-by-token run and of a prompt chunk is recorded, a restart opens a new sequence, and a model that
//! traces gives the same logits, bit for bit, as one that does not.
#![allow(missing_docs)]

use common::device::qwen4;

mod common;
use qwen4::{Cfg4, Kinds4};
use strata_engine::routetrace::{Rec, read};
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;
use strata_hip::model4::{HipQwen4, plan_layers};

fn load(set: &GgufSet) -> HipQwen4<'_> {
    let hip = Hip::open().expect("hip");
    let mask = plan_layers(set, 16, u64::MAX / 2).expect("plan");
    HipQwen4::load_split(hip, set, 16, &mask).expect("hip qwen4")
}

// covers ADR 0044
#[test]
fn the_route_trace_records_every_row_and_layer_and_changes_no_logit() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let cfg = Cfg4::base(81, Kinds4::a(), GgmlType::Bf16);
    let p = std::env::temp_dir().join(format!("strata-route-trace-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let dir = std::env::temp_dir().join(format!("strata-route-trace-dir-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let prompt = [5u32, 17, 3, 90, 41, 8];

    // the reference run, no trace
    let mut plain = load(&set);
    let want: Vec<Vec<f32>> = prompt.iter().map(|&t| plain.forward(t).unwrap()).collect();
    drop(plain);

    let mut traced = load(&set);
    traced.debug_route_trace(Some(&dir), 1 << 30);
    let got: Vec<Vec<f32>> = prompt.iter().map(|&t| traced.forward(t).unwrap()).collect();
    traced.reset().unwrap();
    // a 4-row prompt chunk after the reset: rows 0..4 of a new sequence, layer-major
    traced.prefill(&prompt[..4]).unwrap();
    let again = traced.forward(prompt[4]).unwrap();
    drop(traced);
    for (a, b) in want.iter().zip(&got) {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "tracing changed a logit"
        );
    }
    assert_eq!(
        again, want[4],
        "a chunked prefill and one token give the logits of the token-by-token run"
    );

    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().collect();
    assert_eq!(files.len(), 1);
    let t = read(&files.pop().unwrap().path()).unwrap();
    let n_layer = usize::from(t.n_layer);
    assert_eq!(n_layer, 4);
    let toks: Vec<(u32, u32, u32)> = t
        .recs
        .iter()
        .filter_map(|r| match r {
            Rec::Token { seq, pos, token } => Some((*seq, *pos, *token)),
            Rec::Layer { .. } => None,
        })
        .collect();
    // six tokens in one sequence; the chunk and the token after it open another
    assert_eq!(toks.len(), prompt.len() + 5);
    assert!(toks[..6].iter().all(|x| x.0 == toks[0].0));
    assert_ne!(toks[6].0, toks[0].0);
    assert!(toks[6..].iter().all(|x| x.0 == toks[6].0));
    assert_eq!(
        toks[6..].iter().map(|x| (x.1, x.2)).collect::<Vec<_>>(),
        [(0, 5), (1, 17), (2, 3), (3, 90), (4, 41)]
    );
    for (i, &(_, pos, tok)) in toks[..6].iter().enumerate() {
        assert_eq!((pos as usize, tok), (i, prompt[i]));
    }
    let layers: Vec<(u8, u32, &Vec<u16>)> = t
        .recs
        .iter()
        .filter_map(|r| match r {
            Rec::Layer {
                layer, pos, ids, ..
            } => Some((*layer, *pos, ids)),
            Rec::Token { .. } => None,
        })
        .collect();
    assert_eq!(layers.len(), (prompt.len() + 5) * n_layer);
    for &(layer, _, ids) in &layers {
        assert!(usize::from(layer) < n_layer);
        assert_eq!(ids.len(), usize::from(t.used));
        let mut d = ids.to_vec();
        d.sort_unstable();
        d.dedup();
        assert_eq!(d.len(), ids.len(), "an expert is chosen twice");
        assert!(ids.iter().all(|&e| e < t.n_expert));
    }
    // the repeat of token 0 after the reset routes exactly as the first time
    for l in 0..n_layer {
        let first = layers
            .iter()
            .find(|x| usize::from(x.0) == l && x.1 == 0)
            .unwrap();
        let last = layers
            .iter()
            .rfind(|x| usize::from(x.0) == l && x.1 == 0)
            .unwrap();
        assert_eq!(first.2, last.2);
    }
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(&p);
}
