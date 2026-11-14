//! The main model's residual streams, exposed for the MTP draft layer (S06-R015).
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;

const PROMPT: [u32; 9] = [5, 17, 3, 90, 41, 41, 8, 63, 2];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Runs `f` on the tiny qwen4exp model, with or without the per-layer-embedding block.
fn with_model<R>(ple: bool, f: impl FnOnce(&Qwen4Exp) -> R) -> R {
    let path = if ple {
        let p =
            std::env::temp_dir().join(format!("strata-tiny4-res-ple-{}.gguf", std::process::id()));
        std::fs::write(&p, common::tiny_qwen4_ple_bytes(13)).unwrap();
        p
    } else {
        common::tiny_qwen4_file("res", 11)
    };
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    assert_eq!(m.hp.ple.is_some(), ple);
    let r = f(&m);
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
    r
}

// covers S06-R015
#[test]
fn residuals_match_token_by_token_and_the_logits_path_bit_for_bit() {
    for ple in [false, true] {
        with_model(ple, |m| {
            let (nv, rd) = (m.hp.n_vocab, m.hp.hc * m.hp.n_embd);

            // token by token, one row per call: the reference for every split
            let mut seq = m.new_state();
            let (mut seq_logits, mut seq_res) = (Vec::new(), Vec::new());
            for &t in &PROMPT {
                let (l, r) = m.forward_batch_all_residuals(&mut seq, &[t]).unwrap();
                assert_eq!((l.len(), r.len()), (nv, rd));
                seq_logits.extend(l);
                seq_res.extend(r);
            }
            assert!(seq_res.iter().all(|x| x.is_finite()));
            assert_eq!(seq.pos as usize, PROMPT.len());

            // the logits are the usual all-rows logits, and each row is the single-token forward() result
            let mut plain = m.new_state();
            let all = m.forward_batch_all(&mut plain, &PROMPT).unwrap();
            assert_eq!(
                bits(&seq_logits),
                bits(&all),
                "ple={ple}: logits vs forward_batch_all"
            );
            let mut single = m.new_state();
            for (ti, &t) in PROMPT.iter().enumerate() {
                let row = m.forward(&mut single, t, None).unwrap();
                assert_eq!(
                    bits(&row),
                    bits(&all[ti * nv..(ti + 1) * nv]),
                    "ple={ple}: row {ti} vs forward()"
                );
            }

            // chunked runs give the same residual rows, and the same state afterwards
            for split in [vec![9], vec![4, 5], vec![1, 3, 2, 3], vec![1; 9]] {
                let mut st = m.new_state();
                let (mut logits, mut res) = (Vec::new(), Vec::new());
                let mut at = 0;
                for &n in &split {
                    let (l, r) = m
                        .forward_batch_all_residuals(&mut st, &PROMPT[at..at + n])
                        .unwrap();
                    assert_eq!(r.len(), n * rd);
                    logits.extend(l);
                    res.extend(r);
                    at += n;
                }
                assert_eq!(
                    bits(&res),
                    bits(&seq_res),
                    "ple={ple}, chunks {split:?}: residuals"
                );
                assert_eq!(
                    bits(&logits),
                    bits(&all),
                    "ple={ple}, chunks {split:?}: logits"
                );
                let (mut a, mut b) = (st.clone(), seq.clone());
                assert_eq!(
                    bits(&m.forward(&mut a, 7, None).unwrap()),
                    bits(&m.forward(&mut b, 7, None).unwrap()),
                    "ple={ple}, continuation after {split:?}"
                );
            }
        });
    }
}

// covers S06-R015
#[test]
fn a_rejected_chunk_returns_nothing_and_leaves_the_state_alone() {
    with_model(false, |m| {
        let mut st = m.new_state();
        m.forward_batch_all_residuals(&mut st, &PROMPT[..3])
            .unwrap();
        let before = st.clone();
        assert!(m.forward_batch_all_residuals(&mut st, &[]).is_err());
        assert!(
            m.forward_batch_all_residuals(&mut st, &[4, common::N_VOCAB as u32])
                .is_err()
        );
        assert_eq!(st.pos, before.pos);
        assert_eq!(st.bytes(), before.bytes());
    });
}

// covers S23-R010
#[test]
fn a_batch_pass_notes_its_embed_layers_and_head_time_and_a_refused_pass_notes_none() {
    for ple in [false, true] {
        with_model(ple, |m| {
            let _ = strata_engine::phases::take();
            let mut st = m.new_state();
            assert!(m.forward_batch(&mut st, &[m.hp.n_vocab as u32]).is_err());
            assert_eq!(
                strata_engine::phases::take(),
                [0.0; 3],
                "a refused pass notes nothing"
            );
            m.forward_batch(&mut st, &PROMPT).unwrap();
            let [embed, layers, head] = strata_engine::phases::take();
            assert!(
                embed > 0.0 && layers > 0.0 && head > 0.0,
                "{embed} {layers} {head}"
            );
        });
    }
}
