//! S27-R040, R042..R044: the device graph's device-free parts.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::{bits, with_bytes};
use strata_engine::attention::KvFormat;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::nemo_graph::{Sequence, attn_layer, attn_rows, check_state, graph_bytes};
use strata_engine::nemochonk::NemoChonk;
use strata_engine::slotfile::Slot;

/// `st` as it comes back from the card: every cache rebuilt from its rows.
fn rebuilt(m: &NemoChonk<'_>, st: &SeqState) -> SeqState {
    let layers = st
        .layers
        .iter()
        .map(|l| match l {
            LayerState::Attn(_) => {
                let r = attn_rows(l).unwrap();
                attn_layer(
                    r.keys.to_vec(),
                    r.values.to_vec(),
                    r.index.to_vec(),
                    m.hp.idx_dim,
                )
            }
            other => other.clone(),
        })
        .collect();
    SeqState {
        pos: st.pos,
        layers,
    }
}

// covers S27-R042
#[test]
fn a_rebuilt_state_continues_and_saves_as_the_cpu_engines() {
    with_bytes(&common::tiny_nemochonk_dense_mxfp4(13, 64), |set| {
        let m = NemoChonk::load(set).unwrap();
        for n in [0usize, 1, 9] {
            let tokens: Vec<u32> = (0..n as u32).map(|i| (i * 7 + 3) % 90).collect();
            let mut st = m.new_state();
            if n > 0 {
                m.forward_batch(&mut st, &tokens).unwrap();
            }
            check_state(&m, &st, 64).unwrap();
            let mut back = rebuilt(&m, &st);
            let slot = Slot::encode_nemochonk("m", &tokens, &back, &[]);
            assert_eq!(
                slot,
                Slot::encode_nemochonk("m", &tokens, &st, &[]),
                "{n} tokens"
            );
            let restored = Slot::decode(&slot, "m")
                .unwrap()
                .into_nemochonk(&m)
                .unwrap();
            check_state(&m, &restored, 64).unwrap();
            let want = m.forward(&mut st, 5).unwrap();
            assert_eq!(
                bits(&m.forward(&mut back, 5).unwrap()),
                bits(&want),
                "{n} tokens"
            );
        }
    });
}

// covers S27-R042
#[test]
fn a_state_that_does_not_fit_is_refused() {
    with_bytes(&common::tiny_nemochonk_dense_mxfp4(5, 64), |set| {
        let m = NemoChonk::load(set).unwrap();
        let tokens = [3u32, 10, 17, 24, 31];
        let mut st = m.new_state();
        m.forward_batch(&mut st, &tokens).unwrap();
        let full = check_state(&m, &st, 4).unwrap_err();
        assert!(full.contains("leave the context of"), "{full}");
        let mut short = st.clone();
        short.pos = 4;
        assert!(
            check_state(&m, &short, 64)
                .unwrap_err()
                .contains("another shape")
        );
        short = st.clone();
        short.layers.pop();
        assert!(check_state(&m, &short, 64).unwrap_err().contains("layers"));
        let mut other = m.new_state_with(KvFormat::F16);
        m.forward_batch(&mut other, &tokens).unwrap();
        assert!(check_state(&m, &other, 64).unwrap_err().contains("f32"));
    });
}

// covers S27-R043, S27-R044
#[test]
fn a_sequence_is_failed_from_begin_to_commit_and_rewinds_to_its_mark() {
    let mut s = Sequence::new(8);
    assert!(s.begin(0).is_err() && !s.is_failed());
    let full = s.begin(9).unwrap_err();
    assert!(
        full.contains("leave the context of") && !s.is_failed(),
        "{full}"
    );
    assert!(s.rollback_point().is_err(), "no mark");
    s.begin(3).unwrap();
    assert!(s.is_failed(), "a call that never ends leaves it failed");
    s.commit(3);
    s.mark().unwrap();
    s.begin(2).unwrap();
    s.commit(2);
    assert_eq!(s.rollback_point().unwrap(), 3);
    s.rolled_back();
    assert_eq!(s.pos(), 3);
    assert_eq!(s.rollback_point().unwrap(), 3, "the mark stays");
    s.begin(1).unwrap();
    // the call failed: nothing is usable
    assert!(s.usable().is_err() && s.begin(1).is_err());
    assert!(s.mark().is_err() && s.rollback_point().is_err());
    s.restart(0);
    assert!(s.usable().is_ok() && s.pos() == 0);
    assert!(s.rollback_point().is_err(), "a reset drops the mark");
}

// covers S27-R040
#[test]
fn the_plan_grows_with_the_context_by_the_cache() {
    with_bytes(&common::tiny_nemochonk_dense_mxfp4(13, 64), |set| {
        let m = NemoChonk::load(set).unwrap();
        let (a, b) = (graph_bytes(&m, 16).unwrap(), graph_bytes(&m, 32).unwrap());
        assert!(a.weights > 0 && a.state > 0 && a.scratch > 0, "{a:?}");
        // two attention blocks: keys and values of 16, indexer keys of 8
        assert_eq!(a.cache, 2 * 16 * (2 * 16 + 8) * 4);
        assert_eq!(b.cache, 2 * a.cache);
        assert_eq!(b.weights, a.weights);
    });
}

// covers S27-R040: the real file's plan (needs the model file; run with `--ignored --nocapture`)
#[test]
#[ignore = "needs the real model file"]
fn the_real_files_plan() {
    let path = std::env::var("STRATA_NEMOCHONK_MODEL").unwrap_or_else(|_| {
        "/var/lib/strata/Strata-data/models/nemochonk-nano-q4/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
            .into()
    });
    let set = strata_gguf::GgufSet::open(std::path::Path::new(&path)).unwrap();
    let m = NemoChonk::load(&set).unwrap();
    for cells in [4096usize, 32768, 65536] {
        let b = graph_bytes(&m, cells).unwrap();
        let mib = |v: u64| v >> 20;
        println!(
            "{cells} cells: weights {} MiB, state {} MiB, cache {} MiB, scratch {} MiB, total {} MiB",
            mib(b.weights),
            mib(b.state),
            mib(b.cache),
            mib(b.scratch),
            mib(b.total())
        );
    }
}
