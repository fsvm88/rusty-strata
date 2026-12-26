//! S26-R010: a rejected verify window is rewound to the bits of feeding its kept tokens again.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::nemochonk::NemoChonk;
use strata_gguf::Value;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Everything a state holds, as bits.
fn all(st: &SeqState) -> Vec<Vec<u32>> {
    let mut out = vec![vec![st.pos]];
    for l in &st.layers {
        match l {
            LayerState::Linear(s) => out.extend([bits(&s.conv), bits(&s.s)]),
            LayerState::Attn(c) => {
                out.extend([bits(&c.k.to_f32()), bits(&c.v.to_f32()), bits(&c.index.raw)]);
            }
            _ => panic!("a layer kind nemochonk does not have"),
        }
    }
    out
}

// covers S26-R010, S06-R004
#[test]
fn a_rewound_window_is_the_kept_tokens_fed_again() {
    // the indexer chooses from 12 cells on: windows before, across and behind that
    let top = [("attention.indexer.top_k", Value::U32(12))];
    for bytes in [
        common::tiny_nemochonk_with(3, &top),
        common::tiny_nemochonk_mxfp4(5),
    ] {
        with_bytes(&bytes, |set| {
            let m = NemoChonk::load(set).unwrap();
            let ids: Vec<u32> = (0..60).map(|i| (i * 7 + i / 5) % 30).collect();
            for kv in [
                KvFormat::F32,
                KvFormat::F16,
                KvFormat::Int8,
                KvFormat::Q4,
                KvFormat::K8V4,
            ] {
                // fewer tokens before the window than the convolution reaches back, and more
                for before in [1usize, 2, 9, 25] {
                    let mut st = m.new_state_with(kv);
                    m.forward_batch(&mut st, &ids[..before]).unwrap();
                    let ck = st.checkpoint();
                    for n in [2usize, 3, 4, 17, 32] {
                        let window = &ids[before..before + n];
                        for kept in (1..=n).filter(|k| n < 9 || k % 5 == 2 || *k == n) {
                            let (rows, record) = m.forward_window(&mut st, window).unwrap();
                            let record = record.unwrap();
                            assert!(m.rewind(&mut st, &ck, &record, kept));
                            let got = all(&st);
                            let next = m.forward(&mut st, 4).unwrap();
                            st.restore(&ck);
                            let last = m.forward_batch(&mut st, &window[..kept]).unwrap();
                            let what = format!("{kv:?}, {kept} of {n} after {before}");
                            assert!(got == all(&st), "{what}");
                            assert_eq!(
                                bits(&next),
                                bits(&m.forward(&mut st, 4).unwrap()),
                                "{what}"
                            );
                            let nv = rows.len() / n;
                            assert_eq!(
                                bits(&rows[(kept - 1) * nv..kept * nv]),
                                bits(&last),
                                "{what}"
                            );
                            st.restore(&ck);
                        }
                    }
                }
            }
        });
    }
}

// covers S26-R010: what does not belong together is refused, and nothing is touched
#[test]
fn a_record_of_another_window_is_refused() {
    with_bytes(&common::tiny_nemochonk_with(3, &[]), |set| {
        let m = NemoChonk::load(set).unwrap();
        let ids: Vec<u32> = (0..50).map(|i| (i * 7) % 30).collect();
        let mut st = m.new_state();
        m.forward_batch(&mut st, &ids[..5]).unwrap();
        let early = st.checkpoint();
        m.forward(&mut st, 3).unwrap();
        let ck = st.checkpoint();
        // one token and more than a chunk leave no record
        for n in [1, 33] {
            assert!(m.forward_window(&mut st, &ids[..n]).unwrap().1.is_none());
            st.restore(&ck);
        }
        let (_, record) = m.forward_window(&mut st, &ids[..4]).unwrap();
        let record = record.unwrap();
        let before = all(&st);
        assert!(!m.rewind(&mut st, &early, &record, 2), "another checkpoint");
        assert!(!m.rewind(&mut st, &ck, &record, 0), "nothing kept");
        assert!(!m.rewind(&mut st, &ck, &record, 5), "more than the window");
        assert!(all(&st) == before);
        m.forward(&mut st, 3).unwrap();
        let before = all(&st);
        assert!(
            !m.rewind(&mut st, &ck, &record, 2),
            "a token after the window"
        );
        assert!(all(&st) == before);
    });
}
