//! S10-R004 for `nemochonk` (spec S26): a saved session continues with the bits of the one that was never saved, wherever
//! it was cut and however its attention cache is stored.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::nemochonk::NemoChonk;
use strata_engine::slotfile::Slot;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The recurrent values and the indexer keys of every layer.
fn parts(st: &SeqState) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let (mut recurrent, mut keys) = (Vec::new(), Vec::new());
    for l in &st.layers {
        match l {
            LayerState::Linear(s) => recurrent.push([bits(&s.conv), bits(&s.s)].concat()),
            LayerState::Attn(c) => keys.push(bits(&c.index.raw)),
            _ => panic!("a layer kind nemochonk does not have"),
        }
    }
    (recurrent, keys)
}

// covers S23-R018: the indexer keys stay `F32` whatever the cache's format, and are counted
#[test]
fn the_reported_kv_bytes_count_the_indexer_keys() {
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let m = NemoChonk::load(set).unwrap();
        let tokens: Vec<u32> = (0..64).map(|i| (i * 7 + 3) % 90).collect();
        for kv in [KvFormat::F32, KvFormat::F16, KvFormat::Int8, KvFormat::Q4] {
            let mut st = m.new_state_with(kv);
            m.forward_batch(&mut st, &tokens).unwrap();
            let (mut stored, mut raw, mut pooled) = (0, 0, 0);
            for l in &st.layers {
                if let LayerState::Attn(c) = l {
                    stored += c.k.bytes() + c.v.bytes();
                    raw += c.index.raw.len() * 4;
                    pooled += c.index.pooled.len() * 4;
                }
            }
            // two attention layers, a key of eight values per position
            assert_eq!(raw, 2 * tokens.len() * 8 * 4, "{kv:?}");
            assert_eq!(st.kv_bytes(), stored + raw + pooled, "{kv:?}");
        }
    });
}

// covers S10-R004, S26-R009
#[test]
fn a_restored_session_continues_with_the_bits_of_one_never_saved() {
    let tokens: Vec<u32> = (0..75).map(|i| (i * 7 + 3) % 90).collect();
    for bytes in [
        common::tiny_nemochonk_with(3, &[]),
        common::tiny_nemochonk_mxfp4(5),
    ] {
        with_bytes(&bytes, |set| {
            let m = NemoChonk::load(set).unwrap();
            let id = set.model_id().to_string();
            for kv in [
                KvFormat::F32,
                KvFormat::F16,
                KvFormat::Int8,
                KvFormat::Q4,
                KvFormat::K8V4,
            ] {
                // inside a 32-token chunk, one before, at and one after its end, and in the third one; from 5 on the
                // positions are more than the indexer's `top_k` of 4
                for cut in [1, 5, 20, 31, 32, 33, 64, 70] {
                    let at = format!("{kv:?}, cut at {cut}");
                    let (head, tail) = tokens.split_at(cut);
                    let mut never = m.new_state_with(kv);
                    let logits = m.forward_batch(&mut never, head).unwrap();
                    let file = Slot::encode_nemochonk(&id, head, &never, &logits);
                    let slot = Slot::decode(&file, &id).unwrap();
                    assert_eq!(slot.ids, head, "{at}");
                    assert_eq!(bits(&slot.logits), bits(&logits), "{at}");
                    let back = slot.into_nemochonk(&m).unwrap();
                    let (recurrent, keys) = parts(&back);
                    assert_eq!((recurrent.len(), keys.len()), (4, 2), "{at}");
                    assert!(keys.iter().all(|k| !k.is_empty()), "{at}: no keys");
                    assert!((recurrent, keys) == parts(&never), "{at}: other state");
                    assert_eq!(back.pos, never.pos, "{at}");
                    // the same state gives the same file
                    assert!(
                        Slot::encode_nemochonk(&id, head, &back, &logits) == file,
                        "{at}"
                    );
                    // the rest as one chunk, and one token at a time
                    let mut a = back.clone();
                    let mut b = never.clone();
                    let got = m.forward_batch_all(&mut a, tail).unwrap();
                    let want = m.forward_batch_all(&mut b, tail).unwrap();
                    assert!(bits(&got) == bits(&want), "{at}: the chunk differs");
                    let mut a = back;
                    for (p, (&t, want)) in tail.iter().zip(want.chunks(96)).enumerate() {
                        let got = m.forward(&mut a, t).unwrap();
                        assert!(bits(&got) == bits(want), "{at}: token {p} after it differs");
                    }
                }
            }
        });
    }
}

// covers S26-R009: a file that pools the indexer's keys is another model's, whatever its name says
#[test]
fn a_slot_with_pooled_indexer_keys_is_refused() {
    with_bytes(&common::tiny_nemochonk_with(3, &[]), |set| {
        let m = NemoChonk::load(set).unwrap();
        let id = set.model_id().to_string();
        let ids: Vec<u32> = (0..9).collect();
        let mut st = m.new_state();
        let logits = m.forward_batch(&mut st, &ids).unwrap();
        let bind = |st: &SeqState, ids: &[u32]| {
            let file = Slot::encode_nemochonk(&id, ids, st, &logits);
            Slot::decode(&file, &id).and_then(|slot| slot.into_nemochonk(&m))
        };
        assert!(bind(&st, &ids).is_ok());
        // nothing read yet: no ratio, no keys
        assert!(bind(&m.new_state(), &[]).is_ok());
        for (ratio, pooled) in [(1, true), (4, true), (1000, false)] {
            let mut other = st.clone();
            for layer in &mut other.layers {
                if let LayerState::Attn(a) = layer {
                    let index = &mut a.index;
                    index.ratio = ratio;
                    if pooled {
                        let n = index.raw.len() / index.dim / ratio * index.dim;
                        index.pooled = index.raw[..n].to_vec();
                    }
                }
            }
            assert!(bind(&other, &ids).is_err(), "ratio {ratio}");
        }
    });
}
