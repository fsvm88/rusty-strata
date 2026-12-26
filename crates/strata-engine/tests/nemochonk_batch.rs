//! S27-R016: a prompt taken in chunks (block by block) gives the bits of one token at a time.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::NemoChonk;
use strata_gguf::Value;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S27-R016
#[test]
fn chunks_give_the_logits_and_state_of_one_token_at_a_time() {
    let tokens: Vec<u32> = (0..70).map(|i| (i * 7 + 3) % 30).collect();
    for bytes in [
        common::tiny_nemochonk_with(3, &[]),
        common::tiny_nemochonk_q8(5),
        // the experts as the real file stores them: the integer path, one activation quantised per latent
        common::tiny_nemochonk_mxfp4(5),
    ] {
        with_bytes(&bytes, |set| {
            let m = NemoChonk::load(set).unwrap();
            // of a quantised cache a chunk converts the rows its tokens read once: the same values
            for kv in [KvFormat::F32, KvFormat::F16, KvFormat::Int8] {
                let mut one = m.new_state_with(kv);
                let want: Vec<Vec<u32>> = tokens
                    .iter()
                    .map(|&t| bits(&m.forward(&mut one, t).unwrap()))
                    .collect();
                let after_one = bits(&m.forward(&mut one, 4).unwrap());
                // chunk sizes below, at and above the internal chunk, and a split in the middle
                for cuts in [vec![70], vec![1, 2, 67], vec![33, 37]] {
                    let mut st = m.new_state_with(kv);
                    let mut got = Vec::new();
                    let mut at = 0;
                    for n in cuts.clone() {
                        let all = m.forward_batch_all(&mut st, &tokens[at..at + n]).unwrap();
                        got.extend(all.chunks(all.len() / n).map(bits));
                        at += n;
                    }
                    assert_eq!(got, want, "logits, chunks {cuts:?}");
                    assert_eq!(
                        bits(&m.forward(&mut st, 4).unwrap()),
                        after_one,
                        "state, chunks {cuts:?}"
                    );
                    // the last-logits form gives the same last row and the same state
                    let mut st = m.new_state_with(kv);
                    let last = m.forward_batch(&mut st, &tokens).unwrap();
                    assert_eq!(bits(&last), want[69]);
                    assert_eq!(bits(&m.forward(&mut st, 4).unwrap()), after_one);
                }
            }
        });
    }
}

// covers S26-R006, S27-R016: the tokens of a chunk choose the cells each would alone, also where the first of them still see no
// more than `top_k`
#[test]
fn a_chunk_chooses_the_cells_of_its_tokens_alone() {
    let top = [
        ("attention.indexer.top_k", Value::U32(300)),
        ("context_length", Value::U32(4096)),
    ];
    with_bytes(&common::tiny_nemochonk_with(3, &top), |set| {
        let m = NemoChonk::load(set).unwrap();
        let ids: Vec<u32> = (0..620).map(|i| (i * 7 + i / 9) % 90).collect();
        for kv in [KvFormat::F32, KvFormat::Int8] {
            let mut one = m.new_state_with(kv);
            let want: Vec<f32> = ids
                .iter()
                .flat_map(|&t| m.forward(&mut one, t).unwrap())
                .collect();
            let mut many = m.new_state_with(kv);
            let got: Vec<f32> = ids
                .chunks(32)
                .flat_map(|c| m.forward_batch_all(&mut many, c).unwrap())
                .collect();
            assert!(bits(&got) == bits(&want), "{kv:?}");
        }
    });
}
