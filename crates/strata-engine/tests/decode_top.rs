//! `speculate::decode` through `Decoder::feed_top` (S05-R014): a decoder that returns only the row's first candidates
//! must emit exactly the tokens of the same decoder returning full rows, and the loop must bring the last row back
//! (`sync_last`) once on every exit.
#![allow(missing_docs)]

use strata_engine::model::ModelError;
use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::{
    DecodeParams, Decoder, DraftAccept, Ending, LookupDrafter, TopRow, decode,
};

/// Logits that depend on the whole context (a hash of the fed tokens), with ties and masked entries.
struct Hashy {
    vocab: usize,
    fed: Vec<u32>,
    offer_top: bool,
    top_calls: usize,
    syncs: usize,
    synced_row: Option<Vec<f32>>,
}

impl Hashy {
    fn row(&self) -> Vec<f32> {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &t in &self.fed {
            h = (h ^ u64::from(t)).wrapping_mul(0x100_0000_01b3);
        }
        (0..self.vocab)
            .map(|i| {
                let x = (h ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_mul(0x2545_F491_4F6C_DD1D);
                match x % 11 {
                    0 => f32::NEG_INFINITY,
                    1 | 2 => 1.0,
                    _ => ((x >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 3.0,
                }
            })
            .collect()
    }
}

/// The selection order of the sampler: larger first, lower id on ties, -inf left out.
fn host_top(row: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut c: Vec<(f32, u32)> = row
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > f32::NEG_INFINITY)
        .map(|(i, &v)| (v, i as u32))
        .collect();
    c.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    c.truncate(k);
    c
}

impl Decoder for Hashy {
    type Checkpoint = ();
    fn feed(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.fed.extend_from_slice(t);
        Ok(self.row())
    }
    fn feed_all(&mut self, _t: &[u32]) -> Result<Vec<f32>, ModelError> {
        unreachable!("no windows in plain decoding")
    }
    fn feed_top(&mut self, token: u32, k: usize) -> Option<Result<TopRow, ModelError>> {
        if !self.offer_top {
            return None;
        }
        self.top_calls += 1;
        self.fed.push(token);
        let row = self.row();
        Some(Ok(TopRow {
            n_vocab: row.len(),
            candidates: host_top(&row, k),
        }))
    }
    fn sync_last(&mut self) -> Result<(), ModelError> {
        self.syncs += 1;
        self.synced_row = Some(self.row());
        Ok(())
    }
    fn checkpoint(&self) {
        unreachable!("no checkpoint in plain decoding")
    }
    fn restore(&mut self, _ck: &()) {
        unreachable!("no restore in plain decoding")
    }
}

fn run(
    offer_top: bool,
    params: &SamplerParams,
    stop: &[u32],
    max_new: usize,
    cancel_after: usize,
) -> (Vec<u32>, Ending, Hashy) {
    let mut d = Hashy {
        vocab: 300,
        fed: vec![1, 2, 3],
        offer_top,
        top_calls: 0,
        syncs: 0,
        synced_row: None,
    };
    let first = d.row();
    let mut drafter = LookupDrafter::new(0);
    let mut out = Vec::new();
    let count = std::cell::Cell::new(0usize);
    let (_, ending) = decode(
        &mut d,
        &mut drafter,
        &[1, 2, 3],
        first,
        &DecodeParams {
            sampling: params,
            stop,
            max_new,
            max_draft: 0,
            accept: DraftAccept::Exact,
        },
        &|| count.get() >= cancel_after,
        &mut |t| {
            out.push(t);
            count.set(count.get() + 1);
        },
    )
    .expect("decode");
    (out, ending, d)
}

// covers S05-R014
#[test]
fn the_candidate_path_emits_the_full_row_tokens_and_syncs_once() {
    let grid = [
        SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
        SamplerParams {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            seed: 7,
            ..SamplerParams::default()
        },
        SamplerParams {
            temperature: 0.8,
            top_k: 0,
            min_p: 0.1,
            seed: 9,
            ..SamplerParams::default()
        },
        SamplerParams {
            temperature: 1.0,
            top_k: 5,
            gumbel: true,
            seed: 3,
            ..SamplerParams::default()
        },
    ];
    for (pi, p) in grid.iter().enumerate() {
        for (stop, max_new, cancel_after) in [
            (&[][..], 40usize, usize::MAX),
            (&[7u32, 8, 9][..], 200, usize::MAX),
            (&[][..], 40, 13),
        ] {
            let (full, e_full, d_full) = run(false, p, stop, max_new, cancel_after);
            let (top, e_top, d_top) = run(true, p, stop, max_new, cancel_after);
            assert_eq!(top, full, "params {pi}");
            assert_eq!(e_top, e_full, "params {pi}");
            assert_eq!(d_full.syncs, 0, "no candidate feed, no sync");
            if d_top.top_calls > 0 {
                assert_eq!(
                    d_top.syncs, 1,
                    "params {pi}: one sync on the way out ({e_top:?})"
                );
                assert_eq!(
                    d_top.synced_row.as_deref(),
                    Some(&d_full.row()[..]),
                    "the synced row is the last fed"
                );
            }
            assert_eq!(d_top.fed, d_full.fed, "the same tokens were fed");
        }
    }
    // penalties: the full row is used, never the candidates
    let p = SamplerParams {
        temperature: 1.0,
        penalty_repeat: 1.2,
        ..SamplerParams::default()
    };
    let (_, _, d) = run(true, &p, &[], 20, usize::MAX);
    assert_eq!((d.top_calls, d.syncs), (0, 0));
}
