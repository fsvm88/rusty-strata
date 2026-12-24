//! S27-R016: the logits of every token of a prompt take the output head once per chunk, not once per token. Its own test
//! binary, because the offload registry is the process's.
#![allow(missing_docs)]
use std::sync::{Arc, Mutex, MutexGuard};

use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::model::ModelError;
use strata_engine::nemochonk::NemoChonk;
use strata_engine::offload::{Job, MatvecOffload, register};
use strata_gguf::{GgmlType, GgufSet};

/// What the mock does with the output matrix; it holds nothing else.
#[derive(Clone, Copy, PartialEq)]
enum Head {
    /// Row `r` of the `i`-th token it is given becomes `i * 1000 + r`.
    Pattern,
    /// The same with a NaN in the row of that token.
    NanAt(usize),
    /// Declines, as a device does that has failed.
    Decline,
}

struct Mock {
    output: usize,
    head: Head,
    /// The activations of each group that asked for the output matrix.
    groups: Mutex<Vec<usize>>,
    /// Products of it alone.
    singles: Mutex<usize>,
}

impl MatvecOffload for Mock {
    fn matvec(
        &self,
        data: &[u8],
        _ty: GgmlType,
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> bool {
        if data.as_ptr() as usize == self.output {
            *self.singles.lock().unwrap() += 1;
        }
        false
    }

    fn matvec_group(&self, jobs: &mut [Job<'_>], x: &[f32]) -> bool {
        let [job] = jobs else { return false };
        if job.data.as_ptr() as usize != self.output {
            return false;
        }
        let mut groups = self.groups.lock().unwrap();
        let before: usize = groups.iter().sum();
        groups.push(x.len() / job.cols);
        if self.head == Head::Decline {
            return false;
        }
        for (t, row) in job.out.chunks_mut(job.rows).enumerate() {
            for (r, o) in row.iter_mut().enumerate() {
                *o = ((before + t) * 1000 + r) as f32;
            }
            if self.head == Head::NanAt(before + t) {
                row[7] = f32::NAN;
            }
        }
        true
    }
}

fn one_at_a_time() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The logits of 70 tokens with the mock registered, and the mock.
fn run(set: &GgufSet, head: Head) -> (Result<Vec<f32>, ModelError>, Arc<Mock>) {
    let m = NemoChonk::load(set).unwrap();
    let mock = Arc::new(Mock {
        output: set.tensor_data("output.weight").unwrap().as_ptr() as usize,
        head,
        groups: Mutex::default(),
        singles: Mutex::default(),
    });
    let reg = register(mock.clone());
    let all = m.forward_batch_all(&mut m.new_state_with(KvFormat::F32), &tokens());
    drop(reg);
    (all, mock)
}

fn tokens() -> Vec<u32> {
    (0..70).map(|i| (i * 7 + 3) % 30).collect()
}

// covers S27-R016
#[test]
fn the_head_takes_a_chunk_at_once() {
    let _one = one_at_a_time();
    with_bytes(&common::tiny_nemochonk_q8(5), |set| {
        let (all, mock) = run(set, Head::Pattern);
        let all = all.unwrap();
        // at most 32 rows of logits beside the result, in token order
        assert_eq!(*mock.groups.lock().unwrap(), [32, 32, 6]);
        assert_eq!(*mock.singles.lock().unwrap(), 0);
        let vocab = all.len() / 70;
        for (i, v) in all.iter().enumerate() {
            assert_eq!(*v, (i / vocab * 1000 + i % vocab) as f32, "value {i}");
        }
    });
}

// covers S27-R016: the finite check sees every token of the chunk
#[test]
fn one_bad_logit_of_any_token_is_an_error() {
    let _one = one_at_a_time();
    with_bytes(&common::tiny_nemochonk_q8(5), |set| {
        for bad in [0, 13, 31, 32, 69] {
            let (all, _) = run(set, Head::NanAt(bad));
            assert!(
                matches!(all, Err(ModelError::NonFinite { what: "logits", .. })),
                "token {bad}"
            );
        }
    });
}

// covers S27-R016: what the device declines the CPU computes, with the bits of one token at a time
#[test]
fn a_declined_head_gives_the_bits_of_one_token_at_a_time() {
    let _one = one_at_a_time();
    for bytes in [
        common::tiny_nemochonk_with(3, &[]),
        common::tiny_nemochonk_q8(5),
    ] {
        with_bytes(&bytes, |set| {
            let m = NemoChonk::load(set).unwrap();
            let mut st = m.new_state_with(KvFormat::F32);
            let want: Vec<u32> = tokens()
                .iter()
                .flat_map(|&t| m.forward(&mut st, t).unwrap())
                .map(f32::to_bits)
                .collect();
            let got = run(set, Head::Decline).0.unwrap();
            assert!(got.iter().map(|v| v.to_bits()).eq(want));
        });
    }
}
