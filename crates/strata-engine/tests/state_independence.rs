//! S07-R008: sequence states are independent. Two states of one model, advanced in turns or on two threads, give
//! the same logits as each one run alone; a checkpoint restored on one leaves the other alone.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::model::Qwen35Moe;
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;

const A: [u32; 7] = [5, 17, 3, 90, 41, 8, 2];
const B: [u32; 7] = [60, 1, 44, 44, 9, 70, 12];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Logits after each token of `seq`, run alone on a fresh state.
fn solo<M, S>(
    m: &M,
    seq: &[u32],
    new: &dyn Fn(&M) -> S,
    step: &dyn Fn(&M, &mut S, u32) -> Vec<f32>,
) -> Vec<Vec<u32>> {
    let mut st = new(m);
    seq.iter().map(|&t| bits(&step(m, &mut st, t))).collect()
}

/// The model-specific operations the checks need.
struct Ops<M, S, C> {
    new: fn(&M) -> S,
    step: fn(&M, &mut S, u32) -> Vec<f32>,
    checkpoint: fn(&S) -> C,
    restore: fn(&mut S, &C),
}

fn check_model<M: Sync, S, C>(m: &M, ops: &Ops<M, S, C>, label: &str) {
    let new = |m: &M| (ops.new)(m);
    let step = |m: &M, s: &mut S, t: u32| (ops.step)(m, s, t);
    let sa = solo(m, &A, &new, &step);
    let sb = solo(m, &B, &new, &step);

    // turns: A, B, A, B, ... on two states of the same model
    let (mut a, mut b) = (new(m), new(m));
    for i in 0..A.len() {
        assert_eq!(
            bits(&step(m, &mut a, A[i])),
            sa[i],
            "{label}: A step {i} interleaved with B"
        );
        assert_eq!(
            bits(&step(m, &mut b, B[i])),
            sb[i],
            "{label}: B step {i} interleaved with A"
        );
    }

    // two threads, each with its own state, sharing only the model
    std::thread::scope(|s| {
        let ha = s.spawn(|| solo(m, &A, &new, &step));
        let hb = s.spawn(|| solo(m, &B, &new, &step));
        assert_eq!(ha.join().unwrap(), sa, "{label}: A on its own thread");
        assert_eq!(hb.join().unwrap(), sb, "{label}: B on its own thread");
    });

    // B checkpoints, runs ahead and is rolled back; A keeps going in between and must match its solo run
    let (mut a, mut b) = (new(m), new(m));
    for i in 0..2 {
        assert_eq!(bits(&step(m, &mut a, A[i])), sa[i], "{label}: A step {i}");
        assert_eq!(bits(&step(m, &mut b, B[i])), sb[i], "{label}: B step {i}");
    }
    let ck = (ops.checkpoint)(&b);
    for &t in &[88u32, 91, 93] {
        let _ = step(m, &mut b, t);
    }
    assert_eq!(
        bits(&step(m, &mut a, A[2])),
        sa[2],
        "{label}: A after B ran ahead"
    );
    (ops.restore)(&mut b, &ck);
    assert_eq!(
        bits(&step(m, &mut b, B[2])),
        sb[2],
        "{label}: B after restore"
    );
    assert_eq!(
        bits(&step(m, &mut a, A[3])),
        sa[3],
        "{label}: A after B was restored"
    );
    assert_eq!(
        bits(&step(m, &mut b, B[3])),
        sb[3],
        "{label}: B continues after restore"
    );
}

// covers S07-R008
#[test]
fn qwen35moe_states_are_independent() {
    let path = common::tiny_model_file("indep35", 5, false);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    let ops = Ops {
        new: |m: &Qwen35Moe| m.new_state(),
        step: |m, st, t| m.forward(st, t, None).unwrap(),
        checkpoint: |st| st.checkpoint(),
        restore: |st, ck| st.restore(ck),
    };
    check_model(&m, &ops, "qwen35moe");
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S07-R008
#[test]
fn qwen4exp_states_are_independent() {
    let path = common::tiny_qwen4_file("indep4", 5);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let ops = Ops {
        new: |m: &Qwen4Exp| m.new_state(),
        step: |m, st, t| m.forward(st, t, None).unwrap(),
        checkpoint: |st| st.checkpoint(),
        restore: |st, ck| st.restore(ck),
    };
    check_model(&m, &ops, "qwen4exp");
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}
