//! S06-R030: the prompt-lookup drafter, and rollback of sequence state (S06-R004).
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::model::Qwen35Moe;
use strata_engine::model4::Qwen4Exp;
use strata_engine::speculate::LookupDrafter;
use strata_gguf::GgufSet;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S06-R030
#[test]
fn a_huge_draft_length_is_clamped_not_an_overflow() {
    use strata_engine::speculate::MAX_DRAFT;
    let mut d = LookupDrafter::new(usize::MAX);
    let mut seq: Vec<u32> = (1..=20).collect();
    seq.extend([1, 2, 3]);
    d.extend(&seq);
    let draft = d.draft();
    assert!(!draft.is_empty() && draft.len() <= MAX_DRAFT, "{draft:?}");
    assert_eq!(draft[0], 4, "the continuation of the earlier trigram");
}

// covers S06-R030
#[test]
fn proposes_what_followed_the_last_three_tokens() {
    let mut d = LookupDrafter::new(4);
    assert!(d.draft().is_empty(), "no context, no draft");
    d.extend(&[1, 2, 3, 10, 11, 12, 13, 14, 9, 1, 2, 3]);
    assert_eq!(d.draft(), [10, 11, 12, 13], "at most max_draft tokens");
    d.push(10);
    assert_eq!(
        d.draft(),
        [11, 12, 13, 14],
        "[2,3,10] occurred earlier, followed by 11"
    );
    d.push(77);
    assert!(d.draft().is_empty(), "[3,10,77] never occurred");
}

// covers S06-R030
#[test]
fn the_most_recent_occurrence_wins_and_there_is_no_self_match() {
    let mut d = LookupDrafter::new(3);
    d.extend(&[5, 6, 7, 100, 5, 6, 7, 200, 201, 5, 6, 7]);
    assert_eq!(
        d.draft(),
        [200, 201, 5],
        "the later of two earlier occurrences"
    );
    let mut d = LookupDrafter::new(3);
    d.extend(&[1, 2, 3]);
    assert!(
        d.draft().is_empty(),
        "the suffix itself is not an earlier occurrence"
    );
    d.extend(&[1, 2, 3]);
    assert_eq!(d.draft(), [1, 2, 3]);
    assert_eq!(LookupDrafter::new(0).draft(), Vec::<u32>::new());
    // pushing one by one equals extending
    let (mut a, mut b) = (LookupDrafter::new(4), LookupDrafter::new(4));
    let ctx = [4, 4, 4, 4, 9, 4, 4, 4];
    a.extend(&ctx);
    ctx.iter().for_each(|&t| b.push(t));
    assert_eq!(a.draft(), b.draft());
    assert_eq!(a.len(), 8);
}

const PROMPT: [u32; 9] = [5, 17, 3, 90, 41, 41, 8, 63, 2];

// covers S06-R004
// covers S07-R002
#[test]
fn rolling_back_and_replaying_equals_sequential_processing() {
    let path = common::tiny_model_file("spec", 3, false);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    for kv in [
        strata_engine::attention::KvFormat::F32,
        strata_engine::attention::KvFormat::Int8,
    ] {
        let mut want = m.new_state_with(kv);
        let rows_want: Vec<Vec<f32>> = PROMPT
            .iter()
            .map(|&t| m.forward(&mut want, t, None).unwrap())
            .collect();
        // all-rows logits of one batch equal the sequential rows
        let mut st = m.new_state_with(kv);
        let all = m.forward_batch_all(&mut st, &PROMPT).unwrap();
        let nv = m.hp.n_vocab;
        for (i, w) in rows_want.iter().enumerate() {
            assert_eq!(bits(&all[i * nv..(i + 1) * nv]), bits(w), "{kv:?} row {i}");
        }
        // verify-window pattern: process a window, reject the tail, roll back, replay the kept part
        for keep in 1..=4 {
            let mut st = m.new_state_with(kv);
            m.forward_batch(&mut st, &PROMPT[..3]).unwrap();
            let ck = st.checkpoint();
            m.forward_batch_all(&mut st, &PROMPT[3..8]).unwrap();
            st.restore(&ck);
            assert_eq!(st.pos, 3);
            let got = m.forward_batch(&mut st, &PROMPT[3..3 + keep]).unwrap();
            let mut seq = m.new_state_with(kv);
            let mut last = Vec::new();
            for &t in &PROMPT[..3 + keep] {
                last = m.forward(&mut seq, t, None).unwrap();
            }
            assert_eq!(bits(&got), bits(&last), "{kv:?} keep {keep}");
            assert_eq!(st.bytes(), seq.bytes(), "no stale KV cells left");
            assert_eq!(
                bits(&m.forward(&mut st, 7, None).unwrap()),
                bits(&m.forward(&mut seq, 7, None).unwrap()),
                "continuation"
            );
        }
    }
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();

    // the same for qwen4exp with its per-layer-embedding history
    let path = std::env::temp_dir().join(format!("strata-spec4-{}.gguf", std::process::id()));
    std::fs::write(&path, common::tiny_qwen4_ple_bytes(5)).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    for keep in 1..=4 {
        let mut st = m.new_state();
        m.forward_batch(&mut st, &PROMPT[..3]).unwrap();
        let ck = st.checkpoint();
        m.forward_batch_all(&mut st, &PROMPT[3..8]).unwrap();
        st.restore(&ck);
        let got = m.forward_batch(&mut st, &PROMPT[3..3 + keep]).unwrap();
        let mut seq = m.new_state();
        let mut last = Vec::new();
        for &t in &PROMPT[..3 + keep] {
            last = m.forward(&mut seq, t, None).unwrap();
        }
        assert_eq!(bits(&got), bits(&last), "qwen4exp keep {keep}");
        assert_eq!(st.prev, seq.prev);
    }
    let mut st = m.new_state();
    let all = m.forward_batch_all(&mut st, &PROMPT).unwrap();
    let mut seq = m.new_state();
    let nv = m.hp.n_vocab;
    for (i, &t) in PROMPT.iter().enumerate() {
        assert_eq!(
            bits(&all[i * nv..(i + 1) * nv]),
            bits(&m.forward(&mut seq, t, None).unwrap()),
            "qwen4exp row {i}"
        );
    }
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

use std::cell::Cell;
use strata_engine::model::{ModelError, SeqState};
use strata_engine::sampler::{
    SamplerParams, philox_uniform, pick_from_distribution, sample_distribution, sample_token,
};
use strata_engine::speculate::{
    DecodeParams, Decoder, Draft, DraftAccept, DraftCtx, Drafter, Ending, SPEC_CTR_DRAFT, decode,
};

struct Run<'a, 'm> {
    model: &'a Qwen35Moe<'m>,
    st: SeqState,
    windows: &'a Cell<usize>,
    rollbacks: &'a Cell<usize>,
}

impl Decoder for Run<'_, '_> {
    type Checkpoint = strata_engine::model::Checkpoint;
    fn feed(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.model.forward_batch(&mut self.st, t)
    }
    fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.windows.set(self.windows.get() + 1);
        self.model.forward_batch_all(&mut self.st, t)
    }
    fn checkpoint(&self) -> Self::Checkpoint {
        self.st.checkpoint()
    }
    fn restore(&mut self, ck: &Self::Checkpoint) {
        self.rollbacks.set(self.rollbacks.get() + 1);
        self.st.restore(ck);
    }
}

fn run(
    m: &Qwen35Moe,
    prompt: &[u32],
    sampling: &SamplerParams,
    stop: &[u32],
    max_new: usize,
    max_draft: usize,
) -> (Vec<u32>, Ending, usize, usize) {
    let (windows, rollbacks) = (Cell::new(0), Cell::new(0));
    let mut d = Run {
        model: m,
        st: m.new_state(),
        windows: &windows,
        rollbacks: &rollbacks,
    };
    let logits = d.feed(prompt).unwrap();
    let mut out = Vec::new();
    let (n, ending) = decode(
        &mut d,
        &mut LookupDrafter::new(max_draft),
        prompt,
        logits,
        &DecodeParams {
            sampling,
            stop,
            max_new,
            max_draft,
            accept: strata_engine::speculate::DraftAccept::Exact,
        },
        &|| false,
        &mut |t| out.push(t),
    )
    .unwrap();
    assert_eq!(n, out.len());
    (out, ending, windows.get(), rollbacks.get())
}

// covers S06-R001
// covers S06-R002
// covers S06-R003
// covers S06-R006
#[test]
fn drafts_never_change_the_tokens() {
    let path = common::tiny_model_file("specdec", 17, false);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    // repeated phrases give the lookup drafter something to propose
    let prompts: [&[u32]; 3] = [
        &[5, 17, 3, 90, 41, 5, 17, 3, 90, 41, 5, 17, 3],
        &[8, 8, 8, 8, 8, 8, 8, 8],
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    ];
    let greedy = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    let sampled = |seed| SamplerParams {
        temperature: 0.9,
        top_k: 20,
        top_p: 0.95,
        seed,
        ..SamplerParams::default()
    };
    for prompt in prompts {
        for params in [greedy, sampled(1), sampled(42)] {
            for stop in [&[][..], &[7u32, 60][..]] {
                for max_new in [1, 7, 20] {
                    let (plain, end_plain, w0, _) = run(&m, prompt, &params, stop, max_new, 0);
                    assert_eq!(w0, 0, "no drafting when off");
                    for max_draft in [1, 3, 6] {
                        let (spec, end_spec, w, r) =
                            run(&m, prompt, &params, stop, max_new, max_draft);
                        assert_eq!(
                            spec, plain,
                            "{prompt:?} {params:?} stop {stop:?} max_new {max_new} draft {max_draft}"
                        );
                        assert_eq!(end_spec, end_plain);
                        assert!(spec.len() <= max_new, "never more than asked");
                        let _ = (w, r);
                    }
                }
            }
        }
    }
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

/// A model-free decoder: the next token depends on the last two tokens and the position, with a flat tail of
/// alternatives so sampled runs deviate sometimes. Gives the drafter cycles to find and the verifier misses to reject.
struct Fake<'a> {
    seen: Vec<u32>,
    windows: &'a Cell<usize>,
    rollbacks: &'a Cell<usize>,
}

const V: usize = 24;

impl Fake<'_> {
    fn row(&self, upto: usize) -> Vec<f32> {
        let h = &self.seen[..upto];
        let (a, b) = (h[upto - 2] as usize, h[upto - 1] as usize);
        let target = (a * 7 + b * 3 + upto % 3) % V;
        (0..V)
            .map(|i| {
                let noise = ((i * 2_654_435 + a * 31 + b * 17) % 1000) as f32 / 1000.0;
                noise * 2.0 + if i == target { 5.0 } else { 0.0 }
            })
            .collect()
    }
}

impl Decoder for Fake<'_> {
    type Checkpoint = usize;
    fn feed(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.seen.extend_from_slice(t);
        Ok(self.row(self.seen.len()))
    }
    fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.windows.set(self.windows.get() + 1);
        let base = self.seen.len();
        self.seen.extend_from_slice(t);
        Ok((1..=t.len()).flat_map(|i| self.row(base + i)).collect())
    }
    fn checkpoint(&self) -> usize {
        self.seen.len()
    }
    fn restore(&mut self, ck: &usize) {
        self.rollbacks.set(self.rollbacks.get() + 1);
        self.seen.truncate(*ck);
    }
}

fn run_fake(
    prompt: &[u32],
    sampling: &SamplerParams,
    stop: &[u32],
    max_new: usize,
    max_draft: usize,
) -> (Vec<u32>, Ending, usize, usize) {
    run_fake_with(
        prompt,
        sampling,
        stop,
        max_new,
        max_draft,
        DraftAccept::Exact,
    )
}

fn run_fake_with(
    prompt: &[u32],
    sampling: &SamplerParams,
    stop: &[u32],
    max_new: usize,
    max_draft: usize,
    accept: DraftAccept,
) -> (Vec<u32>, Ending, usize, usize) {
    let (windows, rollbacks) = (Cell::new(0), Cell::new(0));
    let mut d = Fake {
        seen: Vec::new(),
        windows: &windows,
        rollbacks: &rollbacks,
    };
    let logits = d.feed(prompt).unwrap();
    let mut out = Vec::new();
    let (_, ending) = decode(
        &mut d,
        &mut LookupDrafter::new(max_draft),
        prompt,
        logits,
        &DecodeParams {
            sampling,
            stop,
            max_new,
            max_draft,
            accept,
        },
        &|| false,
        &mut |t| out.push(t),
    )
    .unwrap();
    (out, ending, windows.get(), rollbacks.get())
}

// covers S06-R001
// covers S06-R002
// covers S06-R003
// covers S06-R004
// covers S06-R005
// covers S06-R006
#[test]
fn verification_keeps_exactly_what_plain_decoding_produces() {
    let prompt = [3u32, 9, 14, 2, 9, 14, 2, 9];
    let greedy = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    // repetition penalties make the history matter: row t must see tail ++ window[..=t] (S06-R005)
    let penalised = SamplerParams {
        temperature: 0.0,
        penalty_repeat: 1.3,
        penalty_present: 0.4,
        penalty_freq: 0.2,
        ..SamplerParams::default()
    };
    let sampled = |seed| SamplerParams {
        temperature: 0.8,
        top_k: 8,
        top_p: 0.95,
        seed,
        ..SamplerParams::default()
    };
    let (mut windows, mut rollbacks, mut full, mut stopped, mut cut) = (0, 0, 0, 0, 0);
    for params in [greedy, penalised, sampled(1), sampled(2), sampled(99)] {
        for stop in [&[][..], &[5u32][..], &[11u32, 17, 20][..]] {
            for max_new in [1, 2, 3, 8, 40, 120] {
                let (plain, end, w0, _) = run_fake(&prompt, &params, stop, max_new, 0);
                assert_eq!(w0, 0);
                for max_draft in [1, 2, 5, 8] {
                    let (spec, end2, w, r) = run_fake(&prompt, &params, stop, max_new, max_draft);
                    assert_eq!(
                        spec, plain,
                        "{params:?} stop {stop:?} max_new {max_new} draft {max_draft}"
                    );
                    assert_eq!(end2, end);
                    assert!(spec.len() <= max_new);
                    windows += w;
                    rollbacks += r;
                    full += w - r;
                    stopped += usize::from(end == Ending::Stop);
                    cut += usize::from(spec.len() == max_new);
                }
            }
        }
    }
    assert!(windows > 100, "windows ran: {windows}");
    assert!(rollbacks > 20, "wrong drafts were rolled back: {rollbacks}");
    assert!(full > 20, "right drafts were kept whole: {full}");
    assert!(
        stopped > 0 && cut > 0,
        "stop tokens and max_new both ended runs inside windows"
    );
}

// covers S06-R007
#[test]
fn cancellation_is_honoured_between_windows() {
    let (windows, rollbacks) = (Cell::new(0), Cell::new(0));
    let mut d = Fake {
        seen: Vec::new(),
        windows: &windows,
        rollbacks: &rollbacks,
    };
    let prompt = [3u32, 9, 14, 2, 9, 14, 2, 9];
    let logits = d.feed(&prompt).unwrap();
    let greedy = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    let emitted = Cell::new(0usize);
    let mut out = Vec::new();
    let (n, ending) = decode(
        &mut d,
        &mut LookupDrafter::new(5),
        &prompt,
        logits,
        &DecodeParams {
            sampling: &greedy,
            stop: &[],
            max_new: 100,
            max_draft: 5,
            accept: strata_engine::speculate::DraftAccept::Exact,
        },
        &|| emitted.get() >= 10,
        &mut |t| {
            out.push(t);
            emitted.set(emitted.get() + 1);
        },
    )
    .unwrap();
    assert_eq!(ending, Ending::Cancelled);
    assert_eq!(n, out.len());
    assert!(
        (10..=16).contains(&n),
        "stopped within one window of the request: {n}"
    );
}

/// A drafter scripted by a closure over the tokens generated so far and the proposal budget. It records every
/// committed token and every window's (proposed, accepted) pair, so the test can check the drafter contract too.
struct ScriptedDrafter<'a> {
    prompt_len: usize,
    seen: Vec<u32>,
    script: &'a (dyn Fn(&[u32], usize) -> Vec<u32> + Sync),
    proposed: usize,
    rounds: Vec<(usize, usize)>,
}

impl Drafter for ScriptedDrafter<'_> {
    fn observe(&mut self, token: u32) {
        self.seen.push(token);
    }
    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        let mut d = (self.script)(&self.seen[self.prompt_len..], max_draft);
        d.truncate(max_draft);
        self.proposed = d.len();
        d
    }
    fn on_round(&mut self, accepted: usize, committed: &[u32]) {
        assert_eq!(committed.len(), accepted, "committed = the kept drafts");
        assert!(accepted <= self.proposed);
        self.rounds.push((self.proposed, accepted));
    }
}

/// The plain-decoding output's tokens after `done` generated so far, at most `max` of them.
fn future<'p>(plain: &'p [u32], done: &[u32], max: usize) -> &'p [u32] {
    let from = done.len().min(plain.len());
    &plain[from..plain.len().min(from + max)]
}

// covers S06-R001
// covers S06-R002
#[test]
fn any_drafter_leaves_greedy_and_seeded_output_unchanged() {
    let prompt = [3u32, 9, 14, 2, 9, 14, 2, 9];
    let greedy = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    let sampled = SamplerParams {
        temperature: 0.8,
        top_k: 8,
        top_p: 0.95,
        seed: 5,
        ..SamplerParams::default()
    };
    for params in [greedy, sampled] {
        let (plain, _, _, _) = run_fake(&prompt, &params, &[], 40, 0);
        assert_eq!(plain.len(), 40);

        // (a) the exact continuation of the plain output: every draft is the sampler's pick, so all are kept
        let exact = |done: &[u32], max: usize| future(&plain, done, max).to_vec();
        // (b) always wrong: each draft is the plain token plus one, so the first draft of every window is rejected
        let wrong = |done: &[u32], max: usize| {
            future(&plain, done, max)
                .iter()
                .map(|&t| (t + 1) % V as u32)
                .collect()
        };

        for (name, script) in [
            (
                "exact",
                &exact as &(dyn Fn(&[u32], usize) -> Vec<u32> + Sync),
            ),
            ("wrong", &wrong),
        ] {
            for max_draft in [1, 4, 8] {
                let windows = Cell::new(0);
                let rollbacks = Cell::new(0);
                let mut d = Fake {
                    seen: Vec::new(),
                    windows: &windows,
                    rollbacks: &rollbacks,
                };
                let logits = d.feed(&prompt).unwrap();
                let mut drafter = ScriptedDrafter {
                    prompt_len: prompt.len(),
                    seen: Vec::new(),
                    script,
                    proposed: 0,
                    rounds: Vec::new(),
                };
                let mut out = Vec::new();
                let (n, ending) = decode(
                    &mut d,
                    &mut drafter,
                    &prompt,
                    logits,
                    &DecodeParams {
                        sampling: &params,
                        stop: &[],
                        max_new: 40,
                        max_draft,
                        accept: strata_engine::speculate::DraftAccept::Exact,
                    },
                    &|| false,
                    &mut |t| out.push(t),
                )
                .unwrap();
                assert_eq!(out, plain, "{name} drafts, {params:?}, draft {max_draft}");
                assert_eq!((n, ending), (40, Ending::Length));
                // the drafter saw the prompt and every committed token, once each, in order
                let mut expected = prompt.to_vec();
                expected.extend(&out);
                assert_eq!(drafter.seen, expected, "{name}: observe contract");
                assert!(!drafter.rounds.is_empty(), "{name}: windows happened");
                if name == "exact" {
                    assert!(
                        drafter.rounds.iter().any(|&(p, a)| p > 0 && a == p),
                        "exact drafts were kept whole at least once"
                    );
                } else {
                    assert!(
                        drafter.rounds.iter().all(|&(_, a)| a == 0),
                        "wrong drafts were never kept"
                    );
                    assert_eq!(
                        rollbacks.get(),
                        drafter.rounds.len(),
                        "each rejected window rolled back"
                    );
                }
            }
        }
    }
}

/// A model-free decoder whose logits ignore the context, so every position has the same distribution and the draws of
/// many seeds can be compared with its softmax (S06-R021 statistical test).
struct Flat {
    logits: Vec<f32>,
}

impl Decoder for Flat {
    type Checkpoint = ();
    fn feed(&mut self, _t: &[u32]) -> Result<Vec<f32>, ModelError> {
        Ok(self.logits.clone())
    }
    fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        Ok(self.logits.repeat(t.len()))
    }
    fn checkpoint(&self) {}
    fn restore(&mut self, _ck: &()) {}
}

/// Three tokens of `Flat` decoding with a drafter that always proposes `d` (one draft per window), under `accept`:
/// the emitted tokens and the drafter's (proposed, accepted) rounds.
fn flat_run(
    logits: &[f32],
    d: u32,
    seed: u64,
    accept: DraftAccept,
    max_new: usize,
) -> (Vec<u32>, Vec<(usize, usize)>) {
    let params = SamplerParams {
        temperature: 1.0,
        top_k: 4,
        top_p: 1.0,
        seed,
        ..SamplerParams::default()
    };
    let mut model = Flat {
        logits: logits.to_vec(),
    };
    let script = move |_: &[u32], m: usize| vec![d; m];
    let mut drafter = ScriptedDrafter {
        prompt_len: 0,
        seen: Vec::new(),
        script: &script,
        proposed: 0,
        rounds: Vec::new(),
    };
    let mut out = Vec::new();
    let (n, ending) = decode(
        &mut model,
        &mut drafter,
        &[],
        logits.to_vec(),
        &DecodeParams {
            sampling: &params,
            stop: &[],
            max_new,
            max_draft: 1,
            accept,
        },
        &|| false,
        &mut |t| out.push(t),
    )
    .unwrap();
    assert_eq!((n, ending), (max_new, Ending::Length));
    (out, drafter.rounds)
}

// covers S06-R021
// covers S06-R008
#[test]
fn probabilistic_acceptance_keeps_the_sampler_distribution() {
    // p = softmax over the finite logits (top_k 4 and top_p 1 keep them all); token 3 has p = 0
    let logits = [1.0f32, 0.0, -0.5, f32::NEG_INFINITY];
    let z: f64 = logits
        .iter()
        .filter(|x| x.is_finite())
        .map(|&x| f64::from(x).exp())
        .sum();
    let p: Vec<f64> = logits
        .iter()
        .map(|&x| {
            if x.is_finite() {
                f64::from(x).exp() / z
            } else {
                0.0
            }
        })
        .collect();
    // 20000 seeds; for the largest bin (p = 0.5) one standard deviation is 0.0035, so 0.02 is about 5.7 of them
    const SEEDS: u64 = 20_000;
    const TOL: f64 = 0.02;
    for d in [0u32, 2, 3] {
        // high, low and zero probability drafts
        for accept in [DraftAccept::Exact, DraftAccept::Prob] {
            let mut counts = [[0u64; 4]; 3];
            let (mut proposed, mut accepted) = (0usize, 0usize);
            for seed in 0..SEEDS {
                let (out, rounds) = flat_run(&logits, d, seed, accept, 3);
                for (pos, &tok) in out.iter().enumerate() {
                    counts[pos][tok as usize] += 1;
                }
                for (pr, ac) in rounds {
                    proposed += pr;
                    accepted += ac;
                }
            }
            for (pos, row) in counts.iter().enumerate() {
                for (tok, &c) in row.iter().enumerate() {
                    let freq = c as f64 / SEEDS as f64;
                    assert!(
                        (freq - p[tok]).abs() <= TOL,
                        "{accept:?}, draft {d}, position {pos}, token {tok}: frequency {freq:.4} vs p {:.4}",
                        p[tok]
                    );
                }
            }
            // a draft is kept with probability p(d) under both rules; zero for a token outside the list
            let rate = accepted as f64 / proposed as f64;
            assert!(
                (rate - p[d as usize]).abs() <= TOL,
                "{accept:?}, draft {d}: kept {rate:.4} of the drafts vs p(d) {:.4}",
                p[d as usize]
            );
        }
    }
}

// covers S06-R021
#[test]
fn probabilistic_mode_is_plain_without_drafts_and_for_greedy() {
    let prompt = [3u32, 9, 14, 2, 9, 14, 2, 9];
    let greedy = SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    };
    let sampled = SamplerParams {
        temperature: 0.8,
        top_k: 8,
        top_p: 0.95,
        seed: 5,
        ..SamplerParams::default()
    };
    // without drafts the mode is never used
    let (plain, ..) = run_fake(&prompt, &sampled, &[], 40, 0);
    let (no_drafts, ..) = run_fake_with(&prompt, &sampled, &[], 40, 0, DraftAccept::Prob);
    assert_eq!(no_drafts, plain);
    // greedy ignores the mode: drafts are kept by exact match, so the output is the plain greedy output
    let (plain_greedy, ..) = run_fake(&prompt, &greedy, &[], 40, 0);
    let (greedy_drafts, ..) = run_fake_with(&prompt, &greedy, &[], 40, 4, DraftAccept::Prob);
    assert_eq!(greedy_drafts, plain_greedy);
    // sampled with drafts: full length, and the residual path ran (rejected drafts roll back)
    let (mut windows, mut rollbacks) = (0, 0);
    for seed in 1..=8 {
        let params = SamplerParams { seed, ..sampled };
        let (out, ending, w, r) = run_fake_with(&prompt, &params, &[], 40, 4, DraftAccept::Prob);
        assert_eq!((out.len(), ending), (40, Ending::Length));
        windows += w;
        rollbacks += r;
    }
    assert!(
        windows > 0 && rollbacks > 0,
        "windows {windows}, rollbacks {rollbacks}"
    );
}

// covers S06-R021
#[test]
fn probabilistic_mode_never_emits_a_stop_token() {
    let prompt = [3u32, 9, 14, 2, 9, 14, 2, 9];
    let mut stopped = 0;
    for seed in 1..=16 {
        let params = SamplerParams {
            temperature: 0.8,
            top_k: 8,
            top_p: 0.95,
            seed,
            ..SamplerParams::default()
        };
        let (out, ending, ..) = run_fake_with(&prompt, &params, &[7], 40, 4, DraftAccept::Prob);
        assert!(
            !out.contains(&7),
            "seed {seed}: the stop token was emitted: {out:?}"
        );
        if ending == Ending::Stop {
            stopped += 1;
        }
    }
    assert!(
        stopped > 0,
        "some run must stop on token 7 (the test would prove nothing otherwise)"
    );
}

// covers S06-R020
#[test]
fn lookup_drafts_keep_the_seeded_output_under_gumbel() {
    let prompt = [3u32, 9, 14, 2, 9, 14, 2, 9];
    for seed in 1..=8 {
        let params = SamplerParams {
            temperature: 0.8,
            top_k: 8,
            top_p: 0.95,
            seed,
            gumbel: true,
            ..SamplerParams::default()
        };
        let (plain, ..) = run_fake(&prompt, &params, &[], 40, 0);
        for max_draft in [1, 4, 8] {
            let (drafted, ..) = run_fake(&prompt, &params, &[], 40, max_draft);
            assert_eq!(drafted, plain, "seed {seed}, draft {max_draft}, Gumbel");
        }
    }
}

// covers S06-R021
// covers S06-R004
#[test]
fn probabilistic_mode_leaves_the_model_on_the_committed_tokens() {
    // Prob output differs from plain decoding by design, so this checks the state directly: after a residual reject the
    // model must hold exactly the committed tokens (prompt ++ output), one short at most (the last token is not fed).
    let prompt = [3u32, 9, 14, 2, 9, 14, 2, 9];
    let mut rollbacks_total = 0;
    for seed in 1..=16 {
        let params = SamplerParams {
            temperature: 0.8,
            top_k: 8,
            top_p: 0.95,
            seed,
            ..SamplerParams::default()
        };
        let (windows, rollbacks) = (Cell::new(0), Cell::new(0));
        let mut d = Fake {
            seen: Vec::new(),
            windows: &windows,
            rollbacks: &rollbacks,
        };
        let logits = d.feed(&prompt).unwrap();
        let mut out = Vec::new();
        decode(
            &mut d,
            &mut LookupDrafter::new(4),
            &prompt,
            logits,
            &DecodeParams {
                sampling: &params,
                stop: &[],
                max_new: 40,
                max_draft: 4,
                accept: DraftAccept::Prob,
            },
            &|| false,
            &mut |t| out.push(t),
        )
        .unwrap();
        let mut committed = prompt.to_vec();
        committed.extend(&out);
        let fed = d.seen.len();
        assert!(
            fed + 1 >= committed.len() && fed <= committed.len(),
            "seed {seed}: model holds {fed} tokens for {} committed",
            committed.len()
        );
        assert_eq!(
            d.seen[..],
            committed[..fed],
            "seed {seed}: the model's tokens are not the committed ones"
        );
        rollbacks_total += rollbacks.get();
    }
    assert!(
        rollbacks_total > 0,
        "rejections (and rollbacks) must have happened"
    );
}

/// Plain decoding of [`Flat`] for a seed (no drafts at all).
fn flat_plain(logits: &[f32], params: &SamplerParams, max_new: usize) -> Vec<u32> {
    let mut model = Flat {
        logits: logits.to_vec(),
    };
    let mut out = Vec::new();
    let (n, ending) = decode(
        &mut model,
        &mut LookupDrafter::new(0),
        &[],
        logits.to_vec(),
        &DecodeParams {
            sampling: params,
            stop: &[],
            max_new,
            max_draft: 0,
            accept: DraftAccept::Exact,
        },
        &|| false,
        &mut |t| out.push(t),
    )
    .unwrap();
    assert_eq!((n, ending), (max_new, Ending::Length));
    out
}

/// A drafter that samples its drafts with the coupled draw (S06-R020): every proposal is drawn from `logits` with
/// the target's chain and the verify row's own uniform, exactly as the decode loop will draw that row.
struct CoupledDrafter {
    logits: Vec<f32>,
    seen: Vec<u32>,
    rounds: Vec<(usize, usize)>,
    proposed: usize,
}

impl Drafter for CoupledDrafter {
    fn observe(&mut self, token: u32) {
        self.seen.push(token);
    }
    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        self.propose_detailed(max_draft, None)
            .into_iter()
            .map(|d| d.token)
            .collect()
    }
    fn propose_detailed(&mut self, max_draft: usize, ctx: Option<&DraftCtx<'_>>) -> Vec<Draft> {
        let ctx = ctx.expect("a coupled window carries its context");
        assert_eq!(ctx.accept, DraftAccept::Coupled);
        // the history of the row that verifies draft j: the committed tokens plus this window's earlier drafts
        let mut hist: Vec<i32> = self.seen.iter().map(|&t| t as i32).collect();
        let mut out = Vec::with_capacity(max_draft);
        for j in 0..max_draft {
            let token =
                sample_token(&self.logits, &hist, ctx.sampling, ctx.first_row + j as u64).unwrap();
            hist.push(token as i32);
            out.push(Draft::point(token));
        }
        self.proposed = out.len();
        out
    }
    fn on_round(&mut self, accepted: usize, committed: &[u32]) {
        assert_eq!(committed.len(), accepted);
        self.rounds.push((self.proposed, accepted));
    }
}

// covers S06-R020
#[test]
fn coupled_drafts_are_kept_whole_for_every_seed() {
    let logits = [1.0f32, 0.0, -0.5, f32::NEG_INFINITY];
    let mut windows = 0usize;
    let mut runs = 0usize;
    for seed in 1..=16u64 {
        for gumbel in [false, true] {
            let params = SamplerParams {
                temperature: 1.0,
                top_k: 4,
                top_p: 1.0,
                seed,
                gumbel,
                ..SamplerParams::default()
            };
            let plain = flat_plain(&logits, &params, 24);
            let mut model = Flat {
                logits: logits.to_vec(),
            };
            let mut d = CoupledDrafter {
                logits: logits.to_vec(),
                seen: Vec::new(),
                rounds: Vec::new(),
                proposed: 0,
            };
            let mut out = Vec::new();
            decode(
                &mut model,
                &mut d,
                &[],
                logits.to_vec(),
                &DecodeParams {
                    sampling: &params,
                    stop: &[],
                    max_new: 24,
                    max_draft: 3,
                    accept: DraftAccept::Coupled,
                },
                &|| false,
                &mut |t| out.push(t),
            )
            .unwrap();
            assert_eq!(
                out, plain,
                "seed {seed}, gumbel {gumbel}: the coupled text is the seeded text"
            );
            assert!(!d.rounds.is_empty(), "seed {seed}: windows must have run");
            for &(p, a) in &d.rounds {
                assert_eq!(
                    a, p,
                    "seed {seed}, gumbel {gumbel}: a draft sampled from the row's own draw is always kept"
                );
                windows += 1;
            }
            runs += 1;
        }
    }
    assert!(windows > 100, "windows ran: {windows}");
    assert_eq!(runs, 32);
    // control: the same fixture rejects argmax drafts, so the whole-window acceptance above is not vacuous
    let mut rejected = 0usize;
    for seed in 1..=16u64 {
        let params = SamplerParams {
            temperature: 1.0,
            top_k: 4,
            top_p: 1.0,
            seed,
            ..SamplerParams::default()
        };
        let (out, rounds) = flat_run(&logits, 0, seed, DraftAccept::Coupled, 24);
        assert_eq!(
            out,
            flat_plain(&logits, &params, 24),
            "argmax drafting still emits the seeded text"
        );
        rejected += rounds.iter().filter(|&&(p, a)| a < p).count();
    }
    assert!(
        rejected > 0,
        "argmax drafts must be rejected at least once ({rejected} windows)"
    );
}

/// A drafter that samples its drafts from its own q list with the drafter's stream (`| SPEC_CTR_DRAFT`) and exposes
/// q, the way `MtpDrafter` does under `DraftAccept::Prob` (S06-R021).
struct QDrafter {
    logits: Vec<f32>,
    seen: Vec<u32>,
    rounds: Vec<(usize, usize)>,
    proposed: usize,
}

impl Drafter for QDrafter {
    fn observe(&mut self, token: u32) {
        self.seen.push(token);
    }
    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        self.propose_detailed(max_draft, None)
            .into_iter()
            .map(|d| d.token)
            .collect()
    }
    fn propose_detailed(&mut self, max_draft: usize, ctx: Option<&DraftCtx<'_>>) -> Vec<Draft> {
        let ctx = ctx.expect("a probabilistic window carries its context");
        assert_eq!(ctx.accept, DraftAccept::Prob);
        let mut hist: Vec<i32> = self.seen.iter().map(|&t| t as i32).collect();
        let mut out = Vec::with_capacity(max_draft);
        for j in 0..max_draft {
            let (ids, ex) = sample_distribution(&self.logits, &hist, ctx.sampling).unwrap();
            let draw = ctx.sampling.counter.wrapping_add(ctx.first_row + j as u64) | SPEC_CTR_DRAFT;
            let u = f64::from(philox_uniform(ctx.sampling.seed, draw));
            let token = pick_from_distribution(&ids, &ex, u);
            hist.push(token as i32);
            out.push(Draft {
                token,
                q: Some(ids.into_iter().zip(ex).collect()),
            });
        }
        self.proposed = out.len();
        out
    }
    fn on_round(&mut self, accepted: usize, committed: &[u32]) {
        assert_eq!(committed.len(), accepted);
        self.rounds.push((self.proposed, accepted));
    }
}

/// Runs the q drafter over [`Flat`]: the emitted tokens and the (proposed, accepted) totals.
fn q_run(
    p_logits: &[f32],
    q_logits: &[f32],
    seed: u64,
    max_new: usize,
) -> (Vec<u32>, usize, usize) {
    let params = SamplerParams {
        temperature: 1.0,
        top_k: 4,
        top_p: 1.0,
        seed,
        ..SamplerParams::default()
    };
    let mut model = Flat {
        logits: p_logits.to_vec(),
    };
    let mut d = QDrafter {
        logits: q_logits.to_vec(),
        seen: Vec::new(),
        rounds: Vec::new(),
        proposed: 0,
    };
    let mut out = Vec::new();
    let (n, ending) = decode(
        &mut model,
        &mut d,
        &[],
        p_logits.to_vec(),
        &DecodeParams {
            sampling: &params,
            stop: &[],
            max_new,
            max_draft: 1,
            accept: DraftAccept::Prob,
        },
        &|| false,
        &mut |t| out.push(t),
    )
    .unwrap();
    assert_eq!((n, ending), (max_new, Ending::Length));
    let (mut proposed, mut accepted) = (0, 0);
    for (p, a) in d.rounds {
        proposed += p;
        accepted += a;
    }
    (out, proposed, accepted)
}

// covers S06-R021
#[test]
fn a_draft_distribution_keeps_the_sampler_distribution() {
    // p = the decoder's post-chain list; q = the drafter's, over different logits
    let p_logits = [1.0f32, 0.0, -0.5, f32::NEG_INFINITY];
    let q_logits = [0.5f32, 1.5, -1.0, f32::NEG_INFINITY];
    let softmax = |l: &[f32; 4]| -> Vec<f64> {
        let z: f64 = l
            .iter()
            .filter(|x| x.is_finite())
            .map(|&x| f64::from(x).exp())
            .sum();
        l.iter()
            .map(|&x| {
                if x.is_finite() {
                    f64::from(x).exp() / z
                } else {
                    0.0
                }
            })
            .collect()
    };
    let p = softmax(&p_logits);
    let q = softmax(&q_logits);
    // 20000 seeds; for the largest bin (p about 0.63) one standard deviation is 0.0034, so 0.02 is about 5.9
    const SEEDS: u64 = 20_000;
    const TOL: f64 = 0.02;
    let mut counts = [[0u64; 4]; 3];
    let (mut proposed, mut accepted) = (0usize, 0usize);
    for seed in 0..SEEDS {
        let (out, pr, ac) = q_run(&p_logits, &q_logits, seed, 3);
        for (pos, &tok) in out.iter().enumerate() {
            counts[pos][tok as usize] += 1;
        }
        proposed += pr;
        accepted += ac;
    }
    for (pos, row) in counts.iter().enumerate() {
        for (tok, &c) in row.iter().enumerate() {
            let freq = c as f64 / SEEDS as f64;
            assert!(
                (freq - p[tok]).abs() <= TOL,
                "position {pos}, token {tok}: frequency {freq:.4} vs p {:.4}",
                p[tok]
            );
        }
    }
    // a q draft is kept with probability sum_i min(p_i, q_i)
    let expected: f64 = p.iter().zip(&q).map(|(&pi, &qi)| pi.min(qi)).sum();
    let rate = accepted as f64 / proposed as f64;
    assert!(
        (rate - expected).abs() <= TOL,
        "kept {rate:.4} of the drafts vs sum min(p, q) {expected:.4}"
    );
    assert!(
        accepted < proposed,
        "rejections and residual picks must have run"
    );
}

// covers S06-R021
#[test]
fn q_equal_to_p_accepts_every_draft() {
    let logits = [1.0f32, 0.0, -0.5, f32::NEG_INFINITY];
    for seed in 1..=8u64 {
        let (out, proposed, accepted) = q_run(&logits, &logits, seed, 12);
        assert!(proposed > 0, "seed {seed}: drafts were offered");
        assert_eq!(
            accepted, proposed,
            "seed {seed}: with q = p, min(1, p/q) = 1 everywhere"
        );
        assert_eq!(out.len(), 12);
    }
}

/// [`Fake`] that counts the sampler calls the loop reports.
struct Counted<'a> {
    inner: Fake<'a>,
    samples: usize,
}

impl Decoder for Counted<'_> {
    type Checkpoint = usize;
    fn feed(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.inner.feed(t)
    }
    fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.inner.feed_all(t)
    }
    fn checkpoint(&self) -> usize {
        self.inner.checkpoint()
    }
    fn restore(&mut self, ck: &usize) {
        self.inner.restore(ck);
    }
    fn note_sample(&mut self, _secs: f64) {
        self.samples += 1;
    }
}

/// The lookup drafter as one that takes residuals, and may or may not propose while the decoder feeds.
struct Residual {
    inner: LookupDrafter,
    overlap: bool,
    observed: Vec<u32>,
}

impl Drafter for Residual {
    fn can_overlap(&self) -> bool {
        self.overlap
    }
    fn wants_residuals(&self) -> bool {
        true
    }
    fn observe(&mut self, token: u32) {
        self.observed.push(token);
        self.inner.observe(token);
    }
    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        self.inner.propose(max_draft)
    }
}

// covers S23-R010
#[test]
fn an_overlapped_proposal_reports_every_sampler_call_too() {
    let prompt = [3u32, 9, 14, 2, 9, 14, 2, 9];
    let sampling = SamplerParams {
        temperature: 1.2,
        seed: 5,
        ..SamplerParams::default()
    };
    let run = |overlap| {
        let (windows, rollbacks) = (Cell::new(0), Cell::new(0));
        let mut d = Counted {
            inner: Fake {
                seen: Vec::new(),
                windows: &windows,
                rollbacks: &rollbacks,
            },
            samples: 0,
        };
        let logits = d.feed(&prompt).unwrap();
        let mut drafter = Residual {
            inner: LookupDrafter::new(4),
            overlap,
            observed: Vec::new(),
        };
        let mut out = Vec::new();
        let params = DecodeParams {
            sampling: &sampling,
            stop: &[],
            max_new: 120,
            max_draft: 4,
            accept: DraftAccept::Exact,
        };
        decode(
            &mut d,
            &mut drafter,
            &prompt,
            logits,
            &params,
            &|| false,
            &mut |t| out.push(t),
        )
        .unwrap();
        assert!(
            windows.get() > 0 && rollbacks.get() > 0,
            "drafts were kept and refused"
        );
        assert_eq!(
            drafter.observed[prompt.len()..],
            out,
            "each token is observed once"
        );
        (out, d.samples)
    };
    let (tokens, samples) = run(false);
    assert!(
        samples > tokens.len(),
        "a refused draft costs a sampler call of its own"
    );
    assert_eq!(run(true), (tokens, samples));
}
