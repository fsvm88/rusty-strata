//! The DSpark drafter (spec S25) on a tiny random target and drafter: the binding refusals (R001), the context window (R003), the block forward
//! and the Markov and confidence heads (R004, R005). Structure only: there is no llama.cpp oracle for the drafter (see S25).
#![allow(missing_docs)]
use strata_testkit as common;

use common::{DSPARK_RANK, DsparkOpts, N_VOCAB};
use strata_engine::deepseek4::{Deepseek4, Dspark, DsparkState};
use strata_engine::model::ModelError;
use strata_gguf::{GgufSet, Value};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn open(tag: &str, bytes: &[u8]) -> (std::path::PathBuf, GgufSet) {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path =
        std::env::temp_dir().join(format!("strata-dsp-{tag}-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    (path, set)
}

/// Runs `f` with a bound target and drafter built from the given drafter options.
fn with_pair<R>(opts: &DsparkOpts, f: impl FnOnce(&Deepseek4, &Dspark) -> R) -> R {
    let (tp, tset) = open(
        "t",
        &common::tiny_deepseek4_opts(5, &common::Deepseek4Opts::default()),
    );
    let (dp, dset) = open("d", &common::tiny_dspark_opts(9, opts));
    let target = Deepseek4::load(&tset).unwrap();
    let dspark = Dspark::load(&dset, &target).unwrap();
    let r = f(&target, &dspark);
    drop(dspark);
    drop(target);
    drop(dset);
    drop(tset);
    let _ = (std::fs::remove_file(tp), std::fs::remove_file(dp));
    r
}

fn refusal(opts: &DsparkOpts) -> String {
    let (tp, tset) = open(
        "t",
        &common::tiny_deepseek4_opts(5, &common::Deepseek4Opts::default()),
    );
    let (dp, dset) = open("d", &common::tiny_dspark_opts(9, opts));
    let target = Deepseek4::load(&tset).unwrap();
    let e = match Dspark::load(&dset, &target) {
        Ok(_) => panic!("the load must fail"),
        Err(e) => e.to_string(),
    };
    drop(target);
    drop(dset);
    drop(tset);
    let _ = (std::fs::remove_file(tp), std::fs::remove_file(dp));
    e
}

fn meta(k: &str, v: Value) -> DsparkOpts {
    DsparkOpts {
        meta: vec![(k.to_owned(), v)],
        ..DsparkOpts::default()
    }
}

/// Deterministic taps for `rows` positions.
fn taps(d: &Dspark, e: usize, rows: usize, salt: f32) -> Vec<f32> {
    (0..rows * d.target_layers().len() * e)
        .map(|i| (((i * 31 + 7) % 53) as f32 - 26.0) * 0.03 + salt)
        .collect()
}

// covers S25-R001
#[test]
fn the_drafter_binds_to_its_target() {
    with_pair(&DsparkOpts::default(), |t, d| {
        assert_eq!(d.target_layers(), [2, 4, 6]);
        assert_eq!(d.block_size(), 4);
        assert_eq!(t.hp.n_layer, 6);
        let st = d.new_state();
        assert_eq!(st.last_position(), None);
    });
}

// covers S25-R001
#[test]
fn the_binding_refusals_name_their_reason() {
    let m = refusal(&meta(
        "attention.compress_ratios",
        Value::Array(vec![Value::U32(0), Value::U32(4)]),
    ));
    assert!(m.contains("compress"), "{m}");
    let m = refusal(&DsparkOpts {
        extra: vec![("blk.0.indexer.proj.weight".into(), vec![64, 2])],
        ..DsparkOpts::default()
    });
    assert!(m.contains("indexer"), "{m}");
    let m = refusal(&meta(
        "target_layers",
        Value::Array(vec![Value::U32(2), Value::U32(4), Value::U32(7)]),
    ));
    assert!(m.contains("layer 7") && m.contains("layer count"), "{m}");
    let m = refusal(&meta("target_layers", Value::Array(vec![])));
    assert!(m.contains("empty"), "{m}");
    // `fc` has two taps of input but three layers are listed
    let m = refusal(&DsparkOpts {
        fc_taps: Some(2),
        ..DsparkOpts::default()
    });
    assert!(m.contains("fc.weight"), "{m}");
    let m = refusal(&DsparkOpts {
        omit: vec!["markov_w1.weight".into()],
        ..DsparkOpts::default()
    });
    assert!(m.contains("markov_w1.weight"), "{m}");
    // a drafter of another width fails on its own tensors before it can be compared with the target
    let m = refusal(&meta("embedding_length", Value::U32(48)));
    assert!(m.contains("48"), "{m}");
    let m = refusal(&meta("block_size", Value::U32(0)));
    assert!(m.contains("block_size"), "{m}");
    let m = refusal(&meta(
        "tokenizer.ggml.mask_token_id",
        Value::U32(N_VOCAB as u32),
    ));
    assert!(m.contains("mask_token_id"), "{m}");
    // another architecture is refused as such
    let (tp, tset) = open(
        "t",
        &common::tiny_deepseek4_opts(5, &common::Deepseek4Opts::default()),
    );
    let target = Deepseek4::load(&tset).unwrap();
    let (dp, dset) = open(
        "d",
        &common::tiny_deepseek4_opts(6, &common::Deepseek4Opts::default()),
    );
    assert!(matches!(
        Dspark::load(&dset, &target),
        Err(ModelError::Arch(_))
    ));
    drop(target);
    drop(dset);
    drop(tset);
    let _ = (std::fs::remove_file(tp), std::fs::remove_file(dp));
}

// covers S25-R003
#[test]
fn injection_keeps_the_newest_window_and_a_rollback_replaces_the_tail() {
    with_pair(&DsparkOpts::default(), |t, d| {
        let e = t.hp.n_embd;
        let row = 3 * e;
        let mut st = d.new_state();
        d.inject(&mut st, &taps(d, e, 20, 0.0), 0).unwrap();
        assert_eq!(st.last_position(), Some(19));
        // a whole number of rows only
        let bad = d.inject(&mut st, &[0.0; 5], 20);
        assert!(matches!(bad, Err(ModelError::Hparam(_))), "{bad:?}");
        // rolling back to position 14 (inside the 16-row window) and injecting other rows equals never having seen positions 14.. at all
        let fresh = taps(d, e, 6, 0.4);
        d.inject(&mut st, &fresh, 14).unwrap();
        assert_eq!(st.last_position(), Some(19));
        let mut direct = d.new_state();
        d.inject(&mut direct, &taps(d, e, 20, 0.0)[..14 * row], 0)
            .unwrap();
        d.inject(&mut direct, &fresh, 14).unwrap();
        let a = d.draft(&st, 3, 20, 3, 0.0).unwrap();
        let b = d.draft(&direct, 3, 20, 3, 0.0).unwrap();
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(bits(&a.conf), bits(&b.conf));
        // the window is the newest 16 rows: 100 rows injected at once give the draft of the last 16 alone, one row at a time too
        let all = taps(d, e, 100, 0.1);
        let mut big = d.new_state();
        d.inject(&mut big, &all, 0).unwrap();
        let mut last16 = d.new_state();
        d.inject(&mut last16, &all[84 * row..], 84).unwrap();
        let mut single = d.new_state();
        for i in 0..100 {
            d.inject(&mut single, &all[i * row..(i + 1) * row], i as u32)
                .unwrap();
        }
        let x = d.draft(&big, 5, 100, 4, 0.0).unwrap();
        for other in [&last16, &single] {
            let y = d.draft(other, 5, 100, 4, 0.0).unwrap();
            assert_eq!(x.tokens, y.tokens);
            assert_eq!(bits(&x.conf), bits(&y.conf));
        }
    });
}

// covers S25-R004
#[test]
fn a_block_is_non_causal_depends_on_the_context_and_leaves_the_state_alone() {
    with_pair(&DsparkOpts::default(), |t, d| {
        let e = t.hp.n_embd;
        let mut st = d.new_state();
        d.inject(&mut st, &taps(d, e, 12, 0.0), 0).unwrap();
        let four = d.draft(&st, 11, 12, 4, 0.0).unwrap();
        let again = d.draft(&st, 11, 12, 4, 0.0).unwrap();
        assert_eq!(four, again, "a draft is a pure function of the state");
        assert_eq!(four.tokens.len(), 4);
        assert_eq!(
            st.last_position(),
            Some(11),
            "a draft does not touch the context"
        );
        // the anchor row attends to the mask rows after it: its confidence changes with the block length (a causal block would not)
        let two = d.draft(&st, 11, 12, 2, 0.0).unwrap();
        assert_ne!(four.conf[0].to_bits(), two.conf[0].to_bits());
        // the context matters
        let mut other = d.new_state();
        d.inject(&mut other, &taps(d, e, 12, 0.5), 0).unwrap();
        let moved = d.draft(&other, 11, 12, 4, 0.0).unwrap();
        assert_ne!(bits(&four.conf), bits(&moved.conf));
        // the anchor matters
        let anchored = d.draft(&st, 12, 12, 4, 0.0).unwrap();
        assert_ne!(bits(&four.conf), bits(&anchored.conf));
        // a block is at most the block size, and an anchor outside the vocabulary is refused
        assert_eq!(d.draft(&st, 11, 12, 9, 0.0).unwrap().tokens.len(), 4);
        assert!(matches!(
            d.draft(&st, N_VOCAB as u32, 12, 2, 0.0),
            Err(ModelError::BadToken(_))
        ));
        assert!(d.draft(&st, 11, 12, 0, 0.0).unwrap().tokens.is_empty());
        // with no context at all a block is still drafted (the rows attend to each other)
        let empty = DsparkState::default();
        assert_eq!(d.draft(&empty, 11, 0, 3, 0.0).unwrap().tokens.len(), 3);
    });
}

// covers S25-R005
#[test]
fn the_markov_head_chains_and_the_confidence_cuts_the_block() {
    let on = with_pair(
        &DsparkOpts {
            markov_gain: Some(20.0),
            ..DsparkOpts::default()
        },
        |t, d| {
            let mut st = d.new_state();
            d.inject(&mut st, &taps(d, t.hp.n_embd, 10, 0.0), 0)
                .unwrap();
            d.draft(&st, 3, 10, 4, 0.0).unwrap()
        },
    );
    let off = with_pair(
        &DsparkOpts {
            markov_gain: Some(0.0),
            ..DsparkOpts::default()
        },
        |t, d| {
            let mut st = d.new_state();
            d.inject(&mut st, &taps(d, t.hp.n_embd, 10, 0.0), 0)
                .unwrap();
            d.draft(&st, 3, 10, 4, 0.0).unwrap()
        },
    );
    // the bias moves the logits, so the tokens or the confidences change with the head on; with `markov_w2` zero it is a no-op
    assert!(
        on.tokens != off.tokens || bits(&on.conf) != bits(&off.conf),
        "{on:?} vs {off:?}"
    );
    assert_eq!(DSPARK_RANK, 8);
    // the confidence: in (0, 1); a threshold above every confidence drops the whole block, 0 cuts nothing, and a middle one cuts
    // before the first token below it
    assert!(on.conf.iter().all(|&c| c > 0.0 && c < 1.0));
    let (cut_all, cut_mid) = with_pair(&DsparkOpts::default(), |t, d| {
        let mut st = d.new_state();
        d.inject(&mut st, &taps(d, t.hp.n_embd, 10, 0.0), 0)
            .unwrap();
        let mean = on.conf.iter().sum::<f32>() / on.conf.len() as f32;
        (
            d.draft(&st, 3, 10, 4, 1.0).unwrap(),
            d.draft(&st, 3, 10, 4, mean).unwrap(),
        )
    });
    assert!(cut_all.tokens.is_empty() && cut_all.conf.is_empty());
    let mean = on.conf.iter().sum::<f32>() / on.conf.len() as f32;
    let k = on
        .conf
        .iter()
        .position(|&c| c < mean)
        .unwrap_or(on.conf.len());
    assert_eq!(cut_mid.tokens, on.tokens[..k]);
    assert_eq!(cut_mid.conf, on.conf[..k]);
}

// ---- the drafter inside the decode loop (S25-R006) ----

use strata_engine::deepseek4::DsparkDrafter;
use strata_engine::model::{Checkpoint, SeqState};
use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::{DecodeParams, Decoder, Drafter, LookupDrafter, decode};

/// The tiny target behind the decode loop, reporting the drafter's taps from its traced calls.
struct Run<'a, 'm> {
    m: &'a Deepseek4<'m>,
    st: SeqState,
    layers: Vec<usize>,
}

impl Decoder for Run<'_, '_> {
    type Checkpoint = Checkpoint;
    fn feed(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.m.forward_batch(&mut self.st, t)
    }
    fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.m.forward_batch_all(&mut self.st, t)
    }
    fn feed_traced(
        &mut self,
        t: &[u32],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        let (l, taps) = self
            .m
            .forward_batch_taps(&mut self.st, t, &self.layers, all_rows)?;
        Ok((l, Some(taps)))
    }
    fn checkpoint(&self) -> Checkpoint {
        self.st.checkpoint()
    }
    fn restore(&mut self, ck: &Checkpoint) {
        self.st.restore(ck);
    }
}

/// A drafter that runs the real DSpark drafter (so its bookkeeping is exercised) but proposes the true continuation on every other call and a
/// wrong token otherwise: the synthetic weights give almost no accepted drafts of their own.
struct Forced<'d, 'a> {
    inner: DsparkDrafter<'d, 'a>,
    truth: Vec<u32>,
    emitted: usize,
    calls: usize,
    /// Calls where the real drafter had nothing to propose after the first round (its taps fell out of step).
    misaligned: usize,
}

impl Drafter for Forced<'_, '_> {
    fn observe(&mut self, t: u32) {
        self.inner.observe(t);
        self.emitted += 1;
    }
    fn propose(&mut self, max: usize) -> Vec<u32> {
        let real = self.inner.propose(max);
        self.calls += 1;
        if real.is_empty() && self.calls > 1 {
            self.misaligned += 1;
        }
        let at = self.emitted - self.prompt_len();
        let truth: Vec<u32> = self
            .truth
            .iter()
            .skip(at)
            .take(real.len().max(1))
            .copied()
            .collect();
        if self.calls.is_multiple_of(2) {
            truth
        } else {
            vec![(truth.first().copied().unwrap_or(0) + 1) % N_VOCAB as u32]
        }
    }
    fn on_round(&mut self, a: usize, c: &[u32]) {
        self.inner.on_round(a, c);
    }
    fn wants_residuals(&self) -> bool {
        true
    }
    fn observe_residuals(&mut self, rows: &[f32]) {
        self.inner.observe_residuals(rows);
    }
}

impl Forced<'_, '_> {
    fn prompt_len(&self) -> usize {
        PROMPT_LEN
    }
}

const PROMPT_LEN: usize = 9;

fn prompt() -> Vec<u32> {
    (0..PROMPT_LEN as u32)
        .map(|i| (i * 37 + 5) % N_VOCAB as u32)
        .collect()
}

/// Plain decoding (no drafter work at all).
fn plain(m: &Deepseek4<'_>, sampling: &SamplerParams, n: usize) -> Vec<u32> {
    let mut run = Run {
        m,
        st: m.new_state(),
        layers: vec![],
    };
    let logits = m.forward_batch(&mut run.st, &prompt()).unwrap();
    let p = DecodeParams {
        sampling,
        stop: &[],
        max_new: n,
        max_draft: 0,
        accept: Default::default(),
    };
    let mut out = Vec::new();
    decode(
        &mut run,
        &mut LookupDrafter::new(0),
        &prompt(),
        logits,
        &p,
        &|| false,
        &mut |t| out.push(t),
    )
    .unwrap();
    out
}

// covers S25-R006
#[test]
fn the_text_is_the_same_with_and_without_the_drafter() {
    with_pair(&DsparkOpts::default(), |t, d| {
        for (name, sampling) in [
            (
                "greedy",
                SamplerParams {
                    temperature: 0.0,
                    ..SamplerParams::default()
                },
            ),
            (
                "sampled",
                SamplerParams {
                    temperature: 0.9,
                    seed: 42,
                    ..SamplerParams::default()
                },
            ),
        ] {
            let want = plain(t, &sampling, 24);
            // the prompt goes through the traced call in two chunks, as the engine's prefill does
            let layers = d.target_layers().to_vec();
            let mut run = Run {
                m: t,
                st: t.new_state(),
                layers: layers.clone(),
            };
            let mut drafter = DsparkDrafter::new(d, 0.0);
            let pr = prompt();
            let mut logits = Vec::new();
            for chunk in [&pr[..4], &pr[4..]] {
                let (l, taps) = run.feed_traced(chunk, false).unwrap();
                drafter.observe_residuals(&taps.unwrap());
                logits = l;
            }
            let p = DecodeParams {
                sampling: &sampling,
                stop: &[],
                max_new: 24,
                max_draft: 3,
                accept: Default::default(),
            };
            let mut got = Vec::new();
            decode(
                &mut run,
                &mut drafter,
                &pr,
                logits,
                &p,
                &|| false,
                &mut |x| got.push(x),
            )
            .unwrap();
            assert_eq!(got, want, "{name}: the drafter must not change the text");
            let (proposed, _) = drafter.stats();
            assert!(
                proposed > 0,
                "{name}: the drafter proposed nothing (vacuous)"
            );
        }
    });
}

// covers S25-R006
#[test]
fn the_taps_stay_in_step_through_accepted_and_rejected_rounds() {
    with_pair(&DsparkOpts::default(), |t, d| {
        let sampling = SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        };
        let want = plain(t, &sampling, 30);
        let layers = d.target_layers().to_vec();
        let mut run = Run {
            m: t,
            st: t.new_state(),
            layers,
        };
        let mut f = Forced {
            inner: DsparkDrafter::new(d, 0.0),
            truth: want.clone(),
            emitted: 0,
            calls: 0,
            misaligned: 0,
        };
        let pr = prompt();
        let (logits, taps) = run.feed_traced(&pr, false).unwrap();
        f.observe_residuals(&taps.unwrap());
        let p = DecodeParams {
            sampling: &sampling,
            stop: &[],
            max_new: 30,
            max_draft: 3,
            accept: Default::default(),
        };
        let mut got = Vec::new();
        decode(&mut run, &mut f, &pr, logits, &p, &|| false, &mut |x| {
            got.push(x)
        })
        .unwrap();
        assert_eq!(got, want);
        assert!(f.calls > 4, "the loop must have drafted several rounds");
        assert_eq!(
            f.misaligned, 0,
            "the real drafter fell out of step with the target's positions"
        );
        let (proposed, accepted) = f.inner.stats();
        assert!(proposed > 0);
        // the forced truth was accepted on the even rounds, so the loop saw accepted drafts and rolled back the others
        assert!(
            accepted > 0,
            "no draft was accepted: the accepted path was not exercised"
        );
    });
}

// covers S25-R006
#[test]
fn a_malformed_tap_row_is_counted_and_stops_the_drafter() {
    with_pair(&DsparkOpts::default(), |t, d| {
        let mut drafter = DsparkDrafter::new(d, 0.0);
        let e = t.hp.n_embd;
        drafter.observe_residuals(&taps(d, e, 3, 0.0));
        assert_eq!(drafter.failures(), 0);
        for tok in [1, 2, 3, 4] {
            drafter.observe(tok);
        }
        assert_eq!(drafter.propose(3).len(), 3);
        // a row of the wrong width is refused, counted, and leaves the drafter out of step: it proposes nothing from then on
        drafter.observe_residuals(&[0.0; 7]);
        assert_eq!(drafter.failures(), 1);
        drafter.observe(5);
        assert!(drafter.propose(3).is_empty());
    });
}
