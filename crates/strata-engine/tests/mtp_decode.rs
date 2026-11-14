//! The MTP drafter through the generic decode loop (spec S06-R016) and its cache after rounds and rollbacks (S06-R017),
//! on the tiny qwen4exp fixture with a synthetic MTP file (random F32 weights).
//!
//! The synthetic weights give almost no accepted drafts, so the forced test replaces every second draft of the MTP
//! drafter's proposal with a known wrong token and every other one with the true continuation. The MTP drafter still
//! builds and trims its own cache on every call; only the drafts the decode loop sees are chosen.
#![allow(missing_docs)]
use strata_testkit as common;

use common::{MtpFixture, N_VOCAB, tiny_mtp_file, tiny_qwen4_file};
use strata_engine::model::ModelError;
use strata_engine::model4::{Checkpoint4, Qwen4Exp, SeqState4};
use strata_engine::mtp::{MtpDrafter, MtpOptions, MtpStats, MtpSubsetHead};
use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::{DecodeParams, Decoder, Drafter, LookupDrafter, decode};
use strata_gguf::GgufSet;

/// The tiny model behind the decode loop. Residuals are reported by the traced calls.
struct Run<'a, 'm> {
    m: &'a Qwen4Exp<'m>,
    st: SeqState4,
}

impl Decoder for Run<'_, '_> {
    type Checkpoint = Checkpoint4;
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
        let (logits, res) = if all_rows {
            self.m.forward_batch_all_residuals(&mut self.st, t)?
        } else {
            self.m.forward_batch_residuals(&mut self.st, t)?
        };
        Ok((logits, Some(res)))
    }
    fn checkpoint(&self) -> Checkpoint4 {
        self.st.checkpoint()
    }
    fn restore(&mut self, ck: &Checkpoint4) {
        self.st.restore(ck);
    }
}

/// A decoder with no residuals: the default `feed_traced` (S06-R016: the MTP drafter then proposes nothing).
struct NoResiduals<'a, 'm> {
    m: &'a Qwen4Exp<'m>,
    st: SeqState4,
}

impl Decoder for NoResiduals<'_, '_> {
    type Checkpoint = Checkpoint4;
    fn feed(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.m.forward_batch(&mut self.st, t)
    }
    fn feed_all(&mut self, t: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.m.forward_batch_all(&mut self.st, t)
    }
    fn checkpoint(&self) -> Checkpoint4 {
        self.st.checkpoint()
    }
    fn restore(&mut self, ck: &Checkpoint4) {
        self.st.restore(ck);
    }
}

/// Runs `f` with the tiny model and a synthetic MTP file bound to it; removes both files afterwards.
fn with_pair<T>(tag: &str, fx: &MtpFixture, f: impl FnOnce(&Qwen4Exp<'_>, &GgufSet) -> T) -> T {
    let main_path = tiny_qwen4_file(tag, 23);
    let mtp_path = tiny_mtp_file(tag, 23, fx);
    let main_set = GgufSet::open(&main_path).unwrap();
    let mtp_set = GgufSet::open(&mtp_path).unwrap();
    let m = Qwen4Exp::load(&main_set).unwrap();
    let out = f(&m, &mtp_set);
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&mtp_path);
    out
}

/// What one decode run produced, and the MTP drafter's state at its end.
#[derive(Debug)]
struct Outcome {
    tokens: Vec<u32>,
    stats: Option<MtpStats>,
    cells: usize,
    cache: Option<(Vec<f32>, Vec<f32>)>,
}

fn outcome(tokens: Vec<u32>, mtp: Option<&MtpDrafter<'_, '_>>) -> Outcome {
    Outcome {
        tokens,
        stats: mtp.map(MtpDrafter::stats),
        cells: mtp.map_or(0, MtpDrafter::cells),
        cache: mtp.map(MtpDrafter::cache_values),
    }
}

/// Decodes like the server does: the prompt is fed with its residual rows, which go to the MTP drafter when there is
/// one. Without `mtp` it is plain decoding (the lookup drafter with `max_draft` 0, which is never called).
fn decode_run(
    m: &Qwen4Exp<'_>,
    mtp: Option<&GgufSet>,
    prompt: &[u32],
    sampling: &SamplerParams,
    max_new: usize,
    max_draft: usize,
) -> Outcome {
    decode_run_accept(
        m,
        mtp,
        prompt,
        sampling,
        max_new,
        max_draft,
        strata_engine::speculate::DraftAccept::Exact,
    )
}

/// As [`decode_run`], with the acceptance rule the server passes (S06-R020/R021).
fn decode_run_accept(
    m: &Qwen4Exp<'_>,
    mtp: Option<&GgufSet>,
    prompt: &[u32],
    sampling: &SamplerParams,
    max_new: usize,
    max_draft: usize,
    accept: strata_engine::speculate::DraftAccept,
) -> Outcome {
    decode_run_opts(
        m,
        mtp,
        prompt,
        sampling,
        max_new,
        max_draft,
        accept,
        MtpOptions::default(),
    )
}

/// As [`decode_run_accept`], with the drafter's options (the adaptive window, S06 Part B).
#[allow(clippy::too_many_arguments)]
fn decode_run_opts(
    m: &Qwen4Exp<'_>,
    mtp: Option<&GgufSet>,
    prompt: &[u32],
    sampling: &SamplerParams,
    max_new: usize,
    max_draft: usize,
    accept: strata_engine::speculate::DraftAccept,
    opts: MtpOptions,
) -> Outcome {
    let mut d = Run {
        m,
        st: m.new_state(),
    };
    let (logits, rows) = m.forward_batch_residuals(&mut d.st, prompt).unwrap();
    let mut mine = mtp.map(|set| MtpDrafter::load(set, m).unwrap().with_options(opts));
    if let Some(x) = mine.as_mut() {
        x.observe_residuals(&rows);
    }
    let mut lookup = LookupDrafter::new(max_draft);
    let drafter: &mut dyn Drafter = match mine.as_mut() {
        Some(x) => x,
        None => &mut lookup,
    };
    let mut tokens = Vec::new();
    decode(
        &mut d,
        drafter,
        prompt,
        logits,
        &DecodeParams {
            sampling,
            stop: &[],
            max_new,
            max_draft,
            accept,
        },
        &|| false,
        &mut |t| tokens.push(t),
    )
    .unwrap();
    outcome(tokens, mine.as_ref())
}

/// The MTP drafter with the drafts the decode loop sees replaced (see the module comment). `truth` is the plain
/// decoding output; the drafter's own proposal is still made, so its cache follows the real rounds.
struct Forced<'d, 'm, 'a> {
    inner: &'d mut MtpDrafter<'m, 'a>,
    truth: Vec<u32>,
    prompt_len: usize,
    seen: usize,
}

impl Drafter for Forced<'_, '_, '_> {
    fn observe(&mut self, token: u32) {
        self.seen += 1;
        self.inner.observe(token);
    }
    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        let mut drafts = self.inner.propose(max_draft);
        let start = self.seen - self.prompt_len;
        for (i, d) in drafts.iter_mut().enumerate() {
            let Some(&t) = self.truth.get(start + i) else {
                continue;
            };
            *d = if i % 2 == 0 {
                t
            } else {
                (t + 1) % N_VOCAB as u32
            };
        }
        drafts
    }
    fn on_round(&mut self, accepted: usize, committed: &[u32]) {
        self.inner.on_round(accepted, committed);
    }
    fn wants_residuals(&self) -> bool {
        self.inner.wants_residuals()
    }
    fn observe_residuals(&mut self, rows: &[f32]) {
        self.inner.observe_residuals(rows);
    }
}

/// As [`decode_run`] with the forced drafts of [`Forced`]. `truth` must be the plain output for the same settings.
fn decode_forced(
    m: &Qwen4Exp<'_>,
    mtp: &GgufSet,
    prompt: &[u32],
    sampling: &SamplerParams,
    max_new: usize,
    max_draft: usize,
    truth: &[u32],
) -> Outcome {
    let mut d = Run {
        m,
        st: m.new_state(),
    };
    let (logits, rows) = m.forward_batch_residuals(&mut d.st, prompt).unwrap();
    let mut inner = MtpDrafter::load(mtp, m).unwrap();
    inner.observe_residuals(&rows);
    let mut forced = Forced {
        inner: &mut inner,
        truth: truth.to_vec(),
        prompt_len: prompt.len(),
        seen: 0,
    };
    let mut tokens = Vec::new();
    decode(
        &mut d,
        &mut forced,
        prompt,
        logits,
        &DecodeParams {
            sampling,
            stop: &[],
            max_new,
            max_draft,
            accept: strata_engine::speculate::DraftAccept::Exact,
        },
        &|| false,
        &mut |t| tokens.push(t),
    )
    .unwrap();
    outcome(tokens, Some(&inner))
}

/// The cache a drafter builds from the committed sequence alone: reference residual rows from one forward pass over
/// `full`, the first `cells + 1` tokens observed, one proposal to bring the cache to `cells` cells.
fn fresh_cache(
    m: &Qwen4Exp<'_>,
    mtp: &GgufSet,
    full: &[u32],
    cells: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut st = m.new_state();
    let (_, rows) = m.forward_batch_all_residuals(&mut st, full).unwrap();
    let mut fresh = MtpDrafter::load(mtp, m).unwrap();
    let row_len = fresh.row_len();
    // rows first, then the tokens, as the decode loop orders them: a round then finds the row of its full cell pending
    fresh.observe_residuals(&rows[..cells * row_len]);
    for &t in &full[..=cells] {
        fresh.observe(t);
    }
    let _ = fresh.propose(1);
    assert!(fresh.active(), "the reference drafter must not break");
    assert_eq!(fresh.cells(), cells);
    fresh.cache_values()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn prompts() -> Vec<Vec<u32>> {
    vec![
        vec![5, 17, 3, 90, 41, 41, 8, 63, 2],
        vec![1, 2, 3, 1, 2, 3, 1, 2, 3, 1],
        vec![33],
        (0..20u32).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect(),
    ]
}

fn greedy() -> SamplerParams {
    SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    }
}

fn sampled(seed: u64) -> SamplerParams {
    SamplerParams {
        temperature: 0.9,
        top_k: 20,
        top_p: 0.95,
        seed,
        ..SamplerParams::default()
    }
}

// covers S06-R016
#[test]
fn mtp_drafts_never_change_greedy_output() {
    with_pair("inv-greedy", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts() {
            let plain = decode_run(m, None, &prompt, &greedy(), 24, 0).tokens;
            assert_eq!(plain.len(), 24, "the plain run emits the whole budget");
            for max_draft in [1, 2, 4] {
                let got = decode_run(m, Some(mtp), &prompt, &greedy(), 24, max_draft);
                assert_eq!(
                    got.tokens, plain,
                    "prompt {prompt:?}, max_draft {max_draft}"
                );
                let stats = got.stats.unwrap();
                assert!(
                    stats.proposed > 0 && stats.rounds > 0,
                    "the drafter must have proposed (non-vacuous): {stats:?}"
                );
                // each round proposes at most `max_draft`, so a larger total means double counting
                assert!(
                    stats.proposed <= stats.rounds * max_draft,
                    "max_draft {max_draft}: {stats:?}"
                );
                assert!(stats.accepted <= stats.proposed);
            }
        }
    });
}

// covers S06-R016
#[test]
fn mtp_drafts_never_change_seeded_sampled_output() {
    with_pair("inv-sampled", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts() {
            for seed in [1, 42, 977] {
                let plain = decode_run(m, None, &prompt, &sampled(seed), 24, 0).tokens;
                for max_draft in [1, 3] {
                    let got = decode_run(m, Some(mtp), &prompt, &sampled(seed), 24, max_draft);
                    assert_eq!(
                        got.tokens, plain,
                        "prompt {prompt:?}, seed {seed}, max_draft {max_draft}"
                    );
                    assert!(got.stats.unwrap().proposed > 0);
                }
            }
        }
    });
}

// covers S06-R020
#[test]
fn coupled_mtp_drafts_never_change_seeded_sampled_output() {
    with_pair("coupled-mtp", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts() {
            for seed in [1, 42, 977] {
                let params = sampled(seed);
                let plain = decode_run(m, None, &prompt, &params, 24, 0).tokens;
                for max_draft in [1, 3] {
                    let got = decode_run_accept(
                        m,
                        Some(mtp),
                        &prompt,
                        &params,
                        24,
                        max_draft,
                        strata_engine::speculate::DraftAccept::Coupled,
                    );
                    assert_eq!(
                        got.tokens, plain,
                        "prompt {prompt:?}, seed {seed}, max_draft {max_draft}: coupled verification is \
                         exact match, so the text stays the seeded one"
                    );
                    let s = got.stats.unwrap();
                    assert!(
                        s.proposed > 0,
                        "the coupled drafter must have proposed: {s:?}"
                    );
                }
            }
        }
    });
}

// covers S06-R021
#[test]
fn probabilistic_mtp_drafts_keep_the_cache_at_the_committed_tokens() {
    with_pair("prob-mtp", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts() {
            for seed in [1, 42, 977] {
                let got = decode_run_accept(
                    m,
                    Some(mtp),
                    &prompt,
                    &sampled(seed),
                    20,
                    3,
                    strata_engine::speculate::DraftAccept::Prob,
                );
                assert_eq!(got.tokens.len(), 20, "seed {seed}: the whole budget");
                let s = got.stats.unwrap();
                assert!(s.proposed > 0, "the prob drafter must have proposed: {s:?}");
                // S06-R017 still holds under the probabilistic rule: the cache holds the committed inputs only
                let full = [prompt.clone(), got.tokens.clone()].concat();
                let (k, v) = got.cache.clone().unwrap();
                let (rk, rv) = fresh_cache(m, mtp, &full, got.cells);
                assert_eq!(bits(&k), bits(&rk), "K of {} cells", got.cells);
                assert_eq!(bits(&v), bits(&rv), "V of {} cells", got.cells);
            }
        }
    });
}

// covers S06-R016
#[test]
fn forced_mixed_acceptance_never_changes_greedy_or_sampled_output() {
    with_pair("inv-forced", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts() {
            for params in [greedy(), sampled(7)] {
                let plain = decode_run(m, None, &prompt, &params, 24, 0).tokens;
                for max_draft in [2, 3, 5] {
                    let got = decode_forced(m, mtp, &prompt, &params, 24, max_draft, &plain);
                    assert_eq!(
                        got.tokens, plain,
                        "prompt {prompt:?}, max_draft {max_draft}"
                    );
                    let stats = got.stats.unwrap();
                    assert!(
                        stats.accepted > 0 && stats.accepted < stats.proposed,
                        "the forced drafts must give both kinds of round: {stats:?}"
                    );
                }
            }
        }
    });
}

// covers S06-R016
#[test]
fn a_decoder_without_residuals_gets_no_drafts_and_the_same_output() {
    with_pair("no-res", &MtpFixture::default(), |m, mtp| {
        let prompt = prompts().remove(0);
        let plain = decode_run(m, None, &prompt, &greedy(), 12, 0).tokens;
        let mut d = NoResiduals {
            m,
            st: m.new_state(),
        };
        let (logits, _) = m.forward_batch_residuals(&mut d.st, &prompt).unwrap();
        let mut drafter = MtpDrafter::load(mtp, m).unwrap();
        let mut got = Vec::new();
        decode(
            &mut d,
            &mut drafter,
            &prompt,
            logits,
            &DecodeParams {
                sampling: &greedy(),
                stop: &[],
                max_new: 12,
                max_draft: 3,
                accept: strata_engine::speculate::DraftAccept::Exact,
            },
            &|| false,
            &mut |t| got.push(t),
        )
        .unwrap();
        assert_eq!(got, plain);
        assert_eq!(drafter.stats().proposed, 0, "no residuals, no drafts");
        assert!(!drafter.active(), "the gap turns the drafter off");
        assert!(!drafter.wants_residuals());
    });
}

// covers S06-R017
#[test]
fn the_cache_after_random_rounds_equals_a_fresh_build() {
    with_pair("r017-rand", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts() {
            for params in [greedy(), sampled(3)] {
                let got = decode_run(m, Some(mtp), &prompt, &params, 20, 3);
                let full = [prompt.clone(), got.tokens.clone()].concat();
                let (k, v) = got.cache.clone().unwrap();
                let (rk, rv) = fresh_cache(m, mtp, &full, got.cells);
                assert_eq!(bits(&k), bits(&rk), "K of {} cells", got.cells);
                assert_eq!(bits(&v), bits(&rv), "V of {} cells", got.cells);
            }
        }
    });
}

// covers S06-R017
#[test]
fn the_cache_after_forced_accept_and_reject_rounds_equals_a_fresh_build() {
    with_pair("r017-forced", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts() {
            let plain = decode_run(m, None, &prompt, &greedy(), 20, 0).tokens;
            let got = decode_forced(m, mtp, &prompt, &greedy(), 20, 3, &plain);
            let full = [prompt.clone(), got.tokens.clone()].concat();
            let (k, v) = got.cache.clone().unwrap();
            let (rk, rv) = fresh_cache(m, mtp, &full, got.cells);
            assert_eq!(bits(&k), bits(&rk), "K of {} cells", got.cells);
            assert_eq!(bits(&v), bits(&rv), "V of {} cells", got.cells);
        }
    });
}

/// Acceptance on the synthetic random MTP weights (no claim about the real file): printed, not asserted beyond the
/// counters being consistent.
#[test]
fn acceptance_counters_are_consistent_on_the_random_fixture() {
    with_pair("acc", &MtpFixture::default(), |m, mtp| {
        let (mut proposed, mut accepted, mut rounds) = (0, 0, 0);
        for prompt in prompts() {
            let s = decode_run(m, Some(mtp), &prompt, &greedy(), 24, 3)
                .stats
                .unwrap();
            assert!(s.accepted <= s.proposed, "{s:?}");
            proposed += s.proposed;
            accepted += s.accepted;
            rounds += s.rounds;
        }
        eprintln!(
            "synthetic MTP fixture, greedy, 4 prompts x 24 tokens, max_draft 3: rounds {rounds}, proposed {proposed}, accepted {accepted}"
        );
        assert!(rounds > 0 && proposed > 0);
        // every round proposes at least one draft and at most `max_draft`: the totals pin the accounting to the rounds
        assert!(
            proposed >= rounds && proposed <= rounds * 3,
            "rounds {rounds}, proposed {proposed}"
        );
    });
}

/// As [`decode_run`], but the way the server feeds it (S06-R017, memory): the prompt is given to the drafter with
/// [`MtpDrafter::expect_prompt`], and the prefill runs in chunks of `chunk` tokens, each chunk's residual rows going to
/// the drafter as they come.
fn decode_run_chunked(
    m: &Qwen4Exp<'_>,
    mtp: &GgufSet,
    prompt: &[u32],
    max_new: usize,
    max_draft: usize,
    chunk: usize,
) -> Outcome {
    let mut d = Run {
        m,
        st: m.new_state(),
    };
    let mut mine = MtpDrafter::load(mtp, m).unwrap();
    mine.expect_prompt(prompt).unwrap();
    let mut logits = Vec::new();
    for part in prompt.chunks(chunk) {
        let (l, rows) = m.forward_batch_residuals(&mut d.st, part).unwrap();
        logits = l;
        mine.observe_residuals(&rows);
    }
    let mut tokens = Vec::new();
    decode(
        &mut d,
        &mut mine,
        prompt,
        logits,
        &DecodeParams {
            sampling: &greedy(),
            stop: &[],
            max_new,
            max_draft,
            accept: strata_engine::speculate::DraftAccept::Exact,
        },
        &|| false,
        &mut |t| tokens.push(t),
    )
    .unwrap();
    outcome(tokens, Some(&mine))
}

// covers S06-R017
#[test]
fn prompt_rows_fed_per_chunk_give_the_same_drafts_and_cache_holding_one_row() {
    with_pair("r017-chunk", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts().into_iter().filter(|p| p.len() > 3) {
            let whole = decode_run(m, Some(mtp), &prompt, &greedy(), 20, 3);
            let whole_stats = whole.stats.unwrap();
            // the counter discriminates: without the prompt the rows wait until the first round
            assert_eq!(whole_stats.peak_rows, prompt.len(), "{prompt:?}");
            for chunk in [1, 3, 4] {
                let got = decode_run_chunked(m, mtp, &prompt, 20, 3, chunk);
                assert_eq!(got.tokens, whole.tokens, "prompt {prompt:?}, chunk {chunk}");
                let s = got.stats.unwrap();
                assert!(
                    s.peak_rows <= chunk,
                    "chunk {chunk}: held {} rows",
                    s.peak_rows
                );
                assert_eq!(
                    (s.proposed, s.accepted, s.rounds),
                    (
                        whole_stats.proposed,
                        whole_stats.accepted,
                        whole_stats.rounds
                    ),
                    "chunk {chunk}"
                );
                assert_eq!(got.cells, whole.cells);
                let (k, v) = got.cache.clone().unwrap();
                let (wk, wv) = whole.cache.clone().unwrap();
                assert_eq!(bits(&k), bits(&wk), "K, chunk {chunk}");
                assert_eq!(bits(&v), bits(&wv), "V, chunk {chunk}");
            }
        }
    });
}

// covers S06-R017
#[test]
fn expect_prompt_refuses_a_used_drafter_and_a_diverging_prompt_breaks_it() {
    with_pair("r017-guard", &MtpFixture::default(), |m, mtp| {
        let mut used = MtpDrafter::load(mtp, m).unwrap();
        used.observe(1);
        assert!(used.expect_prompt(&[1, 2]).is_err());

        let mut fresh = MtpDrafter::load(mtp, m).unwrap();
        fresh.expect_prompt(&[1, 2, 3]).unwrap();
        fresh.observe(1);
        fresh.observe(2);
        assert!(
            fresh.active(),
            "matching prompt tokens keep the drafter active"
        );
        fresh.observe(9);
        assert!(
            !fresh.active(),
            "a committed token that differs from the prompt breaks the drafter"
        );
    });
}

/// Records every proposal the MTP drafter makes (S16-R007's subset test) and forwards everything else.
struct Recording<'d, 'm, 'a> {
    inner: &'d mut MtpDrafter<'m, 'a>,
    proposed: Vec<u32>,
}

impl Drafter for Recording<'_, '_, '_> {
    fn observe(&mut self, token: u32) {
        self.inner.observe(token);
    }
    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        let v = self.inner.propose(max_draft);
        self.proposed.extend_from_slice(&v);
        v
    }
    fn on_round(&mut self, accepted: usize, committed: &[u32]) {
        self.inner.on_round(accepted, committed);
    }
    fn wants_residuals(&self) -> bool {
        self.inner.wants_residuals()
    }
    fn observe_residuals(&mut self, rows: &[f32]) {
        self.inner.observe_residuals(rows);
    }
}

// covers S06-R016, S16-R007
#[test]
fn a_draft_vocab_subset_restricts_proposals_and_keeps_the_text() {
    with_pair("draft-vocab", &MtpFixture::default(), |m, mtp| {
        // every third id: a real subset the random draft head's argmax often lies outside of
        let subset: Vec<u32> = (0..N_VOCAB as u32).step_by(3).collect();
        for prompt in prompts().iter().take(2) {
            let plain = decode_run(m, None, prompt, &greedy(), 16, 0).tokens;
            let mut d = Run {
                m,
                st: m.new_state(),
            };
            let (logits, rows) = m.forward_batch_residuals(&mut d.st, prompt).unwrap();
            let mut inner = MtpDrafter::load(mtp, m).unwrap().with_draft_vocab(&subset);
            inner.observe_residuals(&rows);
            let mut rec = Recording {
                inner: &mut inner,
                proposed: Vec::new(),
            };
            let mut tokens = Vec::new();
            decode(
                &mut d,
                &mut rec,
                prompt,
                logits,
                &DecodeParams {
                    sampling: &greedy(),
                    stop: &[],
                    max_new: 16,
                    max_draft: 3,
                    accept: strata_engine::speculate::DraftAccept::Exact,
                },
                &|| false,
                &mut |t| tokens.push(t),
            )
            .unwrap();
            assert_eq!(tokens, plain, "the subset must not change the greedy text");
            assert!(
                !rec.proposed.is_empty(),
                "the drafter must still propose (non-vacuous)"
            );
            assert!(
                rec.proposed.iter().all(|t| subset.contains(t)),
                "a proposal outside the subset: {:?} (subset {subset:?})",
                rec.proposed
            );
        }
    });
}

/// As [`decode_run_opts`], but records every MTP proposal (the tuning-switch tests).
#[allow(clippy::too_many_arguments)]
fn record_run(
    m: &Qwen4Exp<'_>,
    mtp: &GgufSet,
    prompt: &[u32],
    sampling: &SamplerParams,
    max_new: usize,
    max_draft: usize,
    accept: strata_engine::speculate::DraftAccept,
    opts: MtpOptions,
) -> (Vec<u32>, Vec<u32>) {
    let mut d = Run {
        m,
        st: m.new_state(),
    };
    let (logits, rows) = m.forward_batch_residuals(&mut d.st, prompt).unwrap();
    let mut inner = MtpDrafter::load(mtp, m).unwrap().with_options(opts);
    inner.observe_residuals(&rows);
    let mut rec = Recording {
        inner: &mut inner,
        proposed: Vec::new(),
    };
    let mut tokens = Vec::new();
    decode(
        &mut d,
        &mut rec,
        prompt,
        logits,
        &DecodeParams {
            sampling,
            stop: &[],
            max_new,
            max_draft,
            accept,
        },
        &|| false,
        &mut |t| tokens.push(t),
    )
    .unwrap();
    (tokens, rec.proposed)
}

// covers S06-R016
#[test]
fn the_min_p_gate_shortens_the_chain_and_keeps_the_text() {
    // S06 Part B / upstream --spec-min-p: the chain ends at the first draft whose probability under the draft head is
    // below min_p. Higher thresholds can only keep fewer drafts, 0 keeps the whole window, 1.0 (impossible for a real
    // softmax) keeps none, and the text is plain decoding's throughout (S06-R001).
    with_pair("min-p", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts().iter().take(2) {
            let plain = decode_run(m, None, prompt, &greedy(), 16, 0).tokens;
            let mut counts = Vec::new();
            for min_p in [0.0f32, 1e-6, 0.05, 0.2, 0.5, 1.0] {
                let opts = MtpOptions {
                    tuning: strata_engine::mtp::MtpTuning {
                        min_p,
                        ..Default::default()
                    },
                    ..MtpOptions::default()
                };
                let (tokens, proposed) = record_run(
                    m,
                    mtp,
                    prompt,
                    &greedy(),
                    16,
                    6,
                    strata_engine::speculate::DraftAccept::Exact,
                    opts,
                );
                assert_eq!(tokens, plain, "min_p {min_p}: the text is plain decoding's");
                counts.push((min_p, proposed.len()));
            }
            assert!(
                counts.windows(2).all(|w| w[0].1 >= w[1].1),
                "the gate must be monotone in min_p: {counts:?}"
            );
            assert!(
                counts[0].1 > 0,
                "min_p 0 keeps the whole window: {counts:?}"
            );
            assert_eq!(
                counts.last().map(|c| c.1),
                Some(0),
                "min_p 1.0 keeps no draft: {counts:?}"
            );
        }
    });
}

// covers S06-R016, S06-R020
#[test]
fn a_temperature_floor_falls_back_to_argmax_drafts() {
    // STRATA_SPEC_MIN_TEMP: below the floor the sampled drafters propose their argmax, exactly as the exact-match mode
    // does; at or above it they sample. Draft-only: the text is unchanged either way.
    with_pair("min-temp", &MtpFixture::default(), |m, mtp| {
        let sampling = SamplerParams {
            temperature: 0.5,
            top_k: 20,
            seed: 11,
            ..SamplerParams::default()
        };
        for prompt in prompts().iter().take(2) {
            let plain = decode_run(m, None, prompt, &sampling, 16, 0).tokens;
            let floor = MtpOptions {
                tuning: strata_engine::mtp::MtpTuning {
                    min_temp: 0.9,
                    ..Default::default()
                },
                ..MtpOptions::default()
            };
            let (below_text, below) = record_run(
                m,
                mtp,
                prompt,
                &sampling,
                16,
                4,
                strata_engine::speculate::DraftAccept::Coupled,
                floor,
            );
            let (exact_text, exact) = record_run(
                m,
                mtp,
                prompt,
                &sampling,
                16,
                4,
                strata_engine::speculate::DraftAccept::Exact,
                floor,
            );
            assert_eq!(below_text, plain);
            assert_eq!(exact_text, plain);
            assert!(!below.is_empty(), "the drafter still proposes");
            assert_eq!(
                below, exact,
                "below the floor the coupled drafter proposes the argmax, as exact match does"
            );
            // at temperature 0.5 >= 0.4 the coupled drafter samples; it still proposes the whole window (the values
            // differ from the argmax, which the exact-mode proposals above are)
            let above = MtpOptions {
                tuning: strata_engine::mtp::MtpTuning {
                    min_temp: 0.4,
                    ..Default::default()
                },
                ..MtpOptions::default()
            };
            let (_, sampled) = record_run(
                m,
                mtp,
                prompt,
                &sampling,
                16,
                4,
                strata_engine::speculate::DraftAccept::Coupled,
                above,
            );
            assert_eq!(sampled.len(), exact.len(), "the same window is proposed");
        }
    });
}
// covers S06-R016, S06-R021
#[test]
fn the_probability_gate_and_temperature_scale_are_draft_only() {
    // STRATA_SPEC_PROB_GATE=top reads q's top probability in the min_p gate (>= the drawn token's, so it can only keep
    // at least as many drafts); STRATA_SPEC_PROB_DT scales the drafter chain's temperature. Both are draft-only.
    with_pair("prob-tuning", &MtpFixture::default(), |m, mtp| {
        let sampling = SamplerParams {
            temperature: 0.8,
            top_k: 20,
            seed: 5,
            ..SamplerParams::default()
        };
        let opts = |gate_top: bool, scale: f32| MtpOptions {
            tuning: strata_engine::mtp::MtpTuning {
                min_p: 0.02,
                prob_gate_top: gate_top,
                draft_temp_scale: scale,
                ..Default::default()
            },
            ..MtpOptions::default()
        };
        for prompt in prompts().iter().take(3) {
            // S06-R021: under probabilistic drafting the text is a sample of the same distribution, so the seed's text
            // is this mode's own; the switches must not move it
            let (reference, pick) = record_run(
                m,
                mtp,
                prompt,
                &sampling,
                16,
                4,
                strata_engine::speculate::DraftAccept::Prob,
                opts(false, 1.0),
            );
            let (t_pick, pick2) = record_run(
                m,
                mtp,
                prompt,
                &sampling,
                16,
                4,
                strata_engine::speculate::DraftAccept::Prob,
                opts(false, 1.0),
            );
            let (t_top, top) = record_run(
                m,
                mtp,
                prompt,
                &sampling,
                16,
                4,
                strata_engine::speculate::DraftAccept::Prob,
                opts(true, 1.0),
            );
            assert_eq!(pick2, pick, "the same settings propose the same drafts");
            assert_eq!(t_pick, reference, "the switches must not move the text");
            assert_eq!(t_top, reference);
            assert!(!pick.is_empty(), "the drafter proposes");
            assert!(
                top.len() >= pick.len(),
                "q's top probability can only lengthen the chain: top {} vs pick {}",
                top.len(),
                pick.len()
            );
            let (t_sharp, sharp) = record_run(
                m,
                mtp,
                prompt,
                &sampling,
                16,
                4,
                strata_engine::speculate::DraftAccept::Prob,
                opts(false, 0.05),
            );
            let (t_flat, flat) = record_run(
                m,
                mtp,
                prompt,
                &sampling,
                16,
                4,
                strata_engine::speculate::DraftAccept::Prob,
                opts(false, 8.0),
            );
            assert_eq!(t_sharp, reference);
            assert_eq!(t_flat, reference);
            assert!(!sharp.is_empty() && !flat.is_empty());
        }
    });
}

// covers S06-R016, S16-R007
#[test]
fn a_subset_head_proposes_the_same_tokens_as_the_masked_full_head() {
    with_pair("subset-head", &MtpFixture::default(), |m, mtp| {
        let subset: Vec<u32> = (0..N_VOCAB as u32).step_by(3).collect();
        for prompt in prompts().iter().take(2) {
            let run = |head_subset: bool| -> (Vec<u32>, Vec<u32>) {
                let mut d = Run {
                    m,
                    st: m.new_state(),
                };
                let (logits, rows) = m.forward_batch_residuals(&mut d.st, prompt).unwrap();
                let opts = MtpOptions {
                    head_subset,
                    ..MtpOptions::default()
                };
                let mut inner = MtpDrafter::load(mtp, m)
                    .unwrap()
                    .with_options(opts)
                    .with_draft_vocab(&subset);
                inner.observe_residuals(&rows);
                let mut rec = Recording {
                    inner: &mut inner,
                    proposed: Vec::new(),
                };
                let mut tokens = Vec::new();
                decode(
                    &mut d,
                    &mut rec,
                    prompt,
                    logits,
                    &DecodeParams {
                        sampling: &greedy(),
                        stop: &[],
                        max_new: 16,
                        max_draft: 3,
                        accept: strata_engine::speculate::DraftAccept::Exact,
                    },
                    &|| false,
                    &mut |t| tokens.push(t),
                )
                .unwrap();
                (rec.proposed, tokens)
            };
            let (full_props, full_text) = run(false);
            let (sub_props, sub_text) = run(true);
            assert_eq!(
                full_text, sub_text,
                "the subset head must not change the text"
            );
            assert!(
                !sub_props.is_empty(),
                "the subset head must still propose (non-vacuous)"
            );
            assert_eq!(
                full_props, sub_props,
                "the subset head's proposals must equal the masked full head's"
            );
            assert!(sub_props.iter().all(|t| subset.contains(t)));
        }
        // repeated ids gather one row each: a large asset of duplicates must not multiply the head's memory
        let duplicated: Vec<u32> = subset.iter().flat_map(|&t| [t, t]).collect();
        let head = MtpSubsetHead::from_model(m, &duplicated).unwrap();
        assert_eq!(head.len(), subset.len());
        assert_eq!(head.ids(), subset.as_slice());
    });
}

// covers S06-R016
#[test]
fn the_adaptive_window_follows_the_acceptance_rate() {
    // S06 Part B: the synthetic fixture's drafts are almost all rejected, so the controller shortens the window (and
    // eventually drafts nothing), while the text is the plain one's; the fixed window keeps proposing.
    with_pair("adaptive", &MtpFixture::default(), |m, mtp| {
        for prompt in prompts().iter().take(2) {
            let plain = decode_run(m, None, prompt, &greedy(), 24, 0).tokens;
            let fixed = decode_run_opts(
                m,
                Some(mtp),
                prompt,
                &greedy(),
                24,
                4,
                strata_engine::speculate::DraftAccept::Exact,
                MtpOptions::default(),
            );
            let adaptive = decode_run_opts(
                m,
                Some(mtp),
                prompt,
                &greedy(),
                24,
                4,
                strata_engine::speculate::DraftAccept::Exact,
                MtpOptions {
                    adaptive: true,
                    ..MtpOptions::default()
                },
            );
            assert_eq!(fixed.tokens, plain);
            assert_eq!(adaptive.tokens, plain, "the window never changes the text");
            let fs = fixed.stats.unwrap();
            let as_ = adaptive.stats.unwrap();
            assert!(as_.proposed > 0, "the first rounds draft (non-vacuous)");
            assert!(
                as_.proposed < fs.proposed,
                "the low acceptance must shorten the window: adaptive {} vs fixed {} proposals",
                as_.proposed,
                fs.proposed
            );
        }
    });
}
