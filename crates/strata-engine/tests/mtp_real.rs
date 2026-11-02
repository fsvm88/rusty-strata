//! The real MTP draft file against the real Swift pack (spec S06-R019). Ignored by default: it needs both files.
//!
//! STRATA_TEST_MTP = path of `mtp-q2_0.gguf` (default `/var/lib/strata/Strata-data/mtp/mtp-q2_0.gguf`);
//! STRATA_TEST_SWIFT = path of the first Swift shard (default under `/var/lib/strata/Strata-data/models/swift-IQ2_XS`).
//! Run with `cargo test -p strata-engine --test mtp_real --release -- --ignored`.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};
use std::time::Instant;
use strata_engine::model::ModelError;
use strata_engine::model4::{Checkpoint4, Qwen4Exp, SeqState4};
use strata_engine::mtp::MtpDrafter;
use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::{DecodeParams, Decoder, Drafter, LookupDrafter, decode};
use strata_gguf::{GgmlType, GgufSet};

const DEFAULT_MTP: &str = "/var/lib/strata/Strata-data/mtp/mtp-q2_0.gguf";
const DEFAULT_SWIFT: &str = "/var/lib/strata/Strata-data/models/swift-IQ2_XS/Swift-Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf";

fn path_or(var: &str, default: &str) -> PathBuf {
    std::env::var_os(var).map_or_else(|| PathBuf::from(default), PathBuf::from)
}

// covers S06-R019
#[test]
#[ignore = "needs the real MTP file and the Swift pack"]
fn the_real_mtp_file_binds_against_the_swift_hparams() {
    let mtp_path = path_or("STRATA_TEST_MTP", DEFAULT_MTP);
    let swift_path = path_or("STRATA_TEST_SWIFT", DEFAULT_SWIFT);
    if !Path::new(&mtp_path).exists() || !Path::new(&swift_path).exists() {
        eprintln!(
            "SKIP: {} or {} not present",
            mtp_path.display(),
            swift_path.display()
        );
        return;
    }
    let main_set = GgufSet::open(&swift_path).expect("open the Swift pack");
    let main = Qwen4Exp::load(&main_set).expect("the Swift pack loads as qwen4exp");
    let mtp_set = GgufSet::open(&mtp_path).expect("open the draft file");
    let d = MtpDrafter::load(&mtp_set, &main)
        .unwrap_or_else(|e| panic!("the real draft file must bind to the Swift hparams: {e}"));
    assert_eq!(d.cells(), 0);
    // the real file stores its routed experts as Q2_0 (the binder checks dims; the type is the file's)
    let info = mtp_set
        .tensor_info("mtp.layers.0.mlp.experts.gate_up_proj")
        .expect("routed experts present");
    assert_eq!(info.ty, GgmlType::Q2_0);
    // one cell with a fixed pseudo-random residual (not a real main residual: that needs a main forward pass, step 4)
    // runs the real Q2_0 experts and BF16 dense weights and must stay finite
    let mut d = d;
    let res: Vec<f32> = (0..main.hp.hc * main.hp.n_embd)
        .map(|i| ((i * 2_654_435_761) % 1000) as f32 / 500.0 - 1.0)
        .collect();
    let cell = d.cell(0, &res, 760).expect("one real-file cell");
    assert!(cell.residual.iter().all(|v| v.is_finite()));
    assert!(cell.logits.iter().all(|v| v.is_finite()));
    assert_eq!(cell.logits.len(), main.hp.n_vocab);
}

/// The Swift pack behind the decode loop, with residuals reported on the traced calls (S06-R015/R016).
struct Swift<'a, 'm> {
    m: &'a Qwen4Exp<'m>,
    st: SeqState4,
}

impl Decoder for Swift<'_, '_> {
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

/// Greedy decode of `max_new` tokens after `prompt`, plain (`mtp` None) or with the MTP drafter. Returns the tokens,
/// the drafter's counters (MTP only) and the seconds taken.
fn greedy_run(
    m: &Qwen4Exp<'_>,
    mtp: Option<&GgufSet>,
    prompt: &[u32],
    max_new: usize,
    max_draft: usize,
) -> (Vec<u32>, Option<strata_engine::mtp::MtpStats>, f64) {
    decode_run(
        m,
        mtp,
        prompt,
        max_new,
        max_draft,
        SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
        strata_engine::speculate::DraftAccept::Exact,
    )
}

/// One decode with the given sampling and acceptance rule; returns the tokens, the MTP counters and the seconds.
#[allow(clippy::too_many_arguments)]
fn decode_run(
    m: &Qwen4Exp<'_>,
    mtp: Option<&GgufSet>,
    prompt: &[u32],
    max_new: usize,
    max_draft: usize,
    sampling: SamplerParams,
    accept: strata_engine::speculate::DraftAccept,
) -> (Vec<u32>, Option<strata_engine::mtp::MtpStats>, f64) {
    let started = Instant::now();
    let mut d = Swift {
        m,
        st: m.new_state(),
    };
    let (logits, rows) = m.forward_batch_residuals(&mut d.st, prompt).unwrap();
    let mut mine = mtp.map(|set| MtpDrafter::load(set, m).unwrap());
    if let Some(x) = mine.as_mut() {
        x.observe_residuals(&rows);
    }
    let mut lookup = LookupDrafter::new(0);
    let drafter: &mut dyn Drafter = match mine.as_mut() {
        Some(x) => x,
        None => &mut lookup,
    };
    let mut out = Vec::new();
    decode(
        &mut d,
        drafter,
        prompt,
        logits,
        &DecodeParams {
            sampling: &sampling,
            stop: &[],
            max_new,
            max_draft,
            accept,
        },
        &|| false,
        &mut |t| out.push(t),
    )
    .unwrap();
    (
        out,
        mine.map(|x| x.stats()),
        started.elapsed().as_secs_f64(),
    )
}

// covers S06-R016
// covers S06-R019
#[test]
#[ignore = "needs the real MTP file and the Swift pack (68 GB: slow, first touch pages it in)"]
fn greedy_text_with_the_real_draft_equals_plain_decoding() {
    let mtp_path = path_or("STRATA_TEST_MTP", DEFAULT_MTP);
    let swift_path = path_or("STRATA_TEST_SWIFT", DEFAULT_SWIFT);
    if !Path::new(&mtp_path).exists() || !Path::new(&swift_path).exists() {
        eprintln!(
            "SKIP: {} or {} not present",
            mtp_path.display(),
            swift_path.display()
        );
        return;
    }
    // raw token ids (this test has no tokenizer): STRATA_TEST_PROMPT_IDS="1,2,3" overrides the default
    let prompt: Vec<u32> = std::env::var("STRATA_TEST_PROMPT_IDS").map_or_else(
        |_| vec![760, 3253, 1196, 760, 3253],
        |v| {
            v.split(',')
                .map(|t| t.trim().parse().expect("a token id"))
                .collect()
        },
    );
    let max_new = 8;
    let main_set = GgufSet::open(&swift_path).expect("open the Swift pack");
    let main = Qwen4Exp::load(&main_set).expect("the Swift pack loads as qwen4exp");
    let mtp_set = GgufSet::open(&mtp_path).expect("open the draft file");
    let (plain, _, t_plain) = greedy_run(&main, None, &prompt, max_new, 0);
    let (drafted, stats, t_mtp) = greedy_run(&main, Some(&mtp_set), &prompt, max_new, 3);
    let stats = stats.expect("the MTP drafter ran");
    eprintln!(
        "real MTP, greedy, prompt {prompt:?}, {max_new} tokens: plain {plain:?} ({t_plain:.1} s), \
         MTP {drafted:?} ({t_mtp:.1} s); rounds {}, proposed {}, accepted {}",
        stats.rounds, stats.proposed, stats.accepted
    );
    assert_eq!(
        drafted, plain,
        "the draft source never changes greedy text (S06-R001)"
    );
    assert!(
        stats.proposed > 0,
        "the drafter must have proposed (non-vacuous)"
    );
}

// covers S06-R020, S06-R021, S06-R019
#[test]
#[ignore = "needs the real MTP file and the Swift pack (68 GB: slow, first touch pages it in)"]
fn sampled_text_with_the_real_draft_keeps_the_seeded_text() {
    // S06-R020: the coupled drafter samples its chain with the verify row's own draw, so the emitted text is the seed's,
    // exactly as plain sampling; S06-R021's probabilistic path is run too (its text is a sample of the same
    // distribution, not of the same seed: only its proposals and termination are checked).
    let mtp_path = path_or("STRATA_TEST_MTP", DEFAULT_MTP);
    let swift_path = path_or("STRATA_TEST_SWIFT", DEFAULT_SWIFT);
    if !Path::new(&mtp_path).exists() || !Path::new(&swift_path).exists() {
        eprintln!(
            "SKIP: {} or {} not present",
            mtp_path.display(),
            swift_path.display()
        );
        return;
    }
    let prompt: Vec<u32> = std::env::var("STRATA_TEST_PROMPT_IDS").map_or_else(
        |_| vec![760, 3253, 1196, 760, 3253],
        |v| {
            v.split(',')
                .map(|t| t.trim().parse().expect("a token id"))
                .collect()
        },
    );
    let sampling = SamplerParams {
        temperature: 0.8,
        top_k: 20,
        seed: 7,
        ..SamplerParams::default()
    };
    let main_set = GgufSet::open(&swift_path).expect("open the Swift pack");
    let main = Qwen4Exp::load(&main_set).expect("the Swift pack loads as qwen4exp");
    let mtp_set = GgufSet::open(&mtp_path).expect("open the draft file");
    // coupled: the text is plain sampling's text for the same seed
    let (plain, _, t_plain) = decode_run(
        &main,
        None,
        &prompt,
        3,
        0,
        sampling,
        strata_engine::speculate::DraftAccept::Coupled,
    );
    let (coupled, stats, t_coupled) = decode_run(
        &main,
        Some(&mtp_set),
        &prompt,
        3,
        3,
        sampling,
        strata_engine::speculate::DraftAccept::Coupled,
    );
    let stats = stats.expect("the MTP drafter ran");
    eprintln!(
        "real MTP, coupled sampling (seed 7): plain {plain:?} ({t_plain:.1} s), MTP {coupled:?} ({t_coupled:.1} s); \
         rounds {}, proposed {}, accepted {}",
        stats.rounds, stats.proposed, stats.accepted
    );
    assert_eq!(
        coupled, plain,
        "coupled drafts use the verify row's own draw (S06-R020)"
    );
    assert!(stats.proposed > 0, "the drafter must have proposed");
    assert!(stats.accepted <= stats.proposed);
    // probabilistic: runs, proposes, and emits the requested length (the distribution rule is the synthetic test's)
    let (prob, stats, t_prob) = decode_run(
        &main,
        Some(&mtp_set),
        &prompt,
        3,
        3,
        sampling,
        strata_engine::speculate::DraftAccept::Prob,
    );
    let stats = stats.expect("the MTP drafter ran");
    eprintln!(
        "real MTP, probabilistic: {prob:?} ({t_prob:.1} s); rounds {}, proposed {}, accepted {}",
        stats.rounds, stats.proposed, stats.accepted
    );
    assert_eq!(prob.len(), 3, "the probabilistic run emits the budget");
    assert!(stats.proposed > 0);
}
