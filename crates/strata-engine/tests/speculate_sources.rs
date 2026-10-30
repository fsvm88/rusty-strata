//! S06-R008: the draft source per round. Only prompt lookup is implemented (no MTP layer yet), so the rounds are
//! either lookup windows or plain single-token steps. Checked here against a model-free decoder whose context is
//! recorded, so each draft can be compared with an independent brute-force search of the context.
#![allow(missing_docs)]

use strata_engine::model::ModelError;
use strata_engine::sampler::SamplerParams;
use strata_engine::speculate::{DecodeParams, Decoder, Ending, LookupDrafter, decode};

const VOCAB: u32 = 40;

/// The model's favourite next token after `hist`. It depends on the whole history (a hash mod 3), so a lookup draft
/// copied from an earlier occurrence sometimes disagrees with it: the sampler then rejects the draft. The repeated
/// prompt still gives prompt-lookup matches to propose from.
fn favourite(hist: &[u32]) -> u32 {
    let h = hist.iter().fold(0u64, |a, &t| {
        a.wrapping_mul(31).wrapping_add(u64::from(t) + 1)
    });
    ((hist[hist.len() - 1] as u64 * 7 + h % 3) % u64::from(VOCAB)) as u32
}

fn logits_after(hist: &[u32]) -> Vec<f32> {
    let fav = favourite(hist) as usize;
    (0..VOCAB as usize)
        .map(|i| {
            if i == fav {
                5.0
            } else {
                ((i * 37 + fav) % 13) as f32 * 0.1
            }
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
enum Event {
    /// Context before the call, and the tokens fed.
    Feed(Vec<u32>, Vec<u32>),
    FeedAll(Vec<u32>, Vec<u32>),
    Restore,
}

#[derive(Default)]
struct Scripted {
    hist: Vec<u32>,
    events: Vec<Event>,
}

impl Decoder for Scripted {
    type Checkpoint = usize;
    fn feed(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.events
            .push(Event::Feed(self.hist.clone(), tokens.to_vec()));
        self.hist.extend(tokens);
        Ok(logits_after(&self.hist))
    }
    fn feed_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        self.events
            .push(Event::FeedAll(self.hist.clone(), tokens.to_vec()));
        let mut rows = Vec::new();
        for &t in tokens {
            self.hist.push(t);
            rows.extend(logits_after(&self.hist));
        }
        Ok(rows)
    }
    fn checkpoint(&self) -> usize {
        self.hist.len()
    }
    fn restore(&mut self, ck: &usize) {
        self.events.push(Event::Restore);
        self.hist.truncate(*ck);
    }
}

/// Prompt-lookup as the spec words it, by brute force: the latest earlier occurrence of the last three tokens
/// (one that is followed by at least one token), and what followed it, at most `max` tokens.
fn brute_lookup(ctx: &[u32], max: usize) -> Option<Vec<u32>> {
    let n = ctx.len();
    if n < 4 {
        return None;
    }
    let key = &ctx[n - 3..];
    let at = (0..n - 3).rev().find(|&s| &ctx[s..s + 3] == key)?;
    Some(ctx[at + 3..n.min(at + 3 + max)].to_vec())
}

/// Runs `decode` on the scripted model; returns the tokens, the ending and the recorded calls.
fn run(
    prompt: &[u32],
    params: &SamplerParams,
    max_new: usize,
    max_draft: usize,
) -> (Vec<u32>, Ending, Vec<Event>) {
    let mut d = Scripted::default();
    let logits = d.feed(prompt).unwrap();
    d.events.clear();
    let mut out = Vec::new();
    let p = DecodeParams {
        sampling: params,
        stop: &[],
        max_new,
        max_draft,
        accept: strata_engine::speculate::DraftAccept::Exact,
    };
    let mut drafter = LookupDrafter::new(max_draft);
    let (n, end) = decode(
        &mut d,
        &mut drafter,
        prompt,
        logits,
        &p,
        &|| false,
        &mut |t| out.push(t),
    )
    .unwrap();
    assert_eq!(n, out.len());
    (out, end, d.events)
}

/// Checks every round against the rules of S06-R008 and returns (lookup windows, plain steps).
fn audit(events: &[Event], max_draft: usize) -> (usize, usize) {
    let (mut windows, mut plain) = (0, 0);
    for (i, ev) in events.iter().enumerate() {
        match ev {
            Event::FeedAll(before, tokens) => {
                // a lookup window: [next, drafts...] where the drafts are what followed the latest match
                windows += 1;
                assert!(
                    tokens.len() >= 2 && tokens.len() - 1 <= max_draft,
                    "window {tokens:?}"
                );
                let mut ctx = before.clone();
                ctx.push(tokens[0]);
                let cont = brute_lookup(&ctx, max_draft).expect("a window needs a lookup match");
                assert_eq!(
                    &tokens[1..],
                    &cont[..tokens.len() - 1],
                    "drafts are the continuation of the match"
                );
            }
            Event::Feed(before, tokens) => {
                if i > 0 && events[i - 1] == Event::Restore {
                    // replay of the kept prefix after a rejected draft (S06-R004), not a new round
                    continue;
                }
                // a plain round feeds exactly one token, and no lookup match exists in the context
                assert_eq!(
                    tokens.len(),
                    1,
                    "a multi-token feed only follows a rollback"
                );
                plain += 1;
                let mut ctx = before.clone();
                ctx.extend(tokens);
                assert!(
                    brute_lookup(&ctx, max_draft).is_none(),
                    "a round with a match must draft"
                );
            }
            Event::Restore => {}
        }
    }
    (windows, plain)
}

fn greedy() -> SamplerParams {
    SamplerParams {
        temperature: 0.0,
        ..SamplerParams::default()
    }
}

// covers S06-R008
#[test]
fn each_round_is_a_lookup_window_or_a_plain_step() {
    let prompts: [&[u32]; 3] = [
        &[3, 9, 27, 5, 11, 2, 8],
        &[1, 2, 3, 1, 2, 3, 1, 2, 3, 1],
        &[30, 31, 32, 33, 34, 35, 36],
    ];
    let mut total_windows = 0;
    let mut total_plain = 0;
    for prompt in prompts {
        for max_draft in [1, 4, 8] {
            let (plain_out, _, _) = run(prompt, &greedy(), 40, 0);
            let (out, end, events) = run(prompt, &greedy(), 40, max_draft);
            assert_eq!(out, plain_out, "lookup drafts never change greedy output");
            assert_eq!(end, Ending::Length);
            let (w, p) = audit(&events, max_draft);
            total_windows += w;
            total_plain += p;
        }
    }
    assert!(
        total_windows > 0,
        "the repetitive prompts must produce lookup windows"
    );
    assert!(
        total_plain > 0,
        "a round without a match must be a plain step"
    );
}

// covers S06-R008
#[test]
fn lookup_drafts_are_judged_by_exact_match_under_sampling() {
    // top_k = 1 makes the sampler pick the favourite token at any temperature; drafts that differ from it are
    // rejected even when the lookup proposes them, and the output still equals plain decoding.
    let sampled = SamplerParams {
        temperature: 0.8,
        top_k: 1,
        seed: 7,
        ..SamplerParams::default()
    };
    let prompt = [4u32, 9, 4, 9, 4, 9, 13, 4, 9];
    let (plain, _, _) = run(&prompt, &sampled, 60, 0);
    let (spec, _, events) = run(&prompt, &sampled, 60, 6);
    assert_eq!(spec, plain);
    let (windows, _) = audit(&events, 6);
    let rollbacks = events.iter().filter(|e| **e == Event::Restore).count();
    assert!(windows > 0, "lookup windows happened");
    assert!(
        rollbacks > 0,
        "some lookup draft was not the sampler's pick and was rejected"
    );
}
