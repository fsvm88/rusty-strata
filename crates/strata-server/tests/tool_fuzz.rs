//! Randomised robustness of the tool-call parser (spec S12d-R003, R015) and of the reasoning rescue (S12d-R016): no
//! panic on any mix of tag fragments, and the merged result does not depend on how the text is chunked.
// covers S12d-R015

use serde_json::{Map, Value, json};
use strata_server::toolcall::{ReasonCalls, ReasonEvent, ToolEvent, ToolParser};

const PIECES: &[&str] = &[
    "<tool_call>",
    "</tool_call>",
    "<function=get_weather>",
    "</function>",
    "<parameter=city>",
    "<parameter=days>",
    "</parameter>",
    "\n",
    " ",
    "Paris",
    "3",
    "{\"a\": 1}",
    "<",
    "</",
    "<tool_",
    "`",
    "```",
    "<parameter=",
    "é",
    "<function=",
    "</think>",
    "x",
    "<parameter=get_weather>",
    "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}",
];

fn schemas() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("get_weather".into(), json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}));
    m
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

fn merged(ev: Vec<ToolEvent>) -> Vec<ToolEvent> {
    let mut out: Vec<ToolEvent> = Vec::new();
    for e in ev {
        match (out.last_mut(), e) {
            (Some(ToolEvent::Content(a)), ToolEvent::Content(b)) => a.push_str(&b),
            (Some(ToolEvent::Args(a)), ToolEvent::Args(b)) => a.push_str(&b),
            (_, e) => out.push(e),
        }
    }
    out
}

fn run(text: &str, cuts: &[usize], recover: bool, stream: bool) -> Vec<ToolEvent> {
    let mut p = ToolParser::new(schemas())
        .with_recovery(recover)
        .with_streaming(stream);
    let mut out = Vec::new();
    let mut at = 0;
    for &c in cuts {
        out.extend(p.push(&text[at..c]));
        at = c;
    }
    out.extend(p.push(&text[at..]));
    out.extend(p.finish());
    merged(out)
}

#[test]
fn random_tag_soup_never_panics_and_is_chunking_independent() {
    let mut rng = Rng(0x5eed);
    for _ in 0..3000 {
        let n = 1 + rng.next() as usize % 14;
        let text: String = (0..n)
            .map(|_| PIECES[rng.next() as usize % PIECES.len()])
            .collect();
        let bounds: Vec<usize> = (0..=text.len())
            .filter(|i| text.is_char_boundary(*i))
            .collect();
        let mut cuts: Vec<usize> = (0..(rng.next() % 5))
            .map(|_| bounds[rng.next() as usize % bounds.len()])
            .collect();
        cuts.sort_unstable();
        for (recover, stream) in [(false, false), (false, true), (true, false)] {
            let whole = run(&text, &[], recover, stream);
            let split = run(&text, &cuts, recover, stream);
            let by_char: Vec<usize> = bounds[1..bounds.len() - 1].to_vec();
            let fine = run(&text, &by_char, recover, stream);
            // adjacent content and Args pieces are merged: only their concatenation is promised
            assert_eq!(
                whole, split,
                "recover={recover} stream={stream} cuts={cuts:?} text={text:?}"
            );
            assert_eq!(
                whole, fine,
                "recover={recover} stream={stream} char-by-char text={text:?}"
            );
        }
    }
}

fn reason_merged(ev: Vec<ReasonEvent>) -> Vec<ReasonEvent> {
    let mut out: Vec<ReasonEvent> = Vec::new();
    for e in ev {
        match (out.last_mut(), e) {
            (Some(ReasonEvent::Reasoning(a)), ReasonEvent::Reasoning(b)) => a.push_str(&b),
            (_, e) => out.push(e),
        }
    }
    out
}

fn reason_run(text: &str, cuts: &[usize], recover: bool) -> Vec<ReasonEvent> {
    let mut rc = ReasonCalls::new(schemas()).with_recovery(recover);
    let mut out = Vec::new();
    let mut at = 0;
    for &c in cuts {
        out.extend(rc.push(&text[at..c]));
        at = c;
    }
    out.extend(rc.push(&text[at..]));
    out.extend(rc.finish(true));
    reason_merged(out)
}

// covers S12d-R016
#[test]
fn random_reasoning_soup_never_panics_and_is_chunking_independent() {
    let mut rng = Rng(0xfeed);
    for _ in 0..3000 {
        let n = 1 + rng.next() as usize % 14;
        let text: String = (0..n)
            .map(|_| PIECES[rng.next() as usize % PIECES.len()])
            .collect();
        let bounds: Vec<usize> = (0..=text.len())
            .filter(|i| text.is_char_boundary(*i))
            .collect();
        let mut cuts: Vec<usize> = (0..(rng.next() % 5))
            .map(|_| bounds[rng.next() as usize % bounds.len()])
            .collect();
        cuts.sort_unstable();
        let by_char: Vec<usize> = bounds[1..bounds.len() - 1].to_vec();
        for recover in [false, true] {
            let whole = reason_run(&text, &[], recover);
            let split = reason_run(&text, &cuts, recover);
            let fine = reason_run(&text, &by_char, recover);
            assert_eq!(
                whole, split,
                "recover={recover} cuts={cuts:?} text={text:?}"
            );
            assert_eq!(whole, fine, "recover={recover} char-by-char text={text:?}");
            // nothing is lost when no call came out: the reasoning is the text
            if !whole.iter().any(|e| matches!(e, ReasonEvent::Call { .. })) {
                let said: String = whole
                    .iter()
                    .filter_map(|e| match e {
                        ReasonEvent::Reasoning(t) => Some(t.as_str()),
                        ReasonEvent::Call { .. } => None,
                    })
                    .collect();
                assert_eq!(said, text, "recover={recover} text={text:?}");
            }
        }
    }
}
