//! From a reply's text to what the client gets: reasoning, answer text, and calls (spec S12d).
//!
//! thinking pieces -> the calls written inside the reasoning (S12d-R014) -> the tool parser (answer text only) -> the stop
//! strings. [`ReplyRoute`] holds the state of all of them and returns events; it knows no channel, engine or metrics.

use serde_json::{Map, Value};

use crate::engine::Finish;
use crate::generation::{CallReading, Out};
use crate::reply::ReplyStart;
use crate::stop::StopMatcher;
use crate::think::{Kind, ThinkSplitter};
use crate::toolcall::{ReasonCalls, ReasonEvent, ToolEvent, ToolParser};

/// The reading of one reply.
pub(crate) struct ReplyRoute {
    think: ThinkSplitter,
    // SentencePiece replies start with the `▁` space; at most one is stripped (S02-O7) before anything reads the text, so
    // the streamed and collected bodies agree
    start: ReplyStart,
    reason: ReasonCalls,
    tools: ToolParser,
    stops: StopMatcher,
    /// Calls rescued from the reasoning while the tool parser was inside a streamed call (S12d-R013): every encoder ends
    /// the streamed call on the next [`Out::Call`], so a foreign call between its `CallStart` and its `Call` would close it
    /// mid-argument and then emit the real call a second time.
    held: Vec<(String, Value)>,
    /// Calls sent.
    pub calls: usize,
    /// Tokens that produced reasoning text (the Responses usage block reports it; upstream counts `thinking_n`).
    pub reasoning_tokens: usize,
}

impl ReplyRoute {
    /// A route for a reply that starts inside the reasoning when `thinking`; `schemas` are the declared tools' parameters
    /// and `stop` the request's stop strings.
    pub(crate) fn new(
        thinking: bool,
        schemas: Map<String, Value>,
        stop: Vec<String>,
        reading: CallReading,
    ) -> Self {
        Self {
            think: ThinkSplitter::new(thinking),
            start: ReplyStart::new(),
            reason: ReasonCalls::new(schemas.clone()).with_recovery(reading.recover),
            tools: ToolParser::new(schemas)
                .with_recovery(reading.recover)
                .with_streaming(reading.stream),
            stops: StopMatcher::new(stop),
            held: Vec::new(),
            calls: 0,
            reasoning_tokens: 0,
        }
    }

    /// The opening of a forced call: it is already in the prompt, and the reply is the rest of that call.
    pub(crate) fn forced(&mut self, opening: &str) -> Vec<Out> {
        self.pieces(vec![(Kind::Content, opening.to_owned())], true)
    }

    /// The text of one token.
    pub(crate) fn token(&mut self, text: &str) -> Vec<Out> {
        let before = self.think.in_reasoning();
        let pieces = self.start.filter(self.think.push(text));
        if before && pieces.iter().any(|(k, _)| *k == Kind::Reasoning) {
            self.reasoning_tokens += 1;
        }
        let mut out = self.pieces(pieces, !self.think.in_reasoning());
        self.harmony_calls(true, &mut out);
        out
    }

    /// The function calls of a Harmony reply (S12a-R017): a declared tool with an object for arguments is a call,
    /// anything else is shown as the model wrote it. A call without its closing marker is whole if the model ended its
    /// turn there.
    fn harmony_calls(&mut self, natural: bool, out: &mut Vec<Out>) {
        for call in self.think.take_calls() {
            self.settle(out);
            let arguments = serde_json::from_str::<Value>(call.body.trim())
                .ok()
                .filter(Value::is_object)
                .filter(|_| self.tools.declares(&call.name));
            let event = match arguments {
                Some(arguments) => ToolEvent::Call {
                    name: call.name,
                    arguments,
                    complete: call.closed || natural,
                },
                None => ToolEvent::Content(call.raw),
            };
            self.parsed(event, out);
        }
    }

    /// The end of the reply: `tail` is the text the detokeniser still held, and everything held back here is settled.
    /// `natural`: the model ended its turn itself.
    pub(crate) fn finish(&mut self, tail: &str, natural: bool) -> Vec<Out> {
        let mut pieces = if tail.is_empty() {
            Vec::new()
        } else {
            self.think.push(tail)
        };
        pieces.extend(self.think.finish());
        let mut out = self.pieces(pieces, !self.think.in_reasoning());
        self.harmony_calls(natural, &mut out);
        // a call in the reasoning settles now: an act only on a natural stop (S12d-R014 d, e)
        for ev in self.reason.finish(natural) {
            self.reasoned(ev, &mut out);
        }
        // a call cut by the token limit and any held text become content
        for ev in self.tools.finish() {
            self.parsed(ev, &mut out);
        }
        // the streamed call has ended (if it was open), so its held rescues go now
        self.release(&mut out);
        if !self.stopped() {
            let rest = self.stops.flush();
            if !rest.is_empty() {
                out.push(Out::Piece(Kind::Content, rest));
            }
        }
        out
    }

    /// `answering`: `</think>` has come, so the reasoning has ended even if no answer text follows it yet.
    fn pieces(&mut self, pieces: Vec<(Kind, String)>, answering: bool) -> Vec<Out> {
        let mut out = Vec::new();
        for (kind, text) in pieces {
            if kind == Kind::Reasoning {
                for ev in self.reason.push(&text) {
                    self.reasoned(ev, &mut out);
                }
                continue;
            }
            // the answer has started: the reasoning is settled before its first piece (S12d-R014 h)
            self.settle(&mut out);
            for ev in self.tools.push(&text) {
                self.parsed(ev, &mut out);
            }
            // a call rescued while this piece was inside a streamed call is released once it ends
            self.release(&mut out);
        }
        if answering {
            self.settle(&mut out);
            self.release(&mut out);
        }
        out
    }

    fn settle(&mut self, out: &mut Vec<Out>) {
        for ev in self.reason.answer_started() {
            self.reasoned(ev, out);
        }
    }

    /// One reasoning event (S12d-R014): its text, or a call rescued from it (whole, at its settling).
    fn reasoned(&mut self, ev: ReasonEvent, out: &mut Vec<Out>) {
        match ev {
            ReasonEvent::Reasoning(text) => out.push(Out::Piece(Kind::Reasoning, text)),
            ReasonEvent::Call { name, arguments } => {
                self.held.push((name, arguments));
                self.release(out);
            }
        }
    }

    /// One event of the tool parser.
    fn parsed(&mut self, ev: ToolEvent, out: &mut Vec<Out>) {
        out.push(match ev {
            ToolEvent::Content(text) => {
                let text = self.stops.push(&text);
                if text.is_empty() {
                    return;
                }
                Out::Piece(Kind::Content, text)
            }
            ToolEvent::Call {
                name,
                arguments,
                complete,
            } => {
                self.calls += 1;
                Out::Call {
                    name,
                    arguments,
                    complete,
                }
            }
            ToolEvent::CallStart { name } => Out::CallStart { name },
            ToolEvent::Args(text) => Out::Args(text),
        });
    }

    /// The held calls, in the order they were rescued, unless a streamed call is open.
    fn release(&mut self, out: &mut Vec<Out>) {
        if self.tools.in_call() {
            return;
        }
        for (name, arguments) in self.held.drain(..) {
            self.calls += 1;
            out.push(Out::Call {
                name,
                arguments,
                complete: true,
            });
        }
    }

    /// Has a stop string ended the reply?
    pub(crate) fn stopped(&self) -> bool {
        self.stops.hit.is_some()
    }

    /// The stop string that ended the reply.
    pub(crate) fn stop_string(&self) -> Option<&str> {
        self.stops.hit.as_deref()
    }

    /// Calls rescued from the reasoning, and declared calls kept as reasoning text.
    pub(crate) fn rescues(&self) -> (usize, usize) {
        (self.reason.rescued, self.reason.refused)
    }

    /// The `finish_reason` of a reply whose engine ended with `engine`.
    pub(crate) fn finish_reason(&self, engine: &Finish) -> &'static str {
        match engine {
            _ if self.stopped() => "stop",
            Finish::Stop if self.calls > 0 => "tool_calls",
            Finish::Stop | Finish::Cancelled => "stop",
            Finish::Length => "length",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const CALL: &str = "<tool_call>\n<function=find>\n<parameter=q>\nrust\n</parameter>\n</function>\n</tool_call>";

    fn route(thinking: bool, stop: &[&str], stream: bool) -> ReplyRoute {
        let mut schemas = Map::new();
        schemas.insert(
            "find".into(),
            json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        );
        let stop = stop.iter().map(|s| (*s).to_owned()).collect();
        let reading = CallReading {
            recover: false,
            stream,
        };
        ReplyRoute::new(thinking, schemas, stop, reading)
    }

    /// The events as text, neighbouring pieces of one kind joined: `r:` reasoning, `c:` content.
    fn told(events: Vec<Out>) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for ev in events {
            let (tag, text) = match ev {
                Out::Piece(Kind::Reasoning, t) => ("r:", t),
                Out::Piece(Kind::Content, t) => ("c:", t),
                Out::Args(t) => ("args:", t),
                Out::CallStart { name } => ("start:", name),
                Out::Call {
                    name,
                    arguments,
                    complete,
                } => ("call:", format!("{name} {arguments} {complete}")),
                Out::Done { .. } | Out::Failed(_) => unreachable!("the route sends no end"),
            };
            match out.last_mut() {
                Some(last) if last.starts_with(tag) && !tag.starts_with("call") => {
                    last.push_str(&text);
                }
                _ => out.push(format!("{tag}{text}")),
            }
        }
        out
    }

    /// The whole reply, `n` characters a token.
    fn read(r: &mut ReplyRoute, text: &str, n: usize, natural: bool) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let mut events = Vec::new();
        for c in chars.chunks(n) {
            events.extend(r.token(&c.iter().collect::<String>()));
        }
        events.extend(r.finish("", natural));
        told(events)
    }

    #[test]
    fn reasoning_answer_and_call_come_out_in_order_however_the_text_is_cut() {
        let text = format!("why</think>The answer.\n{CALL}");
        for n in [1, 2, 7, 1000] {
            let mut r = route(true, &[], false);
            let got = read(&mut r, &text, n, true);
            assert_eq!(
                got,
                ["r:why", "c:The answer.", r#"call:find {"q":"rust"} true"#],
                "{n} characters a token"
            );
            assert_eq!((r.calls, r.finish_reason(&Finish::Stop)), (1, "tool_calls"));
        }
    }

    // covers S12a-R017
    #[test]
    fn a_harmony_call_of_a_declared_tool_is_a_tool_call() {
        let text = |name: &str, body: &str| {
            format!(
                "<|channel|>analysis<|message|>hm<|end|><|start|>assistant to=functions.{name}<|channel|>commentary json<|message|>{body}"
            )
        };
        // the closing marker may not arrive as text: a natural stop completes the call
        for (closing, natural, complete) in [
            ("<|call|>", true, true),
            ("", true, true),
            ("", false, false),
        ] {
            let mut r = route(false, &[], true);
            let got = read(
                &mut r,
                &format!("{}{closing}", text("find", r#"{"q":"rust"}"#)),
                3,
                natural,
            );
            assert_eq!(
                got,
                [
                    "r:hm".to_owned(),
                    format!(r#"call:find {{"q":"rust"}} {complete}"#)
                ]
            );
            assert_eq!(r.calls, 1);
        }
        // an unknown tool or a body that is no object stays visible
        for (name, body) in [("other", "{}"), ("find", "not json"), ("find", "[1]")] {
            let mut r = route(false, &[], false);
            let got = read(&mut r, &format!("{}<|call|>", text(name, body)), 1000, true);
            assert_eq!(r.calls, 0);
            assert!(got[1].starts_with("c:") && got[1].contains(body), "{got:?}");
        }
    }

    #[test]
    fn only_tokens_with_reasoning_text_are_counted_as_reasoning() {
        let mut r = route(true, &[], false);
        for t in ["a", "b", "</think>", "c", "d"] {
            r.token(t);
        }
        assert_eq!(r.reasoning_tokens, 2);
    }

    #[test]
    fn a_stop_string_ends_the_reply_and_is_not_sent() {
        let mut r = route(false, &["END"], false);
        // held back while it could still become the stop string
        assert_eq!(told(r.token("one E")), ["c:one "]);
        assert!(!r.stopped());
        assert!(told(r.token("ND two")).is_empty());
        assert!(r.stopped());
        assert!(r.finish("", true).is_empty());
        assert_eq!(r.stop_string(), Some("END"));
        // the engine was cancelled for it, or ended by itself: a stop either way
        for end in [Finish::Cancelled, Finish::Stop, Finish::Length] {
            assert_eq!(r.finish_reason(&end), "stop");
        }
    }

    #[test]
    fn text_held_back_for_a_stop_string_is_sent_at_the_end() {
        let mut r = route(false, &["END"], false);
        assert_eq!(read(&mut r, "one E", 1, true), ["c:one E"]);
        assert_eq!(r.finish_reason(&Finish::Length), "length");
    }

    #[test]
    fn a_call_in_the_reasoning_is_an_act_only_when_the_turn_ends_there() {
        let text = format!("I will look.\n{CALL}");
        let mut r = route(true, &[], false);
        let got = read(&mut r, &text, 5, true);
        assert_eq!(got.last().unwrap(), r#"call:find {"q":"rust"} true"#);
        assert_eq!((r.rescues().0, r.calls), (1, 1));
        // cut by the token limit, the same text is a thought
        let mut r = route(true, &[], false);
        let got = read(&mut r, &text, 5, false);
        assert!(got.iter().all(|s| s.starts_with("r:")), "{got:?}");
        assert_eq!((r.rescues().0, r.calls), (0, 0));
    }

    #[test]
    fn a_streamed_call_starts_before_its_arguments() {
        let mut r = route(false, &[], true);
        let got = read(&mut r, CALL, 4, true);
        assert_eq!(got.first().unwrap(), "start:find");
        assert_eq!(got.last().unwrap(), r#"call:find {"q":"rust"} true"#);
        assert_eq!(r.calls, 1);
    }

    #[test]
    fn a_forced_call_is_read_from_its_opening() {
        let (opening, rest) = CALL.split_at(CALL.find("<parameter").unwrap());
        let mut r = route(false, &[], false);
        let mut events = r.forced(opening);
        events.extend(r.token(rest));
        events.extend(r.finish("", true));
        assert_eq!(told(events), [r#"call:find {"q":"rust"} true"#]);
    }

    #[test]
    fn one_leading_space_is_dropped_from_the_answer() {
        let mut r = route(false, &[], false);
        assert_eq!(read(&mut r, "  two", 2, true), ["c: two"]);
    }
}
