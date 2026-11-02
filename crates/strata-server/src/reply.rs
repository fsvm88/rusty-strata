//! Stripping the one leading space a reply can start with (S02-O7, resolved).
//!
//! A SentencePiece vocabulary encodes a word's leading space as `▁`, which detokenises to a space, so the first piece of a
//! reply is `" Hello"`. llama.cpp's *server* forwards that space (`lstrip = 0`, S02-R037), which makes such a reply render
//! with a leading space in the client. This server strips **at most one** space from the first content piece of a reply —
//! unconditionally, because the artifact is in the `▁` piece and not in `add_space_prefix`: Mixtral, whose GGUF sets
//! `add_space_prefix = false`, still starts a reply with one (measured). The strip is applied where the pieces
//! are produced, so the streaming and non-streaming bodies agree and a chat reply never starts with whitespace. The raw
//! ids are unchanged.

use crate::Kind;

/// Tracks the start of one reply and strips one leading space from its first content piece.
#[derive(Debug, Default)]
pub struct ReplyStart {
    /// No content piece has been emitted yet.
    at_start: bool,
}

impl ReplyStart {
    /// A filter at the start of a reply.
    #[must_use]
    pub fn new() -> Self {
        Self { at_start: true }
    }

    /// Filters one batch of pieces in order. The strip applies to the first [`Kind::Content`] piece only, and to at most
    /// one byte; reasoning pieces never consume it.
    pub(crate) fn filter(&mut self, pieces: Vec<(Kind, String)>) -> Vec<(Kind, String)> {
        let mut out = Vec::with_capacity(pieces.len());
        for (kind, text) in pieces {
            let text = if kind == Kind::Content {
                self.first_text(text)
            } else {
                text
            };
            out.push((kind, text));
        }
        out
    }

    /// The same strip for a caller that only has the reply's text (the CLI's `generate`): consumes the start on the
    /// first call and returns the text with at most one leading space removed.
    pub fn first_text(&mut self, text: String) -> String {
        // an empty piece carries nothing and must not use up the one strip (the detokenizer can emit one first)
        if !self.at_start || text.is_empty() {
            return text;
        }
        self.at_start = false;
        text.strip_prefix(' ').map_or(text.clone(), str::to_owned)
    }
}

#[cfg(test)]
mod tests {
    use super::ReplyStart;
    use crate::Kind;

    fn c(t: &str) -> (Kind, String) {
        (Kind::Content, t.to_owned())
    }

    #[test]
    fn strips_one_space_from_the_first_content_piece_only() {
        let mut f = ReplyStart::new();
        assert_eq!(f.filter(vec![c(" Hello")]), vec![c("Hello")]);
        // later pieces keep their space
        assert_eq!(f.filter(vec![c(" world")]), vec![c(" world")]);
    }

    #[test]
    fn one_space_at_most_across_pieces() {
        // the first content piece is a bare space: it is consumed and the next piece is untouched
        let mut f = ReplyStart::new();
        assert_eq!(f.filter(vec![c(" ")]), vec![c("")]);
        assert_eq!(f.filter(vec![c(" Hello")]), vec![c(" Hello")]);
    }

    #[test]
    fn an_empty_piece_does_not_consume_the_strip() {
        let mut f = ReplyStart::new();
        assert_eq!(f.filter(vec![c("")]), vec![c("")]);
        assert_eq!(f.filter(vec![c(" Hello")]), vec![c("Hello")]);
    }

    #[test]
    fn reasoning_does_not_consume_the_strip() {
        let mut f = ReplyStart::new();
        assert_eq!(
            f.filter(vec![(Kind::Reasoning, " thinking".into())]),
            vec![(Kind::Reasoning, " thinking".into())]
        );
        assert_eq!(f.filter(vec![c(" Paris")]), vec![c("Paris")]);
    }

    #[test]
    fn a_reply_without_a_leading_space_is_untouched() {
        let mut f = ReplyStart::new();
        assert_eq!(f.filter(vec![c("Hello")]), vec![c("Hello")]);
    }
}
