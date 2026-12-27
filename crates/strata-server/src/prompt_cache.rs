//! The prompt-cache checkpoint schedule (spec S10-R011): where along a prompt the reference CPU engine takes
//! snapshots and what each one is for. Ported from the upstream engine's prompt path
//! (`src/program/generate.cpp`; options `--prompt-cache-every`, `--prompt-cache-root`, `--prompt-cache-tail`,
//! `STRATA_CACHE_MESSAGE_BOUNDARY`, `pin=N`).

use serde_json::Value;
use strata_engine::prefix_cache::Role;

/// The smallest shared prefix worth a message-boundary checkpoint (upstream `message_boundary.hpp` default).
pub const MESSAGE_MIN_PREFIX: usize = 8192;
/// The longest tail that still counts as "a short final message" (upstream `message_boundary.hpp` default).
pub const MESSAGE_MAX_TAIL: usize = 1024;

/// Marks where a message's shared part ends in the rendered prompt (upstream `Service.PREFIX_END`): appended to the
/// message text of a `{"message": I, "chars": N}` prefix so the head can be cut exactly there before tokenizing.
pub const PREFIX_END: &str = "\u{1}strata-prefix-end\u{1}";

/// The message the server answers for a malformed `strata_prefix` (upstream's `resolve_prefix` wording).
const PREFIX_HINT: &str = "strata_prefix: {\"messages\": K} (the first K messages), \
     {\"message\": I, \"chars\": N} (the first N characters of message I) or {\"tokens\": N}";

/// One `strata_prefix` specification (spec S10-R011, upstream `resolve_prefix`): where the shared read-only prefix ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixSpec {
    /// The first N prompt tokens.
    Tokens(usize),
    /// The first K messages.
    Messages(usize),
    /// The first N characters of message I's text.
    MessageChars {
        /// Message index (0 or more).
        message: usize,
        /// Characters of that message's text (1 or more).
        chars: usize,
    },
}

/// Parses a `strata_prefix` value (spec S10-R011): `{"messages": K}`, `{"message": I, "chars": N}` or `{"tokens": N}`.
///
/// # Errors
/// The hint text for a wrong shape, or the offending field for a bad number; the server answers a 400 (upstream raises
/// the same way). An unusable but well-formed specification is not an error: the caller drops it and logs.
pub fn parse_prefix_spec(spec: &Value) -> Result<PrefixSpec, String> {
    let obj = spec
        .as_object()
        .filter(|o| !o.is_empty())
        .ok_or_else(|| PREFIX_HINT.to_owned())?;
    let keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    let shape_ok = (keys.len() == 1 && matches!(keys[0], "messages" | "tokens"))
        || (keys.len() == 2 && keys.contains(&"message") && keys.contains(&"chars"));
    if !shape_ok {
        return Err(PREFIX_HINT.to_owned());
    }
    let number = |k: &str, min: u64| -> Result<usize, String> {
        obj.get(k)
            .and_then(Value::as_u64)
            .filter(|n| *n >= min)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("strata_prefix.{k}: a whole number ({min} or more)"))
    };
    if keys.contains(&"messages") {
        return Ok(PrefixSpec::Messages(number("messages", 1)?));
    }
    if keys.contains(&"tokens") {
        return Ok(PrefixSpec::Tokens(number("tokens", 1)?));
    }
    Ok(PrefixSpec::MessageChars {
        message: number("message", 0)?,
        chars: number("chars", 1)?,
    })
}

/// The length of the longest common prefix of two id sequences (upstream `resolve_prefix`'s `lcp`).
#[must_use]
pub fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Whether the first `at` tokens of a prompt of `len` are a prefix to keep a state of: there are some, and at least two follow, the last of
/// which is read on its own for its logits (upstream `resolve_prefix`).
#[must_use]
pub fn usable_prefix(at: usize, len: usize) -> bool {
    at >= 1 && at < len.saturating_sub(1)
}

/// The total bytes a cached snapshot retains: its state bytes plus the token ids and logits row (4 bytes each),
/// saturating instead of wrapping.
#[must_use]
pub(crate) fn retained_bytes(state_bytes: usize, ids: usize, logits: usize) -> usize {
    state_bytes
        .saturating_add(ids.saturating_mul(4))
        .saturating_add(logits.saturating_mul(4))
}

/// Port of `strata::program::message_checkpoint_boundary` (`include/strata/program/message_boundary.hpp`): the
/// position of the turn boundary just before a short final message, or `None`.
///
/// An agent may keep the same long history and replace only the last user message. `turn_at` is the last turn
/// marker's position (the assistant header the new turn starts with), so the prefix before it is what a later
/// request shares. The previous marker must lie within `max_tail` tokens of `turn_at` (a short final message) and no
/// closer to the start than `min_prefix` (a small prompt is cheaper to read again than a checkpoint costs).
///
/// `None` when the request did not start at 0 (`resume > 0`), the prompt has no turn marker, `turn_at` does not sit
/// on `turn_token`, the tail is longer than `max_tail`, or the boundary is closer to the start than `min_prefix`.
#[must_use]
pub fn message_checkpoint_boundary(
    ids: &[u32],
    resume: usize,
    turn_at: usize,
    turn_token: u32,
    min_prefix: usize,
    max_tail: usize,
) -> Option<usize> {
    if turn_at <= resume || turn_at >= ids.len() || ids[turn_at] != turn_token || max_tail == 0 {
        return None;
    }
    for i in (resume + 1..turn_at).rev() {
        if turn_at - i > max_tail {
            return None;
        }
        if ids[i] == turn_token {
            return (i >= min_prefix).then_some(i);
        }
    }
    None
}

/// The prompt-cache checkpoints a request takes beyond its own end (spec S10-R011). Defaults are the upstream
/// engine's: a checkpoint every 16,384 prompt tokens, the root once the system prompt has 2,048 tokens, and the tail
/// and message-boundary checkpoints off.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Schedule {
    /// Periodic checkpoint spacing in fresh prompt tokens; 0 = off (upstream `--prompt-cache-every`, default 16384).
    pub every: usize,
    /// The system prompt must reach this many tokens before a root checkpoint is taken; 0 = off (upstream
    /// `--prompt-cache-root`, default 2048).
    pub root: usize,
    /// Take the extra checkpoint near the prompt's end at its last full prefill chunk (upstream `--prompt-cache-tail`,
    /// default off; requires `every` > 0).
    pub tail: bool,
    /// Take the checkpoint at the turn boundary before a short final message (upstream's opt-in
    /// `STRATA_CACHE_MESSAGE_BOUNDARY=1`, default off).
    pub message_boundary: bool,
    /// The message boundary's smallest shared prefix (upstream constant 8192; a seam for tests).
    pub message_min_prefix: usize,
    /// The message boundary's longest tail (upstream constant 1024; a seam for tests).
    pub message_max_tail: usize,
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            every: 16_384,
            root: 2_048,
            tail: false,
            message_boundary: false,
            message_min_prefix: MESSAGE_MIN_PREFIX,
            message_max_tail: MESSAGE_MAX_TAIL,
        }
    }
}

impl Schedule {
    /// The checkpoint positions for a prompt, ascending, each with the [`Role`] its snapshot carries. Only positions
    /// strictly inside `(start, ids.len())` are returned: the prompt's end is always a checkpoint of its own, taken by
    /// the caller with the logits.
    ///
    /// `turn` is the turn marker the template gave (S10-R008, `None` when it has none) and `turn_at` the last
    /// position in the prompt that holds it. `chunk` is the prefill chunk in effect (`--prefill`). `pin` is the
    /// prefix a request pinned (`strata_prefix`, upstream `pin=N`); upstream ignores one at or past `len - 1`.
    ///
    /// Two checkpoints can land on the same position; the stronger role wins: root, then pin, then plain, then tail
    /// (upstream: a periodic checkpoint due at the same chunk keeps its plain role and does not become the tail).
    #[must_use]
    pub fn cuts(
        &self,
        ids: &[u32],
        start: usize,
        turn: Option<u32>,
        turn_at: Option<usize>,
        chunk: usize,
        pin: Option<usize>,
    ) -> Vec<(usize, Role)> {
        let n = ids.len();
        let mut found: Vec<(usize, Role)> = Vec::new();
        let rank =
            |role: Role| u8::from(role.root) * 4 + u8::from(role.pinned) * 2 + u8::from(!role.tail);
        let mut add = |at: usize, role: Role| {
            if at <= start || at >= n {
                return;
            }
            match found.iter_mut().find(|(p, _)| *p == at) {
                Some(e) if rank(role) > rank(e.1) => e.1 = role,
                Some(_) => {}
                None => found.push((at, role)),
            }
        };
        // The root: the first turn boundary of a prompt read from the start (`--prompt-cache-root`). Every new chat
        // of the same client mounts through it, so the retention rule pins it (S10-R010).
        if self.root > 0
            && start == 0
            && let Some(turn) = turn
        {
            let last = turn_at.unwrap_or(n).min(n);
            if let Some(i) = (1..last).find(|&i| ids[i] == turn)
                && i >= self.root
            {
                add(i, Role::ROOT);
            }
        }
        // The message boundary: the turn before a short final message (opt-in, `STRATA_CACHE_MESSAGE_BOUNDARY`).
        if self.message_boundary
            && let (Some(turn), Some(t)) = (turn, turn_at)
            && let Some(b) = message_checkpoint_boundary(
                ids,
                start,
                t,
                turn,
                self.message_min_prefix,
                self.message_max_tail,
            )
        {
            add(b, Role::PLAIN);
        }
        // The last turn boundary: the checkpoint the next request of the same chat reuses (the reply it re-renders
        // is behind it).
        if let Some(t) = turn_at {
            add(t, Role::PLAIN);
        }
        // The periodic checkpoints, counted in fresh prompt tokens from where the request resumed.
        if self.every > 0 {
            let mut at = start.saturating_add(self.every);
            while at < n {
                add(at, Role::PLAIN);
                at = match at.checked_add(self.every) {
                    Some(next) => next,
                    None => break,
                };
            }
        }
        // The near-tail checkpoint: the prompt's last full prefill chunk (`--prompt-cache-tail`).
        if self.tail && self.every > 0 && chunk > 0 && start <= n {
            add(start + ((n - start) / chunk) * chunk, Role::TAIL);
        }
        // A pinned prefix (`strata_prefix`, upstream `pin=N`): a shared read-only document many questions follow.
        if let Some(p) = pin
            && usable_prefix(p, n)
        {
            add(p, Role::PINNED);
        }
        found.sort_by_key(|&(at, _)| at);
        found
    }
}

#[cfg(test)]
mod prefix_tests {
    use super::{retained_bytes, usable_prefix};

    #[test]
    fn a_snapshot_retains_its_state_ids_and_logits_with_saturating_bytes() {
        let max = usize::MAX;
        assert_eq!(retained_bytes(100, 3, 7), 140);
        assert_eq!(retained_bytes(0, max / 4 + 1, 0), max);
        assert_eq!(retained_bytes(max - 8, 1, 1), max);
    }

    // covers S10-R011
    #[test]
    fn a_prefix_leaves_at_least_two_tokens() {
        for (at, len, usable) in [
            (0, 10, false),
            (1, 10, true),
            (8, 10, true),
            (9, 10, false),
            (10, 10, false),
            (1, 3, true),
            (1, 2, false),
            (0, 0, false),
        ] {
            assert_eq!(usable_prefix(at, len), usable, "{at} of {len}");
        }
    }
}
