//! S10-R010/R011: the prompt-cache checkpoint schedule (upstream `--prompt-cache-every`, `--prompt-cache-root`,
//! `--prompt-cache-tail`, `STRATA_CACHE_MESSAGE_BOUNDARY`) and the retention it feeds, plus the upstream
//! `message_boundary_test.cpp` selector cases ported one by one.
#![allow(missing_docs)]

// the tiny qwen4exp fixture from the engine tests (included from its file, not copied)
#[path = "../../strata-engine/tests/common/mod.rs"]
mod engine_common;

mod common;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};

use common::meta::{MARKER_END, MARKER_START};
use serde_json::json;
use strata_engine::prefix_cache::Role;
use strata_engine::sampler::SamplerParams;
use strata_gguf::Value;
use strata_server::cpu::CpuEngine;
use strata_server::engine::Engine;
use strata_server::engine::{GenRequest, GenStats};
use strata_server::prompt_cache::{
    MESSAGE_MAX_TAIL, MESSAGE_MIN_PREFIX, Schedule, message_checkpoint_boundary,
};

/// The turn marker of the fixture template in the fixture vocabulary (the first special token after the five byte
/// tokens `u`, `s`, `e`, `r`, `\n`): the last special token before the probe user text.
const TURN: u32 = 5;

/// The ChatML-ish template the fixture carries.
fn template() -> String {
    format!(
        "{{%- for m in messages %}}{MARKER_START}{{{{ m.role }}}}\n{{{{ m.content }}}}{MARKER_END}\n{{%- endfor %}}"
    )
}

/// Writes the tiny qwen4exp fixture with a small byte vocabulary and the ChatML-ish [`template`].
fn fixture(tag: &str) -> PathBuf {
    use strata_tok::byte_to_char;
    // only the bytes the marker scan needs (the special tokens are split off before the BPE runs) plus the two
    // specials themselves: ids stay under the model's 96 embedding rows
    let mut tokens: Vec<Value> = b"user\n"
        .iter()
        .map(|&b| Value::Str(byte_to_char(b).to_string()))
        .collect();
    let mut types = vec![Value::I32(1); tokens.len()];
    for special in [MARKER_START, MARKER_END] {
        tokens.push(Value::Str(special.into()));
        types.push(Value::I32(3)); // CONTROL
    }
    let bytes = engine_common::tiny_qwen4_with(
        11,
        &[
            ("tokenizer.ggml.model", Value::Str("gpt2".into())),
            ("tokenizer.ggml.pre", Value::Str("qwen35".into())),
            ("tokenizer.ggml.tokens", Value::Array(tokens)),
            ("tokenizer.ggml.merges", Value::Array(Vec::new())),
            ("tokenizer.ggml.token_type", Value::Array(types)),
            ("tokenizer.chat_template", Value::Str(template())),
        ],
    );
    let path =
        std::env::temp_dir().join(format!("strata-pcache-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

fn greedy(max_new: usize, ids: Vec<u32>) -> GenRequest {
    GenRequest {
        ids,
        max_new,
        sampling: SamplerParams {
            temperature: 0.0,
            ..SamplerParams::default()
        },
        progress: Arc::new(AtomicU64::new(0)),
        prefill: Arc::new(strata_server::engine::Prefill::default()),
        pin: None,
        checkpoint: true,
    }
}

fn run(e: &CpuEngine, ids: Vec<u32>) -> (Vec<u32>, GenStats) {
    let req = greedy(2, ids);
    let mut out = Vec::new();
    let stats = e
        .generate(&req, &AtomicBool::new(false), &mut |t| out.push(t))
        .unwrap();
    (out, stats)
}

/// The heartbeat the engine derived from the template must be the fixture's turn marker, or the tests below would
/// silently exercise nothing.
fn engine_at(path: &Path, entries: usize, schedule: Schedule) -> CpuEngine {
    let e = CpuEngine::open_lazy(path, "m", 4096)
        .unwrap()
        .with_prefill(8)
        .with_prompt_cache(entries, 1 << 30, schedule);
    assert_eq!(e.turn_marker(), Some(TURN), "the template's turn marker");
    e
}

// covers S10-R011
// The upstream `message_boundary_test.cpp` cases, one by one. The upstream signature uses -1 for "no resume" / "no
// turn" / "no turn token" and a negative `min_prefix` for "invalid"; the Rust port takes unsigned values, so those
// four cases pass the unsigned spellings of the same intent.
#[test]
fn the_upstream_message_boundary_selector_cases() {
    const TOKEN: u32 = 248_045;
    let mut ids = vec![7u32; 33_100];
    for i in [0, 12, 32_800, 33_000] {
        ids[i] = TOKEN;
    }
    let check = |resume: usize, turn: usize, expected: Option<usize>| {
        assert_eq!(
            message_checkpoint_boundary(
                &ids,
                resume,
                turn,
                TOKEN,
                MESSAGE_MIN_PREFIX,
                MESSAGE_MAX_TAIL
            ),
            expected,
            "resume {resume}, turn {turn}"
        );
    };
    check(0, 33_000, Some(32_800));
    check(22_016, 33_000, Some(32_800));
    check(32_800, 33_000, None);
    check(33_000, 33_000, None);
    check(usize::MAX, 33_000, None); // upstream: resume < 0
    check(0, ids.len(), None); // upstream: turn_at < 0
    check(0, 33_100, None);
    check(0, 32_999, None);
    check(0, 12, None);
    check(0, 32_800, None);
    for tail in [1usize, 63, 64, 512, 1024, 1025, 2048] {
        let mut fixture = vec![9u32; 8192 + tail + 1];
        fixture[8192] = TOKEN;
        fixture[8192 + tail] = TOKEN;
        assert_eq!(
            message_checkpoint_boundary(
                &fixture,
                0,
                8192 + tail,
                TOKEN,
                MESSAGE_MIN_PREFIX,
                MESSAGE_MAX_TAIL
            ),
            (tail <= 1024).then_some(8192),
            "tail {tail}"
        );
    }
    assert_eq!(
        message_checkpoint_boundary(&[], 0, 0, TOKEN, MESSAGE_MIN_PREFIX, MESSAGE_MAX_TAIL),
        None
    );
    assert_eq!(
        message_checkpoint_boundary(
            &ids,
            0,
            33_000,
            u32::MAX,
            MESSAGE_MIN_PREFIX,
            MESSAGE_MAX_TAIL
        ),
        None,
        "no turn token"
    );
    assert_eq!(
        message_checkpoint_boundary(&ids, 0, 33_000, TOKEN, MESSAGE_MIN_PREFIX, 0),
        None,
        "max_tail 0"
    );
    assert_eq!(
        message_checkpoint_boundary(&ids, 0, 33_000, TOKEN, usize::MAX, MESSAGE_MAX_TAIL),
        None,
        "an impossible min_prefix (upstream: min_prefix < 0)"
    );
}

// covers S10-R011
#[test]
fn the_schedule_places_root_periodic_tail_message_and_pin_checkpoints() {
    let mut ids = vec![7u32; 100];
    ids[30] = TURN;
    ids[70] = TURN;
    // root: the first turn marker at or past `root`; periodic from the resume point; pin at the request's prefix
    let s = Schedule {
        every: 40,
        root: 25,
        ..Schedule::default()
    };
    let cuts = s.cuts(&ids, 0, Some(TURN), Some(70), 32, Some(50));
    assert_eq!(
        cuts,
        vec![
            (30, Role::ROOT),
            (40, Role::PLAIN),
            (50, Role::PINNED),
            (70, Role::PLAIN),
            (80, Role::PLAIN),
        ]
    );
    // a first marker before `root` is not a root; and a resumed request takes no root at all
    let s = Schedule {
        every: 0,
        root: 40,
        ..Schedule::default()
    };
    assert_eq!(
        s.cuts(&ids, 0, Some(TURN), Some(70), 32, None),
        vec![(70, Role::PLAIN)]
    );
    let s = Schedule {
        every: 0,
        root: 25,
        ..Schedule::default()
    };
    assert_eq!(
        s.cuts(&ids, 40, Some(TURN), Some(70), 32, None),
        vec![(70, Role::PLAIN)],
        "a request that resumed past the system prompt takes no root"
    );
    // periodic points count from where the request resumed
    let s = Schedule {
        every: 25,
        root: 0,
        ..Schedule::default()
    };
    assert_eq!(
        s.cuts(&ids, 40, Some(TURN), Some(70), 32, None),
        vec![(65, Role::PLAIN), (70, Role::PLAIN), (90, Role::PLAIN)]
    );
    // the tail: the prompt's last full prefill chunk, and a periodic point there keeps its plain role
    let s = Schedule {
        every: 0,
        root: 0,
        tail: true,
        ..Schedule::default()
    };
    let tail = s.cuts(&ids, 0, None, None, 0, None);
    assert!(
        tail.is_empty(),
        "the tail needs a chunk size and periodic checkpoints"
    );
    let s = Schedule {
        every: 40,
        root: 0,
        tail: true,
        ..Schedule::default()
    };
    assert_eq!(
        s.cuts(&ids, 0, None, None, 32, None),
        vec![(40, Role::PLAIN), (80, Role::PLAIN), (96, Role::TAIL)]
    );
    let mut ids96 = vec![7u32; 96];
    ids96[30] = TURN;
    assert_eq!(
        s.cuts(&ids96, 0, None, None, 32, None),
        vec![(40, Role::PLAIN), (80, Role::PLAIN)],
        "the tail at the prompt's own end is not a checkpoint"
    );
    // a pin at the turn boundary wins the merge; a pin at or past the last token is ignored
    let s = Schedule {
        every: 0,
        root: 0,
        ..Schedule::default()
    };
    assert_eq!(
        s.cuts(&ids, 0, Some(TURN), Some(70), 32, Some(70)),
        vec![(70, Role::PINNED)]
    );
    assert_eq!(
        s.cuts(&ids, 0, Some(TURN), Some(70), 32, Some(99)),
        vec![(70, Role::PLAIN)]
    );
    // the message boundary: the turn before a short final message (with the test's smaller thresholds)
    let s = Schedule {
        every: 0,
        root: 0,
        message_boundary: true,
        message_min_prefix: 8,
        message_max_tail: 4,
        ..Schedule::default()
    };
    let with_boundary = Schedule {
        message_max_tail: 50,
        ..s
    };
    assert_eq!(
        with_boundary.cuts(&ids, 0, Some(TURN), Some(70), 32, None),
        vec![(30, Role::PLAIN), (70, Role::PLAIN)]
    );
    assert_eq!(
        s.cuts(&ids, 0, Some(TURN), Some(70), 32, None),
        vec![(70, Role::PLAIN)],
        "a 40-token tail is longer than max_tail: no message checkpoint"
    );
}

// covers S10-R011
#[test]
fn absurd_schedule_positions_do_not_overflow() {
    let ids = vec![7u32; 16];
    // a resume point near the address-space end must not wrap `start + every`, and the tail must not underflow
    let s = Schedule {
        every: 8,
        root: 0,
        tail: true,
        ..Schedule::default()
    };
    assert!(s.cuts(&ids, usize::MAX - 1, None, None, 4, None).is_empty());
    // a pin at the last possible index must not wrap `p + 1`
    let s = Schedule {
        every: 0,
        root: 0,
        ..Schedule::default()
    };
    assert!(s.cuts(&ids, 0, None, None, 0, Some(usize::MAX)).is_empty());
    assert!(s.cuts(&ids, 0, None, None, 0, Some(15)).is_empty());
    assert_eq!(
        s.cuts(&ids, 0, None, None, 0, Some(14)),
        vec![(14, Role::PINNED)]
    );
}

// covers S10-R011
#[test]
fn the_default_schedule_is_the_upstream_engines() {
    let d = Schedule::default();
    assert_eq!((d.every, d.root), (16_384, 2_048));
    assert!(!d.tail && !d.message_boundary);
    assert_eq!(
        (d.message_min_prefix, d.message_max_tail),
        (MESSAGE_MIN_PREFIX, MESSAGE_MAX_TAIL)
    );
}

// covers S10-R010
#[test]
fn the_root_checkpoint_survives_the_snapshot_rotation() {
    let path = fixture("root");
    // the system prompt runs to the first turn marker at 8; the second turn marker starts the last message. The ids
    // never equal TURN (5) or the other special (6), so the only markers are the ones the test places
    let mut p1 = vec![10u32, 11, 12, 13, 14, 15, 16, 17];
    p1.extend([TURN, 20, 21, TURN, 22, 23]);
    let warm = |schedule: Schedule| {
        let e = engine_at(&path, 3, schedule);
        run(&e, p1.clone());
        // unrelated conversations push the cache over its cap; the root must be the survivor
        run(&e, vec![30, 31, 32]);
        run(&e, vec![40, 41, 42, 43]);
        run(&e, p1[..9].to_vec()).1.cached_tokens
    };
    let with_root = warm(Schedule {
        every: 0,
        root: 4,
        ..Schedule::default()
    });
    let without_root = warm(Schedule {
        every: 0,
        root: 0,
        ..Schedule::default()
    });
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        with_root, 8,
        "the root checkpoint is what the follow-up reuses"
    );
    assert_eq!(
        without_root, 0,
        "without the root role the rotation takes it first, as plain LRU does"
    );
}

// covers S10-R011, S23-R014
/// A reuse that mounts a schedule checkpoint is reported as such (`StepStats::reused_checkpoint`); an identical repeat
/// that mounts the prompt's own end is the prefix kind (`Some(0)`).
#[test]
fn a_checkpoint_hit_is_reported_apart_from_a_prompt_end_hit() {
    let path = fixture("ckind");
    let mut p1 = vec![10u32, 11, 12, 13, 14, 15, 16, 17];
    p1.extend([TURN, 20, 21, TURN, 22, 23]);
    let mut p2 = p1[..8].to_vec(); // the checkpoint before the final message, then an edited final message
    p2.extend([TURN, 30, 31, TURN, 22, 23]);
    let e = engine_at(
        &path,
        6,
        Schedule {
            every: 0,
            root: 0,
            message_boundary: true,
            message_min_prefix: 8,
            message_max_tail: 4,
            ..Schedule::default()
        },
    );
    run(&e, p1.clone());
    let (_, edited) = run(&e, p2.clone());
    let (_, repeat) = run(&e, p1.clone());
    std::fs::remove_file(&path).unwrap();
    assert_eq!(edited.cached_tokens, 8);
    assert_eq!(
        edited.steps.reused_checkpoint,
        Some(8),
        "the reuse came from the checkpoint"
    );
    assert_eq!(
        repeat.cached_tokens,
        p1.len(),
        "the identical prompt mounts its own end"
    );
    assert_eq!(
        repeat.steps.reused_checkpoint,
        Some(0),
        "a prompt-end snapshot is the prefix kind, reported as zero checkpoint tokens"
    );
}

// covers S10-R011
#[test]
fn the_message_boundary_checkpoint_serves_an_edited_last_message() {
    let path = fixture("message");
    let mut p1 = vec![10u32, 11, 12, 13, 14, 15, 16, 17];
    p1.extend([TURN, 20, 21, TURN, 22, 23]);
    let mut p2 = p1[..8].to_vec(); // the same system prompt and turn marker, an edited (short) final message
    p2.extend([TURN, 30, 31, TURN, 22, 23]);
    let warm = |boundary: bool| {
        let e = engine_at(
            &path,
            6,
            Schedule {
                every: 0,
                root: 0,
                message_boundary: boundary,
                message_min_prefix: 8,
                message_max_tail: 4,
                ..Schedule::default()
            },
        );
        run(&e, p1.clone());
        run(&e, p2.clone())
    };
    let (tokens, stats) = warm(true);
    let (cold_tokens, cold_stats) = {
        let e = engine_at(&path, 6, Schedule::default());
        run(&e, p2.clone())
    };
    let (_, none) = warm(false);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        stats.cached_tokens, 8,
        "the checkpoint before the short final message is reused"
    );
    assert_eq!(cold_stats.cached_tokens, 0);
    assert_eq!(
        tokens, cold_tokens,
        "reuse changes only latency (S10-R001): the same tokens as a cold run"
    );
    assert_eq!(none.cached_tokens, 0, "the message checkpoint is opt-in");
}

// covers S10-R011
#[test]
fn prefix_specs_parse_the_upstream_way_and_malformed_ones_are_refused() {
    use strata_server::prompt_cache::{PrefixSpec, lcp, parse_prefix_spec};
    assert_eq!(
        parse_prefix_spec(&json!({"tokens": 1234})),
        Ok(PrefixSpec::Tokens(1234))
    );
    assert_eq!(
        parse_prefix_spec(&json!({"messages": 2})),
        Ok(PrefixSpec::Messages(2))
    );
    assert_eq!(
        parse_prefix_spec(&json!({"message": 0, "chars": 160})),
        Ok(PrefixSpec::MessageChars {
            message: 0,
            chars: 160
        })
    );
    assert_eq!(
        parse_prefix_spec(&json!({"message": 7, "chars": 1})),
        Ok(PrefixSpec::MessageChars {
            message: 7,
            chars: 1
        })
    );
    // the upstream test's malformed list, one by one (the server answers each as a 400)
    for bad in [
        json!({}),
        json!([]),
        json!("pin"),
        json!({"messages": 0}),
        json!({"messages": "2"}),
        json!({"messages": true}),
        json!({"tokens": 1.5}),
        json!({"tokens": 0}),
        json!({"tokens": true}),
        json!({"x": 1}),
        json!({"messages": 1, "tokens": 2}),
        json!({"message": 1}),
        json!({"chars": 3}),
        json!({"message": -1, "chars": 3}),
    ] {
        let e = parse_prefix_spec(&bad).unwrap_err();
        assert!(e.starts_with("strata_prefix"), "{bad}: {e}");
    }
    assert_eq!(lcp(&[1, 2, 3, 4], &[1, 2, 9]), 2);
    assert_eq!(lcp(&[1, 2], &[1, 2]), 2);
    assert_eq!(lcp(&[], &[1]), 0);
    assert_eq!(lcp(&[1], &[]), 0);
}

// covers S10-R005
#[test]
fn the_snapshot_byte_budget_bounds_the_parked_conversations() {
    // the parked conversations of other chats live in the same snapshot cache (S10): the byte budget decides how many
    // fit, and a budget too small for one state parks nothing (the request is served as a cold one)
    let path = fixture("budget");
    let mut p1 = vec![10u32, 11, 12, 13, 14, 15, 16, 17];
    p1.extend([TURN, 20, 21, TURN, 22, 23]);
    let warm = |bytes: usize| {
        let e = engine_at_budget(&path, bytes);
        run(&e, p1.clone());
        run(&e, p1.clone()).1.cached_tokens
    };
    let big = warm(1 << 30);
    let tiny = warm(8);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(big, 14, "a budget that fits the state parks it");
    assert_eq!(tiny, 0, "a budget smaller than one state parks nothing");
}

/// [`engine_at`] with the byte budget given.
fn engine_at_budget(path: &Path, bytes: usize) -> CpuEngine {
    let e = CpuEngine::open_lazy(path, "m", 4096)
        .unwrap()
        .with_prefill(8)
        .with_prompt_cache(
            6,
            bytes,
            Schedule {
                every: 0,
                root: 0,
                ..Schedule::default()
            },
        );
    assert_eq!(e.turn_marker(), Some(TURN), "the template's turn marker");
    e
}
