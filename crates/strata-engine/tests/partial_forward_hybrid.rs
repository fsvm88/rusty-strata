//! The partial forward pieces of `qwen4exp` (`embed`, `forward_layers`, `head`, `advance`) and `qwen35moe` (`embed`,
//! `forward_layers`, `head`, `advance`) on the synthetic fixtures (spec S19-R087 step G6a). Running the pieces with a
//! split at `K`, layers `0..K` then `K..N`, must give the logits of `forward`, bit for bit, and the stream (or vector)
//! after the layers must equal the one an unsplit run of the pieces gives, for every `K` and over a whole stream. The
//! qwen4exp fixtures cover no per-layer embedding, one on layer 1 (applied by `forward_layers`) and one on layer 0
//! (applied by `embed`).
// covers S19-R087
#![allow(missing_docs)]
use strata_testkit as common;

use common::N_VOCAB;
use strata_engine::model::{ModelError, Qwen35Moe, SeqState};
use strata_engine::model4::{Qwen4Exp, SeqState4};
use strata_gguf::{GgufSet, Value};

/// Every synthetic fixture has `block_count = 4`.
const N_LAYER: usize = 4;
/// Eight tokens (the stream of the G6a check), all below `N_VOCAB`.
const STREAM: [u32; 8] = [5, 17, 3, 90, 41, 41, 8, 63];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Writes `bytes` to a temp file, opens it and runs `f` on it; the file is removed afterwards.
fn with_bytes<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "strata-partial-hybrid-{tag}-{}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

/// Runs `split(t)` as the layer split of token `t` through the pieces of `qwen4exp`, and compares every token with
/// `forward` (logits) and with an unsplit run of the pieces (the stream after the layers).
fn check_qwen4(m: &Qwen4Exp<'_>, split: impl Fn(usize) -> usize) {
    let mut whole: SeqState4 = m.new_state();
    let mut unsplit: SeqState4 = m.new_state();
    let mut parts: SeqState4 = m.new_state();
    for (t, &tok) in STREAM.iter().enumerate() {
        let want = m.forward(&mut whole, tok, None).unwrap();

        let mut s = m.embed(&mut unsplit, tok, None).unwrap();
        m.forward_layers(&mut unsplit, &mut s, 0..N_LAYER, tok, None)
            .unwrap();
        let want_stream = s.clone();
        m.head(&s, None).unwrap();
        m.advance(&mut unsplit, tok);

        let k = split(t);
        assert!(k <= N_LAYER, "split {k} outside 0..={N_LAYER}");
        let pos = parts.pos;
        let mut h = m.embed(&mut parts, tok, None).unwrap();
        m.forward_layers(&mut parts, &mut h, 0..k, tok, None)
            .unwrap();
        m.forward_layers(&mut parts, &mut h, k..N_LAYER, tok, None)
            .unwrap();
        // forward_layers does not advance the position
        assert_eq!(parts.pos, pos, "token {t}: forward_layers moved pos");
        assert_eq!(
            bits(&h),
            bits(&want_stream),
            "token {t} (split {k}): stream after the layers differs from the unsplit pieces"
        );
        let got = m.head(&h, None).unwrap();
        m.advance(&mut parts, tok);
        assert_eq!(
            bits(&got),
            bits(&want),
            "token {t} (split {k}): logits differ from forward"
        );
    }
    assert_eq!(parts.pos, whole.pos);
    assert_eq!(unsplit.pos, whole.pos);
}

/// As [`check_qwen4`] for `qwen35moe`, whose pieces carry a vector instead of a stream.
fn check_qwen35(m: &Qwen35Moe<'_>, split: impl Fn(usize) -> usize) {
    let mut whole: SeqState = m.new_state();
    let mut unsplit: SeqState = m.new_state();
    let mut parts: SeqState = m.new_state();
    for (t, &tok) in STREAM.iter().enumerate() {
        let want = m.forward(&mut whole, tok, None).unwrap();

        let mut x = m.embed(tok, None).unwrap();
        m.forward_layers(&mut unsplit, &mut x, 0..N_LAYER, None)
            .unwrap();
        let want_vec = x.clone();
        m.head(&x, None).unwrap();
        m.advance(&mut unsplit);

        let k = split(t);
        assert!(k <= N_LAYER, "split {k} outside 0..={N_LAYER}");
        let pos = parts.pos;
        let mut x = m.embed(tok, None).unwrap();
        m.forward_layers(&mut parts, &mut x, 0..k, None).unwrap();
        m.forward_layers(&mut parts, &mut x, k..N_LAYER, None)
            .unwrap();
        assert_eq!(parts.pos, pos, "token {t}: forward_layers moved pos");
        assert_eq!(
            bits(&x),
            bits(&want_vec),
            "token {t} (split {k}): vector after the layers differs from the unsplit pieces"
        );
        let got = m.head(&x, None).unwrap();
        m.advance(&mut parts);
        assert_eq!(
            bits(&got),
            bits(&want),
            "token {t} (split {k}): logits differ from forward"
        );
    }
    assert_eq!(parts.pos, whole.pos);
    assert_eq!(unsplit.pos, whole.pos);
}

/// Every `K` in `0..=N` at every token, and two schedules that change `K` from token to token.
fn qwen4_all_splits(m: &Qwen4Exp<'_>) {
    for k in 0..=N_LAYER {
        check_qwen4(m, |_| k);
    }
    check_qwen4(m, |t| t % (N_LAYER + 1));
    check_qwen4(m, |t| (t * 3) % (N_LAYER + 1));
}

fn qwen35_all_splits(m: &Qwen35Moe<'_>) {
    for k in 0..=N_LAYER {
        check_qwen35(m, |_| k);
    }
    check_qwen35(m, |t| t % (N_LAYER + 1));
    check_qwen35(m, |t| (t * 3) % (N_LAYER + 1));
}

/// `embed` refuses a bad token before anything changes, and `forward_layers` with an empty range returns its input.
fn check_qwen4_edges(m: &Qwen4Exp<'_>) {
    let mut st = m.new_state();
    let bad = m.embed(&mut st, N_VOCAB as u32, None).unwrap_err();
    assert!(matches!(bad, ModelError::BadToken(_)), "got {bad:?}");
    assert_eq!(st.pos, 0);
    let mut h = m.embed(&mut st, STREAM[0], None).unwrap();
    let before = h.clone();
    m.forward_layers(&mut st, &mut h, 0..0, STREAM[0], None)
        .unwrap();
    assert_eq!(bits(&h), bits(&before));
    assert_eq!(st.pos, 0);
}

fn check_qwen35_edges(m: &Qwen35Moe<'_>) {
    let mut st = m.new_state();
    let bad = m.embed(N_VOCAB as u32, None).unwrap_err();
    assert!(matches!(bad, ModelError::BadToken(_)), "got {bad:?}");
    let mut x = m.embed(STREAM[0], None).unwrap();
    let before = x.clone();
    m.forward_layers(&mut st, &mut x, 0..0, None).unwrap();
    assert_eq!(bits(&x), bits(&before));
    assert_eq!(st.pos, 0);
}

#[test]
fn qwen4exp_split_equals_forward_no_ple() {
    let bytes = common::tiny_qwen4_bytes(21);
    with_bytes("q4", &bytes, |set| {
        let m = Qwen4Exp::load(set).unwrap();
        qwen4_all_splits(&m);
        check_qwen4_edges(&m);
    });
}

#[test]
fn qwen4exp_split_equals_forward_ple_on_layer_1() {
    let bytes = common::tiny_qwen4_ple_bytes(22);
    with_bytes("q4p1", &bytes, |set| {
        qwen4_all_splits(&Qwen4Exp::load(set).unwrap());
    });
}

/// Layer 0's per-layer embedding is applied by `embed`, not by `forward_layers`: a split at `K = 0` must still match.
#[test]
fn qwen4exp_split_equals_forward_ple_on_layer_0() {
    // `tiny_qwen4_ple_with` puts its default `ple.layers` ahead of an override, and the tensors follow the first
    // entry, so the PLE keys are spelled out here with layer 0.
    let u = |v: &[u64]| Value::Array(v.iter().map(|x| Value::U64(*x)).collect());
    let ple = [
        ("ple.layers", Value::Array(vec![Value::U32(0)])),
        ("ple.ngram_size", Value::U32(3)),
        ("ple.heads_per_ngram", Value::U32(2)),
        ("ple.conv_kernel", Value::U32(3)),
        ("ple.eos_token_id", Value::U32(2)),
        ("embedding_length_per_layer_input", Value::U32(16)),
        (
            "ple.layer_multipliers",
            u(&[1_000_003, 998_244_353, 19_260_817]),
        ),
        ("ple.head_offsets", u(&[0, 100, 200, 300])),
        ("ple.head_vocab_sizes", u(&[97, 89, 83, 79])),
    ];
    let bytes = common::tiny_qwen4_with(23, &ple);
    with_bytes("q4p0", &bytes, |set| {
        let m = Qwen4Exp::load(set).unwrap();
        qwen4_all_splits(&m);
        check_qwen4_edges(&m);
    });
}

#[test]
fn qwen35moe_split_equals_forward_f32() {
    let bytes = common::tiny_model_bytes(24, false);
    with_bytes("q35", &bytes, |set| {
        let m = Qwen35Moe::load(set).unwrap();
        qwen35_all_splits(&m);
        check_qwen35_edges(&m);
    });
}

#[test]
fn qwen35moe_split_equals_forward_q8() {
    let bytes = common::tiny_model_bytes(25, true);
    with_bytes("q35q", &bytes, |set| {
        qwen35_all_splits(&Qwen35Moe::load(set).unwrap());
    });
}

#[test]
#[should_panic(expected = "outside 0..4")]
fn qwen4exp_layer_range_past_the_last_layer_panics() {
    let bytes = common::tiny_qwen4_bytes(26);
    with_bytes("q4pan", &bytes, |set| {
        let m = Qwen4Exp::load(set).unwrap();
        let mut st = m.new_state();
        let mut h = m.embed(&mut st, STREAM[0], None).unwrap();
        let _ = m.forward_layers(&mut st, &mut h, 0..N_LAYER + 1, STREAM[0], None);
    });
}
