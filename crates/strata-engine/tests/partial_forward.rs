//! The partial forward pieces of `qwen3moe`, `qwen2moe` and `mixtral` (spec S19-R061): `embed`, `forward_layers` and
//! `head` on the synthetic fixtures. Running layers `0..K`, then `K..N`, then the head must give the same logits, bit
//! for bit, as `forward`, for every split `K` and over a whole stream, so the KV caches of both halves stay consistent.
// covers S19-R061
#![allow(missing_docs)]
use strata_testkit as common;

use std::ops::Range;

use common::{MixtralOpts, N_VOCAB, Qwen2Opts, Qwen3Opts};
use strata_engine::attention::KvFormat;
use strata_engine::mixtral::Mixtral;
use strata_engine::model::{ModelError, SeqState};
use strata_engine::qwen2moe::Qwen2Moe;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::GgufSet;

/// Every synthetic fixture has `block_count = 3` (see `tests/common/mod.rs`).
const N_LAYER: usize = 3;
/// Twelve tokens, as in the S19-R061 check; all below `N_VOCAB`.
const STREAM: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 30, 7, 60];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Writes `bytes` to a temp file, opens it and runs `f` on it; the file is removed afterwards.
fn with_bytes<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "strata-partial-{tag}-{}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

/// The pieces under test, with the same names as the families' methods.
trait Split {
    fn new_state(&self) -> SeqState;
    fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError>;
    fn layers(
        &self,
        st: &mut SeqState,
        hidden: Vec<f32>,
        layers: Range<usize>,
        pos: u32,
    ) -> Result<Vec<f32>, ModelError>;
    fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError>;
    fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError>;
}

macro_rules! split_impl {
    ($ty:ty) => {
        impl Split for $ty {
            fn new_state(&self) -> SeqState {
                self.new_state_with(KvFormat::F32)
            }
            fn embed(&self, token: u32) -> Result<Vec<f32>, ModelError> {
                <$ty>::embed(self, token)
            }
            fn layers(
                &self,
                st: &mut SeqState,
                hidden: Vec<f32>,
                layers: Range<usize>,
                pos: u32,
            ) -> Result<Vec<f32>, ModelError> {
                <$ty>::forward_layers(self, st, hidden, layers, pos)
            }
            fn head(&self, hidden: &[f32]) -> Result<Vec<f32>, ModelError> {
                <$ty>::head(self, hidden)
            }
            fn forward(&self, st: &mut SeqState, token: u32) -> Result<Vec<f32>, ModelError> {
                <$ty>::forward(self, st, token)
            }
        }
    };
}

split_impl!(Qwen3Moe<'_>);
split_impl!(Qwen2Moe<'_>);
split_impl!(Mixtral<'_>);

/// Runs the stream through `forward` (the reference) and through the pieces, where token `t` is split after layer
/// `split(t)`. Every logit vector must match bit for bit, and the split state's position must count the tokens.
fn check_stream(m: &impl Split, split: impl Fn(usize) -> usize) {
    let mut whole = m.new_state();
    let mut parts = m.new_state();
    for (t, &tok) in STREAM.iter().enumerate() {
        let want = m.forward(&mut whole, tok).unwrap();
        let k = split(t);
        assert!(k <= N_LAYER, "split {k} outside 0..={N_LAYER}");
        let pos = parts.pos;
        let h = m.embed(tok).unwrap();
        let h = m.layers(&mut parts, h, 0..k, pos).unwrap();
        let h = m.layers(&mut parts, h, k..N_LAYER, pos).unwrap();
        let got = m.head(&h).unwrap();
        // forward_layers does not advance the position: the caller does, once per token
        parts.pos += 1;
        assert_eq!(
            bits(&got),
            bits(&want),
            "token {t} (split {k}): logits differ from forward"
        );
    }
    assert_eq!(parts.pos, whole.pos);
}

/// Every split `K` in `0..=N` at every token (K = 0 is the whole model in the tail, K = N the whole model in the head
/// part), and a schedule that changes `K` from token to token.
fn check_family(m: &impl Split) {
    for k in 0..=N_LAYER {
        check_stream(m, |_| k);
    }
    check_stream(m, |t| t % (N_LAYER + 1));
    check_stream(m, |t| (t * 2) % (N_LAYER + 1));
}

/// Edge cases: an empty range returns its input unchanged, a bad token is refused before anything is consumed, and
/// the state is unchanged by both.
fn check_edges(m: &impl Split) {
    let mut st = m.new_state();
    let h = m.embed(STREAM[0]).unwrap();
    let same = m.layers(&mut st, h.clone(), 0..0, 0).unwrap();
    assert_eq!(bits(&same), bits(&h));
    assert_eq!(st.pos, 0);
    let bad = m.embed(N_VOCAB as u32).unwrap_err();
    assert!(matches!(bad, ModelError::BadToken(_)), "got {bad:?}");
    assert!(matches!(
        m.forward(&mut st, N_VOCAB as u32),
        Err(ModelError::BadToken(_))
    ));
    assert_eq!(st.pos, 0);
}

#[test]
fn qwen3moe_split_equals_forward_f32() {
    let bytes = common::tiny_qwen3moe_opts(5, &Qwen3Opts::default());
    with_bytes("q3", &bytes, |set| {
        let m = Qwen3Moe::load(set).unwrap();
        check_family(&m);
        check_edges(&m);
    });
}

#[test]
fn qwen3moe_split_equals_forward_q8() {
    let o = Qwen3Opts {
        quantised: true,
        ..Qwen3Opts::default()
    };
    let bytes = common::tiny_qwen3moe_opts(6, &o);
    with_bytes("q3q", &bytes, |set| {
        check_family(&Qwen3Moe::load(set).unwrap());
    });
}

#[test]
fn qwen2moe_split_equals_forward_f32() {
    let bytes = common::tiny_qwen2moe_opts(7, &Qwen2Opts::default());
    with_bytes("q2", &bytes, |set| {
        let m = Qwen2Moe::load(set).unwrap();
        check_family(&m);
        check_edges(&m);
    });
}

#[test]
fn qwen2moe_split_equals_forward_q8() {
    let o = Qwen2Opts {
        quantised: true,
        ..Qwen2Opts::default()
    };
    let bytes = common::tiny_qwen2moe_opts(8, &o);
    with_bytes("q2q", &bytes, |set| {
        check_family(&Qwen2Moe::load(set).unwrap());
    });
}

#[test]
fn mixtral_split_equals_forward_f32() {
    let bytes = common::tiny_mixtral_opts(9, &MixtralOpts::default());
    with_bytes("mx", &bytes, |set| {
        let m = Mixtral::load(set).unwrap();
        check_family(&m);
        check_edges(&m);
    });
}

#[test]
fn mixtral_split_equals_forward_q8() {
    let o = MixtralOpts {
        quantised: true,
        ..MixtralOpts::default()
    };
    let bytes = common::tiny_mixtral_opts(10, &o);
    with_bytes("mxq", &bytes, |set| {
        check_family(&Mixtral::load(set).unwrap());
    });
}

#[test]
#[should_panic(expected = "outside 0..3")]
fn layer_range_past_the_last_layer_panics() {
    let bytes = common::tiny_qwen3moe_opts(11, &Qwen3Opts::default());
    with_bytes("pan", &bytes, |set| {
        let m = Qwen3Moe::load(set).unwrap();
        let mut st = m.new_state();
        let h = m.embed(STREAM[0]).unwrap();
        let _ = m.forward_layers(&mut st, h, 0..N_LAYER + 1, 0);
    });
}
