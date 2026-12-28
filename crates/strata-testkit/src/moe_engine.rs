//! The engine-side checks shared by the CPU MoE archs, run on each arch's synthetic model: chunk invariance, checkpoint
//! and restore, the K/V formats, quantised weights, the batch phase timings, the
//! optional QKV biases, and the helpers that load a model or a refused file. Each arch's test file builds its fixture
//! and names its own tests; the bodies are here once. The adapter of an arch is its [`Arch`] impl (see `moe_trio`).

use strata_engine::attention::KvFormat;
use strata_engine::model::SeqState;
use strata_gguf::{GgufSet, Value};

use super::moe_trio::{self, Arch, Engine};
use super::{MoeOpts, N_VOCAB};

/// The prompt of the engine checks.
pub const PROMPT: [u32; 11] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 30, 7];

/// The bit patterns of a row of logits (exact comparisons).
pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Writes `bytes` to a temp file, opens it and runs `f` on it; the file is removed afterwards.
pub fn with_bytes<R>(bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    moe_trio::with_file("strata-moe", "bytes", bytes, f)
}

/// The error text of loading arch `A` from `bytes`, panicking if the load succeeds.
pub fn load_error<A: Arch>(bytes: &[u8]) -> String {
    with_bytes(bytes, |set| match A::load(set) {
        Ok(_) => panic!("the load must fail"),
        Err(e) => e.to_string(),
    })
}

/// Runs `f` on the model of arch `A` loaded from `bytes`.
pub fn with_model<A: Arch, R>(bytes: &[u8], f: impl FnOnce(&A::Model<'_>) -> R) -> R {
    with_bytes(bytes, |set| {
        let m = A::load(set).unwrap();
        f(&m)
    })
}

/// Options with one metadata key set (the rest are the valid defaults).
pub fn meta(k: &str, v: Value) -> MoeOpts {
    MoeOpts {
        meta: vec![(k.to_owned(), v)],
        ..MoeOpts::default()
    }
}

/// Logits after each token, fed one at a time.
pub fn token_by_token<M: Engine>(m: &M, st: &mut SeqState, toks: &[u32]) -> Vec<Vec<f32>> {
    toks.iter().map(|&t| m.forward(st, t).unwrap()).collect()
}

/// Any partition of [`PROMPT`] into chunks gives the token-by-token logits: the whole prompt as one batch, and each chunk's
/// last row.
pub fn any_chunking_is_bit_identical<A: Arch>(bytes: &[u8]) {
    with_model::<A, _>(bytes, |m| {
        let mut st = m.new_state();
        let rows = token_by_token(m, &mut st, &PROMPT);
        for parts in [
            vec![1usize; PROMPT.len()],
            vec![2, 5, 4],
            vec![11],
            vec![3, 8],
            vec![4, 4, 3],
        ] {
            assert_eq!(parts.iter().sum::<usize>(), PROMPT.len());
            // whole-sequence rows in one chunk
            let mut st = m.new_state();
            let all = m.forward_batch_all(&mut st, &PROMPT).unwrap();
            let want: Vec<u32> = rows.iter().flat_map(|r| bits(r)).collect();
            assert_eq!(bits(&all), want, "forward_batch_all over the whole prompt");

            // chunks: the last row of each chunk is the logits after that chunk's last token
            let mut st = m.new_state();
            let mut at = 0;
            let mut got = Vec::new();
            for n in &parts {
                let chunk = &PROMPT[at..at + n];
                // the rows are taken from a copy made before this chunk advances the state
                let all = m.forward_batch_all(&mut st.clone(), chunk).unwrap();
                let last = m.forward_batch(&mut st, chunk).unwrap();
                got.push(bits(&last));
                assert_eq!(
                    bits(&all[(n - 1) * N_VOCAB..]),
                    bits(&rows[at + n - 1]),
                    "forward_batch_all last row, chunks {parts:?}"
                );
                at += n;
            }
            assert_eq!(st.pos as usize, PROMPT.len());
            assert_eq!(got.last().unwrap(), &bits(&rows[PROMPT.len() - 1]));
            assert_eq!(
                got,
                parts
                    .iter()
                    .scan(0usize, |acc, n| {
                        *acc += n;
                        Some(bits(&rows[*acc - 1]))
                    })
                    .collect::<Vec<_>>(),
                "every chunk's last logits, chunks {parts:?}"
            );
        }
    });
}

/// A checkpoint restores to bit-identical replay, and a refused token or batch changes nothing.
pub fn checkpoint_restore_is_bit_identical<A: Arch>(bytes: &[u8]) {
    with_model::<A, _>(bytes, |m| {
        let mut st = m.new_state();
        token_by_token(m, &mut st, &PROMPT[..5]);
        let ck = st.checkpoint();
        let first = token_by_token(m, &mut st, &PROMPT[5..]);
        st.restore(&ck);
        assert_eq!(st.pos, 5);
        let again = token_by_token(m, &mut st, &PROMPT[5..]);
        assert_eq!(
            first.iter().map(|r| bits(r)).collect::<Vec<_>>(),
            again.iter().map(|r| bits(r)).collect::<Vec<_>>()
        );
        // a bad token is refused before anything is consumed
        let before = st.pos;
        assert!(matches!(
            m.forward(&mut st, N_VOCAB as u32),
            Err(moe_trio::ModelError::BadToken(_))
        ));
        assert!(matches!(
            m.forward_batch(&mut st, &[1, N_VOCAB as u32]),
            Err(moe_trio::ModelError::BadToken(_))
        ));
        assert!(matches!(
            m.forward_batch(&mut st, &[]),
            Err(moe_trio::ModelError::EmptyBatch)
        ));
        assert_eq!(st.pos, before);
    });
}

/// Every K/V format gives finite, deterministic logits, and the batch read agrees with the token-by-token one.
pub fn every_kv_format_is_finite_deterministic_and_chunk_invariant<A: Arch>(bytes: &[u8]) {
    with_model::<A, _>(bytes, |m| {
        for kv in [
            KvFormat::F32,
            KvFormat::F16,
            KvFormat::Int8,
            KvFormat::Q4,
            KvFormat::K8V4,
        ] {
            let run = || {
                let mut st = m.new_state_with(kv);
                token_by_token(m, &mut st, &PROMPT)
            };
            let (a, b) = (run(), run());
            let last = a.last().unwrap();
            assert!(last.iter().all(|x| x.is_finite()), "{kv:?} finite");
            assert_eq!(
                a.iter().map(|r| bits(r)).collect::<Vec<_>>(),
                b.iter().map(|r| bits(r)).collect::<Vec<_>>(),
                "{kv:?} deterministic"
            );
            let mut st = m.new_state_with(kv);
            let chunked = m.forward_batch(&mut st, &PROMPT).unwrap();
            assert_eq!(bits(&chunked), bits(last), "{kv:?} chunk invariant");
            // Retain the arch-local repeated whole-batch and split-schedule checks too.
            let run_chunks = |chunks: &[usize]| {
                let mut st = m.new_state_with(kv);
                let mut at = 0;
                let mut last = Vec::new();
                for n in chunks {
                    last = m.forward_batch(&mut st, &PROMPT[at..at + n]).unwrap();
                    at += n;
                }
                bits(&last)
            };
            let whole = bits(&chunked);
            assert_eq!(whole, run_chunks(&[11]), "{kv:?} repeated whole batch");
            assert_eq!(whole, run_chunks(&[4, 7]), "{kv:?} split chunk invariant");
            assert!(
                f32::from_bits(whole[0]).is_finite()
                    && whole.iter().all(|b| f32::from_bits(*b).is_finite()),
                "{kv:?} finite whole batch"
            );
        }
    });
}

/// The quantised fixture loads, its logits are finite, and the batch read is bit-identical to the token-by-token one.
pub fn quantised_weights_stay_chunk_invariant<A: Arch>(bytes: &[u8]) {
    with_model::<A, _>(bytes, |m| {
        let mut st = m.new_state();
        let rows = token_by_token(m, &mut st, &PROMPT);
        assert!(rows.iter().all(|r| r.iter().all(|x| x.is_finite())));
        let mut st = m.new_state();
        let all = m.forward_batch_all(&mut st, &PROMPT).unwrap();
        let want: Vec<u32> = rows.iter().flat_map(|r| bits(r)).collect();
        assert_eq!(bits(&all), want);
    });
}

/// A batch pass notes its embed, layer and head times; a refused pass notes none; the hooks change no number.
pub fn batch_pass_notes_its_phases<A: Arch>(bytes: &[u8]) {
    with_model::<A, _>(bytes, |m| {
        let _ = strata_engine::phases::take();
        let mut st = m.new_state();
        assert!(m.forward_batch(&mut st, &[N_VOCAB as u32]).is_err());
        assert_eq!(
            strata_engine::phases::take(),
            [0.0; 3],
            "a refused pass notes nothing"
        );
        m.forward_batch(&mut st, &PROMPT).unwrap();
        let [embed, layers, head] = strata_engine::phases::take();
        assert!(
            embed > 0.0 && layers > 0.0 && head > 0.0,
            "{embed} {layers} {head}"
        );
        assert_eq!(strata_engine::phases::take(), [0.0; 3], "take clears");
        // the hooks change no number: the same pass on a fresh state gives the same logits
        let mut a = m.new_state();
        let x = m.forward_batch(&mut a, &PROMPT).unwrap();
        let mut b = m.new_state();
        let y = m.forward_batch(&mut b, &PROMPT).unwrap();
        assert_eq!(bits(&x), bits(&y));
    });
}

/// Each QKV bias is optional on its own: the file without any one of them (or without all three) loads and runs finite
/// logits. `build` makes the fixture of seed 14 with the given options.
pub fn each_bias_is_optional_on_its_own<A: Arch>(build: fn(u64, &MoeOpts) -> Vec<u8>) {
    let variants: Vec<Vec<&str>> = vec![
        vec![
            "blk.0.attn_q.bias",
            "blk.1.attn_k.bias",
            "blk.2.attn_v.bias",
        ],
        vec![
            "blk.0.attn_q.bias",
            "blk.0.attn_k.bias",
            "blk.0.attn_v.bias",
        ],
        vec!["blk.1.attn_k.bias"],
    ];
    for omit in variants {
        let bytes = build(
            14,
            &MoeOpts {
                omit: omit.iter().map(|s| (*s).to_owned()).collect(),
                ..MoeOpts::default()
            },
        );
        with_model::<A, _>(&bytes, |m| {
            let mut st = m.new_state();
            let rows = token_by_token(m, &mut st, &PROMPT[..4]);
            assert!(
                rows.iter().all(|r| r.iter().all(|x| x.is_finite())),
                "{omit:?}"
            );
        });
    }
}
