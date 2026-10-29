//! Behaviour of the qwen4exp engine on a tiny random model: loading, determinism, state independence.
#![allow(missing_docs)]
mod common;

use strata_engine::attention::KvFormat;
use strata_engine::model4::Qwen4Exp;
use strata_gguf::GgufSet;

const PROMPT: [u32; 9] = [5, 17, 3, 90, 41, 41, 8, 63, 2];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn with_model<R>(f: impl FnOnce(&Qwen4Exp) -> R) -> R {
    let path = common::tiny_qwen4_file("syn4", 11);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let r = f(&m);
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
    r
}

#[test]
fn loads_and_runs_deterministically() {
    with_model(|m| {
        assert_eq!(
            (m.hp.n_layer, m.hp.hc, m.hp.n_vocab),
            (4, 2, common::N_VOCAB)
        );
        let run = || {
            let mut st = m.new_state();
            PROMPT
                .iter()
                .map(|&t| m.forward(&mut st, t, None).unwrap())
                .last()
                .unwrap()
        };
        let (a, b) = (run(), run());
        assert!(a.iter().all(|x| x.is_finite()));
        assert_eq!(bits(&a), bits(&b));
        // history matters
        let mut st = m.new_state();
        let c = [1u32, 2]
            .iter()
            .map(|&t| m.forward(&mut st, t, None).unwrap())
            .last()
            .unwrap();
        assert_ne!(bits(&a), bits(&c));
        // a rejected token leaves the state alone
        let mut st = m.new_state();
        assert!(m.forward(&mut st, common::N_VOCAB as u32, None).is_err());
        let before = st.pos;
        assert_eq!(before, 0);
    });
}

// covers S07-R004
#[test]
fn compact_kv_formats_keep_qwen4exp_close_and_small() {
    with_model(|m| {
        let run = |kv| {
            let mut st = m.new_state_with(kv);
            let l = PROMPT
                .iter()
                .map(|&t| m.forward(&mut st, t, None).unwrap())
                .last()
                .unwrap();
            (l, st.bytes())
        };
        let (l32, b32) = run(KvFormat::F32);
        let (l8, b8) = run(KvFormat::Int8);
        assert!(b8 < b32, "{b8} < {b32}");
        let num: f64 = l32
            .iter()
            .zip(&l8)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum();
        let den: f64 = l32.iter().map(|x| f64::from(*x).powi(2)).sum();
        assert!((num / den).sqrt() < 5e-2);
    });
}

fn load_with(extra: &[(&str, strata_gguf::Value)]) -> Result<Vec<bool>, String> {
    let path = std::env::temp_dir().join(format!(
        "strata-tiny4-ext-{}-{}.gguf",
        std::process::id(),
        extra.len()
    ));
    std::fs::write(&path, common::tiny_qwen4_with(11, extra)).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = Qwen4Exp::load(&set)
        .map(|m| m.hp.recurrent.clone())
        .map_err(|e| e.to_string());
    std::fs::remove_file(path).unwrap();
    r
}

// covers S04-R002
#[test]
fn layer_kinds_follow_the_array_or_the_interval() {
    use strata_gguf::Value;
    // default interval 4: every fourth layer attends
    assert_eq!(load_with(&[]).unwrap(), [true, true, true, false]);
    // an explicit array wins over the interval (layer 3 stays attention so the tensors still fit)
    let arr = |v: [bool; 4]| Value::Array(v.iter().map(|b| Value::Bool(*b)).collect());
    assert_eq!(
        load_with(&[("attention.recurrent_layers", arr([true, true, true, false]))]).unwrap(),
        [true, true, true, false]
    );
    assert_eq!(
        load_with(&[
            ("full_attention_interval", Value::U32(2)),
            ("attention.recurrent_layers", arr([true, true, true, false]))
        ])
        .unwrap(),
        [true, true, true, false],
        "the array beats the interval"
    );
    // a zero interval is an error, not a division by zero
    let err = load_with(&[("full_attention_interval", Value::U32(0))]).unwrap_err();
    assert!(err.contains("full_attention_interval"), "{err}");
}
