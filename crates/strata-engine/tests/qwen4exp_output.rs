//! S04-R070: the output projection of the qwen4exp reference graph.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::model4::Qwen4Exp;
use strata_gguf::{GgmlType, GgufSet};

const PROMPT: [u32; 6] = [5, 17, 3, 90, 41, 8];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// covers S04-R070
#[test]
fn logits_are_the_output_matrix_applied_to_the_final_norm() {
    let path = common::tiny_qwen4_file("s04-r070", 21);
    let set = GgufSet::open(&path).unwrap();
    let info = set.tensor_info("output.weight").unwrap().clone();
    assert_eq!(
        info.ty,
        GgmlType::F32,
        "fixture stores the output matrix as f32"
    );
    let (e, v) = (info.dims[0] as usize, info.dims[1] as usize);
    let bytes = set.tensor_data("output.weight").unwrap();
    let w: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    assert_eq!(w.len(), e * v);
    let m = Qwen4Exp::load(&set).unwrap();
    assert_eq!(v, m.hp.n_vocab);

    let mut st = m.new_state();
    let mut fin = Vec::new();
    let mut logits = Vec::new();
    for &t in &PROMPT {
        let mut norm = None;
        logits = m
            .forward(
                &mut st,
                t,
                Some(&mut |name: &str, data: &[f32]| {
                    if name == "result_norm" {
                        norm = Some(data.to_vec());
                    }
                }),
            )
            .unwrap();
        fin = norm.expect("result_norm is traced once per token");
    }
    assert_eq!(logits.len(), v);
    // row v of the stored [E, V] tensor (E contiguous) holds the weights of output v
    for (o, &got) in logits.iter().enumerate() {
        let row = &w[o * e..(o + 1) * e];
        let exact: f64 = row
            .iter()
            .zip(&fin)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let scale: f64 = row
            .iter()
            .zip(&fin)
            .map(|(&a, &b)| (f64::from(a) * f64::from(b)).abs())
            .sum();
        assert!(
            (f64::from(got) - exact).abs() <= 1e-5 * scale.max(1.0),
            "logit {o}: got {got}, reference {exact} (scale {scale})"
        );
    }
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S04-R070
#[test]
fn only_the_last_position_gets_logits_in_a_prefill() {
    let path = common::tiny_qwen4_file("s04-r070b", 21);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen4Exp::load(&set).unwrap();
    let nv = m.hp.n_vocab;
    let last = m.forward_batch(&mut m.new_state(), &PROMPT).unwrap();
    assert_eq!(last.len(), nv, "one row of logits for a prefill");
    let all = m.forward_batch_all(&mut m.new_state(), &PROMPT).unwrap();
    assert_eq!(
        all.len(),
        PROMPT.len() * nv,
        "one row per position for the _all variant"
    );
    assert_eq!(bits(&last), bits(&all[(PROMPT.len() - 1) * nv..]));
    let mut st = m.new_state();
    let tokenwise = m.forward(&mut st, PROMPT[0], None).unwrap();
    assert_eq!(
        bits(&tokenwise),
        bits(&all[..nv]),
        "first row equals the first token alone"
    );
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}
