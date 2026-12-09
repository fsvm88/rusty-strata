//! `HipQwen4::forward_top` (S05-R014): the first K candidates of each token's logits, read on the device, must be the
//! sampler's selection of the row `forward` returns, and `last_logits` must give that row bit for bit, on the batched
//! one-token path (the whole model on the device) and on the per-layer path (a layer on the CPU).
#![allow(missing_docs)]

use common::device::qwen4;

mod common;
use qwen4::{Cfg4, Kinds4};
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;
use strata_hip::model4::HipQwen4;

fn hip() -> Option<Hip> {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return None;
    }
    Some(Hip::open().expect("hip"))
}

/// The sampler's selection order: larger value first, lower id on ties, NaN and -inf left out.
fn host_top(row: &[f32], k: usize) -> Vec<(u32, u32)> {
    let mut c: Vec<(f32, u32)> = row
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan() && **v > f32::NEG_INFINITY)
        .map(|(i, &v)| (v, i as u32))
        .collect();
    c.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    c.truncate(k);
    c.iter().map(|&(v, i)| (v.to_bits(), i)).collect()
}

// covers S05-R014
#[test]
fn the_device_candidates_are_the_selection_of_the_forward_row() {
    let cfg = Cfg4 {
        ple_layer: Some(2),
        ple_type: GgmlType::F32,
        index_ratio: 4,
        index_heads: 2,
        index_dim: 32,
        index_top_k: 4,
        index_tensors: true,
        ..Cfg4::base(81, Kinds4::a(), GgmlType::Bf16)
    };
    let p = std::env::temp_dir().join(format!("strata-qwen4-top-{}.gguf", std::process::id()));
    std::fs::write(&p, qwen4::write(&cfg)).unwrap();
    let set = GgufSet::open(&p).unwrap();
    let tokens = [5u32, 17, 3, 90, 41, 41, 8, 63, 2, 2, 77, 12, 30, 30, 30, 4];
    for mask in [vec![true; 4], vec![true, false, true, true]] {
        let Some(h1) = hip() else { return };
        let Some(h2) = hip() else { return };
        let mut full = HipQwen4::load_split(h1, &set, 32, &mask).expect("hip qwen4");
        let mut top = HipQwen4::load_split(h2, &set, 32, &mask).expect("hip qwen4");
        for (i, &t) in tokens.iter().enumerate() {
            let row = full.forward(t).expect("forward");
            let k = [1usize, 20, 64][i % 3];
            let got = top.forward_top(t, k).expect("forward_top");
            assert_eq!(got.first_bad, None);
            let got: Vec<(u32, u32)> = got
                .candidates
                .iter()
                .map(|&(v, id)| (v.to_bits(), id))
                .collect();
            assert_eq!(got, host_top(&row, k), "mask {mask:?} token {i} k {k}");
            let last = top.last_logits().expect("last");
            assert_eq!(
                last.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "mask {mask:?} token {i}: the row left on the device"
            );
        }
    }
    let _ = std::fs::remove_file(&p);
}
