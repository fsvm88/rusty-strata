//! Row-offset views of a fused gate+up expert tensor (the MTP layer's `gate_up_proj`, S06 table row 26).
#![allow(missing_docs)]

use strata_engine::moe::ExpertSet;
use strata_engine::quant::quantize_q8_0;
use strata_gguf::GgmlType;

const COLS: usize = 64;
const FF: usize = 5;
const N_EXPERT: usize = 3;

/// Deterministic, distinct values for (expert, row, column).
fn value(e: usize, r: usize, c: usize) -> f32 {
    let k = (e * 1000 + r * 64 + c) as f32;
    (k * 0.618).sin() * 1.5 + (k * 0.07).cos()
}

fn row(e: usize, r: usize) -> Vec<f32> {
    (0..COLS).map(|c| value(e, r, c)).collect()
}

/// Encodes one row of `ty` (F32 or Q8_0) as the GGUF byte layout.
fn encode(ty: GgmlType, x: &[f32]) -> Vec<u8> {
    match ty {
        GgmlType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::Q8_0 => quantize_q8_0(x)
            .iter()
            .flat_map(|b| {
                let mut v = b.d.to_le_bytes().to_vec();
                v.extend(b.qs.iter().map(|&q| q as u8));
                v
            })
            .collect(),
        _ => unreachable!("only F32 and Q8_0 are encoded here"),
    }
}

/// The fused tensor (`2 * FF` rows per expert, gate first) and the separate gate and up tensors (`FF` rows each).
fn tensors(ty: GgmlType) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (mut fused, mut gate, mut up) = (Vec::new(), Vec::new(), Vec::new());
    for e in 0..N_EXPERT {
        for r in 0..2 * FF {
            let bytes = encode(ty, &row(e, r));
            fused.extend(&bytes);
            if r < FF {
                gate.extend(&bytes);
            } else {
                up.extend(&bytes);
            }
        }
    }
    (fused, gate, up)
}

fn check(ty: GgmlType) {
    assert_eq!(COLS % ty.block_elems(), 0);
    let (fused_bytes, gate_bytes, up_bytes) = tensors(ty);
    let fused = ExpertSet::new(&fused_bytes, ty, 2 * FF, COLS, N_EXPERT).unwrap();
    let gate_view = fused.rows_view(0, FF);
    let up_view = fused.rows_view(FF, FF);
    let gate_sep = ExpertSet::new(&gate_bytes, ty, FF, COLS, N_EXPERT).unwrap();
    let up_sep = ExpertSet::new(&up_bytes, ty, FF, COLS, N_EXPERT).unwrap();

    for e in 0..N_EXPERT {
        let x = row(e, 2 * FF + 1);
        let (mut g_view, mut g_sep) = (vec![0f32; FF], vec![0f32; FF]);
        let (mut u_view, mut u_sep) = (vec![0f32; FF], vec![0f32; FF]);
        gate_view.get(e).matvec(&x, &mut g_view);
        gate_sep.get(e).matvec(&x, &mut g_sep);
        up_view.get(e).matvec(&x, &mut u_view);
        up_sep.get(e).matvec(&x, &mut u_sep);
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&g_view), bits(&g_sep), "{ty:?} expert {e}: gate");
        assert_eq!(bits(&u_view), bits(&u_sep), "{ty:?} expert {e}: up");
        assert_ne!(bits(&g_view), bits(&u_view), "gate and up must differ");

        // a view of a view: rows 1..3 of the up half
        let mut inner = vec![0f32; 2];
        up_view.rows_view(1, 2).get(e).matvec(&x, &mut inner);
        assert_eq!(
            bits(&inner),
            bits(&u_sep[1..3]),
            "{ty:?} expert {e}: nested view"
        );
    }
}

// Not a spec-coverage tag: S06 gives the fused gate/up view no requirement ID (it is part of S06-R013's layer).
#[test]
fn fused_gate_up_views_match_separate_matrices_f32() {
    check(GgmlType::F32);
}

#[test]
fn fused_gate_up_views_match_separate_matrices_q8_0() {
    check(GgmlType::Q8_0);
}

#[test]
#[should_panic(expected = "outside a")]
fn a_view_past_the_last_row_is_a_programming_error() {
    let (fused_bytes, _, _) = tensors(GgmlType::F32);
    let fused = ExpertSet::new(&fused_bytes, GgmlType::F32, 2 * FF, COLS, N_EXPERT).unwrap();
    let _ = fused.rows_view(FF, FF + 1);
}
