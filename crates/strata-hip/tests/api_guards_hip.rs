//! The public HIP wrappers turn a sizing bug into `HipError::Invalid` instead of a device read/write past an
//! allocation (S11-R011). Each case passes a buffer that is one cell or one block too short.
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;
use strata_gguf::GgmlType;
use strata_hip::{Buffer, Hip, HipError, RowSel, RowsAct};

fn refused(r: Result<(), HipError>) -> bool {
    matches!(r, Err(HipError::Invalid(_)))
}

// covers S11-R011
#[test]
fn a_short_source_or_range_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    // 64 f32 values need 256 source bytes; a 32-float buffer used to be read past its end
    let short = hip.alloc(32 * 4).unwrap();
    let d = hip.alloc(2 * 4).unwrap();
    let qs = hip.alloc(32).unwrap();
    assert!(refused(hip.quantize_q8_0(&short, &d, &qs, 64)));
    assert!(refused(hip.quantize_q8_k(&short, &d, &qs, 256)));

    let src = hip.alloc(4).unwrap();
    let dst = hip.alloc(64).unwrap();
    assert!(refused(hip.copy_at(&src, &dst, 0, 4)));
    assert!(refused(hip.copy_at(&src, &dst, 8, 4)));
}

// covers S11-R011
#[test]
fn an_indexer_range_outside_its_buffers_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    let dim = 8;
    let raw = hip.alloc(dim * 4).unwrap(); // one cell
    let out = hip.alloc(dim * 4).unwrap();
    assert!(refused(hip.indexer_pool(&raw, 1, 1, dim, &out)));
    assert!(refused(hip.indexer_append_rows(&raw, &raw, 1, dim, 1)));

    let qn = hip.alloc(dim * 4).unwrap();
    let pooled = hip.alloc(dim * 4).unwrap();
    let scores = hip.alloc(8 * 4).unwrap();
    assert!(refused(
        hip.indexer_scores(&qn, &pooled, 2, 1, dim, &scores)
    ));
}

// covers S11-R011
#[test]
fn a_row_batched_matvec_that_runs_past_the_weight_buffer_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    let (n_in, n_out) = (16usize, 2usize);
    let row = n_in * 4;
    let w = hip.alloc(n_out * row).unwrap();
    let x = hip.alloc(n_in * 4).unwrap();
    let y = hip.alloc(n_out * 4).unwrap();
    let sel = RowSel::rows(1, n_in, 0, n_out);
    // both rows fit at offset 0 (the baseline the check must not break)
    hip.matvec_rows(
        GgmlType::F32,
        &w,
        0,
        RowsAct::F32(&x),
        &y,
        n_in,
        n_out,
        &sel,
    )
    .unwrap();
    // the offset is inside the buffer but two rows from there are not: the old check only compared the offset
    assert!(refused(hip.matvec_rows(
        GgmlType::F32,
        &w,
        4,
        RowsAct::F32(&x),
        &y,
        n_in,
        n_out,
        &sel
    )));
    // a width that is not a whole quantisation block is refused before any launch
    assert!(refused(hip.matvec_rows(
        GgmlType::Q4K,
        &w,
        0,
        RowsAct::Q8K(&x, &y),
        &y,
        15,
        1,
        &sel
    )));
}

// covers S11-R011
#[test]
fn a_ple_conv_without_a_window_or_with_short_buffers_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    let dh = 8usize;
    let hist = hip.alloc(dh * 4).unwrap();
    let norm = hip.alloc(dh * 4).unwrap();
    let w = hip.alloc(dh * 2 * 4).unwrap();
    let out = hip.alloc(dh * 4).unwrap();
    // kernel 1 or dilation 0 is a zero-column history (the kernel writes before the allocation)
    assert!(refused(hip.ple_conv(&hist, &norm, &w, &out, dh, 1, 1)));
    assert!(refused(hip.ple_conv(&hist, &norm, &w, &out, dh, 2, 0)));
    // a history one float short for kernel 2, dilation 1
    let short = hip.alloc(dh * 4 - 4).unwrap();
    assert!(refused(hip.ple_conv(&short, &norm, &w, &out, dh, 2, 1)));
    // the row-batched entry point had none of these guards
    let rows = 2usize;
    let rows_norm = hip.alloc(rows * dh * 4).unwrap();
    let rows_out = hip.alloc(rows * dh * 4).unwrap();
    assert!(refused(hip.ple_conv_rows(
        &hist, &rows_norm, &w, &rows_out, dh, 1, 1, rows
    )));
    assert!(refused(hip.ple_conv_rows(
        &hist, &rows_norm, &w, &rows_out, dh, 2, 0, rows
    )));
    assert!(refused(hip.ple_conv_rows(
        &short, &rows_norm, &w, &rows_out, dh, 2, 1, rows
    )));
    // one row short in the activation side
    assert!(refused(
        hip.ple_conv_rows(&hist, &norm, &w, &rows_out, dh, 2, 1, rows)
    ));
    // the well-sized calls still run
    hip.ple_conv(&hist, &norm, &w, &out, dh, 2, 1).unwrap();
    hip.ple_conv_rows(&hist, &rows_norm, &w, &rows_out, dh, 2, 1, rows)
        .unwrap();
}

// covers S11-R011
#[test]
fn a_native_mmvq_with_a_short_buffer_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    let (n_in, n_out) = (32usize, 2usize);
    let w = hip.alloc(n_out * (n_in / 32) * 34).unwrap();
    let x = hip.alloc(n_in * 4).unwrap();
    let scratch = hip.alloc(strata_hip::Hip::q8_1_bytes(n_in, 1)).unwrap();
    let y = hip.alloc(n_out * 4).unwrap();
    hip.mmvq_f32(GgmlType::Q8_0, &w, &x, &scratch, &y, n_in, n_out, 1)
        .unwrap();
    let short_y = hip.alloc(n_out * 4 - 4).unwrap();
    assert!(refused(hip.mmvq_f32(
        GgmlType::Q8_0,
        &w,
        &x,
        &scratch,
        &short_y,
        n_in,
        n_out,
        1
    )));
    // the kernel writes the quantised rows there
    let kind = GgmlType::Q8_0;
    let short = hip.alloc(scratch.bytes() - 1).unwrap();
    assert!(refused(
        hip.mmvq_f32(kind, &w, &x, &short, &y, n_in, n_out, 1)
    ));
    // the expert-indexed form: two experts, one row each
    let per = n_out * (n_in / 32) * 34;
    let two = hip.alloc(2 * per).unwrap();
    let ids = hip.buffer(&[0, 0, 0, 0, 1, 0, 0, 0]).unwrap();
    let (x2, y2) = (
        hip.alloc(2 * n_in * 4).unwrap(),
        hip.alloc(2 * n_out * 4).unwrap(),
    );
    let s2 = hip.alloc(Hip::q8_1_rows_bytes(n_in, 2)).unwrap();
    let run = |w: &Buffer, per, x: &Buffer, s: &Buffer, ids: &Buffer, stride, y: &Buffer| {
        hip.mmvq_ids(kind, w, per, x, false, s, ids, stride, 0, y, n_in, n_out, 2)
    };
    run(&two, per, &x2, &s2, &ids, 1, &y2).unwrap();
    assert!(refused(run(&two, per - 1, &x2, &s2, &ids, 1, &y2)));
    assert!(refused(run(&w, 2 * per, &x2, &s2, &ids, 1, &y2)));
    assert!(refused(run(&two, per, &x, &s2, &ids, 1, &y2)));
    assert!(refused(run(&two, per, &x2, &scratch, &ids, 1, &y2)));
    assert!(refused(run(&two, per, &x2, &s2, &ids, 2, &y2)));
    assert!(refused(run(&two, per, &x2, &s2, &ids, 1, &y)));
}

// covers S11-R011
#[test]
fn a_gdn_conv_without_a_window_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    let ch = 8usize;
    let qkv = hip.alloc(ch * 4).unwrap();
    let w = hip.alloc(ch * 2 * 4).unwrap();
    let out = hip.alloc(ch * 4).unwrap();
    // `kernel == 1` means a zero-column state, which the kernel writes before the allocation (`state[ch - channels]`)
    let empty = hip.alloc(4).unwrap();
    assert!(refused(hip.gdn_conv(&empty, &qkv, &w, &out, ch, 1)));
    assert!(refused(hip.gdn_conv(&empty, &qkv, &w, &out, ch, 0)));
    // and a state that is one column short
    let short = hip.alloc((ch * 2 - 1) * 4).unwrap();
    assert!(refused(hip.gdn_conv(&short, &qkv, &w, &out, ch, 3)));
    let rows = 2usize;
    let rows_qkv = hip.alloc(rows * ch * 4).unwrap();
    let rows_out = hip.alloc(rows * ch * 4).unwrap();
    assert!(refused(
        hip.gdn_conv_rows(&empty, &rows_qkv, &w, &rows_out, ch, 1, rows)
    ));
    assert!(refused(
        hip.gdn_conv_rows(&empty, &rows_qkv, &w, &rows_out, ch, 0, rows)
    ));
}

// covers S11-R011
#[test]
fn a_zero_row_group_launch_is_a_no_op_and_a_huge_offset_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    let x = hip.alloc(64 * 4).unwrap();
    // `rows == 0` used to underflow `rows - 1` in the guard (a debug panic)
    hip.gdn_l2_rows(&x, 0, 1, 4, 1e-6, 8, 0).expect("no rows");
    hip.gdn_scale_rows(&x, 0, 4, 1.0, 8, 0).expect("no rows");
    // a huge offset must not wrap past the guard
    assert!(refused(hip.upload_at(&x, usize::MAX - 3, &[0u8; 8])));
    assert!(refused(hip.gdn_l2_at(&x, usize::MAX - 3, 1, 4, 1e-6)));
    assert!(refused(hip.gdn_scale_at(&x, usize::MAX - 3, 4, 1.0)));
    // host buffers: `at + n` used to wrap
    let h = hip.buffer_host_coherent(64 * 4).unwrap();
    assert!(matches!(
        hip.host_read_f32(&h, usize::MAX - 3, 4),
        Err(HipError::Invalid(_))
    ));
    assert!(refused(hip.host_write_f32(&h, usize::MAX - 3, &[1.0; 4])));
    let up = hip.alloc(64 * 4).unwrap();
    assert!(refused(hip.silu_mul_at(&x, &up, usize::MAX - 3, 4)));
    assert!(refused(hip.copy_range(&x, usize::MAX - 3, &up, 4)));
}

// covers S11-R011
#[test]
fn route_counts_refuse_a_layer_outside_the_counters() {
    let Some(hip) = hip_or_skip() else { return };
    hip.set_route_counting(true);
    let counts = strata_hip::RouteCounts::new(&hip, 2, 4)
        .expect("counters")
        .expect("route counting is on");
    // a hostile pair must not wrap the allocation or the kernel's i32 layer offset
    assert!(matches!(
        strata_hip::RouteCounts::new(&hip, usize::MAX, 2),
        Err(HipError::Invalid(_))
    ));
    let ids = hip.alloc(4 * 4).unwrap();
    assert!(refused(counts.note(&hip, 2, &ids, 1, 4)));
    assert!(refused(counts.note(&hip, 0, &ids, 1, 0)));
    assert!(refused(counts.note(&hip, 0, &ids, 1, 65)));
    counts.note(&hip, 1, &ids, 1, 4).expect("in range");
}

// covers S11-R011: an offset counted in values is a range of four times as many bytes
#[test]
fn a_range_of_values_just_outside_a_buffer_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    // the read first: it is the only one of these that harms nothing when it is let through
    let h = hip.buffer_host_coherent(64 * 4).unwrap();
    assert_eq!(hip.host_read_f32(&h, 60, 4).unwrap(), [0.0; 4]);
    for at in [61, 64, 200] {
        assert!(
            matches!(hip.host_read_f32(&h, at, 4), Err(HipError::Invalid(_))),
            "a read of 4 values at {at} of 64"
        );
    }
    hip.host_write_f32(&h, 60, &[1.0; 4]).unwrap();
    let (a, b) = (hip.alloc(64 * 4).unwrap(), hip.alloc(64 * 4).unwrap());
    for at in [61, 64, 200] {
        assert!(refused(hip.host_write_f32(&h, at, &[1.0; 4])), "{at}");
        assert!(refused(hip.silu_mul_at(&a, &b, at, 4)), "{at}");
        assert!(refused(hip.copy_range(&a, at, &b, 4)), "{at}");
        assert!(refused(hip.copy_span(&a, at, &b, 0, 4)), "{at}");
        assert!(refused(hip.copy_span(&a, 0, &b, at, 4)), "{at}");
    }
}

// covers S11-R011
#[test]
fn a_position_or_view_that_wraps_is_refused() {
    let Some(hip) = hip_or_skip() else { return };
    let b = || hip.alloc(64 * 4).unwrap();
    let (x, y, z, w) = (b(), b(), b(), b());
    for pos in [8, usize::MAX / 32, usize::MAX - 1, usize::MAX] {
        assert!(refused(hip.indexer_append(&x, &y, pos, 8)), "{pos}");
        assert!(refused(hip.kv_append(&x, &y, &z, &w, 2, 4, pos)), "{pos}");
    }
    for off in [62 * 4, usize::MAX - 3] {
        for (q, k, v) in [(off, 0, 0), (0, off, 0), (0, 0, off)] {
            let r = hip.gdn_delta_at(&x, &y, q, k, v, &z, &z, &w, 1, 1, 4);
            assert!(refused(r), "views at {q}, {k}, {v}");
        }
    }
}

// covers S11-R011
#[test]
fn a_first_cell_that_wraps_is_refused_by_the_indexer_chunk() {
    let Some(hip) = hip_or_skip() else { return };
    let b = || hip.alloc(1024 * 4).unwrap();
    let (raw, pooled, norm) = (b(), b(), b());
    for pos in [usize::MAX, usize::MAX - 1, usize::MAX - 64, 1 << 40] {
        let r = hip.indexer_pool_chunk(&raw, &pooled, pos, 65, 64, 8, &norm, 0, 1e-6, 1.0);
        assert!(refused(r.map(|_| ())), "{pos}");
    }
}

// covers S11-R011
#[test]
fn a_first_cell_that_wraps_is_refused_by_the_attention_of_several_rows() {
    let Some(hip) = hip_or_skip() else { return };
    let b = || hip.alloc(1024 * 4).unwrap();
    let (q, kc, vc, scores, out) = (b(), b(), b(), b(), b());
    for (cells, rows) in [(usize::MAX, 2), (usize::MAX, 1), (usize::MAX - 2, 4)] {
        let r = hip.attention_rows(&q, &kc, &vc, cells, 1, 1, 8, &scores, 8, &out, rows);
        assert!(refused(r), "{cells} cells, {rows} rows");
    }
}

// covers S11-R011
#[test]
fn a_first_cell_that_wraps_is_refused_by_the_scores_and_the_selection_of_several_rows() {
    let Some(hip) = hip_or_skip() else { return };
    let b = || hip.alloc(1024 * 4).unwrap();
    let (qn, pooled, scores, cells) = (b(), b(), b(), b());
    for (first, rows) in [(usize::MAX, 2), (usize::MAX, 1), (usize::MAX - 2, 4)] {
        let at = (first, 4, rows);
        let r = hip.indexer_scores_rows(&qn, &pooled, at, (1, 8), &scores, 8);
        assert!(refused(r), "scores of {rows} rows from {first}");
        let r = hip.qsa_select_rows(&scores, &cells, (first, 4, 8, rows), 8);
        assert!(refused(r), "selection of {rows} rows from {first}");
    }
}
