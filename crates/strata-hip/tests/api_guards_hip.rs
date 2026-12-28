//! The public HIP wrappers turn a sizing bug into `HipError::Invalid` instead of a device read/write past an
//! allocation (S11-R011). Each case passes a buffer that is one cell or one block too short.
#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

mod common;
use common::hip_or_skip;
use std::os::raw::{c_int, c_void};
use strata_gguf::GgmlType;
use strata_hip::{Buffer, Hip, HipError, RowSel, RowsAct};

fn refused(r: Result<(), HipError>) -> bool {
    matches!(r, Err(HipError::Invalid(_)))
}

// The C ABI entries tested directly below (ADR 0060 D3/D4/D5). `validate.h`'s codes are 2001..=2011.
#[allow(unsafe_code)]
// SAFETY: the declarations match hip/kernels.hip and hip/stub.c symbol for symbol; every call below passes a live
// allocation's address and checks the returned validation code.
unsafe extern "C" {
    fn strata_hip_qk_norm_rope(
        x: *const f32,
        gain: *const f32,
        n_head: c_int,
        hd: c_int,
        n_rot: c_int,
        eps: f32,
        pos: c_int,
        theta_scale: f32,
        sections: *const c_int,
        out: *mut f32,
        rc: *const c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_qk_norm_rope_rows(
        x: *const f32,
        gain: *const f32,
        n_head: c_int,
        hd: c_int,
        n_rot: c_int,
        eps: f32,
        pos0: c_int,
        pos_step: c_int,
        theta_scale: f32,
        sections: *const c_int,
        out: *mut f32,
        rows: c_int,
        rc: *const c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_router(
        logits: *const f32,
        n: c_int,
        k: c_int,
        norm: c_int,
        probs: *mut f32,
        ids: *mut i32,
        wts: *mut f32,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_router_rows(
        logits: *const f32,
        n: c_int,
        k: c_int,
        norm: c_int,
        probs: *mut f32,
        ids: *mut i32,
        wts: *mut f32,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_router_fast_rows(
        logits: *const f32,
        n: c_int,
        k: c_int,
        norm: c_int,
        probs: *mut f32,
        ids: *mut i32,
        wts: *mut f32,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_silu_mul(gate: *mut f32, up: *const f32, n: c_int, stream: *mut c_void) -> c_int;
    fn strata_hip_add_inplace(a: *mut f32, b: *const f32, n: c_int, stream: *mut c_void) -> c_int;
    fn strata_hip_fill_zero(a: *mut f32, n: c_int, stream: *mut c_void) -> c_int;
    fn strata_hip_copy_at(
        src: *const f32,
        dst: *mut f32,
        at: c_int,
        n: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_attention_rows(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        gate: *const f32,
        cells: *const c_int,
        n_pos0: c_int,
        n_head: c_int,
        nkv: c_int,
        hd: c_int,
        scores: *mut f32,
        score_stride: c_int,
        out: *mut f32,
        rows: c_int,
        kh: *const f32,
        vh: *const f32,
        ring: c_int,
        win_start: c_int,
        kmode: c_int,
        vmode: c_int,
        kscale: *const f32,
        vscale: *const f32,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_attention_split(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        sinks: *const f32,
        gate: *const f32,
        n_pos0: c_int,
        n_head: c_int,
        nkv: c_int,
        hd: c_int,
        part: *mut f32,
        stride: c_int,
        out: *mut f32,
        rows: c_int,
        n_swa: c_int,
        attn_scale: f32,
        kmode: c_int,
        vmode: c_int,
        kscale: *const f32,
        vscale: *const f32,
        wmma_min_rows: c_int,
        wmma_sub: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_attention_sink(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        sinks: *const f32,
        n_pos0: c_int,
        n_head: c_int,
        nkv: c_int,
        hd: c_int,
        scores: *mut f32,
        score_stride: c_int,
        out: *mut f32,
        rows: c_int,
        n_swa: c_int,
        attn_scale: f32,
        kmode: c_int,
        vmode: c_int,
        kscale: *const f32,
        vscale: *const f32,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_logits_topk_scratch_ints(n: c_int) -> c_int;
    fn strata_hip_logits_topk(
        x: *const f32,
        n: c_int,
        k: c_int,
        scratch: *mut c_int,
        out: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_gdn_delta(
        state: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        out: *mut f32,
        n_v: c_int,
        n_k: c_int,
        hd: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_gdn_delta_rows(
        state: *mut f32,
        conv: *const f32,
        q_off: c_int,
        k_off: c_int,
        v_off: c_int,
        stride: c_int,
        g: *const f32,
        beta: *const f32,
        out: *mut f32,
        n_v: c_int,
        n_k: c_int,
        hd: c_int,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_q8_1_bytes(n_in: c_int, ncols: c_int) -> usize;
    fn strata_hip_mmvq_supported(ty: c_int) -> c_int;
    fn strata_hip_mmvq_ids_supported(ty: c_int) -> c_int;
    fn strata_hip_grouped_supported(ty: c_int) -> c_int;
    fn strata_hip_group_max_tiles(n_pairs: c_int, experts: c_int) -> c_int;
    fn strata_hip_group_build(
        ids: *const i32,
        n_pairs: c_int,
        experts: c_int,
        perm: *mut i32,
        tiles: *mut c_void,
        n_tiles: *mut i32,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_dequant_supported(kind: c_int) -> c_int;
    fn strata_hip_matvec_q8k_rows(
        ty: c_int,
        w: *const u8,
        xd: *const f32,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_matvec_q8k_pair_rows(
        ty: c_int,
        w1: *const u8,
        w2: *const u8,
        xd: *const f32,
        xq: *const i8,
        y1: *mut f32,
        y2: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel1: *const c_void,
        sel2: *const c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_matvec_q80act_rows(
        ty: c_int,
        w: *const u8,
        xd: *const u16,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_matvec_q8_0_rows(
        w: *const u8,
        xd: *const u16,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_matvec_f32_rows(
        w: *const f32,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_matvec_f16_rows(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_matvec_bf16_rows(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_quantize_q8_1(
        x: *const f32,
        scratch: *mut c_void,
        n_in: c_int,
        ncols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_pre(
        ty: c_int,
        weights: *const c_void,
        xq: *const c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ncols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_f32(
        ty: c_int,
        weights: *const c_void,
        x: *const f32,
        scratch: *mut c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ncols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_ids_f32(
        ty: c_int,
        weights: *const c_void,
        x: *const f32,
        broadcast: c_int,
        scratch: *mut c_void,
        ids: *const i32,
        id_stride: c_int,
        id_slot: c_int,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ntok: c_int,
        per_expert_bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_mmvq_grouped(
        ty: c_int,
        w: *const c_void,
        table: *const *const c_void,
        per_expert: usize,
        x_q8_1: *const c_void,
        x_div: c_int,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        perm: *const i32,
        tiles: *const c_void,
        n_tiles: *const i32,
        max_tiles: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn strata_hip_hc_up_silu_q80(
        x: *const f32,
        rank: c_int,
        scale: f32,
        w: *const c_void,
        y: *mut f32,
        n_out: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

/// The C `RowSel` layout (batch.rs mirrors it) for the direct-C stride tests.
#[repr(C)]
#[derive(Clone, Copy)]
struct TestRowSel {
    rows: c_int,
    x_stride: c_int,
    xd_stride: c_int,
    y_stride: c_int,
    eids: *const c_int,
    eslot: c_int,
    eid_stride: c_int,
    per_expert: usize,
    eptrs: *const *const u8,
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
    // SAFETY: `sel` is a plain selection (no ids or table) and the buffers cover the good shape; bad offsets/ranges are
    // rejected by the wrapper before launch.
    unsafe {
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
    }
    // the offset is inside the buffer but two rows from there are not: the old check only compared the offset
    // SAFETY: `sel` is plain and the bad offset is refused by the wrapper before launch.
    let bad_offset = unsafe {
        hip.matvec_rows(
            GgmlType::F32,
            &w,
            4,
            RowsAct::F32(&x),
            &y,
            n_in,
            n_out,
            &sel,
        )
    };
    assert!(refused(bad_offset));
    // a width that is not a whole quantisation block is refused before any launch
    // SAFETY: `sel` is plain and the bad width is refused by the wrapper before launch.
    let bad_width =
        unsafe { hip.matvec_rows(GgmlType::Q4K, &w, 0, RowsAct::Q8K(&x, &y), &y, 15, 1, &sel) };
    assert!(refused(bad_width));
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
        // SAFETY: the good case has two ids (0 and 1) in the 2-expert buffer; the rejected cases fail the wrapper's
        // host checks before a launch.
        unsafe { hip.mmvq_ids(kind, w, per, x, false, s, ids, stride, 0, y, n_in, n_out, 2) }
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

// covers S11-R011, ADR 0060 D5: the C ABI repeats the fixed-shape and overflow bounds the safe wrappers enforce.
#[test]
#[allow(unsafe_code)] // the direct C ABI calls below are the boundary under test
fn c_shape_boundaries_refuse_bad_gains_widths_routing_k_and_overflows() {
    if !Hip::is_built() {
        return;
    }
    // Host-only boundary checks: every rejected call returns from the entry's argument checks before launching or
    // dereferencing the pointers, so dangling pointers and a null stream are never used.
    let p = std::ptr::dangling_mut::<u32>() as usize;
    let f = p as *const f32;
    let fm = p as *mut f32;
    let im = p as *mut c_int;
    let rc = p as *const c_void;
    let stream = std::ptr::null_mut();
    // SAFETY: see above; the declarations match hip/kernels.hip and hip/stub.c symbol for symbol.
    unsafe {
        // QK norm/rope: gain is mandatory and hd is at most 256 (single and rows).
        for (gain, hd, want) in [
            (std::ptr::null::<f32>(), 8, 2001),
            (f, 257, 2004),
            (f, 0, 2002),
        ] {
            assert_eq!(
                strata_hip_qk_norm_rope(
                    f,
                    gain,
                    1,
                    hd,
                    8,
                    1e-6,
                    0,
                    1.0,
                    std::ptr::null(),
                    fm,
                    rc,
                    stream,
                ),
                want,
                "qk_norm_rope gain {gain:?} hd {hd}"
            );
            assert_eq!(
                strata_hip_qk_norm_rope_rows(
                    f,
                    gain,
                    1,
                    hd,
                    8,
                    1e-6,
                    0,
                    1,
                    1.0,
                    std::ptr::null(),
                    fm,
                    2,
                    rc,
                    stream,
                ),
                want,
                "qk_norm_rope_rows gain {gain:?} hd {hd}"
            );
        }
        assert_eq!(
            strata_hip_qk_norm_rope_rows(
                f,
                f,
                1,
                8,
                8,
                1e-6,
                i32::MAX,
                1,
                1.0,
                std::ptr::null(),
                fm,
                2,
                rc,
                stream,
            ),
            2005,
            "the rows position sum must not overflow before the check"
        );

        // The exact and fast routers keep sel[64]: k = 65 must be refused even when n >= k.
        assert_eq!(strata_hip_router(f, 65, 65, 0, fm, im, fm, stream), 2004);
        assert_eq!(
            strata_hip_router_rows(f, 65, 65, 0, fm, im, fm, 2, stream),
            2004
        );
        assert_eq!(
            strata_hip_router_fast_rows(f, 65, 65, 0, fm, im, fm, 2, stream),
            2004
        );

        // Launch sizes are checked before `n + 255` can wrap.
        assert_eq!(strata_hip_silu_mul(fm, f, i32::MAX, stream), 2005);
        assert_eq!(strata_hip_add_inplace(fm, f, i32::MAX, stream), 2005);
        assert_eq!(strata_hip_fill_zero(fm, i32::MAX, stream), 2005);
        // Zero-work grids are a documented no-op, not a zero-block launch.
        assert_eq!(strata_hip_fill_zero(fm, 0, stream), 0);
        assert_eq!(strata_hip_copy_at(f, fm, 0, 0, stream), 0);
        assert_eq!(strata_hip_copy_at(f, fm, i32::MAX, 1, stream), 2005);

        // Attention sizes and the rows' last-cell sum are checked before they wrap or `rows - 1` underflows.
        assert_eq!(
            strata_hip_attention_split(
                f,
                f,
                f,
                f,
                std::ptr::null(),
                i32::MAX,
                1,
                1,
                8,
                fm,
                1024,
                fm,
                2,
                0,
                1.0,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                1,
                stream,
            ),
            2005
        );
        assert_eq!(
            strata_hip_attention_split(
                f,
                f,
                f,
                f,
                std::ptr::null(),
                0,
                1,
                1,
                8,
                fm,
                1024,
                fm,
                0,
                0,
                1.0,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                1,
                stream,
            ),
            2002
        );
        assert_eq!(
            strata_hip_attention_rows(
                f,
                f,
                f,
                std::ptr::null(),
                std::ptr::null(),
                i32::MAX,
                1,
                1,
                8,
                fm,
                1024,
                fm,
                2,
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                stream,
            ),
            2005
        );
        assert_eq!(
            strata_hip_attention_sink(
                f,
                f,
                f,
                f,
                i32::MAX,
                1,
                1,
                8,
                fm,
                1024,
                fm,
                2,
                0,
                1.0,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                stream,
            ),
            2005
        );

        // The top-k scratch query validates its row length like the other capacity queries.
        assert_eq!(strata_hip_logits_topk_scratch_ints(0), 0);
        assert_eq!(strata_hip_logits_topk_scratch_ints(-1), 0);
        assert_eq!(strata_hip_logits_topk_scratch_ints(1), 129);
        assert_eq!(strata_hip_logits_topk_scratch_ints(2048), 129);
        assert_eq!(strata_hip_logits_topk_scratch_ints(2049), 258);
        assert_eq!(strata_hip_logits_topk_scratch_ints(262_144), 128 * 129);
        assert_eq!(strata_hip_logits_topk_scratch_ints(262_145), 0);
        assert_eq!(strata_hip_logits_topk_scratch_ints(i32::MAX), 0);
        assert_eq!(strata_hip_logits_topk(f, i32::MAX, 1, im, im, stream), 2005);

        // The GDN delta entries accept only the 128-wide state they update.
        assert_eq!(
            strata_hip_gdn_delta(fm, f, f, f, f, f, fm, 1, 1, 129, stream),
            2004
        );
        assert_eq!(
            strata_hip_gdn_delta_rows(fm, f, 0, 0, 0, 16, f, f, fm, 1, 1, 129, 1, stream),
            2004
        );

        // Capacity and capability queries are non-throwing values (ADR 0060 D4): an invalid Q8_1 shape is 0, not a
        // HipFailure escaping through the C ABI, and every support query answers without launching.
        assert_eq!(strata_hip_q8_1_bytes(0, 1), 0);
        assert_eq!(strata_hip_q8_1_bytes(1, 1), 0); // not a whole 32-value block
        assert_eq!(strata_hip_q8_1_bytes(33, 1), 0);
        assert_eq!(strata_hip_q8_1_bytes(32, 9), 0); // ncols past 8
        assert_eq!(strata_hip_q8_1_bytes(32, 1), 36);
        assert_eq!(strata_hip_q8_1_bytes(32, 8), 8 * 36);
        assert_eq!(strata_hip_mmvq_supported(8), 1);
        assert_eq!(strata_hip_mmvq_supported(999), 0);
        assert_eq!(strata_hip_mmvq_ids_supported(8), 1);
        assert_eq!(strata_hip_mmvq_ids_supported(999), 0);
        assert_eq!(strata_hip_grouped_supported(2), 1);
        assert_eq!(strata_hip_grouped_supported(999), 0);
        assert_eq!(strata_hip_group_max_tiles(1, 1), 2);
        assert_eq!(strata_hip_group_max_tiles(0, 1), 0);
        assert_eq!(strata_hip_dequant_supported(8), 1);
        assert_eq!(strata_hip_dequant_supported(999), 0);
    }
}

// covers S11-R011, ADR 0060 D5: a broadcast activation (x_stride 0) must also carry zero scale stride; otherwise the
// Q8_K / Q8_0 kernels read row `blockIdx.y * xd_stride` scales past a one-row scale buffer.
#[test]
#[allow(unsafe_code)] // direct C ABI boundary test
fn a_broadcast_activation_requires_zero_scale_stride() {
    if !Hip::is_built() {
        return;
    }
    let p = std::ptr::dangling_mut::<u32>() as usize;
    let stream = std::ptr::null_mut();
    let base = TestRowSel {
        rows: 2,
        x_stride: 0,
        xd_stride: 0,
        y_stride: 1,
        eids: std::ptr::dangling::<c_int>(),
        eslot: 0,
        eid_stride: 1,
        per_expert: 0,
        eptrs: std::ptr::null(),
    };
    let mut bad = base;
    bad.xd_stride = 2;
    // SAFETY: every call below is rejected by the broadcast-stride guard before a launch or pointer dereference; the
    // declarations match hip/kernels.hip and hip/stub.c and the pointers are dangling values never dereferenced.
    unsafe {
        for ty in [10, 12, 14] {
            for (sel1, sel2) in [(bad, base), (base, bad)] {
                assert_eq!(
                    strata_hip_matvec_q8k_pair_rows(
                        ty,
                        p as *const u8,
                        p as *const u8,
                        p as *const f32,
                        p as *const i8,
                        p as *mut f32,
                        p as *mut f32,
                        256,
                        1,
                        (&raw const sel1).cast(),
                        (&raw const sel2).cast(),
                        stream,
                    ),
                    2006,
                    "pair kind {ty}: sel1.xd_stride {}, sel2.xd_stride {}",
                    sel1.xd_stride,
                    sel2.xd_stride
                );
            }
        }
        // The single-row forms have the same broadcast stride contract.
        assert_eq!(
            strata_hip_matvec_q8k_rows(
                12,
                p as *const u8,
                p as *const f32,
                p as *const i8,
                p as *mut f32,
                256,
                1,
                (&raw const bad).cast(),
                stream,
            ),
            2006
        );
        assert_eq!(
            strata_hip_matvec_q80act_rows(
                42,
                p as *const u8,
                p as *const u16,
                p as *const i8,
                p as *mut f32,
                256,
                1,
                (&raw const bad).cast(),
                stream,
            ),
            2006
        );
        assert_eq!(
            strata_hip_matvec_q8_0_rows(
                p as *const u8,
                p as *const u16,
                p as *const i8,
                p as *mut f32,
                256,
                1,
                (&raw const bad).cast(),
                stream,
            ),
            2006
        );
    }
}

// covers S11-R011, ADR 0060 D5: the C wrapper checks the Q8_1 activation product fits int before multiplying; the old
// size_t-only product_fits passed for 2147483616 x 2 while the signed int product wrapped to -64 and native validation
// returned kPositive instead of kOverflow.
#[test]
#[allow(unsafe_code)] // direct C ABI boundary test
fn quantize_q8_1_rejects_a_wrapping_int_product() {
    if !Hip::is_built() {
        return;
    }
    let p = std::ptr::dangling_mut::<u32>() as usize;
    let n_in = 2_147_483_616; // largest positive multiple of 32 below i32::MAX
    assert_eq!(n_in % 32, 0);
    assert!(i64::from(n_in) * 2 > i64::from(i32::MAX));
    // SAFETY: the product check returns overflow before the multiplication, pointer dereference, device query or launch;
    // the pointers are dangling aligned addresses and the stream is null, never used by the rejected call.
    unsafe {
        assert_eq!(
            strata_hip_quantize_q8_1(
                p as *const f32,
                p as *mut c_void,
                n_in,
                2,
                std::ptr::null_mut(),
            ),
            2005
        );
        assert_eq!(
            strata_hip_quantize_q8_1(
                p as *const f32,
                p as *mut c_void,
                n_in,
                8,
                std::ptr::null_mut(),
            ),
            2005
        );
    }
}

// covers S11-R011, ADR 0060 D5: extreme n_out is refused before the native helpers can launch a quantise kernel.
#[test]
#[allow(unsafe_code)] // direct C ABI boundary test
fn mmvq_f32_and_ids_refuse_extreme_n_out_before_quantize() {
    if !Hip::is_built() {
        return;
    }
    let p = std::ptr::dangling_mut::<u32>() as usize;
    // SAFETY: the new launch-ceiling guards return 2005 before any pointer dereference, stream read or native call;
    // the null stream is never used by the rejected calls.
    unsafe {
        assert_eq!(
            strata_hip_mmvq_f32(
                16,
                p as *const c_void,
                p as *const f32,
                p as *mut c_void,
                p as *mut f32,
                256,
                i32::MAX,
                1,
                std::ptr::null_mut(),
            ),
            2005
        );
        assert_eq!(
            strata_hip_mmvq_ids_f32(
                16,
                p as *const c_void,
                p as *const f32,
                1,
                p as *mut c_void,
                p as *const i32,
                1,
                0,
                p as *mut f32,
                256,
                i32::MAX,
                1,
                1,
                std::ptr::null_mut(),
            ),
            2005
        );
        // An unsupported kind still proves the pre check is before the native dispatch.
        assert_eq!(
            strata_hip_mmvq_pre(
                999,
                p as *const c_void,
                p as *const c_void,
                p as *mut f32,
                256,
                i32::MAX,
                1,
                std::ptr::null_mut(),
            ),
            2005
        );
    }
}

const FAKE_HIP_SHIM: &str = r#"#include <cstdio>
#include <cstdlib>
typedef unsigned int u32;
typedef struct { u32 x, y, z; } dim3;
static void mark() {
    const char* path = std::getenv("STRATA_MAIN_GRID_MARKER");
    if (path != nullptr) {
        std::FILE* f = std::fopen(path, "ab");
        if (f != nullptr) std::fclose(f);
    }
}
extern "C" {
int __hipPushCallConfiguration(dim3, dim3, unsigned long, void*) { mark(); return 0; }
int __hipPopCallConfiguration(dim3* g, dim3* b, unsigned long* smem, void** stream) {
    mark();
    *g = dim3{1, 1, 1};
    *b = dim3{1, 1, 1};
    *smem = 0;
    *stream = nullptr;
    return 0;
}
int hipLaunchKernel(const void*, dim3, dim3, void**, unsigned long, void*) { mark(); return 0; }
int hipGetLastError(void) { mark(); return 0; }
}
"#;

fn grid_temp_dir(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "strata-main-grid-{tag}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&path).expect("temp directory");
    path
}

fn grid_rocm_include() -> Option<std::path::PathBuf> {
    let root = std::env::var_os("ROCM_PATH")
        .or_else(|| std::env::var_os("HIP_PATH"))
        .map_or_else(
            || std::path::PathBuf::from("/opt/rocm"),
            std::path::PathBuf::from,
        );
    let include = root.join("include");
    include
        .join("hip/hip_runtime.h")
        .exists()
        .then_some(include)
}

fn build_fake_hip(tag: &str) -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    let Some(include) = grid_rocm_include() else {
        eprintln!("SKIP: ROCm HIP headers absent");
        return None;
    };
    let dir = grid_temp_dir(tag);
    let source = dir.join("fakehip.cpp");
    let lib = dir.join("libfakehip.so");
    std::fs::write(&source, FAKE_HIP_SHIM).expect("write fake HIP shim");
    let compile = std::process::Command::new("c++")
        .args(["-shared", "-fPIC", "-O0", "-std=c++17"])
        .arg("-I")
        .arg(&include)
        .arg(&source)
        .arg("-o")
        .arg(&lib)
        .output();
    let compile = match compile {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("SKIP: no host c++ compiler");
            let _ = std::fs::remove_dir_all(&dir);
            return None;
        }
        Err(e) => panic!("cannot run c++: {e}"),
    };
    assert!(
        compile.status.success(),
        "fake HIP shim did not compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    Some((dir, lib))
}

fn spawn_grid_child(test: &str, case: &str, env: &[(&str, String)]) {
    let mut cmd = std::process::Command::new(std::env::current_exe().expect("test binary path"));
    cmd.args(["--exact", test, "--nocapture", "--test-threads=1"]);
    cmd.env("STRATA_MAIN_GRID_CHILD_CASE", case);
    for (key, value) in env {
        cmd.env(key, value);
    }
    let out = cmd.output().expect("spawn child test process");
    assert!(
        out.status.success(),
        "child {test} ({case}) failed with {:?}\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
#[allow(unsafe_code)] // direct C ABI child used by the fake-backend regression
fn grid_fault_child() {
    let Some(case) = std::env::var("STRATA_MAIN_GRID_CHILD_CASE").ok() else {
        return;
    };
    if !Hip::is_built() {
        return;
    }
    let p = std::ptr::dangling_mut::<u32>() as usize;
    let c = p as *const c_void;
    let f = p as *const f32;
    let fm = p as *mut f32;
    let im = p as *const i32;
    let stream = std::ptr::dangling_mut::<u32>().cast::<c_void>();
    // SAFETY: the fake HIP shim intercepts any device call on the old path; on the new path the launch-ceiling guard
    // returns 2005 before any dereference or device query. All pointers are aligned dangling values.
    let code = unsafe {
        match case.as_str() {
            "mmvq_pre" => strata_hip_mmvq_pre(16, c, c, fm, 256, i32::MAX, 1, stream),
            "mmvq_f32" => {
                strata_hip_mmvq_f32(16, c, f, p as *mut c_void, fm, 256, i32::MAX, 1, stream)
            }
            "mmvq_ids" => strata_hip_mmvq_ids_f32(
                16,
                c,
                f,
                1,
                p as *mut c_void,
                im,
                1,
                0,
                fm,
                256,
                i32::MAX,
                1,
                1,
                stream,
            ),
            "grouped_plus3" => strata_hip_mmvq_grouped(
                2,
                c,
                std::ptr::null(),
                1,
                c,
                1,
                fm,
                256,
                i32::MAX,
                im,
                c,
                im,
                1,
                stream,
            ),
            "grouped_plus15" => strata_hip_mmvq_grouped(
                2,
                c,
                std::ptr::null(),
                1,
                c,
                1,
                fm,
                256,
                i32::MAX - 14,
                im,
                c,
                im,
                1,
                stream,
            ),
            "grouped_plus63" => strata_hip_mmvq_grouped(
                14,
                c,
                std::ptr::null(),
                1,
                c,
                1,
                fm,
                256,
                i32::MAX - 62,
                im,
                c,
                im,
                1,
                stream,
            ),
            "hc_int_max" => strata_hip_hc_up_silu_q80(f, 32, 1.0, c, fm, i32::MAX, stream),
            "hc_spare" => strata_hip_hc_up_silu_q80(f, 32, 1.0, c, fm, 2_147_483_616, stream),
            "group_build_oversize" => strata_hip_group_build(
                im,
                65_537,
                1,
                p as *mut i32,
                p as *mut c_void,
                p as *mut i32,
                stream,
            ),
            other => panic!("unknown grid child case {other}"),
        }
    };
    assert_eq!(
        code,
        if case == "group_build_oversize" {
            2004
        } else {
            2005
        },
        "case {case} must return the expected validation code"
    );
    if let Some(marker) = std::env::var_os("STRATA_MAIN_GRID_MARKER") {
        assert!(
            !std::path::Path::new(&marker).exists(),
            "case {case} called into the fake HIP backend before rejecting the shape"
        );
    }
}

// covers S11-R011, ADR 0060 D5: IQ grid ceilings, grouped +3/+15/+63 rounding and the duplicate HC path reject
// extreme shapes with 2005 without entering the native helper or launching (the fake backend would leave a marker).
#[test]
fn extreme_grid_shapes_are_refused_before_any_launch() {
    if !Hip::is_built() || std::env::var_os("STRATA_MAIN_GRID_CHILD_CASE").is_some() {
        return;
    }
    let Some((dir, lib)) = build_fake_hip("fakehip") else {
        return;
    };
    let preload = lib.to_string_lossy().into_owned();
    for case in [
        "mmvq_pre",
        "mmvq_f32",
        "mmvq_ids",
        "grouped_plus3",
        "grouped_plus15",
        "grouped_plus63",
        "hc_int_max",
        "hc_spare",
        "group_build_oversize",
    ] {
        let marker = dir.join(format!("marker-{case}"));
        spawn_grid_child(
            "grid_fault_child",
            case,
            &[
                ("LD_PRELOAD", preload.clone()),
                (
                    "STRATA_MAIN_GRID_MARKER",
                    marker.to_string_lossy().into_owned(),
                ),
            ],
        );
        assert!(
            !marker.exists(),
            "case {case} called into the fake HIP backend at all"
        );
    }
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
#[allow(unsafe_code)] // direct C ABI child used by the fake-backend regression
fn rowsel_fault_child() {
    let Some(case) = std::env::var("STRATA_MAIN_GRID_CHILD_CASE").ok() else {
        return;
    };
    if !Hip::is_built() {
        return;
    }
    let p = std::ptr::dangling_mut::<u32>() as usize;
    let f = p as *const f32;
    let fm = p as *mut f32;
    let stream = std::ptr::dangling_mut::<u32>().cast::<c_void>();
    let eids = std::ptr::dangling::<c_int>();
    let table = p as *const *const u8;
    let base_sel = |x_stride: c_int, xd_stride: c_int, per_expert: usize| TestRowSel {
        rows: 2,
        x_stride,
        xd_stride,
        y_stride: 1,
        eids,
        eslot: 0,
        eid_stride: 1,
        per_expert,
        eptrs: std::ptr::null(),
    };
    let with_case = |mut s: TestRowSel, min_per_expert: usize| {
        match case.as_str() {
            "slot_eq_stride" => {
                s.eid_stride = 2;
                s.eslot = 2;
            }
            "slot_gt_stride" => {
                s.eid_stride = 2;
                s.eslot = 3;
            }
            "zero_stride" => s.eid_stride = 0,
            "neg_stride" => s.eid_stride = -1,
            "neg_slot" => {
                s.eid_stride = 2;
                s.eslot = -1;
            }
            "zero_per_expert" => s.per_expert = 0,
            "short_per_expert" => s.per_expert = min_per_expert - 1,
            "zero_per_expert_table" => {
                s.per_expert = 0;
                s.eptrs = table;
            }
            other => panic!("unknown rowsel child case {other}"),
        }
        s
    };
    let expect = |name: &str, code: c_int| {
        assert_eq!(
            code, 2006,
            "case {case}/{name} must return kStride before launching"
        );
    };
    // SAFETY: the fake HIP shim intercepts any launch on the old path (and no kernel runs on the new path); every
    // pointer is an aligned dangling value and every invalid field is rejected before a dereference or device query.
    unsafe {
        let s = with_case(base_sel(256, 1, 144), 144);
        expect(
            "q8k",
            strata_hip_matvec_q8k_rows(
                12,
                p as *const u8,
                f,
                p as *const i8,
                fm,
                256,
                1,
                (&raw const s).cast(),
                stream,
            ),
        );
        let good = base_sel(0, 0, 144);
        let bad = with_case(good, 144);
        expect(
            "q8k_pair_1",
            strata_hip_matvec_q8k_pair_rows(
                12,
                p as *const u8,
                p as *const u8,
                f,
                p as *const i8,
                fm,
                fm,
                256,
                1,
                (&raw const bad).cast(),
                (&raw const good).cast(),
                stream,
            ),
        );
        let bad = with_case(good, 144);
        expect(
            "q8k_pair_2",
            strata_hip_matvec_q8k_pair_rows(
                12,
                p as *const u8,
                p as *const u8,
                f,
                p as *const i8,
                fm,
                fm,
                256,
                1,
                (&raw const good).cast(),
                (&raw const bad).cast(),
                stream,
            ),
        );
        let s = with_case(base_sel(32, 1, 18), 18);
        expect(
            "q80act",
            strata_hip_matvec_q80act_rows(
                42,
                p as *const u8,
                p as *const u16,
                p as *const i8,
                fm,
                32,
                1,
                (&raw const s).cast(),
                stream,
            ),
        );
        let s = with_case(base_sel(32, 1, 34), 34);
        expect(
            "q8_0",
            strata_hip_matvec_q8_0_rows(
                p as *const u8,
                p as *const u16,
                p as *const i8,
                fm,
                32,
                1,
                (&raw const s).cast(),
                stream,
            ),
        );
        let s = with_case(base_sel(32, 0, 128), 128);
        expect(
            "f32",
            strata_hip_matvec_f32_rows(f, f, fm, 32, 1, (&raw const s).cast(), stream),
        );
        let s = with_case(base_sel(32, 0, 64), 64);
        expect(
            "f16",
            strata_hip_matvec_f16_rows(
                p as *const u16,
                f,
                fm,
                32,
                1,
                (&raw const s).cast(),
                stream,
            ),
        );
        let s = with_case(base_sel(32, 0, 64), 64);
        expect(
            "bf16",
            strata_hip_matvec_bf16_rows(
                p as *const u16,
                f,
                fm,
                32,
                1,
                (&raw const s).cast(),
                stream,
            ),
        );
    }
    if let Some(marker) = std::env::var_os("STRATA_MAIN_GRID_MARKER") {
        assert!(
            !std::path::Path::new(&marker).exists(),
            "case {case} called into the fake HIP backend before rejecting the RowSel fields"
        );
    }
}

// covers S11-R011, ADR 0060 D5: every RowSel launch helper rejects a slot outside the id stride, a negative stride or
// slot, and a zero or shape-short per_expert before any launch (the fake backend would leave a marker).
#[test]
fn rowsel_expert_fields_are_refused_before_any_launch() {
    if !Hip::is_built() || std::env::var_os("STRATA_MAIN_GRID_CHILD_CASE").is_some() {
        return;
    }
    let Some((dir, lib)) = build_fake_hip("rowselfault") else {
        return;
    };
    let preload = lib.to_string_lossy().into_owned();
    for case in [
        "slot_eq_stride",
        "slot_gt_stride",
        "zero_stride",
        "neg_stride",
        "neg_slot",
        "zero_per_expert",
        "short_per_expert",
        "zero_per_expert_table",
    ] {
        let marker = dir.join(format!("marker-rowsel-{case}"));
        spawn_grid_child(
            "rowsel_fault_child",
            case,
            &[
                ("LD_PRELOAD", preload.clone()),
                (
                    "STRATA_MAIN_GRID_MARKER",
                    marker.to_string_lossy().into_owned(),
                ),
            ],
        );
        assert!(
            !marker.exists(),
            "case {case} called into the fake HIP backend at all"
        );
    }
    let _ = std::fs::remove_dir_all(dir);
}
