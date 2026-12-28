//! ADR 0060 D5: short buffers, bad shapes and extreme integers at the safe public wrappers must become `HipError::Invalid`
//! before a launch can touch memory outside an allocation. Runs on the device when one is available; `STRATA_TEST_HIP=0`
//! skips it. C-entry checks are covered by their own package.
#![allow(missing_docs, clippy::expect_used, clippy::unwrap_used)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

mod common;
use common::hip_or_skip;
use strata_gguf::GgmlType;
use strata_hip::{Buffer, Hip, HipError, KvSide, RouteCounts, RowSel, RowsAct};

fn refused(r: Result<(), HipError>) -> bool {
    matches!(r, Err(HipError::Invalid(_)))
}

fn zeros(hip: &Hip, bytes: usize) -> Buffer {
    hip.buffer(&vec![0u8; bytes]).unwrap()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

// covers ADR 0060 D5: host tokens are checked against the actual table row count before upload or gather
#[test]
fn embed_checks_host_tokens_against_the_table_and_gathers_boundaries() {
    let Some(hip) = hip_or_skip() else { return };
    let (e, rows) = (4usize, 2usize);
    let table_data: Vec<f32> = (1..=8).map(|v| v as f32).collect();
    let table = hip.buffer(&f32_bytes(&table_data)).unwrap();
    // valid boundary ids 0 and row_count - 1
    let tokens = [0i32, 1i32];
    let staging = zeros(&hip, tokens.len() * 4);
    let out = zeros(&hip, tokens.len() * e * 4);
    hip.embed(GgmlType::F32, &table, &tokens, &staging, &out, e)
        .expect("boundary token ids are inside the table");
    hip.sync().unwrap();
    assert_eq!(
        hip.download(&staging, tokens.len() * 4).unwrap(),
        tokens
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect::<Vec<u8>>(),
        "the exact validated id bytes were uploaded"
    );
    assert_eq!(
        hip.download_f32(&out, tokens.len() * e).unwrap(),
        table_data,
        "row 0 and row_count - 1 were gathered"
    );

    // negative, == row_count and past-row ids are refused before upload or gather: both buffers keep their sentinel
    for bad in [
        vec![-1i32],
        vec![rows as i32],
        vec![i32::MAX],
        vec![0, rows as i32],
    ] {
        let n = bad.len();
        let st = hip.buffer(&vec![0xA5u8; n * 4]).unwrap();
        let o = hip.buffer(&vec![0x5Au8; n * e * 4]).unwrap();
        assert!(
            refused(hip.embed(GgmlType::F32, &table, &bad, &st, &o, e)),
            "ids {bad:?}"
        );
        assert_eq!(
            hip.download(&st, n * 4).unwrap(),
            vec![0xA5u8; n * 4],
            "a rejected embed must not upload its ids ({bad:?})"
        );
        assert_eq!(
            hip.download(&o, n * e * 4).unwrap(),
            vec![0x5Au8; n * e * 4],
            "a rejected embed must not gather ({bad:?})"
        );
    }

    // short host/device buffers are refused
    let ids = [0i32];
    let short_table = zeros(&hip, e * 4 - 4);
    let st1 = zeros(&hip, 4);
    let o1 = zeros(&hip, e * 4);
    assert!(refused(hip.embed(
        GgmlType::F32,
        &short_table,
        &ids,
        &st1,
        &o1,
        e
    )));
    assert!(refused(hip.embed(
        GgmlType::F32,
        &table,
        &ids,
        &zeros(&hip, 3),
        &o1,
        e
    )));
    assert!(refused(hip.embed(
        GgmlType::F32,
        &table,
        &ids,
        &st1,
        &zeros(&hip, e * 4 - 4),
        e
    )));
    // a short pinned host staging buffer, and a host buffer in general, cannot stage the device token list
    let short_host = hip.buffer_host_uninit(3).unwrap();
    assert!(refused(hip.embed(
        GgmlType::F32,
        &table,
        &ids,
        &short_host,
        &o1,
        e
    )));
    let full_host = hip.buffer_host_uninit(4).unwrap();
    assert!(refused(hip.embed(
        GgmlType::F32,
        &table,
        &ids,
        &full_host,
        &o1,
        e
    )));
    // no tokens is a bad shape, not an unchecked launch
    assert!(refused(hip.embed(GgmlType::F32, &table, &[], &st1, &o1, e)));
    // Q8_0 rows are whole 32-value blocks; a partial block is a bad shape, not a partial gather
    let qtable = zeros(&hip, 34 * rows);
    assert!(refused(hip.embed(
        GgmlType::Q8_0,
        &qtable,
        &[0],
        &st1,
        &o1,
        e + 1
    )));
    // extreme widths must not wrap the size arithmetic
    assert!(refused(hip.embed(
        GgmlType::F32,
        &table,
        &ids,
        &st1,
        &o1,
        usize::MAX
    )));
}

// covers ADR 0060 D5: the pair launch is the routed, broadcast one-activation-row form
#[test]
fn q8k_pair_rows_requires_broadcast_activation_and_matching_selections() {
    let Some(hip) = hip_or_skip() else { return };
    let (n_in, n_out) = (256usize, 1usize);
    // one Q4_K block (144 bytes) per matrix, one Q8_K activation row (4 scale bytes, 256 quants)
    let (w1, w2) = (zeros(&hip, 144), zeros(&hip, 144));
    let (xd, xq) = (zeros(&hip, 4), zeros(&hip, 256));
    let (y1, y2) = (zeros(&hip, 4), zeros(&hip, 4));
    let ids = zeros(&hip, 8);
    // SAFETY: `ids` holds two zero i32 entries (expert 0) for the one-expert 144-byte weight buffers.
    let ok = unsafe { RowSel::rows(1, 0, 0, 1).with_experts(&ids, 0, 1, 144) };
    // SAFETY: `ok` carries the checked zero id for the live weights and the activation/output buffers are sized.
    unsafe {
        hip.matvec_q8k_pair_rows(
            GgmlType::Q4K,
            (&w1, &w2),
            (&xd, &xq),
            (&y1, &y2),
            n_in,
            n_out,
            (&ok, &ok),
        )
        .expect("broadcast pair");
    }
    let call = |xd: &Buffer, xq: &Buffer, y1: &Buffer, y2: &Buffer, a: &RowSel, b: &RowSel| {
        // SAFETY: each selection built here either satisfies the id/expert contract for the live weights or is
        // rejected by the wrapper's host checks before launch (as are short buffers).
        unsafe {
            hip.matvec_q8k_pair_rows(
                GgmlType::Q4K,
                (&w1, &w2),
                (xd, xq),
                (y1, y2),
                n_in,
                n_out,
                (a, b),
            )
        }
    };
    // x_stride and xd_stride must both be 0 (the C broadcast contract, also rejected by its xd_stride guard)
    // SAFETY: `ids` holds two zero entries (expert 0) for the one-expert weights.
    let bad_x = unsafe { RowSel::rows(1, n_in, 0, 1).with_experts(&ids, 0, 1, 144) };
    // SAFETY: `ids` holds two zero entries (expert 0) for the one-expert weights.
    let bad_xd = unsafe { RowSel::rows(1, 0, 1, 1).with_experts(&ids, 0, 1, 144) };
    assert!(refused(call(&xd, &xq, &y1, &y2, &bad_x, &ok)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &ok, &bad_x)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &bad_xd, &ok)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &ok, &bad_xd)));
    // both selections must have the same positive row count and expert ids
    // SAFETY: `ids` holds the two zero expert entries the two rows read.
    let two = unsafe { RowSel::rows(2, 0, 0, 1).with_experts(&ids, 0, 1, 144) };
    assert!(refused(call(&xd, &xq, &y1, &y2, &two, &ok)));
    let plain = RowSel::rows(1, 0, 0, 1);
    assert!(refused(call(&xd, &xq, &y1, &y2, &plain, &ok)));
    // ids require 1 <= id_stride and slot < id_stride, and a stride-per-expert selection must fit
    // need.weights <= per_expert <= each weight buffer, checked for both selections separately.
    // SAFETY: the malformed-stride selections are refused before launch; `ids` is a live 8-byte buffer.
    let zero_stride = unsafe { RowSel::rows(1, 0, 0, 1).with_experts(&ids, 0, 0, 144) };
    // SAFETY: the slot outside the stride is refused before launch.
    let bad_slot = unsafe { RowSel::rows(1, 0, 0, 1).with_experts(&ids, 1, 1, 144) };
    // SAFETY: `per_expert` below one expert is refused before launch.
    let short_per = unsafe { RowSel::rows(1, 0, 0, 1).with_experts(&ids, 0, 1, 143) };
    // SAFETY: `per_expert` past the 144-byte weight buffers is refused before launch.
    let long_per = unsafe { RowSel::rows(1, 0, 0, 1).with_experts(&ids, 0, 1, 145) };
    assert!(refused(call(&xd, &xq, &y1, &y2, &zero_stride, &ok)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &ok, &zero_stride)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &bad_slot, &ok)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &ok, &bad_slot)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &short_per, &ok)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &ok, &short_per)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &long_per, &ok)));
    assert!(refused(call(&xd, &xq, &y1, &y2, &ok, &long_per)));
    // short activation or output buffers
    assert!(refused(call(&zeros(&hip, 3), &xq, &y1, &y2, &ok, &ok)));
    assert!(refused(call(
        &xd,
        &zeros(&hip, n_in - 1),
        &y1,
        &y2,
        &ok,
        &ok
    )));
    assert!(refused(call(&xd, &xq, &zeros(&hip, 3), &y2, &ok, &ok)));
}

// covers ADR 0060 D5
#[test]
fn rms_norm_and_its_row_form_check_every_buffer() {
    let Some(hip) = hip_or_skip() else { return };
    let n = 8usize;
    for fast in [false, true] {
        hip.set_fast_matvec(fast);
        let (x, w, out) = (zeros(&hip, n * 4), zeros(&hip, n * 4), zeros(&hip, n * 4));
        hip.rms_norm(&x, &w, n, 1e-6, &out)
            .expect("well-sized rms_norm");
        for (name, x, w, out) in [
            (
                "input",
                zeros(&hip, n * 4 - 4),
                zeros(&hip, n * 4),
                zeros(&hip, n * 4),
            ),
            (
                "weight",
                zeros(&hip, n * 4),
                zeros(&hip, n * 4 - 4),
                zeros(&hip, n * 4),
            ),
            (
                "output",
                zeros(&hip, n * 4),
                zeros(&hip, n * 4),
                zeros(&hip, n * 4 - 4),
            ),
        ] {
            let r = hip.rms_norm(&x, &w, n, 1e-6, &out);
            assert!(refused(r), "rms_norm {name} (fast: {fast})");
        }
        let rows = 3usize;
        let (xr, outr) = (zeros(&hip, rows * n * 4), zeros(&hip, rows * n * 4));
        hip.rms_norm_rows(&xr, &w, n, 1e-6, &outr, rows)
            .expect("well-sized rms_norm_rows");
        assert!(refused(hip.rms_norm_rows(&x, &w, n, 1e-6, &outr, rows)));
        assert!(refused(hip.rms_norm_rows(
            &xr,
            &zeros(&hip, n * 4 - 4),
            n,
            1e-6,
            &outr,
            rows
        )));
        assert!(refused(hip.rms_norm_rows(&xr, &w, n, 1e-6, &out, rows)));
    }
}

// covers ADR 0060 D5
#[test]
fn routers_check_logits_probabilities_ids_and_weights() {
    let Some(hip) = hip_or_skip() else { return };
    let (n, k) = (8usize, 2usize);
    for fast in [false, true] {
        hip.set_fast_matvec(fast);
        let (logits, probs, ids, wts) = (
            zeros(&hip, n * 4),
            zeros(&hip, n * 4),
            zeros(&hip, k * 4),
            zeros(&hip, k * 4),
        );
        hip.router(&logits, n, k, true, &probs, &ids, &wts)
            .expect("well-sized router");
        for (name, logits, probs, ids, wts) in [
            (
                "logits",
                zeros(&hip, n * 4 - 4),
                zeros(&hip, n * 4),
                zeros(&hip, k * 4),
                zeros(&hip, k * 4),
            ),
            (
                "probabilities",
                zeros(&hip, n * 4),
                zeros(&hip, n * 4 - 4),
                zeros(&hip, k * 4),
                zeros(&hip, k * 4),
            ),
            (
                "ids",
                zeros(&hip, n * 4),
                zeros(&hip, n * 4),
                zeros(&hip, k * 4 - 4),
                zeros(&hip, k * 4),
            ),
            (
                "weights",
                zeros(&hip, n * 4),
                zeros(&hip, n * 4),
                zeros(&hip, k * 4),
                zeros(&hip, k * 4 - 4),
            ),
        ] {
            let r = hip.router(&logits, n, k, true, &probs, &ids, &wts);
            assert!(refused(r), "router {name} (fast: {fast})");
        }
        let rows = 2usize;
        let (lr, pr, ir, wr) = (
            zeros(&hip, rows * n * 4),
            zeros(&hip, rows * n * 4),
            zeros(&hip, rows * k * 4),
            zeros(&hip, rows * k * 4),
        );
        hip.router_rows(&lr, n, k, true, &pr, &ir, &wr, rows)
            .expect("well-sized router_rows");
        assert!(refused(
            hip.router_rows(&logits, n, k, true, &pr, &ir, &wr, rows)
        ));
        assert!(refused(
            hip.router_rows(&lr, n, k, true, &probs, &ir, &wr, rows)
        ));
        assert!(refused(
            hip.router_rows(&lr, n, k, true, &pr, &ids, &wr, rows)
        ));
        assert!(refused(
            hip.router_rows(&lr, n, k, true, &pr, &ir, &wts, rows)
        ));
    }
    hip.set_fast_matvec(false);
    // deepseek2 router: logits, optional bias, ids and weights
    let rows = 2usize;
    let (logits, bias, ids, wts) = (
        zeros(&hip, rows * n * 4),
        zeros(&hip, n * 4),
        zeros(&hip, rows * k * 4),
        zeros(&hip, rows * k * 4),
    );
    hip.route_ds2(
        &logits,
        Some(&bias),
        n,
        k,
        true,
        (1, 1),
        true,
        1.0,
        &ids,
        &wts,
        rows,
    )
    .expect("well-sized route_ds2");
    assert!(refused(hip.route_ds2(
        &zeros(&hip, rows * n * 4 - 4),
        Some(&bias),
        n,
        k,
        true,
        (1, 1),
        true,
        1.0,
        &ids,
        &wts,
        rows,
    )));
    assert!(refused(hip.route_ds2(
        &logits,
        Some(&zeros(&hip, n * 4 - 4)),
        n,
        k,
        true,
        (1, 1),
        true,
        1.0,
        &ids,
        &wts,
        rows,
    )));
    assert!(refused(hip.route_ds2(
        &logits,
        Some(&bias),
        n,
        k,
        true,
        (1, 1),
        true,
        1.0,
        &zeros(&hip, rows * k * 4 - 4),
        &wts,
        rows,
    )));
    assert!(refused(hip.route_ds2(
        &logits,
        Some(&bias),
        n,
        k,
        true,
        (1, 1),
        true,
        1.0,
        &ids,
        &zeros(&hip, rows * k * 4 - 4),
        rows,
    )));
}

// covers ADR 0060 D5
#[test]
fn elementwise_and_reduction_wrappers_check_their_buffers() {
    let Some(hip) = hip_or_skip() else { return };
    let n = 8usize;
    let (a, b, c) = (zeros(&hip, n * 4), zeros(&hip, n * 4), zeros(&hip, n * 4));
    let short = zeros(&hip, n * 4 - 4);
    // silu_mul and its in-place scaling sibling
    hip.silu_mul(&a, &b, n).expect("well-sized silu_mul");
    assert!(refused(hip.silu_mul(&short, &b, n)));
    assert!(refused(hip.silu_mul(&a, &short, n)));
    hip.silu_scale(&a, n, 1.0).expect("well-sized silu_scale");
    assert!(refused(hip.silu_scale(&short, n, 1.0)));
    hip.gelu_mul(&a, &b, n).expect("well-sized gelu_mul");
    assert!(refused(hip.gelu_mul(&short, &b, n)));
    assert!(refused(hip.gelu_mul(&a, &short, n)));
    // argmax reads n values and writes one i32
    hip.argmax(&a, n, &c).expect("well-sized argmax");
    assert!(refused(hip.argmax(&short, n, &c)));
    assert!(refused(hip.argmax(&a, n, &zeros(&hip, 3))));
    // the closely related elementwise launches
    hip.fill_zero(&a, n).expect("well-sized fill_zero");
    assert!(refused(hip.fill_zero(&short, n)));
    hip.add_inplace(&a, &b, n).expect("well-sized add_inplace");
    assert!(refused(hip.add_inplace(&short, &b, n)));
    assert!(refused(hip.add_inplace(&a, &short, n)));
    hip.scale_all(&a, 2.0, n).expect("well-sized scale_all");
    assert!(refused(hip.scale_all(&short, 2.0, n)));
    hip.relu_sq(&a, n).expect("well-sized relu_sq");
    assert!(refused(hip.relu_sq(&short, n)));
    hip.axpy_weight(&a, &b, 0.5, n)
        .expect("well-sized axpy_weight");
    assert!(refused(hip.axpy_weight(&short, &b, 0.5, n)));
    assert!(refused(hip.axpy_weight(&a, &short, 0.5, n)));
    // extreme counts must not wrap the byte arithmetic
    assert!(refused(hip.silu_mul(&a, &b, usize::MAX)));
    assert!(refused(hip.argmax(&a, usize::MAX, &c)));
    assert!(refused(hip.fill_zero(&a, usize::MAX)));
}

// covers ADR 0060 D5
#[test]
fn delta_rule_wrappers_accept_128_and_refuse_wider_heads() {
    let Some(hip) = hip_or_skip() else { return };
    for hd in [128usize, 129, 256] {
        let stride = 3 * hd;
        let qkv = zeros(&hip, stride * 4);
        let state = zeros(&hip, hd * hd * 4);
        let (g, beta, out) = (zeros(&hip, 4), zeros(&hip, 4), zeros(&hip, hd * 4));
        let at = hip.gdn_delta_at(
            &state,
            &qkv,
            0,
            hd * 4,
            2 * hd * 4,
            &g,
            &beta,
            &out,
            1,
            1,
            hd,
        );
        let rows = hip.gdn_delta_rows(
            &state,
            &qkv,
            (0, hd, 2 * hd),
            stride,
            &g,
            &beta,
            &out,
            1,
            1,
            hd,
            1,
        );
        if hd == 128 {
            at.expect("128-wide delta_at");
            rows.expect("128-wide delta_rows");
        } else {
            assert!(refused(at), "gdn_delta_at head {hd}");
            assert!(refused(rows), "gdn_delta_rows head {hd}");
        }
    }
    // an extreme width is refused rather than truncated or multiplied into an overflow
    let any = zeros(&hip, 4);
    let huge = hip.gdn_delta_at(&any, &any, 0, 0, 0, &any, &any, &any, 1, 1, usize::MAX);
    assert!(refused(huge));
    let huge_rows = hip.gdn_delta_rows(
        &any,
        &any,
        (0, 0, 0),
        0,
        &any,
        &any,
        &any,
        1,
        1,
        usize::MAX,
        1,
    );
    assert!(refused(huge_rows));
}

// covers ADR 0060 D5
#[test]
fn rotary_and_gate_siblings_check_their_buffers() {
    let Some(hip) = hip_or_skip() else { return };
    let theta = 0.5f32;
    let (heads, hd, rot) = (2usize, 8usize, 8usize);
    let (x, gain, out) = (
        zeros(&hip, heads * hd * 4),
        zeros(&hip, hd * 4),
        zeros(&hip, heads * hd * 4),
    );
    hip.qk_norm_rope(&x, &gain, heads, hd, rot, 1e-6, 0, theta, None, &out)
        .expect("well-sized qk_norm_rope");
    assert!(refused(hip.qk_norm_rope(
        &zeros(&hip, heads * hd * 4 - 4),
        &gain,
        heads,
        hd,
        rot,
        1e-6,
        0,
        theta,
        None,
        &out
    )));
    assert!(refused(hip.qk_norm_rope(
        &x,
        &zeros(&hip, hd * 4 - 4),
        heads,
        hd,
        rot,
        1e-6,
        0,
        theta,
        None,
        &out
    )));
    assert!(refused(hip.qk_norm_rope(
        &x,
        &gain,
        heads,
        hd,
        rot,
        1e-6,
        0,
        theta,
        None,
        &zeros(&hip, heads * hd * 4 - 4)
    )));
    hip.rope(&x, heads, hd, rot, 0, theta, false, &out)
        .expect("well-sized rope");
    assert!(refused(hip.rope(
        &zeros(&hip, heads * hd * 4 - 4),
        heads,
        hd,
        rot,
        0,
        theta,
        false,
        &out
    )));
    // qfull is two halves per head
    let (qfull, q, gate) = (
        zeros(&hip, heads * 2 * hd * 4),
        zeros(&hip, heads * hd * 4),
        zeros(&hip, heads * hd * 4),
    );
    hip.split_qgate(&qfull, &q, &gate, heads, hd)
        .expect("well-sized split_qgate");
    assert!(refused(hip.split_qgate(
        &zeros(&hip, heads * 2 * hd * 4 - 4),
        &q,
        &gate,
        heads,
        hd
    )));
    assert!(refused(hip.split_qgate(
        &qfull,
        &zeros(&hip, heads * hd * 4 - 4),
        &gate,
        heads,
        hd
    )));
    assert!(refused(hip.split_qgate(
        &qfull,
        &q,
        &zeros(&hip, heads * hd * 4 - 4),
        heads,
        hd
    )));
}

// covers ADR 0060 D5: safe route-table builders skip negative/out-of-range ids and refuse a short id buffer
#[test]
fn route_tables_skip_bad_ids_and_refuse_short_ids() {
    let Some(hip) = hip_or_skip() else { return };
    let n_pairs = 4usize;
    let experts = 2usize;
    let ids = [-1i32, 1, 7, 1];
    let ids_dev = hip
        .buffer(
            &ids.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let max_tiles = Hip::group_max_tiles(n_pairs, experts);
    let perm = hip.alloc(n_pairs * 4).unwrap();
    let tiles = hip.alloc(Hip::group_tile_bytes(max_tiles)).unwrap();
    let n_tiles = hip.alloc(4).unwrap();
    hip.group_build(&ids_dev, n_pairs, experts, &perm, &tiles, &n_tiles)
        .expect("out-of-range ids are skipped, not faulted");
    assert_eq!(hip.download_i32(&n_tiles, 1).unwrap(), [1]);
    assert_eq!(hip.download_i32(&perm, 2).unwrap(), [1, 3]);
    let short_ids = hip
        .buffer(
            &[0i32, 0, 0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    assert!(refused(hip.group_build(
        &short_ids, n_pairs, experts, &perm, &tiles, &n_tiles
    )));

    let bucket_tiles = hip.expert_tiles().unwrap();
    hip.bucket_build(&ids_dev, n_pairs, experts, &bucket_tiles)
        .expect("bucket_build skips out-of-range ids");
    assert!(refused(hip.bucket_build(
        &short_ids,
        n_pairs,
        experts,
        &bucket_tiles
    )));

    hip.set_route_counting(true);
    let counts = RouteCounts::new(&hip, 1, 4).unwrap().unwrap();
    let bad_ids = hip
        .buffer(
            &[-1i32, 2, 99, 2]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    counts.note(&hip, 0, &bad_ids, 1, 4).expect("note");
    assert_eq!(counts.take(&hip).unwrap(), [0, 0, 2, 0]);
}

// covers ADR 0060 D5: the device cell-list consumers check the cells buffer length before launching
#[test]
fn cell_lists_check_their_buffer_lengths() {
    let Some(hip) = hip_or_skip() else { return };
    let (nh, nkv, hd) = (1usize, 1usize, 4usize);
    let q = zeros(&hip, nh * hd * 4);
    let kc = hip.kv_cache_buffer(1, nkv, hd, KvSide::Keys).unwrap();
    let vc = hip.kv_cache_buffer(1, nkv, hd, KvSide::Values).unwrap();
    let scores = zeros(&hip, nh * 4);
    let out = zeros(&hip, nh * hd * 4);
    let cells = zeros(&hip, 4);
    let short = zeros(&hip, 3);
    // SAFETY: the accepted call has a live one-entry cells buffer (cell 0) and caches of one cell.
    unsafe {
        hip.attention(
            &q,
            &kc,
            &vc,
            None,
            Some(&cells),
            1,
            nh,
            nkv,
            hd,
            &scores,
            &out,
        )
        .expect("one valid cell");
    }
    // SAFETY: the short cells buffer is refused by the wrapper before any launch reads it.
    assert!(refused(unsafe {
        hip.attention(
            &q,
            &kc,
            &vc,
            None,
            Some(&short),
            1,
            nh,
            nkv,
            hd,
            &scores,
            &out,
        )
    }));

    let rows = 1usize;
    let width = 1usize;
    let q_rows = zeros(&hip, rows * nh * hd * 4);
    let scores_rows = zeros(&hip, rows * nh * width * 4);
    let out_rows = zeros(&hip, rows * nh * hd * 4);
    // SAFETY: `cells` holds the rows * width valid cell index 0 and both caches hold one cell.
    unsafe {
        hip.attention_cell_rows(
            (&q_rows, &kc, &vc),
            None,
            &cells,
            width,
            (nh, nkv, hd),
            &scores_rows,
            &out_rows,
            rows,
        )
        .expect("one valid cell row");
    }
    // SAFETY: the short cells buffer is refused by the wrapper before any launch reads it.
    assert!(refused(unsafe {
        hip.attention_cell_rows(
            (&q_rows, &kc, &vc),
            None,
            &short,
            width,
            (nh, nkv, hd),
            &scores_rows,
            &out_rows,
            rows,
        )
    }));

    let (kl, rp) = (4usize, 2usize);
    let qa = zeros(&hip, nh * kl * 4);
    let qpe = zeros(&hip, nh * rp * 4);
    let lat = zeros(&hip, nh * kl * 4);
    let part = zeros(&hip, Hip::mla_part_floats(1, 1, nh, kl) * 4);
    let kc_mla = hip.kv_cache_buffer(1, 1, kl + rp, KvSide::Keys).unwrap();
    // SAFETY: the accepted call has a live one-entry cells buffer (cell 0) and a one-cell MLA cache.
    unsafe {
        hip.mla_attention_split(
            &qa,
            &qpe,
            &kc_mla,
            (1, 1),
            nh,
            (kl, rp),
            &part,
            &lat,
            1.0,
            Some(&cells),
        )
        .expect("one valid MLA cell");
    }
    // SAFETY: the short cells buffer is refused by the wrapper before any launch reads it.
    assert!(refused(unsafe {
        hip.mla_attention_split(
            &qa,
            &qpe,
            &kc_mla,
            (1, 1),
            nh,
            (kl, rp),
            &part,
            &lat,
            1.0,
            Some(&short),
        )
    }));
}

// covers ADR 0060 D5: the unsafe grouped/bucketed launches still check every host-checkable buffer and table length
#[test]
fn grouped_and_bucketed_host_checks_still_refuse_short_buffers() {
    let Some(hip) = hip_or_skip() else { return };
    let (n_in, n_out) = (256usize, 1usize);
    let w = zeros(&hip, 144);
    let x = zeros(&hip, Hip::q8_1_rows_bytes(n_in, 1));
    let y = zeros(&hip, 4);
    let perm = zeros(&hip, 4);
    let tiles = zeros(&hip, Hip::group_tile_bytes(1));
    let n_tiles = zeros(&hip, 4); // zero tiles: an empty table
    // SAFETY: the empty tile table reads no tile/perm entry; `w` holds one expert and the other buffers match.
    unsafe {
        hip.mmvq_grouped(
            GgmlType::Q4K,
            &w,
            144,
            &x,
            1,
            &y,
            (n_in, n_out),
            (&perm, &tiles, &n_tiles),
            1,
            None,
        )
        .expect("empty grouped table");
    }
    let bad = |perm: &Buffer,
               tiles: &Buffer,
               n_tiles: &Buffer,
               x: &Buffer,
               y: &Buffer,
               w: &Buffer,
               per| {
        // SAFETY: each short buffer is refused by the wrapper's host checks before launch.
        unsafe {
            hip.mmvq_grouped(
                GgmlType::Q4K,
                w,
                per,
                x,
                1,
                y,
                (n_in, n_out),
                (perm, tiles, n_tiles),
                1,
                None,
            )
        }
    };
    assert!(refused(bad(
        &zeros(&hip, 3),
        &tiles,
        &n_tiles,
        &x,
        &y,
        &w,
        144
    )));
    assert!(refused(bad(
        &perm,
        &zeros(&hip, 11),
        &n_tiles,
        &x,
        &y,
        &w,
        144
    )));
    assert!(refused(bad(
        &perm,
        &tiles,
        &zeros(&hip, 3),
        &x,
        &y,
        &w,
        144
    )));
    assert!(refused(bad(
        &perm,
        &tiles,
        &n_tiles,
        &zeros(&hip, Hip::q8_1_rows_bytes(n_in, 1) - 1),
        &y,
        &w,
        144
    )));
    assert!(refused(bad(
        &perm,
        &tiles,
        &n_tiles,
        &x,
        &zeros(&hip, 3),
        &w,
        144
    )));
    assert!(refused(bad(
        &perm,
        &tiles,
        &n_tiles,
        &x,
        &y,
        &zeros(&hip, 143),
        144
    )));
    assert!(refused(bad(&perm, &tiles, &n_tiles, &x, &y, &w, 143)));

    // a non-empty grouped tile table must also launch, not just the empty zero-tile table above
    let ids2 = zeros(&hip, 8); // two pairs for expert 0
    let perm2 = zeros(&hip, 8);
    let tiles2 = zeros(&hip, Hip::group_tile_bytes(2));
    let nt2 = zeros(&hip, 4);
    hip.group_build(&ids2, 2, 1, &perm2, &tiles2, &nt2)
        .expect("non-empty group_build");
    let y2 = hip.buffer(&[0xA5u8; 8]).unwrap();
    // SAFETY: the non-empty tile table was just built by `group_build` for this stream/ids, `w` holds expert 0,
    // `x` is one Q8_1 row selected by `x_div = 2`, and `y2` holds both output rows.
    unsafe {
        hip.mmvq_grouped(
            GgmlType::Q4K,
            &w,
            144,
            &x,
            2,
            &y2,
            (n_in, n_out),
            (&perm2, &tiles2, &nt2),
            2,
            None,
        )
        .expect("non-empty grouped table");
    }
    assert_ne!(
        hip.download(&y2, 8).unwrap(),
        vec![0xA5u8; 8],
        "the grouped launch wrote the real output rows"
    );
    let btiles = hip.expert_tiles().unwrap();
    let ids = zeros(&hip, 4); // one pair for expert 0
    hip.bucket_build(&ids, 1, 1, &btiles).unwrap();
    let xd = zeros(&hip, 4);
    let xq = zeros(&hip, n_in);
    let y_bucket = hip.buffer(&[0xA5u8; 4]).unwrap();
    // SAFETY: `btiles` was just built by `bucket_build` for this stream/ids, and the buffers match the shape.
    unsafe {
        hip.bucket_matvec(
            GgmlType::Q4K,
            &w,
            144,
            &xd,
            &xq,
            &y_bucket,
            n_in,
            n_out,
            1,
            1,
            &btiles,
            None,
        )
        .expect("built bucket table");
    }
    assert_ne!(
        hip.download(&y_bucket, 4).unwrap(),
        vec![0xA5u8; 4],
        "the bucket launch wrote its output row"
    );
    let y = y_bucket;
    let bad_bucket = |xd: &Buffer, xq: &Buffer, y: &Buffer, w: &Buffer, per| {
        // SAFETY: the short buffer is refused by the wrapper's host checks before launch.
        unsafe {
            hip.bucket_matvec(
                GgmlType::Q4K,
                w,
                per,
                xd,
                xq,
                y,
                n_in,
                n_out,
                1,
                1,
                &btiles,
                None,
            )
        }
    };
    assert!(refused(bad_bucket(&zeros(&hip, 3), &xq, &y, &w, 144)));
    assert!(refused(bad_bucket(
        &xd,
        &zeros(&hip, n_in - 1),
        &y,
        &w,
        144
    )));
    assert!(refused(bad_bucket(&xd, &xq, &zeros(&hip, 3), &w, 144)));
    assert!(refused(bad_bucket(&xd, &xq, &y, &zeros(&hip, 143), 144)));
    assert!(refused(bad_bucket(&xd, &xq, &y, &w, 143)));
}

// covers ADR 0060 D5: the unsafe expert-id wrappers check their host-checkable table/buffer lengths
#[test]
fn expert_id_wrappers_check_host_checkable_buffers() {
    let Some(hip) = hip_or_skip() else { return };
    let wts = zeros(&hip, 8 * 4);
    let ids = zeros(&hip, 8 * 4); // ids 0
    let scale = zeros(&hip, 4);
    // SAFETY: the accepted call has zero ids within the one-entry scale table and sized buffers.
    unsafe {
        hip.scale_wts_by_expert(&wts, &ids, &scale, 8)
            .expect("valid scale_wts");
    }
    // SAFETY: each short buffer is refused by the host checks before launch.
    unsafe {
        assert!(refused(hip.scale_wts_by_expert(
            &zeros(&hip, 28),
            &ids,
            &scale,
            8
        )));
        assert!(refused(hip.scale_wts_by_expert(
            &wts,
            &zeros(&hip, 28),
            &scale,
            8
        )));
        assert!(refused(hip.scale_wts_by_expert(
            &wts,
            &ids,
            &zeros(&hip, 3),
            8
        )));
    }

    let (used, nff) = (2usize, 8usize);
    let gu = zeros(&hip, 2 * used * nff * 4);
    let gb = zeros(&hip, nff * 4);
    let ub = zeros(&hip, nff * 4);
    let aid = zeros(&hip, used * 4); // ids 0
    let act = zeros(&hip, used * nff * 4);
    // SAFETY: the accepted calls have zero ids within the one-row bias tables and sized buffers.
    unsafe {
        hip.swiglu_oai_ids(&gu, &gb, &ub, &aid, used, nff, &act)
            .expect("valid swiglu ids");
        hip.swiglu_oai_pairs(&gu, &gu, &gb, &ub, &aid, used, nff, &act)
            .expect("valid swiglu pairs");
    }
    // SAFETY: each short input/output/bias/id/buffer is refused by the host checks before launch.
    unsafe {
        assert!(refused(hip.swiglu_oai_ids(
            &zeros(&hip, 2 * used * nff * 4 - 4),
            &gb,
            &ub,
            &aid,
            used,
            nff,
            &act
        )));
        assert!(refused(hip.swiglu_oai_ids(
            &gu,
            &gb,
            &ub,
            &zeros(&hip, used * 4 - 4),
            used,
            nff,
            &act
        )));
        assert!(refused(hip.swiglu_oai_ids(
            &gu,
            &zeros(&hip, nff * 4 - 4),
            &ub,
            &aid,
            used,
            nff,
            &act
        )));
        assert!(refused(hip.swiglu_oai_ids(
            &gu,
            &gb,
            &zeros(&hip, nff * 4 - 4),
            &aid,
            used,
            nff,
            &act
        )));
        assert!(refused(hip.swiglu_oai_ids(
            &gu,
            &gb,
            &ub,
            &aid,
            used,
            nff,
            &zeros(&hip, used * nff * 4 - 4)
        )));
        assert!(refused(hip.swiglu_oai_pairs(
            &zeros(&hip, used * nff * 4 - 4),
            &gu,
            &gb,
            &ub,
            &aid,
            used,
            nff,
            &act
        )));
        assert!(refused(hip.swiglu_oai_pairs(
            &gu,
            &zeros(&hip, used * nff * 4 - 4),
            &gb,
            &ub,
            &aid,
            used,
            nff,
            &act
        )));
        assert!(refused(hip.swiglu_oai_pairs(
            &gu,
            &gu,
            &zeros(&hip, nff * 4 - 4),
            &ub,
            &aid,
            used,
            nff,
            &act
        )));
        assert!(refused(hip.swiglu_oai_pairs(
            &gu,
            &gu,
            &gb,
            &zeros(&hip, nff * 4 - 4),
            &aid,
            used,
            nff,
            &act
        )));
        assert!(refused(hip.swiglu_oai_pairs(
            &gu,
            &gu,
            &gb,
            &ub,
            &zeros(&hip, used * 4 - 4),
            used,
            nff,
            &act
        )));
        assert!(refused(hip.swiglu_oai_pairs(
            &gu,
            &gu,
            &gb,
            &ub,
            &aid,
            used,
            nff,
            &zeros(&hip, used * nff * 4 - 4)
        )));
    }

    let e = 4usize;
    let dn = zeros(&hip, used * e * 4);
    let bias = zeros(&hip, e * 4);
    let ids_wts = zeros(&hip, 2 * used * 4);
    let mixed = zeros(&hip, e * 4);
    let out = zeros(&hip, e * 4);
    // SAFETY: the accepted call has zero ids within the one-row bias table and sized buffers.
    unsafe {
        hip.moe_combine(&dn, &bias, &ids_wts, &mixed, &out, used, e)
            .expect("valid moe_combine");
    }
    // SAFETY: each short buffer is refused by the host checks before launch.
    unsafe {
        assert!(refused(hip.moe_combine(
            &zeros(&hip, used * e * 4 - 4),
            &bias,
            &ids_wts,
            &mixed,
            &out,
            used,
            e
        )));
        assert!(refused(hip.moe_combine(
            &dn,
            &zeros(&hip, e * 4 - 4),
            &ids_wts,
            &mixed,
            &out,
            used,
            e
        )));
        assert!(refused(hip.moe_combine(
            &dn,
            &bias,
            &zeros(&hip, 2 * used * 4 - 4),
            &mixed,
            &out,
            used,
            e
        )));
        assert!(refused(hip.moe_combine(
            &dn,
            &bias,
            &ids_wts,
            &zeros(&hip, e * 4 - 4),
            &out,
            used,
            e
        )));
        assert!(refused(hip.moe_combine(
            &dn,
            &bias,
            &ids_wts,
            &mixed,
            &zeros(&hip, e * 4 - 4),
            used,
            e
        )));
    }

    let rows = 2usize;
    let dn_rows = zeros(&hip, rows * used * e * 4);
    let ids_rows = zeros(&hip, rows * used * 4);
    let wts_rows = zeros(&hip, rows * used * 4);
    let mixed_rows = zeros(&hip, rows * e * 4);
    let out_rows = zeros(&hip, rows * e * 4);
    // SAFETY: the accepted call has zero ids within the one-row bias table and sized row buffers.
    unsafe {
        hip.moe_combine_rows(
            &dn_rows,
            &bias,
            &ids_rows,
            &wts_rows,
            &mixed_rows,
            &out_rows,
            used,
            e,
            rows,
        )
        .expect("valid moe_combine_rows");
    }
    // SAFETY: each short buffer is refused by the host checks before launch.
    unsafe {
        assert!(refused(hip.moe_combine_rows(
            &zeros(&hip, rows * used * e * 4 - 4),
            &bias,
            &ids_rows,
            &wts_rows,
            &mixed_rows,
            &out_rows,
            used,
            e,
            rows
        )));
        assert!(refused(hip.moe_combine_rows(
            &dn_rows,
            &zeros(&hip, e * 4 - 4),
            &ids_rows,
            &wts_rows,
            &mixed_rows,
            &out_rows,
            used,
            e,
            rows
        )));
        assert!(refused(hip.moe_combine_rows(
            &dn_rows,
            &bias,
            &zeros(&hip, rows * used * 4 - 4),
            &wts_rows,
            &mixed_rows,
            &out_rows,
            used,
            e,
            rows
        )));
        assert!(refused(hip.moe_combine_rows(
            &dn_rows,
            &bias,
            &ids_rows,
            &zeros(&hip, rows * used * 4 - 4),
            &mixed_rows,
            &out_rows,
            used,
            e,
            rows
        )));
        assert!(refused(hip.moe_combine_rows(
            &dn_rows,
            &bias,
            &ids_rows,
            &wts_rows,
            &zeros(&hip, rows * e * 4 - 4),
            &out_rows,
            used,
            e,
            rows
        )));
        assert!(refused(hip.moe_combine_rows(
            &dn_rows,
            &bias,
            &ids_rows,
            &wts_rows,
            &mixed_rows,
            &zeros(&hip, rows * e * 4 - 4),
            used,
            e,
            rows
        )));
    }

    let bits = zeros(&hip, 1);
    let out_split = zeros(&hip, (2 + 5 * used) * 4);
    // SAFETY: the accepted call has zero ids within the one-byte host-bits table at offset 0 and sized buffers.
    unsafe {
        hip.expert_split(&ids, &wts, (&bits, 0), 1, used, &out_split)
            .expect("valid expert_split");
    }
    // SAFETY: each short buffer/offset is refused by the host checks before launch.
    unsafe {
        assert!(refused(hip.expert_split(
            &ids,
            &wts,
            (&bits, 1),
            1,
            used,
            &out_split
        )));
        assert!(refused(hip.expert_split(
            &zeros(&hip, used * 4 - 4),
            &wts,
            (&bits, 0),
            1,
            used,
            &out_split
        )));
        assert!(refused(hip.expert_split(
            &ids,
            &zeros(&hip, used * 4 - 4),
            (&bits, 0),
            1,
            used,
            &out_split
        )));
        assert!(refused(hip.expert_split(
            &ids,
            &wts,
            (&bits, 0),
            1,
            used,
            &zeros(&hip, (2 + 5 * used) * 4 - 4)
        )));
    }
}

// covers ADR 0060 D5: group_build bounds its pair/expert counts before sizing or launching the tile table
#[test]
fn group_build_refuses_oversized_counts_before_launch() {
    let Some(hip) = hip_or_skip() else { return };
    let n_pairs = 65537usize;
    assert_eq!(
        Hip::group_max_tiles(n_pairs, 8),
        0,
        "the capacity query returns zero outside the kernel's range"
    );
    let ids = zeros(&hip, n_pairs * 4);
    let perm = zeros(&hip, n_pairs * 4);
    let tiles = zeros(&hip, 4); // short (and zero when the old capacity query returned 0)
    let n_tiles = zeros(&hip, 4);
    assert!(refused(
        hip.group_build(&ids, n_pairs, 8, &perm, &tiles, &n_tiles)
    ));
    assert!(refused(
        hip.group_build(&ids, 1, 513, &perm, &tiles, &n_tiles)
    ));
    assert!(refused(
        hip.group_build(&ids, 0, 8, &perm, &tiles, &n_tiles)
    ));
    assert!(
        Hip::group_max_tiles(65536, 512) > 0,
        "the upper boundary stays representable"
    );
}

// covers ADR 0060 D5: a routed row selection checks slot/stride and per_expert against the weight stack
#[test]
fn row_selection_checks_short_stride_slot_and_per_expert() {
    let Some(hip) = hip_or_skip() else { return };
    let (n_in, n_out) = (32usize, 2usize);
    let w = zeros(&hip, n_in * n_out * 4);
    let x = zeros(&hip, n_in * 4);
    let y = zeros(&hip, n_out * 4);
    let ids = zeros(&hip, 4);
    let sel = |rows, x_stride, xd_stride, y_stride, slot, id_stride, per| {
        // SAFETY: invalid selections are refused by the wrapper before launch; valid ones use expert 0 and the
        // 256-byte weight stack.
        unsafe {
            RowSel::rows(rows, x_stride, xd_stride, y_stride)
                .with_experts(&ids, slot, id_stride, per)
        }
    };
    let call = |sel: &RowSel| {
        // SAFETY: plain F32 with checked selections; malformed selections are refused before launch.
        unsafe { hip.matvec_rows(GgmlType::F32, &w, 0, RowsAct::F32(&x), &y, n_in, n_out, sel) }
    };
    assert!(refused(call(&sel(1, n_in, 0, n_out, 0, 0, 256))));
    assert!(refused(call(&sel(1, n_in, 0, n_out, 1, 1, 256))));
    assert!(refused(call(&sel(1, n_in, 0, n_out, 0, 1, 255))));
    assert!(refused(call(&sel(1, n_in, 0, n_out, 0, 1, 257))));
    call(&sel(1, n_in, 0, n_out, 0, 1, 256)).expect("exact one-expert stride");
    // rows=2, stride=5, slot=4 reads ids up to index (rows-1)*stride + slot = 9; a 10-entry id buffer is the exact
    // last-id boundary, while slot == stride is refused.
    let ids10 = zeros(&hip, 10 * 4);
    // SAFETY: two rows, stride 5 and slot 4 read ids 4 and 9 inside the 10-entry zeroed id buffer and the 256-byte
    // weight stack.
    let valid_multi = unsafe { RowSel::rows(2, n_in, 0, n_out).with_experts(&ids10, 4, 5, 256) };
    let x2 = zeros(&hip, 2 * n_in * 4);
    let y2 = zeros(&hip, 2 * n_out * 4);
    // SAFETY: `valid_multi` has two rows of ids with slot 4 < stride 5 inside the 10-entry zeroed id buffer and the
    // 256-byte weight stack; the activations/outputs hold two rows.
    unsafe {
        hip.matvec_rows(
            GgmlType::F32,
            &w,
            0,
            RowsAct::F32(&x2),
            &y2,
            n_in,
            n_out,
            &valid_multi,
        )
        .expect("last id at (rows-1)*stride+slot");
    }
    // SAFETY: slot == stride is refused by the wrapper before launch.
    let invalid_multi = unsafe { RowSel::rows(2, n_in, 0, n_out).with_experts(&ids10, 5, 5, 256) };
    // SAFETY: the malformed selection is refused before launch.
    let refused_multi = unsafe {
        hip.matvec_rows(
            GgmlType::F32,
            &w,
            0,
            RowsAct::F32(&x2),
            &y2,
            n_in,
            n_out,
            &invalid_multi,
        )
    };
    assert!(refused(refused_multi));
    // With a nonzero offset the expert stack starts at `w.ptr + offset`: a stride up to the whole buffer but past the
    // remaining `w.bytes - offset` is refused, while the exact remaining-stack stride passes for expert 0.
    let offset = n_in * n_out * 4;
    let w_off = zeros(&hip, 3 * offset);
    let call_off = |sel: &RowSel| {
        // SAFETY: plain F32 with checked selections; malformed selections are refused before launch, and valid ones
        // read expert 0 from the remaining stack at `offset`.
        unsafe {
            hip.matvec_rows(
                GgmlType::F32,
                &w_off,
                offset,
                RowsAct::F32(&x),
                &y,
                n_in,
                n_out,
                sel,
            )
        }
    };
    assert!(refused(call_off(&sel(
        1,
        n_in,
        0,
        n_out,
        0,
        1,
        offset * 2 + 1
    ))));
    call_off(&sel(1, n_in, 0, n_out, 0, 1, offset * 2))
        .expect("exact expert stride within the remaining stack");
}

// covers ADR 0060 D5: attention/KV ranges follow the kernel's widest-row cell count, packed aux scales and window prefix
#[test]
fn attention_kv_ranges_check_main_aux_split_and_window_buffers() {
    let Some(hip) = hip_or_skip() else { return };
    let (nh, nkv, hd) = (1usize, 1usize, 4usize);
    hip.set_kv_format(0, 0);
    hip.set_fast_matvec(false);
    let q = zeros(&hip, 2 * nh * hd * 4);
    let scores = zeros(&hip, 2 * nh * 2 * 4);
    let out = zeros(&hip, 2 * nh * hd * 4);
    let kc2 = hip.kv_cache_buffer(2, nkv, hd, KvSide::Keys).unwrap();
    let vc2 = hip.kv_cache_buffer(2, nkv, hd, KvSide::Values).unwrap();
    let kc1 = hip.kv_cache_buffer(1, nkv, hd, KvSide::Keys).unwrap();
    let vc1 = hip.kv_cache_buffer(1, nkv, hd, KvSide::Values).unwrap();
    // n_pos0=1, rows=2: the last row reads widest=2 cells, indices 0..1.
    hip.attention_rows(&q, &kc2, &vc2, 1, nh, nkv, hd, &scores, 2, &out, 2)
        .expect("exact widest boundary");
    assert!(refused(hip.attention_rows(
        &q, &kc1, &vc2, 1, nh, nkv, hd, &scores, 2, &out, 2
    )));
    assert!(refused(hip.attention_rows(
        &q, &kc2, &vc1, 1, nh, nkv, hd, &scores, 2, &out, 2
    )));

    // The split path must check the same main ranges before branching: rows=1, n0=384 takes the split kernel with a
    // 16-float score stride, and a 383-cell cache is one cell short of widest=384.
    hip.set_fast_matvec(true);
    let q_s = zeros(&hip, nh * hd * 4);
    let sc_s = zeros(&hip, nh * 16 * 4);
    let out_s = zeros(&hip, nh * hd * 4);
    let kc384 = hip.kv_cache_buffer(384, nkv, hd, KvSide::Keys).unwrap();
    let vc384 = hip.kv_cache_buffer(384, nkv, hd, KvSide::Values).unwrap();
    let kc383 = hip.kv_cache_buffer(383, nkv, hd, KvSide::Keys).unwrap();
    let vc383 = hip.kv_cache_buffer(383, nkv, hd, KvSide::Values).unwrap();
    assert!(refused(hip.attention_rows(
        &q_s, &kc383, &vc384, 384, nh, nkv, hd, &sc_s, 16, &out_s, 1
    )));
    assert!(refused(hip.attention_rows(
        &q_s, &kc384, &vc383, 384, nh, nkv, hd, &sc_s, 16, &out_s, 1
    )));
    let sinks_s = zeros(&hip, nh * 4);
    assert!(refused(hip.attention_sink(
        &q_s, &kc383, &vc384, &sinks_s, 384, nh, nkv, hd, &sc_s, 16, &out_s, 1, 0, 0.0
    )));
    assert!(refused(hip.attention_sink(
        &q_s, &kc384, &vc383, &sinks_s, 384, nh, nkv, hd, &sc_s, 16, &out_s, 1, 0, 0.0
    )));
    hip.set_fast_matvec(false);

    // Packed formats check both main storage and int8/q4 aux scale rows; a one-cell-short cache is refused in every
    // format (and exact-sized packed caches take the boundary).
    for code in [1, 2, 3] {
        hip.set_kv_format(code, code);
        let kshort = hip.kv_cache_buffer(1, nkv, hd, KvSide::Keys).unwrap();
        let vfull = hip.kv_cache_buffer(2, nkv, hd, KvSide::Values).unwrap();
        assert!(refused(hip.attention_rows(
            &q, &kshort, &vfull, 1, nh, nkv, hd, &scores, 2, &out, 2
        )));
        let kfull = hip.kv_cache_buffer(2, nkv, hd, KvSide::Keys).unwrap();
        let vfull2 = hip.kv_cache_buffer(2, nkv, hd, KvSide::Values).unwrap();
        hip.attention_rows(&q, &kfull, &vfull2, 1, nh, nkv, hd, &scores, 2, &out, 2)
            .expect("exact packed boundary");
    }
    hip.set_kv_format(0, 0);

    // attention_sink: rows=0 is a documented no-op; short main caches are refused for rows>0.
    let sinks = zeros(&hip, nh * 4);
    hip.attention_sink(
        &q, &kc1, &vc1, &sinks, 1, nh, nkv, hd, &scores, 2, &out, 0, 0, 0.0,
    )
    .expect("rows == 0 is a no-op");
    assert!(refused(hip.attention_sink(
        &q, &kc1, &vc2, &sinks, 1, nh, nkv, hd, &scores, 2, &out, 2, 0, 0.0
    )));
    assert!(refused(hip.attention_sink(
        &q, &kc2, &vc1, &sinks, 1, nh, nkv, hd, &scores, 2, &out, 2, 0, 0.0
    )));

    // attention (no-list): n_pos==0 is a no-op; a short cache is refused before the generic/split branch.
    let q_a = zeros(&hip, nh * hd * 4);
    let sc_a = zeros(&hip, nh * 2 * 4);
    let out_a = zeros(&hip, nh * hd * 4);
    unchecked_attention_noop(&hip, &q_a, &kc1, &vc1, &sc_a, &out_a);
    // SAFETY: the short cache is refused before launch.
    let refused_kc =
        unsafe { hip.attention(&q_a, &kc1, &vc2, None, None, 2, nh, nkv, hd, &sc_a, &out_a) };
    assert!(refused(refused_kc));
    // SAFETY: the short cache is refused before launch.
    let refused_vc =
        unsafe { hip.attention(&q_a, &kc2, &vc1, None, None, 2, nh, nkv, hd, &sc_a, &out_a) };
    assert!(refused(refused_vc));

    // MLA no-list: n0=2, rows=1 reads widest=2 cells; a one-cell cache is refused.
    let (kl, rp) = (4usize, 2usize);
    let qa = zeros(&hip, nh * kl * 4);
    let qpe = zeros(&hip, nh * rp * 4);
    let lat = zeros(&hip, nh * kl * 4);
    let part = zeros(&hip, Hip::mla_part_floats(2, 1, nh, kl) * 4);
    let kc_mla_full = hip.kv_cache_buffer(2, 1, kl + rp, KvSide::Keys).unwrap();
    let kc_mla_short = hip.kv_cache_buffer(1, 1, kl + rp, KvSide::Keys).unwrap();
    // SAFETY: no cell list; the short cache is refused before launch.
    let refused_mla = unsafe {
        hip.mla_attention_split(
            &qa,
            &qpe,
            &kc_mla_short,
            (2, 1),
            nh,
            (kl, rp),
            &part,
            &lat,
            1.0,
            None,
        )
    };
    assert!(refused(refused_mla));
    // SAFETY: no cell list; the cache and scratch hold the exact two-cell range.
    unsafe {
        hip.mla_attention_split(
            &qa,
            &qpe,
            &kc_mla_full,
            (2, 1),
            nh,
            (kl, rp),
            &part,
            &lat,
            1.0,
            None,
        )
        .expect("exact MLA boundary");
    }

    // Window: ring > 0, win_start <= widest, ring capacity for `ring` cells and only the host prefix `win_start` cells.
    let q_w = zeros(&hip, nh * hd * 4);
    let out_w = zeros(&hip, nh * hd * 4);
    let kring4 = hip.kv_cache_buffer(4, nkv, hd, KvSide::Keys).unwrap();
    let vring4 = hip.kv_cache_buffer(4, nkv, hd, KvSide::Values).unwrap();
    let kring3 = hip.kv_cache_buffer(3, nkv, hd, KvSide::Keys).unwrap();
    let vring3 = hip.kv_cache_buffer(3, nkv, hd, KvSide::Values).unwrap();
    let host1 = zeros(&hip, nkv * hd * 4);
    let host2 = zeros(&hip, 2 * nkv * hd * 4);
    assert!(refused(hip.attention_rows_win(
        &q_w,
        &kring4,
        &vring4,
        (&host2, &host2),
        0,
        0,
        2,
        nh,
        nkv,
        hd,
        &scores,
        2,
        &out,
        1,
    )));
    assert!(refused(hip.attention_rows_win(
        &q_w,
        &kring3,
        &vring4,
        (&host1, &host1),
        4,
        1,
        2,
        nh,
        nkv,
        hd,
        &scores,
        2,
        &out,
        1,
    )));
    assert!(refused(hip.attention_rows_win(
        &q_w,
        &kring4,
        &vring3,
        (&host1, &host1),
        4,
        1,
        2,
        nh,
        nkv,
        hd,
        &scores,
        2,
        &out,
        1,
    )));
    assert!(refused(hip.attention_rows_win(
        &q_w,
        &kring4,
        &vring4,
        (&host1, &host1),
        4,
        2,
        2,
        nh,
        nkv,
        hd,
        &scores,
        2,
        &out,
        1,
    )));
    assert!(refused(hip.attention_rows_win(
        &q_w,
        &kring4,
        &vring4,
        (&host2, &host2),
        4,
        3,
        2,
        nh,
        nkv,
        hd,
        &scores,
        2,
        &out,
        1,
    )));
    // Valid boundary: widest=4, win_start=2, ring=4 and a host mirror of exactly the two read prefix cells (not the
    // whole four-cell history).
    let sc4 = zeros(&hip, nh * 4 * 4);
    hip.attention_rows_win(
        &q_w,
        &kring4,
        &vring4,
        (&host2, &host2),
        4,
        2,
        4,
        nh,
        nkv,
        hd,
        &sc4,
        4,
        &out_w,
        1,
    )
    .expect("only the host prefix is required");

    // A packed buffer is not an f32 host mirror even when its packed main+aux bytes exceed the f32 prefix requirement:
    // the mirror helper rejects it instead of applying packed storage sizing to a host mirror.
    hip.set_kv_format(2, 2);
    let packed_host = hip.kv_cache_buffer(8, nkv, hd, KvSide::Keys).unwrap();
    assert!(refused(hip.attention_rows_win(
        &q_w,
        &kring4,
        &vring4,
        (&packed_host, &packed_host),
        4,
        2,
        2,
        nh,
        nkv,
        hd,
        &scores,
        2,
        &out_w,
        1,
    )));
    hip.set_kv_format(0, 0);
}

// SAFETY: `n_pos == 0` is the documented no-op of `Hip::attention`; no device index or cache range is read.
fn unchecked_attention_noop(
    hip: &Hip,
    q: &Buffer,
    kc: &Buffer,
    vc: &Buffer,
    scores: &Buffer,
    out: &Buffer,
) {
    // SAFETY: n_pos == 0 returns before any launch or cache read.
    unsafe {
        hip.attention(q, kc, vc, None, None, 0, 1, 1, 4, scores, out)
            .expect("n_pos == 0 is a no-op");
    }
}
