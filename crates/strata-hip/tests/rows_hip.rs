//! Token-batched, expert-indexed launches equal the single-token launches bit for bit (ADR 0019 addendum): a matvec of
//! `rows` tokens whose experts are chosen on the device, the row-batched norm, rope, KV append, attention, router and
//! weighted accumulation.
#![allow(missing_docs, dead_code)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

mod common;
use common::{Rng, f32_bytes, hip_or_skip, kquant_rows};
use strata_gguf::GgmlType;
use strata_hip::{Buffer, Hip, HipError, RowSel, RowsAct};
use strata_testkit::require;

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn dl(hip: &Hip, b: &Buffer, n: usize) -> Vec<u8> {
    hip.download(b, n * 4).unwrap()
}

/// [`hip_or_skip`] for the kernels of `nemochonk`, whose tests fail without a device that is required (S27-R026).
fn required_hip() -> Option<Hip> {
    if !Hip::is_available() {
        require::missing("hip", "no HIP device");
        return None;
    }
    hip_or_skip()
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_the_nemochonk_tests_when_it_is_required() {
    require::check_hidden_card("_q8_0_mat", &["hip"]);
}

// covers S11-R013
#[test]
fn a_token_batched_expert_indexed_matvec_equals_one_token_launches() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(0xBA7C);
    // more than two eights: rows with experts of their own must not share a read of the weights (S27-R023)
    let (experts, rows) = (4usize, 19usize);
    let cases: [(GgmlType, usize, usize); 9] = [
        (GgmlType::F32, 96, 40),
        (GgmlType::F16, 96, 40),
        (GgmlType::Bf16, 96, 40),
        (GgmlType::Q8_0, 128, 40),
        (GgmlType::Q2K, 512, 37),
        (GgmlType::Q4K, 768, 33),
        (GgmlType::Q6K, 1024, 29),
        (GgmlType::Iq2Xxs, 512, 21),
        (GgmlType::Iq1M, 256, 17),
    ];
    for (ty, n_in, n_out) in cases {
        // the weights of `experts` experts, back to back
        let w: Vec<u8> = match ty {
            GgmlType::F32 => f32_bytes(
                &(0..experts * n_out * n_in)
                    .map(|_| rng.unit() * 0.1)
                    .collect::<Vec<_>>(),
            ),
            GgmlType::F16 => (0..experts * n_out * n_in)
                .flat_map(|_| strata_gguf::f32_to_f16(rng.unit() * 0.1).to_le_bytes())
                .collect(),
            GgmlType::Bf16 => (0..experts * n_out * n_in)
                .flat_map(|_| strata_gguf::f32_to_bf16(rng.unit() * 0.1).to_le_bytes())
                .collect(),
            _ => kquant_rows(&mut rng, ty, experts * n_out, n_in, 0.05),
        };
        let per_expert = w.len() / experts;
        let wbuf = hip.buffer(&w).unwrap();
        let x: Vec<f32> = (0..rows * n_in).map(|_| rng.unit() * 2.0).collect();
        let xbuf = hip.buffer(&f32_bytes(&x)).unwrap();
        // routes: row r takes expert ids[r * 3 + 1] (an id array with a stride of 3 and a slot of 1)
        let ids: Vec<i32> = (0..rows * 3)
            .map(|i| ((i * 7 + 2) % experts) as i32)
            .collect();
        let idbuf = hip.buffer(&i32_bytes(&ids)).unwrap();
        // activations in the form the kind wants
        let (nb0, nb8) = (n_in / 32, n_in / 256);
        let (d0, q0) = (
            hip.alloc(rows * nb0 * 2).unwrap(),
            hip.alloc(rows * n_in).unwrap(),
        );
        let (d8, q8) = (
            hip.alloc(rows * nb8.max(1) * 4).unwrap(),
            hip.alloc(rows * n_in).unwrap(),
        );
        let y_all = hip.alloc(rows * n_out * 4).unwrap();
        let is_k =
            !matches!(ty, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) && ty != GgmlType::Q8_0;
        let (act, xd_stride) = match ty {
            GgmlType::Q8_0 => {
                hip.quantize_q8_0(&xbuf, &d0, &q0, rows * n_in).unwrap();
                (RowsAct::Q8_0(&d0, &q0), nb0)
            }
            _ if is_k => {
                hip.quantize_q8_k(&xbuf, &d8, &q8, rows * n_in).unwrap();
                (RowsAct::Q8K(&d8, &q8), nb8)
            }
            _ => (RowsAct::F32(&xbuf), 0),
        };
        // SAFETY: `ids` holds `rows * 3` host ids `(i * 7 + 2) % experts`, in range for the `experts`-slot weights
        // `per_expert` bytes apart; the activation/output buffers hold `rows` rows.
        let sel = unsafe {
            RowSel::rows(rows, n_in, xd_stride, n_out).with_experts(&idbuf, 1, 3, per_expert)
        };
        // SAFETY: `sel` satisfies its id/weight-stack contract for `wbuf`; the wrapper checks every buffer range.
        unsafe {
            hip.matvec_rows(ty, &wbuf, 0, act, &y_all, n_in, n_out, &sel)
                .unwrap();
        }
        let got = dl(&hip, &y_all, rows * n_out);
        // one token at a time, the expert known on the host
        for r in 0..rows {
            let e = ids[r * 3 + 1] as usize;
            let off = e * per_expert;
            let xr = hip
                .buffer(&f32_bytes(&x[r * n_in..(r + 1) * n_in]))
                .unwrap();
            let yr = hip.alloc(n_out * 4).unwrap();
            match ty {
                GgmlType::F32 => hip
                    .matvec_f32_at(&wbuf, off, &xr, &yr, n_in, n_out)
                    .unwrap(),
                GgmlType::F16 => hip
                    .matvec_f16_at(&wbuf, off, &xr, &yr, n_in, n_out)
                    .unwrap(),
                GgmlType::Bf16 => hip
                    .matvec_bf16_at(&wbuf, off, &xr, &yr, n_in, n_out)
                    .unwrap(),
                GgmlType::Q8_0 => {
                    let (d, q) = (hip.alloc(nb0 * 2).unwrap(), hip.alloc(n_in).unwrap());
                    hip.quantize_q8_0(&xr, &d, &q, n_in).unwrap();
                    hip.matvec_q8_0_at(&wbuf, off, &d, &q, &yr, n_in, n_out)
                        .unwrap();
                }
                _ => {
                    let (d, q) = (hip.alloc(nb8 * 4).unwrap(), hip.alloc(n_in).unwrap());
                    hip.quantize_q8_k(&xr, &d, &q, n_in).unwrap();
                    hip.matvec_q8k_at(ty, &wbuf, off, &d, &q, &yr, n_in, n_out)
                        .unwrap();
                }
            }
            assert_eq!(
                &got[r * n_out * 4..(r + 1) * n_out * 4],
                &dl(&hip, &yr, n_out)[..],
                "{ty:?} row {r} (expert {e})"
            );
        }
    }
}

// covers S27-R023 and ADR 0060 D5: Q2_0 uses the same Q8_0 activation layout (one f16 scale per 32 values), including
// the last row's exact scale range.
#[test]
fn q2_0_row_batched_scales_are_per_32_values_through_the_last_row() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(0x0200);
    let (n_in, n_out, rows) = (64usize, 3usize, 2usize);
    let w = kquant_rows(&mut rng, GgmlType::Q2_0, n_out, n_in, 0.05);
    let wbuf = hip.buffer(&w).unwrap();
    let nb = n_in / 32; // two Q8_0 f16 scales per 64-value Q2_0 row
    let xdata: Vec<f32> = (0..rows * n_in).map(|_| rng.unit() * 2.0).collect();
    let xbuf = hip.buffer(&f32_bytes(&xdata)).unwrap();
    let q = hip.alloc(rows * n_in).unwrap();
    let d_full = hip.alloc(rows * nb * 2).unwrap();
    hip.quantize_q8_0(&xbuf, &d_full, &q, rows * n_in).unwrap();
    let sel = RowSel::rows(rows, n_in, nb, n_out);
    let y = hip.alloc(rows * n_out * 4).unwrap();
    // One scale short of the last row's exact range: rows=2, xd_stride=2 needs scales 0..4, this has scales 0..3.
    let d_short = hip.alloc((rows * nb - 1) * 2).unwrap();
    // SAFETY: the selection is plain and the host wrapper refuses the short scale buffer before any launch.
    let short = unsafe {
        hip.matvec_rows(
            GgmlType::Q2_0,
            &wbuf,
            0,
            RowsAct::Q8_0(&d_short, &q),
            &y,
            n_in,
            n_out,
            &sel,
        )
    };
    assert!(
        matches!(short, Err(HipError::Invalid(_))),
        "Q2_0 needs n_in/32 scales per row, including the last row: {short:?}"
    );
    let y_ok = hip.alloc(rows * n_out * 4).unwrap();
    // SAFETY: the selection is plain (no ids or table), `d_full` holds rows * nb scales and all buffers hold the shape.
    unsafe {
        hip.matvec_rows(
            GgmlType::Q2_0,
            &wbuf,
            0,
            RowsAct::Q8_0(&d_full, &q),
            &y_ok,
            n_in,
            n_out,
            &sel,
        )
        .unwrap();
    }
    let got = dl(&hip, &y_ok, rows * n_out);
    for r in 0..rows {
        let (d1, q1) = (hip.alloc(nb * 2).unwrap(), hip.alloc(n_in).unwrap());
        let xr = hip
            .buffer(&f32_bytes(&xdata[r * n_in..(r + 1) * n_in]))
            .unwrap();
        hip.quantize_q8_0(&xr, &d1, &q1, n_in).unwrap();
        let yr = hip.alloc(n_out * 4).unwrap();
        let sel1 = RowSel::rows(1, n_in, nb, n_out);
        // SAFETY: the one-row selection is plain and every buffer holds one row.
        unsafe {
            hip.matvec_rows(
                GgmlType::Q2_0,
                &wbuf,
                0,
                RowsAct::Q8_0(&d1, &q1),
                &yr,
                n_in,
                n_out,
                &sel1,
            )
            .unwrap();
        }
        assert_eq!(
            &got[r * n_out * 4..(r + 1) * n_out * 4],
            &dl(&hip, &yr, n_out)[..],
            "Q2_0 row {r} equals its one-row launch"
        );
    }
}

// covers S27-R023: rows of one matrix, with gaps between their activations and outputs or one activation for all of them
#[test]
fn rows_of_one_q8_0_matrix_equal_one_token_launches() {
    let Some(hip) = required_hip() else { return };
    let mut rng = Rng::new(0x0E16);
    let (n_in, n_out, nb, most) = (224usize, 41usize, 7usize, 19usize);
    let w = kquant_rows(&mut rng, GgmlType::Q8_0, n_out, n_in, 0.05);
    let wbuf = hip.buffer(&w).unwrap();
    let blank = 0x7Fu8;
    // the gaps between rows, in blocks of the activation and in output values; `None`: every row reads the first activation
    for gaps in [Some((0usize, 0usize)), Some((2, 5)), None] {
        let (act_gap, y_gap) = gaps.unwrap_or((0, 3));
        let blocks = nb + act_gap;
        let y_stride = n_out + y_gap;
        let x: Vec<f32> = (0..most * blocks * 32).map(|_| rng.unit() * 2.0).collect();
        let xbuf = hip.buffer(&f32_bytes(&x)).unwrap();
        let d = hip.alloc(most * blocks * 2).unwrap();
        let q = hip.alloc(most * blocks * 32).unwrap();
        hip.quantize_q8_0(&xbuf, &d, &q, x.len()).unwrap();
        let want: Vec<Vec<u8>> = (0..most)
            .map(|r| {
                let at = if gaps.is_some() { r * blocks * 32 } else { 0 };
                let xr = hip.buffer(&f32_bytes(&x[at..at + n_in])).unwrap();
                let (d, q) = (hip.alloc(nb * 2).unwrap(), hip.alloc(n_in).unwrap());
                let y = hip.alloc(n_out * 4).unwrap();
                hip.quantize_q8_0(&xr, &d, &q, n_in).unwrap();
                hip.matvec_q8_0_at(&wbuf, 0, &d, &q, &y, n_in, n_out)
                    .unwrap();
                dl(&hip, &y, n_out)
            })
            .collect();
        let (x_stride, xd_stride) = if gaps.is_some() {
            (blocks * 32, blocks)
        } else {
            (0, 0)
        };
        for rows in 1..=most {
            let y = hip.buffer(&vec![blank; most * y_stride * 4]).unwrap();
            let sel = RowSel::rows(rows, x_stride, xd_stride, y_stride);
            let act = RowsAct::Q8_0(&d, &q);
            // SAFETY: the selection is plain (no ids or table) and the buffers cover the row strides.
            unsafe {
                hip.matvec_rows(GgmlType::Q8_0, &wbuf, 0, act, &y, n_in, n_out, &sel)
                    .unwrap();
            }
            let got = dl(&hip, &y, most * y_stride);
            for (r, got) in got.chunks_exact(y_stride * 4).enumerate() {
                let written = if r < rows { n_out * 4 } else { 0 };
                assert_eq!(
                    &got[..written],
                    &want[r][..written],
                    "row {r} of {rows}, gaps {gaps:?}"
                );
                assert!(
                    got[written..].iter().all(|&b| b == blank),
                    "written past row {r} of {rows}, gaps {gaps:?}"
                );
            }
        }
    }
}

// covers S11-R013
#[test]
fn the_row_batched_graph_kernels_equal_one_token_launches() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(0x6A7);
    let (rows, e, n_head, nkv, hd, n_rot) = (4usize, 96usize, 4usize, 2usize, 32usize, 32usize);
    let (pos0, theta_scale, eps) = (5usize, 0.8f32, 1e-6f32);
    let rnd =
        |rng: &mut Rng, n: usize, s: f32| (0..n).map(|_| rng.unit() * s).collect::<Vec<f32>>();

    // rms norm
    let x = rnd(&mut rng, rows * e, 2.0);
    let gain = rnd(&mut rng, e, 1.0);
    let (xb, gb) = (
        hip.buffer(&f32_bytes(&x)).unwrap(),
        hip.buffer(&f32_bytes(&gain)).unwrap(),
    );
    let out = hip.alloc(rows * e * 4).unwrap();
    hip.rms_norm_rows(&xb, &gb, e, eps, &out, rows).unwrap();
    let got = dl(&hip, &out, rows * e);
    for r in 0..rows {
        let xr = hip.buffer(&f32_bytes(&x[r * e..(r + 1) * e])).unwrap();
        let o = hip.alloc(e * 4).unwrap();
        hip.rms_norm(&xr, &gb, e, eps, &o).unwrap();
        assert_eq!(
            &got[r * e * 4..(r + 1) * e * 4],
            &dl(&hip, &o, e)[..],
            "rms_norm row {r}"
        );
    }

    // qk norm + rope at consecutive positions
    let q = rnd(&mut rng, rows * n_head * hd, 2.0);
    let qgain = rnd(&mut rng, hd, 1.0);
    let (qb, qgb) = (
        hip.buffer(&f32_bytes(&q)).unwrap(),
        hip.buffer(&f32_bytes(&qgain)).unwrap(),
    );
    let qout = hip.alloc(rows * n_head * hd * 4).unwrap();
    hip.qk_norm_rope_rows(
        &qb,
        &qgb,
        n_head,
        hd,
        n_rot,
        eps,
        pos0,
        theta_scale,
        None,
        &qout,
        rows,
    )
    .unwrap();
    let got_q = dl(&hip, &qout, rows * n_head * hd);
    let w = n_head * hd;
    for r in 0..rows {
        let qr = hip.buffer(&f32_bytes(&q[r * w..(r + 1) * w])).unwrap();
        let o = hip.alloc(w * 4).unwrap();
        hip.qk_norm_rope(
            &qr,
            &qgb,
            n_head,
            hd,
            n_rot,
            eps,
            (pos0 + r) as u32,
            theta_scale,
            None,
            &o,
        )
        .unwrap();
        assert_eq!(
            &got_q[r * w * 4..(r + 1) * w * 4],
            &dl(&hip, &o, w)[..],
            "rope row {r}"
        );
    }

    // kv append of the rows, then causal attention over them
    let cells = 16usize;
    let kw = nkv * hd;
    let k = rnd(&mut rng, rows * kw, 1.0);
    let v = rnd(&mut rng, rows * kw, 1.0);
    let (kb, vb) = (
        hip.buffer(&f32_bytes(&k)).unwrap(),
        hip.buffer(&f32_bytes(&v)).unwrap(),
    );
    // the cache already holds `pos0` random cells; two copies receive the new cells by the two routes
    let prior_k = rnd(&mut rng, pos0 * kw, 1.0);
    let prior_v = rnd(&mut rng, pos0 * kw, 1.0);
    let mk = |data: &[f32]| {
        let b = hip.alloc(cells * kw * 4).unwrap();
        hip.upload_at(&b, 0, &f32_bytes(data)).unwrap();
        b
    };
    let (kc_rows, vc_rows) = (mk(&prior_k), mk(&prior_v));
    let (kc_one, vc_one) = (mk(&prior_k), mk(&prior_v));
    hip.kv_append_rows(&kb, &vb, &kc_rows, &vc_rows, nkv, hd, pos0, rows)
        .unwrap();
    for r in 0..rows {
        let kr = hip.buffer(&f32_bytes(&k[r * kw..(r + 1) * kw])).unwrap();
        let vr = hip.buffer(&f32_bytes(&v[r * kw..(r + 1) * kw])).unwrap();
        hip.kv_append(&kr, &vr, &kc_one, &vc_one, nkv, hd, pos0 + r)
            .unwrap();
    }
    assert_eq!(
        dl(&hip, &kc_rows, (pos0 + rows) * kw),
        dl(&hip, &kc_one, (pos0 + rows) * kw),
        "keys"
    );
    assert_eq!(
        dl(&hip, &vc_rows, (pos0 + rows) * kw),
        dl(&hip, &vc_one, (pos0 + rows) * kw),
        "values"
    );
    let stride = pos0 + rows; // >= n_pos0 + rows - 1
    let scores = hip.alloc(rows * n_head * stride * 4).unwrap();
    let att = hip.alloc(rows * w * 4).unwrap();
    // `n_pos0` is the first row's cell count: it sees its own cell, so pos0 + 1
    hip.attention_rows(
        &qout,
        &kc_rows,
        &vc_rows,
        pos0 + 1,
        n_head,
        nkv,
        hd,
        &scores,
        stride,
        &att,
        rows,
    )
    .unwrap();
    let got_a = dl(&hip, &att, rows * w);
    for r in 0..rows {
        let qr = hip
            .buffer(&dl(&hip, &qout, rows * w)[r * w * 4..(r + 1) * w * 4])
            .unwrap();
        let sc = hip.alloc(n_head * (pos0 + rows) * 4).unwrap();
        let o = hip.alloc(w * 4).unwrap();
        // SAFETY: `cells` is `None`, so no device cell list is read; the one-row caches and buffers cover `pos0 + r + 1`.
        unsafe {
            hip.attention(
                &qr,
                &kc_one,
                &vc_one,
                None,
                None,
                pos0 + r + 1,
                n_head,
                nkv,
                hd,
                &sc,
                &o,
            )
            .unwrap();
        }
        assert_eq!(
            &got_a[r * w * 4..(r + 1) * w * 4],
            &dl(&hip, &o, w)[..],
            "attention row {r}"
        );
    }

    // router rows and the device-weighted accumulation
    let (n_exp, k_used) = (64usize, 8usize);
    let logits = rnd(&mut rng, rows * n_exp, 4.0);
    let lb = hip.buffer(&f32_bytes(&logits)).unwrap();
    let (probs, ids, wts) = (
        hip.alloc(rows * n_exp * 4).unwrap(),
        hip.alloc(rows * k_used * 4).unwrap(),
        hip.alloc(rows * k_used * 4).unwrap(),
    );
    hip.router_rows(&lb, n_exp, k_used, true, &probs, &ids, &wts, rows)
        .unwrap();
    let (got_ids, got_w) = (
        hip.download_i32(&ids, rows * k_used).unwrap(),
        dl(&hip, &wts, rows * k_used),
    );
    for r in 0..rows {
        let lr = hip
            .buffer(&f32_bytes(&logits[r * n_exp..(r + 1) * n_exp]))
            .unwrap();
        let (p1, i1, w1) = (
            hip.alloc(n_exp * 4).unwrap(),
            hip.alloc(k_used * 4).unwrap(),
            hip.alloc(k_used * 4).unwrap(),
        );
        hip.router(&lr, n_exp, k_used, true, &p1, &i1, &w1).unwrap();
        assert_eq!(
            &got_ids[r * k_used..(r + 1) * k_used],
            &hip.download_i32(&i1, k_used).unwrap()[..],
            "ids row {r}"
        );
        assert_eq!(
            &got_w[r * k_used * 4..(r + 1) * k_used * 4],
            &dl(&hip, &w1, k_used)[..],
            "weights row {r}"
        );
    }
    let tmp = rnd(&mut rng, rows * e, 1.0);
    let base = rnd(&mut rng, rows * e, 1.0);
    let (tb, ob) = (
        hip.buffer(&f32_bytes(&tmp)).unwrap(),
        hip.buffer(&f32_bytes(&base)).unwrap(),
    );
    hip.axpy_weight_dev(&ob, &tb, &wts, 3, k_used, e, rows)
        .unwrap();
    let got_o = dl(&hip, &ob, rows * e);
    for r in 0..rows {
        let wr = f32::from_le_bytes(
            got_w[(r * k_used + 3) * 4..(r * k_used + 4) * 4]
                .try_into()
                .unwrap(),
        );
        let ob1 = hip.buffer(&f32_bytes(&base[r * e..(r + 1) * e])).unwrap();
        let tb1 = hip.buffer(&f32_bytes(&tmp[r * e..(r + 1) * e])).unwrap();
        hip.axpy_weight(&ob1, &tb1, wr, e).unwrap();
        assert_eq!(
            &got_o[r * e * 4..(r + 1) * e * 4],
            &dl(&hip, &ob1, e)[..],
            "axpy row {r}"
        );
    }
}

/// Wall-clock cost of a K-quant matvec as the token rows grow (hand-run): if 16 rows cost 16 times one row, the weights
/// are not being reused across rows and a tiled kernel would pay.
#[test]
#[ignore = "timing; hand-run"]
fn matvec_time_by_token_rows() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(3);
    for (ty, n_in, n_out) in [
        (GgmlType::Q2K, 2048usize, 6144usize),
        (GgmlType::Q3K, 2048, 6144),
        (GgmlType::Q4K, 2048, 6144),
        (GgmlType::Q5K, 2048, 6144),
        (GgmlType::Q6K, 2048, 6144),
        (GgmlType::Iq2Xxs, 2048, 6144),
        (GgmlType::Iq2Xs, 2048, 6144),
        (GgmlType::Iq3Xxs, 2048, 6144),
        (GgmlType::Iq2S, 2048, 6144),
        (GgmlType::Iq3S, 2048, 6144),
        (GgmlType::Iq1M, 2048, 6144),
        (GgmlType::Iq4Xs, 2048, 6144),
        (GgmlType::Q8_0, 2048, 6144),
    ] {
        let w = kquant_rows(&mut rng, ty, n_out, n_in, 0.05);
        let wbuf = hip.buffer(&w).unwrap();
        for rows in [1usize, 16] {
            let x: Vec<f32> = (0..rows * n_in).map(|_| rng.unit()).collect();
            let xbuf = hip.buffer(&f32_bytes(&x)).unwrap();
            let y = hip.alloc(rows * n_out * 4).unwrap();
            let (d8, q8) = (
                hip.alloc(rows * n_in / 256 * 4).unwrap(),
                hip.alloc(rows * n_in).unwrap(),
            );
            let (d0, q0) = (
                hip.alloc(rows * n_in / 32 * 2).unwrap(),
                hip.alloc(rows * n_in).unwrap(),
            );
            hip.quantize_q8_k(&xbuf, &d8, &q8, rows * n_in).unwrap();
            hip.quantize_q8_0(&xbuf, &d0, &q0, rows * n_in).unwrap();
            let run = |hip: &Hip| {
                if matches!(ty, GgmlType::Q8_0) {
                    let sel = RowSel::rows(rows, n_in, n_in / 32, n_out);
                    // SAFETY: the selection is plain (no ids or table) and the buffers cover the rows.
                    unsafe {
                        hip.matvec_rows(
                            ty,
                            &wbuf,
                            0,
                            RowsAct::Q8_0(&d0, &q0),
                            &y,
                            n_in,
                            n_out,
                            &sel,
                        )
                        .unwrap();
                    }
                } else {
                    let sel = RowSel::rows(rows, n_in, n_in / 256, n_out);
                    // SAFETY: the selection is plain (no ids or table) and the buffers cover the rows.
                    unsafe {
                        hip.matvec_rows(
                            ty,
                            &wbuf,
                            0,
                            RowsAct::Q8K(&d8, &q8),
                            &y,
                            n_in,
                            n_out,
                            &sel,
                        )
                        .unwrap();
                    }
                }
            };
            run(&hip);
            hip.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..200 {
                run(&hip);
            }
            hip.sync().unwrap();
            let us = t.elapsed().as_secs_f64() * 1e6 / 200.0;
            eprintln!(
                "{ty:?} {n_out}x{n_in}: {rows:2} rows {us:8.1} us ({:.1} us/row)",
                us / rows as f64
            );
        }
    }
}

// covers S19-R107
#[test]
fn the_tiled_q4_k_q5_k_matvec_equals_one_row_launches() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng::new(0x71ED);
    for ty in [GgmlType::Q4K, GgmlType::Q5K] {
        for (n_in, n_out) in [(256usize, 7usize), (768, 77), (2048, 130)] {
            let w = kquant_rows(&mut rng, ty, n_out, n_in, 0.05);
            let wbuf = hip.buffer(&w).unwrap();
            for rows in [2usize, 3, 4, 5, 8, 9, 16] {
                let x: Vec<f32> = (0..rows * n_in).map(|_| rng.unit() * 2.0).collect();
                let xbuf = hip.buffer(&f32_bytes(&x)).unwrap();
                let nb = n_in / 256;
                let (d, q) = (
                    hip.alloc(rows * nb * 4).unwrap(),
                    hip.alloc(rows * n_in).unwrap(),
                );
                hip.quantize_q8_k(&xbuf, &d, &q, rows * n_in).unwrap();
                let y = hip.alloc(rows * n_out * 4).unwrap();
                let sel = RowSel::rows(rows, n_in, nb, n_out);
                // SAFETY: the selection is plain (no ids or table) and the buffers cover the rows.
                unsafe {
                    hip.matvec_rows(ty, &wbuf, 0, RowsAct::Q8K(&d, &q), &y, n_in, n_out, &sel)
                        .unwrap();
                }
                let got = dl(&hip, &y, rows * n_out);
                for r in 0..rows {
                    let one = hip.alloc(n_out * 4).unwrap();
                    let (d1, q1) = (hip.alloc(nb * 4).unwrap(), hip.alloc(n_in).unwrap());
                    let xr = hip
                        .buffer(&f32_bytes(&x[r * n_in..(r + 1) * n_in]))
                        .unwrap();
                    hip.quantize_q8_k(&xr, &d1, &q1, n_in).unwrap();
                    hip.matvec_q8k(ty, &wbuf, &d1, &q1, &one, n_in, n_out)
                        .unwrap();
                    assert_eq!(
                        &got[r * n_out * 4..(r + 1) * n_out * 4],
                        &dl(&hip, &one, n_out)[..],
                        "{ty:?} {n_out}x{n_in}, {rows} rows, row {r}"
                    );
                }
            }
        }
    }
}

// covers S27-R023: the hardware's half conversion and packed dot product against the CPU's dot, for every finite block scale
#[test]
fn a_q8_0_matvec_equals_the_cpu_for_every_half_precision_scale() {
    let Some(hip) = required_hip() else { return };
    let scales: Vec<u16> = (0..=u16::MAX).filter(|h| h >> 10 & 0x1F != 0x1F).collect();
    let mut rng = Rng::new(0x5CA1E);
    let n_in = 32;
    let x: Vec<f32> = (0..n_in).map(|_| rng.unit() * 3.0).collect();
    let w: Vec<u8> = scales
        .iter()
        .enumerate()
        .flat_map(|(r, s)| {
            let q = (0..32).map(move |i| ((r * 31 + i * 97) % 255) as u8);
            s.to_le_bytes().into_iter().chain(q)
        })
        .collect();
    let (wbuf, xbuf) = (hip.buffer(&w).unwrap(), hip.buffer(&f32_bytes(&x)).unwrap());
    let (d, q) = (hip.alloc(2).unwrap(), hip.alloc(n_in).unwrap());
    let y = hip.alloc(scales.len() * 4).unwrap();
    hip.quantize_q8_0(&xbuf, &d, &q, n_in).unwrap();
    hip.matvec_q8_0_at(&wbuf, 0, &d, &q, &y, n_in, scales.len())
        .unwrap();
    let blocks = strata_engine::quant::quantize_q8_0(&x);
    let want: Vec<u8> = w
        .chunks(34)
        .flat_map(|row| {
            strata_gguf::vecdot::vec_dot_q8_0_scalar(
                GgmlType::Q8_0,
                row,
                &[strata_gguf::f16_to_f32(blocks[0].d)],
                &blocks[0].qs,
            )
            .unwrap()
            .to_le_bytes()
        })
        .collect();
    assert_eq!(dl(&hip, &y, scales.len()), want);
}
