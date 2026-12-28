//! ADR 0041: a size, stride or position past `i32` is refused by the wrapper that would pass it to a kernel, whose parameters are
//! `int`. Cut to 32 bits, `2^32 + n` is a plausible `n`, which no check in the kernels can tell from the real one.
//!
//! The list is every wrapper with an argument that no comparison with a buffer's size bounds.
use strata_gguf::GgmlType;

use crate::batch::ExpertTiles;
use crate::{
    Buffer, Hip, HipError, KvSide, RowSel, RowsAct, SideStream, count_buffer, count_device_bytes,
    device_buffers_made, live_device_buffers, live_device_bytes,
};

/// What is lost when a value is cut to 32 bits.
const CUT: usize = 1 << 32;
/// Not `freq_base ^ (-2 / n_rot)` for any shape here, so no table of angles is made.
const THETA: f32 = 0.5;

/// The engine's own factor for 8 rotated dimensions: the angles come from a table made on the host.
fn own_theta() -> f32 {
    let base = strata_engine::rope::RopeScaling::none().freq_base as f32;
    base.powf(-2.0 / 8.0)
}

struct Args {
    hip: Hip,
    /// Zeroed, and each far larger than the shapes below need.
    b: Vec<Buffer>,
    wrong: Vec<String>,
}

impl Args {
    fn open() -> Option<Self> {
        if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") {
            eprintln!("SKIP: STRATA_TEST_HIP=0");
            return None;
        }
        let Ok(hip) = Hip::open() else {
            eprintln!("SKIP: no HIP device");
            return None;
        };
        let zeros = vec![0; 1 << 20];
        let b = (0..14).map(|_| hip.buffer(&zeros).unwrap()).collect();
        Some(Self {
            hip,
            b,
            wrong: Vec::new(),
        })
    }

    /// Calls `f` with `good`, which has to work, then with each of the arguments in turn too large by [`CUT`].
    fn each<const N: usize>(
        &mut self,
        name: &str,
        good: [usize; N],
        f: impl Fn(&Hip, &[Buffer], [usize; N]) -> Result<(), HipError>,
    ) {
        if let Err(e) = f(&self.hip, &self.b, good) {
            self.wrong.push(format!("{name} refuses {good:?}: {e}"));
        }
        for i in 0..N {
            let mut args = good;
            args[i] += CUT;
            match f(&self.hip, &self.b, args) {
                Err(HipError::Invalid(_)) => {}
                r => self
                    .wrong
                    .push(format!("{name}, argument {i} of {args:?}: {r:?}")),
            }
        }
    }

    fn check(self) {
        self.hip.sync().unwrap();
        let n = self.wrong.len();
        assert!(n == 0, "{n} wrong:\n{}", self.wrong.join("\n"));
    }
}

// covers S11-R011
#[test]
fn one_row_launches_refuse_a_size_past_i32() {
    let Some(mut t) = Args::open() else { return };
    t.each("fill_zero", [8], |h, b, [n]| h.fill_zero(&b[0], n));
    t.each("silu_mul", [8], |h, b, [n]| h.silu_mul(&b[0], &b[1], n));
    t.each("silu_scale", [8], |h, b, [n]| h.silu_scale(&b[0], n, 1.0));
    t.each("add_inplace", [8], |h, b, [n]| {
        h.add_inplace(&b[0], &b[1], n)
    });
    t.each("gelu_mul", [8], |h, b, [n]| h.gelu_mul(&b[0], &b[1], n));
    t.each("scale_all", [8], |h, b, [n]| h.scale_all(&b[0], 1.0, n));
    t.each("relu_sq", [8], |h, b, [n]| h.relu_sq(&b[0], n));
    t.each("axpy_weight", [8], |h, b, [n]| {
        h.axpy_weight(&b[0], &b[1], 1.0, n)
    });
    t.each("argmax", [8], |h, b, [n]| h.argmax(&b[0], n, &b[1]));
    t.each("ple_add", [8], |h, b, [n]| {
        h.ple_add(&b[0], &b[1], &b[2], n)
    });
    t.each("layer_norm_bias", [8], |h, b, [n]| {
        h.layer_norm_bias(&b[0], &b[1], &b[2], n, 1e-6, &b[3])
    });
    t.each("scale_wts_by_expert", [4], |h, b, [used]| {
        // SAFETY: the test buffers are zeroed, so the id entries are 0 inside the scale table.
        unsafe { h.scale_wts_by_expert(&b[0], &b[1], &b[2], used) }
    });
    t.each("repeat", [8, 2], |h, b, [n, times]| {
        h.repeat(&b[0], n, times, &b[1])
    });
    t.each("hc_norm", [32, 4], |h, b, [e, s]| {
        h.hc_norm(&b[0], &b[1], e, s, 1e-6, &b[2])
    });
    t.each("hc_sum", [32, 4], |h, b, [e, s]| {
        h.hc_sum(&b[0], &b[1], e, s, &b[2])
    });
    t.each("hc_combine", [32, 4], |h, b, [e, s]| {
        h.hc_combine(&b[0], &b[1], &b[2], e, s)
    });
    t.each("ple_gates", [32, 4], |h, b, [e, s]| {
        h.ple_gates(&b[0], &b[1], e, s, 1.0, &b[2])
    });
    t.each("ple_gated", [32, 4], |h, b, [e, s]| {
        h.ple_gated(&b[0], &b[1], e, s, &b[2])
    });
    t.each("split_qgate", [2, 8], |h, b, [heads, hd]| {
        h.split_qgate(&b[0], &b[1], &b[2], heads, hd)
    });
    t.each("gdn_norm_gate", [2, 128], |h, b, [n_v, hd]| {
        h.gdn_norm_gate(&b[0], &b[1], &b[2], 1e-6, n_v, hd, true, &b[3])
    });
    t.each("embed", [8], |h, b, [e]| {
        h.embed(GgmlType::F32, &b[0], &[0, 0], &b[1], &b[2], e)
    });
    t.each("kda_out", [2, 8], |h, b, [heads, dk]| {
        h.kda_out(&b[0], &b[1], &b[2], &b[3], (heads, dk), 1e-6)
    });
    t.each("group_rms_norm", [8, 2], |h, b, [gw, ng]| {
        h.group_rms_norm(&b[0], &b[1], &b[2], gw, ng, 1e-6)
    });
    t.each("gelu_mul_fused", [8, 2], |h, b, [ff, used]| {
        h.gelu_mul_fused(&b[0], &b[1], ff, used)
    });
    t.each("rope_neox_tab", [2, 8, 8], |h, b, [heads, hd, rot]| {
        h.rope_neox_tab(&b[0], &b[1], (heads, hd, rot), &b[2])
    });
    t.each("swiglu_oai_ids", [2, 8], |h, b, [used, nff]| {
        // SAFETY: the zeroed buffers give ids 0 and 1 MiB bias tables.
        unsafe { h.swiglu_oai_ids(&b[0], &b[1], &b[2], &b[3], used, nff, &b[4]) }
    });
    t.each("swiglu_oai_pairs", [2, 8], |h, b, [pairs, nff]| {
        // SAFETY: the zeroed buffers give ids 0 and 1 MiB bias tables.
        unsafe { h.swiglu_oai_pairs(&b[0], &b[1], &b[2], &b[3], &b[4], pairs, nff, &b[5]) }
    });
    t.each("expert_split", [4, 2], |h, b, [k, used]| {
        // SAFETY: the zeroed ids are 0 and `b[2]` holds a 1 MiB host-bits table from offset 0.
        unsafe { h.expert_split(&b[0], &b[1], (&b[2], 0), k, used, &b[3]) }
    });
    t.each("matvec_q8_0", [32, 2], |h, b, [n_in, n_out]| {
        h.matvec_q8_0(&b[0], &b[1], &b[2], &b[3], n_in, n_out)
    });
    t.each("matvec_f32", [32, 2], |h, b, [n_in, n_out]| {
        h.matvec_f32(&b[0], &b[1], &b[2], n_in, n_out)
    });
    t.each(
        "mamba2_scan",
        [32, 32, 4, 4, 1],
        |h, b, [di, cd, ds, nh, ng]| {
            let w = (&b[2], &b[3], &b[4]);
            h.mamba2_scan(&b[0], &b[1], w, &b[5], &b[6], (di, cd, ds), (nh, ng))
        },
    );
    t.each("group_build", [4, 8], |h, b, [pairs, experts]| {
        h.group_build(&b[0], pairs, experts, &b[1], &b[2], &b[3])
    });
    t.each(
        "mmvq_grouped",
        [1, 256, 2, 4],
        |h, b, [x_div, n_in, n_out, tiles]| {
            let groups = (&b[3], &b[4], &b[5]);
            let shape = (n_in, n_out);
            // SAFETY: the zeroed `n_tiles` word is an empty tile table (no tile or perm entry is read), and the buffers
            // cover the one-expert weights and activation/output shapes.
            unsafe {
                h.mmvq_grouped(
                    GgmlType::Q4K,
                    &b[0],
                    1024,
                    &b[1],
                    x_div,
                    &b[2],
                    shape,
                    groups,
                    tiles,
                    None,
                )
            }
        },
    );
    // one tail cell and one block, whatever the ratio
    let r = t
        .hip
        .qsa_select(&t.b[0], &t.b[1], CUT + 4 + 1, CUT + 4, 2)
        .map(|_| ());
    if !matches!(r, Err(HipError::Invalid(_))) {
        t.wrong.push(format!("qsa_select, the ratio: {r:?}"));
    }
    t.check();
}

// covers S11-R011: apart, because this count is also the offset of the weights in `ids_wts`: let through, it ends the process with
// a memory fault of the device
#[test]
fn a_combination_of_experts_refuses_a_size_past_i32() {
    let Some(mut t) = Args::open() else { return };
    t.each("moe_combine", [2, 32], |h, b, [used, e]| {
        // SAFETY: the zeroed `ids_wts` ids are 0 and `b[1]` is a 1 MiB bias table.
        unsafe { h.moe_combine(&b[0], &b[1], &b[2], &b[3], &b[4], used, e) }
    });
    t.check();
}

// covers S11-R011
#[test]
fn launches_of_several_rows_refuse_a_size_past_i32() {
    let Some(mut t) = Args::open() else { return };
    t.each("add_bias_rows", [8, 2], |h, b, [n, rows]| {
        h.add_bias_rows(&b[0], &b[1], n, rows)
    });
    t.each("axpy_silu_gate", [8, 2], |h, b, [n, rows]| {
        h.axpy_silu_gate(&b[0], &b[1], &b[2], n, rows)
    });
    t.each(
        "axpy_weight_dev",
        [1, 4, 8, 2],
        |h, b, [slot, stride, n, rows]| {
            h.axpy_weight_dev(&b[0], &b[1], &b[2], slot, stride, n, rows)
        },
    );
    t.each("combine_pairs", [2, 8, 2], |h, b, [used, e, n]| {
        h.combine_pairs(&b[0], &b[1], &b[2], used, e, n)
    });
    t.each("moe_combine_rows", [2, 32, 2], |h, b, [used, e, rows]| {
        // SAFETY: the zeroed `ids` are 0 and `b[1]` is a 1 MiB bias table.
        unsafe { h.moe_combine_rows(&b[0], &b[1], &b[2], &b[3], &b[4], &b[5], used, e, rows) }
    });
    t.each("repeat_rows", [8, 2, 2], |h, b, [n, times, rows]| {
        h.repeat_rows(&b[0], n, times, &b[1], rows)
    });
    t.each("hc_norm_rows", [32, 4, 2], |h, b, [e, s, rows]| {
        h.hc_norm_rows(&b[0], &b[1], e, s, 1e-6, &b[2], rows)
    });
    t.each("hc_sum_rows", [32, 4, 2], |h, b, [e, s, rows]| {
        h.hc_sum_rows(&b[0], &b[1], e, s, &b[2], rows)
    });
    t.each("hc_combine_rows", [32, 4, 2], |h, b, [e, s, rows]| {
        h.hc_combine_rows(&b[0], &b[1], &b[2], e, s, rows)
    });
    t.each("ple_gates_rows", [32, 4, 2], |h, b, [e, s, rows]| {
        h.ple_gates_rows(&b[0], &b[1], e, s, 1.0, &b[2], rows)
    });
    t.each("ple_gated_rows", [32, 4, 2], |h, b, [e, s, rows]| {
        h.ple_gated_rows(&b[0], &b[1], e, s, &b[2], rows)
    });
    t.each("split_qgate_rows", [2, 8, 2], |h, b, [heads, hd, rows]| {
        h.split_qgate_rows(&b[0], &b[1], &b[2], heads, hd, rows)
    });
    t.each(
        "gdn_norm_gate_rows",
        [2, 128, 2],
        |h, b, [n_v, hd, rows]| {
            h.gdn_norm_gate_rows(&b[0], &b[1], &b[2], 1e-6, n_v, hd, true, &b[3], rows)
        },
    );
    t.each("head_sigmoid_gate", [2, 8, 2], |h, b, [heads, vd, rows]| {
        h.head_sigmoid_gate(&b[0], &b[1], (heads, vd), rows)
    });
    t.each("route_ds2", [2, 1, 2], |h, b, [groups, used, rows]| {
        let groups = (groups, used);
        h.route_ds2(
            &b[0], None, 8, 2, true, groups, true, 1.0, &b[1], &b[2], rows,
        )
    });
    t.each(
        "route_ds2 all",
        [8, 2, 1, 1, 2],
        |h, b, [n, k, groups, used, rows]| {
            let groups = (groups, used);
            h.route_ds2(
                &b[0], None, n, k, true, groups, true, 1.0, &b[1], &b[2], rows,
            )
        },
    );
    t.each(
        "gdn_delta_at",
        [0, 0, 0, 1, 1, 4],
        |h, b, [q, k, v, n_v, n_k, hd]| {
            h.gdn_delta_at(&b[0], &b[1], q, k, v, &b[2], &b[3], &b[4], n_v, n_k, hd)
        },
    );
    t.each(
        "gdn_delta_rows",
        [0, 256, 512, 1024, 2, 2, 128, 2],
        |h, b, [q, k, v, stride, n_v, n_k, hd, rows]| {
            h.gdn_delta_rows(
                &b[0],
                &b[1],
                (q, k, v),
                stride,
                &b[2],
                &b[3],
                &b[4],
                n_v,
                n_k,
                hd,
                rows,
            )
        },
    );
    let delta = [0, 256, 512, 1024, 2, 4];
    t.each(
        "gdn_delta_rows_x4",
        delta,
        |h, b, [q, k, v, stride, n_k, rows]| {
            let (s, w) = ((&b[0], &b[1]), (&b[2], &b[3], &b[4]));
            h.gdn_delta_rows_x4(s, (q, k, v), stride, w, (2, n_k), rows, None)
        },
    );
    t.each(
        "gdn_delta_rows_snap",
        delta,
        |h, b, [q, k, v, stride, n_k, rows]| {
            let (s, w) = ((&b[0], &b[1]), (&b[2], &b[3], &b[4]));
            h.gdn_delta_rows_snap(s, (q, k, v), stride, w, (2, n_k), rows, &b[5])
        },
    );
    // no tiles, so nothing is computed
    let zeros = || t.hip.buffer(&[0; 4096]).unwrap();
    let tiles = ExpertTiles {
        expert: zeros(),
        pairs: zeros(),
        ntiles: zeros(),
    };
    t.each(
        "bucket_matvec",
        [256, 2, 1, 4],
        |h, b, [n_in, n_out, div, np]| {
            // SAFETY: the zeroed `ntiles` word is an empty tile table (no tile entry is read or output written) and the
            // buffers cover the shapes and one-expert stride.
            unsafe {
                h.bucket_matvec(
                    GgmlType::Q4K,
                    &b[0],
                    1024,
                    &b[1],
                    &b[2],
                    &b[3],
                    n_in,
                    n_out,
                    div,
                    np,
                    &tiles,
                    None,
                )
            }
        },
    );
    t.check();
}

// covers S11-R011
#[test]
fn norms_and_routers_refuse_a_size_past_i32_in_both_modes() {
    let Some(mut t) = Args::open() else { return };
    for fast in [false, true] {
        t.hip.set_fast_matvec(fast);
        let name = |n: &str| format!("{n} (fast: {fast})");
        t.each(&name("rms_norm"), [8], |h, b, [n]| {
            h.rms_norm(&b[0], &b[1], n, 1e-6, &b[2])
        });
        t.each(&name("rms_norm_rows"), [8, 2], |h, b, [n, rows]| {
            h.rms_norm_rows(&b[0], &b[1], n, 1e-6, &b[2], rows)
        });
        t.each(&name("router"), [8], |h, b, [n]| {
            h.router(&b[0], n, 2, true, &b[1], &b[2], &b[3])
        });
        t.each(&name("router_rows"), [8, 2], |h, b, [n, rows]| {
            h.router_rows(&b[0], n, 2, true, &b[1], &b[2], &b[3], rows)
        });
    }
    t.each("router_fast", [8, 2, 2], |h, b, [n, k, rows]| {
        h.router_fast(&b[0], n, k, true, &b[1], &b[2], &b[3], rows)
    });
    t.check();
}

// covers S11-R011
#[test]
fn attention_and_indexer_launches_refuse_a_size_past_i32() {
    let Some(mut t) = Args::open() else { return };
    t.each("attention_sink", [8], |h, b, [n_swa]| {
        let (heads, hd) = (2, 8);
        h.attention_sink(
            &b[0], &b[1], &b[2], &b[3], 4, heads, heads, hd, &b[4], 16, &b[5], 2, n_swa, 0.35,
        )
    });
    t.each(
        "attention_split",
        [4, 0, 1, 2, 2, 8, 16],
        |h, b, [cells, swa, rows, heads, kv, hd, stride]| {
            h.attention_split(
                (&b[0], &b[1], &b[2]),
                (None, None),
                (cells, swa, rows),
                (heads, kv, hd),
                (&b[3], stride),
                &b[4],
                0.0,
            )
        },
    );
    t.each("attention_rows_win", [16, 0], |h, b, [ring, start]| {
        h.attention_rows_win(
            &b[0],
            &b[1],
            &b[2],
            (&b[3], &b[4]),
            ring,
            start,
            4,
            2,
            2,
            8,
            &b[5],
            16,
            &b[6],
            2,
        )
    });
    // fewer cells than a block: a larger ratio passes every comparison with the buffers
    t.each("indexer_scores_rows", [4], |h, b, [ratio]| {
        h.indexer_scores_rows(&b[0], &b[1], (8, ratio, 2), (1, 8), &b[2], 8)
    });
    t.each("qsa_select_rows", [4], |h, b, [ratio]| {
        h.qsa_select_rows(&b[0], &b[1], (12, ratio, 8, 2), 8)
    });
    t.check();
}

// covers S11-R011
#[test]
fn a_row_selection_past_i32_is_refused_by_the_product_it_is_given_to() {
    let Some(mut t) = Args::open() else { return };
    t.each(
        "RowSel, f32",
        [2, 32, 0, 2],
        |h, b, [rows, x, xd, y_stride]| {
            let sel = RowSel::rows(rows, x, xd, y_stride);
            // SAFETY: the selection is plain (no ids or table) and the buffers cover the good shape; overflowed
            // arguments are rejected by the wrapper before launch.
            unsafe {
                h.matvec_rows(
                    GgmlType::F32,
                    &b[0],
                    0,
                    RowsAct::F32(&b[1]),
                    &b[2],
                    32,
                    2,
                    &sel,
                )
            }
        },
    );
    t.each(
        "RowSel, q8_0 experts",
        [2, 32, 1, 2, 1, 2],
        |h, b, [rows, x, xd, y_stride, slot, ids]| {
            // SAFETY: `b[4]` holds the zeroed id entries (expert 0) for the good 2x2 id layout inside `b[0]`'s
            // 1 MiB stack; an overflowed row/id layout is refused by the wrapper before launch.
            let sel =
                unsafe { RowSel::rows(rows, x, xd, y_stride).with_experts(&b[4], slot, ids, 1024) };
            let act = RowsAct::Q8_0(&b[1], &b[2]);
            // SAFETY: the selection above satisfies its contract for `b[0]` and the activation/output buffers.
            unsafe { h.matvec_rows(GgmlType::Q8_0, &b[0], 0, act, &b[3], 32, 2, &sel) }
        },
    );
    t.check();
}

// covers S11-R011
#[test]
fn rotations_refuse_a_size_or_position_past_i32() {
    let Some(mut t) = Args::open() else { return };
    t.each("rope", [2, 8, 8], |h, b, [heads, hd, rot]| {
        h.rope(&b[0], heads, hd, rot, 0, THETA, false, &b[1])
    });
    t.each("qk_norm_rope", [2, 8, 8], |h, b, [heads, hd, rot]| {
        h.qk_norm_rope(&b[0], &b[1], heads, hd, rot, 1e-6, 0, THETA, None, &b[2])
    });
    t.each(
        "rope_rows",
        [2, 8, 8, 3, 2],
        |h, b, [heads, hd, rot, pos, rows]| {
            h.rope_rows(&b[0], heads, hd, rot, pos, THETA, false, &b[1], rows)
        },
    );
    t.each(
        "qk_norm_rope_rows",
        [2, 8, 8, 3, 2],
        |h, b, [heads, hd, rot, pos, rows]| {
            let (x, gain, out) = (&b[0], &b[1], &b[2]);
            h.qk_norm_rope_rows(x, gain, heads, hd, rot, 1e-6, pos, THETA, None, out, rows)
        },
    );
    // this one always reads the table; its rows are those of the next test
    t.each("mla_q", [2, 8, 8, 3], |h, b, [heads, nope, rp, pos]| {
        let at = (pos, 2);
        h.mla_q(&b[0], &b[1], &b[2], heads, nope, rp, at, own_theta())
    });

    let last = i32::MAX as u32;
    let (h, b) = (&t.hip, &t.b);
    let rope = |pos| h.rope(&b[0], 2, 8, 8, pos, THETA, false, &b[1]);
    let normed = |pos| h.qk_norm_rope(&b[0], &b[1], 2, 8, 8, 1e-6, pos, THETA, None, &b[2]);
    assert_eq!((rope(last), normed(last)), (Ok(()), Ok(())));
    assert!(matches!(rope(last + 1), Err(HipError::Invalid(_))));
    assert!(matches!(normed(last + 1), Err(HipError::Invalid(_))));
    t.check();
}

// covers ADR 0060 D6: the failed-quiesce path leaves the allocation and both accounting counters allocated
#[test]
fn a_preserved_buffer_keeps_its_allocation_accounting() {
    let live0 = live_device_buffers();
    let made0 = device_buffers_made();
    let bytes0 = live_device_bytes();
    let mut b = Buffer {
        ptr: std::ptr::null_mut(),
        bytes: 64,
        host: false,
        packed: false,
        pack_code: 0,
        aux: None,
        preserve: false,
    };
    count_buffer(1);
    count_device_bytes(64);
    assert_eq!(live_device_buffers(), live0 + 1);
    assert_eq!(live_device_bytes(), bytes0 + 64);
    assert_eq!(device_buffers_made(), made0 + 1);
    b.preserve_on_error();
    b.preserve_on_error();
    drop(b);
    assert_eq!(
        live_device_buffers(),
        live0 + 1,
        "the leaked buffer stays counted"
    );
    assert_eq!(
        live_device_bytes(),
        bytes0 + 64,
        "the leaked device bytes stay counted"
    );
    assert_eq!(
        device_buffers_made(),
        made0 + 1,
        "drop does not make a new allocation"
    );
    // leave the test process's global device-byte account as it was; the preserved allocation is intentionally never freed
    count_buffer(-1);
    count_device_bytes(-64);
    assert_eq!(live_device_buffers(), live0);
    assert_eq!(live_device_bytes(), bytes0);
}

// covers ADR 0060 D5: an int8/q4 packed cache's per-head f32 scale rows in `aux` are part of every host-checked range
#[test]
fn packed_kv_aux_scale_ranges_are_checked() {
    let Some(t) = Args::open() else { return };
    let hip = &t.hip;
    let (nkv, hd) = (1usize, 4usize);
    let z = |n: usize| hip.buffer(&vec![0u8; n]).unwrap();
    hip.set_fast_matvec(false);
    for code in [2, 3] {
        hip.set_kv_format(code, code);
        let cells = 2usize;
        let mut kc = hip.kv_cache_buffer(cells, nkv, hd, KvSide::Keys).unwrap();
        let vc = hip.kv_cache_buffer(cells, nkv, hd, KvSide::Values).unwrap();
        // Two cell-heads need 8 bytes of f32 scales; keep the main rows full and shorten only `aux` by one scale.
        kc.aux = Some(Box::new(hip.alloc(cells * nkv * 4 - 4).unwrap()));
        let q = z(nkv * hd * 4);
        let sc = z(cells * 4);
        let out = z(hd * 4);
        assert!(matches!(
            hip.attention_rows(&q, &kc, &vc, cells, 1, nkv, hd, &sc, cells, &out, 1),
            Err(HipError::Invalid(_))
        ));
        let sinks = z(4);
        assert!(matches!(
            hip.attention_sink(
                &q, &kc, &vc, &sinks, cells, 1, nkv, hd, &sc, cells, &out, 1, 0, 0.0,
            ),
            Err(HipError::Invalid(_))
        ));
        // SAFETY: the short aux scale buffer is refused before any launch reads it.
        let short_attention =
            unsafe { hip.attention(&q, &kc, &vc, None, None, cells, 1, nkv, hd, &sc, &out) };
        assert!(matches!(short_attention, Err(HipError::Invalid(_))));

        let (kl, rp) = (4usize, 2usize);
        let mut kc_mla = hip
            .kv_cache_buffer(cells, 1, kl + rp, KvSide::Keys)
            .unwrap();
        kc_mla.aux = Some(Box::new(hip.alloc(cells * 4 - 4).unwrap()));
        let qa = z(kl * 4);
        let qpe = z(rp * 4);
        let lat = z(kl * 4);
        let part = z(Hip::mla_part_floats(cells, 1, 1, kl) * 4);
        // SAFETY: the short aux scale buffer is refused before any launch reads it.
        let short_mla = unsafe {
            hip.mla_attention_split(
                &qa,
                &qpe,
                &kc_mla,
                (cells, 1),
                1,
                (kl, rp),
                &part,
                &lat,
                1.0,
                None,
            )
        };
        assert!(matches!(short_mla, Err(HipError::Invalid(_))));

        let ring = 4usize;
        let mut kring = hip.kv_cache_buffer(ring, nkv, hd, KvSide::Keys).unwrap();
        let vring = hip.kv_cache_buffer(ring, nkv, hd, KvSide::Values).unwrap();
        kring.aux = Some(Box::new(hip.alloc(ring * nkv * 4 - 4).unwrap()));
        let host = z(nkv * hd * 4);
        let sc_win = z(2 * 4);
        assert!(matches!(
            hip.attention_rows_win(
                &q,
                &kring,
                &vring,
                (&host, &host),
                ring,
                1,
                2,
                1,
                nkv,
                hd,
                &sc_win,
                2,
                &out,
                1,
            ),
            Err(HipError::Invalid(_))
        ));

        // The KV writers validate the same main+aux ranges: cell 1 of `kc` needs the second scale and two
        // cells of `kc` need both scales.
        let source = z(nkv * hd * 4);
        assert!(matches!(
            hip.kv_append(&source, &source, &kc, &vc, nkv, hd, 1),
            Err(HipError::Invalid(_))
        ));
        let source2 = z(2 * nkv * hd * 4);
        assert!(matches!(
            hip.kv_append_rows(&source2, &source2, &kc, &vc, nkv, hd, 0, 2),
            Err(HipError::Invalid(_))
        ));
        let packed_src = z(2 * hd * 4);
        assert!(matches!(
            hip.kv_pack_rows(&packed_src, &kc, hd, 0, 2),
            Err(HipError::Invalid(_))
        ));
        let mla_src = z(2 * (kl + rp) * 4);
        let norm_w = z(kl * 4);
        assert!(matches!(
            hip.mla_cache_rows(&mla_src, &norm_w, &kc_mla, (kl, rp), 1e-6, (0, 2), 1.0),
            Err(HipError::Invalid(_))
        ));
    }
    hip.set_kv_format(0, 0);
}

// covers ADR 0060 D6: a marked side stream skips both its drop sync and destroy
#[test]
fn a_preserved_side_stream_is_left_alive_on_drop() {
    let mut side = SideStream {
        stream: std::ptr::null_mut(),
        preserve: false,
    };
    side.preserve_on_error();
    assert!(side.preserve);
    drop(side);
}

// covers S11-R011: the first position past `i32` and the last inside it, by the position of the last row
#[test]
fn the_angles_of_a_position_past_i32_are_refused() {
    let Some(mut t) = Args::open() else { return };
    let last = i32::MAX as usize;
    // (first position, rows, step) and whether the last row's position is inside
    let cases = [
        (last, 1, 1, true),
        (last - 1, 2, 1, true),
        (last - 8, 3, 4, true),
        // one row has one position whatever the step
        (last, 1, usize::MAX, true),
        (0, 0, 1, true),
        (last, 2, 1, false),
        (last + 1, 1, 1, false),
        (last - 7, 3, 4, false),
        (CUT, 1, 1, false),
        (usize::MAX, 2, 1, false),
        (0, 2, usize::MAX, false),
        (8, 3, usize::MAX / 2, false),
        // last: let through, it is a table of 128 GiB on the host
        (0, CUT, 1, false),
    ];
    // the engine's own angles come from a table of the host, others are computed by the kernel from the position
    for theta in [own_theta(), THETA] {
        for (pos, rows, step, inside) in cases {
            // the sum of a build with overflow checks must not panic either
            let r = t.hip.rope_cfg_step(8, pos, rows, step, theta);
            let as_said = match &r {
                Ok(_) => inside,
                Err(HipError::Invalid(_)) => !inside,
                Err(_) => false,
            };
            if !as_said {
                t.wrong.push(format!(
                    "rope_cfg_step at {pos}, {rows} rows, step {step}, theta {theta}: {r:?}"
                ));
            }
        }
    }
    t.check();
}
