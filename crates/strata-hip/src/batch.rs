//! Token-batched and expert-indexed launches of the exact kernels (ADR 0019 addendum): `rows` tokens in one launch, and
//! the routed expert of each token chosen on the device from an id array, so a layer's MoE block needs no host round
//! trip. The arithmetic of every output element is the single-token kernel's (the row index only moves the pointers),
//! so a chunk's results equal the token-by-token path's bit for bit.

use strata_gguf::GgmlType;

use crate::shapes::{
    check_rotated, check_top_k, conv_need, delta_need, last_position, q8_0_aligned, q8_1_aligned,
    split_min_cells,
};
use crate::{Buffer, Hip, HipError, check, ffi};

/// The tile table of one expert-bucketed chunk: `expert[k]` is tile `k`'s expert, `pairs[4k..4k+4]` its pairs (-1
/// unused) and `ntiles[0]` the number of tiles (written on the device by [`Hip::bucket_build`]).
pub struct ExpertTiles {
    pub(crate) expert: Buffer,
    pub(crate) pairs: Buffer,
    pub(crate) ntiles: Buffer,
}

/// Which rows of a token-batched launch read which data (see `RowSel` in `kernels.hip`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RowSel {
    rows: i32,
    x_stride: i32,
    xd_stride: i32,
    y_stride: i32,
    eids: *const i32,
    eslot: i32,
    eid_stride: i32,
    per_expert: usize,
    /// The expert table (ADR 0021 stage 1): with `eids` set, expert `e`'s bytes are at `eptrs[e]`. Null: the stride.
    eptrs: *const *const u8,
}

// The kernel's `RowSel` (`kernels.hip`) has the same layout: four ints, the id pointer, two ints, the stride, then the
// table pointer at byte 40 (both sides assert it).
const _: () = assert!(std::mem::size_of::<RowSel>() == 48);
const _: () = assert!(std::mem::offset_of!(RowSel, eptrs) == 40);

impl RowSel {
    /// An overflow stays representable in the C layout and is refused by the launch, whose API returns `Result`.
    fn int(n: usize) -> i32 {
        i32::try_from(n).unwrap_or(-1)
    }

    fn check(&self) -> Result<(), HipError> {
        if ![
            self.rows,
            self.x_stride,
            self.xd_stride,
            self.y_stride,
            self.eslot,
            self.eid_stride,
        ]
        .into_iter()
        .all(|n| n >= 0)
        {
            return Err(HipError::Invalid(
                "a row selection argument is past i32::MAX".into(),
            ));
        }
        if !self.eids.is_null() && (self.eid_stride < 1 || self.eslot >= self.eid_stride) {
            return Err(HipError::Invalid(format!(
                "a row selection names expert ids at slot {} with stride {}",
                self.eslot, self.eid_stride
            )));
        }
        Ok(())
    }

    /// The largest cell count one row at `stride` cells apart can reach with `per_row` cells read or written, checked:
    /// `None` for no rows or an overflowing layout.
    fn last_need(&self, stride: usize, per_row: usize) -> Option<usize> {
        let rows = usize::try_from(self.rows).ok()?;
        rows.checked_sub(1)?
            .checked_mul(stride)?
            .checked_add(per_row)
    }

    /// `rows` tokens whose activations are `x_stride` values apart (and `xd_stride` quantisation scales apart) and whose
    /// outputs are `y_stride` values apart. The weights are the same for every row.
    #[must_use]
    pub fn rows(rows: usize, x_stride: usize, xd_stride: usize, y_stride: usize) -> Self {
        Self {
            rows: Self::int(rows),
            x_stride: Self::int(x_stride),
            xd_stride: Self::int(xd_stride),
            y_stride: Self::int(y_stride),
            eids: std::ptr::null(),
            eslot: 0,
            eid_stride: 0,
            per_expert: 0,
            eptrs: std::ptr::null(),
        }
    }

    /// Row `r` reads expert `ids[r * id_stride + slot]` of a stack whose experts are `per_expert` bytes apart.
    ///
    /// # Safety
    /// `ids` must be a live buffer. In every launch that accepts the returned selection (its arguments within the C
    /// `int` bounds checked by [`Hip::matvec_rows`] / [`Hip::matvec_q8k_pair_rows`]), `slot < id_stride` with
    /// `id_stride >= 1` (the wrappers enforce this and reject a bad slot/stride before launch), the last id index read is
    /// `(rows - 1) * id_stride + slot`, so `ids` must hold at least `(rows - 1) * id_stride + slot + 1` i32 entries,
    /// and every selected id value must be a non-negative expert index whose `id * per_expert + weight_bytes` lies
    /// inside the weight stack passed to that launch. The caller must keep this invariant for every consumer of the
    /// returned selection (for example, ids written by a router whose expert count matches the matrix's expert stack). A
    /// selection carrying an out-of-`int` `slot` or `id_stride` is refused by the consumer before any device read, so it
    /// need not have a live id range.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, RowSel};
    /// fn needs_unsafe(ids: &Buffer) {
    ///     let _ = RowSel::rows(1, 0, 0, 1).with_experts(ids, 0, 1, 1);
    /// }
    /// ```
    #[must_use]
    // SAFETY: the caller's contract above covers the device ids and weight stack of every consumer.
    pub unsafe fn with_experts(
        mut self,
        ids: &Buffer,
        slot: usize,
        id_stride: usize,
        per_expert: usize,
    ) -> Self {
        self.eids = ids.ptr.cast();
        self.eslot = Self::int(slot);
        self.eid_stride = Self::int(id_stride);
        self.per_expert = per_expert;
        self
    }

    /// Reads the experts through `table` (ADR 0021 stage 1) instead of the stride of [`Self::with_experts`]: `table`
    /// holds one device address (8 bytes) per expert, and expert `e`'s bytes are at the address in entry `e`. The stride
    /// stays set, so a launch that ignored the table would read the stride layout.
    ///
    /// # Safety
    /// `table` must be live memory accessible to the device (video or pinned host) holding one 8-byte address per
    /// expert that a consumer can select, and every entry it contains must point to at least the weight bytes of one
    /// expert in a live device or pinned host allocation that outlives the launch. The table's producer (for example the
    /// model's placement table or the stager's pinned table) must keep those allocations alive for every use of the
    /// returned selection.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, RowSel};
    /// fn needs_unsafe(table: &Buffer) {
    ///     let _ = RowSel::rows(1, 0, 0, 1).with_table(table);
    /// }
    /// ```
    #[must_use]
    // SAFETY: the caller's contract above covers the device table entries and pointed-to expert bytes.
    pub unsafe fn with_table(mut self, table: &Buffer) -> Self {
        self.eptrs = table.ptr.cast();
        self
    }
}

/// Activations of one expert that a grouped launch takes at most from one read of it (`kGroupActs` in `kernels.hip`).
pub(crate) const GROUP_ACTS: usize = 4;
/// Bytes of a group in the table: its expert, its first row and their number, `i32` each.
pub(crate) const GROUP_BYTES: usize = 12;

/// The rows of a launch grouped by expert, uploaded by [`Hip::expert_groups`]. Nothing may write to the table while this is in use:
/// the kernel takes its indices from there.
pub(crate) struct ExpertGroups<'a> {
    table: &'a Buffer,
    groups: usize,
    rows: usize,
    /// The most rows a group has: 1 or [`GROUP_ACTS`]. The kernel has a form for each.
    acts: usize,
    /// One more than the largest expert in the table.
    experts: usize,
}

/// A token-batched activation for a matvec: f32 values (F32/F16/BF16 weights) or a quantised copy.
#[derive(Clone, Copy, Debug)]
pub enum RowsAct<'a> {
    /// Rows of f32 values.
    F32(&'a Buffer),
    /// Q8_0 quantised rows: f16 scales, int8 quants.
    Q8_0(&'a Buffer, &'a Buffer),
    /// Q8_K quantised rows: f32 scales, int8 quants.
    Q8K(&'a Buffer, &'a Buffer),
}

/// Complete blocks of `ratio` cells the last of `rows` rows sees, the first seeing `cells0`; `usize::MAX` when the count wraps.
fn widest_row_blocks(cells0: usize, rows: usize, ratio: usize) -> usize {
    cells0
        .checked_add(rows)
        .map_or(usize::MAX, |n| n.saturating_sub(1) / ratio.max(1))
}

/// The last row's cell index reaches C as part of the row geometry, so it must fit even when each argument does.
fn check_last_row(cells0: usize, rows: usize) -> Result<(), HipError> {
    if rows > 0 && last_position(cells0, rows, 1).is_none() {
        return Err(HipError::Invalid(format!(
            "the last of {rows} rows from {cells0} cells is past i32::MAX"
        )));
    }
    Ok(())
}

/// The kind id the exact Q8_K kernels switch on (GGML's ids, except IQ4_XS is 30 and IQ1_M 29), or `None` for a kind
/// they do not run.
pub(crate) fn exact_q8k_id(kind: GgmlType) -> Option<i32> {
    Some(match kind {
        GgmlType::Q2K => 10,
        GgmlType::Q3K => 11,
        GgmlType::Q4K => 12,
        GgmlType::Q5K => 13,
        GgmlType::Q6K => 14,
        GgmlType::Iq2Xxs => 16,
        GgmlType::Iq2Xs => 17,
        GgmlType::Iq3Xxs => 18,
        GgmlType::Iq3S => 21,
        GgmlType::Iq2S => 22,
        GgmlType::Iq4Xs => 30,
        GgmlType::Iq1M => 29,
        _ => return None,
    })
}

/// [`exact_q8k_id`], or the error of a wrapper that was given another kind.
pub(crate) fn exact_q8k(kind: GgmlType) -> Result<i32, HipError> {
    exact_q8k_id(kind)
        .ok_or_else(|| HipError::Invalid(format!("{} has no Q8_K matvec", kind.name())))
}

impl Hip {
    /// Two routed K-quant/IQ matrices of one shape that read the same Q8_K activation row and the same expert ids, in one
    /// launch (`sel1` and `sel2` are their [`RowSel`]s: broadcast activation, expert ids): the outputs equal two
    /// [`Self::matvec_rows`] calls bit for bit.
    ///
    /// # Safety
    /// In every call that passes the host's shape and buffer checks, both selections must satisfy the
    /// [`RowSel::with_experts`] / [`RowSel::with_table`] contracts against `w1`/`w2`: their device id lists must contain
    /// only expert ids in `0..expert_count` for the respective weight buffer (or table entries pointing at valid experts
    /// of the required shape), for every row of both selections, and their tables must stay alive for the launch. The id
    /// and table pointers are device-resident and cannot be range-checked on the host; the wrapper refuses a bad shape
    /// or `RowSel` before launching.
    ///
    /// ```compile_fail
    /// use strata_gguf::GgmlType;
    /// use strata_hip::{Buffer, Hip, RowSel};
    /// fn needs_unsafe(h: &Hip, w1: &Buffer, w2: &Buffer, xd: &Buffer, xq: &Buffer, y1: &Buffer, y2: &Buffer) {
    ///     let sel = RowSel::rows(1, 0, 0, 1);
    ///     let _ = h.matvec_q8k_pair_rows(GgmlType::Q4K, (w1, w2), (xd, xq), (y1, y2), 256, 1, (&sel, &sel));
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a kind this launch does not take or a weight range outside a buffer; [`HipError::Hip`] on a
    /// launch failure.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers both selections' device ids and pointer tables.
    pub unsafe fn matvec_q8k_pair_rows(
        &self,
        kind: GgmlType,
        (w1, w2): (&Buffer, &Buffer),
        (xd, xq): (&Buffer, &Buffer),
        (y1, y2): (&Buffer, &Buffer),
        n_in: usize,
        n_out: usize,
        (sel1, sel2): (&RowSel, &RowSel),
    ) -> Result<(), HipError> {
        sel1.check()?;
        sel2.check()?;
        crate::int_args(&[n_in, n_out])?;
        // the pair launch is the routed broadcast-activation form only: both selections must read the one activation
        // row in `xd`/`xq` (strides 0), name experts, and write distinct non-overlapping output strides.
        if sel1.rows < 1 || sel1.rows != sel2.rows {
            return Err(HipError::Invalid(format!(
                "pair matvec needs one positive row count for both selections, not {} and {}",
                sel1.rows, sel2.rows
            )));
        }
        if sel1.x_stride != 0 || sel2.x_stride != 0 || sel1.xd_stride != 0 || sel2.xd_stride != 0 {
            return Err(HipError::Invalid(
                "pair matvec takes a broadcast activation: x_stride and xd_stride must both be 0"
                    .into(),
            ));
        }
        if sel1.eids.is_null() || sel2.eids.is_null() {
            return Err(HipError::Invalid(
                "pair matvec needs expert ids on both selections".into(),
            ));
        }
        if sel1.eid_stride < 1
            || sel2.eid_stride < 1
            || (sel1.y_stride as usize) < n_out
            || (sel2.y_stride as usize) < n_out
        {
            return Err(HipError::Invalid(format!(
                "pair matvec strides: id strides {} and {}, output strides {} and {} for {n_out} outputs",
                sel1.eid_stride, sel2.eid_stride, sel1.y_stride, sel2.y_stride
            )));
        }
        let ty = exact_q8k(kind)?;
        let need = crate::shapes::matvec_need(kind, n_in, n_out, 1)?;
        need.check("pair matvec", &[(w1, 0), (w2, 0)], &[], &[])?;
        for (name, w, sel) in [("first", w1, sel1), ("second", w2, sel2)] {
            if !sel.eids.is_null()
                && sel.eptrs.is_null()
                && !(need.weights <= sel.per_expert && sel.per_expert <= w.bytes)
            {
                return Err(HipError::Invalid(format!(
                    "pair matvec {name} selection: expert stride {} outside {}..={} bytes",
                    sel.per_expert, need.weights, w.bytes
                )));
            }
        }
        let Some(act) = crate::shapes::q8_k_aligned(n_in) else {
            return Err(HipError::Invalid(format!(
                "pair matvec needs whole 256-blocks, not {n_in}"
            )));
        };
        crate::shapes::check_activation("pair matvec", xd, act.scales)?;
        crate::shapes::check_activation("pair matvec", xq, act.data)?;
        for (name, y, sel) in [("pair matvec y1", y1, sel1), ("pair matvec y2", y2, sel2)] {
            let Some(need) = sel.last_need(sel.y_stride as usize, n_out) else {
                return Err(HipError::Invalid(format!(
                    "{name}: no rows or a row layout that overflows"
                )));
            };
            if !crate::f32_fits(0, need, y.bytes) {
                return Err(HipError::Invalid(format!(
                    "{name}: {need} output values in a {}-byte buffer",
                    y.bytes
                )));
            }
        }
        // SAFETY: the checked weights, activation blocks and output ranges fit their buffers; the launch checks the
        // expert id/table layout and the remaining strides.
        check("matvec_q8k_pair_rows", unsafe {
            ffi::strata_hip_matvec_q8k_pair_rows(
                ty,
                w1.ptr.cast(),
                w2.ptr.cast(),
                xd.ptr.cast(),
                xq.ptr.cast(),
                y1.ptr.cast(),
                y2.ptr.cast(),
                n_in as i32,
                n_out as i32,
                sel1,
                sel2,
                self.stream,
            )
        })
    }

    /// A token-batched exact matvec: `y[r] = W(expert of row r) * x[r]` for every row of `sel`, over the weights at
    /// `offset` bytes of `w`. The kind picks the kernel and the activation form it needs.
    ///
    /// # Safety
    /// In every call that passes the host's argument and buffer checks, if `sel` carries expert ids (`with_experts`) or
    /// an expert pointer table (`with_table`), every selected id must be a valid expert index for the weights at
    /// `offset` of `w` (or every table entry must point to a valid expert of that geometry), as required by
    /// [`RowSel::with_experts`] and [`RowSel::with_table`]. Their buffers and pointed-to allocations must stay live for
    /// the launch. Without ids or a table the weights are read at `offset` alone and this requirement is empty. With ids
    /// and no table the expert stack starts at `w.ptr + offset`, so `per_expert` must lie between one matrix's weight
    /// bytes and the remaining `w.bytes - offset` bytes; the host checks every buffer range it can see, and the wrapper
    /// refuses a bad `RowSel` or buffer before launching. The device id/table contents and the external `ids` buffer's
    /// length (not retained by `RowSel`) cannot be read on the host without a synchronisation.
    ///
    /// ```compile_fail
    /// use strata_gguf::GgmlType;
    /// use strata_hip::{Buffer, Hip, RowSel, RowsAct};
    /// fn needs_unsafe(h: &Hip, w: &Buffer, x: &Buffer, y: &Buffer) {
    ///     let sel = RowSel::rows(1, 32, 0, 1);
    ///     let _ = h.matvec_rows(GgmlType::F32, w, 0, RowsAct::F32(x), y, 32, 1, &sel);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a kind without an exact kernel, an activation of the wrong form, or a host-checkable
    /// range outside its buffer; [`HipError::Hip`] on a launch failure. The caller sizes `x`, `y` and the expert ids for
    /// `sel`.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the selection's device ids and pointer table.
    pub unsafe fn matvec_rows(
        &self,
        kind: GgmlType,
        w: &Buffer,
        offset: usize,
        act: RowsAct<'_>,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        sel: &RowSel,
    ) -> Result<(), HipError> {
        sel.check()?;
        crate::int_args(&[n_in, n_out])?;
        // The single-row `_at` wrappers check the whole range; this row-batched one only checked the offset, so a
        // caller could launch a read past the buffer (a safe API must not do that).
        let need = crate::shapes::matvec_need(kind, n_in, n_out, 1)?;
        need.check("matvec", &[(w, offset)], &[], &[])?;
        if !sel.eids.is_null() && sel.eptrs.is_null() {
            let available = w.bytes.saturating_sub(offset);
            if !(need.weights <= sel.per_expert && sel.per_expert <= available) {
                return Err(HipError::Invalid(format!(
                    "matvec: expert stride {} outside {}..={available} remaining bytes at offset {offset}",
                    sel.per_expert, need.weights
                )));
            }
        }
        let Some(out_need) = sel.last_need(sel.y_stride as usize, n_out) else {
            return Err(HipError::Invalid(
                "matvec: no rows or an output layout that overflows".into(),
            ));
        };
        if !crate::f32_fits(0, out_need, y.bytes) {
            return Err(HipError::Invalid(format!(
                "matvec: the output needs {out_need} values in a {}-byte buffer",
                y.bytes
            )));
        }
        let x_need = || sel.last_need(sel.x_stride as usize, n_in);
        let xd_need = |per_row: usize| sel.last_need(sel.xd_stride as usize, per_row);
        match (kind, act) {
            (GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16, RowsAct::F32(x)) => {
                let Some(need) = x_need() else {
                    return Err(HipError::Invalid(
                        "matvec: no rows or an activation layout that overflows".into(),
                    ));
                };
                if !crate::f32_fits(0, need, x.bytes) {
                    return Err(HipError::Invalid(format!(
                        "matvec: the activation needs {need} values in a {}-byte buffer",
                        x.bytes
                    )));
                }
            }
            (kind, RowsAct::Q8_0(d, qs))
                if !matches!(kind, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) =>
            {
                let (Some(quants), Some(scales)) = (x_need(), xd_need(n_in / 32)) else {
                    return Err(HipError::Invalid(
                        "matvec: no rows or a Q8_0 activation layout that overflows".into(),
                    ));
                };
                if qs.bytes < quants || !crate::cells_fit(0, scales, 2, d.bytes) {
                    return Err(HipError::Invalid(format!(
                        "matvec: the Q8_0 activation needs {quants} quants and {scales} f16 scales"
                    )));
                }
            }
            (kind, RowsAct::Q8K(d, qs))
                if !matches!(kind, GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16) =>
            {
                let (Some(quants), Some(scales)) = (x_need(), xd_need(n_in / 256)) else {
                    return Err(HipError::Invalid(
                        "matvec: no rows or a Q8_K activation layout that overflows".into(),
                    ));
                };
                if qs.bytes < quants || !crate::f32_fits(0, scales, d.bytes) {
                    return Err(HipError::Invalid(format!(
                        "matvec: the Q8_K activation needs {quants} quants and {scales} f32 scales"
                    )));
                }
            }
            _ => {}
        }
        // SAFETY: `offset` is inside the buffer; the activation and output ranges are checked above, and the expert
        // ids/table are the device producer's contract as for the single-token launches.
        let wp = unsafe { w.ptr.cast::<u8>().add(offset) };
        let bad = |what: &str| HipError::Invalid(format!("{} matvec needs {what}", kind.name()));
        match (kind, act) {
            // SAFETY: as above; the kernel reads `n_in` inputs per row and writes `n_out` outputs per row.
            (GgmlType::F32, RowsAct::F32(x)) => check("matvec_f32_rows", unsafe {
                ffi::strata_hip_matvec_f32_rows(
                    wp.cast(),
                    x.ptr.cast(),
                    y.ptr.cast(),
                    n_in as i32,
                    n_out as i32,
                    sel,
                    self.stream,
                )
            }),
            // SAFETY: as above; the kernel reads `n_in` inputs per row and writes `n_out` outputs per row.
            (GgmlType::F16, RowsAct::F32(x)) => check("matvec_f16_rows", unsafe {
                ffi::strata_hip_matvec_f16_rows(
                    wp.cast(),
                    x.ptr.cast(),
                    y.ptr.cast(),
                    n_in as i32,
                    n_out as i32,
                    sel,
                    self.stream,
                )
            }),
            // SAFETY: as above; the kernel reads `n_in` inputs per row and writes `n_out` outputs per row.
            (GgmlType::Bf16, RowsAct::F32(x)) => check("matvec_bf16_rows", unsafe {
                ffi::strata_hip_matvec_bf16_rows(
                    wp.cast(),
                    x.ptr.cast(),
                    y.ptr.cast(),
                    n_in as i32,
                    n_out as i32,
                    sel,
                    self.stream,
                )
            }),
            // SAFETY: as above; the kernel reads `n_in` inputs per row and writes `n_out` outputs per row.
            (
                GgmlType::Iq4Nl
                | GgmlType::Q2_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q4_1
                | GgmlType::Q5_1
                | GgmlType::Mxfp4,
                RowsAct::Q8_0(d, qs),
            ) => {
                // SAFETY: as above; the kernel reads `n_in` quants and their scales per row.
                check("matvec_q80act_rows", unsafe {
                    ffi::strata_hip_matvec_q80act_rows(
                        match kind {
                            GgmlType::Iq4Nl => 40,
                            GgmlType::Q4_0 => 42,
                            GgmlType::Q5_0 => 43,
                            GgmlType::Q4_1 => 45,
                            GgmlType::Q5_1 => 46,
                            GgmlType::Mxfp4 => 44,
                            _ => 41,
                        },
                        wp,
                        d.ptr.cast(),
                        qs.ptr.cast(),
                        y.ptr.cast(),
                        n_in as i32,
                        n_out as i32,
                        sel,
                        self.stream,
                    )
                })
            }
            // SAFETY: as above; the kernel reads `n_in` quants and their scales per row.
            (GgmlType::Q8_0, RowsAct::Q8_0(d, qs)) => check("matvec_q8_0_rows", unsafe {
                ffi::strata_hip_matvec_q8_0_rows(
                    wp,
                    d.ptr.cast(),
                    qs.ptr.cast(),
                    y.ptr.cast(),
                    n_in as i32,
                    n_out as i32,
                    sel,
                    self.stream,
                )
            }),
            (
                GgmlType::Q2K
                | GgmlType::Q3K
                | GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Iq2Xxs
                | GgmlType::Iq2Xs
                | GgmlType::Iq3Xxs
                | GgmlType::Iq2S
                | GgmlType::Iq3S
                | GgmlType::Iq1M
                | GgmlType::Iq4Xs,
                RowsAct::Q8K(d, qs),
            ) => {
                let id = exact_q8k(kind)?;
                // SAFETY: as above; the kernel reads `n_in` inputs per row and writes `n_out` outputs per row.
                check("matvec_q8k_rows", unsafe {
                    ffi::strata_hip_matvec_q8k_rows(
                        id,
                        wp,
                        d.ptr.cast(),
                        qs.ptr.cast(),
                        y.ptr.cast(),
                        n_in as i32,
                        n_out as i32,
                        sel,
                        self.stream,
                    )
                })
            }
            (GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16, _) => Err(bad("f32 activations")),
            (
                GgmlType::Q8_0
                | GgmlType::Iq4Nl
                | GgmlType::Q2_0
                | GgmlType::Q4_0
                | GgmlType::Q5_0
                | GgmlType::Q4_1
                | GgmlType::Q5_1
                | GgmlType::Mxfp4,
                _,
            ) => Err(bad("a Q8_0 activation")),
            _ => Err(bad("a Q8_K activation (or has no exact kernel)")),
        }
    }

    /// Groups the rows of a launch by the expert they read, `experts[r]` for row `r`: neighbours that read the same one go
    /// together, up to `acts` ([`GROUP_ACTS`], or 1 for a group a row), so the rows should come sorted. The table is uploaded into
    /// `table`, 12 bytes a row at most.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for no rows, another `acts` or a short `table`; [`HipError::Hip`] on a failed upload.
    pub(crate) fn expert_groups<'a>(
        &self,
        experts: &[usize],
        acts: usize,
        table: &'a Buffer,
    ) -> Result<ExpertGroups<'a>, HipError> {
        if acts != 1 && acts != GROUP_ACTS {
            return Err(HipError::Invalid(format!("groups of {acts} rows")));
        }
        let wide = |v: usize| i32::try_from(v).map_err(|e| HipError::Invalid(e.to_string()));
        let Some(&last) = experts.iter().max() else {
            return Err(HipError::Invalid("no rows to group".into()));
        };
        let mut bytes = Vec::with_capacity(experts.len() * GROUP_BYTES);
        let mut at = 0;
        for run in experts.chunk_by(|a, b| a == b) {
            for part in run.chunks(acts) {
                for v in [part[0], at, part.len()] {
                    bytes.extend(wide(v)?.to_le_bytes());
                }
                at += part.len();
            }
        }
        self.upload(table, &bytes)?;
        Ok(ExpertGroups {
            table,
            groups: bytes.len() / GROUP_BYTES,
            rows: experts.len(),
            acts,
            experts: last + 1,
        })
    }

    /// [`Self::matvec_rows`] on `MXFP4` experts `per_expert` bytes apart, reading an expert once for all the rows of a group
    /// (S27-R018): `y[r] = W(expert of row r) * x[r]` for the rows of `groups`, with the same bits. The activations are `x_stride`
    /// = `n_in` values apart, or 0 when every row reads the one there is, which takes groups of one row.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a width that is not whole blocks, another stride or a buffer that is too short; [`HipError::Hip`]
    /// on a launch failure.
    pub(crate) fn matvec_mxfp4_groups(
        &self,
        (w, per_expert): (&Buffer, usize),
        (xd, xq): (&Buffer, &Buffer),
        y: &Buffer,
        (n_in, n_out): (usize, usize),
        groups: &ExpertGroups<'_>,
        x_stride: usize,
    ) -> Result<(), HipError> {
        let need = crate::shapes::matvec_need(GgmlType::Mxfp4, n_in, n_out, groups.rows)?;
        let one = x_stride == 0 && groups.acts == 1;
        let values = crate::product(&[if one { 1 } else { groups.rows }, n_in]);
        let act = q8_0_aligned(values);
        if !(one || x_stride == n_in)
            || need.weights > per_expert
            || crate::product(&[groups.experts, per_expert]) > w.bytes
            || act.is_none_or(|a| a.data > xq.bytes || a.scales > xd.bytes)
            || need.output > y.bytes
        {
            return Err(HipError::Invalid(format!(
                "a grouped matvec of {} rows, {n_out} x {n_in}, does not fit its buffers",
                groups.rows
            )));
        }
        // SAFETY: the buffers hold what was checked above. `expert_groups` wrote the table with experts below `groups.experts`,
        // rows below `groups.rows` and at most `groups.acts` rows a group, and its only caller, the launch of the expert store,
        // uploads nothing else to it before the products.
        check("matvec_mxfp4_group", unsafe {
            ffi::strata_hip_matvec_mxfp4_group(
                w.ptr.cast(),
                per_expert,
                xd.ptr.cast(),
                xq.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                groups.table.ptr.cast(),
                groups.groups as i32,
                groups.acts as i32,
                x_stride as i32,
                self.stream,
            )
        })
    }

    /// The prompt-chunk product on Ternary Bonsai weights with the int8 matrix cores: `y[t * n_out + r]` for the `ntok` Q8_1 rows
    /// of `xq` ([`Self::quantize_q8_1`]) and `n_out` rows of `Q2_0` or `PQ2_0` `weights`. `n_in` must be a multiple of 128 and `n_out`
    /// of 64. `part` holds the partial-sum planes when K splits ([`Self::mmq_rows`] supplies them).
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for another kind or shape; [`HipError::Invalid`] for a short buffer; [`HipError::Hip`] on a
    /// launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mmq_rows_with(
        &self,
        kind: GgmlType,
        weights: &Buffer,
        xq: &Buffer,
        y: &Buffer,
        (n_in, n_out): (usize, usize),
        ntok: usize,
        part: Option<&Buffer>,
    ) -> Result<(), HipError> {
        crate::gemm::check_mmq(kind, (n_in, n_out), ntok)?;
        crate::shapes::matvec_need(kind, n_in, n_out, ntok)?.check(
            "mmq",
            &[(weights, 0)],
            &[],
            &[(y, 0)],
        )?;
        crate::shapes::check_activation("mmq", xq, Self::q8_1_rows_bytes(n_in, ntok))?;
        let (planes, parts) = crate::gemm::split_args(part);
        // SAFETY: the buffers hold the shapes checked above.
        check("mmq", unsafe {
            ffi::strata_hip_mmq(
                kind.id() as i32,
                weights.ptr,
                xq.ptr,
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                ntok as i32,
                planes,
                parts,
                self.stream,
            )
        })
    }

    fn had_q8_check(
        width: usize,
        block: usize,
        rows: usize,
        ins: &[(&Buffer, usize)],
        y: &Buffer,
    ) -> Result<(), HipError> {
        crate::int_args(&[width, block, rows])?;
        let ok = (2..=4096).contains(&block)
            && block.is_power_of_two()
            && width.is_multiple_of(block)
            && width.is_multiple_of(32)
            && rows > 0;
        if !ok {
            return Err(HipError::Invalid(format!(
                "hadamard quantise: block {block}, width {width}, rows {rows}"
            )));
        }
        let vals = crate::product(&[rows, width]);
        // an entry's length: `n` values (a per-column gain), or one value per row element when `n` is 0
        if ins
            .iter()
            .any(|(b, n)| !crate::f32_fits(0, if *n == 0 { vals } else { *n }, b.bytes))
            || y.bytes < Self::q8_1_rows_bytes(width, rows)
        {
            return Err(HipError::Invalid(
                "hadamard quantise: buffer too small".into(),
            ));
        }
        Ok(())
    }

    /// RMS norm of `rows` rows of `width` values, the Hadamard transform `H (D v)` and the Q8_1 quantisation of the result in
    /// one launch (Ternary Bonsai decode lane). `res`, when given, is added to `x` first (the residual stream) and `sum_out`,
    /// when given, receives the sum (a different buffer from `x` and `res`). `raw`, when given, also receives the normed rows
    /// (before the transform). `y` holds the Q8_1 rows ([`Self::q8_1_rows_bytes`]); the blocks equal [`Self::add_inplace`],
    /// [`Self::rms_norm_rows`], [`Self::hadamard_rows`] and [`Self::quantize_q8_1`] run separately, up to the norm's sum order.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a bad shape, an aliased sum output or a short buffer; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm_had_q8(
        &self,
        (x, res): (&Buffer, Option<&Buffer>),
        gain: &Buffer,
        eps: f32,
        signs: Option<&Buffer>,
        (width, block): (usize, usize),
        (raw, sum_out): (Option<&Buffer>, Option<&Buffer>),
        y: &Buffer,
        rows: usize,
        q128: bool,
    ) -> Result<(), HipError> {
        Self::had_q8_check(width, block, rows, &[(x, 0), (gain, width)], y)?;
        if signs.is_some_and(|s| !crate::f32_fits(0, width, s.bytes)) {
            return Err(HipError::Invalid(
                "norm_had_q8: the signs buffer is shorter than the width".into(),
            ));
        }
        let vals = rows * width;
        if width > 16384
            || raw.is_some_and(|r| r.bytes < vals * 4)
            || res.is_some_and(|r| r.bytes < vals * 4)
            || sum_out.is_some_and(|s| {
                s.bytes < vals * 4 || s.ptr == x.ptr || res.is_some_and(|r| r.ptr == s.ptr)
            })
            || (sum_out.is_some() && res.is_none())
        {
            return Err(HipError::Invalid(
                "norm_had_q8: width, residual, raw or sum buffer".into(),
            ));
        }
        // SAFETY: the buffers hold the shapes checked above.
        check("norm_had_q8", unsafe {
            ffi::strata_hip_norm_had_q8(
                x.ptr.cast(),
                res.map_or(std::ptr::null(), |r| r.ptr.cast()),
                gain.ptr.cast(),
                eps,
                signs.map_or(std::ptr::null(), |s| s.ptr.cast()),
                width as i32,
                block as i32,
                raw.map_or(std::ptr::null_mut(), |r| r.ptr.cast()),
                sum_out.map_or(std::ptr::null_mut(), |r| r.ptr.cast()),
                y.ptr,
                rows as i32,
                i32::from(q128),
                self.stream,
            )
        })
    }

    /// The Hadamard transform and the Q8_1 quantisation of `rows` rows in one launch; `perm` is the optional `(hd, nk, rep)`
    /// value-head reorder (then `y` and `x` are different buffers by construction).
    ///
    /// # Errors
    /// As [`Self::norm_had_q8`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn had_q8(
        &self,
        x: &Buffer,
        signs: Option<&Buffer>,
        (width, block): (usize, usize),
        perm: Option<(usize, usize, usize)>,
        y: &Buffer,
        rows: usize,
        q128: bool,
    ) -> Result<(), HipError> {
        Self::had_q8_check(width, block, rows, &[(x, 0)], y)?;
        if signs.is_some_and(|s| !crate::f32_fits(0, width, s.bytes)) {
            return Err(HipError::Invalid(
                "had_q8: the signs buffer is shorter than the width".into(),
            ));
        }
        let (hd, nk, rep) = perm.unwrap_or((0, 0, 0));
        crate::int_args(&[hd, nk, rep])?;
        if perm.is_some() && crate::product(&[hd, nk, rep]) != width {
            return Err(HipError::Invalid("had_q8: reorder shape".into()));
        }
        // SAFETY: the buffers hold the shapes checked above.
        check("had_q8", unsafe {
            ffi::strata_hip_had_q8(
                x.ptr.cast(),
                signs.map_or(std::ptr::null(), |s| s.ptr.cast()),
                width as i32,
                block as i32,
                hd as i32,
                nk as i32,
                rep as i32,
                y.ptr,
                rows as i32,
                i32::from(q128),
                self.stream,
            )
        })
    }

    /// `silu(gate) * up`, the Hadamard transform and the Q8_1 quantisation of `rows` rows in one launch.
    ///
    /// # Errors
    /// As [`Self::norm_had_q8`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn silu_had_q8(
        &self,
        gate: &Buffer,
        up: &Buffer,
        signs: Option<&Buffer>,
        (width, block): (usize, usize),
        y: &Buffer,
        rows: usize,
        q128: bool,
    ) -> Result<(), HipError> {
        Self::had_q8_check(width, block, rows, &[(gate, 0), (up, 0)], y)?;
        if signs.is_some_and(|s| !crate::f32_fits(0, width, s.bytes)) {
            return Err(HipError::Invalid(
                "silu_had_q8: the signs buffer is shorter than the width".into(),
            ));
        }
        // SAFETY: the buffers hold the shapes checked above.
        check("silu_had_q8", unsafe {
            ffi::strata_hip_silu_had_q8(
                gate.ptr.cast(),
                up.ptr.cast(),
                signs.map_or(std::ptr::null(), |s| s.ptr.cast()),
                width as i32,
                block as i32,
                y.ptr,
                rows as i32,
                i32::from(q128),
                self.stream,
            )
        })
    }

    /// The Hadamard input transform `H (D x)` of `rows` rows of `width` values (S17-R009, Ternary Bonsai): `signs` is the
    /// `+1/-1` vector of that width (`None` for identity signs), `block` the Walsh-Hadamard block, `perm` the optional
    /// `(hd, nk, rep)` value-head reorder applied first. `out` may equal `x` only without `perm`. Bit-identical to the CPU
    /// engine's `Transform::apply`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a bad shape or an in-place reorder; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn hadamard_rows(
        &self,
        x: &Buffer,
        signs: Option<&Buffer>,
        width: usize,
        block: usize,
        perm: Option<(usize, usize, usize)>,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[width, block, rows])?;
        let ok = (2..=4096).contains(&block)
            && block.is_power_of_two()
            && width.is_multiple_of(block)
            && rows > 0;
        if !ok {
            return Err(HipError::Invalid(format!(
                "hadamard: block {block}, width {width}, rows {rows}"
            )));
        }
        if signs.is_some_and(|s| !crate::f32_fits(0, width, s.bytes)) {
            return Err(HipError::Invalid(
                "hadamard: the signs buffer is shorter than the width".into(),
            ));
        }
        let need = crate::product(&[rows, width, 4]);
        if x.bytes < need || out.bytes < need {
            return Err(HipError::Invalid("hadamard: buffer too small".into()));
        }
        let (hd, nk, rep) = perm.unwrap_or((0, 0, 0));
        crate::int_args(&[hd, nk, rep])?;
        if perm.is_some() && (x.ptr == out.ptr || crate::product(&[hd, nk, rep]) != width) {
            return Err(HipError::Invalid(
                "hadamard: a reorder needs a separate output and hd*nk*rep == width".into(),
            ));
        }
        let scale = 1.0 / (block as f32).sqrt();
        // SAFETY: both buffers hold `rows * width` values (checked above) and `signs` holds `width`.
        check("hadamard_rows", unsafe {
            ffi::strata_hip_hadamard_rows(
                x.ptr.cast(),
                signs.map_or(std::ptr::null(), |s| s.ptr.cast()),
                width as i32,
                block as i32,
                hd as i32,
                nk as i32,
                rep as i32,
                scale,
                out.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// RMS norm of `rows` consecutive rows of `n` values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for an invalid shape, overflowing dimensions, or a buffer smaller than its rows;
    /// [`HipError::Hip`] on a launch failure.
    pub fn rms_norm_rows(
        &self,
        x: &Buffer,
        w: &Buffer,
        n: usize,
        eps: f32,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n, rows])?;
        crate::shapes::check_4byte("rms_norm_rows", &[("weight", w)], n)?;
        crate::shapes::check_4byte(
            "rms_norm_rows",
            &[("input", x), ("output", out)],
            crate::product(&[rows, n]),
        )?;
        if self.fast_matvec() {
            return self.rms_norm_fast(x, w, n, eps, out, rows);
        }
        // SAFETY: the checked buffers hold `rows * n` values and `n` weights.
        check("rms_norm_rows", unsafe {
            ffi::strata_hip_rms_norm_rows(
                x.ptr.cast(),
                w.ptr.cast(),
                n as i32,
                eps,
                out.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// QK RMS norm and NEOX rope for the `n_head` heads of `rows` tokens at positions `pos0..pos0 + rows`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for an invalid head/rotation shape, overflowing dimensions, or short input, output,
    /// gain, or sections buffers; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_rows(
        &self,
        x: &Buffer,
        gain: &Buffer,
        n_head: usize,
        hd: usize,
        n_rot: usize,
        eps: f32,
        pos0: usize,
        theta_scale: f32,
        sections: Option<&Buffer>,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n_head, hd, n_rot, pos0, rows])?;
        check_rotated(hd, n_rot)?;
        crate::shapes::check_4byte(
            "qk_norm_rope_rows",
            &[("input", x), ("output", out)],
            crate::product(&[rows, n_head, hd]),
        )?;
        crate::shapes::check_4byte("qk_norm_rope_rows", &[("gain", gain)], hd)?;
        if sections.is_some_and(|s| s.bytes < 16) {
            return Err(HipError::Invalid(
                "qk_norm_rope_rows: the sections buffer needs 4 i32 values".into(),
            ));
        }
        let rc = self.rope_cfg(n_rot, pos0, rows, theta_scale)?;
        // SAFETY: the checked buffers hold `rows * n_head * hd` values and `hd` gains.
        check("qk_norm_rope_rows", unsafe {
            ffi::strata_hip_qk_norm_rope_rows(
                x.ptr.cast(),
                gain.ptr.cast(),
                n_head as i32,
                hd as i32,
                n_rot as i32,
                eps,
                pos0 as i32,
                1,
                theta_scale,
                sections.map_or(std::ptr::null(), |b| b.ptr.cast()),
                out.ptr.cast(),
                rows as i32,
                &rc,
                self.stream,
            )
        })
    }

    /// Appends the keys and values of `rows` tokens to the cache at cells `pos0..pos0 + rows`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the cache does not hold the cells.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_rows(
        &self,
        k: &Buffer,
        v: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        nkv: usize,
        hd: usize,
        pos0: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[nkv, hd, pos0, rows])?;
        let source = crate::product(&[rows, nkv, hd, 4]);
        if k.bytes < source || v.bytes < source {
            return Err(HipError::Invalid(format!(
                "kv cache too small for {rows} cells from {pos0} ({nkv} kv heads of {hd})"
            )));
        }
        crate::kvfmt::check_kv_cells_at("kv_append_rows kc", kc, pos0, rows, nkv, hd)?;
        crate::kvfmt::check_kv_cells_at("kv_append_rows vc", vc, pos0, rows, nkv, hd)?;
        // SAFETY: the checked source and cache ranges are inside the buffers.
        check("kv_append_rows", unsafe {
            ffi::strata_hip_kv_append_rows(
                k.ptr.cast(),
                v.ptr.cast(),
                kc.ptr.cast(),
                vc.ptr.cast(),
                kc.scale_ptr(),
                vc.scale_ptr(),
                nkv as i32,
                hd as i32,
                pos0 as i32,
                rows as i32,
                kc.store_mode(self.kv_format_codes().0),
                vc.store_mode(self.kv_format_codes().1),
                self.stream,
            )
        })
    }

    /// Causal attention for `rows` tokens: row `r` attends to the first `n_pos0 + r` cells. `scores` is scratch of
    /// `rows * n_head * score_stride` values with `score_stride >= n_pos0 + rows - 1`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a score stride that is too small, heads that do not divide into groups, or a KV cache
    /// (main rows or packed scales) too short for the last row's `n_pos0 + rows - 1` cells.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows(
        &self,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        n_pos0: usize,
        n_head: usize,
        nkv: usize,
        hd: usize,
        scores: &Buffer,
        score_stride: usize,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        self.attention_rows_impl(
            q,
            kc,
            vc,
            None,
            None,
            n_pos0,
            n_head,
            nkv,
            hd,
            scores,
            score_stride,
            out,
            rows,
        )
    }

    /// The indexer's block scores for `rows` consecutive queries (ADR 0051 step 3): row `r` is the query seeing `cells0 + r`
    /// cells, so it scores `(cells0 + r) / ratio` complete pooled blocks into `scores[r * stride ..]` (the arithmetic of
    /// [`Self::indexer_scores`] per row). `qn` holds `rows * n_head * dim` normed, roped query values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer too small or a stride under the widest row's blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_scores_rows(
        &self,
        qn: &Buffer,
        pooled: &Buffer,
        (cells0, ratio, rows): (usize, usize, usize),
        (n_head, dim): (usize, usize),
        scores: &Buffer,
        stride: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[cells0, ratio, rows, n_head, dim, stride])?;
        check_last_row(cells0, rows)?;
        let max_blocks = widest_row_blocks(cells0, rows, ratio);
        if ratio == 0 || rows == 0 || max_blocks > stride {
            return Err(HipError::Invalid(format!(
                "indexer rows: ratio {ratio}, rows {rows}, {max_blocks} blocks over stride {stride}"
            )));
        }
        if qn.bytes < crate::product(&[rows, n_head, dim, 4])
            || pooled.bytes < crate::product(&[max_blocks, dim, 4])
            || scores.bytes < crate::product(&[rows, stride, 4])
        {
            return Err(HipError::Invalid("indexer rows: buffers too small".into()));
        }
        // SAFETY: the buffers hold the checked sizes; the kernel reads `max_blocks` pooled keys and writes `stride` per row.
        check("indexer_scores_rows", unsafe {
            ffi::strata_hip_indexer_scores_rows(
                qn.ptr.cast(),
                pooled.ptr.cast(),
                cells0 as i32,
                ratio as i32,
                rows as i32,
                n_head as i32,
                dim as i32,
                scores.ptr.cast(),
                stride as i32,
                self.stream,
            )
        })
    }

    /// The QSA cell lists of `rows` consecutive queries on the device: row `r` (seeing `cells0 + r` cells, all more than
    /// `width`) gets its `width` ascending cells at `cells[r * width ..]`, in the order of [`Self::qsa_select`] (one
    /// workgroup per row, S19-R168). `scores` has `stride` values per row.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when a row has no more cells than the width, or a buffer is too small.
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_select_rows(
        &self,
        scores: &Buffer,
        cells: &Buffer,
        (cells0, ratio, width, rows): (usize, usize, usize, usize),
        stride: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[cells0, ratio, width, rows, stride])?;
        check_last_row(cells0, rows)?;
        let max_blocks = widest_row_blocks(cells0, rows, ratio);
        if ratio == 0 || rows == 0 || cells0 <= width || max_blocks > stride {
            return Err(HipError::Invalid(format!(
                "QSA rows: ratio {ratio}, rows {rows}, cells {cells0}, width {width}, stride {stride}"
            )));
        }
        if scores.bytes < crate::product(&[rows, stride, 4])
            || cells.bytes < crate::product(&[rows, width, 4])
        {
            return Err(HipError::Invalid("QSA rows: buffers too small".into()));
        }
        // SAFETY: the buffers hold the checked sizes; the kernels index `stride` per row and `width` cells per row.
        check("qsa_select_rows", unsafe {
            ffi::strata_hip_qsa_select_rows(
                scores.ptr.cast(),
                cells.ptr.cast(),
                cells0 as i32,
                ratio as i32,
                width as i32,
                rows as i32,
                stride as i32,
                self.stream,
            )
        })
    }

    /// Attention of `rows` queries over their own `width`-cell lists (`cells[r * width ..]`, from [`Self::qsa_select_rows`]):
    /// the arithmetic of [`Self::attention`] with `cells` per row. `scores` holds `rows * n_head * width` values.
    ///
    /// # Safety
    /// In every call that passes the host's shape and buffer checks, every one of the `rows * width` i32 entries in
    /// `cells` must be a valid cell index (`0 <= cell < cells_in_cache`) for both `kc` and `vc`, and both caches must
    /// hold every referenced cell with the same head layout and format (main rows and, for packed int8/q4, the
    /// per-head f32 scale rows). The cell list is device memory and cannot be range-checked on the host; the wrapper
    /// refuses a short `cells` buffer, shape or `q`/`scores`/`out` buffer before launching. A list produced by
    /// [`Self::qsa_select_rows`] over the same caches satisfies this.
    ///
    /// ```compile_fail
    /// use strata_hip::{Buffer, Hip};
    /// fn needs_unsafe(h: &Hip, q: &Buffer, k: &Buffer, v: &Buffer, c: &Buffer, s: &Buffer, o: &Buffer) {
    ///     let _ = h.attention_cell_rows((q, k, v), None, c, 1, (1, 1, 4), s, o, 1);
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a bad head shape or a buffer too small.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the device-resident cell indices.
    pub unsafe fn attention_cell_rows(
        &self,
        (q, kc, vc): (&Buffer, &Buffer, &Buffer),
        gate: Option<&Buffer>,
        cells: &Buffer,
        width: usize,
        (n_head, nkv, hd): (usize, usize, usize),
        scores: &Buffer,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[width, n_head, nkv, hd, rows])?;
        if nkv == 0
            || n_head == 0
            || hd == 0
            || width == 0
            || rows == 0
            || !n_head.is_multiple_of(nkv)
        {
            return Err(HipError::Invalid("attention cell rows: bad shape".into()));
        }
        if hd > 256 {
            return Err(HipError::Invalid(format!("head dimension {hd} over 256")));
        }
        let heads = crate::product(&[rows, n_head, hd, 4]);
        if scores.bytes < crate::product(&[rows, n_head, width, 4])
            || out.bytes < heads
            || q.bytes < heads
            || cells.bytes < crate::product(&[rows, width, 4])
            || gate.is_some_and(|g| g.bytes < heads)
        {
            return Err(HipError::Invalid(
                "attention cell rows: buffers too small".into(),
            ));
        }
        // SAFETY: the buffers hold the checked sizes and the caller's caches hold the cells the lists name.
        check("attention_cell_rows", unsafe {
            ffi::strata_hip_attention_cell_rows(
                q.ptr.cast(),
                kc.ptr.cast(),
                vc.ptr.cast(),
                gate.map_or(std::ptr::null(), |g| g.ptr.cast()),
                cells.ptr.cast(),
                width as i32,
                n_head as i32,
                nkv as i32,
                hd as i32,
                scores.ptr.cast(),
                out.ptr.cast(),
                rows as i32,
                kc.read_mode(),
                vc.read_mode(),
                kc.scale_ptr(),
                vc.scale_ptr(),
                self.stream,
            )
        })
    }

    /// As [`Self::attention_rows`] with the sigmoid output gate of a gated-attention layer (`gate` holds `rows * n_head *
    /// hd` values).
    ///
    /// # Errors
    /// As [`Self::attention_rows`], including a short KV cache (main rows or packed scales) for the last row's
    /// `n_pos0 + rows - 1` cells.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows_gated(
        &self,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        gate: &Buffer,
        n_pos0: usize,
        n_head: usize,
        nkv: usize,
        hd: usize,
        scores: &Buffer,
        score_stride: usize,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        self.attention_rows_impl(
            q,
            kc,
            vc,
            None,
            Some(gate),
            n_pos0,
            n_head,
            nkv,
            hd,
            scores,
            score_stride,
            out,
            rows,
        )
    }

    /// As [`Self::attention_rows`] over a windowed cache: `kc`/`vc` are rings of `ring` cells holding the cells
    /// `win_start..` (cell `c` in slot `c % ring`), and `host` is the f32 mirror (keys, values) for the older cells; only
    /// its `win_start`-cell prefix is read.
    ///
    /// # Errors
    /// As [`Self::attention_rows`], and [`HipError::Invalid`] for `ring == 0`, `win_start > n_pos0 + rows - 1`, a ring
    /// that cannot hold `ring` cells (main and packed scales), a packed host mirror, or a host mirror shorter than
    /// `win_start` cells.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_rows_win(
        &self,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        host: (&Buffer, &Buffer),
        ring: usize,
        win_start: usize,
        n_pos0: usize,
        n_head: usize,
        nkv: usize,
        hd: usize,
        scores: &Buffer,
        score_stride: usize,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        self.attention_rows_impl(
            q,
            kc,
            vc,
            Some((host.0, host.1, ring, win_start)),
            None,
            n_pos0,
            n_head,
            nkv,
            hd,
            scores,
            score_stride,
            out,
            rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_rows_impl(
        &self,
        q: &Buffer,
        kc: &Buffer,
        vc: &Buffer,
        win: Option<(&Buffer, &Buffer, usize, usize)>,
        gate: Option<&Buffer>,
        n_pos0: usize,
        n_head: usize,
        nkv: usize,
        hd: usize,
        scores: &Buffer,
        score_stride: usize,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n_pos0, n_head, nkv, hd, score_stride, rows])?;
        if let Some((_, _, ring, win_start)) = win {
            crate::int_args(&[ring, win_start])?;
        }
        if nkv == 0 || !n_head.is_multiple_of(nkv) {
            return Err(HipError::Invalid(format!(
                "{n_head} heads over {nkv} kv heads"
            )));
        }
        if rows == 0 {
            return Err(HipError::Invalid("attention over no rows".into()));
        }
        crate::shapes::check_4byte(
            "attention_rows",
            &[("q", q)],
            crate::product(&[rows, n_head, hd]),
        )?;
        if let Some(g) = gate {
            crate::shapes::check_4byte(
                "attention_rows",
                &[("gate", g)],
                crate::product(&[rows, n_head, hd]),
            )?;
        }
        let score_cells = rows
            .checked_mul(n_head)
            .and_then(|n| n.checked_mul(score_stride))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| HipError::Invalid("the attention score size overflows".into()))?;
        let out_bytes = rows
            .checked_mul(n_head)
            .and_then(|n| n.checked_mul(hd))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| HipError::Invalid("the attention output size overflows".into()))?;
        if scores.bytes < score_cells || out.bytes < out_bytes {
            return Err(HipError::Invalid(format!(
                "attention scratch: scores {} of {score_cells}, output {} of {out_bytes} bytes",
                scores.bytes, out.bytes
            )));
        }
        let Some(widest) = last_position(n_pos0, rows, 1) else {
            return Err(HipError::Invalid(format!(
                "attention of {rows} rows from {n_pos0} cells"
            )));
        };
        // Row r reads cells 0..n_pos0+r-1, so the last row reads `widest = n_pos0 + rows - 1` cells (indices
        // 0..widest-1). Validate the main and packed-scale ranges before either the generic or split branch.
        match win {
            None => {
                crate::kvfmt::check_kv_cells("attention_rows kc", kc, widest, nkv, hd)?;
                crate::kvfmt::check_kv_cells("attention_rows vc", vc, widest, nkv, hd)?;
            }
            Some((hk, hv, ring, win_start)) => {
                if ring == 0 || win_start > widest {
                    return Err(HipError::Invalid(format!(
                        "attention_rows window: ring {ring} and win_start {win_start} for widest {widest} cells"
                    )));
                }
                crate::kvfmt::check_kv_cells("attention_rows window kc", kc, ring, nkv, hd)?;
                crate::kvfmt::check_kv_cells("attention_rows window vc", vc, ring, nkv, hd)?;
                crate::kvfmt::check_kv_host_prefix(
                    "attention_rows window host keys",
                    hk,
                    win_start,
                    nkv,
                    hd,
                )?;
                crate::kvfmt::check_kv_host_prefix(
                    "attention_rows window host values",
                    hv,
                    win_start,
                    nkv,
                    hd,
                )?;
            }
        }
        // (the tiled prompt kernels read f32 caches: a packed prompt chunk keeps the generic row kernel unless in Bonsai mode,
        // `set_attn_matrix_core_rows(1)`)
        let bonsai = self.attn_matrix_core_rows() == 1;
        let min_cells = split_min_cells(bonsai, rows, kc.packed || vc.packed);
        if win.is_none()
            && let Some(min_cells) = min_cells
            && self.attn_split_ok_chunks(
                widest,
                widest,
                hd,
                score_stride,
                min_cells,
                // a prompt chunk on the matrix-core kernel writes one record per sweep of `attn_wmma_sub` chunks
                if bonsai && rows >= 16 {
                    256 * self.attn_wmma_sub()
                } else {
                    256
                },
            )
        {
            return self.attention_split(
                (q, kc, vc),
                (None, gate),
                (n_pos0, 0, rows),
                (n_head, nkv, hd),
                (scores, score_stride),
                out,
                0.0,
            );
        }
        // the generic row kernel keeps one score per cell, so it needs the whole row in the stride (the split forms need only their records)
        if score_stride < widest {
            return Err(HipError::Invalid(format!(
                "score stride {score_stride} for {rows} rows from {n_pos0} cells"
            )));
        }
        let (kh, vh, ring, win_start) = match win {
            Some((k, v, r, w)) => (
                k.ptr.cast_const().cast(),
                v.ptr.cast_const().cast(),
                r as i32,
                w as i32,
            ),
            None => (std::ptr::null(), std::ptr::null(), 0, 0),
        };
        // SAFETY: the checked scratch holds the scores; the caller sized the rest as for the single-token launch.
        check("attention_rows", unsafe {
            ffi::strata_hip_attention_rows(
                q.ptr.cast(),
                kc.ptr.cast(),
                vc.ptr.cast(),
                gate.map_or(std::ptr::null(), |g| g.ptr.cast_const().cast()),
                std::ptr::null(),
                n_pos0 as i32,
                n_head as i32,
                nkv as i32,
                hd as i32,
                scores.ptr.cast(),
                score_stride as i32,
                out.ptr.cast(),
                rows as i32,
                kh,
                vh,
                ring,
                win_start,
                kc.read_mode(),
                vc.read_mode(),
                kc.scale_ptr(),
                vc.scale_ptr(),
                self.stream,
            )
        })
    }

    /// Appends `rows` tokens' keys and values to a windowed cache: ring slot `cell % ring` and the host mirror.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the mirror does not hold the cells.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_append_rows_win(
        &self,
        k: &Buffer,
        v: &Buffer,
        ring_kv: (&Buffer, &Buffer),
        host: (&Buffer, &Buffer),
        nkv: usize,
        hd: usize,
        pos0: usize,
        rows: usize,
        ring: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[nkv, hd, pos0, rows, ring])?;
        let cell = crate::product(&[nkv, hd, 4]);
        let source = crate::product(&[rows, nkv, hd, 4]);
        if !crate::cells_fit(pos0, rows, cell, host.0.bytes)
            || !crate::cells_fit(pos0, rows, cell, host.1.bytes)
            || !crate::cells_fit(0, ring, cell, ring_kv.0.bytes)
            || !crate::cells_fit(0, ring, cell, ring_kv.1.bytes)
            || ring == 0
            || k.bytes < source
            || v.bytes < source
        {
            return Err(HipError::Invalid("windowed kv cache too small".into()));
        }
        // SAFETY: the checked source, ring and mirror ranges are inside the buffers.
        check("kv_append_rows_win", unsafe {
            ffi::strata_hip_kv_append_rows_win(
                k.ptr.cast(),
                v.ptr.cast(),
                ring_kv.0.ptr.cast(),
                ring_kv.1.ptr.cast(),
                host.0.ptr.cast(),
                host.1.ptr.cast(),
                nkv as i32,
                hd as i32,
                pos0 as i32,
                rows as i32,
                ring as i32,
                self.kv_format_codes().0,
                self.kv_format_codes().1,
                self.stream,
            )
        })
    }

    /// Pinned host memory of `bytes` the kernels write and read over the bus, with coherent visibility (the windowed
    /// KV mirror). Zero-filled.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the pinned allocation fails.
    pub fn buffer_host_coherent(&self, bytes: usize) -> Result<Buffer, HipError> {
        let mut p = std::ptr::null_mut();
        // SAFETY: `p` is a valid out-pointer.
        check("host_alloc", unsafe {
            ffi::strata_hip_host_alloc(&mut p, bytes, 1)
        })?;
        crate::count_buffer(1);
        let b = Buffer {
            ptr: p,
            bytes,
            host: true,
            packed: false,
            pack_code: 0,
            aux: None,
            preserve: false,
        };
        // SAFETY: the allocation holds `bytes` bytes.
        unsafe { std::ptr::write_bytes(p.cast::<u8>(), 0, bytes) };
        Ok(b)
    }

    /// Reads `n` f32 values from element `at` of a host buffer (after the stream has finished its work).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the buffer is not host memory or the range is outside it.
    pub fn host_read_f32(&self, b: &Buffer, at: usize, n: usize) -> Result<Vec<f32>, HipError> {
        if !b.host || !crate::f32_fits(at, n, b.bytes) {
            return Err(HipError::Invalid("host read outside a host buffer".into()));
        }
        self.sync()?;
        // SAFETY: the checked range is inside the pinned allocation and the stream is idle.
        let src = unsafe { std::slice::from_raw_parts(b.ptr.cast::<f32>().add(at), n) };
        Ok(src.to_vec())
    }

    /// Writes f32 values at element `at` of a host buffer (after the stream has finished its work).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the buffer is not host memory or the range is outside it.
    pub fn host_write_f32(&self, b: &Buffer, at: usize, data: &[f32]) -> Result<(), HipError> {
        if !b.host || !crate::f32_fits(at, data.len(), b.bytes) {
            return Err(HipError::Invalid("host write outside a host buffer".into()));
        }
        self.sync()?;
        // SAFETY: the checked range is inside the pinned allocation and the stream is idle.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), b.ptr.cast::<f32>().add(at), data.len())
        };
        Ok(())
    }

    /// The router for `rows` tokens: `n` logits each, `k` experts each (`ids`/`wts` hold `rows * k`).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a top-k outside `1..=64`.
    #[allow(clippy::too_many_arguments)]
    pub fn router_rows(
        &self,
        logits: &Buffer,
        n: usize,
        k: usize,
        norm: bool,
        probs: &Buffer,
        ids: &Buffer,
        wts: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n, k, rows])?;
        check_top_k(k, n)?;
        crate::shapes::check_4byte(
            "router_rows",
            &[("logits", logits), ("probabilities", probs)],
            crate::product(&[rows, n]),
        )?;
        crate::shapes::check_4byte(
            "router_rows",
            &[("ids", ids), ("weights", wts)],
            crate::product(&[rows, k]),
        )?;
        // the fast kernel's 16-register row covers 512 experts; the exact kernel handles any `n`
        if self.fast_matvec() && n <= 512 {
            return self.router_fast(logits, n, k, norm, probs, ids, wts, rows);
        }
        // SAFETY: the checked buffers hold `rows` rows of `n`/`k` entries.
        check("router_rows", unsafe {
            ffi::strata_hip_router_rows(
                logits.ptr.cast(),
                n as i32,
                k as i32,
                i32::from(norm),
                probs.ptr.cast(),
                ids.ptr.cast(),
                wts.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// `out[r] += tmp[r] * wts[r * wts_stride + slot]` for `rows` rows of `n` values: the routed-expert accumulation
    /// with the weights left on the device.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn axpy_weight_dev(
        &self,
        out: &Buffer,
        tmp: &Buffer,
        wts: &Buffer,
        slot: usize,
        wts_stride: usize,
        n: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[slot, wts_stride, n, rows])?;
        crate::shapes::check_4byte(
            "axpy_weight_dev",
            &[("out", out), ("tmp", tmp)],
            crate::product(&[rows, n]),
        )?;
        let wts_need = rows
            .checked_sub(1)
            .and_then(|r| r.checked_mul(wts_stride))
            .and_then(|v| v.checked_add(slot))
            .and_then(|v| v.checked_add(1))
            .unwrap_or(usize::MAX);
        if !crate::f32_fits(0, wts_need, wts.bytes) {
            return Err(HipError::Invalid(
                "axpy_weight_dev: the weights do not cover the last row's slot".into(),
            ));
        }
        // SAFETY: the checked buffers hold `rows * n` values and every weight slot read.
        check("axpy_weight_dev", unsafe {
            ffi::strata_hip_axpy_weight_dev(
                out.ptr.cast(),
                tmp.ptr.cast(),
                wts.ptr.cast(),
                slot as i32,
                wts_stride as i32,
                n as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// Allocates the tile table of an expert-bucketed chunk (up to 256 tiles of four pairs, see [`Self::bucket_build`]).
    ///
    /// # Errors
    /// A device fault when the allocation fails.
    pub fn expert_tiles(&self) -> Result<ExpertTiles, HipError> {
        Ok(ExpertTiles {
            expert: self.alloc(256 * 4)?,
            pairs: self.alloc(256 * 4 * 4)?,
            ntiles: self.alloc(4)?,
        })
    }

    /// Groups the `np` pairs of a token-batched chunk by expert (`ids[p]` is the expert of pair `p`, `n_exp` experts)
    /// into the tile table: one device launch, no host round trip.
    ///
    /// # Errors
    /// [`HipError::Invalid`] outside `1..=256` pairs or experts, or when `ids` or a tile buffer is too small;
    /// [`HipError::Hip`] on a launch failure.
    pub fn bucket_build(
        &self,
        ids: &Buffer,
        np: usize,
        n_exp: usize,
        tiles: &ExpertTiles,
    ) -> Result<(), HipError> {
        if !(1..=256).contains(&np) || !(1..=256).contains(&n_exp) {
            return Err(HipError::Invalid(format!(
                "{np} pairs over {n_exp} experts outside 1..=256"
            )));
        }
        if !crate::f32_fits(0, np, ids.bytes)
            || tiles.expert.bytes < 256 * 4
            || tiles.pairs.bytes < 256 * 16
            || tiles.ntiles.bytes < 4
        {
            return Err(HipError::Invalid(
                "bucket_build: ids or tile buffers are too small".into(),
            ));
        }
        // SAFETY: `ids` holds `np` i32 values; the tile table is the buffers `expert_tiles` allocated.
        check("bucket_build", unsafe {
            ffi::strata_hip_bucket_build(
                ids.ptr.cast(),
                np as i32,
                n_exp as i32,
                tiles.expert.ptr.cast(),
                tiles.pairs.ptr.cast(),
                tiles.ntiles.ptr.cast(),
                self.stream,
            )
        })
    }

    /// `y[p] = W(expert of tile) * x[p / pair_div]` for every pair of the tile table, the expert block decoded once per
    /// tile. `kind` is Q4_K, Q5_K or Q6_K; `xd`/`xq` are the Q8_K rows of the activations (one row per `pair_div` pairs
    /// or per pair when `pair_div` is 1). Output rows are the pairs, `n_out` values each; `np` bounds the tile count.
    ///
    /// # Safety
    /// In every call that passes the host's shape and buffer checks, `tiles` must be the tile table written by
    /// [`Self::bucket_build`] on this stream for `np` pairs over the same expert ids, so every `tile_expert[tile]` is a
    /// valid expert of `weights` (or of `table` when given) and every pair entry is a pair index below `np`; a zero tile
    /// count (`ntiles[0] == 0`, an empty table that reads no tile entry and writes no output) is also accepted. When
    /// `table` is `Some`, it must hold at least one 8-byte address for every index appearing in `tile_expert` (length at
    /// least `(max tile_expert + 1) * 8` bytes), every referenced entry must point to a live video or pinned-host
    /// allocation holding at least the expert weight bytes for `(kind, n_in, n_out)` and stay live for the launch, and
    /// `table` itself must stay live. The host checks the shape, `np` in `1..=256`, the activation/output/tile buffer
    /// lengths, the one-expert stride (`need.weights <= per_expert <= w.bytes`) and the fixed 256-entry tile capacities;
    /// the device-resident tile/pointer contents and the optional pointer table's length/content and allocations remain
    /// the unsafe caller's contract because they cannot be range-checked on the host (the host does not check even an
    /// 8-byte minimum in `table`, since the required length depends on the device tile experts).
    ///
    /// ```compile_fail
    /// use strata_gguf::GgmlType;
    /// use strata_hip::{Buffer, Hip, HipError};
    /// fn needs_unsafe(h: &Hip, w: &Buffer, xd: &Buffer, xq: &Buffer, y: &Buffer) -> Result<(), HipError> {
    ///     let tiles = h.expert_tiles()?;
    ///     let _ = h.bucket_matvec(GgmlType::Q4K, w, 144, xd, xq, y, 256, 1, 1, 1, &tiles, None);
    ///     Ok(())
    /// }
    /// ```
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for another kind; [`HipError::Invalid`] for a width that is not a multiple of 256, a
    /// pair count outside `1..=256`, or a host-checkable buffer too small.
    #[allow(clippy::too_many_arguments)]
    // SAFETY: the caller's contract above covers the device-resident tile table and pointer table.
    pub unsafe fn bucket_matvec(
        &self,
        kind: GgmlType,
        w: &Buffer,
        per_expert: usize,
        xd: &Buffer,
        xq: &Buffer,
        y: &Buffer,
        n_in: usize,
        n_out: usize,
        pair_div: usize,
        np: usize,
        tiles: &ExpertTiles,
        table: Option<&Buffer>,
    ) -> Result<(), HipError> {
        crate::int_args(&[n_in, n_out, pair_div, np])?;
        let ty = match kind {
            GgmlType::Q4K => 12,
            GgmlType::Q5K => 13,
            GgmlType::Q6K => 14,
            other => {
                return Err(HipError::Unsupported(format!(
                    "{} has no expert-bucketed kernel",
                    other.name()
                )));
            }
        };
        if n_in < 256 || !n_in.is_multiple_of(256) || pair_div == 0 || !(1..=256).contains(&np) {
            return Err(HipError::Invalid(format!(
                "bucketed matvec over {n_in} inputs and {np} pairs"
            )));
        }
        let need = crate::shapes::matvec_need(kind, n_in, n_out, 1)?;
        let rows = np.div_ceil(pair_div);
        if n_out == 0
            || need.weights > per_expert
            || per_expert > w.bytes
            || !crate::f32_fits(0, crate::product(&[np, n_out]), y.bytes)
            || !crate::f32_fits(0, crate::product(&[rows, n_in / 256]), xd.bytes)
            || !crate::cells_fit(0, crate::product(&[rows, n_in]), 1, xq.bytes)
            || tiles.expert.bytes < 256 * 4
            || tiles.pairs.bytes < 256 * 16
            || tiles.ntiles.bytes < 4
        {
            return Err(HipError::Invalid(
                "bucketed matvec: a buffer is too small or the expert stride is wrong".into(),
            ));
        }
        // the expert table (ADR 0021 stage 1) when given: the kernels read each tile's expert bytes through it
        let eptrs: *const *const u8 =
            table.map_or(std::ptr::null(), |t| t.ptr.cast::<*const u8>().cast_const());
        // SAFETY: the checks above prove the explicit activation/output/tile lengths and one-expert stride; the tile
        // contents and pointer-table entries are the caller's contract.
        check("bucket_matvec", unsafe {
            ffi::strata_hip_bucket_matvec(
                ty,
                w.ptr.cast(),
                per_expert,
                eptrs,
                xd.ptr.cast(),
                xq.ptr.cast(),
                y.ptr.cast(),
                n_in as i32,
                n_out as i32,
                pair_div as i32,
                np as i32,
                tiles.expert.ptr.cast(),
                tiles.pairs.ptr.cast(),
                tiles.ntiles.ptr.cast(),
                self.stream,
            )
        })
    }

    /// One token: the routed experts' weighted sum (`tmp` rows, `wts`), then the CPU pool's result from `cell` once the host
    /// publishes generation `want` (see [`Self::cpu_join`]), then the shared expert's gated term, in one launch; equal to
    /// [`Self::combine_pairs`], [`Self::cpu_join`] and [`Self::axpy_silu_gate`] one after the other, bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for an empty combine or a buffer smaller than its rows; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn combine_join_gate(
        &self,
        (out, tmp, wts): (&Buffer, &Buffer, &Buffer),
        (used, e): (usize, usize),
        (stmp, z): (&Buffer, &Buffer),
        (cell, want): (&Buffer, u32),
    ) -> Result<(), HipError> {
        if used == 0 || e == 0 {
            return Err(HipError::Invalid("empty combine".into()));
        }
        if !cell.host
            || !crate::f32_fits(e, 2, cell.bytes)
            || !crate::f32_fits(0, e, out.bytes)
            || !crate::f32_fits(0, e.saturating_mul(used), tmp.bytes)
            || !crate::f32_fits(0, used, wts.bytes)
            || !crate::f32_fits(0, e, stmp.bytes)
            || !crate::f32_fits(0, 1, z.bytes)
        {
            return Err(HipError::Invalid(
                "combine+join+gate: a buffer is smaller than its rows".into(),
            ));
        }
        let y = cell.ptr.cast::<f32>();
        // SAFETY: the checks above prove every buffer holds its rows; the cell holds `e` values, the flag and the error word.
        check("combine_join_gate", unsafe {
            ffi::strata_hip_combine_join_gate(
                out.ptr.cast(),
                tmp.ptr.cast(),
                wts.ptr.cast(),
                used as i32,
                e as i32,
                stmp.ptr.cast(),
                z.ptr.cast(),
                y,
                y.add(e).cast::<u32>(),
                want,
                y.add(e + 1).cast::<u32>(),
                self.stream,
            )
        })
    }

    /// [`Self::combine_pairs`] and the shared expert's gated add ([`Self::axpy_silu_gate`] with `stmp` and the gate scalars `z`, one
    /// per row) in one launch; `out` equals the two launches' result bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for an empty combine or a buffer smaller than its rows; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn combine_pairs_gate(
        &self,
        out: &Buffer,
        tmp: &Buffer,
        wts: &Buffer,
        used: usize,
        e: usize,
        n: usize,
        stmp: &Buffer,
        z: &Buffer,
    ) -> Result<(), HipError> {
        if used == 0 || e == 0 || n == 0 {
            return Err(HipError::Invalid("empty combine".into()));
        }
        let rows_e = n.saturating_mul(e);
        if !crate::f32_fits(0, rows_e, out.bytes)
            || !crate::f32_fits(0, rows_e.saturating_mul(used), tmp.bytes)
            || !crate::f32_fits(0, n.saturating_mul(used), wts.bytes)
            || !crate::f32_fits(0, rows_e, stmp.bytes)
            || !crate::f32_fits(0, n, z.bytes)
        {
            return Err(HipError::Invalid(
                "combine+gate: a buffer is smaller than its rows".into(),
            ));
        }
        // SAFETY: the checks above prove every buffer holds its rows.
        check("combine_pairs_gate", unsafe {
            ffi::strata_hip_combine_pairs_gate(
                out.ptr.cast(),
                tmp.ptr.cast(),
                wts.ptr.cast(),
                used as i32,
                e as i32,
                n as i32,
                stmp.ptr.cast(),
                z.ptr.cast(),
                self.stream,
            )
        })
    }

    /// `out[t] = sum over slots s of tmp[t * used + s] * wts[t * used + s]` (added in slot order from zero) for the `n`
    /// token rows of `e` values: the routed-expert combine of a bucketed chunk.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for an empty or overflowing shape, or when `out`, `tmp`, or `wts` is too small;
    /// [`HipError::Hip`] on a launch failure.
    pub fn combine_pairs(
        &self,
        out: &Buffer,
        tmp: &Buffer,
        wts: &Buffer,
        used: usize,
        e: usize,
        n: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[used, e, n])?;
        if used == 0 || e == 0 || n == 0 {
            return Err(HipError::Invalid("empty combine".into()));
        }
        if !crate::f32_fits(0, crate::product(&[n, e]), out.bytes)
            || !crate::f32_fits(0, crate::product(&[n, used, e]), tmp.bytes)
            || !crate::f32_fits(0, crate::product(&[n, used]), wts.bytes)
        {
            return Err(HipError::Invalid(
                "combine_pairs: a buffer is smaller than its rows".into(),
            ));
        }
        // SAFETY: the checked buffers hold `n * e`, `n * used * e` and `n * used` values.
        check("combine_pairs", unsafe {
            ffi::strata_hip_combine_pairs(
                out.ptr.cast(),
                tmp.ptr.cast(),
                wts.ptr.cast(),
                used as i32,
                e as i32,
                n as i32,
                self.stream,
            )
        })
    }

    /// `silu(gate) * up` over the `n` values starting at element `at` of both buffers.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range is outside a buffer.
    pub fn silu_mul_at(
        &self,
        gate: &Buffer,
        up: &Buffer,
        at: usize,
        n: usize,
    ) -> Result<(), HipError> {
        if !crate::f32_fits(at, n, gate.bytes) || !crate::f32_fits(at, n, up.bytes) {
            return Err(HipError::Invalid(
                "silu_mul range outside the buffers".into(),
            ));
        }
        // SAFETY: the checked range is inside both buffers.
        check("silu_mul_at", unsafe {
            ffi::strata_hip_silu_mul(
                gate.ptr.cast::<f32>().add(at),
                up.ptr.cast::<f32>().add(at),
                n as i32,
                self.stream,
            )
        })
    }

    /// Copies `n` values from element `src_at` of `src` to the start of `dst`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when a range is outside its buffer.
    pub fn copy_range(
        &self,
        src: &Buffer,
        src_at: usize,
        dst: &Buffer,
        n: usize,
    ) -> Result<(), HipError> {
        if !crate::f32_fits(src_at, n, src.bytes) || !crate::f32_fits(0, n, dst.bytes) {
            return Err(HipError::Invalid("copy range outside the buffers".into()));
        }
        // SAFETY: the checked ranges are inside the buffers.
        check("copy_range", unsafe {
            ffi::strata_hip_copy_at(
                src.ptr.cast::<f32>().add(src_at),
                dst.ptr.cast(),
                0,
                n as i32,
                self.stream,
            )
        })
    }

    /// `out[r] = [a[r], b[r]]` for `rows` rows of `e` values (an `eh_proj` input: two halves per row).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a short buffer; [`HipError::Hip`] on a launch failure.
    pub(crate) fn concat_rows(
        &self,
        a: &Buffer,
        b: &Buffer,
        e: usize,
        rows: usize,
        out: &Buffer,
    ) -> Result<(), HipError> {
        if e == 0
            || rows == 0
            || !crate::f32_fits(0, crate::product(&[e, rows]), a.bytes)
            || !crate::f32_fits(0, crate::product(&[e, rows]), b.bytes)
            || !crate::f32_fits(0, crate::product(&[2, e, rows]), out.bytes)
        {
            return Err(HipError::Invalid(
                "concat_rows: a buffer is too small".into(),
            ));
        }
        // SAFETY: the buffers hold the shapes checked above.
        check("concat_rows", unsafe {
            ffi::strata_hip_concat_rows(
                a.ptr.cast(),
                b.ptr.cast(),
                e as i32,
                rows as i32,
                out.ptr.cast(),
                self.stream,
            )
        })
    }

    /// Copies `n` values from element `src_at` of `src` to element `dst_at` of `dst` (device to device).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when a range is outside its buffer.
    pub fn copy_span(
        &self,
        src: &Buffer,
        src_at: usize,
        dst: &Buffer,
        dst_at: usize,
        n: usize,
    ) -> Result<(), HipError> {
        if n == 0 {
            return Ok(());
        }
        if !crate::f32_fits(src_at, n, src.bytes) || !crate::f32_fits(dst_at, n, dst.bytes) {
            return Err(HipError::Invalid("copy span outside the buffers".into()));
        }
        // SAFETY: both checked ranges are inside their buffers.
        check("copy_span", unsafe {
            ffi::strata_hip_copy_at(
                src.ptr.cast::<f32>().add(src_at),
                dst.ptr.cast(),
                dst_at as i32,
                n as i32,
                self.stream,
            )
        })
    }

    /// RoPE alone (no QK norm) for the `n_head` heads of `rows` tokens at positions `pos0..pos0 + rows`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for an invalid rotation shape, overflowing dimensions, or short input/output buffers;
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_rows(
        &self,
        x: &Buffer,
        n_head: usize,
        hd: usize,
        n_rot: usize,
        pos0: usize,
        theta_scale: f32,
        interleaved: bool,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n_head, hd, n_rot, pos0, rows])?;
        check_rotated(hd, n_rot)?;
        crate::shapes::check_4byte(
            "rope_rows",
            &[("input", x), ("output", out)],
            crate::product(&[rows, n_head, hd]),
        )?;
        let rc = self.rope_cfg(n_rot, pos0, rows, theta_scale)?;
        // SAFETY: the checked buffers hold `rows * n_head * hd` values.
        check("rope_rows", unsafe {
            ffi::strata_hip_rope_rows(
                x.ptr.cast(),
                n_head as i32,
                hd as i32,
                n_rot as i32,
                pos0 as i32,
                theta_scale,
                i32::from(interleaved),
                out.ptr.cast(),
                rows as i32,
                &rc,
                self.stream,
            )
        })
    }

    /// `a[row] += b` for `rows` rows of width `n` (a per-channel bias).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short `a`/`b` buffers;
    /// [`HipError::Hip`] on a launch failure.
    pub fn add_bias_rows(
        &self,
        a: &Buffer,
        b: &Buffer,
        n: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n, rows])?;
        crate::shapes::check_4byte("add_bias_rows", &[("a", a)], crate::product(&[rows, n]))?;
        crate::shapes::check_4byte("add_bias_rows", &[("b", b)], n)?;
        // SAFETY: the checked buffers hold `rows * n` values and `n`.
        check("add_bias_rows", unsafe {
            ffi::strata_hip_add_bias_rows(
                a.ptr.cast(),
                b.ptr.cast(),
                n as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// `out[row] += tmp[row] * (silu(z[row]) / z[row])` for `rows` rows of width `n`: the shared expert's gate with the
    /// scalar left on the device.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short `out`, `tmp`, or `z` buffers;
    /// [`HipError::Hip`] on a launch failure.
    pub fn axpy_silu_gate(
        &self,
        out: &Buffer,
        tmp: &Buffer,
        z: &Buffer,
        n: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n, rows])?;
        crate::shapes::check_4byte(
            "axpy_silu_gate",
            &[("out", out), ("tmp", tmp)],
            crate::product(&[rows, n]),
        )?;
        crate::shapes::check_4byte("axpy_silu_gate", &[("gate", z)], rows)?;
        // SAFETY: the checked buffers hold `rows * n` values and `rows` scalars.
        check("axpy_silu_gate", unsafe {
            ffi::strata_hip_axpy_silu_gate(
                out.ptr.cast(),
                tmp.ptr.cast(),
                z.ptr.cast(),
                n as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// The GDN causal conv of `rows` tokens in order (the state carries between them): `qkv`/`out` hold `rows` rows of
    /// `channels` values.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_conv_rows(
        &self,
        state: &Buffer,
        qkv: &Buffer,
        w: &Buffer,
        out: &Buffer,
        channels: usize,
        kernel: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[channels, kernel, rows])?;
        let fits = conv_need(channels, kernel, rows)
            .is_some_and(|need| need.fits(state.bytes, w.bytes, qkv.bytes, out.bytes));
        if !fits {
            return Err(HipError::Invalid("gdn conv rows scratch too small".into()));
        }
        // SAFETY: the sizes are checked above.
        check("gdn_conv_rows", unsafe {
            ffi::strata_hip_gdn_conv_rows(
                state.ptr.cast(),
                qkv.ptr.cast(),
                w.ptr.cast(),
                out.ptr.cast(),
                channels as i32,
                kernel as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// [`Self::gdn_l2_rows`] over `heads` contiguous heads, then the scale `scale` on the first `nscale` of them, in one
    /// launch: the q and k heads of the delta-net are adjacent, q is scaled after its normalisation.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when the range is outside `x` or `nscale > heads`; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_l2_scale_rows(
        &self,
        x: &Buffer,
        heads: usize,
        cols: usize,
        eps: f32,
        stride: usize,
        rows: usize,
        nscale: usize,
        scale: f32,
    ) -> Result<(), HipError> {
        if rows == 0 {
            return Ok(());
        }
        let end = (rows - 1)
            .saturating_mul(stride)
            .saturating_add(heads.saturating_mul(cols));
        if nscale > heads || !crate::f32_fits(0, end, x.bytes) {
            return Err(HipError::Invalid(
                "gdn l2+scale rows outside the buffer".into(),
            ));
        }
        // SAFETY: the checked range is inside `x`.
        check("gdn_l2_scale_rows", unsafe {
            ffi::strata_hip_gdn_l2_scale_rows(
                x.ptr.cast::<f32>(),
                heads as i32,
                cols as i32,
                eps,
                stride as i32,
                rows as i32,
                nscale as i32,
                scale,
                self.stream,
            )
        })
    }

    /// L2-normalises `heads` groups of `cols` values at element `at + row * stride + head * cols` of every token row.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a range outside the buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_l2_rows(
        &self,
        x: &Buffer,
        at: usize,
        heads: usize,
        cols: usize,
        eps: f32,
        stride: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        if rows == 0 {
            return Ok(());
        }
        // the original `(at + (rows - 1) * stride + heads * cols) * 4 > bytes`, without a wrapping add
        let end = (rows - 1)
            .saturating_mul(stride)
            .saturating_add(at)
            .saturating_add(heads.saturating_mul(cols));
        if !crate::f32_fits(0, end, x.bytes) {
            return Err(HipError::Invalid("gdn l2 rows outside the buffer".into()));
        }
        // SAFETY: the checked range is inside `x`.
        check("gdn_l2_rows", unsafe {
            ffi::strata_hip_gdn_l2_rows(
                x.ptr.cast::<f32>().add(at),
                heads as i32,
                cols as i32,
                eps,
                stride as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// Scales `n` values at element `at` of every token row by `scale`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a range outside the buffer.
    pub fn gdn_scale_rows(
        &self,
        x: &Buffer,
        at: usize,
        n: usize,
        scale: f32,
        stride: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        if rows == 0 {
            return Ok(());
        }
        let end = (rows - 1)
            .saturating_mul(stride)
            .saturating_add(at)
            .saturating_add(n);
        if !crate::f32_fits(0, end, x.bytes) {
            return Err(HipError::Invalid(
                "gdn scale rows outside the buffer".into(),
            ));
        }
        // SAFETY: the checked range is inside `x`.
        check("gdn_scale_rows", unsafe {
            ffi::strata_hip_gdn_scale_rows(
                x.ptr.cast::<f32>().add(at),
                n as i32,
                scale,
                stride as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// The delta rule over `rows` tokens in order. `conv` holds the rows' conv outputs `stride` values apart with the q,
    /// k and v parts at element offsets `q_off`, `k_off`, `v_off`; `g` and `beta` hold `rows * n_v` values; `out` gets
    /// `rows * n_v * hd`.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for heads that do not fit together, a part outside its row or a short buffer; [`HipError::Hip`] on a
    /// launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_delta_rows(
        &self,
        state: &Buffer,
        conv: &Buffer,
        offs: (usize, usize, usize),
        stride: usize,
        g: &Buffer,
        beta: &Buffer,
        out: &Buffer,
        n_v: usize,
        n_k: usize,
        hd: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[offs.0, offs.1, offs.2, stride, n_v, n_k, hd, rows])?;
        delta_need((n_v, n_k, hd), offs, stride, rows)?.check(
            "gdn_delta_rows",
            (state, conv),
            [g, beta],
            out,
        )?;
        // SAFETY: every buffer holds `rows` token rows of the checked shape.
        check("gdn_delta_rows", unsafe {
            ffi::strata_hip_gdn_delta_rows(
                state.ptr.cast(),
                conv.ptr.cast(),
                offs.0 as i32,
                offs.1 as i32,
                offs.2 as i32,
                stride as i32,
                g.ptr.cast(),
                beta.ptr.cast(),
                out.ptr.cast(),
                n_v as i32,
                n_k as i32,
                hd as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// The delta rule of [`Self::gdn_delta_rows`] for 128-wide heads with every state row split over four lanes (four times the
    /// threads, a shorter chain per token): the same arithmetic except the order of the dot-product sums, so the fast path only.
    /// `snap`, when given, receives the state before every row (`rows` blocks of `n_v * 128 * 128` floats).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a snapshot buffer that is too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_delta_rows_x4(
        &self,
        (state, conv): (&Buffer, &Buffer),
        offs: (usize, usize, usize),
        stride: usize,
        (g, beta, out): (&Buffer, &Buffer, &Buffer),
        (n_v, n_k): (usize, usize),
        rows: usize,
        snap: Option<&Buffer>,
    ) -> Result<(), HipError> {
        crate::int_args(&[offs.0, offs.1, offs.2, stride, n_v, n_k, rows])?;
        let need = delta_need((n_v, n_k, 128), offs, stride, rows)?;
        need.check("gdn_delta_rows_x4", (state, conv), [g, beta], out)?;
        if snap.is_some_and(|s| s.bytes < need.state.saturating_mul(rows)) {
            return Err(HipError::Invalid(
                "gdn delta snapshot buffer too small".into(),
            ));
        }
        // SAFETY: every buffer holds `rows` token rows of the checked shape, `snap` a state for each.
        check("gdn_delta_rows_x4", unsafe {
            ffi::strata_hip_gdn_delta_rows_x4(
                state.ptr.cast(),
                conv.ptr.cast(),
                offs.0 as i32,
                offs.1 as i32,
                offs.2 as i32,
                stride as i32,
                g.ptr.cast(),
                beta.ptr.cast(),
                out.ptr.cast(),
                n_v as i32,
                n_k as i32,
                rows as i32,
                snap.map_or(std::ptr::null_mut(), |s| s.ptr.cast()),
                self.stream,
            )
        })
    }

    /// [`Self::gdn_delta_rows`] for 128-wide heads that also writes the state before every token row to `snap` (`rows` blocks of
    /// `n_v * 128 * 128` floats): the rewind points of a speculative verify window.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a snapshot buffer that is too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gdn_delta_rows_snap(
        &self,
        (state, conv): (&Buffer, &Buffer),
        offs: (usize, usize, usize),
        stride: usize,
        (g, beta, out): (&Buffer, &Buffer, &Buffer),
        (n_v, n_k): (usize, usize),
        rows: usize,
        snap: &Buffer,
    ) -> Result<(), HipError> {
        crate::int_args(&[offs.0, offs.1, offs.2, stride, n_v, n_k, rows])?;
        let need = delta_need((n_v, n_k, 128), offs, stride, rows)?;
        need.check("gdn_delta_rows_snap", (state, conv), [g, beta], out)?;
        if snap.bytes < need.state.saturating_mul(rows) {
            return Err(HipError::Invalid(
                "gdn delta snapshot buffer too small".into(),
            ));
        }
        // SAFETY: every buffer holds `rows` token rows of the checked shape, `snap` a state for each.
        check("gdn_delta_rows_snap", unsafe {
            ffi::strata_hip_gdn_delta_rows_snap(
                state.ptr.cast(),
                conv.ptr.cast(),
                offs.0 as i32,
                offs.1 as i32,
                offs.2 as i32,
                stride as i32,
                g.ptr.cast(),
                beta.ptr.cast(),
                out.ptr.cast(),
                n_v as i32,
                n_k as i32,
                rows as i32,
                snap.ptr.cast(),
                self.stream,
            )
        })
    }

    /// The gated per-head RMS norm of `rows` tokens (`n_v * hd` values each).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for `hd > 128`, overflowing dimensions, or short input/gate/norm/output buffers;
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_norm_gate_rows(
        &self,
        o: &Buffer,
        z: &Buffer,
        norm: &Buffer,
        eps: f32,
        n_v: usize,
        hd: usize,
        sigmoid_gate: bool,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n_v, hd, rows])?;
        if hd > 128 {
            return Err(HipError::Invalid(format!(
                "GDN head dimension {hd} over 128"
            )));
        }
        crate::shapes::check_4byte(
            "gdn_norm_gate_rows",
            &[("input", o), ("gate", z), ("output", out)],
            crate::product(&[rows, n_v, hd]),
        )?;
        crate::shapes::check_4byte("gdn_norm_gate_rows", &[("norm", norm)], hd)?;
        // SAFETY: the checked buffers hold `rows * n_v * hd` values and `hd` norm weights.
        check("gdn_norm_gate_rows", unsafe {
            ffi::strata_hip_gdn_norm_gate_rows(
                o.ptr.cast(),
                z.ptr.cast(),
                norm.ptr.cast(),
                eps,
                n_v as i32,
                hd as i32,
                i32::from(sigmoid_gate),
                out.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// Splits a gated-attention query projection into the query and the gate for `rows` tokens.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short `qfull`, `q`, or `gate` buffers;
    /// [`HipError::Hip`] on a launch failure.
    pub fn split_qgate_rows(
        &self,
        qfull: &Buffer,
        q: &Buffer,
        gate: &Buffer,
        n_head: usize,
        hd: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n_head, hd, rows])?;
        crate::shapes::check_4byte(
            "split_qgate_rows",
            &[("qfull", qfull)],
            crate::product(&[rows, 2, n_head, hd]),
        )?;
        crate::shapes::check_4byte(
            "split_qgate_rows",
            &[("q", q), ("gate", gate)],
            crate::product(&[rows, n_head, hd]),
        )?;
        // SAFETY: the checked buffers hold `rows * n_head * 2 * hd` and `rows * n_head * hd` values.
        check("split_qgate_rows", unsafe {
            ffi::strata_hip_split_qgate_rows(
                qfull.ptr.cast(),
                q.ptr.cast(),
                gate.ptr.cast(),
                n_head as i32,
                hd as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// Repeats each of `rows` token rows of `n` values `times` times (the stream copies of an embedding).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short input/output buffers;
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn repeat_rows(
        &self,
        x: &Buffer,
        n: usize,
        times: usize,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[n, times, rows])?;
        crate::shapes::check_4byte("repeat_rows", &[("input", x)], crate::product(&[rows, n]))?;
        crate::shapes::check_4byte(
            "repeat_rows",
            &[("output", out)],
            crate::product(&[rows, n, times]),
        )?;
        // SAFETY: the checked buffers hold `rows * n` and `rows * n * times` values.
        check("repeat_rows", unsafe {
            ffi::strata_hip_repeat_rows(
                x.ptr.cast(),
                n as i32,
                times as i32,
                out.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// The per-stream RMS norm of `rows` token rows of `h` streams of `e` values.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short residual/output/shared-norm buffers;
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_norm_rows(
        &self,
        res: &Buffer,
        norm: &Buffer,
        e: usize,
        h: usize,
        eps: f32,
        xn: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[e, h, rows])?;
        crate::shapes::check_4byte(
            "hc_norm_rows",
            &[("residual", res), ("output", xn)],
            crate::product(&[rows, h, e]),
        )?;
        // The norm weights are shared by every token row: `k_hc_norm` indexes them by stream (`c * e + i`), not by
        // `blockIdx.y`, so they need one `h * e` tensor rather than `rows * h * e` values.
        crate::shapes::check_4byte("hc_norm_rows", &[("norm", norm)], crate::product(&[h, e]))?;
        // SAFETY: the residual and output hold `rows * h * e` values; the shared norm holds `h * e` values.
        check("hc_norm_rows", unsafe {
            ffi::strata_hip_hc_norm_rows(
                res.ptr.cast(),
                norm.ptr.cast(),
                e as i32,
                h as i32,
                eps,
                xn.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// [`Self::hc_sum_rows`] for one token row and the BF16 `hc` inject projection (`n_out` rows of `h * e` inputs read from
    /// `xn`) in one launch: both outputs equal the two launches' bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer too small; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_sum_inject(
        &self,
        xn: &Buffer,
        gate: &Buffer,
        e: usize,
        h: usize,
        out: &Buffer,
        w: &Buffer,
        y_inj: &Buffer,
        n_out: usize,
    ) -> Result<(), HipError> {
        let he = h.saturating_mul(e);
        if !he.is_multiple_of(8)
            || !crate::f32_fits(0, he, xn.bytes)
            || !crate::f32_fits(0, he, gate.bytes)
            || !crate::f32_fits(0, e, out.bytes)
            || w.bytes < he.saturating_mul(n_out).saturating_mul(2)
            || !crate::f32_fits(0, n_out, y_inj.bytes)
        {
            return Err(HipError::Invalid(
                "hc sum+inject: a buffer is smaller than its shape".into(),
            ));
        }
        // SAFETY: the checks above prove every buffer holds its shape.
        check("hc_sum_inject", unsafe {
            ffi::strata_hip_hc_sum_inject(
                xn.ptr.cast(),
                gate.ptr.cast(),
                e as i32,
                h as i32,
                out.ptr.cast(),
                w.ptr.cast(),
                y_inj.ptr.cast(),
                n_out as i32,
                self.stream,
            )
        })
    }

    /// The gated stream sum of `rows` token rows.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short input/gate/output buffers;
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_sum_rows(
        &self,
        xn: &Buffer,
        gate: &Buffer,
        e: usize,
        h: usize,
        out: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[e, h, rows])?;
        crate::shapes::check_4byte(
            "hc_sum_rows",
            &[("input", xn), ("gate", gate)],
            crate::product(&[rows, h, e]),
        )?;
        crate::shapes::check_4byte(
            "hc_sum_rows",
            &[("output", out)],
            crate::product(&[rows, e]),
        )?;
        // SAFETY: the checked buffers hold `rows * h * e` inputs and `rows * e` outputs.
        check("hc_sum_rows", unsafe {
            ffi::strata_hip_hc_sum_rows(
                xn.ptr.cast(),
                gate.ptr.cast(),
                e as i32,
                h as i32,
                out.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// [`Self::hc_combine_rows`] and then [`Self::hc_norm_rows`] on the updated `res`, in one launch: `res` and `xn` equal the
    /// two launches' results bit for bit.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer too small for `rows` token rows; [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_norm_rows(
        &self,
        res: &Buffer,
        block_out: &Buffer,
        inject: &Buffer,
        norm: &Buffer,
        e: usize,
        h: usize,
        eps: f32,
        xn: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        let stream_vals = h.saturating_mul(e).saturating_mul(rows);
        if !crate::f32_fits(0, stream_vals, res.bytes)
            || !crate::f32_fits(0, stream_vals, xn.bytes)
            || !crate::f32_fits(0, e.saturating_mul(rows), block_out.bytes)
            || !crate::f32_fits(0, h.saturating_mul(rows), inject.bytes)
            || !crate::f32_fits(0, h.saturating_mul(e), norm.bytes)
        {
            return Err(HipError::Invalid(
                "hc combine+norm: a buffer is smaller than its rows".into(),
            ));
        }
        // SAFETY: the checks above prove every buffer holds its rows.
        check("hc_combine_norm_rows", unsafe {
            ffi::strata_hip_hc_combine_norm_rows(
                res.ptr.cast(),
                block_out.ptr.cast(),
                inject.ptr.cast(),
                norm.ptr.cast(),
                e as i32,
                h as i32,
                eps,
                xn.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// [`Self::hc_combine_norm_rows`] that also writes the Q8_1 row of `xn` into `q81` (the bytes of
    /// [`Self::quantize_q8_1_native`] on `xn`), for a width that is a multiple of 256.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer too small for `rows` token rows or a width that is not a multiple of 256;
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_norm_q81_rows(
        &self,
        (res, block_out, inject, norm): (&Buffer, &Buffer, &Buffer, &Buffer),
        (e, h, eps): (usize, usize, f32),
        (xn, q81): (&Buffer, &Buffer),
        rows: usize,
    ) -> Result<(), HipError> {
        let stream_vals = h.saturating_mul(e).saturating_mul(rows);
        let row_vals = crate::product(&[h, e]);
        if !e.is_multiple_of(256)
            || !crate::f32_fits(0, stream_vals, res.bytes)
            || !crate::f32_fits(0, stream_vals, xn.bytes)
            || q8_1_aligned(row_vals, rows).is_none_or(|need| q81.bytes < need)
            || !crate::f32_fits(0, e.saturating_mul(rows), block_out.bytes)
            || !crate::f32_fits(0, h.saturating_mul(rows), inject.bytes)
            || !crate::f32_fits(0, h.saturating_mul(e), norm.bytes)
        {
            return Err(HipError::Invalid(
                "hc combine+norm+q81: a buffer is smaller than its rows or the width is not a multiple of 256".into(),
            ));
        }
        // SAFETY: the checks above prove every buffer holds its rows and the Q8_1 blocks.
        check("hc_combine_norm_q81_rows", unsafe {
            ffi::strata_hip_hc_combine_norm_q81_rows(
                res.ptr.cast(),
                block_out.ptr.cast(),
                inject.ptr.cast(),
                norm.ptr.cast(),
                e as i32,
                h as i32,
                eps,
                xn.ptr.cast(),
                q81.ptr,
                rows as i32,
                self.stream,
            )
        })
    }

    /// [`Self::hc_sum_rows`] for one token row that also writes the Q8_1 row of `out` into `q81` (the bytes of
    /// [`Self::quantize_q8_1_native`] on `out`).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a buffer too small or a width that is not whole 32-blocks; [`HipError::Hip`] on a launch failure.
    pub fn hc_sum_q81(
        &self,
        (xn, gate): (&Buffer, &Buffer),
        (e, h): (usize, usize),
        (out, q81): (&Buffer, &Buffer),
    ) -> Result<(), HipError> {
        let he = h.saturating_mul(e);
        if q8_1_aligned(e, 1).is_none_or(|need| q81.bytes < need)
            || !crate::f32_fits(0, he, xn.bytes)
            || !crate::f32_fits(0, he, gate.bytes)
            || !crate::f32_fits(0, e, out.bytes)
        {
            return Err(HipError::Invalid(
                "hc sum+q81: a buffer is smaller than its shape or the width is not whole 32-blocks".into(),
            ));
        }
        // SAFETY: the checks above prove every buffer holds its shape.
        check("hc_sum_q81", unsafe {
            ffi::strata_hip_hc_sum_q81(
                xn.ptr.cast(),
                gate.ptr.cast(),
                e as i32,
                h as i32,
                out.ptr.cast(),
                q81.ptr,
                self.stream,
            )
        })
    }

    /// The write-back of a block's output into the streams of `rows` token rows.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short residual/block/inject buffers;
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_combine_rows(
        &self,
        res: &Buffer,
        block_out: &Buffer,
        inject: &Buffer,
        e: usize,
        h: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[e, h, rows])?;
        crate::shapes::check_4byte(
            "hc_combine_rows",
            &[("residual", res)],
            crate::product(&[rows, h, e]),
        )?;
        crate::shapes::check_4byte(
            "hc_combine_rows",
            &[("block", block_out)],
            crate::product(&[rows, e]),
        )?;
        crate::shapes::check_4byte(
            "hc_combine_rows",
            &[("inject", inject)],
            crate::product(&[rows, h]),
        )?;
        // SAFETY: the checked buffers hold `rows * h * e`, `rows * e` and `rows * h` values.
        check("hc_combine_rows", unsafe {
            ffi::strata_hip_hc_combine_rows(
                res.ptr.cast(),
                block_out.ptr.cast(),
                inject.ptr.cast(),
                e as i32,
                h as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// The PLE per-stream gates of `rows` token rows.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short key/query/gates buffers;
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gates_rows(
        &self,
        key: &Buffer,
        query: &Buffer,
        e: usize,
        h: usize,
        scale: f32,
        gates: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[e, h, rows])?;
        crate::shapes::check_4byte(
            "ple_gates_rows",
            &[("key", key), ("query", query)],
            crate::product(&[rows, h, e]),
        )?;
        crate::shapes::check_4byte(
            "ple_gates_rows",
            &[("gates", gates)],
            crate::product(&[rows, h]),
        )?;
        // SAFETY: the checked buffers hold `rows * h * e` inputs and `rows * h` gates.
        check("ple_gates_rows", unsafe {
            ffi::strata_hip_ple_gates_rows(
                key.ptr.cast(),
                query.ptr.cast(),
                e as i32,
                h as i32,
                scale,
                gates.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// The PLE gated value of `rows` token rows.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for overflowing dimensions or short value/gates/gated buffers;
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_gated_rows(
        &self,
        value: &Buffer,
        gates: &Buffer,
        e: usize,
        h: usize,
        gated: &Buffer,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[e, h, rows])?;
        crate::shapes::check_4byte(
            "ple_gated_rows",
            &[("value", value)],
            crate::product(&[rows, e]),
        )?;
        crate::shapes::check_4byte(
            "ple_gated_rows",
            &[("gates", gates)],
            crate::product(&[rows, h]),
        )?;
        crate::shapes::check_4byte(
            "ple_gated_rows",
            &[("gated", gated)],
            crate::product(&[rows, h, e]),
        )?;
        // SAFETY: the checked buffers hold `rows * e`, `rows * h` and `rows * h * e` values.
        check("ple_gated_rows", unsafe {
            ffi::strata_hip_ple_gated_rows(
                value.ptr.cast(),
                gates.ptr.cast(),
                e as i32,
                h as i32,
                gated.ptr.cast(),
                rows as i32,
                self.stream,
            )
        })
    }

    /// The PLE dilated conv over `rows` tokens in order (the history carries between them).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn ple_conv_rows(
        &self,
        hist: &Buffer,
        normalized: &Buffer,
        w: &Buffer,
        out: &Buffer,
        dh: usize,
        kern: usize,
        dil: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        if rows == 0 {
            return Ok(());
        }
        // the same checked shapes as the single-token launch, with `rows` activation rows (pass 10 planted the guards
        // here; only the single-token entry point had them)
        let (hist_need, weight_need, row_need) = crate::ple_conv_shapes(dh, kern, dil, rows)?;
        if hist.bytes < hist_need
            || w.bytes < weight_need
            || normalized.bytes < row_need
            || out.bytes < row_need
        {
            return Err(HipError::Invalid(format!(
                "ple_conv_rows buffers: history {} of {hist_need}, weights {} of {weight_need}, inputs {}, output {} of {row_need}",
                hist.bytes, w.bytes, normalized.bytes, out.bytes
            )));
        }
        // SAFETY: the caller sized the buffers for `rows` token rows as for the single-token launch.
        check("ple_conv_rows", unsafe {
            ffi::strata_hip_ple_conv_rows(
                hist.ptr.cast(),
                normalized.ptr.cast(),
                w.ptr.cast(),
                out.ptr.cast(),
                dh as i32,
                kern as i32,
                dil as i32,
                rows as i32,
                self.stream,
            )
        })
    }

    /// Appends `rows` indexer keys at cells `pos0..`.
    ///
    /// # Errors
    /// [`HipError::Hip`] on a launch failure.
    #[allow(clippy::too_many_arguments)]
    pub fn indexer_append_rows(
        &self,
        raw: &Buffer,
        k: &Buffer,
        pos0: usize,
        dim: usize,
        rows: usize,
    ) -> Result<(), HipError> {
        crate::int_args(&[pos0, dim, rows])?;
        if pos0
            .checked_add(rows)
            .and_then(|e| e.checked_mul(dim))
            .and_then(|v| v.checked_mul(4))
            .is_none_or(|b| b > raw.bytes)
            || rows
                .checked_mul(dim)
                .and_then(|v| v.checked_mul(4))
                .is_none_or(|b| b > k.bytes)
        {
            return Err(HipError::Invalid(
                "indexer append range outside the buffers".into(),
            ));
        }
        // SAFETY: the checked buffers hold `rows` token rows, as for the single-token launch.
        check("indexer_append_rows", unsafe {
            ffi::strata_hip_indexer_append_rows(
                raw.ptr.cast(),
                k.ptr.cast(),
                pos0 as i32,
                dim as i32,
                rows as i32,
                self.stream,
            )
        })
    }
}

#[cfg(test)]
mod kind_tests {
    use super::*;

    #[test]
    fn only_the_kinds_of_the_exact_q8k_kernels_have_an_id() {
        // (GGML type id, kernel id, bytes of a 256-value block)
        let table = [
            (GgmlType::Q2K, 10, 84),
            (GgmlType::Q3K, 11, 110),
            (GgmlType::Q4K, 12, 144),
            (GgmlType::Q5K, 13, 176),
            (GgmlType::Q6K, 14, 210),
            (GgmlType::Iq2Xxs, 16, 66),
            (GgmlType::Iq2Xs, 17, 74),
            (GgmlType::Iq3Xxs, 18, 98),
            (GgmlType::Iq3S, 21, 110),
            (GgmlType::Iq2S, 22, 82),
            (GgmlType::Iq1M, 29, 56),
            (GgmlType::Iq4Xs, 30, 136),
        ];
        for (kind, id, bytes) in table {
            assert_eq!(exact_q8k_id(kind), Some(id), "{}", kind.name());
            assert_eq!(
                crate::mat::Mat::row_bytes_checked(kind, 512).ok(),
                Some(2 * bytes),
                "{}",
                kind.name()
            );
        }
        for kind in [
            GgmlType::F32,
            GgmlType::Bf16,
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::Iq1S,
            GgmlType::Pq2_0,
        ] {
            assert_eq!(exact_q8k_id(kind), None, "{}", kind.name());
            assert!(matches!(exact_q8k(kind), Err(HipError::Invalid(_))));
        }
    }
}
