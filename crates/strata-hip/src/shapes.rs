//! What a dense product needs of its buffers (ADR 0041): one computation for the safe wrappers around the kernels. A size that does not
//! fit `usize` comes out as `usize::MAX`, which no buffer holds.
use strata_gguf::GgmlType;

use crate::mat::Mat;
use crate::{Buffer, HipError, fits, product};

/// The bytes of `rows` products of an `n_out` x `n_in` matrix with f32 rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MatvecNeed {
    /// The matrix, in its own blocks.
    pub(crate) weights: usize,
    /// The activation rows, as f32.
    pub(crate) input: usize,
    /// The result rows, as f32.
    pub(crate) output: usize,
}

/// A buffer and the byte its part of the product starts at.
type At<'a> = (&'a Buffer, usize);

/// # Errors
/// [`HipError::Invalid`] for a width that is not whole blocks of `kind`.
pub(crate) fn matvec_need(
    kind: GgmlType,
    n_in: usize,
    n_out: usize,
    rows: usize,
) -> Result<MatvecNeed, HipError> {
    Ok(MatvecNeed {
        weights: product(&[Mat::row_bytes_checked(kind, n_in)?, n_out]),
        input: product(&[rows, n_in, 4]),
        output: product(&[rows, n_out, 4]),
    })
}

impl MatvecNeed {
    /// Refuses the launch `what` when one of `weights`, `inputs` or `outputs` is too short; an activation in another form than f32
    /// is the wrapper's to check, with no `inputs` here.
    pub(crate) fn check(
        &self,
        what: &str,
        weights: &[At<'_>],
        inputs: &[At<'_>],
        outputs: &[At<'_>],
    ) -> Result<(), HipError> {
        for (part, buffers, need) in [
            ("weights", weights, self.weights),
            ("input", inputs, self.input),
            ("output", outputs, self.output),
        ] {
            if let Some((b, at)) = buffers.iter().find(|(b, at)| !fits(*at, need, b.bytes)) {
                return Err(HipError::Invalid(format!(
                    "{what}: the {part} needs {need} bytes at {at} of a {}-byte buffer",
                    b.bytes
                )));
            }
        }
        Ok(())
    }
}

/// The bytes of the delta rule over some token rows of `n_v` value heads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeltaNeed {
    /// The recurrent state: a square a head.
    pub(crate) state: usize,
    /// The rows of the convolution's output, up to the end of the last part read.
    conv: usize,
    /// One scalar a head and row (`g`, `beta`).
    scalars: usize,
    /// The heads' values of every row (the output, and the gate of the norm).
    pub(crate) values: usize,
}

/// `offs` are where the q, k and v parts start in a row of `stride` values.
///
/// # Errors
/// [`HipError::Invalid`] for no heads or rows, value heads that the key heads do not divide, or a part outside its row.
pub(crate) fn delta_need(
    (n_v, n_k, hd): (usize, usize, usize),
    (q, k, v): (usize, usize, usize),
    stride: usize,
    rows: usize,
) -> Result<DeltaNeed, HipError> {
    let (key, value) = (product(&[n_k, hd]), product(&[n_v, hd]));
    let end = q
        .saturating_add(key)
        .max(k.saturating_add(key))
        .max(v.saturating_add(value));
    // The generic delta kernels launch one 128-thread block per value head: a wider state would be decayed but only the
    // first 128 rows would be updated (ADR 0060 D5). The model loaders also refuse it; the public wrappers rely on this.
    if [n_v, n_k, hd, rows].contains(&0) || hd > 128 || !n_v.is_multiple_of(n_k) || end > stride {
        return Err(HipError::Invalid(format!(
            "delta rule: {n_v} value and {n_k} key heads of {hd} (1..=128), parts at {q}, {k}, {v} of {stride} values, {rows} rows"
        )));
    }
    Ok(DeltaNeed {
        state: product(&[n_v, hd, hd, 4]),
        conv: product(&[rows - 1, stride])
            .saturating_add(end)
            .saturating_mul(4),
        scalars: product(&[rows, n_v, 4]),
        values: product(&[rows, n_v, hd, 4]),
    })
}

impl DeltaNeed {
    /// Refuses the launch `what` when a buffer is too short; `scalars` are `g` and `beta`.
    pub(crate) fn check(
        &self,
        what: &str,
        (state, conv): (&Buffer, &Buffer),
        scalars: [&Buffer; 2],
        out: &Buffer,
    ) -> Result<(), HipError> {
        for (part, b, need) in [
            ("state", state, self.state),
            ("convolved row", conv, self.conv),
            ("g", scalars[0], self.scalars),
            ("beta", scalars[1], self.scalars),
            ("output", out, self.values),
        ] {
            if b.bytes < need {
                return Err(HipError::Invalid(format!(
                    "{what}: the {part} needs {need} bytes of a {}-byte buffer",
                    b.bytes
                )));
            }
        }
        Ok(())
    }
}

/// The bytes of the GDN causal convolution over `rows` token rows of `channels` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ConvNeed {
    /// The carried state: `kernel - 1` rows of `channels` f32 values.
    pub(crate) state: usize,
    /// The kernel weights: `channels * kernel` f32 values.
    pub(crate) weight: usize,
    /// The `rows` token rows of `channels` f32 values (the input and output).
    pub(crate) rows: usize,
}

impl ConvNeed {
    /// Whether a state, weights and two row buffers of these byte sizes hold the convolution.
    pub(crate) fn fits(&self, state: usize, weight: usize, first: usize, second: usize) -> bool {
        self.state <= state && self.weight <= weight && self.rows <= first && self.rows <= second
    }
}

/// `None` for no channels or rows, or a kernel under 2 (a zero-column state reads before its window).
pub(crate) fn conv_need(channels: usize, kernel: usize, rows: usize) -> Option<ConvNeed> {
    if channels == 0 || kernel < 2 || rows == 0 {
        return None;
    }
    Some(ConvNeed {
        state: product(&[kernel - 1, channels, 4]),
        weight: product(&[channels, kernel, 4]),
        rows: product(&[rows, channels, 4]),
    })
}

/// The bytes of a quantised activation's separate buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Q8Need {
    /// The scales: f16 a 32-block for Q8_0, f32 a 256-block for Q8_K.
    pub(crate) scales: usize,
    /// The quants, one i8 a value.
    pub(crate) data: usize,
}

impl Q8Need {
    /// The same layout over `rows` rows, saturating on overflow.
    pub(crate) fn rows(self, rows: usize) -> Self {
        Self {
            scales: product(&[self.scales, rows]),
            data: product(&[self.data, rows]),
        }
    }
}

/// A Q8_0 scratch for `values` values, rounded up to whole 32-blocks: f16 scales and i8 data.
pub(crate) fn q8_0_scratch(values: usize) -> Q8Need {
    let blocks = values.div_ceil(32);
    Q8Need {
        scales: product(&[blocks, 2]),
        data: product(&[blocks, 32]),
    }
}

/// A Q8_0 activation of `values` values, `None` unless whole 32-blocks.
pub(crate) fn q8_0_aligned(values: usize) -> Option<Q8Need> {
    values.is_multiple_of(32).then(|| q8_0_scratch(values))
}

/// Bytes of `rows` packed Q8_0 weight rows of `values` values (34 bytes a 32-block).
pub(crate) fn q8_0_packed_bytes(values: usize, rows: usize) -> usize {
    product(&[rows, values / 32, 34])
}

/// A Q8_K scratch for `values` values, rounded up to whole 256-blocks: f32 scales and i8 data.
pub(crate) fn q8_k_scratch(values: usize) -> Q8Need {
    let blocks = values.div_ceil(256);
    Q8Need {
        scales: product(&[blocks, 4]),
        data: product(&[blocks, 256]),
    }
}

/// A Q8_K activation of `values` values, `None` unless whole 256-blocks.
pub(crate) fn q8_k_aligned(values: usize) -> Option<Q8Need> {
    values.is_multiple_of(256).then(|| q8_k_scratch(values))
}

/// A Q8_1 scratch for `rows` rows of `values` values, rounded up to whole 32-blocks (36 bytes a block).
pub(crate) fn q8_1_scratch(values: usize, rows: usize) -> usize {
    product(&[rows, values.div_ceil(32), 36])
}

/// Q8_1 bytes of `rows` rows of `values` values, `None` unless whole 32-blocks.
pub(crate) fn q8_1_aligned(values: usize, rows: usize) -> Option<usize> {
    values
        .is_multiple_of(32)
        .then(|| q8_1_scratch(values, rows))
}

/// MMQ128 bytes of `rows` rows of `values` values (144 bytes a 128-block).
pub(crate) fn mmq128_bytes(values: usize, rows: usize) -> usize {
    product(&[rows, values / 128, 144])
}

/// The last of `rows` positions `start + r * step`: `None` when there are no rows, the product or the addition
/// overflows, or the position is past `i32::MAX`. A caller that checks an exclusive end adds one explicitly.
pub(crate) fn last_position(start: usize, rows: usize, step: usize) -> Option<usize> {
    let last = rows.checked_sub(1)?.checked_mul(step)?.checked_add(start)?;
    (last <= i32::MAX as usize).then_some(last)
}

/// From how many cells on an attention of `rows` rows takes the split kernel; `None` when it cannot. The generic kernel is faster below
/// (the split form costs about 60 us a layer). `bonsai`: every attention may take the matrix-core kernel, which reads any cache format;
/// else a packed cache is read by the split kernel in the one-row form only. Measured on Bonsai 2.5 decode (24 heads over 4 KV heads of
/// 256): f32 about 3,000 cells, q8_0 and q4_0 about 1,500 to 2,000 (the generic kernel dequantises every value, so a packed cache gains
/// earlier). A verify window of 2 to 15 rows must take it too: the generic kernel's cost grows with every cached cell.
pub(crate) fn split_min_cells(bonsai: bool, rows: usize, packed: bool) -> Option<usize> {
    match (bonsai, rows == 1, packed) {
        (false, false, true) => None,
        (true, true, true) => Some(1536),
        (true, true, false) => Some(3072),
        (_, _, true) => Some(128),
        (_, _, false) => Some(384),
    }
}

/// # Errors
/// [`HipError::Invalid`] for heads that the rope kernels do not take: over 256 wide, or rotated by an odd number of values.
pub(crate) fn check_rotated(hd: usize, n_rot: usize) -> Result<(), HipError> {
    if hd > 256 {
        return Err(HipError::Invalid(format!("head dimension {hd} over 256")));
    }
    if !n_rot.is_multiple_of(2) {
        return Err(HipError::Invalid(format!("rotate length {n_rot} is odd")));
    }
    Ok(())
}

/// # Errors
/// [`HipError::Invalid`] for a selection of `k` out of `n` logits that the routers do not make. More than there are would leave a round
/// in which every entry is used, and read before the first one.
pub(crate) fn check_top_k(k: usize, n: usize) -> Result<(), HipError> {
    if !(1..=64).contains(&k) {
        return Err(HipError::Invalid(format!("top-k {k} outside 1..=64")));
    }
    if k > n {
        return Err(HipError::Invalid(format!(
            "top-k {k} is more than the {n} routing logits"
        )));
    }
    Ok(())
}

/// The expert that a router on the card chose, out of `n`.
///
/// # Errors
/// [`HipError::Invalid`] for an id that names none (a failed launch leaves whatever was there).
pub(crate) fn expert_index(id: i32, n: usize) -> Result<usize, HipError> {
    usize::try_from(id)
        .ok()
        .filter(|&e| e < n)
        .ok_or_else(|| HipError::Invalid(format!("expert {id} outside {n}")))
}

/// How many of `rows` rows of `row_bytes` a scratch of `mib` MiB holds, one at least.
pub(crate) fn rows_in(mib: usize, row_bytes: usize, rows: usize) -> usize {
    let bytes = mib.saturating_mul(1 << 20);
    (bytes / row_bytes.max(1)).clamp(1, rows.max(1))
}

/// Refuses the launch `what` when the quantised activation `b` is shorter than `need` bytes.
pub(crate) fn check_activation(what: &str, b: &Buffer, need: usize) -> Result<(), HipError> {
    if b.bytes < need {
        return Err(HipError::Invalid(format!(
            "{what}: the quantised input needs {need} bytes of a {}-byte buffer",
            b.bytes
        )));
    }
    Ok(())
}

/// Refuses the launch `what` when any named buffer holds fewer than `values` 4-byte cells (f32 or i32) from its start;
/// `f32_fits` keeps the byte arithmetic checked.
pub(crate) fn check_4byte(
    what: &str,
    parts: &[(&str, &Buffer)],
    values: usize,
) -> Result<(), HipError> {
    for (name, b) in parts {
        if !crate::f32_fits(0, values, b.bytes) {
            return Err(HipError::Invalid(format!(
                "{what}: the {name} needs {values} 4-byte values of a {}-byte buffer",
                b.bytes
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(bytes: usize) -> std::mem::ManuallyDrop<Buffer> {
        // only its size is read
        Buffer::borrowed(std::ptr::null_mut(), bytes, true)
    }

    // covers S11-R011
    #[test]
    fn a_product_needs_whole_blocks_and_f32_rows() {
        for (kind, n_in, weights) in [
            (GgmlType::F32, 64, 64 * 4 * 3),
            (GgmlType::Bf16, 64, 64 * 2 * 3),
            (GgmlType::Q8_0, 64, 68 * 3),
            (GgmlType::Q4K, 512, 288 * 3),
        ] {
            let need = matvec_need(kind, n_in, 3, 5).unwrap();
            assert_eq!(need.weights, weights, "{}", kind.name());
            assert_eq!((need.input, need.output), (5 * n_in * 4, 5 * 3 * 4));
        }
        assert!(matvec_need(GgmlType::Q8_0, 33, 3, 1).is_err());
        let huge = matvec_need(GgmlType::F32, 1 << 40, 1 << 40, 1 << 40).unwrap();
        assert_eq!(
            (huge.weights, huge.input, huge.output),
            (usize::MAX, usize::MAX, usize::MAX)
        );
    }

    // covers S11-R011, ADR 0060 D5: the delta kernels update only the first 128 state rows, so wider heads are refused
    #[test]
    fn the_delta_rule_takes_head_widths_up_to_128() {
        for hd in [1usize, 64, 128] {
            let stride = 3 * hd;
            let need = delta_need((1, 1, hd), (0, hd, 2 * hd), stride, 1)
                .unwrap_or_else(|e| panic!("head {hd}: {e}"));
            assert_eq!(need.state, hd * hd * 4, "head {hd}");
        }
        for hd in [129usize, 256, 1024] {
            let stride = 3 * hd;
            assert!(
                delta_need((1, 1, hd), (0, hd, 2 * hd), stride, 1).is_err(),
                "head {hd}"
            );
        }
    }

    // covers S11-R011
    #[test]
    fn the_delta_rule_needs_whole_heads_inside_each_row() {
        // 4 value and 2 key heads of 8: q and k take 16 values, v 32; a row of 70 has 6 unused at its end
        let heads = (4, 2, 8);
        let need = delta_need(heads, (0, 16, 32), 70, 3).unwrap();
        assert_eq!((need.state, need.values), (4 * 8 * 8 * 4, 3 * 4 * 8 * 4));
        // the last row ends with v, not with the stride
        assert_eq!((need.conv, need.scalars), ((2 * 70 + 64) * 4, 3 * 4 * 4));
        for (heads, offs, stride, rows) in [
            (heads, (0, 16, 32), 63, 3),
            (heads, (0, 55, 16), 70, 3),
            (heads, (usize::MAX, 16, 32), 70, 3),
            (heads, (0, 16, 32), 70, 0),
            ((4, 3, 8), (0, 24, 48), 90, 1),
            ((4, 0, 8), (0, 0, 0), 90, 1),
            ((0, 2, 8), (0, 16, 32), 90, 1),
            ((4, 2, 0), (0, 0, 0), 90, 1),
            ((1, 1, 129), (0, 129, 258), 387, 1),
            ((1, 1, 256), (0, 256, 512), 768, 1),
        ] {
            assert!(delta_need(heads, offs, stride, rows).is_err(), "{heads:?}");
        }
        let sizes = [
            need.state,
            need.conv,
            need.scalars,
            need.scalars,
            need.values,
        ];
        for short in 0..=sizes.len() {
            let [state, conv, g, beta, out]: [_; 5] =
                std::array::from_fn(|i| buffer(sizes[i] - usize::from(i == short)));
            let got = need.check("test", (&state, &conv), [&g, &beta], &out);
            assert_eq!(got.is_ok(), short == sizes.len(), "{short}: {got:?}");
        }
    }

    #[test]
    fn a_long_enough_attention_is_split() {
        let table = |packed| {
            [(false, 1), (false, 8), (true, 1), (true, 8)]
                .map(|(bonsai, rows)| split_min_cells(bonsai, rows, packed))
        };
        assert_eq!(table(false), [Some(384), Some(384), Some(3072), Some(384)]);
        assert_eq!(table(true), [Some(128), None, Some(1536), Some(128)]);
    }

    // covers S11-R011
    #[test]
    fn heads_and_selections_outside_the_kernels_are_refused() {
        assert!(check_rotated(256, 128).is_ok() && check_rotated(8, 0).is_ok());
        assert!(check_rotated(257, 128).is_err() && check_rotated(256, 127).is_err());
        assert!(check_top_k(1, 1).is_ok() && check_top_k(64, 64).is_ok());
        for (k, n) in [(0, 8), (65, 100), (9, 8)] {
            assert!(check_top_k(k, n).is_err(), "{k} of {n}");
        }
    }

    #[test]
    fn a_routed_id_names_an_expert() {
        assert_eq!(
            [0, 7].map(|id| expert_index(id, 8).ok()),
            [Some(0), Some(7)]
        );
        for id in [-1, 8, i32::MIN, i32::MAX] {
            assert!(expert_index(id, 8).is_err(), "{id}");
        }
    }

    #[test]
    fn a_scratch_holds_whole_rows_and_one_at_least() {
        assert_eq!(rows_in(1, 1 << 18, 256), 4);
        assert_eq!(rows_in(1, (1 << 18) + 1, 256), 3);
        assert_eq!((rows_in(128, 8, 256), rows_in(0, 8, 256)), (256, 1));
        assert_eq!((rows_in(1, 1 << 30, 256), rows_in(1, 0, 256)), (1, 256));
        // an absurd STRATA_HIP_SCORES_MIB used to shift its bits away
        assert_eq!(rows_in(usize::MAX, 1 << 20, 256), 256);
    }

    // covers S11-R011
    #[test]
    fn the_conv_needs_its_window_weights_and_rows() {
        let one = conv_need(8, 2, 1).unwrap();
        assert_eq!((one.state, one.weight, one.rows), (32, 64, 32));
        assert_eq!(conv_need(8, 2, 3).unwrap().rows, 3 * one.rows);
        for problem in [(8, 1, 1), (8, 0, 1), (0, 2, 1), (8, 2, 0)] {
            assert_eq!(conv_need(problem.0, problem.1, problem.2), None);
        }
        let all = usize::MAX;
        assert_eq!(conv_need(all, 4, 1).unwrap().state, all);
        assert_eq!(conv_need(1, all, 1).unwrap().weight, all);
        assert_eq!(conv_need(1, 2, all).unwrap().rows, all);
        let sizes = [one.state, one.weight, one.rows, one.rows];
        for short in 0..=4 {
            let [state, weight, input, output]: [_; 4] =
                std::array::from_fn(|i| sizes[i] - usize::from(i == short));
            assert_eq!(one.fits(state, weight, input, output), short == 4);
        }
    }

    #[test]
    fn q8_sizes_round_scratch_and_require_aligned_inputs() {
        for width in [0usize, 31, 32, 33, 127, 128, 129] {
            let (blocks, rows) = (width.div_ceil(32), 3);
            assert_eq!(
                q8_0_scratch(width),
                Q8Need {
                    scales: blocks * 2,
                    data: blocks * 32
                }
            );
            assert_eq!(q8_0_scratch(width).rows(rows).data, blocks * 32 * rows);
            assert_eq!(q8_0_aligned(width).is_some(), width.is_multiple_of(32));
            assert_eq!(q8_0_packed_bytes(width, rows), rows * (width / 32) * 34);
            let k = width.div_ceil(256);
            assert_eq!(
                (q8_k_scratch(width).scales, q8_k_scratch(width).data),
                (k * 4, k * 256)
            );
            assert_eq!(q8_k_aligned(width).is_some(), width.is_multiple_of(256));
            assert_eq!(q8_1_scratch(width, rows), blocks * 36 * rows);
            assert_eq!(
                q8_1_aligned(width, rows).is_some(),
                width.is_multiple_of(32)
            );
            if crate::Hip::is_built() && width.is_multiple_of(32) && width > 0 {
                assert_eq!(
                    q8_1_aligned(width, rows),
                    Some(crate::Hip::q8_1_rows_bytes(width, rows))
                );
            }
            assert_eq!(mmq128_bytes(width, rows), rows * (width / 128) * 144);
        }
        let all = usize::MAX;
        assert_eq!(
            q8_0_scratch(all).rows(all),
            Q8Need {
                scales: all,
                data: all
            }
        );
        assert_eq!(q8_k_scratch(all).data, all);
        assert_eq!(q8_1_scratch(all, 1), all);
        assert_eq!(q8_0_packed_bytes(all, all), all);
        assert_eq!(mmq128_bytes(all, all), all);
        assert_eq!(crate::Hip::q8_1_rows_bytes(all, 1), all);
    }

    #[test]
    fn the_last_of_rows_positions_is_checked() {
        assert_eq!(last_position(0, 0, 1), None);
        assert_eq!(last_position(7, 1, usize::MAX), Some(7));
        assert_eq!(last_position(10, 4, 3), Some(19));
        let max = i32::MAX as usize;
        assert_eq!(last_position(max, 1, 1), Some(max));
        assert_eq!(last_position(max - 3, 2, 3), Some(max));
        for (start, rows, step) in [
            (max, 2, 1),
            (max - 2, 2, 3),
            (usize::MAX, 2, 1),
            (0, 2, usize::MAX),
        ] {
            assert_eq!(
                last_position(start, rows, step),
                None,
                "{start} {rows} {step}"
            );
        }
    }

    // covers S11-R011
    #[test]
    fn each_buffer_one_byte_short_is_named() {
        let need = matvec_need(GgmlType::Q8_0, 64, 3, 2).unwrap();
        let (w, x, y) = (buffer(204 + 8), buffer(512), buffer(24 + 4));
        let check = |w_at, x_at, y_at| {
            need.check("test", &[(&w, 0), (&w, w_at)], &[(&x, x_at)], &[(&y, y_at)])
                .map_err(|e| e.to_string())
        };
        assert_eq!(check(8, 0, 4), Ok(()));
        for (r, says) in [
            (check(9, 0, 0), "weights"),
            (check(0, 1, 0), "input"),
            (check(0, 0, 5), "output"),
            (check(usize::MAX, 0, 0), "weights"),
        ] {
            assert!(r.clone().unwrap_err().contains(says), "{r:?}");
        }
        assert!(check_activation("test", &x, 512).is_ok());
        assert!(check_activation("test", &x, 513).is_err());
    }
}
