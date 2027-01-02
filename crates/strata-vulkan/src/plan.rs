//! What the engine decides from sizes and positions before it records anything: no device here.
use strata_engine::model::{LayerState, SeqState};

use crate::engine::SNAP_ROWS;

/// The device MLA buffers that need no look at the card.
const MLA_ALWAYS: u64 = 1 << 30;
/// The most the device MLA cache, weights and scratch may take (DeepSeek-Coder-V2-Lite at 32k needs 2,425 MiB).
const MLA_CAP: u64 = 5 << 29;

/// Whether `deepseek2` attention goes on the device, with `need` bytes of buffers. Up to 1 GiB it does, as before.
/// Above that, only if every expert (`experts` bytes) still fits beside them in `room` (free above the floor) with the
/// slack: the shader paths need all experts resident, so a larger cache must not push them off.
pub(crate) fn device_mla_fits(need: u64, room: Option<u64>, experts: u64) -> bool {
    need <= MLA_ALWAYS
        || (need <= MLA_CAP
            && room.is_some_and(|r| {
                r >= need
                    .saturating_add(experts)
                    .saturating_add(crate::vram_gate::SLACK)
            }))
}

/// Whether a prompt chunk's experts may be picked by the card: the batched id kernel (`kquant_matvec_rows_ids`) has no
/// `IQ4_NL` branch and would write zeros (S24-R033).
pub(crate) fn batched_id_kernel_takes(
    mut experts: impl Iterator<Item = strata_gguf::GgmlType>,
) -> bool {
    !experts.any(|ty| ty == strata_gguf::GgmlType::Iq4Nl)
}

/// The most experts `route_ds2` picks from without repeating one: it skips an already chosen id only below 256
/// (S24-R034).
pub(crate) const ROUTE_DS2_MAX_EXPERTS: usize = 256;

/// The rewind points that a chunk of `rows` tokens leaves: one after each row but the last of a verify window, none for a longer chunk.
pub(crate) fn snap_rows(rows: usize) -> usize {
    if rows <= SNAP_ROWS + 1 {
        rows.saturating_sub(1)
    } else {
        0
    }
}

/// Where a rewind to the first `rows` rows of the last window ends: the window started at `base` and saved `saved` points, the mark is at
/// `mark`, and the sequence is at `pos`. `None` when it cannot: no such point, a mark somewhere else, or nothing to take back.
pub(crate) fn rewind_to(
    (base, saved): (usize, usize),
    mark: Option<usize>,
    pos: usize,
    rows: usize,
) -> Option<usize> {
    let end = base.checked_add(rows)?;
    (rows > 0 && rows <= saved && mark == Some(base) && pos > end).then_some(end)
}

/// Over how many cell ranges a prompt attention over `cells` cells is split, and the cells of each: about 384 workgroups when one range
/// takes `groups`, at least 512 cells a range, and at most `most` ranges.
pub(crate) fn coop_splits(groups: usize, cells: usize, most: usize) -> (usize, usize) {
    let splits = 384usize.div_ceil(groups).min(cells / 512).clamp(1, most);
    (splits, cells.div_ceil(splits).next_multiple_of(32))
}

/// The query rows of a cooperative attention (`rows` tokens of `groups` query heads per KV head) and those rows rounded up to the
/// 128-row kernel tile.
pub(crate) fn coop_rows(rows: usize, groups: usize) -> (usize, usize) {
    let r = rows * groups;
    (r, r.div_ceil(128) * 128)
}

/// The rows of activations one workgroup of `kquant_matvec_tiled` takes (the `TILE` of that shader).
const KQ_TILE: usize = 8;
/// The fewest rows that take the tiled kernel: below it a workgroup would leave most of its tile unused. Not tuned on a
/// card.
const KQ_TILED_ROWS: usize = 4;

/// The two kernels of a k-quant product over several activation rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KqKernel {
    /// `kquant_matvec_t`: one workgroup per 8 matrix rows and activation row.
    PerRow,
    /// `kquant_matvec_tiled`: one workgroup per 8 matrix rows and [`KQ_TILE`] activation rows.
    Tiled,
}

/// The kernel and dispatch grid of a k-quant product of a matrix of `n` rows over `t` activation rows (S19-R194). Both
/// kernels give the same bits.
pub(crate) fn kquant_grid(n: usize, t: usize) -> (KqKernel, [u32; 3]) {
    let groups = n.div_ceil(8).max(1) as u32;
    if t < KQ_TILED_ROWS {
        (KqKernel::PerRow, [groups, t as u32, 1])
    } else {
        (KqKernel::Tiled, [groups, t.div_ceil(KQ_TILE) as u32, 1])
    }
}

/// A part of a buffer that is read back: (buffer, offset, length).
pub(crate) type Piece = (usize, u64, u64);

/// The submissions that read buffers of `sizes` bytes through a staging buffer of `stage`: pieces in order, each starting at a multiple of 16
/// in the staging buffer.
pub(crate) fn readbacks(sizes: &[u64], stage: u64) -> Vec<Vec<Piece>> {
    let mut batches: Vec<Vec<Piece>> = Vec::new();
    let mut used = stage;
    for (i, &size) in sizes.iter().enumerate() {
        let mut at = 0;
        while at < size {
            let len = (size - at).min(stage);
            let room = len.next_multiple_of(16);
            match batches.last_mut().filter(|_| used + room <= stage) {
                Some(batch) => {
                    batch.push((i, at, len));
                    used += room;
                }
                None => {
                    batches.push(vec![(i, at, len)]);
                    used = room;
                }
            }
            at += len;
        }
    }
    batches
}

/// The sizes of a sequence's state, in values.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StateShape {
    /// The convolution history of a delta layer.
    pub(crate) conv: usize,
    /// The recurrent state of a delta layer.
    pub(crate) state: usize,
    /// The keys (and the values) of a position in an attention layer.
    pub(crate) row: usize,
    /// The positions the cache holds.
    pub(crate) positions: usize,
}

/// Checks a whole saved state before any of it is uploaded, so that a refused one leaves the sequence as it was. `attention` says of each
/// layer whether it is an attention layer.
///
/// # Errors
/// What does not fit.
pub(crate) fn check_state(
    st: &SeqState,
    attention: &[bool],
    shape: StateShape,
) -> Result<(), String> {
    if st.layers.len() != attention.len() {
        return Err(format!(
            "the state has {} layers, the model {}",
            st.layers.len(),
            attention.len()
        ));
    }
    let pos = st.pos as usize;
    if pos > shape.positions {
        return Err(format!(
            "the state holds {pos} positions, the cache {}",
            shape.positions
        ));
    }
    for (il, (layer, &attention)) in st.layers.iter().zip(attention).enumerate() {
        match layer {
            LayerState::Linear(s) if !attention => {
                if s.conv.len() != shape.conv || s.s.len() != shape.state {
                    return Err(format!("the state of delta layer {il} has the wrong size"));
                }
            }
            LayerState::Attn(c) if attention => {
                if c.k.len() != pos * shape.row || c.v.len() != c.k.len() {
                    return Err(format!(
                        "the KV of attention layer {il} is not the state's position"
                    ));
                }
            }
            _ => return Err(format!("layer {il} of the state is of another kind")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        StateShape, check_state, coop_rows, coop_splits, device_mla_fits, readbacks, rewind_to,
        snap_rows,
    };
    use crate::engine::SNAP_ROWS;
    use strata_engine::attention::{KvCache, KvFormat};
    use strata_engine::deltanet::LinearState;
    use strata_engine::model::{LayerState, SeqState};

    // covers S19-R194
    #[test]
    fn four_rows_and_more_take_the_tiled_kquant_kernel() {
        use super::{KqKernel, kquant_grid};
        assert_eq!(kquant_grid(2560, 1), (KqKernel::PerRow, [320, 1, 1]));
        assert_eq!(kquant_grid(2560, 3), (KqKernel::PerRow, [320, 3, 1]));
        assert_eq!(kquant_grid(2560, 4), (KqKernel::Tiled, [320, 1, 1]));
        assert_eq!(kquant_grid(2560, 9), (KqKernel::Tiled, [320, 2, 1]));
        assert_eq!(kquant_grid(10, 64), (KqKernel::Tiled, [2, 8, 1]));
        assert_eq!(kquant_grid(3, 128), (KqKernel::Tiled, [1, 16, 1]));
        // an empty product still dispatches one workgroup row, which writes nothing
        assert_eq!(kquant_grid(0, 1), (KqKernel::PerRow, [1, 1, 1]));
    }

    #[test]
    fn cooperative_rows_round_to_the_128_row_tile() {
        assert_eq!(coop_rows(127, 1), (127, 128));
        assert_eq!(coop_rows(128, 1), (128, 128));
        assert_eq!(coop_rows(129, 1), (129, 256));
        assert_eq!(coop_rows(0, 6), (0, 0));
        assert_eq!(coop_rows(21, 6), (126, 128));
        assert_eq!(coop_rows(22, 6), (132, 256));
        assert_eq!(coop_rows(256, 6), (1536, 1536));
    }

    #[test]
    fn a_window_leaves_a_point_after_each_row_but_the_last() {
        assert_eq!([0, 1, 2].map(snap_rows), [0, 0, 1]);
        assert_eq!(snap_rows(SNAP_ROWS + 1), SNAP_ROWS);
        assert_eq!(snap_rows(SNAP_ROWS + 2), 0);
    }

    #[test]
    fn a_rewind_ends_at_a_saved_row_of_the_marked_window() {
        // a window of four rows at 100 saved three points
        let window = (100, snap_rows(4));
        for (rows, end) in [(0, None), (1, Some(101)), (3, Some(103)), (4, None)] {
            assert_eq!(rewind_to(window, Some(100), 104, rows), end, "{rows}");
        }
        assert_eq!(rewind_to(window, Some(99), 104, 2), None);
        assert_eq!(rewind_to(window, None, 104, 2), None);
        // already there, or before it
        assert_eq!(rewind_to(window, Some(100), 102, 2), None);
        assert_eq!(rewind_to((100, 0), Some(100), 104, 1), None);
    }

    #[test]
    fn an_attention_splits_when_its_ranges_stay_long() {
        assert_eq!(coop_splits(32, 511, 8), (1, 512));
        assert_eq!(coop_splits(32, 2047, 8), (3, 704));
        assert_eq!(coop_splits(32, 2048, 8), (4, 512));
        assert_eq!(coop_splits(32, 65_536, 8), (8, 8192));
        // enough workgroups without a split
        assert_eq!(coop_splits(384, 65_536, 8), (1, 65_536));
        for cells in [1, 513, 5000, 32_768] {
            let (splits, each) = coop_splits(48, cells, 8);
            assert!(splits * each >= cells && each % 32 == 0, "{cells}");
        }
    }

    #[test]
    fn readbacks_fill_the_staging_buffer_in_order() {
        assert_eq!(readbacks(&[], 64), Vec::<Vec<_>>::new());
        // 20 bytes take 32 of the staging buffer: a third does not fit beside two
        let batches = readbacks(&[20, 0, 20, 20], 64);
        assert_eq!(batches, [vec![(0, 0, 20), (2, 0, 20)], vec![(3, 0, 20)]]);
        // a buffer larger than the staging one comes in pieces, the last beside the next buffer
        let batches = readbacks(&[150, 30], 64);
        let want = [
            vec![(0, 0, 64)],
            vec![(0, 64, 64)],
            vec![(0, 128, 22), (1, 0, 30)],
        ];
        assert_eq!(batches, want);
    }

    #[test]
    fn a_state_is_checked_to_its_last_layer() {
        let delta = |conv, s| {
            LayerState::Linear(LinearState {
                conv: vec![0.0; conv],
                s: vec![0.0; s],
            })
        };
        let attn = |k: usize, v: usize| {
            let mut c = KvCache::new(KvFormat::F32);
            c.k.push(&vec![0.0; k], k.max(1));
            c.v.push(&vec![0.0; v], v.max(1));
            LayerState::Attn(c)
        };
        let shape = StateShape {
            conv: 6,
            state: 9,
            row: 4,
            positions: 10,
        };
        let check = |pos, layers| check_state(&SeqState { pos, layers }, &[false, true], shape);
        assert_eq!(check(3, vec![delta(6, 9), attn(12, 12)]), Ok(()));
        assert_eq!(check(0, vec![delta(6, 9), attn(0, 0)]), Ok(()));
        for (pos, layers, says) in [
            (3, vec![delta(6, 9)], "1 layers"),
            (11, vec![delta(6, 9), attn(44, 44)], "11 positions"),
            (3, vec![delta(6, 8), attn(12, 12)], "delta layer 0"),
            (3, vec![delta(5, 9), attn(12, 12)], "delta layer 0"),
            (3, vec![delta(6, 9), attn(8, 8)], "attention layer 1"),
            (3, vec![delta(6, 9), attn(12, 8)], "attention layer 1"),
            (3, vec![delta(6, 9), delta(6, 9)], "another kind"),
            (3, vec![attn(12, 12), attn(12, 12)], "another kind"),
        ] {
            let e = check(pos, layers).unwrap_err();
            assert!(e.contains(says), "{e}");
        }
    }

    // covers S24-R031
    #[test]
    fn a_large_mla_cache_goes_on_the_card_only_beside_every_expert() {
        const G: u64 = 1 << 30;
        // small: as before, whatever the card says
        assert!(device_mla_fits(G, None, 100 * G));
        // large: needs room for itself, the experts and the slack
        assert!(!device_mla_fits(2 * G, None, 0));
        assert!(device_mla_fits(2 * G, Some(12 * G), 9 * G));
        assert!(!device_mla_fits(2 * G, Some(11 * G), 9 * G));
        // over the cap: never
        assert!(!device_mla_fits(5 * G / 2 + 1, Some(100 * G), 0));
    }

    // covers S24-R033
    #[test]
    fn iq4_nl_experts_keep_the_prompt_off_the_batched_id_kernel() {
        use strata_gguf::GgmlType as T;
        assert!(super::batched_id_kernel_takes(
            [T::Q4K, T::Iq4Xs, T::Q8_0].into_iter()
        ));
        assert!(!super::batched_id_kernel_takes(
            [T::Q4K, T::Iq4Nl].into_iter()
        ));
    }
}
