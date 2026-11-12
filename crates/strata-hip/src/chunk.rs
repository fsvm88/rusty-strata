//! Helpers of the batched prompt paths of the whole-model engines (`lfm2moe`, `granitehybrid`, `bailingmoe3`; ADR 0035): a chunk of up to
//! 256 token rows runs the projections as row-batched launches (the fp16 GEMM for big batches), the routed experts as grouped tiles
//! (ADR 0034), and only the recurrent mixers token by token on the device.

use crate::mat::{Mat, silu_mul_rows};
use crate::{Buffer, Hip, HipError, f32_buffer};

/// The buffers of the grouped routed experts of a chunk of `rows` tokens.
pub(crate) struct GroupBufs {
    pub(crate) logits: Buffer,
    pub(crate) ids: Buffer,
    pub(crate) wts: Buffer,
    perm: Buffer,
    tiles: Buffer,
    n_tiles: Buffer,
    q81x: Buffer,
    q81a: Buffer,
    pg: Buffer,
    pu: Buffer,
    pd: Buffer,
}

impl GroupBufs {
    pub(crate) fn new(
        hip: &Hip,
        rows: usize,
        (e, used, nff, ne): (usize, usize, usize, usize),
    ) -> Result<Self, HipError> {
        let pairs = (rows * used).max(1);
        Ok(Self {
            logits: f32_buffer(hip, (rows * ne).max(1))?,
            ids: hip.alloc(pairs * 4)?,
            wts: hip.alloc(pairs * 4)?,
            perm: hip.alloc(pairs * 4)?,
            tiles: hip.alloc(Hip::group_tile_bytes(Hip::group_max_tiles(
                pairs,
                ne.max(1),
            )))?,
            n_tiles: hip.alloc(4)?,
            q81x: hip.alloc(Hip::q8_1_rows_bytes(e.next_multiple_of(32), rows))?,
            q81a: hip.alloc(Hip::q8_1_rows_bytes(nff.next_multiple_of(32), pairs))?,
            pg: f32_buffer(hip, nff * pairs)?,
            pu: f32_buffer(hip, nff * pairs)?,
            pd: f32_buffer(hip, e * pairs)?,
        })
    }

    /// The routed experts of `t` tokens whose ids and weights are in `self.ids`/`self.wts` (`[token][slot]`): `cur` holds the normed token
    /// rows (`e` wide); `out` gets the weighted sum of the slots (`[token][e]`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn experts(
        &self,
        hip: &Hip,
        (gate, up, down): (&Mat, &Mat, &Mat),
        cur: &Buffer,
        out: &Buffer,
        t: usize,
        (e, used, nff, ne): (usize, usize, usize, usize),
    ) -> Result<(), HipError> {
        let np = t * used;
        let mt = Hip::group_max_tiles(np, ne);
        let tl = (&self.perm, &self.tiles, &self.n_tiles);
        hip.group_build(&self.ids, np, ne, &self.perm, &self.tiles, &self.n_tiles)?;
        hip.quantize_q8_1(cur, &self.q81x, e, t)?;
        gate.matvec_grouped(hip, &self.q81x, used, &self.pg, tl, mt)?;
        up.matvec_grouped(hip, &self.q81x, used, &self.pu, tl, mt)?;
        silu_mul_rows(hip, &self.pg, &self.pu, nff, np)?;
        hip.quantize_q8_1(&self.pg, &self.q81a, nff, np)?;
        down.matvec_grouped(hip, &self.q81a, 1, &self.pd, tl, mt)?;
        hip.combine_pairs(out, &self.pd, &self.wts, used, e, t)
    }
}

/// `y = m * x` for `t` rows (the Q8_0 quantisation of the rows is made first when the kind wants one and the fast kernel does not take the call).
pub(crate) fn mm_rows(
    hip: &Hip,
    q8: (&Buffer, &Buffer),
    m: &Mat,
    x: &Buffer,
    y: &Buffer,
    t: usize,
) -> Result<(), HipError> {
    if m.wants_q8_0() {
        hip.quantize_q8_0(x, q8.0, q8.1, t * m.cols)?;
    }
    m.matvec_rows(hip, None, x, Some(q8), y, t)
}

/// A non-owning view of `n` f32 values at `at` values into `b`.
pub(crate) fn view(b: &Buffer, at: usize, n: usize) -> std::mem::ManuallyDrop<Buffer> {
    Buffer::borrowed(
        (b.address() + at * 4) as *mut std::os::raw::c_void,
        n * 4,
        false,
    )
}
