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
    ///
    /// Trusted-producer helper: every caller (`bailing`, `granite`, `lfm2` chunk paths) fills `self.ids` with
    /// `route_ds2` over `ne` experts immediately before, and the matrices are loaded for the same `ne` experts;
    /// `group_build` writes the tile table on this stream for those ids.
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
    cells(b, at, n, 4)
}

/// A non-owning view of `n` bytes at `at` bytes into `b`.
pub(crate) fn view_bytes(b: &Buffer, at: usize, n: usize) -> std::mem::ManuallyDrop<Buffer> {
    cells(b, at, n, 1)
}

/// The view of `n` cells of `cell` bytes at cell `at`. Every caller computes the range from the model's shape. It is checked in
/// release builds too: a view past the end claims the size it asked for, so no wrapper could catch it later, and the device
/// would read another allocation's memory.
fn cells(b: &Buffer, at: usize, n: usize, cell: usize) -> std::mem::ManuallyDrop<Buffer> {
    assert!(
        crate::cells_fit(at, n, cell, b.bytes()),
        "a view of {n} x {cell} bytes at {at} past the {} bytes of the buffer",
        b.bytes()
    );
    Buffer::borrowed(
        (b.address() + at * cell) as *mut std::os::raw::c_void,
        n * cell,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_lies_inside_its_buffer_or_panics() {
        // a borrowed host buffer needs no device: a view only does arithmetic on the address and the size
        let vals = [0f32; 8];
        let b = Buffer::borrowed(vals.as_ptr().cast_mut().cast(), 32, true);
        let v = view(&b, 6, 2);
        assert_eq!((v.address() - b.address(), v.bytes()), (24, 8));
        let v = view_bytes(&b, 32, 0);
        assert_eq!((v.address() - b.address(), v.bytes()), (32, 0));
        for (at, n, cell) in [
            (4, 5, 4),
            (31, 2, 1),
            (usize::MAX, 2, 1),
            (1, usize::MAX / 2, 4),
        ] {
            let past = std::panic::catch_unwind(|| cells(&b, at, n, cell).bytes());
            assert!(past.is_err(), "{at} {n} {cell}");
        }
    }
}
