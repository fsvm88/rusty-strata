//! What the hybrid and `gemma4` engines share (`granite`, `nemotron`, `lfm2`, `gemma4`; ADR 0065 item 7): the matrix
//! product, residual add and output head over `t` rows, the submissions of a piece with routed layers (ADR 0064 step
//! A), and the routed experts of `t` rows. Each engine records its own block and its own experts. A piece of one row is
//! one token; a prompt goes in pieces of [`ROW_CHUNK`] (S19-R192).

use std::cell::RefCell;

use strata_gguf::GgufSet;

use crate::pooled::{ExpertW, Experts, Routed};
use crate::qwen35::matvec_rows_shared;
use crate::qwen35::{ActScratch, Dev, Mat, PAD_ROWS, d, err, matvec_rows, need, pc, silu_mul_flat};
use crate::seq::{Head, submit_with};
use crate::{Bind, Buffer, HostBuffer, Pipeline, Recorder, VkError, Vulkan};

/// The most rows one piece of a prompt takes.
pub(crate) const ROW_CHUNK: usize = 64;

/// The rows every per-row scratch buffer holds: the cooperative-matrix products write whole tiles of [`PAD_ROWS`].
pub(crate) const ROW_SLOTS: usize = PAD_ROWS;

const _: () = assert!(ROW_CHUNK <= ROW_SLOTS);

/// What routing a piece of rows needs, shared by all layers: each submission is waited for before the next write.
pub(crate) struct RouteBufs {
    /// Where `record_block` copies a routed layer's expert ids.
    pub(crate) host: HostBuffer,
    /// The gather and scatter row indices of a layer's experts ([`Routed::index_bytes`]), written by the host.
    idx: RefCell<HostBuffer>,
    /// One expert's gathered rows, and its output rows before they are scattered.
    x: Buffer,
    out: Buffer,
}

impl RouteBufs {
    /// For pieces of up to `rows` rows, experts of `width` values and `k` experts a row.
    pub(crate) fn new(vk: &Vulkan, rows: usize, width: usize, k: usize) -> Result<Self, VkError> {
        let k = k.max(1);
        let b = || vk.buffer((4 * rows * width.max(1)) as u64);
        Ok(Self {
            host: vk.host_readback_mapped((4 * rows * k) as u64)?,
            idx: RefCell::new(vk.device_buffer_mapped((8 * rows * k) as u64)?),
            x: b()?,
            out: b()?,
        })
    }
}

/// One submission's experts of a routed layer.
pub(crate) struct Batch<'a> {
    /// The routed experts of every row, `k` a row, in slot order.
    pub(crate) ids: &'a [usize],
    pub(crate) routed: &'a Routed,
    pub(crate) held: &'a [(usize, &'a ExpertW)],
    /// Rows of the piece.
    pub(crate) t: usize,
    pub(crate) first: bool,
    pub(crate) last: bool,
}

/// Runs `f` over `tokens` in pieces of [`ROW_CHUNK`], telling it which is the last; returns what the last returned.
pub(crate) fn in_pieces(
    tokens: &[u32],
    mut f: impl FnMut(&[u32], bool) -> Result<Vec<f32>, VkError>,
) -> Result<Vec<f32>, VkError> {
    let mut parts = tokens.chunks(ROW_CHUNK).peekable();
    let mut last = Vec::new();
    while let Some(part) = parts.next() {
        last = f(part, parts.peek().is_none())?;
    }
    Ok(last)
}

/// The parts of an engine the shared recording reads.
pub(crate) struct RowParts<'a> {
    pub(crate) vk: &'a Vulkan,
    pub(crate) set: &'a GgufSet,
    pub(crate) experts: Option<&'a Experts>,
    pub(crate) scratch: &'a ActScratch,
    pub(crate) route: &'a RouteBufs,
    /// The hidden rows between layers.
    pub(crate) x: &'a Buffer,
    pub(crate) head: &'a Head,
    /// A buffer of zeros, and the expert outputs and weights the combine reads.
    pub(crate) zero: &'a Buffer,
    pub(crate) down_all: &'a Buffer,
    pub(crate) wts: &'a Buffer,
    /// The hidden size.
    pub(crate) width: usize,
    pub(crate) eps: f32,
    pub(crate) n_layer: usize,
    pub(crate) n_expert: usize,
    pub(crate) n_expert_used: usize,
}

pub(crate) trait RoutedRow {
    /// The architecture, as a routing error names it.
    const ARCH: &'static str;

    fn parts(&self) -> RowParts<'_>;

    /// Records layer `il` over the `t` rows in `x`, the first at `pos`: all of a layer without experts, else up to the
    /// router, whose ids are copied to `route.host`. Returns whether the layer is routed. Nothing is submitted here.
    fn record_block(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        pos: usize,
        t: usize,
    ) -> Result<bool, VkError>;

    /// Records the experts of `batch` of routed layer `il`, and with the last batch what closes the layer into `x`.
    fn record_routed(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        batch: &Batch<'_>,
    ) -> Result<(), VkError>;

    /// Records the route of `t` rows: `route` is the one-row kernel for `t == 1`, else the kernel of a row per
    /// workgroup (same bindings and push constants), then the copy of the ids into `route.host`.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, kernel, its bindings and push constants, the ids and the row count are all in scope"
    )]
    fn record_route(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        route: &Pipeline,
        binds: &[Bind<'_>],
        push: &[u8],
        ids: &Buffer,
        t: usize,
    ) -> Result<(), VkError> {
        let p = self.parts();
        d(dev.vk, rec, route, binds, push, [t as u32, 1, 1])?;
        let bytes = (4 * t * p.n_expert_used) as u64;
        dev.vk.copy_range(
            rec,
            Bind::range(ids, 0, bytes),
            Bind::range(p.route.host.buffer(), 0, bytes),
            bytes,
        );
        dev.vk.barrier(rec);
        Ok(())
    }

    /// One matrix product over `t` rows.
    fn mv(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &Mat,
        x: &Buffer,
        y: Bind<'_>,
        t: usize,
    ) -> Result<(), VkError> {
        matvec_rows(dev, self.parts().scratch, rec, m, Bind::all(x), y, t)
    }

    /// `out = a + b` over `t` rows of the hidden size.
    fn add(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        a: &Buffer,
        b: &Buffer,
        out: &Buffer,
        t: usize,
    ) -> Result<(), VkError> {
        let n = t * self.parts().width;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[Bind::all(a), Bind::all(b), Bind::all(out)],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    /// The output norm and matrix over the last of the `t` rows in `x`, into the head's logits.
    fn record_head(&self, dev: &Dev, rec: &mut Recorder, t: usize) -> Result<(), VkError> {
        let p = self.parts();
        if t == 1 {
            p.head.record_logits_of(dev, rec, p.x, p.eps)
        } else {
            let last = ((t - 1) * p.width * 4) as u64;
            p.head.record_rows(dev, rec, p.x, last, p.eps)
        }
    }

    /// `out` = for each of `t` rows, its routed experts' outputs of `width` values, each times its weight.
    fn combine(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        out: &Buffer,
        width: usize,
        t: usize,
    ) -> Result<(), VkError> {
        let p = self.parts();
        let binds = [
            Bind::all(p.zero),
            Bind::all(p.down_all),
            Bind::all(p.wts),
            Bind::all(p.zero),
            Bind::all(p.zero),
            Bind::all(out),
        ];
        let (w, k) = (width as u32, p.n_expert_used as u32);
        let groups = w.div_ceil(64).max(1);
        if t == 1 {
            let combine = need(&dev.pipes.moe_combine, "moe_combine")?;
            d(
                dev.vk,
                rec,
                combine,
                &binds,
                &pc(&[w, k, 0, 0]),
                [groups, 1, 1],
            )
        } else {
            let combine = need(&dev.pipes.moe_combine_t, "moe_combine_t")?;
            d(
                dev.vk,
                rec,
                combine,
                &binds,
                &pc(&[w, k, 0, 0, t as u32, 0, 0, 0]),
                [groups, t as u32, 1],
            )
        }
    }

    /// Records layers `from..` up to and including the next routed layer's router; after the last layer, the head if
    /// `head`. Returns the routed layer that stopped it.
    fn record_span(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        from: usize,
        pos: usize,
        t: usize,
        head: bool,
    ) -> Result<Option<usize>, VkError> {
        for il in from..self.parts().n_layer {
            if self.record_block(dev, rec, il, pos, t)? {
                return Ok(Some(il));
            }
        }
        if head {
            self.record_head(dev, rec, t)?;
        }
        Ok(None)
    }

    /// Runs every layer over the `t` rows in `x`, the first at `pos`: one submission up to the first routed layer, then
    /// one per expert batch, the last of which records on to the next routed layer (ADR 0064 step A). `upload` (the
    /// rows' embeddings and rope table, possibly empty) is copied in the first submission, before the first span reads
    /// it.
    fn run_layers(
        &self,
        dev: &Dev,
        pos: usize,
        t: usize,
        head: bool,
        upload: &[(&Buffer, u64, &[u8])],
    ) -> Result<(), VkError> {
        let p = self.parts();
        let (k, n_expert) = (p.n_expert_used, p.n_expert);
        let mut next = None;
        submit_with(p.vk, |rec| {
            p.vk.record_upload(rec, upload)?;
            next = self.record_span(dev, rec, 0, pos, t, head)?;
            Ok(())
        })?;
        while let Some(il) = next {
            let raw = p.route.host.read(0, 4 * k * t)?;
            let ids: Vec<usize> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c) as usize)
                .collect();
            for &id in &ids {
                if id >= n_expert {
                    return Err(err(format!(
                        "{} router selected expert {id} outside {n_expert} experts",
                        Self::ARCH
                    )));
                }
            }
            let experts = p
                .experts
                .ok_or_else(|| err("a routed layer has no experts"))?;
            let rows: Vec<Vec<usize>> = ids.chunks(k.max(1)).map(<[usize]>::to_vec).collect();
            // checks the ids, and counts the route
            let routed = Routed::new(&rows, k, n_expert)?;
            if t > 1 {
                // a router row that is not finite repeats expert 0, whose rows would then outgrow the scratch
                if let Some(id) = rows.iter().find_map(|r| repeated(r)) {
                    return Err(err(format!("expert {id} was not routed to once")));
                }
                p.route.idx.borrow_mut().write(0, &routed.index_bytes(k))?;
            }
            let mut first = true;
            let mut chained = None;
            experts.run_batches(p.vk, p.set, il, &routed, |held, last| {
                let batch = Batch {
                    ids: &ids,
                    routed: &routed,
                    held,
                    t,
                    first,
                    last,
                };
                let res = submit_with(p.vk, |rec| {
                    self.record_routed(dev, rec, il, &batch)?;
                    if last {
                        chained = Some(self.record_span(dev, rec, il + 1, pos, t, head)?);
                    }
                    Ok(())
                });
                first = false;
                res
            })?;
            next = chained.ok_or_else(|| err("no expert batch ran for a routed layer"))?;
        }
        Ok(())
    }
}

/// An expert `row` names twice.
fn repeated(row: &[usize]) -> Option<usize> {
    row.iter()
        .enumerate()
        .find(|&(i, id)| row[..i].contains(id))
        .map(|(_, &id)| id)
}

/// Runs `run(rec, id, expert, x, y, rows)` for every held expert of `batch`: `x` holds the `rows` rows of `width` values
/// routed to it, taken from `src`, and it writes as many to `y`. Each row's output ends in its slot of `down_all`. One
/// row needs no copies: `x` is `src` and `y` the slot.
pub(crate) fn for_experts<'a>(
    parts: &RowParts<'a>,
    dev: &Dev,
    rec: &mut Recorder,
    batch: &Batch<'_>,
    src: &'a Buffer,
    width: usize,
    mut run: impl FnMut(&mut Recorder, usize, &ExpertW, &Buffer, Bind<'_>, usize) -> Result<(), VkError>,
) -> Result<(), VkError> {
    let t = batch.t;
    for &(id, ex) in batch.held {
        if t == 1 {
            let slot = batch
                .ids
                .iter()
                .position(|&i| i == id)
                .ok_or_else(|| err(format!("expert {id} was not routed to")))?;
            let y = Bind::range(
                parts.down_all,
                (slot * width * 4) as u64,
                (width * 4) as u64,
            );
            run(rec, id, ex, src, y, 1)?;
            continue;
        }
        let (at, n) = batch.routed.span(id);
        if n == 0 {
            return Err(err(format!("expert {id} was not routed to")));
        }
        let rows = need(&dev.pipes.rows, "rows gather_scatter")?;
        let idx = parts.route.idx.borrow();
        let grid = [((n * width) as u32).div_ceil(256).max(1), 1, 1];
        let index = |from: usize| Bind::range(idx.buffer(), (from * 4) as u64, (n * 4) as u64);
        d(
            dev.vk,
            rec,
            rows,
            &[Bind::all(src), index(at), Bind::all(&parts.route.x)],
            &pc(&[width as u32, n as u32, 0, 0]),
            grid,
        )?;
        run(rec, id, ex, &parts.route.x, Bind::all(&parts.route.out), n)?;
        d(
            dev.vk,
            rec,
            rows,
            &[
                Bind::all(&parts.route.out),
                index(batch.routed.uses() + at),
                Bind::all(parts.down_all),
            ],
            &pc(&[width as u32, n as u32, 1, 0]),
            grid,
        )?;
    }
    Ok(())
}

/// Records the gated (`SwiGLU`) experts of `batch`, of width `ff`, over the normed rows in `norm`, with the products in
/// `g` and `u` and the activation in `act` (`granite`, `lfm2`).
#[allow(
    clippy::too_many_arguments,
    reason = "the engine, device, recorder, batch, the four buffers and the width are all in scope"
)]
pub(crate) fn gated_experts(
    row: &impl RoutedRow,
    dev: &Dev,
    rec: &mut Recorder,
    batch: &Batch<'_>,
    norm: &Buffer,
    [g, u, act]: [&Buffer; 3],
    ff: usize,
) -> Result<(), VkError> {
    let p = row.parts();
    for_experts(&p, dev, rec, batch, norm, p.width, |rec, _, ex, x, y, n| {
        matvec_rows_shared(
            dev,
            p.scratch,
            rec,
            &[(&ex.mats[0], g), (&ex.mats[1], u)],
            x,
            n,
        )?;
        silu_mul_flat(dev, rec, g, u, act, n * ff)?;
        row.mv(dev, rec, &ex.mats[2], act, y, n)
    })
}

/// The tests of S19-R192, one set per engine and model: `$recurrent` says whether a failed piece leaves state behind.
#[cfg(test)]
macro_rules! chunk_tests {
    ($name:ident, $engine:ident, $bytes:expr, $recurrent:literal) => {
        mod $name {
            use super::*;
            use crate::hybrid::ROW_CHUNK;
            use strata_testkit::faults;
            use strata_testkit::parity::{set_of, worst_of_row};

            /// Token-by-token logits against a piece's (S19-R106).
            const TOL: f64 = 1e-4;

            fn tokens(n: usize) -> Vec<u32> {
                (0..n as u32).map(|i| (i * 7 + 3) % 96).collect()
            }

            fn steps(dev: &mut $engine<'_>, tokens: &[u32]) -> Vec<f32> {
                let mut last = Vec::new();
                for &t in tokens {
                    last = dev.step(t).unwrap();
                }
                last
            }

            fn close(got: &[f32], want: &[f32], what: &str) {
                let e = worst_of_row(got, want);
                assert!(e < TOL, "{what}: {e:e}");
            }

            // covers S19-R106, S19-R192: tails of one and two rows (two shift real convolution history inside a
            // piece), and several pieces
            #[test]
            fn prompts_longer_than_a_piece_match_token_steps() {
                let set = set_of(&$bytes);
                let mut chunked = $engine::open(&set, 256).unwrap();
                let mut stepped = $engine::open(&set, 256).unwrap();
                assert_eq!(chunked.chunk_rows(), ROW_CHUNK);
                for n in [2, ROW_CHUNK, ROW_CHUNK + 1, ROW_CHUNK + 2, 150] {
                    chunked.reset().unwrap();
                    stepped.reset().unwrap();
                    let prompt = tokens(n);
                    let got = chunked.prefill(&prompt).unwrap();
                    close(&got, &steps(&mut stepped, &prompt), "prefill");
                    assert_eq!(chunked.positions(), n);
                    close(
                        &chunked.step(5).unwrap(),
                        &stepped.step(5).unwrap(),
                        "the step after",
                    );
                }
            }

            // covers S19-R192: state carries from steps to pieces and back
            #[test]
            fn steps_and_pieces_mix() {
                let set = set_of(&$bytes);
                let mut chunked = $engine::open(&set, 256).unwrap();
                let mut stepped = $engine::open(&set, 256).unwrap();
                let all = tokens(130);
                for (from, to, step) in [
                    (0, 3, true),
                    (3, 73, false),
                    (73, 74, true),
                    (74, 75, false),
                    (75, 84, false),
                    (84, 86, true),
                    (86, 130, false),
                ] {
                    let part = &all[from..to];
                    let got = if step {
                        steps(&mut chunked, part)
                    } else {
                        chunked.prefill(part).unwrap()
                    };
                    close(
                        &got,
                        &steps(&mut stepped, part),
                        &format!("tokens {from}..{to}"),
                    );
                }
            }

            // covers S19-R192, S19-R104
            #[test]
            fn a_slot_saved_after_pieces_restores() {
                let set = set_of(&$bytes);
                let mut chunked = $engine::open(&set, 256).unwrap();
                let prompt = tokens(100);
                let got = chunked.prefill(&prompt).unwrap();
                let slot = chunked.slot_bytes(&prompt, &got).unwrap();
                let mut restored = $engine::open(&set, 256).unwrap();
                restored.load_slot(&slot).unwrap();
                assert_eq!(restored.slot_bytes(&prompt, &got).unwrap(), slot);
                let mut stepped = $engine::open(&set, 256).unwrap();
                steps(&mut stepped, &prompt);
                let want = stepped.step(5).unwrap();
                close(&restored.step(5).unwrap(), &want, "after the restore");
            }

            // covers S19-R173, S19-R192
            #[test]
            fn a_pool_too_small_for_the_experts_changes_no_bit() {
                let set = set_of(&$bytes);
                let prompt = tokens(ROW_CHUNK + 20);
                let mut full = $engine::open(&set, 256).unwrap();
                let want = full.prefill(&prompt).unwrap();
                let want_next = full.step(5).unwrap();
                let mut one = $engine::open_pooled(&set, 256, 0).unwrap();
                assert_eq!(one.prefill(&prompt).unwrap(), want);
                assert_eq!(one.step(5).unwrap(), want_next);
            }

            // covers S19-R192: one wait per routed layer for a piece, as for a token
            #[test]
            fn a_piece_waits_as_a_token_does() {
                let set = set_of(&$bytes);
                let mut dev = $engine::open(&set, 256).unwrap();
                dev.step(7).unwrap();
                let before = faults::waits();
                dev.step(19).unwrap();
                let step = faults::waits() - before;
                let before = faults::waits();
                dev.prefill(&tokens(ROW_CHUNK + 2)).unwrap();
                assert_eq!(faults::waits() - before, 2 * step);
            }

            // covers S19-R192: the position stays; state without a recurrence also survives for a retry
            #[test]
            fn a_failed_piece_keeps_the_position() {
                let set = set_of(&$bytes);
                let mut clean = $engine::open(&set, 256).unwrap();
                let prompt = tokens(ROW_CHUNK);
                clean.step(7).unwrap();
                let want = clean.prefill(&prompt).unwrap();
                let mut dev = $engine::open(&set, 256).unwrap();
                dev.step(7).unwrap();
                let guard = faults::lock();
                // the second submission of the piece: some layers have run
                faults::arm(faults::Fault::Record, 1, 1);
                let failed = dev.prefill(&prompt);
                let fired = faults::disarm();
                drop(guard);
                assert!(failed.is_err());
                assert_eq!(fired, 1);
                assert_eq!(dev.positions(), 1);
                if $recurrent {
                    dev.reset().unwrap();
                    dev.step(7).unwrap();
                }
                assert_eq!(dev.prefill(&prompt).unwrap(), want);
            }
        }
    };
}
#[cfg(test)]
pub(crate) use chunk_tests;
