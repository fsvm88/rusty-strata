//! What the engines that decode one row at a time share (`granite`, `nemotron`, `lfm2`, `gemma4`; ADR 0065 item 7): the
//! matrix product, residual add and output head of one row, and the submissions of a token with routed layers
//! (ADR 0064 step A). Each engine records its own block and its own experts.

use strata_gguf::GgufSet;

use crate::pooled::{ExpertW, Experts, Routed};
use crate::qwen35::matvec_rows_shared;
use crate::qwen35::{ActScratch, Dev, Mat, d, err, matvec_rows, need, pc, silu_mul_flat};
use crate::seq::{Head, submit_with};
use crate::{Bind, Buffer, HostBuffer, Recorder, VkError, Vulkan};

/// The parts of an engine the shared recording reads.
pub(crate) struct RowParts<'a> {
    pub(crate) vk: &'a Vulkan,
    pub(crate) set: &'a GgufSet,
    pub(crate) experts: Option<&'a Experts>,
    pub(crate) scratch: &'a ActScratch,
    /// Where `record_block` copies a routed layer's expert ids.
    pub(crate) route_host: &'a HostBuffer,
    /// The hidden row between layers.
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

    /// Records layer `il` at `pos` over the row in `x`: all of a layer without experts, else up to the router, whose ids
    /// are copied to `route_host`. Returns whether the layer is routed. Nothing is submitted here.
    fn record_block(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        pos: usize,
    ) -> Result<bool, VkError>;

    /// Records the experts `held` of routed layer `il`, and with the last batch what closes the layer into `x`.
    /// `ids` are the routed experts in slot order; `first` marks the layer's first batch.
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, layer, routes, batch and both batch flags are all in scope"
    )]
    fn record_routed(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        ids: &[usize],
        held: &[(usize, &ExpertW)],
        first: bool,
        last: bool,
    ) -> Result<(), VkError>;

    /// One matrix product over one row.
    fn mv(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &Mat,
        x: &Buffer,
        y: Bind<'_>,
    ) -> Result<(), VkError> {
        matvec_rows(dev, self.parts().scratch, rec, m, Bind::all(x), y, 1)
    }

    /// `out = a + b` over one row of the hidden size.
    fn add(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        a: &Buffer,
        b: &Buffer,
        out: &Buffer,
    ) -> Result<(), VkError> {
        let e = self.parts().width;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[Bind::all(a), Bind::all(b), Bind::all(out)],
            &pc(&[e as u32]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    /// The output norm and matrix over `x`, into the head's logits.
    fn record_head(&self, dev: &Dev, rec: &mut Recorder) -> Result<(), VkError> {
        let p = self.parts();
        p.head.record_logits_of(dev, rec, p.x, p.eps)
    }

    /// `out` = the routed experts' outputs of `width` values, each times its weight.
    fn combine(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        out: &Buffer,
        width: usize,
    ) -> Result<(), VkError> {
        let p = self.parts();
        let combine = need(&dev.pipes.moe_combine, "moe_combine")?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(p.zero),
                Bind::all(p.down_all),
                Bind::all(p.wts),
                Bind::all(p.zero),
                Bind::all(p.zero),
                Bind::all(out),
            ],
            &pc(&[width as u32, p.n_expert_used as u32, 0, 0]),
            [(width as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    /// Records layers `from..` up to and including the next routed layer's router; after the last layer, the head if
    /// `head`. Returns the routed layer that stopped it.
    fn record_span(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        from: usize,
        pos: usize,
        head: bool,
    ) -> Result<Option<usize>, VkError> {
        for il in from..self.parts().n_layer {
            if self.record_block(dev, rec, il, pos)? {
                return Ok(Some(il));
            }
        }
        if head {
            self.record_head(dev, rec)?;
        }
        Ok(None)
    }

    /// Runs every layer over the row in `x` at `pos`: one submission up to the first routed layer, then one per expert
    /// batch, the last of which records on to the next routed layer (ADR 0064 step A). `upload` (the token's embedding
    /// and rope table, possibly empty) is copied in the first submission, before the first span reads it.
    fn run_layers(
        &self,
        dev: &Dev,
        pos: usize,
        head: bool,
        upload: &[(&Buffer, u64, &[u8])],
    ) -> Result<(), VkError> {
        let p = self.parts();
        let (k, n_expert) = (p.n_expert_used, p.n_expert);
        let mut next = None;
        submit_with(p.vk, |rec| {
            p.vk.record_upload(rec, upload)?;
            next = self.record_span(dev, rec, 0, pos, head)?;
            Ok(())
        })?;
        while let Some(il) = next {
            let raw = p.route_host.read(0, 4 * k)?;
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
            // checks the ids, and counts the route
            let routed = Routed::new(std::slice::from_ref(&ids), k, n_expert)?;
            let mut first = true;
            let mut chained = None;
            experts.run_batches(p.vk, p.set, il, &routed, |held, last| {
                let res = submit_with(p.vk, |rec| {
                    self.record_routed(dev, rec, il, &ids, held, first, last)?;
                    if last {
                        chained = Some(self.record_span(dev, rec, il + 1, pos, head)?);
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

/// The buffers of a gated (`SwiGLU`) expert: its normed input, the two products, their result and the outputs by slot.
pub(crate) struct GatedBufs<'a> {
    pub(crate) norm: &'a Buffer,
    pub(crate) g: &'a Buffer,
    pub(crate) u: &'a Buffer,
    pub(crate) act: &'a Buffer,
    pub(crate) down_all: &'a Buffer,
}

/// Records the gated experts `held` of width `ff`, each writing its slot of `down_all` (`granite`, `lfm2`).
pub(crate) fn gated_experts(
    row: &impl RoutedRow,
    dev: &Dev,
    rec: &mut Recorder,
    ids: &[usize],
    held: &[(usize, &ExpertW)],
    b: &GatedBufs<'_>,
    ff: usize,
) -> Result<(), VkError> {
    let e = row.parts().width;
    for &(id, ex) in held {
        let slot = ids
            .iter()
            .position(|&i| i == id)
            .ok_or_else(|| err(format!("expert {id} was not routed to")))?;
        let gate_up = [(&ex.mats[0], b.g), (&ex.mats[1], b.u)];
        matvec_rows_shared(dev, row.parts().scratch, rec, &gate_up, b.norm, 1)?;
        silu_mul_flat(dev, rec, b.g, b.u, b.act, ff)?;
        row.mv(
            dev,
            rec,
            &ex.mats[2],
            b.act,
            Bind::range(b.down_all, (slot * e * 4) as u64, (e * 4) as u64),
        )?;
    }
    Ok(())
}
