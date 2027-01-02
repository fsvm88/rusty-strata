//! Whole blocks and the output head (spec S27-R032..R039): stream read, GDP or attention mixer, stream write, dense or routed
//! FFN, and `output_norm`, output product and top-K. Streams are the CPU engine's `[token][stream][n_embd]`. Without routed blocks a
//! run is one submission; a routed block ends a submission, because the host selects and computes its experts.

use std::sync::Arc;

use strata_engine::deltanet::LinearState;
use strata_engine::nemochonk::{FfnParts, HcParts, NemoChonk, RELU_CLAMP};
use strata_engine::offload::{BATCH_MAX, Counters, OffloadStats, StoreState, Stored};
use strata_gguf::GgmlType;

use super::{
    Dims, GdpScratch, GdpWeights, Mat, Pipes, Quantised, bytes, check_dims, code, filled, floats,
    matrix, push, record_mixer, word,
};
use crate::experts::Store;
use crate::topk::{Top, TopK};
use crate::{Bind, Buffer, Pipeline, Recorder, VkError, Vulkan};
use attn::{Attn, AttnDims, AttnPipes, AttnScratch, AttnShared};

mod attn;

pub use attn::{AttnState, attend_probe, layer_norm_probe, score_probe, select_probe};

/// The cells [`BlockGraph::new`] makes the attention caches for.
const CELLS: usize = 4096;

/// The most streams `stream_write` holds.
const STREAMS_MAX: usize = 8;
/// The widest row `stream_read` holds in shared memory.
const E_MAX: usize = 4064;
/// Values of one block of `expert_act_q8`.
const ACT_BLOCK: usize = 32;

/// The kernels around the mixer.
struct StreamPipes {
    read: Pipeline,
    write: Pipeline,
    act: Pipeline,
    matvec_f32: Pipeline,
}

impl StreamPipes {
    fn new(vk: &Vulkan) -> Result<Self, VkError> {
        Ok(Self {
            read: vk.pipeline(code("stream_read")?, 4, 24, None)?,
            write: vk.pipeline(code("stream_write")?, 4, 12, None)?,
            act: vk.pipeline(code("expert_act_q8")?, 3, 12, None)?,
            matvec_f32: vk.pipeline(code("matvec_f32_exact")?, 3, 8, None)?,
        })
    }

    /// `n` tokens of `k` rows of `e` values in `x`, summed with `w` and normed with `norm` into `out`.
    #[allow(clippy::too_many_arguments)]
    fn read(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        (x, w, norm, out): (&Buffer, &Buffer, &Buffer, &Buffer),
        (e, k, n): (usize, usize, usize),
        (first_assigns, own_weights): (bool, bool),
        eps: f32,
    ) -> Result<(), VkError> {
        vk.dispatch(
            rec,
            &self.read,
            &[Bind::all(x), Bind::all(w), Bind::all(norm), Bind::all(out)],
            &push(&[
                word(e)?,
                word(k)?,
                u32::from(first_assigns),
                u32::from(own_weights),
                eps.to_bits(),
                0,
            ]),
            [1, word(n)?, 1],
        )
    }

    /// The write of `update` (plus `second`, when given) into `n` tokens' streams. `weights` are mix then write.
    fn write(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        (streams, weights, update, second): (&Buffer, &Buffer, &Buffer, Option<&Buffer>),
        (e, ns, n): (usize, usize, usize),
    ) -> Result<(), VkError> {
        vk.dispatch(
            rec,
            &self.write,
            &[
                Bind::all(streams),
                Bind::all(weights),
                Bind::all(update),
                Bind::all(second.unwrap_or(update)),
            ],
            &push(&[word(e)?, word(ns)?, u32::from(second.is_some())]),
            [word(e.div_ceil(64))?, word(n)?, 1],
        )
    }
}

/// One stream read and write on the card.
struct Hc {
    read: Buffer,
    /// The mix `[out][in]`, then the write weights.
    write: Buffer,
    norm: Buffer,
}

impl Hc {
    fn new(vk: &Vulkan, p: &HcParts<'_>, ns: usize, e: usize) -> Result<Self, VkError> {
        if p.read.len() != ns || p.write.len() != ns || p.mix.len() != ns * ns || p.norm.len() != e
        {
            return Err(VkError::new("stream vectors of another shape".into()));
        }
        let write: Vec<f32> = p.mix.iter().chain(p.write).copied().collect();
        Ok(Self {
            read: filled(vk, p.read)?,
            write: filled(vk, &write)?,
            norm: filled(vk, p.norm)?,
        })
    }
}

/// A dense FFN's weights.
struct Dense {
    hc: Hc,
    up: Mat,
    down: Mat,
}

/// A matrix of the router or a latent projection, in either type the CPU engine takes the product of.
enum Product {
    Q8(Mat),
    F32(Mat),
}

impl Product {
    fn new(
        vk: &Vulkan,
        m: Stored<'_>,
        rows: usize,
        cols: usize,
        name: &str,
    ) -> Result<Self, VkError> {
        if m.ty == GgmlType::Q8_0 {
            return Ok(Self::Q8(matrix(vk, m, rows, cols, name)?));
        }
        if m.ty != GgmlType::F32
            || m.rows != rows
            || m.cols != cols
            || m.data.len() != rows * cols * 4
        {
            return Err(VkError::new(format!(
                "{name}: a {} x {} {} matrix where a {rows} x {cols} Q8_0 or F32 one is needed",
                m.rows,
                m.cols,
                m.ty.name()
            )));
        }
        let w = vk.buffer(m.data.len() as u64)?;
        vk.upload(&w, m.data)?;
        Ok(Self::F32(Mat { w, rows, cols }))
    }
}

/// A routed FFN's weights; the experts stay with the host.
struct Moe {
    /// The block's number in the model, as the host knows it.
    il: usize,
    read: Buffer,
    norm: Buffer,
    router: Product,
    latent_down: Product,
    latent_up: Product,
    routed_norm: Buffer,
    shared: Dense,
}

enum Ffn {
    None,
    Dense(Box<Dense>),
    Moe(Box<Moe>),
}

enum Mixer {
    Gdp(Box<GdpWeights>),
    Attn(Box<Attn>),
}

struct Block {
    hc: Hc,
    mixer: Mixer,
    ffn: Ffn,
}

/// The routed FFNs' buffers.
struct MoeScratch {
    /// The shortcut read, `[token][n_embd]`.
    read: Buffer,
    /// `[token][n_expert]`.
    logits: Buffer,
    /// `[token][latent]`.
    latent: Buffer,
    /// The host's expert outputs `[token][slot][latent]`.
    rows: Buffer,
    /// `[token][slot]`.
    weights: Buffer,
    /// Their normed weighted sum `[token][latent]`, and it quantised.
    normed: Buffer,
    normed_x: Quantised,
    /// The projection back, `[token][n_embd]`.
    up: Buffer,
    n_expert: usize,
    used: usize,
    width: usize,
}

/// The host's half of a routed block: from the block's number, the router logits (`[token][n_expert]`) and the latent vectors
/// (`[token][latent]`), the chosen experts' outputs (`[token][slot][latent]`) and weights (`[token][slot]`).
pub type Experts<'a> = dyn FnMut(usize, &[f32], &[f32]) -> Option<(Vec<f32>, Vec<f32>)> + 'a;

struct Head {
    read: Buffer,
    norm: Buffer,
    output: Mat,
    /// `[token][n_vocab]`.
    logits: Buffer,
    /// The last token's row, where the top-K kernel reads it.
    last: Buffer,
    /// The last token's streams, for [`HeadRows::Last`].
    input: Buffer,
    topk: TopK,
}

/// Which tokens of a run the head computes logits for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeadRows {
    /// Every token.
    #[default]
    All,
    /// The last one.
    Last,
    /// None: the blocks only.
    None,
}

/// The dense FFNs' buffers, sized for the widest one.
struct DenseScratch {
    hidden: Buffer,
    hidden_x: Quantised,
}

/// The expert store on the graph's device and what it counted (S27-R036).
struct GraphStore {
    store: Store,
    counters: Counters,
}

impl Drop for GraphStore {
    fn drop(&mut self) {
        self.store.release(&self.counters);
    }
}

/// Some blocks of a `nemochonk` model and its head on the device. Field order: every buffer goes before the device.
pub struct BlockGraph {
    experts: Option<GraphStore>,
    attn: Option<AttnShared>,
    pipes: Pipes,
    streams_pipes: StreamPipes,
    blocks: Vec<Block>,
    head: Option<Head>,
    s: GdpScratch,
    dense: Option<DenseScratch>,
    moe: Option<MoeScratch>,
    /// `[token][stream][n_embd]`.
    streams: Buffer,
    /// A read's output, `[token][n_embd]`.
    cur: Buffer,
    /// A dense FFN's output, `[token][n_embd]`.
    ffn_out: Buffer,
    dims: Dims,
    ns: usize,
    /// Tokens of the streams on the card.
    n: usize,
    /// Candidates the head selects in the submission (0: none).
    top: usize,
    head_rows: HeadRows,
    /// The rewind copy of each GDP block's state and history, once [`Self::enable_rewind`] made it.
    copies: Option<Vec<Option<(Buffer, Buffer)>>>,
    vk: Arc<Vulkan>,
}

impl BlockGraph {
    /// The blocks `blocks` of `model`, run in that order, and its output head when `head` is set, on `vk` with zero state.
    ///
    /// # Errors
    /// [`VkError`] for what the graph does not take (S27-R034) or a device failure.
    pub fn new(
        vk: Vulkan,
        model: &NemoChonk<'_>,
        blocks: &[usize],
        head: bool,
    ) -> Result<Self, VkError> {
        Self::new_with_cells(vk, model, blocks, head, CELLS)
    }

    /// [`Self::new`] with attention caches of `cells` cells (S27-R037).
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_with_cells(
        vk: Vulkan,
        model: &NemoChonk<'_>,
        blocks: &[usize],
        head: bool,
        cells: usize,
    ) -> Result<Self, VkError> {
        let dims = Dims::of(&model.hp);
        check_dims(&vk, &dims)?;
        let (e, ns) = (dims.e, model.hp.n_stream);
        if ns == 0 || ns > STREAMS_MAX || e > E_MAX {
            return Err(VkError::new(format!(
                "{ns} streams or width {e}: at most {STREAMS_MAX} and {E_MAX}"
            )));
        }
        let mut held = Vec::with_capacity(blocks.len());
        let mut hidden = 0;
        let mut routed = false;
        let mut attn_dims = None;
        for &il in blocks {
            let Some(parts) = model.block_parts(il) else {
                return Err(VkError::new(format!("there is no block {il}")));
            };
            let dense = |vk: &Vulkan,
                         hidden: &mut usize,
                         hc: &HcParts<'_>,
                         up: Stored<'_>,
                         down: Stored<'_>| {
                let width = up.rows;
                if !width.is_multiple_of(ACT_BLOCK) {
                    return Err(VkError::new(format!(
                        "block {il}: an FFN width of {width} is not a multiple of {ACT_BLOCK}"
                    )));
                }
                *hidden = (*hidden).max(width);
                Ok(Dense {
                    hc: Hc::new(vk, hc, ns, e)?,
                    up: matrix(vk, up, width, e, "ffn up")?,
                    down: matrix(vk, down, e, width, "ffn down")?,
                })
            };
            let ffn = match &parts.ffn {
                FfnParts::None => Ffn::None,
                FfnParts::Dense { hc, up, down } => {
                    Ffn::Dense(Box::new(dense(&vk, &mut hidden, hc, *up, *down)?))
                }
                FfnParts::Moe {
                    hc,
                    read,
                    norm,
                    router,
                    latent_down,
                    latent_up,
                    routed_norm,
                    up,
                    down,
                } => {
                    let (nx, width) = (model.hp.n_expert, model.hp.moe_latent);
                    if width == 0 || width > E_MAX {
                        return Err(VkError::new(format!(
                            "block {il}: a latent width of {width}, at most {E_MAX}"
                        )));
                    }
                    if read.len() != ns || norm.len() != e || routed_norm.len() != width {
                        return Err(VkError::new("routed vectors of another shape".into()));
                    }
                    routed = true;
                    Ffn::Moe(Box::new(Moe {
                        il,
                        read: filled(&vk, read)?,
                        norm: filled(&vk, norm)?,
                        router: Product::new(&vk, *router, nx, e, "router")?,
                        latent_down: Product::new(&vk, *latent_down, width, e, "latent down")?,
                        latent_up: Product::new(&vk, *latent_up, e, width, "latent up")?,
                        routed_norm: filled(&vk, routed_norm)?,
                        shared: dense(&vk, &mut hidden, hc, *up, *down)?,
                    }))
                }
            };
            let folded = || VkError::new(format!("block {il}: a folded mixer is not in the graph"));
            let mixer = if parts.gdp {
                let gdp = model.gdp_block(il).ok_or_else(folded)?;
                Mixer::Gdp(Box::new(GdpWeights::new(&vk, &gdp, &dims)?))
            } else {
                let a = model.attn_parts(il).ok_or_else(folded)?;
                let d = AttnDims::of(model, cells)?;
                attn_dims = Some(d);
                Mixer::Attn(Box::new(Attn::new(&vk, &a, &d, e)?))
            };
            held.push(Block {
                hc: Hc::new(&vk, &parts.hc, ns, e)?,
                mixer,
                ffn,
            });
        }
        let floats_of = |n: usize| vk.buffer((n * 4) as u64);
        let head = if head {
            let parts = model
                .head_parts()
                .ok_or_else(|| VkError::new("a folded output matrix".into()))?;
            let vocab = model.hp.n_vocab;
            if parts.read.len() != ns || parts.norm.len() != e {
                return Err(VkError::new("head vectors of another shape".into()));
            }
            Some(Head {
                read: filled(&vk, parts.read)?,
                norm: filled(&vk, parts.norm)?,
                output: matrix(&vk, parts.output, vocab, e, "output")?,
                logits: floats_of(BATCH_MAX * vocab)?,
                last: floats_of(vocab)?,
                input: floats_of(ns * e)?,
                topk: TopK::new(&vk, vocab)?,
            })
        } else {
            None
        };
        let dense = if hidden > 0 {
            Some(DenseScratch {
                hidden: floats_of(BATCH_MAX * hidden)?,
                hidden_x: Quantised::new(&vk, BATCH_MAX * hidden)?,
            })
        } else {
            None
        };
        let moe = if routed {
            let (nx, used) = (model.hp.n_expert, model.hp.n_expert_used);
            let width = model.hp.moe_latent;
            Some(MoeScratch {
                read: floats_of(BATCH_MAX * e)?,
                logits: floats_of(BATCH_MAX * nx)?,
                latent: floats_of(BATCH_MAX * width)?,
                rows: floats_of(BATCH_MAX * used * width)?,
                weights: floats_of(BATCH_MAX * used)?,
                normed: floats_of(BATCH_MAX * width)?,
                // only a Q8_0 projection back reads it, and its width is a multiple of 32
                normed_x: Quantised::new(&vk, (BATCH_MAX * width).next_multiple_of(32))?,
                up: floats_of(BATCH_MAX * e)?,
                n_expert: nx,
                used,
                width,
            })
        } else {
            None
        };
        let attn = match attn_dims {
            Some(d) => Some(AttnShared {
                pipes: AttnPipes::new(&vk)?,
                s: AttnScratch::new(&vk, &d, e)?,
                dims: d,
            }),
            None => None,
        };
        #[allow(
            clippy::arc_with_non_send_sync,
            reason = "shared with the expert store of this graph only"
        )]
        Ok(Self {
            experts: None,
            attn,
            streams: floats_of(BATCH_MAX * ns * e)?,
            cur: floats_of(BATCH_MAX * e)?,
            ffn_out: floats_of(BATCH_MAX * e)?,
            s: GdpScratch::new(&vk, &dims)?,
            pipes: Pipes::new(&vk)?,
            streams_pipes: StreamPipes::new(&vk)?,
            blocks: held,
            head,
            dense,
            moe,
            dims,
            ns,
            n: 0,
            top: 0,
            head_rows: HeadRows::All,
            copies: None,
            vk: Arc::new(vk),
        })
    }

    /// Gives the graph an expert store of `budget` bytes at most on its device, holding `most` experts at most and leaving
    /// `reserve` bytes of the card free (S27-R036). Its slots are taken at the first launch.
    ///
    /// # Errors
    /// [`VkError`] when there is one already or on a device failure.
    pub fn add_expert_store(
        &mut self,
        budget: u64,
        reserve: u64,
        most: u64,
    ) -> Result<(), VkError> {
        if self.experts.is_some() {
            return Err(VkError::new("the graph has its expert store".into()));
        }
        let mut store = Store::on(Arc::clone(&self.vk), budget, reserve)?;
        store.most = most;
        let counters = Counters::default();
        counters.set_store(StoreState::On);
        self.experts = Some(GraphStore { store, counters });
        Ok(())
    }

    /// The store's size was not asked for: an allocation that finds no memory is tried again (S27-R025).
    pub fn set_expert_store_auto(&self) {
        if let Some(x) = &self.experts {
            x.counters.set_store_auto();
        }
    }

    /// What the expert store counted; `None` without one.
    #[must_use]
    pub fn expert_stats(&self) -> Option<OffloadStats> {
        self.experts.as_ref().map(|x| x.counters.stats())
    }

    /// [`Self::run_with`] with the graph's own expert store (S27-R036): `model`, the one the graph was made of, routes, and
    /// computes what the store does not hold.
    ///
    /// # Errors
    /// As [`Self::run_with`], and [`VkError`] without a store.
    pub fn run_stored(&mut self, model: &NemoChonk<'_>) -> Result<(), VkError> {
        let Some(mut held) = self.experts.take() else {
            return Err(VkError::new("the graph has no expert store".into()));
        };
        let done = self.run_with(&mut |il, logits, latent| {
            let GraphStore { store, counters } = &mut held;
            model.moe_device_reference(il, logits, latent, &mut |job, rest| {
                let runs = store.run(job, rest, counters);
                counters.experts(job.ids.len(), runs.as_ref());
                runs
            })
        });
        self.experts = Some(held);
        done
    }

    /// The streams of `n` tokens (`1 <= n <= 32`), `[token][stream][n_embd]`.
    ///
    /// # Errors
    /// [`VkError`] for another length or a device failure.
    pub fn set_streams(&mut self, streams: &[f32]) -> Result<(), VkError> {
        let each = self.ns * self.dims.e;
        let n = streams.len() / each;
        if n == 0 || n > BATCH_MAX || n * each != streams.len() {
            return Err(VkError::new(format!(
                "{} values are not 1 to {BATCH_MAX} tokens of {each}",
                streams.len()
            )));
        }
        self.vk.upload(&self.streams, &bytes(streams))?;
        self.n = n;
        Ok(())
    }

    /// The streams on the card.
    ///
    /// # Errors
    /// [`VkError`] without streams or on a device failure.
    pub fn streams(&self) -> Result<Vec<f32>, VkError> {
        self.rows(&self.streams, self.ns * self.dims.e)
    }

    fn rows(&self, b: &Buffer, each: usize) -> Result<Vec<f32>, VkError> {
        if self.n == 0 {
            return Err(VkError::new("no tokens".into()));
        }
        Ok(floats(&self.vk.download(b, (self.n * each * 4) as u64)?))
    }

    /// The state of the `i`-th block of the graph (S27-R030).
    ///
    /// # Errors
    /// [`VkError`] for no such block or a device failure.
    pub fn state(&self, i: usize) -> Result<LinearState, VkError> {
        self.gdp(i)?.state(&self.vk, &self.dims)
    }

    /// Puts a state into the `i`-th block of the graph.
    ///
    /// # Errors
    /// [`VkError`] for no such block, a state of another shape or a device failure.
    pub fn set_state(&mut self, i: usize, st: &LinearState) -> Result<(), VkError> {
        self.gdp(i)?.set_state(&self.vk, &self.dims, st)
    }

    fn gdp(&self, i: usize) -> Result<&GdpWeights, VkError> {
        match &self.block(i)?.mixer {
            Mixer::Gdp(w) => Ok(w),
            Mixer::Attn(_) => Err(VkError::new(format!(
                "block {i} of the graph has no recurrent state"
            ))),
        }
    }

    fn block(&self, i: usize) -> Result<&Block, VkError> {
        self.blocks
            .get(i)
            .ok_or_else(|| VkError::new(format!("the graph has no block {i}")))
    }

    /// Makes the buffers of [`Self::mark`]: a second state and history for every GDP block.
    ///
    /// # Errors
    /// [`VkError`] when the card has no room.
    pub fn enable_rewind(&mut self) -> Result<(), VkError> {
        let mut copies = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            copies.push(match &b.mixer {
                Mixer::Gdp(w) => Some((
                    self.vk.buffer(w.state_bytes(&self.dims))?,
                    self.vk.buffer(w.history_bytes(&self.dims))?,
                )),
                Mixer::Attn(_) => None,
            });
        }
        self.copies = Some(copies);
        Ok(())
    }

    /// Copies the GDP states and histories to the second buffers (`back`: from them), in one submission (S27-R043).
    ///
    /// # Errors
    /// [`VkError`] without [`Self::enable_rewind`] or on a device failure.
    fn copy_states(&self, back: bool) -> Result<(), VkError> {
        let Some(copies) = &self.copies else {
            return Err(VkError::new("no rewind buffers".into()));
        };
        let mut rec = self.vk.record()?;
        let mut any = false;
        for (b, copy) in self.blocks.iter().zip(copies) {
            let (Mixer::Gdp(w), Some((state, history))) = (&b.mixer, copy) else {
                continue;
            };
            for (live, held, size) in [
                (&w.state, state, w.state_bytes(&self.dims)),
                (&w.hist, history, w.history_bytes(&self.dims)),
            ] {
                let (from, to) = if back { (held, live) } else { (live, held) };
                self.vk
                    .copy_range(&mut rec, Bind::all(from), Bind::all(to), size);
                any = true;
            }
        }
        let done = if any {
            self.vk.barrier(&mut rec);
            self.vk.finish(&rec).and_then(|()| self.vk.submit(&rec))
        } else {
            Ok(())
        };
        self.vk.free_recorder(rec);
        done
    }

    /// Notes the GDP states as they are, for [`Self::rollback`].
    ///
    /// # Errors
    /// [`VkError`] without [`Self::enable_rewind`] or on a device failure.
    pub fn mark(&self) -> Result<(), VkError> {
        self.copy_states(false)
    }

    /// Puts the GDP states of the last [`Self::mark`] back and truncates the caches to `cells` cells, those held then.
    ///
    /// # Errors
    /// As [`Self::mark`]; after one the state is not to be trusted.
    pub fn rollback(&mut self, cells: usize) -> Result<(), VkError> {
        self.copy_states(true)?;
        for b in &mut self.blocks {
            if let Mixer::Attn(a) = &mut b.mixer {
                a.len = a.len.min(cells);
            }
        }
        Ok(())
    }

    /// Zero states and empty caches.
    ///
    /// # Errors
    /// [`VkError`] on a device failure.
    pub fn reset(&mut self) -> Result<(), VkError> {
        let d = self.dims;
        for b in &mut self.blocks {
            match &mut b.mixer {
                Mixer::Gdp(w) => w.set_state(
                    &self.vk,
                    &d,
                    &LinearState {
                        conv: vec![0.0; (d.kernel - 1) * d.conv_dim()],
                        s: vec![0.0; d.h * d.dv * d.dk],
                    },
                )?,
                Mixer::Attn(a) => a.len = 0,
            }
        }
        self.n = 0;
        Ok(())
    }

    /// The device the graph is on.
    #[must_use]
    pub fn vulkan(&self) -> &Vulkan {
        &self.vk
    }

    /// The store's bytes on the card now (0: not allocated) and of the experts in it.
    #[must_use]
    pub fn store_bytes(&self) -> (u64, u64) {
        let Some(x) = &self.experts else {
            return (0, 0);
        };
        x.store.size().map_or((0, 0), |s| {
            (
                s.bytes(),
                x.counters.stats().experts_resident * s.per_expert,
            )
        })
    }

    /// Gives the store's memory back; the CPU computes the experts until [`Self::allow_store`]. Returns the bytes freed.
    pub fn drop_store(&mut self) -> u64 {
        let Some(x) = &mut self.experts else {
            return 0;
        };
        let held = x.store.size().map_or(0, |s| s.bytes());
        x.counters.set_store(StoreState::Dropped);
        x.store.release(&x.counters);
        held
    }

    /// Lets a dropped store be allocated again, of at most `budget` bytes, at the next routed block.
    pub fn allow_store(&mut self, budget: u64) {
        if let Some(x) = &mut self.experts
            && x.counters.turn_store(StoreState::Dropped, StoreState::On)
        {
            x.store.set_budget(budget);
        }
    }

    /// The logits of the last run's tokens, `[token][n_vocab]`.
    ///
    /// # Errors
    /// [`VkError`] without a head or on a device failure.
    pub fn logits(&self) -> Result<Vec<f32>, VkError> {
        let head = self
            .head
            .as_ref()
            .ok_or_else(|| VkError::new("no head".into()))?;
        let n = match self.head_rows {
            HeadRows::All => self.n,
            HeadRows::Last => self.n.min(1),
            HeadRows::None => 0,
        };
        if n == 0 {
            return Err(VkError::new("no logits of the last run".into()));
        }
        Ok(floats(&self.vk.download(
            &head.logits,
            (n * head.output.rows * 4) as u64,
        )?))
    }

    /// Which tokens of the following runs the head computes (every one, unless set).
    pub fn set_head_rows(&mut self, rows: HeadRows) {
        self.head_rows = rows;
    }

    /// Asks every following run to select the `k` largest logits of its last token (0: none).
    ///
    /// # Errors
    /// [`VkError`] without a head or for a `k` above [`TopK::MAX_K`].
    pub fn select(&mut self, k: usize) -> Result<(), VkError> {
        if self.head.is_none() || k > TopK::MAX_K {
            return Err(VkError::new(format!("top-{k} is not available")));
        }
        self.top = k;
        Ok(())
    }

    /// The candidates of the last run, after [`Self::select`].
    ///
    /// # Errors
    /// [`VkError`] without a selection or on a device failure.
    pub fn candidates(&self) -> Result<Top, VkError> {
        let (Some(head), true) = (&self.head, self.top > 0 && self.n > 0) else {
            return Err(VkError::new("nothing was selected".into()));
        };
        let size = TopK::out_bytes(head.output.rows, self.top);
        let words: Vec<u32> = floats(&self.vk.download(head.topk.output(), size)?)
            .into_iter()
            .map(f32::to_bits)
            .collect();
        Ok(TopK::merge(&words, self.top))
    }

    /// [`Self::run_with`] for a graph without routed blocks: one submission.
    ///
    /// # Errors
    /// As [`Self::run_with`].
    pub fn run(&mut self) -> Result<(), VkError> {
        self.run_with(&mut |_, _, _| None)
    }

    /// The blocks, then the head, on the streams of [`Self::set_streams`]. The streams and the blocks' states advance. A routed
    /// block ends a submission, and `experts` is then asked for the host's half.
    ///
    /// # Errors
    /// [`VkError`] without streams, when `experts` gives nothing or another shape, or on a device failure; after one the state
    /// is not to be trusted.
    pub fn run_with(&mut self, experts: &mut Experts<'_>) -> Result<(), VkError> {
        if self.n == 0 {
            return Err(VkError::new("no tokens".into()));
        }
        self.check_cells()?;
        let mut rec = self.vk.record()?;
        let done = self
            .record(&mut rec, experts)
            .and_then(|()| self.vk.finish(&rec))
            .and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done?;
        self.advance_cells();
        Ok(())
    }

    /// `RMSNorm` read of the streams with `read` and `norm`, then quantised into the products' input.
    fn record_read(&self, rec: &mut Recorder, read: &Buffer, norm: &Buffer) -> Result<(), VkError> {
        self.record_read_of(rec, &self.streams, read, norm, self.n)
    }

    /// [`Self::record_read`] of `n` tokens' streams in `streams`.
    fn record_read_of(
        &self,
        rec: &mut Recorder,
        streams: &Buffer,
        read: &Buffer,
        norm: &Buffer,
        n: usize,
    ) -> Result<(), VkError> {
        let (vk, e) = (&self.vk, self.dims.e);
        self.streams_pipes.read(
            vk,
            rec,
            (streams, read, norm, &self.cur),
            (e, self.ns, n),
            (false, false),
            self.dims.eps,
        )?;
        vk.barrier(rec);
        self.pipes.quantise(vk, rec, &self.cur, &self.s.x, n * e)?;
        vk.barrier(rec);
        Ok(())
    }

    fn product(
        &self,
        rec: &mut Recorder,
        m: &Product,
        (floats_in, quantised): (&Buffer, &Quantised),
        y: &Buffer,
    ) -> Result<(), VkError> {
        let (vk, n) = (&self.vk, self.n);
        match m {
            Product::Q8(m) => self.pipes.product(vk, rec, m, quantised, y, n),
            Product::F32(m) => vk.dispatch(
                rec,
                &self.streams_pipes.matvec_f32,
                &[Bind::all(&m.w), Bind::all(floats_in), Bind::all(y)],
                &push(&[word(m.rows)?, word(m.cols)?]),
                [word(m.rows.div_ceil(64))?, word(n)?, 1],
            ),
        }
    }

    /// `down * relu_sq(up * x)` of the FFN's own read of the streams, into `ffn_out`.
    fn record_ffn(&self, rec: &mut Recorder, f: &Dense) -> Result<(), VkError> {
        let (vk, n) = (&self.vk, self.n);
        let Some(s) = &self.dense else {
            return Err(VkError::new("no FFN buffers".into()));
        };
        self.record_read(rec, &f.hc.read, &f.hc.norm)?;
        self.pipes
            .product(vk, rec, &f.up, &self.s.x, &s.hidden, n)?;
        vk.barrier(rec);
        let blocks = n * f.up.rows / ACT_BLOCK;
        vk.dispatch(
            rec,
            &self.streams_pipes.act,
            &[
                Bind::all(&s.hidden),
                Bind::all(&s.hidden_x.q),
                Bind::all(&s.hidden_x.d),
            ],
            &push(&[
                word(blocks)?,
                (1.0 / RELU_CLAMP).to_bits(),
                RELU_CLAMP.to_bits(),
            ]),
            [word(blocks.div_ceil(64))?, 1, 1],
        )?;
        vk.barrier(rec);
        self.pipes
            .product(vk, rec, &f.down, &s.hidden_x, &self.ffn_out, n)?;
        vk.barrier(rec);
        Ok(())
    }

    /// The write of `update` (plus `second`) into the streams.
    fn record_write(
        &self,
        rec: &mut Recorder,
        hc: &Hc,
        update: &Buffer,
        second: Option<&Buffer>,
    ) -> Result<(), VkError> {
        self.streams_pipes.write(
            &self.vk,
            rec,
            (&self.streams, &hc.write, update, second),
            (self.dims.e, self.ns, self.n),
        )?;
        self.vk.barrier(rec);
        Ok(())
    }

    fn record(&self, rec: &mut Recorder, experts: &mut Experts<'_>) -> Result<(), VkError> {
        let (vk, e, n) = (&self.vk, self.dims.e, self.n);
        for b in &self.blocks {
            // the routed half reads the streams as they are before the mixer's update
            if let (Ffn::Moe(m), Some(s)) = (&b.ffn, &self.moe) {
                self.streams_pipes.read(
                    vk,
                    rec,
                    (&self.streams, &m.read, &m.norm, &s.read),
                    (e, self.ns, n),
                    (false, false),
                    self.dims.eps,
                )?;
                vk.barrier(rec);
                self.pipes.quantise(vk, rec, &s.read, &self.s.x, n * e)?;
                vk.barrier(rec);
                self.product(rec, &m.router, (&s.read, &self.s.x), &s.logits)?;
                self.product(rec, &m.latent_down, (&s.read, &self.s.x), &s.latent)?;
                vk.barrier(rec);
            }
            self.record_read(rec, &b.hc.read, &b.hc.norm)?;
            match &b.mixer {
                Mixer::Gdp(w) => record_mixer(vk, &self.pipes, rec, w, &self.s, &self.dims, n)?,
                Mixer::Attn(a) => self.record_attention(rec, a)?,
            }
            self.record_write(rec, &b.hc, &self.s.out, None)?;
            match &b.ffn {
                Ffn::None => {}
                Ffn::Dense(f) => {
                    self.record_ffn(rec, f)?;
                    self.record_write(rec, &f.hc, &self.ffn_out, None)?;
                }
                Ffn::Moe(m) => {
                    self.record_ffn(rec, &m.shared)?;
                    self.host_experts(rec, m, experts)?;
                    self.record_routed(rec, m)?;
                }
            }
        }
        if let Some(h) = &self.head {
            self.record_head(rec, h)?;
        }
        Ok(())
    }

    /// Runs what is recorded, lets the host select and compute the block's experts and starts `rec` again.
    fn host_experts(
        &self,
        rec: &mut Recorder,
        m: &Moe,
        experts: &mut Experts<'_>,
    ) -> Result<(), VkError> {
        let (vk, n) = (&self.vk, self.n);
        let Some(s) = &self.moe else {
            return Err(VkError::new("no routed buffers".into()));
        };
        vk.finish(rec)?;
        vk.submit(rec)?;
        let logits = self.rows(&s.logits, s.n_expert)?;
        let latent = self.rows(&s.latent, s.width)?;
        let Some((rows, weights)) = experts(m.il, &logits, &latent) else {
            return Err(VkError::new(format!(
                "block {}: the host gave no experts",
                m.il
            )));
        };
        if rows.len() != n * s.used * s.width || weights.len() != n * s.used {
            return Err(VkError::new(format!(
                "block {}: expert outputs of another shape",
                m.il
            )));
        }
        vk.upload(&s.rows, &bytes(&rows))?;
        vk.upload(&s.weights, &bytes(&weights))?;
        vk.free_recorder(std::mem::replace(rec, vk.record()?));
        Ok(())
    }

    /// The closing half of a routed FFN: weighted sum, norm, projection back, plus the shared FFN's output, into the streams.
    fn record_routed(&self, rec: &mut Recorder, m: &Moe) -> Result<(), VkError> {
        let (vk, n) = (&self.vk, self.n);
        let Some(s) = &self.moe else {
            return Err(VkError::new("no routed buffers".into()));
        };
        self.streams_pipes.read(
            vk,
            rec,
            (&s.rows, &s.weights, &m.routed_norm, &s.normed),
            (s.width, s.used, n),
            (true, true),
            self.dims.eps,
        )?;
        vk.barrier(rec);
        if matches!(m.latent_up, Product::Q8(_)) {
            self.pipes
                .quantise(vk, rec, &s.normed, &s.normed_x, n * s.width)?;
            vk.barrier(rec);
        }
        self.product(rec, &m.latent_up, (&s.normed, &s.normed_x), &s.up)?;
        vk.barrier(rec);
        self.record_write(rec, &m.shared.hc, &s.up, Some(&self.ffn_out))
    }

    fn record_head(&self, rec: &mut Recorder, h: &Head) -> Result<(), VkError> {
        let vk = &self.vk;
        let n = match self.head_rows {
            HeadRows::All => self.n,
            HeadRows::Last => 1,
            HeadRows::None => return Ok(()),
        };
        if n == self.n {
            self.record_read(rec, &h.read, &h.norm)?;
        } else {
            let each = (self.ns * self.dims.e * 4) as u64;
            vk.copy_range(
                rec,
                Bind::range(&self.streams, (self.n - 1) as u64 * each, each),
                Bind::all(&h.input),
                each,
            );
            vk.barrier(rec);
            self.record_read_of(rec, &h.input, &h.read, &h.norm, n)?;
        }
        self.pipes
            .product(vk, rec, &h.output, &self.s.x, &h.logits, n)?;
        vk.barrier(rec);
        if self.top == 0 {
            return Ok(());
        }
        let row = (h.output.rows * 4) as u64;
        vk.copy_range(
            rec,
            Bind::range(&h.logits, (n - 1) as u64 * row, row),
            Bind::all(&h.last),
            row,
        );
        vk.barrier(rec);
        h.topk.record(vk, rec, &h.last, h.output.rows, self.top)?;
        vk.barrier(rec);
        Ok(())
    }
}

/// The two stream kernels on their own (S27-R032), for a width and values a model fixture does not have: `streams` is
/// `[token][stream][e]`, the read is `RMSNorm(sum_s read[s] stream[s]) * norm`, and `mix_write` (`mix` then `write`) writes
/// `update` (`[token][e]`) into the streams. Returns the read (`[token][e]`) and the streams after the write.
///
/// # Errors
/// [`VkError`] for a device without double precision, shapes that do not fit or a device failure.
pub fn stream_probe(
    vk: &Vulkan,
    streams: &[f32],
    (read, norm, eps): (&[f32], &[f32], f32),
    mix_write: &[f32],
    update: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), VkError> {
    let (ns, e) = (read.len(), norm.len());
    let n = update.len() / e.max(1);
    if !vk.float64()
        || ns == 0
        || ns > STREAMS_MAX
        || e == 0
        || e > E_MAX
        || n == 0
        || update.len() != n * e
        || streams.len() != n * ns * e
        || mix_write.len() != ns * ns + ns
    {
        return Err(VkError::new(
            "no double precision, or shapes that do not fit".into(),
        ));
    }
    let pipes = StreamPipes::new(vk)?;
    let (x, w, g) = (filled(vk, streams)?, filled(vk, read)?, filled(vk, norm)?);
    let (mw, u) = (filled(vk, mix_write)?, filled(vk, update)?);
    let out = vk.buffer((n * e * 4) as u64)?;
    let mut rec = vk.record()?;
    let done = pipes
        .read(
            vk,
            &mut rec,
            (&x, &w, &g, &out),
            (e, ns, n),
            (false, false),
            eps,
        )
        .and_then(|()| {
            vk.barrier(&mut rec);
            pipes.write(vk, &mut rec, (&x, &mw, &u, None), (e, ns, n))?;
            vk.barrier(&mut rec);
            vk.finish(&rec)
        })
        .and_then(|()| vk.submit(&rec));
    vk.free_recorder(rec);
    done?;
    Ok((
        floats(&vk.download(&out, (n * e * 4) as u64)?),
        floats(&vk.download(&x, (streams.len() * 4) as u64)?),
    ))
}
