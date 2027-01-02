//! Whole GDP blocks and the output head in one submission (spec S27-R032..R034): stream read, mixer, stream write, dense FFN,
//! and `output_norm`, output product and top-K. Streams are the CPU engine's `[token][stream][n_embd]`.

use strata_engine::deltanet::LinearState;
use strata_engine::nemochonk::{FfnParts, HcParts, NemoChonk, RELU_CLAMP};
use strata_engine::offload::BATCH_MAX;

use super::{
    Dims, GdpScratch, GdpWeights, Mat, Pipes, Quantised, bytes, check_dims, code, filled, floats,
    matrix, push, record_mixer, word,
};
use crate::topk::{Top, TopK};
use crate::{Bind, Buffer, Pipeline, Recorder, VkError, Vulkan};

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
}

impl StreamPipes {
    fn new(vk: &Vulkan) -> Result<Self, VkError> {
        Ok(Self {
            read: vk.pipeline(code("stream_read")?, 4, 20, None)?,
            write: vk.pipeline(code("stream_write")?, 4, 12, None)?,
            act: vk.pipeline(code("expert_act_q8")?, 3, 12, None)?,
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

struct Block {
    hc: Hc,
    mixer: GdpWeights,
    ffn: Option<Dense>,
}

struct Head {
    read: Buffer,
    norm: Buffer,
    output: Mat,
    /// `[token][n_vocab]`.
    logits: Buffer,
    /// The last token's row, where the top-K kernel reads it.
    last: Buffer,
    topk: TopK,
}

/// The dense FFNs' buffers, sized for the widest one.
struct DenseScratch {
    hidden: Buffer,
    hidden_x: Quantised,
}

/// Some blocks of a `nemochonk` model and its head on the device. Field order: every buffer goes before the device.
pub struct BlockGraph {
    pipes: Pipes,
    streams_pipes: StreamPipes,
    blocks: Vec<Block>,
    head: Option<Head>,
    s: GdpScratch,
    dense: Option<DenseScratch>,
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
    vk: Vulkan,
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
        for &il in blocks {
            let (Some(parts), gdp) = (model.block_parts(il), model.gdp_block(il)) else {
                return Err(VkError::new(format!("there is no block {il}")));
            };
            let Some(gdp) = gdp else {
                return Err(VkError::new(format!(
                    "block {il}: {} mixer is not in the graph",
                    if parts.gdp {
                        "a GDP block with a folded"
                    } else {
                        "an attention"
                    }
                )));
            };
            let ffn = match &parts.ffn {
                FfnParts::None => None,
                FfnParts::Moe => {
                    return Err(VkError::new(format!(
                        "block {il}: routed experts are not in the graph"
                    )));
                }
                FfnParts::Dense { hc, up, down } => {
                    let width = up.rows;
                    if !width.is_multiple_of(ACT_BLOCK) {
                        return Err(VkError::new(format!(
                            "block {il}: an FFN width of {width} is not a multiple of {ACT_BLOCK}"
                        )));
                    }
                    hidden = hidden.max(width);
                    Some(Dense {
                        hc: Hc::new(&vk, hc, ns, e)?,
                        up: matrix(&vk, *up, width, e, "ffn up")?,
                        down: matrix(&vk, *down, e, width, "ffn down")?,
                    })
                }
            };
            held.push(Block {
                hc: Hc::new(&vk, &parts.hc, ns, e)?,
                mixer: GdpWeights::new(&vk, &gdp, &dims)?,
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
        Ok(Self {
            streams: floats_of(BATCH_MAX * ns * e)?,
            cur: floats_of(BATCH_MAX * e)?,
            ffn_out: floats_of(BATCH_MAX * e)?,
            s: GdpScratch::new(&vk, &dims)?,
            pipes: Pipes::new(&vk)?,
            streams_pipes: StreamPipes::new(&vk)?,
            blocks: held,
            head,
            dense,
            dims,
            ns,
            n: 0,
            top: 0,
            vk,
        })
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
        self.block(i)?.mixer.state(&self.vk, &self.dims)
    }

    /// Puts a state into the `i`-th block of the graph.
    ///
    /// # Errors
    /// [`VkError`] for no such block, a state of another shape or a device failure.
    pub fn set_state(&mut self, i: usize, st: &LinearState) -> Result<(), VkError> {
        self.block(i)?.mixer.set_state(&self.vk, &self.dims, st)
    }

    fn block(&self, i: usize) -> Result<&Block, VkError> {
        self.blocks
            .get(i)
            .ok_or_else(|| VkError::new(format!("the graph has no block {i}")))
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
        self.rows(&head.logits, head.output.rows)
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

    /// The blocks, then the head, on the streams of [`Self::set_streams`], in one submission. The streams and the blocks'
    /// states advance.
    ///
    /// # Errors
    /// [`VkError`] without streams or on a device failure; after one the state is not to be trusted.
    pub fn run(&mut self) -> Result<(), VkError> {
        if self.n == 0 {
            return Err(VkError::new("no tokens".into()));
        }
        let mut rec = self.vk.record()?;
        let done = self
            .record(&mut rec)
            .and_then(|()| self.vk.finish(&rec))
            .and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done
    }

    /// `RMSNorm` read of the streams with `read` and `norm`, then quantised into the products' input.
    fn record_read(&self, rec: &mut Recorder, read: &Buffer, norm: &Buffer) -> Result<(), VkError> {
        let (vk, e, n) = (&self.vk, self.dims.e, self.n);
        self.streams_pipes.read(
            vk,
            rec,
            (&self.streams, read, norm, &self.cur),
            (e, self.ns, n),
            (false, false),
            self.dims.eps,
        )?;
        vk.barrier(rec);
        self.pipes.quantise(vk, rec, &self.cur, &self.s.x, n * e)?;
        vk.barrier(rec);
        Ok(())
    }

    fn record(&self, rec: &mut Recorder) -> Result<(), VkError> {
        let (vk, e, n) = (&self.vk, self.dims.e, self.n);
        let shape = (e, self.ns, n);
        for b in &self.blocks {
            self.record_read(rec, &b.hc.read, &b.hc.norm)?;
            record_mixer(vk, &self.pipes, rec, &b.mixer, &self.s, &self.dims, n)?;
            self.streams_pipes.write(
                vk,
                rec,
                (&self.streams, &b.hc.write, &self.s.out, None),
                shape,
            )?;
            vk.barrier(rec);
            let (Some(f), Some(s)) = (&b.ffn, &self.dense) else {
                continue;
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
            self.streams_pipes.write(
                vk,
                rec,
                (&self.streams, &f.hc.write, &self.ffn_out, None),
                shape,
            )?;
            vk.barrier(rec);
        }
        if let Some(h) = &self.head {
            self.record_head(rec, h)?;
        }
        Ok(())
    }

    fn record_head(&self, rec: &mut Recorder, h: &Head) -> Result<(), VkError> {
        let (vk, n) = (&self.vk, self.n);
        self.record_read(rec, &h.read, &h.norm)?;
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
