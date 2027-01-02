//! The attention block of [`BlockGraph`] (spec S27-R037..R039): keys, values and indexer keys on the card, LayerNorm, the
//! indexer's score and choice of cells, and the heads with the CPU engine's `softmax`.

use strata_engine::nemochonk::{AttnParts, NemoChonk};
use strata_engine::offload::BATCH_MAX;

use super::super::{Quantised, code, filled, floats, push, word};
use super::{BlockGraph, Mixer, Product};
use crate::{Bind, Buffer, Pipeline, Recorder, VkError, Vulkan};

/// The most cells a token reads (`attn_attend.comp`, `CHOSEN_MAX`).
const CHOSEN_MAX: usize = 2048;
/// The most cells a cache is made for.
const CELLS_MAX: usize = 1 << 20;

/// The sizes every attention block of a model shares.
#[derive(Clone, Copy)]
pub(super) struct AttnDims {
    heads: usize,
    hd: usize,
    idx_heads: usize,
    idx_dim: usize,
    top_k: usize,
    /// Cells the caches have room for.
    cells: usize,
    ln_eps: f32,
}

impl AttnDims {
    pub(super) fn of(model: &NemoChonk<'_>, cells: usize) -> Result<Self, VkError> {
        let hp = &model.hp;
        if hp.idx_top_k == 0 || hp.idx_top_k > CHOSEN_MAX {
            return Err(VkError::new(format!(
                "an indexer.top_k of {}: 1 to {CHOSEN_MAX} are taken",
                hp.idx_top_k
            )));
        }
        if cells == 0 || cells > CELLS_MAX {
            return Err(VkError::new(format!(
                "a cache of {cells} cells: 1 to {CELLS_MAX} are taken"
            )));
        }
        Ok(Self {
            heads: hp.n_head,
            hd: hp.head_dim,
            idx_heads: hp.idx_heads,
            idx_dim: hp.idx_dim,
            top_k: hp.idx_top_k,
            cells,
            ln_eps: hp.ln_eps,
        })
    }
}

pub(super) struct AttnPipes {
    norm: Pipeline,
    score: Pipeline,
    select: Pipeline,
    attend: Pipeline,
}

impl AttnPipes {
    pub(super) fn new(vk: &Vulkan) -> Result<Self, VkError> {
        Ok(Self {
            norm: vk.pipeline(code("layer_norm")?, 4, 8, None)?,
            score: vk.pipeline(code("attn_score")?, 4, 20, None)?,
            select: vk.pipeline(code("attn_select")?, 2, 8, None)?,
            attend: vk.pipeline(code("attn_attend")?, 5, 24, None)?,
        })
    }

    /// LayerNorm of `rows` rows of `n` values of `x` into `out`.
    fn norm(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        (x, w, b, out): (&Buffer, &Buffer, &Buffer, &Buffer),
        (n, rows): (usize, usize),
        eps: f32,
    ) -> Result<(), VkError> {
        vk.dispatch(
            rec,
            &self.norm,
            &[Bind::all(x), Bind::all(w), Bind::all(b), Bind::all(out)],
            &push(&[word(n)?, eps.to_bits()]),
            [1, word(rows)?, 1],
        )
    }

    /// The indexer's scores of `cells` cells for token `token`.
    fn score(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        (iq, iw, keys, out): (&Buffer, &Buffer, &Buffer, &Buffer),
        (cells, heads, dim, token): (usize, usize, usize, usize),
    ) -> Result<(), VkError> {
        // `indexer::weight_scale`
        #[allow(clippy::cast_precision_loss)]
        let ws = 1.0 / ((dim * heads) as f32).sqrt();
        vk.dispatch(
            rec,
            &self.score,
            &[
                Bind::all(iq),
                Bind::all(iw),
                Bind::all(keys),
                Bind::all(out),
            ],
            &push(&[
                word(cells)?,
                word(heads)?,
                word(dim)?,
                word(token)?,
                ws.to_bits(),
            ]),
            [word(cells.div_ceil(64))?, 1, 1],
        )
    }

    /// The `k` best of `cells > k` scores.
    fn select(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        (scores, chosen): (&Buffer, &Buffer),
        (cells, k): (usize, usize),
    ) -> Result<(), VkError> {
        vk.dispatch(
            rec,
            &self.select,
            &[Bind::all(scores), Bind::all(chosen)],
            &push(&[word(cells)?, word(k)?]),
            [1, 1, 1],
        )
    }

    /// The heads of token `token` over `count` cells, the listed ones of `chosen` or the first.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        (q, k, v, chosen, att): (&Buffer, &Buffer, &Buffer, &Buffer, &Buffer),
        (count, listed, token): (usize, bool, usize),
        (heads, hd): (usize, usize),
    ) -> Result<(), VkError> {
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (hd as f32).sqrt();
        vk.dispatch(
            rec,
            &self.attend,
            &[
                Bind::all(q),
                Bind::all(k),
                Bind::all(v),
                Bind::all(chosen),
                Bind::all(att),
            ],
            &push(&[
                word(count)?,
                u32::from(listed),
                word(token)?,
                word(heads)?,
                word(hd)?,
                scale.to_bits(),
            ]),
            [word(heads)?, 1, 1],
        )
    }
}

/// One attention block's weights and its cache.
pub(super) struct Attn {
    q: Product,
    k: Product,
    v: Product,
    o: Product,
    q_b: Product,
    idx_k: Product,
    proj: Product,
    q_norm: Buffer,
    q_norm_b: Buffer,
    k_norm: Buffer,
    k_norm_b: Buffer,
    /// `[cell][head_dim]`.
    keys: Buffer,
    values: Buffer,
    /// LayerNormed indexer keys, `[cell][idx_dim]`.
    index: Buffer,
    /// Cells held.
    pub(super) len: usize,
}

impl Attn {
    pub(super) fn new(
        vk: &Vulkan,
        p: &AttnParts<'_>,
        d: &AttnDims,
        e: usize,
    ) -> Result<Self, VkError> {
        let query = d.heads * d.hd;
        let iq = d.idx_heads * d.idx_dim;
        if p.q_norm.len() != e
            || p.q_norm_b.len() != e
            || p.k_norm.len() != d.idx_dim
            || p.k_norm_b.len() != d.idx_dim
        {
            return Err(VkError::new("indexer norms of another shape".into()));
        }
        let cache = |width: usize| vk.buffer((d.cells * width * 4) as u64);
        Ok(Self {
            q: Product::new(vk, p.q, query, e, "attention q")?,
            k: Product::new(vk, p.k, d.hd, e, "attention k")?,
            v: Product::new(vk, p.v, d.hd, e, "attention v")?,
            o: Product::new(vk, p.o, e, query, "attention output")?,
            q_b: Product::new(vk, p.q_b, iq, e, "indexer q")?,
            idx_k: Product::new(vk, p.idx_k, d.idx_dim, e, "indexer k")?,
            proj: Product::new(vk, p.proj, d.idx_heads, e, "indexer proj")?,
            q_norm: filled(vk, p.q_norm)?,
            q_norm_b: filled(vk, p.q_norm_b)?,
            k_norm: filled(vk, p.k_norm)?,
            k_norm_b: filled(vk, p.k_norm_b)?,
            keys: cache(d.hd)?,
            values: cache(d.hd)?,
            index: cache(d.idx_dim)?,
            len: 0,
        })
    }
}

/// The buffers between the attention kernels, for up to [`BATCH_MAX`] tokens.
pub(super) struct AttnScratch {
    q: Buffer,
    k: Buffer,
    v: Buffer,
    index_raw: Buffer,
    index: Buffer,
    /// The queries' LayerNorm of the input, and it quantised.
    normed: Buffer,
    normed_x: Quantised,
    iq: Buffer,
    iw: Buffer,
    scores: Buffer,
    chosen: Buffer,
    att: Buffer,
    att_x: Quantised,
}

impl AttnScratch {
    pub(super) fn new(vk: &Vulkan, d: &AttnDims, e: usize) -> Result<Self, VkError> {
        let t = BATCH_MAX;
        let floats_of = |n: usize| vk.buffer((n * 4) as u64);
        let att = (t * d.heads * d.hd).next_multiple_of(32);
        Ok(Self {
            q: floats_of(t * d.heads * d.hd)?,
            k: floats_of(t * d.hd)?,
            v: floats_of(t * d.hd)?,
            index_raw: floats_of(t * d.idx_dim)?,
            index: floats_of(t * d.idx_dim)?,
            normed: floats_of(t * e)?,
            normed_x: Quantised::new(vk, t * e)?,
            iq: floats_of(t * d.idx_heads * d.idx_dim)?,
            iw: floats_of(t * d.idx_heads)?,
            scores: floats_of(d.cells)?,
            chosen: floats_of(d.top_k)?,
            att: floats_of(att)?,
            att_x: Quantised::new(vk, att)?,
        })
    }
}

/// The attention blocks' shared parts.
pub(super) struct AttnShared {
    pub(super) pipes: AttnPipes,
    pub(super) s: AttnScratch,
    pub(super) dims: AttnDims,
}

/// A block's cache as the CPU engine holds it in `F32`: keys and values `[cell][head_dim]`, indexer keys `[cell][dim]`.
#[derive(Debug, Default, PartialEq)]
pub struct AttnState {
    /// Keys.
    pub keys: Vec<f32>,
    /// Values.
    pub values: Vec<f32>,
    /// LayerNormed indexer keys.
    pub index: Vec<f32>,
}

impl BlockGraph {
    /// The cache of the `i`-th block of the graph.
    ///
    /// # Errors
    /// [`VkError`] for a block without one or a device failure.
    pub fn attn_state(&self, i: usize) -> Result<AttnState, VkError> {
        let (Mixer::Attn(a), Some(x)) = (&self.block(i)?.mixer, &self.attn) else {
            return Err(VkError::new(format!("block {i} of the graph has no cache")));
        };
        if a.len == 0 {
            return Ok(AttnState::default());
        }
        let get = |b: &Buffer, width: usize| -> Result<Vec<f32>, VkError> {
            Ok(floats(&self.vk.download(b, (a.len * width * 4) as u64)?))
        };
        Ok(AttnState {
            keys: get(&a.keys, x.dims.hd)?,
            values: get(&a.values, x.dims.hd)?,
            index: get(&a.index, x.dims.idx_dim)?,
        })
    }

    /// Puts a cache into the `i`-th block of the graph, replacing what it held (S27-R042).
    ///
    /// # Errors
    /// [`VkError`] for a block without one, rows of another shape or more cells than it has room for, and on a device failure.
    pub fn set_attn_state(
        &mut self,
        i: usize,
        (keys, values, index): (&[f32], &[f32], &[f32]),
    ) -> Result<(), VkError> {
        let (Some(x), Some(b)) = (&self.attn, self.blocks.get_mut(i)) else {
            return Err(VkError::new(format!("block {i} of the graph has no cache")));
        };
        let Mixer::Attn(a) = &mut b.mixer else {
            return Err(VkError::new(format!("block {i} of the graph has no cache")));
        };
        let (hd, id) = (x.dims.hd, x.dims.idx_dim);
        let cells = keys.len() / hd.max(1);
        if cells > x.dims.cells
            || keys.len() != cells * hd
            || values.len() != cells * hd
            || index.len() != cells * id
        {
            return Err(VkError::new("a cache of another shape".into()));
        }
        a.len = 0;
        if cells > 0 {
            for (rows, to) in [(keys, &a.keys), (values, &a.values), (index, &a.index)] {
                self.vk.upload(to, &super::bytes(rows))?;
            }
        }
        a.len = cells;
        Ok(())
    }

    /// Refuses a run that would pass the caches' room.
    pub(super) fn check_cells(&self) -> Result<(), VkError> {
        let Some(x) = &self.attn else { return Ok(()) };
        for b in &self.blocks {
            if let Mixer::Attn(a) = &b.mixer
                && a.len + self.n > x.dims.cells
            {
                return Err(VkError::new(format!(
                    "{} cells and {} tokens pass the cache of {} cells",
                    a.len, self.n, x.dims.cells
                )));
            }
        }
        Ok(())
    }

    /// Counts the tokens of a run that ended into the caches.
    pub(super) fn advance_cells(&mut self) {
        for b in &mut self.blocks {
            if let Mixer::Attn(a) = &mut b.mixer {
                a.len += self.n;
            }
        }
    }

    /// The attention mixer on the read in `cur` (and quantised in `s.x`); the output is in `s.out`, behind a barrier.
    pub(super) fn record_attention(&self, rec: &mut Recorder, a: &Attn) -> Result<(), VkError> {
        let Some(AttnShared { pipes, s, dims: d }) = &self.attn else {
            return Err(VkError::new("no attention buffers".into()));
        };
        let (vk, e, n) = (&self.vk, self.dims.e, self.n);
        let input = (&self.cur, &self.s.x);
        self.product(rec, &a.q, input, &s.q)?;
        self.product(rec, &a.k, input, &s.k)?;
        self.product(rec, &a.v, input, &s.v)?;
        self.product(rec, &a.idx_k, input, &s.index_raw)?;
        vk.barrier(rec);
        pipes.norm(
            vk,
            rec,
            (&s.index_raw, &a.k_norm, &a.k_norm_b, &s.index),
            (d.idx_dim, n),
            d.ln_eps,
        )?;
        vk.barrier(rec);
        // every cell of the run joins the cache; a token then reads its own prefix of it
        for (from, to, width) in [
            (&s.k, &a.keys, d.hd),
            (&s.v, &a.values, d.hd),
            (&s.index, &a.index, d.idx_dim),
        ] {
            let bytes = (n * width * 4) as u64;
            let at = (a.len * width * 4) as u64;
            vk.copy_range(rec, Bind::all(from), Bind::range(to, at, bytes), bytes);
        }
        vk.barrier(rec);
        if a.len + n > d.top_k {
            pipes.norm(
                vk,
                rec,
                (&self.cur, &a.q_norm, &a.q_norm_b, &s.normed),
                (e, n),
                d.ln_eps,
            )?;
            vk.barrier(rec);
            if matches!(a.q_b, Product::Q8(_)) {
                self.pipes
                    .quantise(vk, rec, &s.normed, &s.normed_x, n * e)?;
                vk.barrier(rec);
            }
            self.product(rec, &a.q_b, (&s.normed, &s.normed_x), &s.iq)?;
            self.product(rec, &a.proj, input, &s.iw)?;
            vk.barrier(rec);
        }
        for t in 0..n {
            let cells = a.len + t + 1;
            let listed = cells > d.top_k;
            if listed {
                pipes.score(
                    vk,
                    rec,
                    (&s.iq, &s.iw, &a.index, &s.scores),
                    (cells, d.idx_heads, d.idx_dim, t),
                )?;
                vk.barrier(rec);
                pipes.select(vk, rec, (&s.scores, &s.chosen), (cells, d.top_k))?;
                vk.barrier(rec);
            }
            pipes.attend(
                vk,
                rec,
                (&s.q, &a.keys, &a.values, &s.chosen, &s.att),
                (cells.min(d.top_k), listed, t),
                (d.heads, d.hd),
            )?;
            vk.barrier(rec);
        }
        if matches!(a.o, Product::Q8(_)) {
            self.pipes
                .quantise(vk, rec, &s.att, &s.att_x, n * d.heads * d.hd)?;
            vk.barrier(rec);
        }
        self.product(rec, &a.o, (&s.att, &s.att_x), &self.s.out)?;
        vk.barrier(rec);
        Ok(())
    }
}

/// Records with `record` on a fresh command buffer and runs it.
fn once(
    vk: &Vulkan,
    record: impl FnOnce(&mut Recorder) -> Result<(), VkError>,
) -> Result<(), VkError> {
    if !vk.float64() {
        return Err(VkError::new("no double precision in shaders".into()));
    }
    let mut rec = vk.record()?;
    let done = record(&mut rec)
        .and_then(|()| {
            vk.barrier(&mut rec);
            vk.finish(&rec)
        })
        .and_then(|()| vk.submit(&rec));
    vk.free_recorder(rec);
    done
}

/// The LayerNorm kernel on its own, for widths a model fixture does not have: `x` is rows of `w.len()` values.
///
/// # Errors
/// [`VkError`] for a device without double precision, shapes that do not fit or a device failure.
pub fn layer_norm_probe(
    vk: &Vulkan,
    x: &[f32],
    (w, b, eps): (&[f32], &[f32], f32),
) -> Result<Vec<f32>, VkError> {
    let n = w.len();
    if n == 0 || b.len() != n || x.is_empty() || !x.len().is_multiple_of(n) {
        return Err(VkError::new("shapes that do not fit".into()));
    }
    let pipes = AttnPipes::new(vk)?;
    let (x_b, w_b, b_b) = (filled(vk, x)?, filled(vk, w)?, filled(vk, b)?);
    let size = (x.len() * 4) as u64;
    let out = vk.buffer(size)?;
    once(vk, |rec| {
        pipes.norm(vk, rec, (&x_b, &w_b, &b_b, &out), (n, x.len() / n), eps)
    })?;
    Ok(floats(&vk.download(&out, size)?))
}

/// The score kernel on its own, for one token: `iq` is `[head][dim]`, `iw` the unscaled weights, `keys` `[cell][dim]`.
///
/// # Errors
/// As [`layer_norm_probe`].
pub fn score_probe(vk: &Vulkan, iq: &[f32], iw: &[f32], keys: &[f32]) -> Result<Vec<f32>, VkError> {
    let heads = iw.len();
    let dim = iq.len() / heads.max(1);
    if heads == 0 || dim == 0 || iq.len() != heads * dim || !keys.len().is_multiple_of(dim) {
        return Err(VkError::new("shapes that do not fit".into()));
    }
    let cells = keys.len() / dim;
    let pipes = AttnPipes::new(vk)?;
    let (q, w, k) = (filled(vk, iq)?, filled(vk, iw)?, filled(vk, keys)?);
    let size = (cells * 4) as u64;
    let out = vk.buffer(size)?;
    once(vk, |rec| {
        pipes.score(vk, rec, (&q, &w, &k, &out), (cells, heads, dim, 0))
    })?;
    Ok(floats(&vk.download(&out, size)?))
}

/// The selection kernel on its own: the cells of the `k` best of more than `k` scores.
///
/// # Errors
/// As [`layer_norm_probe`].
pub fn select_probe(vk: &Vulkan, scores: &[f32], k: usize) -> Result<Vec<u32>, VkError> {
    if k == 0 || scores.len() <= k {
        return Err(VkError::new("no choice to make".into()));
    }
    let pipes = AttnPipes::new(vk)?;
    let s = filled(vk, scores)?;
    let size = (k * 4) as u64;
    let chosen = vk.buffer(size)?;
    once(vk, |rec| {
        pipes.select(vk, rec, (&s, &chosen), (scores.len(), k))
    })?;
    Ok(floats(&vk.download(&chosen, size)?)
        .into_iter()
        .map(f32::to_bits)
        .collect())
}

/// The attention kernel on its own, for one token: `q` is `[head][hd]`, `k` and `v` are `[cell][hd]`, and it reads the cells
/// `chosen`, or all of them. Returns `[head][hd]`.
///
/// # Errors
/// As [`layer_norm_probe`].
pub fn attend_probe(
    vk: &Vulkan,
    (q, k, v): (&[f32], &[f32], &[f32]),
    chosen: Option<&[u32]>,
    (heads, hd): (usize, usize),
) -> Result<Vec<f32>, VkError> {
    let cells = k.len() / hd.max(1);
    let count = chosen.map_or(cells, <[u32]>::len);
    if heads == 0
        || hd == 0
        || q.len() != heads * hd
        || k.len() != cells * hd
        || v.len() != k.len()
        || count == 0
        || count > CHOSEN_MAX
        || chosen.is_some_and(|c| c.iter().any(|&c| c as usize >= cells))
    {
        return Err(VkError::new("shapes that do not fit".into()));
    }
    let pipes = AttnPipes::new(vk)?;
    let (q_b, k_b, v_b) = (filled(vk, q)?, filled(vk, k)?, filled(vk, v)?);
    let list: Vec<f32> = chosen.map_or(vec![0.0], |c| {
        c.iter().map(|&c| f32::from_bits(c)).collect()
    });
    let c_b = filled(vk, &list)?;
    let size = (q.len() * 4) as u64;
    let att = vk.buffer(size)?;
    once(vk, |rec| {
        pipes.attend(
            vk,
            rec,
            (&q_b, &k_b, &v_b, &c_b, &att),
            (count, chosen.is_some(), 0),
            (heads, hd),
        )
    })?;
    Ok(floats(&vk.download(&att, size)?))
}
