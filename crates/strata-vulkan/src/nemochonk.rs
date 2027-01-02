//! The `nemochonk` device graph (spec S27-R029..R039, `ai-docs/research/nemochonk-device-graph.md`), with the CPU engine's bits:
//! one GDP block's mixer on its own ([`GdpGraph`]), whole blocks with the output head ([`BlockGraph`]) and the whole model as
//! one sequence ([`NemoVk`]). The server uses the last only under `STRATA_NEMOCHONK_GRAPH` (S27-R045); the matvec offload
//! uses none of it.

use strata_engine::deltanet::LinearState;
use strata_engine::nemochonk::{GdpBlock, NemoChonkHparams};
use strata_engine::offload::{BATCH_MAX, Stored};
use strata_gguf::GgmlType;
use strata_gguf::vecdot::quantize_q8_0;

use crate::offload::repack;
use crate::{Bind, Buffer, Pipeline, Recorder, VkError, Vulkan, shader};

mod graph;
mod seq;

pub use graph::{
    AttnState, BlockGraph, Experts, HeadRows, attend_probe, layer_norm_probe, score_probe,
    select_probe, stream_probe,
};
pub use seq::{NemoOptions, NemoVk};

/// Householder steps of the delta rule.
const R: usize = 3;
/// The widest state row and value row the shaders hold.
const WIDTH_MAX: usize = 256;
/// The L2 norm's epsilon (`nemochonk.rs`, `GDP_L2_EPS`).
const L2_EPS: f32 = 1e-6;

/// An intermediate buffer of the last run, for locating a difference.
#[derive(Clone, Copy, Debug)]
pub enum Stage {
    /// Convolution and SiLU: `[t][conv_dim]`.
    Mixed,
    /// `Mixed` with the q and k groups normalised: `[t][conv_dim]`.
    Inputs,
    /// `[t][h * 3 betas | h decays]`.
    Gates,
    /// The delta rule's output: `[t][h * dv]`.
    Delta,
    /// Gated and head-normed: `[t][h * dv]`.
    Normed,
}

/// A matrix on the card and its product's shape.
struct Mat {
    w: Buffer,
    rows: usize,
    cols: usize,
}

struct Pipes {
    matvec: Pipeline,
    /// The same products and bits for four activations from one read of the weights (S27-R008).
    matvec4: Pipeline,
    conv: Pipeline,
    norm: Pipeline,
    gates: Pipeline,
    delta: Pipeline,
    head: Pipeline,
    quant: Pipeline,
}

/// A `Q8_0` quantised activation, as `matvec_q8_0_exact` reads it.
struct Quantised {
    q: Buffer,
    d: Buffer,
}

impl Quantised {
    /// Room for `values` values (a multiple of 32): the int8 values and one scale per block of 32.
    fn new(vk: &Vulkan, values: usize) -> Result<Self, VkError> {
        Ok(Self {
            q: vk.buffer(values as u64)?,
            d: vk.buffer((values / 8) as u64)?,
        })
    }
}

/// The sizes every GDP block of a model shares.
#[derive(Clone, Copy)]
struct Dims {
    h: usize,
    dk: usize,
    dv: usize,
    e: usize,
    kernel: usize,
    eps: f32,
    decay_min: f32,
}

impl Dims {
    fn of(hp: &NemoChonkHparams) -> Self {
        Self {
            h: hp.gdp_heads,
            dk: hp.gdp_dk,
            dv: hp.gdp_dv,
            e: hp.n_embd,
            kernel: hp.conv_kernel,
            eps: hp.eps,
            decay_min: hp.decay_min,
        }
    }

    fn conv_dim(&self) -> usize {
        self.h * (self.dk + R * (self.dk + self.dv))
    }
}

/// One GDP block's weights, its recurrent state `[head][dv][dk]` and its convolution history `[lag][conv_dim]`
/// (`LinearState`'s layout).
struct GdpWeights {
    /// q, k, v, beta, alpha, gate.
    proj: [Mat; 6],
    o: Mat,
    conv_w: Buffer,
    sa: Buffer,
    dt_b: Buffer,
    norm_w: Buffer,
    state: Buffer,
    hist: Buffer,
}

/// The buffers between the mixer's kernels, for up to [`BATCH_MAX`] tokens: nothing in them outlives a block.
struct GdpScratch {
    /// The mixer's quantised input, and that of any other product over `n_embd` values.
    x: Quantised,
    hist_next: Buffer,
    proj_y: [Buffer; 6],
    mixed: Buffer,
    inputs: Buffer,
    gates: Buffer,
    delta: Buffer,
    normed: Buffer,
    o_x: Quantised,
    out: Buffer,
}

/// One GDP block's mixer on the device. Field order: every buffer goes before the device.
pub struct GdpGraph {
    pipes: Pipes,
    w: GdpWeights,
    s: GdpScratch,
    dims: Dims,
    /// Tokens of the last run.
    n: usize,
    vk: Vulkan,
}

fn code(name: &str) -> Result<&'static [u8], VkError> {
    shader(name).ok_or_else(|| VkError::new("built without shaders (no glslc)".into()))
}

fn word(v: usize) -> Result<u32, VkError> {
    u32::try_from(v).map_err(|_| VkError::new(format!("{v} does not fit a push constant")))
}

fn push(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn filled(vk: &Vulkan, v: &[f32]) -> Result<Buffer, VkError> {
    let b = vk.buffer((v.len() * 4) as u64)?;
    vk.upload(&b, &bytes(v))?;
    Ok(b)
}

fn matrix(
    vk: &Vulkan,
    m: Stored<'_>,
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<Mat, VkError> {
    if m.ty != GgmlType::Q8_0 || m.rows != rows || m.cols != cols || !cols.is_multiple_of(32) {
        return Err(VkError::new(format!(
            "{name}: a {} x {} {} matrix where a {rows} x {cols} Q8_0 one is needed",
            m.rows,
            m.cols,
            m.ty.name()
        )));
    }
    let packed = repack(m.data, cols);
    let w = vk.buffer(packed.len() as u64)?;
    vk.upload(&w, &packed)?;
    Ok(Mat { w, rows, cols })
}

/// What the mixer needs of the device and of the model's sizes (S27-R031).
fn check_dims(vk: &Vulkan, d: &Dims) -> Result<(), VkError> {
    if !vk.float64() {
        return Err(VkError::new(
            "the GDP graph needs double precision in shaders".into(),
        ));
    }
    if d.dk > WIDTH_MAX || d.dv > WIDTH_MAX {
        return Err(VkError::new(format!(
            "state width {} or value width {} above {WIDTH_MAX}",
            d.dk, d.dv
        )));
    }
    if !(d.h * d.dv).is_multiple_of(32) || !d.e.is_multiple_of(32) {
        return Err(VkError::new(format!(
            "heads x value width {} or embedding width {} is not a multiple of 32",
            d.h * d.dv,
            d.e
        )));
    }
    Ok(())
}

impl Pipes {
    fn new(vk: &Vulkan) -> Result<Self, VkError> {
        Ok(Self {
            matvec: vk.pipeline(code("matvec_q8_0_exact")?, 4, 8, None)?,
            matvec4: vk.pipeline(code("matvec_q8_0_exact4")?, 4, 12, None)?,
            conv: vk.pipeline(code("gdp_conv")?, 6, 28, None)?,
            norm: vk.pipeline(code("gdp_norm")?, 2, 20, None)?,
            gates: vk.pipeline(code("gdp_gates")?, 5, 12, None)?,
            delta: vk.pipeline(code("gdp_delta")?, 4, 20, None)?,
            head: vk.pipeline(code("gdp_head")?, 4, 12, None)?,
            quant: vk.pipeline(code("gdp_quant")?, 3, 4, None)?,
        })
    }

    /// `m` times `n` quantised activations: `n` rows of `m.rows`.
    fn product(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        m: &Mat,
        x: &Quantised,
        y: &Buffer,
        n: usize,
    ) -> Result<(), VkError> {
        let binds = [
            Bind::all(&m.w),
            Bind::all(&x.q),
            Bind::all(&x.d),
            Bind::all(y),
        ];
        let (rows, nb, groups) = (
            word(m.rows)?,
            word(m.cols / 32)?,
            word(m.rows.div_ceil(64))?,
        );
        // a prompt chunk: four tokens an invocation share one read of the weights
        if n.is_multiple_of(4) {
            let push = push(&[rows, nb, 0]);
            return vk.dispatch(rec, &self.matvec4, &binds, &push, [word(n / 4)?, groups, 1]);
        }
        let push = push(&[rows, nb]);
        vk.dispatch(rec, &self.matvec, &binds, &push, [groups, word(n)?, 1])
    }

    /// `values` values of `from` (a multiple of 32) quantised into `x`.
    fn quantise(
        &self,
        vk: &Vulkan,
        rec: &mut Recorder,
        from: &Buffer,
        x: &Quantised,
        values: usize,
    ) -> Result<(), VkError> {
        let blocks = values / 32;
        vk.dispatch(
            rec,
            &self.quant,
            &[Bind::all(from), Bind::all(&x.q), Bind::all(&x.d)],
            &push(&[word(blocks)?]),
            [word(blocks.div_ceil(64))?, 1, 1],
        )
    }
}

impl GdpWeights {
    fn state_bytes(&self, d: &Dims) -> u64 {
        (d.h * d.dv * d.dk * 4) as u64
    }

    fn history_bytes(&self, d: &Dims) -> u64 {
        ((d.kernel - 1) * d.conv_dim() * 4) as u64
    }

    /// The block's weights on `vk`, with a zero state. `d` has passed [`check_dims`].
    fn new(vk: &Vulkan, b: &GdpBlock<'_>, d: &Dims) -> Result<Self, VkError> {
        let (h, dk, dv, e) = (d.h, d.dk, d.dv, d.e);
        let cd = d.conv_dim();
        if b.conv.len() != d.kernel * cd
            || b.a.len() != h
            || b.dt_b.len() != h
            || b.norm.len() != h * dv
        {
            return Err(VkError::new("GDP vectors of another shape".into()));
        }
        let g = Self {
            proj: [
                matrix(vk, b.q, h * dk, e, "q")?,
                matrix(vk, b.k, h * dk * R, e, "k")?,
                matrix(vk, b.v, h * dv * R, e, "v")?,
                matrix(vk, b.beta, h * R, e, "beta")?,
                matrix(vk, b.alpha, h, e, "alpha")?,
                matrix(vk, b.gate, h * dv, e, "gate")?,
            ],
            o: matrix(vk, b.o, e, h * dv, "o")?,
            conv_w: filled(vk, b.conv)?,
            sa: filled(vk, b.a)?,
            dt_b: filled(vk, b.dt_b)?,
            norm_w: filled(vk, b.norm)?,
            state: vk.buffer((h * dv * dk * 4) as u64)?,
            hist: vk.buffer(((d.kernel - 1) * cd * 4) as u64)?,
        };
        g.set_state(
            vk,
            d,
            &LinearState {
                conv: vec![0.0; (d.kernel - 1) * cd],
                s: vec![0.0; h * dv * dk],
            },
        )?;
        Ok(g)
    }

    fn set_state(&self, vk: &Vulkan, d: &Dims, st: &LinearState) -> Result<(), VkError> {
        if st.s.len() != d.h * d.dv * d.dk || st.conv.len() != (d.kernel - 1) * d.conv_dim() {
            return Err(VkError::new("a GDP state of another shape".into()));
        }
        vk.upload(&self.state, &bytes(&st.s))?;
        vk.upload(&self.hist, &bytes(&st.conv))
    }

    fn state(&self, vk: &Vulkan, d: &Dims) -> Result<LinearState, VkError> {
        let s = vk.download(&self.state, (d.h * d.dv * d.dk * 4) as u64)?;
        let conv = vk.download(&self.hist, ((d.kernel - 1) * d.conv_dim() * 4) as u64)?;
        Ok(LinearState {
            conv: floats(&conv),
            s: floats(&s),
        })
    }
}

impl GdpScratch {
    fn new(vk: &Vulkan, d: &Dims) -> Result<Self, VkError> {
        let t = BATCH_MAX;
        let (h, dv, e, cd) = (d.h, d.dv, d.e, d.conv_dim());
        let floats_of = |n: usize| vk.buffer((n * 4) as u64);
        let mut ys = Vec::with_capacity(6);
        for rows in [h * d.dk, h * d.dk * R, h * dv * R, h * R, h, h * dv] {
            ys.push(floats_of(t * rows)?);
        }
        Ok(Self {
            x: Quantised::new(vk, t * e)?,
            hist_next: floats_of((d.kernel - 1) * cd)?,
            proj_y: ys
                .try_into()
                .map_err(|_| VkError::new("six projections".into()))?,
            mixed: floats_of(t * cd)?,
            inputs: floats_of(t * cd)?,
            gates: floats_of(t * (h * R + h))?,
            delta: floats_of(t * h * dv)?,
            normed: floats_of(t * h * dv)?,
            o_x: Quantised::new(vk, t * h * dv)?,
            out: floats_of(t * e)?,
        })
    }
}

/// Records one block's mixer on the `n` tokens quantised in `s.x`; the output is in `s.out`, behind a barrier.
fn record_mixer(
    vk: &Vulkan,
    pipes: &Pipes,
    rec: &mut Recorder,
    w: &GdpWeights,
    s: &GdpScratch,
    d: &Dims,
    n: usize,
) -> Result<(), VkError> {
    let (h, dk, dv, cd) = (d.h, d.dk, d.dv, d.conv_dim());
    let all = Bind::all;
    for (m, y) in w.proj.iter().zip(&s.proj_y) {
        pipes.product(vk, rec, m, &s.x, y, n)?;
    }
    vk.barrier(rec);
    let [q, k, v, beta, alpha, gate] = &s.proj_y;
    let past = d.kernel - 1;
    for (mode, out, rows) in [(0, &s.mixed, n), (1, &s.hist_next, past)] {
        vk.dispatch(
            rec,
            &pipes.conv,
            &[
                all(q),
                all(k),
                all(v),
                all(&w.hist),
                all(&w.conv_w),
                all(out),
            ],
            &push(&[
                word(cd)?,
                word(d.kernel)?,
                word(n)?,
                word(h * dk)?,
                word(h * dk * R)?,
                word(h * dv * R)?,
                mode,
            ]),
            [word(cd.div_ceil(64))?, word(rows)?, 1],
        )?;
    }
    vk.dispatch(
        rec,
        &pipes.gates,
        &[
            all(beta),
            all(alpha),
            all(&w.dt_b),
            all(&w.sa),
            all(&s.gates),
        ],
        &push(&[word(h)?, word(R)?, d.decay_min.to_bits()]),
        [word((h * R + h).div_ceil(64))?, word(n)?, 1],
    )?;
    vk.barrier(rec);
    vk.copy_range(rec, all(&s.hist_next), all(&w.hist), (past * cd * 4) as u64);
    let groups = h * (1 + R);
    #[allow(clippy::cast_precision_loss)]
    let width = dk as f32;
    let (eps_n, tail) = (L2_EPS / width, 1.0 / width.sqrt());
    vk.dispatch(
        rec,
        &pipes.norm,
        &[all(&s.mixed), all(&s.inputs)],
        &push(&[
            word(cd)?,
            word(dk)?,
            word(groups)?,
            eps_n.to_bits(),
            tail.to_bits(),
        ]),
        [word((groups + 1).div_ceil(64))?, word(n)?, 1],
    )?;
    vk.barrier(rec);
    vk.dispatch(
        rec,
        &pipes.delta,
        &[all(&w.state), all(&s.inputs), all(&s.gates), all(&s.delta)],
        // `tail` is also the read's scale, 1 / sqrt(dk)
        &push(&[word(h)?, word(dk)?, word(dv)?, word(n)?, tail.to_bits()]),
        [word((h * dv).div_ceil(64))?, 1, 1],
    )?;
    vk.barrier(rec);
    vk.dispatch(
        rec,
        &pipes.head,
        &[all(&s.delta), all(gate), all(&w.norm_w), all(&s.normed)],
        &push(&[word(h)?, word(dv)?, d.eps.to_bits()]),
        [word(h)?, word(n)?, 1],
    )?;
    vk.barrier(rec);
    pipes.quantise(vk, rec, &s.normed, &s.o_x, n * h * dv)?;
    vk.barrier(rec);
    pipes.product(vk, rec, &w.o, &s.o_x, &s.out, n)?;
    vk.barrier(rec);
    Ok(())
}

impl GdpGraph {
    /// Loads the block `b` of a model with `hp` on `vk`, with a zero state.
    ///
    /// # Errors
    /// [`VkError`] for a device without double precision, a shape the shaders do not take (S27-R031) or a device failure.
    pub fn new(vk: Vulkan, b: &GdpBlock<'_>, hp: &NemoChonkHparams) -> Result<Self, VkError> {
        let dims = Dims::of(hp);
        check_dims(&vk, &dims)?;
        Ok(Self {
            w: GdpWeights::new(&vk, b, &dims)?,
            s: GdpScratch::new(&vk, &dims)?,
            pipes: Pipes::new(&vk)?,
            dims,
            n: 0,
            vk,
        })
    }

    /// Puts a CPU engine's state on the card (S27-R030).
    ///
    /// # Errors
    /// [`VkError`] for a state of another shape or a device failure.
    pub fn set_state(&mut self, st: &LinearState) -> Result<(), VkError> {
        self.w.set_state(&self.vk, &self.dims, st)
    }

    /// The card's state as the CPU engine holds it.
    ///
    /// # Errors
    /// [`VkError`] on a device failure.
    pub fn state(&self) -> Result<LinearState, VkError> {
        self.w.state(&self.vk, &self.dims)
    }

    /// An intermediate buffer of the last [`Self::run`].
    ///
    /// # Errors
    /// [`VkError`] before a run or on a device failure.
    pub fn intermediate(&self, stage: Stage) -> Result<Vec<f32>, VkError> {
        if self.n == 0 {
            return Err(VkError::new("nothing has run".into()));
        }
        let (d, s) = (&self.dims, &self.s);
        let (h, dv, cd) = (d.h, d.dv, d.conv_dim());
        let (b, each) = match stage {
            Stage::Mixed => (&s.mixed, cd),
            Stage::Inputs => (&s.inputs, cd),
            Stage::Gates => (&s.gates, h * R + h),
            Stage::Delta => (&s.delta, h * dv),
            Stage::Normed => (&s.normed, h * dv),
        };
        Ok(floats(&self.vk.download(b, (self.n * each * 4) as u64)?))
    }

    /// The mixer on `cur` (`n` rows of `n_embd`, `1 <= n <= 32`): `n` rows of `n_embd`, and the state advances.
    ///
    /// # Errors
    /// [`VkError`] for another input length or a device failure; after one the state is not to be trusted.
    pub fn run(&mut self, cur: &[f32]) -> Result<Vec<f32>, VkError> {
        let e = self.dims.e;
        let n = cur.len() / e;
        if n == 0 || n > BATCH_MAX || n * e != cur.len() {
            return Err(VkError::new(format!(
                "{} values are not 1 to {BATCH_MAX} rows of {e}",
                cur.len()
            )));
        }
        let mut d = vec![0f32; cur.len() / 32];
        let mut q = vec![0u8; cur.len()];
        quantize_q8_0(cur, &mut d, &mut q);
        self.vk.upload(&self.s.x.q, &q)?;
        self.vk.upload(&self.s.x.d, &bytes(&d))?;
        let mut rec = self.vk.record()?;
        let done = record_mixer(
            &self.vk,
            &self.pipes,
            &mut rec,
            &self.w,
            &self.s,
            &self.dims,
            n,
        )
        .and_then(|()| self.vk.finish(&rec))
        .and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done?;
        self.n = n;
        Ok(floats(&self.vk.download(&self.s.out, (n * e * 4) as u64)?))
    }
}

/// `(expf(a), logf(a), sqrt(a), a / b)` of `shaders/exact.glsl` on the device, four values per element (S27-R028).
///
/// # Errors
/// [`VkError`] for a device without double precision, slices of different lengths or a device failure.
pub fn math_probe(vk: &Vulkan, a: &[f32], b: &[f32]) -> Result<Vec<f32>, VkError> {
    if !vk.float64() || a.is_empty() || a.len() != b.len() {
        return Err(VkError::new("no double precision, or no pairs".into()));
    }
    let p = vk.pipeline(code("gdp_math")?, 3, 4, None)?;
    let (ab, bb) = (filled(vk, a)?, filled(vk, b)?);
    let size = (a.len() * 16) as u64;
    let out = vk.buffer(size)?;
    let mut rec = vk.record()?;
    let done = vk
        .dispatch(
            &mut rec,
            &p,
            &[Bind::all(&ab), Bind::all(&bb), Bind::all(&out)],
            &push(&[word(a.len())?]),
            [word(a.len().div_ceil(64))?, 1, 1],
        )
        .and_then(|()| {
            vk.barrier(&mut rec);
            vk.finish(&rec)
        })
        .and_then(|()| vk.submit(&rec));
    vk.free_recorder(rec);
    done?;
    Ok(floats(&vk.download(&out, size)?))
}

/// `stream_read` on its own, for parity tests: `tokens` tokens of `k` rows of `e` values, with the weights `w` (`k` of them, or
/// `tokens * k` with `own_weights`), the norm `norm` of `e` values, and `eps`. `force_serial` takes the CPU's serial f64 sum on the
/// device (the engine always pushes 0, which takes the fast path when the lane sums fall in the CPU's f32 mean).
#[allow(clippy::too_many_arguments)]
pub fn stream_read_probe(
    vk: &Vulkan,
    (x, w, norm): (&[f32], &[f32], &[f32]),
    (e, k, tokens): (usize, usize, usize),
    (first_assigns, own_weights): (bool, bool),
    eps: f32,
    force_serial: bool,
) -> Result<Vec<f32>, VkError> {
    let weights = if own_weights { tokens * k } else { k };
    if !vk.float64()
        || e == 0
        || e > 4064
        || k == 0
        || tokens == 0
        || x.len() != tokens * k * e
        || w.len() != weights
        || norm.len() != e
    {
        return Err(VkError::new(
            "stream_read probe: no double precision, or the sizes do not agree".into(),
        ));
    }
    let p = vk.pipeline(code("stream_read")?, 4, 24, None)?;
    let (xb, wb, nb) = (filled(vk, x)?, filled(vk, w)?, filled(vk, norm)?);
    let size = (tokens * e * 4) as u64;
    let out = vk.buffer(size)?;
    let mut rec = vk.record()?;
    let done = vk
        .dispatch(
            &mut rec,
            &p,
            &[
                Bind::all(&xb),
                Bind::all(&wb),
                Bind::all(&nb),
                Bind::all(&out),
            ],
            &push(&[
                word(e)?,
                word(k)?,
                u32::from(first_assigns),
                u32::from(own_weights),
                eps.to_bits(),
                u32::from(force_serial),
            ]),
            [1, word(tokens)?, 1],
        )
        .and_then(|()| {
            vk.barrier(&mut rec);
            vk.finish(&rec)
        })
        .and_then(|()| vk.submit(&rec));
    vk.free_recorder(rec);
    done?;
    Ok(floats(&vk.download(&out, size)?))
}
