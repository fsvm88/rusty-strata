//! Stage 1 of the `nemochonk` device graph (spec S27-R029..R031, `ai-docs/research/nemochonk-device-graph.md`): one GDP block's
//! mixer in one submission, with the CPU engine's bits. Test-only: nothing in the server or the matvec offload uses it.

use strata_engine::deltanet::LinearState;
use strata_engine::nemochonk::{GdpBlock, NemoChonkHparams};
use strata_engine::offload::{BATCH_MAX, Stored};
use strata_gguf::GgmlType;
use strata_gguf::vecdot::quantize_q8_0;

use crate::offload::repack;
use crate::{Bind, Buffer, Pipeline, Recorder, VkError, Vulkan, shader};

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
    conv: Pipeline,
    norm: Pipeline,
    gates: Pipeline,
    delta: Pipeline,
    head: Pipeline,
    quant: Pipeline,
}

/// One GDP block's mixer on the device: weights, recurrent state, convolution history and the buffers between the kernels.
/// Field order: every buffer goes before the device.
pub struct GdpGraph {
    pipes: Pipes,
    /// q, k, v, beta, alpha, gate.
    proj: [Mat; 6],
    o: Mat,
    conv_w: Buffer,
    sa: Buffer,
    dt_b: Buffer,
    norm_w: Buffer,
    /// The delta rule's state `[head][dv][dk]` and the convolution's history `[lag][conv_dim]` (`LinearState`'s layout).
    state: Buffer,
    hist: Buffer,
    hist_next: Buffer,
    x_q: Buffer,
    x_d: Buffer,
    proj_y: [Buffer; 6],
    mixed: Buffer,
    inputs: Buffer,
    gates: Buffer,
    delta: Buffer,
    normed: Buffer,
    o_q: Buffer,
    o_d: Buffer,
    out: Buffer,
    h: usize,
    dk: usize,
    dv: usize,
    e: usize,
    kernel: usize,
    eps: f32,
    decay_min: f32,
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

impl GdpGraph {
    /// Loads the block `b` of a model with `hp` on `vk`, with a zero state.
    ///
    /// # Errors
    /// [`VkError`] for a device without double precision, a shape the shaders do not take (S27-R031) or a device failure.
    pub fn new(vk: Vulkan, b: &GdpBlock<'_>, hp: &NemoChonkHparams) -> Result<Self, VkError> {
        let (h, dk, dv, e) = (hp.gdp_heads, hp.gdp_dk, hp.gdp_dv, hp.n_embd);
        let kernel = hp.conv_kernel;
        if !vk.float64() {
            return Err(VkError::new(
                "the GDP graph needs double precision in shaders".into(),
            ));
        }
        if dk > WIDTH_MAX || dv > WIDTH_MAX {
            return Err(VkError::new(format!(
                "state width {dk} or value width {dv} above {WIDTH_MAX}"
            )));
        }
        if !(h * dv).is_multiple_of(32) || !e.is_multiple_of(32) {
            return Err(VkError::new(format!(
                "heads x value width {} or embedding width {e} is not a multiple of 32",
                h * dv
            )));
        }
        let cd = hp.conv_dim();
        if b.conv.len() != kernel * cd
            || b.a.len() != h
            || b.dt_b.len() != h
            || b.norm.len() != h * dv
        {
            return Err(VkError::new("GDP vectors of another shape".into()));
        }
        let proj = [
            matrix(&vk, b.q, h * dk, e, "q")?,
            matrix(&vk, b.k, h * dk * R, e, "k")?,
            matrix(&vk, b.v, h * dv * R, e, "v")?,
            matrix(&vk, b.beta, h * R, e, "beta")?,
            matrix(&vk, b.alpha, h, e, "alpha")?,
            matrix(&vk, b.gate, h * dv, e, "gate")?,
        ];
        let o = matrix(&vk, b.o, e, h * dv, "o")?;
        let pipes = Pipes {
            matvec: vk.pipeline(code("matvec_q8_0_exact")?, 4, 8, None)?,
            conv: vk.pipeline(code("gdp_conv")?, 6, 28, None)?,
            norm: vk.pipeline(code("gdp_norm")?, 2, 20, None)?,
            gates: vk.pipeline(code("gdp_gates")?, 5, 12, None)?,
            delta: vk.pipeline(code("gdp_delta")?, 4, 20, None)?,
            head: vk.pipeline(code("gdp_head")?, 4, 12, None)?,
            quant: vk.pipeline(code("gdp_quant")?, 3, 4, None)?,
        };
        let t = BATCH_MAX;
        let floats_of = |n: usize| vk.buffer((n * 4) as u64);
        let mut ys = Vec::with_capacity(proj.len());
        for m in &proj {
            ys.push(floats_of(t * m.rows)?);
        }
        let proj_y: [Buffer; 6] = ys
            .try_into()
            .map_err(|_| VkError::new("six projections".into()))?;
        let mut g = Self {
            conv_w: filled(&vk, b.conv)?,
            sa: filled(&vk, b.a)?,
            dt_b: filled(&vk, b.dt_b)?,
            norm_w: filled(&vk, b.norm)?,
            state: floats_of(h * dv * dk)?,
            hist: floats_of((kernel - 1) * cd)?,
            hist_next: floats_of((kernel - 1) * cd)?,
            // 8 words and one scale per block of 32
            x_q: floats_of(t * e / 4)?,
            x_d: floats_of(t * e / 32)?,
            proj_y,
            mixed: floats_of(t * cd)?,
            inputs: floats_of(t * cd)?,
            gates: floats_of(t * (h * R + h))?,
            delta: floats_of(t * h * dv)?,
            normed: floats_of(t * h * dv)?,
            o_q: floats_of(t * h * dv / 4)?,
            o_d: floats_of(t * h * dv / 32)?,
            out: floats_of(t * e)?,
            pipes,
            proj,
            o,
            h,
            dk,
            dv,
            e,
            kernel,
            eps: hp.eps,
            decay_min: hp.decay_min,
            n: 0,
            vk,
        };
        g.set_state(&LinearState {
            conv: vec![0.0; (kernel - 1) * cd],
            s: vec![0.0; h * dv * dk],
        })?;
        Ok(g)
    }

    fn conv_dim(&self) -> usize {
        self.h * (self.dk + R * (self.dk + self.dv))
    }

    /// Puts a CPU engine's state on the card (S27-R030).
    ///
    /// # Errors
    /// [`VkError`] for a state of another shape or a device failure.
    pub fn set_state(&mut self, st: &LinearState) -> Result<(), VkError> {
        if st.s.len() != self.h * self.dv * self.dk
            || st.conv.len() != (self.kernel - 1) * self.conv_dim()
        {
            return Err(VkError::new("a GDP state of another shape".into()));
        }
        self.vk.upload(&self.state, &bytes(&st.s))?;
        self.vk.upload(&self.hist, &bytes(&st.conv))
    }

    /// The card's state as the CPU engine holds it.
    ///
    /// # Errors
    /// [`VkError`] on a device failure.
    pub fn state(&self) -> Result<LinearState, VkError> {
        let s = self
            .vk
            .download(&self.state, (self.h * self.dv * self.dk * 4) as u64)?;
        let conv = self
            .vk
            .download(&self.hist, ((self.kernel - 1) * self.conv_dim() * 4) as u64)?;
        Ok(LinearState {
            conv: floats(&conv),
            s: floats(&s),
        })
    }

    /// An intermediate buffer of the last [`Self::run`].
    ///
    /// # Errors
    /// [`VkError`] before a run or on a device failure.
    pub fn intermediate(&self, stage: Stage) -> Result<Vec<f32>, VkError> {
        if self.n == 0 {
            return Err(VkError::new("nothing has run".into()));
        }
        let (h, dv, cd) = (self.h, self.dv, self.conv_dim());
        let (b, each) = match stage {
            Stage::Mixed => (&self.mixed, cd),
            Stage::Inputs => (&self.inputs, cd),
            Stage::Gates => (&self.gates, h * R + h),
            Stage::Delta => (&self.delta, h * dv),
            Stage::Normed => (&self.normed, h * dv),
        };
        Ok(floats(&self.vk.download(b, (self.n * each * 4) as u64)?))
    }

    /// The mixer on `cur` (`n` rows of `n_embd`, `1 <= n <= 32`): `n` rows of `n_embd`, and the state advances.
    ///
    /// # Errors
    /// [`VkError`] for another input length or a device failure; after one the state is not to be trusted.
    pub fn run(&mut self, cur: &[f32]) -> Result<Vec<f32>, VkError> {
        let n = cur.len() / self.e;
        if n == 0 || n > BATCH_MAX || n * self.e != cur.len() {
            return Err(VkError::new(format!(
                "{} values are not 1 to {BATCH_MAX} rows of {}",
                cur.len(),
                self.e
            )));
        }
        let mut d = vec![0f32; cur.len() / 32];
        let mut q = vec![0u8; cur.len()];
        quantize_q8_0(cur, &mut d, &mut q);
        self.vk.upload(&self.x_q, &q)?;
        self.vk.upload(&self.x_d, &bytes(&d))?;
        let mut rec = self.vk.record()?;
        let done = self.record(&mut rec, n).and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done?;
        self.n = n;
        Ok(floats(
            &self.vk.download(&self.out, (n * self.e * 4) as u64)?,
        ))
    }

    fn product(
        &self,
        rec: &mut Recorder,
        m: &Mat,
        x: (&Buffer, &Buffer),
        y: &Buffer,
        n: usize,
    ) -> Result<(), VkError> {
        self.vk.dispatch(
            rec,
            &self.pipes.matvec,
            &[
                Bind::all(&m.w),
                Bind::all(x.0),
                Bind::all(x.1),
                Bind::all(y),
            ],
            &push(&[word(m.rows)?, word(m.cols / 32)?]),
            [word(m.rows.div_ceil(64))?, word(n)?, 1],
        )
    }

    fn record(&self, rec: &mut Recorder, n: usize) -> Result<(), VkError> {
        let vk = &self.vk;
        let (h, dk, dv, cd) = (self.h, self.dk, self.dv, self.conv_dim());
        let all = Bind::all;
        for (m, y) in self.proj.iter().zip(&self.proj_y) {
            self.product(rec, m, (&self.x_q, &self.x_d), y, n)?;
        }
        vk.barrier(rec);
        let [q, k, v, beta, alpha, gate] = &self.proj_y;
        let past = self.kernel - 1;
        for (mode, out, rows) in [(0, &self.mixed, n), (1, &self.hist_next, past)] {
            vk.dispatch(
                rec,
                &self.pipes.conv,
                &[
                    all(q),
                    all(k),
                    all(v),
                    all(&self.hist),
                    all(&self.conv_w),
                    all(out),
                ],
                &push(&[
                    word(cd)?,
                    word(self.kernel)?,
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
            &self.pipes.gates,
            &[
                all(beta),
                all(alpha),
                all(&self.dt_b),
                all(&self.sa),
                all(&self.gates),
            ],
            &push(&[word(h)?, word(R)?, self.decay_min.to_bits()]),
            [word((h * R + h).div_ceil(64))?, word(n)?, 1],
        )?;
        vk.barrier(rec);
        vk.copy_range(
            rec,
            all(&self.hist_next),
            all(&self.hist),
            (past * cd * 4) as u64,
        );
        let groups = h * (1 + R);
        #[allow(clippy::cast_precision_loss)]
        let width = dk as f32;
        let (eps_n, tail) = (L2_EPS / width, 1.0 / width.sqrt());
        vk.dispatch(
            rec,
            &self.pipes.norm,
            &[all(&self.mixed), all(&self.inputs)],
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
            &self.pipes.delta,
            &[
                all(&self.state),
                all(&self.inputs),
                all(&self.gates),
                all(&self.delta),
            ],
            // `tail` is also the read's scale, 1 / sqrt(dk)
            &push(&[word(h)?, word(dk)?, word(dv)?, word(n)?, tail.to_bits()]),
            [word((h * dv).div_ceil(64))?, 1, 1],
        )?;
        vk.barrier(rec);
        vk.dispatch(
            rec,
            &self.pipes.head,
            &[
                all(&self.delta),
                all(gate),
                all(&self.norm_w),
                all(&self.normed),
            ],
            &push(&[word(h)?, word(dv)?, self.eps.to_bits()]),
            [word(h)?, word(n)?, 1],
        )?;
        vk.barrier(rec);
        let blocks = n * h * dv / 32;
        vk.dispatch(
            rec,
            &self.pipes.quant,
            &[all(&self.normed), all(&self.o_q), all(&self.o_d)],
            &push(&[word(blocks)?]),
            [word(blocks.div_ceil(64))?, 1, 1],
        )?;
        vk.barrier(rec);
        self.product(rec, &self.o, (&self.o_q, &self.o_d), &self.out, n)?;
        vk.barrier(rec);
        vk.finish(rec)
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
