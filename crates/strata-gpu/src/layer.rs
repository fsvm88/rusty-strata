//! One dense qwen3moe-style transformer layer on the device (spec S19-R009): GQA attention with per-head QK norm and NEOX
//! rope, then a dense SwiGLU feed-forward, with the device KV cache. [`DenseDev`] is the layer's device state and its
//! dispatches (used by [`crate::Stack`] too); [`DenseLayer`] is the single-layer harness the tests use: one graph, one
//! submission and one readback per token, with its own arena.

use strata_engine::linear::Matrix;

use crate::attn::{
    AttnDevice, KvCache, bias_buffer, push_attention, push_attention_chunk, push_attention_out,
    push_attention_proj,
};
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Graph, Timer};
use crate::kquant::{LayerKinds, WeightKind};
use crate::ops::{Ops, RopeStyle, rope_table};
use crate::scratch::{Input, Scratch, ScratchDims};

/// Shape of one layer (spec S19-R009). `ffn` is the dense feed-forward width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerShape {
    /// Model width.
    pub n_embd: usize,
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads.
    pub n_kv_head: usize,
    /// Head dimension (rotated in full, S19-R006).
    pub head_dim: usize,
    /// Feed-forward width.
    pub ffn: usize,
    /// KV cache capacity in cells.
    pub max_ctx: usize,
    /// RMS norm epsilon.
    pub eps: f32,
    /// RoPE frequency base.
    pub rope_base: f32,
    /// The attention variant (S19-R052). The default is the qwen3moe form: NEOX rope with QK-norm.
    pub arch: AttnArch,
}

/// The attention variant of a layer (S19-R052): the rope pairing, and whether the query and key rows of each head are
/// normalised before rope (qwen3moe) or go straight to rope (qwen2moe, mixtral).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnArch {
    /// NEOX (qwen3moe, qwen2moe) or NORM (mixtral) pairing.
    pub rope: RopeStyle,
    /// Whether the per-head RMS QK-norm runs (`q_norm`/`k_norm` are then required).
    pub qk_norm: bool,
}

impl Default for AttnArch {
    fn default() -> Self {
        Self {
            rope: RopeStyle::Neox,
            qk_norm: true,
        }
    }
}

/// The optional QKV biases of a layer (S19-R052). An empty slice means the bias is absent. Each is `n_head * head_dim`
/// (`q`) or `n_kv_head * head_dim` (`k`, `v`) values.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AttnBias<'a> {
    /// Query bias.
    pub q: &'a [f32],
    /// Key bias.
    pub k: &'a [f32],
    /// Value bias.
    pub v: &'a [f32],
}

impl LayerShape {
    /// Checks the shape against what the G1 ops support.
    ///
    /// # Errors
    /// [`GpuError::Shape`] naming the first violated constraint.
    pub fn validate(&self) -> Result<(), GpuError> {
        let bad = |m: &str| Err(GpuError::Shape(m.to_owned()));
        if self.n_embd == 0
            || self.n_head == 0
            || self.n_kv_head == 0
            || self.ffn == 0
            || self.max_ctx == 0
        {
            return bad("every dimension must be positive");
        }
        if !self.n_embd.is_multiple_of(32)
            || !(self.n_head * self.head_dim).is_multiple_of(32)
            || !self.ffn.is_multiple_of(32)
        {
            return bad("n_embd, n_head * head_dim and ffn must be multiples of 32 (Q8_0 blocks)");
        }
        if !self.head_dim.is_multiple_of(2) || self.head_dim > 256 {
            return bad("head_dim must be even and at most 256");
        }
        if !self.n_head.is_multiple_of(self.n_kv_head) {
            return bad("n_head must be a multiple of n_kv_head");
        }
        // several kernels use the head count directly as a workgroup-grid dimension (wgpu's limit is 65535)
        if self.n_head > 65535 || self.n_kv_head > 65535 {
            return bad("n_head and n_kv_head must be at most 65535");
        }
        if !(self.eps > 0.0 && self.rope_base > 0.0) {
            return bad("eps and rope_base must be positive");
        }
        Ok(())
    }

    /// The arena sizes of this layer alone (S19-R039).
    #[must_use]
    pub(crate) fn scratch_dims(&self) -> ScratchDims {
        ScratchDims {
            e: self.n_embd,
            qdim: self.n_head * self.head_dim,
            kvdim: self.n_kv_head * self.head_dim,
            hd: self.head_dim,
            nh: self.n_head,
            mc: self.max_ctx,
            ffn: self.ffn,
            down: self.n_embd,
            ne: 0,
            m: 0,
        }
    }
}

/// The weights of one layer: norm gains in f32, and each matrix as raw GGUF bytes of its kind (`kinds`, S19-R029;
/// rows of `cols` values, shape given by the layer shape). `q`, `k`, `v`: `[n_head * hd, n_embd]`, `[n_kv * hd, n_embd]`,
/// `[n_kv * hd, n_embd]`; `o`: `[n_embd, n_head * hd]`; `gate`, `up`: `[ffn, n_embd]`; `down`: `[n_embd, ffn]`.
#[derive(Clone, Copy)]
pub struct LayerWeights<'a> {
    /// The weight kind of each matrix.
    pub kinds: LayerKinds,
    /// Attention input norm gain `[n_embd]`.
    pub attn_norm: &'a [f32],
    /// Optional QKV biases (empty slices are absent).
    pub bias: AttnBias<'a>,
    /// Per-head query norm gain `[head_dim]`.
    pub q_norm: &'a [f32],
    /// Per-head key norm gain `[head_dim]`.
    pub k_norm: &'a [f32],
    /// Feed-forward input norm gain `[n_embd]`.
    pub ffn_norm: &'a [f32],
    /// Query projection (bytes of `kinds.attn.q`).
    pub q: &'a [u8],
    /// Key projection (bytes of `kinds.attn.k`).
    pub k: &'a [u8],
    /// Value projection (bytes of `kinds.attn.v`).
    pub v: &'a [u8],
    /// Output projection (bytes of `kinds.attn.o`).
    pub o: &'a [u8],
    /// Feed-forward gate projection (bytes of `kinds.gate`).
    pub gate: &'a [u8],
    /// Feed-forward up projection (bytes of `kinds.up`).
    pub up: &'a [u8],
    /// Feed-forward down projection (bytes of `kinds.down`).
    pub down: &'a [u8],
}

pub(crate) fn check_matrix(
    name: &str,
    data: &[u8],
    rows: usize,
    cols: usize,
    kind: WeightKind,
) -> Result<(), GpuError> {
    kind.check_cols(cols, name)?;
    Matrix::new(data, kind.ggml(), rows, cols)
        .map(|_| ())
        .map_err(|e| GpuError::Shape(format!("{name}: {e}")))
}

/// The optional biases must be absent or of the projection widths (S19-R052).
pub(crate) fn check_bias(b: &AttnBias, qdim: usize, kvdim: usize) -> Result<(), GpuError> {
    for (name, v, want) in [
        ("bias q", b.q, qdim),
        ("bias k", b.k, kvdim),
        ("bias v", b.v, kvdim),
    ] {
        if !v.is_empty() {
            check_len(name, v.len(), want)?;
        }
    }
    Ok(())
}

pub(crate) fn check_len(name: &str, got: usize, want: usize) -> Result<(), GpuError> {
    if got == want {
        Ok(())
    } else {
        Err(GpuError::Shape(format!(
            "{name} has {got} values, want {want}"
        )))
    }
}

/// The intermediate activations of the last token, read back for tests and debugging (an extra submission per
/// buffer; not on the production path). Names follow the stages of spec S19-R009.
#[derive(Clone, Debug, Default)]
pub struct LayerTrace {
    /// Attention input after RMS norm `[n_embd]`.
    pub h1: Vec<f32>,
    /// Raw query projection `[n_head * head_dim]`.
    pub q_raw: Vec<f32>,
    /// Raw key projection `[n_kv * head_dim]`.
    pub k_raw: Vec<f32>,
    /// Query after per-head norm, before rope.
    pub qn: Vec<f32>,
    /// Key after per-head norm, before rope.
    pub kn: Vec<f32>,
    /// Query after rope (the attention input).
    pub q_rot: Vec<f32>,
    /// Attention output before the output projection.
    pub att: Vec<f32>,
    /// Output projection (attention branch, before the residual).
    pub att_o: Vec<f32>,
    /// Residual after attention `[n_embd]`.
    pub x1: Vec<f32>,
    /// FFN input after RMS norm `[n_embd]`.
    pub h2: Vec<f32>,
    /// SwiGLU activation `[ffn]`.
    pub act: Vec<f32>,
    /// Down projection (FFN branch, before the residual).
    pub ffn_o: Vec<f32>,
}

/// Writes the per-token inputs of the arena for position `pos`: the rope table and the token uniform `{pos, n_cells}`.
pub(crate) fn write_token(
    gpu: &Gpu,
    sc: &Scratch,
    pos: usize,
    hd: usize,
    rope_base: f32,
    slots: usize,
) {
    let p = pos as u32;
    let _ = slots;
    gpu.write(
        &sc.tok,
        &[p, p + 1, 0, 0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    gpu.write(&sc.cs, &f32_bytes(&rope_table(hd, p, rope_base)));
}

/// The residual buffers one token reads and writes, and the staging buffer of its readback.
pub(crate) struct Readout<'a> {
    /// The input residual.
    pub x_in: &'a wgpu::Buffer,
    /// The output residual, copied out after the graph.
    pub x_out: &'a wgpu::Buffer,
    /// The mappable copy of `x_out`.
    pub staging: &'a wgpu::Buffer,
}

/// Runs one token through `graph` (S19-R001): writes the input and the token inputs, submits the graph with the copy of
/// the output into the staging buffer, and reads the output back. The caller checks the position and advances it.
pub(crate) fn run_token(
    gpu: &Gpu,
    graph: &Graph,
    sc: &Scratch,
    s: &LayerShape,
    io: &Readout,
    pos: usize,
    x: &[f32],
) -> Result<Vec<f32>, GpuError> {
    let e = s.n_embd;
    gpu.check()?;
    gpu.write(io.x_in, &f32_bytes(x));
    write_token(gpu, sc, pos, s.head_dim, s.rope_base, s.max_ctx);
    graph.execute(gpu, Some((io.x_out, io.staging, (e * 4) as u64)))?;
    gpu.map_read_f32(io.staging, e)
}

/// The device state of one dense layer: weights, KV cache, the residual input and output, and its dispatches.
pub(crate) struct DenseDev {
    pub shape: LayerShape,
    attn: AttnDevice,
    pub cache: KvCache,
    ffn_norm: wgpu::Buffer,
    wgate: wgpu::Buffer,
    wup: wgpu::Buffer,
    wdown: wgpu::Buffer,
    kinds: LayerKinds,
    /// The residual this layer reads (the token input, or the previous layer's output).
    pub x_in: wgpu::Buffer,
    /// The residual this layer writes.
    pub x_out: wgpu::Buffer,
    /// Raw GGUF bytes of the weights, as uploaded (f32 gains included).
    pub weight_bytes: u64,
}

impl DenseDev {
    /// Checks the shape and every weight (before any upload), uploads them, and allocates the KV cache and the output.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape or weight that does not fit; the arena's allocation errors otherwise.
    pub fn new(
        gpu: &Gpu,
        shape: LayerShape,
        w: &LayerWeights,
        x_in: wgpu::Buffer,
        kv_window: Option<usize>,
    ) -> Result<Self, GpuError> {
        shape.validate()?;
        let (e, hd, nh, nkv, f) = (
            shape.n_embd,
            shape.head_dim,
            shape.n_head,
            shape.n_kv_head,
            shape.ffn,
        );
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        check_len("attn_norm", w.attn_norm.len(), e)?;
        if shape.arch.qk_norm {
            check_len("q_norm", w.q_norm.len(), hd)?;
            check_len("k_norm", w.k_norm.len(), hd)?;
        }
        check_bias(&w.bias, qdim, kvdim)?;
        check_len("ffn_norm", w.ffn_norm.len(), e)?;
        let k = w.kinds;
        check_matrix("q", w.q, qdim, e, k.attn.q)?;
        check_matrix("k", w.k, kvdim, e, k.attn.k)?;
        check_matrix("v", w.v, kvdim, e, k.attn.v)?;
        check_matrix("o", w.o, e, qdim, k.attn.o)?;
        check_matrix("gate", w.gate, f, e, k.gate)?;
        check_matrix("up", w.up, f, e, k.up)?;
        check_matrix("down", w.down, e, f, k.down)?;

        let gain = |g: &[f32]| gpu.upload(&f32_bytes(g));
        let weight_bytes = (w.q.len()
            + w.k.len()
            + w.v.len()
            + w.o.len()
            + w.gate.len()
            + w.up.len()
            + w.down.len()
            + 4 * (w.attn_norm.len() + w.q_norm.len() + w.k_norm.len() + w.ffn_norm.len()))
            as u64;
        let attn = AttnDevice {
            bq: bias_buffer(gpu, w.bias.q),
            bk: bias_buffer(gpu, w.bias.k),
            bv: bias_buffer(gpu, w.bias.v),
            attn_norm: gain(w.attn_norm),
            q_norm: gain(w.q_norm),
            k_norm: gain(w.k_norm),
            wq: gpu.upload(w.q),
            wk: gpu.upload(w.k),
            wv: gpu.upload(w.v),
            wo: gpu.upload(w.o),
            kinds: k.attn,
        };
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        Ok(Self {
            shape,
            attn,
            cache: KvCache::new(gpu, &shape, kv_window)?,
            ffn_norm: gain(w.ffn_norm),
            wgate: gpu.upload(w.gate),
            wup: gpu.upload(w.up),
            wdown: gpu.upload(w.down),
            kinds: k,
            x_in,
            x_out: gpu.buffer((e * 4) as u64, usage)?,
            weight_bytes,
        })
    }

    /// Appends this layer's dispatches (attention, then the dense FFN) to `g`, with the arena `sc`.
    pub fn push(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        push_attention(ops, g, &self.shape, &self.attn, sc, &self.x_in, &self.cache);
        self.push_ffn(ops, g, sc);
    }

    /// The residency-window `pre` graph (S07-R005): the attention projections and the token's K/V into the ring, with the
    /// queries left in the arena for the streamed attention the `Stack` drives.
    pub fn push_windowed_pre(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        push_attention_proj(
            ops,
            g,
            &self.shape,
            &self.attn,
            sc,
            &self.x_in,
            &self.cache,
            Some(self.cache.slots()),
        );
    }

    /// The residency-window `post` graph (S07-R005): the output projection and residual on the `sc.att` the stream
    /// filled, then the dense FFN.
    pub fn push_windowed_post(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        push_attention_out(ops, g, &self.shape, &self.attn, sc, &self.x_in);
        self.push_ffn(ops, g, sc);
    }

    /// The dense FFN, on the `sc.x1` the attention left.
    fn push_ffn(&self, ops: &Ops, g: &mut Graph, sc: &Scratch) {
        let s = &self.shape;
        let (e, f, k) = (s.n_embd, s.ffn, self.kinds);
        g.push(ops.rmsnorm(&sc.x1, &self.ffn_norm, &sc.h2, e as u32, 1, s.eps));
        sc.quantise(ops, g, Input::H2, &[k.gate.act(), k.up.act()], &sc.h2, e);
        let (qa_g, da_g) = sc.quant(Input::H2, k.gate.act());
        let (qa_u, da_u) = sc.quant(Input::H2, k.up.act());
        g.push(ops.matvec_kind(
            k.gate,
            &self.wgate,
            qa_g,
            da_g,
            &sc.gate,
            f as u32,
            e as u32,
        ));
        g.push(ops.matvec_kind(k.up, &self.wup, qa_u, da_u, &sc.up, f as u32, e as u32));
        g.push(ops.silu_mul(&sc.gate, &sc.up, &sc.act, f as u32));
        sc.quantise(ops, g, Input::Act, &[k.down.act()], &sc.act, f);
        let (qa_d, da_d) = sc.quant(Input::Act, k.down.act());
        g.push(ops.matvec_kind(
            k.down,
            &self.wdown,
            qa_d,
            da_d,
            &sc.ffn_o,
            e as u32,
            f as u32,
        ));
        g.push(ops.add(&sc.x1, &sc.ffn_o, &self.x_out, e as u32));
    }

    /// Appends this layer's chunk dispatches (S19-R108) for `t` tokens at `run.pos0`: the attention half via
    /// [`push_attention_chunk`], then the dense FFN with the projections tiled over the chunk. `x_in` and `x_out` are
    /// the chunk's `[t][n_embd]` residuals. The per-token arithmetic is [`DenseDev::push`]'s.
    ///
    /// # Errors
    /// [`GpuError::Shape`] from the tiled matvecs when `t` is outside `1..=KQ_MAX_T`.
    #[allow(clippy::too_many_arguments)]
    pub fn push_chunk(
        &self,
        ops: &Ops,
        g: &mut Graph,
        sc: &Scratch,
        x_in: &wgpu::Buffer,
        x_out: &wgpu::Buffer,
        run: &wgpu::Buffer,
        t: usize,
    ) -> Result<(), GpuError> {
        let s = &self.shape;
        let (e, f, k) = (s.n_embd, s.ffn, self.kinds);
        let t32 = t as u32;
        push_attention_chunk(ops, g, s, &self.attn, sc, x_in, &self.cache, run, t)?;
        g.push(ops.rmsnorm(&sc.x1, &self.ffn_norm, &sc.h2, e as u32, t32, s.eps));
        sc.quantise(
            ops,
            g,
            Input::H2,
            &[k.gate.act(), k.up.act()],
            &sc.h2,
            t * e,
        );
        let (qa_g, da_g) = sc.quant(Input::H2, k.gate.act());
        let (qa_u, da_u) = sc.quant(Input::H2, k.up.act());
        g.push(ops.matvec_kind_t(
            k.gate,
            &self.wgate,
            qa_g,
            da_g,
            &sc.gate,
            f as u32,
            e as u32,
            t32,
        )?);
        g.push(ops.matvec_kind_t(k.up, &self.wup, qa_u, da_u, &sc.up, f as u32, e as u32, t32)?);
        g.push(ops.silu_mul(&sc.gate, &sc.up, &sc.act, (t * f) as u32));
        sc.quantise(ops, g, Input::Act, &[k.down.act()], &sc.act, t * f);
        let (qa_d, da_d) = sc.quant(Input::Act, k.down.act());
        g.push(ops.matvec_kind_t(
            k.down,
            &self.wdown,
            qa_d,
            da_d,
            &sc.ffn_o,
            e as u32,
            f as u32,
            t32,
        )?);
        g.push(ops.add(&sc.x1, &sc.ffn_o, x_out, (t * e) as u32));
        Ok(())
    }
}

/// A device-resident dense layer, run alone: weights, KV cache, arena, and the token graph.
pub struct DenseLayer {
    dev: DenseDev,
    scratch: Scratch,
    graph: Graph,
    timer: Option<Timer>,
    staging: wgpu::Buffer,
    pos: usize,
    last_timed: Option<f64>,
}

impl DenseLayer {
    /// Uploads the weights and builds the token graph. Dropping the layer releases its buffers.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape or a weight that does not fit (checked before any upload); the errors of the
    /// allocations and of wgpu's validation, captured inside the constructor's error scope (S19-R036).
    pub fn new(ops: &Ops, shape: LayerShape, w: &LayerWeights) -> Result<Self, GpuError> {
        let gpu = ops.gpu();
        gpu.scoped("DenseLayer::new", || {
            shape.validate()?;
            let usage = wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST;
            let x_in = gpu.buffer((shape.n_embd * 4) as u64, usage)?;
            let dev = DenseDev::new(gpu, shape, w, x_in, None)?;
            let scratch = Scratch::new(gpu, shape.scratch_dims())?;
            let mut graph = Graph::new();
            dev.push(ops, &mut graph, &scratch);
            let staging = gpu.staging((shape.n_embd * 4) as u64);
            Ok(Self {
                dev,
                scratch,
                graph,
                timer: Timer::new(gpu)?,
                staging,
                pos: 0,
                last_timed: None,
            })
        })
    }

    /// The shape this layer was built for.
    #[must_use]
    pub fn shape(&self) -> &LayerShape {
        &self.dev.shape
    }

    /// Tokens processed so far (the next token's position).
    #[must_use]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Dispatches in the token graph.
    #[must_use]
    pub fn dispatches(&self) -> usize {
        self.graph.len()
    }

    /// Bytes of device KV cache this layer holds (both sides, f32, full capacity).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let s = &self.dev.shape;
        2 * s.max_ctx * s.n_kv_head * s.head_dim * 4
    }

    /// Bytes of this layer's arena (S19-R039): the per-token scratch it holds alone.
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch.bytes()
    }

    /// Raw GGUF bytes of the weights this layer uploaded.
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.dev.weight_bytes
    }

    /// Runs one token through the layer and returns its output (`n_embd` values). One submission, one readback.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a wrong input length or a full context (never wraps); [`GpuError::Map`],
    /// [`GpuError::DeviceLost`] or a stored validation error from the device.
    pub fn forward(&mut self, gpu: &Gpu, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        let e = self.dev.shape.n_embd;
        if x.len() != e {
            return Err(GpuError::Shape(format!(
                "input has {} values, want {e}",
                x.len()
            )));
        }
        if self.pos >= self.dev.shape.max_ctx {
            return Err(GpuError::ContextFull {
                pos: self.pos,
                max: self.dev.shape.max_ctx,
            });
        }
        let io = Readout {
            x_in: &self.dev.x_in,
            x_out: &self.dev.x_out,
            staging: &self.staging,
        };
        let out = run_token(
            gpu,
            &self.graph,
            &self.scratch,
            &self.dev.shape,
            &io,
            self.pos,
            x,
        )?;
        self.pos += 1;
        Ok(out)
    }

    /// GPU time of the last token's graph in nanoseconds (timestamp queries), measured by re-running that token's graph
    /// with the same inputs. The rerun writes the same KV cell with the same values, so the state is unchanged. `None`
    /// without timestamp queries or before the first token.
    ///
    /// # Errors
    /// As [`Graph::execute_timed`].
    pub fn time_last_token(&mut self, gpu: &Gpu) -> Result<Option<f64>, GpuError> {
        let Some(timer) = &self.timer else {
            return Ok(None);
        };
        if self.pos == 0 {
            return Ok(None);
        }
        let ns = self.graph.execute_timed(gpu, timer)?;
        self.last_timed = Some(ns);
        Ok(Some(ns))
    }

    /// The most recent [`DenseLayer::time_last_token`] result.
    #[must_use]
    pub fn last_timed_ns(&self) -> Option<f64> {
        self.last_timed
    }

    /// The intermediate activations of the last token (see [`LayerTrace`]). Test and debug readback: one extra
    /// submission per buffer.
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn trace(&self, gpu: &Gpu) -> Result<LayerTrace, GpuError> {
        let s = &self.dev.shape;
        let (e, hd, nh, nkv, f) = (s.n_embd, s.head_dim, s.n_head, s.n_kv_head, s.ffn);
        let t = &self.scratch;
        let d = |b: &wgpu::Buffer, n: usize| gpu.download_f32(b, n);
        Ok(LayerTrace {
            h1: d(&t.h1, e)?,
            q_raw: d(&t.q_raw, nh * hd)?,
            k_raw: d(&t.k_raw, nkv * hd)?,
            qn: d(&t.qn, nh * hd)?,
            kn: d(&t.kn, nkv * hd)?,
            q_rot: d(&t.q_rot, nh * hd)?,
            att: d(&t.att, nh * hd)?,
            att_o: d(&t.att_o, e)?,
            x1: d(&t.x1, e)?,
            h2: d(&t.h2, e)?,
            act: d(&t.act, f)?,
            ffn_o: d(&t.ffn_o, e)?,
        })
    }

    /// The first `cells` cells of the device KV cache, keys then values, `[cell][n_kv][head_dim]` each. Test-only
    /// readback (an extra submission).
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn kv_host(&self, gpu: &Gpu, cells: usize) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let s = &self.dev.shape;
        let n = cells * s.n_kv_head * s.head_dim;
        Ok((
            gpu.download_f32(&self.dev.cache.kc, n)?,
            gpu.download_f32(&self.dev.cache.vc, n)?,
        ))
    }
}
