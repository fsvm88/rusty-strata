//! One dense qwen3moe-style transformer layer on the device (spec S19-R009): GQA attention with per-head QK norm and NEOX
//! rope, then a dense SwiGLU feed-forward, with the device KV cache. The whole layer for one token is one [`Graph`]
//! and one submission; the host writes the input, the rope table and the token uniform, then reads the output once.

use strata_engine::linear::Matrix;

use crate::act::Acts;
use crate::attn::{AttnDevice, attention};
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Graph, Timer};
use crate::kquant::{LayerKinds, WeightKind};
use crate::ops::{Ops, rope_table};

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
        if !(self.eps > 0.0 && self.rope_base > 0.0) {
            return bad("eps and rope_base must be positive");
        }
        Ok(())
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

fn check_matrix(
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

fn check_len(name: &str, got: usize, want: usize) -> Result<(), GpuError> {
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

/// Buffers behind [`LayerTrace`], in the same order.
struct TraceBufs {
    h1: wgpu::Buffer,
    q_raw: wgpu::Buffer,
    k_raw: wgpu::Buffer,
    qn: wgpu::Buffer,
    kn: wgpu::Buffer,
    q_rot: wgpu::Buffer,
    att: wgpu::Buffer,
    att_o: wgpu::Buffer,
    x1: wgpu::Buffer,
    h2: wgpu::Buffer,
    act: wgpu::Buffer,
    ffn_o: wgpu::Buffer,
}

/// The per-token buffers a layer's graph reads and writes at its ends: the input, the token uniform, the rope table,
/// the output, and the staging buffer for the one readback.
pub(crate) struct TokenIo {
    pub x_in: wgpu::Buffer,
    pub tok: wgpu::Buffer,
    pub cs: wgpu::Buffer,
    pub x_out: wgpu::Buffer,
    pub staging: wgpu::Buffer,
}

/// Runs one token through `graph` for a layer of shape `s` at position `pos` (S19-R001): writes the input, the token
/// uniform and the rope table, submits the graph with the output copy, and reads the output back. The caller checks
/// the position and advances it.
pub(crate) fn run_token(
    gpu: &Gpu,
    graph: &Graph,
    s: &LayerShape,
    io: &TokenIo,
    pos: usize,
    x: &[f32],
) -> Result<Vec<f32>, GpuError> {
    let (e, hd) = (s.n_embd, s.head_dim);
    let p = pos as u32;
    gpu.write(&io.x_in, &f32_bytes(x));
    gpu.write(
        &io.tok,
        &[p, p + 1, 0, 0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    gpu.write(&io.cs, &f32_bytes(&rope_table(hd, p, s.rope_base)));
    graph.execute(gpu, Some((&io.x_out, &io.staging, (e * 4) as u64)));
    gpu.map_read_f32(&io.staging, e)
}

/// A device-resident layer: weights, KV cache, scratch, and the token graph.
pub struct DenseLayer {
    shape: LayerShape,
    graph: Graph,
    timer: Option<Timer>,
    io: TokenIo,
    kc: wgpu::Buffer,
    vc: wgpu::Buffer,
    trace: TraceBufs,
    pos: usize,
    last_timed: Option<f64>,
}

impl DenseLayer {
    /// Uploads the weights and builds the token graph. The weight and scratch buffers are owned by the graph's bind
    /// groups and by this struct; dropping the layer releases them.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape or a weight that does not fit (checked before any upload).
    pub fn new(ops: &Ops, shape: LayerShape, w: &LayerWeights) -> Result<Self, GpuError> {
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
        check_len("q_norm", w.q_norm.len(), hd)?;
        check_len("k_norm", w.k_norm.len(), hd)?;
        check_len("ffn_norm", w.ffn_norm.len(), e)?;
        let k = w.kinds;
        check_matrix("q", w.q, qdim, e, k.attn.q)?;
        check_matrix("k", w.k, kvdim, e, k.attn.k)?;
        check_matrix("v", w.v, kvdim, e, k.attn.v)?;
        check_matrix("o", w.o, e, qdim, k.attn.o)?;
        check_matrix("gate", w.gate, f, e, k.gate)?;
        check_matrix("up", w.up, f, e, k.up)?;
        check_matrix("down", w.down, e, f, k.down)?;

        let gpu = ops.gpu();
        let st = |bytes: usize| {
            gpu.storage_zeroed(
                bytes as u64,
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            )
        };
        let gain = |g: &[f32]| gpu.upload(&f32_bytes(g));
        let adev = AttnDevice {
            attn_norm: gain(w.attn_norm),
            q_norm: gain(w.q_norm),
            k_norm: gain(w.k_norm),
            wq: gpu.upload(w.q),
            wk: gpu.upload(w.k),
            wv: gpu.upload(w.v),
            wo: gpu.upload(w.o),
            kinds: k.attn,
        };
        let ffn_norm = gain(w.ffn_norm);
        let (wgate, wup, wdown) = (gpu.upload(w.gate), gpu.upload(w.up), gpu.upload(w.down));

        let a = attention(gpu, ops, &shape, &adev);
        let eps = shape.eps;
        let mut g = Graph::new();
        for step in a.steps {
            g.push(step);
        }
        let h2 = st(e * 4);
        let gate = st(f * 4);
        let up = st(f * 4);
        let act = st(f * 4);
        let ffn_o = st(e * 4);
        let x_out = st(e * 4);
        let tok_bufs = (a.x_in.clone(), a.tok.clone(), a.cs.clone());
        let h2_acts = Acts::new(gpu, e, &[k.gate.act(), k.up.act()]);
        let act_acts = Acts::new(gpu, f, &[k.down.act()]);
        g.push(ops.rmsnorm(&a.x1, &ffn_norm, &h2, e as u32, 1, eps));
        for step in h2_acts.steps(ops, &h2) {
            g.push(step);
        }
        let (qa_g, da_g) = h2_acts.get(k.gate.act());
        let (qa_u, da_u) = h2_acts.get(k.up.act());
        g.push(ops.matvec_kind(k.gate, &wgate, qa_g, da_g, &gate, f as u32, e as u32));
        g.push(ops.matvec_kind(k.up, &wup, qa_u, da_u, &up, f as u32, e as u32));
        g.push(ops.silu_mul(&gate, &up, &act, f as u32));
        for step in act_acts.steps(ops, &act) {
            g.push(step);
        }
        let (qa_d, da_d) = act_acts.get(k.down.act());
        g.push(ops.matvec_kind(k.down, &wdown, qa_d, da_d, &ffn_o, e as u32, f as u32));
        g.push(ops.add(&a.x1, &ffn_o, &x_out, e as u32));

        let trace = TraceBufs {
            h1: a.h1.clone(),
            q_raw: a.q_raw.clone(),
            k_raw: a.k_raw.clone(),
            qn: a.qn.clone(),
            kn: a.kn.clone(),
            q_rot: a.q_rot.clone(),
            att: a.att.clone(),
            att_o: a.att_o.clone(),
            x1: a.x1.clone(),
            h2: h2.clone(),
            act: act.clone(),
            ffn_o: ffn_o.clone(),
        };
        let staging = gpu.staging((e * 4) as u64);
        let (x_in, tok, cs) = tok_bufs;
        let io = TokenIo {
            x_in,
            tok,
            cs,
            x_out,
            staging,
        };
        Ok(Self {
            shape,
            graph: g,
            timer: Timer::new(gpu),
            io,
            kc: a.kc,
            vc: a.vc,
            trace,
            pos: 0,
            last_timed: None,
        })
    }

    /// The shape this layer was built for.
    #[must_use]
    pub fn shape(&self) -> &LayerShape {
        &self.shape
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
        2 * self.shape.max_ctx * self.shape.n_kv_head * self.shape.head_dim * 4
    }

    /// Runs one token through the layer and returns its output (`n_embd` values). One submission, one readback.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a wrong input length or a full context (never wraps); [`GpuError::Map`] or
    /// [`GpuError::Device`] from the readback.
    pub fn forward(&mut self, gpu: &Gpu, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        let e = self.shape.n_embd;
        if x.len() != e {
            return Err(GpuError::Shape(format!(
                "input has {} values, want {e}",
                x.len()
            )));
        }
        if self.pos >= self.shape.max_ctx {
            return Err(GpuError::Shape(format!(
                "context full: position {} of {}",
                self.pos, self.shape.max_ctx
            )));
        }
        let out = run_token(gpu, &self.graph, &self.shape, &self.io, self.pos, x)?;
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
        let (e, hd, nh, nkv, f) = (
            self.shape.n_embd,
            self.shape.head_dim,
            self.shape.n_head,
            self.shape.n_kv_head,
            self.shape.ffn,
        );
        let t = &self.trace;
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
        let n = cells * self.shape.n_kv_head * self.shape.head_dim;
        Ok((
            gpu.download_f32(&self.kc, n)?,
            gpu.download_f32(&self.vc, n)?,
        ))
    }
}
