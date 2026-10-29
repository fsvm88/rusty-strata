//! One dense qwen3moe-style transformer layer on the device (spec S19-R009): GQA attention with per-head QK norm and NEOX
//! rope, then a dense SwiGLU feed-forward, with the device KV cache. The whole layer for one token is one [`Graph`]
//! and one submission; the host writes the input, the rope table and the token uniform, then reads the output once.

use strata_engine::linear::Matrix;
use strata_gguf::GgmlType;

use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Graph, Timer};
use crate::ops::{AttnBuffers, AttnDims, Ops, rope_table};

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

/// The weights of one layer: norm gains in f32, and each matrix as raw Q8_0 GGUF bytes (rows of `cols` values, shape
/// given by the layer shape). `q`, `k`, `v`: `[n_head * hd, n_embd]`, `[n_kv * hd, n_embd]`, `[n_kv * hd, n_embd]`;
/// `o`: `[n_embd, n_head * hd]`; `gate`, `up`: `[ffn, n_embd]`; `down`: `[n_embd, ffn]`.
#[derive(Clone, Copy)]
pub struct LayerWeights<'a> {
    /// Attention input norm gain `[n_embd]`.
    pub attn_norm: &'a [f32],
    /// Per-head query norm gain `[head_dim]`.
    pub q_norm: &'a [f32],
    /// Per-head key norm gain `[head_dim]`.
    pub k_norm: &'a [f32],
    /// Feed-forward input norm gain `[n_embd]`.
    pub ffn_norm: &'a [f32],
    /// Query projection (Q8_0 bytes).
    pub q: &'a [u8],
    /// Key projection (Q8_0 bytes).
    pub k: &'a [u8],
    /// Value projection (Q8_0 bytes).
    pub v: &'a [u8],
    /// Output projection (Q8_0 bytes).
    pub o: &'a [u8],
    /// Feed-forward gate projection (Q8_0 bytes).
    pub gate: &'a [u8],
    /// Feed-forward up projection (Q8_0 bytes).
    pub up: &'a [u8],
    /// Feed-forward down projection (Q8_0 bytes).
    pub down: &'a [u8],
}

fn check_matrix(name: &str, data: &[u8], rows: usize, cols: usize) -> Result<(), GpuError> {
    Matrix::new(data, GgmlType::Q8_0, rows, cols)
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

/// A device-resident layer: weights, KV cache, scratch, and the token graph.
pub struct DenseLayer {
    shape: LayerShape,
    graph: Graph,
    timer: Option<Timer>,
    tok: wgpu::Buffer,
    cs: wgpu::Buffer,
    x_in: wgpu::Buffer,
    x_out: wgpu::Buffer,
    kc: wgpu::Buffer,
    vc: wgpu::Buffer,
    staging: wgpu::Buffer,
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
        let (e, hd, nh, nkv, f, mc) = (
            shape.n_embd,
            shape.head_dim,
            shape.n_head,
            shape.n_kv_head,
            shape.ffn,
            shape.max_ctx,
        );
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        check_len("attn_norm", w.attn_norm.len(), e)?;
        check_len("q_norm", w.q_norm.len(), hd)?;
        check_len("k_norm", w.k_norm.len(), hd)?;
        check_len("ffn_norm", w.ffn_norm.len(), e)?;
        check_matrix("q", w.q, qdim, e)?;
        check_matrix("k", w.k, kvdim, e)?;
        check_matrix("v", w.v, kvdim, e)?;
        check_matrix("o", w.o, e, qdim)?;
        check_matrix("gate", w.gate, f, e)?;
        check_matrix("up", w.up, f, e)?;
        check_matrix("down", w.down, e, f)?;

        let gpu = ops.gpu();
        let st = |bytes: usize| {
            gpu.storage_zeroed(
                bytes as u64,
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            )
        };
        let gain = |g: &[f32]| gpu.upload(&f32_bytes(g));
        let (attn_norm, q_norm, k_norm, ffn_norm) = (
            gain(w.attn_norm),
            gain(w.q_norm),
            gain(w.k_norm),
            gain(w.ffn_norm),
        );
        let (wq, wk, wv, wo) = (
            gpu.upload(w.q),
            gpu.upload(w.k),
            gpu.upload(w.v),
            gpu.upload(w.o),
        );
        let (wgate, wup, wdown) = (gpu.upload(w.gate), gpu.upload(w.up), gpu.upload(w.down));

        let x_in = st(e * 4);
        let h1 = st(e * 4);
        let qa1 = st(e);
        let da1 = st(e / 32 * 4);
        let q_raw = st(qdim * 4);
        let k_raw = st(kvdim * 4);
        let v_raw = st(kvdim * 4);
        let qn = st(qdim * 4);
        let kn = st(kvdim * 4);
        let q_rot = st(qdim * 4);
        let kc = st(mc * kvdim * 4);
        let vc = st(mc * kvdim * 4);
        let sc = st(nh * mc * 4);
        let att = st(qdim * 4);
        let qa_att = st(qdim);
        let da_att = st(qdim / 32 * 4);
        let att_o = st(e * 4);
        let x1 = st(e * 4);
        let h2 = st(e * 4);
        let qa_h2 = st(e);
        let da_h2 = st(e / 32 * 4);
        let gate = st(f * 4);
        let up = st(f * 4);
        let act = st(f * 4);
        let qa_act = st(f);
        let da_act = st(f / 32 * 4);
        let ffn_o = st(e * 4);
        let x_out = st(e * 4);
        let cs = st(hd * 4);
        let tok = gpu.uniform(&[0, 1, 0, 0]);
        let staging = gpu.staging((e * 4) as u64);

        let dims = AttnDims {
            n_head: nh as u32,
            n_kv: nkv as u32,
            hd: hd as u32,
            max_ctx: mc as u32,
        };
        let eps = shape.eps;
        let mut g = Graph::new();
        g.push(ops.rmsnorm(&x_in, &attn_norm, &h1, e as u32, 1, eps));
        g.push(ops.quantize(&h1, &qa1, &da1, e as u32));
        g.push(ops.matvec(&wq, &qa1, &da1, &q_raw, qdim as u32, e as u32));
        g.push(ops.matvec(&wk, &qa1, &da1, &k_raw, kvdim as u32, e as u32));
        g.push(ops.matvec(&wv, &qa1, &da1, &v_raw, kvdim as u32, e as u32));
        g.push(ops.rmsnorm(&q_raw, &q_norm, &qn, hd as u32, nh as u32, eps));
        g.push(ops.rmsnorm(&k_raw, &k_norm, &kn, hd as u32, nkv as u32, eps));
        g.push(ops.rope(&qn, &q_rot, &cs, &tok, [nh as u32, hd as u32, 0]));
        g.push(ops.rope(&kn, &kc, &cs, &tok, [nkv as u32, hd as u32, kvdim as u32]));
        g.push(ops.copy_pos(&v_raw, &vc, &tok, kvdim as u32));
        let bufs = AttnBuffers {
            q: &q_rot,
            kc: &kc,
            vc: &vc,
            sc: &sc,
            out: &att,
        };
        g.push(ops.attention(&bufs, &tok, dims));
        g.push(ops.quantize(&att, &qa_att, &da_att, qdim as u32));
        g.push(ops.matvec(&wo, &qa_att, &da_att, &att_o, e as u32, qdim as u32));
        g.push(ops.add(&x_in, &att_o, &x1, e as u32));
        g.push(ops.rmsnorm(&x1, &ffn_norm, &h2, e as u32, 1, eps));
        g.push(ops.quantize(&h2, &qa_h2, &da_h2, e as u32));
        g.push(ops.matvec(&wgate, &qa_h2, &da_h2, &gate, f as u32, e as u32));
        g.push(ops.matvec(&wup, &qa_h2, &da_h2, &up, f as u32, e as u32));
        g.push(ops.silu_mul(&gate, &up, &act, f as u32));
        g.push(ops.quantize(&act, &qa_act, &da_act, f as u32));
        g.push(ops.matvec(&wdown, &qa_act, &da_act, &ffn_o, e as u32, f as u32));
        g.push(ops.add(&x1, &ffn_o, &x_out, e as u32));

        let trace = TraceBufs {
            h1: h1.clone(),
            q_raw: q_raw.clone(),
            k_raw: k_raw.clone(),
            qn: qn.clone(),
            kn: kn.clone(),
            q_rot: q_rot.clone(),
            att: att.clone(),
            att_o: att_o.clone(),
            x1: x1.clone(),
            h2: h2.clone(),
            act: act.clone(),
            ffn_o: ffn_o.clone(),
        };
        Ok(Self {
            shape,
            graph: g,
            timer: Timer::new(gpu),
            tok,
            cs,
            x_in,
            x_out,
            kc,
            vc,
            staging,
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
        let (e, hd) = (self.shape.n_embd, self.shape.head_dim);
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
        let pos = self.pos as u32;
        gpu.write(&self.x_in, &f32_bytes(x));
        gpu.write(
            &self.tok,
            &[pos, pos + 1, 0, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        gpu.write(
            &self.cs,
            &f32_bytes(&rope_table(hd, pos, self.shape.rope_base)),
        );
        self.graph
            .execute(gpu, Some((&self.x_out, &self.staging, (e * 4) as u64)));
        let out = gpu.map_read_f32(&self.staging, e)?;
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
