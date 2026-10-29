//! One mixture-of-experts transformer layer on the device (spec S19-R018): the attention half of S19-R009, then the
//! routed feed-forward of S19-R013..R017 (router, softmax and top-k on the device, grouped expert matvecs with indirect
//! expert ids, SwiGLU with activation quantisation, weighted combine, and an optional shared expert). One token is one
//! graph, one submission and one readback. The CPU reference is `strata_engine::moe` (tests/common/moe_ref.rs).

use strata_engine::linear::Matrix;

use crate::act::Acts;
use crate::attn::{AttnDevice, attention};
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Graph, Timer};
use crate::kquant::{ActKind, MoeKinds, WeightKind};
use crate::layer::{LayerShape, TokenIo, run_token};
use crate::ops::{ExpertDims, Ops};

/// Router type on the device (S19-R013). Other types are not on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterType {
    /// Little-endian f32 rows, summed in the eight-lane order of `dot_f32_scalar`.
    F32,
    /// Q8_0 blocks, the S19-R004 path on the expert input's quantisation.
    Q8_0,
}

/// Shape of one MoE layer (spec S19-R018). `layer.ffn` is the routed expert width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeShape {
    /// Attention shape and model width (`ffn` is the expert width).
    pub layer: LayerShape,
    /// Experts per layer (the router rows, the stack length).
    pub n_expert: usize,
    /// Experts per token (`k`, at most 16).
    pub n_used: usize,
    /// Renormalise the selected weights (qwen3moe) or use the probabilities as they are (qwen2moe).
    pub norm: bool,
    /// Shared expert width; 0 for none (the qwen2moe form with a sigmoid gate, S19-R017).
    pub shared_ffn: usize,
    /// Router type.
    pub router: RouterType,
}

impl MoeShape {
    /// Checks the shape against the MoE ops (S19-R013..R018).
    ///
    /// # Errors
    /// [`GpuError::Shape`] naming the first violated constraint.
    pub fn validate(&self) -> Result<(), GpuError> {
        self.layer.validate()?;
        let bad = |m: &str| Err(GpuError::Shape(m.to_owned()));
        if self.n_expert == 0 || self.n_used == 0 || self.n_used > self.n_expert {
            return bad("n_expert and n_used must be positive with n_used <= n_expert");
        }
        if self.n_used > 16 {
            return bad(
                "n_used must be at most 16 (the router keeps its selection in one workgroup)",
            );
        }
        if self.layer.ffn > 65535 || self.layer.n_embd > 65535 {
            return bad(
                "expert and model widths must be at most 65535 rows (one workgroup per row)",
            );
        }
        if self.shared_ffn != 0 && (!self.shared_ffn.is_multiple_of(32) || self.shared_ffn > 65535)
        {
            return bad("shared expert width must be a multiple of 32 and at most 65535");
        }
        Ok(())
    }
}

/// The shared expert (qwen2moe form, S19-R017): the gate logit vector and the dense SwiGLU matrices.
#[derive(Clone, Copy)]
pub struct SharedWeights<'a> {
    /// Gate logit vector `[n_embd]` (f32).
    pub gate_inp: &'a [f32],
    /// Shared gate projection (Q8_0 bytes, `shared_ffn` x `n_embd`).
    pub gate: &'a [u8],
    /// Shared up projection (Q8_0 bytes, `shared_ffn` x `n_embd`).
    pub up: &'a [u8],
    /// Shared down projection (Q8_0 bytes, `n_embd` x `shared_ffn`).
    pub down: &'a [u8],
}

/// The weights of one MoE layer. Norm gains are f32; the router is little-endian f32 bytes (`RouterType::F32`) or
/// Q8_0 bytes; the expert stacks are `n_expert` consecutive Q8_0 matrices in GGUF order (`gate`, `up`: `ffn` x
/// `n_embd`; `down`: `n_embd` x `ffn`).
#[derive(Clone, Copy)]
pub struct MoeLayerWeights<'a> {
    /// The weight kind of each projection and expert stack (S19-R029). The router is typed by [`RouterType`].
    pub kinds: MoeKinds,
    /// Attention input norm gain `[n_embd]`.
    pub attn_norm: &'a [f32],
    /// Per-head query norm gain `[head_dim]`.
    pub q_norm: &'a [f32],
    /// Per-head key norm gain `[head_dim]`.
    pub k_norm: &'a [f32],
    /// FFN input norm gain `[n_embd]`.
    pub ffn_norm: &'a [f32],
    /// Attention projections (Q8_0 bytes), as [`crate::LayerWeights`].
    pub q: &'a [u8],
    /// Key projection.
    pub k: &'a [u8],
    /// Value projection.
    pub v: &'a [u8],
    /// Output projection.
    pub o: &'a [u8],
    /// Router `[n_expert][n_embd]`.
    pub router: &'a [u8],
    /// Expert gate stack.
    pub gate: &'a [u8],
    /// Expert up stack.
    pub up: &'a [u8],
    /// Expert down stack.
    pub down: &'a [u8],
    /// Optional shared expert.
    pub shared: Option<SharedWeights<'a>>,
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

/// Checks `n` matrices of `rows` x `cols` of `kind` (raw GGUF bytes, consecutive, as an expert stack).
fn check_kind(
    name: &str,
    data: &[u8],
    rows: usize,
    cols: usize,
    n: usize,
    kind: WeightKind,
) -> Result<(), GpuError> {
    kind.check_cols(cols, name)?;
    let per = rows * (cols / kind.block()) * kind.block_bytes();
    if data.len() != per * n {
        return Err(GpuError::Shape(format!(
            "{name}: {} bytes, want {} ({n} matrices of {rows} x {cols} {kind:?})",
            data.len(),
            per * n
        )));
    }
    Matrix::new(&data[..per], kind.ggml(), rows, cols)
        .map(|_| ())
        .map_err(|e| GpuError::Shape(format!("{name}: {e}")))
}

fn check_weights(s: &MoeShape, w: &MoeLayerWeights) -> Result<(), GpuError> {
    let l = &s.layer;
    let (e, hd, nh, nkv, f) = (l.n_embd, l.head_dim, l.n_head, l.n_kv_head, l.ffn);
    let (qdim, kvdim) = (nh * hd, nkv * hd);
    check_len("attn_norm", w.attn_norm.len(), e)?;
    check_len("q_norm", w.q_norm.len(), hd)?;
    check_len("k_norm", w.k_norm.len(), hd)?;
    check_len("ffn_norm", w.ffn_norm.len(), e)?;
    let k = w.kinds;
    check_kind("q", w.q, qdim, e, 1, k.attn.q)?;
    check_kind("k", w.k, kvdim, e, 1, k.attn.k)?;
    check_kind("v", w.v, kvdim, e, 1, k.attn.v)?;
    check_kind("o", w.o, e, qdim, 1, k.attn.o)?;
    match s.router {
        RouterType::F32 => check_len("router (f32 bytes)", w.router.len(), s.n_expert * e * 4)?,
        RouterType::Q8_0 => check_kind("router", w.router, s.n_expert, e, 1, WeightKind::Q8_0)?,
    }
    check_kind("gate stack", w.gate, f, e, s.n_expert, k.gate)?;
    check_kind("up stack", w.up, f, e, s.n_expert, k.up)?;
    check_kind("down stack", w.down, e, f, s.n_expert, k.down)?;
    if let Some(sh) = w.shared {
        if s.shared_ffn == 0 {
            return Err(GpuError::Shape(
                "shared weights given for a shape with shared_ffn = 0".into(),
            ));
        }
        let m = s.shared_ffn;
        check_len("shared gate_inp", sh.gate_inp.len(), e)?;
        check_kind("shared gate", sh.gate, m, e, 1, k.shared)?;
        check_kind("shared up", sh.up, m, e, 1, k.shared)?;
        check_kind("shared down", sh.down, e, m, 1, k.shared)?;
    } else if s.shared_ffn != 0 {
        return Err(GpuError::Shape(
            "shape has a shared expert but no shared weights were given".into(),
        ));
    }
    Ok(())
}

/// Intermediate buffers of the last token, read back by [`MoeLayer::trace`] (test and debug only).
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
    logits: wgpu::Buffer,
    probs: wgpu::Buffer,
    ids: wgpu::Buffer,
    wts: wgpu::Buffer,
    act: wgpu::Buffer,
    down: wgpu::Buffer,
    sg: wgpu::Buffer,
    sh_out: wgpu::Buffer,
}

/// The intermediates of the last token (names follow S19-R013..R017; `ids` are the device's selected experts in slot
/// order; `act` and `down` are `[slot][ffn]` and `[slot][n_embd]`; `sg` and `sh_out` are empty without a shared
/// expert).
#[derive(Clone, Debug, Default)]
pub struct MoeLayerTrace {
    /// Attention input after RMS norm.
    pub h1: Vec<f32>,
    /// Raw query projection.
    pub q_raw: Vec<f32>,
    /// Raw key projection.
    pub k_raw: Vec<f32>,
    /// Query after per-head norm.
    pub qn: Vec<f32>,
    /// Key after per-head norm.
    pub kn: Vec<f32>,
    /// Query after rope.
    pub q_rot: Vec<f32>,
    /// Attention output.
    pub att: Vec<f32>,
    /// Output projection.
    pub att_o: Vec<f32>,
    /// Residual after attention.
    pub x1: Vec<f32>,
    /// FFN input after RMS norm.
    pub h2: Vec<f32>,
    /// Router logits `[n_expert]`.
    pub logits: Vec<f32>,
    /// Router probabilities `[n_expert]`.
    pub probs: Vec<f32>,
    /// Selected experts, slot order.
    pub ids: Vec<u32>,
    /// Selected weights, slot order.
    pub wts: Vec<f32>,
    /// SwiGLU activations `[slot][expert_ffn]`.
    pub act: Vec<f32>,
    /// Per-slot down outputs `[slot][n_embd]`.
    pub down: Vec<f32>,
    /// Shared gate logit (one value; empty without a shared expert).
    pub sg: Vec<f32>,
    /// Shared expert output `[n_embd]` (empty without a shared expert).
    pub sh_out: Vec<f32>,
}

/// A device-resident MoE layer: weights, KV cache, scratch, and the token graph.
pub struct MoeLayer {
    shape: MoeShape,
    graph: Graph,
    timer: Option<Timer>,
    io: TokenIo,
    kc: wgpu::Buffer,
    vc: wgpu::Buffer,
    trace: TraceBufs,
    weight_bytes: usize,
    pos: usize,
    last_timed: Option<f64>,
}

impl MoeLayer {
    /// Checks the shape and every weight size (before any upload), uploads the weights and builds the token graph.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a shape or weight that does not fit, including an expert stack larger than the device's
    /// storage binding limit.
    pub fn new(ops: &Ops, shape: MoeShape, w: &MoeLayerWeights) -> Result<Self, GpuError> {
        shape.validate()?;
        check_weights(&shape, w)?;
        let gpu = ops.gpu();
        let stacks = [w.gate.len(), w.up.len(), w.down.len()];
        for (name, bytes) in ["gate stack", "up stack", "down stack"].iter().zip(stacks) {
            if bytes as u64 > gpu.max_storage_binding() {
                return Err(GpuError::Shape(format!(
                    "{name} is {bytes} bytes, above the device's storage binding limit {}",
                    gpu.max_storage_binding()
                )));
            }
        }
        let l = shape.layer;
        let (e, f) = (l.n_embd, l.ffn);
        let (k, ne) = (shape.n_used, shape.n_expert);
        let st = |bytes: usize| {
            gpu.storage_zeroed(
                bytes.max(4) as u64,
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
            kinds: w.kinds.attn,
        };
        let ffn_norm = gain(w.ffn_norm);
        let router = gpu.upload(w.router);
        let (wgate, wup, wdown) = (gpu.upload(w.gate), gpu.upload(w.up), gpu.upload(w.down));
        let shared_bufs = w.shared.map(|sh| {
            (
                gpu.upload(&f32_bytes(sh.gate_inp)),
                gpu.upload(sh.gate),
                gpu.upload(sh.up),
                gpu.upload(sh.down),
            )
        });
        let weight_bytes = w.q.len()
            + w.k.len()
            + w.v.len()
            + w.o.len()
            + w.router.len()
            + w.gate.len()
            + w.up.len()
            + w.down.len()
            + w.shared.map_or(0, |sh| {
                sh.gate.len() + sh.up.len() + sh.down.len() + sh.gate_inp.len() * 4
            });

        let a = attention(gpu, ops, &l, &adev);
        let eps = l.eps;
        let mut g = Graph::new();
        for step in a.steps {
            g.push(step);
        }
        let k_ = w.kinds;
        let mut h2_types = vec![k_.gate.act(), k_.up.act()];
        if shape.router == RouterType::Q8_0 {
            h2_types.push(ActKind::Q8_0);
        }
        if shape.shared_ffn != 0 {
            h2_types.push(k_.shared.act());
        }
        let h2_acts = Acts::new(gpu, e, &h2_types);
        let h2 = st(e * 4);
        let logits = st(ne * 4);
        let probs = st(ne * 4);
        let ids = st(k * 4);
        let wts = st(k * 4);
        let gate_o = st(k * f * 4);
        let up_o = st(k * f * 4);
        let act = st(k * f * 4);
        let act_acts = Acts::new(gpu, k * f, &[k_.down.act()]);
        let (qa_act, da_act) = act_acts.get(k_.down.act());
        let down_o = st(k * e * 4);
        let sg = st(4);
        let sh_out = st(e * 4);
        let out = st(e * 4);

        g.push(ops.rmsnorm(&a.x1, &ffn_norm, &h2, e as u32, 1, eps));
        for step in h2_acts.steps(ops, &h2) {
            g.push(step);
        }
        match shape.router {
            RouterType::F32 => g.push(ops.matvec_f32(&router, &h2, &logits, ne as u32, e as u32)),
            RouterType::Q8_0 => {
                let (qa_r, da_r) = h2_acts.get(ActKind::Q8_0);
                g.push(ops.matvec(&router, qa_r, da_r, &logits, ne as u32, e as u32))
            }
        }
        g.push(ops.route(&logits, &probs, &ids, &wts, ne as u32, k as u32, shape.norm));
        let dims_gu = ExpertDims {
            rows: f as u32,
            cols: e as u32,
            slots: k as u32,
            per_slot: false,
        };
        let (qa_g, da_g) = h2_acts.get(k_.gate.act());
        let (qa_u, da_u) = h2_acts.get(k_.up.act());
        g.push(ops.expert_matvec_kind(k_.gate, &wgate, qa_g, da_g, &ids, &gate_o, dims_gu));
        g.push(ops.expert_matvec_kind(k_.up, &wup, qa_u, da_u, &ids, &up_o, dims_gu));
        match k_.down.act() {
            ActKind::Q8_0 => {
                g.push(ops.swiglu_quant(&gate_o, &up_o, &act, qa_act, da_act, (k * f) as u32))
            }
            ActKind::Q8K => {
                g.push(ops.swiglu_quant_k(&gate_o, &up_o, &act, qa_act, da_act, (k * f) as u32))
            }
        }
        g.push(ops.expert_matvec_kind(
            k_.down,
            &wdown,
            qa_act,
            da_act,
            &ids,
            &down_o,
            ExpertDims {
                rows: e as u32,
                cols: f as u32,
                slots: k as u32,
                per_slot: true,
            },
        ));
        if let Some((gi, sgate, sup, sdown)) = &shared_bufs {
            let m = shape.shared_ffn;
            g.push(ops.matvec_f32(gi, &h2, &sg, 1, e as u32));
            let (sh_g, sh_u, sh_act) = (st(m * 4), st(m * 4), st(m * 4));
            let sh_acts = Acts::new(gpu, m, &[k_.shared.act()]);
            let (qa_sg, da_sg) = h2_acts.get(k_.shared.act());
            g.push(ops.matvec_kind(k_.shared, sgate, qa_sg, da_sg, &sh_g, m as u32, e as u32));
            g.push(ops.matvec_kind(k_.shared, sup, qa_sg, da_sg, &sh_u, m as u32, e as u32));
            g.push(ops.silu_mul(&sh_g, &sh_u, &sh_act, m as u32));
            for step in sh_acts.steps(ops, &sh_act) {
                g.push(step);
            }
            let (qa_sh, da_sh) = sh_acts.get(k_.shared.act());
            g.push(ops.matvec_kind(k_.shared, sdown, qa_sh, da_sh, &sh_out, e as u32, m as u32));
        }
        g.push(ops.combine(
            &a.x1,
            &down_o,
            &wts,
            &sh_out,
            &sg,
            &out,
            e as u32,
            k as u32,
            shape.shared_ffn != 0,
        ));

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
            h2,
            logits,
            probs,
            ids,
            wts,
            act,
            down: down_o,
            sg,
            sh_out,
        };
        let staging = gpu.staging((e * 4) as u64);
        let io = TokenIo {
            x_in: a.x_in,
            tok: a.tok,
            cs: a.cs,
            x_out: out,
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
            weight_bytes,
            pos: 0,
            last_timed: None,
        })
    }

    /// The shape this layer was built for.
    #[must_use]
    pub fn shape(&self) -> &MoeShape {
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

    /// Bytes of device weights this layer holds (raw GGUF bytes and f32 gains as uploaded, padding excluded).
    #[must_use]
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Bytes of device KV cache this layer holds (both sides, f32, full capacity).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let l = &self.shape.layer;
        2 * l.max_ctx * l.n_kv_head * l.head_dim * 4
    }

    /// Runs one token through the layer and returns its output. One submission, one readback.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a wrong input length or a full context (never wraps); [`GpuError::Map`] or
    /// [`GpuError::Device`] from the readback.
    pub fn forward(&mut self, gpu: &Gpu, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        let l = &self.shape.layer;
        if x.len() != l.n_embd {
            return Err(GpuError::Shape(format!(
                "input has {} values, want {}",
                x.len(),
                l.n_embd
            )));
        }
        if self.pos >= l.max_ctx {
            return Err(GpuError::Shape(format!(
                "context full: position {} of {}",
                self.pos, l.max_ctx
            )));
        }
        let out = run_token(gpu, &self.graph, l, &self.io, self.pos, x)?;
        self.pos += 1;
        Ok(out)
    }

    /// GPU time of the last token's graph in nanoseconds (timestamp queries), measured by re-running that token's graph
    /// with the same inputs (the same KV cell is written with the same values). `None` without timestamp queries or
    /// before the first token.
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

    /// The most recent [`MoeLayer::time_last_token`] result.
    #[must_use]
    pub fn last_timed_ns(&self) -> Option<f64> {
        self.last_timed
    }

    /// The intermediates of the last token (test and debug readback: one extra submission per buffer).
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn trace(&self, gpu: &Gpu) -> Result<MoeLayerTrace, GpuError> {
        let l = &self.shape.layer;
        let (e, hd, nh, nkv, f) = (l.n_embd, l.head_dim, l.n_head, l.n_kv_head, l.ffn);
        let (k, ne) = (self.shape.n_used, self.shape.n_expert);
        let t = &self.trace;
        let d = |b: &wgpu::Buffer, n: usize| gpu.download_f32(b, n);
        let has_sh = self.shape.shared_ffn != 0;
        let u32s = |b: &wgpu::Buffer, n: usize| -> Result<Vec<u32>, GpuError> {
            Ok(gpu
                .download(b, (n * 4) as u64)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect())
        };
        Ok(MoeLayerTrace {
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
            logits: d(&t.logits, ne)?,
            probs: d(&t.probs, ne)?,
            ids: u32s(&t.ids, k)?,
            wts: d(&t.wts, k)?,
            act: d(&t.act, k * f)?,
            down: d(&t.down, k * e)?,
            sg: if has_sh { d(&t.sg, 1)? } else { Vec::new() },
            sh_out: if has_sh { d(&t.sh_out, e)? } else { Vec::new() },
        })
    }

    /// The first `cells` cells of the device KV cache, keys then values. Test-only readback (an extra submission).
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn kv_host(&self, gpu: &Gpu, cells: usize) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let l = &self.shape.layer;
        let n = cells * l.n_kv_head * l.head_dim;
        Ok((
            gpu.download_f32(&self.kc, n)?,
            gpu.download_f32(&self.vc, n)?,
        ))
    }
}
