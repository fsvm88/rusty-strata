//! A whole `qwen3moe` forward on the HIP device (spec S11-R013, ADR 0009).
//!
//! The tensors are uploaded once; a token's graph is the CPU engine's (`strata_engine::qwen3moe`) with the same
//! arithmetic orders: exact F32/F16/BF16/Q8_0 matvecs, the CPU's RMS norm and RoPE, decode attention, router softmax
//! and top-k, and SiLU. Quantised kinds other than Q8_0 use the vendored `native_mmvq` kernels (Q8_1 activations), so
//! they are tolerance-bounded rather than bit-identical; Q8_0 and the f32 kinds are the exact path.
//!
//! The first milestone runs one sequence per model (one KV cache per layer, `context` cells) on device 0. Layer-split
//! residency, batching, slot files and the server wiring are later slices.

use strata_engine::model::ModelError;
use strata_engine::qwen3moe::Qwen3Moe;
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

/// The error bridge from the CPU engine's loader.
fn model_error(e: ModelError) -> HipError {
    HipError::Invalid(e.to_string())
}

/// Whether `kind` is one of the exact matvec kinds.
fn exact_kind(kind: GgmlType) -> bool {
    matches!(
        kind,
        GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0
    )
}

/// A weight matrix on the device: `rows` outputs of `cols` inputs, optionally `experts` fused copies.
struct Mat {
    kind: GgmlType,
    buf: Buffer,
    cols: usize,
    rows: usize,
    /// Bytes of one copy (one expert, or the whole matrix when `experts == 1`).
    per_expert: usize,
    /// One Q8_1 scratch block per input for the vendored native kernels (`None` on the exact path).
    native_scratch: Option<Buffer>,
}

impl Mat {
    fn row_bytes(kind: GgmlType, cols: usize) -> usize {
        (cols / kind.block_elems()) * kind.block_bytes()
    }

    fn load(
        hip: &Hip,
        set: &GgufSet,
        name: &str,
        cols: usize,
        rows: usize,
        experts: usize,
    ) -> Result<Self, HipError> {
        let info = set
            .tensor_info(name)
            .ok_or_else(|| HipError::Invalid(format!("missing tensor {name}")))?;
        let want = if experts > 1 {
            vec![cols as u64, rows as u64, experts as u64]
        } else {
            vec![cols as u64, rows as u64]
        };
        if info.dims != want {
            return Err(HipError::Invalid(format!(
                "{name}: dims {:?}, expected {want:?}",
                info.dims
            )));
        }
        let kind = info.ty;
        if !exact_kind(kind) && !Hip::mmvq_supported(kind) {
            return Err(HipError::Unsupported(format!(
                "{name}: weight kind {} has no HIP kernel",
                kind.name()
            )));
        }
        if !cols.is_multiple_of(kind.block_elems()) {
            return Err(HipError::Invalid(format!(
                "{name}: {cols} inputs is not a whole number of {}-value blocks",
                kind.block_elems()
            )));
        }
        let data = set
            .tensor_data(name)
            .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
        let per_expert = rows * Self::row_bytes(kind, cols);
        if data.len() != per_expert * experts {
            return Err(HipError::Invalid(format!(
                "{name}: {} bytes, expected {per_expert} x {experts}",
                data.len()
            )));
        }
        let buf = hip.buffer(data)?;
        let native_scratch = if exact_kind(kind) {
            None
        } else {
            Some(hip.alloc(Hip::q8_1_bytes(cols, 1))?)
        };
        Ok(Self {
            kind,
            buf,
            cols,
            rows,
            per_expert,
            native_scratch,
        })
    }

    /// `y = row-block(expert) * x`; `q8` is the quantised activation (Q8_0 weights only).
    fn matvec(
        &self,
        hip: &Hip,
        expert: Option<usize>,
        x: &Buffer,
        q8: Option<(&Buffer, &Buffer)>,
        y: &Buffer,
    ) -> Result<(), HipError> {
        let e = expert.unwrap_or(0);
        let offset = e
            .checked_mul(self.per_expert)
            .ok_or_else(|| HipError::Invalid("expert offset overflow".into()))?;
        match self.kind {
            GgmlType::F32 => hip.matvec_f32_at(&self.buf, offset, x, y, self.cols, self.rows),
            GgmlType::F16 => hip.matvec_f16_at(&self.buf, offset, x, y, self.cols, self.rows),
            GgmlType::Bf16 => hip.matvec_bf16_at(&self.buf, offset, x, y, self.cols, self.rows),
            GgmlType::Q8_0 => {
                let (d, qs) = q8.ok_or_else(|| {
                    HipError::Invalid("a Q8_0 matvec needs the quantised activation".into())
                })?;
                hip.matvec_q8_0_at(&self.buf, offset, d, qs, y, self.cols, self.rows)
            }
            kind => {
                let scratch = self
                    .native_scratch
                    .as_ref()
                    .ok_or_else(|| HipError::Invalid("native matvec without scratch".into()))?;
                hip.mmvq_f32_at(kind, &self.buf, offset, x, scratch, y, self.cols, self.rows)
            }
        }
    }
}

/// One layer's device tensors.
struct Layer {
    attn_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    ffn_norm: Buffer,
    router: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// One layer's KV cache on the device.
struct Kv {
    k: Buffer,
    v: Buffer,
}

/// Reusable activation buffers.
struct Work {
    token: Buffer,
    x: Buffer,
    cur: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    q: Buffer,
    k: Buffer,
    att: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    gate: Buffer,
    up: Buffer,
    logits: Buffer,
    probs: Buffer,
    ids: Buffer,
    wts: Buffer,
    scores: Buffer,
    q8d: Buffer,
    q8s: Buffer,
}

impl Work {
    fn new(hip: &Hip, w: &Shape) -> Result<Self, HipError> {
        let f = |n: usize| f32_buffer(hip, n);
        Ok(Self {
            token: hip.alloc(4)?,
            x: f(w.e)?,
            cur: f(w.e)?,
            qraw: f(w.qdim)?,
            kraw: f(w.kvdim)?,
            vraw: f(w.kvdim)?,
            q: f(w.qdim)?,
            k: f(w.kvdim)?,
            att: f(w.qdim)?,
            mixed: f(w.e)?,
            ffn: f(w.e)?,
            tmp: f(w.e)?,
            gate: f(w.ff)?,
            up: f(w.ff)?,
            logits: f(w.vocab)?,
            probs: f(w.experts)?,
            ids: hip.alloc(w.used * 4)?,
            wts: hip.alloc(w.used * 4)?,
            scores: f(w.context * w.n_head)?,
            q8d: hip.alloc(w.q8_n.div_ceil(32) * 2)?,
            q8s: hip.alloc(w.q8_n.div_ceil(32) * 32)?,
        })
    }
}

/// The shapes the buffers are sized for.
struct Shape {
    e: usize,
    hd: usize,
    n_head: usize,
    nkv: usize,
    qdim: usize,
    kvdim: usize,
    ff: usize,
    experts: usize,
    used: usize,
    vocab: usize,
    context: usize,
    /// The widest input any matvec quantises (the activation scratch size).
    q8_n: usize,
}

/// A `qwen3moe` model bound to the HIP device, with one sequence state.
pub struct HipQwen3Moe<'a> {
    cpu: Qwen3Moe<'a>,
    hip: Hip,
    context: usize,
    theta_scale: f32,
    tok_embd: Mat,
    output_norm: Buffer,
    output: Option<Mat>,
    layers: Vec<Layer>,
    kv: Vec<Kv>,
    work: Work,
    shape: Shape,
    pos: usize,
}

/// Converts a one-dimensional f32/F16/BF16 tensor to host f32 (the CPU engine's `f32_tensor`).
fn f32_vec(set: &GgufSet, name: &str, n: usize) -> Result<Vec<f32>, HipError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| HipError::Invalid(format!("missing tensor {name}")))?;
    let total: usize = info.dims.iter().map(|&d| d as usize).product();
    if total != n {
        return Err(HipError::Invalid(format!(
            "{name}: {total} values, expected {n}"
        )));
    }
    let data = set
        .tensor_data(name)
        .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
    let mut out = vec![0f32; n];
    dequantize_row(info.ty, data, &mut out)
        .map_err(|e| HipError::Invalid(format!("{name}: {e}")))?;
    Ok(out)
}

impl<'a> HipQwen3Moe<'a> {
    /// Loads `cpu`'s tensors onto `hip` and allocates `context` KV cells per layer.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a weight or embedding kind without a kernel; [`HipError::Invalid`] for a shape
    /// mismatch.
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize) -> Result<Self, HipError> {
        let cpu = Qwen3Moe::load(set).map_err(model_error)?;
        let hp = &cpu.hp;
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        let scaling = cpu.rope_scaling();
        if !scaling.is_none() {
            return Err(HipError::Unsupported(
                "rope scaling (linear/yarn) is not ported to the HIP kernel".into(),
            ));
        }
        let theta_scale = (scaling.freq_base as f32).powf(-2.0 / hp.head_dim as f32);
        let (e, hd, nh, nkv, ne, nff, nv) = (
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
            hp.n_expert,
            hp.n_ff_exp,
            hp.n_vocab,
        );
        let shape = Shape {
            e,
            hd,
            n_head: nh,
            nkv,
            qdim: nh * hd,
            kvdim: nkv * hd,
            ff: nff,
            experts: ne,
            used: hp.n_expert_used,
            vocab: nv,
            context,
            q8_n: e.max(nff).max(nh * hd).max(nkv * hd),
        };
        let tok_embd = Mat::load(&hip, set, "token_embd.weight", e, nv, 1)?;
        if !matches!(
            tok_embd.kind,
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0
        ) {
            return Err(HipError::Unsupported(format!(
                "embedding gather for {} (F32, F16, BF16 and Q8_0 are built)",
                tok_embd.kind.name()
            )));
        }
        let output_norm = f32_buffer_of(&hip, &f32_vec(set, "output_norm.weight", e)?)?;
        let output = if set.tensor_info("output.weight").is_some() {
            Some(Mat::load(&hip, set, "output.weight", e, nv, 1)?)
        } else {
            // tied: the head is the input table
            None
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            layers.push(Layer {
                attn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_norm.weight"), e)?)?,
                q: Mat::load(&hip, set, &t("attn_q.weight"), e, nh * hd, 1)?,
                k: Mat::load(&hip, set, &t("attn_k.weight"), e, nkv * hd, 1)?,
                v: Mat::load(&hip, set, &t("attn_v.weight"), e, nkv * hd, 1)?,
                o: Mat::load(&hip, set, &t("attn_output.weight"), nh * hd, e, 1)?,
                q_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_q_norm.weight"), hd)?)?,
                k_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_k_norm.weight"), hd)?)?,
                ffn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("ffn_norm.weight"), e)?)?,
                router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                gate: Mat::load(&hip, set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                up: Mat::load(&hip, set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                down: Mat::load(&hip, set, &t("ffn_down_exps.weight"), nff, e, ne)?,
            });
        }
        let mut kv = Vec::with_capacity(hp.n_layer);
        for _ in 0..hp.n_layer {
            kv.push(Kv {
                k: f32_buffer(&hip, context * shape.kvdim)?,
                v: f32_buffer(&hip, context * shape.kvdim)?,
            });
        }
        let work = Work::new(&hip, &shape)?;
        Ok(Self {
            cpu,
            hip,
            context,
            theta_scale,
            tok_embd,
            output_norm,
            output,
            layers,
            kv,
            work,
            shape,
            pos: 0,
        })
    }

    /// The underlying CPU model (hyperparameters, tokenizer-era metadata and the parity reference).
    #[must_use]
    pub fn cpu(&self) -> &Qwen3Moe<'a> {
        &self.cpu
    }

    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        &self.hip
    }

    /// The next position this sequence will write.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Drops the sequence state (the next token starts at position 0; the KV cells are overwritten).
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Runs one token at the current position and returns its logits.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; [`HipError::Hip`] on a device fault.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        let s = &self.shape;
        if token as usize >= s.vocab {
            return Err(HipError::Invalid(format!(
                "token {token} outside the vocabulary {}",
                s.vocab
            )));
        }
        if self.pos >= self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        let pos = self.pos;
        let hip = &self.hip;
        let w = &mut self.work;
        let q8 = Some((&w.q8d, &w.q8s));
        // a one-token upload; the gather reads it
        let tok = i32::try_from(token).map_err(|_| HipError::Invalid("token".into()))?;
        hip.upload(&w.token, &tok.to_le_bytes())?;
        hip.embed(
            self.tok_embd.kind,
            &self.tok_embd.buf,
            &w.token,
            1,
            &w.x,
            s.e,
        )?;
        let layers = &self.layers;
        let kv = &mut self.kv;
        for (il, layer) in layers.iter().enumerate() {
            hip.rms_norm(&w.x, &layer.attn_norm, s.e, self.cpu.hp.eps, &w.cur)?;
            hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
            layer.q.matvec(hip, None, &w.cur, q8, &w.qraw)?;
            layer.k.matvec(hip, None, &w.cur, q8, &w.kraw)?;
            layer.v.matvec(hip, None, &w.cur, q8, &w.vraw)?;
            hip.qk_norm_rope(
                &w.qraw,
                &layer.q_norm,
                s.n_head,
                s.hd,
                self.cpu.hp.eps,
                pos as u32,
                self.theta_scale,
                &w.q,
            )?;
            hip.qk_norm_rope(
                &w.kraw,
                &layer.k_norm,
                s.nkv,
                s.hd,
                self.cpu.hp.eps,
                pos as u32,
                self.theta_scale,
                &w.k,
            )?;
            hip.kv_append(&w.k, &w.vraw, &kv[il].k, &kv[il].v, s.nkv, s.hd, pos)?;
            hip.attention(
                &w.q,
                &kv[il].k,
                &kv[il].v,
                pos + 1,
                s.n_head,
                s.nkv,
                s.hd,
                &w.scores,
                &w.att,
            )?;
            hip.quantize_q8_0(&w.att, &w.q8d, &w.q8s, s.qdim)?;
            layer.o.matvec(hip, None, &w.att, q8, &w.mixed)?;
            hip.add_inplace(&w.mixed, &w.x, s.e)?;
            hip.rms_norm(&w.mixed, &layer.ffn_norm, s.e, self.cpu.hp.eps, &w.cur)?;
            hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
            layer.router.matvec(hip, None, &w.cur, q8, &w.logits)?;
            hip.router(&w.logits, s.experts, s.used, &w.probs, &w.ids, &w.wts)?;
            let ids = hip.download_i32(&w.ids, s.used)?;
            let wts = hip.download_f32(&w.wts, s.used)?;
            hip.fill_zero(&w.ffn, s.e)?;
            for (&expert, &weight) in ids.iter().zip(&wts) {
                let expert = usize::try_from(expert)
                    .map_err(|_| HipError::Invalid(format!("negative expert {expert}")))?;
                if expert >= s.experts {
                    return Err(HipError::Invalid(format!(
                        "expert {expert} outside {}",
                        s.experts
                    )));
                }
                // the gate's quantised copy below is the *down* matvec's activation: re-quantise the expert input
                hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
                layer.gate.matvec(hip, Some(expert), &w.cur, q8, &w.gate)?;
                layer.up.matvec(hip, Some(expert), &w.cur, q8, &w.up)?;
                hip.silu_mul(&w.gate, &w.up, s.ff)?;
                hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, s.ff)?;
                layer.down.matvec(hip, Some(expert), &w.gate, q8, &w.tmp)?;
                hip.axpy_weight(&w.ffn, &w.tmp, weight, s.e)?;
            }
            hip.add_inplace(&w.mixed, &w.ffn, s.e)?;
            std::mem::swap(&mut w.x, &mut w.mixed);
        }
        hip.rms_norm(&w.x, &self.output_norm, s.e, self.cpu.hp.eps, &w.cur)?;
        hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        let head = self.output.as_ref().unwrap_or(&self.tok_embd);
        head.matvec(hip, None, &w.cur, q8, &w.logits)?;
        let logits = hip.download_f32(&w.logits, s.vocab)?;
        self.pos += 1;
        Ok(logits)
    }
}
