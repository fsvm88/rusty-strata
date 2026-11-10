//! `deepseek2` / `deepseek32` (DeepSeek V2, V3, V3.2) on the HIP device (spec S24, ADR 0025).
//!
//! The layers in `0..split` run their matrix products on the device: the query and latent key/value projections (and the
//! V3.2 indexer's), `wo`, the router, the dense or shared and routed experts, all through the exact kernels of
//! [`Mat`](crate::qwen3moe::Mat) (the CPU engine's summation order). The **stateful core of the attention** (rope, the latent
//! cache, the indexer's selection, the per-head absorbed products) and the **routing** stay on the host and are the CPU
//! engine's own code ([`Deepseek2::attend_projected`], [`Deepseek2::route_logits`]), so those parts are bit-identical by
//! construction; the cache lives in the host [`SeqState`]. The remaining layers and the head run on the CPU engine.
//!
//! One round trip of a few kilobytes per layer for the attention and one for the routing (the activations are
//! `n_embd`-sized), against the experts' weight reads that dominate a token.

use strata_engine::deepseek2::{AttnProjections, Deepseek2};
use strata_engine::model::SeqState;
use strata_gguf::GgufSet;

use crate::qwen3moe::{Mat, f32_vec, model_error};
use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

/// A query projection: plain (the lite variant) or low-rank.
enum Query {
    Plain(Mat),
    Lora { a: Mat, norm: Buffer, b: Mat },
}

/// The V3.2 indexer's matrices of one layer.
struct DIndexer {
    q_b: Mat,
    k: Mat,
    proj: Mat,
}

/// One layer's feed-forward network on the device.
enum DFfn {
    Dense(Box<DDense>),
    Moe(Box<DMoe>),
}

/// A dense layer's matrices.
struct DDense {
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// A MoE layer's matrices: the router, the routed experts and the shared expert.
struct DMoe {
    router: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
}

/// One device layer.
struct DLayer {
    attn_norm: Buffer,
    query: Query,
    wkv_a: Mat,
    indexer: Option<DIndexer>,
    wo: Mat,
    ffn_norm: Buffer,
    ffn: DFfn,
}

/// Reusable activation buffers.
struct Work {
    x: Buffer,
    cur: Buffer,
    a: Buffer,
    an: Buffer,
    q: Buffer,
    kv: Buffer,
    iq: Buffer,
    ik: Buffer,
    iw: Buffer,
    att: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    gate: Buffer,
    up: Buffer,
    sgate: Buffer,
    sup: Buffer,
    logits: Buffer,
    out: Buffer,
    q8d: Buffer,
    q8s: Buffer,
}

/// The number of leading layers whose device weights fit `budget` bytes (a 64 MiB scratch allowance included, the head counted when the
/// whole stack fits; the embedding and the host-side absorbed attention tensors are not counted, they stay with the CPU engine). `n_layer` when the whole
/// stack fits.
///
/// # Errors
/// [`HipError::Unsupported`] when the first layer alone is over the budget.
pub fn plan_split(set: &GgufSet, budget: u64) -> Result<usize, HipError> {
    let cpu = Deepseek2::load(set).map_err(model_error)?;
    let bytes = |name: &str| -> u64 {
        set.tensor_info(name).map_or(0, |i| {
            (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
        })
    };
    let head = bytes("output_norm.weight")
        + if set.tensor_info("output.weight").is_some() {
            bytes("output.weight")
        } else {
            bytes("token_embd.weight")
        };
    let mut used = 64u64 << 20;
    for il in 0..cpu.hp.n_layer {
        let mut layer = 0u64;
        for s in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_q_a.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_output.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "indexer.attn_q_b.weight",
            "indexer.attn_k.weight",
            "indexer.proj.weight",
        ] {
            layer += bytes(&format!("blk.{il}.{s}"));
        }
        let last = il + 1 == cpu.hp.n_layer;
        if used + layer + if last { head } else { 0 } > budget {
            if il == 0 {
                return Err(HipError::Unsupported(format!(
                    "one deepseek2 layer needs {layer} bytes and the HIP budget is {budget}"
                )));
            }
            return Ok(il);
        }
        used += layer;
    }
    Ok(cpu.hp.n_layer)
}

/// A `deepseek2` / `deepseek32` model with its leading layers on the device.
pub struct HipDeepseek2<'a> {
    hip: Hip,
    cpu: Deepseek2<'a>,
    state: SeqState,
    layers: Vec<DLayer>,
    /// The output norm and matrix, on the device when every layer is.
    head: Option<(Buffer, Mat)>,
    work: Work,
    pos: usize,
    context: usize,
}

impl<'a> HipDeepseek2<'a> {
    /// Loads the first `split` layers onto the device (the rest, the embedding and the head stay with the CPU engine).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a file the CPU engine refuses, a zero context or a split outside `1..=n_layer`;
    /// [`HipError::Unsupported`] for a tensor type with no exact kernel (Q4_1, Q5_1, IQ1_S).
    pub fn load_split(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        split: usize,
    ) -> Result<Self, HipError> {
        let mut cpu = Deepseek2::load(set).map_err(model_error)?;
        let scaling = hip.resolve_rope(&cpu.rope_scaling())?;
        cpu.set_rope_scaling(scaling).map_err(model_error)?;
        let hp = cpu.hp.clone();
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        if split == 0 || split > hp.n_layer {
            return Err(HipError::Invalid(format!(
                "split {split} outside 1..={}",
                hp.n_layer
            )));
        }
        let (e, nh, nope, rp, kl, vd) =
            (hp.n_embd, hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
        let kd = nope + rp;
        let mut layers = Vec::with_capacity(split);
        for il in 0..split {
            let t = |s: &str| format!("blk.{il}.{s}");
            let query = if set.tensor_info(&t("attn_q.weight")).is_some() {
                Query::Plain(Mat::load(&hip, set, &t("attn_q.weight"), e, nh * kd, 1)?)
            } else {
                Query::Lora {
                    a: Mat::load(&hip, set, &t("attn_q_a.weight"), e, hp.q_lora, 1)?,
                    norm: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("attn_q_a_norm.weight"), hp.q_lora)?,
                    )?,
                    b: Mat::load(&hip, set, &t("attn_q_b.weight"), hp.q_lora, nh * kd, 1)?,
                }
            };
            let indexer = match &hp.indexer {
                Some(ix) => Some(DIndexer {
                    q_b: Mat::load(
                        &hip,
                        set,
                        &t("indexer.attn_q_b.weight"),
                        hp.q_lora,
                        ix.n_head * ix.head_dim,
                        1,
                    )?,
                    k: Mat::load(&hip, set, &t("indexer.attn_k.weight"), e, ix.head_dim, 1)?,
                    proj: Mat::load(&hip, set, &t("indexer.proj.weight"), e, ix.n_head, 1)?,
                }),
                None => None,
            };
            let ffn = if il < hp.n_dense_lead {
                DFfn::Dense(Box::new(DDense {
                    gate: Mat::load(&hip, set, &t("ffn_gate.weight"), e, hp.n_ff, 1)?,
                    up: Mat::load(&hip, set, &t("ffn_up.weight"), e, hp.n_ff, 1)?,
                    down: Mat::load(&hip, set, &t("ffn_down.weight"), hp.n_ff, e, 1)?,
                }))
            } else {
                let (ne, nff) = (hp.n_expert, hp.n_ff_exp);
                let shared = nff * hp.n_expert_shared;
                DFfn::Moe(Box::new(DMoe {
                    router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                    gate: Mat::load_expert(&hip, set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                    up: Mat::load_expert(&hip, set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                    down: Mat::load_expert(&hip, set, &t("ffn_down_exps.weight"), nff, e, ne)?,
                    sh_gate: Mat::load(&hip, set, &t("ffn_gate_shexp.weight"), e, shared, 1)?,
                    sh_up: Mat::load(&hip, set, &t("ffn_up_shexp.weight"), e, shared, 1)?,
                    sh_down: Mat::load(&hip, set, &t("ffn_down_shexp.weight"), shared, e, 1)?,
                }))
            };
            layers.push(DLayer {
                attn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_norm.weight"), e)?)?,
                query,
                wkv_a: Mat::load(&hip, set, &t("attn_kv_a_mqa.weight"), e, kl + rp, 1)?,
                indexer,
                wo: Mat::load(&hip, set, &t("attn_output.weight"), nh * vd, e, 1)?,
                ffn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("ffn_norm.weight"), e)?)?,
                ffn,
            });
        }
        let ix = hp.indexer;
        let shared = hp.n_ff_exp * hp.n_expert_shared;
        let wide = e
            .max(hp.q_lora)
            .max(nh * kd)
            .max(nh * vd)
            .max(hp.n_ff)
            .max(hp.n_ff_exp)
            .max(shared);
        let f = |n: usize| f32_buffer(&hip, n.max(1));
        let work = Work {
            x: f(e)?,
            cur: f(e)?,
            a: f(hp.q_lora)?,
            an: f(hp.q_lora)?,
            q: f(nh * kd)?,
            kv: f(kl + rp)?,
            iq: f(ix.map_or(0, |i| i.n_head * i.head_dim))?,
            ik: f(ix.map_or(0, |i| i.head_dim))?,
            iw: f(ix.map_or(0, |i| i.n_head))?,
            att: f(nh * vd)?,
            mixed: f(e)?,
            ffn: f(e)?,
            tmp: f(e)?,
            gate: f(hp.n_ff.max(hp.n_ff_exp))?,
            up: f(hp.n_ff.max(hp.n_ff_exp))?,
            sgate: f(shared)?,
            sup: f(shared)?,
            logits: f(hp.n_expert)?,
            out: f(hp.n_vocab)?,
            q8d: hip.alloc(wide.div_ceil(32) * 2)?,
            q8s: hip.alloc(wide.div_ceil(32) * 32)?,
        };
        let head = if split == hp.n_layer {
            let output = if set.tensor_info("output.weight").is_some() {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            Some((
                f32_buffer_of(&hip, &f32_vec(set, "output_norm.weight", e)?)?,
                Mat::load(&hip, set, output, e, hp.n_vocab, 1)?,
            ))
        } else {
            None
        };
        let state = cpu.new_state_with(hip.kv_format());
        Ok(Self {
            hip,
            cpu,
            state,
            layers,
            head,
            work,
            pos: 0,
            context,
        })
    }

    /// The layers on the device.
    #[must_use]
    pub fn device_layers(&self) -> usize {
        self.layers.len()
    }

    /// The layers of the model.
    #[must_use]
    pub fn total_layers(&self) -> usize {
        self.cpu.hp.n_layer
    }

    /// The CPU engine (the tail layers, the head, the hyperparameters).
    #[must_use]
    pub fn cpu(&self) -> &Deepseek2<'a> {
        &self.cpu
    }

    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        &self.hip
    }

    /// Tokens consumed so far.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        self.state = self.cpu.new_state_with(self.hip.kv_format());
        self.pos = 0;
    }

    /// `y = m * x` through the matrix's exact kernel (the Q8_0 activation is made here when the kind wants one).
    fn mv(hip: &Hip, w: &Work, m: &Mat, x: &Buffer, y: &Buffer) -> Result<(), HipError> {
        if m.wants_q8_0() {
            hip.quantize_q8_0(x, &w.q8d, &w.q8s, m.cols)?;
        }
        m.matvec(hip, None, x, Some((&w.q8d, &w.q8s)), y)
    }

    /// As [`Self::mv`] for routed expert `expert` of a fused matrix.
    fn mve(
        hip: &Hip,
        w: &Work,
        m: &Mat,
        expert: usize,
        x: &Buffer,
        y: &Buffer,
    ) -> Result<(), HipError> {
        if m.wants_q8_0() {
            hip.quantize_q8_0(x, &w.q8d, &w.q8s, m.cols)?;
        }
        m.matvec(hip, Some(expert), x, Some((&w.q8d, &w.q8s)), y)
    }

    /// One token through the device layers; the residual stream is left in `work.x`.
    fn device_layers_step(&mut self, pos: u32) -> Result<(), HipError> {
        let hp = &self.cpu.hp;
        let (e, nh, nope, rp, kl, vd) =
            (hp.n_embd, hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
        let (kd, eps) = (nope + rp, hp.eps);
        let hip = &self.hip;
        let w = &mut self.work;
        for (il, layer) in self.layers.iter().enumerate() {
            hip.rms_norm(&w.x, &layer.attn_norm, e, eps, &w.cur)?;
            // the projections of the attention
            match &layer.query {
                Query::Plain(wq) => Self::mv(hip, w, wq, &w.cur, &w.q)?,
                Query::Lora { a, norm, b } => {
                    Self::mv(hip, w, a, &w.cur, &w.a)?;
                    hip.rms_norm(&w.a, norm, hp.q_lora, eps, &w.an)?;
                    Self::mv(hip, w, b, &w.an, &w.q)?;
                }
            }
            Self::mv(hip, w, &layer.wkv_a, &w.cur, &w.kv)?;
            let (mut iq, mut ik, mut iw) = (Vec::new(), Vec::new(), Vec::new());
            if let (Some(ixh), Some(ixl)) = (&hp.indexer, &layer.indexer) {
                Self::mv(hip, w, &ixl.q_b, &w.an, &w.iq)?;
                Self::mv(hip, w, &ixl.k, &w.cur, &w.ik)?;
                Self::mv(hip, w, &ixl.proj, &w.cur, &w.iw)?;
                iq = hip.download_f32(&w.iq, ixh.n_head * ixh.head_dim)?;
                ik = hip.download_f32(&w.ik, ixh.head_dim)?;
                iw = hip.download_f32(&w.iw, ixh.n_head)?;
            }
            let proj = AttnProjections {
                q: hip.download_f32(&w.q, nh * kd)?,
                kv: hip.download_f32(&w.kv, kl + rp)?,
                idx_q: iq,
                idx_k_raw: ik,
                idx_wts: iw,
            };
            // the stateful core, on the host
            let att = self.cpu.attend_projected(il, &mut self.state, pos, proj);
            hip.upload_f32(&w.att, &att)?;
            Self::mv(hip, w, &layer.wo, &w.att, &w.mixed)?;
            hip.add_inplace(&w.mixed, &w.x, e)?;
            hip.rms_norm(&w.mixed, &layer.ffn_norm, e, eps, &w.cur)?;
            match &layer.ffn {
                DFfn::Dense(d) => {
                    let DDense { gate, up, down } = &**d;
                    Self::mv(hip, w, gate, &w.cur, &w.gate)?;
                    Self::mv(hip, w, up, &w.cur, &w.up)?;
                    hip.silu_mul(&w.gate, &w.up, hp.n_ff)?;
                    Self::mv(hip, w, down, &w.gate, &w.ffn)?;
                }
                DFfn::Moe(moe) => {
                    let DMoe {
                        router,
                        gate,
                        up,
                        down,
                        sh_gate,
                        sh_up,
                        sh_down,
                    } = &**moe;
                    Self::mv(hip, w, router, &w.cur, &w.logits)?;
                    let logits = hip.download_f32(&w.logits, hp.n_expert)?;
                    let (sel, weights) = self
                        .cpu
                        .route_logits(il, &logits)
                        .ok_or_else(|| HipError::Invalid("a MoE layer without routing".into()))?;
                    hip.fill_zero(&w.ffn, e)?;
                    for (&expert, &weight) in sel.iter().zip(&weights) {
                        Self::mve(hip, w, gate, expert, &w.cur, &w.gate)?;
                        Self::mve(hip, w, up, expert, &w.cur, &w.up)?;
                        hip.silu_mul(&w.gate, &w.up, hp.n_ff_exp)?;
                        Self::mve(hip, w, down, expert, &w.gate, &w.tmp)?;
                        hip.axpy_weight(&w.ffn, &w.tmp, weight, e)?;
                    }
                    let shared = hp.n_ff_exp * hp.n_expert_shared;
                    Self::mv(hip, w, sh_gate, &w.cur, &w.sgate)?;
                    Self::mv(hip, w, sh_up, &w.cur, &w.sup)?;
                    hip.silu_mul(&w.sgate, &w.sup, shared)?;
                    Self::mv(hip, w, sh_down, &w.sgate, &w.tmp)?;
                    hip.add_inplace(&w.ffn, &w.tmp, e)?;
                }
            }
            hip.add_inplace(&w.mixed, &w.ffn, e)?;
            std::mem::swap(&mut w.x, &mut w.mixed);
        }
        let _ = vd;
        Ok(())
    }

    fn step(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, HipError> {
        if self.pos >= self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        let pos = self.pos as u32;
        let row = self.cpu.embed(token).map_err(model_error)?;
        self.hip.upload_f32(&self.work.x, &row)?;
        self.device_layers_step(pos)?;
        let n = self.cpu.hp.n_layer;
        if let Some((norm, output)) = &self.head {
            self.pos += 1;
            self.state.pos = self.pos as u32;
            if !want_logits {
                return Ok(Vec::new());
            }
            let w = &self.work;
            self.hip
                .rms_norm(&w.x, norm, self.cpu.hp.n_embd, self.cpu.hp.eps, &w.cur)?;
            Self::mv(&self.hip, w, output, &w.cur, &w.out)?;
            return self.hip.download_f32(&w.out, self.cpu.hp.n_vocab);
        }
        let mut hidden = self.hip.download_f32(&self.work.x, self.cpu.hp.n_embd)?;
        if self.layers.len() < n {
            hidden = self
                .cpu
                .forward_layers(&mut self.state, hidden, self.layers.len()..n, pos)
                .map_err(model_error)?;
        }
        self.pos += 1;
        self.state.pos = self.pos as u32;
        if want_logits {
            self.cpu.head(&hidden).map_err(model_error)
        } else {
            Ok(Vec::new())
        }
    }

    /// One token: the logits for the next.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; any device error.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        self.step(token, true)
    }

    /// Rolls the sequence back to its first `n` positions (rejected drafts, prefix reuse). The latent cache is the host's, so this
    /// truncates it; no device state depends on the position.
    ///
    /// # Errors
    /// [`HipError::Invalid`] when `n` is past the current position.
    pub fn truncate_to(&mut self, n: usize) -> Result<(), HipError> {
        if n > self.pos {
            return Err(HipError::Invalid(format!(
                "cannot roll back to {n}: the position is {}",
                self.pos
            )));
        }
        let width = self.cpu.cache_row_width();
        for l in &mut self.state.layers {
            if let strata_engine::model::LayerState::Attn(c) = l {
                c.truncate(n * width, n);
            }
        }
        self.state.pos = n as u32;
        self.pos = n;
        Ok(())
    }

    /// The whole sequence as one host state, for a slot file or a saved session.
    ///
    /// # Errors
    /// Never (the signature matches the other families').
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        Ok(self.state.clone())
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state longer than the context.
    pub fn install_slot_state(&mut self, state: SeqState) -> Result<(), HipError> {
        let pos = state.pos as usize;
        if pos > self.context {
            return Err(HipError::Invalid(format!(
                "a state of {pos} positions does not fit the context {}",
                self.context
            )));
        }
        self.state = state;
        self.pos = pos;
        Ok(())
    }

    /// The KV bytes held now: all on the host (the latent cache is the host state's).
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        strata_engine::attention::KvUsage {
            device: None,
            host: Some(self.state.bytes() as u64),
        }
    }

    /// Consumes `tokens` without computing logits.
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        for &t in tokens {
            self.step(t, false)?;
        }
        Ok(())
    }
}
