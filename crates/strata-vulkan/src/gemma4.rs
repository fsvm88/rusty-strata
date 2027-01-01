//! `gemma4` on the native Vulkan layer (queue item 12): per-head weighted RMS norms on q/k and an unweighted one on v,
//! NEOX RoPE with optional `rope_freqs` factors, sliding-window or full causal attention with score scale 1, a
//! post-attention norm and residual, a dense GELU MLP and an optional parallel softmax-routed GELU expert branch with a
//! per-expert down scale, the post-FFW norms, the residual and an optional per-layer output scale; CPU embedding lookup
//! (scaled by sqrt(n_embd)), output norm/head and host logit soft-capping. One token at a time for now; slots use the
//! CPU engine's `gemma4` kind (`Slot::encode_gemma4`). Matrix kinds: F32/F16/BF16, Q8_0, Q5_0 repack and
//! Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (Q5_1 and remaining IQ kinds are refused; the fetched Gemma 4 26B file uses Q5_1).
//!
//! The attention kernel is the shared `gptoss::attention_sink_window` with a `-inf` sink and scale 1; `gemma4::gelu_mul`
//! and `gemma4::scale` are the two new rust-gpu kernels.

use strata_engine::gemma4::Gemma4;
use strata_engine::model::SeqState;
use strata_engine::rope::theta_scale;
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::pooled::{ExpertTensor, Experts, LayerExperts, Routed, prepare_checked};
use crate::qwen35::{
    ActScratch, Dev, Mat, Pipes, bytes_f32, d, err, f32s, matvec_rows, pc, rmsnorm, vec_f32, zero,
};
use crate::seq::{
    AttnKv, MatShape, WeightRule, download_attn, install_attn, load_checked, submit_with,
    validate_tokens,
};
use crate::{Bind, Buffer, HostBuffer, Recorder, VkError, Vulkan};

fn allowed_gemma4(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q8_0
            | GgmlType::Q5_0
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq4Xs
            | GgmlType::Iq4Nl
    )
}

fn load_mat_ex(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    base_row: usize,
    expert: Option<(usize, usize)>,
) -> Result<Mat, VkError> {
    let shape = MatShape {
        cols,
        rows,
        base_row,
        expert,
    };
    let rule = WeightRule {
        arch: "gemma4",
        role: "matrix",
        allowed: &|ty| allowed_gemma4(ty),
    };
    load_checked(vk, set, name, shape, &rule)
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<Mat, VkError> {
    load_mat_ex(vk, set, name, cols, rows, 0, None)
}

fn upload_f32(vk: &Vulkan, v: &[f32]) -> Result<Buffer, VkError> {
    let buf = vk.buffer((4 * v.len().max(1)) as u64)?;
    vk.upload(&buf, &f32s(v))?;
    Ok(buf)
}

/// The `(cos, sin)` table of a NEOX rope at `pos` (the CPU engine's `Gemma4::rope`).
fn rope_table(pos: usize, n_rot: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    let half = n_rot / 2;
    let theta_scale = theta_scale(base, n_rot);
    let mut theta = pos as f32;
    let mut out = Vec::with_capacity(n_rot);
    for i in 0..half {
        let ff = factors.map_or(1.0, |f| f[i]);
        let a = theta / ff;
        out.push(a.cos());
        out.push(a.sin());
        theta *= theta_scale;
    }
    out
}

struct MoeW {
    router: Mat,
    router_norm: Buffer,
    pre_norm_2: Buffer,
    post_norm_1: Buffer,
    post_norm_2: Buffer,
    down_scale: Option<Vec<f32>>,
}

struct GmLayer {
    attn_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Option<Mat>,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    post_norm: Buffer,
    ffn_norm: Buffer,
    gate: Mat,
    up: Mat,
    down: Mat,
    post_ffw_norm: Buffer,
    moe: Option<MoeW>,
    out_scale: Option<f32>,
    kc: Buffer,
    vc: Buffer,
    swa: bool,
    hd: usize,
    n_head_kv: usize,
}

struct Work {
    x: Buffer,
    norm: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    qrot: Buffer,
    att: Buffer,
    mixed: Buffer,
    post: Buffer,
    attn_out: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    mlp: Buffer,
    moe_in: Buffer,
    router_logits: Buffer,
    route_probs: Buffer,
    route_ids: Buffer,
    /// The route ids, copied here by each routed layer's block: the host reads them once that submission has finished.
    route_host: HostBuffer,
    wts: Buffer,
    down_all: Buffer,
    routed: Buffer,
    post1: Buffer,
    post2: Buffer,
    combined: Buffer,
    zero: Buffer,
}

impl Work {
    #[allow(
        clippy::too_many_arguments,
        reason = "the work buffers are sized from the model's dimensions in one place"
    )]
    fn new(
        vk: &Vulkan,
        e: usize,
        qdim: usize,
        kvdim: usize,
        max_ff: usize,
        ne: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer((4 * n.max(1)) as u64) };
        Ok(Self {
            x: b(e)?,
            norm: b(e)?,
            qraw: b(qdim)?,
            kraw: b(kvdim)?,
            vraw: b(kvdim)?,
            q: b(qdim)?,
            k: b(kvdim)?,
            v: b(kvdim)?,
            qrot: b(qdim)?,
            att: b(qdim)?,
            mixed: b(e)?,
            post: b(e)?,
            attn_out: b(e)?,
            g: b(max_ff)?,
            u: b(max_ff)?,
            act: b(max_ff)?,
            mlp: b(e)?,
            moe_in: b(e)?,
            router_logits: b(ne.max(1))?,
            route_probs: b(ne.max(1))?,
            route_ids: b(k.max(1))?,
            route_host: vk.host_readback_mapped((4 * k.max(1)) as u64)?,
            wts: b(k.max(1))?,
            down_all: b(k.max(1) * e)?,
            routed: b(e)?,
            post1: b(e)?,
            post2: b(e)?,
            combined: b(e)?,
            zero: zero(vk, (4 * e.max(1)) as u64)?,
        })
    }
}

/// A loaded `gemma4` model on one native Vulkan device (queue item 12).
pub struct Gemma4Vk<'a> {
    model: Gemma4<'a>,
    id: String,
    /// `None` for a model without routed experts.
    experts: Option<Experts>,
    set: &'a GgufSet,
    layers: Vec<GmLayer>,
    pipes: Pipes,
    scratch: ActScratch,
    work: Work,
    cs_swa: Buffer,
    cs_full: Buffer,
    ones: Buffer,
    neg_sinks: Buffer,
    output_norm: Buffer,
    output: Mat,
    head_normed: Buffer,
    head_scratch: ActScratch,
    logits: Buffer,
    max_ctx: usize,
    pos: usize,
    /// Declared last: buffers and pipelines above free themselves on drop and need the device alive.
    vk: Vulkan,
}

impl<'a> Gemma4Vk<'a> {
    /// Loads a `gemma4` file for at most `max_ctx` tokens.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported weight kind, head width above 256, router shape outside the kernel's range, or a
    /// shader/device allocation failure.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        Self::open_pooled(set, max_ctx, u64::MAX)
    }

    /// As [`Self::open`], with at most `expert_budget` bytes of routed experts on the device (ADR 0063): the experts
    /// that fit are loaded now, the others when a token is routed to them.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_pooled(
        set: &'a GgufSet,
        max_ctx: usize,
        expert_budget: u64,
    ) -> Result<Self, VkError> {
        if max_ctx == 0 {
            return Err(err("context must be at least one cell"));
        }
        let model = Gemma4::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        let hd_max = hp.head_dim.max(hp.head_dim_swa);
        if hd_max > 256 {
            return Err(err(format!(
                "gemma4 head width {hd_max} exceeds the 256 the attention kernel holds"
            )));
        }
        if hp.n_expert > 0 && (hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8) {
            return Err(err(format!(
                "the route_fast kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let nh = hp.n_head;
        let moe = hp.n_expert > 0;
        let pipes = Pipes::load(&vk, false, true, moe, e)?;
        let mut qdim_max = 0usize;
        let mut kvdim_max = 0usize;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let swa = model.is_swa(il);
            let hd = if swa { hp.head_dim_swa } else { hp.head_dim };
            let kvdim = model.kv_row_width(il);
            let nkv = kvdim / hd;
            let qdim = nh * hd;
            qdim_max = qdim_max.max(qdim);
            kvdim_max = kvdim_max.max(kvdim);
            let attn_norm = vec_f32(&vk, set, &t("attn_norm.weight"), e)?;
            let q = load_mat(&vk, set, &t("attn_q.weight"), e, qdim)?;
            let k = load_mat(&vk, set, &t("attn_k.weight"), e, kvdim)?;
            let v = if set.tensor_info(&t("attn_v.weight")).is_some() {
                Some(load_mat(&vk, set, &t("attn_v.weight"), e, kvdim)?)
            } else {
                None
            };
            let o = load_mat(&vk, set, &t("attn_output.weight"), qdim, e)?;
            let q_norm = vec_f32(&vk, set, &t("attn_q_norm.weight"), hd)?;
            let k_norm = vec_f32(&vk, set, &t("attn_k_norm.weight"), hd)?;
            let post_norm = vec_f32(&vk, set, &t("post_attention_norm.weight"), e)?;
            let ffn_norm = vec_f32(&vk, set, &t("ffn_norm.weight"), e)?;
            let gate = load_mat(&vk, set, &t("ffn_gate.weight"), e, hp.n_ff)?;
            let up = load_mat(&vk, set, &t("ffn_up.weight"), e, hp.n_ff)?;
            let down = load_mat(&vk, set, &t("ffn_down.weight"), hp.n_ff, e)?;
            let post_ffw_norm = vec_f32(&vk, set, &t("post_ffw_norm.weight"), e)?;
            let moe_w = if set.tensor_info(&t("ffn_gate_inp.weight")).is_some() {
                let ne = hp.n_expert;
                let inv = 1.0 / (e as f32).sqrt();
                let scale = set
                    .values(&t("ffn_gate_inp.scale"), e)
                    .map_err(|e| err(format!("ffn_gate_inp.scale: {e}")))?;
                let router_norm: Vec<f32> = scale.iter().map(|s| s * inv).collect();
                let router = load_mat(&vk, set, &t("ffn_gate_inp.weight"), e, ne)?;
                let pre_norm_2 = vec_f32(&vk, set, &t("pre_ffw_norm_2.weight"), e)?;
                let post_norm_1 = vec_f32(&vk, set, &t("post_ffw_norm_1.weight"), e)?;
                let post_norm_2 = vec_f32(&vk, set, &t("post_ffw_norm_2.weight"), e)?;
                let down_scale = if set.tensor_info(&t("ffn_down_exps.scale")).is_some() {
                    Some(
                        set.values(&t("ffn_down_exps.scale"), ne)
                            .map_err(|e| err(format!("ffn_down_exps.scale: {e}")))?,
                    )
                } else {
                    None
                };
                Some(MoeW {
                    router,
                    router_norm: upload_f32(&vk, &router_norm)?,
                    pre_norm_2,
                    post_norm_1,
                    post_norm_2,
                    down_scale,
                })
            } else {
                None
            };
            let out_scale = if set.tensor_info(&t("layer_output_scale.weight")).is_some() {
                Some(
                    set.values(&t("layer_output_scale.weight"), 1)
                        .map_err(|e| err(format!("layer_output_scale.weight: {e}")))?[0],
                )
            } else {
                None
            };
            let kc = zero(&vk, (4 * max_ctx * kvdim) as u64)?;
            let vc = zero(&vk, (4 * max_ctx * kvdim) as u64)?;
            layers.push(GmLayer {
                attn_norm,
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                post_norm,
                ffn_norm,
                gate,
                up,
                down,
                post_ffw_norm,
                moe: moe_w,
                out_scale,
                kc,
                vc,
                swa,
                hd,
                n_head_kv: nkv,
            });
        }
        let max_cols = e.max(qdim_max).max(kvdim_max).max(hp.n_ff).max(hp.n_ff_exp);
        let scratch = ActScratch::new(&vk, max_cols, 1)?;
        let work = Work::new(
            &vk,
            e,
            qdim_max,
            kvdim_max,
            hp.n_ff.max(hp.n_ff_exp),
            hp.n_expert,
            hp.n_expert_used.max(1),
        )?;
        let cs_swa = zero(&vk, (4 * hp.n_rot_swa.max(1)) as u64)?;
        let cs_full = zero(&vk, (4 * hp.n_rot.max(1)) as u64)?;
        let ones = upload_f32(&vk, &vec![1.0; hd_max.max(1)])?;
        let neg_sinks = upload_f32(&vk, &vec![f32::NEG_INFINITY; nh])?;
        let output_norm = vec_f32(&vk, set, "output_norm.weight", e)?;
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab)?;
        let head_normed = zero(&vk, (4 * e) as u64)?;
        let head_scratch = ActScratch::new(&vk, e, 1)?;
        let logits = zero(&vk, (4 * hp.n_vocab) as u64)?;
        // the experts last: what they may take is what the rest has left
        let (e, ff) = (hp.n_embd, hp.n_ff_exp);
        let tensors = (0..hp.n_layer)
            .map(|il| {
                let name = |n: &str| format!("blk.{il}.{n}.weight");
                let (gate, up, down) = (
                    name("ffn_gate_exps"),
                    name("ffn_up_exps"),
                    name("ffn_down_exps"),
                );
                // one tensor holds the gate rows and then the up rows in the fused layout
                let fused = name("ffn_gate_up_exps");
                let (gate, up, up_row) = if set.tensor_info(&fused).is_some() {
                    (fused.clone(), fused, ff)
                } else {
                    (gate, up, 0)
                };
                if set.tensor_info(&down).is_none() {
                    return LayerExperts(Vec::new());
                }
                let tensor = |name, cols, rows, base_row| ExpertTensor {
                    name,
                    cols,
                    rows,
                    base_row,
                };
                LayerExperts(vec![
                    tensor(gate, e, ff, 0),
                    tensor(up, e, ff, up_row),
                    tensor(down, ff, e, 0),
                ])
            })
            .collect();
        let experts = if hp.n_expert > 0 {
            let experts = Experts::new(
                set,
                |set, t, expert| prepare_checked(set, t, expert, "gemma4", allowed_gemma4),
                hp.n_expert,
                tensors,
                expert_budget,
            )?;
            experts.fill_all(&vk, set)?;
            Some(experts)
        } else {
            None
        };
        let id = set.model_id().to_string();
        Ok(Self {
            experts,
            set,
            model,
            id,
            layers,
            pipes,
            scratch,
            work,
            cs_swa,
            cs_full,
            ones,
            neg_sinks,
            output_norm,
            output,
            head_normed,
            head_scratch,
            logits,
            max_ctx,
            pos: 0,
            vk,
        })
    }

    /// What [`crate::ExpertTier`] works on.
    pub(crate) fn pooled_parts(&self) -> Option<(&Vulkan, &GgufSet, &Experts)> {
        self.experts.as_ref().map(|x| (&self.vk, self.set, x))
    }

    /// Tokens already run in the current sequence.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.pos
    }

    /// The model fingerprint stored in slot files.
    #[must_use]
    pub fn model_id(&self) -> String {
        self.id.clone()
    }

    /// Vocabulary rows of the model head.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.model.hp.n_vocab
    }

    /// Number of transformer layers.
    #[must_use]
    pub fn n_layer(&self) -> usize {
        self.layers.len()
    }

    /// Routed experts per MoE layer (`0` for a dense model).
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Tokens one batched prefill piece takes (sequential token loop for now).
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        1
    }

    /// KV bytes the sequence holds at its current position (f32 keys and values, per-layer widths).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let sum: usize = self.layers.iter().map(|l| l.n_head_kv * l.hd).sum();
        self.pos * sum * 2 * 4
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let sum: usize = self.layers.iter().map(|l| l.n_head_kv * l.hd).sum();
        1024 + self.pos * 4 + 8 * self.pos * sum
    }

    /// Starts a new sequence: clears every layer's KV cache and the position.
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub fn reset(&mut self) -> Result<(), VkError> {
        for layer in &self.layers {
            self.vk.fill_zero(&layer.kc)?;
            self.vk.fill_zero(&layer.vc)?;
        }
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        validate_tokens(tokens, self.model.hp.n_vocab, self.pos, self.max_ctx)
    }

    fn mv(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &Mat,
        x: &Buffer,
        y: Bind<'_>,
    ) -> Result<(), VkError> {
        matvec_rows(dev, &self.scratch, rec, m, Bind::all(x), y, 1)
    }

    fn add(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        a: &Buffer,
        b: &Buffer,
        out: &Buffer,
    ) -> Result<(), VkError> {
        let e = self.model.hp.n_embd;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[Bind::all(a), Bind::all(b), Bind::all(out)],
            &pc(&[e as u32]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn gelu_mul(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        gate: &Buffer,
        up: &Buffer,
        out: &Buffer,
        n: usize,
    ) -> Result<(), VkError> {
        let pipe = dev
            .pipes
            .gelu_mul
            .as_ref()
            .ok_or_else(|| err("gemma4 gelu_mul pipeline missing"))?;
        d(
            dev.vk,
            rec,
            pipe,
            &[Bind::all(gate), Bind::all(up), Bind::all(out)],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    fn scale(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        out: Bind<'_>,
        n: usize,
        sc: f32,
    ) -> Result<(), VkError> {
        let pipe = dev
            .pipes
            .scale
            .as_ref()
            .ok_or_else(|| err("gemma4 scale pipeline missing"))?;
        d(
            dev.vk,
            rec,
            pipe,
            &[out],
            &pc(&[n as u32, sc.to_bits()]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    /// Records layer `il` at `pos` over the row in `x`: the attention block, then the dense MLP, or (a routed layer) the
    /// router and the route ids, which are copied to `route_host` for the host to read once this submission has finished.
    /// Returns whether the layer is routed. Nothing is submitted here.
    fn record_block(&self, rec: &mut Recorder, il: usize, pos: usize) -> Result<bool, VkError> {
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let hp = self.model.hp.clone();
        let e = hp.n_embd;
        let eps = hp.eps;
        (|| -> Result<bool, VkError> {
            let layer = &self.layers[il];
            let hd = layer.hd;
            let nkv = layer.n_head_kv;
            let nh = hp.n_head;
            let qdim = nh * hd;
            let kvdim = nkv * hd;
            let n_rot = if layer.swa { hp.n_rot_swa } else { hp.n_rot };
            rmsnorm(
                dev.vk,
                rec,
                &dev.pipes.rmsnorm,
                &self.work.x,
                &layer.attn_norm,
                &self.work.norm,
                e,
                1,
                eps,
            )?;
            self.mv(
                &dev,
                rec,
                &layer.q,
                &self.work.norm,
                Bind::all(&self.work.qraw),
            )?;
            self.mv(
                &dev,
                rec,
                &layer.k,
                &self.work.norm,
                Bind::all(&self.work.kraw),
            )?;
            match &layer.v {
                Some(wv) => self.mv(&dev, rec, wv, &self.work.norm, Bind::all(&self.work.vraw))?,
                None => {
                    let copy = dev
                        .pipes
                        .copy_rows
                        .as_ref()
                        .ok_or_else(|| err("copy_rows pipeline missing"))?;
                    d(
                        dev.vk,
                        rec,
                        copy,
                        &[Bind::all(&self.work.kraw), Bind::all(&self.work.vraw)],
                        &pc(&[kvdim as u32, kvdim as u32, 0]),
                        [(kvdim as u32).div_ceil(256).max(1), 1, 1],
                    )?;
                }
            }
            rmsnorm(
                dev.vk,
                rec,
                &dev.pipes.rmsnorm,
                &self.work.qraw,
                &layer.q_norm,
                &self.work.q,
                hd,
                nh,
                eps,
            )?;
            rmsnorm(
                dev.vk,
                rec,
                &dev.pipes.rmsnorm,
                &self.work.kraw,
                &layer.k_norm,
                &self.work.k,
                hd,
                nkv,
                eps,
            )?;
            rmsnorm(
                dev.vk,
                rec,
                &dev.pipes.rmsnorm,
                &self.work.vraw,
                &self.ones,
                &self.work.v,
                hd,
                nkv,
                eps,
            )?;
            let rope = dev
                .pipes
                .rope
                .as_ref()
                .ok_or_else(|| err("rope_neox pipeline missing"))?;
            let cs = if layer.swa {
                &self.cs_swa
            } else {
                &self.cs_full
            };
            d(
                dev.vk,
                rec,
                rope,
                &[
                    Bind::all(&self.work.q),
                    Bind::all(cs),
                    Bind::all(&self.work.qrot),
                ],
                &pc(&[nh as u32, hd as u32, n_rot as u32, qdim as u32, 0, 1]),
                [(qdim as u32).div_ceil(64).max(1), 1, 1],
            )?;
            d(
                dev.vk,
                rec,
                rope,
                &[Bind::all(&self.work.k), Bind::all(cs), Bind::all(&layer.kc)],
                &pc(&[
                    nkv as u32,
                    hd as u32,
                    n_rot as u32,
                    kvdim as u32,
                    pos as u32,
                    1,
                ]),
                [(kvdim as u32).div_ceil(64).max(1), 1, 1],
            )?;
            let copy = dev
                .pipes
                .copy_rows
                .as_ref()
                .ok_or_else(|| err("copy_rows pipeline missing"))?;
            d(
                dev.vk,
                rec,
                copy,
                &[Bind::all(&self.work.v), Bind::all(&layer.vc)],
                &pc(&[kvdim as u32, kvdim as u32, pos as u32]),
                [(kvdim as u32).div_ceil(256).max(1), 1, 1],
            )?;
            let attn_pipe = dev
                .pipes
                .gptoss_attention
                .as_ref()
                .ok_or_else(|| err("gemma4 attention pipeline missing"))?;
            let window = if layer.swa { hp.window } else { 0 };
            d(
                dev.vk,
                rec,
                attn_pipe,
                &[
                    Bind::all(&self.work.qrot),
                    Bind::all(&layer.kc),
                    Bind::all(&layer.vc),
                    Bind::all(&self.work.att),
                    Bind::all(&self.neg_sinks),
                ],
                &pc(&[
                    nh as u32,
                    nkv as u32,
                    hd as u32,
                    pos as u32,
                    1.0f32.to_bits(),
                    1,
                    window as u32,
                ]),
                [nh as u32, 1, 1],
            )?;
            self.mv(
                &dev,
                rec,
                &layer.o,
                &self.work.att,
                Bind::all(&self.work.mixed),
            )?;
            rmsnorm(
                dev.vk,
                rec,
                &dev.pipes.rmsnorm,
                &self.work.mixed,
                &layer.post_norm,
                &self.work.post,
                e,
                1,
                eps,
            )?;
            self.add(
                &dev,
                rec,
                &self.work.post,
                &self.work.x,
                &self.work.attn_out,
            )?;
            rmsnorm(
                dev.vk,
                rec,
                &dev.pipes.rmsnorm,
                &self.work.attn_out,
                &layer.ffn_norm,
                &self.work.norm,
                e,
                1,
                eps,
            )?;
            self.mv(
                &dev,
                rec,
                &layer.gate,
                &self.work.norm,
                Bind::all(&self.work.g),
            )?;
            self.mv(
                &dev,
                rec,
                &layer.up,
                &self.work.norm,
                Bind::all(&self.work.u),
            )?;
            self.gelu_mul(
                &dev,
                rec,
                &self.work.g,
                &self.work.u,
                &self.work.act,
                hp.n_ff,
            )?;
            self.mv(
                &dev,
                rec,
                &layer.down,
                &self.work.act,
                Bind::all(&self.work.mlp),
            )?;
            if let Some(m) = &layer.moe {
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &self.work.attn_out,
                    &m.router_norm,
                    &self.work.moe_in,
                    e,
                    1,
                    eps,
                )?;
                self.mv(
                    &dev,
                    rec,
                    &m.router,
                    &self.work.moe_in,
                    Bind::all(&self.work.router_logits),
                )?;
                let route = dev
                    .pipes
                    .route
                    .as_ref()
                    .ok_or_else(|| err("route_fast pipeline missing"))?;
                d(
                    dev.vk,
                    rec,
                    route,
                    &[
                        Bind::all(&self.work.router_logits),
                        Bind::all(&self.work.route_probs),
                        Bind::all(&self.work.route_ids),
                        Bind::all(&self.work.wts),
                    ],
                    &pc(&[hp.n_expert as u32, hp.n_expert_used as u32, 1, 0]),
                    [1, 1, 1],
                )?;
                let bytes = (4 * hp.n_expert_used) as u64;
                dev.vk.copy_range(
                    rec,
                    Bind::range(&self.work.route_ids, 0, bytes),
                    Bind::range(self.work.route_host.buffer(), 0, bytes),
                    bytes,
                );
                dev.vk.barrier(rec);
            } else {
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &self.work.mlp,
                    &layer.post_ffw_norm,
                    &self.work.post,
                    e,
                    1,
                    eps,
                )?;
                self.add(
                    &dev,
                    rec,
                    &self.work.post,
                    &self.work.attn_out,
                    &self.work.x,
                )?;
                if let Some(sc) = layer.out_scale {
                    self.scale(&dev, rec, Bind::all(&self.work.x), e, sc)?;
                }
            }
            Ok(self.layers[il].moe.is_some())
        })()
    }

    /// Records layers `from..` at `pos` into `rec`: the blocks in full, up to and including the first routed layer's
    /// block. Returns that layer; its expert batches are the caller's to submit. After the last layer, returns `None`,
    /// with the head over `x` recorded when `head` is set.
    fn record_span(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        from: usize,
        pos: usize,
        head: bool,
    ) -> Result<Option<usize>, VkError> {
        for il in from..self.layers.len() {
            if self.record_block(rec, il, pos)? {
                return Ok(Some(il));
            }
        }
        if head {
            self.record_head(dev, rec)?;
        }
        Ok(None)
    }

    /// Records the output norm and the head over the row in `x` into `logits`.
    fn record_head(&self, dev: &Dev, rec: &mut Recorder) -> Result<(), VkError> {
        let hp = &self.model.hp;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &self.work.x,
            &self.output_norm,
            &self.head_normed,
            hp.n_embd,
            1,
            hp.eps,
        )?;
        matvec_rows(
            dev,
            &self.head_scratch,
            rec,
            &self.output,
            Bind::all(&self.head_normed),
            Bind::all(&self.logits),
            1,
        )
    }

    /// Runs one token with one host wait per routed layer (ADR 0064, step A). The embedding and both rope tables go up in
    /// one submission, then the first span in a second. Each routed layer's expert batches run on its host-read route ids:
    /// every batch but the last is a submission of its own, and the last also records the combine, the residual add and the
    /// next span, or the head after the last layer. Position advances only after the last submission has finished.
    fn run_token(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, VkError> {
        let hp = self.model.hp.clone();
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        let pos = self.pos;
        let swa = rope_table(pos, hp.n_rot_swa, hp.rope_base_swa, None);
        let full = rope_table(pos, hp.n_rot, hp.rope_base, self.model.rope_freqs());
        let (xb, swab, fullb) = (f32s(&x), f32s(&swa), f32s(&full));
        self.vk.upload_many_separate(&[
            (&self.work.x, 0, xb.as_slice()),
            (&self.cs_swa, 0, swab.as_slice()),
            (&self.cs_full, 0, fullb.as_slice()),
        ])?;
        let (e, k, n_expert, eps) = (hp.n_embd, hp.n_expert_used, hp.n_expert, hp.eps);
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let mut next = None;
        submit_with(&self.vk, |rec| {
            next = self.record_span(&dev, rec, 0, pos, want_logits)?;
            Ok(())
        })?;
        while let Some(il) = next {
            let raw = self.work.route_host.read(0, 4 * k)?;
            let ids: Vec<usize> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c) as usize)
                .collect();
            for &id in &ids {
                if id >= n_expert {
                    return Err(err(format!(
                        "gemma4 router selected expert {id} outside {n_expert} experts"
                    )));
                }
            }
            let nff = hp.n_ff_exp;
            let experts = self
                .experts
                .as_ref()
                .ok_or_else(|| err("a routed layer has no experts"))?;
            // checks the ids, and counts the route
            let routed = Routed::new(std::slice::from_ref(&ids), k, n_expert)?;
            let mut first = true;
            let mut chained = None;
            experts.run_batches(&self.vk, self.set, il, &routed, |held, last| {
                let res = submit_with(&self.vk, |rec| {
                    let layer = &self.layers[il];
                    let Some(m) = &layer.moe else {
                        return Err(err("a routed layer has no router"));
                    };
                    if first {
                        rmsnorm(
                            dev.vk,
                            rec,
                            &dev.pipes.rmsnorm,
                            &self.work.attn_out,
                            &m.pre_norm_2,
                            &self.work.moe_in,
                            e,
                            1,
                            eps,
                        )?;
                    }
                    for &(id, ex) in held {
                        let slot = ids
                            .iter()
                            .position(|&i| i == id)
                            .ok_or_else(|| err(format!("expert {id} was not routed to")))?;
                        self.mv(
                            &dev,
                            rec,
                            &ex.mats[0],
                            &self.work.moe_in,
                            Bind::all(&self.work.g),
                        )?;
                        self.mv(
                            &dev,
                            rec,
                            &ex.mats[1],
                            &self.work.moe_in,
                            Bind::all(&self.work.u),
                        )?;
                        self.gelu_mul(&dev, rec, &self.work.g, &self.work.u, &self.work.act, nff)?;
                        let off = (slot * e * 4) as u64;
                        let len = (e * 4) as u64;
                        self.mv(
                            &dev,
                            rec,
                            &ex.mats[2],
                            &self.work.act,
                            Bind::range(&self.work.down_all, off, len),
                        )?;
                        if let Some(sc) = &m.down_scale {
                            self.scale(
                                &dev,
                                rec,
                                Bind::range(&self.work.down_all, off, len),
                                e,
                                sc[id],
                            )?;
                        }
                    }
                    if last {
                        let combine = dev
                            .pipes
                            .moe_combine
                            .as_ref()
                            .ok_or_else(|| err("moe_combine pipeline missing"))?;
                        d(
                            dev.vk,
                            rec,
                            combine,
                            &[
                                Bind::all(&self.work.zero),
                                Bind::all(&self.work.down_all),
                                Bind::all(&self.work.wts),
                                Bind::all(&self.work.zero),
                                Bind::all(&self.work.zero),
                                Bind::all(&self.work.routed),
                            ],
                            &pc(&[e as u32, k as u32, 0, 0]),
                            [(e as u32).div_ceil(64).max(1), 1, 1],
                        )?;
                        rmsnorm(
                            dev.vk,
                            rec,
                            &dev.pipes.rmsnorm,
                            &self.work.mlp,
                            &m.post_norm_1,
                            &self.work.post1,
                            e,
                            1,
                            eps,
                        )?;
                        rmsnorm(
                            dev.vk,
                            rec,
                            &dev.pipes.rmsnorm,
                            &self.work.routed,
                            &m.post_norm_2,
                            &self.work.post2,
                            e,
                            1,
                            eps,
                        )?;
                        self.add(
                            &dev,
                            rec,
                            &self.work.post1,
                            &self.work.post2,
                            &self.work.combined,
                        )?;
                        rmsnorm(
                            dev.vk,
                            rec,
                            &dev.pipes.rmsnorm,
                            &self.work.combined,
                            &layer.post_ffw_norm,
                            &self.work.post,
                            e,
                            1,
                            eps,
                        )?;
                        self.add(
                            &dev,
                            rec,
                            &self.work.post,
                            &self.work.attn_out,
                            &self.work.x,
                        )?;
                        if let Some(sc) = layer.out_scale {
                            self.scale(&dev, rec, Bind::all(&self.work.x), e, sc)?;
                        }
                        chained = Some(self.record_span(&dev, rec, il + 1, pos, want_logits)?);
                    }
                    Ok(())
                });
                first = false;
                res
            })?;
            next = chained.ok_or_else(|| err("no expert batch ran for a routed layer"))?;
        }
        let mut logits = if want_logits {
            bytes_f32(&self.vk.download(&self.logits, 4 * hp.n_vocab as u64)?)
        } else {
            Vec::new()
        };
        if want_logits && hp.softcap != 0.0 {
            let c = hp.softcap;
            logits.iter_mut().for_each(|v| *v = (*v / c).tanh() * c);
        }
        self.pos += 1;
        Ok(logits)
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    ///
    /// # Errors
    /// [`VkError`] for an out-of-vocabulary token, a full context, or a device failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        self.run_token(token, true)
    }

    /// Feeds a prompt sequentially and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let mut last = Vec::new();
        for (i, &token) in tokens.iter().enumerate() {
            last = self.run_token(token, i + 1 == tokens.len())?;
        }
        Ok(last)
    }

    /// The sequence as the CPU engine's state: one f32 KV cache per layer of that layer's row width.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        download_attn(&self.vk, &self.attn_kv(), self.pos)
    }

    /// Replaces the sequence with `st`; every layer must be an attention cache of `pos` whole f32 rows of that
    /// layer's width.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model or an upload failure.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        let pos = install_attn(&self.vk, &self.attn_kv(), st, self.max_ctx)?;
        self.pos = pos;
        Ok(())
    }

    fn attn_kv(&self) -> Vec<AttnKv<'_>> {
        self.layers
            .iter()
            .map(|l| AttnKv {
                kc: &l.kc,
                vc: &l.vc,
                width: l.n_head_kv * l.hd,
            })
            .collect()
    }

    /// The session as a `gemma4` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_gemma4(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_gemma4(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_testkit as testkit;
    use strata_testkit::moe_trio::argmax;

    fn set_of(bytes: &[u8]) -> GgufSet {
        GgufSet::from_bytes(bytes.to_vec()).unwrap()
    }

    fn model_bytes() -> Vec<u8> {
        testkit::tiny_gemma4_with(11, &[])
    }

    fn cpu_logits(model: &Gemma4<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(scale))
        })
    }

    #[test]
    fn synthetic_gemma4_decode_and_prefill_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = Gemma4::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = Gemma4Vk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(dev.positions(), tokens.len());
        assert!(worst_rel < 2e-4, "gemma4 decode worst {worst_rel:e}");
        dev.reset().unwrap();
        let again = dev.step(tokens[0]).unwrap();
        assert_eq!(argmax(&again), argmax(&want[0]));
        assert!(worst(&again, &want[0]) < 2e-4);
        let prompt = [7u32, 19, 3];
        let mut st = model.new_state();
        let want_prefill = model.forward_batch(&mut st, &prompt).unwrap();
        dev.reset().unwrap();
        let got_prefill = dev.prefill(&prompt).unwrap();
        assert_eq!(argmax(&got_prefill), argmax(&want_prefill));
        let err = worst(&got_prefill, &want_prefill);
        assert!(err < 2e-4, "gemma4 prefill error {err:e}");
        eprintln!("gemma4 decode worst rel {worst_rel:e}, prefill {err:e}");
    }

    #[test]
    fn synthetic_gemma4_q8_experts_match_cpu() {
        let bytes = testkit::tiny_gemma4_q8(11);
        let set = set_of(&bytes);
        let model = Gemma4::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = Gemma4Vk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "q8 greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert!(worst_rel < 2e-3, "gemma4 q8 decode worst {worst_rel:e}");
        eprintln!("gemma4 q8 decode worst rel {worst_rel:e}");
    }

    #[test]
    fn synthetic_gemma4_long_prefill_and_slots_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = Gemma4::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens: Vec<u32> = (0..70u32).map(|i| (i * 7 + 3) % 96).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = Gemma4Vk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "gemma4 long prefill error {err:e}");
        let slot = dev.slot_bytes(&tokens, &got).unwrap();
        let decoded = Slot::decode(&slot, &id)
            .unwrap()
            .into_gemma4(&model)
            .unwrap();
        assert_eq!(decoded.pos, tokens.len() as u32);
        let mut b = Gemma4Vk::open(&set, 128).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        assert_eq!(b.slot_bytes(&tokens, &got).unwrap(), slot);
        let next = b.step(42).unwrap();
        assert_eq!(argmax(&next), argmax(&want_next));
        assert!(worst(&next, &want_next) < 2e-4);
    }

    #[test]
    fn synthetic_gemma4_step_has_one_wait_per_routed_layer() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let mut dev = Gemma4Vk::open(&set, 64).unwrap();
        dev.step(7).unwrap();
        let routed = dev.layers.iter().filter(|l| l.moe.is_some()).count();
        assert!(routed >= 2, "the check needs more than one routed layer");
        let before = testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = testkit::faults::waits() - before;
        // the embedding and both rope tables upload, the first span, one wait per routed layer (its last expert batch
        // carries the next span, or the head after the last layer), and the logits readback: none per routing step
        assert_eq!(
            waits,
            routed + 3,
            "a step waited {waits} times with {routed} routed layers"
        );
    }
}
