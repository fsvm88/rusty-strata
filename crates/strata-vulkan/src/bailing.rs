//! `bailingmoe3` on the native Vulkan layer (queue item 16), exact host-stateful split: the matrix projections, the
//! routed/shared/dense SwiGLU FFN matrices and the head run on the device through the shared matvec kernels; the Kimi
//! Delta Attention (conv + delta-rule recurrence, L2 norms, per-key-channel decay, output norm/gate), the absorbed MLA
//! attention core (latent cache, rope, per-head `attn_k_b`/`attn_v_b`, softmax, output gate) and the grouped/bias/
//! normalised/scaled routing stay on the host using the CPU engine's public `deltanet`/`ops` functions, so those parts
//! are exact by construction. One sync-pair per matrix product for now (simple, unoptimized; resident weights, f32 KV).
//! Slots use the CPU engine's `bailingmoe3` kind (`Slot::encode_bailingmoe3`). Matrix kinds: F32/F16/BF16, Q8_0, Q5_0
//! repack, Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL; per-head MLA matrices are dequantised to host f32.

use std::cell::RefCell;
use strata_engine::attention::KvFormat;
use strata_engine::bailingmoe3::BailingMoe3;
use strata_engine::deltanet::{conv_step, kda_step};
use strata_engine::linear::Matrix as EngineMatrix;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::ops::{dot, rms_norm_weighted, sigmoid, silu_mul, softmax};
use strata_engine::rope::{RopeScaling, rope_text_interleaved_scaling};
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

use crate::pooled::{Experts, LayerExperts, Routed, prepare_checked};
use crate::qwen35::{ActScratch, Dev, Mat, Pipes, bytes_f32, err, f32s, matvec_rows};
use crate::seq::{MatShape, Role, load_role, validate_tokens};
use crate::weights::row_bytes;
use crate::{Bind, Buffer, HostBuffer, VkError, Vulkan};

fn load_mat_ex(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    expert: Option<(usize, usize)>,
) -> Result<Mat, VkError> {
    let shape = MatShape {
        cols,
        rows,
        base_row: 0,
        expert,
    };
    load_role(vk, set, "bailingmoe3", Role::Matrix, name, shape)
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<Mat, VkError> {
    load_mat_ex(vk, set, name, cols, rows, None)
}

fn host_vec(set: &GgufSet, name: &str, len: usize) -> Result<Vec<f32>, VkError> {
    set.values(name, len)
        .map_err(|e| err(format!("{name}: {e}")))
}

/// Views one expert matrix (`[cols, rows, nexp]` or `[cols, rows]`) with the CPU engine's exact typed matvec.
fn host_matrix_expert<'a>(
    set: &'a GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    expert: Option<(usize, usize)>,
) -> Result<EngineMatrix<'a>, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("missing tensor {name}")))?;
    if !Role::Matrix.allowed(info.ty) {
        return Err(err(format!(
            "{name}: {:?} is not supported as a host matrix for bailingmoe3 on Vulkan",
            info.ty
        )));
    }
    let rb = row_bytes(info.ty, cols)?;
    let data = set
        .tensor_data(name)
        .map_err(|e| err(format!("{name}: {e}")))?;
    let (start, stride_rows) = match expert {
        Some((e, nexp)) => {
            if info.dims.len() < 3 || info.dims[2] as usize != nexp {
                return Err(err(format!(
                    "{name}: dims {:?}, want expert count {nexp}",
                    info.dims
                )));
            }
            let sr = info.dims[1] as usize;
            (e * sr * rb, sr)
        }
        None => (0usize, rows),
    };
    if rows > stride_rows || start + rows * rb > data.len() {
        return Err(err(format!("{name}: data ends before the requested rows")));
    }
    EngineMatrix::new(&data[start..start + rows * rb], info.ty, rows, cols)
        .map_err(|e| err(format!("{name}: {e}")))
}

struct DenseW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct KdaW {
    wq: Mat,
    wk: Mat,
    wv: Mat,
    conv_w: Vec<f32>,
    f_a: Mat,
    dt_b: Vec<f32>,
    a: Vec<f32>,
    beta: Mat,
    g_a: Mat,
    o_norm: Vec<f32>,
    wo: Mat,
}

#[allow(clippy::large_enum_variant)]
enum QueryW {
    Plain(Mat),
    Lora { a: Mat, norm: Vec<f32>, b: Mat },
}

struct MlaW<'a> {
    query: QueryW,
    wkv_a: Mat,
    kv_a_norm: Vec<f32>,
    wk_b: Vec<EngineMatrix<'a>>,
    wv_b: Vec<EngineMatrix<'a>>,
    gate: Mat,
    wo: Mat,
}

struct MoeW {
    router: Mat,
    bias: Vec<f32>,
    shared: DenseW,
}

#[allow(clippy::large_enum_variant)]
enum FfnW {
    Dense(DenseW),
    Moe(MoeW),
}

#[allow(clippy::large_enum_variant)]
enum MixerW<'a> {
    Kda(KdaW),
    Mla(MlaW<'a>),
}

struct LayerW<'a> {
    attn_norm: Vec<f32>,
    mixer: MixerW<'a>,
    ffn_norm: Vec<f32>,
    ffn: FfnW,
}

/// One matrix-vector product's buffers, with mapped host buffers on both sides: every product is one submission
/// with no allocation. The driver's cost per allocation and submission grows with the engine's buffer count.
struct DevBufs {
    in_buf: Buffer,
    out_buf: Buffer,
    upload: RefCell<HostBuffer>,
    readback: HostBuffer,
}

fn dev_matvec(
    vk: &Vulkan,
    pipes: &Pipes,
    scratch: &ActScratch,
    bufs: &DevBufs,
    m: &Mat,
    x: &[f32],
) -> Result<Vec<f32>, VkError> {
    if x.len() != m.cols {
        return Err(err(format!(
            "matvec input has {} values, matrix {}x{}",
            x.len(),
            m.rows,
            m.cols
        )));
    }
    let (in_bytes, out_bytes) = ((4 * m.cols) as u64, (4 * m.rows) as u64);
    bufs.upload.borrow_mut().write(0, &f32s(x))?;
    let mut rec = vk.record()?;
    vk.copy_range(
        &mut rec,
        Bind::all(bufs.upload.borrow().buffer()),
        Bind::all(&bufs.in_buf),
        in_bytes,
    );
    vk.barrier(&mut rec);
    let res = matvec_rows(
        &Dev { vk, pipes },
        scratch,
        &mut rec,
        m,
        Bind::all(&bufs.in_buf),
        Bind::all(&bufs.out_buf),
        1,
    )
    .and_then(|()| {
        vk.barrier(&mut rec);
        vk.copy_range(
            &mut rec,
            Bind::all(&bufs.out_buf),
            Bind::all(bufs.readback.buffer()),
            out_bytes,
        );
        vk.barrier(&mut rec);
        vk.finish(&rec)
    })
    .and_then(|()| vk.submit(&rec));
    vk.free_recorder(rec);
    res?;
    let raw = bufs.readback.read(0, 4 * m.rows)?;
    Ok(bytes_f32(&raw))
}

fn top_k_ref(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(k);
    idx
}

#[allow(
    clippy::too_many_arguments,
    reason = "one routing rule: scores, bias, gate kind, groups, used, normalisation and scale"
)]
fn route_host(
    logits: &[f32],
    bias: &[f32],
    sig: bool,
    groups: (usize, usize),
    used: usize,
    norm: bool,
    scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let mut probs = logits.to_vec();
    if sig {
        probs.iter_mut().for_each(|v| *v = sigmoid(*v));
    } else {
        softmax(&mut probs);
    }
    let mut scores = probs.clone();
    for (s, b) in scores.iter_mut().zip(bias) {
        *s += b;
    }
    let (n_groups, kept) = groups;
    if n_groups > 1 {
        let per = scores.len() / n_groups;
        let group_scores: Vec<f32> = scores
            .chunks(per)
            .map(|g| top_k_ref(g, 2).iter().map(|&i| g[i]).sum())
            .collect();
        let keep = top_k_ref(&group_scores, kept);
        for (g, s) in scores.chunks_mut(per).enumerate() {
            if !keep.contains(&g) {
                s.fill(f32::NEG_INFINITY);
            }
        }
    }
    let sel = top_k_ref(&scores, used);
    let mut weights: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
    if norm {
        let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
        weights.iter_mut().for_each(|w| *w /= sum);
    }
    if scale != 0.0 && scale != 1.0 {
        weights.iter_mut().for_each(|w| *w *= scale);
    }
    (sel, weights)
}

/// A loaded `bailingmoe3` model on one native Vulkan device (queue item 16).
pub struct BailingVk<'a> {
    model: BailingMoe3<'a>,
    id: String,
    rope_scaling: RopeScaling,
    /// `None` for a dense model.
    experts: Option<Experts>,
    set: &'a GgufSet,
    layers: Vec<LayerW<'a>>,
    state: SeqState,
    pipes: Pipes,
    scratch: ActScratch,
    bufs: DevBufs,
    output_norm: Vec<f32>,
    output: Mat,
    max_ctx: usize,
    pos: usize,
    /// Declared last: buffers and pipelines above free themselves on drop and need the device alive.
    vk: Vulkan,
}

impl<'a> BailingVk<'a> {
    /// Loads a `bailingmoe3` file for at most `max_ctx` tokens.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported weight kind, a shape outside the supported range, or a shader/device failure.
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
        let model = BailingMoe3::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        let shape = model.linear_shape();
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let nh = hp.n_head;
        let di = shape.value_dim();
        let (nope, rp, kl, vd) = (hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
        let qdim = nh * (nope + rp);
        let moe = hp.n_expert > 0;
        let pipes = Pipes::load(&vk, false, false, moe, e)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        let mut max_rows = hp.n_vocab.max(e).max(di);
        let mut max_cols = e.max(di);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = host_vec(set, &t("attn_norm.weight"), e)?;
            let mixer = if model.is_kda(il) {
                let mut conv_w = Vec::with_capacity(3 * di * hp.d_conv);
                for n in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                    conv_w.extend(host_vec(set, &t(&format!("{n}.weight")), di * hp.d_conv)?);
                }
                MixerW::Kda(KdaW {
                    wq: load_mat(&vk, set, &t("attn_q.weight"), e, di)?,
                    wk: load_mat(&vk, set, &t("attn_k.weight"), e, di)?,
                    wv: load_mat(&vk, set, &t("attn_v.weight"), e, di)?,
                    conv_w,
                    f_a: load_mat(&vk, set, &t("ssm_f_a.weight"), e, di)?,
                    dt_b: host_vec(set, &t("ssm_dt.bias"), di)?,
                    a: host_vec(set, &t("ssm_a"), nh)?,
                    beta: load_mat(&vk, set, &t("ssm_beta.weight"), e, nh)?,
                    g_a: load_mat(&vk, set, &t("ssm_g_a.weight"), e, di)?,
                    o_norm: host_vec(set, &t("ssm_norm.weight"), hp.head_dim)?,
                    wo: load_mat(&vk, set, &t("attn_output.weight"), di, e)?,
                })
            } else {
                let query = if hp.q_lora > 0 {
                    QueryW::Lora {
                        a: load_mat(&vk, set, &t("attn_q_a.weight"), e, hp.q_lora)?,
                        norm: host_vec(set, &t("attn_q_a_norm.weight"), hp.q_lora)?,
                        b: load_mat(&vk, set, &t("attn_q_b.weight"), hp.q_lora, qdim)?,
                    }
                } else {
                    QueryW::Plain(load_mat(&vk, set, &t("attn_q.weight"), e, qdim)?)
                };
                let mut wk_b = Vec::with_capacity(nh);
                let mut wv_b = Vec::with_capacity(nh);
                for h in 0..nh {
                    wk_b.push(host_matrix_expert(
                        set,
                        &t("attn_k_b.weight"),
                        nope,
                        kl,
                        Some((h, nh)),
                    )?);
                    wv_b.push(host_matrix_expert(
                        set,
                        &t("attn_v_b.weight"),
                        kl,
                        vd,
                        Some((h, nh)),
                    )?);
                }
                max_rows = max_rows.max(qdim).max(kl + rp).max(nh).max(nh * vd);
                max_cols = max_cols.max(hp.q_lora).max(kl + rp).max(nh * vd).max(qdim);
                MixerW::Mla(MlaW {
                    query,
                    wkv_a: load_mat(&vk, set, &t("attn_kv_a_mqa.weight"), e, kl + rp)?,
                    kv_a_norm: host_vec(set, &t("attn_kv_a_norm.weight"), kl)?,
                    wk_b,
                    wv_b,
                    gate: load_mat(&vk, set, &t("attn_gate.weight"), e, nh)?,
                    wo: load_mat(&vk, set, &t("attn_output.weight"), nh * vd, e)?,
                })
            };
            let ffn_norm = host_vec(set, &t("ffn_norm.weight"), e)?;
            let ffn = if il < hp.n_dense_lead {
                let ff = hp.n_ff;
                max_rows = max_rows.max(ff);
                max_cols = max_cols.max(ff);
                FfnW::Dense(DenseW {
                    gate: load_mat(&vk, set, &t("ffn_gate.weight"), e, ff)?,
                    up: load_mat(&vk, set, &t("ffn_up.weight"), e, ff)?,
                    down: load_mat(&vk, set, &t("ffn_down.weight"), ff, e)?,
                })
            } else {
                let ne = hp.n_expert;
                let nff = hp.n_ff_exp;
                let she = hp.n_ff_shexp;
                max_rows = max_rows.max(nff).max(she).max(ne);
                max_cols = max_cols.max(nff).max(she);
                FfnW::Moe(MoeW {
                    router: load_mat(&vk, set, &t("ffn_gate_inp.weight"), e, ne)?,
                    bias: host_vec(set, &t("exp_probs_b.bias"), ne)?,
                    shared: DenseW {
                        gate: load_mat(&vk, set, &t("ffn_gate_shexp.weight"), e, she)?,
                        up: load_mat(&vk, set, &t("ffn_up_shexp.weight"), e, she)?,
                        down: load_mat(&vk, set, &t("ffn_down_shexp.weight"), she, e)?,
                    },
                })
            };
            layers.push(LayerW {
                attn_norm,
                mixer,
                ffn_norm,
                ffn,
            });
        }
        let scratch = ActScratch::new(&vk, max_cols, 1)?;
        let bufs = DevBufs {
            in_buf: vk.buffer((4 * max_cols) as u64)?,
            out_buf: vk.buffer((4 * max_rows) as u64)?,
            upload: RefCell::new(vk.host_buffer_mapped((4 * max_cols) as u64)?),
            readback: vk.host_readback_mapped((4 * max_rows) as u64)?,
        };
        let output_norm = host_vec(set, "output_norm.weight", e)?;
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab)?;
        // the experts last: what they may take is what the rest has left
        let experts = if hp.n_expert > 0 {
            let (e, ff) = (hp.n_embd, hp.n_ff_exp);
            let tensors = (0..hp.n_layer)
                .map(|il| {
                    if set
                        .tensor_info(&format!("blk.{il}.ffn_down_exps.weight"))
                        .is_some()
                    {
                        LayerExperts::gate_up_down(il, e, ff)
                    } else {
                        LayerExperts(Vec::new())
                    }
                })
                .collect();
            let experts = Experts::new(
                set,
                |set, t, expert| {
                    prepare_checked(set, t, expert, "bailingmoe3", |ty| Role::Matrix.allowed(ty))
                },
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
        let rope_scaling = model.rope_scaling();
        let state = model.new_state_with(KvFormat::F32);
        Ok(Self {
            experts,
            set,
            model,
            id,
            rope_scaling,
            layers,
            state,
            pipes,
            scratch,
            bufs,
            output_norm,
            output,
            max_ctx,
            pos: 0,
            vk,
        })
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

    /// Routed experts per MoE layer (`0` for dense).
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Tokens one batched prefill piece takes (sequential token loop for now).
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        1
    }

    /// Device bytes of the sequence state (host-side state; reported as host memory by the server).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        let attention = self
            .state
            .layers
            .iter()
            .filter(|l| matches!(l, LayerState::Attn(_)))
            .count();
        attention * self.pos * self.model.cache_row_width() * 4
    }

    /// Bytes of the linear layers' states.
    #[must_use]
    pub fn recurrent_bytes(&self) -> usize {
        self.state
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Linear(s) => (s.conv.len() + s.s.len()) * 4,
                _ => 0,
            })
            .sum()
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let width = self.model.cache_row_width();
        let mut total = 1024 + self.pos * 4;
        for ls in &self.state.layers {
            match ls {
                LayerState::Linear(s) => total += 4 * (s.conv.len() + s.s.len()),
                LayerState::Attn(_) => total += 8 * self.pos * width,
                _ => {}
            }
        }
        total
    }

    /// Starts a new sequence: fresh recurrent states and caches.
    pub fn reset(&mut self) -> Result<(), VkError> {
        self.state = self.model.new_state_with(KvFormat::F32);
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        validate_tokens(tokens, self.model.hp.n_vocab, self.pos, self.max_ctx)
    }

    fn run_token(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, VkError> {
        let logits = {
            let model = &self.model;
            let hp = model.hp.clone();
            let shape = model.linear_shape();
            let pos = self.pos as u32;
            let vk = &self.vk;
            let pipes = &self.pipes;
            let scratch = &self.scratch;
            let bufs = &self.bufs;
            let rope_scaling = &self.rope_scaling;
            let layers = &self.layers;
            let experts = &self.experts;
            let set = self.set;
            let state = &mut self.state;
            let e = hp.n_embd;
            let eps = hp.eps;
            let mut x = model.embed(token).map_err(|e| err(format!("embed: {e}")))?;
            let mut cur = vec![0f32; e];
            for (il, layer) in layers.iter().enumerate() {
                rms_norm_weighted(&x, &layer.attn_norm, eps, &mut cur);
                let mixed = match (&layer.mixer, &mut state.layers[il]) {
                    (MixerW::Kda(k), LayerState::Linear(st)) => {
                        let di = shape.value_dim();
                        let mut qkv = vec![0f32; 3 * di];
                        let (q, rest) = qkv.split_at_mut(di);
                        let (kk, vv) = rest.split_at_mut(di);
                        q.copy_from_slice(&dev_matvec(vk, pipes, scratch, bufs, &k.wq, &cur)?);
                        kk.copy_from_slice(&dev_matvec(vk, pipes, scratch, bufs, &k.wk, &cur)?);
                        vv.copy_from_slice(&dev_matvec(vk, pipes, scratch, bufs, &k.wv, &cur)?);
                        let mut conv_out = vec![0f32; 3 * di];
                        conv_step(&shape, st, &qkv, &k.conv_w, &mut conv_out);
                        let fa = dev_matvec(vk, pipes, scratch, bufs, &k.f_a, &cur)?;
                        let mut g = vec![0f32; di];
                        let dk = hp.head_dim;
                        for i in 0..di {
                            g[i] = hp.gate_lower_bound * sigmoid((fa[i] + k.dt_b[i]) * k.a[i / dk]);
                        }
                        let beta_raw = dev_matvec(vk, pipes, scratch, bufs, &k.beta, &cur)?;
                        let b: Vec<f32> = beta_raw.iter().map(|v| sigmoid(*v)).collect();
                        let mut out = vec![0f32; di];
                        kda_step(&shape, st, &conv_out, &g, &b, eps, &mut out);
                        let mut normed = vec![0f32; di];
                        for h in 0..hp.n_head {
                            rms_norm_weighted(
                                &out[h * dk..(h + 1) * dk],
                                &k.o_norm,
                                eps,
                                &mut normed[h * dk..(h + 1) * dk],
                            );
                        }
                        let og = dev_matvec(vk, pipes, scratch, bufs, &k.g_a, &cur)?;
                        for (n, &o) in normed.iter_mut().zip(&og) {
                            *n *= sigmoid(o);
                        }
                        dev_matvec(vk, pipes, scratch, bufs, &k.wo, &normed)?
                    }
                    (MixerW::Mla(m), LayerState::Attn(cache)) => {
                        let (nh, nope, rp, kl, vd) =
                            (hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
                        let kd = nope + rp;
                        let mut q = match &m.query {
                            QueryW::Plain(w) => dev_matvec(vk, pipes, scratch, bufs, w, &cur)?,
                            QueryW::Lora { a, norm, b } => {
                                let av = dev_matvec(vk, pipes, scratch, bufs, a, &cur)?;
                                let mut an = vec![0f32; hp.q_lora];
                                rms_norm_weighted(&av, norm, eps, &mut an);
                                dev_matvec(vk, pipes, scratch, bufs, b, &an)?
                            }
                        };
                        let mut kv = dev_matvec(vk, pipes, scratch, bufs, &m.wkv_a, &cur)?;
                        let (c_raw, k_pe) = kv.split_at_mut(kl);
                        rope_text_interleaved_scaling(k_pe, rp, rp, pos, rope_scaling);
                        let mut c = vec![0f32; kl];
                        rms_norm_weighted(c_raw, &m.kv_a_norm, eps, &mut c);
                        let mut qa = vec![0f32; nh * (kl + rp)];
                        let w = kl + rp;
                        for h in 0..nh {
                            let qh = &mut q[h * kd..(h + 1) * kd];
                            rope_text_interleaved_scaling(
                                &mut qh[nope..],
                                rp,
                                rp,
                                pos,
                                rope_scaling,
                            );
                            let out = &mut qa[h * w..(h + 1) * w];
                            m.wk_b[h].matvec_seq(&qh[..nope], &mut out[..kl]);
                            out[kl..].copy_from_slice(&qh[nope..]);
                        }
                        let mut krow = c;
                        krow.extend_from_slice(k_pe);
                        cache.k.push(&krow, w);
                        let n = cache.k.len() / w;
                        let mut kbuf = vec![0f32; n * w];
                        cache.k.read(0, &mut kbuf, w);
                        let scale = 1.0 / ((nope + rp) as f32).sqrt();
                        let mut att = vec![0f32; nh * vd];
                        for h in 0..nh {
                            let qh = &qa[h * w..(h + 1) * w];
                            let mut scores: Vec<f32> = (0..n)
                                .map(|p| dot(qh, &kbuf[p * w..(p + 1) * w]) * scale)
                                .collect();
                            softmax(&mut scores);
                            let mut lat = vec![0f32; kl];
                            for p in 0..n {
                                for d in 0..kl {
                                    lat[d] += scores[p] * kbuf[p * w + d];
                                }
                            }
                            m.wv_b[h].matvec_seq(&lat, &mut att[h * vd..(h + 1) * vd]);
                        }
                        let gl = dev_matvec(vk, pipes, scratch, bufs, &m.gate, &cur)?;
                        for h in 0..nh {
                            let s = sigmoid(gl[h]);
                            for v in &mut att[h * vd..(h + 1) * vd] {
                                *v *= s;
                            }
                        }
                        dev_matvec(vk, pipes, scratch, bufs, &m.wo, &att)?
                    }
                    _ => {
                        return Err(err(format!(
                            "layer {il} state kind does not match its mixer"
                        )));
                    }
                };
                let mut resid = vec![0f32; e];
                for i in 0..e {
                    resid[i] = mixed[i] + x[i];
                }
                let mut normed = vec![0f32; e];
                rms_norm_weighted(&resid, &layer.ffn_norm, eps, &mut normed);
                let ffn = match &layer.ffn {
                    FfnW::Dense(d) => {
                        let mut g = dev_matvec(vk, pipes, scratch, bufs, &d.gate, &normed)?;
                        let u = dev_matvec(vk, pipes, scratch, bufs, &d.up, &normed)?;
                        silu_mul(&mut g, &u);
                        dev_matvec(vk, pipes, scratch, bufs, &d.down, &g)?
                    }
                    FfnW::Moe(m) => {
                        let logits = dev_matvec(vk, pipes, scratch, bufs, &m.router, &normed)?;
                        let (ids, wts) = route_host(
                            &logits,
                            &m.bias,
                            hp.sigmoid_gating,
                            (hp.n_groups, hp.n_group_used),
                            hp.n_expert_used,
                            hp.weights_norm,
                            hp.weights_scale,
                        );
                        let experts = experts
                            .as_ref()
                            .ok_or_else(|| err("a routed layer has no experts"))?;
                        // checks the ids, and counts the route
                        let routed =
                            Routed::new(std::slice::from_ref(&ids), hp.n_expert_used, hp.n_expert)?;
                        let mut parts = vec![Vec::new(); ids.len()];
                        experts.run_batches(vk, set, il, &routed, |held, _| {
                            for &(id, ex) in held {
                                let slot = ids
                                    .iter()
                                    .position(|&i| i == id)
                                    .ok_or_else(|| err(format!("expert {id} was not routed to")))?;
                                let [gate, up, down] = [&ex.mats[0], &ex.mats[1], &ex.mats[2]];
                                let mut g = dev_matvec(vk, pipes, scratch, bufs, gate, &normed)?;
                                let u = dev_matvec(vk, pipes, scratch, bufs, up, &normed)?;
                                silu_mul(&mut g, &u);
                                parts[slot] = dev_matvec(vk, pipes, scratch, bufs, down, &g)?;
                            }
                            Ok(())
                        })?;
                        // summed in route order, whatever the batches were
                        let mut out = vec![0f32; e];
                        for (slot, (d, &wt)) in parts.iter().zip(&wts).enumerate() {
                            if slot == 0 {
                                for i in 0..e {
                                    out[i] = d[i] * wt;
                                }
                            } else {
                                for i in 0..e {
                                    out[i] += d[i] * wt;
                                }
                            }
                        }
                        let mut g = dev_matvec(vk, pipes, scratch, bufs, &m.shared.gate, &normed)?;
                        let u = dev_matvec(vk, pipes, scratch, bufs, &m.shared.up, &normed)?;
                        silu_mul(&mut g, &u);
                        let sh = dev_matvec(vk, pipes, scratch, bufs, &m.shared.down, &g)?;
                        for i in 0..e {
                            out[i] += sh[i];
                        }
                        out
                    }
                };
                for i in 0..e {
                    x[i] = ffn[i] + resid[i];
                }
            }
            if want_logits {
                let mut head_in = vec![0f32; e];
                rms_norm_weighted(&x, &self.output_norm, eps, &mut head_in);
                Some(dev_matvec(
                    &self.vk,
                    &self.pipes,
                    &self.scratch,
                    &self.bufs,
                    &self.output,
                    &head_in,
                )?)
            } else {
                None
            }
        };
        self.pos += 1;
        self.state.pos = self.pos as u32;
        Ok(logits.unwrap_or_default())
    }

    /// What [`crate::ExpertTier`] works on.
    pub(crate) fn pooled_parts(&self) -> Option<(&Vulkan, &GgufSet, &Experts)> {
        self.experts.as_ref().map(|x| (&self.vk, self.set, x))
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

    /// The sequence as the CPU engine's state (recurrent KDA states and MLA key caches).
    ///
    /// # Errors
    /// None today; retained for the shared engine interface.
    pub fn state(&self) -> Result<SeqState, VkError> {
        Ok(self.state.clone())
    }

    /// Replaces the sequence state after checking every layer's kind and sizes.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let shape = self.model.linear_shape();
        let width = self.model.cache_row_width();
        let pos = st.pos as usize;
        if pos > self.max_ctx {
            return Err(err(format!(
                "the state holds {pos} positions, the cache {}",
                self.max_ctx
            )));
        }
        if st.layers.len() != self.layers.len() {
            return Err(err(format!(
                "the state has {} layers, the model {}",
                st.layers.len(),
                self.layers.len()
            )));
        }
        for (il, ls) in st.layers.iter().enumerate() {
            match (&self.layers[il].mixer, ls) {
                (MixerW::Kda(_), LayerState::Linear(s)) => {
                    if s.conv.len() != shape.window_len() || s.s.len() != shape.state_len() {
                        return Err(err(format!("the KDA state of layer {il} does not fit")));
                    }
                }
                (MixerW::Mla(_), LayerState::Attn(c)) => {
                    if c.index.dim != 0 || !c.index.raw.is_empty() || !c.index.pooled.is_empty() {
                        return Err(err(format!(
                            "attention layer {il} carries indexer keys this model has no use for"
                        )));
                    }
                    let n = pos * width;
                    if c.k.as_f32().len() != n || !c.v.as_f32().is_empty() {
                        return Err(err(format!(
                            "the MLA cache of layer {il} does not hold {pos} key rows of {width}"
                        )));
                    }
                }
                _ => return Err(err(format!("layer {il} has the wrong state kind"))),
            }
        }
        let _ = hp;
        self.state = st.clone();
        self.pos = pos;
        Ok(())
    }

    /// The session as a `bailingmoe3` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] when the state cannot encode.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        Ok(Slot::encode_bailingmoe3(&self.id, ids, &self.state, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_bailingmoe3(&self.model)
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
    use strata_testkit::parity::{set_of, worst_of_row as worst};

    fn model_bytes() -> Vec<u8> {
        testkit::tiny_bailingmoe3_with(11, &[])
    }

    fn cpu_logits(model: &BailingMoe3<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    #[test]
    fn synthetic_bailing_decode_and_prefill_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = BailingMoe3::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = BailingVk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(dev.positions(), tokens.len());
        assert!(worst_rel < 2e-4, "bailing decode worst {worst_rel:e}");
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
        assert!(err < 2e-4, "bailing prefill error {err:e}");
        eprintln!("bailing decode worst rel {worst_rel:e}, prefill {err:e}");
    }

    #[test]
    fn synthetic_bailing_q8_experts_and_mla_match_cpu() {
        let bytes = testkit::tiny_bailingmoe3_q8(11);
        let set = set_of(&bytes);
        let model = BailingMoe3::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = BailingVk::open(&set, 64).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(argmax(&got), argmax(w), "q8 greedy after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert!(worst_rel < 2e-3, "bailing q8 decode worst {worst_rel:e}");
        eprintln!("bailing q8 decode worst rel {worst_rel:e}");
    }

    #[test]
    fn synthetic_bailing_long_prefill_and_slots_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = BailingMoe3::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens: Vec<u32> = (0..70u32).map(|i| (i * 7 + 3) % 96).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = BailingVk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "bailing long prefill error {err:e}");
        let slot = dev.slot_bytes(&tokens, &got).unwrap();
        let decoded = Slot::decode(&slot, &id)
            .unwrap()
            .into_bailingmoe3(&model)
            .unwrap();
        assert_eq!(decoded.pos, tokens.len() as u32);
        let mut b = BailingVk::open(&set, 128).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        assert_eq!(b.slot_bytes(&tokens, &got).unwrap(), slot);
        let next = b.step(42).unwrap();
        assert_eq!(argmax(&next), argmax(&want_next));
        assert!(worst(&next, &want_next) < 2e-4);
    }

    // covers S19-R192
    #[test]
    fn synthetic_bailing_token_waits_once_plus_once_per_routed_layer() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = BailingMoe3::load(&set).unwrap();
        // the leading layer is dense, the others are routed; every expert fits, so each routed layer is one batch
        let routed = model.hp.n_layer - model.hp.n_dense_lead;
        let mut dev = BailingVk::open(&set, 64).unwrap();
        dev.step(7).unwrap();
        let before = strata_testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = strata_testkit::faults::waits() - before;
        assert_eq!(waits, 1 + routed, "a token waited {waits} times");
    }

    /// The real head width (128) with more tokens than the other tests, which use narrow heads: the recurrence kernel
    /// is compared with the CPU's `kda_step` through the state it leaves.
    // covers S19-R192
    #[test]
    fn synthetic_bailing_wide_kda_head_state_matches_cpu() {
        let bytes = testkit::tiny_bailingmoe3_wide(11, 128);
        let set = set_of(&bytes);
        let model = BailingMoe3::load(&set).unwrap();
        let mut st = model.new_state();
        let mut dev = BailingVk::open(&set, 64).unwrap();
        for tok in [7u32, 19, 3, 42, 5, 11] {
            let want = model.forward(&mut st, tok).unwrap();
            let got = dev.step(tok).unwrap();
            assert!(worst(&got, &want) < 2e-4, "logits after {tok}");
        }
        let have = dev.state().unwrap();
        for (il, (a, b)) in have.layers.iter().zip(&st.layers).enumerate() {
            match (a, b) {
                (LayerState::Linear(a), LayerState::Linear(b)) => {
                    assert!(worst(&a.conv, &b.conv) < 2e-4, "conv window of layer {il}");
                    assert!(worst(&a.s, &b.s) < 2e-4, "state of layer {il}");
                }
                (LayerState::Attn(a), LayerState::Attn(b)) => {
                    assert!(
                        worst(&a.k.as_f32(), &b.k.as_f32()) < 2e-4,
                        "cache of layer {il}"
                    );
                }
                _ => panic!("layer {il}: state kinds differ"),
            }
        }
    }
}
