//! `bailingmoe3` on the native Vulkan layer (S19-R192): one token runs with one host wait per routed layer
//! (ADR 0064, step A). Projections, the Kimi Delta Attention (convolution, recurrence, head norm and gate), the latent
//! (MLA) attention, routing (`route_ds2`), the FFNs, the routed experts and the head run on the device. The KDA
//! convolution windows and states and the latent caches live there; the host keeps a copy of every latent row and
//! reads the KDA state back for [`BailingVk::state`]. Slots use the CPU engine's `bailingmoe3` kind
//! (`Slot::encode_bailingmoe3`). One token at a time; f32 KV. Matrix kinds: F32/F16/BF16, Q8_0, Q5_0 repack,
//! Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL.

use strata_engine::attention::{KvFormat, KvStore};
use strata_engine::bailingmoe3::BailingMoe3;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::rope::{RopeScaling, rope_pair_cos_sin};
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

use crate::hybrid::{Batch, RouteBufs, RoutedRow, RowParts};
use crate::mla::{AttendBufs, CacheBufs, LatentPipes, LatentShape, MAX_ROW, rust_pipe};
use crate::pooled::{Experts, LayerExperts, prepare_checked};
use crate::qwen35::{
    ActScratch, Dev, Mat, Pipes, bytes_f32, d, err, f32s, matvec_rows, matvec_rows_shared, need,
    pc, rmsnorm, silu_mul_flat, vec_f32, zero,
};
use crate::seq::{Head, MatShape, Role, load_role, validate_tokens};
use crate::{Bind, Buffer, HostBuffer, Pipeline, Recorder, VkError, Vulkan};

/// The widest KDA head `bailing::kda_step` takes.
const MAX_HEAD: usize = 256;

/// The most experts `route_ds2` picks from correctly: its top-k rounds exclude a chosen id only below its 256 threads.
const MAX_EXPERTS: usize = 256;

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

/// A device buffer of `n` f32 or u32 values (at least one).
fn values(vk: &Vulkan, n: usize) -> Result<Buffer, VkError> {
    vk.buffer(4 * n.max(1) as u64)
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
    conv_w: Buffer,
    f_a: Mat,
    dt_b: Buffer,
    a: Buffer,
    beta: Mat,
    g_a: Mat,
    o_norm: Buffer,
    wo: Mat,
    /// The layer's convolution window and recurrent state (the sequence state, laid out as the CPU engine's).
    conv: Buffer,
    s: Buffer,
}

#[allow(clippy::large_enum_variant)]
enum QueryW {
    Plain(Mat),
    Lora { a: Mat, norm: Buffer, b: Mat },
}

struct MlaW {
    query: QueryW,
    wkv_a: Mat,
    kv_a_norm: Buffer,
    /// One matrix per head.
    wk_b: Vec<Mat>,
    wv_b: Vec<Mat>,
    gate: Mat,
    wo: Mat,
    /// `[max_ctx][kl + rp]` latent rows.
    cache: Buffer,
    /// This layer's place in [`Work::row_host`].
    row: usize,
}

struct MoeW {
    router: Mat,
    bias: Buffer,
    shared: DenseW,
}

#[allow(clippy::large_enum_variant)]
enum FfnW {
    Dense(DenseW),
    Moe(MoeW),
}

#[allow(clippy::large_enum_variant)]
enum MixerW {
    Kda(KdaW),
    Mla(MlaW),
}

struct LayerW {
    attn_norm: Buffer,
    mixer: MixerW,
    ffn_norm: Buffer,
    ffn: FfnW,
}

/// The buffers of one token, shared by all layers.
struct Work {
    x: Buffer,
    norm: Buffer,
    /// `[q | k | v]` before and after the convolution.
    qkv: Buffer,
    conv_out: Buffer,
    /// The snapshot output of the convolution kernel, never written here.
    unused: Buffer,
    fa: Buffer,
    beta: Buffer,
    og: Buffer,
    kda_out: Buffer,
    normed_d: Buffer,
    a: Buffer,
    an: Buffer,
    q: Buffer,
    kv: Buffer,
    rope: Buffer,
    qn: Buffer,
    qpe: Buffer,
    qa: Buffer,
    scores: Buffer,
    lat: Buffer,
    lat_part: Buffer,
    att: Buffer,
    gl: Buffer,
    mixed: Buffer,
    residual: Buffer,
    norm2: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    ffn: Buffer,
    sh: Buffer,
    router_logits: Buffer,
    probs: Buffer,
    route_scores: Buffer,
    route_ids: Buffer,
    wts: Buffer,
    down_all: Buffer,
    zero: Buffer,
    /// A routed layer's expert ids, read after the submission that routed it.
    route: RouteBufs,
    /// The latent row each MLA layer wrote for this token.
    row_host: HostBuffer,
}

struct BailingPipes {
    latent: LatentPipes,
    kda: Pipeline,
    head_gate: Pipeline,
}

/// A loaded `bailingmoe3` model on one native Vulkan device.
pub struct BailingVk<'a> {
    model: BailingMoe3<'a>,
    id: String,
    rope_scaling: RopeScaling,
    /// `None` for a dense model.
    experts: Option<Experts>,
    set: &'a GgufSet,
    layers: Vec<LayerW>,
    /// The latent rows of the MLA layers; the delta-attention entries only keep their sizes (the values are on the
    /// device, see [`Self::state`]).
    state: SeqState,
    pipes: Pipes,
    own: BailingPipes,
    work: Work,
    scratch: ActScratch,
    head: Head,
    max_ctx: usize,
    pos: usize,
    /// Declared last: buffers and pipelines above free themselves on drop and need the device alive.
    vk: Vulkan,
}

/// Refuses, by name, what the device kernels cannot run.
fn check_limits(model: &BailingMoe3<'_>) -> Result<(), VkError> {
    let hp = &model.hp;
    let has = |kda: bool| (0..hp.n_layer).any(|il| model.is_kda(il) == kda);
    if has(true) && hp.head_dim > MAX_HEAD {
        return Err(err(format!(
            "kda.head_dim {} is above the {MAX_HEAD} the recurrence kernel takes",
            hp.head_dim
        )));
    }
    if has(false) && (hp.kv_lora + hp.rope > MAX_ROW || !hp.rope.is_multiple_of(2)) {
        return Err(err(format!(
            "a latent cache row of {} + {} values: the attention kernel takes at most {MAX_ROW}, with an even rope width",
            hp.kv_lora, hp.rope
        )));
    }
    let narrows = hp.n_group_used < hp.n_groups;
    if hp.n_dense_lead < hp.n_layer
        && (hp.n_expert > MAX_EXPERTS
            || hp.n_expert_used > 16
            || (narrows
                && (hp.n_groups > 64 || hp.n_group_used > 16 || hp.n_expert / hp.n_groups < 2)))
    {
        return Err(err(format!(
            "routing {} of {} experts over {} of {} groups is outside the routing kernel ({MAX_EXPERTS} experts, 16 used, 64 groups of at least 2, 16 kept)",
            hp.n_expert_used, hp.n_expert, hp.n_group_used, hp.n_groups
        )));
    }
    Ok(())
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
        check_limits(&model)?;
        let hp = model.hp.clone();
        let shape = model.linear_shape();
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let nh = hp.n_head;
        let di = shape.value_dim();
        let (nope, rp, kl, vd) = (hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
        let qdim = nh * (nope + rp);
        let w = model.cache_row_width();
        let moe = hp.n_expert > 0;
        let pipes = Pipes::load(&vk, true, true, moe, e)?;
        let own = BailingPipes {
            latent: LatentPipes::load(&vk)?,
            kda: rust_pipe(&vk, "bailing::kda_step", 7, 16, None)?,
            head_gate: rust_pipe(&vk, "bailing::head_gate", 2, 8, None)?,
        };
        let mut layers = Vec::with_capacity(hp.n_layer);
        let mut n_mla = 0usize;
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let attn_norm = vec_f32(&vk, set, &t("attn_norm.weight"), e)?;
            let mixer = if model.is_kda(il) {
                let mut taps = Vec::with_capacity(3 * di * hp.d_conv);
                for n in ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"] {
                    let name = t(&format!("{n}.weight"));
                    taps.extend(
                        set.values(&name, di * hp.d_conv)
                            .map_err(|e| err(format!("{name}: {e}")))?,
                    );
                }
                let conv_w = values(&vk, taps.len())?;
                vk.upload(&conv_w, &f32s(&taps))?;
                MixerW::Kda(KdaW {
                    wq: load_mat(&vk, set, &t("attn_q.weight"), e, di)?,
                    wk: load_mat(&vk, set, &t("attn_k.weight"), e, di)?,
                    wv: load_mat(&vk, set, &t("attn_v.weight"), e, di)?,
                    conv_w,
                    f_a: load_mat(&vk, set, &t("ssm_f_a.weight"), e, di)?,
                    dt_b: vec_f32(&vk, set, &t("ssm_dt.bias"), di)?,
                    a: vec_f32(&vk, set, &t("ssm_a"), nh)?,
                    beta: load_mat(&vk, set, &t("ssm_beta.weight"), e, nh)?,
                    g_a: load_mat(&vk, set, &t("ssm_g_a.weight"), e, di)?,
                    o_norm: vec_f32(&vk, set, &t("ssm_norm.weight"), hp.head_dim)?,
                    wo: load_mat(&vk, set, &t("attn_output.weight"), di, e)?,
                    conv: zero(&vk, 4 * shape.window_len() as u64)?,
                    s: zero(&vk, 4 * shape.state_len() as u64)?,
                })
            } else {
                let query = if hp.q_lora > 0 {
                    QueryW::Lora {
                        a: load_mat(&vk, set, &t("attn_q_a.weight"), e, hp.q_lora)?,
                        norm: vec_f32(&vk, set, &t("attn_q_a_norm.weight"), hp.q_lora)?,
                        b: load_mat(&vk, set, &t("attn_q_b.weight"), hp.q_lora, qdim)?,
                    }
                } else {
                    QueryW::Plain(load_mat(&vk, set, &t("attn_q.weight"), e, qdim)?)
                };
                let heads = |name: &str, cols, rows| -> Result<Vec<Mat>, VkError> {
                    (0..nh)
                        .map(|h| load_mat_ex(&vk, set, &t(name), cols, rows, Some((h, nh))))
                        .collect()
                };
                n_mla += 1;
                MixerW::Mla(MlaW {
                    query,
                    wkv_a: load_mat(&vk, set, &t("attn_kv_a_mqa.weight"), e, kl + rp)?,
                    kv_a_norm: vec_f32(&vk, set, &t("attn_kv_a_norm.weight"), kl)?,
                    wk_b: heads("attn_k_b.weight", nope, kl)?,
                    wv_b: heads("attn_v_b.weight", kl, vd)?,
                    gate: load_mat(&vk, set, &t("attn_gate.weight"), e, nh)?,
                    wo: load_mat(&vk, set, &t("attn_output.weight"), nh * vd, e)?,
                    cache: values(&vk, max_ctx.saturating_mul(w))?,
                    row: n_mla - 1,
                })
            };
            let ffn_norm = vec_f32(&vk, set, &t("ffn_norm.weight"), e)?;
            let dense = |suffix: &str, ff: usize| -> Result<DenseW, VkError> {
                let m = |n: &str, cols, rows| {
                    load_mat(&vk, set, &t(&format!("ffn_{n}{suffix}.weight")), cols, rows)
                };
                Ok(DenseW {
                    gate: m("gate", e, ff)?,
                    up: m("up", e, ff)?,
                    down: m("down", ff, e)?,
                })
            };
            let ffn = if il < hp.n_dense_lead {
                FfnW::Dense(dense("", hp.n_ff)?)
            } else {
                FfnW::Moe(MoeW {
                    router: load_mat(&vk, set, &t("ffn_gate_inp.weight"), e, hp.n_expert)?,
                    bias: vec_f32(&vk, set, &t("exp_probs_b.bias"), hp.n_expert)?,
                    shared: dense("_shexp", hp.n_ff_shexp)?,
                })
            };
            layers.push(LayerW {
                attn_norm,
                mixer,
                ffn_norm,
                ffn,
            });
        }
        let ff = hp.n_ff.max(hp.n_ff_exp).max(hp.n_ff_shexp);
        let (ne, k) = (hp.n_expert, hp.n_expert_used);
        let max_cols = [e, di, hp.q_lora, nope, kl + rp, nh * vd, ff]
            .into_iter()
            .fold(1, usize::max);
        let scratch = ActScratch::new(&vk, max_cols, 1)?;
        let work = Work {
            x: values(&vk, e)?,
            norm: values(&vk, e)?,
            qkv: values(&vk, 3 * di)?,
            conv_out: values(&vk, 3 * di)?,
            unused: values(&vk, 1)?,
            fa: values(&vk, di)?,
            beta: values(&vk, nh)?,
            og: values(&vk, di)?,
            kda_out: values(&vk, di)?,
            normed_d: values(&vk, di)?,
            a: values(&vk, hp.q_lora)?,
            an: values(&vk, hp.q_lora)?,
            q: values(&vk, qdim)?,
            kv: values(&vk, kl + rp)?,
            rope: values(&vk, rp)?,
            qn: values(&vk, nh * nope)?,
            qpe: values(&vk, nh * rp)?,
            qa: values(&vk, nh * kl)?,
            scores: values(&vk, nh.saturating_mul(max_ctx))?,
            lat: values(&vk, nh * kl)?,
            lat_part: values(&vk, 32 * nh * kl)?,
            att: values(&vk, nh * vd)?,
            gl: values(&vk, nh)?,
            mixed: values(&vk, e)?,
            residual: values(&vk, e)?,
            norm2: values(&vk, e)?,
            g: values(&vk, ff)?,
            u: values(&vk, ff)?,
            act: values(&vk, ff)?,
            ffn: values(&vk, e)?,
            sh: values(&vk, e)?,
            router_logits: values(&vk, ne)?,
            probs: values(&vk, ne)?,
            route_scores: values(&vk, ne)?,
            route_ids: values(&vk, k)?,
            wts: values(&vk, k)?,
            down_all: values(&vk, k * e)?,
            zero: zero(&vk, 4 * e as u64)?,
            // one row a token: this engine takes no prompt pieces
            route: RouteBufs::new(&vk, 1, e, k)?,
            row_host: vk.host_readback_mapped(4 * (n_mla * w).max(1) as u64)?,
        };
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab)?;
        let head = Head::load(&vk, set, output, e)?;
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
            own,
            work,
            scratch,
            head,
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

    /// Bytes of latent cache rows at the current position (on the device, with a host copy of the same size).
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
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub fn reset(&mut self) -> Result<(), VkError> {
        for layer in &self.layers {
            if let MixerW::Kda(k) = &layer.mixer {
                self.vk.fill_zero(&k.conv)?;
                self.vk.fill_zero(&k.s)?;
            }
        }
        self.state = self.model.new_state_with(KvFormat::F32);
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        validate_tokens(tokens, self.model.hp.n_vocab, self.pos, self.max_ctx)
    }

    /// The delta-attention mixer over `work.norm`, into `work.mixed`.
    fn record_kda(&self, dev: &Dev, rec: &mut Recorder, k: &KdaW) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let (nh, dk) = (hp.n_head, hp.head_dim);
        let di = nh * dk;
        let w = &self.work;
        let part = (4 * di) as u64;
        for (i, m) in [&k.wq, &k.wk, &k.wv].into_iter().enumerate() {
            let y = Bind::range(&w.qkv, i as u64 * part, part);
            matvec_rows(dev, &self.scratch, rec, m, Bind::all(&w.norm), y, 1)?;
        }
        let conv = need(&dev.pipes.delta_conv, "delta_conv")?;
        d(
            dev.vk,
            rec,
            conv,
            &[
                Bind::all(&k.conv),
                Bind::all(&w.qkv),
                Bind::all(&k.conv_w),
                Bind::all(&w.conv_out),
                Bind::all(&w.unused),
            ],
            &pc(&[3 * di as u32, hp.d_conv as u32, 1, 0]),
            [(3 * di as u32).div_ceil(64).max(1), 1, 1],
        )?;
        self.mv(dev, rec, &k.f_a, &w.norm, Bind::all(&w.fa), 1)?;
        self.mv(dev, rec, &k.beta, &w.norm, Bind::all(&w.beta), 1)?;
        self.mv(dev, rec, &k.g_a, &w.norm, Bind::all(&w.og), 1)?;
        d(
            dev.vk,
            rec,
            &self.own.kda,
            &[
                Bind::all(&k.s),
                Bind::all(&w.conv_out),
                Bind::all(&w.fa),
                Bind::all(&k.dt_b),
                Bind::all(&k.a),
                Bind::all(&w.beta),
                Bind::all(&w.kda_out),
            ],
            &pc(&[
                nh as u32,
                dk as u32,
                hp.gate_lower_bound.to_bits(),
                hp.eps.to_bits(),
            ]),
            [nh as u32, 1, 1],
        )?;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &w.kda_out,
            &k.o_norm,
            &w.normed_d,
            dk,
            nh,
            hp.eps,
        )?;
        let gate = need(&dev.pipes.sigmoid_gate, "sigmoid_gate")?;
        d(
            dev.vk,
            rec,
            gate,
            &[Bind::all(&w.normed_d), Bind::all(&w.og)],
            &pc(&[di as u32]),
            [(di as u32).div_ceil(64).max(1), 1, 1],
        )?;
        self.mv(dev, rec, &k.wo, &w.normed_d, Bind::all(&w.mixed), 1)
    }

    /// The latent attention mixer over `work.norm`, into `work.mixed`; the new cache row is copied to `row_host`.
    fn record_mla(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &MlaW,
        pos: usize,
    ) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let (nh, nope, rp, kl, vd) = (hp.n_head, hp.nope, hp.rope, hp.kv_lora, hp.v_dim);
        let w = &self.work;
        match &m.query {
            QueryW::Plain(wq) => self.mv(dev, rec, wq, &w.norm, Bind::all(&w.q), 1)?,
            QueryW::Lora { a, norm, b } => {
                self.mv(dev, rec, a, &w.norm, Bind::all(&w.a), 1)?;
                rmsnorm(
                    dev.vk,
                    rec,
                    &dev.pipes.rmsnorm,
                    &w.a,
                    norm,
                    &w.an,
                    hp.q_lora,
                    1,
                    hp.eps,
                )?;
                self.mv(dev, rec, b, &w.an, Bind::all(&w.q), 1)?;
            }
        }
        self.mv(dev, rec, &m.wkv_a, &w.norm, Bind::all(&w.kv), 1)?;
        let shape = LatentShape {
            nh,
            nope,
            rp,
            kl,
            t: 1,
            pos0: pos,
            max_ctx: self.max_ctx,
        };
        self.own.latent.record_cache_and_query(
            dev.vk,
            rec,
            &shape,
            hp.eps,
            &CacheBufs {
                kv_in: &w.kv,
                kv_norm: &m.kv_a_norm,
                rope: &w.rope,
                cache: &m.cache,
                q_in: &w.q,
                qn: &w.qn,
                qpe: &w.qpe,
            },
        )?;
        // the per-head matrices go through the shared matvec kernels, which round the activation as the CPU does
        let head = |buf, h: usize, n: usize| Bind::range(buf, (4 * h * n) as u64, (4 * n) as u64);
        for (h, wk) in m.wk_b.iter().enumerate() {
            let (x, y) = (head(&w.qn, h, nope), head(&w.qa, h, kl));
            matvec_rows(dev, &self.scratch, rec, wk, x, y, 1)?;
        }
        self.own.latent.record_attend(
            dev.vk,
            rec,
            &shape,
            1.0 / ((nope + rp) as f32).sqrt(),
            &AttendBufs {
                qa: &w.qa,
                qpe: &w.qpe,
                cache: &m.cache,
                scores: &w.scores,
                lat: &w.lat,
                lat_part: &w.lat_part,
            },
        )?;
        for (h, wv) in m.wv_b.iter().enumerate() {
            let (x, y) = (head(&w.lat, h, kl), head(&w.att, h, vd));
            matvec_rows(dev, &self.scratch, rec, wv, x, y, 1)?;
        }
        self.mv(dev, rec, &m.gate, &w.norm, Bind::all(&w.gl), 1)?;
        let n = (nh * vd) as u32;
        d(
            dev.vk,
            rec,
            &self.own.head_gate,
            &[Bind::all(&w.att), Bind::all(&w.gl)],
            &pc(&[n, vd as u32]),
            [n.div_ceil(64).max(1), 1, 1],
        )?;
        self.mv(dev, rec, &m.wo, &w.att, Bind::all(&w.mixed), 1)?;
        let row = self.model.cache_row_width();
        let bytes = (4 * row) as u64;
        dev.vk.copy_range(
            rec,
            Bind::range(&m.cache, (4 * pos * row) as u64, bytes),
            Bind::range(w.row_host.buffer(), (4 * m.row * row) as u64, bytes),
            bytes,
        );
        dev.vk.barrier(rec);
        Ok(())
    }

    /// `out = down(silu(gate(x)) * up(x))`.
    fn record_swiglu(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        f: &DenseW,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<(), VkError> {
        let w = &self.work;
        let gate_up = [(&f.gate, &w.g), (&f.up, &w.u)];
        matvec_rows_shared(dev, &self.scratch, rec, &gate_up, x, 1)?;
        silu_mul_flat(dev, rec, &w.g, &w.u, &w.act, f.down.cols)?;
        self.mv(dev, rec, &f.down, &w.act, Bind::all(out), 1)
    }

    fn run_token(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, VkError> {
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        let pos = self.pos;
        let table: Vec<f32> =
            rope_pair_cos_sin(self.model.hp.rope, pos as u32, &self.rope_scaling, None)
                .iter()
                .flat_map(|&(c, s)| [c, s])
                .collect();
        let (xb, table) = (f32s(&x), f32s(&table));
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let mut upload: Vec<(&Buffer, u64, &[u8])> = vec![(&self.work.x, 0, xb.as_slice())];
        if !table.is_empty() {
            upload.push((&self.work.rope, 0, table.as_slice()));
        }
        self.run_layers(&dev, pos, 1, want_logits, &upload)?;
        let logits = if want_logits {
            self.head.read_logits()?
        } else {
            Vec::new()
        };
        // the host's copy of the new latent rows, only now that every submission of the token has finished
        let width = self.model.cache_row_width();
        for (layer, st) in self.layers.iter().zip(&mut self.state.layers) {
            let (MixerW::Mla(m), LayerState::Attn(cache)) = (&layer.mixer, st) else {
                continue;
            };
            let raw = self.work.row_host.read(4 * m.row * width, 4 * width)?;
            cache.k.push(&bytes_f32(&raw), width);
        }
        self.pos += 1;
        self.state.pos = self.pos as u32;
        Ok(logits)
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

    /// The sequence as the CPU engine's state (recurrent KDA states, read from the device, and MLA key caches).
    ///
    /// # Errors
    /// [`VkError`] when the read fails.
    pub fn state(&self) -> Result<SeqState, VkError> {
        let mut st = self.state.clone();
        let shape = self.model.linear_shape();
        let (conv, s) = (4 * shape.window_len() as u64, 4 * shape.state_len() as u64);
        let parts: Vec<(&Buffer, u64)> = self
            .layers
            .iter()
            .filter_map(|l| match &l.mixer {
                MixerW::Kda(k) => Some([(&k.conv, conv), (&k.s, s)]),
                MixerW::Mla(_) => None,
            })
            .flatten()
            .collect();
        let mut read = self.vk.download_many(&parts)?.into_iter();
        for ls in &mut st.layers {
            if let LayerState::Linear(l) = ls {
                let (Some(c), Some(s)) = (read.next(), read.next()) else {
                    return Err(err(
                        "the device holds fewer recurrent layers than the state",
                    ));
                };
                l.conv = bytes_f32(&c);
                l.s = bytes_f32(&s);
            }
        }
        Ok(st)
    }

    /// Replaces the sequence state after checking every layer's kind and sizes.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model, or a failed upload.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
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
        let mut bytes: Vec<(&Buffer, Vec<u8>)> = Vec::new();
        for (il, (layer, ls)) in self.layers.iter().zip(&st.layers).enumerate() {
            match (&layer.mixer, ls) {
                (MixerW::Kda(k), LayerState::Linear(s)) => {
                    if s.conv.len() != shape.window_len() || s.s.len() != shape.state_len() {
                        return Err(err(format!("the KDA state of layer {il} does not fit")));
                    }
                    bytes.push((&k.conv, f32s(&s.conv)));
                    bytes.push((&k.s, f32s(&s.s)));
                }
                (MixerW::Mla(m), LayerState::Attn(c)) => {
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
                    if n > 0 {
                        bytes.push((&m.cache, f32s(&c.k.as_f32())));
                    }
                }
                _ => return Err(err(format!("layer {il} has the wrong state kind"))),
            }
        }
        // one buffer at a time: a batched upload would keep a staging buffer as large as the whole state
        for (buffer, data) in &bytes {
            self.vk.upload(buffer, data)?;
        }
        let mut state = st.clone();
        for ls in &mut state.layers {
            if let LayerState::Attn(c) = ls {
                // later rows are pushed as f32
                c.k = KvStore::F32(c.k.as_f32().into_owned());
            }
        }
        self.state = state;
        self.pos = pos;
        Ok(())
    }

    /// The session as a `bailingmoe3` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] when the state cannot be read or encoded.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        Ok(Slot::encode_bailingmoe3(
            &self.id,
            ids,
            &self.state()?,
            logits,
        ))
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

impl RoutedRow for BailingVk<'_> {
    const ARCH: &'static str = "bailingmoe3";

    fn parts(&self) -> RowParts<'_> {
        let hp = &self.model.hp;
        RowParts {
            vk: &self.vk,
            set: self.set,
            experts: self.experts.as_ref(),
            scratch: &self.scratch,
            route: &self.work.route,
            x: &self.work.x,
            head: &self.head,
            zero: &self.work.zero,
            down_all: &self.work.down_all,
            wts: &self.work.wts,
            width: hp.n_embd,
            eps: hp.eps,
            n_layer: self.layers.len(),
            n_expert: hp.n_expert,
            n_expert_used: hp.n_expert_used,
        }
    }

    /// The mixer and its residual, the FFN norm, then a dense FFN in full, or a routed layer's router, shared expert,
    /// route and the copy of its ids for the host.
    fn record_block(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        il: usize,
        pos: usize,
        t: usize,
    ) -> Result<bool, VkError> {
        if t != 1 {
            return Err(err("bailingmoe3 runs one row at a time"));
        }
        let hp = &self.model.hp;
        let (e, eps) = (hp.n_embd, hp.eps);
        let layer = &self.layers[il];
        let w = &self.work;
        let norm = |rec: &mut Recorder, x: &Buffer, g: &Buffer, y: &Buffer| {
            rmsnorm(dev.vk, rec, &dev.pipes.rmsnorm, x, g, y, e, 1, eps)
        };
        norm(rec, &w.x, &layer.attn_norm, &w.norm)?;
        match &layer.mixer {
            MixerW::Kda(k) => self.record_kda(dev, rec, k)?,
            MixerW::Mla(m) => self.record_mla(dev, rec, m, pos)?,
        }
        self.add(dev, rec, &w.mixed, &w.x, &w.residual, 1)?;
        norm(rec, &w.residual, &layer.ffn_norm, &w.norm2)?;
        match &layer.ffn {
            FfnW::Dense(f) => {
                self.record_swiglu(dev, rec, f, &w.norm2, &w.ffn)?;
                self.add(dev, rec, &w.ffn, &w.residual, &w.x, 1)?;
                Ok(false)
            }
            FfnW::Moe(m) => {
                self.mv(
                    dev,
                    rec,
                    &m.router,
                    &w.norm2,
                    Bind::all(&w.router_logits),
                    1,
                )?;
                let route = need(&dev.pipes.route_ds2, "route_ds2")?;
                let narrows = hp.n_group_used < hp.n_groups;
                let (groups, kept) = if narrows {
                    (hp.n_groups, hp.n_group_used)
                } else {
                    (0, 0)
                };
                d(
                    dev.vk,
                    rec,
                    route,
                    &[
                        Bind::all(&w.router_logits),
                        Bind::all(&m.bias),
                        Bind::all(&w.probs),
                        Bind::all(&w.route_scores),
                        Bind::all(&w.route_ids),
                        Bind::all(&w.wts),
                    ],
                    &pc(&[
                        hp.n_expert as u32,
                        hp.n_expert_used as u32,
                        u32::from(hp.sigmoid_gating),
                        groups as u32,
                        kept as u32,
                        u32::from(hp.weights_norm),
                        hp.weights_scale.to_bits(),
                        0,
                    ]),
                    [1, 1, 1],
                )?;
                let bytes = (4 * hp.n_expert_used) as u64;
                dev.vk.copy_range(
                    rec,
                    Bind::range(&w.route_ids, 0, bytes),
                    Bind::range(w.route.host.buffer(), 0, bytes),
                    bytes,
                );
                dev.vk.barrier(rec);
                // the shared expert does not wait for the route
                self.record_swiglu(dev, rec, &m.shared, &w.norm2, &w.sh)?;
                Ok(true)
            }
        }
    }

    fn record_routed(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        _il: usize,
        batch: &Batch<'_>,
    ) -> Result<(), VkError> {
        let (ids, held, last) = (batch.ids, batch.held, batch.last);
        let e = self.model.hp.n_embd;
        let w = &self.work;
        for &(id, ex) in held {
            let slot = ids
                .iter()
                .position(|&i| i == id)
                .ok_or_else(|| err(format!("expert {id} was not routed to")))?;
            let gate_up = [(&ex.mats[0], &w.g), (&ex.mats[1], &w.u)];
            matvec_rows_shared(dev, &self.scratch, rec, &gate_up, &w.norm2, 1)?;
            silu_mul_flat(dev, rec, &w.g, &w.u, &w.act, self.model.hp.n_ff_exp)?;
            let y = Bind::range(&w.down_all, (4 * slot * e) as u64, (4 * e) as u64);
            self.mv(dev, rec, &ex.mats[2], &w.act, y, 1)?;
        }
        if last {
            self.combine(dev, rec, &w.ffn, e, 1)?;
            self.add(dev, rec, &w.ffn, &w.sh, &w.mixed, 1)?;
            self.add(dev, rec, &w.mixed, &w.residual, &w.x, 1)?;
        }
        Ok(())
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
