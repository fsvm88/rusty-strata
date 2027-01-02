//! `qwen2moe` on the native Vulkan layer (queue item 5): ungated GQA attention with QKV biases and NEOX RoPE (no QK-norm),
//! then a softmax-routed MoE feed-forward (weights not renormalised) with a sigmoid-gated shared expert. One shared device
//! and pipeline set for the whole model; batched 64-token chunks for prefill and single-token decode both run through the
//! same layer path. The matrices are F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (router F32); cooperative prompt
//! GEMMs run on production widths. Slots use the CPU engine's `qwen2` kind (`Slot::encode_qwen2`), so sessions move
//! between the CPU and Vulkan engines.

use std::marker::PhantomData;

use strata_engine::model::SeqState;
use strata_engine::qwen2moe::{Qwen2Moe, Qwen2MoeHparams};
use strata_engine::rope::RopeScalingType;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

use crate::pooled::{ExpertW, Experts, LayerExperts, Routed, prepare_checked};
use crate::qwen35::{
    ActScratch, Dev, Mat, PAD_ROWS, Pipes, d, err, f32s, matvec_rows, matvec_rows_shared, need, pc,
    rope_pairs, silu_mul_flat, vec_f32,
};
use crate::routed_gqa::{self, AttnWeights, ChunkScratch, ChunkShape, QkStep, RopeKind};
use crate::seq::{
    AttnKv, Head, MatShape, Role, download_attn, install_attn, load_role, submit_with,
    validate_tokens,
};
use crate::weights::WKind;
use crate::{Bind, Buffer, Recorder, VkError, Vulkan};

const CHUNK2: usize = 64;

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    role: Role,
) -> Result<Mat, VkError> {
    let shape = MatShape {
        cols,
        rows,
        base_row: 0,
        expert: None,
    };
    load_role(vk, set, "qwen2moe", role, name, shape)
}

struct Qwen2Layer<'a> {
    attn: AttnWeights,
    router: Mat,
    ff: usize,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    sh_gate_inp: Mat,
    n_ff_shexp: usize,
    scratch: ActScratch,
    cs: ChunkScratch,
    e: usize,
    n_expert: usize,
    n_expert_used: usize,
    pos: usize,
    _set: PhantomData<&'a GgufSet>,
}

fn opt_vec_f32(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    len: usize,
) -> Result<Option<Buffer>, VkError> {
    if set.tensor_info(name).is_none() {
        Ok(None)
    } else {
        Ok(Some(vec_f32(vk, set, name, len)?))
    }
}

impl<'a> Qwen2Layer<'a> {
    fn load(
        vk: &Vulkan,
        set: &'a GgufSet,
        hp: &Qwen2MoeHparams,
        il: usize,
        max_ctx: usize,
    ) -> Result<Self, VkError> {
        let e = hp.n_embd;
        let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
        let qdim = nh * hd;
        let kvdim = nkv * hd;
        let ff = hp.n_ff_exp;
        let ne = hp.n_expert;
        let t = |s: &str| format!("blk.{il}.{s}");
        let attn_norm = vec_f32(vk, set, &t("attn_norm.weight"), e)?;
        let ffn_norm = vec_f32(vk, set, &t("ffn_norm.weight"), e)?;
        let q = load_mat(vk, set, &t("attn_q.weight"), e, qdim, Role::Matrix)?;
        let k = load_mat(vk, set, &t("attn_k.weight"), e, kvdim, Role::Matrix)?;
        let v = load_mat(vk, set, &t("attn_v.weight"), e, kvdim, Role::Matrix)?;
        let o = load_mat(vk, set, &t("attn_output.weight"), qdim, e, Role::Matrix)?;
        let bq = opt_vec_f32(vk, set, &t("attn_q.bias"), qdim)?;
        let bk = opt_vec_f32(vk, set, &t("attn_k.bias"), kvdim)?;
        let bv = opt_vec_f32(vk, set, &t("attn_v.bias"), kvdim)?;
        let attn = AttnWeights {
            attn_norm,
            ffn_norm,
            q,
            k,
            v,
            o,
            qk: QkStep::Bias,
            q_norm: None,
            k_norm: None,
            bq,
            bk,
            bv,
            rope: RopeKind::Neox,
            e,
            n_head: nh,
            n_head_kv: nkv,
            head_dim: hd,
            eps: hp.eps,
        };
        let router = load_mat(vk, set, &t("ffn_gate_inp.weight"), e, ne, Role::Router)?;
        let shff = hp.n_ff_shexp;
        let sh_gate = load_mat(vk, set, &t("ffn_gate_shexp.weight"), e, shff, Role::Matrix)?;
        let sh_up = load_mat(vk, set, &t("ffn_up_shexp.weight"), e, shff, Role::Matrix)?;
        let sh_down = load_mat(vk, set, &t("ffn_down_shexp.weight"), shff, e, Role::Matrix)?;
        let sh_gate_inp = Mat {
            buf: vec_f32(vk, set, &t("ffn_gate_inp_shexp.weight"), e)?,
            rows: 1,
            cols: e,
            kind: WKind::F32,
            round: None,
        };
        let max_cols = e.max(qdim).max(kvdim).max(ff).max(shff);
        let scratch = ActScratch::new(vk, max_cols, PAD_ROWS)?;
        let cs = ChunkScratch::new(
            vk,
            &ChunkShape {
                chunk: CHUNK2,
                max_ctx,
                e,
                qdim,
                kvdim,
                ff,
                ne,
                k: hp.n_expert_used,
                shared_ff: Some(shff),
                qk_norm: false,
            },
        )?;
        Ok(Self {
            attn,
            router,
            ff,
            sh_gate,
            sh_up,
            sh_down,
            sh_gate_inp,
            n_ff_shexp: shff,
            scratch,
            cs,
            e,
            n_expert: ne,
            n_expert_used: hp.n_expert_used,
            pos: 0,
            _set: PhantomData,
        })
    }

    fn reset(&mut self, vk: &Vulkan) -> Result<(), VkError> {
        vk.fill_zero(&self.cs.kc)?;
        vk.fill_zero(&self.cs.vc)?;
        self.pos = 0;
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "device, scratch, recorder, matrix, input/output and row count are in scope"
    )]
    fn mv(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        m: &Mat,
        x: &Buffer,
        y: &Buffer,
        t: usize,
    ) -> Result<(), VkError> {
        matvec_rows(dev, &self.scratch, rec, m, Bind::all(x), Bind::all(y), t)
    }

    fn record_moe_prep(&self, dev: &Dev, rec: &mut Recorder, t: usize) -> Result<(), VkError> {
        let cs = &self.cs;
        let tu = t as u32;
        self.mv(dev, rec, &self.router, &cs.norm2, &cs.router_logits, t)?;
        let push = pc(&[
            self.n_expert as u32,
            self.n_expert_used as u32,
            0,
            if t == 1 { 0 } else { tu },
        ]);
        if t == 1 {
            let route = need(&dev.pipes.route, "route_fast")?;
            d(
                dev.vk,
                rec,
                route,
                &[
                    Bind::all(&cs.router_logits),
                    Bind::all(&cs.route_probs),
                    Bind::all(&cs.route_ids),
                    Bind::all(&cs.wts),
                ],
                &push,
                [1, 1, 1],
            )?;
        } else {
            let route = need(&dev.pipes.route_t, "route_t")?;
            d(
                dev.vk,
                rec,
                route,
                &[
                    Bind::all(&cs.router_logits),
                    Bind::all(&cs.route_probs),
                    Bind::all(&cs.route_ids),
                    Bind::all(&cs.wts),
                ],
                &push,
                [tu, 1, 1],
            )?;
        }
        matvec_rows_shared(
            dev,
            &self.scratch,
            rec,
            &[(&self.sh_gate, &cs.g), (&self.sh_up, &cs.u)],
            &cs.norm2,
            t,
        )?;
        silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, t * self.n_ff_shexp)?;
        let sh = cs.shared_bufs()?;
        self.mv(dev, rec, &self.sh_down, &cs.act, &sh.out, t)?;
        self.mv(dev, rec, &self.sh_gate_inp, &cs.norm2, &sh.gate, t)
    }

    /// The prefix of the layer over `t` rows: attention, then the router and the shared expert, then the route ids copied
    /// to `route_host`. Nothing is submitted here; the caller ends and submits the recording.
    fn record_prefix(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        hidden: &Buffer,
        table: &Buffer,
    ) -> Result<(), VkError> {
        routed_gqa::record_attn(
            dev,
            rec,
            &self.attn,
            &self.scratch,
            &self.cs,
            self.pos,
            t,
            hidden,
            table,
        )?;
        self.record_moe_prep(dev, rec, t)?;
        let cs = &self.cs;
        let bytes = (4 * t * self.n_expert_used) as u64;
        dev.vk.copy_range(
            rec,
            Bind::range(&cs.route_ids, 0, bytes),
            Bind::range(cs.route_host.buffer(), 0, bytes),
            bytes,
        );
        dev.vk.barrier(rec);
        Ok(())
    }

    /// The route ids of the `t` rows of the last prefix, from `route_host`: valid once that submission has finished.
    fn read_route_ids(&self, t: usize) -> Result<Vec<Vec<usize>>, VkError> {
        let k = self.n_expert_used;
        let raw = self.cs.route_host.read(0, 4 * t * k)?;
        let ids: Vec<usize> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c) as usize)
            .collect();
        Ok(ids.chunks(k).map(<[usize]>::to_vec).collect())
    }

    /// The experts of one batch of a routed chunk, and the combine step with the last one (which writes `hidden`).
    #[allow(
        clippy::too_many_arguments,
        reason = "device, recorder, routes, batch, row count, last flag and the hidden buffer are all in scope"
    )]
    fn record_moe_routed(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        routed: &Routed,
        held: &[(usize, &ExpertW)],
        t: usize,
        last: bool,
        hidden: &Buffer,
    ) -> Result<(), VkError> {
        let cs = &self.cs;
        let (e, k, ff) = (self.e, self.n_expert_used, self.ff);
        let total_uses = routed.uses();
        let rows = need(&dev.pipes.rows, "rows gather_scatter")?;
        for &(id, ex) in held {
            let (cursor, n_rows) = routed.span(id);
            let n_vals = n_rows * e;
            d(
                dev.vk,
                rec,
                rows,
                &[
                    Bind::all(&cs.norm2),
                    Bind::range(
                        cs.expert_idx.buffer(),
                        (cursor * 4) as u64,
                        (n_rows * 4) as u64,
                    ),
                    Bind::all(&cs.expert_x),
                ],
                &pc(&[e as u32, n_rows as u32, 0, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
            matvec_rows_shared(
                dev,
                &self.scratch,
                rec,
                &[(&ex.mats[0], &cs.g), (&ex.mats[1], &cs.u)],
                &cs.expert_x,
                n_rows,
            )?;
            silu_mul_flat(dev, rec, &cs.g, &cs.u, &cs.act, n_rows * ff)?;
            self.mv(dev, rec, &ex.mats[2], &cs.act, &cs.expert_out, n_rows)?;
            d(
                dev.vk,
                rec,
                rows,
                &[
                    Bind::all(&cs.expert_out),
                    Bind::range(
                        cs.expert_idx.buffer(),
                        ((total_uses + cursor) * 4) as u64,
                        (n_rows * 4) as u64,
                    ),
                    Bind::all(&cs.down_all),
                ],
                &pc(&[e as u32, n_rows as u32, 1, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
        }
        if !last {
            return Ok(());
        }
        let sh = cs.shared_bufs()?;
        let combine = need(&dev.pipes.moe_combine_t, "moe_combine_t")?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&cs.residual),
                Bind::all(&cs.down_all),
                Bind::all(&cs.wts),
                Bind::all(&sh.out),
                Bind::all(&sh.gate),
                Bind::all(hidden),
            ],
            &pc(&[e as u32, k as u32, 1, 1, t as u32, 0, 0, 0]),
            [(e as u32).div_ceil(64).max(1), t as u32, 1],
        )
    }
}

/// A `qwen2moe` model on one native Vulkan device (queue item 5).
pub struct Qwen2Vk<'a> {
    model: Qwen2Moe<'a>,
    id: String,
    layers: Vec<Qwen2Layer<'a>>,
    experts: Experts,
    set: &'a GgufSet,
    pipes: Pipes,
    pub(crate) head: Head,
    max_ctx: usize,
    pos: usize,
    /// The hidden rows of the chunk in flight: uploaded once per call, updated in place by every layer, read by the head.
    hidden: Buffer,
    /// The RoPE table of the chunk in flight (`head_dim` values per row), the same for every layer.
    rope: Buffer,
    /// Declared last: every buffer and pipeline above frees itself on drop and needs the device alive.
    pub(crate) vk: Vulkan,
}

impl<'a> Qwen2Vk<'a> {
    /// Loads a `qwen2moe` file for at most `max_ctx` tokens.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported model/kind/rope scaling, a shader or device allocation failure.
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
        let model = Qwen2Moe::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8 {
            return Err(err(format!(
                "the route_fast kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        if model.rope_scaling().kind != RopeScalingType::None {
            return Err(err(
                "rope scaling is not implemented for qwen2moe on Vulkan",
            ));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let pipes = Pipes::load(&vk, false, true, true, e)?;
        let output = load_mat(&vk, set, "output.weight", e, hp.n_vocab, Role::Matrix)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(Qwen2Layer::load(&vk, set, &hp, il, max_ctx)?);
        }
        let head = Head::load(&vk, set, output, e)?;
        let rows = CHUNK2.max(PAD_ROWS);
        let hidden = vk.buffer(4 * (rows * e) as u64)?;
        let rope = vk.buffer(4 * (rows * hp.head_dim) as u64)?;
        // the experts last: what they may take is what the rest has left
        let ff = hp.n_ff_exp;
        let tensors = (0..hp.n_layer)
            .map(|il| LayerExperts::gate_up_down(il, e, ff))
            .collect();
        let experts = Experts::new(
            set,
            |set, t, expert| {
                prepare_checked(set, t, expert, "qwen2moe", |ty| Role::Matrix.allowed(ty))
            },
            hp.n_expert,
            tensors,
            expert_budget,
        )?;
        experts.fill_all(&vk, set)?;
        let id = set.model_id().to_string();
        Ok(Self {
            model,
            id,
            layers,
            experts,
            set,
            pipes,
            head,
            max_ctx,
            pos: 0,
            hidden,
            rope,
            vk,
        })
    }

    /// What [`crate::ExpertTier`] works on.
    pub(crate) fn pooled_parts(&self) -> Option<(&Vulkan, &GgufSet, &Experts)> {
        Some((&self.vk, self.set, &self.experts))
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

    /// Routed experts per layer.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Tokens one batched prefill piece takes.
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        CHUNK2
    }

    /// KV bytes the sequence holds at its current position (f32 cells).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        self.pos * self.model.hp.n_head_kv * self.model.hp.head_dim * 2 * 4 * self.layers.len()
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        1024 + self.pos * 4 + 8 * self.pos * width * self.layers.len()
    }

    /// Starts a new sequence: clears every layer's KV cache and the position.
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub fn reset(&mut self) -> Result<(), VkError> {
        for layer in &mut self.layers {
            layer.reset(&self.vk)?;
        }
        self.pos = 0;
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        validate_tokens(tokens, self.model.hp.n_vocab, self.pos, self.max_ctx)
    }

    /// Checks a chunk of `t` rows and returns the bytes of its embedding rows `x` (for `hidden`) and of the RoPE table
    /// of positions `pos..pos + t` (for `rope`). Nothing is uploaded here: [`Self::run_chunk`] records the copies in its
    /// first submission. Every layer has the same head size and RoPE base, so one table serves them all.
    fn row_bytes(&self, x: &[f32], t: usize) -> Result<(Vec<u8>, Vec<u8>), VkError> {
        let (e, hd) = (self.model.hp.n_embd, self.model.hp.head_dim);
        if t == 0 || t > CHUNK2 {
            return Err(err(format!("a chunk holds 1..={CHUNK2} tokens, not {t}")));
        }
        if x.len() != t * e {
            return Err(err(format!(
                "input has {} values, expected {}",
                x.len(),
                t * e
            )));
        }
        if self.pos + t > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {} cells",
                self.pos, t, self.max_ctx
            )));
        }
        let mut table = Vec::with_capacity(t * hd);
        for i in 0..t {
            table.extend_from_slice(&rope_pairs(
                hd,
                (self.pos + i) as u32,
                self.model.hp.rope_base,
                None,
            ));
        }
        Ok((f32s(x), f32s(&table)))
    }

    /// Runs every layer over the `t` rows whose bytes `rows` came from [`Self::row_bytes`] (the output stays in
    /// `hidden`), with one host wait per layer (ADR 0064, step A). The prefix of layer 0 is submitted first, and the
    /// copy of `rows` is recorded ahead of it. Each layer's expert batches then run on the host-read route ids; the last
    /// batch of a layer also records the prefix of the next layer, and after the last layer the head over row `head`
    /// (when given), so that submission is the layer's only wait. Returns the logits when `head` is given. Positions
    /// advance only once every submission has finished.
    fn run_chunk(
        &mut self,
        t: usize,
        head: Option<u64>,
        rows: &(Vec<u8>, Vec<u8>),
    ) -> Result<Option<Vec<f32>>, VkError> {
        let n = self.layers.len();
        if n == 0 {
            return Err(err("the model has no layers"));
        }
        let k = self.model.hp.n_expert_used;
        let n_expert = self.model.hp.n_expert;
        let eps = self.model.hp.eps;
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        let (hidden, rope, head_unit) = (&self.hidden, &self.rope, &self.head);
        let upload = [
            (hidden, 0u64, rows.0.as_slice()),
            (rope, 0u64, rows.1.as_slice()),
        ];
        submit_with(&self.vk, |rec| {
            self.vk.record_upload(rec, &upload)?;
            self.layers[0].record_prefix(&dev, rec, t, hidden, rope)
        })?;
        for il in 0..n {
            let ids = self.layers[il].read_route_ids(t)?;
            let routed = Routed::new(&ids, k, n_expert)?;
            self.layers[il]
                .cs
                .expert_idx
                .write(0, &routed.index_bytes(k))?;
            let next = il + 1;
            let mut chained = false;
            let (layers, experts) = (&self.layers, &self.experts);
            experts.run_batches(&self.vk, self.set, il, &routed, |held, last| {
                chained |= last;
                submit_with(&self.vk, |rec| {
                    layers[il].record_moe_routed(&dev, rec, &routed, held, t, last, hidden)?;
                    if !last {
                        Ok(())
                    } else if next < n {
                        layers[next].record_prefix(&dev, rec, t, hidden, rope)
                    } else if let Some(offset) = head {
                        head_unit.record_rows(&dev, rec, hidden, offset, eps)
                    } else {
                        Ok(())
                    }
                })
            })?;
            if !chained {
                return Err(err("no expert batch ran for a layer"));
            }
        }
        let logits = match head {
            Some(_) => Some(self.head.read_logits()?),
            None => None,
        };
        for layer in &mut self.layers {
            layer.pos += t;
        }
        self.pos += t;
        Ok(logits)
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    ///
    /// # Errors
    /// [`VkError`] for an out-of-vocabulary token, a full context, or a device failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        let rows = self.row_bytes(&x, 1)?;
        self.run_chunk(1, Some(0), &rows)?
            .ok_or_else(|| err("the head did not run"))
    }

    /// Feeds a prompt chunk and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let e = self.model.hp.n_embd;
        let mut logits = None;
        for (i, part) in tokens.chunks(CHUNK2).enumerate() {
            let t = part.len();
            let mut x = Vec::with_capacity(t * e);
            for &token in part {
                let row = self
                    .model
                    .embed(token)
                    .map_err(|e| err(format!("embed: {e}")))?;
                x.extend_from_slice(&row);
            }
            let rows = self.row_bytes(&x, t)?;
            // only the last chunk feeds the head: its last row holds the logits' token
            let last_chunk = i * CHUNK2 + t == tokens.len();
            let head = last_chunk.then(|| ((t - 1) * e * 4) as u64);
            logits = self.run_chunk(t, head, &rows)?;
        }
        logits.ok_or_else(|| err("no tokens to run"))
    }

    /// The sequence as the CPU engine's state: one f32 KV cache per layer.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        download_attn(&self.vk, &self.attn_kv(), self.pos)
    }

    /// Replaces the sequence with `st`; every layer must be an attention cache of `pos` whole f32 rows.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model or an upload failure.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        let pos = install_attn(&self.vk, &self.attn_kv(), st, self.max_ctx)?;
        for layer in &mut self.layers {
            layer.pos = pos;
        }
        self.pos = pos;
        Ok(())
    }

    fn attn_kv(&self) -> Vec<AttnKv<'_>> {
        let width = self.model.hp.n_head_kv * self.model.hp.head_dim;
        self.layers
            .iter()
            .map(|l| AttnKv {
                kc: &l.cs.kc,
                vc: &l.cs.vc,
                width,
            })
            .collect()
    }

    /// The session as a `qwen2` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_qwen2(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_qwen2(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_testkit as testkit;
    use strata_testkit::parity::{set_of, worst_per_value as worst};
    use testkit::moe_trio::argmax;

    fn model_bytes(quantised: bool) -> Vec<u8> {
        testkit::tiny_qwen2moe_opts(
            11,
            &testkit::Qwen2Opts {
                quantised,
                ..testkit::Qwen2Opts::default()
            },
        )
    }

    fn cpu_logits(model: &Qwen2Moe<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    // covers S19-R052
    #[test]
    fn synthetic_qwen2moe_decode_f32_and_q8_matches_cpu() {
        for quantised in [false, true] {
            let bytes = model_bytes(quantised);
            let set = set_of(&bytes);
            let model = Qwen2Moe::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = Qwen2Vk::open(&set, 16).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(got.len(), w.len());
                assert_eq!(argmax(&got), argmax(w), "greedy token after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert_eq!(dev.positions(), tokens.len());
            let tol = if quantised { 2e-5 } else { 2e-4 };
            assert!(worst_rel < tol, "qwen2moe decode worst {worst_rel:e}");
            dev.reset().unwrap();
            let again = dev.step(tokens[0]).unwrap();
            assert_eq!(argmax(&again), argmax(&want[0]));
            assert!(worst(&again, &want[0]) < tol);
            eprintln!("qwen2moe quantised={quantised} decode worst rel {worst_rel:e}");
        }
    }

    #[test]
    fn qwen2_engine_requires_an_untied_output() {
        let bytes = testkit::tiny_qwen2moe_opts(
            7,
            &testkit::Qwen2Opts {
                quantised: true,
                omit: vec!["output.weight".into()],
                ..testkit::Qwen2Opts::default()
            },
        );
        let set = set_of(&bytes);
        assert!(Qwen2Moe::load(&set).is_err());
        let e = Qwen2Vk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("output.weight") || e.contains("model:"), "{e}");
    }

    #[test]
    fn synthetic_qwen2moe_prefill_and_slots_match_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen2Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = Qwen2Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let prefill_err = worst(&got, &want);
        assert!(prefill_err < 2e-5, "prefill error {prefill_err:e}");
        let slot_bytes = dev.slot_bytes(&tokens, &got).unwrap();
        let cpu_state = Slot::decode(&slot_bytes, &id)
            .unwrap()
            .into_qwen2(&model)
            .unwrap();
        assert_eq!(cpu_state.pos, tokens.len() as u32);
        let mut cpu_cont = cpu_state;
        let cpu_next = model.forward(&mut cpu_cont, 42).unwrap();
        let got_next = dev.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert_eq!(argmax(&got_next), argmax(&cpu_next));
        assert!(worst(&got_next, &want_next) < 2e-5);
        let mut b = Qwen2Vk::open(&set, 16).unwrap();
        let (ids, logits) = b.load_slot(&slot_bytes).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        assert_eq!(b.slot_bytes(&tokens, &got).unwrap(), slot_bytes);
        let restored = b.step(42).unwrap();
        assert_eq!(worst(&restored, &got_next), 0.0);
        // A CPU slot restores on the device too.
        let mut cpu_fresh = model.new_state();
        let mut cpu_logits = Vec::new();
        for &tok in &tokens {
            cpu_logits = model.forward(&mut cpu_fresh, tok).unwrap();
        }
        let cpu_slot = Slot::encode_qwen2(&id, &tokens, &cpu_fresh, &cpu_logits);
        let mut c = Qwen2Vk::open(&set, 16).unwrap();
        let (ids, loaded) = c.load_slot(&cpu_slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, cpu_logits);
        let got_cpu = c.step(42).unwrap();
        assert_eq!(argmax(&got_cpu), argmax(&cpu_next));
        assert!(worst(&got_cpu, &cpu_next) < 2e-5);
    }

    #[test]
    fn synthetic_qwen2moe_multi_chunk_prefill_matches_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen2Moe::load(&set).unwrap();
        let tokens: Vec<u32> = (0..CHUNK2 + 2).map(|i| ((i * 7 + 3) % 96) as u32).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = Qwen2Vk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-5, "multi-chunk prefill error {err:e}");
        assert_eq!(dev.positions(), tokens.len());
    }

    #[test]
    fn synthetic_qwen2moe_step_has_one_wait_per_layer() {
        let set = set_of(&model_bytes(true));
        let mut dev = Qwen2Vk::open(&set, 16).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        dev.step(7).unwrap();
        let before = testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = testkit::faults::waits() - before;
        // the first submission (the rows copied in, then the prefix of layer 0), one submission per layer (the last of
        // each also carries the next prefix, or the head for the last layer); the logits are read without a wait: none
        // per routing step
        assert_eq!(
            waits,
            dev.n_layer() + 1,
            "a step waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    #[test]
    fn qwen2_engine_refuses_another_architecture() {
        let dense = testkit::tiny_qwen3_dense_opts(11, &testkit::Qwen2Opts::default());
        let set = set_of(&dense);
        let e = Qwen2Vk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("model:"), "{e}");
    }
}
