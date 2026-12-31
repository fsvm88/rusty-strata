//! `gpt-oss` on the native Vulkan layer (queue item 9): GQA attention with optional QKV biases, an output bias, a per-head
//! sink logit, NEOX RoPE and a sliding window on every other layer, then a post-attention RMS norm and a biased router and
//! routed MoE with per-expert biases and the clipped `swiglu_oai` activation. Batched 64-token chunks for prefill and
//! single-token decode share the layer path. Slots use the CPU engine's `gpt-oss` kind (`Slot::encode_gptoss`).

use std::marker::PhantomData;

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::gptoss::{GptOss, GptOssHparams};
use strata_engine::model::{LayerState, SeqState};
use strata_engine::rope::rope_pair_cos_sin;
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::qwen35::{
    ActScratch, Dev, Mat, PAD_ROWS, Pipes, bytes_f32, d, err, f32s, matvec_rows, pc, rmsnorm,
    vec_f32, zero,
};
use crate::weights::{PreparedKind, WKind, prep_rows};
use crate::{Bind, Buffer, HostBuffer, Recorder, VkError, Vulkan};

const CHUNKG: usize = 64;

#[derive(Clone, Copy)]
enum GptRole {
    Matrix,
    Router,
}

impl GptRole {
    fn allowed(self, ty: GgmlType) -> bool {
        match self {
            Self::Matrix => matches!(
                ty,
                GgmlType::F32
                    | GgmlType::F16
                    | GgmlType::Bf16
                    | GgmlType::Q8_0
                    | GgmlType::Q4K
                    | GgmlType::Q5K
                    | GgmlType::Q6K
                    | GgmlType::Q5_0
                    | GgmlType::Iq4Xs
                    | GgmlType::Iq4Nl
            ),
            Self::Router => ty == GgmlType::F32,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Matrix => "matrix",
            Self::Router => "F32 router",
        }
    }
}

fn load_mat_ex(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    expert: Option<(usize, usize)>,
    role: GptRole,
) -> Result<Mat, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("missing tensor {name}")))?;
    if !role.allowed(info.ty) {
        return Err(err(format!(
            "{name}: {:?} is not supported as a {} weight for gptoss on Vulkan",
            info.ty,
            role.name()
        )));
    }
    let p = prep_rows(set, name, cols, rows, 0, expert)?;
    let kind = match p.kind {
        PreparedKind::F32 => {
            if p.bytes.len() != rows * cols * 4 {
                return Err(err(format!(
                    "{name}: prepared {} bytes, expected {}",
                    p.bytes.len(),
                    rows * cols * 4
                )));
            }
            WKind::F32
        }
        PreparedKind::Q8_0 => WKind::Q8_0,
        PreparedKind::Quant(k) => WKind::Quant(k),
    };
    if p.bytes.is_empty() {
        return Err(err(format!("{name}: prepared no bytes")));
    }
    let buf = vk.buffer(p.bytes.len() as u64)?;
    vk.upload(&buf, &p.bytes)?;
    Ok(Mat {
        buf,
        rows,
        cols,
        kind,
        round: p.round,
    })
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    role: GptRole,
) -> Result<Mat, VkError> {
    load_mat_ex(vk, set, name, cols, rows, None, role)
}

struct ExpertW {
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// One MXFP4 expert stack (all experts of one projection), repacked from 17-byte GGUF blocks to the 20-byte
/// packed form the `expert_mxfp4` kernel reads (E8M0 scale as f32 bits, then 16 nibble bytes).
struct MxMat {
    buf: Buffer,
    rows: usize,
    nb: usize,
    slot_words: usize,
}

struct MxStack {
    gate: MxMat,
    up: MxMat,
    down: MxMat,
}

fn load_mx(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    ne: usize,
) -> Result<MxMat, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("missing tensor {name}")))?;
    if info.ty != GgmlType::Mxfp4 {
        return Err(err(format!(
            "{name}: {:?} is not MXFP4 on the MXFP4 expert path",
            info.ty
        )));
    }
    if info.dims != [cols as u64, rows as u64, ne as u64] {
        return Err(err(format!(
            "{name}: dims {:?}, want [{cols}, {rows}, {ne}]",
            info.dims
        )));
    }
    if !cols.is_multiple_of(32) {
        return Err(err(format!(
            "{name}: {cols} columns is not whole 32-value blocks"
        )));
    }
    let data = set
        .tensor_data(name)
        .map_err(|e| err(format!("{name}: {e}")))?;
    let nb = cols / 32;
    let per_expert = rows * nb * 17;
    if data.len() < per_expert * ne {
        return Err(err(format!(
            "{name}: {} bytes, want at least {}",
            data.len(),
            per_expert * ne
        )));
    }
    let mut packed = Vec::with_capacity(ne * rows * nb * 20);
    for e in 0..ne {
        let slice = &data[e * per_expert..(e + 1) * per_expert];
        for block in slice.as_chunks::<17>().0 {
            let scale = strata_gguf::vecdot::e8m0_to_f32_half(block[0]);
            packed.extend_from_slice(&scale.to_bits().to_le_bytes());
            packed.extend_from_slice(&block[1..]);
        }
    }
    let buf = vk.buffer(packed.len() as u64)?;
    vk.upload(&buf, &packed)?;
    Ok(MxMat {
        buf,
        rows,
        nb,
        slot_words: rows * nb * 5,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "device, scratch, group starts/perm, matrix, slot count, per-slot mode, bias, output and experts are in scope"
)]
fn mx_mv_grouped_rows(
    dev: &Dev,
    rec: &mut Recorder,
    scratch: &ActScratch,
    starts: &Buffer,
    perm: &Buffer,
    m: &MxMat,
    k: usize,
    per_slot: u32,
    bias: &Buffer,
    y: &Buffer,
    ne: usize,
) -> Result<(), VkError> {
    let pipe = dev
        .pipes
        .mxfp4_grouped_rows
        .as_ref()
        .ok_or_else(|| err("expert_mxfp4_grouped_rows pipeline missing"))?;
    d(
        dev.vk,
        rec,
        pipe,
        &[
            Bind::all(&m.buf),
            Bind::all(&scratch.q),
            Bind::all(&scratch.d),
            Bind::all(bias),
            Bind::all(starts),
            Bind::all(perm),
            Bind::all(y),
        ],
        &pc(&[
            m.rows as u32,
            m.nb as u32,
            m.slot_words as u32,
            per_slot,
            k.trailing_zeros(),
        ]),
        [m.rows as u32, ne as u32, 1],
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "device, scratch, ids, matrix, slot count, per-slot mode, bias, output and token count are in scope"
)]
fn mx_mv_rows_ids(
    dev: &Dev,
    rec: &mut Recorder,
    scratch: &ActScratch,
    ids: &Buffer,
    m: &MxMat,
    k: usize,
    per_slot: u32,
    bias: &Buffer,
    y: &Buffer,
    t: usize,
) -> Result<(), VkError> {
    let pipe = dev
        .pipes
        .mxfp4_rows_ids
        .as_ref()
        .ok_or_else(|| err("expert_mxfp4_rows_ids pipeline missing"))?;
    d(
        dev.vk,
        rec,
        pipe,
        &[
            Bind::all(&m.buf),
            Bind::all(&scratch.q),
            Bind::all(&scratch.d),
            Bind::all(bias),
            Bind::all(ids),
            Bind::all(y),
        ],
        &pc(&[
            m.rows as u32,
            m.nb as u32,
            m.slot_words as u32,
            per_slot,
            k as u32,
        ]),
        [(t * k) as u32, (m.rows as u32).div_ceil(4).max(1), 1],
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "device, activation scratch, item buffer, matrix, expert id, row count and buffers are in scope"
)]
fn mx_mv(
    dev: &Dev,
    rec: &mut Recorder,
    scratch: &ActScratch,
    items_buf: &Buffer,
    items_offset: usize,
    m: &MxMat,
    n_rows: usize,
    x: &Buffer,
    y: &Buffer,
) -> Result<(), VkError> {
    let vk = dev.vk;
    let nblocks = n_rows * m.nb;
    let nblocks_u = nblocks.max(1) as u32;
    d(
        vk,
        rec,
        &dev.pipes.quant_q8_0,
        &[Bind::all(x), Bind::all(&scratch.q), Bind::all(&scratch.d)],
        &pc(&[nblocks_u, 0, 0, 0]),
        [nblocks_u, 1, 1],
    )?;
    let pipe = dev
        .pipes
        .mxfp4_chunk
        .as_ref()
        .ok_or_else(|| err("expert_mxfp4_chunk pipeline missing"))?;
    let items = Bind::range(items_buf, (items_offset * 8) as u64, (n_rows * 8) as u64);
    d(
        vk,
        rec,
        pipe,
        &[
            Bind::all(&m.buf),
            Bind::all(&scratch.q),
            Bind::all(&scratch.d),
            Bind::all(y),
            items,
        ],
        &pc(&[m.rows as u32, m.nb as u32, m.slot_words as u32, 1]),
        [(m.rows as u32).div_ceil(4).max(1), n_rows as u32, 1],
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "device, scratch, ids buffer, matrix, slot count, modes and output buffer are in scope"
)]
fn mx_mv_ids(
    dev: &Dev,
    rec: &mut Recorder,
    scratch: &ActScratch,
    ids: &Buffer,
    m: &MxMat,
    k: usize,
    x_first: u32,
    per_slot: u32,
    y: &Buffer,
) -> Result<(), VkError> {
    let pipe = dev
        .pipes
        .mxfp4_ids
        .as_ref()
        .ok_or_else(|| err("expert_mxfp4_ids pipeline missing"))?;
    d(
        dev.vk,
        rec,
        pipe,
        &[
            Bind::all(&m.buf),
            Bind::all(&scratch.q),
            Bind::all(&scratch.d),
            Bind::all(y),
            Bind::all(ids),
        ],
        &pc(&[
            m.rows as u32,
            m.nb as u32,
            m.slot_words as u32,
            x_first,
            per_slot,
        ]),
        [m.rows as u32, k as u32, 1],
    )
}

fn bias_ids(
    dev: &Dev,
    rec: &mut Recorder,
    x: &Buffer,
    bias: &Buffer,
    ids: &Buffer,
    rows: usize,
    k: usize,
) -> Result<(), VkError> {
    let pipe = dev
        .pipes
        .expert_bias_ids
        .as_ref()
        .ok_or_else(|| err("gptoss expert_bias_ids pipeline missing"))?;
    let total = rows * k;
    d(
        dev.vk,
        rec,
        pipe,
        &[Bind::all(x), Bind::all(bias), Bind::all(ids)],
        &pc(&[rows as u32, k as u32, 0, 0]),
        [(total as u32).div_ceil(64).max(1), 1, 1],
    )
}

struct ChunkGptScratch {
    x: Buffer,
    norm: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qrot: Buffer,
    att: Buffer,
    mixed: Buffer,
    residual: Buffer,
    norm2: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    final_out: Buffer,
    router_logits: Buffer,
    route_probs: Buffer,
    route_ids: Buffer,
    wts: Buffer,
    down_all: Buffer,
    zero: Buffer,
    items: Buffer,
    expert_x: Buffer,
    expert_out: Buffer,
    expert_idx: Buffer,
    grp_counts: Buffer,
    grp_starts: Buffer,
    grp_cursor: Buffer,
    grp_perm: Buffer,
    kc: Buffer,
    vc: Buffer,
}

impl ChunkGptScratch {
    #[allow(
        clippy::too_many_arguments,
        reason = "the layer's weight dimensions all size one chunk scratch"
    )]
    fn new(
        vk: &Vulkan,
        max_ctx: usize,
        e: usize,
        qdim: usize,
        kvdim: usize,
        ff: usize,
        ne: usize,
        k: usize,
    ) -> Result<Self, VkError> {
        let t = CHUNKG.max(PAD_ROWS);
        let ff_rows = t.max(CHUNKG * k.max(1));
        let b = |n: usize| -> Result<Buffer, VkError> { vk.buffer(4 * n.max(1) as u64) };
        Ok(Self {
            x: b(t * e)?,
            norm: b(t * e)?,
            qraw: b(t * qdim)?,
            kraw: b(t * kvdim)?,
            vraw: b(t * kvdim)?,
            qrot: b(t * qdim)?,
            att: b(t * qdim)?,
            mixed: b(t * e)?,
            residual: b(t * e)?,
            norm2: b(t * e)?,
            g: b(ff_rows * ff)?,
            u: b(ff_rows * ff)?,
            act: b(ff_rows * ff)?,
            final_out: b(t * e)?,
            router_logits: b(t * ne)?,
            route_probs: b(t * ne)?,
            route_ids: b(t * k)?,
            wts: b(t * k)?,
            down_all: b(t * k * e)?,
            zero: zero(vk, 4 * e as u64)?,
            items: b(2 * t * k)?,
            expert_x: b(t * e)?,
            expert_out: b(t * e)?,
            expert_idx: b(2 * t * k)?,
            grp_counts: b(ne + 1)?,
            grp_starts: b(ne + 1)?,
            grp_cursor: b(ne + 1)?,
            grp_perm: b(t * k)?,
            kc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
            vc: zero(vk, (4 * max_ctx * kvdim) as u64)?,
        })
    }
}

struct GptOssLayer<'a> {
    attn_norm: Buffer,
    post_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    bq: Option<Buffer>,
    bk: Option<Buffer>,
    bv: Option<Buffer>,
    bo: Buffer,
    sinks: Buffer,
    router: Mat,
    router_b: Buffer,
    experts: Vec<ExpertW>,
    mx: Option<MxStack>,
    n_ff_exp: usize,
    gate_b: Buffer,
    up_b: Buffer,
    down_b: Buffer,
    /// Sliding window in cells (0: full attention layer).
    window: usize,
    scratch: ActScratch,
    cs: ChunkGptScratch,
    e: usize,
    n_expert: usize,
    n_expert_used: usize,
    eps: f32,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    max_ctx: usize,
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

fn add_bias_rows(
    dev: &Dev,
    rec: &mut Recorder,
    x: &Buffer,
    b: &Buffer,
    rows: usize,
    cols: usize,
) -> Result<(), VkError> {
    let n = rows * cols;
    d(
        dev.vk,
        rec,
        &dev.pipes.bias,
        &[Bind::all(x), Bind::all(b)],
        &pc(&[cols as u32, rows as u32]),
        [(n as u32).div_ceil(256).max(1), 1, 1],
    )
}

fn add_bias_slice(
    dev: &Dev,
    rec: &mut Recorder,
    x: &Buffer,
    b: &Buffer,
    offset: usize,
    rows: usize,
    cols: usize,
) -> Result<(), VkError> {
    let n = rows * cols;
    d(
        dev.vk,
        rec,
        &dev.pipes.bias_at,
        &[Bind::all(x), Bind::all(b)],
        &pc(&[cols as u32, rows as u32, offset as u32, 0]),
        [(n as u32).div_ceil(256).max(1), 1, 1],
    )
}

impl<'a> GptOssLayer<'a> {
    fn load(
        vk: &Vulkan,
        set: &'a GgufSet,
        hp: &GptOssHparams,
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
        let post_norm = vec_f32(vk, set, &t("post_attention_norm.weight"), e)?;
        let q = load_mat(vk, set, &t("attn_q.weight"), e, qdim, GptRole::Matrix)?;
        let k = load_mat(vk, set, &t("attn_k.weight"), e, kvdim, GptRole::Matrix)?;
        let v = load_mat(vk, set, &t("attn_v.weight"), e, kvdim, GptRole::Matrix)?;
        let o = load_mat(vk, set, &t("attn_output.weight"), qdim, e, GptRole::Matrix)?;
        let bq = opt_vec_f32(vk, set, &t("attn_q.bias"), qdim)?;
        let bk = opt_vec_f32(vk, set, &t("attn_k.bias"), kvdim)?;
        let bv = opt_vec_f32(vk, set, &t("attn_v.bias"), kvdim)?;
        let bo = vec_f32(vk, set, &t("attn_output.bias"), e)?;
        let sinks = vec_f32(vk, set, &t("attn_sinks.weight"), nh)?;
        let router = load_mat(vk, set, &t("ffn_gate_inp.weight"), e, ne, GptRole::Router)?;
        let router_b = vec_f32(vk, set, &t("ffn_gate_inp.bias"), ne)?;
        let gate_b = vec_f32(vk, set, &t("ffn_gate_exps.bias"), ff * ne)?;
        let up_b = vec_f32(vk, set, &t("ffn_up_exps.bias"), ff * ne)?;
        let down_b = vec_f32(vk, set, &t("ffn_down_exps.bias"), e * ne)?;
        let gate_ty = set
            .tensor_info(&t("ffn_gate_exps.weight"))
            .ok_or_else(|| err(format!("missing tensor {}", t("ffn_gate_exps.weight"))))?
            .ty;
        let (experts, mx) = if gate_ty == GgmlType::Mxfp4 {
            let stack = MxStack {
                gate: load_mx(vk, set, &t("ffn_gate_exps.weight"), e, ff, ne)?,
                up: load_mx(vk, set, &t("ffn_up_exps.weight"), e, ff, ne)?,
                down: load_mx(vk, set, &t("ffn_down_exps.weight"), ff, e, ne)?,
            };
            (Vec::new(), Some(stack))
        } else {
            let mut experts = Vec::with_capacity(ne);
            for ex in 0..ne {
                experts.push(ExpertW {
                    gate: load_mat_ex(
                        vk,
                        set,
                        &t("ffn_gate_exps.weight"),
                        e,
                        ff,
                        Some((ex, ne)),
                        GptRole::Matrix,
                    )?,
                    up: load_mat_ex(
                        vk,
                        set,
                        &t("ffn_up_exps.weight"),
                        e,
                        ff,
                        Some((ex, ne)),
                        GptRole::Matrix,
                    )?,
                    down: load_mat_ex(
                        vk,
                        set,
                        &t("ffn_down_exps.weight"),
                        ff,
                        e,
                        Some((ex, ne)),
                        GptRole::Matrix,
                    )?,
                });
            }
            (experts, None)
        };
        let max_cols = e.max(qdim).max(kvdim).max(ff);
        let scratch = ActScratch::new(vk, max_cols, PAD_ROWS.max(CHUNKG * hp.n_expert_used))?;
        let cs = ChunkGptScratch::new(vk, max_ctx, e, qdim, kvdim, ff, ne, hp.n_expert_used)?;
        let window = if hp.swa[il] { hp.n_swa } else { 0 };
        Ok(Self {
            attn_norm,
            post_norm,
            q,
            k,
            v,
            o,
            bq,
            bk,
            bv,
            bo,
            sinks,
            router,
            router_b,
            experts,
            mx,
            n_ff_exp: ff,
            gate_b,
            up_b,
            down_b,
            window,
            scratch,
            cs,
            e,
            n_expert: ne,
            n_expert_used: hp.n_expert_used,
            eps: hp.eps,
            n_head: nh,
            n_head_kv: nkv,
            head_dim: hd,
            max_ctx,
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

    fn record_attn(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
        cs_buf: &Buffer,
    ) -> Result<(), VkError> {
        let cs = &self.cs;
        let (e, nh, nkv, hd) = (self.e, self.n_head, self.n_head_kv, self.head_dim);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        let tu = t as u32;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &cs.x,
            &self.attn_norm,
            &cs.norm,
            e,
            t,
            self.eps,
        )?;
        self.mv(dev, rec, &self.q, &cs.norm, &cs.qraw, t)?;
        self.mv(dev, rec, &self.k, &cs.norm, &cs.kraw, t)?;
        self.mv(dev, rec, &self.v, &cs.norm, &cs.vraw, t)?;
        if let Some(b) = &self.bq {
            add_bias_rows(dev, rec, &cs.qraw, b, t, qdim)?;
        }
        if let Some(b) = &self.bk {
            add_bias_rows(dev, rec, &cs.kraw, b, t, kvdim)?;
        }
        if let Some(b) = &self.bv {
            add_bias_rows(dev, rec, &cs.vraw, b, t, kvdim)?;
        }
        let rope = dev
            .pipes
            .rope
            .as_ref()
            .ok_or_else(|| err("rope_neox pipeline missing"))?;
        d(
            dev.vk,
            rec,
            rope,
            &[Bind::all(&cs.qraw), Bind::all(cs_buf), Bind::all(&cs.qrot)],
            &pc(&[nh as u32, hd as u32, hd as u32, qdim as u32, 0, tu]),
            [(t * qdim).div_ceil(64).max(1) as u32, 1, 1],
        )?;
        d(
            dev.vk,
            rec,
            rope,
            &[Bind::all(&cs.kraw), Bind::all(cs_buf), Bind::all(&cs.kc)],
            &pc(&[
                nkv as u32,
                hd as u32,
                hd as u32,
                kvdim as u32,
                self.pos as u32,
                tu,
            ]),
            [(t * kvdim).div_ceil(64).max(1) as u32, 1, 1],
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
            &[Bind::all(&cs.vraw), Bind::all(&cs.vc)],
            &pc(&[(t * kvdim) as u32, kvdim as u32, self.pos as u32]),
            [((t * kvdim) as u32).div_ceil(256).max(1), 1, 1],
        )?;
        let gqa = nh / nkv.max(1);
        let fast_attn = hd <= 64 && nh % nkv.max(1) == 0 && gqa <= 8;
        let split_attn = hd <= 64 && tu == 1;
        let attn = if split_attn {
            dev.pipes
                .gptoss_attention_split
                .as_ref()
                .or(dev.pipes.gptoss_attention_fast.as_ref())
        } else if fast_attn {
            dev.pipes
                .gptoss_attention_fast
                .as_ref()
                .or(dev.pipes.gptoss_attention.as_ref())
        } else {
            dev.pipes.gptoss_attention.as_ref()
        }
        .ok_or_else(|| err("gptoss attention pipeline missing"))?;
        let scale = 1.0f32 / (hd as f32).sqrt();
        d(
            dev.vk,
            rec,
            attn,
            &[
                Bind::all(&cs.qrot),
                Bind::all(&cs.kc),
                Bind::all(&cs.vc),
                Bind::all(&cs.att),
                Bind::all(&self.sinks),
            ],
            &pc(&[
                nh as u32,
                nkv as u32,
                hd as u32,
                self.pos as u32,
                scale.to_bits(),
                tu,
                self.window as u32,
            ]),
            [
                if split_attn {
                    nh as u32
                } else if fast_attn {
                    nkv as u32
                } else {
                    nh as u32
                },
                tu,
                1,
            ],
        )?;
        self.mv(dev, rec, &self.o, &cs.att, &cs.mixed, t)?;
        add_bias_rows(dev, rec, &cs.mixed, &self.bo, t, e)?;
        let n = t * e;
        d(
            dev.vk,
            rec,
            &dev.pipes.add,
            &[
                Bind::all(&cs.x),
                Bind::all(&cs.mixed),
                Bind::all(&cs.residual),
            ],
            &pc(&[n as u32]),
            [(n as u32).div_ceil(64).max(1), 1, 1],
        )?;
        rmsnorm(
            dev.vk,
            rec,
            &dev.pipes.rmsnorm,
            &cs.residual,
            &self.post_norm,
            &cs.norm2,
            e,
            t,
            self.eps,
        )
    }

    fn record_moe_prep(&self, dev: &Dev, rec: &mut Recorder, t: usize) -> Result<(), VkError> {
        let cs = &self.cs;
        let tu = t as u32;
        self.mv(dev, rec, &self.router, &cs.norm2, &cs.router_logits, t)?;
        add_bias_rows(
            dev,
            rec,
            &cs.router_logits,
            &self.router_b,
            t,
            self.n_expert,
        )?;
        let push = pc(&[
            self.n_expert as u32,
            self.n_expert_used as u32,
            1,
            if t == 1 { 0 } else { tu },
        ]);
        if t == 1 {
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
                    Bind::all(&cs.router_logits),
                    Bind::all(&cs.route_probs),
                    Bind::all(&cs.route_ids),
                    Bind::all(&cs.wts),
                ],
                &push,
                [1, 1, 1],
            )?;
        } else {
            let route = dev
                .pipes
                .route_t
                .as_ref()
                .ok_or_else(|| err("route_t pipeline missing"))?;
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
        Ok(())
    }

    fn record_moe_routed(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        ids_rows: &[Vec<usize>],
        io: &mut ChunkIo,
    ) -> Result<(), VkError> {
        let cs = &self.cs;
        let t = ids_rows.len();
        let (e, k, ff) = (self.e, self.n_expert_used, self.n_ff_exp);
        let mut groups: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (ti, ids) in ids_rows.iter().enumerate() {
            if ids.len() != k {
                return Err(err(format!(
                    "route returned {} experts for token {ti}, expected {k}",
                    ids.len()
                )));
            }
            for (slot, &id) in ids.iter().enumerate() {
                let n_experts = if self.mx.is_some() {
                    self.n_expert
                } else {
                    self.experts.len()
                };
                if id >= n_experts {
                    return Err(err(format!("expert {id} outside {n_experts} experts")));
                }
                if let Some(g) = groups.iter_mut().find(|(gid, _)| *gid == id) {
                    g.1.push((ti, slot));
                } else {
                    groups.push((id, vec![(ti, slot)]));
                }
            }
        }
        groups.sort_by_key(|(id, _)| *id);
        let total_uses: usize = groups.iter().map(|(_, uses)| uses.len()).sum();
        let mut idx = Vec::with_capacity(2 * total_uses * 4);
        for (_, uses) in &groups {
            for &(ti, _) in uses {
                idx.extend_from_slice(&(ti as u32).to_le_bytes());
            }
        }
        for (_, uses) in &groups {
            for &(ti, slot) in uses {
                idx.extend_from_slice(&((ti * k + slot) as u32).to_le_bytes());
            }
        }
        io.idx.write(0, &idx)?;
        let mut items_len = 0usize;
        if self.mx.is_some() {
            let mut items = Vec::with_capacity(total_uses * 8);
            for (id, uses) in &groups {
                for ti in 0..uses.len() {
                    items.extend_from_slice(&(*id as u32).to_le_bytes());
                    items.extend_from_slice(&(ti as u32).to_le_bytes());
                }
            }
            io.items.write(0, &items)?;
            items_len = items.len();
        }
        dev.vk.barrier(rec);
        let idx_len = idx.len() as u64;
        dev.vk.copy_range(
            rec,
            Bind::all(io.idx.buffer()),
            Bind::all(&cs.expert_idx),
            idx_len,
        );
        if items_len > 0 {
            dev.vk.copy_range(
                rec,
                Bind::all(io.items.buffer()),
                Bind::all(&cs.items),
                items_len as u64,
            );
        }
        dev.vk.barrier(rec);
        let rows = dev
            .pipes
            .rows
            .as_ref()
            .ok_or_else(|| err("rows gather_scatter pipeline missing"))?;
        let mut cursor = 0usize;
        for (id, uses) in &groups {
            let n_rows = uses.len();
            let n_vals = n_rows * e;
            d(
                dev.vk,
                rec,
                rows,
                &[
                    Bind::all(&cs.norm2),
                    Bind::range(&cs.expert_idx, (cursor * 4) as u64, (n_rows * 4) as u64),
                    Bind::all(&cs.expert_x),
                ],
                &pc(&[e as u32, n_rows as u32, 0, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
            if let Some(mx) = &self.mx {
                mx_mv(
                    dev,
                    rec,
                    &self.scratch,
                    &cs.items,
                    cursor,
                    &mx.gate,
                    n_rows,
                    &cs.expert_x,
                    &cs.g,
                )?;
            } else {
                let ex = &self.experts[*id];
                self.mv(dev, rec, &ex.gate, &cs.expert_x, &cs.g, n_rows)?;
            }
            add_bias_slice(dev, rec, &cs.g, &self.gate_b, *id * ff, n_rows, ff)?;
            if let Some(mx) = &self.mx {
                mx_mv(
                    dev,
                    rec,
                    &self.scratch,
                    &cs.items,
                    cursor,
                    &mx.up,
                    n_rows,
                    &cs.expert_x,
                    &cs.u,
                )?;
            } else {
                let ex = &self.experts[*id];
                self.mv(dev, rec, &ex.up, &cs.expert_x, &cs.u, n_rows)?;
            }
            add_bias_slice(dev, rec, &cs.u, &self.up_b, *id * ff, n_rows, ff)?;
            let swi = dev
                .pipes
                .swiglu_oai
                .as_ref()
                .ok_or_else(|| err("swiglu_oai pipeline missing"))?;
            let n_act = n_rows * ff;
            d(
                dev.vk,
                rec,
                swi,
                &[Bind::all(&cs.g), Bind::all(&cs.u), Bind::all(&cs.act)],
                &pc(&[n_act as u32, 0, 0, 0]),
                [(n_act as u32).div_ceil(64).max(1), 1, 1],
            )?;
            if let Some(mx) = &self.mx {
                mx_mv(
                    dev,
                    rec,
                    &self.scratch,
                    &cs.items,
                    cursor,
                    &mx.down,
                    n_rows,
                    &cs.act,
                    &cs.expert_out,
                )?;
            } else {
                let ex = &self.experts[*id];
                self.mv(dev, rec, &ex.down, &cs.act, &cs.expert_out, n_rows)?;
            }
            add_bias_slice(dev, rec, &cs.expert_out, &self.down_b, *id * e, n_rows, e)?;
            d(
                dev.vk,
                rec,
                rows,
                &[
                    Bind::all(&cs.expert_out),
                    Bind::range(
                        &cs.expert_idx,
                        ((total_uses + cursor) * 4) as u64,
                        (n_rows * 4) as u64,
                    ),
                    Bind::all(&cs.down_all),
                ],
                &pc(&[e as u32, n_rows as u32, 1, 0]),
                [(n_vals as u32).div_ceil(256).max(1), 1, 1],
            )?;
            cursor += n_rows;
        }
        let combine = dev
            .pipes
            .moe_combine_t
            .as_ref()
            .ok_or_else(|| err("moe_combine_t pipeline missing"))?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&cs.residual),
                Bind::all(&cs.down_all),
                Bind::all(&cs.wts),
                Bind::all(&cs.zero),
                Bind::all(&cs.zero),
                Bind::all(&cs.final_out),
            ],
            &pc(&[e as u32, k as u32, 0, 1, t as u32, 0, 0, 0]),
            [(e as u32).div_ceil(64).max(1), t as u32, 1],
        )
    }

    /// Records the device-routed MXFP4 MoE for a prompt chunk of `t` tokens: router and route_t already wrote
    /// token-major route ids/weights in `cs`; device grouping buckets all `(token, slot)` pairs by expert, then
    /// grouped row-batched expert dispatches reuse each expert weight block across up to eight pairs, fuse the bias,
    /// and `moe_combine_t` combines all tokens in one submission.
    fn record_moe_routed_mx_rows_dev(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        t: usize,
    ) -> Result<(), VkError> {
        let cs = &self.cs;
        let (e, k, ff) = (self.e, self.n_expert_used, self.n_ff_exp);
        let mx = self
            .mx
            .as_ref()
            .ok_or_else(|| err("MXFP4 chunk path without MXFP4 experts"))?;
        let nb_e = e / 32;
        let blocks = (t * nb_e) as u32;
        d(
            dev.vk,
            rec,
            &dev.pipes.quant_q8_0,
            &[
                Bind::all(&cs.norm2),
                Bind::all(&self.scratch.q),
                Bind::all(&self.scratch.d),
            ],
            &pc(&[blocks, 0, 0, 0]),
            [blocks, 1, 1],
        )?;
        let ne = self.n_expert;
        let np = t * k;
        let grouped =
            k.is_power_of_two() && mx.gate.nb <= 128 && mx.up.nb <= 128 && mx.down.nb <= 128;
        if grouped {
            let group = dev
                .pipes
                .moe_group
                .as_ref()
                .ok_or_else(|| err("moe_group pipeline missing"))?;
            let group_binds = [
                Bind::all(&cs.grp_counts),
                Bind::all(&cs.grp_starts),
                Bind::all(&cs.grp_cursor),
                Bind::all(&cs.grp_perm),
                Bind::all(&cs.route_ids),
            ];
            d(
                dev.vk,
                rec,
                group,
                &group_binds,
                &pc(&[0, np as u32, ne as u32, 0]),
                [(ne as u32).div_ceil(64).max(1), 1, 1],
            )?;
            d(
                dev.vk,
                rec,
                group,
                &group_binds,
                &pc(&[1, np as u32, ne as u32, 0]),
                [(np as u32).div_ceil(64).max(1), 1, 1],
            )?;
            d(
                dev.vk,
                rec,
                group,
                &group_binds,
                &pc(&[2, np as u32, ne as u32, 0]),
                [1, 1, 1],
            )?;
            d(
                dev.vk,
                rec,
                group,
                &group_binds,
                &pc(&[3, np as u32, ne as u32, 0]),
                [(np as u32).div_ceil(64).max(1), 1, 1],
            )?;
        }
        if grouped {
            mx_mv_grouped_rows(
                dev,
                rec,
                &self.scratch,
                &cs.grp_starts,
                &cs.grp_perm,
                &mx.gate,
                k,
                0,
                &self.gate_b,
                &cs.g,
                ne,
            )?;
        } else {
            mx_mv_rows_ids(
                dev,
                rec,
                &self.scratch,
                &cs.route_ids,
                &mx.gate,
                k,
                0,
                &self.gate_b,
                &cs.g,
                t,
            )?;
        }
        if grouped {
            mx_mv_grouped_rows(
                dev,
                rec,
                &self.scratch,
                &cs.grp_starts,
                &cs.grp_perm,
                &mx.up,
                k,
                0,
                &self.up_b,
                &cs.u,
                ne,
            )?;
        } else {
            mx_mv_rows_ids(
                dev,
                rec,
                &self.scratch,
                &cs.route_ids,
                &mx.up,
                k,
                0,
                &self.up_b,
                &cs.u,
                t,
            )?;
        }
        let swi = dev
            .pipes
            .swiglu_oai
            .as_ref()
            .ok_or_else(|| err("swiglu_oai pipeline missing"))?;
        let n_act = t * k * ff;
        d(
            dev.vk,
            rec,
            swi,
            &[Bind::all(&cs.g), Bind::all(&cs.u), Bind::all(&cs.act)],
            &pc(&[n_act as u32, 0, 0, 0]),
            [(n_act as u32).div_ceil(64).max(1), 1, 1],
        )?;
        let nb_act = (t * k * (ff / 32)) as u32;
        d(
            dev.vk,
            rec,
            &dev.pipes.quant_q8_0,
            &[
                Bind::all(&cs.act),
                Bind::all(&self.scratch.q),
                Bind::all(&self.scratch.d),
            ],
            &pc(&[nb_act, 0, 0, 0]),
            [nb_act, 1, 1],
        )?;
        if grouped {
            mx_mv_grouped_rows(
                dev,
                rec,
                &self.scratch,
                &cs.grp_starts,
                &cs.grp_perm,
                &mx.down,
                k,
                1,
                &self.down_b,
                &cs.down_all,
                ne,
            )?;
        } else {
            mx_mv_rows_ids(
                dev,
                rec,
                &self.scratch,
                &cs.route_ids,
                &mx.down,
                k,
                1,
                &self.down_b,
                &cs.down_all,
                t,
            )?;
        }
        let combine = dev
            .pipes
            .moe_combine_t
            .as_ref()
            .ok_or_else(|| err("moe_combine_t pipeline missing"))?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&cs.residual),
                Bind::all(&cs.down_all),
                Bind::all(&cs.wts),
                Bind::all(&cs.zero),
                Bind::all(&cs.zero),
                Bind::all(&cs.final_out),
            ],
            &pc(&[e as u32, k as u32, 0, 1, t as u32, 0, 0, 0]),
            [(e as u32).div_ceil(64).max(1), t as u32, 1],
        )
    }

    fn record_moe_routed_mx_dev(&self, dev: &Dev, rec: &mut Recorder) -> Result<(), VkError> {
        let cs = &self.cs;
        let (e, k, ff) = (self.e, self.n_expert_used, self.n_ff_exp);
        let mx = self
            .mx
            .as_ref()
            .ok_or_else(|| err("fast MXFP4 decode path without MXFP4 experts"))?;
        let nb_e = e / 32;
        d(
            dev.vk,
            rec,
            &dev.pipes.quant_q8_0,
            &[
                Bind::all(&cs.norm2),
                Bind::all(&self.scratch.q),
                Bind::all(&self.scratch.d),
            ],
            &pc(&[nb_e as u32, 0, 0, 0]),
            [nb_e as u32, 1, 1],
        )?;
        mx_mv_ids(
            dev,
            rec,
            &self.scratch,
            &cs.route_ids,
            &mx.gate,
            k,
            0,
            0,
            &cs.g,
        )?;
        bias_ids(dev, rec, &cs.g, &self.gate_b, &cs.route_ids, ff, k)?;
        mx_mv_ids(
            dev,
            rec,
            &self.scratch,
            &cs.route_ids,
            &mx.up,
            k,
            0,
            0,
            &cs.u,
        )?;
        bias_ids(dev, rec, &cs.u, &self.up_b, &cs.route_ids, ff, k)?;
        let swi = dev
            .pipes
            .swiglu_oai
            .as_ref()
            .ok_or_else(|| err("swiglu_oai pipeline missing"))?;
        let n_act = k * ff;
        d(
            dev.vk,
            rec,
            swi,
            &[Bind::all(&cs.g), Bind::all(&cs.u), Bind::all(&cs.act)],
            &pc(&[n_act as u32, 0, 0, 0]),
            [(n_act as u32).div_ceil(64).max(1), 1, 1],
        )?;
        let nb_act = k * (ff / 32);
        d(
            dev.vk,
            rec,
            &dev.pipes.quant_q8_0,
            &[
                Bind::all(&cs.act),
                Bind::all(&self.scratch.q),
                Bind::all(&self.scratch.d),
            ],
            &pc(&[nb_act as u32, 0, 0, 0]),
            [nb_act as u32, 1, 1],
        )?;
        mx_mv_ids(
            dev,
            rec,
            &self.scratch,
            &cs.route_ids,
            &mx.down,
            k,
            0,
            1,
            &cs.down_all,
        )?;
        bias_ids(dev, rec, &cs.down_all, &self.down_b, &cs.route_ids, e, k)?;
        let combine = dev
            .pipes
            .moe_combine_t
            .as_ref()
            .ok_or_else(|| err("moe_combine_t pipeline missing"))?;
        d(
            dev.vk,
            rec,
            combine,
            &[
                Bind::all(&cs.residual),
                Bind::all(&cs.down_all),
                Bind::all(&cs.wts),
                Bind::all(&cs.zero),
                Bind::all(&cs.zero),
                Bind::all(&cs.final_out),
            ],
            &pc(&[e as u32, k as u32, 0, 1, 1, 0, 0, 0]),
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )
    }

    /// One decode token through this layer on the device without a host round trip: attention, router, then the
    /// MXFP4 experts reading the device route ids directly (the input must already be in `cs.x`).
    pub(crate) fn forward_token_dev(
        &self,
        dev: &Dev,
        rec: &mut Recorder,
        cs_buf: &Buffer,
    ) -> Result<(), VkError> {
        self.record_attn(dev, rec, 1, cs_buf)?;
        self.record_moe_prep(dev, rec, 1)?;
        self.record_moe_routed_mx_dev(dev, rec)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "layer, device, chunk rows, input source and shared prefill buffers are all in scope"
    )]
    pub(crate) fn forward_chunk(
        &mut self,
        dev: &Dev,
        t: usize,
        first: bool,
        io: &mut ChunkIo,
        hidden: &Buffer,
        cs_dev: &Buffer,
        read_hidden: bool,
    ) -> Result<(), VkError> {
        if t == 0 || t > CHUNKG {
            return Err(err(format!("a chunk holds 1..={CHUNKG} tokens, not {t}")));
        }
        if self.pos + t > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {} cells",
                self.pos, t, self.max_ctx
            )));
        }
        let e = self.e;
        let k = self.n_expert_used;
        let mut rec = dev.vk.record()?;
        let res = (|| -> Result<(), VkError> {
            dev.vk.barrier(&mut rec);
            if first {
                dev.vk.copy_range(
                    &mut rec,
                    Bind::all(io.cs.buffer()),
                    Bind::all(cs_dev),
                    (4 * t * self.head_dim) as u64,
                );
                dev.vk.barrier(&mut rec);
                dev.vk.copy_range(
                    &mut rec,
                    Bind::all(io.x.buffer()),
                    Bind::all(&self.cs.x),
                    (4 * t * e) as u64,
                );
            } else {
                dev.vk.copy_range(
                    &mut rec,
                    Bind::all(hidden),
                    Bind::all(&self.cs.x),
                    (4 * t * e) as u64,
                );
            }
            dev.vk.barrier(&mut rec);
            self.record_attn(dev, &mut rec, t, cs_dev)?;
            self.record_moe_prep(dev, &mut rec, t)?;
            dev.vk.barrier(&mut rec);
            dev.vk.copy_range(
                &mut rec,
                Bind::all(&self.cs.route_ids),
                Bind::all(io.ids.buffer()),
                (4 * t * k) as u64,
            );
            Ok(())
        })();
        let submit = res
            .and_then(|()| dev.vk.finish(&rec))
            .and_then(|()| dev.vk.submit(&rec));
        dev.vk.free_recorder(rec);
        submit?;
        let raw = io.ids.read(0, 4 * t * k)?;
        let vals: Vec<usize> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c) as usize)
            .collect();
        let ids_rows: Vec<Vec<usize>> = vals.chunks(k).map(<[usize]>::to_vec).collect();
        let mut rec = dev.vk.record()?;
        let res = (|| -> Result<(), VkError> {
            self.record_moe_routed(dev, &mut rec, &ids_rows, io)?;
            dev.vk.barrier(&mut rec);
            dev.vk.copy_range(
                &mut rec,
                Bind::all(&self.cs.final_out),
                Bind::all(hidden),
                (4 * t * e) as u64,
            );
            if read_hidden {
                let n = (4 * e) as u64;
                dev.vk.copy_range(
                    &mut rec,
                    Bind::range(&self.cs.final_out, ((t - 1) * e * 4) as u64, n),
                    Bind::range(io.out.buffer(), 0, n),
                    n,
                );
            }
            Ok(())
        })();
        let submit = res
            .and_then(|()| dev.vk.finish(&rec))
            .and_then(|()| dev.vk.submit(&rec));
        dev.vk.free_recorder(rec);
        submit?;
        self.pos += t;
        Ok(())
    }
}

/// Persistent host-mapped buffers for the chunked prefill path: the chunk input and RoPE table the CPU writes, the
/// route ids the device writes for the host grouping, the gathered-expert index/item tables the CPU builds, and the
/// last hidden row readback.
struct ChunkIo {
    x: HostBuffer,
    cs: HostBuffer,
    ids: HostBuffer,
    idx: HostBuffer,
    items: HostBuffer,
    out: HostBuffer,
}

impl ChunkIo {
    fn new(vk: &Vulkan, e: usize, hd: usize, k: usize) -> Result<Self, VkError> {
        let uses = CHUNKG * k.max(1);
        Ok(Self {
            x: vk.host_buffer_mapped((4 * CHUNKG * e) as u64)?,
            cs: vk.host_buffer_mapped((4 * CHUNKG * hd.max(1)) as u64)?,
            ids: vk.host_readback_mapped((4 * uses) as u64)?,
            idx: vk.host_buffer_mapped((8 * uses) as u64)?,
            items: vk.host_buffer_mapped((8 * uses) as u64)?,
            out: vk.host_readback_mapped((4 * e.max(1)) as u64)?,
        })
    }
}

/// A `gpt-oss` model on one native Vulkan device (queue item 9).
pub struct GptOssVk<'a> {
    model: GptOss<'a>,
    id: String,
    layers: Vec<GptOssLayer<'a>>,
    pipes: Pipes,
    output_norm: Buffer,
    output: Mat,
    head_x: Buffer,
    head_normed: Buffer,
    head_scratch: ActScratch,
    logits: Buffer,
    /// Host-mapped embedding upload, RoPE table and logits readback for the one-submission MXFP4 decode path.
    embed_host: HostBuffer,
    cs_host: HostBuffer,
    fast_cs: Buffer,
    logits_host: HostBuffer,
    chunk_io: ChunkIo,
    chunk_hidden: Buffer,
    chunk_cs_dev: Buffer,
    max_ctx: usize,
    pos: usize,
    /// Declared last: every buffer and pipeline above frees itself on drop and needs the device alive.
    vk: Vulkan,
}

impl<'a> GptOssVk<'a> {
    /// Loads a `gpt-oss` file for at most `max_ctx` tokens.
    ///
    /// # Errors
    /// [`VkError`] for an unsupported model/kind/rope scaling, a shader or device allocation failure.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        if max_ctx == 0 {
            return Err(err("context must be at least one cell"));
        }
        let model = GptOss::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8 {
            return Err(err(format!(
                "the route_fast kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        if hp.expert_weights_scale != 0.0 && hp.expert_weights_scale != 1.0 {
            return Err(err(format!(
                "expert_weights_scale {} is not implemented for gpt-oss on Vulkan (only none: 0 or 1)",
                hp.expert_weights_scale
            )));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let pipes = Pipes::load(&vk, false, true, true, e)?;
        let output_norm = vec_f32(&vk, set, "output_norm.weight", e)?;
        let output = load_mat(&vk, set, "output.weight", e, hp.n_vocab, GptRole::Matrix)?;
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(GptOssLayer::load(&vk, set, &hp, il, max_ctx)?);
        }
        let head_x = zero(&vk, 4 * e as u64)?;
        let head_normed = zero(&vk, 4 * e as u64)?;
        let head_scratch = ActScratch::new(&vk, e, 1)?;
        let logits = zero(&vk, 4 * hp.n_vocab as u64)?;
        let embed_host = vk.host_buffer_mapped(4 * e as u64)?;
        let cs_host = vk.host_buffer_mapped(4 * hp.head_dim.max(1) as u64)?;
        let fast_cs = zero(&vk, 4 * hp.head_dim.max(1) as u64)?;
        let logits_host = vk.host_buffer_mapped(4 * hp.n_vocab as u64)?;
        let chunk_io = ChunkIo::new(&vk, e, hp.head_dim, hp.n_expert_used)?;
        let chunk_hidden = zero(&vk, (4 * CHUNKG * e) as u64)?;
        let chunk_cs_dev = zero(&vk, (4 * CHUNKG * hp.head_dim) as u64)?;
        let id = set.model_id().to_string();
        Ok(Self {
            model,
            id,
            layers,
            pipes,
            output_norm,
            output,
            head_x,
            head_normed,
            head_scratch,
            logits,
            embed_host,
            cs_host,
            fast_cs,
            logits_host,
            chunk_io,
            chunk_hidden,
            chunk_cs_dev,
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

    /// Routed experts per layer.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Tokens one batched prefill piece takes.
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        CHUNKG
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
        if tokens.is_empty() {
            return Err(err("no tokens"));
        }
        let n_vocab = self.model.hp.n_vocab;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
            return Err(err(format!(
                "token {t} outside the vocabulary of {n_vocab}"
            )));
        }
        if self.pos + tokens.len() > self.max_ctx {
            return Err(err(format!(
                "{} + {} tokens leave the context of {} cells",
                self.pos,
                tokens.len(),
                self.max_ctx
            )));
        }
        Ok(())
    }

    fn run_layers(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        let e = self.model.hp.n_embd;
        let hd = self.model.hp.head_dim;
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        let rope_scaling = self.model.rope_scaling();
        let table: Vec<f32> = rope_pair_cos_sin(hd, self.pos as u32, &rope_scaling, None)
            .iter()
            .flat_map(|&(c, s)| [c, s])
            .collect();
        self.chunk_io.x.write(0, &f32s(&x))?;
        self.chunk_io.cs.write(0, &f32s(&table))?;
        let n_layer = self.layers.len();
        {
            let Self {
                layers,
                pipes,
                vk,
                chunk_io,
                chunk_hidden,
                chunk_cs_dev,
                ..
            } = self;
            let dev = Dev { vk, pipes };
            for (il, layer) in layers.iter_mut().enumerate() {
                layer.forward_chunk(
                    &dev,
                    1,
                    il == 0,
                    chunk_io,
                    chunk_hidden,
                    chunk_cs_dev,
                    il + 1 == n_layer,
                )?;
            }
        }
        self.pos += 1;
        self.chunk_io.out.read_f32(e)
    }

    fn head(&self, dev: &Dev, x: &[f32]) -> Result<Vec<f32>, VkError> {
        let hp = &self.model.hp;
        dev.vk.upload(&self.head_x, &f32s(x))?;
        let mut rec = dev.vk.record()?;
        let res = rmsnorm(
            dev.vk,
            &mut rec,
            &dev.pipes.rmsnorm,
            &self.head_x,
            &self.output_norm,
            &self.head_normed,
            hp.n_embd,
            1,
            hp.eps,
        )
        .and_then(|()| {
            matvec_rows(
                dev,
                &self.head_scratch,
                &mut rec,
                &self.output,
                Bind::all(&self.head_normed),
                Bind::all(&self.logits),
                1,
            )
        })
        .and_then(|()| dev.vk.finish(&rec))
        .and_then(|()| dev.vk.submit(&rec));
        dev.vk.free_recorder(rec);
        res?;
        let raw = dev.vk.download(&self.logits, 4 * hp.n_vocab as u64)?;
        Ok(bytes_f32(&raw))
    }

    /// Fast decode path for an all-MXFP4 model: the whole token (every layer and the head) is recorded in one command
    /// buffer; route ids and expert ids never leave the device, and the hidden vector is copied device-to-device between
    /// layers, so only the embedding upload and the logits readback cross the bus.
    fn step_fast_mx(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        let hp = self.model.hp.clone();
        let e = hp.n_embd;
        let vocab = hp.n_vocab;
        let x = self
            .model
            .embed(token)
            .map_err(|e| err(format!("embed: {e}")))?;
        self.embed_host.write(0, &f32s(&x))?;
        let rope_scaling = self.model.rope_scaling();
        let table: Vec<f32> = rope_pair_cos_sin(hp.head_dim, self.pos as u32, &rope_scaling, None)
            .iter()
            .flat_map(|&(c, s)| [c, s])
            .collect();
        self.cs_host.write(0, &f32s(&table))?;
        let logits = {
            let dev = Dev {
                vk: &self.vk,
                pipes: &self.pipes,
            };
            let mut rec = self.vk.record()?;
            let res = (|| -> Result<(), VkError> {
                let first = self
                    .layers
                    .first()
                    .ok_or_else(|| err("gpt-oss model without layers"))?;
                dev.vk.barrier(&mut rec);
                dev.vk.copy_range(
                    &mut rec,
                    Bind::all(self.embed_host.buffer()),
                    Bind::all(&first.cs.x),
                    (4 * e) as u64,
                );
                dev.vk.copy_range(
                    &mut rec,
                    Bind::all(self.cs_host.buffer()),
                    Bind::all(&self.fast_cs),
                    (4 * hp.head_dim) as u64,
                );
                dev.vk.barrier(&mut rec);
                for (i, layer) in self.layers.iter().enumerate() {
                    if i > 0 {
                        let prev = &self.layers[i - 1];
                        dev.vk.copy_range(
                            &mut rec,
                            Bind::all(&prev.cs.final_out),
                            Bind::all(&layer.cs.x),
                            (4 * e) as u64,
                        );
                        dev.vk.barrier(&mut rec);
                    }
                    layer.forward_token_dev(&dev, &mut rec, &self.fast_cs)?;
                }
                let last = self
                    .layers
                    .last()
                    .ok_or_else(|| err("gpt-oss model without layers"))?;
                dev.vk.copy_range(
                    &mut rec,
                    Bind::all(&last.cs.final_out),
                    Bind::all(&self.head_x),
                    (4 * e) as u64,
                );
                dev.vk.barrier(&mut rec);
                rmsnorm(
                    dev.vk,
                    &mut rec,
                    &dev.pipes.rmsnorm,
                    &self.head_x,
                    &self.output_norm,
                    &self.head_normed,
                    e,
                    1,
                    hp.eps,
                )?;
                matvec_rows(
                    &dev,
                    &self.head_scratch,
                    &mut rec,
                    &self.output,
                    Bind::all(&self.head_normed),
                    Bind::all(&self.logits),
                    1,
                )?;
                dev.vk.barrier(&mut rec);
                dev.vk.copy_range(
                    &mut rec,
                    Bind::all(&self.logits),
                    Bind::all(self.logits_host.buffer()),
                    (4 * vocab) as u64,
                );
                dev.vk.finish(&rec)
            })();
            if let Err(err) = res {
                self.vk.free_recorder(rec);
                return Err(err);
            }
            let sub = self.vk.submit(&rec);
            self.vk.free_recorder(rec);
            sub?;
            self.logits_host.read_f32(vocab)?
        };
        self.pos += 1;
        for layer in &mut self.layers {
            layer.pos += 1;
        }
        Ok(logits)
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    ///
    /// # Errors
    /// [`VkError`] for an out-of-vocabulary token, a full context, or a device failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        if self.layers.iter().all(|l| l.mx.is_some()) {
            return self.step_fast_mx(token);
        }
        let x = self.run_layers(token)?;
        let dev = Dev {
            vk: &self.vk,
            pipes: &self.pipes,
        };
        self.head(&dev, &x)
    }

    /// Device-routed MXFP4 prefill of one chunk (at most `CHUNKG` tokens) in a single command buffer for all layers:
    /// the router's `route_t` ids/weights stay on the device, each layer runs the row-batched MXFP4 experts and
    /// `moe_combine_t`, and the hidden row moves between layers through `chunk_hidden`. Only the last chunk copies the
    /// last hidden row to the mapped readback buffer for the head.
    fn prefill_chunk_mx(
        &mut self,
        part: &[u32],
        is_last: bool,
    ) -> Result<Option<Vec<f32>>, VkError> {
        let e = self.model.hp.n_embd;
        let hd = self.model.hp.head_dim;
        let rope_scaling = self.model.rope_scaling();
        let t = part.len();
        let mut x = Vec::with_capacity(t * e);
        for &token in part {
            let row = self
                .model
                .embed(token)
                .map_err(|e| err(format!("embed: {e}")))?;
            x.extend_from_slice(&row);
        }
        self.chunk_io.x.write(0, &f32s(&x))?;
        let mut table = Vec::with_capacity(t * hd);
        for i in 0..t {
            for (c, s) in rope_pair_cos_sin(hd, (self.pos + i) as u32, &rope_scaling, None) {
                table.extend_from_slice(&[c, s]);
            }
        }
        self.chunk_io.cs.write(0, &f32s(&table))?;
        let n_layer = self.layers.len();
        let mut rec = self.vk.record()?;
        let res = (|| -> Result<(), VkError> {
            let dev = Dev {
                vk: &self.vk,
                pipes: &self.pipes,
            };
            self.vk.barrier(&mut rec);
            self.vk.copy_range(
                &mut rec,
                Bind::all(self.chunk_io.cs.buffer()),
                Bind::all(&self.chunk_cs_dev),
                (4 * t * hd) as u64,
            );
            self.vk.barrier(&mut rec);
            self.vk.copy_range(
                &mut rec,
                Bind::all(self.chunk_io.x.buffer()),
                Bind::all(&self.layers[0].cs.x),
                (4 * t * e) as u64,
            );
            self.vk.barrier(&mut rec);
            for il in 0..n_layer {
                let layer = &self.layers[il];
                if il > 0 {
                    self.vk.copy_range(
                        &mut rec,
                        Bind::all(&self.chunk_hidden),
                        Bind::all(&layer.cs.x),
                        (4 * t * e) as u64,
                    );
                    self.vk.barrier(&mut rec);
                }
                layer.record_attn(&dev, &mut rec, t, &self.chunk_cs_dev)?;
                layer.record_moe_prep(&dev, &mut rec, t)?;
                layer.record_moe_routed_mx_rows_dev(&dev, &mut rec, t)?;
                self.vk.barrier(&mut rec);
                self.vk.copy_range(
                    &mut rec,
                    Bind::all(&layer.cs.final_out),
                    Bind::all(&self.chunk_hidden),
                    (4 * t * e) as u64,
                );
                if is_last && il + 1 == n_layer {
                    let n = (4 * e) as u64;
                    self.vk.copy_range(
                        &mut rec,
                        Bind::range(&layer.cs.final_out, ((t - 1) * e * 4) as u64, n),
                        Bind::range(self.chunk_io.out.buffer(), 0, n),
                        n,
                    );
                }
                self.vk.barrier(&mut rec);
            }
            Ok(())
        })();
        let submit = res
            .and_then(|()| self.vk.finish(&rec))
            .and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        submit?;
        for layer in &mut self.layers {
            layer.pos += t;
        }
        self.pos += t;
        if is_last {
            Ok(Some(self.chunk_io.out.read_f32(e)?))
        } else {
            Ok(None)
        }
    }

    /// Feeds a prompt chunk and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        if !self.layers.is_empty() && self.layers.iter().all(|l| l.mx.is_some()) {
            let chunks = tokens.chunks(CHUNKG).count();
            let mut last_hidden: Option<Vec<f32>> = None;
            for (ci, part) in tokens.chunks(CHUNKG).enumerate() {
                if let Some(hidden) = self.prefill_chunk_mx(part, ci + 1 == chunks)? {
                    last_hidden = Some(hidden);
                }
            }
            let dev = Dev {
                vk: &self.vk,
                pipes: &self.pipes,
            };
            return self.head(&dev, &last_hidden.unwrap_or_default());
        }
        let e = self.model.hp.n_embd;
        let hd = self.model.hp.head_dim;
        let rope_scaling = self.model.rope_scaling();
        let n_layer = self.layers.len();
        let chunks = tokens.chunks(CHUNKG).count();
        for (ci, part) in tokens.chunks(CHUNKG).enumerate() {
            let t = part.len();
            let is_last = ci + 1 == chunks;
            let mut x = Vec::with_capacity(t * e);
            for &token in part {
                let row = self
                    .model
                    .embed(token)
                    .map_err(|e| err(format!("embed: {e}")))?;
                x.extend_from_slice(&row);
            }
            self.chunk_io.x.write(0, &f32s(&x))?;
            let mut table = Vec::with_capacity(t * hd);
            for i in 0..t {
                for (c, s) in rope_pair_cos_sin(hd, (self.pos + i) as u32, &rope_scaling, None) {
                    table.extend_from_slice(&[c, s]);
                }
            }
            self.chunk_io.cs.write(0, &f32s(&table))?;
            {
                let Self {
                    layers,
                    pipes,
                    vk,
                    chunk_io,
                    chunk_hidden,
                    chunk_cs_dev,
                    ..
                } = self;
                let dev = Dev { vk, pipes };
                for (il, layer) in layers.iter_mut().enumerate() {
                    let first = il == 0;
                    let read_hidden = is_last && il + 1 == n_layer;
                    layer.forward_chunk(
                        &dev,
                        t,
                        first,
                        chunk_io,
                        chunk_hidden,
                        chunk_cs_dev,
                        read_hidden,
                    )?;
                }
            }
            self.pos += t;
            if is_last {
                let last = self.chunk_io.out.read_f32(e)?;
                let dev = Dev {
                    vk: &self.vk,
                    pipes: &self.pipes,
                };
                return self.head(&dev, &last);
            }
        }
        Ok(Vec::new())
    }

    /// The sequence as the CPU engine's state: one f32 KV cache per layer.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let cells = self.pos * width;
        let mut parts: Vec<(&Buffer, u64)> = Vec::new();
        for layer in &self.layers {
            if cells > 0 {
                parts.push((&layer.cs.kc, (4 * cells) as u64));
                parts.push((&layer.cs.vc, (4 * cells) as u64));
            }
        }
        let mut got = self.vk.download_many(&parts)?.into_iter();
        let mut layers = Vec::with_capacity(self.layers.len());
        for _ in &self.layers {
            let (k, v) = if cells > 0 {
                (
                    bytes_f32(&got.next().unwrap_or_default()),
                    bytes_f32(&got.next().unwrap_or_default()),
                )
            } else {
                (Vec::new(), Vec::new())
            };
            layers.push(LayerState::Attn(KvCache {
                format: KvFormat::F32,
                k: KvStore::F32(k),
                v: KvStore::F32(v),
                index: Default::default(),
            }));
        }
        Ok(SeqState {
            pos: self.pos as u32,
            layers,
        })
    }

    /// Replaces the sequence with `st`; every layer must be an attention cache of `pos` whole f32 rows.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model or an upload failure.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        let hp = &self.model.hp;
        let width = hp.n_head_kv * hp.head_dim;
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
            let LayerState::Attn(c) = ls else {
                return Err(err(format!("layer {il} is not an attention cache")));
            };
            if c.index.dim != 0 || !c.index.raw.is_empty() || !c.index.pooled.is_empty() {
                return Err(err(format!(
                    "attention layer {il} carries indexer keys this model has no use for"
                )));
            }
            let n = pos * width;
            if c.k.as_f32().len() != n || c.v.as_f32().len() != n {
                return Err(err(format!(
                    "the KV of attention layer {il} does not hold {pos} cells of {width}"
                )));
            }
        }
        let vk = &self.vk;
        for (il, (layer, ls)) in self.layers.iter_mut().zip(&st.layers).enumerate() {
            let LayerState::Attn(c) = ls else {
                return Err(err(format!("layer {il} is not an attention cache")));
            };
            if pos == 0 {
                vk.fill_zero(&layer.cs.kc)?;
                vk.fill_zero(&layer.cs.vc)?;
            } else {
                let k = c.k.as_f32();
                let v = c.v.as_f32();
                vk.upload(&layer.cs.kc, &f32s(&k))?;
                vk.upload(&layer.cs.vc, &f32s(&v))?;
            }
            layer.pos = pos;
        }
        self.pos = pos;
        Ok(())
    }

    /// The session as a `gpt-oss` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_gptoss(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_gptoss(&self.model)
            .map_err(|e| err(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_testkit as testkit;

    fn set_of(bytes: &[u8]) -> GgufSet {
        GgufSet::from_bytes(bytes.to_vec()).unwrap()
    }

    fn model_bytes() -> Vec<u8> {
        testkit::tiny_gptoss_opts(11, &testkit::GptOssOpts::default())
    }

    fn cpu_logits(model: &GptOss<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max((f64::from(*x) - f64::from(*y)).abs() / f64::from(y.abs()).max(1.0))
        })
    }

    #[test]
    fn synthetic_gptoss_decode_f32_matches_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = GptOss::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42];
        let want = cpu_logits(&model, &tokens);
        let mut dev = GptOssVk::open(&set, 16).unwrap();
        let mut worst_rel = 0f64;
        for (&tok, w) in tokens.iter().zip(&want) {
            let got = dev.step(tok).unwrap();
            assert_eq!(got.len(), w.len());
            assert_eq!(argmax(&got), argmax(w), "greedy token after {tok}");
            worst_rel = worst_rel.max(worst(&got, w));
        }
        assert_eq!(dev.positions(), tokens.len());
        assert!(worst_rel < 2e-4, "gpt-oss decode worst {worst_rel:e}");
        dev.reset().unwrap();
        let again = dev.step(tokens[0]).unwrap();
        assert_eq!(argmax(&again), argmax(&want[0]));
        assert!(worst(&again, &want[0]) < 2e-4);
        eprintln!("gpt-oss F32 decode worst rel {worst_rel:e}");
    }

    #[test]
    fn synthetic_gptoss_mxfp4_matches_cpu() {
        for seed in [7u64, 11, 13, 42] {
            let bytes = testkit::tiny_gptoss_opts(
                seed,
                &testkit::GptOssOpts {
                    mxfp4: true,
                    ..testkit::GptOssOpts::default()
                },
            );
            let set = set_of(&bytes);
            let model = GptOss::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = GptOssVk::open(&set, 16).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(argmax(&got), argmax(w), "seed {seed} token {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert!(
                worst_rel < 2e-5,
                "gpt-oss MXFP4 seed {seed} decode worst {worst_rel:e}"
            );
            let mut st = model.new_state();
            let want_prefill = model.forward_batch(&mut st, &[7, 19, 3]).unwrap();
            dev.reset().unwrap();
            let got_prefill = dev.prefill(&[7, 19, 3]).unwrap();
            assert_eq!(argmax(&got_prefill), argmax(&want_prefill));
            assert!(worst(&got_prefill, &want_prefill) < 2e-4);
            if seed == 11 {
                eprintln!("gpt-oss MXFP4 decode worst rel {worst_rel:e}");
            }
        }
    }

    #[test]
    fn gptoss_engine_requires_an_untied_output() {
        let bytes = testkit::tiny_gptoss_opts(
            7,
            &testkit::GptOssOpts {
                omit: vec!["output.weight".into()],
                ..testkit::GptOssOpts::default()
            },
        );
        let set = set_of(&bytes);
        assert!(GptOss::load(&set).is_err());
        let e = GptOssVk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("output.weight") || e.contains("model:"), "{e}");
    }

    // covers S24-R013
    #[test]
    fn synthetic_gptoss_prefill_and_slots_match_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = GptOss::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = GptOssVk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let prefill_err = worst(&got, &want);
        assert!(prefill_err < 2e-4, "prefill error {prefill_err:e}");
        let slot_bytes = dev.slot_bytes(&tokens, &got).unwrap();
        let cpu_state = Slot::decode(&slot_bytes, &id)
            .unwrap()
            .into_gptoss(&model)
            .unwrap();
        assert_eq!(cpu_state.pos, tokens.len() as u32);
        let mut cpu_cont = cpu_state;
        let cpu_next = model.forward(&mut cpu_cont, 42).unwrap();
        let got_next = dev.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert_eq!(argmax(&got_next), argmax(&cpu_next));
        assert!(worst(&got_next, &want_next) < 2e-4);
        let mut b = GptOssVk::open(&set, 16).unwrap();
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
        let cpu_slot = Slot::encode_gptoss(&id, &tokens, &cpu_fresh, &cpu_logits);
        let mut c = GptOssVk::open(&set, 16).unwrap();
        let (ids, loaded) = c.load_slot(&cpu_slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, cpu_logits);
        let got_cpu = c.step(42).unwrap();
        assert_eq!(argmax(&got_cpu), argmax(&cpu_next));
        assert!(worst(&got_cpu, &cpu_next) < 2e-4);
    }

    // covers S24-R015
    #[test]
    fn synthetic_gptoss_mxfp4_multi_chunk_prefill_matches_cpu() {
        let bytes = testkit::tiny_gptoss_opts(
            11,
            &testkit::GptOssOpts {
                mxfp4: true,
                ..testkit::GptOssOpts::default()
            },
        );
        let set = set_of(&bytes);
        let model = GptOss::load(&set).unwrap();
        let tokens: Vec<u32> = (0..CHUNKG + 2).map(|i| ((i * 7 + 3) % 96) as u32).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = GptOssVk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "MXFP4 multi-chunk prefill error {err:e}");
        assert_eq!(dev.positions(), tokens.len());
    }

    // covers S24-R011
    #[test]
    fn synthetic_gptoss_multi_chunk_prefill_matches_cpu() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let model = GptOss::load(&set).unwrap();
        let tokens: Vec<u32> = (0..CHUNKG + 2).map(|i| ((i * 7 + 3) % 96) as u32).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = GptOssVk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "multi-chunk prefill error {err:e}");
        assert_eq!(dev.positions(), tokens.len());
    }

    #[test]
    fn gptoss_engine_refuses_bad_tokens_context_and_empty_prefill() {
        let bytes = model_bytes();
        let set = set_of(&bytes);
        let mut dev = GptOssVk::open(&set, 2).unwrap();
        assert!(
            dev.prefill(&[])
                .unwrap_err()
                .to_string()
                .contains("no tokens")
        );
        assert!(
            dev.step(9999)
                .unwrap_err()
                .to_string()
                .contains("vocabulary")
        );
        dev.step(7).unwrap();
        dev.step(19).unwrap();
        assert!(dev.step(3).unwrap_err().to_string().contains("context"));
        assert!(
            dev.prefill(&[3])
                .unwrap_err()
                .to_string()
                .contains("context")
        );
    }

    #[test]
    fn gptoss_engine_refuses_another_architecture() {
        let other = testkit::tiny_qwen2moe_opts(11, &testkit::Qwen2Opts::default());
        let set = set_of(&other);
        let e = GptOssVk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("model:"), "{e}");
    }
}
