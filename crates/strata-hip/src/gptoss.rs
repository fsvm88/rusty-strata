//! `gpt-oss` on the HIP device (spec S24, ADR 0025).
//!
//! The layers in `0..split` run their matrix products on the device: the attention projections and `wo`, the router and the routed
//! experts' gate, up and down matrices (MXFP4, through the exact kernels of [`Mat`]); with every layer on the device the output head
//! too. The stateful core of the attention (rotation, the cache, the sinks and the window), the routing, the experts' biases and
//! `swiglu_oai` (an `expf`, which must give the host libm's bits) and the weighted sum stay on the host and are the CPU engine's own code
//! ([`GptOss::attend_projected`], [`GptOss::route_logits`], [`GptOss::expert_activation`], [`GptOss::moe_combine`]), so those parts
//! are bit-identical by construction. The latent cache is the host [`SeqState`]; the CPU engine runs the remaining layers.

use strata_engine::gptoss::GptOss;
use strata_engine::model::SeqState;
use strata_gguf::GgufSet;

use crate::chunk::view;
use crate::dense_seq::{Kv, KvRef};
use crate::kvfmt::KvPlan;
use crate::mat::{Mat, f32_vec, model_error};
use crate::shared_impl::{rows_prefill_fn, whole_model_accessors};
use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

/// One device layer.
struct DLayer {
    attn_norm: Buffer,
    post_norm: Buffer,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    /// The output projection's bias (added on the device).
    bo: Buffer,
    router: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
    /// The down projections' biases, `n_expert * e` (added in the combine kernel).
    down_b: Buffer,
    /// The fast device routing and activation (ADR 0031): the router bias and the experts' gate and up biases.
    fast: Option<FastMoe>,
    /// The device attention (ADR 0032): the biases, the sink logits and the window.
    dattn: Option<DAttn>,
}

/// What the device attention of one layer reads besides the projections.
struct DAttn {
    bq: Option<Buffer>,
    bk: Option<Buffer>,
    bv: Option<Buffer>,
    sinks: Buffer,
    /// The sliding window in cells (0: the whole history).
    n_swa: usize,
}

/// The biases the device-side router and `swiglu_oai` read.
struct FastMoe {
    router_b: Buffer,
    gate_b: Buffer,
    up_b: Buffer,
}

/// The device head (only when every layer is on the device).
struct DHead {
    norm: Buffer,
    output: Mat,
}

struct Work {
    x: Buffer,
    cur: Buffer,
    /// The query, key and value projections, one after another (one readback).
    qkv: Buffer,
    att: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    logits_r: Buffer,
    /// The device router's softmax output (`n_expert`; fast mode).
    probs: Buffer,
    /// The rotated query and key of the device attention, and its scores (`n_head * context`).
    qrot: Buffer,
    krot: Buffer,
    scores: Buffer,
    /// The gate products of every slot (`used * nff`) then the up products (`used * nff`): one readback.
    gu: Buffer,
    /// The selected experts of the token (`used` i32) followed by their routing weights (`used` f32).
    ids: Buffer,
    /// The activations of every slot, `used * nff` (one upload) and their Q8_0 quantisation.
    act: Buffer,
    q8ad: Buffer,
    q8as: Buffer,
    /// The down products of every slot, `used * e` (one readback).
    dn: Buffer,
    out: Buffer,
    q8d: Buffer,
    q8s: Buffer,
}

/// Buffers of the chunked prefill: up to [`CHUNK`] token rows at once.
struct ChunkWork {
    x: Buffer,
    cur: Buffer,
    qr: Buffer,
    kr: Buffer,
    vr: Buffer,
    qrot: Buffer,
    krot: Buffer,
    scores: Buffer,
    att: Buffer,
    mixed: Buffer,
    logits: Buffer,
    ids: Buffer,
    /// Gate and up outputs, `[slot][token][nff]` each.
    g: Buffer,
    u: Buffer,
    act: Buffer,
    dn: Buffer,
    ffn: Buffer,
    q8d: Buffer,
    q8s: Buffer,
    q8ad: Buffer,
    q8as: Buffer,
    /// The grouped expert launch (ADR 0034): routing weights and softmax scratch, the pairs sorted by expert with the tile table, and the
    /// Q8_1 rows of the token and pair activations.
    wts: Buffer,
    probs: Buffer,
    perm: Buffer,
    gtiles: Buffer,
    n_gtiles: Buffer,
    q81x: Buffer,
    q81a: Buffer,
}

/// Tokens per chunk of the batched prefill (the matrices' batched kernels hold at most this many rows).
const CHUNK: usize = crate::mat::CHUNK_ROWS;

/// A non-owning view of `bytes` bytes at `at` bytes into `b`.
fn view_bytes(b: &Buffer, at: usize, bytes: usize) -> std::mem::ManuallyDrop<Buffer> {
    // the byte-view equivalent of `chunk::view`'s check: a mismatched range would read past the allocation
    debug_assert!(
        at.saturating_add(bytes) <= b.bytes(),
        "a view of {bytes} bytes at {at} past the {} bytes of the buffer",
        b.bytes()
    );
    Buffer::borrowed(
        (b.address() + at) as *mut std::os::raw::c_void,
        bytes,
        false,
    )
}

/// A `gpt-oss` model with its leading layers on the device.
pub struct HipGptOss<'a> {
    hip: Hip,
    cpu: GptOss<'a>,
    state: SeqState,
    layers: Vec<DLayer>,
    head: Option<DHead>,
    work: Work,
    chunk: ChunkWork,
    pos: usize,
    context: usize,
    /// The device KV caches of the device layers (ADR 0032); `None`: the attention runs on the host and the cache is `state`.
    dkv: Option<Vec<Kv>>,
    theta_scale: f32,
    /// The token rows of a prefill chunk: 256 with the grouped expert launch (ADR 0034), else [`CHUNK`].
    crows: usize,
}

/// The number of leading layers whose device weights fit `budget` bytes (a 64 MiB scratch allowance included, the head
/// counted when the whole stack fits). `n_layer` when everything fits. The KV cache and the attention scratch are
/// charged only when the device attention runs: with it off they live in the CPU state, and at 128k and above the
/// 16-row score block no longer fits the device.
///
/// # Errors
/// [`HipError::Unsupported`] when the first layer alone is over the budget, or [`HipError::Invalid`] for a zero context.
pub fn plan_split(
    set: &GgufSet,
    context: usize,
    budget: u64,
    kv: KvPlan,
    fast: bool,
) -> Result<usize, HipError> {
    let cpu = GptOss::load(set).map_err(model_error)?;
    if context == 0 {
        return Err(HipError::Invalid("a zero context".into()));
    }
    // the device attention keeps both KV sides and a score row per cached cell in every device layer, plus one shared
    // 16-row score block; with it off those live in the CPU state and the scratch is one float, so only the weights are
    // charged (the safe direction would be to charge them always, but that moves layers off the device for memory that
    // is never allocated)
    let attn = device_attn_enabled(&cpu, fast, kv.window, context);
    let per_layer = if attn {
        kv.layer_bytes(context, cpu.hp.n_head_kv, cpu.hp.head_dim)
            + (cpu.hp.n_head * context) as u64 * 4
    } else {
        0
    };
    let bytes = |name: &str| -> u64 {
        set.tensor_info(name).map_or(0, |i| {
            (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64
        })
    };
    let head = bytes("output.weight") + bytes("output_norm.weight");
    let mut used = (64u64 << 20)
        + if attn {
            16 * (cpu.hp.n_head * context) as u64 * 4
        } else {
            0
        };
    for il in 0..cpu.hp.n_layer {
        let mut layer = 0u64;
        for s in [
            "attn_norm.weight",
            "post_attention_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_output.bias",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            // the down biases are uploaded for the device-side expert sum (`k_moe_combine`)
            "ffn_down_exps.bias",
        ] {
            layer += bytes(&format!("blk.{il}.{s}"));
        }
        layer += per_layer;
        let last = il + 1 == cpu.hp.n_layer;
        if used + layer + if last { head } else { 0 } > budget {
            if il == 0 {
                return Err(HipError::Unsupported(format!(
                    "one gpt-oss layer needs {layer} bytes and the HIP budget is {budget}"
                )));
            }
            return Ok(il);
        }
        used += layer;
    }
    Ok(cpu.hp.n_layer)
}

/// Whether the device attention runs for `context` (ADR 0032): fast mode with the device routing (the expert weight
/// scale is unset or 1), an unwindowed cache, a head size dividing 256, and the 16-row score block under 256 MiB.
fn device_attn_enabled(cpu: &GptOss, fast: bool, window: Option<usize>, context: usize) -> bool {
    let hp = &cpu.hp;
    fast && (hp.expert_weights_scale == 0.0 || hp.expert_weights_scale == 1.0)
        && window.is_none()
        && hp.head_dim.is_multiple_of(4)
        && hp.head_dim <= 256
        && CHUNK * hp.n_head * context * 4 <= 256 << 20
}

impl<'a> HipGptOss<'a> {
    /// Loads the first `split` layers onto the device (the rest and the embedding stay with the CPU engine; the head moves to the
    /// device when `split` is every layer).
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a file the CPU engine refuses, a zero context or a split outside `1..=n_layer`.
    pub fn load_split(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        split: usize,
    ) -> Result<Self, HipError> {
        let mut cpu = GptOss::load(set).map_err(model_error)?;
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
        let (e, hd, nh, nkv, ne, nff) = (
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
            hp.n_expert,
            hp.n_ff_exp,
        );
        // fast mode: the router and `swiglu_oai` run on the device (ADR 0031); the routing weights' scale must be 1 (or unset)
        let device_moe =
            hip.fast_matvec() && (hp.expert_weights_scale == 0.0 || hp.expert_weights_scale == 1.0);
        // the device attention (ADR 0032): fast mode with the device routing, an f32 unwindowed cache, a head size dividing 256, and
        // prefill scores (16 rows x heads x context f32) under 256 MiB
        let device_attn = device_attn_enabled(&cpu, hip.fast_matvec(), hip.kv_window(), context);
        let mut layers = Vec::with_capacity(split);
        for il in 0..split {
            let t = |s: &str| format!("blk.{il}.{s}");
            layers.push(DLayer {
                attn_norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_norm.weight"), e)?)?,
                post_norm: f32_buffer_of(
                    &hip,
                    &f32_vec(set, &t("post_attention_norm.weight"), e)?,
                )?,
                q: Mat::load(&hip, set, &t("attn_q.weight"), e, nh * hd, 1)?,
                k: Mat::load(&hip, set, &t("attn_k.weight"), e, nkv * hd, 1)?,
                v: Mat::load(&hip, set, &t("attn_v.weight"), e, nkv * hd, 1)?,
                o: Mat::load(&hip, set, &t("attn_output.weight"), nh * hd, e, 1)?,
                bo: f32_buffer_of(&hip, &f32_vec(set, &t("attn_output.bias"), e)?)?,
                router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                gate: Mat::load_expert(&hip, set, &t("ffn_gate_exps.weight"), e, nff, ne)?,
                up: Mat::load_expert(&hip, set, &t("ffn_up_exps.weight"), e, nff, ne)?,
                down: Mat::load_expert(&hip, set, &t("ffn_down_exps.weight"), nff, e, ne)?,
                down_b: f32_buffer_of(&hip, cpu.down_bias(il))?,
                fast: if device_moe {
                    let (g, u) = cpu.gate_up_bias(il);
                    Some(FastMoe {
                        router_b: f32_buffer_of(&hip, cpu.router_bias(il))?,
                        gate_b: f32_buffer_of(&hip, g)?,
                        up_b: f32_buffer_of(&hip, u)?,
                    })
                } else {
                    None
                },
                dattn: if device_attn {
                    let ab = cpu.attn_bias_sinks(il);
                    let up = |b: Option<&[f32]>| b.map(|b| f32_buffer_of(&hip, b)).transpose();
                    Some(DAttn {
                        bq: up(ab.q)?,
                        bk: up(ab.k)?,
                        bv: up(ab.v)?,
                        sinks: f32_buffer_of(&hip, ab.sinks)?,
                        n_swa: if hp.swa[il] { hp.n_swa } else { 0 },
                    })
                } else {
                    None
                },
            });
        }
        let head = if split == hp.n_layer {
            Some(DHead {
                norm: f32_buffer_of(&hip, &f32_vec(set, "output_norm.weight", e)?)?,
                output: Mat::load(&hip, set, "output.weight", e, hp.n_vocab, 1)?,
            })
        } else {
            None
        };
        let used = hp.n_expert_used;
        let f = |n: usize| f32_buffer(&hip, n);
        let wide = e.max(nh * hd).max(nff);
        let work = Work {
            x: f(e)?,
            cur: f(e)?,
            qkv: f(nh * hd + 2 * nkv * hd)?,
            att: f(nh * hd)?,
            mixed: f(e)?,
            ffn: f(e)?,
            logits_r: f(ne)?,
            probs: f(ne)?,
            qrot: f(if device_attn { nh * hd } else { 1 })?,
            krot: f(if device_attn { nkv * hd } else { 1 })?,
            scores: f(if device_attn { nh * context } else { 1 })?,
            gu: f(used * 2 * nff)?,
            ids: hip.alloc(used * 8)?,
            act: f(used * nff)?,
            q8ad: hip.alloc((used * nff).div_ceil(32) * 2)?,
            q8as: hip.alloc(used * nff)?,
            dn: f(used * e)?,
            out: f(hp.n_vocab)?,
            q8d: hip.alloc(wide.div_ceil(32) * 2)?,
            q8s: hip.alloc(wide.div_ceil(32) * 32)?,
        };
        let (qd, kd) = (nh * hd, nkv * hd);
        let g = |n: usize| f32_buffer(&hip, n);
        let rows_wide = e.max(qd).max(nff);
        // ADR 0034: with the device routing and attention, a MoE prompt chunk of up to 256 rows runs the experts as grouped tiles
        let grouped = device_attn
            && hip.chunk_rows() > CHUNK
            && layers.iter().all(|l| {
                l.fast.is_some()
                    && l.dattn.is_some()
                    && [&l.gate, &l.up, &l.down].iter().all(|m| m.grouped_ok())
                    && [&l.q, &l.k, &l.v, &l.o, &l.router]
                        .iter()
                        .all(|m| m.fast_rows_ok())
            });
        let crows = if grouped { hip.chunk_rows() } else { CHUNK };
        let chunk = ChunkWork {
            x: g(crows * e)?,
            cur: g(crows * e)?,
            qr: g(crows * qd)?,
            kr: g(crows * kd)?,
            vr: g(crows * kd)?,
            att: g(crows * qd)?,
            qrot: g(if device_attn { crows * qd } else { 1 })?,
            krot: g(if device_attn { crows * kd } else { 1 })?,
            // the attention of a chunk runs in pieces of CHUNK rows, so its scores stay that size
            scores: g(if device_attn { CHUNK * nh * context } else { 1 })?,
            mixed: g(crows * e)?,
            logits: g(crows * ne)?,
            ids: hip.alloc(crows * used * 4)?,
            g: g(used * crows * nff)?,
            u: g(used * crows * nff)?,
            act: g(used * crows * nff)?,
            dn: g(used * crows * e)?,
            ffn: g(crows * e)?,
            q8d: hip.alloc((crows * rows_wide).div_ceil(32) * 2)?,
            q8s: hip.alloc(crows * rows_wide)?,
            q8ad: hip.alloc((used * crows * nff).div_ceil(32) * 2)?,
            q8as: hip.alloc(used * crows * nff)?,
            wts: hip.alloc(crows * used * 4)?,
            probs: g(crows * ne)?,
            perm: hip.alloc(crows * used * 4)?,
            gtiles: hip.alloc(Hip::group_tile_bytes(Hip::group_max_tiles(
                crows * used,
                ne,
            )))?,
            n_gtiles: hip.alloc(4)?,
            q81x: hip.alloc(Hip::q8_1_rows_bytes(e, crows))?,
            q81a: hip.alloc(Hip::q8_1_rows_bytes(nff, crows * used))?,
        };
        let state = cpu.new_state_with(hip.kv_format());
        let dkv = if device_attn {
            Some(
                (0..split)
                    .map(|_| Kv::new(&hip, context, nkv, hd))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };
        let theta_scale = (cpu.rope_scaling().freq_base as f32).powf(-2.0 / hd as f32);
        Ok(Self {
            hip,
            cpu,
            state,
            layers,
            head,
            work,
            chunk,
            pos: 0,
            context,
            dkv,
            theta_scale,
            crows,
        })
    }

    /// The token rows of one prefill chunk: 16, or 256 when fast mode runs the experts as grouped tiles (ADR 0034).
    #[must_use]
    pub fn chunk_capacity(&self) -> usize {
        self.crows
    }

    whole_model_accessors!(
        GptOss<'a>,
        "The CPU engine (the tail layers, the hyperparameters)."
    );

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        self.state = self.cpu.new_state_with(self.hip.kv_format());
        self.pos = 0;
    }

    /// `y = m * x` (or its expert `expert`) through the matrix's exact kernel; the Q8_0 activation is made here when needed.
    fn mv(
        hip: &Hip,
        w: &Work,
        m: &Mat,
        expert: Option<usize>,
        x: &Buffer,
        y: &Buffer,
    ) -> Result<(), HipError> {
        if m.wants_q8_0_matvec() {
            hip.quantize_q8_0(x, &w.q8d, &w.q8s, m.cols)?;
        }
        m.matvec(hip, expert, x, Some((&w.q8d, &w.q8s)), y)
    }

    /// `y = m * x` with the Q8_0 quantisation of `x` already in `work.q8d/q8s` when the kind wants one (the caller made it).
    fn mv_pre(
        hip: &Hip,
        w: &Work,
        m: &Mat,
        expert: Option<usize>,
        x: &Buffer,
        y: &Buffer,
    ) -> Result<(), HipError> {
        m.matvec(hip, expert, x, Some((&w.q8d, &w.q8s)), y)
    }

    /// One token through the device layers; the residual stream is left in `work.x`. Seven transfers a layer: the projections, the
    /// router logits, every expert's gate and up, and every expert's down come back in one readback each; the attention values, the
    /// experts' activations and the experts' sum go up in one upload each. Shared inputs are quantised once.
    fn device_layers_step(&mut self, pos: u32) -> Result<(), HipError> {
        let hp = &self.cpu.hp;
        let (e, hd, nh, nkv, nff, eps) = (
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
            hp.n_ff_exp,
            hp.eps,
        );
        let (qd, kd) = (nh * hd, nkv * hd);
        let hip = &self.hip;
        let w = &mut self.work;
        for (il, layer) in self.layers.iter().enumerate() {
            hip.rms_norm(&w.x, &layer.attn_norm, e, eps, &w.cur)?;
            if layer.q.wants_q8_0_matvec()
                || layer.k.wants_q8_0_matvec()
                || layer.v.wants_q8_0_matvec()
            {
                hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, e)?;
            }
            Self::mv_pre(hip, w, &layer.q, None, &w.cur, &view(&w.qkv, 0, qd))?;
            Self::mv_pre(hip, w, &layer.k, None, &w.cur, &view(&w.qkv, qd, kd))?;
            Self::mv_pre(hip, w, &layer.v, None, &w.cur, &view(&w.qkv, qd + kd, kd))?;
            if let (Some(da), Some(dkv)) = (&layer.dattn, &self.dkv) {
                // the device attention (ADR 0032): biases, rotation, cache append and the sink softmax with no readback
                let kv = &dkv[il];
                for (b, at, n) in [(&da.bq, 0, qd), (&da.bk, qd, kd), (&da.bv, qd + kd, kd)] {
                    if let Some(b) = b {
                        hip.add_inplace(&view(&w.qkv, at, n), b, n)?;
                    }
                }
                hip.rope(
                    &view(&w.qkv, 0, qd),
                    nh,
                    hd,
                    hd,
                    pos,
                    self.theta_scale,
                    false,
                    &w.qrot,
                )?;
                hip.rope(
                    &view(&w.qkv, qd, kd),
                    nkv,
                    hd,
                    hd,
                    pos,
                    self.theta_scale,
                    false,
                    &w.krot,
                )?;
                hip.kv_append_rows(
                    &w.krot,
                    &view(&w.qkv, qd + kd, kd),
                    &kv.k,
                    &kv.v,
                    nkv,
                    hd,
                    pos as usize,
                    1,
                )?;
                hip.attention_sink(
                    &w.qrot,
                    &kv.k,
                    &kv.v,
                    &da.sinks,
                    pos as usize + 1,
                    nh,
                    nkv,
                    hd,
                    &w.scores,
                    self.context,
                    &w.att,
                    1,
                    da.n_swa,
                    0.0,
                )?;
            } else {
                let qkv = hip.download_f32(&w.qkv, qd + 2 * kd)?;
                let att = self.cpu.attend_projected(
                    il,
                    &mut self.state,
                    pos,
                    qkv[..qd].to_vec(),
                    qkv[qd..qd + kd].to_vec(),
                    qkv[qd + kd..].to_vec(),
                );
                hip.upload_f32(&w.att, &att)?;
            }
            Self::mv(hip, w, &layer.o, None, &w.att, &w.mixed)?;
            hip.add_inplace(&w.mixed, &layer.bo, e)?;
            hip.add_inplace(&w.mixed, &w.x, e)?;
            hip.rms_norm(&w.mixed, &layer.post_norm, e, eps, &w.cur)?;
            Self::mv(hip, w, &layer.router, None, &w.cur, &w.logits_r)?;
            let used = hp.n_expert_used;
            if let Some(fm) = &layer.fast {
                // fast mode (ADR 0031): bias, top-k, softmax and the activation all on the device, no readback until the next layer's
                // attention. Softmax over the top-k logits equals the renormalised full softmax the device router computes.
                hip.add_inplace(&w.logits_r, &fm.router_b, hp.n_expert)?;
                hip.router_rows(
                    &w.logits_r,
                    hp.n_expert,
                    used,
                    true,
                    &w.probs,
                    &view(&w.ids, 0, used),
                    &view(&w.ids, used, used),
                    1,
                )?;
                if layer.gate.wants_q8_0_ids() || layer.up.wants_q8_0_ids() {
                    hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, e)?;
                }
                let q8 = Some((&w.q8d, &w.q8s));
                layer.gate.matvec_slots(
                    hip,
                    &w.ids,
                    &w.cur,
                    q8,
                    None,
                    &view(&w.gu, 0, used * nff),
                    used,
                )?;
                layer.up.matvec_slots(
                    hip,
                    &w.ids,
                    &w.cur,
                    q8,
                    None,
                    &view(&w.gu, used * nff, used * nff),
                    used,
                )?;
                hip.swiglu_oai_ids(&w.gu, &fm.gate_b, &fm.up_b, &w.ids, used, nff, &w.act)?;
            } else {
                let raw = hip.download_f32(&w.logits_r, hp.n_expert)?;
                let (sel, weights) = self.cpu.route_logits(il, &raw);
                let ids: Vec<u8> = sel
                    .iter()
                    .flat_map(|&ex| (ex as i32).to_le_bytes())
                    .chain(weights.iter().flat_map(|wt| wt.to_le_bytes()))
                    .collect();
                hip.upload(&w.ids, &ids)?;
                if layer.gate.wants_q8_0() || layer.up.wants_q8_0() {
                    hip.quantize_q8_0(&w.cur, &w.q8d, &w.q8s, e)?;
                }
                // every slot's gate in one launch and every slot's up in one (the single activation row is broadcast)
                let q8 = Some((&w.q8d, &w.q8s));
                layer.gate.matvec_slots(
                    hip,
                    &w.ids,
                    &w.cur,
                    q8,
                    None,
                    &view(&w.gu, 0, used * nff),
                    used,
                )?;
                layer.up.matvec_slots(
                    hip,
                    &w.ids,
                    &w.cur,
                    q8,
                    None,
                    &view(&w.gu, used * nff, used * nff),
                    used,
                )?;
                let gu = hip.download_f32(&w.gu, used * 2 * nff)?;
                let mut acts = Vec::with_capacity(used * nff);
                for (slot, &ex) in sel.iter().enumerate() {
                    let g = &gu[slot * nff..(slot + 1) * nff];
                    let u = &gu[(used + slot) * nff..(used + slot + 1) * nff];
                    acts.extend(self.cpu.expert_activation(il, ex, g, u));
                }
                hip.upload_f32(&w.act, &acts)?;
            }
            // every slot's activation quantised in one launch (rows are whole 32-blocks), every slot's down in one launch
            if layer.down.wants_q8_0_ids() {
                hip.quantize_q8_0(&w.act, &w.q8ad, &w.q8as, used * nff)?;
            }
            layer.down.matvec_rows(
                hip,
                Some((&w.ids, 0, 1)),
                &w.act,
                Some((&w.q8ad, &w.q8as)),
                &w.dn,
                used,
            )?;
            // the weighted sum of the experts with their biases and the residual, on the device: no readback of the down products
            hip.moe_combine(&w.dn, &layer.down_b, &w.ids, &w.mixed, &w.ffn, used, e)?;
            std::mem::swap(&mut w.x, &mut w.ffn);
        }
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
        self.pos += 1;
        self.state.pos = self.pos as u32;
        if let Some(head) = &self.head {
            if !want_logits {
                return Ok(Vec::new());
            }
            let w = &self.work;
            self.hip.rms_norm(
                &w.x,
                &head.norm,
                self.cpu.hp.n_embd,
                self.cpu.hp.eps,
                &w.cur,
            )?;
            Self::mv(&self.hip, w, &head.output, None, &w.cur, &w.out)?;
            return self.hip.download_f32(&w.out, self.cpu.hp.n_vocab);
        }
        let mut hidden = self.hip.download_f32(&self.work.x, self.cpu.hp.n_embd)?;
        crate::check_device_residual(&hidden, self.layers.len())?;
        hidden = self
            .cpu
            .forward_layers(&mut self.state, hidden, self.layers.len()..n, pos)
            .map_err(model_error)?;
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

    rows_prefill_fn! {
    /// Consumes `tokens` without computing logits, in chunks of up to 16 tokens (256 with the grouped expert launch of fast mode, ADR 0034):
    /// every dense product of a chunk is one launch (`matvec_rows`), the routed experts read through per-row expert ids (or as grouped tiles),
    /// the stateful attention core, the routing and the activation run on the device (fast mode) or token by token on the host as in
    /// [`Self::forward`] (then bit-identical to feeding the tokens one at a time).
    }

    #[allow(clippy::needless_range_loop)] // the slot and token indices address several parallel buffers
    fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        let t = tokens.len();
        let hp = &self.cpu.hp;
        let (e, hd, nh, nkv, nff, eps) = (
            hp.n_embd,
            hp.head_dim,
            hp.n_head,
            hp.n_head_kv,
            hp.n_ff_exp,
            hp.eps,
        );
        let (qd, kd, ne, used) = (nh * hd, nkv * hd, hp.n_expert, hp.n_expert_used);
        let hip = &self.hip;
        let c = &mut self.chunk;
        let base = self.pos;
        let mut rows = Vec::with_capacity(t * e);
        for &tok in tokens {
            rows.extend(self.cpu.embed(tok).map_err(model_error)?);
        }
        hip.upload_f32(&c.x, &rows)?;
        for (il, layer) in self.layers.iter().enumerate() {
            hip.rms_norm_rows(&c.x, &layer.attn_norm, e, eps, &c.cur, t)?;
            hip.debug_check(&c.cur, t * e, &format!("layer {il} attn-norm"))?;
            if layer.q.wants_q8_0() || layer.k.wants_q8_0() || layer.v.wants_q8_0() {
                hip.quantize_q8_0(&c.cur, &c.q8d, &c.q8s, t * e)?;
            }
            layer
                .q
                .matvec_rows(hip, None, &c.cur, Some((&c.q8d, &c.q8s)), &c.qr, t)?;
            layer
                .k
                .matvec_rows(hip, None, &c.cur, Some((&c.q8d, &c.q8s)), &c.kr, t)?;
            layer
                .v
                .matvec_rows(hip, None, &c.cur, Some((&c.q8d, &c.q8s)), &c.vr, t)?;
            if let (Some(da), Some(dkv)) = (&layer.dattn, &self.dkv) {
                let kv = &dkv[il];
                for (b, buf, n) in [
                    (&da.bq, &c.qr, qd),
                    (&da.bk, &c.kr, kd),
                    (&da.bv, &c.vr, kd),
                ] {
                    if let Some(b) = b {
                        hip.add_bias_rows(buf, b, n, t)?;
                    }
                }
                hip.rope_rows(&c.qr, nh, hd, hd, base, self.theta_scale, false, &c.qrot, t)?;
                hip.rope_rows(
                    &c.kr,
                    nkv,
                    hd,
                    hd,
                    base,
                    self.theta_scale,
                    false,
                    &c.krot,
                    t,
                )?;
                hip.kv_append_rows(&c.krot, &c.vr, &kv.k, &kv.v, nkv, hd, base, t)?;
                // the attention in pieces of CHUNK rows (its scores are sized for that many)
                let mut r0 = 0;
                while r0 < t {
                    let rows = (t - r0).min(CHUNK);
                    hip.attention_sink(
                        &view(&c.qrot, r0 * qd, rows * qd),
                        &kv.k,
                        &kv.v,
                        &da.sinks,
                        base + r0 + 1,
                        nh,
                        nkv,
                        hd,
                        &c.scores,
                        self.context,
                        &view(&c.att, r0 * qd, rows * qd),
                        rows,
                        da.n_swa,
                        0.0,
                    )?;
                    r0 += rows;
                }
            } else {
                let (qh, kh, vh) = (
                    hip.download_f32(&c.qr, t * qd)?,
                    hip.download_f32(&c.kr, t * kd)?,
                    hip.download_f32(&c.vr, t * kd)?,
                );
                let mut atts = Vec::with_capacity(t * qd);
                for ti in 0..t {
                    atts.extend(self.cpu.attend_projected(
                        il,
                        &mut self.state,
                        (base + ti) as u32,
                        qh[ti * qd..(ti + 1) * qd].to_vec(),
                        kh[ti * kd..(ti + 1) * kd].to_vec(),
                        vh[ti * kd..(ti + 1) * kd].to_vec(),
                    ));
                }
                hip.upload_f32(&c.att, &atts)?;
            }
            hip.debug_check(&c.att, t * qd, &format!("layer {il} attention out"))?;
            if layer.o.wants_q8_0() {
                hip.quantize_q8_0(&c.att, &c.q8d, &c.q8s, t * qd)?;
            }
            layer
                .o
                .matvec_rows(hip, None, &c.att, Some((&c.q8d, &c.q8s)), &c.mixed, t)?;
            hip.add_bias_rows(&c.mixed, &layer.bo, e, t)?;
            hip.add_inplace(&c.mixed, &c.x, t * e)?;
            hip.debug_check(&c.mixed, t * e, &format!("layer {il} attn residual"))?;
            hip.rms_norm_rows(&c.mixed, &layer.post_norm, e, eps, &c.cur, t)?;
            if let (Some(fm), true) = (&layer.fast, self.crows > CHUNK) {
                // fast mode (ADR 0034): routing, grouped experts, the activation and the weighted sum all on the device
                let np = t * used;
                let mt = Hip::group_max_tiles(np, ne);
                let tl = (&c.perm, &c.gtiles, &c.n_gtiles);
                layer
                    .router
                    .matvec_rows(hip, None, &c.cur, None, &c.logits, t)?;
                hip.add_bias_rows(&c.logits, &fm.router_b, ne, t)?;
                hip.router_rows(&c.logits, ne, used, true, &c.probs, &c.ids, &c.wts, t)?;
                hip.debug_check(&c.logits, t * ne, &format!("layer {il} router logits"))?;
                hip.debug_check(&c.probs, t * ne, &format!("layer {il} router probs"))?;
                hip.debug_check(&c.wts, t * used, &format!("layer {il} router wts"))?;
                hip.group_build(&c.ids, np, ne, &c.perm, &c.gtiles, &c.n_gtiles)?;
                hip.quantize_q8_1(&c.cur, &c.q81x, e, t)?;
                layer
                    .gate
                    .matvec_grouped(hip, &c.q81x, used, &c.g, tl, mt)?;
                layer.up.matvec_grouped(hip, &c.q81x, used, &c.u, tl, mt)?;
                hip.swiglu_oai_pairs(&c.g, &c.u, &fm.gate_b, &fm.up_b, &c.ids, np, nff, &c.act)?;
                hip.debug_check(&c.act, np * nff, &format!("layer {il} expert act"))?;
                hip.quantize_q8_1(&c.act, &c.q81a, nff, np)?;
                layer.down.matvec_grouped(hip, &c.q81a, 1, &c.dn, tl, mt)?;
                hip.moe_combine_rows(
                    &c.dn,
                    &layer.down_b,
                    &c.ids,
                    &c.wts,
                    &c.mixed,
                    &c.ffn,
                    used,
                    e,
                    t,
                )?;
                hip.debug_check(&c.ffn, t * e, &format!("layer {il} expert out"))?;
            } else {
                if layer.router.wants_q8_0() {
                    hip.quantize_q8_0(&c.cur, &c.q8d, &c.q8s, t * e)?;
                }
                layer.router.matvec_rows(
                    hip,
                    None,
                    &c.cur,
                    Some((&c.q8d, &c.q8s)),
                    &c.logits,
                    t,
                )?;
                let raw = hip.download_f32(&c.logits, t * ne)?;
                let mut sel = Vec::with_capacity(t);
                let mut weights = Vec::with_capacity(t);
                let mut ids = Vec::with_capacity(t * used * 4);
                for ti in 0..t {
                    let (s, w) = self.cpu.route_logits(il, &raw[ti * ne..(ti + 1) * ne]);
                    for &ex in &s {
                        ids.extend_from_slice(&(ex as i32).to_le_bytes());
                    }
                    sel.push(s);
                    weights.push(w);
                }
                hip.upload(&c.ids, &ids)?;
                if layer.gate.wants_q8_0() || layer.up.wants_q8_0() {
                    hip.quantize_q8_0(&c.cur, &c.q8d, &c.q8s, t * e)?;
                }
                for s in 0..used {
                    let ex = Some((&c.ids, s, used));
                    layer.gate.matvec_rows(
                        hip,
                        ex,
                        &c.cur,
                        Some((&c.q8d, &c.q8s)),
                        &view(&c.g, s * t * nff, t * nff),
                        t,
                    )?;
                    layer.up.matvec_rows(
                        hip,
                        ex,
                        &c.cur,
                        Some((&c.q8d, &c.q8s)),
                        &view(&c.u, s * t * nff, t * nff),
                        t,
                    )?;
                }
                let (gh, uh) = (
                    hip.download_f32(&c.g, used * t * nff)?,
                    hip.download_f32(&c.u, used * t * nff)?,
                );
                crate::debug_values(&gh, &format!("layer {il} gate out (host)"))?;
                crate::debug_values(&uh, &format!("layer {il} up out (host)"))?;
                let mut acts = Vec::with_capacity(used * t * nff);
                for s in 0..used {
                    for ti in 0..t {
                        let at = (s * t + ti) * nff;
                        acts.extend(self.cpu.expert_activation(
                            il,
                            sel[ti][s],
                            &gh[at..at + nff],
                            &uh[at..at + nff],
                        ));
                    }
                }
                hip.upload_f32(&c.act, &acts)?;
                let nb = nff / 32;
                if layer.down.wants_q8_0() {
                    hip.quantize_q8_0(&c.act, &c.q8ad, &c.q8as, used * t * nff)?;
                }
                for s in 0..used {
                    let (qd8, qs8) = (
                        view_bytes(&c.q8ad, s * t * nb * 2, t * nb * 2),
                        view_bytes(&c.q8as, s * t * nff, t * nff),
                    );
                    layer.down.matvec_rows(
                        hip,
                        Some((&c.ids, s, used)),
                        &view(&c.act, s * t * nff, t * nff),
                        Some((&qd8, &qs8)),
                        &view(&c.dn, s * t * e, t * e),
                        t,
                    )?;
                }
                let dn = hip.download_f32(&c.dn, used * t * e)?;
                crate::debug_values(&dn, &format!("layer {il} down out (host)"))?;
                let mut ffn = Vec::with_capacity(t * e);
                for ti in 0..t {
                    let downs: Vec<Vec<f32>> = (0..used)
                        .map(|s| dn[(s * t + ti) * e..(s * t + ti + 1) * e].to_vec())
                        .collect();
                    ffn.extend(self.cpu.moe_combine(il, &sel[ti], &weights[ti], &downs));
                }
                crate::debug_values(&ffn, &format!("layer {il} expert out (host)"))?;
                hip.upload_f32(&c.ffn, &ffn)?;
                hip.add_inplace(&c.ffn, &c.mixed, t * e)?;
            }
            std::mem::swap(&mut c.x, &mut c.ffn);
            hip.debug_check(&c.x, t * e, &format!("layer {il} residual out"))?;
        }
        let n = self.cpu.hp.n_layer;
        if self.layers.len() < n {
            // the CPU tail reads each token's residual stream in order; a non-finite value here names the device layer
            // that produced it (the tail's own `ensure_finite` would blame the first CPU layer instead)
            let x = hip.download_f32(&c.x, t * e)?;
            crate::check_device_residual(&x, self.layers.len())?;
            for ti in 0..t {
                self.cpu
                    .forward_layers(
                        &mut self.state,
                        x[ti * e..(ti + 1) * e].to_vec(),
                        self.layers.len()..n,
                        (base + ti) as u32,
                    )
                    .map_err(model_error)?;
            }
        }
        self.pos += t;
        self.state.pos = self.pos as u32;
        Ok(())
    }

    /// Rolls the sequence back to its first `n` positions. The cache is the host's, so this truncates it.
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
        let width = self.cpu.hp.n_head_kv * self.cpu.hp.head_dim;
        for l in &mut self.state.layers {
            if let strata_engine::model::LayerState::Attn(c) = l {
                c.truncate(n * width, n);
            }
        }
        self.state.pos = n as u32;
        self.pos = n;
        Ok(())
    }

    fn kv_refs(&self) -> Vec<KvRef<'_>> {
        self.dkv
            .iter()
            .flatten()
            .map(|c| KvRef {
                k: &c.k,
                v: &c.v,
                host: None,
                ring: 0,
            })
            .collect()
    }

    /// The whole sequence as one host state, for a slot file or a saved session (with the device attention the device layers' cache is
    /// read back).
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        let hp = &self.cpu.hp;
        if self.dkv.is_some() {
            return crate::dense_seq::read_state(
                &self.hip,
                &self.kv_refs(),
                self.layers.len(),
                hp.n_head_kv * hp.head_dim,
                hp.head_dim,
                self.pos,
                &self.state,
            );
        }
        Ok(self.state.clone())
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(&mut self, state: SeqState) -> Result<(), HipError> {
        let pos = state.pos as usize;
        if pos > self.context {
            return Err(HipError::Invalid(format!(
                "a state of {pos} positions does not fit the context {}",
                self.context
            )));
        }
        if self.dkv.is_some() {
            let hp = &self.cpu.hp;
            let mut tail = self.cpu.new_state_with(self.hip.kv_format());
            crate::dense_seq::install_state(
                &self.hip,
                &self.kv_refs(),
                self.layers.len(),
                hp.n_head_kv * hp.head_dim,
                hp.head_dim,
                self.context,
                state,
                &mut tail,
            )?;
            self.state = tail;
        } else {
            if state.layers.len() != self.state.layers.len() {
                return Err(HipError::Invalid(format!(
                    "the slot has {} layers, the model {}",
                    state.layers.len(),
                    self.state.layers.len()
                )));
            }
            self.state = state;
        }
        self.pos = pos;
        Ok(())
    }

    /// The KV bytes held now: on the device for the device layers with the device attention, else all on the host.
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        let hp = &self.cpu.hp;
        if self.dkv.is_some() {
            return crate::dense_seq::kv_usage(
                &self.kv_refs(),
                self.layers.len(),
                self.pos,
                (hp.n_head_kv, hp.head_dim),
                self.hip.kv_format_codes(),
                &self.state,
                self.layers.len() < hp.n_layer,
            );
        }
        strata_engine::attention::KvUsage {
            device: None,
            host: Some(self.state.bytes() as u64),
        }
    }
}
