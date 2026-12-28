//! `qwen4exp` on the HIP device: hyper-connection streams, the sigmoid-gated delta net, gated attention and the
//! renormalised shared-expert MoE (spec S11-R013, ADR 0019).
//!
//! The device plan is per layer (not a prefix): every layer that fits the budget runs on the device, including the
//! per-layer-embedding (PLE) layer and the hyper-connection head. QSA runs on the device too: the indexer key/query
//! projections, the block pooling, the per-head norm + rope, the `sum(relu(q . k))` block scores and the cell selection
//! (a radix select of the boundary block, then the ascending cell list, `Hip::qsa_select`, S19-R111/R168) are device kernels, with no readback; the masked
//! attention over those cells is the device attention kernel. The host reference path (`debug_host_selection`) downloads
//! the scores and runs the engine's own `strata_engine::qsa::selection`; the two are tested to give the same cells and
//! logits. Before the cache passes the indexer's `top_k + ratio - 1` width the layer is plain dense attention, as on the
//! CPU. The tensor kinds the Swift pack
//! uses (BF16/F16/F32, Q2_0, Q6_K, Q8_0, IQ1_M, IQ2_XXS, IQ2_S, IQ3_S, IQ4_NL, IQ4_XS) are all on the exact or native
//! path.
#![allow(
    clippy::expect_used,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

use crate::weights::embed_rows;
use std::sync::Arc;
use strata_engine::model4::{PleHp, Qwen4Exp};
use strata_gguf::{GgmlType, GgufSet};

use crate::expert_path::{ExpertPath, Experts, Mode};
use crate::expert_place;
use crate::hc_path::{Down, HcPath, Inject, Proj, Up};
use crate::mat::{CHUNK_ROWS, Mat, f32_vec, model_error, silu_mul_rows};
use crate::model35::Moe35;
use crate::shapes;
use crate::shared_impl::expert_resize_methods;
use crate::shared_impl::{expert_slots_fn, take_expert_stats_fn, take_route_counts_fn};
use crate::whole_model;
use crate::{
    Buffer, ExpertCount, ExpertStats, Hip, HipError, LogitsTop, RouteCounts, f32_buffer,
    f32_buffer_of,
};
use strata_engine::actdump::Kind;

/// Most tokens one verify window may carry (the head's `head_logits` buffer is this many vocab rows).
const MAX_VERIFY_ROWS: usize = 8;

use crate::QWEN4_CHUNK_ROWS;
/// The staging scratch of both slots by default, MiB (S19-R121): off. The staging costs its scratch in VRAM (768 MiB holds a
/// layer's host-cached experts at the benchmark placement, ~160 experts of ~2.3 MB on the Qwen4-35B-A3B Q5 file with an
/// 8,192 MiB device cache) for ~+6% prefill there, and a card already near full (the desktop's framebuffers) is the
/// worse failure; `STRATA_PREFILL_STAGE_MIB=768` turns it on.
const STAGE_MIB: usize = 0;
/// The smallest prompt chunk that stages its experts: below it the chunk's routing touches too few experts to pay for
/// copying every host-cached one.
const STAGE_MIN_ROWS: usize = 256;

/// One word of the CPU pool's join cell (`e` result values, then the flag word, then the error word; the layout of
/// [`Hip::cpu_join`]): `which = 0` is the flag, `1` the error/status word.
fn join_cell_word(cell: &Buffer, e: usize, which: usize) -> &std::sync::atomic::AtomicU32 {
    debug_assert!(cell.host, "the CPU join cell is pinned host memory");
    debug_assert!(cell.bytes >= (e + 2) * 4, "the join cell holds e + 2 words");
    // SAFETY: the checked pinned host allocation is 4-byte aligned and holds `e + 2` words; every host access goes
    // through the atomic (the device accesses it through the kernel ABI's system-scope atomics).
    unsafe {
        &*cell
            .ptr
            .cast::<u8>()
            .add((e + which) * 4)
            .cast::<std::sync::atomic::AtomicU32>()
    }
}

/// The typed error for a nonzero CPU join status word (`0` ok, `1` the device wait deadline elapsed, `2` the CPU job
/// failed; any other nonzero value is reported by number rather than treated as success).
fn cpu_pool_error(word: u32) -> HipError {
    let why = match word {
        1 => "the device gave up waiting for the CPU".to_owned(),
        2 => "the CPU job failed".to_owned(),
        other => format!("unknown CPU join status {other}"),
    };
    HipError::Invalid(format!("CPU expert pool failed ({why})"))
}

/// Clears the join cell's error/status word before a new CPU job may publish into it (ADR 0060 D3). The caller has
/// consumed the previous join (the normal layer sequence's router readback is stream-ordered after it), so no earlier
/// kernel still reads the word.
fn clear_cpu_join_error(cell: &Buffer, e: usize) {
    join_cell_word(cell, e, 1).store(0, std::sync::atomic::Ordering::SeqCst);
}

/// Clears both join-cell words after the stream is quiesced: the flag word too, so a new sequence starting at
/// generation 1 cannot match a stale publication from the old one.
fn reset_cpu_join_cell(cell: &Buffer, e: usize) {
    join_cell_word(cell, e, 0).store(0, std::sync::atomic::Ordering::SeqCst);
    clear_cpu_join_error(cell, e);
}

/// Spawns one layer's CPU pool job. Before clearing anything it reads the previous join's status word (the normal
/// layer sequence's router readback is stream-ordered after that join, so the word is stable): a nonzero status is
/// returned as the typed error and nothing is spawned or cleared; only status zero may be cleared for the new job
/// (ADR 0060 D3). `fail` is the test switch that corrupts the job's expert ids so the worker reports a CPU failure.
///
/// # Safety
/// `cell` must point to `e + 2` words of pinned host memory that outlive the returned handle, and `mats` must outlive
/// it too (the handle's drop waits for the worker).
#[allow(clippy::too_many_arguments)]
// SAFETY: an unsafe fn states its contract in the `# Safety` section above.
unsafe fn spawn_cpu_job(
    mats: [&Mat; 3],
    mut job: (Vec<usize>, Vec<f32>, Vec<f32>),
    cell: &Buffer,
    e: usize,
    want: u32,
    stats: Arc<crate::cpu_pool::PoolStats>,
    spin: bool,
    fail: bool,
) -> Result<crate::cpu_pool::Inflight, HipError> {
    let status = join_cell_word(cell, e, 1).load(std::sync::atomic::Ordering::Acquire);
    if status != 0 {
        return Err(cpu_pool_error(status));
    }
    if fail {
        job.0.fill(usize::MAX);
    }
    clear_cpu_join_error(cell, e);
    // SAFETY: the caller's contract; the status was zero and cleared immediately before the spawn, and the previous
    // join's consume acknowledgment proved no earlier kernel reads the word.
    Ok(unsafe { crate::cpu_pool::spawn(mats, job, cell.ptr.cast::<f32>(), e, want, stats, spin) })
}

/// One hyper-connection down/up matrix: as the file stores it, or requantised to Q8_0 (`STRATA_HC_Q8_0`; on by
/// default in the fast matvec mode only, 768 MiB on the IQ3_S pack; the official unsloth packs already store Q8_0, so it changes nothing there).
fn hc_load(
    hip: &Hip,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<Mat, HipError> {
    if hip.hc_q8_0() {
        Mat::load_as_q8_0(hip, set, name, cols, rows)
    } else {
        Mat::load(hip, set, name, cols, rows, 1)
    }
}

/// One device QSA selection, for the tests: the layer, the position, the layer input, the selected cells and the block
/// scores.
#[derive(Debug, Clone)]
pub struct Selection4 {
    /// Layer index.
    pub layer: usize,
    /// Token position.
    pub pos: usize,
    /// The layer input the indexer scored.
    pub cur: Vec<f32>,
    /// The selected cell indices, ascending.
    pub cells: Vec<usize>,
    /// One score per complete block.
    pub scores: Vec<f32>,
}

/// A hyper-connection block on the device.
struct Hc4 {
    norm: Buffer,
    down: Mat,
    up: Mat,
    inject: Option<Mat>,
}

/// One attention layer.
struct Attn4 {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    /// The sparse-attention indexer, when this layer has one.
    index: Option<Index4>,
}

/// A QSA indexer on the device: the projections, the norm gains and the per-sequence key stores.
struct Index4 {
    q_proj: Mat,
    k_proj: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    /// Raw keys, `[cell][dim]`.
    raw: Buffer,
    /// Pooled, normalised, rotated keys of the complete blocks.
    pooled: Buffer,
    /// One score per complete block.
    scores: Buffer,
}

/// One delta-net layer.
struct Linear4 {
    qkv: Mat,
    gate: Mat,
    conv_w: Buffer,
    /// The per-head `ssm_dt.bias` and `ssm_a`, kept on the host: the gate scalars are computed there each token
    /// (the CPU's `exp`/`ln`), so reading them back from the device cost two synchronising downloads per layer.
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    /// The same two vectors on the device, for the token-batched gate kernel.
    dt_dev: Buffer,
    a_dev: Buffer,
    beta: Mat,
    alpha: Mat,
    norm: Buffer,
    out: Mat,
}

/// One mixer.
#[allow(clippy::large_enum_variant)] // the attention variant carries its optional indexer; layers are held in a Vec
enum Mixer4 {
    Attn(Attn4),
    Linear(Linear4),
}

/// The PLE block of the one layer that has it.
struct Ple4 {
    key: Mat,
    value: Mat,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv_w: Buffer,
}

/// One device layer.
/// The three routed-expert matrices of a layer, for the resize passes.
fn resize_mats(layer: &mut Layer4) -> [&mut Mat; 3] {
    [&mut layer.moe.gate, &mut layer.moe.up, &mut layer.moe.down]
}

struct Layer4 {
    hc_attn: Hc4,
    hc_ffn: Hc4,
    mixer: Mixer4,
    moe: Moe35,
}

/// One layer's mixer state.
enum State4 {
    Attn(crate::model35::Kv35),
    Linear(crate::model35::Gdn35),
}

/// Activation buffers.
struct Work4 {
    x: Buffer,
    res: Buffer,
    xn: Buffer,
    hc_gate: Buffer,
    hc_lo: Buffer,
    hc_cur: Buffer,
    hc_inject: Buffer,
    block: Buffer,
    ffn: Buffer,
    tmp: Buffer,
    gate: Buffer,
    up: Buffer,
    qfull: Buffer,
    q: Buffer,
    gate_a: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    k: Buffer,
    att: Buffer,
    scores: Buffer,
    qkv: Buffer,
    z: Buffer,
    beta_raw: Buffer,
    alpha_raw: Buffer,
    g: Buffer,
    beta: Buffer,
    conv_out: Buffer,
    delta: Buffer,
    normed: Buffer,
    logits: Buffer,
    /// Pinned host staging for the logits readback (one token).
    logits_host: Buffer,
    /// The device top-K of the logits (S05-R014): its part scratch and its `2 + 2 * 64` outputs (pinned host memory, written
    /// by the merge kernel).
    topk_scratch: Buffer,
    topk_out: Buffer,
    probs: Buffer,
    ids: Buffer,
    wts: Buffer,
    scalar: Buffer,
    ple_key: Buffer,
    ple_query: Buffer,
    ple_value: Buffer,
    ple_gated: Buffer,
    ple_norm: Buffer,
    ple_conv: Buffer,
    ple_gates: Buffer,
    cells: Buffer,
    idx_q: Buffer,
    idx_qn: Buffer,
    idx_k: Buffer,
    q8d: Buffer,
    q8s: Buffer,
}

/// The buffer shapes.
struct Shape4 {
    e: usize,
    hc: usize,
    index_max: usize,
    index_dim: usize,
    rank: usize,
    n_head: usize,
    qdim: usize,
    kvdim: usize,
    vdim: usize,
    conv_dim: usize,
    n_v: usize,
    ff: usize,
    experts: usize,
    used: usize,
    vocab: usize,
    context: usize,
    q8_n: usize,
}

impl Work4 {
    fn new(hip: &Hip, s: &Shape4) -> Result<Self, HipError> {
        let f = |n: usize| f32_buffer(hip, n);
        let q8 = shapes::q8_0_scratch(s.q8_n);
        Ok(Self {
            x: f(s.e)?,
            res: f(s.hc * s.e)?,
            xn: f(s.hc * s.e)?,
            hc_gate: f(s.hc * s.e)?,
            hc_lo: f(s.rank)?,
            hc_cur: f(s.e)?,
            hc_inject: f(s.hc)?,
            block: f(s.e)?,
            ffn: f(s.e)?,
            tmp: f(s.e)?,
            gate: f(s.ff)?,
            up: f(s.ff)?,
            qfull: f(s.qdim)?,
            q: f(s.qdim / 2)?,
            gate_a: f(s.qdim / 2)?,
            kraw: f(s.kvdim)?,
            vraw: f(s.kvdim)?,
            k: f(s.kvdim)?,
            att: f(s.qdim / 2)?,
            scores: f(s.context * s.n_head)?,
            qkv: f(s.conv_dim)?,
            z: f(s.vdim)?,
            beta_raw: f(s.n_v)?,
            alpha_raw: f(s.n_v)?,
            g: f(s.n_v)?,
            beta: f(s.n_v)?,
            conv_out: f(s.conv_dim)?,
            delta: f(s.vdim)?,
            normed: f(s.vdim)?,
            logits: f(s.vocab)?,
            logits_host: hip.buffer_host_uninit(s.vocab * 4)?,
            topk_scratch: hip.alloc(Hip::logits_topk_scratch(s.vocab).max(1) * 4)?,
            topk_out: hip.buffer_host_uninit((2 + 2 * 64) * 4)?,
            probs: f(s.experts)?,
            ids: hip.alloc(s.used * 4)?,
            wts: hip.alloc(s.used * 4)?,
            scalar: f(1)?,
            ple_key: f(s.hc * s.e)?,
            ple_query: f(s.hc * s.e)?,
            ple_value: f(s.e)?,
            ple_gated: f(s.hc * s.e)?,
            ple_norm: f(s.hc * s.e)?,
            ple_conv: f(s.hc * s.e)?,
            ple_gates: f(s.hc)?,
            cells: hip.alloc(s.context * 4)?,
            idx_q: f(s.index_max.max(1))?,
            idx_qn: f(s.index_max.max(1))?,
            idx_k: f(s.index_dim.max(1))?,
            q8d: hip.alloc(q8.scales)?,
            q8s: hip.alloc(q8.data)?,
        })
    }
}

/// The common qwen4exp shapes.
#[derive(Debug, Clone, Copy)]
pub struct Hp4 {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub n_embd: usize,
    /// Hyper-connection streams.
    pub hc: usize,
    /// Bottleneck rank.
    pub rank: usize,
    /// Attention heads.
    pub n_head: usize,
    /// KV heads.
    pub n_head_kv: usize,
    /// Attention head dimension.
    pub head_dim: usize,
    /// Rotated dimensions.
    pub n_rot: usize,
    /// Experts.
    pub n_expert: usize,
    /// Experts per token.
    pub n_used: usize,
    /// Routed width.
    pub n_ff: usize,
    /// Shared width.
    pub n_sh: usize,
    /// Vocabulary.
    pub n_vocab: usize,
    /// Epsilon.
    pub eps: f32,
    /// Delta-net state size.
    pub ssm_head: usize,
    /// Key heads.
    pub n_k: usize,
    /// Value heads.
    pub n_v: usize,
    /// Convolution width.
    pub conv_kernel: usize,
    /// PLE layer (kept on the CPU).
    pub ple_layer: Option<usize>,
    /// Dense attention limit.
    pub dense_limit: usize,
}

impl Hp4 {
    /// The shape of the delta-net layers.
    fn linear(&self) -> strata_engine::deltanet::LinearShape {
        strata_engine::deltanet::LinearShape {
            conv_kernel: self.conv_kernel,
            head_dim: self.ssm_head,
            n_k_heads: self.n_k,
            n_v_heads: self.n_v,
        }
    }

    /// From the CPU engine's hyperparameters.
    fn of(hp: &strata_engine::model4::Hp4) -> Self {
        Self {
            n_layer: hp.n_layer,
            n_embd: hp.n_embd,
            hc: hp.hc,
            rank: hp.hc_rank,
            n_head: hp.n_head,
            n_head_kv: hp.n_head_kv,
            head_dim: hp.head_dim,
            n_rot: hp.n_rot,
            n_expert: hp.n_expert,
            n_used: hp.n_expert_used,
            n_ff: hp.n_ff_exp,
            n_sh: hp.n_ff_shexp,
            n_vocab: hp.n_vocab,
            eps: hp.eps,
            ssm_head: hp.linear.head_dim,
            n_k: hp.linear.n_k_heads,
            n_v: hp.linear.n_v_heads,
            conv_kernel: hp.linear.conv_kernel,
            ple_layer: hp.ple.as_ref().map(|p| p.layer),
            dense_limit: hp.dense_limit,
        }
    }

    fn conv_dim(&self) -> usize {
        self.linear().conv_dim()
    }
    fn value_dim(&self) -> usize {
        self.linear().value_dim()
    }
}

/// Chooses the device layers under `budget` (every layer, the PLE layer included, is a candidate).
///
/// The layer weights and the QSA indexer state count against `budget`; the KV cache counts in its f32 size unless
/// `STRATA_PLAN_KV_EXCLUDED` is set (a diagnostic for the 12GB-weights/128k sweep: the KV cache is then allocated
/// separately in the selected `--kv` format).
///
/// # Errors
/// [`HipError::Unsupported`] when no other layer fits.
pub fn plan_layers(set: &GgufSet, context: usize, budget: u64) -> Result<Vec<bool>, HipError> {
    let cpu = Qwen4Exp::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    whole_model::check_context(context)?;
    let bytes = |name: &str| whole_model::tensor_bytes(set, name);
    let h = Hp4::of(hp);
    let kv = if strata_gguf::switch::given("STRATA_PLAN_KV_EXCLUDED") {
        0
    } else {
        (context * h.n_head_kv * h.head_dim * 4 * 2) as u64
    };
    let linear_state = ((h.linear().window_len() + h.linear().state_len()) * 4) as u64;
    let head = bytes("output_hc_norm.weight")
        + bytes("output_hc_down.weight")
        + bytes("output_hc_up.weight")
        + bytes("output_norm.weight")
        + bytes(whole_model::output_name(set));
    let mut used = head + 64 * 1024 * 1024;
    let mut mask = vec![false; h.n_layer];
    for (il, slot) in mask.iter_mut().enumerate() {
        let mut layer = whole_model::layer_bytes(set, il);
        layer += if hp.recurrent[il] { linear_state } else { kv };
        if let Some((_, dim, _)) = hp.index {
            let r = hp.ratios.get(il).copied().unwrap_or(0);
            if let Some(blocks) = context.checked_div(r) {
                let blocks = blocks + 1;
                layer += (context * dim * 4 + blocks * dim * 4 + blocks * 4) as u64;
            }
        }
        if used + layer <= budget {
            *slot = true;
            used += layer;
        }
    }
    if !mask.iter().any(|&b| b) {
        return Err(HipError::Unsupported(
            "no qwen4exp layer fits the HIP budget".into(),
        ));
    }
    Ok(mask)
}

impl<'a> HipQwen4<'a> {
    /// Loads the device layers chosen by `mask`.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] for a kind without a kernel; [`HipError::Invalid`] for a bad mask.
    pub fn load_split(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        mask: &[bool],
    ) -> Result<Self, HipError> {
        let mut cpu = Qwen4Exp::load(set).map_err(model_error)?;
        let scaling = hip.resolve_rope(&cpu.rope_scaling())?;
        cpu.set_rope_scaling(scaling).map_err(model_error)?;
        let hp = &cpu.hp;
        if context == 0 || mask.len() != hp.n_layer {
            return Err(HipError::Invalid("bad qwen4exp context/mask".into()));
        }
        // `k_gdn_delta`/`k_gdn_delta_rows` update state rows with a 128-thread block: a wider state would be decayed
        // but only half-updated, silently. The CPU engine supports any width, so this is a device limit.
        if hp.linear.head_dim > 128 {
            return Err(HipError::Unsupported(format!(
                "ssm.state_size {} exceeds the 128-row GDN delta kernel",
                hp.linear.head_dim
            )));
        }
        let h = Hp4::of(hp);
        let theta_scale = cpu.rope_scaling().theta_scale(h.n_rot);
        let sections = cpu.rope_sections().map(|s| {
            let mut bytes = Vec::with_capacity(16);
            for v in s {
                bytes.extend_from_slice(&(v as i32).to_le_bytes());
            }
            bytes
        });
        let sections = match sections {
            Some(bytes) => Some(hip.buffer(&bytes)?),
            None => None,
        };
        let tok = match set.tensor_data("token_embd.weight") {
            Ok(data) => data,
            Err(e) => return Err(HipError::Invalid(format!("token_embd.weight: {e}"))),
        };
        let tok_kind = set
            .tensor_info("token_embd.weight")
            .ok_or_else(|| HipError::Invalid("missing token_embd.weight".into()))?
            .ty;
        let (index_heads, index_dim, _) = hp.index.unwrap_or((0, 0, 0));
        let shape = Shape4 {
            e: h.n_embd,
            hc: h.hc,
            index_max: index_heads * index_dim,
            index_dim,
            rank: h.rank,
            n_head: h.n_head,
            qdim: 2 * h.head_dim * h.n_head,
            kvdim: h.head_dim * h.n_head_kv,
            vdim: h.value_dim(),
            conv_dim: h.conv_dim(),
            n_v: h.n_v,
            ff: h.n_ff.max(h.n_sh),
            experts: h.n_expert,
            used: h.n_used,
            vocab: h.n_vocab,
            context,
            q8_n: h
                .n_embd
                .max(h.value_dim())
                .max(h.conv_dim())
                .max(2 * h.head_dim * h.n_head)
                .max(h.hc * h.n_embd)
                .max(h.rank)
                // the MoE paths quantise the expert and shared-expert FFN widths into this scratch
                .max(h.n_ff)
                .max(h.n_sh),
        };
        // ADR 0021 stage 2: with a profile, the device layers' experts are placed one by one (None: as before)
        let ((layers, states), planned) =
            expert_place::load_placed(&hip, set, mask, h.n_expert, |planned| {
                let mut layers: Vec<Option<Layer4>> = (0..h.n_layer).map(|_| None).collect();
                let mut states: Vec<Option<State4>> = (0..h.n_layer).map(|_| None).collect();
                for il in 0..h.n_layer {
                    if !mask[il] {
                        continue;
                    }
                    let t = |name: &str| format!("blk.{il}.{name}");
                    let hc = |prefix: &str| -> Result<Hc4, HipError> {
                        // `{prefix}_down_inject` stores the two as one tensor, down rows first (S04-R073)
                        let merged = format!("{prefix}_down_inject.weight");
                        let (down, inject) = if set.tensor_info(&merged).is_some() {
                            Mat::load_pair(
                                &hip,
                                set,
                                &merged,
                                &format!("{prefix}_down.weight"),
                                &format!("{prefix}_inject.weight"),
                                h.hc * h.n_embd,
                                h.rank,
                                h.hc,
                            )?
                        } else {
                            (
                                hc_load(
                                    &hip,
                                    set,
                                    &format!("{prefix}_down.weight"),
                                    h.hc * h.n_embd,
                                    h.rank,
                                )?,
                                Mat::load(
                                    &hip,
                                    set,
                                    &format!("{prefix}_inject.weight"),
                                    h.hc * h.n_embd,
                                    h.hc,
                                    1,
                                )?,
                            )
                        };
                        Ok(Hc4 {
                            norm: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &format!("{prefix}_norm.weight"), h.hc * h.n_embd)?,
                            )?,
                            down,
                            up: hc_load(
                                &hip,
                                set,
                                &format!("{prefix}_up.weight"),
                                h.rank,
                                h.hc * h.n_embd,
                            )?,
                            inject: Some(inject),
                        })
                    };
                    let mixer = if hp.recurrent[il] {
                        states[il] = Some(State4::Linear(crate::model35::Gdn35 {
                            conv: f32_buffer(&hip, h.linear().window_len())?,
                            s: f32_buffer(&hip, h.linear().state_len())?,
                        }));
                        // `attn_qkv_gate` and `ssm_beta_alpha` store two projections of the same input as one tensor (S04-R072)
                        let (qkv, gate) = Mat::load_pair(
                            &hip,
                            set,
                            &t("attn_qkv_gate.weight"),
                            &t("attn_qkv.weight"),
                            &t("attn_gate.weight"),
                            h.n_embd,
                            shape.conv_dim,
                            shape.vdim,
                        )?;
                        let (beta, alpha) = Mat::load_pair(
                            &hip,
                            set,
                            &t("ssm_beta_alpha.weight"),
                            &t("ssm_beta.weight"),
                            &t("ssm_alpha.weight"),
                            h.n_embd,
                            h.n_v,
                            h.n_v,
                        )?;
                        Mixer4::Linear(Linear4 {
                            qkv,
                            gate,
                            conv_w: f32_buffer_of(
                                &hip,
                                &f32_vec(
                                    set,
                                    &t("ssm_conv1d.weight"),
                                    h.conv_kernel * shape.conv_dim,
                                )?,
                            )?,
                            dt_bias: f32_vec(set, &t("ssm_dt.bias"), h.n_v)?,
                            a: f32_vec(set, &t("ssm_a"), h.n_v)?,
                            dt_dev: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_dt.bias"), h.n_v)?)?,
                            a_dev: f32_buffer_of(&hip, &f32_vec(set, &t("ssm_a"), h.n_v)?)?,
                            beta,
                            alpha,
                            norm: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &t("ssm_norm.weight"), h.ssm_head)?,
                            )?,
                            out: Mat::load(
                                &hip,
                                set,
                                &t("ssm_out.weight"),
                                shape.vdim,
                                h.n_embd,
                                1,
                            )?,
                        })
                    } else {
                        states[il] = Some(State4::Attn(crate::model35::Kv35 {
                            k: hip.kv_cache_buffer(
                                context,
                                h.n_head_kv,
                                h.head_dim,
                                crate::KvSide::Keys,
                            )?,
                            v: hip.kv_cache_buffer(
                                context,
                                h.n_head_kv,
                                h.head_dim,
                                crate::KvSide::Values,
                            )?,
                        }));
                        let ratio = hp.ratios.get(il).copied().unwrap_or(0);
                        let index = match (hp.index, ratio) {
                            (Some((heads, dim, _)), r)
                                if r > 0
                                    && set.tensor_info(&t("indexer.q_proj.weight")).is_some() =>
                            {
                                let blocks = context / r + 1;
                                Some(Index4 {
                                    q_proj: Mat::load(
                                        &hip,
                                        set,
                                        &t("indexer.q_proj.weight"),
                                        h.n_embd,
                                        heads * dim,
                                        1,
                                    )?,
                                    k_proj: Mat::load(
                                        &hip,
                                        set,
                                        &t("indexer.k_proj.weight"),
                                        h.n_embd,
                                        dim,
                                        1,
                                    )?,
                                    q_norm: f32_buffer_of(
                                        &hip,
                                        &f32_vec(set, &t("indexer.q_norm.weight"), dim)?,
                                    )?,
                                    k_norm: f32_buffer_of(
                                        &hip,
                                        &f32_vec(set, &t("indexer.k_norm.weight"), dim)?,
                                    )?,
                                    raw: f32_buffer(&hip, context * dim)?,
                                    pooled: f32_buffer(&hip, blocks * dim)?,
                                    scores: f32_buffer(&hip, blocks)?,
                                })
                            }
                            _ => None,
                        };
                        Mixer4::Attn(Attn4 {
                            q: Mat::load(&hip, set, &t("attn_q.weight"), h.n_embd, shape.qdim, 1)?,
                            k: Mat::load(&hip, set, &t("attn_k.weight"), h.n_embd, shape.kvdim, 1)?,
                            v: Mat::load(&hip, set, &t("attn_v.weight"), h.n_embd, shape.kvdim, 1)?,
                            o: Mat::load(
                                &hip,
                                set,
                                &t("attn_output.weight"),
                                shape.qdim / 2,
                                h.n_embd,
                                1,
                            )?,
                            q_norm: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &t("attn_q_norm.weight"), h.head_dim)?,
                            )?,
                            k_norm: f32_buffer_of(
                                &hip,
                                &f32_vec(set, &t("attn_k_norm.weight"), h.head_dim)?,
                            )?,
                            index,
                        })
                    };
                    let moe = Moe35 {
                        router: Mat::load(
                            &hip,
                            set,
                            &t("ffn_gate_inp.weight"),
                            h.n_embd,
                            h.n_expert,
                            1,
                        )?,
                        gate: Mat::load_routed(
                            &hip,
                            set,
                            planned,
                            &t("ffn_gate_exps.weight"),
                            h.n_embd,
                            h.n_ff,
                            h.n_expert,
                            il,
                            0,
                        )?,
                        up: Mat::load_routed(
                            &hip,
                            set,
                            planned,
                            &t("ffn_up_exps.weight"),
                            h.n_embd,
                            h.n_ff,
                            h.n_expert,
                            il,
                            1,
                        )?,
                        down: Mat::load_routed(
                            &hip,
                            set,
                            planned,
                            &t("ffn_down_exps.weight"),
                            h.n_ff,
                            h.n_embd,
                            h.n_expert,
                            il,
                            2,
                        )?,
                        sh_gate: Mat::load(
                            &hip,
                            set,
                            &t("ffn_gate_shexp.weight"),
                            h.n_embd,
                            h.n_sh,
                            1,
                        )?,
                        sh_up: Mat::load(
                            &hip,
                            set,
                            &t("ffn_up_shexp.weight"),
                            h.n_embd,
                            h.n_sh,
                            1,
                        )?,
                        sh_down: Mat::load(
                            &hip,
                            set,
                            &t("ffn_down_shexp.weight"),
                            h.n_sh,
                            h.n_embd,
                            1,
                        )?,
                        sh_gate_inp: Mat::load(
                            &hip,
                            set,
                            &t("ffn_gate_inp_shexp.weight"),
                            h.n_embd,
                            1,
                            1,
                        )?,
                        dense: false,
                    };
                    layers[il] = Some(Layer4 {
                        hc_attn: hc(&t("hc_attn"))?,
                        hc_ffn: hc(&t("hc_ffn"))?,
                        mixer,
                        moe,
                    });
                }
                Ok((layers, states))
            })?;
        let ple = match (
            &hp.ple,
            hp.ple.as_ref().map(|p| mask[p.layer]).unwrap_or(false),
        ) {
            (Some(p), true) => {
                let t = |name: &str| format!("blk.{}.{name}", p.layer);
                let dh = h.hc * h.n_embd;
                Some(Ple4 {
                    key: Mat::load(&hip, set, &t("ple_key.weight"), h.n_embd, dh, 1)?,
                    value: Mat::load(&hip, set, &t("ple_value.weight"), h.n_embd, h.n_embd, 1)?,
                    norm_key: f32_buffer_of(&hip, &f32_vec(set, &t("ple_norm_key.weight"), dh)?)?,
                    norm_query: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("ple_norm_query.weight"), dh)?,
                    )?,
                    norm_conv: f32_buffer_of(&hip, &f32_vec(set, &t("ple_norm_conv.weight"), dh)?)?,
                    conv_w: f32_buffer_of(
                        &hip,
                        &f32_vec(set, &t("ple_conv1d.weight"), p.conv_kernel * dh)?,
                    )?,
                })
            }
            _ => None,
        };
        let ple_hist = match &ple {
            Some(_) => {
                let p = hp.ple.as_ref().expect("PLE hp");
                Some(f32_buffer(&hip, p.history_len(h.hc, h.n_embd))?)
            }
            None => None,
        };
        let head_hc = Hc4 {
            norm: f32_buffer_of(
                &hip,
                &f32_vec(set, "output_hc_norm.weight", h.hc * h.n_embd)?,
            )?,
            down: hc_load(&hip, set, "output_hc_down.weight", h.hc * h.n_embd, h.rank)?,
            up: hc_load(&hip, set, "output_hc_up.weight", h.rank, h.hc * h.n_embd)?,
            inject: None,
        };
        let tok_kind_exact = crate::mat::exact_kind(tok_kind);
        let output = Mat::load(
            &hip,
            set,
            whole_model::output_name(set),
            h.n_embd,
            h.n_vocab,
            1,
        )?;
        let ple_hp = hp.ple.clone();
        let index_hp = hp.index;
        let ratios = hp.ratios.clone();
        let work = Work4::new(&hip, &shape)?;
        let cpu_state = cpu.new_state_with(hip.kv_format());
        // device allocations are not zeroed: the recurrent and PLE state starts from zeros, as after `reset`
        let exact = mask.iter().all(|&m| m)
            && tok_kind_exact
            && output.exact()
            && [&head_hc].iter().all(|h| {
                h.down.exact() && h.up.exact() && h.inject.as_ref().is_none_or(Mat::exact)
            })
            && ple
                .as_ref()
                .is_none_or(|p| p.key.exact() && p.value.exact())
            && layers.iter().flatten().all(|l| {
                let mixer = match &l.mixer {
                    Mixer4::Attn(a) => {
                        [&a.q, &a.k, &a.v, &a.o].iter().all(|m| m.exact())
                            && a.index.as_ref().is_none_or(|i| i.k_proj.exact())
                    }
                    Mixer4::Linear(x) => [&x.qkv, &x.gate, &x.beta, &x.alpha, &x.out]
                        .iter()
                        .all(|m| m.exact()),
                };
                let m = &l.moe;
                mixer
                    && [&l.hc_attn, &l.hc_ffn].iter().all(|h| {
                        h.down.exact() && h.up.exact() && h.inject.as_ref().is_none_or(Mat::exact)
                    })
                    && [
                        &m.router,
                        &m.gate,
                        &m.up,
                        &m.down,
                        &m.sh_gate,
                        &m.sh_up,
                        &m.sh_down,
                        &m.sh_gate_inp,
                    ]
                    .iter()
                    .all(|m| m.exact())
            });
        // the placement of every device layer's routed experts (S23-R018): fixed at load
        // a per-expert placement counts its uses on the device (ADR 0021 D9): the per-tensor count stays off
        let mut experts = ExpertCount::new(hip.expert_offload_set() && planned.is_none());
        for l in layers.iter().flatten() {
            experts.add_layer(
                h.n_used as u64,
                [
                    l.moe.gate.placement(),
                    l.moe.up.placement(),
                    l.moe.down.placement(),
                ],
            );
        }
        let placed = planned.as_ref().map(expert_place::Account::new);
        let routes = RouteCounts::new(&hip, h.n_layer, h.n_expert)?;
        // ADR 0034: a model whose every chunk-path matrix has a row-batched fast kernel and whose routed experts qualify for the grouped launch
        let rows_ok = |m: &Mat| m.fast_rows_ok();
        let hc_ok =
            |h: &Hc4| rows_ok(&h.down) && rows_ok(&h.up) && h.inject.as_ref().is_none_or(rows_ok);
        let grouped = exact
            && hip.chunk_rows() > CHUNK_ROWS
            && hip.kv_window().is_none()
            && hc_ok(&head_hc)
            && ple
                .as_ref()
                .is_none_or(|p| rows_ok(&p.key) && rows_ok(&p.value))
            && layers.iter().flatten().all(|l| {
                (match &l.mixer {
                    Mixer4::Attn(a) => {
                        [&a.q, &a.k, &a.v, &a.o].into_iter().all(rows_ok)
                            && a.index
                                .as_ref()
                                .is_none_or(|i| rows_ok(&i.q_proj) && rows_ok(&i.k_proj))
                    }
                    Mixer4::Linear(x) => [&x.qkv, &x.gate, &x.beta, &x.alpha, &x.out]
                        .into_iter()
                        .all(rows_ok),
                }) && hc_ok(&l.hc_attn)
                    && hc_ok(&l.hc_ffn)
                    && [&l.moe.gate, &l.moe.up, &l.moe.down]
                        .iter()
                        .all(|m| m.grouped_ok())
                    && [
                        &l.moe.router,
                        &l.moe.sh_gate,
                        &l.moe.sh_up,
                        &l.moe.sh_down,
                        &l.moe.sh_gate_inp,
                    ]
                    .into_iter()
                    .all(rows_ok)
            });
        let chunk = if exact {
            {
                // the batched QSA rows (ADR 0051 step 3): the widest selection and the most blocks one row can see
                let qsa = index_hp.map(|(heads, dim, top_k)| {
                    let idxd = ratios.iter().copied().filter(|&r| r > 0);
                    let (rmin, rmax) = idxd.fold((usize::MAX, 1), |(a, b), r| (a.min(r), b.max(r)));
                    (heads, dim, top_k + rmax - 1, rmin.min(rmax).max(1))
                });
                Some(Chunk4::new(
                    &hip,
                    &shape,
                    grouped,
                    h.n_ff,
                    qsa,
                    ple.is_some(),
                )?)
            }
        } else {
            None
        };
        let mut model = Self {
            cpu,
            cpu_state,
            mark: std::sync::Mutex::new(None),
            hip,
            context,
            mask: mask.to_vec(),
            index_hp,
            ratios,
            record_selections: false,
            last_selections: Vec::new(),
            ple,
            ple_hist,
            ple_hp,
            head_hc,
            output,
            theta_scale,
            sections,
            tok,
            tok_kind,
            layers,
            states,
            qsa_calls: 0,
            row_steps: 0,
            work,
            chunk,
            shape,
            hp: h,
            pos: 0,
            residual: None,
            keep_residual: false,
            head_top: None,
            top_out: None,
            phase_ns: [0; 4],
            experts,
            routes,
            placed,
            host_select: false,
            cpu_inflight: None,
            stager: None,
            stage_mib: strata_gguf::switch::number::<usize>("STRATA_PREFILL_STAGE_MIB")
                .unwrap_or(STAGE_MIB),
            cpu_gen: 0,
            window_overlap: strata_gguf::switch::default_on("STRATA_WINDOW_OVERLAP"),
            window_seq: strata_gguf::switch::number("STRATA_WINDOW_SEQ").unwrap_or(8),
            fuse_quant: strata_gguf::switch::default_on("STRATA_FUSE_QUANT"),
            split_shadow: strata_gguf::switch::default_off("STRATA_SPLIT_SHADOW"),
            cpu_early: strata_gguf::switch::default_on("STRATA_CPU_EARLY"),
            route_pub: strata_gguf::switch::default_on("STRATA_ROUTE_PUB"),
            sum_triple: strata_gguf::switch::default_on("STRATA_SUM_TRIPLE"),
            route_pub_launches: 0,
            cpu_experts: crate::cpu_pool::from_env(),
            pool_stats: Arc::default(),
            cpu_spin: crate::cpu_pool::spin_from_env(),
            in_prefill: false,
            count_prompt_routes: strata_gguf::switch::default_off("STRATA_ROUTE_COUNT_PROMPT"),
            dump: None,
            trace: None,
            emu_tau: None,
            debug_fail_cpu_layer: None,
            debug_skew_join_layer: None,
        };
        model.trace = route_trace_from_env(&model);
        if let Some(dir) = std::env::var_os("STRATA_DUMP_ACT") {
            let stride = strata_gguf::switch::number::<usize>("STRATA_DUMP_STRIDE")
                .filter(|&v| v > 0)
                .unwrap_or(2);
            let meta = strata_engine::actdump::Meta {
                n_layer: model.hp.n_layer,
                e: model.shape.e,
                n_ff: model.hp.n_ff,
                used: model.shape.used,
                n_expert: model.shape.experts,
                att_width: model.shape.qdim / 2,
                vdim: model.shape.vdim,
                head_dim: model.hp.head_dim,
                stride,
                layer_kinds: model
                    .cpu
                    .hp
                    .recurrent
                    .iter()
                    .map(|&r| if r { 'L' } else { 'A' })
                    .collect(),
            };
            // A server loads the model again after every idle unload: never truncate an earlier dump, start
            // `DIR/run-<unix seconds>` instead.
            let mut path = std::path::PathBuf::from(&dir);
            if path.join("acts.bin").exists() {
                let t = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs());
                path = path.join(format!("run-{t}"));
            }
            model.dump = Some(
                strata_engine::actdump::ActWriter::create(&path, meta)
                    .map_err(HipError::Invalid)?,
            );
        }
        if let Some(path) = std::env::var_os("STRATA_EMU_UP_TAU") {
            let taus = strata_engine::actdump::read_up_taus(std::path::Path::new(&path))
                .map_err(HipError::Invalid)?;
            if taus.len() != model.hp.n_layer {
                return Err(HipError::Invalid(format!(
                    "STRATA_EMU_UP_TAU has {} thresholds for {} layers",
                    taus.len(),
                    model.hp.n_layer
                )));
            }
            model.emu_tau = Some(taus);
        }
        model.reset()?;
        Ok(model)
    }

    /// The token rows one batched chunk carries (1 without the token-batched path; above 16 only when the grouped expert launch serves
    /// prompt chunks, ADR 0034).
    #[must_use]
    pub fn chunk_capacity(&self) -> usize {
        self.chunk.as_ref().map_or(1, |c| c.cap)
    }

    /// Whether prompts and tokens take the token-batched device path (every matrix has an exact kernel, and for
    /// `qwen4exp` the whole model is on the device).
    #[must_use]
    pub fn token_batched(&self) -> bool {
        self.chunk.is_some()
    }

    expert_resize_methods!(optional, resize_mats);

    /// Unmaps from this process the GGUF pages of the tensors the load copied off the mapping (S19-R172): every tensor of
    /// a device layer and a separate `output.weight`. The load read them through the mapping into device or pinned memory,
    /// and nothing on the host reads them there again, but the mapped pages stayed in the resident set (~10 GiB on the
    /// real Qwen4-35B-A3B pack at a 7 GiB expert cache). The CPU layers' tensors and the token embedding stay mapped: the
    /// host reads them every token. The page cache keeps the pages, so a later read through the mapping (an expert
    /// promoted from the file) refaults them from it. An advice the OS refuses is skipped: the pages only stay mapped.
    ///
    /// Returns the bytes advised.
    pub fn release_host_mappings(&self, set: &GgufSet) -> u64 {
        let device = |name: &str| {
            name.strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .and_then(|(layer, _)| layer.parse::<usize>().ok())
                .is_some_and(|il| self.mask.get(il).copied().unwrap_or(false))
        };
        let names: Vec<String> = set
            .tensor_names()
            .filter(|&n| n == "output.weight" || device(n))
            .map(str::to_owned)
            .collect();
        let mut advised = 0u64;
        for name in names {
            let Some(len) = set.tensor_info(&name).and_then(|t| t.n_bytes().ok()) else {
                continue;
            };
            if len > 0 && set.drop_tensor_range(&name, 0, len).is_ok() {
                advised += len;
            }
        }
        advised
    }

    /// Number of layers on the device.
    #[must_use]
    pub fn device_layers(&self) -> usize {
        self.mask.iter().filter(|&&b| b).count()
    }

    /// The seconds the per-token step spent in `[embed, layers_device, layers_cpu, head]` since the last call, then zero
    /// (S23-R010). `layers_cpu` is each CPU layer's run between the download that waits for the device work before it
    /// and the upload after it; `layers_device` is everything else up to the next readback, including the host
    /// embedding, the PLE and QSA host steps and the device head. `embed` and `head` stay zero on this family.
    pub fn take_phase_secs(&mut self) -> [f64; 4] {
        std::mem::take(&mut self.phase_ns).map(|ns| ns as f64 / 1e9)
    }

    take_expert_stats_fn! {
    /// The routed-expert counts since the last call, then zero (S23-R018); `None` without an expert budget.
    }

    take_route_counts_fn!();

    /// Stages the profile's hottest non-resident experts into the host cache, up to `budget` bytes (see
    /// `expert_place::preload_host`). Nothing without a per-expert placement or with the host cache off.
    ///
    /// # Errors
    /// [`HipError`] on an allocation, copy or upload failure.
    pub fn preload_host_experts(
        &self,
        budget: u64,
    ) -> Result<expert_place::PreloadReport, HipError> {
        let Some(placed) = &self.placed else {
            return Ok(expert_place::PreloadReport::default());
        };
        let mats: Vec<(usize, [&Mat; 3])> = self
            .layers
            .iter()
            .enumerate()
            .filter_map(|(l, layer)| {
                layer
                    .as_ref()
                    .map(|x| (l, [&x.moe.gate, &x.moe.up, &x.moe.down]))
            })
            .collect();
        expert_place::preload_host(&self.hip, placed, &mats, budget)
    }

    /// Gives every routed matrix's host cache `slots` free pinned slots, as far as the host-cache policy grants (S19-R142),
    /// so the first request's misses do not allocate pinned memory while the device works. Returns the slots added over
    /// all matrices (each matrix has its own slots: an expert's three matrices take three).
    ///
    /// # Errors
    /// [`HipError`] when a pinned allocation fails.
    pub fn reserve_host_expert_slots(&self, slots: usize) -> Result<usize, HipError> {
        let mut added = 0;
        for x in self.layers.iter().flatten() {
            for m in [&x.moe.gate, &x.moe.up, &x.moe.down] {
                added += m.reserve_host_free(&self.hip, slots)?;
            }
        }
        Ok(added)
    }

    /// The bytes of the routed matrices' device expert tables (addresses and host-resident bytes) that differ from the host
    /// maps, summed over every layer (0 when they agree). A diagnostic for the ADR 0053 tests: the split kernel reads the
    /// host-resident bytes, so they must follow every publish.
    ///
    /// # Errors
    /// [`HipError`] when a download fails.
    pub fn expert_table_mismatches(&self) -> Result<usize, HipError> {
        let mut bad = 0;
        for x in self.layers.iter().flatten() {
            for m in [&x.moe.gate, &x.moe.up, &x.moe.down] {
                bad += m.table_mismatches(&self.hip)?;
            }
        }
        Ok(bad)
    }

    /// The staged host experts of the routed matrices whose pinned bytes differ from the GGUF's, summed over every layer
    /// (0 when every staged copy is exact). A diagnostic for the swap-pass tests (S19-R162): a staged slot is what the
    /// kernels and the CPU pool read for a host-resident expert.
    ///
    /// # Errors
    /// [`HipError`] when the sync fails or a range is outside its tensor.
    #[doc(hidden)]
    pub fn host_staged_mismatches(&self) -> Result<usize, HipError> {
        self.hip.sync()?;
        let mut bad = 0;
        for x in self.layers.iter().flatten() {
            for m in [&x.moe.gate, &x.moe.up, &x.moe.down] {
                bad += m.host_staged_mismatches()?;
            }
        }
        Ok(bad)
    }

    expert_slots_fn! {
    /// The expert slots of the profile: device layers whose experts are all in video memory, times the experts per
    /// layer. Zero unless counting is on.
    #[must_use]
    }
    /// The model's layer count.
    #[must_use]
    pub fn total_layers(&self) -> usize {
        self.hp.n_layer
    }
    /// The device.
    #[must_use]
    pub fn hip(&self) -> &Hip {
        &self.hip
    }

    /// Whether this model's routed experts use the host LRU cache (Q5).
    #[must_use]
    pub fn host_expert_cache_enabled(&self) -> bool {
        self.hip.host_expert_cache_enabled()
    }
    /// The next position.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Selects the QSA cells on the host (downloads the block scores, the reference path) instead of on the device
    /// (S19-R111). Diagnostic: the two must give the same cells, so the same logits.
    #[doc(hidden)]
    pub fn debug_host_selection(&mut self, on: bool) {
        self.host_select = on;
    }

    /// Starts (or, with `None`, stops) the router trace in `dir` with a size cap, as `STRATA_ROUTE_TRACE` does at load
    /// (test hook: the environment cannot be set from a test).
    pub fn debug_route_trace(&mut self, dir: Option<&std::path::Path>, cap_bytes: u64) {
        self.trace = dir.and_then(|d| open_route_trace(self, d, cap_bytes));
    }

    /// Records the QSA selections of each token (diagnostic; the inference path records nothing by default).
    #[doc(hidden)]
    pub fn debug_record_selections(&mut self, on: bool) {
        self.record_selections = on;
        if !on {
            self.last_selections.clear();
        }
    }

    /// The device QSA selections of the last token (empty unless [`Self::debug_record_selections`] is on).
    #[doc(hidden)]
    #[must_use]
    pub fn debug_last_selections(&self) -> &[Selection4] {
        &self.last_selections
    }

    /// The number of QSA selections this sequence has made on the device (diagnostic).
    #[doc(hidden)]
    #[must_use]
    pub fn debug_qsa_calls(&self) -> usize {
        self.qsa_calls
    }

    /// The token-batched steps (prompt chunks, verify windows, batched single tokens) this model has taken (diagnostic).
    #[doc(hidden)]
    #[must_use]
    pub fn debug_row_steps(&self) -> usize {
        self.row_steps
    }

    /// Test switch (ADR 0060 D3/D6): chooses the early or late CPU spawn site.
    #[doc(hidden)]
    pub fn debug_set_cpu_early(&mut self, on: bool) {
        self.cpu_early = on;
    }

    /// Test switch (ADR 0060 D3/D6): fails the CPU job of `layer` once.
    #[doc(hidden)]
    pub fn debug_fail_cpu_job_at_layer(&mut self, layer: Option<usize>) {
        self.debug_fail_cpu_layer = layer;
    }

    /// Test switch (ADR 0060 D3/D6): makes `layer`'s join wait once for a generation the CPU job never writes.
    #[doc(hidden)]
    pub fn debug_skew_join_want_at_layer(&mut self, layer: Option<usize>) {
        self.debug_skew_join_layer = layer;
    }

    /// Test hook: the join cell's `(flag, error)` words.
    #[doc(hidden)]
    #[must_use]
    pub fn debug_cpu_join_words(&self) -> Option<(u32, u32)> {
        let c = self.chunk.as_ref()?;
        let flag =
            join_cell_word(&c.cpu_cell, self.shape.e, 0).load(std::sync::atomic::Ordering::Acquire);
        let error =
            join_cell_word(&c.cpu_cell, self.shape.e, 1).load(std::sync::atomic::Ordering::Acquire);
        Some((flag, error))
    }

    /// Test hook: sets the join cell's error word.
    #[doc(hidden)]
    pub fn debug_set_cpu_join_error(&mut self, word: u32) -> bool {
        let Some(c) = self.chunk.as_ref() else {
            return false;
        };
        join_cell_word(&c.cpu_cell, self.shape.e, 1)
            .store(word, std::sync::atomic::Ordering::SeqCst);
        true
    }

    /// Test hook: sets the fused route publish's block counter.
    #[doc(hidden)]
    pub fn debug_set_route_done(&mut self, word: u32) -> bool {
        let Some(c) = self.chunk.as_ref() else {
            return false;
        };
        self.hip.upload(&c.route_done, &word.to_le_bytes()).is_ok()
    }

    /// Test hook: reads the fused route publish's block counter.
    #[doc(hidden)]
    #[must_use]
    pub fn debug_route_done(&self) -> Option<u32> {
        let c = self.chunk.as_ref()?;
        let bytes = self.hip.download(&c.route_done, 4).ok()?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    }

    /// Test hook (ADR 0060 D6): makes a stager with the given slot and table sizes.
    #[doc(hidden)]
    pub fn debug_init_stager(&mut self, slot_bytes: usize, table_len: usize) -> bool {
        match crate::expert_stage::ExpertStager::new(&self.hip, slot_bytes, table_len) {
            Ok(st) => {
                self.stager = Some(st);
                true
            }
            Err(_) => false,
        }
    }

    /// Test hook (ADR 0060 D6): fails the stager's next side-stream wait once.
    #[doc(hidden)]
    pub fn debug_fail_stager_sync(&mut self) -> bool {
        let Some(st) = self.stager.as_mut() else {
            return false;
        };
        st.debug_fail_next_sync();
        true
    }

    /// Test hook (ADR 0060 D6): calls the stager's quiesce explicitly.
    #[doc(hidden)]
    pub fn debug_quiesce_stager(&mut self) -> Result<(), HipError> {
        let Some(st) = self.stager.as_mut() else {
            return Err(HipError::Invalid("no expert stager".into()));
        };
        st.quiesce()
    }

    /// Test hook (ADR 0060 D6): stages layer `il` from the model's host caches into a stager, making one if needed.
    #[doc(hidden)]
    pub fn debug_stage_layer(&mut self, il: usize) -> Result<crate::StageCounts, HipError> {
        let table_len = {
            let layer = self
                .layers
                .get(il)
                .and_then(Option::as_ref)
                .ok_or_else(|| HipError::Invalid(format!("no device layer {il}")))?;
            [&layer.moe.gate, &layer.moe.up, &layer.moe.down]
                .iter()
                .map(|m| m.table_len())
                .max()
                .unwrap_or(0)
        };
        if self.stager.is_none() {
            self.stager = Some(crate::expert_stage::ExpertStager::new(
                &self.hip,
                1 << 20,
                table_len,
            )?);
        }
        let layer = self
            .layers
            .get(il)
            .and_then(Option::as_ref)
            .expect("checked above");
        let st = self.stager.as_mut().expect("created above");
        st.stage(
            &self.hip,
            il,
            [&layer.moe.gate, &layer.moe.up, &layer.moe.down],
        )?;
        Ok(st.counts())
    }

    /// Test hook (ADR 0060 D6): distinct pinned source chunks referenced by the stager's pending copies.
    #[doc(hidden)]
    #[must_use]
    pub fn debug_stager_source_chunks(&self) -> usize {
        self.stager
            .as_ref()
            .map_or(0, crate::expert_stage::ExpertStager::source_chunks)
    }

    /// Test hook (ADR 0060 D6): whether a failed wait poisoned the stager.
    #[doc(hidden)]
    #[must_use]
    pub fn debug_stager_poisoned(&self) -> bool {
        self.stager
            .as_ref()
            .is_some_and(crate::expert_stage::ExpertStager::poisoned)
    }

    fn debug_layer_mat(&self, il: usize, m: usize) -> Option<&Mat> {
        let layer = self.layers.get(il)?.as_ref()?;
        Some(match m {
            0 => &layer.moe.gate,
            1 => &layer.moe.up,
            2 => &layer.moe.down,
            _ => return None,
        })
    }

    /// Test hook (ADR 0060 D6): the first staged host-cached expert id of layer `il`'s matrix `m`.
    #[doc(hidden)]
    #[must_use]
    pub fn debug_host_first_staged(&self, il: usize, m: usize) -> Option<usize> {
        let mat = self.debug_layer_mat(il, m)?;
        mat.host_resident().0.first().map(|&(e, _, _)| e)
    }

    /// Test hook (ADR 0060 D6): the pinned bytes of staged expert `id` in layer `il`'s matrix `m`.
    #[doc(hidden)]
    #[must_use]
    pub fn debug_host_staged_bytes(&self, il: usize, m: usize, id: usize) -> Option<Vec<u8>> {
        let mat = self.debug_layer_mat(il, m)?;
        let cache = mat.host_cache()?;
        cache.staged_bytes(id).map(<[u8]>::to_vec)
    }

    /// Test hook (ADR 0060 D6): attempts to ensure host-cache experts of layer `il`, exercising the poisoned check.
    #[doc(hidden)]
    pub fn debug_ensure_host(&self, il: usize, ids: &[usize]) -> Result<(), HipError> {
        let layer = self
            .layers
            .get(il)
            .and_then(Option::as_ref)
            .ok_or_else(|| HipError::Invalid(format!("no device layer {il}")))?;
        for mat in [&layer.moe.gate, &layer.moe.up, &layer.moe.down] {
            mat.ensure_host(&self.hip, ids, ids)?;
        }
        Ok(())
    }

    /// Test hook (ADR 0060 D6): attempts to release a staged slot, exercising the poisoned check.
    #[doc(hidden)]
    pub fn debug_release_host_expert(
        &self,
        il: usize,
        m: usize,
        id: usize,
    ) -> Result<(), HipError> {
        let mat = self
            .debug_layer_mat(il, m)
            .ok_or_else(|| HipError::Invalid(format!("no matrix {m} of layer {il}")))?;
        let mut cache = mat
            .host_cache()
            .ok_or_else(|| HipError::Invalid(format!("no host cache on layer {il} matrix {m}")))?;
        cache.release_expert(id)
    }

    /// Forgets the rollback point: the sequence it belongs to is gone.
    fn drop_mark(&mut self) {
        let mark = self.mark.get_mut();
        if let Some(m) = mark.unwrap_or_else(std::sync::PoisonError::into_inner) {
            m.valid = false;
        }
    }

    /// Resets the sequence, including the CPU-pool recovery state (ADR 0060 D3/D6): waits for the old CPU job and
    /// stream, then clears the join cell (flag and error), the fused-route block counter and the CPU generation so a
    /// later step can succeed after a failed one.
    ///
    /// # Errors
    /// [`HipError::Hip`] when the quiesce or a zeroing launch fails. The sequence must then be reloaded: `hipMalloc` does
    /// not promise zeroed memory, and the next token would read whatever the allocation held.
    pub fn reset(&mut self) -> Result<(), HipError> {
        // Wait for the old CPU job (a failed/timed-out join may have left it running) and for the old join kernel,
        // which may still read or write the join cell and the route counter, before clearing them.
        drop(self.cpu_inflight.take());
        if let Some(st) = self.stager.as_mut() {
            st.quiesce()?;
        }
        self.hip.sync()?;
        if let Some(c) = self.chunk.as_ref() {
            reset_cpu_join_cell(&c.cpu_cell, self.shape.e);
            self.hip.fill_zero(&c.route_done, 1)?;
        }
        self.cpu_gen = 0;
        self.pos = 0;
        self.drop_mark();
        self.qsa_calls = 0;
        self.last_selections.clear();
        self.cpu_state = self.cpu.new_state_with(self.hip.kv_format());
        if let Some(hist) = &self.ple_hist {
            let p = self.ple_hp.as_ref().expect("PLE hp");
            self.hip
                .fill_zero(hist, p.history_len(self.shape.hc, self.shape.e))?;
        }
        for s in self.states.iter().flatten() {
            match s {
                State4::Linear(g) => {
                    self.hip.fill_zero(&g.conv, self.hp.linear().window_len())?;
                    self.hip.fill_zero(&g.s, self.hp.linear().state_len())?;
                }
                State4::Attn(_) => {}
            }
        }
        Ok(())
    }

    /// Whether `STRATA_EMU_UP_TAU` is on for this model.
    #[must_use]
    pub fn emu_up_tau_active(&self) -> bool {
        self.emu_tau.is_some()
    }

    /// Runs one token.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; [`HipError::Hip`] on a fault.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        if self.chunk_ok(1) {
            return self.step_rows(&[token], true);
        }
        if self.dump.is_some() || self.emu_tau.is_some() {
            return Err(HipError::Unsupported(
                "STRATA_DUMP_ACT and STRATA_EMU_UP_TAU cover the batched path only; this token needs the one-token path"
                    .into(),
            ));
        }
        self.step(token, true)
    }

    /// Runs one token and returns the first `k` candidates of its logits (S05-R014: the sampler's selection order, `k`
    /// at most 64) instead of the row; the row stays on the device until the next pass, readable with
    /// [`Self::last_logits`]. A non-finite logit is named in `first_bad`.
    ///
    /// # Errors
    /// As [`Self::forward`]; [`HipError::Invalid`] for `k` outside 1..=64.
    pub fn forward_top(&mut self, token: u32, k: usize) -> Result<LogitsTop, HipError> {
        if k == 0 || k > 64 {
            return Err(HipError::Invalid(format!("top-K of {k} candidates")));
        }
        self.head_top = Some(k);
        self.top_out = None;
        let r = self.forward(token);
        self.head_top = None;
        r?;
        self.top_out.take().ok_or_else(|| {
            HipError::Unsupported("this token's head did not read its candidates".into())
        })
    }

    /// The vocabulary size (the logits row's length).
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.shape.vocab
    }

    /// The logits row of the last single-token head (after [`Self::forward_top`]), read from the device. Valid only
    /// until the next pass: every pass reuses the buffer (the router's scratch too).
    ///
    /// # Errors
    /// [`HipError::Hip`] on a copy failure.
    pub fn last_logits(&self) -> Result<Vec<f32>, HipError> {
        let w = &self.work;
        self.hip
            .download_f32_pinned(&w.logits, self.shape.vocab, &w.logits_host)
    }

    /// Runs one token and returns its logits with the residual stream after the last layer (`hc * e` values), which an
    /// MTP draft head pairs with the token ids (S06-R015).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn forward_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), HipError> {
        self.window_residual(&[token])
    }

    /// Runs `tokens` as one verify window and returns the logits after every token with the residual stream of every
    /// token (`hc * e` values each), row after row: the batched twin of [`Self::forward_residual`] (a window of n
    /// tokens is one chunk step, not n one-token steps). A chunk the batched path cannot take falls back to one token
    /// at a time.
    ///
    /// # Errors
    /// As [`Self::forward`]; a window larger than the engine's chunk capacity is [`HipError::Unsupported`].
    pub fn window_residual(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, Vec<f32>), HipError> {
        if tokens.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if self.chunk_ok(tokens.len()) {
            self.keep_residual = true;
            self.residual = None;
            let r = self.step_rows(tokens, true);
            self.keep_residual = false;
            let logits = r?;
            return Ok((logits, self.residual.take().unwrap_or_default()));
        }
        let (mut rows, mut residuals) = (Vec::new(), Vec::new());
        for &t in tokens {
            self.keep_residual = true;
            let r = self.step(t, true);
            self.keep_residual = false;
            rows.extend(r?);
            residuals.extend(self.residual.take().unwrap_or_default());
        }
        Ok((rows, residuals))
    }

    /// Reads `tokens` like [`Self::prefill`] (no logits) and returns the residual stream of every token (`hc * e` values
    /// each), row after row: the MTP draft head's prompt input, taken in chunks instead of one token at a time.
    ///
    /// # Errors
    /// As [`Self::prefill`].
    pub fn prefill_residual(&mut self, tokens: &[u32]) -> Result<Vec<f32>, HipError> {
        whole_model::check_prompt(tokens, self.pos, self.context, self.shape.vocab)?;
        let mut out = Vec::with_capacity(tokens.len() * self.shape.hc * self.shape.e);
        let mut rest = tokens;
        while !rest.is_empty() {
            let cap = self.chunk.as_ref().map_or(1, |c| c.cap);
            let take = rest.len().min(cap);
            if take > 1 && self.chunk_ok(take) {
                self.keep_residual = true;
                self.residual = None;
                let r = self.step_rows(&rest[..take], false);
                self.keep_residual = false;
                r?;
                out.extend(self.residual.take().unwrap_or_default());
                rest = &rest[take..];
            } else {
                let (_, res) = self.window_residual(&rest[..1])?;
                out.extend(res);
                rest = &rest[1..];
            }
        }
        Ok(out)
    }

    /// Reads `tokens` into the sequence without computing logits (prompt prefill: the hyper-connection head and the
    /// output matvec are skipped; the state ends exactly as after [`Self::forward`] on each token).
    ///
    /// The chunk is checked before anything is written.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a chunk that does not fit the context; a device fault.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        self.in_prefill = true;
        let r = self.prefill_chunks(tokens);
        self.in_prefill = false;
        r
    }

    /// Whether the prompt's routing counts toward the placement (default off: the counts rank decode routing, which is
    /// what the experts' cache serves; `STRATA_ROUTE_COUNT_PROMPT=1` restores the old behaviour).
    pub fn set_count_prompt_routes(&mut self, on: bool) {
        self.count_prompt_routes = on;
    }

    fn prefill_chunks(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        whole_model::check_prompt(tokens, self.pos, self.context, self.shape.vocab)?;
        let mut rest = tokens;
        while !rest.is_empty() {
            let cap = self.chunk.as_ref().map_or(1, |c| c.cap);
            // a chunk may cross the indexer windows (S19-R123): each indexed layer splits its attention rows there
            let take = rest.len().min(cap);
            if take > 1 && self.chunk_ok(take) {
                self.step_rows(&rest[..take], false)?;
                rest = &rest[take..];
            } else if self.chunk_ok(1) {
                // past the indexer window one token still takes the chunk step (batched FFN, device selection)
                self.step_rows(&rest[..1], false)?;
                rest = &rest[1..];
            } else {
                self.step(rest[0], false)?;
                rest = &rest[1..];
            }
        }
        Ok(())
    }

    /// Runs `tokens` and returns the logits after every token, row after row (a verify window, S19-R115).
    ///
    /// # Errors
    /// As [`Self::forward`]; a window larger than the engine's chunk capacity is [`HipError::Unsupported`].
    pub fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, HipError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.step_rows(tokens, true)
    }

    fn check_stager_usable(&self) -> Result<(), HipError> {
        if let Some(st) = self.stager.as_ref() {
            st.check_usable()?;
        }
        Ok(())
    }

    fn step(&mut self, token: u32, want_logits: bool) -> Result<Vec<f32>, HipError> {
        self.check_stager_usable()?;
        if self.dump.is_some() || self.emu_tau.is_some() {
            return Err(HipError::Unsupported(
                "STRATA_DUMP_ACT and STRATA_EMU_UP_TAU cover the batched path only".into(),
            ));
        }
        let s = &self.shape;
        whole_model::check_prompt(&[token], self.pos, self.context, s.vocab)?;
        self.experts.note_rows(1);
        let pos = self.pos;
        self.last_selections.clear();
        // the start of the current device run (S23-R010): it ends at the next readback
        let t0 = std::time::Instant::now();
        let mut seg = t0;
        let hip = &self.hip;
        let w = &mut self.work;
        // start the stream: a device layer 0 repeats the host gather, otherwise the CPU embed runs
        if self.mask[0] {
            let row = embed_rows((self.tok_kind, self.tok), s.e, &[token], None)?;
            hip.upload_f32(&w.x, &row)?;
            hip.repeat(&w.x, s.e, s.hc, &w.res)?;
        } else {
            let res = self
                .cpu
                .embed(&mut self.cpu_state, token, None)
                .map_err(model_error)?;
            hip.upload_f32(&w.res, &res)?;
        }
        self.cpu_state.pos = pos as u32;
        for il in 0..self.hp.n_layer {
            if let (Some(ple), Some(hist), Some(ph)) = (&self.ple, &self.ple_hist, &self.ple_hp)
                && ph.layer == il
                && let Some(emb) = self.cpu.ple_embedding_for(&self.cpu_state, token)
            {
                hip.upload_f32(&w.x, &emb)?;
                ple_block(hip, ple, ph, w, s, hist, self.hp.eps)?;
            }
            if self.mask[il] {
                let layer = self.layers[il].as_ref().expect("device layer weights");
                device_layer(
                    hip,
                    layer,
                    &mut self.states[il],
                    w,
                    s,
                    &self.hp,
                    index_geom(self.index_hp, &self.ratios, il),
                    &mut self.qsa_calls,
                    self.record_selections,
                    self.host_select,
                    &mut self.last_selections,
                    il,
                    pos,
                    self.theta_scale,
                    self.sections.as_ref(),
                    self.routes.as_ref(),
                )?;
            } else {
                // the download waits for the queued device work: up to here is the device run
                let mut res = hip.download_f32(&w.res, s.hc * s.e)?;
                let t_dev = std::time::Instant::now();
                self.cpu
                    .forward_layers(&mut self.cpu_state, &mut res, il..il + 1, token, None)
                    .map_err(model_error)?;
                hip.upload_f32(&w.res, &res)?;
                let t_cpu = std::time::Instant::now();
                self.phase_ns[1] += (t_dev - seg).as_nanos() as u64;
                self.phase_ns[2] += (t_cpu - t_dev).as_nanos() as u64;
                seg = t_cpu;
            }
        }
        if !want_logits {
            self.cpu.advance(&mut self.cpu_state, token);
            self.pos += 1;
            return Ok(Vec::new());
        }
        if self.keep_residual {
            self.residual = Some(hip.download_f32(&w.res, s.hc * s.e)?);
            let now = std::time::Instant::now();
            self.phase_ns[1] += (now - seg).as_nanos() as u64;
            seg = now;
        }
        // the hyper-connection head on the device
        hc_mix(hip, &self.head_hc, w, s, self.hp.eps)?;
        hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        self.output.matvec(hip, None, &w.hc_cur, q8, &w.logits)?;
        let logits = match self.head_top {
            Some(k) => {
                self.top_out = Some(hip.logits_topk_read(
                    &w.logits,
                    s.vocab,
                    k,
                    &w.topk_scratch,
                    &w.topk_out,
                )?);
                Vec::new()
            }
            None => hip.download_f32(&w.logits, s.vocab)?,
        };
        // the device head and the trailing device layers end at this readback
        self.phase_ns[1] += seg.elapsed().as_nanos() as u64;
        self.cpu.advance(&mut self.cpu_state, token);
        self.pos += 1;
        Ok(logits)
    }
}

/// The indexer of layer `il`: the file's heads, key length and budget with the layer's own ratio. The blocks of an unindexed layer
/// count as one cell each; nothing reads them.
fn index_geom(
    index: Option<(usize, usize, usize)>,
    ratios: &[usize],
    il: usize,
) -> strata_engine::qsa::IndexHp {
    let (n_head, dim, top_k) = index.unwrap_or((0, 0, 0));
    strata_engine::qsa::IndexHp {
        n_head,
        dim,
        top_k,
        ratio: ratios.get(il).copied().unwrap_or(0).max(1),
    }
}

/// One device layer.
#[allow(clippy::too_many_arguments)]
fn device_layer(
    hip: &Hip,
    layer: &Layer4,
    state: &mut Option<State4>,
    w: &mut Work4,
    s: &Shape4,
    hp: &Hp4,
    geom: strata_engine::qsa::IndexHp,
    qsa_calls: &mut usize,
    record: bool,
    host_select: bool,
    last_selections: &mut Vec<Selection4>,
    il: usize,
    pos: usize,
    theta_scale: f32,
    sections: Option<&Buffer>,
    routes: Option<&RouteCounts>,
) -> Result<(), HipError> {
    // hyper-connection read
    hc_mix(hip, &layer.hc_attn, w, s, hp.eps)?;
    hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
    match &layer.mixer {
        Mixer4::Attn(a) => {
            // QSA: the indexer projections, pooling, norm/rope and block scores run on the device, and the cell set is
            // chosen there too (`Hip::qsa_select`, S19-R111: the CPU's order, no readback). The host reference path
            // (`host_select`) downloads the scores and runs `strata_engine::qsa::selection` over them instead.
            let (heads, dim, ratio, width) = (geom.n_head, geom.dim, geom.ratio, geom.width());
            let n_cells = pos + 1;
            let (cells_arg, n_sel) = if let Some(idx) = &a.index {
                let q8 = Some((&w.q8d, &w.q8s));
                idx.k_proj.matvec(hip, None, &w.hc_cur, q8, &w.idx_k)?;
                hip.indexer_append(&idx.raw, &w.idx_k, pos, dim)?;
                // the block this token completes, if any (S19-R122)
                hip.indexer_pool_chunk(
                    &idx.raw,
                    &idx.pooled,
                    pos,
                    1,
                    ratio,
                    dim,
                    &idx.k_norm,
                    hp.n_rot,
                    hp.eps,
                    theta_scale,
                )?;
                if n_cells > width {
                    idx.q_proj.matvec(hip, None, &w.hc_cur, q8, &w.idx_q)?;
                    hip.qk_norm_rope(
                        &w.idx_q,
                        &idx.q_norm,
                        heads,
                        dim,
                        hp.n_rot,
                        hp.eps,
                        pos as u32,
                        theta_scale,
                        sections,
                        &w.idx_qn,
                    )?;
                    let n_blocks = geom.blocks(n_cells);
                    hip.indexer_scores(&w.idx_qn, &idx.pooled, n_blocks, heads, dim, &idx.scores)?;
                    let n_sel = if host_select {
                        let scores = hip.download_f32(&idx.scores, n_blocks)?;
                        let cells = strata_engine::qsa::selection(&scores, n_cells, ratio, width);
                        if cells.len() * 4 > w.cells.bytes {
                            return Err(HipError::Invalid(
                                "QSA cell set outside the buffer".into(),
                            ));
                        }
                        let mut bytes = Vec::with_capacity(cells.len() * 4);
                        for &cell in &cells {
                            bytes.extend_from_slice(&(cell as i32).to_le_bytes());
                        }
                        hip.upload(&w.cells, &bytes)?;
                        cells.len()
                    } else {
                        hip.qsa_select(&idx.scores, &w.cells, n_cells, ratio, width)?
                    };
                    *qsa_calls += 1;
                    if record {
                        let scores = hip.download_f32(&idx.scores, n_blocks)?;
                        let bytes = hip.download(&w.cells, n_sel * 4)?;
                        let cells: Vec<usize> = bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize)
                            .collect();
                        last_selections.push(Selection4 {
                            layer: il,
                            pos,
                            cur: hip.download_f32(&w.hc_cur, s.e)?,
                            cells,
                            scores,
                        });
                    }
                    (Some(&w.cells), n_sel)
                } else {
                    (None, n_cells)
                }
            } else {
                (None, n_cells)
            };
            let q8 = Some((&w.q8d, &w.q8s));
            a.q.matvec(hip, None, &w.hc_cur, q8, &w.qfull)?;
            a.k.matvec(hip, None, &w.hc_cur, q8, &w.kraw)?;
            a.v.matvec(hip, None, &w.hc_cur, q8, &w.vraw)?;
            hip.split_qgate(&w.qfull, &w.q, &w.gate_a, hp.n_head, hp.head_dim)?;
            hip.qk_norm_rope(
                &w.q,
                &a.q_norm,
                hp.n_head,
                hp.head_dim,
                hp.n_rot,
                hp.eps,
                pos as u32,
                theta_scale,
                sections,
                &w.q,
            )?;
            hip.qk_norm_rope(
                &w.kraw,
                &a.k_norm,
                hp.n_head_kv,
                hp.head_dim,
                hp.n_rot,
                hp.eps,
                pos as u32,
                theta_scale,
                sections,
                &w.k,
            )?;
            let State4::Attn(cache) = state.as_ref().expect("attention state") else {
                return Err(HipError::Invalid("attention state kind".into()));
            };
            hip.kv_append(
                &w.k,
                &w.vraw,
                &cache.k,
                &cache.v,
                hp.n_head_kv,
                hp.head_dim,
                pos,
            )?;
            // SAFETY: `cells_arg` is `None`, or the `n_sel` cells written to `w.cells` by `qsa_select` (or the engine's
            // `qsa::selection` uploaded under the same size check) over `n_cells = pos + 1`; the cache holds `context`
            // cells with `pos < context`. The wrapper checks the other lengths.
            unsafe {
                hip.attention(
                    &w.q,
                    &cache.k,
                    &cache.v,
                    Some(&w.gate_a),
                    cells_arg,
                    n_sel,
                    hp.n_head,
                    hp.n_head_kv,
                    hp.head_dim,
                    &w.scores,
                    &w.att,
                )?;
            }
            hip.quantize_q8_0(&w.att, &w.q8d, &w.q8s, s.qdim / 2)?;
            a.o.matvec(hip, None, &w.att, q8, &w.block)?;
        }
        Mixer4::Linear(l) => {
            let q8 = Some((&w.q8d, &w.q8s));
            l.qkv.matvec(hip, None, &w.hc_cur, q8, &w.qkv)?;
            l.gate.matvec(hip, None, &w.hc_cur, q8, &w.z)?;
            l.beta.matvec(hip, None, &w.hc_cur, q8, &w.beta_raw)?;
            l.alpha.matvec(hip, None, &w.hc_cur, q8, &w.alpha_raw)?;
            let braw = hip.download_f32(&w.beta_raw, hp.n_v)?;
            let araw = hip.download_f32(&w.alpha_raw, hp.n_v)?;
            let (dt, aa) = (&l.dt_bias, &l.a);
            let mut beta = vec![0f32; hp.n_v];
            let mut g = vec![0f32; hp.n_v];
            for h in 0..hp.n_v {
                beta[h] = 1.0 / (1.0 + (-braw[h]).exp());
                let x = araw[h] + dt[h];
                let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                g[h] = sp * aa[h];
            }
            hip.upload_f32(&w.beta, &beta)?;
            hip.upload_f32(&w.g, &g)?;
            let State4::Linear(st) = state.as_ref().expect("linear state") else {
                return Err(HipError::Invalid("linear state kind".into()));
            };
            hip.gdn_conv(
                &st.conv,
                &w.qkv,
                &l.conv_w,
                &w.conv_out,
                s.conv_dim,
                hp.conv_kernel,
            )?;
            let key = hp.n_k * hp.ssm_head;
            hip.gdn_l2_at(&w.conv_out, 0, hp.n_k, hp.ssm_head, hp.eps)?;
            hip.gdn_l2_at(&w.conv_out, key * 4, hp.n_k, hp.ssm_head, hp.eps)?;
            let scale = 1.0 / (hp.ssm_head as f32).sqrt();
            hip.gdn_scale_at(&w.conv_out, 0, key, scale)?;
            hip.gdn_delta_at(
                &st.s,
                &w.conv_out,
                0,
                key * 4,
                2 * key * 4,
                &w.g,
                &w.beta,
                &w.delta,
                hp.n_v,
                hp.n_k,
                hp.ssm_head,
            )?;
            hip.gdn_norm_gate(
                &w.delta,
                &w.z,
                &l.norm,
                hp.eps,
                hp.n_v,
                hp.ssm_head,
                true,
                &w.normed,
            )?;
            hip.quantize_q8_0(&w.normed, &w.q8d, &w.q8s, s.vdim)?;
            l.out.matvec(hip, None, &w.normed, q8, &w.block)?;
        }
    }
    hip.hc_combine(&w.res, &w.block, &w.hc_inject, s.e, s.hc)?;
    // FFN half
    hc_mix(hip, &layer.hc_ffn, w, s, hp.eps)?;
    hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
    moe4(
        hip,
        &layer.moe,
        w,
        s,
        hp.n_ff,
        hp.n_sh,
        hp.n_used,
        routes.map(|r| (r, il)),
    )?;
    hip.hc_combine(&w.res, &w.ffn, &w.hc_inject, s.e, s.hc)?;
    Ok(())
}

/// The PLE block: key/value projections, the per-stream gate, the dilated conv and the stream add.
fn ple_block(
    hip: &Hip,
    ple: &Ple4,
    ph: &PleHp,
    w: &mut Work4,
    s: &Shape4,
    hist: &Buffer,
    eps: f32,
) -> Result<(), HipError> {
    hip.quantize_q8_0(&w.x, &w.q8d, &w.q8s, s.e)?;
    let q8 = Some((&w.q8d, &w.q8s));
    ple.key.matvec(hip, None, &w.x, q8, &w.ple_key)?;
    ple.value.matvec(hip, None, &w.x, q8, &w.ple_value)?;
    hip.hc_norm(&w.ple_key, &ple.norm_key, s.e, s.hc, eps, &w.ple_gated)?;
    hip.hc_norm(&w.res, &ple.norm_query, s.e, s.hc, eps, &w.ple_query)?;
    let scale = 1.0 / (s.e as f32).sqrt();
    hip.ple_gates(&w.ple_gated, &w.ple_query, s.e, s.hc, scale, &w.ple_gates)?;
    hip.ple_gated(&w.ple_value, &w.ple_gates, s.e, s.hc, &w.ple_gated)?;
    hip.hc_norm(&w.ple_gated, &ple.norm_conv, s.e, s.hc, eps, &w.ple_norm)?;
    hip.ple_conv(
        hist,
        &w.ple_norm,
        &ple.conv_w,
        &w.ple_conv,
        s.hc * s.e,
        ph.conv_kernel,
        ph.ngram,
    )?;
    hip.ple_add(&w.res, &w.ple_gated, &w.ple_conv, s.hc * s.e)?;
    Ok(())
}

/// The hyper-connection read: norm, bottleneck, gate, sum, inject.
fn hc_mix(hip: &Hip, hc: &Hc4, w: &mut Work4, s: &Shape4, eps: f32) -> Result<(), HipError> {
    hip.hc_norm(&w.res, &hc.norm, s.e, s.hc, eps, &w.xn)?;
    hip.quantize_q8_0(&w.xn, &w.q8d, &w.q8s, s.hc * s.e)?;
    let q8 = Some((&w.q8d, &w.q8s));
    hc.down.matvec(hip, None, &w.xn, q8, &w.hc_lo)?;
    hip.silu_scale(&w.hc_lo, s.rank, 1.0 / s.hc as f32)?;
    // the up projection is 16-bit in every known pack, so a rank that is not a whole Q8_0 block is fine there
    if s.rank.is_multiple_of(32) {
        hip.quantize_q8_0(&w.hc_lo, &w.q8d, &w.q8s, s.rank)?;
    }
    let q8 = Some((&w.q8d, &w.q8s));
    hc.up.matvec(hip, None, &w.hc_lo, q8, &w.hc_gate)?;
    hip.hc_sum(&w.xn, &w.hc_gate, s.e, s.hc, &w.hc_cur)?;
    if let Some(inj) = &hc.inject {
        hip.quantize_q8_0(&w.xn, &w.q8d, &w.q8s, s.hc * s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        inj.matvec(hip, None, &w.xn, q8, &w.hc_inject)?;
    } else {
        hip.fill_zero(&w.hc_inject, s.hc)?;
    }
    Ok(())
}

/// Whether one Q8_1 row of width `e` can serve all of `mats` (each a plain native matrix reading `e` inputs).
fn share_q81(mats: &[&Mat], e: usize) -> bool {
    e.is_multiple_of(32) && mats.iter().all(|m| m.fast_q81_ok() && m.cols() == e)
}

/// Runs `f` with the launches it makes marked as any-order (no stream barrier before them; see [`Hip::any_order`]), and
/// clears the mark afterwards, also on an error. Use it only for the second and later members of a group of independent
/// launches whose inputs were all produced before the group's first launch.
fn any_order_group<T>(hip: &Hip, f: impl FnOnce() -> Result<T, HipError>) -> Result<T, HipError> {
    hip.any_order(true);
    let r = f();
    hip.any_order(false);
    r
}

/// The shared expert of `n` token rows into the given scratch: `out.0` is its FFN output, `out.1` the gate scalar the
/// caller applies with `axpy_silu_gate`. `bufs` is (gate, up, Q8_0 scratch of the inner activation).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn shared_expert(
    hip: &Hip,
    moe: &Moe35,
    hc_cur: &Buffer,
    a8: Option<(&Buffer, &Buffer)>,
    bufs: (&Buffer, &Buffer, (&Buffer, &Buffer)),
    (q81, q81_ready, fuse_pair): (&Buffer, bool, bool),
    out: (&Buffer, Option<&Buffer>),
    n_sh: usize,
    n: usize,
) -> Result<(), HipError> {
    let (gate, up, (q8d, q8s)) = bufs;
    let e = moe.sh_gate.cols();
    if n == 1 && share_q81(&[&moe.sh_gate, &moe.sh_up], e) {
        if !q81_ready {
            hip.quantize_q8_1_native(hc_cur, q81, e)?;
        }
        if fuse_pair && moe.sh_gate.pairs_pre_q81(&moe.sh_up) {
            if q81_ready {
                // the Q8_1 row was made before the launches queued ahead of this pair (the router chain): no barrier needed
                any_order_group(hip, || {
                    moe.sh_gate
                        .matvec_pre_q81_pair(&moe.sh_up, hip, q81, gate, up)
                })?;
            } else {
                moe.sh_gate
                    .matvec_pre_q81_pair(&moe.sh_up, hip, q81, gate, up)?;
            }
        } else {
            moe.sh_gate.matvec_pre_q81(hip, q81, gate)?;
            moe.sh_up.matvec_pre_q81(hip, q81, up)?;
        }
    } else {
        // gate and up read one fp16 copy of the rows (S19-R127)
        let _share = hip.gemm_share_input(hc_cur, n * e);
        moe.sh_gate.matvec_rows(hip, None, hc_cur, a8, gate, n)?;
        moe.sh_up.matvec_rows(hip, None, hc_cur, a8, up, n)?;
    }
    let down_q8 = moe.sh_down.needs_q8_0_input();
    if n == 1 && !down_q8 && n_sh.is_multiple_of(32) && share_q81(&[&moe.sh_down], n_sh) {
        // silu(gate) * up straight into the Q8_1 row the native down matvec reads (the input row in `q81` is spent)
        hip.silu_mul_quantize_q8_1(gate, up, q81, n_sh)?;
        moe.sh_down.matvec_pre_q81(hip, q81, out.0)?;
    } else {
        if down_q8 && n_sh.is_multiple_of(8) && (n * n_sh).is_multiple_of(32) {
            hip.silu_mul_quant(gate, up, n * n_sh, q8d, q8s)?;
        } else {
            silu_mul_rows(hip, gate, up, n_sh, n)?;
            if down_q8 {
                hip.quantize_q8_0(gate, q8d, q8s, n * n_sh)?;
            }
        }
        moe.sh_down
            .matvec_rows(hip, None, gate, Some((q8d, q8s)), out.0, n)?;
    }
    // `None`: the caller's fused route publish computed the gate scalar (S19-R138)
    let Some(scalar) = out.1 else {
        return Ok(());
    };
    if n == 1 && q81_ready && !moe.sh_gate_inp.needs_q8_0_input() && !moe.sh_gate_inp.wants_q8_k() {
        // a float matvec on the layer input made before the chain above: independent of it
        any_order_group(hip, || {
            moe.sh_gate_inp
                .matvec_rows(hip, None, hc_cur, a8, scalar, n)
        })
    } else {
        moe.sh_gate_inp
            .matvec_rows(hip, None, hc_cur, a8, scalar, n)
    }
}

/// ADR 0053 step 1c: the device's CPU/device split of this layer must equal the host's `slots` (and carry the same ids and
/// weights); a disagreement is an error. Runs on the stream after the table publish, so the host-resident bytes are current.
#[allow(clippy::too_many_arguments)]
fn shadow_split(
    hip: &Hip,
    moe: &Moe35,
    c: &Chunk4,
    ids: &[usize],
    w: &[f32],
    slots: &[usize],
    k: usize,
    used: usize,
) -> Result<(), HipError> {
    let Some(table) = moe.gate.split_table() else {
        return Ok(());
    };
    if used > 16 {
        return Ok(());
    }
    // SAFETY: `c.ids` holds `used` ids the router chose over `s.experts`, and `split_table` returns the matrix's
    // `n_expert`-entry table bytes after `n_expert * 8` address bytes, so `host_bits[id]` is in range for every id.
    // `used <= 16` was checked above and the wrapper checks the other buffer lengths.
    unsafe {
        hip.expert_split(&c.ids, &c.wts, table, k, used, &c.split_out)?;
    }
    let words = hip.download_i32(&c.split_out, 2 + 5 * used)?;
    let keep: Vec<usize> = (0..used).filter(|s| !slots.contains(s)).collect();
    let bad = |what: &str| {
        HipError::Invalid(format!(
            "device expert split disagrees with the host: {what}"
        ))
    };
    if words[0] as usize != keep.len() || words[1] as usize != slots.len() {
        return Err(bad("counts"));
    }
    let at = |list: usize, i: usize| words[2 + list * used + i];
    for (i, &sl) in keep.iter().enumerate() {
        if at(0, i) as usize != ids[sl] || at(2, i) as u32 != w[sl].to_bits() {
            return Err(bad("keep list"));
        }
    }
    for (i, &sl) in slots.iter().enumerate() {
        if at(1, i) as usize != ids[sl]
            || at(3, i) as u32 != w[sl].to_bits()
            || at(4, i) as usize != sl
        {
            return Err(bad("cpu list"));
        }
    }
    Ok(())
}

/// The MoE half, duplicated from `model35`'s shape (the work buffers are structurally identical).
#[allow(clippy::too_many_arguments)]
fn moe4(
    hip: &Hip,
    moe: &Moe35,
    w: &mut Work4,
    s: &Shape4,
    n_ff: usize,
    n_sh: usize,
    used: usize,
    route: Option<(&RouteCounts, usize)>,
) -> Result<(), HipError> {
    let q8 = Some((&w.q8d, &w.q8s));
    moe.router.matvec(hip, None, &w.hc_cur, q8, &w.logits)?;
    hip.router(&w.logits, s.experts, used, true, &w.probs, &w.ids, &w.wts)?;
    if let Some((r, il)) = route {
        r.note(hip, il, &w.ids, 1, used)?;
    }
    let ids = hip.download_i32(&w.ids, used)?;
    let wts = hip.download_f32(&w.wts, used)?;
    hip.fill_zero(&w.ffn, s.e)?;
    for (&expert, &weight) in ids.iter().zip(&wts) {
        let expert = shapes::expert_index(expert, s.experts)?;
        hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
        moe.gate.matvec(hip, Some(expert), &w.hc_cur, q8, &w.gate)?;
        moe.up.matvec(hip, Some(expert), &w.hc_cur, q8, &w.up)?;
        hip.silu_mul(&w.gate, &w.up, n_ff)?;
        hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, n_ff)?;
        moe.down.matvec(hip, Some(expert), &w.gate, q8, &w.tmp)?;
        hip.axpy_weight(&w.ffn, &w.tmp, weight, s.e)?;
    }
    hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
    moe.sh_gate.matvec(hip, None, &w.hc_cur, q8, &w.gate)?;
    moe.sh_up.matvec(hip, None, &w.hc_cur, q8, &w.up)?;
    hip.silu_mul(&w.gate, &w.up, n_sh)?;
    hip.quantize_q8_0(&w.gate, &w.q8d, &w.q8s, n_sh)?;
    moe.sh_down.matvec(hip, None, &w.gate, q8, &w.tmp)?;
    moe.sh_gate_inp
        .matvec(hip, None, &w.hc_cur, q8, &w.scalar)?;
    hip.axpy_silu_gate(&w.ffn, &w.tmp, &w.scalar, s.e, 1)?;
    Ok(())
}

/// A rollback point on the device: copies of every recurrent buffer (`conv`, `s`, the PLE history) and the position the
/// sequence was at. KV cells past the position are ignored, so they need no copy.
struct Mark4 {
    /// Shadow `(conv, s)` per layer (`None` for an attention layer).
    layers: Vec<Option<(Buffer, Buffer)>>,
    ple_hist: Option<Buffer>,
    /// Whether the shadows hold a state (set by [`HipQwen4::mark`]).
    valid: bool,
    pos: usize,
    cpu_pos: u32,
    prev: Vec<i64>,
}

/// A `qwen4exp` model on the HIP device with the PLE layer on the CPU.
pub struct HipQwen4<'a> {
    /// The CPU pool's job in flight; first, so it drops (and waits for the worker) before the data it reads.
    cpu_inflight: Option<crate::cpu_pool::Inflight>,
    /// The prompt-chunk expert staging (S19-R121), made at the first chunk that uses it; early, so it drops (and waits
    /// for its copies, which read the host caches' pinned slots) before the layers.
    stager: Option<crate::expert_stage::ExpertStager>,
    /// The staging scratch of both slots in MiB (`STRATA_PREFILL_STAGE_MIB`, default 0 = off).
    stage_mib: usize,
    cpu_gen: u32,
    /// Verify windows of up to this many tokens run their routed experts token by token through the one-token path
    /// (`STRATA_WINDOW_SEQ`, 0 = the grouped kernels).
    window_seq: usize,
    /// Verify windows read their routed ids back while the shared expert runs (`STRATA_WINDOW_OVERLAP`, default on).
    window_overlap: bool,
    /// One launch for the decode FFN input quantisations (`STRATA_FUSE_QUANT`, on unless `0`).
    fuse_quant: bool,
    /// ADR 0053 step 1c: after the host picks the CPU's experts on a one-token layer, run `Hip::expert_split` on the device
    /// and fail the request when it disagrees (a diagnostic: it syncs every layer; `STRATA_SPLIT_SHADOW=1`).
    split_shadow: bool,
    /// Start the CPU pool's job right after the pick, before the device experts' launches are queued (`STRATA_CPU_EARLY`,
    /// on unless `0`).
    cpu_early: bool,
    /// One decode token on the CPU pool: the router matvec, its selection and the publish as one launch (S19-R137,
    /// `STRATA_ROUTE_PUB`, on unless `0`; the outputs are the same bits either way).
    route_pub: bool,
    /// `STRATA_SUM_TRIPLE`, on unless `0` (S19-R169): a decode token's FFN stream sum also writes the three quantised rows
    /// of its output, one launch instead of two. The same bits either way.
    sum_triple: bool,
    /// Fused route publishes launched (S19-R137; wrapping).
    route_pub_launches: u64,
    cpu: Qwen4Exp<'a>,
    cpu_state: strata_engine::model4::SeqState4,
    /// The device-side rollback point of [`Self::mark`] (shadow copies of the recurrent state), `None` until taken.
    mark: std::sync::Mutex<Option<Mark4>>,
    hip: Hip,
    context: usize,
    mask: Vec<bool>,
    index_hp: Option<(usize, usize, usize)>,
    ratios: Vec<usize>,
    record_selections: bool,
    last_selections: Vec<Selection4>,
    ple: Option<Ple4>,
    ple_hist: Option<Buffer>,
    ple_hp: Option<PleHp>,
    head_hc: Hc4,
    output: Mat,
    theta_scale: f32,
    sections: Option<Buffer>,
    tok: &'a [u8],
    tok_kind: GgmlType,
    layers: Vec<Option<Layer4>>,
    states: Vec<Option<State4>>,
    qsa_calls: usize,
    row_steps: usize,
    work: Work4,
    /// Buffers of the token-batched path (the whole model on the device, dense attention); `None` otherwise.
    chunk: Option<Chunk4>,
    shape: Shape4,
    hp: Hp4,
    pos: usize,
    /// The residual stream (`hc * e` values) of the token just run, kept for an MTP draft head when requested.
    residual: Option<Vec<f32>>,
    keep_residual: bool,
    /// Set by [`HipQwen4::forward_top`] for one token: the head reads back the row's first K candidates
    /// (`Hip::logits_topk_read`) into `top_out` instead of the row (S05-R014).
    head_top: Option<usize>,
    top_out: Option<LogitsTop>,
    /// Nanoseconds the step spent in `[embed, layers_device, layers_cpu, head]` since the last
    /// [`take_phase_secs`](Self::take_phase_secs) (S23-R010); read-only profiling, no numeric effect. As on the other
    /// HIP families the host embedding is inside `layers_device` (`embed` stays zero); the device head is inside it too
    /// (this family's `head` stays zero).
    phase_ns: [u64; 4],
    /// The routed-expert counts of the expert offload (S23-R018); counts nothing without an expert budget.
    experts: ExpertCount,
    /// Selects the QSA cells on the host (the reference path, diagnostic); the default is the device selection.
    host_select: bool,
    /// The device routed-expert counters (S08-R013); `None` unless counting is on.
    routes: Option<RouteCounts>,
    /// The per-expert placement's accounting (ADR 0021 D9); `None` for the per-tensor placement.
    placed: Option<expert_place::Account>,
    /// The CPU expert pool (S08-R014, `STRATA_CPU_EXPERTS`): host-resident routed experts per layer the CPU computes on
    /// a one-token step; 0 is off.
    cpu_experts: usize,
    pool_stats: Arc<crate::cpu_pool::PoolStats>,
    cpu_spin: bool,
    /// Set while [`Self::prefill`] runs: the prompt's routing is kept out of the route counts unless `count_prompt_routes`.
    in_prefill: bool,
    count_prompt_routes: bool,
    /// The activation dump of the `strata actstat` analysis (`STRATA_DUMP_ACT=DIR`, a developer tool; `None` otherwise).
    /// With it on, only the batched path may run, so no token is missing from the dump.
    dump: Option<strata_engine::actdump::ActWriter>,
    /// The always-on router trace (`STRATA_ROUTE_TRACE=DIR`, ADR 0044; `None` otherwise). Never fails a request.
    trace: Option<RouteTrace>,
    /// EXPERIMENT (`STRATA_EMU_UP_TAU=FILE`, a quality-analysis switch): per layer, the routed experts' channels with
    /// `|up| < tau` are zeroed before the SiLU, emulating a skipped read of their gate, up and down rows. Only the
    /// batched expert paths apply it; the others refuse to run so no token escapes it.
    emu_tau: Option<Vec<f32>>,
    /// Test switch (ADR 0060 D3/D6): fail this layer's CPU job once (the worker sees invalid expert ids).
    debug_fail_cpu_layer: Option<usize>,
    /// Test switch (ADR 0060 D3/D6): this layer's join waits once for a generation the CPU job never writes, so the
    /// device deadline elapses and publishes the timeout status.
    debug_skew_join_layer: Option<usize>,
}

impl HipQwen4<'_> {
    /// The KV bytes the sequence holds now, by place (S23-R018 `kv_bytes`): the device's attention layers (their written
    /// cells in the stored format, plus the indexer's raw keys of the written cells and pooled keys of the complete blocks
    /// for a sparse layer, f32) and the CPU layers' attention KV (the same rule as `SeqState4::kv_bytes`). Each half is
    /// present when such a layer exists. Arithmetic on the position and the shapes: no readback.
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        let codes = self.hip.kv_format_codes();
        let (nkv, hd) = (self.hp.n_head_kv, self.hp.head_dim);
        let (mut device, mut host) = (0u64, 0u64);
        let (mut n_device, mut n_cpu) = (0usize, 0usize);
        for l in 0..self.mask.len() {
            if self.mask[l] {
                n_device += 1;
                if let Some(State4::Attn(_)) = &self.states[l] {
                    device += crate::dense_seq::kv_cells_bytes(self.pos, codes, nkv, hd);
                    if let Some(Layer4 {
                        mixer: Mixer4::Attn(a),
                        ..
                    }) = self.layers[l].as_ref()
                        && a.index.is_some()
                    {
                        let geom = index_geom(self.index_hp, &self.ratios, l);
                        let (raw, pooled) = geom.key_lens(self.pos);
                        device += 4 * (raw + pooled) as u64;
                    }
                }
            } else {
                n_cpu += 1;
                host += match &self.cpu_state.layers[l] {
                    strata_engine::model::LayerState::Attn(c) => c.bytes() as u64,
                    strata_engine::model::LayerState::Linear(_)
                    | strata_engine::model::LayerState::Dsv4(_)
                    | strata_engine::model::LayerState::Dsv41(_) => 0,
                };
            }
        }
        strata_engine::attention::KvUsage {
            device: (n_device > 0).then_some(device),
            host: (n_cpu > 0).then_some(host),
        }
    }

    /// The sequence as one host state over all layers: device layers read back (attention KV cells with the indexer's
    /// raw and pooled keys, delta-net conv/recurrent state, the PLE history when its block is on the device), the
    /// others taken from the CPU tail. For slot files and saved sessions (S19-R104 on HIP).
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<strata_engine::model4::SeqState4, HipError> {
        use strata_engine::attention::{KvCache, KvFormat, KvStore};
        use strata_engine::deltanet::LinearState;
        use strata_engine::model::LayerState;
        let conv_len = self.hp.linear().window_len();
        let s_len = self.hp.linear().state_len();
        let mut layers = Vec::with_capacity(self.cpu_state.layers.len());
        for (l, tail) in self.cpu_state.layers.iter().enumerate() {
            if !self.mask[l] {
                layers.push(tail.clone());
                continue;
            }
            match &self.states[l] {
                Some(State4::Attn(kv)) => {
                    // the caches as they are stored (S19-R126): a packed cache is downloaded, not dequantised
                    let (nkv, hd) = (self.hp.n_head_kv, self.hp.head_dim);
                    let k = self.hip.kv_read_store(&kv.k, self.pos, nkv, hd)?;
                    let v = self.hip.kv_read_store(&kv.v, self.pos, nkv, hd)?;
                    // a pair of packings no cache format names (storage codes set by hand) is kept as f32 values
                    let (k, v, format) = match crate::kvfmt::cache_format(&k, &v) {
                        Some(f) => (k, v, f),
                        None => (
                            KvStore::F32(k.to_f32()),
                            KvStore::F32(v.to_f32()),
                            KvFormat::F32,
                        ),
                    };
                    let mut index = strata_engine::qsa::IndexCache::default();
                    if let (Some(Mixer4::Attn(a)), Some(_)) =
                        (self.layers[l].as_ref().map(|x| &x.mixer), self.index_hp)
                        && let Some(idx) = &a.index
                        && self.pos > 0
                    {
                        let geom = index_geom(self.index_hp, &self.ratios, l);
                        let (raw, pooled) = geom.key_lens(self.pos);
                        (index.dim, index.ratio) = (geom.dim, geom.ratio);
                        index.raw = self.hip.download_f32(&idx.raw, raw)?;
                        index.pooled = self.hip.download_f32(&idx.pooled, pooled)?;
                    }
                    layers.push(LayerState::Attn(KvCache {
                        format,
                        k,
                        v,
                        index,
                    }));
                }
                Some(State4::Linear(g)) => layers.push(LayerState::Linear(LinearState {
                    conv: self.hip.download_f32(&g.conv, conv_len)?,
                    s: self.hip.download_f32(&g.s, s_len)?,
                })),
                None => {
                    return Err(HipError::Invalid(format!("layer {l} has no device state")));
                }
            }
        }
        let ple_hist = match (&self.ple_hist, &self.ple_hp) {
            (Some(h), Some(p)) => self
                .hip
                .download_f32(h, p.history_len(self.shape.hc, self.shape.e))?,
            _ => self.cpu_state.ple_hist.clone(),
        };
        Ok(strata_engine::model4::SeqState4 {
            pos: self.pos as u32,
            layers,
            ple_hist,
            prev: self.cpu_state.prev.clone(),
        })
    }

    /// Sets the experts per layer the CPU pool may take (what `STRATA_CPU_EXPERTS` sets at load; 0 is off).
    pub fn set_cpu_experts(&mut self, k: usize) {
        self.cpu_experts = k.min(64);
    }

    /// The server's default for the CPU expert pool: when `STRATA_CPU_EXPERTS` is unset, `cpu_pool::auto_experts` for this
    /// host's thread count (`drafting`: a draft source is on). A set variable, including 0, wins (it was read at load).
    pub fn set_cpu_experts_auto(&mut self, drafting: bool) {
        if strata_gguf::switch::number::<usize>("STRATA_CPU_EXPERTS").is_none() {
            let cores = std::thread::available_parallelism().map_or(1, usize::from);
            self.set_cpu_experts(crate::cpu_pool::auto_experts(cores, drafting));
        }
    }

    /// Sets the longest verify window run token by token (what `STRATA_WINDOW_SEQ` sets at load; 0 is the grouped kernels).
    pub fn set_window_overlap(&mut self, on: bool) {
        self.window_overlap = on;
    }

    /// Sets the longest verify window run token by token (see `STRATA_WINDOW_SEQ`).
    pub fn set_window_seq(&mut self, n: usize) {
        self.window_seq = n;
    }

    /// The CPU pool's counters (ADR 0051 step 1): host-resident routed experts seen, taken by the CPU, left to the device, and
    /// the CPU jobs' run time.
    #[must_use]
    pub fn cpu_pool_counts(&self) -> crate::PoolCounts {
        self.pool_stats.snapshot()
    }

    /// Sets the prompt-chunk expert staging scratch (both slots, MiB; 0 turns the staging off; S19-R121). A scratch made
    /// at another size is dropped (after its copies finish) and made again at the next chunk that stages.
    pub fn set_prefill_stage_mib(&mut self, mib: usize) {
        if mib != self.stage_mib {
            self.stager = None;
        }
        self.stage_mib = mib;
    }

    /// The prompt-chunk expert staging counters (S19-R121); all zero when it never ran.
    #[must_use]
    pub fn prefill_stage_counts(&self) -> crate::StageCounts {
        self.stager
            .as_ref()
            .map(crate::expert_stage::ExpertStager::counts)
            .unwrap_or_default()
    }

    /// Runs the CPU pool's experts on the spinning pool instead of rayon (the default; `STRATA_CPU_SPIN=0` opts out; ADR 0051 step 3).
    pub fn set_cpu_spin(&mut self, on: bool) {
        self.cpu_spin = on;
    }

    /// Whether one decode token on the CPU pool path runs its router, selection and publish as one launch (S19-R137; on
    /// unless `STRATA_ROUTE_PUB=0` at load). The outputs are the same bits either way.
    pub fn set_route_pub(&mut self, on: bool) {
        self.route_pub = on;
    }

    /// The fused route publishes launched so far (wrapping; S19-R137).
    #[must_use]
    pub fn route_pub_launches(&self) -> u64 {
        self.route_pub_launches
    }

    /// The CPU pool jobs started so far (wrapping; 0 when the pool never ran).
    #[must_use]
    pub fn cpu_pool_jobs(&self) -> u32 {
        self.cpu_gen
    }

    /// Whether [`Self::mark`] can take a device-side rollback point: every layer on the device. The sparse indexer's
    /// raw keys are written by position and a pooled block only when it is complete (a pure function of its raw keys), so
    /// a position truncation undoes them too.
    #[must_use]
    pub fn can_mark(&self) -> bool {
        self.mask.iter().all(|&m| m)
    }

    /// Takes a rollback point: the recurrent state is copied device-to-device into shadow buffers (allocated on the
    /// first call), the KV cache is not copied ([`Self::rollback`] truncates it by position).
    ///
    /// # Errors
    /// [`HipError::Unsupported`] when [`Self::can_mark`] is false; a device error.
    pub fn mark(&self) -> Result<(), HipError> {
        if !self.can_mark() {
            return Err(HipError::Unsupported(
                "a device rollback point needs every layer on the device".into(),
            ));
        }
        let conv_len = self.hp.linear().window_len();
        let s_len = self.hp.linear().state_len();
        let ple_len = self
            .ple_hp
            .as_ref()
            .map(|p| p.history_len(self.shape.hc, self.shape.e));
        let mut guard = self
            .mark
            .lock()
            .map_err(|_| HipError::Invalid("mark lock poisoned".into()))?;
        if guard.is_none() {
            let mut layers = Vec::with_capacity(self.states.len());
            for st in &self.states {
                layers.push(match st {
                    Some(State4::Linear(_)) => {
                        Some((self.hip.alloc(conv_len * 4)?, self.hip.alloc(s_len * 4)?))
                    }
                    _ => None,
                });
            }
            let ple_hist = match (&self.ple_hist, ple_len) {
                (Some(_), Some(n)) => Some(self.hip.alloc(n * 4)?),
                _ => None,
            };
            *guard = Some(Mark4 {
                layers,
                ple_hist,
                valid: false,
                pos: 0,
                cpu_pos: 0,
                prev: Vec::new(),
            });
        }
        let m = guard.as_mut().expect("just made");
        m.valid = false;
        for (st, sh) in self.states.iter().zip(&m.layers) {
            if let (Some(State4::Linear(g)), Some((c, s))) = (st, sh) {
                self.hip.copy_at(&g.conv, c, 0, conv_len)?;
                self.hip.copy_at(&g.s, s, 0, s_len)?;
            }
        }
        if let (Some(h), Some(sh), Some(n)) = (&self.ple_hist, &m.ple_hist, ple_len) {
            self.hip.copy_at(h, sh, 0, n)?;
        }
        m.pos = self.pos;
        m.cpu_pos = self.cpu_state.pos;
        m.prev.clone_from(&self.cpu_state.prev);
        m.valid = true;
        Ok(())
    }

    /// Returns to the state of the last [`Self::mark`]: the recurrent buffers are copied back, the position and the
    /// token history of the CPU tail are reset (KV cells past the position are dead).
    ///
    /// # Errors
    /// [`HipError::Invalid`] when no rollback point was taken; a device error.
    pub fn rollback(&mut self) -> Result<(), HipError> {
        let conv_len = self.hp.linear().window_len();
        let s_len = self.hp.linear().state_len();
        let ple_len = self
            .ple_hp
            .as_ref()
            .map(|p| p.history_len(self.shape.hc, self.shape.e));
        let guard = self
            .mark
            .lock()
            .map_err(|_| HipError::Invalid("mark lock poisoned".into()))?;
        let Some(m) = guard.as_ref().filter(|m| m.valid) else {
            return Err(HipError::Invalid(
                "no device rollback point was taken".into(),
            ));
        };
        for (st, sh) in self.states.iter().zip(&m.layers) {
            if let (Some(State4::Linear(g)), Some((c, s))) = (st, sh) {
                self.hip.copy_at(c, &g.conv, 0, conv_len)?;
                self.hip.copy_at(s, &g.s, 0, s_len)?;
            }
        }
        if let (Some(h), Some(sh), Some(n)) = (&self.ple_hist, &m.ple_hist, ple_len) {
            self.hip.copy_at(sh, h, 0, n)?;
        }
        self.pos = m.pos;
        self.cpu_state.pos = m.cpu_pos;
        self.cpu_state.prev.clone_from(&m.prev);
        Ok(())
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(
        &mut self,
        state: strata_engine::model4::SeqState4,
    ) -> Result<(), HipError> {
        use strata_engine::model::LayerState;
        let f32_bytes = |d: &[f32]| -> Vec<u8> { d.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let mut tail = self.cpu.new_state_with(self.hip.kv_format());
        let width = self.shape.kvdim;
        // everything is checked before anything is written, the indexer keys and the PLE history too
        let pos = whole_model::check_state(
            (state.pos, &state.layers),
            &tail.layers,
            self.context,
            |_| whole_model::Cells::Both(width),
        )?;
        for (l, layer) in state.layers.iter().enumerate() {
            let LayerState::Attn(c) = layer else { continue };
            // A sparse layer's indexer keys are device state too: a slot from another qwen4exp geometry (or
            // one whose keys were dropped) would leave the previous sequence's pooled blocks in place while
            // `pos` advances, selecting cells from stale keys. Validate before anything is uploaded.
            if let (Some(Mixer4::Attn(a)), Some(_)) =
                (self.layers[l].as_ref().map(|x| &x.mixer), self.index_hp)
                && a.index.is_some()
                && pos > 0
            {
                let geom = index_geom(self.index_hp, &self.ratios, l);
                let (dim, ratio) = (geom.dim, geom.ratio);
                let (want_raw, want_pooled) = geom.key_lens(pos);
                if c.index.dim != dim
                    || c.index.ratio != ratio
                    || c.index.raw.len() != want_raw
                    || c.index.pooled.len() != want_pooled
                {
                    return Err(HipError::Invalid(format!(
                        "layer {l} of the slot has indexer keys of another geometry (dim {}, ratio {}, {} raw, {} pooled; expected dim {dim}, ratio {ratio}, {want_raw} raw, {want_pooled} pooled)",
                        c.index.dim,
                        c.index.ratio,
                        c.index.raw.len(),
                        c.index.pooled.len()
                    )));
                }
            }
        }
        if let (Some(_), Some(p)) = (&self.ple_hist, &self.ple_hp) {
            let want = p.history_len(self.shape.hc, self.shape.e);
            if state.ple_hist.len() != want {
                return Err(HipError::Invalid(
                    "the slot's PLE history is of another shape".into(),
                ));
            }
        }
        for (l, layer) in state.layers.into_iter().enumerate() {
            if !self.mask[l] {
                tail.layers[l] = layer;
                continue;
            }
            match (layer, &self.states[l]) {
                (LayerState::Attn(c), Some(State4::Attn(kv))) => {
                    // a store in the cache's own packing goes back as it is (S19-R126), any other is re-packed
                    self.hip
                        .kv_write_store(&kv.k, crate::KvSide::Keys, &c.k, self.hp.head_dim)?;
                    self.hip.kv_write_store(
                        &kv.v,
                        crate::KvSide::Values,
                        &c.v,
                        self.hp.head_dim,
                    )?;
                    if let Some(Mixer4::Attn(a)) = self.layers[l].as_ref().map(|x| &x.mixer)
                        && let Some(idx) = &a.index
                    {
                        if !c.index.raw.is_empty() {
                            self.hip.upload_at(&idx.raw, 0, &f32_bytes(&c.index.raw))?;
                        }
                        if !c.index.pooled.is_empty() {
                            self.hip
                                .upload_at(&idx.pooled, 0, &f32_bytes(&c.index.pooled))?;
                        }
                    }
                }
                (LayerState::Linear(ls), Some(State4::Linear(g))) => {
                    self.hip.upload_f32(&g.conv, &ls.conv)?;
                    self.hip.upload_f32(&g.s, &ls.s)?;
                }
                _ => {
                    return Err(HipError::Invalid(format!(
                        "layer {l} of the slot is of the wrong kind"
                    )));
                }
            }
        }
        if let (Some(h), Some(_)) = (&self.ple_hist, &self.ple_hp) {
            self.hip.upload_f32(h, &state.ple_hist)?;
        }
        self.drop_mark();
        tail.pos = state.pos;
        tail.ple_hist = state.ple_hist;
        tail.prev = state.prev;
        self.cpu_state = tail;
        self.pos = pos;
        Ok(())
    }

    /// The model, for binding a decoded slot to it.
    #[must_use]
    pub fn cpu(&self) -> &strata_engine::model4::Qwen4Exp<'_> {
        &self.cpu
    }
}

/// Buffers of the token-batched path: `cap` token rows of every activation.
struct Chunk4 {
    cap: usize,
    /// Whether the grouped expert launch serves chunks above one token (the table-less or pointer-table experts).
    grouped: bool,
    x: View,
    res: Buffer,
    xn: View,
    hc_gate: View,
    hc_lo: View,
    hc_cur: Buffer,
    hc_inject: Buffer,
    block: Buffer,
    ffn: Buffer,
    tmp: View,
    gate: View,
    up: View,
    /// The q projection rows (query and gate interleaved per head), read once by `split_qgate_rows`; its first half then
    /// holds `att`.
    qfull: View,
    q: View,
    gate_a: View,
    kraw: View,
    vraw: View,
    k: View,
    /// The attention output rows: a view of `qfull`'s memory, dead once the split has run (`qdim / 2` floats a row less
    /// of chunk buffers). A view never frees.
    att: View,
    scores: Buffer,
    /// Query rows one attention launch may carry (the scores scratch holds this many rows); a sub-block reads its query,
    /// gate and indexer rows and writes its output rows in place, as views of the chunk's row buffers.
    acap: usize,
    /// The batched QSA rows: query rows of the indexer, block scores, the cell lists and the attention scratch of
    /// one sub-block of `qcap` rows. `q_width` is the widest selection, `q_stride` the blocks per row. A QSA row's scratch is
    /// its selection wide (`q_width` cells a head), not the context, so `qcap` is its own bound, not `acap`.
    qcap: usize,
    idx_q: View,
    idx_qn: View,
    q_sc: Buffer,
    q_cells: Buffer,
    q_att: Buffer,
    q_width: usize,
    q_stride: usize,
    q_hd: usize,
    qkv: View,
    z: View,
    beta_raw: View,
    alpha_raw: View,
    beta: View,
    g: View,
    conv_out: View,
    delta: View,
    normed: View,
    logits: View,
    /// The head's vocab-row output for a verify window (up to [`MAX_VERIFY_ROWS`] rows); the router's `logits` is
    /// `s.experts` wide and cannot hold it.
    head_logits: Buffer,
    probs: View,
    ids: Buffer,
    wts: Buffer,
    scalar: Buffer,
    /// One token's routed experts as rows (`used` rows of the expert width, and of the model width for the outputs).
    pgate: View,
    pup: View,
    pout: View,
    ple_x: View,
    /// The PLE key rows, then the query norm, then the conv output: each is dead before the next is written (one
    /// `hc * e` buffer a row instead of three).
    ple_kqc: View,
    ple_value: View,
    ple_gated: View,
    ple_norm: View,
    ple_gates: View,
    idx_k: View,
    /// Q8_0 scratch: `a` for the `e`-wide layer input (kept across the expert loop), `b` for every other width, and
    /// `c` for the hyper-connection rank so the mix can keep `xn`'s quantisation for its inject after `hc_lo`'s.
    q8a_d: Buffer,
    q8a_s: Buffer,
    q8b_d: Buffer,
    q8b_s: Buffer,
    q8c_d: Buffer,
    q8c_s: Buffer,
    /// One Q8_K row of the expert input, shared by the routed gate and up launches.
    q8k_d: Buffer,
    q8k_s: Buffer,
    /// The shared expert's own scratch for the one-token overlap (it runs while the host reads the routed ids back).
    sgate: Buffer,
    sup: Buffer,
    stmp: Buffer,
    sscalar: Buffer,
    q8s_d: Buffer,
    q8s_s: Buffer,
    /// The routed ids' asynchronous read-back.
    fetch: crate::PinnedFetch,
    /// The CPU expert pool's read-backs of the routing weights and the expert input, its device-side id and weight
    /// lists of the slots the device keeps, and the CPU's weighted sum.
    fetch_w: crate::PinnedFetch,
    fetch_x: crate::PinnedFetch,
    /// The fused route publish's block counter (S19-R137): one device word, zero between launches.
    route_done: Buffer,
    ids_g: Buffer,
    /// The device split's result words (`Hip::expert_split`), for the shadow check.
    split_out: Buffer,
    wts_g: Buffer,
    /// The pool's join cell: pinned host memory holding `e` result values, then the flag and error words.
    cpu_cell: Buffer,
    /// The grouped expert launch (ADR 0034): the pairs sorted by expert, the tile table and its count, the Q8_1 rows of the token and pair
    /// activations.
    perm: Buffer,
    gtiles: Buffer,
    n_gtiles: Buffer,
    q81x: Buffer,
    /// The Q8_1 row of the normalised streams (one decode token), written by the combine+norm launch.
    q81xn: Buffer,
    q81a: Buffer,
    /// S19-R124: the allocation the one-phase buffers above (the `View` fields) are carved from, or, with
    /// [`Hip::set_chunk_arena`] off, none and `_owned` holds one allocation per buffer. Never read: the views are raw
    /// addresses into these, which only have to live as long as the chunk.
    _arena: Option<Buffer>,
    _owned: Vec<Buffer>,
}

/// A chunk buffer carved from `Chunk4::_arena` or from one of `Chunk4::_owned`: it never frees.
type View = std::mem::ManuallyDrop<Buffer>;

/// Carves one phase's buffers (S19-R124): every phase starts at the arena's beginning, its buffers one after the other
/// (`per_row * cap` floats each); without an arena each buffer is its own allocation, pushed to `owned`.
struct Carve<'a> {
    hip: &'a Hip,
    cap: usize,
    base: Option<&'a Buffer>,
    owned: &'a mut Vec<Buffer>,
}

impl Carve<'_> {
    /// The phase's buffers, `widths[i]` floats a row each; a width of 0 (a buffer the model never reads) is one float.
    fn phase<const N: usize>(&mut self, widths: [usize; N]) -> Result<[View; N], HipError> {
        let mut at = 0usize;
        let mut out = Vec::with_capacity(N);
        for w in widths {
            let n = (w * self.cap).max(1);
            out.push(match self.base {
                // a width-0 buffer is never read: its one float sits at the arena's start, inside it whatever the phase
                Some(a) if w == 0 => crate::chunk::view(a, 0, n),
                Some(a) => {
                    let v = crate::chunk::view(a, at, n);
                    at += w * self.cap;
                    v
                }
                None => {
                    let b = f32_buffer(self.hip, n)?;
                    let v = crate::chunk::view(&b, 0, n);
                    self.owned.push(b);
                    v
                }
            });
        }
        out.try_into()
            .map_err(|_| HipError::Invalid("chunk phase carve: wrong buffer count".into()))
    }
}

impl Chunk4 {
    fn new(
        hip: &Hip,
        s: &Shape4,
        grouped: bool,
        n_ff_exp: usize,
        qsa: Option<(usize, usize, usize, usize)>,
        has_ple: bool,
    ) -> Result<Self, HipError> {
        // a model whose every matrix has a row-batched fast kernel takes prompt chunks of up to 256 rows through the grouped expert launch
        // (ADR 0034); otherwise the routed paths stay at 16
        let rows = if grouped {
            // a chunk reads every routed expert once however many rows it carries, so the taller the better until the
            // chunk buffers cost cache (ADR 0051 step 3: 1024 rows measured 2.4x the prefill of 256, 2048 another 6%;
            // 4096 another 14% once the one-phase buffers shared an arena, S19-R124, at less VRAM than 2048 rows took before)
            if strata_gguf::switch::number::<usize>("STRATA_HIP_CHUNK_ROWS").is_some() {
                hip.chunk_rows()
            } else {
                hip.chunk_rows().max(QWEN4_CHUNK_ROWS)
            }
        } else {
            CHUNK_ROWS
        };
        let per_row = (s.context + rows) * s.n_head * 4;
        // 128 MiB of attention scores, one float per cell per head and row; `STRATA_HIP_SCORES_MIB` overrides. A small scratch costs little
        // here, unlike in `model35`: it bounds the attention's sub-block and not the chunk (see `acap`).
        let budget_mib =
            strata_gguf::switch::number::<usize>("STRATA_HIP_SCORES_MIB").unwrap_or(128);
        // The scores scratch only bounds the attention's query sub-block (`acap`); every other buffer, and so the chunk the
        // grouped experts see (each expert is read once per chunk, not once per sub-block), is `rows` tall (ADR 0051 step 3).
        let acap = shapes::rows_in(budget_mib, per_row, rows);
        let acap = match hip.attn_rows_cap() {
            0 => acap,
            n => acap.min(n),
        };
        let cap = rows;
        let (q_hd, q_width, q_stride) = match qsa {
            Some((heads, dim, width, rmin))
                if strata_gguf::switch::default_on("STRATA_QSA_ROWS") =>
            {
                (heads * dim, width, s.context / rmin + 1)
            }
            _ => (0, 0, 0),
        };
        // the QSA sub-block: as many rows as the same budget holds of the per-row selection scratch (scores of `q_stride`
        // blocks, `q_width` cells, `q_width` scores a head); 108 rows a launch at a 16k context became ~700, ~+2% 8k
        // prefill on Qwen4-35B-A3B (fewer launches, fuller grids). The ranks are no longer kept (S19-R168).
        let q_row = (q_stride + q_width * (1 + s.n_head)) * 4;
        let qcap = shapes::rows_in(budget_mib, q_row, rows);
        let qcap = match hip.attn_rows_cap() {
            0 => qcap,
            n => qcap.min(n),
        };
        let f = |n: usize| f32_buffer(hip, n * cap);
        let wide = s.q8_n.max(s.hc * s.e).max(s.qdim).max(s.rank);
        let q8a = shapes::q8_0_scratch(s.e).rows(cap);
        let q8b = shapes::q8_0_scratch(wide).rows(cap.max(s.used));
        let q8k = shapes::q8_k_scratch(s.e);
        let q8c = shapes::q8_0_scratch(s.rank).rows(cap.max(s.used));
        // S19-R124: the buffers only one phase of a layer reads and writes, per phase in carve order (floats a row); the
        // per-token-embedding buffers are only read by a model that has PLE (one float each otherwise)
        let ple_w = |n: usize| if has_ple { n } else { 0 };
        let w_mix = [s.e, s.hc * s.e, s.hc * s.e, s.rank];
        let w_ple = [
            ple_w(s.e),
            ple_w(s.hc * s.e),
            ple_w(s.e),
            ple_w(s.hc * s.e),
            ple_w(s.hc * s.e),
            ple_w(s.hc),
        ];
        let w_attn = [
            s.qdim,
            s.qdim / 2,
            s.qdim / 2,
            s.kvdim,
            s.kvdim,
            s.kvdim,
            q_hd.max(1),
            q_hd.max(1),
            s.index_dim.max(1),
        ];
        let w_gdn = [
            s.conv_dim, s.vdim, s.n_v, s.n_v, s.n_v, s.n_v, s.conv_dim, s.vdim, s.vdim,
        ];
        let w_moe = [
            s.experts,
            s.experts,
            s.ff * s.used,
            s.ff * s.used,
            s.e * s.used,
            s.ff,
            s.ff,
            s.e,
        ];
        let width = [
            w_mix.iter().sum::<usize>(),
            w_ple.iter().sum(),
            w_attn.iter().sum(),
            w_gdn.iter().sum(),
            w_moe.iter().sum(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1)
        .max(1);
        let arena = if hip.chunk_arena() {
            Some(f(width)?)
        } else {
            None
        };
        let mut owned = Vec::new();
        let mut cv = Carve {
            hip,
            cap,
            base: arena.as_ref(),
            owned: &mut owned,
        };
        // the embedding rows are dead once the streams are filled, before the first mix writes `xn`
        let [x, xn, hc_gate, hc_lo] = cv.phase(w_mix)?;
        let [ple_x, ple_kqc, ple_value, ple_gated, ple_norm, ple_gates] = cv.phase(w_ple)?;
        let [qfull, q, gate_a, kraw, vraw, k, idx_q, idx_qn, idx_k] = cv.phase(w_attn)?;
        let [
            qkv,
            z,
            beta_raw,
            alpha_raw,
            beta,
            g,
            conv_out,
            delta,
            normed,
        ] = cv.phase(w_gdn)?;
        let [logits, probs, pgate, pup, pout, gate, up, tmp] = cv.phase(w_moe)?;
        let att = crate::chunk::view(&qfull, 0, s.qdim / 2 * cap);
        let r = Self {
            cap,
            grouped,
            x,
            res: f(s.hc * s.e)?,
            xn,
            hc_gate,
            hc_lo,
            hc_cur: f(s.e)?,
            hc_inject: f(s.hc)?,
            block: f(s.e)?,
            ffn: f(s.e)?,
            tmp,
            gate,
            up,
            qfull,
            q,
            gate_a,
            kraw,
            vraw,
            k,
            att,
            scores: f32_buffer(hip, acap * s.n_head * (s.context + acap))?,
            acap,
            idx_q,
            idx_qn,
            qcap,
            q_sc: f32_buffer(hip, q_stride.max(1) * qcap)?,
            q_cells: f32_buffer(hip, q_width.max(1) * qcap)?,
            q_att: f32_buffer(hip, q_width.max(1) * s.n_head * qcap)?,
            q_width,
            q_stride,
            q_hd,
            qkv,
            z,
            beta_raw,
            alpha_raw,
            beta,
            g,
            conv_out,
            delta,
            normed,
            logits,
            head_logits: f32_buffer(hip, s.vocab * MAX_VERIFY_ROWS)?,
            probs,
            ids: hip.alloc(s.used * 4 * cap)?,
            wts: hip.alloc(s.used * 4 * cap)?,
            scalar: f(1)?,
            pgate,
            pup,
            pout,
            ple_x,
            ple_kqc,
            ple_value,
            ple_gated,
            ple_norm,
            ple_gates,
            idx_k,
            q8a_d: hip.alloc(q8a.scales)?,
            q8a_s: hip.alloc(q8a.data)?,
            q8b_d: hip.alloc(q8b.scales)?,
            q8b_s: hip.alloc(q8b.data)?,
            q8k_d: hip.alloc(q8k.scales.max(4))?,
            q8k_s: hip.alloc(q8k.data)?,
            sgate: f(s.ff)?,
            sup: f(s.ff)?,
            stmp: f(s.e)?,
            sscalar: f(1)?,
            q8s_d: hip.alloc(q8b.scales)?,
            q8s_s: hip.alloc(q8b.data)?,
            fetch: crate::PinnedFetch::new(hip, 4 * s.used * cap)?,
            fetch_w: crate::PinnedFetch::new(hip, 4 * s.used)?,
            fetch_x: crate::PinnedFetch::new(hip, 4 * s.e)?,
            route_done: {
                let b = hip.alloc(4)?;
                hip.upload(&b, &[0u8; 4])?;
                b
            },
            split_out: hip.alloc(4 * (2 + 5 * 16))?,
            ids_g: hip.buffer_host_uninit(4 * s.used)?,
            wts_g: hip.buffer_host_uninit(4 * s.used)?,
            cpu_cell: {
                let b = hip.buffer_host_uninit((s.e + 2) * 4)?;
                // SAFETY: a fresh pinned allocation of `e + 2` words nothing else reads yet.
                unsafe { std::ptr::write_bytes(b.ptr.cast::<u8>(), 0, (s.e + 2) * 4) };
                b
            },
            q8c_d: hip.alloc(q8c.scales)?,
            q8c_s: hip.alloc(q8c.data)?,
            perm: hip.alloc((s.used * cap).max(1) * 4)?,
            gtiles: hip.alloc(Hip::group_tile_bytes(Hip::group_max_tiles(
                (s.used * cap).max(1),
                s.experts.max(1),
            )))?,
            n_gtiles: hip.alloc(4)?,
            q81x: hip.alloc(shapes::q8_1_scratch(s.e, cap))?,
            q81xn: hip.alloc(shapes::q8_1_scratch(s.hc * s.e, 1))?,
            q81a: hip.alloc(shapes::q8_1_scratch(n_ff_exp, (s.used * cap).max(1)))?,
            _arena: arena,
            _owned: owned,
        };
        Ok(r)
    }
}

/// The router trace of a model: the file writer and a device staging buffer. Each layer copies its ids and gate weights
/// into the buffer without a synchronisation (`[layer][ids n*used | weights n*used]`), and the step reads the whole buffer
/// once after its logits readback, so tracing adds no stall inside the layer loop.
struct RouteTrace {
    w: strata_engine::routetrace::TraceWriter,
    dev: Buffer,
}

/// The router trace of `STRATA_ROUTE_TRACE=DIR` (cap `STRATA_ROUTE_TRACE_MAX_GIB`, default 200). A failure to open it is
/// reported and the model loads without a trace: a trace must never keep a service from starting.
fn route_trace_from_env(model: &HipQwen4) -> Option<RouteTrace> {
    let dir = std::env::var_os("STRATA_ROUTE_TRACE").filter(|d| !d.is_empty())?;
    let gib = strata_gguf::switch::number::<u64>("STRATA_ROUTE_TRACE_MAX_GIB")
        .filter(|&v| v > 0)
        .unwrap_or(200);
    open_route_trace(model, std::path::Path::new(&dir), gib << 30)
}

fn open_route_trace(model: &HipQwen4, dir: &std::path::Path, cap_bytes: u64) -> Option<RouteTrace> {
    let Some(c) = model.chunk.as_ref() else {
        tracing::warn!(target: "strata::device", "route trace disabled: this model has no token-batched path");
        return None;
    };
    let w = match strata_engine::routetrace::TraceWriter::open(
        dir,
        model.hp.n_layer,
        model.shape.used,
        model.shape.experts,
        cap_bytes,
    ) {
        Ok(w) => w,
        Err(e) => {
            tracing::warn!(target: "strata::device", "route trace disabled: {e}");
            return None;
        }
    };
    let bytes = 2 * 4 * model.hp.n_layer * c.cap * model.shape.used;
    match model.hip.alloc(bytes) {
        Ok(dev) => Some(RouteTrace { w, dev }),
        Err(e) => {
            tracing::warn!(target: "strata::device", "route trace disabled: staging buffer: {e}");
            None
        }
    }
}

/// The sampled rows of a dense activation buffer (`n` rows of `width`) into the dump (`strata actstat`).
#[allow(clippy::too_many_arguments)]
fn dump_dense(
    d: &mut strata_engine::actdump::ActWriter,
    hip: &Hip,
    kind: Kind,
    layer: usize,
    pos0: usize,
    n: usize,
    width: usize,
    buf: &Buffer,
) -> Result<(), HipError> {
    let stride = d.stride();
    if !(0..n).any(|i| strata_engine::actdump::sampled(pos0 + i, stride)) {
        return Ok(());
    }
    let v = hip.download_f32(buf, n * width)?;
    for i in 0..n {
        if strata_engine::actdump::sampled(pos0 + i, stride) {
            d.act(
                kind,
                layer,
                0,
                pos0 + i,
                None,
                &v[i * width..(i + 1) * width],
            )
            .map_err(HipError::Invalid)?;
        }
    }
    Ok(())
}

/// Every token's router record of one layer into the dump; returns the selected ids (`n * used`).
#[allow(clippy::too_many_arguments)]
fn dump_route(
    d: &mut strata_engine::actdump::ActWriter,
    hip: &Hip,
    layer: usize,
    pos0: usize,
    n: usize,
    used: usize,
    ids: &Buffer,
    wts: &Buffer,
) -> Result<Vec<i32>, HipError> {
    let idv = hip.download_i32(ids, n * used)?;
    let wv = hip.download_f32(wts, n * used)?;
    for i in 0..n {
        d.route(
            layer,
            pos0 + i,
            &idv[i * used..(i + 1) * used],
            &wv[i * used..(i + 1) * used],
        )
        .map_err(HipError::Invalid)?;
    }
    Ok(idv)
}

/// The gate and up outputs (before the SiLU) of every selected expert of the sampled tokens into the dump.
fn dump_pairs(
    d: &mut strata_engine::actdump::ActWriter,
    hip: &Hip,
    (layer, pos0, n, used): (usize, usize, usize, usize),
    width: usize,
    ids: &[i32],
    gate: &Buffer,
    up: &Buffer,
) -> Result<(), HipError> {
    let stride = d.stride();
    if !(0..n).any(|i| strata_engine::actdump::sampled(pos0 + i, stride)) {
        return Ok(());
    }
    let g = hip.download_f32(gate, n * used * width)?;
    let u = hip.download_f32(up, n * used * width)?;
    for i in 0..n {
        if !strata_engine::actdump::sampled(pos0 + i, stride) {
            continue;
        }
        for slot in 0..used {
            let p = i * used + slot;
            let ex = Some(ids[p] as usize);
            d.act(
                Kind::Gate,
                layer,
                slot,
                pos0 + i,
                ex,
                &g[p * width..(p + 1) * width],
            )
            .map_err(HipError::Invalid)?;
            d.act(
                Kind::Up,
                layer,
                slot,
                pos0 + i,
                ex,
                &u[p * width..(p + 1) * width],
            )
            .map_err(HipError::Invalid)?;
        }
    }
    Ok(())
}

/// The hyper-connection read of `n` token rows (see [`hc_mix`]).
/// A verify window's routed experts, token by token through the one-token path (the pair launch for gate and up, the fused SwiGLU
/// quantisation, the down matrices, the weighted combine): each token's row is the bytes the plain decode step makes for it, and the
/// window pays the single-token kernels instead of the grouped tile kernels (ADR 0034), which at two to four tokens cost far
/// more than the single-token launches they replace.
fn window_experts_seq(
    hip: &Hip,
    moe: &Moe35,
    c: &Chunk4,
    s: &Shape4,
    hp: &Hp4,
    n: usize,
) -> Result<(), HipError> {
    // one row of a chunk buffer as its own buffer: the kernels take the row in place, with no copy launches
    let row = crate::chunk::view;
    for t in 0..n {
        let ids1 = row(&c.ids, t * s.used, s.used);
        let wts1 = row(&c.wts, t * s.used, s.used);
        let x1 = row(&c.hc_cur, t * s.e, s.e);
        let ffn1 = row(&c.ffn, t * s.e, s.e);
        hip.quantize_q8_k(&x1, &c.q8k_d, &c.q8k_s, s.e)?;
        moe.gate.matvec_slots_pair(
            &moe.up,
            hip,
            &ids1,
            (&c.q8k_d, &c.q8k_s),
            &c.pgate,
            &c.pup,
            s.used,
        )?;
        hip.silu_mul_quant(&c.pgate, &c.pup, s.used * hp.n_ff, &c.q8b_d, &c.q8b_s)?;
        moe.down.matvec_rows_pre(
            hip,
            Some((&ids1, 0, 1)),
            &c.pgate,
            Some((&c.q8b_d, &c.q8b_s)),
            None,
            &c.pout,
            s.used,
        )?;
        hip.combine_pairs(&ffn1, &c.pout, &wts1, s.used, s.e, 1)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn hc_mix_rows(
    hip: &Hip,
    hc: &Hc4,
    c: &Chunk4,
    s: &Shape4,
    eps: f32,
    n: usize,
    combine: Option<(&Buffer, &Buffer)>,
    (fuse, q81_out): (bool, SumQuant<'_>),
) -> Result<bool, HipError> {
    let b = Some((&c.q8b_d, &c.q8b_s));
    let r = Some((&c.q8c_d, &c.q8c_s));
    let path = HcPath::of(
        (n, fuse, combine.is_some()),
        (s.e, s.hc, s.rank),
        (
            Proj::from(&hc.down),
            Proj::from(&hc.up),
            hc.inject.as_ref().map(Proj::from),
        ),
    );
    match combine {
        // the previous block's write-back into the streams, fused with the norm that follows it; for a decode token on the Q8_1
        // down matvec the same launch writes the row the matvec reads
        Some((block, inject)) if path.down == Down::Q81 => hip.hc_combine_norm_q81_rows(
            (&c.res, block, inject, &hc.norm),
            (s.e, s.hc, eps),
            (&c.xn, &c.q81xn),
            n,
        )?,
        Some((block, inject)) => {
            hip.hc_combine_norm_rows(&c.res, block, inject, &hc.norm, s.e, s.hc, eps, &c.xn, n)?
        }
        None => hip.hc_norm_rows(&c.res, &hc.norm, s.e, s.hc, eps, &c.xn, n)?,
    }
    if hc.down.needs_q8_0_input() || hc.inject.as_ref().is_some_and(Mat::needs_q8_0_input) {
        hip.quantize_q8_0(&c.xn, &c.q8b_d, &c.q8b_s, n * s.hc * s.e)?;
    }
    let scale = 1.0 / s.hc as f32;
    // a prompt chunk: the inject projection reads the same `xn` as the down matvec, so it runs right after it and the two
    // GEMMs take one fp16 copy of `xn` (S19-R127). Nothing between them writes `xn`, `b` or `hc_inject`.
    let share =
        (path.inject == Inject::AfterDown).then(|| hip.gemm_share_input(&c.xn, n * s.hc * s.e));
    match path.down {
        // the scaled silu of the rank vector rides on the down matvec's write
        Down::Silu => hc
            .down
            .matvec_rows_silu_scale(hip, &c.xn, &c.hc_lo, n, scale)?,
        Down::Q81 => hc.down.matvec_pre_q81(hip, &c.q81xn, &c.hc_lo)?,
        Down::Rows => {
            hc.down.matvec_rows(hip, None, &c.xn, b, &c.hc_lo, n)?;
            if path.up == Up::Rows {
                hc_lo_silu(hip, hc, c, s, n)?;
            }
        }
    }
    match (path.inject, &hc.inject) {
        (Inject::AfterDown, Some(inj)) => {
            inj.matvec_rows(hip, None, &c.xn, b, &c.hc_inject, n)?;
        }
        // S19-R141: the inject projection reads the same Q8_1 row of `xn` and writes only `hc_inject`, so it runs beside the
        // down matvec instead of after the stream sum
        (Inject::BesideDown, Some(inj)) => {
            any_order_group(hip, || inj.matvec_pre_q81(hip, &c.q81xn, &c.hc_inject))?;
        }
        _ => {}
    }
    drop(share);
    match path.up {
        Up::Rows => hc.up.matvec_rows(hip, None, &c.hc_lo, r, &c.hc_gate, n)?,
        // S19-R147: the scaled silu, its Q8_1 row and the up matvec in one launch (`hc_lo` is not read again)
        Up::SiluQ80 => hip.hc_up_silu_q80(
            &c.hc_lo,
            s.rank,
            scale,
            hc.up.weights(),
            &c.hc_gate,
            hc.up.rows(),
        )?,
        // the scaled silu and the Q8_1 row the up matvec reads, one launch; the up matvec takes that row as it is
        Up::Q81 | Up::SumInject => {
            hip.silu_scale_q81(&c.hc_lo, s.rank, scale, &c.q81x)?;
            if path.up == Up::SumInject
                && let Some(inj) = &hc.inject
            {
                // the up matvec, the stream sum and the inject projection in one launch
                hip.hc_up_sum_inject(
                    hc.up.weights(),
                    &c.q81x,
                    &c.xn,
                    &c.hc_cur,
                    (s.e, s.hc, s.rank),
                    inj.weights(),
                    &c.hc_inject,
                    s.hc,
                )?;
                return Ok(false);
            }
            hc.up.matvec_pre_q81(hip, &c.q81x, &c.hc_gate)?;
        }
    }
    let Some(inj) = &hc.inject else {
        hip.hc_sum_rows(&c.xn, &c.hc_gate, s.e, s.hc, &c.hc_cur, n)?;
        hip.fill_zero(&c.hc_inject, n * s.hc)?;
        return Ok(false);
    };
    if path.inject == Inject::InSum {
        // one launch for the stream sum and the inject projection (independent, both read `xn`)
        hip.hc_sum_inject(
            &c.xn,
            &c.hc_gate,
            s.e,
            s.hc,
            &c.hc_cur,
            inj.weights(),
            &c.hc_inject,
            s.hc,
        )?;
        return Ok(false);
    }
    let wrote81 = sum_q81(hip, c, s, n, q81_out)?;
    if !wrote81 {
        hip.hc_sum_rows(&c.xn, &c.hc_gate, s.e, s.hc, &c.hc_cur, n)?;
    }
    if path.inject == Inject::Last {
        // `xn` is still quantised into `b`: `hc_lo` took the separate `c` scratch
        inj.matvec_rows(hip, None, &c.xn, b, &c.hc_inject, n)?;
    }
    Ok(wrote81)
}

/// The quantised rows of the stream sum's output a one-token caller of `hc_mix_rows` wants written by the sum's own launch.
#[derive(Clone, Copy)]
enum SumQuant<'a> {
    /// None: the caller quantises (or does not need) the sum.
    No,
    /// The native Q8_1 row (the attention input).
    Q81(&'a Buffer),
    /// The decode FFN input's Q8_0 (when a matrix reads it), Q8_1 and Q8_K rows: `quantize_triple`'s outputs (S19-R169).
    Triple {
        q80: Option<(&'a Buffer, &'a Buffer)>,
        q81: &'a Buffer,
        q8k: (&'a Buffer, &'a Buffer),
    },
}

/// The stream sum and the wanted quantised rows of its output in one launch, when one token's row is wanted (see
/// `hc_mix_rows`). Returns whether it ran (the caller then skips its own quantiser).
fn sum_q81(
    hip: &Hip,
    c: &Chunk4,
    s: &Shape4,
    n: usize,
    q81_out: SumQuant<'_>,
) -> Result<bool, HipError> {
    match q81_out {
        SumQuant::Q81(q) if n == 1 && s.e.is_multiple_of(32) => {
            hip.hc_sum_q81((&c.xn, &c.hc_gate), (s.e, s.hc), (&c.hc_cur, q))?;
            Ok(true)
        }
        SumQuant::Triple { q80, q81, q8k } if n == 1 && s.e.is_multiple_of(256) && s.hc <= 64 => {
            hip.hc_sum_quantize_triple(
                (&c.xn, &c.hc_gate),
                (s.e, s.hc),
                &c.hc_cur,
                q80,
                Some(q81),
                Some(q8k),
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// The scaled silu of the rank vector (and its Q8_0 copy when the up matrix reads one).
fn hc_lo_silu(hip: &Hip, hc: &Hc4, c: &Chunk4, s: &Shape4, n: usize) -> Result<(), HipError> {
    if s.rank.is_multiple_of(32) && hc.up.needs_q8_0_input() {
        hip.silu_scale_quant(&c.hc_lo, n * s.rank, 1.0 / s.hc as f32, &c.q8c_d, &c.q8c_s)?;
    } else {
        hip.silu_scale(&c.hc_lo, n * s.rank, 1.0 / s.hc as f32)?;
    }
    Ok(())
}

impl HipQwen4<'_> {
    /// Whether `n` tokens can take the token-batched path: the whole model on the device with exact kernels, and every
    /// token in the dense attention range (the sparse selection runs per token on the device, S19-R111).
    fn chunk_ok(&self, n: usize) -> bool {
        let Some(c) = &self.chunk else { return false };
        if n == 0 || n > c.cap {
            return false;
        }
        // the device selection (`qsa_select` and its row forms) runs inside the chunk step, and each indexed layer splits
        // a chunk's attention rows at its own window (S19-R123); the host reference selection and the selection recorder
        // keep the one-token path past the narrowest window
        if !self.host_select && !self.record_selections {
            return true;
        }
        match self.index_hp {
            Some(_) => {
                let narrowest = self
                    .layers
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| {
                        matches!(l.as_ref().map(|x| &x.mixer), Some(Mixer4::Attn(a)) if a.index.is_some())
                    })
                    .map(|(il, _)| index_geom(self.index_hp, &self.ratios, il).width())
                    .min();
                narrowest.is_none_or(|w| self.pos + n <= w)
            }
            None => true,
        }
    }

    /// The token-batched step (see `HipQwen35::step_rows`) for the hyper-connected model: matvecs, norms, rope,
    /// attention and the MoE across the token rows; the delta-net, PLE conv and indexer pooling run the tokens in order;
    /// the exact host gates are one download per layer per chunk.
    /// The token-batched step plus its router trace: the trace of a step is written only after the step succeeded, so a
    /// failed (uncommitted) step leaves nothing in it, and a trace failure never fails the step.
    fn step_rows(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<f32>, HipError> {
        let pos0 = self.pos;
        let out = self.step_rows_inner(tokens, want_logits)?;
        self.row_steps += 1;
        if self.cpu_gen != 0 {
            // ADR 0060 D3/D6: prove the queued join ended before reading the host-visible status. A logits readback
            // ends some paths, but `want_logits = false` returns from the layer loop with the join (and a CPU
            // timeout/failure) possibly still pending; synchronise here for every path.
            self.hip.sync()?;
            // SAFETY: the cell of the live chunk; the stream sync above proved the join ended before this read.
            let word = unsafe {
                self.chunk.as_ref().map_or(0, |c| {
                    crate::cpu_pool::error_word(c.cpu_cell.ptr.cast::<f32>(), self.shape.e)
                })
            };
            if word != 0 {
                return Err(cpu_pool_error(word));
            }
        }
        self.write_trace(pos0, tokens);
        Ok(out)
    }

    fn write_trace(&mut self, pos0: usize, tokens: &[u32]) {
        let Some(t) = self.trace.as_mut().filter(|t| t.w.alive()) else {
            return;
        };
        let (n, used, layers) = (tokens.len(), self.shape.used, self.hp.n_layer);
        let Ok(all) = self.hip.download(&t.dev, layers * 2 * n * used * 4) else {
            self.trace = None;
            tracing::warn!(target: "strata::device", "route trace stopped: staging read-back failed");
            return;
        };
        let word = |k: usize| [all[4 * k], all[4 * k + 1], all[4 * k + 2], all[4 * k + 3]];
        t.w.begin_rows(pos0, tokens);
        let m = n * used;
        for il in 0..layers {
            let at = il * 2 * m;
            let ids: Vec<i32> = (0..m).map(|k| i32::from_le_bytes(word(at + k))).collect();
            let wts: Vec<f32> = (0..m)
                .map(|k| f32::from_le_bytes(word(at + m + k)))
                .collect();
            t.w.layer_rows(il, pos0, &ids, &wts);
        }
    }

    fn step_rows_inner(&mut self, tokens: &[u32], want_logits: bool) -> Result<Vec<f32>, HipError> {
        self.check_stager_usable()?;
        let n = tokens.len();
        if !self.chunk_ok(n) {
            return Err(HipError::Unsupported(
                "this chunk needs the one-token path (CPU layers, or sparse attention)".into(),
            ));
        }
        let s = &self.shape;
        let c = self.chunk.as_ref().expect("checked");
        whole_model::check_prompt(tokens, self.pos, self.context, s.vocab)?;
        // before anything is fed: the head of the rows comes after the state has moved
        if want_logits && n > MAX_VERIFY_ROWS {
            return Err(HipError::Unsupported(format!(
                "a verify window of {n} rows exceeds the {MAX_VERIFY_ROWS}-row head buffer"
            )));
        }
        self.experts.note_rows(n as u64);
        let pos0 = self.pos;
        let t0 = std::time::Instant::now();
        let hip = &self.hip;
        let hp = &self.hp;
        // S19-R121: a prompt chunk on the grouped expert launches copies each layer's host-cached experts to the device
        // on a second stream while the layer before it runs. Off with a dump or the up-mask emulation.
        let stage_on = n >= STAGE_MIN_ROWS
            && c.grouped
            && self.stage_mib > 0
            && hip.host_expert_cache_enabled()
            && self.dump.is_none()
            && self.emu_tau.is_none();
        if let Some(st) = self.stager.as_mut()
            && st.pending()
        {
            // an earlier chunk stopped with a layer staged: its copies end before this call touches a host cache
            st.quiesce()?;
        }
        if stage_on && self.stager.is_none() {
            let table_len = self
                .layers
                .iter()
                .flatten()
                .flat_map(|l| [&l.moe.gate, &l.moe.up, &l.moe.down])
                .map(Mat::table_len)
                .max()
                .unwrap_or(0);
            if table_len > 0 {
                match crate::expert_stage::ExpertStager::new(
                    hip,
                    (self.stage_mib << 20) / 2,
                    table_len,
                ) {
                    Ok(st) => self.stager = Some(st),
                    // no room on the card: the grouped launches read the host experts in place, as without the staging
                    Err(_) => self.stage_mib = 0,
                }
            }
        }
        if stage_on
            && let Some(st) = self.stager.as_mut()
            && let Some(l0) = self.layers.first().and_then(Option::as_ref)
        {
            st.stage(hip, 0, [&l0.moe.gate, &l0.moe.up, &l0.moe.down])?;
        }
        // the embeddings, one host-dequantised row per token, repeated into the hyper-connection streams
        let rows = embed_rows((self.tok_kind, self.tok), s.e, tokens, None)?;
        hip.upload_f32(&c.x, &rows)?;
        hip.repeat_rows(&c.x, s.e, s.hc, &c.res, n)?;
        // The PLE layer's per-token embeddings and the token history advance in token order on a *local* view: the
        // device work below can fail, and a failure must not leave `cpu_state` ahead of the device KV (a retry would
        // append the tokens a second time). Only `pos` and `prev` are used here (`ple_embedding_for` reads `prev`).
        let mut view = strata_engine::model4::SeqState4 {
            pos: self.cpu_state.pos,
            layers: Vec::new(),
            ple_hist: Vec::new(),
            prev: self.cpu_state.prev.clone(),
        };
        // the PLE rows are gathered on the host (table reads: ~1 ms per token with the streamed table), so they are
        // looked up at the PLE layer, after the layers before it are enqueued, not before the first launch: the device
        // runs those layers meanwhile instead of idling (decode trace: the gap between the embedding repeat and the
        // first norm was the whole lookup)
        let ple_start_prev = view.prev.clone();
        for (i, &token) in tokens.iter().enumerate() {
            view.pos = (pos0 + i) as u32;
            self.cpu.advance(&mut view, token);
        }
        let mut carry = false;
        for il in 0..hp.n_layer {
            if let (Some(ple), Some(hist), Some(ph)) = (&self.ple, &self.ple_hist, &self.ple_hp)
                && ph.layer == il
            {
                // The token history each row sees (it advances in token order, a short window), then the table reads of the
                // rows in parallel: ~40-90 ms a 2,048-row chunk on one thread, with the device idle (the gap between the
                // layer before the PLE step and the first PLE launch in the prefill trace). Each row depends only on its
                // own window, so the rows are the same bytes in the same order.
                let mut pv = strata_engine::model4::SeqState4 {
                    pos: self.cpu_state.pos,
                    layers: Vec::new(),
                    ple_hist: Vec::new(),
                    prev: ple_start_prev.clone(),
                };
                let mut windows: Vec<Vec<i64>> = Vec::with_capacity(n);
                for &token in tokens {
                    windows.push(pv.prev.clone());
                    self.cpu.advance(&mut pv, token);
                }
                let cpu = &self.cpu;
                let rows: Vec<Option<Vec<f32>>> = {
                    use rayon::prelude::*;
                    windows
                        .into_par_iter()
                        .zip(tokens.par_iter())
                        .enumerate()
                        .map(|(i, (prev, &token))| {
                            let view = strata_engine::model4::SeqState4 {
                                pos: (pos0 + i) as u32,
                                layers: Vec::new(),
                                ple_hist: Vec::new(),
                                prev,
                            };
                            cpu.ple_embedding_for(&view, token)
                        })
                        .collect()
                };
                let mut ple_rows = Vec::with_capacity(n * s.e);
                for emb in rows.into_iter().flatten() {
                    ple_rows.extend_from_slice(&emb);
                }
                if ple_rows.len() != n * s.e {
                    return Err(HipError::Invalid(
                        "the PLE rows are not one per token".into(),
                    ));
                }
                hip.upload_f32(&c.ple_x, &ple_rows)?;
                hip.quantize_q8_0(&c.ple_x, &c.q8a_d, &c.q8a_s, n * s.e)?;
                let a = Some((&c.q8a_d, &c.q8a_s));
                ple.key.matvec_rows(hip, None, &c.ple_x, a, &c.ple_kqc, n)?;
                ple.value
                    .matvec_rows(hip, None, &c.ple_x, a, &c.ple_value, n)?;
                hip.hc_norm_rows(
                    &c.ple_kqc,
                    &ple.norm_key,
                    s.e,
                    s.hc,
                    hp.eps,
                    &c.ple_gated,
                    n,
                )?;
                // the key rows are normed into `ple_gated` above: their buffer takes the query norm
                hip.hc_norm_rows(&c.res, &ple.norm_query, s.e, s.hc, hp.eps, &c.ple_kqc, n)?;
                let scale = 1.0 / (s.e as f32).sqrt();
                hip.ple_gates_rows(&c.ple_gated, &c.ple_kqc, s.e, s.hc, scale, &c.ple_gates, n)?;
                hip.ple_gated_rows(&c.ple_value, &c.ple_gates, s.e, s.hc, &c.ple_gated, n)?;
                hip.hc_norm_rows(
                    &c.ple_gated,
                    &ple.norm_conv,
                    s.e,
                    s.hc,
                    hp.eps,
                    &c.ple_norm,
                    n,
                )?;
                hip.ple_conv_rows(
                    hist,
                    &c.ple_norm,
                    &ple.conv_w,
                    // the query norm is dead once the gates are made: its buffer takes the conv output
                    &c.ple_kqc,
                    s.hc * s.e,
                    ph.conv_kernel,
                    ph.ngram,
                    n,
                )?;
                hip.ple_add(&c.res, &c.ple_gated, &c.ple_kqc, n * s.hc * s.e)?;
            }
            let layer = self.layers[il].as_ref().expect("device layer weights");
            // the previous layer's write-back was left for this norm when no PLE step sits between them
            let carried = std::mem::take(&mut carry);
            let prev = carried.then_some((&c.ffn, &c.hc_inject));
            // the Q8_1 row of the mixer input rides on the stream sum when the mixer reads it as it is (one launch less)
            let want81 = match &layer.mixer {
                Mixer4::Linear(l) => n == 1 && share_q81(&[&l.qkv, &l.gate], s.e),
                Mixer4::Attn(a) => n == 1 && share_q81(&[&a.q, &a.k, &a.v], s.e),
            };
            let q81_ready = hc_mix_rows(
                hip,
                &layer.hc_attn,
                c,
                s,
                hp.eps,
                n,
                prev,
                (
                    self.fuse_quant,
                    if want81 {
                        SumQuant::Q81(&c.q81x)
                    } else {
                        SumQuant::No
                    },
                ),
            )?;
            if let Some(d) = self.dump.as_mut() {
                dump_dense(d, hip, Kind::MixIn, il, pos0, n, s.e, &c.hc_cur)?;
            }
            // the Q8_0 copy of `hc_cur` is read only by matrices of the Q8_0 family that the native matvec does not take
            let mixer_needs_a8 = match &layer.mixer {
                Mixer4::Attn(a) => {
                    [&a.q, &a.k, &a.v].iter().any(|m| m.needs_q8_0_input())
                        || a.index.as_ref().is_some_and(|i| {
                            i.k_proj.needs_q8_0_input() || i.q_proj.needs_q8_0_input()
                        })
                }
                Mixer4::Linear(l) => [&l.qkv, &l.gate, &l.beta, &l.alpha]
                    .iter()
                    .any(|m| m.needs_q8_0_input()),
            };
            if mixer_needs_a8 {
                hip.quantize_q8_0(&c.hc_cur, &c.q8a_d, &c.q8a_s, n * s.e)?;
            }
            let a8 = Some((&c.q8a_d, &c.q8a_s));
            let b8 = Some((&c.q8b_d, &c.q8b_s));
            match &layer.mixer {
                Mixer4::Attn(a) => {
                    // the indexer's keys and pooled blocks (the dense range needs no selection)
                    if let Some(idx) = &a.index {
                        let geom = index_geom(self.index_hp, &self.ratios, il);
                        let (dim, ratio) = (geom.dim, geom.ratio);
                        idx.k_proj
                            .matvec_rows(hip, None, &c.hc_cur, a8, &c.idx_k, n)?;
                        hip.indexer_append_rows(&idx.raw, &c.idx_k, pos0, dim, n)?;
                        // every block the chunk completes, in two launches (S19-R122)
                        hip.indexer_pool_chunk(
                            &idx.raw,
                            &idx.pooled,
                            pos0,
                            n,
                            ratio,
                            dim,
                            &idx.k_norm,
                            hp.n_rot,
                            hp.eps,
                            self.theta_scale,
                        )?;
                    }
                    if n == 1 && share_q81(&[&a.q, &a.k, &a.v], s.e) {
                        if !q81_ready {
                            hip.quantize_q8_1_native(&c.hc_cur, &c.q81x, s.e)?;
                        }
                        a.q.matvec_pre_q81(hip, &c.q81x, &c.qfull)?;
                        // k and v read the same Q8_1 row as q and write their own buffers: no barrier needed between them
                        any_order_group(hip, || {
                            a.k.matvec_pre_q81(hip, &c.q81x, &c.kraw)?;
                            a.v.matvec_pre_q81(hip, &c.q81x, &c.vraw)
                        })?;
                    } else {
                        // q, k and v read one fp16 copy of the rows (S19-R127)
                        let _share = hip.gemm_share_input(&c.hc_cur, n * s.e);
                        a.q.matvec_rows(hip, None, &c.hc_cur, a8, &c.qfull, n)?;
                        a.k.matvec_rows(hip, None, &c.hc_cur, a8, &c.kraw, n)?;
                        a.v.matvec_rows(hip, None, &c.hc_cur, a8, &c.vraw, n)?;
                    }
                    hip.split_qgate_rows(&c.qfull, &c.q, &c.gate_a, hp.n_head, hp.head_dim, n)?;
                    hip.qk_norm_rope_rows(
                        &c.q,
                        &a.q_norm,
                        hp.n_head,
                        hp.head_dim,
                        hp.n_rot,
                        hp.eps,
                        pos0,
                        self.theta_scale,
                        self.sections.as_ref(),
                        &c.q,
                        n,
                    )?;
                    hip.qk_norm_rope_rows(
                        &c.kraw,
                        &a.k_norm,
                        hp.n_head_kv,
                        hp.head_dim,
                        hp.n_rot,
                        hp.eps,
                        pos0,
                        self.theta_scale,
                        self.sections.as_ref(),
                        &c.k,
                        n,
                    )?;
                    let State4::Attn(cache) = self.states[il].as_ref().expect("attention state")
                    else {
                        return Err(HipError::Invalid("attention state kind".into()));
                    };
                    hip.kv_append_rows(
                        &c.k,
                        &c.vraw,
                        &cache.k,
                        &cache.v,
                        hp.n_head_kv,
                        hp.head_dim,
                        pos0,
                        n,
                    )?;
                    // one token past the indexer's window: the sparse selection over the pooled blocks (the one-token
                    // path's `device_layer` does the same with its own buffers), attention over the chosen cells only
                    let geom = index_geom(self.index_hp, &self.ratios, il);
                    let (heads, dim, ratio, width) =
                        (geom.n_head, geom.dim, geom.ratio, geom.width());
                    let n_cells = pos0 + 1;
                    // the rows inside this layer's dense window attend to every cell and the rest select, so a chunk may
                    // cross the window (S19-R123): each row gets the arithmetic of a chunk cut there (the dense rows' bound
                    // is the cells they attend, `pos0 + dense`, as that chunk's would be)
                    let dense = if a.index.is_some() {
                        geom.dense_rows(pos0, n)
                    } else {
                        n
                    };
                    if dense <= c.acap && dense > 0 {
                        hip.attention_rows_gated(
                            &c.q,
                            &cache.k,
                            &cache.v,
                            &c.gate_a,
                            pos0 + 1,
                            hp.n_head,
                            hp.n_head_kv,
                            hp.head_dim,
                            &c.scores,
                            // exactly the cells attended: the split-KV kernel (it needs a wider stride for its partials) sums
                            // the softmax in another order, which changed the greedy text on the IQ2_XS pack for +0.7% speed
                            pos0 + dense,
                            &c.att,
                            dense,
                        )?;
                    } else if dense > 0 {
                        // more dense rows than the scores scratch holds: the queries go through it in sub-blocks (each row
                        // attends to the same cells as in one launch, so the result is the same bits)
                        let qd = s.qdim / 2;
                        let mut r0 = 0;
                        while r0 < dense {
                            let rn = (dense - r0).min(c.acap);
                            // the sub-block's rows of the chunk buffers, read and written in place
                            let sub_q = crate::chunk::view(&c.q, r0 * qd, rn * qd);
                            let sub_g = crate::chunk::view(&c.gate_a, r0 * qd, rn * qd);
                            let sub_o = crate::chunk::view(&c.att, r0 * qd, rn * qd);
                            hip.attention_rows_gated(
                                &sub_q,
                                &cache.k,
                                &cache.v,
                                &sub_g,
                                pos0 + r0 + 1,
                                hp.n_head,
                                hp.n_head_kv,
                                hp.head_dim,
                                &c.scores,
                                pos0 + dense,
                                &sub_o,
                                rn,
                            )?;
                            r0 += rn;
                        }
                    }
                    // the rows past the window (row `dense` on; cell counts `n_cells + row`)
                    match a.index.as_ref().filter(|_| dense < n) {
                        Some(idx) if n == 1 => {
                            let w = &self.work;
                            idx.q_proj
                                .matvec_rows(hip, None, &c.hc_cur, a8, &w.idx_q, 1)?;
                            hip.qk_norm_rope(
                                &w.idx_q,
                                &idx.q_norm,
                                heads,
                                dim,
                                hp.n_rot,
                                hp.eps,
                                pos0 as u32,
                                self.theta_scale,
                                self.sections.as_ref(),
                                &w.idx_qn,
                            )?;
                            let n_blocks = geom.blocks(n_cells);
                            hip.indexer_scores(
                                &w.idx_qn,
                                &idx.pooled,
                                n_blocks,
                                heads,
                                dim,
                                &idx.scores,
                            )?;
                            let n_sel =
                                hip.qsa_select(&idx.scores, &w.cells, n_cells, ratio, width)?;
                            self.qsa_calls += 1;
                            // SAFETY: `w.cells` was just written by `qsa_select` with `n_sel` cell indices in
                            // `0..n_cells`; the cache holds `context` cells and `n_cells <= context`.
                            unsafe {
                                hip.attention(
                                    &c.q,
                                    &cache.k,
                                    &cache.v,
                                    Some(&c.gate_a),
                                    Some(&w.cells),
                                    n_sel,
                                    hp.n_head,
                                    hp.n_head_kv,
                                    hp.head_dim,
                                    &c.scores,
                                    &c.att,
                                )?;
                            }
                        }
                        Some(idx)
                            if c.q_hd == heads * dim
                                && c.q_hd > 0
                                && width <= c.q_width
                                && geom.blocks(n_cells + n) <= c.q_stride =>
                        {
                            // a chunk past the window, batched (ADR 0051 step 3): the indexer queries of every row, then per
                            // sub-block of rows the block scores, the cell lists and the attention over them, each in one
                            // launch for the rows, the same arithmetic as the per-token loop below
                            let qd = s.qdim / 2;
                            idx.q_proj
                                .matvec_rows(hip, None, &c.hc_cur, a8, &c.idx_q, n)?;
                            hip.qk_norm_rope_rows(
                                &c.idx_q,
                                &idx.q_norm,
                                heads,
                                dim,
                                hp.n_rot,
                                hp.eps,
                                pos0,
                                self.theta_scale,
                                self.sections.as_ref(),
                                &c.idx_qn,
                                n,
                            )?;
                            let mut r0 = dense;
                            while r0 < n {
                                let rn = (n - r0).min(c.qcap);
                                // the sub-block's rows of the chunk buffers, read and written in place
                                let sub_iq =
                                    crate::chunk::view(&c.idx_qn, r0 * c.q_hd, rn * c.q_hd);
                                let sub_q = crate::chunk::view(&c.q, r0 * qd, rn * qd);
                                let sub_g = crate::chunk::view(&c.gate_a, r0 * qd, rn * qd);
                                let sub_o = crate::chunk::view(&c.att, r0 * qd, rn * qd);
                                hip.indexer_scores_rows(
                                    &sub_iq,
                                    &idx.pooled,
                                    (n_cells + r0, ratio, rn),
                                    (heads, dim),
                                    &c.q_sc,
                                    c.q_stride,
                                )?;
                                hip.qsa_select_rows(
                                    &c.q_sc,
                                    &c.q_cells,
                                    (n_cells + r0, ratio, width, rn),
                                    c.q_stride,
                                )?;
                                // SAFETY: `c.q_cells` was just written by `qsa_select_rows` for these `rn` rows, so every
                                // one of its `rn * width` cells is a valid index below `n_cells + r0 + rn <= context`
                                // cells, and both caches hold `context` cells.
                                unsafe {
                                    hip.attention_cell_rows(
                                        (&sub_q, &cache.k, &cache.v),
                                        Some(&sub_g),
                                        &c.q_cells,
                                        width,
                                        (hp.n_head, hp.n_head_kv, hp.head_dim),
                                        &c.q_att,
                                        &sub_o,
                                        rn,
                                    )?;
                                }
                                self.qsa_calls += rn;
                                r0 += rn;
                            }
                        }
                        Some(idx) => {
                            // without the batched scratch: each token past the window selects and attends over its own
                            // cells with the one-token buffers; the projections, the KV append and everything after stay
                            // batched
                            let w = &self.work;
                            let qd = s.qdim / 2;
                            for t in dense..n {
                                let cells_t = n_cells + t;
                                hip.copy_range(&c.hc_cur, t * s.e, &w.hc_cur, s.e)?;
                                hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
                                let q1 = Some((&w.q8d, &w.q8s));
                                idx.q_proj
                                    .matvec_rows(hip, None, &w.hc_cur, q1, &w.idx_q, 1)?;
                                hip.qk_norm_rope(
                                    &w.idx_q,
                                    &idx.q_norm,
                                    heads,
                                    dim,
                                    hp.n_rot,
                                    hp.eps,
                                    (pos0 + t) as u32,
                                    self.theta_scale,
                                    self.sections.as_ref(),
                                    &w.idx_qn,
                                )?;
                                hip.indexer_scores(
                                    &w.idx_qn,
                                    &idx.pooled,
                                    geom.blocks(cells_t),
                                    heads,
                                    dim,
                                    &idx.scores,
                                )?;
                                let n_sel =
                                    hip.qsa_select(&idx.scores, &w.cells, cells_t, ratio, width)?;
                                self.qsa_calls += 1;
                                hip.copy_range(&c.q, t * qd, &w.q, qd)?;
                                hip.copy_range(&c.gate_a, t * qd, &w.gate_a, qd)?;
                                // SAFETY: `w.cells` was just written by `qsa_select` over `cells_t = n_cells + t <= context`
                                // cells, so its `n_sel` entries index those cache cells.
                                unsafe {
                                    hip.attention(
                                        &w.q,
                                        &cache.k,
                                        &cache.v,
                                        Some(&w.gate_a),
                                        Some(&w.cells),
                                        n_sel,
                                        hp.n_head,
                                        hp.n_head_kv,
                                        hp.head_dim,
                                        &w.scores,
                                        &w.att,
                                    )?;
                                }
                                hip.copy_at(&w.att, &c.att, t * qd, qd)?;
                            }
                        }
                        None => {}
                    }
                    if let Some(d) = self.dump.as_mut() {
                        dump_dense(d, hip, Kind::MixOutIn, il, pos0, n, s.qdim / 2, &c.att)?;
                    }
                    if a.o.needs_q8_0_input() {
                        hip.quantize_q8_0(&c.att, &c.q8b_d, &c.q8b_s, n * s.qdim / 2)?;
                    }
                    a.o.matvec_rows(hip, None, &c.att, b8, &c.block, n)?;
                }
                Mixer4::Linear(l) => {
                    let shared81 = n == 1 && share_q81(&[&l.qkv, &l.gate], s.e);
                    // a prompt chunk: qkv, gate, beta and alpha read one fp16 copy of the rows (S19-R127), until the
                    // guard drops after them
                    let share = (n > 1).then(|| hip.gemm_share_input(&c.hc_cur, n * s.e));
                    if shared81 {
                        // both read `hc_cur`: one Q8_1 quantisation for the pair (the stream sum made it when it could)
                        if !q81_ready {
                            hip.quantize_q8_1_native(&c.hc_cur, &c.q81x, s.e)?;
                        }
                        l.qkv.matvec_pre_q81(hip, &c.q81x, &c.qkv)?;
                        any_order_group(hip, || l.gate.matvec_pre_q81(hip, &c.q81x, &c.z))?;
                    } else {
                        l.qkv.matvec_rows(hip, None, &c.hc_cur, a8, &c.qkv, n)?;
                        l.gate.matvec_rows(hip, None, &c.hc_cur, a8, &c.z, n)?;
                    }
                    if l.beta.pair_bf16_ok(&l.alpha) {
                        l.beta.matvec_rows_pair_bf16(
                            &l.alpha,
                            hip,
                            &c.hc_cur,
                            (&c.beta_raw, &c.alpha_raw),
                            n,
                        )?;
                    } else if shared81 && share_q81(&[&l.beta, &l.alpha], s.e) {
                        // the same `hc_cur` row, already quantised for the qkv/gate pair
                        any_order_group(hip, || {
                            if self.fuse_quant && l.beta.pairs_pre_q81(&l.alpha) {
                                l.beta.matvec_pre_q81_pair(
                                    &l.alpha,
                                    hip,
                                    &c.q81x,
                                    &c.beta_raw,
                                    &c.alpha_raw,
                                )
                            } else {
                                l.beta.matvec_pre_q81(hip, &c.q81x, &c.beta_raw)?;
                                l.alpha.matvec_pre_q81(hip, &c.q81x, &c.alpha_raw)
                            }
                        })?;
                    } else {
                        l.beta
                            .matvec_rows(hip, None, &c.hc_cur, a8, &c.beta_raw, n)?;
                        l.alpha
                            .matvec_rows(hip, None, &c.hc_cur, a8, &c.alpha_raw, n)?;
                    }
                    drop(share);
                    let nv = hp.n_v;
                    let State4::Linear(st) = self.states[il].as_ref().expect("linear state") else {
                        return Err(HipError::Invalid("linear state kind".into()));
                    };
                    let key = hp.n_k * hp.ssm_head;
                    let scale = 1.0 / (hp.ssm_head as f32).sqrt();
                    if self.fuse_quant
                        && n == 1
                        && hp.ssm_head == 128
                        && (2 * hp.n_k).is_multiple_of(2)
                    {
                        // one decode token: the conv, the gate scalars and the q/k normalisation in one launch
                        hip.gdn_conv_gates_l2(
                            (&st.conv, &c.qkv, &l.conv_w, &c.conv_out),
                            (s.conv_dim, hp.conv_kernel),
                            (
                                &c.beta_raw,
                                &c.alpha_raw,
                                &l.dt_dev,
                                &l.a_dev,
                                &c.beta,
                                &c.g,
                            ),
                            nv,
                            (2 * hp.n_k, hp.eps, hp.n_k, scale),
                        )?;
                    } else {
                        // the conv (reads `qkv`) and the gate scalars (read `beta`/`alpha`) are independent: one launch
                        hip.gdn_conv_gates_rows(
                            (&st.conv, &c.qkv, &l.conv_w, &c.conv_out),
                            (s.conv_dim, hp.conv_kernel),
                            (
                                &c.beta_raw,
                                &c.alpha_raw,
                                &l.dt_dev,
                                &l.a_dev,
                                &c.beta,
                                &c.g,
                            ),
                            nv,
                            n,
                        )?;
                        // q and k are adjacent: one launch normalises both and scales q
                        hip.gdn_l2_scale_rows(
                            &c.conv_out,
                            2 * hp.n_k,
                            hp.ssm_head,
                            hp.eps,
                            s.conv_dim,
                            n,
                            hp.n_k,
                            scale,
                        )?;
                    }
                    // S19-R143: the out projection reads the Q8_1 row the delta launch writes (one launch fewer)
                    let out_q81 = self.fuse_quant
                        && n == 1
                        && hp.ssm_head == 128
                        && self.dump.is_none()
                        && l.out.fast_q81_ok()
                        && !l.out.needs_q8_0_input()
                        && l.out.cols() == s.vdim
                        && s.vdim == nv * 128;
                    if self.fuse_quant && n == 1 && hp.ssm_head == 128 {
                        // one decode token: the delta rule with the gated head norm as its epilogue
                        hip.gdn_delta_norm_gate_q81(
                            (&st.s, &c.conv_out),
                            (0, key, 2 * key, s.conv_dim),
                            (&c.g, &c.beta, &c.z, &l.norm),
                            (hp.eps, true),
                            (&c.normed, out_q81.then_some(&c.q81xn)),
                            (nv, hp.n_k),
                        )?;
                    } else {
                        hip.gdn_delta_rows(
                            &st.s,
                            &c.conv_out,
                            (0, key, 2 * key),
                            s.conv_dim,
                            &c.g,
                            &c.beta,
                            &c.delta,
                            nv,
                            hp.n_k,
                            hp.ssm_head,
                            n,
                        )?;
                        hip.gdn_norm_gate_rows(
                            &c.delta,
                            &c.z,
                            &l.norm,
                            hp.eps,
                            nv,
                            hp.ssm_head,
                            true,
                            &c.normed,
                            n,
                        )?;
                    }
                    if let Some(d) = self.dump.as_mut() {
                        dump_dense(d, hip, Kind::MixOutIn, il, pos0, n, s.vdim, &c.normed)?;
                    }
                    if out_q81 {
                        l.out.matvec_pre_q81(hip, &c.q81xn, &c.block)?;
                    } else {
                        if l.out.needs_q8_0_input() {
                            hip.quantize_q8_0(&c.normed, &c.q8b_d, &c.q8b_s, n * s.vdim)?;
                        }
                        l.out.matvec_rows(hip, None, &c.normed, b8, &c.block, n)?;
                    }
                }
            }
            // the FFN half: the attention block's write-back and the norm in one launch
            let any_q80 = [
                &layer.moe.router,
                &layer.moe.gate,
                &layer.moe.up,
                &layer.moe.sh_gate,
                &layer.moe.sh_up,
                &layer.moe.sh_gate_inp,
            ]
            .iter()
            .any(|m| m.needs_q8_0_input());
            let host_cache = hip.host_expert_cache_enabled();
            let path = ExpertPath::of(
                n,
                &Experts {
                    used: s.used,
                    e: s.e,
                    n_ff: hp.n_ff,
                    q8k: layer.moe.gate.wants_q8_k() && layer.moe.up.wants_q8_k(),
                    pairs: layer.moe.gate.pairs_with(&layer.moe.up),
                    down_q80: layer.moe.down.wants_q8_0(),
                },
                &Mode {
                    window_seq: self.window_seq,
                    window_overlap: self.window_overlap,
                    host_cache,
                    cpu_pool: self.cpu_experts > 0,
                    probed: self.dump.is_some() || self.emu_tau.is_some(),
                },
            );
            // one decode token on the host cache: the Q8_0, Q8_1 and Q8_K rows of the FFN input come from
            // one launch instead of three
            let fuse3 = path.one_cached
                && path.q8k_row
                && self.fuse_quant
                && share_q81(&[&layer.moe.sh_gate, &layer.moe.sh_up], s.e);
            let q80 = any_q80.then_some((&c.q8a_d, &c.q8a_s));
            // S19-R169: the stream sum writes the three rows itself when its own launch is the separate sum
            let fused3 = hc_mix_rows(
                hip,
                &layer.hc_ffn,
                c,
                s,
                hp.eps,
                n,
                Some((&c.block, &c.hc_inject)),
                (
                    self.fuse_quant,
                    if fuse3 && self.sum_triple {
                        SumQuant::Triple {
                            q80,
                            q81: &c.q81x,
                            q8k: (&c.q8k_d, &c.q8k_s),
                        }
                    } else {
                        SumQuant::No
                    },
                ),
            )?;
            if fuse3 && !fused3 {
                hip.quantize_triple(
                    &c.hc_cur,
                    s.e,
                    q80,
                    Some(&c.q81x),
                    Some((&c.q8k_d, &c.q8k_s)),
                )?;
            } else if !fuse3 && any_q80 {
                hip.quantize_q8_0(&c.hc_cur, &c.q8a_d, &c.q8a_s, n * s.e)?;
            }
            let a8 = Some((&c.q8a_d, &c.q8a_s));
            let b8 = Some((&c.q8b_d, &c.q8b_s));
            let moe = &layer.moe;
            // one token on the CPU pool path, with the counts fused into the publish and nothing reading the ids before it: the
            // router, its selection and the publish run as one launch at the publish (S19-R137)
            let route_fused = self.route_pub
                && path.pool
                && self.trace.is_none()
                && self.fuse_quant
                && hip.fast_matvec()
                && s.experts <= 512
                && s.used <= 64
                && moe.router.f32_fast_weights().is_some();
            // the shared expert's gate scalar, one F32 row on the same input, rides on the fused launch as one more block (S19-R138)
            let gate_w = moe.sh_gate_inp.f32_fast_weights().filter(|_| {
                route_fused && moe.sh_gate_inp.rows() == 1 && moe.sh_gate_inp.cols() == s.e
            });
            if !route_fused {
                moe.router
                    .matvec_rows(hip, None, &c.hc_cur, a8, &c.logits, n)?;
                hip.router_rows(
                    &c.logits, s.experts, s.used, true, &c.probs, &c.ids, &c.wts, n,
                )?;
            }
            let mut dump_ids: Option<Vec<i32>> = None;
            if let Some(d) = self.dump.as_mut() {
                dump_dense(d, hip, Kind::FfnIn, il, pos0, n, s.e, &c.hc_cur)?;
                dump_ids = Some(dump_route(d, hip, il, pos0, n, s.used, &c.ids, &c.wts)?);
            }
            // one decode token on the host cache: the ids' publish kernel does the counting (one launch less)
            let count_fused = path.one_cached && self.fuse_quant;
            if !count_fused
                && !(self.in_prefill && !self.count_prompt_routes)
                && let Some(r) = &self.routes
            {
                r.note(hip, il, &c.ids, n, s.used)?;
            }
            if let Some(t) = self.trace.as_ref().filter(|t| t.w.alive()) {
                let at = il * 2 * n * s.used;
                hip.copy_at(&c.ids, &t.dev, at, n * s.used)?;
                hip.copy_at(&c.wts, &t.dev, at + n * s.used, n * s.used)?;
            }
            // Q5: the host LRU stages every selected expert that is not device-resident; the ids have to come back
            // once per layer for the cache to know what to load.
            // one token on the host cache: the ids come back through an event so the shared expert (independent of
            // them) runs on the device while the host stages the routed experts and queues their launches
            // a verify window on the per-token expert path overlaps the same way: its ids read back while the shared
            // expert runs for every row
            let overlap = path.overlap;
            // the CPU expert pool (S08-R014) needs the weights and the input on the host too, fetched with the ids
            let pool = path.pool;
            // the expert input's Q8_K quantisation does not depend on the routing: queue it before the host waits for the ids,
            // so one launch fewer sits between the ids arriving and the expert launches
            let q8k_queued = path.one_cached && !pool && path.q8k_row;
            if q8k_queued && !fuse3 {
                hip.quantize_q8_k(&c.hc_cur, &c.q8k_d, &c.q8k_s, s.e)?;
            }
            let mut axpy_done = false;
            let mut defer_combine = false;
            let host_ids = if overlap {
                let counted = count_fused
                    .then(|| self.routes.as_ref().map(|r| (r, il)))
                    .flatten();
                if let (true, Some(rw)) = (route_fused, moe.router.f32_fast_weights()) {
                    c.fetch.begin_routed(
                        hip,
                        (rw, &c.hc_cur, s.e, s.experts, s.used, true),
                        (&c.logits, &c.probs, &c.ids, &c.wts),
                        counted,
                        [(&c.fetch_w, s.used * 4), (&c.fetch_x, s.e * 4)],
                        (&c.route_done, gate_w.map(|w2| (w2, &c.sscalar))),
                    )?;
                    self.route_pub_launches = self.route_pub_launches.wrapping_add(1);
                } else if pool {
                    c.fetch.begin_with(
                        hip,
                        (&c.ids, n * s.used * 4, counted),
                        [
                            (&c.fetch_w, &c.wts, s.used * 4),
                            (&c.fetch_x, &c.hc_cur, s.e * 4),
                        ],
                    )?;
                } else {
                    c.fetch.begin(hip, &c.ids, n * s.used * 4, counted)?;
                }
                shared_expert(
                    hip,
                    moe,
                    &c.hc_cur,
                    a8,
                    (&c.sgate, &c.sup, (&c.q8s_d, &c.q8s_s)),
                    (&c.q81x, fuse3, self.fuse_quant && n == 1),
                    (&c.stmp, gate_w.is_none().then_some(&c.sscalar)),
                    hp.n_sh,
                    n,
                )?;
                Some(c.fetch.finish_i32(n * s.used)?)
            } else if host_cache {
                Some(hip.download_i32(&c.ids, n * s.used)?)
            } else {
                None
            };
            // the layer's staged slot (S19-R121): its copies end before the host cache below can evict what they read
            let staged_slot = match self.stager.as_mut() {
                Some(st) if stage_on => st.take(hip, il)?,
                _ => None,
            };
            if let Some(ids) = &host_ids {
                let mut unique: Vec<usize> = ids.iter().map(|&x| x as usize).collect();
                unique.sort_unstable();
                unique.dedup();
                // The layer's own set is the keep set: a shrink during this layer must not evict what it is about
                // to read.
                moe.gate.hint_host(&unique);
                moe.up.hint_host(&unique);
                moe.down.hint_host(&unique);
                moe.gate.ensure_host(hip, &unique, &unique)?;
                moe.up.ensure_host(hip, &unique, &unique)?;
                moe.down.ensure_host(hip, &unique, &unique)?;
            }
            // the CPU's slots (a fixed rule on the ids) and the device's list of the others
            let mut cpu: Option<(Vec<usize>, Vec<f32>, Vec<f32>)> = None;
            let mut early: Option<crate::cpu_pool::Inflight> = None;
            if pool && let Some(ids) = &host_ids {
                let (w, x) = (c.fetch_w.finish_f32(s.used)?, c.fetch_x.finish_f32(s.e)?);
                let idsu: Vec<usize> = ids.iter().map(|&v| v as usize).collect();
                let slots = crate::cpu_pool::pick(&idsu, self.cpu_experts, |id| {
                    moe.gate.expert_on_host(id)
                });
                let host_routed = idsu
                    .iter()
                    .filter(|&&id| moe.gate.expert_on_host(id))
                    .count();
                self.pool_stats.note_layer(host_routed, slots.len());
                if self.split_shadow && n == 1 {
                    shadow_split(hip, moe, c, &idsu, &w, &slots, self.cpu_experts, s.used)?;
                }
                if !slots.is_empty() {
                    let keep: Vec<usize> = (0..s.used).filter(|k| !slots.contains(k)).collect();
                    let kid: Vec<u8> = keep.iter().flat_map(|&k| ids[k].to_le_bytes()).collect();
                    let kw: Vec<u8> = keep.iter().flat_map(|&k| w[k].to_le_bytes()).collect();
                    if !keep.is_empty() {
                        // pinned host lists the expert kernels read over the bus: no copy launches (see `write_host`)
                        c.ids_g.write_host(&kid)?;
                        c.wts_g.write_host(&kw)?;
                    }
                    let cids: Vec<usize> = slots.iter().map(|&k| idsu[k]).collect();
                    let cw: Vec<f32> = slots.iter().map(|&k| w[k]).collect();
                    // the CPU job starts now, before the host queues the device experts' launches, so the pool has that much
                    // head start on the join (same job, same inputs; `STRATA_CPU_EARLY=0` spawns after the launches as before)
                    if self.cpu_early {
                        let fail = self.debug_fail_cpu_layer == Some(il);
                        let want = self.cpu_gen.wrapping_add(1).max(1);
                        // SAFETY: the cell is `e + 2` words of pinned memory in the chunk, the matrices are in `self.layers`;
                        // the handle is stored in the model's first field, so it drops (and waits) before either.
                        early = Some(unsafe {
                            spawn_cpu_job(
                                [&moe.gate, &moe.up, &moe.down],
                                (cids.clone(), cw.clone(), x.clone()),
                                &c.cpu_cell,
                                s.e,
                                want,
                                Arc::clone(&self.pool_stats),
                                self.cpu_spin,
                                fail,
                            )?
                        });
                        if fail {
                            self.debug_fail_cpu_layer = None;
                        }
                        self.cpu_gen = want;
                    }
                    cpu = Some((cids, cw, x));
                }
            }
            let (r_ids, r_wts, r_used) = match &cpu {
                Some((cids, _, _)) => (&c.ids_g, &c.wts_g, s.used - cids.len()),
                None => (&c.ids, &c.wts, s.used),
            };
            if path.window {
                window_experts_seq(hip, moe, c, s, hp, n)?;
            } else if n > 1 && c.grouped {
                // a prompt chunk or a verify window (ADR 0034): the pairs sorted by expert and cut into tiles, each
                // weight part decoded once per tile, so one expert read serves several tokens
                let np = n * s.used;
                let mt = Hip::group_max_tiles(np, s.experts);
                let tl = (&c.perm, &c.gtiles, &c.n_gtiles);
                hip.group_build(&c.ids, np, s.experts, &c.perm, &c.gtiles, &c.n_gtiles)?;
                hip.quantize_q8_1(&c.hc_cur, &c.q81x, s.e, n)?;
                // the staged experts read their device copies through the slot's tables (the same bytes: bit-identical)
                let tabs = match (staged_slot, self.stager.as_mut()) {
                    (Some(k), Some(st)) => st.tables(hip, k, [&moe.gate, &moe.up, &moe.down])?,
                    _ => [None; 3],
                };
                match tabs[0] {
                    Some(t) => moe
                        .gate
                        .matvec_grouped_with(hip, &c.q81x, s.used, &c.pgate, tl, mt, t)?,
                    None => moe
                        .gate
                        .matvec_grouped(hip, &c.q81x, s.used, &c.pgate, tl, mt)?,
                }
                match tabs[1] {
                    Some(t) => moe
                        .up
                        .matvec_grouped_with(hip, &c.q81x, s.used, &c.pup, tl, mt, t)?,
                    None => moe
                        .up
                        .matvec_grouped(hip, &c.q81x, s.used, &c.pup, tl, mt)?,
                }
                if let (Some(d), Some(ids)) = (self.dump.as_mut(), dump_ids.as_deref()) {
                    dump_pairs(
                        d,
                        hip,
                        (il, pos0, n, s.used),
                        hp.n_ff,
                        ids,
                        &c.pgate,
                        &c.pup,
                    )?;
                }
                if let Some(t) = self.emu_tau.as_ref() {
                    hip.up_mask(&c.pgate, &c.pup, np * hp.n_ff, t[il])?;
                }
                silu_mul_rows(hip, &c.pgate, &c.pup, hp.n_ff, np)?;
                hip.quantize_q8_1(&c.pgate, &c.q81a, hp.n_ff, np)?;
                match tabs[2] {
                    Some(t) => moe
                        .down
                        .matvec_grouped_with(hip, &c.q81a, 1, &c.pout, tl, mt, t)?,
                    None => moe.down.matvec_grouped(hip, &c.q81a, 1, &c.pout, tl, mt)?,
                }
                if let (Some(k), Some(st)) = (staged_slot, self.stager.as_mut()) {
                    st.release(hip, k)?;
                }
                // the next layer's experts travel while this layer's kernels run
                if stage_on
                    && let Some(st) = self.stager.as_mut()
                    && let Some(next) = self.layers.get(il + 1).and_then(Option::as_ref)
                {
                    st.stage(hip, il + 1, [&next.moe.gate, &next.moe.up, &next.moe.down])?;
                }
                hip.combine_pairs(&c.ffn, &c.pout, &c.wts, s.used, s.e, n)?;
            } else if path.one && r_used == 0 {
                // every routed expert went to the CPU pool
                hip.fill_zero(&c.ffn, s.e)?;
            } else if path.one {
                // one token: the routed experts as `used` rows of one launch per matrix, instead of one launch per slot and
                // matrix; `combine_pairs` adds the slots in order from 0.0, as fill-zero and the per-slot axpy do
                // both read the same input: one Q8_K quantisation for the pair when they take that form
                let q8k = if path.q8k_row {
                    if !q8k_queued && !fuse3 {
                        hip.quantize_q8_k(&c.hc_cur, &c.q8k_d, &c.q8k_s, s.e)?;
                    }
                    Some((&c.q8k_d, &c.q8k_s))
                } else {
                    None
                };
                match q8k {
                    Some(q) if moe.gate.pairs_in_one_launch(&moe.up) => {
                        // with the host-cache overlap the shared expert's chain was queued ahead and this pair reads only
                        // the Q8_K row made before it: no barrier needed, so the two run side by side
                        let go = || {
                            moe.gate
                                .matvec_slots_pair(&moe.up, hip, r_ids, q, &c.pgate, &c.pup, r_used)
                        };
                        if overlap {
                            any_order_group(hip, go)?
                        } else {
                            go()?
                        }
                    }
                    _ => {
                        moe.gate
                            .matvec_slots(hip, r_ids, &c.hc_cur, a8, q8k, &c.pgate, r_used)?;
                        moe.up
                            .matvec_slots(hip, r_ids, &c.hc_cur, a8, q8k, &c.pup, r_used)?;
                    }
                }
                if let (Some(d), Some(ids)) = (self.dump.as_mut(), dump_ids.as_deref()) {
                    dump_pairs(
                        d,
                        hip,
                        (il, pos0, n, s.used),
                        hp.n_ff,
                        ids,
                        &c.pgate,
                        &c.pup,
                    )?;
                }
                if let Some(t) = self.emu_tau.as_ref() {
                    hip.up_mask(&c.pgate, &c.pup, r_used * hp.n_ff, t[il])?;
                }
                let mut down_q8k = None;
                if moe.down.wants_q8_0()
                    && hp.n_ff.is_multiple_of(8)
                    && (r_used * hp.n_ff).is_multiple_of(32)
                {
                    hip.silu_mul_quant(&c.pgate, &c.pup, r_used * hp.n_ff, &c.q8b_d, &c.q8b_s)?;
                } else if strata_gguf::switch::default_on("STRATA_FUSE_SILU_Q8K")
                    && (r_used * hp.n_ff).is_multiple_of(256)
                    && let Some((kd, kq)) = moe.down.q8k_scratch_for(r_used)
                {
                    // the Q6_K/Q5_K down: SwiGLU and the Q8_K quantisation in one launch (the same bytes as the two)
                    hip.silu_mul_quant_q8_k(&c.pgate, &c.pup, r_used * hp.n_ff, kd, kq)?;
                    down_q8k = Some((kd, kq));
                } else {
                    silu_mul_rows(hip, &c.pgate, &c.pup, hp.n_ff, r_used)?;
                    if moe.down.wants_q8_0() {
                        hip.quantize_q8_0(&c.pgate, &c.q8b_d, &c.q8b_s, r_used * hp.n_ff)?;
                    }
                }
                // row r of `pgate` is slot r's activation (not a broadcast); the expert of row r is `ids[r]`
                moe.down.matvec_rows_pre(
                    hip,
                    Some((r_ids, 0, 1)),
                    &c.pgate,
                    b8,
                    down_q8k,
                    &c.pout,
                    r_used,
                )?;
                if self.fuse_quant && cpu.is_some() {
                    // the combine, the CPU pool's join and the shared expert's gated add run as ONE launch after the pool job
                    // is spawned below (the same adds in the same order)
                    defer_combine = true;
                } else if self.fuse_quant && overlap {
                    // the shared expert's gated add rides on the combine (one launch, the same bytes)
                    hip.combine_pairs_gate(
                        &c.ffn, &c.pout, r_wts, r_used, s.e, n, &c.stmp, &c.sscalar,
                    )?;
                    axpy_done = true;
                } else {
                    hip.combine_pairs(&c.ffn, &c.pout, r_wts, r_used, s.e, n)?;
                }
            } else {
                if self.dump.is_some() {
                    return Err(HipError::Unsupported(
                        "STRATA_DUMP_ACT records the grouped and one-token expert paths only"
                            .into(),
                    ));
                }
                hip.fill_zero(&c.ffn, n * s.e)?;
                for slot in 0..s.used {
                    let route = Some((&c.ids, slot, s.used));
                    moe.gate
                        .matvec_rows(hip, route, &c.hc_cur, a8, &c.gate, n)?;
                    moe.up.matvec_rows(hip, route, &c.hc_cur, a8, &c.up, n)?;
                    if let Some(t) = self.emu_tau.as_ref() {
                        hip.up_mask(&c.gate, &c.up, n * hp.n_ff, t[il])?;
                    }
                    silu_mul_rows(hip, &c.gate, &c.up, hp.n_ff, n)?;
                    hip.quantize_q8_0(&c.gate, &c.q8b_d, &c.q8b_s, n * hp.n_ff)?;
                    moe.down.matvec_rows(hip, route, &c.gate, b8, &c.tmp, n)?;
                    hip.axpy_weight_dev(&c.ffn, &c.tmp, &c.wts, slot, s.used, s.e, n)?;
                }
            }
            // the CPU pool's experts: a pool thread computes them while the device runs the queued launches, and a device
            // kernel waits for the result, so the host goes on queueing the next layer
            if let Some(job) = cpu {
                let handle = if let Some(h) = early.take() {
                    h
                } else {
                    let fail = self.debug_fail_cpu_layer == Some(il);
                    let want = self.cpu_gen.wrapping_add(1).max(1);
                    // SAFETY: the cell is `e + 2` words of pinned memory in the chunk, the matrices are in `self.layers`;
                    // the handle is stored in the model's first field, so it drops (and waits) before either.
                    let handle = unsafe {
                        spawn_cpu_job(
                            [&moe.gate, &moe.up, &moe.down],
                            job,
                            &c.cpu_cell,
                            s.e,
                            want,
                            Arc::clone(&self.pool_stats),
                            self.cpu_spin,
                            fail,
                        )?
                    };
                    if fail {
                        self.debug_fail_cpu_layer = None;
                    }
                    self.cpu_gen = want;
                    handle
                };
                let want = if self.debug_skew_join_layer == Some(il) {
                    self.debug_skew_join_layer = None;
                    self.cpu_gen.wrapping_add(1).max(1)
                } else {
                    self.cpu_gen
                };
                if defer_combine {
                    hip.combine_join_gate(
                        (&c.ffn, &c.pout, r_wts),
                        (r_used, s.e),
                        (&c.stmp, &c.sscalar),
                        (&c.cpu_cell, want),
                    )?;
                    axpy_done = true;
                } else {
                    hip.cpu_join(&c.ffn, &c.cpu_cell, want, s.e)?;
                }
                self.cpu_inflight = Some(handle);
            }
            // the shared expert's gate `silu(z)/z` stays on the device (the glibc `expf` port)
            if overlap {
                // already computed while the ids came back
                if !axpy_done {
                    hip.axpy_silu_gate(&c.ffn, &c.stmp, &c.sscalar, s.e, n)?;
                }
            } else {
                shared_expert(
                    hip,
                    moe,
                    &c.hc_cur,
                    a8,
                    (&c.gate, &c.up, (&c.q8b_d, &c.q8b_s)),
                    (&c.q81x, false, false),
                    (&c.tmp, Some(&c.scalar)),
                    hp.n_sh,
                    n,
                )?;
                hip.axpy_silu_gate(&c.ffn, &c.tmp, &c.scalar, s.e, n)?;
            }
            let next_has_ple =
                self.ple.is_some() && self.ple_hp.as_ref().is_some_and(|ph| ph.layer == il + 1);
            if il + 1 < hp.n_layer && !next_has_ple {
                carry = true;
            } else {
                hip.hc_combine_rows(&c.res, &c.ffn, &c.hc_inject, s.e, s.hc, n)?;
            }
        }
        self.last_selections.clear();
        // the device layers all succeeded: commit the token history they were given
        self.cpu_state.pos = view.pos;
        self.cpu_state.prev = view.prev;
        self.pos += n;
        if self.keep_residual {
            // the residual stream of every row after the last layer, before the head (the MTP draft head's input)
            self.residual = Some(hip.download_f32(&c.res, n * s.hc * s.e)?);
        }
        if !want_logits {
            return Ok(Vec::new());
        }
        if n > 1 {
            // the head of every row (a verify window), through the token-batched path; its output is one vocab row per
            // token
            let c = self.chunk.as_ref().expect("checked");
            hc_mix_rows(
                hip,
                &self.head_hc,
                c,
                s,
                hp.eps,
                n,
                None,
                (self.fuse_quant, SumQuant::No),
            )?;
            hip.quantize_q8_0(&c.hc_cur, &c.q8a_d, &c.q8a_s, n * s.e)?;
            let a8 = Some((&c.q8a_d, &c.q8a_s));
            self.output
                .matvec_rows(hip, None, &c.hc_cur, a8, &c.head_logits, n)?;
            let logits = hip.download_f32(&c.head_logits, n * s.vocab)?;
            self.phase_ns[1] += t0.elapsed().as_nanos() as u64;
            return Ok(logits);
        }
        // the head of the last row, with the single-token work buffers
        let w = &mut self.work;
        hip.copy_range(&c.res, (n - 1) * s.hc * s.e, &w.res, s.hc * s.e)?;
        hc_mix(hip, &self.head_hc, w, s, hp.eps)?;
        hip.quantize_q8_0(&w.hc_cur, &w.q8d, &w.q8s, s.e)?;
        let q8 = Some((&w.q8d, &w.q8s));
        self.output.matvec(hip, None, &w.hc_cur, q8, &w.logits)?;
        let logits = match self.head_top {
            Some(k) => {
                self.top_out = Some(hip.logits_topk_read(
                    &w.logits,
                    s.vocab,
                    k,
                    &w.topk_scratch,
                    &w.topk_out,
                )?);
                Vec::new()
            }
            None => hip.download_f32_pinned(&w.logits, s.vocab, &w.logits_host)?,
        };
        // the whole model is on the device: the embedding, the layers and the head end at this readback (S23-R010)
        self.phase_ns[1] += t0.elapsed().as_nanos() as u64;
        Ok(logits)
    }
}

#[cfg(test)]
mod cpu_status_tests {
    use super::cpu_pool_error;
    use crate::HipError;

    #[test]
    fn join_status_words_map_to_named_recovery_errors() {
        assert_eq!(
            cpu_pool_error(1),
            HipError::Invalid(
                "CPU expert pool failed (the device gave up waiting for the CPU)".into()
            )
        );
        assert_eq!(
            cpu_pool_error(2),
            HipError::Invalid("CPU expert pool failed (the CPU job failed)".into())
        );
        assert_eq!(
            cpu_pool_error(99),
            HipError::Invalid("CPU expert pool failed (unknown CPU join status 99)".into())
        );
    }
}
