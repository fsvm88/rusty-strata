//! `nemotron_h_moe` (NVIDIA Nemotron-3-Nano) on the HIP device (spec S24-R020, ADR 0035), fast mode only.
//!
//! One block per layer behind a pre-norm and a residual: a Mamba2 mixer ([`crate::mamba2`]), grouped-query attention (interleaved rope when
//! the model rotates, a device KV cache), a dense squared-ReLU FFN, or a sigmoid-routed MoE (selection bias, optional normalisation and scale,
//! optional latent down/up projections around the experts, squared-ReLU experts without a gate matrix) plus a shared squared-ReLU expert.
//! Token by token, whole model on the device, not bit-identical to the CPU engine. **Built and tested on the synthetic fixture only: the real
//! Nemotron-3-Nano file (24.6 GB) does not fit the 15.5 GB card this was developed on**, so `plan_fit` refuses it there and the latent
//! projections are untested against a real file. A model that does not fit, a KV format other than f32, exact mode and expert kinds without a
//! native kernel are refused with [`HipError::Unsupported`], so the server falls back to the CPU engine.

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::mamba2::Mamba2Shape;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::nemotron_h::{BlockKind, NemotronH};
use strata_gguf::GgufSet;

use crate::dense_seq::Kv;
use crate::mamba2::{DMamba2, MambaWork};
use crate::mat::{Mat, f32_vec, model_error};
use crate::{Buffer, Hip, HipError, KvSide, f32_buffer, f32_buffer_of};

/// A squared-ReLU FFN (no gate matrix).
struct DRelu {
    up: Mat,
    down: Mat,
}

/// One layer's block.
#[allow(clippy::large_enum_variant)] // one per layer, built once at load and never moved
enum DBlock {
    Mamba(DMamba2),
    Attn {
        q: Mat,
        k: Mat,
        v: Mat,
        o: Mat,
        kv: Kv,
    },
    Dense(DRelu),
    Moe {
        router: Mat,
        bias: Buffer,
        up: Mat,
        down: Mat,
        shared: DRelu,
        latent: Option<(Mat, Mat)>,
    },
}

struct DLayer {
    norm: Buffer,
    block: DBlock,
}

/// Reusable activation buffers of the one-token step.
struct Work {
    x: Buffer,
    cur: Buffer,
    out: Buffer,
    tmp: Buffer,
    mamba: MambaWork,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    q: Buffer,
    k: Buffer,
    att: Buffer,
    scores: Buffer,
    hid: Buffer,
    lat: Buffer,
    routed: Buffer,
    logits_r: Buffer,
    ids: Buffer,
    wts: Buffer,
    pu: Buffer,
    pd: Buffer,
    head: Buffer,
    q8d: Buffer,
    q8s: Buffer,
    q8ad: Buffer,
    q8as: Buffer,
}

/// Prompt tokens per chunk of a split model's prefill.
const PREFILL_CHUNK: usize = 64;

/// A `nemotron_h_moe` model on the HIP device.
pub struct HipNemotron<'a> {
    hip: Hip,
    cpu: NemotronH<'a>,
    shape: Mamba2Shape,
    layers: Vec<DLayer>,
    /// The output norm and head on the device when every layer is (else the CPU engine's head runs on the host tail's hidden vector).
    head: Option<(Buffer, Mat)>,
    /// The host layers' state (`split..n_layer`) when the model is split between the device and the CPU engine.
    state: SeqState,
    /// Which layers of the model are on the device, and the model index of each device layer.
    mask: Vec<bool>,
    dev_idx: Vec<usize>,
    work: Work,
    neg_sinks: Buffer,
    theta_scale: f32,
    pos: usize,
    context: usize,
    /// The recurrent state must be zeroed before the next token (set at load and by [`HipNemotron::reset`]).
    dirty: bool,
}

/// Which layers go on the device when the whole model does not fit `budget` bytes: the whole model if it fits, else the layers with the most
/// bytes the CPU engine would read per token for each byte of video memory they need (attention, recurrent and dense blocks before the routed
/// experts, of which a token reads only `n_expert_used / n_expert`), until the budget is spent. The CPU engine runs the others and the head.
///
/// # Errors
/// [`HipError::Unsupported`] when not even one layer fits; [`HipError::Invalid`] for a file the CPU engine refuses.
pub fn plan_layers(set: &GgufSet, context: usize, budget: u64) -> Result<Vec<bool>, HipError> {
    let cpu = NemotronH::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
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
    let base = (128u64 << 20) + (hp.n_head * context) as u64 * 4;
    // (device bytes, bytes read per token) of every layer
    let mut cost = Vec::with_capacity(hp.n_layer);
    for il in 0..hp.n_layer {
        let prefix = format!("blk.{il}.");
        let (mut total, mut active) = (0u64, 0u64);
        for n in set.tensor_names().filter(|n| n.starts_with(&prefix)) {
            let b = bytes(n);
            total += b;
            active += if n.ends_with("_exps.weight") && hp.n_expert > 0 {
                b * hp.n_expert_used as u64 / hp.n_expert as u64
            } else {
                b
            };
        }
        total += if cpu.block_kind(il) == BlockKind::Attn {
            context as u64 * 2 * (hp.n_head_kv * hp.head_dim) as u64 * 4
        } else {
            0
        };
        cost.push((total, active));
    }
    if base + head + cost.iter().map(|c| c.0).sum::<u64>() <= budget {
        return Ok(vec![true; hp.n_layer]);
    }
    let mut order: Vec<usize> = (0..hp.n_layer).collect();
    // active / total, largest first (compared without division); ties by position
    order.sort_by(|&a, &b| {
        let (ca, cb) = (cost[a], cost[b]);
        (u128::from(cb.1) * u128::from(ca.0))
            .cmp(&(u128::from(ca.1) * u128::from(cb.0)))
            .then(a.cmp(&b))
    });
    let mut mask = vec![false; hp.n_layer];
    let mut used = base;
    for il in order {
        if used + cost[il].0 <= budget {
            mask[il] = true;
            used += cost[il].0;
        }
    }
    if !mask.iter().any(|&m| m) {
        return Err(HipError::Unsupported(format!(
            "not one nemotron_h_moe layer fits the {} MiB of video memory available",
            budget >> 20
        )));
    }
    Ok(mask)
}

/// The number of leading layers whose device weights, KV cache and scratch fit `budget` bytes (the head counted when every layer fits): the
/// device runs that prefix and the CPU engine the rest.
///
/// # Errors
/// [`HipError::Unsupported`] when not even one layer fits; [`HipError::Invalid`] for a file the CPU engine refuses.
pub fn plan_split(set: &GgufSet, context: usize, budget: u64) -> Result<usize, HipError> {
    let cpu = NemotronH::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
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
    let mut used = (128u64 << 20) + (hp.n_head * context) as u64 * 4;
    for il in 0..hp.n_layer {
        let prefix = format!("blk.{il}.");
        let mut layer: u64 = set
            .tensor_names()
            .filter(|n| n.starts_with(&prefix))
            .map(bytes)
            .sum();
        if cpu.block_kind(il) == BlockKind::Attn {
            layer += context as u64 * 2 * (hp.n_head_kv * hp.head_dim) as u64 * 4;
        }
        let last = il + 1 == hp.n_layer;
        if used + layer + if last { head } else { 0 } > budget {
            if il == 0 {
                return Err(HipError::Unsupported(format!(
                    "one nemotron_h_moe layer needs {} MiB of video memory, {} MiB are available",
                    layer >> 20,
                    budget >> 20
                )));
            }
            return Ok(il);
        }
        used += layer;
    }
    Ok(hp.n_layer)
}

/// Whether the whole model (weights, caches and scratch) fits `budget` bytes.
///
/// # Errors
/// [`HipError::Unsupported`] when it does not; [`HipError::Invalid`] for a file the CPU engine refuses.
pub fn plan_fit(set: &GgufSet, context: usize, budget: u64) -> Result<(), HipError> {
    let cpu = NemotronH::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    let mut total = 128u64 << 20;
    for t in set.tensor_names() {
        if let Some(i) = set.tensor_info(t) {
            total += (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64;
        }
    }
    let attn = (0..hp.n_layer)
        .filter(|&il| cpu.block_kind(il) == BlockKind::Attn)
        .count() as u64;
    total += attn * context as u64 * 2 * (hp.n_head_kv * hp.head_dim) as u64 * 4;
    total += (hp.n_head * context) as u64 * 4;
    if total > budget {
        return Err(HipError::Unsupported(format!(
            "the whole nemotron_h_moe model needs about {} MiB of video memory, {} MiB are available (no layer split on this engine)",
            total >> 20,
            budget >> 20
        )));
    }
    Ok(())
}

impl<'a> HipNemotron<'a> {
    /// Loads the whole model onto the device.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a file the CPU engine refuses or a zero context; [`HipError::Unsupported`] outside fast mode, for a KV window
    /// or a KV format other than f32, a head size the attention kernel does not take, or routed expert kinds without a native expert-indexed
    /// kernel.
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize) -> Result<Self, HipError> {
        let n = NemotronH::load(set).map_err(model_error)?.hp.n_layer;
        Self::load_split(hip, set, context, n)
    }

    /// Loads the first `split` layers onto the device; the CPU engine runs the other layers and the head on the host (the hidden vector crosses
    /// the bus once per token). `split == n_layer` is [`Self::load`].
    ///
    /// # Errors
    /// As [`Self::load`]; [`HipError::Invalid`] for a split outside `1..=n_layer`.
    pub fn load_split(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        split: usize,
    ) -> Result<Self, HipError> {
        let n = NemotronH::load(set).map_err(model_error)?.hp.n_layer;
        if split == 0 || split > n {
            return Err(HipError::Invalid(format!("split {split} outside 1..={n}")));
        }
        let mask: Vec<bool> = (0..n).map(|il| il < split).collect();
        Self::load_masked(hip, set, context, &mask)
    }

    /// Loads the layers `mask` marks onto the device (see [`plan_layers`]); the CPU engine runs the others and the head. The hidden vector crosses
    /// the bus at every change between device and host layers.
    ///
    /// # Errors
    /// As [`Self::load`]; [`HipError::Invalid`] for a mask of the wrong length or with no device layer.
    pub fn load_masked(
        hip: Hip,
        set: &'a GgufSet,
        context: usize,
        mask: &[bool],
    ) -> Result<Self, HipError> {
        let mut cpu = NemotronH::load(set).map_err(model_error)?;
        if mask.len() != cpu.hp.n_layer || !mask.iter().any(|&m| m) {
            return Err(HipError::Invalid(format!(
                "a device layer mask of {} entries with a layer on the device is needed for {} layers",
                mask.len(),
                cpu.hp.n_layer
            )));
        }
        let split = mask.iter().filter(|&&m| m).count();
        let all = split == cpu.hp.n_layer;
        let scaling = hip.resolve_rope(&cpu.rope_scaling())?;
        cpu.set_rope_scaling(scaling).map_err(model_error)?;
        let hp = cpu.hp.clone();
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        if !hip.fast_matvec() {
            return Err(HipError::Unsupported(
                "the nemotron_h_moe HIP engine needs the fast kernels (STRATA_HIP_EXACT is set)"
                    .into(),
            ));
        }
        if hip.kv_window().is_some() || hip.kv_format_codes() != (0, 0) {
            return Err(HipError::Unsupported(
                "the nemotron_h_moe HIP engine keeps an f32 KV cache without a window".into(),
            ));
        }
        if hp.head_dim > 256
            || !hp.head_dim.is_multiple_of(4)
            || hp.n_rot > hp.head_dim
            || !hp.n_rot.is_multiple_of(2)
        {
            return Err(HipError::Unsupported(format!(
                "head size {} / rotated width {} is outside the attention kernels' range",
                hp.head_dim, hp.n_rot
            )));
        }
        let shape = cpu.mamba_shape();
        let (e, nh, nkv, hd) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim);
        let moe_e = if hp.moe_latent > 0 { hp.moe_latent } else { e };
        let mut layers = Vec::with_capacity(hp.n_layer);
        let mut dense_ff = 0usize;
        for il in (0..hp.n_layer).filter(|&il| mask[il]) {
            let t = |s: &str| format!("blk.{il}.{s}");
            let block = match cpu.block_kind(il) {
                BlockKind::Mamba => DBlock::Mamba(DMamba2::load(&hip, set, il, &shape, e)?),
                BlockKind::Attn => DBlock::Attn {
                    q: Mat::load(&hip, set, &t("attn_q.weight"), e, nh * hd, 1)?,
                    k: Mat::load(&hip, set, &t("attn_k.weight"), e, nkv * hd, 1)?,
                    v: Mat::load(&hip, set, &t("attn_v.weight"), e, nkv * hd, 1)?,
                    o: Mat::load(&hip, set, &t("attn_output.weight"), nh * hd, e, 1)?,
                    kv: Kv::new(&hip, context, nkv, hd)?,
                },
                BlockKind::Dense => {
                    let ff = set
                        .tensor_info(&t("ffn_up.weight"))
                        .and_then(|i| i.dims.get(1).copied())
                        .ok_or_else(|| HipError::Invalid(format!("blk.{il}.ffn_up.weight")))?
                        as usize;
                    dense_ff = dense_ff.max(ff);
                    DBlock::Dense(DRelu {
                        up: Mat::load(&hip, set, &t("ffn_up.weight"), e, ff, 1)?,
                        down: Mat::load(&hip, set, &t("ffn_down.weight"), ff, e, 1)?,
                    })
                }
                BlockKind::Moe => {
                    let (ne, nff) = (hp.n_expert, hp.n_ff_exp);
                    let up = Mat::load_expert(&hip, set, &t("ffn_up_exps.weight"), moe_e, nff, ne)?;
                    let down =
                        Mat::load_expert(&hip, set, &t("ffn_down_exps.weight"), nff, moe_e, ne)?;
                    if !(up.fast_ids_ok() && down.fast_ids_ok()) {
                        return Err(HipError::Unsupported(format!(
                            "layer {il}: the routed expert kinds have no native expert-indexed kernel"
                        )));
                    }
                    DBlock::Moe {
                        router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                        bias: f32_buffer_of(&hip, &f32_vec(set, &t("exp_probs_b.bias"), ne)?)?,
                        up,
                        down,
                        shared: DRelu {
                            up: Mat::load(
                                &hip,
                                set,
                                &t("ffn_up_shexp.weight"),
                                e,
                                hp.n_ff_shexp,
                                1,
                            )?,
                            down: Mat::load(
                                &hip,
                                set,
                                &t("ffn_down_shexp.weight"),
                                hp.n_ff_shexp,
                                e,
                                1,
                            )?,
                        },
                        latent: if hp.moe_latent > 0 {
                            Some((
                                Mat::load(&hip, set, &t("ffn_latent_down.weight"), e, moe_e, 1)?,
                                Mat::load(&hip, set, &t("ffn_latent_up.weight"), moe_e, e, 1)?,
                            ))
                        } else {
                            None
                        },
                    }
                }
            };
            layers.push(DLayer {
                norm: f32_buffer_of(&hip, &f32_vec(set, &t("attn_norm.weight"), e)?)?,
                block,
            });
        }
        let head = if all {
            let output_name = if set.tensor_info("output.weight").is_some() {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            Some((
                f32_buffer_of(&hip, &f32_vec(set, "output_norm.weight", e)?)?,
                Mat::load(&hip, set, output_name, e, hp.n_vocab, 1)?,
            ))
        } else {
            None
        };
        let used = hp.n_expert_used;
        let ffw = dense_ff.max(hp.n_ff_shexp);
        let wide = e
            .max(nh * hd)
            .max(ffw)
            .max(hp.n_ff_exp)
            .max(shape.d_inner)
            .max(moe_e);
        let f = |n: usize| f32_buffer(&hip, n.max(1));
        let work = Work {
            x: f(e)?,
            cur: f(e)?,
            out: f(e)?,
            tmp: f(e)?,
            mamba: MambaWork::new(&hip, &shape)?,
            qraw: f(nh * hd)?,
            kraw: f(nkv * hd)?,
            vraw: f(nkv * hd)?,
            q: f(nh * hd)?,
            k: f(nkv * hd)?,
            att: f(nh * hd)?,
            scores: f(nh * context)?,
            hid: f(ffw)?,
            lat: f(moe_e)?,
            routed: f(moe_e)?,
            logits_r: f(hp.n_expert)?,
            ids: hip.alloc(used.max(1) * 4)?,
            wts: hip.alloc(used.max(1) * 4)?,
            pu: f(used * hp.n_ff_exp)?,
            pd: f(used * moe_e)?,
            head: f(if all { hp.n_vocab } else { 1 })?,
            q8d: hip.alloc(wide.div_ceil(32) * 2)?,
            q8s: hip.alloc(wide.div_ceil(32) * 32)?,
            q8ad: hip.alloc((used * hp.n_ff_exp).div_ceil(32).max(1) * 2)?,
            q8as: hip.alloc((used * hp.n_ff_exp).div_ceil(32).max(1) * 32)?,
        };
        let neg_sinks = f32_buffer_of(&hip, &vec![f32::NEG_INFINITY; nh])?;
        let theta_scale = (cpu.rope_scaling().freq_base as f32).powf(-2.0 / hp.n_rot.max(2) as f32);
        let cpu_state = cpu.new_state_with(KvFormat::F32);
        Ok(Self {
            hip,
            cpu,
            shape,
            layers,
            head,
            state: cpu_state,
            mask: mask.to_vec(),
            dev_idx: (0..mask.len()).filter(|&il| mask[il]).collect(),
            work,
            neg_sinks,
            theta_scale,
            pos: 0,
            context,
            dirty: true,
        })
    }

    /// The CPU engine (the hyperparameters, the embedding).
    #[must_use]
    pub fn cpu(&self) -> &NemotronH<'a> {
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

    /// Forgets the sequence (the recurrent state is zeroed before the next token).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.dirty = true;
        self.state = self.cpu.new_state_with(KvFormat::F32);
    }

    /// The layers on the device (all of them).
    #[must_use]
    pub fn device_layers(&self) -> usize {
        self.layers.len()
    }

    /// The layers of the model.
    #[must_use]
    pub fn total_layers(&self) -> usize {
        self.cpu.hp.n_layer
    }

    fn zero_state(&self) -> Result<(), HipError> {
        for layer in &self.layers {
            if let DBlock::Mamba(m) = &layer.block {
                m.zero_state(&self.hip, &self.shape)?;
            }
        }
        Ok(())
    }

    fn mv(hip: &Hip, w: &Work, m: &Mat, x: &Buffer, y: &Buffer) -> Result<(), HipError> {
        if m.wants_q8_0_matvec() {
            hip.quantize_q8_0(x, &w.q8d, &w.q8s, m.cols)?;
        }
        m.matvec(hip, None, x, Some((&w.q8d, &w.q8s)), y)
    }

    /// A squared-ReLU FFN on `cur` into `out`.
    fn relu_ffn(hip: &Hip, w: &Work, f: &DRelu, out: &Buffer) -> Result<(), HipError> {
        Self::mv(hip, w, &f.up, &w.cur, &w.hid)?;
        hip.relu_sq(&w.hid, f.up.rows)?;
        Self::mv(hip, w, &f.down, &w.hid, out)
    }

    fn layers_step(&mut self, pos: usize, run: std::ops::Range<usize>) -> Result<(), HipError> {
        let hp = &self.cpu.hp;
        let (e, nh, nkv, hd, eps) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim, hp.eps);
        let hip = &self.hip;
        let w = &mut self.work;
        for layer in &self.layers[run] {
            hip.rms_norm(&w.x, &layer.norm, e, eps, &w.cur)?;
            match &layer.block {
                DBlock::Mamba(m) => m.token(
                    hip,
                    &self.shape,
                    eps,
                    (&w.q8d, &w.q8s),
                    &w.mamba,
                    &w.cur,
                    &w.out,
                )?,
                DBlock::Attn { q, k, v, o, kv } => {
                    Self::mv(hip, w, q, &w.cur, &w.qraw)?;
                    Self::mv(hip, w, k, &w.cur, &w.kraw)?;
                    Self::mv(hip, w, v, &w.cur, &w.vraw)?;
                    let (qr, kr) = if hp.rope {
                        hip.rope(
                            &w.qraw,
                            nh,
                            hd,
                            hp.n_rot,
                            pos as u32,
                            self.theta_scale,
                            true,
                            &w.q,
                        )?;
                        hip.rope(
                            &w.kraw,
                            nkv,
                            hd,
                            hp.n_rot,
                            pos as u32,
                            self.theta_scale,
                            true,
                            &w.k,
                        )?;
                        (&w.q, &w.k)
                    } else {
                        (&w.qraw, &w.kraw)
                    };
                    hip.kv_append_rows(kr, &w.vraw, &kv.k, &kv.v, nkv, hd, pos, 1)?;
                    hip.attention_sink(
                        qr,
                        &kv.k,
                        &kv.v,
                        &self.neg_sinks,
                        pos + 1,
                        nh,
                        nkv,
                        hd,
                        &w.scores,
                        self.context,
                        &w.att,
                        1,
                        0,
                        hp.attention_scale,
                    )?;
                    Self::mv(hip, w, o, &w.att, &w.out)?;
                }
                DBlock::Dense(f) => Self::relu_ffn(hip, w, f, &w.out)?,
                DBlock::Moe {
                    router,
                    bias,
                    up,
                    down,
                    shared,
                    latent,
                } => {
                    let (used, nff) = (hp.n_expert_used, hp.n_ff_exp);
                    Self::mv(hip, w, router, &w.cur, &w.logits_r)?;
                    hip.route_ds2(
                        &w.logits_r,
                        Some(bias),
                        hp.n_expert,
                        used,
                        true,
                        (1, 0),
                        hp.weights_norm,
                        hp.weights_scale,
                        &w.ids,
                        &w.wts,
                        1,
                    )?;
                    // the experts read the latent projection of the input when the model has one
                    let lat = match latent {
                        Some((down_l, _)) => {
                            Self::mv(hip, w, down_l, &w.cur, &w.lat)?;
                            &w.lat
                        }
                        None => &w.cur,
                    };
                    let moe_e = up.cols;
                    if up.wants_q8_0_ids() {
                        hip.quantize_q8_0(lat, &w.q8d, &w.q8s, moe_e)?;
                    }
                    up.matvec_slots(hip, &w.ids, lat, Some((&w.q8d, &w.q8s)), None, &w.pu, used)?;
                    hip.relu_sq(&w.pu, used * nff)?;
                    if down.wants_q8_0_ids() {
                        hip.quantize_q8_0(&w.pu, &w.q8ad, &w.q8as, used * nff)?;
                    }
                    down.matvec_rows(
                        hip,
                        Some((&w.ids, 0, 1)),
                        &w.pu,
                        Some((&w.q8ad, &w.q8as)),
                        &w.pd,
                        used,
                    )?;
                    hip.combine_pairs(&w.routed, &w.pd, &w.wts, used, moe_e, 1)?;
                    match latent {
                        Some((_, up_l)) => Self::mv(hip, w, up_l, &w.routed, &w.out)?,
                        None => hip.copy_range(&w.routed, 0, &w.out, e)?,
                    }
                    Self::relu_ffn(hip, w, shared, &w.tmp)?;
                    hip.add_inplace(&w.out, &w.tmp, e)?;
                }
            }
            hip.add_inplace(&w.out, &w.x, e)?;
            std::mem::swap(&mut w.x, &mut w.out);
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
        if self.dirty {
            self.zero_state()?;
            self.dirty = false;
        }
        let row = self.cpu.embed(token).map_err(model_error)?;
        self.hip.upload_f32(&self.work.x, &row)?;
        let pos = self.pos;
        let n_layer = self.cpu.hp.n_layer;
        // runs of device layers and of host layers, in model order; the hidden vector crosses the bus where they change
        let mut host_x: Vec<f32> = Vec::new();
        let mut on_device = true;
        let (mut il, mut j) = (0usize, 0usize);
        while il < n_layer {
            let dev = self.mask[il];
            let mut run = 1;
            while il + run < n_layer && self.mask[il + run] == dev {
                run += 1;
            }
            if dev {
                if !on_device {
                    self.hip.upload_f32(&self.work.x, &host_x)?;
                    on_device = true;
                }
                self.layers_step(pos, j..j + run)?;
                j += run;
            } else {
                if on_device {
                    host_x = self.hip.download_f32(&self.work.x, self.cpu.hp.n_embd)?;
                    on_device = false;
                }
                host_x = self
                    .cpu
                    .forward_layers(&mut self.state, host_x, il..il + run, pos as u32)
                    .map_err(model_error)?;
            }
            il += run;
        }
        self.pos += 1;
        let hp = &self.cpu.hp;
        let w = &self.work;
        let Some((out_norm, output)) = &self.head else {
            // some layers on the host: the head on the CPU engine too
            self.state.pos = self.pos as u32;
            if !want_logits {
                return Ok(Vec::new());
            }
            if on_device {
                host_x = self.hip.download_f32(&w.x, hp.n_embd)?;
            }
            return self.cpu.head(&host_x).map_err(model_error);
        };
        if !want_logits {
            return Ok(Vec::new());
        }
        self.hip
            .rms_norm(&w.x, out_norm, hp.n_embd, hp.eps, &w.cur)?;
        Self::mv(&self.hip, w, output, &w.cur, &w.head)?;
        self.hip.download_f32(&w.head, hp.n_vocab)
    }

    /// One token: the logits for the next.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a token outside the vocabulary or a full context; any device error.
    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>, HipError> {
        self.step(token, true)
    }

    /// Consumes `tokens` without computing logits (one token at a time).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), HipError> {
        if self.pos + tokens.len() > self.context {
            return Err(HipError::Invalid(format!(
                "context {} is full",
                self.context
            )));
        }
        if self.mask.iter().all(|&m| m) {
            for &t in tokens {
                self.step(t, false)?;
            }
            return Ok(());
        }
        // some layers on the host: chunks of prompt tokens go through the layers run by run (device runs token by token, host runs as one batch)
        for chunk in tokens.chunks(PREFILL_CHUNK) {
            if chunk.len() == 1 {
                self.step(chunk[0], false)?;
            } else {
                self.prefill_chunk(chunk)?;
            }
        }
        Ok(())
    }

    /// `chunk` prompt tokens through all layers, run by run: a run of device layers takes the tokens one at a time (their state and KV advance in
    /// order), a run of host layers takes all of them through the CPU engine's batched forward. Same values as feeding the tokens one at a time.
    fn prefill_chunk(&mut self, chunk: &[u32]) -> Result<(), HipError> {
        let (e, n_layer, t) = (self.cpu.hp.n_embd, self.cpu.hp.n_layer, chunk.len());
        if self.dirty {
            self.zero_state()?;
            self.dirty = false;
        }
        let mut xs: Vec<f32> = Vec::with_capacity(t * e);
        for &tok in chunk {
            xs.extend(self.cpu.embed(tok).map_err(model_error)?);
        }
        let pos0 = self.pos;
        let (mut il, mut j) = (0usize, 0usize);
        while il < n_layer {
            let dev = self.mask[il];
            let mut run = 1;
            while il + run < n_layer && self.mask[il + run] == dev {
                run += 1;
            }
            if dev {
                for i in 0..t {
                    self.hip.upload_f32(&self.work.x, &xs[i * e..(i + 1) * e])?;
                    self.layers_step(pos0 + i, j..j + run)?;
                    let x = self.hip.download_f32(&self.work.x, e)?;
                    xs[i * e..(i + 1) * e].copy_from_slice(&x);
                }
                j += run;
            } else {
                xs = self
                    .cpu
                    .forward_layers_batch(&mut self.state, xs, il..il + run, pos0 as u32)
                    .map_err(model_error)?;
            }
            il += run;
        }
        self.pos += t;
        self.state.pos = self.pos as u32;
        Ok(())
    }

    /// The whole sequence as one host state (the feed-forward layers keep an empty cache, as the CPU engine's state does).
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        let hp = &self.cpu.hp;
        let width = hp.n_head_kv * hp.head_dim;
        let mut state = self.state.clone();
        for (j, layer) in self.layers.iter().enumerate() {
            let il = self.dev_idx[j];
            match (&layer.block, &mut state.layers[il]) {
                (DBlock::Mamba(m), LayerState::Linear(ls)) => {
                    *ls = m.read_state(&self.hip, &self.shape)?
                }
                (DBlock::Attn { kv, .. }, LayerState::Attn(c)) => {
                    let k = self
                        .hip
                        .kv_read(&kv.k, self.pos, hp.n_head_kv, hp.head_dim)?;
                    let v = self
                        .hip
                        .kv_read(&kv.v, self.pos, hp.n_head_kv, hp.head_dim)?;
                    *c = KvCache {
                        format: KvFormat::F32,
                        k: KvStore::from_f32(KvFormat::F32, &k, width),
                        v: KvStore::values_from_f32(KvFormat::F32, &v, width),
                        index: strata_engine::qsa::IndexCache::default(),
                    };
                }
                _ => {}
            }
        }
        state.pos = self.pos as u32;
        Ok(state)
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(&mut self, mut state: SeqState) -> Result<(), HipError> {
        let hp = &self.cpu.hp;
        let (pos, width) = (state.pos as usize, hp.n_head_kv * hp.head_dim);
        if pos > self.context || state.layers.len() != hp.n_layer {
            return Err(HipError::Invalid(format!(
                "a state of {pos} positions and {} layers does not fit the context {} and {} layers",
                state.layers.len(),
                self.context,
                hp.n_layer
            )));
        }
        // a host (CPU-tail) layer keeps the slot's state: its kind must be the model's, or the next step would hit
        // the engine's `unreachable!` (a mixed state is a typed refusal here, as in `dense_seq`)
        let fresh = self.cpu.new_state_with(KvFormat::F32);
        for (il, layer) in state.layers.iter().enumerate() {
            if self.dev_idx.contains(&il) {
                continue;
            }
            if std::mem::discriminant(layer) != std::mem::discriminant(&fresh.layers[il]) {
                return Err(HipError::Invalid(format!(
                    "layer {il} of the slot is of the wrong kind"
                )));
            }
        }
        // validate every device layer before writing any: a refusal on layer N must not leave layers 0..N with the
        // new sequence and N.. with the old one (the position is not advanced either)
        for (j, layer) in self.layers.iter().enumerate() {
            let il = self.dev_idx[j];
            match (&layer.block, &state.layers[il]) {
                (DBlock::Mamba(m), LayerState::Linear(ls)) => m.check_state(&self.shape, ls)?,
                (DBlock::Attn { .. }, LayerState::Attn(c)) => {
                    if c.k.len() != pos * width || c.v.len() != pos * width {
                        return Err(HipError::Invalid(format!(
                            "layer {il}: {} cache values, expected {}",
                            c.k.len(),
                            pos * width
                        )));
                    }
                }
                (DBlock::Mamba(_), _) | (DBlock::Attn { .. }, _) => {
                    return Err(HipError::Invalid(format!(
                        "layer {il} of the slot is of another kind"
                    )));
                }
                _ => {}
            }
        }
        for (j, layer) in self.layers.iter().enumerate() {
            let il = self.dev_idx[j];
            match (&layer.block, &state.layers[il]) {
                (DBlock::Mamba(m), LayerState::Linear(ls)) => {
                    m.write_state(&self.hip, &self.shape, ls)?
                }
                (DBlock::Attn { kv, .. }, LayerState::Attn(c)) => {
                    let (k, v) = (c.k.to_f32(), c.v.to_f32());
                    self.hip.kv_write(&kv.k, KvSide::Keys, &k, hp.head_dim)?;
                    self.hip.kv_write(&kv.v, KvSide::Values, &v, hp.head_dim)?;
                }
                _ => {}
            }
        }
        // the device layers' state lives on the device; the host layers keep the slot's
        for &il in &self.dev_idx {
            state.layers[il] = fresh.layers[il].clone();
        }
        self.state = state;
        self.pos = pos;
        self.dirty = false;
        Ok(())
    }

    /// The KV bytes the sequence holds now, all on the device.
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        let hp = &self.cpu.hp;
        let attn = self
            .layers
            .iter()
            .filter(|l| matches!(l.block, DBlock::Attn { .. }))
            .count();
        strata_engine::attention::KvUsage {
            device: Some((attn * self.pos * 2 * hp.n_head_kv * hp.head_dim * 4) as u64),
            host: (self.layers.len() < hp.n_layer).then(|| self.state.bytes() as u64),
        }
    }

    /// The KV heads and head dimension, for binding a decoded slot to this model.
    #[must_use]
    pub fn kv_shape(&self) -> (usize, usize) {
        (self.cpu.hp.n_head_kv, self.cpu.hp.head_dim)
    }
}
