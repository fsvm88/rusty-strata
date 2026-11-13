//! `gemma4` (Google Gemma 4 text models) on the HIP device (spec S24-R021, ADR 0035), fast mode only.
//!
//! Per layer: sliding-window or full attention (different head widths and KV head counts, weighted per-head RMS norms on the query and the
//! key, an unweighted one on the value, which is the raw key projection on layers without `attn_v`, NEOX rope from a host-made table with the
//! `rope_freqs` factors on the full layers, no score scale), a post-attention norm and residual, a dense GELU MLP and, in the MoE variants, a
//! parallel softmax-routed GELU expert branch (fused or separate gate/up experts, a per-expert output factor), the post norms, the residual and
//! an optional output scale; the embedding is scaled by `sqrt(n_embd)` and the logits are soft-capped on the host. Token by token, whole model
//! on the device, not bit-identical to the CPU engine. **Built and tested on the synthetic fixture only: the real Gemma 4 files (16.9 GB for
//! the file this was developed against) do not fit the 15.5 GB card**, so `plan_fit` refuses them there. A model that does not fit, a KV format
//! other than f32, exact mode and expert kinds without a native kernel are refused with [`HipError::Unsupported`], so the server falls back to
//! the CPU engine.
#![allow(
    clippy::expect_used,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

use strata_engine::attention::{KvCache, KvFormat, KvStore};
use strata_engine::gemma4::Gemma4;
use strata_engine::model::{LayerState, SeqState};
use strata_gguf::GgufSet;

use crate::dense_seq::Kv;
use crate::mat::{Mat, f32_vec, model_error};
use crate::{Buffer, Hip, HipError, KvSide, f32_buffer, f32_buffer_of};

/// The routed expert branch of a layer.
struct DMoe {
    router: Mat,
    /// `ffn_gate_inp.scale / sqrt(n_embd)`: the weights of the router input's norm.
    router_w: Buffer,
    pre_norm_2: Buffer,
    post_norm_1: Buffer,
    post_norm_2: Buffer,
    /// Fused gate/up (`2 * ff` rows), or separate gate and up.
    gate_up: Option<Mat>,
    gate: Option<Mat>,
    up: Option<Mat>,
    down: Mat,
    down_scale: Option<Buffer>,
}

struct DLayer {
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
    moe: Option<DMoe>,
    out_scale: Option<f32>,
    kv: Kv,
    swa: bool,
    hd: usize,
    nkv: usize,
}

/// Reusable activation buffers of the one-token step.
struct Work {
    x: Buffer,
    cur: Buffer,
    out: Buffer,
    attn_out: Buffer,
    qraw: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    qr: Buffer,
    kr: Buffer,
    att: Buffer,
    scores: Buffer,
    g: Buffer,
    u: Buffer,
    mlp: Buffer,
    rin: Buffer,
    logits_r: Buffer,
    ids: Buffer,
    wts: Buffer,
    pgu: Buffer,
    pg: Buffer,
    pu: Buffer,
    pd: Buffer,
    routed: Buffer,
    moe2: Buffer,
    head: Buffer,
    q8d: Buffer,
    q8s: Buffer,
    q8ad: Buffer,
    q8as: Buffer,
}

/// Prompt tokens per chunk of a split model's prefill.
const PREFILL_CHUNK: usize = 64;

/// A `gemma4` model on the HIP device.
pub struct HipGemma4<'a> {
    hip: Hip,
    cpu: Gemma4<'a>,
    layers: Vec<DLayer>,
    /// The output norm and head on the device when every layer is (else the CPU engine's head runs on the host tail's hidden vector).
    head: Option<(Buffer, Mat)>,
    /// The host layers' state (`split..n_layer`) when the model is split between the device and the CPU engine.
    state: SeqState,
    /// Which layers of the model are on the device, and the model index of each device layer.
    mask: Vec<bool>,
    dev_idx: Vec<usize>,
    work: Work,
    ones: Buffer,
    neg_sinks: Buffer,
    tab_swa: Buffer,
    tab_full: Buffer,
    pos: usize,
    context: usize,
}

/// Whether the whole model (weights, caches and scratch) fits `budget` bytes.
///
/// # Errors
/// [`HipError::Unsupported`] when it does not; [`HipError::Invalid`] for a file the CPU engine refuses.
pub fn plan_fit(set: &GgufSet, context: usize, budget: u64) -> Result<(), HipError> {
    let cpu = Gemma4::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    let mut total = 128u64 << 20;
    for t in set.tensor_names() {
        if let Some(i) = set.tensor_info(t) {
            total += (i.n_elements() / i.ty.block_elems() as u64) * i.ty.block_bytes() as u64;
        }
    }
    for il in 0..hp.n_layer {
        total += context as u64 * 2 * cpu.kv_row_width(il) as u64 * 4;
    }
    total += (hp.n_head * context) as u64 * 4;
    if total > budget {
        return Err(HipError::Unsupported(format!(
            "the whole gemma4 model needs about {} MiB of video memory, {} MiB are available (no layer split on this engine)",
            total >> 20,
            budget >> 20
        )));
    }
    Ok(())
}

/// Which layers go on the device when the whole model does not fit `budget` bytes: the whole model if it fits, else the layers with the most
/// bytes the CPU engine would read per token for each byte of video memory they need (attention, recurrent and dense blocks before the routed
/// experts, of which a token reads only `n_expert_used / n_expert`), until the budget is spent. The CPU engine runs the others and the head.
///
/// # Errors
/// [`HipError::Unsupported`] when not even one layer fits; [`HipError::Invalid`] for a file the CPU engine refuses.
pub fn plan_layers(set: &GgufSet, context: usize, budget: u64) -> Result<Vec<bool>, HipError> {
    let cpu = Gemma4::load(set).map_err(model_error)?;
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
        total += context as u64 * 2 * cpu.kv_row_width(il) as u64 * 4;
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
            "not one gemma4 layer fits the {} MiB of video memory available",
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
    let cpu = Gemma4::load(set).map_err(model_error)?;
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
        let layer: u64 = set
            .tensor_names()
            .filter(|n| n.starts_with(&prefix))
            .map(bytes)
            .sum::<u64>()
            + context as u64 * 2 * cpu.kv_row_width(il) as u64 * 4;
        let last = il + 1 == hp.n_layer;
        if used + layer + if last { head } else { 0 } > budget {
            if il == 0 {
                return Err(HipError::Unsupported(format!(
                    "one gemma4 layer needs {} MiB of video memory, {} MiB are available",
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

/// The (cos, sin) pairs of a NEOX rope at `pos`, as the CPU engine's `rope` makes them (angle `pos * base^(-2i/n_rot) / factor[i]`, the
/// frequency accumulated by repeated f32 multiplication).
fn rope_table(pos: usize, n_rot: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    let half = n_rot / 2;
    let theta_scale = base.powf(-2.0 / n_rot as f32);
    let mut theta = pos as f32;
    let mut tab = Vec::with_capacity(n_rot);
    for i in 0..half {
        let ff = factors.map_or(1.0, |f| f[i]);
        let a = theta / ff;
        tab.push(a.cos());
        tab.push(a.sin());
        theta *= theta_scale;
    }
    tab
}

impl<'a> HipGemma4<'a> {
    /// Loads the whole model onto the device.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a file the CPU engine refuses or a zero context; [`HipError::Unsupported`] outside fast mode, for a KV window
    /// or a KV format other than f32, a head size the attention kernel does not take, or routed expert kinds without a native expert-indexed
    /// kernel.
    pub fn load(hip: Hip, set: &'a GgufSet, context: usize) -> Result<Self, HipError> {
        let n = Gemma4::load(set).map_err(model_error)?.hp.n_layer;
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
        let n = Gemma4::load(set).map_err(model_error)?.hp.n_layer;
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
        let cpu = Gemma4::load(set).map_err(model_error)?;
        if mask.len() != cpu.hp.n_layer || !mask.iter().any(|&m| m) {
            return Err(HipError::Invalid(format!(
                "a device layer mask of {} entries with a layer on the device is needed for {} layers",
                mask.len(),
                cpu.hp.n_layer
            )));
        }
        let split = mask.iter().filter(|&&m| m).count();
        let all = split == cpu.hp.n_layer;
        let hp = cpu.hp.clone();
        if context == 0 {
            return Err(HipError::Invalid("a zero context".into()));
        }
        if !hip.fast_matvec() {
            return Err(HipError::Unsupported(
                "the gemma4 HIP engine needs the fast kernels (STRATA_HIP_EXACT is set)".into(),
            ));
        }
        if hip.kv_window().is_some() || hip.kv_format_codes() != (0, 0) {
            return Err(HipError::Unsupported(
                "the gemma4 HIP engine keeps an f32 KV cache without a window".into(),
            ));
        }
        for (hd, n_rot) in [(hp.head_dim, hp.n_rot), (hp.head_dim_swa, hp.n_rot_swa)] {
            if hd > 512 || !hd.is_multiple_of(4) || n_rot > hd || !n_rot.is_multiple_of(2) {
                return Err(HipError::Unsupported(format!(
                    "head size {hd} / rotated width {n_rot} is outside the attention kernels' range"
                )));
            }
        }
        let e = hp.n_embd;
        let nh = hp.n_head;
        let (ne, nff) = (hp.n_expert, hp.n_ff_exp);
        let hd_max = hp.head_dim.max(hp.head_dim_swa);
        let inv = 1.0 / (e as f32).sqrt();
        let mut layers = Vec::with_capacity(hp.n_layer);
        let mut nkv_max = 1usize;
        for il in (0..hp.n_layer).filter(|&il| mask[il]) {
            let t = |s: &str| format!("blk.{il}.{s}");
            let swa = cpu.is_swa(il);
            let hd = if swa { hp.head_dim_swa } else { hp.head_dim };
            let nkv = cpu.kv_row_width(il) / hd;
            nkv_max = nkv_max.max(nkv);
            let f = |name: &str, n: usize| -> Result<Buffer, HipError> {
                f32_buffer_of(&hip, &f32_vec(set, name, n)?)
            };
            let moe = if set.tensor_info(&t("ffn_gate_inp.weight")).is_some() {
                let fused = set.tensor_info(&t("ffn_gate_up_exps.weight")).is_some();
                let (gate_up, gate, up) = if fused {
                    (
                        Some(Mat::load_expert(
                            &hip,
                            set,
                            &t("ffn_gate_up_exps.weight"),
                            e,
                            2 * nff,
                            ne,
                        )?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(Mat::load_expert(
                            &hip,
                            set,
                            &t("ffn_gate_exps.weight"),
                            e,
                            nff,
                            ne,
                        )?),
                        Some(Mat::load_expert(
                            &hip,
                            set,
                            &t("ffn_up_exps.weight"),
                            e,
                            nff,
                            ne,
                        )?),
                    )
                };
                let down = Mat::load_expert(&hip, set, &t("ffn_down_exps.weight"), nff, e, ne)?;
                let ok = gate_up.as_ref().is_none_or(Mat::fast_ids_ok)
                    && gate.as_ref().is_none_or(Mat::fast_ids_ok)
                    && up.as_ref().is_none_or(Mat::fast_ids_ok)
                    && down.fast_ids_ok();
                if !ok {
                    return Err(HipError::Unsupported(format!(
                        "layer {il}: the routed expert kinds have no native expert-indexed kernel"
                    )));
                }
                let rw: Vec<f32> = f32_vec(set, &t("ffn_gate_inp.scale"), e)?
                    .iter()
                    .map(|s| s * inv)
                    .collect();
                Some(DMoe {
                    router: Mat::load(&hip, set, &t("ffn_gate_inp.weight"), e, ne, 1)?,
                    router_w: f32_buffer_of(&hip, &rw)?,
                    pre_norm_2: f(&t("pre_ffw_norm_2.weight"), e)?,
                    post_norm_1: f(&t("post_ffw_norm_1.weight"), e)?,
                    post_norm_2: f(&t("post_ffw_norm_2.weight"), e)?,
                    gate_up,
                    gate,
                    up,
                    down,
                    down_scale: if set.tensor_info(&t("ffn_down_exps.scale")).is_some() {
                        Some(f(&t("ffn_down_exps.scale"), ne)?)
                    } else {
                        None
                    },
                })
            } else {
                None
            };
            layers.push(DLayer {
                attn_norm: f(&t("attn_norm.weight"), e)?,
                q: Mat::load(&hip, set, &t("attn_q.weight"), e, nh * hd, 1)?,
                k: Mat::load(&hip, set, &t("attn_k.weight"), e, nkv * hd, 1)?,
                v: if set.tensor_info(&t("attn_v.weight")).is_some() {
                    Some(Mat::load(&hip, set, &t("attn_v.weight"), e, nkv * hd, 1)?)
                } else {
                    None
                },
                o: Mat::load(&hip, set, &t("attn_output.weight"), nh * hd, e, 1)?,
                q_norm: f(&t("attn_q_norm.weight"), hd)?,
                k_norm: f(&t("attn_k_norm.weight"), hd)?,
                post_norm: f(&t("post_attention_norm.weight"), e)?,
                ffn_norm: f(&t("ffn_norm.weight"), e)?,
                gate: Mat::load(&hip, set, &t("ffn_gate.weight"), e, hp.n_ff, 1)?,
                up: Mat::load(&hip, set, &t("ffn_up.weight"), e, hp.n_ff, 1)?,
                down: Mat::load(&hip, set, &t("ffn_down.weight"), hp.n_ff, e, 1)?,
                post_ffw_norm: f(&t("post_ffw_norm.weight"), e)?,
                moe,
                out_scale: if set.tensor_info(&t("layer_output_scale.weight")).is_some() {
                    Some(f32_vec(set, &t("layer_output_scale.weight"), 1)?[0])
                } else {
                    None
                },
                kv: Kv::new(&hip, context, nkv, hd)?,
                swa,
                hd,
                nkv,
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
        let used = hp.n_expert_used.max(1);
        let wide = e.max(nh * hd_max).max(hp.n_ff).max(nff);
        let f = |n: usize| f32_buffer(&hip, n.max(1));
        let work = Work {
            x: f(e)?,
            cur: f(e)?,
            out: f(e)?,
            attn_out: f(e)?,
            qraw: f(nh * hd_max)?,
            kraw: f(nkv_max * hd_max)?,
            vraw: f(nkv_max * hd_max)?,
            q: f(nh * hd_max)?,
            k: f(nkv_max * hd_max)?,
            v: f(nkv_max * hd_max)?,
            qr: f(nh * hd_max)?,
            kr: f(nkv_max * hd_max)?,
            att: f(nh * hd_max)?,
            scores: f(nh * context)?,
            g: f(hp.n_ff)?,
            u: f(hp.n_ff)?,
            mlp: f(e)?,
            rin: f(e)?,
            logits_r: f(ne)?,
            ids: hip.alloc(used * 4)?,
            wts: hip.alloc(used * 4)?,
            pgu: f(used * 2 * nff)?,
            pg: f(used * nff)?,
            pu: f(used * nff)?,
            pd: f(used * e)?,
            routed: f(e)?,
            moe2: f(e)?,
            head: f(if all { hp.n_vocab } else { 1 })?,
            q8d: hip.alloc(wide.div_ceil(32) * 2)?,
            q8s: hip.alloc(wide.div_ceil(32) * 32)?,
            q8ad: hip.alloc((used * nff).div_ceil(32).max(1) * 2)?,
            q8as: hip.alloc((used * nff).div_ceil(32).max(1) * 32)?,
        };
        let ones = f32_buffer_of(&hip, &vec![1.0; hd_max])?;
        let neg_sinks = f32_buffer_of(&hip, &vec![f32::NEG_INFINITY; nh])?;
        let tab_swa = f(hp.n_rot_swa)?;
        let tab_full = f(hp.n_rot)?;
        let cpu_state = cpu.new_state_with(KvFormat::F32);
        Ok(Self {
            hip,
            cpu,
            layers,
            head,
            state: cpu_state,
            mask: mask.to_vec(),
            dev_idx: (0..mask.len()).filter(|&il| mask[il]).collect(),
            work,
            ones,
            neg_sinks,
            tab_swa,
            tab_full,
            pos: 0,
            context,
        })
    }

    /// The CPU engine (the hyperparameters, the embedding).
    #[must_use]
    pub fn cpu(&self) -> &Gemma4<'a> {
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
        self.pos = 0;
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

    fn mv(hip: &Hip, w: &Work, m: &Mat, x: &Buffer, y: &Buffer) -> Result<(), HipError> {
        if m.wants_q8_0_matvec() {
            hip.quantize_q8_0(x, &w.q8d, &w.q8s, m.cols)?;
        }
        m.matvec(hip, None, x, Some((&w.q8d, &w.q8s)), y)
    }

    /// The routed branch on `attn_out` into `w.routed`.
    fn moe(
        hip: &Hip,
        hp: &strata_engine::gemma4::Gemma4Hparams,
        w: &Work,
        m: &DMoe,
        attn_out: &Buffer,
    ) -> Result<(), HipError> {
        let (e, used, nff) = (hp.n_embd, hp.n_expert_used, hp.n_ff_exp);
        hip.rms_norm(attn_out, &m.router_w, e, hp.eps, &w.rin)?;
        Self::mv(hip, w, &m.router, &w.rin, &w.logits_r)?;
        hip.route_ds2(
            &w.logits_r,
            None,
            hp.n_expert,
            used,
            false,
            (1, 0),
            true,
            1.0,
            &w.ids,
            &w.wts,
            1,
        )?;
        if let Some(s) = &m.down_scale {
            hip.scale_wts_by_expert(&w.wts, &w.ids, s, used)?;
        }
        hip.rms_norm(attn_out, &m.pre_norm_2, e, hp.eps, &w.rin)?;
        let act = if let Some(gu) = &m.gate_up {
            if gu.wants_q8_0_ids() {
                hip.quantize_q8_0(&w.rin, &w.q8d, &w.q8s, e)?;
            }
            gu.matvec_slots(
                hip,
                &w.ids,
                &w.rin,
                Some((&w.q8d, &w.q8s)),
                None,
                &w.pgu,
                used,
            )?;
            hip.gelu_mul_fused(&w.pgu, &w.pg, nff, used)?;
            &w.pg
        } else {
            let (g, u) = (m.gate.as_ref().expect("gate"), m.up.as_ref().expect("up"));
            if g.wants_q8_0_ids() || u.wants_q8_0_ids() {
                hip.quantize_q8_0(&w.rin, &w.q8d, &w.q8s, e)?;
            }
            g.matvec_slots(
                hip,
                &w.ids,
                &w.rin,
                Some((&w.q8d, &w.q8s)),
                None,
                &w.pg,
                used,
            )?;
            u.matvec_slots(
                hip,
                &w.ids,
                &w.rin,
                Some((&w.q8d, &w.q8s)),
                None,
                &w.pu,
                used,
            )?;
            hip.gelu_mul(&w.pg, &w.pu, used * nff)?;
            &w.pg
        };
        if m.down.wants_q8_0_ids() {
            hip.quantize_q8_0(act, &w.q8ad, &w.q8as, used * nff)?;
        }
        m.down.matvec_rows(
            hip,
            Some((&w.ids, 0, 1)),
            act,
            Some((&w.q8ad, &w.q8as)),
            &w.pd,
            used,
        )?;
        hip.combine_pairs(&w.routed, &w.pd, &w.wts, used, e, 1)
    }

    fn layers_step(&mut self, pos: usize, run: std::ops::Range<usize>) -> Result<(), HipError> {
        let hp = &self.cpu.hp;
        let (e, nh, eps) = (hp.n_embd, hp.n_head, hp.eps);
        let hip = &self.hip;
        // the rope tables of this position (the full layers carry the frequency factors)
        let swa_tab = rope_table(pos, hp.n_rot_swa, hp.rope_base_swa, None);
        let full_tab = rope_table(pos, hp.n_rot, hp.rope_base, self.cpu.rope_freqs());
        hip.upload_f32(&self.tab_swa, &swa_tab)?;
        hip.upload_f32(&self.tab_full, &full_tab)?;
        let w = &mut self.work;
        for l in &self.layers[run] {
            let (hd, nkv) = (l.hd, l.nkv);
            let (n_rot, tab) = if l.swa {
                (hp.n_rot_swa, &self.tab_swa)
            } else {
                (hp.n_rot, &self.tab_full)
            };
            hip.rms_norm(&w.x, &l.attn_norm, e, eps, &w.cur)?;
            Self::mv(hip, w, &l.q, &w.cur, &w.qraw)?;
            Self::mv(hip, w, &l.k, &w.cur, &w.kraw)?;
            match &l.v {
                Some(wv) => Self::mv(hip, w, wv, &w.cur, &w.vraw)?,
                None => hip.copy_range(&w.kraw, 0, &w.vraw, nkv * hd)?,
            }
            hip.rms_norm_fast(&w.qraw, &l.q_norm, hd, eps, &w.q, nh)?;
            hip.rms_norm_fast(&w.kraw, &l.k_norm, hd, eps, &w.k, nkv)?;
            hip.rms_norm_fast(&w.vraw, &self.ones, hd, eps, &w.v, nkv)?;
            hip.rope_neox_tab(&w.q, &w.qr, (nh, hd, n_rot), tab)?;
            hip.rope_neox_tab(&w.k, &w.kr, (nkv, hd, n_rot), tab)?;
            hip.kv_append_rows(&w.kr, &w.v, &l.kv.k, &l.kv.v, nkv, hd, pos, 1)?;
            hip.attention_sink(
                &w.qr,
                &l.kv.k,
                &l.kv.v,
                &self.neg_sinks,
                pos + 1,
                nh,
                nkv,
                hd,
                &w.scores,
                self.context,
                &w.att,
                1,
                if l.swa { hp.window } else { 0 },
                1.0,
            )?;
            Self::mv(hip, w, &l.o, &w.att, &w.out)?;
            hip.rms_norm(&w.out, &l.post_norm, e, eps, &w.attn_out)?;
            hip.add_inplace(&w.attn_out, &w.x, e)?;
            // the dense branch
            hip.rms_norm(&w.attn_out, &l.ffn_norm, e, eps, &w.cur)?;
            Self::mv(hip, w, &l.gate, &w.cur, &w.g)?;
            Self::mv(hip, w, &l.up, &w.cur, &w.u)?;
            hip.gelu_mul(&w.g, &w.u, hp.n_ff)?;
            Self::mv(hip, w, &l.down, &w.g, &w.mlp)?;
            if let Some(m) = &l.moe {
                Self::moe(hip, hp, w, m, &w.attn_out)?;
                hip.rms_norm(&w.routed, &m.post_norm_2, e, eps, &w.moe2)?;
                hip.rms_norm(&w.mlp, &m.post_norm_1, e, eps, &w.cur)?;
                hip.add_inplace(&w.cur, &w.moe2, e)?;
                hip.rms_norm(&w.cur, &l.post_ffw_norm, e, eps, &w.out)?;
            } else {
                hip.rms_norm(&w.mlp, &l.post_ffw_norm, e, eps, &w.out)?;
            }
            hip.add_inplace(&w.out, &w.attn_out, e)?;
            if let Some(s) = l.out_scale {
                hip.scale_all(&w.out, s, e)?;
            }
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
        let mut logits = self.hip.download_f32(&w.head, hp.n_vocab)?;
        if hp.softcap != 0.0 {
            let c = hp.softcap;
            logits.iter_mut().for_each(|v| *v = (*v / c).tanh() * c);
        }
        Ok(logits)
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

    /// `chunk` prompt tokens through all layers, run by run: a run of device layers takes the tokens one at a time (their KV advances in order), a
    /// run of host layers takes all of them through the CPU engine's batched forward. Same values as feeding the tokens one at a time.
    fn prefill_chunk(&mut self, chunk: &[u32]) -> Result<(), HipError> {
        let (e, n_layer, t) = (self.cpu.hp.n_embd, self.cpu.hp.n_layer, chunk.len());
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

    /// The whole sequence as one host state.
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        let mut state = self.state.clone();
        for (j, l) in self.layers.iter().enumerate() {
            let il = self.dev_idx[j];
            let LayerState::Attn(c) = &mut state.layers[il] else {
                continue;
            };
            let width = l.nkv * l.hd;
            let k = self.hip.kv_read(&l.kv.k, self.pos, l.nkv, l.hd)?;
            let v = self.hip.kv_read(&l.kv.v, self.pos, l.nkv, l.hd)?;
            *c = KvCache {
                format: KvFormat::F32,
                k: KvStore::from_f32(KvFormat::F32, &k, width),
                v: KvStore::values_from_f32(KvFormat::F32, &v, width),
                index: strata_engine::qsa::IndexCache::default(),
            };
        }
        state.pos = self.pos as u32;
        Ok(state)
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(&mut self, mut state: SeqState) -> Result<(), HipError> {
        let pos = state.pos as usize;
        let n_layer = self.cpu.hp.n_layer;
        if pos > self.context || state.layers.len() != n_layer {
            return Err(HipError::Invalid(format!(
                "a state of {pos} positions and {} layers does not fit the context {} and {n_layer} layers",
                state.layers.len(),
                self.context,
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
        for (j, l) in self.layers.iter().enumerate() {
            let il = self.dev_idx[j];
            let LayerState::Attn(c) = &state.layers[il] else {
                return Err(HipError::Invalid(format!(
                    "layer {il} of the slot is of another kind"
                )));
            };
            if c.k.len() != pos * l.nkv * l.hd || c.v.len() != pos * l.nkv * l.hd {
                return Err(HipError::Invalid(format!(
                    "layer {il}: {} cache values, expected {}",
                    c.k.len(),
                    pos * l.nkv * l.hd
                )));
            }
        }
        for (j, l) in self.layers.iter().enumerate() {
            let il = self.dev_idx[j];
            let LayerState::Attn(c) = &state.layers[il] else {
                return Err(HipError::Invalid(format!(
                    "layer {il} of the slot is of another kind"
                )));
            };
            let (k, v) = (c.k.to_f32(), c.v.to_f32());
            self.hip.kv_write(&l.kv.k, KvSide::Keys, &k, l.hd)?;
            self.hip.kv_write(&l.kv.v, KvSide::Values, &v, l.hd)?;
        }
        // the device layers' caches live on the device; the host layers keep the slot's
        for &il in &self.dev_idx {
            state.layers[il] = fresh.layers[il].clone();
        }
        self.state = state;
        self.pos = pos;
        Ok(())
    }

    /// The KV bytes the sequence holds now: the device layers' on the device, the host layers' (when split) on the host.
    #[must_use]
    pub fn kv_usage(&self) -> strata_engine::attention::KvUsage {
        let bytes: usize = self
            .layers
            .iter()
            .map(|l| self.pos * 2 * l.nkv * l.hd * 4)
            .sum();
        strata_engine::attention::KvUsage {
            device: Some(bytes as u64),
            host: (self.layers.len() < self.cpu.hp.n_layer).then(|| self.state.bytes() as u64),
        }
    }
}
