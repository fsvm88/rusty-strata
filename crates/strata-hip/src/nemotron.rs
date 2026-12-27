//! `nemotron_h_moe` (NVIDIA Nemotron-3-Nano) on the HIP device (spec S24-R020, ADR 0035), fast mode only.
//!
//! One block per layer behind a pre-norm and a residual: a Mamba2 mixer ([`crate::mamba2`]), grouped-query attention (interleaved rope when
//! the model rotates, a device KV cache), a dense squared-ReLU FFN, or a sigmoid-routed MoE (selection bias, optional normalisation and scale,
//! optional latent down/up projections around the experts, squared-ReLU experts without a gate matrix) plus a shared squared-ReLU expert.
//! Token by token, not bit-identical to the CPU engine. When the model does not fit, [`plan_layers`] picks the layers for the device and the
//! CPU engine runs the others and the head (ADR 0038, which has the runs of the real Nemotron-3-Nano file; the latent projections are
//! untested against a real file). A KV format other than f32, exact mode and expert kinds without a native kernel are refused with
//! [`HipError::Unsupported`], so the server falls back to the CPU engine.

use strata_engine::attention::KvFormat;
use strata_engine::mamba2::Mamba2Shape;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::nemotron_h::{BlockKind, NemotronH};
use strata_gguf::GgufSet;

use crate::dense_seq::Kv;
use crate::mamba2::{DMamba2, MambaWork};
use crate::mat::{Mat, f32_vec, model_error};
use crate::shared_impl::{
    mv_fn, plain_forward_fn, split_prefill_fn, split_step_fns, whole_model_accessors,
};
use crate::whole_model;
use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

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

/// Which layers go on the device for `budget` bytes (`crate::whole_model::plan_layers`); the CPU engine runs the others and the head.
///
/// # Errors
/// [`HipError::Unsupported`] when not even one layer fits; [`HipError::Invalid`] for a file the CPU engine refuses.
pub fn plan_layers(set: &GgufSet, context: usize, budget: u64) -> Result<Vec<bool>, HipError> {
    let cpu = NemotronH::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    let base = (128u64 << 20) + (hp.n_head * context) as u64 * 4;
    let cache = |il| match cpu.block_kind(il) {
        BlockKind::Attn => context as u64 * 2 * (hp.n_head_kv * hp.head_dim) as u64 * 4,
        _ => 0,
    };
    let experts = (hp.n_expert, hp.n_expert_used);
    whole_model::plan_layers(
        set,
        "nemotron_h_moe",
        hp.n_layer,
        experts,
        base,
        cache,
        budget,
    )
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
        whole_model::check_load(&hip, "nemotron_h_moe", context)?;
        whole_model::check_head(hp.head_dim, hp.n_rot, 256)?;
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
            let output_name = whole_model::output_name(set);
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

    whole_model_accessors!(
        NemotronH<'a>,
        "The CPU engine (the hyperparameters, the embedding)."
    );

    /// Forgets the sequence (the recurrent state is zeroed before the next token).
    pub fn reset(&mut self) {
        self.pos = 0;
        self.dirty = true;
        self.state = self.cpu.new_state_with(KvFormat::F32);
    }

    fn zero_state(&self) -> Result<(), HipError> {
        for layer in &self.layers {
            if let DBlock::Mamba(m) = &layer.block {
                m.zero_state(&self.hip, &self.shape)?;
            }
        }
        Ok(())
    }

    mv_fn!();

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

    plain_forward_fn!();
    split_prefill_fn!();

    split_step_fns!(
        |m: &mut Self| {
            if m.dirty {
                m.zero_state()?;
                m.dirty = false;
            }
            Ok::<(), HipError>(())
        },
        |_, _| {}
    );

    /// The whole sequence as one host state (the feed-forward layers keep an empty cache, as the CPU engine's state does).
    ///
    /// # Errors
    /// A device readback error.
    pub fn slot_state(&self) -> Result<SeqState, HipError> {
        let hp = &self.cpu.hp;
        let mut state = self.state.clone();
        for (j, layer) in self.layers.iter().enumerate() {
            let il = self.dev_idx[j];
            match (&layer.block, &mut state.layers[il]) {
                (DBlock::Mamba(m), LayerState::Linear(ls)) => {
                    *ls = m.read_state(&self.hip, &self.shape)?
                }
                (DBlock::Attn { kv, .. }, LayerState::Attn(c)) => {
                    *c = whole_model::read_kv(&self.hip, kv, self.pos, hp.n_head_kv, hp.head_dim)?;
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
        let pos = whole_model::check_slot(&state, self.context, self.cpu.hp.n_layer)?;
        let width = hp.n_head_kv * hp.head_dim;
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
                    whole_model::check_kv(il, c, pos * width)?;
                }
                (DBlock::Mamba(_), _) | (DBlock::Attn { .. }, _) => {
                    return Err(whole_model::wrong_kind(il));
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
                    whole_model::write_kv(&self.hip, kv, c, hp.head_dim)?;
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
