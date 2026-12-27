//! `gemma4` (Google Gemma 4 text models) on the HIP device (spec S24-R021, ADR 0035), fast mode only.
//!
//! Per layer: sliding-window or full attention (different head widths and KV head counts, weighted per-head RMS norms on the query and the
//! key, an unweighted one on the value, which is the raw key projection on layers without `attn_v`, NEOX rope from a host-made table with the
//! `rope_freqs` factors on the full layers, no score scale), a post-attention norm and residual, a dense GELU MLP and, in the MoE variants, a
//! parallel softmax-routed GELU expert branch (fused or separate gate/up experts, a per-expert output factor), the post norms, the residual and
//! an optional output scale; the embedding is scaled by `sqrt(n_embd)` and the logits are soft-capped on the host. Token by token, not
//! bit-identical to the CPU engine. When the model does not fit, [`plan_layers`] picks the layers for the device and the CPU engine runs the
//! others and the head (ADR 0038, which has the runs of the real Gemma 4 file). A KV format other than f32, exact mode and expert kinds
//! without a native kernel are refused with [`HipError::Unsupported`], so the server falls back to the CPU engine.
#![allow(
    clippy::expect_used,
    reason = "layer plans, per-layer device state and chunk buffers are created by the engine constructor or the caller before these paths run, so the lookups cannot fail; construction returns its errors (ADR 0040)"
)]

use strata_engine::attention::KvFormat;
use strata_engine::gemma4::Gemma4;
use strata_engine::model::{LayerState, SeqState};
use strata_gguf::GgufSet;

use crate::dense_seq::Kv;
use crate::mat::{Mat, f32_vec, model_error};
use crate::shared_impl::{
    mv_fn, plain_forward_fn, split_prefill_fn, split_step_fns, whole_model_accessors,
};
use crate::whole_model;
use crate::{Buffer, Hip, HipError, f32_buffer, f32_buffer_of};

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

/// Which layers go on the device for `budget` bytes (`crate::whole_model::plan_layers`); the CPU engine runs the others and the head.
///
/// # Errors
/// [`HipError::Unsupported`] when not even one layer fits; [`HipError::Invalid`] for a file the CPU engine refuses.
pub fn plan_layers(set: &GgufSet, context: usize, budget: u64) -> Result<Vec<bool>, HipError> {
    let cpu = Gemma4::load(set).map_err(model_error)?;
    let hp = &cpu.hp;
    let base = (128u64 << 20) + (hp.n_head * context) as u64 * 4;
    let cache = |il| context as u64 * 2 * cpu.kv_row_width(il) as u64 * 4;
    let experts = (hp.n_expert, hp.n_expert_used);
    whole_model::plan_layers(set, "gemma4", hp.n_layer, experts, base, cache, budget)
}

/// The (cos, sin) pairs of a NEOX rope at `pos`, as the CPU engine's `rope` makes them (angle `pos * base^(-2i/n_rot) / factor[i]`, the
/// frequency accumulated by repeated f32 multiplication).
fn rope_table(pos: usize, n_rot: usize, base: f32, factors: Option<&[f32]>) -> Vec<f32> {
    let half = n_rot / 2;
    let theta_scale = strata_engine::rope::theta_scale(base, n_rot);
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
        whole_model::check_load(&hip, "gemma4", context)?;
        for (hd, n_rot) in [(hp.head_dim, hp.n_rot), (hp.head_dim_swa, hp.n_rot_swa)] {
            whole_model::check_head(hd, n_rot, 512)?;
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
            let output_name = whole_model::output_name(set);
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

    whole_model_accessors!(
        Gemma4<'a>,
        "The CPU engine (the hyperparameters, the embedding)."
    );

    /// Forgets the sequence.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.state = self.cpu.new_state_with(KvFormat::F32);
    }

    mv_fn!();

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

    plain_forward_fn!();
    split_prefill_fn!();

    split_step_fns!(
        |_: &mut Self| Ok::<(), HipError>(()),
        |hp: &strata_engine::gemma4::Gemma4Hparams, logits: &mut Vec<f32>| if hp.softcap != 0.0 {
            let c = hp.softcap;
            logits.iter_mut().for_each(|v| *v = (*v / c).tanh() * c);
        }
    );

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
            *c = whole_model::read_kv(&self.hip, &l.kv, self.pos, l.nkv, l.hd)?;
        }
        state.pos = self.pos as u32;
        Ok(state)
    }

    /// Installs a state from [`Self::slot_state`] or a decoded slot.
    ///
    /// # Errors
    /// [`HipError::Invalid`] for a state of another shape or longer than the context; a device error.
    pub fn install_slot_state(&mut self, mut state: SeqState) -> Result<(), HipError> {
        let pos = whole_model::check_slot(&state, self.context, self.cpu.hp.n_layer)?;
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
                return Err(whole_model::wrong_kind(il));
            };
            whole_model::check_kv(il, c, pos * l.nkv * l.hd)?;
        }
        for (j, l) in self.layers.iter().enumerate() {
            let il = self.dev_idx[j];
            let LayerState::Attn(c) = &state.layers[il] else {
                return Err(whole_model::wrong_kind(il));
            };
            whole_model::write_kv(&self.hip, &l.kv, c, l.hd)?;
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
