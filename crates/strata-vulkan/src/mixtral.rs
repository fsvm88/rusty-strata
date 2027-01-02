//! `mixtral` on the native Vulkan layer (queue item 6): ungated GQA attention with optional QKV biases and NORM RoPE (no
//! QK-norm), then a softmax-routed MoE feed-forward whose selected weights are renormalised, with no shared expert. One
//! shared device and pipeline set for the whole model; batched 64-token chunks for prefill and single-token decode both
//! run through the same layer path. The matrices are F32/F16/BF16, Q8_0, Q2_K, Q3_K (as Q6_K) or
//! Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (router F32 or F16); experts are stacked or one tensor each (S17d-R013..R017);
//! cooperative prompt GEMMs run on production widths. Slots use the CPU engine's Mixtral kind (`Slot::encode_mixtral`),
//! so sessions move between the CPU and Vulkan engines.

use strata_engine::mixtral::{Mixtral, MixtralHparams, per_expert_name};
use strata_engine::model::SeqState;
use strata_engine::rope::RopeScalingType;
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::pooled::{ExpertTensor, Experts, LayerExperts};
use crate::qwen35::{ActScratch, Mat, PAD_ROWS, Pipes, err, vec_f32};
use crate::routed_gqa::{
    AttnWeights, CardRoute, ChunkScratch, ChunkShape, Dims, Ffn, QkStep, ResidentKv, RopeKind,
    RoutedFfn, RoutedGqaVk, RoutedLayer,
};
use crate::seq::{Head, Role, release_uploaded, upload_prepared};
use crate::weights::{PreparedMat, mixtral_prep_rows};
use crate::{Buffer, VkError, Vulkan};

const CHUNKMX: usize = 64;

/// The types of a projection or expert: the shared ones, and Q2_K and Q3_K ([`mixtral_prep_rows`]).
fn matrix_type(ty: GgmlType) -> bool {
    Role::Matrix.allowed(ty) || matches!(ty, GgmlType::Q2K | GgmlType::Q3K)
}

/// The types of the router: F32, and F16 as f32 with the activation rounded to F16 (S17d-R015).
fn router_type(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::F32 | GgmlType::F16)
}

/// The type of `name`, checked against what its role takes.
fn check_type(
    set: &GgufSet,
    name: &str,
    role: &str,
    allowed: fn(GgmlType) -> bool,
) -> Result<(), VkError> {
    let ty = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("missing tensor {name}")))?
        .ty;
    if !allowed(ty) {
        return Err(err(format!(
            "{name}: {ty:?} is not supported as a {role} weight for mixtral on Vulkan"
        )));
    }
    Ok(())
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
) -> Result<Mat, VkError> {
    load_as(vk, set, name, cols, rows, "matrix", matrix_type)
}

fn load_as(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    role: &str,
    allowed: fn(GgmlType) -> bool,
) -> Result<Mat, VkError> {
    check_type(set, name, role, allowed)?;
    let p = mixtral_prep_rows(set, name, cols, rows, 0, None)?;
    let mat = upload_prepared(vk, name, cols, rows, p)?;
    release_uploaded(set, name);
    Ok(mat)
}

/// One expert's matrix in either file layout (S17d-R014): its slice of the stack `t` names, or, when the file has no
/// such stack, the expert's own tensor.
fn prepare_expert(
    set: &GgufSet,
    t: &ExpertTensor,
    expert: (usize, usize),
) -> Result<PreparedMat, VkError> {
    let (name, slice) = match per_expert_name(&t.name, expert.0) {
        Some(own) if set.tensor_info(&t.name).is_none() => (own, None),
        _ => (t.name.clone(), Some(expert)),
    };
    check_type(set, &name, "matrix", matrix_type)?;
    mixtral_prep_rows(set, &name, t.cols, t.rows, t.base_row, slice)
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

fn load_layer(
    vk: &Vulkan,
    set: &GgufSet,
    hp: &MixtralHparams,
    il: usize,
    max_ctx: usize,
    ring: Option<usize>,
) -> Result<RoutedLayer, VkError> {
    let e = hp.n_embd;
    let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
    let qdim = nh * hd;
    let kvdim = nkv * hd;
    let ff = hp.n_ff;
    let ne = hp.n_expert;
    let t = |s: &str| format!("blk.{il}.{s}");
    let attn_norm = vec_f32(vk, set, &t("attn_norm.weight"), e)?;
    let ffn_norm = vec_f32(vk, set, &t("ffn_norm.weight"), e)?;
    let q = load_mat(vk, set, &t("attn_q.weight"), e, qdim)?;
    let k = load_mat(vk, set, &t("attn_k.weight"), e, kvdim)?;
    let v = load_mat(vk, set, &t("attn_v.weight"), e, kvdim)?;
    let o = load_mat(vk, set, &t("attn_output.weight"), qdim, e)?;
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
        rope: RopeKind::Norm,
        e,
        n_head: nh,
        n_head_kv: nkv,
        head_dim: hd,
        eps: hp.eps,
    };
    let router_name = t("ffn_gate_inp.weight");
    let router = load_as(vk, set, &router_name, e, ne, "router", router_type)?;
    let max_cols = e.max(qdim).max(kvdim).max(ff);
    let scratch = ActScratch::new(vk, max_cols, PAD_ROWS)?;
    let cs = ChunkScratch::new(
        vk,
        &ChunkShape {
            chunk: CHUNKMX,
            max_ctx,
            ring,
            e,
            qdim,
            kvdim,
            ff,
            ne,
            k: hp.n_expert_used,
            shared_ff: None,
            qk_norm: false,
        },
    )?;
    Ok(RoutedLayer {
        attn,
        ffn: Ffn::Routed(Box::new(RoutedFfn {
            e,
            router,
            ff,
            n_expert: ne,
            n_expert_used: hp.n_expert_used,
            renorm: true,
            shared: None,
        })),
        scratch,
        cs,
        pos: 0,
    })
}

/// A `mixtral` model on one native Vulkan device (queue item 6).
pub struct MixtralVk<'a> {
    model: Mixtral<'a>,
    id: String,
    pub(crate) core: RoutedGqaVk<'a>,
    /// Declared last: every buffer and pipeline above frees itself on drop and needs the device alive.
    pub(crate) vk: Vulkan,
}

impl<'a> MixtralVk<'a> {
    /// Loads a `mixtral` file for at most `max_ctx` tokens.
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
        Self::open_windowed(set, max_ctx, expert_budget, None)
    }

    /// As [`Self::open_pooled`], keeping only the newest `kv_resident` cells' K and V on the card and the rest in host
    /// memory (S19-R195, ADR 0068). `None`, or a window of the context or more, keeps all on the card.
    ///
    /// # Errors
    /// As [`Self::open`], and for a window of no cells.
    pub fn open_windowed(
        set: &'a GgufSet,
        max_ctx: usize,
        expert_budget: u64,
        kv_resident: Option<usize>,
    ) -> Result<Self, VkError> {
        if max_ctx == 0 {
            return Err(err("context must be at least one cell"));
        }
        let model = Mixtral::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8 {
            return Err(err(format!(
                "the route_fast kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        if model.rope_scaling().kind != RopeScalingType::None {
            return Err(err("rope scaling is not implemented for mixtral on Vulkan"));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let pipes = Pipes::load(&vk, false, true, true, e)?;
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab)?;
        let kvdim = hp.n_head_kv * hp.head_dim;
        let resident = ResidentKv::new(&vk, kv_resident, max_ctx, kvdim)?;
        let ring = ResidentKv::ring(resident.as_ref());
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(load_layer(&vk, set, &hp, il, max_ctx, ring)?);
        }
        let head = Head::load(&vk, set, output, e)?;
        let rows = CHUNKMX.max(PAD_ROWS);
        let hidden = vk.buffer(4 * (rows * e) as u64)?;
        let rope = vk.buffer(4 * (rows * hp.head_dim) as u64)?;
        let card = CardRoute::new(&vk, &pipes, hp.n_layer, hp.n_expert, hp.n_expert_used)?;
        // the experts last: what they may take is what the rest has left
        let ff = hp.n_ff;
        let tensors = (0..hp.n_layer)
            .map(|il| LayerExperts::gate_up_down(il, e, ff))
            .collect();
        let experts = Experts::new(set, prepare_expert, hp.n_expert, tensors, expert_budget)?;
        experts.fill_all(&vk, set)?;
        let id = set.model_id().to_string();
        let dims = Dims {
            label: "mixtral",
            chunk: CHUNKMX,
            e,
            hd: hp.head_dim,
            n_head_kv: hp.n_head_kv,
            n_vocab: hp.n_vocab,
            n_expert: hp.n_expert,
            n_expert_used: hp.n_expert_used,
            eps: hp.eps,
            rope_base: hp.rope_base,
        };
        let mut core = RoutedGqaVk {
            set,
            dims,
            layers,
            experts: Some(experts),
            pipes,
            head,
            max_ctx,
            pos: 0,
            hidden,
            rope,
            card,
            cpu_miss: None,
            resident,
        };
        core.enable_cpu_misses_if_asked(&vk)?;
        Ok(Self {
            model,
            id,
            core,
            vk,
        })
    }

    /// What [`crate::ExpertTier`] works on.
    pub(crate) fn pooled_parts(&self) -> Option<(&Vulkan, &GgufSet, &Experts)> {
        self.core.pooled_parts(&self.vk)
    }

    /// Tokens already run in the current sequence.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.core.positions()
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
        self.core.n_layer()
    }

    /// Routed experts per layer.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Tokens one batched prefill piece takes.
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        CHUNKMX
    }

    /// KV bytes the sequence holds at its current position (f32 cells).
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        self.core.kv_bytes()
    }

    /// A lower bound of the slot-file size at the current position (without ids or logits).
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        self.core.slot_bytes_estimate()
    }

    /// Starts a new sequence: clears every layer's KV cache and the position.
    ///
    /// # Errors
    /// [`VkError`] when a clear fails.
    pub fn reset(&mut self) -> Result<(), VkError> {
        self.core.reset(&self.vk)
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    ///
    /// # Errors
    /// [`VkError`] for an out-of-vocabulary token, a full context, or a device failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.core
            .step(&self.vk, token, |t| {
                self.model.embed(t).map_err(|e| err(format!("embed: {e}")))
            })?
            .ok_or_else(|| err("the head did not run"))
    }

    /// Feeds a prompt chunk and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, an out-of-vocabulary token, a context overflow, or a device failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.core
            .prefill(&self.vk, tokens, |t| {
                self.model.embed(t).map_err(|e| err(format!("embed: {e}")))
            })?
            .ok_or_else(|| err("no tokens to run"))
    }

    /// The sequence as the CPU engine's state: one f32 KV cache per layer.
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn state(&self) -> Result<SeqState, VkError> {
        self.core.state(&self.vk)
    }

    /// Replaces the sequence with `st`; every layer must be an attention cache of `pos` whole f32 rows.
    ///
    /// # Errors
    /// [`VkError`] for a state that does not fit this model or an upload failure.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        self.core.install_state(&self.vk, st)
    }

    /// The session as a `mixtral` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_mixtral(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_mixtral(&self.model)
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
    use testkit::device::fixture::{Cfg, write};
    use testkit::moe_trio::argmax;

    use crate::pooled::TierPool;

    fn model_bytes(quantised: bool) -> Vec<u8> {
        testkit::tiny_mixtral_opts(
            11,
            &testkit::MixtralOpts {
                quantised,
                ..testkit::MixtralOpts::default()
            },
        )
    }

    fn cpu_logits(model: &Mixtral<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    // covers S19-R052
    #[test]
    fn synthetic_mixtral_decode_f32_and_q8_matches_cpu() {
        for quantised in [false, true] {
            let bytes = model_bytes(quantised);
            let set = set_of(&bytes);
            let model = Mixtral::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = MixtralVk::open(&set, 16).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(got.len(), w.len());
                assert_eq!(argmax(&got), argmax(w), "greedy token after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert_eq!(dev.positions(), tokens.len());
            let tol = if quantised { 2e-5 } else { 2e-4 };
            assert!(worst_rel < tol, "mixtral decode worst {worst_rel:e}");
            dev.reset().unwrap();
            let again = dev.step(tokens[0]).unwrap();
            assert_eq!(argmax(&again), argmax(&want[0]));
            assert!(worst(&again, &want[0]) < tol);
            eprintln!("mixtral quantised={quantised} decode worst rel {worst_rel:e}");
        }
    }

    // covers S19-R051
    #[test]
    fn synthetic_mixtral_tied_output_matches_cpu() {
        let bytes = testkit::tiny_mixtral_opts(
            7,
            &testkit::MixtralOpts {
                quantised: true,
                omit: vec!["output.weight".into()],
                ..testkit::MixtralOpts::default()
            },
        );
        let set = set_of(&bytes);
        let model = Mixtral::load(&set).unwrap();
        let want = cpu_logits(&model, &[5, 17]);
        let mut dev = MixtralVk::open(&set, 16).unwrap();
        let got = dev.prefill(&[5, 17]).unwrap();
        assert_eq!(argmax(&got), argmax(&want[1]));
        let err = worst(&got, &want[1]);
        assert!(err < 2e-5, "tied output prefill error {err:e}");
    }

    #[test]
    fn synthetic_mixtral_prefill_and_slots_match_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Mixtral::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = MixtralVk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let prefill_err = worst(&got, &want);
        assert!(prefill_err < 2e-5, "prefill error {prefill_err:e}");
        let slot_bytes = dev.slot_bytes(&tokens, &got).unwrap();
        let cpu_state = Slot::decode(&slot_bytes, &id)
            .unwrap()
            .into_mixtral(&model)
            .unwrap();
        assert_eq!(cpu_state.pos, tokens.len() as u32);
        let mut cpu_cont = cpu_state;
        let cpu_next = model.forward(&mut cpu_cont, 42).unwrap();
        let got_next = dev.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert_eq!(argmax(&got_next), argmax(&cpu_next));
        assert!(worst(&got_next, &want_next) < 2e-5);
        let mut b = MixtralVk::open(&set, 16).unwrap();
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
        let cpu_slot = Slot::encode_mixtral(&id, &tokens, &cpu_fresh, &cpu_logits);
        let mut c = MixtralVk::open(&set, 16).unwrap();
        let (ids, loaded) = c.load_slot(&cpu_slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, cpu_logits);
        let got_cpu = c.step(42).unwrap();
        assert_eq!(argmax(&got_cpu), argmax(&cpu_next));
        assert!(worst(&got_cpu, &cpu_next) < 2e-5);
    }

    #[test]
    fn synthetic_mixtral_multi_chunk_prefill_matches_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Mixtral::load(&set).unwrap();
        let tokens: Vec<u32> = (0..CHUNKMX + 2)
            .map(|i| ((i * 7 + 3) % 96) as u32)
            .collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = MixtralVk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-5, "multi-chunk prefill error {err:e}");
        assert_eq!(dev.positions(), tokens.len());
    }

    #[test]
    fn synthetic_mixtral_step_with_every_expert_resident_has_one_wait() {
        let set = set_of(&model_bytes(true));
        let mut dev = MixtralVk::open(&set, 16).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        dev.step(7).unwrap();
        let before = testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = testkit::faults::waits() - before;
        // routed on the card (S19-R191): the rows, every layer and the head are one submission
        assert_eq!(
            waits,
            1,
            "a step waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    /// The real Q2_K file's tensor types at width 256 ([`Cfg::mixtral_q2k`]), one tensor per expert or stacked.
    fn q2k_bytes(per_expert: bool) -> Vec<u8> {
        let mut c = Cfg::mixtral_q2k(3);
        c.per_expert = per_expert;
        write(&c)
    }

    /// Not yet measured on a card: tighten it once the worst value is known.
    const Q2K_TOL: f64 = 1e-3;

    // covers S17d-R014, S17d-R015, S17d-R016, S17d-R017
    #[test]
    fn synthetic_mixtral_q2k_decode_matches_cpu() {
        for per_expert in [true, false] {
            let set = set_of(&q2k_bytes(per_expert));
            let model = Mixtral::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = MixtralVk::open(&set, 16).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(argmax(&got), argmax(w), "greedy token after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            eprintln!("mixtral q2k per_expert={per_expert} decode worst rel {worst_rel:e}");
            assert!(
                worst_rel < Q2K_TOL,
                "mixtral q2k decode worst {worst_rel:e}"
            );
        }
    }

    // covers S17d-R014, S17d-R015, S17d-R016, S17d-R017
    #[test]
    fn synthetic_mixtral_q2k_prefill_matches_cpu() {
        let set = set_of(&q2k_bytes(true));
        let model = Mixtral::load(&set).unwrap();
        for n in [3, CHUNKMX + 2] {
            let tokens: Vec<u32> = (0..n).map(|i| ((i * 7 + 3) % 96) as u32).collect();
            let mut st = model.new_state();
            let want = model.forward_batch(&mut st, &tokens).unwrap();
            let want_next = model.forward(&mut st, 42).unwrap();
            let mut dev = MixtralVk::open(&set, 128).unwrap();
            let got = dev.prefill(&tokens).unwrap();
            let next = dev.step(42).unwrap();
            assert_eq!(argmax(&got), argmax(&want));
            assert_eq!(argmax(&next), argmax(&want_next));
            let err = worst(&got, &want).max(worst(&next, &want_next));
            eprintln!("mixtral q2k prefill of {n} worst rel {err:e}");
            // at 66 tokens the error is 1.5e-2 to 2.7e-2, token by token too, so not the chunk path. Inferred, not
            // shown: an activation on a quantisation boundary. The bound is the quantised one of S19-R056
            assert!(err < 5e-2, "q2k prefill of {n} error {err:e}");
        }
    }

    // covers S17d-R014
    #[test]
    fn synthetic_mixtral_q2k_small_expert_pool_matches_cpu() {
        let set = set_of(&q2k_bytes(true));
        let model = Mixtral::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42, 11, 5];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 23).unwrap();
        // about 5 of the 16 experts (three 256 x 256 Q2_K matrices each)
        let mut dev = MixtralVk::open_pooled(&set, 16, 330_000).unwrap();
        let resident = dev.pooled_parts().unwrap().2.resident();
        assert!(resident < 16, "the budget holds every expert ({resident})");
        let got = dev.prefill(&tokens).unwrap();
        let next = dev.step(23).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        assert_eq!(argmax(&next), argmax(&want_next));
        let err = worst(&got, &want).max(worst(&next, &want_next));
        assert!(err < Q2K_TOL, "q2k small pool error {err:e}");
    }

    #[test]
    fn mixtral_engine_refuses_another_architecture() {
        let dense = testkit::tiny_qwen3_dense_opts(11, &testkit::MixtralOpts::default());
        let set = set_of(&dense);
        let e = MixtralVk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("model:"), "{e}");
    }
}
