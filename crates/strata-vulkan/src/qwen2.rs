//! `qwen2moe` on the native Vulkan layer (queue item 5): ungated GQA attention with QKV biases and NEOX RoPE (no QK-norm),
//! then a softmax-routed MoE feed-forward (weights not renormalised) with a sigmoid-gated shared expert. One shared device
//! and pipeline set for the whole model; batched 64-token chunks for prefill and single-token decode both run through the
//! same layer path. The matrices are F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (router F32); cooperative prompt
//! GEMMs run on production widths. Slots use the CPU engine's `qwen2` kind (`Slot::encode_qwen2`), so sessions move
//! between the CPU and Vulkan engines.

use strata_engine::model::SeqState;
use strata_engine::qwen2moe::{Qwen2Moe, Qwen2MoeHparams};
use strata_engine::rope::RopeScalingType;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

use crate::pooled::{Experts, LayerExperts, prepare_checked};
use crate::qwen35::{ActScratch, Mat, PAD_ROWS, Pipes, err, vec_f32};
use crate::routed_gqa::{
    AttnWeights, CardRoute, ChunkScratch, ChunkShape, Dims, Ffn, QkStep, ResidentKv, RopeKind,
    RoutedFfn, RoutedGqaVk, RoutedLayer, SharedFfn,
};
use crate::seq::{Head, MatShape, Role, load_role};
use crate::weights::WKind;
use crate::{Buffer, VkError, Vulkan};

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
    hp: &Qwen2MoeHparams,
    il: usize,
    max_ctx: usize,
    ring: Option<usize>,
) -> Result<RoutedLayer, VkError> {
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
            ring,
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
    Ok(RoutedLayer {
        attn,
        ffn: Ffn::Routed(Box::new(RoutedFfn {
            e,
            router,
            ff,
            n_expert: ne,
            n_expert_used: hp.n_expert_used,
            renorm: false,
            shared: Some(Box::new(SharedFfn {
                gate: sh_gate,
                up: sh_up,
                down: sh_down,
                gate_inp: sh_gate_inp,
                ff: shff,
            })),
        })),
        scratch,
        cs,
        pos: 0,
    })
}

/// A `qwen2moe` model on one native Vulkan device (queue item 5).
pub struct Qwen2Vk<'a> {
    model: Qwen2Moe<'a>,
    id: String,
    pub(crate) core: RoutedGqaVk<'a>,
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
        let kvdim = hp.n_head_kv * hp.head_dim;
        let resident = ResidentKv::new(&vk, kv_resident, max_ctx, kvdim)?;
        let ring = ResidentKv::ring(resident.as_ref());
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(load_layer(&vk, set, &hp, il, max_ctx, ring)?);
        }
        let head = Head::load(&vk, set, output, e)?;
        let rows = CHUNK2.max(PAD_ROWS);
        let hidden = vk.buffer(4 * (rows * e) as u64)?;
        let rope = vk.buffer(4 * (rows * hp.head_dim) as u64)?;
        let card = CardRoute::new(&vk, &pipes, hp.n_layer, hp.n_expert, hp.n_expert_used)?;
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
        let dims = Dims {
            label: "qwen2",
            chunk: CHUNK2,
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
        CHUNK2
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
    fn synthetic_qwen2moe_step_with_every_expert_resident_has_one_wait() {
        let set = set_of(&model_bytes(true));
        let mut dev = Qwen2Vk::open(&set, 16).unwrap();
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

    #[test]
    fn qwen2_engine_refuses_another_architecture() {
        let dense = testkit::tiny_qwen3_dense_opts(11, &testkit::Qwen2Opts::default());
        let set = set_of(&dense);
        let e = Qwen2Vk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("model:"), "{e}");
    }
}
