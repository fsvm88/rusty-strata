//! `qwen3moe` (queue item 4) and dense `qwen3` (queue item 7) on the native Vulkan layer: ungated GQA attention with
//! QK-norm and NEOX RoPE, then either a softmax-routed MoE feed-forward with no shared expert or a dense SwiGLU FFN. One
//! shared device and pipeline set for the whole model; batched 64-token chunks for prefill and single-token decode both
//! run through the same layer path. The matrices are F32/F16/BF16 or Q8_0/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL (router F32);
//! cooperative prompt GEMMs run on production widths. Slots use the CPU engine's `qwen3` kind (`Slot::encode_qwen3`), so
//! sessions move between the CPU and Vulkan engines.

use strata_engine::model::SeqState;
use strata_engine::qwen3moe::{Qwen3Moe, Qwen3MoeHparams};
use strata_engine::rope::RopeScalingType;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

use crate::pooled::{Experts, LayerExperts, prepare_checked};
use crate::qwen35::{ActScratch, Mat, PAD_ROWS, Pipes, err, vec_f32};
use crate::routed_gqa::{
    AttnWeights, CardRoute, ChunkScratch, ChunkShape, DenseFfn, Dims, Ffn, QkStep, ResidentKv,
    RopeKind, RoutedFfn, RoutedGqaVk, RoutedLayer,
};
use crate::seq::{Head, MatShape, Role, load_role};
use crate::{VkError, Vulkan};

const CHUNK3: usize = 64;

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
    load_role(vk, set, "qwen3moe", role, name, shape)
}

fn load_layer(
    vk: &Vulkan,
    set: &GgufSet,
    hp: &Qwen3MoeHparams,
    il: usize,
    max_ctx: usize,
    ring: Option<usize>,
) -> Result<RoutedLayer, VkError> {
    let e = hp.n_embd;
    let (nh, nkv, hd) = (hp.n_head, hp.n_head_kv, hp.head_dim);
    let qdim = nh * hd;
    let kvdim = nkv * hd;
    let dense = hp.n_expert == 0;
    let ff = if dense { hp.n_ff } else { hp.n_ff_exp };
    let ne = hp.n_expert;
    let t = |s: &str| format!("blk.{il}.{s}");
    let attn_norm = vec_f32(vk, set, &t("attn_norm.weight"), e)?;
    let ffn_norm = vec_f32(vk, set, &t("ffn_norm.weight"), e)?;
    let q = load_mat(vk, set, &t("attn_q.weight"), e, qdim, Role::Matrix)?;
    let k = load_mat(vk, set, &t("attn_k.weight"), e, kvdim, Role::Matrix)?;
    let v = load_mat(vk, set, &t("attn_v.weight"), e, kvdim, Role::Matrix)?;
    let o = load_mat(vk, set, &t("attn_output.weight"), qdim, e, Role::Matrix)?;
    let q_norm = vec_f32(vk, set, &t("attn_q_norm.weight"), hd)?;
    let k_norm = vec_f32(vk, set, &t("attn_k_norm.weight"), hd)?;
    let attn = AttnWeights {
        attn_norm,
        ffn_norm,
        q,
        k,
        v,
        o,
        qk: QkStep::Norm,
        q_norm: Some(q_norm),
        k_norm: Some(k_norm),
        bq: None,
        bk: None,
        bv: None,
        rope: RopeKind::Neox,
        e,
        n_head: nh,
        n_head_kv: nkv,
        head_dim: hd,
        eps: hp.eps,
    };
    let ffn = if dense {
        Ffn::Dense(Box::new(DenseFfn {
            gate: load_mat(vk, set, &t("ffn_gate.weight"), e, ff, Role::Matrix)?,
            up: load_mat(vk, set, &t("ffn_up.weight"), e, ff, Role::Matrix)?,
            down: load_mat(vk, set, &t("ffn_down.weight"), ff, e, Role::Matrix)?,
        }))
    } else {
        let router = load_mat(vk, set, &t("ffn_gate_inp.weight"), e, ne, Role::Router)?;
        Ffn::Routed(Box::new(RoutedFfn {
            e,
            router,
            ff,
            n_expert: ne,
            n_expert_used: hp.n_expert_used,
            renorm: true,
            shared: None,
        }))
    };
    let max_cols = e.max(qdim).max(kvdim).max(ff);
    let scratch = ActScratch::new(vk, max_cols, PAD_ROWS)?;
    let cs = ChunkScratch::new(
        vk,
        &ChunkShape {
            chunk: CHUNK3,
            max_ctx,
            ring,
            e,
            qdim,
            kvdim,
            ff,
            ne: ne.max(1),
            k: hp.n_expert_used.max(1),
            shared_ff: None,
            qk_norm: true,
        },
    )?;
    Ok(RoutedLayer {
        attn,
        ffn,
        scratch,
        cs,
        pos: 0,
    })
}

/// A `qwen3moe` or dense `qwen3` model on one native Vulkan device (queue items 4 and 7).
pub struct Qwen3Vk<'a> {
    model: Qwen3Moe<'a>,
    id: String,
    pub(crate) core: RoutedGqaVk<'a>,
    /// Declared last: every buffer and pipeline above frees itself on drop and needs the device alive.
    pub(crate) vk: Vulkan,
}

impl<'a> Qwen3Vk<'a> {
    /// Loads a `qwen3moe` or dense `qwen3` file for at most `max_ctx` tokens.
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
        let model = Qwen3Moe::load(set).map_err(|e| err(format!("model: {e}")))?;
        let hp = model.hp.clone();
        if hp.n_expert > 0 && (hp.n_expert > 256 || hp.n_expert_used == 0 || hp.n_expert_used > 8) {
            return Err(err(format!(
                "the route_fast kernel needs 1..=256 experts and 1..=8 used, got {} and {}",
                hp.n_expert, hp.n_expert_used
            )));
        }
        if model.rope_scaling().kind != RopeScalingType::None {
            return Err(err(
                "rope scaling is not implemented for qwen3/qwen3moe on Vulkan",
            ));
        }
        let vk = Vulkan::new()?;
        let e = hp.n_embd;
        let pipes = Pipes::load(&vk, false, true, hp.n_expert > 0, e)?;
        let out_name = if set.tensor_info("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output = load_mat(&vk, set, out_name, e, hp.n_vocab, Role::Matrix)?;
        let kvdim = hp.n_head_kv * hp.head_dim;
        let resident = ResidentKv::new(&vk, kv_resident, max_ctx, kvdim)?;
        let ring = ResidentKv::ring(resident.as_ref());
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            layers.push(load_layer(&vk, set, &hp, il, max_ctx, ring)?);
        }
        let head = Head::load(&vk, set, output, e)?;
        let rows = CHUNK3.max(PAD_ROWS);
        let hidden = vk.buffer(4 * (rows * e) as u64)?;
        let rope = vk.buffer(4 * (rows * hp.head_dim) as u64)?;
        let card = match hp.n_expert {
            0 => None,
            n => CardRoute::new(&vk, &pipes, hp.n_layer, n, hp.n_expert_used)?,
        };
        // the experts last: what they may take is what the rest has left
        let experts = if hp.n_expert > 0 {
            let ff = hp.n_ff_exp;
            let tensors = (0..hp.n_layer)
                .map(|il| LayerExperts::gate_up_down(il, e, ff))
                .collect();
            let experts = Experts::new(
                set,
                |set, t, expert| {
                    prepare_checked(set, t, expert, "qwen3moe", |ty| Role::Matrix.allowed(ty))
                },
                hp.n_expert,
                tensors,
                expert_budget,
            )?;
            experts.fill_all(&vk, set)?;
            Some(experts)
        } else {
            None
        };
        let id = set.model_id().to_string();
        let dims = Dims {
            label: "qwen3",
            chunk: CHUNK3,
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
            experts,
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
        CHUNK3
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
            .ok_or_else(|| err("the head produced no logits"))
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
            .ok_or_else(|| err("the prompt produced no logits"))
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

    /// The session as a `qwen3` slot file (the CPU engine's own kind).
    ///
    /// # Errors
    /// [`VkError`] on a readback failure.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        let st = self.state()?;
        Ok(Slot::encode_qwen3(&self.id, ids, &st, logits))
    }

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign or damaged file, one longer than this engine's context, or a state that does not fit.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| err(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_qwen3(&self.model)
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
        testkit::tiny_qwen3moe_opts(
            11,
            &testkit::Qwen3Opts {
                quantised,
                ..testkit::Qwen3Opts::default()
            },
        )
    }

    fn dense_bytes(quantised: bool) -> Vec<u8> {
        testkit::tiny_qwen3_dense_opts(
            11,
            &testkit::Qwen3Opts {
                quantised,
                ..testkit::Qwen3Opts::default()
            },
        )
    }

    fn cpu_logits(model: &Qwen3Moe<'_>, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut st = model.new_state();
        tokens
            .iter()
            .map(|&t| model.forward(&mut st, t).unwrap())
            .collect()
    }

    // covers S19-R049, S19-R052
    #[test]
    fn synthetic_qwen3moe_decode_f32_and_q8_matches_cpu() {
        for quantised in [false, true] {
            let bytes = model_bytes(quantised);
            let set = set_of(&bytes);
            let model = Qwen3Moe::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = Qwen3Vk::open(&set, 16).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(got.len(), w.len());
                assert_eq!(argmax(&got), argmax(w), "greedy token after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert_eq!(dev.positions(), tokens.len());
            let tol = if quantised { 2e-5 } else { 2e-4 };
            assert!(worst_rel < tol, "qwen3moe decode worst {worst_rel:e}");
            dev.reset().unwrap();
            let again = dev.step(tokens[0]).unwrap();
            assert_eq!(argmax(&again), argmax(&want[0]));
            assert!(worst(&again, &want[0]) < tol);
            eprintln!("qwen3moe quantised={quantised} decode worst rel {worst_rel:e}");
        }
    }

    // covers S19-R051
    #[test]
    fn synthetic_qwen3moe_tied_output_matches_cpu() {
        let bytes = testkit::tiny_qwen3moe_opts(
            7,
            &testkit::Qwen3Opts {
                quantised: true,
                omit: vec!["output.weight".into()],
                ..testkit::Qwen3Opts::default()
            },
        );
        let set = set_of(&bytes);
        let model = Qwen3Moe::load(&set).unwrap();
        let want = cpu_logits(&model, &[5, 17]);
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&[5, 17]).unwrap();
        assert_eq!(argmax(&got), argmax(&want[1]));
        let err = worst(&got, &want[1]);
        assert!(err < 2e-5, "tied output prefill error {err:e}");
    }

    #[test]
    fn synthetic_qwen3moe_prefill_and_slots_match_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen3Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let prefill_err = worst(&got, &want);
        assert!(prefill_err < 2e-5, "prefill error {prefill_err:e}");
        let slot_bytes = dev.slot_bytes(&tokens, &got).unwrap();
        let cpu_state = Slot::decode(&slot_bytes, &id)
            .unwrap()
            .into_qwen3(&model)
            .unwrap();
        assert_eq!(cpu_state.pos, tokens.len() as u32);
        let mut cpu_cont = cpu_state;
        let cpu_next = model.forward(&mut cpu_cont, 42).unwrap();
        let got_next = dev.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert_eq!(argmax(&got_next), argmax(&cpu_next));
        assert!(worst(&got_next, &want_next) < 2e-5);
        let mut b = Qwen3Vk::open(&set, 16).unwrap();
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
        let cpu_slot = Slot::encode_qwen3(&id, &tokens, &cpu_fresh, &cpu_logits);
        let mut c = Qwen3Vk::open(&set, 16).unwrap();
        let (ids, loaded) = c.load_slot(&cpu_slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, cpu_logits);
        let got_cpu = c.step(42).unwrap();
        assert_eq!(argmax(&got_cpu), argmax(&cpu_next));
        assert!(worst(&got_cpu, &cpu_next) < 2e-5);
    }

    #[test]
    fn synthetic_qwen3moe_multi_chunk_prefill_matches_cpu() {
        let bytes = model_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen3Moe::load(&set).unwrap();
        let tokens: Vec<u32> = (0..CHUNK3 + 2).map(|i| ((i * 7 + 3) % 96) as u32).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = Qwen3Vk::open(&set, 128).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-5, "multi-chunk prefill error {err:e}");
        assert_eq!(dev.positions(), tokens.len());
    }

    #[test]
    fn synthetic_qwen3_dense_decode_matches_cpu() {
        for quantised in [false, true] {
            let bytes = dense_bytes(quantised);
            let set = set_of(&bytes);
            let model = Qwen3Moe::load(&set).unwrap();
            let tokens = [7u32, 19, 3, 42];
            let want = cpu_logits(&model, &tokens);
            let mut dev = Qwen3Vk::open(&set, 16).unwrap();
            let mut worst_rel = 0f64;
            for (&tok, w) in tokens.iter().zip(&want) {
                let got = dev.step(tok).unwrap();
                assert_eq!(got.len(), w.len());
                assert_eq!(argmax(&got), argmax(w), "greedy token after {tok}");
                worst_rel = worst_rel.max(worst(&got, w));
            }
            assert_eq!(dev.positions(), tokens.len());
            let tol = if quantised { 2e-5 } else { 2e-4 };
            assert!(worst_rel < tol, "dense qwen3 decode worst {worst_rel:e}");
            dev.reset().unwrap();
            let again = dev.step(tokens[0]).unwrap();
            assert_eq!(argmax(&again), argmax(&want[0]));
            assert!(worst(&again, &want[0]) < tol);
            eprintln!("dense qwen3 quantised={quantised} decode worst rel {worst_rel:e}");
        }
    }

    #[test]
    fn synthetic_qwen3_dense_prefill_and_slots_match_cpu() {
        let bytes = dense_bytes(true);
        let set = set_of(&bytes);
        let model = Qwen3Moe::load(&set).unwrap();
        let id = set.model_id().to_string();
        let tokens = [7u32, 19, 3];
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &tokens).unwrap();
        let want_next = model.forward(&mut st, 42).unwrap();
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let prefill_err = worst(&got, &want);
        assert!(prefill_err < 2e-5, "dense prefill error {prefill_err:e}");
        let slot_bytes = dev.slot_bytes(&tokens, &got).unwrap();
        let cpu_state = Slot::decode(&slot_bytes, &id)
            .unwrap()
            .into_qwen3(&model)
            .unwrap();
        assert_eq!(cpu_state.pos, tokens.len() as u32);
        let mut cpu_cont = cpu_state;
        let cpu_next = model.forward(&mut cpu_cont, 42).unwrap();
        let got_next = dev.step(42).unwrap();
        assert_eq!(argmax(&got_next), argmax(&want_next));
        assert_eq!(argmax(&got_next), argmax(&cpu_next));
        assert!(worst(&got_next, &want_next) < 2e-5);
        let mut b = Qwen3Vk::open(&set, 16).unwrap();
        let (ids, logits) = b.load_slot(&slot_bytes).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        let restored = b.step(42).unwrap();
        assert_eq!(worst(&restored, &got_next), 0.0);
        let mut cpu_fresh = model.new_state();
        let mut cpu_logits = Vec::new();
        for &tok in &tokens {
            cpu_logits = model.forward(&mut cpu_fresh, tok).unwrap();
        }
        let cpu_slot = Slot::encode_qwen3(&id, &tokens, &cpu_fresh, &cpu_logits);
        let mut c = Qwen3Vk::open(&set, 16).unwrap();
        let (ids, loaded) = c.load_slot(&cpu_slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(loaded, cpu_logits);
        let got_cpu = c.step(42).unwrap();
        assert_eq!(argmax(&got_cpu), argmax(&cpu_next));
        assert!(worst(&got_cpu, &cpu_next) < 2e-5);
        let long: Vec<u32> = (0..CHUNK3 + 2).map(|i| ((i * 7 + 3) % 96) as u32).collect();
        let mut st = model.new_state();
        let want = model.forward_batch(&mut st, &long).unwrap();
        let mut dev = Qwen3Vk::open(&set, 128).unwrap();
        let got = dev.prefill(&long).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-5, "dense multi-chunk prefill error {err:e}");
    }

    #[test]
    fn synthetic_qwen3_dense_failed_submission_keeps_the_position() {
        let set = set_of(&dense_bytes(false));
        let mut clean = Qwen3Vk::open(&set, 16).unwrap();
        let want = clean.step(7).unwrap();
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        let guard = testkit::faults::lock();
        testkit::faults::arm(testkit::faults::Fault::Record, 0, 1);
        let failed = dev.step(7);
        testkit::faults::disarm();
        drop(guard);
        assert!(
            failed.is_err(),
            "the injected recording failure must surface"
        );
        assert_eq!(dev.positions(), 0, "a failed step must not advance");
        let got = dev.step(7).unwrap();
        assert_eq!(dev.positions(), 1);
        assert_eq!(got, want, "a retry must match a clean engine bit for bit");
    }

    #[test]
    fn synthetic_qwen3_dense_step_has_one_forward_wait() {
        let set = set_of(&dense_bytes(false));
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
        assert!(dev.n_layer() >= 2, "the check needs more than one layer");
        dev.step(7).unwrap();
        let before = testkit::faults::waits();
        dev.step(19).unwrap();
        let waits = testkit::faults::waits() - before;
        // the one forward submission, which also copies the rows in; the logits are read without a wait: none per layer
        assert_eq!(
            waits,
            1,
            "a dense step waited {waits} times over {} layers",
            dev.n_layer()
        );
    }

    #[test]
    fn synthetic_qwen3moe_step_with_every_expert_resident_has_one_wait() {
        let set = set_of(&model_bytes(true));
        let mut dev = Qwen3Vk::open(&set, 16).unwrap();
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

    // covers S19-R047
    #[test]
    fn qwen3_engine_refuses_another_architecture() {
        let other = testkit::tiny_qwen2moe_opts(11, &testkit::Qwen2Opts::default());
        let set = set_of(&other);
        let e = Qwen3Vk::open(&set, 16).err().unwrap().to_string();
        assert!(e.contains("model:"), "{e}");
    }
}

#[cfg(test)]
mod make_room_tests {
    use strata_testkit::faults::{self, Fault};
    use strata_testkit::{self as testkit, require};

    use super::*;
    use crate::VkEngine;

    fn rows(e: &mut dyn VkEngine) -> Vec<Vec<f32>> {
        e.reset().unwrap();
        e.prefill(&[7, 19, 3, 42, 11, 5, 23, 31]).unwrap();
        (0..4).map(|t| e.step(t + 2).unwrap()).collect()
    }

    // covers S19-R185: a real shortage in the middle of a request is met by the pool, with the same logits
    #[test]
    fn a_card_that_refuses_new_slabs_mid_request_changes_no_logit() {
        if Vulkan::new().is_err() {
            require::missing("vulkan", "no Vulkan device");
            return;
        }
        let bytes = testkit::tiny_qwen3moe_opts(
            11,
            &testkit::Qwen3Opts {
                quantised: false,
                ..Default::default()
            },
        );
        let set = GgufSet::from_bytes(bytes).unwrap();
        let mut e = Qwen3Vk::open_pooled(&set, 32, u64::MAX).unwrap();
        let want = rows(&mut e);
        let total = e.expert_tier().unwrap().expert_total_bytes();
        let all = e.expert_tier().unwrap().expert_resident_slots();

        // from nothing to a third of the experts, then the budget for all of them with the rest not loaded
        let tier = e.expert_tier_mut().unwrap();
        tier.resize_expert_cache_bytes(0).unwrap();
        tier.resize_expert_cache_bytes(total / 3).unwrap();
        tier.preload_hottest(&[], usize::MAX).unwrap();
        tier.resize_expert_cache_bytes(total).unwrap();
        let held = tier.expert_resident_slots();
        assert!(held > 0 && held < all, "{held} of {all}");
        tier.take_expert_stats();
        // from here no video memory is admitted
        e.vk.floor.set(u64::MAX);
        let got = rows(&mut e);
        e.vk.floor.set(0);

        assert_eq!(got, want);
        let tier = e.expert_tier().unwrap();
        assert!(tier.take_expert_stats().misses > 0, "nothing was loaded");
        assert!(tier.expert_resident_slots() <= held);

        // the slab of all is refused: a slab of one is taken, and nothing has to be evicted or fail
        let _one = faults::lock();
        let tier = e.expert_tier_mut().unwrap();
        tier.resize_expert_cache_bytes(0).unwrap();
        tier.resize_expert_cache_bytes(total).unwrap();
        faults::arm(Fault::ExpertNoMemory, 0, 1);
        let got = rows(&mut e);
        assert_eq!(faults::disarm(), 1, "no slab was asked for");
        assert_eq!(got, want);
    }
}
