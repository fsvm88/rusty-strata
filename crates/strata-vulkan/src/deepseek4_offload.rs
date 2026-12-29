//! `deepseek4` / `deepseek41` on Vulkan (queue items 17 and 18): a first device path where the stateful graph
//! (hyper-connections, compressors, indexer, sinks, routing and sampling) stays the CPU engine's own exact code and
//! its F32 matrix products are offloaded to Vulkan through the existing [`strata_engine::offload::MatvecOffload`]
//! hook. Only F32 matrices are offloaded here; a matrix over the device budget silently runs on the CPU, keeping the
//! synthetic fixture path useful on any card while the memory question for the 155/233 GB real packs stays open.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek41::Deepseek41;
use strata_engine::model::{LayerState, SeqState};
use strata_engine::offload::{self, MatvecOffload, Registration};
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};

use crate::qwen35::{bytes_f32, f32s, pc};
use crate::{Bind, Buffer, Pipeline, VkError, Vulkan, shader};

const DEFAULT_BUDGET: u64 = 512 << 20;

struct F32Held {
    start: usize,
    len: usize,
    rows: usize,
    cols: usize,
    weights: Buffer,
}

struct F32Device {
    pipeline: Pipeline,
    held: Vec<F32Held>,
    bytes: u64,
    budget: u64,
    /// Declared last: buffers above are freed before the device.
    vk: Vulkan,
}

/// A lazily populated Vulkan holder for F32 CPU matrices: the first `matvec` of a matrix uploads its bytes once and
/// later calls run `matvec_f32_t`; matrices that do not fit `budget` return `false` and stay on the CPU.
struct VkF32Offload {
    device: Mutex<F32Device>,
    calls: AtomicU64,
}

impl VkF32Offload {
    fn new(budget: u64) -> Result<Self, VkError> {
        let vk = Vulkan::new()?;
        let spv = shader("matvec_f32_t")
            .ok_or_else(|| VkError::new("built without shaders (no glslc)".into()))?;
        let pipeline = vk.pipeline(spv, 3, 12, None)?;
        Ok(Self {
            device: Mutex::new(F32Device {
                pipeline,
                held: Vec::new(),
                bytes: 0,
                budget,
                vk,
            }),
            calls: AtomicU64::new(0),
        })
    }

    fn device_calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl F32Device {
    fn run(&self, h: &F32Held, x: &[f32], out: &mut [f32]) -> Result<(), VkError> {
        let xb = self.vk.buffer((4 * h.cols) as u64)?;
        let yb = self.vk.buffer((4 * h.rows) as u64)?;
        let r = (|| -> Result<Vec<f32>, VkError> {
            self.vk.upload(&xb, &f32s(x))?;
            let mut rec = self.vk.record()?;
            let rr = (|| -> Result<(), VkError> {
                self.vk.dispatch(
                    &mut rec,
                    &self.pipeline,
                    &[Bind::all(&h.weights), Bind::all(&xb), Bind::all(&yb)],
                    &pc(&[h.rows as u32, h.cols as u32, 1]),
                    [h.rows as u32, 1, 1],
                )?;
                self.vk.barrier(&mut rec);
                Ok(())
            })();
            let sub = rr
                .and_then(|()| self.vk.finish(&rec))
                .and_then(|()| self.vk.submit(&rec));
            self.vk.free_recorder(rec);
            sub?;
            self.vk
                .download(&yb, (4 * h.rows) as u64)
                .map(|raw| bytes_f32(&raw))
        })();
        self.vk.free_buffer(xb);
        self.vk.free_buffer(yb);
        let vals = r?;
        out.copy_from_slice(&vals);
        Ok(())
    }
}

impl MatvecOffload for VkF32Offload {
    fn matvec(
        &self,
        data: &[u8],
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        if ty != GgmlType::F32
            || x.len() != cols
            || out.len() != rows
            || data.len() != rows.saturating_mul(cols).saturating_mul(4)
        {
            return false;
        }
        let mut guard = self.device.lock().unwrap_or_else(PoisonError::into_inner);
        let ptr = data.as_ptr() as usize;
        let at = guard.held.iter().position(|h| {
            h.start == ptr && h.len == data.len() && h.rows == rows && h.cols == cols
        });
        let at = match at {
            Some(i) => i,
            None => {
                if guard.bytes.saturating_add(data.len() as u64) > guard.budget {
                    return false;
                }
                let weights = match guard.vk.buffer(data.len() as u64) {
                    Ok(b) => b,
                    Err(_) => return false,
                };
                if guard.vk.upload(&weights, data).is_err() {
                    guard.vk.free_buffer(weights);
                    return false;
                }
                guard.bytes += data.len() as u64;
                guard.held.push(F32Held {
                    start: ptr,
                    len: data.len(),
                    rows,
                    cols,
                    weights,
                });
                guard.held.len() - 1
            }
        };
        let d = &*guard;
        let h = &d.held[at];
        let ok = d.run(h, x, out).is_ok();
        if ok {
            self.calls.fetch_add(1, Ordering::Relaxed);
        }
        ok
    }
}

/// `deepseek4` CPU engine with its F32 matrix products offloaded to Vulkan (`queue item 17`).
pub struct Deepseek4Vk<'a> {
    _reg: Registration,
    offload: Arc<VkF32Offload>,
    model: Deepseek4<'a>,
    state: SeqState,
    id: String,
    max_ctx: usize,
}

impl<'a> Deepseek4Vk<'a> {
    /// Loads a `deepseek4` file and registers the Vulkan F32 matrix offload.
    ///
    /// # Errors
    /// [`VkError`] for a model/device load failure.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        if max_ctx == 0 {
            return Err(VkError::new("context must be at least one cell".into()));
        }
        let model = Deepseek4::load(set).map_err(|e| VkError::new(format!("model: {e}")))?;
        let offload = Arc::new(VkF32Offload::new(DEFAULT_BUDGET)?);
        let reg = offload::register(offload.clone());
        let state = model.new_state();
        Ok(Self {
            _reg: reg,
            offload,
            model,
            state,
            id: set.model_id().to_string(),
            max_ctx,
        })
    }

    /// Tokens already run in the current sequence.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.state.pos as usize
    }

    /// Model fingerprint stored in slot files.
    #[must_use]
    pub fn model_id(&self) -> String {
        self.id.clone()
    }

    /// Vocabulary rows.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.model.hp.n_vocab
    }

    /// Transformer layers.
    #[must_use]
    pub fn n_layer(&self) -> usize {
        self.model.hp.n_layer
    }

    /// Routed experts per layer.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Prompt chunk rows (the first path decodes token by token with the offload active).
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        1
    }

    /// Device products run through the offload (test/diagnostic counter).
    #[must_use]
    pub fn device_calls(&self) -> u64 {
        self.offload.device_calls()
    }

    /// KV bytes held by the host state at the current position.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        self.state
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Dsv4(x) => x.bytes(),
                _ => 0,
            })
            .sum()
    }

    /// Slot size lower bound at the current position.
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        1024 + 4 * self.state.pos as usize + 2 * self.kv_bytes()
    }

    /// Starts a new sequence.
    ///
    /// # Errors
    /// None today.
    pub fn reset(&mut self) -> Result<(), VkError> {
        self.state = self.model.new_state();
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        if tokens.is_empty() {
            return Err(VkError::new("no tokens".into()));
        }
        let n_vocab = self.model.hp.n_vocab;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
            return Err(VkError::new(format!(
                "token {t} outside the vocabulary of {n_vocab}"
            )));
        }
        let pos = self.state.pos as usize;
        if pos + tokens.len() > self.max_ctx {
            return Err(VkError::new(format!(
                "{pos} + {} tokens leave the context of {} cells",
                tokens.len(),
                self.max_ctx
            )));
        }
        Ok(())
    }

    /// Feeds one token and returns its logits.
    ///
    /// # Errors
    /// [`VkError`] for a bad token, a full context, or a model failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        self.model
            .forward(&mut self.state, token)
            .map_err(|e| VkError::new(format!("model: {e}")))
    }

    /// Feeds a prompt sequentially and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, a bad token, a full context, or a model failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let mut last = Vec::new();
        for &token in tokens {
            last = self
                .model
                .forward(&mut self.state, token)
                .map_err(|e| VkError::new(format!("model: {e}")))?;
        }
        Ok(last)
    }

    /// The sequence state (CPU exact state).
    ///
    /// # Errors
    /// None today.
    pub fn state(&self) -> Result<SeqState, VkError> {
        Ok(self.state.clone())
    }

    /// Replaces the sequence state.
    ///
    /// # Errors
    /// [`VkError`] when the position or layer shapes do not fit.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        if st.pos as usize > self.max_ctx {
            return Err(VkError::new(format!(
                "the state holds {} positions, the cache {}",
                st.pos, self.max_ctx
            )));
        }
        if st.layers.len() != self.model.hp.n_layer
            || !st.layers.iter().all(|l| matches!(l, LayerState::Dsv4(_)))
        {
            return Err(VkError::new(
                "state layers do not match the deepseek4 model".into(),
            ));
        }
        self.state = st.clone();
        Ok(())
    }

    /// The session as a CPU `deepseek4` slot file.
    ///
    /// # Errors
    /// None today.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        Ok(Slot::encode_deepseek4(&self.id, ids, &self.state, logits))
    }

    /// Installs a slot file; returns its ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign, damaged or oversized slot.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| VkError::new(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_deepseek4(&self.model)
            .map_err(|e| VkError::new(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

/// `deepseek41` CPU engine with its F32 matrix products offloaded to Vulkan (`queue item 18`).
pub struct Deepseek41Vk<'a> {
    _reg: Registration,
    offload: Arc<VkF32Offload>,
    model: Deepseek41<'a>,
    state: SeqState,
    id: String,
    max_ctx: usize,
}

impl<'a> Deepseek41Vk<'a> {
    /// Loads a `deepseek41` file and registers the Vulkan F32 matrix offload.
    ///
    /// # Errors
    /// [`VkError`] for a model/device load failure.
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        if max_ctx == 0 {
            return Err(VkError::new("context must be at least one cell".into()));
        }
        let model = Deepseek41::load(set).map_err(|e| VkError::new(format!("model: {e}")))?;
        let offload = Arc::new(VkF32Offload::new(DEFAULT_BUDGET)?);
        let reg = offload::register(offload.clone());
        let state = model.new_state();
        Ok(Self {
            _reg: reg,
            offload,
            model,
            state,
            id: set.model_id().to_string(),
            max_ctx,
        })
    }

    /// Tokens already run in the current sequence.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.state.pos as usize
    }

    /// Model fingerprint stored in slot files.
    #[must_use]
    pub fn model_id(&self) -> String {
        self.id.clone()
    }

    /// Vocabulary rows.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.model.hp.n_vocab
    }

    /// Transformer layers.
    #[must_use]
    pub fn n_layer(&self) -> usize {
        self.model.hp.n_layer
    }

    /// Routed experts per layer.
    #[must_use]
    pub fn n_expert(&self) -> usize {
        self.model.hp.n_expert
    }

    /// Prompt chunk rows.
    #[must_use]
    pub fn chunk_rows(&self) -> usize {
        1
    }

    /// Device products run through the offload (test/diagnostic counter).
    #[must_use]
    pub fn device_calls(&self) -> u64 {
        self.offload.device_calls()
    }

    /// KV bytes held by the host state at the current position.
    #[must_use]
    pub fn kv_bytes(&self) -> usize {
        self.state
            .layers
            .iter()
            .map(|l| match l {
                LayerState::Dsv41(x) => x.bytes(),
                _ => 0,
            })
            .sum()
    }

    /// Slot size lower bound at the current position.
    #[must_use]
    pub fn slot_bytes_estimate(&self) -> usize {
        1024 + 4 * self.state.pos as usize + 2 * self.kv_bytes()
    }

    /// Starts a new sequence.
    ///
    /// # Errors
    /// None today.
    pub fn reset(&mut self) -> Result<(), VkError> {
        self.state = self.model.new_state();
        Ok(())
    }

    fn validate_tokens(&self, tokens: &[u32]) -> Result<(), VkError> {
        if tokens.is_empty() {
            return Err(VkError::new("no tokens".into()));
        }
        let n_vocab = self.model.hp.n_vocab;
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
            return Err(VkError::new(format!(
                "token {t} outside the vocabulary of {n_vocab}"
            )));
        }
        let pos = self.state.pos as usize;
        if pos + tokens.len() > self.max_ctx {
            return Err(VkError::new(format!(
                "{pos} + {} tokens leave the context of {} cells",
                tokens.len(),
                self.max_ctx
            )));
        }
        Ok(())
    }

    /// Feeds one token and returns its logits.
    ///
    /// # Errors
    /// [`VkError`] for a bad token, a full context, or a model failure.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(&[token])?;
        self.model
            .forward(&mut self.state, token)
            .map_err(|e| VkError::new(format!("model: {e}")))
    }

    /// Feeds a prompt sequentially and returns the logits after its last token.
    ///
    /// # Errors
    /// [`VkError`] for an empty list, a bad token, a full context, or a model failure.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        self.validate_tokens(tokens)?;
        let mut last = Vec::new();
        for &token in tokens {
            last = self
                .model
                .forward(&mut self.state, token)
                .map_err(|e| VkError::new(format!("model: {e}")))?;
        }
        Ok(last)
    }

    /// The sequence state (CPU exact state).
    ///
    /// # Errors
    /// None today.
    pub fn state(&self) -> Result<SeqState, VkError> {
        Ok(self.state.clone())
    }

    /// Replaces the sequence state.
    ///
    /// # Errors
    /// [`VkError`] when the position or layer shapes do not fit.
    pub fn install_state(&mut self, st: &SeqState) -> Result<(), VkError> {
        if st.pos as usize > self.max_ctx {
            return Err(VkError::new(format!(
                "the state holds {} positions, the cache {}",
                st.pos, self.max_ctx
            )));
        }
        if st.layers.len() != self.model.hp.n_layer
            || !st.layers.iter().all(|l| matches!(l, LayerState::Dsv41(_)))
        {
            return Err(VkError::new(
                "state layers do not match the deepseek41 model".into(),
            ));
        }
        self.state = st.clone();
        Ok(())
    }

    /// The session as a CPU `deepseek41` slot file.
    ///
    /// # Errors
    /// None today.
    pub fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
        Ok(Slot::encode_deepseek41(&self.id, ids, &self.state, logits))
    }

    /// Installs a slot file; returns its ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign, damaged or oversized slot.
    pub fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
        let slot = Slot::decode(bytes, &self.id).map_err(|e| VkError::new(e.to_string()))?;
        let (ids, logits) = (slot.ids.clone(), slot.logits.clone());
        let st = slot
            .into_deepseek41(&self.model)
            .map_err(|e| VkError::new(e.to_string()))?;
        self.install_state(&st)?;
        Ok((ids, logits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_testkit as testkit;

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn worst(a: &[f32], b: &[f32]) -> f64 {
        let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        a.iter().zip(b).fold(0f64, |m, (x, y)| {
            m.max(f64::from(*x - *y).abs() / f64::from(scale))
        })
    }

    #[test]
    fn synthetic_deepseek4_offload_matches_cpu() {
        let bytes = testkit::tiny_deepseek4_opts(2, &testkit::Deepseek4Opts::default());
        let set = GgufSet::from_bytes(bytes).unwrap();
        let cpu = Deepseek4::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42, 5];
        let mut st = cpu.new_state();
        let want = cpu.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = Deepseek4Vk::open(&set, 64).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "deepseek4 offload prefill error {err:e}");
        assert!(
            dev.device_calls() > 0,
            "the Vulkan offload was never called"
        );
        let slot = dev.slot_bytes(&tokens, &got).unwrap();
        let mut b = Deepseek4Vk::open(&set, 64).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        let next_want = cpu.forward(&mut st, 11).unwrap();
        let next_got = dev.step(11).unwrap();
        assert_eq!(argmax(&next_got), argmax(&next_want));
        assert!(worst(&next_got, &next_want) < 2e-4);
        let next = b.step(11).unwrap();
        assert_eq!(argmax(&next), argmax(&next_want));
        assert!(worst(&next, &next_want) < 2e-4);
        eprintln!(
            "deepseek4 offload prefill worst rel {err:e}, calls {}",
            dev.device_calls()
        );
    }

    #[test]
    fn synthetic_deepseek41_offload_matches_cpu() {
        let bytes = testkit::tiny_deepseek41_opts(7, &testkit::Deepseek41Opts::default());
        let set = GgufSet::from_bytes(bytes).unwrap();
        let cpu = Deepseek41::load(&set).unwrap();
        let tokens = [7u32, 19, 3, 42, 5];
        let mut st = cpu.new_state();
        let want = cpu.forward_batch(&mut st, &tokens).unwrap();
        let mut dev = Deepseek41Vk::open(&set, 64).unwrap();
        let got = dev.prefill(&tokens).unwrap();
        assert_eq!(argmax(&got), argmax(&want));
        let err = worst(&got, &want);
        assert!(err < 2e-4, "deepseek41 offload prefill error {err:e}");
        assert!(
            dev.device_calls() > 0,
            "the Vulkan offload was never called"
        );
        let slot = dev.slot_bytes(&tokens, &got).unwrap();
        let mut b = Deepseek41Vk::open(&set, 64).unwrap();
        let (ids, logits) = b.load_slot(&slot).unwrap();
        assert_eq!(ids, tokens);
        assert_eq!(logits, got);
        let next_want = cpu.forward(&mut st, 11).unwrap();
        let next_got = dev.step(11).unwrap();
        assert_eq!(argmax(&next_got), argmax(&next_want));
        assert!(worst(&next_got, &next_want) < 2e-4);
        let next = b.step(11).unwrap();
        assert_eq!(argmax(&next), argmax(&next_want));
        assert!(worst(&next, &next_want) < 2e-4);
        eprintln!(
            "deepseek41 offload prefill worst rel {err:e}, calls {}",
            dev.device_calls()
        );
    }
}
