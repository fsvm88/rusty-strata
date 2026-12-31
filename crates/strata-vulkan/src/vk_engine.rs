//! [`VkEngine`]: what every architecture's Vulkan engine does (ADR 0062). The server drives an engine through this
//! trait; what only some engines do is not here.

use strata_engine::attention::KvUsage;
use strata_engine::slotfile::{Slot, SlotEncoder};

use crate::{
    BailingVk, CHUNK, Deepseek2Vk, Deepseek4Vk, Deepseek41Vk, Gemma4Vk, GptOssVk, GraniteVk,
    Lfm2Vk, MixtralVk, NemotronVk, Qwen2Vk, Qwen3Vk, Qwen4Vk, Qwen35Vk, VkBonsai, VkError,
    WINDOW_MAX,
};

/// One model on the Vulkan device with one live sequence. The engine keeps positions; the caller keeps the token
/// history. `Send` but not `Sync`: the server holds it behind a mutex.
pub trait VkEngine: Send {
    /// Feeds one token and returns the logit row after it.
    ///
    /// # Errors
    /// [`VkError`] from the device, for a token outside the vocabulary, or for a full context.
    fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError>;

    /// Feeds prompt tokens; the logits are not needed.
    ///
    /// # Errors
    /// As [`Self::step`].
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), VkError>;

    /// Feeds up to [`Self::window_piece`] tokens and returns one logit row per token, concatenated.
    ///
    /// # Errors
    /// As [`Self::step`].
    fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        let mut rows = Vec::with_capacity(tokens.len() * self.vocab());
        for &t in tokens {
            rows.extend(self.step(t)?);
        }
        Ok(rows)
    }

    /// The prompt tokens one [`Self::prefill`] call is meant to take.
    fn prefill_piece(&self) -> usize;

    /// The most tokens one [`Self::window`] call takes.
    fn window_piece(&self) -> usize {
        usize::MAX
    }

    /// Work after the last prefill piece of a prompt; returns how many experts it loaded.
    ///
    /// # Errors
    /// [`VkError`] from the device.
    fn finish_prefill(&mut self) -> Result<usize, VkError> {
        Ok(0)
    }

    /// Clears the sequence.
    ///
    /// # Errors
    /// [`VkError`] from the device.
    fn reset(&mut self) -> Result<(), VkError>;

    /// Rows of a logit row.
    fn vocab(&self) -> usize;

    /// Model layers.
    fn layer_count(&self) -> usize;

    /// Where the KV cells are and how many bytes they take.
    fn kv_usage(&self) -> KvUsage;

    /// Upper bound of the engine state inside a slot file, without ids and logits (0: not estimated).
    fn slot_estimate(&self) -> usize;

    /// The state read now and encoded when the returned closure runs.
    ///
    /// # Errors
    /// [`VkError`] from the device.
    fn slot_snapshot(&self, ids: &[u32], logits: &[f32]) -> Result<SlotEncoder, VkError>;

    /// The slot file of the current state.
    ///
    /// # Errors
    /// [`VkError`] from the device.
    fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError>;

    /// Installs a slot file; returns its token ids and stored logits.
    ///
    /// # Errors
    /// [`VkError`] for a foreign, damaged or oversized slot.
    fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError>;
}

/// The part of an implementation that forwards to the engine's inherent method of the same name. The calls name the
/// type, so a missing inherent method would recurse; `unconditional_recursion` is denied for that.
macro_rules! forward_shared {
    ($ty:ident) => {
        fn reset(&mut self) -> Result<(), VkError> {
            <$ty>::reset(self)
        }
        fn vocab(&self) -> usize {
            <$ty>::vocab(self)
        }
        fn slot_bytes(&self, ids: &[u32], logits: &[f32]) -> Result<Vec<u8>, VkError> {
            <$ty>::slot_bytes(self, ids, logits)
        }
        fn load_slot(&mut self, bytes: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
            <$ty>::load_slot(self, bytes)
        }
    };
}

/// [`forward_shared`] plus what `qwen4exp` and the chunked engines also share.
macro_rules! forward_layered {
    ($ty:ident, $encode:ident) => {
        forward_shared!($ty);
        fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
            <$ty>::step(self, token)
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<(), VkError> {
            <$ty>::prefill(self, tokens).map(|_| ())
        }
        fn layer_count(&self) -> usize {
            self.n_layer()
        }
        fn slot_estimate(&self) -> usize {
            self.slot_bytes_estimate()
        }
        fn slot_snapshot(&self, ids: &[u32], logits: &[f32]) -> Result<SlotEncoder, VkError> {
            let id = self.model_id();
            let state = self.state()?;
            let ids = ids.to_vec();
            let logits = logits.to_vec();
            Ok(Box::new(move || Slot::$encode(&id, &ids, &state, &logits)))
        }
    };
}

/// An engine with chunked prefill and its KV cells in one place, `device` or `host`.
macro_rules! chunked_engine {
    ($ty:ident, $encode:ident, $place:ident) => {
        #[deny(unconditional_recursion)]
        impl VkEngine for $ty<'_> {
            forward_layered!($ty, $encode);
            fn prefill_piece(&self) -> usize {
                self.chunk_rows()
            }
            fn kv_usage(&self) -> KvUsage {
                let mut usage = KvUsage {
                    device: None,
                    host: None,
                };
                usage.$place = Some(self.kv_bytes() as u64);
                usage
            }
        }
    };
}

chunked_engine!(Qwen35Vk, encode_qwen35, device);
chunked_engine!(Qwen3Vk, encode_qwen3, device);
chunked_engine!(Qwen2Vk, encode_qwen2, device);
chunked_engine!(MixtralVk, encode_mixtral, device);
chunked_engine!(GptOssVk, encode_gptoss, device);
chunked_engine!(Deepseek2Vk, encode_deepseek2, host);
chunked_engine!(Deepseek4Vk, encode_deepseek4, host);
chunked_engine!(Deepseek41Vk, encode_deepseek41, host);
chunked_engine!(Gemma4Vk, encode_gemma4, device);
chunked_engine!(NemotronVk, encode_nemotron_h, device);
chunked_engine!(Lfm2Vk, encode_lfm2, device);
chunked_engine!(GraniteVk, encode_granitehybrid, device);
chunked_engine!(BailingVk, encode_bailingmoe3, host);

#[deny(unconditional_recursion)]
impl VkEngine for Qwen4Vk<'_> {
    forward_layered!(Qwen4Vk, encode_qwen4);
    fn prefill_piece(&self) -> usize {
        Qwen4Vk::prefill_piece(self)
    }
    /// Restores the ranked expert placement after a prompt.
    fn finish_prefill(&mut self) -> Result<usize, VkError> {
        self.restore_profile_placement()
    }
    fn kv_usage(&self) -> KvUsage {
        KvUsage {
            device: Some(self.kv_bytes() as u64),
            host: None,
        }
    }
}

#[deny(unconditional_recursion)]
impl VkEngine for VkBonsai<'_> {
    forward_shared!(VkBonsai);
    fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        self.forward(token)
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<(), VkError> {
        VkBonsai::prefill(self, tokens).map(|_| ())
    }
    fn window(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        VkBonsai::window(self, tokens)
    }
    fn prefill_piece(&self) -> usize {
        CHUNK
    }
    fn window_piece(&self) -> usize {
        WINDOW_MAX
    }
    fn layer_count(&self) -> usize {
        VkBonsai::layer_count(self)
    }
    fn kv_usage(&self) -> KvUsage {
        KvUsage {
            device: Some(self.kv_bytes()),
            host: Some(0),
        }
    }
    fn slot_estimate(&self) -> usize {
        0
    }
    /// Encoded at once: the slot writer reads the device itself.
    fn slot_snapshot(&self, ids: &[u32], logits: &[f32]) -> Result<SlotEncoder, VkError> {
        let bytes = VkBonsai::slot_bytes(self, ids, logits)?;
        Ok(Box::new(move || bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the methods without a default.
    struct Mock(Vec<u32>);

    impl VkEngine for Mock {
        fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
            if token > 9 {
                return Err(VkError::new("token out of vocabulary".into()));
            }
            self.0.push(token);
            Ok(vec![token as f32, self.0.len() as f32])
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<(), VkError> {
            self.0.extend_from_slice(tokens);
            Ok(())
        }
        fn prefill_piece(&self) -> usize {
            4
        }
        fn reset(&mut self) -> Result<(), VkError> {
            self.0.clear();
            Ok(())
        }
        fn vocab(&self) -> usize {
            2
        }
        fn layer_count(&self) -> usize {
            1
        }
        fn kv_usage(&self) -> KvUsage {
            KvUsage {
                device: None,
                host: None,
            }
        }
        fn slot_estimate(&self) -> usize {
            0
        }
        fn slot_snapshot(&self, _: &[u32], _: &[f32]) -> Result<SlotEncoder, VkError> {
            Ok(Box::new(Vec::new))
        }
        fn slot_bytes(&self, _: &[u32], _: &[f32]) -> Result<Vec<u8>, VkError> {
            Ok(Vec::new())
        }
        fn load_slot(&mut self, _: &[u8]) -> Result<(Vec<u32>, Vec<f32>), VkError> {
            Ok((Vec::new(), Vec::new()))
        }
    }

    #[test]
    fn the_default_window_is_one_step_per_token() {
        let mut e: Box<dyn VkEngine> = Box::new(Mock(Vec::new()));
        assert_eq!(e.window(&[3, 5]).unwrap(), [3.0, 1.0, 5.0, 2.0]);
        assert!(
            e.window(&[1, 10]).is_err(),
            "a failing step fails the window"
        );
    }

    #[test]
    fn by_default_a_window_is_unlimited_and_a_prompt_needs_no_finish() {
        let mut e = Mock(Vec::new());
        assert_eq!(e.window_piece(), usize::MAX);
        assert_eq!(e.finish_prefill().unwrap(), 0);
    }
}
