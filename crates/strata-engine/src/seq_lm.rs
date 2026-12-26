//! One interface for the reference models whose per-sequence state is the shared [`SeqState`].
//!
//! Eight families (`qwen35moe`, `qwen3moe`, `qwen2moe`, `mixtral`, `gpt-oss`, `deepseek2`, `deepseek4`, `deepseek41`)
//! keep their sequence state in [`SeqState`] and roll back to a [`Checkpoint`]. The server reaches them through
//! [`SeqLm`] (a `dyn` object) instead of a match per family. `qwen4exp` is not one of them: its state type and its
//! residual-returning batch methods differ, so it stays outside this trait.
//!
//! Every method forwards to the model's inherent method of the same name. The forwarding uses the inherent path
//! (`Type::method(self, ...)`), which takes priority over the trait method, so no call recurses into the trait.

use crate::attention::KvFormat;
use crate::bailingmoe3::BailingMoe3;
use crate::deepseek2::Deepseek2;
use crate::deepseek4::Deepseek4;
use crate::deepseek41::Deepseek41;
use crate::gemma4::Gemma4;
use crate::gptoss::GptOss;
use crate::granitehybrid::GraniteHybrid;
use crate::lfm2::Lfm2Moe;
use crate::mixtral::Mixtral;
use crate::model::{Checkpoint, ModelError, Qwen35Moe, SeqState};
use crate::nemochonk::{NemoChonk, Window};
use crate::nemotron_h::NemotronH;
use crate::qwen2moe::Qwen2Moe;
use crate::qwen3moe::Qwen3Moe;
use crate::rope::RopeScaling;
use crate::slotfile::{Slot, SlotError};

/// A reference model whose per-sequence state is a [`SeqState`].
///
/// The slot methods pair each model with the [`Slot`] encoder and decoder of its own architecture.
pub trait SeqLm: Send + Sync {
    /// The rope scaling the model file carries, before any flags or config override (spec S20).
    fn rope_scaling(&self) -> RopeScaling;

    /// Installs the run's resolved rope scaling, before any token is fed (spec S20).
    ///
    /// # Errors
    /// As the model's own `set_rope_scaling`.
    fn set_rope_scaling(&mut self, scaling: RopeScaling) -> Result<(), ModelError>;

    /// A fresh sequence state for this model with the given KV format.
    fn new_state_with(&self, kv: KvFormat) -> SeqState;

    /// Feeds `tokens` and returns the logits after the last one.
    ///
    /// # Errors
    /// As the model's own `forward_batch`.
    fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError>;

    /// As [`Self::forward_batch`], returning the logits after every token, row after row.
    ///
    /// # Errors
    /// As [`Self::forward_batch`].
    fn forward_batch_all(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError>;

    /// As [`Self::forward_batch_all`] for a window of draft tokens, with the record [`Self::rewind`] needs when the model can rewind
    /// (`nemochonk`, S26-R010). The default has none.
    ///
    /// # Errors
    /// As [`Self::forward_batch`].
    fn forward_window(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Option<Window>), ModelError> {
        Ok((self.forward_batch_all(st, tokens)?, None))
    }

    /// Puts `st`, just fed the window of `record` on top of `ck`, at the state after the window's first `kept` tokens. `false`:
    /// not possible, `st` is untouched and the caller restores `ck` and feeds those tokens again.
    fn rewind(&self, st: &mut SeqState, ck: &Checkpoint, record: &Window, kept: usize) -> bool {
        let _ = (st, ck, record, kept);
        false
    }

    /// Encodes the sequence `st` (token ids `ids`, last logits `logits`) as a session slot for `model_id`.
    fn slot_encode(&self, model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8>;

    /// As [`Self::forward_batch`] / [`Self::forward_batch_all`] (`all_rows`), also returning the stacked hidden-state taps of `layers` for every
    /// token (spec S25-R002, the DSpark drafter's input). Only `deepseek4` has taps; the default is an error.
    ///
    /// # Errors
    /// [`ModelError::Unsupported`] for a model without taps; otherwise as the model's own `forward_batch_taps`.
    fn forward_batch_taps(
        &self,
        st: &mut SeqState,
        tokens: &[u32],
        layers: &[usize],
        all_rows: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let _ = (st, tokens, layers, all_rows);
        Err(ModelError::Unsupported(
            "this model has no hidden-state taps".into(),
        ))
    }

    /// Turns a decoded session slot into a sequence state of this model.
    ///
    /// # Errors
    /// The slot does not fit this model (the architecture or the shape differs).
    fn slot_decode(&self, slot: Slot) -> Result<SeqState, SlotError>;
}

/// Implements [`SeqLm`] for a model type, forwarding each method to the type's own inherent method of the same name.
macro_rules! seq_lm {
    ($($model:ident => $encode:ident, $decode:ident $({ $($extra:item)* })?;)+) => {
        $(
            impl SeqLm for $model<'_> {
                fn rope_scaling(&self) -> RopeScaling {
                    $model::rope_scaling(self)
                }

                fn set_rope_scaling(&mut self, scaling: RopeScaling) -> Result<(), ModelError> {
                    $model::set_rope_scaling(self, scaling)
                }

                fn new_state_with(&self, kv: KvFormat) -> SeqState {
                    $model::new_state_with(self, kv)
                }

                fn forward_batch(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
                    $model::forward_batch(self, st, tokens)
                }

                fn forward_batch_all(&self, st: &mut SeqState, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
                    $model::forward_batch_all(self, st, tokens)
                }

                fn slot_encode(&self, model_id: &str, ids: &[u32], st: &SeqState, logits: &[f32]) -> Vec<u8> {
                    Slot::$encode(model_id, ids, st, logits)
                }

                fn slot_decode(&self, slot: Slot) -> Result<SeqState, SlotError> {
                    slot.$decode(self)
                }

                $($($extra)*)?
            }
        )+
    };
}

seq_lm! {
    Qwen35Moe => encode_qwen35, into_qwen35;
    Qwen3Moe => encode_qwen3, into_qwen3;
    Qwen2Moe => encode_qwen2, into_qwen2;
    BailingMoe3 => encode_bailingmoe3, into_bailingmoe3;
    GraniteHybrid => encode_granitehybrid, into_granitehybrid;
    NemotronH => encode_nemotron_h, into_nemotron_h;
    NemoChonk => encode_nemochonk, into_nemochonk {
        fn forward_window(
            &self,
            st: &mut SeqState,
            tokens: &[u32],
        ) -> Result<(Vec<f32>, Option<Window>), ModelError> {
            NemoChonk::forward_window(self, st, tokens)
        }

        fn rewind(&self, st: &mut SeqState, ck: &Checkpoint, record: &Window, kept: usize) -> bool {
            NemoChonk::rewind(self, st, ck, record, kept)
        }
    };
    Lfm2Moe => encode_lfm2, into_lfm2;
    Gemma4 => encode_gemma4, into_gemma4;
    Mixtral => encode_mixtral, into_mixtral;
    GptOss => encode_gptoss, into_gptoss;
    Deepseek2 => encode_deepseek2, into_deepseek2;
    Deepseek4 => encode_deepseek4, into_deepseek4 {
        fn forward_batch_taps(
            &self,
            st: &mut SeqState,
            tokens: &[u32],
            layers: &[usize],
            all_rows: bool,
        ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
            Deepseek4::forward_batch_taps(self, st, tokens, layers, all_rows)
        }
    };
    Deepseek41 => encode_deepseek41, into_deepseek41;
}
