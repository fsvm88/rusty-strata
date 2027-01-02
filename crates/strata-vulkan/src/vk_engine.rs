//! [`VkEngine`]: what every architecture's Vulkan engine does (ADR 0062). The server drives an engine through this
//! trait; what only some engines do is a capability trait, reached through an accessor that returns `None` by default.

use strata_engine::attention::KvUsage;
use strata_engine::expert_plan::ExpertStats;
use strata_engine::metrics::{EngineMetrics, HostCacheStats};
use strata_engine::slotfile::{Slot, SlotEncoder};
use strata_gguf::GgufSet;

use crate::pooled::TierPool;
use crate::qwen4::HostPreloadReport;
use crate::topk::Top;
use crate::{
    BailingVk, CHUNK, CpuPoolCounts, Deepseek2Vk, Deepseek4Vk, Deepseek41Vk, Gemma4Vk, GptOssVk,
    GraniteVk, Lfm2Vk, MixtralVk, NemotronVk, Qwen2Vk, Qwen3Vk, Qwen4Vk, Qwen35Vk, VkBonsai,
    VkError, Vulkan, WINDOW_MAX,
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

    /// Where the recurrent state is and how many bytes it takes; nothing for an engine that does not count it.
    fn recurrent_usage(&self) -> KvUsage {
        KvUsage::default()
    }

    /// Everything the engine measures; the counters an [`EngineMetrics`] field counts "since the last read" restart.
    fn take_metrics(&mut self) -> EngineMetrics {
        EngineMetrics {
            layers_on_device: Some(self.layer_count() as u64),
            kv: self.kv_usage(),
            recurrent: self.recurrent_usage(),
            // the shader-routed paths count nothing: absent then, not zero (S23-R010)
            expert: self
                .expert_tier()
                .map(|t| t.take_expert_stats())
                .filter(|s| s.hits + s.misses > 0),
            cpu_pool: self
                .expert_tier()
                .and_then(|t| t.cpu_miss_counts())
                .filter(|c| c.layers > 0),
            ..EngineMetrics::default()
        }
    }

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

    /// The two-tier expert cache.
    fn expert_tier(&self) -> Option<&dyn ExpertTier> {
        None
    }

    /// [`Self::expert_tier`] for the methods that change the engine.
    fn expert_tier_mut(&mut self) -> Option<&mut dyn ExpertTier> {
        None
    }

    /// The host side of the experts.
    fn host_tier(&self) -> Option<&dyn HostTier> {
        None
    }

    /// [`Self::host_tier`] for the methods that change the engine.
    fn host_tier_mut(&mut self) -> Option<&mut dyn HostTier> {
        None
    }

    /// A device-side rollback point.
    fn rollback_point(&self) -> Option<&dyn Rollback> {
        None
    }

    /// [`Self::rollback_point`] for the methods that change the engine.
    fn rollback_point_mut(&mut self) -> Option<&mut dyn Rollback> {
        None
    }

    /// A draft head inside the engine.
    fn draft_head(&self) -> Option<&dyn DraftHead> {
        None
    }

    /// [`Self::draft_head`] for the methods that change the engine.
    fn draft_head_mut(&mut self) -> Option<&mut dyn DraftHead> {
        None
    }

    /// The residual stream the MTP draft head reads.
    fn residual_stream(&self) -> Option<&dyn ResidualStream> {
        None
    }

    /// [`Self::residual_stream`] for the methods that change the engine.
    fn residual_stream_mut(&mut self) -> Option<&mut dyn ResidualStream> {
        None
    }

    /// Token selection on the device.
    fn device_top(&self) -> Option<&dyn DeviceTopK> {
        None
    }

    /// [`Self::device_top`] for the methods that change the engine.
    fn device_top_mut(&mut self) -> Option<&mut dyn DeviceTopK> {
        None
    }
}

/// Routed experts in a resizable pool on the device: its size, placement and routing counts.
pub trait ExpertTier {
    /// Routed experts of one layer.
    fn n_expert(&self) -> usize;
    /// Expert slots on the device.
    fn expert_slots(&self) -> usize;
    /// Slots that hold an expert.
    fn expert_resident_slots(&self) -> usize;
    /// Device and host residency of every routed expert, layer-major.
    fn expert_residency(&self) -> (Vec<bool>, Vec<bool>);
    /// Loads the highest-scoring non-resident experts into empty slots; returns how many.
    ///
    /// # Errors
    /// [`VkError`] from the device or the file.
    fn preload_hottest(&self, scores: &[u64], max_experts: usize) -> Result<usize, VkError>;
    /// Bytes the slot pool holds now.
    fn expert_cache_capacity_bytes(&self) -> u64;
    /// Bytes of every routed expert.
    fn expert_total_bytes(&self) -> u64;
    /// The card memory the pool holds now: less than its capacity while slots are still to be filled (S19-R187).
    fn expert_held_bytes(&self) -> u64;
    /// Resizes the slot pool; returns the bytes freed and added.
    ///
    /// # Errors
    /// [`VkError`] from the device.
    fn resize_expert_cache_bytes(&mut self, budget: u64) -> Result<(u64, u64), VkError>;
    /// Free and total bytes of the card, when the driver reports a budget.
    fn device_memory_bytes(&self) -> Option<(u64, u64)>;
    /// Free bytes of the card, when the driver reports a budget.
    fn device_free_bytes(&self) -> Option<u64>;
    /// Expert counters since the last call.
    fn take_expert_stats(&self) -> ExpertStats;
    /// Routing counts since the last call, layer-major.
    fn take_route_counts(&self) -> Vec<u64>;
    /// The routing counts without clearing them.
    fn route_counts_snapshot(&self) -> Vec<u64>;
    /// One adaptive placement pass; returns the swaps.
    ///
    /// # Errors
    /// [`VkError`] from the device or the file.
    fn adapt_from_counts(&mut self, counts: &[u64], max_swaps: usize) -> Result<usize, VkError>;
    /// What the host computed of the experts missing at decode, since the load (S19-R196); `None` when that mode is
    /// off.
    fn cpu_miss_counts(&self) -> Option<CpuPoolCounts> {
        None
    }
}

/// The host side of `qwen4exp`'s experts: the RAM cache and the CPU pool.
pub trait HostTier {
    /// Sets the CPU expert pool size (0: off).
    ///
    /// # Errors
    /// [`VkError`] when the host views cannot be loaded.
    fn set_cpu_experts(&mut self, k: usize) -> Result<(), VkError>;
    /// The CPU expert pool's counters.
    fn cpu_pool_counts(&self) -> CpuPoolCounts;
    /// Whether experts are also cached in host RAM.
    fn host_expert_cache_enabled(&self) -> bool;
    /// Fills the host cache up to `budget` bytes.
    ///
    /// # Errors
    /// [`VkError`] from the file or the device.
    fn preload_host_experts(&self, budget: u64) -> Result<HostPreloadReport, VkError>;
}

/// A rollback point kept on the device.
pub trait Rollback {
    /// Saves the current state as the rollback point.
    ///
    /// # Errors
    /// [`VkError`] from the device.
    fn mark(&self) -> Result<(), VkError>;
    /// Goes back to the rollback point.
    ///
    /// # Errors
    /// [`VkError`] without a point, or from the device.
    fn rollback(&mut self) -> Result<(), VkError>;
    /// Keeps the first `rows` rows of the last window without running them again; `false` when that is not possible.
    ///
    /// # Errors
    /// [`VkError`] from the device.
    fn rewind_rows(&mut self, _rows: usize) -> Result<bool, VkError> {
        Ok(false)
    }
}

/// A draft head that runs inside the engine.
pub trait DraftHead {
    /// The longest draft it proposes.
    fn mtp_len(&self) -> usize;
    /// Whether it can propose now.
    fn mtp_ready(&self) -> bool;
    /// Proposes tokens after `next`.
    ///
    /// # Errors
    /// [`VkError`] from the device.
    fn mtp_propose(&mut self, next: u32, max_draft: usize) -> Result<Vec<u32>, VkError>;
}

/// Steps that also return the residual stream.
pub trait ResidualStream {
    /// One token: the logit row and the residual.
    ///
    /// # Errors
    /// As [`VkEngine::step`].
    fn step_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), VkError>;
    /// Prompt tokens: the residuals.
    ///
    /// # Errors
    /// As [`VkEngine::step`].
    fn prefill_residual(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError>;
}

/// Token selection on the device (S05-R014).
pub trait DeviceTopK {
    /// One token; returns the best `k` candidates and leaves the logit row on the device.
    ///
    /// # Errors
    /// As [`VkEngine::step`].
    fn step_top(&mut self, token: u32, k: usize) -> Result<Top, VkError>;
    /// The logit row left on the device by [`Self::step_top`].
    ///
    /// # Errors
    /// [`VkError`] from the device.
    fn last_row(&self) -> Result<Vec<f32>, VkError>;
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

/// An engine whose routed experts sit in a resizable pool; [`ExpertTier`] follows from it.
trait PooledEngine {
    /// The device, the file and the pool; `None` for a model without experts.
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)>;
    /// [`ExpertTier::cpu_miss_counts`] of an engine that has the mode.
    fn missed_on_cpu(&self) -> Option<CpuPoolCounts> {
        None
    }
}

impl<T: PooledEngine> ExpertTier for T {
    fn n_expert(&self) -> usize {
        self.pooled().map_or(0, |(_, _, x)| x.n_expert())
    }
    fn expert_slots(&self) -> usize {
        self.pooled().map_or(0, |(_, _, x)| x.slots())
    }
    fn expert_resident_slots(&self) -> usize {
        self.pooled().map_or(0, |(_, _, x)| x.resident())
    }
    /// No host tier: nothing is resident there.
    fn expert_residency(&self) -> (Vec<bool>, Vec<bool>) {
        let device = self
            .pooled()
            .map_or_else(Vec::new, |(_, _, x)| x.residency());
        let host = vec![false; device.len()];
        (device, host)
    }
    /// Highest score first, file order among equals.
    fn preload_hottest(&self, scores: &[u64], max_experts: usize) -> Result<usize, VkError> {
        let Some((vk, set, x)) = self.pooled() else {
            return Ok(0);
        };
        let mut order: Vec<usize> = (0..x.residency().len()).collect();
        order.sort_by_key(|&f| u64::MAX - scores.get(f).copied().unwrap_or(0));
        x.fill(vk, set, &order, max_experts)
    }
    fn expert_cache_capacity_bytes(&self) -> u64 {
        self.pooled().map_or(0, |(_, _, x)| x.capacity_bytes())
    }
    fn expert_held_bytes(&self) -> u64 {
        self.pooled().map_or(0, |(_, _, x)| x.held_bytes())
    }
    fn expert_total_bytes(&self) -> u64 {
        self.pooled().map_or(0, |(_, _, x)| x.total_bytes())
    }
    /// `(freed, added)`: the bytes of the experts dropped, and the room a grow opened (not yet loaded).
    fn resize_expert_cache_bytes(&mut self, budget: u64) -> Result<(u64, u64), VkError> {
        let Some((vk, _, x)) = self.pooled() else {
            return Ok((0, 0));
        };
        x.resize(vk, budget)
    }
    fn device_memory_bytes(&self) -> Option<(u64, u64)> {
        self.pooled().and_then(|(vk, _, _)| vk.memory_budget_now())
    }
    fn device_free_bytes(&self) -> Option<u64> {
        self.pooled().and_then(|(vk, _, _)| vk.free_bytes_now())
    }
    fn cpu_miss_counts(&self) -> Option<CpuPoolCounts> {
        self.missed_on_cpu()
    }
    fn take_expert_stats(&self) -> ExpertStats {
        self.pooled()
            .map_or_else(ExpertStats::default, |(_, _, x)| x.take_stats())
    }
    fn take_route_counts(&self) -> Vec<u64> {
        self.pooled()
            .map_or_else(Vec::new, |(_, _, x)| x.take_route_counts())
    }
    fn route_counts_snapshot(&self) -> Vec<u64> {
        self.pooled()
            .map_or_else(Vec::new, |(_, _, x)| x.route_counts())
    }
    fn adapt_from_counts(&mut self, counts: &[u64], max_swaps: usize) -> Result<usize, VkError> {
        let Some((vk, set, x)) = self.pooled() else {
            return Ok(0);
        };
        x.adapt(vk, set, counts, max_swaps)
    }
}

impl PooledEngine for Qwen3Vk<'_> {
    fn missed_on_cpu(&self) -> Option<CpuPoolCounts> {
        self.core.cpu_miss_counts()
    }
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for Qwen2Vk<'_> {
    fn missed_on_cpu(&self) -> Option<CpuPoolCounts> {
        self.core.cpu_miss_counts()
    }
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for MixtralVk<'_> {
    fn missed_on_cpu(&self) -> Option<CpuPoolCounts> {
        self.core.cpu_miss_counts()
    }
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for Qwen35Vk<'_> {
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for NemotronVk<'_> {
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for Lfm2Vk<'_> {
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for GraniteVk<'_> {
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for Gemma4Vk<'_> {
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for BailingVk<'_> {
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for Deepseek2Vk<'_> {
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        let (vk, set, x) = self.pooled_parts()?;
        Some((vk, set, x))
    }
}

impl PooledEngine for GptOssVk<'_> {
    fn pooled(&self) -> Option<(&Vulkan, &GgufSet, &dyn TierPool)> {
        self.pooled_parts()
    }
}

/// The KV bytes of a [`chunked_engine!`] by the place of its cells: `device`, `host`, or `windowed` (the routed GQA
/// engines, whose cells are on the card unless a resident window splits them).
macro_rules! kv_usage_of {
    ($engine:ident, windowed) => {
        $engine.core.kv_usage()
    };
    ($engine:ident, $place:ident) => {{
        let mut usage = KvUsage {
            device: None,
            host: None,
        };
        usage.$place = Some($engine.kv_bytes() as u64);
        usage
    }};
}

/// An engine with chunked prefill and its KV cells in one place, `device` or `host`, or `windowed`.
macro_rules! chunked_engine {
    ($ty:ident, $encode:ident, $place:ident $(, $recurrent:ident)? $(; pooled $tier:ident)? $(; top $($top:tt)+)?) => {
        #[deny(unconditional_recursion)]
        impl VkEngine for $ty<'_> {
            forward_layered!($ty, $encode);
            fn prefill_piece(&self) -> usize {
                self.chunk_rows()
            }
            $(
                fn device_top(&self) -> Option<&dyn DeviceTopK> {
                    self.$($top)+.available().then_some(self as &dyn DeviceTopK)
                }
                fn device_top_mut(&mut self) -> Option<&mut dyn DeviceTopK> {
                    if self.$($top)+.available() {
                        Some(self)
                    } else {
                        None
                    }
                }
            )?
            $(
                fn expert_tier(&self) -> Option<&dyn ExpertTier> {
                    self.pooled().is_some().then_some(self as &dyn ExpertTier)
                }
                fn $tier(&mut self) -> Option<&mut dyn ExpertTier> {
                    if self.pooled().is_some() {
                        Some(self)
                    } else {
                        None
                    }
                }
            )?
            fn kv_usage(&self) -> KvUsage {
                kv_usage_of!(self, $place)
            }
            $(
                /// The recurrent state sits with the KV cells.
                fn $recurrent(&self) -> KvUsage {
                    let bytes = self.recurrent_bytes() as u64;
                    let mut usage = KvUsage::default();
                    usage.$place = (bytes > 0).then_some(bytes);
                    usage
                }
            )?
        }
        top_impl!($ty $(, $($top)+)?);
    };
}

/// [`DeviceTopK`] of an engine whose head ends in a [`crate::topk::TopOut`] at `self.$top`.
macro_rules! top_impl {
    ($ty:ident) => {};
    ($ty:ident, core.head.top) => {
        top_impl!(@ $ty, core.head.top, core.head.logits);
    };
    ($ty:ident, head.top) => {
        top_impl!(@ $ty, head.top, head.logits);
    };
    ($ty:ident, top) => {
        top_impl!(@ $ty, top, logits);
    };
    (@ $ty:ident, $($top:ident).+, $($logits:ident).+) => {
        #[deny(unconditional_recursion)]
        impl DeviceTopK for $ty<'_> {
            fn step_top(&mut self, token: u32, k: usize) -> Result<Top, VkError> {
                self.$($top).+.ask(k)?;
                let done = self.step(token);
                self.$($top).+.take(&self.vk, &self.$($logits).+, done)
            }
            fn last_row(&self) -> Result<Vec<f32>, VkError> {
                self.$($top).+.row(&self.vk, &self.$($logits).+)
            }
        }
    };
}

chunked_engine!(Qwen35Vk, encode_qwen35, device, recurrent_usage; pooled expert_tier_mut; top top);
chunked_engine!(Qwen3Vk, encode_qwen3, windowed; pooled expert_tier_mut; top core.head.top);
chunked_engine!(Qwen2Vk, encode_qwen2, windowed; pooled expert_tier_mut; top core.head.top);
chunked_engine!(MixtralVk, encode_mixtral, windowed; pooled expert_tier_mut; top core.head.top);
chunked_engine!(GptOssVk, encode_gptoss, device; pooled expert_tier_mut; top head.top);
chunked_engine!(Deepseek2Vk, encode_deepseek2, host; pooled expert_tier_mut);
chunked_engine!(Deepseek4Vk, encode_deepseek4, host);
chunked_engine!(Deepseek41Vk, encode_deepseek41, host);
chunked_engine!(Gemma4Vk, encode_gemma4, device; pooled expert_tier_mut; top head.top);
chunked_engine!(NemotronVk, encode_nemotron_h, device, recurrent_usage; pooled expert_tier_mut; top head.top);
chunked_engine!(Lfm2Vk, encode_lfm2, device, recurrent_usage; pooled expert_tier_mut; top head.top);
chunked_engine!(GraniteVk, encode_granitehybrid, device, recurrent_usage; pooled expert_tier_mut; top head.top);
chunked_engine!(BailingVk, encode_bailingmoe3, device, recurrent_usage; pooled expert_tier_mut);

#[deny(unconditional_recursion)]
impl VkEngine for Qwen4Vk<'_> {
    forward_layered!(Qwen4Vk, encode_qwen4);
    fn expert_tier(&self) -> Option<&dyn ExpertTier> {
        Some(self)
    }
    fn expert_tier_mut(&mut self) -> Option<&mut dyn ExpertTier> {
        Some(self)
    }
    fn host_tier(&self) -> Option<&dyn HostTier> {
        Some(self)
    }
    fn host_tier_mut(&mut self) -> Option<&mut dyn HostTier> {
        Some(self)
    }
    fn rollback_point(&self) -> Option<&dyn Rollback> {
        Some(self)
    }
    fn rollback_point_mut(&mut self) -> Option<&mut dyn Rollback> {
        Some(self)
    }
    fn residual_stream(&self) -> Option<&dyn ResidualStream> {
        Some(self)
    }
    fn residual_stream_mut(&mut self) -> Option<&mut dyn ResidualStream> {
        Some(self)
    }
    fn device_top(&self) -> Option<&dyn DeviceTopK> {
        Some(self)
    }
    fn device_top_mut(&mut self) -> Option<&mut dyn DeviceTopK> {
        Some(self)
    }
    fn prefill_piece(&self) -> usize {
        Qwen4Vk::prefill_piece(self)
    }
    /// Restores the ranked expert placement after a prompt.
    fn finish_prefill(&mut self) -> Result<usize, VkError> {
        self.restore_profile_placement()
    }
    fn take_metrics(&mut self) -> EngineMetrics {
        let host_cache = self.host_expert_cache_enabled().then(|| {
            let (hits, misses, resident_bytes, soft_bytes) = self.host_expert_cache_stats();
            let (staging_ns, staged_bytes, _) = self.take_host_copy();
            HostCacheStats {
                hits,
                misses,
                resident_bytes,
                soft_bytes,
                staging_ns,
                staged_bytes,
            }
        });
        EngineMetrics {
            layers_on_device: Some(self.n_layer() as u64),
            kv: self.kv_usage(),
            recurrent: self.recurrent_usage(),
            expert: Some(Qwen4Vk::take_expert_stats(self)),
            host_cache,
            cpu_pool: Some(Qwen4Vk::cpu_pool_counts(self)).filter(|c| c.layers > 0),
        }
    }
    fn recurrent_usage(&self) -> KvUsage {
        let bytes = self.recurrent_bytes() as u64;
        KvUsage {
            device: (bytes > 0).then_some(bytes),
            host: None,
        }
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
    fn rollback_point(&self) -> Option<&dyn Rollback> {
        Some(self)
    }
    fn rollback_point_mut(&mut self) -> Option<&mut dyn Rollback> {
        Some(self)
    }
    fn draft_head(&self) -> Option<&dyn DraftHead> {
        Some(self)
    }
    fn draft_head_mut(&mut self) -> Option<&mut dyn DraftHead> {
        Some(self)
    }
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
    fn recurrent_usage(&self) -> KvUsage {
        let bytes = self.recurrent_bytes();
        KvUsage {
            device: (bytes > 0).then_some(bytes),
            host: None,
        }
    }
    /// Encoded at once: the slot writer reads the device itself.
    fn slot_snapshot(&self, ids: &[u32], logits: &[f32]) -> Result<SlotEncoder, VkError> {
        let bytes = VkBonsai::slot_bytes(self, ids, logits)?;
        Ok(Box::new(move || bytes))
    }
}

#[deny(unconditional_recursion)]
impl ExpertTier for Qwen4Vk<'_> {
    fn n_expert(&self) -> usize {
        Qwen4Vk::n_expert(self)
    }
    fn expert_slots(&self) -> usize {
        Qwen4Vk::expert_slots(self)
    }
    fn expert_resident_slots(&self) -> usize {
        Qwen4Vk::expert_resident_slots(self)
    }
    fn expert_residency(&self) -> (Vec<bool>, Vec<bool>) {
        Qwen4Vk::expert_residency(self)
    }
    fn preload_hottest(&self, scores: &[u64], max_experts: usize) -> Result<usize, VkError> {
        Qwen4Vk::preload_hottest(self, scores, max_experts)
    }
    fn expert_cache_capacity_bytes(&self) -> u64 {
        Qwen4Vk::expert_cache_capacity_bytes(self)
    }
    // its segments are allocated whole, filled or not
    fn expert_held_bytes(&self) -> u64 {
        Qwen4Vk::expert_cache_capacity_bytes(self)
    }
    fn expert_total_bytes(&self) -> u64 {
        Qwen4Vk::expert_total_bytes(self)
    }
    fn resize_expert_cache_bytes(&mut self, budget: u64) -> Result<(u64, u64), VkError> {
        Qwen4Vk::resize_expert_cache_bytes(self, budget)
    }
    fn device_memory_bytes(&self) -> Option<(u64, u64)> {
        Qwen4Vk::device_memory_bytes(self)
    }
    fn device_free_bytes(&self) -> Option<u64> {
        Qwen4Vk::device_free_bytes(self)
    }
    fn take_expert_stats(&self) -> ExpertStats {
        Qwen4Vk::take_expert_stats(self)
    }
    fn take_route_counts(&self) -> Vec<u64> {
        Qwen4Vk::take_route_counts(self)
    }
    fn route_counts_snapshot(&self) -> Vec<u64> {
        Qwen4Vk::route_counts_snapshot(self)
    }
    fn adapt_from_counts(&mut self, counts: &[u64], max_swaps: usize) -> Result<usize, VkError> {
        Qwen4Vk::adapt_from_counts(self, counts, max_swaps)
    }
}

#[deny(unconditional_recursion)]
impl HostTier for Qwen4Vk<'_> {
    fn set_cpu_experts(&mut self, k: usize) -> Result<(), VkError> {
        Qwen4Vk::set_cpu_experts(self, k)
    }
    fn cpu_pool_counts(&self) -> CpuPoolCounts {
        Qwen4Vk::cpu_pool_counts(self)
    }
    fn host_expert_cache_enabled(&self) -> bool {
        Qwen4Vk::host_expert_cache_enabled(self)
    }
    fn preload_host_experts(&self, budget: u64) -> Result<HostPreloadReport, VkError> {
        Qwen4Vk::preload_host_experts(self, budget)
    }
}

#[deny(unconditional_recursion)]
impl Rollback for Qwen4Vk<'_> {
    fn mark(&self) -> Result<(), VkError> {
        Qwen4Vk::mark(self)
    }
    fn rollback(&mut self) -> Result<(), VkError> {
        Qwen4Vk::rollback(self).map(|_| ())
    }
}

#[deny(unconditional_recursion)]
impl Rollback for VkBonsai<'_> {
    fn mark(&self) -> Result<(), VkError> {
        VkBonsai::mark(self)
    }
    fn rollback(&mut self) -> Result<(), VkError> {
        VkBonsai::rollback(self).map(|_| ())
    }
    fn rewind_rows(&mut self, rows: usize) -> Result<bool, VkError> {
        VkBonsai::rewind_rows(self, rows)
    }
}

#[deny(unconditional_recursion)]
impl DraftHead for VkBonsai<'_> {
    fn mtp_len(&self) -> usize {
        VkBonsai::mtp_len(self)
    }
    fn mtp_ready(&self) -> bool {
        VkBonsai::mtp_ready(self)
    }
    fn mtp_propose(&mut self, next: u32, max_draft: usize) -> Result<Vec<u32>, VkError> {
        VkBonsai::mtp_propose(self, next, max_draft)
    }
}

#[deny(unconditional_recursion)]
impl ResidualStream for Qwen4Vk<'_> {
    fn step_residual(&mut self, token: u32) -> Result<(Vec<f32>, Vec<f32>), VkError> {
        Qwen4Vk::step_residual(self, token)
    }
    fn prefill_residual(&mut self, tokens: &[u32]) -> Result<Vec<f32>, VkError> {
        Qwen4Vk::prefill_residual(self, tokens)
    }
}

#[deny(unconditional_recursion)]
impl DeviceTopK for Qwen4Vk<'_> {
    fn step_top(&mut self, token: u32, k: usize) -> Result<Top, VkError> {
        Qwen4Vk::step_top(self, token, k)
    }
    fn last_row(&self) -> Result<Vec<f32>, VkError> {
        Qwen4Vk::last_row(self)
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

    #[test]
    fn by_default_the_metrics_are_the_layers_and_the_kv_bytes() {
        let m = Mock(Vec::new()).take_metrics();
        assert_eq!(m.layers_on_device, Some(1));
        assert_eq!((m.kv.device, m.kv.host), (None, None));
        assert!(m.expert.is_none() && m.host_cache.is_none() && m.cpu_pool.is_none());
    }

    #[test]
    fn by_default_an_engine_has_no_capability() {
        let mut e = Mock(Vec::new());
        assert!(e.expert_tier().is_none() && e.expert_tier_mut().is_none());
        assert!(e.rollback_point().is_none() && e.rollback_point_mut().is_none());
        assert!(e.draft_head().is_none() && e.draft_head_mut().is_none());
        assert!(e.residual_stream().is_none() && e.residual_stream_mut().is_none());
        assert!(e.device_top().is_none() && e.device_top_mut().is_none());
    }
}
