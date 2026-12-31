//! What a device engine can report about itself (ADR 0062). Every engine fills [`EngineMetrics`]; a figure an engine
//! does not measure stays `None` and is not rendered (spec S23-R010: never a fake zero). `/metrics` renders it (spec
//! S23-R018).

use crate::attention::KvUsage;
use crate::expert_plan::ExpertStats;

/// The metrics of one engine, as read at the end of a request.
#[derive(Debug, Clone, Copy, Default)]
pub struct EngineMetrics {
    /// Layers on the device; a level.
    pub layers_on_device: Option<u64>,
    /// Attention KV bytes held now, by place; a level.
    pub kv: KvUsage,
    /// Recurrent state held now (state-space, convolution and linear layers), by place; a level. `None` in both places
    /// for a model without it and for an engine that does not count it.
    pub recurrent: KvUsage,
    /// Routed-expert counters since the last read.
    pub expert: Option<ExpertStats>,
    /// The host RAM expert cache.
    pub host_cache: Option<HostCacheStats>,
    /// The CPU expert pool.
    pub cpu_pool: Option<CpuPoolCounts>,
}

/// Counters an engine keeps between requests, read at a scrape. `None`: the engine does not have the mechanism, or it
/// is switched off.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeviceCounters {
    /// VRAM governor resizes that moved experts.
    pub governor_resizes: Option<u64>,
    /// Experts swapped by the adaptive passes between requests.
    pub expert_swaps: Option<u64>,
    /// Decode steps that read back candidates instead of the logit row.
    pub device_top_k_steps: Option<u64>,
}

/// The host RAM cache of routed experts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostCacheStats {
    /// Lookups served from RAM, since the load.
    pub hits: u64,
    /// Lookups that went to the file, since the load.
    pub misses: u64,
    /// Bytes resident now.
    pub resident_bytes: u64,
    /// The soft limit, bytes.
    pub soft_bytes: u64,
    /// Time staging from the file since the last read, nanoseconds.
    pub staging_ns: u64,
    /// Bytes staged from the file since the last read.
    pub staged_bytes: u64,
}

/// Counters of the CPU expert pool since the load: layer steps seen, routed experts total, how many the CPU computed,
/// and the CPU experts' wall time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CpuPoolCounts {
    /// Decode layer steps where the pool was active.
    pub layers: u64,
    /// Routed experts selected in those steps.
    pub routed: u64,
    /// Of those, the experts the CPU computed.
    pub taken: u64,
    /// Summed wall time of the CPU experts, nanoseconds.
    pub job_ns: u64,
}

impl CpuPoolCounts {
    /// Routed experts left to the device.
    #[must_use]
    pub fn left_to_device(&self) -> u64 {
        self.routed.saturating_sub(self.taken)
    }
}
