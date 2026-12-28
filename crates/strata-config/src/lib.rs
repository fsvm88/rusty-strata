//! Typed TOML configuration for server and engine (spec S13): one table of fields drives validation, the editable
//! subset, and the settings view, so they cannot drift apart.

pub mod env;
mod fields;
mod file;
pub mod import;
pub mod mcp;
mod mcp_entry;
pub mod upstream_env;

use std::fmt;

use serde::Deserialize;
use serde_json::Value;

pub use file::{ConfigFile, with_overrides};

/// Configuration errors.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The text is not valid TOML or has an unknown key or wrong shape.
    #[error("{0}")]
    Parse(String),
    /// A value is out of range or inconsistent; the message names the key.
    #[error("{0}")]
    Invalid(String),
    /// File access failed.
    #[error("{0}")]
    Io(String),
}

/// A secret: never shown by `Debug`.
#[derive(Clone, Deserialize, PartialEq, Eq)]
#[serde(transparent)]
pub struct Secret(String);

impl Secret {
    /// A secret from its text.
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The secret text.
    #[must_use]
    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(<redacted>)")
    }
}

/// `[mtp]` (S16-R007): the MTP draft head's data assets.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MtpCfg {
    /// The draft head's token subset (`data/draft_vocab.bin`): the drafter masks every logit outside it before picking,
    /// so a proposal is always one of these ids. Same text; the verify loop still decides every token.
    pub draft_vocab: Option<String>,
}

/// `[model]`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCfg {
    /// GGUF path (first shard).
    pub path: Option<String>,
    /// Name reported by `/v1/models`.
    pub name: Option<String>,
    /// Other names the server answers to.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Context length in tokens.
    pub context: Option<u64>,
    /// KV cache precision: `f32` (default), `f16` or `int8`.
    pub kv: Option<String>,
    /// Longest prompt-lookup draft verified per step (0 = off). Never changes the text.
    pub lookup_draft: Option<u64>,
    /// MTP draft layer file (qwen4exp models); when set it is the draft source instead of prompt lookup. Never changes
    /// the text.
    pub mtp: Option<String>,
    /// Prompt tokens per prefill pass: a whole number of at least 1, or `"auto"`. Never changes the text. For `nemochonk` on a
    /// device more than 64 counts as 64 while `device.vram_governor` guards the card's memory (S27-R025).
    pub prefill: Option<PrefillCfg>,
    /// Prompt-cache snapshots kept (spec S10-R005, upstream `--prompt-cache`); 0 turns the cache off. Never changes
    /// the text.
    pub prompt_cache: Option<u64>,
    /// The snapshot cache's byte budget in MiB (spec S10-R005, upstream `--conversation-cache-mib`; default 4096):
    /// the parked conversations of other chats live in the same cache. Never changes the text.
    pub prompt_cache_mib: Option<u64>,
    /// Take a prompt-cache checkpoint every this many fresh prompt tokens (spec S10-R011, upstream
    /// `--prompt-cache-every`, default 16384); 0 turns the periodic checkpoints off. Never changes the text.
    pub prompt_cache_every: Option<u64>,
    /// Take the shared root checkpoint once the system prompt has at least this many tokens (spec S10-R011, upstream
    /// `--prompt-cache-root`, default 2048); 0 turns it off. Never changes the text.
    pub prompt_cache_root: Option<u64>,
    /// Take the extra checkpoint near the prompt's end (spec S10-R011, upstream `--prompt-cache-tail`). Never changes
    /// the text.
    pub prompt_cache_tail: Option<bool>,
    /// Take the checkpoint at the turn boundary before a short final message (spec S10-R011, upstream's opt-in
    /// `STRATA_CACHE_MESSAGE_BOUNDARY`). Never changes the text.
    pub cache_message_boundary: Option<bool>,
    /// CPU worker threads, 1 to 256 (spec S13-R010). Unset = one per logical CPU. Never changes the text.
    /// `nemochonk` runs a side pool beside them, half as many and at most 6 (none at 1 thread; spec S27-R024).
    pub threads: Option<u64>,
    /// Pin the worker threads to one L3 cache domain: `ccd` or `ccd-smt` (spec S13-R010). Never changes the text.
    pub cpu_set: Option<String>,
    /// Rope scaling type: `none`, `linear` or `yarn` (spec S20).
    pub rope_scaling: Option<String>,
    /// The extension factor for `linear`/`yarn` (>= 1).
    pub rope_scale: Option<f64>,
    /// The rotation frequency base (> 1).
    pub rope_freq_base: Option<f64>,
    /// The raw angle shrink (0 = `1/rope_scale`).
    pub rope_freq_scale: Option<f64>,
    /// The trained context the YaRN correction targets.
    pub yarn_orig_ctx: Option<f64>,
    /// YaRN's correction depth (0 = interpolation only).
    pub yarn_ext_factor: Option<f64>,
    /// YaRN's extra magnitude scale.
    pub yarn_attn_factor: Option<f64>,
    /// YaRN's beta-fast.
    pub yarn_beta_fast: Option<f64>,
    /// YaRN's beta-slow.
    pub yarn_beta_slow: Option<f64>,
}

/// `model.prefill` (spec S09-R002): tokens per prefill pass, or `"auto"`.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum PrefillCfg {
    /// A chunk size in tokens (at least 1; checked by the field table).
    Tokens(u64),
    /// `"auto"` (checked by the field table).
    Auto(String),
}

impl PrefillCfg {
    /// The spelling the command line uses (`"64"` or `"auto"`).
    #[must_use]
    pub fn spelling(&self) -> String {
        match self {
            Self::Tokens(n) => n.to_string(),
            Self::Auto(s) => s.clone(),
        }
    }
}

/// `[server]`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerCfg {
    /// Bind address.
    pub host: Option<String>,
    /// Port.
    pub port: Option<u16>,
    /// API key (prefer `api_key_env`).
    pub api_key: Option<Secret>,
    /// Name of the environment variable holding the API key.
    pub api_key_env: Option<String>,
    /// Allowed browser origins.
    #[serde(default)]
    pub cors_origins: Vec<String>,
    /// Origins trusted for the web page.
    #[serde(default)]
    pub trusted_origins: Vec<String>,
    /// Allowed `Host` header values.
    #[serde(default)]
    pub allowed_hosts: Vec<String>,
    /// Directory for saved sessions; unset disables the slots endpoints.
    pub slot_save_path: Option<String>,
    /// Keep recent requests in memory for the monitor page.
    #[serde(default)]
    pub api_monitor: bool,
    /// Also read tool calls written as JSON inside `<tool_call>` (spec S12d-R009).
    #[serde(default)]
    pub tool_call_recovery: bool,
    /// Answer Codex's thread-title turns without the engine (spec S12c-R013).
    #[serde(default)]
    pub codex_thread_titles: bool,
    /// Open the chat page when the model is ready.
    #[serde(default)]
    pub open_browser: bool,
}

impl ServerCfg {
    /// The API key: from the environment variable `api_key_env` names (read through `lookup`), else `api_key`.
    ///
    /// # Errors
    /// [`ConfigError::Invalid`] when the named variable is unset.
    pub fn resolve_api_key(
        &self,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<String>, ConfigError> {
        match &self.api_key_env {
            Some(name) => match lookup(name) {
                Some(v) if !v.trim().is_empty() => Ok(Some(v)),
                Some(_) => Err(ConfigError::Invalid(format!(
                    "server.api_key_env: the environment variable {name} is set but empty"
                ))),
                None => Err(ConfigError::Invalid(format!(
                    "server.api_key_env: the environment variable {name} is not set"
                ))),
            },
            None => match &self.api_key {
                Some(k) if !k.expose().trim().is_empty() => Ok(Some(k.expose().to_owned())),
                Some(_) => Err(ConfigError::Invalid(
                    "server.api_key must not be empty".into(),
                )),
                None => Ok(None),
            },
        }
    }
}

/// `[sampling]`: defaults for requests that send none.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingCfg {
    /// Temperature (0 = greedy).
    pub temperature: Option<f64>,
    /// Nucleus mass.
    pub top_p: Option<f64>,
    /// Top-k (1..=64).
    pub top_k: Option<i64>,
    /// Min-p.
    pub min_p: Option<f64>,
    /// Presence penalty.
    pub presence_penalty: Option<f64>,
    /// Frequency penalty.
    pub frequency_penalty: Option<f64>,
    /// Fixed seed.
    pub seed: Option<u64>,
    /// Draw sampled tokens by Gumbel-max instead of the Philox inverse-CDF (spec S05-R010). Greedy ignores it.
    #[serde(default)]
    pub gumbel: bool,
}

/// Sampling values a request carries (or a model's GGUF recommends); `None` = not given.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Given {
    /// Temperature.
    pub temperature: Option<f64>,
    /// Top-p.
    pub top_p: Option<f64>,
    /// Top-k.
    pub top_k: Option<i64>,
    /// Min-p.
    pub min_p: Option<f64>,
    /// Presence penalty.
    pub presence_penalty: Option<f64>,
    /// Frequency penalty.
    pub frequency_penalty: Option<f64>,
    /// Seed.
    pub seed: Option<u64>,
}

/// What the model file recommends.
pub type SamplingDefaults = Given;

/// Final sampling values.
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    /// Temperature.
    pub temperature: f64,
    /// Top-p.
    pub top_p: f64,
    /// Top-k.
    pub top_k: i64,
    /// Min-p.
    pub min_p: f64,
    /// Presence penalty.
    pub presence_penalty: f64,
    /// Frequency penalty.
    pub frequency_penalty: f64,
    /// Seed (`None` = random).
    pub seed: Option<u64>,
}

impl SamplingCfg {
    /// Precedence (S13-R009): request > this config > model recommendation > hard default (greedy).
    #[must_use]
    pub fn resolve(&self, request: &Given, model: &SamplingDefaults) -> Resolved {
        fn pick<T: Copy>(a: Option<T>, b: Option<T>, c: Option<T>) -> Option<T> {
            a.or(b).or(c)
        }
        Resolved {
            temperature: pick(request.temperature, self.temperature, model.temperature)
                .unwrap_or(0.0),
            top_p: pick(request.top_p, self.top_p, model.top_p).unwrap_or(1.0),
            top_k: pick(request.top_k, self.top_k, model.top_k).unwrap_or(20),
            min_p: pick(request.min_p, self.min_p, model.min_p).unwrap_or(0.0),
            presence_penalty: pick(
                request.presence_penalty,
                self.presence_penalty,
                model.presence_penalty,
            )
            .unwrap_or(0.0),
            frequency_penalty: pick(
                request.frequency_penalty,
                self.frequency_penalty,
                model.frequency_penalty,
            )
            .unwrap_or(0.0),
            seed: pick(request.seed, self.seed, model.seed),
        }
    }
}

/// `[reasoning]`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReasoningCfg {
    /// Cap on thinking tokens per request (0/unset = none).
    pub budget_tokens: Option<u64>,
    /// Shorten a `max_tokens` that does not fit instead of answering 400.
    #[serde(default)]
    pub fit_max_tokens: bool,
    /// `model` or `on_request`.
    pub anthropic_thinking: Option<String>,
    /// `start` or `end`.
    pub effort_position: Option<String>,
}

/// `[device]` (spec S19-R068). Config file only: the GPU selection of `serve` and `launch`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceCfg {
    /// `cpu` (default, never probes the GPU), `gpu`, `hip` or `vulkan` (that backend or a refusal) or `auto` (a device
    /// when one can run the model, else the CPU engine with a reason; spec S19-R069, R117).
    pub kind: Option<String>,
    /// Free device memory kept free by the device engine, in MiB (default 1,024 since ADR 0056, 700 before; spec S19-R071).
    pub vram_reserve_mib: Option<u64>,
    /// Hard cap on the bytes the device engine may place on the device, in MiB (unset: only the free memory minus the
    /// reserve limits it; spec S19-R071). On Vulkan it is honoured for the `qwen4exp` expert cache only.
    pub vram_budget_mib: Option<u64>,
    /// The VRAM governor (ADR 0056, S19-R149/R150; HIP and Vulkan `qwen4exp`): the device expert cache is sized from `vram_reserve_mib`
    /// (the card's free memory minus the reserve and the non-expert bytes) and settled to the reserve after each load,
    /// with `expert_cache_mib` as a ceiling when set. Unset (the default) is on whenever `expert_profile`
    /// or `expert_adapt_every` gives a per-expert placement, off otherwise; `true` requires one; `false` opts out.
    /// For `nemochonk` (HIP and Vulkan, S27-R025): between requests and inside one, give the expert store's memory back while
    /// less than `vram_reserve_mib` is free. On by default; `true` is refused with `expert_cache_mib = 0`. `false` opts out,
    /// and is then no expert store unless `expert_cache_mib` gives its size.
    pub vram_governor: Option<bool>,
    /// Bytes of hot experts the **last device layer** keeps on the card, in MiB (ADR 0018 slice 4, S08-R011). Unset
    /// holds every expert of every device layer (the default); set, that layer keeps the planner's prefix and the rest are
    /// completed on the CPU, which costs readbacks per token.
    /// For `nemochonk` (HIP and Vulkan, S27-R018): the most its expert store may take. Unset (the default) it takes what is
    /// free beside `vram_reserve_mib` and a margin of 512 MiB; 0 is no store. The other models refuse 0 on a device.
    pub expert_cache_mib: Option<u64>,
    /// The KV residency window in cells (S07-R005): the device keeps only the newest N cells of each layer and the older
    /// cells in host-visible memory. Unset (the default) is the full cache.
    pub kv_resident: Option<usize>,
    /// The adaptive expert tier (S08-R013): tokens the device steps between two passes that swap hot non-resident
    /// experts for cold resident ones. Unset (the default) is off. On Vulkan `qwen4exp` the pass loads the hottest
    /// non-resident experts into the slot pool from the decayed route counts. Checked between requests.
    pub expert_adapt_every: Option<u64>,
    /// Swaps per device layer and pass (S08-R013). Unset is 32 on HIP. Used only with `expert_adapt_every`.
    pub expert_adapt_max_swaps: Option<u64>,
    /// File the learned routing profile is saved to (`expert_profile_save`, S08-R013) when the model unloads or the
    /// engine is dropped; read back as an `expert_plan::Profile`. On Vulkan `qwen4exp` it also writes `.counts` lifetime
    /// totals that a later load seeds from. Unset: nothing is saved.
    /// On HIP it also writes `<path>.counts`, the never-decayed route totals, which the next start seeds its placement
    /// from (blended over `expert_profile`). Keep `expert_profile` on the pack's file and save to another path: the
    /// saved profile ranks the adaptive pass's decayed counts, which placed worse than the pack in replay.
    pub expert_profile_save: Option<String>,
    /// Minutes between periodic saves of the learned profile to `expert_profile_save` (S08-R013), as upstream's
    /// `expert_profile_save_every` (which defaults to 10 there). Unset and `0` are off: the profile is then saved only on
    /// unload and drop. Needs `expert_profile_save`; checked at load.
    pub expert_profile_save_every: Option<f64>,
    /// A learned routing profile file (`expert_profile`, ADR 0021 stage 2) that places the experts of a HIP model one by
    /// one: the planner keeps the ranking's prefix that fits `expert_cache_mib`, and the rest stay in pinned host memory.
    /// On Vulkan `qwen4exp` it preloads that ranking's prefix into the device slot pool (the rest come from the host LRU
    /// or the file). Unset (the default) keeps the per-tensor placement on HIP and no preload on Vulkan.
    /// For `nemochonk` (HIP and Vulkan, S27-R027) it warms the expert store, and needs one: not `expert_cache_mib = 0`.
    pub expert_profile: Option<String>,
    /// The device segment size of the per-expert placement, in MiB (`expert_segment_mib`, S08-R016, ADR 0021 D5): each
    /// segment holds the whole experts that fit in it. Unset is 512. At least 64 (the spec's minimum). Needs
    /// `expert_profile` or `expert_adapt_every`. On Vulkan `qwen4exp` it sizes the slot-pool segment buffers
    /// (`floor(bytes / slot bytes)` experts per segment).
    pub expert_segment_mib: Option<u64>,
}

/// `[speculation]` (spec S13-R011). Config file only.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpeculationCfg {
    /// `exact` (default, spec S06-R002) or `probabilistic` (spec S06-R021, point-mass drafts only).
    pub accept: Option<String>,
    /// The adaptive MTP draft length (S06 Part B): the window follows the measured acceptance rate instead
    /// of the configured length. Draft-only, so the text never changes; off by default.
    pub adaptive: Option<bool>,
    /// `--spec-min-p` (S06 Part B, upstream): stop the MTP chain before the first draft whose probability under the
    /// draft head is below this; 0/unset is off. Draft-only.
    pub min_p: Option<f64>,
}

/// `[lifecycle]`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifecycleCfg {
    /// Start unloaded; the first request loads the model.
    #[serde(default)]
    pub lazy_load: bool,
    /// Unload after this many idle seconds (0/unset = never).
    pub idle_unload_s: Option<f64>,
    /// End a request when the engine is silent this long (0 = wait forever).
    pub engine_silence_s: Option<f64>,
    /// Program and arguments run (without a shell) before the model loads; a non-zero exit blocks the load.
    #[serde(default)]
    pub before_load: Vec<String>,
}

/// `[log]` (spec S23-R001..R003): the process log, shared by `strata serve` and `strata launch`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LogCfg {
    /// Filter in `tracing` syntax (`warn`, `strata::request=debug,info`); unset = `info`. `STRATA_LOG` overrides it.
    pub level: Option<String>,
    /// Stderr format: `text` (default) or `json`.
    pub format: Option<String>,
    /// Log file (JSON lines, daily rotation, the date is appended to the file name); unset or empty = no file.
    pub file: Option<String>,
}

/// `[metrics]` (spec S23-R019..R024): the per-request performance records, one JSON line per finished request.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricsCfg {
    /// Records file (JSON lines, usually `metrics.jsonl`); unset or empty = no records (the default).
    pub file: Option<String>,
    /// Rotate the file once it would exceed this many MiB; unset = 100. At least 1.
    pub max_size_mib: Option<u64>,
    /// Rotated copies kept (`metrics.jsonl.1` up to `.keep`); unset = 5, 0 keeps none.
    pub keep: Option<u64>,
}

/// The whole configuration.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// `[model]`.
    #[serde(default)]
    pub model: ModelCfg,
    /// `[server]`.
    #[serde(default)]
    pub server: ServerCfg,
    /// `[sampling]`.
    #[serde(default)]
    pub sampling: SamplingCfg,
    /// `[reasoning]`.
    #[serde(default)]
    pub reasoning: ReasoningCfg,
    /// `[lifecycle]`.
    #[serde(default)]
    pub lifecycle: LifecycleCfg,
    /// `[speculation]` (spec S13-R011).
    #[serde(default)]
    pub speculation: SpeculationCfg,
    /// `[device]` (spec S19-R068).
    #[serde(default)]
    pub device: DeviceCfg,
    /// `[mcp]` (spec S12g-R002).
    #[serde(default)]
    pub mcp: mcp::McpCfg,
    /// `[mtp]` (S16-R007).
    #[serde(default)]
    pub mtp: MtpCfg,
    /// `[log]` (spec S23-R001).
    #[serde(default)]
    pub log: LogCfg,
    /// `[metrics]` (spec S23-R019).
    #[serde(default)]
    pub metrics: MetricsCfg,
}

impl Config {
    /// Parses and validates a TOML document.
    ///
    /// # Errors
    /// [`ConfigError`] naming the offending key.
    pub fn from_toml(text: &str) -> Result<Self, ConfigError> {
        let tree: Value =
            toml_edit::de::from_str(text).map_err(|e| ConfigError::Parse(e.to_string()))?;
        fields::check_tree(&tree)?;
        let c: Self =
            toml_edit::de::from_str(text).map_err(|e| ConfigError::Parse(e.to_string()))?;
        if c.server.api_key.is_some() && c.server.api_key_env.is_some() {
            return Err(ConfigError::Invalid(
                "server: set api_key or api_key_env, not both".into(),
            ));
        }
        // an empty key would be a key nobody can type but everyone can send as an empty header
        if c.server
            .api_key
            .as_ref()
            .is_some_and(|k| k.expose().trim().is_empty())
        {
            return Err(ConfigError::Invalid(
                "server.api_key must not be empty".into(),
            ));
        }
        if c.server
            .api_key_env
            .as_deref()
            .is_some_and(|n| n.trim().is_empty())
        {
            return Err(ConfigError::Invalid(
                "server.api_key_env must name a variable".into(),
            ));
        }
        c.mcp.validate()?;
        Ok(c)
    }
}
