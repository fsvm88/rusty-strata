use std::sync::Arc;

use serde_json::Value;

use crate::mcp;
use crate::request_log;

/// Server settings.
#[derive(Clone, Debug, Default)]
pub struct ServerConfig {
    /// Require this key (`Authorization: Bearer` or `x-api-key`).
    pub api_key: Option<String>,
    /// Sampling values for requests that send none (spec S13-R009).
    pub sampling: SamplingDefaults,
    /// Other model names `/v1/models` lists.
    pub aliases: Vec<String>,
    /// Shorten a `max_tokens` that does not fit the context instead of answering 400.
    pub fit_max_tokens: bool,
    /// Read tool calls written as JSON inside `<tool_call>` too (spec S12d-R009).
    pub tool_call_recovery: bool,
    /// Answer Codex's thread-title turns without the engine (spec S12c-R013).
    pub codex_thread_titles: bool,
    /// Unload the model after this long without requests.
    pub idle_unload: Option<std::time::Duration>,
    /// End a request when the engine makes no progress for this long (`None`: wait forever).
    pub engine_silence: Option<std::time::Duration>,
    /// Address the server listens on (decides which host names it answers to; empty = loopback).
    pub bind_host: String,
    /// Extra `Host` names to accept (spec S12h).
    pub allowed_hosts: Vec<String>,
    /// Browser origins allowed to use the API (`*` = all).
    pub cors_origins: Vec<String>,
    /// Origins of pages that front this server.
    pub trusted_origins: Vec<String>,
    /// Directory for session files; `None` disables `/slots/0?action=save|restore` (spec S12f).
    pub slot_save_path: Option<std::path::PathBuf>,
    /// Serve the API monitor page at `/api-monitor` (spec S21-R005; the records it shows exist anyway, S15-R007).
    pub api_monitor: bool,
    /// The per-request records file (spec S23-R019); `None` = no records (the default).
    pub request_log: Option<request_log::RequestLogConfig>,
    /// The config file the `/config` endpoints edit (none: they answer 404).
    pub config_file: Option<Arc<std::sync::Mutex<strata_config::ConfigFile>>>,
    /// Report CPU, memory and GPU readings in `/metrics`, reading files under this root (`/` on a real machine;
    /// `None` = no hardware section, spec S15-R005).
    pub hardware_root: Option<std::path::PathBuf>,
    /// How often hardware is read (default one second).
    pub hardware_every: Option<std::time::Duration>,
    /// The MCP hub, when at least one server is configured (spec S12g); `None` makes `strata_mcp` a no-op.
    pub mcp: Option<Arc<mcp::Hub>>,
}

/// Sampling defaults of the configuration and, below it, of the model file; `None` = leave the built-in default.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SamplingDefaults {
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

impl SamplingDefaults {
    /// What a model file recommends (`general.sampling.*`, spec S13-R009), read through `get`, and a line for every value that is
    /// left out because a request could not ask for it: as a default it would refuse every request.
    #[must_use]
    pub fn of_model<'v>(
        get: impl Fn(&str) -> Option<&'v strata_gguf::Value>,
    ) -> (Self, Vec<String>) {
        use strata_gguf::Value as V;
        let mut refused = Vec::new();
        let mut take = |name: &str, allowed: &str, fits: fn(f64) -> bool| -> Option<f64> {
            let key = format!("general.sampling.{name}");
            let value = get(&key)?;
            let number = match value {
                // the shortest decimal of the `f32`: a file that says 0.005 means that, not 0.004999999888241291
                V::F32(v) => v.to_string().parse().ok(),
                V::F64(v) => Some(*v),
                V::I32(v) => Some(f64::from(*v)),
                V::U32(v) => Some(f64::from(*v)),
                _ => None,
            };
            let number = number.filter(|&n| fits(n));
            if number.is_none() {
                refused.push(format!("{key} = {value:?}: expected {allowed}"));
            }
            number
        };
        // the limits are those of `openai::parse_sampling`
        let file = Self {
            temperature: take("temp", "a number >= 0", |t| t >= 0.0 && t.is_finite()),
            top_p: take("top_p", "0 < top_p <= 1", |p| p > 0.0 && p <= 1.0),
            top_k: take("top_k", "an integer 1..64", |k| {
                k.fract() == 0.0 && (1.0..=64.0).contains(&k)
            })
            .map(|k| k as i64),
            min_p: take("min_p", "0 <= min_p <= 1", |p| (0.0..=1.0).contains(&p)),
            ..Self::default()
        };
        (file, refused)
    }

    /// These values, and `below`'s where there is none.
    #[must_use]
    pub fn or(self, below: Self) -> Self {
        Self {
            temperature: self.temperature.or(below.temperature),
            top_p: self.top_p.or(below.top_p),
            top_k: self.top_k.or(below.top_k),
            min_p: self.min_p.or(below.min_p),
            presence_penalty: self.presence_penalty.or(below.presence_penalty),
            frequency_penalty: self.frequency_penalty.or(below.frequency_penalty),
            seed: self.seed.or(below.seed),
        }
    }

    /// Inserts each default the request body does not set.
    pub(crate) fn fill(&self, body: &mut Value) {
        let Some(o) = body.as_object_mut() else {
            return;
        };
        let mut put = |k: &str, v: Option<Value>| {
            if let Some(v) = v.filter(|_| o.get(k).is_none_or(Value::is_null)) {
                o.insert(k.to_owned(), v);
            }
        };
        put("temperature", self.temperature.map(Value::from));
        put("top_p", self.top_p.map(Value::from));
        put("top_k", self.top_k.map(Value::from));
        put("min_p", self.min_p.map(Value::from));
        put("presence_penalty", self.presence_penalty.map(Value::from));
        put("frequency_penalty", self.frequency_penalty.map(Value::from));
        put("seed", self.seed.map(Value::from));
    }
}
