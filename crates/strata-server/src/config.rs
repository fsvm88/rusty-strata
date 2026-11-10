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

/// Config-level sampling defaults; `None` = leave the built-in default.
#[derive(Clone, Debug, Default)]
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
