use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::engine::Engine;

use crate::config::ServerConfig;
use crate::hardware;
use crate::metrics;
use crate::responses;

pub(crate) struct AppState {
    pub(crate) engine: Arc<dyn Engine>,
    pub(crate) metrics: Arc<metrics::Metrics>,
    pub(crate) caps: Value,
    pub(crate) config: ServerConfig,
    /// One generation at a time (spec S12-R017).
    pub(crate) fifo: Arc<Mutex<()>>,
    /// Bound on concurrent inference requests: their bodies are buffered and cloned several times before the FIFO, so
    /// an unbounded number of clients could exhaust memory even under the 16 MiB per-body cap.
    pub(crate) inference: Arc<tokio::sync::Semaphore>,
    pub(crate) counter: AtomicU64,
    /// Names the server answers to (spec S12h-R003).
    pub(crate) host_names: std::collections::HashSet<String>,
    /// Background hardware reader, when asked for.
    pub(crate) hardware: Option<hardware::Sampler>,
    /// The web app's sampling defaults shared with every client (`POST /settings`, spec S21).
    pub(crate) shared: std::sync::Mutex<serde_json::Map<String, Value>>,
    /// The tools a Codex conversation's last prompt was rendered with (spec S12c-R014); one entry, per server.
    pub(crate) kept_prompt_tools: std::sync::Mutex<responses::KeptTools>,
}

pub(crate) type Shared = Arc<AppState>;

pub(crate) fn new_hex(state: &AppState, digits: usize) -> String {
    let n = state.counter.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let v = (t.rotate_left(17)
        ^ (u128::from(n).wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835)))
        & ((1u128 << (4 * digits.min(31))) - 1);
    format!("{v:0digits$x}")
}

pub(crate) fn new_id(state: &AppState) -> String {
    format!("chatcmpl-{}", new_hex(state, 24))
}

pub(crate) fn new_msg_id(state: &AppState) -> String {
    format!("msg_{}", new_hex(state, 24))
}

/// Which request shape the shared settings are filled into (spec S21-R010).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ApiKind {
    /// `/v1/chat/completions` (the MCP loop included).
    OpenAi,
    /// `/v1/messages` and `/v1/messages/count_tokens`.
    Anthropic,
    /// `/v1/responses`.
    Responses,
}

impl AppState {
    /// Fills the config's and the web app's shared sampling defaults into a request body (spec S13-R009, S21-R010):
    /// the request's own fields win (an explicit `null` is "not set"), then the shared settings, then the config.
    /// The max-tokens and reasoning-effort fills follow upstream's `with_shared` / `_responses_prepare`.
    pub(crate) fn fill_defaults(&self, body: &mut Value, api: ApiKind) {
        let shared = match self.shared.lock() {
            Ok(shared) => shared,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut sampling = self.config.sampling.clone();
        if let Some(v) = shared.get("temperature").and_then(Value::as_f64) {
            sampling.temperature = Some(v);
        }
        if let Some(v) = shared.get("top_p").and_then(Value::as_f64) {
            sampling.top_p = Some(v);
        }
        if let Some(v) = shared.get("top_k").and_then(Value::as_i64) {
            sampling.top_k = Some(v);
        }
        if let Some(v) = shared.get("seed").and_then(Value::as_u64) {
            sampling.seed = Some(v);
        }
        sampling.fill(body);
        let Some(o) = body.as_object_mut() else {
            return;
        };
        if let Some(max) = shared.get("max_tokens") {
            match api {
                ApiKind::Responses => {
                    if o.get("max_output_tokens").is_none_or(Value::is_null) {
                        o.insert("max_output_tokens".into(), max.clone());
                    }
                }
                ApiKind::OpenAi | ApiKind::Anthropic => {
                    // absent or `null` only: `0` (and `-1`) is an explicit "the rest of the context" in the request
                    // parsers, so a configured default must not replace it
                    let unset = |k: &str| o.get(k).is_none_or(Value::is_null);
                    if unset("max_tokens") && unset("max_completion_tokens") {
                        o.insert("max_tokens".into(), max.clone());
                    }
                }
            }
        }
        let Some(effort) = shared.get("reasoning_effort").cloned() else {
            return;
        };
        match api {
            ApiKind::OpenAi => {
                let clear = o.get("reasoning_effort").is_none_or(Value::is_null)
                    && o.get("reasoning").is_none_or(Value::is_null)
                    && o.get("chat_template_kwargs")
                        .and_then(Value::as_object)
                        .is_none_or(|k| {
                            !k.contains_key("enable_thinking")
                                && !k.contains_key("reasoning_effort")
                        });
                if clear {
                    o.insert("reasoning_effort".into(), effort);
                }
            }
            ApiKind::Anthropic => {
                if o.get("thinking").is_none_or(Value::is_null)
                    && o.get("output_config").is_none_or(Value::is_null)
                {
                    if effort == "none" {
                        o.insert("thinking".into(), json!({"type": "disabled"}));
                    } else {
                        o.insert("output_config".into(), json!({"effort": effort}));
                    }
                }
            }
            ApiKind::Responses => {
                let unset = match o.get("reasoning") {
                    None | Some(Value::Null) => true,
                    Some(Value::Object(r)) => r.get("effort").is_none_or(Value::is_null),
                    Some(_) => false,
                };
                if unset {
                    let mut reasoning = match o.get("reasoning").cloned() {
                        Some(Value::Object(r)) => r,
                        _ => serde_json::Map::new(),
                    };
                    reasoning.insert("effort".into(), effort);
                    o.insert("reasoning".into(), Value::Object(reasoning));
                }
            }
        }
    }
}

/// Whether a generation runs or waits (spec S13-R005: never unload then).
pub(crate) fn busy(s: &AppState) -> bool {
    let (running, queued) = s.metrics.busy();
    running || queued > 0 || s.fifo.try_lock().is_err()
}
