use std::sync::Arc;

use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::error::ApiError;

use crate::auth::authorized;
use crate::state::{AppState, Shared, busy};
use crate::webapp;

pub(crate) fn config_file(
    s: &AppState,
) -> Result<&Arc<std::sync::Mutex<strata_config::ConfigFile>>, ApiError> {
    s.config
        .config_file
        .as_ref()
        .ok_or_else(ApiError::not_found)
}

/// `GET /config`: the editable settings (spec S13-R004).
pub(crate) async fn config_view(
    State(s): State<Shared>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let f = config_file(&s)?
        .lock()
        .map_err(|_| ApiError::server("config lock poisoned"))?;
    Ok(axum::Json(f.view()).into_response())
}

/// `POST /config` with `{"set": {key: value-or-null}}`: validated whole, saved atomically, used from the next load.
pub(crate) async fn config_edit(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    let set = body
        .get("set")
        .and_then(Value::as_object)
        .ok_or_else(|| ApiError::invalid(r#"send {"set": {"<key>": <value or null>, ...}}"#))?;
    let mut f = config_file(&s)?
        .lock()
        .map_err(|_| ApiError::server("config lock poisoned"))?;
    let changed = f.apply(set).map_err(|e| ApiError::invalid(e.to_string()))?;
    if !changed.is_empty() {
        f.save().map_err(|e| ApiError::server(e.to_string()))?;
    }
    let mut v = f.view();
    v["changed"] = json!(changed);
    Ok(axum::Json(v).into_response())
}

/// The body of both `/settings` endpoints (spec S21-R007).
fn shared_body(shared: &serde_json::Map<String, Value>) -> Value {
    json!({"shared": !shared.is_empty(), "defaults": shared})
}

/// `GET /settings`: the web app's sampling defaults shared with every client (spec S21-R007).
pub(crate) async fn settings_view(
    State(s): State<Shared>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let shared = s
        .shared
        .lock()
        .map_err(|_| ApiError::server("settings lock poisoned"))?;
    Ok(axum::Json(shared_body(&shared)).into_response())
}

/// `POST /settings` with `{"defaults": {...}}`; `{"defaults": null}` clears them (spec S21-R008).
pub(crate) async fn settings_edit(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    let Some(defaults) = body.get("defaults") else {
        return Err(ApiError::invalid(
            r#"the body must be {"defaults": {...}} to set them, or {"defaults": null} to clear them"#,
        ));
    };
    let cleaned = webapp::clean_shared_defaults(defaults)?;
    let mut shared = s
        .shared
        .lock()
        .map_err(|_| ApiError::server("settings lock poisoned"))?;
    *shared = cleaned;
    Ok(axum::Json(shared_body(&shared)).into_response())
}

/// Frees the model after `idle` without requests; stops when the server state is dropped.
pub(crate) fn spawn_idle_unloader(state: std::sync::Weak<AppState>, idle: std::time::Duration) {
    let tick = (idle / 4).clamp(
        std::time::Duration::from_millis(20),
        std::time::Duration::from_secs(5),
    );
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(tick);
            let Some(s) = state.upgrade() else { return };
            if s.engine.is_loaded() && s.metrics.idle_for() >= idle && !busy(&s) {
                s.engine.unload();
            }
        }
    });
}

/// The VRAM governor's sampler (ADR 0056 G3, S19-R158): a tick every two seconds while the server state lives, skipped
/// while a generation runs or waits, so the engine resizes only between requests.
pub(crate) fn spawn_vram_governor(state: std::sync::Weak<AppState>) {
    std::thread::Builder::new()
        .name("vram-governor".into())
        .spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                let Some(s) = state.upgrade() else { return };
                if !busy(&s) {
                    s.engine.governor_tick();
                }
            }
        })
        .map_err(|e| tracing::warn!(target: "strata::device", "the VRAM governor's sampler did not start: {e}"))
        .ok();
}

/// `POST /v1/vram {reserve_mib}` (S08-R016, ADR 0018 slice 5a): resizes the expert cache to leave `reserve_mib` of VRAM
/// free. The reply is the table of `docs/VRAM_ELASTIC.md`; an engine without an expert cache answers 400 with its reason
/// and stays up. An absent or `null` reserve is the one the engine started with (`device.vram_reserve_mib`).
pub(crate) async fn vram(
    State(s): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let body: Value = serde_json::from_slice(&body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;
    let reserve_mib = match body.get("reserve_mib") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => {
            let Some(v) = n.as_u64() else {
                return Err(ApiError::invalid(
                    "reserve_mib must be a whole number of MiB, 0 or more",
                ));
            };
            Some(v)
        }
        Some(_) => {
            return Err(ApiError::invalid(
                "reserve_mib must be a whole number of MiB, 0 or more",
            ));
        }
    };
    // Resizing changes the device expert cache in place (Vulkan `qwen4exp`); it must not run beside a generation (`busy()` alone is
    // a snapshot). Waiting here orders it after the current request and holds new ones behind the resize.
    let _fifo = s.fifo.clone().lock_owned().await;
    let engine = s.engine.clone();
    let reply = tokio::task::spawn_blocking(move || engine.resize_expert_cache(reserve_mib))
        .await
        .map_err(|e| ApiError::server(e.to_string()))?;
    match reply {
        Ok(v) => Ok(axum::Json(v).into_response()),
        Err(message) => Err(ApiError::invalid(message)),
    }
}

/// `POST /load`: loads the model now.
pub(crate) async fn load_model(
    State(s): State<Shared>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    let engine = s.engine.clone();
    tokio::task::spawn_blocking(move || engine.load())
        .await
        .map_err(|e| ApiError::server(e.to_string()))?
        .map_err(|e| ApiError::server(e.to_string()))?;
    Ok(axum::Json(json!({"status": "loaded"})).into_response())
}

/// `POST /unload`: frees the model; 409 `model_busy` while a request runs or waits.
pub(crate) async fn unload_model(
    State(s): State<Shared>,
    headers: HeaderMap,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    if busy(&s) {
        return Err(ApiError {
            status: axum::http::StatusCode::CONFLICT,
            kind: "model_busy",
            message: "a request is running or waiting; try again when it is done".into(),
        });
    }
    // `busy()` is a snapshot: a request can take the FIFO in the window before `unload`. Holding the lock makes the
    // check and the unload exclusive (a request that arrives after the check waits and then loads lazily).
    let _fifo = match s.fifo.clone().try_lock_owned() {
        Ok(g) => g,
        Err(_) => {
            return Err(ApiError {
                status: axum::http::StatusCode::CONFLICT,
                kind: "model_busy",
                message: "a request is running or waiting; try again when it is done".into(),
            });
        }
    };
    s.engine.unload();
    Ok(axum::Json(json!({"status": "unloaded"})).into_response())
}
