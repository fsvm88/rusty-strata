/// Largest request body any route accepts: 512 MiB (axum's implicit default was 2 MiB, too small for long prompts and
/// pasted documents). Bodies are buffered in memory, so this is also the most one request can pin (S12h-R010).
pub const MAX_BODY_BYTES: usize = 512 * 1024 * 1024;

/// Largest body of an inference route. The parse pipeline clones the messages several times (body, parsed messages,
/// per-content text), so the 512 MiB control-path cap multiplied by 3-6x per concurrent request could OOM the process.
/// 16 MiB is already ~4M tokens; the template render itself refuses more than 8 MiB.
pub const INFERENCE_BODY_BYTES: usize = 16 * 1024 * 1024;

/// Concurrent inference requests one server accepts (bodies buffered, then serialised by the FIFO). Beyond this a
/// request waits for a permit instead of adding another 16 MiB body and its parse copies to the heap.
pub const INFERENCE_CONCURRENCY: usize = 32;

/// How long an inference request's body may take to arrive, when [`ServerConfig::body_read_timeout`] is unset
/// (S12-R018). It bounds the time a slow or stalled upload holds an inference permit.
pub const BODY_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::task::{Context, Poll};

use axum::Router;
use axum::body::HttpBody;
use axum::extract::State;
use axum::routing::{get, post};
use http_body::{Frame, SizeHint};
use tokio::sync::Mutex;

use crate::engine::Engine;
use crate::error::ApiError;

use crate::admin::{
    config_edit, config_view, load_model, settings_edit, settings_view, spawn_idle_unloader,
    spawn_vram_governor, unload_model, vram,
};
use crate::chat::chat_completions;
use crate::config::ServerConfig;
use crate::guard::guard;
use crate::hardware;
use crate::info::{health, mcp_status, models, props, slots, status, template_caps};
use crate::messages::{count_tokens, messages};
use crate::metrics;
use crate::metrics_api::{api_requests, metrics_endpoint};
use crate::pages::{font_asset, index_page, monitor_page, web_asset};
use crate::request_log;
use crate::responses_api::{no_stored_responses, responses};
use crate::security;
use crate::slot_actions::slot_action;
use crate::state::AppState;

/// Builds the router.
pub fn router(engine: Arc<dyn Engine>, config: ServerConfig) -> Router {
    let bind = if config.bind_host.is_empty() {
        "127.0.0.1"
    } else {
        config.bind_host.as_str()
    };
    let pc = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|h| h.trim().to_owned());
    let host_names = security::host_names_for(
        bind,
        &config.allowed_hosts,
        &config.trusted_origins,
        pc.as_deref(),
        &[],
    );
    let metrics = Arc::new(metrics::Metrics::new(
        engine.model_name(),
        engine.max_context(),
    ));
    // the monitor ring and its request capture exist only with `server.api_monitor` (spec S15-R007, S21-R005)
    if config.api_monitor {
        metrics.enable_monitor(metrics::MONITOR_BUDGET);
    }
    // the records file exists only with `[metrics] file`; a bad path warns and the server runs without it (S23-R023)
    if let Some(cfg) = &config.request_log {
        match request_log::RequestLog::start(cfg) {
            Ok(log) => metrics.enable_request_log(log),
            Err(e) => tracing::warn!(target: "strata::request", "{e}"),
        }
    }
    let state = Arc::new(AppState {
        metrics,
        caps: template_caps(engine.chat_template()),
        hardware: config.hardware_root.clone().map(|root| {
            hardware::Sampler::start(
                root,
                config
                    .hardware_every
                    .unwrap_or(std::time::Duration::from_secs(1)),
            )
        }),
        engine,
        config,
        fifo: Arc::new(Mutex::new(())),
        inference: Arc::new(tokio::sync::Semaphore::new(INFERENCE_CONCURRENCY)),
        counter: AtomicU64::new(1),
        host_names,
        shared: std::sync::Mutex::default(),
        kept_prompt_tools: std::sync::Mutex::default(),
    });
    if let Some(idle) = state.config.idle_unload.filter(|d| !d.is_zero()) {
        spawn_idle_unloader(Arc::downgrade(&state), idle);
    }
    if state.engine.governs_vram() {
        spawn_vram_governor(Arc::downgrade(&state));
    }
    Router::new()
        .route("/health", get(health))
        .route("/api/health", get(health))
        .route("/metrics", get(metrics_endpoint))
        .route("/api/requests", get(api_requests))
        .route("/", get(index_page))
        .route("/api-monitor", get(monitor_page))
        .route("/web/{name}", get(web_asset))
        .route("/fonts/{name}", get(font_asset))
        .route("/settings", get(settings_view).post(settings_edit))
        .route("/status", get(status))
        .route("/v1/status", get(status))
        .route("/props", get(props))
        .route("/slots", get(slots))
        .route("/slots/{id}", post(slot_action))
        .route("/v1/models", get(models))
        .route("/v1/vram", post(vram))
        .route("/models", get(models))
        .route("/mcp", get(mcp_status))
        .route(
            "/v1/chat/completions",
            post(chat_completions)
                .layer(axum::extract::DefaultBodyLimit::max(INFERENCE_BODY_BYTES)),
        )
        .route(
            "/v1/messages",
            post(messages).layer(axum::extract::DefaultBodyLimit::max(INFERENCE_BODY_BYTES)),
        )
        .route(
            "/v1/messages/count_tokens",
            post(count_tokens).layer(axum::extract::DefaultBodyLimit::max(INFERENCE_BODY_BYTES)),
        )
        .route("/load", post(load_model))
        .route("/unload", post(unload_model))
        .route("/v1/load", post(load_model))
        .route("/v1/unload", post(unload_model))
        .route("/config", get(config_view).post(config_edit))
        .route(
            "/v1/responses",
            post(responses).layer(axum::extract::DefaultBodyLimit::max(INFERENCE_BODY_BYTES)),
        )
        .route(
            "/v1/responses/{id}",
            get(no_stored_responses)
                .delete(no_stored_responses)
                .post(no_stored_responses),
        )
        .fallback(|| async { ApiError::not_found() })
        // the `guard` layer (auth, host and origin checks) runs before any handler reads a body, so the large
        // limit is only reachable by an authorised caller (S12h-R010)
        .layer(axum::extract::DefaultBodyLimit::max(MAX_BODY_BYTES))
        // bound the number of inference bodies alive at once, after auth (guard runs first) but before extraction
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            limit_inference,
        ))
        .layer(axum::middleware::from_fn_with_state(state.clone(), guard))
        .with_state(state)
}

/// Whether `path` is one of the inference routes whose body is buffered and cloned.
fn is_inference_path(path: &str) -> bool {
    matches!(
        path,
        "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/v1/responses"
    )
}

/// A request body that fails once `deadline` passes before it has arrived.
struct DeadlineBody {
    body: axum::body::Body,
    deadline: Pin<Box<tokio::time::Sleep>>,
}

impl DeadlineBody {
    fn new(body: axum::body::Body, within: std::time::Duration) -> Self {
        Self {
            body,
            deadline: Box::pin(tokio::time::sleep(within)),
        }
    }
}

impl HttpBody for DeadlineBody {
    type Data = axum::body::Bytes;
    type Error = axum::BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if self.deadline.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Some(Err("the request body did not arrive in time".into())));
        }
        Pin::new(&mut self.body)
            .poll_frame(cx)
            .map_err(axum::BoxError::from)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

/// A response body that keeps its request's inference permit until it is dropped.
struct PermitBody {
    body: axum::body::Body,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl HttpBody for PermitBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

/// Waits for an inference permit before the body is extracted, and holds it until the response body is finished or
/// dropped (a streamed answer included). The request body must arrive within the read deadline. Non-inference routes
/// pass straight through.
async fn limit_inference(
    State(s): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if req.method() != axum::http::Method::POST || !is_inference_path(req.uri().path()) {
        return next.run(req).await;
    }
    match s.inference.clone().acquire_owned().await {
        Ok(permit) => {
            let within = s.config.body_read_timeout.unwrap_or(BODY_READ_TIMEOUT);
            let req = req.map(|body| axum::body::Body::new(DeadlineBody::new(body, within)));
            next.run(req).await.map(|body| {
                axum::body::Body::new(PermitBody {
                    body,
                    _permit: permit,
                })
            })
        }
        Err(_) => ApiError::server("the inference limiter is closed").into_response(),
    }
}
