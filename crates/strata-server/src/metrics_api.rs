use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::error::ApiError;

use crate::auth::authorized;
use crate::hardware;
use crate::metrics;
use crate::state::Shared;

fn wants_prometheus(headers: &HeaderMap, q: &std::collections::HashMap<String, String>) -> bool {
    let accept = headers
        .get("accept")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    q.get("format").is_some_and(|f| f == "prometheus")
        || accept.contains("openmetrics")
        || accept.contains("text/plain")
}

pub(crate) async fn metrics_endpoint(
    State(s): State<Shared>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    if wants_prometheus(&headers, &q) {
        let hardware = s
            .hardware
            .as_ref()
            .map_or(Value::Null, hardware::Sampler::latest);
        s.metrics.set_load_info(s.engine.load_info());
        s.metrics.set_device_counters(s.engine.device_counters());
        s.metrics
            .set_offload(s.engine.offload_stats(), s.engine.store_state());
        return Ok((
            [("content-type", "text/plain; version=0.0.4; charset=utf-8")],
            s.metrics.prometheus_with(&hardware),
        )
            .into_response());
    }
    let mut body = s
        .metrics
        .json(q.get("requests").is_some_and(|v| v == "all"));
    if let Some(h) = &s.hardware {
        body["hardware"] = h.latest();
    }
    Ok(axum::Json(body).into_response())
}

/// `GET /api/requests[?id=N]`: the monitor records, newest first, or one in full (spec S15-R007). The whole route is
/// opt-in with `server.api_monitor`, like the page (upstream treats both as one feature); with it off, 404.
pub(crate) async fn api_requests(
    State(s): State<Shared>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Response, ApiError> {
    authorized(&headers, &s)?;
    if !s.config.api_monitor {
        return Err(ApiError::not_found());
    }
    match q.get("id") {
        None => Ok(axum::Json(json!({
            "requests": s.metrics.monitor_records(), "retention": metrics::RING, "persistent": false,
            "loaded": s.engine.is_loaded(), "auto_load": true,
        }))
        .into_response()),
        Some(id) => s.metrics.monitor_record(id).map_or_else(
            || {
                Err(ApiError {
                    status: axum::http::StatusCode::NOT_FOUND,
                    kind: "not_found_error",
                    message: "request no longer retained".into(),
                })
            },
            |r| Ok(axum::Json(r).into_response()),
        ),
    }
}
