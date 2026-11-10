use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::error::ApiError;

use crate::auth::authorized;
use crate::engine;
use crate::generation::Ticket;
use crate::slots;
use crate::state::Shared;

fn slot_error(status: axum::http::StatusCode, message: impl Into<String>) -> Response {
    let kind = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    (
        status,
        axum::Json(
            json!({"error": {"code": status.as_u16(), "message": message.into(), "type": kind}}),
        ),
    )
        .into_response()
}

/// `POST /slots/{id}?action=save|restore` (spec S12f).
pub(crate) async fn slot_action(
    State(s): State<Shared>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<String>,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    use axum::http::StatusCode;
    authorized(&headers, &s)?;
    let Some(dir) = s.config.slot_save_path.clone() else {
        return Ok(slot_error(
            StatusCode::NOT_IMPLEMENTED,
            "slot save/restore is disabled (set server.slot_save_path in the config)",
        ));
    };
    if id != "0" {
        return Ok(slot_error(
            StatusCode::BAD_REQUEST,
            "this server has one slot: 0",
        ));
    }
    let action = q.get("action").map_or("", String::as_str);
    if action != "save" && action != "restore" {
        return Ok(slot_error(
            StatusCode::BAD_REQUEST,
            "action must be save or restore",
        ));
    }
    let body: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let Some(name) = body.get("filename").and_then(Value::as_str) else {
        return Ok(slot_error(
            StatusCode::BAD_REQUEST,
            "filename must be a non-empty string",
        ));
    };
    if let Some(why) = slots::filename_problem(name) {
        return Ok(slot_error(
            StatusCode::BAD_REQUEST,
            format!("filename {why}"),
        ));
    }
    let path = dir.join(name);
    if action == "restore" {
        match std::fs::symlink_metadata(&path) {
            Ok(m) if m.is_file() => {}
            _ => {
                return Ok(slot_error(
                    StatusCode::NOT_FOUND,
                    format!("no saved session named {name}"),
                ));
            }
        }
    } else if let Err(e) = std::fs::create_dir_all(&dir) {
        return Ok(slot_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("cannot use the slot directory: {e}"),
        ));
    }
    // wait for a running request, like any other generation
    let ticket = Ticket::new(&s.metrics);
    let guard = s.fifo.clone().lock_owned().await;
    ticket.start_unobserved();
    let engine = s.engine.clone();
    let started = std::time::Instant::now();
    let save = action == "save";
    let res = tokio::task::spawn_blocking(move || {
        let _guard = guard;
        if save {
            engine.slot_save(&path)
        } else {
            engine.slot_restore(&path)
        }
    })
    .await
    .map_err(|e| ApiError::server(e.to_string()))?;
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    s.metrics
        .slot_op(save, res.is_ok(), res.as_ref().map_or(0, |i| i.tokens));
    Ok(match res {
        Ok(info) if save => axum::Json(json!({"id_slot": 0, "filename": name, "n_saved": info.tokens, "n_written": info.bytes, "timings": {"save_ms": ms}})).into_response(),
        Ok(info) => axum::Json(json!({"id_slot": 0, "filename": name, "n_restored": info.tokens, "n_read": info.bytes, "timings": {"restore_ms": ms}})).into_response(),
        Err(engine::SlotFail::Unsupported(m)) => slot_error(StatusCode::NOT_IMPLEMENTED, m),
        Err(engine::SlotFail::Refused(m)) => slot_error(StatusCode::BAD_REQUEST, m),
        Err(engine::SlotFail::Failed(m)) => slot_error(StatusCode::SERVICE_UNAVAILABLE, m),
    })
}
