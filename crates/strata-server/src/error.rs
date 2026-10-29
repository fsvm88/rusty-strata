//! API errors in the OpenAI-style envelope `{"error": {"type", "message"}}` (spec S12-R014).

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;

/// An error returned to the client.
#[derive(Debug, Clone)]
pub struct ApiError {
    /// HTTP status.
    pub status: StatusCode,
    /// Machine-readable type.
    pub kind: &'static str,
    /// Human-readable message.
    pub message: String,
}

impl ApiError {
    /// 400 `invalid_request_error`.
    #[must_use]
    pub fn invalid(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            kind: "invalid_request_error",
            message: message.into(),
        }
    }
    /// 401 `authentication_error`.
    #[must_use]
    pub fn unauthorized() -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            kind: "authentication_error",
            message: "missing or wrong API key".into(),
        }
    }
    /// 404.
    #[must_use]
    pub fn not_found() -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            kind: "not_found_error",
            message: "not found".into(),
        }
    }
    /// 503 `server_error`.
    #[must_use]
    pub fn server(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            kind: "server_error",
            message: message.into(),
        }
    }
    /// 502 `structured_output_failed` (spec S12e-R009).
    #[must_use]
    pub fn structured(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_GATEWAY,
            kind: "structured_output_failed",
            message: message.into(),
        }
    }
    /// The JSON body.
    #[must_use]
    pub fn body(&self) -> serde_json::Value {
        if self.kind == "structured_output_failed" {
            return json!({"error": {"type": self.kind, "code": self.kind, "message": self.message}});
        }
        json!({"error": {"type": self.kind, "message": self.message}})
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body())).into_response()
    }
}
