use axum::extract::State;
use axum::response::{IntoResponse, Response};

use crate::error::ApiError;

use crate::state::Shared;
use crate::webapp;

/// `GET /`: the chat page (spec S21-R002).
pub(crate) async fn index_page() -> Response {
    serve_asset(webapp::INDEX, None)
}

/// `GET /api-monitor`: the monitor page, only when `server.api_monitor` is on (spec S21-R005).
pub(crate) async fn monitor_page(State(s): State<Shared>) -> Response {
    if !s.config.api_monitor {
        return ApiError::not_found().into_response();
    }
    serve_asset(webapp::MONITOR, None)
}

/// `GET /web/{name}`: the page's styles, scripts and icon sprite (spec S21-R003).
pub(crate) async fn web_asset(axum::extract::Path(name): axum::extract::Path<String>) -> Response {
    match webapp::web_file(&name) {
        Some(f) => serve_asset(f, Some("no-cache")),
        None => ApiError::not_found().into_response(),
    }
}

/// `GET /fonts/{name}`: the Outfit font files (spec S21-R004).
pub(crate) async fn font_asset(axum::extract::Path(name): axum::extract::Path<String>) -> Response {
    match webapp::font_file(&name) {
        Some(f) => serve_asset(f, Some("max-age=86400")),
        None => ApiError::not_found().into_response(),
    }
}

/// One embedded file as a response (spec S21): its exact bytes and content type, and `Cache-Control` when it has one.
fn serve_asset(f: webapp::File, cache: Option<&'static str>) -> Response {
    let mut res = Response::new(axum::body::Body::from(f.bytes));
    res.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static(f.content_type),
    );
    if let Some(cache) = cache {
        res.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            axum::http::HeaderValue::from_static(cache),
        );
    }
    res
}
