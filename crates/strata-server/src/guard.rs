use axum::extract::State;
use axum::response::{IntoResponse, Response};

use crate::auth;
use crate::error::ApiError;

use crate::security;
use crate::state::Shared;

fn forbidden(message: String) -> Response {
    ApiError {
        status: axum::http::StatusCode::FORBIDDEN,
        kind: "forbidden",
        message,
    }
    .into_response()
}

fn is_control(path: &str) -> bool {
    matches!(
        path,
        "/load" | "/unload" | "/v1/load" | "/v1/unload" | "/config" | "/settings"
    ) || path.starts_with("/slots")
}

/// Request guard (spec S12h-R006..R008): Host check, Origin and content-type rules, CORS.
/// The one place every request passes (S23-R007): the debug event carries the method, path, status and seconds to the
/// response head (a stream's body continues after it). Never headers, bodies, prompts or keys.
pub(crate) async fn guard(
    State(s): State<Shared>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let (method, path) = (req.method().clone(), req.uri().path().to_owned());
    let began = std::time::Instant::now();
    let metrics = s.metrics.clone();
    let res = guard_checks(State(s), req, next).await;
    metrics.http(&path, res.status().as_u16());
    tracing::debug!(target: "strata::http", %method, path, status = res.status().as_u16(),
        seconds = (began.elapsed().as_secs_f64() * 1e3).round() / 1e3, "http request");
    res
}

async fn guard_checks(
    State(s): State<Shared>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    use axum::http::{Method, StatusCode, header};
    let h = req.headers();
    let host = h
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let origin = h
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let ctype = h
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();
    let preflight_headers = h
        .get("access-control-request-headers")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let (method, path) = (req.method().clone(), req.uri().path().to_owned());
    let keyed = s.config.api_key.is_some();
    let cfg = &s.config;
    let any_host = cfg.allowed_hosts.iter().any(|x| x == "*");
    if !keyed && !security::host_allowed(host.as_deref(), &s.host_names, any_host) {
        return forbidden(format!(
            "The Host header {:?} is not a name this server answers to (protection against DNS rebinding). \
             List it in allowed_hosts, or set an api_key (requests with a key skip this check).",
            host.unwrap_or_default()
        ));
    }
    let origins: Vec<String> = cfg
        .cors_origins
        .iter()
        .chain(&cfg.trusted_origins)
        .cloned()
        .collect();
    let cors_listed = origin.as_deref().is_some_and(|o| {
        cfg.cors_origins
            .iter()
            .any(|c| c == "*" || c == o.trim_end_matches('/'))
    });
    if method == Method::OPTIONS && path.starts_with("/v1/") {
        let mut b = Response::builder().status(StatusCode::NO_CONTENT);
        if let (true, Some(o)) = (cors_listed, origin.as_deref()) {
            b = b
                .header("access-control-allow-origin", o)
                .header("vary", "Origin")
                .header("access-control-allow-methods", "GET, POST, OPTIONS")
                .header(
                    "access-control-allow-headers",
                    preflight_headers.unwrap_or_else(|| {
                        "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta".into()
                    }),
                )
                .header("access-control-max-age", "600");
        }
        return b.body(axum::body::Body::empty()).unwrap_or_default();
    }
    let control = method == Method::POST && is_control(&path);
    let api = method == Method::POST && path.starts_with("/v1/") && !control;
    if (control || api)
        && !keyed
        && let Some(o) = origin.as_deref()
        && !security::origin_allowed(o, host.as_deref(), &s.host_names, &origins)
    {
        return forbidden(format!(
            "Pages from {o:?} may not use this server without an API key. Set an api_key, or list the origin in cors_origins."
        ));
    }
    let json_needed = control || (api && !keyed && origin.is_some());
    if json_needed && !ctype.starts_with("application/json") {
        return ApiError {
            status: StatusCode::UNSUPPORTED_MEDIA_TYPE,
            kind: "invalid_request_error",
            message: "send the request body as application/json".into(),
        }
        .into_response();
    }
    // The API key is checked *here*, before axum extracts any handler's `Bytes` body. The handlers keep their own
    // check (a direct call still refuses), but without this one an unauthenticated request made the server buffer the
    // whole body (up to MAX_BODY_BYTES, 512 MiB) before answering 401 (S12h-R006, S12h-R010).
    let public = matches!(
        path.as_str(),
        "/health" | "/api/health" | "/" | "/api-monitor"
    ) || path.starts_with("/web/")
        || path.starts_with("/fonts/");
    if !public && let Err(e) = auth::authorized(h, &s) {
        return e.into_response();
    }
    let mut res = next.run(req).await;
    if let (true, Some(o), true) = (cors_listed, origin.as_deref(), path.starts_with("/v1/"))
        && let Ok(v) = o.parse()
    {
        res.headers_mut().insert("access-control-allow-origin", v);
        res.headers_mut()
            .insert("vary", axum::http::HeaderValue::from_static("Origin"));
    }
    res
}
