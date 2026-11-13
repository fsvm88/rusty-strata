use axum::http::HeaderMap;

use crate::error::ApiError;

use crate::state::AppState;

pub(crate) fn authorized(headers: &HeaderMap, state: &AppState) -> Result<(), ApiError> {
    let Some(key) = &state.config.api_key else {
        return Ok(());
    };
    // an empty key (a config or CLI mistake) must never authorize an empty header: refuse every request instead
    if key.trim().is_empty() {
        return Err(ApiError::unauthorized());
    }
    let given = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.get(..7)
                .filter(|p| p.eq_ignore_ascii_case("bearer "))
                .map(|_| v[7..].trim())
        })
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()));
    // constant-time comparison of the bytes
    let ok = given.is_some_and(|g| {
        g.len() == key.len()
            && g.bytes()
                .zip(key.bytes())
                .fold(0u8, |a, (x, y)| a | (x ^ y))
                == 0
    });
    if ok {
        Ok(())
    } else {
        Err(ApiError::unauthorized())
    }
}
