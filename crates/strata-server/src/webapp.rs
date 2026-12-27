//! The built-in web app (spec S21): the unmodified upstream HTML/CSS/JS/SVG and font assets embedded in the binary,
//! the lookup tables the static routes serve from, and the `/settings` shared sampling defaults.
//!
//! The files under `crates/strata-server/web/` are third-party assets copied unchanged from upstream Strata (MIT,
//! copyright Niko1221 and the Strata contributors; the font is under the SIL OFL): see `web/NOTICE.md` and
//! ADR 0017. Do not edit them.

use serde_json::{Map, Value, json};

use crate::error::ApiError;
use crate::sampling_limits::{SHARED_TEMPERATURE, TOP_K, TOP_P};

/// One embedded asset.
pub struct File {
    /// The file's bytes, exactly as in `crates/strata-server/web/`.
    pub bytes: &'static [u8],
    /// The `Content-Type` its route answers with.
    pub content_type: &'static str,
}

/// The content type of the two HTML pages.
const HTML: &str = "text/html; charset=utf-8";
/// The content type of the stylesheets.
const CSS: &str = "text/css; charset=utf-8";
/// The content type of the scripts.
const JS: &str = "text/javascript; charset=utf-8";

/// `index.html`: what `GET /` serves (spec S21-R002).
pub const INDEX: File = File {
    bytes: include_bytes!("../web/index.html"),
    content_type: HTML,
};

/// `monitor.html`: what `GET /api-monitor` serves when `server.api_monitor` is on (spec S21-R005).
pub const MONITOR: File = File {
    bytes: include_bytes!("../web/monitor.html"),
    content_type: HTML,
};

/// The file behind `GET /web/<name>` (spec S21-R003), or `None` for any other name. Exactly the six files
/// `index.html` and `monitor.html` use; the name whitelist is why a traversal or an unexpected file can never be
/// served (upstream filters by extension and reads from a directory instead).
#[must_use]
pub fn web_file(name: &str) -> Option<File> {
    let (bytes, content_type): (&'static [u8], &'static str) = match name {
        "app.css" => (include_bytes!("../web/app.css"), CSS),
        "app.js" => (include_bytes!("../web/app.js"), JS),
        "components.css" => (include_bytes!("../web/components.css"), CSS),
        "monitor.js" => (include_bytes!("../web/monitor.js"), JS),
        "sprite.svg" => (include_bytes!("../web/sprite.svg"), "image/svg+xml"),
        "tokens.css" => (include_bytes!("../web/tokens.css"), CSS),
        _ => return None,
    };
    Some(File {
        bytes,
        content_type,
    })
}

/// The file behind `GET /fonts/<name>` (spec S21-R004), or `None`. Upstream serves any `.woff2` in the directory;
/// only the two Outfit files exist (`OFL.txt` is not served, upstream included).
#[must_use]
pub fn font_file(name: &str) -> Option<File> {
    let bytes: &'static [u8] = match name {
        "outfit-latin-ext-wght.woff2" => include_bytes!("../web/fonts/outfit-latin-ext-wght.woff2"),
        "outfit-latin-wght.woff2" => include_bytes!("../web/fonts/outfit-latin-wght.woff2"),
        _ => return None,
    };
    Some(File {
        bytes,
        content_type: "font/woff2",
    })
}

/// Cleans the `defaults` object of `POST /settings` (spec S21-R009): only the keys upstream knows, each
/// range-checked; `null` or `""` values are dropped; a number key gets its numeric type. `null` clears.
///
/// # Errors
/// 400 `invalid_request_error` naming the bad key (upstream's wording).
pub fn clean_shared_defaults(d: &Value) -> Result<Map<String, Value>, ApiError> {
    if d.is_null() {
        return Ok(Map::new());
    }
    let Value::Object(items) = d else {
        return Err(ApiError::invalid("defaults must be an object"));
    };
    let mut out = Map::new();
    for (key, value) in items {
        if value.is_null() || value.as_str() == Some("") {
            continue;
        }
        match key.as_str() {
            "reasoning_effort" => match value.as_str() {
                Some(s @ ("none" | "low" | "medium" | "high")) => {
                    out.insert(key.clone(), json!(s));
                }
                _ => {
                    return Err(ApiError::invalid(
                        "reasoning_effort: none, low, medium or high",
                    ));
                }
            },
            "temperature" | "top_p" => {
                let limit = if key == "top_p" {
                    &TOP_P
                } else {
                    &SHARED_TEMPERATURE
                };
                match value.as_f64().filter(|v| (limit.fits)(*v)) {
                    Some(v) => {
                        out.insert(key.clone(), json!(v));
                    }
                    None => return Err(ApiError::invalid(format!("{key}: {}", limit.allowed))),
                }
            }
            "top_k" => match value.as_i64().filter(|k| (TOP_K.fits)(*k as f64)) {
                Some(k) => {
                    out.insert(key.clone(), json!(k));
                }
                None => return Err(ApiError::invalid(format!("top_k: {}", TOP_K.allowed))),
            },
            "seed" | "max_tokens" => match value.as_i64().filter(|n| *n > 0) {
                Some(n) => {
                    out.insert(key.clone(), json!(n));
                }
                None => return Err(ApiError::invalid(format!("{key}: a positive integer"))),
            },
            "reasoning_budget_tokens" => match value.as_i64().filter(|n| *n >= 0) {
                Some(n) => {
                    out.insert(key.clone(), json!(n));
                }
                None => {
                    return Err(ApiError::invalid(
                        "reasoning_budget_tokens: a whole number of tokens (0: no budget)",
                    ));
                }
            },
            "experimental_speed_projection" => match value.as_bool() {
                Some(b) => {
                    out.insert(key.clone(), json!(b));
                }
                None => {
                    return Err(ApiError::invalid(
                        "experimental_speed_projection: true or false",
                    ));
                }
            },
            other => return Err(ApiError::invalid(format!("unknown setting {other:?}"))),
        }
    }
    Ok(out)
}
