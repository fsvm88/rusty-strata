//! Bounded HTTP body reads shared by the CLI's probes, monitors and connect checks.
//!
//! A local process can bind the port a probe asks about, and `connect --check` talks to whatever server the user
//! names: neither may make the CLI allocate an unbounded body. Every read goes through [`read_body`], which refuses a
//! body over [`MAX_BODY_BYTES`] instead of growing a `String` until the allocator gives up.

use std::io::Read;

/// Largest response body a CLI command reads. `/metrics`, `/status` and an answer with `max_tokens` 128 are far
/// below this; a multi-gigabyte "log line" or `/health` answer is not a Strata server's.
pub const MAX_BODY_BYTES: u64 = 8 << 20;

/// Reads a response body in full, refusing anything over [`MAX_BODY_BYTES`] and non-UTF-8 bytes.
///
/// # Errors
/// A plain sentence naming `what` on an I/O error, an oversized body or invalid UTF-8.
pub fn read_body(body: &mut ureq::Body, what: &str) -> Result<String, String> {
    read_capped(&mut body.as_reader()).map_err(|e| format!("{what}: {e}"))
}

/// Whether `host` names this computer (the only place a plain `http` URL may point).
pub fn is_local_host(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "[::1]" | "::1")
}

/// Whether a fetch may use `uri`: `https` anywhere, plain `http` only to this computer.
pub fn uri_allowed(uri: &ureq::http::Uri) -> bool {
    match uri.scheme_str() {
        Some("https") => true,
        Some("http") => uri.host().is_some_and(is_local_host),
        _ => false,
    }
}

/// Refuses a response whose redirect chain left the scheme policy of [`uri_allowed`]. An `https` address that answers
/// `302 Location: http://other-host/...` must not turn into a cleartext fetch the caller never approved.
///
/// Callers that follow redirects should enable `save_redirect_history(true)`, so every hop is checked; without it only
/// the final URI is known.
///
/// # Errors
/// A plain sentence naming `what` and the offending URI.
pub fn check_redirects(resp: &ureq::http::Response<ureq::Body>, what: &str) -> Result<(), String> {
    use ureq::ResponseExt;
    let bad = |u: &ureq::http::Uri| {
        format!(
            "{what}: refused a redirect to {u} (use https, or plain http only to this computer)"
        )
    };
    if let Some(history) = resp.get_redirect_history() {
        for uri in history {
            if !uri_allowed(uri) {
                return Err(bad(uri));
            }
        }
    } else if !uri_allowed(resp.get_uri()) {
        return Err(bad(resp.get_uri()));
    }
    Ok(())
}

fn read_capped(r: &mut impl Read) -> Result<String, String> {
    let mut buf = Vec::new();
    r.by_ref()
        .take(MAX_BODY_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())?;
    if buf.len() as u64 > MAX_BODY_BYTES {
        return Err(format!(
            "the answer is larger than {} MiB",
            MAX_BODY_BYTES >> 20
        ));
    }
    String::from_utf8(buf).map_err(|_| "the answer is not UTF-8".to_owned())
}

#[cfg(test)]
mod tests {
    use super::{MAX_BODY_BYTES, is_local_host, read_capped, uri_allowed};

    #[test]
    fn only_https_or_local_http_is_allowed() {
        let allowed = |s: &str| {
            let uri: ureq::http::Uri = s.parse().unwrap_or_else(|e| panic!("{s}: {e}"));
            uri_allowed(&uri)
        };
        assert!(allowed("https://example.com/x.gguf"));
        assert!(allowed("http://127.0.0.1:1234/x.gguf"));
        assert!(allowed("http://localhost/x.gguf"));
        assert!(allowed("http://[::1]:9000/x.gguf"));
        assert!(!allowed("http://example.com/x.gguf"));
        assert!(!allowed("ftp://example.com/x.gguf"));
        assert!(is_local_host("localhost"));
        assert!(!is_local_host("localhost.example.com"));
    }

    #[test]
    fn a_body_at_or_below_the_cap_is_read_and_a_larger_one_is_refused() {
        let mut ok = std::io::Cursor::new(vec![b'x'; 1024]);
        assert_eq!(read_capped(&mut ok).unwrap().len(), 1024);
        let mut edge = std::io::Cursor::new(vec![b'x'; MAX_BODY_BYTES as usize]);
        assert_eq!(
            read_capped(&mut edge).unwrap().len(),
            MAX_BODY_BYTES as usize
        );
        let mut big = std::io::Cursor::new(vec![b'x'; MAX_BODY_BYTES as usize + 1]);
        let e = read_capped(&mut big).expect_err("over the cap");
        assert!(e.contains("8 MiB"), "{e}");
        let mut bad = std::io::Cursor::new(vec![0xff, 0xfe]);
        assert!(read_capped(&mut bad).unwrap_err().contains("UTF-8"));
    }

    #[test]
    fn the_cap_is_eight_mebibytes() {
        assert_eq!(MAX_BODY_BYTES, 8 * 1024 * 1024);
    }
}
