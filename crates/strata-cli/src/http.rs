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
    use super::{MAX_BODY_BYTES, read_capped};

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
