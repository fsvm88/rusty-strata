//! `strata models pull`: resumable, verified downloads of model files (spec S16-R004).
//!
//! Bytes go to `<name>.partial`, which is locked while written (`flock`, released if the process dies), resumed with
//! an HTTP `Range` request, checked against the expected size and sha256, and renamed into place only when complete.
//! The validator of the file the partial bytes came from (`ETag`, else `Last-Modified`) is kept in
//! `<name>.partial.meta`; a resume sends it as `If-Range` and refuses a 206 that carries another one, so two versions
//! of a file are never stitched together.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::http::{check_redirects, is_local_host};

/// What to download.
pub struct Pull<'a> {
    /// `https://...` (plain `http` only to this computer, for tests and local mirrors).
    pub url: &'a str,
    /// Directory the file goes to (created if missing).
    pub dir: &'a Path,
    /// File name (default: the last part of the URL path). Must end in `.gguf`.
    pub file_name: Option<&'a str>,
    /// Expected sha256 in hex; a mismatch deletes the download.
    pub sha256: Option<&'a str>,
    /// Free space to leave on the disk after the download.
    pub reserve_bytes: u64,
    /// Expected size in bytes; a different size deletes the download.
    pub expected_size: Option<u64>,
}

/// Why a download did not finish.
#[derive(Debug, thiserror::Error)]
pub enum DownloadError {
    /// The URL is not usable.
    #[error("{0}")]
    BadUrl(String),
    /// The file name is not safe or not a model file.
    #[error("{0}")]
    BadName(String),
    /// The expected digest is not a sha256 digest, so no download could match it.
    #[error("sha256 {0:?}: 64 hexadecimal digits are needed; nothing was downloaded")]
    BadHash(String),
    /// The final file is already there.
    #[error("{0} already exists; nothing was downloaded")]
    Exists(PathBuf),
    /// Another process is downloading the same file.
    #[error("{0} is being downloaded by another process")]
    Locked(PathBuf),
    /// Not enough room on the disk.
    #[error(
        "not enough disk space in {dir}: {need} bytes needed, {free} free (keeping {reserve} spare)"
    )]
    NoSpace {
        /// Target directory.
        dir: PathBuf,
        /// Bytes still to download.
        need: u64,
        /// Bytes free.
        free: u64,
        /// Spare bytes requested.
        reserve: u64,
    },
    /// The server answered with an error status.
    #[error("the server answered HTTP {0}")]
    Status(u16),
    /// The connection failed.
    #[error("download failed: {0}")]
    Http(String),
    /// The connection ended early; the part kept can be resumed by running the command again.
    #[error("the download stopped at {got} of {expected} bytes; run the command again to resume")]
    Truncated {
        /// Bytes on disk.
        got: u64,
        /// Bytes expected.
        expected: u64,
    },
    /// The finished file has another size than the catalog says; it was deleted.
    #[error("the file has {found} bytes but {expected} were expected; the download was deleted")]
    Size {
        /// Expected bytes.
        expected: u64,
        /// Bytes received.
        found: u64,
    },
    /// The file is not the one expected; it was deleted.
    #[error("sha256 mismatch: expected {expected}, got {found}; the download was deleted")]
    Hash {
        /// Expected digest.
        expected: String,
        /// Digest of the file.
        found: String,
    },
    /// The server declared no size and no checksum was given: a short body cannot be told from a complete file.
    #[error(
        "the server did not declare the file size and no checksum was given, so {got} bytes cannot be verified; \
         the bytes were kept as a partial file (pass --sha256, or use a catalog entry with a size)"
    )]
    Unverified {
        /// Bytes received.
        got: u64,
    },
    /// Disk error.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

/// Whether `name` is a plain, safe model file name (S16-R004): non-empty, no directory component, no traversal and a
/// `.gguf` suffix. The catalog's `file` is checked here before the MCP pull joins it to a directory.
///
/// # Errors
/// [`DownloadError::BadName`] naming the problem.
pub(crate) fn check_name(name: &str) -> Result<(), DownloadError> {
    let bad = |m: &str| Err(DownloadError::BadName(format!("file name {name:?}: {m}")));
    if name.is_empty() || name.starts_with('.') {
        return bad("must not be empty or start with a dot");
    }
    if name.contains(['/', '\\', '\0']) || name.contains("..") {
        return bad("must be a plain file name");
    }
    if !name.to_ascii_lowercase().ends_with(".gguf") {
        return bad("must end in .gguf");
    }
    Ok(())
}

/// Whether `digest` is written as a sha256 digest: 64 hexadecimal digits, nothing around them.
pub(crate) fn is_sha256_hex(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Free bytes on the file system holding `dir` (statvfs). `strata mcp` uses it to check a download's plan
/// (spec S22-R011).
///
/// # Errors
/// The path cannot be turned into a C string, or statvfs fails.
#[allow(unsafe_code)] // statvfs(3); see the SAFETY comments inside
pub fn free_space(dir: &Path) -> std::io::Result<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(dir.as_os_str().as_bytes())
        .map_err(|_| std::io::Error::other("path with a NUL"))?;
    // SAFETY: `c` is a valid NUL-terminated path and `st` is a properly sized, writable statvfs.
    let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: as above; statvfs only writes into `st`.
    if unsafe { libc::statvfs(c.as_ptr(), &raw mut st) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    #[allow(clippy::useless_conversion)] // the field types differ between platforms
    Ok(u64::from(st.f_bavail).saturating_mul(u64::from(st.f_frsize)))
}

#[allow(unsafe_code)] // flock(2); see the SAFETY comment inside
fn lock(f: &File) -> bool {
    // SAFETY: the descriptor is valid for the life of `f`; flock has no memory effects.
    unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) == 0 }
}

fn sha256_of(f: &mut File) -> std::io::Result<String> {
    f.seek(SeekFrom::Start(0))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// The validator of a response: a strong ETag, else `Last-Modified`. Only printable ASCII is kept, so the value can be
/// stored and sent back as a header without carrying control characters.
fn validator(header: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    let clean = |v: String| {
        (v.len() <= 256 && v.bytes().all(|b| b == b'\t' || (0x20..=0x7e).contains(&b))).then_some(v)
    };
    let etag = header("etag").filter(|e| !e.trim_start().starts_with("W/"));
    etag.and_then(clean)
        .or_else(|| header("last-modified").and_then(clean))
}

/// The validator stored beside a partial download, if any.
fn read_validator(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

/// Records (or clears) the validator beside the partial file, atomically.
fn write_validator(path: &Path, v: Option<&str>) -> std::io::Result<()> {
    match v {
        Some(v) => {
            let tmp = path.with_extension("tmp");
            std::fs::write(&tmp, v)?;
            std::fs::rename(&tmp, path)
        }
        None => match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        },
    }
}

/// `bytes START-END/TOTAL` or `bytes */TOTAL`: (start, total).
fn content_range(v: &str) -> Option<(Option<u64>, Option<u64>)> {
    let rest = v.trim().strip_prefix("bytes")?.trim();
    let (range, total) = rest.split_once('/')?;
    let start = range.split('-').next().and_then(|s| s.trim().parse().ok());
    Some((start, total.trim().parse().ok()))
}

/// Downloads `p.url`, resuming a `.partial` file when one exists. `progress(done, total)` is called as bytes
/// arrive (`total` is `None` when the server does not say). Returns the final path.
///
/// # Errors
/// [`DownloadError`]; after any error the `.partial` file is kept for resuming, except on a hash mismatch.
pub fn pull(
    p: &Pull<'_>,
    progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<PathBuf, DownloadError> {
    if let Some(h) = p.sha256.filter(|h| !is_sha256_hex(h.trim())) {
        return Err(DownloadError::BadHash(h.to_owned()));
    }
    let uri: ureq::http::Uri = p
        .url
        .parse()
        .map_err(|e| DownloadError::BadUrl(format!("{}: {e}", p.url)))?;
    let host = uri.host().unwrap_or_default();
    match uri.scheme_str() {
        Some("https") => {}
        Some("http") if is_local_host(host) => {}
        _ => {
            return Err(DownloadError::BadUrl(format!(
                "{}: use an https:// address (plain http only to this computer)",
                p.url
            )));
        }
    }
    let name = match p.file_name {
        Some(n) => n.to_owned(),
        None => uri.path().rsplit('/').next().unwrap_or_default().to_owned(),
    };
    check_name(&name)?;
    std::fs::create_dir_all(p.dir)?;
    let dest = p.dir.join(&name);
    if dest.exists() {
        return Err(DownloadError::Exists(dest));
    }
    let partial = p.dir.join(format!("{name}.partial"));
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&partial)?;
    if !lock(&file) {
        return Err(DownloadError::Locked(partial));
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        // no total budget (a model may be 200 GB on a slow link), but a server that accepts the connection and then
        // stalls must not hold the pull (and its flock) forever
        .timeout_global(None)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_recv_body(Some(Duration::from_secs(120)))
        // every hop is checked against the scheme policy, not only the URL the user gave
        .save_redirect_history(true)
        .build()
        .into();
    // The validator of the file the partial bytes came from (S16-R004). A resume asks with `If-Range`, and a 206 that
    // carries another one is refused, so two versions of a file are never stitched together.
    let meta = p.dir.join(format!("{name}.partial.meta"));
    let mut stored = read_validator(&meta);
    let mut have = file.metadata()?.len();
    let mut retried = false;
    let mut stale_retried = false;
    // `total` is the best guess for progress/preflight; `known` is the size the server actually stated, and only
    // that may certify the body complete (a `Content-Length` on a partial response is not the file size)
    let (total, known, done) = loop {
        let mut req = agent.get(p.url);
        if have > 0 {
            req = req.header("Range", format!("bytes={have}-"));
            if let Some(v) = &stored {
                req = req.header("If-Range", v.as_str());
            }
        }
        let resp = req.call().map_err(|e| DownloadError::Http(e.to_string()))?;
        check_redirects(&resp, "the download").map_err(DownloadError::BadUrl)?;
        let status = resp.status().as_u16();
        let header = |n: &str| {
            resp.headers()
                .get(n)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned)
        };
        let length: Option<u64> = header("content-length").and_then(|v| v.parse().ok());
        match status {
            206 => {
                let (start, total) = header("content-range")
                    .as_deref()
                    .and_then(content_range)
                    .unwrap_or_default();
                if start != Some(have) {
                    return Err(DownloadError::Http(
                        "the server resumed at the wrong place".into(),
                    ));
                }
                // a server that ignores `If-Range` still tells us which file this body belongs to
                let now = validator(&header);
                if stored.is_some() && now.as_deref() != stored.as_deref() {
                    if stale_retried {
                        return Err(DownloadError::Http(
                            "the server's file kept changing while resuming; try again later"
                                .into(),
                        ));
                    }
                    stale_retried = true;
                    have = 0;
                    stored = now;
                    write_validator(&meta, stored.as_deref())?;
                    file.set_len(0)?;
                    continue;
                }
                if stored.is_none() {
                    stored = now;
                    write_validator(&meta, stored.as_deref())?;
                }
                let known = total;
                let total = total
                    .or_else(|| length.map(|l| l.saturating_add(have)))
                    .or(p.expected_size);
                preflight(p, total, have)?;
                file.seek(SeekFrom::Start(have))?;
                let mut reader = resp.into_body().into_reader();
                break (
                    total,
                    known,
                    copy(&mut reader, &mut file, have, total, progress)?,
                );
            }
            200 => {
                // A close-delimited body (no `Content-Length`) with nothing to certify it is refused before a single
                // byte is written: reading it first only lets a hostile server fill the disk, and the file cannot be
                // published anyway. A catalog size or a digest is a bound/verification the caller supplied.
                if length.is_none() && p.expected_size.is_none() && p.sha256.is_none() {
                    return Err(DownloadError::Unverified { got: have });
                }
                // the server ignored the range (or there was none): start from the beginning. Check the space first:
                // emptying a long partial before a NoSpace error would throw away the progress for nothing.
                let total = length.or(p.expected_size);
                preflight(p, total, 0)?;
                stored = validator(&header);
                write_validator(&meta, stored.as_deref())?;
                file.set_len(0)?;
                file.seek(SeekFrom::Start(0))?;
                let mut reader = resp.into_body().into_reader();
                break (
                    total,
                    length,
                    copy(&mut reader, &mut file, 0, total, progress)?,
                );
            }
            416 if !retried => {
                // our part does not fit the file: it is either whole already or wrong
                let total = header("content-range")
                    .as_deref()
                    .and_then(content_range)
                    .and_then(|(_, t)| t);
                // A server that ignores If-Range can answer a changed file of the same length with 416 and a new
                // validator. Accepting the old bytes here would hand back the previous version as the new one.
                let now = validator(&header);
                if stored.is_some() && now.as_deref() != stored.as_deref() {
                    stored = now;
                    write_validator(&meta, stored.as_deref())?;
                    retried = true;
                    have = 0;
                    file.set_len(0)?;
                    continue;
                }
                // Only accept the "already whole" answer when the bytes are tied to the file the server has now: with
                // no stored validator (a lost `.partial.meta`, or a server that sends none) an equal length proves
                // nothing, and a replaced same-length file would be published as the new one.
                if total == Some(have) && stored.is_some() {
                    break (total, total, have);
                }
                // no validator: re-download from zero (the next 200 stores the server's validator, if any)
                retried = true;
                have = 0;
                file.set_len(0)?;
            }
            s => return Err(DownloadError::Status(s)),
        }
    };
    if let Some(t) = known
        && done != t
    {
        return Err(DownloadError::Truncated {
            got: done,
            expected: t,
        });
    }
    // A close-delimited body (or a partial response without a total) has no verified size: EOF looks the same whether
    // the file ended or the connection did. Without a size or digest the bytes cannot be verified, so this is an
    // error, not a "downloaded" model file.
    if known.is_none() && p.expected_size.is_none() && p.sha256.is_none() {
        return Err(DownloadError::Unverified { got: done });
    }
    file.flush()?;
    if let Some(expected) = p.expected_size
        && done != expected
    {
        drop(file);
        std::fs::remove_file(&partial)?;
        let _ = std::fs::remove_file(&meta);
        return Err(DownloadError::Size {
            expected,
            found: done,
        });
    }
    if let Some(expected) = p.sha256 {
        let found = sha256_of(&mut file)?;
        if !found.eq_ignore_ascii_case(expected.trim()) {
            drop(file);
            std::fs::remove_file(&partial)?;
            let _ = std::fs::remove_file(&meta);
            return Err(DownloadError::Hash {
                expected: expected.trim().to_ascii_lowercase(),
                found,
            });
        }
    }
    file.sync_all()?;
    std::fs::rename(&partial, &dest)?;
    let _ = std::fs::remove_file(&meta);
    File::open(p.dir)?.sync_all()?;
    progress(done, total);
    Ok(dest)
}

fn preflight(p: &Pull<'_>, total: Option<u64>, have: u64) -> Result<(), DownloadError> {
    let Some(total) = total else {
        return Ok(());
    };
    let need = total.saturating_sub(have);
    let free = free_space(p.dir)?;
    if free < need.saturating_add(p.reserve_bytes) {
        return Err(DownloadError::NoSpace {
            dir: p.dir.to_owned(),
            need,
            free,
            reserve: p.reserve_bytes,
        });
    }
    Ok(())
}

fn copy(
    reader: &mut impl Read,
    file: &mut impl Write,
    start: u64,
    total: Option<u64>,
    progress: &mut dyn FnMut(u64, Option<u64>),
) -> Result<u64, DownloadError> {
    let mut buf = vec![0u8; 1 << 16];
    let mut done = start;
    loop {
        // never write past the declared total: a server that ignores its own `Content-Length` must not grow the file
        // (or the disk) beyond what the caller approved
        let want = match total {
            Some(t) => (t.saturating_sub(done)).min(buf.len() as u64) as usize,
            None => buf.len(),
        };
        if want == 0 {
            break;
        }
        // a connection that drops mid-body is not a clean EOF. With a known length it is a resumable truncation (the
        // caller keeps `.partial`); without one it must be a hard error, or a short file could pass as complete.
        let n = match reader.read(&mut buf[..want]) {
            Ok(n) => n,
            Err(e) => {
                return Err(match total {
                    Some(t) if done < t => DownloadError::Truncated {
                        got: done,
                        expected: t,
                    },
                    _ => DownloadError::Http(format!("reading the download body failed: {e}")),
                });
            }
        };
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done = done
            .checked_add(n as u64)
            .ok_or_else(|| DownloadError::Http("the download is larger than u64 bytes".into()))?;
        progress(done, total);
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use std::io::{Cursor, ErrorKind};

    use super::*;

    #[test]
    fn copy_reports_progress_and_returns_the_final_offset() {
        let mut out = Vec::new();
        let mut seen = Vec::new();
        let done = copy(
            &mut Cursor::new(b"hello world"),
            &mut out,
            7,
            Some(18),
            &mut |n, total| seen.push((n, total)),
        )
        .unwrap();
        assert_eq!(done, 18);
        assert_eq!(out, b"hello world");
        assert_eq!(seen, vec![(18, Some(18))]);
    }

    #[test]
    fn copy_never_writes_past_the_declared_total() {
        // a hostile server that ignores its own Content-Length must not grow the file beyond the approved size
        let mut out = Vec::new();
        let mut seen = Vec::new();
        let done = copy(
            &mut Cursor::new(vec![7u8; 100]),
            &mut out,
            0,
            Some(10),
            &mut |n, total| seen.push((n, total)),
        )
        .unwrap();
        assert_eq!(done, 10);
        assert_eq!(out.len(), 10);
        assert_eq!(seen.last(), Some(&(10, Some(10))));

        // a total below the starting offset writes nothing (the caller reports the mismatch)
        let mut out = Vec::new();
        let done = copy(
            &mut Cursor::new(vec![7u8; 10]),
            &mut out,
            20,
            Some(10),
            &mut |_, _| {},
        )
        .unwrap();
        assert_eq!(done, 20);
        assert!(out.is_empty());
    }

    #[test]
    fn copy_propagates_a_mid_body_read_error_after_keeping_what_arrived() {
        struct Drops {
            sent: bool,
        }
        impl Read for Drops {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.sent {
                    return Err(std::io::Error::new(ErrorKind::ConnectionReset, "link down"));
                }
                self.sent = true;
                let n = buf.len().min(5);
                buf[..n].copy_from_slice(b"parti");
                Ok(n)
            }
        }

        let mut out = Vec::new();
        let mut seen = Vec::new();
        let err = copy(
            &mut Drops { sent: false },
            &mut out,
            0,
            None,
            &mut |n, total| seen.push((n, total)),
        )
        .unwrap_err();
        assert!(
            matches!(&err, DownloadError::Http(m) if m.contains("link down")),
            "{err}"
        );
        // the bytes already written stay available for a resume, and progress was reported only for them
        assert_eq!(out, b"parti");
        assert_eq!(seen, vec![(5, None)]);

        // with a known length the same drop is the resumable truncation the caller reports
        let mut out = Vec::new();
        let err = copy(
            &mut Drops { sent: false },
            &mut out,
            0,
            Some(10),
            &mut |_, _| {},
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                DownloadError::Truncated {
                    got: 5,
                    expected: 10
                }
            ),
            "{err}"
        );
        assert_eq!(out, b"parti");
    }
}
