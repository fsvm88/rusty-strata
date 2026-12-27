//! S16-R004: resumable, verified downloads against a local HTTP server.
#![allow(missing_docs)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};
use strata_cli::download::{DownloadError, Pull, pull};

#[derive(Default)]
struct Behaviour {
    ignore_range: bool,
    /// Bytes to send on the first response before the connection is dropped.
    cut_first_after: Option<usize>,
    status: Option<u16>,
    /// Sent as the `ETag` of every response.
    etag: Option<&'static str>,
    /// Answer a mismatching `If-Range` with the whole file (a conforming server); `false` ignores the header.
    honor_if_range: bool,
    /// Answer a range that starts exactly at the end of the file with a 416 (the "already whole" answer).
    refuse_complete_range: bool,
    /// Send no `Content-Length` (an HTTP/1.0-style close-delimited body).
    omit_length: bool,
    /// Answer a range with a short chunk and `Content-Range: bytes START-END/*` (no total).
    omit_total: bool,
    /// Bytes sent in a 206 body when `omit_total` is set.
    chunk: Option<usize>,
    /// Answer every request with a 302 to this address.
    redirect: Option<&'static str>,
}

struct Server {
    url: String,
    ranges: Arc<Mutex<Vec<Option<String>>>>,
    if_ranges: Arc<Mutex<Vec<Option<String>>>>,
}

fn serve(data: Vec<u8>, b: Behaviour) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/models/tiny.gguf", listener.local_addr().unwrap());
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let if_ranges = Arc::new(Mutex::new(Vec::new()));
    let seen = ranges.clone();
    let seen_if = if_ranges.clone();
    std::thread::spawn(move || {
        let mut first = true;
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut range = None;
            let mut if_range = None;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                let lower = line.to_ascii_lowercase();
                if let Some(v) = lower.strip_prefix("range:") {
                    range = Some(v.trim().to_owned());
                } else if let Some(v) = lower.strip_prefix("if-range:") {
                    if_range = Some(v.trim().to_owned());
                }
            }
            seen.lock().unwrap().push(range.clone());
            seen_if.lock().unwrap().push(if_range.clone());
            if let Some(target) = b.redirect {
                let _ = write!(
                    stream,
                    "HTTP/1.1 302 Found\r\nlocation: {target}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                );
                continue;
            }
            if let Some(code) = b.status {
                let _ = write!(
                    stream,
                    "HTTP/1.1 {code} Err\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                );
                continue;
            }
            let changed = match (&if_range, b.etag) {
                (Some(v), Some(e)) => v != e,
                _ => false,
            };
            // a conforming server returns the whole (new) file when If-Range does not match
            let start = if changed && b.honor_if_range {
                0
            } else {
                match (&range, b.ignore_range) {
                    (Some(r), false) => r
                        .trim_start_matches("bytes=")
                        .trim_end_matches('-')
                        .parse::<usize>()
                        .unwrap_or(0),
                    _ => 0,
                }
            };
            let etag = b.etag.map_or(String::new(), |e| format!("etag: {e}\r\n"));
            if b.refuse_complete_range && start == data.len() {
                let _ = write!(
                    stream,
                    "HTTP/1.1 416 Range Not Satisfiable\r\ncontent-range: bytes */{}\r\n{etag}content-length: 0\r\nconnection: close\r\n\r\n",
                    data.len()
                );
                continue;
            }
            let end = if b.omit_total {
                (start + b.chunk.unwrap_or(0)).min(data.len())
            } else {
                data.len()
            };
            let body = &data[start..end];
            let length = if b.omit_length {
                String::new()
            } else {
                format!("content-length: {}\r\n", body.len())
            };
            let head = if start > 0 {
                let total = if b.omit_total {
                    "*".to_owned()
                } else {
                    data.len().to_string()
                };
                format!(
                    "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes {start}-{}/{total}\r\n{length}connection: close\r\n\r\n",
                    end.saturating_sub(1),
                )
            } else {
                format!("HTTP/1.1 200 OK\r\n{length}connection: close\r\n\r\n")
            };
            let head = head.replacen("content-length", &format!("{etag}content-length"), 1);
            let _ = stream.write_all(head.as_bytes());
            let send = if first {
                b.cut_first_after.unwrap_or(body.len()).min(body.len())
            } else {
                body.len()
            };
            first = false;
            let _ = stream.write_all(&body[..send]);
            let _ = stream.flush();
            // dropping the stream with a short body is the "connection lost" case
            let mut sink = [0u8; 1];
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(5)));
            let _ = reader.read(&mut sink);
        }
    });
    Server {
        url,
        ranges,
        if_ranges,
    }
}

fn data() -> Vec<u8> {
    (0..300_000u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect()
}

fn hex(d: &[u8]) -> String {
    Sha256::digest(d)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn pull_to(
    dir: &std::path::Path,
    url: &str,
    sha: Option<&str>,
) -> Result<std::path::PathBuf, DownloadError> {
    pull(
        &Pull {
            url,
            dir,
            file_name: None,
            sha256: sha,
            reserve_bytes: 0,
            expected_size: None,
        },
        &mut |_, _| {},
    )
}

// covers S16-R004
#[test]
fn downloads_verifies_and_leaves_no_partial() {
    let d = data();
    let s = serve(d.clone(), Behaviour::default());
    let dir = tempfile::tempdir().unwrap();
    let mut last = (0, None);
    let path = pull(
        &Pull {
            url: &s.url,
            dir: dir.path(),
            file_name: None,
            sha256: Some(&hex(&d).to_uppercase()),
            reserve_bytes: 0,
            expected_size: None,
        },
        &mut |done, total| last = (done, total),
    )
    .unwrap();
    assert_eq!(path, dir.path().join("tiny.gguf"));
    assert_eq!(std::fs::read(&path).unwrap(), d);
    assert_eq!(
        last,
        (d.len() as u64, Some(d.len() as u64)),
        "progress reaches the end"
    );
    assert!(!dir.path().join("tiny.gguf.partial").exists());
    // a second pull never overwrites
    assert!(matches!(
        pull_to(dir.path(), &s.url, None),
        Err(DownloadError::Exists(_))
    ));
}

// covers S16-R004
#[test]
fn an_interrupted_download_resumes_with_a_range_request() {
    let d = data();
    let s = serve(
        d.clone(),
        Behaviour {
            cut_first_after: Some(100_000),
            etag: Some("\"v1\""),
            ..Behaviour::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let err = pull_to(dir.path(), &s.url, None).unwrap_err();
    assert!(
        matches!(err, DownloadError::Truncated { got: 100_000, .. }),
        "{err}"
    );
    assert_eq!(
        std::fs::metadata(dir.path().join("tiny.gguf.partial"))
            .unwrap()
            .len(),
        100_000
    );
    assert_eq!(
        std::fs::read(dir.path().join("tiny.gguf.partial.meta")).unwrap(),
        b"\"v1\"",
        "the validator of the partial file is recorded"
    );
    let path = pull_to(dir.path(), &s.url, Some(&hex(&d))).unwrap();
    assert_eq!(std::fs::read(path).unwrap(), d);
    assert_eq!(
        s.ranges.lock().unwrap().as_slice(),
        &[None, Some("bytes=100000-".to_owned())]
    );
    assert_eq!(
        s.if_ranges.lock().unwrap().as_slice(),
        &[None, Some("\"v1\"".to_owned())],
        "the resume names the validator of the bytes it already has"
    );
    assert!(!dir.path().join("tiny.gguf.partial.meta").exists());
}

// covers S16-R004
#[test]
fn a_size_mismatch_removes_the_partial_and_the_meta() {
    // the path every catalog pull takes: `expected_size` comes from the catalog entry
    let d = data();
    let s = serve(d.clone(), Behaviour::default());
    let dir = tempfile::tempdir().unwrap();
    let err = pull(
        &Pull {
            url: &s.url,
            dir: dir.path(),
            file_name: None,
            sha256: None,
            reserve_bytes: 0,
            expected_size: Some(d.len() as u64 + 1),
        },
        &mut |_, _| {},
    )
    .unwrap_err();
    assert!(matches!(err, DownloadError::Size { .. }), "{err}");
    assert!(!dir.path().join("tiny.gguf").exists());
    assert!(!dir.path().join("tiny.gguf.partial").exists());
    assert!(!dir.path().join("tiny.gguf.partial.meta").exists());
}

// covers S16-R004
#[test]
fn a_206_without_a_total_is_unverified() {
    // `Content-Length` of a partial response is not the file size: a short chunk used to be accepted as complete
    let d = data();
    let s = serve(
        d.clone(),
        Behaviour {
            omit_total: true,
            chunk: Some(1000),
            ..Behaviour::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("tiny.gguf.partial"), &d[..5000]).unwrap();
    let err = pull_to(dir.path(), &s.url, None).unwrap_err();
    assert!(
        matches!(err, DownloadError::Unverified { got: 6000 }),
        "{err}"
    );
    assert!(!dir.path().join("tiny.gguf").exists());
    assert!(dir.path().join("tiny.gguf.partial").exists());
}

// covers S16-R004
#[test]
fn a_resume_after_the_remote_file_changed_restarts_from_zero() {
    let old = data();
    let new: Vec<u8> = old.iter().rev().copied().collect();
    let first = serve(
        old,
        Behaviour {
            cut_first_after: Some(100_000),
            etag: Some("\"v1\""),
            ..Behaviour::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    assert!(pull_to(dir.path(), &first.url, None).is_err());
    // a new version of the same URL: its If-Range answer is the whole file
    let second = serve(
        new.clone(),
        Behaviour {
            etag: Some("\"v2\""),
            honor_if_range: true,
            ..Behaviour::default()
        },
    );
    let path = pull_to(dir.path(), &second.url, Some(&hex(&new))).unwrap();
    assert_eq!(
        std::fs::read(&path).unwrap(),
        new,
        "no old bytes are stitched into the new file"
    );
    assert_eq!(
        second.if_ranges.lock().unwrap()[0].as_deref(),
        Some("\"v1\""),
        "the changed file was noticed through If-Range"
    );
    assert!(!dir.path().join("tiny.gguf.partial.meta").exists());
}

// covers S16-R004
#[test]
fn a_server_that_ignores_if_range_cannot_stitch_two_versions() {
    let old = data();
    let new: Vec<u8> = old.iter().rev().copied().collect();
    let first = serve(
        old,
        Behaviour {
            cut_first_after: Some(100_000),
            etag: Some("\"v1\""),
            ..Behaviour::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    assert!(pull_to(dir.path(), &first.url, None).is_err());
    // a 206 on the old range but with the new file's validator
    let second = serve(
        new.clone(),
        Behaviour {
            etag: Some("\"v2\""),
            ..Behaviour::default()
        },
    );
    let path = pull_to(dir.path(), &second.url, Some(&hex(&new))).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), new);
    let ranges = second.ranges.lock().unwrap().clone();
    assert_eq!(
        ranges,
        vec![Some("bytes=100000-".to_owned()), None],
        "the mismatching partial is dropped and the file fetched again"
    );
}

// covers S16-R004
#[test]
fn a_complete_partial_with_a_changed_validator_is_not_accepted_on_416() {
    let old = data();
    let new: Vec<u8> = old.iter().rev().copied().collect();
    assert_eq!(old.len(), new.len());
    let dir = tempfile::tempdir().unwrap();
    // a partial that happens to have the whole old file, and the validator it came from
    std::fs::write(dir.path().join("tiny.gguf.partial"), &old).unwrap();
    std::fs::write(dir.path().join("tiny.gguf.partial.meta"), b"\"v1\"").unwrap();
    // the server ignores If-Range and answers the complete range with 416 and the new validator; the size is unchanged
    let s = serve(
        new.clone(),
        Behaviour {
            etag: Some("\"v2\""),
            refuse_complete_range: true,
            ..Behaviour::default()
        },
    );
    let path = pull_to(dir.path(), &s.url, Some(&hex(&new))).unwrap();
    assert_eq!(
        std::fs::read(&path).unwrap(),
        new,
        "the old bytes must not be accepted as the new file"
    );
    assert_eq!(
        s.ranges.lock().unwrap().as_slice(),
        &[Some(format!("bytes={}-", old.len())), None],
        "the mismatching partial is dropped and the file fetched again"
    );
}

// covers S16-R004
#[test]
fn a_complete_partial_without_a_validator_is_not_trusted_on_416() {
    let new = data();
    // the partial is a complete file of the same length from another version, with its `.partial.meta` lost
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("tiny.gguf.partial"), vec![0x5a; new.len()]).unwrap();
    let s = serve(
        new.clone(),
        Behaviour {
            refuse_complete_range: true,
            ..Behaviour::default()
        },
    );
    // no sha256/expected_size: an equal `Content-Range` length alone used to certify the old bytes
    let path = pull_to(dir.path(), &s.url, None).unwrap();
    assert_eq!(
        std::fs::read(&path).unwrap(),
        new,
        "the server's file is downloaded again, not the stale partial"
    );
    // the server did see the initial range request and then the full one
    let ranges = s.ranges.lock().unwrap();
    assert_eq!(
        ranges.first().cloned().flatten(),
        Some(format!("bytes={}-", new.len()))
    );
    assert!(ranges.iter().any(|r| r.is_none()), "{ranges:?}");
}

// covers S16-R004
#[test]
fn a_server_that_ignores_range_restarts_cleanly() {
    let d = data();
    let s = serve(
        d.clone(),
        Behaviour {
            ignore_range: true,
            cut_first_after: Some(50_000),
            ..Behaviour::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    assert!(pull_to(dir.path(), &s.url, None).is_err());
    let path = pull_to(dir.path(), &s.url, Some(&hex(&d))).unwrap();
    assert_eq!(
        std::fs::read(path).unwrap(),
        d,
        "no duplicated or missing bytes"
    );
}

// covers S16-R004
#[test]
fn a_no_space_restart_keeps_the_partial() {
    let s = serve(
        data(),
        Behaviour {
            ignore_range: true,
            ..Behaviour::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let partial = dir.path().join("tiny.gguf.partial");
    std::fs::write(&partial, vec![7u8; 50_000]).unwrap();
    let r = pull(
        &Pull {
            url: &s.url,
            dir: dir.path(),
            file_name: None,
            sha256: None,
            reserve_bytes: u64::MAX / 2,
            expected_size: None,
        },
        &mut |_, _| {},
    );
    assert!(matches!(r, Err(DownloadError::NoSpace { .. })), "{r:?}");
    assert_eq!(
        std::fs::metadata(&partial).unwrap().len(),
        50_000,
        "the resumable bytes were not thrown away before the space check"
    );
}

// covers S16-R004
#[test]
fn a_wrong_hash_deletes_the_download() {
    let d = data();
    let s = serve(d, Behaviour::default());
    let dir = tempfile::tempdir().unwrap();
    let err = pull_to(dir.path(), &s.url, Some(&"0".repeat(64))).unwrap_err();
    assert!(matches!(err, DownloadError::Hash { .. }), "{err}");
    assert!(!dir.path().join("tiny.gguf").exists());
    assert!(!dir.path().join("tiny.gguf.partial").exists());
}

// covers S16-R004
#[test]
fn a_close_delimited_body_without_a_checksum_is_refused_before_it_is_written() {
    let d = data();
    let s = serve(
        d.clone(),
        Behaviour {
            omit_length: true,
            ..Behaviour::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let err = pull_to(dir.path(), &s.url, None).unwrap_err();
    assert!(matches!(err, DownloadError::Unverified { got: 0 }), "{err}");
    assert!(
        !dir.path().join("tiny.gguf").exists(),
        "not called downloaded"
    );
    let partial = dir.path().join("tiny.gguf.partial");
    assert!(partial.exists(), "the partial file is opened up front");
    assert_eq!(
        std::fs::metadata(&partial).unwrap().len(),
        0,
        "nothing was written before the refusal"
    );
    // the same body with a digest is verifiable and completes
    let path = pull_to(dir.path(), &s.url, Some(&hex(&d))).unwrap();
    assert_eq!(std::fs::read(path).unwrap(), d);
}

// covers S16-R004
#[test]
fn a_close_delimited_body_with_a_catalog_size_is_bounded_and_completes() {
    let d = data();
    let s = serve(
        d.clone(),
        Behaviour {
            omit_length: true,
            ..Behaviour::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let path = pull(
        &Pull {
            url: &s.url,
            dir: dir.path(),
            file_name: None,
            sha256: None,
            reserve_bytes: 0,
            expected_size: Some(d.len() as u64),
        },
        &mut |_, _| {},
    )
    .unwrap();
    assert_eq!(std::fs::read(path).unwrap(), d);
}

// covers S16-R004
#[test]
fn a_redirect_to_a_non_local_host_is_refused_and_not_followed() {
    let d = data();
    let s = serve(
        d,
        Behaviour {
            redirect: Some("http://example.com/models/tiny.gguf"),
            ..Behaviour::default()
        },
    );
    let dir = tempfile::tempdir().unwrap();
    let err = pull_to(dir.path(), &s.url, None).unwrap_err();
    assert!(matches!(err, DownloadError::BadUrl(_)), "{err}");
    assert!(err.to_string().contains("refused a redirect"), "{err}");
    // one request only: the forbidden target was never contacted
    assert_eq!(s.ranges.lock().unwrap().len(), 1);
}

// covers S16-R004
#[test]
fn a_digest_that_no_file_can_have_is_refused_before_the_download() {
    let d = data();
    let s = serve(d.clone(), Behaviour::default());
    let good = hex(&d);
    let prefixed = format!("sha256:{good}");
    let short = &good[1..];
    let long = format!("{good}0");
    let not_hex = format!("g{}", &good[1..]);
    for bad in ["", short, &long, &not_hex, &prefixed] {
        let dir = tempfile::tempdir().unwrap();
        let e = pull_to(dir.path(), &s.url, Some(bad)).unwrap_err();
        assert!(matches!(e, DownloadError::BadHash(_)), "{bad:?}: {e}");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "{bad:?}");
    }
    let dir = tempfile::tempdir().unwrap();
    pull_to(dir.path(), &s.url, Some(&format!(" {good}\n"))).unwrap();
}

// covers S16-R004
#[test]
fn unsafe_requests_are_refused_before_any_network_use() {
    let dir = tempfile::tempdir().unwrap();
    let bad_url = |u: &str| matches!(pull_to(dir.path(), u, None), Err(DownloadError::BadUrl(_)));
    assert!(
        bad_url("http://example.com/a.gguf"),
        "plain http only to this computer"
    );
    assert!(bad_url("ftp://example.com/a.gguf"));
    assert!(bad_url("not a url"));
    for name in [
        "../escape.gguf",
        "a/b.gguf",
        ".hidden.gguf",
        "model.bin",
        "",
    ] {
        let r = pull(
            &Pull {
                url: "http://127.0.0.1:9/x.gguf",
                dir: dir.path(),
                file_name: Some(name),
                sha256: None,
                reserve_bytes: 0,
                expected_size: None,
            },
            &mut |_, _| {},
        );
        assert!(
            matches!(r, Err(DownloadError::BadName(_))),
            "{name:?}: {r:?}"
        );
    }
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        0,
        "nothing was created"
    );
}

// covers S16-R004
#[test]
#[allow(unsafe_code)] // flock(2) on a descriptor this test owns
fn space_server_errors_and_concurrent_writers_are_reported() {
    let d = data();
    let s = serve(d.clone(), Behaviour::default());
    let dir = tempfile::tempdir().unwrap();
    let r = pull(
        &Pull {
            url: &s.url,
            dir: dir.path(),
            file_name: None,
            sha256: None,
            reserve_bytes: u64::MAX / 2,
            expected_size: None,
        },
        &mut |_, _| {},
    );
    assert!(matches!(r, Err(DownloadError::NoSpace { .. })), "{r:?}");
    assert!(!dir.path().join("tiny.gguf").exists());
    // another process holds the partial file
    let holder = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(dir.path().join("tiny.gguf.partial"))
        .unwrap();
    assert_eq!(
        // SAFETY: valid descriptor; flock has no memory effects.
        unsafe {
            libc::flock(
                std::os::fd::AsRawFd::as_raw_fd(&holder),
                libc::LOCK_EX | libc::LOCK_NB,
            )
        },
        0
    );
    assert!(matches!(
        pull_to(dir.path(), &s.url, None),
        Err(DownloadError::Locked(_))
    ));
    drop(holder);
    let missing = serve(
        vec![],
        Behaviour {
            status: Some(404),
            ..Behaviour::default()
        },
    );
    let dir2 = tempfile::tempdir().unwrap();
    assert!(matches!(
        pull_to(dir2.path(), &missing.url, None),
        Err(DownloadError::Status(404))
    ));
}
