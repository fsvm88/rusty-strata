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
}

struct Server {
    url: String,
    ranges: Arc<Mutex<Vec<Option<String>>>>,
}

fn serve(data: Vec<u8>, b: Behaviour) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/models/tiny.gguf", listener.local_addr().unwrap());
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let seen = ranges.clone();
    std::thread::spawn(move || {
        let mut first = true;
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut range = None;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("range:") {
                    range = Some(v.trim().to_owned());
                }
            }
            seen.lock().unwrap().push(range.clone());
            if let Some(code) = b.status {
                let _ = write!(
                    stream,
                    "HTTP/1.1 {code} Err\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                );
                continue;
            }
            let start = match (&range, b.ignore_range) {
                (Some(r), false) => r
                    .trim_start_matches("bytes=")
                    .trim_end_matches('-')
                    .parse::<usize>()
                    .unwrap_or(0),
                _ => 0,
            };
            let body = &data[start..];
            let head = if start > 0 {
                format!(
                    "HTTP/1.1 206 Partial Content\r\ncontent-range: bytes {start}-{}/{}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    data.len() - 1,
                    data.len(),
                    body.len()
                )
            } else {
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                )
            };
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
    Server { url, ranges }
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
    let path = pull_to(dir.path(), &s.url, Some(&hex(&d))).unwrap();
    assert_eq!(std::fs::read(path).unwrap(), d);
    assert_eq!(
        s.ranges.lock().unwrap().as_slice(),
        &[None, Some("bytes=100000-".to_owned())]
    );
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
    // SAFETY: valid descriptor; flock has no memory effects.
    assert_eq!(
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
