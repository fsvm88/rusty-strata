//! Per-request performance records (spec S23-R019..R024): one JSON line per finished request, in the file that
//! `[metrics] file` names. Off unless configured.
//!
//! The request path only hands a finished [`Record`] to a bounded channel with `try_send`. One writer thread
//! serialises it, appends it and rotates the file by size. A full channel drops the record and counts it
//! ([`RequestLog::dropped`]). A bad path or a failed write warns once and never stops the server.
//!
//! The records carry measurements and identifiers only: never a prompt, an answer, reasoning, tool arguments or a
//! key (spec S15-R006, S23-R009).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use serde::Serialize;

/// Records waiting for the writer; a record that finds the queue full is dropped and counted (spec S23-R021).
pub const QUEUE: usize = 1024;
/// Default rotation size in MiB (spec S23-R019).
pub const DEFAULT_MAX_MIB: u64 = 100;
/// Default number of rotated copies (spec S23-R019).
pub const DEFAULT_KEEP: usize = 5;

/// Where and how the records are written (spec S23-R019).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestLogConfig {
    /// The records file (usually `metrics.jsonl`). Its parent directories are created.
    pub path: PathBuf,
    /// Rotate once appending a record would take the file past this many bytes (a record is never split).
    pub max_bytes: u64,
    /// Rotated copies kept: `<path>.1` is the newest, `<path>.<keep>` the oldest; 0 keeps none.
    pub keep: usize,
}

impl RequestLogConfig {
    /// The `[metrics]` section: `None` when `metrics.file` is unset or empty, which is the default (off).
    #[must_use]
    pub fn from_config(c: &strata_config::Config) -> Option<Self> {
        let path = c.metrics.file.as_deref().filter(|f| !f.is_empty())?;
        Some(Self {
            path: PathBuf::from(path),
            max_bytes: c
                .metrics
                .max_size_mib
                .unwrap_or(DEFAULT_MAX_MIB)
                .saturating_mul(1024 * 1024),
            keep: c
                .metrics
                .keep
                .map_or(DEFAULT_KEEP, |k| usize::try_from(k).unwrap_or(usize::MAX)),
        })
    }
}

/// One finished request (spec S23-R020). Each JSON key is the field name. A measurement the request did not produce
/// is left out, never written as zero: `device` and `layers_on_device` when unknown, the timings after the first
/// token when no token came, and `step_seconds` when no phase was wired.
///
/// Times are seconds rounded to microseconds. `queue_seconds` is the wait in the FIFO; `prefill_seconds` is engine
/// start to first token (the `strata:prefill_seconds` histogram); `ttft_seconds` is queue plus prefill; `decode_seconds`
/// is first token to the end; `total_seconds` is queue plus the whole request (the `strata:request_duration_seconds`
/// histogram). `prefill_tok_s` counts the uncached prompt tokens; `decode_tok_s` is (completion tokens - 1) over the
/// decode seconds, and is left out below two tokens.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Record {
    /// Epoch milliseconds (UTC) when the request ended.
    pub ts: u64,
    /// The server's request number, the `request_id` of the log events (not the `chatcmpl-...` id of the reply).
    pub request_id: u64,
    /// `openai`, `anthropic`, `responses` or `other`, from the path.
    pub api: &'static str,
    /// The request path, for example `/v1/chat/completions`.
    pub path: String,
    /// The model name the server serves.
    pub model: String,
    /// `cpu`, `gpu` or `hip`: the loaded engine's device, once known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<&'static str>,
    /// Layers on the device (the split point), when the backend reports one for this request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layers_on_device: Option<u64>,
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Generated tokens.
    pub completion_tokens: usize,
    /// Prompt tokens served from a cache (prefix, checkpoint or saved session).
    pub cached_tokens: usize,
    /// Seconds in the FIFO before the engine took the request.
    pub queue_seconds: f64,
    /// Engine start to first token; absent when no token came.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_seconds: Option<f64>,
    /// First token to the end; absent when no token came.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_seconds: Option<f64>,
    /// Queue wait plus the request's own time.
    pub total_seconds: f64,
    /// Queue wait plus prefill; absent when no token came.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttft_seconds: Option<f64>,
    /// Uncached prompt tokens per prefill second; absent without a first token or without uncached tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_tok_s: Option<f64>,
    /// Decode tokens per second; absent below two generated tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode_tok_s: Option<f64>,
    /// Draft tokens the drafter proposed (0 when the request did not draft).
    pub draft_proposed: usize,
    /// Draft tokens the decode loop kept.
    pub draft_accepted: usize,
    /// Tool calls delivered to the client.
    pub tool_calls: usize,
    /// `stop`, `length`, `tool_calls` or `error`, as the API reports it.
    pub finish_reason: String,
    /// `ok` (the generation ran to its end), `cancelled` (the client went away) or `error` (the engine failed).
    pub outcome: &'static str,
    /// Seconds per wired phase (`embed`, `layers_device`, `layers_cpu`, `head`, `sample`, `forward`); absent when
    /// none was measured.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub step_seconds: BTreeMap<&'static str, f64>,
}

/// The writer handle the server keeps: [`RequestLog::submit`] never blocks.
pub struct RequestLog {
    tx: Option<SyncSender<Record>>,
    writer: Option<std::thread::JoinHandle<()>>,
    dropped: AtomicU64,
    warned: AtomicBool,
}

impl RequestLog {
    /// Opens the file (creating its directory) and starts the writer thread.
    ///
    /// # Errors
    /// A message naming the path when the directory or the file cannot be used; the caller warns and runs without
    /// records (spec S23-R023).
    pub fn start(cfg: &RequestLogConfig) -> Result<Self, String> {
        let sink = Sink::open(cfg)?;
        let (tx, rx) = sync_channel(QUEUE);
        let writer = std::thread::Builder::new()
            .name("strata-request-log".into())
            .spawn(move || write_records(&rx, sink))
            .map_err(|e| {
                format!(
                    "metrics.file {}: cannot start the writer: {e}",
                    cfg.path.display()
                )
            })?;
        let mut log = Self::with_sender(tx);
        log.writer = Some(writer);
        Ok(log)
    }

    fn with_sender(tx: SyncSender<Record>) -> Self {
        Self {
            tx: Some(tx),
            writer: None,
            dropped: AtomicU64::new(0),
            warned: AtomicBool::new(false),
        }
    }

    /// Hands a finished record to the writer. A full queue (or a stopped writer) drops it and counts the drop; the
    /// first drop warns (spec S23-R021).
    pub fn submit(&self, rec: Record) {
        if self.tx.as_ref().is_none_or(|tx| tx.try_send(rec).is_err()) {
            let n = self.dropped.fetch_add(1, Ordering::Relaxed) + 1;
            if !self.warned.swap(true, Ordering::Relaxed) {
                tracing::warn!(target: "strata::request", dropped = n,
                    "the request record queue is full; records are dropped (metrics.file)");
            }
        }
    }

    /// Records dropped so far because the queue was full.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// How long dropping the handle waits for the writer to drain the queue.
const DRAIN_WAIT: std::time::Duration = std::time::Duration::from_secs(3);

impl Drop for RequestLog {
    /// Closes the queue and waits (bounded) for the writer to write what is queued, so a normal shutdown loses no
    /// record. A writer that does not finish in time is left behind.
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(h) = self.writer.take() {
            let deadline = std::time::Instant::now() + DRAIN_WAIT;
            while !h.is_finished() && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if h.is_finished() {
                let _ = h.join();
            }
        }
    }
}

/// The writer thread's loop: one record at a time, until every handle is gone.
fn write_records(rx: &Receiver<Record>, mut sink: Sink) {
    while let Ok(rec) = rx.recv() {
        sink.write(&rec);
    }
}

/// The open file, its size and the rotation state; owned by the writer thread.
struct Sink {
    path: PathBuf,
    file: Option<File>,
    size: u64,
    max_bytes: u64,
    keep: usize,
    warned: bool,
}

impl Sink {
    fn open(cfg: &RequestLogConfig) -> Result<Self, String> {
        if let Some(dir) = cfg.path.parent().filter(|d| !d.as_os_str().is_empty()) {
            fs::create_dir_all(dir).map_err(|e| {
                format!(
                    "metrics.file {}: cannot create {}: {e}; request records are off",
                    cfg.path.display(),
                    dir.display()
                )
            })?;
        }
        let (file, size) = open_append(&cfg.path).map_err(|e| {
            format!(
                "metrics.file {}: {e}; request records are off",
                cfg.path.display()
            )
        })?;
        Ok(Self {
            path: cfg.path.clone(),
            file: Some(file),
            size,
            max_bytes: cfg.max_bytes,
            keep: cfg.keep,
            warned: false,
        })
    }

    /// Appends one record as one line, rotating first when the line would take the file past its limit.
    fn write(&mut self, rec: &Record) {
        let mut line = match serde_json::to_vec(rec) {
            Ok(l) => l,
            Err(e) => return self.warn(format!("a request record was not written: {e}")),
        };
        line.push(b'\n');
        let n = line.len() as u64;
        // a single record larger than the limit is still written, into a fresh file
        if self.size > 0 && self.size + n > self.max_bytes {
            self.rotate();
        }
        if self.file.is_none() {
            match open_append(&self.path) {
                Ok((f, size)) => (self.file, self.size) = (Some(f), size),
                Err(e) => return self.warn(format!("metrics.file {}: {e}", self.path.display())),
            }
        }
        let result = match self.file.as_mut() {
            Some(file) => file.write_all(&line).and_then(|()| file.flush()),
            None => return,
        };
        match result {
            Ok(()) => self.size += n,
            Err(e) => {
                self.file = None;
                self.warn(format!(
                    "metrics.file {}: write failed: {e}",
                    self.path.display()
                ));
            }
        }
    }

    /// Shifts `<path>.1..<path>.(keep-1)` up one, moves the file to `.1` and reopens an empty one. With `keep` 0 the
    /// file is removed instead.
    fn rotate(&mut self) {
        self.file = None;
        if self.keep == 0 {
            if let Err(e) = fs::remove_file(&self.path) {
                self.warn(format!(
                    "metrics.file {}: rotating: {e}",
                    self.path.display()
                ));
            }
        } else {
            let _ = fs::remove_file(numbered(&self.path, self.keep));
            for i in (1..self.keep).rev() {
                let _ = fs::rename(numbered(&self.path, i), numbered(&self.path, i + 1));
            }
            if let Err(e) = fs::rename(&self.path, numbered(&self.path, 1)) {
                self.warn(format!(
                    "metrics.file {}: rotating: {e}",
                    self.path.display()
                ));
            }
        }
        // reopen whatever is at the path now, so the size is the file's own
        match open_append(&self.path) {
            Ok((f, size)) => (self.file, self.size) = (Some(f), size),
            Err(e) => self.warn(format!("metrics.file {}: {e}", self.path.display())),
        }
    }

    /// Warns once per writer; later failures are silent so a broken disk cannot flood the log.
    fn warn(&mut self, msg: String) {
        if !self.warned {
            self.warned = true;
            tracing::warn!(target: "strata::request", "{msg}");
        }
    }
}

fn open_append(path: &Path) -> std::io::Result<(File, u64)> {
    let file = OpenOptions::new().create(true).append(true).open(path)?;
    let len = file.metadata()?.len();
    Ok((file, len))
}

/// `<path>.<i>`, the name of a rotated copy.
fn numbered(path: &Path, i: usize) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{i}"));
    PathBuf::from(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn record(id: u64) -> Record {
        Record {
            ts: 1,
            request_id: id,
            api: "openai",
            path: "/v1/chat/completions".into(),
            model: "m".into(),
            device: None,
            layers_on_device: None,
            prompt_tokens: 3,
            completion_tokens: 2,
            cached_tokens: 0,
            queue_seconds: 0.0,
            prefill_seconds: None,
            decode_seconds: None,
            total_seconds: 0.5,
            ttft_seconds: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            draft_proposed: 0,
            draft_accepted: 0,
            tool_calls: 0,
            finish_reason: "stop".into(),
            outcome: "ok",
            step_seconds: BTreeMap::new(),
        }
    }

    // covers S23-R020
    #[test]
    fn a_record_has_the_fields_and_omits_the_unmeasured() {
        let v = serde_json::to_value(record(7)).unwrap();
        for key in [
            "ts",
            "request_id",
            "api",
            "path",
            "model",
            "prompt_tokens",
            "completion_tokens",
            "cached_tokens",
            "queue_seconds",
            "total_seconds",
            "draft_proposed",
            "draft_accepted",
            "tool_calls",
            "finish_reason",
            "outcome",
        ] {
            assert!(v.get(key).is_some(), "{key} missing: {v}");
        }
        assert_eq!(v["request_id"], 7);
        assert_eq!(v["outcome"], "ok");
        for key in [
            "device",
            "layers_on_device",
            "prefill_seconds",
            "decode_seconds",
            "ttft_seconds",
            "prefill_tok_s",
            "decode_tok_s",
            "step_seconds",
        ] {
            assert!(v.get(key).is_none(), "{key} must be absent: {v}");
        }
        let mut full = record(8);
        full.device = Some("cpu");
        full.step_seconds.insert("forward", 0.25);
        full.decode_tok_s = Some(12.5);
        let v = serde_json::to_value(full).unwrap();
        assert_eq!(v["device"], "cpu");
        assert_eq!(v["step_seconds"]["forward"], 0.25);
        assert_eq!(v["decode_tok_s"], 12.5);
    }

    // covers S23-R022
    #[test]
    fn the_file_rotates_by_size_and_keeps_the_configured_copies() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("sub/metrics.jsonl");
        let line = serde_json::to_vec(&record(0)).unwrap().len() as u64 + 1;
        let cfg = RequestLogConfig {
            path: path.clone(),
            max_bytes: line * 2 + 1, // two records fit, the third rotates
            keep: 2,
        };
        let mut sink = Sink::open(&cfg).unwrap();
        for id in 1..=7 {
            sink.write(&record(id));
        }
        drop(sink);
        let ids = |p: &Path| -> Vec<u64> {
            std::fs::read_to_string(p)
                .unwrap()
                .lines()
                .map(|l| {
                    serde_json::from_str::<Value>(l).unwrap()["request_id"]
                        .as_u64()
                        .unwrap()
                })
                .collect()
        };
        // 7 records: current holds 7, .1 holds 5-6, .2 holds 3-4, and 1-2 were removed (keep = 2)
        assert_eq!(ids(&path), vec![7]);
        assert_eq!(ids(&numbered(&path, 1)), vec![5, 6]);
        assert_eq!(ids(&numbered(&path, 2)), vec![3, 4]);
        assert!(!numbered(&path, 3).exists());
        assert!(std::fs::metadata(&path).unwrap().len() <= cfg.max_bytes);
    }

    // covers S23-R022
    #[test]
    fn keep_zero_keeps_no_rotated_copy() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("metrics.jsonl");
        let cfg = RequestLogConfig {
            path: path.clone(),
            max_bytes: 1,
            keep: 0,
        };
        let mut sink = Sink::open(&cfg).unwrap();
        sink.write(&record(1));
        sink.write(&record(2));
        drop(sink);
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 1);
        assert!(!numbered(&path, 1).exists());
    }

    // covers S23-R021
    #[test]
    fn a_full_queue_drops_the_record_and_counts_it() {
        let (tx, rx) = sync_channel(1);
        let log = RequestLog::with_sender(tx);
        log.submit(record(1));
        assert_eq!(log.dropped(), 0);
        log.submit(record(2));
        log.submit(record(3));
        assert_eq!(log.dropped(), 2);
        // the record that fit is the one the writer gets
        assert_eq!(rx.try_recv().unwrap().request_id, 1);
        assert!(rx.try_recv().is_err());
    }

    // covers S23-R021
    #[test]
    fn dropping_the_handle_drains_the_queue() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("metrics.jsonl");
        let cfg = RequestLogConfig {
            path: path.clone(),
            max_bytes: 1 << 20,
            keep: 1,
        };
        let log = RequestLog::start(&cfg).unwrap();
        for i in 0..200 {
            log.submit(record(i));
        }
        assert_eq!(log.dropped(), 0);
        drop(log);
        assert_eq!(std::fs::read_to_string(&path).unwrap().lines().count(), 200);
    }

    // covers S23-R023
    #[test]
    fn a_bad_path_is_reported_not_fatal() {
        let d = tempfile::tempdir().unwrap();
        let blocker = d.path().join("blocker");
        std::fs::write(&blocker, "x").unwrap();
        let cfg = RequestLogConfig {
            path: blocker.join("sub/metrics.jsonl"),
            max_bytes: 1024,
            keep: 1,
        };
        let err = RequestLog::start(&cfg).err().unwrap();
        assert!(err.contains("metrics.file") && err.contains("off"), "{err}");
    }
}
