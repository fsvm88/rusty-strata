//! The always-on router trace of a serving engine (`STRATA_ROUTE_TRACE=DIR`, ADR 0044).
//!
//! Unlike the activation dump ([`crate::actdump`], a developer tool that refuses the paths it does not cover), the
//! trace is meant to stay on for weeks under a live service: it records **only routing** (which experts each layer
//! chose for each token and with what gate weight), it never fails a request (any I/O error disables the trace and is
//! reported once), and it stops at a size cap instead of filling the disk.
//!
//! Files are `DIR/route-<unix seconds>-<n>.bin` (one per model load, a new one every [`FILE_LIMIT`] bytes). Layout, all
//! little endian, no compatibility promise beyond the magic's version digit:
//!
//! * header, 24 bytes: magic `STRATRC1`, `u16 n_layer`, `u16 used`, `u16 n_expert`, `u16 reserved`, `u64 unix seconds`;
//! * token record, 13 bytes: `u8 0xFF`, `u32 seq`, `u32 pos`, `u32 token`: one per token row, written before that
//!   row's layer records. `seq` counts the sequences of this process (it steps when a row does not continue the
//!   previous one, so a reset, a new prompt or a rollback starts a new `seq`);
//! * layer record, `5 + 4 * used` bytes: `u8 layer`, `u32 pos`, `used x u16 expert id`, `used x u16 gate weight (f16)`.
//!
//! A prompt chunk writes its token records first and then the layer records layer by layer, so a reader joins layer
//! records to token records on `(seq, pos)`; a `pos` that repeats inside one `seq` (speculation, rollback) belongs to
//! the latest token record.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use strata_gguf::{f16_to_f32, f32_to_f16};

/// The file magic (version 1).
pub const MAGIC: &[u8; 8] = b"STRATRC1";
/// The header length.
pub const HEADER_LEN: usize = 24;
/// The tag byte of a token record (a layer record starts with its layer, always below this).
pub const TOKEN_TAG: u8 = 0xFF;
/// A new file starts after this many bytes.
pub const FILE_LIMIT: u64 = 1 << 30;
/// How often the buffer is flushed to the file at the latest (checked when a token record is written).
pub const FLUSH_EVERY: Duration = Duration::from_secs(5);

/// The writer: held by the engine for the life of a model. Every method is infallible by design.
#[derive(Debug)]
pub struct TraceWriter {
    dir: PathBuf,
    n_layer: u16,
    used: u16,
    n_expert: u16,
    cap_bytes: u64,
    /// Bytes under `dir` at open plus everything written since.
    total: u64,
    file_no: u32,
    file_bytes: u64,
    out: Option<BufWriter<File>>,
    seq: u32,
    next_pos: u32,
    last_flush: Instant,
    /// Set once the trace has stopped (an I/O error or the cap); nothing more is written.
    dead: bool,
    scratch: Vec<u8>,
}

impl TraceWriter {
    /// Opens the trace in `dir` (created if missing). `cap_bytes` bounds the bytes under `dir`, including earlier runs.
    ///
    /// # Errors
    /// The I/O error as text, or a shape that does not fit the format; the caller reports it and runs without a trace.
    pub fn open(
        dir: &Path,
        n_layer: usize,
        used: usize,
        n_expert: usize,
        cap_bytes: u64,
    ) -> Result<Self, String> {
        let io = |e: std::io::Error| format!("{}: {e}", dir.display());
        if n_layer == 0 || n_layer >= usize::from(TOKEN_TAG) || used == 0 {
            return Err(format!("route trace: {n_layer} layers, {used} used"));
        }
        let (Ok(n_layer), Ok(used), Ok(n_expert)) = (
            u16::try_from(n_layer),
            u16::try_from(used),
            u16::try_from(n_expert),
        ) else {
            return Err("route trace: a shape does not fit 16 bits".into());
        };
        std::fs::create_dir_all(dir).map_err(io)?;
        let mut total = 0u64;
        for e in std::fs::read_dir(dir).map_err(io)?.flatten() {
            if let Ok(m) = e.metadata()
                && m.is_file()
            {
                total += m.len();
            }
        }
        let mut w = Self {
            dir: dir.to_owned(),
            n_layer,
            used,
            n_expert,
            cap_bytes,
            total,
            file_no: 0,
            file_bytes: 0,
            out: None,
            seq: 0,
            next_pos: 0,
            last_flush: Instant::now(),
            dead: false,
            scratch: Vec::with_capacity(5 + 4 * usize::from(used)),
        };
        w.start_file().map_err(io)?;
        Ok(w)
    }

    fn start_file(&mut self) -> std::io::Result<()> {
        if let Some(mut o) = self.out.take() {
            o.flush()?;
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let start = now;
        if self.total + HEADER_LEN as u64 > self.cap_bytes {
            return Err(std::io::Error::other("size cap reached"));
        }
        // another trace that began in the same second has the same names: take the next free one, never its file
        let file = loop {
            let path = self.dir.join(format!("route-{start}-{}.bin", self.file_no));
            self.file_no += 1;
            match File::create_new(path) {
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                file => break file?,
            }
        };
        let mut f = BufWriter::with_capacity(1 << 20, file);
        let mut h = Vec::with_capacity(HEADER_LEN);
        h.extend_from_slice(MAGIC);
        h.extend_from_slice(&self.n_layer.to_le_bytes());
        h.extend_from_slice(&self.used.to_le_bytes());
        h.extend_from_slice(&self.n_expert.to_le_bytes());
        h.extend_from_slice(&0u16.to_le_bytes());
        h.extend_from_slice(&now.to_le_bytes());
        f.write_all(&h)?;
        self.file_bytes = h.len() as u64;
        self.total += h.len() as u64;
        self.out = Some(f);
        Ok(())
    }

    /// Whether the trace is still recording.
    #[must_use]
    pub fn alive(&self) -> bool {
        !self.dead
    }

    /// Experts per token per layer this trace expects.
    #[must_use]
    pub fn used(&self) -> usize {
        usize::from(self.used)
    }

    fn fail(&mut self, why: &str) {
        if !self.dead {
            tracing::warn!(
                target: "strata::device",
                "route trace in {} stopped: {why} ({} bytes written)",
                self.dir.display(),
                self.total
            );
        }
        self.dead = true;
        if let Some(mut o) = self.out.take() {
            let _ = o.flush();
        }
    }

    fn put(&mut self, bytes: &[u8]) {
        if self.dead {
            return;
        }
        let n = bytes.len() as u64;
        if self.total + n > self.cap_bytes {
            self.fail("size cap reached");
            return;
        }
        if self.file_bytes + n > FILE_LIMIT
            && let Err(e) = self.start_file()
        {
            self.fail(&e.to_string());
            return;
        }
        let Some(o) = self.out.as_mut() else { return };
        if let Err(e) = o.write_all(bytes) {
            self.fail(&e.to_string());
            return;
        }
        self.file_bytes += n;
        self.total += n;
    }

    /// The token rows `tokens` of a step starting at position `pos0`: one token record each. Call before the rows'
    /// layer records.
    pub fn begin_rows(&mut self, pos0: usize, tokens: &[u32]) {
        if self.dead {
            return;
        }
        let pos0 = u32::try_from(pos0).unwrap_or(u32::MAX);
        if pos0 == 0 || pos0 != self.next_pos {
            self.seq = self.seq.wrapping_add(1);
        }
        let mut buf = Vec::with_capacity(13 * tokens.len());
        for (i, &t) in tokens.iter().enumerate() {
            buf.push(TOKEN_TAG);
            buf.extend_from_slice(&self.seq.to_le_bytes());
            buf.extend_from_slice(&pos0.wrapping_add(i as u32).to_le_bytes());
            buf.extend_from_slice(&t.to_le_bytes());
        }
        self.next_pos = pos0.wrapping_add(tokens.len() as u32);
        self.put(&buf);
        if self.last_flush.elapsed() >= FLUSH_EVERY {
            self.flush();
        }
    }

    /// The router output of one layer for `n` rows (`ids` and `wts` hold `n * used` values, row-major) at positions
    /// `pos0..pos0 + n`.
    pub fn layer_rows(&mut self, layer: usize, pos0: usize, ids: &[i32], wts: &[f32]) {
        let used = usize::from(self.used);
        if self.dead || layer >= usize::from(self.n_layer) {
            return;
        }
        if ids.len() != wts.len() || ids.is_empty() || !ids.len().is_multiple_of(used) {
            self.fail("router output of an unexpected size");
            return;
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        for (r, (i, w)) in ids.chunks(used).zip(wts.chunks(used)).enumerate() {
            scratch.clear();
            scratch.push(layer as u8);
            scratch.extend_from_slice(&((pos0 + r) as u32).to_le_bytes());
            for &x in i {
                scratch.extend_from_slice(&(x as u16).to_le_bytes());
            }
            for &x in w {
                scratch.extend_from_slice(&f32_to_f16(x).to_le_bytes());
            }
            self.put(&scratch);
        }
        self.scratch = scratch;
    }

    /// Flushes the buffer to the file.
    pub fn flush(&mut self) {
        self.last_flush = Instant::now();
        if let Some(o) = self.out.as_mut()
            && let Err(e) = o.flush()
        {
            self.fail(&e.to_string());
        }
    }
}

impl Drop for TraceWriter {
    fn drop(&mut self) {
        if let Some(o) = self.out.as_mut() {
            let _ = o.flush();
        }
    }
}

/// One record of a trace file.
#[derive(Debug, Clone, PartialEq)]
pub enum Rec {
    /// A token row.
    Token {
        /// The sequence counter.
        seq: u32,
        /// The position.
        pos: u32,
        /// The token id.
        token: u32,
    },
    /// One layer's choice for one row.
    Layer {
        /// The layer.
        layer: u8,
        /// The position.
        pos: u32,
        /// The selected experts.
        ids: Vec<u16>,
        /// Their gate weights (read back from f16).
        wts: Vec<f32>,
    },
}

/// A parsed trace file.
#[derive(Debug, Clone, PartialEq)]
pub struct Trace {
    /// Layers.
    pub n_layer: u16,
    /// Experts per token per layer.
    pub used: u16,
    /// Routed experts per layer.
    pub n_expert: u16,
    /// The unix time the file started.
    pub start: u64,
    /// The records, in file order.
    pub recs: Vec<Rec>,
}

/// Reads a whole trace file. A truncated last record (a killed process) is dropped, not an error.
///
/// # Errors
/// A message for a missing file, a bad magic or an unknown tag.
pub fn read(path: &Path) -> Result<Trace, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < HEADER_LEN || &b[..8] != MAGIC {
        return Err(format!("{}: not a route trace (bad magic)", path.display()));
    }
    let u16_at = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let used = usize::from(u16_at(10));
    let mut t = Trace {
        n_layer: u16_at(8),
        used: u16_at(10),
        n_expert: u16_at(12),
        start: (0..8).fold(0u64, |a, k| a | u64::from(b[16 + k]) << (8 * k)),
        recs: Vec::new(),
    };
    let mut o = HEADER_LEN;
    while o < b.len() {
        if b[o] == TOKEN_TAG {
            if o + 13 > b.len() {
                break;
            }
            t.recs.push(Rec::Token {
                seq: u32_at(o + 1),
                pos: u32_at(o + 5),
                token: u32_at(o + 9),
            });
            o += 13;
        } else {
            let len = 5 + 4 * used;
            if o + len > b.len() {
                break;
            }
            let ids = (0..used).map(|k| u16_at(o + 5 + 2 * k)).collect();
            let wts = (0..used)
                .map(|k| f16_to_f32(u16_at(o + 5 + 2 * used + 2 * k)))
                .collect();
            t.recs.push(Rec::Layer {
                layer: b[o],
                pos: u32_at(o + 1),
                ids,
                wts,
            });
            o += len;
        }
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("strata-routetrace-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn files(d: &Path) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(d)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        v.sort();
        v
    }

    // covers S27-R001
    #[test]
    fn traces_of_the_same_second_do_not_overwrite_each_other() {
        let d = tmp("same-second");
        // more than one second's worth of tries, so that some share theirs
        let open: Vec<_> = (0..5)
            .map(|_| TraceWriter::open(&d, 3, 2, 512, 1 << 20).unwrap())
            .collect();
        drop(open);
        assert_eq!(files(&d).len(), 5);
    }

    // covers S27-R001
    #[test]
    fn the_header_counts_towards_the_cap() {
        let d = tmp("header-cap");
        let header = HEADER_LEN as u64;
        assert!(TraceWriter::open(&d, 3, 2, 512, header - 1).is_err());
        assert!(files(&d).is_empty());
        assert!(TraceWriter::open(&d, 3, 2, 512, header).is_ok());
        assert_eq!(files(&d).len(), 1);
    }

    #[test]
    fn round_trip_tokens_layers_and_sequences() {
        let d = tmp("rt");
        let mut w = TraceWriter::open(&d, 3, 2, 512, 1 << 20).unwrap();
        // a 2-row chunk, then one more token (continues), then a restart at 0 (new seq)
        w.begin_rows(0, &[10, 11]);
        for l in 0..3 {
            w.layer_rows(l, 0, &[1, 2, 3, 4], &[0.5, 0.25, 0.75, 0.125]);
        }
        w.begin_rows(2, &[12]);
        w.layer_rows(0, 2, &[7, 8], &[1.0, 0.5]);
        w.begin_rows(0, &[99]);
        w.flush();
        drop(w);
        let f = files(&d);
        assert_eq!(f.len(), 1);
        let t = read(&f[0]).unwrap();
        assert_eq!((t.n_layer, t.used, t.n_expert), (3, 2, 512));
        let toks: Vec<(u32, u32, u32)> = t
            .recs
            .iter()
            .filter_map(|r| match r {
                Rec::Token { seq, pos, token } => Some((*seq, *pos, *token)),
                Rec::Layer { .. } => None,
            })
            .collect();
        assert_eq!(toks, [(1, 0, 10), (1, 1, 11), (1, 2, 12), (2, 0, 99)]);
        let layers: Vec<&Rec> = t
            .recs
            .iter()
            .filter(|r| matches!(r, Rec::Layer { .. }))
            .collect();
        assert_eq!(layers.len(), 3 * 2 + 1);
        assert_eq!(
            layers[1],
            &Rec::Layer {
                layer: 0,
                pos: 1,
                ids: vec![3, 4],
                wts: vec![0.75, 0.125]
            }
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn size_cap_stops_the_trace_without_failing() {
        let d = tmp("cap");
        let mut w = TraceWriter::open(&d, 1, 2, 8, (HEADER_LEN + 13 + 13 + 9) as u64).unwrap();
        w.begin_rows(0, &[1]);
        w.layer_rows(0, 0, &[1, 2], &[0.5, 0.5]); // 13 bytes: fits
        assert!(w.alive());
        w.begin_rows(1, &[2]); // 13 more: over the cap
        assert!(!w.alive());
        w.layer_rows(0, 1, &[1, 2], &[0.5, 0.5]); // ignored
        drop(w);
        let t = read(&files(&d)[0]).unwrap();
        assert_eq!(t.recs.len(), 2); // token + layer, nothing after the cap
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn earlier_runs_count_against_the_cap() {
        let d = tmp("prior");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("old.bin"), vec![0u8; 1000]).unwrap();
        let mut w = TraceWriter::open(&d, 1, 2, 8, 1000 + HEADER_LEN as u64 + 5).unwrap();
        w.begin_rows(0, &[1]); // 13 bytes: over
        assert!(!w.alive());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn bad_shapes_and_sizes_do_not_panic() {
        let d = tmp("bad");
        assert!(TraceWriter::open(&d, 0, 2, 8, 1 << 20).is_err());
        assert!(TraceWriter::open(&d, 255, 2, 8, 1 << 20).is_err());
        assert!(TraceWriter::open(&d, 4, 0, 8, 1 << 20).is_err());
        let mut w = TraceWriter::open(&d, 4, 2, 8, 1 << 20).unwrap();
        w.layer_rows(9, 0, &[1, 2], &[0.5, 0.5]); // layer out of range: ignored
        assert!(w.alive());
        w.layer_rows(0, 0, &[1, 2, 3], &[0.5, 0.5, 0.5]); // not a multiple of used
        assert!(!w.alive());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_truncated_tail_is_dropped() {
        let d = tmp("trunc");
        let mut w = TraceWriter::open(&d, 1, 2, 8, 1 << 20).unwrap();
        w.begin_rows(0, &[5]);
        w.layer_rows(0, 0, &[1, 2], &[0.5, 0.5]);
        w.flush();
        drop(w);
        let p = files(&d)[0].clone();
        let mut b = std::fs::read(&p).unwrap();
        b.extend_from_slice(&[0, 1, 0, 0]); // half a layer record
        std::fs::write(&p, b).unwrap();
        assert_eq!(read(&p).unwrap().recs.len(), 2);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn rejects_a_foreign_file() {
        let d = tmp("magic");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("x.bin"), vec![1u8; 64]).unwrap();
        assert!(read(&d.join("x.bin")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
