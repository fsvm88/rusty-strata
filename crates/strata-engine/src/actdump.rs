//! The activation dump of the `strata actstat` analysis (developer tool, `ai-docs/research/ram-bandwidth.md`).
//!
//! A directory with four files, in the format of the retired HIP `qwen4exp` engine's `STRATA_DUMP_ACT=DIR` dump and read
//! back by `strata actstat` (the Vulkan engine does not write this dump yet):
//!
//! * `meta.txt`: `key value` lines (the shapes and the sampling stride; [`Meta`]).
//! * `route.bin`: one record per (layer, token), **every** token: `u8 layer, u32 pos, used x u16 expert id,
//!   used x f32 gate weight` (little endian).
//! * `acts.bin`: the sampled activations (tokens whose position is a multiple of the stride): a 16-byte header
//!   `u8 kind, u8 layer, u16 slot, u32 pos, u32 expert, u32 len` followed by `len` f16 values (`u16`, little endian).
//!   `expert` is [`NO_EXPERT`] for the dense kinds; `slot` is the expert's rank among the token's selected experts.
//! * `summary.txt`: written by [`ActWriter::finish`]: tokens seen, records written, f16 overflows.
//!
//! The format has no compatibility promise beyond [`VERSION`].

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use strata_gguf::{f16_to_f32, f32_to_f16};

/// The format version recorded in `meta.txt`.
pub const VERSION: u32 = 1;
/// The expert field of a dense record.
pub const NO_EXPERT: u32 = u32::MAX;

/// What an activation record holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// The mixer (attention or linear-attention) input after the hyper-connection read: `e` values.
    MixIn = 0,
    /// The input of the mixer's output projection: attention `att` (`att_width`) or linear `normed` (`vdim`).
    MixOutIn = 1,
    /// The FFN input after the hyper-connection read (router, routed and shared experts): `e` values.
    FfnIn = 2,
    /// One selected expert's gate output before the SiLU: `n_ff` values.
    Gate = 3,
    /// The same expert's up output: `n_ff` values.
    Up = 4,
}

impl Kind {
    /// The kind of a record's tag byte.
    #[must_use]
    pub fn from_u8(b: u8) -> Option<Self> {
        Some(match b {
            0 => Kind::MixIn,
            1 => Kind::MixOutIn,
            2 => Kind::FfnIn,
            3 => Kind::Gate,
            4 => Kind::Up,
            _ => return None,
        })
    }
}

/// The shapes of the model and the sampling of one dump.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Meta {
    /// Layers.
    pub n_layer: usize,
    /// Model width.
    pub e: usize,
    /// Routed expert width.
    pub n_ff: usize,
    /// Experts selected per token.
    pub used: usize,
    /// Routed experts per layer.
    pub n_expert: usize,
    /// Attention `att` width (the input of the attention output projection).
    pub att_width: usize,
    /// Linear-attention `normed` width (the input of the SSM output projection).
    pub vdim: usize,
    /// Attention head dimension.
    pub head_dim: usize,
    /// Sampling stride: a token whose position is a multiple of it has its activations dumped.
    pub stride: usize,
    /// One letter per layer: `A` attention, `L` linear.
    pub layer_kinds: String,
}

impl Meta {
    /// The `meta.txt` text.
    #[must_use]
    pub fn to_text(&self) -> String {
        format!(
            "version {VERSION}\nn_layer {}\ne {}\nn_ff {}\nused {}\nn_expert {}\natt_width {}\nvdim {}\nhead_dim {}\nstride {}\nlayer_kinds {}\n",
            self.n_layer,
            self.e,
            self.n_ff,
            self.used,
            self.n_expert,
            self.att_width,
            self.vdim,
            self.head_dim,
            self.stride,
            self.layer_kinds
        )
    }

    /// Parses `meta.txt`.
    ///
    /// # Errors
    /// A message naming the missing or malformed key, or a version this build does not read.
    pub fn from_text(text: &str) -> Result<Self, String> {
        let get = |k: &str| -> Result<&str, String> {
            text.lines()
                .find_map(|l| l.strip_prefix(k).and_then(|r| r.strip_prefix(' ')))
                .ok_or_else(|| format!("meta.txt: missing `{k}`"))
        };
        let num = |k: &str| -> Result<usize, String> {
            get(k)?
                .trim()
                .parse()
                .map_err(|_| format!("meta.txt: `{k}` is not a number"))
        };
        if num("version")? != VERSION as usize {
            return Err(format!("meta.txt: version is not {VERSION}"));
        }
        Ok(Self {
            n_layer: num("n_layer")?,
            e: num("e")?,
            n_ff: num("n_ff")?,
            used: num("used")?,
            n_expert: num("n_expert")?,
            att_width: num("att_width")?,
            vdim: num("vdim")?,
            head_dim: num("head_dim")?,
            stride: num("stride")?,
            layer_kinds: get("layer_kinds")?.trim().to_owned(),
        })
    }
}

/// Whether the token at `pos` is sampled for the dense and expert activation records.
#[must_use]
pub fn sampled(pos: usize, stride: usize) -> bool {
    stride <= 1 || pos.is_multiple_of(stride)
}

/// The writer: held by the engine for the life of a model.
#[derive(Debug)]
pub struct ActWriter {
    dir: PathBuf,
    meta: Meta,
    route: BufWriter<File>,
    acts: BufWriter<File>,
    /// Tokens seen by layer 0's router (every token must reach every layer).
    pub tokens: u64,
    route_records: u64,
    act_records: u64,
    nonfinite: u64,
}

impl ActWriter {
    /// Creates `dir` and the three files.
    ///
    /// # Errors
    /// The I/O error, as text.
    pub fn create(dir: &Path, meta: Meta) -> Result<Self, String> {
        let io = |e: std::io::Error| format!("{}: {e}", dir.display());
        std::fs::create_dir_all(dir).map_err(io)?;
        std::fs::write(dir.join("meta.txt"), meta.to_text()).map_err(io)?;
        let route =
            BufWriter::with_capacity(1 << 20, File::create(dir.join("route.bin")).map_err(io)?);
        let acts =
            BufWriter::with_capacity(8 << 20, File::create(dir.join("acts.bin")).map_err(io)?);
        Ok(Self {
            dir: dir.to_owned(),
            meta,
            route,
            acts,
            tokens: 0,
            route_records: 0,
            act_records: 0,
            nonfinite: 0,
        })
    }

    /// The sampling stride.
    #[must_use]
    pub fn stride(&self) -> usize {
        self.meta.stride
    }

    /// One router record: the selected experts and their gate weights of one token at one layer.
    ///
    /// # Errors
    /// The I/O error, as text.
    pub fn route(
        &mut self,
        layer: usize,
        pos: usize,
        ids: &[i32],
        wts: &[f32],
    ) -> Result<(), String> {
        let mut b = Vec::with_capacity(5 + ids.len() * 6);
        b.push(layer as u8);
        b.extend_from_slice(&(pos as u32).to_le_bytes());
        for &i in ids {
            b.extend_from_slice(&(i as u16).to_le_bytes());
        }
        for &w in wts {
            b.extend_from_slice(&w.to_le_bytes());
        }
        self.route.write_all(&b).map_err(|e| e.to_string())?;
        self.route_records += 1;
        if layer == 0 {
            self.tokens += 1;
        }
        Ok(())
    }

    /// One activation record (converted to f16; an overflow or a NaN is counted in the summary).
    ///
    /// # Errors
    /// The I/O error, as text.
    pub fn act(
        &mut self,
        kind: Kind,
        layer: usize,
        slot: usize,
        pos: usize,
        expert: Option<usize>,
        data: &[f32],
    ) -> Result<(), String> {
        let mut b = Vec::with_capacity(16 + data.len() * 2);
        b.push(kind as u8);
        b.push(layer as u8);
        b.extend_from_slice(&(slot as u16).to_le_bytes());
        b.extend_from_slice(&(pos as u32).to_le_bytes());
        b.extend_from_slice(&expert.map_or(NO_EXPERT, |e| e as u32).to_le_bytes());
        b.extend_from_slice(&(data.len() as u32).to_le_bytes());
        for &v in data {
            let h = f32_to_f16(v);
            if !f16_to_f32(h).is_finite() {
                self.nonfinite += 1;
            }
            b.extend_from_slice(&h.to_le_bytes());
        }
        self.acts.write_all(&b).map_err(|e| e.to_string())?;
        self.act_records += 1;
        Ok(())
    }

    /// Flushes both files and writes `summary.txt`.
    ///
    /// # Errors
    /// The I/O error, as text.
    pub fn finish(&mut self) -> Result<(), String> {
        self.route.flush().map_err(|e| e.to_string())?;
        self.acts.flush().map_err(|e| e.to_string())?;
        std::fs::write(
            self.dir.join("summary.txt"),
            format!(
                "tokens {}\nroute_records {}\nact_records {}\nnonfinite_f16 {}\n",
                self.tokens, self.route_records, self.act_records, self.nonfinite
            ),
        )
        .map_err(|e| e.to_string())
    }
}

impl Drop for ActWriter {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// One router record.
#[derive(Debug, Clone, Default)]
pub struct RouteRec {
    /// Layer.
    pub layer: usize,
    /// Token position.
    pub pos: usize,
    /// Selected experts, in router order (descending gate weight).
    pub ids: Vec<u16>,
    /// Their gate weights.
    pub wts: Vec<f32>,
}

/// One activation record.
#[derive(Debug, Clone)]
pub struct ActRec {
    /// What it holds.
    pub kind: Kind,
    /// Layer.
    pub layer: usize,
    /// Rank among the token's selected experts (expert kinds).
    pub slot: usize,
    /// Token position.
    pub pos: usize,
    /// The expert id, for the expert kinds.
    pub expert: Option<usize>,
    /// The values, converted back to f32.
    pub data: Vec<f32>,
}

/// Fills `buf` with the next record's fixed part; `false` at the end of the file.
///
/// # Errors
/// An I/O error as text, or a file that ends inside the record.
fn next_record(r: &mut impl Read, buf: &mut [u8]) -> Result<bool, String> {
    let mut got = 0;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) if got == 0 => return Ok(false),
            Ok(0) => return Err(format!("truncated record: {got} of {} bytes", buf.len())),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.to_string()),
        }
    }
    Ok(true)
}

/// The reader of a dump directory.
#[derive(Debug)]
pub struct ActReader {
    /// The shapes and sampling.
    pub meta: Meta,
    dir: PathBuf,
}

impl ActReader {
    /// Opens a dump directory.
    ///
    /// # Errors
    /// A message when `meta.txt` is missing or malformed.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(dir.join("meta.txt"))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(Self {
            meta: Meta::from_text(&text)?,
            dir: dir.to_owned(),
        })
    }

    /// The `summary.txt` lines (`tokens`, `route_records`, `act_records`, `nonfinite_f16`), if the writer finished.
    #[must_use]
    pub fn summary(&self) -> Option<Vec<(String, u64)>> {
        let t = std::fs::read_to_string(self.dir.join("summary.txt")).ok()?;
        Some(
            t.lines()
                .filter_map(|l| {
                    let (k, v) = l.split_once(' ')?;
                    Some((k.to_owned(), v.trim().parse().ok()?))
                })
                .collect(),
        )
    }

    /// Calls `f` for every router record, in file order.
    ///
    /// # Errors
    /// An I/O error as text, or a truncated record.
    pub fn for_each_route(&self, mut f: impl FnMut(&RouteRec)) -> Result<(), String> {
        let mut r = BufReader::with_capacity(
            1 << 20,
            File::open(self.dir.join("route.bin")).map_err(|e| e.to_string())?,
        );
        let used = self.meta.used;
        let mut buf = vec![0u8; 5 + used * 6];
        let mut rec = RouteRec::default();
        loop {
            if !next_record(&mut r, &mut buf)? {
                return Ok(());
            }
            rec.layer = usize::from(buf[0]);
            rec.pos = u32::from_le_bytes([buf[1], buf[2], buf[3], buf[4]]) as usize;
            rec.ids.clear();
            rec.wts.clear();
            for i in 0..used {
                let o = 5 + i * 2;
                rec.ids.push(u16::from_le_bytes([buf[o], buf[o + 1]]));
            }
            for i in 0..used {
                let o = 5 + used * 2 + i * 4;
                rec.wts.push(f32::from_le_bytes([
                    buf[o],
                    buf[o + 1],
                    buf[o + 2],
                    buf[o + 3],
                ]));
            }
            f(&rec);
        }
    }

    /// Calls `f` for every activation record, in file order.
    ///
    /// # Errors
    /// An I/O error as text, a truncated record or an unknown kind.
    pub fn for_each_act(&self, mut f: impl FnMut(&ActRec)) -> Result<(), String> {
        let mut r = BufReader::with_capacity(
            8 << 20,
            File::open(self.dir.join("acts.bin")).map_err(|e| e.to_string())?,
        );
        let mut head = [0u8; 16];
        let mut bytes: Vec<u8> = Vec::new();
        let mut rec = ActRec {
            kind: Kind::MixIn,
            layer: 0,
            slot: 0,
            pos: 0,
            expert: None,
            data: Vec::new(),
        };
        loop {
            if !next_record(&mut r, &mut head)? {
                return Ok(());
            }
            rec.kind =
                Kind::from_u8(head[0]).ok_or_else(|| format!("unknown record kind {}", head[0]))?;
            rec.layer = usize::from(head[1]);
            rec.slot = usize::from(u16::from_le_bytes([head[2], head[3]]));
            rec.pos = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
            let ex = u32::from_le_bytes([head[8], head[9], head[10], head[11]]);
            rec.expert = (ex != NO_EXPERT).then_some(ex as usize);
            let len = u32::from_le_bytes([head[12], head[13], head[14], head[15]]) as usize;
            bytes.resize(len * 2, 0);
            r.read_exact(&mut bytes)
                .map_err(|e| format!("truncated record: {e}"))?;
            rec.data.clear();
            rec.data.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_to_f32(u16::from_le_bytes(*c))),
            );
            f(&rec);
        }
    }
}

/// The first line of a threshold file.
const UP_TAU_HEADER: &str = "strata-up-tau v1";

/// Writes the per-layer `|up|` thresholds of `strata actstat --tau-out`, which `STRATA_EMU_UP_TAU` reads: the header, `n_layer N`, then
/// one value a line.
///
/// # Errors
/// The I/O error of the write.
pub fn write_up_taus(path: &Path, taus: &[f32]) -> std::io::Result<()> {
    let mut text = format!("{UP_TAU_HEADER}\nn_layer {}\n", taus.len());
    for t in taus {
        text.push_str(&format!("{t:.9e}\n"));
    }
    std::fs::write(path, text)
}

/// Reads a file of [`write_up_taus`].
///
/// # Errors
/// The problem, as text, for a wrong header, a count that differs from the values, or a negative or non-finite value.
pub fn read_up_taus(path: &Path) -> Result<Vec<f32>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_up_taus(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn parse_up_taus(text: &str) -> Result<Vec<f32>, String> {
    let mut lines = text.lines();
    if lines.next() != Some(UP_TAU_HEADER) {
        return Err(format!("not a {UP_TAU_HEADER} file"));
    }
    let n: usize = lines
        .next()
        .and_then(|l| l.strip_prefix("n_layer "))
        .and_then(|v| v.trim().parse().ok())
        .ok_or("no n_layer line")?;
    let taus: Vec<f32> = lines
        .map(|l| l.trim().parse().map_err(|e| format!("{l}: {e}")))
        .collect::<Result<_, _>>()?;
    if taus.len() != n || taus.iter().any(|t| !t.is_finite() || *t < 0.0) {
        return Err(format!(
            "{} values for n_layer {n}, or a bad value",
            taus.len()
        ));
    }
    Ok(taus)
}

#[cfg(test)]
mod up_tau_tests {
    use super::{parse_up_taus, read_up_taus, write_up_taus};

    #[test]
    fn thresholds_come_back_as_they_were_written() {
        let path = std::env::temp_dir().join(format!("strata-up-tau-{}", std::process::id()));
        let taus = [0.5, 0.0, 1.25e-3, 0.1, f32::MIN_POSITIVE];
        write_up_taus(&path, &taus).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("strata-up-tau v1\nn_layer 5\n"), "{text}");
        assert_eq!(read_up_taus(&path).unwrap(), taus);
        std::fs::remove_file(&path).unwrap();
        let gone = read_up_taus(&path).unwrap_err();
        assert!(gone.contains("strata-up-tau-"), "names the file: {gone}");
    }

    #[test]
    fn a_damaged_threshold_file_is_refused() {
        let ok = "strata-up-tau v1\nn_layer 2\n1.5e-2\n0.0\n";
        assert_eq!(parse_up_taus(ok).unwrap(), [0.015, 0.0]);
        for text in [
            "",
            "v0\nn_layer 1\n1.0\n",
            "strata-up-tau v1\n1.0\n",
            "strata-up-tau v1\nn_layer 2\n1.0\n",
            "strata-up-tau v1\nn_layer 1\n-1.0\n",
            "strata-up-tau v1\nn_layer 1\nNaN\n",
            "strata-up-tau v1\nn_layer 1\nabc\n",
        ] {
            assert!(parse_up_taus(text).is_err(), "{text:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta() -> Meta {
        Meta {
            n_layer: 3,
            e: 8,
            n_ff: 4,
            used: 2,
            n_expert: 16,
            att_width: 6,
            vdim: 5,
            head_dim: 3,
            stride: 2,
            layer_kinds: "ALA".into(),
        }
    }

    #[test]
    fn the_meta_round_trips_and_a_wrong_version_is_refused() {
        let m = meta();
        assert_eq!(Meta::from_text(&m.to_text()).unwrap(), m);
        assert!(Meta::from_text(&m.to_text().replace("version 1", "version 9")).is_err());
        assert!(Meta::from_text("version 1\nn_layer 3\n").is_err());
    }

    #[test]
    fn the_sampling_rule_is_a_multiple_of_the_stride() {
        assert!(sampled(0, 4) && sampled(8, 4) && !sampled(3, 4));
        assert!(sampled(3, 1) && sampled(3, 0));
    }

    // a dump written and read back is the same data, f16 rounding aside, and the counters add up
    #[test]
    fn a_dump_round_trips() {
        let dir = std::env::temp_dir().join(format!("strata-actdump-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let mut w = ActWriter::create(&dir, meta()).unwrap();
            w.route(0, 0, &[3, 9], &[0.75, 0.25]).unwrap();
            w.route(1, 0, &[1, 2], &[0.5, 0.5]).unwrap();
            w.act(Kind::Gate, 0, 1, 0, Some(9), &[1.0, -2.0, 0.5, 70000.0])
                .unwrap();
            w.act(Kind::FfnIn, 1, 0, 0, None, &[0.25; 8]).unwrap();
            w.finish().unwrap();
        }
        let r = ActReader::open(&dir).unwrap();
        let mut routes = Vec::new();
        r.for_each_route(|x| routes.push(x.clone())).unwrap();
        assert_eq!(routes.len(), 2);
        assert_eq!(
            (
                routes[0].layer,
                routes[0].ids.clone(),
                routes[0].wts.clone()
            ),
            (0, vec![3, 9], vec![0.75, 0.25])
        );
        let mut acts = Vec::new();
        r.for_each_act(|x| acts.push(x.clone())).unwrap();
        assert_eq!(acts.len(), 2);
        assert_eq!(
            (acts[0].kind, acts[0].slot, acts[0].expert),
            (Kind::Gate, 1, Some(9))
        );
        assert_eq!(&acts[0].data[..3], &[1.0, -2.0, 0.5]);
        assert!(acts[0].data[3].is_infinite(), "70000 overflows f16");
        assert_eq!(acts[1].expert, None);
        let s = r.summary().unwrap();
        assert!(s.contains(&("tokens".into(), 1)));
        assert!(
            s.contains(&("nonfinite_f16".into(), 1)),
            "the overflow is counted"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    // a file cut inside a record is an error wherever the cut is; between two records it is the end
    #[test]
    fn a_cut_record_is_an_error_at_every_length() {
        let dir = std::env::temp_dir().join(format!("strata-actdump-cut-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut w = ActWriter::create(&dir, meta()).unwrap();
        for pos in 0..2 {
            w.route(0, pos, &[3, 9], &[0.75, 0.25]).unwrap();
            w.act(Kind::Gate, 0, 0, pos, None, &[1.0, 2.0]).unwrap();
        }
        w.finish().unwrap();
        let r = ActReader::open(&dir).unwrap();
        for (file, record) in [("route.bin", 5 + 2 * 6), ("acts.bin", 16 + 2 * 2)] {
            let whole = std::fs::read(dir.join(file)).unwrap();
            assert_eq!(whole.len(), 2 * record, "{file}");
            for cut in 0..=whole.len() {
                std::fs::write(dir.join(file), &whole[..cut]).unwrap();
                let mut n = 0;
                let read = match file {
                    "route.bin" => r.for_each_route(|_| n += 1),
                    _ => r.for_each_act(|_| n += 1),
                };
                assert_eq!(read.is_ok(), cut % record == 0, "{file} at {cut}: {read:?}");
                assert_eq!(n, cut / record, "{file} at {cut}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
