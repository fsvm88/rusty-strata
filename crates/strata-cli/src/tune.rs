//! `strata tune` (spec S14-R024): measures thread, prefill and (optionally) device settings on this machine and recommends
//! the one with the best decode rate. Each candidate is a child `strata bench` process, because the thread pool is
//! process-global. `--write` (S14-R024) puts the recommendation into a config file, after a timestamped backup.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};
use toml_edit::{DocumentMut, Item, Table, value};

/// Default prompt length for each candidate (S14-R024).
pub const DEFAULT_PROMPT_TOKENS: usize = 256;
/// Default generated tokens for each candidate (S14-R024).
pub const DEFAULT_GEN_TOKENS: usize = 64;
/// Default repetitions for each candidate (S14-R024).
pub const DEFAULT_REPS: usize = 2;

/// One setting combination to measure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// `--threads`.
    pub threads: usize,
    /// `--cpu-set` (`ccd` or `ccd-smt`), or `None` for no pinning.
    pub cpu_set: Option<String>,
    /// `--prefill` as the user wrote it (`auto` or a number).
    pub prefill: String,
    /// `--device`: `cpu`, `gpu`, `hip`, `vulkan` or `auto` (S14-R024).
    pub device: String,
    /// `--kv-resident` in cells, or `None` for the full cache. Only ever set with a device other than `cpu`.
    pub kv_resident: Option<usize>,
}

/// Physical core count from the Linux sibling lists (`thread_siblings_list`), or `None` when sysfs does not say.
#[must_use]
pub fn physical_cores() -> Option<usize> {
    let mut seen = std::collections::BTreeSet::new();
    for e in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        let is_cpu = name
            .strip_prefix("cpu")
            .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
        if is_cpu
            && let Ok(s) = std::fs::read_to_string(e.path().join("topology/thread_siblings_list"))
        {
            seen.insert(s.trim().to_owned());
        }
    }
    (!seen.is_empty()).then_some(seen.len())
}

/// Parses `--threads 1,4,8`: each value 1 to 256.
///
/// # Errors
/// A sentence naming the bad value.
pub fn parse_threads(text: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let n: usize = part
            .parse()
            .map_err(|_| format!("--threads: {part:?} is not a number of threads"))?;
        if !(1..=256).contains(&n) {
            return Err(format!("--threads: {n} is outside 1 to 256"));
        }
        out.push(n);
    }
    if out.is_empty() {
        return Err("--threads: give at least one number".into());
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Parses `--prefill auto,256`: each value is `auto` or a number of tokens of at least 1.
///
/// # Errors
/// The prefill parser's sentence.
pub fn parse_prefill_list(text: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        strata_server::cpu::parse_prefill(part).map_err(|e| format!("--prefill: {e}"))?;
        let norm = if part.eq_ignore_ascii_case("auto") {
            "auto".to_owned()
        } else {
            part.to_owned()
        };
        if !out.contains(&norm) {
            out.push(norm);
        }
    }
    if out.is_empty() {
        return Err("--prefill: give at least one value (auto or a number)".into());
    }
    Ok(out)
}

/// Parses `--device cpu,gpu`: each name is a `--device` kind, and each must be one this build can run (S14-R024).
/// `gpu_built`, `hip_built` and `vulkan_built` say whether the build has the `gpu`, `hip` and `vulkan` features.
///
/// # Errors
/// An unknown name, or a device kind this build does not have, as a sentence naming the feature to build with.
pub fn parse_devices(
    text: &str,
    gpu_built: bool,
    hip_built: bool,
    vulkan_built: bool,
) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let name = part.to_ascii_lowercase();
        strata_server::device::DeviceKind::parse(&name).map_err(|e| format!("--device: {e}"))?;
        device_built(&name, gpu_built, hip_built, vulkan_built)?;
        if !out.contains(&name) {
            out.push(name);
        }
    }
    if out.is_empty() {
        return Err("--device: give at least one of cpu, gpu, hip, vulkan, auto".into());
    }
    Ok(out)
}

/// Whether this build can run the device kind (S14-R024): `cpu` always, `gpu` with the `gpu` feature, `hip` with the
/// `hip` feature, `vulkan` with the `vulkan` feature, `auto` with any of them.
///
/// # Errors
/// A sentence naming the feature to build with.
pub fn device_built(
    kind: &str,
    gpu_built: bool,
    hip_built: bool,
    vulkan_built: bool,
) -> Result<(), String> {
    let ok = match kind {
        "gpu" => gpu_built,
        "hip" => hip_built,
        "vulkan" => vulkan_built,
        "auto" => gpu_built || hip_built || vulkan_built,
        _ => true,
    };
    if ok {
        return Ok(());
    }
    Err(match kind {
        "gpu" => "--device gpu: this build has no gpu feature (build the CLI with --features gpu)".into(),
        "hip" => "--device hip: this build has no hip feature (build the CLI with --features hip)".into(),
        "vulkan" => "--device vulkan: this build has no vulkan feature (build the CLI with --features vulkan)".into(),
        _ => "--device auto: this build has none of the gpu, hip and vulkan features, so auto could only be the CPU engine"
            .into(),
    })
}

/// Parses `--kv-resident off,512`: `off` (the full cache) or a window of at least one cell.
///
/// # Errors
/// A sentence naming the bad value.
pub fn parse_kv_resident_list(text: &str) -> Result<Vec<Option<usize>>, String> {
    let mut out: Vec<Option<usize>> = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let v = if part.eq_ignore_ascii_case("off") {
            None
        } else {
            let n: usize = part
                .parse()
                .map_err(|_| format!("--kv-resident: {part:?} is not off or a number of cells"))?;
            if n == 0 {
                return Err("--kv-resident: a window must be at least 1 cell (or off)".into());
            }
            Some(n)
        };
        if !out.contains(&v) {
            out.push(v);
        }
    }
    if out.is_empty() {
        return Err("--kv-resident: give off or a number of cells".into());
    }
    Ok(out)
}

/// Every combination of `threads`, `prefill`, `devices` and `kv`, in that order (S14-R024). A window is only paired
/// with a device other than `cpu` (the CPU engine has no window), so those pairs are not made.
#[must_use]
pub fn candidates(
    threads: &[(usize, Option<String>)],
    prefill: &[String],
    devices: &[String],
    kv: &[Option<usize>],
) -> Vec<Candidate> {
    let mut out = Vec::new();
    for (t, set) in threads {
        for p in prefill {
            for d in devices {
                for &k in kv {
                    if k.is_some() && d == "cpu" {
                        continue;
                    }
                    out.push(Candidate {
                        threads: *t,
                        cpu_set: set.clone(),
                        prefill: p.clone(),
                        device: d.clone(),
                        kv_resident: k,
                    });
                }
            }
        }
    }
    out
}

/// The `strata bench` arguments that measure one candidate, as JSON output.
#[must_use]
pub fn bench_args(
    model: &str,
    c: &Candidate,
    prompt_tokens: usize,
    gen_tokens: usize,
    reps: usize,
) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "bench".into(),
        "--model".into(),
        model.into(),
        "--threads".into(),
        c.threads.to_string(),
        "--prefill".into(),
        c.prefill.clone(),
        "--device".into(),
        c.device.clone(),
    ];
    // an unpinned candidate says so, because the default is to pin (cpuset::apply)
    args.push("--cpu-set".into());
    args.push(c.cpu_set.clone().unwrap_or_else(|| "none".into()));
    if let Some(n) = c.kv_resident {
        args.push("--kv-resident".into());
        args.push(n.to_string());
    }
    args.extend([
        "--prompt-tokens".into(),
        prompt_tokens.to_string(),
        "--gen".into(),
        gen_tokens.to_string(),
        "--reps".into(),
        reps.to_string(),
        "--output".into(),
        "json".into(),
    ]);
    args
}

/// What one candidate measured (or why it did not).
#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    /// The candidate.
    pub candidate: Candidate,
    /// The engine that ran, by the child's report (S14-R023): with `--device auto` the one it chose. `None` when it failed.
    pub engine: Option<String>,
    /// Median decode tok/s (the score), `None` when it failed or produced no decode rate.
    pub decode_tok_s: Option<f64>,
    /// Median prefill tok/s, `None` when unknown.
    pub prefill_tok_s: Option<f64>,
    /// The child's `expert_store` (S14-R023); `None` when it failed or its engine has none.
    pub expert_store: Option<Value>,
    /// The child's error, when it failed.
    pub error: Option<String>,
}

/// Reads a child `strata bench --output json` stdout: `(decode median, prefill median)`.
///
/// # Errors
/// Not JSON, or `ok` is not true (the child's own `error` text is returned).
pub fn parse_child(stdout: &str) -> Result<(Option<f64>, Option<f64>), String> {
    let v: Value = serde_json::from_str(stdout.trim())
        .map_err(|e| format!("the bench output is not JSON ({e})"))?;
    if v.get("ok").and_then(Value::as_bool) != Some(true) {
        let why = v
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("bench did not report success");
        return Err(why.to_owned());
    }
    let median = |key: &str| {
        v.get(key)
            .and_then(|s| s.get("median"))
            .and_then(Value::as_f64)
    };
    Ok((median("decode_tok_s"), median("prefill_tok_s")))
}

/// The engine that a child's report names, and its expert store.
fn child_engine(stdout: &str) -> (Option<String>, Option<Value>) {
    let v: Value = serde_json::from_str(stdout.trim()).unwrap_or_default();
    let engine = v["engine"].as_str().map(str::to_owned);
    (
        engine,
        v.get("expert_store").filter(|s| !s.is_null()).cloned(),
    )
}

/// Measures each candidate with `run_one` (the child process in the command, a fake in tests). A failure of one
/// candidate is recorded and the sweep goes on.
pub fn sweep(
    cands: &[Candidate],
    run_one: &mut dyn FnMut(&Candidate) -> Result<String, String>,
) -> Vec<Outcome> {
    cands
        .iter()
        .map(
            |c| match run_one(c).and_then(|out| Ok((parse_child(&out)?, child_engine(&out)))) {
                Ok(((decode, prefill), (engine, expert_store))) => Outcome {
                    candidate: c.clone(),
                    engine,
                    decode_tok_s: decode,
                    prefill_tok_s: prefill,
                    expert_store,
                    error: None,
                },
                Err(e) => Outcome {
                    candidate: c.clone(),
                    engine: None,
                    decode_tok_s: None,
                    prefill_tok_s: None,
                    expert_store: None,
                    error: Some(e),
                },
            },
        )
        .collect()
}

/// The recommended outcome: the highest decode rate, ties to the smaller thread count, then the earlier candidate.
/// `None` when no candidate has a decode rate.
#[must_use]
pub fn best(outcomes: &[Outcome]) -> Option<&Outcome> {
    let mut best: Option<&Outcome> = None;
    for o in outcomes {
        let Some(score) = o.decode_tok_s else {
            continue;
        };
        let better = match best {
            None => true,
            Some(b) => {
                let bs = b.decode_tok_s.unwrap_or(0.0);
                score > bs || (score == bs && o.candidate.threads < b.candidate.threads)
            }
        };
        if better {
            best = Some(o);
        }
    }
    best
}

/// One config edit `--write` makes (S14-R024). The keys are the strata-config field names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Edit {
    /// A whole number.
    Int(&'static str, i64),
    /// A string.
    Str(&'static str, String),
    /// Remove the key (the setting goes back to its default).
    Unset(&'static str),
}

impl Edit {
    fn key(&self) -> &'static str {
        match self {
            Self::Int(k, _) | Self::Str(k, _) | Self::Unset(k) => k,
        }
    }
}

/// Which settings the command swept, so that `--write` touches only those (S14-R024). A threads-only tune must not
/// turn a config's `device.kind` or its window back to the defaults.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Asked {
    /// `--device` was given: `device.kind` is part of the recommendation.
    pub device: bool,
    /// `--kv-resident` was given: `device.kv_resident` is part of the recommendation.
    pub window: bool,
}

/// The edits that put a candidate's settings into the config: `model.threads` and `model.prefill` always, then
/// `device.kind` when a device was asked for and `device.kv_resident` (removed for the full cache) when a window was.
#[must_use]
pub fn config_edits(c: &Candidate, asked: Asked) -> Vec<Edit> {
    let mut out = vec![
        Edit::Int("model.threads", c.threads as i64),
        match &c.cpu_set {
            Some(s) => Edit::Str("model.cpu_set", s.clone()),
            None => Edit::Str("model.cpu_set", "none".into()),
        },
        // a number is written bare; the word auto is quoted (the field table takes either, S14-R024)
        match c.prefill.parse::<i64>() {
            Ok(n) => Edit::Int("model.prefill", n),
            Err(_) => Edit::Str("model.prefill", "auto".into()),
        },
    ];
    if asked.device {
        out.push(Edit::Str("device.kind", c.device.clone()));
    }
    if asked.window {
        out.push(match c.kv_resident {
            Some(n) => Edit::Int("device.kv_resident", n as i64),
            None => Edit::Unset("device.kv_resident"),
        });
    }
    out
}

/// What `--write` did (S14-R024).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
    /// The config file.
    pub config: PathBuf,
    /// The timestamped copy of the config as it was before the write (`None` when nothing had to change).
    pub backup: Option<PathBuf>,
    /// Whether the file changed (false when it already held these values).
    pub changed: bool,
}

/// Checks that the config file exists and parses and validates (S14-R024), before any measuring starts.
///
/// # Errors
/// The file cannot be read, or the config does not validate; the sentence names the file.
pub fn check_config(path: &Path) -> Result<(), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("--config {}: {e}", path.display()))?;
    strata_config::Config::from_toml(&text)
        .map(|_| ())
        .map_err(|e| format!("--config {}: {e}", path.display()))
}

/// `YYYYMMDD-HHMMSS` in UTC, for backup names (S14-R024).
#[must_use]
pub fn utc_stamp(now: SystemTime) -> String {
    let secs = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// The civil date of a day count since 1970-01-01 (H. Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097); // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

/// The first backup name that is free: `<config>.bak-<stamp>`, then `.1`, `.2`, ... when that name is taken.
fn backup_path(config: &Path, stamp: &str) -> PathBuf {
    let base = format!("{}.bak-{stamp}", config.display());
    let mut candidate = PathBuf::from(&base);
    let mut n = 1;
    while candidate.exists() {
        candidate = PathBuf::from(format!("{base}.{n}"));
        n += 1;
    }
    candidate
}

/// Returns the table `name` of `doc`, created when missing.
fn table_mut<'a>(doc: &'a mut DocumentMut, name: &str) -> Result<&'a mut Table, String> {
    doc.entry(name)
        .or_insert(Item::Table(Table::new()))
        .as_table_mut()
        .ok_or_else(|| format!("[{name}] is not a plain table in this config; set it by hand"))
}

/// Applies `edits` to the config at `path` (S14-R024). The edited text is validated with the config parser before
/// anything is written. A changed file is first copied to `<path>.bak-<UTC stamp>` (the stamp is `now`), then
/// replaced through a temporary file and a rename, keeping its permissions. Comments and the other keys are kept.
///
/// # Errors
/// A file that cannot be read or parsed, a table that is not a plain table, a value the config parser refuses (nothing
/// is written then), or a filesystem error; each names the path.
pub fn write_config(path: &Path, edits: &[Edit], now: SystemTime) -> Result<Written, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut doc: DocumentMut = text
        .parse()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    for edit in edits {
        let key = edit.key();
        let (table, name) = key.split_once('.').unwrap_or(("", key));
        let t = table_mut(&mut doc, table)?;
        match edit {
            Edit::Int(_, n) => {
                t.insert(name, value(*n));
            }
            Edit::Str(_, s) => {
                t.insert(name, value(s.as_str()));
            }
            Edit::Unset(_) => {
                t.remove(name);
            }
        }
    }
    let new = doc.to_string();
    strata_config::Config::from_toml(&new).map_err(|e| {
        format!(
            "{}: the edited config does not validate ({e}); nothing was written",
            path.display()
        )
    })?;
    if new == text {
        return Ok(Written {
            config: path.to_path_buf(),
            backup: None,
            changed: false,
        });
    }
    let backup = backup_path(path, &utc_stamp(now));
    crate::fsutil::copy_new(path, &backup)
        .map_err(|e| format!("cannot back up to {}: {e}", backup.display()))?;
    // the temp name is predictable: unlink a stale file (which removes a planted symlink, not its target) and create
    // exclusively with the destination's mode, so the config is never world-readable even for a moment
    let mode = fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .permissions();
    let mut tmp_name = path.as_os_str().to_owned();
    tmp_name.push(".tune-tmp");
    let tmp = PathBuf::from(tmp_name);
    match fs::remove_file(&tmp) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("cannot remove a stale {}: {e}", tmp.display())),
    }
    {
        use std::io::Write as _;
        use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode.mode())
            .open(&tmp)
            .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        f.write_all(new.as_bytes())
            .map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("cannot flush {}: {e}", tmp.display()))?;
    }
    fs::set_permissions(&tmp, mode).map_err(|e| format!("{}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| format!("cannot replace {}: {e}", path.display()))?;
    if let Some(dir) = path.parent() {
        let _ = fs::File::open(dir).and_then(|d| d.sync_all());
    }
    Ok(Written {
        config: path.to_path_buf(),
        backup: Some(backup),
        changed: true,
    })
}

/// The JSON object of the command (S14-R024). `written` is the `--write` result, or `None` when nothing was asked.
#[must_use]
pub fn to_json(model: &str, outcomes: &[Outcome], written: Option<&Written>) -> Value {
    let rec = best(outcomes);
    json!({
        "ok": rec.is_some(),
        "model": model,
        "candidates": outcomes.iter().map(|o| json!({
            "threads": o.candidate.threads,
            "cpu_set": o.candidate.cpu_set,
            "prefill": o.candidate.prefill,
            "device": o.candidate.device,
            "engine": o.engine,
            "kv_resident": o.candidate.kv_resident,
            "decode_tok_s": o.decode_tok_s,
            "prefill_tok_s": o.prefill_tok_s,
            "expert_store": o.expert_store,
            "error": o.error,
        })).collect::<Vec<_>>(),
        "recommended": rec.map(|o| json!({
            "threads": o.candidate.threads,
            "cpu_set": o.candidate.cpu_set,
            "prefill": o.candidate.prefill,
            "device": o.candidate.device,
            "kv_resident": o.candidate.kv_resident,
            "decode_tok_s": o.decode_tok_s,
        })),
        "written": written.is_some_and(|w| w.changed),
        "config": written.map(|w| w.config.display().to_string()),
        "backup": written.and_then(|w| w.backup.as_ref()).map(|p| p.display().to_string()),
    })
}

/// The human table and the recommendation (S14-R024). Without `written`, nothing is written to any config file.
#[must_use]
pub fn render_human(
    model: &str,
    outcomes: &[Outcome],
    written: Option<&Written>,
    asked: Asked,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "strata tune: {model}");
    let _ = writeln!(
        out,
        "threads  cpu-set  prefill   device  engine  window     decode tok/s  prefill tok/s  note"
    );
    for o in outcomes {
        let fmt = |v: Option<f64>| v.map_or("-".to_owned(), |x| format!("{x:.2}"));
        // a candidate that lost its store is not to be compared with one that had it
        let lost = match o.expert_store.as_ref().map(|s| &s["state"]) {
            Some(s) if s == "dropped" || s == "failed" => {
                "without the expert store (part of the time)"
            }
            _ => "",
        };
        let note = o.error.as_deref().unwrap_or(lost);
        let window = o
            .candidate
            .kv_resident
            .map_or("full".to_owned(), |n| n.to_string());
        let _ = writeln!(
            out,
            "{:<8} {:<8} {:<9} {:<7} {:<7} {:<10} {:>12}  {:>13}  {note}",
            o.candidate.threads,
            o.candidate.cpu_set.as_deref().unwrap_or("-"),
            o.candidate.prefill,
            o.candidate.device,
            o.engine.as_deref().unwrap_or("-"),
            window,
            fmt(o.decode_tok_s),
            fmt(o.prefill_tok_s),
        );
    }
    match best(outcomes) {
        Some(o) => {
            let c = &o.candidate;
            let window = c
                .kv_resident
                .map_or(String::new(), |n| format!(" --kv-resident {n}"));
            let _ = writeln!(
                out,
                "recommended: --threads {} {}--prefill {} --device {}{window}",
                c.threads,
                c.cpu_set
                    .as_ref()
                    .map_or(String::new(), |s| format!("--cpu-set {s} ")),
                c.prefill,
                c.device
            );
            let _ = writeln!(out, "config:      model.threads = {}", c.threads);
            if let Some(s) = &c.cpu_set {
                let _ = writeln!(out, "             model.cpu_set = \"{s}\"");
            }
            // the field table takes a whole number or the quoted word "auto" (strata_config::fields)
            let prefill = if c.prefill == "auto" {
                "\"auto\"".to_owned()
            } else {
                c.prefill.clone()
            };
            let _ = writeln!(out, "             model.prefill = {prefill}");
            if asked.device {
                let _ = writeln!(out, "             device.kind = \"{}\"", c.device);
            }
            if asked.window {
                match c.kv_resident {
                    Some(n) => {
                        let _ = writeln!(out, "             device.kv_resident = {n}");
                    }
                    None => {
                        let _ = writeln!(
                            out,
                            "             device.kv_resident: remove the line (the full cache)"
                        );
                    }
                }
            }
            match written {
                Some(w) if w.changed => {
                    let _ = writeln!(
                        out,
                        "written: {} (the previous file is kept as {})",
                        w.config.display(),
                        w.backup
                            .as_ref()
                            .map_or("(none)".into(), |b| b.display().to_string())
                    );
                }
                Some(w) => {
                    let _ = writeln!(
                        out,
                        "not written: {} already holds these values",
                        w.config.display()
                    );
                }
                None => {
                    let _ = writeln!(
                        out,
                        "nothing was written; put these lines in your config yourself (or pass --write --config PATH)"
                    );
                }
            }
        }
        None => {
            let _ = writeln!(
                out,
                "no candidate produced a decode rate: nothing to recommend"
            );
        }
    }
    out
}
