//! Run state of launched servers: one small JSON file per port, validated against the live process (spec S14-R012).

use std::fs;
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// What a launched server looks like from outside.
#[derive(Clone, PartialEq, Eq)]
pub struct RunState {
    /// Server process id.
    pub pid: u32,
    /// Listening port.
    pub port: u16,
    /// Bind address.
    pub host: String,
    /// `local` or `lan`.
    pub access: String,
    /// Model path.
    pub model: String,
    /// Context length.
    pub context: u64,
    /// API key, when one is set (only this file holds it).
    pub api_key: Option<String>,
    /// Unix time the server started.
    pub started_at: u64,
    /// A hash of every setting this launch forwarded besides the model, port, context and access (spec S14-R003:
    /// "different choices refuse"). `None` in a state file written by an older build, which then compares only the
    /// three older fields.
    pub settings: Option<String>,
}

impl std::fmt::Debug for RunState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunState")
            .field("pid", &self.pid)
            .field("port", &self.port)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish_non_exhaustive()
    }
}

/// Start time of a process in clock ticks since boot (`/proc/<pid>/stat`, field 22); `None` if unreadable.
fn proc_start(pid: u32) -> Option<u64> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rest = stat.rsplit_once(')')?.1;
    rest.split_whitespace().nth(19)?.parse().ok()
}

/// Whether a process exists and is not a zombie.
#[must_use]
pub fn is_alive(pid: u32) -> bool {
    let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
        return false;
    };
    stat.rsplit_once(')')
        .and_then(|(_, r)| r.trim_start().chars().next())
        != Some('Z')
}

fn file_of(dir: &Path, port: u16) -> PathBuf {
    dir.join(format!("launch-{port}.json"))
}

impl RunState {
    fn to_json(&self) -> Value {
        json!({
            "pid": self.pid, "port": self.port, "host": self.host, "access": self.access, "model": self.model,
            "context": self.context, "api_key": self.api_key, "started_at": self.started_at,
            "settings": self.settings, "proc_start": proc_start(self.pid),
        })
    }

    fn from_json(v: &Value) -> Option<(Self, Option<u64>)> {
        let s = Self {
            pid: u32::try_from(v["pid"].as_u64()?).ok()?,
            port: u16::try_from(v["port"].as_u64()?).ok()?,
            host: v["host"].as_str()?.to_owned(),
            access: v["access"].as_str()?.to_owned(),
            model: v["model"].as_str()?.to_owned(),
            context: v["context"].as_u64()?,
            api_key: v["api_key"].as_str().map(str::to_owned),
            started_at: v["started_at"].as_u64()?,
            settings: v["settings"].as_str().map(str::to_owned),
        };
        Some((s, v["proc_start"].as_u64()))
    }

    /// Writes the state atomically (temporary file, fsync, rename), readable by the owner only.
    ///
    /// # Errors
    /// I/O errors.
    pub fn write(&self, dir: &Path) -> std::io::Result<()> {
        fs::create_dir_all(dir)?;
        let path = file_of(dir, self.port);
        let tmp = path.with_extension("json.tmp");
        // remove a stale temp then create a new file exclusively: `create(true)` follows a symlink that another user
        // (in a shared state dir) may have planted at this predictable name, and would truncate its target
        match fs::remove_file(&tmp) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        f.write_all(self.to_json().to_string().as_bytes())?;
        f.sync_all()?;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
        fs::rename(tmp, path)
    }

    /// Removes the state file of `port`, if present. A file that is already gone is not an error (a concurrent `stop`
    /// may have removed it).
    ///
    /// # Errors
    /// I/O errors other than "not found".
    pub fn remove(dir: &Path, port: u16) -> std::io::Result<()> {
        match fs::remove_file(file_of(dir, port)) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }

    /// The `--status` object. The key itself is never included.
    #[must_use]
    pub fn status_json(&self, now: u64) -> Value {
        json!({
            "running": true, "pid": self.pid, "port": self.port, "host": self.host, "access": self.access,
            "model": self.model, "context": self.context, "key": self.api_key.is_some(),
            "uptime_s": now.saturating_sub(self.started_at),
        })
    }
}

/// Every live launch under `dir`; stale (process gone, pid reused) and damaged files are deleted.
#[must_use]
pub fn read_all(dir: &Path, alive: &dyn Fn(u32) -> bool) -> Vec<RunState> {
    let Ok(rd) = fs::read_dir(dir) else {
        return vec![];
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("launch-") && n.ends_with(".json"))
        })
        .collect();
    files.sort();
    let mut out = Vec::new();
    for p in files {
        let parsed = fs::read_to_string(&p)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .and_then(|v| RunState::from_json(&v));
        match parsed {
            Some((s, start))
                if alive(s.pid)
                    && start.is_none_or(|t| proc_start(s.pid).is_none_or(|now| now == t)) =>
            {
                out.push(s)
            }
            _ => {
                let _ = fs::remove_file(&p);
            }
        }
    }
    out
}

/// Stops the launches under `dir` (all, or the one on `port`): SIGTERM, then SIGKILL after `timeout`. Returns the
/// ports stopped; nothing running is not an error.
///
/// # Errors
/// I/O errors removing state.
#[allow(unsafe_code)] // kill(2); see the SAFETY comments inside
pub fn stop(dir: &Path, port: Option<u16>, timeout: Duration) -> std::io::Result<Vec<u16>> {
    let mut stopped = Vec::new();
    for s in read_all(dir, &is_alive)
        .into_iter()
        .filter(|s| port.is_none_or(|p| p == s.port))
    {
        let pid = s.pid as libc::pid_t;
        // A failed signal delivery means the state would be wrong to drop: an EPERM pid is alive and still listening,
        // and removing its file would hide it from status/stop/update. ESRCH is fine (it exited on its own).
        let signal = |sig: libc::c_int| -> std::io::Result<()> {
            // SAFETY: plain signal delivery to a pid we validated against its recorded start time.
            if unsafe { libc::kill(pid, sig) } == 0 {
                return Ok(());
            }
            let e = std::io::Error::last_os_error();
            if e.raw_os_error() == Some(libc::ESRCH) {
                Ok(())
            } else {
                Err(e)
            }
        };
        signal(libc::SIGTERM)?;
        let deadline = Instant::now() + timeout;
        while is_alive(s.pid) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        if is_alive(s.pid) {
            signal(libc::SIGKILL)?;
            // SIGKILL can be pending on a task in uninterruptible sleep: do not report it stopped, and keep its state
            let kill_deadline = Instant::now() + Duration::from_secs(5);
            while is_alive(s.pid) && Instant::now() < kill_deadline {
                std::thread::sleep(Duration::from_millis(50));
            }
            if is_alive(s.pid) {
                return Err(std::io::Error::other(format!(
                    "pid {} on port {} did not exit after SIGKILL; its state file was kept",
                    s.pid, s.port
                )));
            }
        }
        RunState::remove(dir, s.port)?;
        stopped.push(s.port);
    }
    Ok(stopped)
}

/// An exclusive lock serialising `launch` invocations; released on drop.
pub struct Lock {
    _file: fs::File,
}

impl Lock {
    /// Tries to take the lock; `None` when another launch holds it.
    ///
    /// # Errors
    /// I/O errors other than contention.
    pub fn try_acquire(dir: &Path) -> std::io::Result<Option<Self>> {
        fs::create_dir_all(dir)?;
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(dir.join("launch.lock"))?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { _file: file })),
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            Err(fs::TryLockError::Error(e)) => Err(e),
        }
    }
}
