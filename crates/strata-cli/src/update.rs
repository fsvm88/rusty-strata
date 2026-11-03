//! `strata update` (spec S14-R025): installs a local release tarball made by `scripts/package.sh`, after checking its
//! `SHA256SUMS`. There is no network feed in this build.

use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use sha2::{Digest, Sha256};

/// The files of a release that an install puts in place, relative to the release directory, with where each goes
/// relative to the prefix (S14-R025, the same set `scripts/install.sh` installs).
pub const INSTALL_FILES: [(&str, &str); 6] = [
    ("strata", "bin/strata"),
    ("data/draft_vocab.bin", "share/strata/data/draft_vocab.bin"),
    (
        "data/expert-profile.bin",
        "share/strata/data/expert-profile.bin",
    ),
    ("data/README.md", "share/strata/data/README.md"),
    (
        "THIRD_PARTY_NOTICES.md",
        "share/strata/THIRD_PARTY_NOTICES.md",
    ),
    ("RELEASE.md", "share/strata/RELEASE.md"),
];

/// Whether `name` looks like a `scripts/package.sh` tarball: `strata-<version>-<arch>-linux.tar.gz`.
#[must_use]
pub fn is_release_tarball(name: &str) -> bool {
    name.starts_with("strata-")
        && name.ends_with("-linux.tar.gz")
        && name.len() > "strata--linux.tar.gz".len()
}

/// The newest release tarball in `dist` by modification time, as `install.sh` picks it (`ls -t`).
///
/// # Errors
/// The directory cannot be read.
pub fn newest_tarball(dist: &Path) -> Result<Option<PathBuf>, String> {
    let rd = fs::read_dir(dist).map_err(|e| format!("cannot read {}: {e}", dist.display()))?;
    let mut best: Option<(SystemTime, PathBuf)> = None;
    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if !is_release_tarball(&name) || !path.is_file() {
            continue;
        }
        let when = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        if best.as_ref().is_none_or(|(t, _)| when > *t) {
            best = Some((when, path));
        }
    }
    Ok(best.map(|(_, p)| p))
}

/// Unpacks `tarball` into `into` with the system `tar` and returns the release directory (the single `strata-*`
/// directory the tarball holds).
///
/// # Errors
/// `tar` cannot run or fails, or the tarball holds no release directory.
pub fn extract(tarball: &Path, into: &Path) -> Result<PathBuf, String> {
    let out = Command::new("tar")
        .arg("-xzf")
        .arg(tarball)
        .arg("-C")
        .arg(into)
        .output()
        .map_err(|e| format!("cannot run tar to unpack {}: {e}", tarball.display()))?;
    if !out.status.success() {
        return Err(format!(
            "tar could not unpack {}: {}",
            tarball.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let rd = fs::read_dir(into).map_err(|e| e.to_string())?;
    let mut dirs: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .is_some_and(|n| n.to_string_lossy().starts_with("strata-"))
        })
        .collect();
    dirs.sort();
    match dirs.len() {
        1 => Ok(dirs.remove(0)),
        0 => Err(format!(
            "{} holds no strata-* release directory",
            tarball.display()
        )),
        _ => Err(format!(
            "{} holds more than one release directory",
            tarball.display()
        )),
    }
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut f = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Whether a `SHA256SUMS` path is a plain relative path inside the release (no `..`, no absolute root).
fn is_plain_relative(p: &str) -> bool {
    Path::new(p)
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
        && !p.is_empty()
}

/// Checks every line of `SHA256SUMS` in `release` against the file it names, and that every file an install needs is
/// listed (S14-R025). Returns the number of files checked.
///
/// # Errors
/// A missing or unreadable `SHA256SUMS`, a line that does not parse, a path outside the release, a needed file that is
/// not listed, or a checksum that does not match.
pub fn verify_sums(release: &Path) -> Result<usize, String> {
    let text = fs::read_to_string(release.join("SHA256SUMS"))
        .map_err(|e| format!("no readable SHA256SUMS in {}: {e}", release.display()))?;
    let mut checked = 0usize;
    let mut listed: Vec<&str> = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (hash, rest) = line
            .split_once(' ')
            .ok_or_else(|| format!("SHA256SUMS line does not parse: {line:?}"))?;
        // sha256sum writes "hash  path" (text) or "hash *path" (binary)
        let path = rest
            .strip_prefix(' ')
            .or_else(|| rest.strip_prefix('*'))
            .unwrap_or(rest);
        if !is_plain_relative(path) {
            return Err(format!(
                "SHA256SUMS names a path outside the release: {path:?}"
            ));
        }
        let actual = sha256_file(&release.join(path))
            .map_err(|e| format!("cannot read {path} from the release: {e}"))?;
        if !actual.eq_ignore_ascii_case(hash) {
            return Err(format!(
                "checksum mismatch for {path}: it does not match SHA256SUMS in the same tarball (corruption or an edit; no signature)"
            ));
        }
        listed.push(path);
        checked += 1;
    }
    for (src, _) in INSTALL_FILES {
        if !listed.contains(&src) {
            return Err(format!(
                "SHA256SUMS does not list {src}: not a complete release"
            ));
        }
    }
    Ok(checked)
}

/// One file an install writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The file in the release directory.
    pub src: PathBuf,
    /// Where it goes.
    pub dst: PathBuf,
}

/// The copies an install makes into `prefix` (S14-R025).
#[must_use]
pub fn plan(release: &Path, prefix: &Path) -> Vec<Step> {
    INSTALL_FILES
        .iter()
        .map(|(src, dst)| Step {
            src: release.join(src),
            dst: prefix.join(dst),
        })
        .collect()
}

/// The default prefix: the parent of the directory that holds the running binary (`/usr/local/bin/strata` gives
/// `/usr/local`).
#[must_use]
pub fn default_prefix(exe: &Path) -> Option<PathBuf> {
    exe.parent()?.parent().map(Path::to_path_buf)
}

/// Copies `step.src` to `step.dst` through a temporary file in the same directory and a rename, so a reader never sees
/// half a file. An existing destination is first copied to `<dst>.bak`. Executables keep mode 0755.
///
/// # Errors
/// Any filesystem error, with the path it concerns.
pub fn apply_step(step: &Step, executable: bool) -> Result<(), String> {
    let dir = step
        .dst
        .parent()
        .ok_or_else(|| format!("{} has no directory", step.dst.display()))?;
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let name = step
        .dst
        .file_name()
        .ok_or_else(|| format!("{} has no file name", step.dst.display()))?;
    let tmp = dir.join(format!(".{}.new", name.to_string_lossy()));
    fs::copy(&step.src, &tmp).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    if executable {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755))
                .map_err(|e| format!("cannot set the mode of {}: {e}", tmp.display()))?;
        }
    }
    if step.dst.exists() {
        let bak = dir.join(format!("{}.bak", name.to_string_lossy()));
        fs::copy(&step.dst, &bak).map_err(|e| format!("cannot keep {}: {e}", bak.display()))?;
    }
    fs::rename(&tmp, &step.dst).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("cannot put {} in place: {e}", step.dst.display())
    })
}

/// Names of the live launches in `state_dir`, for the refusal sentence (S14-R025).
#[must_use]
pub fn live_launches(state_dir: &Path) -> Vec<String> {
    crate::runstate::read_all(state_dir, &crate::runstate::is_alive)
        .iter()
        .map(|r| format!("pid {} on port {}", r.pid, r.port))
        .collect()
}

/// The release directory's name, as the identity of the release (no ordering is claimed; S14-R025).
#[must_use]
pub fn release_name(release: &Path) -> String {
    release
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}
