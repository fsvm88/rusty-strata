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
pub const INSTALL_FILES: [(&str, &str); 11] = [
    ("strata", "bin/strata"),
    ("data/draft_vocab.bin", "share/strata/data/draft_vocab.bin"),
    (
        "data/expert-profile.bin",
        "share/strata/data/expert-profile.bin",
    ),
    (
        "data/draft_vocab_en.bin",
        "share/strata/data/draft_vocab_en.bin",
    ),
    (
        "data/draft_vocab_fr.bin",
        "share/strata/data/draft_vocab_fr.bin",
    ),
    (
        "data/draft_vocab_cyrillic.bin",
        "share/strata/data/draft_vocab_cyrillic.bin",
    ),
    (
        "data/expert-profile-coder.bin",
        "share/strata/data/expert-profile-coder.bin",
    ),
    ("data/README.md", "share/strata/data/README.md"),
    (
        "THIRD_PARTY_NOTICES.md",
        "share/strata/THIRD_PARTY_NOTICES.md",
    ),
    ("RELEASE.md", "share/strata/RELEASE.md"),
    ("LICENSE", "share/strata/LICENSE"),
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

/// Creates a fresh private scratch directory under `base` and returns it.
///
/// The name carries a random nonce and `create` (not `create_dir_all`) must succeed, so a local user cannot pre-create
/// the directory (or a symlink with the same name) and have `tar` unpack into it; modes are 0700. The caller removes the
/// directory when done.
///
/// # Errors
/// The directory cannot be created after a few attempts.
pub fn scratch_dir(base: &Path) -> std::io::Result<PathBuf> {
    let pid = std::process::id();
    for attempt in 0..100u128 {
        let nanos = SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let nonce = nanos
            ^ (u128::from(pid) << 64)
            ^ attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835);
        let path = base.join(format!("strata-update-{pid}-{nonce:032x}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&path) {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::other(
        "cannot create a private scratch directory (too many name collisions)",
    ))
}

/// Whether one member of a release tarball is a plain relative path under one `strata-*` directory. Absolute paths,
/// `..`, empty components and a top directory that is not the release's are refused before `tar` writes anything.
fn member_ok(name: &str) -> bool {
    let name = name.strip_prefix("./").unwrap_or(name);
    let name = name.strip_suffix('/').unwrap_or(name);
    if name.is_empty() || name.starts_with('/') || name.contains('\\') {
        return false;
    }
    let mut parts = name.split('/');
    let Some(top) = parts.next() else {
        return false;
    };
    top.starts_with("strata-") && parts.all(|c| !c.is_empty() && c != "." && c != "..")
}

/// Smallest test the member policy: call [`member_ok`] indirectly through [`members_ok`].
fn members_ok(listing: &str) -> Result<(), String> {
    for line in listing.lines().filter(|l| !l.trim().is_empty()) {
        if !member_ok(line.trim()) {
            return Err(format!(
                "the tarball contains a member outside its release directory: {line:?}"
            ));
        }
    }
    Ok(())
}

/// Unpacks `tarball` into `into` with the system `tar` and returns the release directory (the single `strata-*`
/// directory the tarball holds).
///
/// The member list is checked before extraction (no absolute paths, no `..`, one `strata-*` top directory) and
/// `TAR_OPTIONS` is not inherited, so a hostile tarball cannot write outside `into` through the choices of the local
/// `tar` (S14-R025). Ownership and permission bits from the archive are not applied.
///
/// # Errors
/// `tar` cannot run or fails, the member list is unsafe, or the tarball holds no (or more than one) release directory.
pub fn extract(tarball: &Path, into: &Path) -> Result<PathBuf, String> {
    let listed = Command::new("tar")
        .arg("-tzf")
        .arg(tarball)
        .env_remove("TAR_OPTIONS")
        .output()
        .map_err(|e| format!("cannot run tar to list {}: {e}", tarball.display()))?;
    if !listed.status.success() {
        return Err(format!(
            "tar could not list {}: {}",
            tarball.display(),
            String::from_utf8_lossy(&listed.stderr).trim()
        ));
    }
    members_ok(&String::from_utf8_lossy(&listed.stdout))?;
    let out = Command::new("tar")
        .args(["--no-same-owner", "--no-same-permissions", "-xzf"])
        .arg(tarball)
        .arg("-C")
        .arg(into)
        .env_remove("TAR_OPTIONS")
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
            // a symlink to a directory is not a release directory (and `is_dir` would follow it)
            p.symlink_metadata().is_ok_and(|m| m.file_type().is_dir())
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
    // a symlink in a hostile tarball must not make the check read a file outside the release
    if !fs::symlink_metadata(path)?.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "not a regular file",
        ));
    }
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
    Ok(hex::encode(hasher.finalize()))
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

/// A step whose new file is written but not yet in place.
struct Staged<'a> {
    step: &'a Step,
    tmp: PathBuf,
    /// Where the previous file was kept, when there was one.
    bak: Option<PathBuf>,
    installed: bool,
}

fn paths(step: &Step) -> Result<(PathBuf, PathBuf), String> {
    let dir = step
        .dst
        .parent()
        .ok_or_else(|| format!("{} has no directory", step.dst.display()))?;
    let name = step
        .dst
        .file_name()
        .ok_or_else(|| format!("{} has no file name", step.dst.display()))?;
    Ok((
        dir.join(format!(".{}.new", name.to_string_lossy())),
        dir.join(format!("{}.bak", name.to_string_lossy())),
    ))
}

/// Writes `step.src` to its temporary file in the destination directory (not yet in place), so a reader never sees
/// half a file. Executables keep mode 0755.
fn stage<'a>(step: &'a Step, tmp: PathBuf) -> Result<Staged<'a>, String> {
    let dir = step
        .dst
        .parent()
        .ok_or_else(|| format!("{} has no directory", step.dst.display()))?;
    fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    if !fs::symlink_metadata(&step.src)
        .map(|m| m.file_type().is_file())
        .unwrap_or(false)
    {
        return Err(format!(
            "{} is not a regular file in the release",
            step.src.display()
        ));
    }
    fs::copy(&step.src, &tmp).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    // the rename below must not publish pages the journal has not seen: a power loss could leave a zero-length
    // binary where the old one was
    fs::File::open(&tmp)
        .and_then(|f| f.sync_all())
        .map_err(|e| format!("cannot flush {}: {e}", tmp.display()))?;
    if step.dst.ends_with("bin/strata") {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755))
                .map_err(|e| format!("cannot set the mode of {}: {e}", tmp.display()))?;
        }
    }
    Ok(Staged {
        step,
        tmp,
        bak: None,
        installed: false,
    })
}

/// Keeps the old destination in `<dst>.bak` and renames the staged file into place.
fn install(staged: &mut Staged<'_>) -> Result<(), String> {
    if staged.step.dst.exists() {
        let (_, bak) = paths(staged.step)?;
        crate::fsutil::copy_new(&staged.step.dst, &bak)
            .map_err(|e| format!("cannot keep {}: {e}", bak.display()))?;
        staged.bak = Some(bak);
    }
    fs::rename(&staged.tmp, &staged.step.dst)
        .map_err(|e| format!("cannot put {} in place: {e}", staged.step.dst.display()))?;
    if let Some(dir) = staged.step.dst.parent() {
        // the rename itself must be durable before the command reports success
        let _ = fs::File::open(dir).and_then(|d| d.sync_all());
    }
    staged.installed = true;
    Ok(())
}

/// Puts a step's previous file back after a failed install, or removes the new file when there was none. `false`
/// means the previous file could not be restored.
fn restore(staged: &mut Staged<'_>) -> bool {
    let ok = if let Some(bak) = staged.bak.take() {
        fs::rename(&bak, &staged.step.dst).is_ok()
    } else if staged.installed {
        fs::remove_file(&staged.step.dst).is_ok()
    } else {
        true
    };
    let _ = fs::remove_file(&staged.tmp);
    staged.installed = false;
    ok
}

/// A single file through a temporary file and a rename; see [`apply_all`]. An existing destination is kept as
/// `<dst>.bak`.
///
/// # Errors
/// Any filesystem error, with the path it concerns.
pub fn apply_step(step: &Step, _executable: bool) -> Result<(), String> {
    let (tmp, _) = paths(step)?;
    let mut staged = stage(step, tmp)?;
    install(&mut staged)
}

/// Installs every step, staging all new files before replacing any of them (S14-R025). A failure while staging changes
/// nothing; a failure while committing restores the files already replaced from their `.bak`, so an update cannot
/// leave half a new release in place.
///
/// # Errors
/// The first filesystem error, with a note when a file could not be restored.
pub fn apply_all(steps: &[Step]) -> Result<(), String> {
    let mut staged = Vec::with_capacity(steps.len());
    for step in steps {
        let (tmp, _) = paths(step)?;
        match stage(step, tmp) {
            Ok(s) => staged.push(s),
            Err(e) => {
                for s in &staged {
                    let _ = fs::remove_file(&s.tmp);
                }
                return Err(e);
            }
        }
    }
    for i in 0..staged.len() {
        if let Err(e) = install(&mut staged[i]) {
            let mut unrestored = Vec::new();
            for s in staged.iter_mut().take(i + 1).rev() {
                if (s.bak.is_some() || s.installed) && !restore(s) {
                    unrestored.push(format!("{}.bak", s.step.dst.display()));
                }
                let _ = fs::remove_file(&s.tmp);
            }
            for s in staged.iter_mut().skip(i + 1) {
                let _ = fs::remove_file(&s.tmp);
            }
            return Err(if unrestored.is_empty() {
                e
            } else {
                format!(
                    "{e}; could not restore {} (the previous copy is kept there)",
                    unrestored.join(", ")
                )
            });
        }
    }
    Ok(())
}

/// Names of the live launches in `state_dir`, for the refusal sentence (S14-R025).
#[must_use]
pub fn live_launches(state_dir: &Path) -> Vec<String> {
    crate::runstate::read_all(state_dir, &crate::runstate::is_alive)
        .iter()
        .map(|r| format!("pid {} on port {}", r.pid, r.port))
        .collect()
}

/// The release directory's name, as the identity of the release (S14-R025).
#[must_use]
pub fn release_name(release: &Path) -> String {
    release
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// The version a release directory carries: the `# strata <version> (...)` header of its `RELEASE.md` (written by
/// `scripts/package.sh`), else the part of the directory name between `strata-` and `-<arch>-linux`.
///
/// # Errors
/// The header and the directory name disagree, or the name has no version part.
pub fn release_version(release: &Path) -> Result<String, String> {
    let name = release_name(release);
    let from_name = name
        .strip_prefix("strata-")
        .and_then(|s| s.strip_suffix("-linux"))
        .and_then(|s| s.rsplit_once('-'))
        .map(|(v, _arch)| v.to_owned())
        .filter(|v| !v.is_empty())
        .ok_or_else(|| {
            format!("{name:?} does not name a version (strata-<version>-<arch>-linux)")
        })?;
    match fs::read_to_string(release.join("RELEASE.md"))
        .ok()
        .and_then(|t| version_header(&t))
    {
        Some(h) if h != from_name => Err(format!(
            "RELEASE.md says version {h} but the directory is named {from_name}: not a consistent release"
        )),
        _ => Ok(from_name),
    }
}

/// The version in a `RELEASE.md` header line `# strata <version> (<arch>, linux)`, if the text starts with one.
#[must_use]
pub fn version_header(text: &str) -> Option<String> {
    let first = text.lines().next()?;
    let rest = first.strip_prefix("# strata ")?;
    let v = rest.split(" (").next()?.trim();
    (!v.is_empty()).then(|| v.to_owned())
}

/// The version an install at `prefix` carries, from its `share/strata/RELEASE.md`; `None` for an install without one.
#[must_use]
pub fn installed_version(prefix: &Path) -> Option<String> {
    let text = fs::read_to_string(prefix.join("share/strata/RELEASE.md")).ok()?;
    version_header(&text)
}

/// A `git describe` version (S14-R025): `[v]X.Y.Z`, `[v]X.Y.Z-N-gHASH` and an optional `-dirty` suffix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Described {
    core: (u64, u64, u64),
    /// Commits after the tag (0 when the version is the tag itself).
    ahead: u64,
    /// The abbreviated hash after the commit count, when `git describe` wrote one.
    hash: Option<String>,
}

/// Parses a `git describe` version. A bare hash, a prerelease or any other shape gives `None` and cannot be ordered.
#[must_use]
pub fn parse_described(text: &str) -> Option<Described> {
    let t = text.trim();
    let t = t.strip_suffix("-dirty").unwrap_or(t);
    let t = t.strip_prefix('v').unwrap_or(t);
    let (core, rest) = match t.split_once('-') {
        Some((c, r)) => (c, Some(r)),
        None => (t, None),
    };
    let nums: Vec<u64> = core
        .split('.')
        .map(|p| p.parse().ok())
        .collect::<Option<_>>()?;
    let [major, minor, patch] = nums[..] else {
        return None;
    };
    let (ahead, hash) = match rest {
        None => (0, None),
        Some(r) => {
            let (n, h) = r.split_once('-')?;
            let h = h.strip_prefix('g').filter(|h| !h.is_empty())?;
            (n.parse().ok()?, Some(h.to_owned()))
        }
    };
    Some(Described {
        core: (major, minor, patch),
        ahead,
        hash,
    })
}

/// How a release compares with the installed version (S14-R025).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// The release is newer.
    Upgrade,
    /// The same version.
    Same,
    /// The release is older: refused unless `--force`.
    Downgrade,
    /// The two cannot be put in order (a bare hash, a prerelease, or the same tag and count with different commits):
    /// refused unless `--force`.
    Unordered,
}

/// Compares the release version with the installed one, both as `git describe` writes them.
#[must_use]
pub fn classify(installed: &str, release: &str) -> Change {
    let (Some(a), Some(b)) = (parse_described(installed), parse_described(release)) else {
        return if installed.trim() == release.trim() {
            Change::Same
        } else {
            Change::Unordered
        };
    };
    match (b.core, b.ahead).cmp(&(a.core, a.ahead)) {
        std::cmp::Ordering::Greater => Change::Upgrade,
        std::cmp::Ordering::Less => Change::Downgrade,
        std::cmp::Ordering::Equal if a.hash == b.hash => Change::Same,
        std::cmp::Ordering::Equal => Change::Unordered,
    }
}

/// Whether an install of `release` over `installed` may go ahead (S14-R025). An upgrade and the same version go ahead.
/// A downgrade or an unordered pair is refused unless `force`. With no installed version recorded there is nothing to
/// compare: the install goes ahead and the returned note says so. The note is `None` for a plain upgrade.
///
/// # Errors
/// The refusal sentence, which names the flag that allows it.
pub fn check_change(
    installed: Option<&str>,
    release: &str,
    force: bool,
) -> Result<Option<String>, String> {
    let Some(i) = installed else {
        return Ok(Some(
            "no installed version recorded at the prefix (no share/strata/RELEASE.md): nothing to compare".into(),
        ));
    };
    match classify(i, release) {
        Change::Upgrade => Ok(None),
        Change::Same => Ok(Some(format!("{release} is already installed"))),
        Change::Downgrade if force => Ok(Some(format!("forced: downgrading {i} to {release}"))),
        Change::Downgrade => Err(format!(
            "refusing to downgrade {i} to {release}; pass --force to install the older release"
        )),
        Change::Unordered if force => Ok(Some(format!(
            "forced: {i} and {release} cannot be put in order"
        ))),
        Change::Unordered => Err(format!(
            "cannot put the installed {i} and the release {release} in order (a bare hash, a prerelease, or different \
             commits at the same tag); pass --force to install it anyway"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_restored_step_gets_the_previous_file_back_and_loses_its_backup() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("src");
        let dst = d.path().join("dst");
        std::fs::write(&src, b"new").unwrap();
        std::fs::write(&dst, b"old").unwrap();
        let step = Step {
            src,
            dst: dst.clone(),
        };
        let (tmp, _) = paths(&step).unwrap();
        let mut staged = stage(&step, tmp).unwrap();
        install(&mut staged).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"new");
        assert!(d.path().join("dst.bak").exists());
        assert!(restore(&mut staged), "the previous file is restored");
        assert_eq!(std::fs::read(&dst).unwrap(), b"old");
        assert!(
            !d.path().join("dst.bak").exists(),
            "a failed install consumes the backup it restores from"
        );

        // no previous destination: the new file is removed instead
        let fresh = d.path().join("fresh");
        let step = Step {
            src: d.path().join("src"),
            dst: fresh.clone(),
        };
        let (tmp, _) = paths(&step).unwrap();
        let mut staged = stage(&step, tmp).unwrap();
        install(&mut staged).unwrap();
        assert_eq!(std::fs::read(&fresh).unwrap(), b"new");
        assert!(restore(&mut staged));
        assert!(!fresh.exists(), "a new file is removed when its step fails");
    }

    #[test]
    fn a_downgrade_or_an_unordered_pair_needs_force() {
        assert_eq!(check_change(Some("v0.2.0"), "v0.3.0", false), Ok(None));
        assert!(
            check_change(Some("v0.3.0"), "v0.2.0", false)
                .unwrap_err()
                .contains("--force")
        );
        assert!(
            check_change(Some("v0.3.0"), "v0.2.0", true)
                .unwrap()
                .is_some()
        );
        assert!(check_change(Some("v0.3.0"), "abc1234", false).is_err());
        assert!(check_change(Some("v0.3.0"), "abc1234", true).is_ok());
        assert!(check_change(None, "v0.1.0", false).unwrap().is_some());
        assert!(
            check_change(Some("v0.3.0"), "v0.3.0", false)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn git_describe_versions_are_ordered_by_tag_then_commit_count() {
        assert_eq!(classify("v0.2.0", "v0.3.0"), Change::Upgrade);
        assert_eq!(classify("v0.3.0", "v0.2.0"), Change::Downgrade);
        assert_eq!(
            classify("v0.10.0", "v0.9.0"),
            Change::Downgrade,
            "numeric, not text"
        );
        assert_eq!(classify("v0.3.0", "v0.3.0-4-gabc1234"), Change::Upgrade);
        assert_eq!(classify("v0.3.0-4-gabc1234", "v0.3.0"), Change::Downgrade);
        assert_eq!(
            classify("v0.3.0-4-gabc1234", "v0.3.0-9-gdef5678"),
            Change::Upgrade
        );
        assert_eq!(classify("0.0.1", "v0.0.1"), Change::Same);
    }

    #[test]
    fn a_dirty_mark_does_not_change_the_order_of_a_clean_tag() {
        assert_eq!(classify("v0.3.0-dirty", "v0.3.0"), Change::Same);
        assert_eq!(classify("v0.3.0", "v0.4.0-dirty"), Change::Upgrade);
    }

    #[test]
    fn versions_that_cannot_be_ordered_are_unordered_unless_identical() {
        assert_eq!(classify("v0.3.0", "abc1234"), Change::Unordered);
        assert_eq!(classify("abc1234", "def5678"), Change::Unordered);
        assert_eq!(classify("abc1234", "abc1234"), Change::Same);
        assert_eq!(classify("v0.3.0-rc1", "v0.3.0"), Change::Unordered);
        // same tag and commit count, different commits: cannot say which is newer
        assert_eq!(
            classify("v0.3.0-4-gabc1234", "v0.3.0-4-gdef5678"),
            Change::Unordered
        );
    }

    #[test]
    fn the_release_version_comes_from_the_name_or_the_checked_header() {
        let d = tempfile::tempdir().unwrap();
        let rel = d.path().join("strata-v0.4.0-2-gabc1234-x86_64-linux");
        std::fs::create_dir_all(&rel).unwrap();
        assert_eq!(release_version(&rel).unwrap(), "v0.4.0-2-gabc1234");
        std::fs::write(
            rel.join("RELEASE.md"),
            "# strata v0.4.0-2-gabc1234 (x86_64, linux)\n",
        )
        .unwrap();
        assert_eq!(release_version(&rel).unwrap(), "v0.4.0-2-gabc1234");
        std::fs::write(rel.join("RELEASE.md"), "# strata v0.5.0 (x86_64, linux)\n").unwrap();
        assert!(
            release_version(&rel)
                .unwrap_err()
                .contains("not a consistent release")
        );
        let bare = d.path().join("strata-linux");
        std::fs::create_dir_all(&bare).unwrap();
        assert!(release_version(&bare).is_err());
    }

    #[test]
    fn the_header_is_read_from_the_first_line_only() {
        assert_eq!(
            version_header("# strata v0.2.0 (x86_64, linux)\n\nbody").as_deref(),
            Some("v0.2.0")
        );
        assert_eq!(version_header("release"), None);
        assert_eq!(version_header("\n# strata v0.2.0 (x)"), None);
    }
}
