//! Filesystem helpers shared by the CLI commands (hardening pass 10).
//!
//! Backups and "keep the old file" copies go through [`copy_new`]: the destination is created exclusively after a
//! stale entry is removed, so a symlink planted at a predictable `.bak`/`.old` name is never followed. A file that is
//! written anew goes through [`replace_file`], which treats its temporary name the same way.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

fn remove_stale(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// Copies `src` to `dst`, replacing `dst` but never following a symlink planted there.
///
/// # Errors
/// The I/O error of the remove, create, read, write or final `sync_all`.
pub fn copy_new(src: &Path, dst: &Path) -> io::Result<()> {
    remove_stale(dst)?;
    let mut out = OpenOptions::new().write(true).create_new(true).open(dst)?;
    let mut input = File::open(src)?;
    io::copy(&mut input, &mut out)?;
    out.sync_all()
}

/// Writes `bytes` to `path` with the permissions `mode`, so that a crash leaves the old file or the new one, never a part: a
/// file beside it is written, synced and renamed over it. That file is created with its final mode, so a secret is not
/// readable by others even for a moment.
///
/// # Errors
/// The I/O error of any step; `path` is then as it was, and the file beside it is gone.
pub fn replace_file(path: &Path, bytes: &[u8], mode: u32) -> io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".strata-tmp");
    let tmp = PathBuf::from(tmp);
    remove_stale(&tmp)?;
    let write = || {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(mode)
            .open(&tmp)?;
        f.write_all(bytes)?;
        // the umask may have taken bits from the mode
        f.set_permissions(fs::Permissions::from_mode(mode))?;
        f.sync_all()?;
        fs::rename(&tmp, path)
    };
    if let Err(e) = write() {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    // the rename itself reaches the disk with the directory; the file is in place whatever that says
    if let Some(dir) = path.parent() {
        let _ = File::open(dir).and_then(|d| d.sync_all());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{copy_new, replace_file};

    #[test]
    fn a_replaced_file_has_the_new_bytes_and_the_mode_asked_for() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.toml");
        let mode = |p: &std::path::Path| p.metadata().unwrap().permissions().mode() & 0o777;
        for (bytes, m) in [(b"one", 0o644), (b"two", 0o600), (b"six", 0o666)] {
            replace_file(&path, bytes, m).unwrap();
            assert_eq!(std::fs::read(&path).unwrap(), bytes);
            assert_eq!(mode(&path), m, "{m:o}");
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);

        // a link planted at the temporary name is removed, and its target left alone
        let target = dir.path().join("target");
        std::fs::write(&target, b"keep me").unwrap();
        std::os::unix::fs::symlink(&target, dir.path().join("a.toml.strata-tmp")).unwrap();
        replace_file(&path, b"new", 0o600).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert_eq!(std::fs::read(&target).unwrap(), b"keep me");
    }

    #[test]
    fn a_file_that_cannot_be_replaced_leaves_nothing_behind() {
        let dir = tempfile::tempdir().unwrap();
        // a directory in the way: everything works up to the rename
        let path = dir.path().join("a.toml");
        std::fs::create_dir(&path).unwrap();
        std::fs::write(path.join("inside"), b"x").unwrap();
        assert!(replace_file(&path, b"new", 0o600).is_err());
        assert_eq!(std::fs::read(path.join("inside")).unwrap(), b"x");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn copy_new_replaces_a_file_and_does_not_follow_a_planted_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("src");
        let dst = dir.path().join("dst");
        std::fs::write(&src, b"old").unwrap();
        std::fs::write(&dst, b"previous").unwrap();
        copy_new(&src, &dst).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"old");

        // a symlink at the destination is removed, and its target is left alone
        let target = dir.path().join("target");
        std::fs::write(&target, b"keep me").unwrap();
        std::fs::remove_file(&dst).unwrap();
        std::os::unix::fs::symlink(&target, &dst).unwrap();
        std::fs::write(&src, b"new").unwrap();
        copy_new(&src, &dst).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"new");
        assert_eq!(std::fs::read(&target).unwrap(), b"keep me");
    }
}
