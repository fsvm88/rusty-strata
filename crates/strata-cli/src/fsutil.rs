//! Filesystem helpers shared by the CLI commands (hardening pass 10).
//!
//! Backups and "keep the old file" copies go through [`copy_new`]: the destination is created exclusively after a
//! stale entry is removed, so a symlink planted at a predictable `.bak`/`.old` name is never followed. The temp-file
//! writers elsewhere do the same for their own names; this closes the remaining `fs::copy` sites.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::Path;

/// Copies `src` to `dst`, replacing `dst` but never following a symlink planted there.
///
/// # Errors
/// The I/O error of the remove, create, read, write or final `sync_all`.
pub fn copy_new(src: &Path, dst: &Path) -> io::Result<()> {
    match fs::remove_file(dst) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    let mut out = OpenOptions::new().write(true).create_new(true).open(dst)?;
    let mut input = File::open(src)?;
    io::copy(&mut input, &mut out)?;
    out.sync_all()
}

#[cfg(test)]
mod tests {
    use super::copy_new;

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
