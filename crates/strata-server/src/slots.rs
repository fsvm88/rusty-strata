//! Session files for `POST /slots/0?action=save|restore` (spec S12f).

use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;

const WINDOWS_DEVICES: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

/// Why `name` is not one plain file name inside the slot directory (on Linux and Windows alike), or `None` (S12f-R002).
#[must_use]
pub fn filename_problem(name: &str) -> Option<&'static str> {
    if name.is_empty() {
        return Some("must be a non-empty string");
    }
    if name.len() > 200 {
        return Some("is too long (at most 200 bytes)");
    }
    if name.chars().any(|c| (c as u32) < 32 || c as u32 == 127) {
        return Some("must not contain control characters");
    }
    if name.chars().any(|c| "/\\:*?\"<>|".contains(c)) {
        return Some("must be a plain file name (no / \\ : * ? \" < > |)");
    }
    if name.starts_with('.') {
        return Some("must not start with a dot");
    }
    if name.ends_with(['.', ' ']) {
        return Some("must not end with a dot or a space");
    }
    let stem = name
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end_matches(' ')
        .to_lowercase();
    if WINDOWS_DEVICES.contains(&stem.as_str()) {
        return Some("names a Windows device");
    }
    None
}

/// Writes `bytes` to `path` through a temporary file in the same directory: fsync, then rename; mode 0600.
///
/// # Errors
/// I/O errors.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let tmp = dir.join(format!(
        ".{}.{}.tmp",
        path.file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        std::process::id()
    ));
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)?;
    let res = f
        .write_all(bytes)
        .and_then(|()| f.sync_all())
        .and_then(|()| std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600)));
    match res.and_then(|()| std::fs::rename(&tmp, path)) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}
