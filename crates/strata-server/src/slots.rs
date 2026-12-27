//! Session files for `POST /slots/0?action=save|restore` (spec S12f).

use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::Path;

use strata_gguf::GgufSet;

use crate::engine::SlotFail;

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

/// The model's vocabulary: the rows of its embedding table. A test tokenizer may report fewer (`tokenizer`, for a file without
/// the table).
pub(crate) fn vocab_rows(set: &GgufSet, tokenizer: usize) -> usize {
    set.tensor_info("token_embd.weight")
        .and_then(|t| t.dims.get(1).copied())
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(tokenizer)
}

/// Whether a live sequence of `tokens` tokens is a session worth a file (S12f-R005): it holds something, its state is known
/// (`failed` is false) and `logits` is the row after its last token. A request that was cancelled inside its prompt has none.
///
/// # Errors
/// [`SlotFail::Refused`] with the reason.
#[cfg_attr(
    not(any(feature = "gpu", feature = "hip", feature = "vulkan")),
    allow(dead_code)
)]
pub(crate) fn check_save(
    tokens: usize,
    failed: bool,
    logits: usize,
    vocab: usize,
) -> Result<(), SlotFail> {
    if tokens == 0 || failed {
        return Err(SlotFail::Refused("there is no session to save yet".into()));
    }
    if logits != vocab {
        return Err(SlotFail::Refused(
            "there is no session to save: the last request ended before its prompt was read".into(),
        ));
    }
    Ok(())
}

/// Whether the logits row of a session file fits the model (S12f-R005). A short one would be sampled from as it is, or fail the
/// next request instead of this one.
///
/// # Errors
/// [`SlotFail::Refused`] with both lengths.
pub(crate) fn check_restored(logits: usize, vocab: usize) -> Result<(), SlotFail> {
    if logits == vocab {
        return Ok(());
    }
    Err(SlotFail::Refused(format!(
        "the saved session has {logits} logits, the model has {vocab}"
    )))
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

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(r: Result<(), SlotFail>) -> Option<String> {
        match r {
            Err(SlotFail::Refused(m)) => Some(m),
            Err(e) => panic!("{e:?}"),
            Ok(()) => None,
        }
    }

    // covers S12f-R005
    #[test]
    fn a_session_is_saved_and_restored_only_with_its_whole_row() {
        assert_eq!(refused(check_save(5, false, 256, 256)), None);
        for (tokens, failed, logits, says) in [
            (0, false, 256, "yet"),
            (5, true, 256, "yet"),
            (5, false, 0, "before its prompt was read"),
            (5, false, 255, "before its prompt was read"),
        ] {
            let m = refused(check_save(tokens, failed, logits, 256)).unwrap();
            assert!(m.contains(says), "{tokens} {failed} {logits}: {m}");
        }
        assert_eq!(refused(check_restored(256, 256)), None);
        for n in [0, 255, 257] {
            let m = refused(check_restored(n, 256)).unwrap();
            assert!(
                m.contains(&format!("has {n} logits, the model has 256")),
                "{m}"
            );
        }
    }
}
