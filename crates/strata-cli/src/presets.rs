//! Launch presets: one small JSON file per preset in a directory (spec S14-R007). Not file-compatible with upstream.

use std::fs;
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

/// Launch choices worth remembering; `None` = use the default (or the command line).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Preset {
    /// Name (case preserved, unique ignoring case).
    pub name: String,
    /// Model path.
    pub model: Option<PathBuf>,
    /// Server config file.
    pub config: Option<PathBuf>,
    /// Context length.
    pub context: Option<u64>,
    /// `local` or `lan`.
    pub access: Option<String>,
    /// Port.
    pub port: Option<u16>,
    /// Unix time of the last launch with it.
    pub last_used: Option<u64>,
}

/// Preset errors.
#[derive(Debug, thiserror::Error)]
pub enum PresetError {
    /// Unusable name.
    #[error(
        "preset name must be 1-64 characters without / or control characters and not start with a dot"
    )]
    BadName,
    /// Another spelling exists.
    #[error("a preset named {0:?} already exists (names ignore case)")]
    Clash(String),
    /// No such preset or unreadable file.
    #[error("preset {0:?} is not saved or its file is damaged")]
    Missing(String),
    /// I/O.
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

fn valid(name: &str) -> bool {
    (1..=64).contains(&name.chars().count())
        && !name.starts_with('.')
        && !name.chars().any(|c| c == '/' || c.is_control())
}

fn to_json(p: &Preset) -> Value {
    json!({"name": p.name, "model": p.model, "config": p.config, "context": p.context, "access": p.access, "port": p.port, "last_used": p.last_used})
}

fn from_json(v: &Value) -> Option<Preset> {
    let name = v["name"].as_str()?;
    // a hand-edited file must not name a path (`../x`): every use joins the name to the preset directory
    if !valid(name) {
        return None;
    }
    Some(Preset {
        name: name.to_owned(),
        model: v["model"].as_str().map(PathBuf::from),
        config: v["config"].as_str().map(PathBuf::from),
        context: v["context"].as_u64(),
        access: v["access"].as_str().map(str::to_owned),
        port: v["port"].as_u64().and_then(|n| u16::try_from(n).ok()),
        last_used: v["last_used"].as_u64(),
    })
}

fn read(path: &Path) -> Option<Preset> {
    from_json(&serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?)
}

/// Every readable preset, sorted by lowercase name.
#[must_use]
pub fn list(dir: &Path) -> Vec<Preset> {
    let mut out: Vec<Preset> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .filter_map(|p| read(&p))
        .collect();
    out.sort_by_key(|p| p.name.to_lowercase());
    out
}

fn find(dir: &Path, name: &str) -> Option<Preset> {
    list(dir)
        .into_iter()
        .find(|p| p.name.eq_ignore_ascii_case(name))
}

/// Loads a preset by name (any case).
///
/// # Errors
/// [`PresetError::Missing`].
pub fn load(dir: &Path, name: &str) -> Result<Preset, PresetError> {
    find(dir, name).ok_or_else(|| PresetError::Missing(name.to_owned()))
}

/// Saves (or replaces) a preset atomically.
///
/// # Errors
/// [`PresetError`].
pub fn save(dir: &Path, p: &Preset) -> Result<(), PresetError> {
    if !valid(&p.name) {
        return Err(PresetError::BadName);
    }
    if let Some(other) = find(dir, &p.name).filter(|o| o.name != p.name) {
        return Err(PresetError::Clash(other.name));
    }
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.json", p.name));
    let tmp = dir.join(format!(".{}.json.tmp", p.name));
    match fs::remove_file(&tmp) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)?;
    f.write_all(
        serde_json::to_string_pretty(&to_json(p))
            .unwrap_or_default()
            .as_bytes(),
    )?;
    f.sync_all()?;
    fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600))?;
    fs::rename(tmp, path)?;
    Ok(())
}

/// Deletes a preset; `false` if there was none.
///
/// # Errors
/// I/O errors.
pub fn delete(dir: &Path, name: &str) -> Result<bool, PresetError> {
    // delete the file that was found: a file whose content names another preset (a rename, a hand edit) used to make
    // this remove a different path, or fail although the preset was found
    let path = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.extension().is_some_and(|x| x == "json")
                && read(p).is_some_and(|p| p.name.eq_ignore_ascii_case(name))
        });
    let Some(path) = path else {
        return Ok(false);
    };
    fs::remove_file(path)?;
    Ok(true)
}

/// Stamps `last_used`.
///
/// # Errors
/// [`PresetError`].
pub fn touch(dir: &Path, name: &str, now: u64) -> Result<(), PresetError> {
    let mut p = load(dir, name)?;
    p.last_used = Some(now);
    save(dir, &p)
}
