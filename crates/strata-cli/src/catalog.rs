//! The model catalog: names for files `strata models pull` can download (spec S16-R004, S16-R006).
//!
//! The catalog is a TOML file the user owns (`<config dir>/strata/catalog.toml`, or `--catalog PATH`); nothing is
//! built in, because a built-in entry would be a claim about a remote file that this program cannot check.
//!
//! ```toml
//! [[model]]
//! name = "qwen3.6-35b-a3b-iq2"
//! url = "https://example.org/Qwen3.6-35B-A3B-UD-IQ2_M.gguf"
//! sha256 = "<64 hex digits>"
//! size_bytes = 11500000000
//! license = "Apache-2.0"
//! license_url = "https://www.apache.org/licenses/LICENSE-2.0"
//! arch = "qwen35moe"
//! ```

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// One downloadable model file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// Unique short name (case-insensitive).
    pub name: String,
    /// `https://` address of the `.gguf` file.
    pub url: String,
    /// File name to save as (default: from the URL).
    pub file: Option<String>,
    /// Expected sha256, 64 hex digits.
    pub sha256: Option<String>,
    /// Expected size in bytes.
    pub size_bytes: Option<u64>,
    /// License name, shown before downloading.
    pub license: Option<String>,
    /// Where the license text is.
    pub license_url: Option<String>,
    /// `general.architecture` of the model.
    pub arch: Option<String>,
    /// Memory hint in GiB.
    pub min_ram_gb: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    #[serde(default)]
    model: Vec<Entry>,
}

/// Why a catalog cannot be used.
#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    /// The file could not be read.
    #[error("{0}")]
    Io(String),
    /// The TOML is broken or has unknown keys.
    #[error("catalog is not valid: {0}")]
    Parse(String),
    /// Entries are wrong; one line per problem.
    #[error("catalog has problems:\n{}", .0.join("\n"))]
    Entries(Vec<String>),
}

/// Parses and validates a catalog.
///
/// # Errors
/// [`CatalogError`] naming every problem found.
pub fn parse(text: &str) -> Result<Vec<Entry>, CatalogError> {
    let file: File =
        toml_edit::de::from_str(text).map_err(|e| CatalogError::Parse(e.to_string()))?;
    let mut problems = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (i, e) in file.model.iter().enumerate() {
        let who = if e.name.is_empty() {
            format!("entry {}", i + 1)
        } else {
            format!("{:?}", e.name)
        };
        if e.name.is_empty() || e.name.contains(char::is_whitespace) || e.name.contains('/') {
            problems.push(format!(
                "{who}: the name must be a short word without spaces or slashes"
            ));
        } else if !seen.insert(e.name.to_lowercase()) {
            problems.push(format!("{who}: the name is used twice"));
        }
        // the rule the download itself follows
        if !e
            .url
            .parse()
            .is_ok_and(|uri| crate::http::uri_allowed(&uri))
        {
            problems.push(format!(
                "{who}: the url must start with https:// (plain http only to this computer)"
            ));
        }
        if let Some(h) = &e.sha256
            && !crate::download::is_sha256_hex(h)
        {
            problems.push(format!("{who}: sha256 must be 64 hexadecimal digits"));
        }
        if let Some(f) = &e.file
            && !f.to_ascii_lowercase().ends_with(".gguf")
        {
            problems.push(format!("{who}: file must end in .gguf"));
        }
        if e.license_url.is_some() && e.license.is_none() {
            problems.push(format!("{who}: license_url needs a license name"));
        }
    }
    if problems.is_empty() {
        Ok(file.model)
    } else {
        Err(CatalogError::Entries(problems))
    }
}

/// Default catalog location: `$XDG_CONFIG_HOME/strata/catalog.toml`, else `~/.config/strata/catalog.toml`.
#[must_use]
pub fn default_path(env: &dyn Fn(&str) -> Option<String>) -> Option<PathBuf> {
    env("XDG_CONFIG_HOME")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| env("HOME").map(|h| PathBuf::from(h).join(".config")))
        .map(|d| d.join("strata/catalog.toml"))
}

/// Reads a catalog file; a missing file at the default location is an empty catalog.
///
/// # Errors
/// [`CatalogError`].
pub fn load(path: &Path, must_exist: bool) -> Result<Vec<Entry>, CatalogError> {
    match std::fs::read_to_string(path) {
        Ok(t) => parse(&t),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !must_exist => Ok(Vec::new()),
        Err(e) => Err(CatalogError::Io(format!("{}: {e}", path.display()))),
    }
}

/// Finds an entry by name, ignoring case.
#[must_use]
pub fn find<'a>(entries: &'a [Entry], name: &str) -> Option<&'a Entry> {
    entries.iter().find(|e| e.name.eq_ignore_ascii_case(name))
}

/// The lines shown before a download: the license and where to read it.
#[must_use]
pub fn license_lines(e: &Entry) -> Vec<String> {
    match (&e.license, &e.license_url) {
        (Some(l), Some(u)) => vec![format!("License of {}: {l} ({u})", e.name)],
        (Some(l), None) => vec![format!("License of {}: {l}", e.name)],
        (None, _) => vec![format!(
            "License of {}: not stated in the catalog; check the source before using it",
            e.name
        )],
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    // covers S16-R004
    #[test]
    fn an_entry_takes_the_addresses_a_download_takes() {
        let takes =
            |url: &str| parse(&format!("[[model]]\nname = \"m\"\nurl = \"{url}\"\n")).is_ok();
        for url in [
            "https://example.org/m.gguf",
            "http://127.0.0.1:9000/m.gguf",
            "http://localhost/m.gguf",
            "http://[::1]:9000/m.gguf",
        ] {
            assert!(takes(url), "{url}");
        }
        for url in [
            "http://example.org/m.gguf",
            // names that only start like this computer's
            "http://127.0.0.1.example.org/m.gguf",
            "http://127.0.0.1@example.org/m.gguf",
            "ftp://example.org/m.gguf",
            "m.gguf",
            "",
        ] {
            assert!(!takes(url), "{url}");
        }
    }
}
