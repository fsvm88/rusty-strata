//! Every environment variable the program reads (spec S13-R007). Upstream has hundreds of undocumented `STRATA_*`
//! switches; here a variable exists only if it is listed below with its default and meaning, and a test fails when
//! the sources name a `STRATA_*` variable that is not listed.

use crate::ConfigError;

/// One supported variable.
#[derive(Debug, Clone, Copy)]
pub struct EnvVar {
    /// Variable name.
    pub name: &'static str,
    /// What happens when it is unset.
    pub default: &'static str,
    /// What it does.
    pub doc: &'static str,
}

/// The registry.
pub static REGISTRY: &[EnvVar] = &[
    EnvVar {
        name: "STRATA_API_KEY",
        default: "none (no key required on 127.0.0.1)",
        doc: "API key the server requires (`strata serve`), or the key `strata launch` passes to the server it starts.",
    },
    EnvVar {
        name: "STRATA_LOG",
        default: "info",
        doc: "Log filter for `strata serve` (tracing syntax: `warn`, `debug`, `strata::request=debug,info`). Logs go to stderr; requests log ids, sizes and timings, never prompts or keys.",
    },
    EnvVar {
        name: "STRATA_INSTALL_DIR",
        default: "the data directory's models folder",
        doc: "Directory `strata models list` searches exclusively when set.",
    },
];

/// Reads a registered variable through `lookup` (normally `std::env::var(..).ok()`); empty counts as unset.
///
/// # Errors
/// [`ConfigError::Invalid`] when `name` is not in [`REGISTRY`].
pub fn get(
    name: &str,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<String>, ConfigError> {
    if !REGISTRY.iter().any(|v| v.name == name) {
        return Err(ConfigError::Invalid(format!(
            "{name} is not a supported environment variable (see `strata env`)"
        )));
    }
    Ok(lookup(name).filter(|v| !v.is_empty()))
}
