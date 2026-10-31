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
        name: "STRATA_SPEC_GUMBEL",
        default: "unset: the config file's sampling.gumbel decides (off by default)",
        doc: "1 draws sampled tokens by Gumbel-max (spec S05-R010) instead of the Philox draw, 0 keeps the Philox draw; `serve --gumbel` overrides it. Greedy decoding ignores it.",
    },
    EnvVar {
        name: "STRATA_CACHE_MESSAGE_BOUNDARY",
        default: "unset: the config file's model.cache_message_boundary decides (off by default)",
        doc: "1 saves an extra prompt-cache checkpoint at the turn boundary before a short final message, 0 keeps it off (spec S10-R011, upstream's opt-in switch). `strata serve` reads it at startup.",
    },
    EnvVar {
        name: "STRATA_NO_SIMD",
        default: "unset: the AVX2 integer kernels are used when the CPU has AVX2",
        doc: "1 makes the engine use the scalar integer kernels (bit-identical results, slower). Read once per process by `strata-gguf` (spec S11-R010).",
    },
    EnvVar {
        name: "STRATA_INSTALL_DIR",
        default: "the data directory's models folder",
        doc: "Directory `strata models list` searches exclusively when set.",
    },
    EnvVar {
        name: "STRATA_DEBUG",
        default: "unset: MCP server stderr is kept only for error messages",
        doc: "1 logs the stderr lines of MCP servers at debug level (spec S12g-R006); the last 40 lines are kept for error text either way.",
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

/// Reads a `1` or `0` switch value, for a variable such as `STRATA_SPEC_GUMBEL`.
///
/// # Errors
/// [`ConfigError::Invalid`] naming `name` for any other text.
pub fn parse_switch(name: &str, text: &str) -> Result<bool, ConfigError> {
    match text.trim() {
        "1" => Ok(true),
        "0" => Ok(false),
        other => Err(ConfigError::Invalid(format!(
            "{name}: expected 1 or 0, not {other:?}"
        ))),
    }
}
