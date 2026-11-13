//! `[mcp]` and `[mcp.servers.*]` (spec S12g-R002) and the optional `--mcp-config` file (spec S12g-R003).
//!
//! The runtime reads only `[mcp]`; the upstream run-config keys `mcp_servers`/`mcpServers` are import-only (R004).
//! `env` and `headers` values are [`Secret`]s, so no `Debug` output of a config ever prints them.

use std::collections::BTreeMap;
use std::path::Path;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use crate::{ConfigError, Secret};

/// Default `mcp.timeout_s` (seconds): the `tools/call` deadline.
pub const DEFAULT_TIMEOUT_S: f64 = 60.0;
/// Default `mcp.start_timeout_s` (seconds): `initialize` and each `tools/list` page.
pub const DEFAULT_START_TIMEOUT_S: f64 = 120.0;
/// Default `mcp.max_result_chars` (Unicode code points).
pub const DEFAULT_MAX_RESULT_CHARS: u64 = 20_000;
/// Default `mcp.max_rounds` (tool-executing chat rounds).
pub const DEFAULT_MAX_ROUNDS: u64 = 8;

/// `[mcp]`.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpCfg {
    /// `tools/call` deadline in seconds (more than 0; default 60).
    pub timeout_s: Option<f64>,
    /// `initialize` and each `tools/list` page deadline in seconds (more than 0; default 120).
    pub start_timeout_s: Option<f64>,
    /// Cap on a tool result in Unicode code points (at least 1; default 20000).
    pub max_result_chars: Option<u64>,
    /// Tool-executing chat rounds (at least 1; default 8).
    pub max_rounds: Option<u64>,
    /// `[mcp.servers.NAME]` tables.
    #[serde(default)]
    pub servers: BTreeMap<String, McpServerCfg>,
}

/// One `[mcp.servers.NAME]` table.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerCfg {
    /// Program to start (stdio). Exactly one of `command` and `url` is required unless `disabled`.
    #[serde(default, deserialize_with = "de_command")]
    pub command: Option<String>,
    /// Arguments of `command`.
    #[serde(default, deserialize_with = "de_args")]
    pub args: Vec<String>,
    /// Extra environment variables of `command`; configured values win over the process environment.
    #[serde(default, deserialize_with = "de_env")]
    pub env: BTreeMap<String, Secret>,
    /// Working directory of `command`.
    #[serde(default, deserialize_with = "de_cwd")]
    pub cwd: Option<String>,
    /// Streamable HTTP endpoint (http or https). Exactly one of `command` and `url` is required unless `disabled`.
    #[serde(default, deserialize_with = "de_url")]
    pub url: Option<String>,
    /// Extra HTTP headers; configured values win over the transport's defaults.
    #[serde(default, deserialize_with = "de_headers")]
    pub headers: BTreeMap<String, Secret>,
    /// Omit the entry before transport validation.
    #[serde(default, deserialize_with = "de_disabled")]
    pub disabled: bool,
}

fn named_string<'de, D>(deserializer: D, key: &str) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Null => Ok(None),
        Value::String(s) => Ok(Some(s)),
        other => Err(D::Error::custom(format!(
            "{key}: expected text, not {other}"
        ))),
    }
}

fn de_command<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    named_string(deserializer, "command")
}

fn de_cwd<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    named_string(deserializer, "cwd")
}

fn de_url<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    named_string(deserializer, "url")
}

fn de_args<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Array(values) => values
            .into_iter()
            .map(|v| match v {
                Value::String(s) => Ok(s),
                other => Err(D::Error::custom(format!(
                    "args: expected a list of strings, not {other}"
                ))),
            })
            .collect(),
        other => Err(D::Error::custom(format!(
            "args: expected a list of strings, not {other}"
        ))),
    }
}

fn named_secret_map<'de, D>(
    deserializer: D,
    key: &str,
) -> Result<BTreeMap<String, Secret>, D::Error>
where
    D: Deserializer<'de>,
{
    match Value::deserialize(deserializer)? {
        Value::Object(values) => values
            .into_iter()
            .map(|(name, v)| match v {
                Value::String(s) => Ok((name, Secret::new(s))),
                other => Err(D::Error::custom(format!(
                    "{key}.{name}: expected text, not {other}"
                ))),
            })
            .collect(),
        other => Err(D::Error::custom(format!(
            "{key}: expected a table of text values, not {other}"
        ))),
    }
}

fn de_env<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, Secret>, D::Error> {
    named_secret_map(deserializer, "env")
}

fn de_headers<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, Secret>, D::Error> {
    named_secret_map(deserializer, "headers")
}

fn de_disabled<'de, D: Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    match Value::deserialize(deserializer)? {
        Value::Bool(b) => Ok(b),
        other => Err(D::Error::custom(format!(
            "disabled: expected true or false, not {other}"
        ))),
    }
}

impl McpServerCfg {
    /// Whether this server uses the Streamable HTTP transport.
    #[must_use]
    pub fn is_http(&self) -> bool {
        self.url.is_some()
    }

    fn validate(&self, name: &str) -> Result<(), ConfigError> {
        if self.disabled {
            return Ok(());
        }
        match (&self.command, &self.url) {
            (Some(_), Some(_)) => Err(ConfigError::Invalid(format!(
                "mcp.servers.{name}: set exactly one of command or url (both are set)"
            ))),
            (None, None) => Err(ConfigError::Invalid(format!(
                "mcp.servers.{name}: set exactly one of command or url (neither is set)"
            ))),
            (Some(command), None) => {
                if command.trim().is_empty() {
                    return Err(ConfigError::Invalid(format!(
                        "mcp.servers.{name}.command: expected a non-empty program name"
                    )));
                }
                Ok(())
            }
            (None, Some(url)) => {
                if !(url.starts_with("http://") || url.starts_with("https://")) {
                    return Err(ConfigError::Invalid(format!(
                        "mcp.servers.{name}.url: expected an http:// or https:// URL, not {url:?}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// The values after defaults are applied and the `--mcp-config` file is merged.
#[derive(Debug, Clone)]
pub struct ResolvedMcp {
    /// `tools/call` deadline in seconds.
    pub timeout_s: f64,
    /// `initialize` and each `tools/list` page deadline in seconds.
    pub start_timeout_s: f64,
    /// Cap on a tool result in Unicode code points.
    pub max_result_chars: u64,
    /// Tool-executing chat rounds.
    pub max_rounds: u64,
    /// Enabled servers in name order; the file's entries override the TOML ones.
    pub servers: Vec<(String, McpServerCfg)>,
}

impl McpCfg {
    /// Checks every server table (except disabled entries, which are omitted before validation).
    ///
    /// # Errors
    /// [`ConfigError::Invalid`] naming the server and key.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (key, value) in [
            ("timeout_s", self.timeout_s),
            ("start_timeout_s", self.start_timeout_s),
        ] {
            if let Some(value) = value
                && !(value.is_finite() && value > 0.0)
            {
                return Err(ConfigError::Invalid(format!(
                    "mcp.{key}: expected a finite number of seconds above 0, not {value}"
                )));
            }
        }
        for (name, server) in &self.servers {
            server.validate(name)?;
        }
        Ok(())
    }

    /// Applies the defaults and merges the optional `--mcp-config` file over the TOML servers.
    ///
    /// # Errors
    /// [`ConfigError`] for an invalid server or a bad file (the message names the path).
    pub fn resolved(&self, file: Option<&Path>) -> Result<ResolvedMcp, ConfigError> {
        let mut servers = BTreeMap::new();
        for (name, server) in &self.servers {
            if server.disabled {
                continue;
            }
            server.validate(name)?;
            servers.insert(name.clone(), server.clone());
        }
        if let Some(path) = file {
            for (name, server) in read_file(path)? {
                servers.insert(name, server);
            }
        }
        // An entry the external file disables overrides (and removes) a same-named TOML server, so the file's
        // `disabled` flag is not silently ignored on a name clash.
        servers.retain(|_, server| !server.disabled);
        for (name, server) in &servers {
            server.validate(name)?;
        }
        Ok(ResolvedMcp {
            timeout_s: self.timeout_s.unwrap_or(DEFAULT_TIMEOUT_S),
            start_timeout_s: self.start_timeout_s.unwrap_or(DEFAULT_START_TIMEOUT_S),
            max_result_chars: self.max_result_chars.unwrap_or(DEFAULT_MAX_RESULT_CHARS),
            max_rounds: self.max_rounds.unwrap_or(DEFAULT_MAX_ROUNDS),
            servers: servers.into_iter().collect(),
        })
    }
}

fn invalid(path: &Path, message: String) -> ConfigError {
    ConfigError::Invalid(format!("{}: {message}", path.display()))
}

fn opt_string(
    value: Option<&Value>,
    path: &Path,
    what: &str,
) -> Result<Option<String>, ConfigError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(v) => Err(invalid(path, format!("{what}: expected text, not {v}"))),
    }
}

/// Python `str()` for the scalar JSON values the upstream configs use, compact JSON for the rest.
pub(crate) fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

fn string_map(
    value: Option<&Value>,
    path: &Path,
    what: &str,
) -> Result<BTreeMap<String, Secret>, ConfigError> {
    match value {
        None | Some(Value::Null) => Ok(BTreeMap::new()),
        Some(Value::Object(o)) => Ok(o
            .iter()
            .map(|(k, v)| (k.clone(), Secret::new(py_str(v))))
            .collect()),
        Some(v) => Err(invalid(
            path,
            format!("{what}: expected an object of text values, not {v}"),
        )),
    }
}

fn file_server(name: &str, value: &Value, path: &Path) -> Result<McpServerCfg, ConfigError> {
    let Value::Object(o) = value else {
        return Err(invalid(
            path,
            format!("mcpServers.{name}: expected an object"),
        ));
    };
    let disabled = match o.get("disabled") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(v) => {
            return Err(invalid(
                path,
                format!("mcpServers.{name}.disabled: expected true or false, not {v}"),
            ));
        }
    };
    if disabled {
        // omitted before transport validation, as upstream does
        return Ok(McpServerCfg {
            disabled: true,
            ..McpServerCfg::default()
        });
    }
    if let Some(Value::String(kind)) = o.get("type")
        && kind == "sse"
    {
        return Err(invalid(
            path,
            format!(
                "mcpServers.{name}: uses the old SSE transport (\"type\": \"sse\"); Strata speaks Streamable HTTP"
            ),
        ));
    }
    let command = opt_string(
        o.get("command"),
        path,
        &format!("mcpServers.{name}.command"),
    )?;
    let url = opt_string(o.get("url"), path, &format!("mcpServers.{name}.url"))?;
    let cwd = opt_string(o.get("cwd"), path, &format!("mcpServers.{name}.cwd"))?;
    let args = match o.get("args") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for x in a {
                let Some(s) = x.as_str() else {
                    return Err(invalid(
                        path,
                        format!("mcpServers.{name}.args: expected a list of text, not {x}"),
                    ));
                };
                out.push(s.to_owned());
            }
            out
        }
        Some(v) => {
            return Err(invalid(
                path,
                format!("mcpServers.{name}.args: expected a list of text, not {v}"),
            ));
        }
    };
    let env = string_map(o.get("env"), path, &format!("mcpServers.{name}.env"))?;
    let headers = string_map(
        o.get("headers"),
        path,
        &format!("mcpServers.{name}.headers"),
    )?;
    let server = McpServerCfg {
        command,
        args,
        env,
        cwd,
        url,
        headers,
        disabled: false,
    };
    server
        .validate(name)
        .map_err(|e| invalid(path, e.to_string()))?;
    Ok(server)
}

/// Reads a Claude Desktop `--mcp-config` file: `{"mcpServers": {...}}` or `{"mcp_servers": {...}}`.
///
/// `mcpServers` wins when both blocks are present. `disabled: true` entries are omitted; a `"type": "sse"` entry is an
/// error (Streamable HTTP is required); any other `type` value is ignored.
///
/// # Errors
/// [`ConfigError`] naming the path.
pub fn read_file(path: &Path) -> Result<BTreeMap<String, McpServerCfg>, ConfigError> {
    let bytes =
        std::fs::read(path).map_err(|e| ConfigError::Io(format!("{}: {e}", path.display())))?;
    let text = String::from_utf8(bytes)
        .map_err(|e| ConfigError::Parse(format!("{}: not UTF-8: {e}", path.display())))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let root: Value = serde_json::from_str(text)
        .map_err(|e| ConfigError::Parse(format!("{}: not valid JSON: {e}", path.display())))?;
    let Value::Object(obj) = root else {
        return Err(invalid(path, "expected a JSON object".into()));
    };
    // a `null` under one spelling is "not set", not "set to nothing": the other spelling must still be read
    let block = obj
        .get("mcpServers")
        .filter(|v| !v.is_null())
        .or_else(|| obj.get("mcp_servers"));
    let Some(block) = block else {
        return Err(invalid(
            path,
            "expected {\"mcpServers\": {...}} or {\"mcp_servers\": {...}}".into(),
        ));
    };
    let Value::Object(entries) = block else {
        return Err(invalid(
            path,
            "the MCP servers must be an object {\"name\": {...}}".into(),
        ));
    };
    let mut out = BTreeMap::new();
    for (name, value) in entries {
        // disabled entries are kept so they can override (remove) a same-named TOML server; `resolved` drops them
        out.insert(name.clone(), file_server(name, value, path)?);
    }
    Ok(out)
}
