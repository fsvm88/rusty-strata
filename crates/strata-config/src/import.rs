//! Converts an upstream `strata-<model>.json` run config to our TOML (spec S13-R002). Best effort: what we implement
//! is mapped, everything else is listed in the warnings, and values that fail validation are dropped with a warning.

use serde_json::{Map, Value};
use toml_edit::{DocumentMut, Item, Table, value};

use crate::mcp::py_str;
use crate::{Config, ConfigError};

/// The result of an import.
#[derive(Debug)]
pub struct Imported {
    /// The new config file text.
    pub toml: String,
    /// What was not carried over, or changed, and why.
    pub warnings: Vec<String>,
}

/// Upstream top-level keys with a direct counterpart: (upstream key, our dotted key).
const DIRECT: &[(&str, &str)] = &[
    ("model_name", "model.name"),
    ("aliases", "model.aliases"),
    ("host", "server.host"),
    ("port", "server.port"),
    ("api_key", "server.api_key"),
    ("cors_origins", "server.cors_origins"),
    ("trusted_origins", "server.trusted_origins"),
    ("allowed_hosts", "server.allowed_hosts"),
    ("api_monitor", "server.api_monitor"),
    ("open_browser", "server.open_browser"),
    ("tool_call_recovery", "server.tool_call_recovery"),
    ("codex_thread_titles", "server.codex_thread_titles"),
    ("lazy_load", "lifecycle.lazy_load"),
    ("idle_unload_s", "lifecycle.idle_unload_s"),
    ("engine_silence_s", "lifecycle.engine_silence_s"),
    ("reasoning_budget_tokens", "reasoning.budget_tokens"),
    ("fit_max_tokens", "reasoning.fit_max_tokens"),
    ("anthropic_thinking", "reasoning.anthropic_thinking"),
    ("effort_position", "reasoning.effort_position"),
];

/// Upstream keys that exist only for its Python/C++ engine process.
const ENGINE_ONLY: &[&str] = &[
    "exe",
    "cwd",
    "tokenizer",
    "log",
    "lib_dirs",
    "backend",
    "env",
    "hip_ordinal",
];

fn to_item(v: &Value) -> Option<Item> {
    Some(match v {
        Value::Bool(b) => value(*b),
        Value::Number(n) => match n.as_i64() {
            Some(i) => value(i),
            None => value(n.as_f64()?),
        },
        Value::String(s) => value(s.as_str()),
        Value::Array(a) => {
            let mut arr = toml_edit::Array::new();
            for x in a {
                arr.push(x.as_str()?);
            }
            value(arr)
        }
        _ => return None,
    })
}

fn set(doc: &mut DocumentMut, key: &str, v: &Value) -> Result<(), String> {
    let (table, name) = key
        .split_once('.')
        .ok_or_else(|| format!("{key}: not a `table.name` key"))?;
    let item = to_item(v)
        .ok_or_else(|| format!("{key}: the value {v} has a shape this config cannot hold"))?;
    if !doc.contains_key(table) {
        doc[table] = Item::Table(Table::new());
    }
    doc[table][name] = item;
    Ok(())
}

/// Takes `--flag VALUE` out of an upstream `args` list. A following token that is itself a flag is not a value.
fn arg<'a>(args: &'a [Value], flag: &str) -> Option<&'a str> {
    let i = args.iter().position(|a| a.as_str() == Some(flag))?;
    args.get(i + 1)?.as_str().filter(|v| !v.starts_with("--"))
}

/// Imports an upstream JSON run config.
///
/// # Errors
/// [`ConfigError::Parse`] when the text is not a JSON object.
pub fn from_upstream_json(text: &str) -> Result<Imported, ConfigError> {
    let root: Value = serde_json::from_str(text)
        .map_err(|e| ConfigError::Parse(format!("not valid JSON: {e}")))?;
    let Value::Object(obj) = root else {
        return Err(ConfigError::Parse(
            "an upstream run config is a JSON object".into(),
        ));
    };
    let mut doc = DocumentMut::new();
    let mut warnings = Vec::new();
    // candidate (our key, value) pairs; each is validated on its own so one bad value does not sink the rest
    let mut candidates: Vec<(String, Value)> = Vec::new();
    for (up, ours) in DIRECT {
        if let Some(v) = obj.get(*up).filter(|v| !v.is_null()) {
            candidates.push(((*ours).to_owned(), v.clone()));
        }
    }
    if let Some(Value::Object(s)) = obj.get("sampling") {
        for (k, v) in s {
            candidates.push((format!("sampling.{k}"), v.clone()));
        }
    }
    if let Some(args) = obj.get("args").and_then(Value::as_array) {
        if let Some(p) = arg(args, "--native").or_else(|| arg(args, "--model")) {
            candidates.push(("model.path".into(), Value::from(p)));
        }
        if let Some(c) = arg(args, "--max-context").and_then(|c| c.parse::<u64>().ok()) {
            candidates.push(("model.context".into(), Value::from(c)));
        }
        let mut i = 0;
        while i < args.len() {
            let a = args[i].as_str().unwrap_or("");
            if a.starts_with("--") && !["--native", "--model", "--max-context"].contains(&a) {
                warnings.push(format!(
                    "engine option {a} was not carried over (no counterpart in this engine yet)"
                ));
            }
            i += 1;
        }
    }
    match obj.get("before_load") {
        Some(Value::Array(a)) if !a.is_empty() => candidates.push(("lifecycle.before_load".into(), Value::Array(a.clone()))),
        Some(Value::Null) | None => {}
        Some(_) => warnings.push(
            "before_load was not carried over: it must be a list (program, then arguments) because no shell runs it".into(),
        ),
    }
    for (key, v) in candidates {
        // validate through the same table the config loader uses by trying the document with the key added
        let mut trial = doc.clone();
        match set(&mut trial, &key, &v) {
            Ok(()) => {}
            Err(e) => {
                warnings.push(format!("{e}; not imported"));
                continue;
            }
        }
        match Config::from_toml(&trial.to_string()) {
            Ok(_) => doc = trial,
            Err(e) => warnings.push(format!("{e}; not imported")),
        }
    }
    import_mcp(&obj, &mut doc, &mut warnings)?;
    // Every DIRECT candidate was trial-parsed, but the MCP block is appended afterwards: validate the finished document
    // so `config import` never writes a file the server refuses to load.
    let toml = doc.to_string();
    Config::from_toml(&toml)
        .map_err(|e| ConfigError::Invalid(format!("the imported config is not valid: {e}")))?;
    let known: std::collections::BTreeSet<&str> = DIRECT
        .iter()
        .map(|(u, _)| *u)
        .chain([
            "sampling",
            "args",
            "before_load",
            "mcp",
            "mcp_servers",
            "mcpServers",
        ])
        .collect();
    for k in obj.keys() {
        if known.contains(k.as_str()) {
            continue;
        }
        warnings.push(if ENGINE_ONLY.contains(&k.as_str()) {
            format!("{k}: belongs to upstream's separate engine process; not needed")
        } else {
            format!("{k}: no counterpart yet; not imported")
        });
    }
    if obj.get("api_key").is_some_and(|v| !v.is_null()) {
        warnings.push("the config now holds an API key: save it with chmod 600 (or move it to an environment variable and use server.api_key_env)".into());
    }
    Ok(Imported { toml, warnings })
}

fn mcp_error(message: String) -> ConfigError {
    ConfigError::Invalid(message)
}

fn mcp_string(value: Option<&Value>, name: &str, key: &str) -> Result<Option<String>, ConfigError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(v) => Err(mcp_error(format!(
            "mcp_servers.{name}.{key}: expected text, not {v}"
        ))),
    }
}

fn mcp_args(value: Option<&Value>, name: &str) -> Result<Vec<String>, ConfigError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(a)) => {
            let mut out = Vec::with_capacity(a.len());
            for x in a {
                let Some(s) = x.as_str() else {
                    return Err(mcp_error(format!(
                        "mcp_servers.{name}.args: expected a list of text, not {x}"
                    )));
                };
                out.push(s.to_owned());
            }
            Ok(out)
        }
        Some(v) => Err(mcp_error(format!(
            "mcp_servers.{name}.args: expected a list of text, not {v}"
        ))),
    }
}

fn mcp_string_map(
    values: Option<&Value>,
    name: &str,
    key: &str,
    warnings: &mut Vec<String>,
) -> Result<toml_edit::Table, ConfigError> {
    let Some(map) = values.filter(|v| !v.is_null()) else {
        return Ok(toml_edit::Table::new());
    };
    let Value::Object(o) = map else {
        return Err(mcp_error(format!(
            "mcp_servers.{name}.{key}: expected an object of text values, not {map}"
        )));
    };
    let mut table = toml_edit::Table::new();
    for (k, v) in o {
        if !v.is_string() {
            warnings.push(format!(
                "mcp_servers.{name}.{key}.{k}: the value {v} is not a string; written as {:?}",
                py_str(v)
            ));
        }
        table.insert(k, value(py_str(v)));
    }
    Ok(table)
}

/// Maps the upstream run config's `mcp_servers`/`mcpServers` and `mcp` blocks to `[mcp.servers.NAME]` and `[mcp]`
/// (spec S12g-R004).
fn import_mcp(
    obj: &Map<String, Value>,
    doc: &mut DocumentMut,
    warnings: &mut Vec<String>,
) -> Result<(), ConfigError> {
    let mut entries: Vec<(String, Value)> = Vec::new();
    let mut index: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for block in ["mcp_servers", "mcpServers"] {
        let Some(v) = obj.get(block).filter(|v| !v.is_null()) else {
            continue;
        };
        let Value::Object(o) = v else {
            return Err(mcp_error(format!(
                "{block}: expected an object {{\"name\": {{...}}}}, not {v}"
            )));
        };
        for (name, entry) in o {
            if let Some(&i) = index.get(name) {
                entries[i].1 = entry.clone(); // mcpServers wins a same-named entry
            } else {
                index.insert(name.clone(), entries.len());
                entries.push((name.clone(), entry.clone()));
            }
        }
    }
    let mut mcp_table = Table::new();
    let mut server_tables = Table::new();
    server_tables.set_implicit(true);
    for (name, entry) in &entries {
        server_tables.insert(name, Item::Table(import_server(name, entry, warnings)?));
    }
    if !entries.is_empty() {
        mcp_table.insert("servers", Item::Table(server_tables));
    }
    if let Some(v) = obj.get("mcp").filter(|v| !v.is_null()) {
        let Value::Object(o) = v else {
            return Err(mcp_error(format!(
                "mcp: expected an object of settings, not {v}"
            )));
        };
        for (key, v) in o {
            match key.as_str() {
                "timeout_s" | "start_timeout_s" => {
                    let n = v.as_f64().filter(|x| *x > 0.0).ok_or_else(|| {
                        mcp_error(format!(
                            "mcp.{key}: expected a number of seconds > 0, not {v}"
                        ))
                    })?;
                    mcp_table.insert(key, value(n));
                }
                "max_result_chars" | "max_rounds" => {
                    let n = v.as_u64().filter(|x| *x >= 1).ok_or_else(|| {
                        mcp_error(format!("mcp.{key}: expected a positive integer, not {v}"))
                    })?;
                    let n = i64::try_from(n).map_err(|_| {
                        mcp_error(format!("mcp.{key}: {n} is too large for this config"))
                    })?;
                    mcp_table.insert(key, value(n));
                }
                _ => warnings.push(format!("mcp.{key}: unknown key; not imported")),
            }
        }
    }
    if !mcp_table.is_empty() {
        doc.insert("mcp", Item::Table(mcp_table));
    }
    Ok(())
}

fn import_server(
    name: &str,
    entry: &Value,
    warnings: &mut Vec<String>,
) -> Result<Table, ConfigError> {
    let Value::Object(o) = entry else {
        return Err(mcp_error(format!(
            "mcp_servers.{name}: expected an object, not {entry}"
        )));
    };
    let disabled = match o.get("disabled") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(v) => {
            return Err(mcp_error(format!(
                "mcp_servers.{name}.disabled: expected true or false, not {v}"
            )));
        }
    };
    // a disabled entry is imported as disabled and never started, so its transport is not validated (as in `mcp.rs`)
    if !disabled
        && let Some(Value::String(kind)) = o.get("type")
        && kind == "sse"
    {
        return Err(mcp_error(format!(
            "mcp_servers.{name}: uses the old SSE transport (\"type\": \"sse\"); Strata speaks Streamable HTTP"
        )));
    }
    let mut command = mcp_string(o.get("command"), name, "command")?;
    let url = mcp_string(o.get("url"), name, "url")?;
    if command.is_some() && url.is_some() {
        warnings.push(format!(
            "mcp_servers.{name}: both command and url are set; url is kept and command is ignored"
        ));
        command = None;
    }
    if !disabled && command.is_none() && url.is_none() {
        return Err(mcp_error(format!(
            "mcp_servers.{name}: needs command (a program to start) or url"
        )));
    }
    let args = mcp_args(o.get("args"), name)?;
    let env = mcp_string_map(o.get("env"), name, "env", warnings)?;
    let headers = mcp_string_map(o.get("headers"), name, "headers", warnings)?;
    let cwd = mcp_string(o.get("cwd"), name, "cwd")?;
    let mut t = Table::new();
    if let Some(c) = command {
        t.insert("command", value(c));
    }
    if !args.is_empty() {
        let mut a = toml_edit::Array::new();
        for s in args {
            a.push(s);
        }
        t.insert("args", value(a));
    }
    if !env.is_empty() {
        t.insert("env", Item::Table(env));
    }
    if let Some(c) = cwd {
        t.insert("cwd", value(c));
    }
    if let Some(u) = url {
        t.insert("url", value(u));
    }
    if !headers.is_empty() {
        t.insert("headers", Item::Table(headers));
    }
    if disabled {
        t.insert("disabled", value(true));
    }
    for key in o.keys() {
        if ![
            "command", "args", "env", "cwd", "url", "headers", "disabled", "type",
        ]
        .contains(&key.as_str())
        {
            warnings.push(format!(
                "mcp_servers.{name}.{key}: no counterpart; not imported"
            ));
        }
    }
    Ok(t)
}
