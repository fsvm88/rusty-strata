//! Converts an upstream `strata-<model>.json` run config to our TOML (spec S13-R002). Best effort: what we implement
//! is mapped, everything else is listed in the warnings, and values that fail validation are dropped with a warning.

use serde_json::Value;
use toml_edit::{DocumentMut, Item, Table, value};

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
    let (table, name) = key.split_once('.').expect("dotted");
    let item = to_item(v)
        .ok_or_else(|| format!("{key}: the value {v} has a shape this config cannot hold"))?;
    if !doc.contains_key(table) {
        doc[table] = Item::Table(Table::new());
    }
    doc[table][name] = item;
    Ok(())
}

/// Takes `--flag VALUE` out of an upstream `args` list.
fn arg<'a>(args: &'a [Value], flag: &str) -> Option<&'a str> {
    let i = args.iter().position(|a| a.as_str() == Some(flag))?;
    args.get(i + 1)?.as_str()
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
    let known: std::collections::BTreeSet<&str> = DIRECT
        .iter()
        .map(|(u, _)| *u)
        .chain(["sampling", "args", "before_load"])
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
    Ok(Imported {
        toml: doc.to_string(),
        warnings,
    })
}
