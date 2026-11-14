//! A config file opened for the settings view: comment-preserving edits, atomic saves, a `.bak` of the old file.

use std::fs;
use std::io::Write;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use toml_edit::{DocumentMut, Item, Table, value};

use crate::fields::{self, FIELDS};
use crate::{Config, ConfigError};

/// A config file and its edit state.
#[derive(Debug)]
pub struct ConfigFile {
    path: PathBuf,
    doc: DocumentMut,
    mode: u32,
    config: Config,
}

fn io(path: &Path, e: &std::io::Error) -> ConfigError {
    ConfigError::Io(format!("{}: {e}", path.display()))
}

impl ConfigFile {
    /// Reads and validates `path`.
    ///
    /// # Errors
    /// [`ConfigError`].
    pub fn open(path: &Path) -> Result<Self, ConfigError> {
        let text = fs::read_to_string(path).map_err(|e| io(path, &e))?;
        let mode = fs::metadata(path)
            .map_err(|e| io(path, &e))?
            .permissions()
            .mode()
            & 0o777;
        let doc: DocumentMut = text
            .parse()
            .map_err(|e: toml_edit::TomlError| ConfigError::Parse(e.to_string()))?;
        let config = Config::from_toml(&text)?;
        Ok(Self {
            path: path.to_owned(),
            doc,
            mode,
            config,
        })
    }

    /// The parsed configuration.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Problems worth telling the user about (never contains secrets).
    #[must_use]
    pub fn warnings(&self) -> Vec<String> {
        let mut w = Vec::new();
        // MCP headers and env carry third-party tokens just as often as `server.api_key` does
        let mcp_secret = self.config.mcp.servers.values().any(|s| {
            !s.headers.is_empty()
                || !s.env.is_empty()
                || s.args
                    .iter()
                    .any(|a| a.to_ascii_lowercase().contains("key="))
        });
        if (self.config.server.api_key.is_some() || mcp_secret) && self.mode & 0o077 != 0 {
            w.push(format!(
                "{} holds an API key and is readable by other users (mode {:o}); run chmod 600 on it",
                self.path.display(),
                self.mode
            ));
        }
        w
    }

    fn tree(&self) -> Value {
        toml_edit::de::from_str(&self.doc.to_string()).unwrap_or(Value::Null)
    }

    /// `GET /config`: the editable keys with their values (`null` = unset, the default applies).
    #[must_use]
    pub fn view(&self) -> Value {
        let tree = self.tree();
        let keys: Vec<Value> = FIELDS
            .iter()
            .filter_map(|f| {
                let help = f.editable?;
                let mut o = json!({"key": f.key, "value": fields::value_of(&tree, f.key), "help": help, "kind": fields::view_kind(f.kind)});
                if let Some(c) = fields::choices(f.kind) {
                    o["choices"] = c;
                }
                Some(o)
            })
            .collect();
        json!({
            "file": self.path.file_name().map(|n| n.to_string_lossy().into_owned()),
            "keys": keys,
            "note": "Saved to the config file; used from the next start of the model."
        })
    }

    /// Applies `changes` (`null` removes a key). All values are checked first: one bad value changes nothing.
    /// Returns the keys whose value actually changed, in request order.
    ///
    /// # Errors
    /// [`ConfigError::Invalid`] naming the key.
    pub fn apply(&mut self, changes: &Map<String, Value>) -> Result<Vec<String>, ConfigError> {
        if changes.is_empty() {
            return Err(ConfigError::Invalid(
                r#"send {"set": {"<key>": <value or null>, ...}}"#.into(),
            ));
        }
        let tree = self.tree();
        let mut checked = Vec::new();
        for (key, v) in changes {
            let field = fields::find(key)
                .filter(|f| f.editable.is_some())
                .ok_or_else(|| {
                    ConfigError::Invalid(format!(
                        "{key:?} cannot be changed here (only the keys the settings view lists)"
                    ))
                })?;
            let new = if v.is_null() {
                Value::Null
            } else {
                match fields::check(key, field.kind, v)? {
                    Value::Array(a) if a.is_empty() => Value::Null,
                    ok => ok,
                }
            };
            checked.push((key.clone(), new));
        }
        let mut doc = self.doc.clone();
        let mut changed = Vec::new();
        for (key, new) in checked {
            if fields::same(&fields::value_of(&tree, &key), &new) {
                continue;
            }
            set(&mut doc, &key, &new);
            changed.push(key);
        }
        let config = Config::from_toml(&doc.to_string())?;
        self.doc = doc;
        self.config = config;
        Ok(changed)
    }

    /// Writes the file: the old one is kept as `<name>.bak`, the new one goes through a temporary file and a rename.
    ///
    /// # Errors
    /// [`ConfigError::Io`].
    pub fn save(&self) -> Result<(), ConfigError> {
        let with_suffix = |s: &str| {
            let mut n = self.path.clone().into_os_string();
            n.push(s);
            PathBuf::from(n)
        };
        let (bak, tmp) = (with_suffix(".bak"), with_suffix(".tmp"));
        if self.path.exists() {
            fs::copy(&self.path, &bak).map_err(|e| io(&bak, &e))?;
        }
        // the temp name is predictable: unlink a stale file (which removes a planted symlink, not its target) and
        // create exclusively, so a shared directory cannot redirect this write
        match fs::remove_file(&tmp) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(io(&tmp, &e)),
        }
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(self.mode)
            .open(&tmp)
            .map_err(|e| io(&tmp, &e))?;
        file.write_all(self.doc.to_string().as_bytes())
            .map_err(|e| io(&tmp, &e))?;
        file.sync_all().map_err(|e| io(&tmp, &e))?;
        fs::set_permissions(&tmp, fs::Permissions::from_mode(self.mode))
            .map_err(|e| io(&tmp, &e))?;
        fs::rename(&tmp, &self.path).map_err(|e| io(&self.path, &e))
    }
}

fn to_item(v: &Value) -> Item {
    match v {
        Value::Bool(b) => value(*b),
        Value::Number(n) => n
            .as_i64()
            .map_or_else(|| value(n.as_f64().unwrap_or(0.0)), value),
        Value::String(s) => value(s.as_str()),
        Value::Array(a) => {
            let mut arr = toml_edit::Array::new();
            for x in a {
                if let Some(s) = x.as_str() {
                    arr.push(s);
                }
            }
            value(arr)
        }
        _ => Item::None,
    }
}

/// `STRATA_*` names that mean a config key (spec S14-R008).
const ENV_ALIASES: &[(&str, &str)] = &[("STRATA_API_KEY", "server.api_key")];

/// Applies `--set KEY=VALUE` overrides to the config text `base` (empty for none) without saving anything.
/// `VALUE` is JSON when it parses as such (`true`, `8080`, `["a","b"]`), else a plain string. Names the server does
/// not know are returned as warnings, not refused (spec S14-R008); a known key with a bad value is an error.
///
/// # Errors
/// [`ConfigError::Invalid`] naming the key; [`ConfigError::Parse`] for a broken `base`.
pub fn with_overrides(base: &str, sets: &[String]) -> Result<(Config, Vec<String>), ConfigError> {
    let mut doc: DocumentMut = base
        .parse()
        .map_err(|e: toml_edit::TomlError| ConfigError::Parse(e.to_string()))?;
    let mut warnings = Vec::new();
    for item in sets {
        let (name, raw) = item
            .split_once('=')
            .ok_or_else(|| ConfigError::Invalid(format!("--set {item:?}: expected KEY=VALUE")))?;
        let name = name.trim();
        let key = ENV_ALIASES
            .iter()
            .find(|(env, _)| *env == name)
            .map_or(name, |(_, k)| *k);
        let Some(field) = fields::find(key) else {
            warnings.push(format!(
                "--set {name}: not a setting this server knows; ignored"
            ));
            continue;
        };
        let parsed =
            serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_owned()));
        // "8080" for a text key is the string, not the number
        let checked = fields::check(key, field.kind, &parsed).or_else(|e| match &parsed {
            Value::String(_) => Err(e),
            _ => fields::check(key, field.kind, &Value::String(raw.to_owned())),
        })?;
        set(&mut doc, key, &checked);
    }
    Ok((Config::from_toml(&doc.to_string())?, warnings))
}

fn set(doc: &mut DocumentMut, key: &str, new: &Value) {
    let Some((table, name)) = key.split_once('.') else {
        return; // every key of the schema is `table.name`; nothing to set otherwise
    };
    if new.is_null() {
        if let Some(t) = doc.get_mut(table).and_then(Item::as_table_mut) {
            t.remove(name);
            if t.is_empty() {
                doc.remove(table);
            }
        }
        return;
    }
    if !doc.contains_key(table) {
        doc[table] = Item::Table(Table::new());
    }
    doc[table][name] = to_item(new);
}
