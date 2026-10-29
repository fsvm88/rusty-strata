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
        if self.config.server.api_key.is_some() && self.mode & 0o077 != 0 {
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
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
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

fn set(doc: &mut DocumentMut, key: &str, new: &Value) {
    let (table, name) = key.split_once('.').expect("dotted key");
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
