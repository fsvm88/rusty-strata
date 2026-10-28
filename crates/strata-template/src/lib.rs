//! Chat template rendering (spec S03): runs the model's own Jinja template with Python-compatible `tojson`,
//! `trim` and `raise_exception`, bounded in time and recursion.

pub mod py_json;

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{AutoEscape, Environment, Error, ErrorKind, State, UndefinedBehavior, Value};
use strata_gguf::GgufSet;

const MARK: &str = "\u{1}strata-refused\u{1}";
const FUEL: u64 = 20_000_000;

/// Chat template failures.
#[derive(Debug, thiserror::Error)]
pub enum TemplateError {
    /// The template source does not compile.
    #[error("chat template does not compile: {0}")]
    Compile(String),
    /// Rendering failed (type errors, attribute access on undefined, fuel or recursion exhausted).
    #[error("chat template failed: {0}")]
    Render(String),
    /// The template called `raise_exception(msg)`: the request's messages are not acceptable (HTTP 400 with `msg`).
    #[error("{0}")]
    Refused(String),
    /// The GGUF has no `tokenizer.chat_template`.
    #[error("the model has no chat template (tokenizer.chat_template)")]
    NoTemplate,
}

/// Python's `str.isspace` set: Unicode White_Space plus U+001C..U+001F.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str(value)` for the scalar types whose spelling differs from minijinja's: floats (`1e-07`, `inf`) and `None`.
fn py_str(value: &Value) -> String {
    match value.kind() {
        ValueKind::None => "None".to_owned(),
        ValueKind::Number => match serde_json::to_value(value) {
            Ok(serde_json::Value::Number(n)) if n.is_f64() => {
                let x = n.as_f64().unwrap_or(f64::NAN);
                if x.is_nan() {
                    "nan".to_owned()
                } else if x.is_infinite() {
                    if x > 0.0 { "inf" } else { "-inf" }.to_owned()
                } else {
                    py_json::float_repr(x)
                }
            }
            _ => value.to_string(),
        },
        _ => value.to_string(),
    }
}

fn py_formatter(out: &mut minijinja::Output, state: &State, value: &Value) -> Result<(), Error> {
    if matches!(value.kind(), ValueKind::None | ValueKind::Number) {
        return out
            .write_str(&py_str(value))
            .map_err(|_| Error::new(ErrorKind::WriteFailure, "write failed"));
    }
    minijinja::escape_formatter(out, state, value)
}

fn trim(value: Value, chars: Option<String>) -> String {
    let s = value.to_string();
    match chars {
        Some(set) => s.trim_matches(|c| set.contains(c)).to_owned(),
        None => s.trim_matches(py_isspace).to_owned(),
    }
}

fn tojson(value: Value, kwargs: Kwargs) -> Result<String, Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    if ensure_ascii == Some(true) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson(ensure_ascii=true) is not supported",
        ));
    }
    kwargs.assert_all_used()?;
    let json = serde_json::to_value(&value)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    Ok(py_json::dumps(&json, indent, sort_keys.unwrap_or(false)))
}

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    source: String,
}

impl ChatTemplate {
    /// Compiles `source` with Jinja settings equivalent to Hugging Face's `apply_chat_template`
    /// (`trim_blocks`, `lstrip_blocks`, loop controls, no autoescape).
    ///
    /// # Errors
    /// [`TemplateError::Compile`].
    pub fn new(source: &str) -> Result<Self, TemplateError> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_keep_trailing_newline(false);
        env.set_undefined_behavior(UndefinedBehavior::Lenient);
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.set_fuel(Some(FUEL));
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", tojson);
        env.add_filter("trim", trim);
        env.add_filter("string", |v: Value| py_str(&v));
        env.set_formatter(py_formatter);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
            Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("{MARK}{msg}"),
            ))
        });
        env.add_template_owned("chat", source.to_owned())
            .map_err(|e| TemplateError::Compile(e.to_string()))?;
        Ok(Self {
            env,
            source: source.to_owned(),
        })
    }

    /// Takes the template from a model's GGUF (`tokenizer.chat_template`).
    ///
    /// # Errors
    /// [`TemplateError::NoTemplate`] or compile errors.
    pub fn from_gguf(set: &GgufSet) -> Result<Self, TemplateError> {
        Self::new(
            set.get_str("tokenizer.chat_template")
                .ok_or(TemplateError::NoTemplate)?,
        )
    }

    /// The template source.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Renders with `ctx` (a JSON object: `messages`, `tools`, `add_generation_prompt`, and extra template variables).
    ///
    /// # Errors
    /// [`TemplateError::Refused`] when the template rejects the messages, [`TemplateError::Render`] otherwise.
    pub fn render(&self, ctx: &serde_json::Value) -> Result<String, TemplateError> {
        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|e| TemplateError::Render(e.to_string()))?;
        tmpl.render(Value::from_serialize(ctx)).map_err(|e| {
            match e.detail().and_then(|d| d.strip_prefix(MARK)) {
                Some(msg) => TemplateError::Refused(msg.to_owned()),
                None => TemplateError::Render(format!("{e:#}")),
            }
        })
    }
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("source_bytes", &self.source.len())
            .finish()
    }
}
