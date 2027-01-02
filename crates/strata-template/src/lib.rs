//! Chat template rendering (spec S03): runs the model's own Jinja template with Python-compatible `tojson`,
//! `trim` and `raise_exception`, bounded in time and recursion.

pub mod py_json;

use minijinja::value::{Kwargs, ValueKind};
use minijinja::{AutoEscape, Environment, Error, ErrorKind, State, UndefinedBehavior, Value};
use strata_gguf::GgufSet;

const MARK: &str = "\u{1}strata-refused\u{1}";
const FUEL: u64 = 20_000_000;
/// Largest rendered prompt accepted. A hostile template can repeat a string until the allocator gives up; the chat
/// pipeline refuses anything this big long before the tokenizer (and a real prompt is orders of magnitude smaller).
const MAX_RENDER_BYTES: usize = 8 << 20;
/// Recursion bound for Python-style `repr`/`str` of nested values. A minijinja `namespace()` can hold itself, which
/// used to recurse until the Rust stack overflowed (an abort, not a catchable template error).
const MAX_REPR_DEPTH: usize = 32;
/// Recursion bound for `tojson`: `serde_json`'s conversion and writer recurse once per level too.
const MAX_JSON_DEPTH: usize = 128;
/// Node budget for one `tojson`: a breadth-unbounded self-referential value must not build a gigabyte string.
const MAX_JSON_NODES: usize = 1 << 20;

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

/// Node budget for one `repr`/`str`: a self-referential value with two references per level is 2^depth nodes even
/// when the depth is capped, and the old code built the whole string before the output cap saw a byte.
const MAX_REPR_NODES: usize = 1 << 20;
/// Stack of the render thread: minijinja has no value-depth limit and drops values recursively, so a hostile template
/// that nests a value must not overflow the (8 MiB) caller stack and abort the process.
const RENDER_STACK_BYTES: usize = 64 << 20;

/// Python's `str(value)` for the scalar types whose spelling differs from minijinja's: floats (`1e-07`, `inf`) and `None`.
fn py_str(value: &Value) -> String {
    let mut budget = MAX_REPR_NODES;
    py_str_at(value, 0, &mut budget)
}

fn py_str_at(value: &Value, depth: usize, budget: &mut usize) -> String {
    match value.kind() {
        ValueKind::None => "None".to_owned(),
        // Python's `str(list)`/`str(dict)` is their `repr`; minijinja's display differs in quoting and spellings
        ValueKind::Seq | ValueKind::Map | ValueKind::Iterable => py_repr_at(value, depth, budget),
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

/// Python's `repr` of a string: single quotes unless the text holds `'` and no `"`; backslash, the quote and the C0 escapes.
fn py_repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr` of a template value: what `{{ list_or_mapping }}` prints (`str(list)` shows its items by `repr`).
fn py_repr(value: &Value) -> String {
    let mut budget = MAX_REPR_NODES;
    py_repr_at(value, 0, &mut budget)
}

fn py_repr_at(value: &Value, depth: usize, budget: &mut usize) -> String {
    if depth >= MAX_REPR_DEPTH || *budget == 0 {
        // a self-referential namespace (or any deep value) prints an ellipsis instead of overflowing the stack
        return "...".to_owned();
    }
    *budget -= 1;
    match value.kind() {
        ValueKind::String => py_repr_str(value.as_str().unwrap_or_default()),
        ValueKind::Bool => if value.is_true() { "True" } else { "False" }.to_owned(),
        ValueKind::Seq | ValueKind::Iterable => {
            let mut items = Vec::new();
            if let Ok(it) = value.try_iter() {
                for v in it {
                    items.push(py_repr_at(&v, depth + 1, budget));
                }
            }
            format!("[{}]", items.join(", "))
        }
        ValueKind::Map => {
            let mut items = Vec::new();
            if let Ok(it) = value.try_iter() {
                for k in it {
                    let v = value.get_item(&k).unwrap_or(Value::UNDEFINED);
                    let key = py_repr_at(&k, depth + 1, budget);
                    let val = py_repr_at(&v, depth + 1, budget);
                    items.push(format!("{key}: {val}"));
                }
            }
            format!("{{{}}}", items.join(", "))
        }
        _ => py_str_at(value, depth + 1, budget),
    }
}

fn py_formatter(
    out: &mut minijinja::Output,
    state: &mut State,
    value: &Value,
) -> Result<(), Error> {
    // `Iterable` too: a lazy concat (`l + [x]`) is not a `Seq`, and falling through to minijinja's `Display` recursed
    // through a self-referential value with no depth bound (a stack overflow, i.e. an abort, not a template error)
    if matches!(
        value.kind(),
        ValueKind::Seq | ValueKind::Iterable | ValueKind::Map
    ) {
        return out
            .write_str(&py_repr(value))
            .map_err(|_| Error::new(ErrorKind::WriteFailure, "write failed"));
    }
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
    // `indent * level` used to reach `String::repeat` with an absurd width (a `capacity overflow` panic, or a 400 MB
    // string at indent 1e8); a real template never needs more than sixteen spaces
    if indent.is_some_and(|i| i > 16) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson(indent=...) is at most 16",
        ));
    }
    kwargs.assert_all_used()?;
    // Both `serde_json::to_value` and the writer recurse per nesting level: bound the depth (and the node count) before
    // either runs, or a template that builds a 20k-deep list aborts the process.
    let mut budget = MAX_JSON_NODES;
    check_json_value(&value, 0, &mut budget)?;
    let json = serde_json::to_value(&value)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("tojson: {e}")))?;
    Ok(py_json::dumps(&json, indent, sort_keys.unwrap_or(false)))
}

/// Rejects a value that is nested deeper than [`MAX_JSON_DEPTH`] or has more than [`MAX_JSON_NODES`] nodes.
fn check_json_value(value: &Value, depth: usize, budget: &mut usize) -> Result<(), Error> {
    if depth > MAX_JSON_DEPTH {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson: the value is nested too deeply",
        ));
    }
    if *budget == 0 {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson: the value has too many items",
        ));
    }
    *budget -= 1;
    match value.kind() {
        ValueKind::Seq | ValueKind::Iterable => {
            if let Ok(items) = value.try_iter() {
                for item in items {
                    check_json_value(&item, depth + 1, budget)?;
                }
            }
        }
        ValueKind::Map => {
            if let Ok(keys) = value.try_iter() {
                for key in keys {
                    check_json_value(&key, depth + 1, budget)?;
                    let v = value.get_item(&key).unwrap_or(Value::UNDEFINED);
                    check_json_value(&v, depth + 1, budget)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// A `Write` sink that refuses more than [`MAX_RENDER_BYTES`]; minijinja turns the error into a render failure.
#[derive(Default)]
struct CappedOutput {
    buf: Vec<u8>,
    overflowed: bool,
}

impl std::io::Write for CappedOutput {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(b.len()) > MAX_RENDER_BYTES {
            self.overflowed = true;
            return Err(std::io::Error::other("render output too large"));
        }
        self.buf.extend_from_slice(b);
        Ok(b.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Days since 1970-01-01 to (year, month, day) in the proleptic Gregorian calendar (Hinnant's `civil_from_days`).
#[must_use]
pub fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Python `time.strftime` for the specifiers chat templates use (`%Y %y %m %d %e %H %M %S %j %b %B %a %A %p %I %%`) at `unix`
/// seconds, UTC. Any other specifier is an error rather than a guess.
fn strftime(fmt: &str, unix: i64) -> Result<String, Error> {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let days = unix.div_euclid(86_400);
    let secs = unix.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    let (hh, mm, ss) = (secs / 3600, secs % 3600 / 60, secs % 60);
    let wday = (days + 4).rem_euclid(7) as usize; // 1970-01-01 was a Thursday
    let yday = days - (days_from_civil(y, 1, 1)) + 1;
    let mut out = String::new();
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('Y') => out.push_str(&y.to_string()),
            Some('y') => out.push_str(&format!("{:02}", y.rem_euclid(100))),
            Some('m') => out.push_str(&format!("{m:02}")),
            Some('d') => out.push_str(&format!("{d:02}")),
            Some('e') => out.push_str(&format!("{d:2}")),
            Some('H') => out.push_str(&format!("{hh:02}")),
            Some('I') => out.push_str(&format!("{:02}", if hh % 12 == 0 { 12 } else { hh % 12 })),
            Some('M') => out.push_str(&format!("{mm:02}")),
            Some('S') => out.push_str(&format!("{ss:02}")),
            Some('p') => out.push_str(if hh < 12 { "AM" } else { "PM" }),
            Some('j') => out.push_str(&format!("{yday:03}")),
            Some('b') => out.push_str(&MONTHS[m as usize - 1][..3]),
            Some('B') => out.push_str(MONTHS[m as usize - 1]),
            Some('a') => out.push_str(&DAYS[wday][..3]),
            Some('A') => out.push_str(DAYS[wday]),
            // the composite specifiers glibc's strftime provides and HF templates use
            Some('F') => out.push_str(&format!("{y:04}-{m:02}-{d:02}")),
            Some('T') => out.push_str(&format!("{hh:02}:{mm:02}:{ss:02}")),
            Some('R') => out.push_str(&format!("{hh:02}:{mm:02}")),
            Some('D') => out.push_str(&format!("{m:02}/{d:02}/{:02}", y.rem_euclid(100))),
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('%') => out.push('%'),
            other => {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    format!(
                        "strftime_now: unsupported specifier %{}",
                        other.unwrap_or(' ')
                    ),
                ));
            }
        }
    }
    Ok(out)
}

/// Days since 1970-01-01 of a civil date (Hinnant's `days_from_civil`).
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = i64::from(if m > 2 { m - 3 } else { m + 9 });
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `from_json`: parses a JSON string (the template's `arguments` given as text).
fn from_json(text: String) -> Result<Value, Error> {
    serde_json::from_str::<serde_json::Value>(&text)
        .map(|v| Value::from(minijinja::value::Serde(v)))
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("from_json: {e}")))
}

/// Hugging Face chat templates may wrap an assistant turn in `{% generation %}` ... `{% endgeneration %}`, which only marks the
/// tokens a training run computes loss on (`return_assistant_tokens_mask`); rendering is unchanged. minijinja has no such
/// statement, so each tag becomes the equivalent `{% if true %}` / `{% endif %}` with the same whitespace-control flags.
fn without_generation_tags(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    // inside `{% raw %}` ... `{% endraw %}` everything is literal, including the generation tags
    let mut raw = false;
    while i < source.len() {
        let rest = &source[i..];
        if rest.starts_with("{%") {
            let Some(close) = tag_end(source, i + 2, "%}") else {
                out.push_str(rest);
                break;
            };
            let end = close + 2;
            let (lead, body, trail) = trim_split(&source[i + 2..close]);
            if raw {
                if body == "endraw" {
                    raw = false;
                }
                out.push_str(&source[i..end]);
            } else if body == "raw" {
                raw = true;
                out.push_str(&source[i..end]);
            } else if body == "generation" || body == "endgeneration" {
                let replacement = if body == "generation" {
                    "if true"
                } else {
                    "endif"
                };
                out.push_str("{%");
                out.push_str(lead);
                out.push(' ');
                out.push_str(replacement);
                out.push(' ');
                out.push_str(trail);
                out.push_str("%}");
            } else {
                out.push_str(&source[i..end]);
            }
            i = end;
        } else if rest.starts_with("{{") {
            let Some(close) = tag_end(source, i + 2, "}}") else {
                out.push_str(rest);
                break;
            };
            let end = close + 2;
            out.push_str(&source[i..end]);
            i = end;
        } else if rest.starts_with("{#") {
            let Some(off) = source[i + 2..].find("#}") else {
                out.push_str(rest);
                break;
            };
            let end = i + 2 + off + 2;
            out.push_str(&source[i..end]);
            i = end;
        } else {
            let len = rest.chars().next().map_or(1, char::len_utf8);
            out.push_str(&rest[..len]);
            i += len;
        }
    }
    out
}

/// The lead trim marker (`-` or `+`), the trimmed body and the trailing marker of a `{% ... %}` tag.
fn trim_split(inner: &str) -> (&str, &str, &str) {
    let lead = inner
        .chars()
        .next()
        .filter(|c| *c == '-' || *c == '+')
        .map_or("", |c| &inner[..c.len_utf8()]);
    let after = &inner[lead.len()..];
    let trail = after
        .chars()
        .next_back()
        .filter(|c| *c == '-' || *c == '+')
        .map_or("", |c| &after[after.len() - c.len_utf8()..]);
    (lead, after[..after.len() - trail.len()].trim(), trail)
}

/// The byte offset of `close` at or after `from`, ignoring occurrences inside a Jinja string literal (`'...'` or
/// `"..."`, with backslash escapes). Tags are ASCII-delimited, so scanning bytes is safe once a quote is not open.
fn tag_end(source: &str, from: usize, close: &str) -> Option<usize> {
    let bytes = source.as_bytes();
    let mut i = from;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            i += 1;
        } else if b == b'\'' || b == b'"' {
            quote = Some(b);
            i += 1;
        } else if bytes[i..].starts_with(close.as_bytes()) {
            return Some(i);
        } else {
            i += source[i..].chars().next().map_or(1, char::len_utf8);
        }
    }
    None
}

/// A compiled chat template.
pub struct ChatTemplate {
    env: Environment<'static>,
    source: String,
    /// The reasoning efforts the template validates against (see [`Self::accepted_efforts`]).
    efforts: Vec<String>,
}

/// The efforts a template accepts, read from its own check: a line that names `reasoning_effort` and holds
/// `not in ('a', 'b', ...)` (Qwen4: `xhigh, high, low, off`; Swift: `xhigh, medium, low`). Empty when the template has no such check
/// (gpt-oss prints the value, the DeepSeek V4 templates compare it against `max`/`high`).
fn declared_efforts(source: &str) -> Vec<String> {
    for line in source.lines() {
        if !line.contains("reasoning_effort") {
            continue;
        }
        let Some(at) = line.find("not in (") else {
            continue;
        };
        let rest = &line[at + "not in (".len()..];
        let Some(end) = rest.find(')') else { continue };
        let items: Vec<String> = rest[..end]
            .split(',')
            .map(|t| t.trim().trim_matches(|c| c == '\'' || c == '"').to_owned())
            .filter(|t| !t.is_empty())
            .collect();
        if !items.is_empty() {
            return items;
        }
    }
    Vec::new()
}

impl ChatTemplate {
    /// Compiles `source` with Jinja settings equivalent to Hugging Face's `apply_chat_template`
    /// (`trim_blocks`, `lstrip_blocks`, loop controls, no autoescape).
    ///
    /// # Errors
    /// [`TemplateError::Compile`].
    pub fn new(source: &str) -> Result<Self, TemplateError> {
        Self::new_at(source, None)
    }

    /// As [`Self::new`], with `strftime_now` (the date some templates print, e.g. gpt-oss's "Current date") reading
    /// `now_unix` seconds (UTC) instead of the system clock. For reproducible renders.
    ///
    /// # Errors
    /// [`TemplateError::Compile`].
    pub fn new_at(source: &str, now_unix: Option<i64>) -> Result<Self, TemplateError> {
        let mut env = Environment::new();
        env.add_function(
            "strftime_now",
            move |fmt: String| -> Result<String, Error> {
                let now = now_unix.unwrap_or_else(|| {
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs() as i64)
                });
                strftime(&fmt, now)
            },
        );
        env.add_filter("from_json", from_json);
        // Jinja's `length` of an undefined value is 0 (Python's `len(Undefined)`); minijinja raises
        env.add_filter("length", |v: Value| -> Result<usize, Error> {
            if v.is_undefined() {
                return Ok(0);
            }
            v.len().ok_or_else(|| {
                Error::new(
                    ErrorKind::InvalidOperation,
                    format!("cannot calculate length of value of type {}", v.kind()),
                )
            })
        });
        // Python's `None` is not iterable (minijinja's own `iterable` test says it is): templates guard `tools | length` with
        // `tools is iterable and ...`, and the server passes `tools = null` when a request has none
        env.add_test("iterable", |v: Value| -> bool {
            !v.is_none() && v.try_iter().is_ok()
        });
        let mut syntax = minijinja::syntax::SyntaxConfig::builder();
        syntax
            .trim_blocks(true)
            .lstrip_blocks(true)
            .keep_trailing_newline(false);
        env.set_syntax(
            syntax
                .build()
                .map_err(|e| TemplateError::Compile(e.to_string()))?,
        );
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
        env.add_template_owned("chat", without_generation_tags(source))
            .map_err(|e| TemplateError::Compile(e.to_string()))?;
        Ok(Self {
            env,
            source: source.to_owned(),
            efforts: declared_efforts(source),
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

    /// The `reasoning_effort` values the template accepts, in the order it lists them; empty when it declares none.
    #[must_use]
    pub fn accepted_efforts(&self) -> &[String] {
        &self.efforts
    }

    /// Turns the request's `reasoning_effort` (a string in `ctx`) into what this model's template takes (spec S12a-R010).
    /// The API passes the client's value as given; what it means for a model is decided here, from the efforts the template
    /// declares ([`Self::accepted_efforts`]):
    /// - a value the template accepts is kept;
    /// - `none|off|minimal|disabled|false` become `off` when the template has it, else the effort is dropped and
    ///   `enable_thinking` is set to `false` (unless the request set it);
    /// - `high|xhigh|max|maximum` become the template's `xhigh`, else its `high`; `medium` becomes `medium`, else `high`;
    /// - anything else is left as it is (the template refuses it, or prints it when it does not validate).
    ///
    /// A context without a string `reasoning_effort` is left alone.
    pub fn resolve_effort(&self, ctx: &mut serde_json::Value) {
        use serde_json::Value as J;
        let Some(obj) = ctx.as_object_mut() else {
            return;
        };
        let Some(J::String(raw)) = obj.get("reasoning_effort") else {
            return;
        };
        let r = raw.trim().to_ascii_lowercase();
        let has = |v: &str| self.efforts.iter().any(|a| a == v);
        let pick = |c: &[&str]| c.iter().find(|v| has(v)).map(|v| (*v).to_owned());
        let out = if has(&r) {
            Some(r)
        } else {
            match r.as_str() {
                "none" | "off" | "minimal" | "disabled" | "false" => {
                    has("off").then(|| "off".to_owned())
                }
                "high" | "xhigh" | "max" | "maximum" => Some(pick(&["xhigh", "high"]).unwrap_or(r)),
                "medium" => Some(pick(&["medium", "high"]).unwrap_or(r)),
                _ => Some(r),
            }
        };
        match out {
            Some(v) => {
                obj.insert("reasoning_effort".into(), J::String(v));
            }
            None => {
                obj.remove("reasoning_effort");
                obj.entry("enable_thinking").or_insert(J::Bool(false));
            }
        }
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
        let wrapped = self.wrapped_tools(ctx);
        let ctx = wrapped.as_ref().unwrap_or(ctx);
        // A template can build a deep value with a few loop iterations (`{% set ns.x = [ns.x] %}`), and minijinja
        // drops values recursively with no value-depth limit of its own. Render on a large stack so the depth
        // reachable inside the fuel budget cannot abort the process; the filters still cap `repr`/`tojson` depth.
        std::thread::scope(|s| {
            std::thread::Builder::new()
                .name("strata-template".into())
                .stack_size(RENDER_STACK_BYTES)
                .spawn_scoped(s, || self.render_inner(ctx))
                .map_err(|e| TemplateError::Render(format!("cannot start the render thread: {e}")))?
                .join()
                .unwrap_or_else(|p| std::panic::resume_unwind(p))
        })
    }

    /// The context with each tool as `{"type": "function", "function": ...}`, for a Harmony template that reads
    /// `tool.function` (S12a-R018). `None` when the template or the tools need no change: other templates get the
    /// function objects as they are.
    fn wrapped_tools(&self, ctx: &serde_json::Value) -> Option<serde_json::Value> {
        if !(self.source.contains("<|channel|>") && self.source.contains("tool = tool.function")) {
            return None;
        }
        let tools = ctx.get("tools")?.as_array()?;
        if tools.iter().all(|t| t.get("function").is_some()) {
            return None;
        }
        let wrapped = tools
            .iter()
            .map(|t| {
                if t.get("function").is_some() {
                    t.clone()
                } else {
                    serde_json::json!({"type": "function", "function": t})
                }
            })
            .collect();
        let mut ctx = ctx.clone();
        ctx["tools"] = serde_json::Value::Array(wrapped);
        Some(ctx)
    }

    fn render_inner(&self, ctx: &serde_json::Value) -> Result<String, TemplateError> {
        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|e| TemplateError::Render(e.to_string()))?;
        // A capped writer: minijinja's fuel bounds VM instructions, not bytes (a single `'x' * 100000000` would OOM
        // before `render` returned). The writer's error becomes a normal render error.
        let mut out = CappedOutput::default();
        if let Err(e) = tmpl.render_captured_to(Value::from(minijinja::value::Serde(ctx)), &mut out)
        {
            // minijinja wraps a writer error as a bare "failed to write output"; name the real reason
            if out.overflowed {
                return Err(TemplateError::Render(format!(
                    "the rendered prompt is larger than {} MiB",
                    MAX_RENDER_BYTES >> 20
                )));
            }
            return Err(match e.detail().and_then(|d| d.strip_prefix(MARK)) {
                Some(msg) => TemplateError::Refused(msg.to_owned()),
                None => TemplateError::Render(format!("{e:#}")),
            });
        }
        String::from_utf8(out.buf)
            .map_err(|_| TemplateError::Render("the rendered prompt is not UTF-8".to_owned()))
    }
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("source_bytes", &self.source.len())
            .finish()
    }
}
