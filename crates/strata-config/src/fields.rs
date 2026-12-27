//! The table of every config field: kind, range, and whether (and how) the settings view may edit it.

use serde_json::Value;

use crate::ConfigError;

/// What a field holds.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Bool,
    /// Whole number in `lo..=hi`.
    Int(i64, Option<i64>),
    /// Number; `open` excludes `lo`.
    Num(f64, Option<f64>, bool),
    Enum(&'static [&'static str]),
    /// Whole number of at least 1, or the text `"auto"` (spec S09-R002).
    Prefill,
    /// List of non-empty names.
    Names,
    Text,
    TextList,
    /// Non-empty list whose first element (the program) is non-empty.
    Argv,
}

pub(crate) struct Field {
    pub key: &'static str,
    pub kind: Kind,
    /// Help text when the settings view may edit the field.
    pub editable: Option<&'static str>,
}

const fn f(key: &'static str, kind: Kind) -> Field {
    Field {
        key,
        kind,
        editable: None,
    }
}
const fn e(key: &'static str, kind: Kind, help: &'static str) -> Field {
    Field {
        key,
        kind,
        editable: Some(help),
    }
}

/// Editable fields come first, in the settings view's order.
pub(crate) static FIELDS: &[Field] = &[
    e(
        "sampling.temperature",
        Kind::Num(0.0, None, false),
        "Default temperature for requests that send none (0 = greedy)",
    ),
    e(
        "sampling.top_p",
        Kind::Num(0.0, Some(1.0), true),
        "Default top_p for requests that send none",
    ),
    e(
        "sampling.top_k",
        Kind::Int(1, Some(64)),
        "Default top_k for requests that send none (1-64)",
    ),
    e(
        "sampling.min_p",
        Kind::Num(0.0, Some(1.0), false),
        "Default min_p for requests that send none",
    ),
    e(
        "reasoning.budget_tokens",
        Kind::Int(0, None),
        "Cap the thinking of every request at this many tokens (0 or empty: no cap)",
    ),
    e(
        "reasoning.fit_max_tokens",
        Kind::Bool,
        "Shorten a max_tokens that does not fit the context instead of answering 400",
    ),
    e(
        "reasoning.anthropic_thinking",
        Kind::Enum(&["model", "on_request"]),
        "Anthropic requests that do not ask for thinking: think as the model does (model) or not (on_request)",
    ),
    e(
        "reasoning.effort_position",
        Kind::Enum(&["start", "end"]),
        "Where a non-default reasoning effort goes: start (the default) or end (keeps the cache when it changes)",
    ),
    e(
        "model.aliases",
        Kind::Names,
        "Other model names the server lists and answers to (comma-separated)",
    ),
    e(
        "lifecycle.idle_unload_s",
        Kind::Num(0.0, None, false),
        "Unload the model after this many seconds without requests (0 or empty: never)",
    ),
    e(
        "lifecycle.lazy_load",
        Kind::Bool,
        "Start without loading the model; the first request loads it",
    ),
    e(
        "lifecycle.engine_silence_s",
        Kind::Num(0.0, None, false),
        "End a request when the engine says nothing for this long (0 = wait)",
    ),
    e(
        "server.api_monitor",
        Kind::Bool,
        "Keep the last 100 requests' prompts and answers in memory for the monitor page",
    ),
    e(
        "server.open_browser",
        Kind::Bool,
        "Open the chat page in the browser when the model is ready",
    ),
    f(
        "sampling.presence_penalty",
        Kind::Num(-2.0, Some(2.0), false),
    ),
    f(
        "sampling.frequency_penalty",
        Kind::Num(-2.0, Some(2.0), false),
    ),
    f("sampling.seed", Kind::Int(0, Some(i64::MAX))),
    f("sampling.gumbel", Kind::Bool),
    f("log.level", Kind::Text),
    f("log.format", Kind::Enum(&["text", "json"])),
    f("log.file", Kind::Text),
    f("metrics.file", Kind::Text),
    f("metrics.max_size_mib", Kind::Int(1, None)),
    f("metrics.keep", Kind::Int(0, Some(1000))),
    f("model.path", Kind::Text),
    f("model.name", Kind::Text),
    f("model.context", Kind::Int(1, None)),
    // every spelling `KvFormat::parse` accepts (`serve --kv` and `bench --kv` take the same set)
    f(
        "model.kv",
        Kind::Enum(&[
            "f32", "fp32", "f16", "fp16", "int8", "q8_0", "q8", "q4", "q4_0", "k8v4",
        ]),
    ),
    f("model.lookup_draft", Kind::Int(0, Some(16))),
    f("model.mtp", Kind::Text),
    f("mtp.draft_vocab", Kind::Text),
    f("model.prefill", Kind::Prefill),
    f("model.prompt_cache", Kind::Int(0, Some(64))),
    f("model.prompt_cache_mib", Kind::Int(0, None)),
    f("model.prompt_cache_every", Kind::Int(0, None)),
    f("model.prompt_cache_root", Kind::Int(0, None)),
    f("model.prompt_cache_tail", Kind::Bool),
    f("model.cache_message_boundary", Kind::Bool),
    f("model.threads", Kind::Int(1, Some(256))),
    f("model.cpu_set", Kind::Enum(&["ccd", "ccd-smt", "none"])),
    f(
        "model.rope_scaling",
        Kind::Enum(&["none", "linear", "yarn"]),
    ),
    f("model.rope_scale", Kind::Num(1.0, None, false)),
    f("model.rope_freq_base", Kind::Num(1.0, None, true)),
    f("model.rope_freq_scale", Kind::Num(0.0, None, false)),
    f("model.yarn_orig_ctx", Kind::Num(1.0, None, false)),
    f("model.yarn_ext_factor", Kind::Num(0.0, None, false)),
    f("model.yarn_attn_factor", Kind::Num(0.0, None, true)),
    f("model.yarn_beta_fast", Kind::Num(0.0, None, true)),
    f("model.yarn_beta_slow", Kind::Num(0.0, None, true)),
    f(
        "speculation.accept",
        Kind::Enum(&["exact", "coupled", "probabilistic"]),
    ),
    f("speculation.adaptive", Kind::Bool),
    f("speculation.min_p", Kind::Num(0.0, Some(1.0), false)),
    f("server.host", Kind::Text),
    f("server.tool_call_recovery", Kind::Bool),
    f("server.codex_thread_titles", Kind::Bool),
    f("server.slot_save_path", Kind::Text),
    f("server.port", Kind::Int(1, Some(65535))),
    f("server.api_key", Kind::Text),
    f("server.api_key_env", Kind::Text),
    f("lifecycle.before_load", Kind::Argv),
    f("server.cors_origins", Kind::TextList),
    f("server.trusted_origins", Kind::TextList),
    f("server.allowed_hosts", Kind::TextList),
    f(
        "device.kind",
        Kind::Enum(&["cpu", "gpu", "auto", "hip", "vulkan"]),
    ),
    f("device.vram_reserve_mib", Kind::Int(0, Some(1 << 20))),
    f("device.vram_budget_mib", Kind::Int(1, Some(1 << 20))),
    f("device.vram_governor", Kind::Bool),
    // 0 is for nemochonk only; the other engines refuse it when they are chosen (S27-R018)
    f("device.expert_cache_mib", Kind::Int(0, Some(1 << 20))),
    f("device.kv_resident", Kind::Int(1, Some(1 << 20))),
    f("device.expert_adapt_every", Kind::Int(1, Some(1 << 40))),
    f("device.expert_adapt_max_swaps", Kind::Int(1, Some(1 << 20))),
    f("device.expert_profile_save", Kind::Text),
    f(
        "device.expert_profile_save_every",
        Kind::Num(0.0, None, false),
    ),
    f("device.expert_profile", Kind::Text),
    f("device.expert_segment_mib", Kind::Int(64, Some(1 << 20))),
    f("mcp.timeout_s", Kind::Num(0.0, None, true)),
    f("mcp.start_timeout_s", Kind::Num(0.0, None, true)),
    f("mcp.max_result_chars", Kind::Int(1, None)),
    f("mcp.max_rounds", Kind::Int(1, None)),
];

pub(crate) fn find(key: &str) -> Option<&'static Field> {
    FIELDS.iter().find(|f| f.key == key)
}

fn shown(v: &Value) -> String {
    v.to_string()
}

/// A model's name without the white space around it, when it has 1 to 128 bytes.
fn model_name(name: &str) -> Option<&str> {
    Some(name.trim()).filter(|n| (1..=128).contains(&n.len()))
}

/// Checks `v` against the field's kind; returns the normalised value (names become a list).
pub(crate) fn check(key: &str, kind: Kind, v: &Value) -> Result<Value, ConfigError> {
    let bad =
        |what: String| ConfigError::Invalid(format!("{key}: expected {what}, not {}", shown(v)));
    match kind {
        Kind::Bool => v
            .is_boolean()
            .then(|| v.clone())
            .ok_or_else(|| bad("true or false".into())),
        Kind::Int(lo, hi) => {
            let range = hi.map_or_else(
                || format!("at least {lo}"),
                |h| format!("at least {lo} and at most {h}"),
            );
            let n = v.as_i64().or_else(|| {
                v.as_f64()
                    .filter(|x| x.fract() == 0.0 && x.abs() < 9e15)
                    .map(|x| x as i64)
            });
            match n {
                Some(n) if n >= lo && hi.is_none_or(|h| n <= h) => Ok(Value::from(n)),
                _ => Err(bad(format!("a whole number, {range}"))),
            }
        }
        Kind::Num(lo, hi, open) => {
            let range = format!(
                "a finite number{} {lo}{}",
                if open { " more than" } else { " at least" },
                hi.map_or_else(String::new, |h| format!(" and at most {h}"))
            );
            match v.as_f64() {
                Some(x)
                    if v.is_number()
                        && x.is_finite()
                        && (if open { x > lo } else { x >= lo })
                        && hi.is_none_or(|h| x <= h) =>
                {
                    Ok(v.clone())
                }
                _ => Err(bad(range)),
            }
        }
        Kind::Enum(choices) => match v.as_str() {
            Some(s) if choices.contains(&s) => Ok(v.clone()),
            _ => Err(bad(format!("one of {}", choices.join(", ")))),
        },
        Kind::Prefill => match v {
            Value::String(s) if s == "auto" => Ok(v.clone()),
            _ => match v.as_u64() {
                Some(n) if n >= 1 => Ok(v.clone()),
                _ => Err(bad("a whole number of at least 1, or \"auto\"".into())),
            },
        },
        Kind::Names => {
            // the comma form may have empty parts ("a, b,"), a list may not
            let names: Option<Vec<&str>> = match v {
                Value::String(s) => Some(s.split(',').filter(|x| !x.trim().is_empty()).collect()),
                Value::Array(a) => a.iter().map(Value::as_str).collect(),
                _ => None,
            };
            names
                .and_then(|n| n.into_iter().map(model_name).collect::<Option<Vec<_>>>())
                .map(|n| Value::Array(n.into_iter().map(Value::from).collect()))
                .ok_or_else(|| bad("a list of model names of at most 128 bytes each".into()))
        }
        Kind::Text => v
            .is_string()
            .then(|| v.clone())
            .ok_or_else(|| bad("text".into())),
        Kind::Argv => match v {
            Value::Array(a)
                if !a.is_empty()
                    && a.iter().all(|x| x.as_str().is_some())
                    && a[0].as_str().is_some_and(|p| !p.is_empty()) =>
            {
                Ok(v.clone())
            }
            _ => Err(bad("a list: the program, then its arguments".into())),
        },
        Kind::TextList => match v {
            Value::Array(a) if a.iter().all(Value::is_string) => Ok(v.clone()),
            _ => Err(bad("a list of text".into())),
        },
    }
}

fn lookup<'a>(tree: &'a Value, key: &str) -> Option<&'a Value> {
    key.split('.').try_fold(tree, |t, k| t.get(k))
}

/// Validates every known field present in a parsed tree.
pub(crate) fn check_tree(tree: &Value) -> Result<(), ConfigError> {
    for field in FIELDS {
        // A present key always has a value: TOML has no null, and a non-finite float (`inf`/`nan`) reaches the
        // `serde_json::Value` tree as null. Checking it as null rejects it instead of silently skipping validation.
        if let Some(v) = lookup(tree, field.key) {
            // A TOML float that is whole (`model.context = 3.0`) is accepted by `check`, which normalises a JSON
            // number for the settings API, but `toml_edit` deserialises `u64`/`i64` from an integer only: the second
            // parse would fail with a serde message instead of the field's own. Refuse it here, where the tree still
            // says the value was written as a float.
            if matches!(field.kind, Kind::Int(..)) && v.is_f64() {
                return Err(ConfigError::Invalid(format!(
                    "{}: expected a whole number, not {v}",
                    field.key
                )));
            }
            // model.aliases must be a real list in a file (the comma form is for the settings view only)
            if matches!(field.kind, Kind::Names) && !v.is_array() {
                return Err(ConfigError::Invalid(format!(
                    "{}: expected a list of model names, not {v}",
                    field.key
                )));
            }
            check(field.key, field.kind, v)?;
        }
    }
    Ok(())
}

/// The value of `key` in a JSON tree, if set.
pub(crate) fn value_of(tree: &Value, key: &str) -> Value {
    lookup(tree, key).cloned().unwrap_or(Value::Null)
}

pub(crate) fn view_kind(kind: Kind) -> &'static str {
    match kind {
        Kind::Bool => "bool",
        Kind::Int(..) | Kind::Num(..) => "number",
        Kind::Enum(_) => "enum",
        Kind::Names => "names",
        Kind::Text | Kind::TextList | Kind::Argv | Kind::Prefill => "text",
    }
}

pub(crate) fn choices(kind: Kind) -> Option<Value> {
    match kind {
        Kind::Enum(c) => Some(Value::Array(c.iter().map(|s| Value::from(*s)).collect())),
        _ => None,
    }
}

/// Numbers compare by value, everything else structurally.
pub(crate) fn same(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) if a.is_number() && b.is_number() => x == y,
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::{Kind, check};
    use serde_json::json;

    // covers S13-R004
    #[test]
    fn names_are_trimmed_in_both_forms() {
        let names = |v| check("model.aliases", Kind::Names, &v).ok();
        assert_eq!(names(json!(" a , b,, ")), Some(json!(["a", "b"])));
        assert_eq!(names(json!([" a ", "b"])), Some(json!(["a", "b"])));
        assert_eq!(
            (names(json!("")), names(json!([]))),
            (Some(json!([])), Some(json!([])))
        );
        // the limit is on the name, not on the white space around it
        let long = "x".repeat(128);
        for v in [json!(format!(" {long} ")), json!([format!(" {long} ")])] {
            assert_eq!(names(v), Some(json!([long])));
        }
        for v in [
            json!(format!("{long}x")),
            json!([format!("{long}x")]),
            json!([" "]),
            json!([1]),
            json!(1),
        ] {
            assert_eq!(names(v.clone()), None, "{v}");
        }
    }
}
