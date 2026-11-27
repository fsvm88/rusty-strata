//! JSON response formats at the HTTP boundary: prompt once, validate before delivery (spec S12e).
//!
//! The engine has no grammar decoder. A failed generation is an error, never retried and never returned as a
//! successful structured answer.

use std::fmt;

use jsonschema::Validator;
use serde::de::{self, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value, json};

use crate::error::ApiError;

/// A prepared `response_format`: the prompt directive plus the validator for the answer.
pub struct Format {
    validator: Validator,
    directive: String,
}

impl fmt::Debug for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Format").finish_non_exhaustive()
    }
}

const TOOLS_SUFFIX: &str = "\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is what you write once you are done with the tools.";

/// Most local `$ref` hops `only_objects` follows. A schema with a longer chain is refused as "not objects": the
/// chain is a graph, so a hostile body could otherwise recurse until the stack overflows (S12e-R002).
const MAX_SCHEMA_REF_DEPTH: usize = 256;

/// True when every value `node` accepts is a JSON object (spec S12e-R002).
fn only_objects(node: &Value, root: &Value, refs: &mut Vec<String>) -> bool {
    only_objects_at(node, root, refs, 0)
}

fn only_objects_at(node: &Value, root: &Value, refs: &mut Vec<String>, depth: usize) -> bool {
    if depth > MAX_SCHEMA_REF_DEPTH {
        return false;
    }
    let Some(obj) = node.as_object() else {
        return false;
    };
    if obj.get("type").and_then(Value::as_str) == Some("object") {
        return true;
    }
    if let Some(r) = obj.get("$ref").and_then(Value::as_str)
        && r.starts_with('#')
        && !refs.iter().any(|x| x == r)
    {
        let mut target = root;
        for part in r[1..].split('/').skip(1) {
            let part = part.replace("~1", "/").replace("~0", "~");
            match target.get(&part) {
                Some(t) => target = t,
                None => return false,
            }
        }
        refs.push(r.to_owned());
        let ok = only_objects_at(target, root, refs, depth + 1);
        refs.pop();
        return ok;
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(b) = obj.get(key).and_then(Value::as_array)
            && !b.is_empty()
            && b.iter().all(|x| only_objects_at(x, root, refs, depth + 1))
        {
            return true;
        }
    }
    obj.get("allOf")
        .and_then(Value::as_array)
        .is_some_and(|b| b.iter().any(|x| only_objects_at(x, root, refs, depth + 1)))
}

fn has_remote_ref(v: &Value) -> bool {
    match v {
        Value::Object(o) => o.iter().any(|(k, v)| {
            ((k == "$ref" || k == "$dynamicRef") && v.as_str().is_some_and(|s| !s.starts_with('#')))
                || has_remote_ref(v)
        }),
        Value::Array(a) => a.iter().any(has_remote_ref),
        _ => false,
    }
}

impl Format {
    /// Parses a chat `response_format` (`None` for absent or `text`).
    ///
    /// # Errors
    /// 400 for anything malformed, unsupported or incompatible (spec S12e-R001..R004).
    pub fn parse(rf: Option<&Value>, with_tools: bool) -> Result<Option<Self>, ApiError> {
        let bad = |m: &str| Err(ApiError::invalid(m));
        let Some(rf) = rf.filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        let Some(obj) = rf.as_object() else {
            return bad("response_format must be an object");
        };
        let schema = match obj.get("type").and_then(Value::as_str) {
            Some("text") => return Ok(None),
            Some("json_object") => json!({"type": "object"}),
            Some("json_schema") => {
                let Some(spec) = obj.get("json_schema").and_then(Value::as_object) else {
                    return bad("response_format.json_schema needs a schema object");
                };
                let Some(schema) = spec.get("schema").filter(|s| s.is_object()) else {
                    return bad("response_format.json_schema needs a schema object");
                };
                if !spec
                    .get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|n| !n.is_empty())
                {
                    return bad("response_format.json_schema needs a name");
                }
                if spec.get("strict").is_some_and(|s| !s.is_boolean()) {
                    return bad("response_format.json_schema.strict must be boolean");
                }
                if !only_objects(schema, schema, &mut Vec::new()) {
                    return bad(
                        "response_format schema must accept only JSON objects at its root (type object, or anyOf/oneOf of object schemas)",
                    );
                }
                schema.clone()
            }
            _ => return bad("response_format.type must be text, json_object or json_schema"),
        };
        if has_remote_ref(&schema) {
            return bad("response_format supports only local schema references (#...)");
        }
        let validator = jsonschema::validator_for(&schema)
            .map_err(|e| ApiError::invalid(format!("invalid response_format schema: {e}")))?;
        let compact = serde_json::to_string(&schema).unwrap_or_default();
        let mut directive = format!(
            "OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. No Markdown, headings, code fences, commentary, or text outside the JSON. Use every required field, correct types, and only allowed fields. Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n{compact}"
        );
        if with_tools {
            directive.push_str(TOOLS_SUFFIX);
        }
        Ok(Some(Self {
            validator,
            directive,
        }))
    }

    /// Adds the directive to the first system message, or inserts one (spec S12e-R005).
    pub fn inject(&self, messages: &mut Vec<Value>) {
        if let Some(first) = messages.first_mut()
            && first.get("role").and_then(Value::as_str) == Some("system")
        {
            match first.get_mut("content") {
                Some(Value::Array(parts)) => {
                    parts.push(json!({"type": "text", "text": self.directive}));
                }
                Some(Value::String(s)) => {
                    s.push_str("\n\n");
                    s.push_str(&self.directive);
                }
                _ => first["content"] = json!(format!("\n\n{}", self.directive)),
            }
            return;
        }
        messages.insert(0, json!({"role": "system", "content": self.directive}));
    }

    /// Checks a finished answer and returns its canonical compact JSON (spec S12e-R006..R008).
    ///
    /// # Errors
    /// 502 `structured_output_failed`.
    pub fn validate(&self, text: &str, finish: &str) -> Result<String, ApiError> {
        if finish != "stop" {
            return Err(ApiError::structured(format!(
                "structured output was incomplete (finish_reason={finish}); increase the output budget"
            )));
        }
        let value = parse_strict(extract_json(text))
            .map_err(|e| ApiError::structured(format!("model did not return valid JSON: {e}")))?;
        if let Some(err) = self.validator.iter_errors(&value).next() {
            return Err(ApiError::structured(format!(
                "model output failed the JSON Schema at {}: {err}",
                err.instance_path()
            )));
        }
        serde_json::to_string(&value)
            .map_err(|e| ApiError::structured(format!("model did not return valid JSON: {e}")))
    }
}

/// Code fence stripped, then the first balanced object (spec S12e-R006).
fn extract_json(text: &str) -> &str {
    let mut s = text.trim();
    if s.starts_with("```")
        && let Some(nl) = s.find('\n')
        && let Some(end) = s[nl + 1..].find("```")
    {
        s = s[nl + 1..nl + 1 + end].trim();
    }
    let Some(start) = s.find('{') else {
        return s;
    };
    let (mut depth, mut in_str, mut esc) = (0usize, false, false);
    for (i, ch) in s[start..].char_indices() {
        if in_str {
            match (esc, ch) {
                (true, _) => esc = false,
                (_, '\\') => esc = true,
                (_, '"') => in_str = false,
                _ => {}
            }
        } else {
            match ch {
                '"' => in_str = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &s[start..=start + i];
                    }
                }
                _ => {}
            }
        }
    }
    &s[start..]
}

/// A JSON value that refuses duplicate object keys.
struct Strict(Value);

impl<'de> de::Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Value;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_bool<E>(self, v: bool) -> Result<Value, E> {
                Ok(Value::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Value, E> {
                Ok(v.into())
            }
            fn visit_u64<E>(self, v: u64) -> Result<Value, E> {
                Ok(v.into())
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Value, E> {
                serde_json::Number::from_f64(v)
                    .map(Value::Number)
                    .ok_or_else(|| E::custom("number out of range"))
            }
            fn visit_str<E>(self, v: &str) -> Result<Value, E> {
                Ok(Value::String(v.to_owned()))
            }
            fn visit_unit<E>(self) -> Result<Value, E> {
                Ok(Value::Null)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
                let mut out = Vec::new();
                while let Some(Strict(v)) = a.next_element()? {
                    out.push(v);
                }
                Ok(Value::Array(out))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Value, A::Error> {
                let mut out = Map::new();
                while let Some((k, Strict(v))) = a.next_entry::<String, Strict>()? {
                    if out.contains_key(&k) {
                        return Err(de::Error::custom(format!("duplicate JSON key: {k}")));
                    }
                    out.insert(k, v);
                }
                Ok(Value::Object(out))
            }
        }
        d.deserialize_any(V).map(Strict)
    }
}

fn parse_strict(text: &str) -> Result<Value, serde_json::Error> {
    serde_json::from_str::<Strict>(text).map(|s| s.0)
}
