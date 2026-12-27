//! One MCP server of a JSON config (spec S12g-R004, R005): the types of its fields. Both readers, the import of an upstream run config and
//! `--mcp-config`, use it and keep their own policy: what is a warning, what a disabled server may leave out, and which place an error names.
use serde_json::{Map, Value};

/// An entry `{"command": ...}` or `{"url": ...}` and how errors name it.
pub(crate) struct Entry<'a> {
    fields: &'a Map<String, Value>,
    what: String,
}

impl<'a> Entry<'a> {
    /// The server `name` of `block`.
    ///
    /// # Errors
    /// All of this type's errors are a sentence that starts with the block, the server and the field.
    pub(crate) fn new(block: &str, name: &str, value: &'a Value) -> Result<Self, String> {
        let what = format!("{block}.{name}");
        match value {
            Value::Object(fields) => Ok(Self { fields, what }),
            v => Err(format!("{what}: expected an object, not {v}")),
        }
    }

    /// A field that is there; `null` is the same as leaving it out.
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.fields.get(key).filter(|v| !v.is_null())
    }

    fn wrong<T>(&self, key: &str, expected: &str, got: &Value) -> Result<T, String> {
        Err(format!(
            "{}.{key}: expected {expected}, not {got}",
            self.what
        ))
    }

    /// The fields' names.
    pub(crate) fn keys(&self) -> impl Iterator<Item = &'a String> {
        self.fields.keys()
    }

    pub(crate) fn disabled(&self) -> Result<bool, String> {
        match self.get("disabled") {
            None => Ok(false),
            Some(Value::Bool(b)) => Ok(*b),
            Some(v) => self.wrong("disabled", "true or false", v),
        }
    }

    /// Refuses the transport that Strata does not speak; any other `type` says nothing that `command` and `url` do not.
    pub(crate) fn check_transport(&self) -> Result<(), String> {
        if self.get("type").and_then(Value::as_str) == Some("sse") {
            return Err(format!(
                "{}: uses the old SSE transport (\"type\": \"sse\"); Strata speaks Streamable HTTP",
                self.what
            ));
        }
        Ok(())
    }

    pub(crate) fn text(&self, key: &str) -> Result<Option<String>, String> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(v) => self.wrong(key, "text", v),
        }
    }

    /// The arguments of the command.
    pub(crate) fn args(&self) -> Result<Vec<String>, String> {
        const LIST: &str = "a list of text";
        match self.get("args") {
            None => Ok(Vec::new()),
            Some(Value::Array(a)) => {
                let text = |v: &Value| match v.as_str() {
                    Some(s) => Ok(s.to_owned()),
                    None => self.wrong("args", LIST, v),
                };
                a.iter().map(text).collect()
            }
            Some(v) => self.wrong("args", LIST, v),
        }
    }

    /// The names and values of `env` or `headers`, whatever type a value has.
    pub(crate) fn pairs(
        &self,
        key: &str,
    ) -> Result<impl Iterator<Item = (&'a String, &'a Value)> + use<'a>, String> {
        let pairs = match self.get(key) {
            None => None,
            Some(Value::Object(o)) => Some(o),
            Some(v) => return self.wrong(key, "an object of text values", v),
        };
        Ok(pairs.into_iter().flatten())
    }
}

#[cfg(test)]
mod tests {
    use super::Entry;
    use serde_json::{Value, json};

    // covers S12g-R004
    #[test]
    fn a_missing_or_null_field_is_left_out() {
        for v in [
            json!({}),
            json!({"command": null, "args": null, "env": null, "disabled": null, "type": null}),
        ] {
            let e = Entry::new("mcpServers", "s", &v).unwrap();
            assert_eq!((e.disabled(), e.text("command")), (Ok(false), Ok(None)));
            assert_eq!(e.args(), Ok(Vec::new()));
            assert_eq!(e.pairs("env").unwrap().count(), 0);
            assert_eq!(e.check_transport(), Ok(()));
        }
    }

    // covers S12g-R004
    #[test]
    fn fields_are_read_by_type_and_errors_name_them() {
        let v = json!({"command": "run", "args": ["a", "b"], "env": {"N": 1, "T": "x"}, "disabled": true, "type": "stdio"});
        let e = Entry::new("mcpServers", "s", &v).unwrap();
        assert_eq!(
            (e.disabled(), e.text("command")),
            (Ok(true), Ok(Some("run".into())))
        );
        assert_eq!(e.args(), Ok(vec!["a".into(), "b".into()]));
        let env: Vec<(&str, &Value)> = e
            .pairs("env")
            .unwrap()
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        assert_eq!(env, [("N", &json!(1)), ("T", &json!("x"))]);
        assert_eq!((e.check_transport(), e.keys().count()), (Ok(()), 5));

        let v = json!({"url": 3, "args": ["a", 7], "env": [], "disabled": "no", "type": "sse"});
        let e = Entry::new("mcp_servers", "s", &v).unwrap();
        let says = |r: Result<(), String>, text: &str| {
            let error = r.unwrap_err();
            assert!(error.starts_with(text), "{error}");
        };
        says(
            e.text("url").map(drop),
            "mcp_servers.s.url: expected text, not 3",
        );
        says(
            e.args().map(drop),
            "mcp_servers.s.args: expected a list of text, not 7",
        );
        says(
            e.pairs("env").map(drop),
            "mcp_servers.s.env: expected an object of text values, not []",
        );
        says(
            e.disabled().map(drop),
            "mcp_servers.s.disabled: expected true or false, not \"no\"",
        );
        says(
            e.check_transport(),
            "mcp_servers.s: uses the old SSE transport",
        );
        says(
            Entry::new("mcpServers", "t", &json!([])).map(drop),
            "mcpServers.t: expected an object",
        );
    }
}
