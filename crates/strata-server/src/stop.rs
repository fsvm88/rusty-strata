//! Stop-string handling (spec S12 cluster 19): cut the answer at the earliest stop string, holding back only a tail
//! that could still become one.

/// OpenAI allows at most this many stop strings.
pub const MAX_STOP: usize = 4;

/// Extracts the stop strings of a request (`stop` as string/list, or Anthropic's `stop_sequences`).
///
/// # Errors
/// A message for a 400 response when the value has the wrong shape or too many entries.
pub fn stop_strings(req: &serde_json::Value) -> Result<Vec<String>, String> {
    let (key, v) = if let Some(v) = req.get("stop").filter(|v| !v.is_null()) {
        ("stop", v)
    } else if let Some(v) = req.get("stop_sequences").filter(|v| !v.is_null()) {
        ("stop_sequences", v)
    } else {
        return Ok(Vec::new());
    };
    let list: Vec<&serde_json::Value> = match v {
        serde_json::Value::String(_) if key == "stop" => vec![v],
        serde_json::Value::Array(a) => a.iter().collect(),
        _ => {
            return Err(if key == "stop" {
                "stop must be a string or a list of strings".to_owned()
            } else {
                "stop_sequences must be a list of strings".to_owned()
            });
        }
    };
    let mut out = Vec::new();
    for x in &list {
        out.push(
            x.as_str()
                .ok_or_else(|| format!("{key} must contain only strings"))?
                .to_owned(),
        );
    }
    if key == "stop" && out.len() > MAX_STOP {
        return Err(format!("stop takes at most {MAX_STOP} strings"));
    }
    out.retain(|s| !s.is_empty());
    Ok(out)
}

/// Streaming matcher: feed text deltas, get the text that is safe to send.
#[derive(Debug, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
    /// The stop string that ended the stream, once matched.
    pub hit: Option<String>,
}

impl StopMatcher {
    /// A matcher for `stops` (empty strings are ignored).
    #[must_use]
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
            hit: None,
        }
    }

    /// Feeds text; returns what can be emitted now. After a match nothing more is returned.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let buf = format!("{}{text}", self.held);
        let first = self
            .stops
            .iter()
            .filter_map(|s| buf.find(s.as_str()).map(|i| (i, s)))
            .min_by_key(|&(i, _)| i);
        if let Some((i, s)) = first {
            self.hit = Some(s.clone());
            self.held.clear();
            return buf[..i].to_owned();
        }
        // longest suffix of buf that is a proper prefix of some stop string
        let mut keep = 0;
        for s in &self.stops {
            for k in (keep + 1..s.len().min(buf.len() + 1)).rev() {
                if s.is_char_boundary(k)
                    && buf.is_char_boundary(buf.len() - k)
                    && buf.ends_with(&s[..k])
                {
                    keep = k;
                    break;
                }
            }
        }
        self.held = buf[buf.len() - keep..].to_owned();
        buf[..buf.len() - keep].to_owned()
    }

    /// Ends the stream: releases a held tail that never became a stop string.
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}
