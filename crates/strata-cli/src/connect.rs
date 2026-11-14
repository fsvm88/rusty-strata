//! `strata connect APP`: settings for other apps, filled in with this server's address, key, model and context
//! (spec S14-R009). Templates follow upstream `docs/DETAILS.md` (OpenCode, Claude Code, Codex CLI, chat apps).

use std::io;
use std::path::{Path, PathBuf};

use serde_json::json;

/// An app we can write settings for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum App {
    /// OpenCode (`opencode.jsonc`).
    OpenCode,
    /// Claude Code (environment only).
    ClaudeCode,
    /// Codex CLI (`~/.codex/config.toml`).
    Codex,
    /// Any "OpenAI-compatible" chat app.
    Chat,
    /// omp (print only: its settings format is not in upstream).
    Omp,
    /// pi (print only).
    Pi,
    /// Hermes (print only).
    Hermes,
    /// OpenClaw (print only).
    OpenClaw,
}

impl App {
    /// Every app, in listing order.
    pub const ALL: &'static [App] = &[
        App::OpenCode,
        App::ClaudeCode,
        App::Codex,
        App::Chat,
        App::Omp,
        App::Pi,
        App::Hermes,
        App::OpenClaw,
    ];

    /// The name used on the command line.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::OpenCode => "opencode",
            Self::ClaudeCode => "claude-code",
            Self::Codex => "codex",
            Self::Chat => "chat",
            Self::Omp => "omp",
            Self::Pi => "pi",
            Self::Hermes => "hermes",
            Self::OpenClaw => "openclaw",
        }
    }

    /// True for apps whose settings format upstream does not give: `connect` only prints for them, and
    /// `--write` and `--check` are refused (spec S14-R014, S14-R015).
    #[must_use]
    pub fn is_print_only(self) -> bool {
        matches!(self, Self::Omp | Self::Pi | Self::Hermes | Self::OpenClaw)
    }

    /// One line saying what the app is.
    #[must_use]
    pub fn about(self) -> &'static str {
        match self {
            Self::OpenCode => "OpenCode: provider block for opencode.jsonc",
            Self::ClaudeCode => "Claude Code: environment variables (Anthropic Messages API)",
            Self::Codex => "Codex CLI: provider block for config.toml (Responses API)",
            Self::Chat => "any OpenAI-compatible chat app: base URL and key",
            Self::Omp => "omp: print only (settings format not in upstream)",
            Self::Pi => "pi: print only (settings format not in upstream)",
            Self::Hermes => "Hermes: print only (settings format not in upstream)",
            Self::OpenClaw => "OpenClaw: print only (settings format not in upstream)",
        }
    }

    /// Parses a command-line name (case-insensitive, `_` accepted for `-`).
    ///
    /// # Errors
    /// The list of valid names.
    pub fn parse(name: &str) -> Result<Self, String> {
        let n = name.to_ascii_lowercase().replace('_', "-");
        Self::ALL
            .iter()
            .copied()
            .find(|a| a.name() == n)
            .ok_or_else(|| {
                format!(
                    "unknown app {name:?}; choose one of: {}",
                    Self::ALL
                        .iter()
                        .map(|a| a.name())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
    }
}

/// What the server looks like from the app's side.
#[derive(Debug, Clone)]
pub struct Target {
    /// Server address without a path, e.g. `http://127.0.0.1:8080`.
    pub url: String,
    /// API key, when the server has one.
    pub key: Option<String>,
    /// Model name the API reports.
    pub model: String,
    /// Context length in tokens.
    pub context: usize,
}

/// A file the app reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutFile {
    /// Path relative to the user's home directory.
    pub path: PathBuf,
    /// Full content.
    pub content: String,
    /// The content carries the key, so it is written 0600.
    pub secret: bool,
}

/// Everything to tell the user.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Rendered {
    /// Config files.
    pub files: Vec<OutFile>,
    /// Environment variables to set.
    pub env: Vec<(String, String)>,
    /// Known limits of the app, in plain words.
    pub notes: Vec<String>,
}

/// Hides all but the last four characters of a key.
#[must_use]
pub fn mask(key: &str) -> String {
    let n = key.chars().count();
    if n <= 8 {
        "****".to_owned()
    } else {
        format!("****{}", key.chars().skip(n - 4).collect::<String>())
    }
}

/// Builds the settings for `app`. With `show_key` false the key is masked everywhere.
#[must_use]
pub fn render(app: App, t: &Target, show_key: bool) -> Rendered {
    let url = t.url.trim_end_matches('/');
    let key = match (&t.key, show_key) {
        (Some(k), true) => k.clone(),
        (Some(k), false) => mask(k),
        (None, _) => "none".to_owned(),
    };
    let secret = t.key.is_some() && show_key;
    let output = (t.context / 8)
        .clamp(1024, 32768)
        .min(t.context.saturating_sub(1024).max(1));
    match app {
        App::OpenCode => {
            let cfg = json!({
                "$schema": "https://opencode.ai/config.json",
                "provider": {"strata": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Strata (local)",
                    "options": {"baseURL": format!("{url}/v1"), "apiKey": key},
                    "models": {"strata": {
                        "name": format!("{} (Strata)", t.model),
                        "limit": {"context": t.context, "input": t.context.saturating_sub(output), "output": output},
                        "options": {"reasoningEffort": "high"},
                        "variants": {
                            "low": {"reasoningEffort": "low"},
                            "medium": {"reasoningEffort": "medium"},
                            "none": {"reasoningEffort": "none"}
                        }
                    }}
                }},
                "model": "strata/strata"
            });
            Rendered {
                files: vec![OutFile {
                    path: PathBuf::from(".config/opencode/opencode.jsonc"),
                    content: serde_json::to_string_pretty(&cfg).unwrap_or_default() + "\n",
                    secret,
                }],
                env: vec![],
                notes: vec![
                    "OpenCode compacts the conversation before limit.context, and needs limit.input to be set; both are filled in.".into(),
                    "Keep limit.output well under the context: a request whose prompt plus max_tokens passes the context is refused unless fit_max_tokens is on.".into(),
                ],
            }
        }
        App::ClaudeCode => Rendered {
            files: vec![],
            env: vec![
                ("ANTHROPIC_BASE_URL".into(), url.to_owned()),
                // Claude Code refuses model names it does not know; the server ignores the name
                ("ANTHROPIC_MODEL".into(), "claude-sonnet-4-5".into()),
                ("ANTHROPIC_AUTH_TOKEN".into(), key),
                ("CLAUDE_CODE_MAX_CONTEXT_TOKENS".into(), t.context.to_string()),
            ],
            notes: vec![
                "Claude Code needs CLAUDE_CODE_MAX_CONTEXT_TOKENS to know the window; it is set to the context above.".into(),
                "The model name is a Claude name only because Claude Code refuses others; the server ignores it.".into(),
            ],
        },
        App::Codex => {
            let mut toml = format!(
                "model = \"strata\"\nmodel_provider = \"strata\"\nmodel_context_window = {}\nshow_raw_agent_reasoning = true\n\n[model_providers.strata]\nname = \"Strata (local)\"\nbase_url = \"{url}/v1\"\nwire_api = \"responses\"\nstream_idle_timeout_ms = 600000\n",
                t.context
            );
            let mut env = vec![];
            if t.key.is_some() {
                toml.push_str("env_key = \"STRATA_API_KEY\"\n");
                env.push(("STRATA_API_KEY".to_owned(), key));
            }
            Rendered {
                files: vec![OutFile {
                    path: PathBuf::from(".codex/config.toml"),
                    content: toml,
                    secret: false,
                }],
                env,
                notes: vec![
                    "Codex warns \"Model metadata for ... not found\" for a local model name; that is expected.".into(),
                ],
            }
        }
        App::Omp | App::Pi | App::Hermes | App::OpenClaw => Rendered {
            files: vec![],
            env: vec![
                ("OPENAI_BASE_URL".into(), format!("{url}/v1")),
                ("OPENAI_API_KEY".into(), key),
            ],
            notes: vec![
                format!(
                    "{} keeps its settings in a format upstream Strata does not describe, so no config file is printed.",
                    app.name()
                ),
                format!(
                    "Enter the base URL and key in the app's OpenAI-compatible provider settings. Model name: {}. Context: {} tokens.",
                    t.model, t.context
                ),
                "The variables above are the usual OpenAI SDK names; whether this app reads them is not verified.".into(),
            ],
        },
        App::Chat => Rendered {
            files: vec![],
            env: vec![
                ("OPENAI_BASE_URL".into(), format!("{url}/v1")),
                ("OPENAI_API_KEY".into(), key),
            ],
            notes: vec![
                format!("Model name: {} (the server answers with its model whatever the app sends).", t.model),
                "Zed's generic OpenAI-compatible provider needs \"capabilities\": {\"tools\": true, \"chat_completions\": true} on the model.".into(),
            ],
        },
    }
}

/// Why `--write` stopped.
#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    /// The file exists and replacing it was not allowed.
    #[error("{0} already exists; confirm replacing it (a backup is kept) or pass --yes")]
    Exists(PathBuf),
    /// Disk error.
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Paths `write_files` would replace.
#[must_use]
pub fn existing(r: &Rendered, home: &Path) -> Vec<PathBuf> {
    r.files
        .iter()
        .map(|f| home.join(&f.path))
        .filter(|p| p.exists())
        .collect()
}

/// Writes the files under `home`. An existing file is first copied to `<name>.bak` (`.bak.1`, ... when taken), and
/// is only replaced when `replace` is true. Returns the backups made.
///
/// # Errors
/// [`WriteError`].
pub fn write_files(r: &Rendered, home: &Path, replace: bool) -> Result<Vec<PathBuf>, WriteError> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let found = existing(r, home);
    if !found.is_empty() && !replace {
        return Err(WriteError::Exists(found[0].clone()));
    }
    let mut backups = Vec::new();
    for f in &r.files {
        let path = home.join(&f.path);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        if path.exists() {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let backup = (0..)
                .map(|i| {
                    let suffix = if i == 0 {
                        String::new()
                    } else {
                        format!(".{i}")
                    };
                    path.with_file_name(format!("{name}.bak{suffix}"))
                })
                .find(|p| !p.exists())
                .unwrap_or_default();
            crate::fsutil::copy_new(&path, &backup)?;
            backups.push(backup);
        }
        // write beside the target, then rename: a crash never leaves half a config. The temp name is predictable, so
        // unlink a stale file (removing a planted symlink, not its target) and create exclusively with the final mode.
        let tmp = path.with_extension("strata-tmp");
        match std::fs::remove_file(&tmp) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        let mut o = std::fs::OpenOptions::new();
        o.write(true)
            .create_new(true)
            .mode(if f.secret { 0o600 } else { 0o644 });
        io::Write::write_all(&mut o.open(&tmp)?, f.content.as_bytes())?;
        std::fs::set_permissions(
            &tmp,
            std::fs::Permissions::from_mode(if f.secret { 0o600 } else { 0o644 }),
        )?;
        std::fs::rename(&tmp, &path)?;
    }
    Ok(backups)
}

/// One probe of `connect --check`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Check {
    /// `prompt` or `tool call`.
    pub name: &'static str,
    /// Passed.
    pub ok: bool,
    /// What happened, in a sentence.
    pub detail: String,
    /// Wall time.
    pub seconds: f64,
}

/// The outcome of `connect --check`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CheckReport {
    /// Both probes passed.
    pub ok: bool,
    /// The server address probed.
    pub checked_server: String,
    /// The probes.
    pub checks: Vec<Check>,
    /// Why it failed (first failing probe).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

const TOOL: &str = "get_weather";

fn tool_params() -> serde_json::Value {
    json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
}

/// Sends one prompt and one forced tool call "the way `app` does" (spec S14-R009): Claude Code speaks Anthropic
/// Messages (`?beta=true`), Codex the Responses API, the others chat completions. Passing needs a 200 with the
/// right shape; for the tool call, a call of `get_weather` with arguments that parse as JSON.
#[must_use]
pub fn check(app: App, t: &Target, timeout: std::time::Duration) -> CheckReport {
    let url = t.url.trim_end_matches('/');
    if app.is_print_only() {
        return CheckReport {
            ok: false,
            checked_server: url.to_owned(),
            checks: vec![],
            error: Some(format!(
                "{} --check is not implemented: no upstream source gives its wire shape",
                app.name()
            )),
        };
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .build()
        .into();
    let (path, prompt_body, tool_body): (&str, serde_json::Value, serde_json::Value) = match app {
        App::ClaudeCode => (
            "/v1/messages?beta=true",
            json!({"model": t.model, "max_tokens": 32, "messages": [{"role": "user", "content": "Say hi."}]}),
            json!({"model": t.model, "max_tokens": 128, "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
                "tools": [{"name": TOOL, "description": "Weather for a city", "input_schema": tool_params()}],
                "tool_choice": {"type": "tool", "name": TOOL}}),
        ),
        App::Codex => (
            "/v1/responses",
            json!({"model": t.model, "input": "Say hi.", "max_output_tokens": 32}),
            json!({"model": t.model, "input": "What is the weather in Paris?", "max_output_tokens": 128,
                "tools": [{"type": "function", "name": TOOL, "description": "Weather for a city", "parameters": tool_params()}],
                "tool_choice": {"type": "function", "name": TOOL}}),
        ),
        App::OpenCode | App::Chat | App::Omp | App::Pi | App::Hermes | App::OpenClaw => (
            "/v1/chat/completions",
            json!({"model": t.model, "max_tokens": 32, "messages": [{"role": "user", "content": "Say hi."}]}),
            json!({"model": t.model, "max_tokens": 128, "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
                "tools": [{"type": "function", "function": {"name": TOOL, "description": "Weather for a city", "parameters": tool_params()}}],
                "tool_choice": {"type": "function", "function": {"name": TOOL}}}),
        ),
    };
    let post = |body: &serde_json::Value| -> Result<serde_json::Value, String> {
        let mut req = agent
            .post(format!("{url}{path}"))
            .header("content-type", "application/json");
        if let Some(k) = &t.key {
            req = if app == App::ClaudeCode {
                req.header("x-api-key", k)
                    .header("anthropic-version", "2023-06-01")
            } else {
                req.header("authorization", format!("Bearer {k}"))
            };
        }
        let mut resp = req
            .send(body.to_string())
            .map_err(|e| format!("could not reach {url}: {e}"))?;
        let status = resp.status().as_u16();
        let text = crate::http::read_body(resp.body_mut(), "reading the answer failed")?;
        let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
        if status != 200 {
            let msg = v["error"]["message"].as_str().unwrap_or(text.trim());
            return Err(format!("the server answered HTTP {status}: {msg}"));
        }
        Ok(v)
    };
    let prompt_ok = |v: &serde_json::Value| -> Result<String, String> {
        match app {
            App::ClaudeCode => v["content"].is_array().then(|| "got a message".to_owned()),
            App::Codex => v["output"].is_array().then(|| "got a response".to_owned()),
            _ => v["choices"][0]["message"]
                .is_object()
                .then(|| "got a completion".to_owned()),
        }
        .ok_or_else(|| "the answer has the wrong shape for this app".to_owned())
    };
    let tool_ok = |v: &serde_json::Value| -> Result<String, String> {
        let (name, args): (Option<String>, Option<String>) = match app {
            App::ClaudeCode => {
                let b = v["content"]
                    .as_array()
                    .and_then(|a| a.iter().find(|b| b["type"] == "tool_use"));
                (
                    b.and_then(|b| b["name"].as_str()).map(str::to_owned),
                    b.map(|b| b["input"].to_string()),
                )
            }
            App::Codex => {
                let b = v["output"]
                    .as_array()
                    .and_then(|a| a.iter().find(|b| b["type"] == "function_call"));
                (
                    b.and_then(|b| b["name"].as_str()).map(str::to_owned),
                    b.and_then(|b| b["arguments"].as_str()).map(str::to_owned),
                )
            }
            _ => {
                let c = &v["choices"][0]["message"]["tool_calls"][0]["function"];
                (
                    c["name"].as_str().map(str::to_owned),
                    c["arguments"].as_str().map(str::to_owned),
                )
            }
        };
        match (name, args) {
            (Some(n), Some(a))
                if n == TOOL && serde_json::from_str::<serde_json::Value>(&a).is_ok() =>
            {
                Ok(format!("called {n}({a})"))
            }
            (Some(n), _) if n != TOOL => Err(format!("called {n:?} instead of {TOOL:?}")),
            (Some(_), _) => Err("the call's arguments are not valid JSON".to_owned()),
            _ => Err("the model made no tool call".to_owned()),
        }
    };
    let mut checks = Vec::new();
    for (name, body, judge) in [
        (
            "prompt",
            &prompt_body,
            &prompt_ok as &dyn Fn(&serde_json::Value) -> Result<String, String>,
        ),
        ("tool call", &tool_body, &tool_ok),
    ] {
        let start = std::time::Instant::now();
        let outcome = post(body).and_then(|v| judge(&v));
        let (ok, detail) = match outcome {
            Ok(d) => (true, d),
            Err(e) => (false, e),
        };
        checks.push(Check {
            name,
            ok,
            detail,
            seconds: start.elapsed().as_secs_f64(),
        });
    }
    let error = checks
        .iter()
        .find(|c| !c.ok)
        .map(|c| format!("{} check failed: {}", c.name, c.detail));
    CheckReport {
        ok: error.is_none(),
        checked_server: url.to_owned(),
        checks,
        error,
    }
}
