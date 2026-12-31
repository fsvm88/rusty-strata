//! S13: typed configuration, validation, safe editing.
#![allow(missing_docs)]

use std::os::unix::fs::PermissionsExt;

use serde_json::{Value, json};
use strata_config::{Config, ConfigFile};

const FULL: &str = r#"
# my server
[model]
path = "/models/q.gguf"
name = "qwen"
aliases = ["gpt-4", "claude"]
context = 8192

[server]
host = "127.0.0.1"
port = 8080
api_key = "secret"      # keep private
cors_origins = ["http://localhost:3000"]
api_monitor = true

[sampling]
temperature = 0.7
top_p = 1
top_k = 20
min_p = 0.05

[reasoning]
budget_tokens = 1024
fit_max_tokens = true
anthropic_thinking = "model"
effort_position = "start"

[lifecycle]
lazy_load = true
idle_unload_s = 900
engine_silence_s = 300
"#;

// covers S13-R001
#[test]
fn full_config_parses_and_defaults_are_empty() {
    let c = Config::from_toml(FULL).unwrap();
    assert_eq!(c.model.name.as_deref(), Some("qwen"));
    assert_eq!(c.model.aliases, ["gpt-4", "claude"]);
    assert_eq!(c.server.port, Some(8080));
    assert_eq!(c.sampling.top_p, Some(1.0));
    assert_eq!(c.sampling.top_k, Some(20));
    assert_eq!(c.lifecycle.idle_unload_s, Some(900.0));
    assert!(c.lifecycle.lazy_load);
    let d = Config::from_toml("").unwrap();
    assert_eq!(d.sampling.temperature, None);
    assert!(!d.lifecycle.lazy_load);
    assert!(d.model.aliases.is_empty());
}

// covers S13-R001
#[test]
fn unknown_keys_are_errors_naming_the_key() {
    let e = Config::from_toml("[sampling]\ntemprature = 0.5\n")
        .unwrap_err()
        .to_string();
    assert!(e.contains("temprature"), "{e}");
    let e = Config::from_toml("[nope]\nx = 1\n")
        .unwrap_err()
        .to_string();
    assert!(e.contains("nope"), "{e}");
    // an upstream-style raw engine arg list is not accepted
    assert!(Config::from_toml("args = [\"--x\"]\n").is_err());
}

// covers S13-R003
#[test]
fn ranges_are_checked_with_precise_messages() {
    let cases = [
        (
            "[sampling]\ntop_k = 0\n",
            "sampling.top_k: expected a whole number, at least 1 and at most 64, not 0",
        ),
        ("[sampling]\ntop_k = 65\n", "sampling.top_k"),
        ("[sampling]\ntop_k = 2.5\n", "sampling.top_k"),
        // a whole float is a TOML float, which the integer field cannot deserialise: the field table says so itself
        (
            "[sampling]\ntop_k = 2.0\n",
            "sampling.top_k: expected a whole number, not 2.0",
        ),
        (
            "[sampling]\ntop_p = 0\n",
            "sampling.top_p: expected a finite number more than 0 and at most 1, not 0",
        ),
        ("[sampling]\nmin_p = 1.5\n", "sampling.min_p"),
        (
            "[sampling]\ntemperature = -1\n",
            "sampling.temperature: expected a finite number at least 0, not -1",
        ),
        // +inf is a TOML float and would reach Duration::from_secs_f64, which panics
        ("[sampling]\ntemperature = inf\n", "sampling.temperature"),
        (
            "[lifecycle]\nidle_unload_s = inf\n",
            "lifecycle.idle_unload_s",
        ),
        (
            "[lifecycle]\nengine_silence_s = inf\n",
            "lifecycle.engine_silence_s",
        ),
        (
            "[lifecycle]\nidle_unload_s = -5\n",
            "lifecycle.idle_unload_s",
        ),
        (
            "[lifecycle]\nengine_silence_s = -1\n",
            "lifecycle.engine_silence_s",
        ),
        (
            "[reasoning]\nbudget_tokens = -2\n",
            "reasoning.budget_tokens",
        ),
        (
            "[reasoning]\neffort_position = \"middle\"\n",
            "reasoning.effort_position: expected one of start, end",
        ),
        (
            "[reasoning]\nanthropic_thinking = \"maybe\"\n",
            "reasoning.anthropic_thinking",
        ),
        ("[server]\nport = 0\n", "server.port"),
        ("[server]\nport = 70000\n", "server.port"),
        ("[model]\ncontext = 0\n", "model.context"),
        ("[model]\naliases = [\"\"]\n", "model.aliases"),
    ];
    for (toml, want) in cases {
        let e = Config::from_toml(toml).expect_err(toml).to_string();
        assert!(e.contains(want), "{toml}: {e}");
    }
}

// covers S13-R001
#[test]
fn model_aliases_enforce_the_same_name_cap_in_both_forms() {
    let long = "a".repeat(129);
    assert!(
        Config::from_toml(&format!("[model]\naliases = [\"{long}\"]\n")).is_err(),
        "the file form rejects a name over 128 bytes"
    );
    let (_d, p) = file("");
    let mut f = ConfigFile::open(&p).unwrap();
    assert!(
        f.apply(json!({"model.aliases": long}).as_object().unwrap())
            .is_err(),
        "the settings form rejects a name over 128 bytes too"
    );
    // exactly 128 bytes is accepted in both forms
    let max = "a".repeat(128);
    assert!(Config::from_toml(&format!("[model]\naliases = [\"{max}\"]\n")).is_ok());
    assert!(
        f.apply(
            json!({"model.aliases": format!("{max}, b")})
                .as_object()
                .unwrap()
        )
        .is_ok()
    );
}

// covers S09-R002
#[test]
fn prefill_is_a_whole_number_of_at_least_one_or_auto() {
    for ok in [
        "[model]\nprefill = 1\n",
        "[model]\nprefill = 512\n",
        "[model]\nprefill = \"auto\"\n",
    ] {
        assert!(
            Config::from_toml(ok).unwrap().model.prefill.is_some(),
            "{ok}"
        );
    }
    assert_eq!(
        Config::from_toml("[model]\nprefill = 64\n")
            .unwrap()
            .model
            .prefill
            .map(|p| p.spelling()),
        Some("64".to_owned())
    );
    let cases = [
        (
            "[model]\nprefill = 0\n",
            "model.prefill: expected a whole number of at least 1",
        ),
        ("[model]\nprefill = -4\n", "model.prefill"),
        ("[model]\nprefill = 2.5\n", "model.prefill"),
        ("[model]\nprefill = \"64\"\n", "model.prefill"),
        ("[model]\nprefill = \"fast\"\n", "model.prefill"),
    ];
    for (toml, want) in cases {
        let e = Config::from_toml(toml).expect_err(toml).to_string();
        assert!(e.contains(want), "{toml}: {e}");
    }
}

// covers S13-R010
#[test]
fn threads_is_a_whole_number_from_1_to_256_and_unset_means_auto() {
    assert_eq!(Config::from_toml("[model]\n").unwrap().model.threads, None);
    for (toml, n) in [
        ("[model]\nthreads = 1\n", 1),
        ("[model]\nthreads = 4\n", 4),
        ("[model]\nthreads = 256\n", 256),
    ] {
        assert_eq!(
            Config::from_toml(toml).unwrap().model.threads,
            Some(n),
            "{toml}"
        );
    }
    for toml in [
        "[model]\nthreads = 0\n",
        "[model]\nthreads = 257\n",
        "[model]\nthreads = -2\n",
        "[model]\nthreads = 2.5\n",
        "[model]\nthreads = \"4\"\n",
    ] {
        let e = Config::from_toml(toml).expect_err(toml).to_string();
        assert!(e.contains("model.threads"), "{toml}: {e}");
    }
}

// covers S20-R006
#[test]
fn rope_scaling_keys_are_typed_and_range_checked() {
    let toml = r#"
[model]
rope_scaling = "yarn"
rope_scale = 2.0
rope_freq_base = 10000000.0
rope_freq_scale = 0.25
yarn_orig_ctx = 131072.0
yarn_ext_factor = 1.0
yarn_attn_factor = 1.1
yarn_beta_fast = 32.0
yarn_beta_slow = 1.0
"#;
    let c = Config::from_toml(toml).unwrap();
    assert_eq!(c.model.rope_scaling.as_deref(), Some("yarn"));
    assert_eq!(c.model.rope_scale, Some(2.0));
    assert_eq!(c.model.rope_freq_base, Some(10_000_000.0));
    assert_eq!(c.model.rope_freq_scale, Some(0.25));
    assert_eq!(c.model.yarn_orig_ctx, Some(131_072.0));
    assert_eq!(c.model.yarn_ext_factor, Some(1.0));
    assert_eq!(c.model.yarn_attn_factor, Some(1.1));
    assert_eq!(c.model.yarn_beta_fast, Some(32.0));
    assert_eq!(c.model.yarn_beta_slow, Some(1.0));
    let d = Config::from_toml("").unwrap();
    assert_eq!(d.model.rope_scaling, None, "unset by default");
    assert_eq!(d.model.rope_scale, None);
    for (toml, key) in [
        ("[model]\nrope_scaling = \"yarn4\"\n", "model.rope_scaling"),
        ("[model]\nrope_scale = 0.5\n", "model.rope_scale"),
        ("[model]\nrope_freq_base = 1.0\n", "model.rope_freq_base"),
        ("[model]\nrope_freq_scale = -0.5\n", "model.rope_freq_scale"),
        ("[model]\nyarn_orig_ctx = 0.0\n", "model.yarn_orig_ctx"),
        ("[model]\nyarn_beta_fast = 0.0\n", "model.yarn_beta_fast"),
        (
            "[model]\nyarn_attn_factor = 0.0\n",
            "model.yarn_attn_factor",
        ),
    ] {
        let e = Config::from_toml(toml).expect_err(toml).to_string();
        assert!(e.contains(key), "{toml}: {e}");
    }
}

fn file(text: &str) -> (tempfile::TempDir, std::path::PathBuf) {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("strata.toml");
    std::fs::write(&p, text).unwrap();
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600)).unwrap();
    (d, p)
}

// covers S13-R004
#[test]
fn view_lists_the_editable_keys_with_values() {
    let (_d, p) = file(FULL);
    let f = ConfigFile::open(&p).unwrap();
    let v = f.view();
    assert_eq!(v["file"], "strata.toml");
    let keys = v["keys"].as_array().unwrap();
    assert_eq!(keys.len(), 14);
    let get = |k: &str| {
        keys.iter()
            .find(|e| e["key"] == k)
            .unwrap_or_else(|| panic!("{k}"))
    };
    assert_eq!(get("sampling.top_k")["value"], 20);
    assert_eq!(get("sampling.top_k")["kind"], "number");
    assert_eq!(
        get("reasoning.effort_position")["choices"],
        json!(["start", "end"])
    );
    assert_eq!(get("lifecycle.lazy_load")["kind"], "bool");
    assert_eq!(get("model.aliases")["kind"], "names");
    assert_eq!(get("model.aliases")["value"], json!(["gpt-4", "claude"]));
    let (_d2, p2) = file("");
    assert_eq!(
        ConfigFile::open(&p2).unwrap().view()["keys"][0]["value"],
        Value::Null
    );
    assert!(v["note"].as_str().unwrap().contains("next"));
    assert!(
        keys.iter()
            .all(|e| e["help"].as_str().is_some_and(|h| !h.is_empty()))
    );
}

// covers S13-R004
#[test]
fn apply_changes_only_named_keys_keeps_comments_and_makes_a_backup() {
    let (d, p) = file(FULL);
    let mut f = ConfigFile::open(&p).unwrap();
    let changed = f
        .apply(json!({"sampling.top_k": 40, "lifecycle.lazy_load": false, "sampling.temperature": 0.7, "model.aliases": "a, b"}).as_object().unwrap())
        .unwrap();
    assert_eq!(
        changed,
        ["sampling.top_k", "lifecycle.lazy_load", "model.aliases"]
    ); // temperature unchanged
    f.save().unwrap();
    let text = std::fs::read_to_string(&p).unwrap();
    assert!(
        text.contains("# my server") && text.contains("# keep private"),
        "{text}"
    );
    assert!(text.contains("api_key = \"secret\""));
    let c = Config::from_toml(&text).unwrap();
    assert_eq!(c.sampling.top_k, Some(40));
    assert!(!c.lifecycle.lazy_load);
    assert_eq!(c.model.aliases, ["a", "b"]);
    assert_eq!(c.server.port, Some(8080));
    assert_eq!(
        std::fs::read_to_string(d.path().join("strata.toml.bak")).unwrap(),
        FULL
    );
    assert!(!d.path().join("strata.toml.tmp").exists());
    assert_eq!(
        std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

// covers S13-R004
#[test]
fn null_removes_a_key_and_an_emptied_table() {
    let (_d, p) = file("[sampling]\ntop_k = 5\n\n[server]\nport = 9\n");
    let mut f = ConfigFile::open(&p).unwrap();
    assert_eq!(
        f.apply(json!({"sampling.top_k": null}).as_object().unwrap())
            .unwrap(),
        ["sampling.top_k"]
    );
    f.save().unwrap();
    let text = std::fs::read_to_string(&p).unwrap();
    assert!(
        !text.contains("sampling") && text.contains("port = 9"),
        "{text}"
    );
    // removing something unset changes nothing
    assert!(
        f.apply(json!({"sampling.top_k": null}).as_object().unwrap())
            .unwrap()
            .is_empty()
    );
}

// covers S13-R004
#[test]
fn one_bad_value_changes_nothing() {
    let (_d, p) = file(FULL);
    let mut f = ConfigFile::open(&p).unwrap();
    let e = f
        .apply(
            json!({"sampling.top_k": 40, "sampling.top_p": 2})
                .as_object()
                .unwrap(),
        )
        .unwrap_err()
        .to_string();
    assert!(e.contains("sampling.top_p"), "{e}");
    f.save().unwrap();
    assert_eq!(
        Config::from_toml(&std::fs::read_to_string(&p).unwrap())
            .unwrap()
            .sampling
            .top_k,
        Some(20)
    );
    for bad in [
        json!({"server.api_key": "x"}),
        json!({"server.host": "0.0.0.0"}),
        json!({"nope": 1}),
        json!({}),
    ] {
        assert!(f.apply(bad.as_object().unwrap()).is_err(), "{bad}");
    }
    for bad in [
        json!({"lifecycle.lazy_load": "yes"}),
        json!({"reasoning.effort_position": "x"}),
        json!({"model.aliases": 5}),
        json!({"sampling.top_k": true}),
    ] {
        assert!(f.apply(bad.as_object().unwrap()).is_err(), "{bad}");
    }
}

// covers S13-R004
#[test]
fn lazy_load_with_vision_is_not_a_concern_yet_but_save_never_writes_an_invalid_file() {
    let (_d, p) = file(FULL);
    let mut f = ConfigFile::open(&p).unwrap();
    f.apply(json!({"sampling.min_p": 0.1}).as_object().unwrap())
        .unwrap();
    f.save().unwrap();
    assert!(ConfigFile::open(&p).is_ok());
}

// covers S13-R008
#[test]
fn key_files_must_not_be_readable_by_others_and_keys_can_come_from_env() {
    let (_d, p) = file(FULL);
    assert!(ConfigFile::open(&p).unwrap().warnings().is_empty());
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o644)).unwrap();
    let w = ConfigFile::open(&p).unwrap().warnings();
    assert!(w.iter().any(|m| m.contains("readable")), "{w:?}");
    assert!(w.iter().all(|m| !m.contains("secret")));
    // no key in the file: permissions do not matter
    let (_d2, p2) = file("[server]\nport = 1\n");
    std::fs::set_permissions(&p2, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert!(ConfigFile::open(&p2).unwrap().warnings().is_empty());
    // MCP headers are the more likely place for a third-party token: the same warning must fire
    let (_d3, p3) = file(
        "[mcp.servers.x]\nurl = \"https://host/mcp\"\n[mcp.servers.x.headers]\nAuthorization = \"Bearer t\"\n",
    );
    std::fs::set_permissions(&p3, std::fs::Permissions::from_mode(0o644)).unwrap();
    let w = ConfigFile::open(&p3).unwrap().warnings();
    assert!(w.iter().any(|m| m.contains("chmod 600")), "{w:?}");
    // api_key_env
    let c = Config::from_toml("[server]\napi_key_env = \"MY_KEY\"\n").unwrap();
    assert_eq!(
        c.server
            .resolve_api_key(|n| (n == "MY_KEY").then(|| "from-env".to_owned()))
            .unwrap()
            .as_deref(),
        Some("from-env")
    );
    assert!(c.server.resolve_api_key(|_| None).is_err());
    // an empty value is never a usable key: the config rejects it, and a set-but-empty env var is an error
    assert!(Config::from_toml("[server]\napi_key = \"\"\n").is_err());
    assert!(Config::from_toml("[server]\napi_key = \"   \"\n").is_err());
    assert!(Config::from_toml("[server]\napi_key_env = \"\"\n").is_err());
    assert!(c.server.resolve_api_key(|_| Some(String::new())).is_err());
    assert!(c.server.resolve_api_key(|_| Some("  ".to_owned())).is_err());
    assert!(Config::from_toml("[server]\napi_key = \"a\"\napi_key_env = \"B\"\n").is_err());
    // the key never shows up in Debug output
    let dbg = format!("{:?}", Config::from_toml(FULL).unwrap());
    assert!(!dbg.contains("secret"), "{dbg}");
}

// covers S13-R009
#[test]
fn sampling_defaults_fill_only_what_the_request_left_out() {
    let c = Config::from_toml("[sampling]\ntemperature = 0.5\ntop_k = 10\n").unwrap();
    let given = strata_config::Given {
        temperature: Some(0.9),
        ..Default::default()
    };
    let r = c.sampling.resolve(
        &given,
        &strata_config::SamplingDefaults {
            top_p: Some(0.8),
            top_k: Some(99),
            ..Default::default()
        },
    );
    assert_eq!(r.temperature, 0.9); // request wins
    assert_eq!(r.top_k, 10); // config beats the model
    assert_eq!(r.top_p, 0.8); // model beats the hard default
    assert_eq!(r.min_p, 0.0); // hard default
}

// covers S13-R006
#[test]
fn before_load_is_an_argv_list_and_never_editable() {
    let c = Config::from_toml("[lifecycle]\nbefore_load = [\"/usr/bin/free-vram\", \"--now\"]\n")
        .unwrap();
    assert_eq!(c.lifecycle.before_load, ["/usr/bin/free-vram", "--now"]);
    assert!(
        Config::from_toml("")
            .unwrap()
            .lifecycle
            .before_load
            .is_empty()
    );
    // a shell string is not accepted: no shell is involved
    let e = Config::from_toml("[lifecycle]\nbefore_load = \"free-vram --now\"\n")
        .unwrap_err()
        .to_string();
    assert!(e.contains("lifecycle.before_load"), "{e}");
    let e = Config::from_toml("[lifecycle]\nbefore_load = [\"\"]\n")
        .unwrap_err()
        .to_string();
    assert!(e.contains("lifecycle.before_load"), "{e}");
    // programs run with the user's rights, so the web page may not set the hook
    let (_d, p) = file("");
    let mut f = ConfigFile::open(&p).unwrap();
    let e = f
        .apply(json!({"lifecycle.before_load": ["x"]}).as_object().unwrap())
        .unwrap_err()
        .to_string();
    assert!(e.contains("cannot be changed"), "{e}");
}

// covers S13-R007
#[test]
fn env_registry_is_complete_documented_and_unique() {
    use strata_config::env::{REGISTRY, get};
    let mut names: Vec<_> = REGISTRY.iter().map(|v| v.name).collect();
    names.sort_unstable();
    let n = names.len();
    names.dedup();
    assert_eq!(names.len(), n, "duplicate names");
    for v in REGISTRY {
        assert!(
            v.name.starts_with("STRATA_")
                && v.name
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'),
            "{}",
            v.name
        );
        assert!(v.doc.len() > 10, "{} needs a doc string", v.name);
    }
    assert_eq!(
        get("STRATA_API_KEY", &|n| (n == "STRATA_API_KEY")
            .then(|| "k".to_owned()))
        .unwrap(),
        Some("k".into())
    );
    assert_eq!(get("STRATA_API_KEY", &|_| None).unwrap(), None);
    // an empty value counts as unset
    assert_eq!(
        get("STRATA_INSTALL_DIR", &|_| Some(String::new())).unwrap(),
        None
    );
    // reading a name that is not registered is an error, not a silent getenv
    assert!(get("STRATA_NOT_A_THING", &|_| Some("x".into())).is_err());
}

/// Strips C/C++ `//` and `/* */` comments while leaving string and character literals intact.
fn strip_cpp_comments(src: &str) -> String {
    let chars: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                if chars[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(chars.len());
        } else if c == '"' || c == '\'' {
            let quote = c;
            out.push(c);
            i += 1;
            while i < chars.len() {
                let d = chars[i];
                out.push(d);
                i += 1;
                if d == '\\' && i < chars.len() {
                    out.push(chars[i]);
                    i += 1;
                } else if d == quote {
                    break;
                }
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// The `STRATA_*` names passed as string literals to real `getenv`, `std::getenv` or `env_on` calls in C/C++ source;
/// comments and string literals are not code, so removed switches mentioned there do not count.
fn cpp_strata_env_reads(src: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let code = strip_cpp_comments(src);
    let chars: Vec<char> = code.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            while i < chars.len() {
                let d = chars[i];
                i += 1;
                if d == '\\' && i < chars.len() {
                    i += 1;
                } else if d == quote {
                    break;
                }
            }
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            if ident == "getenv" || ident == "env_on" {
                let mut j = i;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                if j < chars.len() && chars[j] == '(' {
                    j += 1;
                    while j < chars.len() && chars[j].is_whitespace() {
                        j += 1;
                    }
                    if j < chars.len() && chars[j] == '"' {
                        j += 1;
                        let mut arg = String::new();
                        while j < chars.len() && chars[j] != '"' {
                            if chars[j] == '\\' && j + 1 < chars.len() {
                                arg.push(chars[j]);
                                arg.push(chars[j + 1]);
                                j += 2;
                            } else {
                                arg.push(chars[j]);
                                j += 1;
                            }
                        }
                        if arg.starts_with("STRATA_")
                            && arg
                                .chars()
                                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                        {
                            out.insert(arg);
                        }
                    }
                }
            }
            continue;
        }
        i += 1;
    }
    out
}

// covers S13-R007
#[test]
fn cpp_getenv_scan_finds_reads_and_ignores_comments_and_strings() {
    let fixture = r#"
        // std::getenv("STRATA_FIXTURE_LINE_COMMENT")
        /* getenv("STRATA_FIXTURE_BLOCK_COMMENT") */
        const char* doc = "never call std::getenv(\"STRATA_FIXTURE_DOC_STRING\")";
        const char* a = std::getenv("STRATA_FIXTURE_CPP_GETENV");
        const char* b = getenv( "STRATA_FIXTURE_C_GETENV" );
        bool old = env_on("STRATA_FIXTURE_ENV_ON");
        const char* bare = STRATA_FIXTURE_BARE;
    "#;
    let found = cpp_strata_env_reads(fixture);
    for want in [
        "STRATA_FIXTURE_CPP_GETENV",
        "STRATA_FIXTURE_C_GETENV",
        "STRATA_FIXTURE_ENV_ON",
    ] {
        assert!(found.contains(want), "{want} not found in {found:?}");
    }
    for absent in [
        "STRATA_FIXTURE_LINE_COMMENT",
        "STRATA_FIXTURE_BLOCK_COMMENT",
        "STRATA_FIXTURE_DOC_STRING",
        "STRATA_FIXTURE_BARE",
    ] {
        assert!(!found.contains(absent), "{absent} must not be found");
    }
}

// covers S13-R007
#[test]
fn every_strata_variable_named_in_the_sources_is_registered() {
    use std::collections::BTreeSet;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut found = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                // `strata-testkit` is the test-only fixture crate (S13-R012's registry is for variables a shipped
                // binary reads; the test-side STRATA_REAL_*/STRATA_LLAMA_* names live there now)
                if p.file_name()
                    .is_some_and(|n| n != "tests" && n != "target" && n != "strata-testkit")
                {
                    stack.push(p);
                }
            } else if p.extension().is_some_and(|x| x == "rs")
                && !p.ends_with("env.rs")
                // the generated upstream inventory (S13-R012) *names* upstream variables without reading them
                && !p.ends_with("upstream_env.rs")
            {
                let text = std::fs::read_to_string(&p).unwrap();
                for (i, _) in text.match_indices("\"STRATA_") {
                    let rest = &text[i + 1..];
                    let end = rest.find('"').unwrap();
                    let name = &rest[..end];
                    if name
                        .chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                    {
                        found.insert(name.to_owned());
                    }
                }
            } else if p
                .extension()
                .and_then(|x| x.to_str())
                .is_some_and(|x| matches!(x, "hip" | "cu" | "cuh" | "h" | "hpp"))
            {
                let text = std::fs::read_to_string(&p).unwrap();
                found.extend(cpp_strata_env_reads(&text));
            }
        }
    }
    assert!(!found.is_empty());
    for name in found {
        assert!(
            strata_config::env::REGISTRY.iter().any(|v| v.name == name),
            "{name} is read in the sources but missing from strata_config::env::REGISTRY"
        );
    }
}

// covers S14-R008
#[test]
fn set_overrides_apply_in_memory_and_unknown_names_only_warn() {
    let sets: Vec<String> = [
        "server.port=9000",
        "model.name=other",
        "sampling.top_k=5",
        "STRATA_API_KEY=k1",
        "bogus.key=1",
        "server.api_monitor=true",
        "server.tool_call_recovery=true",
        "server.codex_thread_titles=false",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    let (c, warnings) = strata_config::with_overrides(FULL, &sets).unwrap();
    assert_eq!(c.server.port, Some(9000));
    assert_eq!(c.model.name.as_deref(), Some("other"));
    assert_eq!(
        c.server.api_key.as_ref().map(strata_config::Secret::expose),
        Some("k1")
    );
    assert!(c.server.api_monitor);
    assert!(
        c.server.tool_call_recovery,
        "a consumed server key is settable"
    );
    assert!(!c.server.codex_thread_titles, "and takes the value given");
    assert_eq!(c.model.context, Some(8192), "untouched keys stay");
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("bogus.key"));
    // works without any file, and a numeric-looking value for a text key is a string
    let (c, _) = strata_config::with_overrides("", &["model.name=123".to_owned()]).unwrap();
    assert_eq!(c.model.name.as_deref(), Some("123"));
    // bad values and malformed items are errors that name the key
    let err = strata_config::with_overrides("", &["server.port=high".to_owned()])
        .unwrap_err()
        .to_string();
    assert!(err.contains("server.port"), "{err}");
    assert!(strata_config::with_overrides("", &["noequals".to_owned()]).is_err());
}

// covers S05-R010
#[test]
fn sampling_gumbel_is_a_bool_that_defaults_to_false() {
    assert!(!Config::from_toml("").unwrap().sampling.gumbel);
    let off = Config::from_toml("[sampling]\ngumbel = false\n").unwrap();
    assert!(!off.sampling.gumbel);
    let on = Config::from_toml("[sampling]\ngumbel = true\n").unwrap();
    assert!(on.sampling.gumbel);
    for bad in [
        "gumbel = \"yes\"",
        "gumbel = \"true\"",
        "gumbel = 1",
        "gumbel = 0",
    ] {
        let toml = format!("[sampling]\n{bad}\n");
        let e = Config::from_toml(&toml).expect_err(&toml).to_string();
        assert!(e.contains("sampling.gumbel"), "{toml}: {e}");
    }
}

// covers S12c-R013
#[test]
fn codex_thread_titles_is_a_bool_that_defaults_to_false() {
    assert!(!Config::from_toml("").unwrap().server.codex_thread_titles);
    let off = Config::from_toml("[server]\ncodex_thread_titles = false\n").unwrap();
    assert!(!off.server.codex_thread_titles);
    let on = Config::from_toml("[server]\ncodex_thread_titles = true\n").unwrap();
    assert!(on.server.codex_thread_titles);
    for bad in ["codex_thread_titles = \"yes\"", "codex_thread_titles = 1"] {
        let toml = format!("[server]\n{bad}\n");
        let e = Config::from_toml(&toml).expect_err(&toml).to_string();
        assert!(e.contains("codex_thread_titles"), "{toml}: {e}");
    }
}

// covers S05-R010
#[test]
fn strata_spec_gumbel_takes_one_or_zero_and_nothing_else() {
    use strata_config::env::parse_switch;
    assert!(parse_switch("STRATA_SPEC_GUMBEL", "1").unwrap());
    assert!(!parse_switch("STRATA_SPEC_GUMBEL", " 0\n").unwrap());
    for bad in ["", "yes", "true", "2", "on"] {
        let e = parse_switch("STRATA_SPEC_GUMBEL", bad)
            .expect_err(bad)
            .to_string();
        assert!(
            e.contains("STRATA_SPEC_GUMBEL") && e.contains("1 or 0"),
            "{bad:?}: {e}"
        );
    }
}

// covers S13-R001
#[test]
fn model_mtp_is_a_text_key_for_the_draft_file() {
    let c = strata_config::Config::from_toml("[model]\nmtp = \"/data/mtp-q2_0.gguf\"\n").unwrap();
    assert_eq!(c.model.mtp.as_deref(), Some("/data/mtp-q2_0.gguf"));
    let c = strata_config::Config::from_toml("").unwrap();
    assert_eq!(c.model.mtp, None, "no draft file by default");
}

// covers S13-R011
#[test]
fn speculation_accept_defaults_to_unset_and_takes_exact_coupled_or_probabilistic() {
    let d = strata_config::Config::from_toml("").unwrap();
    assert_eq!(d.speculation.accept, None, "unset means exact");
    for v in ["exact", "coupled", "probabilistic"] {
        let c = strata_config::Config::from_toml(&format!("[speculation]\naccept = \"{v}\"\n"))
            .unwrap();
        assert_eq!(c.speculation.accept.as_deref(), Some(v));
    }
}

// covers S06-R016
#[test]
fn speculation_adaptive_is_a_bool_off_by_default() {
    // S06 Part B: the adaptive MTP draft length is config-file only, a bool, unset (off) by default
    assert_eq!(
        strata_config::Config::from_toml("")
            .unwrap()
            .speculation
            .adaptive,
        None,
        "unset means the fixed window"
    );
    for (text, want) in [
        ("[speculation]\nadaptive = true\n", Some(true)),
        ("[speculation]\nadaptive = false\n", Some(false)),
    ] {
        let c = strata_config::Config::from_toml(text).unwrap();
        assert_eq!(c.speculation.adaptive, want, "{text:?}");
    }
    for text in [
        "[speculation]\nadaptive = \"yes\"\n",
        "[speculation]\nadaptive = 1\n",
    ] {
        let e = strata_config::Config::from_toml(text)
            .expect_err(text)
            .to_string();
        assert!(e.contains("speculation.adaptive"), "{text:?}: {e}");
    }
}

// covers S06-R016
#[test]
fn speculation_min_p_takes_a_probability() {
    // S06 Part B / --spec-min-p: a probability in 0..=1, unset (off) by default
    assert_eq!(
        strata_config::Config::from_toml("")
            .unwrap()
            .speculation
            .min_p,
        None,
        "unset means the gate is off"
    );
    for v in ["0", "0.5", "1"] {
        let c = strata_config::Config::from_toml(&format!("[speculation]\nmin_p = {v}\n")).unwrap();
        assert_eq!(c.speculation.min_p, Some(v.parse::<f64>().unwrap()), "{v}");
    }
    for text in [
        "[speculation]\nmin_p = 1.5\n",
        "[speculation]\nmin_p = -0.1\n",
        "[speculation]\nmin_p = \"half\"\n",
    ] {
        let e = strata_config::Config::from_toml(text)
            .expect_err(text)
            .to_string();
        assert!(e.contains("speculation.min_p"), "{text:?}: {e}");
    }
}

// covers S13-R011
#[test]
fn speculation_accept_rejects_other_values_naming_the_key() {
    let cases = [
        "[speculation]\naccept = \"always\"\n",
        "[speculation]\naccept = \"Exact\"\n",
        "[speculation]\naccept = true\n",
    ];
    for text in cases {
        let e = strata_config::Config::from_toml(text)
            .expect_err(text)
            .to_string();
        assert!(e.contains("speculation.accept"), "{text:?}: {e}");
        assert!(e.contains("exact, coupled, probabilistic"), "{text:?}: {e}");
    }
}

// covers S13-R011
#[test]
fn speculation_accept_is_not_in_the_settings_view() {
    let (_d, p) = file("[speculation]\naccept = \"probabilistic\"\n");
    let f = ConfigFile::open(&p).unwrap();
    let keys = f.view()["keys"].as_array().unwrap().clone();
    assert!(
        keys.iter().all(|e| e["key"] != "speculation.accept"),
        "config-file only"
    );
}

// covers S19-R068
#[test]
fn the_mtp_draft_vocab_setting_is_a_text_key() {
    // S16-R007: the draft head's token subset asset, in the `[mtp]` table
    let c = strata_config::Config::from_toml("[mtp]\ndraft_vocab = \"data/draft_vocab.bin\"\n")
        .unwrap();
    assert_eq!(c.mtp.draft_vocab.as_deref(), Some("data/draft_vocab.bin"));
    assert_eq!(
        strata_config::Config::from_toml("")
            .unwrap()
            .mtp
            .draft_vocab,
        None,
        "no subset by default"
    );
    let e = strata_config::Config::from_toml("[mtp]\nprofiles = 1\n").unwrap_err();
    assert!(e.to_string().contains("profiles"), "{e}");
}

#[test]
fn device_kind_defaults_to_unset_and_takes_every_name_of_the_option() {
    let d = Config::from_toml("").unwrap();
    assert_eq!(d.device.kind, None, "unset: the CLI treats it as cpu");
    assert_eq!(d.device.vram_reserve_mib, None, "unset: 1,024 MiB at use");
    for v in ["cpu", "auto", "vulkan"] {
        let c = Config::from_toml(&format!("[device]\nkind = \"{v}\"\n")).unwrap();
        assert_eq!(c.device.kind.as_deref(), Some(v));
    }
}

// covers S19-R068
#[test]
fn device_kind_rejects_other_values_naming_the_key() {
    for text in [
        "[device]\nkind = \"rocm\"\n",
        "[device]\nkind = \"gpu\"\n",
        "[device]\nkind = \"hip\"\n",
        "[device]\nkind = 1\n",
        "[device]\nkind = true\n",
    ] {
        let e = Config::from_toml(text).expect_err(text).to_string();
        assert!(e.contains("device.kind"), "{text:?}: {e}");
        assert!(e.contains("cpu, auto, vulkan"), "{text:?}: {e}");
    }
}

// covers S19-R068
#[test]
fn device_vram_reserve_is_a_whole_number_and_names_its_key() {
    let c = Config::from_toml("[device]\nvram_reserve_mib = 0\n").unwrap();
    assert_eq!(c.device.vram_reserve_mib, Some(0));
    for text in [
        "[device]\nvram_reserve_mib = -1\n",
        "[device]\nvram_reserve_mib = 1.5\n",
        "[device]\nvram_reserve_mib = \"700\"\n",
    ] {
        let e = Config::from_toml(text).expect_err(text).to_string();
        assert!(e.contains("device.vram_reserve_mib"), "{text:?}: {e}");
    }
}

// covers S08-R013
/// The adaptive expert tier keys (S08-R013): whole numbers of at least 1 for the pass interval and the swaps, a path
/// for the profile, each refusal naming its key; unset is off.
#[test]
fn expert_adaptation_keys_are_typed_and_name_their_key() {
    let off = Config::from_toml("[device]\nkind = \"vulkan\"\n").unwrap();
    assert_eq!(
        off.device.expert_adapt_every, None,
        "unset: the tier is off"
    );
    assert_eq!(off.device.expert_adapt_max_swaps, None);
    assert_eq!(off.device.expert_profile_save, None);
    let c = Config::from_toml(
        "[device]\nexpert_adapt_every = 256\nexpert_adapt_max_swaps = 4\nexpert_profile_save = \"learned.bin\"\n",
    )
    .unwrap();
    assert_eq!(c.device.expert_adapt_every, Some(256));
    assert_eq!(c.device.expert_adapt_max_swaps, Some(4));
    assert_eq!(c.device.expert_profile_save.as_deref(), Some("learned.bin"));
    for (key, text) in [
        (
            "device.expert_adapt_every",
            "[device]\nexpert_adapt_every = 0\n",
        ),
        (
            "device.expert_adapt_every",
            "[device]\nexpert_adapt_every = 1.5\n",
        ),
        (
            "device.expert_adapt_max_swaps",
            "[device]\nexpert_adapt_max_swaps = 0\n",
        ),
        (
            "device.expert_adapt_max_swaps",
            "[device]\nexpert_adapt_max_swaps = \"8\"\n",
        ),
        (
            "device.expert_profile_save",
            "[device]\nexpert_profile_save = 3\n",
        ),
    ] {
        let e = Config::from_toml(text).expect_err(text).to_string();
        assert!(e.contains(key), "{text:?}: {e}");
    }
}

// covers S19-R068
#[test]
fn device_keys_are_config_file_only_and_unknown_device_keys_are_refused() {
    let (_d, p) = file("[device]\nkind = \"auto\"\nvram_reserve_mib = 700\n");
    let f = ConfigFile::open(&p).unwrap();
    let keys = f.view()["keys"].as_array().unwrap().clone();
    assert!(
        keys.iter()
            .all(|e| !e["key"].as_str().unwrap_or("").starts_with("device.")),
        "not in the settings view"
    );
    let e = Config::from_toml("[device]\nkind = \"auto\"\nfast = true\n")
        .expect_err("unknown key")
        .to_string();
    assert!(e.contains("fast"), "{e}");
}

// covers S12g-R002
#[test]
fn mcp_tables_are_typed_with_defaults_and_redacted_secrets() {
    let c = Config::from_toml(
        r#"
[mcp]
timeout_s = 2.5
start_timeout_s = 7
max_result_chars = 1234
max_rounds = 3

[mcp.servers.files]
command = "npx"
args = ["-y", "server-filesystem", "/notes"]
cwd = "/tmp"
env = { TOKEN = "hunter2" }

[mcp.servers.search]
url = "https://example.test/mcp"
headers = { Authorization = "Bearer hunter3" }

[mcp.servers.off]
disabled = true
"#,
    )
    .unwrap();
    assert_eq!(c.mcp.timeout_s, Some(2.5));
    assert_eq!(c.mcp.start_timeout_s, Some(7.0));
    assert_eq!(c.mcp.max_result_chars, Some(1234));
    assert_eq!(c.mcp.max_rounds, Some(3));
    let r = c.mcp.resolved(None).unwrap();
    assert_eq!(
        (
            r.timeout_s,
            r.start_timeout_s,
            r.max_result_chars,
            r.max_rounds
        ),
        (2.5, 7.0, 1234, 3)
    );
    let names: Vec<&str> = r.servers.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["files", "search"]);
    let files = &r.servers[0].1;
    assert_eq!(files.command.as_deref(), Some("npx"));
    assert_eq!(files.args, ["-y", "server-filesystem", "/notes"]);
    assert_eq!(files.cwd.as_deref(), Some("/tmp"));
    assert_eq!(files.env["TOKEN"].expose(), "hunter2");
    assert!(!files.is_http());
    let search = &r.servers[1].1;
    assert_eq!(search.url.as_deref(), Some("https://example.test/mcp"));
    assert_eq!(search.headers["Authorization"].expose(), "Bearer hunter3");
    assert!(search.is_http());

    // defaults
    let d = Config::from_toml("").unwrap().mcp.resolved(None).unwrap();
    assert_eq!(
        (
            d.timeout_s,
            d.start_timeout_s,
            d.max_result_chars,
            d.max_rounds
        ),
        (60.0, 120.0, 20_000, 8)
    );
    assert!(d.servers.is_empty());

    // nothing prints an env value or a header value
    for debug in [format!("{:?}", c.mcp), format!("{r:?}")] {
        assert!(
            !debug.contains("hunter2") && !debug.contains("hunter3"),
            "{debug}"
        );
    }

    // the settings view may not change any MCP key
    let (_d, p) = file("[mcp]\ntimeout_s = 5\n");
    let f = ConfigFile::open(&p).unwrap();
    assert!(
        f.view()["keys"]
            .as_array()
            .unwrap()
            .iter()
            .all(|k| !k["key"].as_str().unwrap().starts_with("mcp."))
    );
    let mut f = f;
    let e = f
        .apply(json!({"mcp.timeout_s": 6}).as_object().unwrap())
        .unwrap_err()
        .to_string();
    assert!(e.contains("cannot be changed"), "{e}");
}

// covers S12g-R002
#[test]
fn bad_mcp_tables_name_the_key_or_server() {
    let cases = [
        ("[mcp]\ntimeout_s = 0\n", "mcp.timeout_s"),
        ("[mcp]\ntimeout_s = -1\n", "mcp.timeout_s"),
        ("[mcp]\nstart_timeout_s = 0\n", "mcp.start_timeout_s"),
        ("[mcp]\nmax_result_chars = 0\n", "mcp.max_result_chars"),
        ("[mcp]\nmax_result_chars = 1.5\n", "mcp.max_result_chars"),
        ("[mcp]\nmax_rounds = 0\n", "mcp.max_rounds"),
        ("[mcp]\nmax_rounds = 2.5\n", "mcp.max_rounds"),
        ("[mcp]\nbogus = 1\n", "bogus"),
        ("[mcp.servers.x]\n", "mcp.servers.x"),
        (
            "[mcp.servers.x]\ncommand = \"a\"\nurl = \"http://a/mcp\"\n",
            "mcp.servers.x",
        ),
        ("[mcp.servers.x]\ncommand = \"\"\n", "mcp.servers.x.command"),
        ("[mcp.servers.x]\nurl = \"ftp://a\"\n", "mcp.servers.x"),
        ("[mcp.servers.x]\ncommand = \"a\"\nextra = 1\n", "extra"),
        ("[mcp.servers.x]\ncommand = 1\n", "command"),
        ("[mcp.servers.x]\ncommand = \"a\"\nargs = [1]\n", "args"),
        (
            "[mcp.servers.x]\ncommand = \"a\"\nenv = { A = 1 }\n",
            "env.A",
        ),
        (
            "[mcp.servers.x]\nurl = \"http://a\"\nheaders = { A = 1 }\n",
            "headers.A",
        ),
        (
            "[mcp.servers.x]\ncommand = \"a\"\ndisabled = \"yes\"\n",
            "disabled",
        ),
    ];
    for (toml, want) in cases {
        let e = Config::from_toml(toml).expect_err(toml).to_string();
        assert!(e.contains(want), "{toml}: {e}");
    }
    // disabled entries are omitted before transport validation
    let c = Config::from_toml("[mcp.servers.x]\ndisabled = true\nurl = \"ftp://a\"\n").unwrap();
    assert!(c.mcp.resolved(None).unwrap().servers.is_empty());
}

// covers S12g-R003
#[test]
fn mcp_config_file_merges_over_the_toml_and_is_validated() {
    let d = tempfile::tempdir().unwrap();
    let path = d.path().join("claude_desktop_config.json");
    std::fs::write(
        &path,
        r#"{"mcpServers": {
            "a": {"command": "from-file", "args": ["1"]},
            "b": {"url": "http://127.0.0.1:9/mcp"},
            "off": {"command": "x", "disabled": true}
        }}"#,
    )
    .unwrap();
    let c = Config::from_toml(
        "[mcp.servers.a]\ncommand = \"from-toml\"\n\n[mcp.servers.c]\ncommand = \"c\"\n\n[mcp.servers.off]\ncommand = \"to-be-disabled\"\n",
    )
    .unwrap();
    let r = c.mcp.resolved(Some(&path)).unwrap();
    let names: Vec<&str> = r.servers.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        ["a", "b", "c"],
        "the file's disabled entry overrides the same-named TOML server"
    );
    let a = &r.servers[0].1;
    assert_eq!(a.command.as_deref(), Some("from-file")); // the file wins a name clash
    assert_eq!(a.args, ["1"]);
    assert!(r.servers[1].1.is_http());

    // the mcp_servers spelling, a BOM and mcpServers winning the whole block when both are present
    std::fs::write(
        &path,
        "\u{feff}{\"mcp_servers\": {\"old\": {\"command\": \"x\"}}, \"mcpServers\": {\"new\": {\"command\": \"y\"}}}",
    )
    .unwrap();
    let r = c.mcp.resolved(Some(&path)).unwrap();
    let names: Vec<&str> = r.servers.iter().map(|(n, _)| n.as_str()).collect();
    // `off` is back: the file no longer disables it, and the TOML server itself is enabled
    assert_eq!(names, ["a", "c", "new", "off"]);

    // a null under one spelling is "not set": the other spelling is still read (it used to fail as "not an object")
    std::fs::write(
        &path,
        r#"{"mcpServers": null, "mcp_servers": {"only": {"command": "z"}}}"#,
    )
    .unwrap();
    let r = c.mcp.resolved(Some(&path)).unwrap();
    let names: Vec<&str> = r.servers.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"only"), "{names:?}");

    // every bad file names the path
    for text in [
        "not json",
        "[]",
        "{}",
        r#"{"mcpServers": []}"#,
        r#"{"mcpServers": {"x": {}}}"#,
        r#"{"mcpServers": {"x": {"command": "a", "args": "b"}}}"#,
        r#"{"mcpServers": {"x": {"command": "a", "env": []}}}"#,
        r#"{"mcpServers": {"x": {"url": "http://a", "headers": "x"}}}"#,
        r#"{"mcpServers": {"x": {"url": "http://a", "type": "sse"}}}"#,
    ] {
        std::fs::write(&path, text).unwrap();
        let e = c.mcp.resolved(Some(&path)).expect_err(text).to_string();
        assert!(e.contains(&path.display().to_string()), "{text}: {e}");
    }
    let missing = d.path().join("missing.json");
    let e = c.mcp.resolved(Some(&missing)).unwrap_err().to_string();
    assert!(e.contains(&missing.display().to_string()), "{e}");
}

// covers S23-R001
#[test]
fn log_section_parses_and_defaults_to_unset() {
    let c = Config::from_toml(
        "[log]\nlevel = \"strata::request=debug,info\"\nformat = \"json\"\nfile = \"/tmp/s.log\"\n",
    )
    .unwrap();
    assert_eq!(c.log.level.as_deref(), Some("strata::request=debug,info"));
    assert_eq!(c.log.format.as_deref(), Some("json"));
    assert_eq!(c.log.file.as_deref(), Some("/tmp/s.log"));
    let d = Config::from_toml("").unwrap();
    assert!(d.log.level.is_none() && d.log.format.is_none() && d.log.file.is_none());
}

// covers S23-R002
#[test]
fn log_keys_are_validated() {
    for (text, key) in [
        ("[log]\nformat = \"yaml\"\n", "log.format"),
        ("[log]\nlevel = 3\n", "log.level"),
        ("[log]\nfile = true\n", "log.file"),
    ] {
        let err = Config::from_toml(text).unwrap_err().to_string();
        assert!(err.contains(key), "{text}: {err}");
    }
    assert!(Config::from_toml("[log]\nfile = \"\"\n").is_ok());
    assert!(Config::from_toml("[log]\nbogus = 1\n").is_err());
}

// covers S23-R019
#[test]
fn metrics_section_parses_defaults_to_unset_and_is_validated() {
    let c = Config::from_toml(
        "[metrics]\nfile = \"/var/log/strata/metrics.jsonl\"\nmax_size_mib = 10\nkeep = 0\n",
    )
    .unwrap();
    assert_eq!(
        c.metrics.file.as_deref(),
        Some("/var/log/strata/metrics.jsonl")
    );
    assert_eq!(c.metrics.max_size_mib, Some(10));
    assert_eq!(c.metrics.keep, Some(0));
    let d = Config::from_toml("").unwrap();
    assert!(
        d.metrics.file.is_none() && d.metrics.max_size_mib.is_none() && d.metrics.keep.is_none()
    );
    assert!(Config::from_toml("[metrics]\nfile = \"\"\n").is_ok());
    for (text, key) in [
        ("[metrics]\nmax_size_mib = 0\n", "metrics.max_size_mib"),
        ("[metrics]\nkeep = -1\n", "metrics.keep"),
        ("[metrics]\nfile = true\n", "metrics.file"),
    ] {
        let err = Config::from_toml(text).unwrap_err().to_string();
        assert!(err.contains(key), "{text}: {err}");
    }
    assert!(Config::from_toml("[metrics]\nbogus = 1\n").is_err());
}

// covers S08-R013
/// The periodic profile save (`device.expert_profile_save_every`, minutes, as upstream's key): a number of minutes, `0`
/// and unset both off, a negative or a non-number refused with the key named.
#[test]
fn expert_profile_save_every_is_typed_in_minutes() {
    let off = Config::from_toml("[device]\nkind = \"vulkan\"\n").unwrap();
    assert_eq!(off.device.expert_profile_save_every, None, "unset: off");
    let c = Config::from_toml(
        "[device]\nexpert_profile_save = \"learned.bin\"\nexpert_profile_save_every = 2.5\n",
    )
    .unwrap();
    assert_eq!(c.device.expert_profile_save_every, Some(2.5));
    let zero = Config::from_toml("[device]\nexpert_profile_save_every = 0\n").unwrap();
    assert_eq!(
        zero.device.expert_profile_save_every,
        Some(0.0),
        "0: quit only, as upstream"
    );
    for text in [
        "[device]\nexpert_profile_save_every = -1\n",
        "[device]\nexpert_profile_save_every = \"10\"\n",
    ] {
        let e = Config::from_toml(text).expect_err(text).to_string();
        assert!(
            e.contains("device.expert_profile_save_every"),
            "{text:?}: {e}"
        );
    }
}

// covers ADR 0021 (device.expert_profile): a path string, unset by default, a typed error for a non-text value
#[test]
fn expert_profile_is_a_path_text_unset_by_default() {
    let off = Config::from_toml("").unwrap();
    assert_eq!(
        off.device.expert_profile, None,
        "unset: the per-tensor placement"
    );
    let c = Config::from_toml("[device]\nexpert_profile = \"learned.strp\"\n").unwrap();
    assert_eq!(c.device.expert_profile.as_deref(), Some("learned.strp"));
    let e = Config::from_toml("[device]\nexpert_profile = 3\n")
        .expect_err("a number is not a path")
        .to_string();
    assert!(e.contains("device.expert_profile"), "{e}");
}

// covers S08-R016 (device.expert_segment_mib): unset by default (512 MiB in the engine), a whole number of MiB, and at
// least 64 (the spec's minimum), so 63 is refused by name and the minimum itself is accepted
#[test]
fn expert_segment_mib_is_a_whole_number_of_at_least_64_mib() {
    let off = Config::from_toml("").unwrap();
    assert_eq!(
        off.device.expert_segment_mib, None,
        "unset: the engine's 512 MiB"
    );
    for mib in [64, 512, 4096] {
        let c = Config::from_toml(&format!("[device]\nexpert_segment_mib = {mib}\n")).unwrap();
        assert_eq!(
            c.device.expert_segment_mib,
            Some(mib),
            "{mib} MiB is accepted"
        );
    }
    let e = Config::from_toml("[device]\nexpert_segment_mib = 63\n")
        .expect_err("below the minimum")
        .to_string();
    assert!(
        e.contains("device.expert_segment_mib") && e.contains("at least 64"),
        "the refusal names the key and the minimum: {e}"
    );
    let e = Config::from_toml("[device]\nexpert_segment_mib = 0.5\n")
        .expect_err("not a whole number")
        .to_string();
    assert!(e.contains("device.expert_segment_mib"), "{e}");
}

// covers S07-R004
#[test]
fn every_kv_spelling_the_cli_takes_is_accepted_in_the_config() {
    // `serve --kv`/`bench --kv` use `KvFormat::parse`; the config field table used to list only f32/f16/int8
    for kv in [
        "f32", "fp32", "f16", "fp16", "int8", "q8_0", "q8", "q4", "q4_0", "k8v4",
    ] {
        let c = Config::from_toml(&format!("[model]\nkv = \"{kv}\"\n"))
            .unwrap_or_else(|e| panic!("{kv}: {e}"));
        assert_eq!(c.model.kv.as_deref(), Some(kv));
    }
    assert!(Config::from_toml("[model]\nkv = \"bogus\"\n").is_err());
}

// covers S27-R018
#[test]
fn device_expert_cache_mib_takes_zero_for_no_store() {
    // unset is not 0: a nemochonk store is then as large as there is room for (S27-R018)
    let mib = |toml: &str| Config::from_toml(toml).unwrap().device.expert_cache_mib;
    assert_eq!(mib(""), None);
    assert_eq!(mib("[device]\nexpert_cache_mib = 0\n"), Some(0));
    assert_eq!(mib("[device]\nexpert_cache_mib = 6000\n"), Some(6000));
    for bad in ["-1", "1048577", "true"] {
        let e = Config::from_toml(&format!("[device]\nexpert_cache_mib = {bad}\n"))
            .unwrap_err()
            .to_string();
        assert!(e.contains("expert_cache_mib"), "{e}");
    }
}

// covers S19-R149
#[test]
fn device_vram_governor_is_an_optional_bool() {
    assert_eq!(Config::from_toml("").unwrap().device.vram_governor, None);
    let c = Config::from_toml("[device]\nvram_governor = true\nexpert_cache_mib = 9000\n").unwrap();
    assert_eq!(c.device.vram_governor, Some(true));
    let e = Config::from_toml("[device]\nvram_governor = 1\n")
        .unwrap_err()
        .to_string();
    assert!(e.contains("vram_governor"), "{e}");
}
