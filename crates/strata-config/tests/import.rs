//! S13-R002: importing an upstream `strata-<model>.json` run config.
#![allow(missing_docs)]

use strata_config::Config;
use strata_config::import::from_upstream_json;

const SWIFT: &str = r#"{
 "exe": "/var/lib/strata/strata/engine/strata",
 "args": ["--pack", "/p/pack", "--native", "/m/Swift-00001-of-00002.gguf", "--spec", "4", "--mtp", "/mtp",
          "--max-context", "131072", "--kv", "int8", "--vram-reserve-mib", "2900"],
 "cwd": "/var/lib/strata/strata", "tokenizer": "/p/tokenizer", "model_name": "swift-1.5-iq2_xs",
 "log": "/x.log", "lib_dirs": ["/opt/rocm/lib"], "port": 8080, "backend": "hip",
 "env": {"STRATA_HIPBLASLT_TUNING": "/t.txt"}, "lazy_load": true, "idle_unload_s": 900}"#;

// covers S13-R002
#[test]
fn a_valueless_flag_does_not_become_the_model_path() {
    let i = from_upstream_json(r#"{"args": ["--native", "--max-context", "4096"]}"#).unwrap();
    assert!(!i.toml.contains("model.path"), "{}", i.toml);
}

// covers S13-R002
#[test]
fn a_real_upstream_config_maps_what_we_have_and_warns_about_the_rest() {
    let i = from_upstream_json(SWIFT).unwrap();
    let c = Config::from_toml(&i.toml).unwrap_or_else(|e| panic!("{e}\n{}", i.toml));
    assert_eq!(c.model.name.as_deref(), Some("swift-1.5-iq2_xs"));
    assert_eq!(
        c.model.path.as_deref(),
        Some("/m/Swift-00001-of-00002.gguf")
    );
    assert_eq!(c.model.context, Some(131_072));
    assert_eq!(c.server.port, Some(8080));
    assert!(c.lifecycle.lazy_load);
    assert_eq!(c.lifecycle.idle_unload_s, Some(900.0));
    let w = i.warnings.join("\n");
    for k in [
        "--spec",
        "--mtp",
        "--kv",
        "--vram-reserve-mib",
        "backend",
        "env",
        "exe",
        "lib_dirs",
    ] {
        assert!(w.contains(k), "no warning about {k}:\n{w}");
    }
    assert!(
        !w.contains("port") && !w.contains("lazy_load"),
        "mapped keys are not warned about:\n{w}"
    );
}

// covers S13-R002
#[test]
fn optional_keys_and_sampling_map_across() {
    let j = r#"{"model_name": "m", "host": "0.0.0.0", "api_key": "k", "aliases": ["gpt-4"], "cors_origins": ["http://a"],
        "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 7, "presence_penalty": 0.5},
        "reasoning_budget_tokens": 2048, "fit_max_tokens": true, "anthropic_thinking": "on_request", "effort_position": "end",
        "engine_silence_s": 120, "api_monitor": true, "open_browser": false, "slot_save_path": "/s", "mcp_servers": {}}"#;
    let i = from_upstream_json(j).unwrap();
    let c = Config::from_toml(&i.toml).unwrap();
    assert_eq!(c.server.host.as_deref(), Some("0.0.0.0"));
    assert_eq!(c.model.aliases, ["gpt-4"]);
    assert_eq!(c.server.cors_origins, ["http://a"]);
    assert_eq!(c.sampling.temperature, Some(0.6));
    assert_eq!(c.sampling.seed, Some(7));
    assert_eq!(c.reasoning.budget_tokens, Some(2048));
    assert!(c.reasoning.fit_max_tokens);
    assert_eq!(c.reasoning.effort_position.as_deref(), Some("end"));
    assert_eq!(c.lifecycle.engine_silence_s, Some(120.0));
    assert!(c.server.api_monitor);
    // an API key in the old file is carried over, and the import says the new file must be private
    assert!(
        i.warnings.iter().any(|w| w.contains("chmod 600")),
        "{:?}",
        i.warnings
    );
    assert!(i.warnings.iter().any(|w| w.contains("slot_save_path")));
    assert!(
        !i.warnings.iter().any(|w| w.contains("mcp_servers")),
        "an empty mcp_servers block is mapped without a warning: {:?}",
        i.warnings
    );
}

// covers S13-R002
// covers S12c-R013
#[test]
fn codex_thread_titles_imports_under_server() {
    let i = from_upstream_json(r#"{"model_name": "m", "codex_thread_titles": true}"#).unwrap();
    let c = Config::from_toml(&i.toml).unwrap();
    assert!(c.server.codex_thread_titles);
    assert!(
        !i.warnings.iter().any(|w| w.contains("codex_thread_titles")),
        "{:?}",
        i.warnings
    );
}

// covers S13-R002
#[test]
fn bad_input_is_a_clear_error_and_invalid_values_are_not_imported_silently() {
    assert!(
        from_upstream_json("[1]")
            .unwrap_err()
            .to_string()
            .contains("JSON object")
    );
    assert!(from_upstream_json("{ nope").is_err());
    // a value that fails our validation is dropped with a warning naming the key, the rest still imports
    let i = from_upstream_json(r#"{"model_name": "m", "sampling": {"top_k": 500}, "port": 8080}"#)
        .unwrap();
    let c = Config::from_toml(&i.toml).unwrap();
    assert_eq!(c.sampling.top_k, None);
    assert_eq!(c.server.port, Some(8080));
    assert!(
        i.warnings.iter().any(|w| w.contains("sampling.top_k")),
        "{:?}",
        i.warnings
    );
    // a shell-string before_load is refused for safety, a list is carried over
    let i = from_upstream_json(r#"{"before_load": "free-vram --now"}"#).unwrap();
    assert!(
        Config::from_toml(&i.toml)
            .unwrap()
            .lifecycle
            .before_load
            .is_empty()
    );
    assert!(i.warnings.iter().any(|w| w.contains("before_load")));
    let i = from_upstream_json(r#"{"before_load": ["free-vram", "--now"]}"#).unwrap();
    assert_eq!(
        Config::from_toml(&i.toml).unwrap().lifecycle.before_load,
        ["free-vram", "--now"]
    );
}

// covers S12g-R004
#[test]
fn mcp_servers_and_settings_are_imported_with_warnings() {
    let j = r#"{
      "mcp_servers": {
        "a": {"command": "old", "args": ["x", "y"], "env": {"COUNT": 2, "TEXT": "t"}, "cwd": "/work"},
        "dup": {"command": "from-old"},
        "off": {"command": "x", "disabled": true}
      },
      "mcpServers": {
        "dup": {"url": "http://127.0.0.1:9/mcp", "headers": {"Authorization": "Bearer t"}},
        "both": {"command": "ignored", "url": "https://example.test/mcp"},
        "typed": {"command": "c", "type": "http"},
        "extra": {"command": "c", "unknown": 1}
      },
      "mcp": {"timeout_s": 5, "start_timeout_s": 7, "max_result_chars": 100, "max_rounds": 3, "extra": 1}
    }"#;
    let i = from_upstream_json(j).unwrap();
    let c = Config::from_toml(&i.toml).unwrap_or_else(|e| panic!("{e}\n{}", i.toml));
    let r = c.mcp.resolved(None).unwrap();
    let names: Vec<&str> = r.servers.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["a", "both", "dup", "extra", "typed"]);
    let a = &r.servers[0].1;
    assert_eq!(a.command.as_deref(), Some("old"));
    assert_eq!(a.args, ["x", "y"]);
    assert_eq!(a.env["COUNT"].expose(), "2");
    assert_eq!(a.env["TEXT"].expose(), "t");
    assert_eq!(a.cwd.as_deref(), Some("/work"));
    let both = &r.servers[1].1;
    assert_eq!(both.url.as_deref(), Some("https://example.test/mcp"));
    assert_eq!(both.command, None);
    let dup = &r.servers[2].1;
    assert_eq!(dup.url.as_deref(), Some("http://127.0.0.1:9/mcp"));
    assert_eq!(dup.headers["Authorization"].expose(), "Bearer t");
    assert_eq!(dup.command, None); // mcpServers wins a same-named entry
    let typed = &r.servers[4].1;
    assert_eq!(typed.command.as_deref(), Some("c")); // a non-sse type is dropped
    assert_eq!(
        (
            r.timeout_s,
            r.start_timeout_s,
            r.max_result_chars,
            r.max_rounds
        ),
        (5.0, 7.0, 100, 3)
    );
    let w = i.warnings.join("\n");
    assert!(w.contains("COUNT"), "a non-string env value is warned: {w}");
    assert!(w.contains("command and url"), "{w}");
    assert!(w.contains("mcp.extra"), "{w}");
    assert!(w.contains("mcp_servers.extra.unknown"), "{w}");
}

// covers S12g-R004
#[test]
fn bad_mcp_entries_are_import_errors() {
    for bad in [
        r#"{"mcp_servers": ["x"]}"#,
        r#"{"mcpServers": {"x": {}}}"#,
        r#"{"mcp_servers": {"x": {"command": 1}}}"#,
        r#"{"mcp_servers": {"x": {"command": "a", "args": "b"}}}"#,
        r#"{"mcp_servers": {"x": {"command": "a", "env": []}}}"#,
        r#"{"mcp_servers": {"x": {"url": "http://a", "headers": "x"}}}"#,
        r#"{"mcp_servers": {"x": {"url": "http://a", "type": "sse"}}}"#,
        r#"{"mcp": []}"#,
        r#"{"mcp": {"timeout_s": 0}}"#,
        r#"{"mcp": {"start_timeout_s": "fast"}}"#,
        r#"{"mcp": {"max_result_chars": 0}}"#,
        r#"{"mcp": {"max_rounds": 1.5}}"#,
    ] {
        assert!(from_upstream_json(bad).is_err(), "{bad}");
    }
    // a disabled entry is imported as disabled and never started, so its transport is not validated (as in `mcp.rs`)
    let i = from_upstream_json(
        r#"{"mcp_servers": {"off": {"command": "a", "type": "sse", "disabled": true}}}"#,
    )
    .unwrap();
    let c = Config::from_toml(&i.toml).unwrap();
    assert!(c.mcp.servers["off"].disabled);
    // a disabled entry without a command or url is preserved, not rejected
    let i = from_upstream_json(r#"{"mcp_servers": {"off": {"disabled": true}}}"#).unwrap();
    let c = Config::from_toml(&i.toml).unwrap();
    assert!(c.mcp.servers["off"].disabled);
    assert!(c.mcp.resolved(None).unwrap().servers.is_empty());
}

// covers S13-R003
#[test]
fn an_mcp_url_the_server_would_refuse_is_never_written() {
    // the MCP block is appended after the per-key trial parse; the finished document must still load
    let err = from_upstream_json(
        r#"{"model_name": "m", "mcp_servers": {"x": {"url": "ftp://example.test/x"}}}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("http"), "{err}");
}
