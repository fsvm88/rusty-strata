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
    assert!(i.warnings.iter().any(|w| w.contains("mcp_servers")));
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
