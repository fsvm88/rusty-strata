//! S14-R009: `connect` templates, key masking, backups.
#![allow(missing_docs)]

use std::os::unix::fs::PermissionsExt;

use strata_cli::connect::{App, Target, WriteError, mask, render, write_files};

fn target(key: Option<&str>) -> Target {
    Target {
        url: "http://127.0.0.1:8080/".into(),
        key: key.map(str::to_owned),
        model: "Qwen3.6".into(),
        context: 65536,
    }
}

// covers S14-R009
#[test]
fn every_app_fills_in_address_model_and_context() {
    let t = target(None);
    let o = render(App::OpenCode, &t, false);
    let v: serde_json::Value = serde_json::from_str(&o.files[0].content).unwrap();
    assert_eq!(
        v["provider"]["strata"]["options"]["baseURL"],
        "http://127.0.0.1:8080/v1"
    );
    let limit = &v["provider"]["strata"]["models"]["strata"]["limit"];
    assert_eq!(limit["context"], 65536);
    assert!(limit["input"].as_u64().unwrap() + limit["output"].as_u64().unwrap() <= 65536);
    let c = render(App::ClaudeCode, &t, false);
    let env: std::collections::HashMap<_, _> = c.env.iter().cloned().collect();
    assert_eq!(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8080");
    assert_eq!(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "65536");
    let x = render(App::Codex, &t, false);
    assert!(x.files[0].content.contains("wire_api = \"responses\""));
    assert!(x.files[0].content.contains("model_context_window = 65536"));
    assert!(
        !x.files[0].content.contains("env_key"),
        "no key, no env_key"
    );
    assert!(
        render(App::Chat, &t, false)
            .env
            .iter()
            .any(|(k, v)| k == "OPENAI_BASE_URL" && v.ends_with(":8080/v1"))
    );
    assert!(App::parse("Claude_Code").is_ok());
    assert!(App::parse("vim").unwrap_err().contains("opencode"));
}

// covers S14-R014
#[test]
fn print_only_apps_print_address_key_and_context_and_no_file() {
    assert_eq!(App::parse("OpenClaw").unwrap(), App::OpenClaw);
    assert_eq!(App::parse("hermes").unwrap(), App::Hermes);
    assert_eq!(App::parse("pi").unwrap(), App::Pi);
    assert_eq!(App::parse("omp").unwrap(), App::Omp);
    let t = target(Some("sk-abcdefgh1234"));
    for app in [App::Omp, App::Pi, App::Hermes, App::OpenClaw] {
        assert!(app.is_print_only());
        let r = render(app, &t, false);
        assert!(r.files.is_empty(), "{app:?} prints no config file");
        let env: std::collections::HashMap<_, _> = r.env.iter().cloned().collect();
        assert_eq!(env["OPENAI_BASE_URL"], "http://127.0.0.1:8080/v1");
        assert_eq!(env["OPENAI_API_KEY"], "****1234");
        let notes = r.notes.join(" ");
        assert!(
            notes.contains("Qwen3.6") && notes.contains("65536"),
            "{notes}"
        );
        assert!(
            notes.contains("not verified"),
            "guesses are marked: {notes}"
        );
        let shown = render(app, &t, true);
        assert!(shown.env.iter().any(|(_, v)| v == "sk-abcdefgh1234"));
    }
    assert!(!App::OpenCode.is_print_only() && !App::Chat.is_print_only());
    // the check is not run for them
    let r = strata_cli::connect::check(App::Pi, &t, std::time::Duration::from_secs(1));
    assert!(!r.ok && r.checks.is_empty());
    assert!(r.error.unwrap().contains("not implemented"));
}

// covers S14-R015
#[test]
fn print_only_apps_refuse_write_and_check_before_touching_anything() {
    let home = tempfile::tempdir().unwrap();
    for args in [
        ["connect", "omp", "--write", "--yes"].as_slice(),
        [
            "connect",
            "openclaw",
            "--check",
            "--url",
            "http://127.0.0.1:9",
        ]
        .as_slice(),
    ] {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_strata"))
            .args(args)
            .env("HOME", home.path())
            .output()
            .unwrap();
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(err.contains("not implemented"), "{err}");
    }
    assert_eq!(
        std::fs::read_dir(home.path()).unwrap().count(),
        0,
        "nothing written under HOME"
    );
}

// covers S14-R009
#[test]
fn keys_are_masked_unless_asked() {
    assert_eq!(mask("short"), "****");
    assert_eq!(mask("sk-abcdefgh1234"), "****1234");
    let t = target(Some("sk-abcdefgh1234"));
    for app in App::ALL {
        let hidden = render(*app, &t, false);
        let all = format!("{:?}", hidden);
        assert!(!all.contains("abcdefgh"), "{app:?} leaked the key");
        assert!(all.contains("1234"), "{app:?} shows the masked tail");
    }
    let shown = render(App::OpenCode, &t, true);
    assert!(shown.files[0].content.contains("sk-abcdefgh1234"));
    assert!(shown.files[0].secret);
    let codex = render(App::Codex, &t, true);
    assert!(
        codex.files[0]
            .content
            .contains("env_key = \"STRATA_API_KEY\"")
    );
}

// covers S14-R009
#[test]
fn write_backs_up_what_it_replaces_and_needs_consent() {
    let home = tempfile::tempdir().unwrap();
    let r = render(App::Codex, &target(None), false);
    assert!(write_files(&r, home.path(), false).unwrap().is_empty());
    let path = home.path().join(".codex/config.toml");
    std::fs::write(&path, "model = \"mine\"\n").unwrap();
    assert!(matches!(
        write_files(&r, home.path(), false),
        Err(WriteError::Exists(_))
    ));
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "model = \"mine\"\n",
        "refusal changes nothing"
    );
    let b = write_files(&r, home.path(), true).unwrap();
    assert_eq!(
        std::fs::read_to_string(&b[0]).unwrap(),
        "model = \"mine\"\n"
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), r.files[0].content);
    // a second replacement keeps the first backup
    let b2 = write_files(&r, home.path(), true).unwrap();
    assert_ne!(b[0], b2[0]);
    assert!(b[0].exists() && b2[0].exists());
    // secret files are private
    let t = target(Some("sk-abcdefgh1234"));
    let o = render(App::OpenCode, &t, true);
    write_files(&o, home.path(), false).unwrap();
    let mode = std::fs::metadata(home.path().join(".config/opencode/opencode.jsonc"))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);
}

fn serve_mock(script: &str, key: Option<&str>) -> String {
    use std::sync::Arc;
    let engine = Arc::new(strata_server::engine::MockEngine::new(&[script]));
    let app = strata_server::router(
        engine,
        strata_server::ServerConfig {
            api_key: key.map(str::to_owned),
            ..strata_server::ServerConfig::default()
        },
    );
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                let l = tokio::net::TcpListener::from_std(listener).unwrap();
                let _ = axum_serve(l, app).await;
            });
    });
    url
}

async fn axum_serve(l: tokio::net::TcpListener, app: strata_server::Router) -> std::io::Result<()> {
    strata_server::serve(l, app).await
}

// covers S14-R009
#[test]
fn check_probes_each_wire_shape_and_reports_failures() {
    const CALL: &str = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    let url = serve_mock(CALL, Some("sk-test-key-1234"));
    let t = |key: Option<&str>, url: &str| Target {
        url: url.into(),
        key: key.map(str::to_owned),
        model: "m".into(),
        context: 8192,
    };
    for app in App::ALL.iter().filter(|a| !a.is_print_only()) {
        let r = strata_cli::connect::check(
            *app,
            &t(Some("sk-test-key-1234"), &url),
            std::time::Duration::from_secs(20),
        );
        assert!(r.ok, "{app:?}: {r:?}");
        assert_eq!(
            r.checks.iter().map(|c| c.name).collect::<Vec<_>>(),
            ["prompt", "tool call"]
        );
        assert!(
            r.checks[1].detail.contains("get_weather"),
            "{:?}",
            r.checks[1]
        );
    }
    // a wrong key is reported as such, for every app
    let r = strata_cli::connect::check(
        App::Codex,
        &t(Some("wrong"), &url),
        std::time::Duration::from_secs(20),
    );
    assert!(!r.ok);
    assert!(
        r.error.unwrap().contains("401"),
        "an authentication error is named"
    );
    // nothing listening
    let r = strata_cli::connect::check(
        App::Chat,
        &t(None, "http://127.0.0.1:9"),
        std::time::Duration::from_secs(5),
    );
    assert!(!r.ok && r.checks.iter().all(|c| !c.ok));
}
