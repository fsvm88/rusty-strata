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
