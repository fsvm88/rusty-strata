//! S14-R002..R006, R012: launch decisions, keys, run state, stop.
#![allow(missing_docs)]

mod support;

use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::PathBuf;

use serde_json::json;
use strata_cli::launch::{Access, Decision, Wanted, decide, mask_key, new_key, resolve_network};
use strata_cli::runstate::{Lock, RunState, is_alive, read_all, stop};

fn state(port: u16, pid: u32) -> RunState {
    RunState {
        pid,
        port,
        host: "127.0.0.1".into(),
        access: "local".into(),
        model: "/m/a.gguf".into(),
        context: 8192,
        api_key: None,
        started_at: 1_700_000_000,
        settings: None,
    }
}

fn wanted(port: u16, model: &str) -> Wanted {
    Wanted {
        port,
        model: PathBuf::from(model),
        context: 8192,
        access: Access::Local,
        settings: None,
    }
}

// covers S14-R012
#[test]
fn a_reused_pid_with_another_start_time_is_not_our_server() {
    // the guard that stops `stop()` from signalling an unrelated process after a pid wraps around
    let d = tempfile::tempdir().unwrap();
    let pid = std::process::id();
    let v = json!({"pid": pid, "port": 8082, "host": "127.0.0.1", "access": "local",
        "model": "/m/a.gguf", "context": 8192, "api_key": null, "started_at": 1_700_000_000,
        "proc_start": 1});
    let p = d.path().join("launch-8082.json");
    std::fs::write(&p, v.to_string()).unwrap();
    assert!(read_all(d.path(), &|_| true).is_empty());
    assert!(!p.exists(), "the stale record is removed");
}

// covers S14-R012
#[test]
fn state_round_trips_atomically_and_privately() {
    let d = tempfile::tempdir().unwrap();
    let mut s = state(8080, std::process::id());
    s.api_key = Some("k".repeat(32));
    s.write(d.path()).unwrap();
    let p = d.path().join("launch-8080.json");
    assert_eq!(
        std::fs::metadata(&p).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(
        std::fs::read_dir(d.path()).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp"))
    );
    let all = read_all(d.path(), &|_| true);
    assert_eq!(all, vec![s.clone()]);
    // overwriting replaces
    let mut s2 = s;
    s2.context = 4096;
    s2.write(d.path()).unwrap();
    assert_eq!(read_all(d.path(), &|_| true)[0].context, 4096);
}

// covers S14-R012
#[test]
fn stale_and_damaged_state_is_cleaned() {
    let d = tempfile::tempdir().unwrap();
    state(8080, 4_000_000).write(d.path()).unwrap();
    state(8081, 1).write(d.path()).unwrap();
    std::fs::write(d.path().join("launch-9.json"), "{ not json").unwrap();
    let live = read_all(d.path(), &|pid| pid == 1);
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].port, 8081);
    assert!(
        !d.path().join("launch-8080.json").exists(),
        "stale file removed"
    );
    assert!(
        !d.path().join("launch-9.json").exists(),
        "damaged file removed"
    );
    assert!(!is_alive(4_000_000));
    assert!(is_alive(std::process::id()));
}

// covers S14-R012
#[test]
fn launches_are_serialised_by_a_lock() {
    let d = tempfile::tempdir().unwrap();
    let first = Lock::try_acquire(d.path()).unwrap().expect("first gets it");
    assert!(
        Lock::try_acquire(d.path()).unwrap().is_none(),
        "second must wait"
    );
    drop(first);
    // a sibling test may be between fork and exec holding a copy of the descriptor for an instant: allow a moment
    let reacquired = (0..50).any(|_| {
        Lock::try_acquire(d.path()).unwrap().is_some() || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            false
        }
    });
    assert!(reacquired);
}

// covers S14-R002
// covers S14-R003
#[test]
fn already_running_decisions() {
    let run = state(8080, 1);
    assert_eq!(
        decide(None, &wanted(8080, "/m/a.gguf"), false),
        Decision::Start
    );
    assert_eq!(
        decide(Some(&run), &wanted(8080, "/m/a.gguf"), false),
        Decision::AlreadyRunning
    );
    // same, even with --restart: only different choices restart... but --restart always restarts
    assert_eq!(
        decide(Some(&run), &wanted(8080, "/m/a.gguf"), true),
        Decision::RestartFirst
    );
    match decide(Some(&run), &wanted(8080, "/m/b.gguf"), false) {
        Decision::Conflict(msg) => {
            assert!(
                msg.contains("/m/a.gguf") && msg.contains("8080") && msg.contains("--restart"),
                "{msg}"
            );
            assert!(!msg.contains('\n'), "one line");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        decide(Some(&run), &wanted(8080, "/m/b.gguf"), true),
        Decision::RestartFirst
    );
    let mut ctx = wanted(8080, "/m/a.gguf");
    ctx.context = 4096;
    assert!(matches!(
        decide(Some(&run), &ctx, false),
        Decision::Conflict(_)
    ));
}

// covers S14-R003
#[test]
fn a_changed_setting_conflicts_and_an_old_state_file_still_compares() {
    let mut run = state(8080, 1);
    run.settings = Some("hash-a".into());
    let mut want = wanted(8080, "/m/a.gguf");
    want.settings = Some("hash-b".into());
    match decide(Some(&run), &want, false) {
        Decision::Conflict(msg) => assert!(msg.contains("other settings differ"), "{msg}"),
        other => panic!("{other:?}"),
    }
    want.settings = Some("hash-a".into());
    assert_eq!(decide(Some(&run), &want, false), Decision::AlreadyRunning);
    // a state file written before the hash existed has only the three older fields: keep the old behaviour
    run.settings = None;
    want.settings = Some("hash-b".into());
    assert_eq!(decide(Some(&run), &want, false), Decision::AlreadyRunning);
    // --restart still replaces it whatever the settings
    assert_eq!(decide(Some(&run), &want, true), Decision::RestartFirst);
}

// covers S14-R006
#[test]
fn access_decides_host_and_key() {
    let local = resolve_network(Access::Local, None, false, false).unwrap();
    assert_eq!(
        (local.host.as_str(), local.api_key.clone()),
        ("127.0.0.1", None)
    );
    let lan = resolve_network(Access::Lan, None, false, false).unwrap();
    assert_eq!(lan.host, "0.0.0.0");
    let key = lan.api_key.expect("lan generates a key");
    assert_eq!(key.len(), 32);
    assert_ne!(new_key().unwrap(), new_key().unwrap());
    assert!(
        resolve_network(Access::Lan, None, true, false)
            .unwrap()
            .api_key
            .is_none(),
        "--no-api-key"
    );
    assert_eq!(
        resolve_network(Access::Lan, Some("mine".into()), false, false)
            .unwrap()
            .api_key
            .as_deref(),
        Some("mine")
    );
    assert!(
        resolve_network(Access::Local, None, false, true)
            .unwrap()
            .api_key
            .is_some(),
        "--new-key"
    );
    assert_eq!(mask_key("abcdefghijklmnop"), "abcd…mnop");
    assert_eq!(mask_key("short"), "…");
}

// covers S14-R004
#[test]
fn status_json_and_stop_are_idempotent() {
    let d = tempfile::tempdir().unwrap();
    let mut child = std::process::Command::new("sleep")
        .arg("30")
        .spawn()
        .unwrap();
    let mut s = state(8123, child.id());
    s.api_key = Some("secretsecretsecretsecretsecret12".into());
    s.write(d.path()).unwrap();
    let js = s.status_json(1_700_000_100);
    assert_eq!(js["port"], 8123);
    assert_eq!(js["key"], true);
    assert_eq!(js["uptime_s"], 100);
    assert!(
        !js.to_string().contains("secretsecret"),
        "status never prints the key"
    );
    assert_eq!(js["model"], json!("/m/a.gguf"));
    // stop ends the process and removes the state; the second stop is a no-op
    assert_eq!(
        stop(d.path(), Some(8123), std::time::Duration::from_secs(5)).unwrap(),
        vec![8123]
    );
    let status = child.wait().unwrap();
    assert!(!status.success());
    assert!(read_all(d.path(), &is_alive).is_empty());
    assert!(
        stop(d.path(), Some(8123), std::time::Duration::from_secs(1))
            .unwrap()
            .is_empty()
    );
}

// covers S14-R003
#[test]
fn the_settings_fingerprint_is_stable_and_order_sensitive() {
    use strata_cli::launch::{file_hash, settings_hash};
    let a = ["kv=q4_0".to_owned(), "threads=8".to_owned()];
    let b = ["threads=8".to_owned(), "kv=q4_0".to_owned()];
    assert_eq!(settings_hash(&a), settings_hash(&a));
    assert_ne!(
        settings_hash(&a),
        settings_hash(&b),
        "the caller sorts its parts; a reordered list is a different fingerprint"
    );
    assert_ne!(settings_hash(&a), settings_hash(&["kv=f16".to_owned()]));
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("c.toml");
    std::fs::write(&p, "a = 1\n").unwrap();
    let h = file_hash(&p).unwrap();
    std::fs::write(&p, "a = 2\n").unwrap();
    assert_ne!(h, file_hash(&p).unwrap());
    assert_eq!(file_hash(&d.path().join("missing")), None);
}

// covers S14-R004
#[test]
fn without_a_port_the_key_is_the_newest_servers() {
    // live launches of this very process, so nothing has to run; the lower port is the older one, then the newer
    for (low, high, want) in [(100, 200, "sk-high"), (200, 100, "sk-low")] {
        let d = tempfile::tempdir().unwrap();
        for (port, started_at, key) in [(8101, low, "sk-low"), (8102, high, "sk-high")] {
            let s = RunState {
                started_at,
                api_key: Some(key.into()),
                ..state(port, std::process::id())
            };
            s.write(d.path()).unwrap();
        }
        let show = |port: &[&str]| {
            let dir = d.path().to_str().unwrap();
            let args = [&["launch", "--show-key", "--state-dir", dir], port].concat();
            let run = support::strata_in(d.path(), &args);
            run.stdout.trim().to_owned()
        };
        assert_eq!(show(&[]), want);
        assert_eq!(show(&["--port", "8101"]), "sk-low");
    }
}

// covers S14-R012
#[test]
fn the_state_write_does_not_follow_a_planted_temporary_symlink() {
    let d = tempfile::tempdir().unwrap();
    let target = d.path().join("victim");
    std::fs::write(&target, "keep me").unwrap();
    let dir = d.path().join("state");
    std::fs::create_dir_all(&dir).unwrap();
    // the state dir can be shared; the temp name is predictable (`launch-<port>.json.strata-tmp`)
    let planted = dir.join("launch-8124.json.strata-tmp");
    symlink(&target, &planted).unwrap();
    state(8124, std::process::id()).write(&dir).unwrap();
    assert!(
        planted.symlink_metadata().is_err(),
        "the link was at the name the write uses, and is gone"
    );
    assert_eq!(
        std::fs::read_to_string(&target).unwrap(),
        "keep me",
        "the symlink target must not be truncated"
    );
    assert!(dir.join("launch-8124.json").is_file());
    RunState::remove(&dir, 8124).unwrap();
    assert!(!dir.join("launch-8124.json").exists());
    // removing a file that is already gone is not an error (a concurrent stop may have won)
    RunState::remove(&dir, 8124).unwrap();
}
