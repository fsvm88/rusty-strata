//! S14-R025: `strata update`. Every install goes into a temporary prefix; the real install is never touched.
#![allow(missing_docs)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sha2::{Digest, Sha256};
use strata_cli::runstate::RunState;
use strata_cli::update::{default_prefix, is_release_tarball, newest_tarball};

const FILES: [(&str, &[u8]); 10] = [
    ("data/draft_vocab.bin", b"vocab"),
    ("data/expert-profile.bin", b"profile"),
    ("data/draft_vocab_en.bin", b"vocab en"),
    ("data/draft_vocab_fr.bin", b"vocab fr"),
    ("data/draft_vocab_cyrillic.bin", b"vocab cyrillic"),
    ("data/expert-profile-coder.bin", b"profile coder"),
    ("data/README.md", b"readme"),
    ("THIRD_PARTY_NOTICES.md", b"notices"),
    ("RELEASE.md", b"release"),
    ("LICENSE", b"license"),
];

fn sha(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Stages a release directory `strata-<name>/` under `root` and packs it as `root/strata-<name>.tar.gz`. `skip_sum`
/// leaves one file out of SHA256SUMS; `binary` is the content of `strata`.
fn make_release(root: &Path, name: &str, binary: &[u8], skip_sum: Option<&str>) -> PathBuf {
    let stage = root.join("stage");
    let dir = stage.join(format!("strata-{name}"));
    std::fs::create_dir_all(dir.join("data")).unwrap();
    std::fs::write(dir.join("strata"), binary).unwrap();
    let mut sums = format!("{}  strata\n", sha(binary));
    for (path, bytes) in FILES {
        std::fs::write(dir.join(path), bytes).unwrap();
        if Some(path) != skip_sum {
            sums.push_str(&format!("{}  {path}\n", sha(bytes)));
        }
    }
    std::fs::write(dir.join("SHA256SUMS"), sums).unwrap();
    let tarball = root.join(format!("strata-{name}.tar.gz"));
    let st = Command::new("tar")
        .arg("-czf")
        .arg(&tarball)
        .arg("-C")
        .arg(&stage)
        .arg(format!("strata-{name}"))
        .status()
        .expect("tar runs");
    assert!(st.success());
    tarball
}

fn strata(args: &[&str], env: &[(&str, &Path)]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_strata"));
    c.args(args);
    for (k, v) in env {
        c.env(k, v);
    }
    c.output().unwrap()
}

// covers S14-R025
#[test]
fn a_tarball_name_is_recognised_and_the_newest_one_is_picked() {
    assert!(is_release_tarball("strata-0.2.0-x86_64-linux.tar.gz"));
    assert!(!is_release_tarball("strata--linux.tar.gz"));
    assert!(!is_release_tarball("other-0.2.0-x86_64-linux.tar.gz"));
    assert!(!is_release_tarball("strata-0.2.0-x86_64-linux.zip"));

    let d = tempfile::tempdir().unwrap();
    let old = d.path().join("strata-0.1.0-x86_64-linux.tar.gz");
    let new = d.path().join("strata-0.2.0-x86_64-linux.tar.gz");
    let t0 = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000);
    for (p, t) in [(&old, t0), (&new, t0 + std::time::Duration::from_secs(60))] {
        let f = std::fs::File::create(p).unwrap();
        f.set_modified(t).unwrap();
    }
    std::fs::write(d.path().join("notes.txt"), b"x").unwrap();
    assert_eq!(newest_tarball(d.path()).unwrap(), Some(new));
    let empty = tempfile::tempdir().unwrap();
    assert_eq!(newest_tarball(empty.path()).unwrap(), None);
}

// covers S14-R025
#[test]
fn the_scratch_directory_is_private_and_never_reused() {
    use std::os::unix::fs::PermissionsExt;
    let d = tempfile::tempdir().unwrap();
    let a = strata_cli::update::scratch_dir(d.path()).unwrap();
    let b = strata_cli::update::scratch_dir(d.path()).unwrap();
    assert_ne!(a, b, "two runs never share a scratch directory");
    for p in [&a, &b] {
        assert!(p.is_dir());
        assert_eq!(
            std::fs::metadata(p).unwrap().permissions().mode() & 0o777,
            0o700,
            "the scratch directory is private"
        );
        std::fs::remove_dir(p).unwrap();
    }
}

// covers S14-R025
#[test]
fn a_tarball_member_outside_the_release_is_refused_before_extraction() {
    let d = tempfile::tempdir().unwrap();
    let outside = d.path().join("escape.txt");
    std::fs::write(&outside, b"x").unwrap();
    let tarball = d.path().join("strata-hostile-linux.tar.gz");
    let st = Command::new("tar")
        .arg("-Pczf")
        .arg(&tarball)
        .arg(&outside)
        .status()
        .expect("tar runs");
    assert!(st.success());
    let into = tempfile::tempdir().unwrap();
    let err = strata_cli::update::extract(&tarball, into.path()).unwrap_err();
    assert!(err.contains("outside its release directory"), "{err}");
    assert!(
        std::fs::read_dir(into.path()).unwrap().next().is_none(),
        "nothing was unpacked"
    );
}

// covers S14-R025
#[test]
fn a_tarball_with_another_top_directory_is_refused() {
    let d = tempfile::tempdir().unwrap();
    let stage = d.path().join("stage");
    std::fs::create_dir_all(stage.join("other")).unwrap();
    std::fs::write(stage.join("other/x"), b"x").unwrap();
    let tarball = d.path().join("strata-other-linux.tar.gz");
    let st = Command::new("tar")
        .arg("-czf")
        .arg(&tarball)
        .arg("-C")
        .arg(&stage)
        .arg("other")
        .status()
        .expect("tar runs");
    assert!(st.success());
    let into = tempfile::tempdir().unwrap();
    let err = strata_cli::update::extract(&tarball, into.path()).unwrap_err();
    assert!(err.contains("outside its release directory"), "{err}");
    assert!(std::fs::read_dir(into.path()).unwrap().next().is_none());
}

// covers S14-R025
#[test]
fn the_default_prefix_is_the_parent_of_the_binary_directory() {
    assert_eq!(
        default_prefix(Path::new("/usr/local/bin/strata")),
        Some(PathBuf::from("/usr/local"))
    );
}

// covers S14-R025
#[test]
fn without_a_tarball_update_reports_the_status_and_changes_nothing() {
    let prefix = tempfile::tempdir().unwrap();
    let o = strata(
        &["update", "--prefix", prefix.path().to_str().unwrap()],
        &[],
    );
    assert_eq!(o.status.code(), Some(0));
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(text.contains("no release given"), "{text}");
    assert!(text.contains(env!("CARGO_PKG_VERSION")), "{text}");
    assert!(!prefix.path().join("bin").exists());
}

// covers S14-R025
#[test]
fn from_and_dist_together_are_a_usage_error() {
    let o = strata(&["update", "--from", "a.tar.gz", "--dist", "."], &[]);
    assert_eq!(o.status.code(), Some(2));
}

// covers S14-R025
#[test]
fn without_yes_the_plan_is_printed_and_nothing_is_installed() {
    let work = tempfile::tempdir().unwrap();
    let tarball = make_release(work.path(), "0.3.0-x86_64-linux", b"binary v3", None);
    let prefix = work.path().join("prefix");
    let o = strata(
        &[
            "update",
            "--from",
            tarball.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(text.contains("files match SHA256SUMS"), "{text}");
    assert!(text.contains("not installed"), "{text}");
    assert!(!prefix.exists(), "a plan writes nothing");
}

// covers S14-R025
#[test]
fn yes_installs_the_files_and_keeps_the_previous_binary_as_bak() {
    let work = tempfile::tempdir().unwrap();
    let prefix = work.path().join("prefix");
    let v1 = make_release(work.path(), "0.3.0-x86_64-linux", b"binary v1", None);
    let v2 = make_release(work.path(), "0.4.0-x86_64-linux", b"binary v2", None);
    let run = |t: &Path| {
        strata(
            &[
                "update",
                "--from",
                t.to_str().unwrap(),
                "--prefix",
                prefix.to_str().unwrap(),
                "--yes",
            ],
            &[],
        )
    };
    let o = run(&v1);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let bin = prefix.join("bin/strata");
    assert_eq!(std::fs::read(&bin).unwrap(), b"binary v1");
    assert_eq!(
        std::fs::read(prefix.join("share/strata/data/draft_vocab.bin")).unwrap(),
        b"vocab"
    );
    assert_eq!(
        std::fs::read(prefix.join("share/strata/data/expert-profile-coder.bin")).unwrap(),
        b"profile coder",
        "the extra upstream assets are installed too"
    );
    assert_eq!(
        std::fs::read(prefix.join("share/strata/RELEASE.md")).unwrap(),
        b"release"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&bin).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o755);
    }
    assert!(
        !prefix.join("bin/strata.bak").exists(),
        "nothing replaced yet"
    );

    let o = run(&v2);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert_eq!(std::fs::read(&bin).unwrap(), b"binary v2");
    assert_eq!(
        std::fs::read(prefix.join("bin/strata.bak")).unwrap(),
        b"binary v1"
    );
    // no temporary file is left behind in the bin directory
    let leftovers: Vec<_> = std::fs::read_dir(prefix.join("bin"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".new"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

// covers S14-R025
#[test]
fn a_failed_commit_restores_every_file_already_replaced() {
    let work = tempfile::tempdir().unwrap();
    let prefix = work.path().join("prefix");
    let v1 = make_release(work.path(), "0.3.0-x86_64-linux", b"binary v1", None);
    let v2 = make_release(work.path(), "0.4.0-x86_64-linux", b"binary v2", None);
    let run = |t: &Path| {
        strata(
            &[
                "update",
                "--from",
                t.to_str().unwrap(),
                "--prefix",
                prefix.to_str().unwrap(),
                "--yes",
            ],
            &[],
        )
    };
    let o = run(&v1);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    // A later destination is a directory, so the commit fails after the binary and five data files are already in
    // place: the rollback must restore all of them from their `.bak` copies.
    let blocked = prefix.join("share/strata/data/expert-profile-coder.bin");
    std::fs::remove_file(&blocked).unwrap();
    std::fs::create_dir(&blocked).unwrap();
    let o = run(&v2);
    assert_ne!(
        o.status.code(),
        Some(0),
        "an install that cannot put every file in place must fail"
    );
    for (src, bytes) in FILES {
        let (_, dst) = strata_cli::update::INSTALL_FILES
            .iter()
            .find(|(s, _)| *s == src)
            .unwrap_or_else(|| panic!("{src} is not an install file"));
        if *dst == "share/strata/data/expert-profile-coder.bin" {
            assert!(prefix.join(dst).is_dir(), "the blocking entry stays");
            continue;
        }
        let got =
            std::fs::read(prefix.join(dst)).unwrap_or_else(|e| panic!("{dst} (from {src}): {e}"));
        assert_eq!(got, bytes, "{dst} must be back to the previous release");
    }
    assert_eq!(
        std::fs::read(prefix.join("bin/strata")).unwrap(),
        b"binary v1"
    );
    assert!(
        !prefix.join("bin/.strata.new").exists(),
        "the staged temporary file is removed"
    );
    assert!(
        !prefix.join("bin/strata.bak").exists(),
        "a restored file consumes its backup"
    );
}

// covers S14-R025
#[test]
fn a_damaged_release_installs_nothing() {
    let work = tempfile::tempdir().unwrap();
    make_release(work.path(), "0.5.0-x86_64-linux", b"binary v5", None);
    // the same release again, with the binary altered after SHA256SUMS was written
    let real = work.path().join("stage/strata-0.5.0-x86_64-linux");
    let stage = work.path().join("tamper");
    let dir = stage.join("strata-0.5.0-x86_64-linux");
    std::fs::create_dir_all(dir.join("data")).unwrap();
    for entry in std::fs::read_dir(&real).unwrap().flatten() {
        if entry.path().is_file() {
            std::fs::copy(entry.path(), dir.join(entry.file_name())).unwrap();
        }
    }
    for entry in std::fs::read_dir(real.join("data")).unwrap().flatten() {
        std::fs::copy(entry.path(), dir.join("data").join(entry.file_name())).unwrap();
    }
    std::fs::write(dir.join("strata"), b"binary EVIL").unwrap();
    let bad = work.path().join("bad.tar.gz");
    let st = Command::new("tar")
        .arg("-czf")
        .arg(&bad)
        .arg("-C")
        .arg(&stage)
        .arg("strata-0.5.0-x86_64-linux")
        .status()
        .unwrap();
    assert!(st.success());
    let prefix = work.path().join("prefix");
    let o = strata(
        &[
            "update",
            "--from",
            bad.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
            "--yes",
        ],
        &[],
    );
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("checksum mismatch"));
    assert!(!prefix.exists());
}

// covers S14-R025
#[test]
fn a_release_that_does_not_list_every_installed_file_is_refused() {
    let work = tempfile::tempdir().unwrap();
    let tarball = make_release(
        work.path(),
        "0.6.0-x86_64-linux",
        b"binary v6",
        Some("RELEASE.md"),
    );
    let prefix = work.path().join("prefix");
    let o = strata(
        &[
            "update",
            "--from",
            tarball.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("does not list RELEASE.md"));
}

// covers S14-R025
#[test]
fn a_running_launch_refuses_the_install() {
    let work = tempfile::tempdir().unwrap();
    let tarball = make_release(work.path(), "0.7.0-x86_64-linux", b"binary v7", None);
    let runtime = work.path().join("runtime");
    let state = runtime.join("strata");
    std::fs::create_dir_all(&state).unwrap();
    // this test process is alive, so its state file counts as a live launch
    RunState {
        pid: std::process::id(),
        port: 8099,
        host: "127.0.0.1".into(),
        access: "local".into(),
        model: "tiny.gguf".into(),
        context: 8192,
        api_key: None,
        started_at: 0,
        settings: None,
    }
    .write(&state)
    .unwrap();
    let prefix = work.path().join("prefix");
    let o = strata(
        &[
            "update",
            "--from",
            tarball.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
            "--yes",
        ],
        &[("XDG_RUNTIME_DIR", &runtime)],
    );
    assert_eq!(o.status.code(), Some(1));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("refusing to install"), "{err}");
    assert!(!prefix.exists());
}

// covers S14-R025
#[test]
fn a_downgrade_is_refused_unless_forced_and_an_upgrade_goes_ahead() {
    let work = tempfile::tempdir().unwrap();
    let prefix = work.path().join("prefix");
    let newer = make_release(work.path(), "v0.3.0-x86_64-linux", b"binary v3", None);
    let older = make_release(work.path(), "v0.2.0-x86_64-linux", b"binary v2", None);
    let run = |t: &Path, extra: &[&str]| {
        let mut args = vec![
            "update",
            "--from",
            t.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
            "--yes",
        ];
        args.extend_from_slice(extra);
        strata(&args, &[])
    };
    assert_eq!(run(&newer, &[]).status.code(), Some(0));
    // the install now records v0.3.0 (the release's RELEASE.md is replaced by a headed one)
    let bin = prefix.join("bin/strata");
    std::fs::write(
        prefix.join("share/strata/RELEASE.md"),
        "# strata v0.3.0 (x86_64, linux)\n",
    )
    .unwrap();

    let o = run(&older, &[]);
    assert_eq!(o.status.code(), Some(1));
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(
        err.contains("refusing to downgrade v0.3.0 to v0.2.0"),
        "{err}"
    );
    assert_eq!(
        std::fs::read(&bin).unwrap(),
        b"binary v3",
        "nothing changed"
    );

    // the plan form refuses the same way
    let o = strata(
        &[
            "update",
            "--from",
            older.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
        ],
        &[],
    );
    assert_eq!(o.status.code(), Some(1));

    let o = run(&older, &["--force"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert_eq!(std::fs::read(&bin).unwrap(), b"binary v2");

    // the forced install copied the test release's header-less RELEASE.md; record v0.2.0 again, then upgrade
    std::fs::write(
        prefix.join("share/strata/RELEASE.md"),
        "# strata v0.2.0 (x86_64, linux)\n",
    )
    .unwrap();
    // an upgrade over the headed install goes ahead without --force
    let o = run(&newer, &["--output", "json"]);
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["release_version"], "v0.3.0");
    assert_eq!(v["previous"], "v0.2.0");
    assert_eq!(std::fs::read(&bin).unwrap(), b"binary v3");
}

// covers S14-R025
#[test]
fn dist_installs_the_newest_tarball_in_the_directory() {
    let work = tempfile::tempdir().unwrap();
    let dist = work.path().join("dist");
    std::fs::create_dir_all(&dist).unwrap();
    let old = make_release(work.path(), "0.8.0-x86_64-linux", b"binary old", None);
    std::fs::rename(&old, dist.join(old.file_name().unwrap())).unwrap();
    let new = make_release(work.path(), "0.9.0-x86_64-linux", b"binary new", None);
    std::fs::rename(&new, dist.join(new.file_name().unwrap())).unwrap();
    let t0 = std::time::UNIX_EPOCH + std::time::Duration::from_secs(2_000_000);
    std::fs::File::options()
        .write(true)
        .open(dist.join("strata-0.8.0-x86_64-linux.tar.gz"))
        .unwrap()
        .set_modified(t0)
        .unwrap();
    std::fs::File::options()
        .write(true)
        .open(dist.join("strata-0.9.0-x86_64-linux.tar.gz"))
        .unwrap()
        .set_modified(t0 + std::time::Duration::from_secs(60))
        .unwrap();
    let prefix = work.path().join("prefix");
    let o = strata(
        &[
            "update",
            "--dist",
            dist.to_str().unwrap(),
            "--prefix",
            prefix.to_str().unwrap(),
            "--yes",
            "--output",
            "json",
        ],
        &[],
    );
    assert_eq!(
        o.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(v["release"], "strata-0.9.0-x86_64-linux");
    assert_eq!(v["applied"], true);
    assert_eq!(
        std::fs::read(prefix.join("bin/strata")).unwrap(),
        b"binary new"
    );
}
