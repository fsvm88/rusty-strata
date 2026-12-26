//! S27-R011 through the real binary: `serve`, `bench` and `tune` with `--device auto` on a tiny `nemochonk` file.
#![allow(missing_docs)]

mod support;

use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::Value;
use strata_testkit::require;

/// The backends of `auto` in their order, and whether this build has them.
const ORDER: [(&str, bool); 2] = [
    ("hip", cfg!(feature = "hip")),
    ("vulkan", cfg!(feature = "vulkan")),
];

/// `strata serve` with its model loaded; killed at the end of the test, also of one that fails.
struct Server {
    child: Child,
    log: Arc<Mutex<Vec<String>>>,
    health: Value,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    fn start(home: &Path, model: &Path, args: &[&str]) -> Self {
        Self::start_with(home, model, args, &[])
    }

    fn start_with(home: &Path, model: &Path, args: &[&str], env: &[(&str, &str)]) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .unwrap()
            .port();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_strata"));
        cmd.args(["serve", "--context", "128", "--port", &port.to_string()])
            .arg("--model")
            .arg(model)
            .args(args)
            .env("HOME", home)
            .env("XDG_DATA_HOME", home.join("data"))
            .env("XDG_CONFIG_HOME", home.join("cfg"))
            .env("NO_COLOR", "1")
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        for (k, _) in std::env::vars().filter(|(k, _)| k.starts_with("STRATA_")) {
            cmd.env_remove(k);
        }
        let mut child = cmd.spawn().unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        let (sink, stderr) = (log.clone(), child.stderr.take().unwrap());
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                sink.lock().unwrap().push(line);
            }
        });
        let mut server = Self {
            child,
            log,
            health: Value::Null,
        };
        let start = Instant::now();
        loop {
            // it listens once the model is loaded
            let answer = ureq::get(format!("http://127.0.0.1:{port}/health")).call();
            if let Ok(mut answer) = answer {
                let text = answer.body_mut().read_to_string().unwrap();
                server.health = serde_json::from_str(&text).unwrap();
                assert_eq!(server.health["loaded"], true, "{text}");
                return server;
            }
            let ended = server.child.try_wait().unwrap();
            assert!(
                ended.is_none() && start.elapsed().as_secs() < 30,
                "{args:?}: {ended:?}: {:#?}",
                server.log.lock().unwrap()
            );
            std::thread::sleep(Duration::from_millis(30));
        }
    }

    fn lines(&self, parts: &[&str]) -> Vec<String> {
        let log = self.log.lock().unwrap();
        log.iter()
            .filter(|l| parts.iter().all(|p| l.contains(p)))
            .cloned()
            .collect()
    }

    /// The worker threads by the line of the load.
    fn threads(&self) -> usize {
        let lines = self.lines(&["model loaded"]);
        assert_eq!(lines.len(), 1, "{lines:?}");
        let word = lines[0]
            .split_whitespace()
            .find_map(|w| w.strip_prefix("threads="));
        word.expect("no threads").parse().unwrap()
    }

    fn assert_on_the_cpu(&self) {
        let h = &self.health;
        assert_eq!(h["device"], "cpu", "{h}");
        assert!(h["offload"].is_null() && h["expert_store"].is_null(), "{h}");
        let skipped = self.lines(&["strata::device", "INFO", "skipped"]);
        assert_eq!(skipped.len(), 2, "{skipped:?}");
        for (line, (name, _)) in skipped.iter().zip(ORDER) {
            assert!(line.contains(&format!("{name}: ")), "{name}: {skipped:?}");
        }
        let warned = self.lines(&["strata::device", "WARN"]);
        assert_eq!(warned.len(), 1, "{warned:?}");
        assert!(warned[0].contains("CPU"), "{warned:?}");
    }
}

/// `strata bench` with a few tokens: its JSON report, or its error.
fn bench(home: &Path, model: &Path, args: &[&str]) -> Result<Value, String> {
    let model = model.to_str().unwrap();
    let fixed = [
        "bench",
        "--model",
        model,
        "--prompt-tokens",
        "8",
        "--gen",
        "4",
        "--reps",
        "1",
        "--output",
        "json",
    ];
    let run = support::strata_in(home, &[&fixed[..], args].concat());
    let v: Value = serde_json::from_str(&run.stdout)
        .unwrap_or_else(|e| panic!("{args:?}: {e}: {}{}", run.stdout, run.stderr));
    assert_eq!(v["ok"], run.code == 0, "{v}");
    match v["error"].as_str() {
        Some(e) => Err(e.to_owned()),
        None => Ok(v),
    }
}

/// A store of unset size is as large as there is room for and the file has experts. Whatever goes wrong, it does not fill the card.
const BUDGET: [&str; 2] = ["--vram-budget-mib", "256"];

/// What serves `model` under `auto` here: the first backend that `--device` can use by its name.
fn expected(home: &Path, model: &Path) -> &'static str {
    for (name, _) in ORDER.into_iter().filter(|(_, built)| *built) {
        match bench(home, model, &["--device", name, BUDGET[0], BUDGET[1]]) {
            Ok(v) => {
                assert_eq!(v["engine"], name);
                return name;
            }
            Err(e) => require::not_loaded(name, &e),
        }
    }
    "cpu"
}

// covers S27-R026: in a build without a backend no device is missing
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    let built: Vec<_> = ORDER.iter().filter(|b| b.1).map(|b| b.0).collect();
    require::check_hidden_card("", &built);
}

// covers S27-R011: the reason of a skipped backend follows its name, which is not said again; a device asked for by its name
// still says which one failed
#[cfg(feature = "vulkan")]
#[test]
fn a_skipped_vulkan_is_named_once() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "q8.gguf", true);
    let hidden = [
        ("HIP_VISIBLE_DEVICES", "-1"),
        ("VK_DRIVER_FILES", "/nonexistent.json"),
    ];
    let s = Server::start_with(dir.path(), &model, &["--device", "auto"], &hidden);
    s.assert_on_the_cpu();
    let line = s.lines(&["skipped vulkan: "]).remove(0);
    let (_, why) = line.split_once("skipped vulkan: ").unwrap();
    assert!(!why.is_empty() && !why.starts_with("vulkan"), "{line}");

    let model = model.to_str().unwrap();
    let args = ["serve", "--model", model, "--device", "vulkan"];
    let run = support::strata_with(dir.path(), &args, &hidden);
    assert_eq!(run.code, 1, "{}", run.stderr);
    assert!(run.stderr.contains(why), "{why}: {}", run.stderr);
    assert!(run.stderr.contains("vulkan: "), "{}", run.stderr);
}

// covers S19-R068, S27-R009: the config's key takes every name of `--device`
#[test]
fn the_config_takes_vulkan_as_the_device() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "f32.gguf", false);
    let model = model.to_str().unwrap();
    let said = |device: &[&str]| {
        let args = [&["serve", "--model", model][..], device].concat();
        let run = support::strata_in(dir.path(), &args);
        assert_eq!(run.code, 1, "{device:?}: {}", run.stderr);
        run.stderr
    };
    // no backend takes a matrix of this file, so both ways end with the refusal of the same backend
    let part = if cfg!(feature = "vulkan") {
        "Q8_0"
    } else {
        "--features vulkan"
    };
    for device in [["--device", "vulkan"], ["--set", "device.kind=vulkan"]] {
        let text = said(&device);
        assert!(text.contains(part), "{device:?}: {part}: {text}");
    }
}

// covers S27-R011: no backend takes a matrix of this file, on any machine and in any build
#[test]
fn serve_auto_falls_back_to_the_cpu_and_says_why() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "f32.gguf", false);
    let s = Server::start(dir.path(), &model, &["--device", "auto"]);
    s.assert_on_the_cpu();
    // the config's key goes the same way
    let s = Server::start(dir.path(), &model, &["--set", "device.kind=auto"]);
    s.assert_on_the_cpu();
}

// covers S27-R011, S27-R015: a launch with an option of another device path works as before, with the CPU engine's own threads
#[test]
fn serve_auto_with_an_option_the_offload_refuses_is_the_cpu_engine() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "q8.gguf", true);
    let cpu = Server::start(dir.path(), &model, &["--device", "cpu"]).threads();
    let cache = "device.expert_cache_mib=64";
    let profile = format!("device.expert_profile={}", model.display());
    for (key, sets) in [
        ("device.expert_profile", &[cache, &profile][..]),
        ("device.kv_resident", &["device.kv_resident=64"]),
        (
            "device.expert_adapt_every",
            &[cache, "device.expert_adapt_every=8"],
        ),
        // the option unset is a store, and the guard has one to give back
        (
            "device.vram_governor",
            &["device.expert_cache_mib=0", "device.vram_governor=true"],
        ),
    ] {
        let mut args = vec!["--device", "auto"];
        args.extend(sets.iter().flat_map(|s| ["--set", *s]));
        let s = Server::start(dir.path(), &model, &args);
        s.assert_on_the_cpu();
        for (name, _) in ORDER.into_iter().filter(|(_, built)| *built) {
            let why = s.lines(&["skipped", &format!("{name}: "), key]);
            assert_eq!(why.len(), 1, "{name}: {key}");
        }
        assert_eq!(s.threads(), cpu, "{key}");
    }
}

// covers S27-R011: with a backend to try, `serve` says which one serves; its threads are those of an offload (S27-R015),
// because they are fixed before the load
#[cfg(any(feature = "hip", feature = "vulkan"))]
#[test]
fn serve_auto_names_what_serves_and_has_the_threads_of_an_offload() {
    use strata_cli::cpuset::{detect, offload_defaults};
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "q8.gguf", true);
    let want = expected(dir.path(), &model);
    let budget = "device.vram_budget_mib=256";
    let args = ["--device", "auto", "--set", budget];
    let s = Server::start(dir.path(), &model, &args);
    assert_eq!(s.health["device"], want, "{}", s.health);
    assert_eq!(s.health["offload"].is_null(), want == "cpu");
    // covers S27-R018: with no option at all there is a store, and 0 is none
    if want != "cpu" {
        assert_eq!(s.health["expert_store"], "on", "{}", s.health);
        let none = [&args[..], &["--set", "device.expert_cache_mib=0"]].concat();
        let s = Server::start(dir.path(), &model, &none);
        assert_eq!(s.health["device"], want, "{}", s.health);
        assert_eq!(s.health["expert_store"], "off", "{}", s.health);
        assert_eq!(s.lines(&["strata::device", "WARN"]), [""; 0]);
    }
    if let Some(n) = offload_defaults(&detect(), None, None).1 {
        assert_eq!(s.threads(), n);
    }
}

// covers S27-R011, S14-R023
#[test]
fn bench_auto_names_the_engine_that_ran() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "q8.gguf", true);
    let want = expected(dir.path(), &model);
    let args = ["--device", "auto", BUDGET[0], BUDGET[1]];
    let v = bench(dir.path(), &model, &args).expect("auto refuses nothing");
    assert_eq!(v["engine"], want, "{v}");
}

/// What a report says of the store: its state, its experts and whether its size was left to the server.
#[cfg(any(feature = "hip", feature = "vulkan"))]
fn store_of(v: &Value) -> (&str, Option<u64>, Option<bool>) {
    let s = &v["expert_store"];
    assert_eq!(s["mib"].is_u64(), s["experts"].is_u64(), "{v}");
    let state = s["state"].as_str().unwrap_or_else(|| panic!("none: {v}"));
    (state, s["experts"].as_u64(), s["automatic"].as_bool())
}

// covers S27-R018, S14-R023: `bench` has the store that `serve` would have, and says how large it was: 24 experts are all of this
// file's
#[cfg(any(feature = "hip", feature = "vulkan"))]
#[test]
fn bench_and_tune_take_the_size_of_the_store_and_report_it() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "q8.gguf", true);
    let want = expected(dir.path(), &model);
    if want == "cpu" {
        return;
    }
    for (option, store) in [
        (&[][..], ("on", Some(24), Some(true))),
        (&["--expert-cache-mib", "64"], ("on", Some(24), Some(false))),
        (&["--expert-cache-mib", "0"], ("off", None, None)),
    ] {
        let args = [&["--device", want, BUDGET[0], BUDGET[1]][..], option].concat();
        let v = bench(dir.path(), &model, &args).unwrap_or_else(|e| panic!("{option:?}: {e}"));
        assert_eq!(store_of(&v), store, "{option:?}: {v}");

        let model = model.to_str().unwrap();
        let fixed = "--threads 2 --prompt-tokens 8 --gen 4 --reps 1 --output json";
        let fixed: Vec<&str> = fixed.split(' ').collect();
        let all = [&["tune", "--model", model][..], &fixed, &args].concat();
        let run = support::strata_in(dir.path(), &all);
        assert_eq!(run.code, 0, "{option:?}: {}", run.stderr);
        let v: Value = serde_json::from_str(&run.stdout).unwrap();
        assert_eq!(store_of(&v["candidates"][0]), store, "{option:?}: {v}");
    }
}

// covers S14-R023: no store without a device, and none to report
#[test]
fn the_size_of_the_store_is_a_device_option_of_bench_and_tune() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "f32.gguf", false);
    let v = bench(dir.path(), &model, &["--device", "cpu"]).unwrap();
    assert_eq!(v.get("expert_store"), Some(&Value::Null), "{v}");
    let model = model.to_str().unwrap();
    for command in ["bench", "tune"] {
        let args = [command, "--model", model, "--device", "cpu"];
        let run = support::strata_in(
            dir.path(),
            &[&args[..], &["--expert-cache-mib", "64"]].concat(),
        );
        assert_eq!(run.code, 2, "{command}: {}", run.stderr);
        let said = run.stderr.contains("--expert-cache-mib") && run.stderr.contains("--device");
        assert!(said, "{command}: {}", run.stderr);
    }
}

// covers S27-R011, S14-R019: the fallback is in the notes, with each backend's reason
#[test]
fn bench_auto_on_the_cpu_says_what_it_tried() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "f32.gguf", false);
    for args in [
        &["--device", "auto"][..],
        &["--device", "auto", "--kv-resident", "64"],
    ] {
        let v = bench(dir.path(), &model, args).expect("auto refuses nothing");
        assert_eq!(v["engine"], "cpu", "{v}");
        let notes = v["notes"].to_string();
        for (name, _) in ORDER {
            assert!(notes.contains(&format!("{name}: ")), "{name}: {notes}");
        }
        let window = notes.contains("window was not applied");
        assert_eq!(window, args.len() > 2, "{notes}");
    }
}

// covers S27-R011, S14-R024
#[cfg(any(feature = "hip", feature = "vulkan"))]
#[test]
fn tune_auto_names_the_engine_that_ran() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "q8.gguf", true);
    let want = expected(dir.path(), &model);
    let args = "--device auto --vram-budget-mib 256 --threads 2 --prompt-tokens 8 --gen 4 --reps 1 --output json";
    let mut all = vec!["tune", "--model", model.to_str().unwrap()];
    all.extend(args.split(' '));
    let run = support::strata_in(dir.path(), &all);
    assert_eq!(run.code, 0, "{}", run.stderr);
    let v: Value = serde_json::from_str(&run.stdout).unwrap();
    assert_eq!(v["candidates"][0]["device"], "auto", "{v}");
    assert_eq!(v["candidates"][0]["engine"], want, "{v}");
}

// covers S27-R011: a HIP runtime that was opened keeps memory of the card until the process ends. So it stays closed when the
// matrices cannot fit: by the budget always, by the kernel's counters under `auto` alone, because HIP can offer more than they
// show (an APU) and a load by name is not to be refused for it. The card is hidden from HIP here, so an open has its own error
#[cfg(feature = "hip")]
#[test]
fn hip_is_opened_only_when_the_matrices_may_fit() {
    const OPENED: &str = "no AMD GPU visible";
    const TOO_BIG: &str = "the dense matrices need";
    let hidden = [("HIP_VISIBLE_DEVICES", "-1")];
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "q8.gguf", true);
    let budget = "device.vram_budget_mib=1";
    // more than any card has
    let reserve = "device.vram_reserve_mib=1048576";
    let counters = strata_testkit::vram::sysfs_free().is_some();
    if !counters {
        eprintln!("SKIP: no amdgpu counters: the reserve is not checked before the open");
    }
    let by_counters = if counters { TOO_BIG } else { OPENED };
    for (sets, by_auto, by_name) in [
        (&["device.vram_reserve_mib=0"][..], OPENED, OPENED),
        (&[budget], TOO_BIG, TOO_BIG),
        (&[reserve], by_counters, OPENED),
    ] {
        let sets: Vec<&str> = sets.iter().flat_map(|s| ["--set", *s]).collect();
        let args = [&["--device", "auto"][..], &sets].concat();
        // Vulkan is hidden too, or it would serve in place of HIP
        let env = [hidden[0], ("VK_DRIVER_FILES", "/nonexistent.json")];
        let s = Server::start_with(dir.path(), &model, &args, &env);
        s.assert_on_the_cpu();
        let why = s.lines(&["skipped hip: "]);
        assert!(why[0].contains(by_auto), "auto, {sets:?}: {why:?}");

        let model = model.to_str().unwrap();
        let args = [&["serve", "--model", model, "--device", "hip"][..], &sets].concat();
        let run = support::strata_with(dir.path(), &args, &hidden);
        assert_eq!(run.code, 1, "{}", run.stderr);
        let said = run.stderr.contains(by_name);
        assert!(said, "by name, {sets:?}: {by_name}: {}", run.stderr);
    }
}

// covers S27-R011: opening HIP costs a process 200 MiB of the card, for as long as it lives. The check before the open counts them,
// so a card that has room for the matrices alone goes to the next backend with nothing spent
#[cfg(feature = "hip")]
#[test]
fn hip_is_not_opened_when_its_runtime_does_not_fit_beside_the_matrices() {
    use strata_testkit::vram::{MIB, sysfs_free};
    const OPENED: &str = "no AMD GPU visible";
    if sysfs_free().is_none() {
        eprintln!("SKIP: no amdgpu counters");
        return;
    }
    let hidden = [
        ("HIP_VISIBLE_DEVICES", "-1"),
        ("VK_DRIVER_FILES", "/nonexistent.json"),
    ];
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "q8.gguf", true);
    let skipped_with = |reserve: u64| {
        let reserve = format!("device.vram_reserve_mib={reserve}");
        let args = ["--device", "auto", "--set", &reserve];
        let s = Server::start_with(dir.path(), &model, &args, &hidden);
        s.lines(&["skipped hip: "]).remove(0)
    };
    let refused = skipped_with(1 << 20);
    let need: u64 = refused
        .split_once("the dense matrices need ")
        .and_then(|(_, s)| s.split_once(" MiB"))
        .map(|(n, _)| n.parse().unwrap())
        .unwrap_or_else(|| panic!("no size: {refused}"));
    // the desktop moves too: a try counts when the card was the same before and after it
    let steady = |beside: u64| {
        for _ in 0..10 {
            let before = sysfs_free().unwrap() / MIB;
            let line = skipped_with(before - need - beside);
            if before.abs_diff(sysfs_free().unwrap() / MIB) <= 30 {
                return Some(line);
            }
        }
        eprintln!("SKIP: the card's free memory does not stand still");
        None
    };
    // half of what the runtime takes is left beside the matrices
    if let Some(line) = steady(100) {
        assert!(!line.contains(OPENED), "opened for nothing: {line}");
        assert!(line.contains("runtime"), "whose memory: {line}");
    }
    if let Some(line) = steady(300) {
        assert!(line.contains(OPENED), "not tried: {line}");
    }
}

// covers S27-R011: a machine whose HIP does not open the card
#[cfg(all(feature = "hip", feature = "vulkan"))]
#[test]
fn vulkan_serves_when_hip_is_not_there() {
    let dir = tempfile::tempdir().unwrap();
    let model = support::tiny_nemochonk(dir.path(), "q8.gguf", true);
    let named = ["--device", "vulkan", BUDGET[0], BUDGET[1]];
    if let Err(e) = bench(dir.path(), &model, &named) {
        require::not_loaded("vulkan", &e);
        return;
    }
    let env = [("HIP_VISIBLE_DEVICES", "-1")];
    let args = ["--device", "auto", "--set", "device.vram_budget_mib=256"];
    let s = Server::start_with(dir.path(), &model, &args, &env);
    assert_eq!(s.health["device"], "vulkan", "{}", s.health);
    assert_eq!(s.health["offload"], "matvec", "{}", s.health);
    let skipped = s.lines(&["INFO", "skipped"]);
    assert_eq!(skipped.len(), 1, "{skipped:?}");
    assert!(skipped[0].contains("hip: "), "{skipped:?}");
    assert_eq!(s.lines(&["strata::device", "WARN"]), [""; 0]);
}
