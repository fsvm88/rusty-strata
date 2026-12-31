//! What a `launch` would do, worked out from its arguments, preset and config: no process, file or socket here.

use std::ffi::OsString;
use std::path::PathBuf;

use serde_json::{Value, json};
use strata_cli::launch::{Access, Decision, Network, parse_context};
use strata_cli::presets::Preset;
use strata_cli::runstate::RunState;

use super::LaunchArgs;
use crate::cmd::common::draft_len;

/// A report in both forms `--output` names: for people, and as JSON.
pub(super) type Report = (String, Value);

/// The presets' directory without `--presets-dir`: `strata/launch-presets` in the user's configuration directory.
pub(super) fn presets_dir(env: &dyn Fn(&str) -> Option<String>) -> PathBuf {
    let set = |name: &str| env(name).filter(|s| !s.is_empty()).map(PathBuf::from);
    set("XDG_CONFIG_HOME")
        .unwrap_or_else(|| {
            env("HOME")
                .map_or_else(|| "/tmp".into(), PathBuf::from)
                .join(".config")
        })
        .join("strata/launch-presets")
}

/// `model.context` among the `--set` overrides, the first one.
fn set_context(sets: &[String]) -> Option<u64> {
    sets.iter().find_map(|item| {
        let (name, raw) = item.split_once('=')?;
        (name.trim() == "model.context")
            .then(|| raw.trim().trim_matches('"').parse().ok())
            .flatten()
    })
}

/// The context: the flag, else the preset, else `--set`, else the config, else 8192. What the server would read itself is
/// part of it, or the default would silently override a config that fits the machine's memory.
pub(super) fn context(
    flag: Option<&str>,
    preset: Option<u64>,
    sets: &[String],
    config: Option<u64>,
) -> Result<u64, String> {
    match flag {
        Some(text) => parse_context(text),
        None => Ok(preset.or(set_context(sets)).or(config).unwrap_or(8192)),
    }
}

/// The port a launch means: the flag, else the preset's, else `None` (the caller applies the default 8080, or asks for
/// every running server on `--stop` and the newest one on `--show-key`).
pub(super) fn wanted_port(flag: Option<u16>, preset: Option<u16>) -> Option<u16> {
    flag.or(preset)
}

/// The API key the user chose: the flag, else the environment, else the config; blank ones do not count. With `new_key` the
/// config's is not used either: a fresh one is generated.
pub(super) fn chosen_key(
    flag: Option<String>,
    env: Option<String>,
    config: Option<String>,
    new_key: bool,
) -> Option<String> {
    [flag, env, config.filter(|_| !new_key)]
        .into_iter()
        .flatten()
        .find(|k| !k.trim().is_empty())
}

/// A server about to be started: every choice made.
pub(super) struct Start<'a> {
    pub args: &'a LaunchArgs,
    pub model: PathBuf,
    pub config: Option<PathBuf>,
    /// The draft layer's file (`--mtp` other than `off`).
    pub mtp: Option<PathBuf>,
    pub context: u64,
    pub access: Access,
    pub port: u16,
    pub net: Network,
}

impl Start<'_> {
    /// Every setting this launch forwards: S14-R003 refuses a "same" server when a key, KV format, thread count, device,
    /// draft source or config entry differs. Hashed into the state file, so a change here makes every server started by an
    /// older build look different.
    ///
    /// A generated key is random on every invocation, so its presence counts and not its value, or a second
    /// `launch --access lan` would conflict with the server it just started; a chosen one (`key_chosen`) is a setting.
    pub(super) fn identity(&self, key_chosen: bool, config_hash: Option<String>) -> Vec<String> {
        let a = self.args;
        let mut sets = a.sets.clone();
        sets.sort();
        let key = match &self.net.api_key {
            None => "none".to_owned(),
            key if key_chosen => format!("explicit:{key:?}"),
            Some(_) => "generated".to_owned(),
        };
        let config = self.config.as_ref().map(|p| p.display().to_string());
        vec![
            format!("model={}", self.model.display()),
            format!("context={}", self.context),
            format!("access={}", self.access.name()),
            format!("host={}", self.net.host),
            format!("api_key={key}"),
            format!("kv={:?}", a.kv),
            format!("kv_resident={:?}", a.kv_resident),
            format!("prefill={:?}", a.prefill),
            format!("lookup_draft={:?}", a.lookup_draft),
            format!("threads={:?}", a.threads),
            format!("cpu_set={:?}", a.cpu_set),
            format!("mtp={}", a.mtp),
            format!("mtp_path={:?}", self.mtp),
            format!("mtp_draft_vocab={:?}", a.mtp_draft_vocab),
            format!("spec_min_p={:?}", a.spec_min_p),
            format!("gumbel={}", a.gumbel),
            format!("device={:?}", a.device),
            format!("sets={sets:?}"),
            format!("config={config:?}"),
            format!("config_hash={config_hash:?}"),
        ]
    }

    /// The arguments of the server process. The API key is not among them: other users can read a command line.
    pub(super) fn serve_args(&self) -> Vec<OsString> {
        let a = self.args;
        let mut out: Vec<OsString> = vec!["serve".into()];
        let mut opt = |flag: &str, value: Option<OsString>| {
            if let Some(v) = value {
                out.extend([flag.into(), v]);
            }
        };
        let path = |p: &Option<PathBuf>| p.clone().map(OsString::from);
        let text = |s: &Option<String>| s.clone().map(OsString::from);
        let count = |n: Option<usize>| n.map(|n| n.to_string().into());
        opt("--model", Some(self.model.clone().into()));
        opt("--host", Some(self.net.host.clone().into()));
        opt("--port", Some(self.port.to_string().into()));
        opt("--context", Some(self.context.to_string().into()));
        opt("--kv", text(&a.kv));
        opt("--kv-resident", count(a.kv_resident));
        opt("--prefill", text(&a.prefill));
        opt("--lookup-draft", count(a.lookup_draft));
        opt("--threads", count(a.threads));
        opt("--cpu-set", text(&a.cpu_set));
        opt("--mtp", path(&self.mtp));
        opt("--mtp-draft-vocab", path(&a.mtp_draft_vocab));
        opt("--spec-min-p", a.spec_min_p.map(|p| p.to_string().into()));
        opt("--device", text(&a.device));
        for s in &a.sets {
            opt("--set", Some(s.into()));
        }
        opt("--config", path(&self.config));
        if a.gumbel {
            out.push("--gumbel".into());
        }
        out
    }

    /// The `--plan` report.
    pub(super) fn report(&self, decision: &Decision) -> Report {
        let a = self.args;
        let action = match decision {
            Decision::Start => "start".to_owned(),
            Decision::AlreadyRunning => "keep the running server".to_owned(),
            Decision::RestartFirst => "stop the running server, then start".to_owned(),
            Decision::Conflict(m) => format!("refuse: {m}"),
        };
        let device = a.device.as_deref().unwrap_or("cpu");
        let (engine, engine_line) = if device == "cpu" {
            ("cpu", "engine cpu (all layers on the CPU)".to_owned())
        } else {
            (
                "chosen at start",
                format!("engine chosen at start (device {device}; the server logs the choice)"),
            )
        };
        let source = if self.mtp.is_some() { "mtp" } else { "lookup" };
        let draft = draft_len(a.lookup_draft, self.mtp.is_some());
        let kv = a.kv.as_deref().unwrap_or("f32");
        let prefill = a.prefill.as_deref().unwrap_or("auto");
        let threads = a.threads.map_or_else(|| "auto".into(), |n| n.to_string());
        let (access, host, port) = (self.access.name(), &self.net.host, self.port);
        let keyed = self.net.api_key.is_some();
        let human = [
            format!("model {}", self.model.display()),
            format!("context {}", self.context),
            format!("kv {kv}"),
            format!("prefill {prefill}"),
            format!("threads {threads}"),
            format!("draft {source} up to {draft} tokens"),
            format!("mtp {}", a.mtp),
            format!("gumbel {}", if a.gumbel { "on" } else { "off" }),
            format!("device {device}"),
            "parallel 1".into(),
            engine_line,
            format!("access {access} ({host}:{port})"),
            format!("api key {}", if keyed { "yes" } else { "no" }),
            format!("would: {action}"),
            "nothing is downloaded".into(),
        ];
        let js = json!({
            "ok": true, "model": self.model, "context": self.context, "kv": kv, "prefill": prefill,
            "threads": a.threads, "lookup_draft": draft, "draft_source": source,
            "spec_min_p": a.spec_min_p.unwrap_or(0.0), "mtp": a.mtp, "gumbel": a.gumbel, "device": device,
            "parallel": 1, "engine": engine, "access": access, "host": host, "port": port, "api_key": keyed,
            "action": action, "download_bytes": 0,
        });
        (human.join("\n"), js)
    }

    /// The address to open: a server on every interface is reached on this computer by the loopback one.
    pub(super) fn url(&self) -> String {
        let host = match self.net.host.as_str() {
            "0.0.0.0" => "127.0.0.1",
            host => host,
        };
        format!("http://{host}:{}", self.port)
    }
}

/// The `--list-presets` report.
pub(super) fn presets_report(all: &[Preset]) -> Report {
    let or = |v: Option<String>, none: &str| v.unwrap_or_else(|| none.to_owned());
    let line = |p: &Preset| {
        format!(
            "{}  {}  context {}  port {}",
            p.name,
            or(p.model.as_ref().map(|m| m.display().to_string()), "?"),
            or(p.context.map(|c| c.to_string()), "-"),
            or(p.port.map(|c| c.to_string()), "-")
        )
    };
    let human = if all.is_empty() {
        "No presets saved. Use --save-preset NAME with a launch.".to_owned()
    } else {
        all.iter().map(line).collect::<Vec<_>>().join("\n")
    };
    let js: Vec<Value> = all
        .iter()
        .map(|p| json!({"name": p.name, "model": p.model, "config": p.config, "context": p.context, "access": p.access, "port": p.port, "last_used": p.last_used}))
        .collect();
    (human, json!({"ok": true, "presets": js}))
}

/// The `--status` report at the time `now`.
pub(super) fn status_report(running: &[RunState], now: u64) -> Report {
    let line = |r: &RunState| {
        format!(
            "{} on {}:{} ({} access, {} context, up {} s)",
            r.model,
            r.host,
            r.port,
            r.access,
            r.context,
            now.saturating_sub(r.started_at)
        )
    };
    let human = if running.is_empty() {
        "No server is running.".to_owned()
    } else {
        running.iter().map(line).collect::<Vec<_>>().join("\n")
    };
    let servers: Vec<Value> = running.iter().map(|r| r.status_json(now)).collect();
    let js = json!({"ok": true, "running": !running.is_empty(), "servers": servers});
    (human, js)
}

/// The `--stop` report.
pub(super) fn stopped_report(ports: &[u16]) -> Report {
    let human = if ports.is_empty() {
        "Nothing was running.".to_owned()
    } else {
        let ports: Vec<String> = ports.iter().map(ToString::to_string).collect();
        format!("Stopped the server on port {}.", ports.join(", "))
    };
    (human, json!({"ok": true, "stopped": ports}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::common::DEFAULT_MTP_DRAFT;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        launch: LaunchArgs,
    }

    fn args(flags: &[&str]) -> LaunchArgs {
        Cli::parse_from([&["launch"], flags].concat()).launch
    }

    fn start<'a>(args: &'a LaunchArgs, key: Option<&str>) -> Start<'a> {
        Start {
            args,
            model: "/m/a.gguf".into(),
            config: args.config.clone(),
            mtp: (args.mtp != "off").then(|| PathBuf::from(&args.mtp)),
            context: 4096,
            access: Access::Local,
            port: 8080,
            net: Network {
                host: "127.0.0.1".into(),
                api_key: key.map(str::to_owned),
            },
        }
    }

    #[test]
    fn the_context_comes_from_the_nearest_source() {
        assert_eq!(wanted_port(Some(18555), Some(8090)), Some(18555));
        assert_eq!(wanted_port(None, Some(8090)), Some(8090));
        assert_eq!(wanted_port(None, None), None);
        let sets = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        let set = sets(&[
            "server.port=1",
            " model.context = \"300\"",
            "model.context=400",
        ]);
        assert_eq!(context(Some("32k"), Some(100), &set, Some(500)), Ok(32_768));
        assert_eq!(context(None, Some(100), &set, Some(500)), Ok(100));
        assert_eq!(context(None, None, &set, Some(500)), Ok(300));
        assert_eq!(
            context(None, None, &sets(&["model.context=x", "bare"]), Some(500)),
            Ok(500)
        );
        assert_eq!(context(None, None, &[], None), Ok(8192));
        assert!(context(Some("many"), Some(100), &set, None).is_err());
    }

    #[test]
    fn a_blank_key_is_no_key_and_a_new_one_replaces_the_configs() {
        let s = |v: &str| Some(v.to_owned());
        assert_eq!(chosen_key(s("flag"), s("env"), s("cfg"), false), s("flag"));
        assert_eq!(chosen_key(s("  "), s("env"), s("cfg"), false), s("env"));
        assert_eq!(chosen_key(None, s(""), s("cfg"), false), s("cfg"));
        assert_eq!(chosen_key(None, None, s("cfg"), true), None);
        assert_eq!(chosen_key(None, s("env"), s("cfg"), true), s("env"));
    }

    #[test]
    fn the_presets_live_in_the_configuration_directory() {
        let dir = |vars: &[(&str, &str)]| {
            let get = |n: &str| {
                vars.iter()
                    .find(|(k, _)| *k == n)
                    .map(|(_, v)| (*v).to_owned())
            };
            presets_dir(&get).display().to_string()
        };
        let home = ("HOME", "/home/u");
        assert_eq!(
            dir(&[home, ("XDG_CONFIG_HOME", "/x")]),
            "/x/strata/launch-presets"
        );
        assert_eq!(
            dir(&[home, ("XDG_CONFIG_HOME", "")]),
            "/home/u/.config/strata/launch-presets"
        );
        assert_eq!(dir(&[]), "/tmp/.config/strata/launch-presets");
    }

    #[test]
    fn the_server_gets_what_was_asked_and_never_the_key() {
        let a = args(&[]);
        let got = start(&a, Some("secret")).serve_args();
        let base = [
            "serve",
            "--model",
            "/m/a.gguf",
            "--host",
            "127.0.0.1",
            "--port",
            "8080",
            "--context",
            "4096",
        ];
        assert_eq!(got, base);
        let a = args(&[
            "--kv",
            "int8",
            "--kv-resident",
            "64",
            "--prefill",
            "32",
            "--lookup-draft",
            "2",
            "--threads",
            "8",
            "--cpu-set",
            "ccd",
            "--mtp",
            "/m/d.gguf",
            "--mtp-draft-vocab",
            "/m/v.bin",
            "--spec-min-p",
            "0.5",
            "--gumbel",
            "--device",
            "vulkan",
            "--set",
            "a.b=1",
            "--set",
            "c.d=2",
            "--config",
            "/c.toml",
        ]);
        let got = start(&a, Some("secret")).serve_args();
        let rest = [
            "--kv",
            "int8",
            "--kv-resident",
            "64",
            "--prefill",
            "32",
            "--lookup-draft",
            "2",
            "--threads",
            "8",
            "--cpu-set",
            "ccd",
            "--mtp",
            "/m/d.gguf",
            "--mtp-draft-vocab",
            "/m/v.bin",
            "--spec-min-p",
            "0.5",
            "--device",
            "vulkan",
            "--set",
            "a.b=1",
            "--set",
            "c.d=2",
            "--config",
            "/c.toml",
            "--gumbel",
        ];
        assert_eq!(got, [&base[..], &rest].concat());
    }

    /// The strings are hashed into state files that a later build reads: they must not change by accident.
    #[test]
    fn the_identity_of_a_server_is_written_as_before() {
        let a = args(&[
            "--kv",
            "f16",
            "--threads",
            "8",
            "--set",
            "b=2",
            "--set",
            "a=1",
            "--config",
            "/c.toml",
        ]);
        let got = start(&a, None).identity(false, Some("beef".into()));
        assert_eq!(
            got,
            [
                "model=/m/a.gguf",
                "context=4096",
                "access=local",
                "host=127.0.0.1",
                "api_key=none",
                r#"kv=Some("f16")"#,
                "kv_resident=None",
                "prefill=None",
                "lookup_draft=None",
                "threads=Some(8)",
                "cpu_set=None",
                "mtp=off",
                "mtp_path=None",
                "mtp_draft_vocab=None",
                "spec_min_p=None",
                "gumbel=false",
                "device=None",
                r#"sets=["a=1", "b=2"]"#,
                r#"config=Some("/c.toml")"#,
                r#"config_hash=Some("beef")"#,
            ]
        );
    }

    #[test]
    fn a_chosen_key_is_part_of_the_identity_and_a_generated_one_is_not() {
        let a = args(&[]);
        let of = |key, chosen| start(&a, Some(key)).identity(chosen, None);
        assert_eq!(of("k1", false), of("k2", false));
        assert_ne!(of("k1", true), of("k2", true));
        assert_ne!(of("k1", true), of("k1", false));
        assert_eq!(of("k1", true)[4], r#"api_key=explicit:Some("k1")"#);
    }

    #[test]
    fn the_plan_names_the_draft_source_and_the_action() {
        let a = args(&["--device", "vulkan", "--mtp", "/m/d.gguf"]);
        let (human, js) = start(&a, None).report(&Decision::Conflict("busy".into()));
        assert!(
            human.contains(&format!("draft mtp up to {DEFAULT_MTP_DRAFT} tokens\n")),
            "{human}"
        );
        assert!(
            human.contains("would: refuse: busy\n") && human.contains("api key no\n"),
            "{human}"
        );
        assert_eq!(
            (&js["engine"], &js["draft_source"]),
            (&json!("chosen at start"), &json!("mtp"))
        );
        let a = args(&["--lookup-draft", "4"]);
        let (human, js) = start(&a, Some("k")).report(&Decision::Start);
        assert!(
            human.contains("draft lookup up to 4 tokens\n") && human.contains("would: start\n")
        );
        assert_eq!(
            (&js["engine"], &js["api_key"]),
            (&json!("cpu"), &json!(true))
        );
    }

    #[test]
    fn the_reports_say_when_there_is_nothing() {
        assert!(presets_report(&[]).0.starts_with("No presets saved."));
        assert_eq!(
            status_report(&[], 5),
            (
                "No server is running.".into(),
                json!({"ok": true, "running": false, "servers": []})
            )
        );
        assert_eq!(stopped_report(&[]).0, "Nothing was running.");
        assert_eq!(
            stopped_report(&[1, 2]).0,
            "Stopped the server on port 1, 2."
        );
        let p = Preset {
            name: "p".into(),
            model: None,
            config: None,
            context: Some(5),
            access: None,
            port: None,
            last_used: None,
        };
        assert_eq!(presets_report(&[p]).0, "p  ?  context 5  port -");
    }

    #[test]
    fn a_server_on_every_interface_is_opened_by_the_loopback_address() {
        let a = args(&[]);
        let mut s = start(&a, None);
        s.net.host = "0.0.0.0".into();
        assert_eq!(s.url(), "http://127.0.0.1:8080");
    }
}
