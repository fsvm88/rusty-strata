use std::path::PathBuf;

use crate::CliError;

use super::common::DEFAULT_MTP_DRAFT;

#[derive(clap::Args)]
pub(crate) struct LaunchArgs {
    /// GGUF model (first shard of a split model).
    #[arg(long)]
    model: Option<PathBuf>,
    /// TOML config file passed to the server.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Port (default 8080).
    #[arg(long)]
    port: Option<u16>,
    /// Context length: tokens (8192) or Ki tokens (32k, 64k, 128k, 256k). Default 8192.
    #[arg(long)]
    context: Option<String>,
    /// Requests served at once. This build runs one at a time, so only 1 is accepted.
    #[arg(long, default_value_t = 1)]
    parallel: u32,
    /// MTP draft layer file (qwen4exp models), or `off`. The layer then drafts instead of prompt lookup. A
    /// head-carrying qwen4exp model is found automatically when this is `off`.
    #[arg(long, default_value = "off")]
    mtp: String,
    /// `local` (default: this computer) or `lan` (the network; generates an API key).
    #[arg(long)]
    access: Option<String>,
    /// Start from a saved preset (command-line options override it for this start).
    #[arg(long)]
    preset: Option<String>,
    /// Save the choices of this launch as a preset.
    #[arg(long)]
    save_preset: Option<String>,
    /// List saved presets.
    #[arg(long)]
    list_presets: bool,
    /// Delete a saved preset.
    #[arg(long)]
    delete_preset: Option<String>,
    /// Directory of presets (default ~/.config/strata/launch-presets).
    #[arg(long)]
    presets_dir: Option<PathBuf>,
    /// Use this API key.
    #[arg(long)]
    api_key: Option<String>,
    /// Generate a new API key.
    #[arg(long)]
    new_key: bool,
    /// Serve `lan` without an API key.
    #[arg(long)]
    no_api_key: bool,
    /// Print what would happen; change nothing.
    #[arg(long)]
    plan: bool,
    /// Show the running server(s).
    #[arg(long)]
    status: bool,
    /// Stop the running server (on --port or the --preset's port if given, else all).
    #[arg(long)]
    stop: bool,
    /// Print the running server's API key.
    #[arg(long)]
    show_key: bool,
    /// Stop a running server first.
    #[arg(long)]
    restart: bool,
    /// Never ask (accepted; launch never asks).
    #[arg(long)]
    yes: bool,
    /// No screens (accepted; launch has none).
    #[arg(long)]
    no_tui: bool,
    /// KV cache precision for the server: f32 (default), f16 or int8.
    #[arg(long)]
    kv: Option<String>,
    /// KV residency window in cells (S07-R005), forwarded to `serve`.
    #[arg(long, value_name = "N")]
    kv_resident: Option<usize>,
    /// Prompt tokens per prefill pass: a number, or `auto` (64).
    #[arg(long)]
    prefill: Option<String>,
    /// Longest prompt-lookup draft verified per step (0 = off).
    #[arg(long)]
    lookup_draft: Option<usize>,
    /// The MTP draft head's token subset (S16-R007), forwarded to `serve`.
    #[arg(long, value_name = "PATH")]
    mtp_draft_vocab: Option<PathBuf>,
    /// The MTP chain's probability floor (S06 Part B), forwarded to `serve`.
    #[arg(long, value_name = "P")]
    spec_min_p: Option<f64>,
    /// CPU worker threads, 1 to 256 (default: one per logical CPU; spec S13-R010).
    /// `nemochonk` runs a side pool beside them, half as many and at most 6 (none at 1 thread; spec S27-R024).
    #[arg(long)]
    threads: Option<usize>,
    /// Pin the worker threads to one L3 cache domain: `ccd`, `ccd-smt` or `none`, forwarded to `serve`.
    #[arg(long, value_name = "SET")]
    cpu_set: Option<String>,
    /// Draw sampled tokens by Gumbel-max (spec S05-R010). Greedy is unchanged.
    #[arg(long)]
    gumbel: bool,
    /// Where the model runs: cpu (default), gpu or auto (spec S19-R068; passed to `serve`).
    #[arg(long, value_name = "cpu|gpu|hip|vulkan|auto")]
    device: Option<String>,
    /// Override a config setting for this server, e.g. `--set server.slot_save_path=/tmp/slots` (repeatable).
    #[arg(long = "set", value_name = "KEY=VALUE")]
    sets: Vec<String>,
    /// `human` or `json`.
    #[arg(long, default_value = "human")]
    output: String,
    /// Directory for run state (default: the user runtime dir).
    #[arg(long)]
    state_dir: Option<PathBuf>,
}

#[allow(unsafe_code)] // pre_exec(setsid) for the detached server; see the SAFETY comment inside
pub(crate) fn launch(a: &LaunchArgs) -> Result<(), CliError> {
    use strata_cli::launch::{
        Access, Decision, Wanted, decide, default_state_dir, file_hash, health_ok, mask_key,
        resolve_network, settings_hash,
    };
    use strata_cli::runstate::{Lock, RunState, is_alive, read_all, stop};
    if let Some(p) = &a.prefill {
        strata_server::cpu::parse_prefill(p).map_err(CliError::Usage)?;
    }
    if let Some(d) = &a.device {
        strata_server::device::DeviceKind::parse(d)
            .map_err(|e| CliError::Usage(format!("--device: {e}")))?;
    }
    let json_out = crate::cmd::common::wants_json(&a.output)?;
    let dir = a
        .state_dir
        .clone()
        .unwrap_or_else(|| default_state_dir(&|k| std::env::var(k).ok()));
    let say = |human: String, js: serde_json::Value| {
        if json_out {
            println!("{js}");
        } else {
            println!("{human}");
        }
    };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let presets_dir = a.presets_dir.clone().unwrap_or_else(|| {
        let base = std::env::var("XDG_CONFIG_HOME")
            .ok()
            .filter(|s| !s.is_empty())
            .map_or_else(
                || {
                    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()))
                        .join(".config")
                },
                PathBuf::from,
            );
        base.join("strata/launch-presets")
    });
    if a.list_presets {
        let all = strata_cli::presets::list(&presets_dir);
        let human = if all.is_empty() {
            "No presets saved. Use --save-preset NAME with a launch.".to_owned()
        } else {
            all.iter()
                .map(|p| {
                    format!(
                        "{}  {}  context {}  port {}",
                        p.name,
                        p.model
                            .as_ref()
                            .map_or("?".into(), |m| m.display().to_string()),
                        p.context.map_or("-".into(), |c| c.to_string()),
                        p.port.map_or("-".into(), |c| c.to_string())
                    )
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        let js: Vec<_> = all
            .iter()
            .map(|p| serde_json::json!({"name": p.name, "model": p.model, "config": p.config, "context": p.context, "access": p.access, "port": p.port, "last_used": p.last_used}))
            .collect();
        say(human, serde_json::json!({"ok": true, "presets": js}));
        return Ok(());
    }
    if let Some(name) = &a.delete_preset {
        let gone = strata_cli::presets::delete(&presets_dir, name)
            .map_err(|e| CliError::Engine(e.to_string()))?;
        say(
            if gone {
                format!("Deleted preset {name}.")
            } else {
                format!("No preset named {name}.")
            },
            serde_json::json!({"ok": true, "deleted": gone}),
        );
        return Ok(());
    }
    let preset = a
        .preset
        .as_deref()
        .map(|n| strata_cli::presets::load(&presets_dir, n))
        .transpose()
        .map_err(|e| CliError::Usage(e.to_string()))?;
    let pv = preset.as_ref();
    let port = a.port.or_else(|| pv.and_then(|p| p.port)).unwrap_or(8080);
    if port == 0 {
        return Err(CliError::Usage(
            "--port 0: give a port from 1 to 65535".into(),
        ));
    }
    if a.parallel != 1 {
        return Err(CliError::Usage(format!(
            "--parallel {}: this build serves one request at a time (S12-R017); use --parallel 1",
            a.parallel
        )));
    }
    let mtp_path: Option<PathBuf> = match a.mtp.as_str() {
        "off" => None,
        other => {
            let path = PathBuf::from(other);
            if !path.is_file() {
                return Err(CliError::Usage(format!(
                    "--mtp {other}: no such file (give the path of the MTP draft file, or off)"
                )));
            }
            Some(path)
        }
    };
    let draft_len = a.lookup_draft.unwrap_or(if mtp_path.is_some() {
        DEFAULT_MTP_DRAFT
    } else {
        0
    });
    if a.threads == Some(0) {
        return Err(CliError::Usage(
            "--threads 0: give at least 1 worker thread (or leave it out for one per CPU)".into(),
        ));
    }
    let threads_text = a
        .threads
        .map_or_else(|| "auto".to_owned(), |n| n.to_string());
    let access_name = a
        .access
        .clone()
        .or_else(|| pv.and_then(|p| p.access.clone()))
        .unwrap_or_else(|| "local".into());
    let model_arg = a.model.clone().or_else(|| pv.and_then(|p| p.model.clone()));
    let config_arg = a
        .config
        .clone()
        .or_else(|| pv.and_then(|p| p.config.clone()));
    // The config file and `--set` overrides reach `serve` too, so their `model.context` must be part of the context
    // this command plans with (otherwise the default would silently override a config that fits the machine's RAM).
    let config_file = match &config_arg {
        Some(path) => Some(strata_config::ConfigFile::open(path).map_err(CliError::Config)?),
        None => None,
    };
    let config_context = config_file.as_ref().and_then(|f| f.config().model.context);
    // `serve` resolves the key from the config (`server.api_key` / `server.api_key_env`); `launch` must record the
    // same key in the run state, or `--show-key` and the MCP stop guard would not see the server it started.
    let config_key = match &config_file {
        Some(f) => f
            .config()
            .server
            .resolve_api_key(|n| std::env::var(n).ok())
            .map_err(CliError::Config)?,
        None => None,
    };
    let set_context = a.sets.iter().find_map(|item| {
        let (name, raw) = item.split_once('=')?;
        (name.trim() == "model.context")
            .then(|| raw.trim().trim_matches('"').parse::<u64>().ok())
            .flatten()
    });
    let context = match &a.context {
        Some(c) => strata_cli::launch::parse_context(c).map_err(CliError::Usage)?,
        None => pv
            .and_then(|p| p.context)
            .or(set_context)
            .or(config_context)
            .unwrap_or(8192),
    };
    let running = read_all(&dir, &is_alive);
    if a.status {
        if running.is_empty() {
            say(
                "No server is running.".into(),
                serde_json::json!({"ok": true, "running": false, "servers": []}),
            );
        } else {
            let list: Vec<_> = running.iter().map(|r| r.status_json(now)).collect();
            let human = running
                .iter()
                .map(|r| {
                    format!(
                        "{} on {}:{} ({} access, {} context, up {} s)",
                        r.model,
                        r.host,
                        r.port,
                        r.access,
                        r.context,
                        now.saturating_sub(r.started_at)
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");
            say(
                human,
                serde_json::json!({"ok": true, "running": true, "servers": list}),
            );
        }
        return Ok(());
    }
    if a.show_key {
        // an explicitly requested port must be the server asked about; falling back to another server would print
        // a different server's secret (and the caller would not know)
        let wanted = a.port.or_else(|| pv.and_then(|p| p.port));
        let r = match wanted {
            Some(p) => running.iter().find(|r| r.port == p),
            None => running.first(),
        };
        return match r.and_then(|r| r.api_key.as_deref()) {
            Some(k) => {
                say(k.to_owned(), serde_json::json!({"ok": true, "key": k}));
                Ok(())
            }
            None => Err(CliError::Engine(match wanted {
                Some(p) => format!("no running server on port {p} with an API key"),
                None => "no running server with an API key".into(),
            })),
        };
    }
    if a.stop {
        // S14-R004: `--preset` selects the launch to stop too, not only the flags that would start one
        let want_port = a.port.or_else(|| pv.and_then(|p| p.port));
        let stopped = stop(&dir, want_port, std::time::Duration::from_secs(20))?;
        say(
            if stopped.is_empty() {
                "Nothing was running.".into()
            } else {
                format!(
                    "Stopped the server on port {}.",
                    stopped
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            },
            serde_json::json!({"ok": true, "stopped": stopped}),
        );
        return Ok(());
    }
    let access = match access_name.as_str() {
        "local" => Access::Local,
        "lan" => Access::Lan,
        other => {
            return Err(CliError::Usage(format!(
                "--access must be local or lan, not {other:?}"
            )));
        }
    };
    let model = model_arg.ok_or_else(|| {
        CliError::Usage("no model: pass --model PATH (see `strata models list`)".into())
    })?;
    if !model.is_file() {
        return Err(CliError::Usage(format!(
            "{} is not a file; `strata models list` shows what is installed",
            model.display()
        )));
    }
    // CLI flag > environment > config; `--new-key` forces a fresh key over a config one (as it always did over the
    // generated default), and `--no-api-key` still wins inside `resolve_network`
    let config_key = if a.new_key { None } else { config_key };
    let explicit_key = a
        .api_key
        .clone()
        .filter(|k| !k.trim().is_empty())
        .or_else(|| {
            std::env::var("STRATA_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty())
        })
        .or(config_key.filter(|k| !k.trim().is_empty()));
    let key_explicit = explicit_key.is_some() && !a.no_api_key;
    let net = resolve_network(access, explicit_key, a.no_api_key, a.new_key)
        .map_err(|e| CliError::Engine(format!("cannot generate an API key: {e}")))?;
    // Every other setting this launch forwards, hashed: S14-R003 refuses a "same" server when a key, KV format,
    // thread count, device, draft source or config entry differs (the old comparison saw only model/context/access
    // and silently reported "Already running" for a change that never took effect).
    let mut sets = a.sets.clone();
    sets.sort();
    // a generated key (`lan`, `--new-key` with nothing given) is random on every invocation: compare its presence, not
    // its value, or a second `launch --access lan` would conflict with the server it just started. An explicit key is
    // a setting the user chose, so its value is part of the identity.
    let key_part = if net.api_key.is_none() {
        "none".to_owned()
    } else if key_explicit {
        format!("explicit:{:?}", net.api_key)
    } else {
        "generated".to_owned()
    };
    let settings = settings_hash(&[
        format!("model={}", model.display()),
        format!("context={context}"),
        format!("access={}", access.name()),
        format!("host={}", net.host),
        format!("api_key={key_part}"),
        format!("kv={:?}", a.kv),
        format!("kv_resident={:?}", a.kv_resident),
        format!("prefill={:?}", a.prefill),
        format!("lookup_draft={:?}", a.lookup_draft),
        format!("threads={:?}", a.threads),
        format!("cpu_set={:?}", a.cpu_set),
        format!("mtp={}", a.mtp),
        format!("mtp_path={:?}", mtp_path),
        format!("mtp_draft_vocab={:?}", a.mtp_draft_vocab),
        format!("spec_min_p={:?}", a.spec_min_p),
        format!("gumbel={}", a.gumbel),
        format!("device={:?}", a.device),
        format!("sets={sets:?}"),
        format!(
            "config={:?}",
            config_arg.as_ref().map(|p| p.display().to_string())
        ),
        format!(
            "config_hash={:?}",
            config_arg.as_ref().and_then(|p| file_hash(p))
        ),
    ]);
    let want = Wanted {
        port,
        model: model.clone(),
        context,
        access,
        settings: Some(settings.clone()),
    };
    let existing = running.iter().find(|r| r.port == port);
    let decision = decide(existing, &want, a.restart);
    if a.plan {
        let device_text = a.device.as_deref().unwrap_or("cpu").to_owned();
        let engine_line = if device_text == "cpu" {
            "engine cpu (all layers on the CPU)".to_owned()
        } else {
            format!("engine chosen at start (device {device_text}; the server logs the choice)")
        };
        let what = match &decision {
            Decision::Start => "start".to_owned(),
            Decision::AlreadyRunning => "keep the running server".to_owned(),
            Decision::RestartFirst => "stop the running server, then start".to_owned(),
            Decision::Conflict(m) => format!("refuse: {m}"),
        };
        say(
            format!(
                "model {}\ncontext {}\nkv {}\nprefill {}\nthreads {threads_text}\ndraft {} up to {draft_len} tokens\nmtp {}\ngumbel {}\ndevice {device_text}\nparallel 1\n{engine_line}\naccess {} ({}:{})\napi key {}\nwould: {what}\nnothing is downloaded",
                model.display(),
                context,
                a.kv.as_deref().unwrap_or("f32"),
                a.prefill.as_deref().unwrap_or("auto"),
                if mtp_path.is_some() { "mtp" } else { "lookup" },
                a.mtp,
                if a.gumbel { "on" } else { "off" },
                access.name(),
                net.host,
                port,
                if net.api_key.is_some() { "yes" } else { "no" }
            ),
            serde_json::json!({"ok": true, "model": model, "context": context, "kv": a.kv.as_deref().unwrap_or("f32"), "prefill": a.prefill.as_deref().unwrap_or("auto"), "threads": a.threads, "lookup_draft": draft_len, "draft_source": if mtp_path.is_some() { "mtp" } else { "lookup" }, "spec_min_p": a.spec_min_p.unwrap_or(0.0), "mtp": a.mtp, "gumbel": a.gumbel, "device": device_text, "parallel": 1, "engine": if device_text == "cpu" { "cpu" } else { "chosen at start" }, "access": access.name(), "host": net.host, "port": port, "api_key": net.api_key.is_some(), "action": what, "download_bytes": 0}),
        );
        return Ok(());
    }
    let Some(_lock) = Lock::try_acquire(&dir)? else {
        return Err(CliError::Engine(
            "another launch is in progress; try again in a moment".into(),
        ));
    };
    match decision {
        Decision::Conflict(m) => return Err(CliError::Engine(m)),
        Decision::AlreadyRunning => {
            let Some(r) = existing else {
                return Err(CliError::Engine("no running server to keep".into()));
            };
            say(
                format!("Already running: http://{}:{}", r.host, r.port),
                serde_json::json!({"ok": true, "already_running": true, "status": r.status_json(now)}),
            );
            return Ok(());
        }
        Decision::RestartFirst => {
            stop(&dir, Some(port), std::time::Duration::from_secs(20))?;
        }
        Decision::Start => {}
    }
    std::fs::create_dir_all(&dir)?;
    let log = std::fs::File::create(dir.join(format!("launch-{}.log", port)))?;
    let mut cmd = std::process::Command::new(std::env::current_exe()?);
    cmd.arg("serve")
        .arg("--model")
        .arg(&model)
        .arg("--host")
        .arg(&net.host)
        .arg("--port")
        .arg(port.to_string())
        .arg("--context")
        .arg(context.to_string());
    if let Some(kv) = &a.kv {
        cmd.arg("--kv").arg(kv);
    }
    if let Some(n) = a.kv_resident {
        cmd.arg("--kv-resident").arg(n.to_string());
    }
    if let Some(p) = &a.prefill {
        cmd.arg("--prefill").arg(p);
    }
    if let Some(n) = a.lookup_draft {
        cmd.arg("--lookup-draft").arg(n.to_string());
    }
    if let Some(n) = a.threads {
        cmd.arg("--threads").arg(n.to_string());
    }
    if let Some(s) = &a.cpu_set {
        cmd.arg("--cpu-set").arg(s);
    }
    if let Some(p) = &mtp_path {
        cmd.arg("--mtp").arg(p);
    }
    if let Some(p) = &a.mtp_draft_vocab {
        cmd.arg("--mtp-draft-vocab").arg(p);
    }
    if let Some(p) = a.spec_min_p {
        cmd.arg("--spec-min-p").arg(p.to_string());
    }
    if a.gumbel {
        cmd.arg("--gumbel");
    }
    if let Some(d) = &a.device {
        cmd.arg("--device").arg(d);
    }
    for s in &a.sets {
        cmd.arg("--set").arg(s);
    }
    if let Some(c) = &config_arg {
        cmd.arg("--config").arg(c);
    }
    match &net.api_key {
        Some(k) => cmd.env("STRATA_API_KEY", k),
        None => cmd.env_remove("STRATA_API_KEY"),
    };
    cmd.stdin(std::process::Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    // SAFETY: setsid() in the forked child before exec is async-signal-safe; it detaches the server from this terminal.
    unsafe {
        std::os::unix::process::CommandExt::pre_exec(&mut cmd, || {
            libc::setsid();
            Ok(())
        });
    }
    // Nothing may answer on this port before our server does: the readiness probe below cannot tell one 200 from
    // another, and a foreign process would make launch report success for a server it never started (spec S14-R002).
    if health_ok(&net.host, port) {
        return Err(CliError::Engine(format!(
            "something already answers on {}:{port}; stop it first or pick another port",
            net.host
        )));
    }
    let mut child = cmd.spawn()?;
    // Record the child as soon as it exists, not after it is healthy: a launcher killed while a large model loads
    // (minutes) used to leave a server no `--status`/`--stop`/`--show-key` could find, and the same happened when the
    // state write failed (the child kept running). The state stays for the whole wait; a failed start removes it.
    let state = RunState {
        pid: child.id(),
        port,
        host: net.host.clone(),
        access: access.name().into(),
        model: model.display().to_string(),
        context,
        api_key: net.api_key.clone(),
        started_at: now,
        settings: Some(settings),
    };
    if let Err(e) = state.write(&dir) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(e.into());
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(900);
    loop {
        // the child's own state first: if it already failed, the health probe below could be answering for someone else
        if let Some(st) = child.try_wait()? {
            let _ = RunState::remove(&dir, port);
            // the last lines only: a long launch log must not be read whole (and `read_tail` is the one tail reader)
            let log = dir.join(format!("launch-{}.log", port));
            let tail = strata_cli::mcp_server::read_tail(&log, 3, 64 << 10).unwrap_or_default();
            let last = tail.last().map_or("", String::as_str).to_owned();
            return Err(CliError::Engine(format!(
                "the server stopped at start ({st}): {last}"
            )));
        }
        // The health probe alone cannot tell our child from a squatter that bound the port while the model loads.
        // Require the listening socket on this port to be one of the child's descriptors before reporting success.
        if strata_cli::launch::child_listens_on(child.id(), port) && health_ok(&net.host, port) {
            break;
        }
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            let _ = child.wait();
            let _ = RunState::remove(&dir, port);
            return Err(CliError::Engine(
                "the server did not answer within 15 minutes; see the launch log".into(),
            ));
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    // remember the choices: --save-preset stores them, --preset stamps its last use
    let remember = |p: strata_cli::presets::Preset| {
        if let Err(e) = strata_cli::presets::save(&presets_dir, &p) {
            eprintln!("warning: preset not saved: {e}");
        }
    };
    if let Some(name) = &a.save_preset {
        remember(strata_cli::presets::Preset {
            name: name.clone(),
            model: Some(model.clone()),
            config: config_arg.clone(),
            context: Some(context),
            access: Some(access.name().into()),
            port: Some(port),
            last_used: Some(now),
        });
    } else if let Some(p) = preset {
        remember(strata_cli::presets::Preset {
            last_used: Some(now),
            ..p
        });
    }
    let url = format!(
        "http://{}:{}",
        if net.host == "0.0.0.0" {
            "127.0.0.1"
        } else {
            &net.host
        },
        port
    );
    let key_line = net.api_key.as_deref().map_or(String::new(), |k| {
        format!(
            "\nAPI key {} (strata launch --show-key prints it)",
            mask_key(k)
        )
    });
    say(
        format!("Running: {url}{key_line}"),
        serde_json::json!({"ok": true, "url": url, "pid": child.id(), "key": net.api_key.is_some()}),
    );
    Ok(())
}
