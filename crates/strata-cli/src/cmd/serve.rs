use std::path::PathBuf;

use strata_config::{Config, ConfigError};
use strata_engine::mtp::MtpTuning;
use strata_engine::speculate::DraftAccept;
use strata_server::device::DeviceKind;
use strata_server::prompt_cache::Schedule;

use crate::CliError;

use super::common::{DEFAULT_MTP_DRAFT, DEFAULT_VRAM_RESERVE_MIB};
use super::rope::RopeFlags;

#[allow(clippy::too_many_arguments)] // one parameter per command-line flag
pub(crate) fn serve(
    config: Option<&std::path::Path>,
    mcp_config: Option<&std::path::Path>,
    model: Option<PathBuf>,
    host: Option<String>,
    port: Option<u16>,
    context: Option<usize>,
    name: Option<String>,
    api_key: Option<String>,
    kv: Option<&str>,
    kv_resident: Option<usize>,
    prefill: Option<&str>,
    lookup_draft: Option<usize>,
    mtp: Option<PathBuf>,
    mtp_draft_vocab: Option<PathBuf>,
    spec_min_p: Option<f64>,
    threads: Option<usize>,
    cpu_set: Option<&str>,
    rope: &RopeFlags,
    gumbel: bool,
    device: Option<&str>,
    sets: &[String],
) -> Result<(), CliError> {
    // S13-R012: say which set upstream switches this build does not read, instead of ignoring them silently
    for line in strata_config::env::unimplemented_notice(std::env::vars()) {
        eprintln!("{line}");
    }

    let mut file = config.map(strata_config::ConfigFile::open).transpose()?;
    for w in file.iter().flat_map(strata_config::ConfigFile::warnings) {
        eprintln!("warning: {w}");
    }
    let env = |name: &str| std::env::var(name).ok();
    let overridden;
    let cfg = if sets.is_empty() {
        file.as_ref().map(strata_config::ConfigFile::config)
    } else {
        let base = match config {
            Some(p) => std::fs::read_to_string(p)?,
            None => String::new(),
        };
        let (c, warnings) = strata_config::with_overrides(&base, sets)?;
        for w in warnings {
            eprintln!("warning: {w}");
        }
        overridden = c;
        file = None; // an edit through the settings page would otherwise save the overrides
        Some(&overridden)
    };
    // the process log (spec S23): from the config's [log], STRATA_LOG over its level; held until `serve` returns
    let _log = strata_server::logging::init(&strata_server::logging::LogConfig::from_config(
        &cfg.cloned().unwrap_or_default(),
    ));
    // the rope scaling: the flags over the config over the model file over the defaults (spec S20). Validated
    // here so a bad knob dies at startup rather than inside the first rotation.
    let rope_args = rope.args(cfg)?;
    // what a missing file or section means
    let defaults = Config::default();
    let settings = cfg.unwrap_or(&defaults);
    // MCP servers are validated here, before the engine loads (spec S12g-R003, S13-R003); the hub itself starts inside
    // the runtime below (spec S12g-R005).
    let mcp_settings = strata_server::mcp::McpSettings::from_config(settings, mcp_config)
        .map_err(CliError::Config)?;
    // command line > config file > default
    let path = model
        .or_else(|| cfg.and_then(|c| c.model.path.as_deref().map(PathBuf::from)))
        .ok_or_else(|| {
            CliError::Usage("no model: pass --model or set model.path in the config".into())
        })?;
    let host = host
        .or_else(|| cfg.and_then(|c| c.server.host.clone()))
        .unwrap_or_else(|| "127.0.0.1".to_owned());
    let host = host.as_str();
    let port = port
        .or_else(|| cfg.and_then(|c| c.server.port))
        .unwrap_or(8080);
    let context = context
        .or_else(|| cfg.and_then(|c| c.model.context).map(|n| n as usize))
        .unwrap_or(8192);
    check_context(context)?;
    let name = name.or_else(|| cfg.and_then(|c| c.model.name.clone()));
    let api_key = match (api_key, cfg) {
        (Some(k), _) if k.trim().is_empty() => {
            return Err(CliError::Usage("--api-key must not be empty".into()));
        }
        (Some(k), _) => Some(k),
        (None, Some(c)) => c.server.resolve_api_key(env)?,
        (None, None) => None,
    };
    let path = path.as_path();
    let name = name.unwrap_or_else(|| {
        path.file_stem()
            .map_or_else(|| "model".to_owned(), |s| s.to_string_lossy().into_owned())
    });
    tracing::info!(target: "strata::load", path = %path.display(), "loading model");
    let lazy = cfg.is_some_and(|c| c.lifecycle.lazy_load);
    let hook = cfg
        .map(|c| c.lifecycle.before_load.clone())
        .unwrap_or_default();
    let kv = kv
        .or_else(|| cfg.and_then(|c| c.model.kv.as_deref()))
        .map(strata_engine::attention::KvFormat::parse)
        .transpose()
        .map_err(CliError::Usage)?
        .unwrap_or_default();
    let prefill = prefill
        .map(str::to_owned)
        .or_else(|| cfg.and_then(|c| c.model.prefill.as_ref().map(|p| p.spelling())))
        .map(|s| strata_server::cpu::parse_prefill(&s))
        .transpose()
        .map_err(CliError::Usage)?
        .unwrap_or(strata_server::cpu::DEFAULT_PREFILL_CHUNK);
    let (prompt_cache, prompt_cache_entries, prompt_cache_bytes) = prompt_cache(settings, &env)?;
    // command line > environment > config file > off (spec S05-R010)
    let gumbel = gumbel || switch("STRATA_SPEC_GUMBEL", &env)?.unwrap_or(settings.sampling.gumbel);
    let mtp = mtp.or_else(|| cfg.and_then(|c| c.model.mtp.clone()).map(PathBuf::from));
    let mtp_draft_vocab = mtp_draft_vocab.or_else(|| {
        cfg.and_then(|c| c.mtp.draft_vocab.clone())
            .map(PathBuf::from)
    });
    if let Some(p) = &mtp_draft_vocab
        && !p.exists()
    {
        return Err(CliError::Usage(format!(
            "--mtp-draft-vocab {}: no such file (the draft vocab asset, e.g. data/draft_vocab.bin)",
            p.display()
        )));
    }
    // the draft length: the flag, else the config, else 3 with an MTP file and 0 (off) without one
    let draft_len = lookup_draft
        .or_else(|| cfg.and_then(|c| c.model.lookup_draft).map(|n| n as usize))
        .unwrap_or(if mtp.is_some() { DEFAULT_MTP_DRAFT } else { 0 });
    let accept = draft_accept(settings, &env)?;
    // S06 Part B: the adaptive MTP draft length, config only (`speculation.adaptive`), off by default
    let spec_adaptive = cfg.and_then(|c| c.speculation.adaptive).unwrap_or(false);
    let mtp_tuning = mtp_tuning(spec_min_p, settings, &env)?;
    // the engine: `--device` > config `device.kind` > cpu (spec S19-R068); the choice and its reason (S19-R069)
    let kind = device_kind(device, settings)?;
    let vram_reserve_mib = cfg
        .and_then(|c| c.device.vram_reserve_mib)
        .unwrap_or(DEFAULT_VRAM_RESERVE_MIB);
    let vram_budget_mib = cfg.and_then(|c| c.device.vram_budget_mib);
    let expert_cache_mib = cfg.and_then(|c| c.device.expert_cache_mib);
    let kv_resident = kv_resident.or_else(|| cfg.and_then(|c| c.device.kv_resident));
    let expert_adapt_every = cfg.and_then(|c| c.device.expert_adapt_every);
    let expert_adapt_max_swaps = cfg.and_then(|c| c.device.expert_adapt_max_swaps);
    let expert_profile_save = cfg.and_then(|c| c.device.expert_profile_save.as_deref());
    let expert_profile_save_every = cfg.and_then(|c| c.device.expert_profile_save_every);
    let expert_profile = cfg.and_then(|c| c.device.expert_profile.as_deref());
    let expert_segment_mib = cfg.and_then(|c| c.device.expert_segment_mib);
    let request = strata_server::device::DeviceRequest {
        kind,
        path,
        name: &name,
        context,
        vram_reserve_mib,
        vram_budget_mib,
        lookup_draft: draft_len,
        mtp_path: mtp.as_deref(),
        kv,
        rope_scaling: rope_args.any(),
        rope_args,
        gumbel,
        expert_cache_mib,
        kv_resident,
        expert_adapt_every,
        expert_adapt_max_swaps,
        expert_profile_save: expert_profile_save.map(std::path::Path::new),
        expert_profile_save_every,
        expert_profile: expert_profile.map(std::path::Path::new),
        expert_segment_mib,
        vram_governor: cfg.and_then(|c| c.device.vram_governor),
        mtp_draft_vocab: mtp_draft_vocab.as_deref(),
        spec_adaptive,
        mtp_tuning,
        before_load: &hook,
        lazy,
    };
    let refused = |r: strata_server::device::Refusal| {
        CliError::Engine(format!("--device {}: {r}", kind.name()))
    };
    // a matvec offload runs under the CPU engine, with all its settings (S27-R009, S27-R011)
    let offload = strata_server::offload_device::for_request(&request).map_err(refused)?;
    let auto = strata_server::offload_device::for_auto(&request);
    // the worker threads: the flag, else the config, else one per logical CPU (spec S13-R010). Set before any parallel
    // work, because rayon fixes its global pool at first use.
    let threads = threads.or_else(|| cfg.and_then(|c| c.model.threads).map(|n| n as usize));
    let cpu_set = cpu_set
        .map(str::to_owned)
        .or_else(|| cfg.and_then(|c| c.model.cpu_set.clone()));
    // with a matvec offload the default leaves cores for the thread driving the device (S27-R015)
    let offloaded = offload.is_some() || auto.as_ref().is_some_and(|a| !a.backends.is_empty());
    let (cpu_set, threads) = if offloaded {
        strata_cli::cpuset::offload_defaults(
            &strata_cli::cpuset::detect(),
            cpu_set.as_deref(),
            threads,
        )
    } else {
        (cpu_set, threads)
    };
    let threads =
        strata_cli::cpuset::apply(cpu_set.as_deref(), threads).map_err(CliError::Usage)?;
    if let Some(n) = threads {
        strata_engine::threads::init_global_pool(n).map_err(CliError::Usage)?;
    }
    let choice = if offload.is_some() || auto.is_some() {
        strata_server::device::Choice::Cpu {
            reason: None,
            skipped: Vec::new(),
        }
    } else {
        strata_server::device::choose(&request, strata_server::device::Probe::Real)
            .map_err(refused)?
    };
    let engine: std::sync::Arc<dyn strata_server::engine::Engine> = match choice {
        strata_server::device::Choice::Device {
            engine,
            summary,
            skipped,
        } => {
            for s in &skipped {
                tracing::info!(target: "strata::device", "device auto: skipped {s}");
            }
            tracing::info!(target: "strata::device", device = kind.name(), "{summary}");
            engine
        }
        strata_server::device::Choice::Cpu { reason, skipped } => {
            for s in &skipped {
                tracing::info!(target: "strata::device", "device auto: skipped {s}");
            }
            if let Some(r) = reason {
                tracing::info!(target: "strata::device", "device auto: using the CPU engine: {r}");
            }
            let mut engine = strata_server::cpu::CpuEngine::open_lazy(path, &name, context)?
                .with_before_load(hook)
                .with_kv(kv)
                .with_prefill(prefill)
                .with_prompt_cache(prompt_cache_entries, prompt_cache_bytes, prompt_cache)
                .with_speculation(draft_len)
                .with_rope_scaling(rope_args)
                .with_gumbel(gumbel)
                .with_adaptive_draft(spec_adaptive)
                .with_accept(accept);
            if let Some(p) = &mtp {
                engine = engine
                    .with_mtp(p)
                    .map_err(|e| CliError::Engine(e.to_string()))?;
            }
            if let Some(p) = &mtp_draft_vocab {
                engine = engine
                    .with_mtp_draft_vocab(p)
                    .map_err(|e| CliError::Engine(e.to_string()))?;
            }
            engine = engine.with_mtp_tuning(mtp_tuning);
            if let Some(o) = offload {
                engine = engine.with_offload(o);
            }
            if let Some(a) = auto {
                engine = engine.with_auto_offload(a);
            }
            if !lazy {
                strata_server::engine::Engine::load(&engine)
                    .map_err(|e| CliError::Engine(e.to_string()))?;
            }
            std::sync::Arc::new(engine)
        }
    };
    if api_key.is_none() && host != "127.0.0.1" && host != "localhost" {
        tracing::warn!(
            target: "strata::http",
            "serving on {host} without an API key: anyone who can reach the port can use the model"
        );
    }
    let open_browser = cfg.is_some_and(|c| c.server.open_browser);
    let mut server_cfg = strata_server::ServerConfig {
        api_key,
        bind_host: host.to_owned(),
        engine_silence: Some(std::time::Duration::from_secs(300)),
        ..strata_server::ServerConfig::default()
    };
    if let Some(c) = cfg {
        let s = &c.sampling;
        server_cfg.sampling = strata_server::SamplingDefaults {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            min_p: s.min_p,
            presence_penalty: s.presence_penalty,
            frequency_penalty: s.frequency_penalty,
            seed: s.seed,
        };
    }
    // below the configuration: what the model file recommends (S13-R009)
    match strata_gguf::GgufSet::open(path) {
        Ok(set) => {
            let (file, refused) = strata_server::SamplingDefaults::of_model(|key| set.get(key));
            for line in refused {
                tracing::warn!(target: "strata::load", "the model file's {line}; left out");
            }
            if file != strata_server::SamplingDefaults::default() {
                tracing::info!(target: "strata::load", temperature = ?file.temperature, top_p = ?file.top_p,
                    top_k = ?file.top_k, min_p = ?file.min_p,
                    "the model file's sampling values, used where neither the request nor the configuration has one");
            }
            server_cfg.sampling = std::mem::take(&mut server_cfg.sampling).or(file);
        }
        Err(e) => {
            tracing::warn!(target: "strata::load", "the model file's sampling values were not read: {e}");
        }
    }
    if let Some(c) = cfg {
        server_cfg.aliases.clone_from(&c.model.aliases);
        server_cfg.fit_max_tokens = c.reasoning.fit_max_tokens;
        server_cfg.allowed_hosts =
            strata_server::security::allowed_hosts_of(&c.server.allowed_hosts, "")
                .map_err(CliError::Usage)?;
        server_cfg.slot_save_path =
            c.server
                .slot_save_path
                .as_deref()
                .map(PathBuf::from)
                .map(|p| {
                    // relative paths are taken from the config file's directory's working dir: make them absolute once
                    if p.is_absolute() {
                        p
                    } else {
                        std::env::current_dir().map_or(p.clone(), |d| d.join(&p))
                    }
                });
        if let Some(p) = &server_cfg.slot_save_path {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(p)?;
        }
        server_cfg.cors_origins.clone_from(&c.server.cors_origins);
        server_cfg
            .trusted_origins
            .clone_from(&c.server.trusted_origins);
        if let Some(secs) = c.lifecycle.engine_silence_s {
            server_cfg.engine_silence = (secs > 0.0).then(|| duration_secs(secs));
        }
        server_cfg.tool_call_recovery = c.server.tool_call_recovery;
        server_cfg.codex_thread_titles = c.server.codex_thread_titles;
        server_cfg.api_monitor = c.server.api_monitor;
        server_cfg.request_log = strata_server::request_log::RequestLogConfig::from_config(c);
        server_cfg.idle_unload = c
            .lifecycle
            .idle_unload_s
            .filter(|s| *s > 0.0)
            .map(duration_secs);
    }
    server_cfg.hardware_root = Some(PathBuf::from("/"));
    server_cfg.config_file = file.map(|f| std::sync::Arc::new(std::sync::Mutex::new(f)));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        // the hub starts every configured server in the background; startup does not wait (spec S12g-R005)
        let hub = (!mcp_settings.servers.is_empty())
            .then(|| std::sync::Arc::new(strata_server::mcp::Hub::start(mcp_settings)));
        if let Some(hub) = &hub {
            server_cfg.mcp = Some(std::sync::Arc::clone(hub));
        }
        let app = strata_server::router(engine, server_cfg);
        let listener = tokio::net::TcpListener::bind((host, port)).await?;
        let addr = listener.local_addr()?;
        tracing::info!(target: "strata::http", model = %name, "serving on http://{addr}");
        if open_browser {
            open_in_browser(&format!("http://{addr}/"));
        }
        let served = axum_serve(listener, app).await;
        if let Some(hub) = hub {
            hub.close().await; // best-effort, spec S12g-R005
        }
        served
    })?;
    Ok(())
}

/// The process environment, or a test's.
type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// An on/off environment variable, when it is set.
fn switch(name: &str, env: Env) -> Result<Option<bool>, ConfigError> {
    strata_config::env::get(name, env)?
        .map(|v| strata_config::env::parse_switch(name, &v))
        .transpose()
}

/// A zero (or absurd) context binds a server that refuses every request; the flag is the one source the config's own
/// `>= 1` validation does not cover.
fn check_context(context: usize) -> Result<(), CliError> {
    match context {
        0 => Err(CliError::Usage(
            "--context 0: give at least 1 token (for example 8192 or 8k)".into(),
        )),
        n if n > 1 << 30 => Err(CliError::Usage(
            "--context: at most 1 Gi tokens (1073741824)".into(),
        )),
        _ => Ok(()),
    }
}

/// The prompt cache's checkpoints (spec S10-R005/R011), its snapshot count and its bytes, the upstream engine's options:
/// from the config, with the upstream switch `STRATA_CACHE_MESSAGE_BOUNDARY` over the message boundary (S13-R007).
fn prompt_cache(cfg: &Config, env: Env) -> Result<(Schedule, usize, usize), ConfigError> {
    use strata_server::cpu::{DEFAULT_PROMPT_CACHE, DEFAULT_PROMPT_CACHE_MIB};
    let m = &cfg.model;
    let count = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
    let default = Schedule::default();
    let boundary = switch("STRATA_CACHE_MESSAGE_BOUNDARY", env)?;
    let schedule = Schedule {
        every: m.prompt_cache_every.map_or(default.every, count),
        root: m.prompt_cache_root.map_or(default.root, count),
        tail: m.prompt_cache_tail.unwrap_or(default.tail),
        message_boundary: boundary
            .or(m.cache_message_boundary)
            .unwrap_or(default.message_boundary),
        ..default
    };
    Ok((
        schedule,
        m.prompt_cache.map_or(DEFAULT_PROMPT_CACHE, count),
        mib_to_bytes(m.prompt_cache_mib.map_or(DEFAULT_PROMPT_CACHE_MIB, count)),
    ))
}

/// The acceptance rule of sampled drafts (spec S06-R020/R021, S13-R011): the upstream environment switches take
/// precedence (`STRATA_SPEC_PROB` over `STRATA_SPEC_COUPLED`), then config `speculation.accept`, exact by default.
fn draft_accept(cfg: &Config, env: Env) -> Result<DraftAccept, ConfigError> {
    if switch("STRATA_SPEC_PROB", env)? == Some(true) {
        return Ok(DraftAccept::Prob);
    }
    if switch("STRATA_SPEC_COUPLED", env)? == Some(true) {
        return Ok(DraftAccept::Coupled);
    }
    Ok(match cfg.speculation.accept.as_deref() {
        Some("probabilistic") => DraftAccept::Prob,
        Some("coupled") => DraftAccept::Coupled,
        _ => DraftAccept::Exact,
    })
}

/// S06 Part B's tuning switches, ported from upstream: `--spec-min-p` (the draft-chain probability floor) over config
/// `speculation.min_p`, and the `STRATA_SPEC_MIN_TEMP` / `STRATA_SPEC_PROB_GATE` / `STRATA_SPEC_PROB_DT` variables. All
/// draft-only.
fn mtp_tuning(min_p: Option<f64>, cfg: &Config, env: Env) -> Result<MtpTuning, CliError> {
    use strata_config::env::{get, parse_f32};
    let min_p = min_p.or(cfg.speculation.min_p).unwrap_or(0.0);
    if !(0.0..=1.0).contains(&min_p) {
        return Err(CliError::Usage(format!(
            "--spec-min-p {min_p}: give a probability in 0..=1 (0 turns the gate off)"
        )));
    }
    let number = |name: &str| get(name, env)?.map(|v| parse_f32(name, &v)).transpose();
    let min_temp = number("STRATA_SPEC_MIN_TEMP")?.unwrap_or(0.0);
    let draft_temp_scale = number("STRATA_SPEC_PROB_DT")?.unwrap_or(1.0);
    Ok(MtpTuning {
        min_p: min_p as f32,
        min_temp: min_temp.max(0.0),
        prob_gate_top: get("STRATA_SPEC_PROB_GATE", env)?.is_some_and(|v| v.trim() == "top"),
        draft_temp_scale: if draft_temp_scale > 0.0 {
            draft_temp_scale
        } else {
            1.0
        },
    })
}

/// Where the model runs: `--device`, else config `device.kind`, else the CPU (spec S19-R068).
fn device_kind(flag: Option<&str>, cfg: &Config) -> Result<DeviceKind, CliError> {
    match (flag, cfg.device.kind.as_deref()) {
        (Some(text), _) => {
            DeviceKind::parse(text).map_err(|e| CliError::Usage(format!("--device: {e}")))
        }
        (None, Some(text)) => DeviceKind::parse(text).map_err(CliError::Usage),
        (None, None) => Ok(DeviceKind::Cpu),
    }
}

/// MiB to bytes without wrapping: an absurd config value saturates instead of silently turning into a tiny budget.
fn mib_to_bytes(mib: usize) -> usize {
    mib.saturating_mul(1 << 20)
}

/// Seconds to a duration without `Duration::from_secs_f64`'s panic: a value past its range means "effectively forever".
fn duration_secs(secs: f64) -> std::time::Duration {
    std::time::Duration::try_from_secs_f64(secs).unwrap_or(std::time::Duration::MAX)
}

/// Opens `url` with the desktop's opener (`xdg-open`, `open`, or `cmd /c start`); a missing opener is a note on stderr,
/// never an error (spec S21 O3, config `server.open_browser`).
fn open_in_browser(url: &str) {
    let mut cmd = if cfg!(target_os = "macos") {
        std::process::Command::new("open")
    } else if cfg!(target_os = "windows") {
        let mut c = std::process::Command::new("cmd");
        c.args(["/c", "start", ""]);
        c
    } else {
        std::process::Command::new("xdg-open")
    };
    cmd.arg(url)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    if let Err(e) = cmd.spawn() {
        tracing::warn!(target: "strata::http", "open_browser: could not start the opener ({e}); open {url} yourself");
    }
}

async fn axum_serve(
    listener: tokio::net::TcpListener,
    app: strata_server::Router,
) -> std::io::Result<()> {
    strata_server::serve(listener, app).await
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A config file's text, and the variables of a process.
    fn config(text: &str) -> Config {
        strata_config::with_overrides(text, &[]).unwrap().0
    }

    fn vars<'a>(set: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        |name| {
            let hit = set.iter().find(|(k, _)| *k == name);
            hit.map(|(_, v)| (*v).to_owned())
        }
    }

    #[test]
    fn the_context_has_a_floor_and_a_ceiling() {
        assert!(check_context(1).is_ok() && check_context(1 << 30).is_ok());
        assert!(check_context(0).is_err() && check_context((1 << 30) + 1).is_err());
    }

    #[test]
    fn the_acceptance_rule_comes_from_the_environment_then_the_config() {
        let coupled = config("[speculation]\naccept = \"coupled\"\n");
        let rule = |cfg: &Config, set: &[(&str, &str)]| draft_accept(cfg, &vars(set)).unwrap();
        assert_eq!(rule(&Config::default(), &[]), DraftAccept::Exact);
        assert_eq!(rule(&coupled, &[]), DraftAccept::Coupled);
        let prob = ("STRATA_SPEC_PROB", "1");
        assert_eq!(rule(&coupled, &[prob]), DraftAccept::Prob);
        // both set: the probabilistic rule; a 0 leaves the choice to the config
        assert_eq!(
            rule(&Config::default(), &[("STRATA_SPEC_COUPLED", "1"), prob]),
            DraftAccept::Prob
        );
        assert_eq!(
            rule(&coupled, &[("STRATA_SPEC_PROB", "0")]),
            DraftAccept::Coupled
        );
        assert!(draft_accept(&coupled, &vars(&[("STRATA_SPEC_PROB", "yes")])).is_err());
    }

    #[test]
    fn the_prompt_cache_keeps_the_defaults_the_config_does_not_set() {
        let read = |cfg: &Config, set: &[(&str, &str)]| prompt_cache(cfg, &vars(set)).unwrap();
        let (plain, entries, bytes) = read(&Config::default(), &[]);
        assert_eq!(plain, Schedule::default());
        assert_eq!(entries, strata_server::cpu::DEFAULT_PROMPT_CACHE);
        assert_eq!(bytes, strata_server::cpu::DEFAULT_PROMPT_CACHE_MIB << 20);
        let cfg = config(
            "[model]\nprompt_cache = 5\nprompt_cache_mib = 2\nprompt_cache_root = 0\ncache_message_boundary = true\n",
        );
        let (set, entries, bytes) = read(&cfg, &[]);
        assert_eq!((entries, bytes), (5, 2 << 20));
        assert_eq!(
            (set.root, set.every, set.message_boundary),
            (0, plain.every, true)
        );
        let off = [("STRATA_CACHE_MESSAGE_BOUNDARY", "0")];
        assert!(!read(&cfg, &off).0.message_boundary);
    }

    #[test]
    fn the_draft_tuning_is_off_by_default_and_bounded() {
        let none = Config::default();
        assert_eq!(
            mtp_tuning(None, &none, &vars(&[])).unwrap(),
            MtpTuning::default()
        );
        let cfg = config("[speculation]\nmin_p = 0.25\n");
        assert_eq!(mtp_tuning(None, &cfg, &vars(&[])).unwrap().min_p, 0.25);
        assert_eq!(mtp_tuning(Some(0.5), &cfg, &vars(&[])).unwrap().min_p, 0.5);
        for p in [-0.1, 1.1, f64::NAN] {
            assert!(mtp_tuning(Some(p), &none, &vars(&[])).is_err(), "{p}");
        }
        let set = [
            ("STRATA_SPEC_MIN_TEMP", "-1"),
            ("STRATA_SPEC_PROB_DT", "0"),
            ("STRATA_SPEC_PROB_GATE", " top "),
        ];
        let t = mtp_tuning(None, &none, &vars(&set)).unwrap();
        assert_eq!(
            (t.min_temp, t.draft_temp_scale, t.prob_gate_top),
            (0.0, 1.0, true)
        );
    }

    #[test]
    fn the_device_flag_goes_over_the_config() {
        let cfg = config("[device]\nkind = \"hip\"\n");
        assert_eq!(
            device_kind(None, &Config::default()).unwrap(),
            DeviceKind::Cpu
        );
        assert_eq!(device_kind(None, &cfg).unwrap(), DeviceKind::Hip);
        assert_eq!(device_kind(Some("cpu"), &cfg).unwrap(), DeviceKind::Cpu);
        let e = device_kind(Some("tpu"), &cfg).unwrap_err().to_string();
        assert!(e.contains("--device: "), "{e}");
    }

    #[test]
    fn mib_to_bytes_saturates_instead_of_wrapping() {
        assert_eq!(mib_to_bytes(0), 0);
        assert_eq!(mib_to_bytes(1024), 1 << 30);
        assert_eq!(mib_to_bytes(usize::MAX), usize::MAX);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(mib_to_bytes(1usize << 44), usize::MAX);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            (1usize << 44).wrapping_shl(20),
            0,
            "the old shift wrapped for an exabyte-scale config value"
        );
    }

    #[test]
    fn duration_secs_never_panics_on_an_out_of_range_config_value() {
        assert_eq!(duration_secs(0.5), std::time::Duration::from_millis(500));
        assert_eq!(duration_secs(f64::MAX), std::time::Duration::MAX);
        assert_eq!(duration_secs(f64::INFINITY), std::time::Duration::MAX);
        assert_eq!(duration_secs(f64::NAN), std::time::Duration::MAX);
    }
}
