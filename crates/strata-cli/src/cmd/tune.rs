use std::path::PathBuf;

use crate::CliError;

use super::common::wants_json;

#[derive(clap::Args)]
pub(crate) struct TuneArgs {
    /// GGUF model (first shard of a split model).
    #[arg(long)]
    model: PathBuf,
    /// Thread counts to try, comma-separated (default: one cache domain with one thread per core, the same domain with all its threads, all physical cores, all CPUs; the first two only on a machine with several L3 domains).
    #[arg(long)]
    threads: Option<String>,
    /// Prefill settings to try, comma-separated: `auto` and/or token counts (default: auto).
    #[arg(long)]
    prefill: Option<String>,
    /// Prompt length for each candidate (default 256).
    #[arg(long, default_value_t = strata_cli::tune::DEFAULT_PROMPT_TOKENS)]
    prompt_tokens: usize,
    /// Tokens generated per repetition (default 64).
    #[arg(long = "gen", default_value_t = strata_cli::tune::DEFAULT_GEN_TOKENS)]
    gen_tokens: usize,
    /// Repetitions per candidate (default 2).
    #[arg(long, default_value_t = strata_cli::tune::DEFAULT_REPS)]
    reps: usize,
    /// Engines to try, comma-separated: cpu (default), gpu, hip, vulkan, auto. A device the build lacks is a usage error.
    #[arg(long)]
    device: Option<String>,
    /// KV residency windows to try, comma-separated: off (the full cache, default) or a number of cells. A window is
    /// only tried with a device other than cpu.
    #[arg(long, value_name = "off|N,...")]
    kv_resident: Option<String>,
    /// Device VRAM budget in MiB passed to every device candidate's bench (as `strata bench --vram-budget-mib`). Without
    /// it a device candidate plans up to the free VRAM minus a 1,024 MiB reserve.
    #[arg(long, value_name = "MIB")]
    vram_budget_mib: Option<u64>,
    /// Expert cache in MiB passed to every device candidate's bench (as `strata bench --expert-cache-mib`).
    #[arg(long, value_name = "MIB")]
    expert_cache_mib: Option<u64>,
    /// Write the recommendation into --config (threads, prefill, device.kind, device.kv_resident). A timestamped backup
    /// of the config is kept first. Without it nothing is written.
    #[arg(long)]
    write: bool,
    /// The config file --write edits (it must exist and validate before the measuring starts).
    #[arg(long, value_name = "PATH")]
    config: Option<PathBuf>,
    /// `human` (default) or `json`.
    #[arg(long, default_value = "human")]
    output: String,
}

/// `strata tune` (spec S14-R024): one child `strata bench` per candidate; nothing is written.
pub(crate) fn tune_cmd(a: &TuneArgs) -> Result<(), CliError> {
    use std::process::{Command, Stdio};
    use strata_cli::tune::{self, Candidate};
    let json = wants_json(&a.output)?;
    let threads = match &a.threads {
        Some(t) => tune::parse_threads(t)
            .map_err(CliError::Usage)?
            .into_iter()
            .map(|n| (n, None))
            .collect(),
        None => strata_cli::cpuset::default_layouts(
            &strata_cli::cpuset::detect(),
            std::thread::available_parallelism().map_or(1, |n| n.get()),
            tune::physical_cores(),
        ),
    };
    let prefill = tune::parse_prefill_list(a.prefill.as_deref().unwrap_or("auto"))
        .map_err(CliError::Usage)?;
    let devices = tune::parse_devices(
        a.device.as_deref().unwrap_or("cpu"),
        cfg!(feature = "gpu"),
        cfg!(feature = "hip"),
        cfg!(feature = "vulkan"),
    )
    .map_err(CliError::Usage)?;
    let kv = tune::parse_kv_resident_list(a.kv_resident.as_deref().unwrap_or("off"))
        .map_err(CliError::Usage)?;
    if a.write && a.config.is_none() {
        return Err(CliError::Usage(
            "--write needs --config PATH: the config file to edit".into(),
        ));
    }
    strata_cli::bench::Plan {
        prompt_tokens: a.prompt_tokens,
        gen_tokens: a.gen_tokens,
        reps: a.reps,
    }
    .validate()
    .map_err(CliError::Usage)?;
    if !a.model.is_file() {
        return Err(CliError::Usage(format!(
            "--model {}: no such file",
            a.model.display()
        )));
    }
    if let Some(config) = a.config.as_deref().filter(|_| a.write) {
        // refuse a bad config before any measuring (S14-R024)
        tune::check_config(config).map_err(CliError::Usage)?;
    }
    let model = a.model.display().to_string();
    let exe = std::env::current_exe()?;
    let sizes = [
        ("--vram-budget-mib", a.vram_budget_mib),
        ("--expert-cache-mib", a.expert_cache_mib),
    ];
    if let Some((option, _)) = sizes.iter().find(|(_, mib)| mib.is_some())
        && devices.iter().all(|d| d == "cpu")
    {
        return Err(CliError::Usage(format!(
            "{option} needs a device other than cpu: pass --device gpu, hip, vulkan or auto with it"
        )));
    }
    let cands = tune::candidates(&threads, &prefill, &devices, &kv);
    if cands.is_empty() {
        return Err(CliError::Usage(
            "--kv-resident needs a device other than cpu: pass --device gpu, hip, vulkan or auto with it"
                .into(),
        ));
    }
    let mut run_one = |c: &Candidate| -> Result<String, String> {
        let out = Command::new(&exe)
            .args(tune::bench_args(
                &model,
                c,
                a.prompt_tokens,
                a.gen_tokens,
                a.reps,
            ))
            .args(
                sizes
                    .into_iter()
                    .filter(|_| c.device != "cpu")
                    .filter_map(|(option, mib)| Some([option.to_owned(), mib?.to_string()]))
                    .flatten(),
            )
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("cannot start the bench: {e}"))?;
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        if out.status.success() {
            return Ok(stdout);
        }
        // the child's own sentence when it printed one (`--output json`), else its stderr
        let own = serde_json::from_str::<serde_json::Value>(stdout.trim())
            .ok()
            .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_owned));
        Err(own.unwrap_or_else(|| String::from_utf8_lossy(&out.stderr).trim().to_owned()))
    };
    let outcomes = tune::sweep(&cands, &mut run_one);
    // --write touches only the settings this run swept: a threads-only tune leaves device.kind and the window alone
    let asked = tune::Asked {
        device: a.device.is_some(),
        window: a.kv_resident.is_some(),
    };
    if tune::best(&outcomes).is_none() {
        eprint!(
            "{}",
            tune::render_human(&model, &outcomes, None, tune::Asked::default())
        );
        return Err(CliError::Engine(
            "no candidate produced a decode rate (the table above says why)".into(),
        ));
    }
    let written = match (a.write, a.config.as_deref(), tune::best(&outcomes)) {
        (true, Some(config), Some(rec)) => Some(
            tune::write_config(
                config,
                &tune::config_edits(&rec.candidate, asked),
                std::time::SystemTime::now(),
            )
            .map_err(CliError::Engine)?,
        ),
        _ => None,
    };
    if json {
        println!("{}", tune::to_json(&model, &outcomes, written.as_ref()));
    } else {
        print!(
            "{}",
            tune::render_human(&model, &outcomes, written.as_ref(), asked)
        );
    }
    Ok(())
}
