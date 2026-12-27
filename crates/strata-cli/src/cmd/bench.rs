use std::path::PathBuf;
use std::time::Instant;

use strata_cli::bench::Plan;
use strata_server::device::DeviceKind;

use crate::CliError;

use super::common::{DEFAULT_VRAM_RESERVE_MIB, draft_len, wants_json};

#[derive(clap::Args)]
pub(crate) struct BenchArgs {
    /// GGUF model (first shard of a split model): times the engine in-process. One of --model or --url.
    #[arg(long, conflicts_with = "url")]
    model: Option<PathBuf>,
    /// Time a running server over HTTP instead (S14-R026), e.g. http://127.0.0.1:8080. One of --model or --url.
    #[arg(long, value_name = "URL")]
    url: Option<String>,
    /// The server's API key, when it has one (--url mode only).
    #[arg(long, value_name = "KEY")]
    api_key: Option<String>,
    /// Prompt length in tokens (default 512).
    #[arg(long, default_value_t = strata_cli::bench::DEFAULT_PROMPT_TOKENS)]
    prompt_tokens: usize,
    /// Tokens generated per repetition (default 128, at least 2).
    #[arg(long = "gen", default_value_t = strata_cli::bench::DEFAULT_GEN_TOKENS)]
    gen_tokens: usize,
    /// Timed repetitions (default 3, 1 to 20).
    #[arg(long, default_value_t = strata_cli::bench::DEFAULT_REPS)]
    reps: usize,
    /// Context length (default: prompt + gen + 16).
    #[arg(long)]
    context: Option<usize>,
    /// CPU worker threads (default: one per logical CPU). Process-wide, set once.
    /// `nemochonk` runs a side pool beside them, half as many and at most 6 (none at 1 thread; spec S27-R024).
    #[arg(long)]
    threads: Option<usize>,
    /// Pin the worker threads to one L3 cache domain: `ccd`, `ccd-smt` or `none` (default `ccd`; see `strata tune`).
    #[arg(long, value_name = "SET")]
    cpu_set: Option<String>,
    /// Prompt tokens per prefill pass: a number, or `auto` (default).
    #[arg(long)]
    prefill: Option<String>,
    /// KV cache precision: f32 (default), f16, int8, q4_0 or k8v4.
    #[arg(long)]
    kv: Option<String>,
    /// KV residency window in cells (S07-R005): device engines only, so it needs --device gpu, hip, vulkan or auto. The CPU
    /// engine has no window and refuses it.
    #[arg(long, value_name = "N")]
    kv_resident: Option<usize>,
    /// Device VRAM budget in MiB (as config `device.vram_budget_mib`): device engines only. Without it the device
    /// engine plans up to the free VRAM minus a 1,024 MiB reserve, which leaves a desktop session little room.
    #[arg(long, value_name = "MIB")]
    vram_budget_mib: Option<u64>,
    /// Expert cache in MiB (as config `device.expert_cache_mib`): device engines only. For `nemochonk` the most its expert
    /// store may take: 0 is none, and without the option it takes what is free, as in `serve` (spec S27-R018).
    #[arg(long, value_name = "MIB")]
    expert_cache_mib: Option<u64>,
    /// Engine to time: cpu (default), gpu, hip, vulkan or auto (the device engine when it can run the model, else the CPU
    /// engine with the reason in the report), as `serve --device`. Needs a build with the matching feature.
    #[arg(long, value_name = "cpu|gpu|hip|vulkan|auto")]
    device: Option<String>,
    /// Prompt-lookup draft length (0 = off; with --mtp the MTP draft length, default 3).
    #[arg(long)]
    lookup_draft: Option<usize>,
    /// MTP draft layer file (qwen4exp models), as `serve --mtp`.
    #[arg(long, value_name = "PATH")]
    mtp: Option<PathBuf>,
    /// The MTP draft head's token subset, as `serve --mtp-draft-vocab`.
    #[arg(long, value_name = "PATH")]
    mtp_draft_vocab: Option<PathBuf>,
    /// `human` (default) or `json`.
    #[arg(long, default_value = "human")]
    output: String,
}

/// `strata bench` (spec S14-R019..R023): times the reference CPU engine in-process.
pub(crate) fn bench_cmd(a: &BenchArgs) -> Result<(), CliError> {
    use strata_cli::bench::Settings;
    use strata_engine::attention::KvFormat;
    use strata_server::cpu::{CpuEngine, parse_prefill};
    use strata_server::device::{Choice, DeviceRequest, Probe};
    use strata_server::engine::Engine;
    use strata_server::offload_device::{for_auto, for_request};
    let json = wants_json(&a.output)?;
    let Some(model_path) = a.model.as_deref() else {
        return match a.url.as_deref() {
            Some(url) => bench_url_cmd(a, url, json),
            None => Err(CliError::Usage(
                "give --model PATH (time the engine in-process) or --url URL (time a running server)".into(),
            )),
        };
    };
    if a.api_key.is_some() {
        return Err(CliError::Usage(
            "--api-key is for --url mode (a running server); the in-process engine takes no key"
                .into(),
        ));
    }
    let device = match a.device.as_deref() {
        Some(t) => DeviceKind::parse(t).map_err(|e| CliError::Usage(format!("--device: {e}")))?,
        None => DeviceKind::Cpu,
    };
    let (plan, ctx) = check_bench(a, device).map_err(CliError::Usage)?;
    let prefill_text = a.prefill.clone().unwrap_or_else(|| "auto".into());
    let prefill =
        parse_prefill(&prefill_text).map_err(|e| CliError::Usage(format!("--prefill: {e}")))?;
    let kv_text = a.kv.clone().unwrap_or_else(|| "f32".into());
    let kv = KvFormat::parse(&kv_text).map_err(|e| CliError::Usage(format!("--kv: {e}")))?;
    let draft_len = draft_len(a.lookup_draft, a.mtp.is_some());
    let req = DeviceRequest {
        kind: device,
        path: model_path,
        name: "bench",
        context: ctx,
        vram_reserve_mib: DEFAULT_VRAM_RESERVE_MIB,
        vram_budget_mib: a.vram_budget_mib,
        lookup_draft: draft_len,
        mtp_path: a.mtp.as_deref(),
        kv,
        rope_scaling: false,
        rope_args: Default::default(),
        gumbel: false,
        expert_cache_mib: a.expert_cache_mib,
        kv_resident: a.kv_resident,
        expert_adapt_every: None,
        expert_adapt_max_swaps: None,
        expert_profile_save: None,
        expert_profile_save_every: None,
        expert_profile: None,
        expert_segment_mib: None,
        vram_governor: None,
        mtp_draft_vocab: a.mtp_draft_vocab.as_deref(),
        spec_adaptive: false,
        mtp_tuning: Default::default(),
        before_load: &[],
        lazy: false,
    };
    // with a matvec offload the default leaves cores for the thread driving the device (S27-R015)
    let offloaded = for_request(&req).is_ok_and(|o| o.is_some())
        || for_auto(&req).is_some_and(|o| !o.backends.is_empty());
    let (cpu_set, threads) = if offloaded {
        strata_cli::cpuset::offload_defaults(
            &strata_cli::cpuset::detect(),
            a.cpu_set.as_deref(),
            a.threads,
        )
    } else {
        (a.cpu_set.clone(), a.threads)
    };
    let threads =
        strata_cli::cpuset::apply(cpu_set.as_deref(), threads).map_err(CliError::Usage)?;
    if let Some(n) = threads {
        strata_engine::threads::init_global_pool(n).map_err(CliError::Usage)?;
    }
    let started = Instant::now();
    // the device engine first when one was asked for (S19-R068/R069, as `serve`); its load is part of load_s
    let choice = if device == DeviceKind::Cpu {
        None
    } else {
        Some(
            strata_server::device::choose(&req, Probe::Real)
                .map_err(|r| CliError::Engine(format!("--device {}: {r}", device.name())))?,
        )
    };
    let prefill_note = (a.prefill.is_some() || a.threads.is_some())
        .then_some("--threads and --prefill apply to the CPU engine (and the CPU part of a split); a device engine runs its own prompt pass");
    let (engine, engine_name, kv_resident, note): (
        std::sync::Arc<dyn Engine>,
        String,
        Option<usize>,
        Option<String>,
    ) = match choice {
        Some(Choice::Device {
            engine, summary, ..
        }) => (
            engine.clone(),
            // what was loaded: `auto` is no engine
            engine
                .load_info()
                .map_or(device.name(), |i| i.device)
                .to_owned(),
            a.kv_resident,
            Some(
                [
                    Some(format!("device engine: {summary}")),
                    prefill_note.map(str::to_owned),
                ]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>()
                .join("; "),
            ),
        ),
        fallback => {
            // the CPU engine: asked for, or `--device auto` fell back (its reason is reported, and no window ran)
            let mut engine = CpuEngine::open_lazy(model_path, "bench", ctx)?
                .with_kv(kv)
                .with_prefill(prefill)
                .with_prompt_cache(0, 0, strata_server::prompt_cache::Schedule::default())
                .with_speculation(draft_len);
            if let Some(m) = &a.mtp {
                engine = engine.with_mtp(m)?;
            }
            if let Some(v) = &a.mtp_draft_vocab {
                engine = engine.with_mtp_draft_vocab(v)?;
            }
            Engine::load(&engine).map_err(|e| CliError::Engine(e.to_string()))?;
            let note = match fallback {
                Some(Choice::Cpu {
                    reason: Some(r),
                    skipped,
                }) => {
                    let tried = skipped
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join("; ");
                    let window = if a.kv_resident.is_some() {
                        "; the KV window was not applied"
                    } else {
                        ""
                    };
                    Some(format!(
                        "--device {} used the CPU engine: {r}{window}{}",
                        device.name(),
                        if tried.is_empty() {
                            String::new()
                        } else {
                            format!(" (tried: {tried})")
                        }
                    ))
                }
                _ => None,
            };
            (std::sync::Arc::new(engine), "cpu".to_owned(), None, note)
        }
    };
    let settings = Settings {
        model: model_path.display().to_string(),
        threads,
        prefill: prefill_text,
        kv: kv_text,
        draft_len,
        load_s: started.elapsed().as_secs_f64(),
        engine: engine_name,
        kv_resident,
        note,
    };
    let report = strata_cli::bench::run(&*engine, &plan, settings).map_err(CliError::Engine)?;
    if json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.render_human());
    }
    Ok(())
}

/// Checks the device-only flags and the plan and context ranges of `bench` before any engine is built (S14-R019);
/// returns the validated plan and the context length.
fn check_bench(a: &BenchArgs, device: DeviceKind) -> Result<(Plan, usize), String> {
    if a.kv_resident == Some(0) {
        return Err("--kv-resident must be at least 1 cell".into());
    }
    if a.vram_budget_mib.is_some() && device == DeviceKind::Cpu {
        return Err(
            "--vram-budget-mib: a device budget; the CPU reference engine uses no VRAM. Pass --device gpu, hip, vulkan or auto"
                .into(),
        );
    }
    if a.expert_cache_mib.is_some() && device == DeviceKind::Cpu {
        return Err(
            "--expert-cache-mib: experts on the card; the CPU reference engine uses no VRAM. Pass --device gpu, hip, vulkan or auto"
                .into(),
        );
    }
    if a.kv_resident.is_some() && device == DeviceKind::Cpu {
        return Err(
            "--kv-resident: the KV residency window is device-only (S07-R005); the CPU reference engine has none, so bench cannot time it on the CPU. Pass --device gpu, hip, vulkan or auto"
                .into(),
        );
    }
    let plan = Plan {
        prompt_tokens: a.prompt_tokens,
        gen_tokens: a.gen_tokens,
        reps: a.reps,
    };
    plan.validate()?;
    let need = plan
        .prompt_tokens
        .checked_add(plan.gen_tokens)
        .ok_or_else(|| "--prompt-tokens plus --gen is too large".to_owned())?;
    let ctx = a.context.unwrap_or_else(|| need.saturating_add(16));
    if ctx < need {
        return Err(format!(
            "--context {ctx} is shorter than the prompt and the generation together ({need} tokens)"
        ));
    }
    Ok((plan, ctx))
}

/// The options given that only set up the in-process engine. Every field is named, so a new option has to be sorted here.
fn in_process_only_given(a: &BenchArgs) -> Vec<&'static str> {
    let BenchArgs {
        context,
        threads,
        cpu_set,
        prefill,
        kv,
        kv_resident,
        vram_budget_mib,
        expert_cache_mib,
        device,
        lookup_draft,
        mtp,
        mtp_draft_vocab,
        // these describe the run or the server
        model: _,
        url: _,
        api_key: _,
        prompt_tokens: _,
        gen_tokens: _,
        reps: _,
        output: _,
    } = a;
    [
        ("--context", context.is_some()),
        ("--threads", threads.is_some()),
        ("--cpu-set", cpu_set.is_some()),
        ("--prefill", prefill.is_some()),
        ("--kv", kv.is_some()),
        ("--kv-resident", kv_resident.is_some()),
        ("--vram-budget-mib", vram_budget_mib.is_some()),
        ("--expert-cache-mib", expert_cache_mib.is_some()),
        ("--device", device.is_some()),
        ("--lookup-draft", lookup_draft.is_some()),
        ("--mtp", mtp.is_some()),
        ("--mtp-draft-vocab", mtp_draft_vocab.is_some()),
    ]
    .into_iter()
    .filter(|(_, given)| *given)
    .map(|(name, _)| name)
    .collect()
}

/// `strata bench --url` (spec S14-R026): times a running server over HTTP. The in-process engine flags have no meaning
/// against a server, whose own settings decide them, so they are refused rather than ignored.
fn bench_url_cmd(a: &BenchArgs, url: &str, json: bool) -> Result<(), CliError> {
    use strata_cli::bench::Plan;
    let given = in_process_only_given(a);
    if !given.is_empty() {
        return Err(CliError::Usage(format!(
            "{} set the in-process engine; with --url the server's own settings decide, so set them on the server",
            given.join(", ")
        )));
    }
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err(CliError::Usage(format!(
            "--url {url}: give an http:// or https:// base address"
        )));
    }
    let plan = Plan {
        prompt_tokens: a.prompt_tokens,
        gen_tokens: a.gen_tokens,
        reps: a.reps,
    };
    plan.validate().map_err(CliError::Usage)?;
    let client = strata_cli::bench_url::Client::new(url, a.api_key.clone());
    let report = strata_cli::bench_url::run(&client, url, &plan).map_err(CliError::Engine)?;
    if json {
        println!("{}", report.to_json());
    } else {
        print!("{}", report.render_human());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        bench: BenchArgs,
    }

    fn given(args: &[&str]) -> Vec<&'static str> {
        let all = ["bench", "--url", "http://x"].iter().chain(args);
        in_process_only_given(&Cli::try_parse_from(all).unwrap().bench)
    }

    // covers S14-R019
    #[test]
    fn bench_accepts_device_flags_off_cpu_and_an_exact_context() {
        let a = Cli::try_parse_from("bench --model m.gguf --prompt-tokens 8 --gen 4 --context 12 --vram-budget-mib 1 --expert-cache-mib 0 --kv-resident 4".split_whitespace()).unwrap().bench;
        for device in [DeviceKind::Gpu, DeviceKind::Auto] {
            assert_eq!(check_bench(&a, device).unwrap().1, 12);
        }
        let text = "bench --model m.gguf --prompt-tokens 8 --gen 4 --context 11";
        let a = Cli::try_parse_from(text.split_whitespace()).unwrap().bench;
        let e = check_bench(&a, DeviceKind::Cpu).unwrap_err();
        assert!(e.contains("--context 11") && e.contains("12 tokens"), "{e}");
    }

    // covers S14-R026
    #[test]
    fn a_url_run_refuses_every_option_of_the_in_process_engine() {
        for (name, value) in [
            ("--context", "4096"),
            ("--threads", "4"),
            ("--cpu-set", "ccd"),
            ("--prefill", "auto"),
            ("--kv", "f16"),
            ("--kv-resident", "0"),
            ("--vram-budget-mib", "4000"),
            ("--expert-cache-mib", "0"),
            ("--device", "cpu"),
            ("--lookup-draft", "0"),
            ("--mtp", "m.gguf"),
            ("--mtp-draft-vocab", "v.txt"),
        ] {
            assert_eq!(given(&[name, value]), [name]);
        }
        let run = ["--api-key", "k", "--prompt-tokens", "64", "--gen", "8"];
        assert!(given(&run).is_empty());
    }
}
