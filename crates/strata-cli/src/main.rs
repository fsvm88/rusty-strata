//! `strata`: command line entry point (spec S14): `serve`, `launch`, `doctor`, `models`, `connect`, `config`,
//! `generate`, and the MCP stdio server `mcp` that lets an AI assistant drive this Strata (spec S22).

mod cmd;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use strata_engine::sampler::SamplerParams;

use cmd::actstat::{ActstatArgs, actstat_cmd};
use cmd::assets::{AssetsArgs, assets};
use cmd::bench::{BenchArgs, bench_cmd};
use cmd::config::{ConfigCmd, config_import};
use cmd::connect::{ConnectArgs, connect};
use cmd::doctor::doctor;
use cmd::generate::generate;
use cmd::kld::{KldArgs, kld_cmd};
use cmd::launch::{LaunchArgs, launch};
use cmd::mcp::mcp;
use cmd::models::{ModelsCmd, models_catalog, models_list, models_pull};
use cmd::monitor::{MonitorArgs, monitor};
use cmd::rope::RopeFlags;
use cmd::serve::serve;
use cmd::tune::{TuneArgs, tune_cmd};
use cmd::update::{UpdateArgs, update_cmd};

#[derive(Parser)]
#[command(
    name = "strata",
    version,
    about = "Local LLM engine (Rust reimplementation of Strata)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

// one field per command-line flag, as clap requires for flat subcommand structs
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Cmd {
    /// Serve the OpenAI-compatible API (reference CPU engine).
    Serve {
        /// TOML config file (command-line options override it).
        #[arg(long)]
        config: Option<PathBuf>,
        /// MCP servers from a Claude Desktop config file (`{"mcpServers": {...}}`); entries override same-named
        /// `[mcp.servers.*]` tables (spec S12g-R003).
        #[arg(long, value_name = "PATH")]
        mcp_config: Option<PathBuf>,
        /// GGUF model (first shard of a split model).
        #[arg(long)]
        model: Option<PathBuf>,
        /// Address to bind (default 127.0.0.1; use 0.0.0.0 for the network and set an API key then).
        #[arg(long)]
        host: Option<String>,
        /// Port (default 8080).
        #[arg(long)]
        port: Option<u16>,
        /// Context length in tokens (default 8192).
        #[arg(long)]
        context: Option<usize>,
        /// Model name reported by the API.
        #[arg(long)]
        name: Option<String>,
        /// Require this API key (Authorization: Bearer or x-api-key).
        #[arg(long, env = "STRATA_API_KEY")]
        api_key: Option<String>,
        /// Longest prompt-lookup draft verified per step (0 = off). Same text, fewer passes when the answer repeats
        /// the prompt. With `--mtp`, or when the model file itself carries `mtp.*` tensors, it is the longest MTP
        /// draft instead (default 3 with `--mtp`).
        #[arg(long)]
        lookup_draft: Option<usize>,
        /// MTP draft layer file (`mtp-q2_0.gguf`, qwen4exp models), or a head-carrying qwen4exp model file: drafts
        /// from the layer instead of prompt lookup. Same text; speed differs. Also `model.mtp` in the config. A
        /// qwen4exp model that carries `mtp.*` tensors uses them automatically when no file is given.
        #[arg(long, value_name = "PATH")]
        mtp: Option<PathBuf>,
        /// DSpark drafter file (`DeepSeek-V4-Flash-0731-DSpark-*.gguf`, `deepseek4` models, CPU engine; spec S25): block drafts
        /// from the target's hidden states, verified by the target. Same text; speed differs: measured SLOWER on a disk-bound machine (S25-R009), so opt-in. Also `model.dspark` in the config.
        /// The draft length is `--lookup-draft` (default 3, at most the drafter's block size); `--spec-min-p` is its confidence cut.
        #[arg(long, value_name = "PATH")]
        dspark: Option<PathBuf>,
        /// The MTP draft head's token subset (`data/draft_vocab.bin`, S16-R007): drafts are picked only from these ids.
        /// Same text; also config `mtp.draft_vocab`.
        #[arg(long, value_name = "PATH")]
        mtp_draft_vocab: Option<PathBuf>,
        /// Stop the MTP draft chain before the first draft whose probability is below P (0..=1; 0/unset is off).
        /// Spec S06 Part B, upstream `--spec-min-p`; same text; also config `speculation.min_p`.
        #[arg(long, value_name = "P")]
        spec_min_p: Option<f64>,
        /// KV cache precision: f32 (default), f16, int8, q4_0 or k8v4 (smaller cache, slightly different numerics).
        #[arg(long)]
        kv: Option<String>,
        /// KV residency window in cells (S07-R005): keep only the newest N cells of each device layer on the card and
        /// the older cells in host memory. Same text; a device-only memory option. Also config device.kv_resident.
        #[arg(long, value_name = "N")]
        kv_resident: Option<usize>,
        /// Prompt tokens per prefill pass: a number, or `auto` (64). Same text for any value; speed and memory differ.
        #[arg(long)]
        prefill: Option<String>,
        /// CPU worker threads, 1 to 256 (default: one per logical CPU; spec S13-R010). Same text for any value.
        /// `nemochonk` runs a side pool beside them, half as many and at most 6 (none at 1 thread; spec S27-R024).
        /// Also config model.threads.
        #[arg(long)]
        threads: Option<usize>,
        /// Pin the worker threads to one L3 cache domain: `ccd` (one thread per core) or `ccd-smt` (every logical CPU
        /// of it) or `none`. Default: `ccd`, one thread per physical core, on a machine with several domains (a
        /// single-domain machine keeps one thread per logical CPU; spec S13-R010). Also config model.cpu_set.
        #[arg(long, value_name = "SET")]
        cpu_set: Option<String>,
        #[command(flatten)]
        rope: RopeFlags,
        /// Draw sampled tokens by Gumbel-max (spec S05-R010) instead of the Philox draw. Greedy is unchanged.
        /// Also STRATA_SPEC_GUMBEL=1 and config sampling.gumbel.
        #[arg(long)]
        gumbel: bool,
        /// Where the model runs: cpu (default), gpu (the device engine, or a refusal to start with the reason) or auto
        /// (the device engine when it can run the model, else the CPU engine, with the reason on stderr). Also config
        /// device.kind (spec S19-R068). Needs a build with the gpu feature for gpu and auto, the hip feature for hip and the vulkan feature for vulkan
        /// (the dense Ternary Bonsai family on the native Vulkan engine, ADR 0047). `nemochonk` runs on hip and vulkan; auto tries
        /// vulkan, then hip, at every load of the model (spec S27-R011).
        #[arg(long, value_name = "cpu|gpu|hip|vulkan|auto")]
        device: Option<String>,
        /// Override a config setting for this run, e.g. `--set server.port=9000` (repeatable; not saved, and the
        /// settings page becomes read-only).
        #[arg(long = "set", value_name = "KEY=VALUE")]
        sets: Vec<String>,
    },
    /// Start, inspect or stop a background server.
    Launch(Box<LaunchArgs>),
    /// Work with config files.
    Config {
        #[command(subcommand)]
        cmd: ConfigCmd,
    },
    /// Report what this machine can run: CPU, memory, graphics, model fit.
    Doctor {
        /// Check this model's fit (default: the models `strata models list` finds).
        #[arg(long)]
        model: Option<PathBuf>,
        /// Port to check (default 8080).
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// `human` or `json`.
        #[arg(long, default_value = "human")]
        output: String,
    },
    /// Watch a running server in the terminal: seven views over /metrics, /v1/status, /api/requests, /slots and the
    /// Prometheus text (spec S14-R016). Read-only; `--once` or a non-terminal stdout prints one snapshot.
    Monitor(Box<MonitorArgs>),
    /// List the environment variables the program reads (`--upstream`: the upstream `STRATA_*` inventory and what
    /// this build does with each name, spec S13-R012).
    Env {
        /// Also list every `STRATA_*` name the upstream checkout uses, with this build's treatment of it.
        #[arg(long)]
        upstream: bool,
    },
    /// Settings for other apps (OpenCode, Claude Code, Codex, chat apps), filled in for this server.
    Connect(Box<ConnectArgs>),
    /// Find and describe GGUF models on disk.
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    /// Generate the release data assets (S16-R007): the MTP draft vocabulary and an expert-profile skeleton.
    Assets(AssetsArgs),
    /// Generate text from a prompt with the reference CPU engine (developer command).
    Generate {
        /// GGUF model (first shard of a split model).
        #[arg(long)]
        model: PathBuf,
        /// Prompt text (a single user message with --chat).
        #[arg(long)]
        prompt: String,
        /// Apply the model's chat template to the prompt as one user message.
        #[arg(long)]
        chat: bool,
        /// Tokens to generate.
        #[arg(long, default_value_t = 32)]
        n: usize,
        /// Sampling temperature (0 = greedy).
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        /// Top-k (0 = off).
        #[arg(long, default_value_t = 20)]
        top_k: i32,
        /// Top-p.
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// Sampler seed.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[command(flatten)]
        rope: RopeFlags,
        /// Print token ids and timings to stderr.
        #[arg(long)]
        verbose: bool,
    },
    /// Serve this Strata to an AI assistant as an MCP server on stdio (spec S22).
    Mcp {
        /// Directory for run state (default: the user runtime dir).
        #[arg(long)]
        state_dir: Option<PathBuf>,
        /// Search only this model directory (default: the CLI's model search paths).
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Catalog file for `strata_models`/`strata_pull` (default: ~/.config/strata/catalog.toml).
        #[arg(long)]
        catalog: Option<PathBuf>,
    },
    /// Time the engine: in-process (`--model`, the CPU engine or a device with `--device`), or a running server over
    /// HTTP (`--url`). Prefill and decode tok/s, draft acceptance (spec S14-R019..R023, R026).
    Bench(Box<BenchArgs>),
    /// Developer measurement: teacher-forced logits of a fixed text on the HIP engine, saved (`--save`) or compared
    /// with a saved run (`--reference`): mean/p99 KL divergence, top-1 agreement and the largest logit difference.
    Kld(Box<KldArgs>),
    /// Developer analysis: per-layer statistics of an activation dump (`STRATA_DUMP_ACT`): bandwidth findings (per token)
    /// and capacity findings (static, held out), with Wanda-style importance when `--gguf` names the model.
    Actstat(Box<ActstatArgs>),
    /// Measure thread, prefill and device settings on this machine and recommend one (spec S14-R024). Writes nothing
    /// unless --write and --config are given (then a timestamped backup of the config is kept).
    Tune(Box<TuneArgs>),
    /// Install a local release tarball (spec S14-R025); with no tarball, report status only.
    Update(Box<UpdateArgs>),
}

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error(transparent)]
    Gguf(#[from] strata_gguf::GgufError),
    #[error(transparent)]
    Tok(#[from] strata_tok::TokError),
    #[error(transparent)]
    Draft(#[from] strata_tok::DraftVocabError),
    #[error(transparent)]
    Template(#[from] strata_template::TemplateError),
    #[error(transparent)]
    Model(#[from] strata_engine::model::ModelError),
    #[error(transparent)]
    Sampler(#[from] strata_engine::sampler::SamplerError),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Load(#[from] strata_server::cpu::LoadError),
    #[error("{0}")]
    Engine(String),
    #[error(transparent)]
    Config(#[from] strata_config::ConfigError),
    #[error("{0}")]
    Usage(String),
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Serve {
            config,
            mcp_config,
            model,
            host,
            port,
            context,
            name,
            api_key,
            kv,
            kv_resident,
            prefill,
            lookup_draft,
            mtp,
            dspark,
            mtp_draft_vocab,
            spec_min_p,
            threads,
            cpu_set,
            rope,
            gumbel,
            device,
            sets,
        } => serve(
            config.as_deref(),
            mcp_config.as_deref(),
            model,
            host,
            port,
            context,
            name,
            api_key,
            kv.as_deref(),
            kv_resident,
            prefill.as_deref(),
            lookup_draft,
            mtp,
            dspark,
            mtp_draft_vocab,
            spec_min_p,
            threads,
            cpu_set.as_deref(),
            &rope,
            gumbel,
            device.as_deref(),
            &sets,
        ),
        Cmd::Launch(a) => launch(&a),
        Cmd::Config {
            cmd: ConfigCmd::Import { file, output },
        } => config_import(&file, output.as_deref()),
        Cmd::Doctor {
            model,
            port,
            output,
        } => doctor(model.as_deref(), port, &output),
        Cmd::Connect(a) => connect(&a),
        Cmd::Monitor(a) => monitor(&a),
        Cmd::Env { upstream } => {
            for v in strata_config::env::REGISTRY {
                println!("{}\n    default: {}\n    {}", v.name, v.default, v.doc);
            }
            if upstream {
                println!(
                    "\nupstream STRATA_* inventory ({} names; spec S13-R012):\n    honoured  this build reads them (listed above)\n    mapped    this build covers the knob under another name\n    dropped   not implemented, with the reason",
                    strata_config::upstream_env::UPSTREAM.len()
                );
                for name in strata_config::upstream_env::UPSTREAM {
                    match strata_config::env::upstream_class(name) {
                        Some(strata_config::env::UpstreamClass::Honoured) => {
                            println!("    honoured  {name}");
                        }
                        Some(strata_config::env::UpstreamClass::Mapped(note)) => {
                            println!("    mapped    {name}: {note}");
                        }
                        Some(strata_config::env::UpstreamClass::Dropped(note)) => {
                            println!("    dropped   {name}: {note}");
                        }
                        None => {}
                    }
                }
            }
            Ok(())
        }
        Cmd::Assets(a) => assets(&a),
        Cmd::Models {
            cmd:
                ModelsCmd::List {
                    dirs,
                    install_dir,
                    output,
                },
        } => models_list(&dirs, install_dir.as_deref(), &output),
        Cmd::Models {
            cmd:
                ModelsCmd::Pull {
                    url,
                    catalog,
                    dir,
                    name,
                    sha256,
                    reserve_gb,
                    output,
                },
        } => models_pull(
            &url,
            catalog.as_deref(),
            dir.as_deref(),
            name.as_deref(),
            sha256.as_deref(),
            reserve_gb,
            &output,
        ),
        Cmd::Models {
            cmd: ModelsCmd::Catalog { catalog, output },
        } => models_catalog(catalog.as_deref(), &output),
        Cmd::Generate {
            model,
            prompt,
            chat,
            n,
            temperature,
            top_k,
            top_p,
            seed,
            rope,
            verbose,
        } => generate(
            &model,
            &prompt,
            chat,
            n,
            SamplerParams {
                temperature,
                top_k,
                top_p,
                seed,
                ..SamplerParams::default()
            },
            &rope,
            verbose,
        ),
        Cmd::Mcp {
            state_dir,
            models_dir,
            catalog,
        } => mcp(state_dir, models_dir, catalog),
        Cmd::Bench(a) => bench_cmd(&a),
        Cmd::Kld(a) => kld_cmd(&a),
        Cmd::Actstat(a) => actstat_cmd(&a),
        Cmd::Tune(a) => tune_cmd(&a),
        Cmd::Update(a) => update_cmd(&a),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            if json_errors_requested(std::env::args()) {
                println!(
                    "{}",
                    serde_json::json!({"ok": false, "error": e.to_string()})
                );
            } else {
                eprintln!("error: {e}");
            }
            // 1 = the operation failed, 2 = usage error (spec S14-R011)
            ExitCode::from(if matches!(e, CliError::Usage(_)) {
                2
            } else {
                1
            })
        }
    }
}

/// True when the command line asks for `--output json` (errors then are `{"ok": false, "error": ...}`).
fn json_errors_requested(args: impl Iterator<Item = String>) -> bool {
    let args: Vec<String> = args.collect();
    args.iter().any(|a| a == "--output=json")
        || args
            .windows(2)
            .any(|w| w[0] == "--output" && w[1] == "json")
}
