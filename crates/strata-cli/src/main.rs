//! `strata`: command line entry point (spec S14): `serve`, `launch`, `doctor`, `models`, `connect`, `config`,
//! `generate`, and the MCP stdio server `mcp` that lets an AI assistant drive this Strata (spec S22).

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use strata_engine::sampler::SamplerParams;

/// Longest MTP draft when `--mtp` is given without a draft length (spec S06-R016).
const DEFAULT_MTP_DRAFT: usize = 3;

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
        /// Also config model.threads.
        #[arg(long)]
        threads: Option<usize>,
        /// Pin the worker threads to one L3 cache domain: `ccd` (one thread per core) or `ccd-smt` (every logical CPU
        /// of it) or `none`. Default: `ccd` on a machine with several L3 domains. Same text. Also config model.cpu_set.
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
        /// device.kind (spec S19-R068). Needs a build with the gpu feature for gpu and auto, and the hip feature for hip.
        #[arg(long, value_name = "cpu|gpu|hip|auto")]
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
    /// Measure thread, prefill and device settings on this machine and recommend one (spec S14-R024). Writes nothing
    /// unless --write and --config are given (then a timestamped backup of the config is kept).
    Tune(Box<TuneArgs>),
    /// Install a local release tarball (spec S14-R025); with no tarball, report status only.
    Update(Box<UpdateArgs>),
}

#[derive(clap::Args)]
struct BenchArgs {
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
    #[arg(long)]
    threads: Option<usize>,
    /// Pin the worker threads to one L3 cache domain: `ccd`, `ccd-smt` or `none` (default `ccd` with several L3 domains; see `strata tune`).
    #[arg(long, value_name = "SET")]
    cpu_set: Option<String>,
    /// Prompt tokens per prefill pass: a number, or `auto` (default).
    #[arg(long)]
    prefill: Option<String>,
    /// KV cache precision: f32 (default), f16, int8, q4_0 or k8v4.
    #[arg(long)]
    kv: Option<String>,
    /// KV residency window in cells (S07-R005): device engines only, so it needs --device gpu, hip or auto. The CPU
    /// engine has no window and refuses it.
    #[arg(long, value_name = "N")]
    kv_resident: Option<usize>,
    /// Device VRAM budget in MiB (as config `device.vram_budget_mib`): device engines only. Without it the device
    /// engine plans up to the free VRAM minus a 700 MiB reserve, which leaves a desktop session little room.
    #[arg(long, value_name = "MIB")]
    vram_budget_mib: Option<u64>,
    /// Engine to time: cpu (default), gpu, hip or auto (the device engine when it can run the model, else the CPU
    /// engine with the reason in the report), as `serve --device`. Needs a build with the matching feature.
    #[arg(long, value_name = "cpu|gpu|hip|auto")]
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

#[derive(clap::Args)]
struct TuneArgs {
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
    /// Engines to try, comma-separated: cpu (default), gpu, hip, auto. A device the build lacks is a usage error.
    #[arg(long)]
    device: Option<String>,
    /// KV residency windows to try, comma-separated: off (the full cache, default) or a number of cells. A window is
    /// only tried with a device other than cpu.
    #[arg(long, value_name = "off|N,...")]
    kv_resident: Option<String>,
    /// Device VRAM budget in MiB passed to every device candidate's bench (as `strata bench --vram-budget-mib`). Without
    /// it a device candidate plans up to the free VRAM minus a 700 MiB reserve.
    #[arg(long, value_name = "MIB")]
    vram_budget_mib: Option<u64>,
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

#[derive(clap::Args)]
struct UpdateArgs {
    /// Install this release tarball (`strata-<version>-<arch>-linux.tar.gz`).
    #[arg(long, value_name = "PATH", conflicts_with = "dist")]
    from: Option<PathBuf>,
    /// Install the newest release tarball in this directory.
    #[arg(long, value_name = "DIR")]
    dist: Option<PathBuf>,
    /// Install prefix (default: the parent of the running binary's directory).
    #[arg(long, value_name = "DIR")]
    prefix: Option<PathBuf>,
    /// Do the install; without it the plan is printed and nothing changes.
    #[arg(long)]
    yes: bool,
    /// Install over a newer or unorderable installed version (a downgrade is otherwise refused; S14-R025).
    #[arg(long)]
    force: bool,
    /// `human` (default) or `json`.
    #[arg(long, default_value = "human")]
    output: String,
}

/// The rope-scaling flags (spec S20), flattened into `serve` and `generate`. The contextual-extension knobs
/// follow llama.cpp's names; the model file's `rope.scaling.*` keys are the defaults they override.
#[derive(clap::Args)]
struct RopeFlags {
    /// Extend the context past the trained one: none, linear (position interpolation) or yarn. Also config
    /// model.rope_scaling.
    #[arg(long, value_name = "none|linear|yarn")]
    rope_scaling: Option<String>,
    /// The extension factor for linear/yarn (>= 1; default: the model file's factor, else 1 = off). Also config
    /// model.rope_scale.
    #[arg(long, value_name = "F")]
    rope_scale: Option<f64>,
    /// The raw frequency base (> 1; default: the model's rope.freq_base). Also config model.rope_freq_base.
    #[arg(long, value_name = "N")]
    rope_freq_base: Option<f64>,
    /// The raw angle shrink (0 = 1/--rope-scale). Also config model.rope_freq_scale.
    #[arg(long, value_name = "F")]
    rope_freq_scale: Option<f64>,
    /// The trained context the YaRN correction targets (default: the model file's, else 262144). Also config
    /// model.yarn_orig_ctx.
    #[arg(long, value_name = "N")]
    yarn_orig_ctx: Option<f64>,
    /// YaRN's correction depth (0 = interpolation only; absent = auto: 1 for yarn, 0 otherwise). Also config
    /// model.yarn_ext_factor.
    #[arg(long, value_name = "F")]
    yarn_ext_factor: Option<f64>,
    /// YaRN's extra magnitude scale (default 1). Also config model.yarn_attn_factor.
    #[arg(long, value_name = "F")]
    yarn_attn_factor: Option<f64>,
    /// YaRN's beta-fast (default 32). Also config model.yarn_beta_fast.
    #[arg(long, value_name = "F")]
    yarn_beta_fast: Option<f64>,
    /// YaRN's beta-slow (default 1). Also config model.yarn_beta_slow.
    #[arg(long, value_name = "F")]
    yarn_beta_slow: Option<f64>,
}

impl RopeFlags {
    /// The scaling the flags ask for, with the config file's `model.rope_*` keys as the fallback (flag > config).
    /// Nothing given means "no override": the model file's keys decide.
    ///
    /// # Errors
    /// [`CliError::Usage`] for an unknown type name or a value out of range.
    fn args(
        &self,
        cfg: Option<&strata_config::Config>,
    ) -> Result<strata_engine::rope::RopeScalingArgs, CliError> {
        use strata_engine::rope::{RopeScalingArgs, RopeScalingType};
        let m = cfg.map(|c| &c.model);
        let pick = |flag: Option<f64>, from_config: Option<f64>| flag.or(from_config);
        let kind = self
            .rope_scaling
            .as_deref()
            .or_else(|| m.and_then(|m| m.rope_scaling.as_deref()))
            .map(|s| {
                RopeScalingType::parse(s)
                    .map_err(|e| CliError::Usage(format!("--rope-scaling: {e}")))
            })
            .transpose()?;
        let args = RopeScalingArgs {
            kind,
            factor: pick(self.rope_scale, m.and_then(|m| m.rope_scale)),
            freq_base: pick(self.rope_freq_base, m.and_then(|m| m.rope_freq_base)),
            freq_scale: pick(self.rope_freq_scale, m.and_then(|m| m.rope_freq_scale)),
            orig_ctx: pick(self.yarn_orig_ctx, m.and_then(|m| m.yarn_orig_ctx)),
            ext_factor: pick(self.yarn_ext_factor, m.and_then(|m| m.yarn_ext_factor)),
            attn_factor: pick(self.yarn_attn_factor, m.and_then(|m| m.yarn_attn_factor)),
            beta_fast: pick(self.yarn_beta_fast, m.and_then(|m| m.yarn_beta_fast)),
            beta_slow: pick(self.yarn_beta_slow, m.and_then(|m| m.yarn_beta_slow)),
        };
        args.check()
            .map_err(|why| CliError::Usage(format!("rope scaling: {why}")))?;
        Ok(args)
    }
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

#[derive(clap::Args)]
struct MonitorArgs {
    /// Server address (spec S14-R016). `--host`/`--port` override it.
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,
    /// Host of the server (with --port); overrides --url.
    #[arg(long)]
    host: Option<String>,
    /// Port of the server (with --host, or alone for 127.0.0.1).
    #[arg(long)]
    port: Option<u16>,
    /// API key sent as `Authorization: Bearer` (never printed).
    #[arg(long, env = "STRATA_API_KEY")]
    api_key: Option<String>,
    /// View: 1 overview, 2 live, 3 requests, 4 records, 5 slots, 6 metrics, 7 server.
    #[arg(long, default_value_t = 1)]
    view: usize,
    /// Refresh interval in seconds (at least 1).
    #[arg(long, default_value_t = 1)]
    interval: u64,
    /// Print one snapshot and exit (also happens when stdout is not a terminal).
    #[arg(long)]
    once: bool,
    /// `human` (default) or `json`: the once output.
    #[arg(long, default_value = "human")]
    output: String,
}

/// The `monitor` command (S14-R016/R017).
fn monitor(a: &MonitorArgs) -> Result<(), CliError> {
    let url = match (&a.host, a.port) {
        (Some(h), p) => format!("http://{h}:{}", p.unwrap_or(8080)),
        (None, Some(p)) => format!("http://127.0.0.1:{p}"),
        (None, None) => a.url.clone(),
    };
    let view = strata_cli::monitor::View::parse(a.view).map_err(CliError::Usage)?;
    let json = match a.output.as_str() {
        "json" => true,
        "human" => false,
        other => {
            return Err(CliError::Usage(format!(
                "--output {other}: use human or json"
            )));
        }
    };
    let opts = strata_cli::monitor::Options::new(view, a.interval, a.once, json)
        .map_err(CliError::Usage)?;
    let client = strata_cli::monitor::Client::new(&url, a.api_key.clone());
    strata_cli::monitor::run(&client, &url, a.api_key.is_some(), opts).map_err(CliError::Engine)
}

#[derive(clap::Args)]
struct LaunchArgs {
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
    /// Stop the running server (on --port if given explicitly, else all).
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
    #[arg(long)]
    threads: Option<usize>,
    /// Pin the worker threads to one L3 cache domain: `ccd`, `ccd-smt` or `none`, forwarded to `serve`.
    #[arg(long, value_name = "SET")]
    cpu_set: Option<String>,
    /// Draw sampled tokens by Gumbel-max (spec S05-R010). Greedy is unchanged.
    #[arg(long)]
    gumbel: bool,
    /// Where the model runs: cpu (default), gpu or auto (spec S19-R068; passed to `serve`).
    #[arg(long, value_name = "cpu|gpu|hip|auto")]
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

#[derive(clap::Args)]
struct ConnectArgs {
    /// The app (omit to list them).
    app: Option<String>,
    /// Server address.
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,
    /// API key of the server.
    #[arg(long, conflicts_with = "key_env")]
    key: Option<String>,
    /// Read the API key from this environment variable.
    #[arg(long)]
    key_env: Option<String>,
    /// Model name the server reports.
    #[arg(long, default_value = "strata")]
    model: String,
    /// Context length in tokens.
    #[arg(long, default_value_t = 32768)]
    context: usize,
    /// Print the key instead of masking it.
    #[arg(long)]
    show_key: bool,
    /// Write the config files into the home directory (an existing file is kept as a .bak).
    #[arg(long)]
    write: bool,
    /// Replace existing files without asking.
    #[arg(long)]
    yes: bool,
    /// Send one prompt and one tool call to the server the way the app does; exit 1 unless both work.
    #[arg(long)]
    check: bool,
    /// Seconds to wait for each probe.
    #[arg(long, default_value_t = 600)]
    check_timeout: u64,
    /// `human` or `json`.
    #[arg(long, default_value = "human")]
    output: String,
}

#[derive(Subcommand)]
enum ConfigCmd {
    /// Convert an upstream strata-<model>.json run config to a TOML config.
    Import {
        /// The upstream JSON file.
        file: PathBuf,
        /// Write the TOML here (default: print it). Refuses to overwrite.
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// List the models found (a split model is one entry).
    List {
        /// Extra directory to search (repeatable).
        #[arg(long = "dir")]
        dirs: Vec<PathBuf>,
        /// Search only here (also STRATA_INSTALL_DIR).
        #[arg(long)]
        install_dir: Option<PathBuf>,
        /// `human` or `json`.
        #[arg(long, default_value = "human")]
        output: String,
    },
    /// List the models in the catalog file.
    Catalog {
        /// Catalog file (default: ~/.config/strata/catalog.toml).
        #[arg(long)]
        catalog: Option<PathBuf>,
        /// `human` or `json`.
        #[arg(long, default_value = "human")]
        output: String,
    },
    /// Download a model file (resumes an interrupted download; verifies its sha256 when given).
    Pull {
        /// https address of a .gguf file, or the name of a catalog entry.
        url: String,
        /// Catalog file (default: ~/.config/strata/catalog.toml).
        #[arg(long)]
        catalog: Option<PathBuf>,
        /// Directory to put it in (default: where `models list` looks first).
        #[arg(long)]
        dir: Option<PathBuf>,
        /// File name (default: from the URL).
        #[arg(long)]
        name: Option<String>,
        /// Expected sha256 of the file, in hex.
        #[arg(long)]
        sha256: Option<String>,
        /// Free disk space to leave after the download, in GiB.
        #[arg(long, default_value_t = 1)]
        reserve_gb: u64,
        /// `human` or `json`.
        #[arg(long, default_value = "human")]
        output: String,
    },
}

/// `strata assets`: the release data assets of S16-R007.
#[derive(Args)]
struct AssetsArgs {
    /// The model's GGUF file (its tokenizer and, for the profile, its layer/expert counts).
    #[arg(long)]
    model: PathBuf,
    /// Directory to write `draft_vocab.bin` and `expert-profile.bin` into.
    #[arg(long, value_name = "DIR")]
    out: PathBuf,
    /// Comma list of whole scripts to add: han, kana, hangul, cjk_punct, cjk or cyrillic.
    #[arg(long, value_name = "LIST")]
    add: Option<String>,
    /// UTF-8 text files whose most frequent tokens extend the subset (`--coverage`).
    #[arg(long, value_name = "FILE")]
    corpus: Vec<PathBuf>,
    /// With `--corpus`: the share of its token occurrences the added tokens cover (default 0.99).
    #[arg(long, default_value = "0.99")]
    coverage: f64,
    /// An existing draft vocabulary to extend (upstream's int32 id list); its ids keep their order.
    #[arg(long, value_name = "FILE")]
    base: Option<PathBuf>,
    /// Print what the subset holds without writing anything.
    #[arg(long)]
    stats: bool,
}

fn assets(a: &AssetsArgs) -> Result<(), CliError> {
    let set = strata_gguf::GgufSet::open(&a.model)?;
    set.check_complete()?;
    let tok = strata_tok::Tokenizer::from_gguf(&set)?;
    let base = match &a.base {
        Some(p) => strata_tok::DraftVocab::from_bytes(&std::fs::read(p)?)?,
        None => strata_tok::DraftVocab::default(),
    };
    let texts: Vec<String> = a
        .corpus
        .iter()
        .map(|p| std::fs::read_to_string(p).map_err(CliError::Io))
        .collect::<Result<_, _>>()?;
    let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    let mut scripts = Vec::new();
    if let Some(list) = &a.add {
        for name in list.split(',').filter(|s| !s.trim().is_empty()) {
            scripts.extend(strata_tok::Script::parse(name.trim())?);
        }
    }
    let vocab = strata_tok::DraftVocab::from_tokenizer(&tok, &base, &scripts, &refs, a.coverage)?;
    println!(
        "draft vocab: {} ids ({} base, {} added) of a {} vocabulary",
        vocab.len(),
        base.len(),
        vocab.len() - base.len(),
        tok.vocab_size()
    );
    if a.stats {
        return Ok(());
    }
    std::fs::create_dir_all(&a.out)?;
    let path = a.out.join("draft_vocab.bin");
    std::fs::write(&path, vocab.to_bytes())?;
    println!("wrote {}", path.display());
    // the expert-profile skeleton (S08's format): every (layer, expert) ranked in index order, which the adaptive tier
    // reorders from its own counts (`expert_profile_save`)
    let arch = set.get_str("general.architecture").unwrap_or_default();
    let layers = set.get_u64(&format!("{arch}.block_count"));
    let experts = set.get_u64(&format!("{arch}.expert_count"));
    if let (Some(nl), Some(ne)) = (layers, experts) {
        let n = (nl * ne) as usize;
        let counts = vec![1u64; n];
        let profile =
            strata_engine::expert_plan::Profile::from_counts(nl as u32, ne as u32, 0, &counts);
        let path = a.out.join("expert-profile.bin");
        std::fs::write(&path, profile.to_bytes())?;
        println!(
            "wrote {} ({} layers x {} experts, every pair ranked in index order)",
            path.display(),
            nl,
            ne
        );
    } else {
        println!("no expert-profile.bin: {} has no expert_count", arch);
    }
    Ok(())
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

fn generate(
    path: &std::path::Path,
    prompt: &str,
    chat: bool,
    n: usize,
    params: SamplerParams,
    rope: &RopeFlags,
    verbose: bool,
) -> Result<(), CliError> {
    use std::sync::atomic::AtomicBool;
    use strata_server::engine::{Engine, GenRequest};
    let rope_args = rope.args(None)?;
    let engine = strata_server::cpu::CpuEngine::open_lazy(path, "model", 1 << 20)?
        .with_rope_scaling(rope_args);
    Engine::load(&engine).map_err(|e| CliError::Engine(e.to_string()))?;
    let tok = engine.tokenizer();
    let text = if chat {
        let mut ctx = serde_json::json!({"messages": [{"role": "user", "content": prompt}], "tools": null, "add_generation_prompt": true});
        strata_server::template_special_vars(tok, &mut ctx);
        engine.chat_template().render(&ctx)?
    } else {
        prompt.to_owned()
    };
    // the same prompt tokenization as the server (S02-R044): one BOS when the model adds one
    let ids = strata_server::encode_prompt(tok, &text, &[])?;
    if verbose {
        eprintln!("prompt tokens ({}): {ids:?}", ids.len());
    }
    let start = Instant::now();
    let mut first = None;
    let mut detok = tok.detokenizer();
    let mut out = std::io::stdout();
    let req = GenRequest {
        ids: ids.clone(),
        max_new: n,
        sampling: params,
        progress: Default::default(),
        prefill: Default::default(),
        pin: None,
        checkpoint: true,
    };
    let cancel = AtomicBool::new(false);
    let mut produced = 0usize;
    // the same one-space strip as the server, so `generate` prints what a client receives (S02-O7)
    let mut reply_start = strata_server::reply::ReplyStart::new();
    let stats = engine
        .generate(&req, &cancel, &mut |id| {
            first.get_or_insert_with(|| start.elapsed());
            produced += 1;
            if let Ok(t) = detok.push(tok, id) {
                let t = reply_start.first_text(t);
                let _ = write!(out, "{t}");
                let _ = out.flush();
            }
        })
        .map_err(|e| CliError::Engine(e.to_string()))?;
    writeln!(out, "{}", detok.finish())?;
    if verbose {
        let total = start.elapsed();
        let ttft = first.unwrap_or(total);
        let rate = if produced > 1 {
            (produced - 1) as f64 / (total - ttft).as_secs_f64()
        } else {
            0.0
        };
        eprintln!(
            "{} prompt tokens, first token after {ttft:.2?}, {produced} generated ({:?}), {rate:.2} tok/s after the first",
            ids.len(),
            stats.finish
        );
    }
    Ok(())
}

/// `human` or `json` (the `--output` values of the S14 commands that have both).
fn wants_json(text: &str) -> Result<bool, CliError> {
    match text {
        "human" => Ok(false),
        "json" => Ok(true),
        _ => Err(CliError::Usage("--output must be human or json".into())),
    }
}

/// `strata bench` (spec S14-R019..R023): times the reference CPU engine in-process.
fn bench_cmd(a: &BenchArgs) -> Result<(), CliError> {
    use strata_cli::bench::{Plan, Settings};
    use strata_engine::attention::KvFormat;
    use strata_server::cpu::{CpuEngine, parse_prefill};
    use strata_server::device::{Choice, DeviceKind, DeviceRequest, Probe};
    use strata_server::engine::Engine;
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
    if a.kv_resident == Some(0) {
        return Err(CliError::Usage(
            "--kv-resident must be at least 1 cell".into(),
        ));
    }
    if a.vram_budget_mib.is_some() && device == DeviceKind::Cpu {
        return Err(CliError::Usage(
            "--vram-budget-mib: a device budget; the CPU reference engine uses no VRAM. Pass --device gpu, hip or auto"
                .into(),
        ));
    }
    if a.kv_resident.is_some() && device == DeviceKind::Cpu {
        return Err(CliError::Usage(
            "--kv-resident: the KV residency window is device-only (S07-R005); the CPU reference engine has none, \
             so bench cannot time it on the CPU. Pass --device gpu, hip or auto"
                .into(),
        ));
    }
    let plan = Plan {
        prompt_tokens: a.prompt_tokens,
        gen_tokens: a.gen_tokens,
        reps: a.reps,
    };
    plan.validate().map_err(CliError::Usage)?;
    let ctx = a
        .context
        .unwrap_or(plan.prompt_tokens + plan.gen_tokens + 16);
    if ctx < plan.prompt_tokens + plan.gen_tokens {
        return Err(CliError::Usage(format!(
            "--context {ctx} is shorter than the prompt and the generation together ({} tokens)",
            plan.prompt_tokens + plan.gen_tokens
        )));
    }
    let prefill_text = a.prefill.clone().unwrap_or_else(|| "auto".into());
    let prefill =
        parse_prefill(&prefill_text).map_err(|e| CliError::Usage(format!("--prefill: {e}")))?;
    let kv_text = a.kv.clone().unwrap_or_else(|| "f32".into());
    let kv = KvFormat::parse(&kv_text).map_err(|e| CliError::Usage(format!("--kv: {e}")))?;
    let threads =
        strata_cli::cpuset::apply(a.cpu_set.as_deref(), a.threads).map_err(CliError::Usage)?;
    if let Some(n) = threads {
        strata_engine::threads::init_global_pool(n).map_err(CliError::Usage)?;
    }
    let draft_len = a.lookup_draft.unwrap_or(if a.mtp.is_some() {
        DEFAULT_MTP_DRAFT
    } else {
        0
    });
    let started = Instant::now();
    // the device engine first when one was asked for (S19-R068/R069, as `serve`); its load is part of load_s
    let choice = if device == DeviceKind::Cpu {
        None
    } else {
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
            expert_cache_mib: None,
            kv_resident: a.kv_resident,
            expert_adapt_every: None,
            expert_adapt_max_swaps: None,
            expert_profile_save: None,
            expert_profile_save_every: None,
            expert_profile: None,
            expert_segment_mib: None,
            mtp_draft_vocab: a.mtp_draft_vocab.as_deref(),
            spec_adaptive: false,
            mtp_tuning: Default::default(),
            before_load: &[],
        };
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
        Some(Choice::Device { engine, summary }) => (
            engine,
            device.name().to_owned(),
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
                Some(Choice::Cpu { reason: Some(r) }) => {
                    let window = if a.kv_resident.is_some() {
                        "; the KV window was not applied"
                    } else {
                        ""
                    };
                    Some(format!(
                        "--device {} used the CPU engine: {r}{window}",
                        device.name()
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

/// `strata bench --url` (spec S14-R026): times a running server over HTTP. The in-process engine flags have no meaning
/// against a server, whose own settings decide them, so they are refused rather than ignored.
fn bench_url_cmd(a: &BenchArgs, url: &str, json: bool) -> Result<(), CliError> {
    use strata_cli::bench::Plan;
    let given: Vec<&str> = [
        ("--context", a.context.is_some()),
        ("--threads", a.threads.is_some()),
        ("--prefill", a.prefill.is_some()),
        ("--kv", a.kv.is_some()),
        ("--kv-resident", a.kv_resident.is_some()),
        ("--device", a.device.is_some()),
        ("--lookup-draft", a.lookup_draft.is_some()),
        ("--mtp", a.mtp.is_some()),
        ("--mtp-draft-vocab", a.mtp_draft_vocab.is_some()),
    ]
    .into_iter()
    .filter(|(_, given)| *given)
    .map(|(name, _)| name)
    .collect();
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

/// `strata tune` (spec S14-R024): one child `strata bench` per candidate; nothing is written.
fn tune_cmd(a: &TuneArgs) -> Result<(), CliError> {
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
    if a.vram_budget_mib.is_some() && devices.iter().all(|d| d == "cpu") {
        return Err(CliError::Usage(
            "--vram-budget-mib needs a device other than cpu: pass --device gpu, hip or auto with it".into(),
        ));
    }
    let cands = tune::candidates(&threads, &prefill, &devices, &kv);
    if cands.is_empty() {
        return Err(CliError::Usage(
            "--kv-resident needs a device other than cpu: pass --device gpu, hip or auto with it"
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
                a.vram_budget_mib
                    .filter(|_| c.device != "cpu")
                    .into_iter()
                    .flat_map(|n| ["--vram-budget-mib".to_owned(), n.to_string()]),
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

/// Removes its directory when dropped (the unpacked release of `strata update`).
struct ScratchDir(PathBuf);

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `strata update` (spec S14-R025): status only without a tarball; otherwise the checked plan, and with `--yes` the
/// install (refused while a launch runs).
fn update_cmd(a: &UpdateArgs) -> Result<(), CliError> {
    use strata_cli::update;
    let json = wants_json(&a.output)?;
    let exe = std::env::current_exe()?;
    let prefix = a
        .prefix
        .clone()
        .or_else(|| update::default_prefix(&exe))
        .ok_or_else(|| CliError::Usage("cannot tell the install prefix: pass --prefix".into()))?;
    let state_dir = strata_cli::launch::default_state_dir(&|k| std::env::var(k).ok());
    let live = update::live_launches(&state_dir);
    let tarball = match (&a.from, &a.dist) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(d)) => Some(
            update::newest_tarball(d)
                .map_err(CliError::Engine)?
                .ok_or_else(|| {
                    CliError::Engine(format!("no strata-*-linux.tar.gz in {}", d.display()))
                })?,
        ),
        (None, None) => None,
    };
    let Some(tarball) = tarball else {
        let installed = update::installed_version(&prefix);
        let v = serde_json::json!({
            "ok": true,
            "running": env!("CARGO_PKG_VERSION"),
            "installed": installed,
            "binary": exe.display().to_string(),
            "prefix": prefix.display().to_string(),
            "live_launches": live,
            "release": null,
            "applied": false,
        });
        if json {
            println!("{v}");
        } else {
            println!(
                "strata {} at {} (crate version; the release version is in its RELEASE.md)\ninstalled release at {}: {}\n\
                 install prefix {}\nlive launches: {}\nno release given: pass --dist DIR or --from PATH \
                 (this build has no network release feed)",
                env!("CARGO_PKG_VERSION"),
                exe.display(),
                prefix.display(),
                installed.as_deref().unwrap_or("none recorded"),
                prefix.display(),
                if live.is_empty() {
                    "none".into()
                } else {
                    live.join(", ")
                }
            );
        }
        return Ok(());
    };
    let scratch =
        ScratchDir(std::env::temp_dir().join(format!("strata-update-{}", std::process::id())));
    std::fs::create_dir_all(&scratch.0)?;
    let release = update::extract(&tarball, &scratch.0).map_err(CliError::Engine)?;
    let checked = update::verify_sums(&release).map_err(CliError::Engine)?;
    let name = update::release_name(&release);
    let release_v = update::release_version(&release).map_err(CliError::Engine)?;
    let installed = update::installed_version(&prefix);
    let note = update::check_change(installed.as_deref(), &release_v, a.force)
        .map_err(CliError::Engine)?;
    let steps = update::plan(&release, &prefix);
    let targets: Vec<String> = steps.iter().map(|s| s.dst.display().to_string()).collect();
    let version_text = format!(
        "installed {} -> release {release_v}{}",
        installed.as_deref().unwrap_or("(none recorded)"),
        note.as_ref().map_or(String::new(), |n| format!(" ({n})"))
    );
    if !a.yes {
        if json {
            println!(
                "{}",
                serde_json::json!({"ok": true, "release": name, "release_version": release_v, "installed": installed, "note": note, "checked": checked, "prefix": prefix.display().to_string(), "targets": targets, "live_launches": live, "applied": false})
            );
        } else {
            println!(
                "release {name}: {checked} files match SHA256SUMS\n{version_text}\nwould install into {}:\n  {}\nlive launches: {}\nnot installed: run again with --yes",
                prefix.display(),
                targets.join("\n  "),
                if live.is_empty() {
                    "none".into()
                } else {
                    live.join(", ")
                }
            );
        }
        return Ok(());
    }
    if !live.is_empty() {
        return Err(CliError::Engine(format!(
            "refusing to install: a strata launch is running ({}); stop it first with `strata launch --stop`",
            live.join(", ")
        )));
    }
    for step in &steps {
        update::apply_step(step, step.dst.ends_with("bin/strata")).map_err(CliError::Engine)?;
    }
    if json {
        println!(
            "{}",
            serde_json::json!({"ok": true, "release": name, "release_version": release_v, "previous": installed, "note": note, "checked": checked, "installed": targets, "applied": true})
        );
    } else {
        println!(
            "installed release {name} ({checked} files checked; {version_text}):\n  {}\nthe previous binary is kept as {}.bak; a running server keeps the old binary until it restarts",
            targets.join("\n  "),
            prefix.join("bin/strata").display()
        );
    }
    Ok(())
}

/// `strata mcp`: the MCP stdio server for the user's AI assistant (spec S22). It never prints to stdout itself;
/// stdout is the protocol stream.
fn mcp(
    state_dir: Option<PathBuf>,
    models_dir: Option<PathBuf>,
    catalog: Option<PathBuf>,
) -> Result<(), CliError> {
    let opts = strata_cli::mcp_server::Options {
        state_dir: state_dir
            .unwrap_or_else(|| strata_cli::launch::default_state_dir(&|k| std::env::var(k).ok())),
        models_dir,
        catalog,
    };
    strata_cli::mcp_server::run(opts)?;
    Ok(())
}

#[allow(unsafe_code)] // pre_exec(setsid) for the detached server; see the SAFETY comment inside
fn launch(a: &LaunchArgs) -> Result<(), CliError> {
    use strata_cli::launch::{
        Access, Decision, Wanted, decide, default_state_dir, health_ok, mask_key, resolve_network,
    };
    use strata_cli::runstate::{Lock, RunState, is_alive, read_all, stop};
    if let Some(p) = &a.prefill {
        strata_server::cpu::parse_prefill(p).map_err(CliError::Usage)?;
    }
    if let Some(d) = &a.device {
        strata_server::device::DeviceKind::parse(d)
            .map_err(|e| CliError::Usage(format!("--device: {e}")))?;
    }
    let json_out = match a.output.as_str() {
        "human" => false,
        "json" => true,
        _ => return Err(CliError::Usage("--output must be human or json".into())),
    };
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
    let context = match &a.context {
        Some(c) => strata_cli::launch::parse_context(c).map_err(CliError::Usage)?,
        None => pv.and_then(|p| p.context).unwrap_or(8192),
    };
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
        let r = running.iter().find(|r| r.port == port).or(running.first());
        return match r.and_then(|r| r.api_key.as_deref()) {
            Some(k) => {
                say(k.to_owned(), serde_json::json!({"ok": true, "key": k}));
                Ok(())
            }
            None => Err(CliError::Engine("no running server with an API key".into())),
        };
    }
    if a.stop {
        let stopped = stop(&dir, a.port, std::time::Duration::from_secs(20))?;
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
    let want = Wanted {
        port,
        model: model.clone(),
        context,
        access,
    };
    let net = resolve_network(
        access,
        a.api_key
            .clone()
            .or_else(|| std::env::var("STRATA_API_KEY").ok()),
        a.no_api_key,
        a.new_key,
    );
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
            let r = existing.expect("running");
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
    let mut child = cmd.spawn()?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(900);
    loop {
        if health_ok(&net.host, port) {
            break;
        }
        if let Some(st) = child.try_wait()? {
            let tail = std::fs::read_to_string(dir.join(format!("launch-{}.log", port)))
                .unwrap_or_default();
            let last = tail.lines().last().unwrap_or("").to_owned();
            return Err(CliError::Engine(format!(
                "the server stopped at start ({st}): {last}"
            )));
        }
        if std::time::Instant::now() > deadline {
            let _ = child.kill();
            return Err(CliError::Engine(
                "the server did not answer within 15 minutes; see the launch log".into(),
            ));
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    let state = RunState {
        pid: child.id(),
        port,
        host: net.host.clone(),
        access: access.name().into(),
        model: model.display().to_string(),
        context,
        api_key: net.api_key.clone(),
        started_at: now,
    };
    state.write(&dir)?;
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

fn connect(a: &ConnectArgs) -> Result<(), CliError> {
    use strata_cli::connect::{App, Target, existing, render, write_files};
    let json = match a.output.as_str() {
        "human" => false,
        "json" => true,
        _ => return Err(CliError::Usage("--output must be human or json".into())),
    };
    let Some(name) = &a.app else {
        if json {
            let apps: Vec<_> = App::ALL
                .iter()
                .map(|x| serde_json::json!({"app": x.name(), "about": x.about()}))
                .collect();
            println!("{}", serde_json::json!({"ok": true, "apps": apps}));
        } else {
            for x in App::ALL {
                println!("{:<12} {}", x.name(), x.about());
            }
        }
        return Ok(());
    };
    let app = App::parse(name).map_err(CliError::Usage)?;
    if app.is_print_only() && (a.write || a.check) {
        let flag = if a.check { "--check" } else { "--write" };
        return Err(CliError::Usage(format!(
            "connect {} {flag} is not implemented: upstream does not say where {} keeps its settings; use plain connect to print",
            app.name(),
            app.name()
        )));
    }
    let key =
        match (&a.key, &a.key_env) {
            (Some(k), _) => Some(k.clone()),
            (None, Some(var)) => Some(std::env::var(var).map_err(|_| {
                CliError::Usage(format!("--key-env: the variable {var} is not set"))
            })?),
            (None, None) => None,
        };
    let t = Target {
        url: a.url.clone(),
        key,
        model: a.model.clone(),
        context: a.context,
    };
    if a.check {
        let report =
            strata_cli::connect::check(app, &t, std::time::Duration::from_secs(a.check_timeout));
        if json {
            println!("{}", serde_json::to_string(&report).unwrap_or_default());
        } else {
            for c in &report.checks {
                println!(
                    "{} {:<9} {:>6.1}s  {}",
                    if c.ok { "ok  " } else { "FAIL" },
                    c.name,
                    c.seconds,
                    c.detail
                );
            }
        }
        return match report.error {
            None => Ok(()),
            Some(e) => Err(CliError::Engine(e)),
        };
    }
    let r = render(app, &t, a.show_key); // what is printed: masked unless --show-key
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or_else(|| CliError::Usage("HOME is not set".into()))?;
    let mut backups = Vec::new();
    if a.write {
        if r.files.is_empty() {
            return Err(CliError::Usage(format!(
                "{} has no config file to write; set the environment variables instead",
                app.name()
            )));
        }
        let found = existing(&r, &home);
        if !found.is_empty() && !a.yes {
            use std::io::{BufRead, Write};
            eprint!(
                "{} already exists. Replace it (a .bak copy is kept)? [y/N] ",
                found[0].display()
            );
            std::io::stderr().flush().ok();
            let mut line = String::new();
            std::io::stdin().lock().read_line(&mut line)?;
            if !line.trim().eq_ignore_ascii_case("y") {
                return Err(CliError::Usage("nothing written".into()));
            }
        }
        // the file itself carries the real key
        backups = write_files(&render(app, &t, true), &home, true)
            .map_err(|e| CliError::Usage(e.to_string()))?;
    }
    if json {
        let files: Vec<_> = r
            .files
            .iter()
            .map(|f| serde_json::json!({"path": home.join(&f.path), "content": f.content}))
            .collect();
        let env: serde_json::Map<String, serde_json::Value> = r
            .env
            .iter()
            .map(|(k, v)| (k.clone(), v.clone().into()))
            .collect();
        println!(
            "{}",
            serde_json::json!({"ok": true, "app": app.name(), "written": a.write, "backups": backups, "files": files, "env": env, "notes": r.notes})
        );
        return Ok(());
    }
    for f in &r.files {
        println!(
            "# {}{}",
            home.join(&f.path).display(),
            if a.write { " (written)" } else { "" }
        );
        println!("{}", f.content.trim_end());
        println!();
    }
    for (k, v) in &r.env {
        println!("export {k}={v}");
    }
    for b in &backups {
        println!("# previous file kept as {}", b.display());
    }
    for n in &r.notes {
        println!("# note: {n}");
    }
    Ok(())
}

fn doctor(model: Option<&std::path::Path>, port: u16, output: &str) -> Result<(), CliError> {
    if output != "human" && output != "json" {
        return Err(CliError::Usage("--output must be human or json".into()));
    }
    let models: Vec<(String, u64)> = match model {
        Some(p) => {
            // a split model counts every shard
            let dir = p
                .parent()
                .map(std::path::Path::to_path_buf)
                .unwrap_or_default();
            let size = strata_cli::models::list(&[dir])
                .iter()
                .find(|m| m["path"].as_str().map(std::path::Path::new) == Some(p))
                .and_then(|m| m["size_bytes"].as_u64());
            vec![(
                p.display().to_string(),
                size.map_or_else(|| std::fs::metadata(p).map(|m| m.len()), Ok)?,
            )]
        }
        None => {
            let dirs = strata_cli::models::search_dirs(None, &[], &|k| std::env::var(k).ok());
            strata_cli::models::list(&dirs)
                .iter()
                .filter_map(|m| Some((m["path"].as_str()?.to_owned(), m["size_bytes"].as_u64()?)))
                .collect()
        }
    };
    let report = strata_cli::doctor::inspect(&models, Some(port));
    if output == "json" {
        println!("{}", strata_cli::doctor::to_json(&report));
    } else {
        print!("{}", strata_cli::doctor::render_human(&report));
    }
    Ok(())
}

fn config_import(file: &std::path::Path, output: Option<&std::path::Path>) -> Result<(), CliError> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let text = std::fs::read_to_string(file)?;
    let imported = strata_config::import::from_upstream_json(&text)?;
    for w in &imported.warnings {
        eprintln!("note: {w}");
    }
    match output {
        None => print!("{}", imported.toml),
        Some(p) => {
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(p)
                .map_err(|e| {
                    CliError::Usage(format!("{}: {e} (will not overwrite)", p.display()))
                })?;
            f.write_all(imported.toml.as_bytes())?;
            f.sync_all()?;
            eprintln!("wrote {}", p.display());
        }
    }
    Ok(())
}

fn load_catalog(
    path: Option<&std::path::Path>,
) -> Result<Vec<strata_cli::catalog::Entry>, CliError> {
    let explicit = path.is_some();
    let path = match path {
        Some(p) => Some(p.to_path_buf()),
        None => strata_cli::catalog::default_path(&|k| std::env::var(k).ok()),
    };
    match path {
        Some(p) => {
            strata_cli::catalog::load(&p, explicit).map_err(|e| CliError::Usage(e.to_string()))
        }
        None => Ok(Vec::new()),
    }
}

fn models_catalog(path: Option<&std::path::Path>, output: &str) -> Result<(), CliError> {
    if output != "human" && output != "json" {
        return Err(CliError::Usage("--output must be human or json".into()));
    }
    let entries = load_catalog(path)?;
    if output == "json" {
        println!("{}", serde_json::json!({"ok": true, "models": entries}));
    } else if entries.is_empty() {
        println!(
            "The catalog is empty. Add [[model]] entries to ~/.config/strata/catalog.toml (see `strata models pull --help`), or pull a URL directly."
        );
    } else {
        for e in &entries {
            println!(
                "{:<28} {:<10} {:>9}  {}",
                e.name,
                e.arch.as_deref().unwrap_or("-"),
                e.size_bytes
                    .map_or("-".to_owned(), |b| format!("{} MiB", b >> 20)),
                e.license.as_deref().unwrap_or("license not stated")
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)] // one parameter per command-line flag
fn models_pull(
    target: &str,
    catalog: Option<&std::path::Path>,
    dir: Option<&std::path::Path>,
    name: Option<&str>,
    sha256: Option<&str>,
    reserve_gb: u64,
    output: &str,
) -> Result<(), CliError> {
    if output != "human" && output != "json" {
        return Err(CliError::Usage("--output must be human or json".into()));
    }
    let mut licenses = Vec::new();
    let (url, name, sha256, expected_size) = if target.starts_with("http://")
        || target.starts_with("https://")
    {
        (
            target.to_owned(),
            name.map(str::to_owned),
            sha256.map(str::to_owned),
            None,
        )
    } else {
        let entries = load_catalog(catalog)?;
        let e = strata_cli::catalog::find(&entries, target).ok_or_else(|| {
            CliError::Usage(format!(
                "{target:?} is not an address and not in the catalog ({}); see `strata models catalog`",
                if entries.is_empty() {
                    "the catalog is empty".to_owned()
                } else {
                    entries.iter().map(|e| e.name.as_str()).collect::<Vec<_>>().join(", ")
                }
            ))
        })?;
        licenses = strata_cli::catalog::license_lines(e);
        (
            e.url.clone(),
            name.map(str::to_owned).or_else(|| e.file.clone()),
            sha256.map(str::to_owned).or_else(|| e.sha256.clone()),
            e.size_bytes,
        )
    };
    let (url, name, sha256) = (url.as_str(), name.as_deref(), sha256.as_deref());
    if output == "human" {
        for l in &licenses {
            println!("{l}");
        }
    }
    let dir = match dir {
        Some(d) => d.to_path_buf(),
        None => strata_cli::models::search_dirs(None, &[], &|k| std::env::var(k).ok())
            .into_iter()
            .next()
            .ok_or_else(|| CliError::Usage("no directory to download into: pass --dir".into()))?,
    };
    let human = output == "human";
    let mut last_pct = u64::MAX;
    let path = strata_cli::download::pull(
        &strata_cli::download::Pull {
            url,
            dir: &dir,
            file_name: name,
            sha256,
            reserve_bytes: reserve_gb << 30,
            expected_size,
        },
        &mut |done, total| {
            if let (true, Some(t)) = (human, total.filter(|t| *t > 0)) {
                let pct = done * 100 / t;
                if pct != last_pct {
                    last_pct = pct;
                    eprint!("\r{pct:>3}%  {} / {} MiB", done >> 20, t >> 20);
                }
            }
        },
    )
    .map_err(|e| match e {
        strata_cli::download::DownloadError::BadUrl(_)
        | strata_cli::download::DownloadError::BadName(_) => CliError::Usage(e.to_string()),
        other => CliError::Engine(other.to_string()),
    })?;
    if human {
        eprintln!();
        println!("downloaded {}", path.display());
    } else {
        println!(
            "{}",
            serde_json::json!({"ok": true, "path": path, "licenses": licenses})
        );
    }
    Ok(())
}

fn models_list(
    dirs: &[PathBuf],
    install_dir: Option<&std::path::Path>,
    output: &str,
) -> Result<(), CliError> {
    if output != "human" && output != "json" {
        return Err(CliError::Usage("--output must be human or json".into()));
    }
    let search = strata_cli::models::search_dirs(install_dir, dirs, &|k| std::env::var(k).ok());
    let found = strata_cli::models::list(&search);
    if output == "json" {
        println!("{}", serde_json::json!({"ok": true, "models": found}));
    } else {
        print!("{}", strata_cli::models::render_human(&found));
    }
    Ok(())
}

/// Free device memory the device engine keeps free when config `device.vram_reserve_mib` is unset (spec S19-R071).
const DEFAULT_VRAM_RESERVE_MIB: u64 = 700;

#[allow(clippy::too_many_arguments)] // one parameter per command-line flag
fn serve(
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
    // MCP servers are validated here, before the engine loads (spec S12g-R003, S13-R003); the hub itself starts inside
    // the runtime below (spec S12g-R005).
    let mcp_settings = {
        let empty = strata_config::Config::default();
        let base = cfg.unwrap_or(&empty);
        strata_server::mcp::McpSettings::from_config(base, mcp_config).map_err(CliError::Config)?
    };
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
    let name = name.or_else(|| cfg.and_then(|c| c.model.name.clone()));
    let api_key = match (api_key, cfg) {
        (Some(k), _) => Some(k),
        (None, Some(c)) => c.server.resolve_api_key(|n| std::env::var(n).ok())?,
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
    // the prompt-cache checkpoints and snapshot count (spec S10-R005/R011), the upstream engine's options: the config
    // file, and for the message boundary the upstream switch `STRATA_CACHE_MESSAGE_BOUNDARY` over it (S13-R007)
    let mut prompt_cache = strata_server::prompt_cache::Schedule::default();
    if let Some(n) = cfg.and_then(|c| c.model.prompt_cache_every) {
        prompt_cache.every = n as usize;
    }
    if let Some(n) = cfg.and_then(|c| c.model.prompt_cache_root) {
        prompt_cache.root = n as usize;
    }
    if let Some(b) = cfg.and_then(|c| c.model.prompt_cache_tail) {
        prompt_cache.tail = b;
    }
    prompt_cache.message_boundary =
        match strata_config::env::get("STRATA_CACHE_MESSAGE_BOUNDARY", &|n| std::env::var(n).ok())?
        {
            Some(v) => strata_config::env::parse_switch("STRATA_CACHE_MESSAGE_BOUNDARY", &v)?,
            None => cfg.is_some_and(|c| c.model.cache_message_boundary.unwrap_or(false)),
        };
    let prompt_cache_entries = cfg
        .and_then(|c| c.model.prompt_cache)
        .map_or(strata_server::cpu::DEFAULT_PROMPT_CACHE, |n| n as usize);
    let prompt_cache_bytes = cfg
        .and_then(|c| c.model.prompt_cache_mib)
        .map_or(strata_server::cpu::DEFAULT_PROMPT_CACHE_MIB, |n| n as usize)
        << 20;
    // command line > environment > config file > off (spec S05-R010)
    let gumbel = if gumbel {
        true
    } else {
        match strata_config::env::get("STRATA_SPEC_GUMBEL", &|n| std::env::var(n).ok())? {
            Some(v) => strata_config::env::parse_switch("STRATA_SPEC_GUMBEL", &v)?,
            None => cfg.is_some_and(|c| c.sampling.gumbel),
        }
    };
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
    // the worker threads: the flag, else the config, else one per logical CPU (spec S13-R010). Set before any parallel
    // work, because rayon fixes its global pool at first use.
    let threads = threads.or_else(|| cfg.and_then(|c| c.model.threads).map(|n| n as usize));
    let cpu_set = cpu_set
        .map(str::to_owned)
        .or_else(|| cfg.and_then(|c| c.model.cpu_set.clone()));
    let threads =
        strata_cli::cpuset::apply(cpu_set.as_deref(), threads).map_err(CliError::Usage)?;
    if let Some(n) = threads {
        strata_engine::threads::init_global_pool(n).map_err(CliError::Usage)?;
    }
    // the draft length: the flag, else the config, else 3 with an MTP file and 0 (off) without one
    let draft_len = lookup_draft
        .or_else(|| cfg.and_then(|c| c.model.lookup_draft).map(|n| n as usize))
        .unwrap_or(if mtp.is_some() { DEFAULT_MTP_DRAFT } else { 0 });
    // the acceptance rule of sampled drafts (spec S06-R020/R021, S13-R011): the upstream environment switches take
    // precedence (`STRATA_SPEC_PROB` over `STRATA_SPEC_COUPLED`), then config `speculation.accept`, exact by default
    let from_config = match cfg.and_then(|c| c.speculation.accept.as_deref()) {
        Some("probabilistic") => strata_engine::speculate::DraftAccept::Prob,
        Some("coupled") => strata_engine::speculate::DraftAccept::Coupled,
        _ => strata_engine::speculate::DraftAccept::Exact,
    };
    let spec_switch = |name: &str| -> Result<bool, CliError> {
        match strata_config::env::get(name, &|n| std::env::var(n).ok())? {
            Some(v) => Ok(strata_config::env::parse_switch(name, &v)?),
            None => Ok(false),
        }
    };
    let accept = if spec_switch("STRATA_SPEC_PROB")? {
        strata_engine::speculate::DraftAccept::Prob
    } else if spec_switch("STRATA_SPEC_COUPLED")? {
        strata_engine::speculate::DraftAccept::Coupled
    } else {
        from_config
    };
    // S06 Part B: the adaptive MTP draft length, config only (`speculation.adaptive`), off by default
    let spec_adaptive = cfg.and_then(|c| c.speculation.adaptive).unwrap_or(false);
    // S06 Part B's tuning switches, ported from upstream: `--spec-min-p` (the draft-chain probability floor) and the
    // `STRATA_SPEC_MIN_TEMP` / `STRATA_SPEC_PROB_GATE` / `STRATA_SPEC_PROB_DT` variables. All draft-only.
    let spec_min_p = spec_min_p
        .or_else(|| cfg.and_then(|c| c.speculation.min_p))
        .unwrap_or(0.0);
    if !(0.0..=1.0).contains(&spec_min_p) {
        return Err(CliError::Usage(format!(
            "--spec-min-p {spec_min_p}: give a probability in 0..=1 (0 turns the gate off)"
        )));
    }
    let spec_number = |name: &str, default: f32| -> Result<f32, CliError> {
        match strata_config::env::get(name, &|n| std::env::var(n).ok())? {
            Some(v) => Ok(strata_config::env::parse_f32(name, &v)?),
            None => Ok(default),
        }
    };
    let min_temp = spec_number("STRATA_SPEC_MIN_TEMP", 0.0)?.max(0.0);
    let draft_temp_scale = {
        let v = spec_number("STRATA_SPEC_PROB_DT", 1.0)?;
        if v > 0.0 { v } else { 1.0 }
    };
    let prob_gate_top =
        strata_config::env::get("STRATA_SPEC_PROB_GATE", &|n| std::env::var(n).ok())?
            .is_some_and(|v| v.trim() == "top");
    let mtp_tuning = strata_engine::mtp::MtpTuning {
        min_p: spec_min_p as f32,
        min_temp,
        prob_gate_top,
        draft_temp_scale,
    };
    // the engine: `--device` > config `device.kind` > cpu (spec S19-R068); the choice and its reason (S19-R069)
    let kind = match (device, cfg.and_then(|c| c.device.kind.as_deref())) {
        (Some(text), _) => strata_server::device::DeviceKind::parse(text)
            .map_err(|e| CliError::Usage(format!("--device: {e}")))?,
        (None, Some(text)) => {
            strata_server::device::DeviceKind::parse(text).map_err(CliError::Usage)?
        }
        (None, None) => strata_server::device::DeviceKind::Cpu,
    };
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
    let choice = strata_server::device::choose(
        &strata_server::device::DeviceRequest {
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
            mtp_draft_vocab: mtp_draft_vocab.as_deref(),
            spec_adaptive,
            mtp_tuning,
            before_load: &hook,
        },
        strata_server::device::Probe::Real,
    )
    .map_err(|r| CliError::Engine(format!("--device {}: {r}", kind.name())))?;
    let engine: std::sync::Arc<dyn strata_server::engine::Engine> = match choice {
        strata_server::device::Choice::Device { engine, summary } => {
            tracing::info!(target: "strata::device", device = kind.name(), "{summary}");
            engine
        }
        strata_server::device::Choice::Cpu { reason } => {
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
            server_cfg.engine_silence =
                (secs > 0.0).then(|| std::time::Duration::from_secs_f64(secs));
        }
        server_cfg.tool_call_recovery = c.server.tool_call_recovery;
        server_cfg.codex_thread_titles = c.server.codex_thread_titles;
        server_cfg.api_monitor = c.server.api_monitor;
        server_cfg.request_log = strata_server::request_log::RequestLogConfig::from_config(c);
        server_cfg.idle_unload = c
            .lifecycle
            .idle_unload_s
            .filter(|s| *s > 0.0)
            .map(std::time::Duration::from_secs_f64);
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
