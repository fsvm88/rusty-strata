//! `strata`: command line entry point (spec S14). Currently provides the developer command `generate`;
//! `launch`, `connect`, `models` and the server follow.

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use strata_engine::sampler::SamplerParams;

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

#[derive(Subcommand)]
enum Cmd {
    /// Serve the OpenAI-compatible API (reference CPU engine).
    Serve {
        /// TOML config file (command-line options override it).
        #[arg(long)]
        config: Option<PathBuf>,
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
    },
    /// Find and describe GGUF models on disk.
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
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
        /// Print token ids and timings to stderr.
        #[arg(long)]
        verbose: bool,
    },
}

#[derive(Debug, thiserror::Error)]
enum CliError {
    #[error(transparent)]
    Gguf(#[from] strata_gguf::GgufError),
    #[error(transparent)]
    Tok(#[from] strata_tok::TokError),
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
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Serve {
            config,
            model,
            host,
            port,
            context,
            name,
            api_key,
        } => serve(config.as_deref(), model, host, port, context, name, api_key),
        Cmd::Models {
            cmd:
                ModelsCmd::List {
                    dirs,
                    install_dir,
                    output,
                },
        } => models_list(&dirs, install_dir.as_deref(), &output),
        Cmd::Generate {
            model,
            prompt,
            chat,
            n,
            temperature,
            top_k,
            top_p,
            seed,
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
            verbose,
        ),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn generate(
    path: &std::path::Path,
    prompt: &str,
    chat: bool,
    n: usize,
    params: SamplerParams,
    verbose: bool,
) -> Result<(), CliError> {
    use std::sync::atomic::AtomicBool;
    use strata_server::engine::{Engine, GenRequest};
    let engine = strata_server::cpu::CpuEngine::load(path, "model", 1 << 20)?;
    let tok = engine.tokenizer();
    let text = if chat {
        engine.chat_template().render(&serde_json::json!({"messages": [{"role": "user", "content": prompt}], "tools": null, "add_generation_prompt": true}))?
    } else {
        prompt.to_owned()
    };
    let ids = tok.encode(&text, true)?;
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
    };
    let cancel = AtomicBool::new(false);
    let mut produced = 0usize;
    let stats = engine
        .generate(&req, &cancel, &mut |id| {
            first.get_or_insert_with(|| start.elapsed());
            produced += 1;
            if let Ok(t) = detok.push(tok, id) {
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

fn serve(
    config: Option<&std::path::Path>,
    model: Option<PathBuf>,
    host: Option<String>,
    port: Option<u16>,
    context: Option<usize>,
    name: Option<String>,
    api_key: Option<String>,
) -> Result<(), CliError> {
    let file = config.map(strata_config::ConfigFile::open).transpose()?;
    let cfg = file.as_ref().map(strata_config::ConfigFile::config);
    for w in file.iter().flat_map(strata_config::ConfigFile::warnings) {
        eprintln!("warning: {w}");
    }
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
    eprintln!("loading {} ...", path.display());
    let lazy = cfg.is_some_and(|c| c.lifecycle.lazy_load);
    let engine = std::sync::Arc::new(if lazy {
        strata_server::cpu::CpuEngine::open_lazy(path, &name, context)?
    } else {
        strata_server::cpu::CpuEngine::load(path, &name, context)?
    });
    if api_key.is_none() && host != "127.0.0.1" && host != "localhost" {
        eprintln!(
            "warning: serving on {host} without an API key: anyone who can reach the port can use the model"
        );
    }
    let mut server_cfg = strata_server::ServerConfig {
        api_key,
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
        server_cfg.idle_unload = c
            .lifecycle
            .idle_unload_s
            .filter(|s| *s > 0.0)
            .map(std::time::Duration::from_secs_f64);
    }
    server_cfg.config_file = file.map(|f| std::sync::Arc::new(std::sync::Mutex::new(f)));
    let app = strata_server::router(engine, server_cfg);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind((host, port)).await?;
        eprintln!("serving {name} on http://{}", listener.local_addr()?);
        axum_serve(listener, app).await
    })?;
    Ok(())
}

async fn axum_serve(
    listener: tokio::net::TcpListener,
    app: strata_server::Router,
) -> std::io::Result<()> {
    strata_server::serve(listener, app).await
}
