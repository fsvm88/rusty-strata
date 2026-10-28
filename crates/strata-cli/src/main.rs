//! `strata`: command line entry point (spec S14). Currently provides the developer command `generate`;
//! `launch`, `connect`, `models` and the server follow.

use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand};
use strata_engine::model::Qwen35Moe;
use strata_engine::sampler::{SamplerParams, sample_token};
use strata_gguf::GgufSet;
use strata_template::ChatTemplate;
use strata_tok::Tokenizer;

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
        /// GGUF model (first shard of a split model).
        #[arg(long)]
        model: PathBuf,
        /// Address to bind (use 0.0.0.0 for the network; set --api-key then).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port.
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Context length in tokens.
        #[arg(long, default_value_t = 8192)]
        context: usize,
        /// Model name reported by the API.
        #[arg(long)]
        name: Option<String>,
        /// Require this API key (Authorization: Bearer or x-api-key).
        #[arg(long, env = "STRATA_API_KEY")]
        api_key: Option<String>,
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
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::Serve {
            model,
            host,
            port,
            context,
            name,
            api_key,
        } => serve(&model, &host, port, context, name, api_key),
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
    let set = GgufSet::open(path)?;
    let tok = Tokenizer::from_gguf(&set)?;
    let model = Qwen35Moe::load(&set)?;
    let text = if chat {
        let t = ChatTemplate::from_gguf(&set)?;
        t.render(&serde_json::json!({"messages": [{"role": "user", "content": prompt}], "tools": null, "add_generation_prompt": true}))?
    } else {
        prompt.to_owned()
    };
    let ids = tok.encode(&text, true)?;
    let eos: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .filter_map(|s| tok.token_id(s))
        .collect();
    if verbose {
        eprintln!("prompt tokens ({}): {ids:?}", ids.len());
    }
    let mut st = model.new_state();
    let start = Instant::now();
    let mut logits = Vec::new();
    for chunk in ids.chunks(64) {
        logits = model.forward_batch(&mut st, chunk)?;
    }
    let prefill = start.elapsed();
    let mut detok = tok.detokenizer();
    let mut history: Vec<i32> = ids.iter().map(|&i| i as i32).collect();
    let mut out = std::io::stdout();
    let gen_start = Instant::now();
    let mut produced = 0;
    for step in 0..n {
        let next = sample_token(&logits, &history, &params, step as u64)?;
        if eos.contains(&next) {
            break;
        }
        write!(out, "{}", detok.push(&tok, next)?)?;
        out.flush()?;
        history.push(next as i32);
        produced += 1;
        if step + 1 < n {
            logits = model.forward(&mut st, next, None)?;
        }
    }
    writeln!(out, "{}", detok.finish())?;
    if verbose {
        eprintln!(
            "prefill {} tokens in {:.2?}; generated {produced} tokens in {:.2?} ({:.2} tok/s)",
            ids.len(),
            prefill,
            gen_start.elapsed(),
            produced as f64 / gen_start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn serve(
    path: &std::path::Path,
    host: &str,
    port: u16,
    context: usize,
    name: Option<String>,
    api_key: Option<String>,
) -> Result<(), CliError> {
    let name = name.unwrap_or_else(|| {
        path.file_stem()
            .map_or_else(|| "model".to_owned(), |s| s.to_string_lossy().into_owned())
    });
    eprintln!("loading {} ...", path.display());
    let engine = std::sync::Arc::new(strata_server::cpu::CpuEngine::load(path, &name, context)?);
    if api_key.is_none() && host != "127.0.0.1" && host != "localhost" {
        eprintln!(
            "warning: serving on {host} without an API key: anyone who can reach the port can use the model"
        );
    }
    let app = strata_server::router(engine, strata_server::ServerConfig { api_key });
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
