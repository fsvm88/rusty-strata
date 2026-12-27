use std::io::Write;
use std::time::Instant;

use strata_engine::sampler::SamplerParams;

use crate::CliError;

use super::rope::RopeFlags;

pub(crate) fn generate(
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
        let rate =
            strata_cli::bench::decode_tok_s(produced, ttft.as_secs_f64(), total.as_secs_f64())
                .unwrap_or(0.0);
        eprintln!(
            "{} prompt tokens, first token after {ttft:.2?}, {produced} generated ({:?}), {rate:.2} tok/s after the first",
            ids.len(),
            stats.finish
        );
    }
    Ok(())
}
