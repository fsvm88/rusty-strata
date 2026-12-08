//! `strata kld`: teacher-forced logits of a fixed text on the HIP engine, saved or compared (a developer measurement
//! tool; no spec requirement).
//!
//! `--save FILE` runs the model over the documents (`--text`, repeatable) and writes the token ids and the full f32
//! logits of every position. `--reference FILE` reruns the same tokens with another model or load configuration and
//! reports the KL divergence of the reference distribution from this run's, plus top-1 agreement and the largest
//! absolute logit difference (0 exactly when the two runs are bit-identical). Positions are the logits after each token
//! except a document's last. The reference file is raw f32, about 1 MB per token (vocabulary 248,320): keep it off a
//! tmpfs.

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

use clap::Args;

use crate::CliError;

const MAGIC: &[u8; 8] = b"STKLD001";

/// `strata kld` arguments.
#[derive(Args)]
pub(crate) struct KldArgs {
    /// GGUF model (first shard of a split model); runs on the HIP engine.
    #[arg(long, value_name = "PATH")]
    model: PathBuf,
    /// A text document to read (repeatable). Needed with `--save`; `--reference` reads its tokens from the file.
    #[arg(long, value_name = "FILE")]
    text: Vec<PathBuf>,
    /// Every regular file of DIR is one more document (sorted by name).
    #[arg(long, value_name = "DIR")]
    text_dir: Option<PathBuf>,
    /// Parse special tokens in the text (chat-template markers such as `<|im_start|>`).
    #[arg(long)]
    special: bool,
    /// Run the documents and keep neither logits nor a comparison (for `STRATA_DUMP_ACT`, which records activations).
    #[arg(long)]
    dump_only: bool,
    /// Write the token ids and the logits of every position to FILE.
    #[arg(long, value_name = "FILE")]
    save: Option<PathBuf>,
    /// Report the perplexity of the documents (teacher-forced, no logits file; exclusive with `--save`,
    /// `--reference` and `--dump-only`). Positions are the same as for a comparison: the logits after each token
    /// except a document's last, scored against the next token.
    #[arg(long)]
    perplexity: bool,
    /// Compare this run with the logits saved in FILE (same tokens).
    #[arg(long, value_name = "FILE")]
    reference: Option<PathBuf>,
    /// Tokens kept per document (default 1024).
    #[arg(long, default_value_t = 1024)]
    max_tokens: usize,
    /// Leading positions of each document left out of the statistics (default 0).
    #[arg(long, default_value_t = 0)]
    skip: usize,
    /// KV cache precision (default q8, so the runs are comparable with the daily configuration).
    #[arg(long, default_value = "q8")]
    kv: String,
    /// Device VRAM budget in MiB (config `device.vram_budget_mib`).
    #[arg(long)]
    vram_budget_mib: Option<u64>,
    /// Expert cache in MiB (config `device.expert_cache_mib`).
    #[arg(long)]
    expert_cache_mib: Option<u64>,
    /// Expert profile file (config `device.expert_profile`).
    #[arg(long, value_name = "FILE")]
    expert_profile: Option<PathBuf>,
    /// `human` (default) or `json`.
    #[arg(long, default_value = "human")]
    output: String,
}

fn put_u32(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn get_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

/// `log_softmax` of `row` in f64.
fn log_softmax(row: &[f32], out: &mut [f64]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = row.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    let lse = max + sum.ln();
    for (o, &x) in out.iter_mut().zip(row) {
        *o = f64::from(x) - lse;
    }
}

/// Negative log-likelihood (nats) of `target` under the softmax of `row`; `None` when `target` is out of range or its
/// logit is not finite.
fn nll(row: &[f32], target: usize) -> Option<f64> {
    let x = *row.get(target)?;
    if !x.is_finite() {
        return None;
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = row.iter().map(|&v| (f64::from(v) - max).exp()).sum();
    Some(max + sum.ln() - f64::from(x))
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in row.iter().enumerate() {
        if x > row[best] {
            best = i;
        }
    }
    best
}

/// The running statistics of a comparison.
#[derive(Default)]
struct Stats {
    kld: Vec<f64>,
    top1_same: u64,
    max_abs_diff: f32,
    nll_sum: f64,
    nll_n: u64,
}

pub(crate) fn kld_cmd(a: &KldArgs) -> Result<(), CliError> {
    use strata_engine::attention::KvFormat;
    use strata_server::device::{Choice, DeviceKind, DeviceRequest, Probe};
    let json = match a.output.as_str() {
        "human" => false,
        "json" => true,
        other => {
            return Err(CliError::Usage(format!(
                "--output: `human` or `json`, not `{other}`"
            )));
        }
    };
    if a.perplexity {
        if a.save.is_some() || a.reference.is_some() || a.dump_only {
            return Err(CliError::Usage(
                "--perplexity keeps no logits: drop --save, --reference and --dump-only".into(),
            ));
        }
    } else if a.dump_only {
        if a.save.is_some() || a.reference.is_some() {
            return Err(CliError::Usage(
                "--dump-only keeps no logits: drop --save and --reference".into(),
            ));
        }
    } else if a.save.is_some() == a.reference.is_some() {
        return Err(CliError::Usage(
            "give exactly one of --save FILE (write the reference), --reference FILE (compare with it) or --dump-only".into(),
        ));
    }
    let kv = KvFormat::parse(&a.kv).map_err(|e| CliError::Usage(format!("--kv: {e}")))?;
    // the documents: read from --text (save) or from the reference file (compare)
    let mut ref_reader = None;
    let mut vocab_ref = 0usize;
    let docs: Vec<Vec<u32>> = if let Some(path) = &a.reference {
        let mut r = BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(CliError::Usage(format!(
                "{}: not a strata kld file",
                path.display()
            )));
        }
        let n_docs = get_u32(&mut r)? as usize;
        vocab_ref = get_u32(&mut r)? as usize;
        let mut docs = Vec::with_capacity(n_docs);
        for _ in 0..n_docs {
            let n = get_u32(&mut r)? as usize;
            let mut t = Vec::with_capacity(n);
            for _ in 0..n {
                t.push(get_u32(&mut r)?);
            }
            docs.push(t);
        }
        ref_reader = Some(r);
        docs
    } else {
        Vec::new()
    };
    let context = if a.reference.is_some() {
        docs.iter().map(Vec::len).max().unwrap_or(1)
    } else {
        a.max_tokens.max(2)
    } + 16;
    let req = DeviceRequest {
        kind: DeviceKind::Hip,
        path: &a.model,
        name: "kld",
        context,
        vram_reserve_mib: 700,
        vram_budget_mib: a.vram_budget_mib,
        lookup_draft: 0,
        mtp_path: None,
        kv,
        rope_scaling: false,
        rope_args: Default::default(),
        gumbel: false,
        expert_cache_mib: a.expert_cache_mib,
        kv_resident: None,
        expert_adapt_every: None,
        expert_adapt_max_swaps: None,
        expert_profile_save: None,
        expert_profile_save_every: None,
        expert_profile: a.expert_profile.as_deref(),
        expert_segment_mib: None,
        vram_governor: false,
        mtp_draft_vocab: None,
        spec_adaptive: false,
        mtp_tuning: Default::default(),
        before_load: &[],
        lazy: false,
    };
    let engine = match strata_server::device::choose(&req, Probe::Real)
        .map_err(|r| CliError::Engine(format!("--device hip: {r}")))?
    {
        Choice::Device { engine, .. } => engine,
        Choice::Cpu { .. } => {
            return Err(CliError::Engine(
                "the HIP engine was not chosen (this build has no `hip` feature, or the model does not fit)".into(),
            ));
        }
    };
    let docs = if a.reference.is_some() {
        docs
    } else {
        let mut files = a.text.clone();
        if let Some(dir) = &a.text_dir {
            let mut found: Vec<PathBuf> = std::fs::read_dir(dir)?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .collect();
            found.sort();
            files.extend(found);
        }
        if files.is_empty() {
            return Err(CliError::Usage(
                "--save, --perplexity and --dump-only need at least one --text FILE or --text-dir DIR".into(),
            ));
        }
        let tok = engine.tokenizer();
        let mut docs = Vec::new();
        for p in &files {
            let text = std::fs::read_to_string(p)?;
            let mut ids = Vec::new();
            if let Some(b) = tok.add_bos_id() {
                ids.push(b);
            }
            ids.extend(tok.encode(&text, a.special)?);
            ids.truncate(a.max_tokens);
            if ids.len() < 2 {
                return Err(CliError::Usage(format!(
                    "{}: fewer than two tokens",
                    p.display()
                )));
            }
            docs.push(ids);
        }
        docs
    };
    let started = std::time::Instant::now();
    let mut writer = None;
    if let Some(path) = &a.save {
        let mut w = BufWriter::new(std::fs::File::create(path)?);
        w.write_all(MAGIC)?;
        put_u32(&mut w, docs.len() as u32)?;
        // the vocabulary is written after the first row is known: reserve its place by writing 0 and patching at the end
        put_u32(&mut w, 0)?;
        for d in &docs {
            put_u32(&mut w, d.len() as u32)?;
            for &t in d {
                put_u32(&mut w, t)?;
            }
        }
        writer = Some(w);
    }
    let mut stats = Stats::default();
    let mut vocab = 0usize;
    let mut total_tokens = 0usize;
    let mut lr = Vec::new();
    let mut lt = Vec::new();
    let mut ref_row: Vec<f32> = Vec::new();
    let mut failure: Option<CliError> = None;
    for (di, doc) in docs.iter().enumerate() {
        total_tokens += doc.len();
        let last = doc.len() - 1;
        let result = engine.teacher_logits(doc, &mut |i, row| {
            if failure.is_some() {
                return;
            }
            vocab = row.len();
            if let Some(w) = writer.as_mut() {
                let mut bytes = Vec::with_capacity(row.len() * 4);
                for &x in row {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                if let Err(e) = w.write_all(&bytes) {
                    failure = Some(e.into());
                }
                return;
            }
            if a.perplexity {
                if i < last && i >= a.skip {
                    match nll(row, doc[i + 1] as usize) {
                        Some(v) => {
                            stats.nll_sum += v;
                            stats.nll_n += 1;
                        }
                        None => {
                            failure = Some(CliError::Engine(format!(
                                "document {di}, position {i}: the target token's logit is not finite or out of range"
                            )));
                        }
                    }
                }
                return;
            }
            let Some(r) = ref_reader.as_mut() else { return };
            if row.len() != vocab_ref {
                failure = Some(CliError::Engine(format!(
                    "document {di}: this run's vocabulary is {} but the reference's is {vocab_ref}",
                    row.len()
                )));
                return;
            }
            ref_row.resize(row.len(), 0.0);
            let mut bytes = vec![0u8; row.len() * 4];
            if let Err(e) = r.read_exact(&mut bytes) {
                failure = Some(e.into());
                return;
            }
            let (words, _) = bytes.as_chunks::<4>();
            for (x, c) in ref_row.iter_mut().zip(words) {
                *x = f32::from_le_bytes(*c);
            }
            if i >= last || i < a.skip {
                return;
            }
            lr.resize(row.len(), 0.0);
            lt.resize(row.len(), 0.0);
            log_softmax(&ref_row, &mut lr);
            log_softmax(row, &mut lt);
            let mut kl = 0.0f64;
            for (&a, &b) in lr.iter().zip(&lt) {
                if a > f64::NEG_INFINITY {
                    kl += a.exp() * (a - b);
                }
            }
            stats.kld.push(kl.max(0.0));
            if argmax(&ref_row) == argmax(row) {
                stats.top1_same += 1;
            }
            for (&x, &y) in ref_row.iter().zip(row) {
                let d = (x - y).abs();
                if d > stats.max_abs_diff || d.is_nan() {
                    stats.max_abs_diff = d;
                }
            }
        });
        if let Some(f) = failure.take() {
            return Err(f);
        }
        result.map_err(|e| CliError::Engine(e.to_string()))?;
    }
    let seconds = started.elapsed().as_secs_f64();
    if a.dump_only {
        println!(
            "ran {} documents, {total_tokens} tokens, {seconds:.1} s (nothing kept; STRATA_DUMP_ACT records the activations)",
            docs.len()
        );
        return Ok(());
    }
    if let Some(mut w) = writer {
        w.flush()?;
        drop(w);
        // patch the vocabulary into the header (offset 12)
        let Some(path) = a.save.as_ref() else {
            return Ok(());
        };
        let mut f = std::fs::OpenOptions::new().write(true).open(path)?;
        use std::io::{Seek, SeekFrom};
        f.seek(SeekFrom::Start(12))?;
        f.write_all(&(vocab as u32).to_le_bytes())?;
        let msg = format!(
            "saved {} documents, {total_tokens} tokens, vocabulary {vocab}, {seconds:.1} s -> {}",
            docs.len(),
            path.display()
        );
        if json {
            println!(
                "{}",
                serde_json::json!({"saved": path, "documents": docs.len(), "tokens": total_tokens, "vocab": vocab, "seconds": seconds})
            );
        } else {
            println!("{msg}");
        }
        return Ok(());
    }
    if a.perplexity {
        if stats.nll_n == 0 {
            return Err(CliError::Engine("no positions were scored".into()));
        }
        let mean = stats.nll_sum / stats.nll_n as f64;
        let ppl = mean.exp();
        if json {
            println!(
                "{}",
                serde_json::json!({"positions": stats.nll_n, "mean_nll": mean, "perplexity": ppl, "seconds": seconds})
            );
        } else {
            println!(
                "positions {}  mean NLL {mean:.6}  perplexity {ppl:.4}  ({seconds:.1} s)",
                stats.nll_n
            );
        }
        return Ok(());
    }
    let mut k = std::mem::take(&mut stats.kld);
    if k.is_empty() {
        return Err(CliError::Engine("no positions were compared".into()));
    }
    let n = k.len();
    let mean = k.iter().sum::<f64>() / n as f64;
    k.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| k[(((n - 1) as f64) * p).round() as usize];
    let top1 = 100.0 * stats.top1_same as f64 / n as f64;
    if json {
        println!(
            "{}",
            serde_json::json!({
                "positions": n, "mean_kld": mean, "median_kld": q(0.5), "p90_kld": q(0.9), "p99_kld": q(0.99),
                "max_kld": k[n - 1], "top1_agreement_pct": top1, "max_abs_logit_diff": stats.max_abs_diff,
                "seconds": seconds,
            })
        );
    } else {
        println!(
            "positions {n}  mean KLD {mean:.6}  median {:.6}  p90 {:.6}  p99 {:.6}  max {:.6}  top-1 agreement {top1:.2}%  max |logit diff| {}  ({seconds:.1} s)",
            q(0.5),
            q(0.9),
            q(0.99),
            k[n - 1],
            stats.max_abs_diff
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::nll;

    #[test]
    fn nll_of_a_uniform_row_is_ln_vocab() {
        let row = [0.5f32; 8];
        let v = nll(&row, 3).unwrap();
        assert!((v - 8f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn nll_of_a_dominant_token_is_near_zero_and_rejects_bad_targets() {
        let row = [30.0f32, 0.0, 0.0];
        assert!(nll(&row, 0).unwrap() < 1e-10);
        assert!((nll(&row, 1).unwrap() - 30.0).abs() < 1e-6);
        assert!(nll(&row, 3).is_none());
        assert!(nll(&[f32::NEG_INFINITY, 1.0], 0).is_none());
        assert!(nll(&[f32::NAN, 1.0], 0).is_none());
    }
}
