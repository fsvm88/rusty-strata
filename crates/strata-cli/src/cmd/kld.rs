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

/// Whether position `i` of a document of `len` tokens counts: past the `skip`ped start, and with a next token to predict. Perplexity and
/// KLD count the same ones.
fn scored(i: usize, len: usize, skip: usize) -> bool {
    i >= skip && i.saturating_add(1) < len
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

/// `KL(reference || run)` in nats of the two rows' softmaxes, at least 0. `lr` and `lt` are scratch.
fn kl(reference: &[f32], row: &[f32], (lr, lt): (&mut Vec<f64>, &mut Vec<f64>)) -> f64 {
    lr.resize(row.len(), 0.0);
    lt.resize(row.len(), 0.0);
    log_softmax(reference, lr);
    log_softmax(row, lt);
    let mut kl = 0.0f64;
    for (&a, &b) in lr.iter().zip(lt.iter()) {
        if a > f64::NEG_INFINITY {
            kl += a.exp() * (a - b);
        }
    }
    kl.max(0.0)
}

/// The running statistics of a comparison.
#[derive(Default)]
struct Stats {
    kld: Vec<f64>,
    top1_same: u64,
    max_abs_diff: f32,
    nll_sum: f64,
    nll_n: u64,
    scratch: (Vec<f64>, Vec<f64>),
}

impl Stats {
    /// One position: the reference's logits against this run's.
    fn compare(&mut self, reference: &[f32], row: &[f32]) {
        let (lr, lt) = &mut self.scratch;
        self.kld.push(kl(reference, row, (lr, lt)));
        if argmax(reference) == argmax(row) {
            self.top1_same += 1;
        }
        for (&x, &y) in reference.iter().zip(row) {
            let d = (x - y).abs();
            if d > self.max_abs_diff || d.is_nan() {
                self.max_abs_diff = d;
            }
        }
    }

    /// What the compared positions add up to; `None` when there are none.
    fn summary(&self) -> Option<Summary> {
        let mut k = self.kld.clone();
        k.sort_by(f64::total_cmp);
        let (n, &max) = (k.len(), k.last()?);
        let q = |p: f64| k[(((n - 1) as f64) * p).round() as usize];
        Some(Summary {
            positions: n,
            mean: self.kld.iter().sum::<f64>() / n as f64,
            median: q(0.5),
            p90: q(0.9),
            p99: q(0.99),
            max,
            top1_pct: 100.0 * self.top1_same as f64 / n as f64,
        })
    }
}

/// The divergences of a comparison (nats).
#[derive(Debug, PartialEq)]
struct Summary {
    positions: usize,
    mean: f64,
    median: f64,
    p90: f64,
    p99: f64,
    max: f64,
    /// Positions whose most likely token is the same, in percent.
    top1_pct: f64,
}

/// Exactly one thing to do with the logits: save, compare, score (`--perplexity`) or nothing (`--dump-only`).
fn check_mode(a: &KldArgs) -> Result<(), &'static str> {
    let files = usize::from(a.save.is_some()) + usize::from(a.reference.is_some());
    match (a.perplexity, a.dump_only, files) {
        (true, false, 0) | (false, true, 0) | (false, false, 1) => Ok(()),
        (true, ..) => Err("--perplexity keeps no logits: drop --save, --reference and --dump-only"),
        (false, true, _) => Err("--dump-only keeps no logits: drop --save and --reference"),
        (false, false, _) => Err(
            "give exactly one of --save FILE (write the reference), --reference FILE (compare with it) or --dump-only",
        ),
    }
}

/// Writes the head of a logits file: magic, the number of documents, the vocabulary's size (at [`VOCAB_AT`]), then each
/// document's length and token ids. The logits follow, a row per token.
fn write_head(w: &mut impl Write, docs: &[Vec<u32>], vocab: u32) -> std::io::Result<()> {
    w.write_all(MAGIC)?;
    put_u32(w, docs.len() as u32)?;
    put_u32(w, vocab)?;
    for d in docs {
        put_u32(w, d.len() as u32)?;
        for &t in d {
            put_u32(w, t)?;
        }
    }
    Ok(())
}

/// Where the vocabulary's size is in a logits file: it is known, and written, after the first row.
const VOCAB_AT: u64 = 12;

/// Reads what [`write_head`] wrote: the documents and the vocabulary's size; `None` for another kind of file.
fn read_head(r: &mut impl Read) -> std::io::Result<Option<(Vec<Vec<u32>>, usize)>> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Ok(None);
    }
    let n_docs = get_u32(r)?;
    let vocab = get_u32(r)? as usize;
    // no memory is taken on the word of the counts: a damaged file ends the reading instead
    let mut docs = Vec::new();
    for _ in 0..n_docs {
        let n = get_u32(r)?;
        docs.push((0..n).map(|_| get_u32(r)).collect::<Result<_, _>>()?);
    }
    Ok(Some((docs, vocab)))
}

pub(crate) fn kld_cmd(a: &KldArgs) -> Result<(), CliError> {
    use strata_engine::attention::KvFormat;
    use strata_engine::le_bytes;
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
    check_mode(a).map_err(|e| CliError::Usage(e.into()))?;
    let kv = KvFormat::parse(&a.kv).map_err(|e| CliError::Usage(format!("--kv: {e}")))?;
    // the documents: read from --text (save) or from the reference file (compare)
    let mut ref_reader = None;
    let mut vocab_ref = 0usize;
    let docs: Vec<Vec<u32>> = if let Some(path) = &a.reference {
        let mut r = BufReader::new(std::fs::File::open(path)?);
        let (docs, vocab) = read_head(&mut r)?
            .ok_or_else(|| CliError::Usage(format!("{}: not a strata kld file", path.display())))?;
        vocab_ref = vocab;
        ref_reader = Some(r);
        docs
    } else {
        Vec::new()
    };
    let context = if a.reference.is_some() {
        docs.iter().map(Vec::len).max().unwrap_or(1)
    } else {
        a.max_tokens.max(2)
    }
    .saturating_add(16);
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
        vram_governor: None,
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
        write_head(&mut w, &docs, 0)?; // the vocabulary is patched in at the end
        writer = Some(w);
    }
    let mut stats = Stats::default();
    let mut vocab = 0usize;
    let mut total_tokens = 0usize;
    let mut failure: Option<CliError> = None;
    for (di, doc) in docs.iter().enumerate() {
        total_tokens += doc.len();
        let result = engine.teacher_logits(doc, &mut |i, row| {
            if failure.is_some() {
                return;
            }
            vocab = row.len();
            if let Some(w) = writer.as_mut() {
                if let Err(e) = w.write_all(&le_bytes::to_vec(row, f32::to_le_bytes)) {
                    failure = Some(e.into());
                }
                return;
            }
            if a.perplexity {
                if scored(i, doc.len(), a.skip) {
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
            // the file holds a row for every position, scored or not
            let mut bytes = vec![0u8; row.len() * 4];
            if let Err(e) = r.read_exact(&mut bytes) {
                failure = Some(e.into());
                return;
            }
            if scored(i, doc.len(), a.skip) {
                stats.compare(&le_bytes::read(&bytes, f32::from_le_bytes), row);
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
        // patch the vocabulary into the header
        let Some(path) = a.save.as_ref() else {
            return Ok(());
        };
        let mut f = std::fs::OpenOptions::new().write(true).open(path)?;
        use std::io::{Seek, SeekFrom};
        f.seek(SeekFrom::Start(VOCAB_AT))?;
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
    let sum = stats
        .summary()
        .ok_or_else(|| CliError::Engine("no positions were compared".into()))?;
    let Summary {
        positions: n,
        mean,
        top1_pct: top1,
        ..
    } = sum;
    if json {
        println!(
            "{}",
            serde_json::json!({
                "positions": n, "mean_kld": mean, "median_kld": sum.median, "p90_kld": sum.p90, "p99_kld": sum.p99,
                "max_kld": sum.max, "top1_agreement_pct": top1, "max_abs_logit_diff": stats.max_abs_diff,
                "seconds": seconds,
            })
        );
    } else {
        println!(
            "positions {n}  mean KLD {mean:.6}  median {:.6}  p90 {:.6}  p99 {:.6}  max {:.6}  top-1 agreement {top1:.2}%  max |logit diff| {}  ({seconds:.1} s)",
            sum.median, sum.p90, sum.p99, sum.max, stats.max_abs_diff
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn a_position_counts_past_the_skip_and_before_the_last_token() {
        let counted =
            |len, skip| -> Vec<usize> { (0..6).filter(|&i| scored(i, len, skip)).collect() };
        assert_eq!(counted(5, 0), [0, 1, 2, 3]);
        assert_eq!(counted(5, 2), [2, 3]);
        assert_eq!(counted(2, 0), [0]);
        for (len, skip) in [(5, 4), (5, 9), (1, 0), (0, 0)] {
            assert!(counted(len, skip).is_empty(), "{len} {skip}");
        }
    }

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

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        kld: KldArgs,
    }

    #[test]
    fn the_logits_have_exactly_one_use() {
        let mode = |flags: &[&str]| {
            check_mode(&Cli::parse_from([&["kld", "--model", "m"], flags].concat()).kld)
        };
        for ok in [
            &["--save", "f"][..],
            &["--reference", "f"],
            &["--perplexity"],
            &["--dump-only"],
        ] {
            assert_eq!(mode(ok), Ok(()), "{ok:?}");
        }
        assert!(mode(&[]).unwrap_err().starts_with("give exactly one"));
        assert!(
            mode(&["--save", "f", "--reference", "g"])
                .unwrap_err()
                .starts_with("give exactly one")
        );
        assert!(
            mode(&["--perplexity", "--dump-only"])
                .unwrap_err()
                .starts_with("--perplexity")
        );
        assert!(
            mode(&["--perplexity", "--save", "f"])
                .unwrap_err()
                .starts_with("--perplexity")
        );
        assert!(
            mode(&["--dump-only", "--reference", "f"])
                .unwrap_err()
                .starts_with("--dump-only")
        );
    }

    #[test]
    fn the_head_of_a_file_reads_back() {
        let docs = vec![vec![1, 2, 3], vec![], vec![u32::MAX]];
        let mut file = Vec::new();
        write_head(&mut file, &docs, 77).unwrap();
        assert_eq!(file[VOCAB_AT as usize..][..4], 77u32.to_le_bytes());
        assert_eq!(read_head(&mut &file[..]).unwrap(), Some((docs, 77)));
        // a file cut short, one that claims more than it has, and another kind of file
        assert!(read_head(&mut &file[..file.len() - 1]).is_err());
        file[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(read_head(&mut &file[..]).is_err());
        assert_eq!(read_head(&mut &b"GGUF1234"[..]).unwrap(), None);
    }

    #[test]
    fn equal_logits_do_not_diverge_and_a_shift_does_not_count() {
        let mut s = Stats::default();
        s.compare(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]);
        s.compare(&[1.0, 2.0, 3.0], &[2.0, 3.0, 4.0]);
        assert!(s.kld.iter().all(|k| k.abs() < 1e-12), "{:?}", s.kld);
        assert_eq!((s.top1_same, s.max_abs_diff), (2, 1.0));
    }

    #[test]
    fn a_divergence_is_the_expected_log_ratio() {
        // (1/2, 1/2) against (3/4, 1/4)
        let mut s = Stats::default();
        s.compare(&[0.0, 0.0], &[3f32.ln(), 0.0]);
        let want = 0.5 * (0.5f64 / 0.75).ln() + 0.5 * (0.5f64 / 0.25).ln();
        assert!((s.kld[0] - want).abs() < 1e-7, "{} {want}", s.kld[0]);
        // a token the reference rules out adds nothing
        s.compare(&[0.0, f32::NEG_INFINITY], &[0.0, f32::NEG_INFINITY]);
        assert_eq!(s.kld[1], 0.0);
    }

    #[test]
    fn the_summary_orders_the_positions() {
        let s = Stats {
            kld: (0..=100).rev().map(f64::from).collect(),
            top1_same: 50,
            ..Stats::default()
        };
        let sum = s.summary().unwrap();
        assert_eq!((sum.positions, sum.mean, sum.median), (101, 50.0, 50.0));
        assert_eq!((sum.p90, sum.p99, sum.max), (90.0, 99.0, 100.0));
        assert!((sum.top1_pct - 5000.0 / 101.0).abs() < 1e-12);
        assert_eq!(Stats::default().summary(), None);
    }
}
