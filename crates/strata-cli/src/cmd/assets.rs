use std::path::PathBuf;

use clap::Args;

use crate::CliError;

/// `strata assets`: the release data assets of S16-R007.
#[derive(Args)]
pub(crate) struct AssetsArgs {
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

pub(crate) fn assets(a: &AssetsArgs) -> Result<(), CliError> {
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
