use std::path::PathBuf;

use clap::Subcommand;

use crate::CliError;

#[derive(Subcommand)]
pub(crate) enum ModelsCmd {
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

pub(crate) fn models_catalog(path: Option<&std::path::Path>, output: &str) -> Result<(), CliError> {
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
pub(crate) fn models_pull(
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
            reserve_bytes: reserve_gb.saturating_mul(1 << 30),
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

pub(crate) fn models_list(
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
