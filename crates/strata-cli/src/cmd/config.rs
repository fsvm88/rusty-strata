use std::path::PathBuf;

use clap::Subcommand;

use crate::CliError;

#[derive(Subcommand)]
pub(crate) enum ConfigCmd {
    /// Convert an upstream strata-<model>.json run config to a TOML config.
    Import {
        /// The upstream JSON file.
        file: PathBuf,
        /// Write the TOML here (default: print it). Refuses to overwrite.
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

pub(crate) fn config_import(
    file: &std::path::Path,
    output: Option<&std::path::Path>,
) -> Result<(), CliError> {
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
