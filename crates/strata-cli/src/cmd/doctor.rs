use crate::CliError;

pub(crate) fn doctor(
    model: Option<&std::path::Path>,
    port: u16,
    output: &str,
) -> Result<(), CliError> {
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
