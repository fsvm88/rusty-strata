use std::path::PathBuf;

use crate::CliError;

/// `strata mcp`: the MCP stdio server for the user's AI assistant (spec S22). It never prints to stdout itself;
/// stdout is the protocol stream.
pub(crate) fn mcp(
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
