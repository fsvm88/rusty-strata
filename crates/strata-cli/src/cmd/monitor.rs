use crate::CliError;

#[derive(clap::Args)]
pub(crate) struct MonitorArgs {
    /// Server address (spec S14-R016). `--host`/`--port` override it.
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,
    /// Host of the server (with --port); overrides --url.
    #[arg(long)]
    host: Option<String>,
    /// Port of the server (with --host, or alone for 127.0.0.1).
    #[arg(long)]
    port: Option<u16>,
    /// API key sent as `Authorization: Bearer` (never printed).
    #[arg(long, env = "STRATA_API_KEY")]
    api_key: Option<String>,
    /// View: 1 overview, 2 live, 3 requests, 4 records, 5 slots, 6 metrics, 7 server.
    #[arg(long, default_value_t = 1)]
    view: usize,
    /// Refresh interval in seconds (at least 1).
    #[arg(long, default_value_t = 1)]
    interval: u64,
    /// Print one snapshot and exit (also happens when stdout is not a terminal).
    #[arg(long)]
    once: bool,
    /// `human` (default) or `json`: the once output.
    #[arg(long, default_value = "human")]
    output: String,
}

/// The `monitor` command (S14-R016/R017).
pub(crate) fn monitor(a: &MonitorArgs) -> Result<(), CliError> {
    let url = match (&a.host, a.port) {
        (Some(h), p) => format!("http://{h}:{}", p.unwrap_or(8080)),
        (None, Some(p)) => format!("http://127.0.0.1:{p}"),
        (None, None) => a.url.clone(),
    };
    let view = strata_cli::monitor::View::parse(a.view).map_err(CliError::Usage)?;
    let json = match a.output.as_str() {
        "json" => true,
        "human" => false,
        other => {
            return Err(CliError::Usage(format!(
                "--output {other}: use human or json"
            )));
        }
    };
    let opts = strata_cli::monitor::Options::new(view, a.interval, a.once, json)
        .map_err(CliError::Usage)?;
    let client = strata_cli::monitor::Client::new(&url, a.api_key.clone());
    strata_cli::monitor::run(&client, &url, a.api_key.is_some(), opts).map_err(CliError::Engine)
}
