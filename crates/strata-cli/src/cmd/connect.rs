use std::path::PathBuf;

use crate::CliError;

#[derive(clap::Args)]
pub(crate) struct ConnectArgs {
    /// The app (omit to list them).
    app: Option<String>,
    /// Server address.
    #[arg(long, default_value = "http://127.0.0.1:8080")]
    url: String,
    /// API key of the server.
    #[arg(long, conflicts_with = "key_env")]
    key: Option<String>,
    /// Read the API key from this environment variable.
    #[arg(long)]
    key_env: Option<String>,
    /// Model name the server reports.
    #[arg(long, default_value = "strata")]
    model: String,
    /// Context length in tokens.
    #[arg(long, default_value_t = 32768)]
    context: usize,
    /// Print the key instead of masking it.
    #[arg(long)]
    show_key: bool,
    /// Write the config files into the home directory (an existing file is kept as a .bak).
    #[arg(long, conflicts_with = "check")]
    write: bool,
    /// Replace existing files without asking.
    #[arg(long)]
    yes: bool,
    /// Send one prompt and one tool call to the server the way the app does; exit 1 unless both work.
    #[arg(long)]
    check: bool,
    /// Seconds to wait for each probe.
    #[arg(long, default_value_t = 600)]
    check_timeout: u64,
    /// `human` or `json`.
    #[arg(long, default_value = "human")]
    output: String,
}

pub(crate) fn connect(a: &ConnectArgs) -> Result<(), CliError> {
    use strata_cli::connect::{App, Target, existing, render, write_files};
    let json = match a.output.as_str() {
        "human" => false,
        "json" => true,
        _ => return Err(CliError::Usage("--output must be human or json".into())),
    };
    let Some(name) = &a.app else {
        if json {
            let apps: Vec<_> = App::ALL
                .iter()
                .map(|x| serde_json::json!({"app": x.name(), "about": x.about()}))
                .collect();
            println!("{}", serde_json::json!({"ok": true, "apps": apps}));
        } else {
            for x in App::ALL {
                println!("{:<12} {}", x.name(), x.about());
            }
        }
        return Ok(());
    };
    let app = App::parse(name).map_err(CliError::Usage)?;
    if app.is_print_only() && (a.write || a.check) {
        let flag = if a.check { "--check" } else { "--write" };
        return Err(CliError::Usage(format!(
            "connect {} {flag} is not implemented: upstream does not say where {} keeps its settings; use plain connect to print",
            app.name(),
            app.name()
        )));
    }
    let key =
        match (&a.key, &a.key_env) {
            (Some(k), _) => Some(k.clone()),
            (None, Some(var)) => Some(std::env::var(var).map_err(|_| {
                CliError::Usage(format!("--key-env: the variable {var} is not set"))
            })?),
            (None, None) => None,
        };
    let t = Target {
        url: a.url.clone(),
        key,
        model: a.model.clone(),
        context: a.context,
    };
    if a.check {
        let report =
            strata_cli::connect::check(app, &t, std::time::Duration::from_secs(a.check_timeout));
        if json {
            println!("{}", serde_json::to_string(&report).unwrap_or_default());
        } else {
            for c in &report.checks {
                println!(
                    "{} {:<9} {:>6.1}s  {}",
                    if c.ok { "ok  " } else { "FAIL" },
                    c.name,
                    c.seconds,
                    c.detail
                );
            }
        }
        return match report.error {
            None => Ok(()),
            Some(e) => Err(CliError::Engine(e)),
        };
    }
    let r = render(app, &t, a.show_key); // what is printed: masked unless --show-key
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or_else(|| CliError::Usage("HOME is not set".into()))?;
    let mut backups = Vec::new();
    if a.write {
        if r.files.is_empty() {
            return Err(CliError::Usage(format!(
                "{} has no config file to write; set the environment variables instead",
                app.name()
            )));
        }
        let found = existing(&r, &home);
        if !found.is_empty() && !a.yes {
            use std::io::{BufRead, Write};
            eprint!(
                "{} already exists. Replace it (a .bak copy is kept)? [y/N] ",
                found[0].display()
            );
            std::io::stderr().flush().ok();
            let mut line = String::new();
            std::io::stdin().lock().read_line(&mut line)?;
            if !line.trim().eq_ignore_ascii_case("y") {
                return Err(CliError::Usage("nothing written".into()));
            }
        }
        // the file itself carries the real key
        backups = write_files(&render(app, &t, true), &home, true)
            .map_err(|e| CliError::Usage(e.to_string()))?;
    }
    if json {
        let files: Vec<_> = r
            .files
            .iter()
            .map(|f| serde_json::json!({"path": home.join(&f.path), "content": f.content}))
            .collect();
        let env: serde_json::Map<String, serde_json::Value> = r
            .env
            .iter()
            .map(|(k, v)| (k.clone(), v.clone().into()))
            .collect();
        println!(
            "{}",
            serde_json::json!({"ok": true, "app": app.name(), "written": a.write, "backups": backups, "files": files, "env": env, "notes": r.notes})
        );
        return Ok(());
    }
    for f in &r.files {
        println!(
            "# {}{}",
            home.join(&f.path).display(),
            if a.write { " (written)" } else { "" }
        );
        println!("{}", f.content.trim_end());
        println!();
    }
    for (k, v) in &r.env {
        println!("export {k}={v}");
    }
    for b in &backups {
        println!("# previous file kept as {}", b.display());
    }
    for n in &r.notes {
        println!("# note: {n}");
    }
    Ok(())
}
