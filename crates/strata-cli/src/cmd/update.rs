use std::path::PathBuf;

use crate::CliError;

use super::common::wants_json;

#[derive(clap::Args)]
pub(crate) struct UpdateArgs {
    /// Install this release tarball (`strata-<version>-<arch>-linux.tar.gz`).
    #[arg(long, value_name = "PATH", conflicts_with = "dist")]
    from: Option<PathBuf>,
    /// Install the newest release tarball in this directory.
    #[arg(long, value_name = "DIR")]
    dist: Option<PathBuf>,
    /// Install prefix (default: the parent of the running binary's directory).
    #[arg(long, value_name = "DIR")]
    prefix: Option<PathBuf>,
    /// Do the install; without it the plan is printed and nothing changes.
    #[arg(long)]
    yes: bool,
    /// Install over a newer or unorderable installed version (a downgrade is otherwise refused; S14-R025).
    #[arg(long)]
    force: bool,
    /// Directory of the launch run states (default: the user runtime dir, the same one `launch` uses).
    #[arg(long)]
    state_dir: Option<PathBuf>,
    /// `human` (default) or `json`.
    #[arg(long, default_value = "human")]
    output: String,
}

/// Removes its directory when dropped (the unpacked release of `strata update`).
struct ScratchDir(PathBuf);

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `strata update` (spec S14-R025): status only without a tarball; otherwise the checked plan, and with `--yes` the
/// install (refused while a launch runs).
pub(crate) fn update_cmd(a: &UpdateArgs) -> Result<(), CliError> {
    use strata_cli::update;
    let json = wants_json(&a.output)?;
    let exe = std::env::current_exe()?;
    let prefix = a
        .prefix
        .clone()
        .or_else(|| update::default_prefix(&exe))
        .ok_or_else(|| CliError::Usage("cannot tell the install prefix: pass --prefix".into()))?;
    let state_dir = a
        .state_dir
        .clone()
        .unwrap_or_else(|| strata_cli::launch::default_state_dir(&|k| std::env::var(k).ok()));
    let live = update::live_launches(&state_dir);
    let tarball = match (&a.from, &a.dist) {
        (Some(p), _) => Some(p.clone()),
        (None, Some(d)) => Some(
            update::newest_tarball(d)
                .map_err(CliError::Engine)?
                .ok_or_else(|| {
                    CliError::Engine(format!("no strata-*-linux.tar.gz in {}", d.display()))
                })?,
        ),
        (None, None) => None,
    };
    let Some(tarball) = tarball else {
        let installed = update::installed_version(&prefix);
        let v = serde_json::json!({
            "ok": true,
            "running": env!("CARGO_PKG_VERSION"),
            "installed": installed,
            "binary": exe.display().to_string(),
            "prefix": prefix.display().to_string(),
            "live_launches": live,
            "release": null,
            "applied": false,
        });
        if json {
            println!("{v}");
        } else {
            println!(
                "strata {} at {} (crate version; the release version is in its RELEASE.md)\ninstalled release at {}: {}\n\
                 install prefix {}\nlive launches: {}\nno release given: pass --dist DIR or --from PATH \
                 (this build has no network release feed)",
                env!("CARGO_PKG_VERSION"),
                exe.display(),
                prefix.display(),
                installed.as_deref().unwrap_or("none recorded"),
                prefix.display(),
                if live.is_empty() {
                    "none".into()
                } else {
                    live.join(", ")
                }
            );
        }
        return Ok(());
    };
    let scratch = ScratchDir(update::scratch_dir(&std::env::temp_dir()).map_err(|e| {
        CliError::Engine(format!("cannot create a private scratch directory: {e}"))
    })?);
    let release = update::extract(&tarball, &scratch.0).map_err(CliError::Engine)?;
    let checked = update::verify_sums(&release).map_err(CliError::Engine)?;
    let name = update::release_name(&release);
    let release_v = update::release_version(&release).map_err(CliError::Engine)?;
    let installed = update::installed_version(&prefix);
    let note = update::check_change(installed.as_deref(), &release_v, a.force)
        .map_err(CliError::Engine)?;
    let steps = update::plan(&release, &prefix);
    let targets: Vec<String> = steps.iter().map(|s| s.dst.display().to_string()).collect();
    let version_text = format!(
        "installed {} -> release {release_v}{}",
        installed.as_deref().unwrap_or("(none recorded)"),
        note.as_ref().map_or(String::new(), |n| format!(" ({n})"))
    );
    if !a.yes {
        if json {
            println!(
                "{}",
                serde_json::json!({"ok": true, "release": name, "release_version": release_v, "installed": installed, "note": note, "checked": checked, "prefix": prefix.display().to_string(), "targets": targets, "live_launches": live, "applied": false})
            );
        } else {
            println!(
                "release {name}: {checked} files match SHA256SUMS\n{version_text}\nwould install into {}:\n  {}\nlive launches: {}\nnot installed: run again with --yes",
                prefix.display(),
                targets.join("\n  "),
                if live.is_empty() {
                    "none".into()
                } else {
                    live.join(", ")
                }
            );
        }
        return Ok(());
    }
    if !live.is_empty() {
        return Err(CliError::Engine(format!(
            "refusing to install: a strata launch is running ({}); stop it first with `strata launch --stop`",
            live.join(", ")
        )));
    }
    // the plan was read before the tarball was unpacked and hashed (seconds): a launch can have started since
    let live_now = update::live_launches(&state_dir);
    if !live_now.is_empty() {
        return Err(CliError::Engine(format!(
            "refusing to install: a strata launch started while the release was checked ({}); stop it first",
            live_now.join(", ")
        )));
    }
    update::apply_all(&steps).map_err(CliError::Engine)?;
    if json {
        println!(
            "{}",
            serde_json::json!({"ok": true, "release": name, "release_version": release_v, "previous": installed, "note": note, "checked": checked, "installed": targets, "applied": true})
        );
    } else {
        println!(
            "installed release {name} ({checked} files checked; {version_text}):\n  {}\nthe previous binary is kept as {}.bak; a running server keeps the old binary until it restarts",
            targets.join("\n  "),
            prefix.join("bin/strata").display()
        );
    }
    Ok(())
}
