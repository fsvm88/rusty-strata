//! S23: the filter rule, the config mapping and the never-fatal rule (no global subscriber is installed here).
#![allow(missing_docs)]

use strata_server::logging::{LogConfig, LogFormat, build, filter_for};

// covers S23-R003
#[test]
fn strata_log_wins_over_the_configured_level() {
    let mut w = Vec::new();
    assert_eq!(
        filter_for(Some("warn"), Some("debug"), &mut w).to_string(),
        "warn"
    );
    assert_eq!(filter_for(None, Some("debug"), &mut w).to_string(), "debug");
    assert_eq!(filter_for(None, None, &mut w).to_string(), "info");
    assert!(w.is_empty(), "{w:?}");
    // an invalid environment value falls back to the config, with a warning
    assert_eq!(
        filter_for(Some("[["), Some("debug"), &mut w).to_string(),
        "debug"
    );
    assert_eq!(w.len(), 1, "{w:?}");
}

// covers S23-R001
#[test]
fn log_config_reads_the_section() {
    let c = strata_config::Config::from_toml("[log]\nformat = \"json\"\nfile = \"\"\n").unwrap();
    let l = LogConfig::from_config(&c);
    assert_eq!(l.format, LogFormat::Json);
    assert!(l.file.is_none(), "an empty file is off");
    let l = LogConfig::from_config(&strata_config::Config::default());
    assert_eq!(l.format, LogFormat::Text);
    assert!(l.level.is_none() && l.file.is_none());
}

// covers S23-R005
#[test]
fn a_bad_file_or_level_warns_and_logging_still_works() {
    let d = tempfile::tempdir().unwrap();
    // the parent is a regular file, so the directory cannot be created
    let blocker = d.path().join("blocker");
    std::fs::write(&blocker, "x").unwrap();
    let built = build(&LogConfig {
        level: Some("[[".into()),
        format: LogFormat::Json,
        file: Some(blocker.join("sub/strata.log")),
    });
    assert_eq!(built.warnings.len(), 2, "{:?}", built.warnings);
    assert!(built.warnings.iter().any(|w| w.contains("log.file")));
    tracing::subscriber::with_default(built.subscriber, || {
        tracing::info!("still alive");
    });
}
