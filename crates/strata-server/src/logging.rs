//! Process logging (spec S23-R001..R005): one initialiser shared by the CLI commands.
//!
//! Events go to stderr (text or JSON lines) and, when a file is configured, also to a non-blocking, daily-rotated
//! JSON-lines file. The filter comes from `STRATA_LOG` when that is set and valid, else from the configured level,
//! else `info`. Initialisation never fails: a bad level, an unwritable file or a second call is reported as a warning
//! (or ignored) and the process carries on.
//!
//! Callers must keep the returned [`LogGuard`] alive for the process lifetime; dropping it flushes the file sink.

use std::path::{Path, PathBuf};

use tracing::Subscriber;
use tracing_subscriber::{EnvFilter, Layer, layer::SubscriberExt};

/// Stderr output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LogFormat {
    /// Human-readable lines (the default).
    #[default]
    Text,
    /// One JSON object per line.
    Json,
}

impl LogFormat {
    /// Parses `text` or `json` (the values `log.format` accepts); anything else is `None`.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "text" => Some(Self::Text),
            "json" => Some(Self::Json),
            _ => None,
        }
    }
}

/// What to install.
#[derive(Debug, Clone, Default)]
pub struct LogConfig {
    /// Filter in `tracing` syntax; `None` = `info`. `STRATA_LOG` overrides it.
    pub level: Option<String>,
    /// Stderr format.
    pub format: LogFormat,
    /// Log file (JSON lines, daily rotation: the date is appended to the file name); `None` = no file.
    pub file: Option<PathBuf>,
}

impl LogConfig {
    /// Reads the `[log]` section; an empty `log.file` means no file.
    #[must_use]
    pub fn from_config(c: &strata_config::Config) -> Self {
        Self {
            level: c.log.level.clone(),
            format: c
                .log
                .format
                .as_deref()
                .and_then(LogFormat::parse)
                .unwrap_or_default(),
            file: c
                .log
                .file
                .as_deref()
                .filter(|f| !f.is_empty())
                .map(PathBuf::from),
        }
    }
}

/// Keeps the file sink's background writer alive; flushes on drop.
#[must_use = "dropping the guard stops the file sink"]
pub struct LogGuard {
    _file: Option<tracing_appender::non_blocking::WorkerGuard>,
}

/// A built subscriber, not yet installed (see [`build`]).
pub struct Logging {
    /// The subscriber to install or to use with `tracing::subscriber::with_default`.
    pub subscriber: Box<dyn Subscriber + Send + Sync>,
    /// Keep alive as long as the subscriber is used.
    pub guard: LogGuard,
    /// Problems found while building (bad level, unusable file); also logged by [`init`].
    pub warnings: Vec<String>,
}

/// Builds the subscriber without installing it.
pub fn build(cfg: &LogConfig) -> Logging {
    let mut warnings = Vec::new();
    let filter = filter_for(
        std::env::var("STRATA_LOG").ok().as_deref(),
        cfg.level.as_deref(),
        &mut warnings,
    );
    let stderr = match cfg.format {
        LogFormat::Text => tracing_subscriber::fmt::layer()
            .with_writer(std::io::stderr)
            .boxed(),
        LogFormat::Json => tracing_subscriber::fmt::layer()
            .json()
            .with_writer(std::io::stderr)
            .boxed(),
    };
    let (file_layer, file_guard) = match cfg.file.as_deref().map(file_writer) {
        Some(Ok((w, g))) => (
            Some(
                tracing_subscriber::fmt::layer()
                    .json()
                    .with_ansi(false)
                    .with_writer(w),
            ),
            Some(g),
        ),
        Some(Err(e)) => {
            warnings.push(e);
            (None, None)
        }
        None => (None, None),
    };
    let subscriber = tracing_subscriber::registry()
        .with(file_layer)
        .with(stderr)
        .with(filter);
    Logging {
        subscriber: Box::new(subscriber),
        guard: LogGuard { _file: file_guard },
        warnings,
    }
}

/// The filter: `env` (the value of `STRATA_LOG`) when it parses, else `level`, else `info`; problems go to `warnings`.
pub fn filter_for(env: Option<&str>, level: Option<&str>, warnings: &mut Vec<String>) -> EnvFilter {
    if let Some(e) = env {
        match EnvFilter::try_new(e) {
            Ok(f) => return f,
            Err(err) => warnings.push(format!(
                "STRATA_LOG is not a valid filter ({err}); using the configured level"
            )),
        }
    }
    let level = level.unwrap_or("info");
    EnvFilter::try_new(level).unwrap_or_else(|e| {
        warnings.push(format!(
            "log.level {level:?} is not a valid filter ({e}); using info"
        ));
        EnvFilter::new("info")
    })
}

fn file_writer(
    path: &Path,
) -> Result<
    (
        tracing_appender::non_blocking::NonBlocking,
        tracing_appender::non_blocking::WorkerGuard,
    ),
    String,
> {
    let name = path.file_name().and_then(|n| n.to_str()).ok_or_else(|| {
        format!(
            "log.file {} has no file name; file logging is off",
            path.display()
        )
    })?;
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let appender = tracing_appender::rolling::RollingFileAppender::builder()
        .rotation(tracing_appender::rolling::Rotation::DAILY)
        .filename_prefix(name)
        .build(dir)
        .map_err(|e| format!("log.file {}: {e}; file logging is off", path.display()))?;
    Ok(tracing_appender::non_blocking(appender))
}

/// Installs the process-wide subscriber. Never fails: warnings are logged once installed, and a subscriber that is
/// already installed (a second call, a test harness) is left alone.
pub fn init(cfg: &LogConfig) -> LogGuard {
    let Logging {
        subscriber,
        guard,
        warnings,
    } = build(cfg);
    if tracing::subscriber::set_global_default(subscriber).is_ok() {
        for w in warnings {
            tracing::warn!(target: "strata::load", "{w}");
        }
    }
    guard
}
