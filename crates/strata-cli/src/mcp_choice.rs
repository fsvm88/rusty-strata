//! What the tools of `strata mcp` decide from what they found (spec S22): which model, which server's log, and the one line that sums a
//! status up. No process, file or socket here.
use std::time::SystemTime;

use serde_json::Value;

/// The model a tool works on: the one `want` names by path or name; without it the model of the `running` server, else the newest file
/// (`modified` in seconds; the first of equally old ones). `None` when `want` is not there, or nothing is.
pub(crate) fn model<'a>(
    models: &'a [Value],
    want: Option<&str>,
    running: Option<&str>,
    modified: impl Fn(&str) -> u64,
) -> Option<&'a Value> {
    let path = |m: &'a Value| m["path"].as_str();
    if let Some(want) = want {
        return models
            .iter()
            .find(|m| path(m) == Some(want) || m["name"].as_str() == Some(want));
    }
    let of_running = running.and_then(|r| models.iter().find(|m| path(m) == Some(r)));
    // `max_by_key` keeps the last of equal ones
    let newest = models
        .iter()
        .rev()
        .filter_map(|m| Some((m, modified(path(m)?))))
        .max_by_key(|&(_, t)| t);
    of_running.or(newest.map(|(m, _)| m)).or(models.first())
}

/// The port whose log is meant when none is given: the only server that runs, else the only one that has left a log.
///
/// # Errors
/// What to do when there is none, or more than one.
pub(crate) fn log_port(running: &[u16], logs: &[u16]) -> Result<u16, String> {
    let list = |ports: &[u16]| {
        let ports: Vec<String> = ports.iter().map(ToString::to_string).collect();
        ports.join(", ")
    };
    match (running, logs) {
        ([one], _) | ([], [one]) => Ok(*one),
        ([], []) => Err("no server log exists yet: start a server with strata_start".into()),
        ([], several) => Err(format!(
            "several launch logs exist ({}); pass port to choose one",
            list(several)
        )),
        (several, _) => Err(format!(
            "several servers are running ({}); pass port to choose one",
            list(several)
        )),
    }
}

/// Which of a port's two logs to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Log {
    /// The one that `strata launch` writes.
    Launch,
    /// The one of a start through this MCP server, written until the server is up.
    Start,
}

/// The log to read, from when each was last written (`None`: there is none). The own log of a `live` server is the one; otherwise a start
/// that failed early has left the log of the server before it in place, so the newer one is.
pub(crate) fn log(
    live: bool,
    launch: Option<SystemTime>,
    start: Option<SystemTime>,
) -> Option<Log> {
    match (launch, start) {
        (None, None) => None,
        (None, Some(_)) => Some(Log::Start),
        (Some(l), Some(s)) if !live && s > l => Some(Log::Start),
        (Some(_), _) => Some(Log::Launch),
    }
}

/// The summary of `strata_status` (S22-R009): the server that runs, else the one that loads, else the last start that failed; then a
/// running download and how many models there are.
pub(crate) fn status_summary(
    (running, starting, failed): (&[Value], &[Value], &[Value]),
    downloads: &[Value],
    models: usize,
) -> String {
    let text = |v: &Value, or: &str| v.as_str().unwrap_or(or).to_owned();
    let mut out = if let Some(r) = running.first() {
        let busy = match r["busy"].as_bool() {
            Some(true) => ", busy",
            Some(false) => ", idle",
            None => "",
        };
        let model = text(&r["model"], "?");
        format!("Strata is running on port {}: {model}{busy}", r["port"])
    } else if let Some(s) = starting.first() {
        let model = text(&s["model"], "?");
        format!("Strata is loading {model} (port {})", s["port"])
    } else if let Some(f) = failed.last() {
        format!(
            "Strata is not running; the last start on port {} failed (exit {}): {}",
            f["port"],
            text(&f["exit"], "?"),
            text(&f["last"], "no log line")
        )
    } else {
        "Strata is not running".to_owned()
    };
    let download = downloads.iter().find(|d| d["result"] == "running");
    if let Some(name) = download.and_then(|d| d["download"]["name"].as_str()) {
        out.push_str(&format!("; a download is running ({name})"));
    }
    out.push_str(&match models {
        0 => "; no model files were found".to_owned(),
        n => format!("; {n} model files found on disk"),
    });
    out
}

#[cfg(test)]
mod tests {
    use super::{Log, log, log_port, model, status_summary};
    use serde_json::{Value, json};
    use std::time::{Duration, UNIX_EPOCH};

    // covers S22-R012
    #[test]
    fn a_model_is_the_named_the_running_or_the_newest_one() {
        let models = [
            json!({"path": "/m/a.gguf", "name": "a"}),
            json!({"path": "/m/b.gguf", "name": "b"}),
            json!({"path": "/m/c.gguf", "name": "c"}),
        ];
        let pick = |want, running, times: [u64; 3]| {
            let at = |p: &str| times[models.iter().position(|m| m["path"] == p).unwrap()];
            model(&models, want, running, at).map(|m| m["name"].as_str().unwrap())
        };
        assert_eq!(pick(Some("b"), Some("/m/a.gguf"), [9, 1, 1]), Some("b"));
        assert_eq!(pick(Some("/m/c.gguf"), None, [9, 1, 1]), Some("c"));
        // a name that is not there is not replaced by another model
        assert_eq!(pick(Some("x"), Some("/m/a.gguf"), [9, 1, 1]), None);
        assert_eq!(pick(None, Some("/m/b.gguf"), [9, 1, 1]), Some("b"));
        // the model of the running server is not under the model directories
        assert_eq!(pick(None, Some("/else/x.gguf"), [1, 1, 9]), Some("c"));
        assert_eq!(pick(None, None, [1, 5, 5]), Some("b"));
        assert_eq!(pick(None, None, [0, 0, 0]), Some("a"));
        assert_eq!(model(&[], None, None, |_| 0), None);
    }

    // covers S22-R014
    #[test]
    fn a_log_without_a_port_is_the_only_one_there_is() {
        assert_eq!(log_port(&[8081], &[8080, 8081]), Ok(8081));
        assert_eq!(log_port(&[], &[8080]), Ok(8080));
        assert!(log_port(&[], &[]).unwrap_err().contains("strata_start"));
        let several = log_port(&[], &[8080, 8081]).unwrap_err();
        assert!(several.contains("logs exist (8080, 8081)"), "{several}");
        let several = log_port(&[8082, 8083], &[8080]).unwrap_err();
        assert!(several.contains("running (8082, 8083)"), "{several}");
    }

    // covers S22-R014
    #[test]
    fn the_newer_log_is_read_unless_the_server_lives() {
        let at = |s| Some(UNIX_EPOCH + Duration::from_secs(s));
        assert_eq!(log(true, at(1), at(2)), Some(Log::Launch));
        assert_eq!(log(false, at(1), at(2)), Some(Log::Start));
        assert_eq!(log(false, at(2), at(2)), Some(Log::Launch));
        for live in [true, false] {
            assert_eq!(log(live, None, at(2)), Some(Log::Start));
            assert_eq!(log(live, at(1), None), Some(Log::Launch));
            assert_eq!(log(live, None, None), None);
        }
    }

    // covers S22-R009
    #[test]
    fn a_status_names_the_most_telling_server() {
        let running = [json!({"port": 8080, "model": "m", "busy": true})];
        let starting = [json!({"port": 8081, "model": "n"})];
        let failed = [
            json!({"port": 1, "exit": "1", "last": "old"}),
            json!({"port": 8082, "exit": "2", "last": null}),
        ];
        let none: &[Value] = &[];
        let say = |r, s, f| status_summary((r, s, f), &[], 0);
        let tail = "; no model files were found";
        assert_eq!(
            say(&running, &starting, &failed),
            format!("Strata is running on port 8080: m, busy{tail}")
        );
        assert_eq!(
            say(none, &starting, &failed),
            format!("Strata is loading n (port 8081){tail}")
        );
        assert_eq!(
            say(none, none, &failed),
            format!(
                "Strata is not running; the last start on port 8082 failed (exit 2): no log line{tail}"
            )
        );
        assert_eq!(
            say(none, none, none),
            format!("Strata is not running{tail}")
        );
        let downloads = [
            json!({"result": "done", "download": {"name": "x"}}),
            json!({"result": "running", "download": {"name": "y"}}),
        ];
        assert_eq!(
            status_summary((none, none, none), &downloads, 3),
            "Strata is not running; a download is running (y); 3 model files found on disk"
        );
    }
}
