# S23 Logging (step 1 of the logging and metrics plan)

Status: implemented (`strata_server::logging`, `[log]` in `strata-config`). The metrics half of the plan is not part of this file yet.

- **S23-R001 Config keys:** `[log]` has `level` (tracing filter, default `info`), `format` (`text` default, or `json`) and `file` (path; unset or empty = off). They are not editable in the settings view.
- **S23-R002 Validation:** `log.format` outside `text|json` and non-text values are config errors naming the key; an empty `log.file` is accepted and means no file. `log.level` is checked as a filter when the logger starts (a bad one warns and falls back to `info`), not by the config parser.
- **S23-R003 Filter precedence:** `STRATA_LOG`, when set and valid, wins over `log.level`; an invalid `STRATA_LOG` warns and falls back to `log.level`, then `info`.
- **S23-R004 Formats and file sink:** stderr gets text or JSON lines per `log.format`; `log.file` adds a non-blocking sink of JSON lines with daily rotation (`tracing-appender`; the date is appended to the file name, so `strata.log` becomes `strata.log`), written alongside stderr. Request events carry `request_id` as a JSON field. Prompts, answers and keys are never logged (S15-R006).
- **S23-R005 Never fatal:** an unwritable `log.file`, a bad level or a second initialisation warns (when a subscriber is installed) and the process continues with stderr logging.

Caveat: the file is only flushed while the `LogGuard` lives (held by `serve` for the process); a hard kill can lose the last buffered lines. No size-based rotation or retention: old dated files stay until removed.
