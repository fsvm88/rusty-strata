use crate::CliError;

/// Longest MTP draft when `--mtp` is given without a draft length (spec S06-R016).
pub(super) const DEFAULT_MTP_DRAFT: usize = 3;

/// The longest draft: the one `given`, else [`DEFAULT_MTP_DRAFT`] with an MTP file and none without.
pub(super) fn draft_len(given: Option<usize>, mtp: bool) -> usize {
    given.unwrap_or(if mtp { DEFAULT_MTP_DRAFT } else { 0 })
}

/// `human` or `json` (the `--output` values of the S14 commands that have both).
pub(super) fn wants_json(text: &str) -> Result<bool, CliError> {
    match text {
        "human" => Ok(false),
        "json" => Ok(true),
        other => Err(CliError::Usage(format!(
            "--output must be human or json, not {other}"
        ))),
    }
}

/// Free device memory the device engine keeps free when config `device.vram_reserve_mib` is unset (spec S19-R071).
pub(super) const DEFAULT_VRAM_RESERVE_MIB: u64 = 1024;

#[cfg(test)]
mod tests {
    use super::{DEFAULT_MTP_DRAFT, draft_len, wants_json};

    // covers S06-R016
    #[test]
    fn a_draft_is_off_without_a_head_unless_asked_for() {
        assert_eq!(draft_len(None, false), 0);
        assert_eq!(draft_len(None, true), DEFAULT_MTP_DRAFT);
        for mtp in [true, false] {
            assert_eq!([0, 5].map(|n| draft_len(Some(n), mtp)), [0, 5]);
        }
    }

    #[test]
    fn an_output_is_for_people_or_json() {
        assert_eq!(wants_json("human").ok(), Some(false));
        assert_eq!(wants_json("json").ok(), Some(true));
        let e = wants_json("yaml").unwrap_err().to_string();
        assert!(e.contains("yaml") && e.contains("human or json"), "{e}");
    }
}
