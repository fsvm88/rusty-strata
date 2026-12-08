use crate::CliError;

/// Longest MTP draft when `--mtp` is given without a draft length (spec S06-R016).
pub(super) const DEFAULT_MTP_DRAFT: usize = 3;

/// `human` or `json` (the `--output` values of the S14 commands that have both).
pub(super) fn wants_json(text: &str) -> Result<bool, CliError> {
    match text {
        "human" => Ok(false),
        "json" => Ok(true),
        _ => Err(CliError::Usage("--output must be human or json".into())),
    }
}

/// Free device memory the device engine keeps free when config `device.vram_reserve_mib` is unset (spec S19-R071).
pub(super) const DEFAULT_VRAM_RESERVE_MIB: u64 = 1024;
