//! The one reader of `/proc/meminfo` text (ADR 0063).

/// The bytes of the `key:` line (given without the colon): its first number, which the kernel writes in kiB.
#[must_use]
pub fn bytes_of(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let rest = l.strip_prefix(key)?.strip_prefix(':')?;
        let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
        kib.checked_mul(1024)
    })
}

/// [`bytes_of`] this host's `/proc/meminfo`; `None` where it cannot be read.
#[must_use]
pub fn read(key: &str) -> Option<u64> {
    bytes_of(&std::fs::read_to_string("/proc/meminfo").ok()?, key)
}

#[cfg(test)]
mod tests {
    use super::bytes_of;

    #[test]
    fn a_field_is_read_in_bytes_and_only_by_its_whole_name() {
        let text = "SwapTotal:       4 kB\nMemTotal:     2048 kB\nMemAvailable: 1024 kB\n";
        assert_eq!(bytes_of(text, "MemTotal"), Some(2048 * 1024));
        assert_eq!(bytes_of(text, "MemAvailable"), Some(1024 * 1024));
        assert_eq!(bytes_of(text, "Mem"), None, "a prefix of a name is not it");
        assert_eq!(bytes_of(text, "MemFree"), None);
        assert_eq!(bytes_of("MemTotal: x kB\n", "MemTotal"), None);
        assert_eq!(bytes_of("MemTotal:\n", "MemTotal"), None);
    }
}
