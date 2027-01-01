//! How a `STRATA_*` variable is read (S13-R007): one rule for every engine.
//!
//! White space around a value does not count, and an empty value is an unset one. The rules are functions of the text; [`default_on`],
//! [`default_off`], [`given`] and [`number`] apply them to this process's environment. It is this crate because all engines have it.

use std::str::FromStr;

fn text(v: Option<&str>) -> Option<&str> {
    v.map(str::trim).filter(|v| !v.is_empty())
}

/// A feature that is on: only `0` turns it off.
#[must_use]
pub fn on_unless_zero(v: Option<&str>) -> bool {
    text(v) != Some("0")
}

/// A feature that is off: only `1` turns it on.
#[must_use]
pub fn off_unless_one(v: Option<&str>) -> bool {
    text(v) == Some("1")
}

/// A diagnostic asked for with any value but `0`.
#[must_use]
pub fn set_and_not_zero(v: Option<&str>) -> bool {
    text(v).is_some_and(|v| v != "0")
}

/// A value that names one choice: the text, once padded white space is dropped, is `want`.
#[must_use]
pub fn is_text(v: Option<&str>, want: &str) -> bool {
    text(v) == Some(want)
}

/// A number, `None` when unset.
///
/// # Errors
/// The text, when it is not a number of this type.
pub fn parse<T: FromStr>(v: Option<&str>) -> Result<Option<T>, &str> {
    text(v).map(|v| v.parse().map_err(|_| v)).transpose()
}

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// [`on_unless_zero`] of the variable `name`.
#[must_use]
pub fn default_on(name: &str) -> bool {
    on_unless_zero(var(name).as_deref())
}

/// [`set_and_not_zero`] of the variable `name`.
#[must_use]
pub fn given(name: &str) -> bool {
    set_and_not_zero(var(name).as_deref())
}

/// [`is_text`] of the variable `name`.
#[must_use]
pub fn equals(name: &str, want: &str) -> bool {
    is_text(var(name).as_deref(), want)
}

/// The number in the variable `name`. One that cannot be read counts as unset, and the log says so.
#[must_use]
pub fn number<T: FromStr>(name: &str) -> Option<T> {
    parse(var(name).as_deref()).unwrap_or_else(|bad| {
        tracing::warn!(target: "strata::env", "{name}={bad:?} is not a number it can take; the default applies");
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // covers S13-R007
    #[test]
    fn a_padded_value_counts_and_an_empty_one_is_unset() {
        // (value, on unless 0, off unless 1, any but 0)
        for (v, on, off, any) in [
            (None, true, false, false),
            (Some(""), true, false, false),
            (Some("  "), true, false, false),
            (Some("0"), false, false, false),
            (Some(" 0\n"), false, false, false),
            (Some("1"), true, true, true),
            (Some(" 1 "), true, true, true),
            (Some("yes"), true, false, true),
        ] {
            let got = (on_unless_zero(v), off_unless_one(v), set_and_not_zero(v));
            assert_eq!(got, (on, off, any), "{v:?}");
        }
    }

    // covers S13-R007
    #[test]
    fn a_choice_matches_once_padded_and_an_empty_value_matches_nothing() {
        assert!(is_text(Some("repack"), "repack"));
        assert!(is_text(Some(" repack\n"), "repack"));
        assert!(!is_text(Some("Repack"), "repack"));
        assert!(!is_text(Some("repack2"), "repack"));
        assert!(!is_text(Some(""), "repack"));
        assert!(!is_text(None, "repack"));
    }

    // covers S13-R007
    #[test]
    fn a_number_is_read_or_named() {
        assert_eq!(parse::<usize>(Some(" 12 ")), Ok(Some(12)));
        assert_eq!(parse::<usize>(Some("")), Ok(None));
        assert_eq!(parse::<usize>(None), Ok(None));
        for bad in ["off", "-1", "3.5", "12 MiB"] {
            assert_eq!(parse::<usize>(Some(bad)), Err(bad));
        }
        assert_eq!(parse::<f32>(Some("3.5")), Ok(Some(3.5)));
    }
}
