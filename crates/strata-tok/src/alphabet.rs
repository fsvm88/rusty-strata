//! The GPT-2 byte <-> unicode alphabet (S02-R003).

/// The printable character standing for byte `b`.
///
/// Bytes 0x21..=0x7E, 0xA1..=0xAC and 0xAE..=0xFF map to themselves; the other 68 bytes, in increasing byte order,
/// map to U+0100, U+0101, ...
#[must_use]
pub fn byte_to_char(b: u8) -> char {
    let keep = |x: u8| matches!(x, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    if keep(b) {
        return char::from(b);
    }
    let n = (0..b).filter(|&x| !keep(x)).count() as u32;
    char::from_u32(256 + n).unwrap_or(char::REPLACEMENT_CHARACTER) // n < 256: always a valid scalar
}

/// Inverse of [`byte_to_char`].
#[must_use]
pub fn char_to_byte(c: char) -> Option<u8> {
    let cp = c as u32;
    if cp < 256 {
        let b = cp as u8;
        return matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF).then_some(b);
    }
    let n = cp.checked_sub(256).filter(|&n| n < 68)?;
    (0..=255u8)
        .filter(|&x| !matches!(x, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF))
        .nth(n as usize)
}
