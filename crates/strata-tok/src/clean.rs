//! llama.cpp's `clean_spaces` post-pass of the detokenizer (S02-R010/R011, O6).
//!
//! A byte-exact port of the three passes in `llama_vocab::impl::tokenizer_decode` (`llama-vocab.cpp` L3835-3901 of the
//! upstream checkout's `third_party/llama.cpp`). llama.cpp sets the flag `clean_up_tokenization_spaces` for every BPE
//! type (L2158); among the registry's types `qwen2` clears it (L2264) and `qwen35` clears it (L2268), while `llama-bpe`
//! keeps it. The passes are ASCII rules applied in place over the decoded bytes, not over characters.

/// Applies llama.cpp's `clean_spaces` passes to `buf` in place (the buffer only shrinks).
///
/// The three passes, in order: a space before `?`, `!`, `.` or `,` is dropped; a single apostrophe between two spaces
/// loses both spaces; a space before a contraction apostrophe is dropped for `'s`, `'m`, `'re` and `'ve` but kept for
/// `'t`, `'d`, `'ll` and anything else. Every pass reads the buffer it is compacting, exactly as the C++ does, so the
/// result matches byte for byte (including the stale bytes an earlier pass leaves behind).
pub(crate) fn clean_spaces(buf: &mut Vec<u8>) {
    // First pass: `text[i - 1] == ' '` before one of `? ! . ,` drops the space.
    let total1 = buf.len();
    let mut total = usize::from(total1 != 0);
    let mut i = 1;
    while i < total1 {
        let x = buf[i];
        if buf[i - 1] == b' ' && matches!(x, b'?' | b'!' | b'.' | b',') {
            total -= 1;
        }
        buf[total] = x;
        total += 1;
        i += 1;
    }

    // Second pass: `" ' "` loses both spaces (the apostrophe and its neighbours are ASCII).
    let total2 = total;
    total = usize::from(total2 != 0);
    let mut i = 1;
    while i < total2 {
        let x = buf[i];
        if x == b'\'' && i + 1 < total2 && buf[i - 1] == b' ' && buf[i + 1] == b' ' {
            total -= 1;
            i += 1;
            buf[i] = 0;
        }
        buf[total] = x;
        total += 1;
        i += 1;
    }

    // Third pass: an apostrophe contraction drops the space before `'s`, `'m`, `'re` and `'ve`, and keeps it otherwise.
    let total3 = total;
    total = usize::from(total3 != 0);
    let mut i = 1;
    while i < total3 {
        let x = buf[i];
        if buf[i - 1] == b' ' && x == b'\'' && i + 1 < total3 {
            let x1 = buf[i + 1];
            if x1 == b's' || x1 == b'm' {
                total -= 1;
            } else if i + 2 < total3 {
                let x2 = buf[i + 2];
                if (x1 == b'r' && x2 == b'e') || (x1 == b'v' && x2 == b'e') {
                    total -= 1;
                }
            }
        }
        buf[total] = x;
        total += 1;
        i += 1;
    }

    buf.truncate(total);
}

#[cfg(test)]
mod tests {
    use super::clean_spaces;

    fn clean(s: &str) -> String {
        let mut b = s.as_bytes().to_vec();
        clean_spaces(&mut b);
        String::from_utf8(b).unwrap()
    }

    #[test]
    fn the_three_passes() {
        assert_eq!(clean("a ? b"), "a? b");
        assert_eq!(clean("Hello , world !"), "Hello, world!");
        assert_eq!(clean("a . . b"), "a.. b");
        assert_eq!(clean("it ' s"), "it's");
        assert_eq!(clean("it 's"), "it's");
        assert_eq!(clean("we 're here"), "we're here");
        assert_eq!(clean("they 've gone"), "they've gone");
        assert_eq!(clean("it 't"), "it 't");
        assert_eq!(clean("I 'll go"), "I 'll go");
        assert_eq!(clean("x ' y"), "x'y");
        assert_eq!(clean(""), "");
        assert_eq!(clean("?"), "?");
        assert_eq!(clean("a?"), "a?");
    }
}
