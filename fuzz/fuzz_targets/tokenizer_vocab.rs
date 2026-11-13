//! Coverage-guided fuzzing of the tokenizer vocabulary loaders (spec S02): a hostile GGUF vocabulary must give a typed
//! error or a tokenizer whose encode/decode/token-bytes paths stay in bounds.
#![no_main]

use libfuzzer_sys::fuzz_target;
use strata_gguf::GgufSet;
use strata_tok::{SpecialTokens, Tokenizer};

fuzz_target!(|data: &[u8]| {
    let Ok(set) = GgufSet::from_bytes(data.to_vec()) else {
        return;
    };
    let Ok(tok) = Tokenizer::from_gguf(&set) else {
        return;
    };
    let _ = SpecialTokens::from_gguf(&set, &tok);

    // a bounded id range: the vocabulary itself may be large, but the fuzz iteration should stay cheap
    let n = u32::try_from(tok.vocab_size()).unwrap_or(u32::MAX).min(256);
    let ids: Vec<u32> = (0..n).collect();
    let _ = tok.decode(&ids);
    let _ = tok.decode_bytes(&ids);
    for &id in ids.iter().take(32) {
        let _ = tok.token_bytes(id);
        let _ = tok.is_special(id);
    }
    for text in ["hello", "<|endoftext|>", "a b\n\tc", "<|im_start|>"] {
        let _ = tok.encode(text, false);
        let _ = tok.encode(text, true);
    }
    let _ = tok.special_literals();
    let _ = tok.bos_id();
    let _ = tok.eos_id();
});
