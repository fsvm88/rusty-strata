//! S02-R024 / S10-R008 on the real Qwen3.6 file: the engine's stop set equals the ids the Qwen path hardcoded before
//! (`<|endoftext|>` 248044, `<|im_end|>` 248046), and the template-derived turn marker is `<|im_start|>` (248045).
//! Gated on `STRATA_TEST_TOKENIZER_GGUF`; loads only the tokenizer and template (no weights); prints SKIP otherwise.
#![allow(missing_docs)]

use std::path::PathBuf;

use strata_server::cpu::CpuEngine;

// covers S02-R024
// covers S10-R008
#[test]
fn real_qwen_engine_stops_on_the_hardcoded_ids_and_marks_im_start() {
    let Some(path) = std::env::var_os("STRATA_TEST_TOKENIZER_GGUF").map(PathBuf::from) else {
        eprintln!("SKIP: STRATA_TEST_TOKENIZER_GGUF not set");
        return;
    };
    if !path.exists() {
        eprintln!("SKIP: {} is missing", path.display());
        return;
    }
    let e = CpuEngine::open_lazy(&path, "qwen", 4096)
        .expect("open the Qwen3.6 file (no weights loaded)");
    let mut stop = e.stop_set().to_vec();
    stop.sort_unstable();
    assert_eq!(stop, vec![248_044, 248_046]);
    assert_eq!(e.turn_marker(), Some(248_045));
}
