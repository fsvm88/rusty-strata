//! `bailingmoe3` (Ling-3.0, spec S17-R010) on a synthetic model against llama.cpp (ADR 0005). The oracle output is committed in
//! `testdata/oracle/bailingmoe3_synth_f32.txt` with a provenance header; the GGUF it was computed on is regenerated here
//! (`common::tiny_bailingmoe3_with` plus the keys llama.cpp's loader needs: a tokenizer, `context_length`) and is not
//! committed. Its SHA-256 is in the header, so the test fails if the generator changes without the fixture being
//! regenerated (tools/oracle/README.md, section 3).
#![allow(missing_docs)]
mod support;
use strata_testkit as common;

use common::oracle::check_logits_at;
use strata_engine::attention::KvFormat;
use strata_engine::bailingmoe3::BailingMoe3;
use support::gguf::{fixture_with_sha256, tokenizer_meta, write_oracle_env};

const SEED: u64 = 3;
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../testdata/oracle/bailingmoe3_synth_f32.txt"
);
/// Absolute tolerance on every logit. This model is more sensitive than the other oracles' (the delta-attention decay and
/// the latent attention amplify float-order differences): measured on the seed-3 file, the engine differs from llama.cpp by
/// at most 1.16e-4 (typically 2e-6 to 2e-5; routing margins are all above 0.03, so no selection flips), and a 1e-7 relative
/// nudge of every layer input alone moves the logits by up to 7.7e-5. 2e-4 leaves that headroom; a wrong decay, gate,
/// norm or routing rule moves the logits by far more (checked by mutation).
const TOL: f32 = 2e-4;

fn oracle_gguf_bytes() -> Vec<u8> {
    common::tiny_bailingmoe3_with(SEED, &tokenizer_meta())
}

/// Regenerates the GGUF the oracle fixture is computed on: `STRATA_ORACLE_GGUF_OUT=/path/bl.gguf cargo test -p strata-engine
/// --test bailingmoe3_synth_oracle -- --ignored write_oracle_gguf`.
#[test]
#[ignore = "writes the oracle input; see tools/oracle/README.md"]
fn write_oracle_gguf() {
    write_oracle_env("STRATA_ORACLE_GGUF_OUT", oracle_gguf_bytes);
}

// covers S17-R010
#[test]
fn logits_and_top1_match_the_llama_cpp_oracle() {
    let bytes = oracle_gguf_bytes();
    let fx = fixture_with_sha256(FIXTURE, &bytes, "the synthetic bailingmoe3 GGUF");
    let tokens = fx.tokens();
    assert_eq!(fx.rows.len(), tokens.len(), "one oracle row per token");
    let want_pos: Vec<usize> = (0..tokens.len()).collect();
    check_logits_at(
        "bailingmoe3",
        "strata-bailingoracle",
        "synth",
        &bytes,
        &fx,
        &want_pos,
        TOL,
        |set, observe| {
            let m = BailingMoe3::load(set).unwrap();
            let mut st = m.new_state_with(KvFormat::F32);
            for (pos, &t) in tokens.iter().enumerate() {
                let got = m.forward(&mut st, t).unwrap();
                observe(pos, &got);
            }
        },
    );
}
