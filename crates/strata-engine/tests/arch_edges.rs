//! The shared sequence surface of every model: an empty batch and an out-of-vocabulary token are typed errors, and
//! (where the model defines the rows by looping `forward`) `forward_batch_all` is bit-identical to one token at a time.
//! This is the small contract from `check_tokens`; the per-architecture fixtures made the negative paths easy to miss,
//! and the pass-9 coverage run showed them untested in the newer models.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::attention::KvFormat;
use strata_engine::bailingmoe3::BailingMoe3;
use strata_engine::deepseek2::Deepseek2;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek41::Deepseek41;
use strata_engine::gemma4::Gemma4;
use strata_engine::gptoss::GptOss;
use strata_engine::granitehybrid::GraniteHybrid;
use strata_engine::lfm2::Lfm2Moe;
use strata_engine::model::ModelError;
use strata_engine::nemotron_h::NemotronH;
use strata_engine::seq_lm::SeqLm;
use strata_gguf::GgufSet;

/// The two negative cases every `forward_batch`/`forward_batch_all` answers before touching the state, plus (when
/// `exact_rows`) the row-by-row equality of the batch call with one token at a time.
fn edge_checks<M: SeqLm>(tag: &str, m: &M, exact_rows: bool) {
    let mut st = m.new_state_with(KvFormat::F32);
    assert!(
        matches!(m.forward_batch(&mut st, &[]), Err(ModelError::EmptyBatch)),
        "{tag}: an empty forward_batch"
    );
    assert!(
        matches!(
            m.forward_batch(&mut st, &[u32::MAX]),
            Err(ModelError::BadToken(t)) if t == u32::MAX
        ),
        "{tag}: an out-of-vocabulary token"
    );
    assert!(
        matches!(
            m.forward_batch_all(&mut st, &[]),
            Err(ModelError::EmptyBatch)
        ),
        "{tag}: an empty forward_batch_all"
    );
    assert!(
        matches!(
            m.forward_batch_all(&mut st, &[u32::MAX]),
            Err(ModelError::BadToken(t)) if t == u32::MAX
        ),
        "{tag}: forward_batch_all must refuse the same token"
    );
    if !exact_rows {
        return;
    }
    let tokens = [1u32, 2, 3, 4];
    let mut one = m.new_state_with(KvFormat::F32);
    let mut rows = Vec::new();
    for &t in &tokens {
        rows.extend(m.forward_batch(&mut one, &[t]).expect("one token"));
    }
    let mut all = m.new_state_with(KvFormat::F32);
    let batched = m.forward_batch_all(&mut all, &tokens).expect("the batch");
    assert_eq!(
        batched, rows,
        "{tag}: forward_batch_all differs from one token at a time"
    );
}

/// Expands the checks over one fixture. The load is called inside the file scope, so the model's lifetime is the
/// temporary `GgufSet`'s (a higher-ranked loader bound cannot express that relationship).
macro_rules! edges {
    ($tag:literal, $bytes:expr, $load:expr, $exact:expr) => {
        common::moe_trio::with_file("arch-edges", $tag, $bytes, |set: &GgufSet| {
            let m = $load(set).unwrap_or_else(|e| panic!("{}: {e}", $tag));
            edge_checks($tag, &m, $exact);
        });
    };
}

// covers S17-R002 (the shared sequence surface)
#[test]
fn the_recurrent_models_refuse_bad_batches_and_batch_exactly() {
    edges!("lfm2", &common::tiny_lfm2moe_q8(5), Lfm2Moe::load, true);
    edges!(
        "nemotron_h",
        &common::tiny_nemotron_h_q8(6),
        NemotronH::load,
        true
    );
    edges!(
        "granitehybrid",
        &common::tiny_granitehybrid_q8(7),
        GraniteHybrid::load,
        true
    );
    edges!(
        "bailingmoe3",
        &common::tiny_bailingmoe3_q8(8),
        BailingMoe3::load,
        true
    );
}

#[test]
fn gemma4_refuses_bad_batches_and_batches_exactly() {
    edges!("gemma4", &common::tiny_gemma4_q8(9), Gemma4::load, true);
}

#[test]
fn the_deepseek_and_gptoss_models_refuse_bad_batches() {
    // their `forward_batch_all` runs a chunked pass, so the row-by-row equality is covered by their own batch tests
    // (and is not asserted here, where the chunk schedule could change the float order)
    edges!(
        "gptoss",
        &common::tiny_gptoss_opts(10, &common::GptOssOpts::default()),
        GptOss::load,
        false
    );
    edges!(
        "deepseek2",
        &common::tiny_deepseek2_opts(11, &common::Deepseek2Opts::default()),
        Deepseek2::load,
        false
    );
    edges!(
        "deepseek4",
        &common::tiny_deepseek4_opts(12, &common::Deepseek4Opts::default()),
        Deepseek4::load,
        false
    );
    edges!(
        "deepseek41",
        &common::tiny_deepseek41_opts(13, &common::Deepseek41Opts::default()),
        Deepseek41::load,
        false
    );
}
