//! Binder tests of the MTP draft layer (spec S06-R010, S06-R011): names, shapes, architecture, optional indexer.
#![allow(missing_docs)]

use strata_testkit as common;

use common::{MtpFixture, tiny_mtp_file, tiny_qwen4_file};
use strata_engine::model::ModelError;
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::MtpDrafter;
use strata_gguf::GgufSet;

/// Opens the tiny main model and the draft file, runs `f` on the bound drafter, and removes the temp files.
fn with_pair<T>(
    tag: &str,
    fx: &MtpFixture,
    f: impl FnOnce(Result<MtpDrafter<'_, '_>, ModelError>) -> T,
) -> T {
    let main_path = tiny_qwen4_file(tag, 11);
    let mtp_path = tiny_mtp_file(tag, 11, fx);
    let main_set = GgufSet::open(&main_path).unwrap();
    let mtp_set = GgufSet::open(&mtp_path).unwrap();
    let main = Qwen4Exp::load(&main_set).unwrap();
    let out = f(MtpDrafter::load(&mtp_set, &main));
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&mtp_path);
    out
}

// covers S06-R010
#[test]
fn the_valid_tiny_file_binds_against_the_main_hparams() {
    with_pair("bind-ok", &MtpFixture::default(), |d| {
        let d = d.expect("the valid fixture binds");
        assert_eq!(d.cells(), 0);
    });
}

// covers S06-R010
#[test]
fn the_indexer_tensors_may_be_absent() {
    let fx = MtpFixture {
        indexer: false,
        ..MtpFixture::default()
    };
    with_pair("bind-noidx", &fx, |d| assert!(d.is_ok()));
}

// covers S06-R010
#[test]
fn a_missing_tensor_is_an_error_naming_it() {
    for name in [
        "mtp.fc_hidden.weight",
        "mtp.layers.0.mlp.gate.weight",
        "mtp.layers.0.mlp.experts.down_proj",
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
    ] {
        let fx = MtpFixture {
            omit: Some(name),
            ..MtpFixture::default()
        };
        with_pair("bind-missing", &fx, |d| match d {
            Err(ModelError::Tensor(got)) => assert_eq!(got, name),
            Err(other) => panic!("{name}: expected a missing-tensor error, got {other}"),
            Ok(_) => panic!("{name}: a file without it must not bind"),
        });
    }
}

// covers S06-R010
#[test]
fn a_wrong_shape_is_an_error_naming_the_tensor() {
    // fc_hidden is [E, E]; [E, E/2] has the wrong element count and the wrong dims
    let fx = MtpFixture {
        reshape: Some(("mtp.fc_hidden.weight", vec![64, 32])),
        ..MtpFixture::default()
    };
    with_pair("bind-shape", &fx, |d| match d {
        Err(ModelError::Shape {
            name,
            expected,
            found,
        }) => {
            assert_eq!(name, "mtp.fc_hidden.weight");
            assert_eq!(expected, vec![64, 64]);
            assert_eq!(found, vec![64, 32]);
        }
        Err(other) => panic!("expected a shape error, got {other}"),
        Ok(_) => panic!("a wrong-shape matrix must not bind"),
    });
}

// covers S06-R010
#[test]
fn a_wrong_expert_count_is_an_error_naming_the_tensor() {
    // 4 experts instead of the main model's 8: the gate_up dims must match NE
    let fx = MtpFixture {
        reshape: Some(("mtp.layers.0.mlp.experts.gate_up_proj", vec![64, 64, 4])),
        ..MtpFixture::default()
    };
    with_pair("bind-experts", &fx, |d| match d {
        Err(ModelError::Shape { name, .. }) => {
            assert_eq!(name, "mtp.layers.0.mlp.experts.gate_up_proj");
        }
        Err(other) => panic!("expected a shape error, got {other}"),
        Ok(_) => panic!("a wrong expert count must not bind"),
    });
}

// covers S06-R010
// covers S17-R006
#[test]
fn the_wrong_architecture_is_rejected_both_ways() {
    // a qwen4exp model file with no `mtp.*` tensors given to the draft loader: no draft source, and the message
    // names both accepted forms (S17-R006)
    let main_path = tiny_qwen4_file("bind-arch", 11);
    let main_set = GgufSet::open(&main_path).unwrap();
    let model = Qwen4Exp::load(&main_set).unwrap();
    match MtpDrafter::load(&main_set, &model) {
        Err(ModelError::Mtp(msg)) => assert!(msg.contains("mtp.*"), "{msg}"),
        Err(other) => panic!("expected an Mtp error, got {other}"),
        Ok(_) => panic!("a file without a draft head must not bind"),
    }
    drop(model);
    let _ = std::fs::remove_file(&main_path);
    // the draft file given to the main loader
    let mtp_path = tiny_mtp_file("bind-arch2", 11, &MtpFixture::default());
    let set = GgufSet::open(&mtp_path).unwrap();
    assert!(matches!(Qwen4Exp::load(&set), Err(ModelError::Arch(_))));
    let _ = std::fs::remove_file(&mtp_path);
}

// covers S06-R011
#[test]
fn zero_norm_gammas_still_bind_and_fold_to_one() {
    // with every stored gamma at zero the effective gamma is 1 + 0 = 1; the cell tests check the output itself
    let fx = MtpFixture {
        zero_norms: true,
        ..MtpFixture::default()
    };
    with_pair("bind-zero", &fx, |d| assert!(d.is_ok()));
}
