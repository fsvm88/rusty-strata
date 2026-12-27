//! S27-R007: `nemochonk` with its dense matrices on the HIP device gives the CPU engine's bits.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use common::offload_tests::dense;
use strata_hip::Hip;
use strata_hip::offload::HipOffload;

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    common::require::check_hidden_card("", &["hip"]);
}

// covers S27-R016: the head's product for a full chunk, with the real vocabulary's number of rows
#[test]
fn a_full_chunk_of_a_large_head_has_the_cpu_bits() {
    let Ok(hip) = Hip::open() else {
        common::require::missing("hip", "no HIP device");
        return;
    };
    with_bytes(&common::large_head(), |set| {
        let head = [("output.weight".to_owned(), 262_144, 64)];
        let off = HipOffload::load_tensors(hip, set, &head, 1 << 30).unwrap();
        common::check_large_head(set, &off);
    });
}

// covers S27-R007, S27-R016: every number of activations, so every rest a kernel for several of them leaves
#[test]
fn every_number_of_activations_has_the_scalar_kernels_bits() {
    let Ok(hip) = Hip::open() else {
        common::require::missing("hip", "no HIP device");
        return;
    };
    with_bytes(&common::dense_chunks::file(), |set| {
        let tensors = common::dense_chunks::tensors();
        let off = HipOffload::load_tensors(hip, set, &tensors, 1 << 30).unwrap();
        common::dense_chunks::check(set, &off, true);
    });
}

// covers S27-R007
#[test]
fn offloaded_logits_equal_the_cpu_engine_bit_for_bit() {
    let (Ok(small), Ok(hip)) = (Hip::open(), Hip::open()) else {
        common::require::missing("hip", "no HIP device");
        return;
    };
    with_bytes(&common::tiny_nemochonk_q8(7), |set| {
        let dense = dense(set);
        assert!(HipOffload::load_tensors(small, set, &dense, 1000).is_err());
        let off = HipOffload::load_tensors(hip, set, &dense, 1 << 30).unwrap();
        common::check_dense_offload!(set, off, true);
    });
}
