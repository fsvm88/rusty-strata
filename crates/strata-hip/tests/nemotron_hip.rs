//! The HIP `nemotron_h_moe` engine against the CPU engine on the synthetic fixture (spec S17-R012, ADR 0035): the tests of `common/whole_model.rs`.

#![allow(missing_docs)]

use strata_testkit as common;

#[path = "common/mod.rs"]
mod hip_common;
#[macro_use]
#[path = "common/whole_model.rs"]
#[allow(unused_macros)]
mod whole_model;
use hip_common::{fast_hip, skip, with_set, worst};

use common::N_VOCAB;
use strata_engine::nemotron_h::NemotronH;
use strata_hip::nemotron::HipNemotron;

// covers S24-R020
whole_model_tests!(
    NemotronH,
    HipNemotron,
    nemotron,
    "nemotron",
    common::tiny_nemotron_h_q8,
    common::tiny_nemotron_h_with,
    37
);

// covers S24-R027, S24-R028
layer_split_tests!(
    NemotronH,
    HipNemotron,
    nemotron,
    "nemotron",
    common::tiny_nemotron_h_q8,
    37
);
