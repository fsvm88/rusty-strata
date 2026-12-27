//! The HIP `lfm2moe` engine against the CPU engine on the synthetic fixture (spec S17-R012, ADR 0035): the tests of `common/whole_model.rs`.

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
use strata_engine::lfm2::Lfm2Moe;
use strata_hip::lfm2::HipLfm2;

// covers S24-R017
whole_model_tests!(
    Lfm2Moe,
    HipLfm2,
    lfm2,
    "lfm2",
    common::tiny_lfm2moe_q8,
    common::tiny_lfm2moe_with,
    31
);

// covers S24-R017
fit_plan_tests!(HipLfm2, lfm2, "lfm2", common::tiny_lfm2moe_q8);
