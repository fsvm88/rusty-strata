//! The HIP `bailingmoe3` engine against the CPU engine on the synthetic fixture (spec S24-R019, ADR 0035): the tests of `common/whole_model.rs`.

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
use strata_engine::bailingmoe3::BailingMoe3;
use strata_hip::bailing::HipBailing;

// covers S24-R019
whole_model_tests!(
    BailingMoe3,
    HipBailing,
    bailing,
    "bailing",
    common::tiny_bailingmoe3_q8,
    common::tiny_bailingmoe3_with,
    35
);

// covers S24-R019
fit_plan_tests!(HipBailing, bailing, "bailing", common::tiny_bailingmoe3_q8);
