//! The HIP `granitehybrid` engine against the CPU engine on the synthetic fixture (spec S24-R018, ADR 0035): the tests of `common/whole_model.rs`.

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
use strata_engine::granitehybrid::GraniteHybrid;
use strata_hip::granite::HipGranite;

// covers S24-R018
whole_model_tests!(
    GraniteHybrid,
    HipGranite,
    granite,
    "granite",
    common::tiny_granitehybrid_q8,
    common::tiny_granitehybrid_with,
    33
);

// covers S24-R018
fit_plan_tests!(
    HipGranite,
    granite,
    "granite",
    common::tiny_granitehybrid_q8
);
