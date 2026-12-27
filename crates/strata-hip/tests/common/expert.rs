//! Expert-placement helpers that need the synthetic fixture modules (loaded by the expert tests only).
#![allow(dead_code)]

use crate::common::device::fixture::Cfg;
use crate::common::device::fixture::Family;
use crate::common::device::qwen4::Cfg4;
use crate::common::device::qwen4::Kinds4;
use crate::common::device::qwen35::Cfg35;
use crate::common::device::{fixture, qwen4, qwen35};
use crate::common::{Arch, CTX, MatCheck, Quant};
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::expert_place::{ResizeReport, SwapReport};
use strata_hip::model4::HipQwen4;
use strata_hip::model35::HipQwen35;
use strata_hip::moe::{HipMoe, MoeFamily};
use strata_hip::{ExpertStats, Hip, HipError};

pub fn fixture_set(arch: Arch, quant: Quant) -> (GgufSet, usize) {
    let seed = 11;
    match arch {
        Arch::Qwen3 | Arch::Qwen2 | Arch::Mixtral => {
            let family = match arch {
                Arch::Qwen3 => Family::Qwen3Moe,
                Arch::Qwen2 => Family::Qwen2Moe,
                _ => Family::Mixtral,
            };
            let weight = match quant {
                Quant::Plain => GgmlType::F32,
                Quant::Mixed => GgmlType::Q4K,
            };
            let cfg = Cfg {
                weight,
                ..Cfg::base(family, seed)
            };
            (
                GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf"),
                cfg.n_layer,
            )
        }
        Arch::Qwen35 => {
            let kinds = match quant {
                Quant::Plain => Kinds4::a(),
                Quant::Mixed => Kinds4::b(),
            };
            let cfg = Cfg35::base(seed, kinds, GgmlType::Bf16);
            (
                GgufSet::from_bytes(qwen35::write(&cfg)).expect("fixture gguf"),
                cfg.n_layer,
            )
        }
        Arch::Qwen4 => {
            let kinds = match quant {
                Quant::Plain => Kinds4::a(),
                Quant::Mixed => Kinds4::b(),
            };
            let cfg = Cfg4::base(seed, kinds, GgmlType::Bf16);
            (
                GgufSet::from_bytes(qwen4::write(&cfg)).expect("fixture gguf"),
                cfg.n_layer,
            )
        }
    }
}

/// The `qwen4exp` fixture with `ne` experts per layer (the default 8 sits under the host cache's 8-slot live floor, so
/// a shrink test needs more).
pub fn fixture_set_qwen4_experts(ne: usize) -> (GgufSet, usize) {
    let cfg = Cfg4 {
        ne,
        ..Cfg4::base(11, Kinds4::b(), GgmlType::Bf16)
    };
    (
        GgufSet::from_bytes(qwen4::write(&cfg)).expect("fixture gguf"),
        cfg.n_layer,
    )
}

/// The deterministic token script of the expert harnesses: each request consumes the next tokens (prefill, then
/// single-token forwards).
pub const TOKENS: [u32; 32] = [
    5, 17, 3, 90, 41, 41, 8, 63, 12, 7, 22, 30, 58, 2, 77, 19, 44, 9, 88, 51, 26, 73, 14, 60, 33,
    66, 4, 85, 29, 11, 70, 48,
];

#[allow(clippy::large_enum_variant)] // a test-only handle, one per run
pub enum Model<'a> {
    Moe(HipMoe<'a>),
    Qwen35(HipQwen35<'a>),
    Qwen4(HipQwen4<'a>),
}

impl Model<'_> {
    pub fn hip(&self) -> &Hip {
        match self {
            Self::Moe(m) => m.hip(),
            Self::Qwen35(m) => m.hip(),
            Self::Qwen4(m) => m.hip(),
        }
    }

    pub fn prefill(&mut self, t: &[u32]) {
        let r = match self {
            Self::Moe(m) => m.prefill(t),
            Self::Qwen35(m) => m.prefill(t),
            Self::Qwen4(m) => m.prefill(t),
        };
        r.expect("prefill");
    }

    pub fn forward(&mut self, t: u32) -> Vec<f32> {
        let r = match self {
            Self::Moe(m) => m.forward(t),
            Self::Qwen35(m) => m.forward(t),
            Self::Qwen4(m) => m.forward(t),
        };
        r.expect("forward")
    }

    pub fn routes(&self) -> Vec<u64> {
        let r = match self {
            Self::Moe(m) => m.take_route_counts(),
            Self::Qwen35(m) => m.take_route_counts(),
            Self::Qwen4(m) => m.take_route_counts(),
        };
        r.expect("route counts")
            .expect("counting is on for a placed model")
    }

    pub fn shrink(&mut self, counts: &[u64], need: u64) -> Result<ResizeReport, HipError> {
        match self {
            Self::Moe(m) => m.expert_shrink_pass(counts, need),
            Self::Qwen35(m) => m.expert_shrink_pass(counts, need),
            Self::Qwen4(m) => m.expert_shrink_pass(counts, need),
        }
    }

    pub fn grow(&mut self, counts: &[u64], max: u64) -> Result<ResizeReport, HipError> {
        match self {
            Self::Moe(m) => m.expert_grow_pass(counts, max),
            Self::Qwen35(m) => m.expert_grow_pass(counts, max),
            Self::Qwen4(m) => m.expert_grow_pass(counts, max),
        }
    }

    pub fn pass(&mut self, counts: &[u64], max: usize) -> Result<SwapReport, HipError> {
        match self {
            Self::Moe(m) => m.expert_swap_pass(counts, max),
            Self::Qwen35(m) => m.expert_swap_pass(counts, max),
            Self::Qwen4(m) => m.expert_swap_pass(counts, max),
        }
    }

    pub fn take_stats(&mut self) -> Option<ExpertStats> {
        match self {
            Self::Moe(m) => m.take_expert_stats(),
            Self::Qwen35(m) => m.take_expert_stats(),
            Self::Qwen4(m) => m.take_expert_stats(),
        }
    }
}

pub fn load<'a>(arch: Arch, hip: Hip, set: &'a GgufSet, n_layer: usize) -> Model<'a> {
    match arch {
        Arch::Qwen3 => {
            Model::Moe(HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Qwen3).expect("load"))
        }
        Arch::Qwen2 => {
            Model::Moe(HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Qwen2).expect("load"))
        }
        Arch::Mixtral => Model::Moe(
            HipMoe::load_split(hip, set, CTX, n_layer, MoeFamily::Mixtral).expect("load"),
        ),
        Arch::Qwen35 => Model::Qwen35(HipQwen35::load_split(hip, set, CTX, n_layer).expect("load")),
        Arch::Qwen4 => {
            let mask = vec![true; n_layer];
            Model::Qwen4(HipQwen4::load_split(hip, set, CTX, &mask).expect("load"))
        }
    }
}

pub trait PlacementTrace {
    fn placement_parts(&self) -> (&[bool], &[bool], &[MatCheck]);
}

/// The checks every placement after a pass or resize must pass: the tables are a fresh load's, and the bytes are right.
pub fn assert_fresh_placement(
    after: &impl PlacementTrace,
    fresh: &impl PlacementTrace,
    mask: &[bool],
    what: &str,
) {
    let (after_table, after_report, after_mats) = after.placement_parts();
    let (fresh_table, _, fresh_mats) = fresh.placement_parts();
    assert_eq!(
        after_table, mask,
        "{what}: the tables hold the expected residents"
    );
    assert_eq!(
        after_report, mask,
        "{what}: the report's resident list agrees with the tables"
    );
    assert_eq!(
        fresh_table, mask,
        "{what}: the fresh load holds the same residents"
    );
    assert_eq!(after_mats.len(), fresh_mats.len(), "{what}: matrix count");
    for (a, f) in after_mats.iter().zip(fresh_mats) {
        assert_eq!(
            (a.layer, a.matrix),
            (f.layer, f.matrix),
            "{what}: matrix order"
        );
        assert_eq!(
            a.on_host, f.on_host,
            "{what}: layer {} {}: the host/device split",
            a.layer, a.matrix
        );
    }
    for m in after_mats.iter().chain(fresh_mats) {
        assert!(
            m.dev_ok,
            "{what}: layer {} matrix {}: the device table is not the host map",
            m.layer, m.matrix
        );
        assert!(
            m.bytes_ok,
            "{what}: layer {} matrix {}: an entry's bytes differ from the file",
            m.layer, m.matrix
        );
        assert!(
            m.home_ok,
            "{what}: layer {} matrix {}: a home entry is not home + e * per_expert",
            m.layer, m.matrix
        );
    }
}
