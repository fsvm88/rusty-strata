//! Expert-placement helpers that need the synthetic fixture modules (loaded by the expert tests only).
#![allow(dead_code)]

use crate::common::device::fixture::Cfg;
use crate::common::device::fixture::Family;
use crate::common::device::qwen4::Cfg4;
use crate::common::device::qwen4::Kinds4;
use crate::common::device::qwen35::Cfg35;
use crate::common::device::{fixture, qwen4, qwen35};
use crate::common::{Arch, Quant};
use strata_gguf::GgmlType;
use strata_gguf::GgufSet;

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
