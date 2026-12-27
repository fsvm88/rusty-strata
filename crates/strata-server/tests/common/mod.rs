//! Helpers shared by the strata-server integration tests. Each test file mounts this module with `mod common;` and imports what
//! it uses, so each helper is written once here rather than once per test file.
#![allow(dead_code)]

use std::path::Path;

use strata_engine::attention::KvFormat;
use strata_server::device::{DeviceKind, DeviceRequest};

pub mod arch;
pub mod generation;
#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(feature = "hip")]
pub mod hip;
pub mod http;
pub mod logs;
pub mod mcp;
pub mod meta;
pub mod vram;

/// A device request with the defaults shared by the server tests. Callers override only the fields their case changes.
pub fn device_request<'a>(
    kind: DeviceKind,
    path: &'a Path,
    before_load: &'a [String],
) -> DeviceRequest<'a> {
    DeviceRequest {
        kind,
        path,
        name: "m",
        context: 256,
        vram_reserve_mib: 700,
        vram_budget_mib: None,
        lookup_draft: 0,
        mtp_path: None,
        kv: KvFormat::F32,
        rope_scaling: false,
        rope_args: Default::default(),
        gumbel: false,
        expert_cache_mib: None,
        kv_resident: None,
        mtp_draft_vocab: None,
        spec_adaptive: false,
        expert_adapt_every: None,
        expert_adapt_max_swaps: None,
        expert_profile_save: None,
        expert_profile_save_every: None,
        expert_profile: None,
        expert_segment_mib: None,
        vram_governor: None,
        mtp_tuning: Default::default(),
        before_load,
        lazy: false,
    }
}

pub const CALL: &str = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

pub const REST: &str = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

/// xorshift64*: the fixture writer's generator.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}
