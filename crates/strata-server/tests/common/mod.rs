//! Helpers shared by the strata-server integration tests. Each test file mounts this module with `mod common;` and imports what
//! it uses, so each helper is written once here rather than once per test file.
#![allow(dead_code)]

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
