//! Helpers shared by the strata-vulkan kernel tests (each test binary uses a subset).
#![allow(dead_code)]

use strata_vulkan::{Buffer, Vulkan};

/// splitmix64.
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Push constants.
pub fn pc(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub fn device() -> Option<Vulkan> {
    let vk = Vulkan::new().ok();
    if vk.is_none() {
        eprintln!("SKIP: no Vulkan device with cooperative matrices");
    }
    vk
}

/// A buffer holding `data`.
pub fn buf(vk: &Vulkan, data: &[f32]) -> Buffer {
    let b = vk.buffer((data.len().max(1) * 4) as u64).expect("buffer");
    if !data.is_empty() {
        vk.upload(&b, &bytes(data)).expect("upload");
    }
    b
}
