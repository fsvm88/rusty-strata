//! Deterministic random cases for differential tests (S01/S11): a small xorshift generator and a block/activation
//! pair per type. Device test binaries can use the same cases as the pure reference without pulling a model loader.

use strata_gguf::GgmlType;

/// A small deterministic xorshift64 generator (tests only; not a statistical RNG).
pub struct Rng(u64);

impl Rng {
    /// A generator seeded with `seed` (zero is replaced).
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    /// The next 64-bit word.
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A uniform f32 in `[lo, hi)`.
    pub fn f32_in(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + (hi - lo) * u
    }

    /// `n` uniform f32 values in `[lo, hi)`.
    pub fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32_in(lo, hi)).collect()
    }

    /// One random block of `ty`, `layout(ty).bytes` long. The bytes are arbitrary: every reader must stay in bounds
    /// and produce a finite or non-finite f32, never panic.
    pub fn block(&mut self, ty: GgmlType) -> Vec<u8> {
        let n = ty.layout().bytes as usize;
        (0..n).map(|_| (self.next_u64() >> 24) as u8).collect()
    }
}
