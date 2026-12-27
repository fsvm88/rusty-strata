/// The small u32 LCG used by the device tests: `next` is the high 24 bits of the state after one step.
pub struct Lcg(pub u32);

impl Lcg {
    /// Advances the state and returns its high 24 bits.
    #[allow(
        clippy::should_implement_trait,
        reason = "the test vectors call this step `next`"
    )]
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }

    /// The next value mapped to `-1.0..1.0`, in the same f32 operation order as the device tests.
    pub fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

/// FNV-1a over the bit patterns of an f32 slice.
pub fn fnv1a_f32(xs: &[f32]) -> u64 {
    xs.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
        (h ^ u64::from(x.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::{Lcg, fnv1a_f32};

    #[test]
    fn the_lcg_matches_independent_next_and_unit_vectors() {
        let mut r = Lcg(0x5eed);
        for want in [10_971_955, 7_898_111, 15_355_512, 3_398_642, 3_030_089] {
            assert_eq!(r.next(), want);
        }
        let mut r = Lcg(0x5eed);
        for want in [0x3e9daccc, 0xbd6f8020, 0x3f549cf0, 0xbf18481c, 0xbf23876e] {
            assert_eq!(r.unit().to_bits(), want);
        }
    }

    #[test]
    fn the_fnv_hash_matches_an_independent_vector() {
        assert_eq!(fnv1a_f32(&[1.0, -2.0, 0.5]), 0x5a5b33893b8f2fb7);
    }
}
