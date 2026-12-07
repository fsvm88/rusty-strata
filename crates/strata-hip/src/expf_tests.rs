//! S19-R128: the device `expf_libm` (float-float evaluation with a double-precision fallback) returns the bits of
//! `expf_libm_dp` (the double-precision port of the host C library's `expf` it replaced) on every float input: the test
//! sweeps all 2^32 bit patterns (about 0.3 s of device time; a margin of 2^-60 instead of 2^-40 leaves 4 of them wrong,
//! which a sample would miss), and checks that the fast path takes all but a sliver of the inputs prompts produce.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use crate::{Hip, HipError, check, ffi};

/// What the check kernel counted over a run of bit patterns.
#[derive(Debug, PartialEq, Eq)]
struct ExpCheck {
    /// Inputs whose two results differ.
    mismatches: u64,
    /// The smallest differing bit pattern.
    first: Option<u32>,
    /// Inputs the fast path handed to the double path.
    fallbacks: u64,
}

impl Hip {
    /// Compares `expf_libm` with `expf_libm_dp` on the bit patterns `lo + i * stride` (wrapping) for `i < count`.
    fn expf_check(&self, lo: u32, stride: u32, count: u64) -> Result<ExpCheck, HipError> {
        let mut init = Vec::with_capacity(24);
        for v in [0u64, u64::MAX, 0] {
            init.extend_from_slice(&v.to_le_bytes());
        }
        let out = self.buffer(&init)?;
        // SAFETY: `out` holds the three u64 counters the kernel updates.
        check("expf check", unsafe {
            ffi::strata_hip_expf_check(lo, stride, count, out.ptr.cast(), self.stream)
        })?;
        self.sync()?;
        let b = self.download(&out, 24)?;
        let word = |i: usize| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().expect("8 bytes"));
        Ok(ExpCheck {
            mismatches: word(0),
            first: u32::try_from(word(1)).ok(),
            fallbacks: word(2),
        })
    }
}

fn open() -> Option<Hip> {
    Hip::is_available().then(|| Hip::open().expect("open"))
}

// covers S19-R128
#[test]
fn the_float_float_expf_is_the_double_port_bit_for_bit_on_every_input() {
    let Some(hip) = open() else { return };
    let t = std::time::Instant::now();
    let (mut mismatches, mut first, mut fallbacks) = (0u64, None::<u32>, 0u64);
    // 2^24 patterns a launch keeps each kernel short
    for part in 0u32..256 {
        let c = hip.expf_check(part << 24, 1, 1 << 24).unwrap();
        mismatches += c.mismatches;
        first = match (first, c.first) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        fallbacks += c.fallbacks;
    }
    eprintln!(
        "expf_libm vs expf_libm_dp, all 2^32 inputs: {mismatches} differ (first {first:x?}), {fallbacks} fell back, {:.1} s",
        t.elapsed().as_secs_f64()
    );
    assert_eq!(mismatches, 0, "first differing input {first:x?}");
    // where activations, gates and softmax arguments live, 2^22 consecutive patterns from each start: the fast path takes
    // all but a sliver (about one input in 2^15 sits near a rounding boundary or at |r| = 1/2)
    for start in [0.5f32, 1.0, 3.0, 20.0, -0.5, -1.0, -3.0, -20.0, 1e-3, -1e-3] {
        let c = hip.expf_check(start.to_bits(), 1, 1 << 22).unwrap();
        assert!(
            c.fallbacks < (1 << 22) / 1000,
            "from {start}: {} fallbacks",
            c.fallbacks
        );
    }
}
