//! S27-R032: `stream_read` takes its f64 sum of squares in 64 lanes, and keeps the CPU's serial sum's bits when the lanes' sum falls in the
//! same f32 mean. The serial path (`force_serial`, the CPU order on the device) is the oracle: the same rows must give the same bits
//! either way. Skips without a device, `glslc` or double precision in shaders.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_vulkan::nemochonk::stream_read_probe;
use strata_vulkan::{Vulkan, shader};

fn device() -> Option<Vulkan> {
    let vk = Vulkan::new()
        .ok()
        .filter(|vk| vk.float64() && shader("stream_read").is_some());
    if vk.is_none() {
        common::require::missing(
            "vulkan",
            "no device, no glslc or no double precision: stream_read is not run",
        );
    }
    vk
}

/// Deterministic values with a wide exponent range (so the lane sums and the serial sum really differ) when `wide`.
fn values(seed: &mut u64, len: usize, wide: bool) -> Vec<f32> {
    (0..len)
        .map(|_| {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            let u = (*seed >> 11) as f64 / (1u64 << 53) as f64;
            let mag = if wide {
                2f64.powf((u - 0.5) * 60.0)
            } else {
                0.5 + u
            };
            let sign = if *seed & 1 == 0 { 1.0 } else { -1.0 };
            (sign * mag) as f32
        })
        .collect()
}

#[test]
fn lane_sum_matches_serial_bits() {
    let Some(vk) = device() else { return };
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    // widths: 1 and 63 (fewer elements than lanes), 64 and 65 (one and two per lane), the sizes of real rows, and the widest
    for &e in &[1usize, 7, 63, 64, 65, 100, 127, 128, 129, 1000, 2048, 4064] {
        for &k in &[1usize, 3] {
            for &(first, own) in &[(false, false), (true, false), (false, true), (true, true)] {
                for &wide in &[false, true] {
                    let tokens = 2;
                    let x = values(&mut seed, tokens * k * e, wide);
                    let w = values(&mut seed, if own { tokens * k } else { k }, false);
                    let norm = values(&mut seed, e, false);
                    for &eps in &[1e-6f32, 1e-5] {
                        let fast = stream_read_probe(
                            &vk,
                            (&x, &w, &norm),
                            (e, k, tokens),
                            (first, own),
                            eps,
                            false,
                        )
                        .expect("fast path");
                        let serial = stream_read_probe(
                            &vk,
                            (&x, &w, &norm),
                            (e, k, tokens),
                            (first, own),
                            eps,
                            true,
                        )
                        .expect("serial path");
                        let fb: Vec<u32> = fast.iter().map(|v| v.to_bits()).collect();
                        let sb: Vec<u32> = serial.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(
                            fb, sb,
                            "e={e} k={k} first={first} own={own} wide={wide} eps={eps}: lane sum differs from the serial sum"
                        );
                    }
                }
            }
        }
    }
}
