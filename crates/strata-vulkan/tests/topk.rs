//! S05-R014: the device top-K kernel against the CPU selection order.
mod common;
use common::device;
use strata_vulkan::topk::{Top, TopK};

const NAN: f32 = f32::NAN;

fn row(n: usize, mode: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = (x >> 40) as f32 / (1u64 << 24) as f32;
            match mode {
                0 => u * 30.0 - 10.0,
                // ties everywhere
                1 => (u * 3.0).floor(),
                2 => [f32::NEG_INFINITY, -0.0, 0.0, u, -u][(x % 5) as usize],
                3 => f32::NEG_INFINITY,
                4 => 2.0,
                // one NaN and one +inf among ordinary values
                5 if i == n / 2 => NAN,
                5 if i == n - 1 => f32::INFINITY,
                5 => -u,
                // subnormals
                _ => f32::from_bits((x % 7) as u32) * if x & 8 == 0 { 1.0 } else { -1.0 },
            }
        })
        .collect()
}

/// The sampler's selection written the obvious way: larger value first, lower id on equal values, NaN and -inf left out.
fn select_cpu(values: &[f32], k: usize) -> Top {
    let mut c: Vec<(f32, u32)> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_nan() && **v != f32::NEG_INFINITY)
        .map(|(i, &v)| (v, i as u32))
        .collect();
    // `partial_cmp` ties -0.0 with 0.0, as the sampler does
    c.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("no NaN").then(a.1.cmp(&b.1)));
    c.truncate(k);
    Top {
        candidates: c,
        first_bad: values
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
            .map(|(i, &v)| (i, v)),
    }
}

// covers S05-R014
#[test]
fn the_device_candidates_equal_the_cpu_selection() {
    let Some(vk) = device() else { return };
    let sizes = [1usize, 3, 63, 64, 65, 2047, 2048, 2049, 10_000, 248_320];
    let top = TopK::new(&vk, 248_320).expect("pipeline");
    for n in sizes {
        let buf = vk.buffer((n * 4) as u64).expect("row");
        for mode in 0..7 {
            let values = row(n, mode, (n + mode) as u64);
            vk.upload(&buf, bytemuck_le(&values).as_slice())
                .expect("upload");
            for k in [1usize, 2, 20, 64] {
                let got = top.run(&vk, &buf, n, k).expect("run");
                let want = select_cpu(&values, k);
                let bits =
                    |c: &[(f32, u32)]| c.iter().map(|&(v, i)| (v.to_bits(), i)).collect::<Vec<_>>();
                assert_eq!(
                    bits(&got.candidates),
                    bits(&want.candidates),
                    "n {n} mode {mode} k {k}"
                );
                assert_eq!(
                    got.first_bad.map(|(i, v)| (i, v.to_bits())),
                    want.first_bad.map(|(i, v)| (i, v.to_bits())),
                    "n {n} mode {mode} k {k}"
                );
            }
        }
    }
}

fn bytemuck_le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
