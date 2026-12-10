//! The device top-K of a logits row (`Hip::logits_topk`, S05-R014) against a host replica of the sampler's candidate
//! selection (larger value first, lower id on ties, NaN and -inf never candidates), bit for bit, and the first
//! non-finite id. The timing probe is ignored.
#![allow(missing_docs)]

mod common;
use common::hip_or_skip;
use strata_hip::{Hip, f32_buffer, f32_buffer_of};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// The sampler's selection (`strata_reference::sampler` `top_candidates` without penalties): ids and value bits.
fn host_top(x: &[f32], k: usize) -> Vec<(usize, u32)> {
    let before = |a: (f32, usize), b: (f32, usize)| a.0 > b.0 || (a.0 == b.0 && a.1 < b.1);
    let mut top: Vec<(f32, usize)> = Vec::new();
    for (v, &s) in x.iter().enumerate() {
        if s.is_nan() || s == f32::NEG_INFINITY {
            continue;
        }
        if top.len() == k && !before((s, v), top[k - 1]) {
            continue;
        }
        let at = top.partition_point(|&e| before(e, (s, v)));
        top.insert(at, (s, v));
        top.truncate(k);
    }
    top.iter().map(|&(s, v)| (v, s.to_bits())).collect()
}

fn device_top(hip: &Hip, x: &[f32], k: usize) -> (Vec<(usize, u32)>, i32) {
    let xb = f32_buffer_of(hip, x).expect("row");
    let scratch = f32_buffer(hip, Hip::logits_topk_scratch(x.len()).max(1)).expect("scratch");
    let out = f32_buffer(hip, 2 + 2 * k).expect("out");
    hip.logits_topk(&xb, x.len(), k, &scratch, &out)
        .expect("topk");
    let o: Vec<i32> = hip
        .download(&out, (2 + 2 * k) * 4)
        .expect("download")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    let count = o[0] as usize;
    let list = (0..count)
        .map(|r| (o[2 + r] as usize, o[2 + k + r] as u32))
        .collect();
    (list, o[1])
}

fn row(rng: &mut Rng, n: usize, mode: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let u = rng.unit();
            match mode {
                0 => u * 40.0 - 20.0,
                1 => (u * 4.0).floor(),
                2 => 1.5,
                3 => match rng.next() % 6 {
                    0 => f32::NEG_INFINITY,
                    1 => -0.0,
                    2 => 0.0,
                    _ => u - 0.5,
                },
                4 => f32::NEG_INFINITY,
                5 => i as f32 * 1e-3,
                _ => -(i as f32),
            }
        })
        .collect()
}

// covers S05-R014
#[test]
fn the_device_candidates_are_the_sampler_selection_bit_for_bit() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng(0x7091_c0de_5eed_0042);
    let mut cases = 0;
    for n in [
        1usize, 7, 64, 65, 2047, 2048, 2049, 70_001, 248_320, 262_144,
    ] {
        for mode in 0..7 {
            let x = row(&mut rng, n, mode);
            for k in [1usize, 2, 20, 63, 64] {
                let (got, bad) = device_top(&hip, &x, k);
                // -inf rows (modes 3 and 4) are refused by the server: the first one is named
                let want_bad = x
                    .iter()
                    .position(|v| !v.is_finite())
                    .map_or(i32::MAX, |i| i as i32);
                assert_eq!(bad, want_bad, "n {n} mode {mode}: the first non-finite id");
                assert_eq!(got, host_top(&x, k), "n {n} mode {mode} k {k}");
                cases += 1;
            }
        }
    }
    assert!(cases >= 350, "{cases}");
}

// covers S05-R014
#[test]
fn the_device_names_the_first_non_finite_value() {
    let Some(hip) = hip_or_skip() else { return };
    let n = 248_320usize;
    for (at, v) in [
        (0usize, f32::NAN),
        (5, f32::INFINITY),
        (2048, f32::NEG_INFINITY),
        (100_000, f32::NAN),
        (n - 1, f32::INFINITY),
    ] {
        let mut x: Vec<f32> = (0..n).map(|i| (i % 1000) as f32 * 0.01).collect();
        x[at] = v;
        // a later one too: the first must be named
        x[(at + 77_777) % n] = f32::NAN;
        let first = at.min((at + 77_777) % n);
        let (_, bad) = device_top(&hip, &x, 20);
        assert_eq!(bad, first as i32, "non-finite at {at}");
    }
}

/// End to end, one decode boundary each way, back to back: the old path (the pinned 1 MB row, the chunked finite check,
/// the host sampler at the GGUF defaults) against the new one (top-K launches, sync, the pinned 168-byte read, the
/// sampler on the list).
#[test]
#[ignore = "timing probe"]
fn logits_topk_end_to_end_time() {
    use strata_engine::sampler::{SamplerParams, sample_token, sample_token_top};
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng(5);
    let n = 248_320usize;
    let x = row(&mut rng, n, 0);
    let xb = f32_buffer_of(&hip, &x).expect("row");
    let staging = hip.buffer_host_uninit(n * 4).expect("staging");
    let scratch = f32_buffer(&hip, Hip::logits_topk_scratch(n)).expect("scratch");
    let out = hip.buffer_host_uninit((2 + 2 * 64) * 4).expect("out");
    for (name, p) in [
        (
            "greedy",
            SamplerParams {
                temperature: 0.0,
                ..SamplerParams::default()
            },
        ),
        (
            "defaults",
            SamplerParams {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                ..SamplerParams::default()
            },
        ),
    ] {
        let k = strata_engine::sampler::top_k_for(&p).expect("neutral");
        for _ in 0..2 {
            let reps = 300u32;
            let t = std::time::Instant::now();
            let mut a = 0u64;
            for r in 0..reps {
                let row = hip.download_f32_pinned(&xb, n, &staging).expect("row");
                assert!(
                    row.chunks(256)
                        .all(|c| c.iter().fold(true, |acc, v| acc & v.is_finite()))
                );
                a += u64::from(sample_token(&row, &[], &p, u64::from(r)).expect("sample"));
            }
            let old = t.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
            let t = std::time::Instant::now();
            let mut b = 0u64;
            for r in 0..reps {
                let top = hip
                    .logits_topk_read(&xb, n, k, &scratch, &out)
                    .expect("top");
                b += u64::from(
                    sample_token_top(&top.candidates, n, &p, u64::from(r)).expect("sample"),
                );
            }
            let new = t.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
            assert_eq!(a, b, "the same picks");
            println!("{name}: full row {old:.1} us, top-{k} {new:.1} us a token");
        }
    }
}

#[test]
#[ignore = "timing probe"]
fn logits_topk_time() {
    let Some(hip) = hip_or_skip() else { return };
    let mut rng = Rng(3);
    let n = 248_320usize;
    let x = row(&mut rng, n, 0);
    let xb = f32_buffer_of(&hip, &x).expect("row");
    let scratch = f32_buffer(&hip, Hip::logits_topk_scratch(n)).expect("scratch");
    for k in [1usize, 20, 64] {
        let out = f32_buffer(&hip, 2 + 2 * k).expect("out");
        hip.logits_topk(&xb, n, k, &scratch, &out).expect("warm");
        hip.sync().expect("sync");
        let reps = 200;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            hip.logits_topk(&xb, n, k, &scratch, &out).expect("topk");
        }
        hip.sync().expect("sync");
        let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
        let t = std::time::Instant::now();
        let _ = hip.download(&out, (2 + 2 * k) * 4).expect("download");
        let dl = t.elapsed().as_secs_f64() * 1e6;
        println!("k {k}: {us:.1} us a row (two launches), readback {dl:.1} us");
    }
}
