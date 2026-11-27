//! The int8 matrix-core prompt-chunk product (`native_mmq_wmma_kernel`) against a scalar reference on random Q2_0 and PQ2_0
//! weights and random Q8_1 rows, with token counts that are not a multiple of the 128-token tile.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use strata_gguf::GgmlType;

use crate::{Hip, f32_buffer, f32_buffer_of};

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
    fn unit(&mut self) -> f32 {
        (self.next() as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn half_to_f32(h: u16) -> f32 {
    let (s, e, m) = (
        (h >> 15) & 1,
        i32::from((h >> 10) & 31),
        f32::from(h & 1023),
    );
    let v = if e == 0 {
        m * 2f32.powi(-24)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    };
    if s == 1 { -v } else { v }
}

// covers S17-R009
#[test]
fn the_int8_matrix_core_product_equals_a_scalar_reference() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut r = Lcg(99);
    for (kind, group, bytes) in [
        (GgmlType::Pq2_0, 128usize, 34usize),
        (GgmlType::Q2_0, 64, 18),
    ] {
        for (n_in, n_out, ntok) in [
            (256usize, 64usize, 5usize),
            (384, 128, 130),
            (640, 64, 257),
            (256, 128, 1),
            (512, 128, 16),
            (384, 64, 17),
            // long K on a narrow matrix: the split-K form (three to four splits) and its fixed-order sum
            (6144, 64, 3),
            (17408, 128, 7),
        ] {
            // weights: a finite f16 scale (small exponent, either sign) then random 2-bit codes
            let groups = n_in / group * n_out;
            let mut w = Vec::with_capacity(groups * bytes);
            for _ in 0..groups {
                let d = ((r.next() & 0x8000) as u16) | (0x2c00 + (r.next() & 0x03ff) as u16);
                w.extend_from_slice(&d.to_le_bytes());
                for _ in 0..bytes - 2 {
                    w.push((r.next() & 0xff) as u8);
                }
            }
            let x: Vec<f32> = (0..n_in * ntok).map(|_| r.unit() * 3.0).collect();
            let wb = hip.buffer(&w).unwrap();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let xq = hip.alloc(Hip::q8_1_rows_bytes(n_in, ntok)).unwrap();
            hip.quantize_q8_1(&xb, &xq, n_in, ntok).unwrap();
            let y = f32_buffer(&hip, n_out * ntok).unwrap();
            hip.mmq_rows(kind, &wb, &xq, &y, (n_in, n_out), ntok)
                .unwrap();
            let got = hip.download_f32(&y, n_out * ntok).unwrap();
            // reference from the very Q8_1 bytes the kernel read
            let q = hip.download(&xq, Hip::q8_1_rows_bytes(n_in, ntok)).unwrap();
            let per_row = n_in / 32;
            let mut worst = 0f64;
            let mut scale = 0f64;
            for t in 0..ntok {
                for row in 0..n_out {
                    let mut sum = 0f64;
                    for b in 0..per_row {
                        let blk = &q[(t * per_row + b) * 36..][..36];
                        let da = f64::from(half_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                        let mut isum = 0i64;
                        for k in 0..32 {
                            let e = b * 32 + k;
                            let g = row * (n_in / group) + e / group;
                            let gb = &w[g * bytes..][..bytes];
                            let j = e % group;
                            let code = i64::from((gb[2 + j / 4] >> (2 * (j % 4))) & 3) - 1;
                            isum += code * i64::from(blk[4 + k] as i8);
                        }
                        let gb = &w[(row * (n_in / group) + b * 32 / group) * bytes..][..2];
                        let dw = f64::from(half_to_f32(u16::from_le_bytes([gb[0], gb[1]])));
                        sum += dw * da * isum as f64;
                    }
                    worst = worst.max((sum - f64::from(got[t * n_out + row])).abs());
                    scale = scale.max(sum.abs());
                }
            }
            assert!(
                worst <= 1e-4 * scale.max(1.0),
                "{kind:?} n_in {n_in} n_out {n_out} tokens {ntok}: worst {worst} against {scale}"
            );
        }
    }
}

// covers S17-R009
#[test]
fn the_prompt_chunk_product_with_one_activation_scale_per_128_values_equals_a_scalar_reference() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    hip.set_fast_matvec(true);
    let mut r = Lcg(5);
    for (kind, group, bytes) in [
        (GgmlType::Pq2_0, 128usize, 34usize),
        (GgmlType::Q2_0, 64, 18),
    ] {
        for (n_in, n_out, ntok) in [(256usize, 64usize, 17usize), (384, 128, 70), (640, 64, 130)] {
            let groups = n_in / group * n_out;
            let mut w = Vec::with_capacity(groups * bytes);
            for _ in 0..groups {
                let d = ((r.next() & 0x8000) as u16) | (0x2c00 + (r.next() & 0x03ff) as u16);
                w.extend_from_slice(&d.to_le_bytes());
                for _ in 0..bytes - 2 {
                    w.push((r.next() & 0xff) as u8);
                }
            }
            let x: Vec<f32> = (0..n_in * ntok).map(|_| r.unit() * 3.0).collect();
            let wb = hip.buffer(&w).unwrap();
            let xb = f32_buffer_of(&hip, &x).unwrap();
            let y = f32_buffer(&hip, n_out * ntok).unwrap();
            hip.mmq_f32(kind, &wb, &xb, &y, n_in, n_out, ntok).unwrap();
            let got = hip.download_f32(&y, n_out * ntok).unwrap();
            // the reference quantises like the kernel: per 128 values, d = amax / 127, q = round(x / d)
            let mut worst = 0f64;
            let mut scale = 0f64;
            for t in 0..ntok {
                let xr = &x[t * n_in..(t + 1) * n_in];
                let mut q = vec![0i64; n_in];
                let mut da = vec![0f64; n_in / 128];
                for b in 0..n_in / 128 {
                    let amax = xr[b * 128..(b + 1) * 128]
                        .iter()
                        .fold(0f32, |m, v| m.max(v.abs()));
                    let d = amax / 127.0;
                    da[b] = f64::from(d);
                    for k in 0..128 {
                        let v = xr[b * 128 + k];
                        q[b * 128 + k] = if amax == 0.0 {
                            0
                        } else {
                            (v / d).round().clamp(-127.0, 127.0) as i64
                        };
                    }
                }
                for row in 0..n_out {
                    let mut sum = 0f64;
                    for gi in 0..n_in / group {
                        let gb = &w[(row * (n_in / group) + gi) * bytes..][..bytes];
                        let dw = f64::from(half_to_f32(u16::from_le_bytes([gb[0], gb[1]])));
                        let mut isum = 0i64;
                        for j in 0..group {
                            let code = i64::from((gb[2 + j / 4] >> (2 * (j % 4))) & 3) - 1;
                            isum += code * q[gi * group + j];
                        }
                        sum += dw * da[gi * group / 128] * isum as f64;
                    }
                    worst = worst.max((sum - f64::from(got[t * n_out + row])).abs());
                    scale = scale.max(sum.abs());
                }
            }
            assert!(
                worst <= 2e-4 * scale.max(1.0),
                "{kind:?} n_in {n_in} n_out {n_out} tokens {ntok}: worst {worst} against {scale}"
            );
        }
    }
}

// covers S17-R009: a verify window on the per-128 activation format, with the K loop split over workgroups
#[test]
fn the_few_token_per_128_product_with_split_k_equals_a_scalar_reference() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    hip.set_fast_matvec(true);
    let mut r = Lcg(77);
    for (kind, group, bytes) in [
        (GgmlType::Pq2_0, 128usize, 34usize),
        (GgmlType::Q2_0, 64, 18),
    ] {
        for (n_in, n_out, ntok) in [
            (640usize, 64usize, 5usize),
            (6144, 64, 3),
            (6144, 128, 8),
            (17408, 128, 7),
            (1024, 64, 1),
        ] {
            let groups = n_in / group * n_out;
            let mut w = Vec::with_capacity(groups * bytes);
            for _ in 0..groups {
                let d = ((r.next() & 0x8000) as u16) | (0x2c00 + (r.next() & 0x03ff) as u16);
                w.extend_from_slice(&d.to_le_bytes());
                for _ in 0..bytes - 2 {
                    w.push((r.next() & 0xff) as u8);
                }
            }
            let x: Vec<f32> = (0..n_in * ntok).map(|_| r.unit() * 3.0).collect();
            // the activations quantised on the host the way the kernels do: per 128 values d = amax / 127, q = round(x / d), laid
            // out as the device format (a float scale, 12 bytes of padding, 128 int8 quants)
            let mut xq = Vec::with_capacity(ntok * n_in / 128 * 144);
            let mut q = vec![0i64; n_in * ntok];
            let mut da = vec![0f64; ntok * n_in / 128];
            for t in 0..ntok {
                for b in 0..n_in / 128 {
                    let at = t * n_in + b * 128;
                    let amax = x[at..at + 128].iter().fold(0f32, |m, v| m.max(v.abs()));
                    let d = amax / 127.0;
                    da[t * (n_in / 128) + b] = f64::from(d);
                    xq.extend_from_slice(&d.to_le_bytes());
                    xq.extend_from_slice(&[0u8; 12]);
                    for k in 0..128 {
                        let v = if amax == 0.0 {
                            0
                        } else {
                            (x[at + k] / d).round().clamp(-127.0, 127.0) as i64
                        };
                        q[at + k] = v;
                        xq.push(v as i8 as u8);
                    }
                }
            }
            let wb = hip.buffer(&w).unwrap();
            let xqb = hip.buffer(&xq).unwrap();
            let y = f32_buffer(&hip, n_out * ntok).unwrap();
            hip.mmq128_pre(kind, &wb, &xqb, &y, (n_in, n_out), ntok)
                .unwrap();
            let got = hip.download_f32(&y, n_out * ntok).unwrap();
            let mut worst = 0f64;
            let mut scale = 0f64;
            for t in 0..ntok {
                for row in 0..n_out {
                    let mut sum = 0f64;
                    for gi in 0..n_in / group {
                        let gb = &w[(row * (n_in / group) + gi) * bytes..][..bytes];
                        let dw = f64::from(half_to_f32(u16::from_le_bytes([gb[0], gb[1]])));
                        let mut isum = 0i64;
                        for j in 0..group {
                            let code = i64::from((gb[2 + j / 4] >> (2 * (j % 4))) & 3) - 1;
                            isum += code * q[t * n_in + gi * group + j];
                        }
                        sum += dw * da[t * (n_in / 128) + gi * group / 128] * isum as f64;
                    }
                    worst = worst.max((sum - f64::from(got[t * n_out + row])).abs());
                    scale = scale.max(sum.abs());
                }
            }
            assert!(
                worst <= 2e-4 * scale.max(1.0),
                "{kind:?} n_in {n_in} n_out {n_out} tokens {ntok}: worst {worst} against {scale}"
            );
        }
    }
}

/// Timing only (run with `--ignored --nocapture`): the few-token int8 kernel on one FFN-sized PQ2_0 matrix in isolation, the
/// achieved weight bandwidth against a device copy of the same bytes.
#[test]
#[ignore = "timing"]
fn the_few_token_kernel_in_isolation_reads_weights_at() {
    if !Hip::is_available() {
        return;
    }
    let hip = Hip::open().expect("open");
    let mut r = Lcg(5);
    let (n_in, n_out) = (5120usize, 17408usize);
    let groups = n_in / 128 * n_out;
    let mut w = Vec::with_capacity(groups * 34);
    for _ in 0..groups {
        let d = 0x2c00u16 + (r.next() & 0x03ff) as u16;
        w.extend_from_slice(&d.to_le_bytes());
        for _ in 0..32 {
            w.push((r.next() & 0xff) as u8);
        }
    }
    let wb = hip.buffer(&w).unwrap();
    let bytes = w.len();
    // two other matrices so consecutive launches do not hit a warm L2 (the model's layers read 64 different ones)
    let others: Vec<_> = (0..6).map(|_| hip.buffer(&w).unwrap()).collect();
    {
        // reference: a device copy of the same bytes (reads them once, writes them once), as f32 words
        let words = bytes / 4;
        let (a, b) = (hip.alloc(words * 4).unwrap(), hip.alloc(words * 4).unwrap());
        for _ in 0..3 {
            hip.copy_span(&a, 0, &b, 0, words).unwrap();
        }
        hip.sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..200 {
            hip.copy_span(&a, 0, &b, 0, words).unwrap();
        }
        hip.sync().unwrap();
        let us = t.elapsed().as_secs_f64() / 200.0 * 1e6;
        println!(
            "copy of the same bytes: {us:.1} us, {:.0} GB/s read + {:.0} GB/s write",
            bytes as f64 / us / 1e3,
            bytes as f64 / us / 1e3
        );
    }
    {
        // the GPU clock ramps over about 60 ms of load: spin on the copy for 400 ms first so the rows below are steady-state
        let words = bytes / 4;
        let (a, b) = (hip.alloc(words * 4).unwrap(), hip.alloc(words * 4).unwrap());
        let t = std::time::Instant::now();
        while t.elapsed().as_millis() < 400 {
            for _ in 0..50 {
                hip.copy_span(&a, 0, &b, 0, words).unwrap();
            }
            hip.sync().unwrap();
        }
    }
    for ntok in [1usize, 2, 4, 8, 256] {
        let x: Vec<f32> = (0..n_in * ntok).map(|_| r.unit() * 3.0).collect();
        let xb = f32_buffer_of(&hip, &x).unwrap();
        let xq = hip.alloc(Hip::q8_1_rows_bytes(n_in, ntok)).unwrap();
        hip.quantize_q8_1(&xb, &xq, n_in, ntok).unwrap();
        let y = f32_buffer(&hip, n_out * ntok.max(8) * 8).unwrap();
        for _ in 0..3 {
            hip.mmq_rows(GgmlType::Pq2_0, &wb, &xq, &y, (n_in, n_out), ntok)
                .unwrap();
        }
        hip.sync().unwrap();
        let n = 200;
        let t = std::time::Instant::now();
        for i in 0..n {
            let m = if i % 7 == 6 { &wb } else { &others[i % 7] };
            hip.mmq_rows(GgmlType::Pq2_0, m, &xq, &y, (n_in, n_out), ntok)
                .unwrap();
        }
        hip.sync().unwrap();
        let us = t.elapsed().as_secs_f64() / n as f64 * 1e6;
        if ntok == 1 {
            // the decode kernel (one column) on the same matrix, as the model runs it
            let t = std::time::Instant::now();
            for i in 0..n {
                let m = if i % 7 == 6 { &wb } else { &others[i % 7] };
                hip.mmvq_pre(GgmlType::Pq2_0, m, 0, &xq, &y, n_in, n_out)
                    .unwrap();
            }
            hip.sync().unwrap();
            let us = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            println!(
                "decode kernel (1 column): {us:.1} us per launch, {:.0} GB/s of weights",
                bytes as f64 / us / 1e3
            );
        }
        {
            // the per-128 activation-scale kernel at the same token count (activations already quantised: zeros here, timing only)
            let q = hip.alloc(ntok * (n_in / 128) * 144).unwrap();
            for _ in 0..3 {
                hip.mmq128_pre(GgmlType::Pq2_0, &wb, &q, &y, (n_in, n_out), ntok)
                    .unwrap();
            }
            hip.sync().unwrap();
            let t = std::time::Instant::now();
            for i in 0..n {
                let m = if i % 7 == 6 { &wb } else { &others[i % 7] };
                hip.mmq128_pre(GgmlType::Pq2_0, m, &q, &y, (n_in, n_out), ntok)
                    .unwrap();
            }
            hip.sync().unwrap();
            let us = t.elapsed().as_secs_f64() / n as f64 * 1e6;
            println!(
                "ntok {ntok} per-128 kernel: {us:.1} us per launch, {:.0} GB/s of weights",
                bytes as f64 / us / 1e3
            );
        }
        println!(
            "ntok {ntok}: {us:.1} us per launch, {:.0} GB/s of weights ({} MB)",
            bytes as f64 / us / 1e3,
            bytes >> 20
        );
    }
}
