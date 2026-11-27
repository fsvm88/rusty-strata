//! The int8 KV cache kernels of the native Vulkan engine: the quantising store (the reference engine's `KvStore::Int8` rule) and the split
//! attention that reads int8 cells with per-row scales, against a CPU softmax over the dequantised cache.
#![allow(missing_docs)]

use strata_vulkan::{Bind, Buffer, Vulkan, shader};

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.unit() * scale).collect()
    }
}

fn pc(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn buf(vk: &Vulkan, data: &[f32]) -> Buffer {
    let b = vk.buffer((data.len().max(1) * 4) as u64).expect("buffer");
    if !data.is_empty() {
        let raw: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        vk.upload(&b, &raw).expect("upload");
    }
    b
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// The reference rule: scale = max|x| / 127 (NaN for a non-finite row), q = round(x / scale) clamped to +-127.
fn quant_row(r: &[f32]) -> (Vec<i8>, f32) {
    let finite = r.iter().all(|f| f.is_finite());
    let max = r.iter().fold(0f32, |m, &f| m.max(f.abs()));
    let scale = if finite { max / 127.0 } else { f32::NAN };
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    (
        r.iter()
            .map(|&f| (f * inv).round().clamp(-127.0, 127.0) as i8)
            .collect(),
        scale,
    )
}

/// Records and runs one dispatch on a fresh recorder (the buffers outlive the submission).
fn run(vk: &Vulkan, name: &str, sg: Option<u32>, bufs: &[&Buffer], push: &[u8], groups: [u32; 3]) {
    let spv = shader(name).expect("shader");
    let pipe = vk
        .pipeline(spv, bufs.len() as u32, push.len() as u32, sg)
        .expect("pipeline");
    let binds: Vec<Bind> = bufs.iter().map(|b| Bind::all(b)).collect();
    let mut rec = vk.record().expect("record");
    vk.dispatch(&mut rec, &pipe, &binds, push, groups)
        .expect("dispatch");
    vk.finish(&rec).expect("finish");
    vk.submit(&rec).expect("submit");
    vk.free_recorder(rec);
    vk.free_pipeline(pipe);
}

#[test]
fn the_int8_store_and_split_attention_match_the_reference() {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let mut rng = Rng(5);
    let (n_head, n_kv, hd) = (12usize, 2usize, 256usize);
    let (pos0, t) = (1300usize, 3usize);
    let cells = pos0 + t;
    let rows = cells * n_kv;
    // a cache the store kernel builds from f32 rows: the history in one call, then the chunk at pos0 (a zero row and a spread of scales)
    let mut k = rng.vec(rows * hd, 1.0);
    let mut v = rng.vec(rows * hd, 1.0);
    for r in 0..rows {
        let amp = 0.1 + (r % 7) as f32;
        for d in 0..hd {
            k[r * hd + d] *= amp;
            v[r * hd + d] *= 1.0 / amp;
        }
    }
    k[5 * hd..6 * hd].fill(0.0);
    let mut cache = Vec::new(); // (q bytes, scales) for K then V
    for src in [&k, &v] {
        let sbuf = buf(&vk, src);
        let qbuf = vk.buffer((rows * hd) as u64).expect("q");
        let cbuf = vk.buffer((rows * 4) as u64).expect("scales");
        // history rows 0..pos0*n_kv at pos 0, the chunk after it
        run(
            &vk,
            "kv_store_i8",
            None,
            &[&sbuf, &qbuf, &cbuf],
            &pc(&[n_kv as u32, 0]),
            [(rows) as u32, 1, 1],
        );
        let q = vk.download(&qbuf, (rows * hd) as u64).expect("q down");
        let sc = floats(&vk.download(&cbuf, (rows * 4) as u64).expect("sc down"));
        for r in 0..rows {
            let (wq, ws) = quant_row(&src[r * hd..(r + 1) * hd]);
            assert!(
                (sc[r] - ws).abs() <= 1e-6 * ws.abs(),
                "row {r}: scale {} want {ws}",
                sc[r]
            );
            for d in 0..hd {
                let got = q[r * hd + d] as i8;
                assert!(
                    (i16::from(got) - i16::from(wq[d])).abs() <= 1,
                    "row {r} dim {d}: {got} want {}",
                    wq[d]
                );
            }
        }
        cache.push((qbuf, cbuf, q, sc));
    }
    // a NaN row: a NaN scale, so the finite guard still fires downstream
    let mut bad = rng.vec(hd, 1.0);
    bad[17] = f32::NAN;
    let (bs, bq, bc) = (
        buf(&vk, &bad),
        vk.buffer(hd as u64).expect("q"),
        vk.buffer(4).expect("sc"),
    );
    run(
        &vk,
        "kv_store_i8",
        None,
        &[&bs, &bq, &bc],
        &pc(&[1, 0]),
        [1, 1, 1],
    );
    assert!(floats(&vk.download(&bc, 4).expect("sc"))[0].is_nan());
    // the split attention over that cache against a CPU softmax over its dequantised values
    let deq = |i: usize| -> Vec<f32> {
        let (_, _, q, sc) = &cache[i];
        (0..rows * hd)
            .map(|j| f32::from(q[j] as i8) * sc[j / hd])
            .collect()
    };
    let (kd, vd) = (deq(0), deq(1));
    let q = rng.vec(t * n_head * hd, 1.0);
    let ns_max = cells.div_ceil(512) + 1;
    let scale = 1.0 / (hd as f32).sqrt();
    let (bqq, bpart, bo) = (
        buf(&vk, &q),
        buf(&vk, &vec![0.0; t * n_head * ns_max * (hd + 2)]),
        buf(&vk, &vec![0.0; t * n_head * hd]),
    );
    let ns = (pos0 + t).div_ceil(512);
    run(
        &vk,
        "attention_split_i8",
        Some(32),
        &[
            &bqq,
            &cache[0].0,
            &cache[1].0,
            &bpart,
            &cache[0].1,
            &cache[1].1,
        ],
        &pc(&[
            n_head as u32,
            n_kv as u32,
            hd as u32,
            pos0 as u32,
            scale.to_bits(),
            t as u32,
            ns_max as u32,
        ]),
        [n_kv as u32, t as u32, ns as u32],
    );
    run(
        &vk,
        "attention_merge",
        None,
        &[&bpart, &bo],
        &pc(&[n_head as u32, hd as u32, pos0 as u32, ns_max as u32]),
        [n_head as u32, t as u32, 1],
    );
    let got = floats(&vk.download(&bo, (t * n_head * hd * 4) as u64).expect("out"));
    let g = n_head / n_kv;
    let mut worst = 0f64;
    for ti in 0..t {
        for h in 0..n_head {
            let kvh = h / g;
            let n = pos0 + ti + 1;
            let sc: Vec<f64> = (0..n)
                .map(|c| {
                    (0..hd)
                        .map(|d| {
                            f64::from(q[(ti * n_head + h) * hd + d])
                                * f64::from(kd[(c * n_kv + kvh) * hd + d])
                        })
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let mx = sc.iter().fold(f64::MIN, |a, &b| a.max(b));
            let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
            let tot: f64 = ex.iter().sum();
            for d in 0..hd {
                let o: f64 = (0..n)
                    .map(|c| ex[c] * f64::from(vd[(c * n_kv + kvh) * hd + d]))
                    .sum::<f64>()
                    / tot;
                worst = worst.max((o - f64::from(got[(ti * n_head + h) * hd + d])).abs());
            }
        }
    }
    eprintln!("int8 split attention: worst abs {worst:e}");
    assert!(worst < 2e-4, "worst {worst}");
}
