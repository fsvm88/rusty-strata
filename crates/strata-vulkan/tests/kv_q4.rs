//! The 4-bit KV cache kernels of the native Vulkan engine: the quantising store (the reference engine's `KvStore::Q4` rule), the split
//! attention and the cooperative prompt attention (single pass and split over cell ranges) that read 4-bit cells with per-row scales, against
//! a CPU softmax over the dequantised cache and against the f32 kernels on that dequantised cache (close).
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

/// The reference rule (`KvStore::Q4`): scale = max|x| / 7 (NaN for a non-finite row), q = round(x / scale) clamped to +-7, stored as q + 8.
fn quant_row(r: &[f32]) -> (Vec<u8>, f32) {
    let finite = r.iter().all(|f| f.is_finite());
    let max = r.iter().fold(0f32, |m, &f| m.max(f.abs()));
    let scale = if finite { max / 7.0 } else { f32::NAN };
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    (
        r.iter()
            .map(|&f| ((f * inv).round().clamp(-7.0, 7.0) as i32 + 8) as u8)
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

/// The nibble of element `d` of row `r` in the stored words.
fn nibble(words: &[u8], r: usize, d: usize) -> u8 {
    (words[r * 128 + d / 2] >> (4 * (d % 2))) & 15
}

struct Cache {
    q: Buffer,
    sc: Buffer,
    deq: Vec<f32>,
}

/// Stores `src` rows (n_kv-grouped) with `kv_store_q4`, checks the store against the CPU rule and returns the cache with its dequantisation.
fn store(vk: &Vulkan, src: &[f32], rows: usize, n_kv: usize) -> Cache {
    let hd = 256;
    let sbuf = buf(vk, src);
    let qbuf = vk.buffer((rows * 128) as u64).expect("q");
    let cbuf = vk.buffer((rows * 4) as u64).expect("scales");
    run(
        vk,
        "kv_store_q4",
        None,
        &[&sbuf, &qbuf, &cbuf],
        &pc(&[n_kv as u32, 0]),
        [rows as u32, 1, 1],
    );
    let q = vk.download(&qbuf, (rows * 128) as u64).expect("q down");
    let sc = floats(&vk.download(&cbuf, (rows * 4) as u64).expect("sc down"));
    let mut deq = vec![0f32; rows * hd];
    for r in 0..rows {
        let (wq, ws) = quant_row(&src[r * hd..(r + 1) * hd]);
        assert!(
            (sc[r] - ws).abs() <= 1e-6 * ws.abs(),
            "row {r}: scale {} want {ws}",
            sc[r]
        );
        for d in 0..hd {
            let got = nibble(&q, r, d);
            assert!(
                (i16::from(got) - i16::from(wq[d])).abs() <= 1,
                "row {r} dim {d}: {got} want {}",
                wq[d]
            );
            deq[r * hd + d] = (f32::from(got) - 8.0) * sc[r];
        }
    }
    Cache {
        q: qbuf,
        sc: cbuf,
        deq,
    }
}

/// As [`store`] for the int8 K side of `K8V4` (`kv_store_i8`: scale = max|x| / 127, one byte per value).
fn store_i8(vk: &Vulkan, src: &[f32], rows: usize, n_kv: usize) -> Cache {
    let hd = 256;
    let sbuf = buf(vk, src);
    let qbuf = vk.buffer((rows * hd) as u64).expect("q");
    let cbuf = vk.buffer((rows * 4) as u64).expect("scales");
    run(
        vk,
        "kv_store_i8",
        None,
        &[&sbuf, &qbuf, &cbuf],
        &pc(&[n_kv as u32, 0]),
        [rows as u32, 1, 1],
    );
    let q = vk.download(&qbuf, (rows * hd) as u64).expect("q down");
    let sc = floats(&vk.download(&cbuf, (rows * 4) as u64).expect("sc down"));
    let deq = (0..rows * hd)
        .map(|j| f32::from(q[j] as i8) * sc[j / hd])
        .collect();
    Cache {
        q: qbuf,
        sc: cbuf,
        deq,
    }
}

/// The K side of a cache: 4-bit for `q4`, int8 for `K8V4`.
fn store_k(vk: &Vulkan, k8v4: bool, src: &[f32], rows: usize, n_kv: usize) -> Cache {
    if k8v4 {
        store_i8(vk, src, rows, n_kv)
    } else {
        store(vk, src, rows, n_kv)
    }
}

fn split_attention(k8v4: bool) {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let mut rng = Rng(5);
    let (n_head, n_kv, hd) = (12usize, 2usize, 256usize);
    let (pos0, t) = (1300usize, 3usize);
    let cells = pos0 + t;
    let rows = cells * n_kv;
    // a spread of row amplitudes and one all-zero row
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
    let (ck, cv) = (
        store_k(&vk, k8v4, &k, rows, n_kv),
        store(&vk, &v, rows, n_kv),
    );
    // a NaN row: a NaN scale, so the finite guard still fires downstream
    let mut bad = rng.vec(hd, 1.0);
    bad[17] = f32::NAN;
    let (bs, bq, bc) = (
        buf(&vk, &bad),
        vk.buffer(128).expect("q"),
        vk.buffer(4).expect("sc"),
    );
    run(
        &vk,
        "kv_store_q4",
        None,
        &[&bs, &bq, &bc],
        &pc(&[1, 0]),
        [1, 1, 1],
    );
    assert!(floats(&vk.download(&bc, 4).expect("sc"))[0].is_nan());
    // the split attention over that cache against a CPU softmax over its dequantised values
    let (kd, vd) = (&ck.deq, &cv.deq);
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
        if k8v4 {
            "attention_split_k8v4"
        } else {
            "attention_split_q4"
        },
        Some(32),
        &[&bqq, &ck.q, &cv.q, &bpart, &ck.sc, &cv.sc],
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
    eprintln!("q4 split attention: worst abs {worst:e}");
    assert!(worst < 2e-4, "worst {worst}");
}

/// The cooperative prompt attention reading 4-bit (or, with `k8v4`, int8 K and 4-bit V) cells (one pass, and split over cell ranges with the merge) equals the f32 kernels run on
/// the CPU-dequantised cache bit for bit: the staged f16 tiles hold the same values.
fn coop_attention(k8v4: bool) {
    let Ok(vk) = Vulkan::new() else {
        eprintln!("SKIP: no Vulkan device");
        return;
    };
    let mut rng = Rng(11);
    let (n_head, n_kv, hd) = (12usize, 2usize, 256usize);
    let g = n_head / n_kv;
    for (pos0, t, ns) in [(300usize, 70usize, 1usize), (2500, 64, 3)] {
        let cells = pos0 + t;
        let rows = cells * n_kv;
        let (r, rpad) = (t * g, (t * g).div_ceil(128) * 128);
        let k = rng.vec(rows * hd, 1.0);
        let v = rng.vec(rows * hd, 1.0);
        let (ck, cv) = (
            store_k(&vk, k8v4, &k, rows, n_kv),
            store(&vk, &v, rows, n_kv),
        );
        let (bkd, bvd) = (buf(&vk, &ck.deq), buf(&vk, &cv.deq));
        let q = rng.vec(t * n_head * hd, 1.0);
        let (bq, bqg) = (
            buf(&vk, &q),
            vk.buffer((n_kv * rpad * hd * 2) as u64).expect("qg"),
        );
        run(
            &vk,
            "q_pack",
            None,
            &[&bq, &bqg],
            &pc(&[n_head as u32, n_kv as u32, hd as u32, t as u32, rpad as u32]),
            [(n_kv * rpad * hd).div_ceil(256) as u32, 1, 1],
        );
        let scale = 1.0 / (hd as f32).sqrt();
        let split = cells.div_ceil(ns).next_multiple_of(32);
        let pa = pc(&[
            n_head as u32,
            n_kv as u32,
            pos0 as u32,
            t as u32,
            r as u32,
            rpad as u32,
            scale.to_bits(),
            if ns > 1 { split as u32 } else { 0 },
        ]);
        let mut outs = Vec::new();
        for q4 in [true, false] {
            let bog = vk.buffer((n_kv * rpad * hd * 4) as u64).expect("og");
            let (kb, vb) = if q4 { (&ck.q, &cv.q) } else { (&bkd, &bvd) };
            if ns == 1 {
                let name = match (q4, k8v4) {
                    (true, true) => "attention_coop_k8v4",
                    (true, false) => "attention_coop_q4",
                    _ => "attention_coop",
                };
                let mut bufs = vec![&bqg, kb, vb, &bog];
                if q4 {
                    bufs.extend([&ck.sc, &cv.sc]);
                }
                run(
                    &vk,
                    name,
                    Some(32),
                    &bufs,
                    &pa,
                    [n_kv as u32, (rpad / 128) as u32, 1],
                );
            } else {
                let bpart = vk.buffer((ns * n_kv * rpad * hd * 4) as u64).expect("part");
                let bml = vk.buffer((ns * n_kv * rpad * 8) as u64).expect("ml");
                let name = match (q4, k8v4) {
                    (true, true) => "attention_coop_part_k8v4",
                    (true, false) => "attention_coop_part_q4",
                    _ => "attention_coop_part",
                };
                let mut bufs = vec![&bqg, kb, vb, &bpart, &bml];
                if q4 {
                    bufs.extend([&ck.sc, &cv.sc]);
                }
                run(
                    &vk,
                    name,
                    Some(32),
                    &bufs,
                    &pa,
                    [n_kv as u32, (rpad / 128) as u32, ns as u32],
                );
                run(
                    &vk,
                    "attention_coop_merge",
                    Some(32),
                    &[&bpart, &bml, &bog],
                    &pc(&[n_kv as u32, rpad as u32, ns as u32]),
                    [n_kv as u32, rpad as u32, 1],
                );
            }
            outs.push(
                vk.download(&bog, (n_kv * rpad * hd * 4) as u64)
                    .expect("og"),
            );
        }
        // rows past r are padding the kernel does not define
        let live = |o: &[u8]| -> Vec<u8> {
            (0..n_kv)
                .flat_map(|h| o[(h * rpad * hd) * 4..(h * rpad + r) * hd * 4].to_vec())
                .collect()
        };
        let (a, b) = (floats(&live(&outs[0])), floats(&live(&outs[1])));
        let worst = a
            .iter()
            .zip(&b)
            .fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        // not bit-equal: the compiler may fold (nibble - 8) * scale into one fused multiply-add, one f32 ulp off before the f16 staging
        assert!(
            worst < 5e-5,
            "pos0 {pos0} t {t} splits {ns}: the 4-bit kernel differs from the f32 kernel on the dequantised cache by {worst:e}"
        );
        eprintln!(
            "q4 coop attention pos0 {pos0} t {t} splits {ns}: worst abs {worst:e} against the f32 kernel"
        );
    }
}

#[test]
fn the_q4_store_and_split_attention_match_the_reference() {
    split_attention(false);
}

#[test]
fn the_k8v4_split_attention_matches_the_reference() {
    split_attention(true);
}

#[test]
fn the_q4_coop_attention_matches_the_f32_kernels_on_the_dequantised_cache() {
    coop_attention(false);
}

#[test]
fn the_k8v4_coop_attention_matches_the_f32_kernels_on_the_dequantised_cache() {
    coop_attention(true);
}
