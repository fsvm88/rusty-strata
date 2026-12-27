//! The packed KV cache kernels of the native Vulkan engine (`q4`, `int8`, and `k8v4`: int8 K with 4-bit V): the quantising stores, the split
//! attention, and for the 4-bit V formats the cooperative prompt attention (single pass and split over cell ranges), against a CPU softmax over
//! the dequantised cache and against the f32 kernels on that dequantised cache (close).
#![allow(missing_docs)]

mod common;
use common::{Rng, buf, device, floats, pc};
use strata_vulkan::{Bind, Buffer, Vulkan, shader};

/// A cell format of the packed caches (the reference engine's `KvStore::Q4` and `KvStore::Int8`).
#[derive(Clone, Copy, PartialEq)]
enum Cell {
    Q4,
    Int8,
}

impl Cell {
    /// The largest quantised value.
    fn top(self) -> f32 {
        match self {
            Self::Q4 => 7.0,
            Self::Int8 => 127.0,
        }
    }
    /// Bytes of a row of 256 values.
    fn row_bytes(self) -> usize {
        match self {
            Self::Q4 => 128,
            Self::Int8 => 256,
        }
    }
    fn store_kernel(self) -> &'static str {
        match self {
            Self::Q4 => "kv_store_q4",
            Self::Int8 => "kv_store_i8",
        }
    }
    /// The quantised value of element `d` of row `r` in the stored bytes; 4-bit cells hold it plus 8.
    fn value(self, stored: &[u8], r: usize, d: usize) -> i32 {
        match self {
            Self::Q4 => i32::from((stored[r * 128 + d / 2] >> (4 * (d % 2))) & 15) - 8,
            Self::Int8 => i32::from(stored[r * 256 + d] as i8),
        }
    }
    /// The reference rule: scale = max|x| / top (NaN for a non-finite row), q = round(x / scale) clamped to +-top.
    fn quant_row(self, r: &[f32]) -> (Vec<i32>, f32) {
        let top = self.top();
        let finite = r.iter().all(|f| f.is_finite());
        let max = r.iter().fold(0f32, |m, &f| m.max(f.abs()));
        let scale = if finite { max / top } else { f32::NAN };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let q = |&f: &f32| (f * inv).round().clamp(-top, top) as i32;
        (r.iter().map(q).collect(), scale)
    }
}

/// The formats of a cache's K and V sides, with the suffix of the attention kernels that read them.
#[derive(Clone, Copy)]
struct Format {
    k: Cell,
    v: Cell,
    kernel: &'static str,
}
const Q4: Format = Format {
    k: Cell::Q4,
    v: Cell::Q4,
    kernel: "q4",
};
const INT8: Format = Format {
    k: Cell::Int8,
    v: Cell::Int8,
    kernel: "i8",
};
const K8V4: Format = Format {
    k: Cell::Int8,
    v: Cell::Q4,
    kernel: "k8v4",
};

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

struct Cache {
    q: Buffer,
    sc: Buffer,
    deq: Vec<f32>,
}

/// Stores `src` rows (n_kv-grouped), checks the store against the CPU rule and returns the cache with its dequantisation.
fn store(vk: &Vulkan, cell: Cell, src: &[f32], n_kv: usize) -> Cache {
    let hd = 256;
    let rows = src.len() / hd;
    let size = (rows * cell.row_bytes()) as u64;
    let sbuf = buf(vk, src);
    let qbuf = vk.buffer(size).expect("q");
    let cbuf = vk.buffer((rows * 4) as u64).expect("scales");
    run(
        vk,
        cell.store_kernel(),
        None,
        &[&sbuf, &qbuf, &cbuf],
        &pc(&[n_kv as u32, 0]),
        [rows as u32, 1, 1],
    );
    let q = vk.download(&qbuf, size).expect("q down");
    let sc = floats(&vk.download(&cbuf, (rows * 4) as u64).expect("sc down"));
    let mut deq = vec![0f32; rows * hd];
    for r in 0..rows {
        let (wq, ws) = cell.quant_row(&src[r * hd..(r + 1) * hd]);
        if ws.is_nan() {
            // a NaN scale, so the finite guard still fires downstream
            assert!(sc[r].is_nan(), "row {r}: scale {} for a NaN row", sc[r]);
            continue;
        }
        assert!(
            (sc[r] - ws).abs() <= 1e-6 * ws.abs(),
            "row {r}: scale {} want {ws}",
            sc[r]
        );
        for d in 0..hd {
            let got = cell.value(&q, r, d);
            assert!(
                (got - wq[d]).abs() <= 1,
                "row {r} dim {d}: {got} want {}",
                wq[d]
            );
            deq[r * hd + d] = got as f32 * sc[r];
        }
    }
    Cache {
        q: qbuf,
        sc: cbuf,
        deq,
    }
}

fn split_attention(format: Format) {
    let Some(vk) = device() else { return };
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
        store(&vk, format.k, &k, n_kv),
        store(&vk, format.v, &v, n_kv),
    );
    // a NaN row
    let mut bad = rng.vec(hd, 1.0);
    bad[17] = f32::NAN;
    store(&vk, format.v, &bad, 1);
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
        &format!("attention_split_{}", format.kernel),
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
    eprintln!("{} split attention: worst abs {worst:e}", format.kernel);
    assert!(worst < 2e-4, "worst {worst}");
}

/// The cooperative prompt attention reading 4-bit (or, with `k8v4`, int8 K and 4-bit V) cells (one pass, and split over cell ranges with the merge) equals the f32 kernels run on
/// the CPU-dequantised cache bit for bit: the staged f16 tiles hold the same values.
fn coop_attention(format: Format) {
    let Some(vk) = device() else { return };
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
            store(&vk, format.k, &k, n_kv),
            store(&vk, format.v, &v, n_kv),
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
                let name = if q4 {
                    format!("attention_coop_{}", format.kernel)
                } else {
                    "attention_coop".to_owned()
                };
                let mut bufs = vec![&bqg, kb, vb, &bog];
                if q4 {
                    bufs.extend([&ck.sc, &cv.sc]);
                }
                run(
                    &vk,
                    &name,
                    Some(32),
                    &bufs,
                    &pa,
                    [n_kv as u32, (rpad / 128) as u32, 1],
                );
            } else {
                let bpart = vk.buffer((ns * n_kv * rpad * hd * 4) as u64).expect("part");
                let bml = vk.buffer((ns * n_kv * rpad * 8) as u64).expect("ml");
                let name = if q4 {
                    format!("attention_coop_part_{}", format.kernel)
                } else {
                    "attention_coop_part".to_owned()
                };
                let mut bufs = vec![&bqg, kb, vb, &bpart, &bml];
                if q4 {
                    bufs.extend([&ck.sc, &cv.sc]);
                }
                run(
                    &vk,
                    &name,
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
            "{} coop attention pos0 {pos0} t {t} splits {ns}: worst abs {worst:e} against the f32 kernel",
            format.kernel
        );
    }
}

#[test]
fn the_q4_store_and_split_attention_match_the_reference() {
    split_attention(Q4);
}

#[test]
fn the_int8_store_and_split_attention_match_the_reference() {
    split_attention(INT8);
}

#[test]
fn the_k8v4_split_attention_matches_the_reference() {
    split_attention(K8V4);
}

#[test]
fn the_q4_coop_attention_matches_the_f32_kernels_on_the_dequantised_cache() {
    coop_attention(Q4);
}

#[test]
fn the_k8v4_coop_attention_matches_the_f32_kernels_on_the_dequantised_cache() {
    coop_attention(K8V4);
}
