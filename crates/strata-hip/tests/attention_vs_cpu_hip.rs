//! The HIP decode attention kernel against the CPU engine's `attend_ungated`, bit for bit, on random data (f32 cache).
//!
//! The golden test (`attention_golden_hip.rs`) pins the kernel against its own earlier output; this one pins it against
//! the engine it must equal. A device without HIP skips it.
#![allow(missing_docs)]
#![allow(unsafe_code)] // tests call the ADR 0060 unsafe boundary APIs with the documented contracts

use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend_ungated};
use strata_hip::{Hip, KvSide};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// (differing outputs, outputs) after `n` tokens: the CPU engine appends one token at a time and answers for the last one;
/// the device gets the same keys and values in one append and the last query.
fn compare(
    hip: &Hip,
    shape: (usize, usize, usize),
    n: usize,
    seed: u64,
    scale: f32,
) -> (usize, usize) {
    let (nh, nkv, hd) = shape;
    let mut rng = Rng(seed);
    let kw = nkv * hd;
    let ks: Vec<f32> = rng.floats(n * kw).iter().map(|x| x * scale).collect();
    let vs = rng.floats(n * kw);
    let qs: Vec<f32> = rng.floats(n * nh * hd).iter().map(|x| x * scale).collect();
    let attn = AttnShape {
        n_head: nh,
        n_kv_head: nkv,
        head_dim: hd,
    };
    let mut cache = KvCache::new(KvFormat::F32);
    let mut want = vec![0f32; nh * hd];
    for t in 0..n {
        attend_ungated(
            &attn,
            &mut cache,
            &qs[t * nh * hd..(t + 1) * nh * hd],
            &ks[t * kw..(t + 1) * kw],
            &vs[t * kw..(t + 1) * kw],
            None,
            &mut want,
        );
    }
    let kb = hip.buffer(&bytes(&ks)).expect("k");
    let vb = hip.buffer(&bytes(&vs)).expect("v");
    let kc = hip.kv_cache_buffer(n, nkv, hd, KvSide::Keys).expect("kc");
    let vc = hip.kv_cache_buffer(n, nkv, hd, KvSide::Values).expect("vc");
    hip.kv_append_rows(&kb, &vb, &kc, &vc, nkv, hd, 0, n)
        .expect("append");
    let q = hip.buffer(&bytes(&qs[(n - 1) * nh * hd..])).expect("q");
    let sc = hip.alloc(nh * n * 4).expect("scores");
    let out = hip.alloc(nh * hd * 4).expect("out");
    // SAFETY: `cells` is `None`, so no device cell list is read; the caches and buffers are sized for `n` cells.
    unsafe { hip.attention(&q, &kc, &vc, None, None, n, nh, nkv, hd, &sc, &out) }
        .expect("attention");
    let got: Vec<f32> = hip
        .download(&out, nh * hd * 4)
        .expect("download")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let bad = got
        .iter()
        .zip(&want)
        .filter(|(g, w)| g.to_bits() != w.to_bits())
        .count();
    (bad, got.len())
}

#[test]
fn the_decode_attention_kernel_equals_the_cpu_engine_bit_for_bit() {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return;
    }
    let hip = Hip::open().expect("hip");
    let mut total_bad = 0;
    for shape in [(32, 4, 128), (8, 2, 64), (4, 4, 80)] {
        for n in [1usize, 2, 3, 5, 8, 9, 16, 37, 64, 65, 200] {
            let (bad, all) = compare(&hip, shape, n, 7 + n as u64, 1.0);
            eprintln!("shape {shape:?} cells {n}: {bad} of {all} outputs differ");
            total_bad += bad;
        }
    }
    assert_eq!(
        total_bad, 0,
        "the device attention is not the CPU engine's bit for bit"
    );
}
