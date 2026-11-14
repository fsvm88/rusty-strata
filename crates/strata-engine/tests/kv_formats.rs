//! S07-R004/R007: compact KV storage really is smaller, stays close to f32, and survives slot files.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::attention::{AttnShape, KvCache, KvFormat, KvStore, attend};
use strata_engine::model::Qwen35Moe;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;

const PROMPT: [u32; 11] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 77, 30];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn pseudo(n: usize) -> Vec<f32> {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f32 / (1u64 << 53) as f32 - 0.5) * 6.0
        })
        .collect()
}

// covers S07-R004
#[test]
fn stores_round_trip_within_their_error_bounds() {
    let (hd, rows) = (32, 8);
    let x = pseudo(hd * rows);
    let read = |fmt| {
        let s = KvStore::from_f32(fmt, &x, hd);
        let mut out = vec![0f32; x.len()];
        s.read(0, &mut out, hd);
        (s, out)
    };
    let (s32, o32) = read(KvFormat::F32);
    assert_eq!(bits(&o32), bits(&x), "f32 is exact");
    assert_eq!(s32.bytes(), x.len() * 4);
    let (s16, o16) = read(KvFormat::F16);
    assert_eq!(s16.bytes(), x.len() * 2, "f16 really stores 2 bytes");
    for (a, b) in x.iter().zip(&o16) {
        assert!((a - b).abs() <= a.abs() * 1e-3 + 1e-6);
    }
    let (s8, o8) = read(KvFormat::Int8);
    assert_eq!(s8.bytes(), x.len() + rows * 4);
    for (row, back) in x.chunks(hd).zip(o8.chunks(hd)) {
        let max = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (a, b) in row.iter().zip(back) {
            assert!(
                (a - b).abs() <= max / 254.0 * 1.001,
                "int8 error is at most half a step"
            );
        }
    }
    let (s4, o4) = read(KvFormat::Q4);
    assert_eq!(
        s4.bytes(),
        rows * hd / 2 + rows * 4,
        "q4 packs two values per byte"
    );
    for (row, back) in x.chunks(hd).zip(o4.chunks(hd)) {
        let max = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (a, b) in row.iter().zip(back) {
            assert!(
                (a - b).abs() <= max / 14.0 * 1.001,
                "q4 error is at most half a step"
            );
        }
    }
    // an odd row length still packs and reads back
    let odd = KvStore::from_f32(KvFormat::Q4, &x[..21], 7);
    let mut back = vec![0f32; 21];
    odd.read(0, &mut back, 7);
    for (a, b) in x[..21].iter().zip(&back) {
        assert!((a - b).abs() <= 6.0 / 14.0 * 1.01);
    }
    // an all-zero row stays zero
    for fmt in [KvFormat::Int8, KvFormat::Q4] {
        let z = KvStore::from_f32(fmt, &vec![0.0; hd], hd);
        assert!(z.to_f32().iter().all(|v| *v == 0.0), "{fmt:?}");
    }
    // truncation keeps whole rows and the rest reads the same
    for fmt in [KvFormat::Int8, KvFormat::Q4] {
        let mut t = KvStore::from_f32(fmt, &x, hd);
        let before = t.to_f32();
        t.truncate(3 * hd);
        assert_eq!(t.len(), 3 * hd, "{fmt:?}");
        assert_eq!(bits(&t.to_f32()), bits(&before[..3 * hd]), "{fmt:?}");
        t.truncate(0);
        assert!(t.is_empty());
    }
    // a partial read starts where asked
    let mut part = vec![0f32; hd];
    s8.read(2 * hd, &mut part, hd);
    assert_eq!(bits(&part), bits(&o8[2 * hd..3 * hd]));
}

// covers S07-R004
// covers S07-R007
#[test]
fn compact_formats_shrink_the_state_and_stay_close() {
    let path = common::tiny_model_file("kvf", 7, false);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    let run = |kv| {
        let mut st = m.new_state_with(kv);
        let logits = PROMPT
            .iter()
            .map(|&t| m.forward(&mut st, t, None).unwrap())
            .last()
            .unwrap();
        (logits, st)
    };
    let (l32, s32) = run(KvFormat::F32);
    let (l16, s16) = run(KvFormat::F16);
    let (l8, s8) = run(KvFormat::Int8);
    let (l4, s4) = run(KvFormat::Q4);
    let (lk, sk) = run(KvFormat::K8V4);
    let attn = |s: &strata_engine::model::SeqState| {
        s.layers
            .iter()
            .filter_map(|l| match l {
                strata_engine::model::LayerState::Attn(k) => Some(k.bytes()),
                _ => None,
            })
            .sum::<usize>()
    };
    let (a32, a16, a8) = (attn(&s32), attn(&s16), attn(&s8));
    let (a4, ak) = (attn(&s4), attn(&sk));
    assert!(
        a4 < a8 && a4 * 5 < a32,
        "q4 is the smallest: {a4} vs {a8} vs {a32}"
    );
    assert!(
        a4 < ak && ak < a8,
        "k8v4 sits between q4 and int8: {a4} {ak} {a8}"
    );
    assert_eq!(a16 * 2, a32, "f16 halves the cache");
    assert!(
        a8 * 3 < a32,
        "int8 needs under a third of f32: {a8} vs {a32}"
    );
    assert!(s8.bytes() < s32.bytes());
    for (name, l, tol) in [
        ("f16", &l16, 5e-2),
        ("int8", &l8, 5e-2),
        ("q4", &l4, 0.1),
        ("k8v4", &lk, 0.1),
    ] {
        let num: f64 = l32
            .iter()
            .zip(l)
            .map(|(x, y)| f64::from(x - y).powi(2))
            .sum();
        let den: f64 = l32.iter().map(|x| f64::from(*x).powi(2)).sum();
        assert!(l.iter().all(|x| x.is_finite()));
        let err = (num / den).sqrt();
        eprintln!("{name}: relative logit error {err:.4}");
        assert!(err < tol, "{name} stays close to f32: {err}");
    }
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

// covers S07-R004
// covers S10-R004
#[test]
fn slot_files_keep_compact_formats() {
    let path = common::tiny_model_file("kvslot", 9, false);
    let set = GgufSet::open(&path).unwrap();
    let m = Qwen35Moe::load(&set).unwrap();
    let id = set.model_id().to_string();
    for kv in [KvFormat::F16, KvFormat::Int8, KvFormat::Q4, KvFormat::K8V4] {
        let mut st = m.new_state_with(kv);
        let logits = m.forward_batch(&mut st, &PROMPT).unwrap();
        let bytes = Slot::encode_qwen35(&id, &PROMPT, &st, &logits);
        let mut back = Slot::decode(&bytes, &id).unwrap().into_qwen35(&m).unwrap();
        assert_eq!(
            back.bytes(),
            st.bytes(),
            "{kv:?}: restored state is as compact"
        );
        let a = m.forward(&mut back, 3, None).unwrap();
        let b = m.forward(&mut st, 3, None).unwrap();
        assert_eq!(bits(&a), bits(&b), "{kv:?}: resuming equals continuing");
    }
    drop(m);
    drop(set);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn format_names_parse() {
    assert_eq!(KvFormat::parse("INT8"), Ok(KvFormat::Int8));
    assert_eq!(KvFormat::parse("fp16"), Ok(KvFormat::F16));
    assert_eq!(KvFormat::parse("q4_0"), Ok(KvFormat::Q4));
    assert_eq!(KvFormat::parse("K8V4"), Ok(KvFormat::K8V4));
    assert!(KvFormat::parse("q5").unwrap_err().contains("q4_0 or k8v4"));
}

/// Plain causal grouped-query attention with a sigmoid gate over explicit key/value rows.
fn naive(shape: &AttnShape, ks: &[Vec<f32>], vs: &[Vec<f32>], q: &[f32], gate: &[f32]) -> Vec<f32> {
    let (hd, nkv) = (shape.head_dim, shape.n_kv_head);
    let group = shape.n_head / nkv;
    let mut out = vec![0f32; shape.n_head * hd];
    for h in 0..shape.n_head {
        let kvh = h / group;
        let logits: Vec<f64> = ks
            .iter()
            .map(|k| {
                (0..hd)
                    .map(|d| f64::from(q[h * hd + d]) * f64::from(k[kvh * hd + d]))
                    .sum::<f64>()
                    / (hd as f64).sqrt()
            })
            .collect();
        let m = logits.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..hd {
            let o: f64 = e
                .iter()
                .zip(vs)
                .map(|(w, v)| w / z * f64::from(v[kvh * hd + d]))
                .sum();
            let g = 1.0 / (1.0 + (-f64::from(gate[h * hd + d])).exp());
            out[h * hd + d] = (o * g) as f32;
        }
    }
    out
}

// covers S07-R003
#[test]
fn attention_reads_the_cache_exactly_as_stored_in_every_format() {
    let shape = AttnShape {
        n_head: 4,
        n_kv_head: 2,
        head_dim: 16,
    };
    let width = shape.n_kv_head * shape.head_dim;
    for fmt in [
        KvFormat::F32,
        KvFormat::F16,
        KvFormat::Int8,
        KvFormat::Q4,
        KvFormat::K8V4,
    ] {
        let mut cache = KvCache::new(fmt);
        for step in 0..9 {
            let (k, v) = (pseudo(width + step), pseudo(width + 100 + step));
            let (k, v) = (k[..width].to_vec(), v[..width].to_vec());
            let q = pseudo(shape.n_head * shape.head_dim + 7 * step);
            let q = &q[..shape.n_head * shape.head_dim];
            let gate = pseudo(shape.n_head * shape.head_dim + 3 * step);
            let gate = &gate[..shape.n_head * shape.head_dim];
            let mut out = vec![0f32; shape.n_head * shape.head_dim];
            attend(&shape, &mut cache, q, gate, &k, &v, None, &mut out);
            // the reference sees what the cache holds, not what was appended
            let stored = |s: &KvStore| s.to_f32();
            let (sk, sv) = (stored(&cache.k), stored(&cache.v));
            let ks: Vec<Vec<f32>> = sk.chunks(width).map(<[f32]>::to_vec).collect();
            let vs: Vec<Vec<f32>> = sv.chunks(width).map(<[f32]>::to_vec).collect();
            assert_eq!(ks.len(), step + 1, "one cell per appended token");
            let want = naive(&shape, &ks, &vs, q, gate);
            for (a, b) in out.iter().zip(&want) {
                assert!(
                    (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
                    "{fmt:?} step {step}: {a} vs {b}"
                );
            }
        }
    }
}
