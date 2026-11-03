//! Sequence-state features of the attention-only HIP models: position rollback, the host state round trip and slot-file
//! bytes (S19-R101/R103 on the HIP path). Every comparison is bit-exact: the same model, the same arithmetic.
#![allow(missing_docs)]

/// xorshift64*: the GPU fixture suite's generator.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn byte(&mut self) -> u8 {
        (self.next_u64() >> 56) as u8
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

#[path = "../../strata-gpu/tests/common/fixture.rs"]
mod fixture;

use fixture::{Cfg, Family};
use strata_engine::slotfile::Slot;
use strata_gguf::{GgmlType, GgufSet};
use strata_hip::Hip;
use strata_hip::moe::{HipMoe, MoeFamily};
use strata_hip::qwen3moe::HipQwen3Moe;

fn hip_or_skip(test: &str) -> Option<Hip> {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") {
        eprintln!("SKIP {test}: STRATA_TEST_HIP=0");
        return None;
    }
    if !Hip::is_available() {
        eprintln!("SKIP {test}: no HIP device");
        return None;
    }
    Some(Hip::open().expect("HIP device opens"))
}

const SEQ: [u32; 7] = [5, 17, 3, 90, 41, 8, 63];

fn file(family: Family, seed: u64, tag: &str, weight: GgmlType) -> (std::path::PathBuf, Cfg) {
    let cfg = Cfg {
        weight,
        n_layer: 3,
        ..Cfg::base(family, seed)
    };
    let p = std::env::temp_dir().join(format!(
        "strata-hip-seq-{tag}-{}-{}.gguf",
        weight.name(),
        std::process::id()
    ));
    std::fs::write(&p, fixture::write(&cfg)).expect("write fixture");
    (p, cfg)
}

fn load_q3(h: Hip, set: &GgufSet, split: usize) -> HipQwen3Moe<'_> {
    HipQwen3Moe::load_split(h, set, 64, split).expect("model")
}
fn load_q2(h: Hip, set: &GgufSet, split: usize) -> HipMoe<'_> {
    HipMoe::load_split(h, set, 64, split, MoeFamily::Qwen2).expect("model")
}
fn load_mx(h: Hip, set: &GgufSet, split: usize) -> HipMoe<'_> {
    HipMoe::load_split(h, set, 64, split, MoeFamily::Mixtral).expect("model")
}

/// The two model types share these calls; a macro keeps one body.
macro_rules! seq_tests {
    ($name:ident, $family:expr, $seed:expr, $load:expr, $encode:path, $shape:ident) => {
        // covers S19-R101
        #[test]
        fn $name() {
            let Some(_) = hip_or_skip(stringify!($name)) else {
                return;
            };
            // Q8_0 (the exact path), Q2_K (the K-quant Q8_K path) and F32: every kind the token-batched launches serve
            for weight in [GgmlType::Q8_0, GgmlType::Q2K, GgmlType::F32] {
                let (path, _cfg) = file($family, $seed, stringify!($name), weight);
                let set = GgufSet::open(&path).expect("open");
                for split in [1usize, 3] {
                    let mut a = $load(Hip::open().unwrap(), &set, split);
                    let mut rows = Vec::new();
                    for &t in &SEQ {
                        rows.push(a.forward(t).expect("forward"));
                    }
                    // rollback: back to 3 cells, feed the same tokens again -> the same rows, bit for bit
                    a.truncate_to(3).expect("truncate");
                    assert_eq!(a.position(), 3);
                    for (i, &t) in SEQ[3..].iter().enumerate() {
                        assert_eq!(
                            a.forward(t).unwrap(),
                            rows[3 + i],
                            "split {split}: rollback row {}",
                            3 + i
                        );
                    }
                    assert!(a.truncate_to(SEQ.len() + 1).is_err());
                    // prefill: the prompt without logits, then the last token: the same row, bit for bit
                    let mut p = $load(Hip::open().unwrap(), &set, split);
                    p.prefill(&SEQ[..SEQ.len() - 1]).expect("prefill");
                    assert_eq!(p.position(), SEQ.len() - 1);
                    assert_eq!(
                        p.forward(SEQ[SEQ.len() - 1]).unwrap(),
                        rows[SEQ.len() - 1],
                        "split {split}: prefill"
                    );
                    // a chunk past the context or with a bad token writes nothing
                    assert!(p.prefill(&[1; 100]).is_err());
                    assert!(p.prefill(&[100_000]).is_err());
                    assert_eq!(p.position(), SEQ.len());
                    // state round trip through slot bytes into a fresh model
                    let mut b = $load(Hip::open().unwrap(), &set, split);
                    for &t in &SEQ[..4] {
                        b.forward(t).unwrap();
                    }
                    let state = b.slot_state().expect("state");
                    let id = set.model_id().to_string();
                    let bytes = $encode(&id, &SEQ[..4], &state, &rows[3]);
                    let slot = Slot::decode(&bytes, &id).expect("decode");
                    assert_eq!(slot.logits, rows[3]);
                    let (nkv, hd) = b.kv_shape();
                    let restored = slot.$shape(3, hd, nkv).expect("shape");
                    let mut c = $load(Hip::open().unwrap(), &set, split);
                    c.install_slot_state(restored).expect("install");
                    assert_eq!(c.position(), 4);
                    for (i, &t) in SEQ[4..].iter().enumerate() {
                        assert_eq!(
                            c.forward(t).unwrap(),
                            rows[4 + i],
                            "split {split}: restored row {}",
                            4 + i
                        );
                    }
                }
                drop(set);
                let _ = std::fs::remove_file(&path);
            }
        }
    };
}

seq_tests!(
    qwen3moe_rolls_back_and_round_trips_a_slot,
    Family::Qwen3Moe,
    71,
    load_q3,
    Slot::encode_qwen3,
    into_qwen3_shape
);
seq_tests!(
    qwen2moe_rolls_back_and_round_trips_a_slot,
    Family::Qwen2Moe,
    72,
    load_q2,
    Slot::encode_qwen2,
    into_qwen2_shape
);
seq_tests!(
    mixtral_rolls_back_and_round_trips_a_slot,
    Family::Mixtral,
    73,
    load_mx,
    Slot::encode_mixtral,
    into_mixtral_shape
);

const LONG: [u32; 14] = [5, 17, 3, 90, 41, 8, 63, 12, 77, 20, 33, 61, 4, 29];

/// A windowed KV cache (the newest 4 cells on the device, the rest read from the host mirror) gives the full cache's
/// rows bit for bit: token by token, as one prefill chunk, after a rollback and after a slot round trip.
macro_rules! window_test {
    ($name:ident, $family:expr, $seed:expr, $load:ident, $encode:path, $shape:ident) => {
        // covers S07-R005
        #[test]
        fn $name() {
            let Some(_) = hip_or_skip(stringify!($name)) else {
                return;
            };
            let (path, _cfg) = file($family, $seed, stringify!($name), GgmlType::Q8_0);
            let set = GgufSet::open(&path).expect("open");
            for split in [1usize, 3] {
                let mut full = $load(Hip::open().unwrap(), &set, split);
                let rows: Vec<Vec<f32>> = LONG.iter().map(|&t| full.forward(t).unwrap()).collect();
                let windowed = |window| {
                    let hip = Hip::open().unwrap();
                    hip.set_kv_window(Some(window));
                    $load(hip, &set, split)
                };
                for window in [4usize, 1, 7] {
                    let mut w = windowed(window);
                    for (i, &t) in LONG.iter().enumerate() {
                        assert_eq!(
                            w.forward(t).unwrap(),
                            rows[i],
                            "split {split} window {window}: row {i}"
                        );
                    }
                    // a rollback inside and past the window, then the same tokens again
                    for back in [11usize, 3] {
                        w.truncate_to(back).unwrap();
                        for (i, &t) in LONG[back..].iter().enumerate() {
                            assert_eq!(
                                w.forward(t).unwrap(),
                                rows[back + i],
                                "split {split} window {window}: rollback to {back}, row {}",
                                back + i
                            );
                        }
                    }
                    // a prefill chunk longer than the window
                    let mut p = windowed(window);
                    p.prefill(&LONG[..13]).unwrap();
                    assert_eq!(
                        p.forward(LONG[13]).unwrap(),
                        rows[13],
                        "split {split} window {window}: prefill"
                    );
                    // slot round trip into another windowed model
                    let mut a = windowed(window);
                    for &t in &LONG[..9] {
                        a.forward(t).unwrap();
                    }
                    let st = a.slot_state().unwrap();
                    let id = set.model_id().to_string();
                    let bytes = $encode(&id, &LONG[..9], &st, &rows[8]);
                    let slot = Slot::decode(&bytes, &id).unwrap();
                    let (nkv, hd) = a.kv_shape();
                    let restored = slot.$shape(3, hd, nkv).unwrap();
                    let mut b = windowed(window);
                    b.install_slot_state(restored).unwrap();
                    for (i, &t) in LONG[9..].iter().enumerate() {
                        assert_eq!(
                            b.forward(t).unwrap(),
                            rows[9 + i],
                            "split {split} window {window}: restored row {}",
                            9 + i
                        );
                    }
                }
            }
            drop(set);
            let _ = std::fs::remove_file(&path);
        }
    };
}

window_test!(
    qwen3moe_window_equals_the_full_cache,
    Family::Qwen3Moe,
    81,
    load_q3,
    Slot::encode_qwen3,
    into_qwen3_shape
);
window_test!(
    qwen2moe_window_equals_the_full_cache,
    Family::Qwen2Moe,
    82,
    load_q2,
    Slot::encode_qwen2,
    into_qwen2_shape
);
window_test!(
    mixtral_window_equals_the_full_cache,
    Family::Mixtral,
    83,
    load_mx,
    Slot::encode_mixtral,
    into_mixtral_shape
);

// covers S07-R004
#[test]
fn quantised_kv_formats_are_the_cpu_engines_bit_for_bit() {
    use strata_engine::attention::KvFormat;
    use strata_engine::qwen3moe::Qwen3Moe;
    let Some(_) = hip_or_skip("quantised_kv_formats") else {
        return;
    };
    let (path, _cfg) = file(Family::Qwen3Moe, 91, "kvfmt", GgmlType::Q8_0);
    let set = GgufSet::open(&path).expect("open");
    let cpu = Qwen3Moe::load(&set).expect("cpu");
    for (fmt, codes) in [
        (KvFormat::F16, (1, 1)),
        (KvFormat::Int8, (2, 2)),
        (KvFormat::Q4, (3, 3)),
        (KvFormat::K8V4, (2, 3)),
    ] {
        let mut st;
        for (window, split) in [(None, 3usize), (Some(3usize), 3), (None, 1)] {
            let hip = Hip::open().unwrap();
            hip.set_kv_format(codes.0, codes.1);
            hip.set_kv_window(window);
            let mut m = HipQwen3Moe::load_split(hip, &set, 64, split).expect("model");
            st = cpu.new_state_with(fmt);
            // token by token, then a chunk, against the CPU engine at the same format
            for (i, &t) in LONG.iter().enumerate().take(9) {
                let want = cpu.forward(&mut st, t).unwrap();
                assert_eq!(
                    m.forward(t).unwrap(),
                    want,
                    "{fmt:?} window {window:?} split {split}: row {i}"
                );
            }
            m.prefill(&LONG[9..13]).unwrap();
            for &t in &LONG[9..13] {
                cpu.forward(&mut st, t).unwrap();
            }
            let want = cpu.forward(&mut st, LONG[13]).unwrap();
            assert_eq!(
                m.forward(LONG[13]).unwrap(),
                want,
                "{fmt:?} window {window:?} split {split}: after a chunk"
            );
        }
    }
    let _ = std::fs::remove_file(&path);
}

// covers S20
#[test]
fn rope_scaling_is_the_cpu_engines_bit_for_bit() {
    use strata_engine::rope::{RopeScalingArgs, RopeScalingType};
    let Some(_) = hip_or_skip("rope_scaling") else {
        return;
    };
    for (family, seed) in [
        (Family::Qwen3Moe, 95u64),
        (Family::Mixtral, 96),
        (Family::Qwen2Moe, 97),
    ] {
        let (path, _cfg) = file(family, seed, "rope", GgmlType::Q8_0);
        let set = GgufSet::open(&path).expect("open");
        for args in [
            RopeScalingArgs {
                kind: Some(RopeScalingType::Linear),
                factor: Some(4.0),
                ..RopeScalingArgs::default()
            },
            RopeScalingArgs {
                kind: Some(RopeScalingType::Yarn),
                factor: Some(8.0),
                orig_ctx: Some(16.0),
                ..RopeScalingArgs::default()
            },
        ] {
            // the CPU reference under the same flags
            macro_rules! run {
                ($cpu_ty:ty, $hip_model:expr) => {{
                    let mut cpu = <$cpu_ty>::load(&set).expect("cpu");
                    let resolved = args.resolve(&cpu.rope_scaling()).expect("resolve");
                    cpu.set_rope_scaling(resolved).expect("set");
                    let mut st = cpu.new_state();
                    let hip = Hip::open().unwrap();
                    hip.set_rope_args(Some(args));
                    let mut m = $hip_model(hip);
                    for (i, &t) in LONG.iter().enumerate() {
                        let want = cpu.forward(&mut st, t).unwrap();
                        assert_eq!(m.forward(t).unwrap(), want, "{family:?} {args:?}: row {i}");
                    }
                }};
            }
            match family {
                Family::Qwen3Moe => {
                    run!(strata_engine::qwen3moe::Qwen3Moe, |h| load_q3(h, &set, 3))
                }
                Family::Qwen2Moe => {
                    run!(strata_engine::qwen2moe::Qwen2Moe, |h| load_q2(h, &set, 3))
                }
                Family::Mixtral => run!(strata_engine::mixtral::Mixtral, |h| load_mx(h, &set, 3)),
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}

// covers S07-R004
#[test]
fn packed_kv_caches_are_smaller_by_the_formats_ratio() {
    use strata_hip::KvSide;
    let Some(hip) = hip_or_skip("packed_kv_sizes") else {
        return;
    };
    let (cells, nkv, hd) = (4096usize, 4usize, 128usize);
    let f32_bytes = cells * nkv * hd * 4;
    for (codes, k_total, v_total) in [
        ((0, 0), f32_bytes, f32_bytes),
        ((1, 1), f32_bytes / 2, f32_bytes / 2),
        // int8: one byte per value plus an f32 scale per head row
        (
            (2, 2),
            cells * nkv * hd + cells * nkv * 4,
            cells * nkv * hd + cells * nkv * 4,
        ),
        // q4: half a byte per value plus the scale; k8v4 keeps int8 keys
        (
            (3, 3),
            cells * nkv * hd / 2 + cells * nkv * 4,
            cells * nkv * hd / 2 + cells * nkv * 4,
        ),
        (
            (2, 3),
            cells * nkv * hd + cells * nkv * 4,
            cells * nkv * hd / 2 + cells * nkv * 4,
        ),
    ] {
        hip.set_kv_format(codes.0, codes.1);
        let k = hip.kv_cache_buffer(cells, nkv, hd, KvSide::Keys).unwrap();
        let v = hip.kv_cache_buffer(cells, nkv, hd, KvSide::Values).unwrap();
        let total = |b: &strata_hip::Buffer| b.bytes() + b.aux_bytes();
        assert_eq!(
            (total(&k), total(&v)),
            (k_total, v_total),
            "codes {codes:?}"
        );
    }
    eprintln!(
        "f32 cache {} MiB per side per layer at 4096 cells; f16 half, int8 {:.2}x, q4 {:.2}x smaller",
        f32_bytes >> 20,
        f32_bytes as f64 / (cells * nkv * hd + cells * nkv * 4) as f64,
        f32_bytes as f64 / (cells * nkv * hd / 2 + cells * nkv * 4) as f64
    );
}
