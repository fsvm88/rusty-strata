//! The HIP `lfm2moe` engine against the CPU engine on the synthetic fixture (spec S17-R012, ADR 0035). The engine is fast mode only, so
//! the comparison is within tolerance, not bit for bit. Skips without a device.

#![allow(missing_docs)]

#[path = "../../strata-engine/tests/common/mod.rs"]
mod common;

use common::N_VOCAB;
use strata_engine::lfm2::Lfm2Moe;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::lfm2::HipLfm2;

fn with_set<R>(bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("strata-hiplfm2-{}-{n}.gguf", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

fn fast_hip() -> Hip {
    let hip = Hip::open().unwrap();
    hip.set_fast_matvec(true);
    hip
}

fn skip() -> bool {
    if std::env::var("STRATA_TEST_HIP").is_ok_and(|v| v == "0") || !Hip::is_available() {
        eprintln!("SKIP: no HIP device");
        return true;
    }
    false
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0f32, f32::max)
}

// covers S24-R017
#[test]
fn the_device_engine_matches_the_cpu_engine_prefills_and_round_trips_a_slot() {
    if skip() {
        return;
    }
    let bytes = common::tiny_lfm2moe_q8(31);
    with_set(&bytes, |set| {
        let toks: Vec<u32> = (0..40).map(|i| (i * 7 + 3) % N_VOCAB as u32).collect();
        let cpu = Lfm2Moe::load(set).unwrap();
        let mut st = cpu.new_state();
        let want: Vec<Vec<f32>> = toks
            .iter()
            .map(|&t| cpu.forward(&mut st, t).unwrap())
            .collect();
        // token by token
        let mut dev = HipLfm2::load(fast_hip(), set, 64).unwrap();
        let mut w = 0f32;
        for (i, &t) in toks.iter().enumerate() {
            w = w.max(worst(&dev.forward(t).unwrap(), &want[i]));
        }
        eprintln!("lfm2 token by token: worst relative {w:e}");
        assert!(w <= 5e-2, "worst relative {w:e}");
        assert_eq!(dev.position(), toks.len());
        // a prefill, a slot round trip into a fresh engine, then the same continuation on both
        let mut a = HipLfm2::load(fast_hip(), set, 64).unwrap();
        // the batched prompt path serves the 30-token prefill
        assert!(a.chunk_capacity() > 16);
        a.prefill(&toks[..30]).unwrap();
        let saved = a.slot_state().unwrap();
        assert_eq!(saved.pos, 30);
        let mut b = HipLfm2::load(fast_hip(), set, 64).unwrap();
        b.install_slot_state(saved).unwrap();
        for i in 30..40 {
            let (ga, gb) = (a.forward(toks[i]).unwrap(), b.forward(toks[i]).unwrap());
            assert!(worst(&gb, &ga) <= 1e-5, "restored differs at {i}");
            assert!(worst(&ga, &want[i]) <= 5e-2, "prefilled differs at {i}");
        }
        assert!(a.kv_usage().device.is_some_and(|d| d > 0));
        // a reset starts over
        a.reset();
        let first = a.forward(toks[0]).unwrap();
        assert!(worst(&first, &want[0]) <= 5e-2);
    });
}

// covers S24-R017
#[test]
fn the_engine_refuses_what_it_does_not_run() {
    if skip() {
        return;
    }
    // the F32 experts have no native expert-indexed kernel; exact mode is refused as well
    let f32_bytes = common::tiny_lfm2moe_with(31, &[]);
    with_set(&f32_bytes, |set| {
        assert!(matches!(
            HipLfm2::load(fast_hip(), set, 64),
            Err(strata_hip::HipError::Unsupported(_))
        ));
    });
    let q8_bytes = common::tiny_lfm2moe_q8(31);
    with_set(&q8_bytes, |set| {
        assert!(matches!(
            HipLfm2::load(Hip::open().unwrap(), set, 64),
            Err(strata_hip::HipError::Unsupported(_))
        ));
        assert!(strata_hip::lfm2::plan_fit(set, 64, 1 << 20).is_err());
        assert!(strata_hip::lfm2::plan_fit(set, 64, 1 << 30).is_ok());
    });
}

// covers S24-R017 (a refused slot install leaves the device state untouched)
#[test]
fn a_slot_refused_on_a_late_layer_writes_nothing() {
    if skip() {
        return;
    }
    let bytes = common::tiny_lfm2moe_q8(35);
    with_set(&bytes, |set| {
        let mut m = HipLfm2::load(fast_hip(), set, 64).unwrap();
        let toks: Vec<u32> = (0..12).map(|i| (i * 5 + 1) % N_VOCAB as u32).collect();
        m.prefill(&toks).unwrap();
        let good = m.slot_state().unwrap();
        let before = common::state_digest(&good);
        let mut bad = good.clone();
        // the last layer with a stored state: a feed-forward layer's cache is empty
        let n = bad.layers.len();
        assert!(
            (0..n)
                .rev()
                .any(|i| common::corrupt_layer_state(&mut bad, i)),
            "premise: a layer holds a state"
        );
        assert!(
            m.install_slot_state(bad).is_err(),
            "the corrupt slot is refused"
        );
        assert_eq!(
            common::state_digest(&m.slot_state().unwrap()),
            before,
            "the refused slot must not write the layers before the failing one"
        );
        m.forward(toks[0]).unwrap();
    });
}
