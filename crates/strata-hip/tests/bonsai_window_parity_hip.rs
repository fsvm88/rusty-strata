//! Ternary Bonsai verify windows against single-token steps on the real file, across the attention kernel's chunk boundaries.
//! Hand-run (`STRATA_REAL_BONSAI=<gguf>`): every case reads `n` tokens, then compares the logits of a 4-row verify window with
//! the logits of the same four tokens fed one at a time on a second pass. The window uses the int8 matrix cores and the
//! matrix-core prompt attention, so the two differ by float rounding; the report shows how much, per history length, so two
//! builds can be compared (`STRATA_BONSAI_PARITY_DUMP=<dir>` also writes each window's logits for an external diff).
#![allow(missing_docs)]

mod common;
use common::argmax;
use strata_engine::attention::KvFormat;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::model35::{HipQwen35, plan_split};

fn tokens(n: usize) -> Vec<u32> {
    // a fixed pseudo-random sequence over the common part of the vocabulary
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            1000 + (x % 60000) as u32
        })
        .collect()
}

// covers S24-R031 (the window and single-token attention paths of a folded Bonsai file agree to rounding)
#[test]
#[ignore = "real Bonsai file + HIP device; hand-run"]
fn bonsai_windows_match_single_steps_across_chunk_boundaries() {
    let Some(path) = std::env::var_os("STRATA_REAL_BONSAI") else {
        eprintln!("SKIP: STRATA_REAL_BONSAI is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12000);
    let dump = std::env::var_os("STRATA_BONSAI_PARITY_DUMP");
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open");
    let context = 4096;
    // the cache format of the run (`STRATA_BONSAI_PARITY_KV`: f32 (default), f16, int8, q4)
    let kv = std::env::var("STRATA_BONSAI_PARITY_KV")
        .map_or(KvFormat::F32, |v| KvFormat::parse(&v).expect("a KV format"));
    let split = plan_split(&set, context, budget_mib << 20, kv).expect("plan");
    // the server's fast mode (the native Bonsai kernels and the decode lane need it)
    let hip = Hip::open().expect("hip");
    hip.set_fast_matvec(true);
    let (kf, vf) = strata_hip::format_codes(kv);
    hip.set_kv_format(kf, vf);
    let mut model = HipQwen35::load_split(hip, &set, context, split).expect("load");
    assert!(model.can_window(), "this file cannot run verify windows");
    model.arm_window(4).expect("arm");
    let all = tokens(context);
    let mut worst_all = 0f64;
    for n in [
        40usize, 127, 128, 129, 130, 250, 255, 256, 257, 258, 383, 384, 385, 511, 512, 513, 1000,
        2047, 2048, 2049, 3001,
    ] {
        let (hist, win) = all.split_at(n);
        let win = &win[..4];
        model.reset().expect("reset");
        model.prefill(hist).expect("prefill");
        let (wl, _) = model.window_rows(win).expect("window");
        let vocab = wl.len() / 4;
        model.reset().expect("reset");
        model.prefill(hist).expect("prefill");
        let mut worst = 0f64;
        let mut flips = 0;
        for (i, &t) in win.iter().enumerate() {
            let want = model.forward(t).expect("forward");
            let got = &wl[i * vocab..(i + 1) * vocab];
            let scale = want.iter().fold(0f32, |a, &b| a.max(b.abs())).max(1e-30);
            let row = got
                .iter()
                .zip(&want)
                .fold(0f64, |a, (&g, &w)| a.max(f64::from((g - w).abs() / scale)));
            worst = worst.max(row);
            if argmax(got) != argmax(&want) {
                flips += 1;
            }
        }
        worst_all = worst_all.max(worst);
        eprintln!(
            "history {n:5}: window vs steps worst relative {worst:.3e}, top-1 flips {flips}/4"
        );
        if let Some(dir) = &dump {
            let bytes: Vec<u8> = wl.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(
                std::path::Path::new(dir).join(format!("win-{n}.bin")),
                bytes,
            )
            .expect("dump");
        }
    }
    eprintln!("worst relative over all histories: {worst_all:.3e}");
}
