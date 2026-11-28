//! A real DeepSeek V4 or V4.1 file with its first layers' matrices on the HIP device (hand-run; ignored by default; spec S24-R009).
//!
//! The files are far larger than video memory, so the offload holds the leading layers that fit `STRATA_HIP_BUDGET_MIB` (default 6144;
//! the 12 GB test cap is 12288) and the CPU engine does the rest. Five tokens are run by the CPU engine alone and then with the offload;
//! every logit must be bit-identical and the device must have computed products. Run one file at a time:
//!
//! ```text
//! STRATA_REAL_DEEPSEEK4X=/var/lib/strata/Strata-data/models/dsv4-flash/UD-Q4_K_XL/DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf \
//!     STRATA_HIP_BUDGET_MIB=11000 cargo test --release -p strata-hip --test deepseek4x_real_hip -- --ignored --nocapture --exact \
//!     a_real_deepseek4_or_41_file_runs_its_first_layers_on_the_device_bit_for_bit
//! ```
#![allow(missing_docs)]

use strata_engine::arch::Arch;
use strata_engine::deepseek4::Deepseek4;
use strata_engine::deepseek41::Deepseek41;
use strata_gguf::GgufSet;
use strata_hip::Hip;
use strata_hip::offload::HipDeepseek4x;

// covers S24-R009
#[test]
#[ignore = "real 150-230 GB file + HIP device; hand-run, one file at a time"]
fn a_real_deepseek4_or_41_file_runs_its_first_layers_on_the_device_bit_for_bit() {
    let Some(path) = std::env::var_os("STRATA_REAL_DEEPSEEK4X") else {
        eprintln!("SKIP: STRATA_REAL_DEEPSEEK4X is not set");
        return;
    };
    let budget_mib: u64 = std::env::var("STRATA_HIP_BUDGET_MIB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6144);
    let set = GgufSet::open(std::path::Path::new(&path)).expect("open the real file");
    set.check_complete().expect("every shard present");
    let prompt = [760u32, 6511, 314, 9338, 369];
    let arch = Arch::from_gguf(&set).expect("arch");
    let want: Vec<Vec<f32>> = match arch {
        Arch::Deepseek4 => {
            let m = Deepseek4::load(&set).expect("cpu");
            let mut st = m.new_state();
            prompt
                .iter()
                .map(|&t| m.forward(&mut st, t).expect("cpu"))
                .collect()
        }
        Arch::Deepseek41 => {
            let m = Deepseek41::load(&set).expect("cpu");
            let mut st = m.new_state();
            prompt
                .iter()
                .map(|&t| m.forward(&mut st, t).expect("cpu"))
                .collect()
        }
        other => panic!("not a V4 file: {}", other.name()),
    };
    let mut dev = HipDeepseek4x::load(Hip::open().expect("HIP device"), &set, 64, budget_mib << 20)
        .expect("offload");
    eprintln!(
        "offload: {} of {} layers, {} matrices, {} MiB on the device",
        dev.device_layers(),
        dev.total_layers(),
        dev.offload().matrices(),
        dev.offload().bytes() >> 20
    );
    let (mut differing, mut worst) = (0usize, 0f32);
    for (i, &tok) in prompt.iter().enumerate() {
        let got = dev.forward(tok).expect("hip");
        let bad = want[i]
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let w = want[i]
            .iter()
            .zip(&got)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("token {i}: {bad} logits differ, worst {w:e}");
        differing += bad;
        worst = worst.max(w);
    }
    eprintln!("products computed on the device: {}", dev.offload().calls());
    assert!(dev.offload().calls() > 0, "the device computed nothing");
    assert_eq!(
        differing, 0,
        "the offloaded logits are not the CPU engine's (worst {worst:e})"
    );
}
