//! G3c step 3 tests (spec S19-R063, D11, D12): free device memory and `Split::Auto`. The choice of `K` uses
//! `min(budget, free - reserve)`, and an out-of-memory error on the device build retries with `K - 1` under `Auto` only.
//! Free memory and the allocation failures are injected through [`DevicePlacement`], so every case is deterministic and
//! no VRAM is exhausted (S19-R040). The sysfs reader is tested on a fake root and once on the real card (printed).
//! Every test with a device skips with no adapter or with `STRATA_TEST_GPU=0`.
mod common;

use common::fixture::{self, Cfg, Family};
use common::gpu_or_skip;
use common::hybrid::{Cpu, argmax2};
use common::rel_err;
use strata_gguf::GgufSet;
use strata_gpu::{
    DevicePlacement, EngineError, EngineOptions, GpuError, HybridEngine, Spec, Split,
    free_vram_from,
};

/// The reserve of the tests: 1000 bytes, so the arithmetic is visible (the product default is 700 MiB, D11).
const RESERVE: u64 = 1000;

/// A probe with a fixed free figure and a list of layer counts whose build fails with `OutOfMemory`.
struct Fake {
    free: Option<u64>,
    fail: Vec<usize>,
}

impl DevicePlacement for Fake {
    fn free_bytes(&self) -> Option<u64> {
        self.free
    }

    fn fail_build(&self, k: usize) -> Option<GpuError> {
        self.fail.contains(&k).then(|| GpuError::OutOfMemory {
            context: format!("injected at K={k}"),
        })
    }
}

fn three_layer(family: Family, seed: u64) -> Cfg {
    Cfg {
        n_layer: 3,
        ..Cfg::base(family, seed)
    }
}

// covers S19-R063
// covers S19-R066
#[test]
fn auto_limit_is_the_smaller_of_budget_and_free_minus_reserve() {
    let Some(gpu) = gpu_or_skip("auto_limit_is_the_smaller_of_budget_and_free_minus_reserve")
    else {
        return;
    };
    let cfg = three_layer(Family::Qwen3Moe, 0x3D_0001);
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let spec = Spec::from_set(&set).expect("spec");
    let kv = 12;
    let plan = |k: usize| spec.plan_prefix(kv, k).total();
    let n = spec.layers.len();
    // (budget, free, expected limit): each row checks one arm of min(budget, free - reserve), and the unknown figure
    let rows: Vec<(u64, Option<u64>, u64)> = vec![
        (u64::MAX, None, u64::MAX),
        (plan(2), None, plan(2)),
        (u64::MAX, Some(plan(2) + RESERVE), plan(2)),
        (plan(2), Some(plan(3) + RESERVE), plan(2)),
        (u64::MAX, Some(plan(1) + RESERVE - 1), plan(1) - 1),
        (u64::MAX, Some(RESERVE / 2), 0),
        (u64::MAX, Some(0), 0),
    ];
    for (budget, free, want_limit) in rows {
        let opts = EngineOptions {
            budget,
            kv_capacity: kv,
        };
        let probe = Fake { free, fail: vec![] };
        let eng = HybridEngine::load_with(&gpu, &set, opts, Split::Auto, &probe, RESERVE)
            .expect("auto load");
        let p = eng.placement();
        let brute = (0..=n).rev().find(|&k| plan(k) <= want_limit).unwrap_or(0);
        assert_eq!(p.limit, want_limit, "budget {budget}, free {free:?}: limit");
        assert_eq!(p.free, free, "the free figure is reported");
        assert_eq!(p.reserve, RESERVE);
        assert_eq!(
            p.k, brute,
            "budget {budget}, free {free:?}: K against brute force"
        );
        assert_eq!(eng.split_k(), brute);
        assert_eq!(p.retries, 0, "no allocation failure, no retry");
    }
}

// covers S19-R063
// covers S19-R066
#[test]
fn auto_retries_with_fewer_layers_on_a_typed_allocation_failure() {
    let Some(gpu) = gpu_or_skip("auto_retries_with_fewer_layers_on_a_typed_allocation_failure")
    else {
        return;
    };
    let cfg = three_layer(Family::Qwen2Moe, 0x3D_0002);
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    // the choice is K = 3; its build and the build at K = 2 fail with OutOfMemory, K = 1 is built
    let probe = Fake {
        free: None,
        fail: vec![3, 2],
    };
    let mut eng = HybridEngine::load_with(&gpu, &set, opts, Split::Auto, &probe, RESERVE)
        .expect("auto load survives two allocation failures");
    let p = eng.placement();
    assert_eq!(p.k, 1, "the first K whose build succeeds");
    assert_eq!(p.retries, 2);
    assert_eq!(eng.split_k(), 1);
    let cpu = Cpu::load(&set, Family::Qwen2Moe);
    let mut st = cpu.new_state();
    let mut tok = 3u32;
    let mut worst = 0f64;
    for t in 0..8 {
        let want = cpu.forward(&mut st, tok);
        let (next, got) = eng.step_logits(&gpu, tok).expect("step");
        let rel = rel_err(&got, &want);
        worst = worst.max(rel);
        assert!(rel <= 1e-3, "token {t}: logit rel err {rel:.3e} over 1e-3");
        tok = argmax2(&want).0;
        assert_eq!(next, tok, "token {t}: greedy token");
    }
    println!(
        "auto retry K=1 of 3 (F32, two injected failures): 8 tokens, worst logit rel err {worst:.3e}"
    );
}

// covers S19-R063
// covers S19-R066
#[test]
fn auto_falls_to_the_cpu_when_every_build_fails() {
    let Some(gpu) = gpu_or_skip("auto_falls_to_the_cpu_when_every_build_fails") else {
        return;
    };
    let cfg = three_layer(Family::Mixtral, 0x3D_0003);
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    let probe = Fake {
        free: None,
        fail: vec![1, 2, 3],
    };
    let mut eng = HybridEngine::load_with(&gpu, &set, opts, Split::Auto, &probe, RESERVE)
        .expect("auto load with every device build refused");
    assert_eq!(eng.split_k(), 0);
    assert_eq!(eng.placement().retries, 3);
    assert_eq!(eng.device_plan().total(), 0);
    let cpu = Cpu::load(&set, Family::Mixtral);
    let mut st = cpu.new_state();
    let mut tok = 4u32;
    for t in 0..8 {
        let want = cpu.forward(&mut st, tok);
        let (next, got) = eng.step_logits(&gpu, tok).expect("cpu step");
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "token {t}: K = 0 after the retries is the CPU engine bit for bit"
        );
        tok = argmax2(&want).0;
        assert_eq!(next, tok);
    }
}

// covers S19-R063
// covers S19-R066
#[test]
fn refuse_and_explicit_splits_do_not_retry() {
    let Some(gpu) = gpu_or_skip("refuse_and_explicit_splits_do_not_retry") else {
        return;
    };
    let cfg = three_layer(Family::Qwen3Moe, 0x3D_0004);
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("gguf");
    let opts = EngineOptions {
        budget: u64::MAX,
        kv_capacity: 12,
    };
    let probe = Fake {
        free: None,
        fail: vec![3],
    };
    for split in [Split::Refuse, Split::Layers(3)] {
        match HybridEngine::load_with(&gpu, &set, opts, split, &probe, RESERVE) {
            Err(EngineError::Gpu(GpuError::OutOfMemory { .. })) => {}
            other => panic!(
                "{split:?}: want the OutOfMemory of the build, got {:?}",
                other.err()
            ),
        }
    }
    // a refused build creates no device layer and no CPU tail is left behind: the next load works
    let ok = Fake {
        free: None,
        fail: vec![],
    };
    let eng = HybridEngine::load_with(&gpu, &set, opts, Split::Layers(3), &ok, RESERVE)
        .expect("the load after the refusals");
    assert_eq!(eng.split_k(), 3);
    assert_eq!(eng.placement().retries, 0);
}

// covers S19-R063
#[test]
fn sysfs_free_vram_reads_total_minus_used() {
    // a fake sysfs tree under the cargo tmp directory of this test target (not the system temp directory)
    let root = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("hybrid_vram_sysfs");
    let dev = root.join("sys/bus/pci/devices/0000:09:00.0");
    std::fs::create_dir_all(&dev).expect("fake sysfs");
    std::fs::write(dev.join("mem_info_vram_total"), "17163091968\n").expect("total");
    std::fs::write(dev.join("mem_info_vram_used"), "3000000000\n").expect("used");
    assert_eq!(
        free_vram_from(&root, "0000:09:00.0"),
        Some(17_163_091_968 - 3_000_000_000)
    );
    assert_eq!(free_vram_from(&root, ""), None, "no bus id, no figure");
    assert_eq!(free_vram_from(&root, "0000:0a:00.0"), None, "other card");
    std::fs::write(dev.join("mem_info_vram_used"), "garbage\n").expect("used");
    assert_eq!(free_vram_from(&root, "0000:09:00.0"), None, "unparsable");
    std::fs::write(dev.join("mem_info_vram_used"), "20000000000\n").expect("used");
    assert_eq!(
        free_vram_from(&root, "0000:09:00.0"),
        Some(0),
        "used above total reads as no free memory, never a wrap"
    );
}

// covers S19-R063
#[test]
fn real_card_free_vram_is_printed_or_none() {
    let Some(gpu) = gpu_or_skip("real_card_free_vram_is_printed_or_none") else {
        return;
    };
    let bus = gpu.info().device_pci_bus_id.clone();
    let free = DevicePlacement::free_bytes(&gpu);
    println!(
        "adapter {:?}, pci bus id {bus:?}, free VRAM {free:?}",
        gpu.info().name
    );
    match free {
        Some(f) => assert!(
            f > 0 || bus.is_empty(),
            "a card with no free VRAM is not expected"
        ),
        None => println!("SKIP-free-vram: no sysfs figure for this adapter"),
    }
}
