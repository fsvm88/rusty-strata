//! S27-R019: routed experts held on the Vulkan device give the CPU engine's bits, whatever part of them it holds, the store
//! leaves the reserve of the card free, and the device's activation gives the CPU's bits for every `f32`.
#![allow(missing_docs)]
use std::sync::Arc;

use strata_testkit as common;

use common::moe_engine::with_bytes;
use common::require::{check_hidden_card, missing};
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::{self, NemoChonk, RELU_CLAMP, relu_sq_clamped};
use strata_engine::offload::{BATCH_MAX, MatvecOffload, register};
use strata_engine::quant::quantize_q8_0;
use strata_engine::residency::StoreSize;
use strata_gguf::{GgufSet, f16_to_f32};
use strata_vulkan::offload::VkOffload;
use strata_vulkan::{Vulkan, act_q8_on_device, device_bytes, relu_sq_on_device, shader};

const TOKENS: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 7, 11, 13];
const MIB: u64 = 1 << 20;
/// What the desktop and other programs may take or give back while a test runs.
const DRIFT: u64 = 128 * MIB;

fn run(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
    let mut st = m.new_state_with(KvFormat::F32);
    TOKENS
        .iter()
        .map(|&t| {
            m.forward(&mut st, t)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        })
        .collect()
}

/// The offload without a store, on the device `vk`.
fn matrices(vk: Vulkan, set: &GgufSet) -> VkOffload {
    let dense: Vec<_> = nemochonk::dense_tensors(set)
        .into_iter()
        .map(|d| (d.name, d.rows, d.cols))
        .collect();
    VkOffload::load_on(vk, set, &dense, 1 << 30).unwrap()
}

fn offload(set: &GgufSet, budget: u64, reserve: u64) -> Arc<VkOffload> {
    let mut off = matrices(Vulkan::new().unwrap(), set);
    off.add_expert_store(budget, reserve).unwrap();
    Arc::new(off)
}

fn profile_counts() -> Vec<u64> {
    let mut counts = vec![0; 6 * 8];
    counts[2 * 8 + 4] = 40;
    counts[4 * 8 + 3] = 30;
    counts[3 * 8 + 2] = 20;
    counts[2 * 8 + 1] = 10;
    counts
}

fn profiled(set: &GgufSet, budget: u64, counts: Vec<u64>) -> Arc<VkOffload> {
    let uploads = common::tiny_nemochonk_uploads(set, counts);
    let mut off = matrices(Vulkan::new().unwrap(), set);
    off.add_expert_store(budget, 0).unwrap();
    off.with_expert_profile(&uploads).unwrap();
    Arc::new(off)
}

/// Whether this machine can run the store: a device with double precision, and the shaders.
fn no_store_here() -> bool {
    let able = Vulkan::new().is_ok_and(|vk| vk.float64()) && shader("expert_mxfp4").is_some();
    if !able {
        missing(
            "vulkan",
            "no Vulkan device with double precision or no shaders",
        );
    }
    !able
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    check_hidden_card("", &["vulkan"]);
}

/// The tokens one by one, then as one chunk (the experts of several tokens in one launch), against the CPU's bits.
fn check_bits(m: &NemoChonk<'_>, off: &Arc<VkOffload>, want: &[Vec<u32>], at: &str) {
    let reg = register(off.clone());
    let got = run(m);
    let before = off.expert_products();
    let mut st = m.new_state_with(KvFormat::F32);
    let all = m.forward_batch_all(&mut st, &TOKENS).unwrap();
    drop(reg);
    for (p, (a, b)) in want.iter().zip(&got).enumerate() {
        assert!(a == b, "{at}: position {p} differs");
    }
    let all: Vec<u32> = all.iter().map(|v| v.to_bits()).collect();
    assert!(all == want.concat(), "{at}: the chunk differs");
    let store = off.expert_store_size().is_some();
    assert_eq!(off.expert_products() > before, store, "{at}: chunk");
    assert_eq!(before > 0, store, "{at}: tokens");
    assert_eq!(off.failed_calls(), 0, "{at}");
}

// covers S27-R019
#[test]
fn held_experts_give_the_cpu_engine_bits_at_every_store_size() {
    if no_store_here() {
        return;
    }
    // MXFP4 experts as the real file has them (the only kind the Vulkan store takes)
    for bytes in [
        common::tiny_nemochonk_mxfp4(5),
        common::tiny_nemochonk_mxfp4(7),
    ] {
        with_bytes(&bytes, |set| {
            let m = NemoChonk::load(set).unwrap();
            let want = run(&m);
            // one that holds all 24
            let off = offload(set, 1 << 24, 0);
            let before = device_bytes().0;
            check_bits(&m, &off, &want, "all");
            let took = device_bytes().0 - before;
            let all = off.expert_store_size().unwrap();
            assert!(all.slots >= 24 && all.bytes() <= 1 << 24, "{all:?}");
            // the size reported is what the driver gave, up to its rounding of each buffer
            assert!(took.abs_diff(all.bytes()) <= 1 << 20, "{took}: {all:?}");
            assert!((1..=24).contains(&off.experts_held_count()));
            // one that holds five, and a byte less: the scratch counts
            let five = all.scratch + 5 * all.per_expert;
            for (budget, slots) in [(five, 5), (five - 1, 4)] {
                let off = offload(set, budget, 0);
                check_bits(&m, &off, &want, &format!("budget {budget}"));
                let size = off.expert_store_size().unwrap();
                assert_eq!(size.slots, slots, "budget {budget}: {size:?}");
                let held = off.experts_held_count();
                assert!((1..=slots as usize).contains(&held), "{held} held");
            }
            // none: no budget, or one byte short of one expert
            for budget in [0, all.scratch + all.per_expert - 1] {
                let off = offload(set, budget, 0);
                check_bits(&m, &off, &want, &format!("budget {budget}"));
                assert_eq!(off.expert_store_size(), None, "budget {budget}");
                assert_eq!(off.experts_held_count(), 0);
            }
        });
    }
}

// covers S27-R027
#[test]
fn a_profile_preloads_and_stops_at_the_store_limit() {
    if no_store_here() {
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let m = NemoChonk::load(set).unwrap();
        let want = run(&m);
        let counts = profile_counts();
        let full = profiled(set, 1 << 24, counts.clone());
        assert_eq!(full.experts_held_count(), 4);
        assert_eq!(full.stats().admissions, 4);
        check_bits(&m, &full, &want, "full profile");
        let size = full.expert_store_size().unwrap();

        let limited = profiled(set, size.scratch + 2 * size.per_expert, counts);
        assert_eq!(limited.expert_store_size().unwrap().slots, 2);
        assert_eq!(limited.experts_held_count(), 2);
        assert_eq!(limited.stats().admissions, 2);
        check_bits(&m, &limited, &want, "limited profile");
    });
}

// covers S27-R027
#[test]
fn an_empty_profile_keeps_the_store_lazy() {
    if no_store_here() {
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let m = NemoChonk::load(set).unwrap();
        let want = run(&m);
        let off = profiled(set, 1 << 24, vec![0; 6 * 8]);
        assert_eq!(off.expert_store_size(), None);
        assert_eq!(off.experts_held_count(), 0);
        check_bits(&m, &off, &want, "empty profile");
    });
}

// covers S27-R027
#[test]
fn a_profile_requires_a_configured_store() {
    if no_store_here() {
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let uploads = common::tiny_nemochonk_uploads(set, profile_counts());
        let mut off = matrices(Vulkan::new().unwrap(), set);
        let error = off
            .with_expert_profile(&uploads)
            .map(|_| ())
            .expect_err("a profile without a store must be refused")
            .to_string();
        assert!(error.contains("expert_cache_mib"), "{error}");
    });
}

// covers S27-R027, S27-R025
#[test]
fn a_guard_rebuild_does_not_replay_the_profile() {
    if no_store_here() {
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let m = NemoChonk::load(set).unwrap();
        let want = run(&m);
        let off = profiled(set, 1 << 24, profile_counts());
        assert_eq!(off.experts_held_count(), 4);
        assert!(off.drop_store());
        assert_eq!(off.expert_store_size(), None);
        assert_eq!(off.experts_held_count(), 0);
        assert!(off.rebuild_store());
        assert_eq!(off.expert_store_size(), None);
        assert_eq!(off.experts_held_count(), 0);
        assert_eq!(
            off.stats().admissions,
            4,
            "the profile is not uploaded again"
        );
        check_bits(&m, &off, &want, "guard rebuild");
    });
}

// covers S27-R016, S27-R019: every number of tokens an expert can have in a chunk's launch
#[test]
fn experts_of_several_tokens_have_the_scalar_kernels_bits() {
    if no_store_here() {
        return;
    }
    with_bytes(&common::dense_chunks::file(), |set| {
        let tensors = common::dense_chunks::tensors();
        common::expert_chunks::check(&|budget| {
            let vk = Vulkan::new().unwrap();
            let mut off = VkOffload::load_on(vk, set, &tensors, 1 << 30).unwrap();
            off.add_expert_store(budget, 0).unwrap();
            let off = Arc::new(off);
            (off.clone(), Box::new(move || off.expert_store_size()))
        });
    });
}

// covers S27-R019: the store is refused, and the offload goes on with its matrices
#[test]
fn a_device_without_double_precision_refuses_the_store_and_keeps_the_matrices() {
    let (Ok(vk), Some(_)) = (
        Vulkan::new_without_float64(),
        shader("matvec_q8_0_exact").and(shader("expert_mxfp4")),
    ) else {
        missing("vulkan", "no Vulkan device or no shaders");
        return;
    };
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let m = NemoChonk::load(set).unwrap();
        let want = run(&m);
        let mut off = matrices(vk, set);
        let e = off.add_expert_store(1 << 24, 0).unwrap_err().to_string();
        assert!(e.contains("double precision"), "{e}");
        let off = Arc::new(off);
        check_bits(&m, &off, &want, "no double precision");
        assert_eq!(off.expert_store_size(), None);
        assert!(off.calls() > 100, "{} device products", off.calls());
        assert_eq!(off.ffns_run(), 0);
        // the experts are not offered to a store that is not there
        assert_eq!(off.stats().expert_misses, 0);
    });
}

/// The free memory of the card, or `None` where the test cannot run. RADV always reports it.
fn free_memory() -> Option<u64> {
    if no_store_here() {
        return None;
    }
    let vk = Vulkan::new().ok()?;
    let free = vk.free_bytes_now();
    assert!(
        free.is_some() || !vk.name().contains("RADV"),
        "RADV has VK_EXT_memory_budget"
    );
    free
}

// covers S27-R019
#[test]
fn a_reserve_larger_than_the_free_memory_keeps_the_experts_on_the_cpu() {
    if free_memory().is_none() {
        missing("vulkan", "no Vulkan device, no shaders or no memory budget");
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let m = NemoChonk::load(set).unwrap();
        let want = run(&m);
        for reserve in [1 << 40, u64::MAX] {
            let off = offload(set, 1 << 24, reserve);
            check_bits(&m, &off, &want, &format!("reserve {reserve}"));
            assert_eq!(off.expert_store_size(), None);
            assert_eq!((off.experts_held_count(), off.expert_products()), (0, 0));
        }
    });
}

/// Builds an offload that may take all but `reserve` of the card, takes `pressure` bytes beside it (in this process; the server's
/// tests do it from another one), and runs.
fn store_under(set: &GgufSet, reserve: u64, pressure: u64) -> (StoreSize, u64) {
    let vk = Vulkan::new().unwrap();
    let m = NemoChonk::load(set).unwrap();
    let want = run(&m);
    let off = offload(set, 8 << 30, reserve);
    let before = vk.free_bytes_now().unwrap();
    let other = (pressure > 0).then(|| vk.buffer(pressure).unwrap());
    let after = vk.free_bytes_now().unwrap();
    assert!(
        after <= before + DRIFT - pressure,
        "the query does not see an allocation: {before} then {after}"
    );
    check_bits(&m, &off, &want, &format!("pressure {pressure}"));
    // chunks of every length: a command buffer takes some of the card's memory, so the offload must not keep one for each
    let reg = register(off.clone());
    for n in 1..=BATCH_MAX {
        let tokens: Vec<u32> = TOKENS.into_iter().cycle().take(n).collect();
        let mut st = m.new_state_with(KvFormat::F32);
        m.forward_batch_all(&mut st, &tokens).unwrap();
    }
    drop(reg);
    let left = vk.free_bytes_now().unwrap();
    drop(other);
    (off.expert_store_size().unwrap(), left)
}

// covers S27-R019: the free memory is asked for again when the slots are allocated
#[test]
fn memory_taken_after_the_load_shrinks_the_store() {
    let Some(free) = free_memory() else {
        missing("vulkan", "no Vulkan device, no shaders or no memory budget");
        return;
    };
    // at most 768 MiB are taken in all, and 1.5 GiB stay for the desktop
    if free < 2304 * MIB + DRIFT {
        eprintln!("SKIP: only {} MiB free", free >> 20);
        return;
    }
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let reserve = free - 768 * MIB;
        let (alone, left) = store_under(set, reserve, 0);
        assert!(alone.bytes() > 768 * MIB - 2 * DRIFT, "{alone:?}");
        assert!(alone.bytes() <= 768 * MIB + DRIFT, "{alone:?}");
        assert!(alone.free.is_some_and(|f| f > reserve), "{alone:?}");
        // tighter than `DRIFT`: a command buffer kept for every chunk length took 67 MiB here; an idle desktop moved by 16
        assert!(
            left + 40 * MIB >= reserve,
            "{} MiB of the reserve used after the store was sized",
            (reserve - left) >> 20
        );
        // the driver gives freed memory back a little later
        let start = std::time::Instant::now();
        while free_memory().unwrap() + 64 * MIB < free {
            assert!(start.elapsed().as_secs() < 10, "the store was not freed");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let (pressed, left) = store_under(set, reserve, 512 * MIB);
        assert!(pressed.bytes() <= 256 * MIB + DRIFT, "{pressed:?}");
        assert!(left + DRIFT >= reserve, "{left} left of {reserve}");
    });
}

/// Inputs per launch.
const BATCH: usize = 1 << 22;

/// The patterns `first + i * stride` whose device and CPU activations differ.
fn differing(first: u32, stride: u32) -> Vec<u32> {
    let input: Vec<u32> = (0..BATCH)
        .map(|i| first.wrapping_add((i as u32).wrapping_mul(stride)))
        .collect();
    let got = relu_sq_on_device(&input, 1.0 / RELU_CLAMP, RELU_CLAMP).unwrap();
    let mut want: Vec<f32> = input.iter().map(|&b| f32::from_bits(b)).collect();
    std::thread::scope(|s| {
        for part in want.chunks_mut(BATCH / 16) {
            s.spawn(move || relu_sq_clamped(part));
        }
    });
    (0..BATCH)
        // the shader may flush a denormal result to zero: it is then below 2^-126 either way
        .filter(|&i| {
            got[i] != want[i].to_bits()
                && !(want[i] < f32::MIN_POSITIVE && f32::from_bits(got[i]) < f32::MIN_POSITIVE)
        })
        .map(|i| input[i])
        .collect()
}

// covers S27-R019
#[test]
fn the_device_activation_matches_on_a_spread_of_inputs() {
    if relu_sq_on_device(&[0], 1.0, 1.0).is_err() {
        missing("vulkan", "no Vulkan device with double precision");
        return;
    }
    let bad = differing(0, 1021);
    assert!(
        bad.is_empty(),
        "{} differ, first {:#010x}",
        bad.len(),
        bad[0]
    );
}

/// All 2^32 inputs; run by hand after a change to either side or to the C library.
// covers S27-R019
#[test]
#[ignore = "exhaustive: run with --release -- --ignored"]
fn the_device_activation_matches_on_every_input() {
    let mut bad = 0u64;
    let mut first_bad = None;
    for batch in 0..(1u64 << 32) / BATCH as u64 {
        let d = differing((batch * BATCH as u64) as u32, 1);
        bad += d.len() as u64;
        first_bad = first_bad.or(d.first().copied());
    }
    assert_eq!(bad, 0, "first {first_bad:x?}");
}

// covers S27-R019: the divisions of the quantisation at the ends of the range of `f32`. A block whose stored scale, an f16, is
// zero adds nothing whatever its quants are, so those may differ there; everything else has the CPU's bits.
#[test]
fn the_device_quantisation_matches_the_cpu_on_extreme_blocks() {
    if relu_sq_on_device(&[0], 1.0, 1.0).is_err() {
        missing("vulkan", "no Vulkan device with double precision");
        return;
    }
    let mut seen = (0, 0);
    for (clamp, input) in common::q8_extremes::inputs() {
        let (q, d) = act_q8_on_device(&input, 1.0 / clamp, clamp).unwrap();
        let q: Vec<u8> = q.iter().flat_map(|w| w.to_le_bytes()).collect();
        let (zero, free) = common::q8_extremes::check(&input, clamp, &q, &d);
        seen = (seen.0 + zero, seen.1 + free);
    }
    eprintln!(
        "{} blocks with a zero scale, {} of them with other quants than the CPU's",
        seen.0, seen.1
    );
    assert!(seen.0 > 0);
}

// covers S27-R019: the quantisation after the activation divides twice, and a driver's division is not exact
#[test]
fn the_device_quantisation_matches_the_cpu_on_many_blocks() {
    if relu_sq_on_device(&[0], 1.0, 1.0).is_err() {
        missing("vulkan", "no Vulkan device with double precision");
        return;
    }
    const BLOCKS: usize = 1 << 20;
    let mut r = 0x9E37_79B9_7F4A_7C15u64;
    let input: Vec<f32> = (0..BLOCKS * 32)
        .map(|i| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            // every block its own magnitude, 2^-8 to 2^7
            let scale = ((i / 32 * 7) % 16) as i32 - 8;
            ((r >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * 2f32.powi(scale)
        })
        .collect();
    let (q, d) = act_q8_on_device(&input, 1.0 / RELU_CLAMP, RELU_CLAMP).unwrap();
    let mut h = input;
    relu_sq_clamped(&mut h);
    let want = quantize_q8_0(&h);
    let bad = want
        .iter()
        .enumerate()
        .filter(|(b, w)| {
            let qs: Vec<u8> = q[b * 8..(b + 1) * 8]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            d[*b] != f16_to_f32(w.d).to_bits()
                || qs.iter().zip(w.qs).any(|(&a, b)| a != b.to_le_bytes()[0])
        })
        .count();
    assert_eq!(bad, 0, "of {BLOCKS} blocks");
}
