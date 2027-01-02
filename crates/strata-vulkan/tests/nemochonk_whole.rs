//! S27-R040..R044: the whole model on the device as one sequence ([`NemoVk`]) gives the CPU engine's bits, state included.
//! Skips without a device, shaders or double precision. The real-file test is `--ignored`.
#![allow(missing_docs)]
use strata_testkit as common;

use strata_engine::model::{LayerState, SeqState};
use strata_engine::nemo_graph::attn_rows;
use strata_engine::nemochonk::NemoChonk;
use strata_engine::slotfile::Slot;
use strata_gguf::GgufSet;
use strata_vulkan::nemochonk::{HeadRows, NemoOptions, NemoVk};
use strata_vulkan::{Rollback, VkEngine, Vulkan, shader};

const CONTEXT: usize = 128;

fn device() -> Option<Vulkan> {
    let vk = Vulkan::new()
        .ok()
        .filter(|vk| vk.float64() && shader("stream_read").is_some());
    if vk.is_none() {
        common::require::missing(
            "vulkan",
            "no Vulkan device with double precision, or no shaders",
        );
    }
    vk
}

/// A file in memory for the life of the test.
fn leaked(bytes: &[u8]) -> &'static GgufSet {
    Box::leak(Box::new(common::parity::set_of(bytes)))
}

/// The engine on the tiny model with a store of at most four experts, and the CPU engine.
fn pair(context: usize) -> Option<(NemoVk, NemoChonk<'static>)> {
    let vk = device()?;
    let set = leaked(&common::tiny_nemochonk_dense_mxfp4(13, 64));
    let cpu = NemoChonk::load(set).unwrap();
    let options = NemoOptions {
        expert_cache: Some(0),
        ..NemoOptions::default()
    };
    let mut gpu = NemoVk::on(vk, set, context, options).unwrap();
    gpu.add_test_store(4).unwrap();
    Some((gpu, cpu))
}

fn tokens(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 7 + seed) % 90).collect()
}

#[track_caller]
fn same(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let bad = got
        .iter()
        .zip(want)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(bad, 0, "{what}: {bad} of {} differ", got.len());
}

#[track_caller]
fn same_state(got: &SeqState, want: &SeqState, what: &str) {
    assert_eq!(got.pos, want.pos, "{what}");
    for (il, (a, b)) in got.layers.iter().zip(&want.layers).enumerate() {
        match (a, b) {
            (LayerState::Linear(a), LayerState::Linear(b)) => {
                same(&a.conv, &b.conv, &format!("{what}: history of {il}"));
                same(&a.s, &b.s, &format!("{what}: state of {il}"));
            }
            _ => {
                let (a, b) = (attn_rows(a).unwrap(), attn_rows(b).unwrap());
                same(a.keys, b.keys, &format!("{what}: keys of {il}"));
                same(a.values, b.values, &format!("{what}: values of {il}"));
                same(a.index, b.index, &format!("{what}: indexer keys of {il}"));
            }
        }
    }
}

// covers S27-R041, S27-R042
#[test]
fn a_prompt_steps_and_windows_have_the_cpu_bits() {
    let Some((mut gpu, cpu)) = pair(CONTEXT) else {
        return;
    };
    let mut st = cpu.new_state();
    let prompt = tokens(45, 3);
    gpu.prefill(&prompt).unwrap();
    cpu.forward_batch(&mut st, &prompt).unwrap();
    same_state(&gpu.state().unwrap(), &st, "after the prompt");
    for t in tokens(4, 11) {
        let want = cpu.forward(&mut st, t).unwrap();
        same(&gpu.step(t).unwrap(), &want, "step");
    }
    let window = tokens(35, 5);
    let want = cpu.forward_batch_all(&mut st, &window).unwrap();
    same(&gpu.window(&window).unwrap(), &want, "window");
    let last = tokens(3, 2);
    let want = cpu.forward_batch(&mut st, &last).unwrap();
    same(&gpu.run(&last, HeadRows::Last).unwrap(), &want, "last row");
    same_state(&gpu.state().unwrap(), &st, "at the end");
    let s = gpu.expert_stats().unwrap();
    assert!(s.expert_hits > 0 && s.failed_calls == 0, "{s:?}");
}

// covers S27-R042: a slot goes from each engine to the other
#[test]
fn b_slots_are_the_cpu_engines_in_both_directions() {
    let Some((mut gpu, cpu)) = pair(CONTEXT) else {
        return;
    };
    let prompt = tokens(12, 3);
    let id = leaked(&common::tiny_nemochonk_dense_mxfp4(13, 64))
        .model_id()
        .to_string();
    // the CPU engine saves, the device continues
    let mut st = cpu.new_state();
    cpu.forward_batch(&mut st, &prompt).unwrap();
    let bytes = Slot::encode_nemochonk(&id, &prompt, &st, &[]);
    let (ids, _) = gpu.load_slot(&bytes).unwrap();
    assert_eq!(ids, prompt);
    let want = cpu.forward(&mut st, 9).unwrap();
    same(&gpu.step(9).unwrap(), &want, "restored on the card");
    // the device saves, the CPU engine continues
    let mut all = prompt.clone();
    all.push(9);
    let bytes = gpu.slot_bytes(&all, &[]).unwrap();
    let mut back = Slot::decode(&bytes, &id)
        .unwrap()
        .into_nemochonk(&cpu)
        .unwrap();
    same_state(&back, &st, "read back");
    let want = cpu.forward(&mut back, 4).unwrap();
    same(&gpu.step(4).unwrap(), &want, "continued");
    // a reset is a new sequence
    gpu.reset().unwrap();
    let want = cpu.forward(&mut cpu.new_state(), 4).unwrap();
    same(&gpu.step(4).unwrap(), &want, "after a reset");
}

// covers S27-R043
#[test]
fn c_a_rollback_returns_to_the_mark() {
    let Some((mut gpu, cpu)) = pair(CONTEXT) else {
        return;
    };
    assert!(gpu.rollback().is_err(), "no mark");
    let prompt = tokens(9, 3);
    gpu.prefill(&prompt).unwrap();
    let mut st = cpu.new_state();
    cpu.forward_batch(&mut st, &prompt).unwrap();
    gpu.mark().unwrap();
    gpu.window(&tokens(6, 40)).unwrap();
    gpu.rollback().unwrap();
    same_state(&gpu.state().unwrap(), &st, "rolled back");
    let want = cpu.forward_batch_all(&mut st, &tokens(2, 40)).unwrap();
    same(&gpu.window(&tokens(2, 40)).unwrap(), &want, "kept rows");
    // twice to the same mark
    gpu.rollback().unwrap();
    let mut again = cpu.new_state();
    cpu.forward_batch(&mut again, &prompt).unwrap();
    same_state(&gpu.state().unwrap(), &again, "rolled back again");
    gpu.reset().unwrap();
    assert!(gpu.rollback().is_err(), "a reset drops the mark");
}

// covers S27-R044: a failure at block 4, after the blocks before it ran and changed their states
#[test]
fn d_a_failed_call_leaves_the_sequence_failed_until_a_reset_or_an_upload() {
    let Some((mut gpu, cpu)) = pair(CONTEXT) else {
        return;
    };
    let prompt = tokens(6, 3);
    gpu.prefill(&prompt).unwrap();
    let mut st = cpu.new_state();
    cpu.forward_batch(&mut st, &prompt).unwrap();
    let id = leaked(&common::tiny_nemochonk_dense_mxfp4(13, 64))
        .model_id()
        .to_string();
    let saved = Slot::encode_nemochonk(&id, &prompt, &st, &[]);
    let fail = |gpu: &mut NemoVk| {
        gpu.mark().unwrap();
        gpu.fail_at(Some(4));
        assert!(gpu.step(4).is_err());
        gpu.fail_at(None);
        assert!(gpu.is_failed());
        for e in [
            gpu.step(4).unwrap_err(),
            gpu.state().err().unwrap(),
            gpu.mark().unwrap_err(),
            gpu.rollback().unwrap_err(),
        ] {
            assert!(e.to_string().contains("reset the sequence"), "{e}");
        }
    };
    fail(&mut gpu);
    gpu.load_slot(&saved).unwrap();
    let want = cpu.forward(&mut st, 4).unwrap();
    same(&gpu.step(4).unwrap(), &want, "after the upload");
    same_state(&gpu.state().unwrap(), &st, "after the upload");
    fail(&mut gpu);
    gpu.reset().unwrap();
    let want = cpu.forward(&mut cpu.new_state(), 4).unwrap();
    same(&gpu.step(4).unwrap(), &want, "after the reset");
}

// covers S27-R046: a smaller budget drops the whole store, a later one lets it come back, with the same bits either way
#[test]
fn f_the_store_goes_and_comes_back_with_the_same_bits() {
    let Some((mut gpu, cpu)) = pair(CONTEXT) else {
        return;
    };
    let mut st = cpu.new_state();
    let mut steps = |gpu: &mut NemoVk, what: &str| {
        for t in tokens(3, 11) {
            let want = cpu.forward(&mut st, t).unwrap();
            same(&gpu.step(t).unwrap(), &want, what);
        }
    };
    steps(&mut gpu, "with the store");
    assert!(gpu.store_bytes() > 0);
    let (freed, _) = gpu
        .expert_tier_mut()
        .unwrap()
        .resize_expert_cache_bytes(0)
        .unwrap();
    assert!(freed > 0 && gpu.store_bytes() == 0);
    steps(&mut gpu, "dropped");
    assert_eq!(gpu.store_bytes(), 0);
    gpu.expert_tier_mut()
        .unwrap()
        .resize_expert_cache_bytes(1 << 30)
        .unwrap();
    steps(&mut gpu, "back");
    assert!(gpu.store_bytes() > 0);
}

// covers S27-R040, S27-R044: what is refused before anything runs changes nothing
#[test]
fn e_refusals_leave_the_sequence_usable() {
    let Some((mut gpu, cpu)) = pair(8) else {
        return;
    };
    gpu.prefill(&tokens(5, 3)).unwrap();
    let e = gpu.prefill(&tokens(4, 3)).unwrap_err().to_string();
    assert!(e.contains("leave the context of"), "{e}");
    assert!(gpu.step(1000).is_err());
    let mut long = cpu.new_state();
    cpu.forward_batch(&mut long, &tokens(9, 1)).unwrap();
    assert!(gpu.set_state(&long).is_err());
    assert!(!gpu.is_failed() && gpu.pos() == 5);
    let mut st = cpu.new_state();
    cpu.forward_batch(&mut st, &tokens(5, 3)).unwrap();
    let want = cpu.forward(&mut st, 1).unwrap();
    same(&gpu.step(1).unwrap(), &want, "after the refusals");
    let set = leaked(&common::tiny_nemochonk_dense_mxfp4(13, 64));
    let options = NemoOptions {
        budget: Some(1),
        ..NemoOptions::default()
    };
    let Some(vk) = device() else { return };
    let e = NemoVk::on(vk, set, 8, options).err().unwrap().to_string();
    assert!(e.contains("vram_budget_mib"), "{e}");
}

// covers S27-R041 on the real file: a few tokens' logits against the CPU engine, bit for bit
#[test]
#[ignore = "needs the real model file, the card and about 60 GB of page cache"]
fn the_real_file_has_the_cpu_bits() {
    let path = std::env::var("STRATA_NEMOCHONK_MODEL").unwrap_or_else(|_| {
        "/var/lib/strata/Strata-data/models/nemochonk-nano-q4/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"
            .into()
    });
    let set: &'static GgufSet = Box::leak(Box::new(
        GgufSet::open(std::path::Path::new(&path)).unwrap(),
    ));
    let cpu = NemoChonk::load(set).unwrap();
    let vk = Vulkan::new().unwrap();
    let mib = |v: Option<u64>| v.map_or(0, |v| v >> 20);
    let room = vk.room_bytes_now();
    // the 13.5 GB cap of model and KV
    let options = NemoOptions {
        budget: Some(13_824 << 20),
        reserve: 500 << 20,
        ..NemoOptions::default()
    };
    let mut gpu = NemoVk::on(vk, set, 4096, options).unwrap();
    println!(
        "room before {} MiB, after the load {} MiB; planned {} MiB, allocated {} MiB (13.5 GB cap, 4096 cells)",
        mib(room),
        mib(Vulkan::new().unwrap().room_bytes_now()),
        gpu.planned_bytes() >> 20,
        strata_vulkan::device_bytes().0 >> 20
    );
    let mut st = cpu.new_state();
    let prompt: Vec<u32> = (0..40).map(|i| 1000 + i * 37).collect();
    gpu.prefill(&prompt).unwrap();
    cpu.forward_batch(&mut st, &prompt).unwrap();
    for (i, t) in [2000u32, 1784, 3021, 1234].into_iter().enumerate() {
        let began = std::time::Instant::now();
        let got = gpu.step(t).unwrap();
        let took = began.elapsed();
        let want = cpu.forward(&mut st, t).unwrap();
        same(&got, &want, &format!("token {i}"));
        println!("token {i}: {took:?} on the graph");
    }
    println!(
        "store {} MiB, {:?}",
        gpu.store_bytes() >> 20,
        gpu.expert_stats()
    );
    same_state(&gpu.state().unwrap(), &st, "state");
}
