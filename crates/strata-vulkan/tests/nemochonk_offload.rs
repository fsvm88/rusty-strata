//! S27-R008: `nemochonk` with its dense matrices on Vulkan gives the CPU engine's bits. Skips without a device or `glslc`.
#![allow(missing_docs)]
use std::sync::Arc;

use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvFormat;
use strata_engine::nemochonk::{self, NemoChonk};
use strata_engine::offload::register;
use strata_vulkan::{VkError, VkOffload, Vulkan, shader};

const TOKENS: [u32; 12] = [5, 17, 3, 90, 41, 41, 8, 63, 2, 7, 11, 13];

fn run(m: &NemoChonk<'_>) -> Vec<Vec<u32>> {
    let mut st = m.new_state_with(KvFormat::F32);
    TOKENS
        .iter()
        .map(|&t| {
            let l = m.forward(&mut st, t).unwrap();
            l.iter().map(|v| v.to_bits()).collect()
        })
        .collect()
}

// covers S27-R026
#[test]
fn a_hidden_card_fails_these_tests_when_it_is_required() {
    common::require::check_hidden_card("", &["vulkan"]);
}

// covers S27-R016: the head's product for a full chunk, with the real vocabulary's number of rows
#[test]
fn a_full_chunk_of_a_large_head_has_the_cpu_bits() {
    if Vulkan::new().is_err() || shader("matvec_q8_0_exact").is_none() {
        common::require::missing("vulkan", "no Vulkan device or no shaders");
        return;
    }
    with_bytes(&common::large_head(), |set| {
        let head = [("output.weight".to_owned(), 262_144, 64)];
        let off = VkOffload::load(set, &head, 1 << 30).unwrap();
        common::check_large_head(set, &off);
    });
}

// covers S27-R008, S27-R016: every number of activations, so every rest a kernel for several of them leaves
#[test]
fn every_number_of_activations_has_the_scalar_kernels_bits() {
    let Ok(vk) = Vulkan::new() else {
        common::require::missing("vulkan", "no Vulkan device");
        return;
    };
    if shader("matvec_q8_0_exact").is_none() {
        common::require::missing("vulkan", "no shaders");
        return;
    }
    let fused = vk.float64();
    with_bytes(&common::dense_chunks::file(), |set| {
        let off = VkOffload::load_on(vk, set, &common::dense_chunks::tensors(), 1 << 30).unwrap();
        common::dense_chunks::check(set, &off, fused);
    });
}

// covers S27-R008
#[test]
fn offloaded_logits_equal_the_cpu_engine_bit_for_bit() {
    check(Vulkan::new);
}

// covers S27-R020: without double precision in shaders the two products of an FFN stay apart
#[test]
fn a_device_without_double_precision_gives_the_same_bits() {
    if let Ok(vk) = Vulkan::new_without_float64() {
        assert!(!vk.float64());
    }
    check(Vulkan::new_without_float64);
}

fn check(open: fn() -> Result<Vulkan, VkError>) {
    let (Ok(vk), Some(_)) = (open(), shader("matvec_q8_0_exact")) else {
        common::require::missing("vulkan", "no Vulkan device or no shaders");
        return;
    };
    let fused = vk.float64();
    with_bytes(&common::tiny_nemochonk_q8(7), |set| {
        let m = NemoChonk::load(set).unwrap();
        let want = run(&m);
        let dense: Vec<_> = nemochonk::dense_tensors(set)
            .into_iter()
            .map(|d| (d.name, d.rows, d.cols))
            .collect();
        assert!(VkOffload::load(set, &dense, 1000).is_err());
        let off = Arc::new(VkOffload::load_on(vk, set, &dense, 1 << 30).unwrap());
        assert_eq!(off.matrices(), dense.len());
        let reg = register(off.clone());
        let got = run(&m);
        // a prompt in chunks: several activations per submission (S27-R016)
        assert_eq!(off.batches_run(), 0);
        let mut st = m.new_state_with(KvFormat::F32);
        let all = m.forward_batch_all(&mut st, &TOKENS).unwrap();
        assert!(off.batches_run() > 0, "no batched submission");
        drop(reg);
        let chunked: Vec<Vec<u32>> = all
            .chunks(all.len() / TOKENS.len())
            .map(|r| r.iter().map(|v| v.to_bits()).collect())
            .collect();
        assert!(off.calls() > 100, "{} device products", off.calls());
        assert_eq!(off.failed_calls(), 0);
        assert!(off.groups_run() > 0, "no grouped submission");
        // covers S27-R020: the FFNs ran as one submission each where the device has double precision in shaders
        assert_eq!(off.ffns_run() > 0, fused, "{} fused FFNs", off.ffns_run());
        for (p, (a, b)) in want.iter().zip(&got).enumerate() {
            assert!(a == b, "position {p} differs");
        }
        assert_eq!(off.failed_calls(), 0);
        for (p, (a, b)) in want.iter().zip(&chunked).enumerate() {
            assert!(a == b, "chunked position {p} differs");
        }
    });
}
