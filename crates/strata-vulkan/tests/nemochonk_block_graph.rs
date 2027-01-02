//! S27-R032..R039: whole blocks (GDP and attention, dense and routed) and the output head on the device give the CPU engine's bits. Skips without a device,
//! `glslc` or double precision in shaders.
#![allow(missing_docs)]
use strata_testkit as common;

use common::moe_engine::with_bytes;
use strata_engine::attention::KvStore;
use strata_engine::model::LayerState;
use strata_engine::nemochonk::{NemoChonk, best_cells, layer_norm_reference};
use strata_engine::offload::OffloadStats;
use strata_engine::ops::{axpy, dot, rms_norm_weighted, softmax};
use strata_gguf::Value;
use strata_vulkan::nemochonk::{
    BlockGraph, attend_probe, layer_norm_probe, score_probe, select_probe, stream_probe,
};
use strata_vulkan::topk::TopK;
use strata_vulkan::{Vulkan, shader};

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

/// A repeatable value in `[-1, 1)`.
fn next(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 40) as f32) / ((1u64 << 23) as f32) - 1.0
}

fn random(n: usize, scale: f32, seed: &mut u64) -> Vec<f32> {
    (0..n).map(|_| scale * next(seed)).collect()
}

#[track_caller]
fn bits(got: &[f32], want: &[f32], row: usize, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let bad: Vec<usize> = (0..got.len())
        .filter(|&i| got[i].to_bits() != want[i].to_bits())
        .collect();
    if let Some(&i) = bad.first() {
        panic!(
            "{what}: {} of {} differ, first (row {}, {}): {:e}, CPU {:e}",
            bad.len(),
            got.len(),
            i / row,
            i % row,
            got[i],
            want[i]
        );
    }
}

// covers S27-R032
#[test]
fn a_stream_kernels_at_the_real_width_have_the_cpu_bits() {
    let Some(vk) = device() else { return };
    let (e, ns, n, eps) = (3072usize, 3usize, 4usize, 1e-5f32);
    let mut seed = 0x51ed;
    let mut streams = random(n * ns * e, 3.0, &mut seed);
    // token 1: rows of -0.0; token 2: zeros and one stream only
    streams[ns * e..2 * ns * e].fill(-0.0);
    streams[2 * ns * e..2 * ns * e + e].fill(0.0);
    let read = [0.7f32, -0.3, 1.1];
    let norm = random(e, 2.0, &mut seed);
    let mix_write = random(ns * ns + ns, 1.0, &mut seed);
    let update = random(n * e, 2.0, &mut seed);
    let (got_read, got_streams) =
        stream_probe(&vk, &streams, (&read, &norm, eps), &mix_write, &update).unwrap();

    let mut want_read = vec![0f32; n * e];
    let mut want = vec![0f32; streams.len()];
    for t in 0..n {
        let old = &streams[t * ns * e..(t + 1) * ns * e];
        let mut sum = vec![0f32; e];
        for (s, &w) in read.iter().enumerate() {
            axpy(&mut sum, &old[s * e..(s + 1) * e], w);
        }
        rms_norm_weighted(&sum, &norm, eps, &mut want_read[t * e..(t + 1) * e]);
        for o in 0..ns {
            let dst = &mut want[(t * ns + o) * e..(t * ns + o + 1) * e];
            for i in 0..ns {
                axpy(dst, &old[i * e..(i + 1) * e], mix_write[o * ns + i]);
            }
            axpy(dst, &update[t * e..(t + 1) * e], mix_write[ns * ns + o]);
        }
    }
    bits(&got_read, &want_read, e, "stream read");
    bits(&got_streams, &want, e, "stream write");
}

/// The graph of `blocks` (and the head) against the CPU engine, chunk after chunk, with the states carried. With `store`
/// experts at most in a store on the graph's device, the routed blocks run from it; its counters are returned.
fn chain(bytes: &[u8], blocks: &[usize], head: bool, store: Option<u64>) -> Option<OffloadStats> {
    chunked(bytes, blocks, head, store, &[1, 1, 2, 31, 32, 1])
}

/// [`chain`] with the chunks `chunks`.
fn chunked(
    bytes: &[u8],
    blocks: &[usize],
    head: bool,
    store: Option<u64>,
    chunks: &[usize],
) -> Option<OffloadStats> {
    let mut stats = None;
    with_bytes(bytes, |set| {
        let m = NemoChonk::load(set).unwrap();
        let Some(vk) = device() else { return };
        let mut g = BlockGraph::new(vk, &m, blocks, head).unwrap();
        if let Some(most) = store {
            g.add_expert_store(64 << 20, 0, most).unwrap();
        }
        let (e, ns, vocab) = (m.hp.n_embd, m.hp.n_stream, m.hp.n_vocab);
        let top = 5.min(vocab);
        if head {
            g.select(top).unwrap();
        }
        let mut st = m.new_state();
        let mut seed = 0x77 + blocks.len() as u64;
        let mut pos = 0;
        for &n in chunks {
            let mut streams = random(n * ns * e, 2.0, &mut seed);
            g.set_streams(&streams).unwrap();
            if store.is_some() {
                g.run_stored(&m).unwrap();
            } else {
                g.run_with(&mut |il, logits, latent| m.moe_host_reference(il, logits, latent))
                    .unwrap();
            }
            let what = |s: &str| format!("blocks {blocks:?}, {n} tokens: {s}");
            for (i, &il) in blocks.iter().enumerate() {
                m.block_reference(il, pos, &mut st.layers[il], &mut streams);
                match &st.layers[il] {
                    LayerState::Linear(want) => {
                        let got = g.state(i).unwrap();
                        bits(
                            &got.conv,
                            &want.conv,
                            m.hp.conv_dim(),
                            &what(&format!("history of block {il}")),
                        );
                        bits(
                            &got.s,
                            &want.s,
                            m.hp.gdp_dk,
                            &what(&format!("state of block {il}")),
                        );
                    }
                    LayerState::Attn(want) => {
                        let got = g.attn_state(i).unwrap();
                        let (KvStore::F32(k), KvStore::F32(v)) = (&want.k, &want.v) else {
                            panic!("an F32 cache");
                        };
                        for (got, want, row, name) in [
                            (&got.keys, k, m.hp.head_dim, "keys"),
                            (&got.values, v, m.hp.head_dim, "values"),
                            (&got.index, &want.index.raw, m.hp.idx_dim, "indexer keys"),
                        ] {
                            bits(got, want, row, &what(&format!("{name} of block {il}")));
                        }
                    }
                    _ => panic!("block {il} has another state"),
                }
            }
            bits(&g.streams().unwrap(), &streams, e, &what("streams"));
            if head {
                let want: Vec<f32> = streams
                    .chunks(ns * e)
                    .flat_map(|s| m.head(s).unwrap())
                    .collect();
                bits(&g.logits().unwrap(), &want, vocab, &what("logits"));
                let last = &want[(n - 1) * vocab..];
                let mut order: Vec<u32> = (0..vocab as u32).collect();
                order.sort_by(|&a, &b| {
                    last[b as usize]
                        .total_cmp(&last[a as usize])
                        .then(a.cmp(&b))
                });
                let want: Vec<(f32, u32)> = order[..top]
                    .iter()
                    .map(|&i| (last[i as usize], i))
                    .collect();
                assert_eq!(
                    g.candidates().unwrap().candidates,
                    want,
                    "{}",
                    what("top-k")
                );
            }
            pos += n;
        }
        stats = g.expert_stats();
    });
    stats
}

// covers S27-R036: every expert fits, so after the first choice of one it runs on the card
#[test]
fn i_routed_blocks_with_every_expert_in_the_store_have_the_cpu_bits() {
    let Some(s) = chain(
        &common::tiny_nemochonk_mxfp4(7),
        &[3],
        false,
        Some(u64::MAX),
    ) else {
        return;
    };
    assert!(s.expert_hits > 0 && s.expert_misses == 0, "{s:?}");
    assert_eq!(s.failed_calls, 0, "{s:?}");
}

// covers S27-R036: fewer slots than experts, so the card and the CPU share the items of one launch
#[test]
fn j_routed_blocks_with_part_of_the_experts_in_the_store_have_the_cpu_bits() {
    let Some(s) = chain(
        &common::tiny_nemochonk_dense_mxfp4(13, 64),
        &[0, 1, 3, 5],
        true,
        Some(4),
    ) else {
        return;
    };
    assert!(s.expert_hits > 0 && s.expert_misses > 0, "{s:?}");
    assert!(s.experts_resident <= 4 && s.failed_calls == 0, "{s:?}");
}

// covers S27-R036: stacks the store does not take (a latent width of 24) are all computed on the CPU
#[test]
fn k_experts_the_store_does_not_take_run_on_the_cpu() {
    let Some(s) = chain(
        &common::tiny_nemochonk_dense(13, 64),
        &[3],
        false,
        Some(u64::MAX),
    ) else {
        return;
    };
    assert!(s.expert_hits == 0 && s.expert_misses > 0, "{s:?}");
}

// covers S27-R033: one dense block on its own, so a failure names its kind
#[test]
fn b_a_dense_block_has_the_cpu_bits() {
    chain(&common::tiny_nemochonk_dense(7, 64), &[0], false, None);
}

// covers S27-R033
#[test]
fn c_blocks_without_an_ffn_and_the_head_have_the_cpu_bits() {
    chain(&common::tiny_nemochonk_dense(7, 64), &[1], false, None);
    chain(&common::tiny_nemochonk_dense(9, 64), &[], true, None);
}

// covers S27-R033: several blocks in one submission (2 and 4 are attention blocks: both sides leave them out)
#[test]
fn d_a_chain_of_blocks_and_the_head_has_the_cpu_bits() {
    chain(
        &common::tiny_nemochonk_dense(11, 128),
        &[0, 1, 5],
        true,
        None,
    );
}

// covers S27-R035: an F32 router, a Q8_0 latent projection and a Q8_0 projection back (latent width 32, MXFP4 experts)
#[test]
fn f_a_routed_block_has_the_cpu_bits() {
    chain(&common::tiny_nemochonk_mxfp4(7), &[3], false, None);
}

// covers S27-R035: a latent width of 24, so the projection back is F32; routed and dense blocks in one run, and the head
#[test]
fn g_dense_and_routed_blocks_chain_with_the_cpu_bits() {
    chain(
        &common::tiny_nemochonk_dense(13, 64),
        &[0, 1, 3, 5],
        true,
        None,
    );
}

// covers S27-R035
#[test]
fn h_a_routed_block_without_its_experts_fails() {
    with_bytes(&common::tiny_nemochonk_mxfp4(5), |set| {
        let m = NemoChonk::load(set).unwrap();
        let Some(vk) = device() else { return };
        let mut g = BlockGraph::new(vk, &m, &[3], false).unwrap();
        g.set_streams(&vec![0.5; m.hp.n_stream * m.hp.n_embd])
            .unwrap();
        let e = g.run().unwrap_err();
        assert!(e.to_string().contains("no experts"), "{e}");
        let e = g
            .run_with(&mut |_, _, _| Some((Vec::new(), Vec::new())))
            .unwrap_err();
        assert!(e.to_string().contains("another shape"), "{e}");
    });
}

// covers S27-R034
#[test]
fn e_what_the_block_graph_does_not_take_is_refused() {
    let refused = |bytes: &[u8], blocks: &[usize], why: &str| {
        with_bytes(bytes, |set| {
            let m = NemoChonk::load(set).unwrap();
            let Some(vk) = device() else { return };
            let e = BlockGraph::new(vk, &m, blocks, true).err().unwrap();
            assert!(e.to_string().contains(why), "{why}: {e}");
        });
    };
    let dense = common::tiny_nemochonk_dense(3, 64);
    let wide = common::tiny_nemochonk_mxfp4_with(3, &top_k(4096));
    refused(&wide, &[2], "top_k");
    refused(&dense, &[9], "no block");
    refused(&common::tiny_nemochonk_q8(3), &[0], "multiple of 32");
    refused(&common::tiny_nemochonk_with(3, &[]), &[1], "Q8_0");
    with_bytes(&dense, |set| {
        let m = NemoChonk::load(set).unwrap();
        let Some(vk) = device() else { return };
        let mut g = BlockGraph::new(vk, &m, &[1], false).unwrap();
        assert!(g.run().is_err(), "no streams yet");
        assert!(g.select(1).is_err(), "no head");
        assert!(g.logits().is_err(), "no head");
        assert!(g.set_streams(&[]).is_err());
        assert!(
            g.set_streams(&vec![0.0; 33 * m.hp.n_stream * m.hp.n_embd])
                .is_err()
        );
        assert!(g.set_streams(&vec![0.0; m.hp.n_embd]).is_err());
        assert!(g.state(1).is_err());
        let Some(vk) = device() else { return };
        let mut g = BlockGraph::new(vk, &m, &[], true).unwrap();
        assert!(g.select(TopK::MAX_K + 1).is_err());
        if let Ok(vk) = Vulkan::new_without_float64() {
            let e = BlockGraph::new(vk, &m, &[0], false).err().unwrap();
            assert!(e.to_string().contains("double precision"), "{e}");
        }
    });
}

fn top_k(k: u32) -> [(&'static str, Value); 1] {
    [("attention.indexer.top_k", Value::U32(k))]
}

// covers S27-R037, S27-R039: an attention block whose tokens read every cell, with whole groups of eight and a tail
#[test]
fn l_an_attention_block_over_all_cells_has_the_cpu_bits() {
    chunked(
        &common::tiny_nemochonk_mxfp4_with(5, &top_k(64)),
        &[2, 4],
        false,
        None,
        &[1, 1, 2, 17, 32],
    );
}

// covers S27-R038: a chunk whose tokens straddle top_k (cells 4 to 7 with a top_k of 4), then longer contexts
#[test]
fn m_an_attention_block_that_selects_its_cells_has_the_cpu_bits() {
    chunked(
        &common::tiny_nemochonk_dense_mxfp4(7, 64),
        &[2],
        false,
        None,
        &[3, 4, 1, 32, 1],
    );
    chunked(
        &common::tiny_nemochonk_mxfp4_with(9, &top_k(16)),
        &[4],
        false,
        None,
        &[13, 7, 32, 32],
    );
}

// covers S27-R037: every block of the model and the head, the experts from a store that holds part of them
#[test]
fn n_the_whole_model_has_the_cpu_bits() {
    let Some(s) = chain(
        &common::tiny_nemochonk_dense_mxfp4(13, 64),
        &[0, 1, 2, 3, 4, 5],
        true,
        Some(4),
    ) else {
        return;
    };
    assert!(s.expert_hits > 0 && s.expert_misses > 0, "{s:?}");
}

// covers S27-R037
#[test]
fn o_a_run_that_passes_the_cache_is_refused_before_it_starts() {
    with_bytes(&common::tiny_nemochonk_dense_mxfp4(5, 64), |set| {
        let m = NemoChonk::load(set).unwrap();
        let Some(vk) = device() else { return };
        let mut g = BlockGraph::new_with_cells(vk, &m, &[2], false, 8).unwrap();
        let mut host = |il: usize, a: &[f32], b: &[f32]| m.moe_host_reference(il, a, b);
        let each = m.hp.n_stream * m.hp.n_embd;
        g.set_streams(&vec![0.5; 5 * each]).unwrap();
        g.run_with(&mut host).unwrap();
        let before = g.streams().unwrap();
        let e = g.run_with(&mut host).unwrap_err();
        assert!(e.to_string().contains("pass the cache"), "{e}");
        assert_eq!(g.streams().unwrap(), before);
        g.set_streams(&vec![0.5; 3 * each]).unwrap();
        g.run_with(&mut host).unwrap();
        assert_eq!(g.attn_state(0).unwrap().keys.len(), 8 * m.hp.head_dim);
        assert!(g.state(0).is_err(), "no recurrent state");
    });
}

// covers S27-R038: the LayerNorm at the real widths (the input's 3072, the indexer key's 128)
#[test]
fn p_layer_norm_at_the_real_widths_has_the_cpu_bits() {
    let Some(vk) = device() else { return };
    let mut seed = 0x1a7e;
    for n in [128usize, 3072] {
        let x = random(32 * n, 3.0, &mut seed);
        let w = random(n, 2.0, &mut seed);
        let b = random(n, 0.5, &mut seed);
        let got = layer_norm_probe(&vk, &x, (&w, &b, 1e-6)).unwrap();
        let want: Vec<f32> = x
            .chunks(n)
            .flat_map(|x| layer_norm_reference(x, &w, &b, 1e-6))
            .collect();
        bits(&got, &want, n, &format!("layer norm of {n}"));
    }
}

// covers S27-R038: the scores at the real shape (4 heads of 128)
#[test]
fn q_indexer_scores_at_the_real_shape_have_the_cpu_bits() {
    let Some(vk) = device() else { return };
    let (heads, dim, cells) = (4usize, 128usize, 3001usize);
    let mut seed = 0x5c0;
    let iq = random(heads * dim, 2.0, &mut seed);
    let iw = random(heads, 3.0, &mut seed);
    let keys = random(cells * dim, 2.0, &mut seed);
    let ws = 1.0 / ((dim * heads) as f32).sqrt();
    let want: Vec<f32> = keys
        .chunks(dim)
        .map(|key| {
            let mut sum = 0f32;
            for (q, &w) in iq.chunks(dim).zip(&iw) {
                sum += dot(q, key).max(0.0) * (w * ws);
            }
            sum
        })
        .collect();
    let got = score_probe(&vk, &iq, &iw, &keys).unwrap();
    bits(&got, &want, 1, "indexer scores");
}

// covers S27-R038: ties, both zeros, NaNs, infinities and negative scores
#[test]
fn r_the_selection_is_that_of_best_cells() {
    let Some(vk) = device() else { return };
    let mut seed = 0x7137;
    let odd = [
        0.0,
        -0.0,
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.5,
        -1.5,
    ];
    let mixed: Vec<f32> = (0..700).map(|i| odd[(i * 7 + i / 9) % odd.len()]).collect();
    // few distinct values, so that the k-th best is a large tie
    let ties: Vec<f32> = random(70_000, 4.0, &mut seed)
        .iter()
        .map(|v| v.round())
        .collect();
    let plain = random(5000, 1.0, &mut seed);
    for scores in [mixed, ties, plain, vec![0.25; 900]] {
        let n = scores.len();
        for k in [1, 5, 255, 256, 257, n / 2, n - 1, 2048] {
            if k >= n {
                continue;
            }
            let want: Vec<u32> = best_cells(&scores, k).iter().map(|&c| c as u32).collect();
            assert_eq!(select_probe(&vk, &scores, k).unwrap(), want, "{k} of {n}");
        }
    }
}

// covers S27-R039: 16 heads of 256 over 2,048 chosen cells, and over short caches with a tail
#[test]
fn s_the_attention_at_the_real_shape_has_the_cpu_bits() {
    let Some(vk) = device() else { return };
    let (heads, hd, cells) = (16usize, 256usize, 2600usize);
    let mut seed = 0xa77e;
    // scores spread over some tens, well inside the range without subnormal weights
    let q = random(heads * hd, 12.0, &mut seed);
    let k = random(cells * hd, 1.0, &mut seed);
    let v = random(cells * hd, 2.0, &mut seed);
    let chosen: Vec<u32> = (0..cells as u32)
        .filter(|c| c % 5 != 3)
        .take(2048)
        .collect();
    assert_eq!(chosen.len(), 2048);
    let scale = 1.0 / (hd as f32).sqrt();
    let check = |list: Option<&[u32]>, cells: usize| {
        let read: Vec<usize> = list.map_or_else(
            || (0..cells).collect(),
            |l| l.iter().map(|&c| c as usize).collect(),
        );
        let mut want = vec![0f32; heads * hd];
        for (q, out) in q.chunks(hd).zip(want.chunks_mut(hd)) {
            let mut s: Vec<f32> = read
                .iter()
                .map(|&p| dot(q, &k[p * hd..(p + 1) * hd]) * scale)
                .collect();
            softmax(&mut s);
            for (&p, &w) in read.iter().zip(&s) {
                axpy(out, &v[p * hd..(p + 1) * hd], w);
            }
        }
        let (k, v) = (&k[..cells * hd], &v[..cells * hd]);
        let got = attend_probe(&vk, (&q, k, v), list, (heads, hd)).unwrap();
        bits(
            &got,
            &want,
            hd,
            &format!("attention over {} cells", read.len()),
        );
    };
    check(Some(&chosen), cells);
    for n in [1, 7, 8, 9, 100, 2048] {
        check(None, n);
    }
}
