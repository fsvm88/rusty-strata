//! S07-R005: the device KV residency window. With `window < max_ctx` the device holds only the newest `window` cells of
//! each layer (a ring) and the older cells live in host-visible memory; attention reads both, walking the cells in the
//! same order as the full-resident kernel, so every logit is **bit-identical** to the full cache's. The tests also check
//! that the device KV bytes shrink, that the host history holds the evicted cells, and that a slot save/restore through
//! `kv_host`/`kv_upload` round-trips. Synthetic qwen3moe-style layers (`common`); skips without an adapter.

mod common;
#[path = "common/shared.rs"]
mod shared;

use common::fixture::{self, Cfg, Family};
use common::layer_ref::Weights;
use common::layer4_run::MAX_CTX;
use common::moe_ref::{Owned, RouterMode};
use common::{Rng, gpu_or_skip, kquant_rows, unit_vec};
use shared::{EPS, TOKENS, bits};
use strata_gguf::GgufSet;
use strata_gpu::{
    EmbedKind, Embedding, EngineOptions, Head, HybridEngine, LayerShape, MoeKinds, MoeShape, Ops,
    RouterType, Split, Stack, StackLayer, WeightKind,
};

const E: usize = 256;
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 64;
const WINDOW: usize = 4;
const ROPE: f32 = 10_000.0;
const FFN: usize = 256;
const NE: usize = 4;
const K: usize = 2;
const F_EXP: usize = 128;
const VOCAB: usize = 64;
fn lshape(ffn: usize) -> LayerShape {
    LayerShape {
        n_embd: E,
        n_head: NH,
        n_kv_head: NKV,
        head_dim: HD,
        ffn,
        max_ctx: MAX_CTX,
        eps: EPS,
        rope_base: ROPE,
        arch: Default::default(),
    }
}

fn mshape() -> MoeShape {
    MoeShape {
        layer: lshape(F_EXP),
        n_expert: NE,
        n_used: K,
        norm: true,
        shared_ffn: 0,
        router: RouterType::F32,
    }
}

// covers S07-R005
#[test]
fn a_resident_window_is_bit_identical_to_the_full_cache() {
    let Some(gpu) = gpu_or_skip("a_resident_window_is_bit_identical_to_the_full_cache") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x5D_0F_05);
    let dense_shape = lshape(FFN);
    let moe_shape = mshape();
    let dense = Weights::random(&mut rng, &dense_shape);
    let moe = Owned::random_kinds(
        &mut rng,
        &moe_shape,
        RouterMode::Random,
        MoeKinds::all(WeightKind::Q8_0),
    );
    let specs = [
        StackLayer::Dense {
            shape: dense_shape,
            w: dense.view(),
        },
        StackLayer::Moe {
            shape: moe_shape,
            w: moe.view(),
            residency: None,
        },
    ];
    let table = kquant_rows(&mut rng, WeightKind::Q8_0, VOCAB, E, 0.05);
    let embed = Embedding {
        kind: EmbedKind::Q8_0,
        table: &table,
        vocab: VOCAB,
        tied: false,
    };
    let head_norm: Vec<f32> = unit_vec(&mut rng, E)
        .iter()
        .map(|v| 1.0 + 0.2 * v)
        .collect();
    let head_w = kquant_rows(&mut rng, WeightKind::Q6K, VOCAB, E, 2e-3);
    let head = Head {
        kind: WeightKind::Q6K,
        vocab: VOCAB,
        norm: &head_norm,
        w: &head_w,
        eps: EPS,
    };

    let mut full = Stack::new_with_embedding(&ops, &specs, &embed, &head, false).expect("full");
    let mut windowed = Stack::new_with_embedding_window(&ops, &specs, &embed, &head, false, WINDOW)
        .expect("window");
    assert!(windowed.dispatches() > 0, "windowed work is not counted");
    assert!(
        windowed.memory().kv < full.memory().kv,
        "the window must hold fewer bytes on the device ({} vs {})",
        windowed.memory().kv,
        full.memory().kv
    );
    assert_eq!(
        windowed.memory().kv_host,
        2 * 2 * MAX_CTX as u64 * (NKV * HD) as u64 * 4,
        "the two layers' history is in host memory"
    );
    assert_eq!(full.memory().kv_host, 0, "a full cache has no host history");

    let tokens: Vec<u32> = (1..=TOKENS as u32)
        .map(|i| (i * 7) % VOCAB as u32)
        .collect();
    for (i, &t) in tokens.iter().enumerate() {
        let a = full.forward_token(&gpu, t).expect("full token");
        let b = windowed.forward_token(&gpu, t).expect("windowed token");
        // the window's host history is exactly the full cache, cell by cell
        for layer in 0..specs.len() {
            let (ka, va) = full.kv_host(&gpu, layer, i + 1).expect("full kv");
            let (kb, vb) = windowed.kv_host(&gpu, layer, i + 1).expect("window kv");
            for (name, a, b) in [("K", &ka, &kb), ("V", &va, &vb)] {
                for (at, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "token {i}, layer {layer}, {name} value {at}"
                    );
                }
            }
        }
        assert_eq!(a.token, b.token, "token {i}: the greedy token");
        assert_eq!(a.logit.to_bits(), b.logit.to_bits(), "token {i}: the logit");
        let la = full.logits_host(&gpu).expect("full logits");
        let lb = windowed.logits_host(&gpu).expect("window logits");
        assert_eq!(bits(&la), bits(&lb), "token {i}: the full logits");
    }
    println!(
        "window {WINDOW} of {MAX_CTX}: {TOKENS} tokens bit-identical, device KV {} vs {} bytes, host history {} bytes",
        windowed.memory().kv,
        full.memory().kv,
        windowed.memory().kv_host
    );
}

// covers S07-R005
#[test]
fn a_windowed_slot_round_trip_resumes_bit_identically() {
    let Some(gpu) = gpu_or_skip("a_windowed_slot_round_trip_resumes_bit_identically") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x5D_0F_06);
    let shape = lshape(FFN);
    let dense = Weights::random(&mut rng, &shape);
    let specs = [StackLayer::Dense {
        shape,
        w: dense.view(),
    }];
    let table = kquant_rows(&mut rng, WeightKind::Q8_0, VOCAB, E, 0.05);
    let embed = Embedding {
        kind: EmbedKind::Q8_0,
        table: &table,
        vocab: VOCAB,
        tied: false,
    };
    let head_norm: Vec<f32> = unit_vec(&mut rng, E)
        .iter()
        .map(|v| 1.0 + 0.2 * v)
        .collect();
    let head_w = kquant_rows(&mut rng, WeightKind::Q6K, VOCAB, E, 2e-3);
    let head = Head {
        kind: WeightKind::Q6K,
        vocab: VOCAB,
        norm: &head_norm,
        w: &head_w,
        eps: EPS,
    };
    // one layer, so the per-layer KV read/upload is the whole state
    let mut a =
        Stack::new_with_embedding_window(&ops, &specs, &embed, &head, false, WINDOW).expect("a");
    let prompts: Vec<u32> = (1..=9u32).collect();
    let mut last = Vec::new();
    for &t in &prompts {
        let _ = a.forward_token(&gpu, t).expect("a token");
        last = a.logits_host(&gpu).expect("a logits");
    }
    // save the state through kv_host and restore it into a fresh windowed stack
    let (k, v) = a.kv_host(&gpu, 0, prompts.len()).expect("save kv");
    let mut b =
        Stack::new_with_embedding_window(&ops, &specs, &embed, &head, false, WINDOW).expect("b");
    b.kv_upload(&gpu, 0, prompts.len(), &k, &v).expect("upload");
    b.set_position(prompts.len()).expect("position");
    // the next token must produce the same logits on both
    let next = 11u32;
    let ta = a.forward_token(&gpu, next).expect("a next");
    let tb = b.forward_token(&gpu, next).expect("b next");
    assert_eq!(ta.token, tb.token);
    assert_eq!(ta.logit.to_bits(), tb.logit.to_bits());
    let la = a.logits_host(&gpu).expect("a next logits");
    let lb = b.logits_host(&gpu).expect("b next logits");
    assert_eq!(
        bits(&la),
        bits(&lb),
        "the restored window resumes bit for bit"
    );
    assert_eq!(last.len(), VOCAB);
    // a position past the uploaded history is refused before the next token can slice a short history
    match b.set_position(prompts.len() + 2) {
        Err(strata_gpu::GpuError::Shape(m)) => assert!(m.contains("uploaded cells"), "{m}"),
        other => panic!("want a typed Shape error, got {other:?}"),
    }
    println!(
        "windowed slot round trip at {} cells: next logits bit-identical",
        prompts.len()
    );
}

// covers S07-R005
/// The engine-level acceptance: a `HybridEngine` with a KV window returns **bit-identical** logits to the full-cache
/// engine with the same split, for `K < N` (the prefix stack, whose attention is the windowed kernel).
#[test]
fn a_windowed_hybrid_engine_matches_the_full_engine_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("a_windowed_hybrid_engine_matches_the_full_engine_bit_for_bit")
    else {
        return;
    };
    let cfg = Cfg {
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 0x5D_0F_07)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: MAX_CTX,
    };
    for k in 1..3 {
        let mut full = HybridEngine::load(&gpu, &set, opts(), Split::Layers(k)).expect("full");
        let mut windowed = HybridEngine::load_with_kv_window(
            &gpu,
            &set,
            opts(),
            Split::Layers(k),
            &gpu,
            strata_gpu::DEFAULT_VRAM_RESERVE,
            WINDOW,
        )
        .expect("window");
        for i in 0..TOKENS {
            let t = (i as u32 * 3 + 2) % VOCAB as u32;
            let (ta, la) = full.step_logits(&gpu, t).expect("full step");
            let (tb, lb) = windowed.step_logits(&gpu, t).expect("window step");
            assert_eq!(ta, tb, "K={k} token {i}: greedy");
            assert_eq!(bits(&la), bits(&lb), "K={k} token {i}: logits");
        }
    }
    println!("windowed HybridEngine at K=1,2: {TOKENS} tokens bit-identical");
}

// covers S07-R005
/// A window at or above the context length is the full-resident cache: `KvCache::new` clamps it to `max_ctx`, so the
/// stack must not take the streamed path for it. It used to (the two places disagreed), which made every token of such
/// a stack fail as `Unsupported` in a release build and trip `record_cell`'s debug assertion in a test build.
#[test]
fn a_window_at_the_context_length_is_the_full_cache() {
    let Some(gpu) = gpu_or_skip("a_window_at_the_context_length_is_the_full_cache") else {
        return;
    };
    let cfg = Cfg {
        n_layer: 3,
        ..Cfg::base(Family::Qwen3Moe, 0x5D_0F_0A)
    };
    let set = GgufSet::from_bytes(fixture::write(&cfg)).expect("fixture gguf");
    let opts = || EngineOptions {
        budget: u64::MAX,
        kv_capacity: MAX_CTX,
    };
    for window in [MAX_CTX, MAX_CTX + 7] {
        for k in 1..3 {
            let mut full = HybridEngine::load(&gpu, &set, opts(), Split::Layers(k)).expect("full");
            let mut windowed = HybridEngine::load_with_kv_window(
                &gpu,
                &set,
                opts(),
                Split::Layers(k),
                &gpu,
                strata_gpu::DEFAULT_VRAM_RESERVE,
                window,
            )
            .expect("window at the capacity");
            for i in 0..TOKENS {
                let t = (i as u32 * 3 + 2) % VOCAB as u32;
                let (ta, la) = full.step_logits(&gpu, t).expect("full step");
                let (tb, lb) = windowed.step_logits(&gpu, t).expect("window step");
                assert_eq!(ta, tb, "window {window} K={k} token {i}: greedy");
                assert_eq!(
                    bits(&la),
                    bits(&lb),
                    "window {window} K={k} token {i}: logits"
                );
            }
        }
    }
    println!("a window at and above the capacity is the full cache: bit-identical");
}

// covers S07-R005
/// A rollback inside the window's range: truncate to 5, feed a different suffix, and the logits are a fresh windowed
/// stack's fed the same prefix and suffix, bit for bit (the ring still holds the cells the shorter sequence reads).
#[test]
fn a_windowed_rollback_matches_a_fresh_sequence() {
    let Some(gpu) = gpu_or_skip("a_windowed_rollback_matches_a_fresh_sequence") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x5D_0F_08);
    let shape = lshape(FFN);
    let dense = Weights::random(&mut rng, &shape);
    let specs = [StackLayer::Dense {
        shape,
        w: dense.view(),
    }];
    let table = kquant_rows(&mut rng, WeightKind::Q8_0, VOCAB, E, 0.05);
    let embed = Embedding {
        kind: EmbedKind::Q8_0,
        table: &table,
        vocab: VOCAB,
        tied: false,
    };
    let head_norm: Vec<f32> = unit_vec(&mut rng, E)
        .iter()
        .map(|v| 1.0 + 0.2 * v)
        .collect();
    let head_w = kquant_rows(&mut rng, WeightKind::Q6K, VOCAB, E, 2e-3);
    let head = Head {
        kind: WeightKind::Q6K,
        vocab: VOCAB,
        norm: &head_norm,
        w: &head_w,
        eps: EPS,
    };
    let make = || {
        Stack::new_with_embedding_window(&ops, &specs, &embed, &head, false, WINDOW).expect("stack")
    };
    let a: Vec<u32> = (1..=9u32).collect();
    let suffix: Vec<u32> = vec![23, 29, 31, 37];
    let mut rolled = make();
    for &t in &a {
        let _ = rolled.forward_token(&gpu, t).expect("a token");
    }
    rolled.truncate_to(5).expect("truncate");
    let mut fresh = make();
    for &t in a.iter().take(5).chain(suffix.iter()) {
        let _ = fresh.forward_token(&gpu, t).expect("fresh token");
    }
    for &t in &suffix {
        let _ = rolled.forward_token(&gpu, t).expect("rolled token");
    }
    let la = rolled.logits_host(&gpu).expect("rolled logits");
    let lb = fresh.logits_host(&gpu).expect("fresh logits");
    assert_eq!(bits(&la), bits(&lb), "rollback inside the window");
    println!(
        "window rollback: 9 -> 5 + {} suffix tokens bit-identical",
        suffix.len()
    );
}

// covers S07-R005
/// The streamed attention stages (score blocks, softmax, value blocks, scale) against `Ops::attention` on the same q/k/v:
/// bit for bit, over several cells and a block boundary.
#[test]
fn the_streamed_attention_ops_match_the_full_kernel_bit_for_bit() {
    let Some(gpu) = gpu_or_skip("the_streamed_attention_ops_match_the_full_kernel_bit_for_bit")
    else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x5D_0F_0A);
    let (nh, nkv, hd, mc) = (2usize, 1usize, 8usize, 16usize);
    let dims = strata_gpu::AttnDims {
        n_head: nh as u32,
        n_kv: nkv as u32,
        hd: hd as u32,
        max_ctx: mc as u32,
    };
    let n = 7usize;
    let q: Vec<f32> = (0..nh * hd).map(|_| rng.unit()).collect();
    let k: Vec<f32> = (0..n * nkv * hd).map(|_| rng.unit()).collect();
    let v: Vec<f32> = (0..n * nkv * hd).map(|_| rng.unit()).collect();
    let want = ops
        .attention_host(&q, &k, &v, dims, n)
        .expect("full kernel");
    let qb = ops.buf_f32(&q).expect("buffer");
    let scb = ops.buf_zero((nh * mc * 4) as u64).expect("buffer");
    let accb = ops.buf_zero((nh * hd * 4) as u64).expect("buffer");
    let invb = ops.buf_zero((nh * 4) as u64).expect("buffer");
    let outb = ops.buf_zero((nh * hd * 4) as u64).expect("buffer");
    let scale = 1.0 / (hd as f32).sqrt();
    let slots = 3usize;
    // scores
    for j0 in (0..n).step_by(slots) {
        let block = (n - j0).min(slots);
        let kb = ops
            .buf_f32(&k[j0 * nkv * hd..(j0 + block) * nkv * hd])
            .expect("buffer");
        let mut g = strata_gpu::Graph::new();
        g.push(ops.kv_score_block(&qb, &kb, &scb, dims, scale, j0 as u32, block as u32));
        g.execute(&gpu, None).expect("score");
    }
    let mut g = strata_gpu::Graph::new();
    g.push(ops.kv_softmax(&scb, &invb, dims, n as u32));
    g.execute(&gpu, None).expect("softmax");
    // values
    for j0 in (0..n).step_by(slots) {
        let block = (n - j0).min(slots);
        let vb = ops
            .buf_f32(&v[j0 * nkv * hd..(j0 + block) * nkv * hd])
            .expect("buffer");
        let mut g = strata_gpu::Graph::new();
        g.push(ops.kv_value_block(&scb, &vb, &accb, dims, j0 as u32, block as u32));
        g.execute(&gpu, None).expect("values");
    }
    let mut g = strata_gpu::Graph::new();
    g.push(ops.kv_scale(&accb, &invb, &outb, dims));
    g.execute(&gpu, None).expect("scale");
    let got = gpu.download_f32(&outb, nh * hd).expect("read");
    assert_eq!(bits(&got), bits(&want), "streamed vs full attention");
    println!("streamed attention: {n} cells, {nh} heads, blocks of {slots}: bit-identical");
}
