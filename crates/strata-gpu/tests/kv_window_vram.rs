//! S07-R005: the host-RAM KV tier. With a residency window the full K/V history is a plain `Vec<f32>` (system RAM), and
//! only the ring, the block staging and the attention accumulators are device buffers. This test measures the process's
//! `drm-memory-vram` (the amdgpu client's VRAM, `/proc/self/fdinfo`) around a full-cache stack and around a windowed one:
//! the windowed stack must add the history *minus* its VRAM footprint less than the full cache does. A separate test
//! binary, so no other test allocates while the counters move.

mod common;

use common::layer_ref::Weights;
use common::{Rng, gpu_or_skip, kquant_rows, process_vram_bytes, unit_vec};
use strata_gpu::{EmbedKind, Embedding, Head, LayerShape, Ops, Stack, StackLayer, WeightKind};

const E: usize = 256;
const NH: usize = 8;
const NKV: usize = 8;
const HD: usize = 64;
const MAX_CTX: usize = 8192;
const WINDOW: usize = 16;
const FFN: usize = 256;
const VOCAB: usize = 64;

// covers S07-R005
#[test]
fn the_window_keeps_the_kv_history_out_of_vram() {
    let Some(gpu) = gpu_or_skip("the_window_keeps_the_kv_history_out_of_vram") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(0x5D_0F_1A);
    let shape = LayerShape {
        n_embd: E,
        n_head: NH,
        n_kv_head: NKV,
        head_dim: HD,
        ffn: FFN,
        max_ctx: MAX_CTX,
        eps: 1e-6,
        rope_base: 10_000.0,
        arch: Default::default(),
    };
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
        eps: 1e-6,
    };
    let kv_bytes = (2 * MAX_CTX * NKV * HD * 4) as u64;

    let base = process_vram_bytes();
    let full = Stack::new_with_embedding(&ops, &specs, &embed, &head, false).expect("full");
    let full_kv = full.memory().kv;
    gpu.wait().expect("wait");
    let full_delta = process_vram_bytes().saturating_sub(base);
    drop(full);
    gpu.wait().expect("wait");
    let after_full = process_vram_bytes();
    let window = Stack::new_with_embedding_window(&ops, &specs, &embed, &head, false, WINDOW)
        .expect("window");
    gpu.wait().expect("wait");
    let win_delta = process_vram_bytes().saturating_sub(after_full);
    assert!(
        window.memory().kv_host == kv_bytes,
        "the history is {} host bytes, want {kv_bytes}",
        window.memory().kv_host
    );
    assert!(
        window.memory().kv < full_kv,
        "the windowed device KV ({}) is smaller than the full cache's ({full_kv})",
        window.memory().kv
    );
    println!(
        "VRAM delta: full cache {full_delta} bytes, windowed {win_delta} bytes (history {kv_bytes} host bytes, device KV {} vs {})",
        window.memory().kv,
        kv_bytes
    );
    // the full cache's KV is ~33.5 MB here; the windowed stack's VRAM grows by the small ring/staging/accumulators
    assert!(
        full_delta >= win_delta + kv_bytes * 3 / 4,
        "the windowed stack must add at least 3/4 of the history less VRAM than the full cache: full {full_delta}, windowed {win_delta}, history {kv_bytes}"
    );
    drop(window);
}
