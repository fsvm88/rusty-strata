//! The gated full-attention mixer on the device (spec S19-R091, G6d) against the engine's own attention.
//!
//! The reference is the `Mixer::Attn` branch of `Qwen4Exp::forward` (`strata_engine::model4`) on the same input, token by
//! token, over 12 consecutive positions with one shared KV cache. It uses the engine's public functions: `Matrix` for the
//! Q8_0 projections, `attention::attend` (the gated attention with its sigmoid), `rope::rope_text_with` (the imrope
//! sections), and `ops::rms_norm_weighted`. The one piece mirrored here is `blocks::QkNormRope::query_with` and
//! `key_with`, which are `pub(crate)` in strata-engine: the split of the query and the gate, then the per-head RMS norm
//! and the rope, in the same order (blocks.rs lines 88-130).
//!
//! The shapes are the pack's (qwen4exp Swift: head_dim 256, n_rot 64, imrope sections 11,11,10,0, 2 kv heads) with fewer
//! query heads and a narrower model, plus a small head (64, n_rot 16) whose sections put pairs 6 and 7 on the extra
//! track. Each runs with and without sections.

mod common;
#[path = "common/shared.rs"]
mod shared;

use common::{Rng, gpu_or_skip, q8_0_rows, rel_err, unit_vec};
use shared::{BOUND, EPS, TOKENS, q8_matrix};
use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend};
use strata_engine::linear::Matrix;
use strata_engine::ops::rms_norm_weighted;
use strata_engine::rope::{Sections, rope_text_with};
use strata_gguf::GgmlType;
use strata_gpu::{GatedAttention, GattnShape, GattnWeights, Gpu, Graph, Ops};

/// Tokens above this error are counted; a run may have at most one (one flip per run).
const TYPICAL: f64 = 1e-5;
/// Norm-wise relative bound of the KV cache. It is written before the attention, so no flip of the output shows there.
const KV_BOUND: f64 = 1e-5;
const ROPE_BASE: f32 = 1e7;

/// One shape: model width, query and kv heads, head dimension, rotated dimensions, imrope sections.
#[derive(Clone, Copy, Debug)]
struct Case {
    embd: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    n_rot: usize,
    sections: Sections,
}

/// The pack's head layout (head 256, n_rot 64, sections 11,11,10,0) with 4 query heads over 2 kv heads.
const PACK: Case = Case {
    embd: 256,
    n_head: 4,
    n_kv: 2,
    head_dim: 256,
    n_rot: 64,
    sections: [11, 11, 10, 0],
};

/// Head 64, n_rot 16 (8 pairs), sections 2,2,2,2: pairs 6 and 7 are on the extra track.
const SMALL: Case = Case {
    embd: 256,
    n_head: 4,
    n_kv: 1,
    head_dim: 64,
    n_rot: 16,
    sections: [2, 2, 2, 2],
};

/// The attention tensors of one case, as the raw bytes the device and the engine both read.
struct Tensors {
    q: Vec<u8>,
    k: Vec<u8>,
    v: Vec<u8>,
    o: Vec<u8>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

fn tensors(rng: &mut Rng, c: Case) -> Tensors {
    let (qdim, kvdim) = (c.n_head * c.head_dim, c.n_kv * c.head_dim);
    let gain = |rng: &mut Rng| -> Vec<f32> {
        unit_vec(rng, c.head_dim)
            .into_iter()
            .map(|u| 1.0 + 0.5 * u)
            .collect()
    };
    Tensors {
        q: q8_0_rows(rng, 2 * qdim, c.embd, 0.05),
        k: q8_0_rows(rng, kvdim, c.embd, 0.05),
        v: q8_0_rows(rng, kvdim, c.embd, 0.05),
        o: q8_0_rows(rng, c.embd, qdim, 0.05),
        q_norm: gain(rng),
        k_norm: gain(rng),
    }
}

/// The CPU reference: the engine's projections, norms, rope and attention, in the order of `Mixer::Attn`.
struct Reference<'a> {
    c: Case,
    sections: Option<Sections>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    t: &'a Tensors,
    cache: KvCache,
}

impl<'a> Reference<'a> {
    fn new(c: Case, sections: Option<Sections>, t: &'a Tensors) -> Self {
        let (qdim, kvdim) = (c.n_head * c.head_dim, c.n_kv * c.head_dim);
        let m = |data: &'a [u8], rows, cols| Matrix::new(data, GgmlType::Q8_0, rows, cols).unwrap();
        Self {
            c,
            sections,
            q: m(&t.q, 2 * qdim, c.embd),
            k: m(&t.k, kvdim, c.embd),
            v: m(&t.v, kvdim, c.embd),
            o: m(&t.o, c.embd, qdim),
            t,
            cache: KvCache::new(KvFormat::F32),
        }
    }

    /// One token at `pos`; returns the output of the output projection (no residual).
    fn token(&mut self, x: &[f32], pos: u32) -> Vec<f32> {
        let c = self.c;
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_kv);
        let (qdim, kvdim) = (nh * hd, nkv * hd);
        let mut qfull = vec![0f32; 2 * qdim];
        self.q.matvec(x, &mut qfull);
        let mut kraw = vec![0f32; kvdim];
        self.k.matvec(x, &mut kraw);
        let mut vraw = vec![0f32; kvdim];
        self.v.matvec(x, &mut vraw);

        // blocks::QkNormRope::query_with: the query and the gate of each head, the query normed per head, then rope
        let mut q = vec![0f32; qdim];
        let mut gate = vec![0f32; qdim];
        for h in 0..nh {
            let src = &qfull[h * 2 * hd..(h + 1) * 2 * hd];
            rms_norm_weighted(
                &src[..hd],
                &self.t.q_norm,
                EPS,
                &mut q[h * hd..(h + 1) * hd],
            );
            gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
        }
        rope_text_with(&mut q, hd, c.n_rot, pos, ROPE_BASE, self.sections.as_ref());

        // blocks::QkNormRope::key_with: the key normed per head, then rope
        let mut k = vec![0f32; kvdim];
        for h in 0..nkv {
            rms_norm_weighted(
                &kraw[h * hd..(h + 1) * hd],
                &self.t.k_norm,
                EPS,
                &mut k[h * hd..(h + 1) * hd],
            );
        }
        rope_text_with(&mut k, hd, c.n_rot, pos, ROPE_BASE, self.sections.as_ref());

        let mut att = vec![0f32; qdim];
        attend(
            &AttnShape {
                n_head: nh,
                n_kv_head: nkv,
                head_dim: hd,
            },
            &mut self.cache,
            &q,
            &gate,
            &k,
            &vraw,
            None,
            &mut att,
        );
        let mut out = vec![0f32; c.embd];
        self.o.matvec(&att, &mut out);
        out
    }
}

/// Runs `case` (with or without sections) for `TOKENS` positions. Returns the worst output error, the number of tokens
/// above `TYPICAL`, and the KV-cache error.
fn run(gpu: &Gpu, ops: &Ops, c: Case, sections: Option<Sections>, seed: u64) -> (f64, usize, f64) {
    let mut rng = Rng::new(seed);
    let t = tensors(&mut rng, c);
    let shape = GattnShape {
        embd: c.embd,
        n_head: c.n_head,
        n_kv_head: c.n_kv,
        head_dim: c.head_dim,
        n_rot: c.n_rot,
        eps: EPS,
        rope_base: ROPE_BASE,
        max_ctx: 32,
        indexer: None,
    };
    let w = GattnWeights {
        q: q8_matrix(&t.q),
        k: q8_matrix(&t.k),
        v: q8_matrix(&t.v),
        o: q8_matrix(&t.o),
        q_norm: &t.q_norm,
        k_norm: &t.k_norm,
        indexer: None,
    };
    let dev = GatedAttention::new(ops, shape, sections, &w).expect("gated attention");
    let mut cpu = Reference::new(c, sections, &t);

    let y_b = ops.buf_zero((c.embd * 4) as u64).expect("buffer");
    let (mut worst, mut atypical) = (0f64, 0usize);
    for pos in 0..TOKENS {
        let x = unit_vec(&mut rng, c.embd);
        let x_b = ops.buf_f32(&x).expect("buffer");
        let mut g = Graph::new();
        dev.push(ops, &mut g, &x_b, &y_b, pos).expect("push");
        g.execute(gpu, None).expect("graph");
        let got = gpu.download_f32(&y_b, c.embd).expect("read");
        let want = cpu.token(&x, pos as u32);
        let err = rel_err(&got, &want);
        eprintln!("  pos {pos:2}: output rel err {err:.2e}");
        worst = worst.max(err);
        atypical += usize::from(err > TYPICAL);
    }

    let (kc, vc) = dev.kv_host(ops, TOKENS).expect("kv");
    let kv_err = rel_err(&kc, &cpu.cache.k.to_f32()).max(rel_err(&vc, &cpu.cache.v.to_f32()));
    (worst, atypical, kv_err)
}

// covers S19-R091
#[test]
fn gated_attention_matches_engine_over_positions() {
    let Some(gpu) = gpu_or_skip("gated_attention_matches_engine_over_positions") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut seed = 9500u64;
    for c in [PACK, SMALL] {
        for sections in [None, Some(c.sections)] {
            seed += 1;
            let tag = format!(
                "hd {} n_head {} n_kv {} n_rot {} sections {:?}",
                c.head_dim, c.n_head, c.n_kv, c.n_rot, sections
            );
            eprintln!("gated attention, {tag}");
            let (out_err, atypical, kv_err) = run(&gpu, &ops, c, sections, seed);
            eprintln!(
                "  worst output rel err {out_err:.2e}, tokens over {TYPICAL:.0e}: {atypical}, KV cache rel err {kv_err:.2e}"
            );
            assert!(
                out_err < BOUND,
                "{tag}: output {out_err:.2e} over the bound"
            );
            assert!(
                atypical <= 1,
                "{tag}: {atypical} tokens over {TYPICAL:.0e}; at most one rounding flip is allowed"
            );
            assert!(
                kv_err < KV_BOUND,
                "{tag}: KV cache {kv_err:.2e} over the bound"
            );
        }
    }
}

// covers S19-R091
#[test]
fn gated_attention_refuses_a_position_past_the_cache() {
    let Some(gpu) = gpu_or_skip("gated_attention_refuses_a_position_past_the_cache") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(9600);
    let t = tensors(&mut rng, SMALL);
    let shape = GattnShape {
        embd: SMALL.embd,
        n_head: SMALL.n_head,
        n_kv_head: SMALL.n_kv,
        head_dim: SMALL.head_dim,
        n_rot: SMALL.n_rot,
        eps: EPS,
        rope_base: ROPE_BASE,
        max_ctx: 4,
        indexer: None,
    };
    let w = GattnWeights {
        q: q8_matrix(&t.q),
        k: q8_matrix(&t.k),
        v: q8_matrix(&t.v),
        o: q8_matrix(&t.o),
        q_norm: &t.q_norm,
        k_norm: &t.k_norm,
        indexer: None,
    };
    let dev = GatedAttention::new(&ops, shape, None, &w).expect("gated attention");
    let x_b = ops
        .buf_f32(&unit_vec(&mut rng, SMALL.embd))
        .expect("buffer");
    let y_b = ops.buf_zero((SMALL.embd * 4) as u64).expect("buffer");
    let mut g = Graph::new();
    assert!(
        dev.push(&ops, &mut g, &x_b, &y_b, 4).is_err(),
        "position 4 of a 4-cell cache was accepted"
    );
    assert!(dev.push(&ops, &mut g, &x_b, &y_b, 3).is_ok());
}

// covers S19-R104
#[test]
fn gated_attention_refuses_a_kv_upload_larger_than_its_cache() {
    let Some(gpu) = gpu_or_skip("gated_attention_refuses_a_kv_upload_larger_than_its_cache") else {
        return;
    };
    let ops = Ops::new(&gpu);
    let mut rng = Rng::new(9601);
    let t = tensors(&mut rng, SMALL);
    let shape = GattnShape {
        embd: SMALL.embd,
        n_head: SMALL.n_head,
        n_kv_head: SMALL.n_kv,
        head_dim: SMALL.head_dim,
        n_rot: SMALL.n_rot,
        eps: EPS,
        rope_base: ROPE_BASE,
        max_ctx: 4,
        indexer: None,
    };
    let w = GattnWeights {
        q: q8_matrix(&t.q),
        k: q8_matrix(&t.k),
        v: q8_matrix(&t.v),
        o: q8_matrix(&t.o),
        q_norm: &t.q_norm,
        k_norm: &t.k_norm,
        indexer: None,
    };
    let dev = GatedAttention::new(&ops, shape, None, &w).expect("gated attention");
    let width = SMALL.n_kv * SMALL.head_dim;
    // exactly the cache's cells is accepted; one cell more is refused before the device write (an over-long
    // `Queue::write_buffer` is dropped by wgpu and only surfaces as a later, unrelated error)
    let fits = vec![0.5f32; 4 * width];
    dev.kv_upload(&ops, &fits, &fits).expect("4 cells");
    let over = vec![0.5f32; 5 * width];
    let err = dev.kv_upload(&ops, &over, &over).expect_err("5 cells");
    assert!(matches!(err, strata_gpu::GpuError::Shape(_)), "{err:?}");
    // and a length that is not a whole number of cells is still refused
    let ragged = vec![0.5f32; 4 * width + 1];
    let err = dev.kv_upload(&ops, &ragged, &ragged).expect_err("ragged");
    assert!(matches!(err, strata_gpu::GpuError::Shape(_)), "{err:?}");
    // the device is still healthy: the error was a refusal, not an uncaptured validation error
    gpu.check().expect("no deferred device error");
}
