//! Grouped-query causal attention with a gate (spec S04-R020), dense, f32 KV cache.

use crate::ops::{dot, sigmoid, softmax};

/// Storage precision of cached keys and values (spec S07-R004).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvFormat {
    /// Full precision.
    #[default]
    F32,
    /// Rounded to IEEE half precision on append (llama.cpp's default cache type).
    F16,
}

/// Per-sequence KV cache of one attention layer.
#[derive(Clone, Default)]
pub struct KvCache {
    /// Storage precision.
    pub format: KvFormat,
    /// `[pos][kv_head][head_dim]`
    pub k: Vec<f32>,
    /// `[pos][kv_head][head_dim]`
    pub v: Vec<f32>,
}

/// Attention shape.
#[derive(Clone, Copy, Debug)]
pub struct AttnShape {
    /// Query heads.
    pub n_head: usize,
    /// Key/value heads.
    pub n_kv_head: usize,
    /// Head dimension.
    pub head_dim: usize,
}

/// Appends this token's `k`, `v` (already normed and rotated) and returns `softmax(q k^T / sqrt(d)) v * sigmoid(gate)`
/// for every query head. `q` and `gate` are `n_head * head_dim`.
pub fn attend(
    shape: &AttnShape,
    cache: &mut KvCache,
    q: &[f32],
    gate: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
) {
    let (hd, nkv) = (shape.head_dim, shape.n_kv_head);
    match cache.format {
        KvFormat::F32 => {
            cache.k.extend_from_slice(k);
            cache.v.extend_from_slice(v);
        }
        KvFormat::F16 => {
            let round = |x: &f32| strata_gguf::f16_to_f32(strata_gguf::f32_to_f16(*x));
            cache.k.extend(k.iter().map(round));
            cache.v.extend(v.iter().map(round));
        }
    }
    let n_pos = cache.k.len() / (nkv * hd);
    let group = shape.n_head / nkv;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut scores = vec![0f32; n_pos];
    for h in 0..shape.n_head {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        for (p, s) in scores.iter_mut().enumerate() {
            let kk = &cache.k[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd];
            *s = dot(qh, kk) * scale;
        }
        softmax(&mut scores);
        let o = &mut out[h * hd..(h + 1) * hd];
        o.iter_mut().for_each(|x| *x = 0.0);
        for (p, &w) in scores.iter().enumerate() {
            let vv = &cache.v[(p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd];
            for (ov, &x) in o.iter_mut().zip(vv) {
                *ov += w * x;
            }
        }
        for (ov, &gv) in o.iter_mut().zip(&gate[h * hd..(h + 1) * hd]) {
            *ov *= sigmoid(gv);
        }
    }
}
