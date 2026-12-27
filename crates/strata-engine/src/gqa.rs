//! Grouped-query attention for one token, shared by the hybrid families (`granitehybrid`, `nemotron_h`, `lfm2`, `gemma4`): the
//! projections, their load, and the attention over the layer's cache.
use strata_gguf::GgufSet;

use crate::attention::KvCache;
use crate::linear::Matrix;
use crate::model::{ModelError, matrix};
use crate::ops::{dot, softmax};
use crate::rope::{RopeScaling, rope_text_interleaved_scaling};

/// The query, key, value and output projections of an attention layer without biases.
pub(crate) struct Projections<'a> {
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    /// `(query heads, key/value heads, head width)`.
    shape: (usize, usize, usize),
}

impl<'a> Projections<'a> {
    /// Loads layer `il`'s projections; a bias tensor is refused, naming the architecture.
    pub fn load(
        set: &'a GgufSet,
        arch: &str,
        il: usize,
        e: usize,
        (nh, nkv, hd): (usize, usize, usize),
    ) -> Result<Self, ModelError> {
        for part in ["q", "k", "v", "output"] {
            let name = format!("blk.{il}.attn_{part}.bias");
            if set.tensor_info(&name).is_some() {
                return Err(ModelError::Unsupported(format!(
                    "tensor {name}: attention biases are not implemented for {arch}"
                )));
            }
        }
        let t = |part: &str| format!("blk.{il}.attn_{part}.weight");
        Ok(Self {
            q: matrix(set, &t("q"), e, nh * hd)?,
            k: matrix(set, &t("k"), e, nkv * hd)?,
            v: matrix(set, &t("v"), e, nkv * hd)?,
            o: matrix(set, &t("output"), nh * hd, e)?,
            shape: (nh, nkv, hd),
        })
    }

    /// One token (`cur` is the normed input): `turn` normalises and rotates the queries and the keys before the attention.
    pub fn attend(
        &self,
        cache: &mut KvCache,
        cur: &[f32],
        scale: f32,
        turn: impl FnOnce(&mut Vec<f32>, &mut Vec<f32>),
    ) -> Vec<f32> {
        let mut q = vec![0f32; self.q.rows];
        let mut k = vec![0f32; self.k.rows];
        let mut v = vec![0f32; self.v.rows];
        Matrix::matvec_group(
            &mut [(&self.q, &mut q), (&self.k, &mut k), (&self.v, &mut v)],
            cur,
        );
        turn(&mut q, &mut k);
        let att = gqa_attend(cache, &q, &k, &v, self.shape, scale, None);
        self.o.rows(&att, 1, false)
    }

    /// [`Self::attend`] as the Mamba2 hybrids run it: `rope` over the first `n_rot` elements of every head when given, and
    /// `attention.scale` (0: `1/sqrt(head_dim)`).
    pub fn attend_hybrid(
        &self,
        cache: &mut KvCache,
        cur: &[f32],
        attention_scale: f32,
        rope: Option<(usize, u32, &RopeScaling)>,
    ) -> Vec<f32> {
        let hd = self.shape.2;
        let scale = if attention_scale == 0.0 {
            1.0 / (hd as f32).sqrt()
        } else {
            attention_scale
        };
        self.attend(cache, cur, scale, |q, k| {
            if let Some((n_rot, pos, scaling)) = rope {
                rope_text_interleaved_scaling(q, hd, n_rot, pos, scaling);
                rope_text_interleaved_scaling(k, hd, n_rot, pos, scaling);
            }
        })
    }
}

/// Grouped-query attention for one token: appends the token's key and value rows (`nkv * head_dim` values each, already
/// rotated when the model rotates) to `cache`, and returns `softmax(q k^T * scale) v` for every query head (`n_head * head_dim`
/// values). With a `window` only the last `window` cells (the new one included) are attended, as llama.cpp's standard
/// sliding-window mask does (a key at distance `d` from the query is visible when `d < window`).
pub(crate) fn gqa_attend(
    cache: &mut KvCache,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    (nh, nkv, hd): (usize, usize, usize),
    scale: f32,
    window: Option<usize>,
) -> Vec<f32> {
    let row = nkv * hd;
    cache.k.push(k, row);
    cache.v.push(v, row);
    let n = cache.k.len() / row;
    let first = window.map_or(0, |w| n.saturating_sub(w));
    let m = n - first;
    let mut kbuf = vec![0f32; m * row];
    let mut vbuf = vec![0f32; m * row];
    cache.k.read(first * row, &mut kbuf, row);
    cache.v.read(first * row, &mut vbuf, row);
    let rep = nh / nkv;
    let mut att = vec![0f32; nh * hd];
    for h in 0..nh {
        let g = h / rep;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut scores: Vec<f32> = (0..m)
            .map(|p| dot(qh, &kbuf[p * row + g * hd..p * row + (g + 1) * hd]) * scale)
            .collect();
        softmax(&mut scores);
        let out = &mut att[h * hd..(h + 1) * hd];
        for (p, &s) in scores.iter().enumerate() {
            let vp = &vbuf[p * row + g * hd..p * row + (g + 1) * hd];
            for (o_, &vv_) in out.iter_mut().zip(vp) {
                *o_ += s * vv_;
            }
        }
    }
    att
}
