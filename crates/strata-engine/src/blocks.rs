//! Pieces of the per-token arithmetic that `qwen35moe` ([`crate::model`]) and `qwen4exp` ([`crate::model4`]) compute the
//! same way (spec S17-R002). Each function is the arithmetic that sits between two trace points or two projections, so
//! the models keep their own projections, their tracer calls and their residual handling, and only the shared
//! arithmetic lives here. The operation order is unchanged from the original inline code: results are bit-identical.

use crate::ops::{rms_norm_weighted, sigmoid, silu, softplus};
use crate::rope::{RopeScaling, Sections, rope_text_with_scaling};

/// The activation that gates the gated delta net output per value channel. This is the one difference between the
/// two delta nets: `qwen35moe` uses SiLU, `qwen4exp` a sigmoid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OutGate {
    /// `x / (1 + e^-x)`.
    Silu,
    /// `1 / (1 + e^-x)`.
    Sigmoid,
}

impl OutGate {
    fn apply(self, x: f32) -> f32 {
        match self {
            Self::Silu => silu(x),
            Self::Sigmoid => sigmoid(x),
        }
    }
}

/// RMS-normalise each `head_dim` slice of `x` with `gain`, then rotate the whole vector with RoPE at `pos` under
/// `scaling`. This is the query/key pattern of attention (see [`QkNormRope`]) and of the QSA indexer
/// ([`crate::qsa`]), which run the same two steps in the same order. `sections` is the imrope extra-track rule of
/// [`crate::rope::rope_text_with_scaling`] (`None` rotates every pair at the text position). Returns `x.len()`
/// values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn norm_rope_heads(
    x: &[f32],
    gain: &[f32],
    eps: f32,
    head_dim: usize,
    n_rot: usize,
    pos: u32,
    scaling: &RopeScaling,
    sections: Option<&Sections>,
) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (src, dst) in x.chunks_exact(head_dim).zip(out.chunks_exact_mut(head_dim)) {
        rms_norm_weighted(src, gain, eps, dst);
    }
    rope_text_with_scaling(&mut out, head_dim, n_rot, pos, scaling, sections);
    out
}

/// Query/key normalisation and rotation of one attention layer (the gated GQA attention of S04-R020, with IMRoPE for
/// text positions). `q_norm` and `k_norm` are the per-head RMS gains.
pub(crate) struct QkNormRope<'a> {
    /// Head dimension.
    pub(crate) head_dim: usize,
    /// Query heads.
    pub(crate) n_head: usize,
    /// Key/value heads.
    pub(crate) n_kv_head: usize,
    /// Query RMS gain `[head_dim]`.
    pub(crate) q_norm: &'a [f32],
    /// Key RMS gain `[head_dim]`.
    pub(crate) k_norm: &'a [f32],
    /// RMS epsilon.
    pub(crate) eps: f32,
    /// Rotated dimensions per head.
    pub(crate) n_rot: usize,
    /// The rope scaling resolved for the run (spec S20; `none` is the trained rotation).
    pub(crate) rope_scaling: RopeScaling,
}

impl QkNormRope<'_> {
    /// Query half, for one token: `qfull` is the query projection, `n_head` heads of `2 * head_dim` values each (the
    /// query, then the output gate). Returns `(q, gate)`: the normalised and rotated query (`n_head * head_dim`) and
    /// the raw gate (`n_head * head_dim`). `sections`: the model's imrope sections (`None` for none).
    pub(crate) fn query_with(
        &self,
        qfull: &[f32],
        pos: u32,
        sections: Option<&Sections>,
    ) -> (Vec<f32>, Vec<f32>) {
        let hd = self.head_dim;
        let (mut qraw, mut gate) = (vec![0f32; hd * self.n_head], vec![0f32; hd * self.n_head]);
        for h in 0..self.n_head {
            let src = &qfull[h * 2 * hd..(h + 1) * 2 * hd];
            qraw[h * hd..(h + 1) * hd].copy_from_slice(&src[..hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..]);
        }
        let q = norm_rope_heads(
            &qraw,
            self.q_norm,
            self.eps,
            hd,
            self.n_rot,
            pos,
            &self.rope_scaling,
            sections,
        );
        (q, gate)
    }

    /// Key half, for one token: `kraw` is the key projection, `n_kv_head * head_dim` values (extra input is ignored).
    /// Returns the normalised and rotated key (`n_kv_head * head_dim`). `sections` as in [`Self::query_with`].
    pub(crate) fn key_with(&self, kraw: &[f32], pos: u32, sections: Option<&Sections>) -> Vec<f32> {
        let n = self.head_dim * self.n_kv_head;
        norm_rope_heads(
            &kraw[..n],
            self.k_norm,
            self.eps,
            self.head_dim,
            self.n_rot,
            pos,
            &self.rope_scaling,
            sections,
        )
    }

    /// Both halves for one token: `qfull` as in [`Self::query_with`], `kraw` as in [`Self::key_with`]. Returns
    /// `(q, gate, k)`. Position `pos` sets the rotation angles.
    pub(crate) fn apply_with(
        &self,
        qfull: &[f32],
        kraw: &[f32],
        pos: u32,
        sections: Option<&Sections>,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (q, gate) = self.query_with(qfull, pos, sections);
        (q, gate, self.key_with(kraw, pos, sections))
    }

    /// [`Self::apply_with`] without imrope sections (the all-tracks-equal rotation).
    #[cfg(test)]
    pub(crate) fn apply(
        &self,
        qfull: &[f32],
        kraw: &[f32],
        pos: u32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        self.apply_with(qfull, kraw, pos, None)
    }
}

/// The two per-value-head gates of one gated delta net token: `beta = sigmoid(beta_raw)` and the log decay
/// `g = softplus(alpha_raw + dt_bias) * a`. All four slices have one entry per value head. Returns `(beta, g)`.
pub(crate) fn delta_gates(
    beta_raw: &[f32],
    alpha_raw: &[f32],
    dt_bias: &[f32],
    a: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    debug_assert!(alpha_raw.len() == beta_raw.len() && dt_bias.len() == a.len());
    let beta: Vec<f32> = beta_raw.iter().map(|&b| sigmoid(b)).collect();
    let g: Vec<f32> = alpha_raw
        .iter()
        .zip(dt_bias)
        .zip(a)
        .map(|((&al, &dt), &aa)| softplus(al + dt) * aa)
        .collect();
    (beta, g)
}

/// Output of the gated delta net for one token: the RMS norm of each value head (`o` is `n_v_heads * head_dim`, `norm`
/// is `head_dim`), then multiplied channel by channel by `act(z)`. Writes `out` (`n_v_heads * head_dim`).
pub(crate) fn gated_head_norm(
    o: &[f32],
    z: &[f32],
    norm: &[f32],
    eps: f32,
    head_dim: usize,
    act: OutGate,
    out: &mut [f32],
) {
    for (oh, nh) in o.chunks_exact(head_dim).zip(out.chunks_exact_mut(head_dim)) {
        rms_norm_weighted(oh, norm, eps, nh);
    }
    for (n, &zv) in out.iter_mut().zip(z) {
        *n *= act.apply(zv);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in [-1, 1) (SplitMix64), so the tests need no extra dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    /// `|got - want| <= tol * (1 + |want|)` element by element.
    fn assert_close(got: &[f32], want: &[f64], tol: f64, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            let err = (f64::from(g) - w).abs();
            assert!(
                err <= tol * (1.0 + w.abs()),
                "{what}[{i}]: got {g}, want {w}, error {err}"
            );
        }
    }

    /// Closed-form RMS norm with gain, in f64: `x / sqrt(mean(x^2) + eps) * w`.
    fn ref_rms_weighted(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        let s = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(v, g)| v * s * g).collect()
    }

    /// Closed-form NEOX-style rotation of the first `n_rot` values of each head: pair `i` rotates by
    /// `pos * base^(-2i/n_rot)`, with the angle computed directly rather than by repeated multiplication.
    fn ref_rope_heads(x: &mut [f64], head_dim: usize, n_rot: usize, pos: u32, base: f64) {
        let half = n_rot / 2;
        for head in x.chunks_exact_mut(head_dim) {
            for i in 0..half {
                let theta = f64::from(pos) * base.powf(-2.0 * i as f64 / n_rot as f64);
                let (c, s) = (theta.cos(), theta.sin());
                let (x0, x1) = (head[i], head[i + half]);
                head[i] = x0 * c - x1 * s;
                head[i + half] = x0 * s + x1 * c;
            }
        }
    }

    fn to_f64(v: &[f32]) -> Vec<f64> {
        v.iter().map(|&x| f64::from(x)).collect()
    }

    // covers S17-R002
    #[test]
    fn qk_norm_rope_matches_closed_form_reference() {
        let mut r = Rng(7);
        // (head_dim, n_rot, heads, kv heads): includes a partial rotation (n_rot < head_dim) and a full one
        for &(hd, n_rot, nh, nkv) in &[(16, 8, 4, 2), (8, 8, 2, 1), (16, 16, 2, 2)] {
            let eps = 1e-6f32;
            let base = 10_000f32;
            let q_norm = r.vec(hd, 1.0);
            let k_norm = r.vec(hd, 1.0);
            let qk = QkNormRope {
                head_dim: hd,
                n_head: nh,
                n_kv_head: nkv,
                q_norm: &q_norm,
                k_norm: &k_norm,
                eps,
                n_rot,
                rope_scaling: RopeScaling::unscaled(base),
            };
            for pos in [0u32, 1, 7, 30] {
                let qfull = r.vec(2 * hd * nh, 2.0);
                let kraw = r.vec(hd * nkv, 2.0);
                let (q, gate, k) = qk.apply(&qfull, &kraw, pos);

                let mut want_q = Vec::new();
                let mut want_gate = Vec::new();
                for h in 0..nh {
                    let src = &qfull[h * 2 * hd..(h + 1) * 2 * hd];
                    want_q.extend(ref_rms_weighted(
                        &to_f64(&src[..hd]),
                        &to_f64(&q_norm),
                        f64::from(eps),
                    ));
                    want_gate.extend_from_slice(&src[hd..]);
                }
                ref_rope_heads(&mut want_q, hd, n_rot, pos, f64::from(base));
                let mut want_k = Vec::new();
                for h in 0..nkv {
                    want_k.extend(ref_rms_weighted(
                        &to_f64(&kraw[h * hd..(h + 1) * hd]),
                        &to_f64(&k_norm),
                        f64::from(eps),
                    ));
                }
                ref_rope_heads(&mut want_k, hd, n_rot, pos, f64::from(base));

                let tag = format!("hd={hd} n_rot={n_rot} pos={pos}");
                assert_close(&q, &want_q, 1e-4, &format!("q ({tag})"));
                assert_close(&k, &want_k, 1e-4, &format!("k ({tag})"));
                // the gate is a copy, not arithmetic: it must match bit for bit
                assert_eq!(gate, want_gate, "gate ({tag})");
            }
        }
    }

    // covers S17-R002
    #[test]
    fn delta_gates_matches_closed_form_reference() {
        let mut r = Rng(11);
        let n = 6;
        for _ in 0..8 {
            let beta_raw = r.vec(n, 4.0);
            // alpha + dt reaches above 20, where softplus is the identity
            let alpha_raw = r.vec(n, 30.0);
            let dt_bias = r.vec(n, 2.0);
            let a = r.vec(n, 1.0);
            let (beta, g) = delta_gates(&beta_raw, &alpha_raw, &dt_bias, &a);
            let want_beta: Vec<f64> = beta_raw
                .iter()
                .map(|&b| 1.0 / (1.0 + (-f64::from(b)).exp()))
                .collect();
            let want_g: Vec<f64> = (0..n)
                .map(|h| {
                    let x = f64::from(alpha_raw[h]) + f64::from(dt_bias[h]);
                    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                    sp * f64::from(a[h])
                })
                .collect();
            assert_close(&beta, &want_beta, 1e-5, "beta");
            assert_close(&g, &want_g, 1e-5, "g");
        }
    }

    // covers S17-R002
    #[test]
    fn gated_head_norm_matches_closed_form_reference() {
        let mut r = Rng(23);
        let (nv, hd) = (3, 8);
        let eps = 1e-6f32;
        let norm = r.vec(hd, 1.0);
        for act in [OutGate::Silu, OutGate::Sigmoid] {
            let o = r.vec(nv * hd, 3.0);
            let z = r.vec(nv * hd, 3.0);
            let mut out = vec![0f32; nv * hd];
            gated_head_norm(&o, &z, &norm, eps, hd, act, &mut out);

            let mut want = Vec::new();
            for h in 0..nv {
                want.extend(ref_rms_weighted(
                    &to_f64(&o[h * hd..(h + 1) * hd]),
                    &to_f64(&norm),
                    f64::from(eps),
                ));
            }
            for (w, &zv) in want.iter_mut().zip(&z) {
                let zf = f64::from(zv);
                *w *= match act {
                    OutGate::Silu => zf / (1.0 + (-zf).exp()),
                    OutGate::Sigmoid => 1.0 / (1.0 + (-zf).exp()),
                };
            }
            assert_close(&out, &want, 1e-5, &format!("{act:?}"));
        }
    }
}
