//! CPU reference of one MoE transformer layer (spec S19-R018). Built from `strata_engine` functions only: the attention
//! chain uses the same ops as `layer_ref.rs`, and the feed-forward uses `moe::moe_forward_routed_with` /
//! `moe::moe_forward_with` (the engine's own routing and expert sum), `moe::expert_ffn_add`, `moe::shared_expert_add`,
//! `ops::softmax` and `linear::Matrix`. A forced selection (the device's, S19-R019) goes through `expert_ffn_add`, which
//! is the engine's routed sum in the engine's order; `moe_forced_matches_engine` checks that identity.
#![allow(dead_code, missing_docs)]

use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend_ungated};
use strata_engine::linear::Matrix;
use strata_engine::moe::{
    ExpertSet, MoeTrace, MoeWeights, expert_ffn_add, moe_forward_routed_with, moe_forward_with,
    shared_expert_add,
};
use strata_engine::ops::{dot, rms_norm_weighted, sigmoid, silu, softmax};
use strata_engine::rope::rope_text;
use strata_gguf::GgmlType;
use strata_gpu::{MoeLayerWeights, MoeShape, RouterType, SharedWeights};

use super::layer_ref::head_norm;
use super::{Rng, q8_0_rows};

/// A zero Q8_0 block, the placeholder for the shared expert of a layer without one (never read).
static ZERO_BLOCK: [u8; 34] = [0; 34];

/// One token's output and the intermediates the tests compare against.
#[derive(Clone, Debug, Default)]
pub struct ChainOut {
    /// Layer output.
    pub out: Vec<f32>,
    /// Attention input after RMS norm.
    pub h: Vec<f32>,
    /// Attention output (before the output projection's residual).
    pub att: Vec<f32>,
    /// FFN input after RMS norm.
    pub h2: Vec<f32>,
    /// SwiGLU activations of the selected experts, `[slot][expert_ffn]`.
    pub act: Vec<f32>,
    /// Routed selection used (slot order).
    pub ids: Vec<usize>,
    /// Routed weights used (slot order).
    pub wts: Vec<f32>,
}

/// The CPU layer: borrowed weights, the engine's expert sets, and its own KV cache.
pub struct MoeCpu<'a> {
    pub s: MoeShape,
    pub w: MoeLayerWeights<'a>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    pub moe: MoeWeights<'a>,
    pub cache: KvCache,
}

impl<'a> MoeCpu<'a> {
    pub fn new(s: MoeShape, w: MoeLayerWeights<'a>) -> Self {
        let l = s.layer;
        let (e, hd, nh, nkv, f) = (l.n_embd, l.head_dim, l.n_head, l.n_kv_head, l.ffn);
        let m = |d: &'a [u8], rows: usize, cols: usize| {
            Matrix::new(d, GgmlType::Q8_0, rows, cols).expect("layout")
        };
        let router = match s.router {
            RouterType::F32 => {
                Matrix::new(w.router, GgmlType::F32, s.n_expert, e).expect("f32 router")
            }
            RouterType::Q8_0 => m(w.router, s.n_expert, e),
        };
        let (sh_gate, sh_up, sh_down, sh_gate_inp) = match w.shared {
            Some(sh) => {
                let ms = s.shared_ffn;
                (
                    m(sh.gate, ms, e),
                    m(sh.up, ms, e),
                    m(sh.down, e, ms),
                    sh.gate_inp.to_vec(),
                )
            }
            None => (
                Matrix::new(&ZERO_BLOCK, GgmlType::Q8_0, 1, 32).expect("placeholder"),
                Matrix::new(&ZERO_BLOCK, GgmlType::Q8_0, 1, 32).expect("placeholder"),
                Matrix::new(&ZERO_BLOCK, GgmlType::Q8_0, 1, 32).expect("placeholder"),
                vec![0f32; e],
            ),
        };
        let moe = MoeWeights {
            router,
            gate: ExpertSet::new(w.gate, GgmlType::Q8_0, f, e, s.n_expert).expect("gate stack"),
            up: ExpertSet::new(w.up, GgmlType::Q8_0, f, e, s.n_expert).expect("up stack"),
            down: ExpertSet::new(w.down, GgmlType::Q8_0, e, f, s.n_expert).expect("down stack"),
            sh_gate,
            sh_up,
            sh_down,
            sh_gate_inp,
        };
        Self {
            s,
            w,
            q: m(w.q, nh * hd, e),
            k: m(w.k, nkv * hd, e),
            v: m(w.v, nkv * hd, e),
            o: m(w.o, e, nh * hd),
            moe,
            cache: KvCache::new(KvFormat::F32),
        }
    }

    /// Router logits of `h2` (the engine's router matrix).
    pub fn logits(&self, h2: &[f32]) -> Vec<f32> {
        let mut lg = vec![0f32; self.s.n_expert];
        self.moe.router.matvec(h2, &mut lg);
        lg
    }

    /// Router probabilities of `h2`: `ops::softmax` of the logits.
    pub fn probs(&self, h2: &[f32]) -> Vec<f32> {
        let mut p = self.logits(h2);
        softmax(&mut p);
        p
    }

    /// The engine's routed plus shared output for `h2` (no residual), with the engine's selection and weights.
    pub fn moe_engine(&self, h2: &[f32]) -> (Vec<f32>, Vec<usize>, Vec<f32>) {
        let (e, k, norm) = (self.s.layer.n_embd, self.s.n_used, self.s.norm);
        let mut out = vec![0f32; e];
        let mut nt = |_: &str, _: &[f32]| {};
        let tr: MoeTrace = &mut nt;
        let (ids, wts) = if self.s.shared_ffn != 0 {
            moe_forward_with(&self.moe, h2, k, norm, &mut out, tr)
        } else {
            moe_forward_routed_with(&self.moe.routed(), h2, k, norm, &mut out, tr)
        };
        (out, ids, wts)
    }

    /// The same sum as [`MoeCpu::moe_engine`] for a given selection: `expert_ffn_add` per slot in order, then the shared
    /// expert. Used when the device's selection is the one the reference must follow (S19-R019).
    pub fn moe_forced(&self, h2: &[f32], ids: &[usize], wts: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.s.layer.n_embd];
        for (&e, &wt) in ids.iter().zip(wts) {
            expert_ffn_add(&self.moe, e, h2, wt, &mut out);
        }
        if self.s.shared_ffn != 0 {
            shared_expert_add(&self.moe, h2, &mut out);
        }
        out
    }

    /// SwiGLU activation of expert `e` on `h2` (`silu(gate) * up`, as the engine's `swiglu_ffn`).
    pub fn expert_act(&self, h2: &[f32], e: usize) -> Vec<f32> {
        let (gate, up) = (self.moe.gate.get(e), self.moe.up.get(e));
        let mut g = vec![0f32; gate.rows];
        let mut u = vec![0f32; up.rows];
        gate.matvec(h2, &mut g);
        up.matvec(h2, &mut u);
        g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect()
    }

    /// Down projection of expert `e` on an activation `act`.
    pub fn expert_down(&self, e: usize, act: &[f32]) -> Vec<f32> {
        let d = self.moe.down.get(e);
        let mut out = vec![0f32; d.rows];
        d.matvec(act, &mut out);
        out
    }

    /// The shared expert's output and gate logit `sigmoid(gate_inp . h2)` (S04-R040), as the engine computes them.
    pub fn shared(&self, h2: &[f32]) -> (Vec<f32>, f32) {
        let e = self.s.layer.n_embd;
        let (mut g, mut u) = (
            vec![0f32; self.moe.sh_gate.rows],
            vec![0f32; self.moe.sh_up.rows],
        );
        self.moe.sh_gate.matvec(h2, &mut g);
        self.moe.sh_up.matvec(h2, &mut u);
        let act: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
        let mut out = vec![0f32; e];
        self.moe.sh_down.matvec(&act, &mut out);
        (out, sigmoid(dot(&self.moe.sh_gate_inp, h2)))
    }

    /// The full layer for one token at `pos`. `forced` is the selection to follow (S19-R019); `None` uses the engine's
    /// own routing on this chain's `h2`.
    pub fn chain(&mut self, x: &[f32], pos: u32, forced: Option<(&[usize], &[f32])>) -> ChainOut {
        let l = self.s.layer;
        let (e, hd, nh, nkv, eps) = (l.n_embd, l.head_dim, l.n_head, l.n_kv_head, l.eps);
        let mut h = vec![0f32; e];
        rms_norm_weighted(x, self.w.attn_norm, eps, &mut h);
        let (mut q, mut k, mut v) = (
            vec![0f32; nh * hd],
            vec![0f32; nkv * hd],
            vec![0f32; nkv * hd],
        );
        self.q.matvec(&h, &mut q);
        self.k.matvec(&h, &mut k);
        self.v.matvec(&h, &mut v);
        let mut qn = head_norm(&q, self.w.q_norm, hd, eps);
        let mut kn = head_norm(&k, self.w.k_norm, hd, eps);
        rope_text(&mut qn, hd, hd, pos, l.rope_base);
        rope_text(&mut kn, hd, hd, pos, l.rope_base);
        let mut att = vec![0f32; nh * hd];
        let shape = AttnShape {
            n_head: nh,
            n_kv_head: nkv,
            head_dim: hd,
        };
        attend_ungated(&shape, &mut self.cache, &qn, &kn, &v, None, &mut att);
        let mut o = vec![0f32; e];
        self.o.matvec(&att, &mut o);
        let mixed: Vec<f32> = x.iter().zip(&o).map(|(a, b)| a + b).collect();
        let mut h2 = vec![0f32; e];
        rms_norm_weighted(&mixed, self.w.ffn_norm, eps, &mut h2);
        let (moe_out, ids, wts) = match forced {
            None => self.moe_engine(&h2),
            Some((fi, fw)) => (self.moe_forced(&h2, fi, fw), fi.to_vec(), fw.to_vec()),
        };
        let act: Vec<f32> = ids
            .iter()
            .flat_map(|&ex| self.expert_act(&h2, ex))
            .collect();
        let out: Vec<f32> = mixed.iter().zip(&moe_out).map(|(a, b)| a + b).collect();
        ChainOut {
            out,
            h,
            att,
            h2,
            act,
            ids,
            wts,
        }
    }
}

/// How the router rows are built. `TieStraddle` makes experts 1 and 2 exact logit ties at the k = 2 boundary (expert 0
/// is the clear first), so the routing rule's margin path is exercised with exact ties (S19-R019).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RouterMode {
    Random,
    DupHalf,
    TieStraddle,
}

/// Owned random weights of one MoE layer.
/// The shared expert's owned weights: gate logit vector, gate, up and down projections.
pub type SharedOwned = (Vec<f32>, Vec<u8>, Vec<u8>, Vec<u8>);

/// Owned random weights of one MoE layer.
pub struct Owned {
    pub attn_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub q: Vec<u8>,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
    pub o: Vec<u8>,
    pub router: Vec<u8>,
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
    pub shared: Option<SharedOwned>,
}

impl Owned {
    pub fn random(rng: &mut Rng, s: &MoeShape, mode: RouterMode) -> Self {
        let l = s.layer;
        let (e, hd, nh, nkv, f) = (l.n_embd, l.head_dim, l.n_head, l.n_kv_head, l.ffn);
        let (qd, kd) = (nh * hd, nkv * hd);
        let sc = |cols: usize| 1.0 / (64.0 * (cols as f32).sqrt());
        let gain = |rng: &mut Rng, n: usize| -> Vec<f32> {
            (0..n).map(|_| 1.0 + 0.5 * rng.unit()).collect()
        };
        let router = match s.router {
            RouterType::F32 => {
                let mut rows: Vec<f32> = (0..s.n_expert * e)
                    .map(|_| rng.unit() * 2.0 / (e as f32).sqrt())
                    .collect();
                match mode {
                    RouterMode::Random => {}
                    RouterMode::DupHalf => {
                        // experts n/2.. repeat experts 0..n/2: exact logit ties between them
                        for ex in s.n_expert / 2..s.n_expert {
                            let src = ex - s.n_expert / 2;
                            let row: Vec<f32> = rows[src * e..(src + 1) * e].to_vec();
                            rows[ex * e..(ex + 1) * e].copy_from_slice(&row);
                        }
                    }
                    RouterMode::TieStraddle => {
                        assert!(
                            s.n_expert >= 4 && s.n_used == 2,
                            "TieStraddle is built for 4+ experts, top-2"
                        );
                        // expert 0 well ahead; experts 1 and 2 identical, so they tie at the 2nd/3rd boundary
                        for v in &mut rows[..e] {
                            *v *= 3.0;
                        }
                        let row: Vec<f32> = rows[e..2 * e].to_vec();
                        rows[2 * e..3 * e].copy_from_slice(&row);
                    }
                }
                rows.iter().flat_map(|v| v.to_le_bytes()).collect()
            }
            RouterType::Q8_0 => q8_0_rows(rng, s.n_expert, e, sc(e)),
        };
        let shared = (s.shared_ffn != 0).then(|| {
            let m = s.shared_ffn;
            let gi: Vec<f32> = (0..e)
                .map(|_| rng.unit() * 2.0 / (e as f32).sqrt())
                .collect();
            (
                gi,
                q8_0_rows(rng, m, e, sc(e)),
                q8_0_rows(rng, m, e, sc(e)),
                q8_0_rows(rng, e, m, sc(m)),
            )
        });
        Self {
            attn_norm: gain(rng, e),
            q_norm: gain(rng, hd),
            k_norm: gain(rng, hd),
            ffn_norm: gain(rng, e),
            q: q8_0_rows(rng, qd, e, sc(e)),
            k: q8_0_rows(rng, kd, e, sc(e)),
            v: q8_0_rows(rng, kd, e, sc(e)),
            o: q8_0_rows(rng, e, qd, sc(qd)),
            router,
            gate: q8_0_rows(rng, s.n_expert * f, e, sc(e)),
            up: q8_0_rows(rng, s.n_expert * f, e, sc(e)),
            down: q8_0_rows(rng, s.n_expert * e, f, sc(f)),
            shared,
        }
    }

    pub fn view(&self) -> MoeLayerWeights<'_> {
        MoeLayerWeights {
            attn_norm: &self.attn_norm,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            ffn_norm: &self.ffn_norm,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            o: &self.o,
            router: &self.router,
            gate: &self.gate,
            up: &self.up,
            down: &self.down,
            shared: self.shared.as_ref().map(|(gi, g, u, d)| SharedWeights {
                gate_inp: gi,
                gate: g,
                up: u,
                down: d,
            }),
        }
    }
}
