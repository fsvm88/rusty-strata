//! Reference for the dense layer test and benchmark: the CPU layer of spec S19-R009, built only from public
//! `strata_engine` ops, and random Q8_0 weights for it. Shared by `dense_layer.rs` and `bench.rs`.
#![allow(dead_code, missing_docs)]

use strata_engine::attention::{AttnShape, KvCache, KvFormat, attend_ungated};
use strata_engine::linear::Matrix;
use strata_engine::ops::{rms_norm_weighted, silu};
use strata_engine::rope::rope_text;
use strata_gpu::{LayerShape, LayerWeights};

use super::{Rng, kquant_rows};
use strata_gpu::{LayerKinds, WeightKind};

/// Owned random weights of one layer (raw bytes of each kind and f32 gains).
pub struct Weights {
    pub kinds: LayerKinds,
    pub attn_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub q: Vec<u8>,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
    pub o: Vec<u8>,
    pub gate: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
}

impl Weights {
    /// Every matrix Q8_0.
    pub fn random(rng: &mut Rng, s: &LayerShape) -> Self {
        Self::random_kinds(rng, s, LayerKinds::all(WeightKind::Q8_0))
    }

    /// Random weights of the given kinds (scales keep every projection O(1) for unit-range inputs).
    pub fn random_kinds(rng: &mut Rng, s: &LayerShape, kinds: LayerKinds) -> Self {
        let (e, hd, nh, nkv, f) = (s.n_embd, s.head_dim, s.n_head, s.n_kv_head, s.ffn);
        let (qd, kd) = (nh * hd, nkv * hd);
        // scale ~ 1/(64 sqrt(cols)) keeps every projection O(1) for unit-range inputs
        let sc = |cols: usize| 1.0 / (64.0 * (cols as f32).sqrt());
        let gain = |rng: &mut Rng, n: usize| -> Vec<f32> {
            (0..n).map(|_| 1.0 + 0.5 * rng.unit()).collect()
        };
        let a = kinds.attn;
        Self {
            kinds,
            attn_norm: gain(rng, e),
            q_norm: gain(rng, hd),
            k_norm: gain(rng, hd),
            ffn_norm: gain(rng, e),
            q: kquant_rows(rng, a.q, qd, e, sc(e)),
            k: kquant_rows(rng, a.k, kd, e, sc(e)),
            v: kquant_rows(rng, a.v, kd, e, sc(e)),
            o: kquant_rows(rng, a.o, e, qd, sc(qd)),
            gate: kquant_rows(rng, kinds.gate, f, e, sc(e)),
            up: kquant_rows(rng, kinds.up, f, e, sc(e)),
            down: kquant_rows(rng, kinds.down, e, f, sc(f)),
        }
    }

    pub fn view(&self) -> LayerWeights<'_> {
        LayerWeights {
            kinds: self.kinds,
            bias: Default::default(),
            attn_norm: &self.attn_norm,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            ffn_norm: &self.ffn_norm,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            o: &self.o,
            gate: &self.gate,
            up: &self.up,
            down: &self.down,
        }
    }
}

/// The CPU layer: the same arithmetic as `qwen3moe` attention plus a dense SwiGLU FFN, from public ops only.
pub struct CpuLayer<'a> {
    pub s: LayerShape,
    pub w: LayerWeights<'a>,
    pub q: Matrix<'a>,
    pub k: Matrix<'a>,
    pub v: Matrix<'a>,
    pub o: Matrix<'a>,
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
    pub cache: KvCache,
    /// The inputs this chain fed to its quantised matvecs on the last `forward` (the same activations the device
    /// quantises), for the flip-aware end-to-end check.
    pub stages: Stages,
}

/// The activations the CPU chain quantises on its last token: attention input, attention output, FFN input and the
/// SwiGLU activation.
#[derive(Clone, Debug, Default)]
pub struct Stages {
    pub h: Vec<f32>,
    pub att: Vec<f32>,
    pub h2: Vec<f32>,
    pub act: Vec<f32>,
}

pub fn head_norm(x: &[f32], gain: &[f32], hd: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (src, dst) in x.chunks(hd).zip(out.chunks_mut(hd)) {
        rms_norm_weighted(src, gain, eps, dst);
    }
    out
}

impl<'a> CpuLayer<'a> {
    pub fn new(s: LayerShape, w: LayerWeights<'a>) -> Self {
        let m = |d: &'a [u8], rows: usize, cols: usize, kind: WeightKind| {
            Matrix::new(d, kind.ggml(), rows, cols).expect("layout")
        };
        let (e, hd, nh, nkv, f) = (s.n_embd, s.head_dim, s.n_head, s.n_kv_head, s.ffn);
        Self {
            s,
            w,
            q: m(w.q, nh * hd, e, w.kinds.attn.q),
            k: m(w.k, nkv * hd, e, w.kinds.attn.k),
            v: m(w.v, nkv * hd, e, w.kinds.attn.v),
            o: m(w.o, e, nh * hd, w.kinds.attn.o),
            gate: m(w.gate, f, e, w.kinds.gate),
            up: m(w.up, f, e, w.kinds.up),
            down: m(w.down, e, f, w.kinds.down),
            cache: KvCache::new(KvFormat::F32),
            stages: Stages::default(),
        }
    }

    /// Returns (layer output, attention branch, FFN branch) for one token at position `pos`.
    pub fn forward(&mut self, x: &[f32], pos: u32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let s = self.s;
        let (e, hd, nh, nkv, f) = (s.n_embd, s.head_dim, s.n_head, s.n_kv_head, s.ffn);
        let mut h = vec![0f32; e];
        rms_norm_weighted(x, self.w.attn_norm, s.eps, &mut h);
        let (mut q, mut k, mut v) = (
            vec![0f32; nh * hd],
            vec![0f32; nkv * hd],
            vec![0f32; nkv * hd],
        );
        self.q.matvec(&h, &mut q);
        self.k.matvec(&h, &mut k);
        self.v.matvec(&h, &mut v);
        let mut qn = head_norm(&q, self.w.q_norm, hd, s.eps);
        let mut kn = head_norm(&k, self.w.k_norm, hd, s.eps);
        rope_text(&mut qn, hd, hd, pos, s.rope_base);
        rope_text(&mut kn, hd, hd, pos, s.rope_base);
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
        let (h_in, att_in) = (h.clone(), att.clone());
        let mut h2 = vec![0f32; e];
        rms_norm_weighted(&mixed, self.w.ffn_norm, s.eps, &mut h2);
        let (mut g, mut u) = (vec![0f32; f], vec![0f32; f]);
        self.gate.matvec(&h2, &mut g);
        self.up.matvec(&h2, &mut u);
        let act: Vec<f32> = g.iter().zip(&u).map(|(&gv, &uv)| silu(gv) * uv).collect();
        let mut d = vec![0f32; e];
        self.down.matvec(&act, &mut d);
        let out: Vec<f32> = mixed.iter().zip(&d).map(|(a, b)| a + b).collect();
        self.stages = Stages {
            h: h_in,
            att: att_in,
            h2: h2.clone(),
            act: act.clone(),
        };
        (out, o, d)
    }
}
