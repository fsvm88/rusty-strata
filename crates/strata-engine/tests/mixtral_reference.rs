//! Independent f64 reference of the Mixtral graph (spec S17d-R004), written from the formulas of S17d (not from the
//! engine's code). It shares only the GGUF reader and the dequantiser with the engine: its own RMS norm, matrix products
//! with the QKV biases, NORM (adjacent-pair) RoPE without a norm, grouped causal attention with its own K/V history, a
//! softmax router whose selected weights are divided by their sum, SwiGLU experts, and no shared expert. The output head
//! is `output.weight`, or the token table when the file has none (the reference's tied fallback, S17d-R002).
#![allow(missing_docs)]
mod common;

use common::MixtralOpts;
use strata_engine::mixtral::Mixtral;
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

const TOL: f64 = 1e-4;
const PROMPT: [u32; 9] = [5, 17, 3, 90, 41, 41, 8, 63, 2];
/// Bound on the quantised drift, as a fraction of each position's largest logit (see the quantised test).
const QUANT_BOUND: f64 = 0.1;

/// A tensor as f64 values, row-major with the innermost GGUF dim as the row length, and its dims.
fn tensor(set: &GgufSet, name: &str) -> (Vec<f64>, Vec<u64>) {
    let info = set
        .tensor_info(name)
        .unwrap_or_else(|| panic!("tensor {name} missing"));
    let n: usize = info.dims.iter().product::<u64>() as usize;
    let mut out = vec![0f32; n];
    dequantize_row(info.ty, set.tensor_data(name).unwrap(), &mut out).unwrap();
    (out.into_iter().map(f64::from).collect(), info.dims.clone())
}

/// The Q8_0 activation rule of ggml's `vec_dot_type` for Q8_0 weights (S17d-R008; the same rule as
/// `strata_engine::quant::quantize_q8_0`): each 32-block gets `d = amax/127`, `id = 1/d` and quants `round(x * id)`
/// (half away from zero), the value is `f16(d) * q`. The products are then f64. The rounding decisions are made in f32 as
/// the engine makes them; the rule itself is checked against llama.cpp by the Q8_0 oracle fixtures.
fn q8_0_activation(x: &[f64]) -> Vec<f64> {
    x.chunks(32)
        .flat_map(|blk| {
            let amax = blk.iter().fold(0f32, |m, &v| m.max((v as f32).abs()));
            if amax == 0.0 {
                return vec![0f64; blk.len()];
            }
            let d = amax / 127.0;
            let id = 1.0 / d;
            let d16 = f64::from(strata_gguf::f16_to_f32(strata_gguf::f32_to_f16(d)));
            blk.iter()
                .map(|&v| d16 * f64::from(((v as f32) * id).round()))
                .collect::<Vec<f64>>()
        })
        .collect()
}

/// `y[r] = sum_j w[r*cols + j] x[j]` for a row-major `rows x cols` matrix.
fn mv(w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    (0..rows)
        .map(|r| (0..cols).map(|j| w[r * cols + j] * x[j]).sum())
        .collect()
}

/// `x / sqrt(mean(x^2) + eps) * gain`.
fn rms(x: &[f64], gain: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().zip(gain).map(|(v, g)| v * s * g).collect()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn softmax(x: &[f64]) -> Vec<f64> {
    let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// NORM rotation of each `hd`-long head of `x` at position `pos`: the adjacent pair `(2i, 2i + 1)` with angle
/// `pos * base^(-2i/hd)`, computed directly.
fn rope(x: &mut [f64], hd: usize, pos: usize, base: f64) {
    for head in x.chunks_exact_mut(hd) {
        for i in 0..hd / 2 {
            let theta = pos as f64 * base.powf(-2.0 * i as f64 / hd as f64);
            let (c, s) = (theta.cos(), theta.sin());
            let (a, b) = (head[2 * i], head[2 * i + 1]);
            head[2 * i] = a * c - b * s;
            head[2 * i + 1] = a * s + b * c;
        }
    }
}

/// The weights of the reference, in f64.
struct Ref {
    /// The weights are Q8_0, so the Q8_0 activation rule applies to the large products (see `q8_0_activation`).
    q8_act: bool,
    e: usize,
    hd: usize,
    nh: usize,
    nkv: usize,
    nff: usize,
    ne: usize,
    k_used: usize,
    eps: f64,
    base: f64,
    tok: Vec<f64>,
    out_norm: Vec<f64>,
    out: Vec<f64>,
    vocab: usize,
    layers: Vec<RefLayer>,
}

struct RefLayer {
    attn_norm: Vec<f64>,
    wq: Vec<f64>,
    bq: Vec<f64>,
    wk: Vec<f64>,
    bk: Vec<f64>,
    wv: Vec<f64>,
    bv: Vec<f64>,
    wo: Vec<f64>,
    ffn_norm: Vec<f64>,
    router: Vec<f64>,
    gate: Vec<f64>,
    up: Vec<f64>,
    down: Vec<f64>,
}

impl Ref {
    /// Reads every tensor of the file. The hyperparameters are the fixture's (see `common::tiny_mixtral_opts`).
    fn load(set: &GgufSet) -> Self {
        let (tok, td) = tensor(set, "token_embd.weight");
        let (vocab, e) = (td[1] as usize, td[0] as usize);
        // the reference's TENSOR_DUPLICATED: no output.weight means the output head is the token table
        let out = if set.tensor_info("output.weight").is_some() {
            tensor(set, "output.weight").0
        } else {
            tok.clone()
        };
        let layers = (0..3)
            .map(|il| {
                let t = |s: &str| tensor(set, &format!("blk.{il}.{s}")).0;
                // a missing bias is zero (the reference adds it only when the tensor exists)
                let bias = |s: &str, len: usize| {
                    let name = format!("blk.{il}.{s}");
                    if set.tensor_info(&name).is_some() {
                        tensor(set, &name).0
                    } else {
                        vec![0f64; len]
                    }
                };
                RefLayer {
                    attn_norm: t("attn_norm.weight"),
                    wq: t("attn_q.weight"),
                    bq: bias("attn_q.bias", 64),
                    wk: t("attn_k.weight"),
                    bk: bias("attn_k.bias", 32),
                    wv: t("attn_v.weight"),
                    bv: bias("attn_v.bias", 32),
                    wo: t("attn_output.weight"),
                    ffn_norm: t("ffn_norm.weight"),
                    router: t("ffn_gate_inp.weight"),
                    gate: t("ffn_gate_exps.weight"),
                    up: t("ffn_up_exps.weight"),
                    down: t("ffn_down_exps.weight"),
                }
            })
            .collect();
        Self {
            q8_act: set
                .tensor_info("blk.0.attn_q.weight")
                .is_some_and(|i| i.ty == GgmlType::Q8_0),
            e,
            hd: 16,
            nh: 4,
            nkv: 2,
            nff: 32,
            ne: 8,
            k_used: 2,
            eps: 1e-6,
            base: 10_000.0,
            tok,
            out_norm: tensor(set, "output_norm.weight").0,
            out,
            vocab,
            layers,
        }
    }

    /// Logits after every token of `toks`, computed with a growing K/V history.
    fn logits(&self, toks: &[u32]) -> Vec<Vec<f64>> {
        let act = |v: &[f64]| {
            if self.q8_act {
                q8_0_activation(v)
            } else {
                v.to_vec()
            }
        };
        let (e, hd, nh, nkv) = (self.e, self.hd, self.nh, self.nkv);
        let group = nh / nkv;
        let mut kh: Vec<Vec<Vec<f64>>> = vec![Vec::new(); self.layers.len()];
        let mut vh: Vec<Vec<Vec<f64>>> = vec![Vec::new(); self.layers.len()];
        let mut out = Vec::new();
        for (pos, &t) in toks.iter().enumerate() {
            let mut x = self.tok[t as usize * e..(t as usize + 1) * e].to_vec();
            for (il, l) in self.layers.iter().enumerate() {
                // attention: norm, projections with biases, NORM RoPE (no QK-norm)
                let h = rms(&x, &l.attn_norm, self.eps);
                let mut q = mv(&l.wq, nh * hd, e, &act(&h));
                for (a, b) in q.iter_mut().zip(&l.bq) {
                    *a += b;
                }
                let mut k = mv(&l.wk, nkv * hd, e, &act(&h));
                for (a, b) in k.iter_mut().zip(&l.bk) {
                    *a += b;
                }
                let mut v = mv(&l.wv, nkv * hd, e, &act(&h));
                for (a, b) in v.iter_mut().zip(&l.bv) {
                    *a += b;
                }
                rope(&mut q, hd, pos, self.base);
                rope(&mut k, hd, pos, self.base);
                kh[il].push(k);
                vh[il].push(v);
                // grouped causal attention over positions 0..=pos
                let mut att = vec![0f64; nh * hd];
                for qh in 0..nh {
                    let kvh = qh / group;
                    let qv = &q[qh * hd..(qh + 1) * hd];
                    let scores: Vec<f64> = kh[il]
                        .iter()
                        .map(|kp| {
                            let kv = &kp[kvh * hd..(kvh + 1) * hd];
                            qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()
                        })
                        .collect();
                    let p = softmax(&scores);
                    for (s, vp) in vh[il].iter().enumerate() {
                        for d in 0..hd {
                            att[qh * hd + d] += p[s] * vp[kvh * hd + d];
                        }
                    }
                }
                let a = mv(&l.wo, e, nh * hd, &act(&att));
                let y: Vec<f64> = a.iter().zip(&x).map(|(p, q)| p + q).collect();
                // MoE: softmax over all experts, top-k by probability, the selected probabilities divided by their sum
                let g = rms(&y, &l.ffn_norm, self.eps);
                let probs = softmax(&mv(&l.router, self.ne, e, &g));
                let mut order: Vec<usize> = (0..self.ne).collect();
                order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
                let sel = &order[..self.k_used];
                let total: f64 = sel.iter().map(|&ex| probs[ex]).sum();
                let mut m = vec![0f64; e];
                for &ex in sel {
                    let w = probs[ex] / total;
                    let gw = &l.gate[ex * self.nff * e..(ex + 1) * self.nff * e];
                    let uw = &l.up[ex * self.nff * e..(ex + 1) * self.nff * e];
                    let dw = &l.down[ex * e * self.nff..(ex + 1) * e * self.nff];
                    let gv = mv(gw, self.nff, e, &act(&g));
                    let uv = mv(uw, self.nff, e, &act(&g));
                    let s: Vec<f64> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
                    let d = mv(dw, e, self.nff, &act(&s));
                    for (mi, di) in m.iter_mut().zip(&d) {
                        *mi += w * di;
                    }
                }
                x = m.iter().zip(&y).map(|(p, q)| p + q).collect();
            }
            let z = rms(&x, &self.out_norm, self.eps);
            out.push(mv(&self.out, self.vocab, e, &act(&z)));
        }
        out
    }
}

/// Writes `bytes` to a unique temp file, runs `f` on the opened set, and removes the file.
fn with_file<R>(tag: &str, bytes: &[u8], f: impl FnOnce(&GgufSet) -> R) -> R {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "strata-mxref-{tag}-{}-{n}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let set = GgufSet::open(&path).unwrap();
    let r = f(&set);
    drop(set);
    std::fs::remove_file(&path).unwrap();
    r
}

/// Engine logits (fed token by token) against the reference, row by row, within `tol` relative to the reference value.
fn compare(bytes: &[u8], tag: &str, tol: f64) -> f64 {
    with_file(tag, bytes, |set| {
        let r = Ref::load(set);
        let want = r.logits(&PROMPT);
        let m = Mixtral::load(set).unwrap();
        let mut st = m.new_state();
        let mut worst = 0f64;
        for (pos, &t) in PROMPT.iter().enumerate() {
            let got = m.forward(&mut st, t).unwrap();
            assert_eq!(got.len(), want[pos].len());
            for (i, (&g, &w)) in got.iter().zip(&want[pos]).enumerate() {
                let err = (f64::from(g) - w).abs();
                assert!(
                    err <= tol * (1.0 + w.abs()),
                    "{tag}: position {pos}, logit {i}: engine {g}, reference {w}, error {err}"
                );
                worst = worst.max(err / (1.0 + w.abs()));
            }
        }
        worst
    })
}

// covers S17d-R004
#[test]
fn model_matches_the_f64_reference_at_every_position() {
    let worst = compare(&common::tiny_mixtral_bytes(3), "f32", TOL);
    eprintln!("mixtral: worst relative error {worst:e}");
}

// covers S17d-R004
#[test]
fn a_second_seed_matches_the_f64_reference_too() {
    // a different random model, so a fixed-point coincidence of one file cannot carry the check
    let worst = compare(&common::tiny_mixtral_bytes(91), "f32b", TOL);
    eprintln!("mixtral seed 91: worst relative error {worst:e}");
}

// covers S17d-R002
#[test]
fn a_file_without_output_weight_uses_the_token_table_as_the_output_head() {
    // the tied fallback: the reference and the engine both read the token table as the output head
    let bytes = common::tiny_mixtral_opts(
        7,
        &MixtralOpts {
            omit: vec!["output.weight".into()],
            ..MixtralOpts::default()
        },
    );
    let worst = compare(&bytes, "tied", TOL);
    eprintln!("mixtral tied output: worst relative error {worst:e}");
}

// covers S17d-R008
// Measured (spec S17d-U6, closed): without the Q8_0 activation rule this test's drift is 27% of the largest
// logit on this seed; with it, 5.6e-8. The engine's logits are the oracle-checked ones (tests/mixtral_oracle.rs).
#[test]
fn quantised_model_stays_close_to_the_reference_and_keeps_the_greedy_token() {
    // The reference applies ggml's Q8_0 activation rule to the large products (`q8_0_activation`), as the engine's integer
    // kernels do; without it the f64 product of the dequantised weights differs by 27% of the largest logit (measured).
    // The bound is a guard against gross errors, not a precision claim: 10% of the largest logit. The greedy token may
    // change only where the reference's top-two margin is inside twice that bound (the flip count is printed).
    let bytes = common::tiny_mixtral_opts(
        55,
        &MixtralOpts {
            quantised: true,
            ..MixtralOpts::default()
        },
    );
    with_file("quant", &bytes, |set| {
        let r = Ref::load(set);
        let want = r.logits(&PROMPT);
        let m = Mixtral::load(set).unwrap();
        let mut st = m.new_state();
        let mut worst = 0f64;
        let mut flips = 0usize;
        let top2 = |v: &[f64]| {
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
            (idx[0], v[idx[0]] - v[idx[1]])
        };
        for (pos, &t) in PROMPT.iter().enumerate() {
            let got = m.forward(&mut st, t).unwrap();
            let scale = want[pos].iter().fold(1f64, |a, v| a.max(v.abs()));
            for (&g, &w) in got.iter().zip(&want[pos]) {
                worst = worst.max((f64::from(g) - w).abs() / scale);
            }
            let got64: Vec<f64> = got.iter().map(|&g| f64::from(g)).collect();
            let (got_top, _) = top2(&got64);
            let (want_top, margin) = top2(&want[pos]);
            if got_top != want_top {
                flips += 1;
                assert!(
                    margin <= 2.0 * QUANT_BOUND * scale,
                    "position {pos}: greedy token flipped with reference margin {margin} (scale {scale})"
                );
            }
        }
        eprintln!(
            "mixtral quantised: greedy flips {flips} of {}",
            PROMPT.len()
        );
        eprintln!("mixtral quantised: worst error / largest logit {worst:e}");
        assert!(
            worst < QUANT_BOUND,
            "worst error {worst} of the largest logit"
        );
    });
}
