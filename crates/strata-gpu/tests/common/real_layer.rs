//! Reference replay of one qwen3moe layer for the real-file check (S19-R083 (a)). The float chain is the CPU engine's
//! (`Qwen3Moe::layer_probe`), written out stage by stage so that a stage can be fed the device's own values, and so that
//! the device's Q8_K quants of the quantised points can be injected in place of the CPU's own quantisation. Test only;
//! the CPU engine stays the reference for everything that is not injected.
#![allow(dead_code, missing_docs)]

use strata_engine::linear::Matrix;
use strata_engine::ops::rms_norm_weighted;
use strata_engine::rope::rope_text;
use strata_gguf::vecdot::{has_kernel, vec_dot};
use strata_gguf::{GgmlType, GgufSet, Value};
use strata_gpu::{ActKind, ActQuantTrace, StackLayerTrace};
use strata_reference::quant::quantize_q8_k;

use super::layer_ref::head_norm;
use super::rel_err;

/// The hyperparameters of the layer chain, read from the file's keys.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub e: usize,
    pub hd: usize,
    pub nh: usize,
    pub nkv: usize,
    pub ff: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub eps: f32,
    pub freq: f32,
}

fn key_u32(set: &GgufSet, key: &str) -> usize {
    match set.get(key) {
        Some(Value::U32(v)) => *v as usize,
        other => panic!("{key}: {other:?}"),
    }
}

fn key_f32(set: &GgufSet, key: &str) -> f32 {
    match set.get(key) {
        Some(Value::F32(v)) => *v,
        other => panic!("{key}: {other:?}"),
    }
}

impl Dims {
    pub fn from_set(set: &GgufSet) -> Self {
        Self {
            e: key_u32(set, "qwen3moe.embedding_length"),
            hd: key_u32(set, "qwen3moe.attention.key_length"),
            nh: key_u32(set, "qwen3moe.attention.head_count"),
            nkv: key_u32(set, "qwen3moe.attention.head_count_kv"),
            ff: key_u32(set, "qwen3moe.expert_feed_forward_length"),
            n_expert: key_u32(set, "qwen3moe.expert_count"),
            n_used: key_u32(set, "qwen3moe.expert_used_count"),
            eps: key_f32(set, "qwen3moe.attention.layer_norm_rms_epsilon"),
            freq: key_f32(set, "qwen3moe.rope.freq_base"),
        }
    }
}

/// The Q8_K quantisation of `x` as the CPU's integer kernels take it: `d` per 256-block, `qs` per element.
pub fn cpu_quant(x: &[f32]) -> (Vec<f32>, Vec<i8>) {
    let b = quantize_q8_k(x);
    (
        b.iter().map(|b| b.d).collect(),
        b.iter().flat_map(|b| b.qs).collect(),
    )
}

/// A weight matrix: `rows` outputs of `cols` inputs, of type `ty`; `data` holds exactly that matrix.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    data: &'a [u8],
    ty: GgmlType,
    rows: usize,
    cols: usize,
}

impl<'a> Mat<'a> {
    fn new(data: &'a [u8], ty: GgmlType, rows: usize, cols: usize) -> Self {
        assert_eq!(
            data.len(),
            rows * (cols / ty.block_elems()) * ty.block_bytes(),
            "{} layout {rows}x{cols}",
            ty.name()
        );
        Self {
            data,
            ty,
            rows,
            cols,
        }
    }

    fn row_bytes(&self) -> usize {
        self.cols / self.ty.block_elems() * self.ty.block_bytes()
    }

    /// The integer-kernel product on a Q8_K activation (`d` per 256-block, `qs` per element).
    fn dot_q8k(&self, d: &[f32], qs: &[i8]) -> Vec<f32> {
        let rb = self.row_bytes();
        (0..self.rows)
            .map(|r| {
                vec_dot(self.ty, &self.data[r * rb..(r + 1) * rb], d, qs)
                    .expect("an integer kernel for this weight type")
            })
            .collect()
    }

    /// The product with the activation quantised here, as the CPU engine does it (F32 rows: plain dot).
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        if has_kernel(self.ty) {
            let (d, qs) = cpu_quant(x);
            self.dot_q8k(&d, &qs)
        } else {
            self.matvec_cpu(x)
        }
    }

    /// The product with the device's quant `q` when given (injected), else as [`Self::apply`].
    fn apply_q(&self, q: Option<(&[f32], &[i8])>, x: &[f32]) -> Vec<f32> {
        match q {
            Some((d, qs)) => self.dot_q8k(d, qs),
            None => self.apply(x),
        }
    }

    /// `Matrix::matvec`, the engine's own product, for any type.
    fn matvec_cpu(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.rows];
        Matrix::new(self.data, self.ty, self.rows, self.cols)
            .expect("layout")
            .matvec(x, &mut out);
        out
    }
}

/// The weights of one qwen3moe layer (norm gains as f32; the router F32; experts per index).
pub struct RefLayer<'a> {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    wq: Mat<'a>,
    wk: Mat<'a>,
    wv: Mat<'a>,
    wo: Mat<'a>,
    router: Mat<'a>,
    gate: Vec<Mat<'a>>,
    up: Vec<Mat<'a>>,
    down: Vec<Mat<'a>>,
}

fn f32_of(set: &GgufSet, name: &str) -> Vec<f32> {
    let info = set.tensor_info(name).expect("tensor");
    assert_eq!(info.ty, GgmlType::F32, "{name} is F32");
    set.tensor_data(name)
        .expect("tensor data")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn dense<'a>(set: &'a GgufSet, name: &str) -> Mat<'a> {
    let info = set.tensor_info(name).expect("tensor");
    let (cols, rows) = (info.dims[0] as usize, info.dims[1] as usize);
    Mat::new(
        set.tensor_data(name).expect("tensor data"),
        info.ty,
        rows,
        cols,
    )
}

fn stacked<'a>(set: &'a GgufSet, name: &str) -> Vec<Mat<'a>> {
    let info = set.tensor_info(name).expect("tensor");
    let (cols, rows, n) = (
        info.dims[0] as usize,
        info.dims[1] as usize,
        info.dims[2] as usize,
    );
    let data = set.tensor_data(name).expect("tensor data");
    let stride = data.len() / n;
    (0..n)
        .map(|e| Mat::new(&data[e * stride..(e + 1) * stride], info.ty, rows, cols))
        .collect()
}

/// The router's type (for the report): the GGUF type of `blk.0.ffn_gate_inp.weight`.
pub fn router_type(set: &GgufSet) -> GgmlType {
    set.tensor_info("blk.0.ffn_gate_inp.weight")
        .expect("router")
        .ty
}

/// The layers `0..n` of a qwen3moe file.
pub fn load_layers(set: &GgufSet, n: usize) -> Vec<RefLayer<'_>> {
    (0..n)
        .map(|l| {
            let t = |s: &str| format!("blk.{l}.{s}");
            RefLayer {
                attn_norm: f32_of(set, &t("attn_norm.weight")),
                q_norm: f32_of(set, &t("attn_q_norm.weight")),
                k_norm: f32_of(set, &t("attn_k_norm.weight")),
                ffn_norm: f32_of(set, &t("ffn_norm.weight")),
                wq: dense(set, &t("attn_q.weight")),
                wk: dense(set, &t("attn_k.weight")),
                wv: dense(set, &t("attn_v.weight")),
                wo: dense(set, &t("attn_output.weight")),
                router: dense(set, &t("ffn_gate_inp.weight")),
                gate: stacked(set, &t("ffn_gate_exps.weight")),
                up: stacked(set, &t("ffn_up_exps.weight")),
                down: stacked(set, &t("ffn_down_exps.weight")),
            }
        })
        .collect()
}

/// The keys of one layer's history: the post-norm, post-rope keys and the values of the earlier positions, `[nkv * hd]`
/// per position.
#[derive(Clone, Default)]
pub struct RefCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

/// Every stage of one replayed token.
#[derive(Default)]
pub struct Stages {
    pub h1: Vec<f32>,
    pub q_raw: Vec<f32>,
    pub q_rot: Vec<f32>,
    pub att: Vec<f32>,
    pub att_o: Vec<f32>,
    pub x1: Vec<f32>,
    pub h2: Vec<f32>,
    pub logits: Vec<f32>,
    pub probs: Vec<f32>,
    pub ids: Vec<usize>,
    pub wts: Vec<f32>,
    /// The SwiGLU activation per slot `[n_used * ff]`.
    pub act: Vec<f32>,
    /// The expert output per slot before the weighted sum `[n_used * e]`.
    pub ffn_o: Vec<f32>,
    pub x_out: Vec<f32>,
}

/// Quants of a device activation point: (`d` per block, `qs` per element), or `None` when not quantised.
pub fn dev_quant(q: &Option<ActQuantTrace>) -> Option<(&[f32], &[i8])> {
    q.as_ref().map(|q| {
        assert!(
            q.kind == ActKind::Q8K,
            "the replay injects Q8_K quants only"
        );
        (&q.d[..], &q.q[..])
    })
}

/// The device's quants of the four points the replay injects: attention input, attention output, FFN input (routed
/// gate and up), routed SwiGLU activation.
pub fn inj_of(dl: &StackLayerTrace) -> [Option<(&[f32], &[i8])>; 4] {
    [
        dev_quant(&dl.quants[0]),
        dev_quant(&dl.quants[1]),
        dev_quant(&dl.quants[2]),
        dev_quant(&dl.quants[3]),
    ]
}

/// Flips of one Q8_K point: quants that differ from `quantize_q8_k` of the device's float input `x`, and blocks whose
/// scale differs by more than 1e-6 relative. `None` when the sizes do not match.
pub fn point_flips(x: &[f32], q: &ActQuantTrace) -> Option<(usize, usize)> {
    if q.kind != ActKind::Q8K {
        return None;
    }
    let cq = quantize_q8_k(x);
    if q.q.len() != cq.len() * 256 || q.d.len() != cq.len() {
        return None;
    }
    let mut flips = 0usize;
    let mut scales = 0usize;
    for (blk, b) in cq.iter().enumerate() {
        for (i, &c) in b.qs.iter().enumerate() {
            flips += usize::from(i32::from(q.q[blk * 256 + i]) != i32::from(c));
        }
        if (f64::from(q.d[blk]) - f64::from(b.d)).abs() > 1e-6 * f64::from(b.d).abs() {
            scales += 1;
        }
    }
    Some((flips, scales))
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    rms_norm_weighted(x, w, eps, &mut o);
    o
}

/// The per-head norm and NEOX rope of a projected query or key (the CPU engine's `norm_rope_heads`).
fn norm_rope(raw: &[f32], gain: &[f32], hd: usize, eps: f32, pos: u32, freq: f32) -> Vec<f32> {
    let mut x = head_norm(raw, gain, hd, eps);
    rope_text(&mut x, hd, hd, pos, freq);
    x
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut e: Vec<f32> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter_mut().for_each(|v| *v /= s);
    e
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The `n` largest probabilities, ties to the lower index.
fn top_n(p: &[f32], n: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| {
        p[b].partial_cmp(&p[a])
            .expect("finite probabilities")
            .then(a.cmp(&b))
    });
    idx.truncate(n);
    idx
}

/// The selected probabilities, normalised over the selection (the engine's normalisation).
fn weights_of(p: &[f32], ids: &[usize]) -> Vec<f32> {
    let s: f32 = ids.iter().map(|&i| p[i]).sum();
    ids.iter().map(|&i| p[i] / s).collect()
}

/// Causal attention of one query over the history `hist` and the current key and value (GQA: query head `h` reads KV
/// head `h / (nh / nkv)`, scale `1 / sqrt(hd)`).
fn attend(d: &Dims, q: &[f32], hist: &RefCache, cur_k: &[f32], cur_v: &[f32]) -> Vec<f32> {
    let hd = d.hd;
    let rep = d.nh / d.nkv;
    let scale = 1.0 / (hd as f32).sqrt();
    let n = hist.k.len() + 1;
    let mut out = vec![0f32; d.nh * hd];
    for h in 0..d.nh {
        let kvh = h / rep;
        let qh = &q[h * hd..(h + 1) * hd];
        let scores: Vec<f32> = (0..n)
            .map(|t| {
                let kt: &[f32] = if t + 1 == n { cur_k } else { &hist.k[t] };
                let ks = &kt[kvh * hd..(kvh + 1) * hd];
                qh.iter().zip(ks).map(|(a, b)| a * b).sum::<f32>() * scale
            })
            .collect();
        let p = softmax(&scores);
        let o = &mut out[h * hd..(h + 1) * hd];
        for (t, &pt) in p.iter().enumerate() {
            let vt: &[f32] = if t + 1 == n { cur_v } else { &hist.v[t] };
            for (oi, vi) in o.iter_mut().zip(&vt[kvh * hd..(kvh + 1) * hd]) {
                *oi += pt * vi;
            }
        }
    }
    out
}

impl RefLayer<'_> {
    /// One token at position `cache.k.len()` through the layer. `inj[i]` is the device's Q8_K quant of point `i`
    /// (0 attention input, 1 attention output, 2 FFN input for the routed gate and up, 3 routed SwiGLU activation), or
    /// the CPU's own quantisation when `None`. `route` fixes the experts (the device's routes), else the top-n
    /// probabilities. The token's key and value are appended to `cache`.
    pub fn replay(
        &self,
        d: &Dims,
        x_in: &[f32],
        cache: &mut RefCache,
        inj: [Option<(&[f32], &[i8])>; 4],
        route: Option<&[usize]>,
    ) -> Stages {
        let pos = cache.k.len() as u32;
        let h1 = rms(x_in, &self.attn_norm, d.eps);
        let q_raw = self.wq.apply_q(inj[0], &h1);
        let k_raw = self.wk.apply_q(inj[0], &h1);
        let v = self.wv.apply_q(inj[0], &h1);
        let q_rot = norm_rope(&q_raw, &self.q_norm, d.hd, d.eps, pos, d.freq);
        let k_rot = norm_rope(&k_raw, &self.k_norm, d.hd, d.eps, pos, d.freq);
        let att = attend(d, &q_rot, cache, &k_rot, &v);
        let att_o = self.wo.apply_q(inj[1], &att);
        let x1: Vec<f32> = att_o.iter().zip(x_in).map(|(a, b)| a + b).collect();
        let h2 = rms(&x1, &self.ffn_norm, d.eps);
        let logits = self.router.matvec_cpu(&h2);
        let probs = softmax(&logits);
        let ids: Vec<usize> = match route {
            Some(r) => r.to_vec(),
            None => top_n(&probs, d.n_used),
        };
        let wts = weights_of(&probs, &ids);
        let h2_own = cpu_quant(&h2);
        let h2q = inj[2].unwrap_or((&h2_own.0[..], &h2_own.1[..]));
        let nb = d.ff / 256;
        let mut act = Vec::with_capacity(d.n_used * d.ff);
        let mut ffn_o = Vec::with_capacity(d.n_used * d.e);
        for (s, &e) in ids.iter().enumerate() {
            let g = self.gate[e].dot_q8k(h2q.0, h2q.1);
            let u = self.up[e].dot_q8k(h2q.0, h2q.1);
            let a: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            let fo = match inj[3] {
                Some((dq, qs)) => {
                    self.down[e].dot_q8k(&dq[s * nb..(s + 1) * nb], &qs[s * d.ff..(s + 1) * d.ff])
                }
                None => self.down[e].apply(&a),
            };
            act.extend_from_slice(&a);
            ffn_o.extend_from_slice(&fo);
        }
        let mut out = vec![0f32; d.e];
        for (s, w) in wts.iter().enumerate() {
            for (o, f) in out.iter_mut().zip(&ffn_o[s * d.e..(s + 1) * d.e]) {
                *o += w * f;
            }
        }
        let x_out: Vec<f32> = x1.iter().zip(&out).map(|(a, b)| a + b).collect();
        cache.k.push(k_rot);
        cache.v.push(v);
        Stages {
            h1,
            q_raw,
            q_rot,
            att,
            att_o,
            x1,
            h2,
            logits,
            probs,
            ids,
            wts,
            act,
            ffn_o,
            x_out,
        }
    }

    /// The attention input of the layer (the RMS norm of its input), as the CPU engine computes it.
    pub fn attn_input(&self, d: &Dims, x_in: &[f32]) -> Vec<f32> {
        rms(x_in, &self.attn_norm, d.eps)
    }

    /// The CPU engine's activation per slot for the experts `ids`, from the engine's FFN input `h2`: the gate and up
    /// products with the CPU's own quantisation, then SwiGLU (the engine's `routed_expert`).
    pub fn act_of(&self, h2: &[f32], ids: &[usize]) -> Vec<f32> {
        let mut act = Vec::new();
        for &e in ids {
            let g = self.gate[e].apply(h2);
            let u = self.up[e].apply(h2);
            act.extend(g.iter().zip(&u).map(|(g, u)| silu(*g) * u));
        }
        act
    }

    /// Stage by stage on identical inputs: each stage is computed from the device's own float value of its input (the
    /// CPU quantising that input itself), with `cache` as the history (it must hold the earlier positions only), and is
    /// compared with the device's value of that stage. Returns (stage, rel err, note), in dataflow order.
    pub fn stages(
        &self,
        d: &Dims,
        dl: &StackLayerTrace,
        x_in: &[f32],
        cache: &RefCache,
    ) -> Vec<(&'static str, f64, String)> {
        let pos = cache.k.len() as u32;
        let mut rows: Vec<(&'static str, f64, String)> = Vec::new();
        let dev_ids: Vec<usize> = dl.ids.iter().map(|&e| e as usize).collect();
        let mut push = |name: &'static str, got: &[f32], want: &[f32], note: String| {
            rows.push((name, rel_err(got, want), note));
        };
        let h1 = rms(x_in, &self.attn_norm, d.eps);
        push("h1 (norm of the layer input)", &h1, &dl.h1, String::new());
        let q_raw = self.wq.apply(&dl.h1);
        push(
            "q_raw (attn_q on device h1)",
            &q_raw,
            &dl.q_raw,
            String::new(),
        );
        let q_rot = norm_rope(&dl.q_raw, &self.q_norm, d.hd, d.eps, pos, d.freq);
        push(
            "q_rot (norm + rope of device q_raw)",
            &q_rot,
            &dl.q_rot,
            String::new(),
        );
        let cur_k = norm_rope(
            &self.wk.apply(&dl.h1),
            &self.k_norm,
            d.hd,
            d.eps,
            pos,
            d.freq,
        );
        let cur_v = self.wv.apply(&dl.h1);
        let att = attend(d, &dl.q_rot, cache, &cur_k, &cur_v);
        push(
            "att (attention over own history)",
            &att,
            &dl.att,
            format!("history {} positions", cache.k.len()),
        );
        let att_o = self.wo.apply(&dl.att);
        push(
            "att_o (attn_output on device att)",
            &att_o,
            &dl.att_o,
            String::new(),
        );
        let x1: Vec<f32> = dl.att_o.iter().zip(x_in).map(|(a, b)| a + b).collect();
        push(
            "x1 (layer input + device att_o)",
            &x1,
            &dl.x1,
            String::new(),
        );
        let h2 = rms(&dl.x1, &self.ffn_norm, d.eps);
        push("h2 (norm of device x1)", &h2, &dl.h2, String::new());
        let logits = self.router.matvec_cpu(&dl.h2);
        push(
            "router logits (device h2)",
            &logits,
            &dl.logits,
            String::new(),
        );
        let probs = softmax(&dl.logits);
        push(
            "router probs (softmax of device logits)",
            &probs,
            &dl.probs,
            String::new(),
        );
        let cpu_top = top_n(&dl.probs, d.n_used);
        let same = {
            let (mut a, mut b) = (cpu_top.clone(), dev_ids.clone());
            a.sort_unstable();
            b.sort_unstable();
            a == b
        };
        let wts = weights_of(&dl.probs, &dev_ids);
        push(
            "wts (top-n normalised, device ids)",
            &wts,
            &dl.wts,
            format!("routes equal top-n of device probs: {same}"),
        );
        let mut act = Vec::with_capacity(d.n_used * d.ff);
        let mut ffn_o = Vec::with_capacity(d.n_used * d.e);
        for (s, &e) in dev_ids.iter().enumerate() {
            let g = self.gate[e].apply(&dl.h2);
            let u = self.up[e].apply(&dl.h2);
            act.extend(g.iter().zip(&u).map(|(g, u)| silu(*g) * u));
            let a_dev = &dl.act[s * d.ff..(s + 1) * d.ff];
            ffn_o.extend(self.down[e].apply(a_dev));
        }
        push(
            "act (gate, up, SwiGLU on device h2, per slot)",
            &act,
            &dl.act,
            String::new(),
        );
        push(
            "ffn_o (down on device act, per slot)",
            &ffn_o,
            &dl.ffn_o,
            String::new(),
        );
        let mut sum = vec![0f32; d.e];
        for (s, w) in dl.wts.iter().enumerate() {
            for (o, f) in sum.iter_mut().zip(&dl.ffn_o[s * d.e..(s + 1) * d.e]) {
                *o += w * f;
            }
        }
        let x_out: Vec<f32> = dl.x1.iter().zip(&sum).map(|(a, b)| a + b).collect();
        push(
            "x_out (device x1 + weighted device ffn_o)",
            &x_out,
            &dl.x_out,
            String::new(),
        );
        let mut own = cache.clone();
        let cpu_chain = self.replay(d, x_in, &mut own, [None; 4], Some(&dev_ids));
        push(
            "x_out (CPU replay of the layer input, own quants)",
            &cpu_chain.x_out,
            &dl.x_out,
            String::new(),
        );
        let mut inj = cache.clone();
        let inj_chain = self.replay(d, x_in, &mut inj, inj_of(dl), Some(&dev_ids));
        push(
            "x_out (CPU replay, device quants injected)",
            &inj_chain.x_out,
            &dl.x_out,
            String::new(),
        );
        rows
    }
}
