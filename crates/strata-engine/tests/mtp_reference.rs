//! Independent f64 reference of one MTP draft cell (spec S06-R018), written from the formulas of S06-R011..R014 and
//! S04-R010/R011/R040. It shares no code with the engine except the weight dequantiser (`strata_gguf::dequantize_row`):
//! its own RMS, matrix product, RoPE, GQA attention with its own K/V history, router, SwiGLU and hyper-connections.
#![allow(missing_docs)]

use strata_testkit as common;

use common::{MtpFixture, tiny_mtp_file, tiny_qwen4_file};
use strata_engine::model4::Qwen4Exp;
use strata_engine::mtp::MtpDrafter;
use strata_gguf::{GgufSet, dequantize_row};

const TOL: f64 = 1e-4;

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// Reads a tensor with its dims as (dequantised f32 values widened to f64, dims innermost first).
fn tensor(set: &GgufSet, name: &str) -> (Vec<f64>, Vec<u64>) {
    let info = set
        .tensor_info(name)
        .unwrap_or_else(|| panic!("tensor {name} missing"));
    let n: usize = info.dims.iter().product::<u64>() as usize;
    let mut out = vec![0f32; n];
    dequantize_row(info.ty, set.tensor_data(name).unwrap(), &mut out).unwrap();
    (out.into_iter().map(f64::from).collect(), info.dims.clone())
}

/// `y[r] = sum_j w[r][j] x[j]` for a row-major `rows x cols` matrix.
fn mv(w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    (0..rows)
        .map(|r| (0..cols).map(|j| w[r * cols + j] * x[j]).sum())
        .collect()
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f64) -> f64 {
    x * sig(x)
}

/// Gamma-weighted RMS of `x` with the effective gamma `1 + stored` (S06-R011).
fn rms_gain(x: &[f64], gain: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(gain).map(|(v, g)| v * inv * g).collect()
}

/// Rotates the pairs `(i, i + n_rot/2)` of every `hd`-wide head (NEOX pairing, S04-R021).
fn rope(x: &mut [f64], hd: usize, n_rot: usize, pos: usize, base: f64) {
    let half = n_rot / 2;
    for head in x.chunks_exact_mut(hd) {
        for i in 0..half {
            let theta = pos as f64 * base.powf(-2.0 * i as f64 / n_rot as f64);
            let (c, s) = (theta.cos(), theta.sin());
            let (x0, x1) = (head[i], head[i + half]);
            head[i] = x0 * c - x1 * s;
            head[i + half] = x0 * s + x1 * c;
        }
    }
}

/// One hyper-connection block with the effective norm gain already applied (`1 + stored`).
struct Hyper {
    gain: Vec<f64>,
    down: Vec<f64>,
    up: Vec<f64>,
    inject: Option<Vec<f64>>,
}

struct Reference {
    e: usize,
    hc: usize,
    rank: usize,
    nh: usize,
    hd: usize,
    nkv: usize,
    ne: usize,
    k_used: usize,
    ff: usize,
    ffs: usize,
    v: usize,
    eps: f64,
    base: f64,
    n_rot: usize,
    emb: Vec<f64>,
    out: Vec<f64>,
    fc_e: Vec<f64>,
    fc_h: Vec<f64>,
    g_e: Vec<f64>,
    g_h: Vec<f64>,
    hc_final: Hyper,
    hc_attn: Hyper,
    hc_mlp: Hyper,
    wq: Vec<f64>,
    wk: Vec<f64>,
    wv: Vec<f64>,
    wo: Vec<f64>,
    g_q: Vec<f64>,
    g_k: Vec<f64>,
    router: Vec<f64>,
    gate_up: Vec<f64>,
    down: Vec<f64>,
    sh_g: Vec<f64>,
    sh_u: Vec<f64>,
    sh_d: Vec<f64>,
    sh_gate_inp: Vec<f64>,
}

/// The K and V of every cell so far: `[cell][kv head][head dim]`.
#[derive(Default)]
struct History {
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
}

impl Reference {
    fn load(main: &GgufSet, mtp: &GgufSet) -> Self {
        let gain = |set: &GgufSet, name: &str| -> Vec<f64> {
            tensor(set, name).0.iter().map(|v| 1.0 + v).collect()
        };
        let hyper = |prefix: &str, inject: bool| -> Hyper {
            Hyper {
                gain: gain(mtp, &format!("{prefix}.hc_norm.weight")),
                down: tensor(mtp, &format!("{prefix}.input_mix_weight_down.weight")).0,
                up: tensor(mtp, &format!("{prefix}.input_mix_weight_up.weight")).0,
                inject: inject
                    .then(|| tensor(mtp, &format!("{prefix}.block_inject_weight.weight")).0),
            }
        };
        let l = "mtp.layers.0";
        let e = 64;
        let hc = 2;
        let (router, rd) = tensor(mtp, &format!("{l}.mlp.gate.weight"));
        let ne = rd[1] as usize;
        let (gate_up, gud) = tensor(mtp, &format!("{l}.mlp.experts.gate_up_proj"));
        let (down, _) = tensor(mtp, &format!("{l}.mlp.experts.down_proj"));
        let ff = gud[1] as usize / 2;
        let (emb, ed) = tensor(main, "token_embd.weight");
        let (out, _) = tensor(main, "output.weight");
        let (sh_gate_inp, _) = tensor(mtp, &format!("{l}.mlp.shared_expert_gate.weight"));
        Self {
            e,
            hc,
            rank: 8,
            nh: 4,
            hd: 16,
            nkv: 2,
            ne,
            k_used: 2,
            ff,
            ffs: tensor(mtp, &format!("{l}.mlp.shared_expert.gate_proj.weight")).1[1] as usize,
            v: ed[1] as usize,
            eps: 1e-6,
            base: 10000.0,
            n_rot: 8,
            emb,
            out,
            fc_e: tensor(mtp, "mtp.fc_embedding.weight").0,
            fc_h: tensor(mtp, "mtp.fc_hidden.weight").0,
            g_e: gain(mtp, "mtp.pre_fc_norm_embedding.weight"),
            g_h: gain(mtp, "mtp.pre_fc_norm_hidden.weight"),
            hc_final: hyper("mtp.hyper_connection_mixer", false),
            hc_attn: hyper(&format!("{l}.attn_hyper_connection"), true),
            hc_mlp: hyper(&format!("{l}.mlp_hyper_connection"), true),
            wq: tensor(mtp, &format!("{l}.self_attn.q_proj.weight")).0,
            wk: tensor(mtp, &format!("{l}.self_attn.k_proj.weight")).0,
            wv: tensor(mtp, &format!("{l}.self_attn.v_proj.weight")).0,
            wo: tensor(mtp, &format!("{l}.self_attn.o_proj.weight")).0,
            g_q: gain(mtp, &format!("{l}.self_attn.q_norm.weight")),
            g_k: gain(mtp, &format!("{l}.self_attn.k_norm.weight")),
            router,
            gate_up,
            down,
            sh_g: tensor(mtp, &format!("{l}.mlp.shared_expert.gate_proj.weight")).0,
            sh_u: tensor(mtp, &format!("{l}.mlp.shared_expert.up_proj.weight")).0,
            sh_d: tensor(mtp, &format!("{l}.mlp.shared_expert.down_proj.weight")).0,
            sh_gate_inp,
        }
    }

    /// S04-R010: per-stream RMS over E with gain, `silu((Wd xn)/H)`, `Wu`, streams averaged after the sigmoid gate,
    /// and the optional injection `Wi xn`.
    fn hc_mix(&self, h: &Hyper, r: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (e, hc) = (self.e, self.hc);
        let mut xn = vec![0f64; hc * e];
        for c in 0..hc {
            let s = rms_gain(
                &r[c * e..(c + 1) * e],
                &h.gain[c * e..(c + 1) * e],
                self.eps,
            );
            xn[c * e..(c + 1) * e].copy_from_slice(&s);
        }
        let lo: Vec<f64> = mv(&h.down, self.rank, hc * e, &xn)
            .iter()
            .map(|v| silu(v / hc as f64))
            .collect();
        let gate = mv(&h.up, hc * e, self.rank, &lo);
        let mut mixed = vec![0f64; e];
        for c in 0..hc {
            for i in 0..e {
                mixed[i] += xn[c * e + i] * sig(gate[c * e + i]);
            }
        }
        mixed.iter_mut().for_each(|v| *v /= hc as f64);
        let inj = h
            .inject
            .as_ref()
            .map_or(Vec::new(), |w| mv(w, hc, hc * e, &xn));
        (mixed, inj)
    }

    /// S04-R011: stream `c` gets `2 * sigmoid(inj[c] / H) * block`.
    fn hc_combine(&self, r: &mut [f64], block: &[f64], inj: &[f64]) {
        for c in 0..self.hc {
            let w = 2.0 * sig(inj[c] / self.hc as f64);
            for i in 0..self.e {
                r[c * self.e + i] += block[i] * w;
            }
        }
    }

    /// Cell `pos` (S06-R012..R014): returns the output residual and the draft logits, and appends the cell's K/V.
    fn cell(
        &self,
        hist: &mut History,
        pos: usize,
        res: &[f64],
        tok: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        let (e, hc, hd, nh, nkv) = (self.e, self.hc, self.hd, self.nh, self.nkv);
        // S06-R012: e = W_fe (rms_E(emb) * (1+g)); hn = rms over all HC*E values * (1+g_h); h_c = W_fh hn_c; R' = h_c + e
        let emb = &self.emb[tok * e..(tok + 1) * e];
        let en = rms_gain(emb, &self.g_e, self.eps);
        let ev = mv(&self.fc_e, e, e, &en);
        let hn = rms_gain(res, &self.g_h, self.eps);
        let mut rp = vec![0f64; hc * e];
        for c in 0..hc {
            let h = mv(&self.fc_h, e, e, &hn[c * e..(c + 1) * e]);
            for i in 0..e {
                rp[c * e + i] = h[i] + ev[i];
            }
        }
        // S06-R013: attention HC read, K/V of the cell (normed, rotated K; plain V)
        let (cur, inj) = self.hc_mix(&self.hc_attn, &rp);
        let kraw = mv(&self.wk, nkv * hd, e, &cur);
        let mut k = Vec::with_capacity(nkv * hd);
        for i in 0..nkv {
            k.extend(rms_gain(&kraw[i * hd..(i + 1) * hd], &self.g_k, self.eps));
        }
        rope(&mut k, hd, self.n_rot, pos, self.base);
        let v = mv(&self.wv, nkv * hd, e, &cur);
        assert_eq!(hist.k.len(), pos, "reference cells appended in order");
        hist.k.push(k);
        hist.v.push(v);
        // queries: per head [q | gate]; q is normed with the q gain, then rotated
        let qfull = mv(&self.wq, 2 * hd * nh, e, &cur);
        let mut q = Vec::with_capacity(hd * nh);
        let mut gate = Vec::with_capacity(hd * nh);
        for h in 0..nh {
            let src = &qfull[h * 2 * hd..(h + 1) * 2 * hd];
            q.extend(rms_gain(&src[..hd], &self.g_q, self.eps));
            gate.extend_from_slice(&src[hd..]);
        }
        rope(&mut q, hd, self.n_rot, pos, self.base);
        // dense causal attention over cells 0..=pos, GQA, then the sigmoid gate
        let group = nh / nkv;
        let mut att = vec![0f64; hd * nh];
        for h in 0..nh {
            let kvh = h / group;
            let qh = &q[h * hd..(h + 1) * hd];
            let scores: Vec<f64> = hist
                .k
                .iter()
                .map(|kc| {
                    let kk = &kc[kvh * hd..(kvh + 1) * hd];
                    qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()
                })
                .collect();
            let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            for (t, p) in ex.iter().enumerate() {
                let vv = &hist.v[t][kvh * hd..(kvh + 1) * hd];
                for d in 0..hd {
                    att[h * hd + d] += p / z * vv[d];
                }
            }
            for d in 0..hd {
                att[h * hd + d] *= sig(gate[h * hd + d]);
            }
        }
        let bo = mv(&self.wo, e, nh * hd, &att);
        let mut r2 = rp;
        self.hc_combine(&mut r2, &bo, &inj);
        // MLP HC read, router (softmax over NE, top-K with lowest index first, renormalised with the 6.1035e-5 floor),
        // SwiGLU experts (fused gate rows 0..FF, up rows FF..2FF), shared expert with scalar sigmoid gate
        let (cur2, inj2) = self.hc_mix(&self.hc_mlp, &r2);
        let logits = mv(&self.router, self.ne, e, &cur2);
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
        let z: f64 = ex.iter().sum();
        let probs: Vec<f64> = ex.iter().map(|x| x / z).collect();
        let mut order: Vec<usize> = (0..self.ne).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap().then(a.cmp(&b)));
        let sel = &order[..self.k_used];
        let total = sel
            .iter()
            .map(|&i| probs[i])
            .sum::<f64>()
            .max(6.103_515_6e-5);
        let mut y = vec![0f64; e];
        for &ex_i in sel {
            let w = probs[ex_i] / total;
            let gate_rows = |r: usize| -> &[f64] {
                let base = (ex_i * 2 * self.ff + r) * e;
                &self.gate_up[base..base + e]
            };
            let g: Vec<f64> = (0..self.ff)
                .map(|r| gate_rows(r).iter().zip(&cur2).map(|(a, b)| a * b).sum())
                .collect();
            let u: Vec<f64> = (0..self.ff)
                .map(|r| {
                    gate_rows(self.ff + r)
                        .iter()
                        .zip(&cur2)
                        .map(|(a, b)| a * b)
                        .sum()
                })
                .collect();
            let act: Vec<f64> = g.iter().zip(&u).map(|(a, b)| silu(*a) * b).collect();
            let dbase = ex_i * e * self.ff;
            for (i, yi) in y.iter_mut().enumerate() {
                let row = &self.down[dbase + i * self.ff..dbase + (i + 1) * self.ff];
                *yi += w * row.iter().zip(&act).map(|(a, b)| a * b).sum::<f64>();
            }
        }
        let sg = mv(&self.sh_g, self.ffs, e, &cur2);
        let su = mv(&self.sh_u, self.ffs, e, &cur2);
        let sact: Vec<f64> = sg.iter().zip(&su).map(|(a, b)| silu(*a) * b).collect();
        let sd = mv(&self.sh_d, e, self.ffs, &sact);
        let sgate = sig(self
            .sh_gate_inp
            .iter()
            .zip(&cur2)
            .map(|(a, b)| a * b)
            .sum::<f64>());
        for i in 0..e {
            y[i] += sd[i] * sgate;
        }
        self.hc_combine(&mut r2, &y, &inj2);
        // S06-R014 head: final mixer without injection, main output head
        let (fin, _) = self.hc_mix(&self.hc_final, &r2);
        (r2, mv(&self.out, self.v, e, &fin))
    }
}

fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut num, mut den) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        num += (f64::from(*g) - w).powi(2);
        den += w * w;
    }
    (num / den.max(1e-300)).sqrt()
}

/// Runs `n` cells of random residuals and tokens through the engine and the reference and compares every cell.
fn compare_run(tag: &str, seed: u64, fx: &MtpFixture, n: usize) {
    let main_path = tiny_qwen4_file(tag, seed);
    let mtp_path = tiny_mtp_file(tag, seed, fx);
    let main_set = GgufSet::open(&main_path).unwrap();
    let mtp_set = GgufSet::open(&mtp_path).unwrap();
    let main = Qwen4Exp::load(&main_set).unwrap();
    let mut d = MtpDrafter::load(&mtp_set, &main).unwrap();
    let reference = Reference::load(&main_set, &mtp_set);
    let mut hist = History::default();
    let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1);
    let dh = 2 * 64;
    for pos in 0..n {
        let res64: Vec<f64> = (0..dh).map(|_| rng.unit() * 1.5).collect();
        let res: Vec<f32> = res64.iter().map(|&x| x as f32).collect();
        let res64: Vec<f64> = res.iter().map(|&x| f64::from(x)).collect();
        let tok = ((rng.unit() + 1.0) * 47.0) as usize % 96;
        let got = d.cell(pos as u32, &res, tok as u32).unwrap();
        let (r_want, l_want) = reference.cell(&mut hist, pos, &res64, tok);
        let (er, el) = (rel_l2(&got.residual, &r_want), rel_l2(&got.logits, &l_want));
        assert!(
            er <= TOL && el <= TOL,
            "{tag} seed {seed} pos {pos}: residual rel-L2 {er:.3e}, logits rel-L2 {el:.3e} (tolerance {TOL})"
        );
    }
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&mtp_path);
}

// covers S06-R018, S06-R012, S06-R013, S06-R014
#[test]
fn the_cell_matches_the_f64_reference_over_several_positions() {
    for seed in [3u64, 17, 91] {
        compare_run("ref", seed, &MtpFixture::default(), 6);
    }
}

// covers S06-R011, S06-R018
#[test]
fn zero_stored_gammas_fold_to_one_and_still_match_the_reference() {
    let fx = MtpFixture {
        zero_norms: true,
        ..MtpFixture::default()
    };
    compare_run("ref-zero", 5, &fx, 4);
}

// covers S06-R011
#[test]
fn a_zero_gamma_file_gives_a_nonzero_cell_output() {
    let fx = MtpFixture {
        zero_norms: true,
        ..MtpFixture::default()
    };
    let main_path = tiny_qwen4_file("ref-nz", 7);
    let mtp_path = tiny_mtp_file("ref-nz", 7, &fx);
    let main_set = GgufSet::open(&main_path).unwrap();
    let mtp_set = GgufSet::open(&mtp_path).unwrap();
    let main = Qwen4Exp::load(&main_set).unwrap();
    let mut d = MtpDrafter::load(&mtp_set, &main).unwrap();
    let res: Vec<f32> = (0..128)
        .map(|i| ((i * 37 % 19) as f32 - 9.0) / 9.0)
        .collect();
    let cell = d.cell(0, &res, 5).unwrap();
    assert!(cell.logits.iter().all(|v| v.is_finite()));
    assert!(
        cell.logits.iter().any(|v| v.abs() > 1e-6),
        "effective gamma 1 must not zero the output"
    );
    let _ = std::fs::remove_file(&main_path);
    let _ = std::fs::remove_file(&mtp_path);
}
