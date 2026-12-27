//! `strata actstat DIR`: per-layer statistics of an activation dump (`STRATA_DUMP_ACT`, developer analysis of
//! See `ai-docs/research/ram-bandwidth.md`).
//!
//! The report keeps two kinds of finding apart:
//!
//! * **bandwidth** findings are per token: an input-dependent choice (skip a low-weight expert, skip the channels of an
//!   expert's intermediate vector that are negligible for this token) saves bytes that would be *read*, but frees no
//!   storage, because the next token needs other channels;
//! * **capacity** findings are static: an expert, a channel, a group or a head that is negligible for nearly every token
//!   can be *removed*, which frees video memory. The static expert-channel numbers are held out (the ranking is made on
//!   the tokens at even sample positions and scored on the odd ones, and the other way round).
//!
//! The dense-input capacity numbers also use a Wanda-style importance (input rms times the norm of the weight column),
//! when `--gguf` names the model, because an activation statistic alone says nothing about how much the weights use it.

use std::fmt::Write as _;
use std::path::PathBuf;

use clap::Args;
use strata_engine::actdump::{
    ActReader, ActRec, Kind, Meta, RouteRec, read_up_taus, write_up_taus,
};
use strata_gguf::{GgufSet, dequantize_row};

use super::actstat_tau::TauAcc;
use crate::CliError;

/// `strata actstat` arguments.
#[derive(Args)]
pub(crate) struct ActstatArgs {
    /// The dump directory.
    dir: PathBuf,
    /// The model the dump was made with: adds the Wanda-style importance of the dense input channels.
    #[arg(long, value_name = "GGUF")]
    gguf: Option<PathBuf>,
    /// The token count the run fed (`strata kld` prints it): a dump with another count is refused as incomplete.
    #[arg(long)]
    expect_tokens: Option<u64>,
    /// A (layer, expert) pair with fewer sampled activations than this gets no static verdict.
    #[arg(long, default_value_t = 100)]
    min_samples: usize,
    /// Write the report here (default: standard output).
    #[arg(long, value_name = "FILE")]
    out: Option<PathBuf>,
    /// Linear-attention head width (the SSM state size; not recorded in the dump).
    #[arg(long, default_value_t = 128)]
    ssm_head: usize,
    /// Calibrate the per-layer `|up|` thresholds of `STRATA_EMU_UP_TAU` on this dump: writes `PREFIX-sNN.txt` per
    /// `--tau-sparsity` (NN = percent) and reports the kept energy and zeroed fraction of each.
    #[arg(long, value_name = "PREFIX")]
    tau_out: Option<PathBuf>,
    /// The channel sparsities (0..1, comma separated) `--tau-out` calibrates for.
    #[arg(long, value_delimiter = ',', default_values_t = [0.3, 0.4, 0.5])]
    tau_sparsity: Vec<f64>,
    /// Scores an existing threshold file on this dump (the held-out check of a `--tau-out` calibration).
    #[arg(long, value_name = "FILE")]
    tau_eval: Vec<PathBuf>,
}

const TAUS: [f64; 4] = [0.02, 0.05, 0.10, 0.20];
const COVER: [f64; 3] = [0.90, 0.95, 0.99];
const SPARS: [f64; 3] = [0.30, 0.50, 0.70];
const BELOW: [f64; 3] = [0.10, 0.25, 0.50];
const GROUP: usize = 32;

fn cerr(e: impl std::fmt::Display) -> CliError {
    CliError::Engine(e.to_string())
}

/// Per-layer router statistics.
#[derive(Default, Clone)]
struct RouteAcc {
    tokens: u64,
    pos_sum: u64,
    usage: Vec<u64>,
    usage_mass: Vec<f64>,
    rank_sum: Vec<f64>,
    below: [u64; 4],
    mass_below: [f64; 4],
    slots: u64,
}

/// Per-layer statistics of the expert intermediate vector `h = silu(gate) * up`.
#[derive(Default, Clone)]
struct PairAcc {
    n: u64,
    ch_need: [f64; 3],
    grp_need: [f64; 3],
    ret_h: [f64; 3],
    ret_u: [f64; 3],
    ret_grp: [f64; 3],
    below_frac: [f64; 3],
    below_lost: [f64; 3],
}

/// Channel energy of one (layer, expert), split by sample parity for the held-out static ranking.
#[derive(Default, Clone)]
struct ExpertStatic {
    n: [u32; 2],
    sum: [Vec<f32>; 2],
}

/// The shares of the channels (or groups) a static ranking keeps in the report.
const KEEPS: [f64; 3] = [0.7, 0.5, 0.3];

impl ExpertStatic {
    /// Whether the expert gets a static verdict: `min_samples` activations in all, and one at least in each half, since each half is
    /// scored with the ranking of the other.
    fn eligible(&self, min_samples: usize) -> bool {
        (self.n[0] + self.n[1]) as usize >= min_samples && self.n[0] > 0 && self.n[1] > 0
    }

    /// The share of the energy of one half held by the top [`KEEPS`] of the other half's ranking, the mean of both ways round: by
    /// channel, and by group of [`GROUP`] channels. A half without energy counts as nothing kept.
    fn held_out_kept(&self) -> ([f64; 3], [f64; 3]) {
        let groups = |v: &[f32]| -> Vec<f64> {
            v.chunks(GROUP)
                .map(|c| c.iter().map(|&v| f64::from(v)).sum())
                .collect()
        };
        let wide = |v: &[f32]| -> Vec<f64> { v.iter().map(|&v| f64::from(v)).collect() };
        let (mut channels, mut grouped) = ([0f64; 3], [0f64; 3]);
        for half in 0..2 {
            let (rank, eval) = (&self.sum[half], &self.sum[1 - half]);
            let total: f64 = wide(eval).iter().sum();
            if total <= 0.0 {
                continue;
            }
            for (out, rank, eval) in [
                (&mut channels, wide(rank), wide(eval)),
                (&mut grouped, groups(rank), groups(eval)),
            ] {
                let mut best: Vec<usize> = (0..rank.len()).collect();
                best.sort_unstable_by(|&a, &b| rank[b].total_cmp(&rank[a]));
                for (share, keep) in out.iter_mut().zip(KEEPS) {
                    let k = (keep * best.len() as f64).round() as usize;
                    *share += best.iter().take(k).map(|&j| eval[j]).sum::<f64>() / total / 2.0;
                }
            }
        }
        (channels, grouped)
    }
}

/// Why a dump cannot be used: `routes` has each layer's (route records, sum of their positions), `fed` the tokens it should have, and
/// `summary` what the engine wrote when it finished.
fn dump_problems(
    routes: &[(u64, u64)],
    fed: Option<u64>,
    summary: Option<&[(String, u64)]>,
) -> Vec<String> {
    let mut problems = Vec::new();
    let first = routes.first().copied().unwrap_or((0, 0));
    for (l, &(tokens, positions)) in routes.iter().enumerate() {
        if (tokens, positions) != first {
            problems.push(format!(
                "layer {l} has {tokens} route records (position sum {positions}), layer 0 has {} ({})",
                first.0, first.1
            ));
        }
        if let Some(fed) = fed
            && tokens != fed
        {
            problems.push(format!(
                "layer {l} has {tokens} route records, {fed} tokens were fed"
            ));
        }
    }
    match summary {
        None => {
            problems.push("summary.txt is missing: the engine did not finish the dump".into());
        }
        Some(s) if s.iter().any(|(k, v)| k == "nonfinite_f16" && *v > 0) => {
            problems
                .push("f16 overflow or NaN in the dumped activations (nonfinite_f16 > 0)".into());
        }
        Some(_) => {}
    }
    problems
}

/// The width of a head in a dense input: only the input of a mixer's output projection has heads, a linear layer's (`L`) of the
/// SSM state size. The other inputs go by groups of channels.
fn head_width(out_proj: bool, layer_kind: Option<u8>, ssm_head: usize, head_dim: usize) -> usize {
    match (out_proj, layer_kind) {
        (false, _) => GROUP,
        (true, Some(b'L')) => ssm_head,
        (true, _) => head_dim,
    }
}

/// Per-(layer, dense kind) statistics.
#[derive(Default, Clone)]
struct DenseAcc {
    width: usize,
    n: u64,
    sum_x2: Vec<f64>,
    nonneg: Vec<u32>,
    ch_need: [f64; 3],
    grp_need: [f64; 3],
    head_need95: f64,
    below_frac: [f64; 3],
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// How many of the descending `e2` (summing to `total`) are needed to reach each coverage in [`COVER`].
fn needed(e2_desc: &[f32], total: f64) -> [usize; 3] {
    let mut out = [e2_desc.len(); 3];
    let mut acc = 0f64;
    let mut c = 0;
    for (i, &v) in e2_desc.iter().enumerate() {
        acc += f64::from(v);
        while c < 3 && acc >= COVER[c] * total {
            out[c] = i + 1;
            c += 1;
        }
        if c == 3 {
            break;
        }
    }
    out
}

fn sorted_desc(v: &[f32]) -> Vec<f32> {
    let mut s = v.to_vec();
    s.sort_unstable_by(|a, b| b.total_cmp(a));
    s
}

fn group_energy(e2: &[f32], g: usize) -> Vec<f32> {
    e2.chunks(g).map(|c| c.iter().sum()).collect()
}

fn pair(acc: &mut PairAcc, st: &mut ExpertStatic, gate: &[f32], up: &[f32], parity: usize) {
    let n = gate.len();
    let h: Vec<f32> = gate.iter().zip(up).map(|(&g, &u)| silu(g) * u).collect();
    let e2: Vec<f32> = h.iter().map(|v| v * v).collect();
    let total: f64 = e2.iter().map(|&v| f64::from(v)).sum();
    if total <= 0.0 || !total.is_finite() {
        return;
    }
    acc.n += 1;
    let sd = sorted_desc(&e2);
    let nd = needed(&sd, total);
    let ge = group_energy(&e2, GROUP);
    let gd = sorted_desc(&ge);
    let gn = needed(&gd, total);
    for c in 0..3 {
        acc.ch_need[c] += nd[c] as f64 / n as f64;
        acc.grp_need[c] += gn[c] as f64 / ge.len() as f64;
    }
    // by |up| (the FloE predictor): the channels with the largest |u|
    let mut by_u: Vec<usize> = (0..n).collect();
    by_u.sort_unstable_by(|&a, &b| up[b].abs().total_cmp(&up[a].abs()));
    let mut pref_h = vec![0f64; n + 1];
    for (i, &v) in sd.iter().enumerate() {
        pref_h[i + 1] = pref_h[i] + f64::from(v);
    }
    let mut pref_u = vec![0f64; n + 1];
    for (i, &j) in by_u.iter().enumerate() {
        pref_u[i + 1] = pref_u[i] + f64::from(e2[j]);
    }
    let mut pref_g = vec![0f64; gd.len() + 1];
    for (i, &v) in gd.iter().enumerate() {
        pref_g[i + 1] = pref_g[i] + f64::from(v);
    }
    for (s, &sp) in SPARS.iter().enumerate() {
        let k = (((1.0 - sp) * n as f64).round() as usize).min(n);
        let kg = (((1.0 - sp) * gd.len() as f64).round() as usize).min(gd.len());
        acc.ret_h[s] += pref_h[k] / total;
        acc.ret_u[s] += pref_u[k] / total;
        acc.ret_grp[s] += pref_g[kg] / total;
    }
    let rms = (total / n as f64).sqrt();
    for (b, &f) in BELOW.iter().enumerate() {
        let thr = (f * rms) as f32;
        let mut cnt = 0usize;
        let mut lost = 0f64;
        for (&hv, &ev) in h.iter().zip(&e2) {
            if hv.abs() < thr {
                cnt += 1;
                lost += f64::from(ev);
            }
        }
        acc.below_frac[b] += cnt as f64 / n as f64;
        acc.below_lost[b] += lost / total;
    }
    // the static channel energy of this expert, on this parity
    if st.sum[parity].is_empty() {
        st.sum[parity] = vec![0f32; n];
    }
    for (s, &v) in st.sum[parity].iter_mut().zip(&e2) {
        *s += v / total as f32;
    }
    st.n[parity] += 1;
}

fn dense(acc: &mut DenseAcc, x: &[f32], head: usize) {
    let n = x.len();
    if acc.sum_x2.is_empty() {
        acc.width = n;
        acc.sum_x2 = vec![0f64; n];
        acc.nonneg = vec![0u32; n];
    }
    if acc.width != n {
        return;
    }
    let e2: Vec<f32> = x.iter().map(|v| v * v).collect();
    let total: f64 = e2.iter().map(|&v| f64::from(v)).sum();
    if total <= 0.0 || !total.is_finite() {
        return;
    }
    acc.n += 1;
    let rms = (total / n as f64).sqrt();
    let t01 = (0.1 * rms) as f32;
    for (j, (&v, &e)) in x.iter().zip(&e2).enumerate() {
        acc.sum_x2[j] += f64::from(e);
        if v.abs() > t01 {
            acc.nonneg[j] += 1;
        }
    }
    let nd = needed(&sorted_desc(&e2), total);
    let ge = group_energy(&e2, GROUP);
    let gn = needed(&sorted_desc(&ge), total);
    for c in 0..3 {
        acc.ch_need[c] += nd[c] as f64 / n as f64;
        acc.grp_need[c] += gn[c] as f64 / ge.len() as f64;
    }
    let he = group_energy(&e2, head.max(1));
    let hn = needed(&sorted_desc(&he), total);
    acc.head_need95 += hn[1] as f64 / he.len() as f64;
    for (b, &f) in BELOW.iter().enumerate() {
        let thr = (f * rms) as f32;
        acc.below_frac[b] += x.iter().filter(|v| v.abs() < thr).count() as f64 / n as f64;
    }
}

/// The share of channels (or groups) that can go while the removed `mass` stays below `limit` of the total: the lowest
/// first.
fn removable(mass: &[f64], limit: f64) -> f64 {
    let total: f64 = mass.iter().sum();
    if total <= 0.0 || mass.is_empty() {
        return 0.0;
    }
    let mut s: Vec<f64> = mass.to_vec();
    s.sort_by(f64::total_cmp);
    let mut acc = 0f64;
    let mut k = 0usize;
    for v in &s {
        if acc + v > limit * total {
            break;
        }
        acc += v;
        k += 1;
    }
    k as f64 / s.len() as f64
}

fn grouped(mass: &[f64], g: usize) -> Vec<f64> {
    mass.chunks(g.max(1)).map(|c| c.iter().sum()).collect()
}

fn pct(x: f64) -> String {
    format!("{:.1}", 100.0 * x)
}

/// The squared norm of every column (input channel) of a `[cols, rows]` tensor, summed over the tensors named.
fn col_norm2(
    set: &GgufSet,
    names: &[(String, Option<usize>)],
    cols: usize,
) -> Result<Vec<f64>, CliError> {
    let mut out = vec![0f64; cols];
    for (name, expert) in names {
        let Some(info) = set.tensor_info(name) else {
            continue;
        };
        let c = info.dims.first().copied().unwrap_or(0) as usize;
        let r = info.dims.get(1).copied().unwrap_or(1) as usize;
        if c != cols {
            continue;
        }
        let kind = info.ty;
        let data = set.tensor_data(name).map_err(cerr)?;
        let rb = c / kind.block_elems() * kind.block_bytes();
        let base = expert.map_or(0, |e| e * r * rb);
        let mut w = vec![0f32; c];
        for row in 0..r {
            let Some(src) = data.get(base + row * rb..base + (row + 1) * rb) else {
                break;
            };
            dequantize_row(kind, src, &mut w).map_err(cerr)?;
            for (o, &v) in out.iter_mut().zip(&w) {
                *o += f64::from(v) * f64::from(v);
            }
        }
    }
    Ok(out)
}

fn read_all(a: &ActstatArgs, meta: &Meta, rd: &ActReader) -> Result<Report, CliError> {
    let nl = meta.n_layer;
    let mut routes = vec![RouteAcc::default(); nl];
    for r in &mut routes {
        r.usage = vec![0; meta.n_expert];
        r.usage_mass = vec![0f64; meta.n_expert];
        r.rank_sum = vec![0f64; meta.used];
    }
    rd.for_each_route(|rec: &RouteRec| {
        let Some(r) = routes.get_mut(rec.layer) else {
            return;
        };
        r.tokens += 1;
        r.pos_sum += rec.pos as u64;
        let wmax = f64::from(rec.wts.first().copied().unwrap_or(0.0)).max(1e-30);
        for (i, (&id, &w)) in rec.ids.iter().zip(&rec.wts).enumerate() {
            if let Some(u) = r.usage.get_mut(usize::from(id)) {
                *u += 1;
            }
            if let Some(m) = r.usage_mass.get_mut(usize::from(id)) {
                *m += f64::from(w);
            }
            if let Some(s) = r.rank_sum.get_mut(i) {
                *s += f64::from(w);
            }
            r.slots += 1;
            for (t, &tau) in TAUS.iter().enumerate() {
                if f64::from(w) < tau * wmax {
                    r.below[t] += 1;
                    r.mass_below[t] += f64::from(w);
                }
            }
        }
    })
    .map_err(cerr)?;
    // completeness: every layer saw every token
    let summary = rd.summary();
    let seen = summary
        .as_ref()
        .and_then(|s| s.iter().find(|(k, _)| k == "tokens").map(|(_, v)| *v));
    let want = a.expect_tokens.or(seen);
    let counts: Vec<(u64, u64)> = routes.iter().map(|r| (r.tokens, r.pos_sum)).collect();
    let problems = dump_problems(&counts, want, summary.as_deref());
    if !problems.is_empty() {
        return Err(CliError::Engine(format!(
            "the dump is incomplete or damaged:\n  {}",
            problems.join("\n  ")
        )));
    }
    // the activations
    let mut pairs = vec![PairAcc::default(); nl];
    let mut statics: Vec<Vec<ExpertStatic>> = (0..nl)
        .map(|_| vec![ExpertStatic::default(); meta.n_expert])
        .collect();
    let mut denses: Vec<[DenseAcc; 3]> = (0..nl).map(|_| Default::default()).collect();
    let mut gate_hold: Option<(usize, usize, usize, Vec<f32>)> = None;
    let mut tau = TauAcc::new(nl);
    let stride = meta.stride.max(1);
    let mut sampled_tokens = 0usize;
    rd.for_each_act(|rec: &ActRec| {
        let l = rec.layer;
        if l >= nl {
            return;
        }
        if l == 0 && rec.kind == Kind::FfnIn {
            sampled_tokens += 1;
        }
        match rec.kind {
            Kind::Gate => gate_hold = Some((l, rec.pos, rec.slot, rec.data.clone())),
            Kind::Up => {
                if let Some((gl, gp, gs, g)) = gate_hold.take()
                    && gl == l
                    && gp == rec.pos
                    && gs == rec.slot
                    && let Some(ex) = rec.expert
                    && let Some(st) = statics.get_mut(l).and_then(|v| v.get_mut(ex))
                {
                    let parity = (rec.pos / stride) % 2;
                    pair(&mut pairs[l], st, &g, &rec.data, parity);
                    tau.add(l, &g, &rec.data);
                }
            }
            Kind::MixIn | Kind::FfnIn | Kind::MixOutIn => {
                let slot = match rec.kind {
                    Kind::MixIn => 0,
                    Kind::MixOutIn => 1,
                    _ => 2,
                };
                let layer_kind = meta.layer_kinds.as_bytes().get(l).copied();
                let head = head_width(slot == 1, layer_kind, a.ssm_head, meta.head_dim);
                dense(&mut denses[l][slot], &rec.data, head);
            }
        }
    })
    .map_err(cerr)?;
    // Wanda column norms
    let mut colnorm: Vec<[Vec<f64>; 3]> = Vec::new();
    if let Some(p) = &a.gguf {
        let set = GgufSet::open(p)?;
        for l in 0..nl {
            let attn = meta.layer_kinds.as_bytes().get(l) == Some(&b'A');
            let n = |s: &str| (format!("blk.{l}.{s}.weight"), None);
            let mix_in: Vec<_> = if attn {
                ["attn_q", "attn_k", "attn_v"]
                    .iter()
                    .map(|s| n(s))
                    .collect()
            } else {
                ["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta"]
                    .iter()
                    .map(|s| n(s))
                    .collect()
            };
            let mix_out: Vec<_> = vec![if attn { n("attn_output") } else { n("ssm_out") }];
            let mut ffn: Vec<_> = ["ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp"]
                .iter()
                .map(|s| n(s))
                .collect();
            for e in (0..meta.n_expert).step_by((meta.n_expert / 8).max(1)) {
                ffn.push((format!("blk.{l}.ffn_gate_exps.weight"), Some(e)));
                ffn.push((format!("blk.{l}.ffn_up_exps.weight"), Some(e)));
            }
            colnorm.push([
                col_norm2(&set, &mix_in, meta.e)?,
                col_norm2(
                    &set,
                    &mix_out,
                    if attn { meta.att_width } else { meta.vdim },
                )?,
                col_norm2(&set, &ffn, meta.e)?,
            ]);
        }
    }
    Ok(Report {
        tau,
        routes,
        pairs,
        statics,
        denses,
        colnorm,
        sampled_tokens,
        tokens: counts.first().map_or(0, |c| c.0),
    })
}

struct Report {
    tau: TauAcc,
    routes: Vec<RouteAcc>,
    pairs: Vec<PairAcc>,
    statics: Vec<Vec<ExpertStatic>>,
    denses: Vec<[DenseAcc; 3]>,
    colnorm: Vec<[Vec<f64>; 3]>,
    sampled_tokens: usize,
    tokens: u64,
}

/// The per-layer rows kept for the summary (means over layers).
#[derive(Default)]
struct Summary {
    b1: Vec<[f64; 4]>,
    b2: Vec<[f64; 11]>,
    c1: Vec<[f64; 3]>,
    c1b: Vec<[f64; 4]>,
    c2: Vec<[f64; 7]>,
    c3: [Vec<[f64; 5]>; 3],
}

fn mean<const N: usize>(rows: &[[f64; N]], i: usize) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    rows.iter().map(|r| r[i]).sum::<f64>() / rows.len() as f64
}

impl Summary {
    fn render(&self, a: &ActstatArgs) -> String {
        let mut o =
            String::from("## Summary (means over layers; read the tables for the spread)\n\n");
        let _ = writeln!(
            o,
            "**Bandwidth (per token; saves bytes read, frees no storage)**\n"
        );
        let _ = writeln!(
            o,
            "- B1 router: ranks 7-10 carry {}% of the gate weight; {}% of the selected experts are below 10% of the top weight and {}% below 20% (together {}% of the gate mass).",
            pct(mean(&self.b1, 0)),
            pct(mean(&self.b1, 1)),
            pct(mean(&self.b1, 2)),
            pct(mean(&self.b1, 3))
        );
        let _ = writeln!(
            o,
            "- B2 expert intermediate vector: 95% of the energy sits in {}% of the channels but in {}% of the 32-channel groups. Keeping 70% of the channels (s=30%) keeps {}% of the energy by oracle |h|, {}% chosen by |up|, {}% as whole groups; keeping half: {}% / {}% / {}%; keeping 30%: {}% / {}% / {}%.",
            pct(mean(&self.b2, 0)),
            pct(mean(&self.b2, 1)),
            pct(mean(&self.b2, 8)),
            pct(mean(&self.b2, 9)),
            pct(mean(&self.b2, 10)),
            pct(mean(&self.b2, 2)),
            pct(mean(&self.b2, 3)),
            pct(mean(&self.b2, 4)),
            pct(mean(&self.b2, 5)),
            pct(mean(&self.b2, 6)),
            pct(mean(&self.b2, 7))
        );
        let _ = writeln!(o, "\n**Capacity (static; can free storage)**\n");
        let _ = writeln!(
            o,
            "- C1 usage: {:.0} experts per layer were never selected; the top 10% / 20% of experts take {}% / {}% of the selections.",
            mean(&self.c1, 0),
            pct(mean(&self.c1, 1)),
            pct(mean(&self.c1, 2))
        );
        let _ = writeln!(
            o,
            "  The least-used 35% of experts take {}% of the selections and {}% of the gate mass; the least-used 50% take {}% / {}% (the pruning go/no-go: stop if the 35% figure is above about 5%).",
            pct(mean(&self.c1b, 0)),
            pct(mean(&self.c1b, 1)),
            pct(mean(&self.c1b, 2)),
            pct(mean(&self.c1b, 3))
        );
        let _ = writeln!(
            o,
            "- C2 static expert channels (held out, {:.0} eligible experts per layer, >= {} samples): keeping 70% / 50% / 30% of an expert's channels keeps {}% / {}% / {}% of the held-out energy, as whole groups {}% / {}% / {}%.",
            mean(&self.c2, 0),
            a.min_samples,
            pct(mean(&self.c2, 1)),
            pct(mean(&self.c2, 2)),
            pct(mean(&self.c2, 3)),
            pct(mean(&self.c2, 4)),
            pct(mean(&self.c2, 5)),
            pct(mean(&self.c2, 6))
        );
        for (k, name) in ["mixer input", "output-projection input", "ffn input"]
            .iter()
            .enumerate()
        {
            let r = &self.c3[k];
            let _ = writeln!(
                o,
                "- C3 {name}: {}% dead channels; {}% / {}% of the channels removable at 1% / 5% of the activation energy; a token needs {}% of the channels for 95% of its energy{}.",
                pct(mean(r, 0)),
                pct(mean(r, 1)),
                pct(mean(r, 2)),
                pct(mean(r, 3)),
                if k == 1 {
                    format!(" and {}% of the heads", pct(mean(r, 4)))
                } else {
                    String::new()
                }
            );
        }
        o
    }
}

fn render(a: &ActstatArgs, meta: &Meta, r: &Report) -> String {
    let mut o = String::new();
    let mut sm = Summary::default();
    let kind = |l: usize| char::from(meta.layer_kinds.as_bytes().get(l).copied().unwrap_or(b'?'));
    let _ = writeln!(
        o,
        "# strata actstat\n\nTokens fed: {}; tokens with sampled activations: {} (stride {}); {} layers, {} experts, top-{}.\nThe dump passed the completeness checks (every layer saw every token, no f16 overflow).\n",
        r.tokens, r.sampled_tokens, meta.stride, meta.n_layer, meta.n_expert, meta.used
    );
    // ---------------- bandwidth
    let _ = writeln!(
        o,
        "## Bandwidth findings (per token: they save bytes that would be read, they free no storage)\n"
    );
    let _ = writeln!(
        o,
        "### B1. Router gate weights: skipping low-weight experts\n"
    );
    let _ = writeln!(
        o,
        "Tail mass = gate weight carried by ranks 7-10. `<x%` = share of selected experts whose weight is below x% of the token's largest weight; `mass` = the gate weight those carry.\n"
    );
    let _ = writeln!(
        o,
        "| layer | kind | tail mass % | <2% | <5% | <10% | <20% | mass <10% | mass <20% |\n| ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    let mut agg = [[0f64; 8]; 2];
    let mut agg_n = [0f64; 2];
    for (l, rt) in r.routes.iter().enumerate() {
        let t = rt.tokens as f64;
        if t == 0.0 {
            continue;
        }
        let tail: f64 = rt.rank_sum.iter().skip(6).sum::<f64>() / t;
        let sl = rt.slots as f64;
        let v = [
            tail,
            rt.below[0] as f64 / sl,
            rt.below[1] as f64 / sl,
            rt.below[2] as f64 / sl,
            rt.below[3] as f64 / sl,
            rt.mass_below[2] / t,
            rt.mass_below[3] / t,
            0.0,
        ];
        let _ = writeln!(
            o,
            "| {l} | {} | {} | {} | {} | {} | {} | {} | {} |",
            kind(l),
            pct(v[0]),
            pct(v[1]),
            pct(v[2]),
            pct(v[3]),
            pct(v[4]),
            pct(v[5]),
            pct(v[6])
        );
        sm.b1.push([v[0], v[3], v[4], v[6]]);
        let g = usize::from(kind(l) == 'A');
        for (a_, b_) in agg[g].iter_mut().zip(&v) {
            *a_ += b_;
        }
        agg_n[g] += 1.0;
    }
    for (g, name) in [(0usize, "mean linear"), (1, "mean attention")] {
        if agg_n[g] > 0.0 {
            let m: Vec<String> = agg[g].iter().take(7).map(|x| pct(x / agg_n[g])).collect();
            let _ = writeln!(o, "| | {name} | {} |", m.join(" | "));
        }
    }
    let _ = writeln!(
        o,
        "\n### B2. The expert intermediate vector h = silu(gate) * up, per token and expert\n"
    );
    let _ = writeln!(
        o,
        "`need` = share of the {} channels (or of the {} groups of {GROUP}) needed to hold 95% of the vector's energy. `kept` = share of the energy kept when only the top (1 - s) of the channels is read (`h` = oracle by |h|; `u` = chosen by |up| alone, the FloE predictor; `grp` = whole groups of {GROUP}, by group energy).\n",
        meta.n_ff,
        meta.n_ff / GROUP
    );
    let _ = writeln!(
        o,
        "| layer | kind | pairs | channels need 95% | groups need 95% | kept s=30% h | u | grp | kept s=50% h | u | grp | kept s=70% h | u | grp | `\\|h\\|<0.25 rms` share |\n| ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for (l, p) in r.pairs.iter().enumerate() {
        let n = p.n as f64;
        if n == 0.0 {
            continue;
        }
        sm.b2.push([
            p.ch_need[1] / n,
            p.grp_need[1] / n,
            p.ret_h[1] / n,
            p.ret_u[1] / n,
            p.ret_grp[1] / n,
            p.ret_h[2] / n,
            p.ret_u[2] / n,
            p.ret_grp[2] / n,
            p.ret_h[0] / n,
            p.ret_u[0] / n,
            p.ret_grp[0] / n,
        ]);
        let _ = writeln!(
            o,
            "| {l} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            kind(l),
            p.n,
            pct(p.ch_need[1] / n),
            pct(p.grp_need[1] / n),
            pct(p.ret_h[0] / n),
            pct(p.ret_u[0] / n),
            pct(p.ret_grp[0] / n),
            pct(p.ret_h[1] / n),
            pct(p.ret_u[1] / n),
            pct(p.ret_grp[1] / n),
            pct(p.ret_h[2] / n),
            pct(p.ret_u[2] / n),
            pct(p.ret_grp[2] / n),
            pct(p.below_frac[1] / n)
        );
    }
    // ---------------- capacity
    let _ = writeln!(
        o,
        "\n## Capacity findings (static: they can free storage)\n"
    );
    let _ = writeln!(o, "### C1. Expert usage\n");
    let _ = writeln!(
        o,
        "| layer | kind | experts never selected | top-10% experts' share of selections | top-20% share | usage entropy (bits, max {:.1}) | least-used 35% of experts: selections % / gate mass % | least-used 50%: selections % / gate mass % |\n| ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (meta.n_expert as f64).log2()
    );
    for (l, rt) in r.routes.iter().enumerate() {
        let total: u64 = rt.usage.iter().sum();
        if total == 0 {
            continue;
        }
        let mut u = rt.usage.clone();
        u.sort_unstable_by(|a, b| b.cmp(a));
        let share = |f: f64| {
            u.iter()
                .take(((f * u.len() as f64).round() as usize).max(1))
                .sum::<u64>() as f64
                / total as f64
        };
        let ent: f64 = rt
            .usage
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / total as f64;
                -p * p.log2()
            })
            .sum();
        sm.c1.push([
            rt.usage.iter().filter(|&&c| c == 0).count() as f64,
            share(0.10),
            share(0.20),
        ]);
        // the least-used experts by selection count: their share of the selections and of the gate mass
        let mut order: Vec<usize> = (0..rt.usage.len()).collect();
        order.sort_unstable_by_key(|&i| rt.usage[i]);
        let mass_total: f64 = rt.usage_mass.iter().sum();
        let bottom = |f: f64| -> (f64, f64) {
            let k = (f * order.len() as f64).round() as usize;
            let sel: u64 = order.iter().take(k).map(|&i| rt.usage[i]).sum();
            let ms: f64 = order.iter().take(k).map(|&i| rt.usage_mass[i]).sum();
            (sel as f64 / total as f64, ms / mass_total.max(1e-30))
        };
        let (b35, b50) = (bottom(0.35), bottom(0.50));
        sm.c1b.push([b35.0, b35.1, b50.0, b50.1]);
        let _ = writeln!(
            o,
            "| {l} | {} | {} | {} | {} | {:.2} | {} / {} | {} / {} |",
            kind(l),
            rt.usage.iter().filter(|&&c| c == 0).count(),
            pct(share(0.10)),
            pct(share(0.20)),
            ent,
            pct(b35.0),
            pct(b35.1),
            pct(b50.0),
            pct(b50.1)
        );
    }
    let _ = writeln!(
        o,
        "\n### C2. Static expert channels (held out: ranked on one half of the samples, scored on the other)\n"
    );
    let _ = writeln!(
        o,
        "Only (layer, expert) pairs with at least {} sampled activations in all, and one or more in each half, count. `kept` = share of the held-out activation energy held by the top channels (or groups of {GROUP}) of the expert's own static ranking, keeping 70% / 50% / 30% of them.\n",
        a.min_samples
    );
    let _ = writeln!(
        o,
        "| layer | kind | eligible experts | mean samples | kept 70% ch | 50% ch | 30% ch | kept 70% grp | 50% grp | 30% grp |\n| ---: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    for (l, row) in r.statics.iter().enumerate() {
        let mut el = 0usize;
        let mut samples = 0f64;
        let mut chk = [0f64; 3];
        let mut grk = [0f64; 3];
        for st in row.iter().filter(|st| st.eligible(a.min_samples)) {
            el += 1;
            samples += f64::from(st.n[0] + st.n[1]);
            let (channels, groups) = st.held_out_kept();
            for s in 0..KEEPS.len() {
                chk[s] += channels[s];
                grk[s] += groups[s];
            }
        }
        if el == 0 {
            let _ = writeln!(o, "| {l} | {} | 0 | - | - | - | - | - | - | - |", kind(l));
        } else {
            let e = el as f64;
            sm.c2.push([
                el as f64,
                chk[0] / e,
                chk[1] / e,
                chk[2] / e,
                grk[0] / e,
                grk[1] / e,
                grk[2] / e,
            ]);
            let _ = writeln!(
                o,
                "| {l} | {} | {el} | {:.0} | {} | {} | {} | {} | {} | {} |",
                kind(l),
                samples / e,
                pct(chk[0] / e),
                pct(chk[1] / e),
                pct(chk[2] / e),
                pct(grk[0] / e),
                pct(grk[1] / e),
                pct(grk[2] / e)
            );
        }
    }
    let _ = writeln!(
        o,
        "\n### C3. Dense matrix inputs (the matrices that live in video memory)\n"
    );
    let _ = writeln!(
        o,
        "Static = over every sampled token. `rm x%` = the share of channels removable while the removed energy stays under x% of the total: by activation energy alone, and (with `--gguf`) by the Wanda-style importance (input rms x weight-column norm). `dead` = channels that exceed 0.1 of their token's rms in under 1% of tokens. Heads = {} wide (attention) or {} wide (linear). `dyn 95%` = the share of channels one token needs for 95% of its own energy (a per-token, bandwidth-type number).\n",
        meta.head_dim, a.ssm_head
    );
    let _ = writeln!(
        o,
        "| layer | kind | input | width | dead ch % | rm 1% act | rm 5% act | rm 1% wanda | rm 5% wanda | rm 1% wanda grp{GROUP} | rm 1% wanda heads | dyn 95% ch | dyn 95% heads |\n| ---: | :-: | :-- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    );
    let names = ["mixer in", "mixer out-proj in", "ffn in"];
    for (l, d3) in r.denses.iter().enumerate() {
        for (k, d) in d3.iter().enumerate() {
            if d.n == 0 {
                continue;
            }
            let n = d.n as f64;
            let layer_kind = meta.layer_kinds.as_bytes().get(l).copied();
            let head = head_width(k == 1, layer_kind, a.ssm_head, meta.head_dim);
            let dead = d
                .nonneg
                .iter()
                .filter(|&&c| (f64::from(c) / n) < 0.01)
                .count() as f64
                / d.width as f64;
            let mean_e: Vec<f64> = d.sum_x2.iter().map(|&v| v / n).collect();
            let act1 = removable(&mean_e, 0.01);
            let act5 = removable(&mean_e, 0.05);
            sm.c3[k].push([
                dead,
                act1,
                act5,
                d.ch_need[1] / n,
                if k == 1 { d.head_need95 / n } else { 0.0 },
            ]);
            let (w1, w5, wg, wh) = if let Some(cn) = r.colnorm.get(l) {
                let imp: Vec<f64> = mean_e.iter().zip(&cn[k]).map(|(&e, &c)| e * c).collect();
                (
                    pct(removable(&imp, 0.01)),
                    pct(removable(&imp, 0.05)),
                    pct(removable(&grouped(&imp, GROUP), 0.01)),
                    if k == 1 {
                        pct(removable(&grouped(&imp, head), 0.01))
                    } else {
                        "-".into()
                    },
                )
            } else {
                ("-".into(), "-".into(), "-".into(), "-".into())
            };
            let _ = writeln!(
                o,
                "| {l} | {} | {} | {} | {} | {} | {} | {w1} | {w5} | {wg} | {wh} | {} | {} |",
                kind(l),
                names[k],
                d.width,
                pct(dead),
                pct(act1),
                pct(act5),
                pct(d.ch_need[1] / n),
                if k == 1 {
                    pct(d.head_need95 / n)
                } else {
                    "-".into()
                }
            );
        }
    }
    let mut out = String::new();
    let (head, body) = o.split_once("## Bandwidth findings").unwrap_or(("", ""));
    out.push_str(head);
    out.push_str(&sm.render(a));
    out.push_str("\n## Bandwidth findings");
    out.push_str(body);
    out
}

/// The `--tau-out` / `--tau-eval` section: thresholds per sparsity and what the rule keeps (token-weighted over layers).
fn tau_section(a: &ActstatArgs, acc: &TauAcc) -> Result<String, CliError> {
    let mut out = String::new();
    let mut sets: Vec<(String, Vec<f32>)> = Vec::new();
    if let Some(prefix) = &a.tau_out {
        for &s in &a.tau_sparsity {
            let t = acc.taus(s);
            let name = format!(
                "{}-s{:02}.txt",
                prefix.display(),
                (s * 100.0).round() as u32
            );
            write_up_taus(std::path::Path::new(&name), &t)?;
            sets.push((format!("calibrated {name}"), t));
        }
    }
    for f in &a.tau_eval {
        sets.push((
            format!("loaded {}", f.display()),
            read_up_taus(f).map_err(cerr)?,
        ));
    }
    if sets.is_empty() {
        return Ok(out);
    }
    out.push_str("\n## Channel dropping by |up| (STRATA_EMU_UP_TAU)\n\n");
    out.push_str("Per layer rule: zero the channels with |up| under the layer threshold. Means over layers, on this dump.\n\n");
    out.push_str("| thresholds | zeroed channels | kept energy mean | kept energy worst layer (index) |\n| --- | ---: | ---: | --- |\n");
    for (name, t) in &sets {
        let z = acc.zeroed_fraction(t);
        let k = acc.kept_energy(t);
        let n = k.len().max(1) as f64;
        let (wi, wv) = k
            .iter()
            .copied()
            .enumerate()
            .fold((0, 1.0f64), |m, (i, v)| if v < m.1 { (i, v) } else { m });
        let _ = writeln!(
            out,
            "| {name} | {} | {} | {} (L{wi}) |",
            pct(z.iter().sum::<f64>() / n),
            pct(k.iter().sum::<f64>() / n),
            pct(wv)
        );
    }
    Ok(out)
}

pub(crate) fn actstat_cmd(a: &ActstatArgs) -> Result<(), CliError> {
    let rd = ActReader::open(&a.dir).map_err(cerr)?;
    let meta = rd.meta.clone();
    let rep = read_all(a, &meta, &rd)?;
    let mut text = render(a, &meta, &rep);
    text.push_str(&tau_section(a, &rep.tau)?);
    match &a.out {
        Some(p) => std::fs::write(p, text)?,
        None => print!("{text}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{ExpertStatic, GROUP, dump_problems, head_width};

    fn expert(n: [u32; 2], a: Vec<f32>, b: Vec<f32>) -> ExpertStatic {
        ExpertStatic { n, sum: [a, b] }
    }

    #[test]
    fn an_expert_needs_the_samples_in_all_and_one_in_each_half() {
        for (n, eligible) in [
            ([32, 32], true),
            ([63, 1], true),
            ([1, 63], true),
            ([64, 0], false),
            ([0, 64], false),
            ([31, 32], false),
            ([0, 0], false),
        ] {
            let e = expert(n, vec![], vec![]);
            assert_eq!(e.eligible(64), eligible, "{n:?}");
        }
    }

    #[test]
    fn each_half_is_scored_with_the_ranking_of_the_other() {
        // ten channels, so 7, 5 and 3 are kept: the first half ranks them 0, 1, 2, ..., the second 9, 8, 7, ...
        let up: Vec<f32> = (1..=10).map(|v| v as f32).collect();
        let down: Vec<f32> = up.iter().rev().copied().collect();
        let (channels, groups) = expert([1, 1], down, up).held_out_kept();
        // the channels one half ranks best are the weakest of the other: 1 + 2 + ... of 55
        for (got, sum) in channels.into_iter().zip([28.0, 15.0, 6.0]) {
            assert!((got - sum / 55.0).abs() < 1e-12, "{got} {sum}");
        }
        // one group: 0.7 and 0.5 of it round to all, 0.3 to none
        assert_eq!(groups, [1.0, 1.0, 0.0]);

        // two groups, all energy in the first in both halves
        let mut one = vec![0f32; 2 * GROUP];
        one[..GROUP].fill(1.0);
        let (_, groups) = expert([1, 1], one.clone(), one.clone()).held_out_kept();
        assert_eq!(groups, [1.0, 1.0, 1.0]);
        // a half without energy keeps nothing, and the other counts for its half
        let none = vec![0f32; 2 * GROUP];
        let (_, groups) = expert([1, 1], one, none).held_out_kept();
        assert_eq!(groups, [0.5, 0.5, 0.5]);
    }

    #[test]
    fn a_dump_is_complete_when_every_layer_saw_every_token() {
        let done = [("tokens".to_owned(), 5), ("nonfinite_f16".to_owned(), 0)];
        let find = |routes: &[(u64, u64)], fed, summary| dump_problems(routes, fed, summary);
        assert_eq!(find(&[(5, 10), (5, 10)], Some(5), Some(&done)), [""; 0]);
        assert_eq!(find(&[], None, Some(&done)), [""; 0]);
        for (routes, fed, says) in [
            (
                vec![(5, 10), (4, 6)],
                None,
                "layer 1 has 4 route records (position sum 6)",
            ),
            // as many records, of other positions
            (vec![(5, 10), (5, 11)], None, "position sum 11"),
            (vec![(5, 10)], Some(6), "6 tokens were fed"),
        ] {
            let p = find(&routes, fed, Some(&done));
            assert!(p.len() == 1 && p[0].contains(says), "{p:?}");
        }
        assert!(find(&[(5, 10)], None, None)[0].contains("did not finish"));
        let bad = [("nonfinite_f16".to_owned(), 2)];
        assert!(find(&[(5, 10)], None, Some(&bad))[0].contains("f16 overflow"));
    }

    #[test]
    fn only_the_output_projection_has_heads() {
        assert_eq!(head_width(false, Some(b'L'), 128, 64), GROUP);
        assert_eq!(head_width(true, Some(b'L'), 128, 64), 128);
        assert_eq!(head_width(true, Some(b'A'), 128, 64), 64);
        assert_eq!(head_width(true, None, 128, 64), 64);
    }
}
