//! Mixture-of-experts feed-forward with a gated shared expert (spec S04-R040).

use std::sync::Arc;

use strata_gguf::{GgmlType, GgufError};

use crate::linear::Matrix;
use crate::ops::{dot, sigmoid, silu, silu_mul, softmax};

pub use strata_reference::routing::top_k;

/// A stack of per-expert matrices: either one fused 3-D tensor `[cols, rows, n_expert]`, or one tensor per expert (the
/// old llama.cpp Mixtral layout, S17d-R013), each kept as its own slice of the file.
///
/// A set can also be a row-offset view of a larger stack (see [`ExpertSet::rows_view`]): each expert's block in
/// the buffer keeps its stored row count, and the view reads a contiguous run of rows from inside it.
#[derive(Clone)]
pub struct ExpertSet<'a> {
    blocks: Blocks<'a>,
    ty: GgmlType,
    /// Rows visible through this set.
    rows: usize,
    cols: usize,
    /// Rows stored per expert block.
    stored_rows: usize,
    /// First stored row of this set inside each expert block.
    row_offset: usize,
    /// Number of experts.
    pub n_expert: usize,
}

/// Where the expert blocks live: one buffer, or one slice per expert (no copy either way).
#[derive(Clone)]
enum Blocks<'a> {
    /// Every expert's block back to back.
    Fused(&'a [u8]),
    /// Expert `e`'s block is `parts[e]`.
    Split(Arc<[&'a [u8]]>),
}

impl<'a> ExpertSet<'a> {
    /// Wraps one tensor per expert: `parts[e]` is expert `e`'s `rows x cols` matrix in `ty`.
    ///
    /// # Errors
    /// A part whose size is not that of a `rows x cols` matrix, or `cols` not a whole number of blocks.
    pub fn per_expert(
        parts: Vec<&'a [u8]>,
        ty: GgmlType,
        rows: usize,
        cols: usize,
    ) -> Result<Self, GgufError> {
        let per = rows * (cols / ty.block_elems()) * ty.block_bytes();
        if !cols.is_multiple_of(ty.block_elems()) || parts.iter().any(|p| p.len() != per) {
            return Err(GgufError::BadBuffer {
                ty: ty.name(),
                src: parts.iter().map(|p| p.len()).sum(),
                dst: rows * cols * parts.len(),
            });
        }
        Ok(Self {
            n_expert: parts.len(),
            blocks: Blocks::Split(parts.into()),
            ty,
            rows,
            cols,
            stored_rows: rows,
            row_offset: 0,
        })
    }

    /// Wraps the whole fused tensor.
    ///
    /// # Errors
    /// Buffer-size mismatch.
    pub fn new(
        data: &'a [u8],
        ty: GgmlType,
        rows: usize,
        cols: usize,
        n_expert: usize,
    ) -> Result<Self, GgufError> {
        let per = rows * (cols / ty.block_elems()) * ty.block_bytes();
        if !cols.is_multiple_of(ty.block_elems()) || data.len() != per * n_expert {
            return Err(GgufError::BadBuffer {
                ty: ty.name(),
                src: data.len(),
                dst: rows * cols * n_expert,
            });
        }
        Ok(Self {
            blocks: Blocks::Fused(data),
            ty,
            rows,
            cols,
            stored_rows: rows,
            row_offset: 0,
            n_expert,
        })
    }

    /// The whole stack as a device takes it; `None` for a row view.
    pub(crate) fn stack(&self) -> Option<crate::offload::Stack<'a>> {
        match self.blocks {
            Blocks::Fused(data) if self.row_offset == 0 && self.rows == self.stored_rows => {
                Some(crate::offload::Stack {
                    data,
                    ty: self.ty,
                    rows: self.rows,
                    cols: self.cols,
                    n: self.n_expert,
                })
            }
            _ => None,
        }
    }

    /// The rows `start..start + count` of every expert, without copying: a fused gate+up tensor with `2n` rows per
    /// expert (gate in rows `0..n`, up in `n..2n`) gives both as `rows_view(0, n)` and `rows_view(n, n)`.
    ///
    /// # Panics
    /// If `start + count` exceeds this set's rows (a programming error).
    #[must_use]
    pub fn rows_view(&self, start: usize, count: usize) -> Self {
        assert!(
            start + count <= self.rows,
            "rows {start}..{} outside a {}-row expert set",
            start + count,
            self.rows
        );
        Self {
            rows: count,
            row_offset: self.row_offset + start,
            ..self.clone()
        }
    }

    /// Expert `e`'s matrix.
    #[must_use]
    #[allow(
        clippy::expect_used,
        reason = "ExpertSet::new validated the expert slices (ADR 0040)"
    )]
    pub fn get(&self, e: usize) -> Matrix<'a> {
        let row_bytes = self.cols / self.ty.block_elems() * self.ty.block_bytes();
        let block_bytes = self.stored_rows * row_bytes;
        let block: &'a [u8] = match &self.blocks {
            Blocks::Fused(data) => &data[e * block_bytes..(e + 1) * block_bytes],
            Blocks::Split(parts) => parts[e],
        };
        let base = self.row_offset * row_bytes;
        Matrix::new(
            &block[base..base + self.rows * row_bytes],
            self.ty,
            self.rows,
            self.cols,
        )
        .expect("validated in ExpertSet::new")
    }
}

/// One token's routing: the selected experts and their weights.
pub(crate) type Route = (Vec<usize>, Vec<f32>);

/// The route to the experts `sel`: their probabilities, divided by their sum with `norm`, times `scale` (0 and 1: none).
pub(crate) fn weigh(probs: &[f32], sel: Vec<usize>, norm: bool, scale: f32) -> Route {
    let mut weights: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
    if norm {
        let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
        weights.iter_mut().for_each(|w| *w /= sum);
    }
    if scale != 0.0 && scale != 1.0 {
        weights.iter_mut().for_each(|w| *w *= scale);
    }
    (sel, weights)
}

/// How a model turns a token's router logits into experts and weights (llama.cpp `build_moe_ffn`).
pub(crate) struct Routing {
    /// Sigmoid scores (true) or softmax (false).
    pub sigmoid: bool,
    /// Expert groups, and how many of them the selection narrows to first (1 group: no narrowing).
    pub groups: (usize, usize),
    /// Experts used per token.
    pub used: usize,
    /// The selected weights are divided by their sum.
    pub norm: bool,
    /// Factor on the selected weights (0 or 1: none).
    pub scale: f32,
}

impl Routing {
    /// Routes one token. `bias` moves the selection only, not the weights.
    pub fn route(&self, logits: &[f32], bias: Option<&[f32]>) -> Route {
        let mut probs = logits.to_vec();
        if self.sigmoid {
            probs.iter_mut().for_each(|v| *v = sigmoid(*v));
        } else {
            softmax(&mut probs);
        }
        let mut scores = probs.clone();
        for (s, b) in scores.iter_mut().zip(bias.unwrap_or_default()) {
            *s += b;
        }
        let (n_groups, kept) = self.groups;
        if n_groups > 1 {
            let per = scores.len() / n_groups;
            // a group's score is the sum of its two best selection scores
            let group_scores: Vec<f32> = scores
                .chunks(per)
                .map(|g| top_k(g, 2).iter().map(|&i| g[i]).sum())
                .collect();
            let keep = top_k(&group_scores, kept);
            for (g, s) in scores.chunks_mut(per).enumerate() {
                if !keep.contains(&g) {
                    s.fill(f32::NEG_INFINITY);
                }
            }
        }
        weigh(&probs, top_k(&scores, self.used), self.norm, self.scale)
    }
}

/// `run(expert, rows, n, seq)`: an expert's outputs for `n` rows of its input; `seq` as in [`Matrix::rows`].
pub(crate) type RunExpert<'f> = dyn Fn(usize, &[f32], usize, bool) -> Vec<f32> + Sync + 'f;

/// The weighted sum of the selected experts' outputs for every row of `xs`, `width` values each (as wide as the experts'
/// input). One row runs an expert per task, each on its own
/// thread (`seq`); several are grouped by expert, so an expert's weights are read once. A row's bits are the same either way.
pub(crate) fn routed_sum(
    xs: &[f32],
    routes: &[Route],
    n_expert: usize,
    width: usize,
    run: &RunExpert<'_>,
) -> Vec<f32> {
    use rayon::prelude::*;
    if let [(sel, _)] = routes {
        let runs = sel.par_iter().map(|&ex| run(ex, xs, 1, true)).collect();
        return combine_slots(&[runs], routes, width);
    }
    routed_sum_grouped(xs, routes, n_expert, width, |ex, x, n| run(ex, x, n, false))
}

/// [`routed_sum`] for several rows: `run(expert, rows, n)` is called once per expert used, in expert order.
fn routed_sum_grouped(
    xs: &[f32],
    routes: &[Route],
    n_expert: usize,
    width: usize,
    mut run: impl FnMut(usize, &[f32], usize) -> Vec<f32>,
) -> Vec<f32> {
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_expert];
    for (ti, (sel, _)) in routes.iter().enumerate() {
        for (slot, &ex) in sel.iter().enumerate() {
            by_expert[ex].push((ti, slot));
        }
    }
    let mut results: Vec<Vec<Vec<f32>>> = routes
        .iter()
        .map(|(sel, _)| vec![Vec::new(); sel.len()])
        .collect();
    for (ex, items) in by_expert.iter().enumerate() {
        if items.is_empty() {
            continue;
        }
        let mut gathered = Vec::with_capacity(items.len() * width);
        for &(ti, _) in items {
            gathered.extend_from_slice(&xs[ti * width..(ti + 1) * width]);
        }
        let out = run(ex, &gathered, items.len());
        for (row, &(ti, slot)) in out.chunks(width).zip(items) {
            results[ti][slot] = row.to_vec();
        }
    }
    combine_slots(&results, routes, width)
}

/// The slot-order weighted sum of per-token expert rows ([`sum_slots`]).
fn combine_slots(results: &[Vec<Vec<f32>>], routes: &[Route], width: usize) -> Vec<f32> {
    let mut out = vec![0f32; results.len() * width];
    for ((o, runs), (_, weights)) in out.chunks_mut(width).zip(results).zip(routes) {
        sum_slots(runs, weights, o);
    }
    out
}

/// One token's weighted sum of its experts' rows, in slot order: slot 0 assigns and the rest add. The order is part of the result's bits;
/// a slot without a weight does not count.
pub(crate) fn sum_slots(runs: &[Vec<f32>], weights: &[f32], out: &mut [f32]) {
    for (slot, (run, &w)) in runs.iter().zip(weights).enumerate() {
        for (o, &v) in out.iter_mut().zip(run) {
            if slot == 0 {
                *o = v * w;
            } else {
                *o += v * w;
            }
        }
    }
}

/// Weights of one MoE layer.
pub struct MoeWeights<'a> {
    /// Router `[n_expert][E]`.
    pub router: Matrix<'a>,
    /// Routed expert gate projections.
    pub gate: ExpertSet<'a>,
    /// Routed expert up projections.
    pub up: ExpertSet<'a>,
    /// Routed expert down projections.
    pub down: ExpertSet<'a>,
    /// Shared expert gate.
    pub sh_gate: Matrix<'a>,
    /// Shared expert up.
    pub sh_up: Matrix<'a>,
    /// Shared expert down.
    pub sh_down: Matrix<'a>,
    /// Shared expert scalar gate vector `[E]`.
    pub sh_gate_inp: Vec<f32>,
}

/// The routed half of an MoE layer: the router and the expert stacks, without a shared expert. `qwen3moe` has no shared
/// expert (S17b-R002); `qwen35moe` and `qwen4exp` use [`MoeWeights`], whose [`MoeWeights::routed`] is this part.
#[derive(Clone)]
pub struct RoutedMoe<'a> {
    /// Router `[n_expert][E]`.
    pub router: Matrix<'a>,
    /// Routed expert gate projections.
    pub gate: ExpertSet<'a>,
    /// Routed expert up projections.
    pub up: ExpertSet<'a>,
    /// Routed expert down projections.
    pub down: ExpertSet<'a>,
}

/// A dense SwiGLU feed-forward block (`ffn_gate`, `ffn_up`, `ffn_down`): the FFN of the dense `qwen3` and `qwen35`
/// families (queue item Q1). No router, no experts; `down(silu(gate x) * (up x))`.
#[derive(Clone, Copy)]
pub struct DenseFfn<'a> {
    /// Gate projection `[n_ff][E]`.
    pub gate: Matrix<'a>,
    /// Up projection `[n_ff][E]`.
    pub up: Matrix<'a>,
    /// Down projection `[E][n_ff]`.
    pub down: Matrix<'a>,
}

impl DenseFfn<'_> {
    /// The outputs for the `t` rows of `xs`; the limit is [`swiglu_apply`]'s (0: none).
    pub(crate) fn rows(&self, xs: &[f32], t: usize, limit: f32) -> Vec<f32> {
        swiglu_rows([&self.gate, &self.up, &self.down], xs, t, limit, false)
    }

    /// One token: the FFN output into `out`, with the intermediates named as llama.cpp's graph nodes.
    pub fn token(&self, x: &[f32], out: &mut [f32], tr: MoeTrace) {
        swiglu_ffn(
            &self.gate,
            &self.up,
            &self.down,
            x,
            out,
            tr,
            ["ffn_gate", "ffn_up", "ffn_swiglu", "ffn_out_dense"],
        );
    }

    /// `t` tokens at once (`xs` and `out` are `t * E`), each row bit-identical to [`Self::token`] (the same matmul/matvec
    /// identity the shared expert relies on).
    pub fn batch(&self, xs: &[f32], t: usize, out: &mut [f32]) {
        let mut g = vec![0f32; t * self.gate.rows];
        let mut u = vec![0f32; t * self.up.rows];
        self.gate.matmul(xs, t, &mut g);
        self.up.matmul(xs, t, &mut u);
        silu_mul(&mut g, &u);
        self.down.matmul(&g, t, out);
    }
}

impl<'a> MoeWeights<'a> {
    /// The routed half of this layer (router and experts; the shared expert is not part of it).
    #[must_use]
    pub fn routed(&self) -> RoutedMoe<'a> {
        RoutedMoe {
            router: self.router,
            gate: self.gate.clone(),
            up: self.up.clone(),
            down: self.down.clone(),
        }
    }
}

/// Receives named intermediates (same names as llama.cpp's graph nodes, without the layer suffix).
pub type MoeTrace<'t> = &'t mut dyn FnMut(&str, &[f32]);

/// `g = swiglu(g, u)` elementwise: with `limit > 1e-6` ggml's `swiglu_clamp` (`min(gate, limit)`, `clamp(up, -limit, limit)`), else
/// the plain SwiGLU.
fn swiglu_apply(g: &mut [f32], u: &[f32], limit: f32) {
    if limit > 1e-6 {
        for (gv, &uv) in g.iter_mut().zip(u) {
            let gate = gv.min(limit);
            let up = uv.clamp(-limit, limit);
            *gv = gate / (1.0 + (-gate).exp()) * up;
        }
    } else {
        silu_mul(g, u);
    }
}

/// `down(swiglu(gate x, up x))` for the `t` rows of `xs`, clamped as [`swiglu_apply`] says; `seq` as in [`Matrix::rows`].
fn swiglu_rows(
    [gate, up, down]: [&Matrix<'_>; 3],
    xs: &[f32],
    t: usize,
    limit: f32,
    seq: bool,
) -> Vec<f32> {
    let mut g = gate.rows(xs, t, seq);
    swiglu_apply(&mut g, &up.rows(xs, t, seq), limit);
    down.rows(&g, t, seq)
}

/// Routed SwiGLU experts and the shared expert beside them, if the layer has one.
pub(crate) struct SharedMoe<'a> {
    pub routed: RoutedMoe<'a>,
    pub shared: Option<DenseFfn<'a>>,
}

impl SharedMoe<'_> {
    /// The routes of the rows of `xs`: `route(row, logits)` is the model's rule.
    pub fn routes(&self, xs: &[f32], mut route: impl FnMut(usize, &[f32]) -> Route) -> Vec<Route> {
        let router = &self.routed.router;
        let logits = router.rows(xs, xs.len() / router.cols, false);
        logits
            .chunks(router.rows)
            .enumerate()
            .map(|(i, lg)| route(i, lg))
            .collect()
    }

    /// The routed sums and the shared expert's outputs for the rows of `xs`, apart; the limits are [`swiglu_apply`]'s.
    pub fn parts(
        &self,
        xs: &[f32],
        routes: &[Route],
        limit: f32,
        shared_limit: f32,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let r = &self.routed;
        let routed = routed_sum(
            xs,
            routes,
            r.router.rows,
            r.router.cols,
            &|ex, x, n, seq| {
                let m = [&r.gate.get(ex), &r.up.get(ex), &r.down.get(ex)];
                swiglu_rows(m, x, n, limit, seq)
            },
        );
        let shared = self.shared.as_ref();
        let shared = shared.map(|s| s.rows(xs, routes.len(), shared_limit));
        (routed, shared)
    }

    /// The sum of [`Self::parts`].
    pub fn sum(&self, xs: &[f32], routes: &[Route], limit: f32, shared_limit: f32) -> Vec<f32> {
        let (mut out, shared) = self.parts(xs, routes, limit, shared_limit);
        for (o, s) in out.iter_mut().zip(shared.unwrap_or_default()) {
            *o += s;
        }
        out
    }
}

fn swiglu_ffn(
    gate: &Matrix,
    up: &Matrix,
    down: &Matrix,
    x: &[f32],
    out: &mut [f32],
    tr: MoeTrace,
    names: [&str; 4],
) {
    let mut g = vec![0f32; gate.rows];
    let mut u = vec![0f32; up.rows];
    gate.matvec(x, &mut g);
    up.matvec(x, &mut u);
    tr(names[0], &g);
    tr(names[1], &u);
    silu_mul(&mut g, &u);
    tr(names[2], &g);
    down.matvec(&g, out);
    tr(names[3], out);
}

/// The router for one token: softmax over the router logits, the `n_used` largest, and their weights. With `norm`, the
/// weights are normalised to sum to one (with a floor on the sum); without it they are the softmax probabilities of the
/// selected experts (llama.cpp `build_moe_ffn` with `norm_w = false`, used by `qwen2moe`). Used by the one-token and
/// batched paths alike, so every caller routes the same way. `tr` receives the logits, the probabilities and the weights.
fn route_traced(
    router: &Matrix,
    x: &[f32],
    n_used: usize,
    norm: bool,
    tr: MoeTrace,
) -> (Vec<usize>, Vec<f32>) {
    let mut probs = vec![0f32; router.rows];
    router.matvec(x, &mut probs);
    tr("ffn_moe_logits", &probs);
    softmax(&mut probs);
    tr("ffn_moe_probs", &probs);
    let sel = top_k(&probs, n_used);
    let (sel, weights) = weigh(&probs, sel, norm, 0.0);
    tr("ffn_moe_weights_norm", &weights);
    (sel, weights)
}

/// One routed expert's SwiGLU intermediates for one token: what [`routed_expert`] traces, kept for the replay.
struct ExpertRun {
    gate: Vec<f32>,
    up: Vec<f32>,
    swiglu: Vec<f32>,
    down: Vec<f32>,
}

/// The experts whose three matrices together are at most this many bytes run one per task (see [`run_experts`]).
const EXPERT_TASK_MAX_BYTES: usize = 8 << 20;

/// The SwiGLU FFN of expert `e` on the calling thread: [`routed_expert`]'s arithmetic with [`Matrix::matvec_seq`].
fn run_expert_seq(r: &RoutedMoe, e: usize, x: &[f32]) -> ExpertRun {
    let (gate, up, down) = (r.gate.get(e), r.up.get(e), r.down.get(e));
    let mut g = vec![0f32; gate.rows];
    let mut u = vec![0f32; up.rows];
    gate.matvec_seq(x, &mut g);
    up.matvec_seq(x, &mut u);
    let gate_out = g.clone();
    silu_mul(&mut g, &u);
    let mut out = vec![0f32; down.rows];
    down.matvec_seq(&g, &mut out);
    ExpertRun {
        gate: gate_out,
        up: u,
        swiglu: g,
        down: out,
    }
}

/// The selected experts' FFNs for one token, in the order of `ids`. Small experts (a few MB: Qwen3-30B, Qwen1.5-MoE,
/// Qwen3.6) run one per rayon task with single-threaded matvecs: the 24 or so parallel regions a token would otherwise
/// open per layer (a matvec each) cost more in wake-ups and stealing than the arithmetic. Big experts (Mixtral) keep the
/// per-matrix parallelism, where one thread per expert would be the bottleneck. Every output value is the same either
/// way (`matvec_seq` is `matvec` without the region).
fn run_experts(r: &RoutedMoe, ids: &[usize], x: &[f32]) -> Vec<ExpertRun> {
    use rayon::prelude::*;
    // a `RoutedMoe` built by hand may have no experts: `gate.get(0)` used to index an empty set
    if ids.is_empty() || r.router.rows == 0 {
        return Vec::new();
    }
    let bytes =
        r.gate.get(0).stored_bytes() + r.up.get(0).stored_bytes() + r.down.get(0).stored_bytes();
    if ids.len() >= 2 && bytes <= EXPERT_TASK_MAX_BYTES {
        return ids.par_iter().map(|&e| run_expert_seq(r, e, x)).collect();
    }
    // the per-matrix path: the matrices parallelise, the trace is replayed from the same intermediates
    ids.iter()
        .map(|&e| {
            let mut run = ExpertRun {
                gate: Vec::new(),
                up: Vec::new(),
                swiglu: Vec::new(),
                down: Vec::new(),
            };
            let mut keep = |name: &str, d: &[f32]| match name {
                "ffn_moe_gate" => run.gate = d.to_vec(),
                "ffn_moe_up" => run.up = d.to_vec(),
                "ffn_moe_swiglu" => run.swiglu = d.to_vec(),
                _ => run.down = d.to_vec(),
            };
            let mut out = vec![0f32; r.down.get(e).rows];
            routed_expert(r, e, x, &mut out, &mut keep);
            run
        })
        .collect()
}

/// Replays an expert's trace calls, in the order [`routed_expert`] makes them.
fn replay(run: &ExpertRun, tr: MoeTrace) {
    tr("ffn_moe_gate", &run.gate);
    tr("ffn_moe_up", &run.up);
    tr("ffn_moe_swiglu", &run.swiglu);
    tr("ffn_moe_down", &run.down);
}

/// Routed expert `e`'s SwiGLU FFN for one token, written to `out` (no weight applied).
fn routed_expert(r: &RoutedMoe, e: usize, x: &[f32], out: &mut [f32], tr: MoeTrace) {
    swiglu_ffn(
        &r.gate.get(e),
        &r.up.get(e),
        &r.down.get(e),
        x,
        out,
        tr,
        [
            "ffn_moe_gate",
            "ffn_moe_up",
            "ffn_moe_swiglu",
            "ffn_moe_down",
        ],
    );
}

/// The shared expert's scalar gate, llama.cpp's `silu(z) / z` form of the sigmoid `1 / (1 + e^-z)`, with the removable
/// singularity at `z == 0` taken as its limit: the quotient alone is `0 / 0` there, so a file whose
/// `ffn_gate_inp_shexp` row and activation are orthogonal (or a zeroed row) would turn the residual stream into NaN.
/// Evaluated as the quotient everywhere else, so the engine stays bit-compatible with llama.cpp's graph on real files.
#[must_use]
pub fn shared_expert_gate(z: f32) -> f32 {
    if z == 0.0 { 0.5 } else { silu(z) / z }
}

/// The shared expert for one token: its SwiGLU FFN written to `out`, and its scalar gate
/// ([`shared_expert_gate`] of `sh_gate_inp . x`), which is returned (the caller applies it, S04-R040).
fn shared_part(w: &MoeWeights, x: &[f32], out: &mut [f32], tr: MoeTrace) -> f32 {
    swiglu_ffn(
        &w.sh_gate,
        &w.sh_up,
        &w.sh_down,
        x,
        out,
        tr,
        ["shexp_gate", "shexp_up", "ffn_swiglu", "ffn_shexp"],
    );
    // llama.cpp: `silu(z) / z` (the batch here is one token, so this is its libm tail path)
    let z = dot(&w.sh_gate_inp, x);
    let gate = shared_expert_gate(z);
    tr("shared_expert_gate_sigmoid", &[gate]);
    gate
}

/// Routed + shared expert output for one token, with the selected experts and their normalised weights for tracing.
pub fn moe_forward(
    w: &MoeWeights,
    x: &[f32],
    n_used: usize,
    out: &mut [f32],
    tr: MoeTrace,
) -> (Vec<usize>, Vec<f32>) {
    moe_forward_with(w, x, n_used, true, out, tr)
}

/// [`moe_forward`] with the router's weight normalisation chosen by `norm` (see [`route_traced`]). `norm = true` is
/// [`moe_forward`] exactly.
pub fn moe_forward_with(
    w: &MoeWeights,
    x: &[f32],
    n_used: usize,
    norm: bool,
    out: &mut [f32],
    tr: MoeTrace,
) -> (Vec<usize>, Vec<f32>) {
    let res = moe_forward_routed_with(&w.routed(), x, n_used, norm, out, &mut *tr);
    // the routed sum alone, before the shared expert is added (trace only; the output is unchanged)
    tr("ffn_moe_routed", out);
    let mut tmp = vec![0f32; out.len()];
    let gate = shared_part(w, x, &mut tmp, &mut *tr);
    for (o, &t) in out.iter_mut().zip(&tmp) {
        *o += t * gate;
    }
    res
}

/// The routed part of [`moe_forward`] for one token (router and experts, no shared expert). `out` is overwritten.
pub fn moe_forward_routed(
    r: &RoutedMoe,
    x: &[f32],
    n_used: usize,
    out: &mut [f32],
    tr: MoeTrace,
) -> (Vec<usize>, Vec<f32>) {
    moe_forward_routed_with(r, x, n_used, true, out, tr)
}

/// [`moe_forward_routed`] with the weight normalisation chosen by `norm` (see [`route_traced`]).
pub fn moe_forward_routed_with(
    r: &RoutedMoe,
    x: &[f32],
    n_used: usize,
    norm: bool,
    out: &mut [f32],
    tr: MoeTrace,
) -> (Vec<usize>, Vec<f32>) {
    let (sel, weights) = route_traced(&r.router, x, n_used, norm, &mut *tr);
    out.iter_mut().for_each(|v| *v = 0.0);
    let runs = run_experts(r, &sel, x);
    for (slot, run) in runs.iter().enumerate() {
        replay(run, &mut *tr);
        for (o, &t) in out.iter_mut().zip(&run.down) {
            if slot == 0 {
                *o = t * weights[slot];
            } else {
                *o += t * weights[slot];
            }
        }
    }
    (sel, weights)
}

/// Batched [`moe_forward`] for `t` tokens (`xs` and `out` are `t * E`). Tokens routed to the same expert share one pass over
/// that expert's weights; each token's result is bit-identical to calling [`moe_forward`] on it alone.
pub fn moe_forward_batch(w: &MoeWeights, xs: &[f32], t: usize, n_used: usize, out: &mut [f32]) {
    moe_forward_batch_probed(w, xs, t, n_used, out, &mut |_, _| {});
}

/// [`moe_forward_batch`] with a probe. `on_pass(expert, rows)` is called once per expert whose weights this call reads,
/// just before the read, with the number of (token, slot) rows that pass computes. Observability for the expert-grouping
/// requirement (S09-R005), not a progress API; the output is the same whatever the probe does.
#[doc(hidden)]
pub fn moe_forward_batch_probed(
    w: &MoeWeights,
    xs: &[f32],
    t: usize,
    n_used: usize,
    out: &mut [f32],
    on_pass: &mut dyn FnMut(usize, usize),
) {
    moe_forward_batch_probed_with(w, xs, t, n_used, true, out, on_pass);
}

/// [`moe_forward_batch_probed`] with the weight normalisation chosen by `norm` (see [`route_traced`]); `norm = true` is
/// [`moe_forward_batch_probed`] exactly.
pub fn moe_forward_batch_probed_with(
    w: &MoeWeights,
    xs: &[f32],
    t: usize,
    n_used: usize,
    norm: bool,
    out: &mut [f32],
    on_pass: &mut dyn FnMut(usize, usize),
) {
    moe_forward_batch_routed_probed_with(&w.routed(), xs, t, n_used, norm, out, on_pass);
    shared_batch_add(w, xs, t, out);
}

/// Routed expert sums with the weight normalisation chosen by `norm` (see [`route_traced`]): `out` is overwritten
/// with every token's routed expert sum (no shared expert). Same grouping and bit-identity as [`moe_forward_batch`];
/// `on_pass` as in [`moe_forward_batch_probed`].
pub fn moe_forward_batch_routed_probed_with(
    r: &RoutedMoe,
    xs: &[f32],
    t: usize,
    n_used: usize,
    norm: bool,
    out: &mut [f32],
    on_pass: &mut dyn FnMut(usize, usize),
) {
    // A public caller can pass any shape: no tokens, no values per token, a row that does not divide evenly, or an
    // `out` shorter than `xs`. Each is a no-op (leaving `out` untouched) rather than a panic from `chunks(0)` or an
    // index past `results`/`out`. The model paths always pass `t * e == xs.len() == out.len()`.
    if t == 0 || xs.is_empty() || !xs.len().is_multiple_of(t) || out.len() < xs.len() {
        return;
    }
    let e = xs.len() / t;
    let routes: Vec<Route> = xs
        .chunks(e)
        .map(|x| route_traced(&r.router, x, n_used, norm, &mut |_, _| {}))
        .collect();
    let sums = routed_sum_grouped(xs, &routes, r.router.rows, e, |ex, x, n| {
        on_pass(ex, n);
        let m = [&r.gate.get(ex), &r.up.get(ex), &r.down.get(ex)];
        swiglu_rows(m, x, n, 0.0, false)
    });
    out[..xs.len()].copy_from_slice(&sums);
}

/// The shared expert of [`moe_forward_batch_probed`]: for all `t` tokens at once, adds its gated output to `out`
/// (accumulated, after the routed part).
fn shared_batch_add(w: &MoeWeights, xs: &[f32], t: usize, out: &mut [f32]) {
    // same public-caller shape guard as `moe_forward_batch_routed_probed_with`
    if t == 0 || xs.is_empty() || !xs.len().is_multiple_of(t) || out.len() < xs.len() {
        return;
    }
    let e = xs.len() / t;
    let mut sg = vec![0f32; t * w.sh_gate.rows];
    let mut su = vec![0f32; t * w.sh_up.rows];
    w.sh_gate.matmul(xs, t, &mut sg);
    w.sh_up.matmul(xs, t, &mut su);
    silu_mul(&mut sg, &su);
    let mut sd = vec![0f32; t * e];
    w.sh_down.matmul(&sg, t, &mut sd);
    for ti in 0..t {
        let o = &mut out[ti * e..(ti + 1) * e];
        let z = dot(&w.sh_gate_inp, &xs[ti * e..(ti + 1) * e]);
        let gate = shared_expert_gate(z);
        for (ov, &v) in o.iter_mut().zip(&sd[ti * e..(ti + 1) * e]) {
            *ov += v * gate;
        }
    }
}

/// Router for one token: the `n_used` selected experts and their normalised weights, computed exactly as
/// [`moe_forward`] does. Lets a caller say which experts a token needs before computing any of them (spec S08-R010).
#[must_use]
pub fn route(w: &MoeWeights, x: &[f32], n_used: usize) -> (Vec<usize>, Vec<f32>) {
    route_traced(&w.router, x, n_used, true, &mut |_, _| {})
}

/// Adds `weight * FFN_e(x)` for one routed expert `e` to `out` (the expert's SwiGLU FFN, no router, no shared expert).
/// `out` is accumulated into, not cleared. The per-expert building block of a placement-partitioned MoE (spec S08-R010).
pub fn expert_ffn_add(w: &MoeWeights, e: usize, x: &[f32], weight: f32, out: &mut [f32]) {
    let mut tmp = vec![0f32; out.len()];
    routed_expert(&w.routed(), e, x, &mut tmp, &mut |_, _| {});
    for (o, &t) in out.iter_mut().zip(&tmp) {
        *o += t * weight;
    }
}

/// Adds the gated shared-expert contribution for one token to `out` (accumulated, not cleared), exactly as
/// [`moe_forward`] adds it (spec S04-R040).
pub fn shared_expert_add(w: &MoeWeights, x: &[f32], out: &mut [f32]) {
    let mut tmp = vec![0f32; out.len()];
    let gate = shared_part(w, x, &mut tmp, &mut |_, _| {});
    for (o, &t) in out.iter_mut().zip(&tmp) {
        *o += t * gate;
    }
}

#[cfg(test)]
mod tests {
    use strata_gguf::GgmlType;

    use super::{
        ExpertSet, Matrix, MoeWeights, shared_batch_add, shared_expert_add, shared_expert_gate,
        sum_slots,
    };

    #[test]
    fn the_first_slot_replaces_and_a_slot_without_a_weight_does_not_count() {
        let runs = [vec![1.0f32, 2.0], vec![10.0, 20.0], vec![99.0, 99.0]];
        // what the output held before is gone
        let mut out = [7f32, f32::NAN];
        sum_slots(&runs, &[0.5, 0.25], &mut out);
        assert_eq!(out, [3.0, 6.0]);
        // a negative zero comes through a single slot: 0 + -0 would lose its sign
        let mut out = [5f32];
        sum_slots(&[vec![-0.0]], &[1.0], &mut out);
        assert_eq!(out[0].to_bits(), (-0f32).to_bits());
    }

    /// A layer whose routed half and shared expert are all zeros, at the shapes the shared paths read: `e = 2`,
    /// shared width 1.
    fn zero_weights() -> MoeWeights<'static> {
        static TWO_COLS: [u8; 8] = [0; 8];
        static ONE_COL: [u8; 4] = [0; 4];
        let matrix = |data: &'static [u8], rows, cols| {
            Matrix::new(data, GgmlType::F32, rows, cols).expect("zero f32 matrix")
        };
        let expert = ExpertSet::new(&ONE_COL, GgmlType::F32, 1, 1, 1).expect("one zero 1x1 expert");
        MoeWeights {
            router: matrix(&TWO_COLS, 1, 2),
            gate: expert.clone(),
            up: expert.clone(),
            down: expert,
            sh_gate: matrix(&TWO_COLS, 1, 2),
            sh_up: matrix(&TWO_COLS, 1, 2),
            sh_down: matrix(&TWO_COLS, 2, 1),
            sh_gate_inp: vec![0.0; 2],
        }
    }

    #[test]
    fn the_shared_gate_at_a_zero_logit_is_the_limit_not_nan() {
        assert_eq!(shared_expert_gate(0.0), 0.5);
        // away from the singularity the quotient is the sigmoid
        for z in [-30.0f32, -1.0, -1e-6, 1e-6, 1.0, 30.0] {
            let want = 1.0 / (1.0 + (-z).exp());
            let got = shared_expert_gate(z);
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                "z={z}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn a_zero_shared_gate_row_still_gives_a_finite_contribution() {
        let w = zero_weights();

        let mut out = vec![7.0f32; 2];
        shared_expert_add(&w, &[1.0, -2.0], &mut out);
        assert_eq!(
            out,
            vec![7.0, 7.0],
            "a zero expert FFN adds nothing, not NaN"
        );

        let mut batch = vec![3.0f32; 2];
        shared_batch_add(&w, &[1.0, -2.0], 1, &mut batch);
        assert_eq!(batch, vec![3.0, 3.0], "the batch path takes the same limit");
    }
}
