//! Mixture-of-experts feed-forward with a gated shared expert (spec S04-R040).

use strata_gguf::{GgmlType, GgufError};

use crate::linear::Matrix;
use crate::ops::{dot, silu, silu_mul, softmax};

pub use strata_reference::routing::top_k;

/// A stack of per-expert matrices stored as one fused 3-D tensor `[cols, rows, n_expert]`.
///
/// A set can also be a row-offset view of a larger stack (see [`ExpertSet::rows_view`]): each expert's block in
/// the buffer keeps its stored row count, and the view reads a contiguous run of rows from inside it.
#[derive(Clone, Copy)]
pub struct ExpertSet<'a> {
    data: &'a [u8],
    ty: GgmlType,
    /// Rows visible through this set.
    rows: usize,
    cols: usize,
    /// Rows stored per expert block in `data`.
    stored_rows: usize,
    /// First stored row of this set inside each expert block.
    row_offset: usize,
    /// Number of experts.
    pub n_expert: usize,
}

impl<'a> ExpertSet<'a> {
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
            data,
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
        (self.row_offset == 0 && self.rows == self.stored_rows).then_some(crate::offload::Stack {
            data: self.data,
            ty: self.ty,
            rows: self.rows,
            cols: self.cols,
            n: self.n_expert,
        })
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
            ..*self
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
        let base = e * self.stored_rows * row_bytes + self.row_offset * row_bytes;
        Matrix::new(
            &self.data[base..base + self.rows * row_bytes],
            self.ty,
            self.rows,
            self.cols,
        )
        .expect("validated in ExpertSet::new")
    }
}

/// Groups each token's selected expert slots by expert. The order is token-major and slot order within a token, the
/// order every batched MoE uses for its per-expert `matmul` (and the one the unbatched path sums in).
pub(crate) fn group_by_expert(sel: &[Vec<usize>], n_expert: usize) -> Vec<Vec<(usize, usize)>> {
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_expert];
    for (ti, s) in sel.iter().enumerate() {
        for (slot, &ex) in s.iter().enumerate() {
            by_expert[ex].push((ti, slot));
        }
    }
    by_expert
}

/// The `width`-wide rows of `xs` named by `(token, slot)` pairs, as one contiguous `items.len() * width` buffer.
pub(crate) fn gather_rows(xs: &[f32], items: &[(usize, usize)], width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(items.len() * width);
    for &(ti, _) in items {
        out.extend_from_slice(&xs[ti * width..(ti + 1) * width]);
    }
    out
}

/// Writes each `width`-wide row of `o` (an `items.len() * width` buffer) back to `results[token][slot]`.
pub(crate) fn scatter_rows(
    results: &mut [Vec<Vec<f32>>],
    items: &[(usize, usize)],
    o: &[f32],
    width: usize,
) {
    for (k, &(ti, slot)) in items.iter().enumerate() {
        results[ti][slot] = o[k * width..(k + 1) * width].to_vec();
    }
}

/// The slot-order weighted sum of per-token expert rows: slot 0 assigns and the rest add, the order the one-token path
/// uses (bit-identical to summing the selected experts in slot order).
pub(crate) fn combine_slots(
    results: &[Vec<Vec<f32>>],
    weights: &[Vec<f32>],
    t: usize,
    width: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; t * width];
    for ti in 0..t {
        let o = &mut out[ti * width..(ti + 1) * width];
        for (slot, run) in results[ti].iter().enumerate() {
            let w = weights[ti][slot];
            for (ov, &v) in o.iter_mut().zip(run) {
                if slot == 0 {
                    *ov = v * w;
                } else {
                    *ov += v * w;
                }
            }
        }
    }
    out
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
#[derive(Clone, Copy)]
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
            gate: self.gate,
            up: self.up,
            down: self.down,
        }
    }
}

/// Receives named intermediates (same names as llama.cpp's graph nodes, without the layer suffix).
pub type MoeTrace<'t> = &'t mut dyn FnMut(&str, &[f32]);

/// A dense SwiGLU FFN (`down(silu(gate x) * (up x))`) on one token: the `DenseFfn` of `bailingmoe3`,
/// `granitehybrid` and `lfm2`, whose copies of this body were identical.
pub(crate) fn swiglu(f: &DenseFfn<'_>, x: &[f32]) -> Vec<f32> {
    let mut g = vec![0f32; f.gate.rows];
    let mut u = vec![0f32; f.up.rows];
    f.gate.matvec(x, &mut g);
    f.up.matvec(x, &mut u);
    silu_mul(&mut g, &u);
    let mut out = vec![0f32; f.down.rows];
    f.down.matvec(&g, &mut out);
    out
}

/// [`swiglu`] for one routed expert on the calling thread: the caller already runs one task per expert, so a parallel
/// region per matrix would cost more than the matrix itself. [`Matrix::matvec_seq`] gives every row the same value as
/// [`Matrix::matvec`], bit for bit.
pub(crate) fn swiglu_seq(
    gate: &Matrix<'_>,
    up: &Matrix<'_>,
    down: &Matrix<'_>,
    x: &[f32],
) -> Vec<f32> {
    let mut g = vec![0f32; gate.rows];
    let mut u = vec![0f32; up.rows];
    gate.matvec_seq(x, &mut g);
    up.matvec_seq(x, &mut u);
    silu_mul(&mut g, &u);
    let mut out = vec![0f32; down.rows];
    down.matvec_seq(&g, &mut out);
    out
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
    let mut weights: Vec<f32> = sel.iter().map(|&e| probs[e]).collect();
    if norm {
        let sum = weights.iter().sum::<f32>().max(6.103_515_6e-5);
        weights.iter_mut().for_each(|v| *v /= sum);
    }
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

/// Adds the contribution of the given experts to `out` (ADR 0018 slice 3, the host fallback): `out` must already hold
/// the experts that ran elsewhere, and this adds `w_i * expert_i(x)` **in the order given**, which is the router's order.
///
/// This is the routed sum of [`moe_forward_routed_with`] split from its routing, so calling it with that function's
/// `(ids, weights)` and an empty `out` reproduces its output bit for bit. The slice-3 caller passes the experts the device
/// did not hold, with the device's own `ffn_out` as `out`.
pub fn experts_contribution(
    r: &RoutedMoe,
    x: &[f32],
    ids: &[usize],
    weights: &[f32],
    out: &mut [f32],
    tr: MoeTrace,
) {
    assert_eq!(ids.len(), weights.len(), "one weight per expert");
    let runs = run_experts(r, ids, x);
    for (run, &w) in runs.iter().zip(weights) {
        replay(run, &mut *tr);
        for (o, &t) in out.iter_mut().zip(&run.down) {
            *o += t * w;
        }
    }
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
    // routing per token
    let mut sel: Vec<Vec<usize>> = Vec::with_capacity(t);
    let mut wts: Vec<Vec<f32>> = Vec::with_capacity(t);
    for x in xs.chunks(e) {
        let (s, wt) = route_traced(&r.router, x, n_used, norm, &mut |_, _| {});
        sel.push(s);
        wts.push(wt);
    }
    // group (token, slot) pairs by expert
    let mut by_expert: Vec<Vec<(usize, usize)>> = vec![Vec::new(); r.router.rows];
    for (ti, s) in sel.iter().enumerate() {
        for (slot, &ex) in s.iter().enumerate() {
            by_expert[ex].push((ti, slot));
        }
    }
    let mut results: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); n_used]; t];
    for (ex, items) in by_expert.iter().enumerate() {
        if items.is_empty() {
            continue;
        }
        let n = items.len();
        on_pass(ex, n);
        let gather = gather_rows(xs, items, e);
        let (gate, up, down) = (r.gate.get(ex), r.up.get(ex), r.down.get(ex));
        let mut g = vec![0f32; n * gate.rows];
        let mut u = vec![0f32; n * up.rows];
        gate.matmul(&gather, n, &mut g);
        up.matmul(&gather, n, &mut u);
        silu_mul(&mut g, &u);
        let mut d = vec![0f32; n * e];
        down.matmul(&g, n, &mut d);
        scatter_rows(&mut results, items, &d, e);
    }
    for ti in 0..t {
        let o = &mut out[ti * e..(ti + 1) * e];
        // `n_used == 0` has no routed sum: `out` is overwritten with zero, not left holding the caller's values
        if results[ti].is_empty() {
            o.fill(0.0);
            continue;
        }
        for (slot, res) in results[ti].iter().enumerate() {
            for (ov, &v) in o.iter_mut().zip(res) {
                if slot == 0 {
                    *ov = v * wts[ti][slot];
                } else {
                    *ov += v * wts[ti][slot];
                }
            }
        }
    }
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
    };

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
            gate: expert,
            up: expert,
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
