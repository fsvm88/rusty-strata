//! The MTP draft layer of `qwen4exp` (spec S06-R010..R014): a one-layer head that predicts the token two positions
//! ahead from the main model's residual streams, with its own dense KV cache.
//!
//! The MTP draft layer: the binder ([`MtpWeights::bind`]), one cell ([`MtpDrafter::cell`]), the front-only catch-up
//! ([`MtpDrafter::front`]), rollback ([`MtpDrafter::truncate`]), and the draft round of S06-R014 as a [`Drafter`]
//! ([`MtpDrafter::propose`]). Drafts only: nothing here changes what a verified decode emits (S06-R001); a wrong MTP is
//! slow, not wrong.

use std::collections::VecDeque;

use strata_gguf::{GgufSet, dequantize_row};

use crate::attention::{AttnShape, KvCache, KvFormat, attend};
use crate::blocks::QkNormRope;
use crate::linear::Matrix;
use crate::model::{ModelError, ensure_finite, experts, matrix};
use crate::model4::{Hc, Hp4, Qwen4Exp, hc_weights};
use crate::moe::{MoeWeights, moe_forward};
use crate::ops::rms_norm_weighted;
use crate::sampler::{philox_uniform, pick_from_distribution, sample_distribution, sample_token};
use crate::speculate::{Draft, DraftAccept, DraftCtx, Drafter, SPEC_CTR_DRAFT};

/// Draft-only options. None of them can change the output of a verified decode (S06-R001).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpOptions {
    /// One RMS per residual stream on the hidden side (upstream's `--mtp-hnorm stream`) instead of one RMS over all
    /// `HC * E` values (the default, S06-R012). Not normative: it only changes drafts.
    pub hnorm_per_stream: bool,
    /// With a draft vocab, compute the draft logits over the subset's gathered output rows (S16-R007's head) instead of
    /// the full head followed by a mask. The proposals are the same; the matvec is smaller.
    pub head_subset: bool,
    /// The adaptive draft length (S06 Part B): each round's window follows the measured per-position
    /// acceptance and the upstream cost model ([`crate::spec_controller::Controller`]); a window that does not beat
    /// plain decoding by 5% drafts nothing. Draft-only: the emitted tokens never change (S06-R001).
    pub adaptive: bool,
    /// The upstream sampled/speculation tuning switches (S06 Part B; `spec_prob.hpp`): draft-only.
    pub tuning: MtpTuning,
}

/// The upstream tuning switches of MTP drafting (`include/strata/core/spec_prob.hpp`, MIT), all draft-only, so a
/// verified decode's text never changes (S06-R001). The defaults disable every switch and are the old behaviour.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpTuning {
    /// `--spec-min-p P`: stop the chain before the first draft whose probability under the draft head is below `P`
    /// (0 = off). Upstream's serial `t_rule`: `T = 1 + the leading drafts with probability >= P`.
    pub min_p: f32,
    /// `STRATA_SPEC_MIN_TEMP=x`: below this request temperature the sampled drafters keep argmax drafts (0 = every
    /// sampled request samples, upstream's default).
    pub min_temp: f32,
    /// `STRATA_SPEC_PROB_GATE=top`: the `min_p` gate reads q's top probability instead of the drawn token's (upstream:
    /// longer windows, kept less often).
    pub prob_gate_top: bool,
    /// `STRATA_SPEC_PROB_DT=x`: the probabilistic drafter chain runs at `x` times the request's temperature (1 = the
    /// request's; any q is valid for rejection sampling, a sharper one may be kept more often).
    pub draft_temp_scale: f32,
}

impl Default for MtpTuning {
    fn default() -> Self {
        Self {
            min_p: 0.0,
            min_temp: 0.0,
            prob_gate_top: false,
            draft_temp_scale: 1.0,
        }
    }
}

impl Default for MtpOptions {
    fn default() -> Self {
        Self {
            hnorm_per_stream: false,
            head_subset: true,
            adaptive: false,
            tuning: MtpTuning::default(),
        }
    }
}

/// Reads a tensor with exactly the dims `dims` as f32 (any stored type the weight dequantiser supports).
fn tensor_f32(set: &GgufSet, name: &str, dims: &[u64]) -> Result<Vec<f32>, ModelError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| ModelError::Tensor(name.to_owned()))?;
    if info.dims != dims {
        return Err(ModelError::Shape {
            name: name.to_owned(),
            expected: dims.to_vec(),
            found: info.dims.clone(),
        });
    }
    let n: usize = dims.iter().product::<u64>() as usize;
    let mut out = vec![0f32; n];
    dequantize_row(info.ty, set.tensor_data(name)?, &mut out)?;
    Ok(out)
}

/// An RMS gamma of the draft file. The file stores the gamma without the `+1` that the main model's converter folds in,
/// so the effective gamma is `1 + stored` (S06-R011).
fn gain(set: &GgufSet, name: &str, len: usize) -> Result<Vec<f32>, ModelError> {
    let mut g = tensor_f32(set, name, &[len as u64])?;
    g.iter_mut().for_each(|v| *v += 1.0);
    Ok(g)
}

/// The cell input projection: the draft file's two `[E, E]` matrices (`fc_embedding`, `fc_hidden`), or the main file's single
/// `nextn.eh_proj` `[2E, E]` that reads `concat(enorm(e), hnorm(h_c))` (llama.cpp's `qwen4exp` MTP block, S06-R030).
enum Fc<'a> {
    Split {
        embedding: Matrix<'a>,
        hidden: Matrix<'a>,
    },
    Joint(Matrix<'a>),
}

/// The draft layer's tensors, bound against the main model's hyper-parameters (S06-R010, R011).
///
/// The three indexer tensors of the file are never read (the upstream dense attention ignores them). Tensor names
/// and dims are the HF names of the draft file with the `mtp.` prefix.
pub struct MtpWeights<'a> {
    fc: Fc<'a>,
    /// The hidden stream is normalised per stream (`hnorm` is `[E, HC]` in the main file's own head, S06-R012 variant).
    per_stream_hnorm: bool,
    gain_embedding: Vec<f32>,
    gain_hidden: Vec<f32>,
    final_hc: Hc<'a>,
    attn_hc: Hc<'a>,
    mlp_hc: Hc<'a>,
    q: Matrix<'a>,
    k: Matrix<'a>,
    v: Matrix<'a>,
    o: Matrix<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    moe: MoeWeights<'a>,
}

impl<'a> MtpWeights<'a> {
    /// Binds the draft file `set` against the main model's `hp`.
    ///
    /// # Errors
    /// [`ModelError::Mtp`] when the architecture is not `qwen4exp-mtp`; [`ModelError::Tensor`] for a missing tensor;
    /// [`ModelError::Shape`] (naming the tensor) for a tensor whose dims differ from the main model's.
    pub fn bind(set: &'a GgufSet, hp: &Hp4) -> Result<Self, ModelError> {
        let arch = set.get_str("general.architecture").unwrap_or_default();
        if arch == "qwen4exp" && nextn_tensor(set, hp).is_some() {
            return Self::bind_nextn(set, hp);
        }
        // S17-R006: a `qwen4exp-mtp` draft file, or a `qwen4exp` model carrying its own `mtp.*` tensors (embedded)
        if arch != "qwen4exp-mtp" && !draft_head_report(set, None).embedded {
            return Err(ModelError::Mtp(format!(
                "architecture {arch:?} is not a draft source (expected \"qwen4exp-mtp\", or \"qwen4exp\" with mtp.* tensors)"
            )));
        }
        let (e, hc, rank) = (hp.n_embd, hp.hc, hp.hc_rank);
        let dh = hc * e;
        let (nh, hd, nkv) = (hp.n_head, hp.head_dim, hp.n_head_kv);
        let (ne, ff, ffs) = (hp.n_expert, hp.n_ff_exp, hp.n_ff_shexp);
        let hyper = |prefix: &str, inject: bool| -> Result<Hc<'a>, ModelError> {
            Ok(Hc {
                norm: gain(set, &format!("{prefix}.hc_norm.weight"), dh)?,
                down: matrix(
                    set,
                    &format!("{prefix}.input_mix_weight_down.weight"),
                    dh,
                    rank,
                )?,
                up: matrix(
                    set,
                    &format!("{prefix}.input_mix_weight_up.weight"),
                    rank,
                    dh,
                )?,
                inject: if inject {
                    Some(matrix(
                        set,
                        &format!("{prefix}.block_inject_weight.weight"),
                        dh,
                        hc,
                    )?)
                } else {
                    None
                },
            })
        };
        let l = "mtp.layers.0";
        let gate_up = experts(set, &format!("{l}.mlp.experts.gate_up_proj"), e, 2 * ff, ne)?;
        Ok(Self {
            fc: Fc::Split {
                embedding: matrix(set, "mtp.fc_embedding.weight", e, e)?,
                hidden: matrix(set, "mtp.fc_hidden.weight", e, e)?,
            },
            per_stream_hnorm: false,
            gain_embedding: gain(set, "mtp.pre_fc_norm_embedding.weight", e)?,
            gain_hidden: gain(set, "mtp.pre_fc_norm_hidden.weight", dh)?,
            final_hc: hyper("mtp.hyper_connection_mixer", false)?,
            attn_hc: hyper(&format!("{l}.attn_hyper_connection"), true)?,
            mlp_hc: hyper(&format!("{l}.mlp_hyper_connection"), true)?,
            q: matrix(set, &format!("{l}.self_attn.q_proj.weight"), e, 2 * hd * nh)?,
            k: matrix(set, &format!("{l}.self_attn.k_proj.weight"), e, hd * nkv)?,
            v: matrix(set, &format!("{l}.self_attn.v_proj.weight"), e, hd * nkv)?,
            o: matrix(set, &format!("{l}.self_attn.o_proj.weight"), hd * nh, e)?,
            q_norm: gain(set, &format!("{l}.self_attn.q_norm.weight"), hd)?,
            k_norm: gain(set, &format!("{l}.self_attn.k_norm.weight"), hd)?,
            moe: MoeWeights {
                router: matrix(set, &format!("{l}.mlp.gate.weight"), e, ne)?,
                gate: gate_up.rows_view(0, ff),
                up: gate_up.rows_view(ff, ff),
                down: experts(set, &format!("{l}.mlp.experts.down_proj"), ff, e, ne)?,
                sh_gate: matrix(
                    set,
                    &format!("{l}.mlp.shared_expert.gate_proj.weight"),
                    e,
                    ffs,
                )?,
                sh_up: matrix(
                    set,
                    &format!("{l}.mlp.shared_expert.up_proj.weight"),
                    e,
                    ffs,
                )?,
                sh_down: matrix(
                    set,
                    &format!("{l}.mlp.shared_expert.down_proj.weight"),
                    ffs,
                    e,
                )?,
                sh_gate_inp: tensor_f32(
                    set,
                    &format!("{l}.mlp.shared_expert_gate.weight"),
                    &[e as u64, 1],
                )?,
            },
        })
    }
}

impl<'a> MtpWeights<'a> {
    /// Binds the MTP block of the main file itself (`blk.{n_layer}.*`, llama.cpp's `qwen4exp` layout, S06-R030): one full
    /// attention layer plus MoE with hyper-connections, the `nextn.eh_proj` input projection over `concat(enorm(e), hnorm(h_c))`
    /// and the `nextn.hc_head_*` final mixer. Every norm gain is stored folded (no `+1`, unlike the HF draft file).
    fn bind_nextn(set: &'a GgufSet, hp: &Hp4) -> Result<Self, ModelError> {
        let (e, hc, rank) = (hp.n_embd, hp.hc, hp.hc_rank);
        let dh = hc * e;
        let (nh, hd, nkv) = (hp.n_head, hp.head_dim, hp.n_head_kv);
        let (ne, ff, ffs) = (hp.n_expert, hp.n_ff_exp, hp.n_ff_shexp);
        let il = hp.n_layer;
        let t = |s: &str| format!("blk.{il}.{s}");
        let plain = |name: &str, len: usize| tensor_f32(set, name, &[len as u64]);
        Ok(Self {
            fc: Fc::Joint(matrix(set, &t("nextn.eh_proj.weight"), 2 * e, e)?),
            per_stream_hnorm: true,
            gain_embedding: plain(&t("nextn.enorm.weight"), e)?,
            gain_hidden: plain(&t("nextn.hnorm.weight"), dh)?,
            final_hc: hc_weights(set, &t("nextn.hc_head"), dh, rank, hc, false)?,
            attn_hc: hc_weights(set, &t("hc_attn"), dh, rank, hc, true)?,
            mlp_hc: hc_weights(set, &t("hc_ffn"), dh, rank, hc, true)?,
            q: matrix(set, &t("attn_q.weight"), e, 2 * hd * nh)?,
            k: matrix(set, &t("attn_k.weight"), e, hd * nkv)?,
            v: matrix(set, &t("attn_v.weight"), e, hd * nkv)?,
            o: matrix(set, &t("attn_output.weight"), hd * nh, e)?,
            q_norm: plain(&t("attn_q_norm.weight"), hd)?,
            k_norm: plain(&t("attn_k_norm.weight"), hd)?,
            moe: MoeWeights {
                router: matrix(set, &t("ffn_gate_inp.weight"), e, ne)?,
                gate: experts(set, &t("ffn_gate_exps.weight"), e, ff, ne)?,
                up: experts(set, &t("ffn_up_exps.weight"), e, ff, ne)?,
                down: experts(set, &t("ffn_down_exps.weight"), ff, e, ne)?,
                sh_gate: matrix(set, &t("ffn_gate_shexp.weight"), e, ffs)?,
                sh_up: matrix(set, &t("ffn_up_shexp.weight"), e, ffs)?,
                sh_down: matrix(set, &t("ffn_down_shexp.weight"), ffs, e)?,
                sh_gate_inp: plain(&t("ffn_gate_inp_shexp.weight"), e)?,
            },
        })
    }
}

/// The name of the main file's own MTP input projection, when it carries the block (`blk.{n_layer}.nextn.eh_proj.weight`).
fn nextn_tensor(set: &GgufSet, hp: &Hp4) -> Option<String> {
    let name = format!("blk.{}.nextn.eh_proj.weight", hp.n_layer);
    set.tensor_info(&name).map(|_| name)
}

/// The output of one cell.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpCell {
    /// The layer's output residual, `HC * E` values (the input of the next chained cell, S06-R014).
    pub residual: Vec<f32>,
    /// Draft logits over the main vocabulary (greedy draft = argmax, S06-R014).
    pub logits: Vec<f32>,
}

/// Where the draft head comes from for a model (S17-R006): the MTP layer only where the GGUF carries one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftHeadReport {
    /// The main GGUF is `qwen4exp` and has `mtp.*` tensors of its own.
    pub embedded: bool,
    /// A sibling draft file (`general.architecture == "qwen4exp-mtp"`) was given for a `qwen4exp` model.
    pub sibling: bool,
}

impl DraftHeadReport {
    /// Whether MTP drafting is possible at all. Without it, drafting is prompt lookup only (S17-R006).
    #[must_use]
    pub fn available(self) -> bool {
        self.embedded || self.sibling
    }
}

/// Reports whether `main` carries a draft head (S17-R006): tensors named `mtp.*` in a `qwen4exp` GGUF, or a sibling
/// draft file for a `qwen4exp` model. Any other architecture has no draft head here. Binding (S06-R010) still checks
/// the shapes of a head that is reported.
#[must_use]
pub fn draft_head_report(main: &GgufSet, sibling: Option<&GgufSet>) -> DraftHeadReport {
    let qwen4 = main.get_str("general.architecture") == Some("qwen4exp");
    let embedded = qwen4
        && main
            .tensor_names()
            .any(|n| n.starts_with("mtp.") || n.ends_with(".nextn.eh_proj.weight"));
    let sibling =
        qwen4 && sibling.is_some_and(|s| s.get_str("general.architecture") == Some("qwen4exp-mtp"));
    DraftHeadReport { embedded, sibling }
}

/// Counters of the draft rounds, for diagnostics and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpStats {
    /// Verify windows reported through [`Drafter::on_round`].
    pub rounds: usize,
    /// Drafts returned by [`Drafter::propose`], before the decode loop cuts them to the tokens still wanted.
    pub proposed: usize,
    /// Drafts the decode loop kept (the sum of the `accepted` arguments of `on_round`).
    pub accepted: usize,
    /// Wall time spent in the draft work, nanoseconds: the front-only catch-up (run as residual rows arrive, see
    /// [`MtpDrafter::expect_prompt`], and again in each round), the chain, and the cache trim. Not the verify
    /// window's time.
    pub draft_ns: u64,
    /// High-water mark of residual rows held by the drafter (rows received but not yet written to the cache), measured
    /// right after each row is received and before it is drained. With the prompt known up front (S06-R017) this is 1.
    pub peak_rows: usize,
}

/// The draft head's gathered output rows for a draft-vocab subset (S16-R007): the main output matrix's rows for the
/// subset ids, in that order, so the draft logits are computed over the subset only. `ids[i]` is the global id of row
/// `i`; `cell_body` scatters the subset logits into a full-vocab vector (the rest `-inf`) for the sampler, which keeps
/// the same proposals as the masked full head. The rows are gathered once per engine and shared (`Arc`), so a server
/// does not copy them per request.
#[derive(Debug)]
pub struct MtpSubsetHead {
    ids: Vec<u32>,
    data: Vec<u8>,
    ty: strata_gguf::GgmlType,
    cols: usize,
}

impl MtpSubsetHead {
    /// Gathers the rows of `main`'s output matrix for `ids` (global token ids, in the subset's order). `None` when
    /// `ids` is empty or an id is outside the vocabulary.
    #[must_use]
    pub fn from_model(main: &Qwen4Exp<'_>, ids: &[u32]) -> Option<Self> {
        if ids.is_empty() {
            return None;
        }
        // One gathered row per *distinct* id: a 4 MB asset of repeated ids used to request one full head row per
        // entry (gigabytes for a Q6_K head) on the first MTP request. Distinct ids are bounded by the vocabulary.
        let mut seen = std::collections::HashSet::with_capacity(ids.len().min(main.hp.n_vocab));
        let mut rows: Vec<usize> = Vec::with_capacity(ids.len().min(main.hp.n_vocab));
        let mut kept: Vec<u32> = Vec::with_capacity(rows.capacity());
        for &id in ids {
            let row = id as usize;
            if row >= main.hp.n_vocab {
                return None;
            }
            if seen.insert(row) {
                rows.push(row);
                kept.push(id);
            }
        }
        let (data, ty) = main.output.gather_rows(&rows)?;
        Some(Self {
            ids: kept,
            data,
            ty,
            cols: main.hp.n_embd,
        })
    }

    /// Rows (subset tokens) gathered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether no row was gathered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The subset's global ids, in row order.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// `out[i] = dot(row i, x)` over the gathered rows.
    #[allow(
        clippy::expect_used,
        reason = "the gathered rows keep every row byte length (ADR 0040)"
    )]
    pub(crate) fn matvec(&self, x: &[f32], out: &mut [f32]) {
        let w = Matrix::new(&self.data, self.ty, self.ids.len(), self.cols)
            .expect("the gathered rows keep every row's byte length");
        w.matvec(x, out);
    }
}

/// The draft layer bound to a loaded main model, with its KV cache of one cell per position.
///
/// Cell `c` pairs the main residual `R_c` with the token at `c + 1` and has RoPE position `c` (S06-R014). Cells are
/// appended strictly in order: a cell at position `p` needs exactly `p` cells before it.
///
/// As a [`Drafter`] (S06-R016) it keeps the committed tokens and the residual rows the decode loop reports, and in
/// [`Drafter::propose`] it brings the cache up to the committed context, computes the draft chain, and drops the
/// chain's cells again, so the cache only ever holds cells whose inputs were committed (S06-R017). A gap between the
/// tokens and the residual rows (a decoder that returns no residuals, or any model error) turns the drafter off for
/// good: it then proposes nothing and asks for no residuals.
///
/// With the prompt given to [`Self::expect_prompt`] before its residual rows arrive (S06-R017, memory), each row is
/// written to the cache as soon as its next token is known, so a prefill chunk's rows are held only until the chunk is
/// processed and at most one row is held at a time. Without it the rows wait until the first round, as before.
pub struct MtpDrafter<'m, 'a> {
    main: &'m Qwen4Exp<'a>,
    w: MtpWeights<'a>,
    opts: MtpOptions,
    cache: KvCache,
    cells: usize,
    /// Known tokens, in order: the prompt (from [`Self::expect_prompt`]) and then the committed tokens (fed through
    /// [`Drafter::observe`]).
    tokens: Vec<u32>,
    /// Prompt tokens (the start of `tokens`) that the decode loop has not yet passed to [`Drafter::observe`]: each
    /// such call checks the token against the prompt instead of adding it again.
    prompt_left: usize,
    /// Residual rows reported but not yet in the cache; the first one is the row of position `cells`.
    pending: VecDeque<Vec<f32>>,
    broken: bool,
    stats: MtpStats,
    /// The draft head's allowed token subset (S16-R007's asset): logits outside it are masked to minus infinity before
    /// the argmax or the sampler, so every proposal is one of the asset's ids. `None` allows the whole vocabulary.
    draft_mask: Option<Vec<bool>>,
    /// The gathered subset head, when the asset is loaded and `opts.head_subset` (the speed path).
    subset_head: Option<std::sync::Arc<MtpSubsetHead>>,
    /// The adaptive window controller (S06 Part B), when `opts.adaptive`.
    controller: Option<crate::spec_controller::Controller>,
    /// The window the last round actually drafted (for the controller's observation).
    last_window: usize,
}

/// The probability of `token` under the draft head's softmax over `logits` (the `--spec-min-p` gate's measure;
/// upstream's `row_top_prob`). Masked-out (`-inf`) ids and NaN add nothing; a token that is not finite has probability 0.
fn draft_prob(logits: &[f32], token: u32) -> f32 {
    let max = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return 0.0;
    }
    let sum: f64 = logits
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| (f64::from(v) - f64::from(max)).exp())
        .sum();
    let l = logits
        .get(token as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    if !l.is_finite() || sum <= 0.0 {
        0.0
    } else {
        ((f64::from(l) - f64::from(max)).exp() / sum) as f32
    }
}

/// The probabilistic drafter chain's sampling parameters: the request's with `STRATA_SPEC_PROB_DT`'s scale on the
/// temperature (a non-positive scale means 1, upstream's fallback).
fn draft_sampling_params(
    sampling: &crate::sampler::SamplerParams,
    scale: f32,
) -> crate::sampler::SamplerParams {
    let mut sp = *sampling;
    sp.temperature *= if scale > 0.0 { scale } else { 1.0 };
    sp
}

/// Index of the largest value; the lowest index wins a tie (S06-R014, `[UNVERIFIED]` against upstream's kernel).
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

impl Drafter for MtpDrafter<'_, '_> {
    fn can_overlap(&self) -> bool {
        true
    }

    fn observe(&mut self, token: u32) {
        if self.prompt_left > 0 {
            // a prompt token given by `expect_prompt`: confirm it, do not add it again
            let at = self.tokens.len() - self.prompt_left;
            if self.tokens[at] != token {
                self.broken = true;
            }
            self.prompt_left -= 1;
        } else {
            self.tokens.push(token);
        }
    }

    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        self.propose_detailed(max_draft, None)
            .into_iter()
            .map(|d| d.token)
            .collect()
    }

    fn propose_detailed(&mut self, max_draft: usize, ctx: Option<&DraftCtx<'_>>) -> Vec<Draft> {
        // a command-line value is not range-checked before it reaches the drafter; the chain is bounded here
        let max_draft = max_draft.min(crate::speculate::MAX_DRAFT);
        if self.broken || max_draft == 0 {
            return Vec::new();
        }
        let started = std::time::Instant::now();
        let result = self.round(max_draft, ctx);
        let spent = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.stats.draft_ns = self.stats.draft_ns.saturating_add(spent);
        match result {
            Ok(drafts) => {
                self.stats.proposed += drafts.len();
                drafts
            }
            Err(_) => {
                self.broken = true;
                Vec::new()
            }
        }
    }

    fn on_round(&mut self, accepted: usize, _committed: &[u32]) {
        self.stats.rounds += 1;
        self.stats.accepted += accepted;
        if let Some(c) = &mut self.controller {
            c.observe(self.last_window, accepted);
        }
    }

    fn wants_residuals(&self) -> bool {
        !self.broken
    }

    fn observe_residuals(&mut self, rows: &[f32]) {
        let len = self.row_len();
        if self.broken {
            return;
        }
        if rows.is_empty() || !rows.len().is_multiple_of(len) {
            self.broken = true;
            return;
        }
        for row in rows.chunks_exact(len) {
            self.pending.push_back(row.to_vec());
            self.stats.peak_rows = self.stats.peak_rows.max(self.pending.len());
            if self.catch_up().is_err() {
                self.broken = true;
                return;
            }
        }
    }
}

impl<'m, 'a> MtpDrafter<'m, 'a> {
    /// Binds the draft source `mtp` to the main model `main`: a `qwen4exp-mtp` draft file, or a `qwen4exp` model whose
    /// own GGUF carries the `mtp.*` tensors (S17-R006). The draft borrows the main model's token embedding and output
    /// head; it copies none of them.
    ///
    /// # Errors
    /// As [`MtpWeights::bind`].
    pub fn load(mtp: &'a GgufSet, main: &'m Qwen4Exp<'a>) -> Result<Self, ModelError> {
        Ok(Self {
            main,
            w: MtpWeights::bind(mtp, &main.hp)?,
            opts: MtpOptions::default(),
            cache: KvCache::new(KvFormat::F32),
            cells: 0,
            tokens: Vec::new(),
            prompt_left: 0,
            pending: VecDeque::new(),
            broken: false,
            stats: MtpStats::default(),
            draft_mask: None,
            subset_head: None,
            controller: None,
            last_window: 0,
        })
    }

    /// Gives the drafter the whole prompt before its residual rows arrive (S06-R017, memory): `prompt` must be the
    /// tokens the decode loop will feed, and the decode loop must observe each of them once, in order (it does when
    /// it is given the same prompt). Call it on a fresh drafter only.
    ///
    /// # Errors
    /// [`ModelError::Mtp`] when the drafter already has tokens, cells or rows.
    pub fn expect_prompt(&mut self, prompt: &[u32]) -> Result<(), ModelError> {
        if !self.tokens.is_empty() || self.cells != 0 || !self.pending.is_empty() {
            return Err(ModelError::Mtp(
                "expect_prompt needs a fresh drafter (no tokens, cells or residual rows yet)"
                    .into(),
            ));
        }
        self.tokens = prompt.to_vec();
        self.prompt_left = prompt.len();
        Ok(())
    }

    /// Counters of the draft rounds so far.
    #[must_use]
    pub fn stats(&self) -> MtpStats {
        self.stats
    }

    /// Whether the drafter is still proposing (false after a gap or a model error, for the rest of the request).
    #[must_use]
    pub fn active(&self) -> bool {
        !self.broken
    }

    /// The stored K and V of every cell, as f32 (diagnostics: S06-R017 compares them bit for bit).
    #[doc(hidden)]
    #[must_use]
    pub fn cache_values(&self) -> (Vec<f32>, Vec<f32>) {
        (self.cache.k.to_f32(), self.cache.v.to_f32())
    }

    /// Replaces the draft-only options.
    #[must_use]
    pub fn with_options(mut self, opts: MtpOptions) -> Self {
        self.opts = opts;
        self.controller = opts
            .adaptive
            .then(crate::spec_controller::Controller::default);
        self
    }

    /// Restricts the draft head to the token subset `ids` (S16-R007's `draft_vocab.bin`): a draft is picked only from
    /// these ids, all other logits masking to minus infinity. Ids outside the vocabulary are ignored; an empty (or
    /// entirely out-of-range) subset leaves the full vocabulary in place, so a bad asset cannot make the drafter mute.
    #[must_use]
    pub fn with_draft_vocab(mut self, ids: &[u32]) -> Self {
        let vocab = self.main.hp.n_vocab;
        let mut mask = vec![false; vocab];
        let mut any = false;
        for &id in ids {
            if let Some(slot) = mask.get_mut(id as usize) {
                *slot = true;
                any = true;
            }
        }
        if any {
            self.draft_mask = Some(mask);
            if self.opts.head_subset
                && let Some(head) = MtpSubsetHead::from_model(self.main, ids)
            {
                self.subset_head = Some(std::sync::Arc::new(head));
            }
        }
        self
    }

    /// Uses an already gathered subset head (S16-R007), e.g. one cached by the engine so its rows are not copied per
    /// request. The drafter masks every other logit; the proposals are the same as [`Self::with_draft_vocab`]'s.
    #[must_use]
    pub fn with_subset_head(mut self, head: std::sync::Arc<MtpSubsetHead>) -> Self {
        let vocab = self.main.hp.n_vocab;
        let mut mask = vec![false; vocab];
        for &id in head.ids() {
            if let Some(slot) = mask.get_mut(id as usize) {
                *slot = true;
            }
        }
        self.draft_mask = Some(mask);
        self.subset_head = Some(head);
        self
    }

    /// Cells currently in the cache.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// Drops cells `cells..` (rollback after rejected drafts, S06-R017). A no-op when `cells` is not smaller than the
    /// current count.
    pub fn truncate(&mut self, cells: usize) {
        if cells < self.cells {
            self.cache.truncate(cells * self.kv_width(), 0);
            self.cells = cells;
        }
    }

    /// Appends the K/V of cell `pos` without computing the rest of the layer (the catch-up of S06-R014, and prefill).
    ///
    /// # Errors
    /// [`ModelError::Mtp`] when `pos` is not the current cell count or the inputs have the wrong size;
    /// [`ModelError::BadToken`]; [`ModelError::NonFinite`].
    pub fn front(&mut self, pos: u32, residual: &[f32], next_token: u32) -> Result<(), ModelError> {
        self.check_position(pos)?;
        let r = self.prepare(residual, next_token)?;
        let (cur, _) = self.main.hc_mix(&self.w.attn_hc, &r);
        let (k, v) = self.kv(&cur, pos);
        let hd = self.main.hp.head_dim;
        self.cache.k.push(&k, hd);
        self.cache.v.push(&v, hd);
        self.cells += 1;
        Ok(())
    }

    /// Computes cell `pos` from the main residual `residual` (`HC * E` values) and the token at `pos + 1`: appends its
    /// K/V and returns the output residual and the draft logits.
    ///
    /// # Errors
    /// As [`Self::front`]. On error the cache is left as it was before the call.
    pub fn cell(
        &mut self,
        pos: u32,
        residual: &[f32],
        next_token: u32,
    ) -> Result<MtpCell, ModelError> {
        self.check_position(pos)?;
        let r = self.prepare(residual, next_token)?;
        let before = self.cells * self.kv_width();
        match self.cell_body(pos, r) {
            Ok(out) => {
                self.cells += 1;
                Ok(out)
            }
            Err(err) => {
                self.cache.truncate(before, 0);
                Err(err)
            }
        }
    }

    fn check_position(&self, pos: u32) -> Result<(), ModelError> {
        if pos as usize == self.cells {
            Ok(())
        } else {
            Err(ModelError::Mtp(format!(
                "cell at position {pos} requested with {} cells cached (cells are appended in order; truncate first)",
                self.cells
            )))
        }
    }

    /// Stored values per cell on each side of the cache.
    fn kv_width(&self) -> usize {
        self.main.hp.head_dim * self.main.hp.n_head_kv
    }

    /// Residual values per position (`HC * E`).
    #[must_use]
    pub fn row_len(&self) -> usize {
        self.main.hp.hc * self.main.hp.n_embd
    }

    /// Writes every pending row whose next token is known (rows at positions `cells` with `cells + 1 < tokens.len()`)
    /// to the cache, front-only (S06-R014 step 2). The row at `tokens.len() - 1` stays pending: its next token is not
    /// known yet, and the first round computes it as the full cell.
    ///
    /// A round needs the row of its last full cell (position `n - 2`) still pending. The decode loop always observes
    /// the sampled token between the last rows and a round, so `n - 2 >= tokens.len() - 2` holds there. A caller that
    /// reports rows after all tokens and then proposes at once makes the round fail (the drafter breaks: no drafts,
    /// output unchanged), it does not corrupt the cache.
    fn catch_up(&mut self) -> Result<(), ModelError> {
        let started = std::time::Instant::now();
        let mut result = Ok(());
        while self.cells + 1 < self.tokens.len() {
            let Some(row) = self.pending.pop_front() else {
                break;
            };
            let next = self.tokens[self.cells + 1];
            if let Err(err) = self.front(self.cells as u32, &row, next) {
                result = Err(err);
                break;
            }
        }
        let spent = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.stats.draft_ns = self.stats.draft_ns.saturating_add(spent);
        result
    }

    fn take_row(&mut self) -> Result<Vec<f32>, ModelError> {
        self.pending.pop_front().ok_or_else(|| {
            ModelError::Mtp(
                "no residual row for the next cell (the decode loop reported too few)".into(),
            )
        })
    }

    /// One draft round (S06-R014) over the committed context: `tokens` ends with the token about to be sampled
    /// (`next`, at position `n - 1`). Residual rows for positions `0..n-1` are pending or already cached. With a
    /// context (S06-R020/R021) each chain step is sampled with the target's chain instead of the argmax.
    fn round(
        &mut self,
        max_draft: usize,
        ctx: Option<&DraftCtx<'_>>,
    ) -> Result<Vec<Draft>, ModelError> {
        let n = self.tokens.len();
        if n < 2 {
            return Ok(Vec::new());
        }
        if self.cells + self.pending.len() != n - 1 {
            return Err(ModelError::Mtp(format!(
                "{} cells and {} residual rows for {n} committed tokens (rows must cover positions 0..{})",
                self.cells,
                self.pending.len(),
                n - 1
            )));
        }
        // front-only catch-up of positions below n - 2: their inputs (row, token) are committed (S06-R014 step 2)
        while self.cells + 2 < n {
            let row = self.take_row()?;
            let next = self.tokens[self.cells + 1];
            self.front(self.cells as u32, &row, next)?;
        }
        // the adaptive window (S06 Part B): the controller may choose fewer drafts, or none
        let window = match &self.controller {
            Some(c) => c.choose(max_draft),
            None => max_draft,
        };
        self.last_window = window;
        if window == 0 {
            return Ok(Vec::new());
        }
        let max_draft = window;
        // full cell at n - 2: the real residual and the token at n - 1; its output is draft 0 (step 3)
        let row = self.take_row()?;
        let first = self.cell(self.cells as u32, &row, self.tokens[n - 1])?;
        let mut carry = first.residual;
        // the chain's own earlier drafts, in order: the penalty history the verify rows of the next window will
        // count over (coupled_draft.hpp's ring: the verify row of draft j sees the committed tokens plus drafts 0..j)
        let mut prior: Vec<u32> = Vec::with_capacity(max_draft);
        let mut drafts: Vec<Draft> = Vec::with_capacity(max_draft);
        // `--spec-min-p` (upstream's serial `t_rule`): keep the leading drafts whose probability under the draft head
        // is at least min_p; the first one below it ends the chain (that draft is not verified either)
        let min_p = self.opts.tuning.min_p;
        let (first_draft, first_prob) = self.sample_step(&first.logits, &prior, 0, ctx)?;
        if min_p > 0.0 && first_prob < min_p {
            self.truncate(n - 1);
            self.last_window = 0;
            return Ok(Vec::new());
        }
        prior.push(first_draft.token);
        drafts.push(first_draft);
        // chain (step 4): each cell takes the previous layer output and the previous draft
        while drafts.len() < max_draft {
            let token = prior[prior.len() - 1];
            let out = self.cell(self.cells as u32, &carry, token)?;
            let (draft, prob) = self.sample_step(&out.logits, &prior, drafts.len(), ctx)?;
            if min_p > 0.0 && prob < min_p {
                break;
            }
            prior.push(draft.token);
            drafts.push(draft);
            carry = out.residual;
        }
        // the chain's cells were computed from draft tokens: drop them (S06-R017)
        self.truncate(n - 1);
        // the controller must learn from the drafts that were actually made: a chain cut by `min_p` would otherwise
        // report the chosen window and count the missing drafts as rejections
        self.last_window = drafts.len();
        Ok(drafts)
    }

    /// Samples one chain step (S06-R020/R021): without a context, greedy, or under `Exact`, the argmax point mass of
    /// S06-R014; under `Coupled`, the target's own chain drawn with the same uniform the verify row will use (the row
    /// is `ctx.first_row + j`, exactly the draw the decode loop takes for that row, gumbel included); under `Prob`,
    /// the step's q list — the same chain over the draft head's logits — sampled with the drafter's own stream
    /// (`| SPEC_CTR_DRAFT`) and exposed on the [`Draft`]. The penalty window is the committed tokens plus this
    /// chain's earlier drafts: exactly what the verify row of draft `j` will count over.
    fn sample_step(
        &self,
        logits: &[f32],
        prior: &[u32],
        j: usize,
        ctx: Option<&DraftCtx<'_>>,
    ) -> Result<(Draft, f32), ModelError> {
        // the draft-vocab subset (S16-R007): everything outside it masks to minus infinity before every pick
        let masked: Vec<f32>;
        let logits = match &self.draft_mask {
            Some(mask) => {
                masked = logits
                    .iter()
                    .zip(mask)
                    .map(|(l, ok)| if *ok { *l } else { f32::NEG_INFINITY })
                    .collect();
                &masked[..]
            }
            None => logits,
        };
        // a point-mass draft, with the probability of its token under the draft head: the `--spec-min-p` gate
        let point = |token: u32| {
            let p = draft_prob(logits, token);
            (Draft::point(token), p)
        };
        // the drafter's own argmax: no context, greedy, exact match, or below STRATA_SPEC_MIN_TEMP (S06 Part B)
        let Some(ctx) = ctx else {
            return Ok(point(argmax(logits)));
        };
        if ctx.sampling.temperature <= 0.0
            || ctx.accept == DraftAccept::Exact
            || ctx.sampling.temperature < self.opts.tuning.min_temp
        {
            return Ok(point(argmax(logits)));
        }
        let mut hist: Vec<i32> = self.tokens.iter().map(|&t| t as i32).collect();
        hist.extend(prior.iter().map(|&t| t as i32));
        let row = ctx.first_row + j as u64;
        let sampler = |e: crate::sampler::SamplerError| ModelError::Mtp(format!("sampler: {e}"));
        match ctx.accept {
            DraftAccept::Coupled => {
                let token = sample_token(logits, &hist, ctx.sampling, row).map_err(sampler)?;
                // q = p here (the coupled drafter samples with the request's own chain): its probability under that
                // chain is the gate's measure
                let (ids, ex) =
                    sample_distribution(logits, &hist, ctx.sampling).map_err(sampler)?;
                let prob = ids
                    .iter()
                    .position(|&t| t == token)
                    .map_or(0.0, |i| ex[i] as f32);
                Ok((Draft::point(token), prob))
            }
            DraftAccept::Prob => {
                // STRATA_SPEC_PROB_DT: the drafter chain runs at a scaled temperature (upstream: any q is valid)
                let sp = draft_sampling_params(ctx.sampling, self.opts.tuning.draft_temp_scale);
                let (ids, ex) = sample_distribution(logits, &hist, &sp).map_err(sampler)?;
                let draw = ctx.sampling.counter.wrapping_add(row) | SPEC_CTR_DRAFT;
                let u = f64::from(philox_uniform(ctx.sampling.seed, draw));
                let token = pick_from_distribution(&ids, &ex, u);
                // STRATA_SPEC_PROB_GATE=top: q's top probability instead of the drawn token's
                let at = ids.iter().position(|&t| t == token).unwrap_or(0);
                let prob = if self.opts.tuning.prob_gate_top {
                    ex.first().copied().unwrap_or(0.0) as f32
                } else {
                    ex[at] as f32
                };
                Ok((
                    Draft {
                        token,
                        q: Some(ids.into_iter().zip(ex).collect()),
                    },
                    prob,
                ))
            }
            DraftAccept::Exact => Ok(point(argmax(logits))),
        }
    }

    /// Cell input `R'` (S06-R012): `R'_c = fc_hidden(hn_c) + fc_embedding(en)` for every stream `c`.
    fn prepare(&self, residual: &[f32], next_token: u32) -> Result<Vec<f32>, ModelError> {
        let hp = &self.main.hp;
        let (e, hc) = (hp.n_embd, hp.hc);
        let dh = hc * e;
        if residual.len() != dh {
            return Err(ModelError::Mtp(format!(
                "residual has {} values, expected {dh} (HC * E)",
                residual.len()
            )));
        }
        if next_token as usize >= hp.n_vocab {
            return Err(ModelError::BadToken(next_token));
        }
        ensure_finite(residual, hp.n_layer, "MTP residual input")?;
        let mut emb = vec![0f32; e];
        self.main.tok_embd.row_into(next_token as usize, &mut emb);
        let mut en = vec![0f32; e];
        rms_norm_weighted(&emb, &self.w.gain_embedding, hp.eps, &mut en);
        let mut hn = vec![0f32; dh];
        if self.opts.hnorm_per_stream || self.w.per_stream_hnorm {
            for c in 0..hc {
                rms_norm_weighted(
                    &residual[c * e..(c + 1) * e],
                    &self.w.gain_hidden[c * e..(c + 1) * e],
                    hp.eps,
                    &mut hn[c * e..(c + 1) * e],
                );
            }
        } else {
            rms_norm_weighted(residual, &self.w.gain_hidden, hp.eps, &mut hn);
        }
        let mut out = vec![0f32; dh];
        match &self.w.fc {
            Fc::Split { embedding, hidden } => {
                let mut e_vec = vec![0f32; e];
                embedding.matvec(&en, &mut e_vec);
                for c in 0..hc {
                    hidden.matvec(&hn[c * e..(c + 1) * e], &mut out[c * e..(c + 1) * e]);
                }
                for stream in out.chunks_exact_mut(e) {
                    for (o, &ev) in stream.iter_mut().zip(&e_vec) {
                        *o += ev;
                    }
                }
            }
            Fc::Joint(eh) => {
                // llama.cpp: eh_proj over concat(enorm(e), hnorm(h_c)) for every stream c
                let mut cat = vec![0f32; 2 * e];
                cat[..e].copy_from_slice(&en);
                for c in 0..hc {
                    cat[e..].copy_from_slice(&hn[c * e..(c + 1) * e]);
                    eh.matvec(&cat, &mut out[c * e..(c + 1) * e]);
                }
            }
        }
        Ok(out)
    }

    /// The draft layer's query/key normalisation and rotation (the same gated attention as the main layers, S04-R020).
    fn qk(&self) -> QkNormRope<'_> {
        let hp = &self.main.hp;
        QkNormRope {
            head_dim: hp.head_dim,
            n_head: hp.n_head,
            n_kv_head: hp.n_head_kv,
            q_norm: &self.w.q_norm,
            k_norm: &self.w.k_norm,
            eps: hp.eps,
            n_rot: hp.n_rot,
            // the draft layer follows the main model's scaling (spec S20): one run, one rotation
            rope_scaling: self.main.rope_scaling(),
        }
    }

    /// Normed and rotated K (`[kv head][head dim]`) and V of the cell at `pos`, from the attention HC read `cur`.
    fn kv(&self, cur: &[f32], pos: u32) -> (Vec<f32>, Vec<f32>) {
        let hp = &self.main.hp;
        let (hd, nkv) = (hp.head_dim, hp.n_head_kv);
        let mut kraw = vec![0f32; hd * nkv];
        self.w.k.matvec(cur, &mut kraw);
        let k = self
            .qk()
            .key_with(&kraw, pos, self.main.rope_sections.as_ref());
        let mut v = vec![0f32; hd * nkv];
        self.w.v.matvec(cur, &mut v);
        (k, v)
    }

    /// The layer of one cell (S06-R013) and the head (S06-R014). Appends the cell's K/V through `attend`.
    fn cell_body(&mut self, pos: u32, mut r: Vec<f32>) -> Result<MtpCell, ModelError> {
        let main: &'m Qwen4Exp<'a> = self.main;
        let hp = &main.hp;
        let (e, hd, nh, nkv) = (hp.n_embd, hp.head_dim, hp.n_head, hp.n_head_kv);
        let (cur, inj) = main.hc_mix(&self.w.attn_hc, &r);
        let (k, v) = self.kv(&cur, pos);
        let mut qfull = vec![0f32; 2 * hd * nh];
        self.w.q.matvec(&cur, &mut qfull);
        let (qv, gate) = self
            .qk()
            .query_with(&qfull, pos, self.main.rope_sections.as_ref());
        let mut att = vec![0f32; hd * nh];
        attend(
            &AttnShape {
                n_head: nh,
                n_kv_head: nkv,
                head_dim: hd,
            },
            &mut self.cache,
            &qv,
            &gate,
            &k,
            &v,
            None,
            &mut att,
        );
        let mut bo = vec![0f32; e];
        self.w.o.matvec(&att, &mut bo);
        ensure_finite(&bo, hp.n_layer, "MTP attention output")?;
        main.hc_combine(&mut r, &bo, &inj);
        let (cur2, inj2) = main.hc_mix(&self.w.mlp_hc, &r);
        let mut ffn = vec![0f32; e];
        moe_forward(
            &self.w.moe,
            &cur2,
            hp.n_expert_used,
            &mut ffn,
            &mut |_, _| {},
        );
        ensure_finite(&ffn, hp.n_layer, "MTP expert output")?;
        main.hc_combine(&mut r, &ffn, &inj2);
        let (fin, _) = main.hc_mix(&self.w.final_hc, &r);
        let logits = if let Some(h) = &self.subset_head {
            // the gathered rows: the same dot per row as the full head, over the subset only
            let mut sub = vec![0f32; h.len()];
            h.matvec(&fin, &mut sub);
            ensure_finite(&sub, hp.n_layer, "MTP logits")?;
            let mut full = vec![f32::NEG_INFINITY; hp.n_vocab];
            for (i, &id) in h.ids().iter().enumerate() {
                // a head gathered from a model with a larger vocabulary can be shared (the type's doc recommends
                // it): an id past this drafter's vocabulary must not index out of bounds
                if let Some(slot) = full.get_mut(id as usize) {
                    *slot = sub[i];
                }
            }
            full
        } else {
            let mut logits = vec![0f32; hp.n_vocab];
            main.output.matvec(&fin, &mut logits);
            ensure_finite(&logits, hp.n_layer, "MTP logits")?;
            logits
        };
        Ok(MtpCell {
            residual: r,
            logits,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_draft_probability_is_the_softmax_of_the_token() {
        // draft_prob is upstream's row_top_prob: the softmax over the (masked) draft-head logits at the token
        let logits = [0.0f32, 1.0, 2.0, f32::NEG_INFINITY];
        let e: Vec<f64> = [0.0f64, 1.0, 2.0].iter().map(|v| v.exp()).collect();
        let sum: f64 = e.iter().sum();
        for (token, want) in [(0u32, e[0] / sum), (1, e[1] / sum), (2, e[2] / sum)] {
            let got = draft_prob(&logits, token);
            assert!(
                (got as f64 - want).abs() < 1e-7,
                "token {token}: {got} vs {want}"
            );
        }
        assert_eq!(draft_prob(&logits, 3), 0.0, "a masked-out token");
        assert_eq!(
            draft_prob(&[f32::NEG_INFINITY; 4], 1),
            0.0,
            "no finite logit"
        );
    }

    #[test]
    fn the_gate_keeps_a_leading_prefix() {
        // the probability of an argmax falls as the row widens: a higher min_p keeps fewer drafts (upstream: T = 1 +
        // the leading drafts with probability >= min_p)
        let peaked = [8.0f32, 0.0, 0.0, 0.0];
        let flat = [0.0f32; 4];
        let p_peaked = draft_prob(&peaked, 0);
        let p_flat = draft_prob(&flat, 0);
        assert!(p_peaked > 0.9 && p_flat < 0.3, "{p_peaked} {p_flat}");
        let passes = |p: f32, min_p: f32| min_p <= 0.0 || p >= min_p;
        assert!(passes(p_peaked, 0.0) && passes(p_flat, 0.0));
        assert!(passes(p_peaked, 0.5) && !passes(p_flat, 0.5));
    }

    #[test]
    fn the_draft_temperature_scale_multiplies_the_request_temperature() {
        // STRATA_SPEC_PROB_DT: the drafter chain's temperature (upstream `p.temperature *= tscale`)
        let mut sp = crate::sampler::SamplerParams {
            temperature: 0.8,
            ..crate::sampler::SamplerParams::default()
        };
        assert_eq!(draft_sampling_params(&sp, 1.0).temperature, 0.8);
        assert!((draft_sampling_params(&sp, 0.5).temperature - 0.4).abs() < 1e-6);
        assert!((draft_sampling_params(&sp, 2.0).temperature - 1.6).abs() < 1e-6);
        assert_eq!(
            draft_sampling_params(&sp, 0.0).temperature,
            0.8,
            "a non-positive scale falls back to the request's"
        );
        sp.temperature = 0.0;
        assert_eq!(draft_sampling_params(&sp, 4.0).temperature, 0.0);
    }

    #[test]
    fn the_tuning_defaults_disable_every_switch() {
        let t = MtpTuning::default();
        assert_eq!(t.min_p, 0.0);
        assert_eq!(t.min_temp, 0.0);
        assert!(!t.prob_gate_top);
        assert_eq!(t.draft_temp_scale, 1.0);
        assert_eq!(MtpOptions::default().tuning, t);
    }
}
