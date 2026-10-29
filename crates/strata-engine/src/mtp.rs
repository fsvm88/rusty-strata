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
use crate::linear::Matrix;
use crate::model::{ModelError, ensure_finite, experts, matrix};
use crate::model4::{Hc, Hp4, Qwen4Exp};
use crate::moe::{MoeWeights, moe_forward};
use crate::ops::rms_norm_weighted;
use crate::rope::rope_text;
use crate::speculate::Drafter;

/// Draft-only options. None of them can change the output of a verified decode (S06-R001).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpOptions {
    /// One RMS per residual stream on the hidden side (upstream's `--mtp-hnorm stream`) instead of one RMS over all
    /// `HC * E` values (the default, S06-R012). Not normative: it only changes drafts.
    pub hnorm_per_stream: bool,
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

/// The draft layer's tensors, bound against the main model's hyper-parameters (S06-R010, R011).
///
/// The three indexer tensors of the file are never read (the upstream dense attention ignores them). Tensor names
/// and dims are the HF names of the draft file with the `mtp.` prefix.
pub struct MtpWeights<'a> {
    fc_embedding: Matrix<'a>,
    fc_hidden: Matrix<'a>,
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
        if arch != "qwen4exp-mtp" {
            return Err(ModelError::Mtp(format!(
                "architecture {arch:?} is not a draft file (expected \"qwen4exp-mtp\")"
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
            fc_embedding: matrix(set, "mtp.fc_embedding.weight", e, e)?,
            fc_hidden: matrix(set, "mtp.fc_hidden.weight", e, e)?,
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
    let embedded = qwen4 && main.tensor_names().any(|n| n.starts_with("mtp."));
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
    /// Wall time spent in the draft rounds ([`Drafter::propose`]), nanoseconds: catch-up, the chain, and the cache
    /// trim. Not the verify window's time.
    pub draft_ns: u64,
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
pub struct MtpDrafter<'m, 'a> {
    main: &'m Qwen4Exp<'a>,
    w: MtpWeights<'a>,
    opts: MtpOptions,
    cache: KvCache,
    cells: usize,
    /// Committed tokens, in order (fed through [`Drafter::observe`]).
    tokens: Vec<u32>,
    /// Residual rows reported but not yet in the cache; the first one is the row of position `cells`.
    pending: VecDeque<Vec<f32>>,
    broken: bool,
    stats: MtpStats,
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
    fn observe(&mut self, token: u32) {
        self.tokens.push(token);
    }

    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        if self.broken || max_draft == 0 {
            return Vec::new();
        }
        let started = std::time::Instant::now();
        let result = self.round(max_draft);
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
        self.pending
            .extend(rows.chunks_exact(len).map(<[f32]>::to_vec));
    }
}

impl<'m, 'a> MtpDrafter<'m, 'a> {
    /// Binds the draft file `mtp` to the main model `main`. The draft borrows the main model's token embedding and
    /// output head; it copies none of them.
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
            pending: VecDeque::new(),
            broken: false,
            stats: MtpStats::default(),
        })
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

    fn take_row(&mut self) -> Result<Vec<f32>, ModelError> {
        self.pending.pop_front().ok_or_else(|| {
            ModelError::Mtp(
                "no residual row for the next cell (the decode loop reported too few)".into(),
            )
        })
    }

    /// One draft round (S06-R014) over the committed context: `tokens` ends with the token about to be sampled
    /// (`next`, at position `n - 1`). Residual rows for positions `0..n-1` are pending or already cached.
    fn round(&mut self, max_draft: usize) -> Result<Vec<u32>, ModelError> {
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
        // full cell at n - 2: the real residual and the token at n - 1; its output is draft 0 (step 3)
        let row = self.take_row()?;
        let first = self.cell(self.cells as u32, &row, self.tokens[n - 1])?;
        let mut drafts = vec![argmax(&first.logits)];
        let mut carry = first.residual;
        // chain (step 4): each cell takes the previous layer output and the previous draft
        while drafts.len() < max_draft {
            let token = drafts[drafts.len() - 1];
            let out = self.cell(self.cells as u32, &carry, token)?;
            drafts.push(argmax(&out.logits));
            carry = out.residual;
        }
        // the chain's cells were computed from draft tokens: drop them (S06-R017)
        self.truncate(n - 1);
        Ok(drafts)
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
        let mut e_vec = vec![0f32; e];
        self.w.fc_embedding.matvec(&en, &mut e_vec);
        let mut hn = vec![0f32; dh];
        if self.opts.hnorm_per_stream {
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
        for c in 0..hc {
            self.w
                .fc_hidden
                .matvec(&hn[c * e..(c + 1) * e], &mut out[c * e..(c + 1) * e]);
        }
        for stream in out.chunks_exact_mut(e) {
            for (o, &ev) in stream.iter_mut().zip(&e_vec) {
                *o += ev;
            }
        }
        Ok(out)
    }

    /// Normed and rotated K (`[kv head][head dim]`) and V of the cell at `pos`, from the attention HC read `cur`.
    fn kv(&self, cur: &[f32], pos: u32) -> (Vec<f32>, Vec<f32>) {
        let hp = &self.main.hp;
        let (hd, nkv) = (hp.head_dim, hp.n_head_kv);
        let mut kraw = vec![0f32; hd * nkv];
        self.w.k.matvec(cur, &mut kraw);
        let mut k = vec![0f32; hd * nkv];
        for i in 0..nkv {
            rms_norm_weighted(
                &kraw[i * hd..(i + 1) * hd],
                &self.w.k_norm,
                hp.eps,
                &mut k[i * hd..(i + 1) * hd],
            );
        }
        rope_text(&mut k, hd, hp.n_rot, pos, hp.rope_base);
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
        let (mut qv, mut gate) = (vec![0f32; hd * nh], vec![0f32; hd * nh]);
        for i in 0..nh {
            let src = &qfull[i * 2 * hd..(i + 1) * 2 * hd];
            rms_norm_weighted(
                &src[..hd],
                &self.w.q_norm,
                hp.eps,
                &mut qv[i * hd..(i + 1) * hd],
            );
            gate[i * hd..(i + 1) * hd].copy_from_slice(&src[hd..]);
        }
        rope_text(&mut qv, hd, hp.n_rot, pos, hp.rope_base);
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
        let mut logits = vec![0f32; hp.n_vocab];
        main.output.matvec(&fin, &mut logits);
        ensure_finite(&logits, hp.n_layer, "MTP logits")?;
        Ok(MtpCell {
            residual: r,
            logits,
        })
    }
}
