//! The Ternary Bonsai MTP draft head on the device (the `blk.{n_layer}.nextn.*` block, ADR 0045).
//!
//! One extra decoder block predicts the token after the one just sampled: its input row at position `q` is
//! `eh_proj([enorm(embed(token_q)), hnorm(h_{q-1})])` with `h` the main model's final normed hidden state, then a gated
//! attention layer with its **own KV cache** (cell `q - 1`: position 0 has no row), a SwiGLU FFN, the head's own norm and the
//! main output matrix. The model keeps the rows it has fed (position, token, hidden state) on the device, so a round's
//! proposal is one batched call over the rows since the last one plus the anchor (the sampled token), then single-row chain
//! steps on the head's own output. Verification by the main model decides every emitted token: a poor draft costs speed,
//! never output.
use super::*;

/// Draft rows per forward call (scratch size).
const R: usize = 32;
/// Fed rows held until the next proposal.
pub(super) const PEND: usize = 256;

pub(super) struct Mtp35 {
    eh: Mat,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
    enorm: Buffer,
    hnorm: Buffer,
    attn_norm: Buffer,
    post_norm: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    head_norm: Buffer,
    kc: Buffer,
    vc: Buffer,
    // scratch for `R` rows
    e_in: Buffer,
    h_in: Buffer,
    e_n: Buffer,
    h_n: Buffer,
    cat: Buffer,
    cur: Buffer,
    xn: Buffer,
    qfull: Buffer,
    qv: Buffer,
    gate_a: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    kk: Buffer,
    att: Buffer,
    mixed: Buffer,
    g: Buffer,
    u: Buffer,
    ffn: Buffer,
    scores: Buffer,
    /// Floats per (row, head) of `scores` for a step of fewer than 16 rows (the split kernels' per-256-cell records: about a float per
    /// cell) and for 16 rows or more (the matrix-core kernel sweeps 2048 cells per record).
    stride_dec: usize,
    stride_prompt: usize,
    last: Buffer,
    /// The normed output of the last draft row: the chain's next hidden input.
    hout: Buffer,
    /// The hidden state of the position just before the first pending row.
    prev_h: Buffer,
    pend_h: Buffer,
    idx: Buffer,
    /// Longest draft chain.
    pub(super) k_max: usize,
    /// Positions `1..=cells` have true cells.
    cells: usize,
    pend_pos0: usize,
    pend_tok: Vec<u32>,
    have_prev: bool,
    /// Draft rounds, drafts proposed, for the log.
    pub(super) proposals: u64,
}

impl Mtp35 {
    /// Rows waiting to become cells.
    pub(super) fn pending(&self) -> usize {
        self.pend_tok.len()
    }

    /// Forgets the sequence (a new request).
    fn reset(&mut self) {
        self.cells = 0;
        self.pend_pos0 = 0;
        self.pend_tok.clear();
        self.have_prev = false;
    }

    /// Records the final normed hidden rows `h` (`n * e`, device) of the `n` positions `pos0..` just fed with `tokens`.
    pub(super) fn record(
        &mut self,
        hip: &Hip,
        e: usize,
        tokens: &[u32],
        pos0: usize,
        h: &Buffer,
    ) -> Result<(), HipError> {
        let n = tokens.len();
        let contiguous = self.pend_tok.is_empty() || self.pend_pos0 + self.pend_tok.len() == pos0;
        if !contiguous || self.pend_tok.len() + n > PEND {
            // a gap or an overflow: the older rows are lost (their cells stay as they are)
            self.pend_tok.clear();
            self.have_prev = false;
        }
        if self.pend_tok.is_empty() {
            self.pend_pos0 = pos0;
        }
        hip.copy_span(h, 0, &self.pend_h, self.pend_tok.len() * e, n * e)?;
        self.pend_tok.extend_from_slice(tokens);
        Ok(())
    }
}

impl HipQwen35<'_> {
    /// Loads the MTP draft head from `set` and arms a verify window of `k + 1` rows: drafts of up to `k` tokens.
    ///
    /// # Errors
    /// [`HipError::Unsupported`] without the decode lane or the head's tensors; load errors.
    pub fn arm_mtp(&mut self, set: &GgufSet, k: usize) -> Result<(), HipError> {
        if !self.can_window() || !self.hp.dense || !(1..=7).contains(&k) {
            return Err(HipError::Unsupported(
                "the MTP head needs a folded dense file on the device lane and 1 to 7 drafts"
                    .into(),
            ));
        }
        let il = self.hp.n_layer;
        let name = |s: &str| format!("blk.{il}.{s}");
        if set.tensor_info(&name("nextn.eh_proj.weight")).is_none() {
            return Err(HipError::Unsupported("the file carries no MTP head".into()));
        }
        // the rewind points first: a failure to find the memory for them leaves the head unloaded, not half there
        self.arm_window(k + 1)?;
        let (e, hp) = (self.shape.e, self.hp);
        let hip = &self.hip;
        let vec = |s: &str, n: usize| -> Result<Buffer, HipError> {
            f32_buffer_of(hip, &f32_vec(set, &name(s), n)?)
        };
        let ff = hp.n_ff_exp;
        let qdim = self.shape.qdim; // 2 * head_dim * n_head
        let context = self.shape.context;
        let stride_dec = context + R + context / 64 + 1024;
        let stride_prompt = (context.div_ceil(256 * 8) + 1) * (hp.head_dim + 2) + 4096;
        let f = |n: usize| f32_buffer(hip, n);
        let m = Mtp35 {
            eh: Mat::load(hip, set, &name("nextn.eh_proj.weight"), 2 * e, e, 1)?,
            q: Mat::load(hip, set, &name("attn_q.weight"), e, qdim, 1)?,
            k: Mat::load(hip, set, &name("attn_k.weight"), e, self.shape.kvdim, 1)?,
            v: Mat::load(hip, set, &name("attn_v.weight"), e, self.shape.kvdim, 1)?,
            o: Mat::load(hip, set, &name("attn_output.weight"), qdim / 2, e, 1)?,
            gate: Mat::load(hip, set, &name("ffn_gate.weight"), e, ff, 1)?,
            up: Mat::load(hip, set, &name("ffn_up.weight"), e, ff, 1)?,
            down: Mat::load(hip, set, &name("ffn_down.weight"), ff, e, 1)?,
            enorm: vec("nextn.enorm.weight", e)?,
            hnorm: vec("nextn.hnorm.weight", e)?,
            attn_norm: vec("attn_norm.weight", e)?,
            post_norm: vec("post_attention_norm.weight", e)?,
            q_norm: vec("attn_q_norm.weight", hp.head_dim)?,
            k_norm: vec("attn_k_norm.weight", hp.head_dim)?,
            head_norm: vec("nextn.shared_head_norm.weight", e)?,
            kc: hip.kv_cache_buffer(
                self.context,
                hp.n_head_kv,
                hp.head_dim,
                crate::KvSide::Keys,
            )?,
            vc: hip.kv_cache_buffer(
                self.context,
                hp.n_head_kv,
                hp.head_dim,
                crate::KvSide::Values,
            )?,
            e_in: f(R * e)?,
            h_in: f(R * e)?,
            e_n: f(R * e)?,
            h_n: f(R * e)?,
            cat: f(R * 2 * e)?,
            cur: f(R * e)?,
            xn: f(R * e)?,
            qfull: f(R * qdim)?,
            qv: f(R * qdim / 2)?,
            gate_a: f(R * qdim / 2)?,
            kraw: f(R * self.shape.kvdim)?,
            vraw: f(R * self.shape.kvdim)?,
            kk: f(R * self.shape.kvdim)?,
            att: f(R * qdim / 2)?,
            mixed: f(R * e)?,
            g: f(R * ff)?,
            u: f(R * ff)?,
            ffn: f(R * e)?,
            // the attention partials of the head: R rows with the prompt-chunk stride, or up to 8 rows with the full one (a history of
            // 100k cells used to leave room for one row per call: the head's catch-up ran one token at a time and doubled the prefill)
            scores: f((R * stride_prompt).max(8 * stride_dec) * hp.n_head)?,
            stride_dec,
            stride_prompt,
            last: f(e)?,
            hout: f(e)?,
            prev_h: f(e)?,
            pend_h: f(PEND * e)?,
            idx: hip.alloc(4)?,
            k_max: k,
            cells: 0,
            pend_pos0: 0,
            pend_tok: Vec::new(),
            have_prev: false,
            proposals: 0,
        };
        self.mtp = Some(m);
        Ok(())
    }

    /// The longest draft chain of the loaded MTP head (0 without one).
    #[must_use]
    pub fn mtp_len(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.k_max)
    }

    /// Whether the MTP head is loaded.
    #[must_use]
    pub fn mtp_ready(&self) -> bool {
        self.mtp.is_some()
    }

    /// Forgets the head's sequence state (called with [`Self::reset`]).
    pub(super) fn mtp_reset(&mut self) {
        if let Some(m) = self.mtp.as_mut() {
            m.reset();
        }
    }

    /// The embedding rows of `tokens` as the model's input basis (`n * e` values): the file's rows mapped back from the
    /// Hadamard-rotated table, as the main forward does.
    fn embed_rows_host(&self, tokens: &[u32]) -> Result<Vec<f32>, HipError> {
        let e = self.shape.e;
        let data = self
            .embed_host
            .ok_or_else(|| HipError::Unsupported("the draft head embeds on the host".into()))?;
        let rb = Mat::row_bytes(self.tok_embd.kind, e);
        let mut rows = vec![0f32; tokens.len() * e];
        for (i, &t) in tokens.iter().enumerate() {
            let at = t as usize * rb;
            let row = &mut rows[i * e..(i + 1) * e];
            dequantize_row(
                self.tok_embd.kind,
                data.get(at..at + rb).ok_or_else(|| {
                    HipError::Invalid(format!("embedding row {t} outside the table"))
                })?,
                row,
            )
            .map_err(|er| HipError::Invalid(format!("embedding row {t}: {er}")))?;
            if let Some(tx) = self.hd.as_ref().and_then(|x| x.embed) {
                let r = tx.apply(row);
                row.copy_from_slice(&r);
            }
        }
        Ok(rows)
    }

    /// One draft-block forward over `tokens.len()` (at most [`R`]) consecutive positions starting at `q0`, with the hidden
    /// inputs already in `m.h_in`. Writes the cells `q0 - 1 ..`, leaves the last row's normed output in `m.hout` and, with
    /// `pick`, the greedy token after it in `m.idx` (and returns it).
    fn mtp_forward(
        &self,
        m: &mut Mtp35,
        tokens: &[u32],
        q0: usize,
        pick: bool,
    ) -> Result<Option<u32>, HipError> {
        let (hip, hp, e) = (&self.hip, &self.hp, self.shape.e);
        let n = tokens.len();
        let hd = hp.head_dim;
        let emb = self.embed_rows_host(tokens)?;
        hip.upload_f32(&m.e_in, &emb)?;
        hip.rms_norm_rows(&m.e_in, &m.enorm, e, hp.eps, &m.e_n, n)?;
        hip.rms_norm_rows(&m.h_in, &m.hnorm, e, hp.eps, &m.h_n, n)?;
        hip.concat_rows(&m.e_n, &m.h_n, e, n, &m.cat)?;
        m.eh.matvec_rows(hip, None, &m.cat, None, &m.cur, n)?;
        // attention with its own cache: cell `q - 1` holds position `q`
        hip.rms_norm_rows(&m.cur, &m.attn_norm, e, hp.eps, &m.xn, n)?;
        m.q.matvec_rows(hip, None, &m.xn, None, &m.qfull, n)?;
        m.k.matvec_rows(hip, None, &m.xn, None, &m.kraw, n)?;
        m.v.matvec_rows(hip, None, &m.xn, None, &m.vraw, n)?;
        hip.split_qgate_rows(&m.qfull, &m.qv, &m.gate_a, hp.n_head, hd, n)?;
        hip.qk_norm_rope_rows(
            &m.qv,
            &m.q_norm,
            hp.n_head,
            hd,
            hp.n_rot,
            hp.eps,
            q0,
            self.theta_scale,
            self.sections.as_ref(),
            &m.qv,
            n,
        )?;
        hip.qk_norm_rope_rows(
            &m.kraw,
            &m.k_norm,
            hp.n_head_kv,
            hd,
            hp.n_rot,
            hp.eps,
            q0,
            self.theta_scale,
            self.sections.as_ref(),
            &m.kk,
            n,
        )?;
        hip.kv_append_rows(&m.kk, &m.vraw, &m.kc, &m.vc, hp.n_head_kv, hd, q0 - 1, n)?;
        hip.attention_rows_gated(
            &m.qv,
            &m.kc,
            &m.vc,
            &m.gate_a,
            q0,
            hp.n_head,
            hp.n_head_kv,
            hd,
            &m.scores,
            if n >= 16 {
                m.stride_prompt
            } else {
                m.stride_dec
            },
            &m.att,
            n,
        )?;
        m.o.matvec_rows(hip, None, &m.att, None, &m.mixed, n)?;
        hip.add_inplace(&m.mixed, &m.cur, n * e)?;
        hip.rms_norm_rows(&m.mixed, &m.post_norm, e, hp.eps, &m.xn, n)?;
        m.gate.matvec_rows(hip, None, &m.xn, None, &m.g, n)?;
        m.up.matvec_rows(hip, None, &m.xn, None, &m.u, n)?;
        silu_mul_rows(hip, &m.g, &m.u, hp.n_ff_exp, n)?;
        m.down.matvec_rows(hip, None, &m.g, None, &m.ffn, n)?;
        hip.add_inplace(&m.ffn, &m.mixed, n * e)?;
        // the head: its own norm (kept as the next chain input), the main head's transform, the main output matrix
        hip.copy_span(&m.ffn, (n - 1) * e, &m.last, 0, e)?;
        if !pick {
            hip.rms_norm(&m.last, &m.head_norm, e, hp.eps, &m.hout)?;
            return Ok(None);
        }
        let (Some(ln), Some(h)) = (self.lane.as_ref(), self.hd.as_ref()) else {
            return Err(HipError::Unsupported(
                "the draft head needs the decode lane".into(),
            ));
        };
        hip.norm_had_q8(
            (&m.last, None),
            &m.head_norm,
            hp.eps,
            h.head.signs.as_ref(),
            (e, h.head.block),
            (Some(&m.hout), None),
            &ln.qe,
            1,
            false,
        )?;
        let head = self.output.as_ref().unwrap_or(&self.tok_embd);
        head.matvec_pre(hip, &ln.qe, &self.work.logits, 1, false)?;
        hip.argmax(&self.work.logits, self.shape.vocab, &m.idx)?;
        let id = hip.download(&m.idx, 4)?;
        Ok(Some(u32::from_le_bytes([id[0], id[1], id[2], id[3]])))
    }

    /// Turns the pending rows (and, with `anchor`, the sampled token at the current position) into cells, in calls of at most
    /// [`R`] rows; returns the greedy token after the anchor.
    fn mtp_catch_up(
        &mut self,
        m: &mut Mtp35,
        anchor: Option<u32>,
    ) -> Result<Option<u32>, HipError> {
        let e = self.shape.e;
        let pos = self.pos;
        // the committed pending rows (rewinds drop the ones past the position)
        let valid = pos.saturating_sub(m.pend_pos0).min(m.pend_tok.len());
        m.pend_tok.truncate(valid);
        // rows: (position, token, index of the h source: None = prev_h, Some(i) = pend row i)
        let mut rows: Vec<(usize, u32, Option<usize>)> = Vec::new();
        for i in 0..valid {
            let q = m.pend_pos0 + i;
            if q == 0 || q <= m.cells {
                continue;
            }
            if i == 0 && !m.have_prev {
                continue;
            }
            rows.push((q, m.pend_tok[i], i.checked_sub(1)));
        }
        if let Some(t) = anchor {
            let src = if valid > 0 {
                Some(valid - 1)
            } else if m.have_prev && m.pend_pos0 == pos {
                None
            } else {
                return Ok(None);
            };
            if pos > 0 {
                rows.push((pos, t, src));
            }
        }
        let mut last_pick = None;
        let total = rows.len();
        // a batch is 16 rows or more (the matrix-core prompt kernel, small partials) or at most 8 (the decode-size partials)
        let per = R;
        let mut at = 0;
        while at < total {
            let mut take = (total - at).min(per);
            if take > 8 && take < 16 {
                take = 8;
            }
            let chunk = &rows[at..at + take];
            for (j, &(_, _, src)) in chunk.iter().enumerate() {
                match src {
                    Some(i) => self.hip.copy_span(&m.pend_h, i * e, &m.h_in, j * e, e)?,
                    None => self.hip.copy_span(&m.prev_h, 0, &m.h_in, j * e, e)?,
                }
            }
            let toks: Vec<u32> = chunk.iter().map(|r| r.1).collect();
            let pick = anchor.is_some() && at + take == total;
            last_pick = self.mtp_forward(m, &toks, chunk[0].0, pick)?;
            at += take;
        }
        // everything pending is a cell now; the newest hidden state becomes the next round's `prev_h`
        if valid > 0 {
            self.hip
                .copy_span(&m.pend_h, (valid - 1) * e, &m.prev_h, 0, e)?;
            m.have_prev = true;
            m.cells = m.cells.max(m.pend_pos0 + valid - 1);
            m.pend_pos0 += valid;
            m.pend_tok.clear();
        }
        if anchor.is_some() && pos > 0 {
            m.cells = m.cells.max(pos);
        }
        Ok(last_pick)
    }

    /// Turns every pending row into a cell (no anchor): makes room in the pending buffer.
    pub(super) fn mtp_catch_up_all(&mut self, m: &mut Mtp35) -> Result<(), HipError> {
        self.mtp_catch_up(m, None).map(|_| ())
    }

    /// Proposes up to `k` draft tokens to follow `next` (the token just sampled, not yet fed): the greedy chain of the MTP head.
    ///
    /// # Errors
    /// A device error; the draft state is then unreliable but the model's is not.
    pub fn mtp_propose(&mut self, next: u32, k: usize) -> Result<Vec<u32>, HipError> {
        let Some(mut m) = self.mtp.take() else {
            return Ok(Vec::new());
        };
        let r = self.mtp_propose_with(&mut m, next, k);
        self.mtp = Some(m);
        r
    }

    fn mtp_propose_with(
        &mut self,
        m: &mut Mtp35,
        next: u32,
        k: usize,
    ) -> Result<Vec<u32>, HipError> {
        let e = self.shape.e;
        let k = k.min(m.k_max);
        let pos = self.pos;
        tracing::debug!(
            target: "strata::mtp",
            "propose: pos {pos} cells {} pend_pos0 {} pending {} have_prev {}",
            m.cells,
            m.pend_pos0,
            m.pend_tok.len(),
            m.have_prev
        );
        let Some(first) = self.mtp_catch_up(m, Some(next))? else {
            tracing::debug!(target: "strata::mtp", "no draft (no anchor row)");
            return Ok(Vec::new());
        };
        let mut drafts = vec![first];
        // chain: the head's own output feeds the next step (cells past the anchor are speculative and are rewritten next round)
        for j in 1..k {
            if pos + j >= self.context {
                break;
            }
            self.hip.copy_span(&m.hout, 0, &m.h_in, 0, e)?;
            let Some(t) = self.mtp_forward(m, &[drafts[j - 1]], pos + j, true)? else {
                break;
            };
            drafts.push(t);
        }
        m.proposals += 1;
        tracing::debug!(target: "strata::mtp", "next {next} drafts {drafts:?}");
        Ok(drafts)
    }
}
