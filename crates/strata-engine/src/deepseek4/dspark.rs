//! The DSpark drafter for `deepseek4` (spec S25, ADR 0027): a three-block DeepSeek-V4-shaped network that drafts a block of tokens in one
//! forward pass from the target's hidden states, with a Markov head that makes each position see the previous draft token.
//!
//! Re-derived from the llama.cpp sources listed in `ai-docs/research/dspark.md` (`src/models/dflash.cpp`, `common/speculative.cpp`; MIT, see
//! `THIRD_PARTY_NOTICES.md`), not from running them: no llama.cpp oracle exists on this machine, so what is claimed is structure and the
//! invariant that matters (the verified output never depends on the drafter), and the fidelity is judged by the acceptance rate on the real file.
//!
//! The drafter's blocks are V4 layers with no compression, so they are bound and run by [`Deepseek4`]'s own code (this module is a child of
//! `deepseek4` for that reason); what is new is the context injection, the non-causal block attention, the Markov head and the confidence head.

use std::collections::VecDeque;

use rayon::prelude::*;

use strata_gguf::{GgufSet, Value};

use super::{Deepseek4, SharedEmbd};
use crate::linear::Matrix;
use crate::model::{ModelError, ensure_finite, f32_tensor, key_u, matrix};
use crate::ops::{dot, rms_norm, rms_norm_weighted, sigmoid, softmax_with_sink};

/// The architecture string of a DSpark drafter file.
pub const DFLASH_ARCH: &str = "dflash";

/// The block drafter, bound to a `deepseek4` target whose embedding and output matrices it shares.
pub struct Dspark<'a> {
    /// The three blocks, the hyper-connection head and the shared matrices, as a `Deepseek4` of three layers.
    core: Deepseek4<'a>,
    /// `[len(target_layers) * n_embd -> n_embd]`.
    fc: Matrix<'a>,
    enc_norm: Vec<f32>,
    /// `[rank]` per vocabulary entry (`markov_w1`), and the matching output side (`markov_w2`).
    w1: Matrix<'a>,
    w2: Matrix<'a>,
    /// `[n_embd + rank]`: the confidence head over `[h_i ; m_i]`.
    conf: Vec<f32>,
    target_layers: Vec<usize>,
    block_size: usize,
    mask_token: u32,
}

/// What the drafter remembers of the target's context: per block, the key/value rows of the newest `sliding_window` injected positions.
#[derive(Clone, Default)]
pub struct DsparkState {
    win: Vec<VecDeque<(u32, Vec<f32>)>>,
}

impl DsparkState {
    /// The newest position injected, `None` before any.
    #[must_use]
    pub fn last_position(&self) -> Option<u32> {
        self.win.first().and_then(|w| w.back()).map(|&(p, _)| p)
    }
}

/// One block of drafts.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DsparkDraft {
    /// The drafted tokens, in order (the token after the anchor first).
    pub tokens: Vec<u32>,
    /// The confidence of each drafted token (`sigmoid(conf_proj . [h ; m])`), one per token.
    pub conf: Vec<f32>,
}

impl<'a> Dspark<'a> {
    /// Binds the drafter file `set` to `target` (spec S25-R001).
    ///
    /// # Errors
    /// [`ModelError::Arch`] for another architecture; [`ModelError::Unsupported`] / [`ModelError::Hparam`] naming what the file or the target
    /// lacks or disagrees on; [`ModelError::Tensor`] / [`ModelError::Shape`] for a missing or mis-shaped tensor.
    pub fn load(set: &'a GgufSet, target: &Deepseek4<'a>) -> Result<Self, ModelError> {
        let shared = SharedEmbd {
            tok_embd: target.tok_embd,
            output: target.output,
            n_vocab: target.hp.n_vocab,
        };
        let core = Deepseek4::load_arch(set, DFLASH_ARCH, Some(shared))?;
        let hp = &core.hp;
        let th = &target.hp;
        if hp.n_embd != th.n_embd || hp.hc_mult != th.hc_mult {
            return Err(ModelError::Hparam(format!(
                "the drafter's width {} / {} streams differ from the target's {} / {}",
                hp.n_embd, hp.hc_mult, th.n_embd, th.hc_mult
            )));
        }
        if hp.ratios.iter().any(|&r| r != 0) {
            return Err(ModelError::Unsupported(
                "the drafter has a compressing block: only blocks with compress ratio 0 are implemented (S25-R001)".into(),
            ));
        }
        if set.tensor_info("blk.0.indexer.proj.weight").is_some() {
            return Err(ModelError::Unsupported(
                "the drafter carries an indexer: not implemented (S25-R001)".into(),
            ));
        }
        let p = |s: &str| format!("{DFLASH_ARCH}.{s}");
        let target_layers: Vec<usize> = match set.get(&p("target_layers")) {
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| match v {
                    Value::U32(x) => Ok(*x as usize),
                    Value::I32(x) if *x >= 0 => Ok(*x as usize),
                    Value::U64(x) => Ok(*x as usize),
                    _ => Err(ModelError::Key(p("target_layers"))),
                })
                .collect::<Result<_, _>>()?,
            _ => return Err(ModelError::Key(p("target_layers"))),
        };
        if target_layers.is_empty() {
            return Err(ModelError::Hparam("dflash.target_layers is empty".into()));
        }
        if let Some(&bad) = target_layers.iter().find(|&&l| l > th.n_layer) {
            return Err(ModelError::Hparam(format!(
                "target layer {bad} is above the target's layer count {}",
                th.n_layer
            )));
        }
        let e = hp.n_embd;
        let block_size = key_u(set, &p("block_size"))?;
        if block_size == 0 {
            return Err(ModelError::Hparam("dflash.block_size is zero".into()));
        }
        let rank =
            set.tensor_info("markov_w1.weight")
                .and_then(|i| i.dims.first().copied())
                .ok_or_else(|| ModelError::Tensor("markov_w1.weight".into()))? as usize;
        let mask_token = set
            .get_u64("tokenizer.ggml.mask_token_id")
            .ok_or_else(|| ModelError::Key("tokenizer.ggml.mask_token_id".into()))?;
        // an id above u32 used to truncate to a *different valid* token and pass the vocabulary check
        let mask_token = u32::try_from(mask_token)
            .map_err(|_| ModelError::Hparam("tokenizer.ggml.mask_token_id is above u32".into()))?;
        if mask_token as usize >= th.n_vocab {
            return Err(ModelError::Hparam(
                "tokenizer.ggml.mask_token_id is outside the vocabulary".into(),
            ));
        }
        Ok(Self {
            fc: matrix(set, "fc.weight", target_layers.len() * e, e)?,
            enc_norm: f32_tensor(set, "enc.output_norm.weight", e)?,
            w1: matrix(set, "markov_w1.weight", rank, th.n_vocab)?,
            w2: matrix(set, "markov_w2.weight", rank, th.n_vocab)?,
            conf: f32_tensor(set, "conf_proj.weight", e + rank)?,
            target_layers,
            block_size,
            mask_token,
            core,
        })
    }

    /// The target layers whose taps the drafter reads (spec S25-R002), in the order of `fc`'s input.
    #[must_use]
    pub fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    /// The most drafts one block holds (`dflash.block_size`).
    #[must_use]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// An empty context.
    #[must_use]
    pub fn new_state(&self) -> DsparkState {
        DsparkState {
            win: vec![VecDeque::new(); self.core.hp.n_layer],
        }
    }

    /// Injects the target's taps of the positions `pos0..` (`taps` is `[position][tap][n_embd]`, as
    /// [`Deepseek4::forward_batch_taps`] returns them): the context the next block attends to (spec S25-R003). Rows at positions `>= pos0`
    /// already in the window are replaced, so a rollback re-injects cleanly.
    ///
    /// # Errors
    /// [`ModelError::Hparam`] when `taps` is not a whole number of rows.
    pub fn inject(&self, st: &mut DsparkState, taps: &[f32], pos0: u32) -> Result<(), ModelError> {
        let hp = &self.core.hp;
        let (e, d) = (hp.n_embd, hp.head_dim);
        let row = self.target_layers.len() * e;
        if taps.is_empty() || !taps.len().is_multiple_of(row) {
            return Err(ModelError::Hparam(format!(
                "{} tap values are not a whole number of {row}-wide rows",
                taps.len()
            )));
        }
        let t = taps.len() / row;
        if st.win.len() != hp.n_layer {
            st.win = vec![VecDeque::new(); hp.n_layer];
        }
        for w in &mut st.win {
            while w.back().is_some_and(|&(p, _)| p >= pos0) {
                w.pop_back();
            }
        }
        let mut z = vec![0f32; t * e];
        self.fc.matmul(taps, t, &mut z);
        let mut g = vec![0f32; t * e];
        for i in 0..t {
            rms_norm_weighted(
                &z[i * e..(i + 1) * e],
                &self.enc_norm,
                hp.eps,
                &mut g[i * e..(i + 1) * e],
            );
        }
        for il in 0..hp.n_layer {
            let layer = &self.core.layers[il];
            let mut raw = vec![0f32; t * d];
            layer.wkv.matmul(&g, t, &mut raw);
            let sc = self.core.layer_rope(il);
            for i in 0..t {
                let mut kv = vec![0f32; d];
                rms_norm_weighted(&raw[i * d..(i + 1) * d], &layer.kv_norm, hp.eps, &mut kv);
                let pos = pos0 + i as u32;
                self.core.rope_tail(&mut kv, pos, &sc, false);
                let w = &mut st.win[il];
                w.push_back((pos, kv));
                while w.len() > hp.n_swa {
                    w.pop_front();
                }
            }
        }
        Ok(())
    }

    /// Drafts up to `n` tokens (at most the block size) after `anchor`, the last accepted token, which the target has not fed yet and
    /// which sits at position `pos0` (spec S25-R004/R005). With `min_conf > 0` the block is cut before the first token whose confidence is
    /// below it. The context in `st` is not changed.
    ///
    /// # Errors
    /// [`ModelError::BadToken`] for an `anchor` outside the vocabulary; [`ModelError::NonFinite`].
    pub fn draft(
        &self,
        st: &DsparkState,
        anchor: u32,
        pos0: u32,
        n: usize,
        min_conf: f32,
    ) -> Result<DsparkDraft, ModelError> {
        let n = n.min(self.block_size);
        if n == 0 {
            return Ok(DsparkDraft::default());
        }
        let hp = &self.core.hp;
        let mut tokens = vec![self.mask_token; n];
        tokens[0] = anchor;
        let mut x = tokens
            .iter()
            .map(|&t| self.core.embed(t))
            .collect::<Result<Vec<_>, _>>()?;
        let no_context = VecDeque::new();
        for il in 0..hp.n_layer {
            let win = st.win.get(il).unwrap_or(&no_context);
            self.block_layer(il, win, &mut x, &tokens, pos0)?;
        }
        let hs: Vec<Vec<f32>> = x.iter().map(|xi| self.core.head_hidden(xi)).collect();
        let flat: Vec<f32> = hs.concat();
        let vocab = hp.n_vocab;
        let mut logits = vec![0f32; n * vocab];
        self.core.output.matmul(&flat, n, &mut logits);
        ensure_finite(&logits, hp.n_layer, "drafter logits")?;
        let (e, rank) = (hp.n_embd, self.w1.cols);
        let mut out = DsparkDraft::default();
        let mut prev = anchor;
        for (i, h) in hs.iter().enumerate() {
            let mut m = vec![0f32; rank];
            self.w1.row_into(prev as usize, &mut m);
            let mut bias = vec![0f32; vocab];
            self.w2.matvec(&m, &mut bias);
            let row = &mut logits[i * vocab..(i + 1) * vocab];
            let mut best = (0usize, f32::NEG_INFINITY);
            for (id, (l, b)) in row.iter_mut().zip(&bias).enumerate() {
                *l += b;
                if *l > best.1 {
                    best = (id, *l);
                }
            }
            let conf = sigmoid(dot(&self.conf[..e], h) + dot(&self.conf[e..], &m));
            if min_conf > 0.0 && conf < min_conf {
                break;
            }
            out.tokens.push(best.0 as u32);
            out.conf.push(conf);
            prev = best.0 as u32;
        }
        Ok(out)
    }

    /// One drafter block over the `t` block rows (positions `pos0..`): the V4 attention sublayer with the rows' own keys appended to the
    /// window's and no causal mask inside the block, then the V4 FFN sublayer.
    fn block_layer(
        &self,
        il: usize,
        win: &VecDeque<(u32, Vec<f32>)>,
        x: &mut [Vec<f32>],
        tokens: &[u32],
        pos0: u32,
    ) -> Result<(), ModelError> {
        let core = &self.core;
        let hp = &core.hp;
        let layer = &core.layers[il];
        let (e, t, nh, d) = (hp.n_embd, x.len(), hp.n_head, hp.head_dim);
        let mut attn_hc = Vec::with_capacity(t);
        let mut normed = vec![0f32; t * e];
        for i in 0..t {
            let (cur, post, comb) = core.hc_pre(&x[i], &layer.hc_attn);
            rms_norm_weighted(
                &cur,
                &layer.attn_norm,
                hp.eps,
                &mut normed[i * e..(i + 1) * e],
            );
            attn_hc.push((post, comb));
        }
        let sc = core.layer_rope(il);
        let mut qs: Vec<Vec<f32>> = Vec::with_capacity(t);
        let mut kvs: Vec<Vec<f32>> = Vec::with_capacity(t);
        for (i, (_qr, mut q, kv_raw)) in core.project_chunk(il, &normed, t).into_iter().enumerate()
        {
            let pos = pos0 + i as u32;
            for h in 0..nh {
                let head = &mut q[h * d..(h + 1) * d];
                let src = head.to_vec();
                rms_norm(&src, hp.eps, head);
                core.rope_tail(head, pos, &sc, false);
            }
            let mut kv = vec![0f32; d];
            rms_norm_weighted(&kv_raw, &layer.kv_norm, hp.eps, &mut kv);
            core.rope_tail(&mut kv, pos, &sc, false);
            qs.push(q);
            kvs.push(kv);
        }
        let rows: Vec<&[f32]> = win
            .iter()
            .map(|(_, k)| k.as_slice())
            .chain(kvs.iter().map(Vec::as_slice))
            .collect();
        let scale = 1.0 / (d as f32).sqrt();
        let mut att = vec![0f32; t * nh * d];
        att.par_chunks_mut(d).enumerate().for_each(|(idx, out)| {
            let (i, h) = (idx / nh, idx % nh);
            let qh = &qs[i][h * d..(h + 1) * d];
            let mut scores: Vec<f32> = rows.iter().map(|r| dot(qh, r) * scale).collect();
            softmax_with_sink(&mut scores, layer.sinks[h]);
            for (r, &p) in rows.iter().zip(&scores) {
                for (o, &v) in out.iter_mut().zip(*r) {
                    *o += p * v;
                }
            }
            core.rope_tail(out, pos0 + i as u32, &sc, true);
        });
        let attn_out = core.out_proj_chunk(il, &att, t);
        let mut mixed = Vec::with_capacity(t);
        let mut ffn_hc = Vec::with_capacity(t);
        let mut ffn_in = vec![0f32; t * e];
        for i in 0..t {
            let ao = &attn_out[i * e..(i + 1) * e];
            ensure_finite(ao, il, "drafter attention output")?;
            let m = core.hc_post(ao, &x[i], &attn_hc[i].0, &attn_hc[i].1);
            let (cur, post, comb) = core.hc_pre(&m, &layer.hc_ffn);
            rms_norm_weighted(
                &cur,
                &layer.ffn_norm,
                hp.eps,
                &mut ffn_in[i * e..(i + 1) * e],
            );
            ffn_hc.push((post, comb));
            mixed.push(m);
        }
        let ffn = core.ffn_chunk(il, &ffn_in, tokens);
        for i in 0..t {
            let out = core.hc_post(
                &ffn[i * e..(i + 1) * e],
                &mixed[i],
                &ffn_hc[i].0,
                &ffn_hc[i].1,
            );
            ensure_finite(&out, il, "drafter layer output")?;
            x[i] = out;
        }
        Ok(())
    }
}

/// The DSpark drafter as a [`Drafter`] for the decode loop (spec S25-R006): it is fed the target's taps of every position the loop commits or
/// reads ([`Drafter::observe_residuals`]) and proposes the block that follows the pending token. The text never depends on it (S06-R001).
pub struct DsparkDrafter<'d, 'a> {
    dspark: &'d Dspark<'a>,
    st: DsparkState,
    /// Every committed token, the pending one (not yet read by the target) last.
    history: Vec<u32>,
    /// Positions whose taps were injected: the position the pending token sits at.
    injected: u32,
    min_conf: f32,
    proposed: usize,
    accepted: usize,
    /// Injections that failed: after the first, the taps no longer line up with the positions and the drafter proposes nothing.
    failures: usize,
}

impl<'d, 'a> DsparkDrafter<'d, 'a> {
    /// A fresh drafter over `dspark`; `min_conf` is the confidence below which a block is cut (0 cuts nothing, S25-R005).
    #[must_use]
    pub fn new(dspark: &'d Dspark<'a>, min_conf: f32) -> Self {
        Self {
            st: dspark.new_state(),
            dspark,
            history: Vec::new(),
            injected: 0,
            min_conf,
            proposed: 0,
            accepted: 0,
            failures: 0,
        }
    }

    /// Injections of the target's taps that failed (a malformed row): the drafter then proposes nothing for the rest of the request.
    #[must_use]
    pub fn failures(&self) -> usize {
        self.failures
    }

    /// Drafts proposed and drafts the loop kept so far.
    #[must_use]
    pub fn stats(&self) -> (usize, usize) {
        (self.proposed, self.accepted)
    }
}

impl crate::speculate::Drafter for DsparkDrafter<'_, '_> {
    fn observe(&mut self, token: u32) {
        self.history.push(token);
    }

    fn propose(&mut self, max_draft: usize) -> Vec<u32> {
        // the pending token (the last observed) is the anchor; every position before it must have its taps in
        let Some(&anchor) = self.history.last() else {
            return Vec::new();
        };
        if self.injected == 0 || self.history.len() != self.injected as usize + 1 {
            return Vec::new();
        }
        match self
            .dspark
            .draft(&self.st, anchor, self.injected, max_draft, self.min_conf)
        {
            Ok(d) => {
                self.proposed += d.tokens.len();
                d.tokens
            }
            // a drafter failure costs the draft, never the text
            Err(_) => Vec::new(),
        }
    }

    fn on_round(&mut self, accepted: usize, _committed: &[u32]) {
        self.accepted += accepted;
    }

    fn wants_residuals(&self) -> bool {
        true
    }

    fn observe_residuals(&mut self, rows: &[f32]) {
        match self.dspark.inject(&mut self.st, rows, self.injected) {
            Ok(()) => {
                self.injected += (rows.len()
                    / (self.dspark.target_layers.len() * self.dspark.core.hp.n_embd))
                    as u32
            }
            Err(_) => self.failures += 1,
        }
    }
}
