//! The Ternary Bonsai MTP draft head on the Vulkan engine (the `blk.{n_layer}.nextn.*` block; the port of `strata-hip`'s `model35/mtp.rs`,
//! ADR 0045/0047).
//!
//! One extra decoder block predicts the token after the one just sampled: its input row at position `q` is
//! `eh_proj([enorm(embed(token_q)), hnorm(h_{q-1})])` with `h` the main model's final normed hidden state, then a gated attention layer with
//! its **own KV cache** (cell `q - 1`: position 0 has no row), a SwiGLU FFN, the head's own norm and the main output matrix. The block's
//! matrices are Q4_0 (the main model's are 2-bit): `matvec_q4_q8.comp`. The engine keeps the final hidden rows it has fed (position, token,
//! hidden state) on the device, so a round's proposal is one batched call over the rows since the last one plus the anchor (the sampled
//! token), then single-row chain steps on the head's own output. Verification by the main model decides every emitted token: a poor draft
//! costs speed, never output.
use rayon::prelude::*;
use strata_gguf::{GgmlType, GgufSet};

use super::{
    Bind, Buffer, HostBuffer, KvKind, KvView, VkBonsai, VkError, err, f32_tensor, pc, rope_pairs,
};
use crate::Pipeline;

/// Draft rows per forward call (scratch size). 64: the matvec reads each weight block once per call, so a larger block means fewer passes over the
/// head's 230 MB of weights and fewer submissions (8k-token prompt catch-up: 1.59 s with 16 rows and a per-token matvec, 0.48 s now).
const R: usize = 64;
// the head quantises `R` rows into the shared int8 activation scratch (`Scratch::xq8`, `xmeta`): it must hold them
const _: () = assert!(R <= super::QUANT_ROWS);
/// Fed rows held until the next proposal.
pub(super) const PEND: usize = 256;
/// Bytes of one repacked Q4_0 block (one scale word and four words of nibbles).
const Q4_BLOCK: usize = 20;

/// A Q4_0 matrix in the device layout of `matvec_q4_q8.comp`: `n` rows of `k` weights.
pub(super) struct Q4Mat {
    buf: Buffer,
    n: usize,
    k: usize,
}

fn q4_bytes(set: &GgufSet, name: &str, n: usize, k: usize) -> Result<Vec<u8>, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| err(format!("{name}: missing")))?;
    if info.ty != GgmlType::Q4_0 || info.dims != [k as u64, n as u64] || !k.is_multiple_of(32) {
        return Err(err(format!(
            "{name}: want Q4_0 [{k}, {n}], have {:?} {:?}",
            info.ty, info.dims
        )));
    }
    let bytes = set
        .tensor_data(name)
        .map_err(|e| err(format!("{name}: {e}")))?;
    let mut out = vec![0u8; n * (k / 32) * Q4_BLOCK];
    out.par_chunks_mut(Q4_BLOCK)
        .zip(bytes.par_chunks(18))
        .for_each(|(o, b)| {
            o[..2].copy_from_slice(&b[..2]);
            o[4..].copy_from_slice(&b[2..18]);
        });
    Ok(out)
}

/// The draft head's weights, scratch and the bookkeeping of the rows it has seen.
pub(super) struct Mtp {
    mv: Pipeline,
    /// `matvec_q4_q8_cols.comp`: the same matvec for several tokens at once (each weight block read once).
    mv_cols: Pipeline,
    /// The same for 17..=64 tokens (`matvec_q4_q8_cols64.comp`).
    mv_cols64: Pipeline,
    argmax: Pipeline,
    /// The greedy token of the last pick, written by `argmax_f32.comp` and read by the host.
    idx: HostBuffer,
    eh: Q4Mat,
    q: Q4Mat,
    k: Q4Mat,
    v: Q4Mat,
    o: Q4Mat,
    gate: Q4Mat,
    up: Q4Mat,
    down: Q4Mat,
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
    e_in: HostBuffer,
    cs: HostBuffer,
    h_in: Buffer,
    e_n: Buffer,
    h_n: Buffer,
    cat: Buffer,
    cur: Buffer,
    xn: Buffer,
    qfull: Buffer,
    qraw: Buffer,
    gate_a: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qn: Buffer,
    kn: Buffer,
    qrot: Buffer,
    qg: Buffer,
    og: Buffer,
    att: Buffer,
    mixed: Buffer,
    mixed2: Buffer,
    g: Buffer,
    u: Buffer,
    act: Buffer,
    ffn: Buffer,
    ffn2: Buffer,
    /// The normed output of the last draft row: the chain's next hidden input.
    hout: Buffer,
    xh1: Buffer,
    /// The hidden state of the position just before the first pending row.
    prev_h: Buffer,
    /// The main model's final normed hidden rows of the pending positions.
    pub(super) pend_h: Buffer,
    /// Longest draft chain.
    pub(super) k_max: usize,
    /// Positions `1..=cells` have true cells.
    cells: usize,
    pend_pos0: usize,
    /// Rows per catch-up call (at most [`R`]); `STRATA_MTP_BLOCK` overrides it for diagnostics (1 = the single-row path throughout).
    block: usize,
    pend_tok: Vec<u32>,
    have_prev: bool,
    /// Draft rounds, for the log.
    pub(super) proposals: u64,
}

/// Where a draft row's hidden input comes from.
#[derive(Clone, Copy)]
enum HSrc {
    /// The hidden state before the first pending row.
    Prev,
    /// Pending row `i`.
    Pend(usize),
    /// The previous draft row's output (the chain).
    Chain,
}

impl Mtp {
    /// Forgets the sequence (a new request).
    pub(super) fn reset(&mut self) {
        self.cells = 0;
        self.pend_pos0 = 0;
        self.pend_tok.clear();
        self.have_prev = false;
    }
}

impl VkBonsai<'_> {
    /// Loads the MTP draft head from `set` (the main file when it carries `blk.{n_layer}.nextn.*`) for drafts of up to `k` tokens.
    ///
    /// # Errors
    /// [`VkError`] for a file without the head, tensors of another type than Q4_0, or an allocation failure.
    pub fn arm_mtp(&mut self, set: &GgufSet, k: usize) -> Result<(), VkError> {
        if !(1..=7).contains(&k) {
            return Err(err("the MTP head drafts 1 to 7 tokens"));
        }
        let hp = self.model.hp.clone();
        let il = hp.n_layer;
        let name = |s: &str| format!("blk.{il}.{s}");
        if set.tensor_info(&name("nextn.eh_proj.weight")).is_none() {
            return Err(err("the file carries no MTP head"));
        }
        let vk = &self.vk;
        let (e, nh, nkv, hd) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim);
        let (qdim, kvdim, ff) = (nh * hd, nkv * hd, hp.n_ff);
        let q4 = |s: &str, n: usize, kk: usize| -> Result<Q4Mat, VkError> {
            let bytes = q4_bytes(set, &name(s), n, kk)?;
            let buf = vk.buffer(bytes.len() as u64)?;
            vk.upload(&buf, &bytes)?;
            Ok(Q4Mat { buf, n, k: kk })
        };
        let vec = |s: &str, n: usize| -> Result<Buffer, VkError> {
            let v = f32_tensor(set, &name(s), n)?;
            let b = vk.buffer(4 * n as u64)?;
            vk.upload(
                &b,
                &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
            )?;
            Ok(b)
        };
        let f = |n: usize| vk.buffer(4 * n as u64);
        // the head's own cache is f32, or f16 when the main cache is f16 or int8 (the head kernels follow, `Pipes::head`)
        let kvb: u64 = if self.kv == KvKind::F32 { 4 } else { 2 };
        let g = nh / nkv;
        let rpad = (R * g).div_ceil(128) * 128;
        let m = Mtp {
            mv: vk.pipeline(
                crate::shader("matvec_q4_q8").ok_or_else(|| {
                    err("shader matvec_q4_q8: glslc was not available at build time")
                })?,
                4,
                12,
                Some(32),
            )?,
            mv_cols: vk.pipeline(
                crate::shader("matvec_q4_q8_cols").ok_or_else(|| {
                    err("shader matvec_q4_q8_cols: glslc was not available at build time")
                })?,
                4,
                12,
                Some(32),
            )?,
            mv_cols64: vk.pipeline(
                crate::shader("matvec_q4_q8_cols64").ok_or_else(|| {
                    err("shader matvec_q4_q8_cols64: glslc was not available at build time")
                })?,
                4,
                12,
                Some(32),
            )?,
            argmax: vk.pipeline(
                crate::shader("argmax_f32").ok_or_else(|| {
                    err("shader argmax_f32: glslc was not available at build time")
                })?,
                2,
                4,
                None,
            )?,
            idx: vk.host_buffer_mapped(16)?,
            eh: q4("nextn.eh_proj.weight", e, 2 * e)?,
            q: q4("attn_q.weight", 2 * qdim, e)?,
            k: q4("attn_k.weight", kvdim, e)?,
            v: q4("attn_v.weight", kvdim, e)?,
            o: q4("attn_output.weight", e, qdim)?,
            gate: q4("ffn_gate.weight", ff, e)?,
            up: q4("ffn_up.weight", ff, e)?,
            down: q4("ffn_down.weight", e, ff)?,
            enorm: vec("nextn.enorm.weight", e)?,
            hnorm: vec("nextn.hnorm.weight", e)?,
            attn_norm: vec("attn_norm.weight", e)?,
            post_norm: vec("post_attention_norm.weight", e)?,
            q_norm: vec("attn_q_norm.weight", hd)?,
            k_norm: vec("attn_k_norm.weight", hd)?,
            head_norm: vec("nextn.shared_head_norm.weight", e)?,
            kc: vk.buffer(kvb * (self.max_ctx * kvdim) as u64)?,
            vc: vk.buffer(kvb * (self.max_ctx * kvdim) as u64)?,
            e_in: vk.host_buffer_mapped(4 * (R * e) as u64)?,
            cs: vk.host_buffer_mapped(4 * (R * hp.n_rot) as u64)?,
            h_in: f(R * e)?,
            e_n: f(R * e)?,
            h_n: f(R * e)?,
            cat: f(R * 2 * e)?,
            cur: f(R * e)?,
            xn: f(R * e)?,
            qfull: f(R * 2 * qdim)?,
            qraw: f(R * qdim)?,
            gate_a: f(R * qdim)?,
            kraw: f(R * kvdim)?,
            vraw: f(R * kvdim)?,
            qn: f(R * qdim)?,
            kn: f(R * kvdim)?,
            qrot: f(R * qdim)?,
            qg: f(nkv * rpad * hd)?,
            og: f(nkv * rpad * hd)?,
            att: f(R * qdim)?,
            mixed: f(R * e)?,
            mixed2: f(R * e)?,
            g: f(R * ff)?,
            u: f(R * ff)?,
            act: f(R * ff)?,
            ffn: f(R * e)?,
            ffn2: f(R * e)?,
            hout: f(e)?,
            xh1: f(e)?,
            prev_h: f(e)?,
            pend_h: f(PEND * e)?,
            k_max: k,
            cells: 0,
            pend_pos0: 0,
            block: std::env::var("STRATA_MTP_BLOCK")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map_or(R, |b| b.clamp(1, R)),
            pend_tok: Vec::new(),
            have_prev: false,
            proposals: 0,
        };
        self.mtp = Some(Box::new(m));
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

    /// Before a chunk of `n` tokens at `pos0` is run: makes room in the pending rows (a contiguous overflow is turned into cells, a gap
    /// drops the older rows) and says where in `pend_h` the chunk's hidden rows go.
    pub(super) fn mtp_prepare(&mut self, n: usize, pos0: usize) -> Result<(), VkError> {
        let Some(mut m) = self.mtp.take() else {
            return Ok(());
        };
        // a rewind inside the pending rows (a rejected window rolled back and its kept rows fed again): the rows from `pos0` on are replaced
        if pos0 >= m.pend_pos0 && pos0 < m.pend_pos0 + m.pend_tok.len() {
            m.pend_tok.truncate(pos0 - m.pend_pos0);
        }
        let contiguous = m.pend_tok.is_empty() || m.pend_pos0 + m.pend_tok.len() == pos0;
        let r = if contiguous && m.pend_tok.len() + n > PEND {
            self.mtp_catch_up(&mut m, None).map(|_| ())
        } else {
            if !contiguous {
                m.pend_tok.clear();
                m.have_prev = false;
            }
            Ok(())
        };
        if m.pend_tok.is_empty() {
            m.pend_pos0 = pos0;
        }
        self.rec_at.set(m.pend_tok.len());
        self.mtp = Some(m);
        r
    }

    /// After a chunk ran: its tokens are now pending rows.
    pub(super) fn mtp_after(&mut self, tokens: &[u32]) {
        if let Some(m) = self.mtp.as_mut() {
            m.pend_tok.extend_from_slice(tokens);
        }
    }

    /// One draft-block forward over `tokens.len()` (at most [`R`]) consecutive positions starting at `q0`, with the hidden inputs given by
    /// `srcs`. Writes the cells `q0 - 1 ..`, leaves the last row's normed output in `m.hout` and, with `pick`, returns the greedy token
    /// after it.
    #[allow(clippy::too_many_lines)] // one block, top to bottom
    fn mtp_forward(
        &self,
        m: &mut Mtp,
        tokens: &[u32],
        q0: usize,
        srcs: &[HSrc],
        pick: bool,
    ) -> Result<Option<u32>, VkError> {
        let hp = &self.model.hp;
        let (e, nh, nkv, hd) = (hp.n_embd, hp.n_head, hp.n_head_kv, hp.head_dim);
        let (qdim, kvdim, ff) = (nh * hd, nkv * hd, hp.n_ff);
        let n = tokens.len();
        debug_assert!((1..=R).contains(&n) && srcs.len() == n);
        // the embedding rows are dequantised on the host: in parallel for a block (a prompt catch-up is thousands of rows)
        let model = &self.model;
        let rows: Vec<Vec<f32>> = tokens
            .par_iter()
            .map(|&t| model.embed(t, None).map_err(|x| err(x.to_string())))
            .collect::<Result<_, _>>()?;
        let mut emb = Vec::with_capacity(n * e * 4);
        for row in &rows {
            emb.extend(row.iter().flat_map(|v| v.to_le_bytes()));
        }
        m.e_in.write(0, &emb)?;
        let mut cs = Vec::with_capacity(n * hp.n_rot * 4);
        for i in 0..n {
            for v in rope_pairs(
                hp.n_rot,
                (q0 + i) as u32,
                hp.rope_base,
                self.rope_sections.as_ref(),
            ) {
                cs.extend(v.to_le_bytes());
            }
        }
        m.cs.write(0, &cs)?;
        let cell0 = q0 - 1;
        let mut rec = self.vk.record()?;
        let rb = 4 * e as u64;
        // hidden inputs
        for (j, s) in srcs.iter().enumerate() {
            let (src, off) = match *s {
                HSrc::Prev => (&m.prev_h, 0),
                HSrc::Pend(i) => (&m.pend_h, i as u64 * rb),
                HSrc::Chain => (&m.hout, 0),
            };
            self.vk.copy_range(
                &mut rec,
                Bind::range(src, off, rb),
                Bind::range(&m.h_in, j as u64 * rb, rb),
                rb,
            );
        }
        self.vk.barrier(&mut rec);
        // the activations are quantised to int8 once per use (`qz`), then every matrix reads them (`mv`)
        let qz = |rec: &mut crate::Recorder, x: &Buffer, width: usize| self.quant(rec, x, n, width);
        let mv = |rec: &mut crate::Recorder, w: &Q4Mat, y: &Buffer| {
            let binds = [
                Bind::all(&w.buf),
                Bind::all(&self.sc.xq8),
                Bind::all(&self.sc.xmeta),
                Bind::all(y),
            ];
            let consts = pc(&[w.n as u32, w.k as u32, n as u32]);
            if n > 16 {
                self.d(rec, &m.mv_cols64, &binds, &consts, [(w.n / 8) as u32, 1, 1])
            } else if n > 1 {
                // several tokens: one pass over the weights
                self.d(rec, &m.mv_cols, &binds, &consts, [(w.n / 8) as u32, 1, 1])
            } else {
                self.d(rec, &m.mv, &binds, &consts, [(w.n / 8) as u32, 1, 1])
            }
        };
        self.rmsnorm(&mut rec, Bind::all(m.e_in.buffer()), &m.enorm, &m.e_n, e, n)?;
        self.rmsnorm(&mut rec, Bind::all(&m.h_in), &m.hnorm, &m.h_n, e, n)?;
        for j in 0..n as u64 {
            self.vk.copy_range(
                &mut rec,
                Bind::range(&m.e_n, j * rb, rb),
                Bind::range(&m.cat, 2 * j * rb, rb),
                rb,
            );
            self.vk.copy_range(
                &mut rec,
                Bind::range(&m.h_n, j * rb, rb),
                Bind::range(&m.cat, (2 * j + 1) * rb, rb),
                rb,
            );
        }
        self.vk.barrier(&mut rec);
        qz(&mut rec, &m.cat, 2 * e)?;
        mv(&mut rec, &m.eh, &m.cur)?;
        // attention with its own cache: cell `q - 1` holds position `q`
        self.rmsnorm(&mut rec, Bind::all(&m.cur), &m.attn_norm, &m.xn, e, n)?;
        qz(&mut rec, &m.xn, e)?;
        mv(&mut rec, &m.q, &m.qfull)?;
        mv(&mut rec, &m.k, &m.kraw)?;
        mv(&mut rec, &m.v, &m.vraw)?;
        self.d(
            &mut rec,
            &self.pipes.split,
            &[
                Bind::all(&m.qfull),
                Bind::all(&m.qraw),
                Bind::all(&m.gate_a),
            ],
            &pc(&[nh as u32, hd as u32, n as u32]),
            [(n * qdim).div_ceil(64) as u32, 1, 1],
        )?;
        self.rmsnorm(&mut rec, Bind::all(&m.qraw), &m.q_norm, &m.qn, hd, n * nh)?;
        self.rmsnorm(&mut rec, Bind::all(&m.kraw), &m.k_norm, &m.kn, hd, n * nkv)?;
        let rp = |rows: usize, stride: usize, pos: usize| {
            pc(&[
                rows as u32,
                hd as u32,
                hp.n_rot as u32,
                stride as u32,
                pos as u32,
                n as u32,
            ])
        };
        self.d(
            &mut rec,
            &self.pipes.rope,
            &[
                Bind::all(&m.qn),
                Bind::all(m.cs.buffer()),
                Bind::all(&m.qrot),
            ],
            &rp(nh, qdim, 0),
            [(n * qdim).div_ceil(64) as u32, 1, 1],
        )?;
        self.d(
            &mut rec,
            &self.pipes.head.rope_k,
            &[Bind::all(&m.kn), Bind::all(m.cs.buffer()), Bind::all(&m.kc)],
            &rp(nkv, kvdim, cell0),
            [(n * kvdim).div_ceil(64) as u32, 1, 1],
        )?;
        self.d(
            &mut rec,
            &self.pipes.head.copy_rows,
            &[Bind::all(&m.vraw), Bind::all(&m.vc)],
            &pc(&[(n * kvdim) as u32, kvdim as u32, cell0 as u32]),
            [(n * kvdim).div_ceil(256) as u32, 1, 1],
        )?;
        let scale = 1.0 / (hd as f32).sqrt();
        if n > 1 && hd == 256 && nh % nkv == 0 {
            let g = nh / nkv;
            let (r, rpad) = (n * g, (n * g).div_ceil(128) * 128);
            let pk = pc(&[nh as u32, nkv as u32, hd as u32, n as u32, rpad as u32]);
            self.d(
                &mut rec,
                &self.pipes.q_pack,
                &[Bind::all(&m.qrot), Bind::all(&m.qg)],
                &pk,
                [(nkv * rpad * hd).div_ceil(256) as u32, 1, 1],
            )?;
            self.attn_coop_rows(
                &mut rec,
                (&m.qg, KvView::plain(&m.kc, &m.vc, true), &m.og),
                (nh, nkv),
                (cell0, n, r, rpad),
                scale,
            )?;
            self.d(
                &mut rec,
                &self.pipes.attn_unpack,
                &[Bind::all(&m.og), Bind::all(&m.gate_a), Bind::all(&m.att)],
                &pk,
                [(n * qdim).div_ceil(256) as u32, 1, 1],
            )?;
        } else {
            self.attn_rows(
                &mut rec,
                (&m.qrot, KvView::plain(&m.kc, &m.vc, true), &m.att),
                (nh, nkv, hd),
                cell0,
                scale,
                n,
            )?;
            self.d(
                &mut rec,
                &self.pipes.sgate,
                &[Bind::all(&m.att), Bind::all(&m.gate_a)],
                &pc(&[(n * qdim) as u32]),
                [(n * qdim).div_ceil(64) as u32, 1, 1],
            )?;
        }
        qz(&mut rec, &m.att, qdim)?;
        mv(&mut rec, &m.o, &m.mixed)?;
        self.add(&mut rec, &m.mixed, &m.cur, &m.mixed2, n * e)?;
        self.rmsnorm(&mut rec, Bind::all(&m.mixed2), &m.post_norm, &m.xn, e, n)?;
        qz(&mut rec, &m.xn, e)?;
        mv(&mut rec, &m.gate, &m.g)?;
        mv(&mut rec, &m.up, &m.u)?;
        self.d(
            &mut rec,
            &self.pipes.silu_mul,
            &[Bind::all(&m.g), Bind::all(&m.u), Bind::all(&m.act)],
            &pc(&[(n * ff) as u32]),
            [(n * ff).div_ceil(64) as u32, 1, 1],
        )?;
        qz(&mut rec, &m.act, ff)?;
        mv(&mut rec, &m.down, &m.ffn)?;
        self.add(&mut rec, &m.ffn, &m.mixed2, &m.ffn2, n * e)?;
        // the head: its own norm (kept as the next chain input), the main head's transform, the main output matrix
        let last = Bind::range(&m.ffn2, (n as u64 - 1) * rb, rb);
        self.rmsnorm(&mut rec, last, &m.head_norm, &m.hout, e, 1)?;
        if pick {
            let sc = &self.sc;
            self.hadamard_quant(&mut rec, &self.head_site, &m.hout, &m.xh1, 1)?;
            self.gemm(
                &mut rec,
                &self.head,
                Bind::all(&sc.xq),
                Bind::all(&m.xh1),
                Bind::all(&sc.logits),
                1,
            )?;
            self.d(
                &mut rec,
                &m.argmax,
                &[Bind::all(&sc.logits), Bind::all(m.idx.buffer())],
                &pc(&[hp.n_vocab as u32]),
                [1, 1, 1],
            )?;
            self.vk.barrier(&mut rec);
        }
        let done = self.vk.finish(&rec).and_then(|()| self.vk.submit(&rec));
        self.vk.free_recorder(rec);
        done?;
        if !pick {
            return Ok(None);
        }
        let raw = m.idx.read(0, 4)?;
        Ok(Some(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])))
    }

    /// Turns the pending rows (and, with `anchor`, the sampled token at the current position) into cells, in calls of at most [`R`] rows;
    /// returns the greedy token after the anchor.
    fn mtp_catch_up(&mut self, m: &mut Mtp, anchor: Option<u32>) -> Result<Option<u32>, VkError> {
        let e = self.model.hp.n_embd;
        let pos = self.pos;
        // the committed pending rows (rewinds drop the ones past the position)
        let valid = pos.saturating_sub(m.pend_pos0).min(m.pend_tok.len());
        m.pend_tok.truncate(valid);
        // rows: (position, token, source of the hidden input)
        let mut rows: Vec<(usize, u32, HSrc)> = Vec::new();
        for i in 0..valid {
            let q = m.pend_pos0 + i;
            if q == 0 || q <= m.cells {
                continue;
            }
            if i == 0 && !m.have_prev {
                continue;
            }
            rows.push((
                q,
                m.pend_tok[i],
                i.checked_sub(1).map_or(HSrc::Prev, HSrc::Pend),
            ));
        }
        if let Some(t) = anchor {
            let src = if valid > 0 {
                Some(HSrc::Pend(valid - 1))
            } else if m.have_prev && m.pend_pos0 == pos {
                Some(HSrc::Prev)
            } else {
                None
            };
            let Some(src) = src else {
                return Ok(None);
            };
            if pos > 0 {
                rows.push((pos, t, src));
            }
        }
        let mut last_pick = None;
        let total = rows.len();
        let mut at = 0;
        while at < total {
            let take = (total - at).min(m.block);
            let chunk = &rows[at..at + take];
            let toks: Vec<u32> = chunk.iter().map(|r| r.1).collect();
            let srcs: Vec<HSrc> = chunk.iter().map(|r| r.2).collect();
            let pick = anchor.is_some() && at + take == total;
            last_pick = self.mtp_forward(m, &toks, chunk[0].0, &srcs, pick)?;
            at += take;
        }
        // everything pending is a cell now; the newest hidden state becomes the next round's `prev_h`
        if valid > 0 {
            let mut rec = self.vk.record()?;
            let rb = 4 * e as u64;
            self.vk.copy_range(
                &mut rec,
                Bind::range(&m.pend_h, (valid as u64 - 1) * rb, rb),
                Bind::all(&m.prev_h),
                rb,
            );
            self.vk.barrier(&mut rec);
            let done = self.vk.finish(&rec).and_then(|()| self.vk.submit(&rec));
            self.vk.free_recorder(rec);
            done?;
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

    /// Proposes up to `k` draft tokens to follow `next` (the token just sampled, not yet fed): the greedy chain of the MTP head.
    ///
    /// # Errors
    /// [`VkError`] on a device failure; the draft state is then unreliable but the model's is not.
    pub fn mtp_propose(&mut self, next: u32, k: usize) -> Result<Vec<u32>, VkError> {
        let Some(mut m) = self.mtp.take() else {
            return Ok(Vec::new());
        };
        let r = self.mtp_propose_with(&mut m, next, k);
        self.mtp = Some(m);
        r
    }

    fn mtp_propose_with(&mut self, m: &mut Mtp, next: u32, k: usize) -> Result<Vec<u32>, VkError> {
        let k = k.min(m.k_max);
        let pos = self.pos;
        let Some(first) = self.mtp_catch_up(m, Some(next))? else {
            return Ok(Vec::new());
        };
        let mut drafts = vec![first];
        // chain: the head's own output feeds the next step (cells past the anchor are speculative and are rewritten next round)
        for j in 1..k {
            if pos + j >= self.max_ctx {
                break;
            }
            let Some(t) = self.mtp_forward(m, &[drafts[j - 1]], pos + j, &[HSrc::Chain], true)?
            else {
                break;
            };
            drafts.push(t);
        }
        m.proposals += 1;
        Ok(drafts)
    }
}
