//! QSA sparse selection on the device (spec S19-R110..R112, S04-R020/R060): the device twin of `strata_engine::qsa`.
//!
//! A `qwen4exp` attention layer with a compress ratio `r > 0` keeps one raw indexer key per cell, pools every complete
//! block of `r` cells (mean) and normalises and rotates the pooled vector once. The query scores every complete past
//! block with `sum over heads of relu(q_head . pooled_block)`; the best blocks fill a budget of `top_k + r - 1` cells
//! and the incomplete tail is always visible. Inside the budget every cell is selected and the layer is plain dense
//! attention (S04-R061). [`QsaDev::push`] appends the key of one token, pools the block it completes, and (past the
//! budget) computes the query, the block scores and their ranks on the device; the caller masks its attention with
//! [`QsaSelect`] and the ranks buffer.
//!
//! The arithmetic mirrors the CPU order: the block's raw rows are added in order and scaled once; the pooled vector is
//! normalised as `(v * scale) * gain` and rotated with the host angle table (the query takes the model's imrope
//! sections, the keys none, as `qsa::IndexCache::append`); a score is the CPU's eight-lane `dot_f32` over `dim` values
//! per head, relu per head, the heads summed in order; a rank is the CPU's sort order (score descending, equal scores by
//! lower block index).

use strata_engine::rope::Sections;

use crate::delta::{act_in, quantise};
use crate::gattn::rope_pairs;
use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Graph, Step};
use crate::kquant::WeightKind;
use crate::layer::{check_len, check_matrix};
use crate::ops::{Ops, pipeline};
use crate::scratch::QuantPair;

/// Shape of one layer's indexer (S19-R110).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaShape {
    /// Model width (the input of the projections).
    pub n_embd: usize,
    /// Indexer query heads.
    pub n_head: usize,
    /// Indexer key length (values per key; a multiple of 8, at most 256).
    pub dim: usize,
    /// Cell budget in whole blocks (`top_k + ratio - 1` cells are attended).
    pub top_k: usize,
    /// Cells per block.
    pub ratio: usize,
    /// Rotated dimensions per key and query head (even, at most `dim`).
    pub n_rot: usize,
    /// RMS epsilon of the indexer norms.
    pub eps: f32,
    /// KV cache capacity in cells.
    pub max_ctx: usize,
    /// RoPE frequency base.
    pub rope_base: f32,
}

impl QsaShape {
    /// Cells attended once the context outgrows the budget (S04-R060).
    #[must_use]
    pub fn width(&self) -> usize {
        self.top_k + self.ratio - 1
    }

    /// The most complete blocks a context of `max_ctx` cells can have.
    #[must_use]
    pub fn max_blocks(&self) -> usize {
        self.max_ctx / self.ratio
    }
}

/// One indexer projection as the device takes it (S19-R110, S19-R113): the file bytes of a kind with a device kernel,
/// or exact f32 values dequantised on the host from F16/BF16 (the form the PLE and hyper-connection blocks use).
#[derive(Clone, Copy)]
pub enum QsaMatrix<'a> {
    /// Raw GGUF bytes of a weight kind the device multiplies directly (an integer kind or F32).
    Kind {
        /// The bytes, as stored in the file.
        bytes: &'a [u8],
        /// The weight kind.
        kind: WeightKind,
    },
    /// F16 or BF16, dequantised exactly to f32 on the host; the projection rounds its input to that type first.
    Dense16 {
        /// `rows * cols` values, row-major.
        values: &'a [f32],
        /// `true` for BF16, `false` for F16.
        bf16: bool,
    },
}

impl QsaMatrix<'_> {
    /// The bytes this matrix occupies on the device.
    pub(crate) fn device_bytes(&self) -> u64 {
        match self {
            Self::Kind { bytes, .. } => bytes.len() as u64,
            Self::Dense16 { values, .. } => 4 * values.len() as u64,
        }
    }
}

/// How a projection is multiplied on the device: by a weight kind (its own activation quantisation) or by a 16-bit
/// matrix dequantised to f32 (with the input rounded to that type).
#[derive(Clone, Copy)]
enum ProjForm {
    Kind(WeightKind),
    Bf16,
    F16,
}

/// The weights of one layer's indexer (S19-R110): `q_proj` is `[n_head * dim, n_embd]` and `k_proj` `[dim, n_embd]`;
/// the gains are f32.
#[derive(Clone, Copy)]
pub struct QsaWeights<'a> {
    /// Query projection.
    pub q_proj: QsaMatrix<'a>,
    /// Key projection.
    pub k_proj: QsaMatrix<'a>,
    /// Query RMS gain `[dim]`.
    pub q_norm: &'a [f32],
    /// Pooled-key RMS gain `[dim]`.
    pub k_norm: &'a [f32],
}

/// The mask of one sparse token (S19-R111): the ranks themselves are on the device
/// ([`QsaDev::rank_host`] reads them back for tests).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaSelect {
    /// Fully attended blocks are those with rank below this.
    pub whole: u32,
    /// The block with rank equal to `whole` contributes its first `rest` cells.
    pub rest: u32,
    /// Cells from here on are the incomplete tail (always attended).
    pub tail_start: u32,
    /// Total cells of the sequence (`pos + 1`).
    pub n_cells: u32,
}

/// A projection on the device: its weight buffer and how it is multiplied.
struct Proj {
    w: wgpu::Buffer,
    form: ProjForm,
}

/// Checks one indexer matrix against its shape (the counterpart of `layer::check_matrix` that knows the 16-bit form).
fn check_proj(name: &str, m: &QsaMatrix<'_>, rows: usize, cols: usize) -> Result<(), GpuError> {
    match m {
        QsaMatrix::Kind { bytes, kind } => check_matrix(name, bytes, rows, cols, *kind),
        QsaMatrix::Dense16 { values, .. } => {
            if cols == 0 || !cols.is_multiple_of(8) {
                return Err(GpuError::Shape(format!(
                    "{name}: {cols} columns is not a multiple of the 8-value rounding unit"
                )));
            }
            if values.len() != rows * cols {
                return Err(GpuError::Shape(format!(
                    "{name}: {} values for {rows} x {cols}",
                    values.len()
                )));
            }
            Ok(())
        }
    }
}

/// The compiled pipelines of the indexer's own ops.
struct Kernels {
    key: wgpu::ComputePipeline,
    score: wgpu::ComputePipeline,
    rank: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
}

impl Kernels {
    fn new(gpu: &Gpu) -> Self {
        Self {
            key: pipeline(gpu, "qsa_key", include_str!("shaders/qsa_key.wgsl"), "main"),
            score: pipeline(
                gpu,
                "qsa_score",
                include_str!("shaders/qsa_score.wgsl"),
                "main",
            ),
            rank: pipeline(
                gpu,
                "qsa_rank",
                include_str!("shaders/qsa_rank.wgsl"),
                "main",
            ),
            rope: pipeline(
                gpu,
                "qsa_rope",
                include_str!("shaders/gattn_rope.wgsl"),
                "main",
            ),
        }
    }
}

/// One layer's indexer on the device, with its raw and pooled key caches and the per-token selection.
pub struct QsaDev {
    shape: QsaShape,
    sections: Option<Sections>,
    kernels: Kernels,
    q_proj: Proj,
    k_proj: Proj,
    q_norm: wgpu::Buffer,
    k_norm: wgpu::Buffer,
    /// The quantised input of the projections (`n_embd` values).
    xq: QuantPair,
    /// The input rounded to F16/BF16 for a 16-bit projection (`n_embd` values).
    xr: wgpu::Buffer,
    /// Raw keys `[cell][dim]`, the CPU `IndexCache.raw`.
    raw: wgpu::Buffer,
    /// Pooled, normalised, rotated keys of the complete blocks `[block][dim]`, the CPU `IndexCache.pooled`.
    pooled: wgpu::Buffer,
    /// The block score of the last selection (`max_blocks` values).
    scores: wgpu::Buffer,
    /// The block rank of the last selection (`max_blocks` u32).
    rank: wgpu::Buffer,
    kraw: wgpu::Buffer,
    qraw: wgpu::Buffer,
    qn0: wgpu::Buffer,
    qn: wgpu::Buffer,
    /// The angle table of the current query (`n_rot`) and of the block-completing key (`n_rot`).
    cs_q: wgpu::Buffer,
    cs_k: wgpu::Buffer,
    tok: wgpu::Buffer,
}

impl QsaDev {
    /// Checks the shape and every weight (before any upload), uploads them, and allocates the caches (zeroed).
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a dimension a kernel cannot take (`dim` zero, over 256 or not a multiple of 8; `ratio`
    /// zero; `n_rot` odd, below 2 or over `dim`; non-positive `eps` or `rope_base`) or a matrix or gain of the wrong
    /// size or a kind that cannot hold its columns; the allocation errors.
    pub fn new(
        ops: &Ops,
        shape: QsaShape,
        sections: Option<Sections>,
        w: &QsaWeights,
    ) -> Result<Self, GpuError> {
        let gpu = ops.gpu();
        let s = shape;
        let bad = |m: String| Err(GpuError::Shape(m));
        if s.n_embd == 0 || s.n_head == 0 || s.dim == 0 || s.ratio == 0 || s.max_ctx == 0 {
            return bad("every dimension must be positive".into());
        }
        if s.top_k == 0 {
            return bad("indexer top_k must be positive".into());
        }
        if s.dim > 256 || !s.dim.is_multiple_of(8) {
            return bad(format!(
                "indexer dim {} must be a multiple of 8 and at most 256",
                s.dim
            ));
        }
        if s.n_rot < 2 || !s.n_rot.is_multiple_of(2) || s.n_rot > s.dim {
            return bad(format!(
                "n_rot {} must be even, at least 2 and at most dim {}",
                s.n_rot, s.dim
            ));
        }
        if !(s.eps > 0.0 && s.rope_base > 0.0 && s.rope_base.is_finite()) {
            return bad("eps and rope_base must be positive".into());
        }
        check_proj("indexer q_proj", &w.q_proj, s.n_head * s.dim, s.n_embd)?;
        check_proj("indexer k_proj", &w.k_proj, s.dim, s.n_embd)?;
        check_len("indexer q_norm", w.q_norm.len(), s.dim)?;
        check_len("indexer k_norm", w.k_norm.len(), s.dim)?;
        let kernels = Kernels::new(gpu);
        let (xq, _) = QuantPair::new(gpu, s.n_embd)?;
        let f32s = |n: usize| ops.buf_zero(n.max(1) as u64 * 4);
        let blocks = s.max_blocks().max(1);
        let proj = |m: QsaMatrix| -> Result<Proj, GpuError> {
            let (w, form) = match m {
                QsaMatrix::Kind { bytes, kind } => (gpu.upload(bytes), ProjForm::Kind(kind)),
                QsaMatrix::Dense16 { values, bf16 } => (
                    ops.buf_f32(values)?,
                    if bf16 { ProjForm::Bf16 } else { ProjForm::F16 },
                ),
            };
            Ok(Proj { w, form })
        };
        if let Some(e) = gpu.take_pending_error() {
            return Err(e);
        }
        Ok(Self {
            shape,
            sections,
            kernels,
            q_proj: proj(w.q_proj)?,
            k_proj: proj(w.k_proj)?,
            q_norm: ops.buf_f32(w.q_norm)?,
            k_norm: ops.buf_f32(w.k_norm)?,
            xq,
            xr: f32s(s.n_embd)?,
            raw: f32s(s.max_ctx * s.dim)?,
            pooled: f32s(blocks * s.dim)?,
            scores: f32s(blocks)?,
            rank: ops.buf_zero(blocks as u64 * 4)?,
            kraw: f32s(s.dim)?,
            qraw: f32s(s.n_head * s.dim)?,
            qn0: f32s(s.n_head * s.dim)?,
            qn: f32s(s.n_head * s.dim)?,
            cs_q: f32s(s.n_rot)?,
            cs_k: f32s(s.n_rot)?,
            tok: gpu.uniform(&[0, 0, 0, 0]),
        })
    }

    /// The shape this indexer was built for.
    #[must_use]
    pub fn shape(&self) -> &QsaShape {
        &self.shape
    }

    /// Appends `y = W x` for one indexer projection: a weight kind through its own activation quantisation, or a
    /// 16-bit matrix through [`Ops::matvec_dense16`] (which rounds `x` to F16/BF16 first, as the CPU matrix does).
    fn proj(
        &self,
        ops: &Ops,
        g: &mut Graph,
        p: &Proj,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: usize,
    ) {
        let cols = self.shape.n_embd;
        match p.form {
            ProjForm::Kind(kind) => {
                quantise(ops, g, &self.xq, x, &[kind.act()], cols);
                let (qa, da) = act_in(&self.xq, x, kind.act());
                g.push(ops.matvec_kind(kind, &p.w, qa, da, y, rows as u32, cols as u32));
            }
            ProjForm::Bf16 => {
                ops.matvec_dense16(g, &p.w, x, &self.xr, y, rows as u32, cols as u32, true);
            }
            ProjForm::F16 => {
                ops.matvec_dense16(g, &p.w, x, &self.xr, y, rows as u32, cols as u32, false);
            }
        }
    }

    /// Appends one token's indexer work to `g`: the raw key of `input` at cell `pos`, the pooled key when the token
    /// completes a block, and (once the context outgrows the budget) the query, the block scores and their ranks.
    /// Returns the attention mask when the layer is sparse at this position, `None` while it is dense (inside the
    /// budget, every cell is attended, S04-R061). The angle tables and the token uniform are written now, so the graph
    /// must run before the next push.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `pos` is outside the cache; nothing is written then.
    pub fn push(
        &self,
        ops: &Ops,
        g: &mut Graph,
        input: &wgpu::Buffer,
        pos: usize,
    ) -> Result<Option<QsaSelect>, GpuError> {
        let s = self.shape;
        if pos >= s.max_ctx {
            return Err(GpuError::Shape(format!(
                "position {pos} is outside the indexer cache of {} cells",
                s.max_ctx
            )));
        }
        let gpu = ops.gpu();
        let p = pos as u32;
        let cells = pos + 1;
        gpu.write(
            &self.tok,
            &[p, p + 1, 0, 0]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        // the raw key of this token
        self.proj(ops, g, &self.k_proj, input, &self.kraw, s.dim);
        g.push(ops.copy_pos(&self.kraw, &self.raw, &self.tok, s.dim as u32));
        // a completed block: pool, normalise and rotate it at the block's first position
        if cells.is_multiple_of(s.ratio) {
            let block = (cells / s.ratio - 1) as u32;
            let first = block * s.ratio as u32;
            gpu.write(
                &self.cs_k,
                &f32_bytes(&rope_pairs(s.n_rot, first, s.rope_base, None)),
            );
            let params = gpu.uniform(&[
                s.dim as u32,
                s.ratio as u32,
                block,
                s.n_rot as u32,
                s.eps.to_bits(),
                0,
                0,
                0,
            ]);
            g.push(Step::new(
                gpu,
                &self.kernels.key,
                &[
                    (0, &self.raw),
                    (1, &self.k_norm),
                    (2, &self.cs_k),
                    (3, &self.pooled),
                    (4, &params),
                ],
                [1, 1, 1],
            ));
        }
        let width = s.width();
        if cells <= width {
            return Ok(None);
        }
        // the query: projection, per-head norm, partial rope at this position with the model's sections
        self.proj(ops, g, &self.q_proj, input, &self.qraw, s.n_head * s.dim);
        g.push(ops.rmsnorm(
            &self.qraw,
            &self.q_norm,
            &self.qn0,
            s.dim as u32,
            s.n_head as u32,
            s.eps,
        ));
        gpu.write(
            &self.cs_q,
            &f32_bytes(&rope_pairs(s.n_rot, p, s.rope_base, self.sections.as_ref())),
        );
        let rope_params = gpu.uniform(&[s.n_head as u32, s.dim as u32, s.n_rot as u32, 0]);
        g.push(Step::new(
            gpu,
            &self.kernels.rope,
            &[
                (0, &self.qn0),
                (1, &self.cs_q),
                (2, &self.qn),
                (3, &rope_params),
                (4, &self.tok),
            ],
            [((s.n_head * s.dim) as u32).div_ceil(64).max(1), 1, 1],
        ));
        // the block scores and their ranks under the CPU's order
        let tail_start = cells / s.ratio * s.ratio;
        let n_blocks = tail_start / s.ratio;
        let params = gpu.uniform(&[n_blocks as u32, s.n_head as u32, s.dim as u32, 0]);
        let groups = [(n_blocks as u32).div_ceil(64).max(1), 1, 1];
        g.push(Step::new(
            gpu,
            &self.kernels.score,
            &[
                (0, &self.qn),
                (1, &self.pooled),
                (2, &self.scores),
                (3, &params),
            ],
            groups,
        ));
        let params = gpu.uniform(&[n_blocks as u32, 0, 0, 0]);
        g.push(Step::new(
            gpu,
            &self.kernels.rank,
            &[(0, &self.scores), (1, &self.rank), (2, &params)],
            groups,
        ));
        // the mask arithmetic of `qsa::select_with`
        let budget = width - (cells - tail_start);
        Ok(Some(QsaSelect {
            whole: (budget / s.ratio) as u32,
            rest: (budget % s.ratio) as u32,
            tail_start: tail_start as u32,
            n_cells: cells as u32,
        }))
    }

    /// The buffer the attention masks with ([`QsaSelect`]'s ranks). Bind it with
    /// [`crate::ops::Ops::attention_qsa`].
    #[must_use]
    pub fn rank_buffer(&self) -> &wgpu::Buffer {
        &self.rank
    }

    /// The raw key cache buffer (`[cell][dim]`), the upload target of a saved state.
    #[must_use]
    pub fn raw_buffer(&self) -> &wgpu::Buffer {
        &self.raw
    }

    /// The pooled key cache buffer (`[block][dim]`), the upload target of a saved state.
    #[must_use]
    pub fn pooled_buffer(&self) -> &wgpu::Buffer {
        &self.pooled
    }

    /// Zeroes the raw and pooled key caches, for a new sequence. Takes effect at the next graph execution.
    pub fn reset(&self, ops: &Ops) {
        let s = self.shape;
        let gpu = ops.gpu();
        gpu.write(&self.raw, &vec![0u8; s.max_ctx * s.dim * 4]);
        gpu.write(&self.pooled, &vec![0u8; s.max_blocks().max(1) * s.dim * 4]);
    }

    /// The first `cells` raw keys as `[cell][dim]` (the CPU `IndexCache.raw` layout). Waits for the device.
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn raw_host(&self, ops: &Ops, cells: usize) -> Result<Vec<f32>, GpuError> {
        ops.gpu().download_f32(&self.raw, cells * self.shape.dim)
    }

    /// The first `blocks` pooled keys as `[block][dim]` (the CPU `IndexCache.pooled` layout). Waits for the device.
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn pooled_host(&self, ops: &Ops, blocks: usize) -> Result<Vec<f32>, GpuError> {
        ops.gpu()
            .download_f32(&self.pooled, blocks * self.shape.dim)
    }

    /// The block scores of the last selection (one per complete past block). Waits for the device.
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn scores_host(&self, ops: &Ops, blocks: usize) -> Result<Vec<f32>, GpuError> {
        ops.gpu().download_f32(&self.scores, blocks)
    }

    /// The block ranks of the last selection (`u32`), under the CPU's order. Waits for the device.
    ///
    /// # Errors
    /// As [`Gpu::download`].
    pub fn rank_host(&self, ops: &Ops, blocks: usize) -> Result<Vec<u32>, GpuError> {
        Ok(ops
            .gpu()
            .download(&self.rank, (blocks * 4) as u64)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    /// The normalised and rotated query of the last selection (`[n_head][dim]`). Waits for the device.
    ///
    /// # Errors
    /// As [`Gpu::download_f32`].
    pub fn query_host(&self, ops: &Ops) -> Result<Vec<f32>, GpuError> {
        let n = self.shape.n_head * self.shape.dim;
        ops.gpu().download_f32(&self.qn, n)
    }
}
