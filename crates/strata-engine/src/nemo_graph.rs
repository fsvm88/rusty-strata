//! What the `nemochonk` device graph needs that needs no device (spec S27-R040..R044): the bytes it puts on the card, the
//! conversion between its buffers and the CPU engine's [`SeqState`], and the life of its one sequence.

use crate::attention::{KvCache, KvFormat, KvStore};
use crate::model::{LayerState, SeqState};
use crate::nemochonk::{FfnParts, NemoChonk, RAW_ONLY_RATIO};
use crate::offload::{BATCH_MAX, Stored};
use strata_gguf::GgmlType;

/// What the graph puts on the card, in bytes, without the expert store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphBytes {
    /// The matrices and vectors, as the shaders read them.
    pub weights: u64,
    /// GDP states and convolution histories, and their rewind copy.
    pub state: u64,
    /// Keys, values and indexer keys of the context.
    pub cache: u64,
    /// The buffers between the kernels, and the logits of a chunk.
    pub scratch: u64,
}

impl GraphBytes {
    /// All of it.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.state + self.cache + self.scratch
    }
}

fn wide(v: usize) -> u64 {
    v as u64
}

/// The bytes of one matrix on the card: `Q8_0` blocks of 32 values take a float scale and 32 bytes.
fn matrix(m: Stored<'_>) -> u64 {
    match m.ty {
        GgmlType::Q8_0 => wide(m.rows) * wide(m.cols) / 32 * 36,
        _ => wide(m.data.len()),
    }
}

/// The bytes the whole of `model` takes on the card with caches of `cells` cells (S27-R040).
///
/// # Errors
/// A block or a head the graph cannot take because a mixer matrix is folded.
pub fn graph_bytes(model: &NemoChonk<'_>, cells: usize) -> Result<GraphBytes, String> {
    let hp = &model.hp;
    let (e, ns, t) = (wide(hp.n_embd), wide(hp.n_stream), wide(BATCH_MAX));
    let floats = |n: u64| n * 4;
    let mut b = GraphBytes::default();
    let (mut hidden, mut routed, mut gdp, mut attn) = (0u64, false, false, false);
    let folded = |il: usize| format!("block {il}: a folded matrix is not in the graph");
    // a block's read, norm, and mix with write weights
    let hc = floats(ns + e + ns * ns + ns);
    for il in 0..hp.n_layer {
        let parts = model.block_parts(il).ok_or_else(|| folded(il))?;
        b.weights += hc;
        match &parts.ffn {
            FfnParts::None => {}
            FfnParts::Dense { up, down, .. } => {
                hidden = hidden.max(wide(up.rows));
                b.weights += hc + matrix(*up) + matrix(*down);
            }
            FfnParts::Moe {
                router,
                latent_down,
                latent_up,
                routed_norm,
                up,
                down,
                ..
            } => {
                routed = true;
                hidden = hidden.max(wide(up.rows));
                b.weights += hc
                    + floats(ns + e + wide(routed_norm.len()))
                    + [*router, *latent_down, *latent_up, *up, *down]
                        .into_iter()
                        .map(matrix)
                        .sum::<u64>();
            }
        }
        if parts.gdp {
            gdp = true;
            let g = model.gdp_block(il).ok_or_else(|| folded(il))?;
            b.weights += [g.q, g.k, g.v, g.beta, g.alpha, g.gate, g.o]
                .into_iter()
                .map(matrix)
                .sum::<u64>()
                + floats(wide(g.conv.len() + g.a.len() + g.dt_b.len() + g.norm.len()));
            let history = wide(hp.conv_kernel.saturating_sub(1) * hp.conv_dim());
            b.state += 2 * floats(wide(hp.gdp_state_len()) + history);
        } else {
            attn = true;
            let a = model.attn_parts(il).ok_or_else(|| folded(il))?;
            b.weights += [a.q, a.k, a.v, a.o, a.q_b, a.idx_k, a.proj]
                .into_iter()
                .map(matrix)
                .sum::<u64>()
                + floats(wide(
                    a.q_norm.len() + a.q_norm_b.len() + a.k_norm.len() + a.k_norm_b.len(),
                ));
            b.cache += floats(wide(cells) * (2 * wide(hp.head_dim) + wide(hp.idx_dim)));
        }
    }
    let head = model.head_parts().ok_or_else(|| folded(hp.n_layer))?;
    let vocab = wide(hp.n_vocab);
    b.weights += floats(ns + e) + matrix(head.output);
    // streams, the read and the FFN output
    b.scratch += floats(t * ns * e) + 2 * floats(t * e);
    // the logits of a chunk, the row the selection reads, and the head's input
    b.scratch += floats(t * vocab) + floats(vocab) + floats(ns * e);
    // the quantised mixer input, also made without a GDP block
    b.scratch += t * e + t * e / 8;
    if gdp {
        let (h, dk, dv, cd) = (
            wide(hp.gdp_heads),
            wide(hp.gdp_dk),
            wide(hp.gdp_dv),
            wide(hp.conv_dim()),
        );
        let projections = h * dk + 3 * h * dk + 3 * h * dv + 3 * h + h + h * dv;
        b.scratch += floats(wide(hp.conv_kernel.saturating_sub(1)) * cd)
            + floats(t * (projections + 2 * cd + 4 * h + 2 * h * dv + e))
            + (t * h * dv) * 9 / 8;
    }
    if hidden > 0 {
        b.scratch += floats(t * hidden) + t * hidden * 9 / 8;
    }
    if routed {
        let (nx, used, nl) = (
            wide(hp.n_expert),
            wide(hp.n_expert_used),
            wide(hp.moe_latent),
        );
        b.scratch += floats(t * (2 * e + nx + 2 * nl + used * nl + used)) + t * nl * 9 / 8;
    }
    if attn {
        let (heads, hd, ih, id) = (
            wide(hp.n_head),
            wide(hp.head_dim),
            wide(hp.idx_heads),
            wide(hp.idx_dim),
        );
        let att = (t * heads * hd).next_multiple_of(32);
        b.scratch += floats(t * (heads * hd + 2 * hd + 2 * id + e + ih * id + ih))
            + floats(wide(cells) + wide(hp.idx_top_k) + att)
            + (t * e) * 9 / 8
            + att * 9 / 8;
    }
    Ok(b)
}

/// The cache of one attention block as the CPU engine holds it, from the card's rows: keys and values
/// `[cell][head_dim]`, LayerNormed indexer keys `[cell][idx_dim]`.
#[must_use]
pub fn attn_layer(keys: Vec<f32>, values: Vec<f32>, index: Vec<f32>, idx_dim: usize) -> LayerState {
    let mut c = KvCache::new(KvFormat::F32);
    if !keys.is_empty() {
        c.k = KvStore::F32(keys);
        c.v = KvStore::F32(values);
        c.index.dim = idx_dim;
        c.index.ratio = RAW_ONLY_RATIO;
        c.index.raw = index;
    }
    LayerState::Attn(c)
}

/// The rows of one attention block's cache, as the card takes them.
#[derive(Clone, Copy, Debug)]
pub struct AttnRows<'a> {
    /// `[cell][head_dim]`.
    pub keys: &'a [f32],
    /// `[cell][head_dim]`.
    pub values: &'a [f32],
    /// `[cell][idx_dim]`.
    pub index: &'a [f32],
}

/// The rows of `layer`, an `F32` attention cache.
///
/// # Errors
/// Another kind of layer or another cache format.
pub fn attn_rows(layer: &LayerState) -> Result<AttnRows<'_>, String> {
    let LayerState::Attn(c) = layer else {
        return Err("a layer without an attention cache".into());
    };
    let (KvStore::F32(keys), KvStore::F32(values)) = (&c.k, &c.v) else {
        return Err(format!(
            "a {:?} cache: the device graph takes f32 caches only",
            c.format
        ));
    };
    Ok(AttnRows {
        keys,
        values,
        index: &c.index.raw,
    })
}

/// Whether `st` fits `model` and a context of `cells` cells, checked before anything is uploaded (S27-R042).
///
/// # Errors
/// What does not fit.
pub fn check_state(model: &NemoChonk<'_>, st: &SeqState, cells: usize) -> Result<(), String> {
    let hp = &model.hp;
    let pos = st.pos as usize;
    if pos > cells {
        return Err(format!("{pos} cells leave the context of {cells} cells"));
    }
    if st.layers.len() != hp.n_layer {
        return Err(format!(
            "{} layers for a model of {}",
            st.layers.len(),
            hp.n_layer
        ));
    }
    let history = hp.conv_kernel.saturating_sub(1) * hp.conv_dim();
    for (il, layer) in st.layers.iter().enumerate() {
        if model.is_attention(il) {
            let r = attn_rows(layer).map_err(|e| format!("block {il}: {e}"))?;
            if r.keys.len() != pos * hp.head_dim
                || r.values.len() != pos * hp.head_dim
                || r.index.len() != pos * hp.idx_dim
            {
                return Err(format!("block {il}: a cache of another shape"));
            }
        } else {
            let LayerState::Linear(s) = layer else {
                return Err(format!("block {il}: a layer without a recurrent state"));
            };
            if s.s.len() != hp.gdp_state_len() || s.conv.len() != history {
                return Err(format!("block {il}: a recurrent state of another shape"));
            }
        }
    }
    Ok(())
}

/// The life of the graph's one sequence (S27-R043, R044): its position, its rewind mark and whether it can be trusted.
#[derive(Debug)]
pub struct Sequence {
    cells: usize,
    pos: usize,
    mark: Option<usize>,
    failed: bool,
}

/// What every refusal of a failed sequence says.
pub const FAILED: &str = "an earlier step failed; reset the sequence";

impl Sequence {
    /// An empty sequence of a context of `cells` cells.
    #[must_use]
    pub fn new(cells: usize) -> Self {
        Self {
            cells,
            pos: 0,
            mark: None,
            failed: false,
        }
    }

    /// Tokens held.
    #[must_use]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// The context.
    #[must_use]
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// Whether the state cannot be trusted.
    #[must_use]
    pub fn is_failed(&self) -> bool {
        self.failed
    }

    /// Refuses a failed sequence.
    ///
    /// # Errors
    /// [`FAILED`].
    pub fn usable(&self) -> Result<(), String> {
        if self.failed {
            return Err(FAILED.into());
        }
        Ok(())
    }

    /// Before the first submission of a call that feeds `n` tokens: the sequence counts as failed until [`Self::commit`].
    ///
    /// # Errors
    /// A failed sequence, no tokens, or a full context; none of them changes it.
    pub fn begin(&mut self, n: usize) -> Result<(), String> {
        self.usable()?;
        if n == 0 {
            return Err("no tokens".into());
        }
        if self.pos + n > self.cells {
            return Err(format!(
                "{} + {n} tokens leave the context of {} cells",
                self.pos, self.cells
            ));
        }
        self.failed = true;
        Ok(())
    }

    /// After the last submission of that call succeeded.
    pub fn commit(&mut self, n: usize) {
        self.pos += n;
        self.failed = false;
    }

    /// The state cannot be trusted any more.
    pub fn fail(&mut self) {
        self.failed = true;
    }

    /// A copy back that succeeded ends the failure marked for its length.
    pub fn resume(&mut self) {
        self.failed = false;
    }

    /// The card holds a whole state of `pos` tokens again (`0`: a reset).
    pub fn restart(&mut self, pos: usize) {
        self.pos = pos;
        self.mark = None;
        self.failed = false;
    }

    /// Drops the rewind point, before the card's copy is written over.
    pub fn forget_mark(&mut self) {
        self.mark = None;
    }

    /// Notes the rewind point, once the card has its copy.
    ///
    /// # Errors
    /// A failed sequence.
    pub fn mark(&mut self) -> Result<(), String> {
        self.usable()?;
        self.mark = Some(self.pos);
        Ok(())
    }

    /// The position a rollback returns to. The caller puts the card there and then calls [`Self::rolled_back`].
    ///
    /// # Errors
    /// A failed sequence or no mark.
    pub fn rollback_point(&self) -> Result<usize, String> {
        self.usable()?;
        self.mark.ok_or_else(|| "no rollback point".into())
    }

    /// The card is at the mark again; the mark stays.
    pub fn rolled_back(&mut self) {
        if let Some(m) = self.mark {
            self.pos = m;
        }
    }
}
