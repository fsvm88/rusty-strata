//! One full qwen35moe layer on the device (spec S19-R098, G7a): the device twin of the body of the layer loop in
//! `Qwen35Moe::forward_layers` (`strata_engine::model`).
//!
//! The order is the CPU's. The mixer's input is the RMS norm of the stream (`attn_norm`); the mixer is the gated
//! delta-net with the SiLU out-gate on a linear layer ([`Mixer4::Delta`] with [`OutGate::Silu`]), or the gated full
//! attention on an attention layer ([`Mixer4::Attn`]). The stream is added back (`h = mixer + res`), the feed-forward
//! input is the RMS norm of `h` (`post_attention_norm`), the MoE block runs on it (with its shared expert, no residual
//! of its own), and its output is added to `h` (`res = moe + h`). The stream `res` is one vector of `n_embd` f32 values,
//! owned by the caller and updated in place.
//!
//! The layer has no hyper-connections, no per-layer-embedding block and no indexer: the engine's `forward_layers` runs
//! none of them for qwen35moe. [`load_layer35`] builds one layer from a GGUF set, with the engine's validated
//! hyperparameters. Every weight kind the device has no kernel for is refused, naming the tensor (as `load_layer4`
//! does).

use strata_engine::model::{Hparams, Qwen35Moe};
use strata_gguf::GgufSet;

use crate::delta::{DeltaChunk, OutGate};
use crate::gattn::{AttnChunk, GattnShape};
use crate::gpu::GpuError;
use crate::graph::Graph;
use crate::hdplan::HdPlan;
use crate::layer4::{Layer4Error, Mixer4, f32_of, load_attn, load_delta, load_moe};
use crate::moe_block::{FfnChunkScratch, MoeBlock, MoeBlockScratch, MoeBlockShape};
use crate::ops::Ops;

/// One qwen35moe layer on the device (spec S19-R098): its norms, mixer and MoE block, the per-layer intermediates, and
/// the weights' byte count. Built by [`load_layer35`]; the state (conv history, recurrent state, KV cache) lives in the
/// mixer.
pub struct Layer35 {
    il: usize,
    max_ctx: usize,
    n_embd: usize,
    eps: f32,
    /// The attention-block norm gain `[E]`.
    attn_norm: wgpu::Buffer,
    /// The feed-forward norm gain `[E]` (`post_attention_norm`).
    post_norm: wgpu::Buffer,
    mixer: Mixer4,
    moe: MoeBlock,
    /// The normed mixer input `[E]`.
    cur: wgpu::Buffer,
    /// The mixer output `[E]`.
    mixed: wgpu::Buffer,
    /// The stream after the mixer's residual `[E]`.
    h: wgpu::Buffer,
    /// The normed feed-forward input `[E]`.
    cur2: wgpu::Buffer,
    /// The MoE output `[E]`.
    ffn: wgpu::Buffer,
    weight_bytes: u64,
}

impl Layer35 {
    /// The layer index in the model.
    #[must_use]
    pub fn layer(&self) -> usize {
        self.il
    }

    /// Whether the mixer is full attention (`true`) or the gated delta-net (`false`).
    #[must_use]
    pub fn is_attention(&self) -> bool {
        self.mixer.is_attention()
    }

    /// The device KV bytes of this layer after `cells` cells (S23-R018 `kv_bytes`); 0 for a delta-net layer. Arithmetic
    /// on the shape: no readback.
    #[must_use]
    pub fn kv_written(&self, cells: usize) -> u64 {
        self.mixer.kv_written(cells)
    }

    /// The bytes of the layer's weights on the device, for budgeting: the GGUF payload of every projection, expert and
    /// router tensor, and 4 bytes per value of every tensor held as f32 (the SSM tensors that are BF16 or F16 in the
    /// file, the norms, and the shared-expert gate). Excludes the KV cache, the recurrent and conv state, the scratch
    /// and the upload padding of `Gpu::upload` (at most 11 bytes per buffer).
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Zeroes the mixer's state (conv history, recurrent state, KV cache contents) for a new sequence. The next push
    /// must then use position 0.
    pub fn reset(&self, ops: &Ops) {
        self.mixer.reset(ops);
    }

    /// Reads the layer's persistent mixer state back (S19-R104). `cells` is the sequence length; an attention layer's
    /// KV cells up to that position are read, a linear layer's state does not depend on it.
    ///
    /// # Errors
    /// The readback errors of [`Gpu::download_f32`].
    pub fn read_state(
        &self,
        ops: &Ops,
        cells: usize,
    ) -> Result<crate::layer4::MixerState, GpuError> {
        self.mixer.read_state(ops, cells)
    }

    /// Uploads a saved mixer state into the layer (S19-R104). The layer need not be reset first: every state buffer
    /// the mixer has is written.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the state is the other mixer's kind or has the wrong length.
    pub fn write_state(
        &self,
        ops: &Ops,
        state: &crate::layer4::MixerState,
    ) -> Result<(), GpuError> {
        self.mixer.write_state(ops, state)
    }

    /// Appends one token of this layer to `g`: `res` (`E` f32, the residual stream) is read and updated in place. `pos`
    /// is the token's position (the KV cache cell of an attention layer, and the rope angle); the graph of this push
    /// must run before the next push, because the position is written to the device now.
    ///
    /// `scratch` is the MoE arena of [`Layer35::scratch`]; any layer of the same model may share one.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when an attention layer is pushed at `pos >= max_ctx`. Nothing is recorded then.
    pub fn push(
        &self,
        ops: &Ops,
        g: &mut Graph,
        scratch: &MoeBlockScratch,
        res: &wgpu::Buffer,
        pos: usize,
    ) -> Result<(), GpuError> {
        if self.mixer.is_attention() && pos >= self.max_ctx {
            return Err(GpuError::Shape(format!(
                "layer {} position {pos} is outside the cache of {} cells",
                self.il, self.max_ctx
            )));
        }
        let e = self.n_embd as u32;
        // attention block: norm, mixer, residual
        g.push(ops.rmsnorm(res, &self.attn_norm, &self.cur, e, 1, self.eps));
        self.mixer.push(ops, g, &self.cur, &self.mixed, pos)?;
        g.push(ops.add(&self.mixed, res, &self.h, e));
        // feed-forward block: norm, MoE (no residual), residual
        g.push(ops.rmsnorm(&self.h, &self.post_norm, &self.cur2, e, 1, self.eps));
        self.moe.push(ops, g, scratch, &self.cur2, &self.ffn);
        g.push(ops.add(&self.ffn, &self.h, res, e));
        Ok(())
    }

    /// Writes the token position for a graph built once ([`GatedAttention::write_position`]), so that [`Layer35::push`]'s steps can run
    /// for every token without being pushed again; `false` from [`Layer35::position_independent`] means they cannot.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when `pos` is outside the cache of an attention layer.
    pub fn write_position(&self, ops: &Ops, pos: usize) -> Result<(), GpuError> {
        self.mixer.write_position(ops, pos)
    }

    /// Whether the steps of [`Layer35::push`] are the same for every position (no QSA indexer in the mixer).
    #[must_use]
    pub fn position_independent(&self) -> bool {
        self.mixer.position_independent()
    }

    /// The mixer half of [`Layer35::push`] for one token: `res` (`E` f32) is normed, mixed and added back into [`Layer35::mixer_output`]
    /// (`res` itself is left as it is). The chunked prefill (S19-R106) runs this per token and the feed-forward half once per chunk
    /// ([`Layer35::push_ffn_chunk`]). Like `push`, the graph must run before the next push (the position is written now).
    ///
    /// # Errors
    /// As [`Layer35::push`].
    pub fn push_mixer(
        &self,
        ops: &Ops,
        g: &mut Graph,
        res: &wgpu::Buffer,
        pos: usize,
    ) -> Result<(), GpuError> {
        if self.mixer.is_attention() && pos >= self.max_ctx {
            return Err(GpuError::Shape(format!(
                "layer {} position {pos} is outside the cache of {} cells",
                self.il, self.max_ctx
            )));
        }
        let e = self.n_embd as u32;
        g.push(ops.rmsnorm(res, &self.attn_norm, &self.cur, e, 1, self.eps));
        self.mixer.push(ops, g, &self.cur, &self.mixed, pos)?;
        g.push(ops.add(&self.mixed, res, &self.h, e));
        Ok(())
    }

    /// The stream after the mixer's residual `[E]` that [`Layer35::push_mixer`] wrote.
    #[must_use]
    pub fn mixer_output(&self) -> &wgpu::Buffer {
        &self.h
    }

    /// Whether the layer can run as a chunk ([`Layer35::push_chunk`]): the dense one-expert FFN and a mixer without a QSA indexer.
    #[must_use]
    pub fn supports_chunk(&self) -> bool {
        self.moe.supports_chunk() && self.mixer.position_independent()
    }

    /// Writes the positions `pos0 .. pos0 + t` of a chunk into the scratch (an attention layer's job: the layers share the positions).
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the chunk leaves the cache or does not fit the scratch; `Ok` for a delta-net layer (nothing to write).
    pub fn write_chunk_positions(
        &self,
        ops: &Ops,
        sc: &LayerChunk,
        pos0: usize,
        t: usize,
    ) -> Result<(), GpuError> {
        match &self.mixer {
            Mixer4::Attn(a) => a.write_chunk_positions(ops, &sc.attn, pos0, t),
            Mixer4::Delta(_) => Ok(()),
        }
    }

    /// The whole layer for `t` tokens (S19-R106): `rb` holds the `t` rows of the residual stream (`[t][E]`) and is updated in place. The
    /// attention-block norm, the mixer (its projections batched, its state-carrying core token by token), the residual, and the batched
    /// feed-forward block; bit-identical per token to [`Layer35::push`]. The positions must have been written
    /// ([`Layer35::write_chunk_positions`] by an attention layer).
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a layer that does not support chunks or a chunk above the scratch's size.
    pub fn push_chunk(
        &self,
        ops: &Ops,
        g: &mut Graph,
        sc: &LayerChunk,
        rb: &wgpu::Buffer,
        t: usize,
    ) -> Result<(), GpuError> {
        if !self.supports_chunk() {
            return Err(GpuError::Shape("this layer does not run as a chunk".into()));
        }
        let e = self.n_embd as u32;
        g.push(ops.rmsnorm(rb, &self.attn_norm, &sc.cur, e, t as u32, self.eps));
        match &self.mixer {
            Mixer4::Attn(a) => a.push_chunk(ops, g, &sc.attn, &sc.cur, &sc.mixed, t)?,
            Mixer4::Delta(d) => d.push_chunk(ops, g, &sc.delta, &sc.cur, &sc.mixed, t)?,
        }
        g.push(ops.add(&sc.mixed, rb, &sc.hb, e * t as u32));
        self.push_ffn_chunk(ops, g, &sc.ffn, &sc.hb, rb, t)
    }

    /// The feed-forward half of `t` tokens: `hb` holds the `t` rows of the stream after the mixers (`[t][E]`), `out` receives the rows
    /// after the feed-forward block's residual (`out` may not alias `hb`). Bit-identical per token to the feed-forward half of
    /// [`Layer35::push`].
    ///
    /// # Errors
    /// [`GpuError::Shape`] when the layer is not the dense form or the chunk does not fit the scratch.
    pub fn push_ffn_chunk(
        &self,
        ops: &Ops,
        g: &mut Graph,
        sc: &FfnChunkScratch,
        hb: &wgpu::Buffer,
        out: &wgpu::Buffer,
        t: usize,
    ) -> Result<(), GpuError> {
        let e = self.n_embd as u32;
        g.push(ops.rmsnorm(hb, &self.post_norm, &sc.cur, e, t as u32, self.eps));
        self.moe.push_chunk(ops, g, sc, &sc.cur, &sc.out, t)?;
        g.push(ops.add(&sc.out, hb, out, e * t as u32));
        Ok(())
    }

    /// The MoE arena for a model: one per model, shared by its layers (every layer has the same MoE shape).
    ///
    /// # Errors
    /// [`Layer4Error::Gpu`] for a shape the MoE block does not validate, or an allocation failure.
    pub fn scratch(ops: &Ops, hp: &Hparams) -> Result<MoeBlockScratch, Layer4Error> {
        Ok(MoeBlockScratch::new(ops, &moe_shape(hp))?)
    }
}

/// The scratch of a chunked prefill of up to [`crate::KQ_MAX_T`] tokens ([`Layer35::push_chunk`]): the residual rows after the norm and
/// after the mixer, and the scratch of each block. One per model, shared by its layers.
pub struct LayerChunk {
    cur: wgpu::Buffer,
    mixed: wgpu::Buffer,
    hb: wgpu::Buffer,
    pub(crate) attn: AttnChunk,
    delta: DeltaChunk,
    ffn: FfnChunkScratch,
}

impl LayerChunk {
    /// The scratch for chunks of at most `t` tokens of the dense model `hp` at a KV cache of `max_ctx` cells.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a `t` outside the tiled kernels' limits; the errors of the allocations.
    pub fn new(ops: &Ops, hp: &Hparams, max_ctx: usize, t: usize) -> Result<Self, GpuError> {
        let e = hp.n_embd;
        let shape = GattnShape {
            embd: e,
            n_head: hp.n_head,
            n_kv_head: hp.n_head_kv,
            head_dim: hp.head_dim,
            n_rot: hp.n_rot,
            eps: hp.eps,
            rope_base: hp.rope_base,
            max_ctx,
            indexer: None,
        };
        let b = |n: usize| ops.buf_zero(4 * n as u64);
        Ok(Self {
            cur: b(t * e)?,
            mixed: b(t * e)?,
            hb: b(t * e)?,
            attn: AttnChunk::new(ops, &shape, t)?,
            delta: DeltaChunk::new(ops, &hp.linear, e, t)?,
            ffn: FfnChunkScratch::new(ops, e, hp.n_ff, t)?,
        })
    }
}

/// The MoE shape of a qwen35moe model: the routed and shared widths, the top-k, and the route renormalisation the
/// engine's layer uses (`moe_forward`, `norm = true`).
pub(crate) fn moe_shape(hp: &Hparams) -> MoeBlockShape {
    if hp.n_expert == 0 {
        // the dense `qwen35`: one expert of the dense width, always selected
        return MoeBlockShape {
            n_embd: hp.n_embd,
            n_expert: 1,
            n_used: 1,
            ffn: hp.n_ff,
            shared_ffn: 0,
            norm: true,
        };
    }
    MoeBlockShape {
        n_embd: hp.n_embd,
        n_expert: hp.n_expert,
        n_used: hp.n_expert_used,
        ffn: hp.n_ff_exp,
        shared_ffn: hp.n_ff_shexp,
        norm: true,
    }
}

/// Builds layer `il` of the qwen35moe model `model` (loaded from `set`) on the device, for a KV cache of `max_ctx`
/// cells (spec S19-R098). The engine's validation has already run in [`Qwen35Moe::load`]. The mixer follows the
/// engine's own layer choice ([`Qwen35Moe::is_attention_layer`]).
///
/// # Errors
/// - [`Layer4Error::Unsupported`]: `il` out of range, or `max_ctx` is zero; a tensor kind with no integer kernel in its
///   role (named), or a router that is not F32 (named).
/// - [`Layer4Error::Tensor`] / [`Layer4Error::Format`]: a missing tensor, or one whose dims or type do not fit. The
///   SSM `ssm_alpha` and `ssm_beta` must be BF16 or F16 (the device's dense matvec; F32 is refused, naming the tensor).
/// - [`Layer4Error::Gpu`]: a shape or weight the device blocks reject.
pub fn load_layer35(
    ops: &Ops,
    set: &GgufSet,
    model: &Qwen35Moe,
    il: usize,
    max_ctx: usize,
) -> Result<Layer35, Layer4Error> {
    load_layer35_with(ops, set, model, il, max_ctx, None)
}

/// [`load_layer35`] for a Hadamard-folded dense file (S17-R009): `hd` is the transform sites of [`HdPlan::load`] (`None` for an
/// unfolded file), applied to the mixer's and the FFN's activations.
///
/// # Errors
/// As [`load_layer35`]; [`Layer4Error::Gpu`] for a site of the wrong width.
pub fn load_layer35_with(
    ops: &Ops,
    set: &GgufSet,
    model: &Qwen35Moe,
    il: usize,
    max_ctx: usize,
    hd: Option<&HdPlan>,
) -> Result<Layer35, Layer4Error> {
    let hp = &model.hp;
    if il >= hp.n_layer {
        return Err(Layer4Error::Unsupported(format!(
            "layer {il} of {} layers",
            hp.n_layer
        )));
    }
    if max_ctx == 0 {
        return Err(Layer4Error::Unsupported("a KV cache of 0 cells".to_owned()));
    }
    let e = hp.n_embd;
    let t = |s: &str| format!("blk.{il}.{s}");
    let attn_norm = f32_of(set, &t("attn_norm.weight"), e)?;
    let post_norm = f32_of(set, &t("post_attention_norm.weight"), e)?;

    let (mixer, mb) = if model.is_attention_layer(il) {
        let shape = GattnShape {
            embd: e,
            n_head: hp.n_head,
            n_kv_head: hp.n_head_kv,
            head_dim: hp.head_dim,
            n_rot: hp.n_rot,
            eps: hp.eps,
            rope_base: hp.rope_base,
            max_ctx,
            // qwen35moe has no indexer (S04): its attention is always dense
            indexer: None,
        };
        let (a, b) = load_attn(ops, set, il, shape, model.rope_sections())?;
        let a = match hd {
            Some(h) => a.with_hadamard(ops, &h.norm, &h.att)?,
            None => a,
        };
        (Mixer4::Attn(a), b)
    } else {
        let (d, b) = load_delta(ops, set, il, hp.linear, e, hp.eps, OutGate::Silu)?;
        let d = match hd {
            Some(h) => d.with_hadamard(ops, &h.norm, &h.ssm)?,
            None => d,
        };
        (Mixer4::Delta(d), b)
    };
    let (moe, mm) = load_moe(ops, set, il, moe_shape(hp))?;
    let moe = match hd {
        Some(h) => moe.with_hadamard(ops, &h.norm, &h.ffn)?,
        None => moe,
    };

    let weight_bytes = mb + mm + 4 * (attn_norm.len() + post_norm.len()) as u64;
    let f = |n: usize| ops.buf_zero(4 * n as u64);
    Ok(Layer35 {
        il,
        max_ctx,
        n_embd: e,
        eps: hp.eps,
        attn_norm: ops.buf_f32(&attn_norm)?,
        post_norm: ops.buf_f32(&post_norm)?,
        mixer,
        moe,
        cur: f(e)?,
        mixed: f(e)?,
        h: f(e)?,
        cur2: f(e)?,
        ffn: f(e)?,
        weight_bytes,
    })
}
