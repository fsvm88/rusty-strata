//! The per-layer structure of a loaded model as data (spec S17-R002, pass 6): which mixer, residual and FFN kinds each
//! layer runs, read from the loaded weights by each model's `layer_plan`.
//!
//! The layer loops of all five models run over the plan (spec S17-R002, passes 6-8): `qwen3moe`, `qwen2moe` and `mixtral`
//! use [`crate::blocks::attn_token_layers`] and [`crate::blocks::attn_batch_layers`]; `qwen35moe` uses
//! [`crate::blocks::plain_token_layers`] and [`crate::blocks::plain_batch_layers`]; `qwen4exp` uses
//! [`crate::blocks::hyper_token_layers`] and [`crate::blocks::hyper_batch_layers`]. Each iterates `plan.layers` and asserts
//! the kinds it implements. The models supply the parts that differ (the delta-net and attention arms, rope style, MoE call,
//! trace points, the PLE hook, the hyper-connection stream operations) as closures or through `HyperStreams`. Each model
//! builds its plan once at load and reads that. A test checks each plan against the tensor names of the file it was built
//! from, so it cannot drift silently.

/// One layer's kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerKind {
    /// The token mixer: a gated delta net or softmax attention.
    pub mixer: Mixer,
    /// How the mixer and FFN outputs join the residual stream.
    pub residual: Residual,
    /// The FFN block of the layer.
    pub ffn: Ffn,
    /// A per-layer embedding (PLE) block runs on this layer (`qwen4exp` only).
    pub ple: bool,
}

/// The token mixer of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// Gated delta net (spec S04/S17). `silu_out` selects the output gate: SiLU (`qwen35moe`) or sigmoid (`qwen4exp`).
    Linear {
        /// The output gate is SiLU rather than sigmoid.
        silu_out: bool,
    },
    /// Softmax attention over the KV cache.
    Attention {
        /// The query projection carries an output gate (`attn_gate` split, `qwen35moe`/`qwen4exp`).
        gated: bool,
        /// Per-head RMS norm of the query and key before the rotation.
        qk_norm: bool,
        /// QKV projections carry biases (`qwen2moe`).
        bias: bool,
        /// The QSA indexer selects the attended cells on this layer (`qwen4exp`, when its indexer tensors are present).
        sparse: bool,
    },
}

/// How a layer's two block outputs join the residual stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residual {
    /// Plain pre-norm residual adds.
    Plain,
    /// Hyper-connection streams (`qwen4exp`).
    HyperConnection,
}

/// The FFN block of a layer: a routed MoE with an optional shared expert, or a dense SwiGLU block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ffn {
    /// A shared expert runs next to the routed experts.
    pub shared_expert: bool,
    /// The shared expert's output is scaled by a sigmoid of a learned vector (only meaningful with `shared_expert`).
    pub shared_gate: bool,
    /// A dense SwiGLU block (`ffn_gate`/`ffn_up`/`ffn_down`) instead of routed experts (`qwen3`, `qwen35`; the other two
    /// fields are then false).
    pub dense: bool,
}

/// The layers of one model, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    /// One entry per layer, index = layer number.
    pub layers: Vec<LayerKind>,
}

impl LayerPlan {
    /// Number of layers whose mixer is softmax attention.
    #[must_use]
    pub fn attention_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.mixer, Mixer::Attention { .. }))
            .count()
    }
}
