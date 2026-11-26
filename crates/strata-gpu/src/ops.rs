//! Device ops of spec S19 (G1): pipelines compiled once per device, one step builder per op, and host runners that
//! execute one op on host data (for the per-op tests; a model never calls them).
#![allow(
    clippy::expect_used,
    clippy::unreachable,
    reason = "pipelines, shapes and the staged/single split are fixed when the device stack is built, so these arms and lookups cannot fail afterwards; the device entry points return their errors from the build step (ADR 0040)"
)]

use crate::gpu::{Gpu, GpuError, f32_bytes};
use crate::graph::{Graph, Step};
use crate::kquant::{ActKind, KPipes, KQ_LANES, KQ_MAX_T, KTables, WeightKind};

/// The table types the device can gather a row from (S19-R050, S19-R075, S19-R100): F32, F16, BF16, Q8_0, the K-quants
/// Q2_K, Q3_K, Q4_K, Q5_K and Q6_K, and every remaining integer kind with a CPU row dequantiser (Q2_0, IQ4_NL, IQ4_XS,
/// IQ2_S, IQ2_XXS, IQ3_XXS, IQ3_S, IQ1_M). Every GGML type `strata_gguf::dequant::dequantize_row` handles has a kind
/// here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedKind {
    /// Little-endian f32 values.
    F32,
    /// IEEE half values.
    F16,
    /// Brain-float values (the top 16 bits of an f32).
    Bf16,
    /// Q8_0 blocks of 32 values (34 bytes each).
    Q8_0,
    /// Q2_0 blocks of 64 values (18 bytes each).
    Q2_0,
    /// IQ4_NL blocks of 32 values (18 bytes each).
    Iq4Nl,
    /// IQ2_S blocks of 256 values (82 bytes each).
    Iq2S,
    /// IQ2_XXS blocks of 256 values (66 bytes each).
    Iq2Xxs,
    /// IQ2_XS blocks of 256 values (74 bytes each).
    Iq2Xs,
    /// IQ3_XXS blocks of 256 values (98 bytes each).
    Iq3Xxs,
    /// IQ3_S blocks of 256 values (110 bytes each).
    Iq3S,
    /// IQ1_M blocks of 256 values (56 bytes each).
    Iq1M,
    /// IQ4_XS blocks of 256 values (136 bytes each).
    Iq4Xs,
    /// Q2_K blocks of 256 values (84 bytes each).
    Q2K,
    /// Q3_K blocks of 256 values (110 bytes each).
    Q3K,
    /// Q4_K blocks of 256 values (144 bytes each).
    Q4K,
    /// Q5_K blocks of 256 values (176 bytes each).
    Q5K,
    /// Q6_K blocks of 256 values (210 bytes each).
    Q6K,
}

/// Every scalar fact of one embedding kind in one row: shader code, block layout, the projection kind of a tied head,
/// the lookup tables its gather binds, the gather pipeline index (0 = dense) and the GGML type. Adding a kind means
/// adding one row, not editing six parallel matches.
struct EmbedMeta {
    kind: EmbedKind,
    code: u32,
    block_elems: usize,
    block_bytes: usize,
    head: Option<WeightKind>,
    tables: &'static [(u32, crate::kquant::Table)],
    pipe: usize,
    ggml: strata_gguf::GgmlType,
}

macro_rules! emeta {
    ($kind:ident, $code:expr, $be:expr, $bb:expr, $head:expr, $tables:expr, $pipe:expr, $ggml:ident) => {
        EmbedMeta {
            kind: EmbedKind::$kind,
            code: $code,
            block_elems: $be,
            block_bytes: $bb,
            head: $head,
            tables: $tables,
            pipe: $pipe,
            ggml: strata_gguf::GgmlType::$ggml,
        }
    };
}

static EMBED_META: [EmbedMeta; 18] = [
    emeta!(F32, 0, 1, 4, Some(WeightKind::F32), &[], 0, F32),
    emeta!(F16, 1, 1, 2, None, &[], 0, F16),
    emeta!(Bf16, 2, 1, 2, None, &[], 0, Bf16),
    emeta!(Q8_0, 3, 32, 34, Some(WeightKind::Q8_0), &[], 0, Q8_0),
    emeta!(Q2_0, 7, 64, 18, Some(WeightKind::Q2_0), &[], 1, Q2_0),
    emeta!(
        Iq4Nl,
        8,
        32,
        18,
        Some(WeightKind::Iq4Nl),
        &[(6, crate::kquant::Table::KValues)],
        2,
        Iq4Nl
    ),
    emeta!(
        Iq2S,
        9,
        256,
        82,
        Some(WeightKind::Iq2S),
        &[(6, crate::kquant::Table::Iq2sGrid)],
        3,
        Iq2S
    ),
    emeta!(
        Iq2Xxs,
        10,
        256,
        66,
        Some(WeightKind::Iq2Xxs),
        &[
            (6, crate::kquant::Table::Iq2xxsGrid),
            (7, crate::kquant::Table::KSigns)
        ],
        4,
        Iq2Xxs
    ),
    emeta!(
        Iq2Xs,
        17,
        256,
        74,
        Some(WeightKind::Iq2Xs),
        &[
            (6, crate::kquant::Table::Iq2xsGrid),
            (7, crate::kquant::Table::KSigns)
        ],
        5,
        Iq2Xs
    ),
    emeta!(
        Iq3Xxs,
        11,
        256,
        98,
        Some(WeightKind::Iq3Xxs),
        &[
            (6, crate::kquant::Table::Iq3xxsGrid),
            (7, crate::kquant::Table::KSigns)
        ],
        6,
        Iq3Xxs
    ),
    emeta!(
        Iq3S,
        12,
        256,
        110,
        Some(WeightKind::Iq3S),
        &[(6, crate::kquant::Table::Iq3sGrid)],
        7,
        Iq3S
    ),
    emeta!(
        Iq1M,
        13,
        256,
        56,
        Some(WeightKind::Iq1M),
        &[(6, crate::kquant::Table::Iq1sGrid)],
        8,
        Iq1M
    ),
    emeta!(
        Iq4Xs,
        14,
        256,
        136,
        Some(WeightKind::Iq4Xs),
        &[(6, crate::kquant::Table::KValues)],
        9,
        Iq4Xs
    ),
    emeta!(Q2K, 15, 256, 84, Some(WeightKind::Q2K), &[], 10, Q2K),
    emeta!(Q3K, 16, 256, 110, Some(WeightKind::Q3K), &[], 11, Q3K),
    emeta!(Q4K, 4, 256, 144, Some(WeightKind::Q4K), &[], 0, Q4K),
    emeta!(Q5K, 5, 256, 176, Some(WeightKind::Q5K), &[], 0, Q5K),
    emeta!(Q6K, 6, 256, 210, Some(WeightKind::Q6K), &[], 0, Q6K),
];

impl EmbedKind {
    /// This kind's row of [`EMBED_META`].
    fn meta(self) -> &'static EmbedMeta {
        &EMBED_META[self as usize]
    }

    /// The kind a table of GGML type `ty` gathers as, or `None` when the device has no gather for it: every type
    /// [`strata_gguf::dequant::dequantize_row`] handles has one (S01-R026, S01-R027 for Q2_K and Q3_K).
    #[must_use]
    pub fn from_ggml(ty: strata_gguf::GgmlType) -> Option<Self> {
        EMBED_META.iter().find(|m| m.ggml == ty).map(|m| m.kind)
    }

    /// Bytes of one row of `e` values (`e` must be a multiple of the kind's block: 32 for Q8_0, IQ4_NL and the halves;
    /// 64 for Q2_0; 256 for the K-quants and the other IQ kinds, the CPU matrix refuses other widths).
    #[must_use]
    pub fn row_bytes(self, e: usize) -> usize {
        let m = self.meta();
        e / m.block_elems * m.block_bytes
    }

    /// The projection kind of a tied head that reads this table (S19-R051, S19-R077, S19-R100): every kind with a
    /// device matvec maps to its own kind; F16 and BF16 have none.
    #[must_use]
    pub fn head_kind(self) -> Option<WeightKind> {
        self.meta().head
    }

    /// The device lookup tables this kind's gather item binds (S19-R100), as `(binding, table)`, from the uploads of
    /// `kquant.rs` (S19-R033). Exact, as [`WeightKind::tables`]: each item file declares only what it reads.
    pub(crate) fn gather_tables(self) -> &'static [(u32, crate::kquant::Table)] {
        self.meta().tables
    }

    fn code(self) -> u32 {
        self.meta().code
    }
}

/// RoPE pairing (S19-R052): NEOX (`qwen3moe`, `qwen2moe`) or NORM (`llama`, Mixtral).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RopeStyle {
    /// Pair `i` rotates elements `(i, i + hd/2)`.
    #[default]
    Neox,
    /// Pair `i` rotates the adjacent elements `(2i, 2i+1)`.
    Norm,
}

const COMMON: &str = include_str!("shaders/common.wgsl");
const BLOCK_COMMON: &str = include_str!("shaders/block_common.wgsl");

/// Largest workgroup x-count the device dispatch allows (the wrap of the matvec row mapping).
const WRAP: u32 = 65535;

/// The RoPE NEOX `(cos, sin)` table of position `pos` for head width `hd` (`hd / 2` pairs, interleaved as
/// `[cos_0, sin_0, cos_1, sin_1, ...]`). Computed exactly as `strata_engine::rope` computes its angles: the angle of
/// pair `i` is `pos * theta_scale^i` by repeated f32 multiplication, then `cos` and `sin` in f32 (spec S19-R006).
#[must_use]
pub fn rope_table(hd: usize, pos: u32, freq_base: f32) -> Vec<f32> {
    let theta_scale = freq_base.powf(-2.0 / hd as f32);
    let mut theta = pos as f32;
    let mut out = Vec::with_capacity(hd);
    for _ in 0..hd / 2 {
        out.push(theta.cos());
        out.push(theta.sin());
        theta *= theta_scale;
    }
    out
}

/// The little-endian u32 words of a byte buffer (its length a multiple of 4).
fn u32_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// One Hadamard transform site on the device (see [`Ops::hadamard_site`]).
#[derive(Clone)]
pub struct HadamardSite {
    width: u32,
    block: u32,
    signs: wgpu::Buffer,
    has_signs: bool,
    perm: [u32; 3],
    inverse: bool,
    scale_bits: u32,
}

impl HadamardSite {
    /// The input width of the site.
    #[must_use]
    pub fn width(&self) -> usize {
        self.width as usize
    }
}

/// Compiled pipelines of the G1 ops, and the device they run on.
pub struct Ops<'g> {
    gpu: &'g Gpu,
    kp: KPipes,
    /// The lookup tables of the K kinds, uploaded once (S19-R025).
    ktables: KTables,
    /// One zeroed expert id, bound by the dense K-kind matvec (one shared buffer, not one per call).
    zero_ids: wgpu::Buffer,
    rmsnorm: wgpu::ComputePipeline,
    quant: wgpu::ComputePipeline,
    matvec: wgpu::ComputePipeline,
    matvec_t: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    add: wgpu::ComputePipeline,
    silu_mul: wgpu::ComputePipeline,
    copy_pos: wgpu::ComputePipeline,
    matvec_f32: wgpu::ComputePipeline,
    matvec_f32_t: wgpu::ComputePipeline,
    matvec_f32_expert: wgpu::ComputePipeline,
    matvec_f32_expert_t: wgpu::ComputePipeline,
    bias_add: wgpu::ComputePipeline,
    bias_add_t: wgpu::ComputePipeline,
    hadamard: wgpu::ComputePipeline,
    attention_part: wgpu::ComputePipeline,
    attention_merge: wgpu::ComputePipeline,
    /// One entry per gather pipeline, indexed by [`EmbedMeta::pipe`]: 0 is the dense gather, then Q2_0, IQ4_NL,
    /// IQ2_S, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ1_M, IQ4_XS, Q2_K and Q3_K.
    gather: [wgpu::ComputePipeline; 12],
    /// The token-batched siblings of [`Self::gather`], in the same order.
    gather_t: [wgpu::ComputePipeline; 12],
    round_act: wgpu::ComputePipeline,
    route: wgpu::ComputePipeline,
    route_t: wgpu::ComputePipeline,
    expert: wgpu::ComputePipeline,
    expert_t: wgpu::ComputePipeline,
    /// The per-token non-resident expert report (ADR 0018 slice 2).
    skips: wgpu::ComputePipeline,
    swiglu_quant: wgpu::ComputePipeline,
    combine: wgpu::ComputePipeline,
    combine_t: wgpu::ComputePipeline,
    rope_t: wgpu::ComputePipeline,
    attention_t: wgpu::ComputePipeline,
    /// Rope into the window's ring slot.
    rope_window: wgpu::ComputePipeline,
    /// The V append into the window's ring slot.
    copy_pos_window: wgpu::ComputePipeline,
    /// The streamed attention's block kernels (S07-R005).
    kv_score_block: wgpu::ComputePipeline,
    kv_softmax: wgpu::ComputePipeline,
    kv_value_block: wgpu::ComputePipeline,
    kv_scale: wgpu::ComputePipeline,
    copy_pos_t: wgpu::ComputePipeline,
    argmax: wgpu::ComputePipeline,
}

/// Buffers of one attention call (spec S19-R007). `kc` and `vc` are the device KV cache of the layer, `sc` the score
/// scratch `[n_head][max_ctx]`.
pub struct AttnBuffers<'a> {
    /// Rotated queries `[n_head][head_dim]`.
    pub q: &'a wgpu::Buffer,
    /// Keys `[max_ctx][n_kv][head_dim]`.
    pub kc: &'a wgpu::Buffer,
    /// Values `[max_ctx][n_kv][head_dim]`.
    pub vc: &'a wgpu::Buffer,
    /// Score scratch `[n_head][max_ctx]`.
    pub sc: &'a wgpu::Buffer,
    /// Output `[n_head][head_dim]`.
    pub out: &'a wgpu::Buffer,
}

/// Host result of [`Ops::route_host`]: the probabilities, the selected ids (slot order) and the weights.
pub type RouteHost = (Vec<f32>, Vec<u32>, Vec<f32>);

/// Shape of one grouped expert matvec (S19-R015).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertDims {
    /// Rows per expert (the output width).
    pub rows: u32,
    /// Columns per expert (the input width, a multiple of 32).
    pub cols: u32,
    /// Selected experts (the `ids` length).
    pub slots: u32,
    /// Each slot reads its own activation (down projection) rather than one shared one (gate and up).
    pub per_slot: bool,
}

/// Shape of one attention call (spec S19-R007).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnDims {
    /// Query heads.
    pub n_head: u32,
    /// Key/value heads (`n_head` must be a multiple of it).
    pub n_kv: u32,
    /// Head dimension (at most 256).
    pub hd: u32,
    /// Cache capacity in cells.
    pub max_ctx: u32,
}

pub(crate) fn pipeline(gpu: &Gpu, label: &str, src: &str, entry: &str) -> wgpu::ComputePipeline {
    let module = gpu
        .device()
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
    gpu.device()
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
}

/// `matvec_f32_t.wgsl` with its per-token statements written out for the sixteen tokens (constant indices keep the accumulators in
/// registers), each guarded by the chunk's real token count.
fn matvec_f32_t_src() -> String {
    use std::fmt::Write;
    let mut tokens = String::new();
    for ti in 0..16 {
        let _ = writeln!(tokens, "            if ({ti}u < n) {{");
        let _ = writeln!(tokens, "                let xb = {ti}u * p.cols + c;");
        for k in 0..8 {
            let _ = writeln!(
                tokens,
                "                acc[{ti}u] += w{k} * x[xb + {}u];",
                8 * k
            );
        }
        let _ = writeln!(tokens, "            }}");
    }
    include_str!("shaders/matvec_f32_t.wgsl").replace("__TOKENS__", &tokens)
}

fn with_common(src: &str) -> String {
    format!("{COMMON}\n{src}")
}

/// As [`with_common`], with the block-byte helpers (a gather item reads its table through `read_word`).
fn with_block_common(src: &str) -> String {
    format!("{COMMON}\n{BLOCK_COMMON}\n{src}")
}

/// The shared main of the per-kind gather items (S19-R100): the item file, then `gather_item_main.wgsl`, under
/// `common.wgsl` (for `f16_to_f32`).
fn gather_item_src(item: &str) -> String {
    with_block_common(&format!(
        "{item}\n{}",
        include_str!("shaders/gather_item_main.wgsl")
    ))
}

/// The chunk (S19-R108) main of the per-kind gather items: the item file, then `gather_item_t.wgsl`.
fn gather_item_t_src(item: &str) -> String {
    with_block_common(&format!(
        "{item}\n{}",
        include_str!("shaders/gather_item_t.wgsl")
    ))
}

fn groups_1d(n: u32, per_group: u32) -> [u32; 3] {
    [n.div_ceil(per_group).max(1), 1, 1]
}

/// Why `dims` cannot describe an attention launch, if it cannot: the shader divides by `n_kv` and indexes a
/// 256-value register array by `hd`.
fn attn_shape_error(dims: AttnDims) -> Option<String> {
    if dims.n_head == 0 || dims.n_kv == 0 || dims.hd == 0 {
        return Some(format!(
            "attention needs nonzero heads ({} query, {} kv) and a head width (got {})",
            dims.n_head, dims.n_kv, dims.hd
        ));
    }
    if !dims.n_head.is_multiple_of(dims.n_kv) {
        return Some(format!(
            "attention has {} query heads, not a multiple of its {} kv heads",
            dims.n_head, dims.n_kv
        ));
    }
    if dims.hd > 256 {
        return Some(format!("attention head width {} is over 256", dims.hd));
    }
    if dims.max_ctx == 0 {
        return Some("attention needs a nonzero cache capacity".into());
    }
    None
}

/// Why `(kind, e)` cannot describe a gather, if it cannot: `row_bytes` truncates a partial block and the token id is
/// device data.
fn gather_shape_error(kind: EmbedKind, e: u32) -> Option<String> {
    let block = kind.meta().block_elems as u32;
    if e == 0 || block == 0 || !e.is_multiple_of(block) {
        return Some(format!(
            "gather of {e} values is not a positive multiple of the kind's {block}-value blocks"
        ));
    }
    None
}

/// The four pipelines of the residency window's streamed attention (S07-R005), cloned out of [`Ops`] so a windowed
/// `Stack` can drive the per-block submissions without rebuilding the pipelines per token.
#[derive(Clone)]
pub(crate) struct StreamPipelines {
    pub score: wgpu::ComputePipeline,
    pub softmax: wgpu::ComputePipeline,
    pub value: wgpu::ComputePipeline,
    pub scale: wgpu::ComputePipeline,
}

impl<'g> Ops<'g> {
    /// Records a shape error for the next [`Gpu::check`] and returns the no-op workgroups: the builder API returns a
    /// `Step`, not a `Result`, and a zero dispatch would silently leave the output untouched.
    fn refuse(&self, what: String) -> [u32; 3] {
        self.gpu.reject(crate::gpu::GpuError::Shape(what));
        [0, 0, 0]
    }

    /// Clones the streamed-attention pipelines for a windowed `Stack` (S07-R005).
    #[must_use]
    pub(crate) fn stream_pipelines(&self) -> StreamPipelines {
        StreamPipelines {
            score: self.kv_score_block.clone(),
            softmax: self.kv_softmax.clone(),
            value: self.kv_value_block.clone(),
            scale: self.kv_scale.clone(),
        }
    }
}

impl<'g> Ops<'g> {
    /// Compiles every G1 op for `gpu`.
    #[must_use]
    #[allow(
        clippy::expect_used,
        reason = "a fixed 4-byte zero buffer fits every device limit; a failure means the device is lost or out of memory, and every later call returns that error"
    )]
    pub fn new(gpu: &'g Gpu) -> Self {
        Self {
            gpu,
            kp: KPipes::new(gpu),
            ktables: KTables::new(gpu),
            // a fixed 4-byte allocation that always fits the limits; a failure here is a lost/out-of-memory device
            zero_ids: gpu
                .storage_zeroed(4, wgpu::BufferUsages::COPY_DST)
                .expect("a fixed 4-byte zero buffer"),
            rmsnorm: pipeline(gpu, "rmsnorm", include_str!("shaders/rmsnorm.wgsl"), "main"),
            quant: pipeline(
                gpu,
                "quant_q8_0",
                &with_common(include_str!("shaders/quant_q8_0.wgsl")),
                "main",
            ),
            matvec: pipeline(
                gpu,
                "matvec_q8_0_q8",
                &with_common(include_str!("shaders/matvec_q8_0_q8.wgsl")),
                "main",
            ),
            matvec_t: pipeline(
                gpu,
                "matvec_q8_0_q8_t",
                &with_common(include_str!("shaders/matvec_q8_0_q8_t.wgsl")),
                "main",
            ),
            rope: pipeline(
                gpu,
                "rope_neox",
                include_str!("shaders/rope_neox.wgsl"),
                "main",
            ),
            rope_t: pipeline(
                gpu,
                "rope_neox_t",
                include_str!("shaders/rope_neox_t.wgsl"),
                "main",
            ),
            attention: pipeline(
                gpu,
                "attention_decode",
                &with_common(include_str!("shaders/attention_decode.wgsl")),
                "main",
            ),
            attention_t: pipeline(
                gpu,
                "attention_decode_t",
                &with_common(include_str!("shaders/attention_decode_t.wgsl")),
                "main",
            ),
            rope_window: pipeline(
                gpu,
                "rope_neox_window",
                include_str!("shaders/rope_neox_window.wgsl"),
                "main",
            ),
            copy_pos_window: pipeline(
                gpu,
                "kv_copy_pos_window",
                include_str!("shaders/kv_copy_pos_window.wgsl"),
                "main",
            ),
            kv_score_block: pipeline(
                gpu,
                "kv_score_block",
                include_str!("shaders/kv_score_block.wgsl"),
                "main",
            ),
            kv_softmax: pipeline(
                gpu,
                "kv_softmax",
                &with_common(include_str!("shaders/kv_softmax.wgsl")),
                "main",
            ),
            kv_value_block: pipeline(
                gpu,
                "kv_value_block",
                include_str!("shaders/kv_value_block.wgsl"),
                "main",
            ),
            kv_scale: pipeline(
                gpu,
                "kv_scale",
                include_str!("shaders/kv_scale.wgsl"),
                "main",
            ),
            copy_pos_t: pipeline(
                gpu,
                "copy_pos_t",
                &with_common(include_str!("shaders/ewise.wgsl")),
                "copy_pos_t",
            ),
            add: pipeline(
                gpu,
                "add",
                &with_common(include_str!("shaders/ewise.wgsl")),
                "add",
            ),
            silu_mul: pipeline(
                gpu,
                "silu_mul",
                &with_common(include_str!("shaders/ewise.wgsl")),
                "silu_mul",
            ),
            copy_pos: pipeline(
                gpu,
                "copy_pos",
                &with_common(include_str!("shaders/ewise.wgsl")),
                "copy_pos",
            ),
            matvec_f32: pipeline(
                gpu,
                "matvec_f32",
                include_str!("shaders/matvec_f32.wgsl"),
                "main",
            ),
            matvec_f32_t: pipeline(gpu, "matvec_f32_t", &matvec_f32_t_src(), "main"),
            matvec_f32_expert: pipeline(
                gpu,
                "matvec_f32_expert",
                include_str!("shaders/matvec_f32_expert.wgsl"),
                "main",
            ),
            matvec_f32_expert_t: pipeline(
                gpu,
                "matvec_f32_expert_t",
                include_str!("shaders/matvec_f32_expert_t.wgsl"),
                "main",
            ),
            bias_add: pipeline(
                gpu,
                "bias_add",
                include_str!("shaders/bias_add.wgsl"),
                "main",
            ),
            bias_add_t: pipeline(
                gpu,
                "bias_add_t",
                include_str!("shaders/bias_add.wgsl"),
                "main_t",
            ),
            hadamard: pipeline(
                gpu,
                "hadamard",
                include_str!("shaders/hadamard.wgsl"),
                "main",
            ),
            attention_part: pipeline(
                gpu,
                "attention_part",
                &with_common(include_str!("shaders/attention_flash.wgsl")),
                "part_main",
            ),
            attention_merge: pipeline(
                gpu,
                "attention_merge",
                &with_common(include_str!("shaders/attention_flash.wgsl")),
                "merge_main",
            ),
            gather: [
                pipeline(gpu, "gather", include_str!("shaders/gather.wgsl"), "main"),
                pipeline(
                    gpu,
                    "gather_q2_0",
                    &gather_item_src(include_str!("shaders/gq_q2_0.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_iq4_nl",
                    &gather_item_src(include_str!("shaders/gq_iq4_nl.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_iq2_s",
                    &gather_item_src(include_str!("shaders/gq_iq2_s.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_iq2_xxs",
                    &gather_item_src(include_str!("shaders/gq_iq2_xxs.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_iq2_xs",
                    &gather_item_src(include_str!("shaders/gq_iq2_xs.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_iq3_xxs",
                    &gather_item_src(include_str!("shaders/gq_iq3_xxs.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_iq3_s",
                    &gather_item_src(include_str!("shaders/gq_iq3_s.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_iq1_m",
                    &gather_item_src(include_str!("shaders/gq_iq1_m.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_iq4_xs",
                    &gather_item_src(include_str!("shaders/gq_iq4_xs.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_q2_k",
                    &gather_item_src(include_str!("shaders/gq_q2_k.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_q3_k",
                    &gather_item_src(include_str!("shaders/gq_q3_k.wgsl")),
                    "main",
                ),
            ],
            gather_t: [
                pipeline(
                    gpu,
                    "gather_t",
                    include_str!("shaders/gather_t.wgsl"),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_q2_0",
                    &gather_item_t_src(include_str!("shaders/gq_q2_0.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_iq4_nl",
                    &gather_item_t_src(include_str!("shaders/gq_iq4_nl.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_iq2_s",
                    &gather_item_t_src(include_str!("shaders/gq_iq2_s.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_iq2_xxs",
                    &gather_item_t_src(include_str!("shaders/gq_iq2_xxs.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_iq2_xs",
                    &gather_item_t_src(include_str!("shaders/gq_iq2_xs.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_iq3_xxs",
                    &gather_item_t_src(include_str!("shaders/gq_iq3_xxs.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_iq3_s",
                    &gather_item_t_src(include_str!("shaders/gq_iq3_s.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_iq1_m",
                    &gather_item_t_src(include_str!("shaders/gq_iq1_m.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_iq4_xs",
                    &gather_item_t_src(include_str!("shaders/gq_iq4_xs.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_q2_k",
                    &gather_item_t_src(include_str!("shaders/gq_q2_k.wgsl")),
                    "main",
                ),
                pipeline(
                    gpu,
                    "gather_t_q3_k",
                    &gather_item_t_src(include_str!("shaders/gq_q3_k.wgsl")),
                    "main",
                ),
            ],
            round_act: pipeline(
                gpu,
                "round_act",
                &with_common(include_str!("shaders/round_act.wgsl")),
                "main",
            ),
            argmax: pipeline(gpu, "argmax", include_str!("shaders/argmax.wgsl"), "main"),
            route: pipeline(
                gpu,
                "route",
                &with_common(include_str!("shaders/route.wgsl")),
                "main",
            ),
            route_t: pipeline(
                gpu,
                "route_t",
                &with_common(include_str!("shaders/route_t.wgsl")),
                "main",
            ),
            expert: pipeline(
                gpu,
                "matvec_expert_q8",
                &with_common(include_str!("shaders/matvec_expert_q8.wgsl")),
                "main",
            ),
            expert_t: pipeline(
                gpu,
                "matvec_expert_q8_t",
                &with_common(include_str!("shaders/matvec_expert_q8_t.wgsl")),
                "main",
            ),
            skips: pipeline(
                gpu,
                "moe_skips",
                include_str!("shaders/moe_skips.wgsl"),
                "main",
            ),
            swiglu_quant: pipeline(
                gpu,
                "swiglu_quant",
                &with_common(include_str!("shaders/swiglu_quant.wgsl")),
                "main",
            ),
            combine: pipeline(
                gpu,
                "moe_combine",
                include_str!("shaders/moe_combine.wgsl"),
                "main",
            ),
            combine_t: pipeline(
                gpu,
                "moe_combine_t",
                include_str!("shaders/moe_combine_t.wgsl"),
                "main",
            ),
        }
    }

    /// The device this set of pipelines runs on.
    #[must_use]
    pub fn gpu(&self) -> &'g Gpu {
        self.gpu
    }

    /// RMS norm of `rows` rows of `n` values: `y = (x * s) * gain`, `s = 1/sqrt(mean(x^2) + eps)` (spec S19-R005).
    #[must_use]
    pub fn rmsnorm(
        &self,
        x: &wgpu::Buffer,
        gain: &wgpu::Buffer,
        y: &wgpu::Buffer,
        n: u32,
        rows: u32,
        eps: f32,
    ) -> Step {
        let groups = if n == 0 || rows == 0 {
            self.refuse(format!(
                "rmsnorm of {rows} rows of {n} values: both must be nonzero"
            ))
        } else {
            [rows, 1, 1]
        };
        let p = self.gpu.uniform(&[n, rows, eps.to_bits(), 0]);
        Step::new(
            self.gpu,
            &self.rmsnorm,
            &[(0, x), (1, gain), (2, y), (3, &p)],
            groups,
        )
    }

    /// Q8_0 quantisation of `n` activations into `n / 32` blocks (spec S19-R003).
    #[must_use]
    pub fn quantize(&self, x: &wgpu::Buffer, qa: &wgpu::Buffer, da: &wgpu::Buffer, n: u32) -> Step {
        let nb = n / 32;
        // a partial block would be dropped (the shader writes `n / 32` blocks): refuse the width instead
        let groups = if n == 0 || !n.is_multiple_of(32) {
            self.refuse(format!(
                "quantize of {n} values: the width must be a positive multiple of 32"
            ))
        } else {
            groups_1d(nb, 64)
        };
        let p = self.gpu.uniform(&[nb, 0, 0, 0]);
        Step::new(
            self.gpu,
            &self.quant,
            &[(0, x), (1, qa), (2, da), (3, &p)],
            groups,
        )
    }

    /// Q8_0 weights (`rows` x `cols`, raw GGUF bytes in `w`) times the quantised activation (`qa`, `da`) into
    /// `y` (`rows` values) (spec S19-R004).
    #[must_use]
    pub fn matvec(
        &self,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
    ) -> Step {
        let blocks = cols / 32;
        if cols == 0 || !cols.is_multiple_of(32) {
            return Step::new(
                self.gpu,
                &self.matvec,
                &[
                    (0, w),
                    (1, qa),
                    (2, da),
                    (3, y),
                    (4, &self.gpu.uniform(&[0; 4])),
                ],
                self.refuse(format!(
                    "matvec of {cols} columns: the width must be a positive multiple of 32"
                )),
            );
        }
        let p = self.gpu.uniform(&[rows, blocks, blocks * 34, WRAP]);
        let groups = if rows <= WRAP {
            [rows, 1, 1]
        } else {
            [WRAP, rows.div_ceil(WRAP), 1]
        };
        Step::new(
            self.gpu,
            &self.matvec,
            &[(0, w), (1, qa), (2, da), (3, y), (4, &p)],
            groups,
        )
    }

    /// NEOX rotation of `rows` heads of `hd` values from `src` into `dst`, at the position in `tok` (spec S19-R006).
    /// The output of row `r` goes to element `tok.pos * stride + r * hd`; `stride = 0` for a scratch buffer.
    #[must_use]
    pub fn rope(
        &self,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        cs: &wgpu::Buffer,
        tok: &wgpu::Buffer,
        dims: [u32; 3],
    ) -> Step {
        self.rope_style(src, dst, cs, tok, dims, RopeStyle::Neox)
    }

    /// Embedding gather (S19-R050, S19-R075, S19-R100): `out[0..e]` = the row `tok[0]` of `table` (`kind`, `row_bytes`
    /// per row), dequantised element by element as `strata_gguf::dequant::dequantize_row` computes it (bit-exact for
    /// every kind, the K-quant and IQ op tests). The F32, F16, BF16, Q8_0 and K-quant kinds run the single `gather.wgsl`
    /// kernel; each remaining integer kind runs its own item (`gq_*.wgsl`) and binds the `kquant.rs` lookup tables.
    #[must_use]
    pub fn gather(
        &self,
        table: &wgpu::Buffer,
        kind: EmbedKind,
        tok: &wgpu::Buffer,
        out: &wgpu::Buffer,
        e: u32,
    ) -> Step {
        let p = self
            .gpu
            .uniform(&[e, kind.code(), kind.row_bytes(e as usize) as u32, 0]);
        let pipe = &self.gather[kind.meta().pipe];
        let mut b: Vec<(u32, &wgpu::Buffer)> = vec![(0, table), (1, tok), (2, out), (3, &p)];
        for &(binding, t) in kind.gather_tables() {
            b.push((binding, self.ktables.get(t)));
        }
        let groups = if let Some(bad) = gather_shape_error(kind, e) {
            self.refuse(bad)
        } else {
            groups_1d(e, 64)
        };
        Step::new(self.gpu, pipe, &b, groups)
    }

    /// Chunk embedding gather (S19-R108): as [`Ops::gather`] for `t` tokens whose ids are `tok[0..t]`, writing
    /// `out[ti * e ..]` per token (`tok` is a `t`-word buffer). Grid `(e / 64, t, 1)`. Each token's row is computed by
    /// the same per-element arithmetic as the one-token gather (bit-identical).
    #[must_use]
    pub fn gather_t(
        &self,
        table: &wgpu::Buffer,
        kind: EmbedKind,
        tok: &wgpu::Buffer,
        out: &wgpu::Buffer,
        e: u32,
        t: u32,
    ) -> Step {
        let p = self
            .gpu
            .uniform(&[e, kind.code(), kind.row_bytes(e as usize) as u32, t]);
        let pipe = &self.gather_t[kind.meta().pipe];
        let mut b: Vec<(u32, &wgpu::Buffer)> = vec![(0, table), (1, tok), (2, out), (3, &p)];
        for &(binding, t) in kind.gather_tables() {
            b.push((binding, self.ktables.get(t)));
        }
        let groups = if t == 0 {
            self.refuse("a chunk gather of no tokens".into())
        } else if let Some(bad) = gather_shape_error(kind, e) {
            self.refuse(bad)
        } else {
            [e.div_ceil(64).max(1), t, 1]
        };
        Step::new(self.gpu, pipe, &b, groups)
    }

    /// Chunk NEOX/NORM rope (S19-R108): as [`Ops::rope_style`] for `t` tokens at `run.pos0..`. `cs` is the chunk's
    /// angle tables `[t][hd]` (token `ti`'s at `ti * hd`); the source rows are token-major (`[t][rows][hd]`). With
    /// `stride == 0` the destination is the token's own chunk scratch row block (`[t][rows][hd]`); otherwise it is the
    /// KV cache, cell `run.pos0 + ti` (`stride = n_kv * hd`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn rope_style_t(
        &self,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        cs: &wgpu::Buffer,
        dims: [u32; 3],
        style: RopeStyle,
        run: &wgpu::Buffer,
        t: u32,
    ) -> Step {
        let [rows, hd, stride] = dims;
        let p = self.gpu.uniform(&[
            rows,
            hd,
            stride,
            u32::from(style == RopeStyle::Norm),
            t.max(1),
            0,
            0,
            0,
        ]);
        Step::new(
            self.gpu,
            &self.rope_t,
            &[(0, src), (1, cs), (2, dst), (3, &p), (4, run)],
            groups_1d(t.max(1) * rows * hd / 2, 64),
        )
    }

    /// Chunk GQA attention (S19-R108): as [`Ops::attention`] for `t` tokens, one workgroup per (token, head): grid
    /// `(t, n_head, 1)`. The chunk's queries and outputs are `[t][n_head][hd]`, the score scratch `[t][n_head][max_ctx]`
    /// and the token `wg.x` attends the shared KV cache's cells `0..run.pos0 + token + 1`.
    #[must_use]
    pub fn attention_t(
        &self,
        bufs: &AttnBuffers,
        dims: AttnDims,
        run: &wgpu::Buffer,
        t: u32,
    ) -> Step {
        let scale = 1.0 / (dims.hd as f32).sqrt();
        let p = self.gpu.uniform(&[
            dims.n_head,
            dims.n_kv,
            dims.hd,
            dims.max_ctx,
            scale.to_bits(),
            t.max(1),
            0,
            0,
        ]);
        Step::new(
            self.gpu,
            &self.attention_t,
            &[
                (0, bufs.q),
                (1, bufs.kc),
                (2, bufs.vc),
                (3, bufs.sc),
                (4, bufs.out),
                (5, &p),
                (6, run),
            ],
            [t.max(1), dims.n_head, 1],
        )
    }

    /// Chunk V append (S19-R108): as [`Ops::copy_pos`] for `t` tokens. `a` is the chunk's `[t][row]` values; value `j`
    /// of token `ti` goes to `o[(run.pos0 + ti) * row + j]`. Grid `1D(t * row)`.
    #[must_use]
    pub fn copy_pos_t(
        &self,
        a: &wgpu::Buffer,
        o: &wgpu::Buffer,
        row: u32,
        run: &wgpu::Buffer,
        t: u32,
    ) -> Step {
        let n = t.max(1) * row;
        let p = self.gpu.uniform(&[n, 0, row, 0]);
        Step::new(
            self.gpu,
            &self.copy_pos_t,
            &[(0, a), (2, o), (3, &p), (4, run)],
            groups_1d(n, 64),
        )
    }

    /// Chunk router decision (S19-R108): as [`Ops::route`] for `t` tokens, one workgroup per token (grid `(t, 1, 1)`).
    /// The chunk's logits and probabilities are `[t][n]`, the ids and weights `[t][k]`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn route_t(
        &self,
        lg: &wgpu::Buffer,
        probs: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        wts: &wgpu::Buffer,
        n: u32,
        k: u32,
        norm: bool,
        t: u32,
    ) -> Step {
        let p = self.gpu.uniform(&[n, k, u32::from(norm), t.max(1)]);
        Step::new(
            self.gpu,
            &self.route_t,
            &[(0, lg), (1, probs), (2, ids), (3, wts), (4, &p)],
            [t.max(1), 1, 1],
        )
    }

    /// Chunk combine (S19-R108): as [`Ops::combine`] for `t` tokens. `x1`, `sh` and `out` are `[t][n]`, `down` is
    /// `[t][k][n]`, `wts` is `[t][k]` and `sg` is `[t]` (read only when `shared`). Grid `(n / 64, t, 1)`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn combine_t(
        &self,
        x1: &wgpu::Buffer,
        down: &wgpu::Buffer,
        wts: &wgpu::Buffer,
        sh: &wgpu::Buffer,
        sg: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n: u32,
        k: u32,
        shared: bool,
        residual: bool,
        t: u32,
    ) -> Step {
        let p = self.gpu.uniform(&[
            n,
            k,
            u32::from(shared),
            u32::from(residual),
            t.max(1),
            0,
            0,
            0,
        ]);
        Step::new(
            self.gpu,
            &self.combine_t,
            &[
                (0, x1),
                (1, down),
                (2, wts),
                (3, sh),
                (4, sg),
                (5, out),
                (6, &p),
            ],
            [n.div_ceil(64).max(1), t.max(1), 1],
        )
    }

    /// A per-run position uniform (S19-R108) holding the sub-chunk's first position; the position-bound chunk kernels
    /// ([`Ops::rope_style_t`], [`Ops::attention_t`], [`Ops::copy_pos_t`]) bind it.
    #[must_use]
    pub fn run_pos(&self, pos0: u32) -> wgpu::Buffer {
        self.gpu.uniform(&[pos0, 0, 0, 0])
    }

    /// Activation rounding of an F16 (`bf16 = false`) or BF16 matrix's input, `y = round(x)` for `n` values (S19-R048).
    #[must_use]
    pub fn round_act(&self, x: &wgpu::Buffer, y: &wgpu::Buffer, n: u32, bf16: bool) -> Step {
        let p = self.gpu.uniform(&[n, u32::from(bf16), 0, 0]);
        Step::new(
            self.gpu,
            &self.round_act,
            &[(0, x), (1, y), (2, &p)],
            groups_1d(n, 64),
        )
    }

    /// Dense F16 or BF16 matrix-vector product `y[r] = W[r] . round(x)` (S19-R089), pushed to `g` as two dispatches: the
    /// input is rounded to the matrix's type first (`round_act`, the rule of S19-R048 that the engine's `ActQuant`
    /// applies), then the rounded input is dotted with the rows by `matvec_f32`. `w` holds the `rows` x `cols` values
    /// dequantised exactly from F16 or BF16 on the host (f32, twice the bytes of the stored halves); `xr` is `cols` f32
    /// of scratch for the rounded input. Summed in the eight-lane order of the engine's f32 dot. `cols` must be a
    /// multiple of 8; `rows` need not be a multiple of 8 (the extra threads are idle).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_dense16(
        &self,
        g: &mut Graph,
        w: &wgpu::Buffer,
        x: &wgpu::Buffer,
        xr: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
        bf16: bool,
    ) {
        g.push(self.round_act(x, xr, cols, bf16));
        g.push(self.matvec_f32(w, xr, y, rows, cols));
    }

    /// A Hadamard transform site (S17-R009): `width` values per row in blocks of `block` (a power of two up to 4096, dividing
    /// `width`), the sign vector of the width (`None` = identity), the value-head reorder `(hd, nk, rep)` of an `ssm_out` input, and
    /// whether it is the row inverse of a latent embedding (`D (H z)`) rather than the input transform (`H (D x)`).
    ///
    /// # Errors
    /// [`GpuError::Shape`] for a block that is not a power of two up to 4096, a width it does not divide, a sign vector of another
    /// length, or a reorder that does not cover the width.
    pub fn hadamard_site(
        &self,
        width: usize,
        block: usize,
        signs: Option<&[f32]>,
        perm: Option<(usize, usize, usize)>,
        inverse: bool,
    ) -> Result<HadamardSite, GpuError> {
        if !block.is_power_of_two()
            || !(2..=4096).contains(&block)
            || width == 0
            || !width.is_multiple_of(block)
        {
            return Err(GpuError::Shape(format!(
                "hadamard block {block} must be a power of two in 2..=4096 dividing the width {width}"
            )));
        }
        if let Some(sg) = signs
            && sg.len() != width
        {
            return Err(GpuError::Shape(format!(
                "hadamard signs: {} values for the width {width}",
                sg.len()
            )));
        }
        if let Some((hd, nk, rep)) = perm
            && (hd == 0 || hd * nk * rep != width)
        {
            return Err(GpuError::Shape(format!(
                "hadamard reorder ({hd}, {nk}, {rep}) does not cover the width {width}"
            )));
        }
        if inverse && perm.is_some() {
            return Err(GpuError::Shape(
                "a row inverse takes no value-head reorder".into(),
            ));
        }
        let ones;
        let sg = match signs {
            Some(sg) => sg,
            None => {
                ones = vec![1.0f32; width];
                &ones
            }
        };
        Ok(HadamardSite {
            width: width as u32,
            block: block as u32,
            signs: self.buf_f32(sg)?,
            has_signs: signs.is_some(),
            perm: perm.map_or([0, 0, 0], |(a, b, c)| [a as u32, b as u32, c as u32]),
            inverse,
            scale_bits: (1.0 / (block as f32).sqrt()).to_bits(),
        })
    }

    /// `y = H (D x)` (or `D (H x)` for an inverse site) for `rows` rows of `x`; `y` must not alias `x`.
    #[must_use]
    pub fn hadamard(
        &self,
        site: &HadamardSite,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
    ) -> Step {
        let mode = match (site.inverse, site.has_signs) {
            (_, false) => 0,
            (false, true) => 1,
            (true, true) => 2,
        };
        let p = self.gpu.uniform(&[
            site.width,
            site.block,
            rows,
            mode,
            site.perm[0],
            site.perm[1],
            site.perm[2],
            site.scale_bits,
        ]);
        Step::new(
            self.gpu,
            &self.hadamard,
            &[(0, x), (1, &site.signs), (2, y), (3, &p)],
            [site.width / site.block, rows.max(1), 1],
        )
    }

    /// The dense single-token attention split over the cells (`attention_flash.wgsl`), as two steps for the graph: the per-chunk records
    /// and their merge. The same arithmetic as [`Ops::attention`] (scores, `exp_ggml` softmax, weighted values) with a different
    /// summation order across chunks. `bufs.sc` is the records' scratch: it must hold `n_head * ceil(max_ctx / 128) * (hd + 2)` f32.
    /// `None` for a shape the kernel does not take (head width over 256 or not a multiple of 4, a group of more than 8 query heads, a
    /// scratch too small): the caller then uses [`Ops::attention`].
    #[must_use]
    pub fn attention_flash(
        &self,
        bufs: &AttnBuffers,
        tok: &wgpu::Buffer,
        dims: AttnDims,
    ) -> Option<[Step; 2]> {
        if attn_shape_error(dims).is_some()
            || !dims.hd.is_multiple_of(4)
            || dims.n_head / dims.n_kv > 8
            || std::env::var_os("STRATA_GPU_FLASH_ATTN").is_some_and(|v| v == "0")
        {
            return None;
        }
        let n_chunks = dims.max_ctx.div_ceil(128);
        let need = u64::from(dims.n_head) * u64::from(n_chunks) * u64::from(dims.hd + 2) * 4;
        if bufs.sc.size() < need {
            return None;
        }
        let scale = 1.0 / (dims.hd as f32).sqrt();
        let p = self.gpu.uniform(&[
            dims.n_head,
            dims.n_kv,
            dims.hd,
            dims.max_ctx,
            scale.to_bits(),
            n_chunks,
            0,
            0,
        ]);
        let part = Step::new(
            self.gpu,
            &self.attention_part,
            &[
                (0, bufs.q),
                (1, bufs.kc),
                (2, bufs.vc),
                (3, bufs.sc),
                (5, &p),
                (6, tok),
            ],
            [dims.n_kv, n_chunks, 1],
        );
        let merge = Step::new(
            self.gpu,
            &self.attention_merge,
            &[(3, bufs.sc), (4, bufs.out), (5, &p), (6, tok)],
            [dims.n_head, 1, 1],
        );
        Some([part, merge])
    }

    /// [`Ops::matvec_f32`] pushed into the graph `g` (an F32 weight matrix and an unrounded input, as the engine's F32 matrix does).
    pub fn push_matvec_f32(
        &self,
        g: &mut Graph,
        w: &wgpu::Buffer,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
    ) {
        g.push(self.matvec_f32(w, x, y, rows, cols));
    }

    /// In-place bias add `x[i] += b[i]` for `i < n` (S19-R052); `b` is read only and `x` read and written.
    #[must_use]
    pub fn bias_add(&self, b: &wgpu::Buffer, x: &wgpu::Buffer, n: u32) -> Step {
        let p = self.gpu.uniform(&[n, 0, 0, 0]);
        Step::new(
            self.gpu,
            &self.bias_add,
            &[(0, b), (1, x), (2, &p)],
            groups_1d(n, 64),
        )
    }

    /// Chunk in-place bias add (S19-R108): as [`Ops::bias_add`] over `t` token rows of `row` values each, the bias
    /// repeating per token (`x[i] += b[i % row]`, `i < t * row`).
    #[must_use]
    pub fn bias_add_t(&self, b: &wgpu::Buffer, x: &wgpu::Buffer, row: u32, t: u32) -> Step {
        let n = t.max(1) * row;
        let p = self.gpu.uniform(&[n, row.max(1), 0, 0]);
        Step::new(
            self.gpu,
            &self.bias_add_t,
            &[(0, b), (1, x), (2, &p)],
            groups_1d(n, 64),
        )
    }

    /// As [`Ops::rope`] with the pairing of `style`: NEOX pairs `(i, i + hd/2)`, NORM pairs `(2i, 2i+1)` (S19-R052).
    #[must_use]
    pub fn rope_style(
        &self,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        cs: &wgpu::Buffer,
        tok: &wgpu::Buffer,
        dims: [u32; 3],
        style: RopeStyle,
    ) -> Step {
        let [rows, hd, stride] = dims;
        let p = self
            .gpu
            .uniform(&[rows, hd, stride, u32::from(style == RopeStyle::Norm)]);
        Step::new(
            self.gpu,
            &self.rope,
            &[(0, src), (1, cs), (2, dst), (3, &p), (4, tok)],
            groups_1d(rows * hd / 2, 64),
        )
    }

    /// As [`Ops::rope_style`], into a residency window's ring slot `tok.pos % slots` (S07-R005).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn rope_style_window(
        &self,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        cs: &wgpu::Buffer,
        tok: &wgpu::Buffer,
        dims: [u32; 3],
        style: RopeStyle,
        slots: u32,
    ) -> Step {
        let [rows, hd, stride] = dims;
        let p = self.gpu.uniform(&[
            rows,
            hd,
            stride,
            u32::from(style == RopeStyle::Norm),
            slots,
            0,
            0,
            0,
        ]);
        Step::new(
            self.gpu,
            &self.rope_window,
            &[(0, src), (1, cs), (2, dst), (3, &p), (4, tok)],
            groups_1d(rows * hd / 2, 64),
        )
    }

    /// As [`Ops::copy_pos`], into a residency window's ring slot `tok.pos % slots` (S07-R005).
    #[must_use]
    pub fn copy_pos_window(
        &self,
        a: &wgpu::Buffer,
        o: &wgpu::Buffer,
        tok: &wgpu::Buffer,
        n: u32,
        slots: u32,
    ) -> Step {
        let p = self.gpu.uniform(&[n, slots, 0, 0]);
        Step::new(
            self.gpu,
            &self.copy_pos_window,
            &[(0, a), (2, o), (3, &p), (4, tok)],
            groups_1d(n, 64),
        )
    }

    /// One block of scores over the streamed K (S07-R005): `sc[h*max_ctx + j0 + jj] = q_h . k[jj] * scale`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn kv_score_block(
        &self,
        q: &wgpu::Buffer,
        k: &wgpu::Buffer,
        sc: &wgpu::Buffer,
        dims: AttnDims,
        scale: f32,
        j0: u32,
        block: u32,
    ) -> Step {
        let p = self.gpu.uniform(&[
            dims.n_head,
            dims.n_kv,
            dims.hd,
            dims.max_ctx,
            scale.to_bits(),
            j0,
            block,
            0,
        ]);
        Step::new(
            self.gpu,
            &self.kv_score_block,
            &[(0, q), (1, k), (2, sc), (3, &p)],
            [dims.n_head, 1, 1],
        )
    }

    /// The streamed attention's softmax (S07-R005): `inv[h] = 1 / sum` over `sc[h*max_ctx + 0..n]`, the scores replaced
    /// by their exponentials. The reductions are `attention_decode.wgsl`'s.
    #[must_use]
    pub fn kv_softmax(
        &self,
        sc: &wgpu::Buffer,
        inv: &wgpu::Buffer,
        dims: AttnDims,
        n: u32,
    ) -> Step {
        let p = self.gpu.uniform(&[dims.n_head, dims.max_ctx, n, 0]);
        Step::new(
            self.gpu,
            &self.kv_softmax,
            &[(0, sc), (1, inv), (2, &p)],
            [dims.n_head, 1, 1],
        )
    }

    /// One block of the streamed value sum (S07-R005): `acc[h*hd + d] += sum_{jj<block} sc[j0+jj] * v[jj]`, in increasing
    /// `jj`, which continues the full kernel's `j = 0..n` loop exactly.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn kv_value_block(
        &self,
        sc: &wgpu::Buffer,
        v: &wgpu::Buffer,
        acc: &wgpu::Buffer,
        dims: AttnDims,
        j0: u32,
        block: u32,
    ) -> Step {
        let p = self.gpu.uniform(&[
            dims.n_head,
            dims.n_kv,
            dims.hd,
            dims.max_ctx,
            j0,
            block,
            0,
            0,
        ]);
        Step::new(
            self.gpu,
            &self.kv_value_block,
            &[(0, sc), (1, v), (2, acc), (3, &p)],
            [dims.n_head, 1, 1],
        )
    }

    /// The streamed attention's final scale (S07-R005): `out = acc * inv`, per head and dimension.
    #[must_use]
    pub fn kv_scale(
        &self,
        acc: &wgpu::Buffer,
        inv: &wgpu::Buffer,
        out: &wgpu::Buffer,
        dims: AttnDims,
    ) -> Step {
        let p = self.gpu.uniform(&[dims.n_head, dims.hd, 0, 0]);
        Step::new(
            self.gpu,
            &self.kv_scale,
            &[(0, acc), (1, inv), (2, out), (3, &p)],
            [dims.n_head, 1, 1],
        )
    }

    /// Single-token GQA attention over the device cache, cells `0..tok.n_cells` (spec S19-R007).
    #[must_use]
    pub fn attention(&self, bufs: &AttnBuffers, tok: &wgpu::Buffer, dims: AttnDims) -> Step {
        let scale = 1.0 / (dims.hd as f32).sqrt();
        if let Some(bad) = attn_shape_error(dims) {
            let p = self.gpu.uniform(&[0; 9]);
            return Step::new(
                self.gpu,
                &self.attention,
                &[
                    (0, bufs.q),
                    (1, bufs.kc),
                    (2, bufs.vc),
                    (3, bufs.sc),
                    (4, bufs.out),
                    (5, &p),
                    (6, tok),
                    (7, &self.zero_ids),
                ],
                self.refuse(bad),
            );
        }
        let p = self.gpu.uniform(&[
            dims.n_head,
            dims.n_kv,
            dims.hd,
            dims.max_ctx,
            scale.to_bits(),
            0, // ratio 0: every cell is attended (the dense path)
            0,
            0,
            0,
        ]);
        Step::new(
            self.gpu,
            &self.attention,
            &[
                (0, bufs.q),
                (1, bufs.kc),
                (2, bufs.vc),
                (3, bufs.sc),
                (4, bufs.out),
                (5, &p),
                (6, tok),
                // the shader's rank binding is not read when ratio is 0; a fixed 4-byte storage buffer keeps the layout
                (7, &self.zero_ids),
            ],
            [dims.n_head, 1, 1],
        )
    }

    /// Single-token GQA attention over the QSA-selected cells (spec S19-R112, S04-R060): as [`Ops::attention`], with
    /// the mask of `sel` and the device `rank` buffer the indexer wrote ([`crate::qsa::QsaDev::rank_buffer`]). The
    /// unselected cells are skipped in the scores, the softmax (over the selected set) and the value sum, so the
    /// output is the CPU's `attend(.., Some(select), ..)` within float rounding; with every cell selected the kernel
    /// is the dense one, bit for bit.
    #[must_use]
    pub fn attention_qsa(
        &self,
        bufs: &AttnBuffers,
        dims: AttnDims,
        sel: crate::qsa::QsaSelect,
        ratio: u32,
        rank: &wgpu::Buffer,
    ) -> Step {
        let scale = 1.0 / (dims.hd as f32).sqrt();
        if let Some(bad) = attn_shape_error(dims) {
            let p = self.gpu.uniform(&[0; 9]);
            let tok = self.gpu.uniform(&[0; 4]);
            return Step::new(
                self.gpu,
                &self.attention,
                &[
                    (0, bufs.q),
                    (1, bufs.kc),
                    (2, bufs.vc),
                    (3, bufs.sc),
                    (4, bufs.out),
                    (5, &p),
                    (6, &tok),
                    (7, rank),
                ],
                self.refuse(bad),
            );
        }
        let p = self.gpu.uniform(&[
            dims.n_head,
            dims.n_kv,
            dims.hd,
            dims.max_ctx,
            scale.to_bits(),
            ratio,
            sel.whole,
            sel.rest,
            sel.tail_start,
        ]);
        // the shared dense kernel reads `n_cells` from the token uniform; `pos` is unused by the single-token path
        let tok = self.gpu.uniform(&[0, sel.n_cells, 0, 0]);
        Step::new(
            self.gpu,
            &self.attention,
            &[
                (0, bufs.q),
                (1, bufs.kc),
                (2, bufs.vc),
                (3, bufs.sc),
                (4, bufs.out),
                (5, &p),
                (6, &tok),
                (7, rank),
            ],
            [dims.n_head, 1, 1],
        )
    }

    /// `o = a + b` for `n` values (spec S19-R008).
    #[must_use]
    pub fn add(&self, a: &wgpu::Buffer, b: &wgpu::Buffer, o: &wgpu::Buffer, n: u32) -> Step {
        let p = self.gpu.uniform(&[n, 0, 0, 0]);
        Step::new(
            self.gpu,
            &self.add,
            &[(0, a), (1, b), (2, o), (3, &p)],
            groups_1d(n, 64),
        )
    }

    /// `o = silu(a) * b` for `n` values, `a` the gate and `b` the up projection (spec S19-R008).
    #[must_use]
    pub fn silu_mul(&self, a: &wgpu::Buffer, b: &wgpu::Buffer, o: &wgpu::Buffer, n: u32) -> Step {
        let p = self.gpu.uniform(&[n, 0, 0, 0]);
        Step::new(
            self.gpu,
            &self.silu_mul,
            &[(0, a), (1, b), (2, o), (3, &p)],
            groups_1d(n, 64),
        )
    }

    /// Appends `n` values of `a` to `o` at cell `tok.pos` (the value half of the KV append, spec S19-R002).
    #[must_use]
    pub fn copy_pos(&self, a: &wgpu::Buffer, o: &wgpu::Buffer, tok: &wgpu::Buffer, n: u32) -> Step {
        let p = self.gpu.uniform(&[n, 0, 0, 0]);
        Step::new(
            self.gpu,
            &self.copy_pos,
            &[(0, a), (2, o), (3, &p), (4, tok)],
            groups_1d(n, 64),
        )
    }

    /// f32 router or vector product `y[r] = w[r] . x` for `rows` rows of `cols` f32 values (S19-R013), summed in the
    /// eight-lane order of `strata_gguf::vecdot::dot_f32_scalar`. `cols` must be a multiple of 8.
    #[must_use]
    pub fn matvec_f32(
        &self,
        w: &wgpu::Buffer,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
    ) -> Step {
        let p = self.gpu.uniform(&[rows, cols, 0, 0]);
        Step::new(
            self.gpu,
            &self.matvec_f32,
            &[(0, w), (1, x), (2, y), (3, &p)],
            [rows.div_ceil(8).max(1), 1, 1],
        )
    }

    /// Router decision (S19-R014): softmax of the `n` logits into `probs`, the `k` largest into `ids` (lower index first
    /// on equal probabilities) with their weights into `wts`, renormalised when `norm`. `k <= 16`, `k <= n`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn route(
        &self,
        lg: &wgpu::Buffer,
        probs: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        wts: &wgpu::Buffer,
        n: u32,
        k: u32,
        norm: bool,
    ) -> Step {
        let p = self.gpu.uniform(&[n, k, u32::from(norm), 0]);
        Step::new(
            self.gpu,
            &self.route,
            &[(0, lg), (1, probs), (2, ids), (3, wts), (4, &p)],
            [1, 1, 1],
        )
    }

    /// Greedy choice of the `n` logits (S19-R042): writes the lowest index of the largest value to `out[0]` and its
    /// bits to `out[1]`. The logits must be finite.
    #[must_use]
    pub fn argmax(&self, logits: &wgpu::Buffer, out: &wgpu::Buffer, n: u32) -> Step {
        let p = self.gpu.uniform(&[n, 0, 0, 0]);
        Step::new(
            self.gpu,
            &self.argmax,
            &[(0, logits), (1, out), (2, &p)],
            [1, 1, 1],
        )
    }

    /// The slot map binding of an expert matvec (ADR 0018 slice 2): the residency map and `use_map = 1`, or one dummy
    /// word and `use_map = 0` (the routed id is then the stack index, the pre-residency behaviour).
    fn map_binding<'a>(&'a self, map: Option<&'a wgpu::Buffer>) -> (&'a wgpu::Buffer, u32) {
        match map {
            Some(m) => (m, 1),
            None => (&self.zero_ids, 0),
        }
    }

    /// Per-token non-resident expert report (ADR 0018 slice 2, S08-R010): the `k` routed experts in `ids`, translated
    /// through `map` (`n_expert` i32, `-1` = not on the device), into `out` (`1 + k` u32 words). Layout: `out[0]` is the
    /// number `c` of non-resident experts, `out[1 + j]` the id of the j-th one in slot order (`j < c`), and the tail
    /// `out[1 + j]` for `c <= j < k` is zeroed. `moe_skips.wgsl` documents it beside the kernel.
    #[must_use]
    pub fn expert_skips(
        &self,
        ids: &wgpu::Buffer,
        map: &wgpu::Buffer,
        out: &wgpu::Buffer,
        k: u32,
        n_expert: u32,
    ) -> Step {
        let p = self.gpu.uniform(&[k, n_expert, 0, 0]);
        Step::new(
            self.gpu,
            &self.skips,
            &[(0, ids), (1, map), (2, out), (3, &p)],
            [1, 1, 1],
        )
    }

    /// Grouped expert matvec (S19-R015): rows `r` of the Q8_0 expert stack `w` (`rows` x `cols` per expert, `n_expert`
    /// experts) for the `slots` experts in `ids`, against the activation `qa`/`da`: one shared activation when
    /// `per_slot` is false, slot `s`'s own (`cols / 32` blocks at `s * cols / 32`) when true. Output `y[s * rows + r]`.
    #[must_use]
    pub fn expert_matvec(
        &self,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        y: &wgpu::Buffer,
        dims: ExpertDims,
    ) -> Step {
        self.expert_matvec_map(w, qa, da, ids, y, dims, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn expert_matvec_map(
        &self,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        y: &wgpu::Buffer,
        dims: ExpertDims,
        map: Option<&wgpu::Buffer>,
    ) -> Step {
        let blocks = dims.cols / 32;
        let row_bytes = blocks * 34;
        let (map_buf, use_map) = self.map_binding(map);
        let p = self.gpu.uniform(&[
            dims.rows,
            blocks,
            row_bytes,
            if dims.per_slot { blocks } else { 0 },
            dims.rows * row_bytes,
            use_map,
            0,
            0,
        ]);
        Step::new(
            self.gpu,
            &self.expert,
            &[
                (0, w),
                (1, qa),
                (2, da),
                (3, ids),
                (4, y),
                (5, &p),
                (8, map_buf),
            ],
            [dims.rows, dims.slots, 1],
        )
    }

    /// `act = silu(g) * u` over `n` values and its Q8_0 quantisation into `qa`/`da` (S19-R016). `n` is a multiple of 32.
    #[must_use]
    pub fn swiglu_quant(
        &self,
        g: &wgpu::Buffer,
        u: &wgpu::Buffer,
        act: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        n: u32,
    ) -> Step {
        let nb = n / 32;
        let p = self.gpu.uniform(&[nb, 0, 0, 0]);
        Step::new(
            self.gpu,
            &self.swiglu_quant,
            &[(0, g), (1, u), (2, act), (3, qa), (4, da), (5, &p)],
            groups_1d(nb, 64),
        )
    }

    /// Combine (S19-R017): `out = x1 + sum_s wts[s] * down[s]` in slot order, plus `sigmoid(sg[0]) * sh` when `shared`.
    /// `sh` and `sg` are read only when `shared` (pass any buffer otherwise).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn combine(
        &self,
        x1: &wgpu::Buffer,
        down: &wgpu::Buffer,
        wts: &wgpu::Buffer,
        sh: &wgpu::Buffer,
        sg: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n: u32,
        k: u32,
        shared: bool,
    ) -> Step {
        self.combine_flag(1, x1, down, wts, sh, sg, out, n, k, shared)
    }

    /// The MoE sum without a residual (S19-R092): as [`Ops::combine`] with `out = sum_s wts[s] * down[s]` (slot order),
    /// plus `sigmoid(sg[0]) * sh` when `shared`. `x1` is not read, so it is not an argument.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn moe_sum(
        &self,
        down: &wgpu::Buffer,
        wts: &wgpu::Buffer,
        sh: &wgpu::Buffer,
        sg: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n: u32,
        k: u32,
        shared: bool,
    ) -> Step {
        // binding 0 (x1) is declared by the shader; with residual = 0 it is never read, so `down` stands in for it
        self.combine_flag(0, down, down, wts, sh, sg, out, n, k, shared)
    }

    #[allow(clippy::too_many_arguments)]
    fn combine_flag(
        &self,
        residual: u32,
        x1: &wgpu::Buffer,
        down: &wgpu::Buffer,
        wts: &wgpu::Buffer,
        sh: &wgpu::Buffer,
        sg: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n: u32,
        k: u32,
        shared: bool,
    ) -> Step {
        let p = self.gpu.uniform(&[n, k, u32::from(shared), residual]);
        Step::new(
            self.gpu,
            &self.combine,
            &[
                (0, x1),
                (1, down),
                (2, wts),
                (3, sh),
                (4, sg),
                (5, out),
                (6, &p),
            ],
            groups_1d(n, 64),
        )
    }

    /// Quantises `n` values into the activation type `act` (`n` a multiple of its block size).
    #[must_use]
    pub fn quantize_act(
        &self,
        act: ActKind,
        x: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        n: u32,
    ) -> Step {
        match act {
            ActKind::Q8_0 => self.quantize(x, qa, da, n),
            ActKind::Q8K => self.quantize_k(x, qa, da, n),
            ActKind::F32 => {
                unreachable!("F32 activations are read as they are, never quantised (S19-R049)")
            }
        }
    }

    /// Q8_K quantisation of `n` values into `n / 256` blocks (S19-R022). `n` is a multiple of 256 and `n / 256` at most
    /// 65535 (one workgroup per block).
    #[must_use]
    pub fn quantize_k(
        &self,
        x: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        n: u32,
    ) -> Step {
        let nb = n / 256;
        let p = self.gpu.uniform(&[nb, 0, 0, 0]);
        Step::new(
            self.gpu,
            &self.kp.quant_q8k,
            &[(0, x), (1, qa), (2, da), (3, &p)],
            [nb.max(1), 1, 1],
        )
    }

    /// `act = silu(g) * u` and its Q8_K quantisation (S19-R028); `n` a multiple of 256.
    #[must_use]
    pub fn swiglu_quant_k(
        &self,
        g: &wgpu::Buffer,
        u: &wgpu::Buffer,
        act: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        n: u32,
    ) -> Step {
        let nb = n / 256;
        let p = self.gpu.uniform(&[nb, 0, 0, 0]);
        Step::new(
            self.gpu,
            &self.kp.swiglu_q8k,
            &[(0, g), (1, u), (2, act), (3, qa), (4, da), (5, &p)],
            [nb.max(1), 1, 1],
        )
    }

    /// One K-kind matvec kernel call (S19-R023, S19-R024): `slots` dispatches in y, `ids` the expert of each slot
    /// (`use_ids`), `x_slot` the weight blocks per slot whose activation is read (0 for a shared activation). With
    /// `map` the ids are expert ids translated through the residency table (ADR 0018 slice 2), as in
    /// the residency form of `expert_matvec_map`.
    #[allow(clippy::too_many_arguments)]
    fn kmatvec(
        &self,
        kind: WeightKind,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
        slots: u32,
        x_slot: u32,
        use_ids: bool,
        map: Option<&wgpu::Buffer>,
    ) -> Step {
        let pipe = self
            .kp
            .matvec(kind)
            .expect("kmatvec is for the K kinds; Q8_0 has its own kernels");
        let blocks = cols / kind.block() as u32;
        let row_bytes = blocks * kind.block_bytes() as u32;
        let (map_buf, use_map) = self.map_binding(map);
        let p = self.gpu.uniform(&[
            rows,
            blocks,
            row_bytes,
            x_slot,
            rows * row_bytes,
            u32::from(use_ids),
            use_map,
            0,
        ]);
        let mut b: Vec<(u32, &wgpu::Buffer)> =
            vec![(0, w), (1, qa), (2, da), (3, ids), (4, y), (5, &p)];
        b.push((8, map_buf));
        for &(binding, table) in kind.tables() {
            b.push((binding, self.ktables.get(table)));
        }
        let rows_per_group = 256 / KQ_LANES;
        Step::new(
            self.gpu,
            pipe,
            &b,
            [rows.div_ceil(rows_per_group).max(1), slots, 1],
        )
    }

    /// `y = W x` for a weight of `kind` (`rows` x `cols`, raw GGUF bytes) against the activation of `kind.act()` in
    /// `qa`/`da` (S19-R021). Q8_0 uses [`Ops::matvec`]; the K kinds use the kernels of S19-R025..R027.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_kind(
        &self,
        kind: WeightKind,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
    ) -> Step {
        match kind {
            WeightKind::Q8_0 => self.matvec(w, qa, da, y, rows, cols),
            // F32: `qa` is the f32 activation itself (`da` is unused)
            WeightKind::F32 => self.matvec_f32(w, qa, y, rows, cols),
            _ => self.kmatvec(
                kind,
                w,
                qa,
                da,
                &self.zero_ids,
                y,
                rows,
                cols,
                1,
                0,
                false,
                None,
            ),
        }
    }

    /// Grouped expert matvec (S19-R015) for any kind: as [`Ops::expert_matvec`] for Q8_0; the K kinds take the same
    /// `ids` and per-slot rule (`dims.per_slot`: the activation of slot `s` is block range `s * cols / 256`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn expert_matvec_kind(
        &self,
        kind: WeightKind,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        y: &wgpu::Buffer,
        dims: ExpertDims,
    ) -> Step {
        self.expert_matvec_kind_map(kind, w, qa, da, ids, y, dims, None)
    }

    /// The residency form of [`Ops::expert_matvec_kind`] (ADR 0018 slice 2): `w` holds only this layer's resident
    /// experts, compacted into slot order, and `map` (`n_expert` i32, `-1` = not on the device) translates each id of
    /// `ids` to its slot. A non-resident slot writes zeros to `y`; [`Ops::expert_skips`] names its id for the host.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn expert_matvec_kind_slots(
        &self,
        kind: WeightKind,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        y: &wgpu::Buffer,
        dims: ExpertDims,
        map: &wgpu::Buffer,
    ) -> Step {
        self.expert_matvec_kind_map(kind, w, qa, da, ids, y, dims, Some(map))
    }

    #[allow(clippy::too_many_arguments)]
    fn expert_matvec_kind_map(
        &self,
        kind: WeightKind,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        y: &wgpu::Buffer,
        dims: ExpertDims,
        map: Option<&wgpu::Buffer>,
    ) -> Step {
        match kind {
            WeightKind::Q8_0 => self.expert_matvec_map(w, qa, da, ids, y, dims, map),
            WeightKind::F32 => {
                let x_slot = if dims.per_slot { dims.cols } else { 0 };
                let (map_buf, use_map) = self.map_binding(map);
                let p = self
                    .gpu
                    .uniform(&[dims.rows, dims.cols, x_slot, use_map, 0, 0, 0, 0]);
                Step::new(
                    self.gpu,
                    &self.matvec_f32_expert,
                    &[(0, w), (1, qa), (2, ids), (3, y), (4, &p), (8, map_buf)],
                    [dims.rows.div_ceil(8).max(1), dims.slots, 1],
                )
            }
            _ => {
                // Activation blocks per slot, in weight blocks (the kind maps a weight block to its activation blocks).
                let x_slot = if dims.per_slot {
                    dims.cols / kind.block() as u32
                } else {
                    0
                };
                self.kmatvec(
                    kind, w, qa, da, ids, y, dims.rows, dims.cols, dims.slots, x_slot, true, map,
                )
            }
        }
    }

    /// One tiled K-kind matvec (S19-R107): the dense chunk (`experts = 0`, `t` tokens through one matrix) or the
    /// bucketed expert chunk (`experts > 0`, the workgroup's `wg.y` is the expert). Shared by the public builders.
    #[allow(clippy::too_many_arguments)]
    fn kmatvec_t(
        &self,
        kind: WeightKind,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
        t: u32,
        n_used: u32,
        experts: u32,
        per_slot: bool,
    ) -> Step {
        let pipe = self
            .kp
            .t
            .matvec(kind)
            .expect("kmatvec_t is for the K kinds; Q8_0 and F32 have their own tiled kernels");
        let blocks = cols / kind.block() as u32;
        let row_bytes = blocks * kind.block_bytes() as u32;
        let p = self.gpu.uniform(&[
            rows,
            blocks,
            row_bytes,
            n_used,
            rows * row_bytes,
            experts,
            t,
            u32::from(per_slot),
        ]);
        let mut b: Vec<(u32, &wgpu::Buffer)> =
            vec![(0, w), (1, qa), (2, da), (3, ids), (4, y), (5, &p)];
        for &(binding, table) in kind.tables() {
            b.push((binding, self.ktables.get(table)));
        }
        let rows_per_group = 256 / KQ_LANES;
        Step::new(
            self.gpu,
            pipe,
            &b,
            [rows.div_ceil(rows_per_group).max(1), experts.max(1), 1],
        )
    }

    /// Tiled (chunk) Q8_0 matvec (S19-R107): as [`Ops::matvec`] for `t` tokens. `qa`/`da` hold the chunk's activation
    /// quantisation in the flat `[t][cols / 32]` layout (one quantiser pass over the concatenated rows); `y` holds
    /// `t * rows` values.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for `t` outside `1..=`[`KQ_MAX_T`] (silently clamping used to leave rows unwritten).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_t(
        &self,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
        t: u32,
    ) -> Result<Step, GpuError> {
        if t == 0 || t > KQ_MAX_T {
            return Err(GpuError::Shape(format!(
                "a tiled matvec of {t} tokens is outside 1..={KQ_MAX_T}"
            )));
        }
        let blocks = cols / 32;
        let p = self
            .gpu
            .uniform(&[rows, blocks, blocks * 34, WRAP, t, 0, 0, 0]);
        let groups = if rows <= WRAP {
            [rows, 1, 1]
        } else {
            [WRAP, rows.div_ceil(WRAP), 1]
        };
        Ok(Step::new(
            self.gpu,
            &self.matvec_t,
            &[(0, w), (1, qa), (2, da), (3, y), (4, &p)],
            groups,
        ))
    }

    /// Tiled (chunk) f32 matvec (S19-R107): as [`Ops::matvec_f32`] for `t` tokens (`x` is `[t][cols]` f32, `y`
    /// `t * rows`).
    ///
    /// # Errors
    /// [`GpuError::Shape`] for `t` outside `1..=`[`KQ_MAX_T`].
    pub fn matvec_f32_t(
        &self,
        w: &wgpu::Buffer,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
        t: u32,
    ) -> Result<Step, GpuError> {
        if t == 0 || t > KQ_MAX_T {
            return Err(GpuError::Shape(format!(
                "a tiled f32 matvec of {t} tokens is outside 1..={KQ_MAX_T}"
            )));
        }
        let p = self.gpu.uniform(&[rows, cols, t, 0]);
        Ok(Step::new(
            self.gpu,
            &self.matvec_f32_t,
            &[(0, w), (1, x), (2, y), (3, &p)],
            [rows.div_ceil(8).max(1), 1, 1],
        ))
    }

    /// Tiled (chunk) matvec (S19-R107): `y[ti * rows + r] = W[r] . x[ti]` for `t` tokens, with `W` of `kind` and
    /// `x` quantised in the flat chunk layout (`qa`/`da` as [`Ops::quantize_act`] writes them for `t * cols` values).
    /// Bit-identical per token to [`Ops::matvec_kind`] on that token's own quantisation.
    ///
    /// # Errors
    /// [`GpuError::Shape`] for `t` outside `1..=`[`KQ_MAX_T`].
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_kind_t(
        &self,
        kind: WeightKind,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rows: u32,
        cols: u32,
        t: u32,
    ) -> Result<Step, GpuError> {
        if t == 0 || t > KQ_MAX_T {
            return Err(GpuError::Shape(format!(
                "a tiled matvec of {t} tokens is outside 1..={KQ_MAX_T}"
            )));
        }
        Ok(match kind {
            WeightKind::Q8_0 => self.matvec_t(w, qa, da, y, rows, cols, t)?,
            WeightKind::F32 => self.matvec_f32_t(w, qa, y, rows, cols, t)?,
            _ => self.kmatvec_t(
                kind,
                w,
                qa,
                da,
                &self.zero_ids,
                y,
                rows,
                cols,
                t,
                1,
                0,
                false,
            ),
        })
    }

    /// Tiled (chunk) grouped expert matvec (S19-R107): `y[a * rows + r]` for the `t * n_used` assignments `a`
    /// (token-major: assignment `a` is token `a / n_used`, slot `a % n_used`), with `ids[a]` its expert. No expert may
    /// be assigned more than [`KQ_MAX_T`] times: the workgroup scans the assignments into a `MAX_T`-entry list, and the
    /// router's distinct-per-token choice keeps it at `t`. The workgroup covers one expert (`wg.y`), scans the
    /// assignments and computes each one that selected it, so the expert's weight block is read once for the chunk. `dims.slots` must be `t * n_used`; the activation rows are `[t]` (shared,
    /// `per_slot == false`) or `[t][n_used]` (per-slot). Bit-identical per assignment to [`Ops::expert_matvec_kind`].
    ///
    /// # Errors
    /// [`GpuError::Shape`] for `t` outside `1..=`[`KQ_MAX_T`], `n_used == 0`, `dims.slots != t * n_used`, or
    /// `n_expert == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn expert_matvec_kind_t(
        &self,
        kind: WeightKind,
        w: &wgpu::Buffer,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        ids: &wgpu::Buffer,
        y: &wgpu::Buffer,
        dims: ExpertDims,
        n_expert: u32,
        n_used: u32,
        t: u32,
    ) -> Result<Step, GpuError> {
        if t == 0 || t > KQ_MAX_T {
            return Err(GpuError::Shape(format!(
                "a tiled expert matvec of {t} tokens is outside 1..={KQ_MAX_T}"
            )));
        }
        if n_used == 0 || dims.slots != t * n_used {
            return Err(GpuError::Shape(format!(
                "a tiled expert matvec of {} slots is not {t} tokens of {n_used} experts",
                dims.slots
            )));
        }
        if n_expert == 0 {
            return Err(GpuError::Shape(
                "a tiled expert matvec needs at least one expert".into(),
            ));
        }
        Ok(match kind {
            WeightKind::Q8_0 => {
                let blocks = dims.cols / 32;
                let row_bytes = blocks * 34;
                let p = self.gpu.uniform(&[
                    dims.rows,
                    blocks,
                    row_bytes,
                    n_used,
                    dims.rows * row_bytes,
                    t,
                    u32::from(dims.per_slot),
                    0,
                ]);
                Step::new(
                    self.gpu,
                    &self.expert_t,
                    &[(0, w), (1, qa), (2, da), (3, ids), (4, y), (5, &p)],
                    [dims.rows, n_expert, 1],
                )
            }
            WeightKind::F32 => {
                let p = self.gpu.uniform(&[
                    dims.rows,
                    dims.cols,
                    n_used,
                    u32::from(dims.per_slot),
                    t,
                    0,
                    0,
                    0,
                ]);
                Step::new(
                    self.gpu,
                    &self.matvec_f32_expert_t,
                    &[(0, w), (1, qa), (2, ids), (3, y), (4, &p)],
                    [dims.rows.div_ceil(8).max(1), n_expert, 1],
                )
            }
            _ => self.kmatvec_t(
                kind,
                w,
                qa,
                da,
                ids,
                y,
                dims.rows,
                dims.cols,
                t,
                n_used,
                n_expert,
                dims.per_slot,
            ),
        })
    }

    /// A storage buffer holding `data` (readable for copy-out).
    /// # Errors
    /// [`GpuError::BufferTooBig`] or the buffer creation error; see [`Gpu::storage_zeroed`].
    pub fn buf_f32(&self, data: &[f32]) -> Result<wgpu::Buffer, GpuError> {
        let b = self.gpu.storage_zeroed(
            (data.len() * 4).max(4) as u64,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        )?;
        self.gpu.write(&b, &f32_bytes(data));
        Ok(b)
    }

    /// A zeroed storage buffer of `bytes` bytes (a multiple of 4), readable for copy-out.
    ///
    /// # Errors
    /// [`GpuError::BufferTooBig`] or the buffer creation error; see [`Gpu::storage_zeroed`].
    pub fn buf_zero(&self, bytes: u64) -> Result<wgpu::Buffer, GpuError> {
        self.gpu.storage_zeroed(
            bytes.max(4),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        )
    }

    /// Runs `g` (which wrote `n` quant bytes and `nb` f32 scales), returning the quants as u32 words and the scales.
    fn read_quantized(
        &self,
        g: &Graph,
        qa: &wgpu::Buffer,
        da: &wgpu::Buffer,
        n: u32,
        nb: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        let staging = self.gpu.staging(u64::from(n));
        g.execute(self.gpu, Some((qa, &staging, u64::from(n))))?;
        let words = u32_words(&self.gpu.map_read(&staging, u64::from(n))?);
        let scales = self.run_read_f32(&Graph::new(), da, nb)?;
        Ok((words, scales))
    }

    /// Runs `graph`, copies `n` f32 of `out` back and returns them (host runner for the per-op tests).
    fn run_read_f32(
        &self,
        graph: &Graph,
        out: &wgpu::Buffer,
        n: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let staging = self.gpu.staging((n * 4) as u64);
        graph.execute(self.gpu, Some((out, &staging, (n * 4) as u64)))?;
        self.gpu.map_read_f32(&staging, n)
    }

    /// Host runner: the device argmax of `logits` (S19-R042): the index (lowest on equal values) and its value.
    ///
    /// # Errors
    /// Read-back failures; `Shape` for an empty or oversized vector.
    pub fn argmax_host(&self, logits: &[f32]) -> Result<(u32, f32), GpuError> {
        if logits.is_empty() || logits.len() > crate::stack::MAX_VOCAB {
            return Err(GpuError::Shape(format!(
                "argmax of {} values is outside 1..={}",
                logits.len(),
                crate::stack::MAX_VOCAB
            )));
        }
        let lg = self.buf_f32(logits)?;
        let out = self.buf_zero(8)?;
        let mut g = Graph::new();
        g.push(self.argmax(&lg, &out, logits.len() as u32));
        let staging = self.gpu.staging(8);
        g.execute(self.gpu, Some((&out, &staging, 8)))?;
        let words = self.gpu.map_read(&staging, 8)?;
        let idx = u32::from_le_bytes(
            words[0..4]
                .try_into()
                .map_err(|_| GpuError::Map("argmax readback".into()))?,
        );
        let val = f32::from_le_bytes(
            words[4..8]
                .try_into()
                .map_err(|_| GpuError::Map("argmax readback".into()))?,
        );
        Ok((idx, val))
    }

    /// Host runner: the Q8_0 quantiser on `x` (length a multiple of 32). Returns the quants as `n` bytes packed in u32
    /// words and the block scales (f16-rounded), as the device holds them.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn quantize_q8_0_host(&self, x: &[f32]) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        let n = x.len() as u32;
        let xb = self.buf_f32(x)?;
        let nb = x.len() / 32;
        let qa = self.buf_zero(u64::from(n))?;
        let da = self.buf_zero((nb * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.quantize(&xb, &qa, &da, n));
        self.read_quantized(&g, &qa, &da, n, nb)
    }

    /// Host runner: `W x` with Q8_0 weights `w` (`rows` x `cols`, raw GGUF bytes) and an f32 activation `x`, quantised
    /// on the device first (S19-R003, S19-R004).
    ///
    /// # Errors
    /// Read-back failures.
    pub fn matvec_q8_0_host(
        &self,
        w: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let wb = self.gpu.upload(w);
        let xb = self.buf_f32(x)?;
        let qa = self.buf_zero(cols as u64)?;
        let da = self.buf_zero((cols / 32 * 4) as u64)?;
        let y = self.buf_zero((rows * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.quantize(&xb, &qa, &da, cols as u32));
        g.push(self.matvec(&wb, &qa, &da, &y, rows as u32, cols as u32));
        self.run_read_f32(&g, &y, rows)
    }

    /// Host runner: the activation quantiser of type `act` on `x` (a multiple of its block size). Returns the quants
    /// as `x.len()` bytes packed in u32 words and one f32 scale per block, as the device holds them.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn quantize_host(&self, act: ActKind, x: &[f32]) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        if act == ActKind::F32 {
            return Err(GpuError::Unsupported(
                "F32 activations are not quantised".into(),
            ));
        }
        let n = x.len() as u32;
        let nb = x.len() / act.block();
        let xb = self.buf_f32(x)?;
        let qa = self.buf_zero(u64::from(n))?;
        let da = self.buf_zero((nb * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.quantize_act(act, &xb, &qa, &da, n));
        self.read_quantized(&g, &qa, &da, n, nb)
    }

    /// Host runner: `W x` for a weight of `kind` (`rows` x `cols`, raw GGUF bytes) and an f32 activation `x`, quantised
    /// on the device to the kind's activation type first (S19-R021).
    ///
    /// # Errors
    /// Read-back failures.
    pub fn matvec_kind_host(
        &self,
        kind: WeightKind,
        w: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let wb = self.gpu.upload(w);
        let xb = self.buf_f32(x)?;
        let act = kind.act();
        let nb = cols / act.block();
        let qa = self.buf_zero(cols as u64)?;
        let da = self.buf_zero((nb * 4) as u64)?;
        let y = self.buf_zero((rows * 4) as u64)?;
        let mut g = Graph::new();
        let (qa, da) = if act == ActKind::F32 {
            (xb.clone(), xb.clone())
        } else {
            g.push(self.quantize_act(act, &xb, &qa, &da, cols as u32));
            (qa, da)
        };
        g.push(self.matvec_kind(kind, &wb, &qa, &da, &y, rows as u32, cols as u32));
        self.run_read_f32(&g, &y, rows)
    }

    /// Host runner: the grouped expert matvec (S19-R015) of any kind, as [`Ops::expert_matvec_host`] for Q8_0.
    /// `x` is one shared activation (`cols` values) or, with `dims.per_slot`, `slots * cols` values.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn expert_matvec_kind_host(
        &self,
        kind: WeightKind,
        stack: &[u8],
        dims: ExpertDims,
        ids: &[u32],
        x: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let (rows, slots) = (dims.rows as usize, dims.slots as usize);
        let wb = self.gpu.upload(stack);
        let act = kind.act();
        let xn = x.len();
        let xb = self.buf_f32(x)?;
        let qa = self.buf_zero(xn as u64)?;
        let da = self.buf_zero((xn / act.block() * 4) as u64)?;
        let ids_buf = self.gpu.upload(
            &ids.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let y = self.buf_zero((slots * rows * 4) as u64)?;
        let mut g = Graph::new();
        let (qa, da) = if act == ActKind::F32 {
            (xb.clone(), xb.clone())
        } else {
            g.push(self.quantize_act(act, &xb, &qa, &da, xn as u32));
            (qa, da)
        };
        g.push(self.expert_matvec_kind(kind, &wb, &qa, &da, &ids_buf, &y, dims));
        self.run_read_f32(&g, &y, slots * rows)
    }

    /// Host runner: the tiled (chunk) matvec (S19-R107), as [`Ops::matvec_kind_t`]: `x` is the chunk's `t * cols`
    /// f32 values (token-major), quantised in one pass. Returns `t * rows` values.
    ///
    /// # Errors
    /// Read-back failures; the shape errors of [`Ops::matvec_kind_t`].
    pub fn matvec_kind_t_host(
        &self,
        kind: WeightKind,
        w: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
        t: usize,
    ) -> Result<Vec<f32>, GpuError> {
        let wb = self.gpu.upload(w);
        let xb = self.buf_f32(x)?;
        let act = kind.act();
        let y = self.buf_zero((t * rows * 4) as u64)?;
        let mut g = Graph::new();
        let (qa, da) = if act == ActKind::F32 {
            (xb.clone(), xb.clone())
        } else {
            let qa = self.buf_zero(x.len() as u64)?;
            let da = self.buf_zero((x.len() / act.block() * 4) as u64)?;
            g.push(self.quantize_act(act, &xb, &qa, &da, x.len() as u32));
            (qa, da)
        };
        g.push(self.matvec_kind_t(kind, &wb, &qa, &da, &y, rows as u32, cols as u32, t as u32)?);
        self.run_read_f32(&g, &y, t * rows)
    }

    /// Host runner: the tiled (chunk) grouped expert matvec (S19-R107), as [`Ops::expert_matvec_kind_t`]: `ids` holds
    /// the `dims.slots` experts (token-major assignments), `x` the activation rows (`t * cols` shared, `slots * cols`
    /// per-slot). Returns `slots * rows` values.
    ///
    /// # Errors
    /// Read-back failures; the shape errors of [`Ops::expert_matvec_kind_t`].
    #[allow(clippy::too_many_arguments)]
    pub fn expert_matvec_kind_t_host(
        &self,
        kind: WeightKind,
        stack: &[u8],
        dims: ExpertDims,
        n_expert: u32,
        n_used: u32,
        ids: &[u32],
        x: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let t = dims.slots / n_used;
        // the tiled kernel keeps at most `KQ_MAX_T` assignments of one expert (a workgroup scans them into a
        // `MAX_T`-entry list): more of one expert would be silently skipped, so refuse them here
        let mut seen: Vec<u32> = ids.to_vec();
        seen.sort_unstable();
        if seen
            .chunk_by(|a, b| a == b)
            .any(|run| run.len() > KQ_MAX_T as usize)
        {
            return Err(GpuError::Shape(format!(
                "one expert is assigned more than {KQ_MAX_T} times in a tiled expert matvec"
            )));
        }
        let wb = self.gpu.upload(stack);
        let act = kind.act();
        let xb = self.buf_f32(x)?;
        let ids_buf = self.gpu.upload(
            &ids.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let y = self.buf_zero((dims.slots as usize * dims.rows as usize * 4) as u64)?;
        let mut g = Graph::new();
        let (qa, da) = if act == ActKind::F32 {
            (xb.clone(), xb.clone())
        } else {
            let qa = self.buf_zero(x.len() as u64)?;
            let da = self.buf_zero((x.len() / act.block() * 4) as u64)?;
            g.push(self.quantize_act(act, &xb, &qa, &da, x.len() as u32));
            (qa, da)
        };
        g.push(
            self.expert_matvec_kind_t(
                kind, &wb, &qa, &da, &ids_buf, &y, dims, n_expert, n_used, t,
            )?,
        );
        self.run_read_f32(&g, &y, dims.slots as usize * dims.rows as usize)
    }

    /// Host runner: RMS norm of `rows` rows of `n` values with gain `gain` (length `n`).
    ///
    /// # Errors
    /// Read-back failures.
    pub fn rmsnorm_host(
        &self,
        x: &[f32],
        gain: &[f32],
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<Vec<f32>, GpuError> {
        let xb = self.buf_f32(x)?;
        let gb = self.buf_f32(gain)?;
        let y = self.buf_zero((rows * n * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.rmsnorm(&xb, &gb, &y, n as u32, rows as u32, eps));
        self.run_read_f32(&g, &y, rows * n)
    }

    /// Host runner: rotation of `rows` heads of `hd` values at position `pos` with `style`, with the host rope table.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn rope_style_host(
        &self,
        x: &[f32],
        rows: usize,
        hd: usize,
        pos: u32,
        freq_base: f32,
        style: RopeStyle,
    ) -> Result<Vec<f32>, GpuError> {
        let xb = self.buf_f32(x)?;
        let cs = self.buf_f32(&rope_table(hd, pos, freq_base))?;
        let tok = self.gpu.uniform(&[pos, pos + 1, 0, 0]);
        let y = self.buf_zero((rows * hd * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.rope_style(&xb, &y, &cs, &tok, [rows as u32, hd as u32, 0], style));
        self.run_read_f32(&g, &y, rows * hd)
    }

    /// Host runner: NEOX rotation of `rows` heads of `hd` values at position `pos`, with the host rope table.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn rope_host(
        &self,
        x: &[f32],
        rows: usize,
        hd: usize,
        pos: u32,
        freq_base: f32,
    ) -> Result<Vec<f32>, GpuError> {
        let xb = self.buf_f32(x)?;
        let cs = self.buf_f32(&rope_table(hd, pos, freq_base))?;
        let tok = self.gpu.uniform(&[pos, pos + 1, 0, 0]);
        let y = self.buf_zero((rows * hd * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.rope(&xb, &y, &cs, &tok, [rows as u32, hd as u32, 0]));
        self.run_read_f32(&g, &y, rows * hd)
    }

    /// Host runner: attention of one query token over `n_cells` cells of host-side caches `kc`, `vc`
    /// (`[max_ctx][n_kv][hd]`, only the first `n_cells` cells are read).
    ///
    /// # Errors
    /// Read-back failures.
    pub fn attention_host(
        &self,
        q: &[f32],
        kc: &[f32],
        vc: &[f32],
        dims: AttnDims,
        n_cells: usize,
    ) -> Result<Vec<f32>, GpuError> {
        if n_cells == 0 {
            return Err(GpuError::Shape(
                "attention_host needs at least one cache cell".into(),
            ));
        }
        let qb = self.buf_f32(q)?;
        let kb = self.buf_f32(kc)?;
        let vb = self.buf_f32(vc)?;
        let sc = self.buf_zero(u64::from(dims.n_head) * u64::from(dims.max_ctx) * 4)?;
        let out = self.buf_zero(u64::from(dims.n_head) * u64::from(dims.hd) * 4)?;
        let tok = self
            .gpu
            .uniform(&[n_cells as u32 - 1, n_cells as u32, n_cells as u32 - 1, 0]);
        let bufs = AttnBuffers {
            q: &qb,
            kc: &kb,
            vc: &vb,
            sc: &sc,
            out: &out,
        };
        let mut g = Graph::new();
        g.push(self.attention(&bufs, &tok, dims));
        self.run_read_f32(&g, &out, (dims.n_head * dims.hd) as usize)
    }

    /// Host runner: [`Ops::attention_host`] through the cell-split kernel ([`Ops::attention_flash`]); `None` when the shape does not take it.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn attention_flash_host(
        &self,
        q: &[f32],
        kc: &[f32],
        vc: &[f32],
        dims: AttnDims,
        n_cells: usize,
    ) -> Result<Option<Vec<f32>>, GpuError> {
        if n_cells == 0 {
            return Err(GpuError::Shape(
                "attention_flash_host needs at least one cache cell".into(),
            ));
        }
        let qb = self.buf_f32(q)?;
        let kb = self.buf_f32(kc)?;
        let vb = self.buf_f32(vc)?;
        let records = u64::from(dims.n_head)
            * u64::from(dims.max_ctx.div_ceil(128))
            * u64::from(dims.hd + 2)
            * 4;
        let sc =
            self.buf_zero(records.max(u64::from(dims.n_head) * u64::from(dims.max_ctx) * 4))?;
        let out = self.buf_zero(u64::from(dims.n_head) * u64::from(dims.hd) * 4)?;
        let tok = self
            .gpu
            .uniform(&[n_cells as u32 - 1, n_cells as u32, n_cells as u32 - 1, 0]);
        let bufs = AttnBuffers {
            q: &qb,
            kc: &kb,
            vc: &vb,
            sc: &sc,
            out: &out,
        };
        let Some(steps) = self.attention_flash(&bufs, &tok, dims) else {
            return Ok(None);
        };
        let mut g = Graph::new();
        for st in steps {
            g.push(st);
        }
        self.run_read_f32(&g, &out, (dims.n_head * dims.hd) as usize)
            .map(Some)
    }

    /// Host runner: elementwise `a + b`.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn add_host(&self, a: &[f32], b: &[f32]) -> Result<Vec<f32>, GpuError> {
        let ab = self.buf_f32(a)?;
        let bb = self.buf_f32(b)?;
        let o = self.buf_zero((a.len() * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.add(&ab, &bb, &o, a.len() as u32));
        self.run_read_f32(&g, &o, a.len())
    }

    /// Host runner: the f32 router product (S19-R013) of `rows` x `cols` f32 weights `w` with `x`.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn matvec_f32_host(
        &self,
        w: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let wb = self.buf_f32(w)?;
        let xb = self.buf_f32(x)?;
        let y = self.buf_zero((rows * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.matvec_f32(&wb, &xb, &y, rows as u32, cols as u32));
        self.run_read_f32(&g, &y, rows)
    }

    /// Host runner: the router decision (S19-R014) on host logits. Returns (probs, ids, wts).
    ///
    /// # Errors
    /// Read-back failures.
    pub fn route_host(&self, logits: &[f32], k: usize, norm: bool) -> Result<RouteHost, GpuError> {
        let n = logits.len();
        // the kernel's selection list is a `MAX_T`-style fixed array of 16 (`sel: array<u32, 16>`), and a k above the
        // expert count cannot be satisfied
        if k == 0 || k > 16 || k > n {
            return Err(GpuError::Shape(format!(
                "a route of {k} of {n} experts is outside 1..={}",
                n.min(16)
            )));
        }
        let lg = self.buf_f32(logits)?;
        let probs = self.buf_zero((n * 4) as u64)?;
        let ids = self.buf_zero((k * 4) as u64)?;
        let wts = self.buf_zero((k * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.route(&lg, &probs, &ids, &wts, n as u32, k as u32, norm));
        g.execute(self.gpu, None)?;
        let p_host = self.gpu.download_f32(&probs, n)?;
        let w_host = self.gpu.download_f32(&wts, k)?;
        let ids_out = u32_words(&self.gpu.download(&ids, (k * 4) as u64)?);
        Ok((p_host, ids_out, w_host))
    }

    /// Host runner: the grouped expert matvec (S19-R015). `stack` holds `n_expert` Q8_0 matrices of `rows` x `cols`
    /// (raw GGUF bytes); `x` is one shared activation (`cols` values) or `slots` activations (`slots * cols` values,
    /// `per_slot`). Quantises `x` on the device first. Returns `slots * rows` values, slot-major.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn expert_matvec_host(
        &self,
        stack: &[u8],
        dims: ExpertDims,
        ids: &[u32],
        x: &[f32],
    ) -> Result<Vec<f32>, GpuError> {
        let (rows, slots) = (dims.rows as usize, dims.slots as usize);
        let wb = self.gpu.upload(stack);
        let xn = x.len();
        let xb = self.buf_f32(x)?;
        let qa = self.buf_zero(xn as u64)?;
        let da = self.buf_zero((xn / 32 * 4) as u64)?;
        let ids_buf = self
            .gpu
            .storage_zeroed((slots * 4).max(4) as u64, wgpu::BufferUsages::COPY_DST)?;
        let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.gpu.write(&ids_buf, &id_bytes);
        let y = self.buf_zero((slots * rows * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.quantize(&xb, &qa, &da, xn as u32));
        g.push(self.expert_matvec(&wb, &qa, &da, &ids_buf, &y, dims));
        self.run_read_f32(&g, &y, slots * rows)
    }

    /// Host runner: the combine (S19-R017) of `slots` down outputs (`slots * n`, slot-major) with weights `wts`, the
    /// residual `x1` and optionally a shared output `sh` with gate logit `sg`. Returns `x1 + acc`.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn combine_host(
        &self,
        x1: &[f32],
        down: &[f32],
        wts: &[f32],
        shared: Option<(&[f32], f32)>,
    ) -> Result<Vec<f32>, GpuError> {
        let n = x1.len();
        let slots = wts.len();
        let x1b = self.buf_f32(x1)?;
        let db = self.buf_f32(down)?;
        let wb = self.buf_f32(wts)?;
        let (shb, sgb) = match shared {
            Some((sh, sg)) => (self.buf_f32(sh)?, self.buf_f32(&[sg])?),
            None => (self.buf_zero(4)?, self.buf_zero(4)?),
        };
        let o = self.buf_zero((n * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.combine(
            &x1b,
            &db,
            &wb,
            &shb,
            &sgb,
            &o,
            n as u32,
            slots as u32,
            shared.is_some(),
        ));
        self.run_read_f32(&g, &o, n)
    }

    /// Host runner: elementwise `silu(g) * u`.
    ///
    /// # Errors
    /// Read-back failures.
    pub fn silu_mul_host(&self, g_in: &[f32], u: &[f32]) -> Result<Vec<f32>, GpuError> {
        let gb = self.buf_f32(g_in)?;
        let ub = self.buf_f32(u)?;
        let o = self.buf_zero((g_in.len() * 4) as u64)?;
        let mut g = Graph::new();
        g.push(self.silu_mul(&gb, &ub, &o, g_in.len() as u32));
        self.run_read_f32(&g, &o, g_in.len())
    }
}

#[cfg(test)]
mod embed_meta_tests {
    use super::{EMBED_META, EmbedKind};
    use strata_gguf::GgmlType;

    #[test]
    fn the_embed_table_is_indexed_by_the_enum_and_round_trips_the_ggml_type() {
        for (i, m) in EMBED_META.iter().enumerate() {
            assert_eq!(m.kind as usize, i, "row {i} is {:?}", m.kind);
            assert_eq!(EmbedKind::from_ggml(m.ggml), Some(m.kind));
            assert!(m.pipe <= 11);
            assert_eq!(m.kind.row_bytes(2 * m.block_elems), 2 * m.block_bytes);
        }
        // unsupported types stay unsupported
        for ty in [
            GgmlType::Mxfp4,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Iq1S,
            GgmlType::I32,
            GgmlType::Pq2_0,
            GgmlType::Ptq1_0,
        ] {
            assert_eq!(EmbedKind::from_ggml(ty), None, "{ty:?}");
        }
        assert_eq!(EmbedKind::F16.head_kind(), None);
        assert_eq!(EmbedKind::Q4K.head_kind(), Some(super::WeightKind::Q4K));
    }
}
