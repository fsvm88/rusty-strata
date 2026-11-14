//! Device weight kinds and their integer kernels (spec S19-G2b, S19-R021..R028, S19 G2c-types). The matvec kernels are
//! one template (`shaders/kquant_main.wgsl`) with one item file per kind (`kq_*.wgsl`); the quantisers are
//! `quant_q8_k.wgsl` and `swiglu_quant_k.wgsl` with `q8k_common.wgsl`. Each kind's activation type is its CPU
//! `vec_dot_type` (`strata_gguf::vecdot::has_kernel` for Q8_K, `has_kernel_q8_0` for Q8_0); a test checks that without a
//! device.

use strata_gguf::GgmlType;

use crate::gpu::{Gpu, GpuError};

/// A weight type on the device (S19-R021). Each kind has one activation type (its CPU `vec_dot_type`).
///
/// Every `match` on this enum is exhaustive on purpose: a new kind must state its block size, bytes, activation and
/// tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightKind {
    /// F32: 4-byte values, f32 activations, no activation quantisation (S19-R049). Not in [`WeightKind::ALL`], which
    /// lists the integer kinds only.
    F32,
    /// Q8_0: 34-byte blocks of 32 values, Q8_0 activations (S19-R003, S19-R004).
    Q8_0,
    /// Q2_0: 18-byte blocks of 64 values (two 32-value sub-blocks), Q8_0 activations (`kq_q2_0.wgsl`).
    Q2_0,
    /// IQ4_NL: 18-byte blocks of 32 values, Q8_0 activations (`kq_iq4_nl.wgsl`).
    Iq4Nl,
    /// IQ2_S: 82-byte blocks of 256, Q8_K activations (S19-R025).
    Iq2S,
    /// IQ2_XXS: 66-byte blocks of 256, Q8_K activations (`kq_iq2_xxs.wgsl`).
    Iq2Xxs,
    /// IQ2_XS: 74-byte blocks of 256, Q8_K activations (`kq_iq2_xs.wgsl`).
    Iq2Xs,
    /// IQ3_XXS: 98-byte blocks of 256, Q8_K activations (`kq_iq3_xxs.wgsl`).
    Iq3Xxs,
    /// IQ3_S: 110-byte blocks of 256, Q8_K activations (`kq_iq3_s.wgsl`).
    Iq3S,
    /// IQ1_M: 56-byte blocks of 256, Q8_K activations (`kq_iq1_m.wgsl`).
    Iq1M,
    /// IQ4_XS: 136-byte blocks of 256, Q8_K activations (`kq_iq4_xs.wgsl`).
    Iq4Xs,
    /// Q2_K: 84-byte blocks of 256, Q8_K activations (`kq_q2_k.wgsl`).
    Q2K,
    /// Q3_K: 110-byte blocks of 256, Q8_K activations (`kq_q3_k.wgsl`).
    Q3K,
    /// Q4_K: 144-byte blocks of 256, Q8_K activations (S19-R026).
    Q4K,
    /// Q5_K: 176-byte blocks of 256, Q8_K activations (`kq_q5_k.wgsl`).
    Q5K,
    /// Q6_K: 210-byte blocks of 256, Q8_K activations (S19-R027).
    Q6K,
}

/// The activation quantisation a weight kind consumes (S19-R021).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActKind {
    /// 32-value blocks, one f32 scale each (`quant_q8_0.wgsl`).
    Q8_0,
    /// 256-value blocks, one f32 scale each (`quant_q8_k.wgsl`).
    Q8K,
    /// No quantisation: the f32 values themselves (for [`WeightKind::F32`], S19-R049).
    F32,
}

impl ActKind {
    /// Values per activation block.
    #[must_use]
    pub fn block(self) -> usize {
        match self {
            Self::Q8_0 => 32,
            Self::Q8K => 256,
            Self::F32 => 1,
        }
    }
}

/// A lookup table a kernel reads from a storage buffer (S19-R025). Each is uploaded once per device from the CPU
/// accessors of `strata_gguf::vecdot`, not copied into the shader source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Table {
    /// IQ2_S grid: 1024 entries, two u32 words each.
    Iq2sGrid,
    /// IQ2_XXS grid: 256 entries, two u32 words each.
    Iq2xxsGrid,
    /// IQ2_XS grid: 512 entries, two u32 words each.
    Iq2xsGrid,
    /// IQ3_XXS grid: 256 entries, one u32 each.
    Iq3xxsGrid,
    /// IQ3_S grid: 512 entries, one u32 each.
    Iq3sGrid,
    /// IQ1_S grid (IQ1_M reads it): 2048 entries, two u32 words each.
    Iq1sGrid,
    /// `ksigns_iq2xs`: 128 entries, one u32 each.
    KSigns,
    /// `kvalues_iq4nl`: 16 entries, one u32 each (the value's byte).
    KValues,
}

/// No K-quant pipeline (F32 and Q8_0 have their own kernels).
const NO_PIPE: usize = usize::MAX;

/// Every scalar fact of one weight kind in one row: block size, GGUF type, activation, lookup tables and the index of
/// its K-quant pipeline. Adding a kind means adding one row, not editing six parallel matches.
struct Meta {
    kind: WeightKind,
    block: usize,
    bytes: usize,
    ggml: GgmlType,
    act: ActKind,
    tables: &'static [(u32, Table)],
    pipe: usize,
}

static META: [Meta; 16] = [
    Meta {
        kind: WeightKind::F32,
        block: 1,
        bytes: 4,
        ggml: GgmlType::F32,
        act: ActKind::F32,
        tables: &[],
        pipe: NO_PIPE,
    },
    Meta {
        kind: WeightKind::Q8_0,
        block: 32,
        bytes: 34,
        ggml: GgmlType::Q8_0,
        act: ActKind::Q8_0,
        tables: &[],
        pipe: NO_PIPE,
    },
    Meta {
        kind: WeightKind::Q2_0,
        block: 64,
        bytes: 18,
        ggml: GgmlType::Q2_0,
        act: ActKind::Q8_0,
        tables: &[],
        pipe: 0,
    },
    Meta {
        kind: WeightKind::Iq4Nl,
        block: 32,
        bytes: 18,
        ggml: GgmlType::Iq4Nl,
        act: ActKind::Q8_0,
        tables: &[(6, Table::KValues)],
        pipe: 1,
    },
    Meta {
        kind: WeightKind::Iq2S,
        block: 256,
        bytes: 82,
        ggml: GgmlType::Iq2S,
        act: ActKind::Q8K,
        tables: &[(6, Table::Iq2sGrid)],
        pipe: 2,
    },
    Meta {
        kind: WeightKind::Iq2Xxs,
        block: 256,
        bytes: 66,
        ggml: GgmlType::Iq2Xxs,
        act: ActKind::Q8K,
        tables: &[(6, Table::Iq2xxsGrid), (7, Table::KSigns)],
        pipe: 3,
    },
    Meta {
        kind: WeightKind::Iq2Xs,
        block: 256,
        bytes: 74,
        ggml: GgmlType::Iq2Xs,
        act: ActKind::Q8K,
        tables: &[(6, Table::Iq2xsGrid), (7, Table::KSigns)],
        pipe: 4,
    },
    Meta {
        kind: WeightKind::Iq3Xxs,
        block: 256,
        bytes: 98,
        ggml: GgmlType::Iq3Xxs,
        act: ActKind::Q8K,
        tables: &[(6, Table::Iq3xxsGrid), (7, Table::KSigns)],
        pipe: 5,
    },
    Meta {
        kind: WeightKind::Iq3S,
        block: 256,
        bytes: 110,
        ggml: GgmlType::Iq3S,
        act: ActKind::Q8K,
        tables: &[(6, Table::Iq3sGrid)],
        pipe: 6,
    },
    Meta {
        kind: WeightKind::Iq1M,
        block: 256,
        bytes: 56,
        ggml: GgmlType::Iq1M,
        act: ActKind::Q8K,
        tables: &[(6, Table::Iq1sGrid)],
        pipe: 7,
    },
    Meta {
        kind: WeightKind::Iq4Xs,
        block: 256,
        bytes: 136,
        ggml: GgmlType::Iq4Xs,
        act: ActKind::Q8K,
        tables: &[(6, Table::KValues)],
        pipe: 8,
    },
    Meta {
        kind: WeightKind::Q2K,
        block: 256,
        bytes: 84,
        ggml: GgmlType::Q2K,
        act: ActKind::Q8K,
        tables: &[],
        pipe: 9,
    },
    Meta {
        kind: WeightKind::Q3K,
        block: 256,
        bytes: 110,
        ggml: GgmlType::Q3K,
        act: ActKind::Q8K,
        tables: &[],
        pipe: 10,
    },
    Meta {
        kind: WeightKind::Q4K,
        block: 256,
        bytes: 144,
        ggml: GgmlType::Q4K,
        act: ActKind::Q8K,
        tables: &[],
        pipe: 11,
    },
    Meta {
        kind: WeightKind::Q5K,
        block: 256,
        bytes: 176,
        ggml: GgmlType::Q5K,
        act: ActKind::Q8K,
        tables: &[],
        pipe: 12,
    },
    Meta {
        kind: WeightKind::Q6K,
        block: 256,
        bytes: 210,
        ggml: GgmlType::Q6K,
        act: ActKind::Q8K,
        tables: &[],
        pipe: 13,
    },
];

impl WeightKind {
    /// This kind's row of [`META`].
    fn meta(self) -> &'static Meta {
        let m = &META[self as usize];
        debug_assert_eq!(m.kind, self, "the kind table is indexed by the enum");
        m
    }

    /// Every integer kind with a device kernel, Q8_0 included (F32 is not an integer kind and is not listed).
    pub const ALL: [WeightKind; 15] = [
        Self::Q8_0,
        Self::Q2_0,
        Self::Iq4Nl,
        Self::Iq2S,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq3Xxs,
        Self::Iq3S,
        Self::Iq1M,
        Self::Iq4Xs,
        Self::Q2K,
        Self::Q3K,
        Self::Q4K,
        Self::Q5K,
        Self::Q6K,
    ];

    /// Values per weight block.
    #[must_use]
    pub fn block(self) -> usize {
        self.meta().block
    }

    /// Bytes per weight block (the GGUF block size).
    #[must_use]
    pub fn block_bytes(self) -> usize {
        self.meta().bytes
    }

    /// The GGUF type.
    #[must_use]
    pub fn ggml(self) -> GgmlType {
        self.meta().ggml
    }

    /// The activation type this kind consumes: the CPU's `vec_dot_type`.
    #[must_use]
    pub fn act(self) -> ActKind {
        self.meta().act
    }

    /// The tables this kind's kernel binds, as `(binding, table)`. Exact: a binding the entry point does not use is
    /// rejected by the auto layout, so each kind lists only what its shader declares.
    pub(crate) fn tables(self) -> &'static [(u32, Table)] {
        self.meta().tables
    }

    /// Checks that `cols` is a whole number of blocks.
    ///
    /// # Errors
    /// [`GpuError::Shape`] when it is not.
    pub fn check_cols(self, cols: usize, what: &str) -> Result<(), GpuError> {
        if cols == 0 || !cols.is_multiple_of(self.block()) {
            return Err(GpuError::Shape(format!(
                "{what}: {cols} columns is not a multiple of the {self:?} block ({} values)",
                self.block()
            )));
        }
        Ok(())
    }
}

const COMMON: &str = include_str!("shaders/common.wgsl");
const BLOCK_COMMON: &str = include_str!("shaders/block_common.wgsl");
const Q8K_COMMON: &str = include_str!("shaders/q8k_common.wgsl");
const KMAIN: &str = include_str!("shaders/kquant_main.wgsl");
const KMAIN_T: &str = include_str!("shaders/kquant_main_t.wgsl");

/// Lanes per row of the matvec template, mirrored from `LANES` in `kquant_main.wgsl`. A workgroup has 256 threads, so
/// it covers `256 / KQ_LANES` rows.
pub(crate) const KQ_LANES: u32 = 32;

/// Tokens in one tiled matvec call, mirrored from `MAX_T` in the tiled kernels (S19-R107).
pub const KQ_MAX_T: u32 = 16;

/// The device tables (uploaded once per device, S19-R025). Each is a storage buffer read by the kinds in
/// [`WeightKind::tables`].
pub(crate) struct KTables {
    iq2s_grid: wgpu::Buffer,
    iq2xxs_grid: wgpu::Buffer,
    iq2xs_grid: wgpu::Buffer,
    iq3xxs_grid: wgpu::Buffer,
    iq3s_grid: wgpu::Buffer,
    iq1s_grid: wgpu::Buffer,
    ksigns: wgpu::Buffer,
    kvalues: wgpu::Buffer,
}

impl KTables {
    /// Uploads every table from `strata_gguf::vecdot`.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        use strata_gguf::vecdot as v;
        let u64s = |t: &[u64]| -> Vec<u8> {
            t.iter()
                .flat_map(|e| {
                    [(*e as u32).to_le_bytes(), ((*e >> 32) as u32).to_le_bytes()].concat()
                })
                .collect()
        };
        let u32s = |t: &[u32]| -> Vec<u8> { t.iter().flat_map(|e| e.to_le_bytes()).collect() };
        let ks: Vec<u32> = v::ksigns_iq2xs().iter().map(|&b| u32::from(b)).collect();
        let kv: Vec<u32> = v::kvalues_iq4nl()
            .iter()
            .map(|&b| u32::from(b as u8))
            .collect();
        Self {
            iq2s_grid: gpu.upload(&u64s(v::iq2s_grid())),
            iq2xxs_grid: gpu.upload(&u64s(v::iq2xxs_grid())),
            iq2xs_grid: gpu.upload(&u64s(v::iq2xs_grid())),
            iq3xxs_grid: gpu.upload(&u32s(v::iq3xxs_grid())),
            iq3s_grid: gpu.upload(&u32s(v::iq3s_grid())),
            iq1s_grid: gpu.upload(&u64s(v::iq1s_grid())),
            ksigns: gpu.upload(&u32s(&ks)),
            kvalues: gpu.upload(&u32s(&kv)),
        }
    }

    /// The buffer of `t`.
    pub(crate) fn get(&self, t: Table) -> &wgpu::Buffer {
        match t {
            Table::Iq2sGrid => &self.iq2s_grid,
            Table::Iq2xxsGrid => &self.iq2xxs_grid,
            Table::Iq2xsGrid => &self.iq2xs_grid,
            Table::Iq3xxsGrid => &self.iq3xxs_grid,
            Table::Iq3sGrid => &self.iq3s_grid,
            Table::Iq1sGrid => &self.iq1s_grid,
            Table::KSigns => &self.ksigns,
            Table::KValues => &self.kvalues,
        }
    }
}

/// The matvec kernel source of a kind: the common helpers, its item file, and the shared main.
fn matvec_src(kind: &str) -> String {
    format!("{COMMON}\n{BLOCK_COMMON}\n{kind}\n{KMAIN}")
}

/// The tiled (chunk) matvec source of a kind (S19-R107): the same item file (which also defines `WItem`, `kload` and
/// `ksum`), with the tiled main.
fn matvec_t_src(kind: &str) -> String {
    format!("{COMMON}\n{BLOCK_COMMON}\n{kind}\n{KMAIN_T}")
}

/// Compiled pipelines of the K-quant ops (spec S19-R022..R028). The Q8_0 matvec is `ops::Ops::matvec` (its own kernel).
#[derive(Clone)]
pub(crate) struct KPipes {
    pub quant_q8k: wgpu::ComputePipeline,
    pub swiglu_q8k: wgpu::ComputePipeline,
    /// One entry per pipelined kind, indexed by [`Meta::pipe`] (Q2_0, IQ4_NL, IQ2_S, IQ2_XXS, IQ2_XS, IQ3_XXS,
    /// IQ3_S, IQ1_M, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K). Q8_0 and F32 have their own kernels.
    pipes: [wgpu::ComputePipeline; 14],
    /// The tiled (chunk) siblings of the fourteen matvec pipelines (S19-R107).
    pub t: KTiled,
}

impl KPipes {
    /// The K-quant matvec pipeline of `kind`, or `None` for F32/Q8_0.
    #[must_use]
    pub fn pipeline(&self, kind: WeightKind) -> Option<&wgpu::ComputePipeline> {
        let i = kind.meta().pipe;
        (i != NO_PIPE).then(|| &self.pipes[i])
    }
}

/// The tiled (chunk) matvec pipelines of the fourteen K kinds (S19-R107).
#[derive(Clone)]
pub(crate) struct KTiled {
    pipes: [wgpu::ComputePipeline; 14],
}

impl KTiled {
    /// Compiles the tiled pipelines for `gpu`.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        let mk =
            |label: &str, file: &str| crate::ops::pipeline(gpu, label, &matvec_t_src(file), "main");
        Self {
            pipes: [
                mk("matvec_t_q2_0", include_str!("shaders/kq_q2_0.wgsl")),
                mk("matvec_t_iq4_nl", include_str!("shaders/kq_iq4_nl.wgsl")),
                mk("matvec_t_iq2_s", include_str!("shaders/kq_iq2_s.wgsl")),
                mk("matvec_t_iq2_xxs", include_str!("shaders/kq_iq2_xxs.wgsl")),
                mk("matvec_t_iq2_xs", include_str!("shaders/kq_iq2_xs.wgsl")),
                mk("matvec_t_iq3_xxs", include_str!("shaders/kq_iq3_xxs.wgsl")),
                mk("matvec_t_iq3_s", include_str!("shaders/kq_iq3_s.wgsl")),
                mk("matvec_t_iq1_m", include_str!("shaders/kq_iq1_m.wgsl")),
                mk("matvec_t_iq4_xs", include_str!("shaders/kq_iq4_xs.wgsl")),
                mk("matvec_t_q2_k", include_str!("shaders/kq_q2_k.wgsl")),
                mk("matvec_t_q3_k", include_str!("shaders/kq_q3_k.wgsl")),
                mk("matvec_t_q4_k", include_str!("shaders/kq_q4_k.wgsl")),
                mk("matvec_t_q5_k", include_str!("shaders/kq_q5_k.wgsl")),
                mk("matvec_t_q6_k", include_str!("shaders/kq_q6_k.wgsl")),
            ],
        }
    }

    /// The tiled matvec pipeline of a kind (`None` for Q8_0 and F32, which have their own kernels).
    #[must_use]
    pub fn matvec(&self, kind: WeightKind) -> Option<&wgpu::ComputePipeline> {
        let i = kind.meta().pipe;
        (i != NO_PIPE).then(|| &self.pipes[i])
    }
}

impl KPipes {
    /// Compiles the K-quant pipelines for `gpu`.
    #[must_use]
    pub fn new(gpu: &Gpu) -> Self {
        let quant = format!(
            "{COMMON}\n{Q8K_COMMON}\n{}",
            include_str!("shaders/quant_q8_k.wgsl")
        );
        let swiglu = format!(
            "{COMMON}\n{Q8K_COMMON}\n{}",
            include_str!("shaders/swiglu_quant_k.wgsl")
        );
        let mk =
            |label: &str, file: &str| crate::ops::pipeline(gpu, label, &matvec_src(file), "main");
        Self {
            quant_q8k: crate::ops::pipeline(gpu, "quant_q8_k", &quant, "main"),
            swiglu_q8k: crate::ops::pipeline(gpu, "swiglu_quant_k", &swiglu, "main"),
            pipes: [
                mk("matvec_q2_0", include_str!("shaders/kq_q2_0.wgsl")),
                mk("matvec_iq4_nl", include_str!("shaders/kq_iq4_nl.wgsl")),
                mk("matvec_iq2_s", include_str!("shaders/kq_iq2_s.wgsl")),
                mk("matvec_iq2_xxs", include_str!("shaders/kq_iq2_xxs.wgsl")),
                mk("matvec_iq2_xs", include_str!("shaders/kq_iq2_xs.wgsl")),
                mk("matvec_iq3_xxs", include_str!("shaders/kq_iq3_xxs.wgsl")),
                mk("matvec_iq3_s", include_str!("shaders/kq_iq3_s.wgsl")),
                mk("matvec_iq1_m", include_str!("shaders/kq_iq1_m.wgsl")),
                mk("matvec_iq4_xs", include_str!("shaders/kq_iq4_xs.wgsl")),
                mk("matvec_q2_k", include_str!("shaders/kq_q2_k.wgsl")),
                mk("matvec_q3_k", include_str!("shaders/kq_q3_k.wgsl")),
                mk("matvec_q4_k", include_str!("shaders/kq_q4_k.wgsl")),
                mk("matvec_q5_k", include_str!("shaders/kq_q5_k.wgsl")),
                mk("matvec_q6_k", include_str!("shaders/kq_q6_k.wgsl")),
            ],
            t: KTiled::new(gpu),
        }
    }

    /// The matvec pipeline of a kind (`None` for Q8_0, which has its own kernels).
    #[must_use]
    pub fn matvec(&self, kind: WeightKind) -> Option<&wgpu::ComputePipeline> {
        let i = kind.meta().pipe;
        (i != NO_PIPE).then(|| &self.pipes[i])
    }
}

/// The IQ2_S grid as the device reads it: 1024 entries of two little-endian words (bytes 0-3, 4-7). The table is
/// `strata_gguf::vecdot::iq2s_grid()`, not a copy (ADR 0009). Kept for the spike's `DeviceMatrix` (`matvec.rs`).
#[must_use]
pub fn iq2s_grid_bytes() -> Vec<u8> {
    strata_gguf::vecdot::iq2s_grid()
        .iter()
        .flat_map(|e| {
            let lo = (*e as u32).to_le_bytes();
            let hi = ((*e >> 32) as u32).to_le_bytes();
            [lo, hi].concat()
        })
        .collect()
}

/// The weight kinds of an attention block (S19-R029): q, k and v read the same normalised input, o reads the
/// attention output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnKinds {
    /// Query projection.
    pub q: WeightKind,
    /// Key projection.
    pub k: WeightKind,
    /// Value projection.
    pub v: WeightKind,
    /// Output projection.
    pub o: WeightKind,
}

impl AttnKinds {
    /// Every projection of one kind.
    #[must_use]
    pub fn all(kind: WeightKind) -> Self {
        Self {
            q: kind,
            k: kind,
            v: kind,
            o: kind,
        }
    }
}

/// The weight kinds of a dense layer (S19-R029): attention projections, gate, up and down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerKinds {
    /// Attention projections.
    pub attn: AttnKinds,
    /// Feed-forward gate projection.
    pub gate: WeightKind,
    /// Feed-forward up projection.
    pub up: WeightKind,
    /// Feed-forward down projection.
    pub down: WeightKind,
}

impl LayerKinds {
    /// Every projection of one kind.
    #[must_use]
    pub fn all(kind: WeightKind) -> Self {
        Self {
            attn: AttnKinds::all(kind),
            gate: kind,
            up: kind,
            down: kind,
        }
    }
}

/// The weight kinds of a MoE layer (S19-R029): attention projections, the expert stacks, and the shared expert's three
/// matrices, each with its own kind (S19-R102). The shared kinds are read only when the shape has a shared expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeKinds {
    /// Attention projections.
    pub attn: AttnKinds,
    /// Expert gate stack.
    pub gate: WeightKind,
    /// Expert up stack.
    pub up: WeightKind,
    /// Expert down stack.
    pub down: WeightKind,
    /// Shared expert gate.
    pub sh_gate: WeightKind,
    /// Shared expert up.
    pub sh_up: WeightKind,
    /// Shared expert down.
    pub sh_down: WeightKind,
}

impl MoeKinds {
    /// Every projection of one kind.
    #[must_use]
    pub fn all(kind: WeightKind) -> Self {
        Self {
            attn: AttnKinds::all(kind),
            gate: kind,
            up: kind,
            down: kind,
            sh_gate: kind,
            sh_up: kind,
            sh_down: kind,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The block sizes, bytes and activation rule of every kind agree with the CPU type table and kernel lists
    /// (no device needed; runs under `STRATA_TEST_GPU=0`).
    // covers S19-R021
    // covers S19-R031
    #[test]
    fn kinds_agree_with_the_cpu_type_table() {
        use strata_gguf::vecdot::{has_kernel, has_kernel_q8_0};
        for kind in WeightKind::ALL {
            let t = kind.ggml();
            assert_eq!(kind.block(), t.block_elems(), "{kind:?} block size");
            assert_eq!(kind.block_bytes(), t.block_bytes(), "{kind:?} block bytes");
            let is_q8k = kind.act() == ActKind::Q8K;
            assert_eq!(is_q8k, has_kernel(t), "{kind:?} Q8_K activation rule");
            let is_q80 = kind.act() == ActKind::Q8_0;
            if kind != WeightKind::Q8_0 {
                assert_eq!(is_q80, has_kernel_q8_0(t), "{kind:?} Q8_0 activation rule");
            }
        }
    }

    #[test]
    fn check_cols_refuses_partial_blocks() {
        assert!(WeightKind::Q2_0.check_cols(64, "w").is_ok());
        assert!(WeightKind::Q2_0.check_cols(32, "w").is_err());
        assert!(WeightKind::Q4K.check_cols(256, "w").is_ok());
        assert!(WeightKind::Q4K.check_cols(128, "w").is_err());
        assert!(WeightKind::Iq4Nl.check_cols(96, "w").is_ok());
        assert!(WeightKind::Iq4Nl.check_cols(0, "w").is_err());
    }
}

#[cfg(test)]
mod meta_tests {
    use super::{META, NO_PIPE, WeightKind};

    #[test]
    fn the_kind_table_is_indexed_by_the_enum_and_marks_the_pipelined_kinds() {
        for (i, m) in META.iter().enumerate() {
            assert_eq!(m.kind as usize, i, "row {i} is {:?}", m.kind);
        }
        assert_eq!(WeightKind::F32.meta().pipe, NO_PIPE);
        assert_eq!(WeightKind::Q8_0.meta().pipe, NO_PIPE);
        for kind in WeightKind::ALL {
            if kind != WeightKind::Q8_0 {
                assert!(kind.meta().pipe < 14, "{kind:?}");
            }
            assert_eq!(kind.block_bytes(), kind.meta().bytes);
            assert_eq!(kind.ggml(), kind.meta().ggml);
        }
    }
}
