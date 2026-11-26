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
    /// PTQ1_0 (Ternary Bonsai): 28-byte blocks of 128 values (five trits per byte), Q8_0 activations (`kq_ptq1_0.wgsl`).
    Ptq1_0,
    /// PQ2_0 (Ternary Bonsai): two 34-byte blocks of 128 values modelled as one 68-byte block of 256, Q8_K activations like the
    /// CPU's (`kq_pq2_0.wgsl`); widths that are not a multiple of 256 are refused.
    Pq2_0,
    /// The device form of the 2-bit Ternary Bonsai packings (`device_form`; never a file type): 36-byte blocks of 128 values, word-aligned
    /// with transposed codes, Q8_0 activations (`kq_pq2x.wgsl`). Not in [`WeightKind::ALL`], which lists the file kinds.
    Pq2x,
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

/// The form a weight matrix takes on the device. The three Ternary Bonsai 2-bit packings (Q2_0, PQ2_0, and PTQ1_0 after its repack
/// to the PQ2_0 layout) become [`WeightKind::Pq2x`]: word-aligned 36-byte blocks of 128 values with the codes transposed inside each
/// 16-weight word, which the 2-bit kernel reads with aligned loads and a third of the arithmetic (`kq_pq2x.wgsl`; RADV decode of the
/// 27B model 22 against 17 tok/s with the five-trits-per-byte PTQ1_0 kernel, whose decode costs several times a 2-bit kernel's
/// arithmetic). A matrix whose width `cols` is not a multiple of 128, and every other kind, keeps its file bytes.
/// `STRATA_PTQ1_REPACK=0` keeps PTQ1_0 native, `STRATA_PQ2X=0` keeps Q2_0 and PQ2_0 native.
pub(crate) fn device_form(
    kind: WeightKind,
    bytes: &[u8],
    cols: usize,
) -> (WeightKind, std::borrow::Cow<'_, [u8]>) {
    use rayon::prelude::*;
    let native = || (kind, std::borrow::Cow::Borrowed(bytes));
    let off = |name: &str| std::env::var_os(name).is_some_and(|v| v == "0");
    if !cols.is_multiple_of(128) || cols == 0 {
        return if kind == WeightKind::Ptq1_0 && !off("STRATA_PTQ1_REPACK") {
            // no 2-bit transposed form for this width: the PQ2_0 layout alone
            let mut out = vec![0u8; bytes.len() / 28 * 34];
            out.par_chunks_mut(34)
                .zip(bytes.par_chunks(28))
                .for_each(|(o, b)| strata_gguf::ptq1_0_block_as_pq2_0(b, o));
            (WeightKind::Pq2_0, std::borrow::Cow::Owned(out))
        } else {
            native()
        };
    }
    let x = !off("STRATA_PQ2X");
    match kind {
        WeightKind::Q2_0 if x => {
            let mut out = vec![0u8; bytes.len() / 36 * 36];
            out.par_chunks_mut(36)
                .zip(bytes.par_chunks(36))
                .for_each(|(o, pair)| pack_pq2x(o, &[(&pair[..18], 0), (&pair[18..], 64)]));
            (WeightKind::Pq2x, std::borrow::Cow::Owned(out))
        }
        WeightKind::Pq2_0 if x => {
            let mut out = vec![0u8; bytes.len() / 34 * 36];
            out.par_chunks_mut(36)
                .zip(bytes.par_chunks(34))
                .for_each(|(o, b)| pack_pq2x(o, &[(b, 0)]));
            (WeightKind::Pq2x, std::borrow::Cow::Owned(out))
        }
        WeightKind::Ptq1_0 if !off("STRATA_PTQ1_REPACK") && x => {
            let mut out = vec![0u8; bytes.len() / 28 * 36];
            out.par_chunks_mut(36)
                .zip(bytes.par_chunks(28))
                .for_each(|(o, b)| {
                    let mut pq = [0u8; 34];
                    strata_gguf::ptq1_0_block_as_pq2_0(b, &mut pq);
                    pack_pq2x(o, &[(&pq, 0)]);
                });
            (WeightKind::Pq2x, std::borrow::Cow::Owned(out))
        }
        WeightKind::Ptq1_0 if !off("STRATA_PTQ1_REPACK") => {
            let mut out = vec![0u8; bytes.len() / 28 * 34];
            out.par_chunks_mut(34)
                .zip(bytes.par_chunks(28))
                .for_each(|(o, b)| strata_gguf::ptq1_0_block_as_pq2_0(b, o));
            (WeightKind::Pq2_0, std::borrow::Cow::Owned(out))
        }
        _ => native(),
    }
}

/// [`device_form`] with owned bytes, for the tests and tools that upload a matrix themselves: the kind the matrix runs as on the device and
/// its bytes in that form.
#[must_use]
pub fn device_layout(kind: WeightKind, bytes: &[u8], cols: usize) -> (WeightKind, Vec<u8>) {
    let (k, b) = device_form(kind, bytes, cols);
    (k, b.into_owned())
}

/// One [`WeightKind::Pq2x`] block (36 bytes) from its source blocks: each `(block, first weight)` is a Q2_0 block of 64 values (18 bytes:
/// f16 scale, 16 bytes of codes, two bits each, weight `4 i + p` in bits `2 p` of byte `i`) or a PQ2_0 block of 128 (34 bytes, the same
/// layout over 32 bytes). Word 0 takes the scale of the weights 0..63 in its low half and that of 64..127 in its high half; word `1 + w`
/// holds weights `16 w .. 16 w + 15` with the code of weight `16 w + 4 j + b` in bits `2 j` of byte `b`.
fn pack_pq2x(out: &mut [u8], src: &[(&[u8], usize)]) {
    let mut codes = [0u8; 128];
    let mut scales = [0u16; 2];
    for &(b, first) in src {
        let d = u16::from_le_bytes([b[0], b[1]]);
        let n = (b.len() - 2) * 4;
        for (e, c) in codes[first..first + n].iter_mut().enumerate() {
            *c = (b[2 + e / 4] >> (2 * (e % 4))) & 3;
        }
        if first == 0 {
            scales = [d, d];
        }
        if first == 64 {
            scales[1] = d;
        }
    }
    out[0..2].copy_from_slice(&scales[0].to_le_bytes());
    out[2..4].copy_from_slice(&scales[1].to_le_bytes());
    for w in 0..8 {
        let mut word = 0u32;
        for b in 0..4 {
            for j in 0..4 {
                word |= u32::from(codes[16 * w + 4 * j + b]) << (8 * b + 2 * j);
            }
        }
        out[4 + 4 * w..8 + 4 * w].copy_from_slice(&word.to_le_bytes());
    }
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

macro_rules! meta {
    ($kind:ident, $block:expr, $bytes:expr, $ggml:ident, $act:ident, $tables:expr, $pipe:expr) => {
        Meta {
            kind: WeightKind::$kind,
            block: $block,
            bytes: $bytes,
            ggml: GgmlType::$ggml,
            act: ActKind::$act,
            tables: $tables,
            pipe: $pipe,
        }
    };
}

static META: [Meta; 19] = [
    meta!(F32, 1, 4, F32, F32, &[], NO_PIPE),
    meta!(Q8_0, 32, 34, Q8_0, Q8_0, &[], NO_PIPE),
    meta!(Q2_0, 64, 18, Q2_0, Q8_0, &[], 0),
    meta!(Ptq1_0, 128, 28, Ptq1_0, Q8_0, &[], 14),
    meta!(Pq2_0, 256, 68, Pq2_0, Q8K, &[], 15),
    // the device form; its `ggml` is only a placeholder (it is not a file kind: `WeightKind::ALL` does not list it)
    meta!(Pq2x, 128, 36, Q2_0, Q8_0, &[], 16),
    meta!(Iq4Nl, 32, 18, Iq4Nl, Q8_0, &[(6, Table::KValues)], 1),
    meta!(Iq2S, 256, 82, Iq2S, Q8K, &[(6, Table::Iq2sGrid)], 2),
    meta!(
        Iq2Xxs,
        256,
        66,
        Iq2Xxs,
        Q8K,
        &[(6, Table::Iq2xxsGrid), (7, Table::KSigns)],
        3
    ),
    meta!(
        Iq2Xs,
        256,
        74,
        Iq2Xs,
        Q8K,
        &[(6, Table::Iq2xsGrid), (7, Table::KSigns)],
        4
    ),
    meta!(
        Iq3Xxs,
        256,
        98,
        Iq3Xxs,
        Q8K,
        &[(6, Table::Iq3xxsGrid), (7, Table::KSigns)],
        5
    ),
    meta!(Iq3S, 256, 110, Iq3S, Q8K, &[(6, Table::Iq3sGrid)], 6),
    meta!(Iq1M, 256, 56, Iq1M, Q8K, &[(6, Table::Iq1sGrid)], 7),
    meta!(Iq4Xs, 256, 136, Iq4Xs, Q8K, &[(6, Table::KValues)], 8),
    meta!(Q2K, 256, 84, Q2K, Q8K, &[], 9),
    meta!(Q3K, 256, 110, Q3K, Q8K, &[], 10),
    meta!(Q4K, 256, 144, Q4K, Q8K, &[], 11),
    meta!(Q5K, 256, 176, Q5K, Q8K, &[], 12),
    meta!(Q6K, 256, 210, Q6K, Q8K, &[], 13),
];

impl WeightKind {
    /// This kind's row of [`META`].
    fn meta(self) -> &'static Meta {
        let m = &META[self as usize];
        debug_assert_eq!(m.kind, self, "the kind table is indexed by the enum");
        m
    }

    /// Every integer kind with a device kernel, Q8_0 included (F32 is not an integer kind and is not listed).
    pub const ALL: [WeightKind; 17] = [
        Self::Q8_0,
        Self::Q2_0,
        Self::Ptq1_0,
        Self::Pq2_0,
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
    use std::fmt::Write;
    // the per-assignment statements are written out for the sixteen assignments (constant indices keep the accumulators in registers; a
    // loop over a dynamically indexed private array did not), guarded by the chunk's real assignment count
    let (mut acc, mut store, mut add) = (String::new(), String::new(), String::new());
    for k in 0..16 {
        let _ = writeln!(
            acc,
            "            if ({k}u < na) {{ acc[{k}u] += ksum(wi, act_row(am[{k}u]) * p.blocks + b); }}"
        );
    }
    for k in 0..8 {
        let _ = writeln!(
            store,
            "        red8[t * 8u + {k}u] = select(acc[8u + {k}u], acc[{k}u], half == 0u);"
        );
        let _ = writeln!(
            add,
            "                red8[t * 8u + {k}u] = red8[t * 8u + {k}u] + red8[(t + h) * 8u + {k}u];"
        );
    }
    let main_t = KMAIN_T
        .replace("__ACC__", &acc)
        .replace("__STORE__", &store)
        .replace("__ADD__", &add);
    format!("{COMMON}\n{BLOCK_COMMON}\n{kind}\n{main_t}")
}

/// Compiled pipelines of the K-quant ops (spec S19-R022..R028). The Q8_0 matvec is `ops::Ops::matvec` (its own kernel).
#[derive(Clone)]
pub(crate) struct KPipes {
    pub quant_q8k: wgpu::ComputePipeline,
    pub swiglu_q8k: wgpu::ComputePipeline,
    /// One entry per pipelined kind, indexed by [`Meta::pipe`] (Q2_0, IQ4_NL, IQ2_S, IQ2_XXS, IQ2_XS, IQ3_XXS,
    /// IQ3_S, IQ1_M, IQ4_XS, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K). Q8_0 and F32 have their own kernels.
    pipes: [wgpu::ComputePipeline; 17],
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
    pipes: [wgpu::ComputePipeline; 17],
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
                mk("matvec_t_ptq1_0", include_str!("shaders/kq_ptq1_0.wgsl")),
                mk("matvec_t_pq2_0", include_str!("shaders/kq_pq2_0.wgsl")),
                mk("matvec_t_pq2x", include_str!("shaders/kq_pq2x.wgsl")),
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
                mk("matvec_ptq1_0", include_str!("shaders/kq_ptq1_0.wgsl")),
                mk("matvec_pq2_0", include_str!("shaders/kq_pq2_0.wgsl")),
                mk("matvec_pq2x", include_str!("shaders/kq_pq2x.wgsl")),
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
            // the device models two PQ2_0 blocks as one (the unit of the Q8_K activation the CPU reads for it)
            let blocks = if kind == WeightKind::Pq2_0 { 2 } else { 1 };
            assert_eq!(
                kind.block(),
                blocks * t.block_elems(),
                "{kind:?} block size"
            );
            assert_eq!(
                kind.block_bytes(),
                blocks * t.block_bytes(),
                "{kind:?} block bytes"
            );
            let is_q8k = kind.act() == ActKind::Q8K;
            assert_eq!(is_q8k, has_kernel(t), "{kind:?} Q8_K activation rule");
            let is_q80 = kind.act() == ActKind::Q8_0;
            // PQ2_0 has both CPU kernels (Q8_0 for rows that are not a multiple of 256); the device keeps the Q8_K one and
            // refuses the other widths (`check_cols` with its 256-value block)
            if kind != WeightKind::Q8_0 && kind != WeightKind::Pq2_0 {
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
        assert!(WeightKind::Pq2_0.check_cols(5120, "w").is_ok());
        assert!(
            WeightKind::Pq2_0.check_cols(128, "w").is_err(),
            "the device PQ2_0 unit is 256 values"
        );
        assert!(WeightKind::Ptq1_0.check_cols(128, "w").is_ok());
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
                assert!(kind.meta().pipe < 17, "{kind:?}");
            }
            assert_eq!(kind.block_bytes(), kind.meta().bytes);
            assert_eq!(kind.ggml(), kind.meta().ggml);
        }
    }
}
