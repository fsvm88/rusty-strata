//! `qwen4exp` on the native Vulkan layer (port of `strata-gpu`'s Qwen4 modules, spec S19-R093; ADR 0061 item 1).
//!
//! First cut: a whole-model decode engine for synthetic fixtures (dense attention, no PLE/QSA yet). All weights are
//! dequantised to f32 on upload (BF16/F16 matrices round their input through `round_act` as the CPU does); quantised
//! activation paths and the expert store come later (M1/M3 in `ai-docs/research/qwen4-vulkan-port.md`).

use std::cell::RefCell;
use std::collections::HashMap;

use strata_engine::model4::{Hp4, Qwen4Exp, SeqState4};
use strata_engine::rope::{Sections, pair_on_extra_track};
use strata_gguf::{GgmlType, GgufSet, dequantize_row};

use crate::{Bind, Buffer, Pipeline, VkError, Vulkan, rust_shader, shader};

/// How a matrix's weights are held on the device.
enum MatData {
    /// Exact f32 values, row-major.
    F32(Buffer),
    /// Q8_0 weights repacked to the 9-word device layout (f32 scale bits + 32 int8 bytes per block).
    Q8_0(Buffer),
    /// Raw GGUF blocks of a k-quant/IQ kind (`0` Q4_K, `1` Q5_K, `2` Q6_K, `3` IQ4_XS, `4` IQ4_NL), padded a word
    /// past the end for unaligned block reads.
    Quant(Buffer, u32),
}

/// A weight matrix held in one device form, `rows x cols`, plus the input-rounding mode of its source type (`0` F16,
/// `1` BF16, `None` no rounding) for the f32 form.
struct Mat {
    rows: usize,
    cols: usize,
    round: Option<u32>,
    data: MatData,
}

impl Mat {
    fn bytes(&self) -> u64 {
        match &self.data {
            MatData::F32(b) => b.size(),
            MatData::Q8_0(b) => b.size(),
            MatData::Quant(b, _) => b.size(),
        }
    }
}

/// A hyper-connection block's weights.
struct HcW {
    norm: Buffer,
    down: Mat,
    up: Mat,
    inject: Option<Mat>,
}

/// The per-layer-embedding block's weights and persistent convolution history.
struct PleW {
    key: Mat,
    value: Mat,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv_w: Buffer,
    hist: Buffer,
    kern: usize,
    dil: usize,
}

/// One layer's weights.
struct LayerW {
    hc_attn: HcW,
    hc_ffn: HcW,
    mixer: MixerW,
    moe: MoeW,
    ple: Option<PleW>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "a layer holds one mixer; boxing adds an allocation with no measurable size need yet"
)]
enum MixerW {
    Delta {
        qkv: Mat,
        gate: Mat,
        beta: Mat,
        alpha: Mat,
        conv_w: Buffer,
        dt_bias: Buffer,
        a_gain: Buffer,
        norm: Buffer,
        out: Mat,
        /// Conv history `[kernel-1][conv_dim]`, persistent on the device.
        hist: Buffer,
        /// Recurrent state `[n_v][head_dim][head_dim]`, persistent on the device.
        state: Buffer,
    },
    Attn {
        q: Mat,
        k: Mat,
        v: Mat,
        o: Mat,
        q_norm: Buffer,
        k_norm: Buffer,
        /// f32 KV caches `[max_ctx][n_kv][head_dim]`, persistent on the device.
        kc: Buffer,
        vc: Buffer,
        qsa: Option<QsaW>,
    },
}

/// One attention layer's QSA indexer weights and persistent caches.
struct QsaW {
    q_proj: Mat,
    k_proj: Mat,
    q_norm: Buffer,
    k_norm: Buffer,
    raw: Buffer,
    pooled: Buffer,
    scores: Buffer,
    rank: Buffer,
    n_head: usize,
    dim: usize,
    top_k: usize,
    ratio: usize,
    max_blocks: usize,
}

/// Where one layer's routed expert matrices live in the GGUF (loaded on demand into the expert cache).
struct ExpertSpec {
    gate: String,
    up: String,
    down: String,
    e: usize,
    ff: usize,
    nexp: usize,
}

/// One cached expert: its three matrices and the device bytes they hold.
struct ExpertEntry {
    gate: Mat,
    up: Mat,
    down: Mat,
    bytes: u64,
    used: u64,
}

/// A budgeted LRU cache of routed experts on the device (first cut: no placement/profile, one upload per miss).
struct ExpertCache {
    entries: HashMap<(usize, usize), ExpertEntry>,
    bytes: u64,
    budget: u64,
    tick: u64,
}

impl ExpertCache {
    fn storage_bytes(ty: GgmlType, rows: usize, cols: usize) -> u64 {
        match ty {
            GgmlType::Q8_0 => (rows * (cols / 32) * 9 * 4) as u64,
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => (rows * cols * 4) as u64,
            _ => {
                let rb = cols
                    .checked_div(ty.block_elems())
                    .map(|n| n * ty.block_bytes())
                    .unwrap_or(0);
                (rows * rb + 8) as u64
            }
        }
    }

    fn need(&self, set: &GgufSet, spec: &ExpertSpec) -> u64 {
        let size = |name: &str, rows: usize, cols: usize| -> u64 {
            set.tensor_info(name)
                .map_or(0, |info| Self::storage_bytes(info.ty, rows, cols))
        };
        size(&spec.gate, spec.ff, spec.e)
            + size(&spec.up, spec.ff, spec.e)
            + size(&spec.down, spec.e, spec.ff)
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        vk: &Vulkan,
        set: &GgufSet,
        spec: &ExpertSpec,
        layer: usize,
        expert: usize,
        tick: u64,
    ) -> Result<(), VkError> {
        let key = (layer, expert);
        if let Some(e) = self.entries.get_mut(&key) {
            e.used = tick;
            return Ok(());
        }
        let need = self.need(set, spec);
        while self.bytes + need > self.budget && !self.entries.is_empty() {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.used)
                .map(|(k, _)| *k);
            if let Some(k) = victim {
                if let Some(e) = self.entries.remove(&k) {
                    self.bytes -= e.bytes;
                }
            } else {
                break;
            }
        }
        let gate = load_rows(
            vk,
            set,
            &spec.gate,
            spec.e,
            spec.ff,
            0,
            Some((expert, spec.nexp)),
        )?;
        let up = load_rows(
            vk,
            set,
            &spec.up,
            spec.e,
            spec.ff,
            0,
            Some((expert, spec.nexp)),
        )?;
        let down = load_rows(
            vk,
            set,
            &spec.down,
            spec.ff,
            spec.e,
            0,
            Some((expert, spec.nexp)),
        )?;
        let bytes = gate.bytes() + up.bytes() + down.bytes();
        self.entries.insert(
            key,
            ExpertEntry {
                gate,
                up,
                down,
                bytes,
                used: tick,
            },
        );
        self.bytes += bytes;
        Ok(())
    }
}

struct MoeW {
    router: Mat,
    expert: ExpertSpec,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    sh_gate_inp: Mat,
    wts: Buffer,
}

struct Weights {
    output: Mat,
    head: HcW,
    layers: Vec<LayerW>,
}

/// The pipelines the first cut uses.
struct Pipes {
    matvec: Pipeline,
    matvec_q8_0: Pipeline,
    kquant: Pipeline,
    rmsnorm: Pipeline,
    round_act: Pipeline,
    hc_norm: Pipeline,
    hc_silu: Pipeline,
    hc_gate: Pipeline,
    hc_combine: Pipeline,
    ple_gate: Pipeline,
    ple_conv: Pipeline,
    delta_conv: Pipeline,
    delta_gates: Pipeline,
    gdn: Pipeline,
    delta_head_gate: Pipeline,
    attn_split: Pipeline,
    rope: Pipeline,
    copy_rows: Pipeline,
    attention: Pipeline,
    qsa_key: Pipeline,
    qsa_score: Pipeline,
    qsa_rank: Pipeline,
    sgate: Pipeline,
    silu_mul: Pipeline,
    moe_combine: Pipeline,
}

/// Reusable scratch buffers (sized at load for the model's largest shapes).
struct Scratch {
    res: Buffer,
    xn: Buffer,
    rounded: Buffer,
    lo: Buffer,
    hcgate: Buffer,
    cur: Buffer,
    inject_a: Buffer,
    inject_f: Buffer,
    mixed: Buffer,
    ffn: Buffer,
    qfull: Buffer,
    qraw: Buffer,
    gate_attn: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qn: Buffer,
    kn: Buffer,
    qrot: Buffer,
    attn: Buffer,
    cs: Buffer,
    scores: Buffer,
    rank_dummy: Buffer,
    qkv: Buffer,
    z: Buffer,
    beta: Buffer,
    alpha: Buffer,
    gb: Buffer,
    conv_out: Buffer,
    delta_out: Buffer,
    normed: Buffer,
    router_logits: Buffer,
    logits: Buffer,
    ff_gate: Buffer,
    ff_up: Buffer,
    ff_act: Buffer,
    down_out: Buffer,
    shared_out: Buffer,
    shared_z: Buffer,
    zero: Buffer,
    ple_emb: Buffer,
    ple_key: Buffer,
    ple_value: Buffer,
    ple_key_n: Buffer,
    ple_query_n: Buffer,
    ple_gated: Buffer,
    ple_gates: Buffer,
    ple_gated_n: Buffer,
    ple_conv_out: Buffer,
    qsa_kraw: Buffer,
    qsa_qraw: Buffer,
    qsa_qn0: Buffer,
    qsa_qn: Buffer,
    qsa_cs: Buffer,
    act_q: Buffer,
    act_d: Buffer,
    kvt: Buffer,
}

/// A `qwen4exp` model on the Vulkan device (first cut: synthetic decode, no PLE/QSA/expert offload).
pub struct Qwen4Vk<'a> {
    cpu: Qwen4Exp<'a>,
    set: &'a GgufSet,
    max_ctx: usize,
    pipes: Pipes,
    w: Weights,
    sc: Scratch,
    pos: u32,
    prev: Vec<i64>,
    cache: RefCell<ExpertCache>,
    /// Declared last: every buffer and pipeline above frees itself on drop and needs the device alive.
    vk: Vulkan,
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn nbytes(n: usize) -> u64 {
    (n.max(1) * 4) as u64
}

fn alloc_zero(vk: &Vulkan, n: usize) -> Result<Buffer, VkError> {
    let b = vk.buffer(nbytes(n))?;
    vk.fill_zero(&b)?;
    Ok(b)
}

fn glsl(vk: &Vulkan, name: &str, nb: u32, push: u32, sg: Option<u32>) -> Result<Pipeline, VkError> {
    let spv = shader(name)
        .ok_or_else(|| VkError::new(format!("shader {name} was not built (no glslc)")))?;
    vk.pipeline(spv, nb, push, sg)
}

fn rust(vk: &Vulkan, key: &str, nb: u32, push: u32, sg: Option<u32>) -> Result<Pipeline, VkError> {
    let spv =
        rust_shader(key).ok_or_else(|| VkError::new(format!("rust shader {key} was not built")))?;
    vk.pipeline_named(key, spv, nb, push, sg)
}

fn run(
    vk: &Vulkan,
    pipe: &Pipeline,
    binds: &[Bind<'_>],
    push: &[u8],
    groups: [u32; 3],
) -> Result<(), VkError> {
    let mut rec = vk.record()?;
    vk.dispatch(&mut rec, pipe, binds, push, groups)?;
    vk.finish(&rec)?;
    vk.submit(&rec)?;
    vk.free_recorder(rec);
    Ok(())
}

fn round_mode(ty: GgmlType) -> Option<u32> {
    match ty {
        GgmlType::F16 => Some(0),
        GgmlType::Bf16 => Some(1),
        _ => None,
    }
}

fn row_bytes(ty: GgmlType, cols: usize) -> Result<usize, VkError> {
    let be = ty.block_elems();
    if be == 0 || !cols.is_multiple_of(be) {
        return Err(VkError::new(format!(
            "{cols} columns is not a whole number of {ty:?} blocks"
        )));
    }
    Ok(cols / be * ty.block_bytes())
}

/// Reads rows `[base_row .. base_row + rows]` of a 2-D tensor (or of expert `expert` in a 3-D `[cols, rows, nexp]`
/// tensor) as f32.
fn load_rows(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    cols: usize,
    rows: usize,
    base_row: usize,
    expert: Option<(usize, usize)>,
) -> Result<Mat, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    let ty = info.ty;
    if info.dims.first().copied() != Some(cols as u64) {
        return Err(VkError::new(format!(
            "{name}: dims {:?}, want first dim {cols}",
            info.dims
        )));
    }
    let rb = row_bytes(ty, cols)?;
    let stride_rows = info.dims.get(1).copied().unwrap_or(0) as usize;
    let start_bytes = match expert {
        Some((e, nexp)) => {
            if info.dims.len() < 3 || info.dims[2] as usize != nexp || base_row + rows > stride_rows
            {
                return Err(VkError::new(format!(
                    "{name}: dims {:?}, want an expert count {nexp}",
                    info.dims
                )));
            }
            (e * stride_rows + base_row) * rb
        }
        None => {
            if info.dims.len() == 1 {
                if rows != 1 || base_row != 0 || info.dims[0] as usize != cols {
                    return Err(VkError::new(format!(
                        "{name}: 1-D dims {:?}, want [{cols}]",
                        info.dims
                    )));
                }
                0
            } else if info.dims.len() != 2 || base_row + rows > stride_rows {
                return Err(VkError::new(format!(
                    "{name}: dims {:?}, want [{cols}, at least {}]",
                    info.dims,
                    base_row + rows
                )));
            } else {
                base_row * rb
            }
        }
    };
    let data = set
        .tensor_data(name)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    if ty == GgmlType::Q8_0 {
        let nb = cols / 32;
        let mut words = Vec::with_capacity(rows * nb * 9);
        for r in 0..rows {
            let from = start_bytes + r * rb;
            if from + rb > data.len() {
                return Err(VkError::new(format!("{name}: data ends before row {r}")));
            }
            for b in 0..nb {
                let blk = &data[from + b * 34..from + b * 34 + 34];
                let d = strata_gguf::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                words.push(d.to_bits());
                for w in 0..8 {
                    words.push(u32::from_le_bytes([
                        blk[2 + w * 4],
                        blk[3 + w * 4],
                        blk[4 + w * 4],
                        blk[5 + w * 4],
                    ]));
                }
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let buf = vk.buffer((bytes.len().max(4)) as u64)?;
        vk.upload(&buf, &bytes)?;
        return Ok(Mat {
            rows,
            cols,
            round: None,
            data: MatData::Q8_0(buf),
        });
    }
    let quant_kind = match ty {
        GgmlType::Q4K => Some(0u32),
        GgmlType::Q5K => Some(1),
        GgmlType::Q6K => Some(2),
        GgmlType::Iq4Xs => Some(3),
        GgmlType::Iq4Nl => Some(4),
        _ => None,
    };
    if let Some(kind) = quant_kind {
        let byte_len = rows * rb;
        let end = start_bytes + byte_len;
        if end > data.len() {
            return Err(VkError::new(format!(
                "{name}: data ends before the last row"
            )));
        }
        let padded = byte_len.next_multiple_of(4) + 8;
        let mut bytes = vec![0u8; padded];
        bytes[..byte_len].copy_from_slice(&data[start_bytes..end]);
        let buf = vk.buffer(padded as u64)?;
        vk.upload(&buf, &bytes)?;
        return Ok(Mat {
            rows,
            cols,
            round: None,
            data: MatData::Quant(buf, kind),
        });
    }
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        let from = start_bytes + r * rb;
        if from + rb > data.len() {
            return Err(VkError::new(format!("{name}: data ends before row {r}")));
        }
        dequantize_row(
            ty,
            &data[from..from + rb],
            &mut out[r * cols..(r + 1) * cols],
        )
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    }
    let w = vk.buffer((out.len() * 4) as u64)?;
    vk.upload(&w, &f32s(&out))?;
    Ok(Mat {
        rows,
        cols,
        round: round_mode(ty),
        data: MatData::F32(w),
    })
}

fn load_mat(
    vk: &Vulkan,
    set: &GgufSet,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Mat, VkError> {
    load_rows(vk, set, name, cols, rows, 0, None)
}

/// Two weight matrices that may be stored separately or fused into one tensor (the first `rows_a` rows are `a`, the
/// next `rows_b` are `b`).
#[allow(clippy::too_many_arguments)]
fn load_pair(
    vk: &Vulkan,
    set: &GgufSet,
    merged: &str,
    a: &str,
    b: &str,
    cols: usize,
    rows_a: usize,
    rows_b: usize,
) -> Result<(Mat, Mat), VkError> {
    if set.tensor_info(merged).is_some() {
        let ma = load_rows(vk, set, merged, cols, rows_a, 0, None)?;
        let mb = load_rows(vk, set, merged, cols, rows_b, rows_a, None)?;
        Ok((ma, mb))
    } else {
        Ok((
            load_mat(vk, set, a, rows_a, cols)?,
            load_mat(vk, set, b, rows_b, cols)?,
        ))
    }
}

fn load_vec(vk: &Vulkan, set: &GgufSet, name: &str) -> Result<Buffer, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    let len = info.dims.iter().product::<u64>() as usize;
    let ty = info.ty;
    let data = set
        .tensor_data(name)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    let rb = row_bytes(ty, len)?;
    if data.len() < rb {
        return Err(VkError::new(format!(
            "{name}: data is shorter than {len} values"
        )));
    }
    let mut out = vec![0f32; len];
    dequantize_row(ty, &data[..rb], &mut out).map_err(|e| VkError::new(format!("{name}: {e}")))?;
    let b = vk.buffer(nbytes(len))?;
    vk.upload(&b, &f32s(&out))?;
    Ok(b)
}

fn load_hc(
    vk: &Vulkan,
    set: &GgufSet,
    prefix: &str,
    dh: usize,
    rank: usize,
    hc: usize,
    with_inject: bool,
) -> Result<HcW, VkError> {
    let norm = load_vec(vk, set, &format!("{prefix}_norm.weight"))?;
    let (down, inject) = if with_inject {
        let (down, inj) = load_pair(
            vk,
            set,
            &format!("{prefix}_down_inject.weight"),
            &format!("{prefix}_down.weight"),
            &format!("{prefix}_inject.weight"),
            dh,
            rank,
            hc,
        )?;
        (down, Some(inj))
    } else {
        (
            load_mat(vk, set, &format!("{prefix}_down.weight"), rank, dh)?,
            None,
        )
    };
    let up = load_mat(vk, set, &format!("{prefix}_up.weight"), dh, rank)?;
    Ok(HcW {
        norm,
        down,
        up,
        inject,
    })
}

fn embedding_row(set: &GgufSet, name: &str, row: usize, cols: usize) -> Result<Vec<f32>, VkError> {
    let info = set
        .tensor_info(name)
        .ok_or_else(|| VkError::new(format!("missing tensor {name}")))?;
    if info.dims.first().copied() != Some(cols as u64)
        || info.dims.get(1).copied().unwrap_or(0) as usize <= row
    {
        return Err(VkError::new(format!(
            "{name}: row {row} outside {:?}",
            info.dims
        )));
    }
    let ty = info.ty;
    let rb = row_bytes(ty, cols)?;
    let data = set
        .tensor_data(name)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    let from = row * rb;
    if from + rb > data.len() {
        return Err(VkError::new(format!("{name}: row {row} past the data")));
    }
    let mut out = vec![0f32; cols];
    dequantize_row(ty, &data[from..from + rb], &mut out)
        .map_err(|e| VkError::new(format!("{name}: {e}")))?;
    Ok(out)
}

/// The rope `(cos, sin)` table of one position, `n_rot` values (pairs interleaved; imrope extra-track pairs get
/// `(1, 0)`).
fn rope_pairs(n_rot: usize, pos: u32, freq_base: f32, sections: Option<&Sections>) -> Vec<f32> {
    let theta_scale = freq_base.powf(-2.0 / n_rot as f32);
    let mut theta = pos as f32;
    let mut out = Vec::with_capacity(n_rot);
    for pair in 0..n_rot / 2 {
        if sections.is_some_and(|s| pair_on_extra_track(pair, s)) {
            out.extend([1.0, 0.0]);
        } else {
            out.extend([theta.cos(), theta.sin()]);
        }
        theta *= theta_scale;
    }
    out
}

/// Host router decision, the WGSL `route.wgsl` / CPU `route_traced` order.
fn route_host(logits: &[f32], k: usize, norm: bool) -> (Vec<usize>, Vec<f32>) {
    let n = logits.len();
    let m = logits.iter().copied().fold(-3.0e38f32, f32::max);
    let mut exps = vec![0.0f32; n];
    let mut sum = 0.0f32;
    for i in 0..n {
        let e = (logits[i] - m).exp();
        exps[i] = e;
        sum += e;
    }
    let inv = 1.0f32 / sum;
    let probs: Vec<f32> = exps.iter().map(|&e| e * inv).collect();
    let mut sel = Vec::with_capacity(k);
    for _ in 0..k {
        let mut bv = -1.0f32;
        let mut bi = 0xFFFF_FFFFu32;
        for (i, &v) in probs.iter().enumerate() {
            if sel.contains(&i) {
                continue;
            }
            if v > bv || (v == bv && (i as u32) < bi) {
                bv = v;
                bi = i as u32;
            }
        }
        sel.push(if bi == 0xFFFF_FFFF { 0 } else { bi as usize });
    }
    let mut wts = Vec::with_capacity(k);
    let mut total = 0.0f32;
    for &id in &sel {
        let w = if id < n { probs[id] } else { 0.0 };
        wts.push(w);
        total += w;
    }
    let d = total.max(6.103_515_6e-5);
    for w in &mut wts {
        if norm {
            *w /= d;
        }
    }
    (sel, wts)
}

impl<'a> Qwen4Vk<'a> {
    /// Opens a `qwen4exp` GGUF set on the Vulkan device (synthetic fixtures first: no PLE, no indexer).
    pub fn open(set: &'a GgufSet, max_ctx: usize) -> Result<Self, VkError> {
        let cpu = Qwen4Exp::load(set).map_err(|e| VkError::new(format!("qwen4exp load: {e}")))?;
        if max_ctx > cpu.hp.dense_limit {
            return Err(VkError::new(format!(
                "context {max_ctx} exceeds the dense limit {} of this file's sparse layers",
                cpu.hp.dense_limit
            )));
        }
        let vk = Vulkan::new()?;
        let pipes = Pipes {
            matvec: glsl(&vk, "matvec_f32_t", 3, 12, None)?,
            matvec_q8_0: glsl(&vk, "matvec_q8_0_exact", 4, 8, None)?,
            kquant: glsl(&vk, "kquant_matvec", 5, 16, None)?,
            rmsnorm: glsl(&vk, "rmsnorm", 3, 12, None)?,
            round_act: rust(&vk, "round_act::round_act", 2, 16, None)?,
            hc_norm: rust(&vk, "hc::hc_norm", 3, 16, None)?,
            hc_silu: rust(&vk, "hc::hc_silu", 1, 16, None)?,
            hc_gate: rust(&vk, "hc::hc_gate", 3, 16, None)?,
            hc_combine: rust(&vk, "hc::hc_combine", 3, 16, None)?,
            ple_gate: rust(&vk, "ple::ple_gate", 5, 16, None)?,
            ple_conv: rust(&vk, "ple::ple_conv", 6, 16, None)?,
            delta_conv: glsl(&vk, "delta_conv", 5, 16, None)?,
            delta_gates: glsl(&vk, "delta_gates", 5, 8, None)?,
            gdn: glsl(&vk, "gdn", 5, 20, None)?,
            delta_head_gate: glsl(&vk, "delta_head_gate", 4, 8, None)?,
            attn_split: glsl(&vk, "attn_split", 3, 12, None)?,
            rope: glsl(&vk, "rope_neox", 3, 24, None)?,
            copy_rows: glsl(&vk, "copy_rows", 2, 12, None)?,
            attention: rust(&vk, "attention::attention_decode", 6, 48, None)?,
            qsa_key: rust(&vk, "qsa::qsa_key", 4, 32, None)?,
            qsa_score: rust(&vk, "qsa::qsa_score", 3, 16, None)?,
            qsa_rank: rust(&vk, "qsa::qsa_rank", 2, 16, None)?,
            sgate: glsl(&vk, "sigmoid_gate", 2, 4, None)?,
            silu_mul: rust(&vk, "silu_mul", 3, 4, None)?,
            moe_combine: rust(&vk, "moe::moe_combine", 6, 16, None)?,
        };
        let hp = &cpu.hp;
        let (e, hc, he, rank) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank);
        let (nh, nkv, hd, n_rot) = (hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot);
        let lin = &hp.linear;
        let (conv_dim, value_dim, nv) = (lin.conv_dim(), lin.value_dim(), lin.n_v_heads);
        let mut layers = Vec::with_capacity(hp.n_layer);
        for il in 0..hp.n_layer {
            let t = |s: &str| format!("blk.{il}.{s}");
            let hc_attn = load_hc(&vk, set, &t("hc_attn"), he, rank, hc, true)?;
            let hc_ffn = load_hc(&vk, set, &t("hc_ffn"), he, rank, hc, true)?;
            let mixer = if hp.recurrent[il] {
                let (qkv, gate) = load_pair(
                    &vk,
                    set,
                    &t("attn_qkv_gate.weight"),
                    &t("attn_qkv.weight"),
                    &t("attn_gate.weight"),
                    e,
                    conv_dim,
                    value_dim,
                )?;
                let (beta, alpha) = load_pair(
                    &vk,
                    set,
                    &t("ssm_beta_alpha.weight"),
                    &t("ssm_beta.weight"),
                    &t("ssm_alpha.weight"),
                    e,
                    nv,
                    nv,
                )?;
                let conv_w = load_vec(&vk, set, &t("ssm_conv1d.weight"))?;
                let dt_bias = load_vec(&vk, set, &t("ssm_dt.bias"))?;
                let a_gain = load_vec(&vk, set, &t("ssm_a"))?;
                let norm = load_vec(&vk, set, &t("ssm_norm.weight"))?;
                let out = load_mat(&vk, set, &t("ssm_out.weight"), e, value_dim)?;
                let hist = alloc_zero(&vk, lin.window_len())?;
                let state = alloc_zero(&vk, lin.state_len())?;
                MixerW::Delta {
                    qkv,
                    gate,
                    beta,
                    alpha,
                    conv_w,
                    dt_bias,
                    a_gain,
                    norm,
                    out,
                    hist,
                    state,
                }
            } else {
                let q = load_mat(&vk, set, &t("attn_q.weight"), 2 * hd * nh, e)?;
                let k = load_mat(&vk, set, &t("attn_k.weight"), hd * nkv, e)?;
                let v = load_mat(&vk, set, &t("attn_v.weight"), hd * nkv, e)?;
                let o = load_mat(&vk, set, &t("attn_output.weight"), e, hd * nh)?;
                let q_norm = load_vec(&vk, set, &t("attn_q_norm.weight"))?;
                let k_norm = load_vec(&vk, set, &t("attn_k_norm.weight"))?;
                let kvcells = max_ctx * nkv * hd;
                let kc = alloc_zero(&vk, kvcells)?;
                let vc = alloc_zero(&vk, kvcells)?;
                let ratio = hp.ratios.get(il).copied().unwrap_or(0);
                let qsa = match (
                    hp.index,
                    ratio,
                    set.tensor_info(&t("indexer.q_proj.weight")),
                ) {
                    (Some((ih, idim, top_k)), r, Some(_)) if r > 0 => {
                        let q_proj = load_mat(&vk, set, &t("indexer.q_proj.weight"), ih * idim, e)?;
                        let k_proj = load_mat(&vk, set, &t("indexer.k_proj.weight"), idim, e)?;
                        let q_norm = load_vec(&vk, set, &t("indexer.q_norm.weight"))?;
                        let k_norm = load_vec(&vk, set, &t("indexer.k_norm.weight"))?;
                        let max_blocks = (max_ctx / r).max(1);
                        let raw = alloc_zero(&vk, max_ctx * idim)?;
                        let pooled = alloc_zero(&vk, max_blocks * idim)?;
                        let scores = alloc_zero(&vk, max_blocks)?;
                        let rank = alloc_zero(&vk, max_blocks)?;
                        Some(QsaW {
                            q_proj,
                            k_proj,
                            q_norm,
                            k_norm,
                            raw,
                            pooled,
                            scores,
                            rank,
                            n_head: ih,
                            dim: idim,
                            top_k,
                            ratio: r,
                            max_blocks,
                        })
                    }
                    _ => None,
                };
                MixerW::Attn {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                    kc,
                    vc,
                    qsa,
                }
            };
            let router = load_mat(&vk, set, &t("ffn_gate_inp.weight"), hp.n_expert, e)?;
            let expert = ExpertSpec {
                gate: t("ffn_gate_exps.weight"),
                up: t("ffn_up_exps.weight"),
                down: t("ffn_down_exps.weight"),
                e,
                ff: hp.n_ff_exp,
                nexp: hp.n_expert,
            };
            let sh_gate = load_mat(&vk, set, &t("ffn_gate_shexp.weight"), hp.n_ff_shexp, e)?;
            let sh_up = load_mat(&vk, set, &t("ffn_up_shexp.weight"), hp.n_ff_shexp, e)?;
            let sh_down = load_mat(&vk, set, &t("ffn_down_shexp.weight"), e, hp.n_ff_shexp)?;
            let sh_gate_inp = load_mat(&vk, set, &t("ffn_gate_inp_shexp.weight"), 1, e)?;
            let wts = alloc_zero(&vk, hp.n_expert_used)?;
            let ple = match &hp.ple {
                Some(ph) if ph.layer == il => {
                    let key = load_mat(&vk, set, &t("ple_key.weight"), he, e)?;
                    let value = load_mat(&vk, set, &t("ple_value.weight"), e, e)?;
                    let norm_key = load_vec(&vk, set, &t("ple_norm_key.weight"))?;
                    let norm_query = load_vec(&vk, set, &t("ple_norm_query.weight"))?;
                    let norm_conv = load_vec(&vk, set, &t("ple_norm_conv.weight"))?;
                    let conv_w = load_vec(&vk, set, &t("ple_conv1d.weight"))?;
                    let hist_len = ph.history_len(hc, e);
                    let hist = alloc_zero(&vk, hist_len)?;
                    Some(PleW {
                        key,
                        value,
                        norm_key,
                        norm_query,
                        norm_conv,
                        conv_w,
                        hist,
                        kern: ph.conv_kernel,
                        dil: ph.ngram,
                    })
                }
                _ => None,
            };
            layers.push(LayerW {
                hc_attn,
                hc_ffn,
                mixer,
                moe: MoeW {
                    router,
                    expert,
                    sh_gate,
                    sh_up,
                    sh_down,
                    sh_gate_inp,
                    wts,
                },
                ple,
            });
        }
        let head = load_hc(&vk, set, "output_hc", he, rank, hc, false)?;
        let output = load_mat(&vk, set, "output.weight", hp.n_vocab, e)?;
        let ffmax = hp.n_ff_exp.max(hp.n_ff_shexp);
        let max_cols = [
            e,
            he,
            rank,
            hd * nh,
            hd * nkv,
            value_dim,
            conv_dim,
            hp.n_ff_exp,
            hp.n_ff_shexp,
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        let act_q = vk.buffer(max_cols as u64)?;
        vk.fill_zero(&act_q)?;
        let act_d = alloc_zero(&vk, (max_cols / 32).max(1))?;
        let kvt_words: Vec<u32> = strata_gguf::vecdot::kvalues_iq4nl()
            .iter()
            .map(|&b| u32::from(b as u8))
            .collect();
        let kvt = vk.buffer(64)?;
        vk.upload(
            &kvt,
            &kvt_words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let sc = Scratch {
            res: alloc_zero(&vk, he)?,
            xn: alloc_zero(&vk, he)?,
            rounded: alloc_zero(&vk, he.max(rank).max(e))?,
            lo: alloc_zero(&vk, rank)?,
            hcgate: alloc_zero(&vk, he)?,
            cur: alloc_zero(&vk, e)?,
            inject_a: alloc_zero(&vk, hc)?,
            inject_f: alloc_zero(&vk, hc)?,
            mixed: alloc_zero(&vk, e)?,
            ffn: alloc_zero(&vk, e)?,
            qfull: alloc_zero(&vk, 2 * hd * nh)?,
            qraw: alloc_zero(&vk, hd * nh)?,
            gate_attn: alloc_zero(&vk, hd * nh)?,
            kraw: alloc_zero(&vk, hd * nkv)?,
            vraw: alloc_zero(&vk, hd * nkv)?,
            qn: alloc_zero(&vk, hd * nh)?,
            kn: alloc_zero(&vk, hd * nkv)?,
            qrot: alloc_zero(&vk, hd * nh)?,
            attn: alloc_zero(&vk, hd * nh)?,
            cs: alloc_zero(&vk, n_rot.max(1))?,
            scores: alloc_zero(&vk, nh * max_ctx)?,
            rank_dummy: alloc_zero(&vk, 1)?,
            qkv: alloc_zero(&vk, conv_dim)?,
            z: alloc_zero(&vk, value_dim)?,
            beta: alloc_zero(&vk, nv)?,
            alpha: alloc_zero(&vk, nv)?,
            gb: alloc_zero(&vk, 2 * nv)?,
            conv_out: alloc_zero(&vk, conv_dim)?,
            delta_out: alloc_zero(&vk, value_dim)?,
            normed: alloc_zero(&vk, value_dim)?,
            router_logits: alloc_zero(&vk, hp.n_expert)?,
            logits: alloc_zero(&vk, hp.n_vocab)?,
            ff_gate: alloc_zero(&vk, ffmax)?,
            ff_up: alloc_zero(&vk, ffmax)?,
            ff_act: alloc_zero(&vk, ffmax)?,
            down_out: alloc_zero(&vk, hp.n_expert_used * e)?,
            shared_out: alloc_zero(&vk, e)?,
            shared_z: alloc_zero(&vk, 1)?,
            zero: alloc_zero(&vk, 1)?,
            ple_emb: alloc_zero(&vk, e)?,
            ple_key: alloc_zero(&vk, he)?,
            ple_value: alloc_zero(&vk, e)?,
            ple_key_n: alloc_zero(&vk, he)?,
            ple_query_n: alloc_zero(&vk, he)?,
            ple_gated: alloc_zero(&vk, he)?,
            ple_gates: alloc_zero(&vk, hc)?,
            ple_gated_n: alloc_zero(&vk, he)?,
            ple_conv_out: alloc_zero(&vk, he)?,
            qsa_kraw: alloc_zero(&vk, hp.index.map_or(1, |(_, d, _)| d))?,
            qsa_qraw: alloc_zero(&vk, hp.index.map_or(1, |(h, d, _)| h * d))?,
            qsa_qn0: alloc_zero(&vk, hp.index.map_or(1, |(h, d, _)| h * d))?,
            qsa_qn: alloc_zero(&vk, hp.index.map_or(1, |(h, d, _)| h * d))?,
            qsa_cs: alloc_zero(&vk, n_rot.max(1))?,
            act_q,
            act_d,
            kvt,
        };
        Ok(Self {
            cpu,
            set,
            max_ctx,
            pipes,
            w: Weights {
                output,
                head,
                layers,
            },
            sc,
            pos: 0,
            prev: Vec::new(),
            cache: RefCell::new(ExpertCache {
                entries: HashMap::new(),
                bytes: 0,
                budget: 4096 << 20,
                tick: 0,
            }),
            vk,
        })
    }

    /// Current position in the sequence.
    #[must_use]
    pub fn position(&self) -> u32 {
        self.pos
    }

    /// Resets the sequence state (position, KV caches, conv histories and recurrent states).
    pub fn reset(&mut self) -> Result<(), VkError> {
        self.pos = 0;
        self.prev.clear();
        self.vk.fill_zero(&self.sc.res)?;
        for l in &self.w.layers {
            match &l.mixer {
                MixerW::Delta { hist, state, .. } => {
                    self.vk.fill_zero(hist)?;
                    self.vk.fill_zero(state)?;
                }
                MixerW::Attn { kc, vc, qsa, .. } => {
                    self.vk.fill_zero(kc)?;
                    self.vk.fill_zero(vc)?;
                    if let Some(q) = qsa {
                        self.vk.fill_zero(&q.raw)?;
                        self.vk.fill_zero(&q.pooled)?;
                        self.vk.fill_zero(&q.rank)?;
                    }
                }
            }
            if let Some(p) = &l.ple {
                self.vk.fill_zero(&p.hist)?;
            }
        }
        Ok(())
    }

    /// Feeds one token and returns its logits (`n_vocab` values).
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, VkError> {
        let hp = self.cpu.hp.clone();
        let (e, hc, he, rank, eps) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank, hp.eps);
        if token as usize >= hp.n_vocab {
            return Err(VkError::new(format!("token {token} out of vocabulary")));
        }
        if self.pos as usize >= self.max_ctx {
            return Err(VkError::new(format!("context {} exceeded", self.max_ctx)));
        }
        let pos = self.pos;
        let row = embedding_row(self.set, "token_embd.weight", token as usize, e)?;
        let mut res = Vec::with_capacity(he);
        for _ in 0..hc {
            res.extend_from_slice(&row);
        }
        self.vk.upload(&self.sc.res, &f32s(&res))?;
        let ple_emb = if hp.ple.is_some() {
            let dummy = SeqState4 {
                pos,
                layers: Vec::new(),
                ple_hist: Vec::new(),
                prev: self.prev.clone(),
            };
            self.cpu.ple_embedding_for(&dummy, token)
        } else {
            None
        };
        for il in 0..hp.n_layer {
            let l = &self.w.layers[il];
            if il == 0
                && let (Some(ph), Some(p), Some(emb)) = (&hp.ple, &l.ple, &ple_emb)
                && ph.layer == 0
            {
                self.ple_apply(p, emb, e, hc, he, eps)?;
            }
            self.layer(il, &hp, pos, ple_emb.as_deref())?;
        }
        let inv = 1.0f32 / hc as f32;
        self.hc_norm_read(
            &self.w.head.norm,
            &self.w.head.down,
            &self.w.head.up,
            None,
            e,
            hc,
            he,
            rank,
            eps,
            inv,
        )?;
        self.mv(&self.w.output, &self.sc.cur, Bind::all(&self.sc.logits))?;
        let raw = self.vk.download(&self.sc.logits, (hp.n_vocab * 4) as u64)?;
        let logits: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        self.pos += 1;
        if let Some(ph) = &hp.ple {
            self.prev.push(i64::from(token));
            let keep = ph.ngram.saturating_sub(1);
            if self.prev.len() > keep {
                let drop = self.prev.len() - keep;
                self.prev.drain(..drop);
            }
        }
        Ok(logits)
    }

    fn layer(&self, il: usize, hp: &Hp4, pos: u32, ple_emb: Option<&[f32]>) -> Result<(), VkError> {
        let (e, hc, he, rank, eps) = (hp.n_embd, hp.hc, hp.n_embd * hp.hc, hp.hc_rank, hp.eps);
        let (nh, nkv, hd, n_rot) = (hp.n_head, hp.n_head_kv, hp.head_dim, hp.n_rot);
        let inv = 1.0f32 / hc as f32;
        let l = &self.w.layers[il];
        if il > 0
            && let (Some(p), Some(emb)) = (&l.ple, ple_emb)
        {
            self.ple_apply(p, emb, e, hc, he, eps)?;
        }
        self.hc_norm_read(
            &l.hc_attn.norm,
            &l.hc_attn.down,
            &l.hc_attn.up,
            l.hc_attn.inject.as_ref().map(|m| (m, &self.sc.inject_a)),
            e,
            hc,
            he,
            rank,
            eps,
            inv,
        )?;
        match &l.mixer {
            MixerW::Delta {
                qkv,
                gate,
                beta,
                alpha,
                conv_w,
                dt_bias,
                a_gain,
                norm,
                out,
                hist,
                state,
            } => {
                self.mv(qkv, &self.sc.cur, Bind::all(&self.sc.qkv))?;
                self.mv(gate, &self.sc.cur, Bind::all(&self.sc.z))?;
                self.mv(beta, &self.sc.cur, Bind::all(&self.sc.beta))?;
                self.mv(alpha, &self.sc.cur, Bind::all(&self.sc.alpha))?;
                let nv = hp.linear.n_v_heads;
                let conv_dim = hp.linear.conv_dim();
                let kernel = hp.linear.conv_kernel;
                let mut push = Vec::new();
                push.extend_from_slice(&(nv as u32).to_le_bytes());
                push.extend_from_slice(&1u32.to_le_bytes());
                run(
                    &self.vk,
                    &self.pipes.delta_gates,
                    &[
                        Bind::all(&self.sc.beta),
                        Bind::all(&self.sc.alpha),
                        Bind::all(dt_bias),
                        Bind::all(a_gain),
                        Bind::all(&self.sc.gb),
                    ],
                    &push,
                    [(nv as u32).div_ceil(64), 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [conv_dim as u32, kernel as u32, 1u32, 0u32] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    &self.pipes.delta_conv,
                    &[
                        Bind::all(hist),
                        Bind::all(&self.sc.qkv),
                        Bind::all(conv_w),
                        Bind::all(&self.sc.conv_out),
                        Bind::all(&self.sc.zero),
                    ],
                    &push,
                    [(conv_dim as u32).div_ceil(64), 1, 1],
                )?;
                let mut push = Vec::new();
                push.extend_from_slice(&(hp.linear.n_k_heads as u32).to_le_bytes());
                push.extend_from_slice(&(nv as u32).to_le_bytes());
                push.extend_from_slice(&1u32.to_le_bytes());
                push.extend_from_slice(&eps.to_bits().to_le_bytes());
                push.extend_from_slice(&0u32.to_le_bytes());
                run(
                    &self.vk,
                    &self.pipes.gdn,
                    &[
                        Bind::all(state),
                        Bind::all(&self.sc.conv_out),
                        Bind::all(&self.sc.gb),
                        Bind::all(&self.sc.delta_out),
                        Bind::all(&self.sc.zero),
                    ],
                    &push,
                    [nv as u32, 1, 1],
                )?;
                let mut push = Vec::new();
                push.extend_from_slice(&0u32.to_le_bytes());
                push.extend_from_slice(&eps.to_bits().to_le_bytes());
                run(
                    &self.vk,
                    &self.pipes.delta_head_gate,
                    &[
                        Bind::all(&self.sc.delta_out),
                        Bind::all(&self.sc.z),
                        Bind::all(norm),
                        Bind::all(&self.sc.normed),
                    ],
                    &push,
                    [nv as u32, 1, 1],
                )?;
                self.mv(out, &self.sc.normed, Bind::all(&self.sc.mixed))?;
            }
            MixerW::Attn {
                q,
                k,
                v,
                o,
                q_norm,
                k_norm,
                kc,
                vc,
                qsa,
            } => {
                let qsa_mask = match qsa {
                    Some(qw) => self.qsa_step(qw, &self.sc.cur, pos, hp)?,
                    None => None,
                };
                self.mv(q, &self.sc.cur, Bind::all(&self.sc.qfull))?;
                self.mv(k, &self.sc.cur, Bind::all(&self.sc.kraw))?;
                self.mv(v, &self.sc.cur, Bind::all(&self.sc.vraw))?;
                let mut push = Vec::new();
                for w in [nh as u32, hd as u32, 1u32] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                let qhd = (nh * hd) as u32;
                run(
                    &self.vk,
                    &self.pipes.attn_split,
                    &[
                        Bind::all(&self.sc.qfull),
                        Bind::all(&self.sc.qraw),
                        Bind::all(&self.sc.gate_attn),
                    ],
                    &push,
                    [qhd.div_ceil(64).max(1), 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [hd as u32, nh as u32, eps.to_bits()] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    &self.pipes.rmsnorm,
                    &[
                        Bind::all(&self.sc.qraw),
                        Bind::all(q_norm),
                        Bind::all(&self.sc.qn),
                    ],
                    &push,
                    [nh as u32, 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [hd as u32, nkv as u32, eps.to_bits()] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    &self.pipes.rmsnorm,
                    &[
                        Bind::all(&self.sc.kraw),
                        Bind::all(k_norm),
                        Bind::all(&self.sc.kn),
                    ],
                    &push,
                    [nkv as u32, 1, 1],
                )?;
                let secs = self.cpu.rope_sections();
                let cs = rope_pairs(n_rot, pos, hp.rope_base, secs.as_ref());
                self.vk.upload(&self.sc.cs, &f32s(&cs))?;
                let kvdim = nkv * hd;
                let mut push = Vec::new();
                for w in [nh as u32, hd as u32, n_rot as u32, 0u32, 0u32, 1u32] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    &self.pipes.rope,
                    &[
                        Bind::all(&self.sc.qn),
                        Bind::all(&self.sc.cs),
                        Bind::all(&self.sc.qrot),
                    ],
                    &push,
                    [qhd.div_ceil(64).max(1), 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [nkv as u32, hd as u32, n_rot as u32, kvdim as u32, pos, 1u32] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    &self.pipes.rope,
                    &[
                        Bind::all(&self.sc.kn),
                        Bind::all(&self.sc.cs),
                        Bind::all(kc),
                    ],
                    &push,
                    [(kvdim as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let mut push = Vec::new();
                for w in [kvdim as u32, kvdim as u32, pos] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                run(
                    &self.vk,
                    &self.pipes.copy_rows,
                    &[Bind::all(&self.sc.vraw), Bind::all(vc)],
                    &push,
                    [(kvdim as u32).div_ceil(256).max(1), 1, 1],
                )?;
                let scale = 1.0f32 / (hd as f32).sqrt();
                let mut push = Vec::new();
                push.extend_from_slice(&(nh as u32).to_le_bytes());
                push.extend_from_slice(&(nkv as u32).to_le_bytes());
                push.extend_from_slice(&(hd as u32).to_le_bytes());
                push.extend_from_slice(&(self.max_ctx as u32).to_le_bytes());
                push.extend_from_slice(&scale.to_le_bytes());
                let (ratio, whole, rest, tail_start, n_rank) = match (qsa_mask, qsa) {
                    (Some((w, r, ts, nb)), Some(qw)) => (qw.ratio as u32, w, r, ts, nb),
                    _ => (0, 0, 0, 0, 0),
                };
                for w in [ratio, whole, rest, tail_start, pos, pos + 1, n_rank] {
                    push.extend_from_slice(&w.to_le_bytes());
                }
                let rank_buf = match qsa {
                    Some(qw) => &qw.rank,
                    None => &self.sc.rank_dummy,
                };
                run(
                    &self.vk,
                    &self.pipes.attention,
                    &[
                        Bind::all(&self.sc.qrot),
                        Bind::all(kc),
                        Bind::all(vc),
                        Bind::all(&self.sc.scores),
                        Bind::all(&self.sc.attn),
                        Bind::all(rank_buf),
                    ],
                    &push,
                    [nh as u32, 1, 1],
                )?;
                let push = qhd.to_le_bytes().to_vec();
                run(
                    &self.vk,
                    &self.pipes.sgate,
                    &[Bind::all(&self.sc.attn), Bind::all(&self.sc.gate_attn)],
                    &push,
                    [qhd.div_ceil(64).max(1), 1, 1],
                )?;
                self.mv(o, &self.sc.attn, Bind::all(&self.sc.mixed))?;
            }
        }
        self.hc_combine(&self.sc.mixed, &self.sc.inject_a, e, hc, he, inv)?;
        self.hc_norm_read(
            &l.hc_ffn.norm,
            &l.hc_ffn.down,
            &l.hc_ffn.up,
            l.hc_ffn.inject.as_ref().map(|m| (m, &self.sc.inject_f)),
            e,
            hc,
            he,
            rank,
            eps,
            inv,
        )?;
        self.moe(il, hp)?;
        self.hc_combine(&self.sc.ffn, &self.sc.inject_f, e, hc, he, inv)?;
        Ok(())
    }

    fn mv(&self, m: &Mat, x: &Buffer, y: Bind<'_>) -> Result<(), VkError> {
        match &m.data {
            MatData::F32(w) => {
                let input = if let Some(mode) = m.round {
                    let mut push = Vec::new();
                    push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                    push.extend_from_slice(&mode.to_le_bytes());
                    push.extend_from_slice(&0u32.to_le_bytes());
                    push.extend_from_slice(&0u32.to_le_bytes());
                    run(
                        &self.vk,
                        &self.pipes.round_act,
                        &[Bind::all(x), Bind::all(&self.sc.rounded)],
                        &push,
                        [(m.cols as u32).div_ceil(64).max(1), 1, 1],
                    )?;
                    &self.sc.rounded
                } else {
                    x
                };
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                push.extend_from_slice(&1u32.to_le_bytes());
                run(
                    &self.vk,
                    &self.pipes.matvec,
                    &[Bind::all(w), Bind::all(input), y],
                    &push,
                    [m.rows as u32, 1, 1],
                )
            }
            MatData::Q8_0(w) => {
                let raw = self.vk.download(x, (m.cols * 4) as u64)?;
                let xv: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                let nb = m.cols / 32;
                let mut scales = vec![0f32; nb];
                let mut qs = vec![0u8; m.cols];
                strata_gguf::vecdot::quantize_q8_0(&xv, &mut scales, &mut qs);
                self.vk.upload(&self.sc.act_q, &qs)?;
                let sb: Vec<u8> = scales.iter().flat_map(|d| d.to_le_bytes()).collect();
                self.vk.upload(&self.sc.act_d, &sb)?;
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(nb as u32).to_le_bytes());
                run(
                    &self.vk,
                    &self.pipes.matvec_q8_0,
                    &[
                        Bind::all(w),
                        Bind::all(&self.sc.act_q),
                        Bind::all(&self.sc.act_d),
                        y,
                    ],
                    &push,
                    [(m.rows as u32).div_ceil(64).max(1), 1, 1],
                )
            }
            MatData::Quant(w, kind) => {
                let raw = self.vk.download(x, (m.cols * 4) as u64)?;
                let xv: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                if *kind == 4 {
                    // IQ4_NL reads a Q8_0 activation (32-value blocks)
                    let blocks = strata_engine::quant::quantize_q8_0(&xv);
                    let mut qa = vec![0u8; m.cols];
                    let mut scales = Vec::with_capacity(blocks.len());
                    for (bi, b) in blocks.iter().enumerate() {
                        for j in 0..32 {
                            qa[bi * 32 + j] = b.qs[j] as u8;
                        }
                        scales.push(strata_gguf::f16_to_f32(b.d));
                    }
                    self.vk.upload(&self.sc.act_q, &qa)?;
                    let sb: Vec<u8> = scales.iter().flat_map(|d| d.to_le_bytes()).collect();
                    self.vk.upload(&self.sc.act_d, &sb)?;
                } else {
                    // Q4_K/Q5_K/Q6_K/IQ4_XS read a Q8_K activation (256-value blocks)
                    let blocks = strata_engine::quant::quantize_q8_k(&xv);
                    let mut qa = Vec::with_capacity(blocks.len() * 256);
                    let mut scales = Vec::with_capacity(blocks.len());
                    for b in &blocks {
                        let bytes: Vec<u8> = b.qs.iter().map(|&q| q as u8).collect();
                        qa.extend_from_slice(&bytes);
                        scales.push(b.d);
                    }
                    self.vk.upload(&self.sc.act_q, &qa)?;
                    let sb: Vec<u8> = scales.iter().flat_map(|d| d.to_le_bytes()).collect();
                    self.vk.upload(&self.sc.act_d, &sb)?;
                }
                let mut push = Vec::new();
                push.extend_from_slice(&(m.rows as u32).to_le_bytes());
                push.extend_from_slice(&(m.cols as u32).to_le_bytes());
                push.extend_from_slice(&kind.to_le_bytes());
                push.extend_from_slice(&0u32.to_le_bytes());
                run(
                    &self.vk,
                    &self.pipes.kquant,
                    &[
                        Bind::all(w),
                        Bind::all(&self.sc.act_q),
                        Bind::all(&self.sc.act_d),
                        y,
                        Bind::all(&self.sc.kvt),
                    ],
                    &push,
                    [(m.rows as u32).div_ceil(8).max(1), 1, 1],
                )
            }
        }
    }

    /// One token's QSA indexer work: append the raw key, pool a completed block, and past the budget score, rank and
    /// return `(whole, rest, tail_start, n_blocks)` for the attention mask.
    fn qsa_step(
        &self,
        q: &QsaW,
        cur: &Buffer,
        pos: u32,
        hp: &Hp4,
    ) -> Result<Option<(u32, u32, u32, u32)>, VkError> {
        let cells = pos + 1;
        self.mv(&q.k_proj, cur, Bind::all(&self.sc.qsa_kraw))?;
        let mut push = Vec::new();
        for w in [q.dim as u32, q.dim as u32, pos] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            &self.pipes.copy_rows,
            &[Bind::all(&self.sc.qsa_kraw), Bind::all(&q.raw)],
            &push,
            [(q.dim as u32).div_ceil(256).max(1), 1, 1],
        )?;
        if cells.is_multiple_of(q.ratio as u32) {
            let block = (cells / q.ratio as u32) - 1;
            let first = block * q.ratio as u32;
            let cs = rope_pairs(hp.n_rot, first, hp.rope_base, None);
            self.vk.upload(&self.sc.qsa_cs, &f32s(&cs))?;
            let mut push = Vec::new();
            for w in [
                q.dim as u32,
                q.ratio as u32,
                block,
                hp.n_rot as u32,
                hp.eps.to_bits(),
                0,
                0,
                0,
            ] {
                push.extend_from_slice(&w.to_le_bytes());
            }
            run(
                &self.vk,
                &self.pipes.qsa_key,
                &[
                    Bind::all(&q.raw),
                    Bind::all(&q.k_norm),
                    Bind::all(&self.sc.qsa_cs),
                    Bind::all(&q.pooled),
                ],
                &push,
                [1, 1, 1],
            )?;
        }
        let width = q.top_k + q.ratio - 1;
        if (cells as usize) <= width {
            return Ok(None);
        }
        let tail_start = cells / q.ratio as u32 * q.ratio as u32;
        let n_blocks = tail_start / q.ratio as u32;
        if n_blocks == 0 || n_blocks as usize > q.max_blocks {
            return Ok(None);
        }
        self.mv(&q.q_proj, cur, Bind::all(&self.sc.qsa_qraw))?;
        let mut push = Vec::new();
        for w in [q.dim as u32, q.n_head as u32, hp.eps.to_bits()] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        let qhd = (q.n_head * q.dim) as u32;
        run(
            &self.vk,
            &self.pipes.rmsnorm,
            &[
                Bind::all(&self.sc.qsa_qraw),
                Bind::all(&q.q_norm),
                Bind::all(&self.sc.qsa_qn0),
            ],
            &push,
            [q.n_head as u32, 1, 1],
        )?;
        let secs = self.cpu.rope_sections();
        let cs = rope_pairs(hp.n_rot, pos, hp.rope_base, secs.as_ref());
        self.vk.upload(&self.sc.qsa_cs, &f32s(&cs))?;
        let mut push = Vec::new();
        for w in [
            q.n_head as u32,
            q.dim as u32,
            hp.n_rot as u32,
            0u32,
            0u32,
            1u32,
        ] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            &self.pipes.rope,
            &[
                Bind::all(&self.sc.qsa_qn0),
                Bind::all(&self.sc.qsa_cs),
                Bind::all(&self.sc.qsa_qn),
            ],
            &push,
            [qhd.div_ceil(64).max(1), 1, 1],
        )?;
        let groups = [n_blocks.div_ceil(64).max(1), 1, 1];
        let mut push = Vec::new();
        for w in [n_blocks, q.n_head as u32, q.dim as u32, 0u32] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            &self.pipes.qsa_score,
            &[
                Bind::all(&self.sc.qsa_qn),
                Bind::all(&q.pooled),
                Bind::all(&q.scores),
            ],
            &push,
            groups,
        )?;
        let mut push = Vec::new();
        for w in [n_blocks, 0, 0, 0] {
            push.extend_from_slice(&w.to_le_bytes());
        }
        run(
            &self.vk,
            &self.pipes.qsa_rank,
            &[Bind::all(&q.scores), Bind::all(&q.rank)],
            &push,
            groups,
        )?;
        let budget = width - (cells as usize - tail_start as usize);
        Ok(Some((
            (budget / q.ratio) as u32,
            (budget % q.ratio) as u32,
            tail_start,
            n_blocks,
        )))
    }

    fn ple_apply(
        &self,
        p: &PleW,
        emb: &[f32],
        e: usize,
        hc: usize,
        he: usize,
        eps: f32,
    ) -> Result<(), VkError> {
        self.vk.upload(&self.sc.ple_emb, &f32s(emb))?;
        self.mv(&p.key, &self.sc.ple_emb, Bind::all(&self.sc.ple_key))?;
        self.mv(&p.value, &self.sc.ple_emb, Bind::all(&self.sc.ple_value))?;
        // per-stream norms of the key and of the stream (query)
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&eps.to_le_bytes());
        push.extend_from_slice(&0f32.to_bits().to_le_bytes());
        run(
            &self.vk,
            &self.pipes.hc_norm,
            &[
                Bind::all(&self.sc.ple_key),
                Bind::all(&p.norm_key),
                Bind::all(&self.sc.ple_key_n),
            ],
            &push,
            [hc as u32, 1, 1],
        )?;
        run(
            &self.vk,
            &self.pipes.hc_norm,
            &[
                Bind::all(&self.sc.res),
                Bind::all(&p.norm_query),
                Bind::all(&self.sc.ple_query_n),
            ],
            &push,
            [hc as u32, 1, 1],
        )?;
        let mut push = Vec::new();
        push.extend_from_slice(&(hc as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&(1.0f32 / (e as f32).sqrt()).to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        run(
            &self.vk,
            &self.pipes.ple_gate,
            &[
                Bind::all(&self.sc.ple_key_n),
                Bind::all(&self.sc.ple_query_n),
                Bind::all(&self.sc.ple_value),
                Bind::all(&self.sc.ple_gated),
                Bind::all(&self.sc.ple_gates),
            ],
            &push,
            [hc as u32, 1, 1],
        )?;
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&eps.to_le_bytes());
        push.extend_from_slice(&0f32.to_bits().to_le_bytes());
        run(
            &self.vk,
            &self.pipes.hc_norm,
            &[
                Bind::all(&self.sc.ple_gated),
                Bind::all(&p.norm_conv),
                Bind::all(&self.sc.ple_gated_n),
            ],
            &push,
            [hc as u32, 1, 1],
        )?;
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(p.kern as u32).to_le_bytes());
        push.extend_from_slice(&(p.dil as u32).to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        run(
            &self.vk,
            &self.pipes.ple_conv,
            &[
                Bind::all(&p.hist),
                Bind::all(&self.sc.ple_gated_n),
                Bind::all(&p.conv_w),
                Bind::all(&self.sc.ple_gated),
                Bind::all(&self.sc.res),
                Bind::all(&self.sc.ple_conv_out),
            ],
            &push,
            [(he as u32).div_ceil(64), 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_norm_read(
        &self,
        norm: &Buffer,
        down: &Mat,
        up: &Mat,
        inject: Option<(&Mat, &Buffer)>,
        e: usize,
        hc: usize,
        he: usize,
        rank: usize,
        eps: f32,
        inv: f32,
    ) -> Result<(), VkError> {
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&eps.to_le_bytes());
        push.extend_from_slice(&inv.to_le_bytes());
        run(
            &self.vk,
            &self.pipes.hc_norm,
            &[
                Bind::all(&self.sc.res),
                Bind::all(norm),
                Bind::all(&self.sc.xn),
            ],
            &push,
            [hc as u32, 1, 1],
        )?;
        self.mv(down, &self.sc.xn, Bind::all(&self.sc.lo))?;
        let mut push = Vec::new();
        push.extend_from_slice(&(rank as u32).to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        push.extend_from_slice(&0f32.to_bits().to_le_bytes());
        push.extend_from_slice(&inv.to_le_bytes());
        run(
            &self.vk,
            &self.pipes.hc_silu,
            &[Bind::all(&self.sc.lo)],
            &push,
            [(rank as u32).div_ceil(64).max(1), 1, 1],
        )?;
        self.mv(up, &self.sc.lo, Bind::all(&self.sc.hcgate))?;
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&0f32.to_bits().to_le_bytes());
        push.extend_from_slice(&inv.to_le_bytes());
        run(
            &self.vk,
            &self.pipes.hc_gate,
            &[
                Bind::all(&self.sc.xn),
                Bind::all(&self.sc.hcgate),
                Bind::all(&self.sc.cur),
            ],
            &push,
            [(e as u32).div_ceil(64).max(1), 1, 1],
        )?;
        if let Some((inj, dst)) = inject {
            self.mv(inj, &self.sc.xn, Bind::all(dst))?;
        }
        Ok(())
    }

    fn hc_combine(
        &self,
        block: &Buffer,
        inject: &Buffer,
        e: usize,
        hc: usize,
        he: usize,
        inv: f32,
    ) -> Result<(), VkError> {
        let mut push = Vec::new();
        push.extend_from_slice(&(he as u32).to_le_bytes());
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&inv.to_le_bytes());
        push.extend_from_slice(&1u32.to_le_bytes());
        run(
            &self.vk,
            &self.pipes.hc_combine,
            &[Bind::all(&self.sc.res), Bind::all(block), Bind::all(inject)],
            &push,
            [(he as u32).div_ceil(64), 1, 1],
        )?;
        let _ = hc;
        Ok(())
    }

    fn moe(&self, il: usize, hp: &Hp4) -> Result<(), VkError> {
        let e = hp.n_embd;
        let l = &self.w.layers[il];
        let m = &l.moe;
        self.mv(&m.router, &self.sc.cur, Bind::all(&self.sc.router_logits))?;
        let raw = self
            .vk
            .download(&self.sc.router_logits, (hp.n_expert * 4) as u64)?;
        let logits: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let (ids, wts) = route_host(&logits, hp.n_expert_used, true);
        self.vk.upload(&m.wts, &f32s(&wts))?;
        for (slot, &id) in ids.iter().enumerate() {
            let tick = {
                let mut c = self.cache.borrow_mut();
                c.tick += 1;
                c.tick
            };
            {
                let mut c = self.cache.borrow_mut();
                c.ensure(&self.vk, self.set, &m.expert, il, id, tick)?;
            }
            {
                let c = self.cache.borrow();
                let entry = c.entries.get(&(il, id)).ok_or_else(|| {
                    VkError::new(format!("expert {id} of layer {il} missing from cache"))
                })?;
                self.mv(&entry.gate, &self.sc.cur, Bind::all(&self.sc.ff_gate))?;
                self.mv(&entry.up, &self.sc.cur, Bind::all(&self.sc.ff_up))?;
                let push = (hp.n_ff_exp as u32).to_le_bytes().to_vec();
                run(
                    &self.vk,
                    &self.pipes.silu_mul,
                    &[
                        Bind::all(&self.sc.ff_gate),
                        Bind::all(&self.sc.ff_up),
                        Bind::all(&self.sc.ff_act),
                    ],
                    &push,
                    [(hp.n_ff_exp as u32).div_ceil(64).max(1), 1, 1],
                )?;
                let off = (slot * e * 4) as u64;
                self.mv(
                    &entry.down,
                    &self.sc.ff_act,
                    Bind::range(&self.sc.down_out, off, (e * 4) as u64),
                )?;
            }
        }
        // shared expert
        self.mv(&m.sh_gate, &self.sc.cur, Bind::all(&self.sc.ff_gate))?;
        self.mv(&m.sh_up, &self.sc.cur, Bind::all(&self.sc.ff_up))?;
        let push = (hp.n_ff_shexp as u32).to_le_bytes().to_vec();
        run(
            &self.vk,
            &self.pipes.silu_mul,
            &[
                Bind::all(&self.sc.ff_gate),
                Bind::all(&self.sc.ff_up),
                Bind::all(&self.sc.ff_act),
            ],
            &push,
            [(hp.n_ff_shexp as u32).div_ceil(64).max(1), 1, 1],
        )?;
        self.mv(&m.sh_down, &self.sc.ff_act, Bind::all(&self.sc.shared_out))?;
        self.mv(&m.sh_gate_inp, &self.sc.cur, Bind::all(&self.sc.shared_z))?;
        // combine routed + shared * sigmoid(z)
        let mut push = Vec::new();
        push.extend_from_slice(&(e as u32).to_le_bytes());
        push.extend_from_slice(&(hp.n_expert_used as u32).to_le_bytes());
        push.extend_from_slice(&1u32.to_le_bytes());
        push.extend_from_slice(&0u32.to_le_bytes());
        run(
            &self.vk,
            &self.pipes.moe_combine,
            &[
                Bind::all(&self.sc.zero),
                Bind::all(&self.sc.down_out),
                Bind::all(&m.wts),
                Bind::all(&self.sc.shared_out),
                Bind::all(&self.sc.shared_z),
                Bind::all(&self.sc.ffn),
            ],
            &push,
            [(e as u32).div_ceil(64), 1, 1],
        )?;
        Ok(())
    }
}
