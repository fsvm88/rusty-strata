//! Kernels new to `gpt-oss` (queue item 9): causal GQA attention with a per-head sink logit and an optional sliding
//! window over an f32 KV cache, and the clipped `swiglu_oai` activation. Both are rust-gpu kernels; the attention
//! follows the layout of the GLSL `attention_prompt` (one workgroup per query head and token, 256 threads).
#![allow(clippy::missing_docs, reason = "kernel crate, documented in the module header")]

use spirv_std::glam::UVec3;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

/// `attention_sink_window` parameters (7 words).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct AttnPc {
    /// Query heads.
    pub n_head: u32,
    /// KV heads.
    pub n_kv: u32,
    /// Head width (`<= 256`).
    pub hd: u32,
    /// Position of the first token of the chunk.
    pub pos0: u32,
    /// Attention score scale bits.
    pub scale: u32,
    /// Tokens in the chunk.
    pub t: u32,
    /// Sliding window in cells (0: full history).
    pub window: u32,
}

fn barrier_wg() {
    spirv_std::arch::workgroup_memory_barrier_with_group_sync();
}

/// Causal GQA attention over `T` tokens and the f32 KV cache, with the sink logit included in the softmax
/// denominator (a zero-value entry) and an optional sliding window (`window > 0`: only cells with
/// `pos - cell < window` are visible). `q`/`out` are `[T][n_head][hd]`, `kc`/`vc` `[cell][n_kv][hd]`.
#[spirv(compute(threads(256)))]
pub fn attention_sink_window(
    #[spirv(workgroup_id)] wg: UVec3,
    #[spirv(local_invocation_id)] lid: UVec3,
    #[spirv(push_constant)] pc: &AttnPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] q: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] kc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] vc: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 3)] out: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 4)] sinks: &[f32],
    #[spirv(workgroup)] qs: &mut [f32; 256],
    #[spirv(workgroup)] pr: &mut [f32; 256],
    #[spirv(workgroup)] red: &mut [f32; 256],
) {
    let h = wg.x;
    let tok = wg.y;
    let i = lid.x;
    let kvh = h / (pc.n_head / pc.n_kv);
    let ncell = pc.pos0 + tok + 1;
    let lo = if pc.window > 0 && ncell > pc.window {
        ncell - pc.window
    } else {
        0
    };
    let qb = (tok * pc.n_head + h) * pc.hd;
    let kvs = pc.n_kv * pc.hd;
    qs[i as usize] = if i < pc.hd {
        q[(qb + i) as usize]
    } else {
        0.0
    };
    barrier_wg();
    let sink = sinks[h as usize];
    let mut m = sink;
    let mut sum = 1.0f32;
    let mut acc = 0.0f32;
    let mut c0 = lo;
    while c0 < ncell {
        let cell = c0 + i;
        let mut sc = -3.0e38f32;
        if cell < ncell {
            let row = (cell * kvs + kvh * pc.hd) as usize;
            let mut a = 0.0f32;
            let mut d = 0u32;
            while d < pc.hd {
                a += qs[d as usize] * kc[row + d as usize];
                d += 1;
            }
            sc = a * f32::from_bits(pc.scale);
        }
        red[i as usize] = sc;
        barrier_wg();
        let mut k = 128u32;
        while k > 0 {
            if i < k {
                let a = red[i as usize];
                let b = red[(i + k) as usize];
                red[i as usize] = if b > a { b } else { a };
            }
            barrier_wg();
            k >>= 1;
        }
        let mx = if red[0] > m { red[0] } else { m };
        barrier_wg();
        let e = if cell < ncell {
            (sc - mx).exp()
        } else {
            0.0
        };
        pr[i as usize] = e;
        red[i as usize] = e;
        barrier_wg();
        let mut k = 128u32;
        while k > 0 {
            if i < k {
                red[i as usize] = red[i as usize] + red[(i + k) as usize];
            }
            barrier_wg();
            k >>= 1;
        }
        let resc = (m - mx).exp();
        sum = sum * resc + red[0];
        acc *= resc;
        if i < pc.hd {
            let n = if ncell - c0 < 256 { ncell - c0 } else { 256 };
            let mut j = 0u32;
            while j < n {
                acc += pr[j as usize] * vc[((c0 + j) * kvs + kvh * pc.hd + i) as usize];
                j += 1;
            }
        }
        m = mx;
        barrier_wg();
        c0 += 256;
    }
    if i < pc.hd {
        out[(qb + i) as usize] = acc / sum;
    }
}

/// `swiglu_oai` parameters (4 words).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct SwiPc {
    /// Number of value pairs.
    pub n: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
    /// Padding.
    pub _p2: u32,
}

/// ggml `swiglu_oai`: `x = min(gate, 7)`, `y = clamp(up, -7, 7)`, `out = x * sigmoid(1.702 x) * (y + 1)`.
#[spirv(compute(threads(64)))]
pub fn swiglu_oai(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &SwiPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] gate: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] up: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32],
) {
    let i = id.x;
    if i >= pc.n {
        return;
    }
    let g = gate[i as usize];
    let x = if g < 7.0 { g } else { 7.0 };
    let u = up[i as usize];
    let y = if u < -7.0 {
        -7.0
    } else if u > 7.0 {
        7.0
    } else {
        u
    };
    let glu = x / (1.0 + (1.702f32 * (-x)).exp());
    out[i as usize] = glu * (y + 1.0);
}

/// `expert_bias_ids` parameters (4 words).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct BiasIdsPc {
    /// Row width of one slot.
    pub rows: u32,
    /// Slots (`k`).
    pub k: u32,
    /// Padding.
    pub _p0: u32,
    /// Padding.
    pub _p1: u32,
}

/// Adds one expert's bias to every slot row: `x[s*rows + r] += bias[ids[s] * rows + r]`.
#[spirv(compute(threads(64)))]
pub fn expert_bias_ids(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(push_constant)] pc: &BiasIdsPc,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] bias: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] ids: &[u32],
) {
    let i = id.x;
    let total = pc.rows * pc.k;
    if i >= total {
        return;
    }
    let s = (i / pc.rows) as usize;
    let r = i % pc.rows;
    let e = ids[s];
    x[i as usize] += bias[(e * pc.rows + r) as usize];
}
