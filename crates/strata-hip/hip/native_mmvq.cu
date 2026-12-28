// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/validate.h"
#include "s26_tsum.cuh"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace val = strata::validate;

namespace strata::kernels {
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
constexpr int QUANT_THREADS = 256;

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
// One scale per 128 values (prompt chunks): a float scale, 12 bytes of padding (the quants are 16-byte aligned), 128 int8 quants.
struct Q128Block {
    float d;
    int pad[3];
    int8_t qs[128];
};

// Eight 2-bit codes (the low 16 bits of `q`) as eight int8 (`code - 1`: 0 -> -1, 1 -> 0, 2 -> 1, 3 -> 2), the first four in `lo`.
// HIP's `__byte_perm` is a software emulation (a byte array indexed by the runtime selector), which on gfx12 became four
// `ds_load_u8` plus bit extraction per call (64 LDS byte loads per K step in the int8 matrix-core kernel); this spreads each
// 2-bit code into a selector byte and uses the hardware `v_perm_b32`. Equal to the emulated form for all 65536 inputs
// (checked on the device, ai-docs/research/bonsai-2-5-hip.md "The decode shuffle").
__device__ __forceinline__ unsigned strata_spread4(unsigned z) { return (z | (z << 6)) & 0x03030303u; }
__device__ __forceinline__ void decode_2bit_codes(unsigned q, int& lo, int& hi) {
    const unsigned zl = (q & 0xFu) | ((q & 0xF0u) << 12);
    const unsigned zh = ((q >> 8) & 0xFu) | ((q & 0xF000u) << 4);
    lo = int(__builtin_amdgcn_perm(0x020100ffu, 0x020100ffu, strata_spread4(zl)));
    hi = int(__builtin_amdgcn_perm(0x020100ffu, 0x020100ffu, strata_spread4(zh)));
}

__device__ __forceinline__ int ceil_blocks(int n, int rows) { return n / rows + (n % rows != 0); }
static_assert(sizeof(Q128Block) == 144 && offsetof(Q128Block, qs) == 16);
struct Q20Block {
    half d;
    uint8_t qs[16];
};
// Ternary Bonsai (PrismML, S01-R033): PQ2_0 is the Q2_0 codec at group 128, PTQ1_0 packs 128 trits in 28 bytes.
struct PQ20Block {
    half d;
    uint8_t qs[32];
};
struct PTQ10Block {
    uint8_t qs[24];
    uint8_t qh[2];
    half d;
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(PQ20Block) == 34 && alignof(PQ20Block) == 2 && offsetof(PQ20Block, qs) == 2);
static_assert(sizeof(PTQ10Block) == 28 && alignof(PTQ10Block) == 2 && offsetof(PTQ10Block, d) == 26);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset, WARP));
    }
    return x;
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_kernel(const float* STRATA_PDL_RESTRICT x,
                                           Q81Block* STRATA_PDL_RESTRICT y, int n_in) {
    pdl_trigger();   // PDL (pdl.hpp): the projection after this one may start loading its weights
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606: q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// The engine's `silu_ggml(g) * up` (kernels.hip: ggml's AVX2 `expf` per lane, then a correctly rounded division) feeding the
// Q8_1 quantiser above, so the shared expert's activation never goes through memory as floats. The arithmetic is copied from
// kernels.hip's `expf_ggml` / `silu_ggml` expression for expression (both files compile with -ffp-contract=off), so the
// quantised blocks equal `silu_mul` followed by `native_quantize_q8_1` bit for bit.
__device__ __forceinline__ float silu_ggml_exact(float x0) {
    const float x = -x0;
    const float r = 12'582'912.0f;
    const float z = fmaf(x, __uint_as_float(0x3fb8aa3bu), r);
    const float n = __fadd_rn(z, -r);
    const float inner = fmaf(-n, 0.693145751953125f, x);
    const float b = fmaf(-n, 1.428606765330187e-06f, inner);
    const uint32_t e = __float_as_uint(z) << 23;
    const float k = __uint_as_float(e + 0x3f80'0000u);
    const bool c = fabsf(n) > 126.0f;
    const float u = __fmul_rn(b, b);
    const float t1 = fmaf(0.008247390389442444f, b, __uint_as_float(0x3d2b9f17u));
    const float t2 = fmaf(0.16668395698070526f, b, 0.4999912679195404f);
    const float j = fmaf(fmaf(t1, u, t2), u, __fmul_rn(0.9999994039535522f, b));
    float ex;
    if (!c) {
        ex = fmaf(j, k, k);
    } else {
        const uint32_t g = (n <= 0.0f) ? 0x8200'0000u : 0u;
        const float s1 = __uint_as_float(g + 0x7f00'0000u);
        const float s2 = __uint_as_float(e - g);
        const bool d = fabsf(n) > 192.0f;
        ex = d ? __fmul_rn(s1, s1) : __fmul_rn(fmaf(s2, j, s2), s1);
    }
    return __fdiv_rn(x0, __fadd_rn(1.0f, ex));
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_silu_mul_quantize_q8_1_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                     Q81Block* __restrict__ y, int n_in) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = __fmul_rn(silu_ggml_exact(gate[i]), up[i]);
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// Ternary Bonsai decode lane (S17-R009): `H (D v)` and the Q8_1 quantisation in one launch, so a folded weight's activation
// never goes through memory as floats. `v` is, by MODE: 0 the RMS-normed row `x * rsqrt(mean(x^2) + eps) * gain` (one
// workgroup per row; the raw normed row is also stored to `raw` when given, for the delta net's unfolded gate matrices),
// 1 the row of `x` (reordered from [hd, nk, rep] to [hd, rep, nk] when `hd > 0`), 2 `silu(x) * up`. Modes 1 and 2 take one
// workgroup per (Hadamard block, row). The butterfly, the final scale and the quantiser are the CPU engine's and
// `native_quantize_q8_1_kernel`'s expressions, so the blocks equal the separate launches' bit for bit (mode 0 sums its
// squares in a different order than `k_rms_norm_fast`, the usual fast-path rounding).
template<int MODE>
__launch_bounds__(512, 1)
__global__ void native_had_quantize_q8_1_kernel(const float* __restrict__ x, const float* __restrict__ aux,
                                                float eps, const float* __restrict__ signs, int width, int block, int hd,
                                                int nk, int rep, float hscale, float* __restrict__ raw,
                                                Q81Block* __restrict__ y, const float* __restrict__ res,
                                                float* __restrict__ sum_out) {
    extern __shared__ float sh[];
    const int row = int(blockIdx.y), tid = int(threadIdx.x), nt = int(blockDim.x);
    const int seg = block;
    const int base = int(blockIdx.x) * block;
    const float* xr = x + std::size_t(row) * width;
    const float* rr = res != nullptr ? res + std::size_t(row) * width : nullptr;
    float norm_scale = 1.0f;
    if constexpr (MODE == 0) {
        // every workgroup of the row sums the whole row's squares (the same order, so the same bits), then transforms its own
        // Hadamard block; `res` (the residual stream) is added first: the add is exact, so the row equals the separate
        // `add_inplace` launch's, and `sum_out` receives it for the next residual add
        __shared__ float wave_part[16];
        float sq = 0.0f;
        for (int i = tid; i < width; i += nt) {
            const float sv = rr != nullptr ? xr[i] + rr[i] : xr[i];
            sq = fmaf(sv, sv, sq);
        }
        sq = warp_sum(sq);
        if ((tid & 31) == 0) wave_part[tid >> 5] = sq;
        __syncthreads();
        float total = 0.0f;
        for (int w = 0; w < nt / 32; ++w) total += wave_part[w];
        norm_scale = 1.0f / sqrtf(total / float(width) + eps);
    }
    for (int i = tid; i < seg; i += nt) {
        const int g = base + i;
        float v;
        if constexpr (MODE == 0) {
            const float sv = rr != nullptr ? xr[g] + rr[g] : xr[g];
            if (sum_out != nullptr) sum_out[std::size_t(row) * width + g] = sv;
            v = sv * norm_scale * aux[g];
            if (raw != nullptr) raw[std::size_t(row) * width + g] = v;
        } else if constexpr (MODE == 1) {
            int src = g;
            if (hd > 0) {
                const int j = g % hd, q = g / hd;
                const int r = q % rep, k = q / rep;
                src = hd * (k + nk * r) + j;
            }
            v = xr[src];
        } else {
            v = __fmul_rn(silu_ggml_exact(xr[g]), aux[std::size_t(row) * width + g]);
        }
        if (signs != nullptr) v *= signs[g];
        sh[i] = v;
    }
    __syncthreads();
    for (int len = 1; len < block; len <<= 1) {
        for (int pp = tid; pp < seg / 2; pp += nt) {
            const int i = (pp / len) * 2 * len + (pp % len);
            const float a = sh[i], c = sh[i + len];
            sh[i] = a + c;
            sh[i + len] = a - c;
        }
        __syncthreads();
    }
    Q81Block* yr = y + std::size_t(row) * (width / Q8K);
    for (int i = tid; i < seg; i += nt) {
        const int g = base + i;
        const float xi = sh[i] * hscale;
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(xi, d, amax);
        yr[g / Q8K].qs[g % Q8K] = q;
        if (g % Q8K == 0) yr[g / Q8K].ds = q8_1_ds(d, sum);
    }
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, sc, m, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int bxi = int(blockIdx.x);
    if constexpr (ROWS > 1) {
        if (bxi >= ceil_blocks(n_out, ROWS)) return;   // the spare block of `small_grid` (whole block, before any barrier)
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        int qx, qy;
        decode_2bit_codes(unsigned(q), qx, qy);
        sumi = STRATA_DP4A(u, qx, sumi);
        sumi = STRATA_DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int bxi = int(blockIdx.x);
    if constexpr (ROWS > 1) {
        if (bxi >= ceil_blocks(n_out, ROWS)) return;   // the spare block of `small_grid` (whole block, before any barrier)
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Q3_K's 110-byte stride gives alternate blocks only two-byte alignment.
// Preserve the pinned helper's pair of 16-bit loads and little-endian combine.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int bxi = int(blockIdx.x);
    if constexpr (ROWS > 1) {
        if (bxi >= ceil_blocks(n_out, ROWS)) return;   // the spare block of `small_grid` (whole block, before any barrier)
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its CUDA two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* table32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = 0x32103210 | ((q4 & 0x88888888) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = STRATA_DP4A(v.x, u0, sumi);
        sumi = STRATA_DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int bxi = int(blockIdx.x);
    if constexpr (ROWS > 1) {
        if (bxi >= ceil_blocks(n_out, ROWS)) return;   // the spare block of `small_grid` (whole block, before any barrier)
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
    const uint8_t* m = sc + 2;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, sc, m, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int bxi = int(blockIdx.x);
    if constexpr (ROWS > 1) {
        if (bxi >= ceil_blocks(n_out, ROWS)) return;   // the spare block of `small_grid` (whole block, before any barrier)
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        sumf += d8[i] * (STRATA_DP4A(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int bxi = int(blockIdx.x);
    if constexpr (ROWS > 1) {
        if (bxi >= ceil_blocks(n_out, ROWS)) return;   // the spare block of `small_grid` (whole block, before any barrier)
    }
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned CUDA dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = STRATA_DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = STRATA_DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = STRATA_DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = STRATA_DP4A(v.x, q8[i], sumi);
        sumi = STRATA_DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int bxi = int(blockIdx.x);
    if (bxi >= ceil_blocks(n_out, ROWS)) return;   // the spare block of `small_grid` (whole block, before any barrier)
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    // S19-R165: four iterations unrolled let a long-K row (one block a row) issue its loads together: 2,048 x 8,192 Q8_0
    // 23.1 -> 19.1 us, 4 rows 7.2 -> 6.1 us, 256 rows 6.7 -> 6.1 us on the Qwen4 decode; the sum order is unchanged. Eight
    // measured no better than none on the long-K case.
#pragma unroll 4
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// S19-R146: the small-K form of `native_small_mmvq_kernel` with every warp busy. That kernel gives a block of WARPS warps
// WARPS rows, but with fewer than BLOCKS_PER_ITER blocks a row only the first warps have a block to read (a Q8_0 row of 256
// inputs: warp 0 alone), so three quarters of its waves idle and a 2,048-row matrix is 2,048 one-load blocks. Here each warp
// computes R rows on its own: lane `l` evaluates, for every virtual warp `vw`, what thread `WARP * vw + l` of that kernel did
// (`0.0f + small_q8_dot` over its block indices, or `0.0f` when it had none), adds the virtual warps in the order its
// `partial` loop did (warp 0, then 1, 2, 3), and reduces with the same `warp_sum`: every output equals that kernel's bit for
// bit (`mmvq_sweep_tests`). No shared memory and no barrier, so a warp past `n_out` returns at once.
template<typename Weight, int Qi, int R>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_k_rows_kernel(const Weight* __restrict__ w,
                                           const Q81Block* __restrict__ x,
                                           float* __restrict__ y, int n_in, int n_out) {
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int lane = int(threadIdx.x);
    const int bxi = int(blockIdx.x);
    const int block_rows = WARPS * R;
    if (bxi >= ceil_blocks(n_out, block_rows)) return;   // the spare block of `small_grid`
    const int warp_group = bxi * WARPS + int(threadIdx.y);
    const int warp_group_blocks = ceil_blocks(n_out, R);
    if (warp_group >= warp_group_blocks) return;
    const int row0 = warp_group * R;
    const int blocks_per_row = n_in / 32;
    float t[WARPS][R];
#pragma unroll
    for (int vw = 0; vw < WARPS; ++vw) {
        const int tid = WARP * vw + lane;
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < R; ++i) t[vw][i] = 0.0f;
        for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
#pragma unroll
            for (int i = 0; i < R; ++i) {
                if (row0 + i < n_out) {
                    const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                    t[vw][i] += small_q8_dot(w + block, x + kbx, kqs);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        float v = t[0][i];
#pragma unroll
        for (int vw = 1; vw < WARPS; ++vw) v += t[vw][i];
        v = warp_sum(v);
        if (lane == 0 && row0 + i < n_out) y[row0 + i] = v;
    }
}

// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp). The ncols = 1 kernels are untouched.
constexpr int MAX_NCOLS = 8;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            decode_2bit_codes(unsigned(q), r.qx[j], r.qy[j]);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = STRATA_DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
// PQ2_0: the Q2_0 decode at 128 values per block, so four 32-value chunks per block (one thread each).
struct PQ20Traits {
    using Block = PQ20Block;
    static constexpr int DIV = 128, T = 4, KBY = 4, BPI = WARPS * WARP / 4, TUNED1 = 202;
    __device__ static int kqs(int tid) { return tid % 4; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            decode_2bit_codes(unsigned(q), r.qx[j], r.qy[j]);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = STRATA_DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = STRATA_DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
// PTQ1_0: trit `n` of a byte `v` is `(((v * 3^n) & 255) * 3 >> 8) - 1`; elements 0..79 are `qs[0..16]` (trit n of byte m is
// element 16 n + m), 80..119 are `qs[16..24]` (80 + 8 n + m), 120..127 are `qh` (120 + 2 n + h); the f16 scale is last.
// Four bytes decode at once in 16-bit lanes (a byte times 3^n stays below 2^16): `t + 1` of each byte lands in a byte of one
// int, and `sum a (t + 1) - sum a` (two `dp4a`) is the integer dot with the trits. Thread `iqs` of four owns the stage-1 group
// of bytes 4 iqs..4 iqs + 3 (20 weights); threads 0 and 1 also the stage-2 group, thread 2 the `qh` bytes.
struct PTQ10Traits {
    using Block = PTQ10Block;
    static constexpr int DIV = 128, T = 4, KBY = 4, BPI = WARPS * WARP / 4, TUNED1 = 102;
    __device__ static int kqs(int tid) { return tid % 4; }
    struct W { uint32_t w1, w2; uint32_t qh; float d; };
    // `t + 1` of the four bytes of `w`, trit by trit: with `q_0 = v` and `m = 3 q_n`, trit `n` is `m >> 8` (0..2) and the next
    // residue `q_{n+1} = m & 255` (`v * 3^n mod 256` built up one factor of 3 at a time). The even bytes (16-bit lanes
    // 0 and 2) and the odd bytes (shifted down by 8) live in separate lanes so a product never carries into its neighbour,
    // and the odd half's trit bits are already in place at byte 1 and 3 of the result.
    struct Trits {
        uint32_t we, wo;
        __device__ explicit Trits(uint32_t w) : we(w & 0x00FF00FFu), wo((w >> 8) & 0x00FF00FFu) {}
        __device__ int next() {
            const uint32_t me = we * 3u, mo = wo * 3u;
            we = me & 0x00FF00FFu;
            wo = mo & 0x00FF00FFu;
            return int(((me >> 8) & 0x00030003u) | (mo & 0x03000300u));
        }
    };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d = __half2float(w->d);
        const uint32_t* q = reinterpret_cast<const uint32_t*>(w->qs);
        r.w1 = q[iqs];
        r.w2 = iqs < 2 ? q[4 + iqs] : 0u;
        r.qh = iqs == 2 ? (uint32_t(w->qh[0]) | (uint32_t(w->qh[1]) << 8)) : 0u;
        return r;
    }
    __device__ __forceinline__ static int a4(const Q81Block* __restrict__ x, int e) {
        return *reinterpret_cast<const int*>(x[e >> 5].qs + (e & 31));
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        constexpr uint32_t P3[5] = {1u, 3u, 9u, 27u, 81u};
        int s[4] = {0, 0, 0, 0};
        Trits t1(r.w1);
#pragma unroll
        for (int n = 0; n < 5; ++n) {
            const int a = a4(x, 16 * n + 4 * iqs);
            const int t = t1.next();
            s[(16 * n + 4 * iqs) >> 5] += STRATA_DP4A(a, t, 0) - STRATA_DP4A(a, 0x01010101, 0);
        }
        if (iqs < 2) {
            Trits t2(r.w2);
#pragma unroll
            for (int n = 0; n < 5; ++n) {
                const int e = 80 + 8 * n + 4 * iqs;
                const int a = a4(x, e);
                const int t = t2.next();
                s[e >> 5] += STRATA_DP4A(a, t, 0) - STRATA_DP4A(a, 0x01010101, 0);
            }
        } else if (iqs == 2) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int v = int((r.qh >> (8 * h)) & 0xFFu);
                    const int t = int((((uint32_t(v) * P3[n]) & 0xFFu) * 3u) >> 8) - 1;
                    s[3] += int(x[3].qs[24 + 2 * n + h]) * t;
                }
            }
        }
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) acc += __low2float(x[c].ds) * float(s[c]);
        return r.d * acc;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = STRATA_DP4A(r.v[j].x, u0, sumi);
            sumi = STRATA_DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` decodes the two 32-bit weight chunks and block scale once per (row, block),
// and `apply` runs the exact same STRATA_DP4A and scale arithmetic per activation column as `small_q8_dot`.
template<typename Weight, int Qi>
struct SmallTraits;

template<>
struct SmallTraits<Q40Block, 4> {
    using Block = Q40Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = load_int_b2(w->qs, iqs + i);
            r.vi0[i] = (v >> 0) & 0x0f0f0f0f;
            r.vi1[i] = (v >> 4) & 0x0f0f0f0f;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 4 * ds.y);
    }
};

template<>
struct SmallTraits<Q50Block, 4> {
    using Block = Q50Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        const int qh = load_int_b2(w->qh, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vl = load_int_b2(w->qs, iqs + i);
            const int vh = qh >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0f0f0f0f;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            r.vi0[i] = vi0;
            int vi1 = (vl >> 4) & 0x0f0f0f0f;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi1[i] = vi1;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = STRATA_DP4A(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 8 * ds.y);
    }
};

template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = STRATA_DP4A(r.v[i], u, sumi);
        }
        const float d1 = __low2float(x->ds);
        return r.d0 * d1 * float(sumi);
    }
};

template<>
struct SmallTraits<IQ4NLBlock, 4> {
    using Block = IQ4NLBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid % 2); }
    struct W { int2 v[2]; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = STRATA_DP4A(r.v[i].x, q8[i], sumi);
            sumi = STRATA_DP4A(r.v[i].y, q8[i + 4], sumi);
        }
        const float d = r.dw * __low2float(x->ds);
        return d * sumi;
    }
};

// NW warps per block and ROWS rows per block. NW = 4 (ROWS = 1, 2, or 4 for small K) is the ncols = 1 layout and keeps
// every column bitwise equal to a single-column call.

// S26 STRATA_TSUM=1 (TS): warp 0's NCOLS x ROWS sums as one transposed butterfly (s26_tsum.cuh), bitwise the same
static bool s26_tsum_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    return on;
}

// S26 STRATA_LFUSE (PAIR): blocks n_out.. compute the same rows of w2 into y2 (two matrices of one shape on one
// input in one launch; each output's code is the single matrix's)
// The work of one workgroup of the multi-column kernel on matrix block `bxi` of `w`: shared by the single, pair and triple kernels below, so a
// matrix gives the same bits whichever kernel launched it.
template<typename F, int NCOLS, int NW, int ROWS, bool TS>
__device__ __forceinline__ void native_mmvq_multi_body(const typename F::Block* __restrict__ w,
                                                       const Q81Block* STRATA_PDL_RESTRICT x,
                                                       float* STRATA_PDL_RESTRICT y, int n_in, int n_out, int bxi) {
    constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    int kbx = tid / F::T;
    if constexpr (kPdlPrefetch) {
        // PDL (pdl.hpp): the first block's weights are loaded before waiting for the activations, then that block
        // is applied exactly as the loop below would apply it (the same rows, columns and order)
        typename F::W w0[ROWS];
        const int kqs = F::kqs(tid);
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                if (row0 + i < n_out) w0[i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
        }
        pdl_trigger();
        pdl_wait();
        if (kbx < blocks_per_row) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                if (row0 + i < n_out) {
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        tmp[j][i] += F::apply(w0[i], x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
        kbx += BPI;
    }
    for (; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    if constexpr (TS) {
        constexpr int V = NCOLS * ROWS, P = s26ts::pow2_ceil(V);
        float v[P];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
#pragma unroll
                for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
                v[j * ROWS + i] = tmp[j][i];
            }
#pragma unroll
        for (int k = V; k < P; ++k) v[k] = 0.0f;
        const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
        const int k = s26ts::tsum_token<P>(int(threadIdx.x));
        const int j = k / ROWS, i = k % ROWS;
        if (int(threadIdx.x) == s26ts::tsum_lane<P>(k) && k < V && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        return;
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<typename F, int NCOLS, int NW, int ROWS, bool TS = false, bool PAIR = false>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w,
                                         const Q81Block* STRATA_PDL_RESTRICT x,
                                         float* STRATA_PDL_RESTRICT y, int n_in, int n_out,
                                         const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr, int n_out2 = 0) {
    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        const int first = n_out / ROWS;
        if (bxi >= first) {
            bxi -= first; w = w2; y = y2;
            if (n_out2 > 0) n_out = n_out2;   // the second matrix may have its own row count (a multiple of ROWS)
        }
    }
    const int rows_blocks = n_out / ROWS + (n_out % ROWS != 0);   // ceil(n_out / ROWS), without ROWS * bxi overflow
    if (bxi >= rows_blocks) return;   // the spare block of `small_grid` (whole block, before any barrier)
    native_mmvq_multi_body<F, NCOLS, NW, ROWS, TS>(w, x, y, n_in, n_out, bxi);
}

// Three matrices of one input width on one quantised row in one launch (the q, k and v projections of an attention layer): the grid is
// the three matrices' row blocks one after the other; each output is its single launch's, bit for bit (the same body).
template<typename F, int NW, int ROWS>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_triple_kernel(const typename F::Block* __restrict__ w1, const Q81Block* STRATA_PDL_RESTRICT x,
                                          float* STRATA_PDL_RESTRICT y1, int n_in, int n1,
                                          const typename F::Block* __restrict__ w2, float* __restrict__ y2, int n2,
                                          const typename F::Block* __restrict__ w3, float* __restrict__ y3, int n3) {
    const int bxi = int(blockIdx.x);
    const int b1 = n1 / ROWS, b2 = n2 / ROWS;
    if (bxi < b1) {
        native_mmvq_multi_body<F, 1, NW, ROWS, false>(w1, x, y1, n_in, n1, bxi);
    } else if (bxi - b1 < b2) {
        native_mmvq_multi_body<F, 1, NW, ROWS, false>(w2, x, y2, n_in, n2, bxi - b1);
    } else {
        const int bxi3 = bxi - b1 - b2;
        const int blocks3 = n3 / ROWS + (n3 % ROWS != 0);   // ceil(n3 / ROWS), without ROWS * bxi overflow
        if (bxi3 >= blocks3) return;   // the spare block of `small_grid`
        native_mmvq_multi_body<F, 1, NW, ROWS, false>(w3, x, y3, n_in, n3, bxi3);
    }
}

static unsigned small_grid(std::uint64_t blocks);

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(WARP, WARPS);
    // the PAIR arguments, unused here (launch_pdl passes every parameter)
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    // #783 PR-h (stuchapin909): two rows per block for every K, not only small K - each row keeps its own partial sums and
    // reduction, so a row's result does not depend on its neighbour; STRATA_NO_MMVQ_ROWS2=1 keeps one row for large K
    static const bool rows1 = [] {
        const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if (rows1 && n_in / F::DIV >= F::BPI) {
        if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, false>, dim3(small_grid(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2, 0);
        else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, false>, dim3(small_grid(n_out)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2, 0);
        return;
    }
    constexpr int ROWS = 2;
    const std::uint64_t blocks = (std::uint64_t(n_out) + ROWS - 1) / ROWS;
    if (s26_tsum_on()) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, true, false>, dim3(small_grid(blocks)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2, 0);
    else launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, false, false>, dim3(small_grid(blocks)), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2, 0);
}

// One-column launch with a chosen layout for the Ternary Bonsai decode: NW warps per workgroup (one warp tiles every Bonsai
// K exactly: 8 or 16 blocks per iteration against 32 or 64 for four warps, so no iteration runs a quarter full) and ROWS rows
// per workgroup. `STRATA_MMVQ1=NW,ROWS` (NW 1, 2 or 4; ROWS 1, 2, 4 or 8) picks it; the default is the measured best.
template<typename F, int NW, int ROWS>
static void launch_cfg1(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    const std::uint64_t blocks = (std::uint64_t(n_out) + ROWS - 1) / ROWS;
    launch_pdl(native_mmvq_multi_kernel<F, 1, NW, ROWS, false, false>, dim3(small_grid(blocks)), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out,
               no_w2, no_y2, 0);
}

template<typename F, int DEFAULT_CFG>
static void launch_tuned1(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    static const int cfg = [] {
        const char* v = std::getenv("STRATA_MMVQ1");
        int nw = 0, rows = 0;
        if (v != nullptr && std::sscanf(v, "%d,%d", &nw, &rows) == 2) return nw * 100 + rows;
        return DEFAULT_CFG;
    }();
    switch (cfg) {
        case 102: launch_cfg1<F, 1, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 104: launch_cfg1<F, 1, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 108: launch_cfg1<F, 1, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 101: launch_cfg1<F, 1, 1>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 202: launch_cfg1<F, 2, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 204: launch_cfg1<F, 2, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 402: launch_cfg1<F, 4, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: launch_cfg1<F, 1, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
    }
}

// Two matrices of one shape on one quantised row in one launch (a dense FFN's gate and up): the same configuration the
// one-column launch picks (`launch_tuned1`), with the PAIR flag, so each output is that matrix's own one-column result bit
// for bit. Blocks `n_out / ROWS ..` of the grid take the second matrix; `n_out` must divide by ROWS for the split to be exact.
template<typename F, int NW, int ROWS>
static bool launch_cfg1_pair(const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out,
                             int n_out2, cudaStream_t s) {
    if (n_out2 <= 0) n_out2 = n_out;
    if (n_out % ROWS != 0 || n_out2 % ROWS != 0) return false;
    const auto* a = static_cast<const typename F::Block*>(w1);
    const auto* b = static_cast<const typename F::Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const std::uint64_t blocks = std::uint64_t(n_out / ROWS) + std::uint64_t(n_out2 / ROWS);
    launch_pdl(native_mmvq_multi_kernel<F, 1, NW, ROWS, false, true>, dim3(small_grid(blocks)), dim3(WARP, NW), 0, s, a, x, y1, n_in, n_out, b,
               y2, n_out2);
    return true;
}

template<typename F, int DEFAULT_CFG>
static bool launch_tuned1_pair(const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2, int n_in, int n_out,
                               int n_out2, cudaStream_t s) {
    static const int cfg = [] {
        const char* v = std::getenv("STRATA_MMVQ1");
        int nw = 0, rows = 0;
        if (v != nullptr && std::sscanf(v, "%d,%d", &nw, &rows) == 2) return nw * 100 + rows;
        return DEFAULT_CFG;
    }();
    switch (cfg) {
        case 102: return launch_cfg1_pair<F, 1, 2>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s);
        case 104: return launch_cfg1_pair<F, 1, 4>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s);
        case 108: return launch_cfg1_pair<F, 1, 8>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s);
        case 101: return launch_cfg1_pair<F, 1, 1>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s);
        case 202: return launch_cfg1_pair<F, 2, 2>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s);
        case 204: return launch_cfg1_pair<F, 2, 4>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s);
        case 402: return launch_cfg1_pair<F, 4, 2>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s);
        default: return launch_cfg1_pair<F, 1, 2>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s);
    }
}

// Three matrices of one input width in one launch, in the configuration the one-column launch picks (see `launch_cfg1_pair`).
template<typename F, int NW, int ROWS>
static bool launch_cfg1_triple(const void* w1, const void* w2, const void* w3, const void* x_q8_1, float* y1, float* y2, float* y3,
                               int n_in, int n1, int n2, int n3, cudaStream_t s) {
    if (n1 <= 0 || n2 <= 0 || n3 <= 0 || n1 % ROWS != 0 || n2 % ROWS != 0 || n3 % ROWS != 0) return false;
    const auto* a = static_cast<const typename F::Block*>(w1);
    const auto* b = static_cast<const typename F::Block*>(w2);
    const auto* c = static_cast<const typename F::Block*>(w3);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const std::uint64_t blocks = std::uint64_t(n1 / ROWS) + std::uint64_t(n2 / ROWS) + std::uint64_t(n3 / ROWS);
    launch_pdl(native_mmvq_triple_kernel<F, NW, ROWS>, dim3(small_grid(blocks)), dim3(WARP, NW), 0, s, a, x, y1, n_in, n1, b, y2, n2, c, y3, n3);
    return true;
}

template<typename F, int DEFAULT_CFG>
static bool launch_tuned1_triple(const void* w1, const void* w2, const void* w3, const void* x_q8_1, float* y1, float* y2, float* y3,
                                 int n_in, int n1, int n2, int n3, cudaStream_t s) {
    static const int cfg = [] {
        const char* v = std::getenv("STRATA_MMVQ1");
        int nw = 0, rows = 0;
        if (v != nullptr && std::sscanf(v, "%d,%d", &nw, &rows) == 2) return nw * 100 + rows;
        return DEFAULT_CFG;
    }();
    switch (cfg) {
        case 102: return launch_cfg1_triple<F, 1, 2>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s);
        case 104: return launch_cfg1_triple<F, 1, 4>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s);
        case 108: return launch_cfg1_triple<F, 1, 8>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s);
        case 101: return launch_cfg1_triple<F, 1, 1>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s);
        case 202: return launch_cfg1_triple<F, 2, 2>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s);
        case 204: return launch_cfg1_triple<F, 2, 4>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s);
        case 402: return launch_cfg1_triple<F, 4, 2>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s);
        default: return launch_cfg1_triple<F, 1, 2>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s);
    }
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw val::HipFailure{val::kRange};
    }
}

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0) throw val::HipFailure{val::kPositive};
    if (n_in % block_elems != 0) throw val::HipFailure{val::kAlignment};
    if (ncols < 1 || ncols > MAX_NCOLS) throw val::HipFailure{val::kRange};
    // Kernel indexing and the quantiser's n_total are signed-int; reject a product that would overflow it before any use.
    if (n_in > 0x7fffffff / ncols) throw val::HipFailure{val::kOverflow};
}
void validate_pointer(const void* p) {
    if (!p) throw val::HipFailure{val::kNull};
    if (reinterpret_cast<std::uintptr_t>(p) % 4 != 0) throw val::HipFailure{val::kAlignment};
}
void validate_stream(void* stream) {
    if (!stream) throw val::HipFailure{val::kNull};
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw val::HipFailure{static_cast<int>(error)};
    }
}

// A grid whose block count is within three of a multiple of 512 (509..512, 1021..1024, 1533..1536, ...) launches ~12 us slower
// on this GPU than the grid one block past that multiple, whatever the bytes (measured on gfx1201 with this kernel and with a
// plain row-read kernel: 512 rows x 2048 inputs 16.5 us against 4.1 us at 528 rows; every window to 4096 blocks). A spare block
// that exits at once puts the grid past the window and changes no result. STRATA_SMALL_GRID_PAD=0 restores the exact grid.
// S19-R148: the multi-column, pair and triple launches (`native_mmvq_multi_kernel`, `native_mmvq_triple_kernel`) take it too
// (the shared expert's 512 x 2,048 Q8_0 pair, 1,024 blocks: 18.5 -> 4.8 us back-to-back).
static const bool g_small_pad = [] {
    const char* v = std::getenv("STRATA_SMALL_GRID_PAD");
    return v == nullptr || v[0] != '0';
}();
// S19-R146: `native_small_k_rows_kernel` for the small-K rows (default); STRATA_SMALLK_ROWS=0 restores `native_small_mmvq_kernel`.
static bool g_small_k_rows = [] {
    const char* v = std::getenv("STRATA_SMALLK_ROWS");
    return v == nullptr || v[0] != '0';
}();
static unsigned small_grid(std::uint64_t blocks) {
    // The device kernels index with signed int (int(blockIdx.x)); reject before padding if either grid.x would not fit.
    if (blocks > 0x7fffffffu) throw val::HipFailure{val::kOverflow};
    const std::uint64_t m = blocks % 512;
    const std::uint64_t padded = g_small_pad && (m == 0 || m >= 509) ? (blocks + 511) / 512 * 512 + 1 : blocks;
    if (padded > 0x7fffffffu) throw val::HipFailure{val::kOverflow};
    return static_cast<unsigned>(padded);
}

template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        if (g_small_k_rows) {
            // S19-R146: every warp computes its own rows, the same bits at any row count; four a warp from 4,096 rows (8,192 x 256:
            // 16.5 -> 7.7 us a launch, two 9.1-9.7, eight 9.1), two below (2,048 x 512: 7.3 -> 6.1 us, four 7.4, eight 10.2)
            if (n_out >= 4096) {
                constexpr int R = 4;
                const unsigned blocks = unsigned((std::size_t(n_out) + WARPS * R - 1) / (WARPS * R));
                launch_ordered(native_small_k_rows_kernel<Weight, Qi, R>, dim3(small_grid(blocks)), threads, 0, s, w, x, y, n_in,
                               n_out);
            } else {
                constexpr int R = 2;
                const unsigned blocks = unsigned((std::size_t(n_out) + WARPS * R - 1) / (WARPS * R));
                launch_ordered(native_small_k_rows_kernel<Weight, Qi, R>, dim3(small_grid(blocks)), threads, 0, s, w, x, y, n_in,
                               n_out);
            }
            launch_check();
            return;
        }
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        launch_ordered(native_small_mmvq_kernel<Weight, Qi, true>, dim3(small_grid(blocks)), threads, 0, s, w, x, y, n_in, n_out);
    } else {
        launch_ordered(native_small_mmvq_kernel<Weight, Qi, false>, dim3(small_grid(n_out)), threads, 0, s, w, x, y, n_in, n_out);
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

} // namespace

void native_mmvq_set_small_k_rows(bool on) { g_small_k_rows = on; }
bool native_mmvq_small_k_rows() { return g_small_k_rows; }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    try {
        validate_shape(n_in, ncols);
    } catch (const val::HipFailure&) {
        return 0;
    }
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

// The same fused launch for a 1024-value Hadamard block (the Bonsai block size) with 128 threads of 8 consecutive elements each:
// the first three butterfly stages run in registers, the next five by wave shuffles (a lane's partner is `lane ^ (len / 8)`),
// and only the last two cross the four waves through LDS (four barriers instead of ten). Every output is the same add or
// subtract of the same two operands as in the generic kernel, so the Hadamard result is bit-identical; the Q8_1 `sum` is
// added in a different order (the scale and the quants are exact), which no Bonsai matvec reads.
template<int MODE, bool Q128>
__launch_bounds__(128, 4)
__global__ void native_had_quantize_q8_1_kernel_1024(const float* __restrict__ x, const float* __restrict__ aux, float eps,
                                                     const float* __restrict__ signs, int width, int hd, int nk, int rep,
                                                     float hscale, float* __restrict__ raw, void* __restrict__ yv,
                                                     const float* __restrict__ res, float* __restrict__ sum_out) {
    Q81Block* __restrict__ y = static_cast<Q81Block*>(yv);
    __shared__ float sh[1024];
    __shared__ float wave_part[4];
    const int row = int(blockIdx.y), tid = int(threadIdx.x), lane = tid & 31;
    const int base = int(blockIdx.x) * 1024;
    const float* xr = x + std::size_t(row) * width;
    const float* rr = res != nullptr ? res + std::size_t(row) * width : nullptr;
    float norm_scale = 1.0f;
    if constexpr (MODE == 0) {
        // the whole row's sum of squares, four values per load and independent loads in flight (a row is 16-byte aligned: its
        // width is a multiple of 1024 floats)
        float sq = 0.0f;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* r4 = rr != nullptr ? reinterpret_cast<const float4*>(rr) : nullptr;
#pragma unroll 5
        for (int i = tid; i < width / 4; i += 128) {
            float4 a = x4[i];
            if (r4 != nullptr) {
                const float4 b = r4[i];
                a.x += b.x;
                a.y += b.y;
                a.z += b.z;
                a.w += b.w;
            }
            sq = fmaf(a.x, a.x, sq);
            sq = fmaf(a.y, a.y, sq);
            sq = fmaf(a.z, a.z, sq);
            sq = fmaf(a.w, a.w, sq);
        }
        sq = warp_sum(sq);
        if (lane == 0) wave_part[tid >> 5] = sq;
        __syncthreads();
        const float total = ((wave_part[0] + wave_part[1]) + wave_part[2]) + wave_part[3];
        norm_scale = 1.0f / sqrtf(total / float(width) + eps);
    }
    float v[8];
    // eight consecutive elements per thread: two 16-byte loads of each source array (the reorder of mode 1 gathers instead)
    const int g0 = base + 8 * tid;
    float xa[8], xb[8], xs[8], xg[8];
    auto ld8 = [](const float* p, float (&o)[8]) {
        const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
        o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
    };
    if (!(MODE == 1 && hd > 0)) ld8(xr + g0, xa);
    if constexpr (MODE == 0) {
        if (rr != nullptr) ld8(rr + g0, xb);
        ld8(aux + g0, xg);
    } else if constexpr (MODE == 2) {
        ld8(aux + std::size_t(row) * width + g0, xb);
    }
    if (signs != nullptr) ld8(signs + g0, xs);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int g = g0 + k;
        float t;
        if constexpr (MODE == 0) {
            const float sv = rr != nullptr ? xa[k] + xb[k] : xa[k];
            if (sum_out != nullptr) sum_out[std::size_t(row) * width + g] = sv;
            t = sv * norm_scale * xg[k];
            if (raw != nullptr) raw[std::size_t(row) * width + g] = t;
        } else if constexpr (MODE == 1) {
            int src = g;
            if (hd > 0) {
                const int j = g % hd, q = g / hd;
                const int r = q % rep, kk = q / rep;
                src = hd * (kk + nk * r) + j;
            }
            t = hd > 0 ? xr[src] : xa[k];
        } else {
            t = __fmul_rn(silu_ggml_exact(xa[k]), xb[k]);
        }
        if (signs != nullptr) t *= xs[k];
        v[k] = t;
    }
#pragma unroll
    for (int len = 1; len < 8; len <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; i += 2 * len) {
#pragma unroll
            for (int j = i; j < i + len; ++j) {
                const float a = v[j], c = v[j + len];
                v[j] = a + c;
                v[j + len] = a - c;
            }
        }
    }
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float p = __shfl_xor_sync(0xffffffff, v[k], m, 32);
            v[k] = hi ? p - v[k] : v[k] + p;
        }
    }
    // the last two stages (len 256 and 512) pair elements of different waves
#pragma unroll
    for (int k = 0; k < 8; ++k) sh[8 * tid + k] = v[k];
    __syncthreads();
    float p[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) p[k] = sh[(8 * tid + k) ^ 256];
    __syncthreads();
    const bool hi256 = (tid & 32) != 0;   // element bit 8 = thread bit 5
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = hi256 ? p[k] - v[k] : v[k] + p[k];
        sh[8 * tid + k] = v[k];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; ++k) p[k] = sh[(8 * tid + k) ^ 512];
    const bool hi512 = (tid & 64) != 0;   // element bit 9 = thread bit 6
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = (hi512 ? p[k] - v[k] : v[k] + p[k]) * hscale;
    if constexpr (Q128) {
        // one scale per 128 values: sixteen threads, the block's absolute maximum by shuffles
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(v[k]));
#pragma unroll
        for (int m = 1; m < 16; m <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, m, 32));
        const float d = q8_1_finite(amax / 127.0f);
        Q128Block* b128 = static_cast<Q128Block*>(yv) + std::size_t(row) * (width / 128) + (base + 8 * tid) / 128;
        const int off = (8 * tid) % 128;
        int packed[2] = {0, 0};
#pragma unroll
        for (int k = 0; k < 8; ++k) packed[k >> 2] |= (int(uint8_t(q8_1_quant(v[k], d, amax)))) << (8 * (k & 3));
        *reinterpret_cast<int*>(b128->qs + off) = packed[0];
        *reinterpret_cast<int*>(b128->qs + off + 4) = packed[1];
        if (off == 0) b128->d = d;
        return;
    }
    // one Q8_1 block is four threads: scale from the block's absolute maximum, sum by shuffles
    float amax = 0.0f, sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        amax = fmaxf(amax, fabsf(v[k]));
        sum += v[k];
    }
#pragma unroll
    for (int m = 1; m < 4; m <<= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, m, 32));
        sum += __shfl_xor_sync(0xffffffff, sum, m, 32);
    }
    const float d = q8_1_finite(amax / 127.0f);
    Q81Block* blk = y + std::size_t(row) * (width / Q8K) + (base + 8 * tid) / Q8K;
    const int off = (8 * tid) % Q8K;
    int packed[2] = {0, 0};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        packed[k >> 2] |= (int(uint8_t(q8_1_quant(v[k], d, amax)))) << (8 * (k & 3));
    }
    *reinterpret_cast<int*>(blk->qs + off) = packed[0];
    *reinterpret_cast<int*>(blk->qs + off + 4) = packed[1];
    if (off == 0) blk->ds = q8_1_ds(d, sum);
}

template<int MODE>
static void had_launch(const float* x, const float* aux, float eps, const float* signs, int width, int block, int hd, int nk,
                       int rep, float* raw, void* y, int rows, void* stream, const float* res = nullptr,
                       float* sum_out = nullptr, bool q128 = false) {
    if (width <= 0 || rows <= 0) throw val::HipFailure{val::kPositive};
    if (block < 2 || block > 4096 || (block & (block - 1)) != 0) throw val::HipFailure{val::kRange};
    if (width % block != 0 || width % Q8K != 0) throw val::HipFailure{val::kAlignment};
    validate_pointer(x);
    validate_pointer(y);
    validate_stream(stream);
    if (MODE != 1) validate_pointer(aux);
    if (hd > 0) {
        const bool ok = MODE == 1 && nk > 0 && rep > 0 && hd <= 0x7fffffff / nk && hd * nk <= 0x7fffffff / rep &&
                        hd * nk * rep == width && static_cast<const void*>(x) != y;
        if (!ok) throw val::HipFailure{val::kShape};
    }
    if (sum_out != nullptr && (sum_out == x || sum_out == res))
        throw val::HipFailure{val::kRange};
    const dim3 grid(unsigned(width / block), unsigned(rows));
    const float hscale = 1.0f / sqrtf(float(block));
    if (block == 1024 && (hd == 0 || MODE == 1)) {
        if (q128) {
            native_had_quantize_q8_1_kernel_1024<MODE, true><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
                x, aux, eps, signs, width, hd, nk, rep, hscale, raw, y, res, sum_out);
        } else {
            native_had_quantize_q8_1_kernel_1024<MODE, false><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
                x, aux, eps, signs, width, hd, nk, rep, hscale, raw, y, res, sum_out);
        }
        launch_check();
        return;
    }
    if (q128) throw val::HipFailure{val::kShape};
    const int threads = 256;
    const std::size_t smem = std::size_t(block) * sizeof(float);
    native_had_quantize_q8_1_kernel<MODE><<<grid, threads, smem, static_cast<cudaStream_t>(stream)>>>(
        x, aux, eps, signs, width, block, hd, nk, rep, hscale, raw, static_cast<Q81Block*>(y), res, sum_out);
    launch_check();
}

void native_norm_had_quantize_q8_1(const float* x, const float* res, const float* gain, float eps, const float* signs,
                                   int width, int block, float* raw, float* sum_out, void* y, int rows, void* stream,
                                   bool q128) {
    had_launch<0>(x, gain, eps, signs, width, block, 0, 0, 0, raw, y, rows, stream, res, sum_out, q128);
}
void native_had_quantize_q8_1(const float* x, const float* signs, int width, int block, int hd, int nk, int rep, void* y,
                              int rows, void* stream, bool q128) {
    had_launch<1>(x, nullptr, 0.0f, signs, width, block, hd, nk, rep, nullptr, y, rows, stream, nullptr, nullptr, q128);
}
void native_silu_had_quantize_q8_1(const float* gate, const float* up, const float* signs, int width, int block, void* y,
                                   int rows, void* stream, bool q128) {
    had_launch<2>(gate, up, 0.0f, signs, width, block, 0, 0, 0, nullptr, y, rows, stream, nullptr, nullptr, q128);
}

void native_silu_mul_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    native_silu_mul_quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    static const bool multi1 = [] {
        const char* v = std::getenv("STRATA_Q20_MULTI1");
        return v == nullptr || v[0] != '0';
    }();
    if (multi1) {
        launch_tuned1<Q20Traits, 202>(weights, x_q8_1, y, n_in, n_out, static_cast<cudaStream_t>(stream));
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q3_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_iq4_xs_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q4_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q6_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q40Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q50Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

template<int NCOLS>
void q8_0_pair_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                      cudaStream_t s) {
    using F = SmallTraits<Q80Block, 8>;
    const dim3 threads(WARP, WARPS);
    if (s26_tsum_on())
        launch_ordered(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, true>, dim3(small_grid(2ull * std::uint64_t(n_out))), threads, 0, s, w1, x, y1, n_in, n_out, w2, y2, 0);
    else
        launch_ordered(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, true>, dim3(small_grid(2ull * std::uint64_t(n_out))), threads, 0, s, w1, x, y1, n_in, n_out, w2, y2, 0);
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int n_out2, int ncols, void* stream) {
    if ((ggml_type == 42 || ggml_type == 142) && ncols == 1) {
        // the Ternary Bonsai decode (Q2_0, PQ2_0): the one-column configuration with two matrices (a dense FFN's gate and up);
        // where the pair cannot be launched (rows per workgroup not dividing n_out, STRATA_Q20_MULTI1=0) the two matrices run
        // singly, so the call never declines and each output is the single launch's either way
        static const bool q20_multi1 = [] {
            const char* v = std::getenv("STRATA_Q20_MULTI1");
            return v == nullptr || v[0] != '0';
        }();
        if (n_out <= 0 || n_in <= 0 || !w1 || !w2 || !x_q8_1 || !y1 || !y2 || !stream) return false;
        if (n_out > 0x7fffffff / 2 || (n_out2 > 0 && n_out2 > 0x7fffffff / 2))
            throw val::HipFailure{val::kOverflow};
        const auto s1 = static_cast<cudaStream_t>(stream);
        bool ok = false;
        if (ggml_type == 142) {
            if (n_in % PQ20Traits::DIV != 0) return false;
            ok = launch_tuned1_pair<PQ20Traits, PQ20Traits::TUNED1>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s1);
        } else {
            if (n_in % Q20Traits::DIV != 0) return false;
            if (q20_multi1) ok = launch_tuned1_pair<Q20Traits, 202>(w1, w2, x_q8_1, y1, y2, n_in, n_out, n_out2, s1);
        }
        if (ok) {
            launch_check();
        } else {
            native_mmvq(ggml_type, w1, x_q8_1, y1, n_in, n_out, 1, stream);
            native_mmvq(ggml_type, w2, x_q8_1, y2, n_in, n_out2 > 0 ? n_out2 : n_out, 1, stream);
        }
        return true;
    }
    using F = SmallTraits<Q80Block, 8>;
    if (n_out2 != 0 && n_out2 != n_out) return false;   // the Q8_0 pair is one shape
    // only where both calls would run native_mmvq_multi_kernel<F, ncols, WARPS, 1>
    if (ggml_type != 8 || ncols < 1 || ncols > 8 || n_out <= 0 || n_in <= 0 || n_in % 32 != 0 ||
        n_in / F::DIV < F::BPI || !w1 || !w2 || !x_q8_1 || !y1 || !y2 || !stream)
        return false;
    if (n_out > 0x7fffffff / 2) throw val::HipFailure{val::kOverflow};
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q8_0_pair_launch<1>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 2: q8_0_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 3: q8_0_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 4: q8_0_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 5: q8_0_pair_launch<5>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 6: q8_0_pair_launch<6>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 7: q8_0_pair_launch<7>(a, b, x, y1, y2, n_in, n_out, s); break;
        default: q8_0_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s); break;
    }
    launch_check();
    return true;
}

bool native_mmvq_triple(int ggml_type, const void* w1, const void* w2, const void* w3, const void* x_q8_1, float* y1, float* y2,
                        float* y3, int n_in, int n1, int n2, int n3, void* stream) {
    if (ggml_type != 42 && ggml_type != 142) return false;   // the Ternary Bonsai decode (Q2_0, PQ2_0) only
    if (n1 <= 0 || n2 <= 0 || n3 <= 0 || n_in <= 0 || !w1 || !w2 || !w3 || !x_q8_1 || !y1 || !y2 || !y3 || !stream) return false;
    static const bool q20_multi1 = [] {
        const char* v = std::getenv("STRATA_Q20_MULTI1");
        return v == nullptr || v[0] != '0';
    }();
    const auto s1 = static_cast<cudaStream_t>(stream);
    bool ok = false;
    if (ggml_type == 142) {
        if (n_in % PQ20Traits::DIV != 0) return false;
        ok = launch_tuned1_triple<PQ20Traits, PQ20Traits::TUNED1>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s1);
    } else {
        if (n_in % Q20Traits::DIV != 0) return false;
        if (q20_multi1) ok = launch_tuned1_triple<Q20Traits, 202>(w1, w2, w3, x_q8_1, y1, y2, y3, n_in, n1, n2, n3, s1);
    }
    if (ok) {
        launch_check();
    } else {
        native_mmvq(ggml_type, w1, x_q8_1, y1, n_in, n1, 1, stream);
        native_mmvq(ggml_type, w2, x_q8_1, y2, n_in, n2, 1, stream);
        native_mmvq(ggml_type, w3, x_q8_1, y3, n_in, n3, 1, stream);
    }
    return true;
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q80Block, 8>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<IQ4NLBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 10 || ggml_type == 11 || ggml_type == 39 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29 || ggml_type == 142 || ggml_type == 143;
}

// ---------------------------------------------------------------- expert-indexed single-column launches (ADR 0029)
// One launch for `ntok` rows: row `t` reads expert `ids[t * id_stride + id_slot]` of a routed tensor (`exp_blocks` weight
// blocks per expert) and its own Q8_1 activation row (`x_row_blocks` Q8_1 blocks apart, 0 = one row shared by all), and writes
// `n_out` values at `y[t * n_out]`. The per-row arithmetic is the generic ncols = 1 kernel's: one block per output row,
// four warps, warp-ascending shared sum, then the XOR tree.
template<typename F>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_mmvq_ids_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                       float* __restrict__ y, int n_in, int n_out, const int* __restrict__ ids,
                                       int id_stride, int id_slot, std::size_t exp_blocks, std::size_t x_row_blocks) {
    const int t = int(blockIdx.y);
    const std::size_t eid = std::size_t(ids[std::size_t(t) * std::size_t(id_stride) + std::size_t(id_slot)]);
    w += eid * exp_blocks;
    x += std::size_t(t) * x_row_blocks;
    y += std::size_t(t) * std::size_t(n_out);
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row = int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    float tmp = 0.0f;
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
        const int kqs = F::kqs(tid);
        const typename F::W wv = F::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
        tmp += F::apply(wv, x + kbx * F::KBY, kqs);
    }
    __shared__ float partial[WARPS - 1][WARP];
    if (threadIdx.y > 0) partial[threadIdx.y - 1][threadIdx.x] = tmp;
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int l = 0; l < WARPS - 1; ++l) tmp += partial[l][threadIdx.x];
    tmp = warp_sum(tmp);
    if (threadIdx.x == 0) y[row] = tmp;
}

// The narrow-row form of `native_mmvq_ids_kernel` (rows of at most BPI blocks, e.g. the down projection of a 768-wide expert):
// one warp per output row and four rows per workgroup, instead of four warps per row of which most have no block to read. Each
// row evaluates the four warps of the one-row-per-workgroup kernel one after the other (the same thread-to-block assignment and
// block order), then adds the three upper warps' partials to the first one's in ascending order and runs the same XOR tree, so
// every output is bit-identical to `native_mmvq_ids_kernel`'s.
template<typename F>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_mmvq_ids_narrow_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out, const int* __restrict__ ids,
                                              int id_stride, int id_slot, std::size_t exp_blocks, std::size_t x_row_blocks) {
    const int t = int(blockIdx.y);
    const int row = int(blockIdx.x) * WARPS + int(threadIdx.y);
    if (row >= n_out) return;
    const std::size_t eid = std::size_t(ids[std::size_t(t) * std::size_t(id_stride) + std::size_t(id_slot)]);
    w += eid * exp_blocks;
    x += std::size_t(t) * x_row_blocks;
    y += std::size_t(t) * std::size_t(n_out);
    const int blocks_per_row = n_in / F::DIV;
    float tmp = 0.0f;
#pragma unroll
    for (int v = 0; v < WARPS; ++v) {
        const int tid = WARP * v + int(threadIdx.x);
        float part = 0.0f;
        for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
            const int kqs = F::kqs(tid);
            const typename F::W wv = F::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
            part += F::apply(wv, x + kbx * F::KBY, kqs);
        }
        if (v == 0) tmp = part; else tmp += part;
    }
    tmp = warp_sum(tmp);
    if (threadIdx.x == 0) y[row] = tmp;
}

template<typename F>
static void ids_launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, const int* ids,
                       int id_stride, int id_slot, std::size_t per_expert_bytes, int ntok, bool broadcast, void* stream) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(WARP, WARPS);
    static const bool narrow_on = [] {
        const char* v = std::getenv("STRATA_IDS_NARROW");
        return v == nullptr || v[0] != '0';
    }();
    // measured on Q4_K and Q6_K only (Qwen3-30B-A3B: gate/up 26.0 -> 19.9 us, down 69.2 -> 26.2 and 43.2 -> 30.1 us per call); the other
    // kinds keep the one-row-per-workgroup kernel until they are measured
    constexpr bool narrow_kind = std::is_same_v<F, Q4KTraits> || std::is_same_v<F, Q6KTraits>;
    if (narrow_kind && narrow_on && n_in / F::DIV <= F::BPI) {
        const dim3 ngrid((static_cast<unsigned>(n_out) + WARPS - 1) / WARPS, static_cast<unsigned>(ntok));
        native_mmvq_ids_narrow_kernel<F><<<ngrid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
            w, x, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes / sizeof(typename F::Block),
            broadcast ? std::size_t(0) : std::size_t(n_in / Q8K));
        launch_check();
        return;
    }
    const unsigned gx = static_cast<unsigned>(n_out), gy = static_cast<unsigned>(ntok);
    const dim3 grid(gx, gy);
    native_mmvq_ids_kernel<F><<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        w, x, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes / sizeof(typename F::Block),
        broadcast ? std::size_t(0) : std::size_t(n_in / Q8K));
    launch_check();
}

bool native_mmvq_ids_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 8 || ggml_type == 11 || ggml_type == 12 ||
           ggml_type == 13 || ggml_type == 14 || ggml_type == 20 || ggml_type == 23 || ggml_type == 42 ||
           iq_mmvq_ids_supported(ggml_type);
}

void native_mmvq_ids_f32(int ggml_type, const void* weights, const float* x, bool broadcast, void* scratch_q8_1, const int* ids,
                         int id_stride, int id_slot, float* y, int n_in, int n_out, int ntok, std::size_t per_expert_bytes,
                         void* stream) {
    validate_shape(n_in, 1, 32);
    if (n_out <= 0 || ntok < 1) throw val::HipFailure{val::kPositive};
    if (!broadcast && n_in > 0x7fffffff / ntok) throw val::HipFailure{val::kOverflow};
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    // the rows of `x` are contiguous and n_in is a multiple of 32: ntok rows quantize as one vector
    native_quantize_q8_1(x, scratch_q8_1, broadcast ? n_in : n_in * ntok, 1, stream);
    switch (ggml_type) {
    case 2: ids_launch<SmallTraits<Q40Block, 4>>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 6: ids_launch<SmallTraits<Q50Block, 4>>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 8: ids_launch<SmallTraits<Q80Block, 8>>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 20: ids_launch<SmallTraits<IQ4NLBlock, 4>>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 11: ids_launch<Q3KTraits>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 12: ids_launch<Q4KTraits>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 13: ids_launch<Q5KTraits>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 14: ids_launch<Q6KTraits>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 23: ids_launch<IQ4XSTraits>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 42: ids_launch<Q20Traits>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 142: ids_launch<PQ20Traits>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    case 143: ids_launch<PTQ10Traits>(weights, scratch_q8_1, y, n_in, n_out, ids, id_stride, id_slot, per_expert_bytes, ntok, broadcast, stream); break;
    default:
        if (!iq_mmvq_ids_supported(ggml_type)) throw val::HipFailure{val::kKind};
        iq_mmvq_ids(ggml_type, weights, per_expert_bytes, scratch_q8_1, broadcast, y, n_in, n_out, ids, id_stride, id_slot, ntok, stream);
        break;
    }
}

// Prompt-chunk matrix product on the ternary types with the gfx12 int8 matrix cores (`wmma_i32_16x16x16_iu8`): `y[t][r] = sum_k w[r][k] x[t][k]`
// for `ntok` Q8_1 activation rows and `n_out` rows of Q2_0 (group 64) or PQ2_0 (group 128) weights, without dequantising the
// weights to fp16. A workgroup of four waves owns 64 rows and 128 tokens: per 128 values of K it stages the tokens' Q8_1
// quants and scales in LDS, each wave decodes its 16 rows' 2-bit codes straight into the A fragments (`code - 1`, the same
// byte-permute table as the matvec) and runs 8 token tiles; the int32 result of every 32-value chunk is scaled by the
// weight group scale and the activation block scale and accumulated in f32. Lane layout (gfx12 wave32): A row `lane % 16`,
// K `8 (lane / 16) + i`; B column `lane % 16`, the same K; C column `lane % 16`, rows `8 (lane / 16) + i` (checked against
// a scalar reference by `mmq_tests`). Requires `n_in % 128 == 0` and `n_out % 64 == 0`.
typedef int v2i_t __attribute__((ext_vector_type(2)));
typedef int v8i_t __attribute__((ext_vector_type(8)));

template<int GK, int NF>
__launch_bounds__(128, 2)
__global__ void native_mmq_wmma_kernel(const uint8_t* __restrict__ W, const Q81Block* __restrict__ X, float* __restrict__ Y,
                                       int n_in, int n_out, int ntok, int split) {
    constexpr int BB = GK == 128 ? 34 : 18;             // bytes per weight group
    constexpr int GPS = 128 / GK;                        // weight groups per 128-value step
    constexpr int NT = 16 * NF;                          // tokens per workgroup
    __shared__ __align__(16) int8_t Bs[NT][144];
    __shared__ float Ds[NT][4];
    __shared__ float Dw[64][2];
    const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31, half = lane >> 4, l16 = lane & 15;
    const int R0 = int(blockIdx.x) * 64, T0 = int(blockIdx.y) * NT;
    const int all_steps = n_in / 128, gpr = n_in / GK;   // weight groups per row
    const int xs = n_in / 32;                            // Q8_1 blocks per activation row
    // split-K: this workgroup takes steps kb0..kb1 and writes its partial result to its own plane of `Y` (summed by the caller)
    const int per = (all_steps + split - 1) / split;
    const int kb0 = int(blockIdx.z) * per, kb1 = min(all_steps, kb0 + per);
    Y += std::size_t(blockIdx.z) * std::size_t(ntok) * std::size_t(n_out);
    const int arow = R0 + 16 * wave + l16;
    float acc[NF][8];
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[f][i] = 0.0f;
    for (int kb = kb0; kb < kb1; ++kb) {
        // the tokens' quants and scales: NT tokens x 4 blocks of 32 values, NT / 32 blocks per thread
#pragma unroll
        for (int q = 0; q < (NT * 4 + 127) / 128; ++q) {
            const int j = tid + 128 * q, t = j >> 2, c = j & 3;
            if (j >= NT * 4) break;
            int4 lo = make_int4(0, 0, 0, 0), hi = lo;
            float d = 0.0f;
            if (T0 + t < ntok) {
                const Q81Block* b = X + std::size_t(T0 + t) * xs + kb * 4 + c;
                const int* qi = reinterpret_cast<const int*>(b->qs);
                lo = make_int4(qi[0], qi[1], qi[2], qi[3]);
                hi = make_int4(qi[4], qi[5], qi[6], qi[7]);
                d = __low2float(b->ds);
            }
            int4* dst = reinterpret_cast<int4*>(&Bs[t][c * 32]);
            dst[0] = lo;
            dst[1] = hi;
            Ds[t][c] = d;
        }
        // the weight group scales of the 64 rows
        if (tid < 64 * GPS) {
            const int r = tid / GPS, g = tid % GPS;
            float d = 0.0f;
            if (R0 + r < n_out) {
                const uint8_t* b = W + (std::size_t(R0 + r) * gpr + kb * GPS + g) * BB;
                d = __half2float(*reinterpret_cast<const __half*>(b));
            }
            Dw[r][g] = d;
        }
        __syncthreads();
        // this lane's A fragments: eight 16-value sub-steps of its row, 8 codes (16 bits) each
        v2i_t a[8];
        {
            const uint8_t* rowp = W + (std::size_t(arow) * gpr + kb * GPS) * BB;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int kk = ks * 16 + 8 * half;       // value offset in the 128-value step
                const uint8_t* cp = rowp + (kk / GK) * BB + 2 + (kk % GK) / 4;
                const int q = *reinterpret_cast<const uint16_t*>(cp);
                int dlo, dhi;
                decode_2bit_codes(unsigned(q), dlo, dhi);
                a[ks] = v2i_t{dlo, dhi};
            }
        }
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            // this lane's eight output rows' weight scales for the chunk, shared by the eight token tiles
            float dwv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) dwv[i] = Dw[16 * wave + 8 * half + i][(ch * 32) / GK];
#pragma unroll
            for (int f = 0; f < NF; ++f) {
                const int tl = 16 * f + l16;
                v8i_t c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                    const int ks = ch * 2 + h2;
                    const v2i_t b = *reinterpret_cast<const v2i_t*>(&Bs[tl][ks * 16 + 8 * half]);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a[ks], true, b, c, false);
                }
                const float da = Ds[tl][ch];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[f][i] = fmaf(float(c[i]), dwv[i] * da, acc[f][i]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        const int t = T0 + 16 * f + l16;
        if (t < ntok) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = R0 + 16 * wave + 8 * half + i;
                if (r < n_out) Y[std::size_t(t) * n_out + r] = acc[f][i];
            }
        }
    }
}

// Prompt chunks: activations quantised with ONE scale per 128 values (the CPU engine's Q8_K does the same at 256), so the four
// 32-value chunks of a step chain into a single int32 accumulation and each accumulator is scaled once per step instead of
// four times (the scaling cost about four times the matrix products in the Q8_1 kernel). Row layout per 128 values: a float
// scale, 12 bytes of padding (the quants are 16-byte aligned), 128 int8 quants.

__launch_bounds__(128, 4)
__global__ void native_quantize_q8_128_kernel(const float* __restrict__ x, Q128Block* __restrict__ y, int n_in) {
    __shared__ float wmax[4];
    const int t = int(blockIdx.y), b = int(blockIdx.x), i = int(threadIdx.x);
    const float v = x[std::size_t(t) * n_in + std::size_t(b) * 128 + i];
    float amax = warp_max(fabsf(v));
    if ((i & 31) == 0) wmax[i >> 5] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    const float d = q8_1_finite(amax / 127.0f);
    Q128Block* o = y + std::size_t(t) * (n_in / 128) + b;
    o->qs[i] = q8_1_quant(v, d, amax);
    if (i == 0) o->d = d;
}

template<int GK, int NF, int WV>
__launch_bounds__(WV * 32, 2)
__global__ void native_mmq128_kernel(const uint8_t* __restrict__ W, const Q128Block* __restrict__ X, float* __restrict__ Y,
                                     int n_in, int n_out, int ntok, int split) {
    constexpr int BB = GK == 128 ? 34 : 18;
    constexpr int GPS = 128 / GK;
    constexpr int NT = 16 * NF, NTH = WV * 32, ROWS = 16 * WV;   // WV waves of 16 weight rows each
    constexpr int QB = (NT * 8 + NTH - 1) / NTH;             // 16-byte activation pieces per thread
    // two buffers: the next step is staged while this one is computed, one barrier per step
    __shared__ __align__(16) int8_t Bs[2][NT][144];
    __shared__ float Ds[2][NT];
    __shared__ float Dw[2][ROWS][2];
    const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31, half = lane >> 4, l16 = lane & 15;
    // the token tiles that share a weight tile are adjacent in the grid, so they run together and read it from the cache once
    const int R0 = int(blockIdx.y) * ROWS, T0 = int(blockIdx.x) * NT;
    const int steps = n_in / 128, gpr = n_in / GK;
    // split-K (few tokens): this workgroup takes steps kb0..kb1 and writes its own plane of `Y` (summed by the caller)
    const int per = (steps + split - 1) / split;
    const int kb0 = int(blockIdx.z) * per, kb1 = min(steps, kb0 + per);
    Y += std::size_t(blockIdx.z) * std::size_t(ntok) * std::size_t(n_out);
    const int arow = R0 + 16 * wave + l16;
    float acc[NF][8];
#pragma unroll
    for (int f = 0; f < NF; ++f)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[f][i] = 0.0f;
    struct Step {
        int4 v[QB];                                      // activation pieces
        float d;                                         // this thread's token scale
        float dw;                                        // this thread's weight group scale
        int qraw[8];                                     // this lane's A codes
    };
    const uint8_t* arowp = W + std::size_t(arow) * gpr * BB;
    auto load = [&](int kb) {
        Step st;
#pragma unroll
        for (int q = 0; q < QB; ++q) {
            const int j = tid + NTH * q, t = j >> 3, c = j & 7;
            st.v[q] = make_int4(0, 0, 0, 0);
            if (j < NT * 8 && T0 + t < ntok)
                st.v[q] = *reinterpret_cast<const int4*>(X[std::size_t(T0 + t) * steps + kb].qs + 16 * c);
        }
        st.d = 0.0f;
        if (tid < NT && T0 + tid < ntok) st.d = X[std::size_t(T0 + tid) * steps + kb].d;
        st.dw = 0.0f;
        if (tid < ROWS * GPS && R0 + tid / GPS < n_out)
            st.dw = __half2float(*reinterpret_cast<const __half*>(W + (std::size_t(R0 + tid / GPS) * gpr + kb * GPS + tid % GPS) * BB));
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int kk = ks * 16 + 8 * half;
            st.qraw[ks] = *reinterpret_cast<const uint16_t*>(arowp + (std::size_t(kb) * GPS + kk / GK) * BB + 2 + (kk % GK) / 4);
        }
        return st;
    };
    auto stage = [&](const Step& st, int buf) {
#pragma unroll
        for (int q = 0; q < QB; ++q) {
            const int j = tid + NTH * q, t = j >> 3, c = j & 7;
            if (j < NT * 8) *reinterpret_cast<int4*>(&Bs[buf][t][16 * c]) = st.v[q];
        }
        if (tid < NT) Ds[buf][tid] = st.d;
        if (tid < ROWS * GPS) Dw[buf][tid / GPS][tid % GPS] = st.dw;
    };
    Step cur;
    if (kb0 < kb1) {
        cur = load(kb0);
        stage(cur, 0);
    }
    __syncthreads();
    for (int kb = kb0; kb < kb1; ++kb) {
        const int buf = (kb - kb0) & 1;
        // the next step's global loads are in flight during this step's products
        Step nxt;
        if (kb + 1 < kb1) {
            nxt = load(kb + 1);
        }
        v2i_t a[8];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int q = cur.qraw[ks];
            int dlo, dhi;
            decode_2bit_codes(unsigned(q), dlo, dhi);
            a[ks] = v2i_t{dlo, dhi};
        }
        if constexpr (GPS == 2) {
            // two weight groups per step: the two integer products combine before the activation scale is applied (three operations
            // per element instead of four)
            float dw0[8], dw1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dw0[i] = Dw[buf][16 * wave + 8 * half + i][0];
                dw1[i] = Dw[buf][16 * wave + 8 * half + i][1];
            }
#pragma unroll
            for (int f = 0; f < NF; ++f) {
                const int tl = 16 * f + l16;
                v8i_t c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int h2 = 0; h2 < 4; ++h2) {
                    const v2i_t b0 = *reinterpret_cast<const v2i_t*>(&Bs[buf][tl][h2 * 16 + 8 * half]);
                    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a[h2], true, b0, c0, false);
                    const v2i_t b1 = *reinterpret_cast<const v2i_t*>(&Bs[buf][tl][(4 + h2) * 16 + 8 * half]);
                    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a[4 + h2], true, b1, c1, false);
                }
                const float da = Ds[buf][tl];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[f][i] = fmaf(fmaf(float(c0[i]), dw0[i], float(c1[i]) * dw1[i]), da, acc[f][i]);
            }
        } else {
#pragma unroll
        for (int g = 0; g < GPS; ++g) {
            float dwv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) dwv[i] = Dw[buf][16 * wave + 8 * half + i][g];
#pragma unroll
            for (int f = 0; f < NF; ++f) {
                const int tl = 16 * f + l16;
                v8i_t c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int h2 = 0; h2 < 8 / GPS; ++h2) {
                    const int ks = g * (8 / GPS) + h2;
                    const v2i_t b = *reinterpret_cast<const v2i_t*>(&Bs[buf][tl][ks * 16 + 8 * half]);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a[ks], true, b, c, false);
                }
                const float da = Ds[buf][tl];
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[f][i] = fmaf(float(c[i]), dwv[i] * da, acc[f][i]);
            }
        }
        }
        if (kb + 1 < kb1) stage(nxt, buf ^ 1);
        __syncthreads();
        if (kb + 1 < kb1) cur = nxt;
    }
#pragma unroll
    for (int f = 0; f < NF; ++f) {
        const int t = T0 + 16 * f + l16;
        if (t < ntok) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = R0 + 16 * wave + 8 * half + i;
                if (r < n_out) Y[std::size_t(t) * n_out + r] = acc[f][i];
            }
        }
    }
}

// The Ternary Bonsai types through the generic traits kernels (one column or up to eight).
template<typename F>
void traits_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, F::DIV);
    if (n_out <= 0) throw val::HipFailure{val::kPositive};
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) launch_multi<F>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    else launch_tuned1<F, F::TUNED1>(weights, x_q8_1, y, n_in, n_out, static_cast<cudaStream_t>(stream));
    launch_check();
}

__global__ void native_sum_planes_kernel(const float* __restrict__ p, float* __restrict__ y, int total, int planes) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= total) return;
    float a = p[i];
    for (int z = 1; z < planes; ++z) a += p[std::size_t(z) * std::size_t(total) + i];   // a fixed order: deterministic
    y[i] = a;
}

// The int8 matrix-core product of a prompt chunk: `ty` 42 (Q2_0) or 142 (PQ2_0) weights, `x_q8_1` the chunk's activation rows
// quantised to Q8_1, `y[t * n_out + r]`. Needs `n_in % 128 == 0` and `n_out % 64 == 0`.
void native_mmq(int ty, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ntok, void* stream,
                float* partial, int split_max) {
    if (n_in <= 0 || n_out <= 0 || ntok <= 0) throw val::HipFailure{val::kPositive};
    if (n_in % 128 != 0 || n_out % 64 != 0) throw val::HipFailure{val::kAlignment};
    if (ntok > 0x7fffffff / n_out) throw val::HipFailure{val::kOverflow};
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    static const int nf_big = [] {
        const char* v = std::getenv("STRATA_MMQ_NF");
        const int n = v != nullptr ? std::atoi(v) : 4;
        return (n == 2 || n == 8) ? n : 4;
    }();
    // a verify window or a short tail has few tokens: one 16-token fragment (or two) instead of a mostly empty tile
    const int nf = ntok <= 16 ? 1 : (ntok <= 32 ? 2 : nf_big);
    // few tokens, few waves: split the K loop over extra workgroups (a fixed-order sum of the partial planes follows)
    int split = 1;
    if (nf == 1 && partial != nullptr && split_max > 1) {
        static const int target = [] {
            const char* v = std::getenv("STRATA_MMQ_WAVES");
            return v != nullptr ? std::atoi(v) : 1536;
        }();
        split = std::min(split_max, std::max(1, target / std::max(n_out / 16, 1)));
        static const int min_steps = [] {
            const char* v = std::getenv("STRATA_MMQ_MINSTEPS");
            return v != nullptr ? std::atoi(v) : 6;
        }();
        split = std::min(split, std::max(1, (n_in / 128) / std::max(min_steps, 1)));
    }
    const dim3 grid(unsigned(n_out / 64), unsigned((ntok + 16 * nf - 1) / (16 * nf)), unsigned(split));
    float* out = split > 1 ? partial : y;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ty == 142) {
        if (nf == 1) native_mmq_wmma_kernel<128, 1><<<grid, 128, 0, s>>>(w, x, out, n_in, n_out, ntok, split);
        else if (nf == 2) native_mmq_wmma_kernel<128, 2><<<grid, 128, 0, s>>>(w, x, out, n_in, n_out, ntok, 1);
        else if (nf == 4) native_mmq_wmma_kernel<128, 4><<<grid, 128, 0, s>>>(w, x, out, n_in, n_out, ntok, 1);
        else native_mmq_wmma_kernel<128, 8><<<grid, 128, 0, s>>>(w, x, out, n_in, n_out, ntok, 1);
    } else if (ty == 42) {
        if (nf == 1) native_mmq_wmma_kernel<64, 1><<<grid, 128, 0, s>>>(w, x, out, n_in, n_out, ntok, split);
        else if (nf == 2) native_mmq_wmma_kernel<64, 2><<<grid, 128, 0, s>>>(w, x, out, n_in, n_out, ntok, 1);
        else if (nf == 4) native_mmq_wmma_kernel<64, 4><<<grid, 128, 0, s>>>(w, x, out, n_in, n_out, ntok, 1);
        else native_mmq_wmma_kernel<64, 8><<<grid, 128, 0, s>>>(w, x, out, n_in, n_out, ntok, 1);
    } else {
        throw val::HipFailure{val::kKind};
    }
    if (split > 1) {
        const int total = ntok * n_out;
        native_sum_planes_kernel<<<unsigned((std::size_t(total) + 255) / 256), 256, 0, s>>>(partial, y, total, split);
    }
    launch_check();
}


// The activation rows of a prompt chunk with one scale per 128 values (`ntok` rows of `n_in`; `y` holds
// `ntok * n_in / 128` blocks of 144 bytes), for [`native_mmq128`].
void native_quantize_q8_128(const float* x, void* y, int n_in, int ntok, void* stream) {
    if (n_in <= 0 || ntok <= 0) throw val::HipFailure{val::kPositive};
    if (n_in % 128 != 0) throw val::HipFailure{val::kAlignment};
    validate_pointer(x);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_128_kernel<<<dim3(unsigned(n_in / 128), unsigned(ntok)), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<Q128Block*>(y), n_in);
    launch_check();
}

// [`native_mmq`] on activations quantised by [`native_quantize_q8_128`] (or by the fused launches' per-128 format).
void native_mmq128(int ty, const void* weights, const void* x_q128, float* y, int n_in, int n_out, int ntok, void* stream,
                   float* partial, int split_max) {
    if (n_in <= 0 || n_out <= 0 || ntok <= 0) throw val::HipFailure{val::kPositive};
    if (n_in % 128 != 0 || n_out % 64 != 0) throw val::HipFailure{val::kAlignment};
    if (ntok > 0x7fffffff / n_out) throw val::HipFailure{val::kOverflow};
    validate_pointer(weights);
    validate_pointer(x_q128);
    validate_pointer(y);
    validate_stream(stream);
    static const int nf_big = [] {
        const char* v = std::getenv("STRATA_MMQ128_NF");
        const int n = v != nullptr ? std::atoi(v) : 4;
        return (n == 2 || n == 8) ? n : 4;
    }();
    const int nf = ntok <= 16 ? 1 : (ntok <= 32 ? 2 : nf_big);
    // few tokens, few waves: split the K loop over extra workgroups (a fixed-order sum of the partial planes follows)
    int split = 1;
    if (nf == 1 && partial != nullptr && split_max > 1) {
        static const int target = [] {
            const char* v = std::getenv("STRATA_MMQ_WAVES");
            return v != nullptr ? std::atoi(v) : 1536;
        }();
        static const int min_steps = [] {
            const char* v = std::getenv("STRATA_MMQ_MINSTEPS");
            return v != nullptr ? std::atoi(v) : 6;
        }();
        split = std::min(split_max, std::max(1, target / std::max(n_out / 16, 1)));
        split = std::min(split, std::max(1, (n_in / 128) / std::max(min_steps, 1)));
    }
    const dim3 grid(unsigned((ntok + 16 * nf - 1) / (16 * nf)), unsigned(n_out / 64), unsigned(split));
    float* const out = split > 1 ? partial : y;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const Q128Block*>(x_q128);
    const auto s = static_cast<cudaStream_t>(stream);
#define STRATA_MMQ128(GKV, NFV) native_mmq128_kernel<GKV, NFV, 4><<<grid, 128, 0, s>>>(w, x, out, n_in, n_out, ntok, NFV == 1 ? split : 1)
    static const bool wide = [] {
        const char* v = std::getenv("STRATA_MMQ128_WIDE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (wide && nf == 4 && n_out % 128 == 0) {
        const dim3 g8(grid.x, unsigned(n_out / 128));
        if (ty == 142) native_mmq128_kernel<128, 4, 8><<<g8, 256, 0, s>>>(w, x, y, n_in, n_out, ntok, 1);
        else native_mmq128_kernel<64, 4, 8><<<g8, 256, 0, s>>>(w, x, y, n_in, n_out, ntok, 1);
        launch_check();
        return;
    }
    if (ty == 142) {
        if (nf == 1) STRATA_MMQ128(128, 1);
        else if (nf == 2) STRATA_MMQ128(128, 2);
        else if (nf == 8) STRATA_MMQ128(128, 8);
        else STRATA_MMQ128(128, 4);
    } else if (ty == 42) {
        if (nf == 1) STRATA_MMQ128(64, 1);
        else if (nf == 2) STRATA_MMQ128(64, 2);
        else if (nf == 8) STRATA_MMQ128(64, 8);
        else STRATA_MMQ128(64, 4);
    } else {
        throw val::HipFailure{val::kKind};
    }
#undef STRATA_MMQ128
        if (split > 1) {
        const int total = ntok * n_out;
        native_sum_planes_kernel<<<unsigned((std::size_t(total) + 255) / 256), 256, 0, s>>>(partial, y, total, split);
    }
    launch_check();
}


void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    switch (ggml_type) {
    case 142: traits_mmvq<PQ20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 143: traits_mmvq<PTQ10Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7: case 39: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 10: case 16: case 17: case 18: case 21: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw val::HipFailure{val::kKind};
    }
}

} // namespace strata::kernels
