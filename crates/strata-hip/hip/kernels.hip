// Our HIP kernels for the first backend milestone (spec S11-R013, ADR 0009): embedding gather, RMS norm, QK norm +
// NEOX rope, KV append, decode attention, router softmax/top-k, SiLU, residual add/axpy and argmax, plus exact
// matvecs for F32/F16/BF16 and Q8_0 weights. The quantised matvecs for the other GGUF kinds are the vendored
// native_mmvq kernels (see hip/README.md); this file only exposes C wrappers around them.
//
// The exact path follows the CPU reference's arithmetic orders (S17c-U12), so a whole-model forward can be compared
// bit for bit: the Q8_0 dot is 8 lane sums of four exact products with one fma per lane per block and ggml's
// hsum_float_8 reduction; the f32 dot is 32 elements into four 8-lane fma accumulators, ggml's reduction and the two
// compiled leftover forms; softmax/SiLU use ggml_v_expf per 8-group with f64 group sums and a libm tail; rope uses
// the two fma forms. All non-fused operations use __fadd_rn/__fmul_rn so the compiler cannot contract them.
//
// MIT License. The native_mmvq sources are Copyright (c) Niko1221 and contributors; ggml/llama.cpp parts are
// Copyright (c) 2023-2026 The ggml authors. See hip/README.md and THIRD_PARTY_NOTICES.md.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "strata/kernels/native_mmvq.hpp"

#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

namespace {

__device__ __forceinline__ float fadd(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float fmul(float a, float b) { return __fmul_rn(a, b); }

__device__ __forceinline__ float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0 && man == 0) {
        bits = sign;
    } else if (exp == 0) {
        // subnormal half: normalise (the CPU's f16_to_f32)
        int shift = 0;
        uint32_t m = man;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            ++shift;
        }
        const uint32_t mm = m & 0x3FFu;
        const uint32_t e = 127u - 15u + 1u - uint32_t(shift);
        bits = sign | (e << 23) | (mm << 13);
    } else if (exp == 31) {
        bits = sign | 0x7F80'0000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t f32_to_f16(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint16_t sign = uint16_t((bits >> 16) & 0x8000u);
    const int32_t exp = int32_t((bits >> 23) & 0xFFu);
    const uint32_t man = bits & 0x007F'FFFFu;
    if (exp == 0xFF) {
        return uint16_t(sign | 0x7C00u | (man != 0 ? (0x0200u | (man >> 13)) : 0u));
    }
    const int32_t e = exp - 127 + 15;
    if (e >= 0x1F) {
        return uint16_t(sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        const uint32_t m = man | 0x0080'0000u;
        const uint32_t shift = uint32_t(14 - e);
        const uint32_t half = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        const bool up = rem > halfway || (rem == halfway && (half & 1u) == 1u);
        return uint16_t(sign | (half + (up ? 1u : 0u)));
    }
    const uint16_t half = uint16_t((uint32_t(e) << 10) | (man >> 13));
    const uint32_t rem = man & 0x1FFFu;
    const bool up = rem > 0x1000u || (rem == 0x1000u && (half & 1u) == 1u);
    return uint16_t(sign | (half + (up ? 1u : 0u)));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    const uint32_t u = __float_as_uint(x);
    if (isnan(x)) {
        return uint16_t((u >> 16) | 64u);
    }
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// ggml_v_expf for one lane (llama.cpp's AVX2 kernel; S17c-U12). fma order and the special-case bit paths match.
__device__ __forceinline__ float expf_ggml(float x) {
    const float r = 12'582'912.0f;  // 0x1.8p23
    const float z = fmaf(x, 1.4426950216293335f, r);
    const float n = fadd(z, -r);
    const float inner = fmaf(-n, 0.693145751953125f, x);
    const float b = fmaf(-n, 1.428606765330187e-06f, inner);
    const uint32_t e = __float_as_uint(z) << 23;
    const float k = __uint_as_float(e + 0x3f80'0000u);
    const bool c = fabsf(n) > 126.0f;
    const float u = fmul(b, b);
    const float t1 = fmaf(0.008247390389442444f, b, 0.04189976677298546f);
    const float t2 = fmaf(0.16668395698070526f, b, 0.4999912679195404f);
    const float j = fmaf(fmaf(t1, u, t2), u, fmul(0.9999994039535522f, b));
    if (!c) {
        return fmaf(j, k, k);
    }
    const uint32_t g = (n <= 0.0f) ? 0x8200'0000u : 0u;
    const float s1 = __uint_as_float(g + 0x7f00'0000u);
    const float s2 = __uint_as_float(e - g);
    const bool d = fabsf(n) > 192.0f;
    if (d) {
        return fmul(s1, s1);
    }
    return fmul(fmaf(s2, j, s2), s1);
}

// llama.cpp's f32 dot order (the CPU reference's `dot_f32_scalar`).
__device__ float dot_f32_order(const float* a, const float* b, int n) {
    const int np = n & ~31;
    float acc[4][8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            acc[j][l] = 0.0f;
        }
    }
    for (int i = 0; i < np; i += 32) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int at = i + j * 8 + l;
                acc[j][l] = fmaf(a[at], b[at], acc[j][l]);
            }
        }
    }
    float r[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r[l] = fadd(fadd(acc[0][l], acc[2][l]), fadd(acc[1][l], acc[3][l]));
    }
    float sumf = fadd(fadd(fadd(r[0], r[4]), fadd(r[1], r[5])),
                      fadd(fadd(r[2], r[6]), fadd(r[3], r[7])));
    int i = np;
    while (i + 8 <= n) {
        for (int j = 0; j < 8; ++j) {
            sumf = fadd(sumf, fmul(a[i + j], b[i + j]));
        }
        i += 8;
    }
    while (i < n) {
        sumf = fmaf(a[i], b[i], sumf);
        ++i;
    }
    return sumf;
}

// The same dot with a stride on `a` (the attention V columns over the KV cache).
__device__ float dot_f32_order_strided(const float* a, int stride, const float* b, int n) {
    const int np = n & ~31;
    float acc[4][8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            acc[j][l] = 0.0f;
        }
    }
    for (int i = 0; i < np; i += 32) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int at = i + j * 8 + l;
                acc[j][l] = fmaf(a[at * stride], b[at], acc[j][l]);
            }
        }
    }
    float r[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        r[l] = fadd(fadd(acc[0][l], acc[2][l]), fadd(acc[1][l], acc[3][l]));
    }
    float sumf = fadd(fadd(fadd(r[0], r[4]), fadd(r[1], r[5])),
                      fadd(fadd(r[2], r[6]), fadd(r[3], r[7])));
    int i = np;
    while (i + 8 <= n) {
        for (int j = 0; j < 8; ++j) {
            sumf = fadd(sumf, fmul(a[(i + j) * stride], b[i + j]));
        }
        i += 8;
    }
    while (i < n) {
        sumf = fmaf(a[i * stride], b[i], sumf);
        ++i;
    }
    return sumf;
}

// The CPU's `ops::softmax` (llama.cpp's `ggml_vec_soft_max_f32`): 8-element groups use expf_ggml and a f32 horizontal
// sum accumulated in f64; the tail uses libm expf; scale = (1/sum in f64) as f32.
__device__ void softmax_device(float* x, int n) {
    float max = -INFINITY;
    for (int i = 0; i < n; ++i) {
        max = fmaxf(max, x[i]);
    }
    double sum = 0.0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        for (int j = 0; j < 8; ++j) {
            x[i + j] = expf_ggml(fadd(x[i + j], -max));
        }
        const float* v = x + i;
        const float g = fadd(fadd(fadd(v[0], v[4]), fadd(v[2], v[6])),
                             fadd(fadd(v[1], v[5]), fadd(v[3], v[7])));
        sum += double(g);
    }
    for (; i < n; ++i) {
        const float v = expf(fadd(x[i], -max));
        x[i] = v;
        sum += double(v);
    }
    const float scale = float(1.0 / sum);
    for (int k = 0; k < n; ++k) {
        x[k] = fmul(x[k], scale);
    }
}

__device__ __forceinline__ float silu_libm(float x) {
    return __fdiv_rn(x, fadd(1.0f, expf(-x)));
}

__device__ __forceinline__ float silu_ggml(float x) {
    return __fdiv_rn(x, fadd(1.0f, expf_ggml(-x)));
}

// Random sampling for future kernels is out of scope here.

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------------------------

__global__ void k_embed_f32(const float* table, int e, const int32_t* tokens, int n, float* out) {
    const int t = blockIdx.x;
    const int32_t tok = tokens[t];
    const float* row = table + size_t(tok) * size_t(e);
    float* dst = out + size_t(t) * size_t(e);
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        dst[i] = row[i];
    }
}

__global__ void k_embed_f16(const uint16_t* table, int e, const int32_t* tokens, int n, float* out) {
    const int t = blockIdx.x;
    const uint16_t* row = table + size_t(tokens[t]) * size_t(e);
    float* dst = out + size_t(t) * size_t(e);
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        dst[i] = f16_to_f32(row[i]);
    }
}

__global__ void k_embed_bf16(const uint16_t* table, int e, const int32_t* tokens, int n, float* out) {
    const int t = blockIdx.x;
    const uint16_t* row = table + size_t(tokens[t]) * size_t(e);
    float* dst = out + size_t(t) * size_t(e);
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        dst[i] = bf16_to_f32(row[i]);
    }
}

__global__ void k_embed_q8_0(const uint8_t* table, int e, const int32_t* tokens, int n, float* out) {
    const int t = blockIdx.x;
    const int nb = e / 32;
    const uint8_t* row = table + size_t(tokens[t]) * size_t(nb) * 34u;
    float* dst = out + size_t(t) * size_t(e);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * 34u;
        const float d = f16_to_f32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
        for (int j = threadIdx.x; j < 32; j += blockDim.x) {
            dst[b * 32 + j] = fmul(d, float(int8_t(blk[2 + j])));
        }
    }
}

// out = (x * 1/sqrt(mean(x^2) + eps)) * w, the sum of squares in f64 (the CPU's `rms_norm_weighted`).
__global__ void k_rms_norm(const float* x, const float* w, int n, float eps, float* out) {
    __shared__ double red[256];
    const int t = threadIdx.x;
    double s = 0.0;
    for (int i = t; i < n; i += blockDim.x) {
        s += double(fmul(x[i], x[i]));
    }
    red[t] = s;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (t < h) {
            red[t] += red[t + h];
        }
        __syncthreads();
    }
    const float mean = float(red[0] / double(n));
    const float scale = 1.0f / sqrtf(fadd(mean, eps));
    for (int i = t; i < n; i += blockDim.x) {
        out[i] = fmul(fmul(x[i], scale), w[i]);
    }
}

// QK norm per head + NEOX rope (the CPU's `norm_rope_heads`): one block per head.
__global__ void k_qk_norm_rope(const float* x, const float* gain, int n_head, int hd, int n_rot, float eps, int pos,
                               float theta_scale, const int* sections, float* out) {
    __shared__ double red[256];
    __shared__ float tmp[256];
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const float* src = x + size_t(h) * size_t(hd);
    float* dst = out + size_t(h) * size_t(hd);
    double s = 0.0;
    for (int i = t; i < hd; i += blockDim.x) {
        s += double(fmul(src[i], src[i]));
    }
    red[t] = s;
    __syncthreads();
    for (int sh = 128; sh > 0; sh >>= 1) {
        if (t < sh) {
            red[t] += red[t + sh];
        }
        __syncthreads();
    }
    const float mean = float(red[0] / double(hd));
    const float scale = 1.0f / sqrtf(fadd(mean, eps));
    for (int i = t; i < hd; i += blockDim.x) {
        tmp[i] = fmul(fmul(src[i], scale), gain[i]);
    }
    __syncthreads();
    const int half = n_rot / 2;
    for (int p = t; p < half; p += blockDim.x) {
        float theta = float(pos);
        for (int q = 0; q < p; ++q) {
            theta = fmul(theta, theta_scale);
        }
        float c = cosf(theta);
        float sn = sinf(theta);
        if (sections != nullptr) {
            const int total = sections[0] + sections[1] + sections[2] + sections[3];
            const int sector = total > 0 ? p % total : 0;
            const bool on_t = (sector % 3 == 0) && sector < 3 * sections[0];
            const bool on_h = (sector % 3 == 1) && sector < 3 * sections[1];
            const bool on_w = (sector % 3 == 2) && sector < 3 * sections[2];
            if (!(on_t || on_h || on_w)) {
                c = 1.0f;
                sn = 0.0f;
            }
        }
        const float x0 = tmp[p];
        const float x1 = tmp[p + half];
        dst[p] = fmaf(x0, c, -fmul(x1, sn));
        dst[p + half] = fmaf(x0, sn, fmul(x1, c));
    }
    for (int i = n_rot + t; i < hd; i += blockDim.x) {
        dst[i] = tmp[i];
    }
}

// RoPE alone (no QK norm): NEOX pairs (i, i + half) or NORM adjacent pairs ((2i, 2i + 1)), the CPU's orders.
__global__ void k_rope(const float* x, int n_head, int hd, int n_rot, int pos, float theta_scale, int interleaved,
                       float* out) {
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const float* src = x + size_t(h) * size_t(hd);
    float* dst = out + size_t(h) * size_t(hd);
    const int half = n_rot / 2;
    for (int p = t; p < half; p += blockDim.x) {
        float theta = float(pos);
        for (int q = 0; q < p; ++q) {
            theta = fmul(theta, theta_scale);
        }
        const float c = cosf(theta);
        const float sn = sinf(theta);
        const int i0 = interleaved != 0 ? 2 * p : p;
        const int i1 = interleaved != 0 ? 2 * p + 1 : p + half;
        const float x0 = src[i0];
        const float x1 = src[i1];
        dst[i0] = fmaf(x0, c, -fmul(x1, sn));
        dst[i1] = fmaf(x0, sn, fmul(x1, c));
    }
    for (int i = n_rot + t; i < hd; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void k_kv_append(const float* k, const float* v, float* kc, float* vc, int nkv, int hd, int pos) {
    const int n = nkv * hd;
    const size_t base = size_t(pos) * size_t(n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        kc[base + i] = k[i];
        vc[base + i] = v[i];
    }
}

// GDN (gated delta net) kernels, the CPU's `deltanet` orders.
__device__ __forceinline__ float sigmoid_libm(float x) {
    return __fdiv_rn(1.0f, fadd(1.0f, expf(-x)));
}

// Causal depthwise conv + SiLU, the CPU's `conv_step`: state rows are the previous `kernel-1` input columns, oldest
// first; the new column lands last.
__global__ void k_gdn_conv(float* state, const float* qkv, const float* w, float* out, int channels, int kernel) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) {
        return;
    }
    float acc = 0.0f;
    for (int k = 0; k < kernel - 1; ++k) {
        acc = fadd(acc, fmul(state[k * channels + ch], w[ch * kernel + k]));
    }
    acc = fadd(acc, fmul(qkv[ch], w[ch * kernel + kernel - 1]));
    out[ch] = silu_libm(acc);
    for (int k = 0; k < kernel - 2; ++k) {
        state[k * channels + ch] = state[(k + 1) * channels + ch];
    }
    state[(kernel - 2) * channels + ch] = qkv[ch];
}

// The CPU's `ops::l2_norm` in place: x / sqrt(mean(x^2) + eps/n) * (1/sqrt(n)), the sum in f64.
__global__ void k_gdn_l2(float* x, int cols, float eps) {
    __shared__ double red[128];
    const int t = threadIdx.x;
    const int row = blockIdx.x;
    float* v = x + size_t(row) * size_t(cols);
    double sum = 0.0;
    for (int i = t; i < cols; i += blockDim.x) {
        sum += double(fmul(v[i], v[i]));
    }
    red[t] = sum;
    __syncthreads();
    for (int h = 64; h > 0; h >>= 1) {
        if (t < h) {
            red[t] += red[t + h];
        }
        __syncthreads();
    }
    const float n = float(cols);
    const float mean = float(red[0] / double(cols));
    const float s = 1.0f / sqrtf(fadd(mean, __fdiv_rn(eps, n)));
    const float tscale = 1.0f / sqrtf(n);
    for (int i = t; i < cols; i += blockDim.x) {
        v[i] = fmul(fmul(v[i], s), tscale);
    }
}

__global__ void k_gdn_scale(float* x, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = fmul(x[i], scale);
    }
}

// One delta-rule step for all value heads, the CPU's `delta_step`: state is [h][j][i] with i contiguous.
__global__ void k_gdn_delta(float* state, const float* q, const float* k, const float* v, const float* g,
                            const float* beta, float* out, int n_v, int n_k, int hd) {
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    float* s = state + size_t(h) * size_t(hd) * size_t(hd);
    const int n = hd * hd;
    const float decay = expf(g[h]);
    for (int i = j; i < n; i += blockDim.x) {
        s[i] = fmul(s[i], decay);
    }
    __syncthreads();
    if (j >= hd) {
        return;
    }
    const int kh = h % n_k;
    const float* kk = k + size_t(kh) * size_t(hd);
    const float* qh = q + size_t(kh) * size_t(hd);
    float* row = s + size_t(j) * size_t(hd);
    const float sk = dot_f32_order(row, kk, hd);
    const float d = fmul(fadd(v[size_t(h) * size_t(hd) + size_t(j)], -sk), beta[h]);
    for (int i = 0; i < hd; ++i) {
        row[i] = fadd(row[i], fmul(kk[i], d));
    }
    out[size_t(h) * size_t(hd) + size_t(j)] = dot_f32_order(row, qh, hd);
}

// The CPU's `gated_head_norm`: per-head RMS norm with `norm`, then `* silu(z)`.
__global__ void k_gdn_norm_gate(const float* o, const float* z, const float* norm, float eps, int n_v, int hd,
                                float* out) {
    __shared__ double red[128];
    const int t = threadIdx.x;
    const int h = blockIdx.x;
    const float* src = o + size_t(h) * size_t(hd);
    float* dst = out + size_t(h) * size_t(hd);
    double sum = 0.0;
    for (int i = t; i < hd; i += blockDim.x) {
        sum += double(fmul(src[i], src[i]));
    }
    red[t] = sum;
    __syncthreads();
    for (int sh = 64; sh > 0; sh >>= 1) {
        if (t < sh) {
            red[t] += red[t + sh];
        }
        __syncthreads();
    }
    const float mean = float(red[0] / double(hd));
    const float s = 1.0f / sqrtf(fadd(mean, eps));
    for (int i = t; i < hd; i += blockDim.x) {
        dst[i] = fmul(fmul(src[i], s), norm[i]);
    }
    __syncthreads();
    for (int i = t; i < hd; i += blockDim.x) {
        const int at = h * hd + i;
        dst[i] = fmul(dst[i], silu_libm(z[at]));
    }
}

// Split a gated attention query projection: head h is [query(head_dim), gate(head_dim)].
__global__ void k_split_qgate(const float* qfull, float* q, float* gate, int n_head, int hd) {
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    for (int d = i; d < hd; d += blockDim.x) {
        q[h * hd + d] = qfull[h * 2 * hd + d];
        gate[h * hd + d] = qfull[h * 2 * hd + hd + d];
    }
}

// Decode attention: block h computes head h's scores (thread 0) then one output dimension per thread; the cell order
// and dot order are the CPU's.
__global__ void k_attention(const float* q, const float* kc, const float* vc, const float* gate, int n_pos, int n_head,
                            int nkv, int hd, float* scores, float* out) {
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int group = n_head / nkv;
    const int kvh = h / group;
    float* sc = scores + size_t(h) * size_t(n_pos);
    if (t == 0) {
        const float scale = 1.0f / sqrtf(float(hd));
        for (int p = 0; p < n_pos; ++p) {
            const float* krow = kc + (size_t(p) * size_t(nkv) + size_t(kvh)) * size_t(hd);
            sc[p] = fmul(dot_f32_order(q + size_t(h) * size_t(hd), krow, hd), scale);
        }
        softmax_device(sc, n_pos);
    }
    __syncthreads();
    for (int d = t; d < hd; d += blockDim.x) {
        const float* col = vc + size_t(kvh) * size_t(hd) + size_t(d);
        float value = dot_f32_order_strided(col, nkv * hd, sc, n_pos);
        if (gate != nullptr) {
            value = fmul(value, sigmoid_libm(gate[size_t(h) * size_t(hd) + size_t(d)]));
        }
        out[size_t(h) * size_t(hd) + size_t(d)] = value;
    }
}

// Router: softmax over n logits, the k largest (lower index on ties), normalised to sum one with the CPU's floor.
__global__ void k_router(const float* logits, int n, int k, int norm, float* probs, int32_t* ids, float* wts) {
    const int t = threadIdx.x;
    __shared__ float sel[64];
    __shared__ int32_t sel_id[64];
    if (t == 0) {
        for (int i = 0; i < n; ++i) {
            probs[i] = logits[i];
        }
        softmax_device(probs, n);
        for (int s = 0; s < k; ++s) {
            int best = -1;
            float bp = 0.0f;
            for (int i = 0; i < n; ++i) {
                bool used = false;
                for (int j = 0; j < s; ++j) {
                    used = used || (sel_id[j] == i);
                }
                if (used) {
                    continue;
                }
                if (best < 0 || probs[i] > bp) {
                    best = i;
                    bp = probs[i];
                }
            }
            sel_id[s] = best;
            sel[s] = probs[best];
        }
        float sum = 0.0f;
        for (int s = 0; s < k; ++s) {
            sum = fadd(sum, sel[s]);
        }
        const float d = fmaxf(sum, 6.1035156e-5f);
        for (int s = 0; s < k; ++s) {
            ids[s] = sel_id[s];
            wts[s] = norm != 0 ? __fdiv_rn(sel[s], d) : sel[s];
        }
    }
}

// SiLU(gate) * up in the CPU's `silu_mul` form: full 8-element groups use the vector expf, the tail libm.
__global__ void k_silu_mul(float* gate, const float* up, int n) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int groups8 = n / 8;
    if (gid < groups8) {
        for (int j = 0; j < 8; ++j) {
            const int at = gid * 8 + j;
            gate[at] = fmul(silu_ggml(gate[at]), up[at]);
        }
        return;
    }
    const int i = groups8 * 8 + (gid - groups8);
    if (i < n) {
        gate[i] = fmul(silu_libm(gate[i]), up[i]);
    }
}

__global__ void k_fill_zero(float* a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = 0.0f;
    }
}

__global__ void k_add_inplace(float* a, const float* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = fadd(a[i], b[i]);
    }
}

__global__ void k_axpy_weight(float* out, const float* tmp, float w, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = fadd(out[i], fmul(tmp[i], w));
    }
}

__global__ void k_argmax(const float* x, int n, int32_t* out) {
    if (threadIdx.x == 0) {
        int best = 0;
        for (int i = 1; i < n; ++i) {
            if (x[i] > x[best]) {
                best = i;
            }
        }
        out[0] = best;
    }
}

// Exact matvecs -----------------------------------------------------------------------------------------------

__global__ void k_quantize_q8_0(const float* x, uint16_t* d, int8_t* qs, int n) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) {
        return;
    }
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        amax = fmaxf(amax, fabsf(x[b * 32 + j]));
    }
    const float dd = __fdiv_rn(amax, 127.0f);
    const float id = (dd != 0.0f) ? __fdiv_rn(1.0f, dd) : 0.0f;
    d[b] = f32_to_f16(dd);
    for (int j = 0; j < 32; ++j) {
        qs[b * 32 + j] = int8_t(roundf(fmul(x[b * 32 + j], id)));
    }
}

__device__ __forceinline__ int nearest_int(float x) {
    const uint32_t v = __float_as_uint(fadd(x, 12'582'912.0f));
    return int(v & 0x007FFFFFu) - 0x00400000;
}

// ggml's Q8_K activation quantiser (the CPU's `quantize_q8_k`), one thread per 256-value block.
__global__ void k_quantize_q8_k(const float* x, float* d, int8_t* qs, int n) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 256 >= n) {
        return;
    }
    const float* blk = x + b * 256;
    float max = 0.0f;
    float amax = 0.0f;
    for (int j = 0; j < 256; ++j) {
        const float v = blk[j];
        const float a = fabsf(v);
        if (a > amax) {
            amax = a;
            max = v;
        }
    }
    if (amax == 0.0f) {
        d[b] = 0.0f;
        for (int j = 0; j < 256; ++j) {
            qs[b * 256 + j] = 0;
        }
        return;
    }
    const float iscale = __fdiv_rn(-127.0f, max);
    for (int j = 0; j < 256; ++j) {
        int q = nearest_int(fmul(iscale, blk[j]));
        if (q > 127) {
            q = 127;
        }
        qs[b * 256 + j] = int8_t(q);
    }
    d[b] = __fdiv_rn(1.0f, iscale);
}

__device__ __forceinline__ uint32_t rd_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// ggml's 6-bit scale/min unpacking (`unpack_scales_mins`).
__device__ __forceinline__ void unpack_scales_mins(const uint8_t* s, uint8_t* scales, uint8_t* mins) {
    const uint32_t k1 = 0x3f3f3f3fu;
    const uint32_t k2 = 0x0f0f0f0fu;
    const uint32_t k3 = 0x03030303u;
    uint32_t u0 = rd_u32(s);
    uint32_t u1 = rd_u32(s + 4);
    const uint32_t u2 = rd_u32(s + 8);
    const uint32_t u3 = ((u2 >> 4) & k2) | (((u1 >> 6) & k3) << 4);
    const uint32_t uaux = u1 & k1;
    u1 = (u2 & k2) | (((u0 >> 6) & k3) << 4);
    u0 &= k1;
    for (int i = 0; i < 4; ++i) {
        scales[i] = uint8_t((u0 >> (8 * i)) & 0xFF);
        scales[4 + i] = uint8_t((u1 >> (8 * i)) & 0xFF);
        mins[i] = uint8_t((uaux >> (8 * i)) & 0xFF);
        mins[4 + i] = uint8_t((u3 >> (8 * i)) & 0xFF);
    }
}

// ggml's 3-bit scale unpacking (`unpack_q3_k_scales`).
__device__ __forceinline__ void unpack_q3_k_scales(const uint8_t* s, uint8_t* out) {
    const uint32_t k1 = 0x03030303u;
    const uint32_t k2 = 0x0f0f0f0fu;
    uint32_t a0 = rd_u32(s);
    uint32_t a1 = rd_u32(s + 4);
    const uint32_t top = rd_u32(s + 8);
    const uint32_t a2 = ((a0 >> 4) & k2) | (((top >> 4) & k1) << 4);
    const uint32_t a3 = ((a1 >> 4) & k2) | (((top >> 6) & k1) << 4);
    a0 = (a0 & k2) | ((top & k1) << 4);
    a1 = (a1 & k2) | (((top >> 2) & k1) << 4);
    const uint32_t v[4] = {a0, a1, a2, a3};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            out[i * 4 + j] = uint8_t((v[i] >> (8 * j)) & 0xFF);
        }
    }
}

__device__ __forceinline__ void q3_block(const uint8_t* b, const int8_t* y8, int* lanes) {
    const uint8_t* hm = b;
    const uint8_t* qs = b + 32;
    uint8_t scales[16];
    unpack_q3_k_scales(b + 96, scales);
    for (int l = 0; l < 8; ++l) {
        lanes[l] = 0;
    }
    for (int k = 0; k < 2; ++k) {
        for (int j = 0; j < 4; ++j) {
            const int shift = 2 * j;
            const uint8_t m = uint8_t(1u << (4 * k + j));
            for (int half = 0; half < 2; ++half) {
                const int sc = int(scales[8 * k + 2 * j + half]) - 32;
                const int8_t* y = y8 + k * 128 + j * 32 + half * 16;
                for (int l = 0; l < 16; ++l) {
                    const uint8_t h = hm[half * 16 + l];
                    const int level = int((qs[k * 32 + half * 16 + l] >> shift) & 3) - ((h & m) != 0 ? 0 : 4);
                    lanes[l % 8] += sc * int(y[l]) * level;
                }
            }
        }
    }
}

__device__ __forceinline__ void k_block(const uint8_t* b, const int8_t* y8, bool has_qh, int* total, int* sumi) {
    uint8_t scales[8];
    uint8_t mins[8];
    unpack_scales_mins(b + 4, scales, mins);
    const uint8_t* hm = b + 16;
    const uint8_t* ql = has_qh ? b + 48 : b + 16;
    *total = 0;
    *sumi = 0;
    for (int j = 0; j < 4; ++j) {
        const uint8_t* q = ql + j * 32;
        const int8_t* lo_q8 = y8 + j * 64;
        const int8_t* hi_q8 = y8 + j * 64 + 32;
        int lo = 0;
        int hi = 0;
        for (int i = 0; i < 32; ++i) {
            int lv;
            int hv;
            if (has_qh) {
                const uint8_t m_lo = uint8_t(1u << (2 * j));
                const uint8_t m_hi = uint8_t(1u << (2 * j + 1));
                lv = int(q[i] & 0xF) + ((hm[i] & m_lo) != 0 ? 16 : 0);
                hv = int(q[i] >> 4) + ((hm[i] & m_hi) != 0 ? 16 : 0);
            } else {
                lv = int(q[i] & 0xF);
                hv = int(q[i] >> 4);
            }
            lo += int(lo_q8[i]) * lv;
            hi += int(hi_q8[i]) * hv;
        }
        *total += int(scales[2 * j]) * lo + int(scales[2 * j + 1]) * hi;
        int slo = 0;
        int shi = 0;
        for (int i = 0; i < 32; ++i) {
            slo += int(lo_q8[i]);
            shi += int(hi_q8[i]);
        }
        *sumi += int(mins[2 * j]) * slo + int(mins[2 * j + 1]) * shi;
    }
}

__device__ __forceinline__ void q6_block(const uint8_t* b, const int8_t* y8, int* lanes) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const uint8_t* sc = b + 192;
    int a[256];
    for (int n = 0; n < 2; ++n) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t q0 = ql[n * 64 + l];
            const uint8_t q1 = ql[n * 64 + 32 + l];
            const uint8_t h = qh[n * 32 + l];
            a[n * 128 + l] = ((q0 & 0xF) | ((h & 3) << 4)) - 32;
            a[n * 128 + 32 + l] = ((q1 & 0xF) | (((h >> 2) & 3) << 4)) - 32;
            a[n * 128 + 64 + l] = ((q0 >> 4) | (((h >> 4) & 3) << 4)) - 32;
            a[n * 128 + 96 + l] = ((q1 >> 4) | (((h >> 6) & 3) << 4)) - 32;
        }
    }
    for (int l = 0; l < 8; ++l) {
        lanes[l] = 0;
    }
    for (int j = 0; j < 16; ++j) {
        int scale = int(sc[j]);
        if ((scale & 0x80) != 0) {
            scale -= 256;
        }
        for (int l = 0; l < 16; ++l) {
            lanes[l % 8] += scale * int(y8[j * 16 + l]) * a[j * 16 + l];
        }
    }
}

// IQ2_XXS (66-byte blocks) and IQ3_XXS (98-byte) block sums, the CPU's `iq2_xxs_bsum_scalar` /
// `iq3_xxs_bsum_scalar`, against Q8_K activations.
__device__ __forceinline__ int iq2_xxs_bsum(const uint8_t* b, const int8_t* y8) {
    int bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const int o = 2 + 8 * ib32;
        const uint32_t a0 = rd_u32(b + o);
        const uint32_t a1 = rd_u32(b + o + 4);
        const int ls = 2 * int(a1 >> 28) + 1;
        int sumi = 0;
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq2xxs_grid[(a0 >> (8 * l)) & 0xFF];
            const uint8_t signs = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
            const int8_t* y = y8 + ib32 * 32 + l * 8;
            for (int j = 0; j < 8; ++j) {
                const int v = int((grid >> (8 * j)) & 0xFF) * int(y[j]);
                sumi += ((signs >> j) & 1) != 0 ? -v : v;
            }
        }
        bsum += sumi * ls;
    }
    return bsum;
}

__device__ __forceinline__ int iq3_xxs_bsum(const uint8_t* b, const int8_t* y8) {
    const uint8_t* q3 = b + 2;
    const uint8_t* gas = b + 66;
    int bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux = rd_u32(gas + 4 * ib32);
        const int ls = 2 * int(aux >> 28) + 1;
        int sumi = 0;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3xxs_grid[q3[ib32 * 8 + 2 * l]];
            const uint32_t g2 = iq3xxs_grid[q3[ib32 * 8 + 2 * l + 1]];
            const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
            const int8_t* y = y8 + ib32 * 32 + l * 8;
            for (int j = 0; j < 4; ++j) {
                const int v1 = int((g1 >> (8 * j)) & 0xFF) * int(y[j]);
                const int v2 = int((g2 >> (8 * j)) & 0xFF) * int(y[j + 4]);
                sumi += ((signs >> j) & 1) != 0 ? -v1 : v1;
                sumi += ((signs >> (j + 4)) & 1) != 0 ? -v2 : v2;
            }
        }
        bsum += sumi * ls;
    }
    return bsum;
}

// K-quant weights against Q8_K activations, in the CPU's `q2_k_dot_with` / `lanes_dot_with` / `k_dot_with` orders.
__global__ void k_matvec_q8k_exact(int ty, const uint8_t* w, const float* xd, const int8_t* xq, float* y, int n_in,
                                   int n_out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) {
        return;
    }
    const int nb = n_in / 256;
    const int block_bytes = ty == 10 ? 84 : ty == 11 ? 110 : ty == 12 ? 144 : ty == 13 ? 176
                            : ty == 16 ? 66 : ty == 18 ? 98 : 210;
    const uint8_t* row = w + size_t(r) * size_t(nb) * size_t(block_bytes);
    if (ty == 16 || ty == 18) {
        float sumf = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + size_t(b) * size_t(block_bytes);
            const float dd = f16_to_f32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            const int bs = ty == 16 ? iq2_xxs_bsum(blk, xq + b * 256) : iq3_xxs_bsum(blk, xq + b * 256);
            sumf = fadd(sumf, fmul(fmul(dd, xd[b]), float(bs)));
        }
        y[r] = fmul(ty == 16 ? 0.125f : 0.25f, sumf);
        return;
    }
    if (ty == 11 || ty == 14) {
        // Q3_K and Q6_K: eight lanes per block, sequential lane reduction
        float sums[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + size_t(b) * size_t(block_bytes);
            const int d_at = ty == 11 ? 108 : 208;
            const float dd = f16_to_f32(uint16_t(blk[d_at]) | (uint16_t(blk[d_at + 1]) << 8));
            int lanes[8];
            if (ty == 11) {
                q3_block(blk, xq + b * 256, lanes);
            } else {
                q6_block(blk, xq + b * 256, lanes);
            }
            const float dall = fmul(dd, xd[b]);
            for (int l = 0; l < 8; ++l) {
                sums[l] = fadd(sums[l], fmul(dall, float(lanes[l])));
            }
        }
        float sumf = 0.0f;
        for (int l = 0; l < 8; ++l) {
            sumf = fadd(sumf, sums[l]);
        }
        y[r] = sumf;
        return;
    }
    float sumf = 0.0f;
    float neg = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * size_t(block_bytes);
        const int8_t* y8 = xq + b * 256;
        if (ty == 10) {
            const uint8_t* scales = blk;
            const uint8_t* q = blk + 16;
            int summs = 0;
            for (int j = 0; j < 16; ++j) {
                int bs = 0;
                for (int k = 0; k < 16; ++k) {
                    bs += int(y8[j * 16 + k]);
                }
                summs += bs * int(scales[j] >> 4);
            }
            int isum = 0;
            for (int g = 0; g < 8; ++g) {
                const int shift = 2 * (g % 4);
                const uint8_t* qq = q + (g / 4) * 32;
                const int8_t* yy = y8 + g * 32;
                int lo = 0;
                int hi = 0;
                for (int k = 0; k < 16; ++k) {
                    lo += int(yy[k]) * int((qq[k] >> shift) & 3);
                    hi += int(yy[16 + k]) * int((qq[16 + k] >> shift) & 3);
                }
                isum += int(scales[2 * g] & 0xF) * lo + int(scales[2 * g + 1] & 0xF) * hi;
            }
            const float dd = f16_to_f32(uint16_t(blk[80]) | (uint16_t(blk[81]) << 8));
            const float dmin = f16_to_f32(uint16_t(blk[82]) | (uint16_t(blk[83]) << 8));
            sumf = fadd(sumf, fmul(fmul(dd, xd[b]), float(isum)));
            neg = fadd(neg, fmul(fmul(dmin, xd[b]), float(summs)));
        } else {
            int total;
            int sumi;
            k_block(blk, y8, ty == 13, &total, &sumi);
            const float dd = f16_to_f32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8));
            const float dmin = f16_to_f32(uint16_t(blk[2]) | (uint16_t(blk[3]) << 8));
            sumf = fadd(sumf, fmul(fmul(dd, xd[b]), float(total)));
            neg = fadd(neg, fmul(fmul(dmin, xd[b]), float(sumi)));
        }
    }
    y[r] = __fsub_rn(sumf, neg);
}

__global__ void k_matvec_q8_0_exact(const uint8_t* w, const uint16_t* xd, const int8_t* xq, float* y, int n_in,
                                    int n_out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) {
        return;
    }
    const int nb = n_in / 32;
    const uint8_t* row = w + size_t(r) * size_t(nb) * 34u;
    float acc[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        acc[l] = 0.0f;
    }
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * 34u;
        const float dall = fmul(f16_to_f32(uint16_t(blk[0]) | (uint16_t(blk[1]) << 8)), f16_to_f32(xd[b]));
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            int s = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s += int(int8_t(blk[2 + 4 * l + j])) * int(xq[b * 32 + 4 * l + j]);
            }
            acc[l] = fmaf(dall, float(s), acc[l]);
        }
    }
    y[r] = fadd(fadd(fadd(acc[0], acc[4]), fadd(acc[2], acc[6])),
                fadd(fadd(acc[1], acc[5]), fadd(acc[3], acc[7])));
}

// F32 weights: exact dot order, one row per thread.
__global__ void k_matvec_f32_exact(const float* w, const float* x, float* y, int n_in, int n_out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n_out) {
        y[r] = dot_f32_order(w + size_t(r) * size_t(n_in), x, n_in);
    }
}

// F16/BF16 weights: the activation is rounded to the weight's precision first (the CPU's ActQuant), then the same dot.
__global__ void k_matvec_f16_exact(const uint16_t* w, const float* x, float* y, int n_in, int n_out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) {
        return;
    }
    const size_t base = size_t(r) * size_t(n_in);
    const int np = n_in & ~31;
    float acc[4][8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            acc[j][l] = 0.0f;
        }
    }
    for (int i = 0; i < np; i += 32) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int at = i + j * 8 + l;
                const float a = f16_to_f32(w[base + at]);
                const float b = f16_to_f32(f32_to_f16(x[at]));
                acc[j][l] = fmaf(a, b, acc[j][l]);
            }
        }
    }
    float rr[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        rr[l] = fadd(fadd(acc[0][l], acc[2][l]), fadd(acc[1][l], acc[3][l]));
    }
    float sumf = fadd(fadd(fadd(rr[0], rr[4]), fadd(rr[1], rr[5])),
                      fadd(fadd(rr[2], rr[6]), fadd(rr[3], rr[7])));
    int i = np;
    while (i + 8 <= n_in) {
        for (int j = 0; j < 8; ++j) {
            const float a = f16_to_f32(w[base + i + j]);
            const float b = f16_to_f32(f32_to_f16(x[i + j]));
            sumf = fadd(sumf, fmul(a, b));
        }
        i += 8;
    }
    while (i < n_in) {
        const float a = f16_to_f32(w[base + i]);
        const float b = f16_to_f32(f32_to_f16(x[i]));
        sumf = fmaf(a, b, sumf);
        ++i;
    }
    y[r] = sumf;
}

__global__ void k_matvec_bf16_exact(const uint16_t* w, const float* x, float* y, int n_in, int n_out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_out) {
        return;
    }
    const size_t base = size_t(r) * size_t(n_in);
    const int np = n_in & ~31;
    float acc[4][8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            acc[j][l] = 0.0f;
        }
    }
    for (int i = 0; i < np; i += 32) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int at = i + j * 8 + l;
                const float a = bf16_to_f32(w[base + at]);
                const float b = bf16_to_f32(f32_to_bf16(x[at]));
                acc[j][l] = fmaf(a, b, acc[j][l]);
            }
        }
    }
    float rr[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        rr[l] = fadd(fadd(acc[0][l], acc[2][l]), fadd(acc[1][l], acc[3][l]));
    }
    float sumf = fadd(fadd(fadd(rr[0], rr[4]), fadd(rr[1], rr[5])),
                      fadd(fadd(rr[2], rr[6]), fadd(rr[3], rr[7])));
    int i = np;
    while (i + 8 <= n_in) {
        for (int j = 0; j < 8; ++j) {
            const float a = bf16_to_f32(w[base + i + j]);
            const float b = bf16_to_f32(f32_to_bf16(x[i + j]));
            sumf = fadd(sumf, fmul(a, b));
        }
        i += 8;
    }
    while (i < n_in) {
        const float a = bf16_to_f32(w[base + i]);
        const float b = bf16_to_f32(f32_to_bf16(x[i]));
        sumf = fmaf(a, b, sumf);
        ++i;
    }
    y[r] = sumf;
}

// ---------------------------------------------------------------------------------------------------------------
// C ABI: device and stream helpers
// ---------------------------------------------------------------------------------------------------------------

extern "C" {

int strata_hip_device_count() {
    int n = 0;
    return hipGetDeviceCount(&n) == hipSuccess ? n : 0;
}

// Fills `name` and the memory figures. Returns 0 on success, else the HIP error code.
int strata_hip_device_info(int dev, char* name, int name_len, size_t* total, size_t* free_bytes) {
    hipDeviceProp_t prop;
    hipError_t e = hipGetDeviceProperties(&prop, dev);
    if (e != hipSuccess) {
        return int(e);
    }
    if (name != nullptr && name_len > 0) {
        int i = 0;
        for (; i < name_len - 1 && prop.name[i] != '\0'; ++i) {
            name[i] = prop.name[i];
        }
        name[i] = '\0';
    }
    size_t f = 0;
    size_t t = 0;
    e = hipMemGetInfo(&f, &t);
    if (e != hipSuccess) {
        return int(e);
    }
    if (total != nullptr) {
        *total = t;
    }
    if (free_bytes != nullptr) {
        *free_bytes = f;
    }
    return 0;
}

const char* strata_hip_error_string(int code) { return hipGetErrorString(hipError_t(code)); }

int strata_hip_stream_create(void** out) {
    hipStream_t s = nullptr;
    hipError_t e = hipStreamCreate(&s);
    if (e == hipSuccess) {
        *out = reinterpret_cast<void*>(s);
    }
    return int(e);
}

int strata_hip_stream_destroy(void* stream) {
    return int(hipStreamDestroy(reinterpret_cast<hipStream_t>(stream)));
}

int strata_hip_stream_sync(void* stream) {
    return int(hipStreamSynchronize(reinterpret_cast<hipStream_t>(stream)));
}

int strata_hip_malloc(void** p, size_t bytes) {
    hipError_t e = hipMalloc(p, bytes == 0 ? 1 : bytes);
    return int(e);
}

int strata_hip_free(void* p) { return int(hipFree(p)); }

int strata_hip_memcpy_h2d(void* dst, const void* src, size_t bytes, void* stream) {
    return int(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, reinterpret_cast<hipStream_t>(stream)));
}

int strata_hip_memcpy_d2h(void* dst, const void* src, size_t bytes, void* stream) {
    return int(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, reinterpret_cast<hipStream_t>(stream)));
}

int strata_hip_memcpy_d2d(void* dst, const void* src, size_t bytes, void* stream) {
    return int(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, reinterpret_cast<hipStream_t>(stream)));
}

// ---------------------------------------------------------------------------------------------------------------
// C ABI: kernels
// ---------------------------------------------------------------------------------------------------------------

size_t strata_hip_q8_1_bytes(int n_in, int ncols) { return strata::kernels::native_q8_1_bytes(n_in, ncols); }

int strata_hip_mmvq_f32(int ty, const void* weights, const float* x, void* scratch, float* y, int n_in, int n_out,
                        int ncols, void* stream) {
    using namespace strata::kernels;
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    switch (ty) {
        case 2: native_q4_0_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        case 6: native_q5_0_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        case 8: native_q8_0_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        case 11: native_q3_k_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        case 12: native_q4_k_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        case 13: native_q5_k_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        case 14: native_q6_k_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        case 20: native_iq4_nl_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        case 23: native_iq4_xs_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        case 42: native_q2_0_f32(weights, x, scratch, y, n_in, n_out, ncols, s); break;
        default: return -1;
    }
    return int(hipGetLastError());
}

int strata_hip_mmvq_supported(int ty) { return strata::kernels::native_mmvq_supported(ty) ? 1 : 0; }

int strata_hip_embed(int kind, const void* table, int e, const int32_t* tokens, int n, float* out, void* stream) {
    hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const dim3 grid(n);
    const dim3 block(128);
    switch (kind) {
        case 0: k_embed_f32<<<grid, block, 0, s>>>(static_cast<const float*>(table), e, tokens, n, out); break;
        case 1: k_embed_f16<<<grid, block, 0, s>>>(static_cast<const uint16_t*>(table), e, tokens, n, out); break;
        case 2: k_embed_bf16<<<grid, block, 0, s>>>(static_cast<const uint16_t*>(table), e, tokens, n, out); break;
        case 3: k_embed_q8_0<<<grid, block, 0, s>>>(static_cast<const uint8_t*>(table), e, tokens, n, out); break;
        default: return -1;
    }
    return int(hipGetLastError());
}

int strata_hip_rms_norm(const float* x, const float* w, int n, float eps, float* out, void* stream) {
    k_rms_norm<<<1, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, w, n, eps, out);
    return int(hipGetLastError());
}

int strata_hip_qk_norm_rope(const float* x, const float* gain, int n_head, int hd, int n_rot, float eps, int pos,
                            float theta_scale, const int* sections, float* out, void* stream) {
    k_qk_norm_rope<<<n_head, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, gain, n_head, hd, n_rot, eps, pos,
                                                                            theta_scale, sections, out);
    return int(hipGetLastError());
}

int strata_hip_rope(const float* x, int n_head, int hd, int n_rot, int pos, float theta_scale, int interleaved,
                    float* out, void* stream) {
    k_rope<<<n_head, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, n_head, hd, n_rot, pos, theta_scale,
                                                                    interleaved, out);
    return int(hipGetLastError());
}

int strata_hip_kv_append(const float* k, const float* v, float* kc, float* vc, int nkv, int hd, int pos,
                         void* stream) {
    k_kv_append<<<1, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(k, v, kc, vc, nkv, hd, pos);
    return int(hipGetLastError());
}

int strata_hip_attention(const float* q, const float* kc, const float* vc, const float* gate, int n_pos, int n_head,
                         int nkv, int hd, float* scores, float* out, void* stream) {
    k_attention<<<n_head, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(q, kc, vc, gate, n_pos, n_head, nkv, hd,
                                                                          scores, out);
    return int(hipGetLastError());
}

int strata_hip_gdn_conv(float* state, const float* qkv, const float* w, float* out, int channels, int kernel,
                        void* stream) {
    k_gdn_conv<<<(channels + 255) / 256, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(state, qkv, w, out,
                                                                                          channels, kernel);
    return int(hipGetLastError());
}

int strata_hip_gdn_l2(float* x, int rows, int cols, float eps, void* stream) {
    k_gdn_l2<<<rows, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, cols, eps);
    return int(hipGetLastError());
}

int strata_hip_gdn_scale(float* x, int n, float scale, void* stream) {
    k_gdn_scale<<<(n + 255) / 256, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, n, scale);
    return int(hipGetLastError());
}

int strata_hip_gdn_delta(float* state, const float* q, const float* k, const float* v, const float* g,
                         const float* beta, float* out, int n_v, int n_k, int hd, void* stream) {
    k_gdn_delta<<<n_v, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(state, q, k, v, g, beta, out, n_v, n_k, hd);
    return int(hipGetLastError());
}

int strata_hip_gdn_norm_gate(const float* o, const float* z, const float* norm, float eps, int n_v, int hd,
                             float* out, void* stream) {
    k_gdn_norm_gate<<<n_v, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(o, z, norm, eps, n_v, hd, out);
    return int(hipGetLastError());
}

int strata_hip_split_qgate(const float* qfull, float* q, float* gate, int n_head, int hd, void* stream) {
    k_split_qgate<<<n_head, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(qfull, q, gate, n_head, hd);
    return int(hipGetLastError());
}

int strata_hip_router(const float* logits, int n, int k, int norm, float* probs, int32_t* ids, float* wts,
                      void* stream) {
    k_router<<<1, 1, 0, reinterpret_cast<hipStream_t>(stream)>>>(logits, n, k, norm, probs, ids, wts);
    return int(hipGetLastError());
}

int strata_hip_silu_mul(float* gate, const float* up, int n, void* stream) {
    const int total = (n + 7) / 8 + (n % 8);
    k_silu_mul<<<(total + 127) / 128, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(gate, up, n);
    return int(hipGetLastError());
}

int strata_hip_fill_zero(float* a, int n, void* stream) {
    k_fill_zero<<<(n + 255) / 256, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(a, n);
    return int(hipGetLastError());
}

int strata_hip_add_inplace(float* a, const float* b, int n, void* stream) {
    k_add_inplace<<<(n + 255) / 256, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(a, b, n);
    return int(hipGetLastError());
}

int strata_hip_axpy_weight(float* out, const float* tmp, float w, int n, void* stream) {
    k_axpy_weight<<<(n + 255) / 256, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(out, tmp, w, n);
    return int(hipGetLastError());
}

int strata_hip_argmax(const float* x, int n, int32_t* out, void* stream) {
    k_argmax<<<1, 1, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, n, out);
    return int(hipGetLastError());
}

int strata_hip_quantize_q8_0(const float* x, uint16_t* d, int8_t* qs, int n, void* stream) {
    const int blocks = n / 32;
    k_quantize_q8_0<<<(blocks + 127) / 128, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, d, qs, n);
    return int(hipGetLastError());
}

int strata_hip_quantize_q8_k(const float* x, float* d, int8_t* qs, int n, void* stream) {
    const int blocks = n / 256;
    k_quantize_q8_k<<<(blocks + 127) / 128, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, d, qs, n);
    return int(hipGetLastError());
}

int strata_hip_matvec_q8k(int ty, const uint8_t* w, const float* xd, const int8_t* xq, float* y, int n_in, int n_out,
                          void* stream) {
    k_matvec_q8k_exact<<<(n_out + 127) / 128, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(ty, w, xd, xq, y, n_in,
                                                                                               n_out);
    return int(hipGetLastError());
}

int strata_hip_matvec_q8_0(const uint8_t* w, const uint16_t* xd, const int8_t* xq, float* y, int n_in, int n_out,
                           void* stream) {
    k_matvec_q8_0_exact<<<(n_out + 127) / 128, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(w, xd, xq, y, n_in,
                                                                                               n_out);
    return int(hipGetLastError());
}

int strata_hip_matvec_f32(const float* w, const float* x, float* y, int n_in, int n_out, void* stream) {
    k_matvec_f32_exact<<<(n_out + 127) / 128, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(w, x, y, n_in, n_out);
    return int(hipGetLastError());
}

int strata_hip_matvec_f16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, void* stream) {
    k_matvec_f16_exact<<<(n_out + 127) / 128, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(w, x, y, n_in, n_out);
    return int(hipGetLastError());
}

int strata_hip_matvec_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, void* stream) {
    k_matvec_bf16_exact<<<(n_out + 127) / 128, 128, 0, reinterpret_cast<hipStream_t>(stream)>>>(w, x, y, n_in, n_out);
    return int(hipGetLastError());
}

}  // extern "C"
