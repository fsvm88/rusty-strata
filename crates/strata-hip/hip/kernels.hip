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
        const uint32_t mm = (m << 1) & 0x3FFu;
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
                               float theta_scale, float* out) {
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
        const float c = cosf(theta);
        const float sn = sinf(theta);
        const float x0 = tmp[p];
        const float x1 = tmp[p + half];
        dst[p] = fmaf(x0, c, -fmul(x1, sn));
        dst[p + half] = fmaf(x0, sn, fmul(x1, c));
    }
    for (int i = n_rot + t; i < hd; i += blockDim.x) {
        dst[i] = tmp[i];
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

// Decode attention: block h computes head h's scores (thread 0) then one output dimension per thread; the cell order
// and dot order are the CPU's.
__global__ void k_attention(const float* q, const float* kc, const float* vc, int n_pos, int n_head, int nkv, int hd,
                            float* scores, float* out) {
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
        out[size_t(h) * size_t(hd) + size_t(d)] = dot_f32_order_strided(col, nkv * hd, sc, n_pos);
    }
}

// Router: softmax over n logits, the k largest (lower index on ties), normalised to sum one with the CPU's floor.
__global__ void k_router(const float* logits, int n, int k, float* probs, int32_t* ids, float* wts) {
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
            wts[s] = __fdiv_rn(sel[s], d);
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

int strata_hip_qk_norm_rope(const float* x, const float* gain, int n_head, int hd, float eps, int pos,
                            float theta_scale, float* out, void* stream) {
    k_qk_norm_rope<<<n_head, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, gain, n_head, hd, hd, eps, pos,
                                                                            theta_scale, out);
    return int(hipGetLastError());
}

int strata_hip_kv_append(const float* k, const float* v, float* kc, float* vc, int nkv, int hd, int pos,
                         void* stream) {
    k_kv_append<<<1, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(k, v, kc, vc, nkv, hd, pos);
    return int(hipGetLastError());
}

int strata_hip_attention(const float* q, const float* kc, const float* vc, int n_pos, int n_head, int nkv, int hd,
                         float* scores, float* out, void* stream) {
    k_attention<<<n_head, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(q, kc, vc, n_pos, n_head, nkv, hd,
                                                                          scores, out);
    return int(hipGetLastError());
}

int strata_hip_router(const float* logits, int n, int k, float* probs, int32_t* ids, float* wts, void* stream) {
    k_router<<<1, 1, 0, reinterpret_cast<hipStream_t>(stream)>>>(logits, n, k, probs, ids, wts);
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
