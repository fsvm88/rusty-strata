// `hadamard.comp` followed by `quant_q8.comp` in one dispatch, for the decode path (one token or a short window): after the butterfly the
// workgroup quantises its block's 32-value units straight from shared memory, so the separate quantisation dispatch (and its barrier) disappears. Same arithmetic as the two kernels, so xq and xmeta are bit-identical to
// theirs (`tests/kernels.rs`). The f32 transform output is still written (binding 4): the f32 alpha/beta and gate matvecs read it. One workgroup per (block, row); block a multiple of 32.
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_shuffle : enable
#extension GL_KHR_shader_subgroup_shuffle_relative : enable
layout(local_size_x = 256) in;
#ifdef NORM
// NORM: `rmsnorm.comp` runs first, over the whole row, in this same dispatch: every workgroup of a row recomputes the sum of squares in
// the norm kernel's own order (256 lanes, strided, a halving tree), so the scale is bit-identical; workgroup 0 of the row also writes the
// normed row (`xn`, read by the f32 alpha/beta matvecs). The Hadamard input is then ((x * s) * g) * signs.
layout(push_constant) uniform Pc { uint width; uint block; uint rows; uint mode; uint hd; uint nk; uint rep; float scale; float eps; } pc;
#else
layout(push_constant) uniform Pc { uint width; uint block; uint rows; uint mode; uint hd; uint nk; uint rep; float scale; } pc;
#endif
layout(set = 0, binding = 0, std430) readonly buffer BufX { float x[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufS { float signs[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufQ { uint xq[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufM { vec2 meta[]; };
layout(set = 0, binding = 4, std430) writeonly buffer BufY { float y[]; };
#ifdef NORM
layout(set = 0, binding = 5, std430) readonly buffer BufG { float g[]; };
layout(set = 0, binding = 6, std430) writeonly buffer BufN { float xn[]; };
shared float red[256];
#ifdef ADD
// ADD: the row is the sum of two buffers (`add.comp`'s `a + b`, bit for bit), formed on the fly; workgroup 0 of the row also writes it
// to `hsum` for the residual stream.
layout(set = 0, binding = 7, std430) readonly buffer BufB { float xb[]; };
layout(set = 0, binding = 8, std430) writeonly buffer BufH { float hsum[]; };
#define XV(idx) (x[idx] + xb[idx])
#else
#define XV(idx) x[idx]
#endif
#endif
#ifdef SILU
// SILU: the row is `silu(x) * u` (`silu_mul.comp`'s expression, bit for bit) formed on the fly: the down projection's activation.
layout(set = 0, binding = 5, std430) readonly buffer BufU { float u[]; };
#define XV(idx) ((x[idx] / (1.0 + exp(-x[idx]))) * u[idx])
#endif
#ifndef XV
#define XV(idx) x[idx]
#endif
shared float sh[4096];
shared vec4 sv[3][256];
void main() {
    const uint t = gl_LocalInvocationID.x;
    const uint blk = pc.block;
    const uint row = gl_WorkGroupID.y;
    const uint base = gl_WorkGroupID.x * blk;
#ifdef NORM
    float ss = 0.0;
    for (uint i = t; i < pc.width; i += 256u) { const float xv = XV(row * pc.width + i); ss += xv * xv; }
    red[t] = ss;
    barrier();
    // the halving tree of `rmsnorm.comp` (red[t] += red[t + k]); its last five levels run inside the first subgroup, where a
    // shuffle down by k hands lane t the value red[t + k] held at that level, so the sums are the same
    for (uint k = 128u; k >= 32u; k >>= 1u) {
        if (t < k) { red[t] += red[t + k]; }
        barrier();
    }
    if (t < 32u) {
        float a = red[t];
        for (uint k = 16u; k > 0u; k >>= 1u) { a += subgroupShuffleDown(a, k); }
        if (t == 0u) { red[0] = a; }
    }
    barrier();
    const float nscale = 1.0 / sqrt(red[0] / float(pc.width) + pc.eps);
    if (gl_WorkGroupID.x == 0u) {
        for (uint i = t; i < pc.width; i += 256u) {
            xn[row * pc.width + i] = (XV(row * pc.width + i) * nscale) * g[i];
#ifdef ADD
            hsum[row * pc.width + i] = XV(row * pc.width + i);
#endif
        }
    }
#endif
    if (blk >= 128u && blk <= 1024u) {
        // A block of 128..1024 columns in blk/4 lanes (four consecutive columns each): the butterfly's first two steps in registers, the
        // next five by lane exchange inside a subgroup, the rest through shared memory, then the quantisation of each 32-value unit by
        // the eight lanes that hold it. Same operations in the same order as the shared-memory path below (`a + c` for the lower index,
        // `a - c` for the upper), so the results are bit-identical.
        const uint nl = blk / 4u;
        vec4 v = vec4(0.0);
        if (t < nl) {
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = base + 4u * t + j;
                uint src = c;
                if (pc.hd != 0u) {
                    const uint g = c / pc.hd; const uint w = c % pc.hd;
                    const uint r = g % pc.rep; const uint k = g / pc.rep;
                    src = pc.hd * (k + pc.nk * r) + w;
                }
#ifdef NORM
                float f = (XV(row * pc.width + src) * nscale) * g[src];
#else
                float f = XV(row * pc.width + src);
#endif
                if ((pc.mode & 1u) != 0u) { f = f * signs[c]; }
                v[j] = f;
            }
            v = vec4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
            v = vec4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        }
        for (uint s = 0u; s < 5u; ++s) {
            const vec4 o = vec4(subgroupShuffleXor(v.x, 1u << s), subgroupShuffleXor(v.y, 1u << s),
                                subgroupShuffleXor(v.z, 1u << s), subgroupShuffleXor(v.w, 1u << s));
            v = ((t >> s) & 1u) == 0u ? v + o : o - v;
        }
        for (uint s = 5u; (1u << s) < nl; ++s) {
            // one buffer per step: no barrier is needed before it is written again
            sv[s - 5u][t] = v;
            barrier();
            const vec4 o = sv[s - 5u][t ^ (1u << s)];
            v = ((t >> s) & 1u) == 0u ? v + o : o - v;
        }
        if (t < nl) {
            vec4 f = v * pc.scale;
            if ((pc.mode & 2u) != 0u) {
                f = vec4(f.x * signs[base + 4u * t], f.y * signs[base + 4u * t + 1u], f.z * signs[base + 4u * t + 2u], f.w * signs[base + 4u * t + 3u]);
            }
            const uint yb = row * pc.width + base + 4u * t;
            y[yb] = f.x; y[yb + 1u] = f.y; y[yb + 2u] = f.z; y[yb + 3u] = f.w;
            float m = max(max(abs(f.x), abs(f.y)), max(abs(f.z), abs(f.w)));
            m = max(m, subgroupShuffleXor(m, 1u)); m = max(m, subgroupShuffleXor(m, 2u)); m = max(m, subgroupShuffleXor(m, 4u));
            const float d = m / 127.0;
            const float inv = m > 0.0 ? 127.0 / m : 0.0;
            const ivec4 q = clamp(ivec4(round(f * inv)), ivec4(-127), ivec4(127));
            int sum = q.x + q.y + q.z + q.w;
            sum += subgroupShuffleXor(sum, 1u); sum += subgroupShuffleXor(sum, 2u); sum += subgroupShuffleXor(sum, 4u);
            const uint unit = (row * pc.width + base) / 32u + (t >> 3);
            xq[unit * 8u + (t & 7u)] = (uint(q.x) & 0xFFu) | ((uint(q.y) & 0xFFu) << 8u) | ((uint(q.z) & 0xFFu) << 16u) | ((uint(q.w) & 0xFFu) << 24u);
            if ((t & 7u) == 0u) { meta[unit] = vec2(d, float(sum)); }
        }
        return;
    }
    for (uint e = t; e < blk; e += 256u) {
        const uint c = base + e;
        uint src = c;
        if (pc.hd != 0u) {
            const uint g = c / pc.hd; const uint w = c % pc.hd;
            const uint r = g % pc.rep; const uint k = g / pc.rep;
            src = pc.hd * (k + pc.nk * r) + w;
        }
#ifdef NORM
        float v = (XV(row * pc.width + src) * nscale) * g[src];
#else
        float v = XV(row * pc.width + src);
#endif
        if ((pc.mode & 1u) != 0u) { v = v * signs[c]; }
        sh[e] = v;
    }
    barrier();
    for (uint len = 1u; len < blk; len *= 2u) {
        for (uint pair = t; pair < blk / 2u; pair += 256u) {
            const uint i = (pair / len) * (2u * len) + (pair % len);
            const float a = sh[i]; const float c = sh[i + len];
            sh[i] = a + c; sh[i + len] = a - c;
        }
        barrier();
    }
    const uint unitBase = (row * pc.width + base) / 32u;
    for (uint lu = t; lu < blk / 32u; lu += 256u) {
        vec4 v[8];
        float m = 0.0;
        for (uint i = 0u; i < 8u; ++i) {
            vec4 f;
            for (uint j = 0u; j < 4u; ++j) {
                const uint e = lu * 32u + i * 4u + j;
                float a = sh[e] * pc.scale;
                if ((pc.mode & 2u) != 0u) { a = a * signs[base + e]; }
                f[j] = a;
                y[row * pc.width + base + e] = a;
            }
            v[i] = f;
            m = max(m, max(max(abs(f.x), abs(f.y)), max(abs(f.z), abs(f.w))));
        }
        const float d = m / 127.0;
        const float inv = m > 0.0 ? 127.0 / m : 0.0;
        int sum = 0;
        for (uint i = 0u; i < 8u; ++i) {
            const ivec4 q = clamp(ivec4(round(v[i] * inv)), ivec4(-127), ivec4(127));
            sum += q.x + q.y + q.z + q.w;
            xq[(unitBase + lu) * 8u + i] = (uint(q.x) & 0xFFu) | ((uint(q.y) & 0xFFu) << 8u) | ((uint(q.z) & 0xFFu) << 16u) | ((uint(q.w) & 0xFFu) << 24u);
        }
        meta[unitBase + lu] = vec2(d, float(sum));
    }
}
