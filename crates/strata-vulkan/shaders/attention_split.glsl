// Per-side cell formats: KV_KQ4/KV_VQ4 4-bit (offset binary: nibble n of a 32-bit word is element n of its 8, value = (nibble - 8) * scale, a row
// of 256 is 32 words), KV_KI8/KV_VI8 int8; both quantised kinds carry one f32 scale per (cell, KV head) row in the scale bindings (KV_SC).
// KV_Q4: 4-bit K and V; KV_I8: int8 K and V; KV_K8V4: int8 K, 4-bit V (the reference engine's `K8V4`).
#if defined(KV_K8V4)
#define KV_KI8
#define KV_VQ4
#define KV_SC
#elif defined(KV_Q4)
#define KV_KQ4
#define KV_VQ4
#define KV_SC
#elif defined(KV_I8)
#define KV_KI8
#define KV_VI8
#define KV_SC
#endif
#if defined(KV_KI8) || defined(KV_VI8)
#extension GL_EXT_shader_8bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#endif
#ifdef KV_F16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
#define KV_T float16_t
#define KV4_T f16vec4
#define V4_T f16vec4
#else
#ifdef KV_KI8
#define KV4_T i8vec4
#elif !defined(KV_KQ4)
#define KV4_T vec4
#endif
#ifdef KV_VI8
#define KV_T int8_t
#define V4_T i8vec4
#elif !defined(KV_VQ4)
#define KV_T float
#define V4_T vec4
#endif
#endif
// Split-KV causal GQA attention for a few query rows (one decode token or a verify window), head size 256 and 6 query heads per KV head:
// one workgroup per (KV head, row, split of SPLIT cells) handles the whole group of 6 query heads, so every K and V cell is read once for
// all six and a deep cache keeps the GPU busy; attention_merge.comp combines the splits. Row t sees cells 0 .. pos0 + t, split s covers
// cells [s * SPLIT, (s + 1) * SPLIT) of them; a split past the row's cells writes an empty partial. A row's result depends on its own cell
// count only (never on the other rows), so a window row equals the single step.
// Thread i scores cell c0 + i against the six queries (K read as 4-wide vectors), the chunk's per-query maximum and sum are workgroup
// reductions, thread d accumulates output dimension d of all six queries (V reads are coalesced across d).
// part [(row * n_head + h) * ns_max + s][2 + hd] = (max, sum of exp, acc[hd]); q [T][n_head][hd]; kc/vc [cell][n_kv][hd].
// the packed V formats (4-bit, int8): a thread owns 8 dims of every query (one 32-bit word of nibbles or two int8 vec4) with eight groups walking
// the cells, so a q4 row is read as whole words and each thread issues half the loads and multiply-adds per cell
#if defined(KV_VQ4) || defined(KV_VI8)
#define VW8
#endif
#ifndef UK
#define UK 4u
#endif
#ifndef UV
#define UV 4u
#endif
#define SPLIT 512u
#define G 6u
#define HD 256u
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_KHR_shader_subgroup_shuffle : enable
#extension GL_EXT_control_flow_attributes : enable
// The scores: a subgroup of 32 lanes takes one cell at a time (eight cells in flight per workgroup), lane l reading dims 8l..8l+7 of the
// K row, so a row is one contiguous read; the lanes' partial dot products are summed with subgroupAdd (the pipeline needs subgroup size 32).
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint n_head; uint n_kv; uint hd; uint pos0; float scale; uint T; uint ns_max; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufQ { float q[]; };
#ifdef KV_KQ4
layout(set = 0, binding = 1, std430) readonly buffer BufK { uint kcw[]; };
#else
layout(set = 0, binding = 1, std430) readonly buffer BufK { KV4_T kc4[]; };
#endif
#ifdef KV_VQ4
layout(set = 0, binding = 2, std430) readonly buffer BufV { uint vcw[]; };
#else
layout(set = 0, binding = 2, std430) readonly buffer BufV { V4_T vc4[]; };
#endif
layout(set = 0, binding = 3, std430) writeonly buffer BufP { float part[]; };
#ifdef KV_SC
layout(set = 0, binding = 4, std430) readonly buffer BufKS { float ks[]; };
layout(set = 0, binding = 5, std430) readonly buffer BufVS { float vs[]; };
#endif
shared float qs[G * HD];
// the chunk's probabilities by cell: queries 0..3 in prA, 4..5 in prB (two vec4 reads per cell in the V phase instead of six scalar ones)
shared vec4 prA[256];
shared vec4 prB[256];
#ifdef KV_SC
// the chunk's row scales, one global load per thread per chunk instead of one per lane per cell
shared float kss[256];
shared float vss[256];
#endif
shared float red[G * 256];
shared float ssc[G * 256];
void main() {
    const uint kvh = gl_WorkGroupID.x;
    const uint tok = gl_WorkGroupID.y;
    const uint s = gl_WorkGroupID.z;
    const uint i = gl_LocalInvocationID.x;
    const uint ncell = pc.pos0 + tok + 1u;
    const uint lo = s * SPLIT;
    // partial of query head kvh * G + g
    if (lo >= ncell) {
        if (i < G) {
            const uint pb = ((tok * pc.n_head + kvh * G + i) * pc.ns_max + s) * (2u + HD);
            part[pb] = -3.0e38;
            part[pb + 1u] = 0.0;
        }
        return;
    }
    const uint hi = min(lo + SPLIT, ncell);
    const uint kvs = pc.n_kv * HD;
    for (uint g = 0u; g < G; ++g) { qs[g * HD + i] = q[(tok * pc.n_head + kvh * G + g) * HD + i]; }
    barrier();
    const uint sg = i >> 5u;
    const uint lane = i & 31u;
    // this lane's 8 dims of each of the six queries
    float qr[G * 8u];
    for (uint g = 0u; g < G; ++g) { for (uint e = 0u; e < 8u; ++e) { qr[g * 8u + e] = qs[g * HD + lane * 8u + e]; } }
    float m[G];
    float sum[G];
    // the V phase: thread i owns dims 4 * d4 .. 4 * d4 + 3 of every query for the cells of its group cg (cells cg, cg + 4, ...); the four groups'
    // partials are summed at the end (they share every rescale factor)
#ifdef VW8
    const uint d8 = i & 31u;
    const uint cg = i >> 5u;
    vec4 acc[G];
    vec4 acc2[G];
    for (uint g = 0u; g < G; ++g) { m[g] = -3.0e38; sum[g] = 0.0; acc[g] = vec4(0.0); acc2[g] = vec4(0.0); }
#else
    const uint d4 = i & 63u;
    const uint cg = i >> 6u;
    vec4 acc[G];
    for (uint g = 0u; g < G; ++g) { m[g] = -3.0e38; sum[g] = 0.0; acc[g] = vec4(0.0); }
#endif
    for (uint c0 = lo; c0 < hi; c0 += 256u) {
#ifdef KV_SC
        {
            const bool in_range = c0 + i < hi;
            kss[i] = in_range ? ks[(c0 + i) * pc.n_kv + kvh] : 0.0;
            vss[i] = in_range ? vs[(c0 + i) * pc.n_kv + kvh] : 0.0;
        }
        barrier();
#endif
        for (uint jj = 0u; jj < 32u; jj += UK) {
            // four cells per step: all four K rows are requested before the first is used
#ifdef KV_KQ4
            uint kw[UK];
#else
            vec4 ka[UK];
            vec4 kb[UK];
#endif
            [[unroll]] for (uint u = 0u; u < UK; ++u) {
                const uint cell = c0 + sg + 8u * (jj + u);
#ifdef KV_KQ4
                kw[u] = cell < hi ? kcw[(cell * pc.n_kv + kvh) * 32u + lane] : 0x88888888u;
#else
                ka[u] = vec4(0.0);
                kb[u] = vec4(0.0);
                if (cell < hi) {
                    const uint row4 = (cell * kvs + kvh * HD) / 4u + lane * 2u;
                    ka[u] = vec4(kc4[row4]);
                    kb[u] = vec4(kc4[row4 + 1u]);
                }
#endif
            }
            [[unroll]] for (uint u = 0u; u < UK; ++u) {
                const uint cl = sg + 8u * (jj + u);
                const uint cell = c0 + cl;
#ifdef KV_KQ4
                const vec4 k0 = vec4(float(kw[u] & 15u) - 8.0, float((kw[u] >> 4u) & 15u) - 8.0, float((kw[u] >> 8u) & 15u) - 8.0, float((kw[u] >> 12u) & 15u) - 8.0);
                const vec4 k1 = vec4(float((kw[u] >> 16u) & 15u) - 8.0, float((kw[u] >> 20u) & 15u) - 8.0, float((kw[u] >> 24u) & 15u) - 8.0, float(kw[u] >> 28u) - 8.0);
#else
                const vec4 k0 = ka[u];
                const vec4 k1 = kb[u];
#endif
                float p[G];
                for (uint g = 0u; g < G; ++g) {
                    const uint b = g * 8u;
                    p[g] = qr[b] * k0.x + qr[b + 1u] * k0.y + qr[b + 2u] * k0.z + qr[b + 3u] * k0.w
                         + qr[b + 4u] * k1.x + qr[b + 5u] * k1.y + qr[b + 6u] * k1.z + qr[b + 7u] * k1.w;
                }
#ifdef KV_SC
                // The scaled caches (int8, q4, k8v4; f16 and f32 keep `subgroupAdd`, which their lighter dequantisation leaves cheaper: -0.4% with the
                // butterfly) sum the six partial dot products over the 32 lanes by a butterfly reduce-scatter instead of six full reductions: each of the
                // five steps pairs lanes across one lane bit, swaps the half of the values the partner will own and adds, so the values a lane carries
                // go 8 -> 4 -> 2 -> 1 and the shuffles are 4 + 2 + 1 + 1 + 1 (a full `subgroupAdd` each is about 5 per query). Slots 6 and 7 are zero.
                // Lane l ends with the sum of slot (bit4 * 4 + bit3 * 2 + bit2) over all lanes; the lanes with bits 1..0 clear write it.
                float v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3], v4 = p[4], v5 = p[5], v6 = 0.0, v7 = 0.0;
                const bool b4 = (lane & 16u) != 0u, b3 = (lane & 8u) != 0u, b2 = (lane & 4u) != 0u;
                float w0 = (b4 ? v4 : v0) + subgroupShuffleXor(b4 ? v0 : v4, 16u);
                float w1 = (b4 ? v5 : v1) + subgroupShuffleXor(b4 ? v1 : v5, 16u);
                float w2 = (b4 ? v6 : v2) + subgroupShuffleXor(b4 ? v2 : v6, 16u);
                float w3 = (b4 ? v7 : v3) + subgroupShuffleXor(b4 ? v3 : v7, 16u);
                float x0 = (b3 ? w2 : w0) + subgroupShuffleXor(b3 ? w0 : w2, 8u);
                float x1 = (b3 ? w3 : w1) + subgroupShuffleXor(b3 ? w1 : w3, 8u);
                float y = (b2 ? x1 : x0) + subgroupShuffleXor(b2 ? x0 : x1, 4u);
                y += subgroupShuffleXor(y, 2u);
                y += subgroupShuffleXor(y, 1u);
                // the row's scale applies to the whole dot product
                y *= kss[cl];
                const uint slot = (b4 ? 4u : 0u) + (b3 ? 2u : 0u) + (b2 ? 1u : 0u);
                if ((lane & 3u) == 0u && slot < G) { ssc[slot * 256u + cl] = y; }
#else
                for (uint g = 0u; g < G; ++g) { p[g] = subgroupAdd(p[g]); }
                if (lane == 0u) { for (uint g = 0u; g < G; ++g) { ssc[g * 256u + cl] = p[g]; } }
#endif
            }
        }
        barrier();
        float sc[G];
        const bool live = c0 + i < hi;
        for (uint g = 0u; g < G; ++g) { sc[g] = ssc[g * 256u + i]; }
        for (uint g = 0u; g < G; ++g) { red[g * 256u + i] = live ? sc[g] * pc.scale : -3.0e38; }
        barrier();
        for (uint k = 128u; k > 0u; k >>= 1u) {
            if (i < k) { for (uint g = 0u; g < G; ++g) { red[g * 256u + i] = max(red[g * 256u + i], red[g * 256u + i + k]); } }
            barrier();
        }
        float mn[G];
        for (uint g = 0u; g < G; ++g) { mn[g] = max(m[g], red[g * 256u]); }
        barrier();
        float ev[G];
        for (uint g = 0u; g < G; ++g) {
            ev[g] = live ? exp(sc[g] * pc.scale - mn[g]) : 0.0;
            red[g * 256u + i] = ev[g];
        }
        prA[i] = vec4(ev[0], ev[1], ev[2], ev[3]);
        prB[i] = vec4(ev[4], ev[5], 0.0, 0.0);
        barrier();
        for (uint k = 128u; k > 0u; k >>= 1u) {
            if (i < k) { for (uint g = 0u; g < G; ++g) { red[g * 256u + i] += red[g * 256u + i + k]; } }
            barrier();
        }
        for (uint g = 0u; g < G; ++g) {
            const float resc = exp(m[g] - mn[g]);
            sum[g] = sum[g] * resc + red[g * 256u];
            acc[g] *= resc;
#ifdef VW8
            acc2[g] *= resc;
#endif
        }
        const uint n = min(256u, hi - c0);
        // four cells per thread per step, the loads issued before any is used (a lane reads 8 bytes of f16; the old one-value loop moved
        // about 250 GB/s of the card's 640)
#ifdef VW8
        for (uint j0 = cg; j0 < n; j0 += 8u * UV) {
            vec4 v[UV];
            vec4 w[UV];
            [[unroll]] for (uint u = 0u; u < UV; ++u) {
                const uint j = j0 + 8u * u;
                v[u] = vec4(0.0);
                w[u] = vec4(0.0);
                if (j < n) {
                    const uint cell = c0 + j;
#ifdef KV_VQ4
                    const uint vw = vcw[(cell * pc.n_kv + kvh) * 32u + d8];
                    v[u] = vec4(float(vw & 15u) - 8.0, float((vw >> 4u) & 15u) - 8.0, float((vw >> 8u) & 15u) - 8.0, float((vw >> 12u) & 15u) - 8.0) * vss[j];
                    w[u] = vec4(float((vw >> 16u) & 15u) - 8.0, float((vw >> 20u) & 15u) - 8.0, float((vw >> 24u) & 15u) - 8.0, float(vw >> 28u) - 8.0) * vss[j];
#else
                    const uint r4 = (cell * kvs + kvh * HD) / 4u + 2u * d8;
                    v[u] = vec4(vc4[r4]) * vss[j];
                    w[u] = vec4(vc4[r4 + 1u]) * vss[j];
#endif
                }
            }
            [[unroll]] for (uint u = 0u; u < UV; ++u) {
                const uint j = j0 + 8u * u;
                if (j < n) {
                    const vec4 pa = prA[j];
                    const vec4 pb = prB[j];
                    acc[0] += pa.x * v[u]; acc[1] += pa.y * v[u]; acc[2] += pa.z * v[u]; acc[3] += pa.w * v[u];
                    acc[4] += pb.x * v[u]; acc[5] += pb.y * v[u];
                    acc2[0] += pa.x * w[u]; acc2[1] += pa.y * w[u]; acc2[2] += pa.z * w[u]; acc2[3] += pa.w * w[u];
                    acc2[4] += pb.x * w[u]; acc2[5] += pb.y * w[u];
                }
            }
        }
#else
        for (uint j0 = cg; j0 < n; j0 += 4u * UV) {
            vec4 v[UV];
            [[unroll]] for (uint u = 0u; u < UV; ++u) {
                const uint j = j0 + 4u * u;
                v[u] = vec4(0.0);
                if (j < n) {
                    const uint cell = c0 + j;
#ifdef KV_VQ4
                    const uint vw = vcw[(cell * pc.n_kv + kvh) * 32u + (d4 >> 1u)] >> ((d4 & 1u) * 16u);
                    v[u] = vec4(float(vw & 15u) - 8.0, float((vw >> 4u) & 15u) - 8.0, float((vw >> 8u) & 15u) - 8.0, float((vw >> 12u) & 15u) - 8.0)
                         * vss[j];
#elif defined(KV_VI8)
                    v[u] = vec4(vc4[(cell * kvs + kvh * HD) / 4u + d4]) * vss[j];
#else
                    v[u] = vec4(vc4[(cell * kvs + kvh * HD) / 4u + d4]);
#endif
                }
            }
            [[unroll]] for (uint u = 0u; u < UV; ++u) {
                const uint j = j0 + 4u * u;
                if (j < n) {
                    const vec4 pa = prA[j];
                    const vec4 pb = prB[j];
                    acc[0] += pa.x * v[u]; acc[1] += pa.y * v[u]; acc[2] += pa.z * v[u]; acc[3] += pa.w * v[u];
                    acc[4] += pb.x * v[u]; acc[5] += pb.y * v[u];
                }
            }
        }
#endif
        for (uint g = 0u; g < G; ++g) { m[g] = mn[g]; }
        barrier();
    }
#ifdef VW8
    // the groups 1..7 hand their partials to group 0 through the (now free) query array, one group per round
    barrier();
    for (uint r = 1u; r < 8u; ++r) {
        if (cg == r) {
            for (uint g = 0u; g < G; ++g) {
                for (uint e = 0u; e < 4u; ++e) { qs[g * 256u + d8 * 8u + e] = acc[g][e]; qs[g * 256u + d8 * 8u + 4u + e] = acc2[g][e]; }
            }
        }
        barrier();
        if (cg == 0u) {
            for (uint g = 0u; g < G; ++g) {
                for (uint e = 0u; e < 4u; ++e) { acc[g][e] += qs[g * 256u + d8 * 8u + e]; acc2[g][e] += qs[g * 256u + d8 * 8u + 4u + e]; }
            }
        }
        barrier();
    }
    if (cg == 0u) {
        for (uint g = 0u; g < G; ++g) {
            const uint pb = ((tok * pc.n_head + kvh * G + g) * pc.ns_max + s) * (2u + HD);
            if (d8 == 0u) { part[pb] = m[g]; part[pb + 1u] = sum[g]; }
            for (uint e = 0u; e < 4u; ++e) {
                part[pb + 2u + d8 * 8u + e] = acc[g][e];
                part[pb + 2u + d8 * 8u + 4u + e] = acc2[g][e];
            }
        }
    }
#else
    // the groups 1..3 hand their partials to group 0 through the (now free) shared arrays, then group 0 writes the sum
    barrier();
    if (cg == 1u) { for (uint g = 0u; g < G; ++g) { qs[g * 256u + d4 * 4u] = acc[g].x; qs[g * 256u + d4 * 4u + 1u] = acc[g].y; qs[g * 256u + d4 * 4u + 2u] = acc[g].z; qs[g * 256u + d4 * 4u + 3u] = acc[g].w; } }
    if (cg == 2u) { for (uint g = 0u; g < G; ++g) { red[g * 256u + d4 * 4u] = acc[g].x; red[g * 256u + d4 * 4u + 1u] = acc[g].y; red[g * 256u + d4 * 4u + 2u] = acc[g].z; red[g * 256u + d4 * 4u + 3u] = acc[g].w; } }
    if (cg == 3u) { for (uint g = 0u; g < G; ++g) { ssc[g * 256u + d4 * 4u] = acc[g].x; ssc[g * 256u + d4 * 4u + 1u] = acc[g].y; ssc[g * 256u + d4 * 4u + 2u] = acc[g].z; ssc[g * 256u + d4 * 4u + 3u] = acc[g].w; } }
    barrier();
    if (cg == 0u) {
        for (uint g = 0u; g < G; ++g) {
            const uint pb = ((tok * pc.n_head + kvh * G + g) * pc.ns_max + s) * (2u + HD);
            if (d4 == 0u) { part[pb] = m[g]; part[pb + 1u] = sum[g]; }
            for (uint e = 0u; e < 4u; ++e) {
                const uint d = d4 * 4u + e;
                part[pb + 2u + d] = acc[g][e] + qs[g * 256u + d] + red[g * 256u + d] + ssc[g * 256u + d];
            }
        }
    }
#endif
}
