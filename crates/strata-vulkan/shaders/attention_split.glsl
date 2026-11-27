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
#else
#ifdef KV_KI8
#define KV4_T i8vec4
#elif !defined(KV_KQ4)
#define KV4_T vec4
#endif
#ifdef KV_VI8
#define KV_T int8_t
#elif !defined(KV_VQ4)
#define KV_T float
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
#define SPLIT 512u
#define G 6u
#define HD 256u
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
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
layout(set = 0, binding = 2, std430) readonly buffer BufV { KV_T vc[]; };
#endif
layout(set = 0, binding = 3, std430) writeonly buffer BufP { float part[]; };
#ifdef KV_SC
layout(set = 0, binding = 4, std430) readonly buffer BufKS { float ks[]; };
layout(set = 0, binding = 5, std430) readonly buffer BufVS { float vs[]; };
#endif
shared float qs[G * HD];
shared float pr[G * 256];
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
    float acc[G];
    for (uint g = 0u; g < G; ++g) { m[g] = -3.0e38; sum[g] = 0.0; acc[g] = 0.0; }
    for (uint c0 = lo; c0 < hi; c0 += 256u) {
        for (uint jj = 0u; jj < 32u; ++jj) {
            const uint cl = sg + 8u * jj;
            const uint cell = c0 + cl;
            float p[G];
            for (uint g = 0u; g < G; ++g) { p[g] = 0.0; }
            if (cell < hi) {
#ifdef KV_KQ4
                const uint kw = kcw[(cell * pc.n_kv + kvh) * 32u + lane];
                const vec4 k0 = vec4(float(kw & 15u) - 8.0, float((kw >> 4u) & 15u) - 8.0, float((kw >> 8u) & 15u) - 8.0, float((kw >> 12u) & 15u) - 8.0);
                const vec4 k1 = vec4(float((kw >> 16u) & 15u) - 8.0, float((kw >> 20u) & 15u) - 8.0, float((kw >> 24u) & 15u) - 8.0, float(kw >> 28u) - 8.0);
#else
                const uint row4 = (cell * kvs + kvh * HD) / 4u + lane * 2u;
                const vec4 k0 = vec4(kc4[row4]);
                const vec4 k1 = vec4(kc4[row4 + 1u]);
#endif
                for (uint g = 0u; g < G; ++g) {
                    const uint b = g * 8u;
                    p[g] = qr[b] * k0.x + qr[b + 1u] * k0.y + qr[b + 2u] * k0.z + qr[b + 3u] * k0.w
                         + qr[b + 4u] * k1.x + qr[b + 5u] * k1.y + qr[b + 6u] * k1.z + qr[b + 7u] * k1.w;
                }
            }
            for (uint g = 0u; g < G; ++g) { p[g] = subgroupAdd(p[g]); }
#ifdef KV_SC
            // the row's scale applies to the whole dot product
            const float kscale = cell < hi ? ks[cell * pc.n_kv + kvh] : 0.0;
            for (uint g = 0u; g < G; ++g) { p[g] *= kscale; }
#endif
            if (lane == 0u) { for (uint g = 0u; g < G; ++g) { ssc[g * 256u + cl] = p[g]; } }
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
        for (uint g = 0u; g < G; ++g) {
            const float e = live ? exp(sc[g] * pc.scale - mn[g]) : 0.0;
            pr[g * 256u + i] = e;
            red[g * 256u + i] = e;
        }
        barrier();
        for (uint k = 128u; k > 0u; k >>= 1u) {
            if (i < k) { for (uint g = 0u; g < G; ++g) { red[g * 256u + i] += red[g * 256u + i + k]; } }
            barrier();
        }
        for (uint g = 0u; g < G; ++g) {
            const float resc = exp(m[g] - mn[g]);
            sum[g] = sum[g] * resc + red[g * 256u];
            acc[g] *= resc;
        }
        const uint n = min(256u, hi - c0);
        for (uint j = 0u; j < n; ++j) {
#ifdef KV_VQ4
            const uint vw = vcw[((c0 + j) * pc.n_kv + kvh) * 32u + (i >> 3u)];
            const float v = (float((vw >> (4u * (i & 7u))) & 15u) - 8.0) * vs[(c0 + j) * pc.n_kv + kvh];
#elif defined(KV_VI8)
            const float v = float(vc[(c0 + j) * kvs + kvh * HD + i]) * vs[(c0 + j) * pc.n_kv + kvh];
#else
            const float v = float(vc[(c0 + j) * kvs + kvh * HD + i]);
#endif
            for (uint g = 0u; g < G; ++g) { acc[g] += pr[g * 256u + j] * v; }
        }
        for (uint g = 0u; g < G; ++g) { m[g] = mn[g]; }
        barrier();
    }
    for (uint g = 0u; g < G; ++g) {
        const uint pb = ((tok * pc.n_head + kvh * G + g) * pc.ns_max + s) * (2u + HD);
        if (i == 0u) { part[pb] = m[g]; part[pb + 1u] = sum[g]; }
        part[pb + 2u + i] = acc[g];
    }
}
