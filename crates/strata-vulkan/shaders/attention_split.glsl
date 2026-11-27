#ifdef KV_F16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
#define KV_T float16_t
#define KV4_T f16vec4
#else
#define KV_T float
#define KV4_T vec4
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
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint n_head; uint n_kv; uint hd; uint pos0; float scale; uint T; uint ns_max; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufQ { float q[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufK { KV4_T kc4[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufV { KV_T vc[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufP { float part[]; };
shared float qs[G * HD];
shared float pr[G * 256];
shared float red[G * 256];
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
    float m[G];
    float sum[G];
    float acc[G];
    for (uint g = 0u; g < G; ++g) { m[g] = -3.0e38; sum[g] = 0.0; acc[g] = 0.0; }
    for (uint c0 = lo; c0 < hi; c0 += 256u) {
        float sc[G];
        for (uint g = 0u; g < G; ++g) { sc[g] = 0.0; }
        const bool live = c0 + i < hi;
        if (live) {
            const uint row4 = ((c0 + i) * kvs + kvh * HD) / 4u;
            for (uint d4 = 0u; d4 < HD / 4u; ++d4) {
                const vec4 k = vec4(kc4[row4 + d4]);
                for (uint g = 0u; g < G; ++g) {
                    const uint qb = g * HD + d4 * 4u;
                    sc[g] += qs[qb] * k.x + qs[qb + 1u] * k.y + qs[qb + 2u] * k.z + qs[qb + 3u] * k.w;
                }
            }
        }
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
            const float v = float(vc[(c0 + j) * kvs + kvh * HD + i]);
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
