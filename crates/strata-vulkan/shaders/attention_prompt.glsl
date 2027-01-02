#ifdef KV_F16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
#define KV_T float16_t
#define KV4_T f16vec4
#else
#define KV_T float
#define KV4_T vec4
#endif
// Causal GQA attention for a chunk of T prompt tokens over the f32 KV cache (baseline; the cooperative-matrix version replaces it).
// One workgroup per (query head, token): token t sees cells 0 .. pos0 + t. Cells are visited in chunks of 256: thread i scores cell c0 + i
// (scale * q . k), the chunk's maximum and the online-softmax rescale are workgroup reductions, thread d accumulates output dimension d.
// q/out [T][n_head][hd]; kc/vc [cell][n_kv][hd]; hd <= 256.
// KV_WINDOW (ADR 0068): cells below `staged` are read from kold/vold at their own row (copied there from the host), the
// rest from kc/vc, a ring of `ring` rows. Only the fetch differs: the arithmetic and its order are the same.
layout(local_size_x = 256) in;
#ifdef KV_WINDOW
layout(push_constant) uniform Pc { uint n_head; uint n_kv; uint hd; uint pos0; float scale; uint T; uint staged; uint ring; } pc;
#else
layout(push_constant) uniform Pc { uint n_head; uint n_kv; uint hd; uint pos0; float scale; uint T; } pc;
#endif
layout(set = 0, binding = 0, std430) readonly buffer BufQ { float q[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufK { KV_T kc[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufV { KV_T vc[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufO { float outv[]; };
#ifdef KV_WINDOW
layout(set = 0, binding = 4, std430) readonly buffer BufKOld { KV_T kold[]; };
layout(set = 0, binding = 5, std430) readonly buffer BufVOld { KV_T vold[]; };
#define KV_ROW(c) ((c) < pc.staged ? (c) : (c) % pc.ring)
#define KV_K(c, i) ((c) < pc.staged ? kold[i] : kc[i])
#define KV_V(c, i) ((c) < pc.staged ? vold[i] : vc[i])
#else
#define KV_ROW(c) (c)
#define KV_K(c, i) kc[i]
#define KV_V(c, i) vc[i]
#endif
shared float qs[256];
shared float pr[256];
shared float red[256];
void main() {
    const uint h = gl_WorkGroupID.x;
    const uint tok = gl_WorkGroupID.y;
    const uint i = gl_LocalInvocationID.x;
    const uint kvh = h / (pc.n_head / pc.n_kv);
    const uint ncell = pc.pos0 + tok + 1u;
    const uint qb = (tok * pc.n_head + h) * pc.hd;
    const uint kvs = pc.n_kv * pc.hd;
    qs[i] = i < pc.hd ? q[qb + i] : 0.0;
    barrier();
    float m = -3.0e38;
    float sum = 0.0;
    float acc = 0.0;
    for (uint c0 = 0u; c0 < ncell; c0 += 256u) {
        float sc = -3.0e38;
        if (c0 + i < ncell) {
            const uint row = KV_ROW(c0 + i) * kvs + kvh * pc.hd;
            float a = 0.0;
            for (uint d = 0u; d < pc.hd; ++d) { a += qs[d] * float(KV_K(c0 + i, row + d)); }
            sc = a * pc.scale;
        }
        red[i] = sc;
        barrier();
        for (uint k = 128u; k > 0u; k >>= 1u) {
            if (i < k) { red[i] = max(red[i], red[i + k]); }
            barrier();
        }
        const float mn = max(m, red[0]);
        barrier();
        const float e = (c0 + i < ncell) ? exp(sc - mn) : 0.0;
        pr[i] = e;
        red[i] = e;
        barrier();
        for (uint k = 128u; k > 0u; k >>= 1u) {
            if (i < k) { red[i] += red[i + k]; }
            barrier();
        }
        const float resc = exp(m - mn);
        sum = sum * resc + red[0];
        acc *= resc;
        if (i < pc.hd) {
            const uint n = min(256u, ncell - c0);
            for (uint j = 0u; j < n; ++j) { acc += pr[j] * float(KV_V(c0 + j, KV_ROW(c0 + j) * kvs + kvh * pc.hd + i)); }
        }
        m = mn;
        barrier();
    }
    if (i < pc.hd) { outv[qb + i] = acc / sum; }
}
