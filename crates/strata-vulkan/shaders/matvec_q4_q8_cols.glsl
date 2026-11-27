#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : enable
// `matvec_q4_q8.comp` for a block of tokens: one subgroup owns a weight row and walks the tokens (at most MAXT, set by the includer) inside the workgroup, so every
// weight block is read once, not once per token. Per (row, token) the sum runs in the same order as the one-token kernel (blocks strided by
// lane, then a subgroup add), so the results are bit-identical.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint n; uint k; uint rows; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufW { uint w[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufQ { uvec4 xq[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufM { vec2 meta[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufY { float y[]; };
void main() {
    const uint row = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    if (row >= pc.n) { return; }
    const uint lane = gl_SubgroupInvocationID;
    const uint nb = pc.k / 32u;
    float acc[MAXT];
    [[unroll]] for (uint t = 0u; t < MAXT; ++t) { acc[t] = 0.0; }
    for (uint b = lane; b < nb; b += 32u) {
        const uint base = (row * nb + b) * 5u;
        const float d = unpackHalf2x16(w[base]).x;
        const uvec4 wv = uvec4(w[base + 1u], w[base + 2u], w[base + 3u], w[base + 4u]);
        const int l0 = int(wv.x & 0x0F0F0F0Fu), h0 = int((wv.x >> 4u) & 0x0F0F0F0Fu);
        const int l1 = int(wv.y & 0x0F0F0F0Fu), h1 = int((wv.y >> 4u) & 0x0F0F0F0Fu);
        const int l2 = int(wv.z & 0x0F0F0F0Fu), h2 = int((wv.z >> 4u) & 0x0F0F0F0Fu);
        const int l3 = int(wv.w & 0x0F0F0F0Fu), h3 = int((wv.w >> 4u) & 0x0F0F0F0Fu);
        [[unroll]] for (uint t = 0u; t < MAXT; ++t) {
            if (t >= pc.rows) { continue; }
            const uint at = (t * nb + b) * 2u;
            const uvec4 xa = xq[at];
            const uvec4 xb = xq[at + 1u];
            int s = 0;
            s += dotPacked4x8EXT(l0, int(xa.x)) + dotPacked4x8EXT(h0, int(xb.x));
            s += dotPacked4x8EXT(l1, int(xa.y)) + dotPacked4x8EXT(h1, int(xb.y));
            s += dotPacked4x8EXT(l2, int(xa.z)) + dotPacked4x8EXT(h2, int(xb.z));
            s += dotPacked4x8EXT(l3, int(xa.w)) + dotPacked4x8EXT(h3, int(xb.w));
            const vec2 m = meta[t * nb + b];
            acc[t] += d * m.x * (float(s) - 8.0 * m.y);
        }
    }
    [[unroll]] for (uint t = 0u; t < MAXT; ++t) {
        if (t >= pc.rows) { continue; }
        const float a = subgroupAdd(acc[t]);
        if (lane == 0u) { y[t * pc.n + row] = a; }
    }
}
