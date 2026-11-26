// y[t][r] = sum_k W[r][k] * x[t][k] for t < ROWS, the weights decoded once per unit and dotted with every row's int8 activation
// (`quant_q8.comp`) by the integer dot product: the 2-bit codes 0..3 sit in the bytes of the packed word already (value = code - 1), so
// sum (code - 1) * q = sum code * q - sum q, one dot4 instruction per four weights. W in the device layout of `strata_gguf::pq2x`
// (36-byte blocks of 128 values), k a multiple of 128, y [ROWS][n]. One subgroup per output row, 8 rows per workgroup, lanes take units.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint n; uint k; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufW { uint w[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufQ { uvec4 xq[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufM { vec2 meta[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufY { float y[]; };
void main() {
    const uint row = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    if (row >= pc.n) { return; }
    const uint lane = gl_SubgroupInvocationID;
    const uint units = pc.k / 32u;
    const uint rowWords = (pc.k / 128u) * 9u;
    float acc[ROWS];
    for (uint t = 0u; t < ROWS; ++t) { acc[t] = 0.0; }
    for (uint u = lane; u < units; u += 32u) {
        const uint blk = u >> 2u;
        const uint q = u & 3u;
        const uint base = row * rowWords + blk * 9u;
        const float d = unpackHalf2x16(w[base])[q >> 1u];
        const uint w0 = w[base + 1u + 2u * q];
        const uint w1 = w[base + 2u + 2u * q];
        for (uint t = 0u; t < ROWS; ++t) {
            const uint at = (t * units + u) * 2u;     // two uvec4 per unit: elements 0..15, 16..31
            const uvec4 xa = xq[at];
            const uvec4 xb = xq[at + 1u];
            int s = 0;
            s += dotPacked4x8EXT(int(w0 & 0x03030303u), int(xa.x)) + dotPacked4x8EXT(int((w0 >> 2u) & 0x03030303u), int(xa.y));
            s += dotPacked4x8EXT(int((w0 >> 4u) & 0x03030303u), int(xa.z)) + dotPacked4x8EXT(int((w0 >> 6u) & 0x03030303u), int(xa.w));
            s += dotPacked4x8EXT(int(w1 & 0x03030303u), int(xb.x)) + dotPacked4x8EXT(int((w1 >> 2u) & 0x03030303u), int(xb.y));
            s += dotPacked4x8EXT(int((w1 >> 4u) & 0x03030303u), int(xb.z)) + dotPacked4x8EXT(int((w1 >> 6u) & 0x03030303u), int(xb.w));
            const vec2 m = meta[t * units + u];
            acc[t] += d * m.x * (float(s) - m.y);
        }
    }
    for (uint t = 0u; t < ROWS; ++t) {
        const float a = subgroupAdd(acc[t]);
        if (lane == 0u) { y[t * pc.n + row] = a; }
    }
}
