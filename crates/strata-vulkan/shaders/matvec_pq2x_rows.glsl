// y[t][r] = sum_k W[r][k] * x[t][k] for t < ROWS (a verify window or a few-token chunk): the 2-bit matvec of `matvec_pq2x.comp` with the
// weights of each unit decoded once and dotted with every row's activation, so a window reads the matrix once like one decode step.
// ROWS is a compile-time constant (the `matvec_pq2x_r<N>.comp` wrappers), so the row loops unroll into registers.
// W in the device layout of `strata_gguf::pq2x` (36-byte blocks of 128 values), x f32 [ROWS][k], y [ROWS][n].
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint n; uint k; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufW { uint w[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufX { vec4 x4[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufY { float y[]; };
void main() {
    const uint row = gl_WorkGroupID.x * 8u + gl_SubgroupID;
    if (row >= pc.n) { return; }
    const uint lane = gl_SubgroupInvocationID;
    const uint units = pc.k / 32u;
    const uint rowWords = (pc.k / 128u) * 9u;
    const uint kv4 = pc.k / 4u;      // vec4s per activation row
    float acc[ROWS];
    for (uint t = 0u; t < ROWS; ++t) { acc[t] = 0.0; }
    for (uint u = lane; u < units; u += 32u) {
        const uint blk = u >> 2u;
        const uint q = u & 3u;
        const uint base = row * rowWords + blk * 9u;
        const float d = unpackHalf2x16(w[base])[q >> 1u];
        const uint w0 = w[base + 1u + 2u * q];
        const uint w1 = w[base + 2u + 2u * q];
        const uint e0 = blk * 128u + 32u * q;
        float s[ROWS];
        for (uint t = 0u; t < ROWS; ++t) { s[t] = 0.0; }
        for (uint j = 0u; j < 4u; ++j) {
            const uint f0 = (w0 >> (2u * j)) & 0x03030303u;
            const uint f1 = (w1 >> (2u * j)) & 0x03030303u;
            const vec4 c0 = vec4(float(f0 & 0xFFu), float((f0 >> 8u) & 0xFFu), float((f0 >> 16u) & 0xFFu), float(f0 >> 24u)) - 1.0;
            const vec4 c1 = vec4(float(f1 & 0xFFu), float((f1 >> 8u) & 0xFFu), float((f1 >> 16u) & 0xFFu), float(f1 >> 24u)) - 1.0;
            const uint i0 = (e0 + 4u * j) >> 2u;
            const uint i1 = (e0 + 16u + 4u * j) >> 2u;
            for (uint t = 0u; t < ROWS; ++t) {
                s[t] += dot(c0, x4[t * kv4 + i0]) + dot(c1, x4[t * kv4 + i1]);
            }
        }
        for (uint t = 0u; t < ROWS; ++t) { acc[t] += d * s[t]; }
    }
    for (uint t = 0u; t < ROWS; ++t) {
        const float a = subgroupAdd(acc[t]);
        if (lane == 0u) { y[t * pc.n + row] = a; }
    }
}
