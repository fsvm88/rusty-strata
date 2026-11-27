// Y[t][r] = sum_k W[r][k] * X[t][k] with f32 weights (the delta net's alpha and beta, 48 rows). One workgroup per (RPW rows, token): the
// activation row is read once for the RPW rows. Each row is reduced exactly as with RPW = 1 (a strided per-lane sum, then a halving tree), so
// the result is bit-identical whatever RPW is.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint n; uint k; uint T; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufW { float w[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufX { float x[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufY { float y[]; };
shared float red[RPW][256];
void main() {
    const uint r0 = gl_WorkGroupID.x * RPW; const uint t = gl_WorkGroupID.y; const uint i = gl_LocalInvocationID.x;
    float a[RPW];
    for (uint j = 0u; j < RPW; ++j) { a[j] = 0.0; }
    for (uint c = i; c < pc.k; c += 256u) {
        const float xv = x[t * pc.k + c];
        for (uint j = 0u; j < RPW; ++j) { a[j] += w[(r0 + j) * pc.k + c] * xv; }
    }
    for (uint j = 0u; j < RPW; ++j) { red[j][i] = a[j]; }
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (i < s) { for (uint j = 0u; j < RPW; ++j) { red[j][i] += red[j][i + s]; } }
        barrier();
    }
    if (i < RPW) { y[t * pc.n + r0 + i] = red[i][0]; }
}
