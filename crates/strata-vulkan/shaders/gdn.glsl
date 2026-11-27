// The gated delta-net recurrence at head dimension 128 over T tokens in one dispatch (port of gdn_step128.wgsl, chunked): the state row
// of thread j stays in registers across the tokens. Per token: q, k L2-normalised (eps), S[j][:] *= exp(g); sk = S[j] . k;
// d = (v[j] - sk) * beta; S[j][:] += k * d; out[j] = S[j] . q, every dot in increasing key order.
// conv [T][q (n_k*128) | k (n_k*128) | v (n_v*128)]; gb [T][g (n_v) | beta (n_v)]; out [T][n_v][128]; st [n_v][128][128].
layout(local_size_x = 128) in;
layout(push_constant) uniform Pc { uint n_k; uint n_v; uint T; float eps; uint snap; } pc;
layout(set = 0, binding = 0, std430) buffer BufS { float st[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufC { float conv[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufG { float gb[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufO { float outv[]; };
// snap [pc.snap][n_v][128][128]: the state after each of the first pc.snap rows (a verify window's rewind points; the last row is the live state)
layout(set = 0, binding = 4, std430) writeonly buffer BufP { float snapv[]; };
#ifdef GATE
// GATE: the gated head norm of `delta_head_gate.comp` (silu) applied to each output row before the workgroup leaves the token, bit for
// bit: out = ((o * s) * norm[j]) * silu(z), s = 1 / sqrt(mean(o^2) + eps), the same halving tree.
layout(set = 0, binding = 5, std430) readonly buffer BufZ { float zg[]; };
layout(set = 0, binding = 6, std430) readonly buffer BufNm { float hnorm[]; };
layout(set = 0, binding = 7, std430) writeonly buffer BufNo { float normed[]; };
#endif
shared float qn[128];
shared float kn[128];
shared float red_q[128];
shared float red_k[128];
void main() {
    const uint h = gl_WorkGroupID.x;
    const uint j = gl_LocalInvocationID.x;
    const uint kh = h % pc.n_k;
    const uint kd = pc.n_k * 128u;
    const uint cstride = 2u * kd + pc.n_v * 128u;
    float s[128];
    const uint sb = h * 128u * 128u + j * 128u;
    for (uint i = 0u; i < 128u; ++i) { s[i] = st[sb + i]; }
    const float n = 128.0;
    const float tt = 1.0 / sqrt(n);
    for (uint t = 0u; t < pc.T; ++t) {
        const uint cb = t * cstride;
        const float q_in = conv[cb + kh * 128u + j];
        const float k_in = conv[cb + kd + kh * 128u + j];
        red_q[j] = q_in * q_in;
        red_k[j] = k_in * k_in;
        barrier();
        for (uint r = 64u; r > 0u; r >>= 1u) {
            if (j < r) { red_q[j] = red_q[j] + red_q[j + r]; red_k[j] = red_k[j] + red_k[j + r]; }
            barrier();
        }
        const float sq = 1.0 / sqrt(red_q[0] / n + pc.eps / n);
        const float sk_ = 1.0 / sqrt(red_k[0] / n + pc.eps / n);
        barrier();
        qn[j] = ((q_in * sq) * tt) * (1.0 / sqrt(n));
        kn[j] = (k_in * sk_) * tt;
        barrier();
        const float decay = exp(gb[t * 2u * pc.n_v + h]);
        const float beta = gb[t * 2u * pc.n_v + pc.n_v + h];
        const float vj = conv[cb + 2u * kd + h * 128u + j];
        float skj = 0.0;
        for (uint i = 0u; i < 128u; ++i) { s[i] *= decay; skj += s[i] * kn[i]; }
        const float d = (vj - skj) * beta;
        float o = 0.0;
        for (uint i = 0u; i < 128u; ++i) { s[i] += kn[i] * d; o += s[i] * qn[i]; }
        outv[(t * pc.n_v + h) * 128u + j] = o;
#ifdef GATE
        {
            const uint gi = (t * pc.n_v + h) * 128u + j;
            red_q[j] = o * o;
            barrier();
            for (uint r = 64u; r > 0u; r >>= 1u) {
                if (j < r) { red_q[j] = red_q[j] + red_q[j + r]; }
                barrier();
            }
            const float gs = 1.0 / sqrt(red_q[0] / 128.0 + pc.eps);
            const float zv = zg[gi];
            normed[gi] = ((o * gs) * hnorm[j]) * (zv / (1.0 + exp(-zv)));
        }
#endif
        if (t < pc.snap && t + 1u < pc.T) {
            const uint pb = t * pc.n_v * 128u * 128u + sb;
            for (uint i = 0u; i < 128u; ++i) { snapv[pb + i] = s[i]; }
        }
        barrier();
    }
    for (uint i = 0u; i < 128u; ++i) { st[sb + i] = s[i]; }
}
