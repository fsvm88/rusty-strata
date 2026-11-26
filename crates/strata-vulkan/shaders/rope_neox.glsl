#ifdef KV_F16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
#define KV_T float16_t
#define KV4_T f16vec4
#else
#define KV_T float
#define KV4_T vec4
#endif
// Partial NEOX rope over T tokens (port of strata-gpu gattn_rope.wgsl, chunked). src [T][rows][hd]; the first n_rot values of each row
// rotate with pair (i, i + n_rot/2) and the host table cs[t][2i], cs[t][2i+1] (n_rot floats per token). Element (t, r, j) goes to
// dst[(pos0 + t) * stride + r * hd + j] (stride 0: a scratch row per token at index t * rows * hd via pos0 = 0 and stride = rows * hd).
layout(local_size_x = 64) in;
layout(push_constant) uniform Pc { uint rows; uint hd; uint n_rot; uint stride; uint pos0; uint T; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufS { float src[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufC { float cs[]; };
layout(set = 0, binding = 2, std430) writeonly buffer BufD { KV_T dst[]; };
void main() {
    const uint per = pc.rows * pc.hd;
    const uint gi = gl_GlobalInvocationID.x;
    if (gi >= per * pc.T) { return; }
    const uint t = gi / per;
    const uint idx = gi % per;
    const uint at = t * per + (idx / pc.hd) * pc.hd;
    const uint j = idx % pc.hd;
    const uint half_ = pc.n_rot / 2u;
    const uint cb = t * pc.n_rot;
    float v = src[at + j];
    if (j < half_) {
        v = src[at + j] * cs[cb + 2u * j] - src[at + j + half_] * cs[cb + 2u * j + 1u];
    } else if (j < pc.n_rot) {
        const uint i = j - half_;
        v = src[at + i] * cs[cb + 2u * i + 1u] + src[at + j] * cs[cb + 2u * i];
    }
    dst[(pc.pos0 + t) * pc.stride + idx] = KV_T(v);
}
