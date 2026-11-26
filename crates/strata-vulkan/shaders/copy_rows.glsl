#ifdef KV_F16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
#define KV_T float16_t
#define KV4_T f16vec4
#else
#define KV_T float
#define KV4_T vec4
#endif
// dst[(pos0 + t) * row + i] = src[t * row + i] over n = T * row values: the V append into the KV cache.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint n; uint row; uint pos0; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufS { float src[]; };
layout(set = 0, binding = 1, std430) writeonly buffer BufD { KV_T dst[]; };
void main() { const uint i = gl_GlobalInvocationID.x; if (i < pc.n) { dst[(pc.pos0 + i / pc.row) * pc.row + i % pc.row] = KV_T(src[i]); } }
