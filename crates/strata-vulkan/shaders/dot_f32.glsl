// `vecdot::dot_f32` of `DOT_A[a ..]` and `DOT_B[b ..]`, `n` values, bit for bit: four 8-lane fma accumulators over 32 values a
// step, the fixed reduction, then eights unfused and the rest fused. A macro, because GLSL has no buffer parameters.
#define DOT_F32(DOT_A, a, DOT_B, b, n, sum)                                                                                                               \
    {                                                                                                                                                     \
        const uint dot_np = (n) & ~31u;                                                                                                                   \
        precise float dot_acc[32];                                                                                                                        \
        for (uint dot_l = 0u; dot_l < 32u; ++dot_l) { dot_acc[dot_l] = 0.0; }                                                                             \
        for (uint dot_i = 0u; dot_i < dot_np; dot_i += 32u) {                                                                                             \
            for (uint dot_l = 0u; dot_l < 32u; ++dot_l) { dot_acc[dot_l] = fma(DOT_A[(a) + dot_i + dot_l], DOT_B[(b) + dot_i + dot_l], dot_acc[dot_l]); } \
        }                                                                                                                                                 \
        precise float dot_v[8];                                                                                                                           \
        for (uint dot_l = 0u; dot_l < 8u; ++dot_l) {                                                                                                      \
            precise float dot_x = dot_acc[dot_l] + dot_acc[16u + dot_l];                                                                                  \
            precise float dot_y = dot_acc[8u + dot_l] + dot_acc[24u + dot_l];                                                                             \
            dot_v[dot_l] = dot_x + dot_y;                                                                                                                 \
        }                                                                                                                                                 \
        precise float dot_p0 = dot_v[0] + dot_v[4];                                                                                                       \
        precise float dot_p1 = dot_v[1] + dot_v[5];                                                                                                       \
        precise float dot_p2 = dot_v[2] + dot_v[6];                                                                                                       \
        precise float dot_p3 = dot_v[3] + dot_v[7];                                                                                                       \
        precise float dot_e = dot_p0 + dot_p1;                                                                                                            \
        precise float dot_f = dot_p2 + dot_p3;                                                                                                            \
        sum = dot_e + dot_f;                                                                                                                              \
        uint dot_i = dot_np;                                                                                                                              \
        for (; dot_i + 8u <= (n); dot_i += 8u) {                                                                                                          \
            for (uint dot_j = 0u; dot_j < 8u; ++dot_j) {                                                                                                  \
                precise float dot_m = DOT_A[(a) + dot_i + dot_j] * DOT_B[(b) + dot_i + dot_j];                                                            \
                sum = sum + dot_m;                                                                                                                        \
            }                                                                                                                                             \
        }                                                                                                                                                 \
        for (; dot_i < (n); ++dot_i) { sum = fma(DOT_A[(a) + dot_i], DOT_B[(b) + dot_i], sum); }                                                          \
    }
