// Host-only check of `strata/kernels/block_layout.h`: the ggml struct sizes and offsets the HIP kernels read must
// match the header's table. No GPU or HIP header is needed:
//   c++ -std=c++17 -I hip -I hip/ggml -I hip/include hip/block_layout_test.cpp
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "strata/kernels/block_layout.h"

int main() {
    using namespace strata::kernels::layout;
    // Q4_K: j < 4 takes the low six bits; j >= 4 takes the top two bits of the first half plus the high nibble
    const std::uint8_t q[12] = {0x01, 0x22, 0x43, 0x04, 0x15, 0x26, 0x47, 0x08,
                                0x39, 0x4a, 0x5b, 0x6c};
    std::uint8_t d = 0, m = 0;
    q4_k_scale_min(0, q, d, m);
    if (d != 1 || m != 0x15) return 1;
    q4_k_scale_min(4, q, d, m);
    if (d != ((0x39 & 0xF) | ((0x01 >> 6) << 4)) || m != ((0x39 >> 4) | ((0x15 >> 6) << 4))) return 2;
    // Q6_K scales are signed bytes
    const std::uint8_t s6[16] = {0x00, 0x7f, 0x80, 0xff};
    if (q6_k_scale(s6, 0) != 0 || q6_k_scale(s6, 1) != 127) return 3;
    if (q6_k_scale(s6, 2) != -128 || q6_k_scale(s6, 3) != -1) return 4;
    // IQ2_XXS: the 3-bit group scale is always odd, so a zero aux32 is the smallest scale 1
    if (iq2_xxs_scale(0u) != 1) return 5;
    if (iq2_xxs_scale(4u << 27) != 5 || iq2_xxs_scale(7u << 27) != 7) return 6;
    // IQ2_XS / IQ2_S: two 4-bit scales per byte, low nibble first
    if (iq2_xs_scale_lo(0xAB) != 0x0B || iq2_xs_scale_hi(0xAB) != 0x0A) return 7;
    // IQ3_XXS: a plain 4-bit group scale
    if (iq3_xxs_scale(0xF0000000u) != 15 || iq3_xxs_scale(0x10000000u) != 1) return 8;
    // IQ3_S: the 4-bit scale selects on bit 2 of 2 * iqs (every other pair of sub-blocks)
    if (iq3_s_scale(0x0F, 0) != 31 || iq3_s_scale(0x0F, 2) != 1) return 9;
    if (iq3_s_scale(0x30, 2) != 7) return 10;
    // IQ1_M: the f16 scale word assembled from four 12-bit-high fields
    const std::uint16_t sc4[4] = {0x1234, 0x5678, 0x9ABC, 0xDEF0};
    if (iq1_m_scale(sc4) != 0xD951) return 11;
    // IQ1_M: the two 3-bit sub-scales, 2 * s + 1
    int m0 = 0, m1 = 0;
    iq1_m_sub_scales(0x00FF, 0, m0, m1);
    if (m0 != 15 || m1 != 15) return 12;
    iq1_m_sub_scales(0x00FF, 1, m0, m1);
    if (m0 != 7 || m1 != 1) return 13;
    // IQ4_XS: the signed 6-bit scale, low nibble from scales_l, top two bits from scales_h
    if (iq4_xs_scale(0x21, 0x0003, 0) != 17) return 14;
    if (iq4_xs_scale(0x21, 0x0003, 4) != -30) return 15;
    if (iq4_xs_scale(0xFF, 0xFFFF, 2) != (0x0F | (0x03 << 4)) - 32) return 16;
    // MXFP4: the E8M0 scale byte is a biased exponent; 0 is the subnormal 2^-126
    if (e8m0_bits(0) != 0x00400000u) return 17;
    if (e8m0_bits(127) != 0x3F800000u) return 18;
    if (e8m0_bits(1) != 0x00800000u) return 19;
    // E8M0's 255 is NaN: a corrupt scale byte must not produce inf or NaN
    if (e8m0_bits(0xFF) != 0u) return 20;
    return 0;
}
