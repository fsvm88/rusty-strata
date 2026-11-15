// Compile-time block layout table for the HIP kernels (S11-R013). The kernels index these structs with byte offsets
// (see `ggml-common.h`); the static assertions turn a layout drift into a compile error instead of reading the wrong
// scale. The header also compiles on the host with `GGML_COMMON_DECL_CPP`, so `hip/block_layout_test.cpp` can check it
// without a GPU:
//   c++ -std=c++17 -I hip -I hip/ggml -I hip/include hip/block_layout_test.cpp
#pragma once

#include <cstddef>
#include <cstdint>

#ifndef __host__
#define __host__
#define __device__
#endif

namespace strata::kernels::layout {

constexpr std::size_t qk_k = 256;
constexpr std::size_t k_scale_size = 12;

// Byte offsets inside the ggml block structs the kernels read. A field not listed is not read directly.
struct Q8_0 {
    static constexpr std::size_t bytes = 34;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
};
struct Q8_1 {
    static constexpr std::size_t bytes = 36;
    static constexpr std::size_t ds = 0;
    static constexpr std::size_t qs = 4;
};
struct Q2K {
    static constexpr std::size_t bytes = 84;
    static constexpr std::size_t scales = 0;
    static constexpr std::size_t qs = 16;
    static constexpr std::size_t d = 80;
    static constexpr std::size_t dmin = 82;
};
struct Q3K {
    static constexpr std::size_t bytes = 110;
    static constexpr std::size_t hmask = 0;
    static constexpr std::size_t qs = 32;
    static constexpr std::size_t scales = 96;
    static constexpr std::size_t d = 108;
};
struct Q4K {
    static constexpr std::size_t bytes = 144;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t dmin = 2;
    static constexpr std::size_t scales = 4;
    static constexpr std::size_t qs = 16;
};
struct Q5K {
    static constexpr std::size_t bytes = 176;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t dmin = 2;
    static constexpr std::size_t scales = 4;
    static constexpr std::size_t qh = 16;
    static constexpr std::size_t qs = 48;
};
struct Q6K {
    static constexpr std::size_t bytes = 210;
    static constexpr std::size_t ql = 0;
    static constexpr std::size_t qh = 128;
    static constexpr std::size_t scales = 192;
    static constexpr std::size_t d = 208;
};
struct Q2_0 {
    static constexpr std::size_t bytes = 18;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
};
struct Mxfp4 {
    static constexpr std::size_t bytes = 17;
    static constexpr std::size_t e = 0;
    static constexpr std::size_t qs = 1;
};
// The legacy (non-K) kinds the exact path reads through `block_q4_1`/`block_q5_1` and their siblings.
struct Q4_0 {
    static constexpr std::size_t bytes = 18;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
};
struct Q4_1 {
    static constexpr std::size_t bytes = 20;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 4;
};
struct Q5_0 {
    static constexpr std::size_t bytes = 22;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qh = 2;
    static constexpr std::size_t qs = 6;
};
struct Q5_1 {
    static constexpr std::size_t bytes = 24;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qh = 4;
    static constexpr std::size_t qs = 8;
};
/// The Q8_K activation block (the K kinds' and IQ kinds' dot input).
struct Q8K {
    static constexpr std::size_t bytes = 292;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 4;
    static constexpr std::size_t bsums = 260;
};
// The i-quants: every field the exact kernels read. `d` is asserted only where it is a direct member (the K-quant
// structs keep it in an anonymous union, where `offsetof` is not portable).
struct Iq2Xxs {
    static constexpr std::size_t bytes = 66;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
};
struct Iq2Xs {
    static constexpr std::size_t bytes = 74;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
    static constexpr std::size_t scales = 66;
};
struct Iq2S {
    static constexpr std::size_t bytes = 82;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
    static constexpr std::size_t qh = 66;
    static constexpr std::size_t scales = 74;
};
struct Iq3Xxs {
    static constexpr std::size_t bytes = 98;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
};
struct Iq3S {
    static constexpr std::size_t bytes = 110;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
    static constexpr std::size_t qh = 66;
    static constexpr std::size_t signs = 74;
    static constexpr std::size_t scales = 106;
};
/// IQ1_S is parsed and dequantised on the CPU only: no HIP kernel reads this struct yet (S01-R031). It is listed so the
/// table matches `GgmlType::layout` and a future kernel starts from a checked layout.
struct Iq1S {
    static constexpr std::size_t bytes = 50;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
    static constexpr std::size_t qh = 34;
};
struct Iq1M {
    static constexpr std::size_t bytes = 56;
    static constexpr std::size_t qs = 0;
    static constexpr std::size_t qh = 32;
    static constexpr std::size_t scales = 48;
};
struct Iq4Nl {
    static constexpr std::size_t bytes = 18;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t qs = 2;
};
struct Iq4Xs {
    static constexpr std::size_t bytes = 136;
    static constexpr std::size_t d = 0;
    static constexpr std::size_t scales_h = 2;
    static constexpr std::size_t scales_l = 4;
    static constexpr std::size_t qs = 8;
};

/// The 6-bit scale and min of sub-block `j` of a Q4_K/Q5_K block (llama.cpp's `get_scale_min_k4`).
__host__ __device__ inline void q4_k_scale_min(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// The signed 8-bit scale of sub-block `sub` (0..15) of a Q6_K block.
__host__ __device__ inline int q6_k_scale(const std::uint8_t* scales, int sub) {
    return static_cast<int>(static_cast<std::int8_t>(scales[sub]));
}

// The i-quant scale rules, each transcribed from the exact kernel that uses it so the host check and the kernel share
// one definition (`iq_kernels.cu`). They are the subtle part of those formats: a wrong shift reads a plausible but
// wrong scale, which no tolerance test would catch.

/// IQ2_XXS: the 3-bit group scale, `(aux32 >> 27) | 1` (odd, so never zero).
__host__ __device__ inline int iq2_xxs_scale(std::uint32_t aux32) {
    return static_cast<int>(aux32 >> 27) | 1;
}

/// IQ2_XS and IQ2_S: the two 4-bit sub-block scales of one `scales` byte (low nibble first).
__host__ __device__ inline int iq2_xs_scale_lo(std::uint8_t scales) {
    return scales & 0x0F;
}
__host__ __device__ inline int iq2_xs_scale_hi(std::uint8_t scales) {
    return scales >> 4;
}

/// IQ3_XXS: the 4-bit group scale (`aux32 >> 28`); the kernel then applies `(ls * sumi + sumi / 2) / 2`.
__host__ __device__ inline int iq3_xxs_scale(std::uint32_t aux32) {
    return static_cast<int>(aux32 >> 28);
}

/// IQ3_S: the 4-bit scale as `1 + 2 * ((scales[iqs / 4] >> ((iqs << 1) & 4)) & 0x0F)`.
__host__ __device__ inline int iq3_s_scale(std::uint8_t scale_byte, int iqs) {
    return 1 + 2 * ((scale_byte >> ((iqs << 1) & 0x04)) & 0x0F);
}

/// IQ1_M: the f16 super-block scale word assembled from the four `scales` u16s.
__host__ __device__ inline std::uint16_t iq1_m_scale(const std::uint16_t* sc) {
    return static_cast<std::uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) |
                                      (sc[3] & 0xF000));
}

/// IQ1_M: the two 3-bit sub-scales packed in `sc[iqs / 2]`, as `2 * s + 1` (the `IQ1M_DELTA` half is separate).
__host__ __device__ inline void iq1_m_sub_scales(std::uint16_t sc, int iqs, int& s0, int& s1) {
    const int tmp = sc >> (6 * (iqs % 2));
    s0 = 2 * ((tmp >> 0) & 0x07) + 1;
    s1 = 2 * ((tmp >> 3) & 0x07) + 1;
}

/// IQ4_XS: the signed 6-bit scale of sub-block `iqs`, `ls - 32`.
__host__ __device__ inline int iq4_xs_scale(std::uint8_t scales_l, std::uint16_t scales_h, int iqs) {
    const int ls = ((scales_l >> (iqs & 0x04)) & 0x0F) | (((scales_h >> (iqs / 2)) & 0x03) << 4);
    return ls - 32;
}

/// MXFP4: the 32-bit float bits of an E8M0 scale byte (llama.cpp's `e8m0_to_fp32`; 0 is the subnormal 2^-126).
/// E8M0's 255 is NaN (OCP MX, and never produced by a valid quantiser): a corrupt scale must contribute 0, not inf/NaN.
__host__ __device__ inline std::uint32_t e8m0_bits(std::uint8_t x) {
    return x == 0xFF ? 0u : (x == 0 ? 0x00400000u : static_cast<std::uint32_t>(x) << 23);
}

} // namespace strata::kernels::layout

#if defined(GGML_COMMON_DECL_CPP) || defined(GGML_COMMON_DECL_CUDA)
static_assert(sizeof(block_q8_0) == strata::kernels::layout::Q8_0::bytes, "q8_0 layout");
static_assert(offsetof(block_q8_0, d) == strata::kernels::layout::Q8_0::d, "q8_0.d");
static_assert(offsetof(block_q8_0, qs) == strata::kernels::layout::Q8_0::qs, "q8_0.qs");
static_assert(sizeof(block_q8_1) == strata::kernels::layout::Q8_1::bytes, "q8_1 layout");
static_assert(offsetof(block_q8_1, qs) == strata::kernels::layout::Q8_1::qs, "q8_1.qs");
static_assert(sizeof(block_q2_K) == strata::kernels::layout::Q2K::bytes, "q2_K layout");
static_assert(offsetof(block_q2_K, scales) == strata::kernels::layout::Q2K::scales, "q2_K.scales");
static_assert(offsetof(block_q2_K, qs) == strata::kernels::layout::Q2K::qs, "q2_K.qs");
static_assert(sizeof(block_q3_K) == strata::kernels::layout::Q3K::bytes, "q3_K layout");
static_assert(offsetof(block_q3_K, hmask) == strata::kernels::layout::Q3K::hmask, "q3_K.hmask");
static_assert(offsetof(block_q3_K, qs) == strata::kernels::layout::Q3K::qs, "q3_K.qs");
static_assert(offsetof(block_q3_K, scales) == strata::kernels::layout::Q3K::scales, "q3_K.scales");
static_assert(offsetof(block_q3_K, d) == strata::kernels::layout::Q3K::d, "q3_K.d");
static_assert(sizeof(block_q4_K) == strata::kernels::layout::Q4K::bytes, "q4_K layout");
static_assert(offsetof(block_q4_K, scales) == strata::kernels::layout::Q4K::scales, "q4_K.scales");
static_assert(offsetof(block_q4_K, qs) == strata::kernels::layout::Q4K::qs, "q4_K.qs");
static_assert(sizeof(block_q5_K) == strata::kernels::layout::Q5K::bytes, "q5_K layout");
static_assert(offsetof(block_q5_K, scales) == strata::kernels::layout::Q5K::scales, "q5_K.scales");
static_assert(offsetof(block_q5_K, qh) == strata::kernels::layout::Q5K::qh, "q5_K.qh");
static_assert(offsetof(block_q5_K, qs) == strata::kernels::layout::Q5K::qs, "q5_K.qs");
static_assert(sizeof(block_q6_K) == strata::kernels::layout::Q6K::bytes, "q6_K layout");
static_assert(offsetof(block_q6_K, ql) == strata::kernels::layout::Q6K::ql, "q6_K.ql");
static_assert(offsetof(block_q6_K, qh) == strata::kernels::layout::Q6K::qh, "q6_K.qh");
static_assert(offsetof(block_q6_K, scales) == strata::kernels::layout::Q6K::scales, "q6_K.scales");
static_assert(offsetof(block_q6_K, d) == strata::kernels::layout::Q6K::d, "q6_K.d");
static_assert(sizeof(block_q2_0) == strata::kernels::layout::Q2_0::bytes, "q2_0 layout");
static_assert(offsetof(block_q2_0, qs) == strata::kernels::layout::Q2_0::qs, "q2_0.qs");
static_assert(offsetof(block_q2_0, d) == strata::kernels::layout::Q2_0::d, "q2_0.d");
static_assert(sizeof(block_mxfp4) == strata::kernels::layout::Mxfp4::bytes, "mxfp4 layout");
static_assert(offsetof(block_mxfp4, qs) == strata::kernels::layout::Mxfp4::qs, "mxfp4.qs");
static_assert(sizeof(block_q4_0) == strata::kernels::layout::Q4_0::bytes, "q4_0 layout");
static_assert(offsetof(block_q4_0, qs) == strata::kernels::layout::Q4_0::qs, "q4_0.qs");
static_assert(sizeof(block_q4_1) == strata::kernels::layout::Q4_1::bytes, "q4_1 layout");
static_assert(offsetof(block_q4_1, qs) == strata::kernels::layout::Q4_1::qs, "q4_1.qs");
static_assert(sizeof(block_q5_0) == strata::kernels::layout::Q5_0::bytes, "q5_0 layout");
static_assert(offsetof(block_q5_0, qh) == strata::kernels::layout::Q5_0::qh, "q5_0.qh");
static_assert(offsetof(block_q5_0, qs) == strata::kernels::layout::Q5_0::qs, "q5_0.qs");
static_assert(sizeof(block_q5_1) == strata::kernels::layout::Q5_1::bytes, "q5_1 layout");
static_assert(offsetof(block_q5_1, qh) == strata::kernels::layout::Q5_1::qh, "q5_1.qh");
static_assert(offsetof(block_q5_1, qs) == strata::kernels::layout::Q5_1::qs, "q5_1.qs");
static_assert(sizeof(block_q8_K) == strata::kernels::layout::Q8K::bytes, "q8_K layout");
static_assert(offsetof(block_q8_K, qs) == strata::kernels::layout::Q8K::qs, "q8_K.qs");
static_assert(offsetof(block_q8_K, bsums) == strata::kernels::layout::Q8K::bsums, "q8_K.bsums");
static_assert(sizeof(block_iq2_xxs) == strata::kernels::layout::Iq2Xxs::bytes, "iq2_xxs layout");
static_assert(offsetof(block_iq2_xxs, qs) == strata::kernels::layout::Iq2Xxs::qs, "iq2_xxs.qs");
static_assert(sizeof(block_iq2_xs) == strata::kernels::layout::Iq2Xs::bytes, "iq2_xs layout");
static_assert(offsetof(block_iq2_xs, qs) == strata::kernels::layout::Iq2Xs::qs, "iq2_xs.qs");
static_assert(offsetof(block_iq2_xs, scales) == strata::kernels::layout::Iq2Xs::scales, "iq2_xs.scales");
static_assert(sizeof(block_iq2_s) == strata::kernels::layout::Iq2S::bytes, "iq2_s layout");
static_assert(offsetof(block_iq2_s, qs) == strata::kernels::layout::Iq2S::qs, "iq2_s.qs");
static_assert(offsetof(block_iq2_s, qh) == strata::kernels::layout::Iq2S::qh, "iq2_s.qh");
static_assert(offsetof(block_iq2_s, scales) == strata::kernels::layout::Iq2S::scales, "iq2_s.scales");
static_assert(sizeof(block_iq3_xxs) == strata::kernels::layout::Iq3Xxs::bytes, "iq3_xxs layout");
static_assert(offsetof(block_iq3_xxs, qs) == strata::kernels::layout::Iq3Xxs::qs, "iq3_xxs.qs");
static_assert(sizeof(block_iq3_s) == strata::kernels::layout::Iq3S::bytes, "iq3_s layout");
static_assert(offsetof(block_iq3_s, qs) == strata::kernels::layout::Iq3S::qs, "iq3_s.qs");
static_assert(offsetof(block_iq3_s, qh) == strata::kernels::layout::Iq3S::qh, "iq3_s.qh");
static_assert(offsetof(block_iq3_s, signs) == strata::kernels::layout::Iq3S::signs, "iq3_s.signs");
static_assert(offsetof(block_iq3_s, scales) == strata::kernels::layout::Iq3S::scales, "iq3_s.scales");
static_assert(sizeof(block_iq1_s) == strata::kernels::layout::Iq1S::bytes, "iq1_s layout");
static_assert(offsetof(block_iq1_s, qs) == strata::kernels::layout::Iq1S::qs, "iq1_s.qs");
static_assert(offsetof(block_iq1_s, qh) == strata::kernels::layout::Iq1S::qh, "iq1_s.qh");
static_assert(sizeof(block_iq1_m) == strata::kernels::layout::Iq1M::bytes, "iq1_m layout");
static_assert(offsetof(block_iq1_m, qs) == strata::kernels::layout::Iq1M::qs, "iq1_m.qs");
static_assert(offsetof(block_iq1_m, qh) == strata::kernels::layout::Iq1M::qh, "iq1_m.qh");
static_assert(offsetof(block_iq1_m, scales) == strata::kernels::layout::Iq1M::scales, "iq1_m.scales");
static_assert(sizeof(block_iq4_nl) == strata::kernels::layout::Iq4Nl::bytes, "iq4_nl layout");
static_assert(offsetof(block_iq4_nl, qs) == strata::kernels::layout::Iq4Nl::qs, "iq4_nl.qs");
static_assert(sizeof(block_iq4_xs) == strata::kernels::layout::Iq4Xs::bytes, "iq4_xs layout");
static_assert(offsetof(block_iq4_xs, scales_h) == strata::kernels::layout::Iq4Xs::scales_h, "iq4_xs.scales_h");
static_assert(offsetof(block_iq4_xs, scales_l) == strata::kernels::layout::Iq4Xs::scales_l, "iq4_xs.scales_l");
static_assert(offsetof(block_iq4_xs, qs) == strata::kernels::layout::Iq4Xs::qs, "iq4_xs.qs");
#endif
