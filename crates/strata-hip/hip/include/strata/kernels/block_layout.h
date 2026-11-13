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
#endif
