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
    return 0;
}
