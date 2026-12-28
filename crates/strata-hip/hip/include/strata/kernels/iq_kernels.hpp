// include/strata/kernels/iq_kernels.hpp - the i-quant formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
// IQ4_NL) and Q2_0 on the GPU for the IQ2_XS / IQ3_XXS model files, and Q4_K / Q5_K / Q5_1 / Q8_0 for Unsloth's
// UD-Q4_K_XL (gate/up Q4_K or Q5_K, down Q5_1 or Q8_0, a Q8_0 embedding).
//
// The block layouts, codebook grids and dot products are llama.cpp's (ggml-common.h, ggml-cuda/vecdotq.cuh,
// ggml-cuda/dequantize.cuh; MIT, see third_party/ggml/LICENSE and VERSION.txt), so a weight means exactly what it
// means in llama.cpp.  Activations are q8_1 (32 values, fp16 scale and fp16 sum), the llama.cpp CUDA contract.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// A launch helper rejects a bad argument or unsupported kind by throwing `strata::validate::HipFailure{code}` (validate.h:
// the validation class 2001..=2011 or the actual HIP error), never by terminating the process. The C entry points catch
// it and return `code`.

/// ggml type ids handled here.
bool iq_supported(int ggml_type) noexcept;
/// Bytes of one row of `n` values of `ggml_type` (n a multiple of the type's block).
size_t iq_row_bytes(int ggml_type, int64_t n) noexcept;

/// y[c][r] = W[r] . x[c] for `ncols` columns of q8_1 activations (x stride n_in/32 blocks per column).
void iq_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

/// Whether `iq_mmvq_ids` has a kernel for the type (the i-quants, Q4_1, Q5_1).
bool iq_mmvq_ids_supported(int ggml_type) noexcept;
/// The expert-indexed `iq_mmvq`: token t (of `ntok`) multiplies the expert `ids[t * id_stride + id_slot]` (matrices
/// `per_expert_bytes` apart from `w`) by its q8_1 activation row (all tokens read row 0 when `broadcast`); `y` row t
/// gets `n_out` values.  Each row equals the plain `iq_mmvq` result.
void iq_mmvq_ids(int ggml_type, const void* w, size_t per_expert_bytes, const void* x_q8_1, bool broadcast, float* y,
                 int n_in, int n_out, const int* ids, int id_stride, int id_slot, int ntok, void* stream);

/// Grouped experts for prompt chunks: `iq_group_build` sorts the `n_pairs` (token, slot) pair ids by expert (`ids[pair]`) into `perm` and cuts
/// the runs into tiles of up to 8 pairs (`tiles`: 3 i32 each, at most `iq_group_max_tiles`; `*n_tiles` the count); `iq_mmvq_grouped` multiplies
/// each tile's expert by its pairs' q8_1 activation rows (pair p reads row `p / x_div`) into `y[p * n_out + row]`.
bool iq_grouped_supported(int ggml_type) noexcept;
int iq_group_max_tiles(int n_pairs, int experts);
void iq_group_build(const int32_t* ids, int n_pairs, int experts, int32_t* perm, void* tiles, int32_t* n_tiles, void* stream);
void iq_mmvq_grouped(int ggml_type, const void* w, const void* const* table, size_t per_expert_bytes, const void* x_q8_1, int x_div, float* y, int n_in, int n_out,
                     const int32_t* perm, const void* tiles, const int32_t* n_tiles, int max_tiles, void* stream);

/// Dequantize `n` contiguous values (n a multiple of 256) to fp16 / fp32.
void iq_dequant_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream);

}  // namespace strata::kernels
