#pragma once

#include <cstddef>

namespace strata::kernels {

// Launch helpers throw `strata::validate::HipFailure{code}` (validate.h) for a malformed argument, an unsupported kind
// or a HIP launch error; the C entry points catch it and return `code` instead of collapsing it to a generic error.

// Native GGUF Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL
// and IQ4_XS / CUDA Q8_1 adapters, pinned to llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, sm_120 generic MMVQ.
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1..8
// (plan v0.3 P3). Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out,
// bitwise equal to a single-column call.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q5_0/Q8_0/IQ4_NL,
// 64 for Q2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements.
// Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
// Returns 0 for an invalid shape (including n_in * ncols past INT_MAX).
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

/// S19-R146: whether small-K rows run on `native_small_k_rows_kernel` (every warp its own rows; the same bits as
/// `native_small_mmvq_kernel`). Process-wide; STRATA_SMALLK_ROWS=0 starts it off.
void native_mmvq_set_small_k_rows(bool on);
bool native_mmvq_small_k_rows();

// One quantization may serve multiple weight matrices sharing the same input.
// Q8_1 stores FP16 scale and FP16 warp sum of the ORIGINAL float inputs; it does
// not reconstruct that sum from the quantized integers.
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols,
                          void* stream);

// Ternary Bonsai decode lane: the Hadamard transform `H (D v)` and the Q8_1 quantisation of `rows` rows in one launch. `v` is the
// RMS-normed row (`raw`, when not null, also receives the normed row), the row reordered by [hd, nk, rep] -> [hd, rep, nk]
// (`hd` > 0; `y` must not alias `x`), or `silu(gate) * up`. `signs` may be null (identity). `y` is Q8_1 rows of `width`.
// `res`, when not null, is added to `x` first (the residual stream); `sum_out`, when not null, receives that sum (it must not
// alias `x` or `res`). Every workgroup of a row sums the whole row's squares; each transforms one Hadamard block.
void native_norm_had_quantize_q8_1(const float* x, const float* res, const float* gain, float eps, const float* signs,
                                   int width, int block, float* raw, float* sum_out, void* y, int rows, void* stream,
                                   bool q128 = false);
void native_had_quantize_q8_1(const float* x, const float* signs, int width, int block, int hd, int nk, int rep, void* y,
                              int rows, void* stream, bool q128 = false);
void native_silu_had_quantize_q8_1(const float* gate, const float* up, const float* signs, int width, int block, void* y,
                                   int rows, void* stream, bool q128 = false);

// The prompt-chunk product on the ternary types with the int8 matrix cores (Q2_0 = type 42, PQ2_0 = 142): `y[t * n_out + r]` for
// `ntok` Q8_1 activation rows; `n_in % 128 == 0` and `n_out % 64 == 0`.
// `partial` (when not null) holds `split_max` planes of `ntok * n_out` floats for the split-K form used with few tokens.
void native_mmq(int ty, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ntok, void* stream,
                float* partial = nullptr, int split_max = 1);

// Prompt chunks: activations with one scale per 128 values (144-byte blocks) and the matrix-core product on them.
void native_quantize_q8_128(const float* x, void* y, int n_in, int ntok, void* stream);
void native_mmq128(int ty, const void* weights, const void* x_q128, float* y, int n_in, int n_out, int ntok, void* stream,
                   float* partial = nullptr, int split_max = 1);

void native_silu_mul_quantize_q8_1(const float* gate, const float* up, void* x_q8_1, int n_in, int ncols, void* stream);

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

// Convenience composition: caller owns scratch sized by native_q8_1_bytes.
void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

// Expert-indexed single-column launch (ADR 0029): row t of `ntok` reads expert ids[t * id_stride + id_slot].
bool native_mmvq_ids_supported(int ggml_type) noexcept;
void native_mmvq_ids_f32(int ggml_type, const void* weights, const float* x, bool broadcast, void* scratch_q8_1, const int* ids,
                         int id_stride, int id_slot, float* y, int n_in, int n_out, int ntok, std::size_t per_expert_bytes,
                         void* stream);

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine: Q4_0=2, Q5_0=6, Q8_0=8, Q3_K=11, Q4_K=12, Q5_K=13,
// Q6_K=14, IQ4_NL=20, IQ4_XS=23, Q2_0=42. Unsupported IDs throw
// `HipFailure` in the launch helpers; only the capability query returns false.
bool native_mmvq_supported(int ggml_type) noexcept;
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);
/// S26 STRATA_LFUSE: native_mmvq(w1 -> y1) and native_mmvq(w2 -> y2), same type / shape / input, in ONE launch,
/// bitwise the two calls. Returns false (nothing launched) where that is not the case (Q8_0, 2-8 columns only). The Ternary
/// Bonsai types (Q2_0 42, PQ2_0 142) take one column and a second row count `n_out2` (0: the same as `n_out`); they never
/// decline (they run the two matrices singly where the pair cannot be launched).
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int n_out2, int ncols, void* stream);
// Three matrices on one quantised row in one launch (the Ternary Bonsai decode, Q2_0 or PQ2_0: q, k and v of an attention layer): each
// output is that matrix's own one-column result, bit for bit. False for another type (nothing launched).
bool native_mmvq_triple(int ggml_type, const void* w1, const void* w2, const void* w3, const void* x_q8_1, float* y1, float* y2,
                        float* y3, int n_in, int n1, int n2, int n3, void* stream);

} // namespace strata::kernels
