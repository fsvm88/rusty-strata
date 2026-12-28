// The prefill GEMM's BLAS calls (ADR 0030), in their own translation unit: the hipBLASLt headers do not mix with the
// project's HIP compatibility shims (kernels.hip, native_mmvq.cu), so this file is built without them.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <rocblas/rocblas.h>

#include "include/strata/kernels/validate.h"

namespace val = strata::validate;

#include <cstddef>
#include <map>
#include <tuple>

extern "C" {

// The prefill GEMM (ADR 0030): hipBLASLt (tuned gfx1201 kernels) with a per-shape plan cache, rocBLAS as the fallback.
struct BlasCtx {
    rocblas_handle rb = nullptr;
    hipblasLtHandle_t lt = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    struct Plan {
        hipblasLtMatmulDesc_t op = nullptr;
        hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
        hipblasLtMatmulAlgo_t algo;
        bool ok = false;
    };
    std::map<std::tuple<int, int, int>, Plan> plans;
};

int strata_hip_blas_create(void** out, void* stream) {
    STRATA_REQUIRE(out != nullptr, val::kNull);
    auto* ctx = new BlasCtx();
    rocblas_handle rb = nullptr;
    if (rocblas_create_handle(&rb) != rocblas_status_success) {
        delete ctx;
        return int(hipErrorInitializationError);
    }
    if (rocblas_set_stream(rb, reinterpret_cast<hipStream_t>(stream)) != rocblas_status_success) {
        rocblas_destroy_handle(rb);
        delete ctx;
        return int(hipErrorInitializationError);
    }
    ctx->rb = rb;
    hipblasLtHandle_t lt = nullptr;
    if (hipblasLtCreate(&lt) == HIPBLAS_STATUS_SUCCESS) {
        ctx->lt = lt;
        ctx->ws_bytes = size_t(64) << 20;
        if (hipMalloc(&ctx->ws, ctx->ws_bytes) != hipSuccess) {
            ctx->ws = nullptr;
            ctx->ws_bytes = 0;
        }
    }
    *out = ctx;
    return 0;
}

void strata_hip_blas_destroy(void* h) {
    if (h == nullptr) return;
    auto* ctx = static_cast<BlasCtx*>(h);
    for (auto& kv : ctx->plans) {
        if (kv.second.op) hipblasLtMatmulDescDestroy(kv.second.op);
        if (kv.second.a) hipblasLtMatrixLayoutDestroy(kv.second.a);
        if (kv.second.b) hipblasLtMatrixLayoutDestroy(kv.second.b);
        if (kv.second.c) hipblasLtMatrixLayoutDestroy(kv.second.c);
    }
    if (ctx->lt) hipblasLtDestroy(ctx->lt);
    if (ctx->ws) hipFree(ctx->ws);
    if (ctx->rb) rocblas_destroy_handle(ctx->rb);
    delete ctx;
}

static BlasCtx::Plan& lt_plan(BlasCtx* ctx, int m, int n, int k) {
    auto key = std::make_tuple(m, n, k);
    auto it = ctx->plans.find(key);
    if (it != ctx->plans.end()) {
        return it->second;
    }
    BlasCtx::Plan p;
    hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    bool ok = ctx->lt != nullptr && ctx->ws != nullptr;
    ok = ok && hipblasLtMatmulDescCreate(&p.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS;
    ok = ok && hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)) == HIPBLAS_STATUS_SUCCESS;
    ok = ok && hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)) == HIPBLAS_STATUS_SUCCESS;
    ok = ok && hipblasLtMatrixLayoutCreate(&p.a, HIP_R_16F, k, m, k) == HIPBLAS_STATUS_SUCCESS;
    ok = ok && hipblasLtMatrixLayoutCreate(&p.b, HIP_R_16F, k, n, k) == HIPBLAS_STATUS_SUCCESS;
    ok = ok && hipblasLtMatrixLayoutCreate(&p.c, HIP_R_32F, m, n, m) == HIPBLAS_STATUS_SUCCESS;
    if (ok) {
        hipblasLtMatmulPreference_t pref = nullptr;
        ok = hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS;
        if (ok) {
            size_t ws = ctx->ws_bytes;
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
            hipblasLtMatmulHeuristicResult_t res[1];
            int count = 0;
            ok = hipblasLtMatmulAlgoGetHeuristic(ctx->lt, p.op, p.a, p.b, p.c, p.c, pref, 1, res, &count) == HIPBLAS_STATUS_SUCCESS &&
                 count > 0;
            if (ok) {
                p.algo = res[0].algo;
            }
            hipblasLtMatmulPreferenceDestroy(pref);
        }
    }
    p.ok = ok;
    return ctx->plans.emplace(key, p).first->second;
}

// Column-major C (m x n, f32) = op(A) * B with A an fp16 k x m matrix (transposed) and B an fp16 k x n matrix, f32 accumulation.
int strata_hip_gemm_f16(void* h, int m, int n, int k, const void* a, const void* b, void* c) {
    STRATA_REQUIRE(h != nullptr && a != nullptr && b != nullptr && c != nullptr, val::kNull);
    STRATA_REQUIRE(val::positive(m) && val::positive(n) && val::positive(k), val::kPositive);
    // m, n and k are signed-int dimensions; check both products in int, not size_t.
    STRATA_REQUIRE(m <= 0x7fffffff / k && k <= 0x7fffffff / n, val::kOverflow);
    auto* ctx = static_cast<BlasCtx*>(h);
    const float alpha = 1.0f, beta = 0.0f;
    BlasCtx::Plan& p = lt_plan(ctx, m, n, k);
    if (p.ok) {
        hipStream_t stream = nullptr;
        rocblas_get_stream(ctx->rb, &stream);
        const hipblasStatus_t st = hipblasLtMatmul(ctx->lt, p.op, &alpha, a, p.a, b, p.b, &beta, c, p.c, c, p.c, &p.algo, ctx->ws,
                                                   ctx->ws_bytes, stream);
        if (st == HIPBLAS_STATUS_SUCCESS) {
            return 0;
        }
    }
    const rocblas_status st = rocblas_gemm_ex(ctx->rb, rocblas_operation_transpose, rocblas_operation_none, m, n, k, &alpha, a,
                                              rocblas_datatype_f16_r, k, b, rocblas_datatype_f16_r, k, &beta, c, rocblas_datatype_f32_r,
                                              m, c, rocblas_datatype_f32_r, m, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    return int(st);
}

}  // extern "C"
