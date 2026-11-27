// Per-side cell formats: KV_KQ4/KV_VQ4 4-bit (offset binary: nibble n of a 32-bit word is element n of its 8, value = (nibble - 8) * scale, a row
// of 256 is 32 words), KV_KI8/KV_VI8 int8; both quantised kinds carry one f32 scale per (cell, KV head) row in the scale bindings (KV_SC).
// KV_Q4: 4-bit K and V; KV_I8: int8 K and V; KV_K8V4: int8 K, 4-bit V (the reference engine's `K8V4`).
#if defined(KV_K8V4)
#define KV_KI8
#define KV_VQ4
#define KV_SC
#elif defined(KV_Q4)
#define KV_KQ4
#define KV_VQ4
#define KV_SC
#elif defined(KV_I8)
#define KV_KI8
#define KV_VI8
#define KV_SC
#endif
#if defined(KV_KI8) || defined(KV_VI8)
#extension GL_EXT_shader_8bit_storage : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#endif
#ifdef KV_F16
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
#define KV_T float16_t
#define KV4_T f16vec4
#define V4_T f16vec4
#else
#ifdef KV_KI8
#define KV4_T i8vec4
#elif !defined(KV_KQ4)
#define KV4_T vec4
#endif
#ifdef KV_VI8
#define V4_T i8vec4
#else
#define V4_T vec4
#endif
#ifdef KV_VI8
#define KV_T int8_t
#elif !defined(KV_VQ4)
#define KV_T float
#endif
#endif
#extension GL_KHR_cooperative_matrix : enable
#extension GL_KHR_memory_scope_semantics : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_16bit_storage : enable
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_shuffle : enable
#extension GL_KHR_shader_subgroup_vote : enable
#extension GL_EXT_control_flow_attributes : enable

// Causal GQA prompt attention on the matrix cores, head dimension 256 (ADR 0047): flash attention with an online softmax.
// A workgroup (8 subgroups of 32 lanes) takes 128 query rows of one KV head (rows are (token, head-in-group) pairs, row r = t * G + g, so
// the K and V tiles it stages are shared by G heads and several tokens); each subgroup owns 16 of the rows and the whole output width.
// Cells are visited in blocks of 32: K and V are staged as f16 in shared memory (the cache stays f32), S = Q K^T and O += P V run as 16x16x16
// cooperative matrices with f32 accumulation, the softmax runs on the lanes, and the output accumulators are rescaled per row by
// elementwise multiplication with a tile that holds the row factor in every column.
// qg f16 [n_kv][Rpad][256] (q_pack.comp); kc, vc f32 [cell][n_kv][256]; og f32 [n_kv][Rpad][256], normalised.

// With PART (deep caches): the cells are split over gl_WorkGroupID.z ranges of pc.split cells, each workgroup writes its un-normalised
// accumulator (pacc [z][n_kv][Rpad][256]) and its per-row (max, sum) (pml [z][n_kv][Rpad][2]); attention_coop_merge.comp combines them
// into og. Without it one workgroup walks all the cells and writes og normalised.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint n_head; uint n_kv; uint pos0; uint T; uint R; uint Rpad; float scale; uint split; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufQ { float16_t qg[]; };
#ifdef KV_KQ4
layout(set = 0, binding = 1, std430) readonly buffer BufK { uint kcw[]; };
#else
layout(set = 0, binding = 1, std430) readonly buffer BufK { KV4_T kc4[]; };
#endif
#ifdef KV_VQ4
layout(set = 0, binding = 2, std430) readonly buffer BufV { uint vcw[]; };
#else
layout(set = 0, binding = 2, std430) readonly buffer BufV { V4_T vc4[]; };
#endif
#ifdef PART
layout(set = 0, binding = 3, std430) writeonly buffer BufO { float pacc[]; };
layout(set = 0, binding = 4, std430) writeonly buffer BufM { float pml[]; };
#ifdef KV_SC
layout(set = 0, binding = 5, std430) readonly buffer BufKS { float ks[]; };
layout(set = 0, binding = 6, std430) readonly buffer BufVS { float vs[]; };
#endif
#else
layout(set = 0, binding = 3, std430) writeonly buffer BufO { float og[]; };
#ifdef KV_SC
layout(set = 0, binding = 4, std430) readonly buffer BufKS { float ks[]; };
layout(set = 0, binding = 5, std430) readonly buffer BufVS { float vs[]; };
#endif
#endif

const uint HD = 256u;
const uint KS = HD + 8u;                       // halves per staged cell row (padded)
shared float16_t shK[32 * KS];
shared float16_t shV[32 * KS];
shared float shS[8][16 * 32];
shared float16_t shP[8][16 * 32];

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint sg = gl_SubgroupID;
    const uint lane = gl_SubgroupInvocationID;
    const uint kvh = gl_WorkGroupID.x;
    const uint r0 = gl_WorkGroupID.y * 128u;
    const uint G = pc.n_head / pc.n_kv;
    const uint rowBase = r0 + sg * 16u;
    // the cells this workgroup must see: up to the last valid row's causal limit
    const uint rLast = min(r0 + 127u, pc.R - 1u);
    const uint ncellMax = pc.pos0 + rLast / G + 1u;
    // this lane's row of the softmax: lanes 2i and 2i+1 share row i
    const uint srow = lane >> 1u;
    const uint half_ = lane & 1u;
    const uint limit = pc.pos0 + (rowBase + srow) / G;     // last cell this row may see
    float m = -3.0e38;
    float l = 0.0;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[16];
    [[unroll]] for (uint i = 0u; i < 16u; ++i) {
        acc[i] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    }
    const uint qOff = (kvh * pc.Rpad + rowBase) * HD;

#ifdef PART
    const uint cLo = gl_WorkGroupID.z * pc.split;
    const uint cHi = min(cLo + pc.split, ncellMax);
#else
    const uint cLo = 0u;
    const uint cHi = ncellMax;
#endif
    for (uint cb = cLo; cb < cHi; cb += 32u) {
        // stage K and V (f32 -> f16): 32 cells x 64 vec4 each
        for (uint idx = tid; idx < 32u * 64u; idx += 256u) {
            const uint cell = idx >> 6u;
            const uint d4 = idx & 63u;
            vec4 kv = vec4(0.0);
            vec4 vv = vec4(0.0);
            if (cb + cell < cHi) {
                const uint src = ((cb + cell) * pc.n_kv + kvh) * (HD / 4u) + d4;
#ifdef KV_SC
                const uint row = (cb + cell) * pc.n_kv + kvh;
#endif
#ifdef KV_KQ4
                const uint wk = kcw[row * 32u + (d4 >> 1u)] >> ((d4 & 1u) * 16u);
                kv = vec4(float(wk & 15u) - 8.0, float((wk >> 4u) & 15u) - 8.0, float((wk >> 8u) & 15u) - 8.0, float((wk >> 12u) & 15u) - 8.0) * ks[row];
#elif defined(KV_KI8)
                kv = vec4(kc4[src]) * ks[row];
#else
                kv = vec4(kc4[src]);
#endif
#ifdef KV_VQ4
                const uint wv = vcw[row * 32u + (d4 >> 1u)] >> ((d4 & 1u) * 16u);
                vv = vec4(float(wv & 15u) - 8.0, float((wv >> 4u) & 15u) - 8.0, float((wv >> 8u) & 15u) - 8.0, float((wv >> 12u) & 15u) - 8.0) * vs[row];
#elif defined(KV_VI8)
                vv = vec4(vc4[src]) * vs[row];
#else
                vv = vec4(vc4[src]);
#endif
            }
            const uint dst = cell * KS + d4 * 4u;
            shK[dst] = float16_t(kv.x); shK[dst + 1u] = float16_t(kv.y); shK[dst + 2u] = float16_t(kv.z); shK[dst + 3u] = float16_t(kv.w);
            shV[dst] = float16_t(vv.x); shV[dst + 1u] = float16_t(vv.y); shV[dst + 2u] = float16_t(vv.z); shV[dst + 3u] = float16_t(vv.w);
        }
        barrier();
        // S = Q K^T for this subgroup's 16 rows x 32 cells
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s0 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> s1 = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        [[unroll]] for (uint kk = 0u; kk < 16u; ++kk) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0, b1;
            coopMatLoad(a, qg, qOff + kk * 16u, HD, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b0, shK, kk * 16u, KS, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, shK, 16u * KS + kk * 16u, KS, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(a, b0, s0);
            s1 = coopMatMulAdd(a, b1, s1);
        }
        coopMatStore(s0, shS[sg], 0u, 32u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatStore(s1, shS[sg], 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        // softmax: this lane takes 16 of the row's 32 columns
        float mx = -3.0e38;
        float sv[16];
        [[unroll]] for (uint c = 0u; c < 16u; ++c) {
            const uint col = half_ * 16u + c;
            const bool ok = cb + col <= limit && cb + col < cHi;
            sv[c] = ok ? shS[sg][srow * 32u + col] * pc.scale : -3.0e38;
            mx = max(mx, sv[c]);
        }
        mx = max(mx, subgroupShuffleXor(mx, 1u));
        const float mNew = max(m, mx);
        float sum = 0.0;
        [[unroll]] for (uint c = 0u; c < 16u; ++c) {
            const uint col = half_ * 16u + c;
            const float p = (cb + col <= limit && cb + col < cHi) ? exp(sv[c] - mNew) : 0.0;
            shP[sg][srow * 32u + col] = float16_t(p);
            sum += p;
        }
        sum += subgroupShuffleXor(sum, 1u);
        const float alpha = exp(m - mNew);
        l = l * alpha + sum;
        m = mNew;
        // every lane has read its S values: the rescale tile reuses the S tile
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        // the rescale tile: every column of row srow holds alpha
        [[unroll]] for (uint c = 0u; c < 8u; ++c) { shS[sg][srow * 16u + half_ * 8u + c] = alpha; }
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pa0, pa1;
        coopMatLoad(pa0, shP[sg], 0u, 32u, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(pa1, shP[sg], 16u, 32u, gl_CooperativeMatrixLayoutRowMajor);
        // the rescale is the identity when no row of the subgroup raised its max (most blocks once the max has settled)
        if (subgroupAny(alpha != 1.0)) {
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> at;
            coopMatLoad(at, shS[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint i = 0u; i < 16u; ++i) { acc[i] = acc[i] * at; }
        }
        [[unroll]] for (uint i = 0u; i < 16u; ++i) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> v0, v1;
            coopMatLoad(v0, shV, i * 16u, KS, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(v1, shV, 16u * KS + i * 16u, KS, gl_CooperativeMatrixLayoutRowMajor);
            acc[i] = coopMatMulAdd(pa0, v0, acc[i]);
            acc[i] = coopMatMulAdd(pa1, v1, acc[i]);
        }
        barrier();
    }
#ifdef PART
    // the partial: un-normalised accumulator, and the row's (max, sum) from the lane pair that owns the row
    const uint pz = gl_WorkGroupID.z * pc.n_kv * pc.Rpad;
    if (half_ == 0u) {
        const uint mlb = ((pz + kvh * pc.Rpad) + rowBase + srow) * 2u;
        pml[mlb] = m;
        pml[mlb + 1u] = l;
    }
    [[unroll]] for (uint i = 0u; i < 16u; ++i) {
        coopMatStore(acc[i], pacc, pz * HD + qOff + i * 16u, HD, gl_CooperativeMatrixLayoutRowMajor);
    }
#else
    // normalise by 1 / l and store
    const float inv = 1.0 / l;
    [[unroll]] for (uint c = 0u; c < 8u; ++c) { shS[sg][srow * 16u + half_ * 8u + c] = inv; }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> it;
    coopMatLoad(it, shS[sg], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
    [[unroll]] for (uint i = 0u; i < 16u; ++i) {
        acc[i] = acc[i] * it;
        coopMatStore(acc[i], og, qOff + i * 16u, HD, gl_CooperativeMatrixLayoutRowMajor);
    }
#endif
}
