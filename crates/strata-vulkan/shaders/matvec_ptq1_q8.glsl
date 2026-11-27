// y[t][r] = sum_k W[r][k] * x[t][k] for t < ROWS, the weights in the file's own PTQ1_0 form (28-byte blocks of 128 trits: words 0..5 the 24 bytes
// `qs` (five trits per byte, base 3), word 6 the two `qh` bytes (low half) and the f16 scale (high half)), the activations the int8 rows of
// `quant_q8.comp`. Element order of a block (`strata_gguf::ptq1_0_trits`): elements 0..79 are `qs[0..16]` (trit n of byte m is element 16 n + m),
// 80..119 are `qs[16..24]` (80 + 8 n + m), 120..127 are `qh` (120 + 2 n + h).
// One lane decodes a whole block (no lane roles, so the wave never diverges): eight lanes per output row take the row's blocks in turn (a row of 40 or
// 136 blocks divides evenly), four rows per subgroup, 32 rows per workgroup. A word of four bytes is decoded at once in 16-bit lanes (a byte
// times 3 stays below 2^16: trit n of a byte v is (3 q_n) >> 8 with q_0 = v, q_(n+1) = (3 q_n) & 255) into the `t + 1` of the four bytes in one int,
// so one dot4 with four consecutive activations gives sum (t + 1) a; the `sum a` term (sum t a = sum (t + 1) a - sum a) is the activation meta's second
// value per 32-value unit. W [n][k / 128][7 words], k a multiple of 128, y [ROWS][n]; dispatch (n + 31) / 32 workgroups.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint n; uint k; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufW { uint w[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufQ { uvec4 xq[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufM { vec2 meta[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufY { float y[]; };
void main() {
    const uint lane = gl_SubgroupInvocationID;
    const uint row = gl_WorkGroupID.x * 32u + gl_SubgroupID * 4u + (lane >> 3u);
    const uint l8 = lane & 7u;
    const bool live = row < pc.n;
    const uint units = pc.k / 32u;
    const uint nblk = pc.k / 128u;
    const uint rowBase = row * nblk * 7u;
    float acc[ROWS];
    for (uint t = 0u; t < ROWS; ++t) { acc[t] = 0.0; }
    for (uint b = l8; live && b < nblk; b += 8u) {
        const uint base = rowBase + b * 7u;
        const uint w6 = w[base + 6u];
        const float d = unpackHalf2x16(w6).y;
        uint wd[6];
        [[unroll]] for (uint i = 0u; i < 6u; ++i) { wd[i] = w[base + i]; }
        // `t + 1` of every trit as packed bytes: tp[0..19] the stage-1 words 0..3 (trit n of word i at 5 i + n, elements 16 n + 4 i + 0..3), tp[20..29] the
        // stage-2 words 4 and 5 (5 (i - 4) + n + 20, elements 80 + 8 n + 4 (i - 4) + 0..3)
        int tp[30];
        [[unroll]] for (uint i = 0u; i < 6u; ++i) {
            uint we = wd[i] & 0x00FF00FFu;
            uint wo = (wd[i] >> 8u) & 0x00FF00FFu;
            [[unroll]] for (uint n = 0u; n < 5u; ++n) {
                const uint me = we * 3u;
                const uint mo = wo * 3u;
                we = me & 0x00FF00FFu;
                wo = mo & 0x00FF00FFu;
                tp[5u * i + n] = int(((me >> 8u) & 0x00030003u) | (mo & 0x03000300u));
            }
        }
        // the qh trits packed like the activation bytes 24..31 of unit 3: (n, h) = (0,0) (0,1) (1,0) (1,1) and (2,0) (2,1) (3,0) (3,1)
        int qa = 0;
        int qb = 0;
        {
            uint v0 = w6 & 0xFFu;
            uint v1 = (w6 >> 8u) & 0xFFu;
            [[unroll]] for (uint n = 0u; n < 4u; ++n) {
                const uint m0 = v0 * 3u;
                const uint m1 = v1 * 3u;
                v0 = m0 & 0xFFu;
                v1 = m1 & 0xFFu;
                const int pair = int((m0 >> 8u) | ((m1 >> 8u) << 8u));
                if (n < 2u) { qa |= pair << (16u * n); } else { qb |= pair << (16u * (n - 2u)); }
            }
        }
        const uint gu = b * 4u;
        [[unroll]] for (uint t = 0u; t < ROWS; ++t) {
            // the block's eight activation vectors (four units of 32, two halves each)
            uvec4 xa[8];
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                xa[2u * u] = xq[(t * units + gu + u) * 2u];
                xa[2u * u + 1u] = xq[(t * units + gu + u) * 2u + 1u];
            }
            int s0 = 0;
            int s1 = 0;
            int s2 = 0;
            int s3 = 0;
            // stage 1: element e = 16 n + 4 i: unit n >> 1, half (n & 1), word i of that vector
            [[unroll]] for (uint i = 0u; i < 4u; ++i) {
                s0 += dotPacked4x8EXT(int(xa[0][i]), tp[5u * i + 0u]) + dotPacked4x8EXT(int(xa[1][i]), tp[5u * i + 1u]);
                s1 += dotPacked4x8EXT(int(xa[2][i]), tp[5u * i + 2u]) + dotPacked4x8EXT(int(xa[3][i]), tp[5u * i + 3u]);
                s2 += dotPacked4x8EXT(int(xa[4][i]), tp[5u * i + 4u]);
            }
            // stage 2: element e = 80 + 8 n + 4 q (q = i - 4): units 2 (n 0, 1) and 3 (n 2, 3, 4); (e & 31) >> 2 = 4 + 2 (n & 1) + q within unit 2's two vectors
            [[unroll]] for (uint q = 0u; q < 2u; ++q) {
                const int a0 = int(xa[5][q]);          // unit 2, half 1: elements 80 + 4 q (n = 0)
                const int a1 = int(xa[5][2u + q]);     // elements 88 + 4 q (n = 1)
                s2 += dotPacked4x8EXT(a0, tp[20u + 5u * q + 0u]) + dotPacked4x8EXT(a1, tp[20u + 5u * q + 1u]);
                s3 += dotPacked4x8EXT(int(xa[6][q]), tp[20u + 5u * q + 2u]);      // elements 96 + 4 q
                s3 += dotPacked4x8EXT(int(xa[6][2u + q]), tp[20u + 5u * q + 3u]); // 104 + 4 q
                s3 += dotPacked4x8EXT(int(xa[7][q]), tp[20u + 5u * q + 4u]);      // 112 + 4 q
            }
            s3 += dotPacked4x8EXT(int(xa[7][2u]), qa) + dotPacked4x8EXT(int(xa[7][3u]), qb);
            float sum = 0.0;
            float corr = 0.0;
            [[unroll]] for (uint u = 0u; u < 4u; ++u) {
                const vec2 m = meta[t * units + gu + u];
                const int s = u == 0u ? s0 : (u == 1u ? s1 : (u == 2u ? s2 : s3));
                sum += m.x * float(s);
                corr += m.x * m.y;
            }
            acc[t] += d * (sum - corr);
        }
    }
    for (uint t = 0u; t < ROWS; ++t) {
        float a = acc[t];
        a += subgroupShuffleXor(a, 1u);
        a += subgroupShuffleXor(a, 2u);
        a += subgroupShuffleXor(a, 4u);
        if (l8 == 0u && live) { y[t * pc.n + row] = a; }
    }
}
