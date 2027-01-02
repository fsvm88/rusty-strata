// The tiled form of `kquant_matvec_t` (S19-R194): one workgroup computes 8 matrix rows for up to TILE activation rows, so a
// weight item is read and decoded once for all of them. GLSL exception of ADR 0061 (integer dot product).
//
// Same bindings and push constants as `kquant_matvec_t`; grid [ceil(rows / 8), ceil(T / TILE), 1]. Every output is
// bit-identical to `kquant_matvec` on that row: the lane assignment, the item order, the reduction tree and each item's
// final f32 expression are those of `kquant_matvec_t.glsl`. Keep them in step: an expression reassociated here, or a
// factor such as d * da taken out of it, changes the low bits.
//
// `n` (the rows this workgroup has, TILE or fewer in the last one) is uniform. Every per-row loop is unrolled with a
// test of `n`, so `acc` stays in registers and no activation past row T is read.
#define KQ_NO_MAIN
#include "kquant_matvec_t.glsl"

shared float tred[256 * TILE];

float acc[TILE];
uint n_rows_here;
uint tok0;
uint blocks;

#define EACH_ROW(k) [[unroll]] for (uint k = 0u; k < uint(TILE); ++k) if (k < n_rows_here)

void q4_k_q5_k_add(uint au[8], float d, float dmin, uvec2 dm, uint b, uint j, uint hi) {
    EACH_ROW(k) {
        const uint ab = (tok0 + k) * blocks + b;
        int tot = 0;
        int sa = 0;
        [[unroll]] for (uint q = 0u; q < 8u; q++) {
            const uint aw = qa[ab * 64u + j * 16u + hi * 8u + q];
            tot += dotPacked4x8EXT(int(au[q]), int(aw));
            sa += dotPacked4x8EXT(int(0x01010101u), int(aw));
        }
        acc[k] += da[ab] * (d * float(int(dm.x) * tot) - dmin * float(int(dm.y) * sa));
    }
}

void q4_k_tile(uint blk, uint b, uint sub) {
    const float d = f16_low(byte_word(blk));
    const float dmin = f16_low(byte_word(blk + 2u));
    const uvec2 dm = k4_scale_min(blk, sub);
    const uint j = sub >> 1u;
    const uint hi = sub & 1u;
    uint au[8];
    [[unroll]] for (uint q = 0u; q < 8u; q++) {
        au[q] = nibbles(byte_word(blk + 16u + j * 32u + 4u * q), hi == 1u);
    }
    q4_k_q5_k_add(au, d, dmin, dm, b, j, hi);
}

void q5_k_tile(uint blk, uint b, uint sub) {
    const float d = f16_low(byte_word(blk));
    const float dmin = f16_low(byte_word(blk + 2u));
    const uvec2 dm = k4_scale_min(blk, sub);
    const uint j = sub >> 1u;
    const uint hi = sub & 1u;
    uint au[8];
    [[unroll]] for (uint q = 0u; q < 8u; q++) {
        const uint qw = byte_word(blk + 48u + j * 32u + 4u * q);
        const uint qhw = byte_word(blk + 16u + 4u * q);
        au[q] = nibbles(qw, hi == 1u) | (((qhw >> (2u * j + hi)) & 0x01010101u) << 4u);
    }
    q4_k_q5_k_add(au, d, dmin, dm, b, j, hi);
}

void q2_k_tile(uint blk, uint b, uint j) {
    const uint nn = j >> 3u;
    const uint s = (j & 7u) >> 1u;
    const uint half_ = j & 1u;
    const uint sc = kbyte(blk + j);
    uint au[4];
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        au[q] = (byte_word(blk + 16u + nn * 32u + half_ * 16u + 4u * q) >> (2u * s)) & 0x03030303u;
    }
    const uint dd = byte_word(blk + 80u);
    EACH_ROW(k) {
        const uint ab = (tok0 + k) * blocks + b;
        int tdot = 0;
        int sq = 0;
        [[unroll]] for (uint q = 0u; q < 4u; q++) {
            const uint aw = qa[ab * 64u + j * 4u + q];
            tdot += dotPacked4x8EXT(int(au[q]), int(aw));
            sq += dotPacked4x8EXT(int(0x01010101u), int(aw));
        }
        acc[k] += da[ab] * (f16_low(dd) * float(int(sc & 15u) * tdot) - f16_low(dd >> 16u) * float(int(sc >> 4u) * sq));
    }
}

void q6_k_tile(uint blk, uint b, uint j) {
    const uint nn = j >> 3u;
    const uint rem = j & 7u;
    const uint s = rem >> 1u;
    const uint l0 = (rem & 1u) * 16u;
    int sc = int(kbyte(blk + 192u + j));
    if (sc >= 128) {
        sc -= 256;
    }
    uint au[4];
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        const uint l = l0 + 4u * q;
        const uint qlw = byte_word(blk + nn * 64u + (s & 1u) * 32u + l);
        const uint nib = nibbles(qlw, s >= 2u);
        const uint qhw = byte_word(blk + 128u + nn * 32u + l);
        au[q] = nib | (((qhw >> (2u * s)) & 0x03030303u) << 4u);
    }
    const uint dw = byte_word(blk + 208u);
    EACH_ROW(k) {
        const uint ab = (tok0 + k) * blocks + b;
        int tdot = 0;
        int sq = 0;
        [[unroll]] for (uint q = 0u; q < 4u; q++) {
            const uint aw = qa[ab * 64u + j * 4u + q];
            tdot += dotPacked4x8EXT(int(au[q]), int(aw));
            sq += dotPacked4x8EXT(int(0x01010101u), int(aw));
        }
        acc[k] += f16_low(dw) * da[ab] * float(sc * (tdot - 32 * sq));
    }
}

void iq4_xs_tile(uint blk, uint b, uint kk) {
    const float d = f16_low(byte_word(blk));
    const uint sh = byte_word(blk + 2u) & 0xFFFFu;
    const uint sl = kbyte(blk + 4u + (kk >> 1u));
    const uint lo4 = (sl >> (4u * (kk & 1u))) & 15u;
    const uint hi2 = (sh >> (2u * kk)) & 3u;
    const int ls = int(lo4 | (hi2 << 4u)) - 32;
    uint lo[4];
    uint hi[4];
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        const uint qw = byte_word(blk + 8u + kk * 16u + 4u * q);
        lo[q] = kvpack(qw & 0x0F0F0F0Fu);
        hi[q] = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
    }
    EACH_ROW(k) {
        const uint ab = (tok0 + k) * blocks + b;
        int s = 0;
        [[unroll]] for (uint q = 0u; q < 4u; q++) {
            s += dotPacked4x8EXT(int(lo[q]), int(qa[ab * 64u + kk * 8u + q])) +
                dotPacked4x8EXT(int(hi[q]), int(qa[ab * 64u + kk * 8u + 4u + q]));
        }
        acc[k] += d * da[ab] * float(ls * s);
    }
}

void iq4_nl_tile(uint blk, uint b) {
    const float d = f16_low(byte_word(blk));
    uint lo[4];
    uint hi[4];
    [[unroll]] for (uint q = 0u; q < 4u; q++) {
        const uint qw = byte_word(blk + 2u + 4u * q);
        lo[q] = kvpack(qw & 0x0F0F0F0Fu);
        hi[q] = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
    }
    EACH_ROW(k) {
        const uint ab = (tok0 + k) * blocks + b;
        const float dall = d * da[ab];
        int s = 0;
        [[unroll]] for (uint q = 0u; q < 4u; q++) {
            s += dotPacked4x8EXT(int(lo[q]), int(qa[ab * 8u + q])) +
                dotPacked4x8EXT(int(hi[q]), int(qa[ab * 8u + 4u + q]));
        }
        acc[k] += dall * float(s);
    }
}

// One 32-value group of an IQ2_XXS or IQ3_XXS block against every row: the two grid words and two sign masks of each of
// its four parts.
void iq_xxs_add(uint g0[4], uint g1[4], uint m0[4], uint m1[4], float factor, float d, int ls, uint b, uint g) {
    EACH_ROW(k) {
        const uint ab = (tok0 + k) * blocks + b;
        const float dall = d * da[ab];
        int t = 0;
        [[unroll]] for (uint l = 0u; l < 4u; ++l) {
            const int a_lo = int(qa[ab * 64u + g * 8u + 2u * l]);
            const int a_hi = int(qa[ab * 64u + g * 8u + 2u * l + 1u]);
            t += dotPacked4x8EXT(int(g0[l]), a_lo) - 2 * dotPacked4x8EXT(int(g0[l]), a_lo & int(m0[l]))
                + dotPacked4x8EXT(int(g1[l]), a_hi) - 2 * dotPacked4x8EXT(int(g1[l]), a_hi & int(m1[l]));
        }
        acc[k] += factor * dall * float(ls * t);
    }
}

void iq2_xxs_tile(uint blk, uint b, uint g) {
    const float d = f16_low(byte_word(blk));
    const uint o = blk + 2u + 8u * g;
    const uint a0 = byte_word(o);
    const uint a1 = byte_word(o + 4u);
    const int ls = int(2u * (a1 >> 28u) + 1u);
    uint g0[4];
    uint g1[4];
    uint m0[4];
    uint m1[4];
    [[unroll]] for (uint l = 0u; l < 4u; ++l) {
        const uint idx = (a0 >> (8u * l)) & 0xFFu;
        g0[l] = kvt[IQ2_GRID_AT + 2u * idx];
        g1[l] = kvt[IQ2_GRID_AT + 2u * idx + 1u];
        const uint ks = kvt[IQ2_KSIGNS_AT + ((a1 >> (7u * l)) & 127u)];
        m0[l] = expand4(ks & 15u);
        m1[l] = expand4(ks >> 4u);
    }
    iq_xxs_add(g0, g1, m0, m1, 0.125, d, ls, b, g);
}

void iq3_xxs_tile(uint blk, uint b, uint g) {
    const float d = f16_low(byte_word(blk));
    const uint aux = byte_word(blk + 66u + 4u * g);
    const int ls = int(2u * (aux >> 28u) + 1u);
    uint g0[4];
    uint g1[4];
    uint m0[4];
    uint m1[4];
    [[unroll]] for (uint l = 0u; l < 4u; ++l) {
        const uint qoff = blk + 2u + g * 8u + 2u * l;
        g0[l] = kvt[IQ3_GRID_AT + kbyte(qoff)];
        g1[l] = kvt[IQ3_GRID_AT + kbyte(qoff + 1u)];
        const uint ks = kvt[IQ2_KSIGNS_AT + ((aux >> (7u * l)) & 127u)];
        m0[l] = expand4(ks & 15u);
        m1[l] = expand4(ks >> 4u);
    }
    iq_xxs_add(g0, g1, m0, m1, 0.25, d, ls, b, g);
}

void main() {
    const uint t = gl_LocalInvocationID.x;
    const uint lane = t & 31u;
    const uint row = gl_WorkGroupID.x * 8u + (t >> 5u);
    tok0 = gl_WorkGroupID.y * uint(TILE);
    if (tok0 >= pc.T || row >= pc.rows) {
        return;
    }
    n_rows_here = min(uint(TILE), pc.T - tok0);
    [[unroll]] for (uint k = 0u; k < uint(TILE); ++k) {
        acc[k] = 0.0;
    }
    blocks = pc.cols >> 8u;
    if (pc.kind == 0u) {
        const uint base = row * blocks * 144u;
        for (uint it = lane; it < blocks * 8u; it += 32u) {
            const uint b = it >> 3u;
            q4_k_tile(base + b * 144u, b, it - b * 8u);
        }
    } else if (pc.kind == 1u) {
        const uint base = row * blocks * 176u;
        for (uint it = lane; it < blocks * 8u; it += 32u) {
            const uint b = it >> 3u;
            q5_k_tile(base + b * 176u, b, it - b * 8u);
        }
    } else if (pc.kind == 2u) {
        const uint base = row * blocks * 210u;
        for (uint it = lane; it < blocks * 16u; it += 32u) {
            const uint b = it >> 4u;
            q6_k_tile(base + b * 210u, b, it - b * 16u);
        }
    } else if (pc.kind == 3u) {
        const uint base = row * blocks * 136u;
        for (uint it = lane; it < blocks * 8u; it += 32u) {
            const uint b = it >> 3u;
            iq4_xs_tile(base + b * 136u, b, it - b * 8u);
        }
    } else if (pc.kind == 4u) {
        blocks = pc.cols >> 5u;
        const uint base = row * blocks * 18u;
        for (uint it = lane; it < blocks; it += 32u) {
            iq4_nl_tile(base + it * 18u, it);
        }
    } else if (pc.kind == 5u) {
        const uint base = row * blocks * 66u;
        for (uint it = lane; it < blocks * 8u; it += 32u) {
            const uint b = it >> 3u;
            iq2_xxs_tile(base + b * 66u, b, it - b * 8u);
        }
    } else if (pc.kind == 6u) {
        const uint base = row * blocks * 98u;
        for (uint it = lane; it < blocks * 8u; it += 32u) {
            const uint b = it >> 3u;
            iq3_xxs_tile(base + b * 98u, b, it - b * 8u);
        }
    } else if (pc.kind == 7u) {
        const uint base = row * blocks * 84u;
        for (uint it = lane; it < blocks * 16u; it += 32u) {
            const uint b = it >> 4u;
            q2_k_tile(base + b * 84u, b, it - b * 16u);
        }
    }
    [[unroll]] for (uint k = 0u; k < uint(TILE); ++k) {
        tred[t * uint(TILE) + k] = acc[k];
    }
    barrier();
    for (uint h = 16u; h > 0u; h >>= 1u) {
        if (lane < h) {
            EACH_ROW(k) {
                tred[t * uint(TILE) + k] = tred[t * uint(TILE) + k] + tred[(t + h) * uint(TILE) + k];
            }
        }
        barrier();
    }
    if (lane == 0u) {
        EACH_ROW(k) {
            y[(tok0 + k) * pc.rows + row] = tred[t * uint(TILE) + k];
        }
    }
}
