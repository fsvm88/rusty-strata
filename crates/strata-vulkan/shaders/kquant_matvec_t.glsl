// Multi-token (T rows) matvecs for the Qwen4 k-quant kinds (Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL). GLSL exception of ADR 0061: the item
// functions use GL_EXT_integer_dot_product (`dotPacked4x8EXT`), which rust-gpu 0.11 cannot express. The block/item layout follows
// the WGSL item files of strata-gpu (`kq_q4_k.wgsl`, `kq_q5_k.wgsl`, `kq_q6_k.wgsl`, `kq_iq4_xs.wgsl`, `kq_iq4_nl.wgsl`) and is the
// same as `kquant_matvec.glsl`.
//
// y[t][row] = sum_k W[row][k] * x[t][k]. Grid [ceil(rows / 8), T, 1]: gl_WorkGroupID.y selects the token row, and the workgroup
// computes the same 8 rows and the same per-row lane assignment and reduction tree as `kquant_matvec`, so every output is bit-identical
// to one single-token dispatch per row. Bindings: w raw GGUF weight bytes of the rows (row-major, rows x row_bytes, padded one word
// past the end), qa the quantised activations of all T rows concatenated (Q8_K: 64 words per 256-value block per row; Q8_0: 8 words
// per 32-value block per row, element 4w+k in byte k of word w), da the activation block scales (blocks per row, row-major), y the
// output rows (token-major, T x rows f32), kvt the 16-entry IQ4 codebook (one u32 per entry, signed byte in the low 8 bits; a dummy
// binding for the non-IQ kinds). kind: 0 Q4_K, 1 Q5_K, 2 Q6_K, 3 IQ4_XS, 4 IQ4_NL, 5 IQ2_XXS, 6 IQ3_XXS, 7 Q2_K; T the token row count.
layout(local_size_x = 256) in;
layout(push_constant) uniform Pc { uint rows; uint cols; uint kind; uint T; } pc;
layout(set = 0, binding = 0, std430) readonly buffer BufW { uint wbuf[]; };
layout(set = 0, binding = 1, std430) readonly buffer BufQa { uint qa[]; };
layout(set = 0, binding = 2, std430) readonly buffer BufDa { float da[]; };
layout(set = 0, binding = 3, std430) writeonly buffer BufY { float y[]; };
layout(set = 0, binding = 4, std430) readonly buffer BufKv { uint kvt[]; };

shared float red[256];

// The 4 bytes starting at byte offset `off` of the weight stream (any alignment), as in block_common.wgsl.
uint byte_word(uint off) {
    const uint wi = off >> 2u;
    const uint s = (off & 3u) * 8u;
    const uint lo = wbuf[wi];
    if (s == 0u) {
        return lo;
    }
    return (lo >> s) | (wbuf[wi + 1u] << (32u - s));
}

uint kbyte(uint off) {
    return byte_word(off) & 0xFFu;
}

float f16_low(uint word) {
    return unpackHalf2x16(word).x;
}

// The low (`high` = false) or high (`high` = true) nibble of every byte of `qw`, as packed 4-bit words.
uint nibbles(uint qw, bool high) {
    return high ? ((qw >> 4u) & 0x0F0F0F0Fu) : (qw & 0x0F0F0F0Fu);
}

// The 6-bit scale (x) and min (y) of sub-block `sub` (0..7) of a Q4_K/Q5_K block: llama.cpp's get_scale_min_k4.
uvec2 k4_scale_min(uint blk, uint sub) {
    if (sub < 4u) {
        return uvec2(kbyte(blk + 4u + sub) & 63u, kbyte(blk + 8u + sub) & 63u);
    }
    return uvec2(
        (kbyte(blk + 8u + sub) & 15u) | ((kbyte(blk + sub) >> 6u) << 4u),
        (kbyte(blk + 8u + sub) >> 4u) | ((kbyte(blk + 4u + sub) >> 6u) << 4u));
}

// Q4_K item: block 144 bytes (f16 d at 0, f16 dmin at 2, scales[12] at 4, qs[128] at 16). Item sub = 2j + hi is the low (hi = 0)
// or high (hi = 1) nibbles of group j (32 values).
float q4_k_item(uint blk, uint ab, uint sub) {
    const float d = f16_low(byte_word(blk));
    const float dmin = f16_low(byte_word(blk + 2u));
    const uvec2 dm = k4_scale_min(blk, sub);
    const uint j = sub >> 1u;
    const uint hi = sub & 1u;
    int tot = 0;
    int sa = 0;
    for (uint q = 0u; q < 8u; q++) {
        const uint qw = byte_word(blk + 16u + j * 32u + 4u * q);
        const uint nib = nibbles(qw, hi == 1u);
        const uint aw = qa[ab * 64u + j * 16u + hi * 8u + q];
        tot += dotPacked4x8EXT(int(nib), int(aw));
        sa += dotPacked4x8EXT(int(0x01010101u), int(aw));
    }
    return da[ab] * (d * float(int(dm.x) * tot) - dmin * float(int(dm.y) * sa));
}

// Q5_K item: block 176 bytes (f16 d at 0, f16 dmin at 2, scales[12] at 4, qh[32] at 16, qs[128] at 48). Item sub = 2j + hi; the
// fifth bit is qh bit 2j + hi of byte l, added as 16.
float q5_k_item(uint blk, uint ab, uint sub) {
    const float d = f16_low(byte_word(blk));
    const float dmin = f16_low(byte_word(blk + 2u));
    const uvec2 dm = k4_scale_min(blk, sub);
    const uint j = sub >> 1u;
    const uint hi = sub & 1u;
    int tot = 0;
    int sa = 0;
    for (uint q = 0u; q < 8u; q++) {
        const uint qw = byte_word(blk + 48u + j * 32u + 4u * q);
        const uint qhw = byte_word(blk + 16u + 4u * q);
        const uint nib = nibbles(qw, hi == 1u);
        const uint au = nib | (((qhw >> (2u * j + hi)) & 0x01010101u) << 4u);
        const uint aw = qa[ab * 64u + j * 16u + hi * 8u + q];
        tot += dotPacked4x8EXT(int(au), int(aw));
        sa += dotPacked4x8EXT(int(0x01010101u), int(aw));
    }
    return da[ab] * (d * float(int(dm.x) * tot) - dmin * float(int(dm.y) * sa));
}

// Q2_K item: block 84 bytes (scales[16] at 0: low nibble scale, high nibble min; qs[64] two-bit quants at 16; f16 d at 80,
// f16 dmin at 82). Item j (0..15) is values j*16 .. j*16+16 = half `j & 1` of the 32 bytes of run k = j >> 3, at bit 2s with
// s = (j & 7) >> 1; value = d * scale * q - dmin * min. Mirrored on the host in strata-gguf/tests/repack.rs.
float q2_k_item(uint blk, uint ab, uint j) {
    const uint n = j >> 3u;
    const uint s = (j & 7u) >> 1u;
    const uint half_ = j & 1u;
    const uint sc = kbyte(blk + j);
    int tdot = 0;
    int sq = 0;
    for (uint q = 0u; q < 4u; q++) {
        const uint au = (byte_word(blk + 16u + n * 32u + half_ * 16u + 4u * q) >> (2u * s)) & 0x03030303u;
        const uint aw = qa[ab * 64u + j * 4u + q];
        tdot += dotPacked4x8EXT(int(au), int(aw));
        sq += dotPacked4x8EXT(int(0x01010101u), int(aw));
    }
    const uint dd = byte_word(blk + 80u);
    return da[ab] * (f16_low(dd) * float(int(sc & 15u) * tdot) - f16_low(dd >> 16u) * float(int(sc >> 4u) * sq));
}

// Q6_K item: block 210 bytes (ql[128] at 0, qh[64] at 128, scales[16] i8 at 192, f16 d at 208). Item j (0..15) is values
// j*16 .. j*16+16; each six-bit value is bits - 32 with bits = nibble | (2 bits of qh) << 4.
float q6_k_item(uint blk, uint ab, uint j) {
    const uint n = j >> 3u;
    const uint rem = j & 7u;
    const uint s = rem >> 1u;
    const uint l0 = (rem & 1u) * 16u;
    int sc = int(kbyte(blk + 192u + j));
    if (sc >= 128) {
        sc -= 256;
    }
    int tdot = 0;
    int sq = 0;
    for (uint q = 0u; q < 4u; q++) {
        const uint l = l0 + 4u * q;
        const uint qlw = byte_word(blk + n * 64u + (s & 1u) * 32u + l);
        const uint nib = nibbles(qlw, s >= 2u);
        const uint qhw = byte_word(blk + 128u + n * 32u + l);
        const uint au = nib | (((qhw >> (2u * s)) & 0x03030303u) << 4u);
        const uint aw = qa[ab * 64u + j * 4u + q];
        tdot += dotPacked4x8EXT(int(au), int(aw));
        sq += dotPacked4x8EXT(int(0x01010101u), int(aw));
    }
    return f16_low(byte_word(blk + 208u)) * da[ab] * float(sc * (tdot - 32 * sq));
}

// Four 4-bit codebook indices (bytes 0..3 of `v`, low nibble) to the packed signed values of the codebook.
uint kvpack(uint v) {
    return kvt[v & 15u] | (kvt[(v >> 8u) & 15u] << 8u) | (kvt[(v >> 16u) & 15u] << 16u) |
        (kvt[(v >> 24u) & 15u] << 24u);
}

// IQ4_XS item: block 136 bytes (f16 d at 0, scales_h u16 at 2, scales_l[4] at 4, qs[128] at 8). Item kk is 32-value group kk;
// its scale is (low nibble | high 2 bits << 4) - 32.
float iq4_xs_item(uint blk, uint ab, uint kk) {
    const float d = f16_low(byte_word(blk));
    const uint sh = byte_word(blk + 2u) & 0xFFFFu;
    const uint sl = kbyte(blk + 4u + (kk >> 1u));
    const uint lo4 = (sl >> (4u * (kk & 1u))) & 15u;
    const uint hi2 = (sh >> (2u * kk)) & 3u;
    const int ls = int(lo4 | (hi2 << 4u)) - 32;
    int s = 0;
    for (uint q = 0u; q < 4u; q++) {
        const uint qw = byte_word(blk + 8u + kk * 16u + 4u * q);
        const uint lo = kvpack(qw & 0x0F0F0F0Fu);
        const uint hi = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
        s += dotPacked4x8EXT(int(lo), int(qa[ab * 64u + kk * 8u + q])) +
            dotPacked4x8EXT(int(hi), int(qa[ab * 64u + kk * 8u + 4u + q]));
    }
    return d * da[ab] * float(ls * s);
}

// IQ4_NL item: block 18 bytes (32 values: f16 d at 0, qs[16] at 2), one item per block. The activation is Q8_0 with 8 words per
// 32-value block.
float iq4_nl_item(uint blk, uint ab) {
    const float dall = f16_low(byte_word(blk)) * da[ab];
    int s = 0;
    for (uint q = 0u; q < 4u; q++) {
        const uint qw = byte_word(blk + 2u + 4u * q);
        const uint lo = kvpack(qw & 0x0F0F0F0Fu);
        const uint hi = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
        s += dotPacked4x8EXT(int(lo), int(qa[ab * 8u + q])) +
            dotPacked4x8EXT(int(hi), int(qa[ab * 8u + 4u + q]));
    }
    return dall * float(s);
}


// kvt layout after the 16 IQ4_NL entries: IQ2_XXS grid (256 x 2 u32 words) at 16, IQ3_XXS grid (256 u32 words) at 528,
// ksigns_iq2xs (128 u32 values) at 784.
const uint IQ2_GRID_AT = 16u;
const uint IQ3_GRID_AT = 528u;
const uint IQ2_KSIGNS_AT = 784u;

// Four sign bits to four mask bytes (0xFF where the bit is set), as ggml's ksigns masking.
uint expand4(uint n) {
    const uint m = (n & 1u) | ((n & 2u) << 7u) | ((n & 4u) << 14u) | ((n & 8u) << 21u);
    return m * 255u;
}

// IQ2_XXS item: block 66 bytes (f16 d at 0, qs u16[32] at 2: per 32-value group four grid bytes + one u32 holding four
// 7-bit sign masks and the 3-bit group scale). Item g is one 32-value group of one 256-value block; the factor is 0.125.
float iq2_xxs_item(uint blk, uint ab, uint g) {
    const float dall = f16_low(byte_word(blk)) * da[ab];
    const uint o = blk + 2u + 8u * g;
    const uint a0 = byte_word(o);
    const uint a1 = byte_word(o + 4u);
    const int ls = int(2u * (a1 >> 28u) + 1u);
    int t = 0;
    for (uint l = 0u; l < 4u; ++l) {
        const uint idx = (a0 >> (8u * l)) & 0xFFu;
        const uint g0 = kvt[IQ2_GRID_AT + 2u * idx];
        const uint g1 = kvt[IQ2_GRID_AT + 2u * idx + 1u];
        const uint ks = kvt[IQ2_KSIGNS_AT + ((a1 >> (7u * l)) & 127u)];
        const int a_lo = int(qa[ab * 64u + g * 8u + 2u * l]);
        const int a_hi = int(qa[ab * 64u + g * 8u + 2u * l + 1u]);
        t += dotPacked4x8EXT(int(g0), a_lo) - 2 * dotPacked4x8EXT(int(g0), a_lo & int(expand4(ks & 15u)))
            + dotPacked4x8EXT(int(g1), a_hi) - 2 * dotPacked4x8EXT(int(g1), a_hi & int(expand4(ks >> 4u)));
    }
    return 0.125 * dall * float(ls * t);
}

// IQ3_XXS item: block 98 bytes (f16 d at 0, q3[64] at 2 = two grid indices per 8-value group, then per 32-value group
// a u32 at 66 + 4g with four 7-bit sign masks and the 3-bit group scale). Item g is one 32-value group; factor 0.25.
float iq3_xxs_item(uint blk, uint ab, uint g) {
    const float dall = f16_low(byte_word(blk)) * da[ab];
    const uint aux = byte_word(blk + 66u + 4u * g);
    const int ls = int(2u * (aux >> 28u) + 1u);
    int t = 0;
    for (uint l = 0u; l < 4u; ++l) {
        const uint qoff = blk + 2u + g * 8u + 2u * l;
        const uint g1 = kvt[IQ3_GRID_AT + kbyte(qoff)];
        const uint g2 = kvt[IQ3_GRID_AT + kbyte(qoff + 1u)];
        const uint ks = kvt[IQ2_KSIGNS_AT + ((aux >> (7u * l)) & 127u)];
        const int a_lo = int(qa[ab * 64u + g * 8u + 2u * l]);
        const int a_hi = int(qa[ab * 64u + g * 8u + 2u * l + 1u]);
        t += dotPacked4x8EXT(int(g1), a_lo) - 2 * dotPacked4x8EXT(int(g1), a_lo & int(expand4(ks & 15u)))
            + dotPacked4x8EXT(int(g2), a_hi) - 2 * dotPacked4x8EXT(int(g2), a_hi & int(expand4(ks >> 4u)));
    }
    return 0.25 * dall * float(ls * t);
}

// `kquant_matvec_tiled.glsl` includes the bindings and helpers above with its own `main`.
#ifndef KQ_NO_MAIN
void main() {
    const uint t = gl_LocalInvocationID.x;
    const uint lane = t & 31u;
    const uint row_local = t >> 5u;
    const uint row = gl_WorkGroupID.x * 8u + row_local;
    const uint tok = gl_WorkGroupID.y;
    if (tok >= pc.T || row >= pc.rows) {
        return;
    }
    float acc = 0.0;
    if (pc.kind == 0u) {
        const uint blocks = pc.cols >> 8u;
        const uint base = row * blocks * 144u;
        const uint items = blocks * 8u;
        const uint tok_base = tok * blocks;
        for (uint it = lane; it < items; it += 32u) {
            const uint b = it >> 3u;
            acc += q4_k_item(base + b * 144u, tok_base + b, it - b * 8u);
        }
    } else if (pc.kind == 1u) {
        const uint blocks = pc.cols >> 8u;
        const uint base = row * blocks * 176u;
        const uint items = blocks * 8u;
        const uint tok_base = tok * blocks;
        for (uint it = lane; it < items; it += 32u) {
            const uint b = it >> 3u;
            acc += q5_k_item(base + b * 176u, tok_base + b, it - b * 8u);
        }
    } else if (pc.kind == 2u) {
        const uint blocks = pc.cols >> 8u;
        const uint base = row * blocks * 210u;
        const uint items = blocks * 16u;
        const uint tok_base = tok * blocks;
        for (uint it = lane; it < items; it += 32u) {
            const uint b = it >> 4u;
            acc += q6_k_item(base + b * 210u, tok_base + b, it - b * 16u);
        }
    } else if (pc.kind == 3u) {
        const uint blocks = pc.cols >> 8u;
        const uint base = row * blocks * 136u;
        const uint items = blocks * 8u;
        const uint tok_base = tok * blocks;
        for (uint it = lane; it < items; it += 32u) {
            const uint b = it >> 3u;
            acc += iq4_xs_item(base + b * 136u, tok_base + b, it - b * 8u);
        }
    } else if (pc.kind == 4u) {
        const uint blocks = pc.cols >> 5u;
        const uint base = row * blocks * 18u;
        const uint tok_base = tok * blocks;
        for (uint it = lane; it < blocks; it += 32u) {
            acc += iq4_nl_item(base + it * 18u, tok_base + it);
        }
    } else if (pc.kind == 5u) {
        const uint blocks = pc.cols >> 8u;
        const uint base = row * blocks * 66u;
        const uint items = blocks * 8u;
        const uint tok_base = tok * blocks;
        for (uint it = lane; it < items; it += 32u) {
            const uint b = it >> 3u;
            acc += iq2_xxs_item(base + b * 66u, tok_base + b, it - b * 8u);
        }
    } else if (pc.kind == 6u) {
        const uint blocks = pc.cols >> 8u;
        const uint base = row * blocks * 98u;
        const uint items = blocks * 8u;
        const uint tok_base = tok * blocks;
        for (uint it = lane; it < items; it += 32u) {
            const uint b = it >> 3u;
            acc += iq3_xxs_item(base + b * 98u, tok_base + b, it - b * 8u);
        }
    } else if (pc.kind == 7u) {
        const uint blocks = pc.cols >> 8u;
        const uint base = row * blocks * 84u;
        const uint items = blocks * 16u;
        const uint tok_base = tok * blocks;
        for (uint it = lane; it < items; it += 32u) {
            const uint b = it >> 4u;
            acc += q2_k_item(base + b * 84u, tok_base + b, it - b * 16u);
        }
    }
    red[t] = acc;
    barrier();
    for (uint h = 16u; h > 0u; h >>= 1u) {
        if (lane < h) {
            red[t] = red[t] + red[t + h];
        }
        barrier();
    }
    if (lane == 0u) {
        y[tok * pc.rows + row] = red[t];
    }
}
#endif
