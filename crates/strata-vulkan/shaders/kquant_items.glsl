// The 4 bytes starting at byte offset `off` of the weight stream (any alignment), as in block_common.wgsl.
uint byte_word(W wbuf, uint off) {
    const uint wi = off >> 2u;
    const uint s = (off & 3u) * 8u;
    const uint lo = wbuf.w[wi];
    if (s == 0u) {
        return lo;
    }
    return (lo >> s) | (wbuf.w[wi + 1u] << (32u - s));
}

uint kbyte(W wbuf, uint off) {
    return byte_word(wbuf, off) & 0xFFu;
}

float f16_low(uint word) {
    return unpackHalf2x16(word).x;
}

// The low (`high` = false) or high (`high` = true) nibble of every byte of `qw`, as packed 4-bit words.
uint nibbles(uint qw, bool high) {
    return high ? ((qw >> 4u) & 0x0F0F0F0Fu) : (qw & 0x0F0F0F0Fu);
}

// The 6-bit scale (x) and min (y) of sub-block `sub` (0..7) of a Q4_K/Q5_K block: llama.cpp's get_scale_min_k4.
// Q4_K/Q5_K blocks (144/176 bytes) are 4-byte aligned, so the 12 scale bytes are read as three aligned words.
uvec2 k4_scale_min(W wbuf, uint blk, uint sub) {
    const uint wb = (blk >> 2u) + 1u;
    const uint w1 = uint(wbuf.w[wb]);
    const uint w2 = uint(wbuf.w[wb + 1u]);
    if (sub < 4u) {
        const uint sh = 8u * sub;
        return uvec2((w1 >> sh) & 63u, (w2 >> sh) & 63u);
    }
    const uint w3 = uint(wbuf.w[wb + 2u]);
    const uint sh = 8u * (sub - 4u);
    const uint b8 = (w2 >> sh) & 0xFFu;
    const uint b0 = (w3 >> sh) & 0xFFu;
    const uint b4 = (w1 >> sh) & 0xFFu;
    return uvec2((b0 & 15u) | ((b4 >> 6u) << 4u), (b0 >> 4u) | ((b8 >> 6u) << 4u));
}

// Q4_K item: block 144 bytes (f16 d at 0, f16 dmin at 2, scales[12] at 4, qs[128] at 16). Item sub = 2j + hi is the low (hi = 0)
// or high (hi = 1) nibbles of group j (32 values).
float q4_k_item(W wbuf, uint blk, uint ab, uint sub) {
    const uint wb = blk >> 2u;
    const uint dh = uint(wbuf.w[wb]);
    const float d = f16_low(dh);
    const float dmin = unpackHalf2x16(dh).y;
    const uvec2 dm = k4_scale_min(wbuf, blk, sub);
    const uint j = sub >> 1u;
    const uint hi = sub & 1u;
    int tot = 0;
    int sa = 0;
    for (uint q = 0u; q < 8u; q++) {
        const uint qw = uint(wbuf.w[wb + 4u + j * 8u + q]);
        const uint nib = nibbles(qw, hi == 1u);
        const uint aw = qa[ab * 64u + j * 16u + hi * 8u + q];
        tot += dotPacked4x8EXT(int(nib), int(aw));
        sa += dotPacked4x8EXT(int(0x01010101u), int(aw));
    }
    return da[ab] * (d * float(int(dm.x) * tot) - dmin * float(int(dm.y) * sa));
}

// Q5_K item: block 176 bytes (f16 d at 0, f16 dmin at 2, scales[12] at 4, qh[32] at 16, qs[128] at 48). Item sub = 2j + hi; the
// fifth bit is qh bit 2j + hi of byte l, added as 16.
float q5_k_item(W wbuf, uint blk, uint ab, uint sub) {
    const uint wb = blk >> 2u;
    const uint dh = uint(wbuf.w[wb]);
    const float d = f16_low(dh);
    const float dmin = unpackHalf2x16(dh).y;
    const uvec2 dm = k4_scale_min(wbuf, blk, sub);
    const uint j = sub >> 1u;
    const uint hi = sub & 1u;
    int tot = 0;
    int sa = 0;
    for (uint q = 0u; q < 8u; q++) {
        const uint qw = uint(wbuf.w[wb + 12u + j * 8u + q]);
        const uint qhw = uint(wbuf.w[wb + 4u + q]);
        const uint nib = nibbles(qw, hi == 1u);
        const uint au = nib | (((qhw >> (2u * j + hi)) & 0x01010101u) << 4u);
        const uint aw = qa[ab * 64u + j * 16u + hi * 8u + q];
        tot += dotPacked4x8EXT(int(au), int(aw));
        sa += dotPacked4x8EXT(int(0x01010101u), int(aw));
    }
    return da[ab] * (d * float(int(dm.x) * tot) - dmin * float(int(dm.y) * sa));
}

// Q6_K item: block 210 bytes (ql[128] at 0, qh[64] at 128, scales[16] i8 at 192, f16 d at 208). Item j (0..15) is values
// j*16 .. j*16+16; each six-bit value is bits - 32 with bits = nibble | (2 bits of qh) << 4.
float q6_k_item(W wbuf, uint blk, uint ab, uint j) {
    const uint n = j >> 3u;
    const uint rem = j & 7u;
    const uint s = rem >> 1u;
    const uint l0 = (rem & 1u) * 16u;
    const uint sc_off = blk + 192u + j;
    int sc = int((uint(wbuf.w[sc_off >> 2u]) >> ((sc_off & 3u) * 8u)) & 0xFFu);
    if (sc >= 128) {
        sc -= 256;
    }
    int tdot = 0;
    int sq = 0;
    const uint qlw0 = (blk + n * 64u + (s & 1u) * 32u + l0) >> 2u;
    const uint qhw0 = (blk + 128u + n * 32u + l0) >> 2u;
    // The block base is either 4-byte aligned or two bytes past it (210-byte blocks on a 4-byte-aligned row);
    // branch once on the alignment instead of per load.
    if ((blk & 3u) == 0u) {
        for (uint q = 0u; q < 4u; q++) {
            const uint qlw = uint(wbuf.w[qlw0 + q]);
            const uint nib = nibbles(qlw, s >= 2u);
            const uint qhw = uint(wbuf.w[qhw0 + q]);
            const uint au = nib | (((qhw >> (2u * s)) & 0x03030303u) << 4u);
            const uint aw = qa[ab * 64u + j * 4u + q];
            tdot += dotPacked4x8EXT(int(au), int(aw));
            sq += dotPacked4x8EXT(int(0x01010101u), int(aw));
        }
    } else {
        for (uint q = 0u; q < 4u; q++) {
            const uint qlo = uint(wbuf.w[qlw0 + q]);
            const uint qlw = (qlo >> 16u) | (uint(wbuf.w[qlw0 + q + 1u]) << 16u);
            const uint nib = nibbles(qlw, s >= 2u);
            const uint hlo = uint(wbuf.w[qhw0 + q]);
            const uint qhw = (hlo >> 16u) | (uint(wbuf.w[qhw0 + q + 1u]) << 16u);
            const uint au = nib | (((qhw >> (2u * s)) & 0x03030303u) << 4u);
            const uint aw = qa[ab * 64u + j * 4u + q];
            tdot += dotPacked4x8EXT(int(au), int(aw));
            sq += dotPacked4x8EXT(int(0x01010101u), int(aw));
        }
    }
    const uint dwi = (blk + 208u) >> 2u;
    const uint dw = uint(wbuf.w[dwi]);
    const float d6 = (blk & 3u) == 0u ? f16_low(dw) : unpackHalf2x16(dw).y;
    return d6 * da[ab] * float(sc * (tdot - 32 * sq));
}

// Four 4-bit codebook indices (bytes 0..3 of `v`, low nibble) to the packed signed values of the codebook.
uint kvpack(uint v) {
    return kvt[v & 15u] | (kvt[(v >> 8u) & 15u] << 8u) | (kvt[(v >> 16u) & 15u] << 16u) |
        (kvt[(v >> 24u) & 15u] << 24u);
}

// IQ4_XS item: block 136 bytes (f16 d at 0, scales_h u16 at 2, scales_l[4] at 4, qs[128] at 8). Item kk is 32-value group kk;
// its scale is (low nibble | high 2 bits << 4) - 32.
float iq4_xs_item(W wbuf, uint blk, uint ab, uint kk) {
    const float d = f16_low(byte_word(wbuf, blk));
    const uint sh = byte_word(wbuf, blk + 2u) & 0xFFFFu;
    const uint sl = kbyte(wbuf, blk + 4u + (kk >> 1u));
    const uint lo4 = (sl >> (4u * (kk & 1u))) & 15u;
    const uint hi2 = (sh >> (2u * kk)) & 3u;
    const int ls = int(lo4 | (hi2 << 4u)) - 32;
    int s = 0;
    for (uint q = 0u; q < 4u; q++) {
        const uint qw = byte_word(wbuf, blk + 8u + kk * 16u + 4u * q);
        const uint lo = kvpack(qw & 0x0F0F0F0Fu);
        const uint hi = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
        s += dotPacked4x8EXT(int(lo), int(qa[ab * 64u + kk * 8u + q])) +
            dotPacked4x8EXT(int(hi), int(qa[ab * 64u + kk * 8u + 4u + q]));
    }
    return d * da[ab] * float(ls * s);
}

// IQ4_NL item: block 18 bytes (32 values: f16 d at 0, qs[16] at 2), one item per block. The activation is Q8_0 with 8 words per
// 32-value block.
float iq4_nl_item(W wbuf, uint blk, uint ab) {
    const float dall = f16_low(byte_word(wbuf, blk)) * da[ab];
    int s = 0;
    for (uint q = 0u; q < 4u; q++) {
        const uint qw = byte_word(wbuf, blk + 2u + 4u * q);
        const uint lo = kvpack(qw & 0x0F0F0F0Fu);
        const uint hi = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
        s += dotPacked4x8EXT(int(lo), int(qa[ab * 8u + q])) +
            dotPacked4x8EXT(int(hi), int(qa[ab * 8u + 4u + q]));
    }
    return dall * float(s);
}
