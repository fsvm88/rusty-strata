// Shared byte/word access and the Q3_K scale helper for the per-kind item files (S19-R023/S19-R100). Every kernel
// assembled from common.wgsl gets these before its kind file; a kind must not define them again.

fn byte_word(off: u32) -> u32 {
    let wi = off >> 2u;
    let s = (off & 3u) * 8u;
    let lo = read_word(wi);
    if (s == 0u) {
        return lo;
    }
    return (lo >> s) | (read_word(wi + 1u) << (32u - s));
}

fn kbyte(off: u32) -> u32 {
    return byte_word(off) & 0xFFu;
}

fn expand4(n: u32) -> u32 {
    let m = (n & 1u) | ((n & 2u) << 7u) | ((n & 4u) << 14u) | ((n & 8u) << 21u);
    return m * 255u;
}

fn word_byte(w: u32, j: u32) -> u32 {
    return (w >> (8u * j)) & 0xFFu;
}

fn signed(v: f32, signs: u32, j: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) ^ (((signs >> j) & 1u) << 31u));
}

fn q3_scale(blk: u32, sub: u32) -> i32 {
    let wi = sub / 4u;
    let bi = sub % 4u;
    var v = 0u;
    if (wi < 2u) {
        v = kbyte(blk + 96u + wi * 4u + bi) & 0x0Fu;
    } else {
        v = kbyte(blk + 96u + (wi - 2u) * 4u + bi) >> 4u;
    }
    let top = byte_word(blk + 104u);
    v = v | ((((top >> (2u * wi)) >> (8u * bi)) & 3u) << 4u);
    return i32(v) - 32i;
}

// The 6-bit scale (x) and min (y) of sub-block `sub` (0..7) of a Q4_K/Q5_K block: llama.cpp's `get_scale_min_k4`.
// Shared by both kinds' matvec and tiled item so the packed-byte rule exists once.
fn k4_scale_min(blk: u32, sub: u32) -> vec2<u32> {
    if (sub < 4u) {
        return vec2<u32>(kbyte(blk + 4u + sub) & 63u, kbyte(blk + 8u + sub) & 63u);
    }
    return vec2<u32>(
        (kbyte(blk + 8u + sub) & 15u) | ((kbyte(blk + sub) >> 6u) << 4u),
        (kbyte(blk + 8u + sub) >> 4u) | ((kbyte(blk + 4u + sub) >> 6u) << 4u),
    );
}

// The 8 words (32 bytes: one 32-value group) of a Q4_K/Q5_K block starting at byte `off`.
fn k8_words(off: u32) -> array<u32, 8> {
    var q: array<u32, 8>;
    for (var w = 0u; w < 8u; w++) {
        q[w] = byte_word(off + 4u * w);
    }
    return q;
}

// The low (`high` = false) or high (`high` = true) nibble of every byte of `qw`, as packed 4-bit words.
fn nibbles(qw: u32, high: bool) -> u32 {
    return select(qw & 0x0F0F0F0Fu, (qw >> 4u) & 0x0F0F0F0Fu, high);
}
