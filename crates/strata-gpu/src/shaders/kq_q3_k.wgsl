// Q3_K item (spec S19-R021, S19-R023, S19-R033; the layout of `dequant.rs q3_k`). Block (110 bytes): hmask[32] at 0,
// qs[64] at 32, scales[12] at 96, f16 d at 108. Item `sub` (0..16) is the 16 values 16*sub .. 16*sub+16. The sixteen
// 6-bit scales are ggml's packing (`dequant.rs unpack_q3_k_scales`): sub-blocks 0..8 have their low nibbles in
// scales[0..8] and 8..16 their high nibbles, and the top two bits of every scale are the field `sub / 4` of
// scales[8 + sub % 4]. The scale is that 6-bit value minus 32.
//
// The value is `(2-bit field of qs) - 4` when the value's bit of `hmask` is clear and `(2-bit field)` when it is set.
// The hmask byte of value `l` of a sub-block is `hmask[half * 16 + l]` (the same byte for both block halves `k`); the bit
// is `4 * k + (sub % 8) / 2`. Its integer sum is `dot(fields) - 4 * dot(clear mask)`, both exact, as
// `vecdot::q3_block_scalar` sums the same levels.

const ITEMS: u32 = 16u;
const BLOCK_BYTES: u32 = 110u;

// The 6-bit scale of sub-block `sub` minus 32 (see `dequant.rs unpack_q3_k_scales`).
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

fn kitem(blk: u32, ab: u32, sub: u32) -> f32 {
    let k = sub >> 3u;
    let rem = sub & 7u;
    let j = rem >> 1u;
    let half = rem & 1u;
    let sc = q3_scale(blk, sub);
    let bitm = 4u * k + j;
    var tdot = 0i;
    var sq = 0i;
    for (var w = 0u; w < 4u; w++) {
        let qw = byte_word(blk + 32u + k * 32u + half * 16u + 4u * w);
        let f = (qw >> (2u * j)) & 0x03030303u;
        let hw = byte_word(blk + half * 16u + 4u * w);
        let inv = ((hw >> bitm) ^ 0x01010101u) & 0x01010101u;
        let aw = qa[ab * 64u + sub * 4u + w];
        tdot += dot4I8Packed(f, aw);
        sq += dot4I8Packed(inv, aw);
    }
    return f16_to_f32(byte_word(blk + 108u) & 0xFFFFu) * da[ab] * f32(sc * (tdot - 4 * sq));
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    sc: i32,
    j: u32,
    bitm: u32,
    sub: u32,
    q: array<u32, 4>,
    h: array<u32, 4>,
}

fn kload(blk: u32, sub: u32) -> WItem {
    let k = sub >> 3u;
    let rem = sub & 7u;
    let j = rem >> 1u;
    let half = rem & 1u;
    var q: array<u32, 4>;
    var h: array<u32, 4>;
    for (var w = 0u; w < 4u; w++) {
        q[w] = byte_word(blk + 32u + k * 32u + half * 16u + 4u * w);
        h[w] = byte_word(blk + half * 16u + 4u * w);
    }
    return WItem(
        f16_to_f32(byte_word(blk + 108u) & 0xFFFFu),
        q3_scale(blk, sub),
        j,
        4u * k + j,
        sub,
        q,
        h,
    );
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    var tdot = 0i;
    var sq = 0i;
    for (var w = 0u; w < 4u; w++) {
        let f = (wi.q[w] >> (2u * wi.j)) & 0x03030303u;
        let inv = ((wi.h[w] >> wi.bitm) ^ 0x01010101u) & 0x01010101u;
        let aw = qa[ab * 64u + wi.sub * 4u + w];
        tdot += dot4I8Packed(f, aw);
        sq += dot4I8Packed(inv, aw);
    }
    return wi.d * da[ab] * f32(wi.sc * (tdot - 4 * sq));
}
