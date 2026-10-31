// Q4_K item (spec S19-R026). Block (144 bytes): f16 d at 0, f16 dmin at 2, scales[12] at 4, qs[128] at 16.
// Item sub = 2j + hi is the low (hi = 0) or high (hi = 1) nibbles of group j (32 values). Matches vecdot::k_block_scalar.

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 144u;

fn kitem(blk: u32, ab: u32, sub: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let dmin = f16_to_f32(byte_word(blk + 2u) & 0xFFFFu);
    var sc = 0u;
    var mn = 0u;
    if (sub < 4u) {
        sc = kbyte(blk + 4u + sub) & 63u;
        mn = kbyte(blk + 8u + sub) & 63u;
    } else {
        sc = (kbyte(blk + 8u + sub) & 15u) | ((kbyte(blk + sub) >> 6u) << 4u);
        mn = (kbyte(blk + 8u + sub) >> 4u) | ((kbyte(blk + 4u + sub) >> 6u) << 4u);
    }
    let j = sub >> 1u;
    let hi = sub & 1u;
    var tot = 0i;
    var sa = 0i;
    for (var w = 0u; w < 8u; w++) {
        let qw = byte_word(blk + 16u + j * 32u + 4u * w);
        let nib = select(qw & 0x0F0F0F0Fu, (qw >> 4u) & 0x0F0F0F0Fu, hi == 1u);
        let aw = qa[ab * 64u + j * 16u + hi * 8u + w];
        tot += dot4I8Packed(nib, aw);
        sa += dot4I8Packed(0x01010101u, aw);
    }
    return da[ab] * (d * f32(i32(sc) * tot) - dmin * f32(i32(mn) * sa));
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    dmin: f32,
    sc: i32,
    mn: i32,
    j: u32,
    hi: u32,
    q: array<u32, 8>,
}

fn kload(blk: u32, sub: u32) -> WItem {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let dmin = f16_to_f32(byte_word(blk + 2u) & 0xFFFFu);
    var sc = 0u;
    var mn = 0u;
    if (sub < 4u) {
        sc = kbyte(blk + 4u + sub) & 63u;
        mn = kbyte(blk + 8u + sub) & 63u;
    } else {
        sc = (kbyte(blk + 8u + sub) & 15u) | ((kbyte(blk + sub) >> 6u) << 4u);
        mn = (kbyte(blk + 8u + sub) >> 4u) | ((kbyte(blk + 4u + sub) >> 6u) << 4u);
    }
    let j = sub >> 1u;
    let hi = sub & 1u;
    var q: array<u32, 8>;
    for (var w = 0u; w < 8u; w++) {
        q[w] = byte_word(blk + 16u + j * 32u + 4u * w);
    }
    return WItem(d, dmin, i32(sc), i32(mn), j, hi, q);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    var tot = 0i;
    var sa = 0i;
    for (var w = 0u; w < 8u; w++) {
        let qw = wi.q[w];
        let nib = select(qw & 0x0F0F0F0Fu, (qw >> 4u) & 0x0F0F0F0Fu, wi.hi == 1u);
        let aw = qa[ab * 64u + wi.j * 16u + wi.hi * 8u + w];
        tot += dot4I8Packed(nib, aw);
        sa += dot4I8Packed(0x01010101u, aw);
    }
    return da[ab] * (wi.d * f32(wi.sc * tot) - wi.dmin * f32(wi.mn * sa));
}
