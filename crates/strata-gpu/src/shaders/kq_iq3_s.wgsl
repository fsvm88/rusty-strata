// IQ3_S item (spec G2c-types, ADR 0011). Block (110 bytes): f16 d at 0, q3[64] at 2, qh[8] at 66 (the ninth grid index
// bit of each 32-value sub-block), signs[32] at 74, scales[4] at 106 (two 4-bit scales per byte). Item bl is 32-value
// sub-block bl. The grid (binding 6) holds 512 one-word entries. Matches vecdot::iq3_s_bsum_scalar (no extra factor).

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 110u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;

fn kitem(blk: u32, ab: u32, bl: u32) -> f32 {
    let dall = f16_to_f32(byte_word(blk) & 0xFFFFu) * da[ab];
    let scb = kbyte(blk + 106u + bl / 2u);
    let ls = i32(2u * ((scb >> (4u * (bl & 1u))) & 15u) + 1u);
    let h = kbyte(blk + 66u + bl);
    var t = 0i;
    for (var l = 0u; l < 4u; l++) {
        let i1 = kbyte(blk + 2u + bl * 8u + 2u * l) | ((h << (8u - 2u * l)) & 256u);
        let i2 = kbyte(blk + 2u + bl * 8u + 2u * l + 1u) | ((h << (7u - 2u * l)) & 256u);
        let g1 = grid[i1];
        let g2 = grid[i2];
        let sg = kbyte(blk + 74u + bl * 4u + l);
        let a_lo = qa[ab * 64u + bl * 8u + 2u * l];
        let a_hi = qa[ab * 64u + bl * 8u + 2u * l + 1u];
        t += dot4I8Packed(g1, a_lo) - 2 * dot4I8Packed(g1, a_lo & expand4(sg & 15u))
           + dot4I8Packed(g2, a_hi) - 2 * dot4I8Packed(g2, a_hi & expand4(sg >> 4u));
    }
    return dall * f32(ls * t);
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    scb: u32,
    h: u32,
    sgw: u32,
    bl: u32,
    idx: array<u32, 4>,
}

fn kload(blk: u32, bl: u32) -> WItem {
    var idx: array<u32, 4>;
    for (var l = 0u; l < 4u; l++) {
        idx[l] = byte_word(blk + 2u + bl * 8u + 2u * l);
    }
    return WItem(
        f16_to_f32(byte_word(blk) & 0xFFFFu),
        kbyte(blk + 106u + bl / 2u),
        kbyte(blk + 66u + bl),
        byte_word(blk + 74u + bl * 4u),
        bl,
        idx,
    );
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    let dall = wi.d * da[ab];
    let ls = i32(2u * ((wi.scb >> (4u * (wi.bl & 1u))) & 15u) + 1u);
    var t = 0i;
    for (var l = 0u; l < 4u; l++) {
        let i1 = (wi.idx[l] & 0xFFu) | ((wi.h << (8u - 2u * l)) & 256u);
        let i2 = ((wi.idx[l] >> 8u) & 0xFFu) | ((wi.h << (7u - 2u * l)) & 256u);
        let g1 = grid[i1];
        let g2 = grid[i2];
        let sg = (wi.sgw >> (8u * l)) & 0xFFu;
        let a_lo = qa[ab * 64u + wi.bl * 8u + 2u * l];
        let a_hi = qa[ab * 64u + wi.bl * 8u + 2u * l + 1u];
        t += dot4I8Packed(g1, a_lo) - 2 * dot4I8Packed(g1, a_lo & expand4(sg & 15u))
           + dot4I8Packed(g2, a_hi) - 2 * dot4I8Packed(g2, a_hi & expand4(sg >> 4u));
    }
    return dall * f32(ls * t);
}
