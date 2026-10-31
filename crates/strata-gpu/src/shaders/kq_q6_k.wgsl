// Q6_K item (spec S19-R027). Block (210 bytes): ql[128] at 0, qh[64] at 128, scales[16] (i8) at 192, f16 d at 208.
// Item j (0..15) is the 16 values j*16 .. j*16+16 of the block. Each six-bit value is bits - 32 with
// bits = nibble | (2 bits of qh) << 4; sum(a * q) = sum(bits * q) - 32 * sum(q). Matches vecdot::q6_block_scalar.

const ITEMS: u32 = 16u;
const BLOCK_BYTES: u32 = 210u;

fn kitem(blk: u32, ab: u32, j: u32) -> f32 {
    let n = j >> 3u;
    let rem = j & 7u;
    let s = rem >> 1u;
    let l0 = (rem & 1u) * 16u;
    let sc = bitcast<i32>(kbyte(blk + 192u + j) << 24u) >> 24;
    var tdot = 0i;
    var sq = 0i;
    for (var w = 0u; w < 4u; w++) {
        let l = l0 + 4u * w;
        let qlw = byte_word(blk + n * 64u + (s & 1u) * 32u + l);
        let nib = select(qlw & 0x0F0F0F0Fu, (qlw >> 4u) & 0x0F0F0F0Fu, s >= 2u);
        let qhw = byte_word(blk + 128u + n * 32u + l);
        let au = nib | (((qhw >> (2u * s)) & 0x03030303u) << 4u);
        let aw = qa[ab * 64u + j * 4u + w];
        tdot += dot4I8Packed(au, aw);
        sq += dot4I8Packed(0x01010101u, aw);
    }
    return f16_to_f32(byte_word(blk + 208u) & 0xFFFFu) * da[ab] * f32(sc * (tdot - 32 * sq));
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    sc: i32,
    j: u32,
    s: u32,
    ql: array<u32, 4>,
    qh: array<u32, 4>,
}

fn kload(blk: u32, j: u32) -> WItem {
    let n = j >> 3u;
    let rem = j & 7u;
    let s = rem >> 1u;
    let l0 = (rem & 1u) * 16u;
    let sc = bitcast<i32>(kbyte(blk + 192u + j) << 24u) >> 24;
    var ql: array<u32, 4>;
    var qh: array<u32, 4>;
    for (var w = 0u; w < 4u; w++) {
        let l = l0 + 4u * w;
        ql[w] = byte_word(blk + n * 64u + (s & 1u) * 32u + l);
        qh[w] = byte_word(blk + 128u + n * 32u + l);
    }
    return WItem(f16_to_f32(byte_word(blk + 208u) & 0xFFFFu), sc, j, s, ql, qh);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    var tdot = 0i;
    var sq = 0i;
    for (var w = 0u; w < 4u; w++) {
        let qlw = wi.ql[w];
        let nib = select(qlw & 0x0F0F0F0Fu, (qlw >> 4u) & 0x0F0F0F0Fu, wi.s >= 2u);
        let au = nib | (((wi.qh[w] >> (2u * wi.s)) & 0x03030303u) << 4u);
        let aw = qa[ab * 64u + wi.j * 4u + w];
        tdot += dot4I8Packed(au, aw);
        sq += dot4I8Packed(0x01010101u, aw);
    }
    return wi.d * da[ab] * f32(wi.sc * (tdot - 32 * sq));
}
