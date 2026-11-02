// Q2_K item (spec S19-R021, S19-R023, S19-R033; the layout of `dequant.rs q2_k`). Block (84 bytes): scales[16] at 0,
// qs[64] at 16, f16 d at 80, f16 dmin at 82. The scales are one byte per 16-value sub-block: the low nibble is the
// 4-bit scale, the high nibble the 4-bit min. Item g (0..8) is the 32 values g*32 .. g*32+32, i.e. sub-blocks 2g and
// 2g+1 (their 16-value halves). Each qs byte holds four 2-bit fields; field jj = (g % 4) of the four sub-block shifts
// 0, 2, 4, 6, and bytes of the item are qs[(g / 4) * 32 ..]. Matches vecdot::q2_k_block_scalar: the quant dot is
// sc(2g) * sum(lo half) + sc(2g+1) * sum(hi half), and the activation sum of the same halves weighted by the two mins,
// both exact in i32; each item's float contribution is d * isum - dmin * summs, scaled by da.

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 84u;

fn kitem(blk: u32, ab: u32, g: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk + 80u) & 0xFFFFu);
    let dmin = f16_to_f32(byte_word(blk + 82u) & 0xFFFFu);
    let sc_lo = kbyte(blk + 2u * g) & 0x0Fu;
    let sc_hi = kbyte(blk + 2u * g + 1u) & 0x0Fu;
    let mn_lo = kbyte(blk + 2u * g) >> 4u;
    let mn_hi = kbyte(blk + 2u * g + 1u) >> 4u;
    let shift = 2u * (g & 3u);
    var tot_lo = 0i;
    var tot_hi = 0i;
    var sa_lo = 0i;
    var sa_hi = 0i;
    for (var w = 0u; w < 8u; w++) {
        let qw = byte_word(blk + 16u + (g >> 2u) * 32u + 4u * w);
        let f = (qw >> shift) & 0x03030303u;
        let aw = qa[ab * 64u + g * 8u + w];
        let t = dot4I8Packed(f, aw);
        let s = dot4I8Packed(0x01010101u, aw);
        if (w < 4u) {
            tot_lo += t;
            sa_lo += s;
        } else {
            tot_hi += t;
            sa_hi += s;
        }
    }
    let isum = i32(sc_lo) * tot_lo + i32(sc_hi) * tot_hi;
    let summs = i32(mn_lo) * sa_lo + i32(mn_hi) * sa_hi;
    return da[ab] * (d * f32(isum) - dmin * f32(summs));
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    dmin: f32,
    sc_lo: i32,
    sc_hi: i32,
    mn_lo: i32,
    mn_hi: i32,
    g: u32,
    q: array<u32, 8>,
}

fn kload(blk: u32, g: u32) -> WItem {
    let d = f16_to_f32(byte_word(blk + 80u) & 0xFFFFu);
    let dmin = f16_to_f32(byte_word(blk + 82u) & 0xFFFFu);
    let sc_lo = kbyte(blk + 2u * g) & 0x0Fu;
    let sc_hi = kbyte(blk + 2u * g + 1u) & 0x0Fu;
    let mn_lo = kbyte(blk + 2u * g) >> 4u;
    let mn_hi = kbyte(blk + 2u * g + 1u) >> 4u;
    var q: array<u32, 8>;
    for (var w = 0u; w < 8u; w++) {
        q[w] = byte_word(blk + 16u + (g >> 2u) * 32u + 4u * w);
    }
    return WItem(d, dmin, i32(sc_lo), i32(sc_hi), i32(mn_lo), i32(mn_hi), g, q);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    let shift = 2u * (wi.g & 3u);
    var tot_lo = 0i;
    var tot_hi = 0i;
    var sa_lo = 0i;
    var sa_hi = 0i;
    for (var w = 0u; w < 8u; w++) {
        let f = (wi.q[w] >> shift) & 0x03030303u;
        let aw = qa[ab * 64u + wi.g * 8u + w];
        let t = dot4I8Packed(f, aw);
        let s = dot4I8Packed(0x01010101u, aw);
        if (w < 4u) {
            tot_lo += t;
            sa_lo += s;
        } else {
            tot_hi += t;
            sa_hi += s;
        }
    }
    let isum = wi.sc_lo * tot_lo + wi.sc_hi * tot_hi;
    let summs = wi.mn_lo * sa_lo + wi.mn_hi * sa_hi;
    return da[ab] * (wi.d * f32(isum) - wi.dmin * f32(summs));
}
