// Q5_K item (spec S19-R026, extended by the G2c-types item). Block (176 bytes): f16 d at 0, f16 dmin at 2, scales[12] at
// 4, qh[32] at 16, qs[128] at 48. Item sub = 2j + hi is the low (hi = 0) or high (hi = 1) nibbles of group j (32 values);
// the fifth bit is qh bit 2j+hi of byte l, added as 16. Matches vecdot::k_block_scalar(has_qh = true).

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 176u;

fn kitem(blk: u32, ab: u32, sub: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let dmin = f16_to_f32(byte_word(blk + 2u) & 0xFFFFu);
    let dm = k4_scale_min(blk, sub);
    let j = sub >> 1u;
    let hi = sub & 1u;
    var tot = 0i;
    var sa = 0i;
    for (var w = 0u; w < 8u; w++) {
        let qw = byte_word(blk + 48u + j * 32u + 4u * w);
        let qhw = byte_word(blk + 16u + 4u * w);
        let nib = nibbles(qw, hi == 1u);
        let au = nib | (((qhw >> (2u * j + hi)) & 0x01010101u) << 4u);
        let aw = qa[ab * 64u + j * 16u + hi * 8u + w];
        tot += dot4I8Packed(au, aw);
        sa += dot4I8Packed(0x01010101u, aw);
    }
    return da[ab] * (d * f32(i32(dm.x) * tot) - dmin * f32(i32(dm.y) * sa));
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
    qh: array<u32, 8>,
}

fn kload(blk: u32, sub: u32) -> WItem {
    let dm = k4_scale_min(blk, sub);
    let j = sub >> 1u;
    let hi = sub & 1u;
    let q = k8_words(blk + 48u + j * 32u);
    let qh = k8_words(blk + 16u);
    return WItem(
        f16_to_f32(byte_word(blk) & 0xFFFFu),
        f16_to_f32(byte_word(blk + 2u) & 0xFFFFu),
        i32(dm.x),
        i32(dm.y),
        j,
        hi,
        q,
        qh,
    );
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    var tot = 0i;
    var sa = 0i;
    for (var w = 0u; w < 8u; w++) {
        let nib = nibbles(wi.q[w], wi.hi == 1u);
        let au = nib | (((wi.qh[w] >> (2u * wi.j + wi.hi)) & 0x01010101u) << 4u);
        let aw = qa[ab * 64u + wi.j * 16u + wi.hi * 8u + w];
        tot += dot4I8Packed(au, aw);
        sa += dot4I8Packed(0x01010101u, aw);
    }
    return da[ab] * (wi.d * f32(wi.sc * tot) - wi.dmin * f32(wi.mn * sa));
}
