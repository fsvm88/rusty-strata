// IQ1_M item (spec G2c-types, ADR 0011). Block (56 bytes): qs[32] at 0 (four 8-bit grid bytes per 32-value group), qh[16]
// at 32 (two bytes per group: the 3rd index bit and the sign bits), sc u16[4] at 48. The block scale is the f16 built from
// the top nibbles of the four u16 words. The grid (binding 6) holds 2048 entries of two words of SIGNED bytes, so no
// sign split is needed. Item ib is 32-value group ib; the group contributes ls * (sumi1 + 0.125 * sumi2) with the
// group's two 6-bit-derived scales (ls1 for the first 16 values, ls2 for the rest). Matches vecdot::iq1_m_sums_scalar.

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 56u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;

fn kitem(blk: u32, ab: u32, ib: u32) -> f32 {
    let s0 = byte_word(blk + 48u) & 0xFFFFu;
    let s1 = byte_word(blk + 50u) & 0xFFFFu;
    let s2 = byte_word(blk + 52u) & 0xFFFFu;
    let s3 = byte_word(blk + 54u) & 0xFFFFu;
    let scale_bits = (s0 >> 12u) | ((s1 >> 8u) & 0x00F0u) | ((s2 >> 4u) & 0x0F00u) | (s3 & 0xF000u);
    let dsc = f16_to_f32(scale_bits) * da[ab];
    var scw = s0;
    if ((ib >> 1u) == 1u) {
        scw = s1;
    } else if ((ib >> 1u) == 2u) {
        scw = s2;
    } else if ((ib >> 1u) == 3u) {
        scw = s3;
    }
    let ls1 = i32(2u * ((scw >> (6u * (ib & 1u))) & 7u) + 1u);
    let ls2 = i32(2u * ((scw >> (6u * (ib & 1u) + 3u)) & 7u) + 1u);
    let h0 = kbyte(blk + 32u + 2u * ib);
    let h1 = kbyte(blk + 33u + 2u * ib);
    var sum1 = array<i32, 2>(0i, 0i);
    var sum2 = array<i32, 2>(0i, 0i);
    for (var l = 0u; l < 4u; l++) {
        let hb = select(h1, h0, l < 2u);
        let idx = kbyte(blk + 4u * ib + l) | ((hb << (8u - 4u * (l & 1u))) & 0x700u);
        let g_lo = grid[idx * 2u];
        let g_hi = grid[idx * 2u + 1u];
        let a_lo = qa[ab * 64u + ib * 8u + 2u * l];
        let a_hi = qa[ab * 64u + ib * 8u + 2u * l + 1u];
        let l1 = dot4I8Packed(g_lo, a_lo) + dot4I8Packed(g_hi, a_hi);
        let l2 = dot4I8Packed(0x01010101u, a_lo) + dot4I8Packed(0x01010101u, a_hi);
        var delta = 1i;
        if (l == 0u) { delta = select(1i, -1i, (h0 & 0x08u) != 0u); }
        if (l == 1u) { delta = select(1i, -1i, (h0 & 0x80u) != 0u); }
        if (l == 2u) { delta = select(1i, -1i, (h1 & 0x08u) != 0u); }
        if (l == 3u) { delta = select(1i, -1i, (h1 & 0x80u) != 0u); }
        sum1[l / 2u] += l1;
        sum2[l / 2u] += l2 * delta;
    }
    let c1 = ls1 * sum1[0] + ls2 * sum1[1];
    let c2 = ls1 * sum2[0] + ls2 * sum2[1];
    return dsc * (f32(c1) + 0.125 * f32(c2));
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    dsc: f32,
    ls1: i32,
    ls2: i32,
    h0: u32,
    h1: u32,
    ib: u32,
    code: u32,
}

fn kload(blk: u32, ib: u32) -> WItem {
    let s0 = byte_word(blk + 48u) & 0xFFFFu;
    let s1 = byte_word(blk + 50u) & 0xFFFFu;
    let s2 = byte_word(blk + 52u) & 0xFFFFu;
    let s3 = byte_word(blk + 54u) & 0xFFFFu;
    let scale_bits = (s0 >> 12u) | ((s1 >> 8u) & 0x00F0u) | ((s2 >> 4u) & 0x0F00u) | (s3 & 0xF000u);
    var scw = s0;
    if ((ib >> 1u) == 1u) {
        scw = s1;
    } else if ((ib >> 1u) == 2u) {
        scw = s2;
    } else if ((ib >> 1u) == 3u) {
        scw = s3;
    }
    let ls1 = i32(2u * ((scw >> (6u * (ib & 1u))) & 7u) + 1u);
    let ls2 = i32(2u * ((scw >> (6u * (ib & 1u) + 3u)) & 7u) + 1u);
    return WItem(
        f16_to_f32(scale_bits),
        ls1,
        ls2,
        kbyte(blk + 32u + 2u * ib),
        kbyte(blk + 33u + 2u * ib),
        ib,
        byte_word(blk + 4u * ib),
    );
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    let dsc = wi.dsc * da[ab];
    var sum1 = array<i32, 2>(0i, 0i);
    var sum2 = array<i32, 2>(0i, 0i);
    for (var l = 0u; l < 4u; l++) {
        let hb = select(wi.h1, wi.h0, l < 2u);
        let idx = ((wi.code >> (8u * l)) & 0xFFu) | ((hb << (8u - 4u * (l & 1u))) & 0x700u);
        let g_lo = grid[idx * 2u];
        let g_hi = grid[idx * 2u + 1u];
        let a_lo = qa[ab * 64u + wi.ib * 8u + 2u * l];
        let a_hi = qa[ab * 64u + wi.ib * 8u + 2u * l + 1u];
        let l1 = dot4I8Packed(g_lo, a_lo) + dot4I8Packed(g_hi, a_hi);
        let l2 = dot4I8Packed(0x01010101u, a_lo) + dot4I8Packed(0x01010101u, a_hi);
        var delta = 1i;
        if (l == 0u) {
            delta = select(1i, -1i, (wi.h0 & 0x08u) != 0u);
        }
        if (l == 1u) {
            delta = select(1i, -1i, (wi.h0 & 0x80u) != 0u);
        }
        if (l == 2u) {
            delta = select(1i, -1i, (wi.h1 & 0x08u) != 0u);
        }
        if (l == 3u) {
            delta = select(1i, -1i, (wi.h1 & 0x80u) != 0u);
        }
        sum1[l / 2u] += l1;
        sum2[l / 2u] += l2 * delta;
    }
    let c1 = wi.ls1 * sum1[0] + wi.ls2 * sum1[1];
    let c2 = wi.ls1 * sum2[0] + wi.ls2 * sum2[1];
    return dsc * (f32(c1) + 0.125 * f32(c2));
}
