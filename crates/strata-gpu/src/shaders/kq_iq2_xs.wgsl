// IQ2_XS item (`strata_gguf::vecdot::iq2_xs_bsum_scalar`). Block (74 bytes): f16 d at 0, qs u16[32] at 2 (per 32-value
// group `ib`, four u16 at 2 + 8 ib: grid index in bits 0..9, sign index in bits 9..16), scales[8] at 66 (two 4-bit scales
// per group). The grid (binding 6) holds 512 entries of 8 bytes as two little-endian words; ksigns (binding 7) the 128
// sign masks.

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 74u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;
@group(0) @binding(7) var<storage, read> ksigns: array<u32>;

fn q16(w0: u32, w1: u32, l: u32) -> u32 {
    let w = select(w0, w1, l >= 2u);
    return (w >> (16u * (l & 1u))) & 0xFFFFu;
}

fn kitem(blk: u32, ab: u32, ib: u32) -> f32 {
    let dall = f16_to_f32(byte_word(blk) & 0xFFFFu) * da[ab];
    let sc = kbyte(blk + 66u + ib);
    let w0 = byte_word(blk + 2u + ib * 8u);
    let w1 = byte_word(blk + 6u + ib * 8u);
    var t0 = 0i;
    var t1 = 0i;
    for (var l = 0u; l < 4u; l++) {
        let q = q16(w0, w1, l);
        let idx = q & 511u;
        let g0 = grid[idx * 2u];
        let g1 = grid[idx * 2u + 1u];
        let sg = ksigns[q >> 9u] & 0xFFu;
        let a0 = qa[ab * 64u + ib * 8u + 2u * l];
        let a1 = qa[ab * 64u + ib * 8u + 2u * l + 1u];
        let s = dot4I8Packed(g0, a0) - 2 * dot4I8Packed(g0, a0 & expand4(sg & 15u))
              + dot4I8Packed(g1, a1) - 2 * dot4I8Packed(g1, a1 & expand4(sg >> 4u));
        if (l < 2u) {
            t0 += s;
        } else {
            t1 += s;
        }
    }
    let ls0 = i32(1u + 2u * (sc & 15u));
    let ls1 = i32(1u + 2u * (sc >> 4u));
    return 0.125 * dall * f32(ls0 * t0 + ls1 * t1);
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. The grid and sign lookups are weight-side and are hoisted. ---

struct WItem {
    d: f32,
    sc: u32,
    sgw: u32,
    ib: u32,
    g: array<u32, 8>,
}

fn kload(blk: u32, ib: u32) -> WItem {
    let w0 = byte_word(blk + 2u + ib * 8u);
    let w1 = byte_word(blk + 6u + ib * 8u);
    var g: array<u32, 8>;
    var sgw = 0u;
    for (var l = 0u; l < 4u; l++) {
        let q = q16(w0, w1, l);
        let idx = q & 511u;
        g[2u * l] = grid[idx * 2u];
        g[2u * l + 1u] = grid[idx * 2u + 1u];
        sgw |= (ksigns[q >> 9u] & 0xFFu) << (8u * l);
    }
    return WItem(f16_to_f32(byte_word(blk) & 0xFFFFu), kbyte(blk + 66u + ib), sgw, ib, g);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    let dall = wi.d * da[ab];
    var t0 = 0i;
    var t1 = 0i;
    for (var l = 0u; l < 4u; l++) {
        let g0 = wi.g[2u * l];
        let g1 = wi.g[2u * l + 1u];
        let sg = (wi.sgw >> (8u * l)) & 0xFFu;
        let a0 = qa[ab * 64u + wi.ib * 8u + 2u * l];
        let a1 = qa[ab * 64u + wi.ib * 8u + 2u * l + 1u];
        let s = dot4I8Packed(g0, a0) - 2 * dot4I8Packed(g0, a0 & expand4(sg & 15u))
              + dot4I8Packed(g1, a1) - 2 * dot4I8Packed(g1, a1 & expand4(sg >> 4u));
        if (l < 2u) {
            t0 += s;
        } else {
            t1 += s;
        }
    }
    let ls0 = i32(1u + 2u * (wi.sc & 15u));
    let ls1 = i32(1u + 2u * (wi.sc >> 4u));
    return 0.125 * dall * f32(ls0 * t0 + ls1 * t1);
}
