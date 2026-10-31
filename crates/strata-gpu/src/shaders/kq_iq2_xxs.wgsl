// IQ2_XXS item (spec G2c-types, ADR 0011). Block (66 bytes): f16 d at 0, qs u16[32] at 2 (per 32-value group: four grid
// bytes a0 at 2 + 8g, then the signs (7 bits x 4) and the 4-bit scale in a1 at 6 + 8g). The grid (binding 6) holds 256
// entries of two words; ksigns (binding 7) holds the 128 sign masks. Matches vecdot::iq2_xxs_bsum_scalar (factor 0.125).

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 66u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;
@group(0) @binding(7) var<storage, read> ksigns: array<u32>;

fn kitem(blk: u32, ab: u32, g: u32) -> f32 {
    let dall = f16_to_f32(byte_word(blk) & 0xFFFFu) * da[ab];
    let o = blk + 2u + 8u * g;
    let a0 = byte_word(o);
    let a1 = byte_word(o + 4u);
    let ls = i32(2u * (a1 >> 28u) + 1u);
    var t = 0i;
    for (var l = 0u; l < 4u; l++) {
        let idx = (a0 >> (8u * l)) & 0xFFu;
        let g0 = grid[idx * 2u];
        let g1 = grid[idx * 2u + 1u];
        let ks = ksigns[(a1 >> (7u * l)) & 127u];
        let a_lo = qa[ab * 64u + g * 8u + 2u * l];
        let a_hi = qa[ab * 64u + g * 8u + 2u * l + 1u];
        t += dot4I8Packed(g0, a_lo) - 2 * dot4I8Packed(g0, a_lo & expand4(ks & 15u))
           + dot4I8Packed(g1, a_hi) - 2 * dot4I8Packed(g1, a_hi & expand4(ks >> 4u));
    }
    return 0.125 * dall * f32(ls * t);
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    ls: i32,
    g: u32,
    a0: u32,
    a1: u32,
}

fn kload(blk: u32, g: u32) -> WItem {
    let o = blk + 2u + 8u * g;
    let a0 = byte_word(o);
    let a1 = byte_word(o + 4u);
    return WItem(f16_to_f32(byte_word(blk) & 0xFFFFu), i32(2u * (a1 >> 28u) + 1u), g, a0, a1);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    let dall = wi.d * da[ab];
    var t = 0i;
    for (var l = 0u; l < 4u; l++) {
        let idx = (wi.a0 >> (8u * l)) & 0xFFu;
        let g0 = grid[idx * 2u];
        let g1 = grid[idx * 2u + 1u];
        let ks = ksigns[(wi.a1 >> (7u * l)) & 127u];
        let a_lo = qa[ab * 64u + wi.g * 8u + 2u * l];
        let a_hi = qa[ab * 64u + wi.g * 8u + 2u * l + 1u];
        t += dot4I8Packed(g0, a_lo) - 2 * dot4I8Packed(g0, a_lo & expand4(ks & 15u))
           + dot4I8Packed(g1, a_hi) - 2 * dot4I8Packed(g1, a_hi & expand4(ks >> 4u));
    }
    return 0.125 * dall * f32(wi.ls * t);
}
