// IQ3_XXS item (spec G2c-types, ADR 0011). Block (98 bytes): f16 d at 0, q3[64] at 2 (two grid indices per 8 values),
// then per 32-value group a u32 aux at 66 + 4g (signs 7 bits x 4 and the 4-bit scale in the top bits). The grid
// (binding 6) holds 256 one-word entries; ksigns (binding 7) the 128 sign masks. Matches vecdot::iq3_xxs_bsum_scalar
// (factor 0.25).

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 98u;

@group(0) @binding(6) var<storage, read> grid: array<u32>;
@group(0) @binding(7) var<storage, read> ksigns: array<u32>;

fn kitem(blk: u32, ab: u32, g: u32) -> f32 {
    let dall = f16_to_f32(byte_word(blk) & 0xFFFFu) * da[ab];
    let aux = byte_word(blk + 66u + 4u * g);
    let ls = i32(2u * (aux >> 28u) + 1u);
    var t = 0i;
    for (var l = 0u; l < 4u; l++) {
        let g1 = grid[kbyte(blk + 2u + g * 8u + 2u * l)];
        let g2 = grid[kbyte(blk + 2u + g * 8u + 2u * l + 1u)];
        let ks = ksigns[(aux >> (7u * l)) & 127u];
        let a_lo = qa[ab * 64u + g * 8u + 2u * l];
        let a_hi = qa[ab * 64u + g * 8u + 2u * l + 1u];
        t += dot4I8Packed(g1, a_lo) - 2 * dot4I8Packed(g1, a_lo & expand4(ks & 15u))
           + dot4I8Packed(g2, a_hi) - 2 * dot4I8Packed(g2, a_hi & expand4(ks >> 4u));
    }
    return 0.25 * dall * f32(ls * t);
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    aux: u32,
    g: u32,
    q: array<u32, 4>,
}

fn kload(blk: u32, g: u32) -> WItem {
    var q: array<u32, 4>;
    for (var l = 0u; l < 4u; l++) {
        q[l] = byte_word(blk + 2u + g * 8u + 2u * l);
    }
    return WItem(f16_to_f32(byte_word(blk) & 0xFFFFu), byte_word(blk + 66u + 4u * g), g, q);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    let dall = wi.d * da[ab];
    let ls = i32(2u * (wi.aux >> 28u) + 1u);
    var t = 0i;
    for (var l = 0u; l < 4u; l++) {
        let g1 = grid[wi.q[l] & 0xFFu];
        let g2 = grid[(wi.q[l] >> 8u) & 0xFFu];
        let ks = ksigns[(wi.aux >> (7u * l)) & 127u];
        let a_lo = qa[ab * 64u + wi.g * 8u + 2u * l];
        let a_hi = qa[ab * 64u + wi.g * 8u + 2u * l + 1u];
        t += dot4I8Packed(g1, a_lo) - 2 * dot4I8Packed(g1, a_lo & expand4(ks & 15u))
           + dot4I8Packed(g2, a_hi) - 2 * dot4I8Packed(g2, a_hi & expand4(ks >> 4u));
    }
    return 0.25 * dall * f32(ls * t);
}
