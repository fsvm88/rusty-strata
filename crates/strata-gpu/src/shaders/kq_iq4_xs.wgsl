// IQ4_XS item (spec G2c-types, ADR 0011). Block (136 bytes): f16 d at 0, scales_h u16 at 2 (two high bits per group),
// scales_l[4] at 4 (low four bits, two per byte), qs[128] at 8. Item kk is 32-value group kk: its scale is
// (low nibble | high 2 bits << 4) - 32. The codebook (binding 6) is kvalues_iq4nl: 16 signed values, one byte each.
// Matches vecdot::iq4_xs_sums_scalar and iq4_xs_dot_with.

const ITEMS: u32 = 8u;
const BLOCK_BYTES: u32 = 136u;

@group(0) @binding(6) var<storage, read> kvt: array<u32>;

// Four 4-bit codebook indices (bytes 0..3 of w, low nibble) to the packed signed values of the codebook.
fn kvpack(w: u32) -> u32 {
    return kvt[w & 15u] | (kvt[(w >> 8u) & 15u] << 8u) | (kvt[(w >> 16u) & 15u] << 16u) | (kvt[(w >> 24u) & 15u] << 24u);
}

fn kitem(blk: u32, ab: u32, kk: u32) -> f32 {
    let d = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let sh = byte_word(blk + 2u) & 0xFFFFu;
    let sl = kbyte(blk + 4u + (kk >> 1u));
    let lo4 = (sl >> (4u * (kk & 1u))) & 15u;
    let hi2 = (sh >> (2u * kk)) & 3u;
    let ls = i32(lo4 | (hi2 << 4u)) - 32;
    var s = 0i;
    for (var w = 0u; w < 4u; w++) {
        let qw = byte_word(blk + 8u + kk * 16u + 4u * w);
        let lo = kvpack(qw & 0x0F0F0F0Fu);
        let hi = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
        s += dot4I8Packed(lo, qa[ab * 64u + kk * 8u + w]) + dot4I8Packed(hi, qa[ab * 64u + kk * 8u + 4u + w]);
    }
    return d * da[ab] * f32(ls * s);
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    ls: i32,
    kk: u32,
    q: array<u32, 4>,
}

fn kload(blk: u32, kk: u32) -> WItem {
    let sh = byte_word(blk + 2u) & 0xFFFFu;
    let sl = kbyte(blk + 4u + (kk >> 1u));
    let lo4 = (sl >> (4u * (kk & 1u))) & 15u;
    let hi2 = (sh >> (2u * kk)) & 3u;
    var q: array<u32, 4>;
    for (var w = 0u; w < 4u; w++) {
        q[w] = byte_word(blk + 8u + kk * 16u + 4u * w);
    }
    return WItem(f16_to_f32(byte_word(blk) & 0xFFFFu), i32(lo4 | (hi2 << 4u)) - 32, kk, q);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    var s = 0i;
    for (var w = 0u; w < 4u; w++) {
        let qw = wi.q[w];
        let lo = kvpack(qw & 0x0F0F0F0Fu);
        let hi = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
        s += dot4I8Packed(lo, qa[ab * 64u + wi.kk * 8u + w]) + dot4I8Packed(hi, qa[ab * 64u + wi.kk * 8u + 4u + w]);
    }
    return wi.d * da[ab] * f32(wi.ls * s);
}
