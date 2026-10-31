// IQ4_NL item (spec G2c-types). Block (18 bytes, 32 values): f16 d at 0, qs[16] at 2; byte j holds the codebook index of
// value j (low nibble) and value j + 16 (high nibble). The activation is Q8_0 with 32-value blocks, one per weight block.
// The codebook (binding 6) is kvalues_iq4nl. Matches vecdot::iq4_nl_sum_scalar.

const ITEMS: u32 = 1u;
const BLOCK_BYTES: u32 = 18u;

@group(0) @binding(6) var<storage, read> kvt: array<u32>;

fn kvpack(w: u32) -> u32 {
    return kvt[w & 15u] | (kvt[(w >> 8u) & 15u] << 8u) | (kvt[(w >> 16u) & 15u] << 16u) | (kvt[(w >> 24u) & 15u] << 24u);
}

fn kitem(blk: u32, ab: u32, it: u32) -> f32 {
    let dall = f16_to_f32(byte_word(blk) & 0xFFFFu) * da[ab];
    var s = 0i;
    for (var w = 0u; w < 4u; w++) {
        let qw = byte_word(blk + 2u + 4u * w);
        let lo = kvpack(qw & 0x0F0F0F0Fu);
        let hi = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
        s += dot4I8Packed(lo, qa[ab * 8u + w]) + dot4I8Packed(hi, qa[ab * 8u + 4u + w]);
    }
    return dall * f32(s);
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    q: array<u32, 4>,
}

fn kload(blk: u32, it: u32) -> WItem {
    var q: array<u32, 4>;
    for (var w = 0u; w < 4u; w++) {
        q[w] = byte_word(blk + 2u + 4u * w);
    }
    return WItem(f16_to_f32(byte_word(blk) & 0xFFFFu), q);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    var s = 0i;
    for (var w = 0u; w < 4u; w++) {
        let qw = wi.q[w];
        let lo = kvpack(qw & 0x0F0F0F0Fu);
        let hi = kvpack((qw >> 4u) & 0x0F0F0F0Fu);
        s += dot4I8Packed(lo, qa[ab * 8u + w]) + dot4I8Packed(hi, qa[ab * 8u + 4u + w]);
    }
    return wi.d * da[ab] * f32(s);
}
