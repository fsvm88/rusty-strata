// Q2_0 item (spec G2c-types). Block (18 bytes, 64 values): f16 d0 at 0, qs[16] at 2 (two 8-byte sub-blocks of 32 values,
// each value a 2-bit field f, value = f - 1). The activation is Q8_0 with 32-value blocks, so weight block ab has two
// activation blocks 2*ab and 2*ab+1; item k is sub-block k. The signed value is the dot of the fields (0..3) minus the
// dot of ones, the same split as the Q6_K offset. Matches vecdot::q2_0_sums_scalar.

const ITEMS: u32 = 2u;
const BLOCK_BYTES: u32 = 18u;

fn kitem(blk: u32, ab: u32, k: u32) -> f32 {
    let d0 = f16_to_f32(byte_word(blk) & 0xFFFFu);
    let a = ab * 2u + k;
    var t = 0i;
    for (var u = 0u; u < 2u; u++) {
        let qw = byte_word(blk + 2u + 8u * k + 4u * u);
        for (var kk = 0u; kk < 4u; kk++) {
            let q = (qw >> (8u * kk)) & 0xFFu;
            let f = (q & 3u) | (((q >> 2u) & 3u) << 8u) | (((q >> 4u) & 3u) << 16u) | (((q >> 6u) & 3u) << 24u);
            let aw = qa[a * 8u + 4u * u + kk];
            t += dot4I8Packed(f, aw) - dot4I8Packed(0x01010101u, aw);
        }
    }
    return d0 * da[a] * f32(t);
}

// --- Tiled (chunk) item (S19-R107): the same arithmetic as `kitem`, with the weight sub-block loaded once into `WItem`
// and dotted with each token's activation block by `ksum`. `kitem == ksum(kload(..), ..)` bit for bit. ---

struct WItem {
    d0: f32,
    k: u32,
    q: array<u32, 2>,
}

fn kload(blk: u32, k: u32) -> WItem {
    var q: array<u32, 2>;
    for (var u = 0u; u < 2u; u++) {
        q[u] = byte_word(blk + 2u + 8u * k + 4u * u);
    }
    return WItem(f16_to_f32(byte_word(blk) & 0xFFFFu), k, q);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    let a = ab * 2u + wi.k;
    var t = 0i;
    for (var u = 0u; u < 2u; u++) {
        let qw = wi.q[u];
        for (var kk = 0u; kk < 4u; kk++) {
            let q = (qw >> (8u * kk)) & 0xFFu;
            let f = (q & 3u) | (((q >> 2u) & 3u) << 8u) | (((q >> 4u) & 3u) << 16u) | (((q >> 6u) & 3u) << 24u);
            let aw = qa[a * 8u + 4u * u + kk];
            t += dot4I8Packed(f, aw) - dot4I8Packed(0x01010101u, aw);
        }
    }
    return wi.d0 * da[a] * f32(t);
}
