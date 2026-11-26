// The device form of the three Ternary Bonsai 2-bit packings (Q2_0, PQ2_0, PTQ1_0 after its repack; `kquant::device_form`): one
// 36-byte block of 128 values, word-aligned, with the 2-bit codes transposed inside every 16-weight word so that one shift and one mask
// give four lanes that line up with one activation word. Word 0: the f16 scales, `d0` (weights 0..63) in the low half and `d1` (64..127)
// in the high half (the two halves of a Q2_0 pair; a PQ2_0 block stores the same scale twice). Words 1..8: word w holds the weights
// 16 w .. 16 w + 15 with byte b, field j (bits 2 j of byte b) = the code of weight 16 w + 4 j + b (value = code - 1). The activation is
// Q8_0 (32-value blocks): item k of a block is its weights 32 k .. 32 k + 31, two code words, eight activation words;
//   sum = d * da * (sum_j dot(field j of c0, aw j) + dot(field j of c1, aw 4 + j) - sum of the activation block).
// The old forms read 2-bit codes through unaligned byte reads and 14 operations per weight byte; this one reads aligned words and
// spends about 40 operations on 32 weights (`vecdot::pq2_0_sums_scalar` and `q2_0_sums_scalar` are the references).

const ITEMS: u32 = 4u;
const BLOCK_BYTES: u32 = 36u;

fn item_sum(c0: u32, c1: u32, a: u32) -> i32 {
    var t = 0i;
    var s = 0i;
    for (var j = 0u; j < 4u; j++) {
        let f0 = (c0 >> (2u * j)) & 0x03030303u;
        let f1 = (c1 >> (2u * j)) & 0x03030303u;
        let a0 = qa[a * 8u + j];
        let a1 = qa[a * 8u + 4u + j];
        t += dot4I8Packed(f0, a0) + dot4I8Packed(f1, a1);
        s += dot4I8Packed(0x01010101u, a0) + dot4I8Packed(0x01010101u, a1);
    }
    return t - s;
}

fn kitem(blk: u32, ab: u32, k: u32) -> f32 {
    let w0 = read_word(blk >> 2u);
    let d = f16_to_f32((w0 >> (16u * (k >> 1u))) & 0xFFFFu);
    let c0 = read_word((blk >> 2u) + 1u + 2u * k);
    let c1 = read_word((blk >> 2u) + 2u + 2u * k);
    let a = ab * 4u + k;
    return d * da[a] * f32(item_sum(c0, c1, a));
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d: f32,
    k: u32,
    c0: u32,
    c1: u32,
}

fn kload(blk: u32, k: u32) -> WItem {
    let w0 = read_word(blk >> 2u);
    let d = f16_to_f32((w0 >> (16u * (k >> 1u))) & 0xFFFFu);
    return WItem(d, k, read_word((blk >> 2u) + 1u + 2u * k), read_word((blk >> 2u) + 2u + 2u * k));
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    let a = ab * 4u + wi.k;
    return wi.d * da[a] * f32(item_sum(wi.c0, wi.c1, a));
}
