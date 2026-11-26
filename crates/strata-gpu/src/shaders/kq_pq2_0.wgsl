// PQ2_0 item (Ternary Bonsai, S01-R033). The device models two 34-byte PQ2_0 blocks of 128 values as one 68-byte block of 256, the
// unit of the Q8_K activation the CPU reads for a row whose width is a multiple of 256 (`vecdot::pq2_0_q8_k`): item k is one
// 128-value half, f16 d at +34 k, 32 bytes of 2-bit codes after it (value = code - 1), dotted with the half's 32 activation words;
// `(d * da) * sumi` per half, the CPU's `sumf += (d0 * yd) * sumi`.

const ITEMS: u32 = 2u;
const BLOCK_BYTES: u32 = 68u;

fn kitem(blk: u32, ab: u32, k: u32) -> f32 {
    let sb = blk + 34u * k;
    let d0 = f16_to_f32(byte_word(sb) & 0xFFFFu);
    var t = 0i;
    for (var u = 0u; u < 8u; u++) {
        let qw = byte_word(sb + 2u + 4u * u);
        for (var kk = 0u; kk < 4u; kk++) {
            let q = (qw >> (8u * kk)) & 0xFFu;
            let f = (q & 3u) | (((q >> 2u) & 3u) << 8u) | (((q >> 4u) & 3u) << 16u) | (((q >> 6u) & 3u) << 24u);
            let aw = qa[ab * 64u + 32u * k + 4u * u + kk];
            t += dot4I8Packed(f, aw) - dot4I8Packed(0x01010101u, aw);
        }
    }
    return (d0 * da[ab]) * f32(t);
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d0: f32,
    k: u32,
    q: array<u32, 8>,
}

fn kload(blk: u32, k: u32) -> WItem {
    let sb = blk + 34u * k;
    var q: array<u32, 8>;
    for (var u = 0u; u < 8u; u++) {
        q[u] = byte_word(sb + 2u + 4u * u);
    }
    return WItem(f16_to_f32(byte_word(sb) & 0xFFFFu), k, q);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    var t = 0i;
    for (var u = 0u; u < 8u; u++) {
        let qw = wi.q[u];
        for (var kk = 0u; kk < 4u; kk++) {
            let q = (qw >> (8u * kk)) & 0xFFu;
            let f = (q & 3u) | (((q >> 2u) & 3u) << 8u) | (((q >> 4u) & 3u) << 16u) | (((q >> 6u) & 3u) << 24u);
            let aw = qa[ab * 64u + 32u * wi.k + 4u * u + kk];
            t += dot4I8Packed(f, aw) - dot4I8Packed(0x01010101u, aw);
        }
    }
    return (wi.d0 * da[ab]) * f32(t);
}
