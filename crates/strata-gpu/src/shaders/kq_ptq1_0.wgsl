// PTQ1_0 item (Ternary Bonsai, S01-R033). Block (28 bytes, 128 values): qs[24] at 0 (five trits per byte: t0 + 3 t1 + 9 t2 + 27 t3 +
// 81 t4), qh[2] at 24 (four trits per byte), f16 d at 26. Trit n of byte v is `(((v * 3^n) & 255) * 3 >> 8) - 1`. Element order
// (`dequant::ptq1_0_trits`): elements 0..79 are trit n = e / 16 of byte qs[e % 16]; 80..119 are trit n = (e - 80) / 8 of byte
// qs[16 + (e - 80) % 8]; 120..127 are trit n = (e - 120) / 2 of byte qh[(e - 120) % 2]. The activation is Q8_0 (32-value blocks), so
// the block has four items of 32 values, `d * da * sumi` per item (matches `vecdot::ptq1_0_sums_scalar`).

const ITEMS: u32 = 4u;
const BLOCK_BYTES: u32 = 28u;

fn trit_of(v: u32, n: u32) -> i32 {
    let p = select(select(select(select(1u, 3u, n == 1u), 9u, n == 2u), 27u, n == 3u), 81u, n == 4u);
    return i32((((v * p) & 0xFFu) * 3u) >> 8u) - 1;
}

// byte `i` (0..27) of the block held as seven little-endian words
fn wbyte(wd: array<u32, 7>, i: u32) -> u32 {
    return (wd[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
}

// the trit of element e (0..127) of the block
fn elem_trit(wd: array<u32, 7>, e: u32) -> i32 {
    if (e < 80u) {
        return trit_of(wbyte(wd, e % 16u), e / 16u);
    }
    if (e < 120u) {
        let e2 = e - 80u;
        return trit_of(wbyte(wd, 16u + e2 % 8u), e2 / 8u);
    }
    let e3 = e - 120u;
    return trit_of(wbyte(wd, 24u + e3 % 2u), e3 / 2u);
}

fn block_words(blk: u32) -> array<u32, 7> {
    var wd: array<u32, 7>;
    for (var i = 0u; i < 7u; i++) {
        wd[i] = byte_word(blk + 4u * i);
    }
    return wd;
}

fn dot32(wd: array<u32, 7>, k: u32, a: u32) -> i32 {
    var t = 0i;
    for (var w = 0u; w < 8u; w++) {
        let aw = qa[a * 8u + w];
        for (var b = 0u; b < 4u; b++) {
            let ai = bitcast<i32>(aw << (24u - 8u * b)) >> 24u;
            t += elem_trit(wd, 32u * k + 4u * w + b) * ai;
        }
    }
    return t;
}

fn kitem(blk: u32, ab: u32, k: u32) -> f32 {
    let wd = block_words(blk);
    let d0 = f16_to_f32((wd[6] >> 16u) & 0xFFFFu);
    let a = ab * 4u + k;
    return d0 * da[a] * f32(dot32(wd, k, a));
}

// --- Tiled (chunk) item (S19-R107): see `kq_q2_0.wgsl`. ---

struct WItem {
    d0: f32,
    k: u32,
    wd: array<u32, 7>,
}

fn kload(blk: u32, k: u32) -> WItem {
    let wd = block_words(blk);
    return WItem(f16_to_f32((wd[6] >> 16u) & 0xFFFFu), k, wd);
}

fn ksum(wi: WItem, ab: u32) -> f32 {
    let a = ab * 4u + wi.k;
    return wi.d0 * da[a] * f32(dot32(wi.wd, wi.k, a));
}
