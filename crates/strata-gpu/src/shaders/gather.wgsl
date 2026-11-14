// Embedding gather (spec S19-R050, S19-R075): out[c] = dequant(table[token][c]) for one row of `e` values. The token id is
// tok[0], written by the host before the submission. The table is the raw GGUF bytes, read as u32 words. Kinds: 0 = F32,
// 1 = F16, 2 = BF16, 3 = Q8_0 (34-byte blocks: f16 scale, 32 i8 quants; the value is d * q, as the CPU dequantises it),
// 4 = Q4_K, 5 = Q5_K, 6 = Q6_K (256-value blocks; the bit fields and the float order of strata_gguf::dequant). For kinds
// 4 to 6, `row_bytes` is the byte length of one row (e / 256 blocks).

struct Params {
    e: u32,
    kind: u32,
    row_bytes: u32,
    _p0: u32,
}

@group(0) @binding(0) var<storage, read> table: array<u32>;
@group(0) @binding(1) var<storage, read> tok: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

fn byte_at(off: u32) -> u32 {
    return (table[off / 4u] >> ((off % 4u) * 8u)) & 0xffu;
}

// The f16 at an even byte offset, as f32.
fn f16_at(off: u32) -> f32 {
    let h = (table[off / 4u] >> ((off % 4u) * 8u)) & 0xffffu;
    return unpack2x16float(h).x;
}

// The 6-bit scale and min of sub-block j (0..8) of a Q4_K or Q5_K block at `blk` (dequant.rs scale_min_k4; the scales
// are the 12 bytes at blk + 4).
fn scale_min(blk: u32, j: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(byte_at(blk + 4u + j) & 63u, byte_at(blk + 8u + j) & 63u);
    }
    return vec2<u32>(
        (byte_at(blk + 8u + j) & 15u) | ((byte_at(blk + j) >> 6u) << 4u),
        (byte_at(blk + 8u + j) >> 4u) | ((byte_at(blk + 4u + j) >> 6u) << 4u),
    );
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p.e) {
        return;
    }
    let row = tok[0];
    // The token id comes from the device (a prompt token or a sampled one): a row past the table would read another
    // allocation's bytes (WGSL has no trapping OOB access), so a corrupt id is a skipped write, never a wild read.
    // `p.row_bytes` is the true byte length of one row for every kind, set by the host.
    if (row >= (arrayLength(&table) * 4u) / max(p.row_bytes, 1u)) {
        return;
    }
    var v = 0.0;
    if (p.kind == 0u) {
        v = bitcast<f32>(table[row * p.e + c]);
    } else if (p.kind == 1u) {
        let off = row * p.e * 2u + c * 2u;
        v = f16_at(off);
    } else if (p.kind == 2u) {
        let off = row * p.e * 2u + c * 2u;
        let h = (table[off / 4u] >> ((off % 4u) * 8u)) & 0xffffu;
        v = bitcast<f32>(h << 16u);
    } else if (p.kind == 3u) {
        let blk = row * p.row_bytes + (c / 32u) * 34u;
        let d = f16_at(blk);
        let q = bitcast<i32>(byte_at(blk + 2u + (c % 32u)) << 24u) >> 24u;
        v = d * f32(q);
    } else if (p.kind == 4u || p.kind == 5u) {
        // dequant.rs q4_k and q5_k: value = d1 * q - m1 with d1 = d * sc and m1 = dmin * m (two rounded products, then the
        // difference). Sub-block j = 2g + h is 32 values: group g (64 values), half h (low or high nibbles). Q5_K adds
        // bit j of qh (at blk + 16 + l) as 16. Q4_K: qs at blk + 16; Q5_K: qh at blk + 16, qs at blk + 48.
        let blk = row * p.row_bytes + (c / 256u) * select(144u, 176u, p.kind == 5u);
        let ci = c % 256u;
        let j = ci / 32u;
        let l = ci % 32u;
        let g = j / 2u;
        let h = j & 1u;
        let d = f16_at(blk);
        let dmin = f16_at(blk + 2u);
        let sm = scale_min(blk, j);
        let d1 = d * f32(sm.x);
        let m1 = dmin * f32(sm.y);
        var nib = 0u;
        if (p.kind == 4u) {
            nib = (byte_at(blk + 16u + g * 32u + l) >> (4u * h)) & 0xfu;
        } else {
            nib = ((byte_at(blk + 48u + g * 32u + l) >> (4u * h)) & 0xfu)
                + (((byte_at(blk + 16u + l) >> j) & 1u) << 4u);
        }
        v = d1 * f32(nib) - m1;
    } else {
        // Q6_K (dequant.rs q6_k): ql[128] at 0, qh[64] at 128, scales[16] (i8) at 192, f16 d at 208. Element ci is half
        // n = ci / 128, quarter k = (ci % 128) / 32, index l = ci % 32; the value is (d * scale) * q, with
        // q = (4 bits | 2 bits << 4) - 32 and scale = scales[n * 8 + l / 16 + 2k].
        let blk = row * p.row_bytes + (c / 256u) * 210u;
        let ci = c % 256u;
        let n = ci / 128u;
        let k = (ci % 128u) / 32u;
        let l = ci % 32u;
        let is = l / 16u;
        let ql = byte_at(blk + n * 64u + l + (k & 1u) * 32u);
        let nib = (ql >> (4u * (k >> 1u))) & 0xfu;
        let hb = (byte_at(blk + 128u + n * 32u + l) >> (2u * k)) & 3u;
        let q = i32(nib | (hb << 4u)) - 32;
        let sc = bitcast<i32>(byte_at(blk + 192u + n * 8u + is + 2u * k) << 24u) >> 24u;
        v = (f16_at(blk + 208u) * f32(sc)) * f32(q);
    }
    out[c] = v;
}
