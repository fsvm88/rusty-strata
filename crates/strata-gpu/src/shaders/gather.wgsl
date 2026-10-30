// Embedding gather (spec S19-R050): out[c] = dequant(table[token][c]) for one row of `e` values. The token id is
// tok[0], written by the host before the submission. The table is the raw GGUF bytes, read as u32 words. Kinds: 0 = F32,
// 1 = F16, 2 = BF16, 3 = Q8_0 (34-byte blocks: f16 scale, 32 i8 quants; the value is d * q, as the CPU dequantises it).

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

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= p.e) {
        return;
    }
    let row = tok[0];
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
    } else {
        let blk = row * p.row_bytes + (c / 32u) * 34u;
        let d = f16_at(blk);
        let q = bitcast<i32>(byte_at(blk + 2u + (c % 32u)) << 24u) >> 24u;
        v = d * f32(q);
    }
    out[c] = v;
}
