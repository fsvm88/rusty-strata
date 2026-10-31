// Chunk per-kind embedding gather (spec S19-R107/R108): as gather_item_main.wgsl for `t` tokens. The item file in front
// defines `BLOCK_VALUES`, `BLOCK_BYTES`, its table bindings and `gitem`; the workgroup (e values, token `gid.y`) writes
// `out[gid.y * e ..]` from the row of `tok[gid.y]`, byte-for-byte the one-token kernel's computation.

struct Params {
    e: u32,
    kind: u32,
    row_bytes: u32,
    t: u32,   // tokens in the chunk (the grid's y)
}

@group(0) @binding(0) var<storage, read> table: array<u32>;
@group(0) @binding(1) var<storage, read> tok: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

// The 4 bytes starting at byte offset `off` of the table (any alignment).
fn byte_word(off: u32) -> u32 {
    let wi = off >> 2u;
    let s = (off & 3u) * 8u;
    let lo = table[wi];
    if (s == 0u) {
        return lo;
    }
    return (lo >> s) | (table[wi + 1u] << (32u - s));
}

// Byte `off` of the table.
fn kbyte(off: u32) -> u32 {
    return byte_word(off) & 0xFFu;
}

// Byte `j` (0..4) of the word `w`, little-endian.
fn word_byte(w: u32, j: u32) -> u32 {
    return (w >> (8u * j)) & 0xFFu;
}

// `v` with its sign bit set where bit `j` of `signs` is set: the CPU's `dequant.rs signed`, a bit flip (exactly `-v`
// for finite values), not a multiplication.
fn signed(v: f32, signs: u32, j: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) ^ (((signs >> j) & 1u) << 31u));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    let ti = gid.y;
    if (c >= p.e || ti >= p.t) {
        return;
    }
    let row = tok[ti];
    let blk = row * p.row_bytes + (c / BLOCK_VALUES) * BLOCK_BYTES;
    out[ti * p.e + c] = gitem(blk, c % BLOCK_VALUES);
}
