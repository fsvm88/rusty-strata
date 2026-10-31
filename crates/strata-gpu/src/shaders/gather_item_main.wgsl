// Shared body of the per-kind embedding gather items of S19-R100 (the remaining integer kinds), in the style of
// `kquant_main.wgsl`: an item file (concatenated in front of this one) defines `BLOCK_VALUES` (values per GGUF block),
// `BLOCK_BYTES` (its byte size), any table bindings it reads (6 and 7, the uploads of `kquant.rs`) and
// `fn gitem(blk: u32, ci: u32) -> f32`, the value of element `ci` of the block at byte offset `blk` of the table,
// computed exactly as `strata_gguf::dequant::dequantize_row` computes it. The host writes the token id to `tok[0]`;
// `row_bytes` is the byte length of one table row and `e` its value count. One workgroup of 64 threads covers 64
// elements; a table row is a whole number of blocks.
//
// The buffer is the raw GGUF bytes read as u32 words, with the `len + 8` padding of `Gpu::upload`, so `byte_word` may
// read the word after the one holding its first byte (the matvec kernels do the same).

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
    if (c >= p.e) {
        return;
    }
    let row = tok[0];
    let blk = row * p.row_bytes + (c / BLOCK_VALUES) * BLOCK_BYTES;
    out[c] = gitem(blk, c % BLOCK_VALUES);
}
