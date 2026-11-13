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


// Byte `off` of the table.


// Byte `j` (0..4) of the word `w`, little-endian.


// `v` with its sign bit set where bit `j` of `signs` is set: the CPU's `dequant.rs signed`, a bit flip (exactly `-v`
// for finite values), not a multiplication.


fn read_word(i: u32) -> u32 {
    return table[i];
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
