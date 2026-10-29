// Shared body of the device K-quant matvec kernels (spec S19-R023, S19-R024). A kind file (kq_*.wgsl), concatenated in
// front of this one, defines: `ITEMS` (items per 256-value weight block), `BLOCK_BYTES` (its GGUF block size) and
// `fn kitem(blk: u32, ab: u32, it: u32) -> f32`, the float contribution of item `it` of the block at byte offset `blk`
// of the stack, against Q8_K activation block `ab` (global block index). Extra bindings a kind reads are declared there.
// Workgroup: 256 threads, LANES per row (ROWS = 256 / LANES rows per workgroup). Dispatch (ceil(rows / ROWS), slots, 1).
// Output y[slot * rows + row]. The Rust side mirrors LANES as `KQ_LANES` in kquant.rs.

const LANES: u32 = 32u;
const ROWS: u32 = 256u / LANES;

// Bit j of n (j < 4) to byte j of the result: 0xFF where the bit is set, 0 elsewhere. Used to split signs: a signed
// sum over packed bytes is dot(g, a) - 2 * dot(g, a & expand4(mask)) (the kinds' sign rule, ADR 0011).
fn expand4(n: u32) -> u32 {
    let m = (n & 1u) | ((n & 2u) << 7u) | ((n & 4u) << 14u) | ((n & 8u) << 21u);
    return m * 255u;
}

struct Params {
    rows: u32,
    blocks: u32,        // 256-value blocks per row
    row_bytes: u32,     // blocks * BLOCK_BYTES
    x_slot: u32,        // activation blocks per slot (per-slot activation), 0 for a shared activation
    expert_bytes: u32,  // rows * row_bytes
    use_ids: u32,       // 1: the slot's expert is ids[slot]; 0: expert 0 (dense)
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> qa: array<u32>;
@group(0) @binding(2) var<storage, read> da: array<f32>;
@group(0) @binding(3) var<storage, read> ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> red: array<f32, 256>;

// The 4 bytes starting at byte offset `off` of the weight stream (any alignment).
fn byte_word(off: u32) -> u32 {
    let wi = off >> 2u;
    let s = (off & 3u) * 8u;
    let lo = w[wi];
    if (s == 0u) {
        return lo;
    }
    return (lo >> s) | (w[wi + 1u] << (32u - s));
}

fn kbyte(off: u32) -> u32 {
    return byte_word(off) & 0xFFu;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let rl = t / LANES;
    let lane = t % LANES;
    let r = wg.x * ROWS + rl;
    let s = wg.y;
    let valid = r < p.rows;
    var e = 0u;
    if (p.use_ids != 0u) {
        e = ids[s];
    }
    let base = e * p.expert_bytes + r * p.row_bytes;
    let xb = s * p.x_slot;
    var acc = 0.0;
    if (valid) {
        let items = p.blocks * ITEMS;
        for (var it = lane; it < items; it += LANES) {
            let b = it / ITEMS;
            acc += kitem(base + b * BLOCK_BYTES, xb + b, it - b * ITEMS);
        }
    }
    red[t] = acc;
    workgroupBarrier();
    for (var h = LANES / 2u; h > 0u; h = h >> 1u) {
        if (lane < h) {
            red[t] = red[t] + red[t + h];
        }
        workgroupBarrier();
    }
    if (lane == 0u && valid) {
        y[s * p.rows + r] = red[t];
    }
}
