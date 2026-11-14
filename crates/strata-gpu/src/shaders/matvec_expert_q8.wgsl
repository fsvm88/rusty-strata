// Grouped expert matvec (S19-R015). Workgroup (r, s) computes y[s * rows + r] = dot(row r of expert ids[s], activation
// of slot s), with Q8_0 weights read in place from the expert stack w (expert e starts at byte e * expert_bytes) and the
// activation quantised on the device (quant_q8_0 layout: 8 words and one f32 scale per block). x_slot = 0 reads one
// shared activation for every slot; x_slot = blocks per slot reads slot s's own activation at block s * x_slot.
// Per block the integer sum is exact; the combine follows matvec_q8_0_q8.wgsl (dall * sumi, blocks in order).
// 256 threads: a pass covers 32 blocks with 8 lanes each (lane l adds the products of word l of the block).
//
// Residency (ADR 0018 slice 2, S08-R010..R012): with `use_map` set, w holds only this layer's resident experts,
// compacted into slot order, and `slot_map` (binding 8: n_expert i32 entries indexed by expert id) gives the slot of a
// routed id. A negative entry means the expert is not on the device: this workgroup writes y = 0 for that slot (the
// combine then adds nothing) and `moe_skips.wgsl` reports the id to the host. The branch is uniform per workgroup (it
// reads only wg.y and the map), so the workgroup barriers below stay uniform.

struct Params {
    rows: u32,
    blocks: u32,       // Q8_0 blocks per row (cols / 32)
    row_bytes: u32,    // blocks * 34
    x_slot: u32,       // activation blocks per slot, 0 for a shared activation
    expert_bytes: u32, // rows * row_bytes
    use_map: u32,      // 1: ids[s] is an expert id, translated through slot_map; 0: it is the stack index
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> qa: array<u32>;
@group(0) @binding(2) var<storage, read> da: array<f32>;
@group(0) @binding(3) var<storage, read> ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;
// `n_expert` expert slots of this layer, `-1` = not resident (read only when p.use_map != 0; the no-map path binds one
// dummy word).
@group(0) @binding(8) var<storage, read> slot_map: array<i32>;

var<workgroup> isum: array<i32, 256>;
var<workgroup> partial: array<f32, 256>;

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

// Signed byte k (0..3) of a word, as i32.
fn i8_at(word: u32, k: u32) -> i32 {
    return bitcast<i32>(word << (24u - 8u * k)) >> 24u;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wg.x;
    let s = wg.y;
    let t = lid.x;
    let valid = r < p.rows;
    var e = ids[s];
    if (p.use_map != 0u) {
        // `ids` is device data (router top-k): an id past the map would read another allocation (WGSL does not trap).
        // Treat it as not resident: this slot adds nothing, and the host path (`moe_skips`) reports the id.
        if (e >= arrayLength(&slot_map)) {
            if (t == 0u && valid) {
                y[s * p.rows + r] = 0.0;
            }
            return;
        }
        let sl = slot_map[e];
        if (sl < 0) {
            if (t == 0u && valid) {
                y[s * p.rows + r] = 0.0;
            }
            return;
        }
        e = u32(sl);
    }
    let base = e * p.expert_bytes + r * p.row_bytes;
    let xb = s * p.x_slot;
    var acc = 0.0;
    for (var b0 = 0u; b0 < p.blocks; b0 += 32u) {
        let b = b0 + (t >> 3u);
        let l = t & 7u;
        var si = 0i;
        if (valid && b < p.blocks) {
            let blk = base + b * 34u;
            let wq = byte_word(blk + 2u + 4u * l);
            let aq = qa[(xb + b) * 8u + l];
            for (var j = 0u; j < 4u; j++) {
                si += i8_at(wq, j) * i8_at(aq, j);
            }
        }
        isum[t] = si;
        workgroupBarrier();
        if (t < 32u) {
            let bb = b0 + t;
            if (valid && bb < p.blocks) {
                var tot = 0i;
                for (var q = 0u; q < 8u; q++) {
                    tot += isum[t * 8u + q];
                }
                let blk = base + bb * 34u;
                let dall = f16_to_f32(byte_word(blk) & 0xFFFFu) * da[xb + bb];
                acc += dall * f32(tot);
            }
        }
        workgroupBarrier();
    }
    partial[t] = acc;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h = h >> 1u) {
        if (t < h) {
            partial[t] = partial[t] + partial[t + h];
        }
        workgroupBarrier();
    }
    if (t == 0u && valid) {
        y[s * p.rows + r] = partial[0];
    }
}
