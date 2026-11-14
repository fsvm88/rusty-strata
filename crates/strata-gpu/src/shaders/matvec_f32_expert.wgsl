// Grouped expert matvec of f32 weights (spec S19-R049): y[slot * rows + r] = sum_c W[e][r][c] * x[slot * x_slot + c],
// with e = ids[slot]. x_slot = 0 for a shared activation, cols for per-slot activations. Summed in the eight-lane order of
// `dot_f32_scalar`, as matvec_f32.wgsl. A workgroup of 64 threads covers 8 rows of one slot (wg.y is the slot).
//
// Residency (ADR 0018 slice 2, S08-R010..R012): with `use_map` set, w holds only this layer's resident experts,
// compacted into slot order, and `slot_map` (binding 8: n_expert i32 entries indexed by expert id) gives the slot of a
// routed id. A negative entry means the expert is not on the device: this workgroup writes y = 0 for that slot (the
// combine then adds nothing) and `moe_skips.wgsl` reports the id to the host. The branch is uniform per workgroup (it
// reads only wg.y and the map), so the barrier below stays uniform.

struct Params {
    rows: u32,
    cols: u32,
    x_slot: u32,
    use_map: u32, // 1: ids[slot] is an expert id, translated through slot_map; 0: it is the stack index
    _p0: u32,
    _p1: u32,
    _p2: u32,
    _p3: u32,
}

@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;
// `n_expert` expert slots of this layer, `-1` = not resident (read only when p.use_map != 0; the no-map path binds one
// dummy word).
@group(0) @binding(8) var<storage, read> slot_map: array<i32>;

var<workgroup> lanes: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let t = lid.x;
    let slot = wg.y;
    let r = wg.x * 8u + (t >> 3u);
    let lane = t & 7u;
    let valid = r < p.rows;
    var e = ids[slot];
    if (p.use_map != 0u) {
        // an id past the map is device data gone wrong (a poisoned router row): treat the slot as not resident
        if (e >= arrayLength(&slot_map)) {
            if (lane == 0u && valid) {
                y[slot * p.rows + r] = 0.0;
            }
            return;
        }
        let sl = slot_map[e];
        if (sl < 0) {
            if (lane == 0u && valid) {
                y[slot * p.rows + r] = 0.0;
            }
            return;
        }
        e = u32(sl);
    }
    var acc = 0.0;
    if (valid) {
        let base = (e * p.rows + r) * p.cols;
        let xo = slot * p.x_slot;
        for (var c = lane; c < p.cols; c += 8u) {
            acc += w[base + c] * x[xo + c];
        }
    }
    lanes[t] = acc;
    workgroupBarrier();
    if (lane == 0u && valid) {
        let g = t;
        y[slot * p.rows + r] = ((lanes[g] + lanes[g + 1u]) + (lanes[g + 2u] + lanes[g + 3u]))
             + ((lanes[g + 4u] + lanes[g + 5u]) + (lanes[g + 6u] + lanes[g + 7u]));
    }
}
