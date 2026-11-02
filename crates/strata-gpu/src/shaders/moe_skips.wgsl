// Per-token non-resident expert report (ADR 0018 slice 2, S08-R010). One workgroup of one thread reads the router's
// selection `ids` (k experts, slot order), translates each id through the layer's `slot_map` (n_expert i32 entries,
// `-1` = not on the device) and writes:
//
//   out[0]     = the number `c` of routed experts that are not resident
//   out[1 + j] = the id of the j-th such expert, in the router's slot order (0 <= j < c)
//   out[1 + j] = 0 for c <= j < k (the tail is zeroed, so the readback does not depend on the previous token)
//
// The buffer holds `1 + k` u32 words. The host reads it after a token (`MoeLayer::skipped_experts`); ADR 0018 slice 3
// computes those experts on the CPU and adds their weighted contribution to the device's `ffn_out`. The same
// translation is done inline by the expert matvecs, so this report is the only place the ids are listed.

struct Params {
    k: u32,        // experts per token (the ids length, at most 16)
    n_expert: u32, // the map's length
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> slot_map: array<i32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(1)
fn main() {
    var c = 0u;
    for (var s = 0u; s < p.k; s++) {
        let e = ids[s];
        if (e < p.n_expert && slot_map[e] < 0) {
            out[1u + c] = e;
            c = c + 1u;
        }
    }
    out[0] = c;
    for (var j = c; j < p.k; j++) {
        out[1u + j] = 0u;
    }
}
