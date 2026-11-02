// The KV residency window's eviction copy (S07-R005). A windowed cache keeps the last `slots` cells of each layer in the
// device-local buffers `kc`/`vc`; the older cells live in a host-visible history buffer. The token at `pos` writes its
// K (rope) and V (copy_pos) into slot `pos % slots`; if that slot still holds the cell `pos - slots`, that cell leaves
// the window and this kernel copies it to the history at its absolute index first. It runs before the token's own K/V
// writes in the same submission.
//
//   window[slot * row + i]  ->  history[(pos - slots) * row + i]     for pos >= slots, row = n_kv * head_dim
//
// Without a window (`slots >= max_ctx`) the caller records no eviction at all.
struct Params {
    row: u32,
    slots: u32,
    _p0: u32,
    _p1: u32,
}

struct Tok {
    pos: u32,
    n_cells: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> window: array<f32>;
@group(0) @binding(1) var<storage, read_write> history: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<uniform> tok: Tok;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= p.row || tok.pos < p.slots) {
        return;
    }
    let slot = tok.pos % p.slots;
    let src = slot * p.row + i;
    let cell = tok.pos - p.slots;
    history[cell * p.row + i] = window[src];
}
