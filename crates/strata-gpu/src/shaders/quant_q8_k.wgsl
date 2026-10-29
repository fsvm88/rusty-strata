// Device Q8_K quantiser (spec S19-R022): x[nblocks * 256] -> qa (64 words per block) and da (one f32 per block).
// One workgroup per block; the shared helper is q8k_common.wgsl.

struct Params {
    nblocks: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> qa: array<u32>;
@group(0) @binding(2) var<storage, read_write> da: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wg.x;
    let t = lid.x;
    let valid = b < p.nblocks;
    var v = 0.0;
    if (valid) {
        v = x[b * 256u + t];
    }
    q8k_block(v, t, b, valid);
}
