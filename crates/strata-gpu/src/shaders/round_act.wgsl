// Activation rounding for the F16 and BF16 matrices (spec S19-R048): y[i] = round(x[i]) to binary16 (mode 0, the CPU's
// f32_to_f16 then f16_to_f32) or to brain-float (mode 1, the CPU's f32_to_bf16 then the shift back). The CPU rounds the
// activation of an F16 or BF16 matrix this way before its dot product (ggml's vec_dot_type). Finite inputs only.

struct Params {
    n: u32,
    mode: u32,
    _p0: u32,
    _p1: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) {
        return;
    }
    let v = x[i];
    if (p.mode == 0u) {
        // zeros keep their sign, as the CPU's f32_to_f16 round trip keeps it (f16_round would drop -0)
        y[i] = select(f16_round(v), v, v == 0.0);
    } else {
        // round to nearest even on the top 16 bits, wrapping as the CPU's u32 add does
        let u = bitcast<u32>(v);
        let r = (u + 0x7FFFu + ((u >> 16u) & 1u)) & 0xFFFF0000u;
        y[i] = bitcast<f32>(r);
    }
}
