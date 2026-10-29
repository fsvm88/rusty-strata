// Q8_0 activation quantiser (S19-R003), the device twin of strata_engine::quant::quantize_q8_0 (S11-R001).
// One thread per 32-value block. Output: 8 words per block holding 32 int8 quants (little-endian, element j in byte
// j % 4 of word j / 4), and one f32 scale per block, rounded to binary16.
// The quant uses id = 1/d with the unrounded d; the stored scale is f16_round(d). roundf is half away from zero.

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

fn round_half_away(v: f32) -> f32 {
    return sign(v) * floor(abs(v) + 0.5);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= p.nblocks) {
        return;
    }
    var amax = 0.0;
    for (var i = 0u; i < 32u; i++) {
        amax = max(amax, abs(x[b * 32u + i]));
    }
    let d = amax / 127.0;
    let id = select(0.0, 1.0 / d, d != 0.0);
    da[b] = f16_round(d);
    for (var w = 0u; w < 8u; w++) {
        var word = 0u;
        for (var j = 0u; j < 4u; j++) {
            let q = i32(clamp(round_half_away(x[b * 32u + w * 4u + j] * id), -127.0, 127.0));
            word = word | ((bitcast<u32>(q) & 0xFFu) << (8u * j));
        }
        qa[b * 8u + w] = word;
    }
}
