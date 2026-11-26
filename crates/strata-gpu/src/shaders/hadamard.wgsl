// Hadamard-folded weights (PrismML `prism.hadamard.*`, Ternary Bonsai; spec S17-R009 on the CPU engine and the HIP engine): the input
// transform `H (D x)` of every folded matrix, or the row inverse `D (H z)` of a latent embedding. `H` is the normalised blockwise
// Sylvester-Walsh-Hadamard matrix, `D` a vector of +1/-1 signs per input width; the value-head reorder of `ssm_out` (`gdn_v_grouped`)
// maps the input from `[hd, nk, rep]` to `[hd, rep, nk]` first. One workgroup transforms one block of one row; the butterfly is the
// CPU's (`strata_engine::hadamard::fwht_blocks`): stages of length 1, 2, 4, ... each combining `(a, c)` into `(a + c, a - c)`, then one
// multiplication by `1 / sqrt(block)` computed in f32 on the host, so the result is bit-identical to the CPU engine's.
//
// Bindings: 0 the input rows (`width` values each, read only), 1 the signs (`width` values), 2 the output rows (`y` may not alias `x`),
// 3 the parameters. Dispatch: `[width / block, rows, 1]`. `block` is a power of two up to 4096.

struct Params {
    width: u32,
    block: u32,
    rows: u32,
    // bit 0: multiply by the signs before the butterfly (the input transform); bit 1: after it (the row inverse)
    mode: u32,
    // the value-head reorder (hd, nk, rep); hd = 0 means none
    hd: u32,
    nk: u32,
    rep: u32,
    // the f32 bits of 1 / sqrt(block)
    scale_bits: u32,
}

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> signs: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> sh: array<f32, 4096>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wg: vec3<u32>) {
    let t = lid.x;
    let blk = p.block;
    let row = wg.y;
    let base = wg.x * blk;
    for (var e = t; e < blk; e += 256u) {
        let c = base + e;
        var src = c;
        if (p.hd != 0u) {
            let g = c / p.hd;
            let w = c % p.hd;
            let r = g % p.rep;
            let k = g / p.rep;
            src = p.hd * (k + p.nk * r) + w;
        }
        var v = x[row * p.width + src];
        if ((p.mode & 1u) != 0u) {
            v = v * signs[c];
        }
        sh[e] = v;
    }
    workgroupBarrier();
    var len = 1u;
    loop {
        if (len >= blk) {
            break;
        }
        for (var pair = t; pair < blk / 2u; pair += 256u) {
            let i = (pair / len) * (2u * len) + (pair % len);
            let a = sh[i];
            let c = sh[i + len];
            sh[i] = a + c;
            sh[i + len] = a - c;
        }
        workgroupBarrier();
        len = len * 2u;
    }
    let scale = bitcast<f32>(p.scale_bits);
    for (var e = t; e < blk; e += 256u) {
        let c = base + e;
        var v = sh[e] * scale;
        if ((p.mode & 2u) != 0u) {
            v = v * signs[c];
        }
        y[row * p.width + c] = v;
    }
}
