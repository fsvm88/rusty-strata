// Q8_K quantisation of one 256-value block, shared by quant_q8_k.wgsl and swiglu_quant_k.wgsl (spec S19-R022).
// The including module declares `qa: array<u32>` (64 words per block, element 4w+k in byte k of word w) and
// `da: array<f32>` (one f32 scale per block). Every one of the 256 lanes calls q8k_block once per block.
// The maximum is the element of largest |v|, first in index order (strict > on the CPU, so ties go to the lowest
// index); iscale = -127 / max; quant = clamp(round(iscale * v), -127, 127) with WGSL round (ties to even, as the
// CPU's nearest_int); d = 1 / iscale. A zero block has d = 0 and zero quants.

var<workgroup> wv: array<f32, 256>;
var<workgroup> wa: array<f32, 256>;
var<workgroup> wi: array<u32, 256>;
var<workgroup> wsc: array<f32, 2>;

fn q8k_block(v: f32, lane: u32, b: u32, valid: bool) {
    wv[lane] = v;
    wa[lane] = abs(v);
    wi[lane] = lane;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            let oa = wa[lane + s];
            let oi = wi[lane + s];
            if (oa > wa[lane] || (oa == wa[lane] && oi < wi[lane])) {
                wa[lane] = oa;
                wi[lane] = oi;
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let amax = wa[0];
        if (amax > 0.0) {
            let isc = -127.0 / wv[wi[0]];
            wsc[0] = isc;
            wsc[1] = 1.0 / isc;
        } else {
            wsc[0] = 0.0;
            wsc[1] = 0.0;
        }
        if (valid) {
            da[b] = wsc[1];
        }
    }
    workgroupBarrier();
    if (lane < 64u && valid) {
        let isc = wsc[0];
        var word = 0u;
        for (var k = 0u; k < 4u; k++) {
            let x = wv[lane * 4u + k];
            let q = select(0.0, clamp(round(isc * x), -127.0, 127.0), isc != 0.0);
            word = word | ((bitcast<u32>(i32(q)) & 0xFFu) << (8u * k));
        }
        qa[b * 64u + lane] = word;
    }
    workgroupBarrier();
}
